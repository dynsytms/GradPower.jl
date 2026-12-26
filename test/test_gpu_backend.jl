# GPU integrator tests. Every test set runs once per target of
# gpu_test_setup.jl (CUDA, oneAPI, or the KernelAbstractions CPU backend) and,
# where a sparse direct solver is involved, once per solver of that target.
# Without a target (CPU-only machine and GRADPOWER_TEST_KA_CPU unset) all test
# sets are empty.

isdefined(@__MODULE__, :GPU_TEST_TARGETS) || include(joinpath(@__DIR__, "gpu_test_setup.jl"))

@testset "gpu_backend" begin

@testset "GpuBatchedLayout construction ($(tgt.name))" for tgt in GPU_TEST_TARGETS
    backend = tgt.backend

    ps = from_psse(joinpath(@__DIR__, "..", "examples", "2bus.raw"),
                   joinpath(@__DIR__, "..", "examples", "2bus.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    M = 4
    gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend)

    @test gbl.M == M
    @test gbl.sys_dim == length(dp.zvec)
    MF = typeof(todev(backend, zeros(1, 1)))
    @test gbl.backend == backend
    @test gbl.z isa MF
    @test size(gbl.z) == (M, gbl.sys_dim)
    @test gbl.p isa MF
    @test gbl.u isa MF
    @test gbl.f isa MF

    # Each scenario matches single-scenario IC
    z_cpu = Array(gbl.z)
    p_cpu = Array(gbl.p)
    u_cpu = Array(gbl.u)
    for m in 1:M
        @test z_cpu[m, :] == dp.zvec
        @test p_cpu[m, :] == dp.pvec
        @test u_cpu[m, :] == dp.uvec
    end
end

@testset "GPU direct-solver preconditioner matches KLU ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend

    ps = from_psse(joinpath(@__DIR__, "..", "examples", "2bus.raw"),
                   joinpath(@__DIR__, "..", "examples", "2bus.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)

    Y = ps.network.ybus_real
    n = size(Y, 1)

    # Use a well-conditioned RHS: b = Y * x_true where x_true is random
    x_true = randn(n)
    b = Y * x_true

    # KLU reference
    klu_fact = GradPower.KLU.klu(Y)
    y_cpu = similar(b)
    ldiv!(y_cpu, klu_fact, b)

    # Device direct solver
    prec = GradPower.CuDSSPreconditioner(Y; backend, linear_solver = ls)
    b_gpu = todev(backend, b)
    y_gpu = GradPower._dzeros(backend, Float64, n)
    ldiv!(y_gpu, prec, b_gpu)
    y_from_gpu = Array(y_gpu)

    # Both should have small backward error (relative residual).
    residual_klu = norm(Y * y_cpu - b) / norm(b)
    residual_gpu = norm(Y * y_from_gpu - b) / norm(b)

    @test residual_klu <= 1e-10
    @test residual_gpu <= 1e-10

    # New values on the same pattern (as after a line trip): refactorize in place
    Y2 = copy(Y)
    nonzeros(Y2) .*= 1.0 .+ 0.25 .* rand(nnz(Y2))
    GradPower.refresh_cudss_preconditioner!(prec, Y2)
    b2 = Y2 * x_true
    ldiv!(y_gpu, prec, todev(backend, b2))
    @test norm(Y2 * Array(y_gpu) - b2) / norm(b2) <= 1e-10
    @test Array(prec.Y_csr.nzVal) == GradPower._csr_host_arrays(Y2)[3]
    @test_throws DimensionMismatch GradPower.refresh_cudss_preconditioner!(prec, sparse(1.0I, n + 1, n + 1))
end

@testset "Batched dense LU matches CPU ($(tgt.name))" for tgt in GPU_TEST_TARGETS
    backend = tgt.backend

    w_k = 5
    n_clusters = 3
    M = 4
    batch = n_clusters * M

    # Random diagonally-dominant dense systems
    A_cpu = [randn(w_k, w_k) + 10.0 * I for _ in 1:batch]
    B_cpu = [randn(w_k, 2) for _ in 1:batch]

    # CPU reference: LU + solve
    x_ref = similar.(B_cpu)
    for b in 1:batch
        F = lu(A_cpu[b])
        x_ref[b] = F \ B_cpu[b]
    end

    # GPU path
    glu = GradPower.GpuBatchedLU(backend, w_k, n_clusters, M)
    # Pack A and B into 3D arrays
    A_packed = zeros(Float64, w_k, w_k, batch)
    for b in 1:batch; A_packed[:, :, b] .= A_cpu[b]; end
    copyto!(glu.A_packed, todev(backend, A_packed))

    B_packed = zeros(Float64, w_k, 2, batch)
    for b in 1:batch; B_packed[:, :, b] .= B_cpu[b]; end
    copyto!(glu.B_packed, todev(backend, B_packed))

    GradPower.gpu_batched_lu_factor!(glu)
    GradPower.gpu_batched_lu_solve!(glu)

    B_result = Array(glu.B_packed)
    max_err = 0.0
    for b in 1:batch
        err = maximum(abs, B_result[:, :, b] - x_ref[b])
        max_err = max(max_err, err)
    end
    @test max_err <= 1e-12
end

@testset "GPU Schur operator matches CPU assembled S ($(tgt.name))" for tgt in GPU_TEST_TARGETS
    backend = tgt.backend

    ps = from_psse(joinpath(@__DIR__, "..", "examples", "2bus.raw"),
                   joinpath(@__DIR__, "..", "examples", "2bus.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    dyn = ps.dynamic::GradPower.PowerSystemDynamics
    ct = dyn.clusters::GradPower.ClusterTable
    net_ptr = dyn.diff_dim + dyn.alg_dim
    dt = 1.0 / 120.0

    # Build SchurWorkspace, assemble S, then build GPU operator from J
    sw = GradPower.SchurWorkspace(ps)
    J0 = GradPower.preallocate_jacobian(ps)
    GradPower.beuler_jac_batched!(J0, dp.zvec, dp.uvec, dp.pvec,
                                   dyn, ps.network.ybus_real,
                                   dyn.layout::GradPower.SimulationLayout,
                                   dyn.diff_dim, dt)
    GradPower.assemble_schur!(sw, J0, ct, net_ptr)

    # GPU operator constructed from J (re-extracts A_k/B_k/C_k independently)
    op = GradPower.GpuSchurOperator(sw, J0, ct, net_ptr; backend)
    n_red = length(sw.reduced_idx)

    @test size(op) == (n_red, n_red)
    @test eltype(op) == Float64

    # Compare against CPU-assembled S * x for multiple random vectors
    for _ in 1:5
        x = randn(n_red)
        y_ref = zeros(n_red)
        mul!(y_ref, sw.S, x)

        x_d = todev(backend, x)
        y_d = GradPower._dzeros(backend, Float64, n_red)
        mul!(y_d, op, x_d)
        y_gpu = Array(y_d)

        @test maximum(abs, y_gpu - y_ref) <= 1e-12
    end
end

# Devices on one bus write the same Jacobian / Schur entries; the GPU kernels
# must accumulate them without a data race (ACTIVSg cases have hundreds of
# such buses). testdata/ieee9_multiload adds loads 5/'2', 5/'3', 8/'2' to
# ieee9_v33 and splits generator 2 into two machines (two clusters on bus 2).
@testset "GPU with several devices per bus matches CPU ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "testdata", "ieee9_multiload.raw"),
                   joinpath(@__DIR__, "testdata", "ieee9_multiload_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    zt = ps.dynamic.layout.zipload
    @test length(unique(zt.bus)) < zt.n
    cl_bus = [c.bus for c in ps.dynamic.clusters.clusters]
    @test length(unique(cl_bus)) < length(cl_bus)

    # Jacobian at a perturbed state
    dyn = ps.dynamic; L = dyn.layout; dt = 1/120
    zp = dp.zvec .+ 1e-3 .* sin.(1:length(dp.zvec))
    J = GradPower.preallocate_jacobian(ps)
    GradPower.beuler_jac!(J, zp, dp.zvec, dp.uvec, dp.pvec, ps, dyn.diff_dim, dt)
    M = 3
    gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
    copyto!(gbl.zold, todev(backend, repeat(permutedims(dp.zvec), M)))
    copyto!(gbl.z, todev(backend, repeat(permutedims(zp), M)))
    GradPower._beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
    Jg = Array(gbl.J_nzval)
    for m in 1:M
        @test maximum(abs.(Jg[m, :] .- nonzeros(J))) < 1e-12
    end

    # Trajectories of both exact GPU paths vs CPU full Newton
    z0 = copy(dp.zvec)
    add_event!(ps, GradPower.ContingencyEvent(4, 0.02, 0.1, 0.2))
    _, tr_cpu = integrate!(dp, ps, 0.5; jacobian_reuse = false, predictor = false)
    for f in (GradPower.integrate_gpu_cudss!, GradPower.integrate_gpu_schur_cudss!)
        dp.zvec .= z0
        g1 = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
        _, tr = f(g1, ps, 0.5)
        @test maximum(abs.(tr[1] .- tr_cpu)) < 1e-6
    end
    empty!(ps.dynamic.events)
end

@testset "GENROU mech_input = :power on GPU ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"); mech_input = :power)
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    z0 = copy(dp.zvec)
    add_event!(ps, GradPower.ContingencyEvent(7, 0.02, 0.1, 0.2))
    _, tr_cpu = integrate!(dp, ps, 0.5; jacobian_reuse = false, predictor = false)
    dp.zvec .= z0
    g1 = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
    _, tr = GradPower.integrate_gpu_cudss!(g1, ps, 0.5)
    @test maximum(abs.(tr[1] .- tr_cpu)) < 1e-6
end

@testset "KA kernel dispatch — single-scenario residual ($(tgt.name))" for tgt in GPU_TEST_TARGETS
    backend = tgt.backend

    ps = from_psse(joinpath(@__DIR__, "..", "examples", "2bus.raw"),
                   joinpath(@__DIR__, "..", "examples", "2bus.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    dyn = ps.dynamic::GradPower.PowerSystemDynamics
    L = dyn.layout::GradPower.SimulationLayout

    # CPU reference
    f_ref = zeros(length(dp.zvec))
    GradPower._rhs_fun_batched!(f_ref, dp.zvec, dp.uvec, dp.pvec,
                                 dyn, ps.network.ybus_real, L)

    # GPU path: build GpuBatchedLayout with M=1, evaluate residual
    gbl = GradPower.GpuBatchedLayout(dp, ps, 1; backend)
    GradPower._residual_all_scenarios_gpu!(gbl, dyn, L)
    f_gpu = Array(gbl.f)

    diff = maximum(abs, f_gpu[1, :] - f_ref)
    @test diff <= 1e-12
end

# -----------------------------------------------------------------------
# GPU integration tests — trajectory accuracy against CPU reference
# -----------------------------------------------------------------------

@testset "integrate_gpu_cudss! accuracy ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(1, 0.02, 0.1, 0.2))

    # CPU batched reference
    bl = GradPower.BatchedLayout(dp, ps, 1)
    tvec_cpu, trajs_cpu = GradPower.integrate_batched!(bl, ps, 1.0; dt=1.0/120.0)

    for M in [1, 4]
        gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
        tvec_gpu, trajs_gpu = GradPower.integrate_gpu_cudss!(gbl, ps, 1.0; dt=1.0/120.0)
        for m in 1:M
            err = maximum(abs.(trajs_gpu[m] .- trajs_cpu[1]))
            @test err < 1e-5
        end
    end
end

# Batches larger than MAX_UBATCH are split over several direct solvers (cuDSS
# 0.8 uniform batches of >= 16 are an order of magnitude slower). Scenarios
# differ (scaled loads) so a mix-up of chunk columns would show.
@testset "Chunked batch solver: M > MAX_UBATCH matches single runs ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(4, 0.02, 0.1, 0.2))
    z0 = copy(dp.zvec); p0 = copy(dp.pvec)
    zl = ps.dynamic.layout.zipload
    function scaled_p(m)
        p = copy(p0)
        for k in 1:zl.n, o in (0, 1, 7, 8)   # pl, ql, yreal, yimag
            p[Int(zl.par_ptr[k]) + o] *= 1 + 0.02 * (m - 1)
        end
        p
    end

    M = GradPower.MAX_UBATCH + 5
    nchunks = cld(M, GradPower._ubatch_chunk(ls, M))   # 2 for CUDSS, 1 otherwise
    gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
    @test length(gbl.cudss_solver_batched.solvers) == nchunks
    @test length(gbl.cudss_S_solver_batched.solvers) == nchunks
    for f in (GradPower.integrate_gpu_cudss!, GradPower.integrate_gpu_schur_cudss!)
        dp.zvec .= z0
        gb = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
        copyto!(gb.p, todev(backend, permutedims(reduce(hcat, scaled_p(m) for m in 1:M))))
        _, trb = f(gb, ps, 0.5)
        @test maximum(abs.(trb[M] .- trb[1])) > 1e-3     # scenarios really differ
        for m in (1, GradPower.MAX_UBATCH, GradPower.MAX_UBATCH + 1, M)  # both sides of the chunk edge
            g1 = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
            copyto!(g1.p, todev(backend, permutedims(scaled_p(m))))
            _, tr1 = f(g1, ps, 0.5)
            @test maximum(abs.(trb[m] .- tr1[1])) < 1e-8
        end
    end
    empty!(ps.dynamic.events)
end

@testset "integrate_gpu_schur_cudss! accuracy ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(1, 0.02, 0.1, 0.2))

    bl = GradPower.BatchedLayout(dp, ps, 1)
    tvec_cpu, trajs_cpu = GradPower.integrate_batched!(bl, ps, 1.0; dt=1.0/120.0)

    for M in [1, 4]
        gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
        tvec_gpu, trajs_gpu = GradPower.integrate_gpu_schur_cudss!(gbl, ps, 1.0; dt=1.0/120.0)
        for m in 1:M
            err = maximum(abs.(trajs_gpu[m] .- trajs_cpu[1]))
            @test err < 1e-5
        end
    end
end

@testset "integrate_gpu_shared! accuracy ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(1, 0.02, 0.1, 0.2))

    # Exact Schur GPU as reference (not CPU integrate! which uses different norm)
    gbl_ref = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
    tvec_ref, trajs_ref = GradPower.integrate_gpu_schur_cudss!(gbl_ref, ps, 1.0; dt=1.0/120.0)

    for M in [1, 4]
        gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
        tvec_gpu, trajs_gpu = GradPower.integrate_gpu_shared!(gbl, ps, 1.0; dt=1.0/120.0)
        for m in 1:M
            err = maximum(abs.(trajs_gpu[m] .- trajs_ref[1]))
            @test err < 1e-4
        end
    end
end

@testset "integrate_gpu_shared_multi! per-scenario faults ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    M = 4
    fault_buses = [1, 2, 3, 4]

    # GPU single-scenario references per fault bus
    ref_trajs = []
    for bus in fault_buses
        empty!(ps.dynamic.events)
        GradPower.add_event!(ps, GradPower.ContingencyEvent(bus, 0.02, 0.1, 0.2))
        gbl_one = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
        _, tr = GradPower.integrate_gpu_shared!(gbl_one, ps, 1.0; dt=1.0/120.0)
        push!(ref_trajs, tr[1])
    end

    # GPU: all 4 faults in one batched call
    empty!(ps.dynamic.events)
    gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
    tvec_gpu, trajs_gpu = GradPower.integrate_gpu_shared_multi!(
        gbl, ps, 1.0, fault_buses, fill(0.02, M), 0.1, 0.2; dt=1.0/120.0)

    for m in 1:M
        err = maximum(abs.(trajs_gpu[m] .- ref_trajs[m]))
        @test err < 1e-6
    end
end

# Modified Newton + predictor on the exact GPU paths (item 1.6). Every
# combination of `jacobian_reuse`/`predictor` must match CPU full Newton per
# scenario; scenarios differ (scaled loads) so the global refactorization
# decision is exercised with unequal convergence. Integrating the same layout
# twice checks the persistent solver/descriptor state.
@testset "GPU Jacobian reuse and predictor ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(4, 0.02, 0.1, 0.2))
    z0 = copy(dp.zvec); p0 = copy(dp.pvec)
    zl = ps.dynamic.layout.zipload
    function scaled_p(m)
        p = copy(p0)
        for k in 1:zl.n, o in (0, 1, 7, 8)   # pl, ql, yreal, yimag
            p[Int(zl.par_ptr[k]) + o] *= 1 + 0.05 * (m - 1)
        end
        p
    end
    M = 3
    refs = map(1:M) do m
        dp.zvec .= z0; dp.pvec .= scaled_p(m)
        integrate!(dp, ps, 0.5; jacobian_reuse = false, predictor = false, newton_tol = 1e-11)[2]
    end
    dp.zvec .= z0; dp.pvec .= p0

    for integ in (GradPower.integrate_gpu_cudss!, GradPower.integrate_gpu_schur_cudss!),
        jr in (false, true), pr in (false, true)
        gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
        pm = todev(backend, permutedims(reduce(hcat, scaled_p(m) for m in 1:M)))
        z0m = copy(gbl.z)
        for rep in 1:2                      # second call reuses the layout
            copyto!(gbl.z, z0m); copyto!(gbl.p, pm)
            _, tr = integ(gbl, ps, 0.5; jacobian_reuse = jr, predictor = pr)
            for m in 1:M
                @test maximum(abs.(tr[m] .- refs[m])) < 1e-6
            end
        end
    end

    # Fallback: a reused factorization that cannot converge in the allowed
    # iterations must be retried with full Newton (from the same start).
    dyn = ps.dynamic; L = dyn.layout
    empty!(dyn.events)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(4, 1e-3, 0.1, 0.2))
    gbl = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
    gbl.z .+= 1e-3
    reuse = GradPower.JacobianReuse(true)
    @test GradPower._newton_step_cudss_gpu!(gbl, dyn, L, 0.0; reuse = reuse, zstart = similar(gbl.z))
    GradPower.activate!(dyn.events[1])           # stiff fault: factorization is stale
    copyto!(gbl.event_status, [true])
    z1 = copy(gbl.z)
    @test !GradPower._newton_loop_cudss_gpu!(gbl, dyn, L, 0.0, reuse, true, 2, 1e-10)  # stale J alone fails
    copyto!(gbl.z, z1)
    @test GradPower._newton_step_cudss_gpu!(gbl, dyn, L, 0.0; itermax = 2, reuse = reuse,
                                      zstart = similar(gbl.z))                   # retry succeeds
    GradPower.deactivate!(dyn.events[1])
    empty!(ps.dynamic.events)
end

@testset "CUDSSBackend and SparseDirectSolverBackend agree" for tgt in
        filter(t -> t.name == "CUDA" && length(t.solvers) == 2, GPU_TEST_TARGETS)
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad; d.dtype.α = 0.5; end
    end
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(1, 0.02, 0.1, 0.2))

    @test GradPower.default_gpu_backend() isa CUDSSBackend
    # batch-size-dependent default: SparseDirectSolver for large batches
    @test GradPower.default_gpu_backend(GradPower.SDS_MIN_BATCH - 1) isa CUDSSBackend
    @test GradPower.default_gpu_backend(GradPower.SDS_MIN_BATCH) isa SparseDirectSolverBackend

    for integ in (GradPower.integrate_gpu_cudss!, GradPower.integrate_gpu_schur_cudss!), M in (1, 4)
        gbl_c = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = CUDSSBackend())
        gbl_s = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = SparseDirectSolverBackend())
        @test gbl_s.linear_solver isa SparseDirectSolverBackend
        _, trajs_c = integ(gbl_c, ps, 1.0; dt=1.0/120.0)
        _, trajs_s = integ(gbl_s, ps, 1.0; dt=1.0/120.0)
        for m in 1:M
            @test maximum(abs, trajs_s[m] .- trajs_c[m]) < 1e-6
        end
    end

    # Large batch: the default layout uses SparseDirectSolver and agrees with
    # cuDSS (the factored flag drives factorization -> refactorization).
    M = GradPower.SDS_MIN_BATCH
    gbl_d = GradPower.GpuBatchedLayout(dp, ps, M; backend)
    @test gbl_d.linear_solver isa SparseDirectSolverBackend
    gbl_c = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = CUDSSBackend())
    _, trajs_d = GradPower.integrate_gpu_schur_cudss!(gbl_d, ps, 0.4)
    _, trajs_c = GradPower.integrate_gpu_schur_cudss!(gbl_c, ps, 0.4)
    @test gbl_d.cudss_S_solver_batched.factored[]
    @test maximum(maximum(abs, trajs_d[m] .- trajs_c[m]) for m in 1:M) < 1e-6
end

@testset "GPU integrators refuse CPU-only events ($(tgt.name))" for tgt in GPU_TEST_TARGETS
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps); GradPower.initialize_dynamics!(dp, ps)
    gbl = GradPower.GpuBatchedLayout(dp, ps, 2; backend)
    li = findfirst(d -> d.dtype isa GradPower.ZIPLoad, ps.dynamic.devices)
    add_load_step_event!(ps, LoadStepEvent(li, 0.1, 1.2))
    @test_throws ArgumentError GradPower.integrate_gpu_cudss!(gbl, ps, 0.2)
    @test_throws ArgumentError GradPower.integrate_gpu_schur_cudss!(gbl, ps, 0.2)
    @test_throws ArgumentError GradPower.integrate_gpu_shared_multi!(gbl, ps, 0.2, [4, 5],
                                                               [0.02, 0.02], 0.05, 0.1)
    empty!(ps.dynamic.load_step_events)
    GradPower.add_trip_event!(ps, GradPower.create_trip_line_event(ps, 4, 5, 0.05))
    @test_throws ArgumentError GradPower.integrate_gpu_cudss!(gbl, ps, 0.2)
    empty!(ps.dynamic.trip_events)
    add_event!(ps, ContingencyEvent(4, 0.01, 0.05, 0.1; xfault = 0.05))   # reactive fault
    @test_throws ArgumentError GradPower.integrate_gpu_cudss!(gbl, ps, 0.2)
    @test_throws ArgumentError GradPower.integrate_gpu_shared!(gbl, ps, 0.2)
    empty!(ps.dynamic.events)
end

@testset "GPU recorder: save_every / save_idxs / save_eltype ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    # Every reduced output equals the matching slice of the full output (up
    # to cuDSS run-to-run noise); shapes, times and element types exactly.
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps); GradPower.initialize_dynamics!(dp, ps)
    GradPower.add_event!(ps, GradPower.ContingencyEvent(4, 0.02, 0.1, 0.2))
    n = length(dp.zvec); M = 3; tf = 0.5           # 60 steps
    net = ps.dynamic.diff_dim + ps.dynamic.alg_dim
    rows = vcat(collect(net+1:n), GradPower.gen_speeds(ps))
    newgbl() = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
    for integ in (GradPower.integrate_gpu_cudss!, GradPower.integrate_gpu_schur_cudss!)
        tv, full = integ(newgbl(), ps, tf)
        @test length(tv) == 61 && all(size(full[m]) == (n, 61) for m in 1:M)
        for (kw, cols, rr, T) in (((; save_every = 7), 1:7:61, 1:n, Float64),
                                  ((; save_every = 60), 1:60:61, 1:n, Float64),
                                  ((; save_every = 100), 1:1, 1:n, Float64),
                                  ((; save_idxs = rows, save_every = 2), 1:2:61, rows, Float64),
                                  ((; save_idxs = rows, save_every = 3, save_eltype = Float32), 1:3:61, rows, Float32))
            tvs, red = integ(newgbl(), ps, tf; kw...)
            @test tvs == tv[cols]
            for m in 1:M
                @test eltype(red[m]) == T
                @test size(red[m]) == (length(rr), length(cols))
                @test maximum(abs.(Float64.(red[m]) .- T.(full[m][rr, cols]))) < (T == Float32 ? 1e-5 : 1e-7)
            end
        end
        _, none = integ(newgbl(), ps, tf; save_idxs = Int[])
        @test all(size(none[m]) == (0, 61) for m in 1:M)
        @test_throws ArgumentError integ(newgbl(), ps, tf; save_every = 0)
        @test_throws ArgumentError integ(newgbl(), ps, tf; save_idxs = [n + 1])
    end
    # shared-factor integrators take the same options
    tv, full = GradPower.integrate_gpu_shared!(newgbl(), ps, tf)
    tvs, red = GradPower.integrate_gpu_shared!(newgbl(), ps, tf; save_idxs = rows, save_every = 4)
    @test tvs == tv[1:4:61] && maximum(maximum(abs.(red[m] .- full[m][rows, 1:4:61])) for m in 1:M) < 1e-7
    empty!(ps.dynamic.events)
    tv, full = GradPower.integrate_gpu_shared_multi!(newgbl(), ps, tf, [4, 5, 7], [0.02, 0.02, 0.02], 0.1, 0.2)
    tvs, red = GradPower.integrate_gpu_shared_multi!(newgbl(), ps, tf, [4, 5, 7], [0.02, 0.02, 0.02], 0.1, 0.2;
                                              save_every = 5, save_eltype = Float32)
    @test tvs == tv[1:5:61] && all(eltype(r) == Float32 for r in red)
    @test maximum(maximum(abs.(Float64.(red[m]) .- Float32.(full[m][:, 1:5:61]))) for m in 1:M) < 1e-5
end

@testset "GPU Crank–Nicolson, Backward Euler, and event_be_steps ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    z0 = copy(dp.zvec); p0 = copy(dp.pvec)

    # Argument validation on all 4 GPU integrators
    g1 = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
    for integ in (GradPower.integrate_gpu_cudss!, GradPower.integrate_gpu_schur_cudss!, GradPower.integrate_gpu_shared!)
        @test_throws ArgumentError integ(g1, ps, 0.1; integrator = :rk4)
        @test_throws ArgumentError integ(g1, ps, 0.1; event_be_steps = -1)
    end
    @test_throws ArgumentError GradPower.integrate_gpu_shared_multi!(g1, ps, 0.1, [4], [0.02], 0.05, 0.08; integrator = :rk4)
    @test_throws ArgumentError GradPower.integrate_gpu_shared_multi!(g1, ps, 0.1, [4], [0.02], 0.05, 0.08; event_be_steps = -1)

    # Fault trajectory parity vs CPU for :crank_nicolson (default), :backward_euler,
    # and CN with event_be_steps = 2 across all 4 GPU integrators
    add_event!(ps, GradPower.ContingencyEvent(4, 0.02, 0.1, 0.2))
    tf = 0.5
    cpu_ref(; kw...) = (dp.zvec .= z0; integrate!(dp, ps, tf; kw...)[2])
    tr_cn    = cpu_ref(integrator = :crank_nicolson)
    tr_be    = cpu_ref(integrator = :backward_euler)
    tr_cn_be = cpu_ref(integrator = :crank_nicolson, event_be_steps = 2)
    @test maximum(abs.(tr_cn .- tr_be)) > 1e-4

    dp.zvec .= z0
    newgbl(M) = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
    for integ in (GradPower.integrate_gpu_cudss!, GradPower.integrate_gpu_schur_cudss!, GradPower.integrate_gpu_shared!)
        _, tr_def = integ(newgbl(2), ps, tf)
        _, tr_gcn = integ(newgbl(2), ps, tf; integrator = :crank_nicolson)
        _, tr_gbe = integ(newgbl(2), ps, tf; integrator = :backward_euler)
        _, tr_g2  = integ(newgbl(2), ps, tf; integrator = :crank_nicolson, event_be_steps = 2)
        tol = integ === GradPower.integrate_gpu_shared! ? 1e-4 : 1e-6
        for m in 1:2
            @test maximum(abs.(tr_def[m] .- tr_cn)) < tol
            @test maximum(abs.(tr_gcn[m] .- tr_cn)) < tol
            @test maximum(abs.(tr_gbe[m] .- tr_be)) < tol
            @test maximum(abs.(tr_g2[m]  .- tr_cn_be)) < tol
        end
    end

    # integrate_gpu_shared_multi! with different fault buses: CN, BE, and event_be_steps=2
    fault_buses = [4, 7]
    rfaults = [0.02, 0.02]
    cpu_multi = Dict{Symbol, Vector{Matrix{Float64}}}()
    for (tag, kw) in ((:cn, (; integrator = :crank_nicolson)),
                      (:be, (; integrator = :backward_euler)),
                      (:cn_be2, (; integrator = :crank_nicolson, event_be_steps = 2)))
        cpu_multi[tag] = map(1:2) do m
            empty!(ps.dynamic.events)
            add_event!(ps, GradPower.ContingencyEvent(fault_buses[m], rfaults[m], 0.1, 0.2))
            dp.zvec .= z0
            integrate!(dp, ps, tf; kw...)[2]
        end
    end
    empty!(ps.dynamic.events)
    dp.zvec .= z0
    for (tag, kw) in ((:cn, (;)),
                      (:be, (; integrator = :backward_euler)),
                      (:cn_be2, (; integrator = :crank_nicolson, event_be_steps = 2)))
        _, tr_m = GradPower.integrate_gpu_shared_multi!(newgbl(2), ps, tf, fault_buses, rfaults, 0.1, 0.2; kw...)
        for m in 1:2
            @test maximum(abs.(tr_m[m] .- cpu_multi[tag][m])) < 1e-4
        end
    end

    # Convergence order on GPU: CN is 2nd order, BE is 1st order (smooth pref step)
    ig = ps.dynamic.layout.ieesgo
    for k in 1:ig.n
        dp.pvec[Int(ig.par_ptr[k]) + 11] += 0.05
    end
    dp.zvec .= z0
    zref = integrate!(dp, ps, 0.5; dt = 1/1920, integrator = :crank_nicolson)[2][:, end]
    dp.zvec .= z0
    function gpu_err(method, hh)
        gb = GradPower.GpuBatchedLayout(dp, ps, 1; backend, linear_solver = ls)
        _, tr = GradPower.integrate_gpu_schur_cudss!(gb, ps, 0.5; dt = hh, integrator = method)
        return maximum(abs.(tr[1][:, end] .- zref))
    end
    hs = (1/40, 1/80, 1/160)
    ecn = [gpu_err(:crank_nicolson, hh) for hh in hs]
    ebe = [gpu_err(:backward_euler, hh) for hh in hs]
    @test all(3.5 .< ecn[1:2] ./ ecn[2:3] .< 4.6)
    @test all(1.7 .< ebe[1:2] ./ ebe[2:3] .< 2.3)
    @test ecn[end] < ebe[end] / 10
    dp.pvec .= p0
end

# Every device model with a device kernel: GENROU, ZIPLoad, IEESGO, TGOV1, SEXS,
# ESDC1A, IEEEST and StaticGenerator. Residual and Jacobian at a perturbed state
# against the CPU, then a fault trajectory on the Schur and shared-factor paths.
@testset "All device models on the device ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ex = joinpath(@__DIR__, "..", "examples")
    # ieee9 where generator 3 has no dynamic record: it becomes a StaticGenerator
    dir = mktempdir()
    cp(joinpath(ex, "ieee9_v33.raw"), joinpath(dir, "sg.raw"))
    lines = readlines(joinpath(ex, "ieee9bus.dyr"))
    g3 = findfirst(l -> occursin(r"^3\s+'GENROU'", l), lines)
    write(joinpath(dir, "sg.dyr"), join(lines[1:g3-1], "\n") * "\n")

    cases = [(joinpath(ex, "2bus.raw"), joinpath(ex, "2bus_SEXS.dyr"), :sexs, 1),
             (joinpath(ex, "2bus.raw"), joinpath(ex, "2bus_ESDC1A.dyr"), :esdc1a, 1),
             (joinpath(ex, "2bus.raw"), joinpath(ex, "2bus_TGOV1.dyr"), :tgov1, 1),
             (joinpath(ex, "2bus.raw"), joinpath(ex, "2bus_IEESGO.dyr"), :ieesgo, 1),
             (joinpath(ex, "2bus.raw"), joinpath(ex, "2bus_IEEEST.dyr"), :ieeest, 1),
             (joinpath(dir, "sg.raw"), joinpath(dir, "sg.dyr"), :static_gen, 7)]
    covered = Set{Symbol}()
    for (raw, dyr, model, fault_bus) in cases
        ps = from_psse(raw, dyr)
        GradPower.build_network!(ps); GradPower.runpf!(ps)
        dp = GradPower.DynamicProblem(ps)
        GradPower.initialize_dynamics!(dp, ps)
        dyn = ps.dynamic; L = dyn.layout; dt = 1 / 120
        @test getproperty(L, model).n > 0
        for name in (:genrou, :zipload, :ieesgo, :tgov1, :sexs, :esdc1a, :ieeest, :static_gen)
            getproperty(L, name).n > 0 && push!(covered, name)
        end
        z0 = copy(dp.zvec)
        M = 2

        # residual and Jacobian at a perturbed state
        zp = z0 .+ 1e-3 .* sin.(1:length(z0))
        f_ref = zeros(length(z0))
        GradPower.beuler!(f_ref, zp, z0, dp.uvec, dp.pvec, ps, dyn.diff_dim, dt)
        J = GradPower.preallocate_jacobian(ps)
        GradPower.beuler_jac!(J, zp, z0, dp.uvec, dp.pvec, ps, dyn.diff_dim, dt)
        gbl = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
        copyto!(gbl.zold, todev(backend, repeat(permutedims(z0), M)))
        copyto!(gbl.z, todev(backend, repeat(permutedims(zp), M)))
        GradPower._beuler_all_scenarios_gpu!(gbl, dyn, L, dt)
        GradPower._beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
        f_dev = Array(gbl.f); J_dev = Array(gbl.J_nzval)
        @test maximum(maximum(abs, f_dev[m, :] .- f_ref) for m in 1:M) < 1e-12
        @test maximum(maximum(abs, J_dev[m, :] .- nonzeros(J)) for m in 1:M) < 1e-12

        # fault trajectory
        add_event!(ps, GradPower.ContingencyEvent(fault_bus, 0.05, 0.1, 0.2))
        dp.zvec .= z0
        _, ref = integrate!(dp, ps, 0.4; jacobian_reuse = false, predictor = false)
        dp.zvec .= z0
        for (integ, tol) in ((GradPower.integrate_gpu_schur_cudss!, 1e-6), (GradPower.integrate_gpu_shared!, 1e-5))
            g = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
            _, tr = integ(g, ps, 0.4)
            @test maximum(maximum(abs, tr[m] .- ref) for m in 1:M) < tol
        end
        empty!(ps.dynamic.events)
    end
    @test covered == Set([:genrou, :zipload, :ieesgo, :tgov1, :sexs, :esdc1a, :ieeest, :static_gen])
end

# IEEE 39 with governors: 18 structurally zero diagonal entries in the monolithic
# Jacobian. The Schur-reduced paths (the primary device path) must reproduce the
# CPU KLU trajectories for one and several scenarios, with both integrators.
@testset "IEEE39_gov Schur paths match CPU KLU ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "IEEE39.raw"),
                   joinpath(@__DIR__, "..", "examples", "IEEE39_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    z0 = copy(dp.zvec)
    tf = 0.3
    buses = [16, 4, 26, 21]
    refs = Dict{Tuple{Symbol,Int},Matrix{Float64}}()
    for method in (:crank_nicolson, :backward_euler), bus in buses
        empty!(ps.dynamic.events)
        add_event!(ps, GradPower.ContingencyEvent(bus, 0.02, 0.1, 0.2))
        dp.zvec .= z0
        refs[(method, bus)] = integrate!(dp, ps, tf; integrator = method, linear_solver = KLUBackend(),
                                         jacobian_reuse = false, predictor = false)[2]
    end
    dp.zvec .= z0
    newgbl(M) = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver = ls)
    for method in (:crank_nicolson, :backward_euler), M in (1, 4, 16)
        empty!(ps.dynamic.events)
        add_event!(ps, GradPower.ContingencyEvent(buses[1], 0.02, 0.1, 0.2))
        for integ in (GradPower.integrate_gpu_schur_cudss!, GradPower.integrate_gpu_shared!)
            _, tr = integ(newgbl(M), ps, tf; integrator = method)
            @test maximum(maximum(abs, tr[m] .- refs[(method, buses[1])]) for m in 1:M) < 1e-6
        end
        empty!(ps.dynamic.events)
        fb = [buses[mod1(m, length(buses))] for m in 1:M]
        _, tr = GradPower.integrate_gpu_shared_multi!(newgbl(M), ps, tf, fb, fill(0.02, M), 0.1, 0.2;
                                                      integrator = method)
        @test maximum(maximum(abs, tr[m] .- refs[(method, fb[m])]) for m in 1:M) < 1e-6
    end
    empty!(ps.dynamic.events)
end

# Per-phase timers: off by default, do not change the result, and account for
# the phases of a Newton step.
@testset "Phase timers ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps = from_psse(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"),
                   joinpath(@__DIR__, "..", "examples", "ieee9bus_gov.dyr"))
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)
    add_event!(ps, GradPower.ContingencyEvent(4, 0.02, 0.1, 0.2))
    run() = GradPower.integrate_gpu_schur_cudss!(
        GradPower.GpuBatchedLayout(dp, ps, 2; backend, linear_solver = ls), ps, 0.3)[2]

    @test !GradPower.GPU_PROFILE[]
    ref = run()
    @test isempty(GradPower.gpu_profile_report())        # nothing recorded while off
    GradPower.gpu_profile!(true)
    try
        tr = run()
        rep = GradPower.gpu_profile_report()
        @test maximum(maximum(abs, tr[m] .- ref[m]) for m in 1:2) < 1e-9
        phases = Dict(r.phase => r for r in rep)
        for name in ("residual", "Jacobian", "convergence norm", "sparse factorization", "sparse solve",
                     "cluster blocks: LU factor", "cluster blocks: LU solve", "reduced matrix assembly",
                     "reduced right-hand side", "back-substitution", "recorder",
                     "step setup (anchor, predictor)", "output allocation", "output download")
            @test haskey(phases, name)
        end
        @test phases["step setup (anchor, predictor)"].calls == 36
        @test phases["output allocation"].calls == 1 && phases["output download"].calls == 1
        @test phases["recorder"].calls == 37                 # initial state + 36 steps
        @test phases["residual"].calls == phases["convergence norm"].calls
        @test phases["sparse solve"].calls >= 36
        @test all(r -> r.seconds >= 0 && r.calls > 0, rep)
        @test issorted([r.seconds for r in rep]; rev = true)
    finally
        GradPower.gpu_profile!(false)
    end
    @test !GradPower.GPU_PROFILE[] && isempty(GradPower.gpu_profile_report())

    # Shared-factor integrators: the factorization of the shared matrix and the
    # fault update are phases too (they dominate on large networks).
    for run_shared in (
            () -> GradPower.integrate_gpu_shared!(
                GradPower.GpuBatchedLayout(dp, ps, 2; backend, linear_solver = ls), ps, 0.3)[2],
            () -> GradPower.integrate_gpu_shared_multi!(
                GradPower.GpuBatchedLayout(dp, ps, 2; backend, linear_solver = ls), ps, 0.3,
                [4, 5], [0.02, 0.03], 0.1, 0.2)[2])
        ref = run_shared()
        GradPower.gpu_profile!(true)
        try
            tr = run_shared()
            phases = Dict(r.phase => r for r in GradPower.gpu_profile_report())
            @test maximum(maximum(abs, tr[m] .- ref[m]) for m in 1:2) < 1e-9
            for name in ("sparse factorization", "reduced matrix assembly", "fault update (Woodbury)",
                         "sparse solve", "cluster blocks: LU factor", "output download")
                @test haskey(phases, name)
            end
            @test phases["sparse factorization"].calls >= 1
            @test phases["fault update (Woodbury)"].calls >= 1
        finally
            GradPower.gpu_profile!(false)
        end
    end
    empty!(ps.dynamic.events)
end

# Callers written against the CUDA extension (`ext = Base.get_extension(GradPower,
# :GradPowerCUDAExt); ext.GpuBatchedLayout(...)`) must keep working: the extension
# exposes the GradPower objects under the same names. Runs whenever CUDA.jl is
# loaded, with or without a device.
@testset "CUDA extension exposes the GradPower GPU names" begin
    ext = Base.get_extension(GradPower, :GradPowerCUDAExt)
    ext === nothing && return
    for name in (:GpuBatchedLayout, :CuDSSPreconditioner, :refresh_cudss_preconditioner!,
                 :GpuSchurOperator, :GpuBatchedLU, :gpu_batched_lu_factor!, :gpu_batched_lu_solve!,
                 :integrate_gpu_cudss!, :integrate_gpu_schur_cudss!, :integrate_gpu_shared!,
                 :integrate_gpu_shared_multi!, :MAX_UBATCH, :_ubatch_chunk,
                 :_residual_all_scenarios_gpu!, :_jacobian_all_scenarios_gpu!,
                 :_beuler_jac_all_scenarios_gpu!, :_newton_step_cudss_gpu!, :_newton_loop_cudss_gpu!)
        @test getfield(ext, name) === getfield(GradPower, name)
    end
    @test ext.CUDA === Base.loaded_modules[Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")]
    @test ext._functional_backend in GradPower._GPU_BACKENDS
end

end # @testset "gpu_backend"
