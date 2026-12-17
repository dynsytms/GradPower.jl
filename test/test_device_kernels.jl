# Kernel acceptance tests for TGOV1, SEXS, ESDC1A, IEEEST, StaticGen.
#
# Same pattern as test_ieesgo_kernel.jl: no legacy parity (these devices
# have no rhs_fun!/rhs_jac! shim), so test:
#   (1) residual ≈ 0 at z0 (init consistency)
#   (2) Jacobian sparsity complete (no jac_pos == 0 zombies)
#   (3) Jacobian spot-check (known diagonal entries)

const EX_DK = joinpath(@__DIR__, "..", "examples")

# -----------------------------------------------------------------------
# TGOV1
# -----------------------------------------------------------------------

@testset "TGOV1 residual ≈ 0 at z0 after init" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_TGOV1.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    @test L.tgov1.n >= 1

    dd = ps.dynamic.diff_dim
    n = length(dp.zvec)
    f = zeros(n)
    GradPower.tgov1_residual_batch!(f, dp.zvec, dp.pvec, L.tgov1, dd)

    max_diff = 0.0
    max_alg  = 0.0
    for k in 1:L.tgov1.n
        dp_k = Int(L.tgov1.diff_ptr[k])
        ap_k = dd + Int(L.tgov1.alg_ptr[k])
        for j in 0:1
            max_diff = max(max_diff, abs(f[dp_k + j]))
        end
        max_alg = max(max_alg, abs(f[ap_k]))
    end
    @test max_diff < 1e-9
    @test max_alg  < 1e-9
end

@testset "TGOV1 Jacobian sparsity complete" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_TGOV1.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    J = GradPower.preallocate_jacobian(ps)

    for k in 1:L.tgov1.n
        for slot in 1:GradPower.TGOV1_JAC_NENTRIES
            pos = L.tgov1.jac_pos[k, slot]
            if slot in (GradPower.J_TG_R2_w, GradPower.J_TG_A_w) && L.tgov1.w_idx[k] == 0
                @test pos == 0
            else
                @test pos != 0
            end
        end
    end

    # Spot-check: diagonal entries
    fill!(J.nzval, 0.0)
    dd = ps.dynamic.diff_dim
    GradPower.tgov1_jacobian_batch!(J, dp.pvec, L.tgov1, dd)

    for k in 1:L.tgov1.n
        dp_k = Int(L.tgov1.diff_ptr[k])
        ap_k = dd + Int(L.tgov1.alg_ptr[k])
        T3 = L.tgov1.T3[k]
        # dx1/dt row: ∂/∂x1 = -1/T3
        @test J[dp_k, dp_k] ≈ -1.0 / T3
        # alg row: p_m = ... - p_m → ∂/∂p_m = -1
        @test J[ap_k, ap_k] ≈ -1.0
    end
end

# -----------------------------------------------------------------------
# SEXS
# -----------------------------------------------------------------------

@testset "SEXS residual ≈ 0 at z0 after init" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_SEXS.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    @test L.sexs.n >= 1

    n = length(dp.zvec)
    f = zeros(n)
    GradPower.sexs_residual_batch!(f, dp.zvec, dp.pvec, L.sexs)

    max_err = 0.0
    for k in 1:L.sexs.n
        dp_k = Int(L.sexs.diff_ptr[k])
        for j in 0:1
            max_err = max(max_err, abs(f[dp_k + j]))
        end
    end
    @test max_err < 1e-9
end

@testset "SEXS Jacobian sparsity complete" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_SEXS.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    J = GradPower.preallocate_jacobian(ps)

    for k in 1:L.sexs.n
        for slot in 1:GradPower.SEXS_JAC_NENTRIES
            pos = L.sexs.jac_pos[k, slot]
            # vs slots are 0 when no PSS is attached
            if slot in (GradPower.J_SX_R1_vs, GradPower.J_SX_R2_vs) && L.sexs.vs_idx[k] == 0
                @test pos == 0
            else
                @test pos != 0
            end
        end
    end

    # Spot-check: TE diagonal
    fill!(J.nzval, 0.0)
    GradPower.sexs_jacobian_batch!(J, dp.zvec, dp.pvec, L.sexs)

    for k in 1:L.sexs.n
        dp_k = Int(L.sexs.diff_ptr[k])
        TE = L.sexs.TE[k]
        @test J[dp_k + 1, dp_k + 1] ≈ -1.0 / TE
    end
end

# -----------------------------------------------------------------------
# ESDC1A
# -----------------------------------------------------------------------

@testset "ESDC1A residual ≈ 0 at z0 after init" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_ESDC1A.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    @test L.esdc1a.n >= 1

    n = length(dp.zvec)
    f = zeros(n)
    GradPower.esdc1a_residual_batch!(f, dp.zvec, dp.pvec, L.esdc1a)

    max_err = 0.0
    for k in 1:L.esdc1a.n
        dp_k = Int(L.esdc1a.diff_ptr[k])
        for j in 0:2
            max_err = max(max_err, abs(f[dp_k + j]))
        end
    end
    @test max_err < 1e-9
end

@testset "ESDC1A Jacobian sparsity complete" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_ESDC1A.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    J = GradPower.preallocate_jacobian(ps)

    for k in 1:L.esdc1a.n
        for slot in 1:GradPower.ESDC1A_JAC_NENTRIES
            pos = L.esdc1a.jac_pos[k, slot]
            # vs slot is 0 when no PSS is attached
            if slot == GradPower.J_EX_R1_vs && L.esdc1a.vs_idx[k] == 0
                @test pos == 0
            else
                @test pos != 0
            end
        end
    end

    # Spot-check
    fill!(J.nzval, 0.0)
    GradPower.esdc1a_jacobian_batch!(J, dp.zvec, dp.pvec, L.esdc1a)

    for k in 1:L.esdc1a.n
        dp_k = Int(L.esdc1a.diff_ptr[k])
        Ta = L.esdc1a.Ta[k]
        # vr1 row: ∂f/∂vr1 = -1/Ta
        @test J[dp_k, dp_k] ≈ -1.0 / Ta
    end
end

# -----------------------------------------------------------------------
# IEEEST
# -----------------------------------------------------------------------

@testset "IEEEST residual ≈ 0 at z0 after init" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_IEEEST.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    @test L.ieeest.n >= 1

    dd = ps.dynamic.diff_dim
    n = length(dp.zvec)
    f = zeros(n)
    GradPower.ieeest_residual_batch!(f, dp.zvec, dp.pvec, L.ieeest, dd)

    max_diff = 0.0
    max_alg  = 0.0
    for k in 1:L.ieeest.n
        dp_k = Int(L.ieeest.diff_ptr[k])
        for j in 0:6
            max_diff = max(max_diff, abs(f[dp_k + j]))
        end
        ap_k = dd + Int(L.ieeest.alg_ptr[k])
        max_alg = max(max_alg, abs(f[ap_k]))
    end
    @test max_diff < 1e-9
    @test max_alg  < 1e-9
end

@testset "IEEEST Jacobian sparsity complete" begin
    ps = from_psse(joinpath(EX_DK, "2bus.raw"), joinpath(EX_DK, "2bus_IEEEST.dyr"))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps)
    GradPower.initialize_dynamics!(dp, ps)

    L = ps.dynamic.layout
    J = GradPower.preallocate_jacobian(ps)
    dd = ps.dynamic.diff_dim

    for k in 1:L.ieeest.n
        for slot in 1:GradPower.IEEEST_JAC_NENTRIES
            pos = L.ieeest.jac_pos[k, slot]
            # Allow 0 for optional omega slot when w_idx == 0
            if pos == 0 && L.ieeest.w_idx[k] == 0
                continue
            end
            @test pos != 0
        end
    end

    # Spot-check
    fill!(J.nzval, 0.0)
    GradPower.ieeest_jacobian_batch!(J, dp.zvec, dp.pvec, L.ieeest, dd)

    for k in 1:L.ieeest.n
        dp_k = Int(L.ieeest.diff_ptr[k])
        ap_k = dd + Int(L.ieeest.alg_ptr[k])
        T6 = L.ieeest.T6[k]
        # ds6/dt = (KS*y4 - s6)/T6 → ∂/∂s6 = -1/T6
        @test J[dp_k + 6, dp_k + 6] ≈ -1.0 / T6
        # Alg row: vs = (T5/T6)*(KS*y4 - s6) → ∂/∂vs = ... but the alg
        # row has vs on LHS, so the diagonal should not be 0
        @test J[ap_k, ap_k] != 0.0
    end
end

@testset "IEEEST zero time-constant bypass and parameter validation" begin
    # Parameter validation rejects non-bypass zero denominators and unsupported modes
    @test_throws ArgumentError GradPower.IEEEST(1, "1", 2, 0, 1.0, 0.01, 0.0, 0.0, 1.0, 0.1, 0.0, 0.02, 0.0, 0.0, 1.65, 1.65, 3.0, 0.1, -0.1, 0.0, 0.0)
    @test_throws ArgumentError GradPower.IEEEST(1, "1", 1, 0, 1.0, 0.0,  0.0, 0.0, 1.0, 0.1, 0.0, 0.02, 0.0, 0.0, 1.65, 1.65, 3.0, 0.1, -0.1, 0.0, 0.0)
    @test_throws ArgumentError GradPower.IEEEST(1, "1", 1, 0, 1.0, 0.01, 0.5, 0.0, 1.0, 0.1, 0.0, 0.02, 0.0, 0.0, 1.65, 1.65, 3.0, 0.1, -0.1, 0.0, 0.0)
    @test_throws ArgumentError GradPower.IEEEST(1, "1", 1, 0, 1.0, 0.01, 0.0, 0.0, 1.0, 0.1, 1.0, 0.0,  0.0, 0.0, 1.65, 1.65, 3.0, 0.1, -0.1, 0.0, 0.0)
    @test_throws ArgumentError GradPower.IEEEST(1, "1", 1, 0, 1.0, 0.01, 0.0, 0.0, 1.0, 0.1, 0.0, 0.02, 1.0, 0.0, 1.65, 1.65, 3.0, 0.1, -0.1, 0.0, 0.0)
    @test_throws ArgumentError GradPower.IEEEST(1, "1", 1, 0, 1.0, 0.01, 0.0, 0.0, 1.0, 0.1, 0.0, 0.02, 0.0, 0.0, 1.65, 0.0,  3.0, 0.1, -0.1, 0.0, 0.0)

    # ACTIVSg500-style IEEEST parameters (A3=A4=0, T3=T4=0, T1=10, T2=0.02):
    # verify exact zero preservation, KA parity, frozen bypassed states, and clean damping.
    dyr_str = """
    1 'GENROU' 1  6.5  0.035  0.6  0.05  3.0  0.0  1.8  1.7  0.3  0.55  0.25  0.2  0.0  0.0 /
    1 'SEXS'   1  0.1  8.0  100.0  0.05  -4.0  5.0 /
    1 'IEEEST' 1  1  0  1.013  0.013  0  0  1.013  0.113  10  0.02  0  0  1.65  1.65  3  0.1  -0.1  0  0 /
    """
    mktemp() do path, io
        write(io, dyr_str)
        close(io)
        ps = from_psse(joinpath(EX_DK, "2bus.raw"), path)
        GradPower.build_network!(ps)
        GradPower.runpf!(ps)
        dp = GradPower.DynamicProblem(ps)
        GradPower.initialize_dynamics!(dp, ps)

        L = ps.dynamic.layout
        @test L.ieeest.n == 1
        @test L.ieeest.A3[1] == 0.0
        @test L.ieeest.A4[1] == 0.0
        @test L.ieeest.T3[1] == 0.0
        @test L.ieeest.T4[1] == 0.0

        # KA CPU wrapper matches plain-loop residual and Jacobian at a perturbed state
        dyn = ps.dynamic::GradPower.PowerSystemDynamics
        net = ps.network::GradPower.Network
        z_pert = copy(dp.zvec)
        dp_k = Int(L.ieeest.diff_ptr[1])
        z_pert[dp_k] = 0.01
        z_pert[dp_k + 1] = -0.02
        z_pert[Int(L.ieeest.w_idx[1])] = 0.002

        f1 = zeros(length(z_pert))
        GradPower._rhs_fun_batched!(f1, z_pert, dp.uvec, dp.pvec, dyn, net.ybus_real, L)
        inj_meta = GradPower.InjectionMeta(L)
        inj = zeros(2 * inj_meta.n_total)
        f2 = zeros(length(z_pert))
        GradPower._rhs_fun_ka_cpu!(f2, z_pert, dp.uvec, dp.pvec, inj, dyn, net.ybus_real, L, inj_meta)
        @test maximum(abs, f1 - f2) <= 1e-14

        J1 = GradPower.preallocate_jacobian(ps)
        J2 = GradPower.preallocate_jacobian(ps)
        fill!(J1.nzval, 0.0)
        GradPower._rhs_jac_batched!(J1, z_pert, dp.uvec, dp.pvec, dyn, net.ybus_real, L)
        fill!(J2.nzval, 0.0)
        GradPower._rhs_jac_ka_cpu!(J2, z_pert, dp.uvec, dp.pvec, dyn, net.ybus_real, L)
        @test maximum(abs, J1.nzval - J2.nzval) == 0.0

        # Integration keeps bypassed states (s2, s3, s5) identically 0 and damps cleanly
        # without the spurious 5 Hz resonance from clamping A3=A4=0 to 0.001.
        add_event!(ps, ContingencyEvent(1, 10.0, 0.2, 0.25))
        tvec, traj = integrate!(dp, ps, 3.0; dt=1.0/120.0)
        @test all(isfinite, traj)
        @test maximum(abs, @view traj[dp_k + 2, :]) == 0.0   # F2_x1 bypassed
        @test maximum(abs, @view traj[dp_k + 3, :]) == 0.0   # F2_x2 bypassed
        @test maximum(abs, @view traj[dp_k + 5, :]) == 0.0   # LL2_x bypassed
        # PSS output responds actively during the transient and damps by t = 3 s
        vs_row = dyn.diff_dim + Int(L.ieeest.alg_ptr[1])
        @test maximum(abs, @view traj[vs_row, :]) > 1e-4
        @test abs(traj[vs_row, end]) < 1e-3 * maximum(abs, @view traj[vs_row, :])

        # Monolithic and Schur agree to machine precision
        dp2 = GradPower.DynamicProblem(ps)
        GradPower.initialize_dynamics!(dp2, ps)
        _, traj_schur = integrate!(dp2, ps, 3.0; dt=1.0/120.0, solver=:schur)
        @test maximum(abs, traj .- traj_schur) < 1e-11
    end
end
