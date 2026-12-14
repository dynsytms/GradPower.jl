# Per-scenario resistive bus faults on the batched GPU integrators
# (`set_scenario_faults!`): every scenario of a batch has its own fault bus,
# resistance and on/off times, and must reproduce CPU `integrate!` with that
# single ContingencyEvent. Runnable standalone:
#
#   julia --project=<env with GradPower, CUDA, CUDSS, SparseDirectSolver, Test> \
#       test/test_gpu_scenario_faults.jl
#
# Set GP_SKIP_ACTIVSG2000=1 to skip the large case (needs the derived RAW/DYR
# under ../cases, see ACTIVSG_RAW / ACTIVSG_DYR below; skipped if absent).

using Test, GradPower, LinearAlgebra, Printf

const SF_HAS_CUDA_DEVICE = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

const SF_GPU_SOLVERS = GradPower.AbstractDirectSolverBackend[]
if SF_HAS_CUDA_DEVICE
    try
        @eval using CUDSS
        push!(SF_GPU_SOLVERS, CUDSSBackend())
    catch err
        @info "CUDSS.jl not available — skipping CUDSSBackend" err
    end
    try
        @eval using SparseDirectSolver
        push!(SF_GPU_SOLVERS, SparseDirectSolverBackend())
    catch err
        @info "SparseDirectSolver.jl not available — skipping SparseDirectSolverBackend" err
    end
end
const SF_HAS_CUDA = SF_HAS_CUDA_DEVICE && !isempty(SF_GPU_SOLVERS)
SF_HAS_CUDA || @info "No CUDA device or GPU direct solver — skipping per-scenario fault tests"

const SF_EXAMPLES = joinpath(@__DIR__, "..", "examples")
const ACTIVSG_RAW = get(ENV, "GP_ACTIVSG2000_RAW",
    joinpath(@__DIR__, "..", "..", "cases", "derived", "ACTIVSg2000_mbasefix.RAW"))
const ACTIVSG_DYR = get(ENV, "GP_ACTIVSG2000_DYR",
    joinpath(@__DIR__, "..", "..", "cases", "ACTIVSg2000_dynamics.dyr"))

function _sf_case(raw, dyr; kw...)
    ps = from_psse(raw, dyr; kw...)
    GradPower.build_network!(ps); GradPower.runpf!(ps)
    dp = GradPower.DynamicProblem(ps); GradPower.initialize_dynamics!(dp, ps)
    return ps, dp
end

# Parameter vector with the ZIP loads scaled by `s` (a different operating
# condition per scenario; the state starts from the base equilibrium).
function _sf_scaled_p(ps, p0, s)
    p = copy(p0)
    zl = ps.dynamic.layout.zipload
    for k in 1:zl.n, o in (0, 1, 7, 8)   # pl, ql, yreal, yimag
        p[Int(zl.par_ptr[k]) + o] *= s
    end
    return p
end

# CPU reference per scenario: integrate! with its own single ContingencyEvent
# (CPU needs a finite toff: "never cleared" is a toff beyond tf there).
function _sf_cpu_refs(ps, dp, z0, ps_rows, faults, tf, dt, save_every)
    bus, r, ton, toff = faults
    refs = map(eachindex(bus)) do m
        empty!(ps.dynamic.events)
        isfinite(ton[m]) && GradPower.add_event!(ps, ContingencyEvent(bus[m], r[m], ton[m],
                                                                     min(toff[m], 1e6)))
        dp.zvec .= z0; dp.pvec .= ps_rows[m]
        integrate!(dp, ps, tf; dt, save_every)[2]
    end
    empty!(ps.dynamic.events)
    dp.zvec .= z0
    return refs
end

# Run every integrator x backend on the batch and compare per scenario.
function _sf_check_all(ps, dp, z0, prows, faults, refs, tf, dt, save_every, tol, label)
    ext = Base.get_extension(GradPower, :GradPowerCUDAExt)
    M = length(faults[1])
    for ls in SF_GPU_SOLVERS
        gbl = ext.GpuBatchedLayout(dp, ps, M; linear_solver = ls)
        pm = CuMatrix(permutedims(reduce(hcat, prows)))
        z0m = CuMatrix(permutedims(repeat(z0, 1, M)))
        ext.set_scenario_faults!(gbl, ps, faults...)
        for (iname, integ) in (("cudss", ext.integrate_gpu_cudss!),
                               ("schur_cudss", ext.integrate_gpu_schur_cudss!))
            copyto!(gbl.z, z0m); copyto!(gbl.p, pm)
            local tr
            t = @elapsed begin
                _, tr = integ(gbl, ps, tf; dt, save_every)
            end
            errs = [maximum(abs.(tr[m] .- refs[m])) for m in 1:M]
            @printf("  %-10s %-12s %-26s max err %.2e (per scenario: %s)  %.1f s\n",
                    label, iname, nameof(typeof(ls)), maximum(errs),
                    join((@sprintf("%.0e", e) for e in errs), " "), t)
            @testset "$label $iname $(nameof(typeof(ls)))" begin
                for m in 1:M
                    @test errs[m] < tol
                end
            end
        end
        gbl = nothing; GC.gc(); CUDA.reclaim()   # large case: free before the next layout
    end
end

@testset "GPU per-scenario faults" begin

@testset "IEEE39: mixed buses, r, ton, toff, operating points" begin
    SF_HAS_CUDA || return
    ps, dp = _sf_case(joinpath(SF_EXAMPLES, "IEEE39.raw"), joinpath(SF_EXAMPLES, "IEEE39_gov.dyr"))
    z0 = copy(dp.zvec); p0 = copy(dp.pvec)
    tf, dt = 1.0, 1 / 240
    #            same bus, two clearings   unfaulted
    bus  = [ 16,    16,   4,    1,    25,   29,  16]
    r    = [0.01, 0.01, 0.05,  0.3, 0.002, 0.02, 0.01]
    ton  = [0.10, 0.10, 0.15,  Inf, 0.05, 0.20, 0.10]
    toff = [0.20, 0.25, 0.30,  Inf, 0.15, Inf,  0.10]   # last: on and off at one step
    M = length(bus)
    prows = [_sf_scaled_p(ps, p0, 1 + 0.02 * (m - 1)) for m in 1:M]
    refs = _sf_cpu_refs(ps, dp, z0, prows, (bus, r, ton, toff), tf, dt, 1)
    dp.pvec .= p0
    _sf_check_all(ps, dp, z0, prows, (bus, r, ton, toff), refs, tf, dt, 1, 1e-6, "IEEE39")
end

@testset "shared events unchanged; API guards" begin
    SF_HAS_CUDA || return
    ext = Base.get_extension(GradPower, :GradPowerCUDAExt)
    ps, dp = _sf_case(joinpath(SF_EXAMPLES, "IEEE39.raw"), joinpath(SF_EXAMPLES, "IEEE39_gov.dyr"))
    z0 = copy(dp.zvec)
    tf, dt = 0.6, 1 / 240
    GradPower.add_event!(ps, ContingencyEvent(16, 0.01, 0.1, 0.2))
    ref = integrate!(dp, ps, tf; dt)[2]; dp.zvec .= z0
    for ls in SF_GPU_SOLVERS
        M = 3
        gbl = ext.GpuBatchedLayout(dp, ps, M; linear_solver = ls)   # events before the layout
        z0m = copy(gbl.z)
        for integ in (ext.integrate_gpu_cudss!, ext.integrate_gpu_schur_cudss!)
            copyto!(gbl.z, z0m)
            _, tr = integ(gbl, ps, tf; dt)
            @test all(maximum(abs.(tr[m] .- ref)) < 1e-6 for m in 1:M)
        end
        # shared events + per-scenario faults: refused
        ext.set_scenario_faults!(gbl, ps, fill(4, M), fill(0.02, M), fill(0.1, M), fill(0.2, M))
        for integ in (ext.integrate_gpu_cudss!, ext.integrate_gpu_schur_cudss!,
                      ext.integrate_gpu_shared!)
            copyto!(gbl.z, z0m)
            @test_throws ArgumentError integ(gbl, ps, tf; dt)
        end
        # cleared: the shared path is back, identical to before
        ext.clear_scenario_faults!(gbl)
        copyto!(gbl.z, z0m)
        _, tr = ext.integrate_gpu_cudss!(gbl, ps, tf; dt)
        @test all(maximum(abs.(tr[m] .- ref)) < 1e-6 for m in 1:M)
        # argument checks
        @test_throws DimensionMismatch ext.set_scenario_faults!(gbl, ps, [4], [0.02], [0.1], [0.2])
        @test_throws ArgumentError ext.set_scenario_faults!(gbl, ps, fill(4, M), fill(0.02, M),
                                                            fill(0.0, M), fill(0.2, M))   # ton <= 0
        @test_throws ArgumentError ext.set_scenario_faults!(gbl, ps, fill(4, M), fill(0.0, M),
                                                            fill(0.1, M), fill(0.2, M))   # r = 0
        @test_throws ArgumentError ext.set_scenario_faults!(gbl, ps, fill(4, M), fill(0.02, M),
                                                            fill(0.2, M), fill(0.1, M))   # toff < ton
        @test_throws ArgumentError ext.set_scenario_faults!(gbl, ps, fill(999, M), fill(0.02, M),
                                                            fill(0.1, M), fill(0.2, M))   # bus
        @test gbl.scenario_faults[] === nothing
        # ton before the first step is refused at integration time
        empty!(ps.dynamic.events)
        ext.set_scenario_faults!(gbl, ps, fill(4, M), fill(0.02, M), fill(1e-4, M), fill(0.2, M))
        @test_throws ArgumentError ext.integrate_gpu_cudss!(gbl, ps, tf; dt)
        ext.clear_scenario_faults!(gbl)
        GradPower.add_event!(ps, ContingencyEvent(16, 0.01, 0.1, 0.2))
    end
    empty!(ps.dynamic.events)
end

@testset "ACTIVSg2000: mixed buses, r, ton, toff" begin
    SF_HAS_CUDA || return
    if get(ENV, "GP_SKIP_ACTIVSG2000", "0") == "1" || !isfile(ACTIVSG_RAW) || !isfile(ACTIVSG_DYR)
        @info "ACTIVSg2000 per-scenario fault test skipped"
        return
    end
    ps, dp = _sf_case(ACTIVSG_RAW, ACTIVSG_DYR; static_gen_mode = :load)
    z0 = copy(dp.zvec); p0 = copy(dp.pvec)
    tf, dt, every = 1.5, 1 / 480, 4
    b(ext_no) = ps.busmap[ext_no]
    ext_buses = sort!(collect(keys(ps.busmap)))
    pick = ext_buses[round.(Int, range(1, length(ext_buses), length = 6))]
    #        same bus, two clearings                          unfaulted
    bus  = b.([pick[1], pick[1], pick[2], pick[3], pick[4], pick[5], pick[6], pick[2]])
    r    = [0.01,  0.01,  0.02,  0.005, 0.05,  0.01,  0.03,  0.02]
    ton  = [0.10,  0.10,  0.05,  0.20,  0.10,  0.15,  0.10,  Inf]
    toff = [0.18,  0.25,  0.15,  0.30,  0.35,  0.25,  0.20,  Inf]
    M = length(bus)
    prows = [copy(p0) for _ in 1:M]
    t = @elapsed refs = _sf_cpu_refs(ps, dp, z0, prows, (bus, r, ton, toff), tf, dt, every)
    @printf("  ACTIVSg2000: %d unknowns, CPU references in %.0f s\n", length(z0), t)
    _sf_check_all(ps, dp, z0, prows, (bus, r, ton, toff), refs, tf, dt, every, 1e-6, "ACTIVSg2000")
end

end # @testset "GPU per-scenario faults"
