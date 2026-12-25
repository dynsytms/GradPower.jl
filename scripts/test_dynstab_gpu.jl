# Equivalence tests for the batched device path of the data generation.
#
#   julia --project=<env with SparseDirectSolver> scripts/test_dynstab_gpu.jl
#
# `simulate_batch` must give, for every scenario of a batch, what
# `simulate_sample` gives for that scenario alone: the same saved columns and
# times, the same labels, and trajectories equal to solver tolerance. Runs on
# the KernelAbstractions CPU backend, so no GPU is needed; set DYNSTAB_TEST_DEVICE
# to `cuda` or `oneapi` (with the GPU packages installed) to run it on a GPU.

using Test
using GradPower
import SparseDirectSolver

# imported, not `using`'d: CUDA exports `attributes`, which clashes with HDF5's
const TEST_DEVICE = get(ENV, "DYNSTAB_TEST_DEVICE", "ka-cpu")
TEST_DEVICE == "cuda" && @eval import CUDA
TEST_DEVICE == "oneapi" && @eval import oneAPI

include(joinpath(@__DIR__, "dynstab_io.jl"))
include(joinpath(@__DIR__, "dynstab_gpu.jl"))
include(joinpath(@__DIR__, "dynstab_manifest.jl"))

const TRAJ_TOL = 1e-6
const BOOL_LABELS = ("stable", "settled", "diverged", "terminated_early")

function reference(dprob, sys, z0, sc, t_final; kw...)
    empty!(sys.dynamic.events)
    dprob.zvec .= z0
    GradPower.add_event!(sys, GradPower.ContingencyEvent(sc.fault_bus_internal, sc.r_fault, sc.t_on, sc.t_off))
    return simulate_sample(dprob, sys, t_final; kw...)
end

@testset "batched device path == one scenario at a time ($TEST_DEVICE)" begin
    case = Dict("raw" => "examples/IEEE39.raw", "dyr" => "examples/IEEE39_gov.dyr")
    sys, _ = build_system(case)
    dprob, _ = initialized_problem(sys)
    z0 = copy(dprob.zvec)
    dt = 1 / 120
    tf = 3.0
    device = DynstabDevice(TEST_DEVICE; batch_size = 8, linear_solver = GradPower.SparseDirectSolverBackend())
    label_kw = (angle_sep_threshold = deg2rad(180.0), tail_fraction = 0.2, decay_ratio = 0.5)

    # (PSS/E bus, r_fault) per scenario; the 0.6 s batch holds two scenarios that
    # lose synchronism next to two that do not
    batches = ((0.1, [(16, 0.01), (1, 0.05), (26, 0.01), (4, 0.2)]),
               (0.6, [(16, 0.001), (26, 0.001), (1, 0.05), (4, 0.2)]))
    n_stable = 0; n_unstable = 0; n_stopped = 0
    for (dur, specs) in batches, mode in (:all_states, :derived_channels), ds in (1, 3),
        early in (nothing, deg2rad(360.0))
        scs = [Scenario(1, 1.0, 0, sys.busmap[b], b, rf, 0.2, 0.2 + dur) for (b, rf) in specs]
        kw = (; dt, downsample = ds, output_mode = mode, early_stop_sep = early, label_kw...)
        refs = [reference(dprob, sys, z0, sc, tf; kw...) for sc in scs]
        dprob.zvec .= z0
        out = simulate_batch(device, dprob, sys, scs, tf; kw...)
        @test dprob.zvec == z0                       # the operating point is not modified
        @test isempty(sys.dynamic.events)
        @test length(out) == length(scs)
        series = mode === :all_states ? ("states",) : ("bus_vm", "bus_va", "gen_delta", "gen_omega")
        for ((ch, m), (ch_ref, m_ref)) in zip(out, refs)
            @test keys(ch) == keys(ch_ref)
            @test keys(m) == keys(m_ref)
            @test ch["T"] == ch_ref["T"]
            @test ch["time"] == ch_ref["time"]
            @test ch["output_mode"] == ch_ref["output_mode"]
            for key in series
                @test size(ch[key]) == size(ch_ref[key])
                @test eltype(ch[key]) == eltype(ch_ref[key])
                @test maximum(abs, Float64.(ch[key]) .- Float64.(ch_ref[key])) < TRAJ_TOL
            end
            mode === :all_states && @test ch["state_schema"] == ch_ref["state_schema"]
            for key in BOOL_LABELS
                haskey(m_ref, key) && @test m[key] == m_ref[key]
            end
            for key in ("max_angle_sep_deg", "final_angle_sep_deg", "initial_sep_deg", "max_freq_dev", "t_stop")
                haskey(m_ref, key) || continue
                @test isapprox(m[key], m_ref[key]; rtol = 1e-6, atol = 1e-9)
            end
            @test isequal(m["tail_peak_ratio"], m_ref["tail_peak_ratio"]) ||
                  isapprox(m["tail_peak_ratio"], m_ref["tail_peak_ratio"]; rtol = 1e-6)
            haskey(m_ref, "stop_reason") && @test m["stop_reason"] == m_ref["stop_reason"]
            if early === nothing && mode === :all_states && ds == 1
                m_ref["stable"] ? (n_stable += 1) : (n_unstable += 1)
            end
            early !== nothing && m_ref["terminated_early"] && (n_stopped += 1)
        end
    end
    @test n_stable > 0 && n_unstable > 0            # both classes covered
    @test n_stopped > 0                             # early termination exercised

    # scenarios of one batch must share the fault timing
    mixed = [Scenario(1, 1.0, 0, sys.busmap[16], 16, 0.01, 0.2, 0.3),
             Scenario(1, 1.0, 0, sys.busmap[16], 16, 0.01, 0.2, 0.4)]
    @test_throws ErrorException simulate_batch(device, dprob, sys, mixed, 1.0; dt)
    @test_throws ErrorException simulate_batch(device, dprob, sys, mixed[1:1], 1.0; dt,
                                               early_stop_sep = deg2rad(90.0))
    @test isempty(simulate_batch(device, dprob, sys, Scenario[], 1.0; dt))
end

@testset "batch grouping" begin
    sc(draw, bus, rf, ton, toff) = Scenario(1, 1.0, draw, bus, bus, rf, ton, toff)
    scs = [sc(0, 1, 0.01, 0.2, 0.3), sc(0, 2, 0.01, 0.2, 0.3), sc(0, 1, 0.01, 0.2, 0.4),
           sc(1, 1, 0.01, 0.2, 0.3), sc(0, 3, 0.05, 0.2, 0.3), sc(0, 4, 0.05, 0.2, 0.3),
           sc(0, 5, 0.05, 0.2, 0.3)]
    for bs in (1, 2, 3, 64)
        groups = batch_groups(scs, bs)
        @test sort(reduce(vcat, groups)) == collect(1:length(scs))      # every scenario once
        @test all(g -> length(g) <= bs, groups)
        for g in groups
            @test length(unique((scs[i].load_draw, scs[i].t_on, scs[i].t_off) for i in g)) == 1
        end
    end
    @test batch_groups(scs, 64) == [[1, 2, 5, 6, 7], [3], [4]]
    @test batch_groups(scs, 2) == [[1, 2], [5, 6], [7], [3], [4]]
    @test isempty(batch_groups(Scenario[], 4))
    @test_throws ErrorException DynstabDevice("ka-cpu"; batch_size = 0)
    @test_throws ErrorException DynstabDevice("gpu")
end

@testset "rank and world size from the launcher" begin
    vars = ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "PMI_RANK", "PMI_SIZE", "PALS_RANKID",
            "PALS_NRANKS", "SLURM_PROCID", "SLURM_NTASKS", "RANK", "WORLD_SIZE")
    # every launcher variable unset, except the given ones
    env(pairs...) = [v => get(Dict{String,String}(pairs...), v, nothing) for v in vars]
    withenv(env()...) do
        @test get_rank_size() == (0, 1)
    end
    withenv(env("PMI_RANK" => "3", "PMI_SIZE" => "8")...) do
        @test get_rank_size() == (3, 8)
    end
    withenv(env("PALS_RANKID" => "5", "WORLD_SIZE" => "12")...) do     # Aurora: no PALS size variable
        @test get_rank_size() == (5, 12)
    end
    withenv(env("PALS_RANKID" => "5")...) do
        @test_throws ErrorException get_rank_size()                   # not (5, 1)
    end
    withenv(env("PALS_RANKID" => "0")...) do
        @test_throws ErrorException get_rank_size()                   # not (0, 1): rank 0 would do everything
    end
    withenv(env("RANK" => "1", "WORLD_SIZE" => "2")...) do
        @test get_rank_size() == (1, 2)
    end
    withenv(env("PMI_RANK" => "4", "PMI_SIZE" => "4")...) do
        @test_throws ErrorException get_rank_size()
    end
end

@testset "manifest" begin
    mktempdir() do root
        cfg = joinpath(root, "sweep.toml")
        write(cfg, "output_root = \"x\"\n")
        mkpath(joinpath(root, "c"))
        info = Dict("device" => "ka-cpu", "device_index" => -1, "batch_size" => 8, "solver" => "default")
        shard(rank, n, ns) = begin
            path = joinpath(root, "c", "c_rank000$rank.h5")
            write(path, "shard $rank")
            Dict{String,Any}("case" => "c", "file" => path, "n_samples" => n, "n_stable" => ns,
                             "n_unstable" => n - ns, "n_terminated_early" => 1, "n_cpu_fallback" => 0,
                             "walltime_s" => 1.5)
        end
        write_manifest_part(root, 0, 2, info, [shard(0, 5, 2)], 3.0)
        @test_throws ErrorException write_manifest(root, cfg)          # rank 1 is missing
        write_manifest_part(root, 1, 2, info, [shard(1, 4, 3)], 4.0)
        path = write_manifest(root, cfg)
        txt = read(path, String)
        @test filesize(path) < 100_000
        @test occursin("\"n_samples\": 9", txt)
        @test occursin("\"n_stable\": 5", txt) && occursin("\"n_unstable\": 4", txt)
        @test occursin("\"n_shards\": 2", txt) && occursin("\"world_size\": 2", txt)
        @test occursin("\"walltime_s\": 4.0", txt) && occursin("\"rank_seconds\": 7.0", txt)
        @test occursin("\"sweep_sha256\": \"$(sha256_file(cfg))\"", txt)
        @test occursin("\"sha256\": \"$(sha256_file(joinpath(root, "c", "c_rank0001.h5")))\"", txt)
        @test occursin("\"file\": \"c/c_rank0000.h5\"", txt)
        @test occursin("\"schema_version\": $EXPORT_SCHEMA_VERSION", txt)
        # parts that disagree on the run settings are refused
        write_manifest_part(root, 1, 2, merge(info, Dict("batch_size" => 16)), [shard(1, 4, 3)], 4.0)
        @test_throws ErrorException write_manifest(root, cfg)
    end
    mktempdir() do root
        @test_throws ErrorException write_manifest(root, joinpath(root, "missing.toml"))   # nothing generated
    end
end
