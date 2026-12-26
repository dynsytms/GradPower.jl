#!/usr/bin/env julia
# Dynamic-stability data generation driver.
#
# Reads a data generation config, enumerates fault scenarios, shards them round-robin across MPI ranks, solves with GradPower
# writes compressed HDF5 consumed in a schema compatible with Lumina
#
# Usage:
#   julia --project=scripts scripts/generate_dynamics.jl <config.toml> [options]
#
#   --dry-run          enumerate the scenarios, simulate nothing
#   --device D         cpu (default) | cuda | oneapi | ka-cpu
#                      cpu: one scenario at a time with `integrate!` (KLU).
#                      cuda / oneapi: batches of scenarios on one GPU
#                      (`integrate_gpu_shared_multi!`); needs CUDA.jl + CUDSS.jl
#                      and/or SparseDirectSolver.jl, or oneAPI.jl +
#                      SparseDirectSolver.jl, in the active project.
#                      ka-cpu: the batched path on the KernelAbstractions CPU
#                      backend (for testing without a GPU).
#   --batch-size M     scenarios per batch on a device [64]
#   --solver S         default | cudss | sds: sparse direct solver on a device
#   --manifest-only    merge the per-rank manifest parts into manifest.json
#
# Parallelism: launch N copies (e.g. `srun -n N julia ...`); each derives its
# (rank, size) from the environment (mirrors lumina's get_rank_size) and takes
# scenarios[rank+1 : size : end]. With a GPU device, launch one copy per GPU of
# a node: each binds to the GPU of its local rank (see `bind_device!`).
# Every rank writes a manifest part; a single-rank run merges it into
# <output_root>/manifest.json itself, a multi-rank run needs `--manifest-only`
# once all ranks are done.

# Output layout:
#   <output_root>/manifest.json          provenance, counts and SHA-256 per shard
#   <output_root>/<case>/<case>_rank<RRRR>.h5
#     attrs: schema_version, output_mode, case_name, baseMVA, dt, dt_eff, t_final,
#            downsample, n_bus, n_gen, n_branch, n_samples, ...
#     /grid/*            static topology (written once per file)
#     /state_schema/*    row identities for all_states (written once per file)
#     /samples/<idx>/    one fault simulation each
#         attrs: fault_bus_ext, fault_bus_internal, r_fault, t_on, t_off,
#                clearing_time, stable, max_angle_sep_deg, max_freq_dev, ...
#         time          [T] f64 (actual saved integration times)
#         states        [length(z), T] f64 (all_states, the default)
#       or, with output_mode = "derived_channels":
#         bus_vm,bus_va  [n_bus, T] f32
#         gen_delta,gen_omega [n_gen, T] f32

using GradPower
using HDF5
using Printf
import TOML
import Dates

include(joinpath(@__DIR__, "dynstab_io.jl"))
include(joinpath(@__DIR__, "dynstab_gpu.jl"))
include(joinpath(@__DIR__, "dynstab_manifest.jl"))

const USAGE = "usage: julia --project=scripts scripts/generate_dynamics.jl <config.toml> " *
              "[--dry-run] [--device cpu|cuda|oneapi|ka-cpu] [--batch-size M] " *
              "[--solver default|cudss|sds] [--manifest-only]"

# `--key value` / `--key=value` options and flags after the config path.
function parse_cli(argv)
    opts = Dict{String,String}("device" => "cpu", "batch-size" => "64", "solver" => "default")
    flags = Set{String}()
    i = 2
    while i <= length(argv)
        a = argv[i]
        startswith(a, "--") || error("unexpected argument '$a'\n$USAGE")
        key, val = occursin('=', a) ? String.(split(a[3:end], '=', limit = 2)) : (a[3:end], nothing)
        if key in ("dry-run", "manifest-only")
            push!(flags, key)
        elseif haskey(opts, key)
            if val === nothing
                i += 1
                i <= length(argv) || error("--$key needs a value")
                val = String(argv[i])
            end
            opts[key] = val
        else
            error("unknown option --$key\n$USAGE")
        end
        i += 1
    end
    opts["device"] in ("cpu", "cuda", "oneapi", "ka-cpu") ||
        error("--device must be cpu, cuda, oneapi or ka-cpu, got '$(opts["device"])'")
    opts["solver"] in ("default", "cudss", "sds") ||
        error("--solver must be default, cudss or sds, got '$(opts["solver"])'")
    return opts, flags
end

const CLI_OPTS, CLI_FLAGS = isempty(ARGS) ? (Dict("device" => "cpu", "batch-size" => "64", "solver" => "default"), Set{String}()) :
                                            parse_cli(ARGS)
const DEVICE_NAME = CLI_OPTS["device"]
const SIMULATES = !isempty(ARGS) && isempty(CLI_FLAGS)

# The GPU packages are loaded at top level, and only when a device will be used.
# They are imported, not `using`'d: their exported names are not needed here, and
# CUDA exports `attributes`, which would make HDF5's `attributes` ambiguous.
if SIMULATES && DEVICE_NAME == "cuda"
    import CUDA
    Base.identify_package("CUDSS") === nothing || @eval import CUDSS
    Base.identify_package("SparseDirectSolver") === nothing || @eval import SparseDirectSolver
elseif SIMULATES && DEVICE_NAME == "oneapi"
    import oneAPI
    import SparseDirectSolver
elseif SIMULATES && DEVICE_NAME == "ka-cpu"
    import SparseDirectSolver
end

function device_solver(name::AbstractString)
    name == "default" && return nothing
    name == "cudss" && return GradPower.CUDSSBackend()
    return GradPower.SparseDirectSolverBackend()
end

function main()
    if isempty(ARGS)
        println(USAGE)
        return
    end
    config_path = ARGS[1]
    dry_run = "dry-run" in CLI_FLAGS
    cfg = TOML.parsefile(config_path)

    rank, world = get_rank_size()

    out_root = haskey(ENV, "DYNSTAB_OUTPUT_ROOT") ?
        ENV["DYNSTAB_OUTPUT_ROOT"] : resolve_path(cfg["output_root"])
    if "manifest-only" in CLI_FLAGS
        path = write_manifest(out_root, config_path)
        @info "wrote $path"
        return
    end

    batch_size = parse(Int, CLI_OPTS["batch-size"])
    device = nothing
    device_index = -1
    if !dry_run && DEVICE_NAME != "cpu"
        gpu_module = DEVICE_NAME == "cuda" ? CUDA : DEVICE_NAME == "oneapi" ? oneAPI : nothing
        device_index = bind_device!(DEVICE_NAME, gpu_module)
        device = DynstabDevice(DEVICE_NAME; batch_size = batch_size,
                               linear_solver = device_solver(CLI_OPTS["solver"]))
        @info "[rank $rank] device $DEVICE_NAME[$device_index], batches of up to $batch_size scenario(s)"
    end
    sim = cfg["sim"]
    dt = Float64(sim["dt"])
    t_final = Float64(sim["t_final"])
    downsample = Int(get(sim, "downsample", 1))
    mode = parse_output_mode(get(sim, "output_mode", "all_states"))
    residual_tol = Float64(get(sim, "residual_tol", 1e-6))
    check_stability = Bool(get(sim, "check_self_stability", true))
    lbl = get(cfg, "label", Dict())
    angle_thr = deg2rad(Float64(get(lbl, "angle_sep_threshold_deg", 180.0)))
    haskey(lbl, "settle_ratio") && error("""
        [label] settle_ratio was removed in schema v3. It selected a
        first-half-vs-second-half damping test that mislabelled 90% of
        ACTIVSg2000's unstable samples; see stability_metrics in
        scripts/dynstab_io.jl. Replace it with tail_fraction (default 0.2)
        and decay_ratio (default 0.5).""")
    tail_fraction = Float64(get(lbl, "tail_fraction", 0.2))
    decay_ratio   = Float64(get(lbl, "decay_ratio", 0.5))
    # Optional early termination on loss of synchronism (off by default).
    early_stop_sep = haskey(sim, "early_stop_deg") ? deg2rad(Float64(sim["early_stop_deg"])) : nothing

    rank == 0 && @info "Building $(length(cfg["cases"])) case system(s)..."
    built   = [build_system(case) for case in cfg["cases"]]
    systems = first.(built)
    bases   = last.(built)
    scenarios = enumerate_scenarios(cfg, systems)

    # round-robin shard index is scenarios[rank+1 : world : end]
    my_scenarios = scenarios[(rank + 1):world:length(scenarios)]

    if rank == 0
        @info "Total scenarios: $(length(scenarios)) across $world rank(s); ~$(length(my_scenarios)) on rank 0."
    end
    if dry_run
        rank == 0 && @info "Dry run: not simulating. Per-case scenario counts:"
        if rank == 0
            for (ci, case) in enumerate(cfg["cases"])
                n = count(s -> s.case_idx == ci, scenarios)
                lams = sort(unique(s.load_scale for s in scenarios if s.case_idx == ci))
                @printf("  %s: %d scenarios, %d load draw(s) in [%.4f, %.4f]\n",
                        case["name"], n, length(lams),
                        isempty(lams) ? NaN : minimum(lams), isempty(lams) ? NaN : maximum(lams))
            end
        end
        return
    end

    by_case = Dict{Int,Vector{Scenario}}()
    for sc in my_scenarios
        push!(get!(by_case, sc.case_idx, Scenario[]), sc)
    end

    t_start = Dates.now()
    label_kw = (angle_sep_threshold=angle_thr, tail_fraction=tail_fraction, decay_ratio=decay_ratio,
                early_stop_sep=early_stop_sep)
    shards = Dict{String,Any}[]
    part = manifest_part_path(out_root, rank)
    isfile(part) && rm(part)          # a part left by an earlier run would describe other files
    for ci in sort(collect(keys(by_case)))
        scs = by_case[ci]
        t_case = time()
        case = cfg["cases"][ci]
        name = case["name"]
        sys = systems[ci]
        base = bases[ci]
        zip_alpha = Float64(get(case, "zip_alpha", 1.0))
        # Group this rank's work by operating point so the power flow and the
        # dynamics initialization are paid once per lambda, not once per fault.
        sort!(scs, by = s -> (s.load_draw, s.fault_bus_internal, s.r_fault, s.t_off))

        case_dir = joinpath(out_root, name)
        mkpath(case_dir)
        out_file = joinpath(case_dir, @sprintf("%s_rank%04d.h5", name, rank))

        # Note: If the lumina heterodata schemas change this export format needs to be updated accordingly:
        h5open(out_file, "w") do fid
            ra = attributes(fid)
            ra["schema_version"] = EXPORT_SCHEMA_VERSION
            ra["output_mode"]    = string(mode)
            ra["case_name"]      = name
            ra["baseMVA"]        = sys.baseMVA
            ra["dt"]             = dt
            ra["dt_eff"]         = dt * downsample
            ra["t_final"]        = t_final
            ra["downsample"]     = downsample
            early_stop_sep === nothing || (ra["early_stop_deg"] = rad2deg(early_stop_sep))
            ra["n_bus"]          = length(sys.buses)
            ra["diff_dim"]       = sys.dynamic.diff_dim
            ra["alg_dim"]        = sys.dynamic.alg_dim
            ra["zip_alpha"]      = zip_alpha
            ra["rank"]           = rank
            ra["world_size"]     = world

            write_grid!(fid, sys)

            nwritten = 0
            counts = Dict("stable" => 0, "early" => 0, "fallback" => 0)
            function store!(k, ch, metrics)
                write_sample!(fid, k, scs[k], ch, metrics)
                nwritten += 1
                counts["stable"] += Bool(metrics["stable"])
                counts["early"] += Bool(get(metrics, "terminated_early", false))
            end
            # One scenario with the CPU integrator, from the operating point z0.
            function simulate_cpu(dprob, z0, sc)
                empty!(sys.dynamic.events)
                dprob.zvec .= z0            # every fault starts from this operating point
                GradPower.add_event!(sys,
                    GradPower.ContingencyEvent(sc.fault_bus_internal, sc.r_fault, sc.t_on, sc.t_off))
                # Save all state rows by default, or explicitly requested
                # compact channels. Labels always see every step.
                return simulate_sample(dprob, sys, t_final; dt=dt, downsample=downsample,
                                       output_mode=mode, label_kw...)
            end

            # The scenarios are sorted by operating point: one contiguous range per draw.
            for draw in unique(sc.load_draw for sc in scs)
                ks = findall(sc -> sc.load_draw == draw, scs)
                sc0 = scs[first(ks)]
                # New operating point: rescale, re-solve the power flow, and
                # re-initialize. initialized_problem asserts the equilibrium
                # residual, so a stale operating point fails loudly here.
                apply_load_scale!(sys, base, sc0.load_scale; zip_alpha=zip_alpha,
                                  enforce_q_limits=q_limits_enabled(case))
                empty!(sys.dynamic.events)
                dprob, res = initialized_problem(sys; residual_tol=residual_tol)
                z0 = copy(dprob.zvec)
                @info "[rank $rank] $name: load_draw=$(sc0.load_draw) lambda=$(round(sc0.load_scale, digits=5)) residual=$(res)"

                # Preflight: confirm the equilibrium is actually stable, so
                # we don't generate thousands of samples whose labels are
                # set by a fault-independent unstable mode. See
                # check_self_stability for why this is not hypothetical.
                if check_stability
                    chk = check_self_stability(sys, dprob, z0; t_final=t_final, dt=dt)
                    chk.ok || error("""
                        $name at lambda=$(sc0.load_scale) is NOT a stable equilibrium: a 1e-6 speed
                        kick with no fault grows to $(round(chk.sep_deg, digits=2)) deg. Labels from this case would
                        reflect that unstable mode, not the fault. Check that the .dyr's governor
                        and exciter models are actually supported by the parser (unsupported rows
                        are skipped with a warning at parse time). Set
                        [sim] check_self_stability = false to override.""")
                end

                if device === nothing
                    for k in ks
                        store!(k, simulate_cpu(dprob, z0, scs[k])...)
                    end
                    continue
                end
                # Batches of scenarios that share the fault timing. A sample keeps
                # the index it has on the CPU path.
                for batch in batch_groups(scs[ks], device.batch_size)
                    kb = ks[batch]
                    dprob.zvec .= z0
                    results = try
                        simulate_batch(device, dprob, sys, scs[kb], t_final; dt=dt,
                                       downsample=downsample, output_mode=mode, label_kw...)
                    catch err
                        err isa GradPower.NewtonConvergenceError || rethrow()
                        # One scenario that does not converge fails its whole batch:
                        # redo these scenarios one at a time on the CPU.
                        @warn "[rank $rank] $name: batch of $(length(kb)) did not converge on the device; using the CPU integrator" err
                        counts["fallback"] += length(kb)
                        [simulate_cpu(dprob, z0, scs[k]) for k in kb]
                    end
                    for (k, (ch, metrics)) in zip(kb, results)
                        store!(k, ch, metrics)
                    end
                end
            end
            ra["n_samples"] = nwritten
            @info "[rank $rank] $name: wrote $nwritten samples -> $out_file"
            push!(shards, Dict{String,Any}("case" => name, "file" => out_file, "n_samples" => nwritten,
                "n_stable" => counts["stable"], "n_unstable" => nwritten - counts["stable"],
                "n_terminated_early" => counts["early"], "n_cpu_fallback" => counts["fallback"],
                "walltime_s" => time() - t_case))
        end
    end
    walltime = Dates.value(Dates.now() - t_start) / 1000
    write_manifest_part(out_root, rank, world,
        Dict("device" => DEVICE_NAME, "device_index" => device_index,
             "batch_size" => device === nothing ? 1 : batch_size, "solver" => CLI_OPTS["solver"]),
        shards, walltime)
    if world == 1
        path = write_manifest(out_root, config_path)
        @info "wrote $path"
    end
    rank == 0 && @info "Done in $(Dates.canonicalize(Dates.now() - t_start))."
end

main()
SIMULATES && DEVICE_NAME == "oneapi" && release_device_memory(oneAPI)
