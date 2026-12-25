#!/usr/bin/env julia
# Compare two data-generation runs of the same sweep (for example a CPU run and
# a GPU run): file layout, sample attributes, labels and trajectories.
#
#   julia --project=scripts scripts/compare_dynstab.jl <output_root_A> <output_root_B> [--tol 1e-5]
#
# The two runs may use different numbers of ranks: samples are matched by
# scenario (case, operating point, fault bus, resistance, timing), not by shard
# file or sample index.
#
# Exit code 0 when the runs agree: same cases and scenarios; same groups,
# datasets, shapes, element types and scenario attributes; identical `stable`,
# `settled`, `diverged` and early-termination labels; saved times identical;
# trajectories within `--tol` (maximum absolute difference); scalar metrics
# within `--tol` relative. Prints the largest differences found.

using HDF5
using Printf

function parse_args(argv)
    tol = 1e-5
    dirs = String[]
    i = 1
    while i <= length(argv)
        if argv[i] == "--tol"
            tol = parse(Float64, argv[i + 1]); i += 2
        else
            push!(dirs, argv[i]); i += 1
        end
    end
    length(dirs) == 2 || error("usage: compare_dynstab.jl <output_root_A> <output_root_B> [--tol 1e-5]")
    return dirs[1], dirs[2], tol
end

shard_files(root) = sort([relpath(joinpath(d, f), root) for (d, _, fs) in walkdir(root) for f in fs
                          if endswith(f, ".h5")])

# Attributes that describe the scenario (must be identical) and the labels.
const EXACT_ATTRS = ("output_mode", "load_scale", "load_draw", "fault_bus_internal", "fault_bus_ext",
                     "r_fault", "t_on", "t_off", "clearing_time", "T",
                     "stable", "settled", "diverged", "terminated_early", "stop_reason", "t_stop")
# File attributes that may differ between two runs of one sweep.
const RUN_ATTRS = ("rank", "world_size", "n_samples")

mutable struct Report
    problems::Vector{String}
    max_traj::Float64
    max_metric::Float64
    n_samples::Int
    n_stable::Int
end

problem!(r::Report, msg) = (length(r.problems) < 40 && push!(r.problems, msg); nothing)

function compare_attrs!(r::Report, where, a, b, tol; skip=())
    ka, kb = Set(keys(a)), Set(keys(b))
    ka == kb || problem!(r, "$where: attributes differ: only A $(sort(collect(setdiff(ka, kb)))), only B $(sort(collect(setdiff(kb, ka))))")
    for k in intersect(ka, kb)
        k in skip && continue
        va, vb = read(a[k]), read(b[k])
        if k in EXACT_ATTRS || !(va isa AbstractFloat)
            isequal(va, vb) || problem!(r, "$where: attribute $k: $va vs $vb")
        elseif isnan(va) || isnan(vb)
            isnan(va) && isnan(vb) || problem!(r, "$where: attribute $k: $va vs $vb")
        else
            d = abs(va - vb) / max(abs(va), abs(vb), 1e-12)
            r.max_metric = max(r.max_metric, d)
            d <= tol || problem!(r, "$where: attribute $k: $va vs $vb (relative difference $(@sprintf("%.2e", d)))")
        end
    end
end

function compare_group!(r::Report, where, ga, gb, tol; exact::Bool)
    ka, kb = Set(keys(ga)), Set(keys(gb))
    ka == kb || problem!(r, "$where: members differ: only A $(sort(collect(setdiff(ka, kb)))), only B $(sort(collect(setdiff(kb, ka))))")
    for k in sort(collect(intersect(ka, kb)))
        a, b = ga[k], gb[k]
        if a isa HDF5.Group
            b isa HDF5.Group ? compare_group!(r, "$where/$k", a, b, tol; exact) :
                               problem!(r, "$where/$k: group vs dataset")
            continue
        end
        va, vb = read(a), read(b)
        if size(va) != size(vb) || eltype(va) != eltype(vb)
            problem!(r, "$where/$k: $(eltype(va))$(size(va)) vs $(eltype(vb))$(size(vb))")
        elseif exact || k == "time" || !(eltype(va) <: AbstractFloat)
            isequal(va, vb) || problem!(r, "$where/$k: values differ")
        elseif !isempty(va)
            d = maximum(abs, Float64.(va) .- Float64.(vb))
            r.max_traj = max(r.max_traj, d)
            d <= tol || problem!(r, "$where/$k: maximum difference $(@sprintf("%.2e", d))")
        end
    end
end

# (case, load_draw, fault bus, r_fault, t_on, t_off) => (shard file, sample id)
function sample_index(root)
    index = Dict{Any,Tuple{String,String}}()
    first_shard = Dict{String,String}()
    for f in shard_files(root)
        h5open(joinpath(root, f), "r") do fid
            haskey(attributes(fid), "n_samples") ||
                error("$(joinpath(root, f)) has no n_samples attribute: the run that wrote it did not finish")
            case = read(attributes(fid)["case_name"])
            get!(first_shard, case, f)
            haskey(fid, "samples") || return
            for id in keys(fid["samples"])
                a = attributes(fid["samples"][id])
                key = (case, read(a["load_draw"]), read(a["fault_bus_ext"]), read(a["r_fault"]),
                       read(a["t_on"]), read(a["t_off"]))
                haskey(index, key) && error("$root: scenario $key appears twice ($(index[key]) and $f/$id)")
                index[key] = (f, id)
            end
        end
    end
    return index, first_shard
end

function compare_runs(root_a, root_b, tol)
    r = Report(String[], 0.0, 0.0, 0, 0)
    ia, shard_a = sample_index(root_a)
    ib, shard_b = sample_index(root_b)
    keys(shard_a) == keys(shard_b) ||
        problem!(r, "cases differ: A $(sort(collect(keys(shard_a)))), B $(sort(collect(keys(shard_b))))")
    only_a, only_b = setdiff(keys(ia), keys(ib)), setdiff(keys(ib), keys(ia))
    isempty(only_a) || problem!(r, "$(length(only_a)) scenario(s) only in A, e.g. $(first(only_a))")
    isempty(only_b) || problem!(r, "$(length(only_b)) scenario(s) only in B, e.g. $(first(only_b))")

    # per case: file attributes and the static groups, from one shard of each run
    for case in sort(collect(intersect(keys(shard_a), keys(shard_b))))
        h5open(joinpath(root_a, shard_a[case]), "r") do a
            h5open(joinpath(root_b, shard_b[case]), "r") do b
                compare_attrs!(r, case, attributes(a), attributes(b), tol; skip=RUN_ATTRS)
                for static in ("grid", "state_schema")
                    haskey(a, static) == haskey(b, static) || problem!(r, "$case: /$static present in one run only")
                    haskey(a, static) && haskey(b, static) || continue
                    compare_group!(r, "$case/$static", a[static], b[static], tol; exact=true)
                    compare_attrs!(r, "$case/$static", attributes(a[static]), attributes(b[static]), tol)
                end
            end
        end
    end

    open_files = Dict{String,HDF5.File}()
    handle(root, f) = get!(() -> h5open(joinpath(root, f), "r"), open_files, joinpath(root, f))
    try
        for key in sort(collect(intersect(keys(ia), keys(ib))))
            (fa, ida), (fb, idb) = ia[key], ib[key]
            ga, gb = handle(root_a, fa)["samples"][ida], handle(root_b, fb)["samples"][idb]
            where = "$(key[1]) bus $(key[3]) r=$(key[4]) t_off=$(key[6]) draw $(key[2])"
            compare_attrs!(r, where, attributes(ga), attributes(gb), tol)
            compare_group!(r, where, ga, gb, tol; exact=false)
            r.n_samples += 1
            r.n_stable += read(attributes(ga)["stable"]) == 1
        end
    finally
        foreach(close, values(open_files))
    end
    return r
end

function main()
    root_a, root_b, tol = parse_args(ARGS)
    r = compare_runs(root_a, root_b, tol)
    @printf("compared %d sample(s) (%d stable, %d unstable in A)\n", r.n_samples, r.n_stable, r.n_samples - r.n_stable)
    @printf("largest trajectory difference:      %.3e (tolerance %.1e)\n", r.max_traj, tol)
    @printf("largest relative metric difference: %.3e (tolerance %.1e)\n", r.max_metric, tol)
    if isempty(r.problems) && r.n_samples > 0
        println("RESULT: the two runs agree")
        return 0
    end
    r.n_samples == 0 && println("no samples compared")
    foreach(p -> println("  DIFF ", p), r.problems)
    println("RESULT: the two runs differ")
    return 1
end

exit(main())
