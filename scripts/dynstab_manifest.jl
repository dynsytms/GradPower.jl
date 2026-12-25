# Run manifest of a data-generation sweep (scripts/generate_dynamics.jl).
#
# Every rank writes `<output_root>/manifest_parts/rank<RRRR>.toml` describing
# the shards it wrote. `write_manifest` merges the parts into
# `<output_root>/manifest.json`: provenance (git commit, machine, device, sweep
# file hash), and per shard the sample counts, label counts, size and SHA-256.
# A single-rank run writes the manifest itself; after a multi-rank run call
#
#   julia --project=scripts scripts/generate_dynamics.jl <config.toml> --manifest-only

import SHA
import TOML
import Dates

const MANIFEST_VERSION = 1

sha256_file(path) = open(io -> bytes2hex(SHA.sha256(io)), path)

function _git(args...)
    try
        return strip(read(pipeline(`git -C $REPO_ROOT $(collect(args))`; stderr=devnull), String))
    catch
        return ""
    end
end

manifest_part_path(out_root, rank::Int) =
    joinpath(out_root, "manifest_parts", @sprintf("rank%04d.toml", rank))

"""
    write_manifest_part(out_root, rank, world, info, shards, walltime_s)

Record what rank `rank` wrote. `info` holds the run settings (`device`,
`device_index`, `batch_size`, `solver`); `shards` is a vector of dictionaries
with `case`, `file` (absolute path), `n_samples`, `n_stable`, `n_unstable`,
`n_terminated_early`, `n_cpu_fallback` and `walltime_s`.
"""
function write_manifest_part(out_root, rank::Int, world::Int, info::AbstractDict, shards::Vector,
                             walltime_s::Float64)
    entries = map(shards) do s
        d = Dict{String,Any}(s)
        path = d["file"]
        d["file"] = relpath(path, out_root)
        d["bytes"] = filesize(path)
        d["sha256"] = sha256_file(path)
        d
    end
    part = Dict{String,Any}("rank" => rank, "world_size" => world, "host" => gethostname(),
                            "walltime_s" => walltime_s, "shards" => entries)
    merge!(part, Dict{String,Any}(String(k) => v for (k, v) in info))
    path = manifest_part_path(out_root, rank)
    mkpath(dirname(path))
    open(io -> TOML.print(io, part), path, "w")
    return path
end

_json(x::AbstractString) = '"' * replace(String(x), '\\' => "\\\\", '"' => "\\\"", '\n' => "\\n") * '"'
_json(x::Bool) = x ? "true" : "false"
_json(x::Integer) = string(x)
_json(x::Real) = isfinite(x) ? string(x) : "null"
_json(x::AbstractVector) = "[" * join(_json.(x), ",\n ") * "]"
_json(x::AbstractDict) = "{" * join([_json(String(k)) * ": " * _json(x[k]) for k in sort(collect(keys(x)))], ", ") * "}"

"""
    write_manifest(out_root, config_path) -> path

Merge the per-rank parts under `out_root` into `manifest.json`. Errors when a
rank of the run has no part (the run is incomplete) or when the parts disagree
on the run settings.
"""
function write_manifest(out_root, config_path)
    dir = joinpath(out_root, "manifest_parts")
    files = isdir(dir) ? sort(filter(f -> occursin(r"^rank\d+\.toml$", f), readdir(dir))) : String[]
    isempty(files) && error("no manifest parts under $dir: nothing was generated")
    parts = [TOML.parsefile(joinpath(dir, f)) for f in files]
    world = parts[1]["world_size"]
    ranks = sort([p["rank"] for p in parts])
    ranks == collect(0:world - 1) ||
        error("manifest parts cover ranks $ranks, the run had $world rank(s): the run is incomplete")
    for key in ("world_size", "device", "batch_size", "solver")
        vals = unique(p[key] for p in parts)
        length(vals) == 1 || error("manifest parts disagree on $key: $vals")
    end
    shards = sort(reduce(vcat, [[merge(s, Dict("rank" => p["rank"], "host" => p["host"],
                                                "device_index" => p["device_index"]))
                                 for s in p["shards"]] for p in parts]; init = Dict{String,Any}[]),
                  by = s -> s["file"])
    total(key) = sum(s[key] for s in shards; init = 0)
    manifest = Dict{String,Any}(
        "manifest_version" => MANIFEST_VERSION,
        "schema_version" => EXPORT_SCHEMA_VERSION,
        "created_utc" => Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SSZ"),
        "git_sha" => _git("rev-parse", "HEAD"),
        "git_dirty" => !isempty(_git("status", "--porcelain", "--untracked-files=no")),
        "machine" => get(ENV, "DYNSTAB_MACHINE", get(ENV, "LMOD_SYSTEM_NAME", gethostname())),
        "hosts" => sort(unique(p["host"] for p in parts)),
        "julia" => string(VERSION),
        "device" => parts[1]["device"],
        "batch_size" => parts[1]["batch_size"],
        "solver" => parts[1]["solver"],
        "world_size" => world,
        "sweep_file" => basename(config_path),
        "sweep_sha256" => sha256_file(config_path),
        "n_shards" => length(shards),
        "n_samples" => total("n_samples"),
        "n_stable" => total("n_stable"),
        "n_unstable" => total("n_unstable"),
        "n_terminated_early" => total("n_terminated_early"),
        "n_cpu_fallback" => total("n_cpu_fallback"),
        "bytes" => total("bytes"),
        "walltime_s" => maximum(p["walltime_s"] for p in parts),
        "rank_seconds" => sum(p["walltime_s"] for p in parts),
        "shards" => shards,
    )
    path = joinpath(out_root, "manifest.json")
    open(io -> println(io, _json(manifest)), path, "w")
    return path
end
