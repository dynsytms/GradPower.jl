# Shared helpers for the GPU throughput benchmarks (gpu_bench_single.jl,
# gpu_bench_mpi.jl) on NVIDIA (CUDA.jl) and Intel (oneAPI.jl) devices.
#
# A driver includes this file, picks the backend with `requested_backend(ARGS)`
# and loads the GPU packages at top level (see `gpu_bench_single.jl`), then
# calls `init_backend!`.

using GradPower
using Printf

const REPO = get(ENV, "GRADPOWER_DIR", abspath(joinpath(@__DIR__, "..", "..")))
const EXDIR = joinpath(REPO, "examples")
# Directory of the cases that are not bundled (ACTIVSg): GP_CASES_DIR, else examples/
const CASEDIR = get(ENV, "GP_CASES_DIR", EXDIR)

# name => (raw, dyr, default fault bus (internal numbering), directory)
const CASES = Dict(
    "ieee9"       => ("ieee9_v33.raw",   "ieee9bus_gov.dyr", 1,  EXDIR),
    "ieee39"      => ("IEEE39.raw",      "IEEE39_gov.dyr",   16, EXDIR),
    "activsg200"  => ("ACTIVSg200.raw",  "ACTIVSg200.dyr",   49, CASEDIR),
    "activsg2000" => ("ACTIVSg2000.raw", "ACTIVSg2000.dyr",  50, CASEDIR),
    "activsg70k"  => ("ACTIVSg70k.raw",  "ACTIVSg70k.dyr",   3,  CASEDIR),
)

# -----------------------------------------------------------------------
# Backend selection
# -----------------------------------------------------------------------

"""
    requested_backend(argv) -> String

`--backend auto|cuda|oneapi|cpu` from the command line, else `GP_BACKEND`,
else `"auto"`. `auto` resolves to `cuda` when CUDA.jl is installed in the
active environment, else `oneapi` when oneAPI.jl is, else `cpu` (the
KernelAbstractions CPU backend).
"""
function requested_backend(argv)
    name = get(ENV, "GP_BACKEND", "auto")
    for (i, a) in enumerate(argv)
        startswith(a, "--backend=") && (name = String(split(a, '=', limit = 2)[2]))
        a == "--backend" && i < length(argv) && (name = String(argv[i + 1]))
    end
    name in ("auto", "cuda", "oneapi", "cpu") || error("unknown backend '$name' (auto | cuda | oneapi | cpu)")
    name == "auto" || return name
    Base.identify_package("CUDA") !== nothing && return "cuda"
    Base.identify_package("oneAPI") !== nothing && return "oneapi"
    return "cpu"
end

"""
    requested_solver(argv) -> String

`--solver` from the command line, else `GP_SOLVER`, else `"default"`.
"""
function requested_solver(argv)
    name = get(ENV, "GP_SOLVER", "default")
    for (i, a) in enumerate(argv)
        startswith(a, "--solver=") && (name = String(split(a, '=', limit = 2)[2]))
        a == "--solver" && i < length(argv) && (name = String(argv[i + 1]))
    end
    return name
end

# SparseDirectSolver.jl is the only device solver outside CUDA; on CUDA it is
# loaded only when asked for, so that the default stays cuDSS-or-SDS by batch size.
# `--solver klu` (the `cpu` method only) needs no device solver at all.
needs_sds(backend_name, solver_name) =
    solver_name == "sds" || (backend_name != "cuda" && solver_name != "klu")

const BACKEND_NAME = Ref("none")
const BACKEND = Ref{Any}(nothing)

"""
    init_backend!(name) -> backend

Record the KernelAbstractions backend of the GPU methods. The GPU package
(`using CUDA, CUDSS` or `using oneAPI`) must already be loaded by the driver.
"""
function init_backend!(name::AbstractString)
    BACKEND_NAME[] = name
    BACKEND[] = name == "cpu" ? GradPower.KernelAbstractions.CPU() : GradPower._default_gpu_backend()
    return BACKEND[]
end

# The GPU package module (CUDA or oneAPI) through its GradPower extension, or nothing.
function gpu_module()
    BACKEND_NAME[] == "cuda" && return Base.get_extension(GradPower, :GradPowerCUDAExt).CUDA
    BACKEND_NAME[] == "oneapi" && return Base.get_extension(GradPower, :GradPowerOneAPIExt).oneAPI
    return nothing
end

device_sync() = BACKEND[] === nothing ? nothing : GradPower.KernelAbstractions.synchronize(BACKEND[])

"""
    build_case(name; fault_bus=nothing, rfault=0.02, ton=0.1, toff=0.2)

Parse → power flow → dynamics init → schedule one bus fault. Returns
`(ps, dp)`. Mirrors the setup used in `test/test_gpu_backend.jl`
"""
function build_case(name::AbstractString; fault_bus = nothing, rfault = 0.02,
                    ton = 0.1, toff = 0.2)
    haskey(CASES, name) || error("unknown case '$name'; have $(sort(collect(keys(CASES))))")
    raw, dyr, defbus, dir = CASES[name]
    isfile(joinpath(dir, raw)) ||
        error("case file $(joinpath(dir, raw)) not found; set GP_CASES_DIR to the directory with $raw and $dyr")
    ps = from_psse(joinpath(dir, raw), joinpath(dir, dyr))
    GradPower.build_network!(ps)
    GradPower.runpf!(ps)
    for d in ps.dynamic.devices
        if d.dtype isa GradPower.ZIPLoad
            d.dtype.α = 0.5
        end
    end
    dp = DynamicProblem(ps)
    initialize_dynamics!(dp, ps)
    add_event!(ps, ContingencyEvent(Int(something(fault_bus, defbus)),
                                    Float64(rfault), Float64(ton), Float64(toff)))
    return ps, dp
end


# Device memory in use (bytes); 0 when the backend does not report it.
function _gpu_mem_used()
    BACKEND_NAME[] == "cuda" || return 0
    try
        C = gpu_module()
        if isdefined(C, :free_memory)
            return Int(C.total_memory() - C.free_memory())
        elseif isdefined(C, :available_memory)
            return Int(C.total_memory() - C.available_memory())
        elseif isdefined(C, :memory_info)
            free, total = C.memory_info()
            return Int(total - free)
        end
    catch
    end
    return 0
end

# Return freed device memory to the driver between runs.
function _gpu_reclaim()
    GC.gc()
    C = gpu_module()
    C === nothing && return nothing
    try
        isdefined(C, :reclaim) && C.reclaim()
    catch
    end
    return nothing
end

"""
    linear_solver_backend(name) -> Union{Nothing, AbstractDirectSolverBackend}

Map a `--solver` option to a GradPower direct-solver backend: `"default"`
(nothing: KLU on the CPU; on a device, cuDSS or SparseDirectSolver by batch size on
CUDA and SparseDirectSolver elsewhere),
`"klu"`, `"cudss"`, or `"sds"` (SparseDirectSolver.jl, which the driver must
have loaded).
"""
function linear_solver_backend(name::AbstractString)
    name == "default" && return nothing
    name == "klu"     && return GradPower.KLUBackend()
    name == "cudss"   && return GradPower.CUDSSBackend()
    name == "sds"     && return GradPower.SparseDirectSolverBackend()
    error("unknown solver '$name' (default | klu | cudss | sds)")
end

_solver_kw(ls) = ls === nothing ? (;) : (; linear_solver = ls)

# Layout constructor and integration call of one benchmark method.
function _method_closures(method::AbstractString, ps, dp, M::Int, tfinal, dt, linear_solver)
    gpu = method != "cpu"
    gpu && BACKEND[] === nothing && error("no device backend initialized — cannot run method '$method'")
    # CUDSS is GPU only: the CPU reference keeps KLU when `--solver cudss`
    skw = _solver_kw(method == "cpu" && linear_solver isa GradPower.CUDSSBackend ? nothing : linear_solver)
    if method == "schur_cudss"
        return (() -> GradPower.GpuBatchedLayout(dp, ps, M; backend = BACKEND[], skw...)),
               ((bl) -> GradPower.integrate_gpu_schur_cudss!(bl, ps, tfinal; dt = dt))
    elseif method == "shared"
        return (() -> GradPower.GpuBatchedLayout(dp, ps, M; backend = BACKEND[], skw...)),
               ((bl) -> GradPower.integrate_gpu_shared!(bl, ps, tfinal; dt = dt))
    elseif method == "cpu"
        return (() -> GradPower.BatchedLayout(dp, ps, M)),
               ((bl) -> GradPower.integrate_batched!(bl, ps, tfinal; dt = dt, skw...))
    end
    error("unknown method '$method' (schur_cudss | shared | cpu)")
end

"""
    bench_point(method, ps, dp, M; tfinal, dt, reps, warmup, linear_solver) -> NamedTuple

`method` is one of `"schur_cudss"`, `"shared"`, or `"cpu"`. `linear_solver`
is a GradPower direct-solver backend, or `nothing` for the default.

The batch layout is rebuilt outside the timed region for every rep, so the
timing covers integration only.
"""
function bench_point(method::AbstractString, ps, dp, M::Int;
                     tfinal = 1.0, dt = 1.0 / 120.0, reps = 3, warmup = 1,
                     linear_solver = nothing)
    gpu = method != "cpu"
    make_layout, run! = _method_closures(method, ps, dp, M, tfinal, dt, linear_solver)

    sync = gpu ? device_sync : (() -> nothing)
    mem_used = () -> gpu ? _gpu_mem_used() : 0

    try
        for _ in 1:warmup
            run!(make_layout())
            sync()
        end
        gpu && _gpu_reclaim()
        mem0 = mem_used()

        times = Float64[]
        mem_peak = mem0
        for _ in 1:reps
            bl = make_layout()
            sync()
            t0 = time_ns()
            run!(bl)
            sync()
            push!(times, (time_ns() - t0) / 1e9)
            mem_peak = max(mem_peak, mem_used())
            bl = nothing
            gpu && _gpu_reclaim()
        end

        best = minimum(times)
        mean = sum(times) / length(times)
        return (; method, M, reps, s_per_call_best = best, s_per_call_mean = mean,
                scen_per_s_best = M / best, scen_per_s_mean = M / mean,
                gpu_mem_bytes = max(0, mem_peak - mem0), ok = true, err = "")
    catch e
        msg = sprint(showerror, e)
        @warn "method=$method M=$M failed" exception = msg
        return (; method, M, reps, s_per_call_best = NaN, s_per_call_mean = NaN,
                scen_per_s_best = NaN, scen_per_s_mean = NaN,
                gpu_mem_bytes = 0, ok = false, err = first(msg, 200))
    end
end

"""
    bench_sustained(method, ps, dp, M; tfinal, dt, seconds, warmup) -> NamedTuple

"""
function bench_sustained(method::AbstractString, ps, dp, M::Int;
                         tfinal = 1.0, dt = 1.0 / 120.0, seconds = 15.0, warmup = 1,
                         linear_solver = nothing)
    gpu = method != "cpu"
    make_layout, run! = _method_closures(method, ps, dp, M, tfinal, dt, linear_solver)
    sync = gpu ? device_sync : (() -> nothing)

    try
        for _ in 1:warmup
            run!(make_layout())
            sync()
        end
        gpu && _gpu_reclaim()

        calls = 0
        t0 = time_ns()
        while (time_ns() - t0) / 1e9 < seconds
            run!(make_layout())
            sync()
            calls += 1
            gpu && _gpu_reclaim()
        end
        wall = (time_ns() - t0) / 1e9
        return (; method, M, calls, wall, seconds = Float64(seconds),
                scen_per_s = M * calls / wall, s_per_call = wall / calls,
                ok = true, err = "")
    catch e
        msg = sprint(showerror, e)
        @warn "method=$method M=$M failed" exception = msg
        return (; method, M, calls = 0, wall = 0.0, seconds = Float64(seconds),
                scen_per_s = NaN, s_per_call = NaN, ok = false, err = first(msg, 200))
    end
end

"""
    profile_point(method, ps, dp, M; tfinal, dt, linear_solver) -> (wall_seconds, phases)

One integration with the per-phase timers of the device integrators on
(`GradPower.gpu_profile!`). The timers synchronize the device after every
phase, so `wall_seconds` can exceed the untimed run of `bench_point`. Call
after `bench_point`, so that everything is compiled.
"""
function profile_point(method::AbstractString, ps, dp, M::Int; tfinal = 1.0, dt = 1.0 / 120.0,
                       linear_solver = nothing)
    make_layout, run! = _method_closures(method, ps, dp, M, tfinal, dt, linear_solver)
    bl = make_layout()
    device_sync()
    GradPower.gpu_profile!(true)
    try
        t0 = time_ns()
        run!(bl)
        device_sync()
        wall = (time_ns() - t0) / 1e9
        return wall, GradPower.gpu_profile_report()
    finally
        GradPower.gpu_profile!(false)
        _gpu_reclaim()
    end
end

function print_phases(wall, phases)
    listed = sum(p.seconds for p in phases; init = 0.0)
    @printf("    phases (%.4f s with timers, %.0f%% attributed):\n", wall, 100 * listed / wall)
    for p in phases
        @printf("      %-28s %7d calls %9.4f s %5.1f%%\n", p.phase, p.calls, p.seconds, 100 * p.seconds / wall)
    end
end

# Reporting format starts here
function print_header()
    @printf("%-13s %7s %13s %13s %11s  %s\n",
            "method", "M", "s/call(best)", "scen/s(best)", "GPU mem", "status")
end

function print_row(r)
    @printf("%-13s %7d %13.4f %13.1f %10.1fM  %s\n",
            r.method, r.M, r.s_per_call_best, r.scen_per_s_best,
            r.gpu_mem_bytes / 2^20, r.ok ? "ok" : "FAIL: $(r.err)")
end

_json(x::AbstractString) = '"' * replace(String(x), '\\' => "\\\\", '"' => "\\\"",
                                         '\n' => "\\n") * '"'
_json(x::Bool) = x ? "true" : "false"
_json(x::Symbol) = _json(String(x))
_json(x::Real) = isfinite(x) ? string(x) : "null"
_json(x::AbstractVector) = "[" * join(_json.(x), ",") * "]"
_json(x::NamedTuple) = "{" * join([_json(String(k)) * ":" * _json(v)
                                   for (k, v) in pairs(x)], ",") * "}"
_json(x::AbstractDict) = "{" * join([_json(String(k)) * ":" * _json(v)
                                     for (k, v) in x], ",") * "}"

"""
    write_json(path, meta::NamedTuple, rows::Vector) -> path

`{"meta": {...}, "rows": [{...}, ...]}`. Non-finite numbers become `null`.
"""
function write_json(path::AbstractString, meta, rows)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        write(io, "{", _json("meta"), ":", _json(meta), ",",
              _json("rows"), ":[", join(_json.(rows), ","), "]}\n")
    end
    @info "wrote $path"
    return path
end

"""
    device_info() -> NamedTuple

Backend, name, capability and memory of the currently selected device, or a
stub for the KernelAbstractions CPU backend. `cuda_runtime` holds the version
of the GPU runtime package (CUDA runtime, or oneAPI.jl).
"""
function device_info()
    name = BACKEND_NAME[]
    if name == "cuda"
        C = gpu_module()
        d = C.device()
        return (; backend = name, gpu = C.name(d), capability = string(C.capability(d)),
                total_mem_gib = C.totalmem(d) / 2^30, cuda_runtime = string(C.runtime_version()))
    elseif name == "oneapi"
        O = gpu_module()
        gpu = try; String(O.properties(O.device()).name); catch; "Intel GPU"; end
        return (; backend = name, gpu, capability = "", total_mem_gib = 0.0,
                cuda_runtime = "oneAPI.jl " * string(pkgversion(O)))
    end
    return (; backend = name, gpu = "none", capability = "", total_mem_gib = 0.0, cuda_runtime = "")
end

"""
    select_device!(rank, local_rank) -> Int

Bind this process to one device: the one set by `GP_GPU` (0-based), otherwise
the launcher's local rank modulo the visible device count. One MPI rank per
A100 on Polaris (4 per node), one per GPU tile on Aurora (12 per node, with
`ZE_FLAT_DEVICE_HIERARCHY=FLAT`). Returns the 0-based device index, -1 on the
CPU backend.
"""
function select_device!(rank::Int = 0, local_rank::Int = 0)
    name = BACKEND_NAME[]
    want = haskey(ENV, "GP_GPU") ? parse(Int, ENV["GP_GPU"]) : local_rank
    if name == "cuda"
        C = gpu_module()
        idx = mod(want, length(collect(C.devices())))
        C.device!(idx)
        return idx
    elseif name == "oneapi"
        ext = Base.get_extension(GradPower, :GradPowerOneAPIExt)
        return ext.select_device!(want + 1) - 1
    end
    return -1
end

"""
    rank_size() -> (rank, world, local_rank)

0-based rank/world/local-rank from the launcher's environment. Falls back to a serial `(0, 1, 0)`.
"""
function rank_size()
    rank = world = nothing
    for (rk, sk) in (("PMI_RANK", "PMI_SIZE"), ("PALS_RANKID", "PALS_NRANKS"),
                     ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
                     ("SLURM_PROCID", "SLURM_NTASKS"), ("RANK", "WORLD_SIZE"))
        if haskey(ENV, rk)
            rank = parse(Int, ENV[rk])
            # Cray PALS (Aurora) sets the rank only: the launch script exports WORLD_SIZE
            world = parse(Int, get(ENV, sk, get(ENV, "WORLD_SIZE", "1")))
            break
        end
    end
    rank === nothing && return (0, 1, 0)
    lrank = 0
    for k in ("PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "MPI_LOCALRANKID",
              "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID")
        if haskey(ENV, k)
            lrank = parse(Int, ENV[k])
            break
        end
    end
    return (rank, world, lrank)
end

"""
    parse_args(argv, defaults::Dict{String,String}) -> Dict{String,String}

Minimal `--key value` / `--key=value` parser
"""
function parse_args(argv, defaults::Dict{String,String})
    opts = copy(defaults)
    i = 1
    while i <= length(argv)
        a = argv[i]
        startswith(a, "--") || error("unexpected argument '$a'")
        key, val = if occursin('=', a)
            k, v = split(a[3:end], '=', limit = 2)
            (String(k), String(v))
        else
            i += 1
            i <= length(argv) || error("--$(a[3:end]) needs a value")
            (a[3:end], String(argv[i]))
        end
        haskey(opts, key) || error("unknown option --$key; known: $(sort(collect(keys(opts))))")
        opts[key] = val
        i += 1
    end
    return opts
end

parse_int_list(s::AbstractString) = [parse(Int, strip(x)) for x in split(s, ',') if !isempty(strip(x))]
parse_str_list(s::AbstractString) = [String(strip(x)) for x in split(s, ',') if !isempty(strip(x))]
