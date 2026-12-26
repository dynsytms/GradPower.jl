# Batched device path of the dynamic-stability data generation
# (scripts/generate_dynamics.jl --device cuda|oneapi|ka-cpu).
#
# A batch is a set of fault scenarios at one operating point that share the
# fault timing; fault bus and resistance differ per scenario. It is integrated
# in one call of `GradPower.integrate_gpu_shared_multi!` and post-processed
# with the label code of the CPU path (`DynstabRecorder`), so a sample has the
# same content and layout as one written by `simulate_sample`.
#
# Include after dynstab_io.jl. The caller loads the GPU packages.

"""
    DynstabDevice(name, backend, linear_solver, batch_size)

Where the batched path runs: `name` is `"cuda"`, `"oneapi"` or `"ka-cpu"`
(KernelAbstractions CPU backend, for testing without a GPU), `backend` the
KernelAbstractions backend, `linear_solver` a GradPower direct-solver backend
or `nothing` for the default of the device, `batch_size` the largest number of
scenarios integrated together.
"""
struct DynstabDevice
    name::String
    backend::Any
    linear_solver::Any
    batch_size::Int
end

function DynstabDevice(name::AbstractString; batch_size::Int=64, linear_solver=nothing)
    batch_size >= 1 || error("batch size must be >= 1")
    backend = name == "ka-cpu" ? GradPower.KernelAbstractions.CPU() :
              name in ("cuda", "oneapi") ? GradPower._default_gpu_backend() :
              error("unknown device \"$name\" (cuda | oneapi | ka-cpu)")
    return DynstabDevice(String(name), backend, linear_solver, batch_size)
end

# 0-based index of this process on its node, from the launcher's environment.
function get_local_rank()
    for k in ("PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "MPI_LOCALRANKID",
              "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID")
        haskey(ENV, k) && return parse(Int, ENV[k])
    end
    return 0
end

"""
    bind_device!(name, gpu_module, local_rank) -> Int

Bind this process to one GPU: `DYNSTAB_GPU` (0-based) if set, else the local
rank modulo the device count, so that `N` processes per node use `N` devices
(4 A100 on a Polaris node, 12 GPU tiles on an Aurora node). `gpu_module` is
the loaded `CUDA` or `oneAPI` module. Returns the 0-based device index, or -1
for `"ka-cpu"`.
"""
function bind_device!(name::AbstractString, gpu_module, local_rank::Int=get_local_rank())
    name == "ka-cpu" && return -1
    want = haskey(ENV, "DYNSTAB_GPU") ? parse(Int, ENV["DYNSTAB_GPU"]) : local_rank
    devs = collect(gpu_module.devices())
    isempty(devs) && error("no $name device available")
    idx = mod(want, length(devs))
    gpu_module.device!(name == "cuda" ? idx : devs[idx + 1])
    return idx
end

"""
    release_device_memory(gpu_module)

Free the device arrays that are no longer referenced now, instead of leaving
them to the finalizers that run while Julia exits. With oneAPI.jl 2.12 those
finalizers can run after the queue they wait on has been destroyed, and the
process then crashes at exit, after its shard is written. Under `mpiexec` one
crashed process makes the launcher kill the others, which may not be done.
"""
function release_device_memory(gpu_module)
    GC.gc(true); GC.gc(true)
    gpu_module.synchronize()
    GC.gc(true)
    return nothing
end

"""
    batch_groups(scenarios, batch_size) -> Vector{Vector{Int}}

Indices of `scenarios` split into batches: scenarios of one batch share the
operating point (`load_draw`) and the fault timing (`t_on`, `t_off`); a batch
has at most `batch_size` scenarios. Every index appears exactly once.
"""
function batch_groups(scenarios::Vector{Scenario}, batch_size::Int)
    groups = Dict{Tuple{Int,Float64,Float64},Vector{Int}}()
    order = Tuple{Int,Float64,Float64}[]
    for (i, s) in enumerate(scenarios)
        key = (s.load_draw, s.t_on, s.t_off)
        haskey(groups, key) || push!(order, key)
        push!(get!(groups, key, Int[]), i)
    end
    batches = Vector{Int}[]
    for key in order
        idx = groups[key]
        for lo in 1:batch_size:length(idx)
            push!(batches, idx[lo:min(lo + batch_size - 1, length(idx))])
        end
    end
    return batches
end

# Labels of one scenario from its rows at every step. `omega_row(g)` and
# `delta_row(g)` give the row of `sub` holding machine g's speed and angle.
# Feeds the streaming recorder of the CPU path, including its early stop.
function _recorder_from_rows(sys, sub::AbstractMatrix, omega_row, delta_row, nsteps::Int, dt::Float64,
                             stop_sep::Float64)
    rec = DynstabRecorder(sys, nsteps; stop_sep=stop_sep)
    z = zeros(Float64, sys.dynamic.diff_dim + sys.dynamic.alg_dim + 2 * length(sys.buses))
    for k in 1:(nsteps + 1)
        @inbounds for (g, p) in enumerate(rec.gptr)
            z[p + 4] = sub[omega_row(g), k]
            z[p + 5] = sub[delta_row(g), k]
        end
        rec(k, (k - 1) * dt, z)
        k > 1 && isfinite(stop_sep) && should_stop(rec, k) && break
    end
    return rec
end

"""
    simulate_batch(device, dprob, sys, scenarios, t_final; dt, downsample=1,
                   output_mode=:all_states, early_stop_sep=nothing, label_kw...)
        -> Vector of (channels, metrics)

Integrate the fault scenarios together on `device`, from the operating point
of `dprob` (`dprob.zvec`, which is not modified). All scenarios must share
`t_on` and `t_off`. Each entry of the result is what
[`simulate_sample`](@ref) returns for that scenario: the same channels, saved
columns and labels, the labels computed from every step.

The device stores the output rows at every step (`save_every = 1`); the
`downsample` stride is applied on the host. With `early_stop_sep` the stored
sample is cut at the step where the CPU path would have stopped, but the batch
is integrated to `t_final`: early termination saves disk space, not GPU time.
"""
function simulate_batch(device::DynstabDevice, dprob, sys, scenarios::Vector{Scenario},
                        t_final::Float64; dt::Float64, downsample::Int=1,
                        output_mode=:all_states,
                        angle_sep_threshold::Float64=deg2rad(180.0),
                        tail_fraction::Float64=0.2, decay_ratio::Float64=0.5,
                        early_stop_sep::Union{Nothing,Float64}=nothing)
    downsample >= 1 || error("downsample must be >= 1")
    early_stop_sep === nothing || early_stop_sep >= angle_sep_threshold ||
        error("early_stop_sep must be >= angle_sep_threshold, or the stable label could change")
    isempty(scenarios) && return Tuple{Dict{String,Any},Any}[]
    t_on, t_off = scenarios[1].t_on, scenarios[1].t_off
    all(s -> s.t_on == t_on && s.t_off == t_off, scenarios) ||
        error("scenarios of one batch must share t_on and t_off")
    mode = parse_output_mode(output_mode)
    rows, nbus, ng = channel_rows(sys)
    schema = mode === :all_states ? state_schema(sys) : nothing
    nsteps, _ = GradPower._time_grid(t_final, dt)
    M = length(scenarios)

    # The per-scenario faults are passed explicitly; registered events would be
    # applied to every scenario on top of them.
    empty!(sys.dynamic.events)
    layout = GradPower.GpuBatchedLayout(dprob, sys, M; backend=device.backend,
                                        linear_solver=device.linear_solver)
    tv, trajs = GradPower.integrate_gpu_shared_multi!(layout, sys, t_final,
        [s.fault_bus_internal for s in scenarios], [s.r_fault for s in scenarios], t_on, t_off;
        dt=dt, save_idxs=(mode === :all_states ? Colon() : rows), save_every=1)

    gptr, _ = generator_pointers(sys)
    omega_row, delta_row = mode === :all_states ?
        (g -> gptr[g] + 4, g -> gptr[g] + 5) :
        (g -> 2 * nbus + g, g -> 2 * nbus + ng + g)
    stop_sep = early_stop_sep === nothing ? Inf : early_stop_sep

    out = Vector{Tuple{Dict{String,Any},Any}}(undef, M)
    for m in 1:M
        sub = trajs[m]
        rec = _recorder_from_rows(sys, sub, omega_row, delta_row, nsteps, dt, stop_sep)
        cols = 1:downsample:rec.nseen          # saved steps up to the (possibly early) last one
        ch = if mode === :all_states
            Dict{String,Any}("states" => sub[:, cols], "state_schema" => schema, "T" => length(cols))
        else
            Dict{String,Any}(channels_from_rows(sub[:, cols], nbus, ng))
        end
        ch["time"] = tv[cols]
        ch["output_mode"] = string(mode)
        met = metrics(rec; angle_sep_threshold=angle_sep_threshold,
                      tail_fraction=tail_fraction, decay_ratio=decay_ratio)
        if early_stop_sep !== nothing
            met = Dict{String,Any}(met)
            early = stopped_early(rec)
            met["terminated_early"] = early
            met["t_stop"] = early ? (rec.nseen - 1) * dt : nsteps * dt
            met["stop_reason"] = early ? "angle_separation" : "none"
        end
        out[m] = (ch, met)
    end
    return out
end
