# Per-phase wall-clock timers of the device integrators.
#
# Kernel launches return before the device has finished, so a phase is timed
# only after `KernelAbstractions.synchronize`. That extra synchronization
# changes the run, which is why the timers are off unless enabled: with
# `GPU_PROFILE[] == false` a phase costs one branch and adds no synchronization.

const GPU_PROFILE = Ref(false)
const GPU_PHASES = Dict{String,Tuple{Int,UInt64}}()   # label => (calls, nanoseconds)

"""
    gpu_profile!(on::Bool = true)

Enable or disable the per-phase timers of the device integrators and clear the
accumulated times. Read them with [`gpu_profile_report`](@ref).
"""
function gpu_profile!(on::Bool = true)
    empty!(GPU_PHASES)
    GPU_PROFILE[] = on
    return nothing
end

"""
    gpu_profile_report() -> Vector{NamedTuple}

Accumulated phases as `(phase, calls, seconds)`, longest first. The phases do
not overlap. Besides the phases of a Newton step they include the set-up of a
time step, the allocation of the output buffer and its download at the end.
The time between phases (host logic, event handling, the copy of the state
kept for a retry) is not listed.
"""
gpu_profile_report() =
    sort([(phase = k, calls = v[1], seconds = v[2] / 1e9) for (k, v) in GPU_PHASES]; by = r -> -r.seconds)

@inline function _add_phase_time!(label::String, ns::UInt64)
    calls, total = get(GPU_PHASES, label, (0, UInt64(0)))
    GPU_PHASES[label] = (calls + 1, total + ns)
    return nothing
end

# `@_gpu_phase "label" expr`: evaluate `expr`; when profiling, wait for the
# device (the variable `backend` of the caller) and add the elapsed time to
# `label`.
macro _gpu_phase(label, ex)
    quote
        if GPU_PROFILE[]
            local t0 = time_ns()
            local val = $(esc(ex))
            KernelAbstractions.synchronize($(esc(:backend)))
            _add_phase_time!($(esc(label)), time_ns() - t0)
            val
        else
            $(esc(ex))
        end
    end
end
