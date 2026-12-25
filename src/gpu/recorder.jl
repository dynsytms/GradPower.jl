# -----------------------------------------------------------------------
# Device trajectory recorder (same contract as the CPU recorder, src/recorder.jl)
#
# Only the stored rows (`save_idxs`) of the stored steps (`1:save_every:end`)
# are written, on the device, in `save_eltype`; one download at the end. The
# buffer is hist[row, scenario, column].
# -----------------------------------------------------------------------

struct GpuRecorder{VI, A3}
    rows::VI        # z index of each stored row
    every::Int
    hist::A3        # (nrows, M, nsaved)
end

function GpuRecorder(backend::KernelAbstractions.Backend, sys_dim::Int, M::Int, nsteps::Int,
                     save_idxs, save_every::Integer, ::Type{T}) where {T}
    _check_save_every(save_every)
    idx = _resolve_save_idxs(save_idxs, sys_dim)
    rows = idx === Colon() ? collect(1:sys_dim) : idx
    nsaved = _nsaved(nsteps, Int(save_every))
    return GpuRecorder(_to_device(backend, collect(Int, rows)), Int(save_every),
                       _dzeros(backend, T, length(rows), M, nsaved))
end

@kernel function record_rows_ka!(hist, z, rows, @Const(col))
    m, r = @index(Global, NTuple)
    @inbounds hist[r, m, col] = z[m, rows[r]]
end

# Store state of grid step `k` (1 = initial state) if it is an output step.
function _record_gpu!(rec::GpuRecorder, z::AbstractMatrix, k::Int)
    (k - 1) % rec.every == 0 || return nothing
    col = (k - 1) ÷ rec.every + 1
    nr = length(rec.rows)
    nr == 0 && return nothing
    backend = KernelAbstractions.get_backend(rec.hist)
    kern = record_rows_ka!(backend)
    kern(rec.hist, z, rec.rows, col; ndrange = (size(z, 1), nr))
    KernelAbstractions.synchronize(backend)
    return nothing
end

# One download; per-scenario (nrows, nsaved) matrices and the stored times.
function _recorder_output(rec::GpuRecorder, tvec)
    h = Array(rec.hist)
    M = size(h, 2)
    trajs = [h[:, m, :] for m in 1:M]
    return _saved_times(tvec, rec.every), trajs
end
