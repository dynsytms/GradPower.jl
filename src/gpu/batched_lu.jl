# Batched dense LU for the small cluster blocks of the GPU Schur integrators,
# written with KernelAbstractions so it runs on every backend. The blocks are
# `A[:, :, b]` (`n × n`, column-major) for `b = 1:batch`; one work item factors
# or solves one block, so there is no shared state between work items.

# LU with partial pivoting of every block, in place (LAPACK `getrf` layout:
# unit lower factor below the diagonal, upper factor on and above it).
# `ipiv[k, b]` is the row exchanged with row `k`; `info[b]` is 0, or the first
# column with an exactly zero pivot.
@kernel function batched_getrf_ka!(A, ipiv, info, @Const(n))
    b = @index(Global)
    @inbounds begin
        first_zero = 0
        for k in 1:n
            p = k
            amax = abs(A[k, k, b])
            for i in (k + 1):n
                v = abs(A[i, k, b])
                if v > amax
                    amax = v
                    p = i
                end
            end
            ipiv[k, b] = p
            if amax == 0
                first_zero == 0 && (first_zero = k)
            else
                if p != k
                    for j in 1:n
                        t = A[k, j, b]
                        A[k, j, b] = A[p, j, b]
                        A[p, j, b] = t
                    end
                end
                pivot = A[k, k, b]
                for i in (k + 1):n
                    A[i, k, b] /= pivot
                end
            end
            for j in (k + 1):n
                akj = A[k, j, b]
                for i in (k + 1):n
                    A[i, j, b] -= A[i, k, b] * akj
                end
            end
        end
        info[b] = first_zero
    end
end

# Solve with the factors of `batched_getrf_ka!`: `B[:, j, b] ← A_b⁻¹ B[:, j, b]`.
# One work item per (right-hand side, block).
@kernel function batched_getrs_ka!(B, @Const(A), @Const(ipiv), @Const(n))
    j, b = @index(Global, NTuple)
    @inbounds begin
        for k in 1:n
            p = ipiv[k, b]
            if p != k
                t = B[k, j, b]
                B[k, j, b] = B[p, j, b]
                B[p, j, b] = t
            end
        end
        for k in 1:n
            bk = B[k, j, b]
            for i in (k + 1):n
                B[i, j, b] -= A[i, k, b] * bk
            end
        end
        for kk in 1:n
            k = n - kk + 1
            bk = B[k, j, b] / A[k, k, b]
            B[k, j, b] = bk
            for i in 1:(k - 1)
                B[i, j, b] -= A[i, k, b] * bk
            end
        end
    end
end

"""
    _batched_lu_factor_ka!(backend, A, ipiv, info, w_k)

Factor the `w_k × w_k` blocks `A[:, :, b]` in place with partial pivoting,
using the KernelAbstractions kernel. `ipiv` is `w_k × batch`, `info` has one
entry per block (0, or the first zero pivot column).
"""
function _batched_lu_factor_ka!(backend::KernelAbstractions.Backend, A, ipiv, info, w_k::Integer)
    batch = size(A, 3)
    batch == 0 && return nothing
    batched_getrf_ka!(backend)(A, ipiv, info, Int(w_k); ndrange = batch)
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    _batched_lu_solve_ka!(backend, A, B, ipiv, w_k)

Overwrite `B[:, :, b]` (`w_k × nrhs`) with `A_b⁻¹ B[:, :, b]`, using the
factors and pivots of [`_batched_lu_factor_ka!`](@ref).
"""
function _batched_lu_solve_ka!(backend::KernelAbstractions.Backend, A, B, ipiv, w_k::Integer)
    nrhs = size(B, 2)
    batch = size(B, 3)
    (batch == 0 || nrhs == 0) && return nothing
    batched_getrs_ka!(backend)(B, A, ipiv, Int(w_k); ndrange = (nrhs, batch))
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    _batched_lu_factor!(backend, A, ipiv, info, w_k)
    _batched_lu_solve!(backend, A, B, ipiv, w_k)

Batched dense LU used by the integrators. The generic methods run the
KernelAbstractions kernels ([`_batched_lu_factor_ka!`](@ref),
[`_batched_lu_solve_ka!`](@ref)); a GPU extension may add methods for its
backend that call a vendor library (the CUDA extension uses cuBLAS).
"""
_batched_lu_factor!(backend::KernelAbstractions.Backend, A, ipiv, info, w_k::Integer) =
    _batched_lu_factor_ka!(backend, A, ipiv, info, w_k)

_batched_lu_solve!(backend::KernelAbstractions.Backend, A, B, ipiv, w_k::Integer) =
    _batched_lu_solve_ka!(backend, A, B, ipiv, w_k)

"""
    GpuBatchedLU

Holds packed dense A_k blocks for one w_k-group across all clusters
and scenarios, plus pivot storage, for the batched dense LU.

Layout: A_packed[w_k, w_k, n_clusters_in_group * M]
        B_packed[w_k, 2, n_clusters_in_group * M]
        ipiv[w_k, n_clusters_in_group * M]
"""
struct GpuBatchedLU{AF3, MI, VI}
    w_k::Int
    n_clusters::Int
    M::Int
    A_packed::AF3
    B_packed::AF3    # w_k x 2 x (n_clusters * M)
    C_packed::AF3    # 2 x w_k x (n_clusters * M)
    ipiv::MI         # w_k x (n_clusters * M)
    info::VI         # n_clusters * M
    # Clusters on the same bus subtract into the same S / reduced-RHS
    # entries; kernels that accumulate there run once per layer
    # (see `_bus_layers`). `bus` = network bus of each cluster in the group.
    layers::Vector{VI}
end

function GpuBatchedLU(backend::KernelAbstractions.Backend, w_k::Int, n_clusters::Int, M::Int;
                      bus = 1:n_clusters)
    batch = n_clusters * M
    A = _dzeros(backend, Float64, w_k, w_k, batch)
    B = _dzeros(backend, Float64, w_k, 2, batch)
    C = _dzeros(backend, Float64, 2, w_k, batch)
    ipiv = _dzeros(backend, Int32, w_k, batch)
    info = _dzeros(backend, Int32, batch)
    return GpuBatchedLU(w_k, n_clusters, M, A, B, C, ipiv, info, _bus_layers(backend, bus))
end

GpuBatchedLU(w_k::Int, n_clusters::Int, M::Int; kwargs...) =
    GpuBatchedLU(_default_gpu_backend(), w_k, n_clusters, M; kwargs...)

"""
    gpu_batched_lu_factor!(glu::GpuBatchedLU)

Factor all A_k blocks in place (partial pivoting); `glu.info` reports zero pivots.
"""
function gpu_batched_lu_factor!(glu::GpuBatchedLU)
    backend = KernelAbstractions.get_backend(glu.A_packed)
    _batched_lu_factor!(backend, glu.A_packed, glu.ipiv, glu.info, glu.w_k)
    return nothing
end

"""
    gpu_batched_lu_solve!(glu::GpuBatchedLU)

Solve A_k * x = B_packed with the factors of `gpu_batched_lu_factor!`.
Solution overwrites B_packed.
"""
function gpu_batched_lu_solve!(glu::GpuBatchedLU)
    backend = KernelAbstractions.get_backend(glu.A_packed)
    _batched_lu_solve!(backend, glu.A_packed, glu.B_packed, glu.ipiv, glu.w_k)
    return nothing
end
