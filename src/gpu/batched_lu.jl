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
    _batched_lu_factor!(backend, A, ipiv, info, w_k)

Factor the `w_k × w_k` blocks `A[:, :, b]` in place with partial pivoting.
`ipiv` is `w_k × batch`, `info` has one entry per block (0, or the first zero
pivot column). A GPU extension may add a method for its backend.
"""
function _batched_lu_factor!(backend::KernelAbstractions.Backend, A, ipiv, info, w_k::Integer)
    batch = size(A, 3)
    batch == 0 && return nothing
    batched_getrf_ka!(backend)(A, ipiv, info, Int(w_k); ndrange = batch)
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    _batched_lu_solve!(backend, A, B, ipiv, w_k)

Overwrite `B[:, :, b]` (`w_k × nrhs`) with `A_b⁻¹ B[:, :, b]`, using the
factors and pivots of [`_batched_lu_factor!`](@ref).
"""
function _batched_lu_solve!(backend::KernelAbstractions.Backend, A, B, ipiv, w_k::Integer)
    nrhs = size(B, 2)
    batch = size(B, 3)
    (batch == 0 || nrhs == 0) && return nothing
    batched_getrs_ka!(backend)(B, A, ipiv, Int(w_k); ndrange = (nrhs, batch))
    KernelAbstractions.synchronize(backend)
    return nothing
end
