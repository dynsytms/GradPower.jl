# Backend-agnostic device helpers for the GPU integrators: host-to-device
# transfers and a plain CSR container with a KernelAbstractions SpMV. Nothing
# here depends on a GPU package; the arrays live on whichever
# KernelAbstractions backend is passed in (CPU(), CUDABackend(), oneAPIBackend()).

"""
    _to_device(backend, x::AbstractArray)

Copy the host array `x` to a new array on `backend`.
"""
function _to_device(backend::KernelAbstractions.Backend, x::AbstractArray{T}) where {T}
    src = x isa Array ? x : Array{T}(x)
    y = KernelAbstractions.allocate(backend, T, size(src))
    isempty(src) || copyto!(y, src)
    return y
end

"""
    _dzeros(backend, T, dims...)

Zero-initialized array of element type `T` on `backend`.
"""
_dzeros(backend::KernelAbstractions.Backend, ::Type{T}, dims::Integer...) where {T} =
    KernelAbstractions.zeros(backend, T, dims...)

"""
    DeviceCSR(rowPtr, colVal, nzVal, m, n)

One-based CSR matrix of size `m × n` whose arrays live on a KernelAbstractions
backend. It only carries the three arrays: the sparse direct solvers take them
as raw CSR (`ds_solver(backend, rowPtr, colVal, nzVal, structure, view)`), and
products go through [`csr_mv!`](@ref).
"""
struct DeviceCSR{VI<:AbstractVector{Int32}, VF<:AbstractVector{Float64}}
    rowPtr::VI
    colVal::VI
    nzVal::VF
    m::Int
    n::Int
end

Base.size(A::DeviceCSR) = (A.m, A.n)
Base.size(A::DeviceCSR, d::Integer) = d == 1 ? A.m : d == 2 ? A.n : 1
SparseArrays.nnz(A::DeviceCSR) = length(A.nzVal)

# CSR arrays of `A` on the host: the CSC arrays of transpose(A), column
# indices sorted within each row.
function _csr_host_arrays(A::SparseMatrixCSC)
    At = copy(transpose(A))
    return Int32.(At.colptr), Int32.(At.rowval), Float64.(At.nzval)
end

"""
    _csc_to_device_csr(backend, A::SparseMatrixCSC) -> DeviceCSR

CSR copy of `A` on `backend`, built on the host. Stored zeros are kept, so the
pattern is the one of `A`.
"""
function _csc_to_device_csr(backend::KernelAbstractions.Backend, A::SparseMatrixCSC)
    rowptr, colval, nzval = _csr_host_arrays(A)
    return DeviceCSR(_to_device(backend, rowptr), _to_device(backend, colval),
                     _to_device(backend, nzval), size(A, 1), size(A, 2))
end

@kernel function csr_mv_ka!(y, @Const(rowptr), @Const(colval), @Const(nzval), @Const(x))
    i = @index(Global)
    @inbounds begin
        acc = zero(eltype(y))
        for k in rowptr[i]:(rowptr[i + 1] - one(eltype(rowptr)))
            acc += nzval[k] * x[colval[k]]
        end
        y[i] = acc
    end
end

"""
    csr_mv!(y, A::DeviceCSR, x)

`y = A * x` on the backend of `y`, one work item per row.
"""
function csr_mv!(y::AbstractVector, A::DeviceCSR, x::AbstractVector)
    A.m == 0 && return y
    backend = KernelAbstractions.get_backend(y)
    csr_mv_ka!(backend)(y, A.rowPtr, A.colVal, A.nzVal, x; ndrange = A.m)
    KernelAbstractions.synchronize(backend)
    return y
end
