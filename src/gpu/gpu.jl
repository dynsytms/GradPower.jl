# Portable GPU integrators. Everything here is written against
# KernelAbstractions, so the same code runs on CUDABackend (ext/GradPowerCUDAExt),
# oneAPIBackend (ext/GradPowerOneAPIExt) and the KernelAbstractions CPU backend.
# A GPU extension only registers its backend and may specialize a few hooks
# (`_default_linear_solver`, `_batched_lu_factor!`, `_batched_lu_solve!`).

# Constructors `() -> backend or nothing` of the loaded GPU packages, in
# registration order. `nothing` means the package has no usable device here.
const _GPU_BACKENDS = Any[]

"""
    _register_gpu_backend!(make_backend)

Register a GPU backend. `make_backend()` returns a KernelAbstractions backend,
or `nothing` when no device is usable. Called from the `__init__` of a GPU
extension.
"""
function _register_gpu_backend!(make_backend)
    make_backend in _GPU_BACKENDS || push!(_GPU_BACKENDS, make_backend)
    return nothing
end

"""
    _default_gpu_backend() -> KernelAbstractions.Backend

Backend of the first registered GPU package with a usable device.
"""
function _default_gpu_backend()
    for make_backend in _GPU_BACKENDS
        backend = make_backend()
        backend === nothing || return backend
    end
    error("no GPU backend available: load CUDA.jl or oneAPI.jl on a machine with a usable device, " *
          "or pass `backend = ...` (for example `KernelAbstractions.CPU()`)")
end

"""
    _default_linear_solver(backend, M) -> AbstractDirectSolverBackend

Sparse direct solver used by a `GpuBatchedLayout` of `M` scenarios on `backend`
when none is given: SparseDirectSolver.jl, the solver that runs on every
backend. The CUDA extension selects between cuDSS and SparseDirectSolver.jl
(see [`default_gpu_backend`](@ref)).
"""
_default_linear_solver(::KernelAbstractions.Backend, M::Integer) = SparseDirectSolverBackend()

include("profile.jl")
include("device_utils.jl")
include("batched_lu.jl")
include("tables.jl")
include("layout.jl")
include("kernels.jl")
include("schur.jl")
include("recorder.jl")
include("integrators.jl")
