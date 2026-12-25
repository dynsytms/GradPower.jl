module GradPowerOneAPIExt

# oneAPI.jl (Intel GPU) backend of the portable GPU integrators (src/gpu/).
# The data structures, kernels and integrators live in GradPower; this
# extension registers oneAPIBackend. The sparse direct solver is
# SparseDirectSolver.jl (`using SparseDirectSolver`), the default of
# `GradPower._default_linear_solver`. The GradPower names are imported for
# parity with GradPowerCUDAExt.

using oneAPI
using KernelAbstractions

using GradPower
using GradPower: CuDSSPreconditioner, refresh_cudss_preconditioner!, GpuBatchedLU,
    gpu_batched_lu_factor!, gpu_batched_lu_solve!, GpuBatchedLayout, GpuSchurOperator,
    integrate_gpu_cudss!, integrate_gpu_schur_cudss!, integrate_gpu_shared!,
    integrate_gpu_shared_multi!

"""
    select_device!(index) -> index

Bind this process to the Intel GPU number `index` (1-based) of `oneAPI.devices()`,
taken modulo the device count. With `ZE_FLAT_DEVICE_HIERARCHY=FLAT` every tile
is one device, so MPI rank `r` of a node (0-based local rank) uses
`select_device!(r + 1)`.
"""
function select_device!(index::Integer)
    devs = collect(oneAPI.devices())
    isempty(devs) && error("no oneAPI device available")
    i = mod1(Int(index), length(devs))
    oneAPI.device!(devs[i])
    return i
end

_functional_backend() = oneAPI.functional() ? oneAPIBackend() : nothing

function __init__()
    GradPower._register_gpu_backend!(_functional_backend)
    return nothing
end

end # module GradPowerOneAPIExt
