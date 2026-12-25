module GradPowerCUDAExt

# CUDA.jl backend of the portable GPU integrators (src/gpu/). The data
# structures, kernels and integrators live in GradPower; this extension
# registers CUDABackend, selects the default sparse direct solver and can route
# the batched dense LU to cuBLAS. The GradPower names are imported so that
# `Base.get_extension(GradPower, :GradPowerCUDAExt).GpuBatchedLayout` etc. keep
# working.

using CUDA
using CUDA.CUBLAS
using LinearAlgebra
using SparseArrays
using KernelAbstractions

using GradPower
using GradPower: CuDSSPreconditioner, refresh_cudss_preconditioner!, GpuGenrouArrays,
    GpuZIPLoadArrays, GpuStaticGenArrays, _bus_layers, GpuIEESGOArrays, GpuTGOV1Arrays,
    GpuSEXSArrays, GpuESDC1AArrays, GpuIEEESTArrays, MAX_UBATCH, _ubatch_chunk,
    ChunkedBatchSolver, _chunked_batch_solver, _execute_chunks!, _factor_chunks!, GpuBatchedLU,
    gpu_batched_lu_factor!, gpu_batched_lu_solve!, GpuBatchedLayout, build_bus_injection_index,
    _residual_all_scenarios_gpu!, _jacobian_all_scenarios_gpu!, _beuler_all_scenarios_gpu!,
    _cn_anchor_add_gpu!, _resolve_gpu_integrator, _beuler_jac_all_scenarios_gpu!,
    GpuSchurOperator, _schur_extract_and_factor_gpu!, _schur_assemble_S_gpu!,
    _schur_assemble_S_batched_gpu!, SHARED_P_RHO, _factor_shared_P_gpu!,
    _precompute_woodbury_gpu!, _newton_step_shared_gpu!, integrate_gpu_shared!,
    _precompute_woodbury_multi_gpu!, _precompute_per_scenario_jac_diag!,
    _newton_step_shared_multi_gpu!, integrate_gpu_shared_multi!, _newton_with_retry!,
    _newton_step_schur_cudss_gpu!, _newton_loop_schur_cudss_gpu!, GpuRecorder, _record_gpu!,
    _recorder_output, _newton_step_cudss_gpu!, _newton_loop_cudss_gpu!, _add_to_row!,
    integrate_gpu_cudss!, integrate_gpu_schur_cudss!

# The portable KernelAbstractions kernels are the default. Setting the
# environment variable GRADPOWER_BATCHED_LU=cublas before loading selects
# cuBLAS getrf/getrs_strided_batched! instead (for comparisons).
const USE_CUBLAS_BATCHED_LU = Ref(false)


function GradPower._batched_lu_factor!(backend::CUDABackend, A::CuArray{Float64, 3},
                                       ipiv::CuMatrix{Int32}, info::CuVector{Int32}, w_k::Integer)
    if USE_CUBLAS_BATCHED_LU[]
        CUDA.CUBLAS.getrf_strided_batched!(A, ipiv, info)
    else
        invoke(GradPower._batched_lu_factor!,
               Tuple{KernelAbstractions.Backend, Any, Any, Any, Integer}, backend, A, ipiv, info, w_k)
    end
    return nothing
end

function GradPower._batched_lu_solve!(backend::CUDABackend, A::CuArray{Float64, 3},
                                      B::CuArray{Float64, 3}, ipiv::CuMatrix{Int32}, w_k::Integer)
    if USE_CUBLAS_BATCHED_LU[]
        CUDA.CUBLAS.getrs_strided_batched!('N', A, B, ipiv)
    else
        invoke(GradPower._batched_lu_solve!,
               Tuple{KernelAbstractions.Backend, Any, Any, Any, Integer}, backend, A, B, ipiv, w_k)
    end
    return nothing
end

# cuDSS for small batches, SparseDirectSolver.jl for large ones (when loaded).
GradPower._default_linear_solver(::CUDABackend, M::Integer) = GradPower.default_gpu_backend(M)

_functional_backend() = CUDA.functional() ? CUDABackend() : nothing

function __init__()
    USE_CUBLAS_BATCHED_LU[] = lowercase(get(ENV, "GRADPOWER_BATCHED_LU", "ka")) == "cublas"
    GradPower._register_gpu_backend!(_functional_backend)
    return nothing
end

end # module GradPowerCUDAExt
