# Targets of the GPU tests: every KernelAbstractions backend the GPU integrators
# can run on in this environment, each with its sparse direct solvers.
#
#   CUDA.jl with a functional device     CUDSSBackend and/or SparseDirectSolverBackend
#   oneAPI.jl with a functional device   SparseDirectSolverBackend
#   KernelAbstractions CPU backend       SparseDirectSolverBackend, only when the
#                                        environment variable GRADPOWER_TEST_KA_CPU is 1
#
# Without a target the GPU test sets are empty: nothing is tested, which is not
# a GPU validation.

using LinearAlgebra, SparseArrays

struct GpuTestTarget
    name::String
    backend::Any
    solvers::Vector{GradPower.AbstractDirectSolverBackend}
end

# Host array -> array on the target's backend
todev(backend, x::AbstractArray) = GradPower._to_device(backend, x)

_gpu_test_load(pkg::Symbol) = Base.identify_package(String(pkg)) !== nothing &&
    try
        @eval using $pkg
        true
    catch err
        @info "$pkg failed to load, its GPU tests are skipped" err
        false
    end

const GPU_TEST_HAS_SDS = _gpu_test_load(:SparseDirectSolver)
const GPU_TEST_HAS_CUDA = _gpu_test_load(:CUDA)
const GPU_TEST_CUDA_OK = GPU_TEST_HAS_CUDA && CUDA.functional()
const GPU_TEST_HAS_CUDSS = GPU_TEST_CUDA_OK && _gpu_test_load(:CUDSS)
const GPU_TEST_HAS_ONEAPI = _gpu_test_load(:oneAPI)
const GPU_TEST_ONEAPI_OK = GPU_TEST_HAS_ONEAPI && oneAPI.functional()

const GPU_TEST_TARGETS = GpuTestTarget[]

let solvers = GradPower.AbstractDirectSolverBackend[]
    GPU_TEST_HAS_CUDSS && push!(solvers, CUDSSBackend())
    GPU_TEST_CUDA_OK && GPU_TEST_HAS_SDS && push!(solvers, SparseDirectSolverBackend())
    if !isempty(solvers)
        push!(GPU_TEST_TARGETS, GpuTestTarget("CUDA", CUDABackend(), solvers))
    elseif GPU_TEST_CUDA_OK
        @info "CUDA is functional but neither CUDSS.jl nor SparseDirectSolver.jl loads: CUDA GPU tests are skipped"
    end
end
if GPU_TEST_ONEAPI_OK
    if GPU_TEST_HAS_SDS
        push!(GPU_TEST_TARGETS, GpuTestTarget("oneAPI", oneAPIBackend(), [SparseDirectSolverBackend()]))
    else
        @info "oneAPI is functional but SparseDirectSolver.jl does not load: oneAPI GPU tests are skipped"
    end
end
if get(ENV, "GRADPOWER_TEST_KA_CPU", "0") == "1"
    if GPU_TEST_HAS_SDS
        push!(GPU_TEST_TARGETS, GpuTestTarget("KA-CPU", GradPower.KernelAbstractions.CPU(),
                                              [SparseDirectSolverBackend()]))
    else
        @info "GRADPOWER_TEST_KA_CPU=1 but SparseDirectSolver.jl does not load: KA-CPU tests are skipped"
    end
end

if isempty(GPU_TEST_TARGETS)
    @info "No GPU test target (no functional CUDA or oneAPI device, GRADPOWER_TEST_KA_CPU != 1): GPU tests are skipped"
else
    @info "GPU test targets: " * join(["$(t.name) [" * join(string.(nameof.(typeof.(t.solvers))), ", ") * "]"
                                       for t in GPU_TEST_TARGETS], "; ")
end
