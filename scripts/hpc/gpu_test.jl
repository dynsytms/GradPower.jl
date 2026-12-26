# Run GradPower's GPU test suite against the devices of this node: CUDA (NVIDIA)
# or oneAPI (Intel), whichever is installed in the active environment.
# Driven by scripts/hpc/gpu-test-polaris.sh and gpu-test-aurora.sh; standalone:
#
#   julia --project=$GP_ENV scripts/hpc/gpu_test.jl
#
# The tests run once per backend and sparse direct solver (see
# test/gpu_test_setup.jl). The script fails when no GPU target is available:
# a run without a device is not a GPU validation.

using Pkg
haskey(ENV, "GP_ENV") && Pkg.activate(ENV["GP_ENV"])

const HAS_CUDA_PKG = Base.identify_package("CUDA") !== nothing
const HAS_ONEAPI_PKG = Base.identify_package("oneAPI") !== nothing
HAS_CUDA_PKG || HAS_ONEAPI_PKG || error("neither CUDA.jl nor oneAPI.jl is installed in the active environment")

if HAS_CUDA_PKG
    using CUDA
    println("=== CUDA.functional() = ", CUDA.functional(),
            " ; runtime = ", CUDA.functional() ? string(CUDA.runtime_version()) : "n/a", " ===")
    CUDA.functional() && CUDA.versioninfo()
end
if HAS_ONEAPI_PKG
    using oneAPI
    println("=== oneAPI.functional() = ", oneAPI.functional(),
            " ; devices = ", oneAPI.functional() ? length(collect(oneAPI.devices())) : 0, " ===")
end

using GradPower, Test, LinearAlgebra, SparseArrays

repo = get(ENV, "GRADPOWER_DIR", abspath(joinpath(@__DIR__, "..", "..")))
include(joinpath(repo, "test", "gpu_test_setup.jl"))
any(t -> t.name in ("CUDA", "oneAPI"), GPU_TEST_TARGETS) ||
    error("no functional GPU with a sparse direct solver — run this on a compute node")

@testset "GPU suite" begin
    for f in ("test_batched_lu_ka.jl", "test_gpu_backend.jl", "test_gpu_results.jl", "test_lockstep.jl")
        include(joinpath(repo, "test", f))
    end
end
