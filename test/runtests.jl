using GradPower
using Test
using SparseArrays
using LinearAlgebra
using FiniteDiff

include("test_optional_nlp.jl")

include("test_case9data.jl")

@testset "static" begin
    @testset "network" begin
        include("test_network.jl")
    end
    @testset "power flow" begin
        include("test_pflow.jl")
        include("test_pflow_phase_shift.jl")
        include("test_pflow_qlimits.jl")
        include("test_cpf.jl")
        include("test_cpf_events.jl")
        include("test_cpf_safeguards.jl")
        include("test_cpf_validation.jl")
        include("test_cpf_results.jl")
        include("test_cpf_plotting.jl")
        include("test_cpf_statistics.jl")
    end
    include("test_matpower_parser.jl")
    include("test_impedance_correction.jl")
    include("test_dyr_coverage.jl")
    include("test_state_metadata.jl")
    include("test_regression_helpers.jl")
end
@testset "dynamic" begin
    include("test_integrate.jl")
    include("test_tgov1_limits.jl")
    include("test_exciter_saturation.jl")
    include("test_recorder.jl")
    include("test_results.jl")
    include("test_queries.jl")
    include("test_interactions.jl")
    include("test_plotting.jl")
    include("test_crank_nicolson.jl")
    include("test_early_stop.jl")
    include("test_load_step.jl")
    include("test_events_ext.jl")
end
@testset "perc2" begin
    include("perc2_helpers.jl")
    include("test_perc2_core.jl")
    include("test_perc2_network.jl")
    include("test_perc2_dyr_batched.jl")
end
@testset "layout" begin
    include("test_layout.jl")
end
@testset "clusters" begin
    include("test_clusters.jl")
end
@testset "kernels" begin
    include("test_genrou_kernel.jl")
    include("test_ieesgo_kernel.jl")
    include("test_zipload_kernel.jl")
    include("test_kernel_allocations.jl")
    include("test_device_kernels.jl")
    include("test_fd_jacobian.jl")
end
@testset "ka_wrappers" begin
    include("test_ka_wrappers.jl")
end
@testset "batched_layout" begin
    include("test_batched_layout.jl")
end
@testset "direct_solver" begin
    include("test_direct_solver.jl")
end
@testset "gpu_backend" begin
    include("test_gpu_backend.jl")
    include("test_gpu_results.jl")
end
@testset "coupling" begin
    include("test_coupling.jl")
end
@testset "lockstep" begin
    include("test_lockstep.jl")
end
@testset "psse_reference" begin
    include("psse_reference/runtests.jl")
end
