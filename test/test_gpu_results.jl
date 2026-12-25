# Named results of the GPU integrators, once per target and solver of
# gpu_test_setup.jl.

isdefined(@__MODULE__, :GPU_TEST_TARGETS) || include(joinpath(@__DIR__, "gpu_test_setup.jl"))

function _gpu_result_setup()
    ex = joinpath(@__DIR__, "..", "examples")
    ps = from_psse(joinpath(ex, "ieee9_v33.raw"), joinpath(ex, "ieee9bus_gov.dyr"))
    build_network!(ps)
    runpf!(ps)
    dp = DynamicProblem(ps)
    initialize_dynamics!(dp, ps)
    return ps, dp
end

@testset "GPU named results ($(tgt.name), $(nameof(typeof(ls))))" for tgt in GPU_TEST_TARGETS, ls in tgt.solvers
    backend = tgt.backend
    ps, dp = _gpu_result_setup()
    M = 2
    dt = 1 / 120
    tf = 6dt
    add_event!(ps, ContingencyEvent(4, 0.1, 2dt, 4dt))
    newgbl() = GradPower.GpuBatchedLayout(dp, ps, M; backend, linear_solver=ls)
    for integrate in (GradPower.integrate_gpu_shared!, GradPower.integrate_gpu_cudss!,
                      GradPower.integrate_gpu_schur_cudss!)
        times, full = integrate(newgbl(), ps, tf)
        r = integrate(newgbl(), ps, tf; result=true, scenario_ids=[:a, :b])
        @test r isa SimulationResult
        @test r.times == times
        @test r.status == [:success, :success]
        @test r.scenario_ids == [:a, :b]
        @test r.metadata.integrator === :crank_nicolson
        @test r.metadata.event_be_steps == 0
        @test getproperty.(r.events, :action) == [:fault_on, :fault_off]
        @test length(r.channels) == length(dp.zvec)
        for m in 1:M
            @test r.trajectories[m] ≈ full[m] atol=1e-7
        end
        c = first(filter(c -> c.model == :genrou && c.name == :w, r.channels))
        @test speed(r, 1; scenario=:b) == r.trajectories[2][c.index, :]
        r_be = integrate(newgbl(), ps, tf; result=true, integrator=:backward_euler, event_be_steps=2)
        @test r_be.metadata.integrator === :backward_euler
        @test r_be.metadata.event_be_steps == 0
    end
    empty!(ps.dynamic.events)
    r = GradPower.integrate_gpu_shared_multi!(newgbl(), ps, tf, [4, 5], [0.1, 0.1], 2dt, 4dt;
                                        result=true, scenario_ids=[:a, :b], save_every=2,
                                        event_be_steps=1)
    @test r isa SimulationResult
    @test r.metadata.integrator === :crank_nicolson
    @test r.metadata.event_be_steps == 1
    @test length(r.events) == 4
    @test Set(e.details.scenario for e in r.events) == Set([:a, :b])
    @test Set(e.details.bus for e in r.events) == Set([ps.buses[4].i, ps.buses[5].i])
    @test size(r.trajectories[1], 2) == length(r.times) == 4
end
