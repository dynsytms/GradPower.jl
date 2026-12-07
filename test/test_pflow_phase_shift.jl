function _phase_shifted_case9()
    root = abspath(joinpath(@__DIR__, ".."))
    ps = GradPower.from_psse(joinpath(root, "examples", "ieee9_v33.raw"),
                             joinpath(root, "examples", "ieee9bus.dyr"))
    xfmrs = [br for br in ps.branches if br.tap > 0.0]
    @test length(xfmrs) >= 2
    xfmrs[1].shift = 10.0
    xfmrs[1].tap = 1.03
    xfmrs[2].shift = -7.0
    xfmrs[2].tap = 0.97
    GradPower.build_network!(ps)
    return ps
end

function _specified_injections(ps)
    n = length(ps.buses)
    p = zeros(n)
    q = zeros(n)
    for gen in ps.gens
        p[gen.bus] += gen.psch
        q[gen.bus] += gen.qsch
    end
    for load in ps.loads
        p[load.bus] -= load.pd
        q[load.bus] += load.qd
    end
    return p, q
end

@testset "Power flow with phase-shifting transformers" begin
    ps = _phase_shifted_case9()
    Y = ps.network.ybus
    @test norm(Y - transpose(Y)) > 1e-3

    bus_type = [bus.type for bus in ps.buses]
    pspec, qspec = _specified_injections(ps)
    GradPower.runpf!(ps; enforce_q_limits=false)

    V = [bus.v0m * cis(bus.v0a) for bus in ps.buses]
    S = V .* conj.(Y * V)
    pq = bus_type .== 1
    pqv = bus_type .!= 3

    @testset "specified injections are reproduced" begin
        @test maximum(abs, real.(S)[pqv] .- pspec[pqv]) <= 1e-8
        @test maximum(abs, imag.(S)[pq] .- qspec[pq]) <= 1e-8
    end

    @testset "transposed Ybus does not satisfy the equations" begin
        S_t = V .* conj.(transpose(Y) * V)
        @test norm(S_t - S, Inf) > 1e-3
    end

    @testset "dynamic initialization is an equilibrium" begin
        dp = GradPower.DynamicProblem(ps)
        GradPower.initialize_dynamics!(dp, ps)
        f = zeros(length(dp.zvec))
        GradPower.rhs_fun!(f, dp.zvec, dp.uvec, dp.pvec, ps)
        @test maximum(abs, f) < 1e-10
    end

    @testset "power-flow Jacobian matches finite differences" begin
        ybus_t = sparse(transpose(Y))
        nb = length(ps.buses)
        pq_idx = cumsum(pq) .* pq
        pqv_bus = (bus_type .== 1) .| (bus_type .== 2)
        pqv_idx = cumsum(pqv_bus) .* pqv_bus
        npq = sum(pq)
        pinj, qinj = pspec, qspec

        x = zeros(npq + sum(pqv_bus))
        for i in 1:nb
            pq_idx[i] > 0 && (x[pq_idx[i]] = 1.0 + 0.02 * sin(i))
            pqv_idx[i] > 0 && (x[npq + pqv_idx[i]] = 0.1 * cos(2i) - 0.05)
        end
        vmag = [bus.v0m for bus in ps.buses]
        vang = [bus.v0a for bus in ps.buses]

        function res(xx)
            f = zeros(length(xx))
            GradPower.resfun!(f, xx, copy(vmag), copy(vang), pinj, qinj, ybus_t,
                              bus_type, pq_idx, pqv_idx)
            return f
        end

        vmag_x = copy(vmag); vang_x = copy(vang)
        for i in 1:nb
            pq_idx[i] > 0 && (vmag_x[i] = x[pq_idx[i]])
            pqv_idx[i] > 0 && (vang_x[i] = x[npq + pqv_idx[i]])
        end
        Sx = (vmag_x .* cis.(vang_x)) .* conj.(Y * (vmag_x .* cis.(vang_x)))
        fx = res(x)
        @test fx[1:npq] ≈ imag.(Sx)[pq] .- qinj[pq] atol=1e-12
        @test fx[npq+1:end] ≈ real.(Sx)[pqv_bus] .- pinj[pqv_bus] atol=1e-12

        J = Matrix(GradPower.construct_jacobian(x, copy(vmag), copy(vang), pinj, qinj,
                                                ybus_t, bus_type, pq_idx, pqv_idx))
        J_fd = FiniteDiff.finite_difference_jacobian(res, x, Val(:central))
        @test norm(J - J_fd, Inf) / norm(J_fd, Inf) < 1e-6
    end
end
