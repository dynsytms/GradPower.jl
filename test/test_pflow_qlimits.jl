# Generator reactive-limit enforcement in the power flow (PV -> PQ switching).
#
# The behaviour under test is `runpf!(...; enforce_q_limits=true)`.

const QL_ROOT = abspath(joinpath(@__DIR__, ".."))

function _ql_system(raw, dyr)
    ps = GradPower.from_psse(joinpath(QL_ROOT, "examples", raw),
                             joinpath(QL_ROOT, "examples", dyr))
    GradPower.build_network!(ps)
    return ps
end

_ql_violations(ps; tol=1e-6) =
    count(g -> g.qsch > g.qmax + tol || g.qsch < g.qmin - tol, ps.gens)

@testset "Power flow reactive limits" begin

    @testset "limits are parsed onto Gen" begin
        ps = _ql_system("IEEE39.raw", "IEEE39_gov.dyr")
        @test all(g -> isfinite(g.qmax) && isfinite(g.qmin), ps.gens)
        @test all(g -> g.qmax >= g.qmin, ps.gens)
        # Gen's 6-argument form must stay usable and mean "no limits".
        g = GradPower.Gen(1, "1", 0.5, 0.1, 100.0, true)
        @test g.qmax == Inf && g.qmin == -Inf
    end

    @testset "default enforces limits" begin
        a = _ql_system("IEEE39.raw", "IEEE39_gov.dyr")
        b = _ql_system("IEEE39.raw", "IEEE39_gov.dyr")
        npin = GradPower.runpf!(a)
        @test npin > 0
        @test GradPower.runpf!(b; enforce_q_limits=true) == npin
        for (x, y) in zip(a.buses, b.buses)
            @test x.v0m == y.v0m
            @test x.v0a == y.v0a
            @test x.type == y.type
        end
    end

    @testset "IEEE9 has no binding limits, so enforcement is a no-op" begin
        off = _ql_system("ieee9_v33.raw", "ieee9bus_gov.dyr")
        on  = _ql_system("ieee9_v33.raw", "ieee9bus_gov.dyr")
        GradPower.runpf!(off; enforce_q_limits=false)
        @test GradPower.runpf!(on; enforce_q_limits=true) == 0
        for (x, y) in zip(off.buses, on.buses)
            @test isapprox(x.v0m, y.v0m; atol=1e-12)
            @test isapprox(x.v0a, y.v0a; atol=1e-12)
        end
    end

    @testset "IEEE39 violates without enforcement and does not with it" begin
        off = _ql_system("IEEE39.raw", "IEEE39_gov.dyr")
        GradPower.runpf!(off; enforce_q_limits=false)
        @test _ql_violations(off) > 0

        on = _ql_system("IEEE39.raw", "IEEE39_gov.dyr")
        npin = GradPower.runpf!(on; enforce_q_limits=true)
        @test npin > 0
        @test _ql_violations(on) == 0
        # Every pinned bus is one that started PV and is now PQ, and its
        # generators sit exactly on a bound.
        for (i, bus) in enumerate(on.buses)
            bus.type == 1 || continue
            off.buses[i].type == 2 || continue
            for g in on.gens
                g.bus == i || continue
                @test g.qsch ≈ g.qmax || g.qsch ≈ g.qmin
            end
        end
    end

    @testset "co-located generators: same fraction of each unit's reactive range" begin
        # Units at one PV bus share the bus total in proportion to their
        # reactive ranges (MATPOWER's rule): every unit sits at the same
        # fraction of its own range, and the bus total is preserved.
        ps = _ql_system("IEEE39.raw", "IEEE39_gov.dyr")
        GradPower.runpf!(ps; enforce_q_limits=true)
        by_bus = Dict{Int,Vector{Int}}()
        for (i, g) in enumerate(ps.gens)
            push!(get!(by_bus, g.bus, Int[]), i)
        end
        for (bus, gidx) in by_bus
            length(gidx) > 1 || continue
            frac = [(ps.gens[g].qsch - ps.gens[g].qmin) / (ps.gens[g].qmax - ps.gens[g].qmin) for g in gidx]
            @test all(f -> f ≈ frac[1], frac)
        end
        # The rule itself, on a bus with a small unit next to a large one.
        ps2 = deepcopy(ps)
        g1, g2 = ps2.gens[1], ps2.gens[2]
        g1.qmin, g1.qmax, g2.qmin, g2.qmax = -0.01, 0.035, -0.2, 0.57
        GradPower._distribute_q!(ps2, [1, 2], 0.3, true)
        @test g1.qsch + g2.qsch ≈ 0.3
        @test (g1.qsch - g1.qmin) / 0.045 ≈ (g2.qsch - g2.qmin) / 0.77
        @test g1.qmin <= g1.qsch <= g1.qmax
        GradPower._distribute_q!(ps2, [1, 2], 0.3, false)
        @test g1.qsch == g2.qsch == 0.15
    end
end
