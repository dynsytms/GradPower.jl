# PSS/E switched-shunt voltage control in the power flow.
#
# The behaviour under test is `runpf!(...; switch_shunts=true)`.

const SW_EX = joinpath(@__DIR__, "..", "examples")

# ieee9 with `records` as its SWITCHED SHUNT section.
function _sw_system(records::Vector{String}; dyr=nothing)
    lines = readlines(joinpath(SW_EX, "ieee9_v33.raw"))
    i = findfirst(l -> occursin("BEGIN SWITCHED SHUNT DATA", l), lines)
    path = tempname() * ".raw"
    write(path, join([lines[1:i]; records; lines[i+1:end]], "\n") * "\n")
    ps = GradPower.from_psse(path, dyr === nothing ? nothing : joinpath(SW_EX, dyr))
    rm(path)
    GradPower.build_network!(ps)
    return ps
end

_sw_vm(ps, ext) = ps.buses[ps.busmap[ext]].v0m
_sw_b(ps, k=1) = ps.shunts[ps.switched_shunts[k].shunt].bsh

# max |S - V conj(Y V)| against the specified injections, with Y rebuilt from scratch.
function _sw_mismatch(ps)
    Y = GradPower.create_ybus_complex(ps)
    V = [b.v0m * cis(b.v0a) for b in ps.buses]
    S = V .* conj.(Y * V)
    spec = zeros(ComplexF64, length(V))
    for g in ps.gens; spec[g.bus] += g.psch + im * g.qsch; end
    for l in ps.loads; spec[l.bus] += -l.pd + im * l.qd; end
    pq = [i for (i, b) in enumerate(ps.buses) if b.type == 1]
    pv = [i for (i, b) in enumerate(ps.buses) if b.type == 2]
    return max(maximum(abs, real.(S[[pq; pv]] - spec[[pq; pv]])), maximum(abs, imag.(S[pq] - spec[pq])))
end

_sw_ybus_consistent(ps) =
    GradPower.realify_ybus(GradPower.create_ybus_complex(ps)) == ps.network.ybus_real

@testset "Switched shunt control" begin

    @testset "parser" begin
        raw = GradPower.SwitchedShuntRaw(
            "49508,1,0,1,1.04550,1.02000,    0,100.0,'        ',   18.00, 2,  18.00, 2,   8.50")
        @test raw.busn == 49508
        @test (raw.modsw, raw.adjm, raw.status, raw.swrem) == (1, 0, 1, 0)
        @test raw.vswhi == 1.0455 && raw.vswlo == 1.02
        @test raw.binit == 18.0
        @test raw.blocks == [(2, 18.0), (2, 8.5)]

        raw = GradPower.SwitchedShuntRaw(
            "7,1,1,1,1.05,0.95,12,100.0,'A, B',  -5.0, 1, -10.0, 0, 3.0, 3, 4.0, 0, 0.0 / comment")
        @test raw.swrem == 12 && raw.adjm == 1
        @test raw.binit == -5.0
        @test raw.blocks == [(1, -10.0), (3, 4.0)]

        raw = GradPower.SwitchedShuntRaw("9,0,0,1,1.0,1.0,0,100.0,'',2.0")
        @test raw.blocks == Tuple{Int,Float64}[] && raw.modsw == 0
    end

    @testset "ladders" begin
        steps = GradPower.switched_shunt_steps
        blocks = [(1, -20.0), (2, 10.0), (1, 5.0), (1, -5.0)]
        @test steps(blocks, 0, 100.0) ≈ [-0.25, -0.2, 0.0, 0.1, 0.2, 0.25]
        @test steps([(1, -10.0), (1, 5.0)], 1, 100.0) ≈ [-0.1, -0.05, 0.0, 0.05]
        @test steps([(2, 10.0), (1, 5.0)], 1, 100.0) ≈ [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
        @test steps([(2, 10.0), (1, 5.0)], 0, 100.0) ≈ [0.0, 0.1, 0.2, 0.25]
        @test steps(Tuple{Int,Float64}[], 0, 100.0) == [0.0]
        many = [(30, 1.0), (30, 1.1234567), (30, 1.3456789), (30, 1.7654321)]
        @test (@test_logs (:warn, r"more than") steps(many, 1, 100.0)) == steps(many, 0, 100.0)
    end

    @testset "model construction" begin
        ps = _sw_system([
            "5,1,0,1,1.01,0.99,0,100.0,'',50.0, 2, 25.0, 1, -10.0",
            "6,0,0,1,1.01,0.99,0,100.0,'',5.0, 1, 5.0",
            "8,1,0,0,1.01,0.99,0,100.0,'',5.0, 1, 5.0",
            "4,2,1,1,1.05,0.95,9,100.0,'',0.0, 1, 10.0, 1, 10.0"])
        @test length(ps.switched_shunts) == 3
        @test length(ps.shunts) == 3
        ss = ps.switched_shunts[1]
        @test ps.shunts[ss.shunt].bsh == 0.5
        @test ss.bus == ss.reg_bus == ps.busmap[5]
        @test ss.steps ≈ [-0.1, 0.0, 0.25, 0.5]
        @test ps.switched_shunts[2].mode == 0
        s3 = ps.switched_shunts[3]
        @test s3.reg_bus == ps.busmap[9] && s3.bus == ps.busmap[4]
        @test s3.steps ≈ [0.0, 0.1, 0.2]
        @test (s3.vlo, s3.vhi) == (0.95, 1.05)
    end

    @testset "off by default is unchanged" begin
        base = _sw_system(String[])
        ps = _sw_system(["5,1,0,1,0.9,0.8,0,100.0,'',0.0, 2, 25.0"])
        ps_noswsh = _sw_system(["5,0,0,1,1.01,0.99,0,100.0,'',0.0, 1, 1.0"])
        GradPower.runpf!(base); GradPower.runpf!(ps); GradPower.runpf!(ps_noswsh)
        for p in (ps, ps_noswsh)
            @test [b.v0m for b in p.buses] == [b.v0m for b in base.buses]
            @test [b.v0a for b in p.buses] == [b.v0a for b in base.buses]
            @test [g.qsch for g in p.gens] == [g.qsch for g in base.gens]
        end
        @test _sw_b(ps) == 0.0
        # switching enabled but nothing out of band changes nothing either
        GradPower.runpf!(ps_noswsh; switch_shunts=true)
        @test [b.v0m for b in ps_noswsh.buses] == [b.v0m for b in base.buses]
        # and a shunt inside its band keeps BINIT even when BINIT is off the ladder
        inband = _sw_system(["5,1,0,1,1.2,0.8,0,100.0,'',3.3, 2, 25.0"])
        GradPower.runpf!(inband; switch_shunts=true)
        @test _sw_b(inband) == 0.033
        @test _sw_ybus_consistent(inband)
    end

    @testset "over-voltage steps capacitors out" begin
        ps = _sw_system(["5,1,0,1,1.00,0.97,0,100.0,'',100.0, 4, 25.0"])
        GradPower.runpf!(ps)
        @test _sw_vm(ps, 5) > 1.0
        GradPower.runpf!(ps; switch_shunts=true)
        ss = ps.switched_shunts[1]
        b = _sw_b(ps)
        @test b in ss.steps
        @test b < 1.0
        v = _sw_vm(ps, 5)
        @test v <= ss.vhi + 1e-6 || b == first(ss.steps)
        @test _sw_mismatch(ps) < 1e-8
        @test _sw_ybus_consistent(ps)
        @test ps.network.ybus == GradPower.create_ybus_complex(ps)
    end

    @testset "under-voltage removes reactor then inserts capacitor" begin
        ps = _sw_system(["5,1,0,1,1.10,1.06,0,100.0,'',-30.0, 1, -30.0, 3, 20.0"])
        ss = ps.switched_shunts[1]
        @test ss.steps ≈ [-0.3, 0.0, 0.2, 0.4, 0.6]
        GradPower.runpf!(ps; switch_shunts=true)
        b = _sw_b(ps)
        @test b > -0.3
        @test b in ss.steps
        @test _sw_vm(ps, 5) >= ss.vlo - 1e-6 || b == last(ss.steps)
        @test _sw_mismatch(ps) < 1e-8
        @test _sw_ybus_consistent(ps)
        # re-running starts from the new state and does not move further
        b1 = b
        GradPower.runpf!(ps; switch_shunts=true)
        @test _sw_b(ps) == b1
    end

    @testset "end of ladder stops" begin
        ps = _sw_system(["5,1,0,1,1.30,1.25,0,100.0,'',0.0, 2, 10.0"])
        GradPower.runpf!(ps; switch_shunts=true)
        @test _sw_b(ps) == 0.2
        @test _sw_vm(ps, 5) < 1.25
        @test _sw_mismatch(ps) < 1e-8
    end

    @testset "remote regulation" begin
        rec(swrem) = ["5,1,0,1,1.05,1.02,$swrem,100.0,'',100.0, 4, 25.0"]
        ps = _sw_system(rec(9))
        ref = _sw_system(rec(0))
        GradPower.runpf!(ps; switch_shunts=true)
        GradPower.runpf!(ref; switch_shunts=true)
        @test ps.switched_shunts[1].reg_bus == ps.busmap[9]
        # bus 9 already sits inside its band, so the remote-regulating shunt stays put
        @test _sw_b(ps) == 1.0
        @test _sw_b(ref) < 1.0
        @test _sw_mismatch(ps) < 1e-8
        @test _sw_ybus_consistent(ps)
        # a remote band that is violated moves the shunt on the remote voltage
        far = _sw_system(["5,1,0,1,1.00,0.98,9,100.0,'',100.0, 4, 25.0"])
        GradPower.runpf!(far; switch_shunts=true)
        @test _sw_b(far) < 1.0
        @test _sw_vm(far, 9) <= 1.0 + 1e-6 || _sw_b(far) == 0.0
        @test _sw_mismatch(far) < 1e-8
    end

    @testset "anti-hunting lock" begin
        # 300 Mvar in: V5 = 1.36 (high); out: V5 = 0.9956 (low)
        ps = _sw_system(["5,1,0,1,1.20,1.00,0,100.0,'',300.0, 1, 300.0"])
        GradPower.runpf!(ps; switch_shunts=true)
        @test _sw_b(ps) == 0.0
        @test _sw_vm(ps, 5) < ps.switched_shunts[1].vlo
        @test _sw_mismatch(ps) < 1e-8
        @test _sw_ybus_consistent(ps)
        # the lock holds within a call: no warning about the iteration cap
        ps = _sw_system(["5,1,0,1,1.20,1.00,0,100.0,'',300.0, 1, 300.0"])
        @test_logs GradPower.runpf!(ps; switch_shunts=true, max_shunt_outer=3)
        @test _sw_b(ps) == 0.0
    end

    @testset "non-convergent re-solve reverts" begin
        ps = _sw_system(["5,1,0,1,1.10,1.02,0,100.0,'',0.0, 1, 100000.0"])
        @test_logs (:warn, r"no power-flow solution") match_mode=:any GradPower.runpf!(ps; switch_shunts=true)
        @test _sw_b(ps) == 0.0
        @test _sw_mismatch(ps) < 1e-8
        @test _sw_ybus_consistent(ps)
        @test ps.network.ybus == GradPower.create_ybus_complex(ps)
    end

    @testset "dynamics use the switched values" begin
        ps = _sw_system(["5,1,0,1,1.00,0.97,0,100.0,'',100.0, 4, 25.0"]; dyr="ieee9bus.dyr")
        GradPower.runpf!(ps; switch_shunts=true)
        @test _sw_b(ps) < 1.0
        for d in ps.dynamic.devices
            d.dtype isa GradPower.ZIPLoad && (d.dtype.α = 0.5)
        end
        dp = GradPower.DynamicProblem(ps)
        GradPower.initialize_dynamics!(dp, ps)
        f = zeros(length(dp.zvec))
        GradPower._rhs_fun_batched!(f, dp.zvec, dp.uvec, dp.pvec, ps.dynamic,
                                    ps.network.ybus_real, ps.dynamic.layout)
        @test maximum(abs, f) < 1e-8
    end
end
