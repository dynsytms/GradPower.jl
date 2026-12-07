using Test
using GradPower
using SparseArrays

@testset "PSS/E impedance correction tables" begin
    src_lines = readlines(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw"))
    tdir = mktempdir()

    impcorr_section = [
        " 1, -40.00,1.48000, -30.00,1.27000,   0.00,1.00000,  30.00,1.27000,  40.00,1.48000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 / padded table",
        " 2, 0.90,1.10000, 0.95,1.04000, 1.00,",
        "    1.00000, 1.05,1.03000, 1.10,1.12000",
        " 3, -10.00,1.20000, 10.00,1.20000",
        " 4, 0.00,1.00000,",
        "    10.00,1.10000",
    ]

    # Winding record: WINDV, NOMV, ANG, ratings, COD, CONT, RMA..VMI, NTP, TAB, CR, CX, CNXA
    wdg(windv, ang, cod, tab) =
        "$windv,   0.000,   $ang,     0.00,     0.00,     0.00, $cod,      0, 1.10000, 0.90000, 1.10000, 0.90000,  33, $tab, 0.00000, 0.00000,  0.000"

    function two_winding(fbus, tbus, ckt, x, windv1, ang1, cod1, tab1)
        return [
            "     $fbus,     $tbus,     0,'$ckt',1,1,1, 0.00000E+0, 0.00000E+0,2,'            ',1,   1,1.0000",
            " 1.00000E-3, $x,   100.00",
            wdg(windv1, ang1, cod1, tab1),
            "1.00000,   0.000",
        ]
    end

    function three_winding(tab1, tab2, tab3)
        return [
            "     4,     5,     6,'3W',1,1,1, 0.00000E+0, 0.00000E+0,2,'            ',1,   1,1.0000",
            " 1.00000E-3, 6.00000E-2,   100.00, 2.00000E-3, 8.00000E-2,   100.00, 1.50000E-3, 7.00000E-2,   100.00, 1.00000, 0.0000",
            wdg("1.00000", "0.000", 0, tab1),
            wdg("1.00000", "10.000", 3, tab2),
            wdg("1.05000", "0.000", 1, tab3),
        ]
    end

    function write_case(file, tran_lines, imp_lines)
        out = String[]
        mode = :copy
        for line in src_lines
            if mode == :copy
                push!(out, line)
                if occursin("BEGIN TRANSFORMER DATA", line)
                    append!(out, tran_lines)
                    mode = :skip_tran
                elseif occursin("BEGIN IMPEDANCE CORRECTION DATA", line)
                    append!(out, imp_lines)
                    mode = :skip_imp
                end
            elseif mode == :skip_tran && occursin("END OF TRANSFORMER DATA", line)
                push!(out, line)
                mode = :copy
            elseif mode == :skip_imp && occursin("END OF IMPEDANCE CORRECTION DATA", line)
                push!(out, line)
                mode = :copy
            end
        end
        write(file, join(out, "\n") * "\n")
        return file
    end

    # T1 (angle lookup, COD1 = 3), T2 (ratio lookup, COD1 = 1), T3 (no table), and a
    # three-winding transformer with tables on windings 2 (angle) and 3 (ratio)
    function trans_lines(tab1, tab2, tab3w2, tab3w3)
        return vcat(
            two_winding(1, 4, "T1", "5.76000E-2", "1.00000", "-15.000", 3, tab1),
            two_winding(2, 7, "T2", "6.25000E-2", "1.07500", "0.000", 1, tab2),
            two_winding(9, 3, "T3", "5.86000E-2", "1.00000", "0.000", 0, 0),
            three_winding(0, tab3w2, tab3w3),
        )
    end

    function build(name, tran_lines)
        raw_file = write_case(joinpath(tdir, name), tran_lines, impcorr_section)
        raw = GradPower.read_psse_raw(raw_file)
        sys = GradPower.raw_to_grad(raw)
        GradPower.build_network!(sys)
        return raw, sys
    end

    base_raw, base = build("base.raw", trans_lines(0, 0, 0, 0))
    corr_raw, corr = build("corr.raw", trans_lines(1, 2, 1, 2))

    @testset "parsing" begin
        tables = corr_raw.impedance_corrections
        @test sort(collect(keys(tables))) == [1, 2, 3, 4]
        @test tables[1] == [(-40.0, 1.48), (-30.0, 1.27), (0.0, 1.0), (30.0, 1.27), (40.0, 1.48)]
        @test tables[2] == [(0.9, 1.1), (0.95, 1.04), (1.0, 1.0), (1.05, 1.03), (1.1, 1.12)]
        @test tables[3] == [(-10.0, 1.2), (10.0, 1.2)]
        @test tables[4] == [(0.0, 1.0), (10.0, 1.1)]
        @test isempty(GradPower.read_psse_raw(joinpath(@__DIR__, "..", "examples", "ieee9_v33.raw")).impedance_corrections)
        @test length(corr_raw.switched_shunts) == length(base_raw.switched_shunts)
        @test length(corr_raw.transformers) == 3
        @test length(corr_raw.transthree) == 1
    end

    @testset "invalid tables" begin
        bad = write_case(joinpath(tdir, "bad_order.raw"), trans_lines(0, 0, 0, 0),
                         [" 1, 0.0,1.0, 10.0,1.1, 5.0,1.05"])
        @test_throws ErrorException GradPower.read_psse_raw(bad)
        trunc = write_case(joinpath(tdir, "bad_trunc.raw"), trans_lines(0, 0, 0, 0),
                           [" 1, 0.0,1.0, 10.0"])
        @test_throws ErrorException GradPower.read_psse_raw(trunc)
    end

    @testset "_impcorr_factor" begin
        tables = Dict(1 => [(-40.0, 1.48), (-30.0, 1.27), (0.0, 1.0), (30.0, 1.27), (40.0, 1.48)])
        f = GradPower._impcorr_factor
        @test f(tables, 1, -30.0) == 1.27
        @test f(tables, 1, 0.0) == 1.0
        @test f(tables, 1, 40.0) == 1.48
        @test f(tables, 1, -15.0) ≈ 1.135
        @test f(tables, 1, 35.0) ≈ 1.375
        @test f(tables, 1, -90.0) == 1.48
        @test f(tables, 1, 90.0) == 1.48
        @test f(tables, 0, 10.0) == 1.0
        @test f(tables, -1, 10.0) == 1.0
        @test_logs (:warn,) @test f(tables, 7, 10.0) == 1.0
    end

    # Branch order is identical in both systems: lines, then T1, T2, T3, then the
    # three-winding legs (winding 1, 2, 3).
    nbr = length(base.branches)
    @test length(corr.branches) == nbr
    t1, t2, t3, w1, w2, w3 = nbr - 5, nbr - 4, nbr - 3, nbr - 2, nbr - 1, nbr

    @testset "two-winding" begin
        # T1: COD1 = 3, angle lookup at -15 deg between (-30, 1.27) and (0, 1.0)
        f1 = 1.135
        @test corr.branches[t1].r ≈ f1 * base.branches[t1].r
        @test corr.branches[t1].x ≈ f1 * base.branches[t1].x
        @test corr.branches[t1].shift == -15.0
        # T2: COD1 = 1, ratio lookup at 1.075 between (1.05, 1.03) and (1.10, 1.12)
        f2 = 1.075
        @test corr.branches[t2].r ≈ f2 * base.branches[t2].r
        @test corr.branches[t2].x ≈ f2 * base.branches[t2].x
        @test corr.branches[t2].tap == base.branches[t2].tap
        # T3: TAB1 = 0 unchanged
        @test corr.branches[t3].r == base.branches[t3].r
        @test corr.branches[t3].x == base.branches[t3].x
        for k in 1:t1-1
            @test corr.branches[k].r == base.branches[k].r
            @test corr.branches[k].x == base.branches[k].x
        end
    end

    @testset "three-winding" begin
        # winding 1: TAB = 0 -> unchanged
        @test corr.branches[w1].r == base.branches[w1].r
        @test corr.branches[w1].x == base.branches[w1].x
        # winding 2: COD = 3, angle 10 deg -> 1.0 + 0.27 * 10/30
        fw2 = 1.0 + 0.27 * 10 / 30
        @test corr.branches[w2].r ≈ fw2 * base.branches[w2].r
        @test corr.branches[w2].x ≈ fw2 * base.branches[w2].x
        # winding 3: COD = 1, ratio 1.05 -> table node 1.03
        @test corr.branches[w3].r ≈ 1.03 * base.branches[w3].r
        @test corr.branches[w3].x ≈ 1.03 * base.branches[w3].x
        # star legs are r1 = (z12 + z13 - z23)/2 etc.; check winding 1 against the pair impedances
        raw = base_raw.transthree[1]
        @test base.branches[w1].x ≈ 0.5 * (raw.x12 + raw.x13 - raw.x23)
        @test base.branches[w2].x ≈ 0.5 * (raw.x12 - raw.x13 + raw.x23)
        @test base.branches[w3].x ≈ 0.5 * (raw.x13 + raw.x23 - raw.x12)
    end

    @testset "all TAB = 0 matches uncorrected case" begin
        _, none = build("none.raw", trans_lines(0, 0, 0, 0))
        for (a, b) in zip(none.branches, base.branches)
            @test a.r == b.r && a.x == b.x
        end
    end

    @testset "Ybus" begin
        Yb = base.network.ybus
        Yc = corr.network.ybus
        br = corr.branches[t1]
        tpsh = br.tap * exp(im * π / 180 * br.shift)
        y_expected = -1 / (1.135 * (base.branches[t1].r + im * base.branches[t1].x)) / conj(tpsh)
        @test Yc[br.fr, br.to] ≈ y_expected
        @test Yc[br.fr, br.to] ≈ Yb[br.fr, br.to] / 1.135
        br2 = corr.branches[t2]
        @test Yc[br2.fr, br2.to] ≈ Yb[br2.fr, br2.to] / 1.075
        br3 = corr.branches[t3]
        @test Yc[br3.fr, br3.to] ≈ Yb[br3.fr, br3.to]
    end
end
