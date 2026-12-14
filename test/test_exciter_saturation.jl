using Test
using Logging
using GradPower

const _sat_coeffs = GradPower._esdc1a_sat_coefficients

_sat_value(a, b, x) = b * max(x - a, 0.0)^2

@testset "Exciter saturation coefficients" begin
    @testset "ascending points are reproduced" begin
        E1, SE1, E2, SE2 = 3.0, 0.1, 4.0, 0.5
        a, b = _sat_coeffs(E1, SE1, E2, SE2)
        @test a < E1
        @test _sat_value(a, b, E1) ≈ SE1 * E1 rtol=1e-12
        @test _sat_value(a, b, E2) ≈ SE2 * E2 rtol=1e-12
    end

    @testset "descending E with ascending SE is reordered" begin
        for (E1, SE1, E2, SE2) in ((4.7276, 0.0081, 3.5457, 0.0186),
                                   (4.4117, 0.9738, 3.3087, 1.0153),
                                   (6.0, 0.05, 4.5, 0.4))
            a, b = _sat_coeffs(E1, SE1, E2, SE2)
            @test (a, b) == _sat_coeffs(E2, SE1, E1, SE2)
            @test a < min(E1, E2)
            @test b > 0
            @test _sat_value(a, b, E2) ≈ SE1 * E2 rtol=1e-12
            @test _sat_value(a, b, E1) ≈ SE2 * E1 rtol=1e-12
        end
    end

    @testset "zero SE1 uses 0.001" begin
        a, b = _sat_coeffs(2.0, 0.0, 3.0, 0.4)
        @test (a, b) == _sat_coeffs(2.0, 0.001, 3.0, 0.4)
        @test a > 0
        @test _sat_value(a, b, 3.0) ≈ 0.4 * 3.0 rtol=1e-12
        @test (_sat_coeffs(3.0, 0.0, 2.0, 0.4)) == _sat_coeffs(2.0, 0.001, 3.0, 0.4)
    end

    @testset "degenerate and absent data" begin
        @test _sat_coeffs(1.76, 0.2038, 1.76, 2.3467) == (0.0, 0.0)
        @test _sat_coeffs(1.76, 0.0, 1.76, 2.3467) == (0.0, 0.0)
        @test _sat_coeffs(0.0, 0.1, 3.0, 0.4) == (0.0, 0.0)
        @test _sat_coeffs(2.0, 0.1, -3.0, 0.4) == (0.0, 0.0)
        @test _sat_coeffs(2.0, -0.1, 3.0, 0.4) == (0.0, 0.0)
        @test _sat_coeffs(2.0, 0.1, 3.0, 0.0) == (0.0, 0.0)
        @test _sat_coeffs(2.0, 0.0, 3.0, 0.0) == (0.0, 0.0)
        @test _sat_coeffs(0.0, 0.0, 0.0, 0.0) == (0.0, 0.0)
    end

    @testset "both E and SE descending is the reversed pair" begin
        a, b = _sat_coeffs(4.0, 0.5, 3.0, 0.1)
        ar, br = _sat_coeffs(3.0, 0.1, 4.0, 0.5)
        @test a ≈ ar rtol=1e-12
        @test b ≈ br rtol=1e-12
    end

    @testset "normalization is reported when parsing .dyr records" begin
        @test GradPower._sat_point_corrections(4.7276, 0.0081, 3.5457, 0.0186) == (true, false)
        @test GradPower._sat_point_corrections(2.0, 0.0, 3.0, 0.4) == (false, true)
        @test GradPower._sat_point_corrections(3.0, 0.0, 2.0, 0.4) == (true, true)
        @test GradPower._sat_point_corrections(2.846, 0.0811, 3.795, 0.3162) == (false, false)
        @test GradPower._sat_point_corrections(0.0, 0.0, 3.0, 0.4) == (false, false)

        genrou = "1,'GENROU',1,6.1,0.05,1.0,0.15,3.38,0.0,1.575,1.512,0.2910,0.39,0.1733,0.0787,0,0,/"
        esdc1a(sat) = "1,'ESDC1A',1,0.0,25.0,0.2,0.0,0.0,1.0,-1.0,-0.05,0.57,0.091,0.35,0.0,$sat,/"
        mktemp() do path, io
            write(io, genrou, "\n", esdc1a("4.7276,0.0081,3.5457,0.0186"), "\n")
            close(io)
            @test_logs (:warn, r"normalized in 1 \.dyr record.*ESDC1A bus 1 id 1"s) match_mode=:any GradPower.PowerSystemDynamics(path)
        end
        @test_logs min_level=Logging.Warn GradPower.PowerSystemDynamics(
            joinpath(@__DIR__, "..", "examples", "2bus_ESDC1A.dyr"))

        # Native exciters that store their raw points report through the device.
        exac2 = joinpath(@__DIR__, "..", "examples", "ieee9bus_EXAC2.dyr")
        @test_logs min_level=Logging.Warn GradPower.PowerSystemDynamics(exac2)
        mktemp() do path, io
            for line in eachline(exac2)
                # descending E with ascending SE in the bus-1 record
                write(io, replace(line, "3.6225 0.0004 4.83 0.0106" => "4.83 0.0004 3.6225 0.0106"), "\n")
            end
            close(io)
            @test_logs (:warn, r"normalized in 1 \.dyr record.*EXAC2 bus 1 id 1"s) match_mode=:any GradPower.PowerSystemDynamics(path)
            d = only(x.dtype for x in GradPower.PowerSystemDynamics(path).devices
                     if x.dtype isa GradPower.EXAC2 && x.dtype.bus == 1)
            @test (d.sat_a, d.sat_b) == _sat_coeffs(3.6225, 0.0004, 4.83, 0.0106)
        end
    end

    @testset "saturation is nonnegative and nondecreasing" begin
        for (E1, SE1, E2, SE2) in ((3.0, 0.1, 4.0, 0.5),
                                   (4.7276, 0.0081, 3.5457, 0.0186),
                                   (4.4117, 0.9738, 3.3087, 1.0153),
                                   (2.0, 0.0, 3.0, 0.4),
                                   (4.0, 0.5, 3.0, 0.1))
            a, b = _sat_coeffs(E1, SE1, E2, SE2)
            xs = range(0.0, 1.5 * max(E1, E2); length=501)
            se = [_sat_value(a, b, x) for x in xs]
            @test all(>=(0.0), se)
            @test issorted(se)
        end
    end
end
