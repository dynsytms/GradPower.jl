# KernelAbstractions batched dense LU (src/gpu/batched_lu.jl) against LAPACK.
# Runs on the KernelAbstractions CPU backend, and on every functional GPU
# backend whose package (CUDA, oneAPI) the caller has already loaded. The
# kernels are called directly (`_batched_lu_*_ka!`); the last test set checks
# the hook the integrators use, which a GPU extension may route to a vendor
# library.

using LinearAlgebra

function _batched_lu_backends()
    backends = Any[GradPower.KernelAbstractions.CPU()]
    if isdefined(Main, :CUDA) && Main.CUDA.functional()
        push!(backends, Main.CUDA.CUDABackend())
    end
    if isdefined(Main, :oneAPI) && Main.oneAPI.functional()
        push!(backends, Main.oneAPI.oneAPIBackend())
    end
    return backends
end

# Factor and solve on `backend`; returns host copies (factors, pivots, info, solution).
function _batched_lu_run(backend, A::Array{Float64,3}, B::Array{Float64,3};
                         factor! = GradPower._batched_lu_factor_ka!,
                         solve! = GradPower._batched_lu_solve_ka!)
    w, _, batch = size(A)
    A_d = GradPower._to_device(backend, A)
    B_d = GradPower._to_device(backend, B)
    ipiv = GradPower._dzeros(backend, Int32, w, batch)
    info = GradPower._dzeros(backend, Int32, batch)
    factor!(backend, A_d, ipiv, info, w)
    solve!(backend, A_d, B_d, ipiv, w)
    return Array(A_d), Array(ipiv), Array(info), Array(B_d)
end

# Well-conditioned blocks whose rows are rotated by `shift`, so that the
# factorization has to exchange rows when `shift != 0`.
function _batched_lu_blocks(w::Int, batch::Int; shift::Int = 0)
    A = zeros(w, w, batch)
    for b in 1:batch
        D = randn(w, w) + 4.0 * w * I
        A[:, :, b] .= circshift(D, (shift, 0))
    end
    return A
end

@testset "batched_lu_ka ($(nameof(typeof(backend))))" for backend in _batched_lu_backends()

@testset "matches LAPACK: w=$w batch=$batch nrhs=$nrhs" for w in (1, 2, 6, 12, 20),
                                                         batch in (1, 16, 256), nrhs in (1, 2)
    for shift in (0, 1)
        A = _batched_lu_blocks(w, batch; shift)
        B = randn(w, nrhs, batch)
        F, ipiv, info, X = _batched_lu_run(backend, A, B)
        @test all(iszero, info)
        err_f = 0.0; err_x = 0.0; piv_ok = true; swapped = false
        for b in 1:batch
            ref = lu(A[:, :, b])
            piv_ok &= ipiv[:, b] == ref.ipiv
            swapped |= ref.ipiv != 1:w
            err_f = max(err_f, maximum(abs, F[:, :, b] - ref.factors))
            err_x = max(err_x, maximum(abs, X[:, :, b] - ref \ B[:, :, b]))
        end
        @test piv_ok
        @test err_f < 1e-13 * 4.0 * w
        @test err_x < 1e-13
        (shift != 0 && w > 1) && @test swapped
    end
end

@testset "random unsymmetric blocks: backward error" begin
    for w in (2, 6, 12, 20)
        batch = 64
        A = randn(w, w, batch)
        B = randn(w, 2, batch)
        _, _, info, X = _batched_lu_run(backend, A, B)
        @test all(iszero, info)
        worst = 0.0
        for b in 1:batch, j in 1:2
            r = A[:, :, b] * X[:, j, b] - B[:, j, b]
            worst = max(worst, norm(r) / (opnorm(A[:, :, b], 1) * norm(X[:, j, b]) + norm(B[:, j, b])))
        end
        @test worst < 1e-13
    end
end

# Condition number 1e11: the entries of the factors and of the solution are
# not determined to 1e-13 (two correct LU codes differ by ~1e-11 here), so the
# checks are the pivot sequence, the factorization residual and the backward
# error of the solve.
@testset "near-singular blocks" begin
    w = 6; batch = 32
    A = zeros(w, w, batch)
    for b in 1:batch
        Q1 = Matrix(qr(randn(w, w)).Q); Q2 = Matrix(qr(randn(w, w)).Q)
        A[:, :, b] .= Q1 * Diagonal([1.0, 0.5, 0.25, 0.1, 1e-4, 1e-11]) * Q2
    end
    B = randn(w, 2, batch)
    F, ipiv, info, X = _batched_lu_run(backend, A, B)
    @test all(iszero, info)
    piv_ok = true; res_f = 0.0; res_x = 0.0
    for b in 1:batch
        Ab = A[:, :, b]
        ref = lu(Ab)
        piv_ok &= ipiv[:, b] == ref.ipiv
        L = UnitLowerTriangular(F[:, :, b]); U = UpperTriangular(F[:, :, b])
        res_f = max(res_f, norm(L * U - Ab[ref.p, :]) / norm(Ab))
        for j in 1:2
            r = Ab * X[:, j, b] - B[:, j, b]
            res_x = max(res_x, norm(r) / (opnorm(Ab, 1) * norm(X[:, j, b]) + norm(B[:, j, b])))
        end
    end
    @test piv_ok
    @test res_f < 1e-14
    @test res_x < 1e-13
end

@testset "singular blocks set info" begin
    w = 5; batch = 8
    A = _batched_lu_blocks(w, batch)
    A[:, 3, 2] .= 0.0                  # zero column: pivot 3 is exactly zero
    A[:, :, 5] .= 0.0                  # zero block: fails at the first column
    A[2, :, 7] .= A[1, :, 7]           # duplicated row: fails at the last pivot or rounds off
    _, _, info, _ = _batched_lu_run(backend, copy(A), zeros(w, 1, batch))
    for b in 1:batch
        ref = lu(A[:, :, b]; check = false)
        b == 7 || @test info[b] == ref.info
    end
    @test info[2] == 3
    @test info[5] == 1
    @test all(iszero, info[[1, 3, 4, 6, 8]])
end

@testset "empty batch" begin
    A = GradPower._dzeros(backend, Float64, 3, 3, 0)
    B = GradPower._dzeros(backend, Float64, 3, 2, 0)
    ipiv = GradPower._dzeros(backend, Int32, 3, 0)
    info = GradPower._dzeros(backend, Int32, 0)
    @test GradPower._batched_lu_factor_ka!(backend, A, ipiv, info, 3) === nothing
    @test GradPower._batched_lu_solve_ka!(backend, A, B, ipiv, 3) === nothing
end

@testset "integrator hook agrees with the kernels" begin
    for (w, batch) in ((5, 12), (12, 256))
        A = _batched_lu_blocks(w, batch; shift = 1)
        B = randn(w, 2, batch)
        F, ipiv, info, X = _batched_lu_run(backend, A, B)
        Fh, ipivh, infoh, Xh = _batched_lu_run(backend, A, B; factor! = GradPower._batched_lu_factor!,
                                               solve! = GradPower._batched_lu_solve!)
        @test all(iszero, infoh)
        @test ipivh == ipiv
        @test maximum(abs, Fh .- F) < 1e-13 * 4.0 * w
        @test maximum(abs, Xh .- X) < 1e-13
    end
end

end
