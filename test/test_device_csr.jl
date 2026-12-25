# DeviceCSR, the KernelAbstractions CSR product and the raw-CSR solver update
# used by the GPU integrators, checked on the KernelAbstractions CPU backend.

using LinearAlgebra, SparseArrays

@testset "device_csr" begin

backend = GradPower.KernelAbstractions.CPU()

@testset "CSR copy keeps the pattern of the CSC matrix" begin
    A = sprandn(40, 40, 0.15) + 10I
    A[3, 7] = 0.0
    nonzeros(A)[findfirst(==(3), rowvals(A))] = 0.0   # a stored zero
    csr = GradPower._csc_to_device_csr(backend, A)
    @test size(csr) == (40, 40)
    @test size(csr, 1) == 40 && size(csr, 2) == 40
    @test nnz(csr) == nnz(A)
    @test eltype(csr.rowPtr) == Int32 && eltype(csr.colVal) == Int32
    # row-major entries reproduce A
    B = zeros(40, 40)
    for i in 1:40, k in csr.rowPtr[i]:(csr.rowPtr[i + 1] - 1)
        B[i, csr.colVal[k]] = csr.nzVal[k]
    end
    @test B == Matrix(A)
end

@testset "csr_mv! matches the CSC product" begin
    for (m, n) in ((40, 40), (7, 12), (12, 7), (1, 1))
        A = sprandn(m, n, 0.4)
        csr = GradPower._csc_to_device_csr(backend, A)
        x = randn(n)
        y = fill(NaN, m)
        @test GradPower.csr_mv!(y, csr, x) === y
        @test y ≈ A * x atol = 1e-13
    end
    empty_csr = GradPower._csc_to_device_csr(backend, spzeros(0, 0))
    @test GradPower.csr_mv!(Float64[], empty_csr, Float64[]) == Float64[]
end

@testset "raw CSR ds_update! refactorizes with new values" begin
    Base.get_extension(GradPower, :GradPowerSparseDirectSolverExt) === nothing && return
    n = 40
    A = sprandn(n, n, 0.15) + 10I
    csr = GradPower._csc_to_device_csr(backend, A)
    ds = SparseDirectSolverBackend()
    solver = GradPower.ds_solver(ds, csr.rowPtr, csr.colVal, csr.nzVal, "G", 'F')
    b = randn(n)
    x = zeros(n)
    GradPower.ds_execute!("analysis", solver, x, b)
    GradPower.ds_execute!("factorization", solver, x, b)
    GradPower.ds_execute!("solve", solver, x, b)
    @test x ≈ A \ b rtol = 1e-10

    A2 = copy(A)
    nonzeros(A2) .*= 1.0 .+ 0.5 .* rand(nnz(A2))
    _, _, nzval = GradPower._csr_host_arrays(A2)
    copyto!(csr.nzVal, nzval)
    GradPower.ds_update!(solver, csr.rowPtr, csr.colVal, csr.nzVal)
    GradPower.ds_execute!("factorization", solver, x, b)
    GradPower.ds_execute!("solve", solver, x, b)
    @test x ≈ A2 \ b rtol = 1e-10
end

end
