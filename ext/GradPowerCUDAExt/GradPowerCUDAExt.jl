module GradPowerCUDAExt

using CUDA
using CUDA.CUBLAS
using CUDA.CUSPARSE
using LinearAlgebra
using SparseArrays
using KernelAbstractions
using Krylov

using GradPower
using KLU

# -----------------------------------------------------------------------
# CuDSSPreconditioner (D2)
# -----------------------------------------------------------------------

"""
    CuDSSPreconditioner(Y_csc; linear_solver = GradPower.default_gpu_backend())

GPU-resident sparse LU preconditioner. The factorization comes from the GPU
direct solver selected by `linear_solver` (`CUDSSBackend()` or
`SparseDirectSolverBackend()`); the name is kept for backward compatibility.
Satisfies `LinearAlgebra.ldiv!(y, P, x)` for Krylov.jl compatibility.
"""
struct CuDSSPreconditioner
    solver::Any
    Y_csr::CuSparseMatrixCSR{Float64, Int32}
end

function CuDSSPreconditioner(Y_csc::SparseMatrixCSC{Float64, Int};
                             linear_solver::GradPower.AbstractDirectSolverBackend =
                                 GradPower.default_gpu_backend())
    Y_csr = CuSparseMatrixCSR(Y_csc)
    solver = GradPower.ds_solver(linear_solver, Y_csr, "G", 'F')
    x_d = CUDA.zeros(Float64, size(Y_csc, 1))
    b_d = CUDA.zeros(Float64, size(Y_csc, 1))
    GradPower.ds_execute!("analysis", solver, x_d, b_d)
    GradPower.ds_execute!("factorization", solver, x_d, b_d)
    return CuDSSPreconditioner(solver, Y_csr)
end

function LinearAlgebra.ldiv!(y::CuVector{Float64}, P::CuDSSPreconditioner, x::CuVector{Float64})
    copyto!(y, x)
    GradPower.ds_execute!("solve", P.solver, y, x)
    return y
end

"""
    refresh_cudss_preconditioner!(P::CuDSSPreconditioner, Y_csc::SparseMatrixCSC)

Re-do numeric factorization after topology change (ybus_real modified).
Symbolic factorization survives because TripLineEvent only modifies
existing nonzero entries.
"""
function refresh_cudss_preconditioner!(P::CuDSSPreconditioner, Y_csc::SparseMatrixCSC{Float64, Int})
    Y_csr_new = CuSparseMatrixCSR(Y_csc)
    GradPower.ds_update!(P.solver, Y_csr_new)
    x_d = CUDA.zeros(Float64, size(Y_csc, 1))
    b_d = CUDA.zeros(Float64, size(Y_csc, 1))
    GradPower.ds_execute!("factorization", P.solver, x_d, b_d)
    return nothing
end

# -----------------------------------------------------------------------
# GPU copies of SoA table arrays needed for KA kernel dispatch
# -----------------------------------------------------------------------

struct GpuGenrouArrays
    n::Int
    diff_ptr::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    ctrl_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    bus::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
    has_gov::CuVector{Bool}
    has_exc::CuVector{Bool}
    pm_idx::CuVector{Int32}
end

struct GpuZIPLoadArrays
    n::Int
    bus::CuVector{Int32}
    par_ptr::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
    jac_layers::Vector{CuVector{Int32}}  # see `_bus_layers`
end

struct GpuStaticGenArrays
    n::Int
    vr_idx::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    bus_type::CuVector{Int8}
    regulating::CuVector{Bool}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
    jac_layers::Vector{CuVector{Int32}}  # see `_bus_layers`
end

# Devices on the same bus add into the same Jacobian entries (the bus's
# 2x2 network diagonal block). A GPU kernel with one thread per device would
# race on those `+=`, so the Jacobian kernels run once per layer: layer r holds
# the r-th device of every bus (in table order), hence distinct buses within
# a launch, and each bus's entries accumulate in table order as on the CPU.
function _bus_layers(bus::AbstractVector)
    layers = Vector{Vector{Int32}}()
    seen = Dict{Int,Int}()
    for k in eachindex(bus)
        r = seen[Int(bus[k])] = get(seen, Int(bus[k]), 0) + 1
        r > length(layers) && push!(layers, Int32[])
        push!(layers[r], Int32(k))
    end
    return [CuVector(l) for l in layers]
end

function GpuGenrouArrays(gt::GradPower.GenrouTable)
    gt.n == 0 && return GpuGenrouArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Bool}(undef,0), CuMatrix{Int32}(undef,0,0),
        CuVector{Bool}(undef,0), CuVector{Bool}(undef,0), CuVector{Int32}(undef,0))
    GpuGenrouArrays(gt.n, CuVector(gt.diff_ptr), CuVector(gt.alg_ptr),
                     CuVector(gt.ctrl_ptr), CuVector(gt.par_ptr),
                     CuVector(gt.bus), CuVector(gt.online),
                     CuMatrix(gt.jac_pos), CuVector(gt.has_gov),
                     CuVector(gt.has_exc), CuVector(gt.pm_idx))
end

function GpuZIPLoadArrays(zt::GradPower.ZIPLoadTable)
    zt.n == 0 && return GpuZIPLoadArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0), CuVector{Int32}[])
    GpuZIPLoadArrays(zt.n, CuVector(zt.bus), CuVector(zt.par_ptr),
                      CuVector(zt.online), CuMatrix(zt.jac_pos), _bus_layers(zt.bus))
end

function GpuStaticGenArrays(st::GradPower.StaticGenTable)
    st.n == 0 && return GpuStaticGenArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int8}(undef,0), CuVector{Bool}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0), CuVector{Int32}[])
    GpuStaticGenArrays(st.n, CuVector(st.vr_idx), CuVector(st.alg_ptr),
                        CuVector(st.par_ptr), CuVector(st.bus_type),
                        CuVector(st.regulating), CuVector(st.online), CuMatrix(st.jac_pos),
                        _bus_layers(st.vr_idx))
end

# -----------------------------------------------------------------------
# GPU copies of SoA controller table arrays (phase 14c D1)
# -----------------------------------------------------------------------

struct GpuIEESGOArrays
    n::Int
    diff_ptr::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    w_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuIEESGOArrays(t::GradPower.IEESGOTable)
    t.n == 0 && return GpuIEESGOArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuIEESGOArrays(t.n, CuVector(t.diff_ptr), CuVector(t.alg_ptr),
                     CuVector(t.par_ptr), CuVector(t.w_idx), CuVector(t.online),
                     CuMatrix(t.jac_pos))
end

struct GpuTGOV1Arrays
    n::Int
    diff_ptr::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    w_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuTGOV1Arrays(t::GradPower.TGOV1Table)
    t.n == 0 && return GpuTGOV1Arrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuTGOV1Arrays(t.n, CuVector(t.diff_ptr), CuVector(t.alg_ptr),
                    CuVector(t.par_ptr), CuVector(t.w_idx), CuVector(t.online),
                    CuMatrix(t.jac_pos))
end

# GGOV1 — governor (PID) path only (load/accel limiters and the
# low-value select are not modelled; see src/governors.jl). Same SoA
# shape as TGOV1: the residual needs diff/alg/par pointers plus w_idx,
# the Jacobian is state-independent and needs only par_ptr + jac_pos.
struct GpuGGOV1Arrays
    n::Int
    diff_ptr::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    w_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuGGOV1Arrays(t::GradPower.GGOV1Table)
    t.n == 0 && return GpuGGOV1Arrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuGGOV1Arrays(t.n, CuVector(t.diff_ptr), CuVector(t.alg_ptr),
                    CuVector(t.par_ptr), CuVector(t.w_idx), CuVector(t.online),
                    CuMatrix(t.jac_pos))
end

# IEEEG1 — same SoA shape as TGOV1/GGOV1 (linear model: the Jacobian is
# state-independent and needs only par_ptr + jac_pos). UNTESTED on a GPU.
struct GpuIEEEG1Arrays
    n::Int
    diff_ptr::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    w_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuIEEEG1Arrays(t::GradPower.IEEEG1Table)
    t.n == 0 && return GpuIEEEG1Arrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuIEEEG1Arrays(t.n, CuVector(t.diff_ptr), CuVector(t.alg_ptr),
                     CuVector(t.par_ptr), CuVector(t.w_idx), CuVector(t.online),
                     CuMatrix(t.jac_pos))
end

# HYGOV — hydro governor. Same arrays as GGOV1, but the model is
# NONLINEAR (head/flow), so its Jacobian kernel also reads z and needs
# diff/alg pointers and w_idx. UNTESTED on a GPU.
struct GpuHYGOVArrays
    n::Int
    diff_ptr::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    w_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuHYGOVArrays(t::GradPower.HYGOVTable)
    t.n == 0 && return GpuHYGOVArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuHYGOVArrays(t.n, CuVector(t.diff_ptr), CuVector(t.alg_ptr),
                    CuVector(t.par_ptr), CuVector(t.w_idx), CuVector(t.online),
                    CuMatrix(t.jac_pos))
end

struct GpuSEXSArrays
    n::Int
    diff_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    vr_idx::CuVector{Int32}
    vs_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuSEXSArrays(t::GradPower.SEXSTable)
    t.n == 0 && return GpuSEXSArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuSEXSArrays(t.n, CuVector(t.diff_ptr), CuVector(t.par_ptr),
                   CuVector(t.vr_idx), CuVector(t.vs_idx), CuVector(t.online),
                   CuMatrix(t.jac_pos))
end

struct GpuESDC1AArrays
    n::Int
    diff_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    vr_idx::CuVector{Int32}
    vs_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuESDC1AArrays(t::GradPower.ESDC1ATable)
    t.n == 0 && return GpuESDC1AArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuESDC1AArrays(t.n, CuVector(t.diff_ptr), CuVector(t.par_ptr),
                     CuVector(t.vr_idx), CuVector(t.vs_idx), CuVector(t.online),
                     CuMatrix(t.jac_pos))
end

struct GpuESST4BArrays
    n::Int
    diff_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    vr_idx::CuVector{Int32}
    vs_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuESST4BArrays(t::GradPower.ESST4BTable)
    t.n == 0 && return GpuESST4BArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuESST4BArrays(t.n, CuVector(t.diff_ptr), CuVector(t.par_ptr),
                     CuVector(t.vr_idx), CuVector(t.vs_idx), CuVector(t.online),
                     CuMatrix(t.jac_pos))
end

# One GPU array bundle type for every AbstractStdExciter model (IEEET1, ...):
# their tables (GradPower.StdExcTable{M}) share one shape, same as ESST4B's.
# UNTESTED on hardware (written by mirroring GpuESST4BArrays).
struct GpuStdExcArrays
    n::Int
    diff_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    vr_idx::CuVector{Int32}
    vs_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuStdExcArrays(t::GradPower.StdExcTable)
    t.n == 0 && return GpuStdExcArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuStdExcArrays(t.n, CuVector(t.diff_ptr), CuVector(t.par_ptr),
                    CuVector(t.vr_idx), CuVector(t.vs_idx), CuVector(t.online),
                    CuMatrix(t.jac_pos))
end

struct GpuIEEESTArrays
    n::Int
    diff_ptr::CuVector{Int32}
    alg_ptr::CuVector{Int32}
    par_ptr::CuVector{Int32}
    w_idx::CuVector{Int32}
    online::CuVector{Bool}
    jac_pos::CuMatrix{Int32}
end

function GpuIEEESTArrays(t::GradPower.IEEESTTable)
    t.n == 0 && return GpuIEEESTArrays(0, CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Int32}(undef,0),
        CuVector{Int32}(undef,0), CuVector{Bool}(undef,0),
        CuMatrix{Int32}(undef,0,0))
    GpuIEEESTArrays(t.n, CuVector(t.diff_ptr), CuVector(t.alg_ptr),
                     CuVector(t.par_ptr), CuVector(t.w_idx), CuVector(t.online),
                     CuMatrix(t.jac_pos))
end

# -----------------------------------------------------------------------
# Batched dense LU — cuBLAS getrf_strided_batched! / getrs_strided_batched!
# (moved before GpuBatchedLayout so the type is available for fields)
# -----------------------------------------------------------------------

"""
    GpuBatchedLU

Holds packed dense A_k blocks for one w_k-group across all clusters
and scenarios, plus pivot storage. Uses cuBLAS strided batched LU.

Layout: A_packed[w_k, w_k, n_clusters_in_group * M]
        B_packed[w_k, 2, n_clusters_in_group * M]
        ipiv[w_k, n_clusters_in_group * M]
"""
# cuDSS 0.8 uniform batches have a performance cliff: on the ACTIVSg2000 J
# pattern a batch of 15 refactors in 4.9 ms and solves in 0.6 ms, a batch of
# 16 takes 44 ms and 23 ms (ACTIVSg70k: 83 -> 1249 ms). With CUDSSBackend a
# batch of M systems is therefore split into consecutive chunks of at most
# `MAX_UBATCH` systems, each with its own solver on contiguous column views of
# the shared buffers. SparseDirectSolver.jl has no such cliff and is faster as
# one batch (ACTIVSg2000, M = 64: 28 ms one batch vs 55 ms chunked).
const MAX_UBATCH = 15
_ubatch_chunk(::GradPower.CUDSSBackend, M::Int) = MAX_UBATCH
_ubatch_chunk(::GradPower.AbstractDirectSolverBackend, M::Int) = max(M, 1)

struct ChunkedBatchSolver
    solvers::Vector{Any}
    sol::Vector{Any}    # per-chunk solution wrappers (ds_matrix)
    rhs::Vector{Any}    # per-chunk right-hand-side wrappers
    factored::Base.RefValue{Bool}   # numeric factorization done once (then refactorize)
end

"""
    _chunked_batch_solver(ds, rowptr, colval, nzval_b, sol_buf, rhs_buf; chunk)

Uniform-batch direct solver for the `size(nzval_b, 2)` systems with CSR
pattern `(rowptr, colval)` and values `nzval_b[:, m]`, solving into
`sol_buf[:, m]` from `rhs_buf[:, m]`. Runs the symbolic analysis. Use with
`ds_execute!(phase, solver)`; the buffers are referenced, not copied.
"""
function _chunked_batch_solver(ds, rowptr, colval, nzval_b::CuMatrix, sol_buf::CuMatrix,
                               rhs_buf::CuMatrix; chunk::Int = _ubatch_chunk(ds, size(nzval_b, 2)))
    n = size(sol_buf, 1); M = size(nzval_b, 2)
    cs = ChunkedBatchSolver(Any[], Any[], Any[], Ref(false))
    for r in (lo:min(lo + chunk - 1, M) for lo in 1:chunk:M)
        nb = length(r)
        solver = GradPower.ds_solver(ds, rowptr, colval, view(nzval_b, :, r), "G", 'F')
        nb > 1 && GradPower.ds_set!(solver, "ubatch_size", nb)
        sol = GradPower.ds_matrix(ds, Float64, n; nbatch = nb)
        GradPower.ds_update!(sol, view(sol_buf, :, r))
        rhs = GradPower.ds_matrix(ds, Float64, n; nbatch = nb)
        GradPower.ds_update!(rhs, view(rhs_buf, :, r))
        GradPower.ds_execute!("analysis", solver, sol, rhs)
        push!(cs.solvers, solver); push!(cs.sol, sol); push!(cs.rhs, rhs)
    end
    return cs
end

function _execute_chunks!(phase::String, cs::ChunkedBatchSolver)
    for (solver, sol, rhs) in zip(cs.solvers, cs.sol, cs.rhs)
        GradPower.ds_execute!(phase, solver, sol, rhs; asynchronous = false)
    end
    phase == "factorization" && (cs.factored[] = true)
    return nothing
end

# Numeric factorization of the current values: the full factorization the
# first time, refactorization (same pattern, analysis reused) afterwards.
_factor_chunks!(cs::ChunkedBatchSolver) =
    _execute_chunks!(cs.factored[] ? "refactorization" : "factorization", cs)

struct GpuBatchedLU
    w_k::Int
    n_clusters::Int
    M::Int
    A_packed::CuArray{Float64, 3}
    B_packed::CuArray{Float64, 3}    # w_k x 2 x (n_clusters * M)
    C_packed::CuArray{Float64, 3}    # 2 x w_k x (n_clusters * M)
    ipiv::CuMatrix{Int32}            # w_k x (n_clusters * M)
    info::CuVector{Int32}            # n_clusters * M
    # Clusters on the same bus subtract into the same S / reduced-RHS
    # entries; kernels that accumulate there run once per layer
    # (see `_bus_layers`). `bus` = network bus of each cluster in the group.
    layers::Vector{CuVector{Int32}}
end

function GpuBatchedLU(w_k::Int, n_clusters::Int, M::Int; bus = 1:n_clusters)
    batch = n_clusters * M
    A = CUDA.zeros(Float64, w_k, w_k, batch)
    B = CUDA.zeros(Float64, w_k, 2, batch)
    C = CUDA.zeros(Float64, 2, w_k, batch)
    ipiv = CUDA.zeros(Int32, w_k, batch)
    info = CUDA.zeros(Int32, batch)
    return GpuBatchedLU(w_k, n_clusters, M, A, B, C, ipiv, info, _bus_layers(bus))
end

"""
    gpu_batched_lu_factor!(glu::GpuBatchedLU)

Factor all A_k blocks using cuBLAS getrf_strided_batched!.
"""
function gpu_batched_lu_factor!(glu::GpuBatchedLU)
    CUDA.CUBLAS.getrf_strided_batched!(glu.A_packed, glu.ipiv, glu.info)
    return nothing
end

"""
    gpu_batched_lu_solve!(glu::GpuBatchedLU)

Solve A_k * x = B_packed using cuBLAS getrs_strided_batched!.
Solution overwrites B_packed.
"""
function gpu_batched_lu_solve!(glu::GpuBatchedLU)
    CUDA.CUBLAS.getrs_strided_batched!('N', glu.A_packed, glu.B_packed, glu.ipiv)
    return nothing
end

# -----------------------------------------------------------------------
# GPU BatchedLayout (D1)
# -----------------------------------------------------------------------

"""
    GpuScenarioFaults

One resistive bus fault per scenario of a `GpuBatchedLayout`, set by
[`set_scenario_faults!`](@ref). Device arrays (length M) feed the per-scenario
event kernels; host arrays hold the timing and the current status. A scenario
with `ton = Inf` has no fault (its device entries are placeholders, never
active).
"""
struct GpuScenarioFaults
    bus::CuVector{Int}            # internal fault bus per scenario
    rfault::CuVector{Float64}
    active::CuVector{Bool}        # current status (uploaded at event steps)
    jac_vr_pos::CuVector{Int32}   # J_nzval column of the (vr, vr) bus diagonal
    jac_vi_pos::CuVector{Int32}   # J_nzval column of the (vi, vi) bus diagonal
    bus_host::Vector{Int}
    rfault_host::Vector{Float64}
    ton::Vector{Float64}
    toff::Vector{Float64}
    active_host::Vector{Bool}
end

"""
    GpuBatchedLayout

GPU-resident version of BatchedLayout. All 2D arrays are CuMatrix,
sparsity pattern arrays are CuVector, SoA table pointers are CuVector.
"""
struct GpuBatchedLayout
    M::Int
    sys_dim::Int
    diff_dim::Int
    alg_dim::Int
    nbus::Int
    z::CuMatrix{Float64}
    p::CuMatrix{Float64}
    u::CuMatrix{Float64}
    f::CuMatrix{Float64}
    zold::CuMatrix{Float64}
    inj::CuMatrix{Float64}
    J_nzval::CuMatrix{Float64}
    # Shared sparsity (on GPU for kernel access)
    J_colptr::CuVector{Int}
    J_rowval::CuVector{Int}
    # Admittance matrix (sparse on GPU)
    ybus_csr::CuSparseMatrixCSR{Float64, Int32}
    # Pre-allocated buffers for Ybus SpMV (avoid per-iteration GPU allocs)
    v_buf::CuVector{Float64}
    fv_buf::CuVector{Float64}
    # CPU-side ybus for host-side operations
    ybus_cpu::SparseMatrixCSC{Float64, Int}
    # Injection metadata
    inj_meta_bus_map::CuVector{Int32}
    inj_meta_n_genrou::Int
    inj_meta_n_zipload::Int
    inj_meta_n_static_gen::Int
    inj_meta_n_total::Int
    # uvec_idx on GPU
    uvec_idx::CuVector{Int64}
    # Diff indices on GPU (for backward Euler)
    diff_indices::Union{Nothing, CuVector{Int}}
    is_diff::Union{Nothing, CuVector{Bool}}
    # Per-bus injection index (CSR-style on GPU) for deterministic reduce
    bus_inj_start::CuVector{Int32}
    bus_inj_list::CuVector{Int32}
    # GPU copies of SoA device table arrays for KA kernel dispatch
    gpu_genrou::GpuGenrouArrays
    gpu_zipload::GpuZIPLoadArrays
    gpu_static_gen::GpuStaticGenArrays
    # Controller GPU arrays (phase 14c D1)
    gpu_ieesgo::GpuIEESGOArrays
    gpu_tgov1::GpuTGOV1Arrays
    gpu_sexs::GpuSEXSArrays
    gpu_esdc1a::GpuESDC1AArrays
    gpu_esst4b::GpuESST4BArrays
    gpu_ieeest::GpuIEEESTArrays
    gpu_ggov1::GpuGGOV1Arrays
    gpu_ieeeg1::GpuIEEEG1Arrays
    gpu_hygov::GpuHYGOVArrays
    # AbstractStdExciter models: NamedTuple of GpuStdExcArrays keyed by
    # table name (ieeet1, ...)
    gpu_std_exc::NamedTuple
    # GPU event arrays (phase 14c — avoid per-step allocation)
    event_bus::CuVector{Int64}
    event_rfault::CuVector{Float64}
    event_status::CuVector{Bool}
    # Ybus→J_nzval index map for GPU Jacobian (phase 14c D2)
    ybus_to_jnz::CuVector{Int32}
    ybus_nzval_cpu::Vector{Float64}
    # Event Jacobian: nzval positions for bus diagonal (vr,vr) and (vi,vi)
    event_jac_diag_pos::CuVector{Int32}   # length 2*n_events: [vr_pos_1, vi_pos_1, ...]
    # Ybus CSC arrays on GPU for batched SpMV kernel (phase 14c D6)
    ybus_colptr_gpu::CuVector{Int}
    ybus_rowval_gpu::CuVector{Int}
    ybus_nzval_gpu::CuVector{Float64}
    ybus_ncols::Int
    # Schur workspace data on GPU (phase 14c D3)
    # Precomputed nzval→S index maps
    reduced_idx_gpu::Union{Nothing, CuVector{Int}}
    g2r_gpu::Union{Nothing, CuVector{Int}}
    J_to_S_row::Union{Nothing, CuVector{Int32}}
    J_to_S_col::Union{Nothing, CuVector{Int32}}
    J_to_S_nzpos::Union{Nothing, CuVector{Int32}}
    J_nz_count_for_S::Int
    # GPU Schur complement S storage
    S_nzval_gpu::Union{Nothing, CuVector{Float64}}
    S_colptr_gpu::Union{Nothing, CuVector{Int32}}
    S_rowval_gpu::Union{Nothing, CuVector{Int32}}
    S_n::Int  # n_red
    S_nnz::Int
    # Per-cluster GPU index maps for A_k/B_k/C_k extraction
    cluster_A_jnz::Union{Nothing, CuVector{Int32}}  # flat: all A_k nzval indices
    cluster_A_local::Union{Nothing, CuVector{Int32}} # flat: local positions in A_packed
    cluster_B_jnz::Union{Nothing, CuVector{Int32}}
    cluster_B_local::Union{Nothing, CuVector{Int32}}
    cluster_C_jnz::Union{Nothing, CuVector{Int32}}
    cluster_C_local::Union{Nothing, CuVector{Int32}}
    cluster_D_S_nzpos::Union{Nothing, CuVector{Int32}} # where D_k subtracts in S
    n_A_entries::Int
    n_B_entries::Int
    n_C_entries::Int
    n_D_entries::Int
    # Schur batched LU per w_k-group and metadata for GPU Schur solver
    schur_batched_lus::Vector{GpuBatchedLU}
    schur_nt_groups::Vector{Vector{Int}}      # nt_groups from SchurWorkspace
    schur_group_A_offsets::Vector{Int}         # start/end in flat A_jnz for each group
    schur_group_B_offsets::Vector{Int}
    schur_group_C_offsets::Vector{Int}
    schur_group_D_offsets::Vector{Int}         # 4 entries per cluster, sequential
    schur_cluster_bus_reduced::Vector{Vector{Tuple{Int,Int}}} # (vr_l, vi_l) per cluster per group
    schur_cluster_w_start::Vector{Vector{Int}} # w_start per cluster per group
    # Direct solver for the reduced Schur system S
    cudss_S_solver::Any
    cudss_S_csr::Union{Nothing, CuSparseMatrixCSR{Float64, Int32}}
    csc_to_csr_perm_S::Union{Nothing, CuVector{Int32}}
    cudss_S_rhs::Union{Nothing, CuVector{Float64}}
    cudss_S_sol::Union{Nothing, CuVector{Float64}}
    # Scratch buffers for GPU Schur Newton
    schur_fwk_packed::Vector{CuArray{Float64, 3}}     # wk × 1 × (nc*M) per group, for batched A⁻¹ f_wk solve
    schur_dz_gpu::Union{Nothing, CuVector{Float64}}   # sys_dim buffer for dz
    schur_S_csc_buf::Union{Nothing, CuVector{Float64}} # S_nnz buffer for CSC→CSR
    # Batched S assembly + RHS buffers (Step 2)
    S_nzval_batched::CuMatrix{Float64}                 # (S_nnz, M) — batched S nzvals
    schur_rhs_batched::CuMatrix{Float64}               # (n_red, M) — batched reduced RHS
    # Batched cuDSS for reduced system S (Step 3)
    S_csr_nzval_batched::CuMatrix{Float64}             # (S_nnz_csr, M) — CSR values for batched S
    cudss_S_solver_batched::ChunkedBatchSolver         # S_sol_buf ← S⁻¹ schur_rhs_batched
    S_sol_buf::CuMatrix{Float64}                       # (n_red, M) — solution buffer
    # GPU copies of per-cluster metadata for fused kernels
    schur_w_start_gpu::Vector{CuVector{Int}}           # per group: w_start for each cluster
    schur_vr_l_gpu::Vector{CuVector{Int}}              # per group: reduced vr index
    schur_vi_l_gpu::Vector{CuVector{Int}}              # per group: reduced vi index
    # Shared-factor Schur solver (one P factorization, multi-RHS solve)
    sf_P_solver::Any
    sf_P_csr_nzval::Union{Nothing, CuVector{Float64}}        # P's CSR nzval
    sf_P_rhs::Union{Nothing, CuMatrix{Float64}}              # (n_red, M) multi-RHS
    sf_P_sol::Union{Nothing, CuMatrix{Float64}}              # (n_red, M) solution
    sf_P_factored::Ref{Bool}
    # Woodbury rank-2 correction for bus faults
    sf_W::Union{Nothing, CuMatrix{Float64}}                  # (n_red, 2) — P⁻¹ U
    sf_H_inv::Union{Nothing, CuMatrix{Float64}}              # (2, 2)
    sf_woodbury_s::Union{Nothing, CuMatrix{Float64}}         # (2, M) scratch
    sf_fault_vr_l::Int
    sf_fault_vi_l::Int
    sf_woodbury_active::Ref{Bool}
    # Per-scenario Woodbury (Phase 4 — different fault per scenario)
    sf_W_multi::Union{Nothing, CuMatrix{Float64}}            # (n_red, 2*M) — P⁻¹ U per scenario
    sf_H_inv_multi::Union{Nothing, CuArray{Float64, 3}}      # (2, 2, M)
    sf_fault_vr_l_gpu::Union{Nothing, CuVector{Int}}         # (M,) reduced vr index per scenario
    sf_fault_vi_l_gpu::Union{Nothing, CuVector{Int}}         # (M,) reduced vi index per scenario
    sf_fault_bus_gpu::Union{Nothing, CuVector{Int}}           # (M,) fault bus per scenario
    sf_fault_rfault_gpu::Union{Nothing, CuVector{Float64}}    # (M,) fault impedance per scenario
    sf_fault_active_gpu::Union{Nothing, CuVector{Bool}}       # (M,) per-scenario fault status
    # CPU copy of global-to-reduced mapping (for Woodbury precomputation)
    g2r_cpu::Vector{Int}
    # cuDSS monolithic direct solver (phase 14c) — single scenario (legacy)
    cudss_solver::Any
    cudss_csr::Union{Nothing, CuSparseMatrixCSR{Float64, Int32}}  # persistent CSR shell
    csc_to_csr_perm::Union{Nothing, CuVector{Int32}}              # nzval reorder map
    cudss_rhs::Union{Nothing, CuVector{Float64}}                  # reusable RHS buffer
    cudss_sol::Union{Nothing, CuVector{Float64}}                  # reusable solution buffer
    # cuDSS uniform batched solver — all M scenarios in one call
    csr_nzval_batched::CuMatrix{Float64}         # (nnz_csr, M)
    cudss_solver_batched::ChunkedBatchSolver      # sol_buf ← J⁻¹ rhs_buf
    sol_buf::CuMatrix{Float64}                    # (sys_dim, M)
    rhs_buf::CuMatrix{Float64}                    # (sys_dim, M)
    # Sparse direct solver backend behind all solver fields above
    linear_solver::GradPower.AbstractDirectSolverBackend
    # Per-scenario resistive bus faults (set_scenario_faults!); nothing = none.
    # Host-side holder only: kernels receive its CuVectors, never the Ref.
    scenario_faults::Base.RefValue{Union{Nothing, GpuScenarioFaults}}
end

"""
    GpuBatchedLayout(dp, ps, M; linear_solver = GradPower.default_gpu_backend(M))

Construct a GPU-resident batched layout. Initialization runs on CPU,
then arrays are transferred to GPU. The default solver depends on the batch
size (see [`GradPower.default_gpu_backend`](@ref)).
"""
function GpuBatchedLayout(dp::GradPower.DynamicProblem, ps::GradPower.PowerSystem, M::Int;
                          linear_solver::GradPower.AbstractDirectSolverBackend =
                              GradPower.default_gpu_backend(M))
    ds = linear_solver
    # Build CPU layout first (reuses existing code)
    bl_cpu = GradPower.BatchedLayout(dp, ps, M)

    dyn = ps.dynamic::GradPower.PowerSystemDynamics
    L = dyn.layout::GradPower.SimulationLayout

    # Transfer to GPU
    z    = CuMatrix(bl_cpu.z)
    p    = CuMatrix(bl_cpu.p)
    u    = CuMatrix(bl_cpu.u)
    f    = CUDA.zeros(Float64, M, bl_cpu.sys_dim)
    zold = CuMatrix(bl_cpu.z)
    inj  = CUDA.zeros(Float64, M, 2 * bl_cpu.inj_meta.n_total)
    J_nzval = CUDA.zeros(Float64, M, length(bl_cpu.J_rowval))
    J_colptr = CuVector(bl_cpu.J_colptr)
    J_rowval = CuVector(bl_cpu.J_rowval)

    # Admittance matrix on GPU (CSR for cuSPARSE SpMV)
    ybus_csr = CuSparseMatrixCSR(bl_cpu.ybus)
    nv = 2 * length(ps.buses)
    v_buf  = CuVector{Float64}(undef, max(nv, 1))
    fv_buf = CuVector{Float64}(undef, max(nv, 1))
    ybus_cpu = bl_cpu.ybus

    # Injection metadata
    bus_map_gpu = CuVector(bl_cpu.inj_meta.bus_map)
    uvec_idx_gpu = CuVector(bl_cpu.uvec_idx)

    # Diff indices
    di = dyn.diff_indices
    di_gpu = di !== nothing ? CuVector(di) : nothing
    isd = dyn.is_diff
    isd_gpu = isd !== nothing ? CuVector(Bool.(isd)) : nothing

    # GPU copies of SoA table arrays for KA kernels
    gpu_genrou = GpuGenrouArrays(L.genrou)
    gpu_zipload = GpuZIPLoadArrays(L.zipload)
    gpu_static_gen = GpuStaticGenArrays(L.static_gen)

    # Controller GPU arrays (phase 14c D1)
    gpu_ieesgo = GpuIEESGOArrays(L.ieesgo)
    gpu_tgov1  = GpuTGOV1Arrays(L.tgov1)
    gpu_sexs   = GpuSEXSArrays(L.sexs)
    gpu_esdc1a = GpuESDC1AArrays(L.esdc1a)
    gpu_esst4b = GpuESST4BArrays(L.esst4b)
    gpu_ieeest = GpuIEEESTArrays(L.ieeest)
    gpu_ggov1  = GpuGGOV1Arrays(L.ggov1)
    gpu_ieeeg1 = GpuIEEEG1Arrays(L.ieeeg1)
    gpu_hygov  = GpuHYGOVArrays(L.hygov)
    gpu_std_exc = (ieeet1 = GpuStdExcArrays(L.ieeet1),
                   expic1 = GpuStdExcArrays(L.expic1),
                   exac2  = GpuStdExcArrays(L.exac2),
                   exac1  = GpuStdExcArrays(L.exac1),     # EXAC2 leaves
                   esac1a = GpuStdExcArrays(L.esac1a),    # EXAC2 leaves
                   scrx   = GpuStdExcArrays(L.scrx),
                   esac6a = GpuStdExcArrays(L.esac6a))

    # Per-bus injection index for deterministic GPU reduce
    bis_cpu, bil_cpu = build_bus_injection_index(bl_cpu.inj_meta.bus_map, bl_cpu.nbus)
    bus_inj_start_gpu = CuVector(bis_cpu)
    bus_inj_list_gpu  = CuVector(bil_cpu)

    # Pre-allocated event arrays on GPU (avoid per-step allocation)
    events = dyn.events
    event_bus = CuVector(Int64[ev.bus for ev in events])
    event_rfault = CuVector(Float64[ev.rfault for ev in events])
    event_status = CuVector(Bool[ev.status for ev in events])

    # Ybus→J_nzval index map (phase 14c D2)
    ybus_cpu_mat = bl_cpu.ybus
    net_ptr_cpu = bl_cpu.diff_dim + dyn.alg_dim
    J_colptr_cpu = bl_cpu.J_colptr
    J_rowval_cpu = bl_cpu.J_rowval
    # BatchedLayout(...) ran preallocate_jacobian, which filled net_jac_pos
    # for this exact J pattern.
    ybus_to_jnz_gpu = CuVector(L.net_jac_pos)
    ybus_nzval_cpu_arr = copy(nonzeros(ybus_cpu_mat))

    # Event Jacobian diagonal positions
    n_events = length(events)
    event_jac_diag_pos_cpu = zeros(Int32, 2 * n_events)
    for (ei, ev) in enumerate(events)
        bus = ev.bus
        vr_col = net_ptr_cpu + 2*(bus-1) + 1
        vi_col = vr_col + 1
        # Find diagonal nzval position for (vr_col, vr_col)
        for j in J_colptr_cpu[vr_col]:(J_colptr_cpu[vr_col+1]-1)
            if J_rowval_cpu[j] == vr_col
                event_jac_diag_pos_cpu[2*ei-1] = Int32(j)
                break
            end
        end
        # Find diagonal nzval position for (vi_col, vi_col)
        for j in J_colptr_cpu[vi_col]:(J_colptr_cpu[vi_col+1]-1)
            if J_rowval_cpu[j] == vi_col
                event_jac_diag_pos_cpu[2*ei] = Int32(j)
                break
            end
        end
    end
    event_jac_diag_pos_gpu = CuVector(event_jac_diag_pos_cpu)

    # Ybus CSC arrays on GPU for batched SpMV kernel (phase 14c D6)
    ybus_colptr_g = CuVector(ybus_cpu_mat.colptr)
    ybus_rowval_g = CuVector(ybus_cpu_mat.rowval)
    ybus_nzval_g  = CuVector(nonzeros(ybus_cpu_mat))
    ybus_ncols_v  = size(ybus_cpu_mat, 2)

    # --- Schur index maps (precomputed on CPU, uploaded to GPU) ---
    ct = dyn.clusters::GradPower.ClusterTable
    net_ptr_v = dyn.diff_dim + dyn.alg_dim
    sys_dim_v = bl_cpu.sys_dim
    sw_tmp = GradPower.SchurWorkspace(ps)

    reduced_idx_g = CuVector(sw_tmp.reduced_idx)
    g2r_g = CuVector(sw_tmp.global_to_reduced)
    n_red = length(sw_tmp.reduced_idx)

    # Build J_nzval→S_nzval index map for the reduced block copy.
    # For each nz in J whose (row, col) are both in reduced_idx,
    # record (J_nzval_position, S_nzval_position).
    S_rows_cpu = rowvals(sw_tmp.S)
    J_to_S_jnz = Int32[]   # J nzval positions
    J_to_S_snz = Int32[]   # S nzval positions
    for (lj, gj) in enumerate(sw_tmp.reduced_idx)
        for j_nz in J_colptr_cpu[gj]:(J_colptr_cpu[gj+1]-1)
            gi = J_rowval_cpu[j_nz]
            li = sw_tmp.global_to_reduced[gi]
            li == 0 && continue
            # Find li in S's column lj
            for s_nz in nzrange(sw_tmp.S, lj)
                if S_rows_cpu[s_nz] == li
                    push!(J_to_S_jnz, Int32(j_nz))
                    push!(J_to_S_snz, Int32(s_nz))
                    break
                end
            end
        end
    end
    J_to_S_nzpos_g = CuVector(J_to_S_snz)
    J_to_S_jnz_g   = CuVector(J_to_S_jnz)
    # Reuse J_to_S_row/col fields for jnz/snz pair arrays
    J_to_S_row_g = J_to_S_jnz_g    # J nzval indices
    J_to_S_col_g = J_to_S_nzpos_g  # S nzval indices
    J_nz_count_for_S_v = length(J_to_S_jnz)

    S_nzval_g = CuVector(zeros(Float64, nnz(sw_tmp.S)))
    S_colptr_g = CuVector(Int32.(sw_tmp.S.colptr))
    S_rowval_g = CuVector(Int32.(rowvals(sw_tmp.S)))
    S_n_v = n_red
    S_nnz_v = nnz(sw_tmp.S)

    # Build per-cluster A_k/B_k/C_k nzval index maps.
    # For each nonzero in J that falls inside A_k/B_k/C_k of cluster ci,
    # record (J_nzval_position, local_position_in_packed_buffer).
    # Local position in A_packed: linear index into w_k × w_k matrix
    # for the cluster's slice (column-major).
    A_jnz_list = Int32[]
    A_local_list = Int32[]
    B_jnz_list = Int32[]
    B_local_list = Int32[]
    C_jnz_list = Int32[]
    C_local_list = Int32[]

    # For each group, we need cluster_within_group index to know the
    # batch offset. Batch index = (ki-1)*M + m, but for index maps
    # we store the ki (1-based within group) and apply M offset in the kernel.
    # Actually, store flat: per-cluster maps with a group_offset field.
    # Simpler: store (jnz_pos, local_row, local_col, ki_in_group, group_idx).
    # But that's too many arrays. Instead, pre-flatten per group.

    # We'll build per-group maps, then concatenate with group metadata.
    nt_groups = sw_tmp.nt_groups
    ng = length(nt_groups)

    # Per-group metadata for A/B/C extraction kernel dispatch
    # group_A_offset[g] = start index into flat A_jnz_list for group g
    group_A_offsets = zeros(Int, ng + 1)
    group_B_offsets = zeros(Int, ng + 1)
    group_C_offsets = zeros(Int, ng + 1)

    # Temporary per-group lists
    for (g, group) in enumerate(nt_groups)
        wk = ct.clusters[group[1]].w_size
        for (ki, ci) in enumerate(group)
            cl = ct.clusters[ci]
            ws_cl = cl.w_start; we_cl = cl.w_end
            vr_col = net_ptr_v + 2*(cl.bus - 1) + 1
            vi_col = vr_col + 1

            # A_k: rows/cols in [ws_cl, we_cl]
            for col_global in ws_cl:we_cl
                local_col = col_global - ws_cl + 1
                for j_nz in J_colptr_cpu[col_global]:(J_colptr_cpu[col_global+1]-1)
                    row_global = J_rowval_cpu[j_nz]
                    if ws_cl <= row_global <= we_cl
                        local_row = row_global - ws_cl + 1
                        # Column-major linear index in w_k × w_k
                        local_pos = (local_col - 1) * wk + local_row
                        push!(A_jnz_list, Int32(j_nz))
                        # Encode: (ki, local_pos) — ki used by kernel to compute batch offset
                        # Pack as: flat_idx = (ki-1)*wk*wk + local_pos
                        push!(A_local_list, Int32((ki - 1) * wk * wk + local_pos))
                    end
                end
            end

            # B_k: rows in [ws_cl, we_cl], cols in {vr_col, vi_col}
            for (lcol, gcol) in enumerate((vr_col, vi_col))
                for j_nz in J_colptr_cpu[gcol]:(J_colptr_cpu[gcol+1]-1)
                    row_global = J_rowval_cpu[j_nz]
                    if ws_cl <= row_global <= we_cl
                        local_row = row_global - ws_cl + 1
                        # B_packed layout: w_k × 2 × batch, column-major
                        # local_pos = (lcol-1)*wk + local_row
                        local_pos = (lcol - 1) * wk + local_row
                        push!(B_jnz_list, Int32(j_nz))
                        push!(B_local_list, Int32((ki - 1) * wk * 2 + local_pos))
                    end
                end
            end

            # C_k: rows in {vr_col, vi_col}, cols in [ws_cl, we_cl]
            for col_global in ws_cl:we_cl
                local_col = col_global - ws_cl + 1
                for j_nz in J_colptr_cpu[col_global]:(J_colptr_cpu[col_global+1]-1)
                    row_global = J_rowval_cpu[j_nz]
                    if row_global == vr_col
                        # C_packed layout: 2 × w_k × batch
                        local_pos = (local_col - 1) * 2 + 1
                        push!(C_jnz_list, Int32(j_nz))
                        push!(C_local_list, Int32((ki - 1) * 2 * wk + local_pos))
                    elseif row_global == vi_col
                        local_pos = (local_col - 1) * 2 + 2
                        push!(C_jnz_list, Int32(j_nz))
                        push!(C_local_list, Int32((ki - 1) * 2 * wk + local_pos))
                    end
                end
            end
        end
        group_A_offsets[g + 1] = length(A_jnz_list)
        group_B_offsets[g + 1] = length(B_jnz_list)
        group_C_offsets[g + 1] = length(C_jnz_list)
    end

    cluster_A_jnz_g   = CuVector(A_jnz_list)
    cluster_A_local_g  = CuVector(A_local_list)
    cluster_B_jnz_g   = CuVector(B_jnz_list)
    cluster_B_local_g  = CuVector(B_local_list)
    cluster_C_jnz_g   = CuVector(C_jnz_list)
    cluster_C_local_g  = CuVector(C_local_list)
    n_A_entries_v = length(A_jnz_list)
    n_B_entries_v = length(B_jnz_list)
    n_C_entries_v = length(C_jnz_list)

    # D_k subtract positions: for each non-trivial cluster, the 4 S nzval
    # positions where D_k[1,1], D_k[2,1], D_k[1,2], D_k[2,2] subtract.
    D_S_nzpos_list = Int32[]
    for (g, group) in enumerate(nt_groups)
        for (ki, ci) in enumerate(group)
            cl = ct.clusters[ci]
            vr_g = net_ptr_v + 2*(cl.bus - 1) + 1
            vi_g = vr_g + 1
            vr_l = sw_tmp.global_to_reduced[vr_g]
            vi_l = sw_tmp.global_to_reduced[vi_g]
            # Find S nzval positions for (vr_l,vr_l), (vi_l,vr_l), (vr_l,vi_l), (vi_l,vi_l)
            for (col_l, row_l) in ((vr_l, vr_l), (vr_l, vi_l), (vi_l, vr_l), (vi_l, vi_l))
                found = false
                for s_nz in nzrange(sw_tmp.S, col_l)
                    if S_rows_cpu[s_nz] == row_l
                        push!(D_S_nzpos_list, Int32(s_nz))
                        found = true
                        break
                    end
                end
                @assert found "Missing S entry for D_k subtract at ($row_l, $col_l)"
            end
        end
    end
    cluster_D_S_nzpos_g = CuVector(D_S_nzpos_list)
    n_D_entries_v = length(D_S_nzpos_list)

    # Build GpuBatchedLU instances for each w_k-group
    schur_batched_lus_v = GpuBatchedLU[]
    schur_group_D_offsets_v = [0]
    schur_cluster_bus_reduced_v = Vector{Tuple{Int,Int}}[]
    schur_cluster_w_start_v = Vector{Int}[]
    for (g, group) in enumerate(nt_groups)
        nc = length(group)
        wk = ct.clusters[group[1]].w_size
        glu = GpuBatchedLU(wk, nc, M; bus = [ct.clusters[ci].bus for ci in group])
        push!(schur_batched_lus_v, glu)
        push!(schur_group_D_offsets_v, schur_group_D_offsets_v[end] + 4 * nc)
        bus_red = Tuple{Int,Int}[]
        ws_list = Int[]
        for (ki, ci) in enumerate(group)
            cl = ct.clusters[ci]
            vr_g = net_ptr_v + 2*(cl.bus - 1) + 1
            push!(bus_red, (sw_tmp.global_to_reduced[vr_g],
                            sw_tmp.global_to_reduced[vr_g + 1]))
            push!(ws_list, cl.w_start)
        end
        push!(schur_cluster_bus_reduced_v, bus_red)
        push!(schur_cluster_w_start_v, ws_list)
    end

    # cuDSS for reduced system S (symbolic analysis once)
    S_nnz_val = nnz(sw_tmp.S)
    S_perm_csc = SparseMatrixCSC(n_red, n_red,
                                  copy(sw_tmp.S.colptr), copy(rowvals(sw_tmp.S)),
                                  collect(Float64, 1:S_nnz_val))
    S_perm_csr = copy(S_perm_csc')
    csc_to_csr_perm_S_v = CuVector(Int32.(S_perm_csr.nzval))

    S_csc_ones = SparseMatrixCSC(n_red, n_red,
                                  copy(sw_tmp.S.colptr), copy(rowvals(sw_tmp.S)),
                                  ones(Float64, S_nnz_val))
    cudss_S_csr_v = CuSparseMatrixCSR(S_csc_ones)
    cudss_S_solver_v = GradPower.ds_solver(ds, cudss_S_csr_v, "G", 'F')
    _tmp_sx = CUDA.zeros(Float64, n_red)
    _tmp_sb = CUDA.zeros(Float64, n_red)
    GradPower.ds_execute!("analysis", cudss_S_solver_v, _tmp_sx, _tmp_sb)
    cudss_S_rhs_v = CUDA.zeros(Float64, n_red)
    cudss_S_sol_v = CUDA.zeros(Float64, n_red)

    # Scratch buffers for GPU Schur Newton
    schur_fwk_packed_v = CuArray{Float64, 3}[]
    for (g, glu) in enumerate(schur_batched_lus_v)
        wk = glu.w_k; nc = glu.n_clusters
        push!(schur_fwk_packed_v, CUDA.zeros(Float64, wk, 1, nc * M))
    end
    schur_dz_gpu_v = CUDA.zeros(Float64, sys_dim_v)
    schur_S_csc_buf_v = CUDA.zeros(Float64, S_nnz_val)

    # Batched S assembly + RHS buffers (Step 2)
    S_nzval_batched_v = CUDA.zeros(Float64, S_nnz_val, M)
    schur_rhs_batched_v = CUDA.zeros(Float64, n_red, M)

    # Batched cuDSS for reduced system S (Step 3)
    S_nnz_csr = length(csc_to_csr_perm_S_v)
    S_csr_nzval_batched_v = CUDA.zeros(Float64, S_nnz_csr, M)
    S_sol_buf_v = CUDA.zeros(Float64, n_red, M)
    solver_S_b = _chunked_batch_solver(ds, cudss_S_csr_v.rowPtr, cudss_S_csr_v.colVal,
                                       S_csr_nzval_batched_v, S_sol_buf_v, schur_rhs_batched_v)

    # GPU copies of per-cluster metadata for fused kernels
    schur_w_start_gpu_v = CuVector{Int}[]
    schur_vr_l_gpu_v = CuVector{Int}[]
    schur_vi_l_gpu_v = CuVector{Int}[]
    for (g, bus_red) in enumerate(schur_cluster_bus_reduced_v)
        push!(schur_w_start_gpu_v, CuVector(schur_cluster_w_start_v[g]))
        push!(schur_vr_l_gpu_v, CuVector([br[1] for br in bus_red]))
        push!(schur_vi_l_gpu_v, CuVector([br[2] for br in bus_red]))
    end

    # --- Shared-factor Schur solver setup ---
    sf_P_csr_nzval_v = CUDA.zeros(Float64, S_nnz_csr)
    sf_P_solver_v = GradPower.ds_solver(ds, cudss_S_csr_v.rowPtr, cudss_S_csr_v.colVal,
                                         sf_P_csr_nzval_v, "G", 'F')
    GradPower.ds_execute!("analysis", sf_P_solver_v, _tmp_sx, _tmp_sb)
    sf_P_rhs_v = CUDA.zeros(Float64, n_red, M)
    sf_P_sol_v = CUDA.zeros(Float64, n_red, M)
    sf_W_v = CUDA.zeros(Float64, n_red, 2)
    sf_H_inv_v = CUDA.zeros(Float64, 2, 2)
    sf_woodbury_s_v = CUDA.zeros(Float64, 2, M)
    # Per-scenario Woodbury (Phase 4)
    sf_W_multi_v = CUDA.zeros(Float64, n_red, 2 * M)
    sf_H_inv_multi_v = CUDA.zeros(Float64, 2, 2, M)
    sf_fault_vr_l_gpu_v = CUDA.zeros(Int, M)
    sf_fault_vi_l_gpu_v = CUDA.zeros(Int, M)
    sf_fault_bus_gpu_v = CUDA.zeros(Int, M)
    sf_fault_rfault_gpu_v = CUDA.zeros(Float64, M)
    sf_fault_active_gpu_v = CUDA.zeros(Bool, M)
    g2r_cpu_v = copy(sw_tmp.global_to_reduced)

    # --- cuDSS monolithic direct solver setup ---
    # Build CSC→CSR nzval permutation (computed once, fixed sparsity)
    nnz_J = length(bl_cpu.J_rowval)
    J_csc_idx = SparseMatrixCSC(bl_cpu.sys_dim, bl_cpu.sys_dim,
                                 copy(bl_cpu.J_colptr), copy(bl_cpu.J_rowval),
                                 collect(Float64, 1:nnz_J))
    J_csr_idx = copy(J_csc_idx')  # CSC of transpose = CSR layout
    csc_to_csr_perm = CuVector(Int32.(J_csr_idx.nzval))

    # Build persistent CuSparseMatrixCSR with dummy values for symbolic analysis
    J_csc_ones = SparseMatrixCSC(bl_cpu.sys_dim, bl_cpu.sys_dim,
                                  copy(bl_cpu.J_colptr), copy(bl_cpu.J_rowval),
                                  ones(Float64, nnz_J))
    cudss_csr = CuSparseMatrixCSR(J_csc_ones)

    # Create solver and perform symbolic analysis (once)
    cudss_solver = GradPower.ds_solver(ds, cudss_csr, "G", 'F')
    _tmp_x = CUDA.zeros(Float64, bl_cpu.sys_dim)
    _tmp_b = CUDA.zeros(Float64, bl_cpu.sys_dim)
    GradPower.ds_execute!("analysis", cudss_solver, _tmp_x, _tmp_b)

    cudss_rhs = CUDA.zeros(Float64, bl_cpu.sys_dim)
    cudss_sol = CUDA.zeros(Float64, bl_cpu.sys_dim)

    # --- cuDSS uniform batched solver setup ---
    nnz_csr = length(csc_to_csr_perm)
    csr_nzval_batched = CUDA.zeros(Float64, nnz_csr, M)

    rhs_buf = CUDA.zeros(Float64, bl_cpu.sys_dim, M)
    sol_buf = CUDA.zeros(Float64, bl_cpu.sys_dim, M)
    solver_batched = _chunked_batch_solver(ds, cudss_csr.rowPtr, cudss_csr.colVal,
                                           csr_nzval_batched, sol_buf, rhs_buf)

    return GpuBatchedLayout(M, bl_cpu.sys_dim, bl_cpu.diff_dim, bl_cpu.alg_dim,
                             bl_cpu.nbus,
                             z, p, u, f, zold, inj, J_nzval,
                             J_colptr, J_rowval,
                             ybus_csr, v_buf, fv_buf,
                             ybus_cpu,
                             bus_map_gpu,
                             bl_cpu.inj_meta.n_genrou,
                             bl_cpu.inj_meta.n_zipload,
                             bl_cpu.inj_meta.n_static_gen,
                             bl_cpu.inj_meta.n_total,
                             uvec_idx_gpu,
                             di_gpu, isd_gpu,
                             bus_inj_start_gpu, bus_inj_list_gpu,
                             gpu_genrou, gpu_zipload, gpu_static_gen,
                             gpu_ieesgo, gpu_tgov1, gpu_sexs, gpu_esdc1a, gpu_esst4b,
                             gpu_ieeest,
                             gpu_ggov1,
                             gpu_ieeeg1, gpu_hygov,
                             gpu_std_exc,
                             event_bus, event_rfault, event_status,
                             ybus_to_jnz_gpu, ybus_nzval_cpu_arr,
                             event_jac_diag_pos_gpu,
                             ybus_colptr_g, ybus_rowval_g, ybus_nzval_g, ybus_ncols_v,
                             reduced_idx_g, g2r_g,
                             J_to_S_row_g, J_to_S_col_g, J_to_S_nzpos_g, J_nz_count_for_S_v,
                             S_nzval_g, S_colptr_g, S_rowval_g, S_n_v, S_nnz_v,
                             cluster_A_jnz_g, cluster_A_local_g,
                             cluster_B_jnz_g, cluster_B_local_g,
                             cluster_C_jnz_g, cluster_C_local_g,
                             cluster_D_S_nzpos_g,
                             n_A_entries_v, n_B_entries_v, n_C_entries_v, n_D_entries_v,
                             schur_batched_lus_v, nt_groups,
                             group_A_offsets, group_B_offsets, group_C_offsets,
                             schur_group_D_offsets_v,
                             schur_cluster_bus_reduced_v, schur_cluster_w_start_v,
                             cudss_S_solver_v, cudss_S_csr_v, csc_to_csr_perm_S_v,
                             cudss_S_rhs_v, cudss_S_sol_v,
                             schur_fwk_packed_v, schur_dz_gpu_v, schur_S_csc_buf_v,
                             S_nzval_batched_v, schur_rhs_batched_v,
                             S_csr_nzval_batched_v, solver_S_b, S_sol_buf_v,
                             schur_w_start_gpu_v, schur_vr_l_gpu_v, schur_vi_l_gpu_v,
                             sf_P_solver_v, sf_P_csr_nzval_v,
                             sf_P_rhs_v, sf_P_sol_v, Ref(false),
                             sf_W_v, sf_H_inv_v, sf_woodbury_s_v,
                             0, 0, Ref(false),
                             sf_W_multi_v, sf_H_inv_multi_v,
                             sf_fault_vr_l_gpu_v, sf_fault_vi_l_gpu_v,
                             sf_fault_bus_gpu_v, sf_fault_rfault_gpu_v,
                             sf_fault_active_gpu_v,
                             g2r_cpu_v,
                             cudss_solver, cudss_csr, csc_to_csr_perm,
                             cudss_rhs, cudss_sol,
                             csr_nzval_batched, solver_batched,
                             sol_buf, rhs_buf, ds,
                             Ref{Union{Nothing, GpuScenarioFaults}}(nothing))
end

# -----------------------------------------------------------------------
# GPU batched helper kernels (D1)
# -----------------------------------------------------------------------

@kernel function uvec_routing_gpu_kernel!(u, z, uvec_idx)
    m, j = @index(Global, NTuple)
    @inbounds begin
        src = uvec_idx[j]
        if src != 0
            u[m, j] = z[m, src]
        end
    end
end

# Event Jacobian kernel: adds -1/rfault to diagonal entries for active faults
@kernel function events_jac_gpu_kernel!(nzval, rfault_arr, status_arr, diag_pos)
    m, ei = @index(Global, NTuple)
    @inbounds begin
        if status_arr[ei]
            yfault = 1.0 / rfault_arr[ei]
            vr_pos = diag_pos[2*ei - 1]
            vi_pos = diag_pos[2*ei]
            nzval[m, vr_pos] += -yfault
            nzval[m, vi_pos] += -yfault
        end
    end
end

@kernel function events_fun_gpu_kernel!(f, z, bus_arr, rfault_arr, status_arr, net_ptr)
    m, ei = @index(Global, NTuple)
    @inbounds begin
        if status_arr[ei]
            bus = bus_arr[ei]
            yfault = 1.0 / rfault_arr[ei]
            vr_col = net_ptr + 2*(bus-1) + 1
            vi_col = vr_col + 1
            f[m, vr_col] -= yfault * z[m, vr_col]
            f[m, vi_col] -= yfault * z[m, vi_col]
        end
    end
end

@kernel function beuler_diff_gpu_kernel!(f, z, zold, diff_indices, dt)
    idx = @index(Global)
    @inbounds begin
        i = diff_indices[idx]
        M = size(f, 1)
        for m in 1:M
            f[m, i] = z[m, i] - zold[m, i] - dt * f[m, i]
        end
    end
end

# -----------------------------------------------------------------------
# Per-bus injection reduce: deterministic accumulation, no atomics
# -----------------------------------------------------------------------

"""
    build_bus_injection_index(bus_map, nbus) -> (bus_inj_start, bus_inj_list)

CSR-style index mapping each bus to its injector slots.
`bus_inj_start` has length `nbus+1`; injectors for bus `b` are
`bus_inj_list[bus_inj_start[b]:bus_inj_start[b+1]-1]`.
"""
function build_bus_injection_index(bus_map::AbstractVector{Int32}, nbus::Int)
    counts = zeros(Int32, nbus)
    for ik in eachindex(bus_map)
        counts[Int(bus_map[ik])] += one(Int32)
    end
    bus_inj_start = Vector{Int32}(undef, nbus + 1)
    bus_inj_start[1] = one(Int32)
    for b in 1:nbus
        bus_inj_start[b + 1] = bus_inj_start[b] + counts[b]
    end
    bus_inj_list = Vector{Int32}(undef, length(bus_map))
    fill!(counts, zero(Int32))
    for ik in eachindex(bus_map)
        b = Int(bus_map[ik])
        pos = bus_inj_start[b] + counts[b]
        bus_inj_list[pos] = Int32(ik)
        counts[b] += one(Int32)
    end
    return bus_inj_start, bus_inj_list
end

@kernel function bus_injection_reduce_perbus_ka!(f, inj, bus_inj_start, bus_inj_list, @Const(nbus), @Const(net_ptr))
    b = @index(Global)
    @inbounds if b <= nbus
        vr_idx = net_ptr + 2 * (b - 1) + 1
        vi_idx = vr_idx + 1
        s_re = zero(eltype(f))
        s_im = zero(eltype(f))
        for pos in bus_inj_start[b]:(bus_inj_start[b + 1] - Int32(1))
            ik = Int(bus_inj_list[pos])
            s_re += inj[2 * ik - 1]
            s_im += inj[2 * ik]
        end
        f[vr_idx] += s_re
        f[vi_idx] += s_im
    end
end

# 1D uvec routing kernel for per-scenario GPU dispatch
@kernel function uvec_routing_1d_kernel!(u, z, uvec_idx)
    j = @index(Global)
    @inbounds begin
        src = uvec_idx[j]
        if src != 0
            u[j] = z[src]
        end
    end
end

# -----------------------------------------------------------------------
# Batched 2D KA kernels (phase 14c D6)
#
# Each kernel launches with ndrange = n_devices and loops over M
# scenarios internally. Calls existing _*_one! leaf functions via
# @view(array[m, :]) for 1D access into 2D arrays.
# -----------------------------------------------------------------------

@kernel function genrou_residual_batched_ka!(f, z, u, p, inj, online,
        diff_ptr, alg_ptr, ctrl_ptr, par_ptr, bus_arr,
        @Const(diff_dim), @Const(net_ptr), @Const(twopi60))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._genrou_residual_one!(
            @view(f[m,:]), @view(z[m,:]), @view(u[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, ctrl_ptr, par_ptr, bus_arr,
            k, diff_dim, net_ptr, twopi60, @view(inj[m,:]), k)
    end
end

@kernel function ieesgo_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieesgo_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, k, diff_dim)
    end
end

@kernel function tgov1_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._tgov1_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, k, diff_dim)
    end
end

@kernel function ggov1_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ggov1_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, k, diff_dim)
    end
end

@kernel function ieeeg1_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieeeg1_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, k, diff_dim)
    end
end

@kernel function hygov_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._hygov_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, k, diff_dim)
    end
end

@kernel function sexs_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._sexs_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function esdc1a_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._esdc1a_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function esst4b_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._esst4b_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function ieeest_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieeest_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, diff_dim, k)
    end
end

@kernel function zipload_residual_batched_ka!(f, z, p, inj, online,
        bus_arr, par_ptr,
        @Const(net_ptr), @Const(inj_offset))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._zipload_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            bus_arr, par_ptr, k, net_ptr, @view(inj[m,:]), inj_offset + k)
    end
end

@kernel function static_gen_residual_batched_ka!(f, z, p, inj, online,
        vr_idx_arr, alg_ptr, par_ptr, bus_type_arr, regulating_arr,
        @Const(inj_offset))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._static_gen_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            vr_idx_arr, alg_ptr, par_ptr, bus_type_arr, regulating_arr,
            k, @view(inj[m,:]), inj_offset + k)
    end
end

# Per-bus injection reduce, batched over M scenarios
@kernel function bus_injection_reduce_batched_ka!(f, inj, bus_inj_start, bus_inj_list,
        @Const(nbus), @Const(net_ptr))
    m, b = @index(Global, NTuple)
    @inbounds if b <= nbus
        vr_idx = net_ptr + 2 * (b - 1) + 1
        vi_idx = vr_idx + 1
        s_re = zero(eltype(f))
        s_im = zero(eltype(f))
        for pos in bus_inj_start[b]:(bus_inj_start[b + 1] - Int32(1))
            ik = Int(bus_inj_list[pos])
            s_re += inj[m, 2*ik - 1]
            s_im += inj[m, 2*ik]
        end
        f[m, vr_idx] += s_re
        f[m, vi_idx] += s_im
    end
end

# Batched Ybus SpMV kernel: one thread per (row, scenario)
# Computes f[m, net_ptr + row] = -sum(nzval[idx] * z[m, net_ptr + col]) for each CSR row
@kernel function ybus_spmv_batched_ka!(f, z, rowptr, colval, nzval,
                                        @Const(net_ptr), @Const(nv))
    m, row = @index(Global, NTuple)
    @inbounds if row <= nv
        val = 0.0
        for idx in rowptr[row]:(rowptr[row+1]-1)
            col = colval[idx]
            val += nzval[idx] * z[m, net_ptr + col]
        end
        f[m, net_ptr + row] = -val
    end
end

# Batched Jacobian kernels (D6) — same pattern, loop M internally

@kernel function genrou_jacobian_batched_ka!(nzval, z, u, p, online,
        diff_ptr, alg_ptr, ctrl_ptr, par_ptr, bus_arr, jac_pos, has_gov, has_exc, pm_idx,
        @Const(diff_dim), @Const(net_ptr), @Const(twopi60))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._genrou_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(u[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, ctrl_ptr, par_ptr, bus_arr, jac_pos, has_gov, has_exc, pm_idx,
            k, diff_dim, net_ptr, twopi60)
    end
end

@kernel function ieesgo_jacobian_batched_ka!(nzval, p, online,
        par_ptr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieesgo_jacobian_one!(@view(nzval[m,:]), @view(p[m,:]),
            par_ptr, jac_pos, k)
    end
end

@kernel function ggov1_jacobian_batched_ka!(nzval, p, online,
        par_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ggov1_jacobian_one!(@view(nzval[m,:]), @view(p[m,:]),
            par_ptr, jac_pos, k)
    end
end

@kernel function ieeeg1_jacobian_batched_ka!(nzval, p, online,
        par_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieeeg1_jacobian_one!(@view(nzval[m,:]), @view(p[m,:]),
            par_ptr, jac_pos, k)
    end
end

# HYGOV is nonlinear: the Jacobian reads z.
@kernel function hygov_jacobian_batched_ka!(nzval, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr, jac_pos,
        @Const(diff_dim))
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._hygov_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, jac_pos, k, diff_dim)
    end
end

@kernel function tgov1_jacobian_batched_ka!(nzval, p, online,
        par_ptr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._tgov1_jacobian_one!(@view(nzval[m,:]), @view(p[m,:]),
            par_ptr, jac_pos, k)
    end
end

@kernel function sexs_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._sexs_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, jac_pos, k)
    end
end

@kernel function esdc1a_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._esdc1a_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

@kernel function esst4b_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._esst4b_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

# --- AbstractStdExciter models (IEEET1, ...). UNTESTED on hardware; mirrors
# the ESST4B batched kernels leaf-for-leaf. ---
@kernel function ieeet1_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieeet1_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function ieeet1_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieeet1_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

@kernel function expic1_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._expic1_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function expic1_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._expic1_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

@kernel function exac2_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._exac2_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function exac2_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._exac2_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

@kernel function scrx_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._scrx_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function scrx_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._scrx_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

@kernel function esac6a_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._esac6a_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function esac6a_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    k, m = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._esac6a_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

function _std_exc_residual_gpu!(gbl, backend, M::Int)
    t = gbl.gpu_std_exc.ieeet1
    if t.n > 0
        kernel = ieeet1_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, t.online,
               t.diff_ptr, t.par_ptr, t.vr_idx, t.vs_idx; ndrange=(t.n, M))
    end
    t = gbl.gpu_std_exc.expic1
    if t.n > 0
        kernel = expic1_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, t.online,
               t.diff_ptr, t.par_ptr, t.vr_idx, t.vs_idx; ndrange=(t.n, M))
    end
    # EXAC1 / ESAC1A share the EXAC2 leaves and pvec layout.
    for t in (gbl.gpu_std_exc.exac2, gbl.gpu_std_exc.exac1, gbl.gpu_std_exc.esac1a)
        if t.n > 0
            kernel = exac2_residual_batched_ka!(backend)
            kernel(gbl.f, gbl.z, gbl.p, t.online,
                   t.diff_ptr, t.par_ptr, t.vr_idx, t.vs_idx; ndrange=(t.n, M))
        end
    end
    t = gbl.gpu_std_exc.scrx
    if t.n > 0
        kernel = scrx_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, t.online,
               t.diff_ptr, t.par_ptr, t.vr_idx, t.vs_idx; ndrange=(t.n, M))
    end
    t = gbl.gpu_std_exc.esac6a
    if t.n > 0
        kernel = esac6a_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, t.online,
               t.diff_ptr, t.par_ptr, t.vr_idx, t.vs_idx; ndrange=(t.n, M))
    end
    return nothing
end

function _std_exc_jacobian_gpu!(gbl, backend, M::Int)
    t = gbl.gpu_std_exc.ieeet1
    if t.n > 0
        kernel = ieeet1_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, t.online,
               t.par_ptr, t.vr_idx, t.vs_idx, t.diff_ptr, t.jac_pos; ndrange=(t.n, M))
    end
    t = gbl.gpu_std_exc.expic1
    if t.n > 0
        kernel = expic1_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, t.online,
               t.par_ptr, t.vr_idx, t.vs_idx, t.diff_ptr, t.jac_pos; ndrange=(t.n, M))
    end
    for t in (gbl.gpu_std_exc.exac2, gbl.gpu_std_exc.exac1, gbl.gpu_std_exc.esac1a)
        if t.n > 0
            kernel = exac2_jacobian_batched_ka!(backend)
            kernel(gbl.J_nzval, gbl.z, gbl.p, t.online,
                   t.par_ptr, t.vr_idx, t.vs_idx, t.diff_ptr, t.jac_pos; ndrange=(t.n, M))
        end
    end
    t = gbl.gpu_std_exc.scrx
    if t.n > 0
        kernel = scrx_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, t.online,
               t.par_ptr, t.vr_idx, t.vs_idx, t.diff_ptr, t.jac_pos; ndrange=(t.n, M))
    end
    t = gbl.gpu_std_exc.esac6a
    if t.n > 0
        kernel = esac6a_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, t.online,
               t.par_ptr, t.vr_idx, t.vs_idx, t.diff_ptr, t.jac_pos; ndrange=(t.n, M))
    end
    return nothing
end

@kernel function ieeest_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, diff_ptr, alg_ptr, w_idx_arr, jac_pos,
        @Const(diff_dim))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        GradPower._ieeest_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, diff_ptr, alg_ptr, w_idx_arr, jac_pos, diff_dim, k)
    end
end

@kernel function zipload_jacobian_batched_ka!(nzval, z, p, online,
        bus_arr, par_ptr, jac_pos,
        @Const(net_ptr), layer)
    m, i = @index(Global, NTuple)
    @inbounds k = Int(layer[i])
    @inbounds if online[k]
        GradPower._zipload_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            bus_arr, par_ptr, jac_pos, k, net_ptr)
    end
end

@kernel function static_gen_jacobian_batched_ka!(nzval, z, p, online,
        vr_idx_arr, alg_ptr, par_ptr, bus_type_arr, regulating_arr, jac_pos, layer)
    m, i = @index(Global, NTuple)
    @inbounds k = Int(layer[i])
    @inbounds if online[k]
        GradPower._static_gen_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            vr_idx_arr, alg_ptr, par_ptr, bus_type_arr, regulating_arr, jac_pos, k)
    end
end

# Batched ybus → J_nzval copy (all M scenarios)
@kernel function ybus_to_jnzval_batched_ka!(nzval, ybus_nzval, ybus_to_jnz)
    m, i = @index(Global, NTuple)
    @inbounds begin
        jpos = ybus_to_jnz[i]
        if jpos > 0
            nzval[m, jpos] = -ybus_nzval[i]
        end
    end
end

# Batched backward Euler Jacobian scaling
@kernel function beuler_jac_scale_batched_ka!(nzval, J_colptr, J_rowval, is_diff,
        @Const(n_da), @Const(sys_dim), @Const(dt))
    m, col = @index(Global, NTuple)
    @inbounds for nz_idx in J_colptr[col]:(J_colptr[col+1]-1)
        row = J_rowval[nz_idx]
        if row <= n_da && is_diff[row]
            nzval[m, nz_idx] *= -dt
            if row == col
                nzval[m, nz_idx] += 1.0
            end
        end
    end
end

@kernel function beuler_jac_scale_simple_batched_ka!(nzval, J_colptr, J_rowval,
        @Const(diff_dim), @Const(sys_dim), @Const(dt))
    m, col = @index(Global, NTuple)
    @inbounds for nz_idx in J_colptr[col]:(J_colptr[col+1]-1)
        row = J_rowval[nz_idx]
        if row <= diff_dim
            nzval[m, nz_idx] *= -dt
            if row == col
                nzval[m, nz_idx] += 1.0
            end
        end
    end
end

# Batched backward Euler diff residual scaling
@kernel function beuler_diff_batched_ka!(f, z, zold, diff_indices, @Const(dt))
    m, idx = @index(Global, NTuple)
    @inbounds begin
        i = diff_indices[idx]
        f[m, i] = z[m, i] - zold[m, i] - dt * f[m, i]
    end
end

# -----------------------------------------------------------------------
# GPU residual evaluation — batched (phase 14c D6)
#
# One kernel launch per device type covering all M scenarios.
# Each kernel loops M internally using @view(array[m,:]).
# Zero per-scenario allocation, zero CPU→GPU transfers.
# -----------------------------------------------------------------------

function _residual_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::GradPower.PowerSystemDynamics,
                                      L::GradPower.SimulationLayout)
    M = gbl.M
    backend = CUDABackend()
    diff_dim = gbl.diff_dim
    alg_dim  = gbl.alg_dim
    net_ptr  = diff_dim + alg_dim
    twopi60  = 2.0 * π * 60.0

    gt = gbl.gpu_genrou
    zt = gbl.gpu_zipload
    st = gbl.gpu_static_gen
    ig = gbl.gpu_ieesgo
    tg = gbl.gpu_tgov1
    sx = gbl.gpu_sexs
    ex = gbl.gpu_esdc1a
    s4 = gbl.gpu_esst4b
    gg = gbl.gpu_ggov1
    pss = gbl.gpu_ieeest
    n_genrou = gbl.inj_meta_n_genrou
    n_zipload = gbl.inj_meta_n_zipload
    n_total = gbl.inj_meta_n_total

    # 1. Zero f and inj
    fill!(gbl.f, 0.0)
    fill!(gbl.inj, 0.0)

    # 2. Batched ybus SpMV via 2D kernel (one thread per row per scenario)
    nv = 2 * gbl.nbus
    if nv > 0
        kernel = ybus_spmv_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.ybus_csr.rowPtr, gbl.ybus_csr.colVal,
               gbl.ybus_csr.nzVal, net_ptr, nv; ndrange=(M, nv))
    end

    # 3. uvec routing (2D: one thread per (uvec_slot, scenario))
    if length(gbl.uvec_idx) > 0
        kernel = uvec_routing_gpu_kernel!(backend)
        kernel(gbl.u, gbl.z, gbl.uvec_idx; ndrange=(M, length(gbl.uvec_idx)))
    end

    # 4. Device residual kernels — one launch per device type
    if gt.n > 0
        kernel = genrou_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.u, gbl.p, gbl.inj, gt.online,
               gt.diff_ptr, gt.alg_ptr, gt.ctrl_ptr, gt.par_ptr, gt.bus,
               diff_dim, net_ptr, twopi60; ndrange=(M, gt.n))
    end
    if ig.n > 0
        kernel = ieesgo_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, ig.online,
               ig.diff_ptr, ig.alg_ptr, ig.par_ptr, ig.w_idx,
               diff_dim; ndrange=(M, ig.n))
    end
    if tg.n > 0
        kernel = tgov1_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, tg.online,
               tg.diff_ptr, tg.alg_ptr, tg.par_ptr, tg.w_idx,
               diff_dim; ndrange=(M, tg.n))
    end
    if gg.n > 0
        kernel = ggov1_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, gg.online,
               gg.diff_ptr, gg.alg_ptr, gg.par_ptr, gg.w_idx,
               diff_dim; ndrange=(gg.n, M))
    end
    g1 = gbl.gpu_ieeeg1
    if g1.n > 0
        kernel = ieeeg1_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, g1.online,
               g1.diff_ptr, g1.alg_ptr, g1.par_ptr, g1.w_idx,
               diff_dim; ndrange=(g1.n, M))
    end
    hy = gbl.gpu_hygov
    if hy.n > 0
        kernel = hygov_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, hy.online,
               hy.diff_ptr, hy.alg_ptr, hy.par_ptr, hy.w_idx,
               diff_dim; ndrange=(hy.n, M))
    end
    if pss.n > 0
        kernel = ieeest_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, pss.online,
               pss.diff_ptr, pss.alg_ptr, pss.par_ptr, pss.w_idx,
               diff_dim; ndrange=(M, pss.n))
    end
    if sx.n > 0
        kernel = sexs_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, sx.online,
               sx.diff_ptr, sx.par_ptr, sx.vr_idx, sx.vs_idx; ndrange=(M, sx.n))
    end
    if ex.n > 0
        kernel = esdc1a_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, ex.online,
               ex.diff_ptr, ex.par_ptr, ex.vr_idx, ex.vs_idx; ndrange=(M, ex.n))
    end
    if s4.n > 0
        kernel = esst4b_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, s4.online,
               s4.diff_ptr, s4.par_ptr, s4.vr_idx, s4.vs_idx; ndrange=(s4.n, M))
    end
    _std_exc_residual_gpu!(gbl, backend, M)   # IEEET1, ...
    if zt.n > 0
        kernel = zipload_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, gbl.inj, zt.online,
               zt.bus, zt.par_ptr, net_ptr, n_genrou; ndrange=(M, zt.n))
    end
    if st.n > 0
        kernel = static_gen_residual_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.p, gbl.inj, st.online,
               st.vr_idx, st.alg_ptr, st.par_ptr, st.bus_type, st.regulating,
               n_genrou + n_zipload; ndrange=(M, st.n))
    end

    # 5. Bus injection reduce — one launch, M-loop inside
    if n_total > 0
        kernel = bus_injection_reduce_batched_ka!(backend)
        kernel(gbl.f, gbl.inj, gbl.bus_inj_start, gbl.bus_inj_list,
               gbl.nbus, net_ptr; ndrange=(M, gbl.nbus))
    end

    # 6. Events — update status from CPU (O(n_events), small)
    events = dyn.events
    if !isempty(events)
        status_cpu = Bool[ev.status for ev in events]
        copyto!(gbl.event_status, CuVector(status_cpu))
        kernel = events_fun_gpu_kernel!(backend)
        kernel(gbl.f, gbl.z, gbl.event_bus, gbl.event_rfault, gbl.event_status, net_ptr;
               ndrange=(M, length(events)))
    end
    # Per-scenario faults (status already on the device, see set_scenario_faults!)
    sf = gbl.scenario_faults[]
    if sf !== nothing
        kernel = events_fun_per_scenario_ka!(backend)
        kernel(gbl.f, gbl.z, sf.bus, sf.rfault, sf.active, net_ptr; ndrange=M)
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

# -----------------------------------------------------------------------
# GPU Jacobian — batched (phase 14c D6)
#
# One kernel launch per device type covering all M scenarios.
# -----------------------------------------------------------------------

function _jacobian_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::GradPower.PowerSystemDynamics,
                                      L::GradPower.SimulationLayout)
    M = gbl.M
    backend = CUDABackend()
    diff_dim = gbl.diff_dim
    alg_dim  = gbl.alg_dim
    net_ptr  = diff_dim + alg_dim
    twopi60  = 2.0 * π * 60.0

    gt = gbl.gpu_genrou
    zt = gbl.gpu_zipload
    st = gbl.gpu_static_gen
    ig = gbl.gpu_ieesgo
    tg = gbl.gpu_tgov1
    sx = gbl.gpu_sexs
    ex = gbl.gpu_esdc1a
    s4 = gbl.gpu_esst4b
    gg = gbl.gpu_ggov1
    pss = gbl.gpu_ieeest
    ybus_nnz = length(gbl.ybus_nzval_cpu)

    # 1. Zero J_nzval
    fill!(gbl.J_nzval, 0.0)

    # 2. Copy −ybus into J_nzval (all M scenarios)
    if ybus_nnz > 0
        kernel = ybus_to_jnzval_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.ybus_nzval_gpu, gbl.ybus_to_jnz; ndrange=(M, ybus_nnz))
    end

    # 3. Device Jacobians — one launch per type
    if gt.n > 0
        kernel = genrou_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.u, gbl.p, gt.online,
               gt.diff_ptr, gt.alg_ptr, gt.ctrl_ptr, gt.par_ptr, gt.bus, gt.jac_pos,
               gt.has_gov, gt.has_exc, gt.pm_idx,
               diff_dim, net_ptr, twopi60; ndrange=(M, gt.n))
    end
    if ig.n > 0
        kernel = ieesgo_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.p, ig.online,
               ig.par_ptr, ig.jac_pos; ndrange=(M, ig.n))
    end
    if tg.n > 0
        kernel = tgov1_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.p, tg.online,
               tg.par_ptr, tg.jac_pos; ndrange=(M, tg.n))
    end
    if gg.n > 0
        kernel = ggov1_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.p, gg.online,
               gg.par_ptr, gg.jac_pos; ndrange=(gg.n, M))
    end
    g1 = gbl.gpu_ieeeg1
    if g1.n > 0
        kernel = ieeeg1_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.p, g1.online,
               g1.par_ptr, g1.jac_pos; ndrange=(g1.n, M))
    end
    hy = gbl.gpu_hygov
    if hy.n > 0
        kernel = hygov_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, hy.online,
               hy.diff_ptr, hy.alg_ptr, hy.par_ptr, hy.w_idx, hy.jac_pos,
               diff_dim; ndrange=(hy.n, M))
    end
    if sx.n > 0
        kernel = sexs_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, sx.online,
               sx.par_ptr, sx.vr_idx, sx.vs_idx, sx.jac_pos; ndrange=(M, sx.n))
    end
    if ex.n > 0
        kernel = esdc1a_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, ex.online,
               ex.par_ptr, ex.vr_idx, ex.vs_idx, ex.diff_ptr, ex.jac_pos; ndrange=(M, ex.n))
    end
    if s4.n > 0
        kernel = esst4b_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, s4.online,
               s4.par_ptr, s4.vr_idx, s4.vs_idx, s4.diff_ptr, s4.jac_pos; ndrange=(s4.n, M))
    end
    _std_exc_jacobian_gpu!(gbl, backend, M)   # IEEET1, ...
    if pss.n > 0
        kernel = ieeest_jacobian_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.z, gbl.p, pss.online,
               pss.par_ptr, pss.diff_ptr, pss.alg_ptr, pss.w_idx, pss.jac_pos,
               diff_dim; ndrange=(M, pss.n))
    end
    # Bus-sharing devices: one launch per layer (see `_bus_layers`).
    # Launches on the same stream execute in order, so layers do not race.
    kernel = zipload_jacobian_batched_ka!(backend)
    for layer in zt.jac_layers
        kernel(gbl.J_nzval, gbl.z, gbl.p, zt.online,
               zt.bus, zt.par_ptr, zt.jac_pos, net_ptr, layer; ndrange=(M, length(layer)))
    end
    kernel = static_gen_jacobian_batched_ka!(backend)
    for layer in st.jac_layers
        kernel(gbl.J_nzval, gbl.z, gbl.p, st.online,
               st.vr_idx, st.alg_ptr, st.par_ptr, st.bus_type, st.regulating, st.jac_pos,
               layer; ndrange=(M, length(layer)))
    end

    # 4. Event Jacobian: add -1/rfault to bus diagonals for active faults
    events = dyn.events
    if !isempty(events)
        status_cpu = Bool[ev.status for ev in events]
        copyto!(gbl.event_status, CuVector(status_cpu))
        kernel = events_jac_gpu_kernel!(backend)
        kernel(gbl.J_nzval, gbl.event_rfault, gbl.event_status,
               gbl.event_jac_diag_pos; ndrange=(M, length(events)))
    end
    # Per-scenario faults: -1/r on the (vr,vr), (vi,vi) diagonal of the full J.
    # The Schur path copies these bus-diagonal entries into the reduced D
    # block (J_to_S maps), so the same J positions serve both integrators.
    sf = gbl.scenario_faults[]
    if sf !== nothing
        kernel = events_jac_per_scenario_ka!(backend)
        kernel(gbl.J_nzval, sf.rfault, sf.active, sf.jac_vr_pos, sf.jac_vi_pos;
               ndrange=M)
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

# -----------------------------------------------------------------------
# GPU backward Euler — batched (phase 14c D6)
# -----------------------------------------------------------------------

function _beuler_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::GradPower.PowerSystemDynamics,
                                     L::GradPower.SimulationLayout, dt::Float64)
    _residual_all_scenarios_gpu!(gbl, dyn, L)

    if gbl.diff_indices !== nothing
        backend = CUDABackend()
        kernel = beuler_diff_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.zold, gbl.diff_indices, dt;
               ndrange=(gbl.M, length(gbl.diff_indices)))
        KernelAbstractions.synchronize(backend)
    else
        f_cpu = Array(gbl.f)
        z_cpu = Array(gbl.z)
        zold_cpu = Array(gbl.zold)
        GradPower.beuler_batched_2d!(f_cpu, z_cpu, zold_cpu,
                                      dyn.is_diff, dyn.diff_indices,
                                      gbl.diff_dim, dt, gbl.M)
        copyto!(gbl.f, CuMatrix(f_cpu))
    end
    return nothing
end

function _beuler_jac_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::GradPower.PowerSystemDynamics,
                                         L::GradPower.SimulationLayout, dt::Float64)
    _jacobian_all_scenarios_gpu!(gbl, dyn, L)

    # Apply backward Euler scaling — batched, one launch
    backend = CUDABackend()
    is_diff = dyn.is_diff
    sys_dim = gbl.sys_dim

    if is_diff !== nothing
        n_da = length(is_diff)
        kernel = beuler_jac_scale_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.J_colptr, gbl.J_rowval, gbl.is_diff,
               n_da, sys_dim, dt; ndrange=(gbl.M, sys_dim))
    else
        kernel = beuler_jac_scale_simple_batched_ka!(backend)
        kernel(gbl.J_nzval, gbl.J_colptr, gbl.J_rowval,
               gbl.diff_dim, sys_dim, dt; ndrange=(gbl.M, sys_dim))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

# -----------------------------------------------------------------------
# GPU Schur complement operator (D4) — matrix-free
#
# Computes S·x = D·x − Σ_k C_k A_k⁻¹ B_k·x without assembling S.
# D is the reduced subblock of J (voltage + trivial rows/cols).
# Cluster elimination uses cuBLAS batched LU (GpuBatchedLU).
# -----------------------------------------------------------------------

"""
    GpuSchurOperator

GPU-resident matrix-free Schur complement operator.
Implements size, eltype, mul! for Krylov.jl compatibility.

D·x uses cuSPARSE SpMV. A_k⁻¹ uses pre-factored GpuBatchedLU.
B_k and C_k are stored on CPU (small, 2×w_k) and applied in a
host-side loop per cluster group.
"""
struct GpuSchurOperator
    n_red::Int
    D_gpu::CuSparseMatrixCSR{Float64, Int32}
    batched_lus::Vector{GpuBatchedLU}
    B_cpu::Vector{Vector{Matrix{Float64}}}
    C_cpu::Vector{Vector{Matrix{Float64}}}
    group_bus_reduced::Vector{Vector{Tuple{Int,Int}}}
end

Base.size(op::GpuSchurOperator) = (op.n_red, op.n_red)
Base.eltype(::GpuSchurOperator) = Float64

"""
    GpuSchurOperator(sw, J, ct, net_ptr)

Construct from an assembled SchurWorkspace and the Jacobian J.
Re-extracts A_k/B_k/C_k from J (assemble_schur! overwrites A_k_bufs
with LU factors). Recovers D = S + Σ D_k and uploads to GPU.
"""
function GpuSchurOperator(sw::GradPower.SchurWorkspace, J::SparseMatrixCSC,
                           ct::GradPower.ClusterTable, net_ptr::Int)
    n_red = length(sw.reduced_idx)
    g2r = sw.global_to_reduced

    # D = S + Σ D_k  (undo the Schur elimination to recover D)
    D_cpu = copy(sw.S)
    for (g, group) in enumerate(sw.nt_groups), (ki, ci) in enumerate(group)
        cl = ct.clusters[ci]
        vr_l = g2r[net_ptr + 2*(cl.bus - 1) + 1]
        vi_l = g2r[net_ptr + 2*(cl.bus - 1) + 2]
        GradPower._subtract_2x2_from_sparse!(D_cpu, vr_l, vi_l, -sw.D_k_bufs[g][ki])
    end

    ng = length(sw.nt_groups)
    batched_lus = Vector{GpuBatchedLU}(undef, ng)
    B_all = Vector{Vector{Matrix{Float64}}}(undef, ng)
    C_all = Vector{Vector{Matrix{Float64}}}(undef, ng)
    bus_all = Vector{Vector{Tuple{Int,Int}}}(undef, ng)

    for g in 1:ng
        group = sw.nt_groups[g]
        nc = length(group)
        wk = ct.clusters[group[1]].w_size
        glu = GpuBatchedLU(wk, nc, 1)
        A_pk = zeros(Float64, wk, wk, nc)
        Bv = Vector{Matrix{Float64}}(undef, nc)
        Cv = Vector{Matrix{Float64}}(undef, nc)
        bv = Vector{Tuple{Int,Int}}(undef, nc)
        for (ki, ci) in enumerate(group)
            cl = ct.clusters[ci]
            A_buf = zeros(wk, wk); B_buf = zeros(wk, 2); C_buf = zeros(2, wk)
            GradPower.extract_Ak!(A_buf, J, cl)
            GradPower.extract_Bk_Ck!(B_buf, C_buf, J, cl, net_ptr)
            A_pk[:,:,ki] .= A_buf; Bv[ki] = B_buf; Cv[ki] = C_buf
            bv[ki] = (g2r[net_ptr + 2*(cl.bus-1) + 1], g2r[net_ptr + 2*(cl.bus-1) + 2])
        end
        copyto!(glu.A_packed, CuArray(A_pk))
        gpu_batched_lu_factor!(glu)
        batched_lus[g] = glu; B_all[g] = Bv; C_all[g] = Cv; bus_all[g] = bv
    end

    return GpuSchurOperator(n_red, CuSparseMatrixCSR(D_cpu),
                             batched_lus, B_all, C_all, bus_all)
end

function LinearAlgebra.mul!(y::CuVector{Float64}, op::GpuSchurOperator,
                             x::CuVector{Float64})
    # 1. y = D * x  (cuSPARSE SpMV)
    CUSPARSE.mv!('N', 1.0, op.D_gpu, x, 0.0, y, 'O')

    # 2. y_bus -= C_k A_k⁻¹ B_k x_bus  for each non-trivial cluster group
    x_h = Array(x); y_h = Array(y)
    for g in eachindex(op.batched_lus)
        glu = op.batched_lus[g]
        nc = glu.n_clusters; wk = glu.w_k
        rhs = zeros(Float64, wk, 2, nc)
        for ki in 1:nc
            vr_l, vi_l = op.group_bus_reduced[g][ki]
            B = op.B_cpu[g][ki]; xv = x_h[vr_l]; xi = x_h[vi_l]
            @inbounds for i in 1:wk
                rhs[i, 1, ki] = B[i,1]*xv + B[i,2]*xi
            end
        end
        copyto!(glu.B_packed, CuArray(rhs))
        gpu_batched_lu_solve!(glu)
        sol = Array(glu.B_packed)
        for ki in 1:nc
            vr_l, vi_l = op.group_bus_reduced[g][ki]
            C = op.C_cpu[g][ki]
            @inbounds for i in 1:wk
                y_h[vr_l] -= C[1,i] * sol[i,1,ki]
                y_h[vi_l] -= C[2,i] * sol[i,1,ki]
            end
        end
    end
    copyto!(y, CuVector(y_h))
    return y
end

# AbstractVector fallback for Krylov.jl compatibility
function LinearAlgebra.mul!(y::AbstractVector, op::GpuSchurOperator,
                             x::AbstractVector)
    x_d = x isa CuVector ? x : CuVector(Float64.(x))
    y_d = y isa CuVector ? y : CUDA.zeros(Float64, op.n_red)
    mul!(y_d, op, x_d)
    y isa CuVector || copyto!(y, Array(y_d))
    return y
end

# -----------------------------------------------------------------------
# CSC→CSR nzval gather kernel (for cuDSS)
# -----------------------------------------------------------------------

@kernel function csc_to_csr_gather_ka!(csr_nzval, csc_nzval, perm)
    k = @index(Global)
    @inbounds csr_nzval[k] = csc_nzval[perm[k]]
end

# Batched CSC→CSR gather: for CSR position i, csr_nz[i, m] = csc_nz[m, perm[i]]
# perm maps CSR position -> CSC position (same as single-scenario csc_to_csr_gather_ka!)
@kernel function csc_to_csr_batched_ka!(csr_nz, csc_nz, perm)
    m, i = @index(Global, NTuple)
    @inbounds csr_nz[i, m] = csc_nz[m, perm[i]]
end

# Transpose and negate: dst is (sys_dim, M), src is (M, sys_dim)
@kernel function _transpose_negate_ka!(dst, src)
    m, j = @index(Global, NTuple)
    @inbounds dst[j, m] = -src[m, j]
end

# Add solution back to z: z is (M, sys_dim), sol is (sys_dim, M)
@kernel function _add_sol_to_z_ka!(z, sol)
    m, j = @index(Global, NTuple)
    @inbounds z[m, j] += sol[j, m]
end

# -----------------------------------------------------------------------
# GPU Schur extraction kernels
# -----------------------------------------------------------------------

# Gather A_k entries from J_nzval[m, :] into A_packed[:, :, batch_idx]
# for all scenarios m=1..M simultaneously.
# 2D ndrange: (n_entries, M) — idx indexes structural nz, m indexes scenario.
@kernel function schur_gather_A_ka!(A_packed, J_nzval, A_jnz, A_local,
                                     @Const(wk_sq), @Const(M))
    m, idx = @index(Global, NTuple)
    @inbounds begin
        jnz = A_jnz[idx]          # J nzval position (1-based)
        encoded = A_local[idx]     # (ki-1)*wk² + local_pos  (1-based)
        ki_m1 = div(encoded - 1, wk_sq)  # 0-based cluster-within-group
        local_pos = encoded - ki_m1 * wk_sq  # 1-based linear index in wk×wk
        b = ki_m1 * M + m      # 1-based batch index
        A_packed[local_pos, b] = J_nzval[m, jnz]  # A_packed viewed as (wk², batch)
    end
end

# Gather B_k entries from J_nzval
@kernel function schur_gather_B_ka!(B_packed, J_nzval, B_jnz, B_local,
                                     @Const(wk_x2), @Const(M))
    m, idx = @index(Global, NTuple)
    @inbounds begin
        jnz = B_jnz[idx]
        encoded = B_local[idx]     # (ki-1)*wk*2 + local_pos
        ki_m1 = div(encoded - 1, wk_x2)
        local_pos = encoded - ki_m1 * wk_x2
        b = ki_m1 * M + m
        B_packed[local_pos, b] = J_nzval[m, jnz]
    end
end

# Gather C_k entries from J_nzval
@kernel function schur_gather_C_ka!(C_packed, J_nzval, C_jnz, C_local,
                                     @Const(x2_wk), @Const(M))
    m, idx = @index(Global, NTuple)
    @inbounds begin
        jnz = C_jnz[idx]
        encoded = C_local[idx]     # (ki-1)*2*wk + local_pos
        ki_m1 = div(encoded - 1, x2_wk)
        local_pos = encoded - ki_m1 * x2_wk
        b = ki_m1 * M + m
        C_packed[local_pos, b] = J_nzval[m, jnz]
    end
end

# Copy reduced block of J into S_nzval for one scenario
@kernel function schur_copy_reduced_ka!(S_nzval, J_nzval, J_to_S_jnz, J_to_S_snz,
                                         @Const(m))
    idx = @index(Global)
    @inbounds begin
        S_nzval[J_to_S_snz[idx]] = J_nzval[m, J_to_S_jnz[idx]]
    end
end

# Subtract D_k = C_k A_k⁻¹ B_k from S_nzval at precomputed positions.
# D_k is stored in B_packed after solving A_k⁻¹ B_k then multiplied by C_k.
# This kernel is called per cluster, writing 4 values (2×2 D_k).
# Actually, we'll compute D_k on GPU and subtract with a small kernel.
# Computes D_k = C_packed[:,:,b] * B_packed[:,:,b] (after solve, B holds A⁻¹B)
# and subtracts from S at 4 positions given in D_S_nzpos.
# One thread per cluster per scenario.
@kernel function schur_subtract_Dk_ka!(S_nzval, B_packed, C_packed, D_S_nzpos,
                                        @Const(wk), @Const(M), @Const(d_offset),
                                        @Const(ki_offset), @Const(m), layer)
    i = @index(Global)
    @inbounds ki_local = Int(layer[i])  # 1-based cluster within group
    @inbounds begin
        b = (ki_local - 1 + ki_offset) * M + m  # batch index (ki_offset=0 if starting from 1)
        d_base = d_offset + (ki_local - 1) * 4  # 0-based offset into D_S_nzpos
        # D_k[r,c] = Σ_j C[r,j,b] * B_solved[j,c,b]
        # C_packed is 2 × wk × batch, B_packed is wk × 2 × batch
        # After solve, B_packed[:, :, b] = A⁻¹ B
        for c in 1:2
            for r in 1:2
                dval = 0.0
                for j in 1:wk
                    # C_packed[r, j, b]: linear index = r + (j-1)*2 + (b-1)*2*wk
                    # But we store as CuArray{Float64,3} with dims (2, wk, batch)
                    dval += C_packed[r, j, b] * B_packed[j, c, b]
                end
                # Subtract from S: column-major order in D_S_nzpos is
                # (vr,vr), (vr,vi), (vi,vr), (vi,vi) — but actually stored as
                # (col=vr,row=vr), (col=vr,row=vi), (col=vi,row=vr), (col=vi,row=vi)
                # which maps to D[r,c] order: D[1,1], D[2,1], D[1,2], D[2,2]
                pos_idx = d_base + (c - 1) * 2 + r
                S_nzval[D_S_nzpos[pos_idx]] -= dval
            end
        end
    end
end

# -----------------------------------------------------------------------
# GPU Schur assembly
# -----------------------------------------------------------------------

"""
    _schur_extract_and_factor_gpu!(gbl)

Phase 1 of GPU Schur: extract A_k, B_k, C_k from J_nzval for ALL
scenarios, factor A_k, solve A_k⁻¹ B_k. All via single batched calls.
"""
function _schur_extract_and_factor_gpu!(gbl::GpuBatchedLayout)
    backend = CUDABackend()

    for (g, glu) in enumerate(gbl.schur_batched_lus)
        nc = glu.n_clusters
        wk = glu.w_k

        # Zero out packed buffers (stale values from previous iteration)
        fill!(glu.A_packed, 0.0)
        fill!(glu.B_packed, 0.0)
        fill!(glu.C_packed, 0.0)

        # Gather A_k (all clusters × all scenarios)
        n_a = gbl.schur_group_A_offsets[g + 1] - gbl.schur_group_A_offsets[g]
        if n_a > 0
            a_start = gbl.schur_group_A_offsets[g] + 1
            a_end = gbl.schur_group_A_offsets[g + 1]
            A_flat = reshape(glu.A_packed, wk * wk, nc * gbl.M)
            kernel_a = schur_gather_A_ka!(backend)
            kernel_a(A_flat, gbl.J_nzval,
                     view(gbl.cluster_A_jnz, a_start:a_end),
                     view(gbl.cluster_A_local, a_start:a_end),
                     Int32(wk * wk), Int32(gbl.M);
                     ndrange=(gbl.M, n_a))
        end

        n_b = gbl.schur_group_B_offsets[g + 1] - gbl.schur_group_B_offsets[g]
        if n_b > 0
            b_start = gbl.schur_group_B_offsets[g] + 1
            b_end = gbl.schur_group_B_offsets[g + 1]
            B_flat = reshape(glu.B_packed, wk * 2, nc * gbl.M)
            kernel_b = schur_gather_B_ka!(backend)
            kernel_b(B_flat, gbl.J_nzval,
                     view(gbl.cluster_B_jnz, b_start:b_end),
                     view(gbl.cluster_B_local, b_start:b_end),
                     Int32(wk * 2), Int32(gbl.M);
                     ndrange=(gbl.M, n_b))
        end

        n_c = gbl.schur_group_C_offsets[g + 1] - gbl.schur_group_C_offsets[g]
        if n_c > 0
            c_start = gbl.schur_group_C_offsets[g] + 1
            c_end = gbl.schur_group_C_offsets[g + 1]
            C_flat = reshape(glu.C_packed, 2 * wk, nc * gbl.M)
            kernel_c = schur_gather_C_ka!(backend)
            kernel_c(C_flat, gbl.J_nzval,
                     view(gbl.cluster_C_jnz, c_start:c_end),
                     view(gbl.cluster_C_local, c_start:c_end),
                     Int32(2 * wk), Int32(gbl.M);
                     ndrange=(gbl.M, n_c))
        end

        KernelAbstractions.synchronize(backend)

        # Factor all A_k in one batched call
        gpu_batched_lu_factor!(glu)

        # Solve A_k⁻¹ B_k in one batched call (overwrites B_packed)
        gpu_batched_lu_solve!(glu)
    end

    return nothing
end

"""
    _schur_assemble_S_gpu!(gbl, m)

Phase 2 of GPU Schur: for scenario `m`, assemble S = D - Σ C_k A_k⁻¹ B_k.
Assumes `_schur_extract_and_factor_gpu!` already ran.
"""
function _schur_assemble_S_gpu!(gbl::GpuBatchedLayout, m::Int)
    backend = CUDABackend()

    # Copy reduced block: S_nzval[snz] = J_nzval[m, jnz]
    if gbl.J_nz_count_for_S > 0
        kernel_red = schur_copy_reduced_ka!(backend)
        kernel_red(gbl.S_nzval_gpu, gbl.J_nzval,
                   gbl.J_to_S_row, gbl.J_to_S_col, m;
                   ndrange=gbl.J_nz_count_for_S)
        KernelAbstractions.synchronize(backend)
    end

    # Subtract D_k for each group
    d_offset = 0
    for (g, glu) in enumerate(gbl.schur_batched_lus)
        nc = glu.n_clusters
        wk = glu.w_k
        kernel_d = schur_subtract_Dk_ka!(backend)
        for layer in glu.layers
            kernel_d(gbl.S_nzval_gpu, glu.B_packed, glu.C_packed,
                     gbl.cluster_D_S_nzpos,
                     Int32(wk), Int32(gbl.M), Int32(d_offset),
                     Int32(0), Int32(m), layer;
                     ndrange=length(layer))
        end
        d_offset += 4 * nc
    end
    KernelAbstractions.synchronize(backend)

    return nothing
end

"""
    _schur_assemble_S_batched_gpu!(gbl)

Batched S assembly: copies D block and subtracts D_k = C_k A_k⁻¹ B_k
for ALL M scenarios simultaneously using 2D kernels.
"""
function _schur_assemble_S_batched_gpu!(gbl::GpuBatchedLayout)
    backend = CUDABackend()
    M = gbl.M

    # Copy reduced block for all scenarios: S_nzval_b[snz, m] = J_nzval[m, jnz]
    if gbl.J_nz_count_for_S > 0
        kernel_red = schur_copy_reduced_batched_ka!(backend)
        kernel_red(gbl.S_nzval_batched, gbl.J_nzval,
                   gbl.J_to_S_row, gbl.J_to_S_col;
                   ndrange=(gbl.J_nz_count_for_S, M))
        KernelAbstractions.synchronize(backend)
    end

    # Subtract D_k for each group, all scenarios
    d_offset = 0
    for (g, glu) in enumerate(gbl.schur_batched_lus)
        nc = glu.n_clusters
        wk = glu.w_k
        kernel_d = schur_subtract_Dk_batched_ka!(backend)
        for layer in glu.layers
            kernel_d(gbl.S_nzval_batched, glu.B_packed, glu.C_packed,
                     gbl.cluster_D_S_nzpos,
                     Int32(wk), Int32(M), Int32(d_offset),
                     Int32(0), layer;
                     ndrange=(M, length(layer)))
        end
        d_offset += 4 * nc
    end
    KernelAbstractions.synchronize(backend)

    return nothing
end

# -----------------------------------------------------------------------
# GPU Schur-complement Newton step with cuDSS on S
# -----------------------------------------------------------------------

# Gather reduced RHS (before negation): rhs_red[i] = f[m, reduced_idx[i]]
@kernel function schur_gather_rhs_ka!(rhs_red, f, reduced_idx, @Const(m))
    i = @index(Global)
    @inbounds rhs_red[i] = f[m, reduced_idx[i]]
end

# Scatter dz into z: z[m, reduced_idx[i]] += dv[i]
@kernel function schur_scatter_dv_ka!(z, dv, reduced_idx, @Const(m))
    i = @index(Global)
    @inbounds z[m, reduced_idx[i]] += dv[i]
end

# ── Fused kernels: one launch covers ALL clusters in a group ──

# Gather f_wk for ALL clusters in a group, ALL scenarios.
# 2D ndrange: (nc, M) — ki indexes cluster, m indexes scenario.
@kernel function schur_gather_fwk_fused_ka!(fwk_packed, f, w_start_arr,
                                             @Const(wk), @Const(M))
    m, ki = @index(Global, NTuple)
    @inbounds begin
        w_start = w_start_arr[ki]
        b = (ki - 1) * M + m
        for j in 1:wk
            fwk_packed[j, 1, b] = f[m, w_start + j - 1]
        end
    end
end

# Accumulate C_k * (A⁻¹ f_wk) into rhs_red for ALL clusters, one scenario m.
# ndrange = nc.
@kernel function schur_accum_Ck_fwk_fused_ka!(rhs_red, C_packed, fwk_solved,
                                                vr_l_arr, vi_l_arr,
                                                @Const(wk), @Const(M), @Const(m))
    ki = @index(Global)
    @inbounds begin
        batch = (ki - 1) * M + m
        vr_l = vr_l_arr[ki]
        vi_l = vi_l_arr[ki]
        c1 = 0.0; c2 = 0.0
        for j in 1:wk
            x = fwk_solved[j, 1, batch]
            c1 += C_packed[1, j, batch] * x
            c2 += C_packed[2, j, batch] * x
        end
        rhs_red[vr_l] -= c1
        rhs_red[vi_l] -= c2
    end
end

# Back-sub for ALL clusters in a group, one scenario m.
# ndrange = nc.
@kernel function schur_backsub_fused_ka!(z, fwk_solved, AinvBk, dv_sol,
                                          w_start_arr, vr_l_arr, vi_l_arr,
                                          @Const(wk), @Const(M), @Const(m))
    ki = @index(Global)
    @inbounds begin
        batch = (ki - 1) * M + m
        w_start = w_start_arr[ki]
        dv1 = dv_sol[vr_l_arr[ki]]
        dv2 = dv_sol[vi_l_arr[ki]]
        for j in 1:wk
            dw = -(fwk_solved[j, 1, batch] + AinvBk[j, 1, batch] * dv1 + AinvBk[j, 2, batch] * dv2)
            z[m, w_start + j - 1] += dw
        end
    end
end

# ── Batched 2D kernels for S assembly + RHS across all M scenarios ──

# Copy reduced block of J into S_nzval_batched for ALL scenarios at once.
# 2D ndrange: (J_nz_count_for_S, M)
@kernel function schur_copy_reduced_batched_ka!(S_nzval_b, J_nzval,
                                                  J_to_S_jnz, J_to_S_snz)
    idx, m = @index(Global, NTuple)
    @inbounds S_nzval_b[J_to_S_snz[idx], m] = J_nzval[m, J_to_S_jnz[idx]]
end

# Subtract D_k = C_k A_k⁻¹ B_k from S_nzval_batched for ALL scenarios.
# 2D ndrange: (nc, M)
@kernel function schur_subtract_Dk_batched_ka!(S_nzval_b, B_packed, C_packed, D_S_nzpos,
                                                @Const(wk), @Const(M), @Const(d_offset),
                                                @Const(ki_offset), layer)
    m, i = @index(Global, NTuple)
    @inbounds ki_local = Int(layer[i])
    @inbounds begin
        b = (ki_local - 1 + ki_offset) * M + m
        d_base = d_offset + (ki_local - 1) * 4
        for c in 1:2
            for r in 1:2
                dval = 0.0
                for j in 1:wk
                    dval += C_packed[r, j, b] * B_packed[j, c, b]
                end
                pos_idx = d_base + (c - 1) * 2 + r
                S_nzval_b[D_S_nzpos[pos_idx], m] -= dval
            end
        end
    end
end

# Gather reduced RHS for ALL scenarios at once.
# 2D ndrange: (n_red, M)
@kernel function schur_gather_rhs_batched_ka!(rhs_b, f, reduced_idx)
    i, m = @index(Global, NTuple)
    @inbounds rhs_b[i, m] = f[m, reduced_idx[i]]
end

# Accumulate C_k * (A⁻¹ f_wk) into batched RHS for ALL scenarios.
# 2D ndrange: (nc, M)
@kernel function schur_accum_Ck_fwk_batched_ka!(rhs_b, C_packed, fwk_solved,
                                                  vr_l_arr, vi_l_arr,
                                                  @Const(wk), @Const(M), layer)
    m, i = @index(Global, NTuple)
    @inbounds ki = Int(layer[i])
    @inbounds begin
        batch = (ki - 1) * M + m
        vr_l = vr_l_arr[ki]
        vi_l = vi_l_arr[ki]
        c1 = 0.0; c2 = 0.0
        for j in 1:wk
            x = fwk_solved[j, 1, batch]
            c1 += C_packed[1, j, batch] * x
            c2 += C_packed[2, j, batch] * x
        end
        rhs_b[vr_l, m] -= c1
        rhs_b[vi_l, m] -= c2
    end
end

# Batched CSC→CSR for S: permute S_nzval_batched into S_csr_nzval_batched
# perm maps CSR position -> CSC position (gather pattern, same as csc_to_csr_gather_ka!)
# 2D ndrange: (S_nnz, M)
@kernel function schur_csc_to_csr_batched_ka!(csr_nz, csc_nz, perm)
    i, m = @index(Global, NTuple)
    @inbounds csr_nz[i, m] = csc_nz[perm[i], m]
end

# Scatter dv solution into z for ALL scenarios.
# 2D ndrange: (n_red, M)
@kernel function schur_scatter_dv_batched_ka!(z, dv_b, reduced_idx)
    i, m = @index(Global, NTuple)
    @inbounds z[m, reduced_idx[i]] += dv_b[i, m]
end

# Back-substitute for ALL clusters in a group, ALL scenarios.
# 2D ndrange: (nc, M)
@kernel function schur_backsub_batched_ka!(z, fwk_solved, AinvBk, dv_sol_b,
                                            w_start_arr, vr_l_arr, vi_l_arr,
                                            @Const(wk), @Const(M))
    m, ki = @index(Global, NTuple)
    @inbounds begin
        batch = (ki - 1) * M + m
        w_start = w_start_arr[ki]
        dv1 = dv_sol_b[vr_l_arr[ki], m]
        dv2 = dv_sol_b[vi_l_arr[ki], m]
        for j in 1:wk
            dw = -(fwk_solved[j, 1, batch] + AinvBk[j, 1, batch] * dv1 + AinvBk[j, 2, batch] * dv2)
            z[m, w_start + j - 1] += dw
        end
    end
end

# -----------------------------------------------------------------------
# Shared-factor Schur solver: kernels and helpers
# -----------------------------------------------------------------------

@kernel function csc_to_csr_single_ka!(csr_nz, csc_nz, perm)
    i = @index(Global)
    @inbounds csr_nz[i] = csc_nz[perm[i]]
end

@kernel function woodbury_dots_ka!(s_buf, sol, H_inv, @Const(vr_l), @Const(vi_l))
    m = @index(Global)
    @inbounds begin
        t1 = sol[vr_l, m]; t2 = sol[vi_l, m]
        s_buf[1, m] = H_inv[1, 1] * t1 + H_inv[1, 2] * t2
        s_buf[2, m] = H_inv[2, 1] * t1 + H_inv[2, 2] * t2
    end
end

@kernel function woodbury_update_ka!(sol, W, s_buf)
    i, m = @index(Global, NTuple)
    @inbounds sol[i, m] -= W[i, 1] * s_buf[1, m] + W[i, 2] * s_buf[2, m]
end

# Refactor the shared P when a Newton iteration contracts the residual by
# less than this factor (same test as the CPU `JacobianReuse`).
const SHARED_P_RHO = 0.1

function _factor_shared_P_gpu!(
    gbl::GpuBatchedLayout,
    dyn::GradPower.PowerSystemDynamics,
    L::GradPower.SimulationLayout,
    dt::Float64,
)
    backend = CUDABackend()
    S_nnz = gbl.S_nnz
    n_red = gbl.S_n

    _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
    _schur_extract_and_factor_gpu!(gbl)
    _schur_assemble_S_gpu!(gbl, 1)

    kernel = csc_to_csr_single_ka!(backend)
    kernel(gbl.sf_P_csr_nzval, gbl.S_nzval_gpu, gbl.csc_to_csr_perm_S;
           ndrange=length(gbl.csc_to_csr_perm_S))
    KernelAbstractions.synchronize(backend)

    _tmp_x = CUDA.zeros(Float64, n_red)
    _tmp_b = CUDA.zeros(Float64, n_red)
    GradPower.ds_execute!("factorization", gbl.sf_P_solver, _tmp_x, _tmp_b; asynchronous=false)
    gbl.sf_P_factored[] = true
    return nothing
end

function _precompute_woodbury_gpu!(
    gbl::GpuBatchedLayout,
    fault_bus::Int,
    rfault::Float64,
)
    n_red = gbl.S_n
    net_ptr = gbl.diff_dim + gbl.alg_dim
    vr_g = net_ptr + 2 * (fault_bus - 1) + 1
    vi_g = vr_g + 1
    vr_l = gbl.g2r_cpu[vr_g]
    vi_l = gbl.g2r_cpu[vi_g]

    rhs_h = zeros(Float64, n_red, 2)
    rhs_h[vr_l, 1] = 1.0
    rhs_h[vi_l, 2] = 1.0
    rhs = CuMatrix(rhs_h)
    W_gpu = CUDA.zeros(Float64, n_red, 2)
    GradPower.ds_execute!("solve", gbl.sf_P_solver, W_gpu, rhs; asynchronous=false)

    W_cpu = Array(W_gpu)
    H = [-rfault + W_cpu[vr_l, 1]  W_cpu[vr_l, 2];
          W_cpu[vi_l, 1]           -rfault + W_cpu[vi_l, 2]]
    H_inv_cpu = inv(H)

    copyto!(gbl.sf_W, W_gpu)
    copyto!(gbl.sf_H_inv, CuMatrix(H_inv_cpu))
    # Store reduced indices (struct is immutable, but these are used via the Ref pattern)
    # We pass them as kernel arguments instead
    return (vr_l, vi_l)
end

# -----------------------------------------------------------------------
# Shared-factor Newton step
# -----------------------------------------------------------------------

function _newton_step_shared_gpu!(
    gbl::GpuBatchedLayout,
    dyn::GradPower.PowerSystemDynamics,
    L::GradPower.SimulationLayout,
    dt::Float64,
    sf_vr_l::Int,
    sf_vi_l::Int,
    refresh_P!;
    itermax::Int = 30,
    tol::Float64 = 1e-10,
)
    M       = gbl.M
    sys_dim = gbl.sys_dim
    n_red   = gbl.S_n
    backend = CUDABackend()

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))
    norm_prev = Inf
    refresh_P!(dt)

    for iter in 1:itermax
        _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)

        norm_f = norm(f_flat)
        norm_f < tol_l2 && return true
        norm_f > SHARED_P_RHO * norm_prev && refresh_P!(dt; force = true)
        norm_prev = norm_f

        _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
        _schur_extract_and_factor_gpu!(gbl)

        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            fwk = gbl.schur_fwk_packed[g]
            kernel_fw = schur_gather_fwk_fused_ka!(backend)
            kernel_fw(fwk, gbl.f, gbl.schur_w_start_gpu[g], wk, M; ndrange=(M, nc))
            KernelAbstractions.synchronize(backend)
            CUDA.CUBLAS.getrs_strided_batched!('N', glu.A_packed, fwk, glu.ipiv)
        end

        kernel_rhs = schur_gather_rhs_batched_ka!(backend)
        kernel_rhs(gbl.schur_rhs_batched, gbl.f, gbl.reduced_idx_gpu;
                   ndrange=(n_red, M))
        KernelAbstractions.synchronize(backend)

        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            kernel_acc = schur_accum_Ck_fwk_batched_ka!(backend)
            for layer in glu.layers
                kernel_acc(gbl.schur_rhs_batched, glu.C_packed, gbl.schur_fwk_packed[g],
                           gbl.schur_vr_l_gpu[g], gbl.schur_vi_l_gpu[g],
                           wk, M, layer; ndrange=(M, length(layer)))
            end
        end
        KernelAbstractions.synchronize(backend)

        gbl.schur_rhs_batched .*= -1.0

        copyto!(gbl.sf_P_rhs, gbl.schur_rhs_batched)
        GradPower.ds_execute!("solve", gbl.sf_P_solver, gbl.sf_P_sol, gbl.sf_P_rhs; asynchronous=false)

        if gbl.sf_woodbury_active[]
            k1 = woodbury_dots_ka!(backend)
            k1(gbl.sf_woodbury_s, gbl.sf_P_sol, gbl.sf_H_inv,
               sf_vr_l, sf_vi_l; ndrange=M)
            KernelAbstractions.synchronize(backend)
            k2 = woodbury_update_ka!(backend)
            k2(gbl.sf_P_sol, gbl.sf_W, gbl.sf_woodbury_s;
               ndrange=(n_red, M))
            KernelAbstractions.synchronize(backend)
        end

        kernel_dv = schur_scatter_dv_batched_ka!(backend)
        kernel_dv(gbl.z, gbl.sf_P_sol, gbl.reduced_idx_gpu; ndrange=(n_red, M))
        KernelAbstractions.synchronize(backend)

        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            kernel_bs = schur_backsub_batched_ka!(backend)
            kernel_bs(gbl.z, gbl.schur_fwk_packed[g], glu.B_packed, gbl.sf_P_sol,
                      gbl.schur_w_start_gpu[g], gbl.schur_vr_l_gpu[g], gbl.schur_vi_l_gpu[g],
                      wk, M; ndrange=(M, nc))
        end
        KernelAbstractions.synchronize(backend)
    end

    return false
end

# -----------------------------------------------------------------------
# integrate_gpu_shared! — shared-factor Schur with Woodbury
# -----------------------------------------------------------------------

function integrate_gpu_shared!(
    gbl::GpuBatchedLayout,
    ps::GradPower.PowerSystem,
    tf::Float64;
    dt::Float64 = 1.0 / 120.0,
    newton_tol::Float64 = 1e-10,
    save_every::Integer = 1,
    save_idxs = Colon(),
    save_eltype::Type{<:AbstractFloat} = Float64,
    result::Bool = false,
    scenario_ids = nothing,
)
    dyn     = ps.dynamic::GradPower.PowerSystemDynamics
    GradPower._check_gpu_events(ps, "integrate_gpu_shared")
    _check_no_scenario_faults(gbl, "integrate_gpu_shared!")
    L       = dyn.layout::GradPower.SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim

    nsteps, tvec = GradPower._time_grid(tf, dt)
    result_context = result ? GradPower._result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator=:backward_euler, solver=:gpu_shared)) : nothing

    events = dyn.events
    event_schedule = Tuple{Int,Int,Symbol}[]
    for (ei, ev) in enumerate(events)
        push!(event_schedule, (Int(round(ev.ton / dt)), ei, :on))
        push!(event_schedule, (Int(round(ev.toff / dt)), ei, :off))
    end
    sort!(event_schedule, by = x -> x[1])

    backend = CUDABackend()
    rec = GpuRecorder(sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    _factor_shared_P_gpu!(gbl, dyn, L, dt)

    sf_vr_l = 0
    sf_vi_l = 0
    if !isempty(events)
        ev = events[1]
        sf_vr_l, sf_vi_l = _precompute_woodbury_gpu!(gbl, ev.bus, ev.rfault)
    end

    # Refactor P at the current state of scenario 1 when the step's dt
    # differs from P's (dt=0 event re-solves) or when forced. P stays the
    # fault-free Jacobian (the fault enters via Woodbury), so events are
    # masked while factoring, and W/H⁻¹ are recomputed for the new P.
    P_dt = Ref(dt)
    refresh_P! = function (dt_step::Float64; force::Bool = false)
        (force || dt_step != P_dt[]) || return nothing
        status = Bool[ev.status for ev in events]
        foreach(GradPower.deactivate!, events)
        try
            _factor_shared_P_gpu!(gbl, dyn, L, dt_step)
        finally
            for (ev, st) in zip(events, status); ev.status = st; end
        end
        isempty(events) || _precompute_woodbury_gpu!(gbl, events[1].bus, events[1].rfault)
        P_dt[] = dt_step
        return nothing
    end

    try
    sched_idx = 1
    for k in 1:nsteps
        copyto!(gbl.zold, gbl.z)

        ok = _newton_step_shared_gpu!(gbl, dyn, L, dt, sf_vr_l, sf_vi_l, refresh_P!; tol = newton_tol)
        GradPower.check_newton(ok, tvec[k + 1], "GPU shared time step")

        _record_gpu!(rec, gbl.z, k + 1)

        any_event = false
        while sched_idx <= length(event_schedule) && event_schedule[sched_idx][1] == k
            _, idx, action = event_schedule[sched_idx]
            if action === :on
                GradPower.activate!(events[idx])
                gbl.sf_woodbury_active[] = true
            elseif action === :off
                GradPower.deactivate!(events[idx])
                gbl.sf_woodbury_active[] = false
            end
            any_event = true
            sched_idx += 1
        end

        if any_event
            GradPower._mark_result_event!(result_context, k)
            copyto!(gbl.event_status, Bool[ev.status for ev in events])
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_shared_gpu!(gbl, dyn, L, 0.0, sf_vr_l, sf_vi_l, refresh_P!; tol = newton_tol)
            GradPower.check_newton(ok, tvec[k + 1], "GPU shared dt=0 event re-solve")
        end
    end
    finally
        foreach(GradPower.deactivate!, events)
    end

    return GradPower._result_output(_recorder_output(rec, tvec), result_context;
                                    final_time=tvec[end])
end

# -----------------------------------------------------------------------
# Phase 4: Per-scenario Woodbury — different fault per scenario
# -----------------------------------------------------------------------

@kernel function events_fun_per_scenario_ka!(f, z, fault_bus, fault_rfault,
                                              fault_active, @Const(net_ptr))
    m = @index(Global)
    @inbounds begin
        if fault_active[m]
            bus = fault_bus[m]
            yfault = 1.0 / fault_rfault[m]
            vr_col = net_ptr + 2 * (bus - 1) + 1
            vi_col = vr_col + 1
            f[m, vr_col] -= yfault * z[m, vr_col]
            f[m, vi_col] -= yfault * z[m, vi_col]
        end
    end
end

@kernel function events_jac_per_scenario_ka!(nzval, fault_rfault, fault_active,
                                              fault_jac_vr_pos, fault_jac_vi_pos)
    m = @index(Global)
    @inbounds begin
        if fault_active[m]
            yfault = 1.0 / fault_rfault[m]
            nzval[m, fault_jac_vr_pos[m]] += -yfault
            nzval[m, fault_jac_vi_pos[m]] += -yfault
        end
    end
end

@kernel function woodbury_dots_multi_ka!(s_buf, sol, H_inv_multi,
                                          fault_vr_l, fault_vi_l, fault_active)
    m = @index(Global)
    @inbounds begin
        if fault_active[m]
            t1 = sol[fault_vr_l[m], m]
            t2 = sol[fault_vi_l[m], m]
            s_buf[1, m] = H_inv_multi[1, 1, m] * t1 + H_inv_multi[1, 2, m] * t2
            s_buf[2, m] = H_inv_multi[2, 1, m] * t1 + H_inv_multi[2, 2, m] * t2
        else
            s_buf[1, m] = 0.0
            s_buf[2, m] = 0.0
        end
    end
end

@kernel function woodbury_update_multi_ka!(sol, W_multi, s_buf, @Const(M))
    i, m = @index(Global, NTuple)
    @inbounds begin
        c1 = 2 * (m - 1) + 1
        c2 = c1 + 1
        sol[i, m] -= W_multi[i, c1] * s_buf[1, m] + W_multi[i, c2] * s_buf[2, m]
    end
end

"""
    _precompute_woodbury_multi_gpu!(gbl, fault_buses, rfaults)

Precompute per-scenario Woodbury columns for M scenarios with different
fault buses. Solves P [W_1 | ... | W_M] = [U_1 | ... | U_M] in one
multi-RHS cuDSS call (2M columns).
"""
function _precompute_woodbury_multi_gpu!(
    gbl::GpuBatchedLayout,
    fault_buses::Vector{Int},
    rfaults::Vector{Float64},
)
    M = gbl.M
    n_red = gbl.S_n
    net_ptr = gbl.diff_dim + gbl.alg_dim
    g2r = gbl.g2r_cpu

    vr_ls = zeros(Int, M)
    vi_ls = zeros(Int, M)
    rhs_cpu = zeros(Float64, n_red, 2 * M)

    for m in 1:M
        bus = fault_buses[m]
        vr_g = net_ptr + 2 * (bus - 1) + 1
        vi_g = vr_g + 1
        vr_ls[m] = g2r[vr_g]
        vi_ls[m] = g2r[vi_g]
        rhs_cpu[vr_ls[m], 2*(m-1) + 1] = 1.0
        rhs_cpu[vi_ls[m], 2*(m-1) + 2] = 1.0
    end

    rhs_gpu = CuMatrix(rhs_cpu)
    W_gpu = CUDA.zeros(Float64, n_red, 2 * M)
    GradPower.ds_execute!("solve", gbl.sf_P_solver, W_gpu, rhs_gpu; asynchronous=false)

    W_cpu = Array(W_gpu)

    H_inv_cpu = zeros(Float64, 2, 2, M)
    for m in 1:M
        vr_l = vr_ls[m]; vi_l = vi_ls[m]
        c1 = 2*(m-1) + 1; c2 = c1 + 1
        rf = rfaults[m]
        H = [-rf + W_cpu[vr_l, c1]  W_cpu[vr_l, c2];
              W_cpu[vi_l, c1]        -rf + W_cpu[vi_l, c2]]
        H_inv_cpu[:, :, m] .= inv(H)
    end

    copyto!(gbl.sf_W_multi, W_gpu)
    copyto!(gbl.sf_H_inv_multi, CuArray(H_inv_cpu))
    copyto!(gbl.sf_fault_vr_l_gpu, CuVector(vr_ls))
    copyto!(gbl.sf_fault_vi_l_gpu, CuVector(vi_ls))
    copyto!(gbl.sf_fault_bus_gpu, CuVector(fault_buses))
    copyto!(gbl.sf_fault_rfault_gpu, CuVector(rfaults))

    return nothing
end

"""
    _precompute_per_scenario_jac_diag!(gbl, fault_buses)

For each scenario, find the J_nzval position of the Jacobian diagonal entries
at the fault bus (vr,vr) and (vi,vi). Needed for `events_jac_per_scenario_ka!`.
"""
function _precompute_per_scenario_jac_diag!(gbl::GpuBatchedLayout, fault_buses::Vector{Int})
    M = gbl.M
    net_ptr = gbl.diff_dim + gbl.alg_dim
    J_colptr_cpu = Array(gbl.J_colptr)
    J_rowval_cpu = Array(gbl.J_rowval)

    vr_pos = zeros(Int32, M)
    vi_pos = zeros(Int32, M)
    for m in 1:M
        bus = fault_buses[m]
        vr_col = net_ptr + 2*(bus-1) + 1
        vi_col = vr_col + 1
        for nz in J_colptr_cpu[vr_col]:(J_colptr_cpu[vr_col+1]-1)
            if J_rowval_cpu[nz] == vr_col
                vr_pos[m] = Int32(nz); break
            end
        end
        for nz in J_colptr_cpu[vi_col]:(J_colptr_cpu[vi_col+1]-1)
            if J_rowval_cpu[nz] == vi_col
                vi_pos[m] = Int32(nz); break
            end
        end
    end
    return CuVector(vr_pos), CuVector(vi_pos)
end

function _newton_step_shared_multi_gpu!(
    gbl::GpuBatchedLayout,
    dyn::GradPower.PowerSystemDynamics,
    L::GradPower.SimulationLayout,
    dt::Float64,
    fault_jac_vr_pos::CuVector{Int32},
    fault_jac_vi_pos::CuVector{Int32};
    itermax::Int = 30,
    tol::Float64 = 1e-10,
)
    M       = gbl.M
    sys_dim = gbl.sys_dim
    n_red   = gbl.S_n
    net_ptr = gbl.diff_dim + gbl.alg_dim
    backend = CUDABackend()

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))
    # One shared P cannot match scenarios whose faults differ, so the chord
    # iteration can stall. On poor contraction the rest of the step uses the
    # exact per-scenario reduced S (batched cuDSS) instead of P + Woodbury.
    exact = false
    norm_prev = Inf

    for iter in 1:itermax
        # 1. Residual + backward Euler
        _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)
        # Apply per-scenario fault to residual
        kernel_ev = events_fun_per_scenario_ka!(backend)
        kernel_ev(gbl.f, gbl.z, gbl.sf_fault_bus_gpu, gbl.sf_fault_rfault_gpu,
                  gbl.sf_fault_active_gpu, net_ptr; ndrange=M)
        KernelAbstractions.synchronize(backend)

        # 2. Convergence
        norm_f = norm(f_flat)
        norm_f < tol_l2 && return true
        exact |= norm_f > SHARED_P_RHO * norm_prev
        norm_prev = norm_f

        # 3. Jacobian + backward Euler
        _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
        # Apply per-scenario fault to Jacobian
        kernel_ej = events_jac_per_scenario_ka!(backend)
        kernel_ej(gbl.J_nzval, gbl.sf_fault_rfault_gpu, gbl.sf_fault_active_gpu,
                  fault_jac_vr_pos, fault_jac_vi_pos; ndrange=M)
        KernelAbstractions.synchronize(backend)

        # 4. A/B/C extract + factor
        _schur_extract_and_factor_gpu!(gbl)

        # 4b. f_wk gather + A⁻¹ f_wk
        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            fwk = gbl.schur_fwk_packed[g]
            kernel_fw = schur_gather_fwk_fused_ka!(backend)
            kernel_fw(fwk, gbl.f, gbl.schur_w_start_gpu[g], wk, M; ndrange=(M, nc))
            KernelAbstractions.synchronize(backend)
            CUDA.CUBLAS.getrs_strided_batched!('N', glu.A_packed, fwk, glu.ipiv)
        end

        # 5b. Gather reduced RHS
        kernel_rhs = schur_gather_rhs_batched_ka!(backend)
        kernel_rhs(gbl.schur_rhs_batched, gbl.f, gbl.reduced_idx_gpu;
                   ndrange=(n_red, M))
        KernelAbstractions.synchronize(backend)

        # 5c. Subtract C_k A⁻¹ f_wk
        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            kernel_acc = schur_accum_Ck_fwk_batched_ka!(backend)
            for layer in glu.layers
                kernel_acc(gbl.schur_rhs_batched, glu.C_packed, gbl.schur_fwk_packed[g],
                           gbl.schur_vr_l_gpu[g], gbl.schur_vi_l_gpu[g],
                           wk, M, layer; ndrange=(M, length(layer)))
            end
        end
        KernelAbstractions.synchronize(backend)

        # 5d. Negate
        gbl.schur_rhs_batched .*= -1.0

        if exact
            # 5e'. Exact per-scenario S (fault terms are already in J_nzval)
            _schur_assemble_S_batched_gpu!(gbl)
            kernel_csr = schur_csc_to_csr_batched_ka!(backend)
            kernel_csr(gbl.S_csr_nzval_batched, gbl.S_nzval_batched, gbl.csc_to_csr_perm_S;
                       ndrange=(gbl.S_nnz, M))
            KernelAbstractions.synchronize(backend)
            _factor_chunks!(gbl.cudss_S_solver_batched)
            _execute_chunks!("solve", gbl.cudss_S_solver_batched)
            dv = gbl.S_sol_buf
        else
            # 5e. Multi-RHS solve with frozen P
            copyto!(gbl.sf_P_rhs, gbl.schur_rhs_batched)
            GradPower.ds_execute!("solve", gbl.sf_P_solver, gbl.sf_P_sol, gbl.sf_P_rhs; asynchronous=false)

            # Per-scenario Woodbury correction
            k1 = woodbury_dots_multi_ka!(backend)
            k1(gbl.sf_woodbury_s, gbl.sf_P_sol, gbl.sf_H_inv_multi,
               gbl.sf_fault_vr_l_gpu, gbl.sf_fault_vi_l_gpu,
               gbl.sf_fault_active_gpu; ndrange=M)
            KernelAbstractions.synchronize(backend)
            k2 = woodbury_update_multi_ka!(backend)
            k2(gbl.sf_P_sol, gbl.sf_W_multi, gbl.sf_woodbury_s, M;
               ndrange=(n_red, M))
            KernelAbstractions.synchronize(backend)
            dv = gbl.sf_P_sol
        end

        # 5f. Scatter dv
        kernel_dv = schur_scatter_dv_batched_ka!(backend)
        kernel_dv(gbl.z, dv, gbl.reduced_idx_gpu; ndrange=(n_red, M))
        KernelAbstractions.synchronize(backend)

        # 5g. Back-sub
        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            kernel_bs = schur_backsub_batched_ka!(backend)
            kernel_bs(gbl.z, gbl.schur_fwk_packed[g], glu.B_packed, dv,
                      gbl.schur_w_start_gpu[g], gbl.schur_vr_l_gpu[g], gbl.schur_vi_l_gpu[g],
                      wk, M; ndrange=(M, nc))
        end
        KernelAbstractions.synchronize(backend)
    end

    return false
end

# -----------------------------------------------------------------------
# integrate_gpu_shared_multi! — per-scenario faults
# -----------------------------------------------------------------------

"""
    integrate_gpu_shared_multi!(gbl, ps, tf, fault_buses, rfaults, ton, toff; ...)

GPU integration with shared-factor Schur + per-scenario Woodbury corrections.
Each scenario gets its own fault bus and impedance, all sharing the same
fault timing (ton/toff).
"""
function integrate_gpu_shared_multi!(
    gbl::GpuBatchedLayout,
    ps::GradPower.PowerSystem,
    tf::Float64,
    fault_buses::Vector{Int},
    rfaults::Vector{Float64},
    ton::Float64,
    toff::Float64;
    dt::Float64 = 1.0 / 120.0,
    newton_tol::Float64 = 1e-10,
    save_every::Integer = 1,
    save_idxs = Colon(),
    save_eltype::Type{<:AbstractFloat} = Float64,
    result::Bool = false,
    scenario_ids = nothing,
)
    dyn     = ps.dynamic::GradPower.PowerSystemDynamics
    GradPower._check_gpu_events(ps, "integrate_gpu_shared_multi")
    _check_no_scenario_faults(gbl, "integrate_gpu_shared_multi!")
    L       = dyn.layout::GradPower.SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim
    @assert length(fault_buses) == M
    @assert length(rfaults) == M

    nsteps, tvec = GradPower._time_grid(tf, dt)
    step_on  = Int(round(ton / dt))
    step_off = Int(round(toff / dt))
    result_context = result ? GradPower._result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator=:backward_euler, solver=:gpu_shared_multi);
        system_events=false) : nothing
    if result
        # This backend uses the explicit per-scenario faults, not dyn.events.
        for m in 1:M
            details = (scenario=result_context.ids[m], bus=ps.buses[fault_buses[m]].i,
                       rfault=rfaults[m], xfault=0.0)
            push!(result_context.events, (step=step_on, action=:fault_on, details))
            step_off == step_on ||
                push!(result_context.events, (step=step_off, action=:fault_off, details))
        end
        sort!(result_context.events, by=e -> e.step)
    end

    backend = CUDABackend()
    rec = GpuRecorder(sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    # Factor P at the initial (pre-fault) state
    _factor_shared_P_gpu!(gbl, dyn, L, dt)

    # Precompute per-scenario Woodbury columns
    _precompute_woodbury_multi_gpu!(gbl, fault_buses, rfaults)
    fault_jac_vr_pos, fault_jac_vi_pos = _precompute_per_scenario_jac_diag!(gbl, fault_buses)

    # All faults start inactive
    fill!(gbl.sf_fault_active_gpu, false)

    for k in 1:nsteps
        copyto!(gbl.zold, gbl.z)

        ok = _newton_step_shared_multi_gpu!(gbl, dyn, L, dt,
            fault_jac_vr_pos, fault_jac_vi_pos; tol=newton_tol)
        GradPower.check_newton(ok, tvec[k + 1], "GPU shared-multi time step")

        _record_gpu!(rec, gbl.z, k + 1)

        # Event handling: all scenarios share the same ton/toff
        if k == step_on
            GradPower._mark_result_event!(result_context, k)
            fill!(gbl.sf_fault_active_gpu, true)
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_shared_multi_gpu!(gbl, dyn, L, 0.0,
                fault_jac_vr_pos, fault_jac_vi_pos; tol=newton_tol)
            GradPower.check_newton(ok, tvec[k + 1], "GPU shared-multi dt=0 event re-solve")
        elseif k == step_off
            GradPower._mark_result_event!(result_context, k)
            fill!(gbl.sf_fault_active_gpu, false)
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_shared_multi_gpu!(gbl, dyn, L, 0.0,
                fault_jac_vr_pos, fault_jac_vi_pos; tol=newton_tol)
            GradPower.check_newton(ok, tvec[k + 1], "GPU shared-multi dt=0 event re-solve")
        end
    end

    return GradPower._result_output(_recorder_output(rec, tvec), result_context;
                                    final_time=tvec[end])
end

# Modified Newton on the GPU (see `GradPower.JacobianReuse`): the batched
# factorization is kept across Newton iterations and time steps and is
# refreshed when an iteration contracts the residual by less than `reuse.rho`,
# after `reuse.max_stale` solves, or when `dt` differs from the factorization's
# (dt = 0 event re-solves, and the step after them). The decision is global for
# the batch: one norm over all scenarios, and the uniform batched factorization
# is refreshed for all of them. On failure the step is retried from its initial
# guess with full Newton. `reuse.enabled = false` is full Newton.
# Batch indices whose own residual (last Newton iterate, gbl.f is M x sys_dim)
# is above the per-scenario share of the batch tolerance, or not finite. The
# batch converges when ||f|| < tol*sqrt(sys_dim*M), so after a failure at
# least one scenario is above tol*sqrt(sys_dim).
function _unconverged_scenarios(gbl::GpuBatchedLayout, tol::Float64)
    r = Array(vec(sqrt.(sum(abs2, gbl.f; dims=2))))
    thr = tol * sqrt(Float64(gbl.sys_dim))
    return findall(x -> !isfinite(x) || x > thr, r)
end

function _newton_with_retry!(loop!, gbl::GpuBatchedLayout, reuse::GradPower.JacobianReuse,
                             zstart::Union{Nothing,CuMatrix{Float64}})
    reuse.enabled || return loop!(false)
    zstart === nothing && (zstart = similar(gbl.z))
    copyto!(zstart, gbl.z)
    loop!(true) && return true
    copyto!(gbl.z, zstart)
    return loop!(false)
end

"""
    _newton_step_schur_cudss_gpu!(gbl, dyn, L, dt; reuse, zstart, ...)

GPU Schur Newton step. All computation on GPU except per-scenario cuDSS
factorization of the small reduced system S. With `reuse` (modified Newton),
the cluster LU factors, A⁻¹B, C and the factored S are kept between
refactorizations; the reduced RHS and back-substitution are redone each
iteration. `zstart` is a scratch copy of `gbl.z` for the full-Newton retry.
"""
function _newton_step_schur_cudss_gpu!(
    gbl::GpuBatchedLayout,
    dyn::GradPower.PowerSystemDynamics,
    L::GradPower.SimulationLayout,
    dt::Float64;
    itermax::Int = 30,
    tol::Float64 = 1e-10,
    reuse::GradPower.JacobianReuse = GradPower.JacobianReuse(false),
    zstart::Union{Nothing,CuMatrix{Float64}} = nothing,
    alive::Union{Nothing,CuMatrix{Bool}} = nothing,
)
    return _newton_with_retry!(gbl, reuse, zstart) do use_reuse
        _newton_loop_schur_cudss_gpu!(gbl, dyn, L, dt, reuse, use_reuse, itermax, tol, alive)
    end
end

function _newton_loop_schur_cudss_gpu!(gbl::GpuBatchedLayout, dyn::GradPower.PowerSystemDynamics,
                                       L::GradPower.SimulationLayout, dt::Float64,
                                       reuse::GradPower.JacobianReuse, use_reuse::Bool,
                                       itermax::Int, tol::Float64,
                                       alive::Union{Nothing,CuMatrix{Bool}} = nothing)
    M       = gbl.M
    sys_dim = gbl.sys_dim
    n_red   = gbl.S_n
    S_nnz   = gbl.S_nnz
    backend = CUDABackend()

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))

    stale = 0
    norm_prev = Inf

    for iter in 1:itermax
        # Dropped scenarios (alive[m] == false, see integrate_gpu_schur_cudss!
        # `failed_at`) stay at z_k with a zero residual: they take a zero Newton
        # update and do not count towards convergence.
        alive === nothing || (gbl.z .= ifelse.(alive, gbl.z, gbl.zold))

        # 1. Residual + backward Euler
        _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)
        alive === nothing || (gbl.f .= ifelse.(alive, gbl.f, 0.0))

        # 2. Convergence check
        norm_f = norm(f_flat)
        norm_f < tol_l2 && return true

        if GradPower._needs_refactor(reuse, use_reuse, dt, stale, norm_f, norm_prev)
            # 3. Jacobian + backward Euler scaling
            _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)

            # 4. Extract A/B/C, factor A, solve A⁻¹B (all clusters × all scenarios)
            _schur_extract_and_factor_gpu!(gbl)

            # 4a. Assemble S for ALL scenarios (batched), CSC→CSR, factor
            _schur_assemble_S_batched_gpu!(gbl)
            kernel_csr = schur_csc_to_csr_batched_ka!(backend)
            kernel_csr(gbl.S_csr_nzval_batched, gbl.S_nzval_batched, gbl.csc_to_csr_perm_S;
                       ndrange=(S_nnz, M))
            KernelAbstractions.synchronize(backend)
            _factor_chunks!(gbl.cudss_S_solver_batched)
            reuse.dt = dt
            stale = 0
        end

        # 4b. Gather f_wk and solve A⁻¹ f_wk — one fused launch per group
        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            fwk = gbl.schur_fwk_packed[g]
            kernel_fw = schur_gather_fwk_fused_ka!(backend)
            kernel_fw(fwk, gbl.f, gbl.schur_w_start_gpu[g], wk, M; ndrange=(M, nc))
            KernelAbstractions.synchronize(backend)
            CUDA.CUBLAS.getrs_strided_batched!('N', glu.A_packed, fwk, glu.ipiv)
        end

        # 5b. Gather reduced RHS for ALL scenarios (batched)
        kernel_rhs = schur_gather_rhs_batched_ka!(backend)
        kernel_rhs(gbl.schur_rhs_batched, gbl.f, gbl.reduced_idx_gpu;
                   ndrange=(n_red, M))
        KernelAbstractions.synchronize(backend)

        # 5c. Subtract C_k (A⁻¹ f_wk) for ALL scenarios (batched)
        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            kernel_acc = schur_accum_Ck_fwk_batched_ka!(backend)
            for layer in glu.layers
                kernel_acc(gbl.schur_rhs_batched, glu.C_packed, gbl.schur_fwk_packed[g],
                           gbl.schur_vr_l_gpu[g], gbl.schur_vi_l_gpu[g],
                           wk, M, layer; ndrange=(M, length(layer)))
            end
        end
        KernelAbstractions.synchronize(backend)

        # 5d. Negate RHS for all scenarios at once
        gbl.schur_rhs_batched .*= -1.0

        # 5e. Batched cuDSS solve with the (possibly reused) factored S
        _execute_chunks!("solve", gbl.cudss_S_solver_batched)

        # 5f. Scatter dv into z for all M scenarios
        kernel_dv = schur_scatter_dv_batched_ka!(backend)
        kernel_dv(gbl.z, gbl.S_sol_buf, gbl.reduced_idx_gpu; ndrange=(n_red, M))
        KernelAbstractions.synchronize(backend)

        # 5g. Back-sub for all M scenarios (one launch per group)
        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            kernel_bs = schur_backsub_batched_ka!(backend)
            kernel_bs(gbl.z, gbl.schur_fwk_packed[g], glu.B_packed, gbl.S_sol_buf,
                      gbl.schur_w_start_gpu[g], gbl.schur_vr_l_gpu[g], gbl.schur_vi_l_gpu[g],
                      wk, M; ndrange=(M, nc))
        end
        KernelAbstractions.synchronize(backend)
        stale += 1
        norm_prev = norm_f
    end

    return false
end

# -----------------------------------------------------------------------
# GPU trajectory recorder (same contract as the CPU recorder, src/recorder.jl)
#
# Only the stored rows (`save_idxs`) of the stored steps (`1:save_every:end`)
# are written, on the device, in `save_eltype`; one download at the end. The
# buffer is hist[row, scenario, column].
# -----------------------------------------------------------------------

struct GpuRecorder{T}
    rows::CuVector{Int}        # z index of each stored row
    every::Int
    hist::CuArray{T, 3}        # (nrows, M, nsaved)
end

function GpuRecorder(sys_dim::Int, M::Int, nsteps::Int, save_idxs, save_every::Integer,
                     ::Type{T}) where {T}
    GradPower._check_save_every(save_every)
    idx = GradPower._resolve_save_idxs(save_idxs, sys_dim)
    rows = idx === Colon() ? collect(1:sys_dim) : idx
    nsaved = GradPower._nsaved(nsteps, Int(save_every))
    return GpuRecorder{T}(CuVector{Int}(rows), Int(save_every),
                          CUDA.zeros(T, length(rows), M, nsaved))
end

@kernel function record_rows_ka!(hist, z, rows, @Const(col))
    m, r = @index(Global, NTuple)
    @inbounds hist[r, m, col] = z[m, rows[r]]
end

# Store state of grid step `k` (1 = initial state) if it is an output step.
function _record_gpu!(rec::GpuRecorder, z::CuMatrix, k::Int)
    (k - 1) % rec.every == 0 || return nothing
    col = (k - 1) ÷ rec.every + 1
    nr = length(rec.rows)
    nr == 0 && return nothing
    kern = record_rows_ka!(CUDABackend())
    kern(rec.hist, z, rec.rows, col; ndrange = (size(z, 1), nr))
    KernelAbstractions.synchronize(CUDABackend())
    return nothing
end

# One download; per-scenario (nrows, nsaved) matrices and the stored times.
function _recorder_output(rec::GpuRecorder, tvec)
    h = Array(rec.hist)
    M = size(h, 2)
    trajs = [h[:, m, :] for m in 1:M]
    return GradPower._saved_times(tvec, rec.every), trajs
end

# -----------------------------------------------------------------------
# GPU monolithic Newton step via cuDSS direct solve (per-scenario, legacy)
#
# Everything on GPU. Zero host↔device transfers per Newton iteration.
# Per scenario: gather J_nzval[m,:] into CSR order, cuDSS refactorize,
# cuDSS solve, update z[m,:].
# -----------------------------------------------------------------------

function _newton_step_cudss_gpu!(
    gbl::GpuBatchedLayout,
    dyn::GradPower.PowerSystemDynamics,
    L::GradPower.SimulationLayout,
    dt::Float64;
    itermax::Int = 30,
    tol::Float64 = 1e-10,
    reuse::GradPower.JacobianReuse = GradPower.JacobianReuse(false),
    zstart::Union{Nothing,CuMatrix{Float64}} = nothing,
)
    return _newton_with_retry!(gbl, reuse, zstart) do use_reuse
        _newton_loop_cudss_gpu!(gbl, dyn, L, dt, reuse, use_reuse, itermax, tol)
    end
end

function _newton_loop_cudss_gpu!(gbl::GpuBatchedLayout, dyn::GradPower.PowerSystemDynamics,
                                 L::GradPower.SimulationLayout, dt::Float64,
                                 reuse::GradPower.JacobianReuse, use_reuse::Bool,
                                 itermax::Int, tol::Float64)
    M       = gbl.M
    sys_dim = gbl.sys_dim
    nnz_J   = size(gbl.J_nzval, 2)
    backend = CUDABackend()

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))

    stale = 0
    norm_prev = Inf
    for iter in 1:itermax
        # 1. Residual + backward Euler on GPU
        _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)

        # 2. Convergence check — device-side 2-norm (no full download)
        norm_f = norm(f_flat)
        norm_f < tol_l2 && return true

        if GradPower._needs_refactor(reuse, use_reuse, dt, stale, norm_f, norm_prev)
            # 3. Jacobian + backward Euler scaling on GPU
            _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)

            # 4. Batched CSC→CSR permutation (all M scenarios at once)
            kernel = csc_to_csr_batched_ka!(backend)
            kernel(gbl.csr_nzval_batched, gbl.J_nzval, gbl.csc_to_csr_perm;
                   ndrange=(M, nnz_J))
            KernelAbstractions.synchronize(backend)

            # 5. Batched factorization (all M scenarios at once)
            # No ds_update! needed — solver already holds a pointer to
            # csr_nzval_batched, which the kernel updated in-place above.
            _factor_chunks!(gbl.cudss_solver_batched)
            reuse.dt = dt
            stale = 0
        end

        # 6. Build batched RHS = -f^T  (f is (M, sys_dim), rhs_buf is (sys_dim, M))
        kernel = _transpose_negate_ka!(backend)
        kernel(gbl.rhs_buf, gbl.f; ndrange=(M, sys_dim))
        KernelAbstractions.synchronize(backend)
        # No ds_update! needed — rhs_batched already holds a pointer to
        # rhs_buf, which the kernel updated in-place above.

        # 7. Batched solve (all M scenarios at once)
        _execute_chunks!("solve", gbl.cudss_solver_batched)

        # 8. Update z from solution: z is (M, sys_dim), sol_buf is (sys_dim, M)
        kernel = _add_sol_to_z_ka!(backend)
        kernel(gbl.z, gbl.sol_buf; ndrange=(M, sys_dim))
        KernelAbstractions.synchronize(backend)
        stale += 1
        norm_prev = norm_f
    end

    return false
end

@kernel function _add_to_row_ka!(z, dz, @Const(m), @Const(n))
    j = @index(Global)
    @inbounds if j <= n
        z[m, j] += dz[j]
    end
end

function _add_to_row!(z::CuMatrix, dz::CuVector, m::Int, n::Int, backend)
    kernel = _add_to_row_ka!(backend)
    kernel(z, dz, m, n; ndrange=n)
    KernelAbstractions.synchronize(backend)
end

# -----------------------------------------------------------------------
# Per-scenario resistive bus faults for integrate_gpu_cudss! and
# integrate_gpu_schur_cudss!
# -----------------------------------------------------------------------

"""
    set_scenario_faults!(gbl, ps, bus, rfault, ton, toff) -> gbl

Give scenario `m` of `gbl` its own resistive bus fault: shunt `1/rfault[m]` at
INTERNAL bus `bus[m]` (`ps.busmap[ext_no]`), active for `ton[m] <= t < toff[m]`.
This is what `GradPower.integrate!` does with the single event
`ContingencyEvent(bus[m], rfault[m], ton[m], toff[m])` on that scenario.
All four vectors have length `gbl.M`. `ton[m] = Inf` means no fault (`bus`,
`rfault`, `toff` of that scenario are ignored); `toff[m] = Inf` means never
cleared. Requires `0 < ton <= toff`, `rfault > 0` finite.

Applied by `integrate_gpu_cudss!` and `integrate_gpu_schur_cudss!` (which then
require `isempty(ps.dynamic.events)`) until [`clear_scenario_faults!`](@ref).
The event schedule is the union of all scenarios' on/off steps; at each such
step the whole batch is re-solved at dt = 0 (scenarios whose fault did not
change are already converged and move by O(newton_tol)), the shared
factorization is refreshed, and the predictor restarts for the scenarios
whose fault changed. Each distinct event step costs one dt = 0 Newton solve
plus one refactorization of the batch.
"""
function set_scenario_faults!(gbl::GpuBatchedLayout, ps::GradPower.PowerSystem,
                              bus::AbstractVector{<:Integer}, rfault::AbstractVector{<:Real},
                              ton::AbstractVector{<:Real}, toff::AbstractVector{<:Real})
    M = gbl.M
    for (name, v) in (("bus", bus), ("rfault", rfault), ("ton", ton), ("toff", toff))
        length(v) == M || throw(DimensionMismatch("$name has length $(length(v)), expected M = $M"))
    end
    nbus = length(ps.buses)
    nbus == gbl.nbus ||
        throw(ArgumentError("ps has $nbus buses but the layout was built for $(gbl.nbus)"))
    bus_h = ones(Int, M); r_h = ones(Float64, M)
    ton_h = fill(Inf, M); toff_h = fill(Inf, M)
    for m in 1:M
        t_on = Float64(ton[m])
        t_on == Inf && continue                       # unfaulted scenario
        (isfinite(t_on) && t_on > 0) ||
            throw(ArgumentError("scenario $m: ton must be finite and > 0, or Inf for no fault (got $t_on)"))
        b = Int(bus[m])
        1 <= b <= nbus || throw(ArgumentError("scenario $m: internal bus $b not in 1:$nbus"))
        r = Float64(rfault[m])
        (isfinite(r) && r > 0) ||
            throw(ArgumentError("scenario $m: rfault must be finite and > 0 (got $r)"))
        t_off = Float64(toff[m])
        t_off >= t_on || throw(ArgumentError("scenario $m: toff = $t_off < ton = $t_on"))
        bus_h[m] = b; r_h[m] = r; ton_h[m] = t_on; toff_h[m] = t_off
    end
    vr_pos, vi_pos = _precompute_per_scenario_jac_diag!(gbl, bus_h)
    (any(iszero, Array(vr_pos)) || any(iszero, Array(vi_pos))) &&
        error("set_scenario_faults!: a fault bus has no diagonal entry in the Jacobian pattern")
    gbl.scenario_faults[] = GpuScenarioFaults(CuVector(bus_h), CuVector(r_h),
                                              CUDA.zeros(Bool, M), vr_pos, vi_pos,
                                              bus_h, r_h, ton_h, toff_h, zeros(Bool, M))
    return gbl
end

"""
    clear_scenario_faults!(gbl) -> gbl

Remove the per-scenario faults set by [`set_scenario_faults!`](@ref); the
integrators then apply `ps.dynamic.events` (shared by all scenarios) again.
"""
function clear_scenario_faults!(gbl::GpuBatchedLayout)
    gbl.scenario_faults[] = nothing
    return gbl
end

function _check_no_scenario_faults(gbl::GpuBatchedLayout, what::AbstractString)
    gbl.scenario_faults[] === nothing ||
        throw(ArgumentError("$what does not support per-scenario faults; " *
                            "call clear_scenario_faults!(gbl) or use integrate_gpu_cudss! / " *
                            "integrate_gpu_schur_cudss!"))
    return nothing
end

# Per-scenario fault state for one integration: (sf, schedule) with the
# schedule of (step, scenario, :on/:off) sorted stably by step, i.e. in the
# order `GradPower.integrate!` processes each scenario's ContingencyEvent.
# All statuses start off on the device.
function _scenario_fault_setup(gbl::GpuBatchedLayout, events, dt::Float64, what::AbstractString)
    sched = Tuple{Int,Int,Symbol}[]
    sf = gbl.scenario_faults[]
    sf === nothing && return sf, sched
    isempty(events) ||
        throw(ArgumentError("$what: per-scenario faults (set_scenario_faults!) cannot be combined " *
                            "with ps.dynamic.events; empty ps.dynamic.events or call clear_scenario_faults!"))
    for m in eachindex(sf.ton)
        isfinite(sf.ton[m]) || continue
        kon = Int(round(sf.ton[m] / dt))
        kon >= 1 || throw(ArgumentError("scenario $m: fault at t = $(sf.ton[m]) is before the " *
                                        "first step (dt = $dt); use ton >= dt"))
        push!(sched, (kon, m, :on))
        isfinite(sf.toff[m]) && push!(sched, (Int(round(sf.toff[m] / dt)), m, :off))
    end
    sort!(sched; by = x -> x[1], alg = MergeSort)
    _upload_fault_status!(sf, false)
    return sf, sched
end

function _upload_fault_status!(sf::GpuScenarioFaults, value::Union{Nothing,Bool} = nothing)
    value === nothing || fill!(sf.active_host, value)
    copyto!(sf.active, sf.active_host)
    return nothing
end

# Apply the per-scenario fault actions scheduled at step k; marks the
# scenarios concerned in `affected`. Returns (any_event, new schedule index).
function _apply_scenario_faults!(sf::GpuScenarioFaults, sched, si::Int, k::Int,
                                 affected::Vector{Bool})
    fill!(affected, false)
    any_event = false
    while si <= length(sched) && sched[si][1] == k
        _, m, action = sched[si]
        sf.active_host[m] = action === :on
        affected[m] = true
        any_event = true
        si += 1
    end
    any_event && _upload_fault_status!(sf)
    return any_event, si
end

# -----------------------------------------------------------------------
# integrate_gpu_cudss! — fully GPU-resident with cuDSS direct solve
# -----------------------------------------------------------------------

"""
    integrate_gpu_cudss!(gbl, ps, tf; dt=1/120, newton_tol=1e-10,
                         jacobian_reuse=true, predictor=true,
                         save_every=1, save_idxs=:, save_eltype=Float64) -> (tvec, trajs)

GPU-resident batched integration with cuDSS monolithic direct solve.
Zero CPU↔GPU transfers in the Newton loop.

`jacobian_reuse` and `predictor` have the meaning of `GradPower.integrate!`
(modified Newton, linear predictor). The refactorization decision is shared by
all scenarios of the batch. Set both to `false` for full Newton.

Output: `trajs[m]` holds the rows `save_idxs` of scenario `m` at the steps
`1:save_every:nsteps+1`, in `save_eltype`, as in `GradPower.integrate!`.
Only those values are kept on the device and downloaded once at the end.

Faults: the resistive `ContingencyEvent`s of `ps.dynamic.events` apply to every
scenario; alternatively [`set_scenario_faults!`](@ref) gives each scenario its
own fault (then `ps.dynamic.events` must be empty).
"""
function integrate_gpu_cudss!(
    gbl::GpuBatchedLayout,
    ps::GradPower.PowerSystem,
    tf::Float64;
    dt::Float64 = 1.0 / 120.0,
    newton_tol::Float64 = 1e-10,
    jacobian_reuse::Bool = true,
    predictor::Bool = true,
    save_every::Integer = 1,
    save_idxs = Colon(),
    save_eltype::Type{<:AbstractFloat} = Float64,
    result::Bool = false,
    scenario_ids = nothing,
)
    dyn     = ps.dynamic::GradPower.PowerSystemDynamics
    GradPower._check_gpu_events(ps, "integrate_gpu_cudss")
    L       = dyn.layout::GradPower.SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim

    nsteps, tvec = GradPower._time_grid(tf, dt)
    result_context = result ? GradPower._result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator=:backward_euler, solver=:gpu_cudss)) : nothing

    events = dyn.events
    event_schedule = Tuple{Int,Int,Symbol}[]
    for (ei, ev) in enumerate(events)
        push!(event_schedule, (Int(round(ev.ton / dt)), ei, :on))
        push!(event_schedule, (Int(round(ev.toff / dt)), ei, :off))
    end
    sort!(event_schedule, by = x -> x[1])
    # Per-scenario faults (set_scenario_faults!) replace the shared events.
    sf, sf_schedule = _scenario_fault_setup(gbl, events, dt, "integrate_gpu_cudss")
    sf_affected = zeros(Bool, M)
    sf_mask = sf === nothing ? nothing : CUDA.zeros(Bool, M, 1)

    # GPU-resident stored output (see GpuRecorder)
    backend = CUDABackend()
    rec = GpuRecorder(sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    # Modified Newton + linear predictor, as in `GradPower.integrate!`.
    reuse = GradPower.JacobianReuse(jacobian_reuse)
    zstart = jacobian_reuse ? similar(gbl.z) : nothing  # full-Newton retry start
    zprev = predictor ? similar(gbl.z) : nothing        # z_{k-1}
    have_prev = false

    try
    sched_idx = 1
    sf_idx = 1
    for k in 1:nsteps
        copyto!(gbl.zold, gbl.z)
        # Initial guess 2 z_k - z_{k-1} (not across events); zold stays z_k.
        if predictor
            have_prev && (gbl.z .= 2.0 .* gbl.zold .- zprev)
            copyto!(zprev, gbl.zold)
        end

        ok = _newton_step_cudss_gpu!(gbl, dyn, L, dt; tol = newton_tol,
                                     reuse = reuse, zstart = zstart)
        GradPower.check_newton(ok, tvec[k + 1], "GPU cuDSS time step")
        have_prev = true

        _record_gpu!(rec, gbl.z, k + 1)

        any_event = false
        while sched_idx <= length(event_schedule) && event_schedule[sched_idx][1] == k
            _, idx, action = event_schedule[sched_idx]
            if action === :on
                GradPower.activate!(events[idx])
            elseif action === :off
                GradPower.deactivate!(events[idx])
            end
            any_event = true
            sched_idx += 1
        end
        if sf !== nothing
            any_event, sf_idx = _apply_scenario_faults!(sf, sf_schedule, sf_idx, k, sf_affected)
        end

        if any_event
            GradPower._mark_result_event!(result_context, k)
            # The equations changed: the factorization is stale and the
            # trajectory is not smooth across the event.
            reuse.dt = NaN
            if sf === nothing
                have_prev = false
                copyto!(gbl.event_status, Bool[ev.status for ev in events])
            end
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_cudss_gpu!(gbl, dyn, L, 0.0; tol = newton_tol,
                                         reuse = reuse, zstart = zstart)
            GradPower.check_newton(ok, tvec[k + 1], "GPU cuDSS dt=0 event re-solve")
            # Per-scenario faults: the whole batch was re-solved (unchanged
            # scenarios move by O(newton_tol)); restart the predictor of the
            # scenarios whose fault changed (guess = z_k), keep the others'.
            if sf !== nothing && predictor && have_prev
                copyto!(sf_mask, reshape(sf_affected, M, 1))
                zprev .= ifelse.(sf_mask, gbl.z, zprev)
            end
        end
    end
    finally
        foreach(GradPower.deactivate!, events)
        sf === nothing || _upload_fault_status!(sf, false)
    end

    # Single download of the stored output at the end
    return GradPower._result_output(_recorder_output(rec, tvec), result_context;
                                    final_time=tvec[end])
end

# -----------------------------------------------------------------------
# integrate_gpu_schur_cudss! — GPU Schur + cuDSS on S
# -----------------------------------------------------------------------

"""
    integrate_gpu_schur_cudss!(gbl, ps, tf; dt=1/120, newton_tol=1e-10,
                               jacobian_reuse=true, predictor=true)

GPU-resident batched integration using Schur-complement reduction.
A_k factored via cuBLAS batched, S solved via cuDSS. `jacobian_reuse`,
`predictor` and the output options (`save_every`, `save_idxs`, `save_eltype`)
as in [`integrate_gpu_cudss!`](@ref), and so are the faults (shared
`ps.dynamic.events` or per-scenario [`set_scenario_faults!`](@ref)).

By default a Newton failure of any scenario throws a `NewtonConvergenceError`
naming the unconverged scenarios. With `failed_at` (a length-M vector) those
scenarios are dropped instead: `failed_at[m]` is set to the time of the step
scenario m failed at (NaN for the others), its state stays frozen from then on
(its stored output is meaningless), and the step is retried for the rest of
the batch, which goes on to `tf`.
"""
function integrate_gpu_schur_cudss!(
    gbl::GpuBatchedLayout,
    ps::GradPower.PowerSystem,
    tf::Float64;
    dt::Float64 = 1.0 / 120.0,
    newton_tol::Float64 = 1e-10,
    jacobian_reuse::Bool = true,
    predictor::Bool = true,
    save_every::Integer = 1,
    save_idxs = Colon(),
    save_eltype::Type{<:AbstractFloat} = Float64,
    result::Bool = false,
    scenario_ids = nothing,
    failed_at::Union{Nothing,AbstractVector{Float64}} = nothing,
)
    dyn     = ps.dynamic::GradPower.PowerSystemDynamics
    GradPower._check_gpu_events(ps, "integrate_gpu_schur_cudss")
    L       = dyn.layout::GradPower.SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim

    nsteps, tvec = GradPower._time_grid(tf, dt)
    result_context = result ? GradPower._result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator=:backward_euler, solver=:gpu_schur_cudss)) : nothing

    events = dyn.events
    event_schedule = Tuple{Int,Int,Symbol}[]
    for (ei, ev) in enumerate(events)
        push!(event_schedule, (Int(round(ev.ton / dt)), ei, :on))
        push!(event_schedule, (Int(round(ev.toff / dt)), ei, :off))
    end
    sort!(event_schedule, by = x -> x[1])
    # Per-scenario faults (set_scenario_faults!) replace the shared events.
    sf, sf_schedule = _scenario_fault_setup(gbl, events, dt, "integrate_gpu_schur_cudss")
    sf_affected = zeros(Bool, M)
    sf_mask = sf === nothing ? nothing : CUDA.zeros(Bool, M, 1)

    # GPU-resident stored output (see GpuRecorder)
    backend = CUDABackend()
    rec = GpuRecorder(sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    # Modified Newton + linear predictor, as in `GradPower.integrate!`.
    reuse = GradPower.JacobianReuse(jacobian_reuse)
    zstart = jacobian_reuse ? similar(gbl.z) : nothing  # full-Newton retry start
    zprev = predictor ? similar(gbl.z) : nothing        # z_{k-1}
    have_prev = false

    # Scenario dropping (`failed_at`): mask of the scenarios still integrated.
    if failed_at !== nothing
        length(failed_at) == M || throw(ArgumentError("failed_at must have length M = $M"))
        fill!(failed_at, NaN)
    end
    alive_h = fill(true, M)
    alive = failed_at === nothing ? nothing : CUDA.ones(Bool, M, 1)
    # One Newton solve from gbl.z (zold = z_k); on failure either throw or drop
    # the unconverged scenarios and retry the rest from z_k.
    function solve!(dt_::Float64, t::Float64, what::String)
        while true
            _newton_step_schur_cudss_gpu!(gbl, dyn, L, dt_; tol = newton_tol, reuse = reuse,
                                          zstart = zstart, alive = alive) && return nothing
            bad = _unconverged_scenarios(gbl, newton_tol)
            (failed_at === nothing || isempty(bad)) &&
                throw(GradPower.NewtonConvergenceError(t, what, bad))
            alive_h[bad] .= false
            failed_at[bad] .= t
            copyto!(alive, reshape(alive_h, M, 1))
            copyto!(gbl.z, gbl.zold)
            reuse.dt = NaN
        end
    end

    try
    sched_idx = 1
    sf_idx = 1
    for k in 1:nsteps
        copyto!(gbl.zold, gbl.z)
        # Initial guess 2 z_k - z_{k-1} (not across events); zold stays z_k.
        if predictor
            have_prev && (gbl.z .= 2.0 .* gbl.zold .- zprev)
            copyto!(zprev, gbl.zold)
        end

        solve!(dt, tvec[k + 1], "GPU Schur time step")
        have_prev = true

        _record_gpu!(rec, gbl.z, k + 1)

        any_event = false
        while sched_idx <= length(event_schedule) && event_schedule[sched_idx][1] == k
            _, idx, action = event_schedule[sched_idx]
            if action === :on
                GradPower.activate!(events[idx])
            elseif action === :off
                GradPower.deactivate!(events[idx])
            end
            any_event = true
            sched_idx += 1
        end
        if sf !== nothing
            any_event, sf_idx = _apply_scenario_faults!(sf, sf_schedule, sf_idx, k, sf_affected)
        end

        if any_event
            GradPower._mark_result_event!(result_context, k)
            # The equations changed: the factorization is stale and the
            # trajectory is not smooth across the event.
            reuse.dt = NaN
            if sf === nothing
                have_prev = false
                copyto!(gbl.event_status, Bool[ev.status for ev in events])
            end
            copyto!(gbl.zold, gbl.z)
            solve!(0.0, tvec[k + 1], "GPU Schur dt=0 event re-solve")
            # Per-scenario faults: the whole batch was re-solved (unchanged
            # scenarios move by O(newton_tol)); restart the predictor of the
            # scenarios whose fault changed (guess = z_k), keep the others'.
            if sf !== nothing && predictor && have_prev
                copyto!(sf_mask, reshape(sf_affected, M, 1))
                zprev .= ifelse.(sf_mask, gbl.z, zprev)
            end
        end
    end
    finally
        foreach(GradPower.deactivate!, events)
        sf === nothing || _upload_fault_status!(sf, false)
    end

    # Single download of the stored output at the end
    return GradPower._result_output(_recorder_output(rec, tvec), result_context;
                                    final_time=tvec[end])
end

end # module GradPowerCUDAExt
