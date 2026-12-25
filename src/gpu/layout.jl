# Batched layout of the GPU integrators: state, Jacobian and Schur index maps and
# sparse direct solvers, all on one KernelAbstractions backend.

# -----------------------------------------------------------------------
# CuDSSPreconditioner (D2)
# -----------------------------------------------------------------------

"""
    CuDSSPreconditioner(Y_csc; backend = _default_gpu_backend(), linear_solver = ...)

Device-resident sparse LU preconditioner on the KernelAbstractions `backend`.
The factorization comes from the sparse direct solver selected by
`linear_solver` (`CUDSSBackend()` or `SparseDirectSolverBackend()`); the name
is kept for backward compatibility.
Satisfies `LinearAlgebra.ldiv!(y, P, x)` for Krylov.jl compatibility.
"""
struct CuDSSPreconditioner
    solver::Any
    Y_csr::DeviceCSR
end

function CuDSSPreconditioner(Y_csc::SparseMatrixCSC{Float64, Int};
                             backend::KernelAbstractions.Backend = _default_gpu_backend(),
                             linear_solver::AbstractDirectSolverBackend =
                                 _default_linear_solver(backend, 1))
    Y_csr = _csc_to_device_csr(backend, Y_csc)
    solver = ds_solver(linear_solver, Y_csr.rowPtr, Y_csr.colVal, Y_csr.nzVal, "G", 'F')
    x_d = _dzeros(backend, Float64, size(Y_csc, 1))
    b_d = _dzeros(backend, Float64, size(Y_csc, 1))
    ds_execute!("analysis", solver, x_d, b_d)
    ds_execute!("factorization", solver, x_d, b_d)
    return CuDSSPreconditioner(solver, Y_csr)
end

function LinearAlgebra.ldiv!(y::AbstractVector{Float64}, P::CuDSSPreconditioner, x::AbstractVector{Float64})
    copyto!(y, x)
    ds_execute!("solve", P.solver, y, x)
    return y
end

"""
    refresh_cudss_preconditioner!(P::CuDSSPreconditioner, Y_csc::SparseMatrixCSC)

Re-do numeric factorization after topology change (ybus_real modified).
Symbolic factorization survives because TripLineEvent only modifies
existing nonzero entries: `Y_csc` must have the sparsity pattern the
preconditioner was built with. The new values overwrite `P.Y_csr.nzVal`.
"""
function refresh_cudss_preconditioner!(P::CuDSSPreconditioner, Y_csc::SparseMatrixCSC{Float64, Int})
    Y_csr = P.Y_csr
    backend = KernelAbstractions.get_backend(Y_csr.nzVal)
    _, _, nzval = _csr_host_arrays(Y_csc)
    (size(Y_csc) == size(Y_csr) && length(nzval) == nnz(Y_csr)) ||
        throw(DimensionMismatch("refresh_cudss_preconditioner!: the matrix does not have the sparsity pattern of the preconditioner"))
    copyto!(Y_csr.nzVal, nzval)
    ds_update!(P.solver, Y_csr.rowPtr, Y_csr.colVal, Y_csr.nzVal)
    x_d = _dzeros(backend, Float64, size(Y_csc, 1))
    b_d = _dzeros(backend, Float64, size(Y_csc, 1))
    ds_execute!("factorization", P.solver, x_d, b_d)
    return nothing
end

# cuDSS 0.8 uniform batches have a performance cliff: on the ACTIVSg2000 J
# pattern a batch of 15 refactors in 4.9 ms and solves in 0.6 ms, a batch of
# 16 takes 44 ms and 23 ms (ACTIVSg70k: 83 -> 1249 ms). With CUDSSBackend a
# batch of M systems is therefore split into consecutive chunks of at most
# `MAX_UBATCH` systems, each with its own solver on contiguous column views of
# the shared buffers. SparseDirectSolver.jl has no such cliff and is faster as
# one batch (ACTIVSg2000, M = 64: 28 ms one batch vs 55 ms chunked).
const MAX_UBATCH = 15

_ubatch_chunk(::CUDSSBackend, M::Int) = MAX_UBATCH

_ubatch_chunk(::AbstractDirectSolverBackend, M::Int) = max(M, 1)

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
function _chunked_batch_solver(ds, rowptr, colval, nzval_b::AbstractMatrix, sol_buf::AbstractMatrix,
                               rhs_buf::AbstractMatrix; chunk::Int = _ubatch_chunk(ds, size(nzval_b, 2)))
    n = size(sol_buf, 1); M = size(nzval_b, 2)
    cs = ChunkedBatchSolver(Any[], Any[], Any[], Ref(false))
    for r in (lo:min(lo + chunk - 1, M) for lo in 1:chunk:M)
        nb = length(r)
        solver = ds_solver(ds, rowptr, colval, view(nzval_b, :, r), "G", 'F')
        nb > 1 && ds_set!(solver, "ubatch_size", nb)
        sol = ds_matrix(ds, Float64, n; nbatch = nb)
        ds_update!(sol, view(sol_buf, :, r))
        rhs = ds_matrix(ds, Float64, n; nbatch = nb)
        ds_update!(rhs, view(rhs_buf, :, r))
        ds_execute!("analysis", solver, sol, rhs)
        push!(cs.solvers, solver); push!(cs.sol, sol); push!(cs.rhs, rhs)
    end
    return cs
end

function _execute_chunks!(phase::String, cs::ChunkedBatchSolver)
    for (solver, sol, rhs) in zip(cs.solvers, cs.sol, cs.rhs)
        ds_execute!(phase, solver, sol, rhs; asynchronous = false)
    end
    phase == "factorization" && (cs.factored[] = true)
    return nothing
end

# Numeric factorization of the current values: the full factorization the
# first time, refactorization (same pattern, analysis reused) afterwards.
_factor_chunks!(cs::ChunkedBatchSolver) =
    _execute_chunks!(cs.factored[] ? "refactorization" : "factorization", cs)

# -----------------------------------------------------------------------
# GPU BatchedLayout (D1)
# -----------------------------------------------------------------------

"""
    GpuBatchedLayout

Device-resident version of BatchedLayout: the state, Jacobian values, sparsity
patterns, device tables and solver buffers are arrays of the KernelAbstractions
backend `backend` (CuArray, oneArray, or Array for the CPU backend).
"""
struct GpuBatchedLayout{B<:KernelAbstractions.Backend, VF, MF, AF3, VI, VI32, MI32, VI8, VB}
    backend::B
    M::Int
    sys_dim::Int
    diff_dim::Int
    alg_dim::Int
    nbus::Int
    z::MF
    p::MF
    u::MF
    f::MF
    zold::MF
    inj::MF
    J_nzval::MF
    # Shared sparsity (on GPU for kernel access)
    J_colptr::VI
    J_rowval::VI
    # Admittance matrix (sparse on GPU)
    ybus_csr::DeviceCSR{VI32,VF}
    # Pre-allocated buffers for Ybus SpMV (avoid per-iteration GPU allocs)
    v_buf::VF
    fv_buf::VF
    # CPU-side ybus for host-side operations
    ybus_cpu::SparseMatrixCSC{Float64, Int}
    # Injection metadata
    inj_meta_bus_map::VI32
    inj_meta_n_genrou::Int
    inj_meta_n_zipload::Int
    inj_meta_n_static_gen::Int
    inj_meta_n_total::Int
    # uvec_idx on GPU
    uvec_idx::VI
    # Diff indices on GPU (for backward Euler)
    diff_indices::Union{Nothing, VI}
    is_diff::Union{Nothing, VB}
    # Per-bus injection index (CSR-style on GPU) for deterministic reduce
    bus_inj_start::VI32
    bus_inj_list::VI32
    # GPU copies of SoA device table arrays for KA kernel dispatch
    gpu_genrou::GpuGenrouArrays{VI32,MI32,VB}
    gpu_zipload::GpuZIPLoadArrays{VI32,MI32,VB}
    gpu_static_gen::GpuStaticGenArrays{VI32,MI32,VI8,VB}
    # Controller GPU arrays (phase 14c D1)
    gpu_ieesgo::GpuIEESGOArrays{VI32,MI32,VB}
    gpu_tgov1::GpuTGOV1Arrays{VI32,MI32,VB}
    gpu_sexs::GpuSEXSArrays{VI32,MI32,VB}
    gpu_esdc1a::GpuESDC1AArrays{VI32,MI32,VB}
    gpu_ieeest::GpuIEEESTArrays{VI32,MI32,VB}
    # GPU event arrays (phase 14c — avoid per-step allocation)
    event_bus::VI
    event_rfault::VF
    event_status::VB
    # Ybus→J_nzval index map for GPU Jacobian (phase 14c D2)
    ybus_to_jnz::VI32
    ybus_nzval_cpu::Vector{Float64}
    # Event Jacobian: nzval positions for bus diagonal (vr,vr) and (vi,vi)
    event_jac_diag_pos::VI32   # length 2*n_events: [vr_pos_1, vi_pos_1, ...]
    # Ybus CSC arrays on GPU for batched SpMV kernel (phase 14c D6)
    ybus_colptr_gpu::VI
    ybus_rowval_gpu::VI
    ybus_nzval_gpu::VF
    ybus_ncols::Int
    # Schur workspace data on GPU (phase 14c D3)
    # Precomputed nzval→S index maps
    reduced_idx_gpu::Union{Nothing, VI}
    g2r_gpu::Union{Nothing, VI}
    J_to_S_row::Union{Nothing, VI32}
    J_to_S_col::Union{Nothing, VI32}
    J_to_S_nzpos::Union{Nothing, VI32}
    J_nz_count_for_S::Int
    # GPU Schur complement S storage
    S_nzval_gpu::Union{Nothing, VF}
    S_colptr_gpu::Union{Nothing, VI32}
    S_rowval_gpu::Union{Nothing, VI32}
    S_n::Int  # n_red
    S_nnz::Int
    # Per-cluster GPU index maps for A_k/B_k/C_k extraction
    cluster_A_jnz::Union{Nothing, VI32}  # flat: all A_k nzval indices
    cluster_A_local::Union{Nothing, VI32} # flat: local positions in A_packed
    cluster_B_jnz::Union{Nothing, VI32}
    cluster_B_local::Union{Nothing, VI32}
    cluster_C_jnz::Union{Nothing, VI32}
    cluster_C_local::Union{Nothing, VI32}
    cluster_D_S_nzpos::Union{Nothing, VI32} # where D_k subtracts in S
    n_A_entries::Int
    n_B_entries::Int
    n_C_entries::Int
    n_D_entries::Int
    # Schur batched LU per w_k-group and metadata for GPU Schur solver
    schur_batched_lus::Vector{GpuBatchedLU{AF3,MI32,VI32}}
    schur_nt_groups::Vector{Vector{Int}}      # nt_groups from SchurWorkspace
    schur_group_A_offsets::Vector{Int}         # start/end in flat A_jnz for each group
    schur_group_B_offsets::Vector{Int}
    schur_group_C_offsets::Vector{Int}
    schur_group_D_offsets::Vector{Int}         # 4 entries per cluster, sequential
    schur_cluster_bus_reduced::Vector{Vector{Tuple{Int,Int}}} # (vr_l, vi_l) per cluster per group
    schur_cluster_w_start::Vector{Vector{Int}} # w_start per cluster per group
    # Direct solver for the reduced Schur system S
    cudss_S_solver::Any
    cudss_S_csr::Union{Nothing, DeviceCSR{VI32,VF}}
    csc_to_csr_perm_S::Union{Nothing, VI32}
    cudss_S_rhs::Union{Nothing, VF}
    cudss_S_sol::Union{Nothing, VF}
    # Scratch buffers for GPU Schur Newton
    schur_fwk_packed::Vector{AF3}     # wk × 1 × (nc*M) per group, for batched A⁻¹ f_wk solve
    schur_dz_gpu::Union{Nothing, VF}   # sys_dim buffer for dz
    schur_S_csc_buf::Union{Nothing, VF} # S_nnz buffer for CSC→CSR
    # Batched S assembly + RHS buffers (Step 2)
    S_nzval_batched::MF                 # (S_nnz, M) — batched S nzvals
    schur_rhs_batched::MF               # (n_red, M) — batched reduced RHS
    # Batched cuDSS for reduced system S (Step 3)
    S_csr_nzval_batched::MF             # (S_nnz_csr, M) — CSR values for batched S
    cudss_S_solver_batched::ChunkedBatchSolver         # S_sol_buf ← S⁻¹ schur_rhs_batched
    S_sol_buf::MF                       # (n_red, M) — solution buffer
    # GPU copies of per-cluster metadata for fused kernels
    schur_w_start_gpu::Vector{VI}           # per group: w_start for each cluster
    schur_vr_l_gpu::Vector{VI}              # per group: reduced vr index
    schur_vi_l_gpu::Vector{VI}              # per group: reduced vi index
    # Shared-factor Schur solver (one P factorization, multi-RHS solve)
    sf_P_solver::Any
    sf_P_csr_nzval::Union{Nothing, VF}        # P's CSR nzval
    sf_P_rhs::Union{Nothing, MF}              # (n_red, M) multi-RHS
    sf_P_sol::Union{Nothing, MF}              # (n_red, M) solution
    sf_P_factored::Base.RefValue{Bool}
    # Woodbury rank-2 correction for bus faults
    sf_W::Union{Nothing, MF}                  # (n_red, 2) — P⁻¹ U
    sf_H_inv::Union{Nothing, MF}              # (2, 2)
    sf_woodbury_s::Union{Nothing, MF}         # (2, M) scratch
    sf_fault_vr_l::Int
    sf_fault_vi_l::Int
    sf_woodbury_active::Base.RefValue{Bool}
    # Per-scenario Woodbury (Phase 4 — different fault per scenario)
    sf_W_multi::Union{Nothing, MF}            # (n_red, 2*M) — P⁻¹ U per scenario
    sf_H_inv_multi::Union{Nothing, AF3}      # (2, 2, M)
    sf_fault_vr_l_gpu::Union{Nothing, VI}         # (M,) reduced vr index per scenario
    sf_fault_vi_l_gpu::Union{Nothing, VI}         # (M,) reduced vi index per scenario
    sf_fault_bus_gpu::Union{Nothing, VI}           # (M,) fault bus per scenario
    sf_fault_rfault_gpu::Union{Nothing, VF}    # (M,) fault impedance per scenario
    sf_fault_active_gpu::Union{Nothing, VB}       # (M,) per-scenario fault status
    # CPU copy of global-to-reduced mapping (for Woodbury precomputation)
    g2r_cpu::Vector{Int}
    # cuDSS monolithic direct solver (phase 14c) — single scenario (legacy)
    cudss_solver::Any
    cudss_csr::Union{Nothing, DeviceCSR{VI32,VF}}  # persistent CSR shell
    csc_to_csr_perm::Union{Nothing, VI32}              # nzval reorder map
    cudss_rhs::Union{Nothing, VF}                  # reusable RHS buffer
    cudss_sol::Union{Nothing, VF}                  # reusable solution buffer
    # cuDSS uniform batched solver — all M scenarios in one call
    csr_nzval_batched::MF         # (nnz_csr, M)
    cudss_solver_batched::ChunkedBatchSolver      # sol_buf ← J⁻¹ rhs_buf
    sol_buf::MF                    # (sys_dim, M)
    rhs_buf::MF                    # (sys_dim, M)
    # Sparse direct solver backend behind all solver fields above
    linear_solver::AbstractDirectSolverBackend
end

"""
    GpuBatchedLayout(dp, ps, M; backend = _default_gpu_backend(), linear_solver = nothing)

Construct a batched layout of `M` scenarios on the KernelAbstractions `backend`
(default: the loaded GPU package, CUDA.jl or oneAPI.jl). Initialization runs on
the host, then the arrays are copied to the device. `linear_solver` is the
sparse direct solver; `nothing` selects SparseDirectSolver.jl, or on CUDA the
batch-size dependent choice of [`default_gpu_backend`](@ref).
"""
function GpuBatchedLayout(dp::DynamicProblem, ps::PowerSystem, M::Int;
                          backend::KernelAbstractions.Backend = _default_gpu_backend(),
                          linear_solver::Union{Nothing,AbstractDirectSolverBackend} = nothing)
    ds = linear_solver === nothing ? _default_linear_solver(backend, M) : linear_solver
    # Build CPU layout first (reuses existing code)
    bl_cpu = BatchedLayout(dp, ps, M)

    dyn = ps.dynamic::PowerSystemDynamics
    L = dyn.layout::SimulationLayout

    # Transfer to the device
    z    = _to_device(backend, bl_cpu.z)
    p    = _to_device(backend, bl_cpu.p)
    u    = _to_device(backend, bl_cpu.u)
    f    = _dzeros(backend, Float64, M, bl_cpu.sys_dim)
    zold = _to_device(backend, bl_cpu.z)
    inj  = _dzeros(backend, Float64, M, 2 * bl_cpu.inj_meta.n_total)
    J_nzval = _dzeros(backend, Float64, M, length(bl_cpu.J_rowval))
    J_colptr = _to_device(backend, bl_cpu.J_colptr)
    J_rowval = _to_device(backend, bl_cpu.J_rowval)

    # Admittance matrix on GPU (CSR for the batched SpMV kernel)
    ybus_csr = _csc_to_device_csr(backend, bl_cpu.ybus)
    nv = 2 * length(ps.buses)
    v_buf  = _dzeros(backend, Float64, max(nv, 1))
    fv_buf = _dzeros(backend, Float64, max(nv, 1))
    ybus_cpu = bl_cpu.ybus

    # Injection metadata
    bus_map_gpu = _to_device(backend, bl_cpu.inj_meta.bus_map)
    uvec_idx_gpu = _to_device(backend, bl_cpu.uvec_idx)

    # Diff indices
    di = dyn.diff_indices
    di_gpu = di !== nothing ? _to_device(backend, di) : nothing
    isd = dyn.is_diff
    isd_gpu = isd !== nothing ? _to_device(backend, Bool.(isd)) : nothing

    # GPU copies of SoA table arrays for KA kernels
    gpu_genrou = GpuGenrouArrays(backend, L.genrou)
    gpu_zipload = GpuZIPLoadArrays(backend, L.zipload)
    gpu_static_gen = GpuStaticGenArrays(backend, L.static_gen)

    # Controller GPU arrays (phase 14c D1)
    gpu_ieesgo = GpuIEESGOArrays(backend, L.ieesgo)
    gpu_tgov1  = GpuTGOV1Arrays(backend, L.tgov1)
    gpu_sexs   = GpuSEXSArrays(backend, L.sexs)
    gpu_esdc1a = GpuESDC1AArrays(backend, L.esdc1a)
    gpu_ieeest = GpuIEEESTArrays(backend, L.ieeest)

    # Per-bus injection index for deterministic GPU reduce
    bis_cpu, bil_cpu = build_bus_injection_index(bl_cpu.inj_meta.bus_map, bl_cpu.nbus)
    bus_inj_start_gpu = _to_device(backend, bis_cpu)
    bus_inj_list_gpu  = _to_device(backend, bil_cpu)

    # Pre-allocated event arrays on GPU (avoid per-step allocation)
    events = dyn.events
    event_bus = _to_device(backend, Int64[ev.bus for ev in events])
    event_rfault = _to_device(backend, Float64[ev.rfault for ev in events])
    event_status = _to_device(backend, Bool[ev.status for ev in events])

    # Ybus→J_nzval index map (phase 14c D2)
    ybus_cpu_mat = bl_cpu.ybus
    net_ptr_cpu = bl_cpu.diff_dim + dyn.alg_dim
    J_colptr_cpu = bl_cpu.J_colptr
    J_rowval_cpu = bl_cpu.J_rowval
    # BatchedLayout(...) ran preallocate_jacobian, which filled net_jac_pos
    # for this exact J pattern.
    ybus_to_jnz_gpu = _to_device(backend, L.net_jac_pos)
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
    event_jac_diag_pos_gpu = _to_device(backend, event_jac_diag_pos_cpu)

    # Ybus CSC arrays on GPU for batched SpMV kernel (phase 14c D6)
    ybus_colptr_g = _to_device(backend, ybus_cpu_mat.colptr)
    ybus_rowval_g = _to_device(backend, ybus_cpu_mat.rowval)
    ybus_nzval_g  = _to_device(backend, nonzeros(ybus_cpu_mat))
    ybus_ncols_v  = size(ybus_cpu_mat, 2)

    # --- Schur index maps (precomputed on CPU, uploaded to GPU) ---
    ct = dyn.clusters::ClusterTable
    net_ptr_v = dyn.diff_dim + dyn.alg_dim
    sys_dim_v = bl_cpu.sys_dim
    sw_tmp = SchurWorkspace(ps)

    reduced_idx_g = _to_device(backend, sw_tmp.reduced_idx)
    g2r_g = _to_device(backend, sw_tmp.global_to_reduced)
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
    J_to_S_nzpos_g = _to_device(backend, J_to_S_snz)
    J_to_S_jnz_g   = _to_device(backend, J_to_S_jnz)
    # Reuse J_to_S_row/col fields for jnz/snz pair arrays
    J_to_S_row_g = J_to_S_jnz_g    # J nzval indices
    J_to_S_col_g = J_to_S_nzpos_g  # S nzval indices
    J_nz_count_for_S_v = length(J_to_S_jnz)

    S_nzval_g = _to_device(backend, zeros(Float64, nnz(sw_tmp.S)))
    S_colptr_g = _to_device(backend, Int32.(sw_tmp.S.colptr))
    S_rowval_g = _to_device(backend, Int32.(rowvals(sw_tmp.S)))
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

    cluster_A_jnz_g   = _to_device(backend, A_jnz_list)
    cluster_A_local_g  = _to_device(backend, A_local_list)
    cluster_B_jnz_g   = _to_device(backend, B_jnz_list)
    cluster_B_local_g  = _to_device(backend, B_local_list)
    cluster_C_jnz_g   = _to_device(backend, C_jnz_list)
    cluster_C_local_g  = _to_device(backend, C_local_list)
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
    cluster_D_S_nzpos_g = _to_device(backend, D_S_nzpos_list)
    n_D_entries_v = length(D_S_nzpos_list)

    # Build GpuBatchedLU instances for each w_k-group
    schur_batched_lus_v = typeof(GpuBatchedLU(backend, 1, 0, M))[]
    schur_group_D_offsets_v = [0]
    schur_cluster_bus_reduced_v = Vector{Tuple{Int,Int}}[]
    schur_cluster_w_start_v = Vector{Int}[]
    for (g, group) in enumerate(nt_groups)
        nc = length(group)
        wk = ct.clusters[group[1]].w_size
        glu = GpuBatchedLU(backend, wk, nc, M; bus = [ct.clusters[ci].bus for ci in group])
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
    csc_to_csr_perm_S_v = _to_device(backend, Int32.(S_perm_csr.nzval))

    S_csc_ones = SparseMatrixCSC(n_red, n_red,
                                  copy(sw_tmp.S.colptr), copy(rowvals(sw_tmp.S)),
                                  ones(Float64, S_nnz_val))
    cudss_S_csr_v = _csc_to_device_csr(backend, S_csc_ones)
    cudss_S_solver_v = ds_solver(ds, cudss_S_csr_v.rowPtr, cudss_S_csr_v.colVal,
                                            cudss_S_csr_v.nzVal, "G", 'F')
    _tmp_sx = _dzeros(backend, Float64, n_red)
    _tmp_sb = _dzeros(backend, Float64, n_red)
    ds_execute!("analysis", cudss_S_solver_v, _tmp_sx, _tmp_sb)
    cudss_S_rhs_v = _dzeros(backend, Float64, n_red)
    cudss_S_sol_v = _dzeros(backend, Float64, n_red)

    # Scratch buffers for GPU Schur Newton
    schur_fwk_packed_v = typeof(_dzeros(backend, Float64, 0, 0, 0))[]
    for (g, glu) in enumerate(schur_batched_lus_v)
        wk = glu.w_k; nc = glu.n_clusters
        push!(schur_fwk_packed_v, _dzeros(backend, Float64, wk, 1, nc * M))
    end
    schur_dz_gpu_v = _dzeros(backend, Float64, sys_dim_v)
    schur_S_csc_buf_v = _dzeros(backend, Float64, S_nnz_val)

    # Batched S assembly + RHS buffers (Step 2)
    S_nzval_batched_v = _dzeros(backend, Float64, S_nnz_val, M)
    schur_rhs_batched_v = _dzeros(backend, Float64, n_red, M)

    # Batched cuDSS for reduced system S (Step 3)
    S_nnz_csr = length(csc_to_csr_perm_S_v)
    S_csr_nzval_batched_v = _dzeros(backend, Float64, S_nnz_csr, M)
    S_sol_buf_v = _dzeros(backend, Float64, n_red, M)
    solver_S_b = _chunked_batch_solver(ds, cudss_S_csr_v.rowPtr, cudss_S_csr_v.colVal,
                                       S_csr_nzval_batched_v, S_sol_buf_v, schur_rhs_batched_v)

    # GPU copies of per-cluster metadata for fused kernels
    VI = typeof(_to_device(backend, Int[]))
    schur_w_start_gpu_v = VI[]
    schur_vr_l_gpu_v = VI[]
    schur_vi_l_gpu_v = VI[]
    for (g, bus_red) in enumerate(schur_cluster_bus_reduced_v)
        push!(schur_w_start_gpu_v, _to_device(backend, schur_cluster_w_start_v[g]))
        push!(schur_vr_l_gpu_v, _to_device(backend, [br[1] for br in bus_red]))
        push!(schur_vi_l_gpu_v, _to_device(backend, [br[2] for br in bus_red]))
    end

    # --- Shared-factor Schur solver setup ---
    sf_P_csr_nzval_v = _dzeros(backend, Float64, S_nnz_csr)
    sf_P_solver_v = ds_solver(ds, cudss_S_csr_v.rowPtr, cudss_S_csr_v.colVal,
                                         sf_P_csr_nzval_v, "G", 'F')
    ds_execute!("analysis", sf_P_solver_v, _tmp_sx, _tmp_sb)
    sf_P_rhs_v = _dzeros(backend, Float64, n_red, M)
    sf_P_sol_v = _dzeros(backend, Float64, n_red, M)
    sf_W_v = _dzeros(backend, Float64, n_red, 2)
    sf_H_inv_v = _dzeros(backend, Float64, 2, 2)
    sf_woodbury_s_v = _dzeros(backend, Float64, 2, M)
    # Per-scenario Woodbury (Phase 4)
    sf_W_multi_v = _dzeros(backend, Float64, n_red, 2 * M)
    sf_H_inv_multi_v = _dzeros(backend, Float64, 2, 2, M)
    sf_fault_vr_l_gpu_v = _dzeros(backend, Int, M)
    sf_fault_vi_l_gpu_v = _dzeros(backend, Int, M)
    sf_fault_bus_gpu_v = _dzeros(backend, Int, M)
    sf_fault_rfault_gpu_v = _dzeros(backend, Float64, M)
    sf_fault_active_gpu_v = _dzeros(backend, Bool, M)
    g2r_cpu_v = copy(sw_tmp.global_to_reduced)

    # --- cuDSS monolithic direct solver setup ---
    # Build CSC→CSR nzval permutation (computed once, fixed sparsity)
    nnz_J = length(bl_cpu.J_rowval)
    J_csc_idx = SparseMatrixCSC(bl_cpu.sys_dim, bl_cpu.sys_dim,
                                 copy(bl_cpu.J_colptr), copy(bl_cpu.J_rowval),
                                 collect(Float64, 1:nnz_J))
    J_csr_idx = copy(J_csc_idx')  # CSC of transpose = CSR layout
    csc_to_csr_perm = _to_device(backend, Int32.(J_csr_idx.nzval))

    # Build persistent device CSR with dummy values for symbolic analysis
    J_csc_ones = SparseMatrixCSC(bl_cpu.sys_dim, bl_cpu.sys_dim,
                                  copy(bl_cpu.J_colptr), copy(bl_cpu.J_rowval),
                                  ones(Float64, nnz_J))
    cudss_csr = _csc_to_device_csr(backend, J_csc_ones)

    # Create solver and perform symbolic analysis (once)
    cudss_solver = ds_solver(ds, cudss_csr.rowPtr, cudss_csr.colVal, cudss_csr.nzVal, "G", 'F')
    _tmp_x = _dzeros(backend, Float64, bl_cpu.sys_dim)
    _tmp_b = _dzeros(backend, Float64, bl_cpu.sys_dim)
    ds_execute!("analysis", cudss_solver, _tmp_x, _tmp_b)

    cudss_rhs = _dzeros(backend, Float64, bl_cpu.sys_dim)
    cudss_sol = _dzeros(backend, Float64, bl_cpu.sys_dim)

    # --- cuDSS uniform batched solver setup ---
    nnz_csr = length(csc_to_csr_perm)
    csr_nzval_batched = _dzeros(backend, Float64, nnz_csr, M)

    rhs_buf = _dzeros(backend, Float64, bl_cpu.sys_dim, M)
    sol_buf = _dzeros(backend, Float64, bl_cpu.sys_dim, M)
    solver_batched = _chunked_batch_solver(ds, cudss_csr.rowPtr, cudss_csr.colVal,
                                           csr_nzval_batched, sol_buf, rhs_buf)

    return GpuBatchedLayout(backend, M, bl_cpu.sys_dim, bl_cpu.diff_dim, bl_cpu.alg_dim,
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
                             gpu_ieesgo, gpu_tgov1, gpu_sexs, gpu_esdc1a, gpu_ieeest,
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
                             sol_buf, rhs_buf, ds)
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

# -----------------------------------------------------------------------
# GPU Schur complement operator (D4) — matrix-free
#
# Computes S·x = D·x − Σ_k C_k A_k⁻¹ B_k·x without assembling S.
# D is the reduced subblock of J (voltage + trivial rows/cols).
# Cluster elimination uses the batched dense LU (GpuBatchedLU).
# -----------------------------------------------------------------------

"""
    GpuSchurOperator

Device-resident matrix-free Schur complement operator.
Implements size, eltype, mul! for Krylov.jl compatibility.

D·x uses a KernelAbstractions CSR SpMV. A_k⁻¹ uses pre-factored GpuBatchedLU.
B_k and C_k are stored on CPU (small, 2×w_k) and applied in a
host-side loop per cluster group.
"""
struct GpuSchurOperator{C<:DeviceCSR, L<:GpuBatchedLU}
    n_red::Int
    D_gpu::C
    batched_lus::Vector{L}
    B_cpu::Vector{Vector{Matrix{Float64}}}
    C_cpu::Vector{Vector{Matrix{Float64}}}
    group_bus_reduced::Vector{Vector{Tuple{Int,Int}}}
end

Base.size(op::GpuSchurOperator) = (op.n_red, op.n_red)
Base.eltype(::GpuSchurOperator) = Float64

"""
    GpuSchurOperator(sw, J, ct, net_ptr; backend = _default_gpu_backend())

Construct from an assembled SchurWorkspace and the Jacobian J.
Re-extracts A_k/B_k/C_k from J (assemble_schur! overwrites A_k_bufs
with LU factors). Recovers D = S + Σ D_k and copies it to `backend`.
"""
function GpuSchurOperator(sw::SchurWorkspace, J::SparseMatrixCSC,
                          ct::ClusterTable, net_ptr::Int;
                          backend::KernelAbstractions.Backend = _default_gpu_backend())
    n_red = length(sw.reduced_idx)
    g2r = sw.global_to_reduced

    # D = S + Σ D_k  (undo the Schur elimination to recover D)
    D_cpu = copy(sw.S)
    for (g, group) in enumerate(sw.nt_groups), (ki, ci) in enumerate(group)
        cl = ct.clusters[ci]
        vr_l = g2r[net_ptr + 2*(cl.bus - 1) + 1]
        vi_l = g2r[net_ptr + 2*(cl.bus - 1) + 2]
        _subtract_2x2_from_sparse!(D_cpu, vr_l, vi_l, -sw.D_k_bufs[g][ki])
    end

    ng = length(sw.nt_groups)
    batched_lus = Vector{typeof(GpuBatchedLU(backend, 1, 0, 1))}(undef, ng)
    B_all = Vector{Vector{Matrix{Float64}}}(undef, ng)
    C_all = Vector{Vector{Matrix{Float64}}}(undef, ng)
    bus_all = Vector{Vector{Tuple{Int,Int}}}(undef, ng)

    for g in 1:ng
        group = sw.nt_groups[g]
        nc = length(group)
        wk = ct.clusters[group[1]].w_size
        glu = GpuBatchedLU(backend, wk, nc, 1)
        A_pk = zeros(Float64, wk, wk, nc)
        Bv = Vector{Matrix{Float64}}(undef, nc)
        Cv = Vector{Matrix{Float64}}(undef, nc)
        bv = Vector{Tuple{Int,Int}}(undef, nc)
        for (ki, ci) in enumerate(group)
            cl = ct.clusters[ci]
            A_buf = zeros(wk, wk); B_buf = zeros(wk, 2); C_buf = zeros(2, wk)
            extract_Ak!(A_buf, J, cl)
            extract_Bk_Ck!(B_buf, C_buf, J, cl, net_ptr)
            A_pk[:,:,ki] .= A_buf; Bv[ki] = B_buf; Cv[ki] = C_buf
            bv[ki] = (g2r[net_ptr + 2*(cl.bus-1) + 1], g2r[net_ptr + 2*(cl.bus-1) + 2])
        end
        copyto!(glu.A_packed, A_pk)
        gpu_batched_lu_factor!(glu)
        batched_lus[g] = glu; B_all[g] = Bv; C_all[g] = Cv; bus_all[g] = bv
    end

    return GpuSchurOperator(n_red, _csc_to_device_csr(backend, D_cpu),
                            batched_lus, B_all, C_all, bus_all)
end

# y = S x for device vectors of the operator's backend
function _schur_operator_mul!(y, op::GpuSchurOperator, x)
    # 1. y = D * x
    csr_mv!(y, op.D_gpu, x)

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
        copyto!(glu.B_packed, rhs)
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
    copyto!(y, y_h)
    return y
end

# Vectors that are not device vectors of the operator's backend (host arrays,
# views) are copied to the device and back, for Krylov.jl compatibility.
function LinearAlgebra.mul!(y::AbstractVector, op::GpuSchurOperator, x::AbstractVector)
    VT = typeof(op.D_gpu.nzVal)
    backend = KernelAbstractions.get_backend(op.D_gpu.nzVal)
    x_d = x isa VT ? x : _to_device(backend, collect(Float64, x))
    y_d = y isa VT ? y : _dzeros(backend, Float64, op.n_red)
    _schur_operator_mul!(y_d, op, x_d)
    y isa VT || copyto!(y, Array(y_d))
    return y
end
