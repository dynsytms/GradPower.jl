# Schur-complement assembly and shared-factor (Woodbury) setup on the device.

# -----------------------------------------------------------------------
# GPU Schur assembly
# -----------------------------------------------------------------------

"""
    _schur_extract_and_factor_gpu!(gbl)

Phase 1 of GPU Schur: extract A_k, B_k, C_k from J_nzval for ALL
scenarios, factor A_k, solve A_k⁻¹ B_k. All via single batched calls.
"""
function _schur_extract_and_factor_gpu!(gbl::GpuBatchedLayout)
    backend = gbl.backend

    for (g, glu) in enumerate(gbl.schur_batched_lus)
        nc = glu.n_clusters
        wk = glu.w_k

        @_gpu_phase "cluster blocks: gather" begin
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
        end

        # Factor all A_k in one batched call
        @_gpu_phase "cluster blocks: LU factor" gpu_batched_lu_factor!(glu)

        # Solve A_k⁻¹ B_k in one batched call (overwrites B_packed)
        @_gpu_phase "cluster blocks: LU solve" gpu_batched_lu_solve!(glu)
    end

    return nothing
end

"""
    _schur_assemble_S_gpu!(gbl, m)

Phase 2 of GPU Schur: for scenario `m`, assemble S = D - Σ C_k A_k⁻¹ B_k.
Assumes `_schur_extract_and_factor_gpu!` already ran.
"""
function _schur_assemble_S_gpu!(gbl::GpuBatchedLayout, m::Int)
    backend = gbl.backend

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
    backend = gbl.backend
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

# Refactor the shared P when a Newton iteration contracts the residual by
# less than this factor (same test as the CPU `JacobianReuse`).
const SHARED_P_RHO = 0.1

function _factor_shared_P_gpu!(
    gbl::GpuBatchedLayout,
    dyn::PowerSystemDynamics,
    L::SimulationLayout,
    dt::Float64,
)
    backend = gbl.backend
    S_nnz = gbl.S_nnz
    n_red = gbl.S_n

    @_gpu_phase "Jacobian" _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
    _schur_extract_and_factor_gpu!(gbl)

    @_gpu_phase "reduced matrix assembly" begin
        _schur_assemble_S_gpu!(gbl, 1)
        kernel = csc_to_csr_single_ka!(backend)
        kernel(gbl.sf_P_csr_nzval, gbl.S_nzval_gpu, gbl.csc_to_csr_perm_S;
               ndrange=length(gbl.csc_to_csr_perm_S))
        KernelAbstractions.synchronize(backend)
    end

    @_gpu_phase "sparse factorization" begin
        _tmp_x = _dzeros(backend, Float64, n_red)
        _tmp_b = _dzeros(backend, Float64, n_red)
        ds_execute!("factorization", gbl.sf_P_solver, _tmp_x, _tmp_b; asynchronous=false)
    end
    gbl.sf_P_factored[] = true
    return nothing
end

function _precompute_woodbury_gpu!(
    gbl::GpuBatchedLayout,
    fault_bus::Int,
    rfault::Float64,
)
    backend = gbl.backend
    n_red = gbl.S_n
    net_ptr = gbl.diff_dim + gbl.alg_dim
    vr_g = net_ptr + 2 * (fault_bus - 1) + 1
    vi_g = vr_g + 1
    vr_l = gbl.g2r_cpu[vr_g]
    vi_l = gbl.g2r_cpu[vi_g]

    rhs_h = zeros(Float64, n_red, 2)
    rhs_h[vr_l, 1] = 1.0
    rhs_h[vi_l, 2] = 1.0
    rhs = _to_device(backend, rhs_h)
    W_gpu = _dzeros(backend, Float64, n_red, 2)
    ds_execute!("solve", gbl.sf_P_solver, W_gpu, rhs; asynchronous=false)

    W_cpu = Array(W_gpu)
    H = [-rfault + W_cpu[vr_l, 1]  W_cpu[vr_l, 2];
          W_cpu[vi_l, 1]           -rfault + W_cpu[vi_l, 2]]
    H_inv_cpu = inv(H)

    copyto!(gbl.sf_W, W_gpu)
    copyto!(gbl.sf_H_inv, H_inv_cpu)
    # Store reduced indices (struct is immutable, but these are used via the Ref pattern)
    # We pass them as kernel arguments instead
    return (vr_l, vi_l)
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
    backend = gbl.backend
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

    rhs_gpu = _to_device(backend, rhs_cpu)
    W_gpu = _dzeros(backend, Float64, n_red, 2 * M)
    ds_execute!("solve", gbl.sf_P_solver, W_gpu, rhs_gpu; asynchronous=false)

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
    copyto!(gbl.sf_H_inv_multi, H_inv_cpu)
    copyto!(gbl.sf_fault_vr_l_gpu, vr_ls)
    copyto!(gbl.sf_fault_vi_l_gpu, vi_ls)
    copyto!(gbl.sf_fault_bus_gpu, fault_buses)
    copyto!(gbl.sf_fault_rfault_gpu, rfaults)

    return nothing
end

"""
    _precompute_per_scenario_jac_diag!(gbl, fault_buses)

For each scenario, find the J_nzval position of the Jacobian diagonal entries
at the fault bus (vr,vr) and (vi,vi). Needed for `events_jac_per_scenario_ka!`.
"""
function _precompute_per_scenario_jac_diag!(gbl::GpuBatchedLayout, fault_buses::Vector{Int})
    backend = gbl.backend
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
    return _to_device(backend, vr_pos), _to_device(backend, vi_pos)
end
