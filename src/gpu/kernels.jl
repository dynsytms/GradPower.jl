# KernelAbstractions kernels of the GPU integrators and the batched residual /
# Jacobian assembly built on them.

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
        _genrou_residual_one!(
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
        _ieesgo_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, k, diff_dim)
    end
end

@kernel function tgov1_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _tgov1_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, k, diff_dim)
    end
end

@kernel function sexs_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _sexs_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function esdc1a_residual_batched_ka!(f, z, p, online,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _esdc1a_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k)
    end
end

@kernel function ieeest_residual_batched_ka!(f, z, p, online,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        @Const(diff_dim))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _ieeest_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, par_ptr, w_idx_arr, diff_dim, k)
    end
end

@kernel function zipload_residual_batched_ka!(f, z, p, inj, online,
        bus_arr, par_ptr,
        @Const(net_ptr), @Const(inj_offset))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _zipload_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
            bus_arr, par_ptr, k, net_ptr, @view(inj[m,:]), inj_offset + k)
    end
end

@kernel function static_gen_residual_batched_ka!(f, z, p, inj, online,
        vr_idx_arr, alg_ptr, par_ptr, bus_type_arr, regulating_arr,
        @Const(inj_offset))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _static_gen_residual_one!(@view(f[m,:]), @view(z[m,:]), @view(p[m,:]),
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
        _genrou_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(u[m,:]), @view(p[m,:]),
            diff_ptr, alg_ptr, ctrl_ptr, par_ptr, bus_arr, jac_pos, has_gov, has_exc, pm_idx,
            k, diff_dim, net_ptr, twopi60)
    end
end

@kernel function ieesgo_jacobian_batched_ka!(nzval, p, online,
        par_ptr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _ieesgo_jacobian_one!(@view(nzval[m,:]), @view(p[m,:]),
            par_ptr, jac_pos, k)
    end
end

@kernel function tgov1_jacobian_batched_ka!(nzval, p, online,
        par_ptr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _tgov1_jacobian_one!(@view(nzval[m,:]), @view(p[m,:]),
            par_ptr, jac_pos, k)
    end
end

@kernel function sexs_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _sexs_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, jac_pos, k)
    end
end

@kernel function esdc1a_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos)
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _esdc1a_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k)
    end
end

@kernel function ieeest_jacobian_batched_ka!(nzval, z, p, online,
        par_ptr, diff_ptr, alg_ptr, w_idx_arr, jac_pos,
        @Const(diff_dim))
    m, k = @index(Global, NTuple)
    @inbounds if online[k]
        _ieeest_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            par_ptr, diff_ptr, alg_ptr, w_idx_arr, jac_pos, diff_dim, k)
    end
end

@kernel function zipload_jacobian_batched_ka!(nzval, z, p, online,
        bus_arr, par_ptr, jac_pos,
        @Const(net_ptr), layer)
    m, i = @index(Global, NTuple)
    @inbounds k = Int(layer[i])
    @inbounds if online[k]
        _zipload_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
            bus_arr, par_ptr, jac_pos, k, net_ptr)
    end
end

@kernel function static_gen_jacobian_batched_ka!(nzval, z, p, online,
        vr_idx_arr, alg_ptr, par_ptr, bus_type_arr, regulating_arr, jac_pos, layer)
    m, i = @index(Global, NTuple)
    @inbounds k = Int(layer[i])
    @inbounds if online[k]
        _static_gen_jacobian_one!(@view(nzval[m,:]), @view(z[m,:]), @view(p[m,:]),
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

# Batched Crank–Nicolson anchor: zold[m, i] += (dt/2) * f(z_k)[m, i] on diff rows
@kernel function cn_anchor_diff_batched_ka!(zold, f, diff_indices, @Const(c))
    m, idx = @index(Global, NTuple)
    @inbounds begin
        i = diff_indices[idx]
        zold[m, i] += c * f[m, i]
    end
end

@kernel function cn_anchor_simple_batched_ka!(zold, f, @Const(c))
    m, i = @index(Global, NTuple)
    @inbounds zold[m, i] += c * f[m, i]
end

# -----------------------------------------------------------------------
# GPU residual evaluation — batched (phase 14c D6)
#
# One kernel launch per device type covering all M scenarios.
# Each kernel loops M internally using @view(array[m,:]).
# Zero per-scenario allocation, zero CPU→GPU transfers.
# -----------------------------------------------------------------------

function _residual_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::PowerSystemDynamics,
                                      L::SimulationLayout)
    M = gbl.M
    backend = gbl.backend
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
        copyto!(gbl.event_status, status_cpu)
        kernel = events_fun_gpu_kernel!(backend)
        kernel(gbl.f, gbl.z, gbl.event_bus, gbl.event_rfault, gbl.event_status, net_ptr;
               ndrange=(M, length(events)))
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

# -----------------------------------------------------------------------
# GPU Jacobian — batched (phase 14c D6)
#
# One kernel launch per device type covering all M scenarios.
# -----------------------------------------------------------------------

function _jacobian_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::PowerSystemDynamics,
                                      L::SimulationLayout)
    M = gbl.M
    backend = gbl.backend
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
        copyto!(gbl.event_status, status_cpu)
        kernel = events_jac_gpu_kernel!(backend)
        kernel(gbl.J_nzval, gbl.event_rfault, gbl.event_status,
               gbl.event_jac_diag_pos; ndrange=(M, length(events)))
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

# -----------------------------------------------------------------------
# GPU backward Euler — batched (phase 14c D6)
# -----------------------------------------------------------------------

function _beuler_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::PowerSystemDynamics,
                                     L::SimulationLayout, dt::Float64)
    _residual_all_scenarios_gpu!(gbl, dyn, L)

    if gbl.diff_indices !== nothing
        backend = gbl.backend
        kernel = beuler_diff_batched_ka!(backend)
        kernel(gbl.f, gbl.z, gbl.zold, gbl.diff_indices, dt;
               ndrange=(gbl.M, length(gbl.diff_indices)))
        KernelAbstractions.synchronize(backend)
    else
        f_cpu = Array(gbl.f)
        z_cpu = Array(gbl.z)
        zold_cpu = Array(gbl.zold)
        beuler_batched_2d!(f_cpu, z_cpu, zold_cpu,
                                      dyn.is_diff, dyn.diff_indices,
                                      gbl.diff_dim, dt, gbl.M)
        copyto!(gbl.f, f_cpu)
    end
    return nothing
end

# Add (dt/2) * f(z_k) onto gbl.zold (which already holds z_k) on differential rows,
# forming the Crank–Nicolson anchor a = z_k + (dt/2) f(z_k). Expects gbl.f = f(z_k).
function _cn_anchor_add_gpu!(gbl::GpuBatchedLayout, dt::Float64)
    c = 0.5 * dt
    backend = gbl.backend
    if gbl.diff_indices !== nothing
        nd = length(gbl.diff_indices)
        if nd > 0
            kernel = cn_anchor_diff_batched_ka!(backend)
            kernel(gbl.zold, gbl.f, gbl.diff_indices, c; ndrange=(gbl.M, nd))
            KernelAbstractions.synchronize(backend)
        end
    elseif gbl.diff_dim > 0
        kernel = cn_anchor_simple_batched_ka!(backend)
        kernel(gbl.zold, gbl.f, c; ndrange=(gbl.M, gbl.diff_dim))
        KernelAbstractions.synchronize(backend)
    end
    return nothing
end

function _beuler_jac_all_scenarios_gpu!(gbl::GpuBatchedLayout, dyn::PowerSystemDynamics,
                                         L::SimulationLayout, dt::Float64)
    _jacobian_all_scenarios_gpu!(gbl, dyn, L)

    # Apply backward Euler scaling — batched, one launch
    backend = gbl.backend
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
                    # But we store as a 3D device array with dims (2, wk, batch)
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

@kernel function _add_to_row_ka!(z, dz, @Const(m), @Const(n))
    j = @index(Global)
    @inbounds if j <= n
        z[m, j] += dz[j]
    end
end

function _add_to_row!(z::AbstractMatrix, dz::AbstractVector, m::Int, n::Int, backend)
    kernel = _add_to_row_ka!(backend)
    kernel(z, dz, m, n; ndrange=n)
    KernelAbstractions.synchronize(backend)
end
