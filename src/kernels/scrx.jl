# SCRX batched residual & Jacobian leaves. Model, simplifications and
# parameter layout: see the SCRX header in src/exciters_psse.jl.
#
# States (dp+0..1): x1, e_fd.  pvec (pp+k is slot k+1):
#   TA/TB=0 TB=1 K=2 TE=3 vref=8 VT0=9   (TB/TE floored at SCRX_TMIN)
#
#   err     = vref − vt + vs
#   F[dp+0] = ((1 − TA/TB)·err − x1)/TB
#   F[dp+1] = (K·VT0·(x1 + (TA/TB)·err) − e_fd)/TE

const SCRX_JAC_NENTRIES = 9   # slots J_SX_* shared with SEXS (src/kernels/sexs.jl)

@inline _scrx_jac_coords(dp::Int, vr::Int, vsi::Int) = (
    (dp,     dp),     (dp,     vr),     (dp,     vr + 1), (dp,     vsi),
    (dp + 1, dp),     (dp + 1, dp + 1), (dp + 1, vr),     (dp + 1, vr + 1), (dp + 1, vsi),
)

@inline function _scrx_residual_one!(f, z, p,
        diff_ptr, par_ptr, vr_idx_arr, vs_idx_arr, k::Int)
    @inbounds begin
    dp  = Int(diff_ptr[k])
    pp  = Int(par_ptr[k])
    vri = Int(vr_idx_arr[k])
    vsi = Int(vs_idx_arr[k])

    a = p[pp]; TB = p[pp + 1]; K = p[pp + 2]; TE = p[pp + 3]
    vref = p[pp + 8]; vt0 = p[pp + 9]

    x1 = z[dp]; efd = z[dp + 1]
    vre = z[vri]; vim = z[vri + 1]
    vt = sqrt(vre*vre + vim*vim)
    vs = vsi > 0 ? z[vsi] : 0.0
    err = vref - vt + vs

    f[dp]     = ((1.0 - a) * err - x1) / TB
    f[dp + 1] = (K * vt0 * (x1 + a * err) - efd) / TE
    end
    return nothing
end

@inline function _scrx_jacobian_one!(nz, z, p,
        par_ptr, vr_idx_arr, vs_idx_arr, diff_ptr, jac_pos, k::Int)
    @inbounds begin
    pp  = Int(par_ptr[k])
    vri = Int(vr_idx_arr[k])
    vsi = Int(vs_idx_arr[k])

    a = p[pp]; TB = p[pp + 1]; K = p[pp + 2]; TE = p[pp + 3]; vt0 = p[pp + 9]

    vre = z[vri]; vim = z[vri + 1]
    vt = sqrt(vre*vre + vim*vim)
    vt = vt == 0.0 ? 1e-12 : vt
    dvr = vre / vt
    dvi = vim / vt
    kv = K * vt0

    nz[jac_pos[k, J_SX_R1_x1]]  = -1.0 / TB
    nz[jac_pos[k, J_SX_R1_vr]]  = -(1.0 - a) * dvr / TB
    nz[jac_pos[k, J_SX_R1_vi]]  = -(1.0 - a) * dvi / TB

    nz[jac_pos[k, J_SX_R2_x1]]  = kv / TE
    nz[jac_pos[k, J_SX_R2_efd]] = -1.0 / TE
    nz[jac_pos[k, J_SX_R2_vr]]  = -kv * a * dvr / TE
    nz[jac_pos[k, J_SX_R2_vi]]  = -kv * a * dvi / TE

    if vsi > 0
        nz[jac_pos[k, J_SX_R1_vs]] = (1.0 - a) / TB
        nz[jac_pos[k, J_SX_R2_vs]] = kv * a / TE
    end
    end
    return nothing
end

scrx_preallocate!(coord_list, t::StdExcTable{SCRX}) =
    _std_exc_preallocate!(_scrx_jac_coords, coord_list, t)
scrx_jac_positions!(t::StdExcTable{SCRX}, J::SparseMatrixCSC) =
    _std_exc_jac_positions!(_scrx_jac_coords, t, J)
scrx_residual_batch!(f, z, p, t::StdExcTable{SCRX}) =
    _std_exc_residual_batch!(_scrx_residual_one!, f, z, p, t)
scrx_jacobian_batch!(J::SparseMatrixCSC, z, p, t::StdExcTable{SCRX}) =
    _std_exc_jacobian_batch!(_scrx_jacobian_one!, J, z, p, t)

attaches_to(::Type{SCRX}) = Genrou
produces_signals(::Type{SCRX}) = (
    (target_ctrl_offset = 0,          # Genrou ctrl[0] = e_fd
     source_kind        = :diff_at,
     source_offset      = 1),         # SCRX diff[1] = e_fd
)
consumes_signals(::Type{SCRX}) = ()
