# IEEEST batched residual & Jacobian.
#
# States: 7 diff (s0..s6) + 1 alg (v_s). Reads omega from z[w_idx].
#
# State names:
#   s0 = F1_x   (Lag2ndOrd internal)
#   s1 = F1_y   (Lag2ndOrd output)
#   s2 = F2_x1  (LeadLag2ndOrd state 1)
#   s3 = F2_x2  (LeadLag2ndOrd state 2)
#   s4 = LL1_x  (LeadLag 1 state)
#   s5 = LL2_x  (LeadLag 2 state)
#   s6 = WO_x   (Washout state)
#   vs = v_s    (alg: PSS output, at diff_dim + alg_ptr)
#
# Residual equations (sig = omega - 1):
#   f0 = (sig - s1 - A1*s0) / A2
#   f1 = s0
#   F2:
#     A4 == 0 (with A3 == 0): f2 = 0, f3 = 0, y2 = s1 + A5*s0 + A6*f0
#     A4 >  0:                f2 = (s1 - s3 - A3*s2)/A4, f3 = s2, y2 = s3 + A5*s2 + A6*f2
#   LL1:
#     T2 == 0 (with T1 == 0): f4 = 0, y3 = y2
#     T2 >  0:                f4 = (y2 - s4)/T2, y3 = s4 + T1*f4
#   LL2:
#     T4 == 0 (with T3 == 0): f5 = 0, y4 = y3
#     T4 >  0:                f5 = (y3 - s5)/T4, y4 = s5 + T3*f5
#   Washout:
#     f6   = (KS*y4 - s6) / T6
#     f_vs = vs - T5*f6
#
# Jacobian entries per device (38 total; s0 and omega slots in f4..f_vs carry
# derivatives when A4 == 0 and are zeroed when A4 > 0):
#   f0:   ∂/∂{s0, s1, omega}                            3
#   f1:   ∂/∂{s0}                                       1
#   f2:   ∂/∂{s1, s2, s3}                               3
#   f3:   ∂/∂{s2}                                       1
#   f4:   ∂/∂{s0, s1, s2, s3, s4, omega}                6
#   f5:   ∂/∂{s0, s1, s2, s3, s4, s5, omega}            7
#   f6:   ∂/∂{s0, s1, s2, s3, s4, s5, s6, omega}        8
#   f_vs: ∂/∂{s0, s1, s2, s3, s4, s5, s6, vs, omega}    9
#                                                Total: 38

const IEEEST_JAC_NENTRIES = 38

# Slot indices into jac_pos (1-based).
const J_PSS_R0_s0    = 1
const J_PSS_R0_s1    = 2
const J_PSS_R0_omega = 3
const J_PSS_R1_s0    = 4
const J_PSS_R2_s1    = 5
const J_PSS_R2_s2    = 6
const J_PSS_R2_s3    = 7
const J_PSS_R3_s2    = 8
const J_PSS_R4_s0    = 9
const J_PSS_R4_s1    = 10
const J_PSS_R4_s2    = 11
const J_PSS_R4_s3    = 12
const J_PSS_R4_s4    = 13
const J_PSS_R4_omega = 14
const J_PSS_R5_s0    = 15
const J_PSS_R5_s1    = 16
const J_PSS_R5_s2    = 17
const J_PSS_R5_s3    = 18
const J_PSS_R5_s4    = 19
const J_PSS_R5_s5    = 20
const J_PSS_R5_omega = 21
const J_PSS_R6_s0    = 22
const J_PSS_R6_s1    = 23
const J_PSS_R6_s2    = 24
const J_PSS_R6_s3    = 25
const J_PSS_R6_s4    = 26
const J_PSS_R6_s5    = 27
const J_PSS_R6_s6    = 28
const J_PSS_R6_omega = 29
const J_PSS_VA_s0    = 30
const J_PSS_VA_s1    = 31
const J_PSS_VA_s2    = 32
const J_PSS_VA_s3    = 33
const J_PSS_VA_s4    = 34
const J_PSS_VA_s5    = 35
const J_PSS_VA_s6    = 36
const J_PSS_VA_vs    = 37
const J_PSS_VA_omega = 38

# --------------------------------------------------------------------
# Sparsity contribution
# --------------------------------------------------------------------

function ieeest_preallocate!(coord_list::Vector{Vector{Int}},
                              table::IEEESTTable, diff_dim::Int)
    for k in 1:table.n
        dp = Int(table.diff_ptr[k])
        ap = diff_dim + Int(table.alg_ptr[k])
        wi = Int(table.w_idx[k])

        # f0: s0, s1, omega
        push!(coord_list[dp],     dp)
        push!(coord_list[dp],     dp + 1)
        wi > 0 && push!(coord_list[dp], wi)

        # f1: s0
        push!(coord_list[dp + 1], dp)

        # f2: s1, s2, s3
        push!(coord_list[dp + 2], dp + 1)
        push!(coord_list[dp + 2], dp + 2)
        push!(coord_list[dp + 2], dp + 3)

        # f3: s2
        push!(coord_list[dp + 3], dp + 2)

        # f4: s0, s1, s2, s3, s4, omega
        push!(coord_list[dp + 4], dp)
        push!(coord_list[dp + 4], dp + 1)
        push!(coord_list[dp + 4], dp + 2)
        push!(coord_list[dp + 4], dp + 3)
        push!(coord_list[dp + 4], dp + 4)
        wi > 0 && push!(coord_list[dp + 4], wi)

        # f5: s0, s1, s2, s3, s4, s5, omega
        push!(coord_list[dp + 5], dp)
        push!(coord_list[dp + 5], dp + 1)
        push!(coord_list[dp + 5], dp + 2)
        push!(coord_list[dp + 5], dp + 3)
        push!(coord_list[dp + 5], dp + 4)
        push!(coord_list[dp + 5], dp + 5)
        wi > 0 && push!(coord_list[dp + 5], wi)

        # f6: s0, s1, s2, s3, s4, s5, s6, omega
        push!(coord_list[dp + 6], dp)
        push!(coord_list[dp + 6], dp + 1)
        push!(coord_list[dp + 6], dp + 2)
        push!(coord_list[dp + 6], dp + 3)
        push!(coord_list[dp + 6], dp + 4)
        push!(coord_list[dp + 6], dp + 5)
        push!(coord_list[dp + 6], dp + 6)
        wi > 0 && push!(coord_list[dp + 6], wi)

        # f_vs (alg row): s0, s1, s2, s3, s4, s5, s6, vs, omega
        push!(coord_list[ap], dp)
        push!(coord_list[ap], dp + 1)
        push!(coord_list[ap], dp + 2)
        push!(coord_list[ap], dp + 3)
        push!(coord_list[ap], dp + 4)
        push!(coord_list[ap], dp + 5)
        push!(coord_list[ap], dp + 6)
        push!(coord_list[ap], ap)
        wi > 0 && push!(coord_list[ap], wi)
    end
    return nothing
end

# --------------------------------------------------------------------
# Position cache
# --------------------------------------------------------------------

function ieeest_jac_positions!(table::IEEESTTable, J::SparseMatrixCSC, diff_dim::Int)
    n = table.n
    n == 0 && return nothing
    rows = rowvals(J)
    @inbounds for k in 1:n
        dp = Int(table.diff_ptr[k])
        ap = diff_dim + Int(table.alg_ptr[k])
        wi = Int(table.w_idx[k])

        table.jac_pos[k, J_PSS_R0_s0]    = _find_pos(J, rows, dp,     dp)
        table.jac_pos[k, J_PSS_R0_s1]    = _find_pos(J, rows, dp,     dp + 1)
        table.jac_pos[k, J_PSS_R0_omega] = wi > 0 ? _find_pos(J, rows, dp, wi) : Int32(0)
        table.jac_pos[k, J_PSS_R1_s0]    = _find_pos(J, rows, dp + 1, dp)

        table.jac_pos[k, J_PSS_R2_s1]    = _find_pos(J, rows, dp + 2, dp + 1)
        table.jac_pos[k, J_PSS_R2_s2]    = _find_pos(J, rows, dp + 2, dp + 2)
        table.jac_pos[k, J_PSS_R2_s3]    = _find_pos(J, rows, dp + 2, dp + 3)

        table.jac_pos[k, J_PSS_R3_s2]    = _find_pos(J, rows, dp + 3, dp + 2)

        table.jac_pos[k, J_PSS_R4_s0]    = _find_pos(J, rows, dp + 4, dp)
        table.jac_pos[k, J_PSS_R4_s1]    = _find_pos(J, rows, dp + 4, dp + 1)
        table.jac_pos[k, J_PSS_R4_s2]    = _find_pos(J, rows, dp + 4, dp + 2)
        table.jac_pos[k, J_PSS_R4_s3]    = _find_pos(J, rows, dp + 4, dp + 3)
        table.jac_pos[k, J_PSS_R4_s4]    = _find_pos(J, rows, dp + 4, dp + 4)
        table.jac_pos[k, J_PSS_R4_omega] = wi > 0 ? _find_pos(J, rows, dp + 4, wi) : Int32(0)

        table.jac_pos[k, J_PSS_R5_s0]    = _find_pos(J, rows, dp + 5, dp)
        table.jac_pos[k, J_PSS_R5_s1]    = _find_pos(J, rows, dp + 5, dp + 1)
        table.jac_pos[k, J_PSS_R5_s2]    = _find_pos(J, rows, dp + 5, dp + 2)
        table.jac_pos[k, J_PSS_R5_s3]    = _find_pos(J, rows, dp + 5, dp + 3)
        table.jac_pos[k, J_PSS_R5_s4]    = _find_pos(J, rows, dp + 5, dp + 4)
        table.jac_pos[k, J_PSS_R5_s5]    = _find_pos(J, rows, dp + 5, dp + 5)
        table.jac_pos[k, J_PSS_R5_omega] = wi > 0 ? _find_pos(J, rows, dp + 5, wi) : Int32(0)

        table.jac_pos[k, J_PSS_R6_s0]    = _find_pos(J, rows, dp + 6, dp)
        table.jac_pos[k, J_PSS_R6_s1]    = _find_pos(J, rows, dp + 6, dp + 1)
        table.jac_pos[k, J_PSS_R6_s2]    = _find_pos(J, rows, dp + 6, dp + 2)
        table.jac_pos[k, J_PSS_R6_s3]    = _find_pos(J, rows, dp + 6, dp + 3)
        table.jac_pos[k, J_PSS_R6_s4]    = _find_pos(J, rows, dp + 6, dp + 4)
        table.jac_pos[k, J_PSS_R6_s5]    = _find_pos(J, rows, dp + 6, dp + 5)
        table.jac_pos[k, J_PSS_R6_s6]    = _find_pos(J, rows, dp + 6, dp + 6)
        table.jac_pos[k, J_PSS_R6_omega] = wi > 0 ? _find_pos(J, rows, dp + 6, wi) : Int32(0)

        table.jac_pos[k, J_PSS_VA_s0]    = _find_pos(J, rows, ap, dp)
        table.jac_pos[k, J_PSS_VA_s1]    = _find_pos(J, rows, ap, dp + 1)
        table.jac_pos[k, J_PSS_VA_s2]    = _find_pos(J, rows, ap, dp + 2)
        table.jac_pos[k, J_PSS_VA_s3]    = _find_pos(J, rows, ap, dp + 3)
        table.jac_pos[k, J_PSS_VA_s4]    = _find_pos(J, rows, ap, dp + 4)
        table.jac_pos[k, J_PSS_VA_s5]    = _find_pos(J, rows, ap, dp + 5)
        table.jac_pos[k, J_PSS_VA_s6]    = _find_pos(J, rows, ap, dp + 6)
        table.jac_pos[k, J_PSS_VA_vs]    = _find_pos(J, rows, ap, ap)
        table.jac_pos[k, J_PSS_VA_omega] = wi > 0 ? _find_pos(J, rows, ap, wi) : Int32(0)
    end
    return nothing
end

# --------------------------------------------------------------------
# Residual batch
# --------------------------------------------------------------------

@inline function _ieeest_residual_one!(f, z, p,
        diff_ptr, alg_ptr, par_ptr, w_idx_arr,
        diff_dim, k::Int)
    @inbounds begin
    dp = Int(diff_ptr[k])
    ap = diff_dim + Int(alg_ptr[k])
    pp = Int(par_ptr[k])
    wi = Int(w_idx_arr[k])

    A1 = p[pp];     A2 = p[pp+1];  A3 = p[pp+2];  A4 = p[pp+3]
    A5 = p[pp+4];   A6 = p[pp+5]
    T1 = p[pp+6];   T2 = p[pp+7];  T3 = p[pp+8];  T4 = p[pp+9]
    T5 = p[pp+10];  T6 = p[pp+11]; KS = p[pp+12]

    s0 = z[dp];   s1 = z[dp+1]; s2 = z[dp+2]; s3 = z[dp+3]
    s4 = z[dp+4]; s5 = z[dp+5]; s6 = z[dp+6]
    vs = z[ap]

    # w_idx points to Genrou's w state, which is the speed DEVIATION
    # (omega - 1). So sig = w directly (no subtraction needed).
    sig = wi > 0 ? z[wi] : 0.0

    # F1: Lag2ndOrd
    f0 = (sig - s1 - A1*s0) / A2
    f[dp]   = f0
    f[dp+1] = s0

    # F2: LeadLag2ndOrd (or numerator-only combined with F1 when A4 == 0)
    if A4 == 0.0
        f[dp+2] = 0.0
        f[dp+3] = 0.0
        y2 = s1 + A5*s0 + A6*f0
    else
        f2 = (s1 - s3 - A3*s2) / A4
        f[dp+2] = f2
        f[dp+3] = s2
        y2 = s3 + A5*s2 + A6*f2
    end

    # LL1: LeadLag (bypass when T2 == 0)
    if T2 == 0.0
        f[dp+4] = 0.0
        y3 = y2
    else
        f4 = (y2 - s4) / T2
        f[dp+4] = f4
        y3 = s4 + T1*f4
    end

    # LL2: LeadLag (bypass when T4 == 0)
    if T4 == 0.0
        f[dp+5] = 0.0
        y4 = y3
    else
        f5 = (y3 - s5) / T4
        f[dp+5] = f5
        y4 = s5 + T3*f5
    end

    # Washout
    f6 = (KS*y4 - s6) / T6
    f[dp+6] = f6
    f[ap]   = vs - T5*f6
    end
    return nothing
end

@inline function ieeest_residual_batch!(f::AbstractArray, z::AbstractArray,
                                         p::AbstractArray, table::IEEESTTable,
                                         diff_dim::Int)
    n = table.n
    n == 0 && return nothing
    @inbounds for k in 1:n
        table.online[k] || continue
        _ieeest_residual_one!(f, z, p,
            table.diff_ptr, table.alg_ptr, table.par_ptr, table.w_idx,
            diff_dim, k)
    end
    return nothing
end

# --------------------------------------------------------------------
# Jacobian batch
# --------------------------------------------------------------------

@inline function _ieeest_jacobian_one!(nz, z, p,
        par_ptr, diff_ptr, alg_ptr, w_idx_arr, jac_pos,
        diff_dim, k::Int)
    @inbounds begin
    pp = Int(par_ptr[k])
    wi = Int(w_idx_arr[k])

    A1 = p[pp];   A2 = p[pp+1]; A3 = p[pp+2]; A4 = p[pp+3]
    A5 = p[pp+4]; A6 = p[pp+5]
    T1 = p[pp+6]; T2 = p[pp+7]; T3 = p[pp+8]; T4 = p[pp+9]
    T5 = p[pp+10]; T6 = p[pp+11]; KS = p[pp+12]

    # Row dp+0: f0 = (sig - s1 - A1*s0) / A2
    invA2 = 1.0 / A2
    nz[jac_pos[k, J_PSS_R0_s0]] = -A1 * invA2
    nz[jac_pos[k, J_PSS_R0_s1]] = -invA2
    if wi > 0
        nz[jac_pos[k, J_PSS_R0_omega]] = invA2
    end

    # Row dp+1: f1 = s0
    nz[jac_pos[k, J_PSS_R1_s0]] = 1.0

    # Rows dp+2, dp+3 & y2 derivatives
    if A4 == 0.0
        nz[jac_pos[k, J_PSS_R2_s1]] = 0.0
        nz[jac_pos[k, J_PSS_R2_s2]] = 0.0
        nz[jac_pos[k, J_PSS_R2_s3]] = 0.0
        nz[jac_pos[k, J_PSS_R3_s2]] = 0.0

        rA2 = A6 * invA2
        dy2_ds0 = A5 - A1 * rA2
        dy2_ds1 = 1.0 - rA2
        dy2_ds2 = 0.0
        dy2_ds3 = 0.0
        dy2_dw  = rA2
    else
        invA4 = 1.0 / A4
        nz[jac_pos[k, J_PSS_R2_s1]] = invA4
        nz[jac_pos[k, J_PSS_R2_s2]] = -A3 * invA4
        nz[jac_pos[k, J_PSS_R2_s3]] = -invA4
        nz[jac_pos[k, J_PSS_R3_s2]] = 1.0

        rA4 = A6 * invA4
        dy2_ds0 = 0.0
        dy2_ds1 = rA4
        dy2_ds2 = A5 - A3 * rA4
        dy2_ds3 = 1.0 - rA4
        dy2_dw  = 0.0
    end

    # Row dp+4 & y3 derivatives
    if T2 == 0.0
        nz[jac_pos[k, J_PSS_R4_s0]] = 0.0
        nz[jac_pos[k, J_PSS_R4_s1]] = 0.0
        nz[jac_pos[k, J_PSS_R4_s2]] = 0.0
        nz[jac_pos[k, J_PSS_R4_s3]] = 0.0
        nz[jac_pos[k, J_PSS_R4_s4]] = 0.0
        if wi > 0
            nz[jac_pos[k, J_PSS_R4_omega]] = 0.0
        end

        dy3_ds0 = dy2_ds0
        dy3_ds1 = dy2_ds1
        dy3_ds2 = dy2_ds2
        dy3_ds3 = dy2_ds3
        dy3_ds4 = 0.0
        dy3_dw  = dy2_dw
    else
        invT2 = 1.0 / T2
        nz[jac_pos[k, J_PSS_R4_s0]] = dy2_ds0 * invT2
        nz[jac_pos[k, J_PSS_R4_s1]] = dy2_ds1 * invT2
        nz[jac_pos[k, J_PSS_R4_s2]] = dy2_ds2 * invT2
        nz[jac_pos[k, J_PSS_R4_s3]] = dy2_ds3 * invT2
        nz[jac_pos[k, J_PSS_R4_s4]] = -invT2
        if wi > 0
            nz[jac_pos[k, J_PSS_R4_omega]] = dy2_dw * invT2
        end

        rT12 = T1 * invT2
        dy3_ds0 = rT12 * dy2_ds0
        dy3_ds1 = rT12 * dy2_ds1
        dy3_ds2 = rT12 * dy2_ds2
        dy3_ds3 = rT12 * dy2_ds3
        dy3_ds4 = 1.0 - rT12
        dy3_dw  = rT12 * dy2_dw
    end

    # Row dp+5 & y4 derivatives
    if T4 == 0.0
        nz[jac_pos[k, J_PSS_R5_s0]] = 0.0
        nz[jac_pos[k, J_PSS_R5_s1]] = 0.0
        nz[jac_pos[k, J_PSS_R5_s2]] = 0.0
        nz[jac_pos[k, J_PSS_R5_s3]] = 0.0
        nz[jac_pos[k, J_PSS_R5_s4]] = 0.0
        nz[jac_pos[k, J_PSS_R5_s5]] = 0.0
        if wi > 0
            nz[jac_pos[k, J_PSS_R5_omega]] = 0.0
        end

        dy4_ds0 = dy3_ds0
        dy4_ds1 = dy3_ds1
        dy4_ds2 = dy3_ds2
        dy4_ds3 = dy3_ds3
        dy4_ds4 = dy3_ds4
        dy4_ds5 = 0.0
        dy4_dw  = dy3_dw
    else
        invT4 = 1.0 / T4
        nz[jac_pos[k, J_PSS_R5_s0]] = dy3_ds0 * invT4
        nz[jac_pos[k, J_PSS_R5_s1]] = dy3_ds1 * invT4
        nz[jac_pos[k, J_PSS_R5_s2]] = dy3_ds2 * invT4
        nz[jac_pos[k, J_PSS_R5_s3]] = dy3_ds3 * invT4
        nz[jac_pos[k, J_PSS_R5_s4]] = dy3_ds4 * invT4
        nz[jac_pos[k, J_PSS_R5_s5]] = -invT4
        if wi > 0
            nz[jac_pos[k, J_PSS_R5_omega]] = dy3_dw * invT4
        end

        rT34 = T3 * invT4
        dy4_ds0 = rT34 * dy3_ds0
        dy4_ds1 = rT34 * dy3_ds1
        dy4_ds2 = rT34 * dy3_ds2
        dy4_ds3 = rT34 * dy3_ds3
        dy4_ds4 = rT34 * dy3_ds4
        dy4_ds5 = 1.0 - rT34
        dy4_dw  = rT34 * dy3_dw
    end

    # Row dp+6: f6 = (KS*y4 - s6) / T6
    invT6 = 1.0 / T6
    c6 = KS * invT6
    nz[jac_pos[k, J_PSS_R6_s0]] = c6 * dy4_ds0
    nz[jac_pos[k, J_PSS_R6_s1]] = c6 * dy4_ds1
    nz[jac_pos[k, J_PSS_R6_s2]] = c6 * dy4_ds2
    nz[jac_pos[k, J_PSS_R6_s3]] = c6 * dy4_ds3
    nz[jac_pos[k, J_PSS_R6_s4]] = c6 * dy4_ds4
    nz[jac_pos[k, J_PSS_R6_s5]] = c6 * dy4_ds5
    nz[jac_pos[k, J_PSS_R6_s6]] = -invT6
    if wi > 0
        nz[jac_pos[k, J_PSS_R6_omega]] = c6 * dy4_dw
    end

    # Alg row: f_vs = vs - (T5/T6)*(KS*y4 - s6)
    rT56 = T5 * invT6
    cvs  = -rT56 * KS
    nz[jac_pos[k, J_PSS_VA_s0]] = cvs * dy4_ds0
    nz[jac_pos[k, J_PSS_VA_s1]] = cvs * dy4_ds1
    nz[jac_pos[k, J_PSS_VA_s2]] = cvs * dy4_ds2
    nz[jac_pos[k, J_PSS_VA_s3]] = cvs * dy4_ds3
    nz[jac_pos[k, J_PSS_VA_s4]] = cvs * dy4_ds4
    nz[jac_pos[k, J_PSS_VA_s5]] = cvs * dy4_ds5
    nz[jac_pos[k, J_PSS_VA_s6]] = rT56
    nz[jac_pos[k, J_PSS_VA_vs]] = 1.0
    if wi > 0
        nz[jac_pos[k, J_PSS_VA_omega]] = cvs * dy4_dw
    end
    end
    return nothing
end

@inline function ieeest_jacobian_batch!(J::SparseMatrixCSC, z::AbstractArray,
                                         p::AbstractArray, table::IEEESTTable,
                                         diff_dim::Int)
    n = table.n
    n == 0 && return nothing
    nz = nonzeros(J)
    @inbounds for k in 1:n
        table.online[k] || continue
        _ieeest_jacobian_one!(nz, z, p,
            table.par_ptr, table.diff_ptr, table.alg_ptr, table.w_idx, table.jac_pos,
            diff_dim, k)
    end
    return nothing
end
