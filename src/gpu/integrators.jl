# Newton steps and time integration on the device.

function _resolve_gpu_integrator(integrator::Union{Nothing,Symbol},
                                 event_be_steps::Integer, dt::Float64)
    m = _resolve_integrator(integrator)
    use_cn = m === :crank_nicolson
    n_be = _check_event_be_steps(event_be_steps)
    return m, use_cn, use_cn ? n_be : 0, _step_coefficient(m, dt)
end

# -----------------------------------------------------------------------
# Shared-factor Newton step
# -----------------------------------------------------------------------

function _newton_step_shared_gpu!(
    gbl::GpuBatchedLayout,
    dyn::PowerSystemDynamics,
    L::SimulationLayout,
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
    backend = gbl.backend

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))
    norm_prev = Inf
    refresh_P!(dt)

    for iter in 1:itermax
        @_gpu_phase "residual" _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)

        norm_f = @_gpu_phase "convergence norm" norm(f_flat)
        norm_f < tol_l2 && return true
        norm_f > SHARED_P_RHO * norm_prev && refresh_P!(dt; force = true)
        norm_prev = norm_f

        @_gpu_phase "Jacobian" _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
        _schur_extract_and_factor_gpu!(gbl)

        for (g, glu) in enumerate(gbl.schur_batched_lus)
            nc = glu.n_clusters; wk = glu.w_k
            fwk = gbl.schur_fwk_packed[g]
            kernel_fw = schur_gather_fwk_fused_ka!(backend)
            kernel_fw(fwk, gbl.f, gbl.schur_w_start_gpu[g], wk, M; ndrange=(M, nc))
            KernelAbstractions.synchronize(backend)
            @_gpu_phase "cluster blocks: LU solve" _batched_lu_solve!(backend, glu.A_packed, fwk, glu.ipiv, wk)
        end

        @_gpu_phase "reduced right-hand side" begin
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
        end

        copyto!(gbl.sf_P_rhs, gbl.schur_rhs_batched)
        @_gpu_phase "sparse solve" ds_execute!("solve", gbl.sf_P_solver, gbl.sf_P_sol, gbl.sf_P_rhs; asynchronous=false)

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

        @_gpu_phase "back-substitution" begin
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
    end

    return false
end

# -----------------------------------------------------------------------
# integrate_gpu_shared! — shared-factor Schur with Woodbury
# -----------------------------------------------------------------------

"""
    integrate_gpu_shared!(gbl, ps, tf; dt=1/120, newton_tol=1e-10,
                          integrator=nothing, event_be_steps=0, ...) -> (tvec, trajs)

Batched integration with Schur-complement reduction and one reduced-system
factorization shared by all scenarios (chord iteration). The bus fault of
`ps.dynamic.events` enters through a rank-2 Woodbury correction, so the shared
factorization stays the fault-free one. `integrator`, `event_be_steps` and the
output options (`save_every`, `save_idxs`, `save_eltype`, `result`,
`scenario_ids`) as in [`integrate_gpu_cudss!`](@ref).
"""
function integrate_gpu_shared!(
    gbl::GpuBatchedLayout,
    ps::PowerSystem,
    tf::Float64;
    dt::Float64 = 1.0 / 120.0,
    newton_tol::Float64 = 1e-10,
    save_every::Integer = 1,
    save_idxs = Colon(),
    save_eltype::Type{<:AbstractFloat} = Float64,
    integrator::Union{Nothing,Symbol} = nothing,
    event_be_steps::Integer = 0,
    result::Bool = false,
    scenario_ids = nothing,
)
    integrator, use_cn, n_event_be, hstep = _resolve_gpu_integrator(integrator, event_be_steps, dt)
    dyn     = ps.dynamic::PowerSystemDynamics
    _check_gpu_events(ps, "integrate_gpu_shared")
    L       = dyn.layout::SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim

    nsteps, tvec = _time_grid(tf, dt)
    result_context = result ? _result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator, event_be_steps=n_event_be, solver=:gpu_shared)) : nothing

    events = dyn.events
    event_schedule = Tuple{Int,Int,Symbol}[]
    for (ei, ev) in enumerate(events)
        push!(event_schedule, (Int(round(ev.ton / dt)), ei, :on))
        push!(event_schedule, (Int(round(ev.toff / dt)), ei, :off))
    end
    sort!(event_schedule, by = x -> x[1])

    backend = gbl.backend
    rec = @_gpu_phase "output allocation" GpuRecorder(backend, sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    _factor_shared_P_gpu!(gbl, dyn, L, hstep)

    sf_vr_l = 0
    sf_vi_l = 0
    if !isempty(events)
        ev = events[1]
        sf_vr_l, sf_vi_l = @_gpu_phase "fault update (Woodbury)" _precompute_woodbury_gpu!(gbl, ev.bus, ev.rfault)
    end

    # Refactor P at the current state of scenario 1 when the step's dt
    # differs from P's (dt=0 event re-solves, or BE/CN switch) or when forced.
    # P stays the fault-free Jacobian (the fault enters via Woodbury), so events
    # are masked while factoring, and W/H⁻¹ are recomputed for the new P.
    P_dt = Ref(hstep)
    refresh_P! = function (dt_step::Float64; force::Bool = false)
        (force || dt_step != P_dt[]) || return nothing
        status = Bool[ev.status for ev in events]
        foreach(deactivate!, events)
        try
            _factor_shared_P_gpu!(gbl, dyn, L, dt_step)
        finally
            for (ev, st) in zip(events, status); ev.status = st; end
        end
        isempty(events) ||
            @_gpu_phase "fault update (Woodbury)" _precompute_woodbury_gpu!(gbl, events[1].bus, events[1].rfault)
        P_dt[] = dt_step
        return nothing
    end

    be_left = 0
    try
    sched_idx = 1
    for k in 1:nsteps
        cn_step = use_cn && be_left == 0
        be_left > 0 && (be_left -= 1)
        hk = cn_step ? hstep : dt
        @_gpu_phase "step setup (anchor, predictor)" begin
        cn_step && _residual_all_scenarios_gpu!(gbl, dyn, L)
        copyto!(gbl.zold, gbl.z)
        cn_step && _cn_anchor_add_gpu!(gbl, dt)
        end

        ok = _newton_step_shared_gpu!(gbl, dyn, L, hk, sf_vr_l, sf_vi_l, refresh_P!; tol = newton_tol)
        check_newton(ok, tvec[k + 1], "GPU shared time step")

        @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, k + 1)

        any_event = false
        while sched_idx <= length(event_schedule) && event_schedule[sched_idx][1] == k
            _, idx, action = event_schedule[sched_idx]
            if action === :on
                activate!(events[idx])
                gbl.sf_woodbury_active[] = true
            elseif action === :off
                deactivate!(events[idx])
                gbl.sf_woodbury_active[] = false
            end
            any_event = true
            sched_idx += 1
        end

        if any_event
            _mark_result_event!(result_context, k)
            be_left = n_event_be
            copyto!(gbl.event_status, Bool[ev.status for ev in events])
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_shared_gpu!(gbl, dyn, L, 0.0, sf_vr_l, sf_vi_l, refresh_P!; tol = newton_tol)
            check_newton(ok, tvec[k + 1], "GPU shared dt=0 event re-solve")
        end
    end
    finally
        foreach(deactivate!, events)
    end

    return _result_output((@_gpu_phase "output download" _recorder_output(rec, tvec)), result_context;
                                    final_time=tvec[end])
end

function _newton_step_shared_multi_gpu!(
    gbl::GpuBatchedLayout,
    dyn::PowerSystemDynamics,
    L::SimulationLayout,
    dt::Float64,
    fault_jac_vr_pos::AbstractVector{Int32},
    fault_jac_vi_pos::AbstractVector{Int32};
    itermax::Int = 30,
    tol::Float64 = 1e-10,
)
    M       = gbl.M
    sys_dim = gbl.sys_dim
    n_red   = gbl.S_n
    net_ptr = gbl.diff_dim + gbl.alg_dim
    backend = gbl.backend

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))
    # One shared P cannot match scenarios whose faults differ, so the chord
    # iteration can stall. On poor contraction the rest of the step uses the
    # exact per-scenario reduced S (batched cuDSS) instead of P + Woodbury.
    exact = false
    norm_prev = Inf

    for iter in 1:itermax
        # 1. Residual + backward Euler
        @_gpu_phase "residual" _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)
        # Apply per-scenario fault to residual
        kernel_ev = events_fun_per_scenario_ka!(backend)
        kernel_ev(gbl.f, gbl.z, gbl.sf_fault_bus_gpu, gbl.sf_fault_rfault_gpu,
                  gbl.sf_fault_active_gpu, net_ptr; ndrange=M)
        KernelAbstractions.synchronize(backend)

        # 2. Convergence
        norm_f = @_gpu_phase "convergence norm" norm(f_flat)
        norm_f < tol_l2 && return true
        exact |= norm_f > SHARED_P_RHO * norm_prev
        norm_prev = norm_f

        # 3. Jacobian + backward Euler
        @_gpu_phase "Jacobian" _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)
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
            @_gpu_phase "cluster blocks: LU solve" _batched_lu_solve!(backend, glu.A_packed, fwk, glu.ipiv, wk)
        end

        # 5b. Gather reduced RHS
        @_gpu_phase "reduced right-hand side" begin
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
        end

        if exact
            # 5e'. Exact per-scenario S (fault terms are already in J_nzval)
            @_gpu_phase "reduced matrix assembly" begin
            _schur_assemble_S_batched_gpu!(gbl)
            kernel_csr = schur_csc_to_csr_batched_ka!(backend)
            kernel_csr(gbl.S_csr_nzval_batched, gbl.S_nzval_batched, gbl.csc_to_csr_perm_S;
                       ndrange=(gbl.S_nnz, M))
            KernelAbstractions.synchronize(backend)
            end
            @_gpu_phase "sparse factorization" _factor_chunks!(gbl.cudss_S_solver_batched)
            @_gpu_phase "sparse solve" _execute_chunks!("solve", gbl.cudss_S_solver_batched)
            dv = gbl.S_sol_buf
        else
            # 5e. Multi-RHS solve with frozen P
            copyto!(gbl.sf_P_rhs, gbl.schur_rhs_batched)
            @_gpu_phase "sparse solve" ds_execute!("solve", gbl.sf_P_solver, gbl.sf_P_sol, gbl.sf_P_rhs; asynchronous=false)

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
        @_gpu_phase "back-substitution" begin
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
    ps::PowerSystem,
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
    integrator::Union{Nothing,Symbol} = nothing,
    event_be_steps::Integer = 0,
    result::Bool = false,
    scenario_ids = nothing,
)
    integrator, use_cn, n_event_be, hstep = _resolve_gpu_integrator(integrator, event_be_steps, dt)
    dyn     = ps.dynamic::PowerSystemDynamics
    _check_gpu_events(ps, "integrate_gpu_shared_multi")
    L       = dyn.layout::SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim
    @assert length(fault_buses) == M
    @assert length(rfaults) == M

    nsteps, tvec = _time_grid(tf, dt)
    step_on  = Int(round(ton / dt))
    step_off = Int(round(toff / dt))
    result_context = result ? _result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator, event_be_steps=n_event_be, solver=:gpu_shared_multi);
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

    backend = gbl.backend
    rec = @_gpu_phase "output allocation" GpuRecorder(backend, sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    # Factor P at the initial (pre-fault) state
    _factor_shared_P_gpu!(gbl, dyn, L, hstep)

    # Precompute per-scenario Woodbury columns
    @_gpu_phase "fault update (Woodbury)" _precompute_woodbury_multi_gpu!(gbl, fault_buses, rfaults)
    fault_jac_vr_pos, fault_jac_vi_pos = _precompute_per_scenario_jac_diag!(gbl, fault_buses)

    # All faults start inactive
    fill!(gbl.sf_fault_active_gpu, false)

    be_left = 0
    for k in 1:nsteps
        cn_step = use_cn && be_left == 0
        be_left > 0 && (be_left -= 1)
        hk = cn_step ? hstep : dt
        @_gpu_phase "step setup (anchor, predictor)" begin
        cn_step && _residual_all_scenarios_gpu!(gbl, dyn, L)
        copyto!(gbl.zold, gbl.z)
        cn_step && _cn_anchor_add_gpu!(gbl, dt)
        end

        ok = _newton_step_shared_multi_gpu!(gbl, dyn, L, hk,
            fault_jac_vr_pos, fault_jac_vi_pos; tol=newton_tol)
        check_newton(ok, tvec[k + 1], "GPU shared-multi time step")

        @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, k + 1)

        # Event handling: all scenarios share the same ton/toff
        if k == step_on
            _mark_result_event!(result_context, k)
            be_left = n_event_be
            fill!(gbl.sf_fault_active_gpu, true)
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_shared_multi_gpu!(gbl, dyn, L, 0.0,
                fault_jac_vr_pos, fault_jac_vi_pos; tol=newton_tol)
            check_newton(ok, tvec[k + 1], "GPU shared-multi dt=0 event re-solve")
        elseif k == step_off
            _mark_result_event!(result_context, k)
            be_left = n_event_be
            fill!(gbl.sf_fault_active_gpu, false)
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_shared_multi_gpu!(gbl, dyn, L, 0.0,
                fault_jac_vr_pos, fault_jac_vi_pos; tol=newton_tol)
            check_newton(ok, tvec[k + 1], "GPU shared-multi dt=0 event re-solve")
        end
    end

    return _result_output((@_gpu_phase "output download" _recorder_output(rec, tvec)), result_context;
                                    final_time=tvec[end])
end

# Modified Newton on the GPU (see `JacobianReuse`): the batched
# factorization is kept across Newton iterations and time steps and is
# refreshed when an iteration contracts the residual by less than `reuse.rho`,
# after `reuse.max_stale` solves, or when `dt` differs from the factorization's
# (dt = 0 event re-solves, and the step after them). The decision is global for
# the batch: one norm over all scenarios, and the uniform batched factorization
# is refreshed for all of them. On failure the step is retried from its initial
# guess with full Newton. `reuse.enabled = false` is full Newton.
function _newton_with_retry!(loop!, gbl::GpuBatchedLayout, reuse::JacobianReuse,
                             zstart::Union{Nothing,AbstractMatrix{Float64}})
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
    dyn::PowerSystemDynamics,
    L::SimulationLayout,
    dt::Float64;
    itermax::Int = 30,
    tol::Float64 = 1e-10,
    reuse::JacobianReuse = JacobianReuse(false),
    zstart::Union{Nothing,AbstractMatrix{Float64}} = nothing,
)
    return _newton_with_retry!(gbl, reuse, zstart) do use_reuse
        _newton_loop_schur_cudss_gpu!(gbl, dyn, L, dt, reuse, use_reuse, itermax, tol)
    end
end

function _newton_loop_schur_cudss_gpu!(gbl::GpuBatchedLayout, dyn::PowerSystemDynamics,
                                       L::SimulationLayout, dt::Float64,
                                       reuse::JacobianReuse, use_reuse::Bool,
                                       itermax::Int, tol::Float64)
    M       = gbl.M
    sys_dim = gbl.sys_dim
    n_red   = gbl.S_n
    S_nnz   = gbl.S_nnz
    backend = gbl.backend

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))

    stale = 0
    norm_prev = Inf

    for iter in 1:itermax
        # 1. Residual + backward Euler
        @_gpu_phase "residual" _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)

        # 2. Convergence check
        norm_f = @_gpu_phase "convergence norm" norm(f_flat)
        norm_f < tol_l2 && return true

        if _needs_refactor(reuse, use_reuse, dt, stale, norm_f, norm_prev)
            # 3. Jacobian + backward Euler scaling
            @_gpu_phase "Jacobian" _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)

            # 4. Extract A/B/C, factor A, solve A⁻¹B (all clusters × all scenarios)
            _schur_extract_and_factor_gpu!(gbl)

            # 4a. Assemble S for ALL scenarios (batched), CSC→CSR, factor
            @_gpu_phase "reduced matrix assembly" begin
            _schur_assemble_S_batched_gpu!(gbl)
            kernel_csr = schur_csc_to_csr_batched_ka!(backend)
            kernel_csr(gbl.S_csr_nzval_batched, gbl.S_nzval_batched, gbl.csc_to_csr_perm_S;
                       ndrange=(S_nnz, M))
            KernelAbstractions.synchronize(backend)
            end
            @_gpu_phase "sparse factorization" _factor_chunks!(gbl.cudss_S_solver_batched)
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
            @_gpu_phase "cluster blocks: LU solve" _batched_lu_solve!(backend, glu.A_packed, fwk, glu.ipiv, wk)
        end

        # 5b. Gather reduced RHS for ALL scenarios (batched)
        @_gpu_phase "reduced right-hand side" begin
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
        end

        # 5e. Batched cuDSS solve with the (possibly reused) factored S
        @_gpu_phase "sparse solve" _execute_chunks!("solve", gbl.cudss_S_solver_batched)

        # 5f. Scatter dv into z for all M scenarios
        @_gpu_phase "back-substitution" begin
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
        end
        stale += 1
        norm_prev = norm_f
    end

    return false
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
    dyn::PowerSystemDynamics,
    L::SimulationLayout,
    dt::Float64;
    itermax::Int = 30,
    tol::Float64 = 1e-10,
    reuse::JacobianReuse = JacobianReuse(false),
    zstart::Union{Nothing,AbstractMatrix{Float64}} = nothing,
)
    return _newton_with_retry!(gbl, reuse, zstart) do use_reuse
        _newton_loop_cudss_gpu!(gbl, dyn, L, dt, reuse, use_reuse, itermax, tol)
    end
end

function _newton_loop_cudss_gpu!(gbl::GpuBatchedLayout, dyn::PowerSystemDynamics,
                                 L::SimulationLayout, dt::Float64,
                                 reuse::JacobianReuse, use_reuse::Bool,
                                 itermax::Int, tol::Float64)
    M       = gbl.M
    sys_dim = gbl.sys_dim
    nnz_J   = size(gbl.J_nzval, 2)
    backend = gbl.backend

    f_flat = reshape(gbl.f, :)
    tol_l2 = tol * sqrt(Float64(sys_dim * M))

    stale = 0
    norm_prev = Inf
    for iter in 1:itermax
        # 1. Residual + backward Euler on GPU
        @_gpu_phase "residual" _beuler_all_scenarios_gpu!(gbl, dyn, L, dt)

        # 2. Convergence check — device-side 2-norm (no full download)
        norm_f = @_gpu_phase "convergence norm" norm(f_flat)
        norm_f < tol_l2 && return true

        if _needs_refactor(reuse, use_reuse, dt, stale, norm_f, norm_prev)
            # 3. Jacobian + backward Euler scaling on GPU
            @_gpu_phase "Jacobian" _beuler_jac_all_scenarios_gpu!(gbl, dyn, L, dt)

            # 4. Batched CSC→CSR permutation (all M scenarios at once)
            kernel = csc_to_csr_batched_ka!(backend)
            kernel(gbl.csr_nzval_batched, gbl.J_nzval, gbl.csc_to_csr_perm;
                   ndrange=(M, nnz_J))
            KernelAbstractions.synchronize(backend)

            # 5. Batched factorization (all M scenarios at once)
            # No ds_update! needed — solver already holds a pointer to
            # csr_nzval_batched, which the kernel updated in-place above.
            @_gpu_phase "sparse factorization" _factor_chunks!(gbl.cudss_solver_batched)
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
        @_gpu_phase "sparse solve" _execute_chunks!("solve", gbl.cudss_solver_batched)

        # 8. Update z from solution: z is (M, sys_dim), sol_buf is (sys_dim, M)
        kernel = _add_sol_to_z_ka!(backend)
        kernel(gbl.z, gbl.sol_buf; ndrange=(M, sys_dim))
        KernelAbstractions.synchronize(backend)
        stale += 1
        norm_prev = norm_f
    end

    return false
end

# -----------------------------------------------------------------------
# integrate_gpu_cudss! — fully GPU-resident with cuDSS direct solve
# -----------------------------------------------------------------------

"""
    integrate_gpu_cudss!(gbl, ps, tf; dt=1/120, newton_tol=1e-10,
                         jacobian_reuse=true, predictor=true,
                         integrator=nothing, event_be_steps=0,
                         save_every=1, save_idxs=:, save_eltype=Float64) -> (tvec, trajs)

GPU-resident batched integration with cuDSS monolithic direct solve.
Zero CPU↔GPU transfers in the Newton loop.

`integrator` (default `:crank_nicolson`, or `:backward_euler`), `event_be_steps`,
`jacobian_reuse` and `predictor` have the meaning of `integrate!`
(modified Newton, linear predictor). The refactorization decision is shared by
all scenarios of the batch. Set both to `false` for full Newton.

Output: `trajs[m]` holds the rows `save_idxs` of scenario `m` at the steps
`1:save_every:nsteps+1`, in `save_eltype`, as in `integrate!`.
Only those values are kept on the device and downloaded once at the end.
"""
function integrate_gpu_cudss!(
    gbl::GpuBatchedLayout,
    ps::PowerSystem,
    tf::Float64;
    dt::Float64 = 1.0 / 120.0,
    newton_tol::Float64 = 1e-10,
    jacobian_reuse::Bool = true,
    predictor::Bool = true,
    save_every::Integer = 1,
    save_idxs = Colon(),
    save_eltype::Type{<:AbstractFloat} = Float64,
    integrator::Union{Nothing,Symbol} = nothing,
    event_be_steps::Integer = 0,
    result::Bool = false,
    scenario_ids = nothing,
)
    integrator, use_cn, n_event_be, hstep = _resolve_gpu_integrator(integrator, event_be_steps, dt)
    dyn     = ps.dynamic::PowerSystemDynamics
    _check_gpu_events(ps, "integrate_gpu_cudss")
    L       = dyn.layout::SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim

    nsteps, tvec = _time_grid(tf, dt)
    result_context = result ? _result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator, event_be_steps=n_event_be, solver=:gpu_cudss)) : nothing

    events = dyn.events
    event_schedule = Tuple{Int,Int,Symbol}[]
    for (ei, ev) in enumerate(events)
        push!(event_schedule, (Int(round(ev.ton / dt)), ei, :on))
        push!(event_schedule, (Int(round(ev.toff / dt)), ei, :off))
    end
    sort!(event_schedule, by = x -> x[1])

    # GPU-resident stored output (see GpuRecorder)
    backend = gbl.backend
    rec = @_gpu_phase "output allocation" GpuRecorder(backend, sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    # Modified Newton + linear predictor, as in `integrate!`.
    reuse = JacobianReuse(jacobian_reuse)
    zstart = jacobian_reuse ? similar(gbl.z) : nothing  # full-Newton retry start
    zprev = predictor ? similar(gbl.z) : nothing        # z_{k-1}
    have_prev = false
    be_left = 0

    try
    sched_idx = 1
    for k in 1:nsteps
        cn_step = use_cn && be_left == 0
        be_left > 0 && (be_left -= 1)
        hk = cn_step ? hstep : dt
        @_gpu_phase "step setup (anchor, predictor)" begin
        cn_step && _residual_all_scenarios_gpu!(gbl, dyn, L)
        copyto!(gbl.zold, gbl.z)
        # Initial guess 2 z_k - z_{k-1} (not across events); zold holds z_k then anchor.
        if predictor
            have_prev && (gbl.z .= 2.0 .* gbl.zold .- zprev)
            copyto!(zprev, gbl.zold)
        end
        cn_step && _cn_anchor_add_gpu!(gbl, dt)
        end

        ok = _newton_step_cudss_gpu!(gbl, dyn, L, hk; tol = newton_tol,
                                     reuse = reuse, zstart = zstart)
        check_newton(ok, tvec[k + 1], "GPU cuDSS time step")
        have_prev = true

        @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, k + 1)

        any_event = false
        while sched_idx <= length(event_schedule) && event_schedule[sched_idx][1] == k
            _, idx, action = event_schedule[sched_idx]
            if action === :on
                activate!(events[idx])
            elseif action === :off
                deactivate!(events[idx])
            end
            any_event = true
            sched_idx += 1
        end

        if any_event
            _mark_result_event!(result_context, k)
            # The equations changed: the factorization is stale and the
            # trajectory is not smooth across the event.
            reuse.dt = NaN
            have_prev = false
            be_left = n_event_be
            copyto!(gbl.event_status, Bool[ev.status for ev in events])
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_cudss_gpu!(gbl, dyn, L, 0.0; tol = newton_tol,
                                         reuse = reuse, zstart = zstart)
            check_newton(ok, tvec[k + 1], "GPU cuDSS dt=0 event re-solve")
        end
    end
    finally
        foreach(deactivate!, events)
    end

    # Single download of the stored output at the end
    return _result_output((@_gpu_phase "output download" _recorder_output(rec, tvec)), result_context;
                                    final_time=tvec[end])
end

# -----------------------------------------------------------------------
# integrate_gpu_schur_cudss! — GPU Schur + cuDSS on S
# -----------------------------------------------------------------------

"""
    integrate_gpu_schur_cudss!(gbl, ps, tf; dt=1/120, newton_tol=1e-10,
                               jacobian_reuse=true, predictor=true,
                               integrator=nothing, event_be_steps=0)

GPU-resident batched integration using Schur-complement reduction.
A_k factored with the batched dense LU, S solved via cuDSS. `integrator`,
`event_be_steps`, `jacobian_reuse`, `predictor` and the output options
(`save_every`, `save_idxs`, `save_eltype`) as in [`integrate_gpu_cudss!`](@ref).
"""
function integrate_gpu_schur_cudss!(
    gbl::GpuBatchedLayout,
    ps::PowerSystem,
    tf::Float64;
    dt::Float64 = 1.0 / 120.0,
    newton_tol::Float64 = 1e-10,
    jacobian_reuse::Bool = true,
    predictor::Bool = true,
    save_every::Integer = 1,
    save_idxs = Colon(),
    save_eltype::Type{<:AbstractFloat} = Float64,
    integrator::Union{Nothing,Symbol} = nothing,
    event_be_steps::Integer = 0,
    result::Bool = false,
    scenario_ids = nothing,
)
    integrator, use_cn, n_event_be, hstep = _resolve_gpu_integrator(integrator, event_be_steps, dt)
    dyn     = ps.dynamic::PowerSystemDynamics
    _check_gpu_events(ps, "integrate_gpu_schur_cudss")
    L       = dyn.layout::SimulationLayout
    M       = gbl.M
    sys_dim = gbl.sys_dim

    nsteps, tvec = _time_grid(tf, dt)
    result_context = result ? _result_context(ps, save_idxs, M, scenario_ids, dt,
        (; dt, requested_tf=tf, integrator, event_be_steps=n_event_be, solver=:gpu_schur_cudss)) : nothing

    events = dyn.events
    event_schedule = Tuple{Int,Int,Symbol}[]
    for (ei, ev) in enumerate(events)
        push!(event_schedule, (Int(round(ev.ton / dt)), ei, :on))
        push!(event_schedule, (Int(round(ev.toff / dt)), ei, :off))
    end
    sort!(event_schedule, by = x -> x[1])

    # GPU-resident stored output (see GpuRecorder)
    backend = gbl.backend
    rec = @_gpu_phase "output allocation" GpuRecorder(backend, sys_dim, M, nsteps, save_idxs, save_every, save_eltype)
    @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, 1)

    copyto!(gbl.zold, gbl.z)

    # Modified Newton + linear predictor, as in `integrate!`.
    reuse = JacobianReuse(jacobian_reuse)
    zstart = jacobian_reuse ? similar(gbl.z) : nothing  # full-Newton retry start
    zprev = predictor ? similar(gbl.z) : nothing        # z_{k-1}
    have_prev = false
    be_left = 0

    try
    sched_idx = 1
    for k in 1:nsteps
        cn_step = use_cn && be_left == 0
        be_left > 0 && (be_left -= 1)
        hk = cn_step ? hstep : dt
        @_gpu_phase "step setup (anchor, predictor)" begin
        cn_step && _residual_all_scenarios_gpu!(gbl, dyn, L)
        copyto!(gbl.zold, gbl.z)
        # Initial guess 2 z_k - z_{k-1} (not across events); zold holds z_k then anchor.
        if predictor
            have_prev && (gbl.z .= 2.0 .* gbl.zold .- zprev)
            copyto!(zprev, gbl.zold)
        end
        cn_step && _cn_anchor_add_gpu!(gbl, dt)
        end

        ok = _newton_step_schur_cudss_gpu!(gbl, dyn, L, hk; tol = newton_tol,
                                           reuse = reuse, zstart = zstart)
        check_newton(ok, tvec[k + 1], "GPU Schur time step")
        have_prev = true

        @_gpu_phase "recorder" _record_gpu!(rec, gbl.z, k + 1)

        any_event = false
        while sched_idx <= length(event_schedule) && event_schedule[sched_idx][1] == k
            _, idx, action = event_schedule[sched_idx]
            if action === :on
                activate!(events[idx])
            elseif action === :off
                deactivate!(events[idx])
            end
            any_event = true
            sched_idx += 1
        end

        if any_event
            _mark_result_event!(result_context, k)
            # The equations changed: the factorization is stale and the
            # trajectory is not smooth across the event.
            reuse.dt = NaN
            have_prev = false
            be_left = n_event_be
            copyto!(gbl.event_status, Bool[ev.status for ev in events])
            copyto!(gbl.zold, gbl.z)
            ok = _newton_step_schur_cudss_gpu!(gbl, dyn, L, 0.0; tol = newton_tol,
                                               reuse = reuse, zstart = zstart)
            check_newton(ok, tvec[k + 1], "GPU Schur dt=0 event re-solve")
        end
    end
    finally
        foreach(deactivate!, events)
    end

    # Single download of the stored output at the end
    return _result_output((@_gpu_phase "output download" _recorder_output(rec, tvec)), result_context;
                                    final_time=tvec[end])
end
