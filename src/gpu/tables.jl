# Device copies of the struct-of-arrays device tables used by the batched kernels.

# Devices on the same bus add into the same Jacobian entries (the bus's
# 2x2 network diagonal block). A GPU kernel with one thread per device would
# race on those `+=`, so the Jacobian kernels run once per layer: layer r holds
# the r-th device of every bus (in table order), hence distinct buses within
# a launch, and each bus's entries accumulate in table order as on the CPU.
function _bus_layers(backend::KernelAbstractions.Backend, bus::AbstractVector)
    layers = Vector{Vector{Int32}}()
    seen = Dict{Int,Int}()
    for k in eachindex(bus)
        r = seen[Int(bus[k])] = get(seen, Int(bus[k]), 0) + 1
        r > length(layers) && push!(layers, Int32[])
        push!(layers[r], Int32(k))
    end
    out = typeof(_to_device(backend, Int32[]))[]
    for l in layers
        push!(out, _to_device(backend, l))
    end
    return out
end

# -----------------------------------------------------------------------
# GPU copies of SoA table arrays needed for KA kernel dispatch
# -----------------------------------------------------------------------

struct GpuGenrouArrays{VI32, MI32, VB}
    n::Int
    diff_ptr::VI32
    alg_ptr::VI32
    ctrl_ptr::VI32
    par_ptr::VI32
    bus::VI32
    online::VB
    jac_pos::MI32
    has_gov::VB
    has_exc::VB
    pm_idx::VI32
end

GpuGenrouArrays(backend::KernelAbstractions.Backend, t::GenrouTable) =
    GpuGenrouArrays(t.n,
                    _to_device(backend, t.diff_ptr),
                    _to_device(backend, t.alg_ptr),
                    _to_device(backend, t.ctrl_ptr),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.bus),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos),
                    _to_device(backend, t.has_gov),
                    _to_device(backend, t.has_exc),
                    _to_device(backend, t.pm_idx))

struct GpuZIPLoadArrays{VI32, MI32, VB}
    n::Int
    bus::VI32
    par_ptr::VI32
    online::VB
    jac_pos::MI32
    jac_layers::Vector{VI32}  # see `_bus_layers`
end

GpuZIPLoadArrays(backend::KernelAbstractions.Backend, t::ZIPLoadTable) =
    GpuZIPLoadArrays(t.n,
                    _to_device(backend, t.bus),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos),
                    _bus_layers(backend, t.bus))

struct GpuStaticGenArrays{VI32, MI32, VI8, VB}
    n::Int
    vr_idx::VI32
    alg_ptr::VI32
    par_ptr::VI32
    bus_type::VI8
    regulating::VB
    online::VB
    jac_pos::MI32
    jac_layers::Vector{VI32}  # see `_bus_layers`
end

GpuStaticGenArrays(backend::KernelAbstractions.Backend, t::StaticGenTable) =
    GpuStaticGenArrays(t.n,
                    _to_device(backend, t.vr_idx),
                    _to_device(backend, t.alg_ptr),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.bus_type),
                    _to_device(backend, t.regulating),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos),
                    _bus_layers(backend, t.vr_idx))

# -----------------------------------------------------------------------
# GPU copies of SoA controller table arrays (phase 14c D1)
# -----------------------------------------------------------------------

struct GpuIEESGOArrays{VI32, MI32, VB}
    n::Int
    diff_ptr::VI32
    alg_ptr::VI32
    par_ptr::VI32
    w_idx::VI32
    online::VB
    jac_pos::MI32
end

GpuIEESGOArrays(backend::KernelAbstractions.Backend, t::IEESGOTable) =
    GpuIEESGOArrays(t.n,
                    _to_device(backend, t.diff_ptr),
                    _to_device(backend, t.alg_ptr),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.w_idx),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos))

struct GpuTGOV1Arrays{VI32, MI32, VB}
    n::Int
    diff_ptr::VI32
    alg_ptr::VI32
    par_ptr::VI32
    w_idx::VI32
    online::VB
    jac_pos::MI32
end

GpuTGOV1Arrays(backend::KernelAbstractions.Backend, t::TGOV1Table) =
    GpuTGOV1Arrays(t.n,
                    _to_device(backend, t.diff_ptr),
                    _to_device(backend, t.alg_ptr),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.w_idx),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos))

struct GpuSEXSArrays{VI32, MI32, VB}
    n::Int
    diff_ptr::VI32
    par_ptr::VI32
    vr_idx::VI32
    vs_idx::VI32
    online::VB
    jac_pos::MI32
end

GpuSEXSArrays(backend::KernelAbstractions.Backend, t::SEXSTable) =
    GpuSEXSArrays(t.n,
                    _to_device(backend, t.diff_ptr),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.vr_idx),
                    _to_device(backend, t.vs_idx),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos))

struct GpuESDC1AArrays{VI32, MI32, VB}
    n::Int
    diff_ptr::VI32
    par_ptr::VI32
    vr_idx::VI32
    vs_idx::VI32
    online::VB
    jac_pos::MI32
end

GpuESDC1AArrays(backend::KernelAbstractions.Backend, t::ESDC1ATable) =
    GpuESDC1AArrays(t.n,
                    _to_device(backend, t.diff_ptr),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.vr_idx),
                    _to_device(backend, t.vs_idx),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos))

struct GpuIEEESTArrays{VI32, MI32, VB}
    n::Int
    diff_ptr::VI32
    alg_ptr::VI32
    par_ptr::VI32
    w_idx::VI32
    online::VB
    jac_pos::MI32
end

GpuIEEESTArrays(backend::KernelAbstractions.Backend, t::IEEESTTable) =
    GpuIEEESTArrays(t.n,
                    _to_device(backend, t.diff_ptr),
                    _to_device(backend, t.alg_ptr),
                    _to_device(backend, t.par_ptr),
                    _to_device(backend, t.w_idx),
                    _to_device(backend, t.online),
                    _to_device(backend, t.jac_pos))
