# Linear solvers and GPU

Newton's linear systems often dominate large-network simulation cost. The
default CPU path uses a sparse direct method. On a GPU the whole Newton
iteration can run on the device: residual and Jacobian kernels, sparse
factorization and solve. The device code is written once against
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) and
runs on NVIDIA GPUs (CUDA.jl) and Intel GPUs (oneAPI.jl).

## Choosing the sparse direct solver

For time integration, `linear_solver` selects the sparse direct backend
(including factorizations used by reduced-system solvers):

| backend | where | requires |
|:--|:--|:--|
| `KLUBackend()` | CPU (default) | nothing |
| `SparseDirectSolverBackend()` | CPU, NVIDIA and Intel GPUs | `using SparseDirectSolver` |
| `CUDSSBackend()` | NVIDIA GPUs | `using CUDA, CUDSS` |

```julia
using GradPower, SparseDirectSolver
t, traj = integrate!(dp, sys, 10.0; linear_solver = SparseDirectSolverBackend())
```

`linear_solver` works with every `solver=` choice and with
`integrate_batched!`. SparseDirectSolver.jl is registered: `pkg> add SparseDirectSolver`.

## Running on the GPU

Load the GPU package and a sparse direct solver for it:

| GPU | packages |
|:--|:--|
| NVIDIA | `using CUDA, CUDSS` and/or `using CUDA, SparseDirectSolver` |
| Intel | `using oneAPI, SparseDirectSolver` |

A batch of `M` scenarios is copied to the device once, integrated there, and
the trajectories come back at the end:

```julia
using GradPower, CUDA, CUDSS            # or: using GradPower, oneAPI, SparseDirectSolver

sys = from_psse("examples/ieee9_v33.raw", "examples/ieee9bus_gov.dyr")
build_network!(sys); runpf!(sys)
dp = DynamicProblem(sys); initialize_dynamics!(dp, sys)
add_event!(sys, ContingencyEvent(sys.busmap[7], 0.02, 0.1, 0.2))

gbl = GpuBatchedLayout(dp, sys, 16)                # 16 scenarios on the device
t, trajs = integrate_gpu_cudss!(gbl, sys, 1.0)     # monolithic Newton
# Recreate the batch to compare from the same initial state.
gbl = GpuBatchedLayout(dp, sys, 16)
t, trajs = integrate_gpu_schur_cudss!(gbl, sys, 1.0) # Schur-reduced Newton
```

The integrators keep `cudss` in their names for compatibility; they use
whichever sparse direct solver the layout was built with. Code written for
earlier versions, which reached these functions through
`Base.get_extension(GradPower, :GradPowerCUDAExt)`, still works.

`GpuBatchedLayout` takes two keywords:

- `backend`: the KernelAbstractions backend. The default is the loaded GPU
  package with a usable device (`CUDABackend()` or `oneAPIBackend()`).
  `KernelAbstractions.CPU()` runs the same code on the CPU, which is how the
  device path is tested on machines without a GPU; it is slower than
  `integrate_batched!` and not meant for production.
- `linear_solver`: `CUDSSBackend()` or `SparseDirectSolverBackend()`. Without
  it, an Intel GPU and the CPU backend use SparseDirectSolver, and an NVIDIA GPU
  chooses from the batch size: cuDSS below 128 scenarios, SparseDirectSolver
  from 128 scenarios if it is loaded.

```julia
import KernelAbstractions
gbl = GpuBatchedLayout(dp, sys, 16; backend = KernelAbstractions.CPU(),
                       linear_solver = SparseDirectSolverBackend())
```

SparseDirectSolver's uniform batch keeps getting cheaper per system up to about
1,000 systems. cuDSS has to be split into chunks of 15, and its cost per system
is flat beyond that. On ACTIVSg2000 the full GPU Schur integration ties at 64
scenarios, and SparseDirectSolver is 1.3× faster at 256.

With several GPUs in a node, run one process per GPU and select the device in
each: `CUDA.device!(i)` (0-based), or on Intel
`Base.get_extension(GradPower, :GradPowerOneAPIExt).select_device!(i)`
(1-based). With `ZE_FLAT_DEVICE_HIERARCHY=FLAT` every tile of an Intel Data
Center GPU Max is one device. See [Running on ALCF Aurora and Polaris](alcf_hpc.md).

Like `BatchedLayout`, `GpuBatchedLayout` holds per-scenario states and
parameters (`gbl.z`, `gbl.p`). Scenarios with **different fault buses or
impedances** share one factorization through low-rank updates:

```julia
t, trajs = integrate_gpu_shared_multi!(gbl, sys, 1.0,
                fault_buses, rfaults, 0.1, 0.2)   # one (bus, r) per scenario
```

### Storing less

The GPU integrators take the same output options as `integrate!`:
`save_every`, `save_idxs` and `save_eltype`. Only the selected rows of the
selected steps are kept on the device, and they are downloaded once at the
end:

```julia
net  = sys.dynamic.diff_dim + sys.dynamic.alg_dim
rows = collect(net + 1 : net + 2length(sys.buses))        # bus voltages only
t, V = integrate_gpu_schur_cudss!(gbl, sys, 1.0;
           save_idxs = rows, save_every = 2, save_eltype = Float32)
```

On ACTIVSg2000 (1 s, 256 scenarios) this takes 3.4 s instead of 6.6 s for the
full trajectory. Device memory drops from 5.3 to 3.7 GiB, and the output from
1.9 GB to 0.29 GB.

The GPU integrators support resistive bus faults (`ContingencyEvent` without
`xfault`). If other events are registered (trips, load steps, impedance faults),
they raise an `ArgumentError` rather than silently ignoring them; use the CPU
integrators for those. They accept the same `integrator` (default
`:crank_nicolson`, or `:backward_euler`) and `event_be_steps` options as
`integrate!`.

## When is the GPU faster?

Measured on one Quadro GV100 and a 4× Xeon Gold 6140 server, 1 s with a bus fault,
Jacobian reuse on. These are recorded benchmark results, not measurements
rerun by the documentation build; they depend on hardware, package versions,
solver configuration, and output selection:

| case (unknowns) | scenarios | GPU | CPU (threads) |
|:--|--:|--:|--:|
| ACTIVSg2000 (7.5 k) | 1 | 0.15 s | 0.14 s |
| ACTIVSg2000 | 16 | 0.84 s | 1.5 s |
| ACTIVSg2000 | 64 | 3.5 s | 2.6 s (64) |
| ACTIVSg70k (217 k) | 1 | 0.94 s | 9.3 s |
| ACTIVSg70k | 16 | 18 s | 54 s (16) |
| ACTIVSg70k | 64 | 93 s | 162 s (64) |

As a rule of thumb:
- **Large networks** benefited most in these measurements: one 70 k-bus
  simulation was about 10× faster on the tested GPU.
- **Small and medium networks** in big batches usually run as fast or faster on
  a many-core CPU with `integrate_batched!`.
- **GPU memory** grows with the batch, about 0.33 GiB per ACTIVSg70k scenario.

## Schur reduction

With `solver = :schur` (CPU) or `integrate_gpu_schur_cudss!` (GPU), each Newton
system is solved by first eliminating every device cluster. A cluster is a
machine with its controllers, and its block is small and dense. What remains
is a reduced system whose voltage block retains the network's interbus
coupling pattern. Singular local constraints remain as additional rows and
columns. The eliminable dense blocks are independent, so they batch well on
the GPU. See
[How it works](../theory.md) for the algebra.
