# Running on ALCF Aurora and Polaris

GradPower's GPU integrators run on the Intel GPUs of Aurora (through
oneAPI.jl) and on the NVIDIA A100s of Polaris (through CUDA.jl). This guide
covers the set-up on each machine and the PBS scripts in `scripts/hpc/`.
`<project>` is your allocation and `<user>` your user name throughout.

| | Aurora | Polaris |
|:--|:--|:--|
| GPUs per node | 6 Intel Data Center GPU Max 1550 = 12 tiles | 4 NVIDIA A100 (40 GB) |
| Julia GPU package | `oneAPI` | `CUDA` |
| sparse direct solver | `SparseDirectSolver` | `CUDSS` and/or `SparseDirectSolver` |
| project file system | Flare (`/flare/<project>`) | Eagle (`/eagle/<project>`) |
| PBS `filesystems` | `flare` | `home:eagle` |
| processes per node | 12, one per tile | 4, one per GPU |

Both machines run PBS. Compute nodes reach the internet only through the
proxy `http://proxy.alcf.anl.gov:3128`, which package installation needs.
Build the Julia environment in a job on a compute node: the GPU packages
are compiled against the driver they find there.

## Aurora

### Environment

`scripts/hpc/aurora_env.sh` sets everything up. Source it in a job, from the
repository root:

```sh
export GP_ROOT=/flare/<project>/<user>     # holds the Julia depot and the environment
source scripts/hpc/aurora_env.sh
```

It does the following:

- sets `JULIA_DEPOT_PATH=$GP_ROOT/.julia` **before** loading the module. The
  module derives its temporary directory and the Intel compiler cache from the
  depot; the home file system and `/tmp` are not suitable on compute nodes;
- loads Julia 1.13 with `module use /soft/modulefiles` and
  `module load libraries/julia/1.13`. The module sets the proxy and the
  oneAPI.jl settings for Aurora, among them `ONEAPI_LTS=1` and
  `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, which makes each of the 12 tiles of a node
  its own device;
- sets `GP_ENV=$GP_ROOT/gpenv-aurora`, the Julia project used by the scripts.

Build that project once, on a compute node:

```sh
julia --project=$GP_ENV scripts/hpc/aurora_setup.jl
```

This installs GradPower from the checkout together with `oneAPI` and
`SparseDirectSolver`, and checks that the GPU extension loads. The job
scripts below run this step themselves when `$GP_ENV` does not exist yet.

### Jobs

Submit from the repository root on Flare:

```sh
qsub -A <project> scripts/hpc/gpu-test-aurora.sh       # GPU test suite, one node
qsub -A <project> scripts/hpc/gpu-scale-aurora.sh      # throughput, 12 tiles of one node
qsub -A <project> -l select=4 -q debug-scaling scripts/hpc/gpu-scale-aurora.sh
qsub -A <project> -v SWEEP=scripts/sweeps/ieee39_pilot.toml,OUT=/flare/<project>/<user>/datasets/runs/pilot \
     scripts/hpc/gen-aurora-gpu.sh                      # GPU data generation
```

The scaling and data-generation scripts start one process per tile:

```sh
mpiexec -n $((NODES * 12)) --ppn 12 --depth=8 --cpu-bind depth julia --project=$GP_ENV ...
```

Each process takes the tile whose index is its rank within the node
(`PALS_LOCAL_RANKID`). The launcher tells a process its rank but not the
number of processes, so the scripts export `WORLD_SIZE`; do the same in your
own launch lines when a script divides work by rank.

### What to expect

- **Start-up.** A process compiles its GPU kernels on first use, about 100 s
  for the Schur integrator. In our runs the persistent compiler cache
  (`NEO_CACHE_PERSISTENT=1`) did not shorten this. Every process pays it, so
  short jobs are dominated by it.
- **Small sweeps are faster on the CPU.** A 64-scenario IEEE 39 sweep took
  15 s on one CPU core and about two minutes on a tile, nearly all of it
  compilation.
- **Small networks are faster on the node's CPU cores.** Measured per node,
  scenarios per second for 1 s of simulated time (GPU: Schur integrator with
  SparseDirectSolver, one process per tile; CPU: `integrate_batched!` with KLU,
  one single-threaded process per core):

  | case (unknowns) | 12 tiles | 104 CPU cores |
  |:--|--:|--:|
  | IEEE 39 (238) | 8,800 | 31,800 |
  | ACTIVSg200 (970) | 3,700 | 6,600 |
  | ACTIVSg2000 (7.5 k) | 390 | 340 |

  The tiles overtake the CPU cores at about 2,000 buses. On ACTIVSg70k one
  tile integrating 32 scenarios together did the work of about 30 cores of a
  fully loaded node. These are recorded results for one software version and
  one batch size per case, not rerun by the documentation build.
- **Scaling over tiles and nodes is close to linear**, as the processes are
  independent: 95–99 % of 192 times one tile on 16 nodes.
- **Free device arrays before a process exits.** With oneAPI.jl 2.12 a process
  that still holds device arrays can crash while Julia exits, after its work
  is done. Under `mpiexec` the launcher then stops the other processes of the
  job, which may not have finished. `generate_dynamics.jl` avoids this; in
  your own scripts end with
  `GC.gc(true); GC.gc(true); oneAPI.synchronize(); GC.gc(true)`.
- **Queues.** `debug` takes 1–2 nodes, `debug-scaling` 2–256 nodes, both for
  up to one hour and one job per user; `prod` starts at 256 nodes.

## Polaris

### Environment

`scripts/hpc/polaris_bootstrap.sh` provisions what a run needs and is sourced
by the job scripts. On first use it downloads the cuDSS library and builds the
Julia project `$GP_ENV` (GradPower, `CUDA`, `CUDSS`); afterwards it only checks
that both are in place. It is controlled by environment variables:

| variable | meaning | default |
|:--|:--|:--|
| `JULIA` | Julia executable | `julia` from the `julia` module |
| `GP_ENV` | Julia project of the GPU runs | `~/gpenv` |
| `CUDSS_ROOT` | unpacked cuDSS library | under `~/cudss` |
| `JULIA_DEPOT_PATH` | Julia depot | `~/.julia` |

The Polaris modules provide Julia up to 1.12. GradPower is developed on Julia
1.13; install it with [juliaup](https://github.com/JuliaLang/juliaup) under
your project directory and point `JULIA` at it. Keeping the depot and the
environment on Eagle rather than in the home directory avoids the home quota:

```sh
export JULIA=/eagle/<project>/<user>/opt/juliaup/bin/julia
export JULIA_DEPOT_PATH=/eagle/<project>/<user>/.julia
export GP_ENV=/eagle/<project>/<user>/gpenv
```

To use SparseDirectSolver on the A100s as well (with the Schur integrator it
is the faster solver for batches of more than about 128 scenarios), add it to
the environment once:

```sh
$JULIA --project=$GP_ENV -e 'using Pkg; Pkg.add("SparseDirectSolver")'
```

### Jobs

Submit from the repository root:

```sh
qsub -A <project> scripts/hpc/gpu-test-polaris.sh      # GPU test suite, one node
qsub -A <project> scripts/hpc/gpu-scale-polaris.sh     # throughput, 2 nodes = 8 GPUs
qsub -A <project> -v SWEEP=scripts/sweeps/ieee39_pilot.toml,OUT=/eagle/<project>/<user>/datasets/runs/pilot \
     scripts/hpc/gen-polaris-gpu.sh                     # GPU data generation
```

Pass the variables above with `-v` (for example
`-v JULIA=...,GP_ENV=...,JULIA_DEPOT_PATH=...`) when they are not the defaults,
and add `-l filesystems=home:eagle` when any of them is on Eagle: the test and
scaling scripts request the home file system only.
The scripts start one process per GPU, 4 per node:

```sh
mpiexec -n $((NODES * 4)) --ppn 4 --depth=8 --cpu-bind depth julia --project=$GP_ENV ...
```

### What to expect

- **Queues.** `debug` takes 1–2 nodes and `debug-scaling` up to 10, both for
  up to one hour; `prod` starts at 10 nodes. `preemptable` jobs have low
  priority and can wait for hours.
- **On several nodes, launch Julia through a script.** The launcher copies the
  executable named on the `mpiexec` line to the other nodes of the job. A
  copied Julia binary cannot find its libraries there
  (`error while loading shared libraries: libjulia.so`), and a copied juliaup
  launcher cannot find its configuration. A script that only does
  `exec /path/to/julia "$@"` works: point `JULIA` at such a script on the
  project file system.
- **Do not share a Julia depot with a machine that has no GPU.** CUDA.jl
  records at precompilation whether an NVIDIA driver is present. A depot that
  is also used on CPU-only nodes (a login node, or another cluster mounting the
  same file system) can end up with a cache built without a driver, and
  CUDA.jl then fails on the GPU nodes with "CUDA_Runtime_jll was precompiled
  without an NVIDIA driver". Use a separate `JULIA_DEPOT_PATH` per kind of
  machine.

## Choosing a batch size and a solver

The GPU integrators and their options are described in
[Linear solvers and GPU](solvers_gpu.md); data generation on GPUs in
[Generating training data](datasets.md). Throughput grows with the batch size
until the device saturates, and the best settings depend on the network size,
so measure before a long run:

```sh
julia --project=$GP_ENV scripts/hpc/gpu_bench_single.jl --case ieee39 \
      --M 16,64,256,1024 --methods schur_cudss,shared --solver sds
```

`--profile true` adds a breakdown of where the time goes (sparse solve,
factorization, cluster blocks, output download) for each batch size.

## Moving data

Write datasets to the project file system (Flare or Eagle), not to the home
directory. The data-generation scripts stripe the output directory over four
Lustre targets (`lfs setstripe -c 4`, changed with `STRIPE_COUNT`) before the
shards are created, and write one HDF5 file per process plus a
`manifest.json` with the size and SHA-256 of every shard.

For transfers, use [Globus](https://www.globus.org): the ALCF collections
for Eagle and Flare move data between the two file systems, or to another
site, without passing through a login node, and verify checksums. Compare the
SHA-256 values of the manifest after a transfer.
