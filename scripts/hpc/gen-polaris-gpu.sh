#!/bin/bash
# GPU-batched dynamic-stability data generation on ALCF Polaris: one process per
# A100 (4 per node), each integrating batches of fault scenarios on its GPU
# (generate_dynamics.jl --device cuda).
#
# Submit from the GradPower.jl repo root:
#   qsub -A <project> -v SWEEP=scripts/sweeps/ieee39_pilot.toml,OUT=/eagle/<project>/<user>/datasets/runs/pilot \
#        scripts/hpc/gen-polaris-gpu.sh
#
# Env knobs (pass via `qsub -v`):
#   SWEEP        sweep TOML                          [scripts/sweeps/example.toml]
#   OUT          output root (required), on Eagle
#   BATCH_SIZE   scenarios per batch per GPU         [64]
#   SOLVER       default | cudss | sds               [default]
#   STRIPE_COUNT Lustre stripe count of the shards   [4]
#
#PBS -N dynstab-gen-gpu
#PBS -q debug
#PBS -l select=1:system=polaris
#PBS -l filesystems=home:eagle
#PBS -l place=scatter
#PBS -l walltime=01:00:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:-$PWD}"

export GRADPOWER_DIR="${GRADPOWER_DIR:-$PWD}"
SWEEP="${SWEEP:-scripts/sweeps/example.toml}"
: "${OUT:?set OUT to the output root on Eagle}"
BATCH_SIZE="${BATCH_SIZE:-64}"

set +u
source scripts/hpc/polaris_bootstrap.sh
set -u
export DYNSTAB_OUTPUT_ROOT="$OUT"
export DYNSTAB_MACHINE=polaris
export JULIA_NUM_THREADS=1

# Polaris: 4 A100 + 32 CPU cores per node: 4 ranks per node, 8 cores per rank.
PPN=4
DEPTH=8
NODES=$(sort -u "${PBS_NODEFILE:-/dev/null}" 2>/dev/null | wc -l)
(( NODES > 0 )) || NODES=1
NRANKS=$(( NODES * PPN ))
export WORLD_SIZE=$NRANKS      # Cray PALS sets the rank of a process but not the number of processes

# One HDF5 shard per rank; stripe the output directory before the files exist.
mkdir -p "$OUT"
lfs setstripe -c "${STRIPE_COUNT:-4}" "$OUT" 2>/dev/null || echo "NOTE: lfs setstripe failed on $OUT (not Lustre?)"
cp "$SWEEP" "$OUT/sweep.toml"

# The Julia module of Polaris sets preferences that point HDF5.jl at a Cray HDF5
# library, which is not present on every compute node: use the library of HDF5_jll.
"${JULIA:-julia}" --project="$GP_ENV" -e 'using Pkg; Pkg.add(["HDF5", "HDF5_jll", "Preferences", "SHA", "TOML"]; io = devnull)
    using Preferences
    delete_preferences!(Base.UUID("f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f"), "libhdf5", "libhdf5_hl"; block_inheritance = true, force = true)
    delete_preferences!(Base.UUID("0234f1f7-429e-5d53-9886-15a909be8d59"), "libhdf5_path", "libhdf5_hl_path"; block_inheritance = true, force = true)' >/dev/null
"${JULIA:-julia}" --project="$GP_ENV" -e 'using HDF5, CUDA, CUDSS, GradPower' >/dev/null

echo "Generating: sweep=$SWEEP -> $OUT with $NRANKS ranks ($NODES node(s), $PPN GPUs per node), batch size $BATCH_SIZE"
mpiexec -n "$NRANKS" --ppn "$PPN" --depth="$DEPTH" --cpu-bind depth \
    "${JULIA:-julia}" --project="$GP_ENV" scripts/generate_dynamics.jl "$SWEEP" \
        --device cuda --batch-size "$BATCH_SIZE" --solver "${SOLVER:-default}"

"${JULIA:-julia}" --project="$GP_ENV" scripts/generate_dynamics.jl "$SWEEP" --manifest-only
echo "== manifest: $OUT/manifest.json =="
