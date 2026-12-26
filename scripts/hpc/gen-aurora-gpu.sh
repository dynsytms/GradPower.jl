#!/bin/bash
# GPU-batched dynamic-stability data generation on ALCF Aurora: one process per
# GPU tile (12 per node), each integrating batches of fault scenarios on its
# tile (generate_dynamics.jl --device oneapi).
#
# Submit from the GradPower.jl repo root on Flare:
#   qsub -A <project> -v SWEEP=scripts/sweeps/ieee39_pilot.toml,OUT=/flare/<project>/<user>/datasets/runs/pilot \
#        scripts/hpc/gen-aurora-gpu.sh
#
# Env knobs (pass via `qsub -v`):
#   SWEEP        sweep TOML                          [scripts/sweeps/example.toml]
#   OUT          output root (required), on Flare
#   BATCH_SIZE   scenarios per batch per tile        [64]
#   GP_PPN       processes (tiles) per node          [12]
#   STRIPE_COUNT Lustre stripe count of the shards   [4]
#
#PBS -N dynstab-gen-gpu
#PBS -q debug
#PBS -l select=1
#PBS -l filesystems=flare
#PBS -l place=scatter
#PBS -l walltime=01:00:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:-$PWD}"

export GRADPOWER_DIR="${GRADPOWER_DIR:-$PWD}"
SWEEP="${SWEEP:-scripts/sweeps/example.toml}"
: "${OUT:?set OUT to the output root on Flare}"
BATCH_SIZE="${BATCH_SIZE:-64}"

set +u
source scripts/hpc/aurora_env.sh
set -u
export DYNSTAB_OUTPUT_ROOT="$OUT"
export DYNSTAB_MACHINE=aurora
export JULIA_NUM_THREADS=1

PPN="${GP_PPN:-12}"
DEPTH=8
NODES=$(sort -u "${PBS_NODEFILE:-/dev/null}" 2>/dev/null | wc -l)
(( NODES > 0 )) || NODES=1
NRANKS=$(( NODES * PPN ))
export WORLD_SIZE=$NRANKS      # Cray PALS sets the rank of a process but not the number of processes

# One HDF5 shard per rank; stripe the output directory before the files exist.
mkdir -p "$OUT"
lfs setstripe -c "${STRIPE_COUNT:-4}" "$OUT" 2>/dev/null || echo "NOTE: lfs setstripe failed on $OUT (not Lustre?)"
cp "$SWEEP" "$OUT/sweep.toml"

[[ -f "$GP_ENV/Manifest.toml" ]] || "$JULIA" --project="$GP_ENV" scripts/hpc/aurora_setup.jl
"$JULIA" --project="$GP_ENV" -e 'using Pkg; Pkg.add(["HDF5", "SHA", "TOML"]; io = devnull); using HDF5, oneAPI, SparseDirectSolver, GradPower' >/dev/null

echo "Generating: sweep=$SWEEP -> $OUT with $NRANKS ranks ($NODES node(s), $PPN tiles per node), batch size $BATCH_SIZE"
mpiexec -n "$NRANKS" --ppn "$PPN" --depth="$DEPTH" --cpu-bind depth \
    "$JULIA" --project="$GP_ENV" scripts/generate_dynamics.jl "$SWEEP" \
        --device oneapi --batch-size "$BATCH_SIZE"

"$JULIA" --project="$GP_ENV" scripts/generate_dynamics.jl "$SWEEP" --manifest-only
echo "== manifest: $OUT/manifest.json =="
