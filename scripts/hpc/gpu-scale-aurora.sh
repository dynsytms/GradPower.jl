#!/bin/bash
# Multi-node / multi-tile data-parallel scaling run on ALCF Aurora: one process
# per GPU tile, 12 per node.
#
# Submit from the GradPower.jl repo root on Flare:
#   qsub -A <project> scripts/hpc/gpu-scale-aurora.sh                      # 1 node, 12 tiles
#   qsub -A <project> -l select=4 -q prod scripts/hpc/gpu-scale-aurora.sh  # 4 nodes, 48 tiles
#
# Env knobs (pass via `qsub -v`):
#   GP_CASE     ieee9 | ieee39 | activsg200 | activsg2000   [ieee39]
#   GP_M        scenarios per tile               [256]
#   GP_METHODS  schur_cudss | shared             [schur_cudss]
#   GP_SECONDS  sustained load window per rank   [15]
#   GP_PPN      processes (tiles) per node       [12]
#   GP_REF      single-tile reference scen/s for the efficiency column
#               (omit to use the fastest rank in this run)
#
#PBS -N gp-gpu-scale
#PBS -q debug
#PBS -l select=1
#PBS -l filesystems=flare
#PBS -l place=scatter
#PBS -l walltime=01:00:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:-$PWD}"

export GRADPOWER_DIR="${GRADPOWER_DIR:-$PWD}"

set +u
source scripts/hpc/aurora_env.sh
set -u
export GP_CASE="${GP_CASE:-ieee39}"
export GP_M="${GP_M:-256}"
export GP_METHODS="${GP_METHODS:-schur_cudss}"
GP_SECONDS="${GP_SECONDS:-15}"
export JULIA_NUM_THREADS=1

# Aurora: 6 GPUs = 12 tiles and 104 cores (208 hardware threads) per node.
# 12 ranks per node, 8 cores per rank; each rank takes tile PALS_LOCAL_RANKID
# (gpu_bench_common.jl select_device!).
PPN="${GP_PPN:-12}"
DEPTH=8
NODES=$(sort -u "${PBS_NODEFILE:-/dev/null}" 2>/dev/null | wc -l)
(( NODES > 0 )) || NODES=1
NRANKS=$(( NODES * PPN ))
export WORLD_SIZE=$NRANKS

JOBID="${PBS_JOBID:-local}"; JOBID="${JOBID%%.*}"
OUTDIR="${BENCH_JSON_DIR:-$GRADPOWER_DIR/benchmarks/results}/scale_${JOBID}"
mkdir -p "$OUTDIR"

echo "== $NODES node(s) x $PPN tiles = $NRANKS ranks; case=$GP_CASE M/tile=$GP_M window=${GP_SECONDS}s =="
sort -u "${PBS_NODEFILE:-/dev/null}" 2>/dev/null || true
echo

[[ -f "$GP_ENV/Manifest.toml" ]] || "$JULIA" --project="$GP_ENV" scripts/hpc/aurora_setup.jl

# Load the packages once so the ranks do not race on precompilation.
"$JULIA" --project="$GP_ENV" -e 'using oneAPI, SparseDirectSolver, GradPower' >/dev/null

mpiexec -n "$NRANKS" --ppn "$PPN" --depth="$DEPTH" --cpu-bind depth \
    "$JULIA" --project="$GP_ENV" scripts/hpc/gpu_bench_mpi.jl --backend oneapi \
        --case "$GP_CASE" --M "$GP_M" --method "$GP_METHODS" \
        --seconds "$GP_SECONDS" --out-dir "$OUTDIR"

echo
"$JULIA" --project="$GP_ENV" scripts/hpc/gpu_scale_report.jl "$OUTDIR" \
    ${GP_REF:+--ref "$GP_REF"}
echo
echo "== per-rank JSON in $OUTDIR =="
