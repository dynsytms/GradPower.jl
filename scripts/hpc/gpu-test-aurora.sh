#!/bin/bash
# GPU test suite (test/test_gpu_backend.jl, test_gpu_results.jl, test_lockstep.jl,
# test_batched_lu_ka.jl) on ALCF Aurora (Intel Data Center GPU Max, oneAPI).
#
# Submit from the GradPower.jl repo root on Flare:
#   qsub -A <project> scripts/hpc/gpu-test-aurora.sh
#
#PBS -N gp-gpu-test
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

echo "== node: $(hostname) =="
[[ -f "$GP_ENV/Manifest.toml" ]] || "$JULIA" --project="$GP_ENV" scripts/hpc/aurora_setup.jl

"$JULIA" --project="$GP_ENV" scripts/hpc/gpu_test.jl
