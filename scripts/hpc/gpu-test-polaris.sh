#!/bin/bash
# GPU test suite (test/test_gpu_backend.jl, test_gpu_results.jl, test_lockstep.jl,
# test_batched_lu_ka.jl) on ALCF Polaris (A100, CUDA).
#
# Submit from the GradPower.jl repo root:
#   qsub -A <alloc> scripts/hpc/gpu-test-polaris.sh
#
#PBS -A GridFM
#PBS -N gp-gpu-test
#PBS -q debug
#PBS -l select=1:system=polaris
#PBS -l filesystems=home
#PBS -l place=scatter
#PBS -l walltime=01:00:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:-$PWD}"

export GRADPOWER_DIR="${GRADPOWER_DIR:-$PWD}"

# env + idempotent provisioning; aborts the job (set -e) if it cannot complete
set +u
source scripts/hpc/polaris_bootstrap.sh
set -u

echo "== node: $(hostname) =="
nvidia-smi -L || true
echo

"${JULIA:-julia}" --project="$GP_ENV" scripts/hpc/gpu_test.jl
