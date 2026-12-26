#!/bin/bash
# Environment variables for GradPower.jl GPU (oneAPI + SparseDirectSolver) runs on Aurora.
#
# Source this file on a compute node (or in a PBS job) before running Julia.
#
# Overridable env vars:
#   GP_ROOT           project directory on Flare holding the depot and environments
#                     (default /flare/<project>/$USER, <project> from $PBS_ACCOUNT)
#   JULIA_DEPOT_PATH  Julia depot (default $GP_ROOT/.julia); must be on Flare
#   GP_ENV            Julia project holding GradPower + oneAPI + SparseDirectSolver
#                     (default $GP_ROOT/gpenv-aurora); built by aurora_setup.jl
#   GP_CASES_DIR      directory with the ACTIVSg .raw/.dyr cases (optional)

if [[ -z "${GP_ROOT:-}" ]]; then
    if [[ -n "${PBS_ACCOUNT:-}" ]]; then
        export GP_ROOT="/flare/${PBS_ACCOUNT}/${USER}"
    else
        echo "ERROR: set GP_ROOT to your project directory on Flare (e.g. /flare/<project>/$USER)" >&2
        return 1 2>/dev/null || exit 1
    fi
fi

# The depot must be set before the module is loaded: the module derives TMPDIR
# and the Intel compiler cache (NEO_CACHE_DIR) from it. Neither /tmp nor home is
# suitable on Aurora compute nodes.
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-$GP_ROOT/.julia}"
mkdir -p "$JULIA_DEPOT_PATH"

# Julia 1.13 with the oneAPI.jl settings for Aurora: outbound proxy, ONEAPI_LTS=1,
# ZE_FLAT_DEVICE_HIERARCHY=FLAT (every GPU tile is a device: 12 per node),
# NEO_CACHE_PERSISTENT=1 and IGC_DisableSOAPromotion=1.
module use /soft/modulefiles
module load libraries/julia/1.13

export JULIA="${JULIA:-julia}"
export GP_ENV="${GP_ENV:-$GP_ROOT/gpenv-aurora}"
export GP_BACKEND="${GP_BACKEND:-oneapi}"

if [[ "${ZE_FLAT_DEVICE_HIERARCHY:-}" != "FLAT" ]]; then
    echo "WARNING: ZE_FLAT_DEVICE_HIERARCHY is '${ZE_FLAT_DEVICE_HIERARCHY:-unset}', expected FLAT:" >&2
    echo "         the 12-ranks-per-node tile binding assumes one device per tile." >&2
fi
if [[ ! -f "$GP_ENV/Manifest.toml" ]]; then
    echo "NOTE: no Julia environment at $GP_ENV yet; build it once on a compute node:" >&2
    echo "      julia --project=\$GP_ENV scripts/hpc/aurora_setup.jl" >&2
fi
