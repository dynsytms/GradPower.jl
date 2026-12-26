# One-time build of the Aurora GPU Julia environment ($GP_ENV):
# GradPower + oneAPI + SparseDirectSolver. Run on a compute node (the Intel GPU
# runtime is needed to precompile oneAPI.jl):
#
#   source scripts/hpc/aurora_env.sh
#   julia --project=$GP_ENV scripts/hpc/aurora_setup.jl

using Pkg

haskey(ENV, "GP_ENV") || error("GP_ENV is not set: source scripts/hpc/aurora_env.sh first")
gp_env  = ENV["GP_ENV"]
gp_repo = get(ENV, "GRADPOWER_DIR", abspath(joinpath(@__DIR__, "..", "..")))

@info "GradPower checkout: $gp_repo"
@info "Julia environment:  $gp_env"
isfile(joinpath(gp_repo, "Project.toml")) ||
    error("no Project.toml at $gp_repo — set GRADPOWER_DIR to the repo root")

mkpath(gp_env)
Pkg.activate(gp_env)
Pkg.develop(path = gp_repo)
Pkg.add(["oneAPI", "SparseDirectSolver"])
Pkg.instantiate()
Pkg.precompile()

using oneAPI
@info "oneAPI.functional() = $(oneAPI.functional())"
if oneAPI.functional()
    @info "devices: $(length(collect(oneAPI.devices())))"
    using SparseDirectSolver
    using GradPower
    Base.get_extension(GradPower, :GradPowerOneAPIExt) === nothing ?
        error("GradPowerOneAPIExt failed to load") :
        @info "GradPowerOneAPIExt loaded — environment ready"
else
    @warn "oneAPI is not functional here — are you on a compute node?"
end
