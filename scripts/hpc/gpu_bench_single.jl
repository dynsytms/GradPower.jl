# Single-device batch-size sweep (NVIDIA through CUDA.jl, Intel through oneAPI.jl)
#
#   source scripts/hpc/polaris_env.sh        # or scripts/hpc/aurora_env.sh
#   julia --project=$GP_ENV scripts/hpc/gpu_bench_single.jl \
#         --case ieee39 --M 1,16,64,256,1024,2048 --methods schur_cudss,cpu
#
# Options (defaults in brackets):
#   --backend  auto | cuda | oneapi | cpu          [auto; env GP_BACKEND]
#              (auto: CUDA.jl if installed, else oneAPI.jl, else the
#              KernelAbstractions CPU backend)
#   --case     ieee9 | ieee39 | activsg200 | activsg2000 | activsg70k  [ieee39]
#              (ACTIVSg files are read from $GP_CASES_DIR, default examples/)
#   --M        comma-separated batch sizes         [1,16,64,256,1024,2048]
#   --methods  schur_cudss | shared | cpu (csv)    [schur_cudss]
#   --solver   default | cudss | sds | klu         [default; env GP_SOLVER]
#              (sds = SparseDirectSolver.jl; default = cuDSS or SDS by batch size
#              on CUDA, SDS on oneAPI, KLU for the cpu method)
#   --tfinal   simulated seconds                   [1.0]
#   --dt       backward-Euler step                 [0.008333333333333333]
#   --reps     timed repetitions per point         [3]
#   --warmup   untimed repetitions per point       [1]
#   --cpu-max-M largest M to run on the CPU path   [256]
#   --out      results JSON                        [$BENCH_JSON_DIR/gpu_bench_single_<case>.json]
#   --profile  true | false: after timing each point, one more run with the
#              per-phase timers of the integrators (GradPower.gpu_profile!);
#              the breakdown is printed and stored under "phases"   [false]


using Pkg
haskey(ENV, "GP_ENV") && Pkg.activate(ENV["GP_ENV"])

include(joinpath(@__DIR__, "gpu_bench_common.jl"))

const BACKEND_ARG = requested_backend(ARGS)
if BACKEND_ARG == "cuda"
    using CUDA
    using CUDSS
elseif BACKEND_ARG == "oneapi"
    using oneAPI
end
if needs_sds(BACKEND_ARG, requested_solver(ARGS))
    using SparseDirectSolver
end
init_backend!(BACKEND_ARG)

opts = parse_args(ARGS, Dict(
    "backend" => BACKEND_ARG,
    "case"    => get(ENV, "GP_CASE", "ieee39"),
    "M"       => get(ENV, "GP_M", "1,16,64,256,1024,2048"),
    "solver"  => get(ENV, "GP_SOLVER", "default"),
    "methods" => get(ENV, "GP_METHODS", "schur_cudss"),
    "tfinal"  => "1.0",
    "dt"      => string(1.0 / 120.0),
    "reps"      => "3",
    "warmup"    => "1",
    "cpu-max-M" => "256",
    "out"       => "",
    "profile"   => "false",
))

case    = opts["case"]
Ms      = parse_int_list(opts["M"])
methods = parse_str_list(opts["methods"])
tfinal  = parse(Float64, opts["tfinal"])
dt      = parse(Float64, opts["dt"])
reps    = parse(Int, opts["reps"])
warmup  = parse(Int, opts["warmup"])
cpu_max = parse(Int, opts["cpu-max-M"])
lsolver = linear_solver_backend(opts["solver"])
profile = parse(Bool, opts["profile"])

dev = select_device!()
info = device_info()
println("=== GradPower GPU batch sweep ===")
println("backend=$BACKEND_ARG  case=$case  solver=$(opts["solver"])  methods=$(join(methods, ","))  M=$(join(Ms, ","))  tfinal=$tfinal  dt=$dt  reps=$reps")
println("device[$dev] = $(info.gpu) ($(info.total_mem_gib > 0 ? round(info.total_mem_gib, digits=1) : 0) GiB), $(BACKEND_ARG == "cuda" ? "CUDA " : "")$(info.cuda_runtime)")

ps, dp = build_case(case)
println("sys_dim = $(length(dp.zvec))  (diff=$(ps.dynamic.diff_dim), alg=$(ps.dynamic.alg_dim))")
println()

print_header()
rows = []
skipped = Int[]
for m in methods, M in Ms
    if m == "cpu" && M > cpu_max
        push!(skipped, M)
        continue
    end
    r = bench_point(m, ps, dp, M; tfinal = tfinal, dt = dt, reps = reps, warmup = warmup,
                    linear_solver = lsolver)
    print_row(r)
    if profile && r.ok && m != "cpu"
        wall, phases = profile_point(m, ps, dp, M; tfinal = tfinal, dt = dt, linear_solver = lsolver)
        print_phases(wall, phases)
        r = (; r..., profile_wall_s = wall, phases = [(; p.phase, p.calls, p.seconds) for p in phases])
    end
    flush(stdout)
    push!(rows, r)
end
isempty(skipped) || println("(cpu skipped for M = $(join(skipped, ", ")) — above --cpu-max-M=$cpu_max)")

outdir = get(ENV, "BENCH_JSON_DIR", joinpath(REPO, "benchmarks", "results"))
out = isempty(opts["out"]) ? joinpath(outdir, "gpu_bench_single_$(case).json") : opts["out"]
meta = (; case, tfinal, dt, reps, warmup, solver = opts["solver"],
        sys_dim = length(dp.zvec), nbus = length(ps.buses),
        host = gethostname(),
        jobid = get(ENV, "PBS_JOBID", ""),
        julia = string(VERSION),
        info...)
write_json(out, meta, rows)

ok = [r for r in rows if r.ok]
if !isempty(ok)
    best = ok[argmax([r.scen_per_s_best for r in ok])]
    println()
    println("best: $(best.method) M=$(best.M) -> $(round(best.scen_per_s_best, digits=1)) scenarios/s")
end
