# julia scripts/setup_envs.jl
#         [--gpu]

using Pkg

const ROOT = dirname(@__DIR__)
gpu = "--gpu" in ARGS
environment = joinpath(ROOT, gpu ? "training-gpu" : "training")

Pkg.activate(environment)
Pkg.develop(path = ROOT)
Pkg.add([
    "BenchmarkTools", "LinearAlgebra", "Optimisers", "Printf", "Random",
    "Reversi", "SafeTensors", "Statistics", "TOML",
])
gpu && Pkg.add("CUDA")
Pkg.instantiate()
Pkg.precompile()
println("Environment ready: ", environment, "\nUse it with: julia --project=", relpath(environment, pwd()))
