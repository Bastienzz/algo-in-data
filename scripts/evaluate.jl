#   julia --project=training -t auto scripts/evaluate.jl runs/.../best.safetensors
#         [--config=configs/....toml]
#         [--openings=100]
#         [--positions=N]              => random subset of the test set, default 0 = all
#         [--device=cpu]               => if testing on gpu

import TOML
import Random

function parse_arguments(args)
    options = Dict("openings" => "100", "device" => "cpu", "config" => "", "positions" => "0")
    checkpoints = String[]
    for arg in args
        if startswith(arg, "--")
            key, value = split(arg[3:end], "="; limit = 2)
            haskey(options, key) || error("Unknown option --$key")
            options[key] = value
        else
            push!(checkpoints, arg)
        end
    end
    isempty(checkpoints) && error("Usage: evaluate.jl CHECKPOINT... [--config=PATH] [--openings=N] [--positions=N] [--device=cpu|gpu]")
    return checkpoints, options
end

const CHECKPOINTS, OPTIONS = parse_arguments(ARGS)
const DEVICE = Symbol(OPTIONS["device"])

if DEVICE === :gpu
    using CUDA
end

using HomeworkAD
import LinearAlgebra

Threads.nthreads() > 1 && LinearAlgebra.BLAS.set_num_threads(1)

data_section = isempty(OPTIONS["config"]) ? Dict() : get(TOML.parsefile(OPTIONS["config"]), "data", Dict())
years = get(data_section, "years", 1977:2025)
seed = get(data_section, "seed", 42)
openings = parse(Int, OPTIONS["openings"])

println("Julia ", VERSION, ", threads: ", Threads.nthreads(), ", device: ", DEVICE)
println("Preparing data (years $(first(years))–$(last(years)), seed $seed)...")
data = prepare_data(; seed, years)
n_positions = parse(Int, OPTIONS["positions"])
test = 0 < n_positions < length(data.test) ?
    Random.shuffle(Random.Xoshiro(seed), data.test)[1:n_positions] : data.test
println("Test set: ", length(data.test), " positions, ", length(test), " used")

for path in CHECKPOINTS
    player = load_player(path)
    println("\n=== ", path, "  ", player.config, " (", n_parameters(player.config), " parameters)")
    parameters = to_device(DEVICE, player.parameters)
    accuracies = test_accuracies(player.config, parameters, test; device = DEVICE)
    println(HomeworkAD.format_accuracies(accuracies))
    if openings > 0
        println("Games against the bots ($openings openings x 2 colours):")
        evaluate_against(player, default_opponents(); openings, seed)
    end
end
