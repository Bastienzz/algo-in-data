#   julia --project=training -t auto scripts/train.jl configs/....toml 
#         [--checkpoint=runs/XXXX-XXXX/last.safetensors]

import TOML

function parse_arguments(args)
    config_path = nothing
    checkpoint = nothing
    for arg in args
        if startswith(arg, "--checkpoint=")
            checkpoint = String(split(arg, "="; limit = 2)[2])
        else
            config_path = arg
        end
    end
    isnothing(config_path) && error("Usage: train.jl CONFIG.toml [--checkpoint=PATH]")
    return config_path, checkpoint
end

const CONFIG_PATH, CHECKPOINT = parse_arguments(ARGS)
const CONFIG = TOML.parsefile(CONFIG_PATH)

if get(get(CONFIG, "training", Dict()), "device", "cpu") == "gpu"
    using CUDA
end

using HomeworkAD
import LinearAlgebra

# Threads (-t auto or -t N to set the number of threads)
Threads.nthreads() > 1 && LinearAlgebra.BLAS.set_num_threads(1)
println("Julia threads: ", Threads.nthreads())

data = get(CONFIG, "data", Dict())
evaluation = get(CONFIG, "evaluation", Dict())
model_config = HomeworkAD.model_config_from_dict(CONFIG["model"])
train_config = HomeworkAD.train_config_from_dict(get(CONFIG, "training", Dict()); seed = get(data, "seed", 42))

println("Model: ", model_config, " (", n_parameters(model_config), " parameters)")
println("Training: ", train_config)

run_experiment(
    model_config,
    train_config;
    name = get(CONFIG, "name", splitext(basename(CONFIG_PATH))[1]),
    years = get(data, "years", 2022:2025),
    checkpoint = CHECKPOINT,
    eval_every = get(evaluation, "every", 1),
    openings = get(evaluation, "openings", 20),
    config_file = CONFIG_PATH,
)