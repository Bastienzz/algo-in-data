# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

import Reversi
import SafeTensors

struct Player{C <: ModelConfig, P} <: Reversi.Player
    config::C
    parameters::P
end

function Reversi.get_move(player::Player, game::Reversi.ReversiGame)
    moves = Reversi.valid_moves(game)

    if isempty(moves)
        return nothing
    end

    # Both models receive the 8 × 8 × 3 board: my discs, opponent's discs, legal moves
    scores = reshape(predict(player.config, game_to_input(game), player.parameters), 8, 8)
    return argmax(move -> scores[move.row, move.col], moves)
end


model_type(::TransformerConfig) = "transformer"
model_type(::MLPConfig) = "mlp"
const MODEL_TYPES = Dict("transformer" => TransformerConfig, "mlp" => MLPConfig)

function config_to_metadata(config::ModelConfig)
    metadata = Dict("model" => model_type(config))
    for field in fieldnames(typeof(config))
        metadata[String(field)] = string(getfield(config, field))
    end
    return metadata
end

function config_from_metadata(metadata)
    isnothing(metadata) && throw(ArgumentError(
        "This checkpoint does not say which model it contains: convert it with scripts/convert_checkpoint.jl"))
    T = MODEL_TYPES[metadata["model"]]
    return T(; (field => parse(fieldtype(T, field), metadata[String(field)]) for field in fieldnames(T))...)
end

# --- Save / load -------------------------------------------------------------------

function save_player(path, parameters, config::ModelConfig)
    names = parameter_names(config)
    length(parameters.components) == length(names) ||
        throw(ArgumentError("Parameters do not match the layout of $config"))
    tensors = Dict(zip(names, Array.(parameters.components)))   # Array: GPU arrays back to the CPU
    mkpath(dirname(abspath(path)))
    SafeTensors.serialize(path, tensors, config_to_metadata(config))
    return path
end

function load_player(path = joinpath(@__DIR__, "..", "checkpoints", "transformer.safetensors"))
    tensors = SafeTensors.deserialize(path)
    config = config_from_metadata(tensors.metadata)
    names = parameter_names(config)
    Set(keys(tensors)) == Set(names) ||
        throw(ArgumentError("Checkpoint does not match the layout of $config"))
    parameters = Flatten([Array(tensors[name]) for name in names])
    size.(parameters.components) == parameter_shapes(config) ||
        throw(ArgumentError("Checkpoint sizes do not match $config"))

    return Player(config, parameters)
end

Player() = load_player()
