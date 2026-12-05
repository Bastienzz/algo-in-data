# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

module HomeworkAD

import ComputationGraphExplorer as CGE
import LinearAlgebra

# AD
include("forward.jl")
include("flatten.jl")
include("reverse_vectorized.jl")
include("device.jl")
include("fused.jl")

# Data
include("wthor.jl")
include("data.jl")
include("encoding.jl")

# Models
include("model.jl")
include("batching.jl")
include("symmetry.jl")
include("transformer.jl")

# Training
include("reversi.jl")
include("evaluation.jl")
include("training.jl")

export Forward,
    Flatten,
    Value,
    VectNode,
    gradient,
    gradient!,
    hvp,
    hessian,
    # reversi
    Player,
    load_player,
    save_player,
    # fused
    softmax,
    row_softmax,
    transformer_layernorm,
    # wthor
    download_wthor,
    read_wthor_records,
    # encoding
    game_to_input,
    move_to_index,
    legal_move_mask,
    # device
    to_device,
    value_type,
    to_cpu,
    # data
    prepare_data,
    # batching
    make_batch,
    as_batch,
    sample_to_device,
    supports_batching,
    add_positions,
    batched_attention,
    batched_cross_entropy,
    # symmetry
    symmetric_sample,
    symmetric_samples,
    N_SYMMETRIES,
    augment_batch,
    # models
    ModelConfig,
    MLPConfig,
    TransformerConfig,
    n_parameters,
    init_params,
    loss_function,
    # evaluation
    default_opponents,
    mean_loss,
    top1_accuracy,
    evaluate_player,
    evaluate_against,
    test_accuracies,
    format_accuracies,
    # train
    TrainConfig,
    run_experiment
end
