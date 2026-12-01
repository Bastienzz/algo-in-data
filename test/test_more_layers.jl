# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import LinearAlgebra
import Random

if !@isdefined(run_gradient_tests)
    include("models.jl")
    include("test_utils.jl")
end

function random_weights(rng::Random.AbstractRNG, X, y, hidden_sizes::Vector)
    weights = [rand(rng, size(X, 2), first(hidden_sizes))]
    for index = 2:length(hidden_sizes)
        push!(weights, rand(rng, hidden_sizes[index-1], hidden_sizes[index]))
    end
    last_layer =
        y isa AbstractVector ? rand(rng, last(hidden_sizes)) :
        rand(rng, last(hidden_sizes), size(y, 2))
    weights = [weights; [last_layer]]
    return Flatten(weights)
end

struct NeuralNetwork{F}
    activation::F
    apply_softmax::Bool
end

function (model::NeuralNetwork)(weights::Flatten, X)
    output = X * first(weights.components)
    for matrix in weights.components[2:end]
        output =
            (model.activation === identity ? output : model.activation.(output)) * matrix
    end
    return model.apply_softmax ? softmax(output) : output
end

function run_more_layers(
    reference_diff,
    given_diff;
    hessian = false,
    num_repeats = 1,
    rng::Random.AbstractRNG = Random.Xoshiro(42),
)
    @testset "More layers" begin
        cases = (
            (mse, NeuralNetwork(identity, false), false),
            (mse, NeuralNetwork(tanh, false), false),
            (mse, NeuralNetwork(relu, false), false),
            (cross_entropy, NeuralNetwork(tanh, true), true),
            (cross_entropy, NeuralNetwork(relu, true), true),
        )
        for (loss_function, model, classification) in cases, _ = 1:num_repeats
            layers = hessian ? rand(rng, 1:3, 2) : rand(rng, 2:5, 3)
            X, y, weights = generate_data(
                rng,
                hessian ? rand(rng, 1:3) : rand(rng, 2:5),
                hessian ? rand(rng, 1:2) : rand(rng, 1:3),
                layers,
                classification,
            )
            check_case(X, y, weights, loss_function, model, reference_diff, given_diff)
        end
    end
end

@testset "First-order AD with more layers" begin
    run_more_layers(Forward.gradient, HomeworkAD.gradient)
end
