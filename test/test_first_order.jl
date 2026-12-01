# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import LinearAlgebra

if !@isdefined(run_gradient_tests)
    include("models.jl")
    include("test_utils.jl")
end

# The models are tested in increasing order of difficulty. While debugging, it
# is easier to focus on one model at a time: comment out the lines of the
# models you do not want to test yet. Each model is tested on several kinds of
# inputs (random signs, zeros, large matrices, ...), see `run_gradient_tests`
# in `test_utils.jl` if you want to only run some of them.
# This file can be run on its own with
# `julia --project=test test/test_first_order.jl`
# or, to avoid recompiling each time, with
# `include("test/test_first_order.jl")` in a REPL started with
# `julia --project=test`.
@testset "First-order vectorized reverse AD" begin
    run_gradient_tests(Forward.gradient, HomeworkAD.gradient)
    # You an also run them separetly like this:
#     # `X * W1 * W2` with the mean squared error
#     run_gradient_tests(
#         Forward.gradient,
#         HomeworkAD.gradient,
#         mse,
#         identity_activation;
#         name = "Identity",
#     )
#     # `tanh.(X * W1) * W2` with the mean squared error
#     run_gradient_tests(
#         Forward.gradient,
#         HomeworkAD.gradient,
#         mse,
#         tanh_activation;
#         name = "Tanh",
#     )
#     # `relu.(X * W1) * W2` with the mean squared error
#     run_gradient_tests(
#         Forward.gradient,
#         HomeworkAD.gradient,
#         mse,
#         relu_activation;
#         name = "ReLU",
#         zero_test = false,
#     )
#     # `softmax(relu.(X * W1) * W2)` with the cross-entropy loss
#     run_gradient_tests(
#         Forward.gradient,
#         HomeworkAD.gradient,
#         cross_entropy,
#         relu_softmax;
#         name = "Softmax",
#         classification = true,
#         zero_test = false,
#     )
end
