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
if !@isdefined(run_more_layers)
    include("test_more_layers.jl")
end

@testset "Second-order vectorized AD" begin
    run_gradient_tests(Forward.hessian, HomeworkAD.hessian; hessian = true)
    run_more_layers(Forward.hessian, HomeworkAD.hessian; hessian = true)
end

@testset "Simple quadratic form" begin
    B = [5.0 6.0 7.0; 8.0 9.0 10.0; 11.0 12.0 13.0]
    x = [-1.0, 0.0, 1.0]
    f(w) = only(w.components)' * B * only(w.components)
    # gradient on dual numbers: the derivatives carry a tangent but their values are ∇f
    dx = only(HomeworkAD.gradient(f, Flatten([Forward.Dual.(x)]), HomeworkAD.DualValue).components)
    @test map(d -> d.value, dx) ≈ (B + B') * x
    @test HomeworkAD.hessian(f, Flatten([x])) ≈ B + B'
end

@testset "Hessian-vector product" begin
    rng = Random.Xoshiro(3)
    X, y, weights = generate_data(rng, 4, 2, 3, false)
    X, y = Float32.(X), Float32.(y)
    weights = Flatten([Float32.(w) for w in weights.components])
    for activation in (identity_activation, tanh_activation, relu_activation)
        objective = loss(mse, activation, X, y)
        direction = Flatten([randn(rng, Float32, size(w)) for w in weights.components])
        expected = HomeworkAD.hessian(objective, weights) * collect(direction)
        result = HomeworkAD.hvp(objective, weights, direction)
        @test result isa Flatten
        @test collect(result) ≈ expected
        @test collect(result) ≈ collect(Forward.hvp(objective, weights, direction))
    end
end
