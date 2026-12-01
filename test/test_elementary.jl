# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import LinearAlgebra

function elementary_gradient(f, components...)
    weights = Flatten(deepcopy.(components)...)
    return HomeworkAD.gradient(w -> f(w.components...), weights).components
end

@testset "Elementary first-order reverse AD" begin
    @testset "Broadcasted addition" begin
        x = [1.0, 2.0, 3.0]
        y = [4.0, 5.0, 6.0]
        dx, dy = elementary_gradient((x, y) -> sum(x .+ y), x, y)
        @test dx ≈ ones(3)
        @test dy ≈ ones(3)
    end

    @testset "Repeated argument" begin
        x = [1.0, -2.0, 3.0]
        (dx,) = elementary_gradient(x -> sum(x .* x), x)
        @test dx ≈ 2 .* x
    end

    @testset "Broadcasted subtraction" begin
        x = [1.0, 2.0, 3.0]
        y = [4.0, 5.0, 6.0]
        dx, dy = elementary_gradient((x, y) -> sum(x .- y), x, y)
        @test dx ≈ ones(3)
        @test dy ≈ -ones(3)
    end

    @testset "Elementwise power" begin
        x = [1.0, -2.0, 3.0]
        (dx,) = elementary_gradient(x -> sum(x .^ 3), x)
        @test dx ≈ 3 .* x .^ 2
    end

    @testset "Division by a scalar" begin
        x = [1.0, -2.0, 3.0]
        (dx,) = elementary_gradient(x -> sum(x) / 2, x)
        @test dx ≈ fill(0.5, 3)
    end

    @testset "Elementwise nonlinear functions" begin
        x = Float32[0.5, 1.0, 2.0]

        (dx,) = elementary_gradient(x -> sum(exp.(x)), x)
        @test dx ≈ exp.(x)

        (dx,) = elementary_gradient(x -> sum(log.(x)), x)
        @test dx ≈ 1 ./ x

        (dx,) = elementary_gradient(x -> sum(tanh.(x)), x)
        @test dx ≈ 1 .- tanh.(x) .^ 2
    end

    @testset "Matrix multiplication" begin
        A = [1.0 2.0; 3.0 4.0]
        B = [5.0 6.0 7.0; 8.0 9.0 10.0]
        dA, dB = elementary_gradient((A, B) -> sum(A * B), A, B)
        output_derivative = ones(size(A, 1), size(B, 2))
        @test dA ≈ output_derivative * LinearAlgebra.adjoint(B)
        @test dB ≈ LinearAlgebra.adjoint(A) * output_derivative
    end
end
