# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

import Random

function flatten_gradient(g)
    g isa Float64 && return [g]
    hasproperty(g, :components) && return reduce(vcat, vec.(g.components))
    g isa AbstractArray && !(g isa Vector) && return reduce(vcat, flatten_gradient.(g))
    return vec(g)
end

function check_case(
    X,
    y,
    weights,
    loss_function,
    activation,
    reference_diff,
    given_diff;
    rtol = 1e-6,
    enabled = true,
)
    X = Float32.(X)
    y = Float32.(y)
    weights = Flatten([Float32.(w) for w in weights.components])

    objective = loss(loss_function, activation, X, y)
    reference = flatten_gradient(reference_diff(objective, deepcopy(weights)))
    result = flatten_gradient(given_diff(objective, deepcopy(weights)))
    correct = isapprox(
        LinearAlgebra.norm(reference - result),
        0.0;
        atol = rtol * LinearAlgebra.norm(reference),
    )
    if enabled
        @test correct
    else
        # ReLU is not differentiable at zero, so two correct implementations
        # may select different subgradients. Uncomment this to compare the
        # convention used by the implementation with the reference convention.
        # @test correct
    end
end

function generate_data(
    rng::Random.AbstractRNG,
    num_data,
    num_features,
    num_hidden,
    classification,
)
    X = rand(rng, num_data, num_features)
    y = rand(rng, num_data)
    classification && (y = one_hot_encode(y))
    weights = random_weights(rng, X, y, num_hidden)
    X .= 2 .* X .- 1
    weights.components .= [2 .* component .- 1 for component in weights.components]
    classification || (y .= 2 .* y .- 1)
    return X, y, weights
end

function generate_random(rng::Random.AbstractRNG, classification, hessian)
    if hessian
        return generate_data(
            rng,
            rand(rng, 2:4),
            rand(rng, 1:2),
            rand(rng, 2:4),
            classification,
        )
    end
    return generate_data(
        rng,
        rand(rng, 2:8),
        rand(rng, 1:6),
        rand(rng, 2:8),
        classification,
    )
end

function run_gradient_tests(
    reference_diff,
    given_diff,
    loss_function,
    activation;
    name = "Test",
    classification = false,
    num_repeats = 1,
    rtol = 1e-6,
    hessian = false,
    zero_test = true,
    rng::Random.AbstractRNG = Random.Xoshiro(42),
)
    @testset "$name: random signs and scalar edge case" begin
        for _ = 1:num_repeats
            for signs in (:positive, :mixed, :negative, :negative_input, :negative_weights)
                X, y, weights = generate_random(rng, classification, hessian)
                if signs === :positive
                    X .= abs.(X)
                    y .= abs.(y)
                    weights.components .=
                        [abs.(component) for component in weights.components]
                elseif signs === :negative
                    X .= -abs.(X)
                    weights.components .=
                        [-abs.(component) for component in weights.components]
                elseif signs === :negative_input
                    X .= -abs.(X)
                elseif signs === :negative_weights
                    weights.components .=
                        [-abs.(component) for component in weights.components]
                end
                check_case(
                    X,
                    y,
                    weights,
                    loss_function,
                    activation,
                    reference_diff,
                    given_diff;
                    rtol,
                )
            end
            X, y, weights = generate_data(rng, 1, 1, 1, classification)
            check_case(
                X,
                y,
                weights,
                loss_function,
                activation,
                reference_diff,
                given_diff;
                rtol,
            )
        end
    end

    @testset "$name: identical labels" begin
        for _ = 1:num_repeats
            X, y, weights = generate_random(rng, classification, hessian)
            y .= 1
            check_case(
                X,
                y,
                weights,
                loss_function,
                activation,
                reference_diff,
                given_diff;
                rtol,
            )
        end
    end

    @testset "$name: numerical scales" begin
        for scale in (classification ? (1e-5,) : (1e-5, 1e3))
            X, y, weights = generate_random(rng, classification, hessian)
            check_case(
                scale .* X,
                scale .* y,
                weights,
                loss_function,
                activation,
                reference_diff,
                given_diff;
                rtol,
            )
        end
        if !classification
            X, y, weights = generate_random(rng, classification, hessian)
            check_case(
                1e10 .* X,
                1e-10 .* y,
                weights,
                loss_function,
                activation,
                reference_diff,
                given_diff;
                rtol,
            )
        end
    end

    if !hessian
        @testset "$name: large matrices" begin
            for _ = 1:num_repeats
                dims =
                    classification ? (rand(rng, 8:12), rand(rng, 3:5), rand(rng, 6:10)) :
                    (rand(rng, 10:15), rand(rng, 3:6), rand(rng, 8:12))
                X, y, weights = generate_data(rng, dims..., classification)
                check_case(
                    X,
                    y,
                    weights,
                    loss_function,
                    activation,
                    reference_diff,
                    given_diff;
                    rtol,
                )
            end
        end
    end

    @testset "$name: sparse and zero inputs" begin
        for _ = 1:num_repeats
            X, y, weights = generate_random(rng, classification, hessian)
            mask = rand(rng, length(weights)) .> 0.7
            offset = 0
            for component in weights.components
                indices = (offset+1):(offset+length(component))
                component .*= reshape(mask[indices], size(component))
                component .= map(value -> iszero(value) ? 0.0 : value, component)
                offset += length(component)
            end
            check_case(
                X,
                y,
                weights,
                loss_function,
                activation,
                reference_diff,
                given_diff;
                rtol,
                enabled = zero_test,
            )

            for zero_part in (:weights, :input, :labels, :input_and_labels)
                X, y, weights = generate_random(rng, classification, hessian)
                zero_part === :weights &&
                    foreach(component -> fill!(component, 0), weights.components)
                zero_part in (:input, :input_and_labels) && fill!(X, 0)
                zero_part in (:labels, :input_and_labels) && fill!(y, 0)
                check_case(
                    X,
                    y,
                    weights,
                    loss_function,
                    activation,
                    reference_diff,
                    given_diff;
                    rtol,
                    enabled = zero_test,
                )
            end
        end
    end
end

function run_gradient_tests(
    reference_diff,
    given_diff;
    hessian = false,
    test_zero_relu = false,
)
    kwargs = (; hessian)
    run_gradient_tests(
        reference_diff,
        given_diff,
        mse,
        identity_activation;
        name = "Identity",
        kwargs...,
    )
    run_gradient_tests(
        reference_diff,
        given_diff,
        mse,
        tanh_activation;
        name = "Tanh",
        kwargs...,
    )
    run_gradient_tests(
        reference_diff,
        given_diff,
        mse,
        relu_activation;
        name = "ReLU",
        zero_test = test_zero_relu,
        kwargs...,
    )
    return run_gradient_tests(
        reference_diff,
        given_diff,
        cross_entropy,
        relu_softmax;
        name = "Softmax",
        classification = true,
        zero_test = test_zero_relu,
        kwargs...,
    )
end
