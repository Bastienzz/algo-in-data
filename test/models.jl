# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

import Random

mse(y_est, y) = sum((y_est - y) .^ 2) / length(y)

function random_weights(rng::Random.AbstractRNG, X, ::AbstractVector, num_hidden::Integer)
    return Flatten(rand(rng, size(X, 2), num_hidden), rand(rng, num_hidden))
end

function random_weights(rng::Random.AbstractRNG, X, Y::AbstractMatrix, num_hidden::Integer)
    return Flatten(rand(rng, size(X, 2), num_hidden), rand(rng, num_hidden, size(Y, 2)))
end

function identity_activation(W::Flatten, X)
    W1, W2 = W.components
    return X * W1 * W2
end

function tanh_activation(W::Flatten, X)
    W1, W2 = W.components
    return tanh.(X * W1) * W2
end

relu(x) = max(0, x)

function relu_activation(W::Flatten, X)
    W1, W2 = W.components
    return relu.(X * W1) * W2
end

function softmax(x)
    exps = exp.(x .- maximum(x; dims = 2))
    return exps ./ sum(exps; dims = 2)
end

one_hot_encode(labels::Vector) = unique!(sort(labels))' .== labels

function relu_softmax(W::Flatten, X)
    W1, W2 = W.components
    return softmax(relu.(X * W1) * W2)
end

cross_entropy(Y_est, Y) = -sum(log.(Y_est) .* Y) / size(Y, 1)
loss(dist, model, X, y) = (w::Flatten) -> dist(model(w, X), y)
