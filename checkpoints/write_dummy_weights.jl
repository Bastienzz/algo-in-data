# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

import SafeTensors

weights = zeros(Float32, 8, 8)

# Corners cannot be flipped, while moves next to an empty corner are usually
# dangerous. Edges receive a smaller bonus.
weights[[1, 8], :] .= 10
weights[:, [1, 8]] .= 10
weights[[1, 8], [1, 8]] .= 100
for (row, col) in (
    (1, 2),
    (2, 1),
    (2, 2),
    (1, 7),
    (2, 7),
    (2, 8),
    (7, 1),
    (7, 2),
    (8, 2),
    (7, 7),
    (7, 8),
    (8, 7),
)
    weights[row, col] = -25
end

path = joinpath(@__DIR__, "dummy.safetensors")
SafeTensors.serialize(
    path,
    Dict("square_weights" => weights),
    Dict("model" => "HomeworkAD.Player"),
)
println("Wrote $path")
