# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import LinearAlgebra

# Tournament

# This test file should already work with the default Reversi AI in src/reversi.jl
# It will also make sure it continues to work after your changes
# If it fails, it means your AI won't be able to run in the tournament!
include("test_reversi.jl")

# Part 1

# It is easier to debug AD on small tests, start by making these tests work
# Also add your own tests!
include("test_elementary.jl")

# When you feel ready try to differentiate neural networks
# If it fails, it is easier to try to find a Minimum Reproducible Example (MRE)
# and add it to `test_elementary.jl` rather than debug the AD on such complicated models
include("models.jl")
include("test_utils.jl")
include("test_first_order.jl")
include("test_more_layers.jl")

# Part 2

include("test_wthor.jl")
include("test_models_sanity.jl")

# For transformers, write your own tests !

# Part 3

# To test your second-order AD on neural networks, uncomment this tests
#include("test_second_order.jl")
