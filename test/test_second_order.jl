# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import LinearAlgebra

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
