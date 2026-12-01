# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

module HomeworkADCUDAExt

import CUDA
import ComputationGraphExplorer as CGE
import HomeworkAD
import LinearAlgebra

const CuValue = Union{
    Float64,
    CUDA.CuVector{Float64},
    CUDA.CuMatrix{Float64},
    CUDA.CuArray{Float64,3},
    LinearAlgebra.Adjoint{Float64,CUDA.CuMatrix{Float64}},
}

CGE.convert_value(::Type{CuValue}, value::Number) = Float64(value)
CGE.convert_value(::Type{CuValue}, value::AbstractVector) = Float64.(value)
CGE.convert_value(::Type{CuValue}, value::AbstractMatrix) = Float64.(value)
CGE.convert_value(::Type{CuValue}, value::AbstractArray{<:Number,3}) = Float64.(value)

end
