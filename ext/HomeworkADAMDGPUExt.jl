# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

module HomeworkADAMDGPUExt

import AMDGPU
import ComputationGraphExplorer as CGE
import HomeworkAD
import LinearAlgebra

const ROCValue = Union{
    Float64,
    AMDGPU.ROCVector{Float64},
    AMDGPU.ROCMatrix{Float64},
    AMDGPU.ROCArray{Float64,3},
    LinearAlgebra.Adjoint{Float64,AMDGPU.ROCMatrix{Float64}},
}

CGE.convert_value(::Type{ROCValue}, value::Number) = Float64(value)
CGE.convert_value(::Type{ROCValue}, value::AbstractVector) = Float64.(value)
CGE.convert_value(::Type{ROCValue}, value::AbstractMatrix) = Float64.(value)
CGE.convert_value(::Type{ROCValue}, value::AbstractArray{<:Number,3}) = Float64.(value)

end
