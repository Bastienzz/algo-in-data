# gpu methods here, same as the one in src/device.jl but for cpu
# helped by claude

module HomeworkADCUDATrainingExt

import CUDA
import HomeworkAD

const CGE = HomeworkAD.CGE

# Types allowed in the nodes on the GPU (GPU equivalent of HomeworkAD.Value)
const CuValue = HomeworkAD.device_value_type(CUDA.CuArray)

CGE.convert_value(::Type{CuValue}, value::Number) = Float32(value)
CGE.convert_value(::Type{CuValue}, value::AbstractArray) = CUDA.CuArray{Float32}(value)

HomeworkAD.value_type(::Val{:gpu}) = CuValue
HomeworkAD.to_device(::Val{:gpu}, x::AbstractArray) = CUDA.CuArray{Float32}(x)
HomeworkAD.to_device(::Val{:gpu}, x::Number) = Float32(x)

# C[:, :, b] = α · op(A[:, :, b]) · op(B[:, :, b]) + β · C[:, :, b] for every board b, in one call
function HomeworkAD.batched_mul!(C::CUDA.CuArray{Float32, 3}, tA::Char, A::CUDA.CuArray{Float32, 3},
        tB::Char, B::CUDA.CuArray{Float32, 3}, alpha = true, beta = false)
    CUDA.CUBLAS.gemm_strided_batched!(tA, tB, Float32(alpha), A, B, Float32(beta), C)
    return C
end

end