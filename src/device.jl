# cpu methods here
# gpu methods in ext/HomeworkADCUDATrainingExt.jl
# helped by claude

"""
    value_type(device::Symbol)

Type of the values stored in the nodes of the reverse AD on `device`, passed to
`gradient!` as its last argument.
"""
value_type(device::Symbol) = value_type(Val(device))
value_type(::Val{:cpu}) = Value
value_type(::Val{D}) where {D} = _device_unavailable(D)

"""
    to_device(device::Symbol, x)

Move an array, a number or a `Flatten` of arrays to `device`.
"""
to_device(device::Symbol, x) = to_device(Val(device), x)
to_device(::Val{:cpu}, x::Array) = x
to_device(::Val{:cpu}, x::AbstractArray) = Array(x)
to_device(::Val{:cpu}, x::Number) = x
to_device(::Val{D}, x) where {D} = _device_unavailable(D)
to_device(device::Val, f::Flatten) = Flatten([to_device(device, c) for c in f.components])

to_cpu(x) = to_device(:cpu, x)

"""
    device_value_type(ArrayType)

Union of the types the AD nodes may hold for a GPU array type, e.g. `CuArray`: the
equivalent of `Value` (reverse_vectorized.jl) on that device. Used by the GPU extensions.
"""
device_value_type(ArrayType) = Union{
    Float32,
    ArrayType{Float32, 1},
    ArrayType{Float32, 2},
    ArrayType{Float32, 3},
    LinearAlgebra.Adjoint{Float32, <:ArrayType{Float32, 2}},
}

"""Move every array of a sample `(input, label, mask)` to `device`."""
sample_to_device(device::Symbol, sample::Tuple) = map(x -> to_device(device, x), sample)

function _device_unavailable(device)
    throw(ArgumentError(
        "Device :$device is not available. For :gpu, run `using CUDA` before " *
        "`using HomeworkAD` (CUDA must be in the active environment)."
    ))
end
