# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using .Forward: Dual

const Value = Union{
    Float32,
    Vector{Float32},
    Matrix{Float32},
    Array{Float32, 3},
    LinearAlgebra.Adjoint{Float32, Matrix{Float32}},
}
CGE.convert_value(::Type{Value}, value::Number) = Float32(value)
CGE.convert_value(::Type{Value}, value::AbstractVector) = Float32.(value)
CGE.convert_value(::Type{Value}, value::AbstractMatrix) = Float32.(value)
CGE.convert_value(::Type{Value}, value::AbstractArray{<:Number, 3}) = Float32.(value)

# Values of the graph for second-order AD (forward over reverse, see `hvp` at the end):
# the same graph run on dual numbers. `Forward.Dual` stores Float64, so the second-order
# computations are done in Float64 even if the inputs are Float32 (they are converted when
# they enter the graph). The first-order graph (`Value`) stays in Float32.
const DualValue = Union{
    Float64,
    Dual,
    Vector{Dual},
    Matrix{Dual},
    Array{Dual, 3},
    LinearAlgebra.Adjoint{Dual, Matrix{Dual}},
    LinearAlgebra.Adjoint{Dual, Vector{Dual}},
}
# called for the values that are not already in the `DualValue` union (inputs, constants)
CGE.convert_value(::Type{DualValue}, value::Number) = Dual(value)
CGE.convert_value(::Type{DualValue}, value::AbstractVector) = Dual.(value)
CGE.convert_value(::Type{DualValue}, value::AbstractMatrix) = Dual.(value)
CGE.convert_value(::Type{DualValue}, value::AbstractArray{<:Number, 3}) = Dual.(value)

# floats and dual numbers: the scalars the pullbacks accept
const ADScalar = Union{AbstractFloat, Dual}

# value without its derivative, to compare dual numbers (ReLU)
primal(x::AbstractFloat) = x
primal(x::Dual) = primal(x.value)

mutable struct ReverseData{T}
    derivative::T
end
function CGE.metadata(::Type{ReverseData{T}}, value) where {T}
    return ReverseData{T}(zero(value))
end
# In the dual graph, every derivative is a dual number (or an array of them), even when the
# value is a Float64 constant: the derivative that flows back into it can carry a tangent.
function CGE.metadata(::Type{ReverseData{DualValue}}, value)
    return ReverseData{DualValue}((_ -> zero(Dual)).(value))   # like `fill`, also works for scalars
end

const VectNode{T} = CGE.Node{T, ReverseData{T}}

function CGE.seed_metadata!(data::ReverseData, is_output::Bool)
    d = data.derivative
    if d isa AbstractArray
        fill!(d, is_output ? one(eltype(d)) : zero(eltype(d)))
    else
        data.derivative = is_output ? one(d) : zero(d)
    end
end

function gradient!(f, g::Flatten, x::Flatten, ::Type{T} = Value) where {T}
    x_nodes = Flatten(VectNode{T}.(x.components))
    expr = f(x_nodes)
    CGE.backward!(expr)
    for i in eachindex(x.components)
        g.components[i] .= x_nodes.components[i].metadata.derivative
    end
    return g
end

# In the CGE package the pullback is called with
# elseif node.op == :sum
#   pullback!(sum, node, node.args[1])
function CGE.pullback!(::typeof(sum), node::VectNode, x::VectNode)
    if !(x.value isa AbstractArray{<:ADScalar})
        throw(ArgumentError("Pullback currently only defined for float arrays"))
    end
    return x.metadata.derivative .+= node.metadata.derivative
end

# The dimension number indicates the dimension which should be of size 1
# after applying the sum function.
function CGE.pullback!(::typeof(sum), node::VectNode, x::VectNode, dim::VectNode)
    if !(x.value isa AbstractMatrix{<:ADScalar} && dim.value in (1, 2))
        throw(ArgumentError("This pullback is only defined for floating-point matrix with dims = 1 or 2"))
    end
    return x.metadata.derivative .+= node.metadata.derivative
end


function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(+), node::VectNode, x::VectNode, y::VectNode)
    g = node.metadata.derivative
    return if size(x.value) == size(y.value)
        x.metadata.derivative .+= g
        y.metadata.derivative .+= g
    elseif x.value isa AbstractMatrix && y.value isa AbstractMatrix &&
            size(y.value) == (1, size(x.value, 2))
        x.metadata.derivative .+= g
        y.metadata.derivative .+= sum(g; dims = 1)
    elseif x.value isa AbstractMatrix && y.value isa AbstractMatrix &&
            size(y.value) == (size(x.value, 1), 1)
        x.metadata.derivative .+= g
        y.metadata.derivative .+= sum(g; dims = 2)
    elseif x.value isa AbstractArray && y.value isa ADScalar
        x.metadata.derivative .+= g
        y.metadata.derivative += sum(g)
    else
        throw(DimensionMismatch("Broadcasted sum pullback not defined for these shapes"))
    end
end


# ---

function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(*), node::VectNode, x::VectNode, y::VectNode)
    if !(
            x.value isa AbstractArray{<:ADScalar} &&
                y.value isa AbstractArray{<:ADScalar}
        )
        throw(ArgumentError("Expected floating-point arrays"))
    end
    g = node.metadata.derivative
    return if size(x.value) == size(y.value)
        x.metadata.derivative .+= g .* y.value
        y.metadata.derivative .+= g .* x.value
    elseif x.value isa AbstractMatrix && y.value isa AbstractMatrix &&
            size(y.value) == (1, size(x.value, 2))
        x.metadata.derivative .+= g .* y.value
        y.metadata.derivative .+= sum(g .* x.value; dims = 1)
    elseif x.value isa AbstractMatrix && y.value isa AbstractMatrix &&
            size(y.value) == (size(x.value, 1), 1)
        x.metadata.derivative .+= g .* y.value
        y.metadata.derivative .+= sum(g .* x.value; dims = 2)
    else
        throw(DimensionMismatch("Broadcasted product pullback not defined for these shapes"))
    end
end


# ---

# x - y
function CGE.pullback!(::typeof(-), node::VectNode, x::VectNode, y::VectNode)
    # Note : only thought about this method for scalars and vectors
    x.metadata.derivative += node.metadata.derivative
    return y.metadata.derivative -= node.metadata.derivative
end

# x - y
function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(-), node::VectNode, x::VectNode, y::VectNode)
    if !(x.value isa AbstractArray{<:ADScalar} && (y.value isa AbstractArray{<:ADScalar} || y.value isa ADScalar))
        throw(ArgumentError("Expected floating-point arrays"))
    end
    if size(x.value) == size(y.value)
        x.metadata.derivative .+= node.metadata.derivative
        y.metadata.derivative .-= node.metadata.derivative
    elseif x.value isa AbstractMatrix && y.value isa AbstractArray && ((size(x.value, 1), 1) == size(y.value))
        x.metadata.derivative .+= node.metadata.derivative
        y.metadata.derivative .-= sum(node.metadata.derivative, dims = 2)
    elseif y.value isa ADScalar
        x.metadata.derivative .+= node.metadata.derivative
        y.metadata.derivative -= sum(node.metadata.derivative)
    else
        throw(ArgumentError("Encountered undefined dimension combination in broadcasted subtraction pullback."))
    end
end

# negation
function CGE.pullback!(::typeof(-), node::VectNode, x::VectNode)
    return x.metadata.derivative -= node.metadata.derivative
end

# ---

function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(^), node::T, input::T, power::T) where {T <: VectNode}
    if !(input.value isa AbstractArray{<:ADScalar})
        throw(ArgumentError("Pullback currently only defined for float arrays"))
    end
    return input.metadata.derivative .+= power.value .* node.metadata.derivative .* (input.value .^ (power.value - 1.0f0))
end

# ---

# f(x) = x / y
function CGE.pullback!(::typeof(/), node::VectNode, numerator::VectNode, divisor::VectNode)
    if !(all(v -> v.value isa ADScalar, (node, numerator, divisor)))
        throw(ArgumentError("This pullback is currently only defined for floats"))
    end
    if (divisor.value == 0)
        throw(ArgumentError("Division by zero"))
    end
    numerator.metadata.derivative += node.metadata.derivative / divisor.value
    divisor.metadata.derivative -= numerator.value * node.metadata.derivative  / (divisor.value ^ 2.0f0)
end

# For softmax and batch softmax
# In batch softmax an m x n matrix is broadcast-divided by an m x 1 matrix
# In softmax with a single class a vector is broadcast-divided by a scalar
function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(/), node::VectNode, x::VectNode, y::VectNode)
    if !(x.value isa AbstractArray{<:ADScalar})
        throw(ArgumentError("Pullback currently only defined for float arrays"))
    end
    denom_is_scalar = y.value isa ADScalar
    denom_is_column = (x.value isa AbstractMatrix && y.value isa AbstractMatrix && size(y.value) == (size(x.value, 1), 1))
    if !(denom_is_scalar || denom_is_column)
        throw(ArgumentError("Expected scalar or m × 1 denominator"))
    end
    x.metadata.derivative .+= node.metadata.derivative ./ y.value
    return if denom_is_column
        y.metadata.derivative .-= sum(node.metadata.derivative .* x.value, dims = 2) ./ (y.value .^ 2)
    else
        y.metadata.derivative -= sum(node.metadata.derivative .* x.value) ./ (y.value .^ 2)
    end
end

# ---

function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(exp), node::VectNode, x::VectNode)
    if !(x.value isa AbstractArray{<:ADScalar})
        throw(ArgumentError("Pullback currently only defined for float arrays"))
    end
    return x.metadata.derivative .+= node.metadata.derivative .* node.value
end

function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(log), node::VectNode, x::VectNode)
    if !(x.value isa AbstractArray{<:ADScalar})
        throw(ArgumentError("Pullback currently only defined for float arrays"))
    end
    return x.metadata.derivative .+= node.metadata.derivative ./ x.value
end

function CGE.pullback!(::typeof(Base.broadcasted), ::typeof(tanh), node::VectNode, x::VectNode)
    if !(x.value isa AbstractArray{<:ADScalar})
        throw(ArgumentError("Pullback currently only defined for float arrays"))
    end
    return x.metadata.derivative .+= node.metadata.derivative .* ((sech.(x.value)) .^ 2.0f0)
end

function CGE.pullback!(::Val{:broadcast_relu}, node::VectNode, x::VectNode)
    if !(x.value isa AbstractArray{<:ADScalar})
        throw(ArgumentError("Pullback currently only defined for float arrays"))
    end
    return x.metadata.derivative .+= ifelse.(primal.(x.value) .>= 0.0f0, 1.0f0, 0.0f0) .* node.metadata.derivative
end

# Pullback for maximum_dims because in CGE it has 4 parameters instead of
# 3 for basic maximum
function CGE.pullback!(::typeof(maximum), node::VectNode, x::VectNode, dim::VectNode)
    if !(x.value isa AbstractMatrix && dim.value == 2)
        throw(ArgumentError("This pullback is only defined for a matrix input with dims = 2"))
    end
    for row_i in 1:size(x.metadata.derivative, 1)
        # This select the first number having maximal value, this is a convention because
        # maximum is not differentiable at a tie.
        max_i = argmax(@view x.value[row_i, :])
        x.metadata.derivative[row_i, max_i] += node.metadata.derivative[row_i]
    end
    return
end

# Pullback for maximum over and entire AbstractArray
function CGE.pullback!(::typeof(maximum), node::VectNode, x::VectNode)
    if !(x.value isa AbstractArray)
        throw(ArgumentError("No"))
    end
    max_i = argmax(x.value)
    return x.metadata.derivative[max_i] += node.metadata.derivative
end

# ---

function CGE.pullback!(::typeof(*), node::VectNode, x::VectNode, y::VectNode)
    return prod_pback_helper!(node, x, y, typeof(x.value), typeof(y.value))
end

function prod_pback_helper!(node::VectNode, x::VectNode, y::VectNode, ::Type{<:AbstractFloat}, ::Type{<:AbstractFloat})
    x.metadata.derivative += node.metadata.derivative * y.value
    return y.metadata.derivative += node.metadata.derivative * x.value
end

# inner product x' * y (the result is a scalar)
function prod_pback_helper!(node::VectNode, x::VectNode, y::VectNode,
        ::Type{<:LinearAlgebra.Adjoint{<:Any, <:AbstractVector}}, ::Type{<:AbstractVector})
    g = node.metadata.derivative
    x.metadata.derivative .+= g .* y.value'
    return y.metadata.derivative .+= g .* x.value'
end

function prod_pback_helper!(node::VectNode, A::VectNode, B::VectNode, ::Type{<:AbstractMatrix}, ::Type{<:AbstractMatrix})
    g = node.metadata.derivative
    LinearAlgebra.mul!(A.metadata.derivative, g, LinearAlgebra.adjoint(B.value), 1, 1)
    LinearAlgebra.mul!(B.metadata.derivative, LinearAlgebra.adjoint(A.value), g, 1, 1)
    # Note : LinearAlgebra.adjoint is "lazy" and doesn't immediatly create a new transposed
    # matrix so this uses the efficient transpose product instead of first transposing and
    # then doing the product.
end

function prod_pback_helper!(node::VectNode, A::VectNode, x::VectNode, ::Type{<:AbstractMatrix}, ::Type{<:AbstractVector})
    g = node.metadata.derivative
    LinearAlgebra.mul!(A.metadata.derivative, g, LinearAlgebra.adjoint(x.value), 1, 1)
    LinearAlgebra.mul!(x.metadata.derivative, LinearAlgebra.adjoint(A.value), g, 1, 1)
end

# ---

function CGE.pullback!(::typeof(LinearAlgebra.adjoint), node::VectNode, x::VectNode)
    return x.metadata.derivative .+= LinearAlgebra.adjoint(node.metadata.derivative)
end

function CGE.pullback!(::typeof(hcat), node::VectNode, inputs::VectNode...)
    first_column = 1
    for x in inputs
        last_column = first_column + size(x.value, 2) - 1
        x.metadata.derivative .+=
            @view(node.metadata.derivative[:, first_column:last_column])
        first_column = last_column + 1
    end
    return
end

gradient(f, x, ::Type{T} = Value) where {T} = gradient!(f, zero(x), x, T)

# ——— Second order: forward over reverse ———
#
# The reverse gradient is computed on dual numbers: the inputs carry a direction v, so every
# value and every derivative of the backward pass also carries its derivative along v, and the
# gradient that comes out is ∇f(x) + ε ∇²f(x) v. Its dual part is the Hessian-vector product.

"""
    hvp(f, x::Flatten, direction::Flatten)

Hessian of `f` at `x` times `direction`, with one reverse pass on dual numbers.
"""
hvp(f, x::Flatten, direction::Flatten) = Forward.pushforward(w -> gradient(f, w, DualValue), x, direction)

"""
    hessian(f, x::Flatten)

Hessian matrix of `f` at `x`: one Hessian-vector product per input (`length(x)` reverse passes).
"""
hessian(f, x::Flatten) = Forward.jacobian(w -> collect(gradient(f, w, DualValue)), x)
