# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

module Forward

struct Dual
    value::Union{Float64,Dual}
    derivative::Union{Float64,Dual}
end
Dual(value::Number, derivative::Number) = Dual(Float64(value), Float64(derivative))
# needed to use dual numbers as values of the reverse graph (second order, reverse_vectorized.jl)
Dual(value::Number) = Dual(value, 0)
Dual(x::Dual) = x
Base.copy(x::Dual) = x
Base.adjoint(x::Dual) = x
Base.one(::Type{Dual}) = Dual(1, 0)

Base.broadcastable(value::Dual) = Ref(value)
Base.zero(::Dual) = Dual(0, 0)
Base.zero(::Type{Dual}) = Dual(0, 0)
Base.one(::Dual) = Dual(1, 0)
Base.:+(x::Dual, y::Dual) = Dual(x.value + y.value, x.derivative + y.derivative)
Base.:+(x::Dual, y::Number) = Dual(x.value + y, x.derivative)
Base.:+(x::Number, y::Dual) = y + x
Base.:-(x::Dual, y::Dual) = Dual(x.value - y.value, x.derivative - y.derivative)
Base.:-(x::Dual, y::Number) = Dual(x.value - y, x.derivative)
Base.:-(x::Number, y::Dual) = Dual(x - y.value, -y.derivative)
Base.:-(x::Dual) = Dual(-x.value, -x.derivative)
Base.:*(x::Dual, y::Number) = Dual(x.value * y, x.derivative * y)
Base.:*(x::Number, y::Dual) = y * x
Base.:/(x::Dual, y::Number) = Dual(x.value / y, x.derivative / y)
Base.:*(x::Dual, y::Dual) =
    Dual(x.value * y.value, x.value * y.derivative + x.derivative * y.value)
Base.:/(x::Dual, y::Dual) =
    Dual(x.value / y.value, (x.derivative * y.value - x.value * y.derivative) / y.value^2)
Base.:^(x::Dual, exponent::Integer) = Base.power_by_squaring(x, exponent)
# real exponent (e.g. the 2.0f0 of `x .^ 2` in a Float32 graph): exact power when it is an integer
Base.:^(x::Dual, exponent::Real) = isinteger(exponent) ? x^Int(exponent) :
    Dual(x.value^exponent, exponent * x.value^(exponent - 1) * x.derivative)
Base.tanh(x::Dual) = Dual(tanh(x.value), (1 - tanh(x.value)^2) * x.derivative)
Base.sech(x::Dual) = Dual(sech(x.value), -sech(x.value) * tanh(x.value) * x.derivative)
Base.exp(x::Dual) = Dual(exp(x.value), exp(x.value) * x.derivative)
Base.log(x::Dual) = Dual(log(x.value), x.derivative / x.value)
Base.isless(x::Dual, y::Number) = x.value < y
Base.isless(x::Number, y::Dual) = x < y.value
Base.isless(x::Dual, y::Dual) = x.value < y.value

function onehot(values, index)
    result = zero(values)
    result[index] = one(result[index])
    return result
end

function gradient(f, x, index::Integer)
    dual = map(Dual, x, onehot(x, index))
    return f(dual).derivative
end

function gradient!(f, result, x)
    return map!(result, eachindex(x)) do index
        gradient(f, x, index)
    end
end

gradient(f, x) = gradient!(f, zero(x), x)

function pushforward(f, x, direction)
    dual = map(Dual, x, direction)
    return map(value -> value.derivative, f(dual))
end

jacobian(f, x, index::Integer) = pushforward(f, x, onehot(x, index))
jacobian(f, x) = reduce(hcat, map(index -> jacobian(f, x, index), eachindex(x)))
hessian(f, x) = jacobian(value -> gradient(f, value), x)
hvp(f, x, direction) = pushforward(value -> gradient(f, value), x, direction)

end
