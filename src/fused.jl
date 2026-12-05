# fused layernorm and fused softmax
# use_fused!(false) => don't use it

const FUSED = Ref(true)
use_fused!(on::Bool = true) = (FUSED[] = on; on)
const LAYERNORM_EPS = 1.0f-5


# —————————— Basics ——————————

function layernorm_elementary(x, gamma, beta)
    n = Float32(size(x, 2))
    mean = sum(x; dims = 2) ./ n
    centered = x .- mean
    variance = sum(centered .^ 2; dims = 2) ./ n
    normalized = centered .* ((variance .+ LAYERNORM_EPS) .^ (-0.5f0))
    return normalized .* gamma .+ beta
end

function row_softmax_elementary(x)
    exps = exp.(x .- maximum(x; dims = 2))
    return exps ./ sum(exps; dims = 2)
end

function softmax_elementary(x)
    exps = exp.(x .- maximum(x))
    return exps ./ sum(exps)
end


# —————————— Scaled ——————————

# centered and normalized rows
function layernorm_stats(x)
    n = Float32(size(x, 2))
    centered = x .- sum(x; dims = 2) ./ n
    inv_std = (sum(centered .^ 2; dims = 2) ./ n .+ LAYERNORM_EPS) .^ (-0.5f0)
    return centered .* inv_std, inv_std
end

layernorm_forward(x, gamma, beta) = first(layernorm_stats(x)) .* gamma .+ beta
row_softmax_forward(x) = row_softmax_elementary(x)
softmax_forward(x) = softmax_elementary(x)


# —————————— Functs ——————————

transformer_layernorm(x, gamma, beta) = layernorm_forward(x, gamma, beta)
function transformer_layernorm(x::N, gamma::N, beta::N) where {N <: CGE.Node}
    FUSED[] || return layernorm_elementary(x, gamma, beta)
    return N(:layernorm, N[x, gamma, beta], layernorm_forward(x.value, gamma.value, beta.value))
end

row_softmax(x) = row_softmax_forward(x)
function row_softmax(x::N) where {N <: CGE.Node}
    FUSED[] || return row_softmax_elementary(x)
    return N(:row_softmax, N[x], row_softmax_forward(x.value))
end

softmax(x) = softmax_forward(x)
function softmax(x::N) where {N <: CGE.Node}
    FUSED[] || return softmax_elementary(x)
    return N(:softmax, N[x], softmax_forward(x.value))
end


# —————————— Pulbks ——————————

function CGE.pullback!(::Val{:layernorm}, node::VectNode, x::VectNode, gamma::VectNode, beta::VectNode)
    ȳ = node.metadata.derivative
    x̂, inv_std = layernorm_stats(x.value)
    n = Float32(size(x.value, 2))
    beta.metadata.derivative .+= sum(ȳ; dims = 1)
    gamma.metadata.derivative .+= sum(ȳ .* x̂; dims = 1)
    ĝ = ȳ .* gamma.value
    x.metadata.derivative .+= inv_std .* (ĝ .- sum(ĝ; dims = 2) ./ n .- x̂ .* (sum(ĝ .* x̂; dims = 2) ./ n))
    return
end

function CGE.pullback!(::Val{:row_softmax}, node::VectNode, x::VectNode)
    s, s̄ = node.value, node.metadata.derivative
    x.metadata.derivative .+= s .* (s̄ .- sum(s̄ .* s; dims = 2))
    return
end

function CGE.pullback!(::Val{:softmax}, node::VectNode, x::VectNode)
    s, s̄ = node.value, node.metadata.derivative
    x.metadata.derivative .+= s .* (s̄ .- sum(s̄ .* s))
    return
end
