Base.@kwdef struct TransformerConfig <: ModelConfig
    d_model::Int = 64 # embedding
    n_heads::Int = 4  # attention heads
    n_layers::Int = 2 # transformer blocks (attention - feed forward)
    ffn_mult::Int = 2 # feed forward width mult
end


# —————————— Util ——————————

function transformer_layernorm(x, gamma, beta)
    n = Float32(size(x, 2))
    mean = sum(x; dims = 2) ./ n
    centered = x .- mean
    variance = sum(centered .^ 2; dims = 2) ./ n
    normalized = centered .* ((variance .+ 1.0f-5) .^ (-0.5f0))
    return normalized .* gamma .+ beta
end

function row_softmax(x)
    exps = exp.(x .- maximum(x; dims = 2))
    return exps ./ sum(exps; dims = 2)
end

parameter_shapes(c::TransformerConfig) = [e.shape for e in parameter_layout(c)]
parameter_names(c::TransformerConfig) = [e.name for e in parameter_layout(c)]


# —————————— Init ——————————

const LayoutEntry = NamedTuple{(:name, :shape, :init), Tuple{String, Tuple{Int, Int}, Symbol}} # list of every parameter array

function parameter_layout(c::TransformerConfig)
    c.d_model % c.n_heads == 0 ||
        throw(ArgumentError("d_model = $(c.d_model) is not divisible by n_heads = $(c.n_heads)"))
    d, dh, f = c.d_model, c.d_model ÷ c.n_heads, c.ffn_mult * c.d_model
    layout = LayoutEntry[]
    add!(name, shape, init) = push!(layout, (; name, shape, init))

    add!("embed.W", (3, d), :weight)     # embedding
    add!("embed.pos", (64, d), :pos)                # positional embedding
    for l in 1:c.n_layers
        b = "block$l."
        add!(b * "ln1.gamma", (1, d), :ones)        # layernorm before attention
        add!(b * "ln1.beta", (1, d), :zeros)
        add!(b * "ln2.gamma", (1, d), :ones)        # layernorm before feed forward
        add!(b * "ln2.beta", (1, d), :zeros)
        for h in 1:c.n_heads, m in ("q", "k", "v")
            add!(b * "head$h.W$m", (d, dh), :weight)
            add!(b * "head$h.b$m", (1, dh), :zeros)
        end
        add!(b * "Wo", (d, d), :weight)             # attention output proj
        add!(b * "bo", (1, d), :zeros)
        add!(b * "W1", (d, f), :he)                 # feed-forward
        add!(b * "b1", (1, f), :zeros)
        add!(b * "W2", (f, d), :weight)
        add!(b * "b2", (1, d), :zeros)
    end
    add!("final.gamma", (1, d), :ones)
    add!("final.beta", (1, d), :zeros)
    add!("out.W", (d, 1), :weight)                  # final scores
    add!("out.b", (1, 1), :zeros)
    return layout
end

const _INDEX_CACHE = Dict{TransformerConfig, Dict{String, Int}}()
parameter_index(c::TransformerConfig) = get!(_INDEX_CACHE, c) do
    Dict(e.name => i for (i, e) in enumerate(parameter_layout(c)))
end

function init_array(shape, init)
    fan_in = shape[1]
    init === :weight && return randn(Float32, shape...) .* sqrt(1.0f0 / fan_in)
    init === :he && return randn(Float32, shape...) .* sqrt(2.0f0 / fan_in)
    init === :pos && return 0.02f0 .* randn(Float32, shape...)
    init === :ones && return ones(Float32, shape...)
    init === :zeros && return zeros(Float32, shape...)
    throw(ArgumentError("Unknown initialisation $init"))
end

function init_transformer_params(c::TransformerConfig = TransformerConfig())
    return Flatten([init_array(e.shape, e.init) for e in parameter_layout(c)])
end
init_params(c::TransformerConfig) = init_transformer_params(c)


# —————————— Algo ——————————

function transformer_ai(x::AbstractArray{Float32}, parameters, c::TransformerConfig = TransformerConfig())
    X = ndims(x) == 3 ? reshape(x, 64, size(x, 3)) : x # (when batching, already in 64Bx3)
    if size(X, 2) != 3 || size(X, 1) % 64 != 0
        throw(ArgumentError("Expected a 8 x 8 x 3 or (64 x boards) x 3 input."))
    end
    index = parameter_index(c)
    p(name) = parameters.components[index[name]]

    h = add_positions(X * p("embed.W"), p("embed.pos"))
    for l in 1:c.n_layers
        b = "block$l."
        z = transformer_layernorm(h, p(b * "ln1.gamma"), p(b * "ln1.beta"))
        heads = typeof(h)[]
        for k in 1:c.n_heads
            hk = b * "head$k."
            Q = z * p(hk * "Wq") .+ p(hk * "bq")
            K = z * p(hk * "Wk") .+ p(hk * "bk")
            V = z * p(hk * "Wv") .+ p(hk * "bv")
            push!(heads, batched_attention(Q, K, V))
        end
        h = h .+ (reduce(hcat, heads) * p(b * "Wo") .+ p(b * "bo"))
        z = transformer_layernorm(h, p(b * "ln2.gamma"), p(b * "ln2.beta"))
        h = h .+ (relu.(z * p(b * "W1") .+ p(b * "b1")) * p(b * "W2") .+ p(b * "b2"))
    end
    return transformer_layernorm(h, p("final.gamma"), p("final.beta")) * p("out.W") .+ p("out.b")
end


# —————————— Loss ——————————

function transformer_loss(parameters, sample, config)
    batch = as_batch(sample)
    scores = transformer_ai(batch.input, parameters, config)
    return batched_cross_entropy(scores, batch.labels, batch.masks)
end
transformer_loss(parameters, sample, ::Nothing) = transformer_loss(parameters, sample, TransformerConfig())

loss_function(::TransformerConfig) = transformer_loss
supports_batching(::TransformerConfig) = true

predict(c::TransformerConfig, x, parameters) = transformer_ai(x, parameters, c)