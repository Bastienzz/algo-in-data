abstract type ModelConfig end

Base.@kwdef struct MLPConfig <: ModelConfig
    width::Int = 256
    depth::Int = 3
end

# —————————— Util ——————————

function softmax(x)
    exps = exp.(x .- maximum(x))
    return exps ./ sum(exps)
end

relu(x) = max(0, x)

function parameter_shapes(config::MLPConfig)
    sizes = [64 * 3; fill(config.width, config.depth - 1); 64]
    return [shape for i in 1:config.depth for shape in ((sizes[i + 1], sizes[i]), (sizes[i + 1],))]
end
parameter_names(config::MLPConfig) = [name for i in 1:config.depth for name in ("W$i", "b$i")]

n_parameters(config::ModelConfig) = sum(prod, parameter_shapes(config))


# —————————— Init ——————————

function init_params(config::MLPConfig)
    @assert (config.width >= 2) && (config.depth >= 2)
    p = [
        randn(Float32, config.width, 192) .* sqrt(2.0f0 / 192),
        zeros(Float32, config.width)
    ]
    for _ in 2:(config.depth - 1)
        append!(p, [randn(Float32, config.width, config.width) .* sqrt(2.0f0 / config.width), zeros(Float32, config.width)])
    end
    append!(p, [randn(Float32, 64, config.width) .* sqrt(1.0f0 / config.width), zeros(Float32, 64)])
    return Flatten(p)
end


# —————————— Algo ——————————

function mlp_ai(x::AbstractArray{Float32}, parameters, config::MLPConfig)
    if size(x) != (8, 8, 3)
        throw(ArgumentError("Wrong input tensor size for forward evaluation"))
    end
    result = vec(x)
    for i in 1:config.depth
        Wi, bi = parameters.components[2*i - 1:2*i]
        result = Wi * result .+ bi
        if i < config.depth
            result = relu.(result)
        end
    end
    result = softmax(result)
    return result
end


# —————————— Loss ——————————

function mlp_loss(parameters, sample, config)
    input, label = sample[1:2]
    prediction = mlp_ai(input, parameters, config)
    return -sum(vec(label) .* log.(prediction .+ 1.0f-7))
end

loss_function(::MLPConfig) = mlp_loss

predict(config::MLPConfig, x, parameters) = mlp_ai(x, parameters, config)