import Optimisers
import Random

Base.@kwdef struct TrainConfig
    epochs::Int = 10
    batch_size::Int = 1               # gradients averaging
    learning_rate::Float64 = 1e-4
    schedule::Symbol = :constant      # constant or cosine (-> 10% of initial)
    warmup_steps::Int = 0             # linear warm-up
    eval_subset::Int = 0              # train loss take time => number for which we evaluate (if >, clip) (0 = all)
    validation_subset::Int = 0        # same
    seed::Int = 42
    device::Symbol = :cpu             # cpu or gpu
    batched::Bool = false             # true = one graph per batch
    log_every::Int = 10_000
    augment::Bool = false             # using the 4 safe symmetries
end


# —————————— Util ——————————

function build_optimiser(c::TrainConfig)
    return Optimisers.Adam(c.learning_rate)
end

uses_schedule(c::TrainConfig) = c.schedule !== :constant || c.warmup_steps > 0

function learning_rate_at(c::TrainConfig, step, total_steps)
    alpha = c.learning_rate
    if c.warmup_steps > 0 && step <= c.warmup_steps
        return alpha * step / c.warmup_steps
    elseif c.schedule === :cosine
        progress = (step - c.warmup_steps) / max(1, total_steps - c.warmup_steps)
        return alpha * (0.1 + 0.45 * (1 + cos(π * progress)))
    end
    return alpha
end

_subset(samples, n, rng) =
    (n <= 0 || n >= length(samples)) ? samples : samples[Random.randperm(rng, length(samples))[1:n]]

struct BatchBuffers{F}
    gradient::Vector{F}
    partial::Vector{F}
end
BatchBuffers(parameters, n) = BatchBuffers([zero(parameters) for _ in 1:n], [zero(parameters) for _ in 1:n])

function _add!(destination::Flatten, source::Flatten)
    foreach((a, b) -> a .+= b, destination.components, source.components)
    return destination
end
_fill_zero!(f::Flatten) = (foreach(a -> fill!(a, 0), f.components); f)

function batch_gradient!(accumulated, buffers::BatchBuffers, loss, parameters, samples, batch, model_config, T; batched = supports_batching(model_config))
    n_tasks = min(length(buffers.gradient), length(batch))
    chunks = collect(Iterators.partition(batch, cld(length(batch), n_tasks)))
    Threads.@sync for (c, chunk) in enumerate(chunks)
        Threads.@spawn begin
            gradient, partial = buffers.gradient[c], _fill_zero!(buffers.partial[c])
            if batched
                positions = make_batch(view(samples, chunk))
                gradient!(p -> loss(p, positions, model_config), gradient, parameters, T)
                foreach((a, g) -> a .+= length(chunk) .* g, partial.components, gradient.components)
            else
                for i in chunk
                    sample = expand_sample(samples[i])
                    gradient!(p -> loss(p, sample, model_config), gradient, parameters, T)
                    _add!(partial, gradient)
                end
            end
        end
    end
    _fill_zero!(accumulated)
    for c in eachindex(chunks)
        _add!(accumulated, buffers.partial[c])
    end
    foreach(a -> a ./= length(batch), accumulated.components)
    return accumulated
end


# —————————— Train ——————————

function train(;
        loss,
        parameters,
        samples,
        validation,
        model_config,
        config::TrainConfig = TrainConfig(),
        optimiser = build_optimiser(config),
        epochs = config.epochs,
        seed = config.seed,
        callback = (parameters, metrics) -> nothing,
    )
    if isempty(samples) || isempty(validation) || epochs < 0
        throw(ArgumentError("Training or validation samples are empty for train or epochs < 0"))
    end
    device = config.device
    T = value_type(device)

    parameters = to_device(device, deepcopy(parameters))
    accumulated = zero(parameters)

    buffers = BatchBuffers(parameters, device === :cpu ? Threads.nthreads() : 1)
    batched = (config.batched || device !== :cpu) && supports_batching(model_config)
    loss(parameters, sample_to_device(device, expand_sample(first(samples))), model_config) # warm-up to avoid crashing

    state = Optimisers.setup(optimiser, parameters.components)
    rng = Random.Xoshiro(seed)
    order = collect(eachindex(samples))

    augment_rng = Random.Xoshiro(seed + 2)   # so that if no augmentation, unchanged

    eval_rng = Random.Xoshiro(seed + 1)
    train_eval = _subset(samples, config.eval_subset, eval_rng)
    validation_eval = _subset(validation, config.validation_subset, eval_rng)
    validation_orientations = [symmetric_samples(validation_eval, k) for k in 1:N_SYMMETRIES]

    steps_per_epoch = cld(length(order), config.batch_size)
    total_steps = epochs * steps_per_epoch
    log_interval = max(1, cld(config.log_every, config.batch_size))
    step = 0
    alpha = config.learning_rate

    history = NamedTuple[]
    best_parameters = deepcopy(parameters)
    best_loss = Inf
    best_epoch = 0
    training_seconds = 0.0

    for epoch in 0:epochs
        if epoch > 0
            training_seconds += @elapsed begin
                Random.shuffle!(rng, order)
                for (b, batch) in enumerate(Iterators.partition(order, config.batch_size))
                    step += 1
                    if uses_schedule(config)
                        alpha = learning_rate_at(config, step, total_steps)
                        Optimisers.adjust!(state, alpha)
                    end
                    # mean gradient over the batch, computed on all threads
                    if config.augment
                        batch_samples = augment_batch(augment_rng, samples, batch)
                        batch_gradient!(accumulated, buffers, loss, parameters, batch_samples, eachindex(batch_samples),
                            model_config, T; batched)
                    else
                        batch_gradient!(accumulated, buffers, loss, parameters, samples, batch, model_config, T; batched)
                    end
                    state, updated = Optimisers.update!(state, parameters.components, accumulated.components)
                    parameters = Flatten(updated)
                    if b % log_interval == 0 || b == steps_per_epoch
                        println("epoch=$epoch positions=$(min(b * config.batch_size, length(order)))/$(length(order))")
                        flush(stdout)
                    end
                end
            end
        end
        println("epoch=$epoch: Evaluating training and validation losses...")
        evaluation_started = time()
        metrics = (
            epoch = epoch,
            train_loss = mean_loss(loss, parameters, train_eval, model_config; device),
            validation_loss = mean_loss(loss, parameters, validation_eval, model_config; device),
            validation_accuracy = model_config isa ModelConfig ?
                top1_accuracy(model_config, parameters, validation_eval; device) : NaN,
            # mean over the 4 orientations
            validation_accuracy_all = model_config isa ModelConfig ?
                sum(v -> top1_accuracy(model_config, parameters, v; device), validation_orientations) / N_SYMMETRIES : NaN,
            learning_rate = alpha,
            training_seconds = training_seconds,
        )
        println("Evaluation took ", round(time() - evaluation_started; digits = 1), "s")
        if !isfinite(metrics.train_loss) || !isfinite(metrics.validation_loss)
            error("Nonfinite loss at epoch $epoch")
        end
        push!(history, metrics)
        if metrics.validation_loss < best_loss
            best_loss = metrics.validation_loss
            best_parameters = deepcopy(parameters)
            best_epoch = epoch
        end
        println(metrics)
        flush(stdout)
        callback(parameters, metrics)
    end

    return (;
        parameters = best_parameters,
        final_parameters = parameters,
        best_epoch,
        history,
    )
end


# —————————— Conf ——————————

function model_config_from_dict(d::AbstractDict)
    kind = get(d, "type", "transformer")
    fields = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in d if k != "type")
    kind == "transformer" && return TransformerConfig(; fields...)
    kind == "mlp" && return MLPConfig(; fields...)
    throw(ArgumentError("Unknown model type \"$kind\" (expected \"transformer\" or \"mlp\")"))
end

function train_config_from_dict(d::AbstractDict; seed = 42)
    as_symbol = ("schedule", "device")
    fields = Dict{Symbol, Any}(Symbol(k) => (k in as_symbol ? Symbol(v) : v) for (k, v) in d)
    haskey(fields, :seed) || (fields[:seed] = seed)
    return TrainConfig(; fields...)
end


# —————————— Expe ——————————

function run_experiment(
        model_config::ModelConfig,
        train_config::TrainConfig = TrainConfig();
        name = "run",
        years = 2024:2025,
        checkpoint = nothing,
        eval_every = 1,
        openings = 20,
        opponents = default_opponents(),
        runs_directory = "runs",
        config_file = nothing,
    )
    mkpath(runs_directory)
    run_dir = mktempdir(runs_directory; prefix = name * "-", cleanup = false)
    println("Run directory: ", abspath(run_dir))
    isnothing(config_file) || cp(config_file, joinpath(run_dir, "config.toml"))
    write(joinpath(run_dir, "settings.txt"), """
        model    = $model_config
        training = $train_config
        years    = $(collect(years))
        start    = $(something(checkpoint, "random initialisation"))
        parameters = $(n_parameters(model_config))
        """)

    println("Preparing data...")
    data_seconds = @elapsed data = prepare_data(; seed = train_config.seed, years)
    println("Data ready in $(round(data_seconds; digits = 1))s: ",
        "$(length(data.train)) train, $(length(data.validation)) validation, $(length(data.test)) test positions")

    initial = if isnothing(checkpoint)
        Random.seed!(train_config.seed)
        init_params(model_config)
    else
        player = load_player(checkpoint)
        player.config == model_config ||
            throw(ArgumentError("Checkpoint has configuration $(player.config), expected $model_config"))
        player.parameters
    end

    history_path = joinpath(run_dir, "history.csv")
    write(history_path, "epoch,train_loss,validation_loss,validation_accuracy,validation_accuracy_all,learning_rate,training_seconds\n")
    best_loss = Ref(Inf)
    callback = function (parameters, metrics)
        open(history_path, "a") do io
            println(io, join((metrics.epoch, metrics.train_loss, metrics.validation_loss,
                metrics.validation_accuracy, metrics.validation_accuracy_all, metrics.learning_rate,
                metrics.training_seconds), ","))
        end
        save_player(joinpath(run_dir, "last.safetensors"), parameters, model_config)
        if metrics.validation_loss < best_loss[]
            best_loss[] = metrics.validation_loss
            save_player(joinpath(run_dir, "best.safetensors"), parameters, model_config)
        end
        if openings > 0 && eval_every > 0 &&
                (metrics.epoch % eval_every == 0 || metrics.epoch == train_config.epochs)
            println("epoch=$(metrics.epoch) games against the bots:")
            evaluate_against(Player(model_config, to_cpu(parameters)), opponents;
                openings, seed = train_config.seed)
        end
    end

    loss = loss_function(model_config)
    result = train(; loss, parameters = initial, samples = data.train, validation = data.validation,
        model_config, config = train_config, callback)

    device = train_config.device
    test_loss = mean_loss(loss, result.parameters, data.test, model_config; device)
    test = test_accuracies(model_config, result.parameters, data.test; device)
    test_accuracy = test.f5
    best = result.history[result.best_epoch + 1]
    summary = """
        best_epoch              = $(result.best_epoch)
        validation_loss         = $(best.validation_loss)
        validation_accuracy     = $(best.validation_accuracy)
        validation_accuracy_all = $(best.validation_accuracy_all)
        test_loss               = $test_loss
        test_accuracy           = $test_accuracy
        $(format_accuracies(test))
        """
    write(joinpath(run_dir, "summary.txt"), summary)
    println(summary)
    println("Saved model: ", joinpath(run_dir, "best.safetensors"))
    return (; result..., run_dir, test_loss, test_accuracy, test_accuracies = test)
end