using HomeworkAD
using Test
import LinearAlgebra
import JLArrays
import Optimisers
import Random
import Reversi
import TOML

const AD = HomeworkAD
const CGE = AD.CGE

function random_record(rng)
    game = Reversi.ReversiGame()
    moves = String[]
    while !Reversi.is_game_over(game)
        available = Reversi.valid_moves(game)
        if isempty(available)
            push!(moves, "pass")
            Reversi.pass!(game; force = true)
        else
            move = rand(rng, available)
            push!(moves, Reversi.position_to_string(move))
            Reversi.make_move!(game, move)
        end
    end
    return (; moves)
end

function start_sample()
    game = Reversi.ReversiGame()
    label = zeros(Float32, 8, 8)
    move = first(Reversi.valid_moves(game))
    label[move.row, move.col] = 1.0f0
    return game, (AD.game_to_input(game), label, AD.legal_move_mask(game))
end

const SMALL_TRANSFORMER = TransformerConfig(d_model = 32, n_heads = 2, n_layers = 1, ffn_mult = 2)
const TINY_TRANSFORMER = TransformerConfig(d_model = 8, n_heads = 2, n_layers = 1, ffn_mult = 1)

@testset "Encoding of the board" begin
    game, (input, label, mask) = start_sample()
    @test size(input) == (8, 8, 3) && size(mask) == (64, 1)
    @test sum(input[:, :, 1]) == 2 && sum(input[:, :, 2]) == 2          # 2 + 2 discs
    @test sum(input[:, :, 3]) == 4                                      # 4 legal moves at the start
    @test count(isfinite, mask) == length(Reversi.valid_moves(game))
    @test (input[:, :, 3] .== 1) == isfinite.(reshape(mask, 8, 8))      # channel 3 agrees with the mask
end

@testset "Samples of a whole game" begin
    # Checks that the board, the label and the mask use the same orientation on every move:
    # the move played must be legal and on an empty square.
    records = Any[random_record(Random.Xoshiro(seed)) for seed in 1:5]
    wthor = joinpath(@__DIR__, "..", "data", "wthor", "WTH_2025.wtb")
    isfile(wthor) && push!(records, first(last(read_wthor_records(wthor))))
    for record in records
        samples = AD.record_to_transformer_samples(record)
        @test length(samples) == count(!=("pass"), record.moves)
        for (input, label, mask) in samples
            square = argmax(vec(label))
            @test sum(label) == 1
            @test isfinite(mask[square])                                    # the move played is legal
            @test vec(input[:, :, 1] .+ input[:, :, 2])[square] == 0        # … on an empty square
            @test all(input[:, :, 1] .* input[:, :, 2] .== 0)               # no square is both mine and theirs
            @test (input[:, :, 3] .== 1) == isfinite.(reshape(mask, 8, 8))
        end
    end
end

@testset "MLP" begin
    _, sample = start_sample()
    config = MLPConfig(256, 3)
    parameters = init_params(config)
    @test length(parameters) == n_parameters(config)
    @test size(parameters.components[1]) == (256, 192)                 # 8 × 8 × 3 inputs

    prediction = AD.mlp_ai(sample[1], parameters, config)
    @test size(prediction) == (64,)
    @test sum(prediction) ≈ 1
    @test isfinite(AD.mlp_loss(parameters, sample, config))

    gradients = AD.gradient(p -> AD.mlp_loss(p, sample, config), parameters)
    @test all(g -> all(isfinite, g), gradients.components)
    @test any(g -> any(!iszero, g), gradients.components)
end

@testset "Transformer" begin
    _, sample = start_sample()
    default = init_params(TransformerConfig())
    @test length(default.components) == 74
    @test length(default) == 71_425

    for config in (TransformerConfig(), SMALL_TRANSFORMER)
        parameters = init_params(config)
        @test length(parameters) == n_parameters(config)
        @test size(AD.transformer_ai(sample[1], parameters, config)) == (64, 1)
        loss = p -> AD.transformer_loss(p, sample, config)
        @test isfinite(loss(parameters))
        gradients = AD.gradient(loss, parameters)
        @test all(g -> all(isfinite, g), gradients.components)
        @test any(g -> any(!iszero, g), gradients.components)
    end

    x = randn(Random.Xoshiro(1), Float32, 64, 32)
    y = AD.transformer_layernorm(x, ones(Float32, 1, 32), zeros(Float32, 1, 32))
    @test all(abs.(sum(y; dims = 2) ./ 32) .< 1.0f-4)                  # mean 0
    @test all(abs.(sum(y .^ 2; dims = 2) ./ 32 .- 1) .< 1.0f-2)        # variance 1
end

@testset "Transformer gradient matches forward mode" begin
    _, sample = start_sample()
    Random.seed!(3)
    parameters = init_params(TINY_TRANSFORMER)
    loss = p -> AD.transformer_loss(p, sample, TINY_TRANSFORMER)
    reverse = reduce(vcat, vec.(AD.gradient(loss, parameters).components))
    for i in rand(Random.Xoshiro(1), 1:length(parameters), 30)        # 30 random entries
        @test reverse[i] ≈ Forward.gradient(loss, parameters, i) atol = 1e-5
    end
end

# original transformer loss
function reference_transformer_loss(parameters, (input, label, mask), c)
    index = AD.parameter_index(c)
    p(name) = parameters.components[index[name]]
    h = reshape(input, 64, 3) * p("embed.W") .+ p("embed.pos")
    for l in 1:c.n_layers
        b = "block$l."
        z = AD.transformer_layernorm(h, p(b * "ln1.gamma"), p(b * "ln1.beta"))
        heads = typeof(h)[]
        for k in 1:c.n_heads
            hk = b * "head$k."
            Q, K, V = (z * p(hk * "W$m") .+ p(hk * "b$m") for m in ("q", "k", "v"))
            push!(heads, AD.row_softmax((Q * LinearAlgebra.adjoint(K)) ./ sqrt(Float32(c.d_model ÷ c.n_heads))) * V)
        end
        h = h .+ (reduce(hcat, heads) * p(b * "Wo") .+ p(b * "bo"))
        z = AD.transformer_layernorm(h, p(b * "ln2.gamma"), p(b * "ln2.beta"))
        h = h .+ (AD.relu.(z * p(b * "W1") .+ p(b * "b1")) * p(b * "W2") .+ p(b * "b2"))
    end
    prediction = AD.transformer_layernorm(h, p("final.gamma"), p("final.beta")) * p("out.W") .+ p("out.b")
    masked = prediction .+ mask
    shift = maximum(masked)
    return sum(log.(sum(exp.(masked .- shift); dims = 1))) - sum(reshape(label, 64, 1) .* (prediction .- shift))
end

stacked(gradients) = Flatten([reduce(vcat, [g.components[i] for g in gradients]) for i in eachindex(gradients[1].components)])
mean_of(gradients) = Flatten([sum(g.components[i] for g in gradients) ./ length(gradients) for i in eachindex(gradients[1].components)])
close_to(a, b) = all(isapprox.(a.components, b.components; rtol = 1e-4, atol = 1e-6))

@testset "Batching: the three batched operations" begin
    rng = Random.Xoshiro(31)
    B, d, dh = 3, 16, 8
    # positional embedding: hbar = W and posbar = sum of the B blocks of W
    h, pos, W = randn(rng, Float32, 64B, d), randn(rng, Float32, 64, d), randn(rng, Float32, 64B, d)
    g = AD.gradient(w -> sum(W .* AD.add_positions(w.components...)), Flatten(h, pos))
    @test g.components[1] ≈ W
    @test g.components[2] ≈ sum(W[AD.board_rows(b), :] for b in 1:B)

    # attention: the batched node = elementary attention board by board (values and gradients)
    Q, K, V = (randn(rng, Float32, 64B, dh) for _ in 1:3)
    W = randn(rng, Float32, 64B, dh)
    elementary(Q, K, V) = AD.row_softmax((Q * LinearAlgebra.adjoint(K)) ./ sqrt(Float32(dh))) * V
    @test AD.batched_attention(Q, K, V) ≈ reduce(vcat, [elementary((X[AD.board_rows(b), :] for X in (Q, K, V))...) for b in 1:B])
    batched = AD.gradient(w -> sum(W .* AD.batched_attention(w.components...)), Flatten(Q, K, V))
    per_board = [AD.gradient(w -> sum(W[AD.board_rows(b), :] .* elementary(w.components...)),
        Flatten([X[AD.board_rows(b), :] for X in (Q, K, V)])) for b in 1:B]
    @test close_to(batched, stacked(per_board))
end

@testset "Batching: loss of B positions = mean of the original per-position losses" begin
    samples = AD.record_to_transformer_samples(random_record(Random.Xoshiro(32)))[1:5]
    parameters = init_params(SMALL_TRANSFORMER)
    batch = AD.make_batch(AD.compact_sample.(samples))
    @test AD.n_boards(batch) == 5
    reference = [reference_transformer_loss(parameters, s, SMALL_TRANSFORMER) for s in samples]
    @test AD.transformer_loss(parameters, batch, SMALL_TRANSFORMER) ≈ sum(reference) / 5 rtol = 1e-5
    batched = AD.gradient(p -> AD.transformer_loss(p, batch, SMALL_TRANSFORMER), parameters)
    per_position = [AD.gradient(p -> reference_transformer_loss(p, s, SMALL_TRANSFORMER), parameters) for s in samples]
    @test close_to(batched, mean_of(per_position))
    # one position through the batched code = the original loss
    @test AD.transformer_loss(parameters, samples[1], SMALL_TRANSFORMER) ≈ reference[1] rtol = 1e-5
    # the scores of a batch = the scores of each board on its own
    scores = AD.transformer_ai(batch.input, parameters, SMALL_TRANSFORMER)
    @test scores ≈ reduce(vcat, [AD.transformer_ai(s[1], parameters, SMALL_TRANSFORMER) for s in samples]) rtol = 1e-4
end

@testset "Batching: gradient matches forward mode" begin
    samples = AD.record_to_transformer_samples(random_record(Random.Xoshiro(33)))[1:3]
    batch = AD.make_batch(samples)
    Random.seed!(4)
    parameters = init_params(TINY_TRANSFORMER)
    loss = p -> AD.transformer_loss(p, batch, TINY_TRANSFORMER)
    reverse = reduce(vcat, vec.(AD.gradient(loss, parameters).components))
    for i in rand(Random.Xoshiro(2), 1:length(parameters), 20)
        @test reverse[i] ≈ Forward.gradient(loss, parameters, i) atol = 1e-5
    end
end

@testset "Fused LayerNorm and softmax = elementary operations" begin
    rng = Random.Xoshiro(31)
    x, gamma, beta = randn(rng, Float32, 128, 16), randn(rng, Float32, 1, 16), randn(rng, Float32, 1, 16)
    weights = randn(rng, Float32, 128, 16)                    # a random linear loss on the output
    v = randn(rng, Float32, 64); v_weights = randn(rng, Float32, 64)
    functions = [
        "layernorm" => (w -> sum(weights .* AD.transformer_layernorm(w.components...)), Flatten([x, gamma, beta])),
        "row softmax" => (w -> sum(weights .* AD.row_softmax(only(w.components))), Flatten([x])),
        "softmax" => (w -> sum(v_weights .* AD.softmax(only(w.components))), Flatten([v])),
    ]
    for (name, (f, input)) in functions
        AD.use_fused!(false)
        value, expected = f(input), AD.gradient(f, input)
        AD.use_fused!(true)
        @test f(input) ≈ value rtol = 1e-5
        result = AD.gradient(f, input)
        @test all(isapprox.(result.components, expected.components; rtol = 1e-4, atol = 1e-5))
    end
    # the graph of a transformer is much smaller, with the same gradient
    samples = AD.compact_sample.(AD.record_to_transformer_samples(random_record(Random.Xoshiro(32)))[1:4])
    batch, parameters = AD.make_batch(samples), init_params(SMALL_TRANSFORMER)
    loss = p -> AD.transformer_loss(p, batch, SMALL_TRANSFORMER)
    nodes(p) = length(CGE.topological_order(loss(Flatten(AD.VectNode{AD.Value}.(p.components)))))
    AD.use_fused!(false)
    expected, elementary_nodes = AD.gradient(loss, parameters), nodes(parameters)
    AD.use_fused!(true)
    @test all(isapprox.(AD.gradient(loss, parameters).components, expected.components; rtol = 1e-3, atol = 1e-5))
    @test nodes(parameters) < elementary_nodes
end

@testset "Training step" begin
    samples = AD.record_to_transformer_samples(random_record(Random.Xoshiro(7)))[1:8]
    config = TrainConfig(epochs = 1, batch_size = 4, learning_rate = 1e-3,
        schedule = :cosine, warmup_steps = 1, log_every = 1_000_000)
    initial = init_params(SMALL_TRANSFORMER)
    result = AD.train(; loss = AD.transformer_loss, parameters = initial, samples,
        validation = samples, model_config = SMALL_TRANSFORMER, config)
    @test length(result.history) == 2                                   # epochs 0 and 1
    @test all(m -> isfinite(m.train_loss) && isfinite(m.validation_loss), result.history)
    @test any(a != b for (a, b) in zip(initial.components, result.final_parameters.components))
    @test result.history[end].learning_rate < 1e-3                      # the cosine schedule decayed
end

@testset "Compact samples" begin
    samples = AD.record_to_transformer_samples(random_record(Random.Xoshiro(11)))
    compact = AD.compact_sample.(samples)
    @test sizeof(eltype(compact)) <= 32     # compacted
    @test all(AD.expand_sample(c) == s for (c, s) in zip(compact, samples))

    result = AD.train(; loss = AD.transformer_loss, parameters = init_params(SMALL_TRANSFORMER),
        samples = compact[1:8], validation = compact[1:8], model_config = SMALL_TRANSFORMER,
        config = TrainConfig(epochs = 1, batch_size = 4, log_every = 1_000_000))
    @test all(m -> isfinite(m.train_loss) && isfinite(m.validation_loss), result.history)
end

@testset "Board symmetries" begin
    maps = AD.SYMMETRY_MAPS
    @test all(sort(m) == 1:64 for m in maps)                               # permutations of the squares
    @test all(m[m] == 1:64 for m in maps)                                  # each one is its own inverse
    @test all(any(maps[k] == maps[i][maps[j]] for k in eachindex(maps)) for i in eachindex(maps), j in eachindex(maps))  # a group

    # the starting position and its legal moves do not change
    game, sample = start_sample()
    start = AD.compact_sample(sample)
    for k in 1:AD.N_SYMMETRIES
        moved = symmetric_sample(start, k)
        @test (moved.mine, moved.theirs, moved.legal) == (start.mine, start.theirs, start.legal)
    end
    # the first move f5 is sent to the 4 openings in SYMMETRY_OPENINGS
    f5 = AD._square(AD.move_to_index("f5")...)
    @test [AD._square(AD.move_to_index(m)...) for m in AD.SYMMETRY_OPENINGS] == [maps[k][f5] for k in 1:AD.N_SYMMETRIES]

    # a whole game played through a symmetry gives the symmetric samples (same legal moves, same flips)
    to_string((row, col)) = string('a' + col - 1, row)
    record = random_record(Random.Xoshiro(21))
    samples = AD.compact_sample.(AD.record_to_transformer_samples(record))
    for k in 1:AD.N_SYMMETRIES
        moved_record = (; moves = [m == "pass" ? m : to_string(AD.SYMMETRY_FUNCTIONS[k](AD.move_to_index(m)...))
            for m in record.moves])
        moved = AD.compact_sample.(AD.record_to_transformer_samples(moved_record))
        @test moved == symmetric_samples(samples, k)
    end
    @test symmetric_samples(symmetric_samples(samples, 2), 2) == samples

    # training with augmentation runs, and reports the accuracy in the 4 orientations
    result = AD.train(; loss = AD.transformer_loss, parameters = init_params(SMALL_TRANSFORMER),
        samples = samples[1:8], validation = samples[1:8], model_config = SMALL_TRANSFORMER,
        config = TrainConfig(epochs = 1, batch_size = 4, augment = true, log_every = 1_000_000))
    @test all(m -> isfinite(m.train_loss) && 0 <= m.validation_accuracy_all <= 1, result.history)
    accuracies = test_accuracies(SMALL_TRANSFORMER, result.parameters, samples)
    @test keys(accuracies) == (:f5, :c4, :e6, :d3, :mean)
    @test accuracies.mean ≈ (accuracies.f5 + accuracies.c4 + accuracies.e6 + accuracies.d3) / 4
end

@testset "Batch gradient on threads = mean of the gradients" begin
    samples = AD.compact_sample.(AD.record_to_transformer_samples(random_record(Random.Xoshiro(12)))[1:6])
    parameters = init_params(SMALL_TRANSFORMER)
    expected = zero(parameters)
    for s in samples
        g = AD.gradient(p -> AD.transformer_loss(p, AD.expand_sample(s), SMALL_TRANSFORMER), parameters)
        foreach((a, b) -> a .+= b ./ length(samples), expected.components, g.components)
    end
    for n_tasks in (1, 2, 4)
        for batched in (true, false)          # one graph per chunk, or one graph per position
            result = AD.batch_gradient!(zero(parameters), AD.BatchBuffers(parameters, n_tasks),
                AD.transformer_loss, parameters, samples, eachindex(samples), SMALL_TRANSFORMER, AD.Value; batched)
            @test all(isapprox.(result.components, expected.components; rtol = 1e-5, atol = 1e-6))  # Float32 rounding
        end
    end
end

# test of the gpu code path, using JLArrays.jl as a CPU-based GPU-like array type
const JLValue = AD.device_value_type(JLArrays.JLArray)
AD.CGE.convert_value(::Type{JLValue}, value::Number) = Float32(value)
AD.CGE.convert_value(::Type{JLValue}, value::AbstractArray) = JLArrays.JLArray(Float32.(Array(value)))
AD.value_type(::Val{:jl}) = JLValue
AD.to_device(::Val{:jl}, x::AbstractArray) = JLArrays.JLArray(Float32.(Array(x)))
AD.to_device(::Val{:jl}, x::Number) = Float32(x)

@testset "GPU code path (on GPU-like arrays)" begin
    JLArrays.allowscalar(false)                     # like a real GPU
    try
        samples = AD.compact_sample.(AD.record_to_transformer_samples(random_record(Random.Xoshiro(41)))[1:8])
        Random.seed!(5)
        parameters = init_params(SMALL_TRANSFORMER)
        on_device = AD.to_device(:jl, parameters)
        @test on_device.components[1] isa JLArrays.JLArray

        # the gradient of a batch on the device = on the CPU
        batch = AD.make_batch(samples)
        loss = p -> AD.transformer_loss(p, batch, SMALL_TRANSFORMER)
        cpu = AD.gradient(loss, parameters)
        device = AD.gradient!(loss, zero(on_device), on_device, AD.value_type(:jl))
        @test all(isapprox.(cpu.components, Array.(device.components); rtol = 1e-4, atol = 1e-6))

        # evaluation on the device = on the CPU
        @test AD.mean_loss(AD.transformer_loss, on_device, samples, SMALL_TRANSFORMER; device = :jl) ≈
            AD.mean_loss(AD.transformer_loss, parameters, samples, SMALL_TRANSFORMER) rtol = 1e-4
        @test AD.top1_accuracy(SMALL_TRANSFORMER, on_device, samples; device = :jl) ≈
            AD.top1_accuracy(SMALL_TRANSFORMER, parameters, samples) atol = 0.13

        # a whole epoch on the device; the result is saved and played on the CPU
        result = AD.train(; loss = AD.transformer_loss, parameters, samples, validation = samples,
            model_config = SMALL_TRANSFORMER,
            config = TrainConfig(epochs = 1, batch_size = 4, learning_rate = 1e-3, device = :jl, log_every = 10^9))
        @test all(m -> isfinite(m.train_loss) && isfinite(m.validation_loss), result.history)
        @test result.parameters.components[1] isa JLArrays.JLArray
        mktempdir() do directory
            path = save_player(joinpath(directory, "gpu.safetensors"), result.parameters, SMALL_TRANSFORMER)
            player = load_player(path)
            @test player.parameters.components[1] isa Matrix{Float32}
            game = Reversi.ReversiGame()
            @test Reversi.get_move(player, game) in Reversi.valid_moves(game)
        end
    finally
        JLArrays.allowscalar(true)
    end
end

@testset "Save, load and play" begin
    for config in (TransformerConfig(), SMALL_TRANSFORMER, MLPConfig(32, 2))
        parameters = init_params(config)
        mktempdir() do directory
            path = joinpath(directory, "model.safetensors")
            save_player(path, parameters, config)
            player = load_player(path)
            @test player.config == config
            @test all(player.parameters.components .== parameters.components)
            game = Reversi.ReversiGame()
            @test Reversi.get_move(player, game) in Reversi.valid_moves(game)
            result = evaluate_player(player, Reversi.RandomPlayer(); openings = 1)  # 4 first moves × 2 colours
            @test result.wins + result.draws + result.losses == result.games == 8
            @test 0 <= result.black <= 1 && 0 <= result.white <= 1
            @test sort(collect(keys(result.by_first_move))) == sort(collect(AD.SYMMETRY_OPENINGS))
            @test result.score ≈ (result.black + result.white) / 2
        end
    end
end

@testset "Tournament checkpoint" begin
    # The tournament only accepts transformer-based players
    player = HomeworkAD.load_player()
    @test player.config isa TransformerConfig
    game = Reversi.ReversiGame()
    @test Reversi.get_move(player, game) in Reversi.valid_moves(game)
end

@testset "Config files" begin
    for file in readdir(joinpath(@__DIR__, "..", "configs"); join = true)
        endswith(file, ".toml") || continue
        config = TOML.parsefile(file)
        model = AD.model_config_from_dict(config["model"])
        training = AD.train_config_from_dict(get(config, "training", Dict()))
        @test n_parameters(model) > 0
        @test training isa TrainConfig
    end
end
