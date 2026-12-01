evaluation_batch(device::Symbol) = device === :cpu ? 16 : 1024     # number of samples to evaluate in parallel

function _parallel_sum(f, samples, device::Symbol)
    n = device === :cpu ? Threads.nthreads() : 1
    n == 1 && return sum(f, samples; init = 0.0)
    tasks = [Threads.@spawn(sum(f, chunk; init = 0.0)) for chunk in Iterators.partition(samples, cld(length(samples), n))]
    return sum(fetch, tasks)
end

_evaluation_batches(samples, device) = collect(Iterators.partition(samples, evaluation_batch(device)))

function mean_loss(loss, parameters, samples, config; device::Symbol = :cpu)
    if supports_batching(config)
        total = _parallel_sum(_evaluation_batches(samples, device), device) do chunk
            length(chunk) * Float64(loss(parameters, sample_to_device(device, make_batch(chunk)), config))
        end
    else
        total = _parallel_sum(samples, device) do sample
            Float64(loss(parameters, sample_to_device(device, expand_sample(sample)), config))
        end
    end
    return total / length(samples)
end

function top1_accuracy(config::ModelConfig, parameters, samples; device::Symbol = :cpu)
    if supports_batching(config)
        correct = _parallel_sum(_evaluation_batches(samples, device), device) do chunk
            batch = make_batch(chunk)
            B = n_boards(batch)
            scores = reshape(Array(predict(config, to_device(device, batch.input), parameters)), 64, B)
            best = argmax(scores .+ reshape(batch.masks, 64, B); dims = 1)
            played = argmax(reshape(batch.labels, 64, B); dims = 1)
            Float64(count(best .== played))
        end
        return correct / length(samples)
    end
    correct = _parallel_sum(samples, device) do sample
        sample = expand_sample(sample)
        scores = vec(Array(predict(config, to_device(device, sample[1]), parameters)))
        if length(sample) >= 3
            scores = scores .+ vec(sample[3])
        end
        Float64(argmax(scores) == argmax(vec(sample[2])))
    end
    return correct / length(samples)
end

default_opponents() = [
    "random" => Reversi.RandomPlayer(),
    "greedy" => Reversi.GreedyPlayer(),
    "positional" => Reversi.HeuristicPlayer(),
    "mobility" => Reversi.MobilityPlayer(),
    "minimax-3" => Reversi.MinimaxPlayer(3),
]

function evaluate_player(candidate, opponent; openings = 10, opening_plies = 8, seed = 42)
    openings > 0 || throw(ArgumentError("openings must be positive"))
    opening_plies >= 0 || throw(ArgumentError("opening_plies must be nonnegative"))
    Random.seed!(seed)
    opening_rng = Random.Xoshiro(seed)
    wins = draws = losses = 0

    for _ in 1:openings
        opening = Reversi.ReversiGame()
        for _ in 1:opening_plies
            Reversi.is_game_over(opening) && break
            moves = Reversi.valid_moves(opening)
            if isempty(moves)
                Reversi.pass!(opening)
            else
                Reversi.make_move!(opening, rand(opening_rng, moves))
            end
        end

        for colour in (Reversi.BLACK, Reversi.WHITE)
            game = deepcopy(opening)
            players = Dict{Int, Reversi.Player}(
                colour => candidate,
                Reversi.opponent(colour) => opponent,
            )
            Reversi.game_loop!(game, players)

            winner = Reversi.get_winner(game)
            if winner == colour
                wins += 1
            elseif winner == Reversi.EMPTY
                draws += 1
            else
                losses += 1
            end
        end
    end

    return (; wins, draws, losses, score = (wins + 0.5 * draws) / (2 * openings))
end

function evaluate_against(candidate, opponents = default_opponents(); openings = 20, seed = 42, io::IO = stdout)
    results = Pair{String, Any}[]
    for (name, opponent) in opponents
        r = evaluate_player(candidate, opponent; openings, seed)
        println(io, rpad(name, 12), " W/D/L ", r.wins, "/", r.draws, "/", r.losses,
            " | score ", round(100 * r.score; digits = 1), "%")
        flush(io)
        push!(results, name => r)
    end
    return results
end
