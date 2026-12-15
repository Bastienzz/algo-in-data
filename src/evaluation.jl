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
    "minimax-5" => Reversi.MinimaxPlayer(5)
]

# takes into account the 4 possible first moves
function test_accuracies(config::ModelConfig, parameters, samples; device::Symbol = :cpu)
    accuracies = [top1_accuracy(config, parameters, symmetric_samples(samples, k); device) for k in 1:N_SYMMETRIES]
    return (; zip(Symbol.(SYMMETRY_OPENINGS), accuracies)..., mean = sum(accuracies) / N_SYMMETRIES)
end

format_accuracies(a) = "accuracy by first move: " *
    join(("$m $(round(a[Symbol(m)]; digits = 4))" for m in SYMMETRY_OPENINGS), "  ") *
    "  | mean $(round(a.mean; digits = 4))"

_score(w, d, l) = w + d + l == 0 ? NaN : (w + 0.5 * d) / (w + d + l)
_percent(x) = string(round(100 * x; digits = 1), "%")

function evaluate_player(candidate, opponent; openings = 10, opening_plies = 8, seed = 42)
    openings > 0 || throw(ArgumentError("openings must be positive"))
    opening_plies >= 1 || throw(ArgumentError("opening_plies must be at least 1 (the first move)"))
    Random.seed!(seed)
    opening_rng = Random.Xoshiro(seed)
    per_first_move = cld(openings, length(SYMMETRY_OPENINGS))
    colours = (Reversi.BLACK, Reversi.WHITE)
    counts = Dict((colour, first_move) => [0, 0, 0] for colour in colours, first_move in SYMMETRY_OPENINGS) # W, D, L

    for first_move in SYMMETRY_OPENINGS, _ in 1:per_first_move
        opening = Reversi.ReversiGame()
        Reversi.make_move!(opening, first_move)
        for _ in 2:opening_plies
            Reversi.is_game_over(opening) && break
            moves = Reversi.valid_moves(opening)
            if isempty(moves)
                Reversi.pass!(opening)
            else
                Reversi.make_move!(opening, rand(opening_rng, moves))
            end
        end

        for colour in colours
            game = deepcopy(opening)
            players = Dict{Int, Reversi.Player}(
                colour => candidate,
                Reversi.opponent(colour) => opponent,
            )
            Reversi.game_loop!(game, players)

            winner = Reversi.get_winner(game)
            outcome = winner == colour ? 1 : winner == Reversi.EMPTY ? 2 : 3
            counts[(colour, first_move)][outcome] += 1
        end
    end

    total(keep) = sum(v for (k, v) in counts if keep(k))
    wins, draws, losses = total(_ -> true)
    black = _score(total(k -> k[1] == Reversi.BLACK)...)
    white = _score(total(k -> k[1] == Reversi.WHITE)...)
    by_first_move = Dict(m => _score(total(k -> k[2] == m)...) for m in SYMMETRY_OPENINGS)
    return (; wins, draws, losses, games = wins + draws + losses, score = _score(wins, draws, losses),
        black, white, by_first_move, counts)
end

function evaluate_against(candidate, opponents = default_opponents(); openings = 20, seed = 42, io::IO = stdout)
    results = Pair{String, Any}[]
    for (name, opponent) in opponents
        r = evaluate_player(candidate, opponent; openings, seed)
        println(io, rpad(name, 12), " W/D/L ", r.wins, "/", r.draws, "/", r.losses,
            " | score ", _percent(r.score),
            " | black ", _percent(r.black), "  white ", _percent(r.white),
            " | ", join(("$m " * _percent(r.by_first_move[m]) for m in SYMMETRY_OPENINGS), "  "))
        flush(io)
        push!(results, name => r)
    end
    return results
end
