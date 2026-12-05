#   julia --project=training scripts/benchmark_ad.jl [options]
#
#   --model=transformer|mlp     model to differentiate (default: transformer d=128, 4 layers)
#   --checkpoint=PATH           take the model and its weights from a checkpoint instead
#   --batch=16                  positions per gradient (transformer only; the MLP takes one position)
#   --unfused                   elementary LayerNorm / softmax instead of the fused nodes
#   --seconds=3                 time budget of each measurement
#
# 1. Phases: the steps of gradient! timed inside real gradient computations (they add up to one
#    gradient): mean time, share, memory and garbage-collection time of each, compared with the
#    forward pass on plain arrays.
# 2. Backward pass by operation: time of the pullbacks of each kind of node.
# 3. Profile by type of work: statistical profile of the full gradient, each sample sorted into
#    matrix products (BLAS), broadcasts, reductions, memory and garbage collection, ...
#
# BLAS runs on 1 thread, so the numbers do not depend on the number of cores.
# The positions come from random games (no data to download).

using HomeworkAD
import LinearAlgebra: BLAS
import Printf: @printf
import Profile
import Random
import Reversi

const AD = HomeworkAD
const CGE = AD.CGE

# ——————————  Settings  ——————————

function parse_arguments(args)
    options = Dict("model" => "transformer", "checkpoint" => "", "batch" => "16", "seconds" => "3")
    unfused = false
    for arg in args
        if arg == "--unfused"
            unfused = true
        elseif startswith(arg, "--") && occursin("=", arg)
            key, value = split(arg[3:end], "="; limit = 2)
            haskey(options, key) || error("Unknown option --$key")
            options[key] = value
        else
            error("Unknown argument $arg")
        end
    end
    return options, unfused
end

"""Positions of random games, as compact samples."""
function random_positions(n; seed = 42)
    rng = Random.Xoshiro(seed)
    samples = AD.CompactSample[]
    while length(samples) < n
        game, moves = Reversi.ReversiGame(), String[]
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
        append!(samples, AD.compact_sample.(AD.record_to_transformer_samples((; moves))))
    end
    return Random.shuffle(rng, samples)[1:n]
end

"""Model config, parameters, the loss as a function of the parameters only, positions per gradient."""
function make_problem(options)
    if isempty(options["checkpoint"])
        config = options["model"] == "mlp" ? MLPConfig() :
            TransformerConfig(d_model = 128, n_heads = 4, n_layers = 4, ffn_mult = 4)
        parameters = init_params(config)
    else
        player = load_player(options["checkpoint"])
        config, parameters = player.config, player.parameters
    end
    if config isa TransformerConfig
        batch = AD.make_batch(random_positions(parse(Int, options["batch"])))
        return config, parameters, p -> AD.transformer_loss(p, batch, config), AD.n_boards(batch)
    else
        sample = AD.expand_sample(only(random_positions(1)))
        return config, parameters, p -> AD.mlp_loss(p, sample, config), 1
    end
end

# what `gradient!` does before the backward pass: parameters as nodes, then the loss
build_graph(objective, parameters) = objective(Flatten(AD.VectNode{AD.Value}.(parameters.components)))


# ——————————  1. Phases  ——————————

"""One gradient, the same steps as `gradient!` (reverse_vectorized.jl) and `CGE.backward!`."""
function timed_gradient!(objective, gradients, parameters)
    wrap = @timed Flatten(AD.VectNode{AD.Value}.(parameters.components))
    nodes = wrap.value
    forward = @timed objective(nodes)                      # values + nodes + zero derivatives
    output = forward.value
    order = @timed CGE.topological_order(output)
    seed = @timed for node in order.value                  # derivatives to 0, the loss's to 1
        CGE.seed_metadata!(node.metadata, node === output)
    end
    pullbacks = @timed for node in Iterators.reverse(order.value)
        CGE.pullback!(node)
    end
    copy_out = @timed for i in eachindex(gradients.components)
        gradients.components[i] .= nodes.components[i].metadata.derivative
    end
    return (wrap, forward, order, seed, pullbacks, copy_out)
end

"""Mean time of `f()` in seconds, garbage collection included."""
function mean_time(f, seconds)
    f()
    GC.gc()
    runs, total, deadline = 0, 0.0, time() + seconds
    while runs < 5 || time() < deadline
        total += (@timed f()).time
        runs += 1
    end
    return total / runs
end

const PHASES = ("Wrap parameters in nodes", "Forward + graph building", "Topological order",
    "Seed derivatives", "Pullbacks (backward)", "Copy gradient out")

function bench_phases(objective, parameters, seconds)
    output = build_graph(objective, parameters)
    order = CGE.topological_order(output)
    values = sum(n -> Base.summarysize(n.value), order)
    derivatives = sum(n -> Base.summarysize(n.metadata.derivative), order)
    println("Graph: ", length(order), " nodes (", count(n -> !isnothing(n.op), order), " operations), ",
        sum(n -> length(n.args), order), " edges")
    @printf("Stored by the graph: values %.2f MiB + derivatives %.2f MiB\n", values / 2^20, derivatives / 2^20)

    gradients = zero(parameters)
    timed_gradient!(objective, gradients, parameters)       # compile
    GC.gc()
    runs, deadline = 0, time() + seconds
    spent, bytes, gc = zeros(length(PHASES)), zeros(length(PHASES)), zeros(length(PHASES))
    whole, whole_gc = 0.0, 0.0
    while runs < 5 || time() < deadline
        for (k, phase) in enumerate(timed_gradient!(objective, gradients, parameters))
            spent[k] += phase.time
            bytes[k] += phase.bytes
            gc[k] += phase.gctime
        end
        # check, alternating with the timed phases so both see the same conditions
        measured = @timed AD.gradient!(objective, gradients, parameters)
        whole += measured.time
        whole_gc += measured.gctime
        runs += 1
    end
    total = sum(spent)

    @printf("\nMean over %d gradients        %10s %8s %10s %10s\n", runs, "ms", "share", "MiB", "GC ms")
    for k in eachindex(PHASES)
        @printf("  %-28s %10.3f %7.1f%% %10.2f %10.3f\n", PHASES[k], 1e3 * spent[k] / runs,
            100 * spent[k] / total, bytes[k] / runs / 2^20, 1e3 * gc[k] / runs)
    end
    @printf("  %-28s %10.3f %7.1f%% %10.2f %10.3f\n", "Total = one gradient", 1e3 * total / runs, 100.0,
        sum(bytes) / runs / 2^20, 1e3 * sum(gc) / runs)

    # references, measured the same way (mean, garbage collection included)
    plain = mean_time(() -> objective(parameters), seconds / 2)
    @printf("\nCheck: gradient! timed as a whole %.3f ms, of which GC %.3f ms\n", 1e3 * whole / runs, 1e3 * whole_gc / runs)
    @printf("Reference: forward loss on plain arrays (no graph) %.3f ms\n", 1e3 * plain)
    @printf("Gradient / forward = %.1f (cheap gradient principle: a small constant)\n", whole / runs / plain)
end


# ——————————  2. Backward pass by operation  ——————————

const OPERATION_KIND = Dict(
    :* => "matrix product", :adjoint => "structure", :hcat => "structure",
    :sum => "reduction", :sum_dims => "reduction", :maximum => "reduction",
    :batched_attention => "fused node", :batched_cross_entropy => "fused node",
    :add_positions => "fused node", :layernorm => "fused node", :row_softmax => "fused node",
    :softmax => "fused node",
)
operation_kind(op) = startswith(String(op), "broadcast_") ? "broadcast" : get(OPERATION_KIND, op, "other")

function bench_operations(objective, parameters; repeats = 20)
    output = build_graph(objective, parameters)
    order = CGE.topological_order(output)
    times, counts = Dict{Symbol, Float64}(), Dict{Symbol, Int}()
    for repeat in 0:repeats             # repeat 0 compiles everything, not counted
        for node in order
            CGE.seed_metadata!(node.metadata, node === output)
        end
        for node in Iterators.reverse(order)
            isnothing(node.op) && continue
            start = time_ns()
            CGE.pullback!(node)
            elapsed = time_ns() - start
            repeat == 0 && continue
            times[node.op] = get(times, node.op, 0.0) + elapsed / repeats
            repeat == 1 && (counts[node.op] = get(counts, node.op, 0) + 1)
        end
    end
    total = sum(values(times))
    @printf("\n%-40s %6s %10s %8s\n", "Pullbacks of", "nodes", "ms", "share")
    for (op, t) in sort(collect(times); by = last, rev = true)
        @printf("%-40s %6d %10.3f %7.1f%%\n", "$op ($(operation_kind(op)))", counts[op], t / 1e6, 100 * t / total)
    end
    kinds = Dict{String, Float64}()
    for (op, t) in times
        kinds[operation_kind(op)] = get(kinds, operation_kind(op), 0.0) + t
    end
    println("By kind: ", join(("$k $(round(100 * t / total; digits = 1))%" for (k, t) in
        sort(collect(kinds); by = last, rev = true)), ", "))
    @printf("Total of the pullbacks: %.3f ms\n", total / 1e6)
end


# ——————————  3. Profile by type of work  ——————————

function frame_category(frame)
    func, file = lowercase(String(frame.func)), lowercase(String(frame.file))
    if frame.from_c
        (occursin("gc", func) || occursin("sweep", func) || occursin("mark", func)) && return "garbage collection"
        (occursin("alloc", func) || occursin("malloc", func)) && return "memory allocation"
        (occursin("gemm", func) || occursin("gemv", func) || occursin("blas", file) || occursin("blas", func)) &&
            return "matrix products (BLAS)"
        (occursin("memcpy", func) || occursin("memmove", func) || occursin("memset", func)) && return "copies and fills"
        (occursin("apply_generic", func) || occursin("jl_invoke", func) || occursin("lookup", func)) &&
            return "dynamic dispatch"
        return nothing
    end
    endswith(file, "broadcast.jl") && return "broadcasts"
    (endswith(file, "reducedim.jl") || endswith(file, "reduce.jl")) && return "reductions (sum, maximum)"
    (endswith(file, "matmul.jl") || endswith(file, "blas.jl")) && return "matrix products (BLAS)"
    occursin("computationgraphexplorer", file) && return "graph building and traversal"
    return nothing
end

function bench_profile(objective, parameters, seconds)
    gradients = zero(parameters)
    AD.gradient!(objective, gradients, parameters)
    Profile.clear()
    Profile.init(; delay = 0.0005)
    deadline = time() + seconds
    Profile.@profile while time() < deadline
        AD.gradient!(objective, gradients, parameters)
    end
    data = Profile.fetch(; include_meta = true)
    cache = Dict{UInt64, Union{Nothing, String}}()
    lookup(ip) = get!(cache, ip) do
        for frame in Profile.lookup(ip)     # several frames when functions were inlined
            category = frame_category(frame)
            category === nothing || return category
        end
        return nothing
    end
    # Each sample is: instruction pointers (innermost first), thread id, task id, clock,
    # sleep state, 0, 0. We keep the samples of this thread while it was running.
    counts, start = Dict{String, Int}(), 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        thread = data[i - Profile.META_OFFSET_THREADID]
        awake = data[i - Profile.META_OFFSET_SLEEPSTATE] == 1
        if thread == Threads.threadid() && awake
            category = "other"
            for ip in view(data, start:(i - Profile.META_OFFSET_THREADID - 1))
                found = lookup(ip)
                if found !== nothing
                    category = found
                    break
                end
            end
            counts[category] = get(counts, category, 0) + 1
        end
        start = i + 1
    end
    total = sum(values(counts))
    println("\nProfile of the full gradient: ", total, " samples")
    for (category, n) in sort(collect(counts); by = last, rev = true)
        @printf("  %-30s %6.1f%%\n", category, 100 * n / total)
    end
end


# ——————————  Main  ——————————

function main(args)
    options, unfused = parse_arguments(args)
    BLAS.set_num_threads(1)
    AD.use_fused!(!unfused)
    seconds = parse(Float64, options["seconds"])
    config, parameters, objective, positions = make_problem(options)

    println("Julia ", VERSION, ", BLAS threads: ", BLAS.get_num_threads())
    println("Model: ", config, ", ", AD.n_parameters(config), " parameters, ", positions,
        " position(s) per gradient, ", unfused ? "elementary" : "fused", " LayerNorm/softmax")
    println("Loss: ", objective(parameters))

    bench_phases(objective, parameters, seconds)
    bench_operations(objective, parameters)
    bench_profile(objective, parameters, seconds)
end

main(ARGS)