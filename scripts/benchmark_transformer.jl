# Gradient benchmark of the transformer, for several model sizes and batch sizes.
#
#   julia --project=training scripts/benchmark_transformer.jl [options]
#   julia --project=training-gpu scripts/benchmark_transformer.jl --device=gpu --batches=64,128,256,512
#
#   --sizes=small,medium,big    models to measure (see SIZES below)
#   --batches=1,16,64           boards per gradient (one graph for the whole batch)
#   --detail-batch=16           batch size of the detailed breakdown (0 = no breakdown)
#   --device=cpu|gpu            gpu: run with the training-gpu environment on a GPU node
#   --seconds=3                 time budget of each measurement (at least 3 runs)
#   --output=DIR                folder of the CSV files (default benchmarks/)
#
# 1. Overview, for each size and batch size (mean over several runs, garbage collection
#    included): forward on plain arrays, full gradient!, their ratio (cheap gradient
#    principle), time per position, memory allocated, share of garbage collection, graph size.
# 2. Breakdown of one gradient, for each size at --detail-batch:
#    a. phases, timed inside real gradients (they add up to one gradient);
#    b. backward pass by kind of node (matrix products, attention, LayerNorm, broadcasts, ...);
#    c. statistical profile: what the processor is doing (BLAS, garbage collection, memory
#       allocation, memory initialisation / copies, broadcasts, reductions, topological sort,
#       graph construction, ...), overall and split into forward and backward pass.
#    On GPU only the phases are measured: the profiler and the per-node timings see the CPU,
#    which mostly waits for the GPU.
# Every table is also saved as a CSV file (transformer_*_<device>.csv) to plot for the slides.
# BLAS runs on 1 thread. The positions come from random games (no data needed).

const DEVICE_ARGUMENT = findfirst(a -> startswith(a, "--device="), ARGS)
const DEVICE = isnothing(DEVICE_ARGUMENT) ? :cpu : Symbol(split(ARGS[DEVICE_ARGUMENT], "=")[2])
if DEVICE === :gpu
    using CUDA
end

using HomeworkAD
import LinearAlgebra: BLAS
import Printf: @printf
import Profile
import Random
import Reversi

const AD = HomeworkAD
const CGE = AD.CGE

const SIZES = Dict(
    "small" => TransformerConfig(d_model = 64, n_heads = 4, n_layers = 2, ffn_mult = 2),
    "medium" => TransformerConfig(d_model = 128, n_heads = 4, n_layers = 4, ffn_mult = 4),
    "big" => TransformerConfig(d_model = 192, n_heads = 6, n_layers = 6, ffn_mult = 4),
)
const ORDER = ("small", "medium", "big")

function parse_arguments(args)
    options = Dict("sizes" => "small,medium,big", "batches" => "1,16,64", "detail-batch" => "16",
        "device" => "cpu", "seconds" => "3", "output" => "benchmarks")
    for arg in args
        startswith(arg, "--") && occursin("=", arg) || error("Unknown argument $arg")
        key, value = split(arg[3:end], "="; limit = 2)
        haskey(options, key) || error("Unknown option --$key")
        options[key] = value
    end
    sizes = String.(split(options["sizes"], ","))
    all(in(keys(SIZES)), sizes) || error("Sizes must be among $(join(ORDER, ", "))")
    sort!(sizes; by = s -> findfirst(==(s), ORDER))
    return (; sizes, batches = parse.(Int, split(options["batches"], ",")),
        detail_batch = parse(Int, options["detail-batch"]), seconds = parse(Float64, options["seconds"]),
        output = options["output"])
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

# GPU operations are asynchronous: wait for them before stopping the clock
synchronize() = DEVICE === :gpu ? CUDA.synchronize() : nothing

"""Everything needed to differentiate the loss of `B` random positions for `config`."""
function make_problem(config, B)
    parameters = AD.to_device(DEVICE, init_params(config))
    batch = AD.make_batch(random_positions(B))                    # on the CPU, like in training
    objective = p -> AD.transformer_loss(p, batch, config)        # the batch is uploaded inside the graph
    return (; parameters, T = AD.value_type(DEVICE), objective, gradients = zero(parameters),
        device_batch = AD.sample_to_device(DEVICE, batch))
end

build_graph(problem) = problem.objective(Flatten(AD.VectNode{problem.T}.(problem.parameters.components)))

"""Mean time (s), share of garbage collection and CPU memory (bytes) of `f()`."""
function measure(f, seconds)
    f(); synchronize()                       # compile
    GC.gc()
    runs, time_total, gc_total, bytes = 0, 0.0, 0.0, 0
    deadline = time() + seconds
    while runs < 3 || time() < deadline
        stats = @timed (f(); synchronize())
        time_total += stats.time
        gc_total += stats.gctime
        bytes = stats.bytes
        runs += 1
    end
    return time_total / runs, gc_total / time_total, bytes, runs
end

function write_csv(path, rows)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        println(io, join(keys(first(rows)), ","))
        foreach(r -> println(io, join(values(r), ",")), rows)
    end
    println("Saved ", path)
end

# ——————————  1. Overview  ——————————

function overview(name, config, B, seconds)
    problem = make_problem(config, B)
    forward, _, _, _ = measure(() -> AD.transformer_loss(problem.parameters, problem.device_batch, config), seconds)
    gradient, gc_share, bytes, runs = measure(
        () -> AD.gradient!(problem.objective, problem.gradients, problem.parameters, problem.T), seconds)
    order = CGE.topological_order(build_graph(problem))
    graph_bytes = sum(n -> sizeof(n.value) + sizeof(n.metadata.derivative), order)   # on GPU: GPU memory
    return (; size = name, parameters = n_parameters(config), boards = B, runs,
        forward_ms = 1e3 * forward, gradient_ms = 1e3 * gradient, ratio = gradient / forward,
        ms_per_position = 1e3 * gradient / B, allocated_mib = bytes / 2^20, gc_percent = 100 * gc_share,
        nodes = length(order), graph_mib = graph_bytes / 2^20)
end

# ——————————  2a. Phases, timed inside real gradients  ——————————

const PHASES = ("wrap parameters", "forward + graph building", "topological order", "seed derivatives",
    "pullbacks (backward)", "copy gradient out")

"""One gradient with the same steps as `gradient!` and `CGE.backward!`, each one timed."""
function timed_gradient!(problem)
    timed(f) = @timed (value = f(); synchronize(); value)
    wrap = timed(() -> Flatten(AD.VectNode{problem.T}.(problem.parameters.components)))
    nodes = wrap.value
    forward = timed(() -> problem.objective(nodes))
    output = forward.value
    order = timed(() -> CGE.topological_order(output))
    seed = timed(() -> foreach(n -> CGE.seed_metadata!(n.metadata, n === output), order.value))
    pullbacks = timed(() -> foreach(CGE.pullback!, Iterators.reverse(order.value)))
    copy_out = timed(() -> foreach((g, n) -> g .= n.metadata.derivative,
        problem.gradients.components, nodes.components))
    return (wrap, forward, order, seed, pullbacks, copy_out)
end

function phases(name, problem, seconds)
    timed_gradient!(problem)
    GC.gc()
    runs, spent, gc = 0, zeros(length(PHASES)), zeros(length(PHASES))
    deadline = time() + seconds
    while runs < 3 || time() < deadline
        for (k, phase) in enumerate(timed_gradient!(problem))
            spent[k] += phase.time
            gc[k] += phase.gctime
        end
        runs += 1
    end
    total = sum(spent)
    return [(; size = name, phase = PHASES[k], ms = 1e3 * spent[k] / runs, percent = 100 * spent[k] / total,
        gc_ms = 1e3 * gc[k] / runs) for k in eachindex(PHASES)]
end

# ——————————  2b. Backward pass by kind of node  ——————————

const NODE_KIND = Dict(
    :* => "matrix products", :batched_attention => "attention (fused)", :layernorm => "LayerNorm (fused)",
    :batched_cross_entropy => "loss (fused)", :add_positions => "positions (fused)",
    :sum => "reductions", :sum_dims => "reductions", :maximum => "reductions",
    :hcat => "concatenate heads", :adjoint => "structure",
)
node_kind(op) = startswith(String(op), "broadcast_") ? "broadcasts (+, ReLU, ...)" : get(NODE_KIND, op, "other")

function pullbacks(name, problem; repeats = 10)
    output = build_graph(problem)
    order = CGE.topological_order(output)
    times = Dict{String, Float64}()
    for repeat in 0:repeats                  # repeat 0 compiles, not counted
        foreach(n -> CGE.seed_metadata!(n.metadata, n === output), order)
        for node in Iterators.reverse(order)
            isnothing(node.op) && continue
            start = time_ns()
            CGE.pullback!(node)
            elapsed = time_ns() - start
            repeat == 0 && continue
            kind = node_kind(node.op)
            times[kind] = get(times, kind, 0.0) + elapsed / repeats
        end
    end
    total = sum(values(times))
    return [(; size = name, kind, ms = t / 1e6, percent = 100 * t / total)
            for (kind, t) in sort(collect(times); by = last, rev = true)]
end

# ——————————  2c. Statistical profile  ——————————

# Category of a sample: the innermost frame that matches a rule. A broadcast that triggers a
# garbage collection counts as garbage collection, a `zeros` that fills memory as initialisation.
function frame_category(frame)
    func, file = lowercase(String(frame.func)), lowercase(String(frame.file))
    if frame.from_c
        (occursin("alloc", func) || occursin("malloc", func)) && return "memory allocation"
        (occursin("gc", func) || occursin("sweep", func) || occursin("mark", func)) && return "garbage collection"
        (occursin("gemm", func) || occursin("gemv", func) || occursin("blas", file) || occursin("blas", func)) &&
            return "matrix products (BLAS)"
        (occursin("memset", func) || occursin("memcpy", func) || occursin("memmove", func)) &&
            return "memory initialisation / copy"
        (occursin("apply_generic", func) || occursin("jl_invoke", func) || occursin("lookup", func)) &&
            return "dynamic dispatch"
        return nothing
    end
    if occursin("computationgraphexplorer", file)
        occursin("topological", func) && return "topological sort"
        (occursin("pullback", func) || occursin("backward", func) || occursin("seed", func)) &&
            return "graph traversal"
        return "graph / node construction"
    end
    endswith(file, "broadcast.jl") && return "broadcasts (elementwise)"
    (endswith(file, "reducedim.jl") || endswith(file, "reduce.jl")) && return "reductions (sum, maximum)"
    (endswith(file, "matmul.jl") || endswith(file, "blas.jl")) && return "matrix products (BLAS)"
    (func in ("fill!", "zeros", "zero", "copyto!", "unsafe_copyto!", "copy", "permutedims", "permutedims!") ||
        endswith(file, "permuteddimsarray.jl")) && return "memory initialisation / copy"
    return nothing
end

# Phase of a sample: from the functions anywhere on its call stack
function frame_phase(frame)
    func = String(frame.func)
    occursin("topological_order", func) && return "topological order"
    (occursin("pullback!", func) || func == "backward!" || occursin("seed_metadata!", func)) && return "backward"
    occursin("transformer_loss", func) && return "forward + graph"
    return nothing
end

function profile(name, problem, seconds)
    run() = AD.gradient!(problem.objective, problem.gradients, problem.parameters, problem.T)
    run()
    Profile.clear()
    Profile.init(; delay = 0.0005)
    deadline = time() + seconds
    Profile.@profile while time() < deadline
        run()
    end
    data = Profile.fetch(; include_meta = true)
    caches = (Dict{UInt64, Any}(), Dict{UInt64, Any}())
    function first_match(rule, cache, ip)
        get!(cache, ip) do
            for frame in Profile.lookup(ip)  # several frames when functions were inlined
                found = rule(frame)
                found === nothing || return found
            end
            return nothing
        end
    end
    function innermost(rule, cache, ips)
        for ip in ips
            found = first_match(rule, cache, ip)
            found === nothing || return found
        end
        return "other"
    end
    counts, start = Dict{Tuple{String, String}, Int}(), 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        # a sample: instruction pointers (innermost first), thread, task, clock, sleep state, 0, 0
        if data[i - Profile.META_OFFSET_THREADID] == Threads.threadid() &&
                data[i - Profile.META_OFFSET_SLEEPSTATE] == 1
            ips = view(data, start:(i - Profile.META_OFFSET_THREADID - 1))
            key = (innermost(frame_category, caches[1], ips), innermost(frame_phase, caches[2], ips))
            counts[key] = get(counts, key, 0) + 1
        end
        start = i + 1
    end
    total = sum(values(counts))
    share(keep) = 100 * sum((n for (k, n) in counts if keep(k)); init = 0) / total
    categories = sort(unique(first.(keys(counts))); by = c -> -share(k -> k[1] == c))
    return [(; size = name, category = c, percent = share(k -> k[1] == c),
        forward_percent = share(k -> k == (c, "forward + graph")),
        backward_percent = share(k -> k == (c, "backward")),
        samples = sum(n for (k, n) in counts if k[1] == c)) for c in categories]
end

# ——————————  Main  ——————————

function main(args)
    options = parse_arguments(args)
    BLAS.set_num_threads(1)
    println("Julia ", VERSION, ", device: ", DEVICE, ", BLAS threads: ", BLAS.get_num_threads(),
        DEVICE === :gpu ? ", GPU: $(CUDA.name(CUDA.device()))" : "", ", fused LayerNorm/softmax: ", AD.FUSED[])
    path(table) = joinpath(options.output, "transformer_$(table)_$(DEVICE).csv")

    println("\n=== 1. Overview ===")
    @printf("%-7s %10s %6s %11s %12s %7s %10s %10s %6s %7s %10s\n", "size", "params", "boards",
        "forward ms", "gradient ms", "ratio", "ms/board", "alloc MiB", "GC %", "nodes", "graph MiB")
    rows = []
    for name in options.sizes, B in options.batches
        r = overview(name, SIZES[name], B, options.seconds)
        push!(rows, r)
        @printf("%-7s %10d %6d %11.2f %12.2f %7.1f %10.3f %10.1f %6.1f %7d %10.1f\n", r.size, r.parameters,
            r.boards, r.forward_ms, r.gradient_ms, r.ratio, r.ms_per_position, r.allocated_mib, r.gc_percent,
            r.nodes, r.graph_mib)
        flush(stdout)
    end
    write_csv(path("gradient"), rows)
    println("ratio = gradient / forward (cheap gradient principle), ms/board = gradient time per position,")
    println("alloc = CPU memory allocated per gradient, graph = values + derivatives kept by the graph.")

    options.detail_batch > 0 || return
    B = options.detail_batch
    phase_rows, pullback_rows, profile_rows = [], [], []
    for name in options.sizes
        problem = make_problem(SIZES[name], B)
        println("\n=== 2. Breakdown of one gradient: $name, $B boards ===")

        rows = phases(name, problem, options.seconds)
        append!(phase_rows, rows)
        println("\na. Phases (timed inside real gradients)")
        foreach(r -> @printf("   %-28s %10.2f ms %6.1f%%   of which GC %8.2f ms\n", r.phase, r.ms, r.percent,
            r.gc_ms), rows)
        DEVICE === :gpu && continue

        rows = pullbacks(name, problem)
        append!(pullback_rows, rows)
        println("\nb. Backward pass by kind of node")
        foreach(r -> @printf("   %-28s %10.2f ms %6.1f%%\n", r.kind, r.ms, r.percent), rows)

        rows = profile(name, problem, options.seconds)
        append!(profile_rows, rows)
        println("\nc. Profile of the full gradient ($(sum(r.samples for r in rows)) samples)")
        @printf("   %-32s %7s %10s %10s\n", "", "total", "forward", "backward")
        foreach(r -> @printf("   %-32s %6.1f%% %9.1f%% %9.1f%%\n", r.category, r.percent, r.forward_percent,
            r.backward_percent), rows)
        flush(stdout)
    end
    println()
    write_csv(path("phases"), phase_rows)
    isempty(pullback_rows) || write_csv(path("pullbacks"), pullback_rows)
    isempty(profile_rows) || write_csv(path("profile"), profile_rows)
end

main(ARGS)