#   julia --project=training scripts/compare.jl PLAYER_A PLAYER_B 
#         [--openings=100]
#   julia --project=training scripts/compare.jl runs/big2-90-no-augm-batch1024/best.safetensors runs/big2-augm-popbqP/best.safetensors

# 1. runs/small-gpu-79w5p7/best.safetensors
# 2. runs/small-gpu-augm/best.safetensors
# 3. runs/big-90-no-augm-batch1024/best.safetensors
# 4. runs/big-augm-HjQQCG/best.safetensors
# 5. runs/big2-90-no-augm-batch1024/best.safetensors
# 6. runs/big2-augm-popbqP/best.safetensors


using HomeworkAD
import Reversi

function parse_arguments(args)
    openings = 100
    names = String[]
    for arg in args
        if startswith(arg, "--openings=")
            openings = parse(Int, split(arg, "=")[2])
        else
            push!(names, arg)
        end
    end
    length(names) == 2 || error("Usage: compare.jl PLAYER_A PLAYER_B [--openings=N]")
    return names, openings
end

function make_player(name)
    endswith(name, ".safetensors") && return load_player(name)
    name == "checkpoint" && return load_player()
    startswith(name, "minimax-") && return Reversi.MinimaxPlayer(parse(Int, name[9:end]))
    name == "corner" && return Reversi.CornerPlayer()
    bots = Dict(default_opponents())
    haskey(bots, name) && return bots[name]
    error("Unknown player \"$name\": give a .safetensors file, checkpoint, random, greedy, " *
          "positional, mobility, corner or minimax-N")
end

function print_row(label, (w, d, l))
    println(rpad(label, 16), lpad(w + d + l, 6), lpad(w, 6), lpad(d, 6), lpad(l, 6),
        lpad(string(round(100 * (w + d / 2) / (w + d + l); digits = 1), "%"), 9))
end

function main(args)
    (name_a, name_b), openings = parse_arguments(args)
    a, b = make_player(name_a), make_player(name_b)
    println("A = ", name_a, a isa Player ? "  $(a.config)" : "")
    println("B = ", name_b, b isa Player ? "  $(b.config)" : "")

    r = evaluate_player(a, b; openings)
    println(r.games, " games (", r.games ÷ 8, " openings per first move, each with both colours)\n")

    total(keep) = sum(v for (k, v) in r.counts if keep(k))
    println(rpad("Results for A", 16), lpad("games", 6), lpad("W", 6), lpad("D", 6), lpad("L", 6), lpad("score", 9))
    print_row("as black", total(k -> k[1] == Reversi.BLACK))
    print_row("as white", total(k -> k[1] == Reversi.WHITE))
    for m in HomeworkAD.SYMMETRY_OPENINGS
        print_row("first move $m", total(k -> k[2] == m))
    end
    print_row("all games", total(_ -> true))
end

main(ARGS)