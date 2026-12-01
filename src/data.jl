import Reversi
import Random

struct CompactSample  # make the samples more compact for storage
    mine::UInt64
    theirs::UInt64
    legal::UInt64
    move::UInt8
end

_bit(i) = UInt64(1) << (i - 1)

function compact_sample((input, label, mask))
    mine = theirs = legal = UInt64(0)
    for i in 1:64
        input[i] > 0.5f0 && (mine |= _bit(i))
        input[64 + i] > 0.5f0 && (theirs |= _bit(i))
        isfinite(mask[i]) && (legal |= _bit(i))
    end
    return CompactSample(mine, theirs, legal, UInt8(argmax(vec(label))))
end

function expand_sample(s::CompactSample)
    input = zeros(Float32, 8, 8, 3)
    label = zeros(Float32, 8, 8)
    mask = fill(-Inf32, 64, 1)
    for i in 1:64
        s.mine & _bit(i) != 0 && (input[i] = 1.0f0)
        s.theirs & _bit(i) != 0 && (input[64 + i] = 1.0f0)
        if s.legal & _bit(i) != 0
            input[128 + i] = 1.0f0
            mask[i] = 0.0f0
        end
    end
    label[s.move] = 1.0f0
    return (input, label, mask)
end
expand_sample(sample::Tuple) = sample

function record_to_transformer_samples(record)
    game = Reversi.ReversiGame()
    samples = Tuple{
        Array{Float32, 3},
        Matrix{Float32},
        Matrix{Float32},
    }[]
    for move in record.moves
        if move == "pass"
            Reversi.pass!(game)
            continue
        end
        input = game_to_input(game)
        mask = legal_move_mask(game)
        label = zeros(Float32, 8, 8)
        row, column = move_to_index(move)
        label[row, column] = 1.0f0

        push!(samples, (input, label, mask))

        if !Reversi.make_move!(game, move)
            throw(ArgumentError("Invalid move $move"))
        end
    end

    return samples
end

function prepare_data(; seed, years=2024:2025)
    records = Reversi.GameRecord[]
    for year in years
        _, year_records = read_wthor_records(
            joinpath(@__DIR__, "..", "data", "wthor", "WTH_$(year).wtb");
            verify=true,
        )
        println("Year $year: $(length(year_records)) verified games")
        append!(records, year_records)
    end
    unique!(record -> record.moves, records)
    Random.shuffle!(Random.Xoshiro(seed), records)
    num_train = floor(Int, length(records) * 0.9)
    num_validation = floor(Int, length(records) * 0.05)

    train_records = records[1:num_train]
    validation_records = records[(num_train + 1):(num_train + num_validation)]
    test_records = records[(num_train + num_validation + 1):end]

    train_samples = records_to_compact_samples(train_records)
    validation_samples = records_to_compact_samples(validation_records)
    test_samples = records_to_compact_samples(test_records)
    megabytes = round((Base.summarysize(train_samples) + Base.summarysize(validation_samples) +
        Base.summarysize(test_samples)) / 2^20; digits = 1)
    println("Samples stored compactly: $megabytes MiB")

    return (
        train = train_samples,
        validation = validation_samples,
        test = test_samples,
    )
end

records_to_compact_samples(records) = CompactSample[compact_sample(sample) for record in records for sample in record_to_transformer_samples(record)]