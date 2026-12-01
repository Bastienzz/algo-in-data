import Reversi

function legal_move_mask(game::Reversi.ReversiGame)
    mask = fill(-Inf32, 8, 8)
    for move in Reversi.valid_moves(game)
        mask[move.row, move.col] = 0.0f0
    end
    return reshape(mask, 64, 1)
end

function move_to_index(move::String)::Tuple{Int, Int}
    if length(move) != 2
        throw(ArgumentError("Incorrect input for move conversion"))
    end

    column_char, row_char = move
    if !(column_char in 'a':'h') || !(row_char in '1':'8')
        throw(ArgumentError("Incorrect input for move conversion"))
    end

    row = Int(row_char - '1') + 1
    column = Int(column_char - 'a') + 1
    return (row, column)
end

function game_to_input(game)
    board = Reversi.board_to_matrix(game, flip_for_current = true)
    input = zeros(Float32, 8, 8, 3)
    for row in 1:8
        input[row, :, 1] .= board[row] .>= 0.5f0
        input[row, :, 2] .= board[row] .<= -0.5f0
    end
    for move in Reversi.valid_moves(game) # 3rd channel for legal moves
        input[move.row, move.col, 3] = 1.0f0
    end
    return input
end