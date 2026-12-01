# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using Test

import Reversi
import SafeTensors

# You should pass these tests for your player to be useable in the tournament
@testset "Reversi Player API" begin
    player = HomeworkAD.load_player()
    game = Reversi.ReversiGame()
    move = Reversi.get_move(player, game)
    moves = Reversi.valid_moves(game)
    @test move in moves
end

# @testset "Positional Reversi player" begin
#     weights = reshape(Float32.(1:64), 8, 8)
#     player = Player(weights)
#     game = Reversi.ReversiGame()
#     move = Reversi.get_move(player, game)
#     moves = Reversi.valid_moves(game)
#     @test move in moves
#     @test weights[move.row, move.col] == maximum(weights[m.row, m.col] for m in moves)

#     mktemp() do path, io
#         close(io)
#         SafeTensors.serialize(path, Dict("square_weights" => weights))
#         loaded = load_positional_player(path)
#         @test loaded.square_weights == weights
#         @test Reversi.get_move(loaded, game) == move
#     end

#     @test_throws DimensionMismatch Player(zeros(7, 8))
# end
