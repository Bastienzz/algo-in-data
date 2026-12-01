# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

using HomeworkAD
using HomeworkAD: move_to_index

import Reversi

function _complete_wthor_game()
    game = Reversi.ReversiGame()
    moves = String[]
    while !Reversi.is_game_over(game)
        available = Reversi.valid_moves(game)
        if isempty(available)
            Reversi.pass!(game; force = true)
        else
            move = first(available)
            push!(moves, Reversi.position_to_string(move))
            Reversi.make_move!(game, move)
        end
    end
    black_score, _ = Reversi.count_pieces(game)
    return Reversi.WThorGame(1, 2, 3, black_score, black_score, moves)
end

@testset "WTHOR utilities" begin
    mktempdir() do source_directory
        year = 2025
        source = joinpath(source_directory, "WTH_$year.wtb")
        game = _complete_wthor_game()
        invalid = Reversi.WThorGame(
            game.tournament_id,
            game.black_id,
            game.white_id,
            game.black_score + 1,
            game.best_score,
            game.moves,
        )
        Reversi.write_wthor(source, [game, invalid, game]; year, game_year = year)

        mktempdir() do destination_directory
            path = download_wthor(
                year;
                directory = destination_directory,
                base_url = "file://$source_directory",
            )
            @test path == joinpath(destination_directory, "WTH_$year.wtb")
            @test download_wthor(
                year;
                directory = destination_directory,
                base_url = "file://unused",
            ) == path
            @test download_wthor(
                year;
                directory = destination_directory,
                base_url = "file://$source_directory",
                overwrite = true,
            ) == path
            @test_throws ArgumentError download_wthor(25; directory = destination_directory)

            header, records = read_wthor_records(path)
            @test header.game_year == year
            @test length(records) == 2
            @test length(last(read_wthor_records(path; verify = false))) == 3
            @test records[1].moves == records[2].moves
            @test records[1].result == records[2].result
            @test "pass" in records[1].moves
            @test isnothing(Reversi.validate_record(records[1]))
            replayed = Reversi.replay_game(records[1]; strict = true)
            @test first(Reversi.count_pieces(replayed)) == game.black_score
        end
    end
end

@testset "move_to_index" begin
    @test move_to_index("a1") == (1, 1)
    @test move_to_index("h8") == (8, 8)
    @test move_to_index("c4") == (4, 3)

    @test_throws ArgumentError move_to_index("i1")
    @test_throws ArgumentError move_to_index("a9")
    @test_throws ArgumentError move_to_index("")
    @test_throws ArgumentError move_to_index("a12")
end
