# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

import Downloads
import Reversi
import Random

const _WTHOR_BASE_URL = "https://www.ffothello.org/wthor/base"

"""
    download_wthor(year; directory=joinpath(pwd(), "data", "wthor"),
                   overwrite=false) -> String

Download the uncompressed WTHOR database for `year` from the Fédération
Française d'Othello and return the local `.wtb` path. Existing files are reused
unless `overwrite` is `true`.

The optional `base_url` keyword can select a mirror of the official database.
"""
function download_wthor(
        year::Integer;
        directory::AbstractString = joinpath(pwd(), "data", "wthor"),
        overwrite::Bool = false,
        base_url::AbstractString = _WTHOR_BASE_URL,
    )
    1000 <= year <= 9999 || throw(ArgumentError("expected a four-digit year, got $year"))
    filename = "WTH_$(year).wtb"
    destination = abspath(joinpath(directory, filename))
    !overwrite && isfile(destination) && return destination
    mkpath(directory)
    url = string(rstrip(base_url, '/'), '/', filename)
    mktemp(directory) do temporary, io
        close(io)
        Downloads.download(url, temporary)
        Reversi.read_wthor(temporary)
        mv(temporary, destination; force = true)
    end
    return destination
end

function _reversi_record(record::Reversi.WThorGame)
    game = Reversi.ReversiGame()
    moves = String[]
    for move_string in record.moves
        while isempty(Reversi.valid_moves(game)) && !Reversi.is_game_over(game)
            push!(moves, "pass")
            Reversi.pass!(game; force = true)
        end
        Reversi.make_move!(game, move_string) ||
            throw(ArgumentError("invalid move $move_string in WTHOR game"))
        push!(moves, move_string)
    end
    while isempty(Reversi.valid_moves(game)) && !Reversi.is_game_over(game)
        push!(moves, "pass")
        Reversi.pass!(game; force = true)
    end
    result = Reversi.wthor_game_to_record(record).result
    return Reversi.GameRecord(moves, result)
end

"""
    read_wthor_records(path; verify=true)

Read a WTHOR `.wtb` file and convert its games to pass-aware
`Reversi.GameRecord`s. When `verify` is `true`, records whose moves and final
score are inconsistent are omitted.

The returned pair contains the original `Reversi.WThorHeader` and a vector of
records. Duplicate games and positions are intentionally preserved.
"""
function read_wthor_records(path::AbstractString; verify::Bool = true)
    header, games = Reversi.read_wthor(String(path))
    records = Reversi.GameRecord[]
    sizehint!(records, length(games))
    for game in games
        verify && !Reversi.verify_wthor_game(game) && continue
        push!(records, _reversi_record(game))
    end
    return header, records
end