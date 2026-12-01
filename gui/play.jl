# Copyright (c) 2025 Adeline Colson, Benoît Legat, and Sophie Lequeu
# SPDX-License-Identifier: MIT

import HomeworkAD
import Reversi

ai = HomeworkAD.load_positional_player(
    joinpath(@__DIR__, "..", "checkpoints", "dummy.safetensors"),
)

# To may on the terminal without a GUI:
#Reversi.play_game(
#    Reversi.HumanPlayer(),
#    ai,
#)

import GLMakie
# A window closed by the compositor can leave GLMakie's reusable GLFW screen
# unable to deliver mouse events.  Destroy old screens so each game starts with
# a fresh native window.
GLMakie.closeall()
Reversi.launch_gui(Reversi.HumanPlayer(), ai)
