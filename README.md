# LINMA2472 - Algorithms in data science

## Starting the project

To work on the project, find a teammate and create a group in the Moodle activity.
We will then create your fork on Tuesday 29th of September.

> [!TIP]
> To connect to the [UCLouvain GitLab](https://forge.uclouvain.be/users/sign_in) from login page,
> do not use the "User name" and "Password" fields with the "Sign in" button.
> Instead, just click on the "Login UCLouvain" below.

After that, clone this project using your fork URL. In your clone, add this repository as `upstream` remote
```
git remote add upstream git@github.com:blegat/HomeworkAD.jl.git
```
As your private git repo is a fork of this upstream git repo, it shares the start of its history with it.
This means that if we make a fix to the project, you can easily get it with
```
$ git fetch upstream main
$ git merge upstream/main
```

## Homework handout: Vectorized AD, Second-order AD and application to Transformers

### Part 1: Vectorized AD

The expression graph, value propagation, and operator overloads are provided by
`ComputationGraphExplorer`. The scalar reverse-mode implementation from the lab is an
example of attaching AD-specific metadata to its generic `Node`.

Implement the reverse propagation in `reverse_vectorized.jl` so that it passes
the tests in `test/runtests.jl`. In particular, define the metadata stored at each node
and its `seed_metadata!` method, then implement the `pullback!` associated with
every operation needed below. `CGE.backward!` handles the graph
traversal; do not reimplement it, the expression graph, or its operator
overloads.
You should support computing the gradient of the functions tested in `runtests.jl` with a `Flatten` as input.
Your AD implementation does not need to support any case that is not covered by the tests.
The output `gradient` should match (up to reasonable accuracy, you can't fight floating point rounding errors) the output of `Forward.gradient` where `Forward` is the module defined in the solution of LabAD.

Benchmark your implementation and comment on the result, e.g.,
What is the bottleneck in the computation of the gradient?
Does this match your expectation/complexity analysis?
How would the memory and time requirement evolve with the size of the neural network?
How could this be reduced ?

### Part 2: Transformers

Implement a transformer and train it using your vectorized AD.
For this, you may need to add support for more operators in your AD to be able to differentiate through your transformer.
Train your transformer to play [Reversi/Othello](https://en.wikipedia.org/wiki/Reversi) game.

You can find datasets of past pro games [here](https://www.ffothello.org/informatique/la-base-wthor/).
The HomeworkAD package provides a way to download these datasets and format them in the format needed by [Reversi.jl](https://github.com/sotashimozono/Reversi.jl),
independently of the transformer architecture you choose:

```julia
using HomeworkAD

path = download_wthor(2025)
header, games = read_wthor_records(path)
```

Each game is converted to a `Reversi.GameRecord`, with explicit "pass" moves inserted when a player has no legal move.
Repeated games and positions are kept in the dataset; deciding how to process them is part of the project.

Benchmark the gradient computation and the evolution of the loss during training and comment on your observations.

> [!TIP]
> [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) shows how to train a transformer from scratch
> to write like Shakespeare. Feel free to get inspiration from this, e.g., by using the Shakespeare dataset,
> the transformer sizes they use, etc... Of course, you may not use Pytorch like shown in that course, you need to use
> your own `HomeworkAD` AD!

> [!TIP]
> To speed up the computation, you can use the GPU of your computer or of [the CECI cluster](https://github.com/blegat/LINMA2710?tab=readme-ov-file#ceci-cluster).
> To accelerate AD on GPU, simply convert the `Array`'s to [`CUDA.CuArray`'s (for NVIDIA GPUs)](https://github.com/JuliaGPU/CUDA.jl/) or
> [`AMDGPU.ROCArray`'s (for AMD GPUs)](https://github.com/JuliaGPU/AMDGPU.jl).
> That will transfer the array to your GPU memory, all operations will then be done on the GPU until you convert it back to an `Array`.
> This means that you should be able to differentiate on the GPU without the need to change the code of `HomeworkAD`.
> There are `CUDA` and `AMDGPU` extensions in `ext/HomeworkADCUDAExt.jl` and `ext/HomeworkADAMDGPUExt.jl` that should be usable if your code is generic enough on the array type
> (e.g., use `AbstractMatrix` and not `Matrix` in the signatures of the methods)
> Note that even though GPUs support computation with double precision (i.e., `Float64`), they are much faster with single precision
> (i.e., `Float32`) so it may be appropriate to use `Float32` instead of `Float64`.

#### Tournament

Unless you forget to give access to your repo to the members of the teaching staff, we will periodically fetch your repository and
compare your `HomeworkAD` against the other groups in a tournament of Reversi games.
For each tournament run, top teams will gain bonus points so make sure your AI is working by making sure that the tests of `test/test_reversi.jl` pass.
Only transformer-based players will be allowed, others will be disqualified from the tournament (including the default positional player).
So you cannot use any algorithmic techniques like minimax, just use the board as context to the transformer and predict the next move.
The goal of the project is AD and transformers so we want you to focus on the transformer part.

The API you need to implement is the following:

1) `player = HomeworkAD.load_player()` should return a new player, loading weights from a file save in your git, e.g., using `SafeTensors`.
2) `Reversi.get_move(player, game::Reversi.ReversiGame)` should return the next move given the current state of the game in `game`.

> [!TIP]
> Modify the name of your group appearing in the trounament by modifying `group.toml`.

Make sure that `HomeworkAD.load_player()` does not use though as we will not use GPUs in the tournament.  Just use GPUs in training and leave CUDA or AMDGPU as `[weakdeps]`, don't add them to the `[deps]` in the `Project.toml`.
To use GPUs in training, add it as a `[deps]` in a separate environment you use for training as follows:
```julia-repl
$ julia

shell> pwd # enter ';' to switch to shell and backspace to leave it
/home/blegat/git/UCLouvain/LINMA2472/HomeworkAD

(@v1.13) pkg> activate training # enter ']' to switch to pkg mode and backspace to leave it
  Activating new project at `~/git/UCLouvain/LINMA2472/HomeworkAD/training`

(training) pkg> dev . # add the development version of HomeworkAD

(training) pkg> add CUDA # add CUDA in `[deps]` in that training environment
```

### Part 3: Second-order AD

> [!NOTE]
> Only start this part after you have finished the first two parts.
> We will grade it more favorably if you complete the first 2 parts fully than have 3 unfinished parts.

Add support for the `hvp` computing a hessian-vector product in `reverse_vectorized.jl`.
The output of `HomeworkAD.hvp` should match the output of `Forward.hvp` where `Forward` is the module
defined in the solution of LabAD.

Benchmark your implementation and comment on the result, e.g.,
What is the bottleneck in the computation of the gradient?
Does this match your expectation/complexity analysis?
How would the memory and time requirement evolve with the size of the neural network?
How could this be reduced?

How can this new feature be used to train a neural network?
Experiment training a neural network with and without exploiting `hvp`.

> [!TIP]
> For this, you are allowed to reuse the example from LabAD but you can also consider other neural network training problems.

> [!NOTE]
> We allow your `HomeworkAD.hvp` to lag behind `HomeworkAD.gradient` and not support these additional operators.
> In other words, the `HomeworkAD.hvp` function should support all operators used by the tests but not necessarily
> all operators used by your transformer implementation.

Comment on the results.

### Deadline

The deadline for the project is on Friday 11th of December at 6pm.
We will use the version on your Git at that date of the deadline for evaluation of the project.
During the oral examination on Wednesday 16th of December, we have analysed that version and
ask questions according to that version.
Avoid making changes between the 11th and 16th of December as that will create a gap between
what you present and the code we have checked, and such gap may affect your grade negatively.
Upload your slides on Moodle before Tuesday 15th of December at 2pm as a single pdf file.
You don't need to bring your PC during the oral, we will use the pdf file you provided.

### Further readings and references

> [!TIP]
> Any question? Ask us on the Moodle forum!

* *Evaluating Derivatives*, A. Griewank and A. Walther
* *The Elements of Differentiable Programming*, M. Blondel, V. Roulet
* 3Blue1Brown, https://www.3blue1brown.com/?v=chain-rule-and-product-rule, https://www.3blue1brown.com/?v=neural-networks, https://www.3blue1brown.com/lessons/backpropagation#title
