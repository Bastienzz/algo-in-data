import LinearAlgebra


# ——————————   Batch   ——————————

struct Batch{M <: AbstractMatrix{Float32}}
    input::M    # 8x8xBx3 => 64Bx3
    labels::M   # 8x8xBx1 => 64Bx1
    masks::M    # 8x8xBx1 => 64Bx1
end

n_boards(x::AbstractMatrix) = size(x, 1) ÷ 64
n_boards(batch::Batch) = n_boards(batch.input)
board_rows(b) = (64 * (b - 1) + 1):(64 * b)

function make_batch(samples) # stack the samples into one batch row by row
    B = length(samples)
    input, labels, masks = zeros(Float32, 64B, 3), zeros(Float32, 64B, 1), zeros(Float32, 64B, 1)
    for (b, sample) in enumerate(samples)
        board, label, mask = expand_sample(sample)
        r = board_rows(b)
        input[r, :] .= reshape(board, 64, 3)
        labels[r, 1] .= vec(label)
        masks[r, 1] .= vec(mask)
    end
    return Batch(input, labels, masks)
end

as_batch(batch::Batch) = batch
as_batch(sample::Tuple) = Batch(reshape(sample[1], 64, :), reshape(sample[2], 64, 1), reshape(sample[3], 64, 1))
as_batch(sample::CompactSample) = make_batch((sample,))

sample_to_device(device::Symbol, batch::Batch) =
    Batch(to_device(device, batch.input), to_device(device, batch.labels), to_device(device, batch.masks))

supports_batching(::Any) = false


# —————————— Positions ——————————

function add_positions_forward(h, pos)
    B = n_boards(h)
    B == 1 && return h .+ pos
    return reshape(reshape(h, 64, B, :) .+ reshape(pos, 64, 1, :), size(h))
end

add_positions(h, pos) = add_positions_forward(h, pos)
function add_positions(h::N, pos::N) where {N <: CGE.Node}
    return N(:add_positions, N[h, pos], add_positions_forward(h.value, pos.value))
end

function CGE.pullback!(::Val{:add_positions}, node::VectNode, h::VectNode, pos::VectNode) # pullback pour les bias
    ȳ = node.metadata.derivative
    h.metadata.derivative .+= ȳ
    pos.metadata.derivative .+= reshape(sum(reshape(ȳ, 64, n_boards(ȳ), :); dims = 2), 64, :)
    return
end


# —————————— Attention ——————————
# cpu: one small matrix product per board, no copies
# gpu: all boards in one big matrix product, one copy to the 3rd dimension
# => the result is the same, but the GPU version is faster for large batches

batched_attention(Q, K, V) = attention_forward(Q, K, V)
function batched_attention(Q::N, K::N, V::N) where {N <: CGE.Node} # to be differentiated
    return N(:batched_attention, N[Q, K, V], attention_forward(Q.value, K.value, V.value))
end

function CGE.pullback!(::Val{:batched_attention}, node::VectNode, Q::VectNode, K::VectNode, V::VectNode)
    attention_pullback!(Q.metadata.derivative, K.metadata.derivative, V.metadata.derivative,
        node.metadata.derivative, Q.value, K.value, V.value)
    return
end

function _softmax_rows!(S) # in place, along dimension 2 (the 64 squares a square looks at)
    S .= exp.(S .- maximum(S; dims = 2))
    S ./= sum(S; dims = 2)
    return S
end

_softmax_pullback(A, Abar) = A .* (Abar .- sum(Abar .* A; dims = 2))

# cpu

function attention_weights(Q::Matrix{Float32}, K::Matrix{Float32}) # 64 × 64 × B
    S = zeros(Float32, 64, 64, n_boards(Q))
    for b in 1:n_boards(Q)
        r = board_rows(b)
        LinearAlgebra.mul!(view(S, :, :, b), view(Q, r, :), transpose(view(K, r, :)))
    end
    S ./= sqrt(Float32(size(Q, 2)))
    return _softmax_rows!(S)
end

function attention_forward(Q::Matrix{Float32}, K::Matrix{Float32}, V::Matrix{Float32})
    A = attention_weights(Q, K)
    O = zeros(Float32, size(V))
    for b in 1:n_boards(Q)
        r = board_rows(b)
        LinearAlgebra.mul!(view(O, r, :), view(A, :, :, b), view(V, r, :))
    end
    return O
end

# computes the pullback for the attention layer
function attention_pullback!(Qbar, Kbar, Vbar, Obar, Q::Matrix{Float32}, K::Matrix{Float32}, V::Matrix{Float32})
    scale = 1 / sqrt(Float32(size(Q, 2)))
    A = attention_weights(Q, K)
    Abar = similar(A)
    for b in 1:n_boards(Q)
        r, A_b = board_rows(b), view(A, :, :, b)
        LinearAlgebra.mul!(view(Vbar, r, :), transpose(A_b), view(Obar, r, :), 1, 1)
        LinearAlgebra.mul!(view(Abar, :, :, b), view(Obar, r, :), transpose(view(V, r, :)))
    end
    Sbar = _softmax_pullback(A, Abar)
    for b in 1:n_boards(Q)
        r, Sbar_b = board_rows(b), view(Sbar, :, :, b)
        LinearAlgebra.mul!(view(Qbar, r, :), Sbar_b, view(K, r, :), scale, 1)
        LinearAlgebra.mul!(view(Kbar, r, :), transpose(Sbar_b), view(Q, r, :), scale, 1)
    end
    return
end

# gpu

to_boards(X) = permutedims(reshape(X, 64, n_boards(X), size(X, 2)), (1, 3, 2))   # 64B x d -> 64 x d x B
from_boards(X3) = reshape(permutedims(X3, (1, 3, 2)), :, size(X3, 2))           # 64 x d x B -> 64B x d

_op(t::Char, M) = t == 'N' ? M : _transposed(M)
_transposed(M::AbstractMatrix{<:AbstractFloat}) = transpose(M)   # lazy: read transposed
_transposed(M) = permutedims(M)                                  # if dual

function batched_mul!(C, tA::Char, A, tB::Char, B, α = true, β = false)
    for b in axes(C, 3)
        LinearAlgebra.mul!(view(C, :, :, b), _op(tA, view(A, :, :, b)), _op(tB, view(B, :, :, b)), α, β)
    end
    return C
end

_zeros(X, dims...) = fill!(similar(X, dims...), zero(eltype(X)))

function attention_weights(Q, K)
    Q3, K3 = to_boards(Q), to_boards(K)
    S = _zeros(Q3, 64, 64, size(Q3, 3))
    batched_mul!(S, 'N', Q3, 'T', K3)
    S ./= sqrt(Float32(size(Q3, 2)))
    return _softmax_rows!(S)
end

function attention_forward(Q, K, V)
    A = attention_weights(Q, K)
    V3 = to_boards(V)
    O3 = _zeros(V3, size(V3)...)
    batched_mul!(O3, 'N', A, 'N', V3)
    return from_boards(O3)
end

# computes the pullback for the attention layer
function attention_pullback!(Qbar, Kbar, Vbar, Obar, Q, K, V)
    Q3, K3, V3, Obar3 = to_boards(Q), to_boards(K), to_boards(V), to_boards(Obar)
    scale = 1 / sqrt(Float32(size(Q3, 2)))
    A = attention_weights(Q, K)
    Vbar3 = _zeros(V3, size(V3)...)
    batched_mul!(Vbar3, 'T', A, 'N', Obar3)
    Abar = _zeros(A, size(A)...)
    batched_mul!(Abar, 'N', Obar3, 'T', V3)
    Sbar = _softmax_pullback(A, Abar)
    Qbar3 = _zeros(Q3, size(Q3)...)
    batched_mul!(Qbar3, 'N', Sbar, 'N', K3, scale, false)
    Kbar3 = _zeros(K3, size(K3)...)
    batched_mul!(Kbar3, 'T', Sbar, 'N', Q3, scale, false)
    Vbar .+= from_boards(Vbar3)
    Qbar .+= from_boards(Qbar3)
    Kbar .+= from_boards(Kbar3)
    return
end


# —————————— Cross-ent ——————————

function batched_cross_entropy_forward(scores, labels, masks)
    B = n_boards(scores)
    S = reshape(scores, 64, B)
    masked = S .+ reshape(masks, 64, B)
    shift = maximum(masked; dims = 1)
    log_normalizer = log.(sum(exp.(masked .- shift); dims = 1)) .+ shift
    return (sum(log_normalizer) - sum(reshape(labels, 64, B) .* S)) / B     # mean
end

batched_cross_entropy(scores, labels, masks) = batched_cross_entropy_forward(scores, labels, masks)
function batched_cross_entropy(scores::N, labels, masks) where {N <: CGE.Node}
    label_node, mask_node = N(labels), N(masks)
    value = batched_cross_entropy_forward(scores.value, label_node.value, mask_node.value)
    return N(:batched_cross_entropy, N[scores, label_node, mask_node], value)
end

# computes the pullback for the batched cross-entropy loss
function CGE.pullback!(::Val{:batched_cross_entropy}, node::VectNode, scores::VectNode, labels::VectNode, masks::VectNode)
    B = n_boards(scores.value)
    masked = reshape(scores.value .+ masks.value, 64, B)
    p = exp.(masked .- maximum(masked; dims = 1))
    p ./= sum(p; dims = 1)
    scores.metadata.derivative .+= (node.metadata.derivative / B) .* reshape(p .- reshape(labels.value, 64, B), :, 1)
    return
end