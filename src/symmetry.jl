const SYMMETRY_NAMES = ("identity", "rotation 180°", "main diagonal", "anti-diagonal")
const SYMMETRY_OPENINGS = ("f5", "c4", "e6", "d3")

const SYMMETRY_FUNCTIONS = (
    (row, col) -> (row, col),
    (row, col) -> (9 - row, 9 - col),
    (row, col) -> (col, row),
    (row, col) -> (9 - col, 9 - row),
)

_square(row, col) = row + 8 * (col - 1)
_row_col(index) = (mod1(index, 8), cld(index, 8))

const SYMMETRY_MAPS = Tuple([_square(f(_row_col(i)...)...) for i in 1:64] for f in SYMMETRY_FUNCTIONS)

const N_SYMMETRIES = length(SYMMETRY_MAPS)

function _permute_bits(bits::UInt64, map)
    out = UInt64(0)
    while bits != 0
        i = trailing_zeros(bits) + 1
        out |= _bit(map[i])
        bits &= bits - 1
    end
    return out
end

function symmetric_sample(s::CompactSample, k::Integer)
    k == 1 && return s
    map = SYMMETRY_MAPS[k]
    return CompactSample(_permute_bits(s.mine, map), _permute_bits(s.theirs, map),
        _permute_bits(s.legal, map), UInt8(map[s.move]))
end
symmetric_sample(sample::Tuple, k::Integer) = symmetric_sample(compact_sample(sample), k)

augment_batch(rng, samples, batch) = [symmetric_sample(samples[i], rand(rng, 1:N_SYMMETRIES)) for i in batch]

symmetric_samples(samples, k::Integer) = [symmetric_sample(s, k) for s in samples]