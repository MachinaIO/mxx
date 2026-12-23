#pragma once
#include "ring_shoup.cuh"

namespace explut::shoup {
// Canonical residues, 2*q < 2^64. The precomputation belongs to w.
__device__ __forceinline__ void pe_mac(Word *out, Word x, Word w, Word pre,
                                       Word acc, Word q) {
    *out = reduce(acc + mul(x, w, pre, q), q);
}

__device__ __forceinline__ void pe_phase(Word *out, Word y, Word z, Word q) {
    *out = difference(y, z, q);
}

// 2^64 = q * reciprocal + rest, 0 < rest < q < 2^31.
__device__ __forceinline__ Word pe_factor(Word w, Word q, Word reciprocal, Word rest) {
    Word x = w * rest, h = __umul64hi(x, reciprocal);
    return w * reciprocal + h + Word(x - h * q >= q);
}
} // namespace explut::shoup
