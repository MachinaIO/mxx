#pragma once
#include <cuda_runtime.h>

namespace explut::shoup {
using Word = unsigned long long;

// q in (1, 2^62), inputs canonical. The host supplies floor(w * 2^64 / q).
__device__ __forceinline__ Word reduce(Word x, Word q) {
    return x >= q ? x - q : x;
}

__device__ __forceinline__ Word mul(Word x, Word w, Word pre, Word q) {
    Word h = __umul64hi(x, pre);
    Word lo, correction;
    asm("mul.lo.u64 %0, %1, %2;" : "=l"(lo) : "l"(x), "l"(w));
    asm("mul.lo.u64 %0, %1, %2;" : "=l"(correction) : "l"(h), "l"(q));
    return reduce(lo - correction, q);
}

__device__ __forceinline__ Word difference(Word x, Word y, Word q) {
    Word sum;
    asm("add.u64 %0, %1, %2;" : "=l"(sum) : "l"(x), "l"(q));
    return reduce(sum - y, q);
}

// DIF forward after the psi^i twist. DIT inverse precedes the inverse twist.
template<bool inverse>
__device__ __forceinline__ void butterfly(Word *out, Word x, Word y,
                                         Word w, Word pre, Word q) {
    if (inverse) y = mul(y, w, pre, q);
    Word d = difference(x, y, q);
    out[0] = reduce(x + y, q);
    out[1] = inverse ? d : mul(d, w, pre, q);
}

// n = 2^bits, 1 <= bits <= 31. k is odd and below 2*n.
__device__ __forceinline__ Word sourceSlot(Word s, Word k, unsigned bits) {
    Word j = __brevll(s) >> (64 - bits);
    // The second reversal reads only the low bits, reducing modulo n.
    return __brevll(((2*j + 1)*k) >> 1) >> (64 - bits);
}

// One centered RNS division. r = z mod d, x = z mod q, inv = d^-1 mod q.
__device__ __forceinline__ Word dc(Word x, Word r, Word d, Word q, Word inv, Word pre) {
    Word rq, dq;
    asm("rem.u64 %0, %1, %2;" : "=l"(rq) : "l"(r), "l"(q));
    asm("rem.u64 %0, %1, %2;" : "=l"(dq) : "l"(d), "l"(q));
    Word v = difference(x, rq, q);
    return mul(reduce(v + (r > d/2 ? dq : 0), q), inv, pre, q);
}
} // namespace explut::shoup
