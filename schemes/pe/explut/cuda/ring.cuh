#pragma once
#include "slots.cuh"
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define PE_HD __host__ __device__
#else
#define PE_HD
#endif

namespace explut {
using Word = uint64_t;
using Wide = unsigned __int128;

// Each functor maps one logical thread to one disjoint output region.
// Coefficient index is always fastest, then tower, then polynomial.
// Odd primes below 2^62, canonical residues, n a power of two.
PE_HD inline Word mul(Word a, Word b, Word q) { return Wide(a) * b % q; }
PE_HD inline Word add(Word a, Word b, Word q) {
    Word s = a + b;
    return s - q * (s >= q);
}
PE_HD inline Word power(Word x, Word e, Word q) {
    Word y = 1;
    for (; e; e >>= 1, x = mul(x, x, q))
        if (e & 1) y = mul(y, x, q);
    return y;
}

// Multiply by psi^i on input, or n^-1 psi^-i on output.
struct Twist {
    Word *a;
    const Word *moduli, *roots;
    size_t n, limbs;
    bool inverse;
    PE_HD void operator()(size_t i) const {
        size_t t = i / n % limbs;
        Word q = moduli[t], j = i % n;
        Word w = power(roots[t], inverse ? 2*n-j : j, q);
        if (inverse) w = mul(w, q - (q-1)/n, q);
        a[i] = mul(a[i], w, q);
    }
};

// One dispatch per span, DIF forward and DIT inverse. The stream
// boundary between two launches supplies the grid-wide dependency.
struct Butterfly {
    Word *a;
    const Word *moduli, *roots;
    size_t n, limbs, span;
    bool inverse;
    PE_HD void operator()(size_t i) const {
        size_t j = i % (span/2), k = 2*i-j, t = k/n % limbs;
        Word q = moduli[t], e = j*(2*n/span);
        Word w = power(roots[t], inverse ? 2*n-e : e, q);
        Word x = a[k], y = a[k+span/2];
        if (inverse) y = mul(y, w, q);
        a[k] = add(x, y, q);
        Word d = add(x, q-y, q);
        a[k+span/2] = inverse ? d : mul(d, w, q);
    }
};

// Non-aliasing permutation. k must be odd. Slot s evaluates at
// psi^(2 rev(s)+1), so sigma_k reads the slot whose exponent is k times that.
struct Automorphism {
    Word *out;
    const Word *in;
    size_t n, k;
    PE_HD void operator()(size_t i) const {
        size_t s = i % n;
        out[i] = in[i-s+sourceSlot(s,n,k)];
    }
};

// Polynomial inner product in evaluation form, one output per slot.
struct Inner {
    Word *out;
    const Word *left, *right, *moduli;
    size_t n, limbs, width;
    PE_HD void operator()(size_t i) const {
        Word q = moduli[i/n % limbs], acc = 0;
        for (size_t j = 0; j < width; ++j) {
            size_t k = i + j*n*limbs;
            acc = add(acc, mul(left[k], right[k], q), q);
        }
        out[i] = acc;
    }
};

// Input [source tower][coefficient], output [source tower][digit]
// [target tower][coefficient]. Round the quotient to nearest even.
struct Decompose {
    Word *out;
    const Word *in, *moduli;
    size_t n, limbs, digits;
    int64_t base;
    PE_HD void operator()(size_t i) const {
        size_t t = i/n, j = i%n;
        int64_t q = moduli[t], x = in[i];
        x -= q*(x > q/2);
        for (size_t d = 0; d < digits; ++d) {
            int64_t r = x & (base-1), h = (x-r)/base;
            r -= base*((r > base/2) | ((r == base/2) & (h & 1)));
            x = (x-r)/base;
            for (size_t u = 0; u < limbs; ++u)
                out[((t*digits+d)*limbs+u)*n+j] = r + moduli[u]*(r < 0);
        }
    }
};

// One centered lift of a gadget column per launch, represented over q || p.
// inv[t*L+u] is modulus[t]^-1 mod modulus[u] for u < t.
// Odd divisors let us round successively without double rounding:
// floor((floor((x+a/2)/a)+b/2)/b) = floor((x+ab/2)/(ab)).
template<size_t MaxLimbs>
struct Dc {
    Word *out;
    const Word *in, *gadget, *moduli, *inv;
    size_t n, kept, total;
    PE_HD void operator()(size_t j) const {
        Word v[MaxLimbs];
        for (size_t t = 0; t < total; ++t)
            v[t] = mul(in[t*n+j], gadget[t], moduli[t]);
        for (size_t t = total; t-- > kept;) {
            Word d = moduli[t], r = v[t];
            for (size_t u = 0; u < t; ++u) {
                Word q = moduli[u];
                Word x = add(v[u], q-r%q, q);
                x = add(x, (d%q)*(r>d/2), q);
                v[u] = mul(x, inv[t*total+u], q);
            }
        }
        for (size_t u = 0; u < kept; ++u) out[u*n+j] = v[u];
    }
};

#ifdef __CUDACC__
template<class Op>
__global__ void kernel(size_t count, Op op) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < count) op(i);
}
#endif
} // namespace explut
#undef PE_HD
