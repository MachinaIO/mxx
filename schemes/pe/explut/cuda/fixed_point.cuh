#pragma once
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define PRE_HD __host__ __device__
#else
#define PRE_HD
#endif

namespace explut::pre {
using U = std::uint64_t;
using I = std::int64_t;
static_assert(sizeof(void *) == sizeof(U), "64-bit address space required");

PRE_HD inline U mulhi(U x, U y) {
#ifdef __CUDA_ARCH__
    return __umul64hi(x, y);
#else
    U a = x >> 32, b = x & 0xffffffff, c = y >> 32, d = y & 0xffffffff;
    U t = a*d + ((b*d) >> 32);
    return a*c + (t >> 32) + ((b*c + (t & 0xffffffff)) >> 32);
#endif
}

// Unsigned double word. Carry and borrow are the results of unsigned comparisons.
struct Pair {
    U hi, lo;
    PRE_HD bool less(Pair y) const {
        return hi < y.hi || (hi == y.hi && lo < y.lo);
    }
    PRE_HD Pair sub(Pair y) const {
        return {hi - y.hi - U(lo < y.lo), lo - y.lo};
    }
    PRE_HD Pair add(Pair y) const {
        return {hi + y.hi + U(lo + y.lo < lo), lo + y.lo};
    }
};

// Bits [64,192) of the exact 256-bit product, with an overflow flag.
// Every partial sum in bits [64,192) is nonnegative before reduction.
PRE_HD inline Pair middle(Pair a, Pair b, bool &overflow) {
    Pair x{a.hi*b.hi, mulhi(a.lo, b.lo)};
    Pair y = x.add({mulhi(a.hi, b.lo), a.hi*b.lo});
    Pair z = y.add({mulhi(a.lo, b.hi), a.lo*b.hi});
    overflow = overflow || mulhi(a.hi, b.hi) || y.less(x) || z.less(y);
    return z;
}

// Q64.64 sign-magnitude. Every invalid argument or overflow propagates to bad.
// Conversions and products truncate toward zero. Negation preserves unsigned zero.
struct Q {
    Pair mag;
    bool neg, bad;
    PRE_HD static Q raw(U i, U f = 0, bool n = false, bool err = false) {
        return {{i, f}, n && (i || f), err};
    }
    PRE_HD static Q integer(I a) {
        return raw(a < 0 ? U(0)-U(a) : U(a), 0, a < 0);
    }
    PRE_HD bool positive() const { return !bad && !neg && (mag.hi || mag.lo); }
    PRE_HD Q operator-() const { return raw(mag.hi, mag.lo, !neg, bad); }
    PRE_HD Q operator+(Q y) const {
        bool n = neg, err = bad || y.bad;
        Pair z;
        if (neg == y.neg) {
            z = mag.add(y.mag);
            err |= z.less(mag);
        } else if (mag.less(y.mag)) {
            z = y.mag.sub(mag);
            n = y.neg;
        } else {
            z = mag.sub(y.mag);
        }
        return raw(z.hi, z.lo, n, err);
    }
    PRE_HD Q operator-(Q y) const { return *this + (-y); }
    PRE_HD Q operator*(Q y) const {
        bool err = bad || y.bad;
        Pair z = middle(mag, y.mag, err);
        return raw(z.hi, z.lo, neg != y.neg, err);
    }
    PRE_HD Q operator/(Q y) const {
        Pair r{}, out{};
        bool err = bad || y.bad || !(y.mag.hi || y.mag.lo);
        // Restoring division of (mag << 64). At most one extra remainder bit.
        for (int i = 191; i >= 0; --i) {
            U limb = i >= 128 ? mag.hi : i >= 64 ? mag.lo : 0;
            U top = r.hi >> 63;
            r = {(r.hi << 1) | (r.lo >> 63), (r.lo << 1) | ((limb >> (i & 63)) & 1)};
            U bit = top || !r.less(y.mag);
            if (bit) r = r.sub(y.mag);
            err |= bool(out.hi >> 63);
            out = {(out.hi << 1) | (out.lo >> 63), (out.lo << 1) | bit};
        }
        return raw(out.hi, out.lo, neg != y.neg, err);
    }
};

// The returned integer is floor(sqrt(x * 2^64)), for x a raw Q magnitude.
// Compare all 192 bits of the square, including the low discarded word.
PRE_HD inline Pair isqrtScaled(Pair x) {
    Pair r{};
    for (int i = 95; i >= 0; --i) {
        Pair t = r;
        if (i >= 64) t.hi |= U(1) << (i-64);
        else t.lo |= U(1) << i;
        bool err = false;
        Pair sq = middle(t, t, err);
        if (!err && (sq.less(x) || (!x.less(sq) && t.lo*t.lo == 0))) r = t;
    }
    return r;
}
PRE_HD inline Q root(Q x) {
    return {isqrtScaled(x.mag), false, x.bad || x.neg};
}
PRE_HD inline U isqrt(U x) { return isqrtScaled({x, 0}).hi; }

struct C {
    Q re, im;
    PRE_HD C conj() const { return {re, -im}; }
    PRE_HD C operator+(C y) const { return {re+y.re, im+y.im}; }
    PRE_HD C operator-(C y) const { return {re-y.re, im-y.im}; }
    PRE_HD C operator*(C y) const {
        return {re*y.re - im*y.im, re*y.im + im*y.re};
    }
    PRE_HD C operator*(Q y) const { return {re*y, im*y}; }
    PRE_HD C operator/(Q y) const { return {re/y, im/y}; }
    PRE_HD bool valid() const { return !re.bad && !im.bad; }
};
} // namespace explut::pre
