#pragma once
#include "fixed_point.cuh"

namespace explut::pre {
// Input is Hermitian, row major. Only the lower half is read. On success the
// strict lower half stores L, the diagonal stores D. No square roots in this loop.
PRE_HD inline bool ldl(C *a, U n) {
    for (U k = 0; k < n; ++k) {
        Q d = a[k*n+k].re;
        if (!d.positive()) return false;
        for (U i = k+1; i < n; ++i) {
            C &l = a[i*n+k];
            l = l/d;
            if (!l.valid()) return false;
        }
        for (U i = k+1; i < n; ++i) {
            C v = a[i*n+k]*d;
            for (U j = k+1; j <= i; ++j) {
                C &b = a[i*n+j];
                b = b - v*a[j*n+k].conj();
                if (!b.valid()) return false;
                if (i == j) b.im = {};
                else a[j*n+i] = b.conj();
            }
        }
    }
    return true;
}
PRE_HD inline bool factor(C *a, U n) {
    if (!ldl(a, n)) return false;
    for (U k = 0; k < n; ++k) {
        Q r = root(a[k*n+k].re);
        a[k*n+k] = {r, {}};
        for (U i = k+1; i < n; ++i) {
            a[k*n+i] = {};
            a[i*n+k] = a[i*n+k]*r;
            if (!a[i*n+k].valid()) return false;
        }
    }
    return true;
}

// Direct canonical embedding. roots[t] has angle pi*t/N, t in [0,2N).
// Use all N slots so real coefficient inputs already supply conjugate symmetry.
template<U N>
PRE_HD C embed(const Q *v, const C *roots, U j) {
    C result{};
    for (U i = 0; i < N; ++i) result = result + roots[((2*j+1)*i) & (2*N-1)]*v[i];
    return result;
}
template<U N>
PRE_HD Q invert(const C *v, const C *roots, U i) {
    C result{};
    for (U j = 0; j < N; ++j) result = result + roots[((2*j+1)*i) & (2*N-1)].conj()*v[j];
    return result.re / Q::raw(N);
}

// Half-angle recursion for the primitive 2N-th root, followed by quadrant
// reflection. No trigonometric library or host floating-point dependency.
template<U N>
PRE_HD void makeRoots(C *roots) {
    static_assert(N >= 2 && N <= 32768 && !(N & (N-1)));
    Q one = Q::raw(1), half = Q::raw(0, U(1)<<63);
    C w{{}, one};
    for (U n = 2; n < N; n *= 2)
        w = {root((one+w.re)*half), root((one-w.re)*half)};
    roots[0] = {one, {}};
    for (U i = 1; i < N/2; ++i) roots[i] = roots[i-1]*w;
    for (U i = 0; i < N/2; ++i) roots[i+N/2] = {-roots[i].im, roots[i].re};
    for (U i = 0; i < N; ++i) roots[i+N] = {-roots[i].re, -roots[i].im};
}
// In-place radix-two fast path. Natural slot order, positive odd exponents.
// The twist moves the odd-frequency shift outside the butterfly network.
// This changes rounding points compared with the direct reference above.
template<U N>
PRE_HD bool transform(C *a, const C *roots, bool inverse) {
    static_assert(N >= 2 && N <= 32768 && !(N & (N-1)));
    if (!inverse)
        for (U i = 0; i < N; ++i) a[i] = a[i]*roots[i];
    for (U i = 1, j = 0; i < N; ++i) {
        U bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            C v = a[i];
            a[i] = a[j];
            a[j] = v;
        }
    }
    for (U span = 2; span <= N; span *= 2) {
        for (U base = 0; base < N; base += span)
            for (U i = 0; i < span/2; ++i) {
                C w = roots[i*(2*N/span)];
                C x = a[base+i], y = a[base+i+span/2]*(inverse ? w.conj() : w);
                a[base+i] = x+y;
                a[base+i+span/2] = x-y;
            }
    }
    for (U i = 0; i < N; ++i) {
        if (inverse) a[i] = (a[i]*roots[i].conj())/Q::raw(N);
        if (!a[i].valid()) return false;
    }
    return true;
}
} // namespace explut::pre
