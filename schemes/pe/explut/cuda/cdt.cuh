#pragma once
#include "fixed_point.cuh"

namespace explut::pre {
// Supply fresh independent uniform words on every invocation. A failed draw
// invalidates the complete sample. Deterministic test streams stay in the driver.
struct Tape {
    const U *words;
    U size, used;
    PRE_HD bool read(U &x) {
        if (used >= size) return false;
        x = words[used++];
        return true;
    }
};

// Magnitude in standard deviations. The table stores Q0.64 factors for
// individual bits of t²/2. Every retained multiplication rounds down.
PRE_HD inline U mass(Q t, const U *weights) {
    if (t.bad || t.mag.hi >= 10) return 0;
    Q a = t*t*Q::raw(0, U(1)<<63);
    U w = ~U(0);
    for (int b = 0; b < 70; ++b) {
        U limb = b < 64 ? a.mag.lo : a.mag.hi;
        if ((limb >> (b & 63)) & 1) w = mulhi(w, weights[b]);
    }
    return w;
}

struct CDT {
    Pair cumulative[192];
    U count;
    I base;
    U step;
    Q delta[2], inv;
    PRE_HD Q distance(U side, U offset) const {
        return (delta[side] + Q::raw(offset))*inv;
    }
    // The two half-lines start at floor(center) and floor(center)+1.
    // Widths below eight have one bin per integer. For large widths the
    // same table samples dyadic blocks by their largest integer mass.
    PRE_HD bool init(Q center, Q sigma, const U *weights) {
        if (center.bad || center.mag.hi >= (U(1)<<60) ||
            !sigma.positive() || !sigma.mag.hi || sigma.mag.hi >= (U(1)<<54)) return false;
        inv = Q::raw(1)/sigma;
        base = center.neg ? -I(center.mag.hi)-I(center.mag.lo != 0) : I(center.mag.hi);
        delta[0] = center-Q::integer(base);
        delta[1] = Q::raw(1)-delta[0];
        step = 1;
        if (sigma.mag.hi >= 8)
            while (step <= sigma.mag.hi/2) step *= 2;
        count = step == 1 ? 24*(sigma.mag.hi+1) : 48;
        Pair total{};
        for (U k = 0; k < count; ++k) {
            U w = mass(distance(k & 1, U(k/2)*step), weights);
            total = total.add({0,w});
            cumulative[k] = total;
        }
        return total.hi || total.lo;
    }
    PRE_HD U lookup(U u) const {
        Pair n = cumulative[count-1];
        Pair rank = Pair{mulhi(n.hi, u), n.hi*u}.add({0, mulhi(n.lo, u)});
        U a = 0, b = count;
        while (a < b) {
            U m = (a+b)/2;
            if (rank.less(cumulative[m])) b = m;
            else a = m+1;
        }
        return a;
    }
    PRE_HD bool draw(Tape &tape, const U *weights, I &out) const {
        for (int trial = 0; trial < 128; ++trial) {
            U u;
            if (!tape.read(u)) return false;
            U k = lookup(u);
            U offset = U(k/2)*step;
            if (step > 1) {
                U within, coin;
                if (!tape.read(within) || !tape.read(coin)) return false;
                offset += within & (step-1);
                U envelope = cumulative[k].lo - (k ? cumulative[k-1].lo : 0);
                if (mulhi(envelope, coin) >= mass(distance(k&1, offset), weights)) continue;
            }
            out = base + ((k&1) ? 1+I(offset) : -I(offset));
            return true;
        }
        return false;
    }
};

PRE_HD inline bool gaussian(Tape &t, const U *weights, Q center, Q sigma, I &z) {
    CDT table;
    return table.init(center, sigma, weights) && table.draw(t, weights, z);
}

// Coefficient-domain white noise on a grid with spacing 2^-48.
PRE_HD inline bool normal(const CDT &table, Tape &t, const U *weights, Q &z) {
    I a;
    if (!table.draw(t, weights, a)) return false;
    z = Q::integer(a)*Q::raw(0, U(1)<<16);
    return true;
}
} // namespace explut::pre
