#pragma once
#include "fixed_point.cuh"
#include "slots.cuh"
#ifdef __CUDACC__
#include "pe_shoup.cuh"
#endif
#include <stdexcept>

namespace explut::pe {
using U = unsigned long long;

// Coefficients are canonical, stored as [q towers | p towers][coefficient].
// Operations over q leave the auxiliary towers zero. init is host-only.
// Pass this object by reference after uploading the precomputed tables.
template<int N, int L, int D, int B>
struct Ring {
    static_assert(N >= 2 && N <= 32768 && !(N & (N-1)));
    static_assert(L >= 1 && L <= 32 && D >= 1 && D <= 32);
    static_assert(B >= 2 && !(B & (B-1)));
    struct Poly { U a[2*L][N]; };
    struct Factor { U w, pre; };
    U q[2*L];
    Factor psi[2*L][2*N], invN[2*L], inv[2*L][2*L], weight[L*D][2*L], negQ[L];
    U reciprocal[2*L], rest[2*L];

private:
    static U power(U x, U e, U m) {
        U v = 1;
        for (; e; e >>= 1, x = x*x % m)
            if (e & 1) v = v*x % m;
        return v;
    }
public:
    // Scalar operations shared with the packed calendar kernels. Inputs
    // are canonical residues, except that reduce accepts [0, 2*m).
    PRE_HD static U reduce(U x, U m) {
        return x >= m ? x-m : x;
    }
    PRE_HD static U diff(U x, U y, U m) {
#ifdef __CUDA_ARCH__
        U v;
        shoup::pe_phase(&v, x, y, m);
        return v;
#else
        return reduce(x+m-y, m);
#endif
    }
    PRE_HD static U times(U x, Factor f, U m) {
#ifdef __CUDA_ARCH__
        return shoup::mul(x, f.w, f.pre, m);
#else
        return reduce(x*f.w - pre::mulhi(x, f.pre)*m, m);
#endif
    }
    // Write 2^64 = m*reciprocal + rest. For w<m<2^31, x=w*rest
    // fits in one word and high(x*reciprocal) misses floor(x/m) by at
    // most one. This constructs a Shoup factor even for a dynamic operand.
    PRE_HD Factor factor(U w, int t) const {
#ifdef __CUDA_ARCH__
        return {w, shoup::pe_factor(w, q[t], reciprocal[t], rest[t])};
#else
        U x = w*rest[t], h = pre::mulhi(x, reciprocal[t]);
        return {w, w*reciprocal[t] + h + U(x-h*q[t] >= q[t])};
#endif
    }
    PRE_HD U macSlot(U acc, U x, U y, int t) const {
        Factor f = factor(y,t);
#ifdef __CUDA_ARCH__
        U v;
        shoup::pe_mac(&v, x, y, f.pre, acc, q[t]);
        return v;
#else
        return reduce(acc+times(x,f,q[t]),q[t]);
#endif
    }
private:
    template<bool Inverse>
    PRE_HD void transform(U *a, int t) const {
        U m = q[t];
        if (!Inverse)
            for (int i = 0; i < N; ++i) a[i] = times(a[i],psi[t][i],m);
        for (int span = Inverse ? 2 : N; span >= 2 && span <= N;
             span = Inverse ? span*2 : span/2) {
            for (int k = 0; k < N; k += span)
                for (int j = 0; j < span/2; ++j) {
                    int e = j*(2*N/span);
                    Factor f = psi[t][Inverse ? ((2*N-e) & (2*N-1)) : e];
                    U x = a[k+j], y = a[k+j+span/2];
#ifdef __CUDA_ARCH__
                    U pair[2];
                    shoup::butterfly<Inverse>(pair, x, y, f.w, f.pre, m);
                    a[k+j] = pair[0];
                    a[k+j+span/2] = pair[1];
#else
                    if (Inverse) y = times(y,f,m);
                    a[k+j] = reduce(x+y,m);
                    U d = diff(x,y,m);
                    a[k+j+span/2] = Inverse ? d : times(d,f,m);
#endif
                }
        }
        if (Inverse)
            for (int i = 0; i < N; ++i)
                a[i] = times(times(a[i],invN[t],m),psi[t][(2*N-i)&(2*N-1)],m);
    }
public:
    PRE_HD static U slot(int s, U k) {
#ifdef __CUDA_ARCH__
        return shoup::sourceSlot(s,k,__ffs(N)-1);
#else
        return sourceSlot(s,N,k);
#endif
    }
    // Divide by q[t] after subtracting its centered remainder, modulo q[u].
    PRE_HD U drop(U x, U r, int t, int u) const {
        Factor f = inv[t][u];
        U d = q[t], m = q[u];
#ifdef __CUDA_ARCH__
        return shoup::dc(x,r,d,m,f.w,f.pre);
#else
        U v = diff(x,r%m,m);
        return times(reduce(v + (r>d/2 ? d%m : 0),m),f,m);
#endif
    }
private:
    // Peel off the centered mixed-radix digits of x mod q. Their sum
    // weighted by prefix products lies in [-(q-1)/2,(q-1)/2]. Its sign
    // is the sign of the most significant nonzero digit. Starting at zero
    // in the p towers gives -center(x)/q there after all L divisions.
    template<bool Extend>
    PRE_HD bool center(U *v) const {
        bool negative = false;
        for (int t = 0; t < L; ++t) {
            U r = v[t];
            if (r) negative = r > q[t]/2;
            for (int u = t+1; u < (Extend ? 2*L : L); ++u)
                v[u] = drop(v[u],r,t,u);
        }
        if (Extend)
            for (int u = L; u < 2*L; ++u) v[u] = times(v[u],negQ[u-L],q[u]);
        return negative;
    }
    // Odd divisors permit successive nearest divisions without a tie.
    PRE_HD Poly project(const Poly &a, const Factor *g) const {
        Poly z{};
        for (int i = 0; i < N; ++i) {
            U v[2*L];
            for (int t = 0; t < 2*L; ++t)
                v[t] = g ? times(a.a[t][i],g[t],q[t]) : a.a[t][i];
            for (int t = 2*L-1; t >= L; --t)
                for (int u = 0; u < t; ++u) v[u] = drop(v[u],v[t],t,u);
            for (int t = 0; t < L; ++t) z.a[t][i] = v[t];
        }
        return z;
    }
public:
    template<class T>
    void init(const T *qs, const T *ps) {
        for (int t = 0; t < 2*L; ++t) {
            U m = q[t] = t < L ? qs[t] : ps[t-L];
            if (m <= B/2 || m >= (1ULL<<31) || m%(2*N) != 1)
                throw std::invalid_argument("unsupported NTT modulus");
            for (U d = 3; d*d <= m; d += 2)
                if (!(m%d)) throw std::invalid_argument("composite NTT modulus");
            for (int u = 0; u < t; ++u)
                if (m == q[u]) throw std::invalid_argument("duplicate NTT modulus");
            U cap = 1;
            for (int j = 0; j < D && cap < m; ++j) cap *= B;
            if (t < L && cap < m) throw std::invalid_argument("insufficient gadget digits");
            reciprocal[t] = ~U(0)/m;
            rest[t] = ~U(0)%m + 1;
            U root = 1;
            for (U a = 2; power(root,N,m) != m-1; ++a)
                root = power(a,(m-1)/(2*N),m);
            U w = 1;
            for (int j = 0; j < 2*N; ++j, w = w*root%m)
                psi[t][j] = factor(w,t);
            invN[t] = factor(power(N,m-2,m),t);
        }
        for (int u = 0; u < 2*L; ++u) {
            U m = q[u], w = 1;
            for (int t = 0; t < 2*L; ++t) {
                inv[t][u] = factor(power(q[t],m-2,m),u);
                if (t < L) w = w*q[t]%m;
            }
            if (u >= L) negQ[u-L] = factor(m-w,u);
        }
        // crtWeight is zero except for B^(d%D) at tower d/D.
        for (int d = 0; d < L*D; ++d) {
            U v[2*L]{};
            v[d/D] = power(B,d%D,q[d/D]);
            for (int t = 0; t < L; ++t) weight[d][t] = factor(v[t],t);
            center<true>(v);
            for (int t = L; t < 2*L; ++t) weight[d][t] = factor(v[t],t);
        }
    }
    PRE_HD Poly add(const Poly &x, const Poly &y, bool big=false) const {
        Poly z{};
        for (int t = 0; t < (big ? 2*L : L); ++t)
            for (int i = 0; i < N; ++i) z.a[t][i] = reduce(x.a[t][i]+y.a[t][i],q[t]);
        return z;
    }
    PRE_HD Poly sub(const Poly &x, const Poly &y, bool big=false) const {
        Poly z{};
        for (int t = 0; t < (big ? 2*L : L); ++t)
            for (int i = 0; i < N; ++i) z.a[t][i] = diff(x.a[t][i],y.a[t][i],q[t]);
        return z;
    }
    PRE_HD Poly forward(const Poly &x, bool big=false) const {
        Poly z{};
        for (int t = 0; t < (big ? 2*L : L); ++t) {
            for (int i = 0; i < N; ++i) z.a[t][i] = x.a[t][i];
            transform<false>(z.a[t],t);
        }
        return z;
    }
    PRE_HD Poly inverse(const Poly &x, bool big=false) const {
        Poly z{};
        for (int t = 0; t < (big ? 2*L : L); ++t) {
            for (int i = 0; i < N; ++i) z.a[t][i] = x.a[t][i];
            transform<true>(z.a[t],t);
        }
        return z;
    }
    PRE_HD Poly pointwiseMac(const Poly &acc, const Poly &x, const Poly &y, bool big=false) const {
        Poly z{};
        for (int t = 0; t < (big ? 2*L : L); ++t)
            for (int i = 0; i < N; ++i)
                z.a[t][i] = macSlot(acc.a[t][i],x.a[t][i],y.a[t][i],t);
        return z;
    }
private:
    PRE_HD Poly product(const Poly *acc, const Poly &x, const Poly &y, bool big) const {
        Poly z{};
        for (int t = 0; t < (big ? 2*L : L); ++t) {
            U v[N];
            for (int i = 0; i < N; ++i) {
                z.a[t][i] = x.a[t][i];
                v[i] = y.a[t][i];
            }
            transform<false>(z.a[t],t);
            transform<false>(v,t);
            for (int i = 0; i < N; ++i) z.a[t][i] = macSlot(0,z.a[t][i],v[i],t);
            transform<true>(z.a[t],t);
            if (acc)
                for (int i = 0; i < N; ++i) z.a[t][i] = reduce(z.a[t][i]+acc->a[t][i],q[t]);
        }
        return z;
    }
public:
    PRE_HD Poly mac(const Poly &acc, const Poly &x, const Poly &y, bool big=false) const {
        return product(&acc,x,y,big);
    }
    PRE_HD Poly mul(const Poly &x, const Poly &y, bool big=false) const {
        return product(nullptr,x,y,big);
    }
    PRE_HD Poly autSlots(const Poly &x, U k, bool big=false) const {
        Poly z{};
        for (int i = 0; i < N; ++i) {
            U j = slot(i,k);
            for (int t = 0; t < (big ? 2*L : L); ++t) z.a[t][i] = x.a[t][j];
        }
        return z;
    }
    PRE_HD Poly aut(const Poly &x, U k, bool big=false) const {
        // Keep a single tower of scratch even for the calendar basis.
        Poly z{};
        for (int t = 0; t < (big ? 2*L : L); ++t) {
            U v[N];
            for (int i = 0; i < N; ++i) v[i] = x.a[t][i];
            transform<false>(v,t);
            for (int i = 0; i < N; ++i) z.a[t][i] = v[slot(i,k)];
            transform<true>(z.a[t],t);
        }
        return z;
    }
    PRE_HD Poly down(const Poly &x) const { return project(x,nullptr); }
    PRE_HD Poly dc(const Poly &x, int d) const { return project(x,weight[d]); }
    PRE_HD Poly lift(const Poly &x) const {
        Poly z{};
        for (int i = 0; i < N; ++i) {
            U v[2*L]{};
            for (int t = 0; t < L; ++t) v[t] = z.a[t][i] = x.a[t][i];
            center<true>(v);
            for (int t = L; t < 2*L; ++t) z.a[t][i] = v[t];
        }
        return z;
    }
    // Centered source residue, nearest-even quotient at every step.
    PRE_HD Poly digit(const Poly &x, int d) const {
        Poly z{};
        int t = d/D;
        for (int i = 0; i < N; ++i) {
            long long a = x.a[t][i];
            if (a > static_cast<long long>(q[t]/2)) a -= static_cast<long long>(q[t]);
            long long r = 0;
            for (int j = 0; j <= d%D; ++j) {
                r = U(a) & (B-1);
                long long h = (a-r)/B;
                if (r > B/2 || (r == B/2 && (U(h)&1))) r -= B;
                a = (a-r)/B;
            }
            for (int u = 0; u < L; ++u) z.a[u][i] = U(r) + (r < 0 ? q[u] : 0);
        }
        return z;
    }
    // q is odd. Doubling changes the sign of the centered representative
    // precisely when 4*abs(center(x)) >= q.
    PRE_HD bool decode(const Poly &x) const {
        U a[L], b[L];
        for (int t = 0; t < L; ++t) {
            a[t] = x.a[t][0];
            b[t] = reduce(2*a[t],q[t]);
        }
        return center<false>(a) != center<false>(b);
    }
};
} // namespace explut::pe
