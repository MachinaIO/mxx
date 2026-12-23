#include "preimage.cuh"

#include <iostream>
#include <stdexcept>

namespace {
using namespace explut::pre;
constexpr unsigned count = 12, cases = 21, rows = 4, size = 16;
template<U K>
struct Workspace {
    using Sample = Sampler<size,rows,1,K,1,1024>;
    typename Sample::Input input;
    typename Sample::Offline prepared;
};

struct Output {
    // The test runs one lane. Keep its two large scratch buffers in
    // global memory so a context need not reserve them per resident lane.
    Workspace<12> small;
    Workspace<21> large;
    Q arithmetic[count*count*5];
    struct Slot {
        bool ready, ok;
        Q scale[4];
        C roots[2*size], trap[rows*21], lower[rows*rows];
    } slots[cases];
    struct Draw {
        bool ready, ok;
        C white[(rows+21)*size], work[(rows+21)*size];
        Q centers[(rows+21)*size];
    } draws[4];
};

template<U K>
PRE_HD void compute(unsigned id, Output::Slot &out) {
    using Sample = Sampler<size,rows,1,K,1,1024>;
    const auto sigma = id == 16 ? Q::raw(5) : id == 17 ? Q{} : id == 18 ?
        Q::raw(U(1)<<26) : id == 19 ? Q::raw(200) : Q::raw(1048576,811287);
    const auto rounding = id == 16 ? Q::raw(3) : Q::raw(1,1109);
    const auto gadget = id == 16 ? Q::raw(4) : id == 18 ? Q::raw(U(1)<<24) : Q::raw(32,109173);
    typename Sample::Scale scale;
    out.ready = scale.init(sigma, rounding, gadget);
    if (!out.ready) return;
    out.scale[0] = scale.b;
    out.scale[1] = scale.alpha;
    out.scale[2] = scale.bottom;
    out.scale[3] = scale.cross;
    makeRoots<size>(out.roots);
    for (U a = 0; a < rows*K; ++a) {
        Q v[size];
        for (U i = 0; i < size; ++i) {
            U x = a*size+i;
            I c = id == 20 && x == 3 ? INT64_MIN :
                I((x*x*17+x*43+(x/7)*19+5*id+2)%9)-4;
            v[i] = Q::integer(c);
        }
        out.trap[a] = embed<size>(v, out.roots, id%size);
    }
    out.ok = Sample::factorSlot(scale, out.trap, out.lower);
}

// Exercise all frequencies of a single instance, preserving both pre-
// and post-failure buffers. The negative controls poison a single top
// cell and the bottom scale respectively.
template<U K>
PRE_HD void direct(unsigned id, Output::Draw &out, Workspace<K> &scratch) {
    using Sample = Sampler<size,rows,1,K,1,1024>;
    auto &a = scratch.input;
    auto &b = scratch.prepared;
    for (auto &p : a.primes) p = 3;
    a.s = Q::raw(1048576,811287);
    a.r = Q::raw(1,1109);
    a.g = Q::raw(32,109173);
    for (U x = 0; x < rows*K*size; ++x)
        a.trap[x] = I((x*x*17+x*43+(x/7)*19+5*(id%2)+2)%9)-4;
    out.ready = Sample::setup(a,b);
    if (!out.ready) return;
    for (U i = 0; i < rows+K; ++i) {
        Q v[size];
        for (U j = 0; j < size; ++j) {
            U x = i*size+j;
            I y = (I((x*x*23+41*x+id*5)%73)-36)*(I(1)<<47)+I(97*x);
            U w = y < 0 ? U(0)-U(y) : U(y);
            v[j] = Q::raw(w>>48,w<<16,y<0);
        }
        for (U j = 0; j < size; ++j)
            out.white[i*size+j] = out.work[i*size+j] = embed<size>(v,b.roots,j);
    }
    typename Sample::Scale scales{{},{},b.bottom,b.cross};
    if (id == 2) b.lower[2*rows*rows+rows].re.bad = true;
    if (id == 3) scales.bottom.bad = true;
    for (U j = 0; j < size; ++j)
        if (!Sample::applySlot(scales,b.trap+j*rows*K,b.lower+j*rows*rows,out.work+j,size))
            return;
    for (U i = 0; i < rows+K; ++i)
        for (U j = 0; j < size; ++j) {
            auto q = invert<size>(out.work+i*size,b.roots,j);
            if (q.bad) return;
            out.centers[i*size+j] = q;
        }
    out.ok = true;
}

PRE_HD void run(Output &out) {
    const Q words[count] = {
        {}, Q::raw(0,1), Q::raw(0,1,true), Q::raw(1), Q::raw(1,0,true),
        Q::raw(0,UINT64_MAX), Q::raw(122,39185,true), Q::raw(91,879867),
        Q::raw(0,0,false,true), Q::raw(UINT64_MAX,UINT64_MAX),
        Q::raw(UINT64_MAX,UINT64_MAX,true), Q::raw(123,9,true,true)
    };
    unsigned t = 0;
    for (auto x : words) for (auto y : words) {
        out.arithmetic[t++] = x+y;
        out.arithmetic[t++] = x-y;
        out.arithmetic[t++] = x*y;
        out.arithmetic[t++] = x/y;
        out.arithmetic[t++] = root(x);
    }
    for (unsigned i = 0; i < cases; ++i) {
        if (i%2) compute<21>(i,out.slots[i]);
        else compute<12>(i,out.slots[i]);
    }
    for (unsigned i = 0; i < 4; ++i) {
        if (i%2) direct<21>(i,out.draws[i],out.large);
        else direct<12>(i,out.draws[i],out.small);
    }
}

#ifdef __CUDACC__
__global__ void kernel(Output *out) { run(*out); }

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void device(Output &out) {
    Output *d;
    check(cudaMalloc(&d,sizeof(out)));
    try {
        check(cudaMemset(d,0,sizeof(out)));
        kernel<<<1,1>>>(d);
        check(cudaGetLastError());
        check(cudaMemcpy(&out,d,sizeof(out),cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(d);
        throw;
    }
    check(cudaFree(d));
}
#endif

void print(Q x) {
    std::cout << x.mag.hi << ' ' << x.mag.lo << ' ' << x.neg << ' ' << x.bad;
}
void print(C z) {
    print(z.re);
    std::cout << ' ';
    print(z.im);
    std::cout << '\n';
}
} // namespace

int main() try {
    Output out{};
#ifdef __CUDACC__
    device(out);
#else
    run(out);
#endif
    for (auto x : out.arithmetic) { print(x); std::cout << '\n'; }
    for (unsigned i = 0; i < cases; ++i) {
        const auto &s = out.slots[i];
        std::cout << "slot " << i << ' ';
        if (!s.ready) { std::cout << "reject\n"; continue; }
        std::cout << s.ok << '\n';
        for (auto x : s.scale) { print(x); std::cout << '\n'; }
        for (auto x : s.roots) print(x);
        for (unsigned k = 0; k < rows*(i%2 ? 21 : 12); ++k) print(s.trap[k]);
        for (auto x : s.lower) print(x);
    }
    for (unsigned i = 0; i < 4; ++i) {
        const auto &v = out.draws[i];
        if (!v.ready || v.ok != (i<2)) throw std::runtime_error("unexpected draw status");
        std::cout << "draw " << i << ' ' << v.ok << '\n';
        unsigned n = (rows+(i%2 ? 21 : 12))*size;
        for (unsigned k = 0; k < n; ++k) print(v.white[k]);
        for (unsigned k = 0; k < n; ++k) print(v.work[k]);
        if (v.ok) for (unsigned k = 0; k < n; ++k) {
            print(v.centers[k]);
            std::cout << '\n';
        }
    }
    return std::cout ? 0 : 1;
} catch (const std::exception &error) {
    std::cerr << "PEIR word vectors failed " << error.what() << '\n';
    return 1;
}
