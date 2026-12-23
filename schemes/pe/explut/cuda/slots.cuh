#pragma once
#include <cstddef>
#ifdef __CUDACC__
#define SLOT_HD __host__ __device__
#else
#define SLOT_HD
#endif
namespace explut {
SLOT_HD inline size_t reverseBits(size_t i, size_t n) {
    size_t r = 0;
    for (; n > 1; n >>= 1, i >>= 1) r = 2*r+(i&1);
    return r;
}

SLOT_HD inline size_t sourceSlot(size_t s, size_t n, size_t k) {
    size_t e = (2*reverseBits(s,n)+1)*k % (2*n);
    return reverseBits(e/2,n);
}
} // namespace explut
#undef SLOT_HD
