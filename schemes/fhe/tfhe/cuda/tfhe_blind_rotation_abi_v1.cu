// TFHE-local `tfhe.blind_rotation` cooperative ABI v1 CUDA kernel.
//
// Direct SigabaNeo ABI v1 port of `crates/fhe/cuda/tfhe_blind_rotation.cu` for
// TFHE_LIB_PARAMETERS (N=1024, L=2, base_bits=6, digits_per_tower=3, rows=12).
// Runs all n=630 CMUX blind-rotation iterations inside one cooperative launch
// with flat contiguous [iter][limb][digit_row][coeff] key layout and 36 KiB
// dynamic shared memory (<= 48 KiB limit).

#include <cstdint>


struct SigabaRawView {
    uint64_t ptr;
    uint64_t len;
};

namespace {

// Cooperative launches only. ABI v1 initializes status to zero. Each CTA
// contributes one arrival, with CTA zero adding the bias that flips bit 31
// exactly on the last arrival. The acquire/release chain publishes all CTA
// writes. An even number of barriers restores status to zero without racing
// waiters. All CTAs must be concurrently resident (cuLaunchCooperativeKernel).
__device__ __forceinline__ void grid_barrier(uint32_t* status) {
    __syncthreads();
    if (threadIdx.x == 0) {
        constexpr uint32_t sense = 1u << 31;
        const uint32_t delta = blockIdx.x == 0 ? sense - (gridDim.x - 1) : 1;
        const uint32_t old = __nv_atomic_fetch_add(status, delta, __NV_ATOMIC_ACQ_REL,
                                                    __NV_THREAD_SCOPE_DEVICE);
        if (old < sense) {
            while (__nv_atomic_load_n(status, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE) < sense) {}
        } else {
            while (__nv_atomic_load_n(status, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE) >= sense) {}
        }
    }
    __syncthreads();
}

#define ABI_ARGS const uint64_t* params, const SigabaRawView* inputs, \
                 const SigabaRawView* outputs, uint8_t* scratch_raw, \
                 const uint8_t* coins, uint32_t* status
#define ABI_PASS params, inputs, outputs, scratch_raw, coins, status

constexpr uint32_t kDegree = 1024;
constexpr uint32_t kLogDegree = 10;
constexpr uint32_t kTableStride = 6152;

__device__ __forceinline__ uint32_t add_mod(uint32_t a, uint32_t b, uint32_t q) {
    const uint32_t sum = a + b;
    return sum >= q ? sum - q : sum;
}

__device__ __forceinline__ uint32_t sub_mod(uint32_t a, uint32_t b, uint32_t q) {
    return a >= b ? a - b : a + q - b;
}

__device__ __forceinline__ uint32_t mul_shoup(
    uint32_t a, uint32_t w, uint32_t shoup, uint32_t q
) {
    const uint32_t reduced = a * w - __umulhi(a, shoup) * q;
    return reduced >= q ? reduced - q : reduced;
}

__device__ __forceinline__ uint64_t barrett_reduce(
    uint64_t value, uint64_t barrett, uint32_t q
) {
    uint64_t reduced = value - __umul64hi(value, barrett) * q;
    while (reduced >= q) reduced -= q;
    return reduced;
}

template <bool Forward>
__device__ __forceinline__ void ntt1024_radix4(
    uint32_t* values, const uint32_t* twiddles, const uint32_t* shoup, uint32_t q
) {
    uint32_t log_span = Forward ? kLogDegree : 0;
    bool prev_local = false;
#pragma unroll
    for (uint32_t pass = 0; pass < 5; ++pass) {
        const uint32_t log_stride = Forward ? log_span - 2 : log_span;
        const uint32_t stride = 1U << log_stride;
        const bool local = log_stride <= 5;
        if (prev_local && local) __syncwarp();
        else __syncthreads();
        prev_local = local;

        const uint32_t group = threadIdx.x;
        const uint32_t base =
            ((group >> log_stride) << (log_stride + 2)) | (group & (stride - 1));
        uint32_t x[4];
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) x[k] = values[base + k * stride];
#pragma unroll
        for (uint32_t level = 0; level < 2; ++level) {
            const uint32_t log_half = Forward ? (1 - level) : level;
            const uint32_t half = 1U << log_half;
            const uint32_t log_length = log_half + 1 + log_stride;
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                if (k & half) continue;
                const uint32_t offset = (base + k * stride) & ((1U << log_length) - 1);
                const uint32_t t = offset << (kLogDegree - log_length);
                const uint32_t lo = x[k], hi = x[k + half];
                if constexpr (Forward) {
                    x[k] = add_mod(lo, hi, q);
                    x[k + half] = mul_shoup(sub_mod(lo, hi, q), twiddles[t], shoup[t], q);
                } else {
                    const uint32_t product = mul_shoup(hi, twiddles[t], shoup[t], q);
                    x[k] = add_mod(lo, product, q);
                    x[k + half] = sub_mod(lo, product, q);
                }
            }
        }
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) values[base + k * stride] = x[k];
        log_span = Forward ? log_span - 2 : log_span + 2;
    }
    __syncthreads();
}

} // namespace

// ===========================================================================
// `tfhe.blind_rotation` ABI v1 cooperative kernel
//   params:  [lwe_dim=630, log_q=32, limbs=2, base_bits=6, digits_per_tower=3, retained_towers=2]
//   inputs:  [0]=init_a (limbs*1024 u32),
//            [1]=init_b (limbs*1024 u32),
//            [2]=mask (lwe_dim u32),
//            [3]=bsk_a (lwe_dim*limbs*rows*1024 u32),
//            [4]=bsk_b (lwe_dim*limbs*rows*1024 u32),
//            [5]=ntt_tables (limbs*kTableStride u32)
//   outputs: [0]=out_a (limbs*1024 u32),
//            [1]=out_b (limbs*1024 u32)
//   scratch: 2*limbs*1024*4 + 2*limbs*1024*8 = 49152 bytes (for L=2, N=1024)
//   launch:  grid=(limbs*rows=24, 1, 1), block=(256, 1, 1), shared=36864, cooperative=true
// ===========================================================================
// Phased calls retain inputs 0..5 and append iteration at params[6]
// (zero based). Phase 1 takes initial or previous accumulator at 0,1
// and, after iteration zero, pending products at 6. Outputs are updated
// accumulator a,b and coefficients [limb][row][1024] u32. Phase 2 takes
// coefficients at 6 and writes products [row][limb][1024] u64 at output 0.
// Finish takes the last accumulator at 0,1 and products at 6, yielding a,b.
// Use fresh outputs, no scratch, same block/shared, grids 2*limbs, limbs,
// 2*limbs respectively. Only the cooperative entry requires grid barriers.
template <int Phase>
__device__ __forceinline__ void blind_rotation(ABI_ARGS) {
    extern __shared__ uint32_t shared[];
    const uint32_t lwe_dim = static_cast<uint32_t>(params[0]);
    const uint32_t log_q = static_cast<uint32_t>(params[1]);
    const uint32_t limbs = static_cast<uint32_t>(params[2]);
    const uint32_t base_bits = static_cast<uint32_t>(params[3]);
    const uint32_t digits_per_tower = static_cast<uint32_t>(params[4]);
    const uint32_t retained_towers = static_cast<uint32_t>(params[5]);
    const uint32_t digits = digits_per_tower * retained_towers;
    const uint32_t rows = 2 * digits;

    const uint32_t* init_ptrs[2] = {
        reinterpret_cast<const uint32_t*>(inputs[0].ptr),
        reinterpret_cast<const uint32_t*>(inputs[1].ptr),
    };
    const uint32_t* mask = reinterpret_cast<const uint32_t*>(inputs[2].ptr);
    const uint32_t* key_ptrs[2] = {
        reinterpret_cast<const uint32_t*>(inputs[3].ptr),
        reinterpret_cast<const uint32_t*>(inputs[4].ptr),
    };
    const uint32_t* ntt_tables = reinterpret_cast<const uint32_t*>(inputs[5].ptr);
    uint32_t* out_ptrs[2] = {
        reinterpret_cast<uint32_t*>(outputs[0].ptr),
        Phase == 2 ? nullptr : reinterpret_cast<uint32_t*>(outputs[1].ptr),
    };

    // Shared memory layout: 9 * 1024 * 4 = 36,864 bytes (<= 48 KiB).
    uint32_t* values = shared;
    uint32_t* inverse_twiddles = values + kDegree;
    uint32_t* inverse_shoup = inverse_twiddles + kDegree / 2;
    uint32_t* forward_twiddles = inverse_shoup + kDegree / 2;
    uint32_t* forward_shoup = forward_twiddles + kDegree / 2;
    uint32_t* difference_powers = forward_shoup + kDegree / 2;
    uint32_t* difference_power_shoup = difference_powers + kDegree;
    uint32_t* inverse_powers = difference_power_shoup + kDegree;
    uint32_t* inverse_power_shoup = inverse_powers + kDegree;
    uint32_t* digit_powers = inverse_power_shoup + kDegree;
    uint32_t* digit_power_shoup = digit_powers + kDegree;

    uint32_t* coefficients = Phase == 1 ? reinterpret_cast<uint32_t*>(outputs[2].ptr)
        : Phase == 2 ? reinterpret_cast<uint32_t*>(inputs[6].ptr)
        : reinterpret_cast<uint32_t*>(scratch_raw);
    auto* products = Phase == 2 ? reinterpret_cast<unsigned long long*>(outputs[0].ptr)
        : Phase == 1 && params[6] == 0 ? nullptr
        : Phase != 0 ? reinterpret_cast<unsigned long long*>(inputs[6].ptr)
        : reinterpret_cast<unsigned long long*>(
            coefficients + ((2 * limbs * kDegree + 1) & ~1U));

    const uint32_t block = blockIdx.x;
    const uint32_t difference_limb = block < 2 * limbs ? block / 2 : 0;
    const uint32_t digit_limb = Phase == 2 ? block : (block < limbs * rows ? block / rows : 0);

    const uint32_t* diff_tbl = ntt_tables + static_cast<size_t>(difference_limb) * kTableStride;
    const uint32_t* dig_tbl = ntt_tables + static_cast<size_t>(digit_limb) * kTableStride;

    for (uint32_t k = threadIdx.x; k < kDegree / 2; k += blockDim.x) {
        inverse_twiddles[k] = diff_tbl[8 + 4 * kDegree + kDegree + k];
        inverse_shoup[k] = diff_tbl[8 + 4 * kDegree + kDegree + kDegree / 2 + k];
        forward_twiddles[k] = dig_tbl[8 + 4 * kDegree + k];
        forward_shoup[k] = dig_tbl[8 + 4 * kDegree + kDegree / 2 + k];
    }
    for (uint32_t i = threadIdx.x; i < kDegree; i += blockDim.x) {
        difference_powers[i] = diff_tbl[8 + i];
        difference_power_shoup[i] = diff_tbl[8 + kDegree + i];
        inverse_powers[i] = diff_tbl[8 + 2 * kDegree + i];
        inverse_power_shoup[i] = diff_tbl[8 + 3 * kDegree + i];
        digit_powers[i] = dig_tbl[8 + i];
        digit_power_shoup[i] = dig_tbl[8 + kDegree + i];
    }

    __syncthreads();
    if constexpr (Phase == 0) {
        // Initialize accumulator outputs from initial_a/b and zero product accumulators.
        for (uint32_t k = block * blockDim.x + threadIdx.x; k < 2 * limbs * kDegree;
             k += gridDim.x * blockDim.x) {
            const uint32_t row = k / (limbs * kDegree);
            const uint32_t limb = (k / kDegree) % limbs;
            const uint32_t j = k % kDegree;
            out_ptrs[row][limb * kDegree + j] = init_ptrs[row][limb * kDegree + j];
            products[k] = 0;
        }
        grid_barrier(status);
    }

    const size_t iter_stride = static_cast<size_t>(limbs) * rows * kDegree;
    const size_t limb_stride = static_cast<size_t>(rows) * kDegree;

    if constexpr (Phase != 3) {
        const uint32_t first = Phase == 0 ? 0 : params[6];
        for (uint32_t iteration = first; iteration < (Phase == 0 ? lwe_dim : first + 1); ++iteration) {
            if constexpr (Phase == 0 || Phase == 1) {
                const uint64_t residue = static_cast<uint64_t>(mask[iteration]);
                const uint32_t exponent = static_cast<uint32_t>(
                    ((residue * (2ULL * kDegree) + (1ULL << (log_q - 1))) >> log_q) & (2 * kDegree - 1)
                );

                // Only the first two CTAs per limb handle the inverse transform.
                // Lachesis models tensor-map prefetch only, so omit the L2 hint.
                if (block < 2 * limbs) {
                    const uint32_t row = block & 1;
                    const uint32_t limb = block >> 1;
                    const uint32_t* tbl = ntt_tables + static_cast<size_t>(limb) * kTableStride;
                    const uint32_t q = tbl[0];
                    const uint32_t inv_n = tbl[1];
                    const uint32_t inv_n_shoup = tbl[2];
                    const uint64_t barrett = *reinterpret_cast<const uint64_t*>(tbl + 4);
                    uint32_t* acc = out_ptrs[row] + limb * kDegree;
                    unsigned long long* pending = iteration == 0 ? nullptr : products + (static_cast<size_t>(row) * limbs + limb) * kDegree;

                    for (uint32_t s = threadIdx.x; s < kDegree; s += blockDim.x) {
                        uint32_t value = Phase == 1 ? init_ptrs[row][limb * kDegree + s] : acc[s];
                        if (iteration != 0) {
                            value = add_mod(
                                value,
                                static_cast<uint32_t>(barrett_reduce(pending[s], barrett, q)),
                                q
                            );
                            if constexpr (Phase == 0) acc[s] = value;
                            if constexpr (Phase == 0) pending[s] = 0;
                        }
                        if constexpr (Phase == 1) acc[s] = value;
                        const uint32_t reversed = __brev(s) >> (32 - kLogDegree);
                        const uint32_t power = (exponent * (2 * reversed + 1)) & (2 * kDegree - 1);
                        const uint32_t index = power < kDegree ? power : power - kDegree;
                        uint32_t rotated = mul_shoup(
                            value, difference_powers[index], difference_power_shoup[index], q
                        );
                        if (power >= kDegree && rotated != 0) rotated = q - rotated;
                        values[s] = sub_mod(rotated, value, q);
                    }
                    ntt1024_radix4<false>(values, inverse_twiddles, inverse_shoup, q);
                    for (uint32_t i = threadIdx.x; i < kDegree; i += blockDim.x) {
                        const uint32_t scaled = mul_shoup(values[i], inv_n, inv_n_shoup, q);
                        coefficients[(limb * 2 + row) * kDegree + i] =
                            mul_shoup(scaled, inverse_powers[i], inverse_power_shoup[i], q);
                    }
                }
            }
            if constexpr (Phase == 0) grid_barrier(status);

            // Phase 2: limbs * rows blocks decompose, forward-NTT, and accumulate key products.
            // One CTA per limb in phase 2 avoids atomic writes to fresh outputs.
            if constexpr (Phase == 0 || Phase == 2) {
                for (uint32_t digit_row = Phase == 2 ? 0 : block % rows;
                     digit_row < rows && block < limbs * rows; digit_row += Phase == 2 ? 1 : rows) {
                    const uint32_t limb = digit_limb;
                    const uint32_t source_row = digit_row / digits;
                    const uint32_t tower = (digit_row % digits) / digits_per_tower;
                    const uint32_t position = digit_row % digits_per_tower;
                    const uint32_t* tower_tbl = ntt_tables + static_cast<size_t>(tower) * kTableStride;
                    const uint32_t* limb_tbl = ntt_tables + static_cast<size_t>(limb) * kTableStride;
                    const int32_t tower_modulus = static_cast<int32_t>(tower_tbl[0]);
                    const uint32_t q = limb_tbl[0];
                    const uint64_t barrett = *reinterpret_cast<const uint64_t*>(limb_tbl + 4);
                    const int32_t base = 1 << base_bits;
                    const int32_t half = base >> 1;

                    for (uint32_t j = threadIdx.x; j < kDegree; j += blockDim.x) {
                        int32_t value = static_cast<int32_t>(
                            coefficients[(tower * 2 + source_row) * kDegree + j]
                        );
                        if (2 * static_cast<int64_t>(value) > tower_modulus) value -= tower_modulus;
                        int32_t digit = 0;
                        for (uint32_t step = 0; step <= position; ++step) {
                            const int32_t quotient = value >> base_bits;
                            const int32_t remainder = value & (base - 1);
                            if (remainder < half) { digit = remainder; value = quotient; }
                            else if (remainder > half) { digit = remainder - base; value = quotient + 1; }
                            else if ((quotient & 1) == 0) { digit = half; value = quotient; }
                            else { digit = -half; value = quotient + 1; }
                        }
                        const uint32_t residue_digit = digit < 0
                            ? q - static_cast<uint32_t>(-digit)
                            : static_cast<uint32_t>(digit);
                        values[j] = mul_shoup(residue_digit, digit_powers[j], digit_power_shoup[j], q);
                    }
                    ntt1024_radix4<true>(values, forward_twiddles, forward_shoup, q);
                    for (uint32_t row = 0; row < 2; ++row) {
                        const uint32_t* key_col = key_ptrs[row] + iteration * iter_stride
                            + limb * limb_stride + static_cast<size_t>(digit_row) * kDegree;
                        unsigned long long* target =
                            products + (static_cast<size_t>(row) * limbs + limb) * kDegree;
                        for (uint32_t j = threadIdx.x; j < kDegree; j += blockDim.x) {
                            const uint64_t entry = static_cast<uint64_t>(key_col[j]);
                            const auto term = barrett_reduce(entry * values[j], barrett, q);
                            if constexpr (Phase == 0) atomicAdd(target + j, term);
                            else target[j] = digit_row == 0 ? term : target[j] + term;
                        }
                    }
                }
            }
            if constexpr (Phase == 0) grid_barrier(status);
        }

    }
    if constexpr (Phase == 0 || Phase == 3) {
        // Finalize the last iteration's products into outputs.
        for (uint32_t k = block * blockDim.x + threadIdx.x; k < 2 * limbs * kDegree;
             k += gridDim.x * blockDim.x) {
            const uint32_t row = k / (limbs * kDegree);
            const uint32_t limb = (k / kDegree) % limbs;
            const uint32_t j = k % kDegree;
            const uint32_t* tbl = ntt_tables + static_cast<size_t>(limb) * kTableStride;
            const uint32_t q = tbl[0];
            const uint64_t barrett = *reinterpret_cast<const uint64_t*>(tbl + 4);
            uint32_t* acc = out_ptrs[row] + limb * kDegree;
            const uint32_t sum = static_cast<uint32_t>(barrett_reduce(products[k], barrett, q));
            acc[j] = add_mod(Phase == 3 ? init_ptrs[row][limb * kDegree + j] : acc[j], sum, q);
        }
    }
    if constexpr (Phase == 0) grid_barrier(status);
    else if (block == 0 && threadIdx.x == 0) *status = 0;
}

extern "C" __global__ void __launch_bounds__(256) mxx_tfhe_blind_rotation_abi_v1(ABI_ARGS) {
    blind_rotation<0>(ABI_PASS);
}

extern "C" __global__ void __launch_bounds__(256) mxx_tfhe_br_phase1_abi_v1(ABI_ARGS) {
    blind_rotation<1>(ABI_PASS);
}

extern "C" __global__ void __launch_bounds__(256) mxx_tfhe_br_phase2_abi_v1(ABI_ARGS) {
    blind_rotation<2>(ABI_PASS);
}

extern "C" __global__ void __launch_bounds__(256) mxx_tfhe_br_finish_abi_v1(ABI_ARGS) {
    blind_rotation<3>(ABI_PASS);
}
