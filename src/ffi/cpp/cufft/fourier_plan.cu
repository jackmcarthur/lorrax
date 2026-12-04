// LocalFourierPlan remap kernel: the one data-movement pass of the FFT arm.
//
// out[b, o_0, …, o_{d-1}] = s · in[b, m_0[o_0], …, m_{d-1}[o_{d-1}]], and 0 where
// any m_a[o_a] < 0.  A zero-filled embedding (sphere → box) and a restriction
// (box → sphere) are both this kernel: the embedding's map carries -1 off the
// support, so the box is zero-filled and gathered in one write.
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cstdint>

#include "fourier_plan.h"

namespace lorrax_ffi::fourier_plan {

namespace {

// Granlund-Montgomery unsigned 32-bit invariant fast-divmod:
// exact for all x in [0, 2^32 - 1] and all d in [1, 2^31].
struct FastDiv32 {
    uint32_t d;
    uint32_t mul;
    uint32_t sh1;
    uint32_t sh2;
};

struct FastDiv32Triple {
    FastDiv32 ax[3];
};

static inline FastDiv32 make_fast_div32(uint32_t d) {
    if (d <= 1u) return FastDiv32{1u, 0u, 0u, 0u};
    uint32_t l = 0u;
    uint32_t p = 1u;
    while (p < d) {
        p <<= 1;
        ++l;
    }
    const uint64_t diff = static_cast<uint64_t>(p) - static_cast<uint64_t>(d);
    const uint32_t mul =
        (diff == 0u) ? 0u : static_cast<uint32_t>(((diff << 32) / static_cast<uint64_t>(d)) + 1ULL);
    return FastDiv32{d, mul, 1u, l - 1u};
}

__device__ __forceinline__ uint32_t fast_divmod32(uint32_t x, const FastDiv32& fd,
                                                  uint32_t& rem_out) {
    const uint32_t t = __umulhi(fd.mul, x);
    const uint32_t q = (t + ((x - t) >> fd.sh1)) >> fd.sh2;
    rem_out = x - q * fd.d;
    return q;
}

template <bool UNIT_SCALE, bool U32>
__global__ void remap(const cuDoubleComplex* __restrict__ in, cuDoubleComplex* __restrict__ out,
                      RemapShape sh, FastDiv32Triple fd, int64_t total, double sr, double si) {
    (void)fd;
    (void)sr;
    (void)si;
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
        int64_t src = 0, stride = 1;
        bool zero = false;
        if constexpr (U32) {
            uint32_t rem = static_cast<uint32_t>(i);
#pragma unroll
            for (int a = 2; a >= 0; --a) {
                if (a < sh.d) {
                    uint32_t o = 0u;
                    rem = fast_divmod32(rem, fd.ax[a], o);
                    const int64_t j = sh.map[a] ? int64_t(sh.map[a][o]) : int64_t(o);
                    zero |= (j < 0);
                    src += j * stride;
                    stride *= sh.in_ext[a];
                }
            }
            src += int64_t(rem) * stride;   // rem is the batch index
        } else {
            int64_t rem = i;
            for (int a = sh.d - 1; a >= 0; --a) {
                const int64_t o = rem % sh.out_ext[a];
                rem /= sh.out_ext[a];
                const int64_t j = sh.map[a] ? int64_t(sh.map[a][o]) : o;
                zero |= (j < 0);
                src += j * stride;
                stride *= sh.in_ext[a];
            }
            src += rem * stride;            // rem is the batch index
        }
        const cuDoubleComplex v = zero ? make_cuDoubleComplex(0.0, 0.0) : in[src];
        if constexpr (UNIT_SCALE) {
            out[i] = v;
        } else if (si == 0.0) {
            out[i] = make_cuDoubleComplex(sr * v.x, sr * v.y);
        } else {
            out[i] = make_cuDoubleComplex(sr * v.x - si * v.y, sr * v.y + si * v.x);
        }
    }
}

}  // namespace

void launch_remap(const void* in, void* out, const RemapShape& sh, double sr, double si,
                  cudaStream_t stream) {
    int64_t total = sh.batch;
    for (int a = 0; a < sh.d; ++a) total *= sh.out_ext[a];
    if (total == 0) return;
    const int threads = 256;
    int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 65535LL * 64) blocks = 65535LL * 64;
    bool u32 = (total <= 0xffffffffLL);
    FastDiv32Triple fd{};
    for (int a = 0; a < 3; ++a) {
        if (a < sh.d) {
            if (sh.out_ext[a] < 1 || sh.out_ext[a] > 0x7fffffffLL) {
                u32 = false;
            } else {
                fd.ax[a] = make_fast_div32(static_cast<uint32_t>(sh.out_ext[a]));
            }
        } else {
            fd.ax[a] = make_fast_div32(1u);
        }
    }
    const bool unit = (sr == 1.0 && si == 0.0);
    const auto* in_p = static_cast<const cuDoubleComplex*>(in);
    auto* out_p = static_cast<cuDoubleComplex*>(out);
    if (unit) {
        if (u32) remap<true, true><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
        else     remap<true, false><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
    } else {
        if (u32) remap<false, true><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
        else     remap<false, false><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
    }
}

}  // namespace lorrax_ffi::fourier_plan
