// fourier_plan_common.h -- Header-only, zero-export host helpers shared between
// cufft/fourier_plan_{cuda_ffi.cc,h,cu} and hipfft/fourier_plan_rocm_ffi.cc.
//
// Pure C++17 standard headers only (ZERO CUDA/HIP/vendor headers, ZERO exported symbols:
// every function is `static inline` inside `namespace lorrax_ffi::fourier_plan_common`).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace lorrax_ffi::fourier_plan_common {

inline constexpr int64_t kIntMax = 2147483647LL;
inline constexpr double kPi = 3.14159265358979323846;

// cuFFT / hipFFT / cuBLAS / rocBLAS take 32-bit int sizes: refuse anything outside [0, INT_MAX].
static inline bool fits_int(std::initializer_list<int64_t> v) {
    for (int64_t x : v) {
        if (x < 0 || x > kIntMax) return false;
    }
    return true;
}

static inline int64_t prod(const int64_t* e, int d) {
    int64_t r = 1;
    for (int a = 0; a < d; ++a) r *= e[a];
    return r;
}

// A[j', j] = s * exp(sign * 2*pi*i * (o[j'] * in[j] mod n) / n), row-major (n_out x n_in),
// with exact integer modular reduction before converting to double.
template <class Complex>
static inline std::vector<Complex> fourier_matrix(int64_t n, const int64_t* o, int64_t n_out,
                                                  const int64_t* in, int64_t n_in, int sign,
                                                  double s) {
    std::vector<Complex> a(static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    for (int64_t r = 0; r < n_out; ++r) {
        for (int64_t c = 0; c < n_in; ++c) {
            int64_t m = ((o[r] % n) * (in[c] % n)) % n;
            if (2 * m > n) m -= n;
            const double ang = sign * 2.0 * kPi * static_cast<double>(m) / static_cast<double>(n);
            Complex z{};
            z.x = s * std::cos(ang);
            z.y = s * std::sin(ang);
            a[static_cast<size_t>(r) * static_cast<size_t>(n_in) + static_cast<size_t>(c)] = z;
        }
    }
    return a;
}

// Granlund-Montgomery unsigned 32-bit invariant fast-divmod:
// exact for all x in [0, 2^32 - 1] and all d in [1, 2^31].
struct FastDiv32 {
    uint32_t d;
    uint32_t mul;
    uint32_t sh1;
    uint32_t sh2;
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

// out[b, o_0, ...] = s * in[b, map_0[o_0], ...], 0 where any map entry is < 0.
struct RemapShape {
    int d;                 // transform axes, 1..3 (trailing)
    int64_t batch;         // product of the leading axes
    int64_t out_ext[3];    // output extents of the transform axes
    int64_t in_ext[3];     // input extents
    const int32_t* map[3]; // device: out index -> in index, -1 = zero; nullptr = identity
    uint32_t fd_d[3];      // Granlund-Montgomery 32-bit fast-divmod (fd_d[0] == 0: 64-bit fallback)
    uint32_t fd_mul[3];
    uint32_t fd_sh1[3];
    uint32_t fd_sh2[3];
};

static_assert(sizeof(RemapShape) == 136, "RemapShape ABI size mismatch");

static inline void fill_fast_div32(RemapShape& s, int64_t total) {
    bool u32 = (total <= 0xffffffffLL);
    for (int a = 0; a < 3; ++a) {
        if (a < s.d) {
            if (s.out_ext[a] < 1 || s.out_ext[a] > 0x7fffffffLL) {
                u32 = false;
                s.fd_d[a] = 1u; s.fd_mul[a] = 0u; s.fd_sh1[a] = 0u; s.fd_sh2[a] = 0u;
            } else {
                const FastDiv32 fd = make_fast_div32(static_cast<uint32_t>(s.out_ext[a]));
                s.fd_d[a] = fd.d;
                s.fd_mul[a] = fd.mul;
                s.fd_sh1[a] = fd.sh1;
                s.fd_sh2[a] = fd.sh2;
            }
        } else {
            s.fd_d[a] = 1u; s.fd_mul[a] = 0u; s.fd_sh1[a] = 0u; s.fd_sh2[a] = 0u;
        }
    }
    if (!u32) s.fd_d[0] = 0u;
}

}  // namespace lorrax_ffi::fourier_plan_common
