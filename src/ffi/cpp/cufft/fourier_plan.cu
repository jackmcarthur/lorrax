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

using lorrax_ffi::fourier_plan_common::FastDiv32;
using lorrax_ffi::fourier_plan_common::RemapT2D;
using lorrax_ffi::fourier_plan_common::make_fast_div32;
using lorrax_ffi::fourier_plan_common::match_remap_t2d;

struct FastDiv32Triple {
    FastDiv32 ax[3];
};

__device__ __forceinline__ uint32_t fast_divmod32(uint32_t x, const FastDiv32& fd,
                                                  uint32_t& rem_out) {
    const uint32_t t = __umulhi(fd.mul, x);
    const uint32_t q = (t + ((x - t) >> fd.sh1)) >> fd.sh2;
    rem_out = x - q * fd.d;
    return q;
}

template <bool UNIT_SCALE>
__device__ __forceinline__ cuDoubleComplex apply_scale(cuDoubleComplex v, double sr, double si) {
    if constexpr (UNIT_SCALE) return v;
    if (si == 0.0) return make_cuDoubleComplex(sr * v.x, sr * v.y);
    return make_cuDoubleComplex(sr * v.x - si * v.y, sr * v.y + si * v.x);
}

// Inline (sin(2*pi*dot), cos(2*pi*dot)) via exact quadrant reduction 4*dot = q + v
// (v in [-0.5, 0.5]) + degree-17/16 Taylor with Cody-Waite (pi/2)_hi + (pi/2)_lo:
// |err| < 1.2e-16 across [-1e4, 1e4], exact at quarter turns, ~8 regs vs ~38 for sincospi.
__device__ __forceinline__ void lrx_sincospi2(double dot, double* s_out, double* c_out) {
    const double t = 4.0 * dot;
    const double qd = rint(t);
    const double v = t - qd;
    const double v2 = v * v;
    const long long q = static_cast<long long>(qd);
    double ps = 6.06693573110619553e-12;
    ps = fma(ps, v2, -6.68803510981146768e-10);
    ps = fma(ps, v2,  5.69217292196792668e-08);
    ps = fma(ps, v2, -3.59884323521208518e-06);
    ps = fma(ps, v2,  1.60441184787359829e-04);
    ps = fma(ps, v2, -4.68175413531868832e-03);
    ps = fma(ps, v2,  7.96926262461670476e-02);
    ps = fma(ps, v2, -6.45964097506246282e-01);
    const double s = fma(v, 1.57079632679489656e+00, fma(v, 6.12323399573676604e-17, v * v2 * ps));
    double pc = 6.56596311497947280e-11;
    pc = fma(pc, v2, -6.38660308379185209e-09);
    pc = fma(pc, v2,  4.71087477881817174e-07);
    pc = fma(pc, v2, -2.52020423730606066e-05);
    pc = fma(pc, v2,  9.19260274839426585e-04);
    pc = fma(pc, v2, -2.08634807633529609e-02);
    pc = fma(pc, v2,  2.53669507901048030e-01);
    pc = fma(pc, v2, -1.23370055013616975e+00);
    const double c = fma(pc, v2, 1.0);
    const double r0 = (q & 1LL) ? -s : c;
    const double i0 = (q & 1LL) ?  c : s;
    const double neg = (q & 2LL) ? -1.0 : 1.0;
    *c_out = r0 * neg;
    *s_out = i0 * neg;
}

template <bool U32>
__device__ __forceinline__ int64_t decode_axes(
    int64_t idx, const RemapShape& sh, const FastDiv32Triple& fd,
    int64_t& src, bool& zero, int64_t& o0, int64_t& o1, int64_t& o2) {
    (void)fd;
    src = 0; zero = false; o0 = 0; o1 = 0; o2 = 0;
    if constexpr (U32) {
        uint32_t rem = static_cast<uint32_t>(idx);
#pragma unroll
        for (int a = 2; a >= 0; --a) {
            if (a < sh.d) {
                uint32_t o = 0u;
                rem = fast_divmod32(rem, fd.ax[a], o);
                const int64_t j = sh.map[a] ? int64_t(sh.map[a][o]) : int64_t(o);
                zero |= (j < 0);
                src += j * sh.in_stride[a];
                if (a == 2) o2 = int64_t(o); else if (a == 1) o1 = int64_t(o); else o0 = int64_t(o);
            }
        }
        return int64_t(rem);
    } else {
        int64_t rem = idx;
#pragma unroll
        for (int a = 2; a >= 0; --a) {
            if (a < sh.d) {
                const int64_t o = rem % sh.out_ext[a];
                rem /= sh.out_ext[a];
                const int64_t j = sh.map[a] ? int64_t(sh.map[a][o]) : o;
                zero |= (j < 0);
                src += j * sh.in_stride[a];
                if (a == 2) o2 = o; else if (a == 1) o1 = o; else o0 = o;
            }
        }
        return rem;
    }
}

template <bool UNIT_SCALE, bool U32>
__global__ void remap(const cuDoubleComplex* __restrict__ in, cuDoubleComplex* __restrict__ out,
                      RemapShape sh, FastDiv32Triple fd, int64_t total, double sr, double si) {
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
        int64_t src, o0, o1, o2;
        bool zero;
        const int64_t b = decode_axes<U32>(i, sh, fd, src, zero, o0, o1, o2);
        const cuDoubleComplex v = zero ? make_cuDoubleComplex(0.0, 0.0) : in[src + b * sh.in_vol];
        out[i] = apply_scale<UNIT_SCALE>(v, sr, si);
    }
}

// Coalesced 16x16 SMEM-tiled 2D transpose + fused embed/restrict + scale:
//   in (B', R_in, C_in) -> out (B', C_out, R_out)
//   out[b, co, ro] = scale * in[b, map_r(ro), map_c(co)]  (0 if either < 0).
template <bool UNIT_SCALE>
__global__ void __launch_bounds__(256)
remap_t2d(const cuDoubleComplex* __restrict__ in, cuDoubleComplex* __restrict__ out,
          RemapT2D t2d, int64_t tiles_c, int64_t tiles_r, int64_t total_tiles,
          double sr, double si) {
    __shared__ cuDoubleComplex tile[16][17];
    for (int64_t tidx = int64_t(blockIdx.x); tidx < total_tiles; tidx += int64_t(gridDim.x)) {
        const int64_t tr = tidx % tiles_r;
        const int64_t tmp = tidx / tiles_r;
        const int64_t tc = tmp % tiles_c;
        const int64_t b = tmp / tiles_c;
        const int64_t ro0 = tr * 16;
        const int64_t co0 = tc * 16;
        const int64_t ro = ro0 + int64_t(threadIdx.y);
        const int64_t co = co0 + int64_t(threadIdx.x);
        if (ro < t2d.r_out && co < t2d.c_out) {
            const int64_t ri = t2d.map_r ? int64_t(t2d.map_r[ro]) : ro;
            const int64_t ci = t2d.map_c ? int64_t(t2d.map_c[co]) : co;
            const cuDoubleComplex v = (ri < 0 || ci < 0)
                ? make_cuDoubleComplex(0.0, 0.0)
                : in[(b * t2d.r_in + ri) * t2d.c_in + ci];
            tile[threadIdx.y][threadIdx.x] = apply_scale<UNIT_SCALE>(v, sr, si);
        }
        __syncthreads();
        const int64_t co_w = co0 + int64_t(threadIdx.y);
        const int64_t ro_w = ro0 + int64_t(threadIdx.x);
        if (co_w < t2d.c_out && ro_w < t2d.r_out) {
            out[(b * t2d.c_out + co_w) * t2d.r_out + ro_w] = tile[threadIdx.x][threadIdx.y];
        }
        __syncthreads();
    }
}

struct PhaseArgs {
    const int32_t* pm[3];
    double inv_n[3];
    FastDiv32 k_fd;
    int64_t k_stride;
    bool k_u32;
};

// Separable 1D SMEM Bloch phase kernel (out_ext[0]+out_ext[1]+out_ext[2] <= 1024):
// precomputes exp(2*pi*i * k_a * coord_a / n_a) once per CTA in SMEM via lrx_sincospi2,
// reducing per-voxel phase math to <= 2 complex multiplies (zero per-voxel trig).
template <bool UNIT_SCALE, bool U32>
__global__ void remap_phase_sep(const cuDoubleComplex* __restrict__ in, cuDoubleComplex* __restrict__ out,
                                RemapShape sh, FastDiv32Triple fd, PhaseArgs pa,
                                const double* __restrict__ kvecs, int64_t per_k, double sr, double si) {
    __shared__ double2 ph_s[1024];
    const int64_t k_idx = int64_t(blockIdx.y);
    const int n0 = sh.d > 0 ? int(sh.out_ext[0]) : 0;
    const int n1 = sh.d > 1 ? int(sh.out_ext[1]) : 0;
    const int n2 = sh.d > 2 ? int(sh.out_ext[2]) : 0;
    const int off1 = n0, off2 = n0 + n1, ntot = off2 + n2;
    const double* kv = kvecs + k_idx * sh.d;
    for (int t = threadIdx.x; t < ntot; t += blockDim.x) {
        int o = t;
        const int32_t* pm_a = pa.pm[0];
        double inv_a = pa.inv_n[0], kv_a = kv[sh.k_ax[0]];
        if (t >= off2) {
            o = t - off2; pm_a = pa.pm[2]; inv_a = pa.inv_n[2]; kv_a = kv[sh.k_ax[2]];
        } else if (t >= off1) {
            o = t - off1; pm_a = pa.pm[1]; inv_a = pa.inv_n[1]; kv_a = kv[sh.k_ax[1]];
        }
        const int64_t ca = pm_a ? int64_t(pm_a[o]) : int64_t(o);
        const double dot = kv_a * (double(ca) * inv_a);
        double sv = 0.0, cv = 1.0;
        if (dot != 0.0) lrx_sincospi2(dot, &sv, &cv);
        ph_s[t] = make_double2(cv, sv);
    }
    __syncthreads();
    const int64_t base_i = k_idx * per_k;
    const int64_t base_b = k_idx * pa.k_stride;
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t li = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; li < per_k; li += step) {
        int64_t src, o0, o1, o2;
        bool zero;
        const int64_t lb = decode_axes<U32>(li, sh, fd, src, zero, o0, o1, o2);
        if (zero) {
            out[base_i + li] = make_cuDoubleComplex(0.0, 0.0);
            continue;
        }
        double2 ph = ph_s[int(o0)];
        if (sh.d > 1) {
            const double2 p1 = ph_s[off1 + int(o1)];
            ph = make_double2(ph.x * p1.x - ph.y * p1.y, ph.x * p1.y + ph.y * p1.x);
        }
        if (sh.d > 2) {
            const double2 p2 = ph_s[off2 + int(o2)];
            ph = make_double2(ph.x * p2.x - ph.y * p2.y, ph.x * p2.y + ph.y * p2.x);
        }
        const cuDoubleComplex v = in[src + (base_b + lb) * sh.in_vol];
        const cuDoubleComplex pv = make_cuDoubleComplex(v.x * ph.x - v.y * ph.y,
                                                        v.x * ph.y + v.y * ph.x);
        out[base_i + li] = apply_scale<UNIT_SCALE>(pv, sr, si);
    }
}

template <bool UNIT_SCALE, bool U32>
__global__ void remap_phase(const cuDoubleComplex* __restrict__ in, cuDoubleComplex* __restrict__ out,
                            RemapShape sh, FastDiv32Triple fd, PhaseArgs pa,
                            const double* __restrict__ kvecs, int64_t total, double sr, double si) {
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
        int64_t src, o0, o1, o2;
        bool zero;
        const int64_t b = decode_axes<U32>(i, sh, fd, src, zero, o0, o1, o2);
        if (zero) {
            out[i] = make_cuDoubleComplex(0.0, 0.0);
            continue;
        }
        int64_t k_idx = b;
        if (pa.k_stride > 1) {
            if constexpr (U32) {
                if (pa.k_u32) {
                    uint32_t unused_rem = 0u;
                    k_idx = int64_t(fast_divmod32(static_cast<uint32_t>(b), pa.k_fd, unused_rem));
                } else {
                    k_idx = b / pa.k_stride;
                }
            } else {
                k_idx = b / pa.k_stride;
            }
        }
        const double* kv = kvecs + k_idx * sh.d;
        const int64_t c0 = pa.pm[0] ? int64_t(pa.pm[0][o0]) : o0;
        double phi = kv[sh.k_ax[0]] * (double(c0) * pa.inv_n[0]);
        if (sh.d > 1) {
            const int64_t c1 = pa.pm[1] ? int64_t(pa.pm[1][o1]) : o1;
            phi += kv[sh.k_ax[1]] * (double(c1) * pa.inv_n[1]);
        }
        if (sh.d > 2) {
            const int64_t c2 = pa.pm[2] ? int64_t(pa.pm[2][o2]) : o2;
            phi += kv[sh.k_ax[2]] * (double(c2) * pa.inv_n[2]);
        }
        double sp = 0.0, cp = 1.0;
        if (phi != 0.0) lrx_sincospi2(phi, &sp, &cp);
        const cuDoubleComplex v = in[src + b * sh.in_vol];
        const cuDoubleComplex pv = make_cuDoubleComplex(v.x * cp - v.y * sp, v.x * sp + v.y * cp);
        out[i] = apply_scale<UNIT_SCALE>(pv, sr, si);
    }
}

static FastDiv32Triple make_fast_div_triple(const RemapShape& sh, int64_t limit, bool& u32) {
    u32 = (limit <= 0xffffffffLL);
    FastDiv32Triple fd{};
    for (int a = 0; a < 3; ++a) {
        if (a < sh.d) {
            if (sh.out_ext[a] < 1 || sh.out_ext[a] > 0x7fffffffLL) {
                u32 = false;
                fd.ax[a] = make_fast_div32(1u);
            } else {
                fd.ax[a] = make_fast_div32(static_cast<uint32_t>(sh.out_ext[a]));
            }
        } else {
            fd.ax[a] = make_fast_div32(1u);
        }
    }
    return fd;
}

}  // namespace

void launch_remap(const void* in, void* out, const RemapShape& sh, double sr, double si,
                  cudaStream_t stream) {
    int64_t total = sh.batch;
    for (int a = 0; a < sh.d; ++a) total *= sh.out_ext[a];
    if (total == 0) return;
    const bool unit = (sr == 1.0 && si == 0.0);
    const auto* in_p = static_cast<const cuDoubleComplex*>(in);
    auto* out_p = static_cast<cuDoubleComplex*>(out);
    RemapT2D t2d{};
    if (match_remap_t2d(sh, &t2d)) {
        const int64_t tiles_c = (t2d.c_out + 15) / 16;
        const int64_t tiles_r = (t2d.r_out + 15) / 16;
        const int64_t total_tiles = t2d.batch * tiles_c * tiles_r;
        int64_t blocks = total_tiles;
        if (blocks > 65535LL * 64) blocks = 65535LL * 64;
        const dim3 block(16u, 16u, 1u);
        if (unit)
            remap_t2d<true><<<unsigned(blocks), block, 0, stream>>>(
                in_p, out_p, t2d, tiles_c, tiles_r, total_tiles, sr, si);
        else
            remap_t2d<false><<<unsigned(blocks), block, 0, stream>>>(
                in_p, out_p, t2d, tiles_c, tiles_r, total_tiles, sr, si);
        return;
    }
    const int threads = 256;
    int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 65535LL * 64) blocks = 65535LL * 64;
    bool u32 = false;
    const FastDiv32Triple fd = make_fast_div_triple(sh, total, u32);
    if (unit) {
        if (u32) remap<true, true><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
        else     remap<true, false><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
    } else {
        if (u32) remap<false, true><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
        else     remap<false, false><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, total, sr, si);
    }
}

void launch_remap_phase(const void* in, void* out, const RemapShape& sh, double sr, double si,
                        const double* kvecs, int64_t k_stride,
                        double inv0, double inv1, double inv2,
                        const int32_t* pm0, const int32_t* pm1, const int32_t* pm2,
                        cudaStream_t stream) {
    int64_t vol = 1, ax_sum = 0;
    for (int a = 0; a < sh.d; ++a) {
        vol *= sh.out_ext[a];
        ax_sum += sh.out_ext[a];
    }
    const int64_t total = sh.batch * vol;
    if (total == 0) return;
    const int threads = 256;
    PhaseArgs pa{};
    pa.pm[0] = pm0; pa.pm[1] = pm1; pa.pm[2] = pm2;
    pa.inv_n[0] = inv0; pa.inv_n[1] = inv1; pa.inv_n[2] = inv2;
    pa.k_stride = k_stride;
    pa.k_u32 = (k_stride >= 1 && k_stride <= 0x7fffffffLL);
    pa.k_fd = pa.k_u32 ? make_fast_div32(static_cast<uint32_t>(k_stride)) : make_fast_div32(1u);
    const bool unit = (sr == 1.0 && si == 0.0);
    const auto* in_p = static_cast<const cuDoubleComplex*>(in);
    auto* out_p = static_cast<cuDoubleComplex*>(out);
    const int64_t n_k = (k_stride >= 1) ? (sh.batch / k_stride) : 0;
    const int64_t per_k = (k_stride >= 1) ? (k_stride * vol) : 0;
    if (ax_sum <= 1024 && k_stride >= 1 && (sh.batch % k_stride) == 0 &&
        n_k >= 1 && n_k <= 65535LL && per_k >= 256) {
        int64_t bx = (per_k + threads - 1) / threads;
        if (bx > 65535LL) bx = 65535LL;
        bool u32 = false;
        const FastDiv32Triple fd = make_fast_div_triple(sh, per_k, u32);
        const dim3 grid(unsigned(bx), unsigned(n_k), 1u);
        if (unit) {
            if (u32) remap_phase_sep<true, true><<<grid, threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, per_k, sr, si);
            else     remap_phase_sep<true, false><<<grid, threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, per_k, sr, si);
        } else {
            if (u32) remap_phase_sep<false, true><<<grid, threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, per_k, sr, si);
            else     remap_phase_sep<false, false><<<grid, threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, per_k, sr, si);
        }
        return;
    }
    int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 65535LL * 64) blocks = 65535LL * 64;
    bool u32 = false;
    const FastDiv32Triple fd = make_fast_div_triple(sh, total, u32);
    if (unit) {
        if (u32) remap_phase<true, true><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, total, sr, si);
        else     remap_phase<true, false><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, total, sr, si);
    } else {
        if (u32) remap_phase<false, true><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, total, sr, si);
        else     remap_phase<false, false><<<unsigned(blocks), threads, 0, stream>>>(in_p, out_p, sh, fd, pa, kvecs, total, sr, si);
    }
}

}  // namespace lorrax_ffi::fourier_plan
