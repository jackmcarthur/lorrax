// kbox_rspace_kernel.h -- DEVICE SOURCE, run-time compiled by the leg's RTC (common/rtc_build.h);
// the host compiler never sees it.  CMake embeds it as text (kbox_rspace_src.h.in) beside the
// k-box stage's text (cufft/kbox_stage_src.h.in), which hipRTC reads as the named header
// "kbox_stage.cuh".  CUDA/HIP common subset: no vendor header or intrinsic here; the stage
// spells the leg's O(N log N) mixed-radix line transform under hipRTC.
//
// Modes 9 & 11 of docs/architecture/kconv.md on the k-box stage:
//   LRX_MODE 9   Y[k, x A, y B] = scale * ifftn_k( (U_k W~[row(k)] Ur_k^dagger)[x A, y B] )
//   LRX_MODE 11  acc[o, k, x, y] += alpha[o] * sum_ab conj(si Gc'_ab) (si Gv'_ab)  (+ c.c.)
//                with:
//                  - LRX_ACC_F64: float64 acc & alpha when LRX_COMPLETE == 1 (2x less HBM traffic)
//                  - LRX_M11F: fused single-arm tile with orbit_pair order, spin fast-paths, and
//                    write-only overwrite support across ALL NS in {1, 2, 4}
//                  - LRX_M11Q: universal q-row store (forward FFT + qsel gather, no full-k acc)
//                    across ALL NS in {1, 2, 4} on both single and split arms!
//                  - LRX_VTX: na x nb four-current vertex channels with per-k sgn_c.
//
// Compile-time constants (keyed options): LRX_MODE, LRX_ARM, LRX_NX, LRX_NY, LRX_NZ, LRX_NS,
// LRX_NSR, LRX_TR, LRX_NT, LRX_NT2, LRX_MINB, LRX_QMINB, LRX_BANK_XOR, LRX_M11F_SMEM_SPIN,
// LRX_M11F_ZERO_STATIC_LDS, LRX_TRY, LRX_QTP, LRX_LIVE, LRX_COMPLETE, LRX_VTX, LRX_ACC_F64,
// LRX_M11F, LRX_M11Q.

#include "kbox_stage.cuh"

struct alignas(16) lrx_c2 { double x, y; };
#ifndef LRX_ARM
#define LRX_ARM 0
#endif
#ifndef LRX_NT2
#define LRX_NT2 LRX_NT
#endif
#ifndef LRX_MINB
#define LRX_MINB 1
#endif
#ifndef LRX_MINW
#define LRX_MINW 1
#endif
#if LRX_KBOX_DIRECT_DFT
constexpr bool kPlaneTileMajor = false;
#else
constexpr bool kPlaneTileMajor = true;
#endif
#ifndef LRX_QMINB
#define LRX_QMINB 1
#endif
#ifndef LRX_BANK_XOR
#define LRX_BANK_XOR 0
#endif
#ifndef LRX_M11F_SMEM_SPIN
#define LRX_M11F_SMEM_SPIN 0
#endif
#ifndef LRX_M11F_ZERO_STATIC_LDS
#define LRX_M11F_ZERO_STATIC_LDS 0
#endif
#ifndef LRX_NSR
#define LRX_NSR LRX_NS
#endif
#ifndef LRX_COMPLETE
#define LRX_COMPLETE 0
#endif
#ifndef LRX_VTX
#define LRX_VTX 0
#endif
#ifndef LRX_ACC_F64
#define LRX_ACC_F64 0
#endif
#ifndef LRX_M11F
#define LRX_M11F 0
#endif
#ifndef LRX_M11Q
#define LRX_M11Q 0
#endif
#ifndef LRX_QTP
#define LRX_QTP 1
#endif

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NS = LRX_NS, NR = LRX_NSR, SS = NS * NR, TRC = LRX_TR;
constexpr int BANK_XOR = LRX_BANK_XOR;
using KG = lrx_kbox::Geo<NX, NY, NZ>;
constexpr int NK = KG::NK;
constexpr int RS = BANK_XOR ? NK : KG::RS;
static_assert(!BANK_XOR || (NK % 8 == 0), "kbox_rspace BANK_XOR requires NK a multiple of 8");

__device__ __forceinline__ int lrx_rbank_idx(int j, int k) {
    if constexpr (BANK_XOR) return j * RS + (k ^ (j & 7));
    else                    return j * RS + KG::at(k);
}

__device__ __forceinline__ int lrx_smem_atomic_add(int* p, int v) {
#if (defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)) || defined(__CUDA_ARCH__)
    return atomicAdd(p, v);
#else
    const int old = *p;
    *p = old + v;
    return old;
#endif
}

// The host's UnfoldTab (kbox_rspace_ffi.cc), merged endpoints ml = mx*NS, nl = my*NR.
struct UnfoldTab {
    const int *row, *trs, *lsrc, *rsrc;
    const double *mph, *nph, *spin, *spin_r;   // spin_r: the right action (mode 11: spin itself)
    long long ml, nl;
    int conj_trs;                              // 0 partner tile, 1 conjugate the product, 2 conj(G)
};

__device__ __forceinline__ lrx_c2 lrx_mulf(lrx_c2 a, lrx_c2 b) {
    return lrx_c2{fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x)};
}
__device__ __forceinline__ void lrx_cmac(lrx_c2& v, lrx_c2 a, lrx_c2 b) {
    v.x = fma(a.x, b.x, v.x); v.x = fma(-a.y, b.y, v.x);
    v.y = fma(a.x, b.y, v.y); v.y = fma(a.y, b.x, v.y);
}
__device__ __forceinline__ void lrx_cmac_conj(lrx_c2& v, lrx_c2 a, lrx_c2 b) {
    v.x = fma(a.x, b.x, v.x); v.x = fma(a.y, b.y, v.x);
    v.y = fma(a.y, b.x, v.y); v.y = fma(-a.x, b.y, v.y);
}
__device__ __forceinline__ lrx_c2 lrx_phase(lrx_c2 z, int code) {
    if (code == 1) return lrx_c2{-z.y, z.x};
    if (code == 2) return lrx_c2{-z.x, -z.y};
    if (code == 3) return lrx_c2{z.y, -z.x};
    return z;
}

// Row a of U g Ur^dagger.
template <int SL, int SR>
__device__ __forceinline__ void lrx_spin_row(const lrx_c2 (&u)[SL][SL], const lrx_c2 (&ur)[SR][SR],
                                             const lrx_c2 (&g)[SL][SR], int a, lrx_c2 (&out)[SR]) {
    lrx_c2 left[SR];
#pragma unroll
    for (int d = 0; d < SR; ++d) {
        lrx_c2 v{0.0, 0.0};
#pragma unroll
        for (int c = 0; c < SL; ++c) lrx_cmac(v, u[a][c], g[c][d]);
        left[d] = v;
    }
#pragma unroll
    for (int b = 0; b < SR; ++b) {
        lrx_c2 v{0.0, 0.0};
#pragma unroll
        for (int d = 0; d < SR; ++d) lrx_cmac_conj(v, left[d], ur[b][d]);
        out[b] = v;
    }
}

// U g U^dagger with identity / diagonal / anti-diagonal fast-paths.
template <int SL>
__device__ __forceinline__ void lrx_spin_apply_same(const lrx_c2 (&u)[SL][SL],
                                                    const lrx_c2 (&g)[SL][SL],
                                                    lrx_c2 (&out)[SL][SL]) {
    if constexpr (SL == 1) {
        const lrx_c2 u0 = u[0][0];
        if (u0.y == 0.0 && (u0.x == 1.0 || u0.x == -1.0)) {
            out[0][0] = g[0][0];
            return;
        }
        const double s = fma(u0.x, u0.x, u0.y * u0.y);
        out[0][0] = lrx_c2{g[0][0].x * s, g[0][0].y * s};
    } else if constexpr (SL == 2) {
        const lrx_c2 u00 = u[0][0], u01 = u[0][1], u10 = u[1][0], u11 = u[1][1];
        if (u01.x == 0.0 && u01.y == 0.0 && u10.x == 0.0 && u10.y == 0.0) {
            if (u00.y == 0.0 && u11.y == 0.0 &&
                ((u00.x == 1.0 && u11.x == 1.0) || (u00.x == -1.0 && u11.x == -1.0))) {
                out[0][0] = g[0][0]; out[0][1] = g[0][1];
                out[1][0] = g[1][0]; out[1][1] = g[1][1];
                return;
            }
            const double s00 = fma(u00.x, u00.x, u00.y * u00.y);
            const double s11 = fma(u11.x, u11.x, u11.y * u11.y);
            const lrx_c2 p01{fma(u00.x, u11.x, u00.y * u11.y), fma(u00.y, u11.x, -(u00.x * u11.y))};
            const lrx_c2 p10{p01.x, -p01.y};
            out[0][0] = lrx_c2{g[0][0].x * s00, g[0][0].y * s00};
            out[1][1] = lrx_c2{g[1][1].x * s11, g[1][1].y * s11};
            out[0][1] = lrx_mulf(p01, g[0][1]);
            out[1][0] = lrx_mulf(p10, g[1][0]);
            return;
        }
        if (u00.x == 0.0 && u00.y == 0.0 && u11.x == 0.0 && u11.y == 0.0) {
            const double s01 = fma(u01.x, u01.x, u01.y * u01.y);
            const double s10 = fma(u10.x, u10.x, u10.y * u10.y);
            const lrx_c2 p01{fma(u01.x, u10.x, u01.y * u10.y), fma(u01.y, u10.x, -(u01.x * u10.y))};
            const lrx_c2 p10{p01.x, -p01.y};
            out[0][0] = lrx_c2{g[1][1].x * s01, g[1][1].y * s01};
            out[1][1] = lrx_c2{g[0][0].x * s10, g[0][0].y * s10};
            out[0][1] = lrx_mulf(p01, g[1][0]);
            out[1][0] = lrx_mulf(p10, g[0][1]);
            return;
        }
#pragma unroll
        for (int a = 0; a < SL; ++a) lrx_spin_row<SL, SL>(u, u, g, a, out[a]);
    } else {
        bool diag = true;
#pragma unroll
        for (int a = 0; a < SL; ++a)
#pragma unroll
            for (int b = 0; b < SL; ++b)
                if (a != b && (u[a][b].x != 0.0 || u[a][b].y != 0.0)) diag = false;
        if (diag) {
            bool pm_id = (u[0][0].y == 0.0 && (u[0][0].x == 1.0 || u[0][0].x == -1.0));
            if (pm_id) {
                const double s0 = u[0][0].x;
#pragma unroll
                for (int a = 1; a < SL; ++a)
                    if (u[a][a].x != s0 || u[a][a].y != 0.0) pm_id = false;
            }
            if (pm_id) {
#pragma unroll
                for (int a = 0; a < SL; ++a)
#pragma unroll
                    for (int b = 0; b < SL; ++b) out[a][b] = g[a][b];
                return;
            }
#pragma unroll
            for (int a = 0; a < SL; ++a) {
                const lrx_c2 ua = u[a][a];
#pragma unroll
                for (int b = 0; b < SL; ++b) {
                    const lrx_c2 ub = u[b][b];
                    const lrx_c2 pab{fma(ua.x, ub.x, ua.y * ub.y), fma(ua.y, ub.x, -(ua.x * ub.y))};
                    out[a][b] = lrx_mulf(pab, g[a][b]);
                }
            }
            return;
        }
#pragma unroll
        for (int a = 0; a < SL; ++a) lrx_spin_row<SL, SL>(u, u, g, a, out[a]);
    }
}

// The typed unfold of one (k, x, y) pair and (optionally) both spin actions (aligned load_ns + hoisted nph).
template <int SL, int SR, bool LoadR = true>
__device__ __forceinline__ void lrx_unfold_pair(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt,
                                                const UnfoldTab& t, int k, long long xx, long long yy,
                                                lrx_c2 (&g)[SL][SR], lrx_c2 (&u)[SL][SL], lrx_c2 (&ur)[SR][SR]) {
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t.spin);
    const bool anti = t.trs[k] != 0, conj_row = anti && t.conj_trs == 1, conj_src = anti && t.conj_trs == 2;
    const lrx_c2* src = ((anti && t.conj_trs == 0) ? gt : gp) + static_cast<long long>(t.row[k]) * t.ml * t.nl;
    int ls[SL], rs[SR];
    lrx_kbox::load_ns<SL>(t.lsrc + static_cast<long long>(k) * t.ml + xx * SL, ls);
    lrx_kbox::load_ns<SR>(t.rsrc + static_cast<long long>(k) * t.nl + yy * SR, rs);
    lrx_c2 nph_v[SR];
    const long long rbase = static_cast<long long>(k) * t.nl + yy * SR;
#pragma unroll
    for (int d = 0; d < SR; ++d) nph_v[d] = nph[rbase + d];
    const long long lbase = static_cast<long long>(k) * t.ml + xx * SL;
#pragma unroll
    for (int c = 0; c < SL; ++c) {
        const lrx_c2 mp = mph[lbase + c];
#pragma unroll
        for (int d = 0; d < SR; ++d) {
            lrx_c2 v{0.0, 0.0};
            if (ls[c] >= 0 && rs[d] >= 0) {
                lrx_c2 sv = src[static_cast<long long>(ls[c]) * t.nl + rs[d]];
                if (conj_src) sv.y = -sv.y;
                v = lrx_mulf(lrx_mulf(mp, sv), nph_v[d]);
                if (conj_row) v.y = -v.y;
            }
            g[c][d] = v;
        }
    }
#pragma unroll
    for (int a = 0; a < SL; ++a)
#pragma unroll
        for (int b = 0; b < SL; ++b) u[a][b] = spin[(static_cast<long long>(k) * SL + a) * SL + b];
    if constexpr (LoadR) {
        const lrx_c2* __restrict__ spin_r = reinterpret_cast<const lrx_c2*>(t.spin_r ? t.spin_r : t.spin);
#pragma unroll
        for (int a = 0; a < SR; ++a)
#pragma unroll
            for (int b = 0; b < SR; ++b) ur[a][b] = spin_r[(static_cast<long long>(k) * SR + a) * SR + b];
    } else {
        (void)ur;
    }
}

#if LRX_ARM == 2
#ifndef LRX_TRY
#error "the three-pass split arm needs LRX_TRY (the y pass's tile columns)"
#endif
__device__ __forceinline__ void lrx_ypass(lrx_c2* sm, lrx_c2* y, long long ncols) {
    using lrx_kbox::fft_direction;
    const long long mc = static_cast<long long>(NZ) * ncols;
    lrx_kbox::plane_pass<NX, NY, 1, 0, fft_direction::inverse, LRX_TRY>(sm, mc, lrx_kbox::Plain<lrx_c2>{y, mc},
                                                                       lrx_kbox::Plain<lrx_c2>{y, mc});
}
#endif

#if LRX_MODE == 9
// ---- mode 9: the wedge load, the inverse transform, the k-leading store -----------------------
// Dependent <SL, SR> dispatch so C++17 two-phase lookup discards lrx_spin_apply_same when SL != SR.
template <int SL, int SR, class View>
__device__ __forceinline__ void lrx_wedge_apply_spin(const lrx_c2 (&u)[SL][SL], const lrx_c2 (&ur)[SR][SR],
                                                     const lrx_c2 (&g)[SL][SR], bool same_spin,
                                                     const View& view, int k, int j) {
    constexpr int S2 = SL * SR;
    if constexpr (SL == SR) {
        if (same_spin) {
            lrx_c2 out[SL][SL];
            lrx_spin_apply_same<SL>(u, g, out);
#pragma unroll
            for (int a = 0; a < SL; ++a)
#pragma unroll
                for (int b = 0; b < SL; ++b) view(k, j * S2 + a * SL + b) = out[a][b];
            return;
        }
    } else {
        (void)same_spin;
    }
#pragma unroll
    for (int a = 0; a < SL; ++a) {
        lrx_c2 out[SR];
        lrx_spin_row<SL, SR>(u, ur, g, a, out);
#pragma unroll
        for (int b = 0; b < SR; ++b) view(k, j * S2 + a * SR + b) = out[b];
    }
}

struct WedgeLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab* t;
    long long my;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long ncols) const {
        const long long pairs = ncols / SS;
        const int groups = width / SS;
#pragma unroll 1
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, j = i % groups;
            const long long pr = col0 / SS + j;
            if (pr < pairs) {
                const long long xx = pr / my, yy = pr - xx * my;
                lrx_c2 g[NS][NR], u[NS][NS], ur[NR][NR];
                lrx_unfold_pair<NS, NR>(gp, gt, *t, k, xx, yy, g, u, ur);
                lrx_wedge_apply_spin<NS, NR>(u, ur, g, t->spin_r == nullptr, view, k, j);
            } else {
#pragma unroll
                for (int e = 0; e < SS; ++e) view(k, j * SS + e) = lrx_c2{0.0, 0.0};
            }
        }
    }
};

struct WedgeStore {
    lrx_c2* y;
    const UnfoldTab* t;
    long long my;
    double scale;
    __device__ void put(int k, long long c, lrx_c2 v) const {
        const long long pr = c / SS, xx = pr / my, yy = pr - xx * my;
        const int a = static_cast<int>((c % SS) / NR), b = static_cast<int>(c % NR);
        y[(static_cast<long long>(k) * t->ml + xx * NS + a) * t->nl + yy * NR + b] = lrx_c2{v.x * scale, v.y * scale};
    }
};

struct WedgeScale {
    double scale;
    __device__ lrx_c2 operator()(int, long long, lrx_c2 v) const { return lrx_c2{v.x * scale, v.y * scale}; }
};

#if LRX_ARM == 0
extern "C" __global__ void __launch_bounds__(LRX_NT)
lrx_kbox_m9(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, lrx_c2* __restrict__ y, UnfoldTab t,
            double scale, const int* __restrict__ live) {
    extern __shared__ lrx_c2 sm[];
    const long long my = t.nl / NR, ncols = (t.ml / NS) * my * SS;
    const WedgeLoad ld{gp, gt, &t, my};
    const WedgeStore st{y, &t, my, scale};
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(live, my * SS, 0, true);
    const long long ce = lv.e(ncols);
    using lrx_kbox::fft_direction;
    for (long long c0 = lv.b() + static_cast<long long>(blockIdx.x) * TRC; c0 < ce;
         c0 += static_cast<long long>(gridDim.x) * TRC) {
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, c0, ce, ld);
        lrx_kbox::transform3<NX, NY, NZ, TRC, 0, fft_direction::inverse>(sm);
        lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, c0, ce, st);
    }
    lrx_kbox::zero_dead<NK, lrx_c2>(ncols, lv, st);
}
#else
#if LRX_ARM == 1
extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINW)
lrx_kbox_m9_plane(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, lrx_c2* __restrict__ y,
                  UnfoldTab t, double scale, const int* __restrict__ live) {
    (void)scale;
    extern __shared__ lrx_c2 sm[];
    const long long my = t.nl / NR, ncols = (t.ml / NS) * my * SS;
    using lrx_kbox::fft_direction;
    lrx_kbox::plane_pass<NX, NY, NZ, 0, fft_direction::inverse, TRC>(
        sm, ncols, WedgeLoad{gp, gt, &t, my}, WedgeStore{y, &t, my, 1.0}, lrx_kbox::Live::rows(live, my * SS, 0, false));
}
#else
extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINW)
lrx_kbox_m9_plane(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, lrx_c2* __restrict__ y,
                  UnfoldTab t, double scale, const int* __restrict__ live) {
    (void)scale;
    extern __shared__ lrx_c2 sm[];
    const long long my = t.nl / NR, ncols = (t.ml / NS) * my * SS;
    using lrx_kbox::fft_direction;
    lrx_kbox::plane_pass<NX * NY, NZ, 1, 0, fft_direction::inverse, TRC>(
        sm, ncols, WedgeLoad{gp, gt, &t, my}, WedgeStore{y, &t, my, 1.0}, lrx_kbox::Live::rows(live, my * SS, 0, false));
}
extern "C" __global__ void __launch_bounds__(LRX_NT)
lrx_kbox_m9_ypass(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, lrx_c2* __restrict__ y,
                  UnfoldTab t, double scale, const int* __restrict__ live) {
    (void)gp; (void)gt; (void)scale; (void)live;
    extern __shared__ lrx_c2 sm[];
    lrx_ypass(sm, y, (t.ml / NS) * (t.nl / NR) * SS);
}
#endif
extern "C" __global__ void __launch_bounds__(LRX_NT2)
lrx_kbox_m9_pencil(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, lrx_c2* __restrict__ y,
                   UnfoldTab t, double scale, const int* __restrict__ live) {
    (void)gp; (void)gt;
    const long long my = t.nl / NR, ncols = (t.ml / NS) * my * SS;
    using lrx_kbox::fft_direction;
    lrx_kbox::pencil_pass<NX, NY, NZ, 0, false, fft_direction::inverse>(
        y, ncols, WedgeScale{scale}, lrx_kbox::Live::rows(live, my * SS, 0, true));
}
#endif

#elif LRX_MODE == 11
// ---- mode 11: the Green pair's load, inverse transform, trace into acc (C128 or F64) / m11q ----
static_assert(NR == NS, "mode 11 loads Greens: one spin width");
static_assert(!LRX_ACC_F64 || (LRX_COMPLETE && !LRX_VTX), "float64 acc requires complete=1 and non-vertex mode");
constexpr int GRP = 2 * SS;                    // columns per pair
static_assert(LRX_ARM != 0 || TRC % GRP == 0, "single-arm tiles hold whole pairs");

#if LRX_ACC_F64
using lrx_acc_t = double;
#else
using lrx_acc_t = lrx_c2;
#endif

struct ChiArgs {                               // the host's ChiArgs (kbox_rspace_ffi.cc), field for field
    const lrx_c2 *gv, *gvt, *gc, *gct;         // parent Greens and partners (unread for conj_trs 2)
    lrx_acc_t* acc;                            // (n_ch * n_out, nk, mx, my) C128 or F64 (or m11q qout C128)
    const lrx_acc_t* alpha;                    // (n_out,) C128 or F64
    lrx_c2* y;                                 // split arm intermediate (nk, npairs * GRP) or m11q qout
    long long p0, npairs, pairs, my;           // this launch's pairs [p0, p0 + npairs) of pairs
    int n_out;
    double si;                                 // inverse transform scale
    unsigned long long vperm_l, vphase_l, vperm_r, vphase_r;
    int vna, vnb, vch0;
    const double* sgn_c;                       // LRX_VTX: (nk) real +-1 on Gc; null: none
    const int* live;                           // window rows [live[0], live[1]); null: all
    int overwrite;                             // 1: write from zero (no read of acc), zero dead pairs
    const int* qsel;                           // LRX_M11Q: (nsel,) selected q rows
    int nsel;                                  // LRX_M11Q: number of selected q rows
    double sf;                                 // LRX_M11Q: forward transform scale
    lrx_c2* qbuf;                              // LRX_M11Q split arm: (nk, npairs) R-space buffer
};

struct ChiLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const ChiArgs* a;
    const UnfoldTab* t;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long ncols) const {
#if LRX_ARM == 0
        if constexpr (TRC % GRP == 0) {
            // Merge op=0 (Gv) and op=1 (Gc) per thread on single arm: halves unfold table loads,
            // drops dead spin_r load, and skips dead vm==0 pairs (with hoisted trs/row loads).
            const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t->mph);
            const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t->nph);
            const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t->spin);
            const int np = width / GRP;
#pragma unroll 1
            for (int i = threadIdx.x; i < (k1 - k0) * np; i += blockDim.x) {
                const int k = k0 + i / np, jp = i % np;
                const long long c0 = col0 + static_cast<long long>(jp) * GRP;
                if (c0 >= ncols) {
#pragma unroll
                    for (int e = 0; e < GRP; ++e) view(k, jp * GRP + e) = lrx_c2{0.0, 0.0};
                    continue;
                }
                const long long pr = a->p0 + c0 / GRP;
                const long long xx = pr / a->my, yy = pr - xx * a->my;
                const int trs_k = t->trs[k];
                const int row_k = t->row[k];
                int ls[NS], rs[NS];
                lrx_kbox::load_ns<NS>(t->lsrc + static_cast<long long>(k) * t->ml + xx * NS, ls);
                lrx_kbox::load_ns<NS>(t->rsrc + static_cast<long long>(k) * t->nl + yy * NS, rs);
                unsigned vm = 0u;
#pragma unroll
                for (int c = 0; c < NS; ++c)
#pragma unroll
                    for (int d = 0; d < NS; ++d)
                        if (ls[c] >= 0 && rs[d] >= 0) vm |= 1u << (c * NS + d);
                if (vm == 0u) {
#pragma unroll
                    for (int e = 0; e < GRP; ++e) view(k, jp * GRP + e) = lrx_c2{0.0, 0.0};
                    continue;
                }
                const bool anti = trs_k != 0;
                const bool conj_row = anti && t->conj_trs == 1;
                const bool conj_src = anti && t->conj_trs == 2;
                const long long roff = static_cast<long long>(row_k) * t->ml * t->nl;
                lrx_c2 mp_v[NS], nph_v[NS], uu[NS][NS];
                const long long lbase = static_cast<long long>(k) * t->ml + xx * NS;
                const long long rbase = static_cast<long long>(k) * t->nl + yy * NS;
#pragma unroll
                for (int c = 0; c < NS; ++c) mp_v[c] = mph[lbase + c];
#pragma unroll
                for (int d = 0; d < NS; ++d) nph_v[d] = nph[rbase + d];
#pragma unroll
                for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                    for (int bb = 0; bb < NS; ++bb)
                        uu[aa][bb] = spin[(static_cast<long long>(k) * NS + aa) * NS + bb];
#pragma unroll
                for (int op = 0; op < 2; ++op) {
                    const lrx_c2* base = op ? ((anti && t->conj_trs == 0) ? a->gct : a->gc)
                                            : ((anti && t->conj_trs == 0) ? a->gvt : a->gv);
                    const lrx_c2* src = base + roff;
                    lrx_c2 g[NS][NS], out[NS][NS];
#pragma unroll
                    for (int c = 0; c < NS; ++c) {
#pragma unroll
                        for (int d = 0; d < NS; ++d) {
                            lrx_c2 v{0.0, 0.0};
                            if (vm & (1u << (c * NS + d))) {
                                lrx_c2 sv = src[static_cast<long long>(ls[c]) * t->nl + rs[d]];
                                if (conj_src) sv.y = -sv.y;
                                v = lrx_mulf(lrx_mulf(mp_v[c], sv), nph_v[d]);
                                if (conj_row) v.y = -v.y;
                            }
                            g[c][d] = v;
                        }
                    }
                    lrx_spin_apply_same<NS>(uu, g, out);
#if LRX_VTX
                    const double sg = (op && a->sgn_c) ? a->sgn_c[k] : 1.0;
#endif
#pragma unroll
                    for (int r = 0; r < NS; ++r)
#pragma unroll
                        for (int b = 0; b < NS; ++b) {
#if LRX_VTX
                            out[r][b].x *= sg; out[r][b].y *= sg;
#endif
                            view(k, jp * GRP + op * SS + r * NS + b) = out[r][b];
                        }
                }
            }
        } else {
            // Single-operand fallback when TRC is a multiple of SS but not GRP (e.g. 12^3 ns=4).
            const int groups = width / SS;
#pragma unroll 1
            for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
                const int k = k0 + i / groups, j = i % groups;
                const long long c0 = col0 + static_cast<long long>(j) * SS;
                const long long pr = a->p0 + c0 / GRP;
                const int op = static_cast<int>((c0 % GRP) / SS);
                if (c0 < ncols) {
                    const long long xx = pr / a->my, yy = pr - xx * a->my;
                    lrx_c2 g[NS][NS], u[NS][NS], ur[NS][NS], out[NS][NS];
                    lrx_unfold_pair<NS, NS, false>(op ? a->gc : a->gv, op ? a->gct : a->gvt, *t, k, xx, yy, g, u, ur);
                    lrx_spin_apply_same<NS>(u, g, out);
#if LRX_VTX
                    const double sg = (op && a->sgn_c) ? a->sgn_c[k] : 1.0;
#endif
#pragma unroll
                    for (int r = 0; r < NS; ++r)
#pragma unroll
                        for (int b = 0; b < NS; ++b) {
#if LRX_VTX
                            out[r][b].x *= sg; out[r][b].y *= sg;
#endif
                            view(k, j * SS + r * NS + b) = out[r][b];
                        }
                } else {
#pragma unroll
                    for (int e = 0; e < SS; ++e) view(k, j * SS + e) = lrx_c2{0.0, 0.0};
                }
            }
        }
#else
        // Split arm (LRX_ARM >= 1): unmerge op=0 (Gv/Gvt) and op=1 (Gc/Gct) onto adjacent lanes
        // (groups = width / SS) to double active gather threads (432 -> 864 on 1024-thread 12^3),
        // halve wave64 k-divergence (22 -> 11), cut serial gather latency chain 4 -> 2, and hoist
        // trs[k]/row[k] loads above the vm==0 skip to overlap with lsrc/rsrc fetches.
        const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t->mph);
        const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t->nph);
        const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t->spin);
        const long long ml_nl = t->ml * t->nl;
        const int groups = width / SS;
        constexpr bool kEvenGrp = (TRC % GRP == 0);
        const long long col0_grp = col0 / GRP;
#pragma unroll 1
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, g = i % groups;
            const long long c0 = col0 + static_cast<long long>(g) * SS;
            if (c0 >= ncols) {
#pragma unroll
                for (int e = 0; e < SS; ++e) view(k, g * SS + e) = lrx_c2{0.0, 0.0};
                continue;
            }
            const long long pr = kEvenGrp ? (a->p0 + col0_grp + (g >> 1)) : (a->p0 + c0 / GRP);
            const int op = kEvenGrp ? (g & 1) : static_cast<int>((c0 % GRP) / SS);
            const long long xx = pr / a->my, yy = pr - xx * a->my;
            const int trs_k = t->trs[k];
            const int row_k = t->row[k];
            int ls[NS], rs[NS];
            lrx_kbox::load_ns<NS>(t->lsrc + static_cast<long long>(k) * t->ml + xx * NS, ls);
            lrx_kbox::load_ns<NS>(t->rsrc + static_cast<long long>(k) * t->nl + yy * NS, rs);
            unsigned vm = 0u;
#pragma unroll
            for (int c = 0; c < NS; ++c)
#pragma unroll
                for (int d = 0; d < NS; ++d)
                    if (ls[c] >= 0 && rs[d] >= 0) vm |= 1u << (c * NS + d);
            if (vm == 0u) {
#pragma unroll
                for (int e = 0; e < SS; ++e) view(k, g * SS + e) = lrx_c2{0.0, 0.0};
                continue;
            }
            const bool anti = trs_k != 0;
            const bool conj_row = anti && t->conj_trs == 1;
            const bool conj_src = anti && t->conj_trs == 2;
            const long long roff = static_cast<long long>(row_k) * ml_nl;
            const lrx_c2* base = op ? ((anti && t->conj_trs == 0) ? a->gct : a->gc)
                                    : ((anti && t->conj_trs == 0) ? a->gvt : a->gv);
            const lrx_c2* src = base + roff;
            lrx_c2 mp_v[NS], nph_v[NS], uu[NS][NS];
            const long long lbase = static_cast<long long>(k) * t->ml + xx * NS;
            const long long rbase = static_cast<long long>(k) * t->nl + yy * NS;
#pragma unroll
            for (int c = 0; c < NS; ++c) mp_v[c] = mph[lbase + c];
#pragma unroll
            for (int d = 0; d < NS; ++d) nph_v[d] = nph[rbase + d];
#pragma unroll
            for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                for (int bb = 0; bb < NS; ++bb)
                    uu[aa][bb] = spin[(static_cast<long long>(k) * NS + aa) * NS + bb];
            lrx_c2 gmat[NS][NS], out[NS][NS];
#pragma unroll
            for (int c = 0; c < NS; ++c) {
#pragma unroll
                for (int d = 0; d < NS; ++d) {
                    lrx_c2 v{0.0, 0.0};
                    if (vm & (1u << (c * NS + d))) {
                        lrx_c2 sv = src[static_cast<long long>(ls[c]) * t->nl + rs[d]];
                        if (conj_src) sv.y = -sv.y;
                        v = lrx_mulf(lrx_mulf(mp_v[c], sv), nph_v[d]);
                        if (conj_row) v.y = -v.y;
                    }
                    gmat[c][d] = v;
                }
            }
            lrx_spin_apply_same<NS>(uu, gmat, out);
#if LRX_VTX
            const double sg = (op && a->sgn_c) ? a->sgn_c[k] : 1.0;
#endif
#pragma unroll
            for (int r = 0; r < NS; ++r)
#pragma unroll
                for (int b = 0; b < NS; ++b) {
#if LRX_VTX
                    out[r][b].x *= sg; out[r][b].y *= sg;
#endif
                    view(k, g * SS + r * NS + b) = out[r][b];
                }
        }
#endif
    }
};

// The pair's R-space value from its GRP transformed values g(q) (q < SS: Gv, else Gc).
template <class Get>
__device__ __forceinline__ lrx_c2 lrx_chi_value(const Get& g, double si) {
    lrx_c2 v{0.0, 0.0};
#pragma unroll
    for (int q = 0; q < SS; ++q) {
        const lrx_c2 gv = g(q), gc = g(SS + q);
        const lrx_c2 a{gc.x * si, -(gc.y * si)};
        const lrx_c2 b{gv.x * si, gv.y * si};
        lrx_cmac(v, a, b);
    }
#if LRX_COMPLETE
    v = lrx_c2{v.x + v.x, 0.0};                // v + conj(v) = 2 * Re(v): exact real contour
#endif
    return v;
}

// Multiply scalar alpha[o] * chi_value v into complex w (supports both C128 and F64 alpha).
__device__ __forceinline__ lrx_c2 lrx_alpha_mul_c2(lrx_acc_t al, lrx_c2 v) {
#if LRX_ACC_F64
    return lrx_c2{al * v.x, al * v.y};
#else
    lrx_c2 w{0.0, 0.0};
    lrx_cmac(w, al, v);
    return w;
#endif
}

// acc[o, k, pair] += alpha[o] * v (or = alpha[o] * v when overwrite), C128 or F64.
__device__ __forceinline__ void lrx_chi_acc(const ChiArgs& a, int k, long long pr, lrx_c2 v) {
    for (int o = 0; o < a.n_out; ++o) {
        lrx_acc_t* e = a.acc + (static_cast<long long>(o) * NK + k) * a.pairs + pr;
#if LRX_ACC_F64
        const double w = a.overwrite ? 0.0 : *e;
        *e = fma(a.alpha[o], v.x, w);
#else
        lrx_c2 w = a.overwrite ? lrx_c2{0.0, 0.0} : *e;
        lrx_cmac(w, a.alpha[o], v);
        *e = w;
#endif
    }
}

#if LRX_VTX
template <class Get>
__device__ __forceinline__ lrx_c2 lrx_chi_vertex(const Get& g, const ChiArgs& a, int ch) {
    const int i = ch / a.vnb, j = ch - (ch / a.vnb) * a.vnb;
    lrx_c2 v{0.0, 0.0};
#pragma unroll
    for (int p = 0; p < NS; ++p) {
        const int pa = static_cast<int>((a.vperm_l >> (16 * i + 4 * p)) & 15);
        const int ca = static_cast<int>((a.vphase_l >> (8 * i + 2 * p)) & 3);
#pragma unroll
        for (int r = 0; r < NS; ++r) {
            const int pb = static_cast<int>((a.vperm_r >> (16 * j + 4 * r)) & 15);
            const int cb = static_cast<int>((a.vphase_r >> (8 * j + 2 * r)) & 3);
            const lrx_c2 gv = g(p * NS + r), gc = g(SS + pa * NS + pb);
            const lrx_c2 w = lrx_phase(lrx_c2{gc.x * a.si, gc.y * a.si}, (ca + 4 - cb) & 3);
            const lrx_c2 x{w.x, -w.y};
            const lrx_c2 y{gv.x * a.si, gv.y * a.si};
            lrx_cmac(v, x, y);
        }
    }
    return v;
}

__device__ __forceinline__ void lrx_chi_acc_ch(const ChiArgs& a, int k, long long pr, int ch, lrx_c2 v) {
    for (int o = 0; o < a.n_out; ++o) {
        lrx_c2* e = a.acc + (static_cast<long long>(ch * a.n_out + o) * NK + k) * a.pairs + pr;
        lrx_c2 w = *e;
        lrx_cmac(w, a.alpha[o], v);
        *e = w;
    }
}
#endif

struct ChiMid {
    const ChiArgs* a;
    template <class Get>
    __device__ void group(int k, long long g, const Get& get) const {
#if LRX_VTX
        for (int ch = 0; ch < a->vna * a->vnb; ++ch) lrx_chi_acc_ch(*a, k, a->p0 + g, ch, lrx_chi_vertex(get, *a, ch));
#else
        lrx_chi_acc(*a, k, a->p0 + g, lrx_chi_value(get, a->si));
#endif
    }
};

// ---- Universal Fused Single-Arm m11f / m11q (ALL NS in {1, 2, 4}, C128 or F64 acc) ------------
#if LRX_ARM == 0 && LRX_M11F && !LRX_VTX
namespace m11f {
constexpr int TPP = TRC / GRP;
static_assert(TRC % GRP == 0 && TPP >= 1, "m11f tiles hold whole pairs");
constexpr long long BANK_BYTES = static_cast<long long>(TRC) * RS * 16;
struct Span { long long cb, ce, lo; int nrow, my; };
struct PInfo { int xx, yy; };
__device__ __forceinline__ PInfo pair_of(const Span& s, long long col) {
    if (col >= s.ce) return PInfo{-1, 0};
    int rx, yy;
    lrx_kbox::orbit_pair((col - s.cb) / GRP, s.nrow, s.my, rx, yy);
    return PInfo{rx + static_cast<int>(s.lo), yy};
}
__device__ __forceinline__ void fill_pinfo(PInfo* pi, const Span& sp, long long col0) {
    for (int jp = threadIdx.x; jp < TPP; jp += blockDim.x)
        pi[jp] = pair_of(sp, col0 + static_cast<long long>(jp) * GRP);
}
__device__ __forceinline__ PInfo get_pinfo(const Span& sp, long long col0, const PInfo* __restrict__ pi, int jp) {
    if constexpr (LRX_M11F_ZERO_STATIC_LDS != 0) {
        (void)pi;
        return pair_of(sp, col0 + static_cast<long long>(jp) * GRP);
    } else {
        (void)sp; (void)col0;
        return pi[jp];
    }
}

// Classify spin matrix U_k into: 0 = +-I (skip spin reads), 1 = diagonal, 2 = antidiagonal, 3 = general.
template <int SL = NS>
__device__ __forceinline__ unsigned char classify_spin(const lrx_c2* __restrict__ spin_g, int k) {
    unsigned char tag = 3u;
    if constexpr (SL == 1) {
        const lrx_c2 u0 = spin_g[k];
        tag = (u0.y == 0.0 && (u0.x == 1.0 || u0.x == -1.0)) ? 0u : 1u;
    } else if constexpr (SL == 2) {
        const lrx_c2* uk = spin_g + static_cast<long long>(k) * 4;
        const lrx_c2 u00 = uk[0], u01 = uk[1], u10 = uk[2], u11 = uk[3];
        if (u01.x == 0.0 && u01.y == 0.0 && u10.x == 0.0 && u10.y == 0.0) {
            tag = (u00.y == 0.0 && u11.y == 0.0 &&
                   ((u00.x == 1.0 && u11.x == 1.0) || (u00.x == -1.0 && u11.x == -1.0))) ? 0u : 1u;
        } else if (u00.x == 0.0 && u00.y == 0.0 && u11.x == 0.0 && u11.y == 0.0) {
            tag = 2u;
        }
    } else {
        const lrx_c2* uk = spin_g + static_cast<long long>(k) * SL * SL;
        bool diag = true;
#pragma unroll
        for (int aa = 0; aa < SL; ++aa)
#pragma unroll
            for (int bb = 0; bb < SL; ++bb)
                if (aa != bb && (uk[aa * SL + bb].x != 0.0 || uk[aa * SL + bb].y != 0.0)) diag = false;
        if (diag) {
            bool pm_id = (uk[0].y == 0.0 && (uk[0].x == 1.0 || uk[0].x == -1.0));
            if (pm_id) {
                const double s0 = uk[0].x;
#pragma unroll
                for (int aa = 1; aa < SL; ++aa)
                    if (uk[aa * SL + aa].x != s0 || uk[aa * SL + aa].y != 0.0) pm_id = false;
            }
            tag = pm_id ? 0u : 1u;
        }
    }
    return tag;
}

template <int SL = NS>
__device__ __forceinline__ void apply_spin_by_tag(const lrx_c2* __restrict__ spin_g, unsigned char tag,
                                                  int k, const lrx_c2 (&g)[SL][SL], lrx_c2 (&out)[SL][SL]) {
    if (tag == 0u) {
#pragma unroll
        for (int aa = 0; aa < SL; ++aa)
#pragma unroll
            for (int bb = 0; bb < SL; ++bb) out[aa][bb] = g[aa][bb];
        return;
    }
    if constexpr (SL == 1) {
        const lrx_c2 u0 = spin_g[k];
        const double s = fma(u0.x, u0.x, u0.y * u0.y);
        out[0][0] = lrx_c2{g[0][0].x * s, g[0][0].y * s};
    } else if constexpr (SL == 2) {
        const lrx_c2* uk = spin_g + static_cast<long long>(k) * 4;
        if (tag == 1u) {
            const lrx_c2 u00 = uk[0], u11 = uk[3];
            const double s00 = fma(u00.x, u00.x, u00.y * u00.y);
            const double s11 = fma(u11.x, u11.x, u11.y * u11.y);
            const lrx_c2 p01{fma(u00.x, u11.x, u00.y * u11.y), fma(u00.y, u11.x, -(u00.x * u11.y))};
            const lrx_c2 p10{p01.x, -p01.y};
            out[0][0] = lrx_c2{g[0][0].x * s00, g[0][0].y * s00};
            out[1][1] = lrx_c2{g[1][1].x * s11, g[1][1].y * s11};
            out[0][1] = lrx_mulf(p01, g[0][1]);
            out[1][0] = lrx_mulf(p10, g[1][0]);
            return;
        }
        if (tag == 2u) {
            const lrx_c2 u01 = uk[1], u10 = uk[2];
            const double s01 = fma(u01.x, u01.x, u01.y * u01.y);
            const double s10 = fma(u10.x, u10.x, u10.y * u10.y);
            const lrx_c2 p01{fma(u01.x, u10.x, u01.y * u10.y), fma(u01.y, u10.x, -(u01.x * u10.y))};
            const lrx_c2 p10{p01.x, -p01.y};
            out[0][0] = lrx_c2{g[1][1].x * s01, g[1][1].y * s01};
            out[1][1] = lrx_c2{g[0][0].x * s10, g[0][0].y * s10};
            out[0][1] = lrx_mulf(p01, g[1][0]);
            out[1][0] = lrx_mulf(p10, g[0][1]);
            return;
        }
        lrx_c2 uu[2][2];
        uu[0][0] = uk[0]; uu[0][1] = uk[1]; uu[1][0] = uk[2]; uu[1][1] = uk[3];
        lrx_spin_row<2, 2>(uu, uu, g, 0, out[0]);
        lrx_spin_row<2, 2>(uu, uu, g, 1, out[1]);
    } else {
        const lrx_c2* uk = spin_g + static_cast<long long>(k) * SL * SL;
        if (tag == 1u) {
#pragma unroll
            for (int aa = 0; aa < SL; ++aa) {
                const lrx_c2 ua = uk[aa * SL + aa];
#pragma unroll
                for (int bb = 0; bb < SL; ++bb) {
                    const lrx_c2 ub = uk[bb * SL + bb];
                    const lrx_c2 pab{fma(ua.x, ub.x, ua.y * ub.y), fma(ua.y, ub.x, -(ua.x * ub.y))};
                    out[aa][bb] = lrx_mulf(pab, g[aa][bb]);
                }
            }
            return;
        }
        lrx_c2 uu[SL][SL];
#pragma unroll
        for (int aa = 0; aa < SL; ++aa)
#pragma unroll
            for (int bb = 0; bb < SL; ++bb) uu[aa][bb] = uk[aa * SL + bb];
#pragma unroll
        for (int aa = 0; aa < SL; ++aa) lrx_spin_row<SL, SL>(uu, uu, g, aa, out[aa]);
    }
}

template <int SL = NS>
__device__ __forceinline__ void apply_spin_cached(const lrx_c2* __restrict__ spin_g,
                                                  const lrx_c2* __restrict__ spin_sm,
                                                  const unsigned char* __restrict__ stag_sm,
                                                  unsigned long long tag_b0, unsigned long long tag_b1,
                                                  int k, const lrx_c2 (&g)[SL][SL],
                                                  lrx_c2 (&out)[SL][SL]) {
    (void)spin_g; (void)spin_sm; (void)stag_sm; (void)tag_b0; (void)tag_b1;
#if LRX_M11F_SMEM_SPIN == 1
    lrx_c2 uu[SL][SL];
    const lrx_c2* uk = spin_sm + static_cast<long long>(k) * SL * SL;
#pragma unroll
    for (int aa = 0; aa < SL; ++aa)
#pragma unroll
        for (int bb = 0; bb < SL; ++bb) uu[aa][bb] = uk[aa * SL + bb];
    lrx_spin_apply_same<SL>(uu, g, out);
#elif LRX_M11F_SMEM_SPIN == 2
    apply_spin_by_tag<SL>(spin_g, stag_sm[k], k, g, out);
#elif LRX_M11F_ZERO_STATIC_LDS && defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    const unsigned char tag = static_cast<unsigned char>(((tag_b0 >> k) & 1ULL) | (((tag_b1 >> k) & 1ULL) << 1));
    apply_spin_by_tag<SL>(spin_g, tag, k, g, out);
#else
    lrx_c2 uu[SL][SL];
#pragma unroll
    for (int aa = 0; aa < SL; ++aa)
#pragma unroll
        for (int bb = 0; bb < SL; ++bb) uu[aa][bb] = spin_g[(static_cast<long long>(k) * SL + aa) * SL + bb];
    lrx_spin_apply_same<SL>(uu, g, out);
#endif
}

#if LRX_BANK_XOR
template <int TR_, lrx_kbox::fft_direction Dir, int AX>
__device__ __forceinline__ void axis_pass_xor(lrx_c2* __restrict__ bank) {
    constexpr int N = AX == 2 ? NZ : (AX == 1 ? NY : NX);
    constexpr int n = NK / N;
    if constexpr (N > 1) {
        int j, li;
        for (int l = static_cast<int>(threadIdx.x); l < TR_ * n; l += static_cast<int>(blockDim.x)) {
            lrx_kbox::line_of<TR_>(l, n, j, li);
            const int sw = j & 7;
            lrx_c2* bj = bank + j * RS;
            lrx_c2 v[N];
            if constexpr (AX == 2) {
                const int base = li * NZ;
#pragma unroll
                for (int e = 0; e < NZ; ++e) v[e] = bj[(base + e) ^ sw];
                lrx_kbox::line_fft<NZ, 0, Dir>(v, 1);
#pragma unroll
                for (int e = 0; e < NZ; ++e) bj[(base + e) ^ sw] = v[e];
            } else if constexpr (AX == 1) {
                const int base = (li / NZ) * (NY * NZ) + (li % NZ);
#pragma unroll
                for (int e = 0; e < NY; ++e) v[e] = bj[(base + e * NZ) ^ sw];
                lrx_kbox::line_fft<NY, 0, Dir>(v, 1);
#pragma unroll
                for (int e = 0; e < NY; ++e) bj[(base + e * NZ) ^ sw] = v[e];
            } else {
#pragma unroll
                for (int e = 0; e < NX; ++e) v[e] = bj[(e * n + li) ^ sw];
                lrx_kbox::line_fft<NX, 0, Dir>(v, 1);
#pragma unroll
                for (int e = 0; e < NX; ++e) bj[(e * n + li) ^ sw] = v[e];
            }
        }
        __syncthreads();
    } else {
        (void)bank;
    }
}
#endif

// Universal gather for NS in {1, 2, 4}: aligned load_ns, hoisted nph, cached spin/tag fast-paths, dead skip.
__device__ __forceinline__ void gather(lrx_c2* __restrict__ bank, const ChiArgs& a, const UnfoldTab& t,
                                       const Span& sp, long long col0, const PInfo* __restrict__ pi,
                                       const lrx_c2* __restrict__ spin_sm,
                                       const unsigned char* __restrict__ stag_sm,
                                       unsigned long long tag_b0, unsigned long long tag_b1) {
    (void)sp; (void)col0; (void)pi;
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t.spin);
    const long long ml_nl = t.ml * t.nl;
    constexpr int GITEMS = NK * TPP;
    for (int i = threadIdx.x; i < GITEMS; i += blockDim.x) {
        const int k = i / TPP, jp = i - k * TPP;
        const PInfo p = get_pinfo(sp, col0, pi, jp);
        const int row0 = jp * GRP;
        if (p.xx < 0) {
#pragma unroll
            for (int e = 0; e < GRP; ++e) bank[lrx_rbank_idx(row0 + e, k)] = lrx_c2{0.0, 0.0};
            continue;
        }
        const int trs_k = t.trs[k];
        const int row_k = t.row[k];
        int ls[NS], rs[NS];
        lrx_kbox::load_ns<NS>(t.lsrc + static_cast<long long>(k) * t.ml + static_cast<long long>(p.xx) * NS, ls);
        lrx_kbox::load_ns<NS>(t.rsrc + static_cast<long long>(k) * t.nl + static_cast<long long>(p.yy) * NS, rs);
        unsigned vm = 0u;
#pragma unroll
        for (int c = 0; c < NS; ++c)
#pragma unroll
            for (int d = 0; d < NS; ++d)
                if (ls[c] >= 0 && rs[d] >= 0) vm |= 1u << (c * NS + d);
        if (vm == 0u) {
#pragma unroll
            for (int e = 0; e < GRP; ++e) bank[lrx_rbank_idx(row0 + e, k)] = lrx_c2{0.0, 0.0};
            continue;
        }
        const bool anti = trs_k != 0;
        const bool conj_row = anti && t.conj_trs == 1;
        const bool conj_src = anti && t.conj_trs == 2;
        const long long roff = static_cast<long long>(row_k) * ml_nl;
        lrx_c2 mp_v[NS], nph_v[NS];
        const long long lbase = static_cast<long long>(k) * t.ml + static_cast<long long>(p.xx) * NS;
        const long long rbase = static_cast<long long>(k) * t.nl + static_cast<long long>(p.yy) * NS;
#pragma unroll
        for (int c = 0; c < NS; ++c) mp_v[c] = mph[lbase + c];
#pragma unroll
        for (int d = 0; d < NS; ++d) nph_v[d] = nph[rbase + d];
#pragma unroll
        for (int op = 0; op < 2; ++op) {
            const lrx_c2* base = op ? ((anti && t.conj_trs == 0) ? a.gct : a.gc)
                                    : ((anti && t.conj_trs == 0) ? a.gvt : a.gv);
            const lrx_c2* src = base + roff;
            lrx_c2 g[NS][NS], out[NS][NS];
#pragma unroll
            for (int c = 0; c < NS; ++c) {
#pragma unroll
                for (int d = 0; d < NS; ++d) {
                    lrx_c2 v{0.0, 0.0};
                    if (vm & (1u << (c * NS + d))) {
                        lrx_c2 sv = src[static_cast<long long>(ls[c]) * t.nl + rs[d]];
                        if (conj_src) sv.y = -sv.y;
                        v = lrx_mulf(lrx_mulf(mp_v[c], sv), nph_v[d]);
                        if (conj_row) v.y = -v.y;
                    }
                    g[c][d] = v;
                }
            }
            apply_spin_cached<NS>(spin, spin_sm, stag_sm, tag_b0, tag_b1, k, g, out);
            const int orow = row0 + op * SS;
#pragma unroll
            for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                for (int bb = 0; bb < NS; ++bb) bank[lrx_rbank_idx(orow + aa * NS + bb, k)] = out[aa][bb];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void mid(lrx_c2* __restrict__ bank, const ChiArgs& a,
                                    const Span& sp, long long col0, const PInfo* __restrict__ pi) {
    (void)sp; (void)col0; (void)pi;
    for (int i = threadIdx.x; i < TPP * NK; i += blockDim.x) {
        const int jp = i % TPP, k = i / TPP;
        const PInfo p = get_pinfo(sp, col0, pi, jp);
        if (p.xx < 0) continue;
        const long long pr = static_cast<long long>(p.xx) * a.my + p.yy;
        const lrx_c2 v = lrx_chi_value(
            [&](int q) -> lrx_c2& { return bank[lrx_rbank_idx(jp * GRP + q, k)]; }, a.si);
        lrx_chi_acc(a, k, pr, v);
    }
    __syncthreads();
}

#if LRX_M11Q
// Pruned 3-D forward FFT on contiguous bank rows [0, TPP) using 64-bit register masks
// (zero static LDS) when NY*NZ <= 64, skipping dead ky and kx lines not present in qsel.
__device__ __forceinline__ void chi_q_pruned_fwd3(lrx_c2* __restrict__ bank,
                                                  unsigned long long apnt_mask,
                                                  unsigned long long akz_mask) {
    constexpr bool kUseMask = (NY * NZ <= 64);
    if constexpr (kUseMask) {
        if constexpr (NZ > 1) {
            constexpr int n = NX * NY;
            int j, li;
            for (int l = static_cast<int>(threadIdx.x); l < TPP * n; l += static_cast<int>(blockDim.x)) {
                lrx_kbox::line_of<TPP>(l, n, j, li);
                if constexpr (BANK_XOR) {
                    const int sw = j & 7, base = li * NZ;
                    lrx_c2* bj = bank + j * RS;
                    lrx_c2 v[NZ];
#pragma unroll
                    for (int e = 0; e < NZ; ++e) v[e] = bj[(base + e) ^ sw];
                    lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
                    for (int e = 0; e < NZ; ++e) bj[(base + e) ^ sw] = v[e];
                } else {
                    lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::forward>(
                        bank + j * KG::RS + li * KG::ZP, 1);
                }
            }
            __syncthreads();
        }
        if constexpr (NY > 1) {
            constexpr int n = NX * NZ;
            int j, li;
            for (int l = static_cast<int>(threadIdx.x); l < TPP * n; l += static_cast<int>(blockDim.x)) {
                lrx_kbox::line_of<TPP>(l, n, j, li);
                const int kz = li % NZ;
                if (((akz_mask >> kz) & 1ULL) == 0ULL) continue;
                const int kx = li / NZ;
                if constexpr (BANK_XOR) {
                    const int sw = j & 7, base = kx * NY * NZ + kz;
                    lrx_c2* bj = bank + j * RS;
                    lrx_c2 v[NY];
#pragma unroll
                    for (int e = 0; e < NY; ++e) v[e] = bj[(base + e * NZ) ^ sw];
                    lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
                    for (int e = 0; e < NY; ++e) bj[(base + e * NZ) ^ sw] = v[e];
                } else {
                    lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(
                        bank + j * KG::RS + kx * NY * KG::ZP + kz, KG::ZP);
                }
            }
            __syncthreads();
        }
        if constexpr (NX > 1) {
            constexpr int n = NY * NZ;
            int j, li;
            for (int l = static_cast<int>(threadIdx.x); l < TPP * n; l += static_cast<int>(blockDim.x)) {
                lrx_kbox::line_of<TPP>(l, n, j, li);
                if (((apnt_mask >> li) & 1ULL) == 0ULL) continue;
                if constexpr (BANK_XOR) {
                    const int sw = j & 7;
                    lrx_c2* bj = bank + j * RS;
                    lrx_c2 v[NX];
#pragma unroll
                    for (int e = 0; e < NX; ++e) v[e] = bj[(e * n + li) ^ sw];
                    lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
                    for (int e = 0; e < NX; ++e) bj[(e * n + li) ^ sw] = v[e];
                } else {
                    lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(
                        bank + j * KG::RS + KG::plane_at(li), NY * KG::ZP);
                }
            }
            __syncthreads();
        }
    } else {
        (void)apnt_mask; (void)akz_mask;
#if LRX_BANK_XOR
        axis_pass_xor<TPP, lrx_kbox::fft_direction::forward, 2>(bank);
        axis_pass_xor<TPP, lrx_kbox::fft_direction::forward, 1>(bank);
        axis_pass_xor<TPP, lrx_kbox::fft_direction::forward, 0>(bank);
#else
        lrx_kbox::transform3<NX, NY, NZ, TPP, 0, lrx_kbox::fft_direction::forward>(bank);
#endif
    }
}

__device__ __forceinline__ void mid_q(lrx_c2* __restrict__ bank, const ChiArgs& a,
                                      const Span& sp, long long col0, const PInfo* __restrict__ pi,
                                      unsigned long long apnt_mask, unsigned long long akz_mask) {
    (void)sp; (void)col0; (void)pi;
    constexpr int QR = (TPP * NK + LRX_NT - 1) / LRX_NT;
    lrx_c2 qv[QR];
#pragma unroll
    for (int e = 0; e < QR; ++e) {
        const int i = static_cast<int>(threadIdx.x) + e * LRX_NT;
        qv[e] = lrx_c2{0.0, 0.0};
        if (i < TPP * NK) {
            const int jp = i % TPP, k = i / TPP;
            const PInfo p = get_pinfo(sp, col0, pi, jp);
            if (p.xx >= 0) {
                const lrx_c2 v = lrx_chi_value(
                    [&](int q) -> lrx_c2& { return bank[lrx_rbank_idx(jp * GRP + q, k)]; }, a.si);
                qv[e] = lrx_alpha_mul_c2(a.alpha[0], v);
            }
        }
    }
    __syncthreads();
    // Compact alpha * chi into contiguous bank rows [0, TPP) for conflict-free pruned forward 3-D FFT.
#pragma unroll
    for (int e = 0; e < QR; ++e) {
        const int i = static_cast<int>(threadIdx.x) + e * LRX_NT;
        if (i < TPP * NK) {
            const int jp = i % TPP, k = i / TPP;
            bank[lrx_rbank_idx(jp, k)] = qv[e];
        }
    }
    __syncthreads();
    chi_q_pruned_fwd3(bank, apnt_mask, akz_mask);
    for (int i = threadIdx.x; i < TPP * a.nsel; i += blockDim.x) {
        const int jp = i % TPP, r = i / TPP;
        const PInfo p = get_pinfo(sp, col0, pi, jp);
        if (p.xx < 0) continue;
        const long long pr = static_cast<long long>(p.xx) * a.my + p.yy;
        const lrx_c2 v = bank[lrx_rbank_idx(jp, a.qsel[r])];
        a.y[static_cast<long long>(r) * a.pairs + pr] = lrx_c2{v.x * a.sf, v.y * a.sf};
    }
    __syncthreads();
}
__device__ __forceinline__ void zero_dead_q(const ChiArgs& a, long long pb, long long pe) {
    const long long nd = a.pairs - (pe - pb);
    for (long long d = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; d < nd;
         d += static_cast<long long>(gridDim.x) * blockDim.x) {
        lrx_c2* e = a.y + (d < pb ? d : d + (pe - pb));
        for (int r = 0; r < a.nsel; ++r) e[static_cast<long long>(r) * a.pairs] = lrx_c2{0.0, 0.0};
    }
}
#endif

__device__ __forceinline__ void zero_dead(const ChiArgs& a, long long pb, long long pe) {
    const long long nd = a.pairs - (pe - pb), planes = static_cast<long long>(NK) * a.n_out;
    for (long long d = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; d < nd;
         d += static_cast<long long>(gridDim.x) * blockDim.x) {
        lrx_acc_t* e = a.acc + (d < pb ? d : d + (pe - pb));
        for (long long ok = 0; ok < planes; ++ok) {
#if LRX_ACC_F64
            e[ok * a.pairs] = 0.0;
#else
            e[ok * a.pairs] = lrx_c2{0.0, 0.0};
#endif
        }
    }
}
}  // namespace m11f
#endif

#if LRX_ARM == 0
extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINB) lrx_kbox_m11(ChiArgs a, UnfoldTab t) {
    extern __shared__ lrx_c2 sm[];
    const long long ncols = a.npairs * GRP;
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(a.live, a.my * GRP, a.p0 * GRP, false);
    const long long cb = lv.b(), ce = lv.e(ncols);
    using lrx_kbox::fft_direction;
#if LRX_M11F && !LRX_VTX
#if LRX_M11F_ZERO_STATIC_LDS
    m11f::PInfo* const pinfo = nullptr;
#else
    __shared__ m11f::PInfo pinfo[m11f::TPP];
#endif
    lrx_c2* spin_sm = nullptr;
    unsigned char* stag_sm = nullptr;
    unsigned long long tag_b0 = 0ULL, tag_b1 = 0ULL;
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
#if LRX_M11F_SMEM_SPIN == 1
    spin_sm = reinterpret_cast<lrx_c2*>(reinterpret_cast<char*>(sm) + m11f::BANK_BYTES);
    for (int i = threadIdx.x; i < NK * SS; i += blockDim.x) spin_sm[i] = spin_g[i];
    __syncthreads();
#elif LRX_M11F_SMEM_SPIN == 2
    stag_sm = reinterpret_cast<unsigned char*>(reinterpret_cast<char*>(sm) + m11f::BANK_BYTES);
    for (int k = threadIdx.x; k < NK; k += blockDim.x) stag_sm[k] = m11f::classify_spin<NS>(spin_g, k);
    __syncthreads();
#elif LRX_M11F_ZERO_STATIC_LDS && defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    static_assert(NK == 64, "zero-static-LDS ballot spin tags require NK == 64");
    {
        const unsigned char my_tag = m11f::classify_spin<NS>(spin_g, static_cast<int>(threadIdx.x & 63));
        tag_b0 = __ballot((my_tag & 1u) != 0);
        tag_b1 = __ballot((my_tag & 2u) != 0);
    }
#else
    (void)spin_g;
#endif
#if LRX_M11Q
    unsigned long long apnt_mask = 0ULL, akz_mask = 0ULL;
    if constexpr (NY * NZ <= 64) {
        constexpr int PL = NY * NZ;
        for (int r = 0; r < a.nsel; ++r) {
            const int q = a.qsel[r];
            if (q >= 0 && q < NK) {
                const int pnt = q % PL;
                apnt_mask |= (1ULL << pnt);
                akz_mask |= (1ULL << (pnt % NZ));
            }
        }
    }
#endif
    const m11f::Span sp{cb, ce, cb / (a.my * GRP), static_cast<int>((ce - cb) / (a.my * GRP)), static_cast<int>(a.my)};
    const long long cstep = static_cast<long long>(gridDim.x) * TRC;
    for (long long col0 = cb + static_cast<long long>(blockIdx.x) * TRC; col0 < ce; col0 += cstep) {
        if constexpr (!LRX_M11F_ZERO_STATIC_LDS) {
            m11f::fill_pinfo(pinfo, sp, col0);
            __syncthreads();
        }
        m11f::gather(sm, a, t, sp, col0, pinfo, spin_sm, stag_sm, tag_b0, tag_b1);
#if LRX_BANK_XOR
        m11f::axis_pass_xor<TRC, fft_direction::inverse, 2>(sm);
        m11f::axis_pass_xor<TRC, fft_direction::inverse, 1>(sm);
        m11f::axis_pass_xor<TRC, fft_direction::inverse, 0>(sm);
#else
        lrx_kbox::transform3<NX, NY, NZ, TRC, 0, fft_direction::inverse>(sm);
#endif
#if LRX_M11Q
        m11f::mid_q(sm, a, sp, col0, pinfo, apnt_mask, akz_mask);
#else
        m11f::mid(sm, a, sp, col0, pinfo);
#endif
    }
#if LRX_M11Q
    m11f::zero_dead_q(a, cb / GRP, ce / GRP);
#else
    if (a.overwrite) m11f::zero_dead(a, cb / GRP, ce / GRP);
#endif
#else
    const ChiLoad ld{&a, &t};
    const ChiMid mid{&a};
    for (long long col0 = cb + static_cast<long long>(blockIdx.x) * TRC; col0 < ce;
         col0 += static_cast<long long>(gridDim.x) * TRC) {
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, col0, ce, ld);
        lrx_kbox::transform3<NX, NY, NZ, TRC, 0, fft_direction::inverse>(sm);
        lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, GRP>(sm, col0, ce, mid);
    }
    if (a.overwrite) {
        const long long pb = cb / GRP, pe = ce / GRP, nd = a.pairs - (pe - pb);
        const long long planes = static_cast<long long>(NK) * a.n_out;
        for (long long d = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; d < nd;
             d += static_cast<long long>(gridDim.x) * blockDim.x) {
            lrx_acc_t* e = a.acc + (d < pb ? d : d + (pe - pb));
            for (long long ok = 0; ok < planes; ++ok) {
#if LRX_ACC_F64
                e[ok * a.pairs] = 0.0;
#else
                e[ok * a.pairs] = lrx_c2{0.0, 0.0};
#endif
            }
        }
    }
#endif
}
#else
static_assert(TRC % SS == 0, "plane tiles hold whole operand groups");
#if LRX_KBOX_DIRECT_DFT && defined(__AMDGCN__)
__device__ __forceinline__ int lrx_after(const lrx_c2& prev) {
    int z = 0;
    asm volatile("; lrx_after" : "+v"(z) : "v"(prev.x), "v"(prev.y));
    return z;
}
#else
__device__ __forceinline__ int lrx_after(const lrx_c2&) { return 0; }
#endif

struct ChiWarpMid {
    const ChiArgs* a;
    int ch, chv;
    unsigned long long kx_mask;
    mutable lrx_c2 last{0.0, 0.0};
    template <class Get>
    __device__ lrx_c2 value(int, long long, int, const Get& get) const {
        const int z = lrx_after(last);
        const auto g = [&](int q) { return get(q + z); };
#if LRX_VTX
        last = lrx_chi_vertex(g, *a, chv);
#else
        (void)chv;
        last = lrx_chi_value(g, a->si);
#endif
        return last;
    }
    __device__ void finish(long long p, long long inst, int member, bool live, const lrx_c2 (&v)[NX]) const {
        constexpr long long PL = static_cast<long long>(NY) * NZ;
#if LRX_VTX
        const long long pr = a->p0 + inst;
        (void)member; (void)kx_mask;
        if (!live || ch >= a->vna * a->vnb) return;
        constexpr int CH = 4;
        for (int o = 0; o < a->n_out; ++o) {
            lrx_c2* e = a->acc + (static_cast<long long>(ch * a->n_out + o) * NK + p) * a->pairs + pr;
#pragma unroll
            for (int k0 = 0; k0 < NX; k0 += CH) {
                lrx_c2 w4[CH];
#pragma unroll
                for (int i = 0; i < CH; ++i)
                    if (k0 + i < NX) w4[i] = e[static_cast<long long>(k0 + i) * PL * a->pairs];
#pragma unroll
                for (int i = 0; i < CH; ++i)
                    if (k0 + i < NX) { lrx_cmac(w4[i], a->alpha[o], v[k0 + i]); e[static_cast<long long>(k0 + i) * PL * a->pairs] = w4[i]; }
            }
        }
#elif LRX_M11Q
        // Fused 3-pass split-arm m11q: alpha[0] * chi + forward line_fft<NX> in registers +
        // kx_mask-pruned store to qbuf (eliminating the 4th m11_qfft pass and ~85 MB scratch traffic).
        if (!live) return;
        lrx_c2 f[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) f[kx] = lrx_alpha_mul_c2(a->alpha[0], v[kx]);
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(f, 1);
        lrx_c2* qb = a->qbuf + p * a->npairs + inst;
        constexpr int J = (NX + GRP - 1) / GRP;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int kx = member + j * GRP;
            if (kx < NX && ((kx_mask >> kx) & 1ULL)) {
                qb[static_cast<long long>(kx) * PL * a->npairs] = f[kx];
            }
        }
#else
        (void)kx_mask;
        const long long pr = a->p0 + inst;
        constexpr int J = (NX + GRP - 1) / GRP;
        lrx_c2 mine[J];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx)
            if (kx % GRP == member) mine[kx / GRP] = v[kx];
        if (!live) return;
        for (int o = 0; o < a->n_out; ++o) {
            lrx_acc_t* e = a->acc + (static_cast<long long>(o) * NK + p) * a->pairs + pr;
            lrx_acc_t w3[J];
#pragma unroll
            for (int j = 0; j < J; ++j) {
                if (member + j * GRP < NX) {
#if LRX_ACC_F64
                    w3[j] = a->overwrite ? 0.0 : e[static_cast<long long>(member + j * GRP) * PL * a->pairs];
#else
                    w3[j] = a->overwrite ? lrx_c2{0.0, 0.0} : e[static_cast<long long>(member + j * GRP) * PL * a->pairs];
#endif
                }
            }
#pragma unroll
            for (int j = 0; j < J; ++j)
                if (member + j * GRP < NX) {
#if LRX_ACC_F64
                    w3[j] = fma(a->alpha[o], mine[j].x, w3[j]);
#else
                    lrx_cmac(w3[j], a->alpha[o], mine[j]);
#endif
                    e[static_cast<long long>(member + j * GRP) * PL * a->pairs] = w3[j];
                }
        }
#endif
    }
};

extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINW) lrx_kbox_m11_plane(ChiArgs a, UnfoldTab t) {
    extern __shared__ lrx_c2 sm[];
    const long long ncols = a.npairs * GRP;
    using lrx_kbox::fft_direction;
#if LRX_ARM == 2
    lrx_kbox::plane_pass<NX * NY, NZ, 1, 0, fft_direction::inverse, TRC, false, kPlaneTileMajor>(
#else
    lrx_kbox::plane_pass<NX, NY, NZ, 0, fft_direction::inverse, TRC, false, kPlaneTileMajor>(
#endif
        sm, ncols, ChiLoad{&a, &t}, lrx_kbox::Plain<lrx_c2, true>{a.y, ncols},
        lrx_kbox::Live::rows(a.live, a.my * GRP, a.p0 * GRP, false));
}
#if LRX_ARM == 2
extern "C" __global__ void __launch_bounds__(LRX_NT) lrx_kbox_m11_ypass(ChiArgs a, UnfoldTab t) {
    (void)t;
    extern __shared__ lrx_c2 sm[];
    lrx_ypass(sm, a.y, a.npairs * GRP);
}
#endif
extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m11_pencil(ChiArgs a, UnfoldTab t) {
    (void)t;
    const long long ncols = a.npairs * GRP;
    const int ch = a.vch0 + static_cast<int>(threadIdx.x % GRP), nch = a.vna * a.vnb;
    unsigned long long kx_mask = ~0ULL;
#if LRX_M11Q
    static_assert(NX <= 64, "kx_mask uses a 64-bit bitmask");
    __shared__ unsigned char kx_act[NX];
    constexpr int PL = NY * NZ;
    for (int x = threadIdx.x; x < NX; x += blockDim.x) kx_act[x] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < a.nsel; r += blockDim.x) {
        const int q = a.qsel[r];
        if (q >= 0 && q < NK) kx_act[q / PL] = 1;
    }
    __syncthreads();
    kx_mask = 0ULL;
#pragma unroll
    for (int x = 0; x < NX; ++x)
        if (kx_act[x]) kx_mask |= (1ULL << x);
#endif
    lrx_kbox::pencil_group_warp_pass<NX, NY, NZ, 0, GRP, LRX_NT2>(
        a.y, ncols, a.npairs, ChiWarpMid{&a, ch, ch < nch ? ch : (nch > 0 ? nch - 1 : 0), kx_mask},
        lrx_kbox::Live::rows(a.live, a.my, a.p0, false));
}

#if LRX_M11Q
// Fused Pass 3 of split-arm m11q (m11_plane -> m11_pencil[inv X + chi + alpha + fwd X + kx_mask]
// -> m11_qplane[fwd Z + pruned fwd Y + parallel qsel store + dead-pair zeroing]):
// Eliminates the serial thread-0 O(nsel) scan and the 4th m11_qfft scratch pass completely.
extern "C" __global__ void __launch_bounds__(LRX_NT2, LRX_QMINB) lrx_kbox_m11_qplane(ChiArgs a, UnfoldTab t) {
    (void)t;
    static_assert(NX <= 255 && NZ <= 255, "qx_list/akz use unsigned char indices");
    constexpr int PL = NY * NZ;
    constexpr int kQChunk = 256;
    extern __shared__ lrx_c2 sm[];
    __shared__ unsigned char qx_list[NX];
    __shared__ unsigned char akz[NZ];
    __shared__ int match_r[kQChunk];
    __shared__ unsigned short match_p[kQChunk];
    __shared__ int n_qx, n_akz, n_match;

    for (int x = threadIdx.x; x < NX; x += blockDim.x) qx_list[x] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < a.nsel; r += blockDim.x) {
        const int q = a.qsel[r];
        if (q >= 0 && q < NK) qx_list[q / PL] = 1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nx_act = 0;
        for (int x = 0; x < NX; ++x)
            if (qx_list[x]) qx_list[nx_act++] = static_cast<unsigned char>(x);
        n_qx = nx_act;
    }
    __syncthreads();
    if (n_qx == 0) return;

    using G = lrx_kbox::Geo<NX, NY, NZ>;
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(a.live, a.my, a.p0, false);
    const long long b = lv.b(), e = lv.e(a.npairs);
    const long long nct = (a.npairs + LRX_QTP - 1) / LRX_QTP;
    lrx_c2* qout = reinterpret_cast<lrx_c2*>(a.acc);
    for (long long w = blockIdx.x; w < static_cast<long long>(n_qx) * nct; w += gridDim.x) {
        const int qx = static_cast<int>(qx_list[w / nct]);
        const long long c0 = (w % nct) * LRX_QTP;
        const bool tile_live = (c0 < e && c0 + LRX_QTP > b);
        if (tile_live) {
            for (int kz = threadIdx.x; kz < NZ; kz += blockDim.x) akz[kz] = 0;
            __syncthreads();
            for (int r = threadIdx.x; r < a.nsel; r += blockDim.x) {
                const int q = a.qsel[r];
                if (q >= 0 && q < NK && (q / PL) == qx) akz[(q - qx * PL) % NZ] = 1;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int nz = 0;
                for (int kz = 0; kz < NZ; ++kz)
                    if (akz[kz]) akz[nz++] = static_cast<unsigned char>(kz);
                n_akz = nz;
            }
            __syncthreads();
            for (int i = threadIdx.x; i < PL * LRX_QTP; i += blockDim.x) {
                const int tt = i % LRX_QTP, p = i / LRX_QTP, k = qx * PL + p;
                const long long lp = c0 + tt;
                lrx_c2* dst = sm + tt * G::PR + G::plane_at(p);
                if (lp >= b && lp < e) *dst = a.qbuf[static_cast<long long>(k) * a.npairs + lp];
                else { dst->x = 0.0; dst->y = 0.0; }
            }
            __syncthreads();
            if constexpr (NZ > 1) {
                for (int l = threadIdx.x; l < LRX_QTP * NY; l += blockDim.x) {
                    int j, li;
                    lrx_kbox::line_of<LRX_QTP>(l, NY, j, li);
                    lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::forward>(
                        sm + j * G::PR + li * G::ZP, 1);
                }
                __syncthreads();
            }
            if constexpr (NY > 1) {
                const int n_lines = n_akz;
                for (int l = threadIdx.x; l < LRX_QTP * n_lines; l += blockDim.x) {
                    int j, li;
                    lrx_kbox::line_of<LRX_QTP>(l, n_lines, j, li);
                    const int kz = static_cast<int>(akz[li]);
                    lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(
                        sm + j * G::PR + kz, G::ZP);
                }
                __syncthreads();
            }
        }
        // Parallel chunked qsel filter + direct scaled store to qout (handles arbitrary nsel & duplicates).
        for (int r0 = 0; r0 < a.nsel; r0 += kQChunk) {
            if (threadIdx.x == 0) n_match = 0;
            __syncthreads();
            for (int rr = threadIdx.x; rr < kQChunk && r0 + rr < a.nsel; rr += blockDim.x) {
                const int r = r0 + rr;
                const int q = a.qsel[r];
                if (q >= 0 && q < NK && (q / PL) == qx) {
                    const int slot = lrx_smem_atomic_add(&n_match, 1);
                    match_r[slot] = r;
                    match_p[slot] = static_cast<unsigned short>(q - qx * PL);
                }
            }
            __syncthreads();
            const int nm = n_match;
            for (int i = threadIdx.x; i < nm * LRX_QTP; i += blockDim.x) {
                const int tt = i % LRX_QTP;
                const int m = i / LRX_QTP;
                const long long lp = c0 + tt;
                if (lp < a.npairs) {
                    const int mr = match_r[m];
                    const int mp = static_cast<int>(match_p[m]);
                    const long long pr = a.p0 + lp;
                    if (lp >= b && lp < e) {
                        const lrx_c2 v = sm[tt * G::PR + G::plane_at(mp)];
                        qout[static_cast<long long>(mr) * a.pairs + pr] = lrx_c2{v.x * a.sf, v.y * a.sf};
                    } else {
                        qout[static_cast<long long>(mr) * a.pairs + pr] = lrx_c2{0.0, 0.0};
                    }
                }
            }
            __syncthreads();
        }
    }
}
#endif
#endif
#else
#error "kbox_rspace_kernel.h: LRX_MODE must be 9 or 11"
#endif
