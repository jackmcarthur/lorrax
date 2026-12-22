// kbox_unfold_kernel.h -- DEVICE SOURCE, run-time compiled by the leg's RTC (common/rtc_build.h);
// the host compiler never sees it.  CMake embeds it as text (kbox_unfold_src.h.in) beside the
// k-box stage's text (cufft/kbox_stage_src.h.in), which hipRTC reads as the named header
// "kbox_stage.cuh".  CUDA/HIP common subset: no vendor header or intrinsic here; the stage
// spells the leg's O(N log N) mixed-radix line transform under hipRTC.
//
// Mode 7 of docs/architecture/kconv.md, the Sigma k-leading convolution read from the RAW-PARENT
// Green, on the k-box stage (kbox_stage.cuh):
//
//   U[ko, a, rx, b, y] = scale * fftn_k( ifftn_k( (U_k G~[row(k)] U_k^dagger)[x a, y b] ) * V[k, x, y] )
//
// Arms (LRX_ARM) and variants:
//   LRX_ARM 0, LRX_M7F 1  Fused single-arm tile (ROCm port of CUDA Wave 7 m7f): orbit_pair tile
//                         order, persistent SMEM caching of kout & spin/spin-class tags, spin
//                         identity/diag/antidiag fast-paths, fused inverse-x + wavefront SSO
//                         broadcast of W_R (4x/16x fewer W_R loads for spinor/bispinor), and
//                         two-stage (y, x) IBZ output pruning using unsigned short plane tables.
//   LRX_ARM 0, LRX_WA > 0 Fused W_wedge single-arm mode (scalar WA=WB=1 or Lorentz WA x WB):
//                         reads W directly from its irreducible-q wedge parent tile beside G,
//                         eliminating full-q W and full-grid W_R materialization, with two-stage
//                         (y, x) IBZ output pruning on the G columns and multi-branch W reuse.
//   LRX_ARM 2             Column-resident split arm (1 padded column fits 64 KiB LDS): plane
//                         inverse pass -> k-minor scratch -> column pass (inverse x + W_R +
//                         forward z + pruned forward y/x + store).  Supports both plain Mode 7
//                         and fused scalar W-parent (WA=WB=1) sharing chunk W_R across branches.
//   LRX_ARM 1             3-pass palindrome split arm (even 1 padded column > 64 KiB LDS):
//                         plane inverse (z,y) -> x-pencil (inv x + Mid/Lorentz + fwd x in regs)
//                         -> pruned forward plane (z,y) + store.  Supports plain Mode 7 and
//                         fused scalar/Lorentz W-parent (WA, WB in [1, 4]).
//
// Compile-time constants (keyed options): LRX_NX, LRX_NY, LRX_NZ, LRX_NS, LRX_TR, LRX_TRW, LRX_NT,
// LRX_NT2, LRX_MINB, LRX_BANK_XOR, LRX_ARM, LRX_M7F, LRX_M7F_SMEM_KOUT, LRX_M7F_SMEM_SPIN,
// LRX_WA, LRX_WB, LRX_LIVE.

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
#ifndef LRX_BANK_XOR
#define LRX_BANK_XOR 0
#endif
#ifndef LRX_TRW
#define LRX_TRW LRX_TR
#endif
#ifndef LRX_M7F
#define LRX_M7F 0
#endif
#ifndef LRX_M7F_SMEM_KOUT
#define LRX_M7F_SMEM_KOUT 0
#endif
#ifndef LRX_M7F_SMEM_SPIN
#define LRX_M7F_SMEM_SPIN 0
#endif
#ifndef LRX_WA
#define LRX_WA 0
#endif
#ifndef LRX_WB
#define LRX_WB 0
#endif

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NS = LRX_NS, SS = NS * NS, TRC = LRX_TR;
constexpr int BANK_XOR = LRX_BANK_XOR;
using KG = lrx_kbox::Geo<NX, NY, NZ>;
constexpr int NK = KG::NK;
constexpr int RS = BANK_XOR ? NK : KG::RS;
static_assert(!BANK_XOR || (NK % 8 == 0), "kbox_unfold BANK_XOR requires NK a multiple of 8");

__device__ __forceinline__ int lrx_ubank_idx(int j, int k) {
    if constexpr (BANK_XOR) return j * RS + (k ^ (j & 7));
    else                    return j * RS + KG::at(k);
}

#if LRX_BANK_XOR
// Unpadded XOR-swizzled 1-D axis pass on bank[j * RS + (k ^ (j & 7))] (RS == NK == 64).
template <int TR, lrx_kbox::fft_direction Dir, int AX>
__device__ __forceinline__ void lrx_unfold_axis_pass_xor(lrx_c2* __restrict__ bank) {
    constexpr int N = AX == 2 ? NZ : (AX == 1 ? NY : NX);
    constexpr int n = NK / N;
    if constexpr (N > 1) {
        int j, li;
        for (int l = static_cast<int>(threadIdx.x); l < TR * n; l += static_cast<int>(blockDim.x)) {
            lrx_kbox::line_of<TR>(l, n, j, li);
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

template <int TR>
__device__ __forceinline__ void lrx_pruned_fwd_y_xor(lrx_c2* __restrict__ bank,
                                                     const unsigned short* __restrict__ akz, int n_akz) {
    if constexpr (NY > 1) {
        const int n_lines = NX * n_akz;
        if (n_lines > 0) {
            int j, li;
            for (int l = static_cast<int>(threadIdx.x); l < TR * n_lines; l += static_cast<int>(blockDim.x)) {
                lrx_kbox::line_of<TR>(l, n_lines, j, li);
                const int kx = li / n_akz, kz = static_cast<int>(akz[li - kx * n_akz]);
                const int sw = j & 7;
                const int base = kx * NY * NZ + kz;
                lrx_c2* bj = bank + j * RS;
                lrx_c2 v[NY];
#pragma unroll
                for (int e = 0; e < NY; ++e) v[e] = bj[(base + e * NZ) ^ sw];
                lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
                for (int e = 0; e < NY; ++e) bj[(base + e * NZ) ^ sw] = v[e];
            }
        }
        __syncthreads();
    } else {
        (void)bank; (void)akz; (void)n_akz;
    }
}
#endif

// The host's UnfoldTab (kbox_unfold_ffi.cc; field for field): merged endpoints ml = mx*NS,
// nl = my*NR; kout the output row of full k (-1: transformed, not stored; null: identity).
struct UnfoldTab {
    const int *row, *trs, *lsrc, *rsrc;
    const double *mph, *nph, *spin, *spin_r;
    long long ml, nl;
    const int* kout;
    int conj_trs;                              // 0 partner tile, 1 conj product, 2 conj(G)
    long long x0, bx, xs, xn;                  // the stored x block (bx = 0: every x)
    long long g_stride, u_stride;              // multi-branch strides (in lrx_c2 elements)
    int n_br;                                  // number of G branches (>= 1) sharing W
};

// Extra operands for fused W_wedge (LRX_WA > 0).
struct WedgeArgs {
    const lrx_c2 *wp, *wt;                     // irreducible-q parent W tile and partner
    double sw;                                 // inverse transform scale for W
    unsigned long long perm_l, phase_l, perm_r, phase_r;   // packed monomial Lorentz vertices
};

__device__ __forceinline__ lrx_c2 lrx_mul(lrx_c2 a, lrx_c2 b) {
    return lrx_c2{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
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
__device__ __forceinline__ long long lrx_out_row(const UnfoldTab& t, int k) {
    return t.kout ? static_cast<long long>(t.kout[k]) : static_cast<long long>(k);
}

struct XBlock { long long x0, bx, xs, rows, mx; };
template <int SL = NS>
__device__ __forceinline__ XBlock lrx_x_block(const UnfoldTab& t) {
    const long long mx = t.ml / SL;
    return t.bx > 0 ? XBlock{t.x0, t.bx, t.xs, t.xn * t.bx, mx} : XBlock{0, mx, mx, mx, mx};
}
__device__ __forceinline__ long long lrx_x_of(const XBlock& b, long long r) {
    return (r / b.bx) * b.xs + b.x0 + r % b.bx;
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

// U g U^dagger with identity / diagonal / anti-diagonal fast-paths (exact IEEE FP64 parity with
// CUDA Wave 6 lrx_spin_apply_same<SL>).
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
            const lrx_c2 p01{fma(u00.x, u11.x, u00.y * u11.y),
                             fma(u00.y, u11.x, -(u00.x * u11.y))};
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
            const lrx_c2 p01{fma(u01.x, u10.x, u01.y * u10.y),
                             fma(u01.y, u10.x, -(u01.x * u10.y))};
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
                    const lrx_c2 pab{fma(ua.x, ub.x, ua.y * ub.y),
                                     fma(ua.y, ub.x, -(ua.x * ub.y))};
                    out[a][b] = lrx_mulf(pab, g[a][b]);
                }
            }
            return;
        }
#pragma unroll
        for (int a = 0; a < SL; ++a) lrx_spin_row<SL, SL>(u, u, g, a, out[a]);
    }
}

// One (k, x, y) pair's typed unfold g[c][d] and (optionally) both spin actions (aligned load_ns + hoisted nph).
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

// ---- Two-stage (y, x) IBZ output pruning helpers (unsigned short tables, safe for NZ <= 65535) ---
__device__ __forceinline__ void lrx_mark_out_plane(const UnfoldTab& t, unsigned short* __restrict__ apnt) {
    for (int p = threadIdx.x; p < NY * NZ; p += blockDim.x) {
        bool any = (t.kout == nullptr);
        if (!any) {
#pragma unroll 1
            for (int kx = 0; kx < NX; ++kx) {
                if (t.kout[kx * NY * NZ + p] >= 0) { any = true; break; }
            }
        }
        apnt[p] = any ? static_cast<unsigned short>(1) : static_cast<unsigned short>(0);
    }
}
__device__ __forceinline__ void lrx_compact_out_plane(unsigned short* __restrict__ apnt,
                                                      unsigned short* __restrict__ akz,
                                                      int& n_apnt, int& n_akz) {
    if (threadIdx.x == 0) {
        for (int kz = 0; kz < NZ; ++kz) akz[kz] = 0;
        int np = 0;
        for (int p = 0; p < NY * NZ; ++p) {
            if (apnt[p]) {
                apnt[np++] = static_cast<unsigned short>(p);
                akz[p % NZ] = 1;
            }
        }
        n_apnt = np;
        int nz = 0;
        for (int kz = 0; kz < NZ; ++kz)
            if (akz[kz]) akz[nz++] = static_cast<unsigned short>(kz);
        n_akz = nz;
    }
}
template <int TR>
__device__ __forceinline__ void lrx_pruned_fwd_y(lrx_c2* __restrict__ bank,
                                                 const unsigned short* __restrict__ akz, int n_akz) {
    if constexpr (NY > 1) {
        const int n_lines = NX * n_akz;
        if (n_lines > 0) {
            int j, li;
            for (int l = threadIdx.x; l < TR * n_lines; l += blockDim.x) {
                lrx_kbox::line_of<TR>(l, n_lines, j, li);
                const int kx = li / n_akz, kz = static_cast<int>(akz[li - kx * n_akz]);
                lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(
                    bank + j * KG::RS + kx * NY * KG::ZP + kz, KG::ZP);
            }
        }
        __syncthreads();
    } else {
        (void)bank; (void)akz; (void)n_akz;
    }
}
template <int TR>
__device__ __forceinline__ void lrx_pruned_fwd_x(lrx_c2* __restrict__ bank,
                                                 const unsigned short* __restrict__ apnt, int n_apnt) {
    if constexpr (NX > 1) {
        if (n_apnt > 0) {
            int j, li;
            for (int l = threadIdx.x; l < TR * n_apnt; l += blockDim.x) {
                lrx_kbox::line_of<TR>(l, n_apnt, j, li);
                const int pnt = static_cast<int>(apnt[li]);
                lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(
                    bank + j * KG::RS + KG::plane_at(pnt), NY * KG::ZP);
            }
        }
        __syncthreads();
    } else {
        (void)bank; (void)apnt; (void)n_apnt;
    }
}
template <int TR, class Store>
__device__ __forceinline__ void lrx_pruned_store_tile(const lrx_c2* __restrict__ bank, long long col0,
                                                      long long ncols, const Store& st,
                                                      const unsigned short* __restrict__ apnt, int n_apnt) {
    const int n_items = TR * NX * n_apnt;
    for (int i = threadIdx.x; i < n_items; i += blockDim.x) {
        const int j = i % TR;
        const int q = i / TR;
        const int kx = q / n_apnt;
        const int pnt = static_cast<int>(apnt[q - kx * n_apnt]);
        const int k = kx * NY * NZ + pnt;
        if (col0 + j < ncols) st.put(k, col0 + j, bank[j * KG::RS + KG::at(k)]);
    }
    __syncthreads();
}

// Pruned forward (z, y) plane pass + store for 3-pass palindrome split arms (Mode 7 & W-parent arm 1).
// Because forward x-FFT already ran in the x-pencil mid pass, kx is already in frequency space:
//   - Planes kx with no kept kout[kx * NY * NZ + p] >= 0 are skipped completely.
//   - On active kx planes, forward y-FFT runs only on active kz; only kept entries call st.put.
// Uses compact unsigned char akz_sm[NZ] + int n_akz (<= 64 B static LDS for NZ <= 40).
template <int TP, class Load, class Store>
__device__ void lrx_pruned_plane_fwd_store(
    lrx_c2* __restrict__ sm, long long ncols, const Load& ld, const Store& st,
    const int* __restrict__ kout, const lrx_kbox::Live& lv) {
    static_assert(NZ <= 255, "akz_sm uses unsigned char indices");
    using G = lrx_kbox::Geo<NX, NY, NZ>;
    __shared__ unsigned char akz_sm[NZ];
    __shared__ int n_akz;
    const long long b = lv.b(), e = lv.e(ncols), nct = (e - b + TP - 1) / TP;
    int last_kx = -1;
    for (long long w = blockIdx.x; w < static_cast<long long>(NX) * nct; w += gridDim.x) {
        const int kx = static_cast<int>(w / nct);
        const long long c0 = b + (w % nct) * TP;
        if (kx != last_kx) {
            last_kx = kx;
            for (int kz = threadIdx.x; kz < NZ; kz += blockDim.x) {
                unsigned char any = (kout == nullptr) ? 1u : 0u;
                if (!any) {
                    const int base = kx * NY * NZ + kz;
#pragma unroll 1
                    for (int ky = 0; ky < NY; ++ky) {
                        if (kout[base + ky * NZ] >= 0) { any = 1u; break; }
                    }
                }
                akz_sm[kz] = any;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int nz = 0;
                for (int kz = 0; kz < NZ; ++kz)
                    if (akz_sm[kz]) akz_sm[nz++] = static_cast<unsigned char>(kz);
                n_akz = nz;
            }
            __syncthreads();
        }
        if (n_akz == 0) continue;
        // Batch 4 yb global loads into registers before LDS stores (disjoint live range from
        // line_fft, 4x memory-level parallelism without vmcnt(0) serialization).
        constexpr int kStageElems = NY * NZ * TP;
        constexpr int kBatch = 4;
        const int step = static_cast<int>(blockDim.x);
        for (int base = static_cast<int>(threadIdx.x); base < kStageElems; base += kBatch * step) {
            lrx_c2 tmp[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                const int i = base + u * step;
                if (i < kStageElems) {
                    const int t = i % TP, p = i / TP, k = kx * NY * NZ + p;
                    tmp[u] = (c0 + t < e) ? *ld.stage(k, c0 + t) : lrx_c2{0.0, 0.0};
                }
            }
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                const int i = base + u * step;
                if (i < kStageElems) {
                    const int t = i % TP, p = i / TP;
                    sm[t * G::PR + G::plane_at(p)] = tmp[u];
                }
            }
        }
        __syncthreads();
        if constexpr (NZ > 1) {
            for (int l = threadIdx.x; l < TP * NY; l += blockDim.x) {
                int j, li;
                lrx_kbox::line_of<TP>(l, NY, j, li);
                lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::forward>(
                    sm + j * G::PR + li * G::ZP, 1);
            }
            __syncthreads();
        }
        if constexpr (NY > 1) {
            const int n_lines = n_akz;
            for (int l = threadIdx.x; l < TP * n_lines; l += blockDim.x) {
                int j, li;
                lrx_kbox::line_of<TP>(l, n_lines, j, li);
                const int kz = static_cast<int>(akz_sm[li]);
                lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(
                    sm + j * G::PR + kz, G::ZP);
            }
            __syncthreads();
        }
        const int n_pts = NY * n_akz;
        for (int i = threadIdx.x; i < n_pts * TP; i += blockDim.x) {
            const int t = i % TP, q = i / TP;
            if (c0 + t >= e) continue;
            const int ky = q / n_akz, kz = static_cast<int>(akz_sm[q - ky * n_akz]);
            const int p = ky * NZ + kz, k = kx * NY * NZ + p;
            const int ko = (kout != nullptr) ? kout[k] : k;
            if (ko < 0) continue;
            st.put_ko(static_cast<long long>(ko), c0 + t, sm[t * G::PR + G::plane_at(p)]);
        }
        __syncthreads();
    }
    lrx_kbox::zero_dead<NX * NY * NZ, lrx_c2>(ncols, lv, st);
}

// ---- Mode 7 Load / Mid / Store functors ------------------------------------------------------
struct M7Load {                                // direct Load: whole spin groups with spin fast-paths
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab* t;
    long long my, pairs, p0;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long ncols) const {
        const XBlock xb = lrx_x_block(*t);
        const int groups = width / SS;
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, j = i % groups;
            const long long c = col0 + static_cast<long long>(j) * SS;
            const long long pr = p0 + col0 / SS + j;
            const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
            if (c < ncols && pr < pairs && xx < xb.mx) {
                lrx_c2 g[NS][NS], u[NS][NS], ur[NS][NS], out[NS][NS];
                lrx_unfold_pair<NS, NS, false>(gp, gt, *t, k, xx, yy, g, u, ur);
                lrx_spin_apply_same<NS>(u, g, out);
#pragma unroll
                for (int a = 0; a < NS; ++a)
#pragma unroll
                    for (int b = 0; b < NS; ++b) view(k, j * SS + a * NS + b) = out[a][b];
            } else {
#pragma unroll
                for (int ab = 0; ab < SS; ++ab) view(k, j * SS + ab) = lrx_c2{0.0, 0.0};
            }
        }
    }
};

struct M7Mid {                                 // the pair's kernel V[k, x, y] on its whole group
    const lrx_c2* __restrict__ kern;
    XBlock xb;
    long long my, p0;
    __device__ lrx_c2 w(int k, long long pr) const {
        const long long rx = pr / my, yy = pr - rx * my;
        const long long xx = lrx_x_of(xb, rx) < xb.mx ? lrx_x_of(xb, rx) : xb.mx - 1;
        return kern[(static_cast<long long>(k) * xb.mx + xx) * my + yy];
    }
    __device__ lrx_c2 operator()(int k, long long col, lrx_c2 v) const { return lrx_mul(v, w(k, p0 + col / SS)); }
    template <class Get>
    __device__ void group(int k, long long pr, const Get& get) const {
        const lrx_c2 wv = w(k, p0 + pr);
#pragma unroll
        for (int q = 0; q < SS; ++q) get(q) = lrx_mul(get(q), wv);
    }
};

struct M7Store {                               // U[(ko, a, rx, b, y)], full-k row k at kout[k]
    lrx_c2* y;
    const UnfoldTab* t;
    long long rows, my;
    double scale;
    long long c0;
    __device__ __forceinline__ void put_ko(long long ko, long long col, lrx_c2 v) const {
        const long long pr = (c0 + col) / SS, rx = pr / my, yy = pr - rx * my;
        const int m = static_cast<int>((c0 + col) % SS), a = m / NS, b = m % NS;
        lrx_kbox::store_nt(y + ((ko * NS + a) * rows + rx) * (my * NS) + b * my + yy,
                           lrx_c2{v.x * scale, v.y * scale});
    }
    __device__ __forceinline__ void put(int k, long long col, lrx_c2 v) const {
        const long long ko = lrx_out_row(*t, k);
        if (ko < 0) return;
        put_ko(ko, col, v);
    }
};

// Column-resident pass with two-stage (y, x) IBZ output pruning on the forward transform
// (shared by Mode 7 arm 2 and fused scalar W-parent arm 2).
template <class Mid>
__device__ void lrx_m7_col_body(lrx_c2* __restrict__ sm, lrx_c2* __restrict__ yb,
                                lrx_c2* __restrict__ y, const UnfoldTab& t, double scale,
                                long long pb0, long long npairs, const Mid& mid,
                                const lrx_kbox::Live& lv) {
    __shared__ unsigned short apnt[NY * NZ];
    __shared__ unsigned short akz[NZ];
    __shared__ int n_apnt, n_akz;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, ncols = npairs * SS;
    const M7Store st{y, &t, xb.rows, my, scale, pb0 * SS};
    const bool prune_out = (t.kout != nullptr);
    if (prune_out) {
        lrx_mark_out_plane(t, apnt);
        __syncthreads();
        lrx_compact_out_plane(apnt, akz, n_apnt, n_akz);
        __syncthreads();
    }
    const long long e = lv.e(ncols);
    for (long long col = lv.b() + blockIdx.x; col < e; col += gridDim.x) {
        lrx_kbox::stage_tile<NX, NY, NZ, 1>(sm, col, ncols, lrx_kbox::PlainK<lrx_c2>{yb, NK});
        for (int l = threadIdx.x; l < NY * NZ; l += blockDim.x) {
            lrx_c2* p = sm + KG::plane_at(l);
            if constexpr (NX > 1) lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::inverse>(p, NY * KG::ZP);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) p[kx * NY * KG::ZP] = mid(kx * NY * NZ + l, col, p[kx * NY * KG::ZP]);
        }
        __syncthreads();
        if (prune_out) {
            lrx_kbox::axis_pass<NX, NY, NZ, 1, 0, lrx_kbox::fft_direction::forward, 2>(sm);
            lrx_pruned_fwd_y<1>(sm, akz, n_akz);
            lrx_pruned_fwd_x<1>(sm, apnt, n_apnt);
            lrx_pruned_store_tile<1>(sm, col, ncols, st, apnt, n_apnt);
        } else {
            lrx_kbox::transform3<NX, NY, NZ, 1, 0, lrx_kbox::fft_direction::forward>(sm);
            lrx_kbox::store_tile<NX, NY, NZ, 1>(sm, col, ncols, st);
        }
    }
    lrx_kbox::zero_dead<NK, lrx_c2>(ncols, lv, st);
}

// ---- Fused single-arm m7f (ROCm port of CUDA Wave 7 m7f) -------------------------------------
#if LRX_ARM == 0 && LRX_M7F && LRX_WA == 0
static_assert(TRC % SS == 0, "m7f tiles hold whole spin groups");
namespace m7f {
constexpr int NT = TRC;
constexpr int TPP = TRC / SS;
constexpr long long BANK_BYTES = static_cast<long long>(TRC) * RS * 16;
constexpr long long APNT_BYTES = ((2LL * NY * NZ + 15) / 16) * 16;
constexpr long long KOUT_BYTES = LRX_M7F_SMEM_KOUT ? ((4LL * NK + 15) / 16) * 16 : 0;

struct Span {
    long long cb, ce;
    long long lo, nrow, my, pairs;
    XBlock xb;
};
__device__ __forceinline__ Span span_of(long long cb, long long ce, long long my, long long pairs,
                                        const XBlock& xb) {
    const long long per_row = my * SS;
    return Span{cb, ce, cb / per_row, (ce - cb) / per_row, my, pairs, xb};
}
struct ColInfo {
    long long pr, rx, yy, xx;
    int a, b;
    bool live, real;
};
__device__ __forceinline__ ColInfo col_info(const Span& s, long long col) {
    ColInfo c;
    c.live = col < s.ce;
    const int m = static_cast<int>((col - s.cb) % SS);
    c.a = m / NS;
    c.b = m % NS;
    if (c.live) {
        int r, yy;
        lrx_kbox::orbit_pair((col - s.cb) / SS, static_cast<int>(s.nrow), static_cast<int>(s.my), r, yy);
        c.rx = s.lo + r;
        c.yy = yy;
    } else {
        c.rx = 0; c.yy = 0;
    }
    c.pr = c.rx * s.my + c.yy;
    c.xx = lrx_x_of(s.xb, c.rx);
    c.real = c.live && c.pr < s.pairs && c.xx < s.xb.mx;
    return c;
}
using PInfo = lrx_kbox::PairInfo;
__device__ __forceinline__ void fill_pinfo(PInfo* pi, const Span& sp, long long col0) {
    for (int jp = threadIdx.x; jp < TPP; jp += blockDim.x) {
        const ColInfo ci = col_info(sp, col0 + static_cast<long long>(jp) * SS);
        pi[jp] = PInfo{static_cast<int>(ci.xx), static_cast<int>(ci.yy), static_cast<int>(ci.rx),
                       (ci.live ? 1 : 0) | (ci.real ? 2 : 0)};
    }
}
__device__ __forceinline__ int kout_of(const UnfoldTab& t, const int* __restrict__ kout_sm, int k) {
#if LRX_M7F_SMEM_KOUT
    (void)t;
    return kout_sm[k];
#else
    (void)kout_sm;
    return static_cast<int>(lrx_out_row(t, k));
#endif
}
__device__ __forceinline__ void preload(const UnfoldTab& t, const Span& sp, long long col0,
                                        PInfo* __restrict__ p0, unsigned short* __restrict__ apnt_sm,
                                        int* __restrict__ kout_sm, lrx_c2* __restrict__ spin_sm,
                                        unsigned char* __restrict__ stag_sm,
                                        unsigned short* __restrict__ akz, int& n_apnt, int& n_akz) {
    (void)kout_sm; (void)spin_sm; (void)stag_sm;
#if LRX_M7F_SMEM_KOUT
    for (int k = threadIdx.x; k < NK; k += blockDim.x)
        kout_sm[k] = t.kout ? t.kout[k] : k;
#endif
#if LRX_M7F_SMEM_SPIN == 1
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
    for (int i = threadIdx.x; i < NK * SS; i += blockDim.x)
        spin_sm[i] = spin_g[i];
#elif LRX_M7F_SMEM_SPIN == 2
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
    for (int k = threadIdx.x; k < NK; k += blockDim.x) {
        unsigned char tag = 3u;
        if constexpr (NS == 1) {
            const lrx_c2 u0 = spin_g[k];
            tag = (u0.y == 0.0 && (u0.x == 1.0 || u0.x == -1.0)) ? 0u : 1u;
        } else if constexpr (NS == 2) {
            const lrx_c2* uk = spin_g + static_cast<long long>(k) * 4;
            const lrx_c2 u00 = uk[0], u01 = uk[1], u10 = uk[2], u11 = uk[3];
            if (u01.x == 0.0 && u01.y == 0.0 && u10.x == 0.0 && u10.y == 0.0) {
                tag = (u00.y == 0.0 && u11.y == 0.0 &&
                       ((u00.x == 1.0 && u11.x == 1.0) || (u00.x == -1.0 && u11.x == -1.0))) ? 0u : 1u;
            } else if (u00.x == 0.0 && u00.y == 0.0 && u11.x == 0.0 && u11.y == 0.0) {
                tag = 2u;
            }
        } else {
            const lrx_c2* uk = spin_g + static_cast<long long>(k) * SS;
            bool diag = true;
#pragma unroll
            for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                for (int bb = 0; bb < NS; ++bb)
                    if (aa != bb && (uk[aa * NS + bb].x != 0.0 || uk[aa * NS + bb].y != 0.0)) diag = false;
            if (diag) {
                bool pm_id = (uk[0].y == 0.0 && (uk[0].x == 1.0 || uk[0].x == -1.0));
                if (pm_id) {
                    const double s0 = uk[0].x;
#pragma unroll
                    for (int aa = 1; aa < NS; ++aa)
                        if (uk[aa * NS + aa].x != s0 || uk[aa * NS + aa].y != 0.0) pm_id = false;
                }
                tag = pm_id ? 0u : 1u;
            }
        }
        stag_sm[k] = tag;
    }
#endif
    lrx_mark_out_plane(t, apnt_sm);
    if (col0 < sp.ce) fill_pinfo(p0, sp, col0);
    __syncthreads();
    lrx_compact_out_plane(apnt_sm, akz, n_apnt, n_akz);
    __syncthreads();
}

template <int SL = NS>
__device__ __forceinline__ void apply_spin_cached(const lrx_c2* __restrict__ spin_g,
                                                  const lrx_c2* __restrict__ spin_sm,
                                                  const unsigned char* __restrict__ stag_sm,
                                                  int k, const lrx_c2 (&g)[SL][SL],
                                                  lrx_c2 (&out)[SL][SL]) {
    (void)spin_g; (void)spin_sm; (void)stag_sm;
#if LRX_M7F_SMEM_SPIN == 1
    lrx_c2 uu[SL][SL];
    const lrx_c2* uk = spin_sm + static_cast<long long>(k) * SL * SL;
#pragma unroll
    for (int aa = 0; aa < SL; ++aa)
#pragma unroll
        for (int bb = 0; bb < SL; ++bb) uu[aa][bb] = uk[aa * SL + bb];
    lrx_spin_apply_same<SL>(uu, g, out);
#elif LRX_M7F_SMEM_SPIN == 2
    const unsigned char tag = stag_sm[k];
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
#else
    lrx_c2 uu[SL][SL];
#pragma unroll
    for (int aa = 0; aa < SL; ++aa)
#pragma unroll
        for (int bb = 0; bb < SL; ++bb) uu[aa][bb] = spin_g[(static_cast<long long>(k) * SL + aa) * SL + bb];
    lrx_spin_apply_same<SL>(uu, g, out);
#endif
}

// Gather + phase + spin-rotate directly into the padded/XOR bank.
__device__ __forceinline__ void gather(lrx_c2* __restrict__ bank, const lrx_c2* __restrict__ gp,
                                       const lrx_c2* __restrict__ gt, const UnfoldTab& t,
                                       const PInfo* __restrict__ pi,
                                       const lrx_c2* __restrict__ spin_sm,
                                       const unsigned char* __restrict__ stag_sm) {
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
    const long long ml_nl = t.ml * t.nl;
    constexpr int GITEMS = NK * TPP;
    for (int i = threadIdx.x; i < GITEMS; i += blockDim.x) {
        const int k = i / TPP, jp = i - k * TPP;
        const PInfo p = pi[jp];
        const int row0 = jp * SS;
        if ((p.flags & 2) == 0) {
#pragma unroll
            for (int e = 0; e < SS; ++e) bank[lrx_ubank_idx(row0 + e, k)] = lrx_c2{0.0, 0.0};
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
            for (int e = 0; e < SS; ++e) bank[lrx_ubank_idx(row0 + e, k)] = lrx_c2{0.0, 0.0};
            continue;
        }
        const bool anti = trs_k != 0;
        const bool conj_row = anti && t.conj_trs == 1;
        const bool conj_src = anti && t.conj_trs == 2;
        const lrx_c2* src = ((anti && t.conj_trs == 0) ? gt : gp) + static_cast<long long>(row_k) * ml_nl;
        lrx_c2 nph_v[NS], g[NS][NS], out[NS][NS];
        const long long rbase = static_cast<long long>(k) * t.nl + static_cast<long long>(p.yy) * NS;
#pragma unroll
        for (int d = 0; d < NS; ++d) nph_v[d] = nph[rbase + d];
        const long long lbase = static_cast<long long>(k) * t.ml + static_cast<long long>(p.xx) * NS;
#pragma unroll
        for (int c = 0; c < NS; ++c) {
            const lrx_c2 mp = mph[lbase + c];
#pragma unroll
            for (int d = 0; d < NS; ++d) {
                lrx_c2 v{0.0, 0.0};
                if (vm & (1u << (c * NS + d))) {
                    lrx_c2 sv = src[static_cast<long long>(ls[c]) * t.nl + rs[d]];
                    if (conj_src) sv.y = -sv.y;
                    v = lrx_mulf(lrx_mulf(mp, sv), nph_v[d]);
                    if (conj_row) v.y = -v.y;
                }
                g[c][d] = v;
            }
        }
        apply_spin_cached(spin_g, spin_sm, stag_sm, k, g, out);
#pragma unroll
        for (int aa = 0; aa < NS; ++aa)
#pragma unroll
            for (int bb = 0; bb < NS; ++bb) bank[lrx_ubank_idx(row0 + aa * NS + bb, k)] = out[aa][bb];
    }
    __syncthreads();
}

// Phase C: inverse x + W_R multiply in registers.  For spinor (SS = 4) and bispinor (SS = 16),
// SS consecutive wavefront lanes share (pnt, q.xx, q.yy): only lane % SS == 0 loads W_R and
// broadcasts via lrx_kbox::lane_read (__shfl on ROCm wavefront-64 -> 4x / 16x fewer W_R loads).
__device__ __forceinline__ void mid_x(lrx_c2* __restrict__ bank, const lrx_c2* __restrict__ kern,
                                      const Span& sp, const PInfo* __restrict__ pi) {
    const XBlock& xb = sp.xb;
    const long long my = sp.my;
    constexpr int ITEMS = NY * NZ * NT;
    constexpr bool kShflW = (SS > 1) && (SS <= lrx_kbox::kWarp) && ((SS & (SS - 1)) == 0);
    const long long kxs = static_cast<long long>(NY) * NZ * xb.mx * my;
    for (int i0 = 0; i0 < ITEMS; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool active = i < ITEMS;
        const int j = active ? (i % NT) : 0;
        const int pnt = active ? (i / NT) : 0;
        const PInfo q = active ? pi[j / SS] : PInfo{0, 0, 0, 0};
        const bool live = active && ((q.flags & 1) != 0);
        lrx_c2 v[NX];
        if (active) {
            if constexpr (BANK_XOR) {
                const int sw = j & 7;
                const lrx_c2* bj = bank + j * RS;
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v[kx] = bj[(kx * NY * NZ + pnt) ^ sw];
            } else {
                const lrx_c2* p = bank + j * KG::RS + KG::plane_at(pnt);
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * KG::ZP];
            }
            if constexpr (NX > 1) lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::inverse>(v, 1);
        }
        if constexpr (kShflW) {
            const int src_lane = static_cast<int>(threadIdx.x & (lrx_kbox::kWarp - 1)) & ~(SS - 1);
            const bool is_leader = (threadIdx.x & (SS - 1)) == 0;
            const long long xr = (static_cast<long long>(q.xx) < xb.mx) ? static_cast<long long>(q.xx) : (xb.mx - 1);
            const lrx_c2* __restrict__ kp = kern + (static_cast<long long>(pnt) * xb.mx + xr) * my + q.yy;
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) {
                lrx_c2 wk{0.0, 0.0};
                if (live && is_leader) wk = kp[kx * kxs];
                wk = lrx_kbox::lane_read(wk, src_lane);
                if (live) v[kx] = lrx_mul(v[kx], wk);
            }
        } else if (live) {
            const long long xr = (static_cast<long long>(q.xx) < xb.mx) ? static_cast<long long>(q.xx) : (xb.mx - 1);
            const lrx_c2* __restrict__ kp = kern + (static_cast<long long>(pnt) * xb.mx + xr) * my + q.yy;
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_mul(v[kx], kp[kx * kxs]);
        }
        if (active) {
            if constexpr (BANK_XOR) {
                const int sw = j & 7;
                lrx_c2* bj = bank + j * RS;
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) bj[(kx * NY * NZ + pnt) ^ sw] = v[kx];
            } else {
                lrx_c2* p = bank + j * KG::RS + KG::plane_at(pnt);
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) p[kx * NY * KG::ZP] = v[kx];
            }
        }
    }
    __syncthreads();
}

// Phase F: compacted forward x (active (ky, kz) lines only) and store of kept kout rows.
__device__ __forceinline__ void store_x(const lrx_c2* __restrict__ bank, lrx_c2* __restrict__ y,
                                        const UnfoldTab& t, const Span& sp, double scale,
                                        const PInfo* __restrict__ pi, PInfo* __restrict__ pnext,
                                        long long col_next, const int* __restrict__ kout_sm,
                                        const unsigned short* __restrict__ apnt_sm, int n_apnt) {
    const XBlock& xb = sp.xb;
    const long long my = sp.my;
    const long long rows = xb.rows;
    const long long my_ns = my * NS;
    const long long kstride = static_cast<long long>(NS) * rows * my_ns;
    if (col_next < sp.ce) fill_pinfo(pnext, sp, col_next);
    const int items = n_apnt * NT;
    for (int i = threadIdx.x; i < items; i += blockDim.x) {
        const int j = i % NT, pnt = static_cast<int>(apnt_sm[i / NT]);
        const PInfo q = pi[j / SS];
        if (!(q.flags & 1)) continue;
        const int a = (j % SS) / NS, b = j % NS;
        int ko[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) ko[kx] = kout_of(t, kout_sm, kx * NY * NZ + pnt);
        lrx_c2 v[NX];
        if constexpr (BANK_XOR) {
            const int sw = j & 7;
            const lrx_c2* bj = bank + j * RS;
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = bj[(kx * NY * NZ + pnt) ^ sw];
        } else {
            const lrx_c2* p = bank + j * KG::RS + KG::plane_at(pnt);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * KG::ZP];
        }
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(v, 1);
        const long long base = (a * rows + q.rx) * my_ns + b * my + q.yy;
#pragma unroll
        for (int kx = 0; kx < NX; ++kx)
            if (ko[kx] >= 0) y[ko[kx] * kstride + base] = lrx_c2{v[kx].x * scale, v[kx].y * scale};
    }
    __syncthreads();
}
}  // namespace m7f
#endif

// ---- Mode 7 fused W_wedge (LRX_WA > 0) -------------------------------------------------------
#if LRX_WA > 0
constexpr int WA = LRX_WA, WB = LRX_WB, WS = WA * WB, TGRP = SS + WS;

#if LRX_ARM == 0
static_assert(TRC % TGRP == 0, "W_wedge single-arm tiles hold whole (G + W) pair groups");
constexpr int WTPP = TRC / TGRP;

struct M7WedgeLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab *t, *tw;
    const WedgeArgs* wa;
    long long my, pairs;
    bool g_spin_id, w_spin_id;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long) const {
        const XBlock xb = lrx_x_block(*t);
        const long long ml_nl = t->ml * t->nl;
        const long long wml_wnl = tw->ml * tw->nl;
        (void)ml_nl;
        (void)wml_wnl;
        const int groups = width / TGRP;
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, j = i % groups;
            const long long pr = col0 / TGRP + j;
            const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
            if (pr < pairs && xx < xb.mx) {
                if constexpr (NS == 1 && WA == 1 && WB == 1) {
                    // Scalar G & W fast-path: skip spin global loads and spin matmuls whenever
                    // the block-prechecked +-1 spin identity holds (all physical scalar runs),
                    // and skip phase/row loads on empty (ls < 0 || rs < 0) cells.
                    lrx_c2 gv{0.0, 0.0};
                    {
                        const int ls = t->lsrc[static_cast<long long>(k) * t->ml + xx];
                        const int rs = t->rsrc[static_cast<long long>(k) * t->nl + yy];
                        if (ls >= 0 && rs >= 0) {
                            const bool anti = t->trs[k] != 0;
                            const lrx_c2* src = ((anti && t->conj_trs == 0) ? gt : gp)
                                                + static_cast<long long>(t->row[k]) * ml_nl;
                            lrx_c2 sv = src[static_cast<long long>(ls) * t->nl + rs];
                            if (anti && t->conj_trs == 2) sv.y = -sv.y;
                            const lrx_c2 mp = reinterpret_cast<const lrx_c2*>(t->mph)[static_cast<long long>(k) * t->ml + xx];
                            const lrx_c2 np = reinterpret_cast<const lrx_c2*>(t->nph)[static_cast<long long>(k) * t->nl + yy];
                            gv = lrx_mulf(lrx_mulf(mp, sv), np);
                            if (anti && t->conj_trs == 1) gv.y = -gv.y;
                            if (!g_spin_id) {
                                const lrx_c2 u0 = reinterpret_cast<const lrx_c2*>(t->spin)[k];
                                const double s = fma(u0.x, u0.x, u0.y * u0.y);
                                gv = lrx_c2{gv.x * s, gv.y * s};
                            }
                        }
                    }
                    view(k, j * TGRP) = gv;
                    lrx_c2 wv{0.0, 0.0};
                    {
                        const int ls = tw->lsrc[static_cast<long long>(k) * tw->ml + xx];
                        const int rs = tw->rsrc[static_cast<long long>(k) * tw->nl + yy];
                        if (ls >= 0 && rs >= 0) {
                            const bool anti = tw->trs[k] != 0;
                            const lrx_c2* src = ((anti && tw->conj_trs == 0) ? wa->wt : wa->wp)
                                                + static_cast<long long>(tw->row[k]) * wml_wnl;
                            lrx_c2 sv = src[static_cast<long long>(ls) * tw->nl + rs];
                            if (anti && tw->conj_trs == 2) sv.y = -sv.y;
                            const lrx_c2 mp = reinterpret_cast<const lrx_c2*>(tw->mph)[static_cast<long long>(k) * tw->ml + xx];
                            const lrx_c2 np = reinterpret_cast<const lrx_c2*>(tw->nph)[static_cast<long long>(k) * tw->nl + yy];
                            wv = lrx_mulf(lrx_mulf(mp, sv), np);
                            if (anti && tw->conj_trs == 1) wv.y = -wv.y;
                            if (!w_spin_id) {
                                const lrx_c2 wl = reinterpret_cast<const lrx_c2*>(tw->spin)[k];
                                const lrx_c2 wr = reinterpret_cast<const lrx_c2*>(tw->spin_r ? tw->spin_r : tw->spin)[k];
                                const lrx_c2 lft = lrx_mulf(wl, wv);
                                wv = lrx_c2{fma(lft.x, wr.x, lft.y * wr.y), fma(lft.y, wr.x, -(lft.x * wr.y))};
                            }
                        }
                    }
                    view(k, j * TGRP + 1) = wv;
                } else {
                    lrx_c2 g[NS][NS], u[NS][NS], ur[NS][NS], out[NS][NS];
                    lrx_unfold_pair<NS, NS, false>(gp, gt, *t, k, xx, yy, g, u, ur);
                    lrx_spin_apply_same<NS>(u, g, out);
#pragma unroll
                    for (int a = 0; a < NS; ++a)
#pragma unroll
                        for (int b = 0; b < NS; ++b) view(k, j * TGRP + a * NS + b) = out[a][b];
                    lrx_c2 wg[WA][WB], wu[WA][WA], wur[WB][WB];
                    lrx_unfold_pair<WA, WB>(wa->wp, wa->wt, *tw, k, xx, yy, wg, wu, wur);
#pragma unroll
                    for (int a = 0; a < WA; ++a) {
                        lrx_c2 wout[WB];
                        lrx_spin_row<WA, WB>(wu, wur, wg, a, wout);
#pragma unroll
                        for (int b = 0; b < WB; ++b) view(k, j * TGRP + SS + a * WB + b) = wout[b];
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < TGRP; ++e) view(k, j * TGRP + e) = lrx_c2{0.0, 0.0};
            }
        }
    }
};

// Multi-branch helper: load and inverse-FFT ONLY the G rows (slots 0..SS-1 per group),
// leaving the already-transformed W rows (slots SS..TGRP-1) intact in shared memory.
__device__ __forceinline__ void m7w_load_inv_g_only(lrx_c2* __restrict__ bank,
                                                    const lrx_c2* __restrict__ gp,
                                                    const lrx_c2* __restrict__ gt,
                                                    const UnfoldTab& t, long long my,
                                                    long long pairs, long long p0, long long p_end,
                                                    bool g_spin_id) {
    const XBlock xb = lrx_x_block(t);
    const long long ml_nl = t.ml * t.nl;
    (void)ml_nl;
    for (int i = threadIdx.x; i < NK * WTPP; i += blockDim.x) {
        const int k = i / WTPP, j = i % WTPP;
        const long long pr = p0 + j;
        const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
        if (pr < p_end && pr < pairs && xx < xb.mx) {
            if constexpr (NS == 1) {
                lrx_c2 gv{0.0, 0.0};
                const int ls = t.lsrc[static_cast<long long>(k) * t.ml + xx];
                const int rs = t.rsrc[static_cast<long long>(k) * t.nl + yy];
                if (ls >= 0 && rs >= 0) {
                    const bool anti = t.trs[k] != 0;
                    const lrx_c2* src = ((anti && t.conj_trs == 0) ? gt : gp)
                                        + static_cast<long long>(t.row[k]) * ml_nl;
                    lrx_c2 sv = src[static_cast<long long>(ls) * t.nl + rs];
                    if (anti && t.conj_trs == 2) sv.y = -sv.y;
                    const lrx_c2 mp = reinterpret_cast<const lrx_c2*>(t.mph)[static_cast<long long>(k) * t.ml + xx];
                    const lrx_c2 np = reinterpret_cast<const lrx_c2*>(t.nph)[static_cast<long long>(k) * t.nl + yy];
                    gv = lrx_mulf(lrx_mulf(mp, sv), np);
                    if (anti && t.conj_trs == 1) gv.y = -gv.y;
                    if (!g_spin_id) {
                        const lrx_c2 u0 = reinterpret_cast<const lrx_c2*>(t.spin)[k];
                        const double s = fma(u0.x, u0.x, u0.y * u0.y);
                        gv = lrx_c2{gv.x * s, gv.y * s};
                    }
                }
                bank[lrx_ubank_idx(j * TGRP, k)] = gv;
            } else {
                (void)g_spin_id;
                lrx_c2 g[NS][NS], u[NS][NS], ur[NS][NS], out[NS][NS];
                lrx_unfold_pair<NS, NS, false>(gp, gt, t, k, xx, yy, g, u, ur);
                lrx_spin_apply_same<NS>(u, g, out);
#pragma unroll
                for (int a = 0; a < NS; ++a)
#pragma unroll
                    for (int b = 0; b < NS; ++b)
                        bank[lrx_ubank_idx(j * TGRP + a * NS + b, k)] = out[a][b];
            }
        } else {
#pragma unroll
            for (int ab = 0; ab < SS; ++ab)
                bank[lrx_ubank_idx(j * TGRP + ab, k)] = lrx_c2{0.0, 0.0};
        }
    }
    __syncthreads();
    constexpr int GCOLS = WTPP * SS;
    auto brow = [](int c) -> int { return (c / SS) * TGRP + (c % SS); };
    if constexpr (NZ > 1) {
        constexpr int n = NX * NY;
        int j, li;
        for (int l = threadIdx.x; l < GCOLS * n; l += blockDim.x) {
            lrx_kbox::line_of<GCOLS>(l, n, j, li);
            const int rj = brow(j);
            if constexpr (BANK_XOR) {
                const int sw = rj & 7, base = li * NZ;
                lrx_c2* bj = bank + rj * RS;
                lrx_c2 v[NZ];
#pragma unroll
                for (int e = 0; e < NZ; ++e) v[e] = bj[(base + e) ^ sw];
                lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::inverse>(v, 1);
#pragma unroll
                for (int e = 0; e < NZ; ++e) bj[(base + e) ^ sw] = v[e];
            } else {
                lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::inverse>(
                    bank + rj * KG::RS + li * KG::ZP, 1);
            }
        }
        __syncthreads();
    }
    if constexpr (NY > 1) {
        constexpr int n = NX * NZ;
        int j, li;
        for (int l = threadIdx.x; l < GCOLS * n; l += blockDim.x) {
            lrx_kbox::line_of<GCOLS>(l, n, j, li);
            const int rj = brow(j);
            if constexpr (BANK_XOR) {
                const int sw = rj & 7, base = (li / NZ) * (NY * NZ) + (li % NZ);
                lrx_c2* bj = bank + rj * RS;
                lrx_c2 v[NY];
#pragma unroll
                for (int e = 0; e < NY; ++e) v[e] = bj[(base + e * NZ) ^ sw];
                lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::inverse>(v, 1);
#pragma unroll
                for (int e = 0; e < NY; ++e) bj[(base + e * NZ) ^ sw] = v[e];
            } else {
                lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::inverse>(
                    bank + rj * KG::RS + (li / NZ) * NY * KG::ZP + li % NZ, KG::ZP);
            }
        }
        __syncthreads();
    }
    if constexpr (NX > 1) {
        constexpr int n = NY * NZ;
        int j, li;
        for (int l = threadIdx.x; l < GCOLS * n; l += blockDim.x) {
            lrx_kbox::line_of<GCOLS>(l, n, j, li);
            const int rj = brow(j);
            if constexpr (BANK_XOR) {
                const int sw = rj & 7;
                lrx_c2* bj = bank + rj * RS;
                lrx_c2 v[NX];
#pragma unroll
                for (int e = 0; e < NX; ++e) v[e] = bj[(e * n + li) ^ sw];
                lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::inverse>(v, 1);
#pragma unroll
                for (int e = 0; e < NX; ++e) bj[(e * n + li) ^ sw] = v[e];
            } else {
                lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::inverse>(
                    bank + rj * KG::RS + KG::plane_at(li), NY * KG::ZP);
            }
        }
        __syncthreads();
    }
}

struct M7WedgeMid {
    const WedgeArgs* wa;
    template <class Get>
    __device__ void group(int, long long, const Get& get) const {
        if constexpr (WA == 1 && WB == 1) {
            const lrx_c2 wr = get(SS);
            const lrx_c2 wv{wr.x * wa->sw, wr.y * wa->sw};
#pragma unroll
            for (int q = 0; q < SS; ++q) get(q) = lrx_mul(get(q), wv);
        } else {
            lrx_c2 g[SS], out[SS];
#pragma unroll
            for (int q = 0; q < SS; ++q) { g[q] = get(q); out[q] = lrx_c2{0.0, 0.0}; }
#pragma unroll
            for (int A = 0; A < WA; ++A) {
#pragma unroll
                for (int B = 0; B < WB; ++B) {
                    const lrx_c2 wr = get(SS + A * WB + B);
                    const lrx_c2 wv{wr.x * wa->sw, wr.y * wa->sw};
#pragma unroll
                    for (int a = 0; a < NS; ++a) {
                        const int pa = static_cast<int>((wa->perm_l >> (16 * A + 4 * a)) & 15);
                        const int ca = static_cast<int>((wa->phase_l >> (8 * A + 2 * a)) & 3);
#pragma unroll
                        for (int b = 0; b < NS; ++b) {
                            const int pb = static_cast<int>((wa->perm_r >> (16 * B + 4 * b)) & 15);
                            const int cb = static_cast<int>((wa->phase_r >> (8 * B + 2 * b)) & 3);
                            const lrx_c2 gv = lrx_phase(g[pa * NS + pb], (ca + 4 - cb) & 3);
                            const lrx_c2 prod = lrx_mul(gv, wv);
                            out[a * NS + b].x += prod.x;
                            out[a * NS + b].y += prod.y;
                        }
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < SS; ++q) get(q) = out[q];
        }
    }
};

// Pruned forward transform + store on ONLY the G columns (WTPP * SS rows at (c/SS)*TGRP + c%SS).
template <class Store>
__device__ __forceinline__ void m7w_pruned_fwd_store(lrx_c2* __restrict__ bank, long long p0,
                                                     long long pairs, const Store& st,
                                                     const unsigned short* __restrict__ apnt, int n_apnt,
                                                     const unsigned short* __restrict__ akz, int n_akz) {
    constexpr int GCOLS = WTPP * SS;
    auto brow = [](int c) -> int { return (c / SS) * TGRP + (c % SS); };
    if constexpr (NZ > 1) {
        constexpr int n = NX * NY;
        int j, li;
        for (int l = threadIdx.x; l < GCOLS * n; l += blockDim.x) {
            lrx_kbox::line_of<GCOLS>(l, n, j, li);
            const int rj = brow(j);
            if constexpr (BANK_XOR) {
                const int sw = rj & 7, base = li * NZ;
                lrx_c2* bj = bank + rj * RS;
                lrx_c2 v[NZ];
#pragma unroll
                for (int e = 0; e < NZ; ++e) v[e] = bj[(base + e) ^ sw];
                lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
                for (int e = 0; e < NZ; ++e) bj[(base + e) ^ sw] = v[e];
            } else {
                lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::forward>(
                    bank + rj * KG::RS + li * KG::ZP, 1);
            }
        }
        __syncthreads();
    }
    if constexpr (NY > 1) {
        const int n_lines = NX * n_akz;
        if (n_lines > 0) {
            int j, li;
            for (int l = threadIdx.x; l < GCOLS * n_lines; l += blockDim.x) {
                lrx_kbox::line_of<GCOLS>(l, n_lines, j, li);
                const int kx = li / n_akz, kz = static_cast<int>(akz[li - kx * n_akz]);
                const int rj = brow(j);
                if constexpr (BANK_XOR) {
                    const int sw = rj & 7, base = kx * NY * NZ + kz;
                    lrx_c2* bj = bank + rj * RS;
                    lrx_c2 v[NY];
#pragma unroll
                    for (int e = 0; e < NY; ++e) v[e] = bj[(base + e * NZ) ^ sw];
                    lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
                    for (int e = 0; e < NY; ++e) bj[(base + e * NZ) ^ sw] = v[e];
                } else {
                    lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(
                        bank + rj * KG::RS + kx * NY * KG::ZP + kz, KG::ZP);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (NX > 1) {
        if (n_apnt > 0) {
            int j, li;
            for (int l = threadIdx.x; l < GCOLS * n_apnt; l += blockDim.x) {
                lrx_kbox::line_of<GCOLS>(l, n_apnt, j, li);
                const int pnt = static_cast<int>(apnt[li]);
                const int rj = brow(j);
                if constexpr (BANK_XOR) {
                    const int sw = rj & 7;
                    lrx_c2* bj = bank + rj * RS;
                    lrx_c2 v[NX];
#pragma unroll
                    for (int e = 0; e < NX; ++e) v[e] = bj[(e * NY * NZ + pnt) ^ sw];
                    lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
                    for (int e = 0; e < NX; ++e) bj[(e * NY * NZ + pnt) ^ sw] = v[e];
                } else {
                    lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(
                        bank + rj * KG::RS + KG::plane_at(pnt), NY * KG::ZP);
                }
            }
        }
        __syncthreads();
    }
    const int n_items = GCOLS * NX * n_apnt;
    for (int i = threadIdx.x; i < n_items; i += blockDim.x) {
        const int c = i % GCOLS, q = i / GCOLS;
        const int kx = q / n_apnt, pnt = static_cast<int>(apnt[q - kx * n_apnt]);
        const int k = kx * NY * NZ + pnt;
        const long long col = p0 * SS + c;
        if (col < pairs * SS) st.put(k, col, bank[lrx_ubank_idx(brow(c), k)]);
    }
    __syncthreads();
}

#if LRX_BANK_XOR
struct M7WBankViewXor {
    lrx_c2* bank;
    __device__ __forceinline__ lrx_c2& operator()(int k, int j) const {
        return bank[j * RS + (k ^ (j & 7))];
    }
};
#endif

extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINB)
lrx_kbox_m7_wparent(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt,
                    lrx_c2* __restrict__ y, UnfoldTab t, UnfoldTab tw, WedgeArgs wa,
                    double scale, const int* __restrict__ live) {
    extern __shared__ lrx_c2 sm[];
    __shared__ unsigned short apnt[NY * NZ];
    __shared__ unsigned short akz[NZ];
    __shared__ int n_apnt, n_akz;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, pairs = xb.rows * my, ncols = pairs * TGRP;
    const int n_br = t.n_br > 0 ? t.n_br : 1;
    bool g_spin_id = false, w_spin_id = false;
    if constexpr (NS == 1 && WA == 1 && WB == 1) {
        const lrx_c2* __restrict__ gs = reinterpret_cast<const lrx_c2*>(t.spin);
        const lrx_c2* __restrict__ wsl = reinterpret_cast<const lrx_c2*>(tw.spin);
        const lrx_c2* __restrict__ wsr = reinterpret_cast<const lrx_c2*>(tw.spin_r ? tw.spin_r : tw.spin);
        bool g_ok = true, w_ok = true;
        for (int k = threadIdx.x; k < NK; k += blockDim.x) {
            const lrx_c2 u = gs[k];
            if (!(u.y == 0.0 && (u.x == 1.0 || u.x == -1.0))) g_ok = false;
            const lrx_c2 wl = wsl[k], wr = wsr[k];
            if (!(wl.y == 0.0 && wr.y == 0.0 &&
                  ((wl.x == 1.0 && wr.x == 1.0) || (wl.x == -1.0 && wr.x == -1.0))))
                w_ok = false;
        }
        // 0-extra-LDS block AND reduction reusing existing n_apnt / n_akz flags (avoids HIP
        // block-AND intrinsic's hidden +256 B static LDS array on AMDGPU).
        if (threadIdx.x == 0) {
            n_apnt = 1;
            n_akz = 1;
        }
        __syncthreads();
#if (defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)) || defined(__CUDA_ARCH__)
        if (!g_ok) atomicExch(&n_apnt, 0);
        if (!w_ok) atomicExch(&n_akz, 0);
#else
        if (!g_ok) n_apnt = 0;
        if (!w_ok) n_akz = 0;
#endif
        __syncthreads();
        g_spin_id = (n_apnt != 0);
        w_spin_id = (n_akz != 0);
        __syncthreads();
    }
    const M7WedgeLoad ld0{gp, gt, &t, &tw, &wa, my, pairs, g_spin_id, w_spin_id};
    const M7WedgeMid mid{&wa};
    const lrx_kbox::Live lv_w = lrx_kbox::Live::rows(live, my * TGRP, 0, false);
    const lrx_kbox::Live lv_g = lrx_kbox::Live::rows(live, my * SS, 0, true);
    const long long cb = lv_w.b(), ce = lv_w.e(ncols);
    lrx_mark_out_plane(t, apnt);
    __syncthreads();
    lrx_compact_out_plane(apnt, akz, n_apnt, n_akz);
    __syncthreads();
    for (long long col0 = cb + static_cast<long long>(blockIdx.x) * TRC; col0 < ce;
         col0 += static_cast<long long>(gridDim.x) * TRC) {
        const long long p0 = col0 / TGRP, p_end = ce / TGRP;
        // Branch 0 loads and inverse-FFTs both G[0] and W; W stays resident in slots SS..TGRP-1.
#if LRX_BANK_XOR
        ld0.direct(M7WBankViewXor{sm}, 0, NK, col0, TRC, ce);
        __syncthreads();
        lrx_unfold_axis_pass_xor<TRC, lrx_kbox::fft_direction::inverse, 2>(sm);
        lrx_unfold_axis_pass_xor<TRC, lrx_kbox::fft_direction::inverse, 1>(sm);
        lrx_unfold_axis_pass_xor<TRC, lrx_kbox::fft_direction::inverse, 0>(sm);
        for (int i = threadIdx.x; i < WTPP * NK; i += blockDim.x) {
            const int g_idx = i % WTPP, k = i / WTPP;
            if (col0 + g_idx * TGRP >= ce) continue;
            mid.group(k, (col0 + g_idx * TGRP) / TGRP,
                      [&](int q) -> lrx_c2& { return sm[lrx_ubank_idx(g_idx * TGRP + q, k)]; });
        }
        __syncthreads();
#else
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, col0, ce, ld0);
        lrx_kbox::transform3<NX, NY, NZ, TRC, 0, lrx_kbox::fft_direction::inverse>(sm);
        lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, TGRP>(sm, col0, ce, mid);
#endif
        m7w_pruned_fwd_store(sm, p0, p_end, M7Store{y, &t, xb.rows, my, scale, 0}, apnt, n_apnt, akz, n_akz);
        for (int br = 1; br < n_br; ++br) {
            const lrx_c2* gpb = gp + static_cast<long long>(br) * t.g_stride;
            const lrx_c2* gtb = gt + static_cast<long long>(br) * t.g_stride;
            m7w_load_inv_g_only(sm, gpb, gtb, t, my, pairs, p0, p_end, g_spin_id);
#if LRX_BANK_XOR
            for (int i = threadIdx.x; i < WTPP * NK; i += blockDim.x) {
                const int g_idx = i % WTPP, k = i / WTPP;
                if (col0 + g_idx * TGRP >= ce) continue;
                mid.group(k, (col0 + g_idx * TGRP) / TGRP,
                          [&](int q) -> lrx_c2& { return sm[lrx_ubank_idx(g_idx * TGRP + q, k)]; });
            }
            __syncthreads();
#else
            lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, TGRP>(sm, col0, ce, mid);
#endif
            m7w_pruned_fwd_store(sm, p0, p_end,
                                 M7Store{y + static_cast<long long>(br) * t.u_stride, &t, xb.rows, my, scale, 0},
                                 apnt, n_apnt, akz, n_akz);
        }
    }
    for (int br = 0; br < n_br; ++br) {
        const M7Store stb{y + static_cast<long long>(br) * t.u_stride, &t, xb.rows, my, scale, 0};
        lrx_kbox::zero_dead<NK, lrx_c2>(pairs * SS, lv_g, stb);
    }
}
#else
// Split-arm fused W_wedge (LRX_ARM == 2: scalar col-resident; LRX_ARM == 1: scalar/Lorentz 3-pass palindrome).
constexpr int TRW = LRX_TRW;
static_assert(TRC % SS == 0, "W_wedge split G tiles hold whole spin groups");
static_assert(TRW % WS == 0, "W_wedge split W tiles hold whole W groups");

#define M7WS_ARGS const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, \
    lrx_c2* __restrict__ y, UnfoldTab t, UnfoldTab tw, WedgeArgs wa, double scale, \
    lrx_c2* yb, lrx_c2* yw, long long pb0, long long npairs, const int* __restrict__ live
#define M7WS_LIVE(zero) lrx_kbox::Live::rows(live, (t.nl / NS) * SS, pb0 * SS, zero)
#define M7WS_WLIVE() lrx_kbox::Live::rows(live, (tw.nl / WB) * WS, pb0 * WS, false)

struct M7WOnlyLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *wp, *wt;
    const UnfoldTab* tw;
    long long my, pairs, p0;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long ncols) const {
        const XBlock xb = lrx_x_block<WA>(*tw);
        const int groups = width / WS;
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, j = i % groups;
            const long long c = col0 + static_cast<long long>(j) * WS;
            const long long pr = p0 + col0 / WS + j;
            const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
            if (c < ncols && pr < pairs && xx < xb.mx) {
                lrx_c2 wg[WA][WB], wu[WA][WA], wur[WB][WB];
                lrx_unfold_pair<WA, WB>(wp, wt, *tw, k, xx, yy, wg, wu, wur);
#pragma unroll
                for (int a = 0; a < WA; ++a) {
                    lrx_c2 wout[WB];
                    lrx_spin_row<WA, WB>(wu, wur, wg, a, wout);
#pragma unroll
                    for (int b = 0; b < WB; ++b) view(k, j * WS + a * WB + b) = wout[b];
                }
            } else {
#pragma unroll
                for (int e = 0; e < WS; ++e) view(k, j * WS + e) = lrx_c2{0.0, 0.0};
            }
        }
    }
};

extern "C" __global__ void __launch_bounds__(LRX_NT) lrx_kbox_m7w_wplane(M7WS_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)y; (void)t; (void)scale; (void)yb;
    const XBlock xb = lrx_x_block<WA>(tw);
    const long long my = tw.nl / WB, nw = npairs * WS;
    const M7WOnlyLoad wld{wa.wp, wa.wt, &tw, my, xb.rows * my, pb0};
#if LRX_ARM == 2
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRW, true, kPlaneTileMajor>(
        sm, nw, wld, lrx_kbox::PlainK<lrx_c2, true>{yw, static_cast<long long>(NK)}, M7WS_WLIVE());
#else
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRW, false, kPlaneTileMajor>(
        sm, nw, wld, lrx_kbox::Plain<lrx_c2, true>{yw, nw}, M7WS_WLIVE());
#endif
}

extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7w_wpencil(M7WS_ARGS) {
    (void)gp; (void)gt; (void)y; (void)t; (void)scale; (void)yb;
#if LRX_ARM == 2
    static_assert(WA == 1 && WB == 1, "W_wedge col-resident split arm requires scalar W");
    const long long my = tw.nl / WB;
    const lrx_kbox::Live lw = lrx_kbox::Live::rows(live, my, pb0, false);
    constexpr long long PL = static_cast<long long>(NY) * NZ;
    const long long b = lw.b(), n = lw.e(npairs) - b, total = n * PL;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long q = b + i / PL;
        const int p = static_cast<int>(i - (i / PL) * PL);
        lrx_c2* base = yw + q * NK + p;
        lrx_c2 v[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) v[kx] = base[kx * PL];
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::inverse>(v, 1);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) base[kx * PL] = lrx_c2{v[kx].x * wa.sw, v[kx].y * wa.sw};
    }
#else
    struct M7WScale {
        double sw;
        __device__ lrx_c2 operator()(int, long long, lrx_c2 v) const { return lrx_c2{v.x * sw, v.y * sw}; }
    };
    const long long nw = npairs * WS;
    lrx_kbox::pencil_pass<NX, NY, NZ, 0, false, lrx_kbox::fft_direction::inverse>(
        yw, nw, M7WScale{wa.sw}, M7WS_WLIVE());
#endif
}

extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINW) lrx_kbox_m7w_gplane(M7WS_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)y; (void)tw; (void)wa; (void)scale; (void)yw;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, nc = npairs * SS;
    const M7Load ld{gp, gt, &t, my, xb.rows * my, pb0};
#if LRX_ARM == 2
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRC, true, kPlaneTileMajor>(
        sm, nc, ld, lrx_kbox::PlainK<lrx_c2, true>{yb, static_cast<long long>(NK)}, M7WS_LIVE(false));
#else
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRC, false, kPlaneTileMajor>(
        sm, nc, ld, lrx_kbox::Plain<lrx_c2, true>{yb, nc}, M7WS_LIVE(false));
#endif
}

#if LRX_ARM == 2
struct M7MidWChunkKMinor {
    const lrx_c2* __restrict__ yw;
    __device__ lrx_c2 operator()(int k, long long col, lrx_c2 v) const {
        return lrx_mul(v, yw[(col / SS) * static_cast<long long>(NK) + k]);
    }
};
extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7w_col(M7WS_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)tw; (void)wa;
    lrx_m7_col_body(sm, yb, y, t, scale, pb0, npairs, M7MidWChunkKMinor{yw}, M7WS_LIVE(true));
}
#else
#if LRX_WA == 1 && LRX_WB == 1
struct M7MidWChunkKLead {
    const lrx_c2* __restrict__ yw;
    long long npairs;
    __device__ lrx_c2 operator()(int k, long long col, lrx_c2 v) const {
        return lrx_mul(v, yw[static_cast<long long>(k) * npairs + (col / SS)]);
    }
};
#else
struct M7WedgeMember {
    unsigned long long src;
    unsigned int code;
};
__device__ __forceinline__ M7WedgeMember m7w_member(const WedgeArgs& wa, int member) {
    M7WedgeMember m{0ull, 0u};
    const int a = member / NS, b = member % NS;
#pragma unroll
    for (int A = 0; A < WA; ++A) {
        const int pa = static_cast<int>((wa.perm_l >> (16 * A + 4 * a)) & 15ull);
        const int ca = static_cast<int>((wa.phase_l >> (8 * A + 2 * a)) & 3ull);
#pragma unroll
        for (int B = 0; B < WB; ++B) {
            const int pb = static_cast<int>((wa.perm_r >> (16 * B + 4 * b)) & 15ull);
            const int cb = static_cast<int>((wa.phase_r >> (8 * B + 2 * b)) & 3ull);
            const int e = A * WB + B;
            m.src |= static_cast<unsigned long long>(pa * NS + pb) << (4 * e);
            m.code |= static_cast<unsigned int>((ca + 4 - cb) & 3) << (2 * e);
        }
    }
    return m;
}
struct M7WedgeWarpMid {
    lrx_c2* yb;
    const lrx_c2* __restrict__ yw;
    long long ncols, npairs;
    M7WedgeMember mem;
    template <class Get>
    __device__ lrx_c2 value(int k, long long inst, int, const Get& get) const {
        const lrx_c2* __restrict__ wk = yw + (static_cast<long long>(k) * npairs + inst) * WS;
        lrx_c2 acc{0.0, 0.0};
#pragma unroll 1
        for (int e = 0; e < WS; ++e) {
            const int src = static_cast<int>((mem.src >> (4 * e)) & 15ull);
            const int code = static_cast<int>((mem.code >> (2 * e)) & 3u);
            const lrx_c2 gv = lrx_phase(get(src), code);
            const lrx_c2 prod = lrx_mul(gv, wk[e]);
            acc.x += prod.x;
            acc.y += prod.y;
        }
        return acc;
    }
    __device__ void finish(long long p, long long inst, int member, bool live, const lrx_c2 (&g)[NX]) const {
        if (!live) return;
        lrx_c2 f[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) f[kx] = g[kx];
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(f, 1);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx)
            yb[(static_cast<long long>(kx) * NY * NZ + p) * ncols + inst * SS + member] = f[kx];
    }
};
#endif

extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7w_mid(M7WS_ARGS) {
    (void)gp; (void)gt; (void)y; (void)tw; (void)wa; (void)scale;
    const long long nc = npairs * SS;
#if LRX_WA == 1 && LRX_WB == 1
    lrx_kbox::pencil_pass<NX, NY, NZ, 0, true, lrx_kbox::fft_direction::inverse>(
        yb, nc, M7MidWChunkKLead{yw, npairs}, M7WS_LIVE(false));
#else
    const long long my = t.nl / NS;
    const M7WedgeWarpMid mid{yb, yw, nc, npairs, m7w_member(wa, static_cast<int>(threadIdx.x % SS))};
    lrx_kbox::pencil_group_warp_pass<NX, NY, NZ, 0, SS, LRX_NT2>(
        yb, nc, npairs, mid, lrx_kbox::Live::rows(live, my, pb0, false));
#endif
}

extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINW) lrx_kbox_m7w_pass(M7WS_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)tw; (void)wa; (void)yw;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, nc = npairs * SS;
    lrx_pruned_plane_fwd_store<TRC>(sm, nc, lrx_kbox::Plain<lrx_c2>{yb, nc},
                                    M7Store{y, &t, xb.rows, my, scale, pb0 * SS},
                                    t.kout, M7WS_LIVE(true));
}
#endif
#endif
#endif

// ---- Standard & Split-Arm Mode 7 Entry Points (LRX_WA == 0) ----------------------------------
#if LRX_WA == 0
#if LRX_ARM == 0
extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINB)
lrx_kbox_m7(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, const lrx_c2* __restrict__ kern,
            lrx_c2* __restrict__ y, UnfoldTab t, double scale, const int* __restrict__ live) {
    extern __shared__ lrx_c2 sm[];
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, pairs = xb.rows * my, ncols = pairs * SS;
    const int n_br = t.n_br > 0 ? t.n_br : 1;
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(live, my * SS, 0, true);
    const long long cb = lv.b(), ce = lv.e(ncols);
    using lrx_kbox::fft_direction;
#if LRX_M7F
    const m7f::Span sp = m7f::span_of(cb, ce, my, pairs, xb);
    __shared__ m7f::PInfo pinfo[2][m7f::TPP];
    __shared__ unsigned short active_kz[NZ];
    __shared__ int n_active_z, n_active_pnt;
    const long long cstep = static_cast<long long>(gridDim.x) * TRC;
    long long col0 = cb + static_cast<long long>(blockIdx.x) * TRC;
    if (cb < ce) {
        char* extra = reinterpret_cast<char*>(sm) + m7f::BANK_BYTES;
        unsigned short* apnt_sm = reinterpret_cast<unsigned short*>(extra);
        int* kout_sm = LRX_M7F_SMEM_KOUT ? reinterpret_cast<int*>(extra + m7f::APNT_BYTES) : nullptr;
        lrx_c2* spin_sm = (LRX_M7F_SMEM_SPIN == 1)
            ? reinterpret_cast<lrx_c2*>(extra + m7f::APNT_BYTES + m7f::KOUT_BYTES) : nullptr;
        unsigned char* stag_sm = (LRX_M7F_SMEM_SPIN == 2)
            ? reinterpret_cast<unsigned char*>(extra + m7f::APNT_BYTES + m7f::KOUT_BYTES) : nullptr;
        m7f::preload(t, sp, col0, pinfo[0], apnt_sm, kout_sm, spin_sm, stag_sm,
                     active_kz, n_active_pnt, n_active_z);
        for (int par = 0; col0 < ce; col0 += cstep, par ^= 1) {
            for (int br = 0; br < n_br; ++br) {
                const lrx_c2* gpb = gp + static_cast<long long>(br) * t.g_stride;
                const lrx_c2* gtb = gt + static_cast<long long>(br) * t.g_stride;
                lrx_c2* yb_out = y + static_cast<long long>(br) * t.u_stride;
                m7f::gather(sm, gpb, gtb, t, pinfo[par], spin_sm, stag_sm);
#if LRX_BANK_XOR
                lrx_unfold_axis_pass_xor<TRC, fft_direction::inverse, 2>(sm);
                lrx_unfold_axis_pass_xor<TRC, fft_direction::inverse, 1>(sm);
                m7f::mid_x(sm, kern, sp, pinfo[par]);
                lrx_unfold_axis_pass_xor<TRC, fft_direction::forward, 2>(sm);
                lrx_pruned_fwd_y_xor<TRC>(sm, active_kz, n_active_z);
#else
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::inverse, 2>(sm);
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::inverse, 1>(sm);
                m7f::mid_x(sm, kern, sp, pinfo[par]);
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::forward, 2>(sm);
                lrx_pruned_fwd_y<TRC>(sm, active_kz, n_active_z);
#endif
                m7f::store_x(sm, yb_out, t, sp, scale, pinfo[par], pinfo[par ^ 1],
                             (br + 1 == n_br) ? (col0 + cstep) : sp.ce,
                             kout_sm, apnt_sm, n_active_pnt);
            }
        }
    }
#else
    __shared__ unsigned short apnt[NY * NZ];
    __shared__ unsigned short akz[NZ];
    __shared__ int n_apnt, n_akz;
    const bool prune_out = (t.kout != nullptr);
    if (prune_out) {
        lrx_mark_out_plane(t, apnt);
        __syncthreads();
        lrx_compact_out_plane(apnt, akz, n_apnt, n_akz);
        __syncthreads();
    }
    const M7Mid mid{kern, xb, my, 0};
    for (long long col0 = cb + static_cast<long long>(blockIdx.x) * TRC; col0 < ce;
         col0 += static_cast<long long>(gridDim.x) * TRC) {
        for (int br = 0; br < n_br; ++br) {
            const M7Load ld{gp + static_cast<long long>(br) * t.g_stride,
                            gt + static_cast<long long>(br) * t.g_stride, &t, my, pairs, 0};
            const M7Store stb{y + static_cast<long long>(br) * t.u_stride, &t, xb.rows, my, scale, 0};
            lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, col0, ce, ld);
            lrx_kbox::transform3<NX, NY, NZ, TRC, 0, fft_direction::inverse>(sm);
            lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, SS>(sm, col0, ce, mid);
            if (prune_out) {
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::forward, 2>(sm);
                lrx_pruned_fwd_y<TRC>(sm, akz, n_akz);
                lrx_pruned_fwd_x<TRC>(sm, apnt, n_apnt);
                lrx_pruned_store_tile<TRC>(sm, col0, ce, stb, apnt, n_apnt);
            } else {
                lrx_kbox::transform3<NX, NY, NZ, TRC, 0, fft_direction::forward>(sm);
                lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, col0, ce, stb);
            }
        }
    }
#endif
    for (int br = 0; br < n_br; ++br) {
        const M7Store stb{y + static_cast<long long>(br) * t.u_stride, &t, xb.rows, my, scale, 0};
        lrx_kbox::zero_dead<NK, lrx_c2>(ncols, lv, stb);
    }
}
#else
// Split-arm argument list (matching CUDA M7 split arm through pair-chunked intermediate yb).
#define M7S_ARGS const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, \
    const lrx_c2* __restrict__ kern, lrx_c2* __restrict__ y, UnfoldTab t, double scale, \
    lrx_c2* yb, long long pb0, long long npairs, int phase, const int* __restrict__ live
#define M7S_LIVE(zero) lrx_kbox::Live::rows(live, (t.nl / NS) * SS, pb0 * SS, zero)

extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINW) lrx_kbox_m7_plane(M7S_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)kern; (void)y; (void)scale; (void)phase;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, nc = npairs * SS;
    const M7Load ld{gp, gt, &t, my, xb.rows * my, pb0};
#if LRX_ARM == 2
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRC, true, kPlaneTileMajor>(
        sm, nc, ld, lrx_kbox::PlainK<lrx_c2, true>{yb, static_cast<long long>(NK)}, M7S_LIVE(false));
#else
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRC, false, kPlaneTileMajor>(
        sm, nc, ld, lrx_kbox::Plain<lrx_c2, true>{yb, nc}, M7S_LIVE(false));
#endif
}

#if LRX_ARM == 2
// Column-resident pass with two-stage (y, x) IBZ output pruning on the forward transform.
extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7_col(M7S_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)phase;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS;
    lrx_m7_col_body(sm, yb, y, t, scale, pb0, npairs, M7Mid{kern, xb, my, pb0}, M7S_LIVE(true));
}
#else
// 3-pass palindrome split arm: inv_x + *V + fwd_x fused in registers, then pruned fwd (z, y) plane + store.
extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7_mid(M7S_ARGS) {
    (void)gp; (void)gt; (void)y; (void)scale; (void)phase;
    const XBlock xb = lrx_x_block(t);
    lrx_kbox::pencil_pass<NX, NY, NZ, 0, true, lrx_kbox::fft_direction::inverse>(
        yb, npairs * SS, M7Mid{kern, xb, t.nl / NS, pb0}, M7S_LIVE(false));
}
extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINW) lrx_kbox_m7_pass(M7S_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)kern; (void)phase;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, nc = npairs * SS;
    lrx_pruned_plane_fwd_store<TRC>(sm, nc, lrx_kbox::Plain<lrx_c2>{yb, nc},
                                    M7Store{y, &t, xb.rows, my, scale, pb0 * SS},
                                    t.kout, M7S_LIVE(true));
}
#endif
#endif
#endif
