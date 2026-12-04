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
//                         (y, x) IBZ output pruning on the G columns.
//   LRX_ARM 2             Column-resident split arm (1 padded column fits 64 KiB LDS): plane
//                         inverse pass -> k-minor scratch -> column pass (inverse x + W_R +
//                         forward z + pruned forward y/x + store).
//   LRX_ARM 1             Full 4-phase split arm (even 1 padded column > 64 KiB LDS): plane
//                         inverse -> x pencil + W_R -> plane forward -> x pencil + store.
//
// Compile-time constants (keyed options): LRX_NX, LRX_NY, LRX_NZ, LRX_NS, LRX_TR, LRX_NT,
// LRX_NT2, LRX_ARM, LRX_M7F, LRX_M7F_SMEM_KOUT, LRX_M7F_SMEM_SPIN, LRX_WA, LRX_WB, LRX_LIVE.

#include "kbox_stage.cuh"

struct alignas(16) lrx_c2 { double x, y; };

#ifndef LRX_ARM
#define LRX_ARM 0
#endif
#ifndef LRX_NT2
#define LRX_NT2 LRX_NT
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
using KG = lrx_kbox::Geo<NX, NY, NZ>;
constexpr int NK = KG::NK;

// The host's UnfoldTab (kbox_unfold_ffi.cc; field for field): merged endpoints ml = mx*NS,
// nl = my*NR; kout the output row of full k (-1: transformed, not stored; null: identity).
struct UnfoldTab {
    const int *row, *trs, *lsrc, *rsrc;
    const double *mph, *nph, *spin, *spin_r;
    long long ml, nl;
    const int* kout;
    int conj_trs;                              // 0 partner tile, 1 conj product, 2 conj(G)
    long long x0, bx, xs, xn;                  // the stored x block (bx = 0: every x)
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

// One (k, x, y) pair's typed unfold g[c][d] and spin actions (aligned load_ns + hoisted nph).
template <int SL, int SR>
__device__ __forceinline__ void lrx_unfold_pair(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt,
                                                const UnfoldTab& t, int k, long long xx, long long yy,
                                                lrx_c2 (&g)[SL][SR], lrx_c2 (&u)[SL][SL], lrx_c2 (&ur)[SR][SR]) {
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t.spin);
    const lrx_c2* __restrict__ spin_r = reinterpret_cast<const lrx_c2*>(t.spin_r ? t.spin_r : t.spin);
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
#pragma unroll
    for (int a = 0; a < SR; ++a)
#pragma unroll
        for (int b = 0; b < SR; ++b) ur[a][b] = spin_r[(static_cast<long long>(k) * SR + a) * SR + b];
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

struct M7Load {                                // direct Load: whole spin groups with spin fast-paths
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab* t;
    long long my, pairs, p0;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long) const {
        const XBlock xb = lrx_x_block(*t);
        const int groups = width / SS;
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, j = i % groups;
            const long long pr = p0 + col0 / SS + j;
            const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
            if (pr < pairs && xx < xb.mx) {
                lrx_c2 g[NS][NS], u[NS][NS], ur[NS][NS], out[NS][NS];
                lrx_unfold_pair<NS, NS>(gp, gt, *t, k, xx, yy, g, u, ur);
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
    __device__ void put(int k, long long col, lrx_c2 v) const {
        const long long ko = lrx_out_row(*t, k);
        if (ko < 0) return;
        const long long pr = (c0 + col) / SS, rx = pr / my, yy = pr - rx * my;
        const int m = static_cast<int>((c0 + col) % SS), a = m / NS, b = m % NS;
        y[((ko * NS + a) * rows + rx) * (my * NS) + b * my + yy] = lrx_c2{v.x * scale, v.y * scale};
    }
};

// ---- Fused single-arm m7f (ROCm port of CUDA Wave 7 m7f) -------------------------------------
#if LRX_ARM == 0 && LRX_M7F && LRX_WA == 0
static_assert(TRC % SS == 0, "m7f tiles hold whole spin groups");
namespace m7f {
constexpr int NT = TRC;
constexpr int TPP = TRC / SS;
constexpr long long BANK_BYTES = static_cast<long long>(TRC) * KG::RS * 16;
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

// Gather + phase + spin-rotate directly into the padded bank.
__device__ __forceinline__ void gather(lrx_c2* __restrict__ bank, const lrx_c2* __restrict__ gp,
                                       const lrx_c2* __restrict__ gt, const UnfoldTab& t,
                                       const PInfo* __restrict__ pi,
                                       const lrx_c2* __restrict__ spin_sm,
                                       const unsigned char* __restrict__ stag_sm) {
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
    constexpr int GITEMS = NK * TPP;
    for (int i = threadIdx.x; i < GITEMS; i += blockDim.x) {
        const int k = i / TPP, jp = i - k * TPP;
        const PInfo p = pi[jp];
        lrx_c2* cell = bank + (jp * SS) * KG::RS + KG::at(k);
        if ((p.flags & 2) == 0) {
#pragma unroll
            for (int e = 0; e < SS; ++e) cell[e * KG::RS] = lrx_c2{0.0, 0.0};
            continue;
        }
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
            for (int e = 0; e < SS; ++e) cell[e * KG::RS] = lrx_c2{0.0, 0.0};
            continue;
        }
        const bool anti = t.trs[k] != 0;
        const bool conj_row = anti && t.conj_trs == 1;
        const bool conj_src = anti && t.conj_trs == 2;
        const lrx_c2* src = ((anti && t.conj_trs == 0) ? gt : gp) + static_cast<long long>(t.row[k]) * t.ml * t.nl;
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
            for (int bb = 0; bb < NS; ++bb) cell[(aa * NS + bb) * KG::RS] = out[aa][bb];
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
        lrx_c2* p = active ? (bank + j * KG::RS + KG::plane_at(pnt)) : nullptr;
        lrx_c2 v[NX];
        if (active) {
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * KG::ZP];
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
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) p[kx * NY * KG::ZP] = v[kx];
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
        const lrx_c2* p = bank + j * KG::RS + KG::plane_at(pnt);
        lrx_c2 v[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * KG::ZP];
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(v, 1);
        const long long rows = xb.rows;
        const long long base = (a * rows + q.rx) * (my * NS) + b * my + q.yy;
        const long long kstride = static_cast<long long>(NS) * rows * (my * NS);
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
static_assert(TRC % TGRP == 0, "W_wedge tiles hold whole (G + W) pair groups");
constexpr int WTPP = TRC / TGRP;

struct M7WedgeLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab *t, *tw;
    const WedgeArgs* wa;
    long long my, pairs;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long) const {
        const XBlock xb = lrx_x_block(*t);
        const int groups = width / TGRP;
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, j = i % groups;
            const long long pr = col0 / TGRP + j;
            const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
            if (pr < pairs && xx < xb.mx) {
                lrx_c2 g[NS][NS], u[NS][NS], ur[NS][NS], out[NS][NS];
                lrx_unfold_pair<NS, NS>(gp, gt, *t, k, xx, yy, g, u, ur);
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
            } else {
#pragma unroll
                for (int e = 0; e < TGRP; ++e) view(k, j * TGRP + e) = lrx_c2{0.0, 0.0};
            }
        }
    }
};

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
            lrx_kbox::line_fft<NZ, 0, lrx_kbox::fft_direction::forward>(
                bank + brow(j) * KG::RS + li * KG::ZP, 1);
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
                lrx_kbox::line_fft<NY, 0, lrx_kbox::fft_direction::forward>(
                    bank + brow(j) * KG::RS + kx * NY * KG::ZP + kz, KG::ZP);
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
                lrx_kbox::line_fft<NX, 0, lrx_kbox::fft_direction::forward>(
                    bank + brow(j) * KG::RS + KG::plane_at(pnt), NY * KG::ZP);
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
        if (col < pairs * SS) st.put(k, col, bank[brow(c) * KG::RS + KG::at(k)]);
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(LRX_NT)
lrx_kbox_m7_wparent(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt,
                    lrx_c2* __restrict__ y, UnfoldTab t, UnfoldTab tw, WedgeArgs wa,
                    double scale, const int* __restrict__ live) {
    extern __shared__ lrx_c2 sm[];
    __shared__ unsigned short apnt[NY * NZ];
    __shared__ unsigned short akz[NZ];
    __shared__ int n_apnt, n_akz;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, pairs = xb.rows * my, ncols = pairs * TGRP;
    const M7WedgeLoad ld{gp, gt, &t, &tw, &wa, my, pairs};
    const M7WedgeMid mid{&wa};
    const M7Store st{y, &t, xb.rows, my, scale, 0};
    const lrx_kbox::Live lv_w = lrx_kbox::Live::rows(live, my * TGRP, 0, false);
    const lrx_kbox::Live lv_g = lrx_kbox::Live::rows(live, my * SS, 0, true);
    const long long cb = lv_w.b(), ce = lv_w.e(ncols);
    lrx_mark_out_plane(t, apnt);
    __syncthreads();
    lrx_compact_out_plane(apnt, akz, n_apnt, n_akz);
    __syncthreads();
    for (long long col0 = cb + static_cast<long long>(blockIdx.x) * TRC; col0 < ce;
         col0 += static_cast<long long>(gridDim.x) * TRC) {
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, col0, ce, ld);
        lrx_kbox::transform3<NX, NY, NZ, TRC, 0, lrx_kbox::fft_direction::inverse>(sm);
        lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, TGRP>(sm, col0, ce, mid);
        m7w_pruned_fwd_store(sm, col0 / TGRP, ce / TGRP, st, apnt, n_apnt, akz, n_akz);
    }
    lrx_kbox::zero_dead<NK, lrx_c2>(pairs * SS, lv_g, st);
}
#endif

// ---- Standard & Split-Arm Mode 7 Entry Points (LRX_WA == 0) ----------------------------------
#if LRX_WA == 0
#if LRX_ARM == 0
extern "C" __global__ void __launch_bounds__(LRX_NT)
lrx_kbox_m7(const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, const lrx_c2* __restrict__ kern,
            lrx_c2* __restrict__ y, UnfoldTab t, double scale, const int* __restrict__ live) {
    extern __shared__ lrx_c2 sm[];
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, pairs = xb.rows * my, ncols = pairs * SS;
    const M7Store st{y, &t, xb.rows, my, scale, 0};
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
            m7f::gather(sm, gp, gt, t, pinfo[par], spin_sm, stag_sm);
            lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::inverse, 2>(sm);
            lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::inverse, 1>(sm);
            m7f::mid_x(sm, kern, sp, pinfo[par]);
            lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::forward, 2>(sm);
            lrx_pruned_fwd_y<TRC>(sm, active_kz, n_active_z);
            m7f::store_x(sm, y, t, sp, scale, pinfo[par], pinfo[par ^ 1], col0 + cstep,
                         kout_sm, apnt_sm, n_active_pnt);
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
    const M7Load ld{gp, gt, &t, my, pairs, 0};
    const M7Mid mid{kern, xb, my, 0};
    for (long long col0 = cb + static_cast<long long>(blockIdx.x) * TRC; col0 < ce;
         col0 += static_cast<long long>(gridDim.x) * TRC) {
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, col0, ce, ld);
        lrx_kbox::transform3<NX, NY, NZ, TRC, 0, fft_direction::inverse>(sm);
        lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, SS>(sm, col0, ce, mid);
        if (prune_out) {
            lrx_kbox::axis_pass<NX, NY, NZ, TRC, 0, fft_direction::forward, 2>(sm);
            lrx_pruned_fwd_y<TRC>(sm, akz, n_akz);
            lrx_pruned_fwd_x<TRC>(sm, apnt, n_apnt);
            lrx_pruned_store_tile<TRC>(sm, col0, ce, st, apnt, n_apnt);
        } else {
            lrx_kbox::transform3<NX, NY, NZ, TRC, 0, fft_direction::forward>(sm);
            lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, col0, ce, st);
        }
    }
#endif
    lrx_kbox::zero_dead<NK, lrx_c2>(ncols, lv, st);
}
#else
// Split-arm argument list (matching CUDA M7 split arm through pair-chunked intermediate yb).
#define M7S_ARGS const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, \
    const lrx_c2* __restrict__ kern, lrx_c2* __restrict__ y, UnfoldTab t, double scale, \
    lrx_c2* yb, long long pb0, long long npairs, int phase, const int* __restrict__ live
#define M7S_LIVE(zero) lrx_kbox::Live::rows(live, (t.nl / NS) * SS, pb0 * SS, zero)

extern "C" __global__ void __launch_bounds__(LRX_NT) lrx_kbox_m7_plane(M7S_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)kern; (void)y; (void)scale; (void)phase;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, nc = npairs * SS;
    const M7Load ld{gp, gt, &t, my, xb.rows * my, pb0};
#if LRX_ARM == 2
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRC, true, true>(
        sm, nc, ld, lrx_kbox::PlainK<lrx_c2>{yb, static_cast<long long>(NK)}, M7S_LIVE(false));
#else
    lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::inverse, TRC, false, true>(
        sm, nc, ld, lrx_kbox::Plain<lrx_c2>{yb, nc}, M7S_LIVE(false));
#endif
}

#if LRX_ARM == 2
// Column-resident pass with two-stage (y, x) IBZ output pruning on the forward transform.
extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7_col(M7S_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)phase;
    __shared__ unsigned short apnt[NY * NZ];
    __shared__ unsigned short akz[NZ];
    __shared__ int n_apnt, n_akz;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, ncols = npairs * SS;
    const M7Mid mid{kern, xb, my, pb0};
    const M7Store st{y, &t, xb.rows, my, scale, pb0 * SS};
    const lrx_kbox::Live lv = M7S_LIVE(true);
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
#else
struct M7Id {
    __device__ lrx_c2 operator()(int, long long, lrx_c2 v) const { return v; }
};
extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7_mid(M7S_ARGS) {
    (void)gp; (void)gt; (void)y; (void)scale; (void)phase;
    const XBlock xb = lrx_x_block(t);
    lrx_kbox::pencil_pass<NX, NY, NZ, 0, false, lrx_kbox::fft_direction::inverse>(
        yb, npairs * SS, M7Mid{kern, xb, t.nl / NS, pb0}, M7S_LIVE(false));
}
extern "C" __global__ void __launch_bounds__(LRX_NT2) lrx_kbox_m7_pass(M7S_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)kern;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NS, nc = npairs * SS;
    const lrx_kbox::Plain<lrx_c2> yy{yb, nc};
    if (phase == 2)
        lrx_kbox::plane_pass<NX, NY, NZ, 0, lrx_kbox::fft_direction::forward, TRC>(sm, nc, yy, yy, M7S_LIVE(false));
    else
        lrx_kbox::pencil_pass<NX, NY, NZ, 0, false, lrx_kbox::fft_direction::forward>(
            yb, nc, M7Id{}, M7Store{y, &t, xb.rows, my, scale, pb0 * SS}, M7S_LIVE(true));
}
#endif
#endif
#endif
