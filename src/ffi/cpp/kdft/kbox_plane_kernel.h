// kbox_plane_kernel.h -- DEVICE SOURCE, run-time compiled by the leg's RTC (common/rtc_build.h); CMake
// embeds it as text (kbox_plane_src.h.in) beside the k-box stage's text (cufft/kbox_stage_src.h.in),
// which hipRTC reads as the named header "kbox_stage.cuh".  CUDA/HIP common subset.
//
// Mode 6 of docs/architecture/kconv.md (ffi.fft.make_fused_conv_kplane, the ISDF route-G pair
// convolution read from the D-plane FFT output), the ROCM port of kconv_mathdx_cuda_ffi.cc's plane
// mode on the k-box stage's single arm:
//
//   P^X_ab[k, (m, g, p)] = conj(F[k,g,p] * D[k,g,a,X+m,b,p])        X = 0 (L) | C (R)
//   U[k, q] = s * FFT_k sum_ab i^(cl[a]+cr[b]) conj(IFFT_k P^L_ab) IFFT_k P^R_{pl[a],pr[b]},   q = (m, g, p)
//
// With LRX_EQ_WIN=1 (equal L/R windows, D shaped (nk, G, ns, C, ns, P)), P^R == P^L is loaded once
// into NS*NS bank rows per output column instead of 2*NS*NS, halving HBM reads, inverse FFTs, and
// LDS footprint (unblocking 8x8x8 ns=2 in 36,928 B <= 64 KiB LDS).
//
// The phase and the L/R split are applied on the load, so the transposed, phased, split copy of D
// that the XLA route builds is never written.  2-bank spin-pair streaming: a tile holds NO
// consecutive output columns q across only NBANKS = (LRX_EQ_WIN && NS == 1) ? 1 : 2 LDS banks
// (abank rows [0, NO) for L_{a,b}, bbank rows [NO, 2*NO) for R_{pl[a],pr[b]} when needed),
// lifting NO to 16 (256-byte fully coalesced D, F, U HBM transactions) in <= 32 KiB LDS (2
// blocks/CU) at NK==64 BANK_XOR!  F[k, g, p] is cached ONCE per tile in registers f_reg[ZR]
// (eliminating up to 8x redundant HBM loads of F), spin pairs (a, b) stream in exact a-then-b
// XLA summation order into z[ZR] (skipping bbank and halving iFFTs whenever eq_win && pl[a]==a
// && pr[b]==b), followed by 1 forward 3-D FFT on NO rows and 1 coalesced store of U.
//
// Compile-time constants (keyed): LRX_NX, LRX_NY, LRX_NZ, LRX_NS, LRX_NO, LRX_NT, LRX_MINB,
// LRX_ZR (= ceil(NO * NK / NT), the product's registers per thread), LRX_CONJ_CLOSE (0|1),
// LRX_EQ_WIN (0|1), LRX_BANK_XOR (0|1: unpadded XOR-swizzled RS=64 at NK==64 -> no=16 in 32 KiB).
#include "kbox_stage.cuh"

#ifndef LRX_CONJ_CLOSE
#define LRX_CONJ_CLOSE 0
#endif
#ifndef LRX_EQ_WIN
#define LRX_EQ_WIN 0
#endif
#ifndef LRX_BANK_XOR
#define LRX_BANK_XOR 0
#endif
#ifndef LRX_MINB
#define LRX_MINB 1
#endif

struct alignas(16) lrx_c2 { double x, y; };
constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NK = NX * NY * NZ, NS = LRX_NS, SS = NS * NS;
constexpr int NO = LRX_NO, NBANKS = (LRX_EQ_WIN && NS == 1) ? 1 : 2, ZR = LRX_ZR;
constexpr bool CACHE_F = (NS > 1) && (ZR <= 8);
constexpr int BANK_XOR = LRX_BANK_XOR;
using GK = lrx_kbox::Geo<NX, NY, NZ>;
using lrx_kbox::fft_direction;
constexpr int RS = BANK_XOR ? NK : GK::RS;
static_assert(!BANK_XOR || (NK % 8 == 0), "kbox_plane BANK_XOR requires NK a multiple of 8");

__device__ __forceinline__ int bank_idx(int j, int k) {
    if constexpr (BANK_XOR) return j * RS + (k ^ (j & 7));
    else                    return j * RS + GK::at(k);
}

#if LRX_BANK_XOR
// Unpadded XOR-swizzled 1-D axis pass on bank[j * RS + (k ^ (j & 7))] (RS == NK == 64).
// For TR a multiple of 8 (16/32 on all NK==64 tiles), line_of<TR> deals 8 consecutive j's with
// identical k to each 8-lane LDS group -> 0 bank conflicts on Z, Y, and X.
template <int NX_, int NY_, int NZ_, int TR_, fft_direction Dir, int AX>
__device__ __forceinline__ void axis_pass_xor(lrx_c2* bank) {
    constexpr int N = AX == 2 ? NZ_ : (AX == 1 ? NY_ : NX_);
    constexpr int n = (NX_ * NY_ * NZ_) / N;
    if constexpr (N > 1) {
        int j, li;
        for (int l = (int)threadIdx.x; l < TR_ * n; l += (int)blockDim.x) {
            lrx_kbox::line_of<TR_>(l, n, j, li);
            const int sw = j & 7;
            lrx_c2* bj = bank + j * RS;
            lrx_c2 v[N];
            if constexpr (AX == 2) {
                const int base = li * NZ_;
#pragma unroll
                for (int e = 0; e < NZ_; ++e) v[e] = bj[(base + e) ^ sw];
                lrx_kbox::line_fft<NZ_, 0, Dir>(v, 1);
#pragma unroll
                for (int e = 0; e < NZ_; ++e) bj[(base + e) ^ sw] = v[e];
            } else if constexpr (AX == 1) {
                const int base = (li / NZ_) * (NY_ * NZ_) + (li % NZ_);
#pragma unroll
                for (int e = 0; e < NY_; ++e) v[e] = bj[(base + e * NZ_) ^ sw];
                lrx_kbox::line_fft<NY_, 0, Dir>(v, 1);
#pragma unroll
                for (int e = 0; e < NY_; ++e) bj[(base + e * NZ_) ^ sw] = v[e];
            } else {
#pragma unroll
                for (int e = 0; e < NX_; ++e) v[e] = bj[(e * n + li) ^ sw];
                lrx_kbox::line_fft<NX_, 0, Dir>(v, 1);
#pragma unroll
                for (int e = 0; e < NX_; ++e) bj[(e * n + li) ^ sw] = v[e];
            }
        }
        __syncthreads();
    } else {
        (void)bank;
    }
}
#endif

// The host's PlaneGeo (kbox_plane_ffi.cc), field for field.
struct PlaneGeo {
    long long G, C, P, ncols;                  // D (nk, G, NS, C or 2C, NS, P), F (nk, G, P), U (nk, C, G*P)
    double scale;
    int pl[4], pr[4], cl[4], cr[4];            // perms and phase codes (0:+1, 1:+i, 2:-1, 3:-i)
};

__device__ __forceinline__ lrx_c2 lrx_mul(lrx_c2 a, lrx_c2 b) {
    return lrx_c2{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
__device__ __forceinline__ lrx_c2 lrx_iq(lrx_c2 v, int q) {      // v * i^q, exact
    q &= 3;
    return q == 0 ? v : q == 1 ? lrx_c2{-v.y, v.x} : q == 2 ? lrx_c2{-v.x, -v.y} : lrx_c2{v.y, -v.x};
}

extern "C" __global__ void __launch_bounds__(LRX_NT, LRX_MINB)
lrx_kbox_m6(const lrx_c2* __restrict__ D, const lrx_c2* __restrict__ F, lrx_c2* __restrict__ U, PlaneGeo g) {
    extern __shared__ lrx_c2 bank[];
    const long long GP = g.G * g.P;
    constexpr bool kFixedO = ((LRX_NT % NO) == 0);
    const int o_fixed = static_cast<int>(threadIdx.x) % NO;
    for (long long col0 = static_cast<long long>(blockIdx.x) * NO; col0 < g.ncols;
         col0 += static_cast<long long>(gridDim.x) * NO) {
        // Hoist output-column decomposition once per tile when NO divides LRX_NT (all power-of-2 NO).
        long long m_f = 0, gg_f = 0, p_f = 0;
        bool q_ok_f = false;
        if constexpr (kFixedO) {
            const long long q = col0 + o_fixed;
            q_ok_f = (q < g.ncols);
            if (q_ok_f) {
                m_f = q / GP;
                const long long gp = q - m_f * GP;
                gg_f = gp / g.P;
                p_f = gp - gg_f * g.P;
            }
        }
        // Load F[k, g, p] ONCE per tile into registers f_reg[ZR] (zero redundant F HBM loads across
        // spin pairs (a, b)) and zero per-thread real-space accumulator z[ZR].
        lrx_c2 z[ZR];
        lrx_c2 f_reg[CACHE_F ? ZR : 1];
#pragma unroll
        for (int e = 0; e < ZR; ++e) {
            z[e] = lrx_c2{0.0, 0.0};
            if constexpr (CACHE_F) {
                f_reg[e] = lrx_c2{0.0, 0.0};
                const int i = static_cast<int>(threadIdx.x) + e * LRX_NT;
                if (i < NO * NK) {
                    const int k = i / NO;
                    if constexpr (kFixedO) {
                        if (q_ok_f) f_reg[e] = F[(static_cast<long long>(k) * g.G + gg_f) * g.P + p_f];
                    } else {
                        const int o = i - k * NO;
                        const long long q = col0 + o;
                        if (q < g.ncols) {
                            const long long m = q / GP, gp = q - m * GP, gg = gp / g.P, p = gp - gg * g.P;
                            f_reg[e] = F[(static_cast<long long>(k) * g.G + gg) * g.P + p];
                        }
                    }
                }
            }
        }
        // Stream spin pairs (a, b) in exact a-then-b order (matching XLA summation order) using at
        // most 2 LDS banks: abank [0, NO) for L_{a,b} and bbank [NO, 2*NO) for R_{pl[a],pr[b]}.
        for (int a = 0; a < NS; ++a) {
            for (int b = 0; b < NS; ++b) {
                const int pa = g.pl[a], pb = g.pr[b];
                const bool same_ab = (NBANKS == 1) || ((LRX_EQ_WIN != 0) && (pa == a) && (pb == b));
#pragma unroll
                for (int e = 0; e < ZR; ++e) {
                    const int i = static_cast<int>(threadIdx.x) + e * LRX_NT;
                    if (i < NO * NK) {
                        const int k = i / NO;
                        const int o = kFixedO ? o_fixed : (i - k * NO);
                        bool q_ok = q_ok_f;
                        long long m = m_f, gg = gg_f, p = p_f;
                        if constexpr (!kFixedO) {
                            const long long q = col0 + o;
                            q_ok = (q < g.ncols);
                            if (q_ok) {
                                m = q / GP;
                                const long long gp = q - m * GP;
                                gg = gp / g.P;
                                p = gp - gg * g.P;
                            }
                        }
                        lrx_c2 vl{0.0, 0.0};
                        if (q_ok) {
                            const long long kg = static_cast<long long>(k) * g.G + gg;
                            lrx_c2 f;
                            if constexpr (CACHE_F) {
                                f = f_reg[e];
                            } else {
                                (void)f_reg;
                                f = F[kg * g.P + p];
                            }
#if LRX_EQ_WIN
                            const lrx_c2 dl = D[(((kg * NS + a) * g.C + m) * NS + b) * g.P + p];
#else
                            const lrx_c2 dl = D[(((kg * NS + a) * (2 * g.C) + m) * NS + b) * g.P + p];
#endif
                            const lrx_c2 xl = lrx_mul(dl, f);
                            vl = lrx_c2{xl.x, -xl.y};
                            if constexpr (NBANKS == 2) {
                                if (!same_ab) {
#if LRX_EQ_WIN
                                    const lrx_c2 dr = D[(((kg * NS + pa) * g.C + m) * NS + pb) * g.P + p];
#else
                                    const lrx_c2 dr = D[(((kg * NS + pa) * (2 * g.C) + g.C + m) * NS + pb) * g.P + p];
#endif
                                    const lrx_c2 xr = lrx_mul(dr, f);
                                    bank[bank_idx(NO + o, k)] = lrx_c2{xr.x, -xr.y};
                                }
                            }
                        } else if constexpr (NBANKS == 2) {
                            if (!same_ab) bank[bank_idx(NO + o, k)] = lrx_c2{0.0, 0.0};
                        }
                        bank[bank_idx(o, k)] = vl;
                    }
                }
                __syncthreads();
                if constexpr (NBANKS == 1) {
#if LRX_BANK_XOR
                    axis_pass_xor<NX, NY, NZ, NO, fft_direction::inverse, 2>(bank);
                    axis_pass_xor<NX, NY, NZ, NO, fft_direction::inverse, 1>(bank);
                    axis_pass_xor<NX, NY, NZ, NO, fft_direction::inverse, 0>(bank);
#else
                    lrx_kbox::transform3<NX, NY, NZ, NO, 0, fft_direction::inverse>(bank);
#endif
                } else if (same_ab) {
#if LRX_BANK_XOR
                    axis_pass_xor<NX, NY, NZ, NO, fft_direction::inverse, 2>(bank);
                    axis_pass_xor<NX, NY, NZ, NO, fft_direction::inverse, 1>(bank);
                    axis_pass_xor<NX, NY, NZ, NO, fft_direction::inverse, 0>(bank);
#else
                    lrx_kbox::transform3<NX, NY, NZ, NO, 0, fft_direction::inverse>(bank);
#endif
                } else {
#if LRX_BANK_XOR
                    axis_pass_xor<NX, NY, NZ, 2 * NO, fft_direction::inverse, 2>(bank);
                    axis_pass_xor<NX, NY, NZ, 2 * NO, fft_direction::inverse, 1>(bank);
                    axis_pass_xor<NX, NY, NZ, 2 * NO, fft_direction::inverse, 0>(bank);
#else
                    lrx_kbox::transform3<NX, NY, NZ, 2 * NO, 0, fft_direction::inverse>(bank);
#endif
                }
                const int ph = g.cl[a] + g.cr[b];
#pragma unroll
                for (int e = 0; e < ZR; ++e) {
                    const int i = static_cast<int>(threadIdx.x) + e * LRX_NT;
                    if (i < NO * NK) {
                        const int k = i / NO;
                        const int o = kFixedO ? o_fixed : (i - k * NO);
                        const lrx_c2 l = bank[bank_idx(o, k)];
                        const lrx_c2 wl = lrx_iq(lrx_c2{l.x, -l.y}, ph);
                        lrx_c2 rv = l;
                        if constexpr (NBANKS == 2) {
                            if (!same_ab) rv = bank[bank_idx(NO + o, k)];
                        }
                        const lrx_c2 t = lrx_mul(wl, rv);
                        z[e].x += t.x;
                        z[e].y += t.y;
                    }
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int e = 0; e < ZR; ++e) {
            const int i = static_cast<int>(threadIdx.x) + e * LRX_NT;
            if (i < NO * NK) {
                const int k = i / NO;
                const int o = kFixedO ? o_fixed : (i - k * NO);
#if LRX_CONJ_CLOSE
                const lrx_c2 zw{z[e].x + z[e].x, 0.0};   // 2*Re(accum): FFT(z + conj(z))[q] = U[q] + conj(U[-q])
#else
                const lrx_c2 zw = z[e];
#endif
                bank[bank_idx(o, k)] = zw;
            }
        }
        __syncthreads();
#if LRX_BANK_XOR
        axis_pass_xor<NX, NY, NZ, NO, fft_direction::forward, 2>(bank);
        axis_pass_xor<NX, NY, NZ, NO, fft_direction::forward, 1>(bank);
        axis_pass_xor<NX, NY, NZ, NO, fft_direction::forward, 0>(bank);
#else
        lrx_kbox::transform3<NX, NY, NZ, NO, 0, fft_direction::forward>(bank);
#endif
#pragma unroll
        for (int e = 0; e < ZR; ++e) {
            const int i = static_cast<int>(threadIdx.x) + e * LRX_NT;
            if (i < NO * NK) {
                const int k = i / NO;
                const int o = kFixedO ? o_fixed : (i - k * NO);
                const long long q = col0 + o;
                if (q < g.ncols) {
                    const lrx_c2 v = bank[bank_idx(o, k)];
                    U[static_cast<long long>(k) * g.ncols + q] = lrx_c2{v.x * g.scale, v.y * g.scale};
                }
            }
        }
        __syncthreads();
    }
}
