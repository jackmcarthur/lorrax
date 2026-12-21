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
// that the XLA route builds is never written.  A tile holds NO consecutive output columns q, each
// with its NSIDES*NS*NS operand columns (bank row (o*NSIDES + side)*SS + a*NS + b, NSIDES = 1 if
// LRX_EQ_WIN else 2): one load, the stage's inverse transform3 on all rows, the phased pair product
// into rows [0, NO) (registers across one barrier), the forward transform3 on those NO rows, and
// the scaled store.  One HBM pass.
//
// Compile-time constants (keyed): LRX_NX, LRX_NY, LRX_NZ, LRX_NS, LRX_NO, LRX_NT, LRX_MINB,
// LRX_ZR (= ceil(NO * NK / NT), the product's registers per thread), LRX_CONJ_CLOSE (0|1),
// LRX_EQ_WIN (0|1), LRX_BANK_XOR (0|1: unpadded XOR-swizzled RS=64 at NK==64 -> no=4 in 32 KiB).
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
constexpr int NO = LRX_NO, NSIDES = LRX_EQ_WIN ? 1 : 2, RP = NSIDES * SS, TR = NO * RP, ZR = LRX_ZR;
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
    for (long long col0 = (long long)blockIdx.x * NO; col0 < g.ncols; col0 += (long long)gridDim.x * NO) {
        // Load: consecutive threads on consecutive output columns (consecutive p in D and F).
        // When LRX_NT % NO == 0 (all power-of-2 NO including BANK_XOR no=1,2,4,8,16), each
        // thread owns a fixed output column o across the whole loop, so (m, gg, p) are hoisted
        // into registers once per tile (0 inner divisions, 0 static LDS).
        if constexpr ((LRX_NT % NO) == 0) {
            const int o = (int)threadIdx.x % NO;
            const long long q = col0 + o;
            const bool q_ok = (q < g.ncols);
            const long long m = q_ok ? (q / GP) : 0;
            const long long gp = q_ok ? (q - m * GP) : 0;
            const long long gg = q_ok ? (gp / g.P) : 0;
            const long long p = q_ok ? (gp - gg * g.P) : 0;
            for (int i = (int)threadIdx.x; i < TR * NK; i += LRX_NT) {
                const int rest = i / NO, r = rest % RP, k = rest / RP;
                lrx_c2 v{0.0, 0.0};
                if (q_ok) {
#if LRX_EQ_WIN
                    const int a = r / NS, b = r % NS;
#else
                    const int side = r / SS, a = (r % SS) / NS, b = r % NS;
#endif
                    const long long kg = (long long)k * g.G + gg;
#if LRX_EQ_WIN
                    const lrx_c2 d = D[(((kg * NS + a) * g.C + m) * NS + b) * g.P + p];
#else
                    const lrx_c2 d = D[(((kg * NS + a) * 2 * g.C + side * g.C + m) * NS + b) * g.P + p];
#endif
                    const lrx_c2 f = F[kg * g.P + p];
                    const lrx_c2 x = lrx_mul(d, f);
                    v = lrx_c2{x.x, -x.y};
                }
                const int row_j = BANK_XOR ? (r * NO + o) : (o * RP + r);
                bank[bank_idx(row_j, k)] = v;
            }
        } else {
            for (int i = (int)threadIdx.x; i < TR * NK; i += (int)blockDim.x) {
                const int o = i % NO, rest = i / NO, r = rest % RP, k = rest / RP;
#if LRX_EQ_WIN
                const int a = r / NS, b = r % NS;
#else
                const int side = r / SS, a = (r % SS) / NS, b = r % NS;
#endif
                const long long q = col0 + o;
                lrx_c2 v{0.0, 0.0};
                if (q < g.ncols) {
                    const long long m = q / GP, gp = q - m * GP, gg = gp / g.P, p = gp - gg * g.P;
                    const long long kg = (long long)k * g.G + gg;
#if LRX_EQ_WIN
                    const lrx_c2 d = D[(((kg * NS + a) * g.C + m) * NS + b) * g.P + p];
#else
                    const lrx_c2 d = D[(((kg * NS + a) * 2 * g.C + side * g.C + m) * NS + b) * g.P + p];
#endif
                    const lrx_c2 f = F[kg * g.P + p];
                    const lrx_c2 x = lrx_mul(d, f);
                    v = lrx_c2{x.x, -x.y};
                }
                const int row_j = BANK_XOR ? (r * NO + o) : (o * RP + r);
                bank[bank_idx(row_j, k)] = v;
            }
        }
        __syncthreads();
#if LRX_BANK_XOR
        axis_pass_xor<NX, NY, NZ, TR, fft_direction::inverse, 2>(bank);
        axis_pass_xor<NX, NY, NZ, TR, fft_direction::inverse, 1>(bank);
        axis_pass_xor<NX, NY, NZ, TR, fft_direction::inverse, 0>(bank);
#else
        lrx_kbox::transform3<NX, NY, NZ, TR, 0, fft_direction::inverse>(bank);
#endif
        // The phased pair product, a then b in order (the XLA route's sum order), into registers.
        lrx_c2 z[ZR];
#pragma unroll
        for (int e = 0; e < ZR; ++e) {
            const int i = (int)threadIdx.x + e * LRX_NT;
            z[e] = lrx_c2{0.0, 0.0};
            if (i < NO * NK) {
                const int o = BANK_XOR ? (i / NK) : (i % NO);
                const int k = BANK_XOR ? (i % NK) : (i / NO);
#pragma unroll
                for (int a = 0; a < NS; ++a)
#pragma unroll
                    for (int b = 0; b < NS; ++b) {
                        const int rl = a * NS + b;
                        const int jl = BANK_XOR ? (rl * NO + o) : (o * RP + rl);
                        const lrx_c2 l = bank[bank_idx(jl, k)];
                        const lrx_c2 wl = lrx_iq(lrx_c2{l.x, -l.y}, g.cl[a] + g.cr[b]);
#if LRX_EQ_WIN
                        const int pa = g.pl[a], pb = g.pr[b];
                        const int rr = pa * NS + pb;
                        const int jr = BANK_XOR ? (rr * NO + o) : (o * RP + rr);
                        const lrx_c2 rv = (pa == a && pb == b) ? l : bank[bank_idx(jr, k)];
#else
                        const int rr = SS + g.pl[a] * NS + g.pr[b];
                        const int jr = BANK_XOR ? (rr * NO + o) : (o * RP + rr);
                        const lrx_c2 rv = bank[bank_idx(jr, k)];
#endif
                        const lrx_c2 t = lrx_mul(wl, rv);
                        z[e].x += t.x;
                        z[e].y += t.y;
                    }
#if LRX_CONJ_CLOSE
                z[e] = lrx_c2{z[e].x + z[e].x, 0.0};   // 2*Re(accum): FFT(z + conj(z))[q] = U[q] + conj(U[-q])
#endif
            }
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < ZR; ++e) {
            const int i = (int)threadIdx.x + e * LRX_NT;
            if (i < NO * NK) {
                const int o = BANK_XOR ? (i / NK) : (i % NO);
                const int k = BANK_XOR ? (i % NK) : (i / NO);
                bank[bank_idx(o, k)] = z[e];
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
        for (int i = (int)threadIdx.x; i < NO * NK; i += (int)blockDim.x) {
            const int o = i % NO, k = i / NO;
            const long long q = col0 + o;
            if (q < g.ncols) {
                const lrx_c2 v = bank[bank_idx(o, k)];
                U[(long long)k * g.ncols + q] = lrx_c2{v.x * g.scale, v.y * g.scale};
            }
        }
        __syncthreads();
    }
}
