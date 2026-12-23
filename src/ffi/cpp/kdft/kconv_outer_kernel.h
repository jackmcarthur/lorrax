// kconv_outer_kernel.h -- DEVICE SOURCE, run-time compiled by the leg's RTC (common/rtc_build.h);
// the host compiler never sees it.  CMake embeds it as text (kconv_outer_src.h.in) beside the k-box
// stage's text (cufft/kbox_stage_src.h.in), which hipRTC reads as the named header "kbox_stage.cuh".
//
// The ROCM port of cufft/kconv_outer_cuda_ffi.cc (the BSE W term's outer-product load & decode):
//
//   lrx_kconv_outer          U[k,a,x,b,y] = s * FFT_k( IFFT_k T[.,a,x,b,y] * V[x,y,k] )
//   lrx_kconv_outer_decode   A[t,k,c,b,y] = s * sum_{a,x} conj(Pc[k,c,a,x]) U[t,k,a,x,b,y]
//
//   T[k,a,x,b,y] = sum_K L[k,a,x,K] R'[k,K,b,y],   R' = conj(R) when LRX_CONJ   (formed on load)
//
// Architecture (MI250X / gfx90a+ CDNA2/CDNA3/CDNA4, wavefront64, 64 KiB LDS):
//   * 3-D k-box transform (LRX_REGMODE):
//       1 (NK <= 8): 1 full 3-D box per thread in registers, 0 shuffles, 0 LDS sweeps.
//       0 (NK > 8): 3-D inverse FFT -> coalesced k-fastest MidV pass (reading k-minor V[x,y,k]
//         unit-stride, matching CUDA kconv_outer_cuda_ffi.cc:158-167 to avoid 4x cache-line amp
//         and L2 thrash of L/R/Pc) -> 3-D forward FFT.  At NK == 64 (4x4x4, 8x8x1, ...),
//         LRX_BANK_XOR == 1 removes all z/y/row padding (RS = 64 -> 1024 B/col -> 32 cols fit
//         exact 32 KiB half-LDS for 2 blocks/CU, 64 cols fit 64 KiB) with axis_pass_xor on
//         bank[j * 64 + (k ^ (j & 7))] (0 bank conflicts on Z/Y/X, load_t, k-fastest MidV,
//         store, and MFMA decode).  All other grids use lrx_kbox::transform3 on the padded bank.
//       2 (optional WarpFft3D64 path, disabled on CDNA2): wavefront-64 butterfly-shuffle FFT.
//   * Load (load_t): for XB >= 4 && YB >= 4 && TR <= 64, wavefront-64 coalesced 4-wide q-chunk
//     broadcast (__shfl) so every L and R element is fetched once per tile with 64-256 B coalescing.
//   * Decode (lrx_kconv_outer_decode):
//       LRX_DECODE_MFMA == 1 (gfx90a / gfx94x / gfx950, nc > 8): exact 4M complex128 CDNA2
//         v_mfma_f64_16x16x4f64 (matching active_gemm_kernel.h's empirically verified lane layout:
//         arow = rho(li) = 4*(li&3) + (li>>2), B[lk, li], D[4*lk + r, li]), with 4x16 tiles (100%
//         N=16 MFMA fill and 16x Pc reuse), software-pipelined Pc global loads, c-chunking for
//         NC > 16 at NK = 64, t_groups trial parallelism, and zero static LDS (last reuses bank[0]).
//       LRX_DECODE_MFMA == 0 (half-LDS nc <= 8 at 2 blocks/CU with 0 AGPRs, large NK > 80, or
//         non-MFMA arch): YB-reusing register-blocked scalar decode (each Pc loaded once across
//         all YB columns; 4x8 / 8x8 half-LDS fills all 110 CUs at 2 blocks/CU for nc <= 8).
//
// Compile-time constants (keyed options): LRX_NX, LRX_NY, LRX_NZ, LRX_K, LRX_XB, LRX_YB, LRX_NT,
// LRX_MINB, LRX_CONJ, LRX_DECODE, LRX_NC, LRX_VREAL, LRX_REGMODE, LRX_BANK_XOR, LRX_DECODE_MFMA,
// LRX_MB_CHUNK, LRX_NC_CHUNK, LRX_E_KC.

// Prevent LLVM from unrolling multi-pass direct-DFT axis_pass loops inside kbox_stage.cuh
// (guarded by LRX_KBOX_NO_UNROLL_DFT in kbox_stage.cuh), trimming VGPR pressure on CDNA2.
#ifndef LRX_KBOX_NO_UNROLL_DFT
#define LRX_KBOX_NO_UNROLL_DFT 1
#endif
#include "kbox_stage.cuh"

#ifndef LRX_MINB
#define LRX_MINB 1
#endif
#ifndef LRX_SADDR32
#define LRX_SADDR32 1
#endif

#if defined(__AMDGCN__)
// On HIP/AMDGCN (CDNA2/3/4, wave64, 4 SIMDs/CU), the 2nd arg of __launch_bounds__ is
// min_waves_per_eu (waves/SIMD), NOT blocks/CU. Convert desired blocks/CU (LRX_MINB) to
// waves/SIMD = LRX_MINB * (LRX_NT / 256):
//   (512,  minb=1) -> (512,  2) [2 waves/SIMD = 256 VGPR+AGPR]
//   (512,  minb=2) -> (512,  4) [4 waves/SIMD = 128 VGPR+AGPR, 2 blocks/CU]
//   (1024, minb=1) -> (1024, 4) [4 waves/SIMD = 128 VGPR+AGPR, 1 block/CU]
#define LRX_WAVES_PER_EU ((LRX_MINB) * ((LRX_NT) >= 256 ? ((LRX_NT) / 256) : 1))
#define LRX_LAUNCH_BOUNDS __launch_bounds__(LRX_NT, LRX_WAVES_PER_EU)
#else
#define LRX_LAUNCH_BOUNDS __launch_bounds__(LRX_NT, LRX_MINB)
#endif

__device__ __forceinline__ void lrx_sched_barrier() {
#if defined(__AMDGCN__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

static_assert((LRX_NT & (LRX_NT - 1)) == 0, "LRX_NT must be a power of 2");

// Zero-instruction AMDGCN compiler barrier binding threadIdx.x to a uniform loop/phase
// SGPR salt (e.g. `p`). Masking by (LRX_NT - 1) restores LLVM's known-bits [0, LRX_NT)
// range (preserving trip-count-1 loop folding, pow2 shifts/masks, and compile-time k < NK
// elimination) while still preventing LICM hoisting across `for (p)`.
__device__ __forceinline__ int lrx_tid_in_phase(int salt) {
    unsigned int tid = threadIdx.x;
#if defined(__AMDGCN__)
    asm volatile("" : "+v"(tid) : "s"(salt));
    tid &= static_cast<unsigned int>(LRX_NT - 1);
#else
    (void)salt;
#endif
    return static_cast<int>(tid);
}

struct alignas(16) lrx_c2 { double x, y; };

// 32-bit unsigned byte-offset load for < 4 GiB per-trial operands (LRX_SADDR32 == 1):
// lowers to gfx90a global_load_dwordx4 v[...], v_byte_off, s[base] offset:imm_elem*16
// (1 VGPR offset + uniform SGPR base + folded immediate offset, zero `<< 4` per load).
__device__ __forceinline__ lrx_c2 lrx_ld_c2_b32(
    const lrx_c2* __restrict__ base, unsigned int byte_off, int imm_elem = 0) {
#if defined(__AMDGCN__) && LRX_SADDR32
    return reinterpret_cast<const lrx_c2*>(
        reinterpret_cast<const char*>(base) + byte_off)[imm_elem];
#else
    return reinterpret_cast<const lrx_c2*>(
        reinterpret_cast<const char*>(base) + static_cast<unsigned long long>(byte_off))[imm_elem];
#endif
}

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NK = NX * NY * NZ;
constexpr int KK = LRX_K, XB = LRX_XB, YB = LRX_YB, TR = XB * YB;
constexpr int REG_MODE = LRX_REGMODE;
constexpr int BANK_XOR = LRX_BANK_XOR;
constexpr int NW = LRX_NT / 64;
static_assert(LRX_NT % 64 == 0 && NW >= 1, "ROCm outer kernel requires a multiple of 64 threads");
using GK = lrx_kbox::Geo<NX, NY, NZ>;
using lrx_kbox::fft_direction;

#if LRX_REGMODE == 0
constexpr int RS = BANK_XOR ? NK : GK::RS;
static_assert(!BANK_XOR || (NK % 8 == 0 && TR % 8 == 0 && TR >= 8),
              "LRX_REGMODE == 0 with BANK_XOR requires NK and TR multiples of 8");
#elif LRX_REGMODE == 1
constexpr int RS = NK | 1;
static_assert(!BANK_XOR, "LRX_REGMODE == 1 does not use BANK_XOR");
#else
constexpr int RS = BANK_XOR ? NK : (NK | 1);
#endif

// The host's OuterGeo (kconv_outer_rocm_ffi.cc), field for field.
// 32-bit int dimensions/counts (host-gated < 2^31) trim 14 SGPRs on gfx90a (avoiding SGPR
// spill frames past the 102-SGPR ceiling), while 64-bit trial strides stay long long.
struct OuterGeo {
    int na, mx, nb, my;              // U (nk, na, mx, nb, my)
    int nxb, nyb;                    // x blocks, y blocks (of XB, YB)
    int ngrp, per;                   // phases per item, pairs per phase
    int items, combos;               // nyb * nb items; n_cblk * items * ngrp combos
    int nc;                          // total decode bands (A ([bt,] nk, nc, nb, my))
    int bt, t_groups, n_cblk, work;  // trial count, trial groups, c chunks, total work blocks
    int _pad;                        // explicit 8-byte alignment before 64-bit strides
    long long l_stride, r_stride, a_stride;
    double scale;
};

__device__ __forceinline__ lrx_c2 lrx_mul(lrx_c2 a, lrx_c2 b) {
    return lrx_c2{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
#if LRX_VREAL
using lrx_v_t = double;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, double b) {
    return lrx_c2{a.x * b, a.y * b};
}
#else
using lrx_v_t = lrx_c2;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, lrx_c2 b) {
    return lrx_mul(a, b);
}
#endif

// Wavefront-64 XOR shuffle on double (lowers to ds_swizzle_b32 on CDNA2 for compile-time MASK < 32).
template <int MASK>
__device__ __forceinline__ double lrx_shfl_xor_d(double v, int lane) {
#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    (void)lane;
    return __shfl_xor(v, MASK, 64);
#else
    return __shfl(v, lane ^ MASK, 64);
#endif
}

#if LRX_REGMODE == 2
// Wavefront-64 register-resident 3-D FFT for power-of-2 k-grids with 8 < NK <= 64 and axes <= 8.
// Each sub-wavefront of S_LANE = NK / E_REG lanes (S_LANE <= 16) holds one complete 3-D box in
// E_REG = max(NX, NY, NZ) registers per lane (BPW = 64 / S_LANE boxes per wavefront), executing
// Z -> Y -> X radix-2/4/8 FFTs with 0 LDS sweeps and 0 __syncthreads() via butterfly shuffles.
template <int NX_, int NY_, int NZ_>
struct WarpFft3D64 {
    static constexpr int ilog2_ct(int n) {
        int r = 0;
        while ((1 << r) < n) ++r;
        return r;
    }
    static constexpr int max3_ct(int a, int b, int c) {
        return a > b ? (a > c ? a : c) : (b > c ? b : c);
    }
    static constexpr int NK_ = NX_ * NY_ * NZ_;
    static constexpr int E_REG = max3_ct(NX_, NY_, NZ_);
    static constexpr int S_LANE = NK_ / E_REG;
    static constexpr int LOG_E = ilog2_ct(E_REG);
    static constexpr int LOG_S = ilog2_ct(S_LANE);
    static constexpr int BPW = 64 / S_LANE;
    static constexpr int LX = ilog2_ct(NX_), LY = ilog2_ct(NY_), LZ = ilog2_ct(NZ_);
    static constexpr bool BANK_YXZ = (LZ >= LY);

    struct BitMap { int reg[3]; int lane[4]; };
    struct AxisSwap {
        int w;
        int lane_pos[3];
        int pre_perm[8], inv_pre[8], post_perm[8], inv_post[8];
        BitMap after;
    };

    __device__ __forceinline__ static int bank_k(int k) {
        const int kz = k & (NZ_ - 1);
        const int ky = (k >> LZ) & (NY_ - 1);
        const int kx = k >> (LY + LZ);
        if constexpr (BANK_YXZ) return (kz << (LX + LY)) | (kx << LY) | ky;
        else                    return (kz << (LX + LY)) | (ky << LX) | kx;
    }

    static constexpr BitMap init_bitmap() {
        int bits[6] = {0, 0, 0, 0, 0, 0};
        int pos = 0;
        if constexpr (BANK_YXZ) {
            for (int i = 0; i < LY; ++i) bits[pos++] = LZ + i;
            for (int i = 0; i < LX; ++i) bits[pos++] = LY + LZ + i;
            for (int i = 0; i < LZ; ++i) bits[pos++] = i;
        } else {
            for (int i = 0; i < LX; ++i) bits[pos++] = LY + LZ + i;
            for (int i = 0; i < LY; ++i) bits[pos++] = LZ + i;
            for (int i = 0; i < LZ; ++i) bits[pos++] = i;
        }
        BitMap bm{{0, 0, 0}, {0, 0, 0, 0}};
        for (int p = 0; p < LOG_S; ++p) bm.lane[p] = bits[p];
        for (int i = 0; i < LOG_E; ++i) bm.reg[i] = bits[LOG_S + i];
        return bm;
    }

    static constexpr AxisSwap plan_bring(BitMap cur, int ax_lo, int ax_len) {
        AxisSwap sp{0, {0, 0, 0}, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7},
                    {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}, cur};
        if (ax_len <= 0) return sp;
        int w = 0;
        for (int p = 0; p < LOG_S; ++p)
            if (cur.lane[p] >= ax_lo && cur.lane[p] < ax_lo + ax_len) sp.lane_pos[w++] = p;
        sp.w = w;
        int evict[3] = {0, 0, 0}, keep[3] = {0, 0, 0}, ne = 0, nk_ = 0;
        for (int i = 0; i < LOG_E; ++i) {
            const bool in_ax = (cur.reg[i] >= ax_lo && cur.reg[i] < ax_lo + ax_len);
            if (!in_ax && ne < w) evict[ne++] = i;
            else keep[nk_++] = i;
        }
        int src_pre[3] = {0, 0, 0}, mid_reg[3] = {0, 0, 0};
        for (int d = 0; d < w; ++d) { src_pre[d] = evict[d]; mid_reg[d] = cur.reg[evict[d]]; }
        for (int d = w; d < LOG_E; ++d) { src_pre[d] = keep[d - w]; mid_reg[d] = cur.reg[keep[d - w]]; }
        for (int e_new = 0; e_new < E_REG; ++e_new) {
            int e_old = 0;
            for (int d = 0; d < LOG_E; ++d) e_old |= (((e_new >> d) & 1) << src_pre[d]);
            sp.pre_perm[e_new] = e_old;
            sp.inv_pre[e_old] = e_new;
        }
        int sw_reg[3] = {mid_reg[0], mid_reg[1], mid_reg[2]};
        BitMap nxt = cur;
        for (int d = 0; d < w; ++d) {
            sw_reg[d] = cur.lane[sp.lane_pos[d]];
            nxt.lane[sp.lane_pos[d]] = mid_reg[d];
        }
        for (int d = 0; d < ax_len; ++d) nxt.reg[d] = ax_lo + d;
        int nr = ax_len;
        for (int i = 0; i < LOG_E; ++i)
            if (sw_reg[i] < ax_lo || sw_reg[i] >= ax_lo + ax_len) nxt.reg[nr++] = sw_reg[i];
        int src_post[3] = {0, 0, 0};
        for (int d = 0; d < LOG_E; ++d)
            for (int i = 0; i < LOG_E; ++i)
                if (sw_reg[i] == nxt.reg[d]) { src_post[d] = i; break; }
        for (int e_new = 0; e_new < E_REG; ++e_new) {
            int e_old = 0;
            for (int d = 0; d < LOG_E; ++d) e_old |= (((e_new >> d) & 1) << src_post[d]);
            sp.post_perm[e_new] = e_old;
            sp.inv_post[e_old] = e_new;
        }
        sp.after = nxt;
        return sp;
    }

    template <int STEP>
    static constexpr AxisSwap sw_step() {
        constexpr AxisSwap sw_z = plan_bring(init_bitmap(), 0, LZ);
        if constexpr (STEP == 0) return sw_z;
        constexpr AxisSwap sw_y = plan_bring(sw_z.after, LZ, LY);
        if constexpr (STEP == 1) return sw_y;
        return plan_bring(sw_y.after, LY + LZ, LX);
    }
    static constexpr BitMap bm_mid_ct() { return sw_step<2>().after; }

    static constexpr int reg_k(BitMap bm, int e) {
        int rk = 0;
        for (int d = 0; d < LOG_E; ++d) rk |= (((e >> d) & 1) << bm.reg[d]);
        return rk;
    }
    __device__ __forceinline__ static int lane_k(BitMap bm, int sl) {
        int lk = 0;
#pragma unroll
        for (int p = 0; p < LOG_S; ++p) lk |= (((sl >> p) & 1) << bm.lane[p]);
        return lk;
    }

    template <int N_ELEM, int STRIDE, int MASK>
    __device__ __forceinline__ static void butterfly_stage(lrx_c2* p, int lane, int sl) {
        const bool b = (sl & MASK) != 0;
#pragma unroll
        for (int i = 0; i < N_ELEM; i += 2 * STRIDE) {
#pragma unroll
            for (int k = 0; k < STRIDE; ++k) {
                const int a = i + k, c = a + STRIDE;
                const double sx = b ? p[a].x : p[c].x;
                const double rx = lrx_shfl_xor_d<MASK>(sx, lane);
                if (b) p[a].x = rx; else p[c].x = rx;
            }
        }
#pragma unroll
        for (int i = 0; i < N_ELEM; i += 2 * STRIDE) {
#pragma unroll
            for (int k = 0; k < STRIDE; ++k) {
                const int a = i + k, c = a + STRIDE;
                const double sy = b ? p[a].y : p[c].y;
                const double ry = lrx_shfl_xor_d<MASK>(sy, lane);
                if (b) p[a].y = ry; else p[c].y = ry;
            }
        }
    }

    template <int W, int M0, int M1, int M2>
    __device__ __forceinline__ static void warp_swap_mask(lrx_c2 (&r)[E_REG], int lane, int sl) {
        if constexpr (W == 1) {
#pragma unroll
            for (int g = 0; g < E_REG; g += 2) butterfly_stage<2, 1, M0>(r + g, lane, sl);
        } else if constexpr (W == 2) {
#pragma unroll
            for (int g = 0; g < E_REG; g += 4) {
                butterfly_stage<4, 1, M0>(r + g, lane, sl);
                butterfly_stage<4, 2, M1>(r + g, lane, sl);
            }
        } else if constexpr (W == 3) {
            butterfly_stage<8, 1, M0>(r, lane, sl);
            butterfly_stage<8, 2, M1>(r, lane, sl);
            butterfly_stage<8, 4, M2>(r, lane, sl);
        }
    }

    static constexpr bool perm_is_id(const int (&p)[8]) {
        for (int e = 0; e < E_REG; ++e) if (p[e] != e) return false;
        return true;
    }

    __device__ __forceinline__ static void permute_reg(lrx_c2 (&r)[E_REG], const int (&p)[8]) {
        lrx_c2 t[E_REG];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) t[e] = r[p[e]];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) r[e] = t[e];
    }

    template <int STEP, bool INV>
    __device__ __forceinline__ static void bring_impl(lrx_c2 (&r)[E_REG], int lane, int sl) {
        constexpr AxisSwap sp = sw_step<STEP>();
        if constexpr (!INV) {
            if constexpr (!perm_is_id(sp.pre_perm)) permute_reg(r, sp.pre_perm);
        } else {
            if constexpr (!perm_is_id(sp.inv_post)) permute_reg(r, sp.inv_post);
        }
        if constexpr (sp.w > 0) {
            constexpr int m0 = 1 << sp.lane_pos[0];
            constexpr int m1 = sp.w > 1 ? (1 << sp.lane_pos[1]) : 0;
            constexpr int m2 = sp.w > 2 ? (1 << sp.lane_pos[2]) : 0;
            warp_swap_mask<sp.w, m0, m1, m2>(r, lane, sl);
        } else {
            (void)lane;
            (void)sl;
        }
        if constexpr (!INV) {
            if constexpr (!perm_is_id(sp.post_perm)) permute_reg(r, sp.post_perm);
        } else {
            if constexpr (!perm_is_id(sp.inv_pre)) permute_reg(r, sp.inv_pre);
        }
    }

    template <int N, fft_direction Dir>
    __device__ __forceinline__ static void run_axis(lrx_c2 (&r)[E_REG]) {
        if constexpr (N > 1) {
            constexpr double sg = (Dir == fft_direction::forward) ? -1.0 : 1.0;
#pragma unroll
            for (int g = 0; g < E_REG; g += N) {
                lrx_kbox::dft::Cplx<double> u[N];
#pragma unroll
                for (int i = 0; i < N; ++i) { u[i].x = r[g + i].x; u[i].y = r[g + i].y; }
                lrx_kbox::dft::fft_pow2<N>(u, sg);
#pragma unroll
                for (int i = 0; i < N; ++i) { r[g + i].x = u[i].x; r[g + i].y = u[i].y; }
            }
        } else {
            (void)r;
        }
    }

    __device__ __forceinline__ static void fft_inv(lrx_c2 (&r)[E_REG], int lane, int sl) {
        bring_impl<0, false>(r, lane, sl); run_axis<NZ_, fft_direction::inverse>(r);
        bring_impl<1, false>(r, lane, sl); run_axis<NY_, fft_direction::inverse>(r);
        bring_impl<2, false>(r, lane, sl); run_axis<NX_, fft_direction::inverse>(r);
    }

    __device__ __forceinline__ static void fft_fwd(lrx_c2 (&r)[E_REG], int lane, int sl) {
        run_axis<NX_, fft_direction::forward>(r); bring_impl<2, true>(r, lane, sl);
        run_axis<NY_, fft_direction::forward>(r); bring_impl<1, true>(r, lane, sl);
        run_axis<NZ_, fft_direction::forward>(r); bring_impl<0, true>(r, lane, sl);
    }
};

using WFFT = WarpFft3D64<NX, NY, NZ>;
static_assert(!BANK_XOR || (WFFT::S_LANE >= 8 && (WFFT::S_LANE & 7) == 0),
              "BANK_XOR requires S_LANE a multiple of 8 for conflict-free XOR swizzle");
__device__ __forceinline__ int bank_k(int k) { return WFFT::bank_k(k); }
#elif LRX_REGMODE == 1
__device__ __forceinline__ int bank_k(int k) { return k; }
#else
__device__ __forceinline__ int bank_k(int k) {
    if constexpr (BANK_XOR) return k;
    else                    return GK::at(k);
}
#endif

__device__ __forceinline__ int bank_idx(int j, int kb) {
    if constexpr (BANK_XOR) return j * RS + (kb ^ (j & 7));
    else                    return j * RS + kb;
}

// Load: bank[j, bank_k(k)] = T[k, a, x0 + xi, b, y0 + yi] (j = xi * YB + yi), zero past mx, my.
// For even-dimension tiles (4x16, 8x8, 4x8, 4x4, 2x4; TR/4 divides 64), each (TR/4)-lane sub-wave
// owns one k-slice with 2x2 register blocking (xi0=tx2, xi1=tx2+XB/2; yi0=ty2, yi1=ty2+YB/2):
//   - Zero __shfl / ds_bpermute_b32 instructions and zero extra LDS bytes (exact 64 KiB NK=64 safe).
//   - Consecutive ty2 lanes issue 64-128 B unit-stride coalesced R loads (L1-broadcast across XH),
//     and YH lanes sharing tx2 L1-broadcast identical L loads (contiguous along K -> L1 cache hits).
//   - 4 complex FMAs (16 FP64 FMAs) per 4 complex loads -> 2x arithmetic intensity vs 1x1 load_t.
__device__ __forceinline__ void load_t(lrx_c2* bank, const lrx_c2* __restrict__ L, const lrx_c2* __restrict__ R,
                                       const OuterGeo& g, int a, int b, int x0, int y0, int xlim, int ylim, int salt) {
    const int tid = lrx_tid_in_phase(salt);
    const long long rk = (long long)g.nb * g.my;                   // R stride between K rows
    // Guard against non-template C++17 `if constexpr` eager evaluation of `64 / (TR / 4)` when TR < 4 (e.g. 1x1 on 12^3).
    constexpr int kRawLpw = TR / 4;
    constexpr int kSafeLpw = (kRawLpw > 0) ? kRawLpw : 1;
    if constexpr (XB >= 2 && YB >= 2 && (XB % 2 == 0) && (YB % 2 == 0) &&
                  kRawLpw >= 1 && kRawLpw <= 64 && (64 % kSafeLpw == 0)) {
        constexpr int LPW = kSafeLpw;
        constexpr int KPW = 64 / LPW;
        constexpr int XH = (XB / 2) > 0 ? (XB / 2) : 1;
        constexpr int YH = (YB / 2) > 0 ? (YB / 2) : 1;
        const int wave = tid >> 6;
        const int lane = tid & 63;
        const int sub = lane / LPW;
        const int sl = lane - sub * LPW;
        const int tx2 = sl / YH;
        const int ty2 = sl - tx2 * YH;
        const int xi0 = tx2, xi1 = tx2 + XH;
        const int yi0 = ty2, yi1 = ty2 + YH;
        constexpr int k_stride = NW * KPW;
        constexpr bool kFullK = (NK % k_stride == 0);
        const bool full_tile = (xlim == XB && ylim == YB);
#if LRX_SADDR32
        const unsigned int na_u = (unsigned int)g.na, mx_u = (unsigned int)g.mx;
        const unsigned int rk_u = (unsigned int)rk;
        const unsigned int rk_bytes = rk_u << 4;
        const unsigned int l_k_stride_u = na_u * mx_u * (unsigned int)KK;
        const unsigned int r_k_stride_u = (unsigned int)KK * rk_u;
        const unsigned int l_a_off = ((unsigned int)a * mx_u + (unsigned int)(x0 + xi0)) * (unsigned int)KK;
        const unsigned int r_b_off = (unsigned int)b * (unsigned int)g.my + (unsigned int)(y0 + yi0);
        if (full_tile) {
#pragma unroll 1
            for (int k0 = wave * KPW; k0 < NK; k0 += k_stride) {
                const int k = k0 + sub;
                if (kFullK || k < NK) {
                    unsigned int l_byte = ((unsigned int)k * l_k_stride_u + l_a_off) << 4;
                    unsigned int r_byte = ((unsigned int)k * r_k_stride_u + r_b_off) << 4;
                    double re00 = 0.0, im00 = 0.0, re01 = 0.0, im01 = 0.0;
                    double re10 = 0.0, im10 = 0.0, re11 = 0.0, im11 = 0.0;
#pragma unroll 1
                    for (int q = 0; q < KK; ++q) {
                        const lrx_c2 l0 = lrx_ld_c2_b32(L, l_byte, 0);
                        const lrx_c2 l1 = lrx_ld_c2_b32(L, l_byte, XH * KK);
                        const lrx_c2 r0 = lrx_ld_c2_b32(R, r_byte, 0);
                        const lrx_c2 r1 = lrx_ld_c2_b32(R, r_byte, YH);
#if LRX_CONJ
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(l0.y, r0.y, re00);
                        im00 = fma(l0.y, r0.x, im00); im00 = fma(-l0.x, r0.y, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(l0.y, r1.y, re01);
                        im01 = fma(l0.y, r1.x, im01); im01 = fma(-l0.x, r1.y, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(l1.y, r0.y, re10);
                        im10 = fma(l1.y, r0.x, im10); im10 = fma(-l1.x, r0.y, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(l1.y, r1.y, re11);
                        im11 = fma(l1.y, r1.x, im11); im11 = fma(-l1.x, r1.y, im11);
#else
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(-l0.y, r0.y, re00);
                        im00 = fma(l0.x, r0.y, im00); im00 = fma(l0.y, r0.x, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(-l0.y, r1.y, re01);
                        im01 = fma(l0.x, r1.y, im01); im01 = fma(l0.y, r1.x, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(-l1.y, r0.y, re10);
                        im10 = fma(l1.x, r0.y, im10); im10 = fma(l1.y, r0.x, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(-l1.y, r1.y, re11);
                        im11 = fma(l1.x, r1.y, im11); im11 = fma(l1.y, r1.x, im11);
#endif
                        l_byte += 16u;
                        r_byte += rk_bytes;
                    }
                    const int bk = bank_k(k);
                    bank[bank_idx(xi0 * YB + yi0, bk)] = lrx_c2{re00, im00};
                    bank[bank_idx(xi0 * YB + yi1, bk)] = lrx_c2{re01, im01};
                    bank[bank_idx(xi1 * YB + yi0, bk)] = lrx_c2{re10, im10};
                    bank[bank_idx(xi1 * YB + yi1, bk)] = lrx_c2{re11, im11};
                }
            }
        } else {
            const bool x0_in = (xi0 < xlim);
            const bool x1_in = (xi1 < xlim);
            const bool y0_in = (yi0 < ylim);
            const bool y1_in = (yi1 < ylim);
#pragma unroll 1
            for (int k0 = wave * KPW; k0 < NK; k0 += k_stride) {
                const int k = k0 + sub;
                if (kFullK || k < NK) {
                    unsigned int l_byte = ((unsigned int)k * l_k_stride_u + l_a_off) << 4;
                    unsigned int r_byte = ((unsigned int)k * r_k_stride_u + r_b_off) << 4;
                    double re00 = 0.0, im00 = 0.0, re01 = 0.0, im01 = 0.0;
                    double re10 = 0.0, im10 = 0.0, re11 = 0.0, im11 = 0.0;
#pragma unroll 1
                    for (int q = 0; q < KK; ++q) {
                        const lrx_c2 l0 = x0_in ? lrx_ld_c2_b32(L, l_byte, 0) : lrx_c2{0.0, 0.0};
                        const lrx_c2 l1 = x1_in ? lrx_ld_c2_b32(L, l_byte, XH * KK) : lrx_c2{0.0, 0.0};
                        const lrx_c2 r0 = y0_in ? lrx_ld_c2_b32(R, r_byte, 0) : lrx_c2{0.0, 0.0};
                        const lrx_c2 r1 = y1_in ? lrx_ld_c2_b32(R, r_byte, YH) : lrx_c2{0.0, 0.0};
#if LRX_CONJ
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(l0.y, r0.y, re00);
                        im00 = fma(l0.y, r0.x, im00); im00 = fma(-l0.x, r0.y, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(l0.y, r1.y, re01);
                        im01 = fma(l0.y, r1.x, im01); im01 = fma(-l0.x, r1.y, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(l1.y, r0.y, re10);
                        im10 = fma(l1.y, r0.x, im10); im10 = fma(-l1.x, r0.y, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(l1.y, r1.y, re11);
                        im11 = fma(l1.y, r1.x, im11); im11 = fma(-l1.x, r1.y, im11);
#else
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(-l0.y, r0.y, re00);
                        im00 = fma(l0.x, r0.y, im00); im00 = fma(l0.y, r0.x, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(-l0.y, r1.y, re01);
                        im01 = fma(l0.x, r1.y, im01); im01 = fma(l0.y, r1.x, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(-l1.y, r0.y, re10);
                        im10 = fma(l1.x, r0.y, im10); im10 = fma(l1.y, r0.x, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(-l1.y, r1.y, re11);
                        im11 = fma(l1.x, r1.y, im11); im11 = fma(l1.y, r1.x, im11);
#endif
                        l_byte += 16u;
                        r_byte += rk_bytes;
                    }
                    const int bk = bank_k(k);
                    bank[bank_idx(xi0 * YB + yi0, bk)] = (x0_in && y0_in) ? lrx_c2{re00, im00} : lrx_c2{0.0, 0.0};
                    bank[bank_idx(xi0 * YB + yi1, bk)] = (x0_in && y1_in) ? lrx_c2{re01, im01} : lrx_c2{0.0, 0.0};
                    bank[bank_idx(xi1 * YB + yi0, bk)] = (x1_in && y0_in) ? lrx_c2{re10, im10} : lrx_c2{0.0, 0.0};
                    bank[bank_idx(xi1 * YB + yi1, bk)] = (x1_in && y1_in) ? lrx_c2{re11, im11} : lrx_c2{0.0, 0.0};
                }
            }
        }
#else
        const long long l_a_off = ((long long)a * g.mx + x0) * KK;
        const long long r_b_off = (long long)b * g.my + y0;
        if (full_tile) {
#pragma unroll 1
            for (int k0 = wave * KPW; k0 < NK; k0 += k_stride) {
                const int k = k0 + sub;
                if (kFullK || k < NK) {
                    const lrx_c2* lb_k = L + (long long)k * g.na * g.mx * KK + l_a_off;
                    const lrx_c2* rb_k = R + (long long)k * KK * rk + r_b_off;
                    double re00 = 0.0, im00 = 0.0, re01 = 0.0, im01 = 0.0;
                    double re10 = 0.0, im10 = 0.0, re11 = 0.0, im11 = 0.0;
                    const lrx_c2* lp0 = lb_k + (long long)xi0 * KK;
                    const lrx_c2* lp1 = lb_k + (long long)xi1 * KK;
                    const lrx_c2* rq = rb_k;
#pragma unroll 1
                    for (int q = 0; q < KK; ++q) {
                        const lrx_c2 l0 = lp0[q];
                        const lrx_c2 l1 = lp1[q];
                        const lrx_c2 r0 = rq[yi0];
                        const lrx_c2 r1 = rq[yi1];
#if LRX_CONJ
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(l0.y, r0.y, re00);
                        im00 = fma(l0.y, r0.x, im00); im00 = fma(-l0.x, r0.y, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(l0.y, r1.y, re01);
                        im01 = fma(l0.y, r1.x, im01); im01 = fma(-l0.x, r1.y, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(l1.y, r0.y, re10);
                        im10 = fma(l1.y, r0.x, im10); im10 = fma(-l1.x, r0.y, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(l1.y, r1.y, re11);
                        im11 = fma(l1.y, r1.x, im11); im11 = fma(-l1.x, r1.y, im11);
#else
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(-l0.y, r0.y, re00);
                        im00 = fma(l0.x, r0.y, im00); im00 = fma(l0.y, r0.x, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(-l0.y, r1.y, re01);
                        im01 = fma(l0.x, r1.y, im01); im01 = fma(l0.y, r1.x, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(-l1.y, r0.y, re10);
                        im10 = fma(l1.x, r0.y, im10); im10 = fma(l1.y, r0.x, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(-l1.y, r1.y, re11);
                        im11 = fma(l1.x, r1.y, im11); im11 = fma(l1.y, r1.x, im11);
#endif
                        rq += rk;
                    }
                    const int bk = bank_k(k);
                    bank[bank_idx(xi0 * YB + yi0, bk)] = lrx_c2{re00, im00};
                    bank[bank_idx(xi0 * YB + yi1, bk)] = lrx_c2{re01, im01};
                    bank[bank_idx(xi1 * YB + yi0, bk)] = lrx_c2{re10, im10};
                    bank[bank_idx(xi1 * YB + yi1, bk)] = lrx_c2{re11, im11};
                }
            }
        } else {
            const bool x0_in = (xi0 < xlim);
            const bool x1_in = (xi1 < xlim);
            const bool y0_in = (yi0 < ylim);
            const bool y1_in = (yi1 < ylim);
#pragma unroll 1
            for (int k0 = wave * KPW; k0 < NK; k0 += k_stride) {
                const int k = k0 + sub;
                if (kFullK || k < NK) {
                    const lrx_c2* lb_k = L + (long long)k * g.na * g.mx * KK + l_a_off;
                    const lrx_c2* rb_k = R + (long long)k * KK * rk + r_b_off;
                    double re00 = 0.0, im00 = 0.0, re01 = 0.0, im01 = 0.0;
                    double re10 = 0.0, im10 = 0.0, re11 = 0.0, im11 = 0.0;
                    const lrx_c2* lp0 = lb_k + (long long)xi0 * KK;
                    const lrx_c2* lp1 = lb_k + (long long)xi1 * KK;
                    const lrx_c2* rq = rb_k;
#pragma unroll 1
                    for (int q = 0; q < KK; ++q) {
                        const lrx_c2 l0 = x0_in ? lp0[q] : lrx_c2{0.0, 0.0};
                        const lrx_c2 l1 = x1_in ? lp1[q] : lrx_c2{0.0, 0.0};
                        const lrx_c2 r0 = y0_in ? rq[yi0] : lrx_c2{0.0, 0.0};
                        const lrx_c2 r1 = y1_in ? rq[yi1] : lrx_c2{0.0, 0.0};
#if LRX_CONJ
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(l0.y, r0.y, re00);
                        im00 = fma(l0.y, r0.x, im00); im00 = fma(-l0.x, r0.y, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(l0.y, r1.y, re01);
                        im01 = fma(l0.y, r1.x, im01); im01 = fma(-l0.x, r1.y, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(l1.y, r0.y, re10);
                        im10 = fma(l1.y, r0.x, im10); im10 = fma(-l1.x, r0.y, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(l1.y, r1.y, re11);
                        im11 = fma(l1.y, r1.x, im11); im11 = fma(-l1.x, r1.y, im11);
#else
                        re00 = fma(l0.x, r0.x, re00); re00 = fma(-l0.y, r0.y, re00);
                        im00 = fma(l0.x, r0.y, im00); im00 = fma(l0.y, r0.x, im00);
                        re01 = fma(l0.x, r1.x, re01); re01 = fma(-l0.y, r1.y, re01);
                        im01 = fma(l0.x, r1.y, im01); im01 = fma(l0.y, r1.x, im01);
                        re10 = fma(l1.x, r0.x, re10); re10 = fma(-l1.y, r0.y, re10);
                        im10 = fma(l1.x, r0.y, im10); im10 = fma(l1.y, r0.x, im10);
                        re11 = fma(l1.x, r1.x, re11); re11 = fma(-l1.y, r1.y, re11);
                        im11 = fma(l1.x, r1.y, im11); im11 = fma(l1.y, r1.x, im11);
#endif
                        rq += rk;
                    }
                    const int bk = bank_k(k);
                    bank[bank_idx(xi0 * YB + yi0, bk)] = (x0_in && y0_in) ? lrx_c2{re00, im00} : lrx_c2{0.0, 0.0};
                    bank[bank_idx(xi0 * YB + yi1, bk)] = (x0_in && y1_in) ? lrx_c2{re01, im01} : lrx_c2{0.0, 0.0};
                    bank[bank_idx(xi1 * YB + yi0, bk)] = (x1_in && y0_in) ? lrx_c2{re10, im10} : lrx_c2{0.0, 0.0};
                    bank[bank_idx(xi1 * YB + yi1, bk)] = (x1_in && y1_in) ? lrx_c2{re11, im11} : lrx_c2{0.0, 0.0};
                }
            }
        }
#endif
    } else {
#pragma unroll 1
        for (int i = tid; i < TR * NK; i += LRX_NT) {
            const int j = i % TR, k = i / TR, xi = j / YB, yi = j % YB;
            double re = 0.0, im = 0.0;
            if (xi < xlim && yi < ylim) {
                const lrx_c2* lp = L + (((long long)k * g.na + a) * g.mx + x0 + xi) * KK;
                const lrx_c2* rq = R + (long long)k * KK * rk + (long long)b * g.my + y0 + yi;
#pragma unroll 1
                for (int q = 0; q < KK; ++q) {
                    const lrx_c2 lv = lp[q], rv = *rq;
#if LRX_CONJ
                    re = fma(lv.x, rv.x, re); re = fma(lv.y, rv.y, re);
                    im = fma(lv.y, rv.x, im); im = fma(-lv.x, rv.y, im);
#else
                    re = fma(lv.x, rv.x, re); re = fma(-lv.y, rv.y, re);
                    im = fma(lv.x, rv.y, im); im = fma(lv.y, rv.x, im);
#endif
                    rq += rk;
                }
            }
            bank[bank_idx(j, bank_k(k))] = lrx_c2{re, im};
        }
    }
    __syncthreads();
}

#if LRX_REGMODE == 0 && LRX_BANK_XOR
// Unpadded XOR-swizzled 1-D axis pass (RS == NK, bank[j * NK + (k ^ (j & 7))]).
// For TR >= 8 a multiple of 8, line_of<TR> deals 8 consecutive j's with identical li (hence
// identical k) to each 8-lane LDS group, so ((k & 7) ^ (j & 7)) hits all 8 16-B bank groups with
// 0 conflicts on every axis (Z, Y, X) while compiling out length-1 axes (e.g. NZ == 1 on 8x8x1).
template <int NX_, int NY_, int NZ_, int TR_, fft_direction Dir, int AX>
__device__ __forceinline__ void axis_pass_xor(lrx_c2* bank, int salt) {
    constexpr int N = AX == 2 ? NZ_ : (AX == 1 ? NY_ : NX_);
    constexpr int n = (NX_ * NY_ * NZ_) / N;
    if constexpr (N > 1) {
        int j, li;
#pragma unroll 1
        for (int l = lrx_tid_in_phase(salt); l < TR_ * n; l += LRX_NT) {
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
        (void)salt;
    }
}
#endif

// One pair's convolution in the bank: load, inverse 3-D FFT, Mid with V k-minor, forward 3-D FFT.
// On LRX_REGMODE == 0, fuses X-inv + MidV + X-fwd in registers with li-fastest unit-stride V[x,y,k]
// reads (and 0-conflict BANK_XOR on NK==64), eliminating 4 LDS sweeps and 2 barriers per pair.
// Optional BeforeFwd callback runs right after X-fwd (before Y-fwd/Z-fwd) so MFMA decode can
// overlap its cold kk=0 Pc global load behind Y-fwd + Z-fwd + 2 __syncthreads() with 0 extra
// VGPRs live across load_t or MidV.
template <class BeforeFwd = lrx_kbox::NoOp>
__device__ __forceinline__ void conv_pair(lrx_c2* bank, const lrx_c2* __restrict__ L, const lrx_c2* __restrict__ R,
                                          const lrx_v_t* __restrict__ V, const OuterGeo& g, int a, int b, int x0,
                                          int y0, int xlim, int ylim, int salt, BeforeFwd before_fwd = {}) {
    load_t(bank, L, R, g, a, b, x0, y0, xlim, ylim, salt);
    const lrx_v_t* vb = V + ((long long)x0 * g.my + y0) * NK;
#if LRX_REGMODE == 0
    constexpr int n = NY * NZ;
    constexpr bool kLiFast = !BANK_XOR || (n >= 8 && (n % 8 == 0));
#if LRX_VREAL
    // 1-line/thread real-V prefetch before Z-inv/Y-inv overlaps V HBM latency behind inverse FFT
    // LDS passes when register headroom permits (U, scalar decode, and WPE <= 2 or <= 32-acc MFMA).
#if LRX_DECODE && LRX_DECODE_MFMA
    constexpr int kKwPref = (NK + NW - 1) / NW;
    constexpr bool kPrefetchV = (TR * n <= LRX_NT) && (NX <= 6) &&
                                (LRX_WAVES_PER_EU <= 2 || (kKwPref * LRX_MB_CHUNK <= 2));
#else
    constexpr bool kPrefetchV = (TR * n <= LRX_NT) && (NX <= 6);
#endif
    double v_pref[kPrefetchV ? NX : 1];
    if constexpr (kPrefetchV) {
        const int lp = lrx_tid_in_phase(salt);
        if (lp < TR * n) {
            int jp, lip;
            if constexpr (kLiFast) {
                lip = lp % n;
                jp = lp / n;
            } else {
                lrx_kbox::line_of<TR>(lp, n, jp, lip);
            }
            const int xip = jp / YB, yip = jp - xip * YB;
            if (xip < xlim && yip < ylim) {
                const double* vjp = vb + ((long long)xip * g.my + yip) * NK + lip;
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v_pref[kx] = vjp[kx * n];
            } else {
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v_pref[kx] = 0.0;
            }
        }
        lrx_sched_barrier();
    }
#endif
#if LRX_BANK_XOR
    axis_pass_xor<NX, NY, NZ, TR, fft_direction::inverse, 2>(bank, salt);
    axis_pass_xor<NX, NY, NZ, TR, fft_direction::inverse, 1>(bank, salt);
#else
    lrx_kbox::axis_pass<NX, NY, NZ, TR, 0, fft_direction::inverse, 2>(
        bank, lrx_tid_in_phase(salt), LRX_NT, lrx_kbox::BlockSync{});
    lrx_kbox::axis_pass<NX, NY, NZ, TR, 0, fft_direction::inverse, 1>(
        bank, lrx_tid_in_phase(salt), LRX_NT, lrx_kbox::BlockSync{});
#endif
    {
        // Fused X-inv + MidV + X-fwd in registers: li-fastest gives unit-stride coalesced V[x,y,k]
        // reads (V is k-minor) and 0-conflict BANK_XOR when NY*NZ is a multiple of 8 (4x4x4, 8x8x1).
        // Zero MidV sched barriers so LLVM bursts all NX V loads in parallel with line_fft<NX>.
#pragma unroll 1
        for (int l = lrx_tid_in_phase(salt); l < TR * n; l += LRX_NT) {
            int j, li;
            if constexpr (kLiFast) {
                li = l % n;
                j = l / n;
            } else {
                lrx_kbox::line_of<TR>(l, n, j, li);
            }
            const int xi = j / YB, yi = j - xi * YB;
            const bool valid_xy = (xi < xlim && yi < ylim);
            lrx_c2 v[NX];
            if constexpr (BANK_XOR) {
                const int sw = j & 7;
                lrx_c2* bj = bank + j * RS;
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v[kx] = bj[(kx * n + li) ^ sw];
                if constexpr (NX > 1) {
                    lrx_kbox::line_fft<NX, 0, fft_direction::inverse>(v, 1);
                }
#if LRX_VREAL
                if constexpr (kPrefetchV) {
                    if (valid_xy) {
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_vmul(v[kx], v_pref[kx]);
                    } else {
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_c2{0.0, 0.0};
                    }
                } else
#endif
                {
                    if (valid_xy) {
                        const lrx_v_t* vj = vb + ((long long)xi * g.my + yi) * NK + li;
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_vmul(v[kx], vj[kx * n]);
                    } else {
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_c2{0.0, 0.0};
                    }
                }
                if constexpr (NX > 1) {
                    lrx_kbox::line_fft<NX, 0, fft_direction::forward>(v, 1);
                }
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) bj[(kx * n + li) ^ sw] = v[kx];
            } else {
                lrx_c2* p = bank + j * RS + GK::plane_at(li);
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * GK::ZP];
                if constexpr (NX > 1) {
                    lrx_kbox::line_fft<NX, 0, fft_direction::inverse>(v, 1);
                }
#if LRX_VREAL
                if constexpr (kPrefetchV) {
                    if (valid_xy) {
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_vmul(v[kx], v_pref[kx]);
                    } else {
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_c2{0.0, 0.0};
                    }
                } else
#endif
                {
                    if (valid_xy) {
                        const lrx_v_t* vj = vb + ((long long)xi * g.my + yi) * NK + li;
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_vmul(v[kx], vj[kx * n]);
                    } else {
#pragma unroll
                        for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_c2{0.0, 0.0};
                    }
                }
                if constexpr (NX > 1) {
                    lrx_kbox::line_fft<NX, 0, fft_direction::forward>(v, 1);
                }
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) p[kx * NY * GK::ZP] = v[kx];
            }
        }
        __syncthreads();
    }
    before_fwd();
#if LRX_BANK_XOR
    axis_pass_xor<NX, NY, NZ, TR, fft_direction::forward, 1>(bank, salt);
    axis_pass_xor<NX, NY, NZ, TR, fft_direction::forward, 2>(bank, salt);
#else
    lrx_kbox::axis_pass<NX, NY, NZ, TR, 0, fft_direction::forward, 1>(
        bank, lrx_tid_in_phase(salt), LRX_NT, lrx_kbox::BlockSync{});
    lrx_kbox::axis_pass<NX, NY, NZ, TR, 0, fft_direction::forward, 2>(
        bank, lrx_tid_in_phase(salt), LRX_NT, lrx_kbox::BlockSync{});
#endif
#elif LRX_REGMODE == 1
    before_fwd();
    for (int j = lrx_tid_in_phase(salt); j < TR; j += LRX_NT) {
        const int xi = j / YB, yi = j - xi * YB;
        lrx_c2 v[NK];
#pragma unroll
        for (int k = 0; k < NK; ++k) v[k] = bank[j * RS + k];
        if constexpr (NZ > 1) {
#pragma unroll
            for (int m = 0; m < NX * NY; ++m)
                lrx_kbox::line_fft<NZ, 0, fft_direction::inverse>(v + m * NZ, 1);
        }
        if constexpr (NY > 1) {
#pragma unroll
            for (int ix = 0; ix < NX; ++ix)
#pragma unroll
                for (int iz = 0; iz < NZ; ++iz)
                    lrx_kbox::line_fft<NY, 0, fft_direction::inverse>(v + ix * NY * NZ + iz, NZ);
        }
        if constexpr (NX > 1) {
#pragma unroll
            for (int m = 0; m < NY * NZ; ++m)
                lrx_kbox::line_fft<NX, 0, fft_direction::inverse>(v + m, NY * NZ);
        }
        if (xi < xlim && yi < ylim) {
            const lrx_v_t* vj = vb + ((long long)xi * g.my + yi) * NK;
#pragma unroll
            for (int k = 0; k < NK; ++k) v[k] = lrx_vmul(v[k], vj[k]);
        } else {
#pragma unroll
            for (int k = 0; k < NK; ++k) v[k] = lrx_c2{0.0, 0.0};
        }
        if constexpr (NX > 1) {
#pragma unroll
            for (int m = 0; m < NY * NZ; ++m)
                lrx_kbox::line_fft<NX, 0, fft_direction::forward>(v + m, NY * NZ);
        }
        if constexpr (NY > 1) {
#pragma unroll
            for (int ix = 0; ix < NX; ++ix)
#pragma unroll
                for (int iz = 0; iz < NZ; ++iz)
                    lrx_kbox::line_fft<NY, 0, fft_direction::forward>(v + ix * NY * NZ + iz, NZ);
        }
        if constexpr (NZ > 1) {
#pragma unroll
            for (int m = 0; m < NX * NY; ++m)
                lrx_kbox::line_fft<NZ, 0, fft_direction::forward>(v + m * NZ, 1);
        }
#pragma unroll
        for (int k = 0; k < NK; ++k) bank[j * RS + k] = v[k];
    }
    __syncthreads();
#else  // LRX_REGMODE == 2
    before_fwd();
    constexpr auto bm_mid = WFFT::bm_mid_ct();
    const int tid_r2 = lrx_tid_in_phase(salt);
    const int wave = tid_r2 >> 6;
    const int lane = tid_r2 & 63;
    const int sl = lane & (WFFT::S_LANE - 1);
    const int box_in_wave = lane >> WFFT::LOG_S;
    const int lk_mid = WFFT::lane_k(bm_mid, sl);
    constexpr int N_ITERS = (TR + NW * WFFT::BPW - 1) / (NW * WFFT::BPW);
#pragma unroll 1
    for (int iter = 0; iter < N_ITERS; ++iter) {
        const int j = (iter * NW + wave) * WFFT::BPW + box_in_wave;
        if (j < TR) {
            const int xi = j / YB, yi = j - xi * YB;
            const int sl_sw = BANK_XOR ? (sl ^ (j & 7)) : sl;
            lrx_c2* bj = bank + j * RS + sl_sw;
            lrx_c2 r[WFFT::E_REG];
#pragma unroll
            for (int e = 0; e < WFFT::E_REG; ++e) r[e] = bj[e * WFFT::S_LANE];
            WFFT::fft_inv(r, lane, sl);
            if (xi < xlim && yi < ylim) {
                const lrx_v_t* vj = vb + ((long long)xi * g.my + yi) * NK;
#pragma unroll
                for (int e = 0; e < WFFT::E_REG; ++e)
                    r[e] = lrx_vmul(r[e], vj[lk_mid | WFFT::reg_k(bm_mid, e)]);
            } else {
#pragma unroll
                for (int e = 0; e < WFFT::E_REG; ++e) r[e] = lrx_c2{0.0, 0.0};
            }
            WFFT::fft_fwd(r, lane, sl);
#pragma unroll
            for (int e = 0; e < WFFT::E_REG; ++e) bj[e * WFFT::S_LANE] = r[e];
        }
    }
    __syncthreads();
#endif
}

#if !LRX_DECODE
extern "C" __global__ void LRX_LAUNCH_BOUNDS lrx_kconv_outer(
    const lrx_c2* __restrict__ L, const lrx_c2* __restrict__ R, const lrx_v_t* __restrict__ V,
    lrx_c2* __restrict__ U, OuterGeo g) {
    extern __shared__ lrx_c2 bank[];
    const int pairs = g.na * g.nxb;
    const long long ucols = (long long)g.na * g.mx * g.nb * g.my;
    for (unsigned int uit = blockIdx.x; uit < (unsigned int)g.items; uit += gridDim.x) {
        const int it = (int)uit;
        const int grp = it % g.ngrp, yb_ = it / g.ngrp;
        const int b = yb_ % g.nb, y0 = (yb_ / g.nb) * YB;
        const int ylim = min(YB, g.my - y0);
        const int p0 = grp * g.per, p1 = p0 + min(pairs - p0, g.per);
        for (int p = p0; p < p1; ++p) {
            const int a = p % g.na, x0 = (p / g.na) * XB;
            const int xlim = min(XB, g.mx - x0);
            conv_pair(bank, L, R, V, g, a, b, x0, y0, xlim, ylim, p);
            // Store: mode 2's RowStore (v * scale), U k-leading (nk, na, mx, nb, my), y fastest.
            lrx_c2* ub = U + (((long long)a * g.mx + x0) * g.nb + b) * g.my + y0;
            for (int i = lrx_tid_in_phase(p); i < TR * NK; i += LRX_NT) {
                const int j = i % TR, k = i / TR, xi = j / YB, yi = j - xi * YB;
                if (xi < xlim && yi < ylim) {
                    const lrx_c2 v = bank[bank_idx(j, bank_k(k))];
                    ub[k * ucols + (long long)xi * g.nb * g.my + yi] = lrx_c2{v.x * g.scale, v.y * g.scale};
                }
            }
            __syncthreads();
        }
    }
}
#else

constexpr int NC = LRX_NC;

#if LRX_DECODE_MFMA
#if !defined(__AMDGCN__)
#error "LRX_DECODE_MFMA is the AMDGPU matrix-core path (hipRTC on gfx90a / gfx94x / gfx950 only)"
#endif
typedef double lrx_d4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ lrx_d4 lrx_mfma(double a, double b, lrx_d4 c) {
    return __builtin_amdgcn_mfma_f64_16x16x4f64(a, b, c, 0, 0, 0);
}
constexpr int KW = (NK + NW - 1) / NW;
constexpr int MB_CHUNK = LRX_MB_CHUNK;
constexpr int NC_CHUNK = LRX_NC_CHUNK;
constexpr long long SLOT = (long long)NK * NC_CHUNK * YB;
static_assert(XB % 4 == 0, "MFMA decode requires XB a multiple of 4");
static_assert(YB <= 16, "MFMA decode tile YB must be <= 16");

// Pc (nk, nc, na, mx) -> A ([bt,] nk, nc, nb, my); slots (bt, combos, NK, NC_CHUNK, YB);
// count (bt, n_cblk * items) zeroed.  Zero static LDS: `last` reuses bank[0] once bank is dead.
extern "C" __global__ void LRX_LAUNCH_BOUNDS lrx_kconv_outer_decode(
    const lrx_c2* __restrict__ L, const lrx_c2* __restrict__ R, const lrx_v_t* __restrict__ V,
    const lrx_c2* __restrict__ Pc, lrx_c2* __restrict__ A, lrx_c2* __restrict__ slots, int* __restrict__ count,
    OuterGeo g) {
    extern __shared__ lrx_c2 bank[];
    const int nb = g.nb, na = g.na;
    const int bt = g.bt, t_groups = g.t_groups, n_cblk = g.n_cblk;
    const int nt_cb = nb * n_cblk * t_groups;
    const int per_ph = g.nyb * nt_cb;
    const int pairs = na * g.nxb;

    for (unsigned int ublk = blockIdx.x; ublk < (unsigned int)g.work; ublk += gridDim.x) {
        const int blk = (int)ublk;
        const int ph = blk / per_ph;
        const int rem = blk - ph * per_ph;
        const int yb = rem / nt_cb;
        const int rem2 = rem - yb * nt_cb;
        const int b = rem2 / (n_cblk * t_groups);
        const int rem3 = rem2 - b * (n_cblk * t_groups);
        const int c_blk = rem3 / t_groups;
        const int t_grp = rem3 - c_blk * t_groups;
        const int y0 = yb * YB;
        const int ylim = min(YB, g.my - y0);
        const int c_base = c_blk * NC_CHUNK;
        const int t_beg = (int)(((long long)t_grp * bt) / t_groups);
        const int t_end = (int)(((long long)(t_grp + 1) * bt) / t_groups);
        const int p0 = ph * g.per, p1 = p0 + min(pairs - p0, g.per);

        for (int t = t_beg; t < t_end; ++t) {
            const lrx_c2* Lt = L + (long long)t * g.l_stride;
            const lrx_c2* Rt = R + (long long)t * g.r_stride;
            lrx_d4 acc_re[KW][MB_CHUNK], acc_im[KW][MB_CHUNK];
#pragma unroll
            for (int kk = 0; kk < KW; ++kk)
#pragma unroll
                for (int mb = 0; mb < MB_CHUNK; ++mb) {
                    acc_re[kk][mb] = lrx_d4{0.0, 0.0, 0.0, 0.0};
                    acc_im[kk][mb] = lrx_d4{0.0, 0.0, 0.0, 0.0};
                }
            for (int p = p0; p < p1; ++p) {
                const int a = p % na, x0 = (p / na) * XB;
                const int xlim = min(XB, g.mx - x0);
                // Software-prefetch kk=0, mb=0, xs=0 Pc load before Y-fwd/Z-fwd (zero divergent
                // VGPRs captured across load_t/Z-inv/Y-inv/MidV; overlaps ~400-cycle Pc latency).
                lrx_c2 pv_coal_cur{0.0, 0.0};
                auto prefetch_pc0 = [&]() {
                    const int tid_p = lrx_tid_in_phase(p);
                    const int wave_p = tid_p >> 6;
                    const int lane_p = tid_p & 63;
                    const int lc_p = lane_p >> 2;
                    const int lx_p = lane_p & 3;
                    const int c0_p = c_base + lc_p;
                    if (wave_p < NK && c0_p < NC && lx_p < xlim) {
#if LRX_SADDR32
                        const unsigned int pc_c_u = (unsigned int)na * (unsigned int)g.mx;
                        const unsigned int pc_k_u = (unsigned int)NC * pc_c_u;
                        const unsigned int elem0 =
                            (unsigned int)wave_p * pc_k_u +
                            ((unsigned int)c0_p * (unsigned int)na + (unsigned int)a) * (unsigned int)g.mx +
                            (unsigned int)(x0 + lx_p);
                        pv_coal_cur = lrx_ld_c2_b32(Pc, elem0 << 4);
#else
                        const long long pc_c = (long long)na * g.mx;
                        const long long pc_k = (long long)NC * pc_c;
                        pv_coal_cur = Pc[(long long)wave_p * pc_k +
                                         ((long long)c0_p * na + a) * g.mx + x0 + lx_p];
#endif
                    }
                };
                conv_pair(bank, Lt, Rt, V, g, a, b, x0, y0, xlim, ylim, p, prefetch_pc0);
                // Decode: A[k, c, y] += sum_x conj(Pc[k, c, a, x0 + x]) * U[k, x, y] on MFMA.
                // Coalesced Pc loads: Pc(k, c, a, mx) has mx innermost, so 4 adjacent lanes
                // (lc = lane >> 2, lx = lane & 3) fetch 4 contiguous x elements (64 B = 1 full
                // cache line per c_row), then permute 1-to-1 within the wavefront to MFMA's
                // (arow, lk) via pc_src_lane = (arow << 2) | lk.
                // All 4 lrx_mfma calls execute UNCONDITIONALLY (uv and pv_coal_cur are 0 when
                // k >= NK; epilogue guards k < NK) so zero inner-diamond SSA PHIs interrupt
                // LLVM GCNRewriteMFMAForm's AGPR (a0..a127) allocation.
                const int tid_d = lrx_tid_in_phase(p);
                const int wave = tid_d >> 6;
                const int lane = tid_d & 63;
                const int li = lane & 15;
                const int lk = lane >> 4;
                const int arow = ((li & 3) << 2) | (li >> 2);
                const int lc = lane >> 2;
                const int lx = lane & 3;
                const int pc_src_lane = (arow << 2) | lk;
                constexpr bool kFullK = (NK % NW == 0);
                constexpr bool kFullC = (NC % (MB_CHUNK * 16) == 0);
#if LRX_SADDR32
                const unsigned int pc_c_stride_u = (unsigned int)na * (unsigned int)g.mx;
                const unsigned int pc_k_stride_u = (unsigned int)NC * pc_c_stride_u;
                const unsigned int pc_k_step_byte = ((unsigned int)NW * pc_k_stride_u) << 4;
#else
                const long long pc_c_stride = (long long)na * g.mx;
                const long long pc_k_stride = (long long)NC * pc_c_stride;
#endif
                if constexpr (MB_CHUNK == 1 && XB == 4) {
                    const int c_load = c_base + lc;
                    const bool p_load_ok = (kFullC || c_load < NC) && (lx < xlim);
                    const bool u_ok = (lk < xlim && li < ylim);
                    const int j_u = lk * YB + li;
                    (void)p_load_ok;
#if LRX_SADDR32
                    unsigned int pc_byte =
                        (((unsigned int)wave * pc_k_stride_u +
                          ((unsigned int)c_load * (unsigned int)na + (unsigned int)a) * (unsigned int)g.mx +
                          (unsigned int)(x0 + lx)) << 4) + pc_k_step_byte;
                    (void)pc_byte;
#else
                    const long long pc_off_coal = ((long long)c_load * na + a) * g.mx + x0 + lx;
                    (void)pc_off_coal;
#endif
#pragma unroll
                    for (int kk = 0; kk < KW; ++kk) {
                        const int k = wave + kk * NW;
                        const bool k_ok = kFullK || (kk + 1 < KW) || (k < NK);
                        const lrx_c2 uv = (k_ok && u_ok) ? bank[bank_idx(j_u, bank_k(k))] : lrx_c2{0.0, 0.0};
                        lrx_c2 pv_coal_nxt{0.0, 0.0};
                        if constexpr (KW > 1) {
                            if (kk + 1 < KW) {
                                const int kn = k + NW;
                                const bool kn_ok = kFullK || (kk + 2 < KW) || (kn < NK);
                                if (p_load_ok && kn_ok) {
#if LRX_SADDR32
                                    pv_coal_nxt = lrx_ld_c2_b32(Pc, pc_byte);
#else
                                    pv_coal_nxt = Pc[(long long)kn * pc_k_stride + pc_off_coal];
#endif
                                }
#if LRX_SADDR32
                                pc_byte += pc_k_step_byte;
#endif
                            }
                        }
                        const lrx_c2 pv_cur{
                            __shfl(pv_coal_cur.x, pc_src_lane, 64),
                            __shfl(pv_coal_cur.y, pc_src_lane, 64)};
                        acc_re[kk][0] = lrx_mfma( pv_cur.x, uv.x, acc_re[kk][0]);
                        acc_im[kk][0] = lrx_mfma( pv_cur.x, uv.y, acc_im[kk][0]);
                        acc_re[kk][0] = lrx_mfma( pv_cur.y, uv.y, acc_re[kk][0]);
                        acc_im[kk][0] = lrx_mfma(-pv_cur.y, uv.x, acc_im[kk][0]);
                        if constexpr (KW > 1) {
                            if (kk + 1 < KW) pv_coal_cur = pv_coal_nxt;
                        }
                        lrx_sched_barrier();
                    }
                } else {
#pragma unroll
                    for (int xs = 0; xs < XB; xs += 4) {
                        const int xi = xs + lk;
                        const int x_load = xs + lx;
                        const bool x_load_ok = (x_load < xlim);
                        const bool u_ok = (xi < xlim && li < ylim);
                        const int j_u = xi * YB + li;
                        const int c0 = c_base + lc;
#if LRX_SADDR32
                        const unsigned int pc_ax_off =
                            (unsigned int)a * (unsigned int)g.mx + (unsigned int)(x0 + x_load);
                        const unsigned int pc_c16_byte = (16u * pc_c_stride_u) << 4;
                        unsigned int pc_k_base_byte =
                            ((unsigned int)wave * pc_k_stride_u + (unsigned int)c0 * pc_c_stride_u + pc_ax_off) << 4;
                        if (xs > 0) {
                            pv_coal_cur = (wave < NK && x_load_ok && (kFullC || c0 < NC))
                                ? lrx_ld_c2_b32(Pc, pc_k_base_byte)
                                : lrx_c2{0.0, 0.0};
                        }
#else
                        const long long pc_ax_off = (long long)a * g.mx + x0 + x_load;
                        if (xs > 0) {
                            pv_coal_cur = (wave < NK && x_load_ok && (kFullC || c0 < NC))
                                ? Pc[(long long)wave * pc_k_stride + (long long)c0 * pc_c_stride + pc_ax_off]
                                : lrx_c2{0.0, 0.0};
                        }
#endif
#pragma unroll
                        for (int kk = 0; kk < KW; ++kk) {
                            const int k = wave + kk * NW;
                            const bool k_ok = kFullK || (kk + 1 < KW) || (k < NK);
                            const lrx_c2 uv = (k_ok && u_ok) ? bank[bank_idx(j_u, bank_k(k))] : lrx_c2{0.0, 0.0};
#pragma unroll
                            for (int mb = 0; mb < MB_CHUNK; ++mb) {
                                lrx_c2 pv_coal_nxt{0.0, 0.0};
                                if (mb + 1 < MB_CHUNK) {
                                    const int c_nxt = c_base + (mb + 1) * 16 + lc;
                                    if (k_ok && x_load_ok && (kFullC || c_nxt < NC)) {
#if LRX_SADDR32
                                        pv_coal_nxt = lrx_ld_c2_b32(Pc, pc_k_base_byte + (unsigned int)(mb + 1) * pc_c16_byte);
#else
                                        pv_coal_nxt = Pc[(long long)k * pc_k_stride +
                                                         (long long)c_nxt * pc_c_stride + pc_ax_off];
#endif
                                    }
                                } else if (kk + 1 < KW) {
                                    const int k_nxt = k + NW;
                                    const bool kn_ok = kFullK || (kk + 2 < KW) || (k_nxt < NK);
                                    if (kn_ok && x_load_ok && (kFullC || c0 < NC)) {
#if LRX_SADDR32
                                        pv_coal_nxt = lrx_ld_c2_b32(Pc, pc_k_base_byte + pc_k_step_byte);
#else
                                        pv_coal_nxt = Pc[(long long)k_nxt * pc_k_stride +
                                                         (long long)c0 * pc_c_stride + pc_ax_off];
#endif
                                    }
                                }
                                const lrx_c2 pv{
                                    __shfl(pv_coal_cur.x, pc_src_lane, 64),
                                    __shfl(pv_coal_cur.y, pc_src_lane, 64)};
                                acc_re[kk][mb] = lrx_mfma( pv.x, uv.x, acc_re[kk][mb]);
                                acc_im[kk][mb] = lrx_mfma( pv.x, uv.y, acc_im[kk][mb]);
                                acc_re[kk][mb] = lrx_mfma( pv.y, uv.y, acc_re[kk][mb]);
                                acc_im[kk][mb] = lrx_mfma(-pv.y, uv.x, acc_im[kk][mb]);
                                if (mb + 1 < MB_CHUNK || kk + 1 < KW) pv_coal_cur = pv_coal_nxt;
                                lrx_sched_barrier();
                            }
#if LRX_SADDR32
                            pc_k_base_byte += pc_k_step_byte;
#endif
                        }
                    }
                }
                __syncthreads();                                       // bank reloaded on next pair
            }
            // Epilogue (deferred past `for (p)` to save ~16 SGPRs across inner convolution/decode):
            // hoist `if (ngrp == 1)` out of kk/mb/r via unified base/strides so LLVM emits 1 store
            // path instead of 32 diamond blocks, reading 1 AGPR accumulator at a time.
            const int items = g.items, ngrp = g.ngrp;
            const int citems = n_cblk * items;
            const int it = yb * nb + b;
            const int cid = c_blk * items + it;
            const int cb = ph * citems + cid;
            lrx_c2* At = A + (long long)t * g.a_stride;
            const int wave_e = static_cast<int>(threadIdx.x >> 6);
            const int lane_e = static_cast<int>(threadIdx.x & 63);
            const int li_e = lane_e & 15;
            const int lk_e = lane_e >> 4;
            const unsigned long long t_off = (unsigned long long)t * (unsigned long long)g.combos;
            lrx_c2* sb = (ngrp > 1) ? (slots + (t_off + (unsigned long long)cb) * SLOT) : nullptr;
            lrx_c2* const dst_base = (ngrp == 1)
                ? (At + (((long long)c_base * nb + b) * g.my + y0 + li_e))
                : (sb + li_e);
            const long long dst_k_stride = (ngrp == 1)
                ? ((long long)NC * nb * g.my)
                : ((long long)NC_CHUNK * YB);
            const long long dst_c_stride = (ngrp == 1)
                ? ((long long)nb * g.my)
                : (long long)YB;
            const bool y_ok = (ngrp == 1) ? (li_e < ylim) : (li_e < YB);
            if (y_ok) {
#pragma unroll
                for (int kk = 0; kk < KW; ++kk) {
                    const int k = wave_e + kk * NW;
                    if (k < NK) {
                        lrx_c2* const dst_k = dst_base + (long long)k * dst_k_stride;
#pragma unroll
                        for (int mb = 0; mb < MB_CHUNK; ++mb) {
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int c_loc = mb * 16 + 4 * lk_e + r;
                                if (c_base + c_loc < NC) {
                                    dst_k[(long long)c_loc * dst_c_stride] =
                                        lrx_c2{acc_re[kk][mb][r] * g.scale, acc_im[kk][mb][r] * g.scale};
                                }
                            }
                            lrx_sched_barrier();
                        }
                    }
                }
            }
            if (ngrp == 1) {
                __syncthreads();
                continue;
            }
            __threadfence();
            __syncthreads();
            int* last_smem = reinterpret_cast<int*>(bank);             // bank is dead; 0 static LDS
            if (threadIdx.x == 0)
                last_smem[0] = (atomicAdd(count + (long long)t * citems + cid, 1) == ngrp - 1) ? 1 : 0;
            __syncthreads();
            if (last_smem[0]) {
                __threadfence();
                for (long long i = threadIdx.x; i < SLOT; i += blockDim.x) {
                    const int yi = (int)(i % YB);
                    const int c_loc = (int)((i / YB) % NC_CHUNK);
                    const int k = (int)(i / ((long long)YB * NC_CHUNK));
                    const int c = c_base + c_loc;
                    if (yi < ylim && c < NC) {
                        const volatile lrx_c2* s0 = slots + (t_off + (unsigned long long)cid) * SLOT + i;
                        double sx = s0->x, sy = s0->y;
                        for (int q = 1; q < ngrp; ++q) {
                            const volatile lrx_c2* sq =
                                slots + (t_off + (unsigned long long)q * citems + cid) * SLOT + i;
                            sx += sq->x; sy += sq->y;
                        }
                        At[(((long long)k * NC + c) * nb + b) * g.my + y0 + yi] = lrx_c2{sx, sy};
                    }
                }
            }
            __syncthreads();
        }
    }
}

#else  // !LRX_DECODE_MFMA: full-occupancy (k, c, yi) coalesced scalar decode

constexpr int E_KCY = LRX_E_KC;
constexpr long long SLOT = (long long)NK * NC * YB;

extern "C" __global__ void LRX_LAUNCH_BOUNDS lrx_kconv_outer_decode(
    const lrx_c2* __restrict__ L, const lrx_c2* __restrict__ R, const lrx_v_t* __restrict__ V,
    const lrx_c2* __restrict__ Pc, lrx_c2* __restrict__ A, lrx_c2* __restrict__ slots, int* __restrict__ count,
    OuterGeo g) {
    extern __shared__ lrx_c2 bank[];
    const int nb = g.nb, na = g.na;
    const int bt = g.bt, t_groups = g.t_groups;
    const int nt_b = nb * t_groups;
    const int per_ph = g.nyb * nt_b;
    const int pairs = na * g.nxb;
    constexpr bool kCoalescePc = (XB <= YB) && (YB <= 64) && ((YB & (YB - 1)) == 0);

    for (unsigned int ublk = blockIdx.x; ublk < (unsigned int)g.work; ublk += gridDim.x) {
        const int blk = (int)ublk;
        const int ph = blk / per_ph;
        const int rem = blk - ph * per_ph;
        const int yb = rem / nt_b;
        const int rem2 = rem - yb * nt_b;
        const int b = rem2 / t_groups;
        const int t_grp = rem2 - b * t_groups;
        const int y0 = yb * YB;
        const int ylim = min(YB, g.my - y0);
        const int t_beg = (int)(((long long)t_grp * bt) / t_groups);
        const int t_end = (int)(((long long)(t_grp + 1) * bt) / t_groups);
        const int p0 = ph * g.per, p1 = p0 + min(pairs - p0, g.per);

        for (int t = t_beg; t < t_end; ++t) {
            const lrx_c2* Lt = L + (long long)t * g.l_stride;
            const lrx_c2* Rt = R + (long long)t * g.r_stride;
            lrx_c2 acc[E_KCY];
#pragma unroll
            for (int e = 0; e < E_KCY; ++e) acc[e] = lrx_c2{0.0, 0.0};
            for (int p = p0; p < p1; ++p) {
                const int a = p % na, x0 = (p / na) * XB;
                const int xlim = min(XB, g.mx - x0);
                conv_pair(bank, Lt, Rt, V, g, a, b, x0, y0, xlim, ylim, p);
                // Full-occupancy (k, c, yi) decode: maps NK * NC * YB items across all LRX_NT
                // threads (100% active on 5x5x1 nc=4..8!).  Adjacent YB lanes share (k, c),
                // issue one unit-stride coalesced load of Pc[k, c, a, x0..x0+xlim-1], and
                // broadcast across all YB lanes via __shfl (0 redundant Pc loads, 0 conflicts).
                const int tid_d = lrx_tid_in_phase(p);
                const int base_lane = (tid_d & 63) & ~(YB - 1);
#pragma unroll
                for (int e = 0; e < E_KCY; ++e) {
                    const int idx = tid_d + e * LRX_NT;
                    const int kc = idx / YB;
                    const int yi = idx - kc * YB;
                    const bool valid_kc = (kc < NK * NC);
                    if constexpr (kCoalescePc) {
                        const int c = valid_kc ? (kc % NC) : 0;
                        const int k = valid_kc ? (kc / NC) : 0;
                        const int bk = valid_kc ? bank_k(k) : 0;
#if LRX_SADDR32
                        const unsigned int pc_off =
                            (((unsigned int)k * (unsigned int)NC + (unsigned int)c) * (unsigned int)na +
                             (unsigned int)a) * (unsigned int)g.mx + (unsigned int)(x0 + yi);
                        const lrx_c2 pc_mine = (valid_kc && yi < xlim) ? lrx_ld_c2_b32(Pc, pc_off << 4) : lrx_c2{0.0, 0.0};
#else
                        const lrx_c2* pp = Pc + (((long long)k * NC + c) * na + a) * g.mx + x0;
                        const lrx_c2 pc_mine = (valid_kc && yi < xlim) ? pp[yi] : lrx_c2{0.0, 0.0};
#endif
                        if (xlim == XB) {
#pragma unroll
                            for (int xi = 0; xi < XB; ++xi) {
                                const double px = __shfl(pc_mine.x, base_lane + xi, 64);
                                const double py = __shfl(pc_mine.y, base_lane + xi, 64);
                                if (valid_kc && yi < ylim) {
                                    const lrx_c2 uv = bank[bank_idx(xi * YB + yi, bk)];
                                    acc[e].x = fma(px, uv.x, acc[e].x);
                                    acc[e].x = fma(py, uv.y, acc[e].x);
                                    acc[e].y = fma(px, uv.y, acc[e].y);
                                    acc[e].y = fma(-py, uv.x, acc[e].y);
                                }
                            }
                        } else {
                            for (int xi = 0; xi < xlim; ++xi) {
                                const double px = __shfl(pc_mine.x, base_lane + xi, 64);
                                const double py = __shfl(pc_mine.y, base_lane + xi, 64);
                                if (valid_kc && yi < ylim) {
                                    const lrx_c2 uv = bank[bank_idx(xi * YB + yi, bk)];
                                    acc[e].x = fma(px, uv.x, acc[e].x);
                                    acc[e].x = fma(py, uv.y, acc[e].x);
                                    acc[e].y = fma(px, uv.y, acc[e].y);
                                    acc[e].y = fma(-py, uv.x, acc[e].y);
                                }
                            }
                        }
                    } else {
                        (void)base_lane;
                        if (valid_kc && yi < ylim) {
                            const int c = kc % NC, k = kc / NC;
                            const int bk = bank_k(k);
                            const lrx_c2* pp = Pc + (((long long)k * NC + c) * na + a) * g.mx + x0;
                            for (int xi = 0; xi < xlim; ++xi) {
                                const lrx_c2 pv = pp[xi];
                                const lrx_c2 uv = bank[bank_idx(xi * YB + yi, bk)];
                                acc[e].x = fma(pv.x, uv.x, acc[e].x);
                                acc[e].x = fma(pv.y, uv.y, acc[e].x);
                                acc[e].y = fma(pv.x, uv.y, acc[e].y);
                                acc[e].y = fma(-pv.y, uv.x, acc[e].y);
                            }
                        }
                    }
                }
                __syncthreads();
            }
            const int items = g.items, ngrp = g.ngrp;
            const int it = yb * nb + b;
            const int cb = ph * items + it;
            lrx_c2* At = A + (long long)t * g.a_stride;
            const unsigned long long t_off = (unsigned long long)t * (unsigned long long)g.combos;
            lrx_c2* sb = (ngrp > 1) ? (slots + (t_off + (unsigned long long)cb) * SLOT) : nullptr;
#pragma unroll
            for (int e = 0; e < E_KCY; ++e) {
                const int idx = static_cast<int>(threadIdx.x) + e * LRX_NT;
                if (idx < NK * NC * YB) {
                    const int yi = idx % YB, kc = idx / YB, c = kc % NC, k = kc / NC;
                    const lrx_c2 w{acc[e].x * g.scale, acc[e].y * g.scale};
                    if (ngrp == 1) {
                        if (yi < ylim) At[(((long long)k * NC + c) * nb + b) * g.my + y0 + yi] = w;
                    } else {
                        sb[idx] = w;
                    }
                }
            }
            if (ngrp == 1) {
                __syncthreads();
                continue;
            }
            __threadfence();
            __syncthreads();
            int* last_smem = reinterpret_cast<int*>(bank);             // bank is dead; 0 static LDS
            if (threadIdx.x == 0)
                last_smem[0] = (atomicAdd(count + (long long)t * items + it, 1) == ngrp - 1) ? 1 : 0;
            __syncthreads();
            if (last_smem[0]) {
                __threadfence();
                for (long long i = threadIdx.x; i < SLOT; i += blockDim.x) {
                    const int yi = (int)(i % YB);
                    const int c = (int)((i / YB) % NC);
                    const int k = (int)(i / ((long long)YB * NC));
                    if (yi < ylim) {
                        const volatile lrx_c2* s0 = slots + (t_off + (unsigned long long)it) * SLOT + i;
                        double sx = s0->x, sy = s0->y;
                        for (int q = 1; q < ngrp; ++q) {
                            const volatile lrx_c2* sq =
                                slots + (t_off + (unsigned long long)q * items + it) * SLOT + i;
                            sx += sq->x; sy += sq->y;
                        }
                        At[(((long long)k * NC + c) * nb + b) * g.my + y0 + yi] = lrx_c2{sx, sy};
                    }
                }
            }
            __syncthreads();
        }
    }
}
#endif  // LRX_DECODE_MFMA
#endif  // !LRX_DECODE
