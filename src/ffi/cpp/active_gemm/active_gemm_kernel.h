// active_gemm_kernel.h -- the device-bounds active-range local GEMM, compiled at run time by
// the leg's RTC (common/rtc_build.h: hipRTC on ROCM, NVRTC on CUDA).  No include, no vendor
// spelling: the same text builds on both legs.
//
//   C[q] = alpha * A[q][:, lo:hi] diag(w[q][lo:hi]) B[q][lo:hi, :] + beta * C[q]
//
// A (nq, m, K), B (nq, K, n), C (nq, m, n) and w (nq, K) are row-major; bounds is int32
// (nb, 2), nb = 1 (one pair for every row, bstride 0) or nq (bstride 2).  The bounds are read
// HERE, on the device, by every block: no host read, no stream sync and no device control
// flow in the caller.  A block's K loop runs over [lo, hi) only, so the FLOPs are those of the
// active width and no inactive column of A, row of B or entry of w is ever loaded (NaN or
// garbage there never enters arithmetic: the masked route's contract without its operand
// copies).  W == nullptr: unweighted.  Invalid bounds (any pair outside 0 <= lo <= hi <= K)
// give an all-NaN C (the guarded arm's contract).  C and C_in may share storage. Each thread
// reads and writes only its own output elements. read_c == 0 skips the C_in read
// (beta 0, or the no-C binding: every row is written, empty intervals as zeros).
//
// Tiling: a TM x TN tile of C per block of LRX_NT = 256 threads (16 x 16, 4 x 4 outputs each:
// rows ty + 16 r, columns tx + 16 c); the interval in TK-deep LDS slabs zero-filled past hi.
// LDS: 2 * TK * (TM + 1) elements = 16.6 KiB at TK 8 (complex128), so three blocks share a
// gfx90a CU's 64 KiB (TK 16, 33.3 KiB, allowed one: Fe W shape 2.7 ms vs rocBLAS 0.8 ms at
// full K); under the CUDA leg's 48 KiB static limit.  Grid (ceil(n/TN), ceil(m/TM), nq).
#ifndef LRX_TM
#define LRX_TM 64
#endif
#ifndef LRX_TN
#define LRX_TN 64
#endif
#ifndef LRX_TK
#define LRX_TK 8
#endif
#define LRX_NT 256
#ifndef LRX_MFMA
#define LRX_MFMA 0
#endif
#ifndef LRX_DMMA
#define LRX_DMMA 0
#endif
#ifndef LRX_DMMA_STAGES
#define LRX_DMMA_STAGES 2
#endif
#ifndef LRX_DMMA_D128_STAGES
#define LRX_DMMA_D128_STAGES 4
#endif

struct alignas(16) lrx_z { double re, im; };

__device__ __forceinline__ double lrx_zero(double) { return 0.0; }
__device__ __forceinline__ lrx_z lrx_zero(lrx_z) { lrx_z z; z.re = 0.0; z.im = 0.0; return z; }
__device__ __forceinline__ double lrx_scalar(double re, double, double) { return re; }
__device__ __forceinline__ lrx_z lrx_scalar(double re, double im, lrx_z) {
    lrx_z z; z.re = re; z.im = im; return z;
}
__device__ __forceinline__ double lrx_mul(double a, double b) { return a * b; }
__device__ __forceinline__ lrx_z lrx_mul(lrx_z a, lrx_z b) {
    lrx_z z; z.re = a.re * b.re - a.im * b.im; z.im = a.re * b.im + a.im * b.re; return z;
}
__device__ __forceinline__ double lrx_add(double a, double b) { return a + b; }
__device__ __forceinline__ lrx_z lrx_add(lrx_z a, lrx_z b) {
    lrx_z z; z.re = a.re + b.re; z.im = a.im + b.im; return z;
}
__device__ __forceinline__ void lrx_mac(double& acc, double a, double b) { acc += a * b; }
__device__ __forceinline__ void lrx_mac(lrx_z& acc, lrx_z a, lrx_z b) {
    acc.re += a.re * b.re; acc.re -= a.im * b.im; acc.im += a.re * b.im; acc.im += a.im * b.re;
}
// conj_b: B is read conjugated on load (the Green / W right operand conj(psi), never formed).
__device__ __forceinline__ double lrx_conj(double v) { return v; }
__device__ __forceinline__ lrx_z lrx_conj(lrx_z v) { v.im = -v.im; return v; }
__device__ __forceinline__ double lrx_qnan() {
    union { long long i; double d; } u; u.i = 0x7ff8000000000000LL; return u.d;
}
__device__ __forceinline__ double lrx_nan(double) { return lrx_qnan(); }
__device__ __forceinline__ lrx_z lrx_nan(lrx_z) { lrx_z z; z.re = lrx_qnan(); z.im = lrx_qnan(); return z; }

// Cooperative bounds validation across threads 0..min(nb, LRX_NT)-1 (the single-pair fast path
// needs no barrier; nb is uniform across the block).  On AMDGCN (hipRTC), HIP's
// __syncthreads_and() silently reserves +256 B of hidden LDS per kernel (pushing 32 KiB MFMA
// kernels to 33,024 B and throttling occupancy 2 -> 1 block/CU).  Reuse the first 4 B of the
// caller's shared tile (lds_ok -> As) for a 0-extra-LDS reduction instead; the third barrier
// ensures every thread reads *lds_ok before the GEMM loop writes As.
__device__ __forceinline__ bool lrx_bounds_valid(
    const int* __restrict__ bounds, int nb, int k, int t, int* lds_ok) {
    if (nb == 1) {
        const int l = bounds[0], h = bounds[1];
        return l >= 0 && l <= h && h <= k;
    }
    bool ok = true;
    for (int p = t; p < nb; p += LRX_NT) {
        const int l = bounds[2 * p], h = bounds[2 * p + 1];
        ok = ok && l >= 0 && l <= h && h <= k;
    }
#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    if (t == 0) *lds_ok = 1;
    __syncthreads();
    if (!ok) atomicExch(lds_ok, 0);
    __syncthreads();
    const bool valid = (*lds_ok != 0);
    __syncthreads();
    return valid;
#else
    (void)lds_ok;
    return __syncthreads_and(ok ? 1 : 0) != 0;
#endif
}

template <typename T, bool CJ>
__device__ __forceinline__ void lrx_active_gemm(
    const T* __restrict__ A, const T* __restrict__ B, const T* __restrict__ W,
    const int* __restrict__ bounds, int bstride, int nb, const T* C_in, T* C, int m, int k, int n,
    double alpha_re, double alpha_im, double beta_re, double beta_im, int read_c) {
    __shared__ T As[LRX_TK][LRX_TM + 1];
    __shared__ T Bs[LRX_TK][LRX_TN + 1];
    const T zero = lrx_zero(T());
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const long long q = blockIdx.z;
    const int row0 = blockIdx.y * LRX_TM, col0 = blockIdx.x * LRX_TN;

    // The all-NaN contract: every pair is checked cooperatively across the block.
    const bool valid = lrx_bounds_valid(bounds, nb, k, t, reinterpret_cast<int*>(&As[0][0]));
    const int lo = valid ? bounds[q * bstride] : 0;
    const int hi = valid ? bounds[q * bstride + 1] : 0;

    T acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = zero;

    const T* Aq = A + q * (long long)m * k;
    const T* Bq = B + q * (long long)k * n;
    const T* Wq = W ? W + q * (long long)k : nullptr;
    for (int k0 = lo; k0 < hi; k0 += LRX_TK) {             // uniform per block
        // A slab (TM rows x TK columns, weighted on load) and B slab (TK rows x TN columns):
        // consecutive threads take consecutive columns (coalesced); past hi or the edge: zero.
        for (int e = t; e < LRX_TM * LRX_TK; e += LRX_NT) {
            const int r = e / LRX_TK, kc = e - r * LRX_TK, i = row0 + r, kk = k0 + kc;
            T v = zero;
            if (i < m && kk < hi) {
                v = Aq[(long long)i * k + kk];
                if (Wq) v = lrx_mul(v, Wq[kk]);
            }
            As[kc][r] = v;
        }
        for (int e = t; e < LRX_TK * LRX_TN; e += LRX_NT) {
            const int kr = e / LRX_TN, jc = e - kr * LRX_TN, jj = col0 + jc, kk = k0 + kr;
            T v = zero;
            if (kk < hi && jj < n) {
                v = Bq[(long long)kk * n + jj];
                if constexpr (CJ) v = lrx_conj(v);
            }
            Bs[kr][jc] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < LRX_TK; ++kk) {
            T a[4], b[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = As[kk][ty + 16 * r];
#pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = Bs[kk][tx + 16 * c];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) lrx_mac(acc[r][c], a[r], b[c]);
        }
        __syncthreads();
    }

    const T alpha = lrx_scalar(alpha_re, alpha_im, T());
    const T beta = lrx_scalar(beta_re, beta_im, T());
    const long long offset = q * (long long)m * n;
    const T* Cinq = C_in + offset;
    T* Cq = C + offset;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = row0 + ty + 16 * r;
        if (i >= m) continue;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int j = col0 + tx + 16 * c;
            if (j >= n) continue;
            const long long o = (long long)i * n + j;
            T v;
            if (!valid) {
                v = lrx_nan(T());
            } else {
                v = lrx_mul(alpha, acc[r][c]);
                if (read_c) v = lrx_add(v, lrx_mul(beta, Cinq[o]));
            }
            Cq[o] = v;
        }
    }
}


// ---------------------------------------------------------------------------------------------
// LRX_MFMA 1 (ROCM leg, gfx90a / gfx94x; the host sets it from the device's target id): the same
// slabs, bounds, validity and epilogue, with the inner product on the FP64 matrix cores.  One
// v_mfma_f64_16x16x4f64 is D(16x16) += A(16x4) B(4x16) for a wavefront: lane l holds
// D[4(l/16)+r][l%16] (r = 0..3), supplies B[l/16][l%16], and supplies A[rho(l%16)][l/16] with
// rho(x) = 4 (x%4) + x/4 in D's row numbering -- MEASURED on MI250X with one-hot operands
// (mfma_probe, wave 8), not the naive A[l%16][l/16].  The block's four wavefronts tile C 2 x 2:
// 32 x 32 each (2 x 2 MFMA tiles, block 64 x 64) or 16 x 16 each (one tile, block 32 x 32).
// complex128 is the exact 4M form, four real MFMAs per tile:
//   Dre += Are Bre + (-Aim) Bim,  Dim += Are Bim + Aim Bre
// (negation is exact, so the rounding is that of the FMA path's four products; no 3M form).
// CUDA (sm_80+): the analogue is DMMA, mma.sync.aligned.m8n8k4.row.col.f64 (LRX_DMMA below).
#if LRX_MFMA
#if !defined(__AMDGCN__)
#error "LRX_MFMA is the AMDGPU matrix-core path (hipRTC on gfx90a / gfx94x only)"
#endif
#if (LRX_TK % 8) != 0 || LRX_NT != 256
#error "the MFMA path is laid out for 256 threads and TK a multiple of 8"
#endif
typedef double lrx_d4 __attribute__((ext_vector_type(4)));
struct alignas(16) lrx_d2 { double x, y; };
__device__ __forceinline__ lrx_d4 lrx_mfma(double a, double b, lrx_d4 c) {
    return __builtin_amdgcn_mfma_f64_16x16x4f64(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ double lrx_mfma_shfl_xor1(double v, int lane) {
#if defined(__clang__) && defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    (void)lane;
    return __shfl_xor(v, 1, 64);
#else
    return __shfl(v, lane ^ 1, 64);
#endif
}
// One k4 step for a wave's NT x NT MFMA tiles into accumulator set kp.  Real: one MFMA per
// tile; complex: four (exact 4M form), issued in four passes over the tiles.  When CJ is true
// (B conjugated on load: B.im -> -B.im), the sign flips fold directly into the MFMA operands
// (Dre += Are Bre + Aim Bim, Dim += Are (-Bim) + Aim Bre), keeping fetch() free of post-load ALU.
template <int NT, int KP, bool CJ>
__device__ __forceinline__ void lrx_mfma_step(lrx_d4 (&cr)[KP][NT][NT], lrx_d4 (&)[KP][NT][NT], int kp,
                                              const double (&a)[NT], const double (&b)[NT]) {
#pragma unroll
    for (int rt = 0; rt < NT; ++rt)
#pragma unroll
        for (int ct = 0; ct < NT; ++ct) cr[kp][rt][ct] = lrx_mfma(a[rt], b[ct], cr[kp][rt][ct]);
}
template <int NT, int KP, bool CJ>
__device__ __forceinline__ void lrx_mfma_step(lrx_d4 (&cr)[KP][NT][NT], lrx_d4 (&ci)[KP][NT][NT], int kp,
                                              const lrx_z (&a)[NT], const lrx_z (&b)[NT]) {
#pragma unroll
    for (int rt = 0; rt < NT; ++rt)
#pragma unroll
        for (int ct = 0; ct < NT; ++ct) cr[kp][rt][ct] = lrx_mfma(a[rt].re, b[ct].re, cr[kp][rt][ct]);
#pragma unroll
    for (int rt = 0; rt < NT; ++rt)
#pragma unroll
        for (int ct = 0; ct < NT; ++ct)
            ci[kp][rt][ct] = lrx_mfma(a[rt].re, CJ ? -b[ct].im : b[ct].im, ci[kp][rt][ct]);
#pragma unroll
    for (int rt = 0; rt < NT; ++rt)
#pragma unroll
        for (int ct = 0; ct < NT; ++ct)
            cr[kp][rt][ct] = lrx_mfma(CJ ? a[rt].im : -a[rt].im, b[ct].im, cr[kp][rt][ct]);
#pragma unroll
    for (int rt = 0; rt < NT; ++rt)
#pragma unroll
        for (int ct = 0; ct < NT; ++ct) ci[kp][rt][ct] = lrx_mfma(a[rt].im, b[ct].re, ci[kp][rt][ct]);
}
__device__ __forceinline__ double lrx_acc(double re, double, double) { return re; }
__device__ __forceinline__ lrx_z lrx_acc(double re, double im, lrx_z) { lrx_z z; z.re = re; z.im = im; return z; }

// Bank-conflict-free XOR swizzle on unpadded LDS rows (32 LDS banks x 4 B = 128 B on CDNA2/CDNA3):
//   complex128 (16 B = 4 banks, 8 elements = 32 banks):
//     A-side: r ^ (((r >> 3) & 1) << 1) ^ (kc & 7)
//       The bit-3 -> bit-1 involution eliminates the 2-way conflict between arow = 0,8 and 4,12 in
//       v_mfma_f64_16x16x4f64's rho(li) across both 8-lane groups (li = 0..7 and 8..15); XORing
//       (kc & 7) eliminates the 8-way conflict on As writes (lanes 0..7 share r, kc = 0..7).
//     B-side: c ^ (kc & 7) (bijection on 8-element blocks -> 0 conflicts on writes and reads).
//   float64 (8 B = 2 banks, 16 elements = 32 banks):
//     A-side / B-side: idx ^ ((kc & 7) << 1) (0 conflicts on 8-lane As writes and 16-lane reads).
template <typename T>
__device__ __forceinline__ int lrx_mfma_swiz_a(int kc, int r) {
    if constexpr (sizeof(T) == 16) return r ^ (((r >> 3) & 1) << 1) ^ (kc & 7);
    else return r ^ ((kc & 7) << 1);
}
template <typename T>
__device__ __forceinline__ int lrx_mfma_swiz_b(int kc, int c) {
    if constexpr (sizeof(T) == 16) return c ^ (kc & 7);
    else return c ^ ((kc & 7) << 1);
}

// WT: the wave tile (64: 4 x 4 MFMA tiles, block 128 x 128 f64; 32: 2 x 2 MFMA tiles, block
// 64 x 64; 16: one MFMA tile, block 32 x 32).
// Double-buffered unpadded XOR-swizzled LDS (32 KiB f64 for 128x128 -> 2 blocks/CU; 32 KiB c128 /
// 16 KiB f64 for 64x64 -> 2 / 4 blocks/CU; 16 KiB c128 / 8 KiB f64 for 32x32 -> 4 blocks/CU on
// gfx90a/gfx94x 64 KiB LDS) with hoisted Wq weighting and a single __syncthreads() per K-slab.
template <typename T, int WT, bool CJ>
__device__ __forceinline__ void lrx_active_gemm_mfma(
    const T* __restrict__ A, const T* __restrict__ B, const T* __restrict__ W,
    const int* __restrict__ bounds, int bstride, int nb, const T* C_in, T* C, int m, int k, int n,
    double alpha_re, double alpha_im, double beta_re, double beta_im, int read_c) {
    constexpr int NT = WT / 16, KP = NT == 1 ? 2 : 1, BM = 2 * WT, BN = 2 * WT;
    static_assert((BM % 16) == 0 && (BN % 16) == 0, "MFMA XOR swizzle tile alignment");
    static_assert((LRX_NT % LRX_TK) == 0, "LRX_NT must be a multiple of LRX_TK for hoisted Wq");
    __shared__ alignas(16) T As[2][LRX_TK][BM];
    __shared__ alignas(16) T Bs[2][LRX_TK][BN];
    const T zero = lrx_zero(T());
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int wr = wave >> 1, wc = wave & 1, li = lane & 15, lk = lane >> 4;
    // The A operand's row for this lane, in D's row numbering (measured on gfx90a, see above).
    const int arow = ((li & 3) << 2) | (li >> 2);
    const long long q = blockIdx.z;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const bool valid = lrx_bounds_valid(bounds, nb, k, t, reinterpret_cast<int*>(&As[0][0][0]));
    const int lo = valid ? bounds[q * bstride] : 0;
    const int hi = valid ? bounds[q * bstride + 1] : 0;
    lrx_d4 cr[KP][NT][NT], ci[KP][NT][NT];
#pragma unroll
    for (int kp = 0; kp < KP; ++kp)
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int ct = 0; ct < NT; ++ct)
#pragma unroll
                for (int r = 0; r < 4; ++r) { cr[kp][rt][ct][r] = 0.0; ci[kp][rt][ct][r] = 0.0; }
    const T* Aq = A + q * (long long)m * k;
    const T* Bq = B + q * (long long)k * n;
    const T* Wq = W ? W + q * (long long)k : nullptr;
    constexpr int EA = BM * LRX_TK / LRX_NT, EB = LRX_TK * BN / LRX_NT;
    static_assert(EA * LRX_NT == BM * LRX_TK && EB * LRX_NT == LRX_TK * BN, "slab / thread split");
    // 128-bit double2 vectorization (global_load_dwordx4 / ds_write_b128 / global_store_dwordx4)
    // for float64 128x128 (d128) and 64x64 (d64) whenever pointers are 16-byte aligned and inner
    // strides are even, with clean scalar fallback for odd M/N/K/lo/hi or misaligned pointers.
    constexpr int TK2 = LRX_TK / 2;
    constexpr bool kVecF64 = (sizeof(T) == 8) && (EA >= 2) && (EB >= 2) && ((EA % 2) == 0) &&
                             ((EB % 2) == 0) && ((LRX_NT % TK2) == 0);
    constexpr int EA2 = kVecF64 ? (EA / 2) : 1;
    constexpr int EB2 = kVecF64 ? (EB / 2) : 1;
    const int a_kc = t % LRX_TK;
    const int a_kc0 = (t % TK2) << 1;
    const bool a_vec_ok = kVecF64 && ((reinterpret_cast<unsigned long long>(Aq) & 15ULL) == 0ULL) &&
                          ((k & 1) == 0) && ((lo & 1) == 0);
    const bool b_vec_ok = kVecF64 && ((reinterpret_cast<unsigned long long>(Bq) & 15ULL) == 0ULL) &&
                          ((n & 1) == 0);
    const bool w_vec_ok = kVecF64 && (Wq != nullptr) &&
                          ((reinterpret_cast<unsigned long long>(Wq) & 15ULL) == 0ULL) && ((lo & 1) == 0);
    T ra[kVecF64 ? 1 : EA], rb[kVecF64 ? 1 : EB], wv = zero;
    lrx_d2 ra2[EA2], rb2[EB2], wv2{0.0, 0.0};
    // Issue pure global loads with zero post-load ALU so LLVM emits no s_waitcnt vmcnt before
    // the MFMA loop; Wq weighting happens in store_lds() after MFMA completes and CJ folds into
    // lrx_mfma_step() operands.
    auto fetch = [&](int k0) {
        if constexpr (kVecF64) {
            (void)a_kc; (void)ra; (void)rb; (void)wv;
            const double* Aq_d = reinterpret_cast<const double*>(Aq);
            const double* Bq_d = reinterpret_cast<const double*>(Bq);
            const double* Wq_d = reinterpret_cast<const double*>(Wq);
            const int kk_a = k0 + a_kc0;
            wv2 = lrx_d2{0.0, 0.0};
            if (Wq_d != nullptr && kk_a < hi) {
                if (w_vec_ok && kk_a + 1 < hi) {
                    wv2 = *reinterpret_cast<const lrx_d2*>(Wq_d + kk_a);
                } else {
                    wv2.x = Wq_d[kk_a];
                    if (kk_a + 1 < hi) wv2.y = Wq_d[kk_a + 1];
                }
            }
#pragma unroll
            for (int x2 = 0; x2 < EA2; ++x2) {
                const int r = (t / TK2) + x2 * (LRX_NT / TK2);
                const int i = row0 + r;
                ra2[x2] = lrx_d2{0.0, 0.0};
                if (i < m && kk_a < hi) {
                    const long long aoff = (long long)i * k + kk_a;
                    if (a_vec_ok && kk_a + 1 < hi) {
                        ra2[x2] = *reinterpret_cast<const lrx_d2*>(Aq_d + aoff);
                    } else {
                        ra2[x2].x = Aq_d[aoff];
                        if (kk_a + 1 < hi) ra2[x2].y = Aq_d[aoff + 1];
                    }
                }
            }
#pragma unroll
            for (int x2 = 0; x2 < EB2; ++x2) {
                const int e2 = t + x2 * LRX_NT;
                const int kr = e2 / (BN >> 1);
                const int jc0 = (e2 - kr * (BN >> 1)) << 1;
                const int jj = col0 + jc0, kk = k0 + kr;
                rb2[x2] = lrx_d2{0.0, 0.0};
                if (kk < hi && jj < n) {
                    const long long boff = (long long)kk * n + jj;
                    if (b_vec_ok && jj + 1 < n) {
                        rb2[x2] = *reinterpret_cast<const lrx_d2*>(Bq_d + boff);
                    } else {
                        rb2[x2].x = Bq_d[boff];
                        if (jj + 1 < n) rb2[x2].y = Bq_d[boff + 1];
                    }
                }
            }
        } else {
            (void)a_kc0; (void)a_vec_ok; (void)b_vec_ok; (void)w_vec_ok;
            (void)ra2; (void)rb2; (void)wv2;
            const int kk_a = k0 + a_kc;
            wv = zero;
            if (Wq != nullptr && kk_a < hi) wv = Wq[kk_a];
#pragma unroll
            for (int x = 0; x < EA; ++x) {
                const int e = t + x * LRX_NT;
                const int r = e / LRX_TK, i = row0 + r;
                ra[x] = zero;
                if (i < m && kk_a < hi) ra[x] = Aq[(long long)i * k + kk_a];
            }
#pragma unroll
            for (int x = 0; x < EB; ++x) {
                const int e = t + x * LRX_NT;
                const int kr = e / BN, jc = e - kr * BN, jj = col0 + jc, kk = k0 + kr;
                rb[x] = zero;
                if (kk < hi && jj < n) rb[x] = Bq[(long long)kk * n + jj];
            }
        }
    };
    auto store_lds = [&](int buf) {
        if constexpr (kVecF64) {
            double* As_d = reinterpret_cast<double*>(&As[buf][0][0]);
            double* Bs_d = reinterpret_cast<double*>(&Bs[buf][0][0]);
#pragma unroll
            for (int x2 = 0; x2 < EA2; ++x2) {
                const int r = (t / TK2) + x2 * (LRX_NT / TK2);
                double v0 = ra2[x2].x, v1 = ra2[x2].y;
                if (Wq != nullptr) {
                    if (row0 + r < m) { v0 *= wv2.x; v1 *= wv2.y; }
                    else { v0 = 0.0; v1 = 0.0; }
                }
                As_d[a_kc0 * BM + lrx_mfma_swiz_a<double>(a_kc0, r)] = v0;
                As_d[(a_kc0 + 1) * BM + lrx_mfma_swiz_a<double>(a_kc0 + 1, r)] = v1;
            }
            // swiz_b<double>(kr, jc0) = jc0 ^ ((kr & 7) << 1) is always even (16-byte aligned)
            // and preserves adjacent pair (jc0, jc0 + 1) -> conflict-free 128-bit ds_write_b128.
#pragma unroll
            for (int x2 = 0; x2 < EB2; ++x2) {
                const int e2 = t + x2 * LRX_NT;
                const int kr = e2 / (BN >> 1);
                const int jc0 = (e2 - kr * (BN >> 1)) << 1;
                const int sw = lrx_mfma_swiz_b<double>(kr, jc0);
                *reinterpret_cast<lrx_d2*>(Bs_d + kr * BN + sw) = rb2[x2];
            }
        } else {
            if (Wq != nullptr) {
#pragma unroll
                for (int x = 0; x < EA; ++x) {
                    const int e = t + x * LRX_NT, r = e / LRX_TK;
                    const T v = (row0 + r < m) ? lrx_mul(ra[x], wv) : zero;
                    As[buf][a_kc][lrx_mfma_swiz_a<T>(a_kc, r)] = v;
                }
            } else {
#pragma unroll
                for (int x = 0; x < EA; ++x) {
                    const int e = t + x * LRX_NT, r = e / LRX_TK;
                    As[buf][a_kc][lrx_mfma_swiz_a<T>(a_kc, r)] = ra[x];
                }
            }
#pragma unroll
            for (int x = 0; x < EB; ++x) {
                const int e = t + x * LRX_NT, kr = e / BN, jc = e - kr * BN;
                Bs[buf][kr][lrx_mfma_swiz_b<T>(kr, jc)] = rb[x];
            }
        }
    };
    if (lo < hi) {
        fetch(lo);
        store_lds(0);
        __syncthreads();
        int cur = 0;
        for (int k0 = lo; k0 < hi; k0 += LRX_TK, cur ^= 1) {   // uniform per block
            const int k_next = k0 + LRX_TK;
            if (k_next < hi) fetch(k_next);                    // overlap global fetch with MFMA
#pragma unroll
            for (int ks = 0; ks < LRX_TK; ks += 4) {
                const int kc = ks + lk;
                T a[NT], b[NT];
#pragma unroll
                for (int rt = 0; rt < NT; ++rt)
                    a[rt] = As[cur][kc][lrx_mfma_swiz_a<T>(kc, wr * WT + rt * 16 + arow)];
#pragma unroll
                for (int ct = 0; ct < NT; ++ct)
                    b[ct] = Bs[cur][kc][lrx_mfma_swiz_b<T>(kc, wc * WT + ct * 16 + li)];
                lrx_mfma_step<NT, KP, CJ>(cr, ci, (ks / 4) % KP, a, b);
            }
            if (k_next < hi) {
                store_lds(cur ^ 1);                            // disjoint buffer: zero WAR hazard
                __syncthreads();                               // single barrier per K-slab
            }
        }
    }
    const T alpha = lrx_scalar(alpha_re, alpha_im, T());
    const T beta = lrx_scalar(beta_re, beta_im, T());
    const long long offset = q * (long long)m * n;
    const T* Cinq = C_in + offset;
    T* Cq = C + offset;
    if constexpr (sizeof(T) == 8) {
        (void)alpha; (void)beta;
        const double* Cinq_d = reinterpret_cast<const double*>(Cinq);
        double* Cq_d = reinterpret_cast<double*>(Cq);
        const bool c_vec_ok = ((reinterpret_cast<unsigned long long>(Cq_d) & 15ULL) == 0ULL) &&
                              (!read_c || ((reinterpret_cast<unsigned long long>(Cinq_d) & 15ULL) == 0ULL)) &&
                              ((n & 1) == 0);
        const bool is_odd = (li & 1) != 0;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int ct = 0; ct < NT; ++ct) {
                const int j_tile = col0 + wc * WT + ct * 16;
                if (c_vec_ok && j_tile + 15 < n) {
                    double vr[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (!valid) {
                            vr[r] = lrx_qnan();
                        } else {
                            double re = 0.0;
#pragma unroll
                            for (int kp = 0; kp < KP; ++kp) re += cr[kp][rt][ct][r];
                            vr[r] = alpha_re * re;
                        }
                    }
                    // Exchange rows (2,3) of even lane with rows (0,1) of odd lane via 128-bit double2
                    // stores (global_store_dwordx4): even lanes store rows 0..1, odd lanes store rows 2..3.
                    const double peer0 = lrx_mfma_shfl_xor1(is_odd ? vr[0] : vr[2], lane);
                    const double peer1 = lrx_mfma_shfl_xor1(is_odd ? vr[1] : vr[3], lane);
                    const int j_pair = j_tile + (li & ~1);
                    const int i_base = row0 + wr * WT + rt * 16 + 4 * lk + (is_odd ? 2 : 0);
                    lrx_d2 pv[2];
                    pv[0] = is_odd ? lrx_d2{peer0, vr[2]} : lrx_d2{vr[0], peer0};
                    pv[1] = is_odd ? lrx_d2{peer1, vr[3]} : lrx_d2{vr[1], peer1};
#pragma unroll
                    for (int dr = 0; dr < 2; ++dr) {
                        const int i = i_base + dr;
                        if (i < m) {
                            const long long o = (long long)i * n + j_pair;
                            if (read_c && valid) {
                                const lrx_d2 cin2 = *reinterpret_cast<const lrx_d2*>(Cinq_d + o);
                                pv[dr].x += beta_re * cin2.x;
                                pv[dr].y += beta_re * cin2.y;
                            }
                            *reinterpret_cast<lrx_d2*>(Cq_d + o) = pv[dr];
                        }
                    }
                } else {
                    const int j = j_tile + li;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int i = row0 + wr * WT + rt * 16 + 4 * lk + r;
                        if (i >= m || j >= n) continue;
                        double re = 0.0;
#pragma unroll
                        for (int kp = 0; kp < KP; ++kp) re += cr[kp][rt][ct][r];
                        const long long o = (long long)i * n + j;
                        double v;
                        if (!valid) {
                            v = lrx_qnan();
                        } else {
                            v = alpha_re * re;
                            if (read_c) v += beta_re * Cinq_d[o];
                        }
                        Cq_d[o] = v;
                    }
                }
            }
    } else {
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int ct = 0; ct < NT; ++ct) {
                const int j = col0 + wc * WT + ct * 16 + li;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int i = row0 + wr * WT + rt * 16 + 4 * lk + r;
                    if (i >= m || j >= n) continue;
                    double re = 0.0, im = 0.0;
#pragma unroll
                    for (int kp = 0; kp < KP; ++kp) { re += cr[kp][rt][ct][r]; im += ci[kp][rt][ct][r]; }
                    const long long o = (long long)i * n + j;
                    T v;
                    if (!valid) {
                        v = lrx_nan(T());
                    } else {
                        v = lrx_mul(alpha, lrx_acc(re, im, T()));
                        if (read_c) v = lrx_add(v, lrx_mul(beta, Cinq[o]));
                    }
                    Cq[o] = v;
                }
            }
    }
}
#define LRX_GEMM_BODY(T, CJ) lrx_active_gemm_mfma<T, 32, CJ>
#endif

// ---------------------------------------------------------------------------------------------
// LRX_DMMA 1 (CUDA leg, compute capability >= 8.0; the host sets it from the device's SM): the
// same slabs, bounds, validity, register prefetch and epilogue as the MFMA path, with the inner
// product on the FP64 tensor cores.  One mma.sync.aligned.m8n8k4.row.col.f64 is
// D(8x8) += A(8x4) B(4x8) for a warp: lane l supplies A[l/4][l%4] and B[l%4][l/4] and holds
// D[l/4][2(l%4) + {0,1}] (PTX ISA, "Matrix fragments for mma.m8n8k4 with .f64").  The block's
// eight warps tile C 2 (rows) x 4 (columns): a BM x BN block tile gives each warp
// (BM/2) x (BN/4), i.e. RT x CT DMMA tiles (64 x 64: 4 x 2; 32 x 32: 2 x 1).  complex128 is the
// exact 4M form, four real DMMAs per tile in the MFMA path's order:
//   Dre += Are Bre + (-Aim) Bim,  Dim += Are Bim + Aim Bre
// so both matrix-core arms round as the FMA path's four products.  Generic over every SM that
// has mma.sync f64 (8.x, 9.x, 10.x, 12.x); older SMs refuse at compile time, and the host never
// asks for them (they take the FMA path).
#if LRX_DMMA
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 800 && __CUDA_ARCH__ != 900 && __CUDA_ARCH__ != 1000)
#error "LRX_DMMA requires full-rate FP64 tensor cores (sm_80, sm_90, or sm_100)"
#endif
#if (LRX_TK % 4) != 0 || LRX_NT != 256
#error "the DMMA path is laid out for 256 threads (8 warps) and TK a multiple of 4"
#endif
__device__ __forceinline__ void lrx_dmma(double (&d)[2], double a, double b) {
    // Pure register arithmetic (no memory side effects, always called in warp-uniform
    // control flow): omitting `volatile` lets ptxas overlap LDS.128 loads with DMMA pipes.
    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
}
// SM80+ asynchronous global->shared copy (16 B .cg L1-bypass for complex128, 8 B .ca for float64)
// with hardware zero-fill when pred == false (src-size = 0).
template <typename T>
__device__ __forceinline__ void lrx_cp_async(T* smem_dst, const T* gmem_src, bool pred) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    if constexpr (sizeof(T) == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(s), "l"(gmem_src), "r"(pred ? 16 : 0) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                     :: "r"(s), "l"(gmem_src), "r"(pred ? 8 : 0) : "memory");
    }
}
__device__ __forceinline__ void lrx_cp_async_cg16(void* smem_dst, const void* gmem_src, int src_bytes) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(gmem_src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void lrx_cp_async_ca8(void* smem_dst, const void* gmem_src, bool pred) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(s), "l"(gmem_src), "r"(pred ? 8 : 0) : "memory");
}
__device__ __forceinline__ void lrx_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void lrx_cp_wait() {
    if constexpr (N <= 0)      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    else if constexpr (N == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    else if constexpr (N == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    else if constexpr (N == 3) asm volatile("cp.async.wait_group 3;\n" ::: "memory");
    else if constexpr (N == 4) asm volatile("cp.async.wait_group 4;\n" ::: "memory");
    else                       asm volatile("cp.async.wait_group 5;\n" ::: "memory");
}
template <int MAX_REM>
__device__ __forceinline__ void lrx_cp_wait_n(int remain) {
    if constexpr (MAX_REM <= 0) {
        lrx_cp_wait<0>();
    } else {
        if (remain >= MAX_REM) lrx_cp_wait<MAX_REM>();
        else lrx_cp_wait_n<MAX_REM - 1>(remain);
    }
}
__device__ __forceinline__ double lrx_ldg_t(const double* p) { return __ldg(p); }
__device__ __forceinline__ lrx_z lrx_ldg_t(const lrx_z* p) {
    const double2 d = __ldg(reinterpret_cast<const double2*>(p));
    lrx_z z; z.re = d.x; z.im = d.y; return z;
}
// Bank-conflict-free XOR swizzle on unpadded SMEM rows (BM/BN multiple of 16):
//   float64 (8 B = 2 banks, 16-lane half-warps):          ((k & 3) << 2) ^ (((k >> 2) & 1) << 1)
//   AoS complex128 (16 B = 4 banks, 8-lane quarter-warps): ((k & 3) << 1) ^ ((k >> 2) & 1)
template <typename T>
__device__ __forceinline__ int lrx_dmma_swiz_aos(int k) {
    if constexpr (sizeof(T) == 16) return ((k & 3) << 1) ^ ((k >> 2) & 1);
    else return ((k & 3) << 2) ^ (((k >> 2) & 1) << 1);
}
// Wq is already folded into As during SMEM staging, so the 4-warp DMMA inner loop executes pure
// LDS -> mma.sync with zero weight multiplications or branches.
template <int RT, int CT, int BM, int BN, bool CJ>
__device__ __forceinline__ void lrx_dmma_k4_aos(
    double (&cr)[RT][CT][2], double (&)[RT][CT][2],
    const double (&As)[LRX_TK][BM], const double (&Bs)[LRX_TK][BN],
    int kc, int sw, int row_base, int col_base, int g) {
    double br[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) br[ct] = Bs[kc][(col_base + ct * 8 + g) ^ sw];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        const double ar = As[kc][(row_base + rt * 8 + g) ^ sw];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) lrx_dmma(cr[rt][ct], ar, br[ct]);
    }
}
template <int RT, int CT, int BM, int BN, bool CJ>
__device__ __forceinline__ void lrx_dmma_k4_aos(
    double (&cr)[RT][CT][2], double (&ci)[RT][CT][2],
    const lrx_z (&As)[LRX_TK][BM], const lrx_z (&Bs)[LRX_TK][BN],
    int kc, int sw, int row_base, int col_base, int g) {
    double br[CT], bi[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const double2 b = *reinterpret_cast<const double2*>(
            &Bs[kc][(col_base + ct * 8 + g) ^ sw]);
        br[ct] = b.x;
        bi[ct] = CJ ? -b.y : b.y;
    }
    double ar[RT], ai[RT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        const double2 a = *reinterpret_cast<const double2*>(
            &As[kc][(row_base + rt * 8 + g) ^ sw]);
        ar[rt] = a.x;
        ai[rt] = a.y;
    }
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            lrx_dmma(cr[rt][ct], ar[rt], br[ct]);
            lrx_dmma(ci[rt][ct], ar[rt], bi[ct]);
        }
    }
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            lrx_dmma(cr[rt][ct], -ai[rt], bi[ct]);
            lrx_dmma(ci[rt][ct], ai[rt], br[ct]);
        }
    }
}
__device__ __forceinline__ double lrx_dacc(double re, double, double) { return re; }
__device__ __forceinline__ lrx_z lrx_dacc(double re, double im, lrx_z) { lrx_z z; z.re = re; z.im = im; return z; }

// Unified SM80/SM90 multi-stage cp.async DMMA loop in dynamic AoS SMEM (single __syncthreads() per
// TK-slab):
//   * 128x64 (Hopper sm_90): 3..6-stage TK=8 (24 KiB/stage c128, 1 block/SM, live optin_smem).
//   * 64x64  (Ampere sm_80): 3-stage TK=8 (48 KiB c128, wait_group 1, 2 blocks/SM) or 2-stage
//                            fallback (32 KiB c128).
//   * 32x32: 3-stage TK=8 (24 KiB c128, wait_group 1, 4 blocks/SM).
// Both As and Bs stream asynchronously via cp.async; after wait_group completes for stage `cur`,
// each thread weights only the As[cur] elements it itself issued (already in SMEM, zero HBM stall,
// zero extra barrier) before the slab's single __syncthreads(), hoisting Wq completely out of the
// 8-warp DMMA inner loop with zero extra live registers across DMMA.
template <typename T, int BM, int BN, int RT, int CT, bool CJ, int STAGES>
__device__ __forceinline__ void lrx_dmma_loop_cpasync(
    double (&cr)[RT][CT][2], double (&ci)[RT][CT][2], T* __restrict__ smem_base,
    const T* __restrict__ Aq, const T* __restrict__ Bq, const T* __restrict__ Wq,
    int row0, int col0, int m, int k, int n, int lo, int hi, int t, int row_base, int col_base, int g, int kq) {
    static_assert(STAGES >= 2 && STAGES <= 6, "DMMA pipeline supports 2..6 stages");
    static_assert((LRX_NT % LRX_TK) == 0, "LRX_NT must be a multiple of LRX_TK for Wq reuse");
    using StageAs = T[LRX_TK][BM];
    using StageBs = T[LRX_TK][BN];
    StageAs* As = reinterpret_cast<StageAs*>(smem_base);
    StageBs* Bs = reinterpret_cast<StageBs*>(As + STAGES);
    constexpr int EA = (BM * LRX_TK + LRX_NT - 1) / LRX_NT;
    constexpr int EB = (LRX_TK * BN + LRX_NT - 1) / LRX_NT;
    const int a_kc = t % LRX_TK;
    const int a_sw = lrx_dmma_swiz_aos<T>(a_kc);

    auto issue_ab = [&](int stage, int k0) {
#pragma unroll
        for (int x = 0; x < EA; ++x) {
            const int e = t + x * LRX_NT;
            if (e < BM * LRX_TK) {
                const int r = e / LRX_TK, i = row0 + r, kk = k0 + a_kc;
                const bool ok = i < m && kk < hi;
                lrx_cp_async(&As[stage][a_kc][r ^ a_sw],
                             ok ? (Aq + (long long)i * k + kk) : Aq, ok);
            }
        }
#pragma unroll
        for (int x = 0; x < EB; ++x) {
            const int e = t + x * LRX_NT;
            if (e < LRX_TK * BN) {
                const int kr = e / BN, jc = e - kr * BN, jj = col0 + jc, kk = k0 + kr;
                const bool ok = kk < hi && jj < n;
                lrx_cp_async(&Bs[stage][kr][jc ^ lrx_dmma_swiz_aos<T>(kr)],
                             ok ? (Bq + (long long)kk * n + jj) : Bq, ok);
            }
        }
        lrx_cp_commit();
    };

    // Prologue: pre-fill up to STAGES - 1 slabs.
    int in_flight = 0;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const int kp = lo + s * LRX_TK;
        if (kp < hi) {
            issue_ab(s, kp);
            ++in_flight;
        }
    }

    int cur = 0;
    for (int k0 = lo; k0 < hi; k0 += LRX_TK) {
        lrx_cp_wait_n<STAGES - 2>(in_flight - 1);
        --in_flight;
        // Apply Wq once per As element in place (each thread owns the exact As[cur] cells its own
        // cp.async just completed) before the slab's single __syncthreads().
        if (Wq != nullptr) {
            const int kk = k0 + a_kc;
            if (kk < hi) {
                const T wv = lrx_ldg_t(Wq + kk);
#pragma unroll
                for (int x = 0; x < EA; ++x) {
                    const int e = t + x * LRX_NT;
                    if (e < BM * LRX_TK) {
                        const int r = e / LRX_TK;
                        if (row0 + r < m) {
                            T& slot = As[cur][a_kc][r ^ a_sw];
                            slot = lrx_mul(slot, wv);
                        }
                    }
                }
            }
        }
        __syncthreads();

        const int k_nxt = k0 + (STAGES - 1) * LRX_TK;
        if (k_nxt < hi) {
            const int nxt = (cur == 0) ? (STAGES - 1) : (cur - 1);
            issue_ab(nxt, k_nxt);
            ++in_flight;
        }

#pragma unroll
        for (int ks = 0; ks < LRX_TK; ks += 4) {
            const int kc = ks + kq;
            lrx_dmma_k4_aos<RT, CT, BM, BN, CJ>(
                cr, ci, As[cur], Bs[cur], kc, lrx_dmma_swiz_aos<T>(kc), row_base, col_base, g);
        }

        cur = (cur + 1 == STAGES) ? 0 : (cur + 1);
    }
}

// BM x BN block tile (64 x 64 2/3-stage or 32 x 32 3-stage cp.async in dynamic AoS SMEM).
template <typename T, int BM, int BN, bool CJ>
__device__ __forceinline__ void lrx_active_gemm_dmma(
    const T* __restrict__ A, const T* __restrict__ B, const T* __restrict__ W,
    const int* __restrict__ bounds, int bstride, int nb, const T* C_in, T* C, int m, int k, int n,
    double alpha_re, double alpha_im, double beta_re, double beta_im, int read_c) {
    extern __shared__ unsigned char lrx_dmma_smem_raw[];
    constexpr int WM = BM / 2, WN = BN / 4, RT = WM / 8, CT = WN / 8;
    constexpr int kStages = (BM >= 64) ? LRX_DMMA_STAGES : 3;
    static_assert(RT * 8 * 2 == BM && CT * 8 * 4 == BN, "block tile / warp grid");
    static_assert((BM % 16) == 0 && (BN % 16) == 0, "DMMA swizzle tile alignment");
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int wr = warp >> 2, wc = warp & 3, g = lane >> 2, kq = lane & 3;
    const long long q = blockIdx.z;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const bool valid = lrx_bounds_valid(bounds, nb, k, t, nullptr);
    const int lo = valid ? bounds[q * bstride] : 0;
    const int hi = valid ? bounds[q * bstride + 1] : 0;
    double cr[RT][CT][2], ci[RT][CT][2];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) { cr[rt][ct][0] = cr[rt][ct][1] = 0.0; ci[rt][ct][0] = ci[rt][ct][1] = 0.0; }
    const T* Aq = A + q * (long long)m * k;
    const T* Bq = B + q * (long long)k * n;
    const T* Wq = W ? W + q * (long long)k : nullptr;
    const int row_base = wr * WM, col_base = wc * WN;
    if (lo < hi) {
        T* smem_base = reinterpret_cast<T*>(lrx_dmma_smem_raw);
        lrx_dmma_loop_cpasync<T, BM, BN, RT, CT, CJ, kStages>(
            cr, ci, smem_base, Aq, Bq, Wq, row0, col0, m, k, n, lo, hi, t, row_base, col_base, g, kq);
    }
    const T alpha = lrx_scalar(alpha_re, alpha_im, T());
    const T beta = lrx_scalar(beta_re, beta_im, T());
    const long long offset = q * (long long)m * n;
    const T* Cinq = C_in + offset;
    T* Cq = C + offset;
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            const int i = row0 + wr * WM + rt * 8 + g;
            if (i >= m) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = col0 + wc * WN + ct * 8 + 2 * kq + h;
                if (j >= n) continue;
                const long long o = (long long)i * n + j;
                T v;
                if (!valid) {
                    v = lrx_nan(T());
                } else {
                    v = lrx_mul(alpha, lrx_dacc(cr[rt][ct][h], ci[rt][ct][h], T()));
                    if (read_c) v = lrx_add(v, lrx_mul(beta, Cinq[o]));
                }
                Cq[o] = v;
            }
        }
}

// Dedicated real-f64 DMMA multi-stage cp.async.cg loop (fixed TK_D = 16 = 128 B/row):
//   * Untransposed As[stage][BM][16] + Bs[stage][16][BN] with 16B-preserving XOR swizzle
//     c ^ ((r & 3) << 2): verified 0 bank conflicts on all 5 SMEM accesses (As/Bs cp.async.cg 16B,
//     As Wq LDS.128/STS.128, As/Bs DMMA LDS.64) across 32x32, 64x64, 128x64, and 128x128 tiles.
//   * 16 B L1-bypass cp.async.cg (including hardware zero-fill src_bytes=8 on odd hi tails) with
//     exact scalar 8 B cp.async.ca fallback whenever pointers are unaligned or inner strides/lo odd.
//   * Zero-multiply address stepping, in-place double2 Wq weighting before the single slab barrier,
//     and SMEM->RF double-buffered DMMA inner loop (single-buffered on 32x32 to stay <= 64 regs).
template <int BM, int BN, int RT, int CT, int STAGES>
__device__ __forceinline__ void lrx_dmma_loop_f64_cpasync(
    double (&cr)[RT][CT][2], double* __restrict__ smem_base,
    const double* __restrict__ Aq, const double* __restrict__ Bq, const double* __restrict__ Wq,
    int row0, int col0, int m, int k, int n, int lo, int hi, int t, int row_base, int col_base,
    int g, int kq) {
    constexpr int kTkD = 16;
    static_assert(STAGES >= 2 && STAGES <= 6, "DMMA f64 pipeline supports 2..6 stages");
    static_assert((BM % 32) == 0 && (BN % 32) == 0, "DMMA f64 tile must be a multiple of 32");
    using StageAs = double[BM][kTkD];
    using StageBs = double[kTkD][BN];
    StageAs* As = reinterpret_cast<StageAs*>(smem_base);
    StageBs* Bs = reinterpret_cast<StageBs*>(As + STAGES);

    constexpr int EA2 = BM / 32;
    constexpr int BN2 = BN / 2;
    constexpr int kBRowStep = LRX_NT / BN2;
    constexpr int EB2 = kTkD / kBRowStep;
    static_assert(EA2 * 32 == BM && BN2 * kBRowStep == LRX_NT && EB2 * kBRowStep == kTkD,
                  "DMMA f64 cp.async loader geometry");

    const int c0 = 2 * (t & 7);
    const int r0 = t >> 3;
    const int a_sw_col = c0 ^ ((r0 & 3) << 2);
    const int kr0 = t / BN2;
    const int jc0 = 2 * (t & (BN2 - 1));
    const int b_sw_col = jc0 ^ ((kr0 & 3) << 2);

    const bool a_vec_ok = ((reinterpret_cast<unsigned long long>(Aq) & 15ULL) == 0ULL) &&
                          ((k & 1) == 0) && ((lo & 1) == 0);
    const bool b_vec_ok = ((reinterpret_cast<unsigned long long>(Bq) & 15ULL) == 0ULL) &&
                          ((n & 1) == 0);
    const bool w_vec_ok = (Wq != nullptr) &&
                          ((reinterpret_cast<unsigned long long>(Wq) & 15ULL) == 0ULL) &&
                          ((lo & 1) == 0);

    unsigned a_row_mask = 0u;
#pragma unroll
    for (int x = 0; x < EA2; ++x) {
        if (row0 + r0 + x * 32 < m) a_row_mask |= (1u << x);
    }
    const int jj0 = col0 + jc0;
    const bool b_col0_ok = jj0 < n;
    const bool b_col1_ok = (jj0 + 1) < n;

    const long long a_row_step = (long long)k << 5;
    const long long b_row_step = (long long)n * kBRowStep;
    const long long b_slab_step = (long long)n << 4;
    (void)a_row_step;
    (void)b_row_step;
    long long a_off_issue = ((long long)row0 + r0) * k + lo + c0;
    long long b_off_issue = ((long long)lo + kr0) * n + jj0;

    // Loop-invariant SMEM offsets for zero-ALU LDS.64 DMMA fragment loads.
    const int a_off0 = (row_base + g) * kTkD + (((0 ^ (g & 3)) << 2) | kq);
    const int a_off1 = (row_base + g) * kTkD + (((1 ^ (g & 3)) << 2) | kq);
    const int a_off2 = (row_base + g) * kTkD + (((2 ^ (g & 3)) << 2) | kq);
    const int a_off3 = (row_base + g) * kTkD + (((3 ^ (g & 3)) << 2) | kq);
    const int b_base_even = kq * BN + ((col_base + g) ^ (kq << 2));
    const int b_base_odd = (CT > 1) ? (kq * BN + ((col_base + 8 + g) ^ (kq << 2))) : 0;

    auto issue_ab = [&](int stage, int k_slab) {
        const int kk = k_slab + c0;
        if (a_vec_ok) {
            const int k_bytes = (kk < hi) ? ((kk + 1 < hi) ? 16 : 8) : 0;
            long long ao = a_off_issue;
#pragma unroll
            for (int x = 0; x < EA2; ++x) {
                const int src_bytes = ((a_row_mask >> x) & 1u) ? k_bytes : 0;
                lrx_cp_async_cg16(&As[stage][r0 + x * 32][a_sw_col],
                                  src_bytes ? (Aq + ao) : Aq, src_bytes);
                if constexpr (EA2 > 1) ao += a_row_step;
            }
        } else {
            const bool k0_ok = kk < hi;
            const bool k1_ok = (kk + 1) < hi;
            long long ao = a_off_issue;
#pragma unroll
            for (int x = 0; x < EA2; ++x) {
                const bool rok = ((a_row_mask >> x) & 1u) != 0u;
                const bool ok0 = rok && k0_ok;
                const bool ok1 = rok && k1_ok;
                lrx_cp_async_ca8(&As[stage][r0 + x * 32][a_sw_col],
                                 ok0 ? (Aq + ao) : Aq, ok0);
                lrx_cp_async_ca8(&As[stage][r0 + x * 32][a_sw_col + 1],
                                 ok1 ? (Aq + ao + 1) : Aq, ok1);
                if constexpr (EA2 > 1) ao += a_row_step;
            }
        }
        if (b_vec_ok) {
            long long bo = b_off_issue;
#pragma unroll
            for (int x = 0; x < EB2; ++x) {
                const int kr = kr0 + x * kBRowStep;
                const bool ok = (k_slab + kr < hi) && b_col0_ok;
                lrx_cp_async_cg16(&Bs[stage][kr][b_sw_col],
                                  ok ? (Bq + bo) : Bq, ok ? 16 : 0);
                if constexpr (EB2 > 1) bo += b_row_step;
            }
        } else {
            long long bo = b_off_issue;
#pragma unroll
            for (int x = 0; x < EB2; ++x) {
                const int kr = kr0 + x * kBRowStep;
                const bool kok = (k_slab + kr) < hi;
                const bool ok0 = kok && b_col0_ok;
                const bool ok1 = kok && b_col1_ok;
                lrx_cp_async_ca8(&Bs[stage][kr][b_sw_col],
                                 ok0 ? (Bq + bo) : Bq, ok0);
                lrx_cp_async_ca8(&Bs[stage][kr][b_sw_col + 1],
                                 ok1 ? (Bq + bo + 1) : Bq, ok1);
                if constexpr (EB2 > 1) bo += b_row_step;
            }
        }
        a_off_issue += kTkD;
        b_off_issue += b_slab_step;
        lrx_cp_commit();
    };

    auto compute_frag = [&](const double (&a_src)[RT], const double (&b_src)[CT]) {
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (rt & 1) {
#pragma unroll
                for (int ct = CT - 1; ct >= 0; --ct) lrx_dmma(cr[rt][ct], a_src[rt], b_src[ct]);
            } else {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) lrx_dmma(cr[rt][ct], a_src[rt], b_src[ct]);
            }
        }
    };

    // Prologue: pre-fill up to STAGES - 1 slabs.
    int in_flight = 0;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const int kp = lo + s * kTkD;
        if (kp < hi) {
            issue_ab(s, kp);
            ++in_flight;
        }
    }

    constexpr bool kPrefetchFrag = (BM >= 64);
    int cur = 0;
    for (int k0 = lo; k0 < hi; k0 += kTkD) {
        lrx_cp_wait_n<STAGES - 2>(in_flight - 1);
        --in_flight;

        // In-place double2 Wq weighting on each thread's own As[cur] pairs before __syncthreads().
        if (Wq != nullptr) {
            const int kk = k0 + c0;
            if (kk < hi) {
                double w0, w1;
                if (w_vec_ok && (kk + 1 < hi)) {
                    const double2 w2 = __ldg(reinterpret_cast<const double2*>(Wq + kk));
                    w0 = w2.x;
                    w1 = w2.y;
                } else {
                    w0 = __ldg(Wq + kk);
                    w1 = (kk + 1 < hi) ? __ldg(Wq + kk + 1) : 0.0;
                }
#pragma unroll
                for (int x = 0; x < EA2; ++x) {
                    if ((a_row_mask >> x) & 1u) {
                        double2* slot = reinterpret_cast<double2*>(&As[cur][r0 + x * 32][a_sw_col]);
                        double2 v = *slot;
                        v.x *= w0;
                        v.y *= w1;
                        *slot = v;
                    }
                }
            }
        }
        __syncthreads();

        const double* a_cur = &As[cur][0][0];
        const double* b_cur = &Bs[cur][0][0];
        const double* b_e = b_cur + b_base_even;
        const double* b_o = (CT > 1) ? (b_cur + b_base_odd) : b_e;
        (void)b_o;

        auto load_frag = [&](int a_base_off, int ks_idx, double (&a_dst)[RT], double (&b_dst)[CT]) {
            const double* a_k = a_cur + a_base_off;
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) a_dst[rt] = a_k[rt * (8 * kTkD)];
            const int b_ks = ks_idx * (4 * BN);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if constexpr (CT > 1) {
                    b_dst[ct] = ((ct & 1) ? b_o : b_e)[b_ks + (ct >> 1) * 16];
                } else {
                    b_dst[ct] = b_e[b_ks];
                }
            }
        };

        const long long k_nxt = (long long)k0 + (STAGES - 1) * kTkD;
        if constexpr (kPrefetchFrag) {
            double a_reg[2][RT];
            double b_reg[2][CT];
            // Preload ks = 0 before issuing the next slab so LDS.64 latency overlaps cp.async.cg.
            load_frag(a_off0, 0, a_reg[0], b_reg[0]);
            if (k_nxt < hi) {
                const int nxt = (cur == 0) ? (STAGES - 1) : (cur - 1);
                issue_ab(nxt, static_cast<int>(k_nxt));
                ++in_flight;
            }
            load_frag(a_off1, 1, a_reg[1], b_reg[1]);
            compute_frag(a_reg[0], b_reg[0]);
            load_frag(a_off2, 2, a_reg[0], b_reg[0]);
            compute_frag(a_reg[1], b_reg[1]);
            load_frag(a_off3, 3, a_reg[1], b_reg[1]);
            compute_frag(a_reg[0], b_reg[0]);
            compute_frag(a_reg[1], b_reg[1]);
        } else {
            if (k_nxt < hi) {
                const int nxt = (cur == 0) ? (STAGES - 1) : (cur - 1);
                issue_ab(nxt, static_cast<int>(k_nxt));
                ++in_flight;
            }
            double a_reg[RT], b_reg[CT];
            load_frag(a_off0, 0, a_reg, b_reg);
            compute_frag(a_reg, b_reg);
            load_frag(a_off1, 1, a_reg, b_reg);
            compute_frag(a_reg, b_reg);
            load_frag(a_off2, 2, a_reg, b_reg);
            compute_frag(a_reg, b_reg);
            load_frag(a_off3, 3, a_reg, b_reg);
            compute_frag(a_reg, b_reg);
        }

        cur = (cur + 1 == STAGES) ? 0 : (cur + 1);
    }
}

// Dedicated spill-free real-f64 DMMA block tile (128x128x16, 128x64x16, 64x64x16, or 32x32x16):
// zero imaginary accumulator storage, 8-row grouped CTA swizzle, and vectorized double2 epilogue.
template <int BM, int BN, int STAGES>
__device__ __forceinline__ void lrx_active_gemm_dmma_f64(
    const double* __restrict__ A, const double* __restrict__ B, const double* __restrict__ W,
    const int* __restrict__ bounds, int bstride, int nb, const double* C_in, double* C,
    int m, int k, int n, double alpha_re, double /*alpha_im*/, double beta_re, double /*beta_im*/,
    int read_c) {
    extern __shared__ unsigned char lrx_dmma_smem_raw[];
    constexpr int kWarpM = (BM > BN) ? 4 : 2;
    constexpr int kWarpN = 8 / kWarpM;
    constexpr int WM = BM / kWarpM, WN = BN / kWarpN, RT = WM / 8, CT = WN / 8;
    static_assert(RT * 8 * kWarpM == BM && CT * 8 * kWarpN == BN, "DMMA f64 warp grid");
    static_assert((WM % 4) == 0 && (CT == 1 || (WN % 16) == 0), "DMMA f64 swizzle alignment");

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int wr = warp / kWarpN, wc = warp % kWarpN, g = lane >> 2, kq = lane & 3;
    const long long q = blockIdx.z;

    // 8-row grouped CTA swizzle improves L2 reuse of B panels at large M, N (>= 4096).
    constexpr unsigned kGroupM = 8u;
    const unsigned gx = gridDim.x, gy = gridDim.y;
    const unsigned lin = blockIdx.y * gx + blockIdx.x;
    const unsigned grp_sz = kGroupM * gx;
    const unsigned grp = lin / grp_sz;
    const unsigned rem = lin - grp * grp_sz;
    const unsigned by0 = grp * kGroupM;
    const unsigned gm = (gy - by0 < kGroupM) ? (gy - by0) : kGroupM;
    const unsigned sw_bx = rem / gm;
    const unsigned sw_by = by0 + (rem - sw_bx * gm);
    const int row0 = static_cast<int>(sw_by) * BM;
    const int col0 = static_cast<int>(sw_bx) * BN;

    const bool valid = lrx_bounds_valid(bounds, nb, k, t, nullptr);
    const int lo = valid ? bounds[q * bstride] : 0;
    const int hi = valid ? bounds[q * bstride + 1] : 0;

    double cr[RT][CT][2];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) { cr[rt][ct][0] = 0.0; cr[rt][ct][1] = 0.0; }

    const double* Aq = A + q * (long long)m * k;
    const double* Bq = B + q * (long long)k * n;
    const double* Wq = W ? W + q * (long long)k : nullptr;
    const int row_base = wr * WM, col_base = wc * WN;
    if (lo < hi) {
        double* smem_base = reinterpret_cast<double*>(lrx_dmma_smem_raw);
        lrx_dmma_loop_f64_cpasync<BM, BN, RT, CT, STAGES>(
            cr, smem_base, Aq, Bq, Wq, row0, col0, m, k, n, lo, hi, t, row_base, col_base, g, kq);
    }

    const long long offset = q * (long long)m * n;
    const double* Cinq = C_in + offset;
    double* Cq = C + offset;
    const bool c_vec_ok = ((reinterpret_cast<unsigned long long>(Cq) & 15ULL) == 0ULL) &&
                          (!read_c || ((reinterpret_cast<unsigned long long>(Cinq) & 15ULL) == 0ULL)) &&
                          ((n & 1) == 0);
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        const int i = row0 + row_base + rt * 8 + g;
        if (i >= m) continue;
        const long long row_o = (long long)i * n;
        if (c_vec_ok) {
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int j0 = col0 + col_base + ct * 8 + 2 * kq;
                if (j0 >= n) continue;
                const long long o = row_o + j0;
                double2 out2;
                if (!valid) {
                    const double qn = lrx_qnan();
                    out2.x = qn;
                    out2.y = qn;
                } else {
                    out2.x = alpha_re * cr[rt][ct][0];
                    out2.y = alpha_re * cr[rt][ct][1];
                    if (read_c) {
                        const double2 cin2 = *reinterpret_cast<const double2*>(Cinq + o);
                        out2.x += beta_re * cin2.x;
                        out2.y += beta_re * cin2.y;
                    }
                }
                *reinterpret_cast<double2*>(Cq + o) = out2;
            }
        } else {
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int j0 = col0 + col_base + ct * 8 + 2 * kq;
                if (j0 >= n) continue;
                const long long o = row_o + j0;
                if (!valid) {
                    const double qn = lrx_qnan();
                    Cq[o] = qn;
                    if (j0 + 1 < n) Cq[o + 1] = qn;
                } else {
                    double v0 = alpha_re * cr[rt][ct][0];
                    if (read_c) v0 += beta_re * Cinq[o];
                    Cq[o] = v0;
                    if (j0 + 1 < n) {
                        double v1 = alpha_re * cr[rt][ct][1];
                        if (read_c) v1 += beta_re * Cinq[o + 1];
                        Cq[o + 1] = v1;
                    }
                }
            }
        }
    }
}
#endif
#if LRX_MFMA
#elif LRX_DMMA
#define LRX_GEMM_BODY(T, CJ) (lrx_active_gemm_dmma<T, LRX_TM, LRX_TN, CJ>)
#else
#define LRX_GEMM_BODY(T, CJ) lrx_active_gemm<T, CJ>
#endif

#if LRX_DMMA
#if LRX_TM > 64 || LRX_TN > 64
#define LRX_LAUNCH_BOUNDS_64 __launch_bounds__(LRX_NT, 1)
#else
#define LRX_LAUNCH_BOUNDS_64 __launch_bounds__(LRX_NT, 2)
#endif
#define LRX_LAUNCH_BOUNDS_32 __launch_bounds__(LRX_NT, 4)
#define LRX_LAUNCH_BOUNDS_D128 __launch_bounds__(LRX_NT, 1)
#elif LRX_MFMA
// CDNA2/3 (gfx90a/gfx94x, wave64, 4 SIMDs/CU, 512 unified VGPRs/SIMD):
//   256 threads = 4 waves/block = 1 wave/SIMD per block; HIP __launch_bounds__(256, W) sets
//   amdgpu-waves-per-eu = W (= W blocks/CU).
//   * 128x128 f64: 32 KiB LDS (max 2 blocks/CU), 128 AccVGPR + ~64..88 ArchVGPR = ~192..216 <= 256
//     (2 waves/SIMD budget = 256 total VGPRs -> ~40 VGPR headroom, 0 spill, 16 FLOP/B).
//   * 64x64 c128: 32 KiB LDS (max 2 blocks/CU), 64 AccVGPR + ~64..88 ArchVGPR = ~128..152 <= 256
//     (2 waves/SIMD budget = 256 total VGPRs -> ~100 VGPR headroom, 0 spill).
//   * 64x64 f64: 16 KiB LDS (max 4 blocks/CU), 32 AccVGPR + ~52..64 ArchVGPR = ~84..96 <= 128
//     (4 waves/SIMD budget = 128 total VGPRs -> ~32 VGPR headroom, 0 spill).
//   * 32x32 c128: 16 KiB LDS (max 4 blocks/CU), 32 AccVGPR + ~48..64 ArchVGPR = ~80..96 <= 128
//     (4 waves/SIMD budget = 128 total VGPRs -> ~32..48 VGPR headroom, 0 spill).
#define LRX_LAUNCH_BOUNDS_64 __launch_bounds__(LRX_NT, 2)
#define LRX_LAUNCH_BOUNDS_32 __launch_bounds__(LRX_NT, 4)
#else
#define LRX_LAUNCH_BOUNDS_64 __launch_bounds__(LRX_NT)
#define LRX_LAUNCH_BOUNDS_32 __launch_bounds__(LRX_NT)
#endif

#define LRX_ACTIVE_GEMM_ENTRY_LB(name, T, BODY, LB)                                           \
    extern "C" __global__ void LB name(                                                       \
        const T* A, const T* B, const T* W, const int* bounds, int bstride, int nb,           \
        const T* C_in, T* C, int m, int k, int n, double alpha_re, double alpha_im,           \
        double beta_re, double beta_im, int read_c) {                                         \
        BODY(A, B, W, bounds, bstride, nb, C_in, C, m, k, n, alpha_re, alpha_im, beta_re,     \
             beta_im, read_c);                                                                \
    }
#define LRX_ACTIVE_GEMM_ENTRY(name, T, BODY)                                                  \
    LRX_ACTIVE_GEMM_ENTRY_LB(name, T, BODY, LRX_LAUNCH_BOUNDS_64)

// 64 x 64 block tile (both paths; on MFMA, f64 uses 16 KiB LDS and <= 96 VGPRs -> 4 blocks/CU).
LRX_ACTIVE_GEMM_ENTRY(lrx_active_gemm_z, lrx_z, (LRX_GEMM_BODY(lrx_z, false)))
#if LRX_MFMA
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_d, double, (LRX_GEMM_BODY(double, false)), LRX_LAUNCH_BOUNDS_32)
#elif LRX_DMMA
LRX_ACTIVE_GEMM_ENTRY(lrx_active_gemm_d, double, (lrx_active_gemm_dmma_f64<LRX_TM, LRX_TN, LRX_DMMA_STAGES>))
#else
LRX_ACTIVE_GEMM_ENTRY(lrx_active_gemm_d, double, (LRX_GEMM_BODY(double, false)))
#endif
// conj_b images: B conjugated on load, a compile-time variant (no branch in the load path).
LRX_ACTIVE_GEMM_ENTRY(lrx_active_gemm_zc, lrx_z, (LRX_GEMM_BODY(lrx_z, true)))
#if LRX_MFMA
// 128 x 128 f64 block tile (CDNA2/3/4 MFMA: 32 KiB LDS, 128 AccVGPR -> 2 blocks/CU, 16 FLOP/B).
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_d128, double, (lrx_active_gemm_mfma<double, 64, false>), LRX_LAUNCH_BOUNDS_64)
// 32 x 32 block tile (matrix-core paths only; the host requests it where it pads less).
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_z32, lrx_z, (lrx_active_gemm_mfma<lrx_z, 16, false>), LRX_LAUNCH_BOUNDS_32)
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_d32, double, (lrx_active_gemm_mfma<double, 16, false>), LRX_LAUNCH_BOUNDS_32)
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_z32c, lrx_z, (lrx_active_gemm_mfma<lrx_z, 16, true>), LRX_LAUNCH_BOUNDS_32)
#elif LRX_DMMA
// 128 x 128 x 16 f64 block tile (Ampere/Hopper/Blackwell DMMA: 16 FLOP/B, 1 block/SM, 0 spill).
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_d128, double, (lrx_active_gemm_dmma_f64<128, 128, LRX_DMMA_D128_STAGES>), LRX_LAUNCH_BOUNDS_D128)
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_z32, lrx_z, (lrx_active_gemm_dmma<lrx_z, 32, 32, false>), LRX_LAUNCH_BOUNDS_32)
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_d32, double, (lrx_active_gemm_dmma_f64<32, 32, 3>), LRX_LAUNCH_BOUNDS_32)
LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_z32c, lrx_z, (lrx_active_gemm_dmma<lrx_z, 32, 32, true>), LRX_LAUNCH_BOUNDS_32)
#endif
