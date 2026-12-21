// active_dev_kernel.h -- the active-subspace kernels with DEVICE-side sizes (rtc-compiled).
//
// Embedded as text (generated/active_dev_src.h) and compiled at run time by the leg's RTC
// (common/rtc_build.h: hipRTC on ROCM, NVRTC on CUDA).  Leg-neutral: no include, only the
// language features both RTCs share (extern "C" __global__, __shared__, __syncthreads,
// __longlong_as_double).  Every kernel reads its runtime window -- the int32 descriptor the
// Python plan stages on the device -- inside the kernel, so the host never reads a size and
// never synchronizes the stream (owner rule: no per-call D2H in hot paths).  The host passes
// only static extents (capacity, vector length, block width) and a fixed persistent grid;
// blocks walk a work list whose length is computed from the descriptor on the device.
//
// Layouts are the CUDA handlers' (active_ops.cc): vectors row-major (rows x d), coefficient
// panels column-major with leading dimension `cap` (element (r, j) at r + cap * j).
// An invalid descriptor writes NaN to the operation's outputs (the XLA route's contract; a
// device kernel cannot raise without a host read).
//
// Determinism: every sum has one fixed order (k-split partials reduced in split order), so a
// result is bitwise reproducible run to run.

struct alignas(16) lz { double x, y; };

#define LRX_NT 128         // 4 warps on CUDA / 2 wavefronts on ROCm
#define LRX_RA 32          // A rows per product tile
#define LRX_RB 16          // B rows per product tile
#define LRX_TP (LRX_RA * LRX_RB)
#define LRX_TK 16          // K-slab depth for product and combine tiles (DMMA / FMA)
#define LRX_TK_MFMA 8      // K-slab depth for CDNA MFMA (double-buffered 12 KiB LDS -> 4 blocks/CU)
#define LRX_CM 16          // output rows (j) per combine tile
#define LRX_CN 32          // output cols (k) per combine tile

#ifndef LRX_AS_DMMA
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000) && !defined(__HIP_PLATFORM_AMD__)
#define LRX_AS_DMMA 1
#else
#define LRX_AS_DMMA 0
#endif
#endif

#ifndef LRX_AS_MFMA
#if (defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__)) && (defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__))
#define LRX_AS_MFMA 1
#else
#define LRX_AS_MFMA 0
#endif
#endif

#if defined(__CUDA_ARCH__)
#define LRX_AS_BOUNDS __launch_bounds__(LRX_NT, 4)
#elif LRX_AS_MFMA
// HIP/AMDGPU 2nd arg is minWarpsPerEU (waves/SIMD): 2 waves/SIMD = 8 waves/CU = 4 blocks/CU.
#define LRX_AS_BOUNDS __launch_bounds__(LRX_NT, 2)
#else
#define LRX_AS_BOUNDS __launch_bounds__(LRX_NT)
#endif

#if LRX_AS_DMMA
__device__ __forceinline__ void lrx_dmma(double (&d)[2], double a, double b) {
    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
}
__device__ __forceinline__ void lrx_cp16(lz* dst, const lz* src, bool ok) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void lrx_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void lrx_cp_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void lrx_cp_wait1()  { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
#elif LRX_AS_MFMA
typedef double lrx_d4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ lrx_d4 lrx_as_mfma(double a, double b, lrx_d4 c) {
    return __builtin_amdgcn_mfma_f64_16x16x4f64(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ int lrx_as_swiz_a(int kc, int r) {
    return r ^ (((r >> 3) & 1) << 1) ^ (kc & 7);
}
__device__ __forceinline__ int lrx_as_swiz_b(int kc, int c) {
    return c ^ (kc & 7);
}
#endif

__device__ inline double lrx_nan() { return __longlong_as_double(0x7ff8000000000000LL); }
__device__ inline lz lrx_z(double x, double y) { lz r; r.x = x; r.y = y; return r; }
__device__ inline long long lrx_min(long long a, long long b) { return a < b ? a : b; }

// The product window.  mode 0 (Gram): A rows [q0, q0+q1), B rows [0, nbs).
// mode 1 (project, q = [m, start, r]): A rows [0, m), B rows [start, start+r), start+r == m.
struct LrxWin { int a0, na, b0, nb, ok; };
__device__ inline LrxWin lrx_window(int mode, const int* q, int cap, int nbs) {
    LrxWin w;
    if (mode == 0) {
        const int s = q[0], c = q[1];
        w.ok = s >= 0 && c >= 0 && (long long)s + c <= cap;
        w.a0 = s; w.na = c; w.b0 = 0; w.nb = nbs;
    } else {
        const int m = q[0], s = q[1], r = q[2];
        w.ok = m >= 1 && m <= cap && s >= 0 && r >= 0 && (long long)s + r == m;
        w.a0 = 0; w.na = m; w.b0 = s; w.nb = r;
    }
    if (!w.ok) { w.a0 = w.na = w.b0 = w.nb = 0; }
    return w;
}

// k-splits of one product, from device-known sizes only: enough items to fill the grid,
// at least 256 k (16 slabs) per split, and partials within the scratch budget.  1 = no
// partials: the tile result is written straight to its destination.
__device__ inline int lrx_splits(int na, int nb, long long d, long long budget_tiles, int target) {
    const long long tiles = (long long)((na + LRX_RA - 1) / LRX_RA) * ((nb + LRX_RB - 1) / LRX_RB);
    if (tiles == 0) return 0;
    long long s = (target + tiles - 1) / tiles;
    s = lrx_min(s, (d + 255) / 256);
    s = lrx_min(s, budget_tiles / tiles);
    return (int)(s < 1 ? 1 : s);
}

// out[ra + cap*rb] = sum_k conj(A[ra, k]) * B[rb, k] over the window (one k-split per item).
// 32x16 tile: 3-stage cp.async FP64 DMMA on sm_80/90/100, 2-wavefront double-buffered 12 KiB LDS
// FP64 MFMA 16x16x4 on CDNA2/3/4 (gfx90a/gfx94x/gfx950), SMEM tiled FMA fallback elsewhere.
extern "C" __global__ void LRX_AS_BOUNDS
lrx_as_pgemm(const lz* __restrict__ A, const lz* __restrict__ B, lz* out, lz* part,
             const int* q, int mode, int cap, int nbs, long long d, long long budget_tiles,
             int target) {
    const LrxWin w = lrx_window(mode, q, cap, nbs);
    const int nta = (w.na + LRX_RA - 1) / LRX_RA, ntb = (w.nb + LRX_RB - 1) / LRX_RB;
    const int ns = lrx_splits(w.na, w.nb, d, budget_tiles, target);
    const long long items = (long long)ns * nta * ntb;
    if (items == 0) return;
    const long long chunk = (d + ns - 1) / ns;
    const int t = threadIdx.x;
#if LRX_AS_DMMA
    const int kc = t & 15, r0 = t >> 4;
    __shared__ lz As[3][LRX_RA][LRX_TK];
    __shared__ lz Bs[3][LRX_RB][LRX_TK];
    const int wid = t >> 5, lid = t & 31, g = lid >> 2, c = lid & 3;
    const int row_base = (wid >> 1) * 16, col_base = (wid & 1) * 8;
    const int gsw = (g & 1) << 2, kc_sw = kc ^ ((r0 & 1) << 2);
#elif LRX_AS_MFMA
    __shared__ lz As[2][LRX_TK_MFMA][LRX_RA];
    __shared__ lz Bs[2][LRX_TK_MFMA][LRX_RB];
    const int wave = t >> 6, lane = t & 63;
    const int li = lane & 15, lk = lane >> 4;
    const int arow = ((li & 3) << 2) | (li >> 2);
    const int row_base = wave * 16;
    const int k_ld = t & 7, r_ld = t >> 3;
#else
    const int kc = t & 15, r0 = t >> 4;
    __shared__ lz As[LRX_RA][LRX_TK + 1];
    __shared__ lz Bs[LRX_RB][LRX_TK + 1];
    const int ty = t >> 3, tx = t & 7;
#endif
    for (long long it = blockIdx.x; it < items; it += gridDim.x) {
        const int tb = (int)(it % ntb);
        const long long rest = it / ntb;
        const int ta = (int)(rest % nta);
        const long long sp = rest / nta;
        const long long k0 = sp * chunk, k1 = lrx_min(d, k0 + chunk);
        const int ia = w.a0 + ta * LRX_RA, ib = w.b0 + tb * LRX_RB;
        const int nra = (int)lrx_min(LRX_RA, w.na - ta * LRX_RA);
        const int nrb = (int)lrx_min(LRX_RB, w.nb - tb * LRX_RB);
        auto store_out = [&](int i, int j, double sr, double si) {
            if (ns == 1) {
                if (i < nra && j < nrb) out[(ia + i) + (long long)cap * (ib + j)] = lrx_z(sr, si);
            } else {
                part[it * LRX_TP + i * LRX_RB + j] = lrx_z(sr, si);
            }
        };
#if LRX_AS_DMMA
        double dr0[2] = {0.0, 0.0}, di0[2] = {0.0, 0.0};
        double dr1[2] = {0.0, 0.0}, di1[2] = {0.0, 0.0};
        if (k0 < k1) {
            auto issue = [&](int st, long long ks) {
                const bool k_ok = (ks + kc) < k1;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = r0 + u * 8;
                    const bool ok = k_ok && (r < nra);
                    lrx_cp16(&As[st][r][kc_sw], ok ? (A + (long long)(ia + r) * d + (ks + kc)) : A, ok);
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int r = r0 + u * 8;
                    const bool ok = k_ok && (r < nrb);
                    lrx_cp16(&Bs[st][r][kc_sw], ok ? (B + (long long)(ib + r) * d + (ks + kc)) : B, ok);
                }
                lrx_cp_commit();
            };
            issue(0, k0);
            if (k0 + LRX_TK < k1) issue(1, k0 + LRX_TK);
            int st = 0;
            for (long long ks = k0; ks < k1; ks += LRX_TK) {
                if (ks + LRX_TK < k1) lrx_cp_wait1(); else lrx_cp_wait0();
                __syncthreads();
#pragma unroll
                for (int k4 = 0; k4 < LRX_TK; k4 += 4) {
                    const int kb = (k4 + c) ^ gsw;
                    const double2 b  = *reinterpret_cast<const double2*>(&Bs[st][col_base + g][kb]);
                    const double2 a0 = *reinterpret_cast<const double2*>(&As[st][row_base + g][kb]);
                    const double2 a1 = *reinterpret_cast<const double2*>(&As[st][row_base + 8 + g][kb]);
                    lrx_dmma(dr0,  a0.x, b.x); lrx_dmma(di0,  a0.x, b.y);
                    lrx_dmma(dr1,  a1.x, b.x); lrx_dmma(di1,  a1.x, b.y);
                    lrx_dmma(dr0,  a0.y, b.y); lrx_dmma(di0, -a0.y, b.x);
                    lrx_dmma(dr1,  a1.y, b.y); lrx_dmma(di1, -a1.y, b.x);
                }
                if (ks + 2 * LRX_TK < k1) issue(st == 0 ? 2 : (st == 1 ? 0 : 1), ks + 2 * LRX_TK);
                st = (st == 2) ? 0 : (st + 1);
            }
            __syncthreads();
        }
        const int j0 = col_base + 2 * c;
        store_out(row_base + g,     j0,     dr0[0], di0[0]);
        store_out(row_base + g,     j0 + 1, dr0[1], di0[1]);
        store_out(row_base + 8 + g, j0,     dr1[0], di1[0]);
        store_out(row_base + 8 + g, j0 + 1, dr1[1], di1[1]);
#elif LRX_AS_MFMA
        lrx_d4 dr, di;
#pragma unroll
        for (int r = 0; r < 4; ++r) { dr[r] = 0.0; di[r] = 0.0; }
        if (k0 < k1) {
            lz ra0, ra1, rb0;
            auto fetch = [&](long long ks) {
                const bool k_ok = (ks + k_ld) < k1;
                ra0 = (k_ok && r_ld < nra)
                    ? A[(long long)(ia + r_ld) * d + (ks + k_ld)] : lrx_z(0.0, 0.0);
                ra1 = (k_ok && (r_ld + 16) < nra)
                    ? A[(long long)(ia + r_ld + 16) * d + (ks + k_ld)] : lrx_z(0.0, 0.0);
                rb0 = (k_ok && r_ld < nrb)
                    ? B[(long long)(ib + r_ld) * d + (ks + k_ld)] : lrx_z(0.0, 0.0);
            };
            auto store_lds = [&](int buf) {
                As[buf][k_ld][lrx_as_swiz_a(k_ld, r_ld)]      = ra0;
                As[buf][k_ld][lrx_as_swiz_a(k_ld, r_ld + 16)] = ra1;
                Bs[buf][k_ld][lrx_as_swiz_b(k_ld, r_ld)]      = rb0;
            };
            fetch(k0);
            store_lds(0);
            __syncthreads();
            int cur = 0;
            for (long long ks = k0; ks < k1; ks += LRX_TK_MFMA, cur ^= 1) {
                const long long k_next = ks + LRX_TK_MFMA;
                if (k_next < k1) fetch(k_next);
#pragma unroll
                for (int ks4 = 0; ks4 < LRX_TK_MFMA; ks4 += 4) {
                    const int kc = ks4 + lk;
                    const lz a = As[cur][kc][lrx_as_swiz_a(kc, row_base + arow)];
                    const lz b = Bs[cur][kc][lrx_as_swiz_b(kc, li)];
                    dr = lrx_as_mfma( a.x, b.x, dr);
                    di = lrx_as_mfma( a.x, b.y, di);
                    dr = lrx_as_mfma( a.y, b.y, dr);
                    di = lrx_as_mfma(-a.y, b.x, di);
                }
                if (k_next < k1) {
                    store_lds(cur ^ 1);
                    __syncthreads();
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            store_out(row_base + 4 * lk + r, li, dr[r], di[r]);
        }
#else
        double dr[2][2] = {{0.0, 0.0}, {0.0, 0.0}}, di[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        for (long long ks = k0; ks < k1; ks += LRX_TK) {
            const bool k_ok = (ks + kc) < k1;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r = r0 + u * 8;
                As[r][kc] = (k_ok && r < nra) ? A[(long long)(ia + r) * d + (ks + kc)] : lrx_z(0, 0);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int r = r0 + u * 8;
                Bs[r][kc] = (k_ok && r < nrb) ? B[(long long)(ib + r) * d + (ks + kc)] : lrx_z(0, 0);
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < LRX_TK; ++k) {
                const lz a0 = As[ty][k], a1 = As[ty + 16][k];
                const lz b0 = Bs[tx][k], b1 = Bs[tx + 8][k];
                dr[0][0] += a0.x * b0.x + a0.y * b0.y; di[0][0] += a0.x * b0.y - a0.y * b0.x;
                dr[0][1] += a0.x * b1.x + a0.y * b1.y; di[0][1] += a0.x * b1.y - a0.y * b1.x;
                dr[1][0] += a1.x * b0.x + a1.y * b0.y; di[1][0] += a1.x * b0.y - a1.y * b0.x;
                dr[1][1] += a1.x * b1.x + a1.y * b1.y; di[1][1] += a1.x * b1.y - a1.y * b1.x;
            }
            __syncthreads();
        }
        store_out(ty,      tx,     dr[0][0], di[0][0]);
        store_out(ty,      tx + 8, dr[0][1], di[0][1]);
        store_out(ty + 16, tx,     dr[1][0], di[1][0]);
        store_out(ty + 16, tx + 8, dr[1][1], di[1][1]);
#endif
    }
}

// Sum the k-split partials in split order and write each tile entry to out[ra + cap*rb].
extern "C" __global__ void lrx_as_pgemm_reduce(lz* out, const lz* part, const int* q, int mode,
                                               int cap, int nbs, long long d,
                                               long long budget_tiles, int target) {
    const LrxWin w = lrx_window(mode, q, cap, nbs);
    const int nta = (w.na + LRX_RA - 1) / LRX_RA, ntb = (w.nb + LRX_RB - 1) / LRX_RB;
    const int ns = lrx_splits(w.na, w.nb, d, budget_tiles, target);
    if (ns <= 1) return;
    const long long n = (long long)nta * ntb * LRX_TP;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n;
         e += (long long)gridDim.x * blockDim.x) {
        const long long tile = e / LRX_TP;
        const int p = (int)(e % LRX_TP);
        const int ta = (int)(tile / ntb), tb = (int)(tile % ntb);
        const int ra = w.a0 + ta * LRX_RA + p / LRX_RB, rb = w.b0 + tb * LRX_RB + p % LRX_RB;
        if (ra >= w.a0 + w.na || rb >= w.b0 + w.nb) continue;
        double sr = 0.0, si = 0.0;
        for (int sp = 0; sp < ns; ++sp) {
            const lz v = part[(((long long)sp * nta + ta) * ntb + tb) * LRX_TP + p];
            sr += v.x; si += v.y;
        }
        out[ra + (long long)cap * rb] = lrx_z(sr, si);
    }
}

// A Gram panel (cap x nbs, column-major): zero outside [q0, q0+q1); all NaN when invalid.
// Disjoint from the rows lrx_as_pgemm writes, so the two may run in either order.
extern "C" __global__ void lrx_as_fill_gram(lz* out, const int* q, int cap, int nbs) {
    const LrxWin w = lrx_window(0, q, cap, nbs);
    const long long n = (long long)cap * nbs;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n;
         e += (long long)gridDim.x * blockDim.x) {
        const int r = (int)(e % cap);
        if (!w.ok) out[e] = lrx_z(lrx_nan(), lrx_nan());
        else if (r < w.a0 || r >= w.a0 + w.na) out[e] = lrx_z(0, 0);
    }
}

// Project's second half, after lrx_as_pgemm (mode 1) wrote G(i, j) = <V_i, HV_{start+j}> at
// out(i, start+j) for i < m.  The CUDA handler's two GEMMs leave
//   out(i, start+j)       = G(i, j)              for i < start,
//   out(start+j, i)       = conj(G(i, j))        for i < m (the second GEMM wins the overlap),
// so rows [start, m) x cols [0, start) are the conjugate transpose of the panel above them and
// the overlap block [start, m)^2 becomes the conjugate transpose of itself.  Each output entry
// has one writer.  Invalid descriptor: the whole matrix is NaN.
extern "C" __global__ void lrx_as_project_mirror(lz* out, const int* q, int cap) {
    const int m = q[0], s = q[1], r = q[2];
    const bool ok = m >= 1 && m <= cap && s >= 0 && r >= 0 && (long long)s + r == m;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long e0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (!ok) {
        for (long long e = e0; e < (long long)cap * cap; e += stride) out[e] = lrx_z(lrx_nan(), lrx_nan());
        return;
    }
    const long long n1 = (long long)r * s, n2 = (long long)r * (r + 1) / 2;
    for (long long e = e0; e < n1 + n2; e += stride) {
        if (e < n1) {
            const int i = (int)(e % s), j = (int)(e / s);
            const lz g = out[i + (long long)cap * (s + j)];
            out[(s + j) + (long long)cap * i] = lrx_z(g.x, -g.y);
        } else {
            const long long f = e - n1;                  // (a, c), a <= c: c(c+1)/2 + a
            int c = (int)((sqrt(8.0 * (double)f + 1.0) - 1.0) * 0.5);
            while ((long long)c * (c + 1) / 2 > f) --c;
            while ((long long)(c + 1) * (c + 2) / 2 <= f) ++c;
            const int a = (int)(f - (long long)c * (c + 1) / 2);
            const long long x = (s + a) + (long long)cap * (s + c), y = (s + c) + (long long)cap * (s + a);
            const lz vx = out[x], vy = out[y];
            out[x] = lrx_z(vy.x, -vy.y);
            out[y] = lrx_z(vx.x, -vx.y);
        }
    }
}

// X[j, k] (=|-=) sum_{r in window} C[r + cap*j] * V[r, k], j < nb (row-major X, nb x d).
//   dk 0: q = [start, count]                     (CGS2, subtraction)
//   dk 1: q = [m, columns, compute_image, start] (reconstruction)
//   mode 0: overwrite, columns >= `columns` zero; mode 1: subtract; mode 2: as 0, and all zero
//   when q[2] == 0 (the image of a reconstruction that does not want it).
// 16x32 tile: 3-stage cp.async FP64 DMMA on sm_80/90/100, 2-wavefront double-buffered 12 KiB LDS
// FP64 MFMA 16x16x4 on CDNA2/3/4 (gfx90a/gfx94x/gfx950), SMEM tiled FMA fallback elsewhere.
extern "C" __global__ void LRX_AS_BOUNDS
lrx_as_combine(lz* X, const lz* __restrict__ V, const lz* __restrict__ C,
               const int* q, int dk, int mode, int cap, int nb, long long d) {
    int s, n, cols;
    bool ok, zero = false;
    if (dk == 0) {
        s = q[0]; n = q[1]; cols = nb;
        ok = s >= 0 && n >= 0 && (long long)s + n <= cap;
    } else {
        n = q[0]; cols = q[1]; s = q[3];
        ok = n >= 0 && s >= 0 && (long long)s + n <= cap && cols >= 0 && cols <= nb;
        zero = mode == 2 && q[2] == 0;
    }
    if (ok && mode == 1 && n == 0) return;
    const int ntj = (nb + LRX_CM - 1) / LRX_CM;
    const long long nkb = (d + LRX_CN - 1) / LRX_CN, items = nkb * ntj;
    const int t = threadIdx.x;
#if LRX_AS_DMMA
    const int c_rc = t & 15, c_j0 = t >> 4;
    const int v_kc = t & 31, v_r0 = t >> 5;
    __shared__ lz Cs[3][LRX_CM][LRX_TK];
    __shared__ lz Vs[3][LRX_TK][LRX_CN];
    const int wid = t >> 5, lid = t & 31, g = lid >> 2, c = lid & 3;
    const int row_base = (wid >> 1) * 8, col_base = (wid & 1) * 16;
    const int gsw = (g & 1) << 2, c_rsw = c_rc ^ ((c_j0 & 1) << 2);
    const int v_ksw = v_kc ^ (v_r0 << 1);
    const int vk0 = (col_base + g) ^ (c << 1), vk1 = (col_base + 8 + g) ^ (c << 1);
#elif LRX_AS_MFMA
    __shared__ lz Cs[2][LRX_TK_MFMA][LRX_CM];
    __shared__ lz Vs[2][LRX_TK_MFMA][LRX_CN];
    const int wave = t >> 6, lane = t & 63;
    const int li = lane & 15, lk = lane >> 4;
    const int arow = ((li & 3) << 2) | (li >> 2);
    const int col_base = wave * 16;
    const int c_r = t & 7, c_j = t >> 3;
    const int v_k = t & 31, v_r = t >> 5;
#else
    const int c_rc = t & 15, c_j0 = t >> 4;
    const int v_kc = t & 31, v_r0 = t >> 5;
    __shared__ lz Cs[LRX_CM][LRX_TK + 1];
    __shared__ lz Vs[LRX_TK][LRX_CN + 1];
    const int ty = t >> 4, tx = t & 15;
#endif
    for (long long it = blockIdx.x; it < items; it += gridDim.x) {
        const int jb = (int)(it % ntj) * LRX_CM;
        const long long kb = (it / ntj) * LRX_CN;
        auto store_x = [&](int jj, long long k, double sr, double si) {
            if (jj >= nb || k >= d) return;
            lz* x = X + (long long)jj * d + k;
            if (!ok) *x = lrx_z(lrx_nan(), lrx_nan());
            else if (mode == 1) *x = lrx_z(x->x - sr, x->y - si);
            else *x = (jj < cols && !zero) ? lrx_z(sr, si) : lrx_z(0.0, 0.0);
        };
#if LRX_AS_DMMA
        double dr0[2] = {0.0, 0.0}, di0[2] = {0.0, 0.0};
        double dr1[2] = {0.0, 0.0}, di1[2] = {0.0, 0.0};
        if (ok && !zero && n > 0 && jb < cols) {
            auto issue = [&](int st, int rs) {
                const bool rc_ok = (rs + c_rc) < n;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int j = c_j0 + u * 8;
                    const bool ok_c = rc_ok && (jb + j < cols);
                    lrx_cp16(&Cs[st][j][c_rsw],
                             ok_c ? (C + (s + rs + c_rc) + (long long)cap * (jb + j)) : C, ok_c);
                }
                const bool k_ok = (kb + v_kc) < d;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = v_r0 + u * 4;
                    const bool ok_v = k_ok && (rs + r < n);
                    lrx_cp16(&Vs[st][r][v_ksw],
                             ok_v ? (V + (long long)(s + rs + r) * d + (kb + v_kc)) : V, ok_v);
                }
                lrx_cp_commit();
            };
            issue(0, 0);
            if (LRX_TK < n) issue(1, LRX_TK);
            int st = 0;
            for (int rs = 0; rs < n; rs += LRX_TK) {
                if (rs + LRX_TK < n) lrx_cp_wait1(); else lrx_cp_wait0();
                __syncthreads();
#pragma unroll
                for (int k4 = 0; k4 < LRX_TK; k4 += 4) {
                    const double2 cc = *reinterpret_cast<const double2*>(&Cs[st][row_base + g][(k4 + c) ^ gsw]);
                    const double2 v0 = *reinterpret_cast<const double2*>(&Vs[st][k4 + c][vk0]);
                    const double2 v1 = *reinterpret_cast<const double2*>(&Vs[st][k4 + c][vk1]);
                    lrx_dmma(dr0,  cc.x, v0.x); lrx_dmma(di0, cc.x, v0.y);
                    lrx_dmma(dr1,  cc.x, v1.x); lrx_dmma(di1, cc.x, v1.y);
                    lrx_dmma(dr0, -cc.y, v0.y); lrx_dmma(di0, cc.y, v0.x);
                    lrx_dmma(dr1, -cc.y, v1.y); lrx_dmma(di1, cc.y, v1.x);
                }
                if (rs + 2 * LRX_TK < n) issue(st == 0 ? 2 : (st == 1 ? 0 : 1), rs + 2 * LRX_TK);
                st = (st == 2) ? 0 : (st + 1);
            }
            __syncthreads();
        }
        const int jj = jb + row_base + g;
        const long long k0 = kb + col_base + 2 * c;
        store_x(jj, k0,     dr0[0], di0[0]);
        store_x(jj, k0 + 1, dr0[1], di0[1]);
        store_x(jj, k0 + 8, dr1[0], di1[0]);
        store_x(jj, k0 + 9, dr1[1], di1[1]);
#elif LRX_AS_MFMA
        lrx_d4 dr, di;
#pragma unroll
        for (int r = 0; r < 4; ++r) { dr[r] = 0.0; di[r] = 0.0; }
        if (ok && !zero && n > 0 && jb < cols) {
            lz rc0, rv0, rv1;
            auto fetch = [&](int rs) {
                const bool rc_ok = (rs + c_r) < n;
                rc0 = (rc_ok && (jb + c_j) < cols)
                    ? C[(s + rs + c_r) + (long long)cap * (jb + c_j)] : lrx_z(0.0, 0.0);
                const bool k_ok = (kb + v_k) < d;
                rv0 = (k_ok && (rs + v_r) < n)
                    ? V[(long long)(s + rs + v_r) * d + (kb + v_k)] : lrx_z(0.0, 0.0);
                rv1 = (k_ok && (rs + v_r + 4) < n)
                    ? V[(long long)(s + rs + v_r + 4) * d + (kb + v_k)] : lrx_z(0.0, 0.0);
            };
            auto store_lds = [&](int buf) {
                Cs[buf][c_r][lrx_as_swiz_a(c_r, c_j)]         = rc0;
                Vs[buf][v_r][lrx_as_swiz_b(v_r, v_k)]         = rv0;
                Vs[buf][v_r + 4][lrx_as_swiz_b(v_r + 4, v_k)] = rv1;
            };
            fetch(0);
            store_lds(0);
            __syncthreads();
            int cur = 0;
            for (int rs = 0; rs < n; rs += LRX_TK_MFMA, cur ^= 1) {
                const int rs_next = rs + LRX_TK_MFMA;
                if (rs_next < n) fetch(rs_next);
#pragma unroll
                for (int rs4 = 0; rs4 < LRX_TK_MFMA; rs4 += 4) {
                    const int kc = rs4 + lk;
                    const lz cc = Cs[cur][kc][lrx_as_swiz_a(kc, arow)];
                    const lz vv = Vs[cur][kc][lrx_as_swiz_b(kc, col_base + li)];
                    dr = lrx_as_mfma( cc.x, vv.x, dr);
                    di = lrx_as_mfma( cc.x, vv.y, di);
                    dr = lrx_as_mfma(-cc.y, vv.y, dr);
                    di = lrx_as_mfma( cc.y, vv.x, di);
                }
                if (rs_next < n) {
                    store_lds(cur ^ 1);
                    __syncthreads();
                }
            }
            __syncthreads();
        }
        const long long k_out = kb + col_base + li;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            store_x(jb + 4 * lk + r, k_out, dr[r], di[r]);
        }
#else
        double dr[2][2] = {{0.0, 0.0}, {0.0, 0.0}}, di[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        if (ok && !zero && n > 0 && jb < cols) {
            for (int rs = 0; rs < n; rs += LRX_TK) {
                const bool rc_ok = (rs + c_rc) < n;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int j = c_j0 + u * 8;
                    Cs[j][c_rc] = (rc_ok && jb + j < cols)
                        ? C[(s + rs + c_rc) + (long long)cap * (jb + j)] : lrx_z(0, 0);
                }
                const bool k_ok = (kb + v_kc) < d;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = v_r0 + u * 4;
                    Vs[r][v_kc] = (k_ok && rs + r < n)
                        ? V[(long long)(s + rs + r) * d + (kb + v_kc)] : lrx_z(0, 0);
                }
                __syncthreads();
#pragma unroll
                for (int r = 0; r < LRX_TK; ++r) {
                    const lz c0 = Cs[ty][r], c1 = Cs[ty + 8][r];
                    const lz v0 = Vs[r][tx], v1 = Vs[r][tx + 16];
                    dr[0][0] += c0.x * v0.x - c0.y * v0.y; di[0][0] += c0.x * v0.y + c0.y * v0.x;
                    dr[0][1] += c0.x * v1.x - c0.y * v1.y; di[0][1] += c0.x * v1.y + c0.y * v1.x;
                    dr[1][0] += c1.x * v0.x - c1.y * v0.y; di[1][0] += c1.x * v0.y + c1.y * v0.x;
                    dr[1][1] += c1.x * v1.x - c1.y * v1.y; di[1][1] += c1.x * v1.y + c1.y * v1.x;
                }
                __syncthreads();
            }
        }
        store_x(jb + ty,     kb + tx,      dr[0][0], di[0][0]);
        store_x(jb + ty,     kb + tx + 16, dr[0][1], di[0][1]);
        store_x(jb + ty + 8, kb + tx,      dr[1][0], di[1][0]);
        store_x(jb + ty + 8, kb + tx + 16, dr[1][1], di[1][1]);
#endif
    }
}

// V[start + i] = P[i], HV[start + i] = HP[i] for i < count; invalid: V and HV all NaN.
extern "C" __global__ void lrx_as_store(lz* V, lz* HV, const lz* __restrict__ P,
                                        const lz* __restrict__ HP, const int* q, int cap, int pb,
                                        long long d) {
    const int s = q[0], c = q[1];
    const bool ok = s >= 0 && c >= 0 && c <= pb && (long long)s + c <= cap;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long e0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (!ok) {
        for (long long e = e0; e < (long long)cap * d; e += stride) {
            V[e] = lrx_z(lrx_nan(), lrx_nan());
            HV[e] = lrx_z(lrx_nan(), lrx_nan());
        }
        return;
    }
    const long long n = (long long)c * d, o = (long long)s * d;
    for (long long e = e0; e < n; e += stride) { V[o + e] = P[e]; HV[o + e] = HP[e]; }
}
