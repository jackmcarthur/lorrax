// kbox_stage.cuh -- the k-grid box transform stage of the k-convolution family.
//
// The family's k-LEADING operands hold element (k, col) at k*ncols + col, flat k in C order
// (kz fastest).  Every mode transforms nk-long columns over the (NX, NY, NZ) k-grid, applies an
// R-space step (Mid) and transforms back.  This header owns that stage and its launch rule; the
// modes own their Load (stage/finish), Mid and Store.  One code path per shape, chosen once when
// the kconv call builds (kbox_plan below), from the k-grid and device attributes:
//
//   single pass  tr adjacent columns resident per block in a padded bank, cp.async straight into
//                shared memory, transform3 (z, y, x cuFFTDx thread FFTs, the family's order), Mid,
//                transform3 back, Store.  One HBM pass.
//   split (2+1)  when fewer than two columns fit at two blocks per SM: plane passes over
//                (ky, kz) on 16-column tiles, and a register x-pencil pass that fuses
//                IFFT_x . Mid . FFT_x (a spin group's pencils share a block for a group Mid).
//
// Why (F4 measurements, A100, reports/new_fft_kernel/F4_kbox_fft.md): the contiguous width per k
// (tr columns x element size) decides the load efficiency, two single-buffered blocks per SM beat
// one double-buffered block for the conv modes, and the odd (padded) z-line and row strides remove
// the shared bank conflicts of power-of-two grids.  The values are layout-independent: each line
// sees the same cuFFTDx thread FFT on the same inputs in the same axis order as the resident
// family kernel, so the single-pass transform is bitwise with it.
//
// Two halves:
//   * device code, compiled when a device compiler is: NVRTC or nvcc (__CUDACC_RTC__ /
//     __CUDACC__; sm_80+: cp.async, no TMA or clusters) or hipRTC (__HIPCC_RTC__).  The
//     family embeds this file into its RTC program as a named header.
//   * host code (the launch rule), compiled by the host compiler of the .cc.
//
// The line transform is the leg's policy, the one vendor seam of the stage (with the copy and the
// lane read below it): every pass calls line_fft<N, Arch, Dir>(p, stride), one unnormalised
// length-N DFT of a strided line, forward exp(-2 pi i jk / N), inverse exp(+2 pi i jk / N).
//   CUDA (NVRTC)  a cuFFTDx thread FFT (cufftdx.hpp included first); Dir is cufftdx::fft_direction.
//   ROCm (hipRTC) LRX_KBOX_DIRECT_DFT: the kdft direct DFT (cpp/kdft/), N*N FMAs against
//                 compile-time twiddles; Dir is this header's own fft_direction.
// lrx_kbox::fft_direction names the leg's type, so a mode's text spells one direction for both.
#pragma once

namespace lrx_kbox {

// ---- geometry of a padded bank row (host and device) ---------------------------------------
struct Geometry {
    int nx, ny, nz;
    int zp() const { return nz | 1; }                        // odd z-line
    long long row() const { return (long long)nx * ny * zp(); }
    long long rs() const { return row() | 1; }                // odd row stride
    long long pr() const { return ((long long)ny * zp()) | 1; }  // padded (ky, kz) plane (split arm)
};

// ---- the unfold tile tables (host and device) ------------------------------------------------
// A gathered-unfold Load (the raw-parent Green of modes 7/11) keeps its tables in shared memory
// beside the bank, so the gather issues one cp.async per cell from shared indices and the finish
// reads no global table.  Per block, once: U_k [ns][ns][nk] (c128, k innermost), the per-k source
// row offsets [nk] (int64) and flags [nk] (int32).  Per tile of tp pairs, two buffers (the next
// tile's tables load beside this tile's gather): the phases mph [tp][ns][nk] and nph [tp][nr][nk],
// nw per-(pair, k) kernel values [tp][nw][nk] (c128; mode 7's W_R) and the endpoint indices lsrc
// [tp][nk][ns] and rsrc [tp][nk][nr] (int32).  Byte offsets from the table base, which is 16-byte
// aligned; the host prices bytes() into the block's shared memory.
struct UnfoldTiles {
    long long nk, ns, nr, tp, nw;
    constexpr long long u() const { return 0; }
    constexpr long long mp(int b) const { return 16 * (nk * ns * ns + b * tp * ns * nk); }
    constexpr long long np(int b) const { return 16 * (nk * ns * ns + 2 * tp * ns * nk + b * tp * nr * nk); }
    constexpr long long w(int b) const { return 16 * (nk * ns * ns + 2 * tp * (ns + nr) * nk + b * tp * nw * nk); }
    constexpr long long off() const { return 16 * (nk * ns * ns + 2 * tp * (ns + nr + nw) * nk); }
    constexpr long long ints() const { return off() + (8 * nk + 15) / 16 * 16; }   // 16-byte aligned
    constexpr long long ls(int b) const { return ints() + 4 * b * tp * nk * ns; }
    constexpr long long rs(int b) const { return ints() + 4 * (2 * tp * nk * ns + b * tp * nk * nr); }
    constexpr long long flag() const { return ints() + 4 * 2 * tp * nk * (ns + nr); }
    constexpr long long bytes() const { return (flag() + 4 * nk + 15) / 16 * 16; }
};

// ---- host: the launch rule ------------------------------------------------------------------
#if !defined(__CUDACC_RTC__) && !defined(__HIPCC_RTC__)
struct Plan {
    int arm;            // 0 single pass, 1 split
    int tr;             // single: columns per block (power of two >= 2); split: plane tile columns
    int threads;        // plane/single block size; the group pencil uses group * ty threads
    int ty;             // split, group > 1: group instances per pencil block
    long long smem;     // dynamic shared memory of the single-pass or plane block, bytes
};

// group: columns a block must hold together (1, or ns*ns for a spin group); n_operands: staged
// operands per column (2 when a mode loads two Green functions); elem: 16 (c128) or 8 (c64);
// optin_smem: cudaDevAttrMaxSharedMemoryPerBlockOptin.
// Single pass: tr = the smallest power of two giving 128-byte runs per k (8 c128 columns) and a
// line for every thread in every axis pass (tr * nk / max axis >= 256), capped by two
// single-buffered blocks per SM; below min_tr instances the split arm.  min_tr = 2 protects
// the 128-byte contiguous runs of a cp.async load; a gathered direct Load of a spin group
// (modes 7, 8, 9, 11; and modes 4/5, whose k-minor runs lie along k) has no run to protect and
// passes min_tr = 1: one instance per block that fits
// the opt-in memory stays single-pass (one HBM pass, no scratch).  Threads: 256, or 512 for a
// convolution (transforms = 2: inverse, Mid, forward) whose axis passes have >= 384 lines.
inline Plan kbox_plan(int nx, int ny, int nz, int group, int n_operands, int elem, long long optin_smem,
                      int transforms = 1, int min_tr = 2) {
    const Geometry g{nx, ny, nz};
    int threads = 256;
    const long long per_col = (long long)n_operands * group * g.rs() * elem;
    const long long lines = (long long)nx * ny * nz / (nx > ny ? (nx > nz ? nx : nz) : (ny > nz ? ny : nz));
    int want = 128 / elem;
    while ((long long)want * group * lines < threads) want *= 2;
    int cap = 1;
    while (2LL * cap * per_col <= optin_smem / 2) cap *= 2;
    const int tr = want < cap ? want : cap;
    if (transforms == 2 && (long long)tr * group * lines >= 384) threads = 512;
    if (tr >= min_tr && tr * per_col <= optin_smem) return Plan{0, tr, threads, 0, tr * per_col};
    threads = 256;
    const int tp = 16;
    return Plan{1, tp, threads, 8, (long long)n_operands * tp * g.pr() * elem};
}

inline bool is_pow2_le8(int n) { return n >= 1 && n <= 8 && (n & (n - 1)) == 0; }
inline bool warp_fft3d_eligible(int nx, int ny, int nz) {
    return (nx * ny * nz <= 64) && is_pow2_le8(nx) && is_pow2_le8(ny) && is_pow2_le8(nz);
}
#endif

}  // namespace lrx_kbox

#if defined(__HIPCC_RTC__) && !defined(LRX_KBOX_DIRECT_DFT)
#define LRX_KBOX_DIRECT_DFT 1
#endif
#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
namespace lrx_kbox {

#if LRX_KBOX_DIRECT_DFT || defined(LRX_M1_NO_CUFFTDX)
enum class fft_direction { forward, inverse };
#else
using fft_direction = cufftdx::fft_direction;
#endif

template <int NX, int NY, int NZ>
struct Geo {
    static constexpr int NK = NX * NY * NZ;
    static constexpr int ZP = NZ | 1;
    static constexpr int RS = (NX * NY * ZP) | 1;
    static constexpr int PR = (NY * ZP) | 1;
    __device__ static constexpr int at(int k) { return (k / NZ) * ZP + k % NZ; }   // bank offset of flat k
    __device__ static constexpr int plane_at(int p) { return (p / NZ) * ZP + p % NZ; }  // p = ky*NZ + kz
};

// The lanes that meet by shuffles (a ROCm wavefront is 64), and one lane's read of lane `src`'s value
// within its warp (the port swaps the intrinsic here).
#if LRX_KBOX_DIRECT_DFT
constexpr int kWarp = 64;
template <class C>
__device__ __forceinline__ C lane_read(C v, int src) {
    C r;
    r.x = __shfl(v.x, src, kWarp);
    r.y = __shfl(v.y, src, kWarp);
    return r;
}
#else
constexpr int kWarp = 32;
template <class C>
__device__ __forceinline__ C lane_read(C v, int src) {
    C r;
    r.x = __shfl_sync(0xffffffffu, v.x, src);
    r.y = __shfl_sync(0xffffffffu, v.y, src);
    return r;
}
#endif

// The live columns [lo, hi) of a pass padded to a scan's largest pass (a kconv call's live rows times its
// columns per row, so whole groups): a pass runs over [b, e) = [lo, hi) within [0, ncols) only, as
// it would over [0, ncols); with zero set (the pass that stores the kconv call's output) zero_dead
// writes the other columns as zeros.  The default is every column live.
#ifndef LRX_LIVE
#define LRX_LIVE 1
#endif
struct Live {
    long long lo = 0, hi = 0x7fffffffffffffffLL;
    bool zero = false;
    __device__ long long b() const { return lo > 0 ? lo : 0; }
    __device__ long long e(long long ncols) const {
        if (!LRX_LIVE) return ncols;
        const long long c = hi < ncols ? hi : ncols;
        return c > b() ? c : b();
    }
    // A kconv call's live rows [live[0], live[1]) of per_row columns each, as columns from c0 (null live:
    // every row).  LRX_LIVE 0 (a program built for calls without live): every column, folded at
    // compile time, so the plain program keeps no bounds in registers.
    __device__ static Live rows(const int* live, long long per_row, long long c0, bool zero) {
        Live lv;
        lv.zero = zero;
        if (LRX_LIVE && live) { lv.lo = live[0] * per_row - c0; lv.hi = live[1] * per_row - c0; }
        return lv;
    }
};

// cp.async of one element (8 or 16 bytes), global -> shared; commit; wait for all.  ROCm has no
// asynchronous global -> LDS copy in this subset: a plain load and store, so commit and wait are
// empty (the block barrier after the copy orders it, as on CUDA).
#if LRX_KBOX_DIRECT_DFT
template <int BYTES>
__device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
    static_assert(BYTES == 8 || BYTES == 16, "cp.async element size");
    struct alignas(BYTES) Cell { char b[BYTES]; };
    *static_cast<Cell*>(smem) = *static_cast<const Cell*>(gmem);
}
__device__ __forceinline__ void cp_async_commit() {}
__device__ __forceinline__ void cp_async_wait_all() {}
#else
template <int BYTES>
__device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
    static_assert(BYTES == 8 || BYTES == 16, "cp.async element size");
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" :: "r"(s), "l"(gmem), "n"(BYTES) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
#endif

#if LRX_KBOX_DIRECT_DFT
// The ROCm/kdft register line FFT: O(N log N) compile-time mixed-radix Stockham Cooley-Tukey
// ({2, 3, 4, 5, 8, 16, 32} + conjugate-pair {7} + Rader prime {11, 13, 17, 19, 23, 29, 31, 37})
// with compile-time constant twiddles (Tw<N, M>, RaderH<P, M>) and folded quarter/eighth turns:
// no table, no LDS, no barrier, and zero O(N^2) direct DFT fallback across all N <= 40.
namespace dft {
constexpr double sin_series(double x) {
    double t = x, s = x;
    for (int k = 1; k < 14; ++k) { t *= -x * x / double((2 * k) * (2 * k + 1)); s += t; }
    return s;
}
constexpr double cos_series(double x) {
    double t = 1.0, s = 1.0;
    for (int k = 1; k < 14; ++k) { t *= -x * x / double((2 * k - 1) * (2 * k)); s += t; }
    return s;
}
// exp(+2 pi i m / n) = (cos, sin): quadrant q = floor(4m / n), remainder r = 4m - qn in [0, n);
// the quadrant angle (pi / 2) r / n, folded to [0, pi/4] by the complement when 2r > n.
constexpr double tw(int m, int n, bool want_sin) {
    m %= n;
    if (m < 0) m += n;
    const int q = (4 * m) / n, r = 4 * m - q * n;
    const bool fold = 2 * r > n;
    const double x = 3.14159265358979323846 * double(fold ? n - r : r) / double(2 * n);
    double c = cos_series(x), s = sin_series(x);
    if (fold) { const double u = c; c = s; s = u; }
    double cq = c, sq = s;                                   // rotate by q quarter turns
    if (q == 1) { cq = -s; sq = c; }
    if (q == 2) { cq = -c; sq = -s; }
    if (q == 3) { cq = s; sq = -c; }
    return want_sin ? sq : cq;
}
template <int N, int M>
struct Tw {
    static constexpr double c = tw(M, N, false), s = tw(M, N, true);
};
template <int V> struct Int { static constexpr int value = V; };
template <int I, int E>
struct For {                                                  // f(Int<I>{}), ..., f(Int<E-1>{})
    template <class F> __device__ __forceinline__ static void run(const F& f) {
        if constexpr (I < E) { f(Int<I>{}); For<I + 1, E>::run(f); }
    }
};
constexpr int smallest_factor(int n) {
    for (int f = 2; f * f <= n; ++f)
        if (n % f == 0) return f;
    return n;
}
constexpr bool is_prime(int n) { return n >= 2 && smallest_factor(n) == n; }
constexpr int pow_mod(int base, int exp, int mod) {
    int res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) res = (res * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return res;
}
constexpr int primitive_root(int p) {
    const int phi = p - 1;
    for (int g = 2; g < p; ++g) {
        bool ok = true;
        for (int d = 2; d * d <= phi; ++d) {
            if (phi % d == 0) {
                if (pow_mod(g, phi / d, p) == 1 || pow_mod(g, d, p) == 1) { ok = false; break; }
            }
        }
        if (ok) return g;
    }
    return 1;
}
constexpr double rader_h(int P, int m, bool want_im) {
    const int M = P - 1;
    if (m == 0) return want_im ? 0.0 : -1.0 / double(M);
    const int g = primitive_root(P);
    double re = 0.0, im = 0.0;
    for (int k = 0; k < M; ++k) {
        const int gp = pow_mod(g, (M - k) % M, P);
        const double ca = tw(gp, P, false), sa = tw(gp, P, true);
        const double cb = tw((m * k) % M, M, false), sb = tw((m * k) % M, M, true);
        re += ca * cb - sa * sb;
        im += -(ca * sb + sa * cb);
    }
    return (want_im ? im : re) / double(M);
}
template <int P, int M>
struct RaderH {
    static constexpr double re = rader_h(P, M, false), im = rader_h(P, M, true);
};
constexpr int kMaxStages = 8;
struct Plan { int n; int r[kMaxStages]; int p[kMaxStages]; };
constexpr Plan make_plan(int N) {
    Plan pl{0, {}, {}};
    if (N <= 1) return pl;
    if ((N & (N - 1)) == 0 && N <= 32) {
        pl.n = 1; pl.r[0] = N; pl.p[0] = 1;
        return pl;
    }
    int rad[kMaxStages] = {};
    int nr = 0, m = N;
    while ((m & 15) == 0) { rad[nr++] = 16; m /= 16; }
    while ((m & 7) == 0)  { rad[nr++] = 8;  m /= 8;  }
    while ((m & 3) == 0)  { rad[nr++] = 4;  m /= 4;  }
    while ((m & 1) == 0)  { rad[nr++] = 2;  m /= 2;  }
    while (m % 5 == 0)    { rad[nr++] = 5;  m /= 5;  }
    while (m % 3 == 0)    { rad[nr++] = 3;  m /= 3;  }
    while (m % 7 == 0)    { rad[nr++] = 7;  m /= 7;  }
    while (m > 1) { const int f = smallest_factor(m); rad[nr++] = f; m /= f; }
    for (int a = 0; a < nr; ++a)
        for (int b = a + 1; b < nr; ++b)
            if (rad[b] > rad[a]) { const int t = rad[a]; rad[a] = rad[b]; rad[b] = t; }
    int prod = 1;
    for (int a = 0; a < nr; ++a) { pl.r[a] = rad[a]; pl.p[a] = prod; prod *= rad[a]; }
    pl.n = nr;
    return pl;
}
template <int N> struct PlanOf { static constexpr Plan v = make_plan(N); };
template <class R> struct Cplx { R x, y; };
template <class R>
__device__ __forceinline__ Cplx<R> cmul(Cplx<R> a, Cplx<R> b) {
    return Cplx<R>{fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x)};
}
template <int N, int M, class R>
__device__ __forceinline__ Cplx<R> apply_tw(Cplx<R> x, R sgn) {
    (void)sgn;
    constexpr int m = M % N;
    if constexpr (m == 0) {
        return x;
    } else if constexpr (2 * m == N) {
        return Cplx<R>{-x.x, -x.y};
    } else if constexpr (4 * m == N) {
        return Cplx<R>{-sgn * x.y, sgn * x.x};
    } else if constexpr (4 * m == 3 * N) {
        return Cplx<R>{sgn * x.y, -sgn * x.x};
    } else if constexpr (8 * m == N) {
        constexpr R c = R(Tw<8, 1>::c);
        return Cplx<R>{c * (x.x - sgn * x.y), c * (x.y + sgn * x.x)};
    } else if constexpr (8 * m == 3 * N) {
        constexpr R c = R(Tw<8, 1>::c);
        return Cplx<R>{c * (-x.x - sgn * x.y), c * (-x.y + sgn * x.x)};
    } else if constexpr (8 * m == 5 * N) {
        constexpr R c = R(Tw<8, 1>::c);
        return Cplx<R>{c * (-x.x + sgn * x.y), c * (-x.y - sgn * x.x)};
    } else if constexpr (8 * m == 7 * N) {
        constexpr R c = R(Tw<8, 1>::c);
        return Cplx<R>{c * (x.x + sgn * x.y), c * (x.y - sgn * x.x)};
    } else {
        return cmul(x, Cplx<R>{R(Tw<N, m>::c), sgn * R(Tw<N, m>::s)});
    }
}
template <int N, class R> __device__ __forceinline__ void line_reg(Cplx<R>* v, R sgn);
template <int RAD, class R>
__device__ __forceinline__ void fft_pow2(Cplx<R>* u, R sgn) {
    (void)sgn;
    if constexpr (RAD == 2) {
        const Cplx<R> a = u[0], b = u[1];
        u[0] = Cplx<R>{a.x + b.x, a.y + b.y};
        u[1] = Cplx<R>{a.x - b.x, a.y - b.y};
    } else if constexpr (RAD > 2) {
        constexpr int H = RAD / 2;
        Cplx<R> e[H], o[H];
#pragma unroll
        for (int j = 0; j < H; ++j) { e[j] = u[2 * j]; o[j] = u[2 * j + 1]; }
        fft_pow2<H>(e, sgn);
        fft_pow2<H>(o, sgn);
        For<0, H>::run([&](auto qi) {
            constexpr int q = decltype(qi)::value;
            const Cplx<R> t = apply_tw<RAD, q>(o[q], sgn);
            u[q] = Cplx<R>{e[q].x + t.x, e[q].y + t.y};
            u[q + H] = Cplx<R>{e[q].x - t.x, e[q].y - t.y};
        });
    }
}
template <int RAD, class R>
__device__ __forceinline__ void bfly(Cplx<R>* u, R sgn) {
    (void)sgn;
    if constexpr (RAD == 2 || RAD == 4 || RAD == 8 || RAD == 16 || RAD == 32) {
        fft_pow2<RAD>(u, sgn);
    } else if constexpr (RAD == 3) {
        constexpr R c1 = R(-0.5), s1 = R(Tw<3, 1>::s);
        const Cplx<R> x0 = u[0];
        const Cplx<R> t1{u[1].x + u[2].x, u[1].y + u[2].y};
        const Cplx<R> t2{u[1].x - u[2].x, u[1].y - u[2].y};
        const Cplx<R> m1{fma(c1, t1.x, x0.x), fma(c1, t1.y, x0.y)};
        const Cplx<R> m2{s1 * t2.x, s1 * t2.y};
        u[0] = Cplx<R>{x0.x + t1.x, x0.y + t1.y};
        u[1] = Cplx<R>{m1.x - sgn * m2.y, m1.y + sgn * m2.x};
        u[2] = Cplx<R>{m1.x + sgn * m2.y, m1.y - sgn * m2.x};
    } else if constexpr (RAD == 5) {
        constexpr R c_avg = R(-0.25);
        constexpr R c_dif = R(0.5 * (tw(1, 5, false) - tw(2, 5, false)));
        constexpr R s1 = R(Tw<5, 1>::s), s2 = R(Tw<5, 2>::s);
        const Cplx<R> x0 = u[0];
        const Cplx<R> t1{u[1].x + u[4].x, u[1].y + u[4].y};
        const Cplx<R> t2{u[2].x + u[3].x, u[2].y + u[3].y};
        const Cplx<R> t3{u[1].x - u[4].x, u[1].y - u[4].y};
        const Cplx<R> t4{u[2].x - u[3].x, u[2].y - u[3].y};
        const Cplx<R> t5{t1.x + t2.x, t1.y + t2.y};
        const Cplx<R> t6{t1.x - t2.x, t1.y - t2.y};
        const Cplx<R> m1{fma(c_avg, t5.x, x0.x), fma(c_avg, t5.y, x0.y)};
        const Cplx<R> m2{c_dif * t6.x, c_dif * t6.y};
        const Cplx<R> a1{m1.x + m2.x, m1.y + m2.y};
        const Cplx<R> a2{m1.x - m2.x, m1.y - m2.y};
        const Cplx<R> d1{fma(s1, t3.x, s2 * t4.x), fma(s1, t3.y, s2 * t4.y)};
        const Cplx<R> d2{fma(s2, t3.x, -s1 * t4.x), fma(s2, t3.y, -s1 * t4.y)};
        u[0] = Cplx<R>{x0.x + t5.x, x0.y + t5.y};
        u[1] = Cplx<R>{a1.x - sgn * d1.y, a1.y + sgn * d1.x};
        u[4] = Cplx<R>{a1.x + sgn * d1.y, a1.y - sgn * d1.x};
        u[2] = Cplx<R>{a2.x - sgn * d2.y, a2.y + sgn * d2.x};
        u[3] = Cplx<R>{a2.x + sgn * d2.y, a2.y - sgn * d2.x};
    } else if constexpr (RAD >= 11 && is_prime(RAD)) {
        constexpr int M = RAD - 1;
        constexpr int G = primitive_root(RAD);
        (void)G;
        Cplx<R> a[M];
        For<0, M>::run([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            a[r] = u[pow_mod(G, r, RAD)];
        });
        line_reg<M>(a, R(-1));
        const Cplx<R> x0 = u[0];
        const Cplx<R> y0{x0.x + a[0].x, x0.y + a[0].y};
        For<0, M>::run([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            constexpr int minv = (M - m) % M;
            const Cplx<R> h = (sgn < R(0))
                ? Cplx<R>{R(RaderH<RAD, m>::re), R(RaderH<RAD, m>::im)}
                : Cplx<R>{R(RaderH<RAD, minv>::re), -R(RaderH<RAD, minv>::im)};
            a[m] = cmul(a[m], h);
        });
        line_reg<M>(a, R(1));
        u[0] = y0;
        For<0, M>::run([&](auto qi) {
            constexpr int q = decltype(qi)::value;
            u[pow_mod(G, (M - q) % M, RAD)] = Cplx<R>{x0.x + a[q].x, x0.y + a[q].y};
        });
    } else {
        // Conjugate-pair butterfly for small odd prime radix (RAD == 7).
        constexpr int H = (RAD - 1) / 2;
        Cplx<R> sp[H + 1], dm[H + 1];
        Cplx<R> y0 = u[0];
#pragma unroll
        for (int r = 1; r <= H; ++r) {
            sp[r] = Cplx<R>{u[r].x + u[RAD - r].x, u[r].y + u[RAD - r].y};
            dm[r] = Cplx<R>{u[r].x - u[RAD - r].x, u[r].y - u[RAD - r].y};
            y0 = Cplx<R>{y0.x + sp[r].x, y0.y + sp[r].y};
        }
        const Cplx<R> x0 = u[0];
        For<1, H + 1>::run([&](auto qi) {
            constexpr int q = decltype(qi)::value;
            Cplx<R> A = x0, D{R(0), R(0)};
            For<1, H + 1>::run([&](auto ri) {
                constexpr int r = decltype(ri)::value;
                constexpr int m = (r * q) % RAD;
                A = Cplx<R>{fma(sp[r].x, R(Tw<RAD, m>::c), A.x), fma(sp[r].y, R(Tw<RAD, m>::c), A.y)};
                D = Cplx<R>{fma(dm[r].x, R(Tw<RAD, m>::s), D.x), fma(dm[r].y, R(Tw<RAD, m>::s), D.y)};
            });
            u[q] = Cplx<R>{A.x - sgn * D.y, A.y + sgn * D.x};
            u[RAD - q] = Cplx<R>{A.x + sgn * D.y, A.y - sgn * D.x};
        });
        u[0] = y0;
    }
}
template <int N, int ST, class R>
__device__ __forceinline__ void reg_stages(Cplx<R>* v, R sgn) {
    if constexpr (ST < PlanOf<N>::v.n) {
        constexpr int RAD = PlanOf<N>::v.r[ST], P = PlanOf<N>::v.p[ST], M = N / RAD;
        if constexpr (M == 1 && P == 1) {
            bfly<RAD>(v, sgn);
        } else if constexpr (M == P) {
            // Final Stockham stage (P * RAD == N): k = i % P == i, so input slots i + r * M and
            // output slots i + q * P are identical and disjoint across i -> in place, zero y[N].
            For<0, M>::run([&](auto ii) {
                constexpr int i = decltype(ii)::value;
                Cplx<R> u[RAD];
                For<0, RAD>::run([&](auto ri) {
                    constexpr int r = decltype(ri)::value;
                    if constexpr (r > 0 && i > 0) u[r] = apply_tw<N, r * i>(v[i + r * M], sgn);
                    else u[r] = v[i + r * M];
                });
                bfly<RAD>(u, sgn);
#pragma unroll
                for (int q = 0; q < RAD; ++q) v[i + q * M] = u[q];
            });
        } else {
            Cplx<R> y[N];
            For<0, M>::run([&](auto ii) {
                constexpr int i = decltype(ii)::value;
                constexpr int k = i % P;
                Cplx<R> u[RAD];
                For<0, RAD>::run([&](auto ri) {
                    constexpr int r = decltype(ri)::value;
                    if constexpr (r > 0 && k > 0) u[r] = apply_tw<N, (N / (P * RAD)) * r * k>(v[i + r * M], sgn);
                    else u[r] = v[i + r * M];
                });
                bfly<RAD>(u, sgn);
#pragma unroll
                for (int q = 0; q < RAD; ++q) y[(i - k) * RAD + k + q * P] = u[q];
            });
#pragma unroll
            for (int j = 0; j < N; ++j) v[j] = y[j];
        }
        reg_stages<N, ST + 1>(v, sgn);
    } else {
        (void)v;
        (void)sgn;
    }
}
template <int N, class R>
__device__ __forceinline__ void line_reg(Cplx<R>* v, R sgn) {
    if constexpr (N > 1) reg_stages<N, 0>(v, sgn);
    else { (void)v; (void)sgn; }
}
}  // namespace dft

template <int N, int Arch, fft_direction Dir, class C>
__device__ __forceinline__ void line_fft(C* p, int stride) {
    if constexpr (N <= 1) {
        (void)p;
        (void)stride;
        return;
    } else {
        using R = decltype(C::x);
        constexpr R sg = R(Dir == fft_direction::forward ? -1.0 : 1.0);
        dft::Cplx<R> v[N];
#pragma unroll
        for (int e = 0; e < N; ++e) { v[e].x = p[e * stride].x; v[e].y = p[e * stride].y; }
        dft::line_reg<N>(v, sg);
#pragma unroll
        for (int e = 0; e < N; ++e) { p[e * stride].x = v[e].x; p[e * stride].y = v[e].y; }
    }
}
#elif defined(LRX_M1_NO_CUFFTDX)
// Headerless exact pow2 radix-2/4/8 line FFT for WarpFft3D (no <cufftdx.hpp>):
// forward exp(-2*pi*i*j*k/N), inverse exp(+2*pi*i*j*k/N), matching dft::fft_pow2.
template <int N, fft_direction Dir, class C>
__device__ __forceinline__ void pow2_line_fft(C* v) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8, "pow2_line_fft supports N in {1, 2, 4, 8}");
    if constexpr (N <= 1) {
        (void)v;
    } else if constexpr (N == 2) {
        const C a = v[0], b = v[1];
        v[0] = C{a.x + b.x, a.y + b.y};
        v[1] = C{a.x - b.x, a.y - b.y};
    } else if constexpr (N == 4) {
        const C a0{v[0].x + v[2].x, v[0].y + v[2].y};
        const C a1{v[0].x - v[2].x, v[0].y - v[2].y};
        const C b0{v[1].x + v[3].x, v[1].y + v[3].y};
        const C b1{v[1].x - v[3].x, v[1].y - v[3].y};
        v[0] = C{a0.x + b0.x, a0.y + b0.y};
        v[2] = C{a0.x - b0.x, a0.y - b0.y};
        if constexpr (Dir == fft_direction::forward) {
            v[1] = C{a1.x + b1.y, a1.y - b1.x};
            v[3] = C{a1.x - b1.y, a1.y + b1.x};
        } else {
            v[1] = C{a1.x - b1.y, a1.y + b1.x};
            v[3] = C{a1.x + b1.y, a1.y - b1.x};
        }
    } else {
        using R = decltype(C::x);
        C ev[4] = {v[0], v[2], v[4], v[6]};
        C od[4] = {v[1], v[3], v[5], v[7]};
        pow2_line_fft<4, Dir>(ev);
        pow2_line_fft<4, Dir>(od);
        constexpr R c = R(0.70710678118654752440);
        C t1, t2, t3;
        if constexpr (Dir == fft_direction::forward) {
            t1 = C{c * (od[1].x + od[1].y), c * (od[1].y - od[1].x)};
            t2 = C{od[2].y, -od[2].x};
            t3 = C{c * (od[3].y - od[3].x), c * (-od[3].y - od[3].x)};
        } else {
            t1 = C{c * (od[1].x - od[1].y), c * (od[1].y + od[1].x)};
            t2 = C{-od[2].y, od[2].x};
            t3 = C{c * (-od[3].x - od[3].y), c * (od[3].x - od[3].y)};
        }
        v[0] = C{ev[0].x + od[0].x, ev[0].y + od[0].y};
        v[4] = C{ev[0].x - od[0].x, ev[0].y - od[0].y};
        v[1] = C{ev[1].x + t1.x, ev[1].y + t1.y};
        v[5] = C{ev[1].x - t1.x, ev[1].y - t1.y};
        v[2] = C{ev[2].x + t2.x, ev[2].y + t2.y};
        v[6] = C{ev[2].x - t2.x, ev[2].y - t2.y};
        v[3] = C{ev[3].x + t3.x, ev[3].y + t3.y};
        v[7] = C{ev[3].x - t3.x, ev[3].y - t3.y};
    }
}

template <int N, int Arch, fft_direction Dir, class C>
__device__ __forceinline__ void line_fft(C* p, int stride) {
    if constexpr (N <= 1) {
        (void)p;
        (void)stride;
    } else if (stride == 1) {
        pow2_line_fft<N, Dir>(p);
    } else {
        C v[N];
#pragma unroll
        for (int e = 0; e < N; ++e) v[e] = p[e * stride];
        pow2_line_fft<N, Dir>(v);
#pragma unroll
        for (int e = 0; e < N; ++e) p[e * stride] = v[e];
    }
}
#else
template <int N, int Arch, cufftdx::fft_direction Dir, class C>
using ThreadFFT = decltype(cufftdx::Size<N>() + cufftdx::Precision<decltype(C::x)>() +
                           cufftdx::Type<cufftdx::fft_type::c2c>() + cufftdx::Direction<Dir>() +
                           cufftdx::Thread() + cufftdx::SM<Arch>());

template <int N, int Arch, cufftdx::fft_direction Dir, class C>
__device__ __forceinline__ void line_fft(C* p, int stride) {
    using F = ThreadFFT<N, Arch, Dir, C>;
    typename F::value_type v[F::storage_size];
#pragma unroll
    for (int e = 0; e < N; ++e) { v[e].x = p[e * stride].x; v[e].y = p[e * stride].y; }
    F().execute(v);
#pragma unroll
    for (int e = 0; e < N; ++e) { p[e * stride].x = v[e].x; p[e * stride].y = v[e].y; }
}
#endif

// Pass line l of TR resident rows with n lines per row -> (row j, line li).  From 8 rows up
// the row runs fastest: the 8 threads of a 16-byte shared-memory phase then take one line
// offset in 8 rows, RS apart, and RS is odd, so they hit 8 distinct bank groups on every grid.
// Line-fastest puts the phase on lines li*d apart, one bank group whenever 8 | d: 8x8x1's y
// pass (d = ny) was 8-way, 70% of the shared wavefronts of mode 2 at the CrI3 BSE shape.
// Which thread runs a line does not change the line's arithmetic.  Fewer rows: line fastest.
template <int TR>
__device__ __forceinline__ void line_of(int l, int n, int& j, int& li) {
    if constexpr (TR >= 8) { j = l % TR; li = l / TR; }
    else { j = l / n; li = l % n; }
}

// The 3-D transform of TR resident padded rows (bank row j at bank + j*RS), axes z, y, x, one
// thread FFT per line, lines dealt to threads tid = 0..nthr-1; each pass that runs ends with
// sync() (a length-1 axis writes nothing), so the transform ends synchronised whenever it wrote.
// TR is the plan's tr, a compile-time constant of the embedded program (as the family's rows per
// block).  The block form (every thread, __syncthreads) is the family's; a warp group of a block
// (the BSE outer decode's ping-pong) passes its own thread index, size and named barrier.  Which
// thread runs a line does not change the line's arithmetic.
struct BlockSync {
    __device__ void operator()() const { __syncthreads(); }
};
// One axis pass of transform3 (AX 2 = z, 1 = y, 0 = x) over TR resident padded rows, row j at
// bank + j * RSTR (RSTR: G::RS for adjacent rows; a mode that transforms every GRP-th row of its
// tile passes GRP * G::RS), lines dealt as transform3 deals them; ends with sync() when the axis has
// more than one point.  A fused tile (m7f, m11f) calls the passes it does not fuse with its Mid.
template <int NX, int NY, int NZ, int TR, int Arch, fft_direction Dir, int AX, int RSTR = Geo<NX, NY, NZ>::RS,
          class C, class Sync>
__device__ __forceinline__ void axis_pass(C* bank, int tid, int nthr, const Sync& sync) {
    using G = Geo<NX, NY, NZ>;
    constexpr int N = AX == 2 ? NZ : (AX == 1 ? NY : NX), n = NX * NY * NZ / N;   // n: lines per row
    if constexpr (N > 1) {
        int j, li;
#if defined(LRX_KBOX_NO_UNROLL_DFT) && LRX_KBOX_NO_UNROLL_DFT
#pragma unroll 1
#endif
        for (int l = tid; l < TR * n; l += nthr) {
            line_of<TR>(l, n, j, li);
            C* r = bank + j * RSTR;
            if constexpr (AX == 2) line_fft<NZ, Arch, Dir>(r + li * G::ZP, 1);
            else if constexpr (AX == 1) line_fft<NY, Arch, Dir>(r + (li / NZ) * NY * G::ZP + li % NZ, G::ZP);
            else line_fft<NX, Arch, Dir>(r + G::plane_at(li), NY * G::ZP);
        }
        sync();
    }
}
template <int NX, int NY, int NZ, int TR, int Arch, fft_direction Dir, int AX, int RSTR = Geo<NX, NY, NZ>::RS,
          class C>
__device__ __forceinline__ void axis_pass(C* bank) {
    axis_pass<NX, NY, NZ, TR, Arch, Dir, AX, RSTR>(bank, (int)threadIdx.x, (int)blockDim.x, BlockSync{});
}
template <int NX, int NY, int NZ, int TR, int Arch, fft_direction Dir, int RSTR = Geo<NX, NY, NZ>::RS,
          class C, class Sync>
__device__ void transform3(C* bank, int tid, int nthr, const Sync& sync) {
    axis_pass<NX, NY, NZ, TR, Arch, Dir, 2, RSTR>(bank, tid, nthr, sync);
    axis_pass<NX, NY, NZ, TR, Arch, Dir, 1, RSTR>(bank, tid, nthr, sync);
    axis_pass<NX, NY, NZ, TR, Arch, Dir, 0, RSTR>(bank, tid, nthr, sync);
}
template <int NX, int NY, int NZ, int TR, int Arch, fft_direction Dir, int RSTR = Geo<NX, NY, NZ>::RS, class C>
__device__ void transform3(C* bank) {
    transform3<NX, NY, NZ, TR, Arch, Dir, RSTR>(bank, (int)threadIdx.x, (int)blockDim.x, BlockSync{});
}
// Fused 3-D convolution on a resident padded bank: z-inv, y-inv, optional before_x() hook (e.g.
// cp.async wait for staged V), then per x-line in registers (x-inv -> mid(j, k, v) -> x-fwd),
// then y-fwd, z-fwd.  Eliminates 4 of 14 shared-memory sweeps and 2 barriers relative to separate
// transform3(inv) + mid + transform3(fwd); mathematically identical on every line.
template <int NX, int NY, int NZ, int TR, int Arch, int RSTR = Geo<NX, NY, NZ>::RS,
          class C, class Mid, class BeforeX, class Sync>
__device__ void conv3_fused_x(C* bank, const Mid& mid, const BeforeX& before_x, int tid, int nthr,
                              const Sync& sync) {
    using G = Geo<NX, NY, NZ>;
    axis_pass<NX, NY, NZ, TR, Arch, fft_direction::inverse, 2, RSTR>(bank, tid, nthr, sync);
    axis_pass<NX, NY, NZ, TR, Arch, fft_direction::inverse, 1, RSTR>(bank, tid, nthr, sync);
    before_x();
    constexpr int n = NY * NZ;
    int j, li;
    for (int l = tid; l < TR * n; l += nthr) {
        line_of<TR>(l, n, j, li);
        C* p = bank + j * RSTR + G::plane_at(li);
        C v[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * G::ZP];
        if constexpr (NX > 1) line_fft<NX, Arch, fft_direction::inverse>(v, 1);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) v[kx] = mid(j, kx * n + li, v[kx]);
        if constexpr (NX > 1) line_fft<NX, Arch, fft_direction::forward>(v, 1);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) p[kx * NY * G::ZP] = v[kx];
    }
    sync();
    axis_pass<NX, NY, NZ, TR, Arch, fft_direction::forward, 1, RSTR>(bank, tid, nthr, sync);
    axis_pass<NX, NY, NZ, TR, Arch, fft_direction::forward, 2, RSTR>(bank, tid, nthr, sync);
}
struct NoOp {
    __device__ __forceinline__ void operator()() const {}
};
template <int NX, int NY, int NZ, int TR, int Arch, int RSTR = Geo<NX, NY, NZ>::RS,
          class C, class Mid, class Sync>
__device__ void conv3_fused_x(C* bank, const Mid& mid, int tid, int nthr, const Sync& sync) {
    conv3_fused_x<NX, NY, NZ, TR, Arch, RSTR>(bank, mid, NoOp{}, tid, nthr, sync);
}
// The (ky, kz) plane passes of a split arm's TP plane columns (column t at sm + t * PR): the z lines,
// a barrier, the y lines, a barrier (both barriers also where an axis is 1).
template <int NX, int NY, int NZ, int TP, int Arch, fft_direction Dir, class C>
__device__ __forceinline__ void plane_zy(C* sm) {
    using G = Geo<NX, NY, NZ>;
#if LRX_KBOX_DIRECT_DFT
    if constexpr (NY == NZ && NY > 8) {
        // Square plane with N > 8: fold Z (pass 0) and Y (pass 1) into one unroll-1 loop so
        // hipRTC/LLVM compiles line_fft<NY> once instead of twice per plane kernel.
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int elem_stride = pass == 0 ? 1 : G::ZP;
            const int line_stride = pass == 0 ? G::ZP : 1;
            int j, li;
#pragma unroll 1
            for (int l = threadIdx.x; l < TP * NY; l += blockDim.x) {
                line_of<TP>(l, NY, j, li);
                line_fft<NY, Arch, Dir>(sm + j * G::PR + li * line_stride, elem_stride);
            }
            __syncthreads();
        }
        return;
    }
#endif
    if constexpr (NZ > 1) {
        int j, li;
#pragma unroll 1
        for (int l = threadIdx.x; l < TP * NY; l += blockDim.x) {
            line_of<TP>(l, NY, j, li);
            line_fft<NZ, Arch, Dir>(sm + j * G::PR + li * G::ZP, 1);
        }
    }
    __syncthreads();
    if constexpr (NY > 1) {
        int j, li;
#pragma unroll 1
        for (int l = threadIdx.x; l < TP * NZ; l += blockDim.x) {
            line_of<TP>(l, NZ, j, li);
            line_fft<NY, Arch, Dir>(sm + j * G::PR + li, G::ZP);
        }
    }
    __syncthreads();
}

// ---- the fused tiles' pair order and tables (CUDA & ROCm modes 7 and 11) ----------------------
// Pair q of nrow block rows x my right centroids in blocks of kOBX rows x kOBY right centroids, the
// right centroid fastest -> (row r from the first live row, right centroid y).  A symmetry star's
// sources are the pair's orbit images, so the blocks of a wave of tiles share their parent sources
// in L2.  Which pairs share a tile changes no pair's arithmetic.
constexpr int kOBX = 16, kOBY = 32;
__device__ __forceinline__ void orbit_pair(long long q, int nrow, int my, int& r, int& y) {
    const long long stripe = (long long)kOBX * my, rb = q / stripe;
    const int r0 = int(rb * kOBX), h = min(kOBX, nrow - r0);
    const long long rem = q - rb * stripe, blk = (long long)h * kOBY;
    const int cbk = int(rem / blk), c0 = cbk * kOBY, w = min(kOBY, my - c0);
    const int rem2 = int(rem - (long long)cbk * blk);
    r = r0 + rem2 / w;
    y = c0 + rem2 % w;
}
// A tile pair, formed once per tile: left centroid, right centroid, block row, flags (bit 0 live,
// bit 1 a real source pair).
struct PairInfo { int xx, yy, rx, flags; };
// NS consecutive int32 table entries (aligned 8/16-byte read-only loads for NS = 2/4:
// the merged endpoint tables are (nk, m*NS) with the NS slots of a centroid adjacent).
template <int NS>
__device__ __forceinline__ void load_ns(const int* __restrict__ p, int (&v)[NS]) {
#if !LRX_KBOX_DIRECT_DFT
    if constexpr (NS == 2) {
        const int2 q = __ldg(reinterpret_cast<const int2*>(p));
        v[0] = q.x; v[1] = q.y;
    } else if constexpr (NS == 4) {
        const int4 q = __ldg(reinterpret_cast<const int4*>(p));
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
    } else {
#pragma unroll
        for (int c = 0; c < NS; ++c) v[c] = __ldg(p + c);
    }
#else
    if constexpr (NS == 2) {
        const int2 q = *reinterpret_cast<const int2*>(p);
        v[0] = q.x; v[1] = q.y;
    } else if constexpr (NS == 4) {
        const int4 q = *reinterpret_cast<const int4*>(p);
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
    } else {
#pragma unroll
        for (int c = 0; c < NS; ++c) v[c] = p[c];
    }
#endif
}

// The staged tile as a direct Load writes it: v(k, j) is element k of tile column j.
template <int NX, int NY, int NZ, class C>
struct BankView {                       // single arm: k over the whole box
    C* bank;
    __device__ C& operator()(int k, int j) const {
        return bank[j * Geo<NX, NY, NZ>::RS + Geo<NX, NY, NZ>::at(k)];
    }
};
template <int NX, int NY, int NZ, class C>
struct PlaneView {                      // plane pass: k in plane kx only
    C* sm;
    int kx;
    __device__ C& operator()(int k, int j) const {
        using G = Geo<NX, NY, NZ>;
        return sm[j * G::PR + G::plane_at(k - kx * NY * NZ)];
    }
};

// Stage columns [col0, col0 + tr) into the bank.  A Load with kDirect writes the tile itself,
// block-cooperatively: ld.direct(view, k0, k1, col0, width, ncols) sets view(k, j) for k in
// [k0, k1) and j < width, zero where col0 + j >= ncols (a gathered, mixed load such as the
// Green unfold's U G U^dagger over a spin group; no cp.async).  Otherwise element (k, col)
// comes from ld.stage(k, col) (a global pointer) by cp.async, columns past ncols zero; then,
// when the Load has a finish step, bank = ld.finish(k, col, bank) in place.  Consecutive
// threads take consecutive columns.  Every Load declares kDirect and kFinish.
template <int NX, int NY, int NZ, int TR, class C, class Load>
__device__ void stage_tile(C* bank, long long col0, long long ncols, const Load& ld) {
    using G = Geo<NX, NY, NZ>;
    constexpr int tr = TR;
    if constexpr (Load::kDirect) {
        ld.direct(BankView<NX, NY, NZ, C>{bank}, 0, G::NK, col0, tr, ncols);
    } else {
        for (int i = threadIdx.x; i < tr * G::NK; i += blockDim.x) {
            const int j = i % tr, k = i / tr;
            C* dst = bank + j * G::RS + G::at(k);
            if (col0 + j < ncols) cp_async<sizeof(C)>(dst, ld.stage(k, col0 + j));
            else { dst->x = 0; dst->y = 0; }
        }
        cp_async_commit();
        cp_async_wait_all();
    }
    __syncthreads();
    if constexpr (!Load::kDirect && Load::kFinish) {
        for (int i = threadIdx.x; i < tr * G::NK; i += blockDim.x) {
            const int j = i % tr, k = i / tr;
            if (col0 + j < ncols) {
                C* e = bank + j * G::RS + G::at(k);
                *e = ld.finish(k, col0 + j, *e);
            }
        }
        __syncthreads();
    }
}

// bank = mid(k, col, bank) on the resident tile (single-pass Mid, columns independent).
template <int NX, int NY, int NZ, int TR, class C, class Mid>
__device__ void mid_tile(C* bank, long long col0, long long ncols, const Mid& mid) {
    using G = Geo<NX, NY, NZ>;
    constexpr int tr = TR;
    for (int i = threadIdx.x; i < tr * G::NK; i += blockDim.x) {
        const int j = i % tr, k = i / tr;
        if (col0 + j < ncols) {
            C* e = bank + j * G::RS + G::at(k);
            *e = mid(k, col0 + j, *e);
        }
    }
    __syncthreads();
}

// Group Mid on the resident tile: GROUP consecutive columns form one group (TR % GROUP == 0; the
// plan's tr counts groups, so a tile never splits one).  One thread per (group, k), consecutive
// threads on consecutive groups, calls mid.group(k, g, get) (g = the group's global index) with
// get(q) a reference to the group's column q at k in the bank: the Mid reads what it needs when
// it needs it (no GROUP-wide register array) and writes what it changes, e.g. a spin-group mix,
// or a reduction that leaves the tile (mode 11 accumulates chi_R).
// kFastK = true puts consecutive threads on consecutive k of one group instead (a Mid that reads
// many group columns: the pairs-fastest order puts a 16-byte phase's threads GROUP padded columns
// apart, which is one bank group whenever GROUP * RS * 16 B is a multiple of 128).
template <int NX, int NY, int NZ, int TR, int GROUP, bool kSync = true, bool kFastK = false, class C, class Mid>
__device__ void mid_group_tile(C* bank, long long col0, long long ncols, const Mid& mid) {
    static_assert(TR % GROUP == 0, "a tile holds whole groups");
    using G = Geo<NX, NY, NZ>;
    constexpr int ng = TR / GROUP;
    for (int i = threadIdx.x; i < ng * G::NK; i += blockDim.x) {
        const int g = kFastK ? i / G::NK : i % ng, k = kFastK ? i % G::NK : i / ng;
        if (col0 + g * GROUP >= ncols) continue;
        mid.group(k, (col0 + g * GROUP) / GROUP,
                  [&](int q) -> C& { return bank[(g * GROUP + q) * G::RS + G::at(k)]; });
    }
    if constexpr (kSync) __syncthreads();              // kSync = false: the caller syncs before reuse
}

// st.put(k, col, bank) for every stored element (the Store decides the row map and the scale).
template <int NX, int NY, int NZ, int TR, class C, class Store>
__device__ void store_tile(const C* bank, long long col0, long long ncols, const Store& st) {
    using G = Geo<NX, NY, NZ>;
    constexpr int tr = TR;
    for (int i = threadIdx.x; i < tr * G::NK; i += blockDim.x) {
        const int j = i % tr, k = i / tr;
        if (col0 + j < ncols) st.put(k, col0 + j, bank[j * G::RS + G::at(k)]);
    }
    __syncthreads();
}

// The output pass's zeros: st.put(k, c, 0) for every column c of [0, ncols) outside lv's [b, e)
// (nothing without lv.zero), grid-wide; the pass itself writes only [b, e).
template <int NK, class C, class Store>
__device__ void zero_dead(long long ncols, const Live& lv, const Store& st) {
    if (!lv.zero) return;
    const long long b = lv.b(), n = lv.e(ncols) - b, nd = ncols - n;
    if (nd <= 0) return;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nd * NK;
         i += (long long)gridDim.x * blockDim.x) {
        const long long d = i % nd;
        st.put(int(i / nd), d < b ? d : d + n, C{});
    }
}

// store_tile with k fastest across threads: a k-MINOR Store (element (col, k) at col*NK + k)
// writes one contiguous run per column.  The same elements and values as store_tile.
template <int NX, int NY, int NZ, int TR, class C, class Store>
__device__ void store_tile_kfast(const C* bank, long long col0, long long ncols, const Store& st) {
    using G = Geo<NX, NY, NZ>;
    constexpr int tr = TR;
    for (int i = threadIdx.x; i < tr * G::NK; i += blockDim.x) {
        const int k = i % G::NK, j = i / G::NK;
        if (col0 + j < ncols) st.put(k, col0 + j, bank[j * G::RS + G::at(k)]);
    }
    __syncthreads();
}

// ---- split arm ------------------------------------------------------------------------------
// Non-temporal (SLC) 16B/8B complex store on AMDGCN for write-only outputs & streaming scratch
// buffers much larger than L2 so writes do not evict live parent tiles and symmetry tables.
#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
typedef double lrx_kbox_v2f64 __attribute__((ext_vector_type(2), __may_alias__));
typedef float  lrx_kbox_v2f32 __attribute__((ext_vector_type(2), __may_alias__));
static_assert(sizeof(lrx_kbox_v2f64) == 16 && alignof(lrx_kbox_v2f64) == 16,
              "lrx_kbox_v2f64 must be 16B-aligned");
static_assert(sizeof(lrx_kbox_v2f32) == 8 && alignof(lrx_kbox_v2f32) == 8,
              "lrx_kbox_v2f32 must be 8B-aligned");
#endif
template <class C>
__device__ __forceinline__ void store_nt(C* p, C v) {
#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(C) == 16 && alignof(C) >= 16 && sizeof(decltype(C::x)) == 8) {
        const lrx_kbox_v2f64 vec = {static_cast<double>(v.x), static_cast<double>(v.y)};
        __builtin_nontemporal_store(vec, reinterpret_cast<lrx_kbox_v2f64*>(p));
    } else if constexpr (sizeof(C) == 8 && alignof(C) >= 8 && sizeof(decltype(C::x)) == 4) {
        const lrx_kbox_v2f32 vec = {static_cast<float>(v.x), static_cast<float>(v.y)};
        __builtin_nontemporal_store(vec, reinterpret_cast<lrx_kbox_v2f32*>(p));
    } else {
        *p = v;
    }
#else
    *p = v;
#endif
}

// Plain k-leading access to the intermediate buffer between split passes.
// NT = true issues non-temporal (SLC) stores on AMDGCN to protect L2 working sets.
template <class C, bool NT = false>
struct Plain {
    static constexpr bool kDirect = false, kFinish = false;
    C* p;
    long long ncols;
    __device__ const C* stage(int k, long long col) const { return p + (long long)k * ncols + col; }
    __device__ void put(int k, long long col, C v) const {
        if constexpr (NT) store_nt(p + (long long)k * ncols + col, v);
        else p[(long long)k * ncols + col] = v;
    }
};
// k-minor access: element (k, col) at col * nk + k, one contiguous run per column (what a
// column-resident pass stages).
template <class C, bool NT = false>
struct PlainK {
    static constexpr bool kDirect = false, kFinish = false;
    C* p;
    long long nk;
    __device__ const C* stage(int k, long long col) const { return p + col * nk + k; }
    __device__ void put(int k, long long col, C v) const {
        if constexpr (NT) store_nt(p + col * nk + k, v);
        else p[col * nk + k] = v;
    }
};

// Plane pass: for each (kx, tile of TP columns) the (ky, kz) plane of every column in padded
// shared memory (smem: TP * PR elements), the y/z transforms, then st.put.  Load/Store as above;
// in place is allowed (a block writes only what it staged).  KMINOR: the store runs k fastest
// (a k-minor Store such as PlainK writes one run per column).  lv: as Live.  TILEMAJOR: a tile's NX
// planes run together (consecutive blocks), so a gathered Load's star members, which sit on other
// planes, find their parent sources in L2 (mode 7's gather at 20^3: DRAM 1.46 -> 1.15 GB, 1.05x).
template <int NX, int NY, int NZ, int Arch, fft_direction Dir, int TP, bool KMINOR = false,
          bool TILEMAJOR = false, class C, class Load, class Store>
__device__ void plane_pass(C* sm, long long ncols, const Load& ld, const Store& st, const Live& lv = Live{}) {
    using G = Geo<NX, NY, NZ>;
    const long long b = lv.b(), e = lv.e(ncols), nct = (e - b + TP - 1) / TP;
    for (long long w = blockIdx.x; w < (long long)NX * nct; w += gridDim.x) {
        const int kx = int(TILEMAJOR ? w % NX : w / nct);
        const long long c0 = b + (TILEMAJOR ? w / NX : w % nct) * TP;
        __syncthreads();
        if constexpr (Load::kDirect) {
            ld.direct(PlaneView<NX, NY, NZ, C>{sm, kx}, kx * NY * NZ, (kx + 1) * NY * NZ, c0, TP, e);
        } else {
            for (int i = threadIdx.x; i < NY * NZ * TP; i += blockDim.x) {
                const int t = i % TP, p = i / TP, k = kx * NY * NZ + p;
                C* dst = sm + t * G::PR + G::plane_at(p);
                if (c0 + t < e) cp_async<sizeof(C)>(dst, ld.stage(k, c0 + t));
                else { dst->x = 0; dst->y = 0; }
            }
            cp_async_commit();
            cp_async_wait_all();
        }
        __syncthreads();
        if constexpr (!Load::kDirect && Load::kFinish) {
            for (int i = threadIdx.x; i < NY * NZ * TP; i += blockDim.x) {
                const int t = i % TP, p = i / TP;
                if (c0 + t < e) {
                    C* el = sm + t * G::PR + G::plane_at(p);
                    *el = ld.finish(kx * NY * NZ + p, c0 + t, *el);
                }
            }
            __syncthreads();
        }
        plane_zy<NX, NY, NZ, TP, Arch, Dir>(sm);
        for (int i = threadIdx.x; i < NY * NZ * TP; i += blockDim.x) {
            const int t = KMINOR ? i / (NY * NZ) : i % TP, p = KMINOR ? i % (NY * NZ) : i / TP;
            if (c0 + t < e) st.put(kx * NY * NZ + p, c0 + t, sm[t * G::PR + G::plane_at(p)]);
        }
    }
    zero_dead<NX * NY * NZ, C>(ncols, lv, st);
}

// Column-resident pass, the rest of a convolution after an inverse plane pass when one column's
// padded box fits a block (bank: RS elements): per column, stage it from the k-minor y, the x
// lines inverse, then bank = mid(k, col, bank), the forward z, y, x transforms, st.put.  The
// split's pencil, plane and pencil passes on the same lines in the same axis order: bitwise; the
// column stays in shared memory, so y is read once instead of three reads and writes.
template <int NX, int NY, int NZ, int Arch, class C, class Mid, class Store>
__device__ void column_pass(C* bank, C* y, long long ncols, const Mid& mid, const Store& st, const Live& lv = Live{}) {
    using G = Geo<NX, NY, NZ>;
    const long long e = lv.e(ncols);
    for (long long col = lv.b() + blockIdx.x; col < e; col += gridDim.x) {
        stage_tile<NX, NY, NZ, 1>(bank, col, ncols, PlainK<C>{y, G::NK});
        for (int l = threadIdx.x; l < NY * NZ; l += blockDim.x) {
            C* p = bank + G::plane_at(l);
            if constexpr (NX > 1) line_fft<NX, Arch, fft_direction::inverse>(p, NY * G::ZP);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) p[kx * NY * G::ZP] = mid(kx * NY * NZ + l, col, p[kx * NY * G::ZP]);
        }
        __syncthreads();
        transform3<NX, NY, NZ, 1, Arch, fft_direction::forward>(bank);
        store_tile<NX, NY, NZ, 1>(bank, col, ncols, st);
    }
    zero_dead<G::NK, C>(ncols, lv, st);
}

// Pencil pass, columns independent: per (ky, kz, col) the x-line in registers,
// inverse . mid . forward (CONV) or the transform in Dir then mid (!CONV), then st.put(k, col, v)
// (in place on the intermediate unless the Store maps elsewhere).  !CONV with an inverse Dir and
// a multiplying mid is the first half of a convolution; with a scaling mid, a pass's last axis.
template <int NX, int NY, int NZ, int Arch, bool CONV, fft_direction Dir, class C, class Mid,
          class Store>
__device__ void pencil_pass(C* y, long long ncols, const Mid& mid, const Store& st, const Live& lv = Live{}) {
    const long long b = lv.b(), n = lv.e(ncols) - b, total = (long long)NY * NZ * n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long p = i / n, col = b + i % n;
        C v[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) v[kx] = y[((long long)kx * NY * NZ + p) * ncols + col];
        if constexpr (CONV) {
            if constexpr (NX > 1) line_fft<NX, Arch, fft_direction::inverse>(v, 1);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = mid(int(kx * NY * NZ + p), col, v[kx]);
            if constexpr (NX > 1) line_fft<NX, Arch, fft_direction::forward>(v, 1);
        } else {
            if constexpr (NX > 1) line_fft<NX, Arch, Dir>(v, 1);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = mid(int(kx * NY * NZ + p), col, v[kx]);
        }
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) st.put(int(kx * NY * NZ + p), col, v[kx]);
    }
    zero_dead<NX * NY * NZ, C>(ncols, lv, st);
}
template <int NX, int NY, int NZ, int Arch, bool CONV, fft_direction Dir, class C, class Mid>
__device__ void pencil_pass(C* y, long long ncols, const Mid& mid, const Live& lv = Live{}) {
    pencil_pass<NX, NY, NZ, Arch, CONV, Dir>(y, ncols, mid, Plain<C>{y, ncols}, lv);
}

// Group pencil pass (a Mid that mixes GROUP columns, e.g. the Lorentz vertex sum over a spin group,
// or a pair's trace): the group's GROUP columns are consecutive lanes of one warp (GROUP | kWarp), so
// they meet by warp shuffles and nothing is staged.  Block work item: one (ky, kz) plane point p and
// the block's NT / GROUP consecutive instances; lane (instance, member) reads its column's x-line
// (consecutive lanes on consecutive columns of y), inverse-transforms it in registers, and per kx
// sets v[kx] = mid.value(k, inst, member, get), get(q) being member q's value at that kx (every lane
// calls it: the shuffles stay warp-wide; inst is clamped to a live instance).  Then
// mid.finish(p, inst, member, live, v) stores the line.  A block-wide stage of the group's values
// held one block of 2-8 warps per SM on 16^3-20^3 grids (sandbox claims 3077, 3080).
template <int NX, int NY, int NZ, int Arch, int GROUP, int NT, class C, class Mid>
__device__ void pencil_group_warp_pass(const C* y, long long ncols, long long n_inst, const Mid& mid,
                                       const Live& lv = Live{}) {   // lv in instances
    static_assert(kWarp % GROUP == 0 && NT % kWarp == 0, "a group's columns share one warp");
    constexpr int CPB = NT / GROUP;
    constexpr long long PL = (long long)NY * NZ;
    const int member = (int)(threadIdx.x % GROUP), base = (int)(threadIdx.x % kWarp) - member;
    // Work items over the live instances [lo, hi) only (a skip inside the loop spilled the vertex
    // pencil); which lanes share a warp does not change an instance's arithmetic.
    const long long lo = lv.b(), hi = lv.e(n_inst);
    const long long nit = (hi - lo + CPB - 1) / CPB;
    for (long long w = blockIdx.x; w < PL * nit; w += gridDim.x) {
        const long long p = w / nit, inst = lo + (w % nit) * CPB + threadIdx.x / GROUP;
        const bool live = inst < hi;
        const long long col = inst * GROUP + member;
        C v[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) {
            if (live) v[kx] = y[((long long)kx * PL + p) * ncols + col];
            else { v[kx].x = 0; v[kx].y = 0; }
        }
        if constexpr (NX > 1) line_fft<NX, Arch, fft_direction::inverse>(v, 1);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) {
            const C own = v[kx];
            const auto get = [&](int q) { return lane_read(own, base + q); };
            v[kx] = mid.value(int(kx * PL + p), live ? inst : 0, member, get);   // this kx's shuffles are done
        }
        mid.finish(p, inst, member, live, v);
    }
}

#if !LRX_KBOX_DIRECT_DFT
// Warp-shuffle register-resident 3-D FFT for power-of-2 grids with NK <= 64 and axes <= 8
// (shared by kconv_outer REG_MODE==2 and kconv_mathdx Mode 1 register path).
// Each sub-warp of S_LANE = NK / E_REG lanes holds one complete 3-D box in E_REG = max(NX,NY,NZ)
// registers per lane (BPW = 32 / S_LANE boxes per warp), executing Z -> Y -> X cuFFTDx Thread
// FFTs with 0 SMEM and 0 __syncthreads() via split-.x/.y 1-bit butterfly warp shuffles.
template <int NX, int NY, int NZ, int Arch>
struct WarpFft3D {
    __host__ __device__ static constexpr int ilog2_ct(int n) {
        int r = 0;
        while ((1 << r) < n) ++r;
        return r;
    }
    __host__ __device__ static constexpr int max3_ct(int a, int b, int c) {
        return (a > b ? (a > c ? a : c) : (b > c ? b : c));
    }
    static constexpr int NK = NX * NY * NZ;
    static constexpr int E_REG = max3_ct(NX, NY, NZ);
    static constexpr int S_LANE = NK / E_REG;
    static constexpr int LOG_E = ilog2_ct(E_REG);
    static constexpr int LOG_S = ilog2_ct(S_LANE);
    static constexpr int BPW = 32 / S_LANE;
    static constexpr int LX = ilog2_ct(NX), LY = ilog2_ct(NY), LZ = ilog2_ct(NZ);
    static constexpr bool BANK_YXZ = (LZ >= LY);

    struct BitMap { int reg[3]; int lane[4]; };
    struct AxisSwap {
        int w;
        int lane_pos[3];
        int pre_perm[8], inv_pre[8], post_perm[8], inv_post[8];
        BitMap after;
    };
    struct SwizPlan { int n; int bit[4]; };

    // Bank k-index permutation: Z in high bits (loaded directly into registers for Z pass) and
    // Y/X in low lane bits so after Z->Y->X, bit 0 stays in `lane` (16-byte aligned V swizzle).
    __device__ __forceinline__ static int bank_k(int k) {
        const int kz = k & (NZ - 1);
        const int ky = (k >> LZ) & (NY - 1);
        const int kx = k >> (LY + LZ);
        if constexpr (BANK_YXZ) return (kz << (LX + LY)) | (kx << LY) | ky;
        else                    return (kz << (LX + LY)) | (ky << LX) | kx;
    }

    __host__ __device__ static constexpr BitMap init_bitmap() {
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

    __host__ __device__ static constexpr AxisSwap plan_bring(BitMap cur, int ax_lo, int ax_len) {
        AxisSwap sp{0, {0, 0, 0}, {0,1,2,3,4,5,6,7}, {0,1,2,3,4,5,6,7},
                    {0,1,2,3,4,5,6,7}, {0,1,2,3,4,5,6,7}, cur};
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
    __host__ __device__ static constexpr AxisSwap sw_step() {
        constexpr AxisSwap sw_z = plan_bring(init_bitmap(), 0, LZ);
        if constexpr (STEP == 0) return sw_z;
        constexpr AxisSwap sw_y = plan_bring(sw_z.after, LZ, LY);
        if constexpr (STEP == 1) return sw_y;
        return plan_bring(sw_y.after, LY + LZ, LX);
    }
    __host__ __device__ static constexpr BitMap bm_mid_ct() { return sw_step<2>().after; }

    __host__ __device__ static constexpr int reg_k(BitMap bm, int e) {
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

    __host__ __device__ static constexpr SwizPlan v_swiz_plan() {
        constexpr BitMap bm = bm_mid_ct();
        SwizPlan sp{0, {0, 0, 0, 0}};
        for (int b = 0; b < 4; ++b) {
            bool in_lane = false;
            for (int p = 0; p < LOG_S; ++p)
                if (bm.lane[p] == b) in_lane = true;
            if (!in_lane) sp.bit[sp.n++] = b;
        }
        return sp;
    }
    __host__ __device__ static constexpr bool v_swiz_valid() {
        constexpr SwizPlan sp = v_swiz_plan();
        for (int d = 0; d < sp.n; ++d)
            if (sp.bit[d] <= 0 || sp.bit[d] >= LX + LY + LZ) return false;
        return true;
    }
    __device__ __forceinline__ static int v_swiz(int j) {
        constexpr SwizPlan sp = v_swiz_plan();
        int x = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d)
            if (d < sp.n) x |= (((j >> d) & 1) << sp.bit[d]);
        return x;
    }

    template <int N_ELEM, int STRIDE, int MASK, class C>
    __device__ __forceinline__ static void butterfly_stage(C* p, int sl) {
        using R = decltype(C::x);
        const bool b = (sl & MASK) != 0;
#pragma unroll
        for (int i = 0; i < N_ELEM; i += 2 * STRIDE) {
#pragma unroll
            for (int k = 0; k < STRIDE; ++k) {
                const int a = i + k, c = a + STRIDE;
                const R sx = b ? p[a].x : p[c].x;
                const R rx = __shfl_xor_sync(0xffffffffu, sx, MASK);
                if (b) p[a].x = rx; else p[c].x = rx;
            }
        }
#pragma unroll
        for (int i = 0; i < N_ELEM; i += 2 * STRIDE) {
#pragma unroll
            for (int k = 0; k < STRIDE; ++k) {
                const int a = i + k, c = a + STRIDE;
                const R sy = b ? p[a].y : p[c].y;
                const R ry = __shfl_xor_sync(0xffffffffu, sy, MASK);
                if (b) p[a].y = ry; else p[c].y = ry;
            }
        }
    }

    template <int W, int M0, int M1, int M2, class C>
    __device__ __forceinline__ static void warp_swap_mask(C (&r)[E_REG], int sl) {
        if constexpr (W == 1) {
#pragma unroll
            for (int g = 0; g < E_REG; g += 2) butterfly_stage<2, 1, M0>(r + g, sl);
        } else if constexpr (W == 2) {
#pragma unroll
            for (int g = 0; g < E_REG; g += 4) {
                butterfly_stage<4, 1, M0>(r + g, sl);
                butterfly_stage<4, 2, M1>(r + g, sl);
            }
        } else if constexpr (W == 3) {
            butterfly_stage<8, 1, M0>(r, sl);
            butterfly_stage<8, 2, M1>(r, sl);
            butterfly_stage<8, 4, M2>(r, sl);
        }
    }

    __host__ __device__ static constexpr bool perm_is_id(const int (&p)[8]) {
        for (int e = 0; e < E_REG; ++e) if (p[e] != e) return false;
        return true;
    }

    template <class C>
    __device__ __forceinline__ static void permute_reg(C (&r)[E_REG], const int (&p)[8]) {
        C t[E_REG];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) t[e] = r[p[e]];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) r[e] = t[e];
    }

    template <int STEP, bool INV, class C>
    __device__ __forceinline__ static void bring_impl(C (&r)[E_REG], int sl) {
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
            warp_swap_mask<sp.w, m0, m1, m2>(r, sl);
        }
        if constexpr (!INV) {
            if constexpr (!perm_is_id(sp.post_perm)) permute_reg(r, sp.post_perm);
        } else {
            if constexpr (!perm_is_id(sp.inv_pre)) permute_reg(r, sp.inv_pre);
        }
    }

    template <int N, fft_direction Dir, class C>
    __device__ __forceinline__ static void run_axis(C (&r)[E_REG]) {
        if constexpr (N > 1) {
#pragma unroll
            for (int g = 0; g < E_REG; g += N) {
#if defined(LRX_M1_NO_CUFFTDX)
                pow2_line_fft<N, Dir>(r + g);
#else
                line_fft<N, Arch, Dir>(r + g, 1);
#endif
            }
        }
    }

    template <class C>
    __device__ __forceinline__ static void fft_inv(C (&r)[E_REG], int sl) {
        bring_impl<0, false>(r, sl); run_axis<NZ, fft_direction::inverse>(r);
        bring_impl<1, false>(r, sl); run_axis<NY, fft_direction::inverse>(r);
        bring_impl<2, false>(r, sl); run_axis<NX, fft_direction::inverse>(r);
    }

    template <class C>
    __device__ __forceinline__ static void fft_fwd(C (&r)[E_REG], int sl) {
        run_axis<NX, fft_direction::forward>(r); bring_impl<2, true>(r, sl);
        run_axis<NY, fft_direction::forward>(r); bring_impl<1, true>(r, sl);
        run_axis<NZ, fft_direction::forward>(r); bring_impl<0, true>(r, sl);
    }
};
#endif

}  // namespace lrx_kbox
#endif
