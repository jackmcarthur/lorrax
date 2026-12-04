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
#endif

}  // namespace lrx_kbox

#if defined(__HIPCC_RTC__) && !defined(LRX_KBOX_DIRECT_DFT)
#define LRX_KBOX_DIRECT_DFT 1
#endif
#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
namespace lrx_kbox {

#if LRX_KBOX_DIRECT_DFT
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
// The kdft line transform: out[m] = sum_j in[j] w^(m j), w = exp(-+2 pi i / N), N*N FMAs per line.
// The twiddles are compile-time constants (Tw<N, M>), so after the template unroll each product
// is an FMA against an immediate: no table, no LDS, no barrier.  cos and sin of 2 pi M / N are
// reduced to an octant (exact 0 and +-1 on the axes) and summed as Taylor series on |x| <= pi/4
// (14 terms; error about one ulp), so a twiddle is as accurate as the kdft table's sincospi.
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
}  // namespace dft

template <int N, int Arch, fft_direction Dir, class C>
__device__ __forceinline__ void line_fft(C* p, int stride) {
    using R = decltype(C::x);
    constexpr double sg = Dir == fft_direction::forward ? -1.0 : 1.0;
    R ix[N], iy[N];
#pragma unroll
    for (int e = 0; e < N; ++e) { ix[e] = p[e * stride].x; iy[e] = p[e * stride].y; }
    dft::For<0, N>::run([&](auto m) {
        constexpr int Mo = decltype(m)::value;
        R ax = 0, ay = 0;
        dft::For<0, N>::run([&](auto j) {
            constexpr int J = decltype(j)::value;
            constexpr R wx = R(dft::Tw<N, (Mo * J) % N>::c), wy = R(sg * dft::Tw<N, (Mo * J) % N>::s);
            ax = fma(ix[J], wx, fma(-iy[J], wy, ax));
            ay = fma(ix[J], wy, fma(iy[J], wx, ay));
        });
        p[Mo * stride].x = ax;
        p[Mo * stride].y = ay;
    });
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
// The (ky, kz) plane passes of a split arm's TP plane columns (column t at sm + t * PR): the z lines,
// a barrier, the y lines, a barrier (both barriers also where an axis is 1).
template <int NX, int NY, int NZ, int TP, int Arch, fft_direction Dir, class C>
__device__ __forceinline__ void plane_zy(C* sm) {
    using G = Geo<NX, NY, NZ>;
    if constexpr (NZ > 1) {
        for (int l = threadIdx.x; l < TP * NY; l += blockDim.x)
            line_fft<NZ, Arch, Dir>(sm + (l / NY) * G::PR + (l % NY) * G::ZP, 1);
    }
    __syncthreads();
    if constexpr (NY > 1) {
        for (int l = threadIdx.x; l < TP * NZ; l += blockDim.x)
            line_fft<NY, Arch, Dir>(sm + (l / NZ) * G::PR + l % NZ, G::ZP);
    }
    __syncthreads();
}

// ---- the fused tiles' pair order and tables (CUDA modes 7 and 11) -------------------------------
#if !LRX_KBOX_DIRECT_DFT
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
#endif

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
// Plain k-leading access to the intermediate buffer between split passes.
template <class C>
struct Plain {
    static constexpr bool kDirect = false, kFinish = false;
    C* p;
    long long ncols;
    __device__ const C* stage(int k, long long col) const { return p + (long long)k * ncols + col; }
    __device__ void put(int k, long long col, C v) const { p[(long long)k * ncols + col] = v; }
};
// k-minor access: element (k, col) at col * nk + k, one contiguous run per column (what a
// column-resident pass stages).
template <class C>
struct PlainK {
    static constexpr bool kDirect = false, kFinish = false;
    C* p;
    long long nk;
    __device__ const C* stage(int k, long long col) const { return p + col * nk + k; }
    __device__ void put(int k, long long col, C v) const { p[col * nk + k] = v; }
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

}  // namespace lrx_kbox
#endif
