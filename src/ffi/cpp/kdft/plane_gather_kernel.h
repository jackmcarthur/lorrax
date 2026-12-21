// plane_gather_kernel.h -- DEVICE SOURCE, run-time compiled by the leg's RTC (common/rtc_build.h); CMake
// embeds it as text (plane_gather_src.h.in) beside the k-box stage's text (cufft/kbox_stage_src.h.in),
// which hipRTC reads as the named header "kbox_stage.cuh" (for its direct-DFT twiddles only).
//
// Mode 10 of docs/architecture/kconv.md (ffi.fft.make_plane_fft_gather, LocalFourierPlan(in_gather=...):
// the route-G plane transform of the zeta fit), the ROCM port of kconv_mathdx_cuda_ffi.cc's kPlaneSrc:
//
//   Y[..., kb, kc] = sum_{b,c} plane[..., b, c] e^{-2 pi i (b kb / n_b + c kc / n_c)},
//   plane = the cylinder F (..., n_col) scattered to its static cells, zero elsewhere,
//
// without writing the zero plane.  The CUDA kernel's design: a block keeps PB whole (n_b, n_c|1) planes
// in LDS; it gathers the occupied rows' cells (gidx, row_of), runs the row transforms on those rows
// only, the column transforms on every column with dead rows read as zero, and stores each plane once,
// coalesced.  An axis n = n1 n2 with gcd(n1, n2) = 1 runs as the Good-Thomas n1 x n2 DFT (index maps,
// no twiddles; ffi.fft.plane_fft_split picks the split), each factor line (<= 40) one register
// Cooley-Tukey step of direct DFTs against the k-box stage's compile-time twiddles (line_fft below).  Two differences from CUDA:
// gfx90a has no asynchronous global -> LDS copy in this subset, so the gather is synchronous (the
// CUDA kernel's cp.async staging is not ported), and the grid is not persistent (grid-stride).
//
// Compile-time constants (keyed): LRX_NB, LRX_NC, LRX_B1, LRX_C1 (splits), LRX_ROWS (occupied rows),
// LRX_PB (planes per block), LRX_NT (threads).
#include "kbox_stage.cuh"

struct alignas(16) lrx_c2 { double x, y; };
struct PlaneGather {                    // the host's PlaneGather (plane_gather_ffi.cc), field for field
    const int* gidx;                    // (rows, n_c): cylinder column of each cell of an occupied row, -1 = empty
    const int* row_of;                  // (rows,): the plane row b of occupied row r
    const int* start;                   // () slab start on F's axis 1
    long long rows, n_col, planes, s_len, n_pg, inner;
};

constexpr int NB = LRX_NB, NC = LRX_NC;
constexpr int B1 = LRX_B1, B2 = NB / B1, C1 = LRX_C1, C2 = NC / C1;
constexpr int LD = NC | 1;              // odd row pitch: the column lines read conflict-free
constexpr int ROWS = LRX_ROWS;
constexpr int PB = LRX_PB;
constexpr int PS = NB * LD, GS = ROWS * NC;

// Good-Thomas when gcd(N1, N2) == 1 (zero twiddles): length-N DFT is the N1 x N2 DFT of
// x[(N2 i1 + N1 i2) mod N], output frequency k at slot(k) = (N2 (k%N1) + N1 (k%N2)) mod N.
// Cooley-Tukey when gcd(N1, N2) > 1 (prime powers 32=8*4, 64=8*8, 81=9*9, 128=16*8, ...):
// pass 1 (N1 along j1*N2 + j2) * exp(-2pi i j2 k1 / N), pass 2 (N2 along k1*N2 + j2),
// output frequency k = k2*N1 + k1 at slot(k) = (k%N1)*N2 + k/N1.
__device__ constexpr bool lrx_coprime(int a, int b) {
    while (b) { int t = a % b; a = b; b = t; }
    return a == 1;
}

template <int N, int N1, int N2>
__device__ __forceinline__ int slot(int k) {
    if constexpr (N2 == 1 || lrx_coprime(N1, N2))
        return (N2 * (k % N1) + N1 * (k % N2)) % N;
    else
        return (k % N1) * N2 + (k / N1);
}

// Inline (sin(2*pi*dot), cos(2*pi*dot)) via exact quadrant reduction 4*dot = q + v
// (v in [-0.5, 0.5]) + degree-17/16 Taylor with Cody-Waite (pi/2)_hi + (pi/2)_lo:
// |err| < 1.2e-16 across [-1e4, 1e4], exact at quarter turns, ~8 VGPRs vs ~38+ for ocml sincospi.
__device__ __forceinline__ void lrx_sincospi2(double dot, double* s_out, double* c_out) {
    const double t = 4.0 * dot;
    const double qd = rint(t);
    const double v = t - qd;
    const double v2 = v * v;
    const long long q = static_cast<long long>(qd);
    double ps = 6.06693573110619553e-12;
    ps = fma(ps, v2, -6.68803510981146768e-10);
    ps = fma(ps, v2,  5.69217292196792668e-08);
    ps = fma(ps, v2, -3.59884323521208518e-06);
    ps = fma(ps, v2,  1.60441184787359829e-04);
    ps = fma(ps, v2, -4.68175413531868832e-03);
    ps = fma(ps, v2,  7.96926262461670476e-02);
    ps = fma(ps, v2, -6.45964097506246282e-01);
    const double s = fma(v, 1.57079632679489656e+00, fma(v, 6.12323399573676604e-17, v * v2 * ps));
    double pc = 6.56596311497947280e-11;
    pc = fma(pc, v2, -6.38660308379185209e-09);
    pc = fma(pc, v2,  4.71087477881817174e-07);
    pc = fma(pc, v2, -2.52020423730606066e-05);
    pc = fma(pc, v2,  9.19260274839426585e-04);
    pc = fma(pc, v2, -2.08634807633529609e-02);
    pc = fma(pc, v2,  2.53669507901048030e-01);
    pc = fma(pc, v2, -1.23370055013616975e+00);
    const double c = fma(pc, v2, 1.0);
    const double r0 = (q & 1LL) ? -s : c;
    const double i0 = (q & 1LL) ?  c : s;
    const double neg = (q & 2LL) ? -1.0 : 1.0;
    *c_out = r0 * neg;
    *s_out = i0 * neg;
}

// One factor pass on one line of length M (N1 on FIRST, else N2) along `base` (element stride es):
// delegates directly to kbox_stage.cuh's O(M log M) line_fft<M> in registers and applies the
// Cooley-Tukey twiddle exp(-2*pi*i * i * e / N) on pass 1 when gcd(N1, N2) > 1.
// `live` (the first column pass only) reads a dead plane row as zero.
template <int N, int N1, int N2, bool FIRST>
__device__ __forceinline__ void pfa_line(lrx_c2* base, int es, int i, const unsigned char* live) {
    constexpr int M = FIRST ? N1 : N2;
    if constexpr (M > 1) {
        constexpr bool pfa = (N2 == 1) || lrx_coprime(N1, N2);
        lrx_c2 v[M];
#pragma unroll
        for (int e = 0; e < M; ++e) {
            const int p = pfa ? (((FIRST ? N2 : N1) * e + (FIRST ? N1 : N2) * i) % N)
                              : (FIRST ? (e * N2 + i) : (i * N2 + e));
            lrx_c2 z{0.0, 0.0};
            if (live == nullptr || live[p]) z = base[p * es];
            v[e] = z;
        }
        lrx_kbox::line_fft<M, 0, lrx_kbox::fft_direction::forward>(v, 1);
#pragma unroll
        for (int e = 0; e < M; ++e) {
            const int p = pfa ? (((FIRST ? N2 : N1) * e + (FIRST ? N1 : N2) * i) % N)
                              : (FIRST ? (e * N2 + i) : (i * N2 + e));
            double rx = v[e].x, ry = v[e].y;
            if constexpr (!pfa && FIRST) {
                if (i > 0 && e > 0) {
                    double sy, cx;
                    lrx_sincospi2(-static_cast<double>(i * e) / static_cast<double>(N), &sy, &cx);
                    const double nx = fma(rx, cx, -(ry * sy));
                    ry = fma(rx, sy, ry * cx);
                    rx = nx;
                }
            }
            base[p * es] = lrx_c2{rx, ry};
        }
    } else {
        (void)base; (void)es; (void)i; (void)live;
    }
}

extern "C" __global__ void __launch_bounds__(LRX_NT)
lrx_plane_fft_gather(const lrx_c2* __restrict__ fin, lrx_c2* __restrict__ yout, PlaneGather g) {
    extern __shared__ lrx_c2 buf[];                  // PB planes of (NB, LD)
    __shared__ unsigned char live[NB];
    __shared__ int rowb[ROWS];
    __shared__ long long foff[PB];
    const int rows = static_cast<int>(g.rows);       // <= ROWS
    for (int b = threadIdx.x; b < NB; b += blockDim.x) live[b] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < rows; r += blockDim.x) { rowb[r] = g.row_of[r]; live[g.row_of[r]] = 1; }
    // Output plane (a, j, r) of Y (A, n_pg, inner) reads F plane (a, start + j, r) of F (A, s_len, inner):
    // the slab F[:, start:start+n_pg] in place (start clamped as lax.dynamic_slice clamps).
    long long st = *g.start;
    st = st < 0 ? 0 : (st > g.s_len - g.n_pg ? g.s_len - g.n_pg : st);
    const long long groups = (g.planes + PB - 1) / PB;
    for (long long gi = blockIdx.x; gi < groups; gi += gridDim.x) {
        const long long p0 = gi * PB;
        const int np = g.planes - p0 < PB ? static_cast<int>(g.planes - p0) : PB;
        if (static_cast<int>(threadIdx.x) < np) {
            const long long plane = p0 + threadIdx.x;
            const long long a = plane / (g.n_pg * g.inner), rem = plane - a * g.n_pg * g.inner;
            foff[threadIdx.x] = ((a * g.s_len + st) * g.inner + rem) * g.n_col;
        }
        __syncthreads();
        // The gather: the occupied rows' cells (an empty cell as zero); dead rows are never read.
        for (int t = threadIdx.x; t < np * GS; t += blockDim.x) {
            const int q = t / GS, u = t - q * GS, r = u / NC;
            if (r >= rows) continue;
            const int col = g.gidx[u];
            buf[q * PS + rowb[r] * LD + (u - r * NC)] = col >= 0 ? fin[foff[q] + col] : lrx_c2{0.0, 0.0};
        }
        __syncthreads();
        // Row transforms (along c) on the occupied rows only.
        for (int l = threadIdx.x; l < np * ROWS * C2; l += blockDim.x) {
            const int q = l / (ROWS * C2), u = l - q * ROWS * C2, r = u / C2;
            if (r >= rows) continue;
            pfa_line<NC, C1, C2, true>(buf + q * PS + rowb[r] * LD, 1, u % C2, nullptr);
        }
        __syncthreads();
        if constexpr (C2 > 1) {
            for (int l = threadIdx.x; l < np * ROWS * C1; l += blockDim.x) {
                const int q = l / (ROWS * C1), u = l - q * ROWS * C1, r = u / C1;
                if (r >= rows) continue;
                pfa_line<NC, C1, C2, false>(buf + q * PS + rowb[r] * LD, 1, u % C1, nullptr);
            }
            __syncthreads();
        }
        // Column transforms (along b) on every column; a dead row loads as zero.
        for (int l = threadIdx.x; l < np * NC * B2; l += blockDim.x) {
            const int q = l / (NC * B2), u = l - q * NC * B2;
            pfa_line<NB, B1, B2, true>(buf + q * PS + u % NC, LD, u / NC, live);
        }
        __syncthreads();
        if constexpr (B2 > 1) {
            for (int l = threadIdx.x; l < np * NC * B1; l += blockDim.x) {
                const int q = l / (NC * B1), u = l - q * NC * B1;
                pfa_line<NB, B1, B2, false>(buf + q * PS + u % NC, LD, u / NC, nullptr);
            }
            __syncthreads();
        }
        // The planes in natural (kb, kc) order, one coalesced store.
        lrx_c2* __restrict__ y = yout + p0 * static_cast<long long>(NB * NC);
        for (int t = threadIdx.x; t < np * NB * NC; t += blockDim.x) {
            const int q = t / (NB * NC), u = t - q * NB * NC, kb = u / NC, kc = u - kb * NC;
            y[t] = buf[q * PS + slot<NB, B1, B2>(kb) * LD + slot<NC, C1, C2>(kc)];
        }
        __syncthreads();
    }
}
