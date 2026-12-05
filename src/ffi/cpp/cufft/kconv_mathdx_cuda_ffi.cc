// kconv_mathdx_cuda_ffi.cc -- the NVIDIA k-convolution family on nvidia-mathdx.
//
// One fused, one-memory-pass kernel family whose FFTs are the LIBRARY's:
// cuFFTDx thread FFTs (nvidia-mathdx), compiled by NVRTC at run time once per
// (mode, nkx, nky, nkz, ns, CUDA context) and cached in process.  LORRAX
// writes no DFT, no twiddle table and no radix code here; the per-size
// specialisation is the library's, made at JIT time.  Ruling:
// docs/architecture/decisions.md 2026-09-24; layering:
// docs/architecture/kconv.md.
//
// Modes (LRX_MODE of the embedded source; one handler per mode):
//   0 pair    U[kx,ky,kz,col,mu] = s * FFT_k( sum_ab phase_ab
//                 conj(IFFT_k A[k,a,col,mu,b]) * IFFT_k B[k,perm_l a,col,mu,perm_r b] )
//   1 parent  the same contraction with the typed parent load of
//             docs/architecture/kconv.md "Mode 1: the parent-load pair
//             convolution": A/B are raw-parent (p,ns,mu,ns,nu) projectors and
//             the load applies the umklapp phases, the antiunitary conjugation
//             and the open-spin coefficients; U is (nk, mu, nu).
//   2 klead conv   U[k,a,x,b,y] = s * FFT_k( IFFT_k T[.,a,x,b,y] * V[k,x,y] ),
//                  T/U k-LEADING (nk, a, mx, b, my), V (nk, mx, my) ALREADY in
//                  R space (mode 3 made it): the Sigma tau and COHSEX kernel.
//   3 klead fft    Y[k,r] = s * FFT^{+-}_k X[.,r] on a k-LEADING (nk, rows) tile.
//             Modes 2 and 3 run on the k-box stage (kbox_stage.cuh): tiles of
//             whole columns staged by cp.async into padded shared memory, or,
//             where two columns do not fit a block, plane and pencil passes
//             through the output in place; z,y then x each way, as before.
//   4 kminor conv  U = s * FFT_k( IFFT_k X[r,.] * K[(r/(d3 d4)) % (d1 d2), k] ),
//                  X (d0,d1,d2,d3,d4,nk) k-MINOR, K (d1,d2,nk) R space; the
//                  store emits X's layout (out_layout 0) or (d0,nk,d3,d1,d4,d2)
//                  (out_layout 1): the BSE ladder-W rung.
//   5 kminor fft   Y[r,k] = s * FFT^{+-}_k X[r,.] on a k-MINOR (rows, nk) tile.
//             Modes 4 and 5 run on the k-box stage's single arm: the Load reads
//             each column's k run, the Store writes k fastest (or mode 4's
//             out_layout 1 rows fastest).
//   6 plane   the pair contraction of mode 0 read straight from the route-G
//             D-plane transform output D (nk, g, ns, 2c, ns, p): the load
//             applies the Bloch phase F[k,g,p] and takes L = slots [0,c) and
//             R = slots [c,2c) of the 2c axis, so no transposed, phased or
//             split copy is made; U is (nk, c, g*p).  The element product
//             D*F is the one XLA formed before this mode existed (see
//             lrx_mul_xla), so mode 6 is meant to equal the old moveaxis +
//             mode 1 chain bit for bit.
//   7 klead unfold conv   mode 2 read from the RAW-PARENT Green tiles, on the k-box stage: per
//             full k the load gathers G[row(k), lsrc(k,i), rsrc(k,j)] (the
//             transposed-pair tile on an antiunitary row), applies the
//             umklapp phases mph(k,i), nph(k,j) and the ns x ns spin action
//             U_k in registers, and the store writes U spin-major
//             (n_out, a, mx, b, my), full-k row k at output row kout(k)
//             (-1: not stored; the Sigma consumers keep only the parent
//             rows), or one (d x d) output spin block (a0, b0) of it
//             (LRX_NA = d): every source is read, only the block stored.  The tables are symmetry_maps's (unfold_load_tables);
//             the products are fused (lrx_mulf, lrx_cmac): round-off equal to
//             the XLA unfold and the spin-rotate FFI it replaces.
//   8 klead lorentz conv   mode 7's load, then the four-current vertex sum in
//             R space: U = mult * sf * FFT_k( sum_{A,B} gamma_A (si * IFFT_k
//             G_unfolded) gamma_B^dagger * V[k,x,A,y,B] ) with V (nk, mx, nA,
//             my, nB) ALREADY in R space (mode 3 made it, scale si), the
//             signed-permutation vertices gamma_A (left) and gamma_B (right)
//             as attributes, and U spin-major (n_out, a, mx, b, my) through
//             mode 7's kout row map.  One
//             transform of G serves every Lorentz block; the scales and the
//             product/sum order of the vertex sum are those of the XLA chain it
//             replaces (mode-3 transforms and a scan over the blocks); mode 7's
//             fused load makes it round-off equal to that chain.  On the k-box
//             stage: the single arm when a spin group fits (the vertex sum a
//             group Mid, one thread per (k, pair)); else the split
//             arm, whose group pencil forms each (member, pair) on its own
//             thread with V staged by cp.async, chunked over pairs through an
//             intermediate no larger than U.
//   9 klead unfold fft   mode 3's inverse transform read from the WEDGE tiles
//             of an interaction (W, V, a pole field) through mode 7's load:
//             Y[k, i, j] = s * IFFT_k( L_k O_k R_k^dagger )[i, j] with O_k
//             the gathered, phased wedge tile, L_k (nk, nl_s, nl_s) and R_k
//             (nk, nr_s, nr_s) the endpoint actions (1 for a scalar
//             interaction, the Lorentz rotation for current blocks), and Y
//             k-LEADING (nk, ml, nl), merged endpoints i = x*nl_s + A,
//             j = y*nr_s + B: the R-space operand modes 2/7/8 take.  An
//             antiunitary row either reads the partner tile (pair_transpose)
//             or conjugates the phased product (conj_trs, a Hermitian
//             interaction: no partner tile).  The products are the fused
//             forms of mode 7's load: round-off equal to the XLA unfold
//             (symmetry_maps unfold_isdf_operator) and mode 3 they replace.
//             On the k-box stage's single arm (tiles of whole spin groups
//             when one fits, else single columns).
//  10 plane fft gather   Y[..., kb, kc] = FFT2_{b,c}(plane[..., b, c]) (forward,
//             unscaled: jnp.fft.fftn(norm='backward') over the last two axes)
//             where the plane is the route-G cylinder F (..., n_col) scattered
//             to its static cells and zero elsewhere.  The zero plane is never
//             written: the row FFTs run on the occupied rows only, gathering
//             their cells on load, then the column FFTs read dead rows as zero.
//             Its own embedded source, kPlaneSrc (see there).
//  11 klead chi unfold   one tau node of chi0 from the RAW-PARENT Green pair on
//             the k-box stage (kbox_stage.cuh, embedded as a named header): the
//             load gathers mode 7's typed unfold of Gv and Gc (every spin element
//             of a pair; conj_trs = 2 reads the antiunitary partner as conj(G)),
//             one inverse transform, then per (k, pair) the spin trace
//             v = sum_ab conj(si Gc'_ab) (si Gv'_ab) (+ conj(v) on a real contour)
//             and acc[o, k, x, y] += alpha[o] v in place.  The forward transform
//             follows the tau sum.  Single pass when a pair's 2*ns^2 columns fit,
//             else the plane pass and an R-space warp pencil (a pair's columns on one warp,
//             reduced by shuffles), chunked over pairs.
// A new mode adds (1) an entry under its LRX_MODE value in kSrc, (2) a mode
// code and a handler below, (3) a router factory in ffi/fft.py.
//
// Residency: modes 0/1/6 keep three nk-long banks per row (one (col,mu) pair) in
// shared memory; a k-grid whose row does not fit the device's
// opt-in shared memory, or an axis above the fp64 thread-FFT limit (40), is
// refused by name.  The k-box modes (2, 3, 8, 11) need one (ky, kz) plane of a
// tile in shared memory; modes 4, 5, 7 and 9 (single arm only) one whole padded k-box column.
// Modes 2, 3 and 5, and mode 4 with out_layout 0, may run in place: every block reads the
// elements it stores before it stores them.
//
// Headers: the Python router passes the installed wheel's nvidia/mathdx
// directory as the string attribute `mathdx_root`; the CUDA toolkit include
// (for libcu++, include/cccl) is derived from the loaded libnvrtc.
//
// Disk cache (common/rtc_build.h owns the key rule and the image format): the router passes `cubin_dir` (ffi.fft.cubin_cache_dir:
// kconv_mathdx/images in the per-user cache tree, lxkit.user_cache_root;
// "" = no disk cache).  A cubin is keyed by FNV-1a over the embedded source,
// the NVRTC options (mode, grid, ns, rows per block, sm) and the whole
// toolchain that can change the image: the cuFFTDx, commonDx, CUTLASS and
// CCCL version headers, the nvidia-mathdx wheel's dist-info name, and the
// NVRTC version with the loaded libnvrtc's file name, size and wheel dist-info.  A
// version header that reads empty disables the disk cache for that build
// rather than dropping out of the key.  The image is written to a unique
// temporary and renamed (atomic on one filesystem, so concurrent ranks cannot
// tear it) and re-hashed on read.  A torn, foreign or non-ELF file is
// recompiled and overwritten; one the driver refuses to load is deleted,
// recompiled once and replaced.  The environment changes only the build log
// here: LORRAX_DEBUG_PRINT turns it on, and the launcher's rank keeps it to
// rank 0.

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <initializer_list>
#include <map>
#include <optional>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <vector>
#include <unistd.h>

#include "../common/mkl_thread_pin.h"
#include "../common/lrx_async_gather.h"
#include "../common/rtc_build.h"
#include "kbox_stage.cuh"          // the host half: the k-box launch rule (kbox_plan)
#include "kbox_stage_src.h"       // the same file as text, embedded into mode 11's NVRTC program

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include "xla/ffi/api/ffi.h"

namespace lorrax_ffi::kconv_mathdx {

namespace ffi = ::xla::ffi;

static constexpr int kAxisMax = 40;        // cuFFTDx fp64 thread-FFT limit
static constexpr int kRowsMax = 16;        // modes 0/1/6 (three banks per row)
static constexpr int kThreads = 256;
static constexpr long long kSmemBudget = 100 * 1024;
// Mode 10 packs small planes into one block up to this much shared memory.
static constexpr long long kPlaneGroupBytes = 64 * 1024;

static bool log_enabled() {
    static const bool on = [] { return mklpin::debug_print_here(); }();
    return on;
}

static ffi::Error fail(const char* where, const std::string& detail,
                       ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
    std::ostringstream os;
    os << "kconv_mathdx (fused cuFFTDx k-convolution): " << where
       << " failed -- " << detail;
    return ffi::Error(code, os.str());
}

#define LRX_CUDA_CHECK(expr, where)                                      \
    do {                                                                 \
        cudaError_t _e = (expr);                                         \
        if (_e != cudaSuccess) return fail((where), cudaGetErrorString(_e)); \
    } while (0)

// The driver API, the NVRTC build and the cubin disk cache: common/rtc_build.h.
using rtc::DriverApi;
using rtc::driver_api;
using rtc::err_string;

struct ParentTables {
    const int *irr, *sym, *left, *right, *trs;
    const double *L, *R, *q, *coef_l, *coef_r;
    int mu, nu, centroid_major;
};

// Mode 6 operand geometry & Mode 1/6 options (the embedded source declares the same struct).
struct PlaneTab {
    const double* phase;      // F (nk, g, p) complex128
    long long g, p, c;        // planes per group, points per plane, L/R slots
    const int* qsel;          // (n_q,) s32 output q indices; null = all NK
    int n_q, flags, n_vtx;    // output q count; bit0=close_conj, bit1=equal_windows; vertex count [1,4]
};

// Mode 7 typed-unfold tables (the embedded source declares the same struct).
struct UnfoldTab {
    const int *row = nullptr, *trs = nullptr, *lsrc = nullptr, *rsrc = nullptr;   // (nk) (nk) (nk,ml) (nk,nl)
    const double *mph = nullptr, *nph = nullptr, *spin = nullptr;                 // (nk,ml) (nk,nl) (nk,ns,ns) c128
    long long ml = 0, nl = 0;                    // merged local endpoints mx*ns, my*ns
    const int* kout = nullptr;                   // (nk) output row of full k, -1 = none;
                                                 // null = every k at its own row
    int conj_trs = 0;                            // antiunitary rows: 0 read the partner tile,
                                                 // 1 conjugate the phased product, 2 read conj(G)
    const double* spin_r = nullptr;              // (nk,nr_s,nr_s) right action; null = spin
    int a0 = 0, b0 = 0;                          // mode 7: first rows of the output spin block
    long long x0 = 0, bx = 0, xs = 0, xn = 0;    // mode 7: the stored x block, rows r in [0, xn*bx):
                                                 // left centroid (r / bx)*xs + x0 + r % bx (bx = 0: all)
    const int *lkf = nullptr, *rkf = nullptr;    // mode 7 m7f: lsrc / rsrc k-fastest, (ml/ns, nk, ns) and
                                                 // (nl/ns, nk, ns) (KleadUnfoldKfConv); null elsewhere
};

// Mode 7 optional fused scalar-W and multi-bracket descriptor (host & device layout identical).
struct M7Extra {
    const void *wp = nullptr, *wt = nullptr;     // LRX_M7W: scalar W parent tile (nq_w, mx, my) and partner
    void* yw = nullptr;                          // LRX_M7W split arm: chunk W_R scratch
    UnfoldTab tw{};                              // LRX_M7W: scalar W unfold tables (ns_w = 1)
    long long g_stride = 0;                      // multi-bracket stride of Gp/Gt (np * ml * nl)
    long long u_stride = 0;                      // multi-bracket stride of U (n_out * d * nx * d * my)
    int n_br = 1;                                // number of brackets >= 1
    int w_tr = 0;                                // LRX_M7W split arm: plane tile width for scalar W
};

// Mode 8 vertex tables and scales (the embedded source declares the same struct).
// Vertex i of a side is packed like modes 0/1/6's single vertex, shifted by i:
// perm entry (i, a) at bits 16*i + 4*a, phase code (i, a) at bits 8*i + 2*a.
struct LorentzTab {
    unsigned long long perm_l, phase_l, perm_r, phase_r;
    int na, nb;
    double s_g, s_f, mult;
};

// Modes 2-5 row geometry (the embedded source declares the same struct).
struct RowGeo {
    long long rows;           // independent k-rows in the tile
    long long m0, m1, m2;     // mode 2: my, b*my, mx     mode 4: d1*d2, d3*d4, -
    long long d1, d2, d3, d4; // mode 4 out_layout 1 store permutation
    double scale;
    int forward;              // modes 3/5: 1 forward (exp -i), 0 inverse
    int out_layout;           // mode 4
};

// ---------------------------------------------------------------------------
//  The embedded source.  Compile-time: LRX_MODE, LRX_NX/NY/NZ, LRX_NS, LRX_RB,
//  LRX_SM.  The transforms are cuFFTDx thread FFTs; everything else (loads,
//  the typed parent action, the spin contraction, the store) is the
//  2026-09-06 conv_kparent contract.
// ---------------------------------------------------------------------------
static const char* kSrc = R"__lrx__(
#include <cufftdx.hpp>
#include "lrx_async_gather.cuh"

// LRX_F32: modes 2-5 also serve complex64 tiles (the fp32-GMRES BSE arm).
#if LRX_F32
typedef float lrx_real;
struct __align__(8) lrx_c2 { float x, y; };
#else
typedef double lrx_real;
struct __align__(16) lrx_c2 { double x, y; };
#endif
struct ParentTables {
    const int *irr, *sym, *left, *right, *trs;
    const double *L, *R, *q, *coef_l, *coef_r;
    int mu, nu, centroid_major;
};
struct PlaneTab {
    const double* phase;
    long long g, p, c;
    const int* qsel;
    int n_q, flags, n_vtx;
};
struct UnfoldTab {
    const int *row, *trs, *lsrc, *rsrc;
    const double *mph, *nph, *spin;
    long long ml, nl;
    const int* kout;
    int conj_trs;
    const double* spin_r;
    int a0, b0;
    long long x0, bx, xs, xn;
    const int *lkf, *rkf;
};
struct M7Extra {
    const lrx_c2 *wp, *wt;
    lrx_c2* yw;
    UnfoldTab tw;
    long long g_stride, u_stride;
    int n_br, w_tr;
};
// The output row of full k: kout[k] (-1 = not stored), or k itself.
__device__ __forceinline__ long long lrx_out_row(const UnfoldTab& t, int k) {
    return t.kout ? (long long)__ldg(t.kout + k) : (long long)k;
}
struct LorentzTab {
    unsigned long long perm_l, phase_l, perm_r, phase_r;
    int na, nb;
    double s_g, s_f, mult;
};
struct RowGeo {
    long long rows;
    long long m0, m1, m2;
    long long d1, d2, d3, d4;
    double scale;
    int forward;
    int out_layout;
};

__device__ __forceinline__ lrx_c2 lrx_mul(lrx_c2 a, lrx_c2 b) {
    lrx_c2 z = {a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x};
    return z;
}
#if !LRX_F32
// Mode 6 and mode 8's vertex round as the chains they replace.  Each form is
// spelled with round-to-nearest intrinsics or explicit fma, so NVRTC's own
// contraction cannot change it (runs/runtime/kconv_fused_load_20260924/fma_forms).
//
// (a+bi)(c+di) as XLA:GPU forms an HLO complex multiply: (ac - bd, ad + bc)
// with NO fused multiply-add (measured 4096/4096 against exact emulation,
// tests/multi_device/kconv_router_p4.py xla_cmul_form).
__device__ __forceinline__ lrx_c2 lrx_mul_xla(lrx_c2 a, lrx_c2 b) {
    lrx_c2 z = {__dsub_rn(__dmul_rn(a.x, b.x), __dmul_rn(a.y, b.y)),
                __dadd_rn(__dmul_rn(a.x, b.y), __dmul_rn(a.y, b.x))};
    return z;
}
// The unfold load (modes 7, 8, 9, 11), its tile finish and the chi trace use fused forms (owner
// 2026-09-25: round-off equal is fine; the gate is the router's ulp bounds and the reference decks
// at the print quantum or |dSigma| < 2 meV, TASTE 77): a product in two FMAs and two multiplies,
// and a product-sum v += a b in four FMAs (ffi.fft's kernel lessons: the measured gain).
__device__ __forceinline__ lrx_c2 lrx_mulf(lrx_c2 a, lrx_c2 b) {
    lrx_c2 z = {fma(a.x, b.x, -__dmul_rn(a.y, b.y)), fma(a.x, b.y, __dmul_rn(a.y, b.x))};
    return z;
}
__device__ __forceinline__ lrx_c2 lrx_ldg_c2(const lrx_c2* __restrict__ p) {
    const double2 d = __ldg(reinterpret_cast<const double2*>(p));
    return lrx_c2{d.x, d.y};
}
// v += a b and v += a conj(b), four fused multiply-adds each.
__device__ __forceinline__ void lrx_cmac(lrx_c2& v, lrx_c2 a, lrx_c2 b) {
    v.x = fma(a.x, b.x, v.x); v.x = fma(-a.y, b.y, v.x);
    v.y = fma(a.x, b.y, v.y); v.y = fma(a.y, b.x, v.y);
}
__device__ __forceinline__ void lrx_cmac_conj(lrx_c2& v, lrx_c2 a, lrx_c2 b) {
    v.x = fma(a.x, b.x, v.x); v.x = fma(a.y, b.y, v.x);
    v.y = fma(a.y, b.x, v.y); v.y = fma(-a.x, b.y, v.y);
}
#endif
__device__ __forceinline__ lrx_c2 lrx_phase(lrx_c2 z, int code) {
    if (code == 1) { lrx_c2 q = {-z.y, z.x}; return q; }
    if (code == 2) { lrx_c2 q = {-z.x, -z.y}; return q; }
    if (code == 3) { lrx_c2 q = {z.y, -z.x}; return q; }
    return z;
}

#if LRX_MODE == 1
// Mode 1 typed parent load helpers: compute the combined umklapp phase exp(2*pi*i*(dl - dr))
// and parent indices (p, lm, rn, trs) once per (k, j) item so D is never re-read ns^4 times
// and sincospi runs once per (k, j) instead of 4*ns^2 times.
__device__ __forceinline__ lrx_c2 lrx_parent_phase(
    const ParentTables& t, int k, int m, int n, int& p, int& lm, int& rn, int& trs) {
    p = t.irr[k];
    const int op = t.sym[k];
    trs = t.trs[k];
    lm = t.left[op * t.mu + m];
    rn = t.right[op * t.nu + n];
    const double* qp = t.q + 3 * p;
    const double* Lp = t.L + 3 * (op * t.mu + m);
    const double* Rp = t.R + 3 * (op * t.nu + n);
    const double diff = qp[0] * (Lp[0] - Rp[0]) + qp[1] * (Lp[1] - Rp[1]) + qp[2] * (Lp[2] - Rp[2]);
    lrx_c2 ph;
    sincospi(2.0 * diff, &ph.y, &ph.x);
    return ph;
}
__device__ __forceinline__ long long lrx_parent_index(
    const ParentTables& t, int p, int lm, int rn, int c, int e, int ns) {
    return t.centroid_major
        ? ((((long long)p * t.nu + rn) * ns + e) * t.mu + lm) * ns + c
        : (((long long)p * ns + c) * t.mu + lm) * ns * t.nu + e * t.nu + rn;
}
#endif

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NS = LRX_NS, RB = LRX_RB;
constexpr int NK = NX * NY * NZ, SP = NK | 1;

template <int N, cufftdx::fft_direction Dir>
using TFFT = decltype(cufftdx::Size<N>() + cufftdx::Precision<lrx_real>() +
                      cufftdx::Type<cufftdx::fft_type::c2c>() + cufftdx::Direction<Dir>() +
                      cufftdx::Thread() + cufftdx::SM<LRX_SM>());

// One axis of the 3-D transform on RB resident rows: every block thread runs
// whole library line-FFTs (flat k is C-order, kz fastest).  From 2 rows up the row
// runs fastest across threads: the 8 threads of a 16-byte shared phase take one line
// offset in min(RB, 8) rows SP apart, SP is odd, so they hit 8 distinct bank groups
// (RB >= 8) or at most ceil(8 / RB) threads share one (RB 4 at 8^3: 2-way).  Line
// fastest put them on lines N*STRIDE apart (8x8x1's y pass, 8^3's z pass: one group,
// 8-way).  Which thread runs a line does not change its arithmetic (bitwise).
template <int N, int STRIDE, cufftdx::fft_direction Dir>
__device__ __forceinline__ void axis_pass(lrx_c2* bank) {
    if constexpr (N > 1) {
        using F = TFFT<N, Dir>;
        using V = typename F::value_type;
        constexpr int lines = NK / N;
        for (int l = threadIdx.x; l < RB * lines; l += blockDim.x) {
            const int j = RB >= 2 ? l % RB : l / lines, li = RB >= 2 ? l / RB : l % lines;
            lrx_c2* p = bank + j * SP + (li / STRIDE) * N * STRIDE + (li % STRIDE);
            V v[F::storage_size];
#pragma unroll
            for (int e = 0; e < N; ++e) { v[e].x = p[e * STRIDE].x; v[e].y = p[e * STRIDE].y; }
            F().execute(v);
#pragma unroll
            for (int e = 0; e < N; ++e) { p[e * STRIDE].x = v[e].x; p[e * STRIDE].y = v[e].y; }
        }
        __syncthreads();                               // a pass that did not run writes nothing to publish
    }
}

template <cufftdx::fft_direction Dir>
__device__ __forceinline__ void transform3(lrx_c2* bank) {
    axis_pass<NZ, 1, Dir>(bank);
    axis_pass<NY, NZ, Dir>(bank);
    axis_pass<NX, NY * NZ, Dir>(bank);
}

#if LRX_MODE < 2 || LRX_MODE == 6
// Modes 0 (pair), 1 (parent) and 6 (plane): the post-pair spin-contracted
// k-convolution; they differ only in the load.  Supports:
//   LRX_VTX (1..4): multi-vertex sharing of A-IFFTs and B-IFFT dedup
//   LRX_CLOSE_CONJ (0|1): exact 2*Re(accum) in R-space before forward FFT
//   LRX_EQ_WIN (0|1): L==R window (2x fewer inverse FFTs incl. involutive pairs)
//   LRX_QSEL (0|1): 2-stage (y, x) IBZ output pruning and compact q_sel store
#ifndef LRX_VTX
#define LRX_VTX 1
#endif
#ifndef LRX_CLOSE_CONJ
#define LRX_CLOSE_CONJ 0
#endif
#ifndef LRX_EQ_WIN
#define LRX_EQ_WIN 0
#endif
#ifndef LRX_QSEL
#define LRX_QSEL 0
#endif

__device__ __forceinline__ void pair_pruned_fwd_y(
    lrx_c2* __restrict__ bank, const unsigned short* __restrict__ akz, int n_akz) {
    if constexpr (NY > 1) {
        using F = TFFT<NY, cufftdx::fft_direction::forward>;
        using V = typename F::value_type;
        const int lines = NX * n_akz;
        for (int l = threadIdx.x; l < RB * lines; l += blockDim.x) {
            const int j = RB >= 2 ? l % RB : l / lines, li = RB >= 2 ? l / RB : l % lines;
            const int kx = li / n_akz, kz = int(akz[li - kx * n_akz]);
            lrx_c2* p = bank + j * SP + kx * NY * NZ + kz;
            V v[F::storage_size];
#pragma unroll
            for (int e = 0; e < NY; ++e) { v[e].x = p[e * NZ].x; v[e].y = p[e * NZ].y; }
            F().execute(v);
#pragma unroll
            for (int e = 0; e < NY; ++e) { p[e * NZ].x = v[e].x; p[e * NZ].y = v[e].y; }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void pair_pruned_fwd_x(
    lrx_c2* __restrict__ bank, const unsigned short* __restrict__ apnt, int n_apnt) {
    if constexpr (NX > 1) {
        using F = TFFT<NX, cufftdx::fft_direction::forward>;
        using V = typename F::value_type;
        for (int l = threadIdx.x; l < RB * n_apnt; l += blockDim.x) {
            const int j = RB >= 2 ? l % RB : l / n_apnt, li = RB >= 2 ? l / RB : l % n_apnt;
            const int pnt = int(apnt[li]);
            lrx_c2* p = bank + j * SP + pnt;
            V v[F::storage_size];
#pragma unroll
            for (int e = 0; e < NX; ++e) { v[e].x = p[e * NY * NZ].x; v[e].y = p[e * NY * NZ].y; }
            F().execute(v);
#pragma unroll
            for (int e = 0; e < NX; ++e) { p[e * NY * NZ].x = v[e].x; p[e * NY * NZ].y = v[e].y; }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256) lrx_kconv(
    const lrx_c2* __restrict__ ain, const lrx_c2* __restrict__ bin, lrx_c2* __restrict__ uout,
    long long rows, double scale, unsigned long long perm_l, unsigned long long phase_l,
    unsigned long long perm_r, unsigned long long phase_r, ParentTables tables, PlaneTab plane) {
    extern __shared__ lrx_c2 sm[];
    lrx_c2* abank = sm;
    lrx_c2* bbank = sm + RB * SP;
    lrx_c2* accum = sm + 2 * RB * SP;
    const long long r0 = (long long)blockIdx.x * RB;
    using namespace cufftdx;
#if LRX_QSEL
    __shared__ unsigned short q_apnt[NY * NZ];
    __shared__ unsigned short q_akz[NZ];
    __shared__ int q_napnt, q_nakz;
    for (int p = threadIdx.x; p < NY * NZ; p += blockDim.x) q_apnt[p] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < plane.n_q; r += blockDim.x) {
        const int qr = __ldg(plane.qsel + r);
        q_apnt[qr % (NY * NZ)] = 1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int kz = 0; kz < NZ; ++kz) q_akz[kz] = 0;
        int np = 0;
        for (int p = 0; p < NY * NZ; ++p) {
            if (q_apnt[p]) {
                q_apnt[np++] = static_cast<unsigned short>(p);
                q_akz[p % NZ] = 1;
            }
        }
        q_napnt = np;
        int nz = 0;
        for (int kz = 0; kz < NZ; ++kz)
            if (q_akz[kz]) q_akz[nz++] = static_cast<unsigned short>(kz);
        q_nakz = nz;
    }
    __syncthreads();
#endif
#if LRX_MODE == 1
    __shared__ int m_row[RB];
    __shared__ int n_row[RB];
    for (int j = threadIdx.x; j < RB; j += blockDim.x) {
        const long long row = r0 + j;
        m_row[j] = row < rows ? static_cast<int>(row / tables.nu) : 0;
        n_row[j] = row < rows ? static_cast<int>(row % tables.nu) : 0;
    }
    __syncthreads();
#if LRX_M1_STAGE == 1
    lrx_c2* vl_sm = sm + (2 + LRX_VTX) * RB * SP;
#if !LRX_EQ_WIN
    lrx_c2* vr_sm = vl_sm + NS * NS * RB * NK;
#endif
    for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
        const int k = i / RB, j = i % RB;
        if (r0 + j < rows) {
            int p, lm, rn, trs;
            const lrx_c2 ph = lrx_parent_phase(tables, k, m_row[j], n_row[j], p, lm, rn, trs);
#pragma unroll
            for (int c = 0; c < NS; ++c) {
#pragma unroll
                for (int e = 0; e < NS; ++e) {
                    const long long idx = lrx_parent_index(tables, p, lm, rn, c, e, NS);
                    lrx_c2 vl = lrx_mul(ph, ain[idx]);
                    if (trs) vl.y = -vl.y;
                    vl_sm[(c * NS + e) * (RB * NK) + i] = vl;
#if !LRX_EQ_WIN
                    lrx_c2 vr = lrx_mul(ph, bin[idx]);
                    if (trs) vr.y = -vr.y;
                    vr_sm[(c * NS + e) * (RB * NK) + i] = vr;
#endif
                }
            }
        }
    }
    __syncthreads();
#elif LRX_M1_STAGE == 2
    lrx_c2* ph_sm = sm + (2 + LRX_VTX) * RB * SP;
    for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
        const int k = i / RB, j = i % RB;
        if (r0 + j < rows) {
            int p, lm, rn, trs;
            ph_sm[i] = lrx_parent_phase(tables, k, m_row[j], n_row[j], p, lm, rn, trs);
        }
    }
    __syncthreads();
#endif
#elif LRX_MODE == 6
    __shared__ long long d_off[RB];
    __shared__ long long f_off[RB];
    const long long sb_ = plane.p, sm_ = NS * sb_;
    const long long sa_ = (LRX_EQ_WIN ? plane.c : 2 * plane.c) * sm_;
    const long long sg_ = NS * sa_, sk_ = plane.g * sg_, fk_ = plane.g * plane.p;
    const lrx_c2* __restrict__ fph = reinterpret_cast<const lrx_c2*>(plane.phase);
    for (int j = threadIdx.x; j < RB; j += blockDim.x) {
        const long long row = r0 + j, nu = plane.g * plane.p;
        const long long m = row / nu, n = row - m * nu, g = n / plane.p, p = n - g * plane.p;
        d_off[j] = g * sg_ + m * sm_ + p;
        f_off[j] = g * plane.p + p;
    }
    __syncthreads();
#endif

    // Zero accumulators once (supports involutive skip and multi-vertex cleanly).
    for (int i = threadIdx.x; i < LRX_VTX * RB * NK; i += blockDim.x) {
        const int vv = i / (RB * NK), rem = i - vv * (RB * NK);
        accum[vv * RB * SP + (rem / NK) * SP + (rem % NK)] = {0.0, 0.0};
    }
    __syncthreads();

    auto load_one = [&](lrx_c2* dst, int s0, int s1, bool is_right) {
        for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
            const int k = i / RB, j = i % RB;
            const long long row = r0 + j;
            lrx_c2 val = {0.0, 0.0};
            if (row < rows) {
#if LRX_MODE == 1
                const lrx_c2* cf = reinterpret_cast<const lrx_c2*>(
                    (is_right && !LRX_EQ_WIN) ? tables.coef_r : tables.coef_l)
                    + ((long long)k * NS * NS + s0 * NS + s1) * NS * NS;
#if LRX_M1_STAGE == 1
#if LRX_EQ_WIN
                const lrx_c2* vsm = vl_sm;
#else
                const lrx_c2* vsm = is_right ? vr_sm : vl_sm;
#endif
#pragma unroll
                for (int ce = 0; ce < NS * NS; ++ce) {
                    const lrx_c2 w = cf[ce];
                    if (w.x != 0.0 || w.y != 0.0) lrx_cmac(val, w, vsm[ce * (RB * NK) + i]);
                }
#else
                int p, lm, rn, trs;
#if LRX_M1_STAGE == 2
                p = tables.irr[k];
                const int op = tables.sym[k];
                trs = tables.trs[k];
                lm = tables.left[op * tables.mu + m_row[j]];
                rn = tables.right[op * tables.nu + n_row[j]];
                const lrx_c2 ph = ph_sm[i];
#else
                const lrx_c2 ph = lrx_parent_phase(tables, k, m_row[j], n_row[j], p, lm, rn, trs);
#endif
                const lrx_c2* src_ptr = (is_right && !LRX_EQ_WIN) ? bin : ain;
#pragma unroll
                for (int c = 0; c < NS; ++c) {
#pragma unroll
                    for (int e = 0; e < NS; ++e) {
                        const lrx_c2 w = cf[c * NS + e];
                        if (w.x == 0.0 && w.y == 0.0) continue;
                        const long long idx = lrx_parent_index(tables, p, lm, rn, c, e, NS);
                        lrx_c2 vv = lrx_mul(ph, src_ptr[idx]);
                        if (trs) vv.y = -vv.y;
                        lrx_cmac(val, w, vv);
                    }
                }
#endif
                val.y = -val.y;
#elif LRX_MODE == 6
                const lrx_c2 f = fph[(long long)k * fk_ + f_off[j]];
                const long long o = (long long)k * sk_ + d_off[j]
                    + ((is_right && !LRX_EQ_WIN) ? plane.c * sm_ : 0LL);
                val = lrx_mul_xla(ain[o + s0 * sa_ + s1 * sb_], f);
                val.y = -val.y;
#else
                const long long base = (long long)k * NS * rows * NS;
                const lrx_c2* src_ptr = is_right ? bin : ain;
                val = src_ptr[base + (long long)s0 * rows * NS + row * NS + s1];
#endif
            }
            dst[j * SP + k] = val;
        }
        __syncthreads();
    };

#if LRX_VTX == 1 && !LRX_EQ_WIN
    for (int a = 0; a < NS; ++a) {
        const int ap = (perm_l >> (4*a)) & 15;
        const int pc_l = (phase_l >> (2*a)) & 3;
        for (int b = 0; b < NS; ++b) {
            const int bp = (perm_r >> (4*b)) & 15;
            const int pc = (pc_l + ((phase_r >> (2*b)) & 3)) & 3;
            for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
                const int k = i / RB, j = i % RB;
                const long long row = r0 + j;
                lrx_c2 av = {0.0, 0.0}, bv = {0.0, 0.0};
                if (row < rows) {
#if LRX_MODE == 1
                    const lrx_c2* cl = reinterpret_cast<const lrx_c2*>(tables.coef_l)
                        + ((long long)k * NS * NS + a * NS + b) * NS * NS;
                    const lrx_c2* cr = reinterpret_cast<const lrx_c2*>(tables.coef_r)
                        + ((long long)k * NS * NS + ap * NS + bp) * NS * NS;
#if LRX_M1_STAGE == 1
#pragma unroll
                    for (int ce = 0; ce < NS * NS; ++ce) {
                        const lrx_c2 wl = cl[ce], wr = cr[ce];
                        if (wl.x != 0.0 || wl.y != 0.0) lrx_cmac(av, wl, vl_sm[ce * (RB * NK) + i]);
                        if (wr.x != 0.0 || wr.y != 0.0) lrx_cmac(bv, wr, vr_sm[ce * (RB * NK) + i]);
                    }
#else
                    int p, lm, rn, trs;
#if LRX_M1_STAGE == 2
                    p = tables.irr[k];
                    const int op = tables.sym[k];
                    trs = tables.trs[k];
                    lm = tables.left[op * tables.mu + m_row[j]];
                    rn = tables.right[op * tables.nu + n_row[j]];
                    const lrx_c2 ph = ph_sm[i];
#else
                    const lrx_c2 ph = lrx_parent_phase(tables, k, m_row[j], n_row[j], p, lm, rn, trs);
#endif
#pragma unroll
                    for (int c = 0; c < NS; ++c) {
#pragma unroll
                        for (int e = 0; e < NS; ++e) {
                            const lrx_c2 wl = cl[c * NS + e], wr = cr[c * NS + e];
                            if ((wl.x == 0.0 && wl.y == 0.0) && (wr.x == 0.0 && wr.y == 0.0)) continue;
                            const long long idx = lrx_parent_index(tables, p, lm, rn, c, e, NS);
                            if (wl.x != 0.0 || wl.y != 0.0) {
                                lrx_c2 vl = lrx_mul(ph, ain[idx]);
                                if (trs) vl.y = -vl.y;
                                lrx_cmac(av, wl, vl);
                            }
                            if (wr.x != 0.0 || wr.y != 0.0) {
                                lrx_c2 vr = lrx_mul(ph, bin[idx]);
                                if (trs) vr.y = -vr.y;
                                lrx_cmac(bv, wr, vr);
                            }
                        }
                    }
#endif
                    av.y = -av.y;
                    bv.y = -bv.y;
#elif LRX_MODE == 6
                    const lrx_c2 f = fph[(long long)k * fk_ + f_off[j]];
                    const long long o = (long long)k * sk_ + d_off[j];
                    av = lrx_mul_xla(ain[o + a * sa_ + b * sb_], f);
                    bv = lrx_mul_xla(ain[o + ap * sa_ + plane.c * sm_ + bp * sb_], f);
                    av.y = -av.y;
                    bv.y = -bv.y;
#else
                    const long long base = (long long)k * NS * rows * NS;
                    av = ain[base + (long long)a * rows * NS + row * NS + b];
                    bv = bin[base + (long long)ap * rows * NS + row * NS + bp];
#endif
                }
                abank[j * SP + k] = av;
                bbank[j * SP + k] = bv;
            }
            __syncthreads();
            transform3<fft_direction::inverse>(abank);
            transform3<fft_direction::inverse>(bbank);
            for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
                const int q = (i / NK) * SP + (i % NK);
                const lrx_c2 ac = {abank[q].x, -abank[q].y};
                const lrx_c2 term = lrx_phase(lrx_mul(ac, bbank[q]), pc);
                accum[q].x += term.x;
                accum[q].y += term.y;
            }
            __syncthreads();
        }
    }
#elif LRX_VTX == 1 && LRX_EQ_WIN
    // Equal windows (L == R): skip second IFFT on diagonal entries and pair involutive
    // (a, b) <-> (ap, bp) off-diagonal entries so every component is IFFT'd once instead of twice.
    for (int a = 0; a < NS; ++a) {
        const int ap = (perm_l >> (4 * a)) & 15;
        const int pc_l = (phase_l >> (2 * a)) & 3;
        for (int b = 0; b < NS; ++b) {
            const int bp = (perm_r >> (4 * b)) & 15;
            const int pc = (pc_l + ((phase_r >> (2 * b)) & 3)) & 3;
            const int ab_id = a * NS + b, p_id = ap * NS + bp;
            const bool self = (ab_id == p_id);
            const bool invol = !self && (((perm_l >> (4 * ap)) & 15) == a) &&
                                        (((perm_r >> (4 * bp)) & 15) == b);
            if (invol && ab_id > p_id) continue;
            load_one(abank, a, b, false);
            transform3<fft_direction::inverse>(abank);
            if (!self) {
                load_one(bbank, ap, bp, true);
                transform3<fft_direction::inverse>(bbank);
            }
            const int pc_rev = invol
                ? ((((phase_l >> (2 * ap)) & 3) + ((phase_r >> (2 * bp)) & 3)) & 3) : 0;
            for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
                const int q = (i / NK) * SP + (i % NK);
                const lrx_c2 av_r = abank[q];
                lrx_c2 term;
                if (self) {
                    const lrx_c2 mag2 = {av_r.x * av_r.x + av_r.y * av_r.y, 0.0};
                    term = lrx_phase(mag2, pc);
                } else {
                    const lrx_c2 bv_r = bbank[q];
                    const lrx_c2 ac = {av_r.x, -av_r.y};
                    term = lrx_phase(lrx_mul(ac, bv_r), pc);
                    if (invol) {
                        const lrx_c2 bc = {bv_r.x, -bv_r.y};
                        const lrx_c2 t2 = lrx_phase(lrx_mul(bc, av_r), pc_rev);
                        term.x += t2.x;
                        term.y += t2.y;
                    }
                }
                accum[q].x += term.x;
                accum[q].y += term.y;
            }
            __syncthreads();
        }
    }
#else
    // Multi-vertex (LRX_VTX > 1): share A_{a,b} IFFT across all vertices and deduplicate B_{ap,bp} IFFTs.
    for (int a = 0; a < NS; ++a) {
        for (int b = 0; b < NS; ++b) {
            load_one(abank, a, b, false);
            transform3<fft_direction::inverse>(abank);
            int cached_ap = -1, cached_bp = -1;
            for (int vv = 0; vv < LRX_VTX; ++vv) {
                const int ap = int((perm_l >> (16 * vv + 4 * a)) & 15ull);
                const int bp = int((perm_r >> (16 * vv + 4 * b)) & 15ull);
                const int pc = int((((phase_l >> (8 * vv + 2 * a)) & 3ull) +
                                    ((phase_r >> (8 * vv + 2 * b)) & 3ull)) & 3ull);
                const bool use_a = (LRX_EQ_WIN != 0) && (ap == a) && (bp == b);
                if (!use_a && (ap != cached_ap || bp != cached_bp)) {
                    load_one(bbank, ap, bp, true);
                    transform3<fft_direction::inverse>(bbank);
                    cached_ap = ap;
                    cached_bp = bp;
                }
                lrx_c2* acc_v = accum + vv * RB * SP;
                for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
                    const int q = (i / NK) * SP + (i % NK);
                    const lrx_c2 av_r = abank[q];
                    const lrx_c2 ac = {av_r.x, -av_r.y};
                    const lrx_c2 bv_r = use_a ? av_r : bbank[q];
                    const lrx_c2 term = lrx_phase(lrx_mul(ac, bv_r), pc);
                    acc_v[q].x += term.x;
                    acc_v[q].y += term.y;
                }
                __syncthreads();
            }
        }
    }
#endif

    for (int vv = 0; vv < LRX_VTX; ++vv) {
        lrx_c2* acc_v = accum + vv * RB * SP;
#if LRX_CLOSE_CONJ
        // Exact conjugation-closure identity: U(q) + conj(U(-q)) = F_k[2 * Re(u(R))](q).
        for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
            const int q = (i / NK) * SP + (i % NK);
            acc_v[q].x = acc_v[q].x + acc_v[q].x;
            acc_v[q].y = 0.0;
        }
        __syncthreads();
#endif
#if LRX_QSEL
        axis_pass<NZ, 1, fft_direction::forward>(acc_v);
        pair_pruned_fwd_y(acc_v, q_akz, q_nakz);
        pair_pruned_fwd_x(acc_v, q_apnt, q_napnt);
        const long long vbase = (long long)vv * plane.n_q * rows;
        for (int i = threadIdx.x; i < RB * plane.n_q; i += blockDim.x) {
            const int r = i / RB, j = i % RB;
            const long long row = r0 + j;
            if (row < rows) {
                const int qr = __ldg(plane.qsel + r);
                const lrx_c2 v = acc_v[j * SP + qr];
                uout[vbase + (long long)r * rows + row] = {v.x * scale, v.y * scale};
            }
        }
#else
        transform3<fft_direction::forward>(acc_v);
        const long long vbase = (long long)vv * NK * rows;
        for (int i = threadIdx.x; i < RB * NK; i += blockDim.x) {
            const int k = i / RB, j = i % RB;
            const long long row = r0 + j;
            if (row < rows) {
                const lrx_c2 v = acc_v[j * SP + k];
                uout[vbase + (long long)k * rows + row] = {v.x * scale, v.y * scale};
            }
        }
#endif
        if (vv + 1 < LRX_VTX) __syncthreads();
    }
}
#elif LRX_MODE == 2 || LRX_MODE == 3
// Modes 2 (convolution) and 3 (transform) on the k-box stage (kbox_stage.cuh):
// k-LEADING tiles, element (k, r) at k*rows + r.  Single arm (LRX_ARM 0): TR
// columns per tile staged by cp.async into padded shared memory, the 3-D
// transform, [the kernel multiply, the forward transform], the scaled store.
// Split arm (LRX_ARM 1, a k-box whose columns do not fit two per block): the
// passes run through y in place, z,y then x each way as the single arm does,
// so both arms round as the resident kernel they replace:
//   phase 0  plane (z, y) of x -> y        phase 1  pencil x, then [the kernel | the scale]
//   phase 2  plane (z, y) forward, y -> y  phase 3  pencil x forward, then the scale   (mode 2)
// x and y may alias: every element a block stores is one it staged.
#include "kbox_stage.cuh"
constexpr bool CONV = LRX_MODE == 2;
constexpr int TRC = LRX_TR;

struct RowLoad {
    static constexpr bool kDirect = false, kFinish = false;
    const lrx_c2* x;
    long long rows;
    __device__ const lrx_c2* stage(int k, long long c) const { return x + (long long)k * rows + c; }
};
struct RowStore {
    lrx_c2* y;
    long long rows;
    double scale;
    __device__ void put(int k, long long c, lrx_c2 v) const {
        lrx_c2 w;
        w.x = (lrx_real)(v.x * scale);
        w.y = (lrx_real)(v.y * scale);
        y[(long long)k * rows + c] = w;
    }
};
struct KernMid {                                   // mode 2: the stored kernel V[k, x, y]
    const lrx_c2* __restrict__ kern;
    RowGeo g;
    __device__ lrx_c2 operator()(int k, long long row, lrx_c2 v) const {
        return lrx_mul(v, kern[(long long)k * (g.m2 * g.m0) + ((row / g.m1) % g.m2) * g.m0 + row % g.m0]);
    }
};
struct ScaleMid {
    double scale;
    __device__ lrx_c2 operator()(int, long long, lrx_c2 v) const {
        lrx_c2 w;
        w.x = (lrx_real)(v.x * scale);
        w.y = (lrx_real)(v.y * scale);
        return w;
    }
};

template <cufftdx::fft_direction Dir>
__device__ __forceinline__ void lrx_tile3(lrx_c2* sm) {
    lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, Dir>(sm);
}

extern "C" __global__ void __launch_bounds__(LRX_THREADS) lrx_kconv(
    const lrx_c2* x, const lrx_c2* __restrict__ kern, lrx_c2* y, RowGeo g, int phase) {
    extern __shared__ lrx_c2 sm[];
    using namespace cufftdx;
    using lrx_kbox::Plain;
    const bool inv = CONV || !g.forward;               // the first direction
#if LRX_ARM == 0
    (void)phase;
    const RowLoad ld{x, g.rows};
    // Mode 2: the a slabs (rows (a, x, b, y), mx*b*my rows each) read one kernel V[k, x, y], so
    // their tiles are interleaved, a fastest: the a tiles of one (x, y) run together and all but
    // the first find V in L2 (a slab walked alone re-reads V from DRAM a times).  A tile never
    // crosses a slab (its end bounds the tile); mode 3 is one slab.
    const long long seg = CONV ? g.m2 * g.m1 : g.rows;
    const long long na = g.rows / seg, tps = (seg + TRC - 1) / TRC;
    for (long long t = blockIdx.x; t < na * tps; t += gridDim.x) {
        const long long a = t % na, c0 = a * seg + (t / na) * TRC, end = (a + 1) * seg;
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, c0, end, ld);
        if (inv) lrx_tile3<fft_direction::inverse>(sm);
        else lrx_tile3<fft_direction::forward>(sm);
        if constexpr (CONV) {
            lrx_kbox::mid_tile<NX, NY, NZ, TRC>(sm, c0, end, KernMid{kern, g});
            lrx_tile3<fft_direction::forward>(sm);
        }
        lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, c0, end, RowStore{y, g.rows, g.scale});
    }
#else
    const Plain<lrx_c2> yy{y, g.rows};
    if (phase == 0) {
        if (inv) lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, fft_direction::inverse, TRC>(sm, g.rows, RowLoad{x, g.rows}, yy);
        else lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, fft_direction::forward, TRC>(sm, g.rows, RowLoad{x, g.rows}, yy);
    } else if (phase == 1) {
        // 3-pass palindrome for mode 2 (CONV=true): inv_x + KernMid + fwd_x fused in registers.
        if constexpr (CONV)
            lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, true, fft_direction::inverse>(y, g.rows, KernMid{kern, g});
        else if (inv)
            lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, false, fft_direction::inverse>(y, g.rows, ScaleMid{g.scale});
        else
            lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, false, fft_direction::forward>(y, g.rows, ScaleMid{g.scale});
    } else {
        lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, fft_direction::forward, TRC>(
            sm, g.rows, RowLoad{y, g.rows}, RowStore{y, g.rows, g.scale});
    }
#endif
}
#elif LRX_MODE < 7
// Modes 4 (convolution) and 5 (transform) on the k-box stage's single arm: k-MINOR tiles hold
// (r, k) at r*NK + k.  The Load reads each column's k run (k fastest across threads); the kernel
// multiply is the resident family's K[(r / m1) % m0, k]; the Store writes X's layout k fastest
// (out_layout 0) or mode 4's (d0, nk, d3, d1, d4, d2) rows fastest (out_layout 1).  Each line sees
// the family's thread FFT on the same inputs in the same axis order (z, y, x each way), so the
// result is the resident kernel's bit for bit.  x and y may alias (in place): a block stages its
// tile's columns whole before it stores them.  One column always fits (the host refuses a k-box
// row above the opt-in memory), so there is no split arm.
#include "kbox_stage.cuh"
constexpr bool CONV = (LRX_MODE == 4);
constexpr int TRC = LRX_TR;

struct MinorLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2* x;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long ncols) const {
        const int nkr = k1 - k0;
        for (int i = threadIdx.x; i < nkr * width; i += blockDim.x) {
            const int k = k0 + i % nkr, j = i / nkr;
            lrx_c2 v = {0.0, 0.0};
            if (col0 + j < ncols) v = x[(col0 + j) * NK + k];
            view(k, j) = v;
        }
    }
};
struct MinorKernMid {                              // mode 4: K[(r / m1) % m0, k], R space
    const lrx_c2* __restrict__ kern;
    RowGeo g;
    __device__ lrx_c2 operator()(int k, long long row, lrx_c2 v) const {
        return lrx_mul(v, kern[((row / g.m1) % g.m0) * NK + k]);
    }
};
struct MinorStore {
    lrx_c2* y;
    RowGeo g;
    __device__ void put(int k, long long row, lrx_c2 v) const {
        lrx_c2 w;
        w.x = (lrx_real)(v.x * g.scale);
        w.y = (lrx_real)(v.y * g.scale);
        long long o = row * NK + k;
        if (LRX_MODE == 4 && g.out_layout == 1) {       // (d0,nk,d3,d1,d4,d2)
            long long t = row;
            const long long i4 = t % g.d4; t /= g.d4;
            const long long i3 = t % g.d3; t /= g.d3;
            const long long i2 = t % g.d2; t /= g.d2;
            const long long i1 = t % g.d1; const long long i0 = t / g.d1;
            o = ((((i0 * NK + k) * g.d3 + i3) * g.d1 + i1) * g.d4 + i4) * g.d2 + i2;
        }
        y[o] = w;
    }
};

extern "C" __global__ void __launch_bounds__(LRX_THREADS) lrx_kconv(
    const lrx_c2* x, const lrx_c2* __restrict__ kern, lrx_c2* y, RowGeo g, int phase) {
    extern __shared__ lrx_c2 sm[];
    using namespace cufftdx;
    (void)phase;
    const bool inv = CONV || !g.forward;               // the first direction
    const MinorLoad ld{x};
    const MinorStore st{y, g};
    const long long tiles = (g.rows + TRC - 1) / TRC;
    for (long long t = blockIdx.x; t < tiles; t += gridDim.x) {
        const long long c0 = t * TRC;
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, c0, g.rows, ld);
        if (inv) lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
        else lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward>(sm);
        if constexpr (CONV) {
            lrx_kbox::mid_tile<NX, NY, NZ, TRC>(sm, c0, g.rows, MinorKernMid{kern, g});
            lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward>(sm);
        }
        if (LRX_MODE == 4 && g.out_layout == 1) lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, c0, g.rows, st);
        else lrx_kbox::store_tile_kfast<NX, NY, NZ, TRC>(sm, c0, g.rows, st);
    }
}
#elif LRX_MODE <= 9 || LRX_MODE == 11
// Modes 7, 8, 9 and 11 share the unfold load below.
// Row r of a convolution is (pair, a, b) = (r / NS^2, (r % NS^2) / NS, r % NS)
// with pair = x*my + y; U[k, a, x, b, y] is stored spin-major.  When a block
// holds whole spin groups (the usual case) its load reads the NS*NS sources of a
// pair once and runs the spin action in registers for all NS*NS rows; when fewer
// rows fit (large k-grids) each row loads its own element, with the same arithmetic.
// NR is the right endpoint's width: NS for a Green (modes 7, 8); a Lorentz
// block's own width for mode 9, whose left width is NS.
#ifndef LRX_NSR
#define LRX_NSR LRX_NS
#endif
constexpr int NR = LRX_NSR;
constexpr int SS = NS * NR;
// Mode 7's output spin block: rows (a, b) in [a0, a0 + NA) x [b0, b0 + NA) of U G U^dagger
// (NA = NS: the whole spin group, every other mode).  A pass reads every source of a pair and
// transforms and stores only its block, so a caller bounds the output tile by passes.
#ifndef LRX_NA
#define LRX_NA LRX_NS
#endif
constexpr int NA = LRX_NA;
constexpr int SSO = (NA == NS) ? SS : NA * NA;   // rows per pair

// The typed unfold of one (k, x, y) pair (symmetry_maps unfold_isdf_operator,
// axis-local pair_transpose arm): source row, both endpoint gathers, then
// (mph * G) * nph, a -1 source being an exact zero; and U_k.
// (mph * G) * nph, a -1 source being an exact zero.  On an antiunitary row
// conj_trs selects the rule: 0 reads the partner tile; 1 conjugates the phased
// product (a Hermitian interaction); 2 reads conj(G) from G itself (a Green of
// real weights, whose partner IS conj(G): no partner tile exists).
// SL, SR: the left and right endpoint widths of the operand (template parameters, so one
// program loads a Green (NS, NS) and an interaction's Lorentz block (nA, nB) side by side).
template <int SL, int SR>
__device__ __forceinline__ void lrx_unfold_pair(
    const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, const UnfoldTab& t,
    int k, long long xx, long long yy, lrx_c2 (&g)[SL][SR], lrx_c2 (&u)[SL][SL],
    lrx_c2 (&ur)[SR][SR]) {
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t.spin);
    const lrx_c2* __restrict__ spin_r =
        reinterpret_cast<const lrx_c2*>(t.spin_r ? t.spin_r : t.spin);
    const bool anti = __ldg(t.trs + k) != 0, conj_row = anti && t.conj_trs == 1;
    const bool conj_src = anti && t.conj_trs == 2;
    const lrx_c2* src = ((anti && t.conj_trs == 0) ? gt : gp) + (long long)__ldg(t.row + k) * t.ml * t.nl;
    // Hoist right-endpoint indices and phases out of the c loop (SLx fewer table loads).
    int rs_v[SR];
    lrx_c2 nph_v[SR];
    const long long rbase = (long long)k * t.nl + yy * SR;
#pragma unroll
    for (int d = 0; d < SR; ++d) {
        rs_v[d] = __ldg(t.rsrc + rbase + d);
        nph_v[d] = lrx_ldg_c2(nph + rbase + d);
    }
    const long long lbase = (long long)k * t.ml + xx * SL;
#pragma unroll
    for (int c = 0; c < SL; ++c) {
        const int ls = __ldg(t.lsrc + lbase + c);
        const lrx_c2 mp = lrx_ldg_c2(mph + lbase + c);
#pragma unroll
        for (int d = 0; d < SR; ++d) {
            const int rs = rs_v[d];
            lrx_c2 v = {0.0, 0.0};
            if (ls >= 0 && rs >= 0) {
                lrx_c2 sv = src[(long long)ls * t.nl + rs];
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
        for (int b = 0; b < SL; ++b) u[a][b] = lrx_ldg_c2(spin + ((long long)k * SL + a) * SL + b);
#pragma unroll
    for (int a = 0; a < SR; ++a)
#pragma unroll
        for (int b = 0; b < SR; ++b) ur[a][b] = lrx_ldg_c2(spin_r + ((long long)k * SR + a) * SR + b);
}

// Row a of U G Ur^dagger, accumulated exactly as the spin-rotate FFI does
// (Ur = U for a Green).
template <int SL, int SR>
__device__ __forceinline__ void lrx_spin_row(const lrx_c2 (&u)[SL][SL], const lrx_c2 (&ur)[SR][SR],
                                             const lrx_c2 (&g)[SL][SR], int a, lrx_c2 (&out)[SR]) {
    lrx_c2 left[SR];
#pragma unroll
    for (int d = 0; d < SR; ++d) {
        lrx_c2 v = {0.0, 0.0};
#pragma unroll
        for (int c = 0; c < SL; ++c) lrx_cmac(v, u[a][c], g[c][d]);
        left[d] = v;
    }
#pragma unroll
    for (int b = 0; b < SR; ++b) {
        lrx_c2 v = {0.0, 0.0};
#pragma unroll
        for (int d = 0; d < SR; ++d) lrx_cmac_conj(v, left[d], ur[b][d]);
        out[b] = v;
    }
}

// Exact fast-path U G U^dagger when left and right spin operators coincide (Ur == U):
// skips the dense 2x2 / 4x4 matrix sandwich whenever U[k] is +/-I, diagonal (collinear,
// C_nz, M_z), or anti-diagonal (C_2x, C_2y, M_x, M_y, TR spin flip i*sigma_y).
template <int SL>
__device__ __forceinline__ void lrx_spin_apply_same(
    const lrx_c2 (&u)[SL][SL], const lrx_c2 (&g)[SL][SL], lrx_c2 (&out)[SL][SL]) {
    if constexpr (SL == 1) {
        const lrx_c2 u0 = u[0][0];
        if (u0.y == 0.0 && (u0.x == 1.0 || u0.x == -1.0)) {
            out[0][0] = g[0][0];
        } else {
            const double s = fma(u0.x, u0.x, __dmul_rn(u0.y, u0.y));
            out[0][0] = {__dmul_rn(g[0][0].x, s), __dmul_rn(g[0][0].y, s)};
        }
    } else if constexpr (SL == 2) {
        const lrx_c2 u00 = u[0][0], u01 = u[0][1], u10 = u[1][0], u11 = u[1][1];
        if (u01.x == 0.0 && u01.y == 0.0 && u10.x == 0.0 && u10.y == 0.0) {
            if (u00.y == 0.0 && u11.y == 0.0 &&
                ((u00.x == 1.0 && u11.x == 1.0) || (u00.x == -1.0 && u11.x == -1.0))) {
                out[0][0] = g[0][0]; out[0][1] = g[0][1];
                out[1][0] = g[1][0]; out[1][1] = g[1][1];
                return;
            }
            const double s00 = fma(u00.x, u00.x, __dmul_rn(u00.y, u00.y));
            const double s11 = fma(u11.x, u11.x, __dmul_rn(u11.y, u11.y));
            const lrx_c2 p01 = {fma(u00.x, u11.x, __dmul_rn(u00.y, u11.y)),
                                fma(u00.y, u11.x, -__dmul_rn(u00.x, u11.y))};
            const lrx_c2 p10 = {p01.x, -p01.y};
            out[0][0] = {__dmul_rn(g[0][0].x, s00), __dmul_rn(g[0][0].y, s00)};
            out[1][1] = {__dmul_rn(g[1][1].x, s11), __dmul_rn(g[1][1].y, s11)};
            out[0][1] = lrx_mulf(p01, g[0][1]);
            out[1][0] = lrx_mulf(p10, g[1][0]);
            return;
        }
        if (u00.x == 0.0 && u00.y == 0.0 && u11.x == 0.0 && u11.y == 0.0) {
            const double s01 = fma(u01.x, u01.x, __dmul_rn(u01.y, u01.y));
            const double s10 = fma(u10.x, u10.x, __dmul_rn(u10.y, u10.y));
            const lrx_c2 p01 = {fma(u01.x, u10.x, __dmul_rn(u01.y, u10.y)),
                                fma(u01.y, u10.x, -__dmul_rn(u01.x, u10.y))};
            const lrx_c2 p10 = {p01.x, -p01.y};
            out[0][0] = {__dmul_rn(g[1][1].x, s01), __dmul_rn(g[1][1].y, s01)};
            out[1][1] = {__dmul_rn(g[0][0].x, s10), __dmul_rn(g[0][0].y, s10)};
            out[0][1] = lrx_mulf(p01, g[1][0]);
            out[1][0] = lrx_mulf(p10, g[0][1]);
            return;
        }
#pragma unroll
        for (int a = 0; a < SL; ++a) lrx_spin_row(u, u, g, a, out[a]);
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
                    const lrx_c2 pab = {fma(ua.x, ub.x, __dmul_rn(ua.y, ub.y)),
                                        fma(ua.y, ub.x, -__dmul_rn(ua.x, ub.y))};
                    out[a][b] = lrx_mulf(pab, g[a][b]);
                }
            }
            return;
        }
#pragma unroll
        for (int a = 0; a < SL; ++a) lrx_spin_row(u, u, g, a, out[a]);
    }
}

// Mode 7's stored x block (every other mode: every x): block row r is the left centroid
// x = (r / bx)*xs + x0 + r % bx, xn pieces of bx rows at stride xs, so a pass reads only its own
// pairs' sources; x >= mx is a padding row, loaded and stored as zero.
struct XBlock { long long x0, bx, xs, rows, mx; };
template <int SL = NS>
__device__ __forceinline__ XBlock lrx_x_block(const UnfoldTab& t) {
    const long long mx = t.ml / SL;
    return t.bx > 0 ? XBlock{t.x0, t.bx, t.xs, t.xn * t.bx, mx} : XBlock{0, mx, mx, mx, mx};
}
__device__ __forceinline__ long long lrx_x_of(const XBlock& b, long long r) {
    return (r / b.bx) * b.xs + b.x0 + r % b.bx;
}

// The typed unfold of a tile of columns into a direct Load's view (kbox_stage.cuh stage_tile):
// column c is (pair, a, b), pair = p0 + c / SSO = (block row, y) of the stored x block
// (lrx_x_block), and (a, b) its element of U O Ur^dagger (mode 7's NA < NS: of the stored spin
// block).  The tile holds whole spin groups: one thread per (k, pair) reads the pair's sources once
// and forms its elements in registers.  A pair past `pairs` or a padding row loads as zero.  Modes 7,
// 8 and 9 load through it.
// SL, SR: the operand's endpoint widths and SA its stored spin block (SA == SL: the whole group);
// the defaults are the program's Green (NS, NR) and mode 7's block (NA).  Mode 8 also loads an
// interaction's Lorentz block through <nA, nB, nA> (WedgeLoad beside LorLoad).
template <int SL = NS, int SR = NR, int SA = NA, class View>
__device__ __forceinline__ void lrx_unfold_direct(
    const View& view, const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, const UnfoldTab& t,
    long long p0, long long my, long long pairs, int k0, int k1, long long col0, int width, long long ncols) {
    constexpr int SSO_ = (SA == SL) ? SL * SR : SA * SA;   // columns per pair
    const XBlock xb = lrx_x_block<SL>(t);
    const int groups = width / SSO_;
    for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
        const int k = k0 + i / groups, j = i % groups;
        const long long pr = p0 + col0 / SSO_ + j;
        const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
        if (pr < pairs && xx < xb.mx) {
            lrx_c2 g[SL][SR], u[SL][SL], ur[SR][SR];
            lrx_unfold_pair(gp, gt, t, k, xx, yy, g, u, ur);
            if constexpr (SL == SR && SA == SL) {
                if (t.spin_r == nullptr) {
                    lrx_c2 out[SL][SL];
                    lrx_spin_apply_same<SL>(u, g, out);
#pragma unroll
                    for (int a = 0; a < SL; ++a)
#pragma unroll
                        for (int b = 0; b < SL; ++b) view(k, j * SSO_ + a * SL + b) = out[a][b];
                    continue;
                }
            }
#pragma unroll
            for (int a = 0; a < SL; ++a) {
                if constexpr (SA != SL) { if (a < t.a0 || a >= t.a0 + SA) continue; }
                lrx_c2 out[SR];
                lrx_spin_row(u, ur, g, a, out);
#pragma unroll
                for (int b = 0; b < SR; ++b) {
                    if constexpr (SA != SL) {
                        if (b < t.b0 || b >= t.b0 + SA) continue;
                        view(k, j * SSO_ + (a - t.a0) * SA + (b - t.b0)) = out[b];
                    } else {
                        view(k, j * SSO_ + a * SR + b) = out[b];
                    }
                }
            }
        } else {
#pragma unroll
            for (int ab = 0; ab < SSO_; ++ab) view(k, j * SSO_ + ab) = {0.0, 0.0};
        }
    }
}

#if LRX_TT
// The tile-table load of modes 7 and 11 (the host sets LRX_TT when two blocks of bank + tables
// fit an SM; kbox_stage.cuh UnfoldTiles prices them).  The block stages U_k and the per-k source
// rows once; per tile of TP pairs the endpoint tables (lsrc/rsrc slices, the phases mph/nph and,
// for mode 7, the pairs' kernel W_R[k, x, y]) go by cp.async one tile ahead (two buffers).  The
// raw sources go by cp.async straight into the bank cells that finish them, one per cell with
// indices from shared memory, then two shared-memory passes finish the typed unfold: per (k,
// operand group, column d) the phases (mph * G) * nph and left = U g; per (k, operand group, row
// a) left U^dagger.  The products and their order are lrx_unfold_pair's and lrx_spin_row's, so
// the tile is the register load's bit for bit.  The right action is U itself (neither kconv call passes
// spin_r) and the whole spin group is loaded (NA == NS).
#include "kbox_stage.cuh"
static_assert(NR == NS && NA == NS, "the tile tables load whole Green spin groups");
#ifndef LRX_M7W
#define LRX_M7W 0
#endif
#if LRX_MODE == 11
constexpr int TT_OPS = 2, TT_NW = 0;           // Gv and Gc per pair, no staged kernel
#elif LRX_M7W
constexpr int TT_OPS = 1, TT_NW = 0;           // W_R computed directly into smw (no HBM staging)
#else
constexpr int TT_OPS = 1, TT_NW = 1;           // one Green per pair, W_R[k, x, y] staged
#endif
constexpr int TP = LRX_TP;                     // pairs per tile
constexpr int TT_GRP = TT_OPS * SS;            // bank rows per pair
constexpr int TT_ROWS = TP * TT_GRP;           // bank rows per tile
constexpr int TT_GT = TP * TT_OPS;             // operand groups per tile
constexpr lrx_kbox::UnfoldTiles kTT{NK, NS, NR, TP, TT_NW};
constexpr long long TT_U = kTT.u(), TT_MP = kTT.mp(0), TT_NP = kTT.np(0), TT_W = kTT.w(0),
                    TT_OFF = kTT.off(), TT_LS = kTT.ls(0), TT_RS = kTT.rs(0), TT_FLAG = kTT.flag();
// Bank cell of row j at flat k: the k-box stage's padded row (odd z-line and row strides).
constexpr int TT_RSTRIDE = lrx_kbox::Geo<NX, NY, NZ>::RS;
__device__ __forceinline__ int tt_cell(int j, int k) { return j * TT_RSTRIDE + lrx_kbox::Geo<NX, NY, NZ>::at(k); }
struct TileTabs {
    char* s;
    __device__ lrx_c2* u() const { return reinterpret_cast<lrx_c2*>(s + TT_U); }
    __device__ lrx_c2* mp(int b) const { return reinterpret_cast<lrx_c2*>(s + TT_MP) + b * (TP * NS * NK); }
    __device__ lrx_c2* np(int b) const { return reinterpret_cast<lrx_c2*>(s + TT_NP) + b * (TP * NR * NK); }
    __device__ lrx_c2* w(int b) const { return reinterpret_cast<lrx_c2*>(s + TT_W) + b * (TP * TT_NW * NK); }
    __device__ long long* off() const { return reinterpret_cast<long long*>(s + TT_OFF); }
    __device__ int* ls(int b) const { return reinterpret_cast<int*>(s + TT_LS) + b * (TP * NK * NS); }
    __device__ int* rs(int b) const { return reinterpret_cast<int*>(s + TT_RS) + b * (TP * NK * NR); }
    __device__ int* flag() const { return reinterpret_cast<int*>(s + TT_FLAG); }
};

// Once per block: U_k (k innermost) by cp.async; the per-k source row offsets and the flags
// (bit 0 the partner tile, bit 1 conj(G), bit 2 conj the phased product) by plain stores.
__device__ __forceinline__ void tt_fixed(const UnfoldTab& t, const TileTabs& s) {
    const lrx_c2* spin = reinterpret_cast<const lrx_c2*>(t.spin);
    for (int i = threadIdx.x; i < NK * NS * NS; i += blockDim.x) {
        const int k = i % NK, e = i / NK;
        lrx_async::copy<16>(s.u() + i, spin + (long long)k * NS * NS + e);
    }
    for (int k = threadIdx.x; k < NK; k += blockDim.x) {
        const bool anti = t.trs[k] != 0;
        s.off()[k] = (long long)t.row[k] * t.ml * t.nl;
        s.flag()[k] = (anti && t.conj_trs == 0 ? 1 : 0) | (anti && t.conj_trs == 2 ? 2 : 0) |
                      (anti && t.conj_trs == 1 ? 4 : 0);
    }
}

// The tables of pairs [pr0, pr0 + npr) (npr <= TP; pair = x*my + y) into buffer b by cp.async
// (the caller commits): lsrc/rsrc slices [jp][k][c] (one copy of NS or NR indices), mph/nph
// [jp][c][k], and with TT_NW the kernel kern[(k*mx + x)*my + y] as w [jp][k].
__device__ __forceinline__ void tt_tile(const UnfoldTab& t, const TileTabs& s, int b, long long pr0, int npr,
                                        long long my, const lrx_c2* kern, long long mx) {
    const lrx_c2* mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const XBlock xb = lrx_x_block(t);                  // pair = (block row)*my + y; row -> x
    const long long x0 = pr0 / my, y0 = pr0 - x0 * my;
    for (int i = threadIdx.x; i < TP * NK; i += blockDim.x) {
        const int jp = i / NK, k = i % NK;
        if (jp >= npr) continue;
        long long xx = x0, yy = y0 + jp;
        while (yy >= my) { yy -= my; ++xx; }
        xx = lrx_x_of(xb, xx);
        if (xx >= xb.mx) {                             // a padding row: every source an exact zero
#pragma unroll
            for (int c = 0; c < NS; ++c) s.ls(b)[i * NS + c] = -1;
            xx = xb.mx - 1;                            // the tables below read a real row (unused)
        } else {
            lrx_async::copy<4 * NS>(s.ls(b) + i * NS, t.lsrc + (long long)k * t.ml + xx * NS);
        }
        lrx_async::copy<4 * NR>(s.rs(b) + i * NR, t.rsrc + (long long)k * t.nl + yy * NR);
        if constexpr (TT_NW > 0) lrx_async::copy<16>(s.w(b) + i, kern + ((long long)k * mx + xx) * my + yy);
    }
    for (int i = threadIdx.x; i < TP * (NS + NR) * NK; i += blockDim.x) {
        const int k = i % NK, q = i / NK, jp = q / (NS + NR), e = q % (NS + NR);
        if (jp >= npr) continue;
        long long xx = x0, yy = y0 + jp;
        while (yy >= my) { yy -= my; ++xx; }
        xx = min(lrx_x_of(xb, xx), xb.mx - 1);
        if (e < NS)
            lrx_async::copy<16>(s.mp(b) + (jp * NS + e) * NK + k, mph + (long long)k * t.ml + xx * NS + e);
        else
            lrx_async::copy<16>(s.np(b) + (jp * NR + e - NS) * NK + k, nph + (long long)k * t.nl + yy * NR + (e - NS));
    }
}

// One cp.async per cell of the tile, a -1 source or a pair past npr an exact zero; bank row j is
// (pair j / TT_GRP, operand (j / SS) % TT_OPS: g0 or g1, element j % SS).  Consecutive threads
// take consecutive rows of one k (the right sources of a centroid are contiguous), not k fastest
// (ffi.fft's kernel lessons).
__device__ __forceinline__ void tt_gather(const lrx_c2* g0, const lrx_c2* g0t, const lrx_c2* g1,
                                          const lrx_c2* g1t, const UnfoldTab& t, const TileTabs& s, int b,
                                          int npr, lrx_c2* bank) {
    const int* ls = s.ls(b);
    const int* rs = s.rs(b);
    for (int i = threadIdx.x; i < NK * TT_ROWS; i += blockDim.x) {
        const int j = i % TT_ROWS, k = i / TT_ROWS;
        const int jp = j / TT_GRP, op = (j / SS) % TT_OPS, e = j % SS;
        bool valid = false;
        const lrx_c2* src = g0;
        if (jp < npr) {
            const int l = ls[(jp * NK + k) * NS + e / NR], r = rs[(jp * NK + k) * NR + e % NR];
            const int f = s.flag()[k];
            valid = l >= 0 && r >= 0;
            if (valid)
                src = (op ? ((f & 1) ? g1t : g1) : ((f & 1) ? g0t : g0)) + s.off()[k] + (long long)l * t.nl + r;
        }
        lrx_async::cell16(bank + tt_cell(j, k), src, valid);
    }
}

// The typed unfold of the staged cells in place, from shared tables only; ends with a barrier.
// NS consecutive lanes of one warp own one (k, operand group): lane d forms column d's phases and
// left = U g (pass 1), then, after a warp barrier, lane a forms row a of left U^dagger (pass 2),
// so the column-to-row exchange never leaves the warp.  Every lane of a warp runs the same number
// of rounds (the warp barrier needs the whole warp); k is fastest across the groups of a warp.
static_assert(lrx_kbox::kWarp % NS == 0, "a warp holds whole spin groups");
__device__ __forceinline__ void tt_finish(const TileTabs& s, int b, int npr, lrx_c2* bank) {
    const lrx_c2* u = s.u();
    const lrx_c2* mp = s.mp(b);
    const lrx_c2* np = s.np(b);
    const int* ls = s.ls(b);
    const int* rs = s.rs(b);
    constexpr int CS = NR * TT_RSTRIDE;            // cell (c, d) of a group at col[c * CS]
    constexpr int ITEMS = NK * TT_GT * NS;
    for (int i0 = 0; i0 < ITEMS; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x, g = i / NS, e = i % NS;
        const int k = g % NK, gi = g / NK, jp = gi / TT_OPS;
        const bool live = i < ITEMS && jp < npr;
        bool skip_pass2 = false;
        if (live) {                                    // pass 1: column d = e
            const int d = e;
            lrx_c2* col = bank + tt_cell(gi * SS + d, k);
            const int f = s.flag()[k];
            const bool conj_src = f & 2, conj_row = f & 4;
            const int r = rs[(jp * NK + k) * NR + d];
            const lrx_c2 nq = np[(jp * NR + d) * NK + k];
            lrx_c2 gcol[NS];
#pragma unroll
            for (int c = 0; c < NS; ++c) {
                lrx_c2 v = {0.0, 0.0};
                if (ls[(jp * NK + k) * NS + c] >= 0 && r >= 0) {
                    lrx_c2 sv = col[c * CS];
                    if (conj_src) sv.y = -sv.y;
                    v = lrx_mulf(lrx_mulf(mp[(jp * NS + c) * NK + k], sv), nq);
                    if (conj_row) v.y = -v.y;
                }
                gcol[c] = v;
            }
            if constexpr (NS == 1 && NR == 1) {
                const lrx_c2 u0 = u[k];
                if (u0.y == 0.0 && (u0.x == 1.0 || u0.x == -1.0)) {
                    col[0] = gcol[0];
                } else {
                    const double sc = fma(u0.x, u0.x, __dmul_rn(u0.y, u0.y));
                    col[0] = {__dmul_rn(gcol[0].x, sc), __dmul_rn(gcol[0].y, sc)};
                }
                skip_pass2 = true;
            } else {
                bool pm_id = false;
                if constexpr (NS == NR) {
                    const lrx_c2 u00 = u[k];
                    pm_id = (u00.y == 0.0 && (u00.x == 1.0 || u00.x == -1.0));
                    if (pm_id) {
                        const double s0 = u00.x;
#pragma unroll
                        for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                            for (int cc = 0; cc < NS; ++cc) {
                                const lrx_c2 uv = u[(aa * NS + cc) * NK + k];
                                if (aa == cc) {
                                    if (uv.x != s0 || uv.y != 0.0) pm_id = false;
                                } else if (uv.x != 0.0 || uv.y != 0.0) {
                                    pm_id = false;
                                }
                            }
                    }
                }
                if (pm_id) {
#pragma unroll
                    for (int aa = 0; aa < NS; ++aa) col[aa * CS] = gcol[aa];
                    skip_pass2 = true;
                } else {
#pragma unroll
                    for (int aa = 0; aa < NS; ++aa) {
                        lrx_c2 v = {0.0, 0.0};
#pragma unroll
                        for (int c = 0; c < NS; ++c) lrx_cmac(v, u[(aa * NS + c) * NK + k], gcol[c]);
                        col[aa * CS] = v;
                    }
                }
            }
        }
        __syncwarp();
        if (live && !skip_pass2) {                     // pass 2: row a = e
            lrx_c2* row = bank + tt_cell(gi * SS + e * NR, k);
            lrx_c2 left[NR];
#pragma unroll
            for (int d = 0; d < NR; ++d) left[d] = row[d * TT_RSTRIDE];
#pragma unroll
            for (int bb = 0; bb < NR; ++bb) {
                lrx_c2 v = {0.0, 0.0};
#pragma unroll
                for (int d = 0; d < NR; ++d) lrx_cmac_conj(v, left[d], u[(bb * NR + d) * NK + k]);
                row[bb * TT_RSTRIDE] = v;
            }
        }
        __syncwarp();
    }
    __syncthreads();
}
#endif

#if LRX_MODE == 7 || LRX_MODE == 8
#include "kbox_stage.cuh"
// Two-stage (y, x) IBZ output pruning helpers shared by Mode 7 (m7f, m7s, tt) and Mode 8
// single-arm: precompute the active kz set Pi_z(S_out) and active (ky, kz) set Pi_yz(S_out) once
// per block from kout, then run forward y-FFTs only on active kz and forward x-FFTs only on active
// (ky, kz).  Preserves O(N log N) cuFFTDx line FFTs and is bit-exact at every stored kout[k] >= 0.
__device__ __forceinline__ void lrx_mark_out_plane(const UnfoldTab& t, unsigned short* __restrict__ apnt) {
    for (int p = threadIdx.x; p < NY * NZ; p += blockDim.x) {
        bool any = (t.kout == nullptr);
        if (!any) {
#pragma unroll 1
            for (int kx = 0; kx < NX; ++kx) {
                if (__ldg(t.kout + kx * NY * NZ + p) >= 0) { any = true; break; }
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
        using G = lrx_kbox::Geo<NX, NY, NZ>;
        const int n_lines = NX * n_akz;
        if (n_lines > 0) {
            int j, li;
            for (int l = threadIdx.x; l < TR * n_lines; l += blockDim.x) {
                lrx_kbox::line_of<TR>(l, n_lines, j, li);
                const int kx = li / n_akz, kz = int(akz[li - kx * n_akz]);
                lrx_kbox::line_fft<NY, LRX_SM, cufftdx::fft_direction::forward>(
                    bank + j * G::RS + kx * NY * G::ZP + kz, G::ZP);
            }
        }
        __syncthreads();
    }
}
template <int TR>
__device__ __forceinline__ void lrx_pruned_fwd_x(lrx_c2* __restrict__ bank,
                                                 const unsigned short* __restrict__ apnt, int n_apnt) {
    if constexpr (NX > 1) {
        using G = lrx_kbox::Geo<NX, NY, NZ>;
        if (n_apnt > 0) {
            int j, li;
            for (int l = threadIdx.x; l < TR * n_apnt; l += blockDim.x) {
                lrx_kbox::line_of<TR>(l, n_apnt, j, li);
                const int pnt = int(apnt[li]);
                lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::forward>(
                    bank + j * G::RS + G::plane_at(pnt), NY * G::ZP);
            }
        }
        __syncthreads();
    }
}
template <int TR, class Store>
__device__ __forceinline__ void lrx_pruned_store_tile(const lrx_c2* __restrict__ bank, long long col0,
                                                      long long ncols, const Store& st,
                                                      const unsigned short* __restrict__ apnt, int n_apnt) {
    using G = lrx_kbox::Geo<NX, NY, NZ>;
    const int n_items = TR * NX * n_apnt;
    for (int i = threadIdx.x; i < n_items; i += blockDim.x) {
        const int j = i % TR;
        const int q = i / TR;
        const int kx = q / n_apnt;
        const int pnt = int(apnt[q - kx * n_apnt]);
        const int k = kx * NY * NZ + pnt;
        if (col0 + j < ncols) st.put(k, col0 + j, bank[j * G::RS + G::at(k)]);
    }
    __syncthreads();
}

// Pruned forward (z, y) plane pass + store for 3-pass palindrome split arms (Mode 7 arm1, Mode 8 split).
// Because forward x-FFT already ran in phase 1 (registers), kx is already in frequency space:
//   - Planes kx with no kept kout[kx * NY * NZ + p] >= 0 are skipped completely.
//   - On active kx planes, forward y-FFT runs only on active kz; only kept entries call st.put.
template <int TP, class Load, class Store>
__device__ void lrx_pruned_plane_fwd_store(
    lrx_c2* __restrict__ sm, long long ncols, const Load& ld, const Store& st,
    const int* __restrict__ kout, const lrx_kbox::Live& lv) {
    using G = lrx_kbox::Geo<NX, NY, NZ>;
    __shared__ unsigned short akz_sm[NZ];
    __shared__ unsigned char kz_flag[NZ];
    __shared__ int n_akz;
    const long long b = lv.b(), e = lv.e(ncols), nct = (e - b + TP - 1) / TP;
    for (long long w = blockIdx.x; w < (long long)NX * nct; w += gridDim.x) {
        const int kx = int(w / nct);
        const long long c0 = b + (w % nct) * TP;
        for (int kz = threadIdx.x; kz < NZ; kz += blockDim.x) {
            unsigned char any = (kout == nullptr) ? 1u : 0u;
            if (!any) {
                const int base = kx * NY * NZ + kz;
                for (int ky = 0; ky < NY; ++ky) {
                    if (__ldg(kout + base + ky * NZ) >= 0) { any = 1u; break; }
                }
            }
            kz_flag[kz] = any;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int nz = 0;
            for (int kz = 0; kz < NZ; ++kz)
                if (kz_flag[kz]) akz_sm[nz++] = static_cast<unsigned short>(kz);
            n_akz = nz;
        }
        __syncthreads();
        if (n_akz == 0) continue;
        for (int i = threadIdx.x; i < NY * NZ * TP; i += blockDim.x) {
            const int t = i % TP, p = i / TP, k = kx * NY * NZ + p;
            lrx_c2* dst = sm + t * G::PR + G::plane_at(p);
            if (c0 + t < e) lrx_async::copy<16>(dst, ld.stage(k, c0 + t));
            else { dst->x = 0.0; dst->y = 0.0; }
        }
        lrx_async::commit();
        lrx_async::wait_all();
        __syncthreads();
        if constexpr (NZ > 1) {
            for (int l = threadIdx.x; l < TP * NY; l += blockDim.x) {
                int j, li;
                lrx_kbox::line_of<TP>(l, NY, j, li);
                lrx_kbox::line_fft<NZ, LRX_SM, cufftdx::fft_direction::forward>(
                    sm + j * G::PR + li * G::ZP, 1);
            }
            __syncthreads();
        }
        if constexpr (NY > 1) {
            const int n_lines = n_akz;
            for (int l = threadIdx.x; l < TP * n_lines; l += blockDim.x) {
                int j, li;
                lrx_kbox::line_of<TP>(l, n_lines, j, li);
                const int kz = int(akz_sm[li]);
                lrx_kbox::line_fft<NY, LRX_SM, cufftdx::fft_direction::forward>(
                    sm + j * G::PR + kz, G::ZP);
            }
            __syncthreads();
        }
        const int n_pts = NY * n_akz;
        for (int i = threadIdx.x; i < n_pts * TP; i += blockDim.x) {
            const int t = i % TP, q = i / TP;
            const int ky = q / n_akz, kz = int(akz_sm[q - ky * n_akz]);
            const int p = ky * NZ + kz, k = kx * NY * NZ + p;
            if (c0 + t < e) st.put(k, c0 + t, sm[t * G::PR + G::plane_at(p)]);
        }
        __syncthreads();
    }
    lrx_kbox::zero_dead<NX * NY * NZ, lrx_c2>(ncols, lv, st);
}
#endif

#if LRX_MODE == 7
// Mode 7 on the k-box stage (kbox_stage.cuh), as mode 11: tiles of TRC columns, column c = pair
// c / SSO, spin element (a, b) = ((c % SSO) / NA, c % NA) of the stored block; pair = (stored x
// block row, y) (lrx_x_block).  Load, inverse transform, the Mid V[k, x, y] (W_R), forward
// transform, the scaled store through kout.  The load forms lrx_unfold_pair and lrx_spin_row, the
// Mid is lrx_mul, the store scales as the family's resident kernel did, and each line sees the same
// cuFFTDx thread FFT on the same inputs in the same axis order: bitwise with the resident arm this
// replaced.  Two loads, chosen at build (LRX_TT): the register load (a thread per (k, pair) forms a
// whole spin group; a tile narrower than one group forms one element per column), or the tile
// tables (n_s 4; tt_* above): a persistent grid, tile n + 1's tables (with its W_R) beside tile n's
// gather.
#include "kbox_stage.cuh"
constexpr int TRC = LRX_TR;                    // tile columns
using KG = lrx_kbox::Geo<NX, NY, NZ>;

struct M7Store {                               // U[(ko, a, rx, b, y)], full-k row k at kout[k]
    lrx_c2* y;
    const UnfoldTab* t;
    long long rows, my;
    double scale;
    long long c0;                              // the split arm's chunk: its first column
    __device__ void put(int k, long long col, lrx_c2 v) const {
        const long long ko = lrx_out_row(*t, k);
        if (ko < 0) return;
        const long long pr = (c0 + col) / SSO, rx = pr / my, yy = pr - rx * my;
        const int m = int((c0 + col) % SSO), a = m / NA, b = m % NA;
        y[((ko * NA + a) * rows + rx) * (my * NA) + b * my + yy] = {v.x * scale, v.y * scale};
    }
};

#if LRX_TT
static_assert(TRC == TT_ROWS, "the host passes the tile's pairs and columns together");
#else
static_assert(TRC % SSO == 0, "tiles hold whole spin groups");
struct M7Load {                                // the register load of the typed unfold, whole groups
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab* t;
    long long my, pairs, p0;                   // p0: the split arm's chunk, its first pair
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long ncols) const {
        lrx_unfold_direct(view, gp, gt, *t, p0, my, pairs, k0, k1, col0, width, ncols);
    }
};

struct M7Mid {                                 // the kernel V[k, x, y] of a pair, times its columns
    const lrx_c2* __restrict__ kern;
    XBlock xb;
    long long my, p0;
    __device__ lrx_c2 w(int k, long long pr) const {
        const long long rx = pr / my, yy = pr - rx * my;
        return kern[((long long)k * xb.mx + min(lrx_x_of(xb, rx), xb.mx - 1)) * my + yy];
    }
    __device__ lrx_c2 operator()(int k, long long col, lrx_c2 v) const { return lrx_mul(v, w(k, p0 + col / SSO)); }
    template <class Get>                       // whole groups: one thread per (k, pair) reads V once
    __device__ void group(int k, long long pr, const Get& get) const {
        const lrx_c2 wv = w(k, pr);
#pragma unroll
        for (int q = 0; q < SSO; ++q) get(q) = lrx_mul(get(q), wv);
    }
};
#endif

#ifndef LRX_M7W
#define LRX_M7W 0
#endif

// Scalar W parent unfold (SL=SR=1, bit-identical to mode 9's WedgeLoad).
__device__ __forceinline__ lrx_c2 lrx_unfold_scalar_w(
    const lrx_c2* __restrict__ wp, const lrx_c2* __restrict__ wt,
    const UnfoldTab& tw, int k, long long xx, long long yy) {
    const int ls = __ldg(tw.lsrc + (long long)k * tw.ml + xx);
    const int rs = __ldg(tw.rsrc + (long long)k * tw.nl + yy);
    if (ls < 0 || rs < 0) return lrx_c2{0.0, 0.0};
    const bool anti = __ldg(tw.trs + k) != 0;
    const lrx_c2* src = ((anti && tw.conj_trs == 0) ? wt : wp) + (long long)__ldg(tw.row + k) * tw.ml * tw.nl;
    lrx_c2 sv = src[(long long)ls * tw.nl + rs];
    if (anti && tw.conj_trs == 2) sv.y = -sv.y;
    const lrx_c2 mp = lrx_ldg_c2(reinterpret_cast<const lrx_c2*>(tw.mph) + (long long)k * tw.ml + xx);
    const lrx_c2 np = lrx_ldg_c2(reinterpret_cast<const lrx_c2*>(tw.nph) + (long long)k * tw.nl + yy);
    lrx_c2 g = lrx_mulf(lrx_mulf(mp, sv), np);
    if (anti && tw.conj_trs == 1) g.y = -g.y;
    const lrx_c2 uu = lrx_ldg_c2(reinterpret_cast<const lrx_c2*>(tw.spin) + k);
    if (!tw.spin_r) {
        if (uu.y == 0.0 && (uu.x == 1.0 || uu.x == -1.0)) return g;
        const double s = fma(uu.x, uu.x, __dmul_rn(uu.y, uu.y));
        return lrx_c2{__dmul_rn(g.x, s), __dmul_rn(g.y, s)};
    }
    const lrx_c2 ur = lrx_ldg_c2(reinterpret_cast<const lrx_c2*>(tw.spin_r) + k);
    if (uu.y == 0.0 && ur.y == 0.0 && uu.x == ur.x && (uu.x == 1.0 || uu.x == -1.0)) return g;
    lrx_c2 left = {0.0, 0.0}, out = {0.0, 0.0};
    lrx_cmac(left, uu, g);
    lrx_cmac_conj(out, left, ur);
    return out;
}

// Mode 7 scalar W load for split arms (arm1/arm2) and single-arm chain/tt.
struct M7WLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *wp, *wt;
    const UnfoldTab* tw;
    XBlock xb;
    long long my, pairs, p0;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width, long long ncols) const {
        for (int i = threadIdx.x; i < (k1 - k0) * width; i += blockDim.x) {
            const int k = k0 + i / width, j = i % width;
            const long long pr = p0 + col0 + j;
            lrx_c2 v = {0.0, 0.0};
            if (col0 + j < ncols && pr < pairs) {
                const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
                if (xx < xb.mx) v = lrx_unfold_scalar_w(wp, wt, *tw, k, xx, yy);
            }
            view(k, j) = v;
        }
    }
};

struct M7MidWChunk {                           // LRX_M7W split arm1/arm2: chunk W_R (k-leading or k-minor)
    const lrx_c2* __restrict__ yw;
    long long npairs;
    bool kminor;
    __device__ lrx_c2 operator()(int k, long long col, lrx_c2 v) const {
        const long long lp = col / SSO;
        const lrx_c2 wv = kminor ? yw[lp * KG::NK + k] : yw[(long long)k * npairs + lp];
        return lrx_mul(v, wv);
    }
};

struct M7MidWBank {                            // LRX_M7W single-arm chain: tile W_R in SMEM
    const lrx_c2* smw;
    long long g0;
    template <class Get>
    __device__ void group(int k, long long pr, const Get& get) const {
        const lrx_c2 wv = smw[(pr - g0) * KG::RS + KG::at(k)];
#pragma unroll
        for (int q = 0; q < SSO; ++q) get(q) = lrx_mul(get(q), wv);
    }
};

#ifndef LRX_M7F
#define LRX_M7F 0
#endif
#ifndef LRX_M7F_SMEM_KOUT
#define LRX_M7F_SMEM_KOUT 0
#endif
#ifndef LRX_M7F_SMEM_SPIN
#define LRX_M7F_SMEM_SPIN 0
#endif
#ifndef LRX_M7F_DB
#define LRX_M7F_DB 0
#endif
#ifndef LRX_M7_TT_PRUNE
#define LRX_M7_TT_PRUNE 0
#endif
#if LRX_M7F && !LRX_TT
// The fused single-arm tile (LRX_M7F: the host sets it for the single arm's register load with
// whole groups of NS <= 2).  The same lines, the same products and the same axis order as the
// stage_tile / transform3 / mid_group_tile / transform3 / store_tile chain (bitwise), with the
// thread-to-data map, persistent-grid SMEM caching, output pruning, and warp-cooperative pipelined
// gather:
//   Persistent block setup (once per block): preload kout (SMEM when budget allows), spin (full
//      SMEM table or 1-byte spin-class tag when keeping 2 blocks/SM), and compacted active_kz /
//      active_pnt IBZ output masks.
//   A0+A1+A2 gather: chunk-pipelined with cp.async wait_prior<1>() overlapping chunk c+1's issue
//      against chunk c's finish; for NS = 2, 4-lane-per-item warp-cooperative cell issue coalesces
//      adjacent spin columns (ported from m11f).
//   inverse z, y passes in shared memory (transform3's).
//   C  inverse x + the Mid: one thread per ((ky, kz), column) holds its x line in registers,
//      transforms it and multiplies W_R[k, x, y] loaded once per spin group (lane % SSO == 0) and
//      broadcast across spin lanes by __shfl_sync (4x/16x fewer W_R reads).
//   forward z pass + compacted forward y pass (active_kz only: Pi_z(S_out) pruning).
//   F  compacted forward x + store (active_pnt only: Pi_yz(S_out) pruning, reading cached kout).
// Tile order: the tiles walk the live pairs in kbox_stage.cuh's orbit_pair order instead of row by row.
namespace m7f {
constexpr int NT = TRC;
constexpr int TPP = TRC / SSO;                 // pairs per tile
constexpr long long BANK_STRIDE = (long long)TRC * KG::RS;
constexpr long long BANK_BYTES =
    ((LRX_M7F_DB ? 2LL : 1LL) * BANK_STRIDE + (LRX_M7W ? (long long)TPP * KG::RS : 0LL)) * 16;
constexpr long long APNT_BYTES = ((2LL * NY * NZ + 15) / 16) * 16;
constexpr long long KOUT_BYTES = LRX_M7F_SMEM_KOUT ? ((4LL * KG::NK + 15) / 16) * 16 : 0;

struct Span {                                  // the live pairs: block rows [lo, lo + nrow) x [0, my)
    long long cb, ce;                          // live columns [cb, ce)
    long long lo, nrow, my, pairs;
    XBlock xb;
};
__device__ __forceinline__ Span span_of(long long cb, long long ce, long long my, long long pairs,
                                        const XBlock& xb) {
    const long long per_row = my * SSO;
    return Span{cb, ce, cb / per_row, (ce - cb) / per_row, my, pairs, xb};
}
struct ColInfo {                               // tile column j of the tile at col0
    long long pr, rx, yy, xx;                  // pair, its block row, right centroid, left centroid
    int a, b;                                  // spin element of the stored block
    bool live, real;                           // col < ce; a real source pair (pr < pairs, xx < mx)
};
__device__ __forceinline__ ColInfo col_info(const Span& s, long long col) {
    ColInfo c;
    c.live = col < s.ce;
    const int m = int((col - s.cb) % SSO);
    c.a = m / NA;
    c.b = m % NA;
    if (c.live) {                              // live pair (col - cb) / SSO in the orbit order
        int r, yy;
        lrx_kbox::orbit_pair((col - s.cb) / SSO, int(s.nrow), int(s.my), r, yy);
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

// The tile's pairs, formed once per tile (the divisions of the blocked order and the x block stay
// out of the phases).
using PInfo = lrx_kbox::PairInfo;
__device__ __forceinline__ void fill_pinfo(PInfo* pi, const Span& sp, long long col0) {
    for (int jp = threadIdx.x; jp < TPP; jp += blockDim.x) {
        const ColInfo ci = col_info(sp, col0 + (long long)jp * SSO);
        pi[jp] = PInfo{int(ci.xx), int(ci.yy), int(ci.rx), (ci.live ? 1 : 0) | (ci.real ? 2 : 0)};
    }
}

__device__ __forceinline__ int kout_of(const UnfoldTab& t, const int* __restrict__ kout_sm, int k) {
#if LRX_M7F_SMEM_KOUT
    (void)t;
    return kout_sm[k];
#else
    (void)kout_sm;
    return int(lrx_out_row(t, k));
#endif
}

// Preload block-persistent SMEM tables (kout, spin / spin_tag, active_pnt / active_kz) and tile 0's
// PInfo once per persistent block.  Ends synchronized.
__device__ __forceinline__ void preload(const UnfoldTab& t, const Span& sp, long long col0,
                                        PInfo* __restrict__ p0, unsigned short* __restrict__ apnt_sm,
                                        int* __restrict__ kout_sm, lrx_c2* __restrict__ spin_sm,
                                        unsigned char* __restrict__ stag_sm,
                                        unsigned short* __restrict__ akz, int& n_apnt, int& n_akz) {
    (void)kout_sm;
    (void)spin_sm;
    (void)stag_sm;
#if LRX_M7F_SMEM_KOUT
    for (int k = threadIdx.x; k < KG::NK; k += blockDim.x)
        kout_sm[k] = t.kout ? __ldg(t.kout + k) : k;
#endif
#if LRX_M7F_SMEM_SPIN == 1
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
    for (int i = threadIdx.x; i < KG::NK * NS * NS; i += blockDim.x)
        spin_sm[i] = lrx_ldg_c2(spin_g + i);
#elif LRX_M7F_SMEM_SPIN == 2
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
    for (int k = threadIdx.x; k < KG::NK; k += blockDim.x) {
        unsigned char tag = 3u;
#if LRX_NS == 1
        const lrx_c2 u0 = lrx_ldg_c2(spin_g + k);
        tag = (u0.y == 0.0 && (u0.x == 1.0 || u0.x == -1.0)) ? 0u : 1u;
#elif LRX_NS == 2
        const lrx_c2* uk = spin_g + (long long)k * 4;
        const lrx_c2 u00 = lrx_ldg_c2(uk + 0), u01 = lrx_ldg_c2(uk + 1);
        const lrx_c2 u10 = lrx_ldg_c2(uk + 2), u11 = lrx_ldg_c2(uk + 3);
        if (u01.x == 0.0 && u01.y == 0.0 && u10.x == 0.0 && u10.y == 0.0) {
            tag = (u00.y == 0.0 && u11.y == 0.0 &&
                   ((u00.x == 1.0 && u11.x == 1.0) || (u00.x == -1.0 && u11.x == -1.0))) ? 0u : 1u;
        } else if (u00.x == 0.0 && u00.y == 0.0 && u11.x == 0.0 && u11.y == 0.0) {
            tag = 2u;
        }
#endif
        stag_sm[k] = tag;
    }
#endif
    lrx_mark_out_plane(t, apnt_sm);
    if (col0 < sp.ce) fill_pinfo(p0, sp, col0);
    __syncthreads();
    lrx_compact_out_plane(apnt_sm, akz, n_apnt, n_akz);
    __syncthreads();
}

// Apply U[k] g U[k]^dagger using the block-cached spin table or spin-class tag (bit-identical to
// lrx_spin_apply_same<NS>).
__device__ __forceinline__ void apply_spin_cached(const lrx_c2* __restrict__ spin_g,
                                                  const lrx_c2* __restrict__ spin_sm,
                                                  const unsigned char* __restrict__ stag_sm,
                                                  int k, const lrx_c2 (&g)[NS][NS],
                                                  lrx_c2 (&out)[NS][NS]) {
    (void)spin_g;
    (void)spin_sm;
    (void)stag_sm;
#if LRX_M7F_SMEM_SPIN == 1
    lrx_c2 uu[NS][NS];
    const lrx_c2* uk = spin_sm + (long long)k * NS * NS;
#pragma unroll
    for (int aa = 0; aa < NS; ++aa)
#pragma unroll
        for (int bb = 0; bb < NS; ++bb) uu[aa][bb] = uk[aa * NS + bb];
    lrx_spin_apply_same<NS>(uu, g, out);
#elif LRX_M7F_SMEM_SPIN == 2
    const unsigned char tag = stag_sm[k];
    if (tag == 0u) {
#pragma unroll
        for (int aa = 0; aa < NS; ++aa)
#pragma unroll
            for (int bb = 0; bb < NS; ++bb) out[aa][bb] = g[aa][bb];
        return;
    }
#if LRX_NS == 1
    const lrx_c2 u0 = lrx_ldg_c2(spin_g + k);
    const double s = fma(u0.x, u0.x, __dmul_rn(u0.y, u0.y));
    out[0][0] = {__dmul_rn(g[0][0].x, s), __dmul_rn(g[0][0].y, s)};
#elif LRX_NS == 2
    const lrx_c2* uk = spin_g + (long long)k * 4;
    if (tag == 1u) {
        const lrx_c2 u00 = lrx_ldg_c2(uk + 0), u11 = lrx_ldg_c2(uk + 3);
        const double s00 = fma(u00.x, u00.x, __dmul_rn(u00.y, u00.y));
        const double s11 = fma(u11.x, u11.x, __dmul_rn(u11.y, u11.y));
        const lrx_c2 p01 = {fma(u00.x, u11.x, __dmul_rn(u00.y, u11.y)),
                            fma(u00.y, u11.x, -__dmul_rn(u00.x, u11.y))};
        const lrx_c2 p10 = {p01.x, -p01.y};
        out[0][0] = {__dmul_rn(g[0][0].x, s00), __dmul_rn(g[0][0].y, s00)};
        out[1][1] = {__dmul_rn(g[1][1].x, s11), __dmul_rn(g[1][1].y, s11)};
        out[0][1] = lrx_mulf(p01, g[0][1]);
        out[1][0] = lrx_mulf(p10, g[1][0]);
        return;
    }
    if (tag == 2u) {
        const lrx_c2 u01 = lrx_ldg_c2(uk + 1), u10 = lrx_ldg_c2(uk + 2);
        const double s01 = fma(u01.x, u01.x, __dmul_rn(u01.y, u01.y));
        const double s10 = fma(u10.x, u10.x, __dmul_rn(u10.y, u10.y));
        const lrx_c2 p01 = {fma(u01.x, u10.x, __dmul_rn(u01.y, u10.y)),
                            fma(u01.y, u10.x, -__dmul_rn(u01.x, u10.y))};
        const lrx_c2 p10 = {p01.x, -p01.y};
        out[0][0] = {__dmul_rn(g[1][1].x, s01), __dmul_rn(g[1][1].y, s01)};
        out[1][1] = {__dmul_rn(g[0][0].x, s10), __dmul_rn(g[0][0].y, s10)};
        out[0][1] = lrx_mulf(p01, g[1][0]);
        out[1][0] = lrx_mulf(p10, g[0][1]);
        return;
    }
    lrx_c2 uu[2][2];
    uu[0][0] = lrx_ldg_c2(uk + 0); uu[0][1] = lrx_ldg_c2(uk + 1);
    uu[1][0] = lrx_ldg_c2(uk + 2); uu[1][1] = lrx_ldg_c2(uk + 3);
    lrx_spin_row(uu, uu, g, 0, out[0]);
    lrx_spin_row(uu, uu, g, 1, out[1]);
#endif
#else
    lrx_c2 uu[NS][NS];
#pragma unroll
    for (int aa = 0; aa < NS; ++aa)
#pragma unroll
        for (int bb = 0; bb < NS; ++bb) uu[aa][bb] = lrx_ldg_c2(spin_g + ((long long)k * NS + aa) * NS + bb);
    lrx_spin_apply_same<NS>(uu, g, out);
#endif
}

constexpr int GITEMS = KG::NK * TPP;           // (k, pair) items of a tile
constexpr int GCHUNKS = (GITEMS + LRX_THREADS - 1) / LRX_THREADS;
static_assert(LRX_THREADS % 32 == 0, "m7f gather requires whole warps");
static_assert(!LRX_M7F_DB || GCHUNKS == 1, "m7f double-buffered gather requires GCHUNKS == 1");

struct ChunkMeta {
    int k;
    int jp;
    unsigned vmask;                            // bits 0..NS*NS-1 valid cells; bit 16 antiunitary
};

// Issue one chunk [i0, i0 + LRX_THREADS) of cp.async raw cell copies into bank and commit.
__device__ __forceinline__ ChunkMeta gather_issue_chunk(
    lrx_c2* __restrict__ bank, const lrx_c2* __restrict__ gp,
    const lrx_c2* __restrict__ gt, const UnfoldTab& t,
    const PInfo* __restrict__ pi, int i0) {
    const int i = i0 + threadIdx.x;
    const bool inb = i < GITEMS;
    const int k = inb ? (i / TPP) : 0;
    const int jp = inb ? (i - k * TPP) : 0;
    const PInfo p = inb ? pi[jp] : PInfo{0, 0, 0, 0};
    const bool real = inb && ((p.flags & 2) != 0);
    int ls[NS], rs[NS];
#pragma unroll
    for (int c = 0; c < NS; ++c) { ls[c] = -1; rs[c] = -1; }
    long long roff = 0;                        // >= 0: gp offset; < 0: gt at (-1 - roff)
    unsigned vm = 0u;
    if (real) {
        const bool anti = __ldg(t.trs + k) != 0;
        if (anti) vm = 1u << 16;
        roff = (long long)__ldg(t.row + k) * t.ml * t.nl;
        if (anti && t.conj_trs == 0) roff = -1 - roff;
        lrx_kbox::load_ns<NS>(t.lkf + ((long long)p.xx * KG::NK + k) * NS, ls);
        lrx_kbox::load_ns<NS>(t.rkf + ((long long)p.yy * KG::NK + k) * NS, rs);
#pragma unroll
        for (int c = 0; c < NS; ++c)
#pragma unroll
            for (int d = 0; d < NS; ++d)
                if (ls[c] >= 0 && rs[d] >= 0) vm |= 1u << (c * NS + d);
    }
#if LRX_NS == 2
    // Warp-cooperative lane-per-cell A1: 4 lanes per item (8 items/round x 4 rounds = 32),
    // coalescing adjacent d = 0, 1 spin columns into 32-byte sectors.
    const int lane = threadIdx.x & 31;
    const int e = lane & 3, c = e >> 1, d = e & 1;
    const int wbase = i0 + (threadIdx.x & ~31);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sl = 8 * r + (lane >> 2);
        const int ii = wbase + sl;
        const long long ro = __shfl_sync(0xffffffffu, roff, sl);
        const int ql0 = __shfl_sync(0xffffffffu, ls[0], sl);
        const int ql1 = __shfl_sync(0xffffffffu, ls[1], sl);
        const int qr0 = __shfl_sync(0xffffffffu, rs[0], sl);
        const int qr1 = __shfl_sync(0xffffffffu, rs[1], sl);
        if (ii < GITEMS) {
            const int kk = ii / TPP, jj = ii - kk * TPP;
            const int l = c ? ql1 : ql0;
            const int r_idx = d ? qr1 : qr0;
            const bool ok = l >= 0 && r_idx >= 0;
            const bool part = ro < 0;
            const lrx_c2* src = (part ? gt : gp) + (part ? -1 - ro : ro) + (long long)l * t.nl + r_idx;
            lrx_async::cell16(bank + (jj * SSO + e) * KG::RS + KG::at(kk), ok ? src : gp, ok);
        }
    }
#else
    if (inb) {
        const bool part = roff < 0;
        const lrx_c2* src = (part ? gt : gp) + (part ? -1 - roff : roff);
        lrx_c2* cell = bank + (jp * SSO) * KG::RS + KG::at(k);
#pragma unroll
        for (int c = 0; c < NS; ++c) {
#pragma unroll
            for (int d = 0; d < NS; ++d) {
                const bool ok = ls[c] >= 0 && rs[d] >= 0;
                lrx_async::cell16(cell + (c * NS + d) * KG::RS,
                                  ok ? src + (long long)ls[c] * t.nl + rs[d] : gp, ok);
            }
        }
    }
#endif
    lrx_async::commit();
    return ChunkMeta{k, jp, vm};
}

// Apply phases, TRS conjugation, and spin action to one landed chunk in bank.
__device__ __forceinline__ void gather_finish_chunk(
    lrx_c2* __restrict__ bank, const UnfoldTab& t, const PInfo* __restrict__ pi,
    const ChunkMeta& m, const lrx_c2* __restrict__ spin_sm,
    const unsigned char* __restrict__ stag_sm) {
    constexpr unsigned kAllValid = (1u << (NS * NS)) - 1u;
    if ((m.vmask & kAllValid) == 0u) return;   // invalid/empty cells already zero-filled by cp.async
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin_g = reinterpret_cast<const lrx_c2*>(t.spin);
    const PInfo p = pi[m.jp];
    lrx_c2* cell = bank + (m.jp * SSO) * KG::RS + KG::at(m.k);
    const bool anti = (m.vmask & (1u << 16)) != 0u;
    const bool conj_row = anti && t.conj_trs == 1;
    const bool conj_src = anti && t.conj_trs == 2;
    lrx_c2 g[NS][NS], out[NS][NS], nph_v[NS];
    const long long rbase = (long long)m.k * t.nl + (long long)p.yy * NS;
#pragma unroll
    for (int d = 0; d < NS; ++d) nph_v[d] = lrx_ldg_c2(nph + rbase + d);
    const long long lbase = (long long)m.k * t.ml + (long long)p.xx * NS;
#pragma unroll
    for (int c = 0; c < NS; ++c) {
        const lrx_c2 mp = lrx_ldg_c2(mph + lbase + c);
#pragma unroll
        for (int d = 0; d < NS; ++d) {
            lrx_c2 v = {0.0, 0.0};
            if (m.vmask & (1u << (c * NS + d))) {
                lrx_c2 sv = cell[(c * NS + d) * KG::RS];
                if (conj_src) sv.y = -sv.y;
                v = lrx_mulf(lrx_mulf(mp, sv), nph_v[d]);
                if (conj_row) v.y = -v.y;
            }
            g[c][d] = v;
        }
    }
    apply_spin_cached(spin_g, spin_sm, stag_sm, m.k, g, out);
#pragma unroll
    for (int aa = 0; aa < NS; ++aa)
#pragma unroll
        for (int bb = 0; bb < NS; ++bb) cell[(aa * NS + bb) * KG::RS] = out[aa][bb];
}

// A0 + A1 + A2 chunk-pipelined with cp.async wait_prior<1>() (and 4-lane-per-item warp-cooperative
// cell issue for NS = 2, ported from m11f).  Ends with a barrier.
__device__ __forceinline__ void gather(lrx_c2* __restrict__ bank, const lrx_c2* __restrict__ gp,
                                       const lrx_c2* __restrict__ gt, const UnfoldTab& t,
                                       const PInfo* __restrict__ pi,
                                       const lrx_c2* __restrict__ spin_sm,
                                       const unsigned char* __restrict__ stag_sm) {
    ChunkMeta cur = gather_issue_chunk(bank, gp, gt, t, pi, 0);
    for (int ch = 0; ch < GCHUNKS; ++ch) {
        ChunkMeta nxt{0, 0, 0u};
        if (ch + 1 < GCHUNKS) {
            nxt = gather_issue_chunk(bank, gp, gt, t, pi, (ch + 1) * LRX_THREADS);
            lrx_async::wait_prior<1>();            // chunk ch landed; chunk ch + 1 stays in flight
        } else {
            lrx_async::wait_all();
        }
#if LRX_NS == 2
        __syncwarp();                              // publish cells issued by peer lanes in this warp
#endif
        gather_finish_chunk(bank, t, pi, cur, spin_sm, stag_sm);
        cur = nxt;
    }
    __syncthreads();
}

#if LRX_M7W
// Unfold scalar W from parent wedge tiles directly into smw (TPP * KG::RS) and IFFT in SMEM.
__device__ __forceinline__ void gather_w(lrx_c2* __restrict__ smw, const lrx_c2* __restrict__ wp,
                                         const lrx_c2* __restrict__ wt, const UnfoldTab& tw,
                                         const PInfo* __restrict__ pi) {
    for (int i = threadIdx.x; i < GITEMS; i += blockDim.x) {
        const int k = i / TPP, jp = i - k * TPP;
        const PInfo p = pi[jp];
        lrx_c2 v = {0.0, 0.0};
        if (p.flags & 2) v = lrx_unfold_scalar_w(wp, wt, tw, k, p.xx, p.yy);
        smw[jp * KG::RS + KG::at(k)] = v;
    }
    __syncthreads();
    lrx_kbox::transform3<NX, NY, NZ, TPP, LRX_SM, cufftdx::fft_direction::inverse>(smw);
}
#endif

// Phase C: inverse x and the Mid, in registers.  With LRX_M7W, W_R is read directly from SMEM
// (zero HBM reads, shared across all brackets in the tile); otherwise lane % SSO == 0 loads W_R
// from HBM and broadcasts across spin lanes by __shfl_sync.
__device__ __forceinline__ void mid_x(lrx_c2* __restrict__ bank, const lrx_c2* __restrict__ kern, const Span& sp,
                                      const PInfo* __restrict__ pi) {
    const XBlock& xb = sp.xb;
    const long long my = sp.my;
    constexpr int ITEMS = NY * NZ * NT;
    constexpr bool kShflW = (SSO > 1) && (SSO <= 32) && ((SSO & (SSO - 1)) == 0);
    const long long kxs = (long long)NY * NZ * xb.mx * my;    // W_R stride of one kx step
    for (int i0 = 0; i0 < ITEMS; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool active = i < ITEMS;
        const int j = active ? (i % NT) : 0;
        const int pnt = active ? (i / NT) : 0;
        const PInfo q = active ? pi[j / SSO] : PInfo{0, 0, 0, 0};
        const bool live = active && ((q.flags & 1) != 0);
        lrx_c2* p = active ? (bank + j * KG::RS + KG::plane_at(pnt)) : nullptr;
        lrx_c2 v[NX];
        if (active) {
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * KG::ZP];
            if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::inverse>(v, 1);
        }
#if LRX_M7W
        (void)kxs; (void)my; (void)xb; (void)kShflW;
        if (live) {
            const lrx_c2* __restrict__ wp = kern + (j / SSO) * KG::RS + KG::plane_at(pnt);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_mul(v[kx], wp[kx * NY * KG::ZP]);
        }
#else
        if constexpr (kShflW) {
            const int src_lane = (threadIdx.x & 31) & ~(SSO - 1);
            const bool is_leader = (threadIdx.x & (SSO - 1)) == 0;
            const long long xr = min((long long)q.xx, xb.mx - 1);
            const lrx_c2* __restrict__ kp = kern + ((long long)pnt * xb.mx + xr) * my + q.yy;
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) {
                lrx_c2 wk = {0.0, 0.0};
                if (live && is_leader) wk = lrx_ldg_c2(kp + kx * kxs);
                wk.x = __shfl_sync(0xffffffffu, wk.x, src_lane);
                wk.y = __shfl_sync(0xffffffffu, wk.y, src_lane);
                if (live) v[kx] = lrx_mul(v[kx], wk);
            }
        } else if (live) {
            const long long xr = min((long long)q.xx, xb.mx - 1);
            const lrx_c2* __restrict__ kp = kern + ((long long)pnt * xb.mx + xr) * my + q.yy;
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = lrx_mul(v[kx], lrx_ldg_c2(kp + kx * kxs));
        }
#endif
        if (active) {
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) p[kx * NY * KG::ZP] = v[kx];
        }
    }
    __syncthreads();
}

// Phase F: compacted forward x (active (ky, kz) lines only) and store of the rows kout keeps
// (reading SMEM-cached kout when enabled).  Ends with a barrier (the bank is reused).
__device__ __forceinline__ void store_x(const lrx_c2* __restrict__ bank, lrx_c2* __restrict__ y, const UnfoldTab& t,
                                        const Span& sp, double scale, const PInfo* __restrict__ pi,
                                        PInfo* __restrict__ pnext, long long col_next,
                                        const int* __restrict__ kout_sm,
                                        const unsigned short* __restrict__ apnt_sm, int n_apnt) {
    const XBlock& xb = sp.xb;
    const long long my = sp.my;
    if (col_next < sp.ce) fill_pinfo(pnext, sp, col_next);   // the next tile's pairs, before the barrier
    const int items = n_apnt * NT;
    for (int i = threadIdx.x; i < items; i += blockDim.x) {
        const int j = i % NT, pnt = int(apnt_sm[i / NT]);
        const PInfo q = pi[j / SSO];
        if (!(q.flags & 1)) continue;
        const int a = (j % SSO) / NA, b = j % NA;
        int ko[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) ko[kx] = kout_of(t, kout_sm, kx * NY * NZ + pnt);
        const lrx_c2* p = bank + j * KG::RS + KG::plane_at(pnt);
        lrx_c2 v[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * KG::ZP];
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::forward>(v, 1);
        const long long rows = xb.rows;
        const long long base = (a * rows + q.rx) * (my * NA) + b * my + q.yy;
        const long long kstride = (long long)NA * rows * (my * NA);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx)
            if (ko[kx] >= 0) y[ko[kx] * kstride + base] = {v[kx].x * scale, v[kx].y * scale};
    }
    __syncthreads();
}
}  // namespace m7f
#endif

#ifndef LRX_MINB
#define LRX_MINB 1
#endif
// yb, pb0, npairs: the split arms (a k-box that cannot hold a spin group of two or more columns a
// block) through the chunk yb of npairs * SSO columns, one entry point per pass so each runs at its
// own register budget (one kernel holds every pass at the largest pass's registers).  lrx_kconv:
// the plane (z, y) pass from the load.  LRX_ARM 1, as modes 2/3 (yb k-leading): lrx_kconv_mid the
// x pencil and the Mid, lrx_kconv_pass the plane (z, y) forward (phase 2) and the x pencil forward
// and the store (phase 3).  LRX_ARM 2, one column's box fits a block (yb k-minor): lrx_kconv_col
// the rest on the resident column (kbox_stage.cuh column_pass).  The same lines in the same axis
// order as the single arm: bitwise.
#define M7_ARGS const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, \
    const lrx_c2* __restrict__ kern, lrx_c2* __restrict__ y, UnfoldTab t, double scale, \
    lrx_c2* yb, long long pb0, long long npairs, int phase, const int* __restrict__ live, M7Extra ex
// live: the window rows [live[0], live[1]) of a padded pass (kbox_stage.cuh Live; null: all).
#define M7_LIVE(zero) lrx_kbox::Live::rows(live, (t.nl / NR) * SSO, pb0 * SSO, zero)
#ifndef LRX_M7S
#define LRX_M7S 0
#endif
#if LRX_ARM == 2 && LRX_M7S
// Arm 2 for whole groups of NS <= 2 (LRX_M7S: the host sets it with arm 2, the whole spin block and
// a column pass whose bank and line masks fit).  The same lines, products and axis order as the
// plane_pass / column_pass chain below (bitwise); changed are the thread-to-data map, the pass order
// of the pairs and the overlap of a column's HBM stage with the previous column's work:
//   plane pass (lrx_kconv): the pairs of a call in kbox_stage.cuh's orbit_pair order; a persistent
//     grid (one block per SM): a block owns a plane tile and runs its NX planes in turn, so a wave
//     holds whole orbit blocks and a parent's star members find its sources in L2; the gather as
//     m7f's (one thread per (k, pair) issues the NS*NS raw cells by cp.async into the plane, all of a
//     thread's items in flight before any wait, then the phases and U g U^dagger in place); each
//     plane also stores the tile's W_R on that plane pair-major (wt, beside the intermediate).
//   column pass (lrx_kconv_col): a persistent grid of one block per SM; per column the inverse x +
//     W_R Mid in registers (wt read in runs of k), forward z, y in shared memory, then the forward x lines go to registers,
//     the next column's stage is issued by cp.async into the freed bank, and the x transform and the
//     store of the kept rows (lines without one skipped) run while it lands.
// The intermediate yb holds the call's columns in that pair order (column c: pass pair pb0 + c / SSO),
// then the chunk's wt (nk per pair) at phase * SSO columns.
namespace m7s {
constexpr int PL = NY * NZ;                    // (ky, kz) points of a plane
constexpr int TPP = TRC / SSO;                 // pairs per plane tile
using PG = lrx_kbox::Geo<NX, NY, NZ>;
using PInfo = lrx_kbox::PairInfo;
// Pair q of the call (q >= qend: past the chunk, flags 0).  live: the window block rows.
__device__ __forceinline__ PInfo pinfo_of(const XBlock& xb, long long q, long long qend, int my,
                                          const int* __restrict__ live) {
    PInfo p{0, 0, 0, 0};
    if (q >= qend) return p;
    lrx_kbox::orbit_pair(q, int(xb.rows), my, p.rx, p.yy);
    const long long xx = lrx_x_of(xb, p.rx);
    p.xx = int(xx);
    const bool lv = !LRX_LIVE || live == nullptr || (p.rx >= live[0] && p.rx < live[1]);
    p.flags = (lv ? 1 : 0) | (lv && xx < xb.mx ? 2 : 0);
    return p;
}
constexpr int GITEMS = PL * TPP;               // (k, pair) items of a plane tile
constexpr int GNEED = (GITEMS + LRX_THREADS - 1) / LRX_THREADS;
constexpr int GMAX = GNEED < 6 ? GNEED : 6;    // items per thread in flight
// The typed unfold of plane kx of the tile's pairs (m7f::gather on the plane bank).  Ends with a barrier.
__device__ __forceinline__ void gather(lrx_c2* __restrict__ sm, const lrx_c2* __restrict__ gp,
                                       const lrx_c2* __restrict__ gt, const UnfoldTab& t,
                                       const PInfo* __restrict__ pi, int kx) {
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t.spin);
    const int ml = int(t.ml), nl = int(t.nl);
    for (int i0 = 0; i0 < GITEMS; i0 += GMAX * blockDim.x) {
        unsigned vmask[GMAX];
#pragma unroll
        for (int u = 0; u < GMAX; ++u) {
            const int i = i0 + u * blockDim.x + threadIdx.x;
            vmask[u] = 0;
            if (i >= GITEMS) continue;
            const int kl = i / TPP, jp = i % TPP, k = kx * PL + kl;
            const PInfo p = pi[jp];
            const bool real = p.flags & 2;
            lrx_c2* cell = sm + (jp * SSO) * PG::PR + PG::plane_at(kl);
            const lrx_c2* src = gp;
            int ls[NS], rs[NS];
#pragma unroll
            for (int c = 0; c < NS; ++c) { ls[c] = -1; rs[c] = -1; }
            if (real) {
                const bool anti = __ldg(t.trs + k) != 0;
                vmask[u] = anti ? 1u << 16 : 0u;
                src = ((anti && t.conj_trs == 0) ? gt : gp) + (long long)__ldg(t.row + k) * t.ml * t.nl;
                lrx_kbox::load_ns<NS>(t.lsrc + (k * ml + p.xx * NS), ls);
                lrx_kbox::load_ns<NS>(t.rsrc + (k * nl + p.yy * NS), rs);
            }
#pragma unroll
            for (int c = 0; c < NS; ++c) {
#pragma unroll
                for (int d = 0; d < NS; ++d) {
                    const bool ok = ls[c] >= 0 && rs[d] >= 0;
                    const lrx_c2* sp = ok ? src + (ls[c] * nl + rs[d]) : gp;   // ml * nl < 2^31
                    lrx_async::cell16(cell + (c * NS + d) * PG::PR, sp, ok);
                    vmask[u] |= ok ? 1u << (c * NS + d) : 0u;
                }
            }
        }
        lrx_async::commit();
        lrx_async::wait_all();
#pragma unroll
        for (int u = 0; u < GMAX; ++u) {
            const int i = i0 + u * blockDim.x + threadIdx.x;
            if (i >= GITEMS) continue;
            const int kl = i / TPP, jp = i % TPP, k = kx * PL + kl;
            const PInfo p = pi[jp];
            constexpr unsigned kAllValid = (1u << (NS * NS)) - 1u;
            if (!(p.flags & 2) || (vmask[u] & kAllValid) == 0u) continue;
            lrx_c2* cell = sm + (jp * SSO) * PG::PR + PG::plane_at(kl);
            const bool anti = vmask[u] & (1u << 16), conj_row = anti && t.conj_trs == 1;
            const bool conj_src = anti && t.conj_trs == 2;
            lrx_c2 g[NS][NS], uu[NS][NS], out[NS][NS], nph_v[NS];
            const int rbase = k * nl + p.yy * NS;
#pragma unroll
            for (int d = 0; d < NS; ++d) nph_v[d] = lrx_ldg_c2(nph + rbase + d);
            const int lbase = k * ml + p.xx * NS;
#pragma unroll
            for (int c = 0; c < NS; ++c) {
                const lrx_c2 mp = lrx_ldg_c2(mph + lbase + c);
#pragma unroll
                for (int d = 0; d < NS; ++d) {
                    lrx_c2 v = {0.0, 0.0};
                    if (vmask[u] & (1u << (c * NS + d))) {
                        lrx_c2 sv = cell[(c * NS + d) * PG::PR];
                        if (conj_src) sv.y = -sv.y;
                        v = lrx_mulf(lrx_mulf(mp, sv), nph_v[d]);
                        if (conj_row) v.y = -v.y;
                    }
                    g[c][d] = v;
                }
            }
#pragma unroll
            for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                for (int bb = 0; bb < NS; ++bb) uu[aa][bb] = lrx_ldg_c2(spin + ((long long)k * NS + aa) * NS + bb);
            lrx_spin_apply_same<NS>(uu, g, out);
#pragma unroll
            for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                for (int bb = 0; bb < NS; ++bb) cell[(aa * NS + bb) * PG::PR] = out[aa][bb];
        }
    }
    __syncthreads();
}
// One (plane kx, tile) of the plane pass: the gather, the inverse z and y lines, the k-minor store of the
// tile's columns and (when !LRX_M7W and copy_w) the tile's W_R on plane kx pair-major.
__device__ __forceinline__ void plane_tile(lrx_c2* __restrict__ sm, const lrx_c2* __restrict__ gp,
                                           const lrx_c2* __restrict__ gt, const lrx_c2* __restrict__ kern,
                                           lrx_c2* __restrict__ yb, const UnfoldTab& t, const XBlock& xb, int my,
                                           const PInfo* __restrict__ pi, long long tile, int kx, int wcols,
                                           bool copy_w) {
    gather(sm, gp, gt, t, pi, kx);
    lrx_kbox::plane_zy<NX, NY, NZ, TRC, LRX_SM, cufftdx::fft_direction::inverse>(sm);
    lrx_c2* yt = yb + (tile * TRC) * (long long)PG::NK + (long long)kx * PL;
    for (int i = threadIdx.x; i < PL * TRC; i += blockDim.x) {   // k-minor: one run per column
        const int tc = i / PL, p = i % PL;
        if (pi[tc / SSO].flags & 1) yt[(long long)tc * PG::NK + p] = sm[tc * PG::PR + PG::plane_at(p)];
    }
#if !LRX_M7W
    if (copy_w) {                                      // W_R of the tile's pairs on plane kx, pair-major
        static_assert(TPP * PL <= TRC * PG::PR, "the plane holds the tile's W_R slice");
        __syncthreads();                               // the plane's reads are done
        const long long mx = xb.mx;
        for (int i = threadIdx.x; i < PL * TPP; i += blockDim.x) {
            const int jp = i % TPP, p = i / TPP;
            const PInfo q = pi[jp];
            if (q.flags & 1)
                lrx_async::copy<16>(sm + jp * PL + p, kern + ((long long)(kx * PL + p) * mx + min((long long)q.xx, mx - 1)) * my + q.yy);
        }
        lrx_async::commit();
        lrx_async::wait_all();
        __syncthreads();
        lrx_c2* wt = yb + (long long)wcols * PG::NK + (tile * TPP) * (long long)PG::NK + (long long)kx * PL;
        for (int i = threadIdx.x; i < PL * TPP; i += blockDim.x) {   // k fastest: one run per pair
            const int jp = i / PL, p = i % PL;
            if (pi[jp].flags & 1) wt[(long long)jp * PG::NK + p] = sm[jp * PL + p];
        }
    }
#else
    (void)kern; (void)xb; (void)my; (void)wcols; (void)copy_w;
#endif
    __syncthreads();
}
}  // namespace m7s

// phase: for G plane pass, >0 is chunk pairs (copy W_R when !LRX_M7W), <0 is -(chunk pairs) (reuse W_R).
// With LRX_M7W: phase == -1 unfolds+IFFT(z,y) scalar W in orbit_pair order into ex.yw (k-minor),
// phase == -2 runs inverse x-pencil in place on ex.yw.
extern "C" __global__ void __launch_bounds__(LRX_THREADS) lrx_kconv(M7_ARGS) {
    extern __shared__ lrx_c2 sm[];
    using namespace m7s;
    (void)y; (void)scale; (void)ex;
    __shared__ PInfo pi[TPP];
    const XBlock xb = lrx_x_block(t);
    const int my = int(t.nl / NR);
    const long long nct = (npairs + TPP - 1) / TPP, qend = pb0 + npairs;
#if LRX_M7W
    if (phase == -1) {
        for (long long tile = blockIdx.x; tile < nct; tile += gridDim.x) {
            for (int jp = threadIdx.x; jp < TPP; jp += blockDim.x)
                pi[jp] = pinfo_of(xb, pb0 + tile * TPP + jp, qend, my, live);
            __syncthreads();
            for (int kx = 0; kx < NX; ++kx) {
                for (int i = threadIdx.x; i < PL * TPP; i += blockDim.x) {
                    const int kl = i / TPP, jp = i % TPP, k = kx * PL + kl;
                    const PInfo p = pi[jp];
                    lrx_c2 v = {0.0, 0.0};
                    if (p.flags & 2) v = lrx_unfold_scalar_w(ex.wp, ex.wt, ex.tw, k, p.xx, p.yy);
                    sm[jp * PG::PR + PG::plane_at(kl)] = v;
                }
                __syncthreads();
                lrx_kbox::plane_zy<NX, NY, NZ, TPP, LRX_SM, cufftdx::fft_direction::inverse>(sm);
                lrx_c2* wt = ex.yw + (tile * TPP) * (long long)PG::NK + (long long)kx * PL;
                for (int i = threadIdx.x; i < PL * TPP; i += blockDim.x) {
                    const int jp = i / PL, p = i % PL;
                    if (pi[jp].flags & 1) wt[(long long)jp * PG::NK + p] = sm[jp * PG::PR + PG::plane_at(p)];
                }
                __syncthreads();
            }
        }
        return;
    }
    if (phase == -2) {
        const long long total = npairs * PL;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
             i += (long long)gridDim.x * blockDim.x) {
            const long long q = i / PL;
            const int p = int(i - q * PL);
            const PInfo qi = pinfo_of(xb, pb0 + q, qend, my, live);
            if (!(qi.flags & 1)) continue;
            lrx_c2* base = ex.yw + q * PG::NK + p;
            lrx_c2 v[NX];
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = base[kx * PL];
            if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::inverse>(v, 1);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) base[kx * PL] = v[kx];
        }
        return;
    }
#endif
    const bool copy_w = (phase > 0);
    const int wcols = (phase > 0 ? phase : -phase) * SSO;
    for (long long tile = blockIdx.x; tile < nct; tile += gridDim.x) {
        for (int jp = threadIdx.x; jp < TPP; jp += blockDim.x) pi[jp] = pinfo_of(xb, pb0 + tile * TPP + jp, qend, my, live);
        __syncthreads();
        for (int kx = 0; kx < NX; ++kx) plane_tile(sm, gp, gt, kern, yb, t, xb, my, pi, tile, kx, wcols, copy_w);
    }
}

#ifndef LRX_MINB2
#define LRX_MINB2 1
#endif
extern "C" __global__ void __launch_bounds__(LRX_THREADS2, LRX_MINB2) lrx_kconv_col(M7_ARGS) {
    extern __shared__ lrx_c2 sm[];
    using namespace m7s;
    using namespace cufftdx;
    (void)gp; (void)gt; (void)ex;
    __shared__ unsigned long long pmask[PL];         // per (ky, kz): the kx bits of the stored rows
    __shared__ unsigned short active_kz[NZ];         // Pi_z(S_out): active kz indices for forward y-pass
    __shared__ unsigned char zflag[NZ];
    __shared__ int n_active_z;
    const XBlock xb = lrx_x_block(t);
    const int my = int(t.nl / NR);
    const long long rows = xb.rows, nc = npairs * SSO, qend = pb0 + npairs;
    const long long kstride = (long long)NA * rows * (my * NA);
    for (int l = threadIdx.x; l < PL; l += blockDim.x) {
        unsigned long long m = 0;
        for (int kx = 0; kx < NX; ++kx) m |= (lrx_out_row(t, kx * PL + l) >= 0 ? 1ull : 0ull) << kx;
        pmask[l] = m;
    }
    __syncthreads();
    for (int kz = threadIdx.x; kz < NZ; kz += blockDim.x) {
        unsigned char any = 0u;
        for (int ky = 0; ky < NY; ++ky) {
            if (pmask[ky * NZ + kz] != 0ull) { any = 1u; break; }
        }
        zflag[kz] = any;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nz = 0;
        for (int kz = 0; kz < NZ; ++kz)
            if (zflag[kz]) active_kz[nz++] = static_cast<unsigned short>(kz);
        n_active_z = nz;
    }
    long long c = blockIdx.x;
    // Columns outside the live window store zeros at their kept rows (as zero_dead).
    for (;;) {
        for (; c < nc; c += gridDim.x) {
            const PInfo q = pinfo_of(xb, pb0 + c / SSO, qend, my, live);
            if (q.flags & 1) break;
            const int ab = int(c % SSO);
            const long long base = ((ab / NA) * rows + q.rx) * (my * NA) + (ab % NA) * my + q.yy;
            for (int k = threadIdx.x; k < PG::NK; k += blockDim.x) {
                const long long ko = lrx_out_row(t, k);
                if (ko >= 0) y[ko * kstride + base] = {0.0 * scale, 0.0 * scale};
            }
        }
        break;
    }
    if (c < nc) {
        const lrx_c2* src = yb + c * (long long)PG::NK;
        for (int i = threadIdx.x; i < PG::NK; i += blockDim.x) lrx_async::copy<16>(sm + PG::at(i), src + i);
    }
    lrx_async::commit();
    while (c < nc) {
        lrx_async::wait_all();
        __syncthreads();                               // the column (and pmask) in place
        const PInfo q = pinfo_of(xb, pb0 + c / SSO, qend, my, live);
        {                                              // inverse x + the Mid, in registers
            // the chunk's pair-major W_R (wt): runs of k
            const long long wbase = (phase > 0 ? (long long)phase : -(long long)phase) * SSO * PG::NK;
            const lrx_c2* __restrict__ kp = (LRX_M7W ? ex.yw : (yb + wbase)) + (c / SSO) * (long long)PG::NK;
            constexpr long long kxs = PL, ls = 1;
            for (int l = threadIdx.x; l < PL; l += blockDim.x) {
                lrx_c2* p = sm + PG::plane_at(l);
                lrx_c2 v[NX];
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v[kx] = p[kx * NY * PG::ZP];
                if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, fft_direction::inverse>(v, 1);
                const lrx_c2* __restrict__ kl = kp + (long long)l * ls;
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) p[kx * NY * PG::ZP] = lrx_mul(v[kx], kl[kx * kxs]);
            }
        }
        __syncthreads();
        lrx_kbox::axis_pass<NX, NY, NZ, 1, LRX_SM, fft_direction::forward, 2>(sm);
        lrx_pruned_fwd_y<1>(sm, active_kz, n_active_z);
        const int ab = int(c % SSO);
        lrx_c2* __restrict__ yo = y + ((ab / NA) * rows + q.rx) * (my * NA) + (ab % NA) * my + q.yy;
        // The next live column (the dead ones on the way store their zeros).
        long long cn = c + gridDim.x;
        for (; cn < nc; cn += gridDim.x) {
            const PInfo qn = pinfo_of(xb, pb0 + cn / SSO, qend, my, live);
            if (qn.flags & 1) break;
            const int abn = int(cn % SSO);
            const long long base = ((abn / NA) * rows + qn.rx) * (my * NA) + (abn % NA) * my + qn.yy;
            for (int k = threadIdx.x; k < PG::NK; k += blockDim.x) {
                const long long ko = lrx_out_row(t, k);
                if (ko >= 0) y[ko * kstride + base] = {0.0 * scale, 0.0 * scale};
            }
        }
        if constexpr (PL <= LRX_THREADS2) {            // the x lines in registers free the bank
            const int l = threadIdx.x;
            const unsigned long long m = l < PL ? pmask[l] : 0ull;
            lrx_c2 v[NX];
            if (m != 0ull) {
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v[kx] = sm[PG::plane_at(l) + kx * NY * PG::ZP];
            }
            __syncthreads();
            if (cn < nc) {                             // the next column lands while this one stores
                const lrx_c2* src = yb + cn * (long long)PG::NK;
                for (int i = threadIdx.x; i < PG::NK; i += blockDim.x) lrx_async::copy<16>(sm + PG::at(i), src + i);
            }
            lrx_async::commit();
            if (m != 0ull) {
                if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, fft_direction::forward>(v, 1);
#pragma unroll
                for (int kx = 0; kx < NX; ++kx)
                    if ((m >> kx) & 1ull) yo[lrx_out_row(t, kx * PL + l) * kstride] = {v[kx].x * scale, v[kx].y * scale};
            }
        } else {
            for (int l = threadIdx.x; l < PL; l += blockDim.x) {
                const unsigned long long m = pmask[l];
                if (m == 0ull) continue;
                lrx_c2 v[NX];
#pragma unroll
                for (int kx = 0; kx < NX; ++kx) v[kx] = sm[PG::plane_at(l) + kx * NY * PG::ZP];
                if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, fft_direction::forward>(v, 1);
#pragma unroll
                for (int kx = 0; kx < NX; ++kx)
                    if ((m >> kx) & 1ull) yo[lrx_out_row(t, kx * PL + l) * kstride] = {v[kx].x * scale, v[kx].y * scale};
            }
            __syncthreads();
            if (cn < nc) {
                const lrx_c2* src = yb + cn * (long long)PG::NK;
                for (int i = threadIdx.x; i < PG::NK; i += blockDim.x) lrx_async::copy<16>(sm + PG::at(i), src + i);
            }
            lrx_async::commit();
        }
        c = cn;
    }
}
#elif LRX_ARM >= 1
extern "C" __global__ void __launch_bounds__(LRX_THREADS) lrx_kconv(M7_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)kern; (void)y; (void)scale; (void)phase; (void)ex;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NR, nc = npairs * SSO;
#if LRX_M7W
    if (phase == -1) {
        const M7WLoad wld{ex.wp, ex.wt, &ex.tw, xb, my, xb.rows * my, pb0};
        const lrx_kbox::Live lw = lrx_kbox::Live::rows(live, my, pb0, false);
#if LRX_ARM == 2
        lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, cufftdx::fft_direction::inverse, TRC, true, true>(
            sm, npairs, wld, lrx_kbox::PlainK<lrx_c2>{ex.yw, (long long)KG::NK}, lw);
#else
        lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, cufftdx::fft_direction::inverse, TRC, false, true>(
            sm, npairs, wld, lrx_kbox::Plain<lrx_c2>{ex.yw, npairs}, lw);
#endif
        return;
    }
    if (phase == -2) {
        const lrx_kbox::Live lw = lrx_kbox::Live::rows(live, my, pb0, false);
#if LRX_ARM == 2
        constexpr long long PL = (long long)NY * NZ;
        const long long b = lw.b(), n = lw.e(npairs) - b, total = n * PL;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
             i += (long long)gridDim.x * blockDim.x) {
            const long long q = b + i / PL;
            const int p = int(i % PL);
            lrx_c2* base = ex.yw + q * KG::NK + p;
            lrx_c2 v[NX];
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) v[kx] = base[kx * PL];
            if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::inverse>(v, 1);
#pragma unroll
            for (int kx = 0; kx < NX; ++kx) base[kx * PL] = v[kx];
        }
#else
        struct WId { __device__ lrx_c2 operator()(int, long long, lrx_c2 v) const { return v; } };
        lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, false, cufftdx::fft_direction::inverse>(
            ex.yw, npairs, WId{}, lw);
#endif
        return;
    }
#endif
    const M7Load ld{gp, gt, &t, my, xb.rows * my, pb0};
#if LRX_ARM == 2
    lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, cufftdx::fft_direction::inverse, TRC, true, true>(
        sm, nc, ld, lrx_kbox::PlainK<lrx_c2>{yb, (long long)KG::NK}, M7_LIVE(false));
#else
    lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, cufftdx::fft_direction::inverse, TRC, false, true>(
        sm, nc, ld, lrx_kbox::Plain<lrx_c2>{yb, nc}, M7_LIVE(false));
#endif
}
#if LRX_ARM == 2
extern "C" __global__ void __launch_bounds__(LRX_THREADS2) lrx_kconv_col(M7_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)phase; (void)ex;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NR;
#if LRX_M7W
    lrx_kbox::column_pass<NX, NY, NZ, LRX_SM>(sm, yb, npairs * SSO, M7MidWChunk{ex.yw, npairs, true},
                                              M7Store{y, &t, xb.rows, my, scale, pb0 * SSO}, M7_LIVE(true));
#else
    lrx_kbox::column_pass<NX, NY, NZ, LRX_SM>(sm, yb, npairs * SSO, M7Mid{kern, xb, my, pb0},
                                              M7Store{y, &t, xb.rows, my, scale, pb0 * SSO}, M7_LIVE(true));
#endif
}
#else
extern "C" __global__ void __launch_bounds__(LRX_THREADS2) lrx_kconv_mid(M7_ARGS) {
    (void)gp; (void)gt; (void)y; (void)scale; (void)phase; (void)ex;
    const XBlock xb = lrx_x_block(t);
    // 3-pass palindrome (CONV=true): inv_x + Mid + fwd_x fused in registers.
#if LRX_M7W
    lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, true, cufftdx::fft_direction::inverse>(
        yb, npairs * SSO, M7MidWChunk{ex.yw, npairs, false}, M7_LIVE(false));
#else
    lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, true, cufftdx::fft_direction::inverse>(
        yb, npairs * SSO, M7Mid{kern, xb, t.nl / NR, pb0}, M7_LIVE(false));
#endif
}
extern "C" __global__ void __launch_bounds__(LRX_THREADS3) lrx_kconv_pass(M7_ARGS) {
    extern __shared__ lrx_c2 sm[];
    (void)gp; (void)gt; (void)kern; (void)phase; (void)ex;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NR, nc = npairs * SSO;
    const lrx_kbox::Plain<lrx_c2> yy{yb, nc};
    // Palindrome phase 2: pruned forward (z, y) plane pass + M7Store (skips inactive kx planes & kz lines).
    lrx_pruned_plane_fwd_store<TRC>(sm, nc, yy, M7Store{y, &t, xb.rows, my, scale, pb0 * SSO},
                                    t.kout, M7_LIVE(true));
}
#endif
#else
extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_MINB) lrx_kconv(M7_ARGS) {
    extern __shared__ lrx_c2 sm[];
    using namespace cufftdx;
    (void)yb; (void)pb0; (void)npairs; (void)phase;
    const XBlock xb = lrx_x_block(t);
    const long long my = t.nl / NR, pairs = xb.rows * my, ncols = pairs * SSO;
    const lrx_kbox::Live lv = M7_LIVE(true);           // the live columns [cb, ce), whole pairs
    const long long cb = lv.b(), ce = lv.e(ncols);
    const int n_br = ex.n_br > 0 ? ex.n_br : 1;
#if LRX_TT
#if LRX_M7W
    lrx_c2* smw = sm + (long long)TRC * KG::RS;
    const TileTabs s{reinterpret_cast<char*>(smw + (long long)TP * KG::RS)};
#else
    const TileTabs s{reinterpret_cast<char*>(sm + TRC * KG::RS)};
#endif
    const long long stride = (long long)gridDim.x * TP, pe = ce / SS;
    auto npr_of = [&](long long q) { return (int)min((long long)TP, pe - q); };
    long long p0 = cb / SS + (long long)blockIdx.x * TP;
    tt_fixed(t, s);
    if (p0 < pe) tt_tile(t, s, 0, p0, npr_of(p0), my, kern, xb.mx);
    lrx_async::commit();
#if LRX_M7_TT_PRUNE
    __shared__ unsigned short tt_apnt[NY * NZ];
    __shared__ unsigned short tt_akz[NZ];
    __shared__ int tt_napnt, tt_nakz;
    const bool prune_out = (t.kout != nullptr);
    if (prune_out && p0 < pe) {
        lrx_mark_out_plane(t, tt_apnt);
        __syncthreads();
        lrx_compact_out_plane(tt_apnt, tt_akz, tt_napnt, tt_nakz);
    }
#endif
    for (int b = 0; p0 < pe; p0 += stride, b ^= 1) {
        lrx_async::wait_all();
        __syncthreads();                               // tables b in; the previous tile's bank reads done
        const int npr = npr_of(p0);
#if LRX_M7W
        // Unfold + IFFT scalar W once into smw and reuse across all n_br brackets!
        for (int i = threadIdx.x; i < TP * NK; i += blockDim.x) {
            const int jp = i / NK, k = i - jp * NK;
            lrx_c2 wv = {0.0, 0.0};
            if (jp < npr) {
                const long long pr = p0 + jp, rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
                if (xx < xb.mx) wv = lrx_unfold_scalar_w(ex.wp, ex.wt, ex.tw, k, xx, yy);
            }
            smw[jp * KG::RS + KG::at(k)] = wv;
        }
        __syncthreads();
        lrx_kbox::transform3<NX, NY, NZ, TP, LRX_SM, fft_direction::inverse>(smw);
#endif
        for (int br = 0; br < n_br; ++br) {
            const lrx_c2* gpb = gp + br * ex.g_stride;
            const lrx_c2* gtb = gt + br * ex.g_stride;
            const M7Store stb{y + br * ex.u_stride, &t, xb.rows, my, scale, 0};
            tt_gather(gpb, gtb, gpb, gtb, t, s, b, npr, sm);
            lrx_async::commit();
            const bool prefetch_next = (br + 1 == n_br) && (p0 + stride < pe);
            if (prefetch_next) {
                tt_tile(t, s, b ^ 1, p0 + stride, npr_of(p0 + stride), my, kern, xb.mx);
                lrx_async::commit();
                lrx_async::wait_prior<1>();
            } else {
                lrx_async::wait_all();
            }
            __syncthreads();
            tt_finish(s, b, npr, sm);
            lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
#if LRX_M7W
            for (int i = threadIdx.x; i < TRC * NK; i += blockDim.x) {
                const int k = i / TRC, j = i % TRC;
                if (j / SS < npr)
                    sm[tt_cell(j, k)] = lrx_mul(sm[tt_cell(j, k)], smw[(j / SS) * KG::RS + KG::at(k)]);
            }
#else
            const lrx_c2* w = s.w(b);
            for (int i = threadIdx.x; i < TRC * NK; i += blockDim.x) {
                const int k = i / TRC, j = i % TRC;
                if (j / SS < npr) sm[tt_cell(j, k)] = lrx_mul(sm[tt_cell(j, k)], w[(j / SS) * NK + k]);
            }
#endif
            __syncthreads();
#if LRX_M7_TT_PRUNE
            if (prune_out) {
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward, 2>(sm);
                lrx_pruned_fwd_y<TRC>(sm, tt_akz, tt_nakz);
                lrx_pruned_fwd_x<TRC>(sm, tt_apnt, tt_napnt);
                lrx_pruned_store_tile<TRC>(sm, p0 * SS, ce, stb, tt_apnt, tt_napnt);
            } else {
                lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward>(sm);
                lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, p0 * SS, ce, stb);
            }
#else
            lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward>(sm);
            lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, p0 * SS, ce, stb);
#endif
        }
    }
#elif LRX_M7F
    const m7f::Span sp = m7f::span_of(cb, ce, my, pairs, xb);
    __shared__ m7f::PInfo pinfo[LRX_M7F_DB ? 3 : 2][m7f::TPP];
    __shared__ unsigned short active_kz[NZ];
    __shared__ int n_active_z, n_active_pnt;
    const long long cstep = (long long)gridDim.x * TRC;
    long long col0 = cb + (long long)blockIdx.x * TRC;
    if (cb < ce) {
        char* extra = reinterpret_cast<char*>(sm) + m7f::BANK_BYTES;
        unsigned short* apnt_sm = reinterpret_cast<unsigned short*>(extra);
        int* kout_sm = LRX_M7F_SMEM_KOUT ? reinterpret_cast<int*>(extra + m7f::APNT_BYTES) : nullptr;
        lrx_c2* spin_sm = (LRX_M7F_SMEM_SPIN == 1)
            ? reinterpret_cast<lrx_c2*>(extra + m7f::APNT_BYTES + m7f::KOUT_BYTES) : nullptr;
        unsigned char* stag_sm = (LRX_M7F_SMEM_SPIN == 2)
            ? reinterpret_cast<unsigned char*>(extra + m7f::APNT_BYTES + m7f::KOUT_BYTES) : nullptr;
#if LRX_M7W
        lrx_c2* smw = sm + (LRX_M7F_DB ? 2LL : 1LL) * m7f::BANK_STRIDE;
#endif
        m7f::preload(t, sp, col0, pinfo[0], apnt_sm, kout_sm, spin_sm, stag_sm,
                     active_kz, n_active_pnt, n_active_z);
#if LRX_M7F_DB
        if (col0 + cstep < ce) {
            m7f::fill_pinfo(pinfo[1], sp, col0 + cstep);
            __syncthreads();
        }
        if (col0 < ce && n_br > 0) {
            m7f::ChunkMeta cur_meta = m7f::gather_issue_chunk(sm, gp, gt, t, pinfo[0], 0);
            int p_cur = 0, buf = 0;
            for (; col0 < ce; col0 += cstep, p_cur = (p_cur == 2 ? 0 : p_cur + 1)) {
                const int p_nxt = (p_cur == 2 ? 0 : p_cur + 1);
                const int p_nxt2 = (p_nxt == 2 ? 0 : p_nxt + 1);
#if LRX_M7W
                m7f::gather_w(smw, ex.wp, ex.wt, ex.tw, pinfo[p_cur]);
                const lrx_c2* kptr = smw;
#else
                const lrx_c2* kptr = kern;
#endif
                for (int br = 0; br < n_br; ++br) {
                    const bool next_same = (br + 1 < n_br);
                    const bool has_next = next_same || (col0 + cstep < ce);
                    const int next_br = next_same ? (br + 1) : 0;
                    const int next_p = next_same ? p_cur : p_nxt;
                    m7f::ChunkMeta nxt_meta{0, 0, 0u};
                    lrx_c2* bank_cur = sm + (long long)buf * m7f::BANK_STRIDE;
                    if (has_next) {
                        lrx_c2* bank_nxt = sm + (long long)(buf ^ 1) * m7f::BANK_STRIDE;
                        nxt_meta = m7f::gather_issue_chunk(
                            bank_nxt, gp + next_br * ex.g_stride,
                            gt + next_br * ex.g_stride, t, pinfo[next_p], 0);
                        lrx_async::wait_prior<1>();
                    } else {
                        lrx_async::wait_all();
                    }
#if LRX_NS == 2
                    __syncwarp();
#endif
                    m7f::gather_finish_chunk(bank_cur, t, pinfo[p_cur], cur_meta, spin_sm, stag_sm);
                    __syncthreads();
                    lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse, 2>(bank_cur);
                    lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse, 1>(bank_cur);
                    m7f::mid_x(bank_cur, kptr, sp, pinfo[p_cur]);
                    lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward, 2>(bank_cur);
                    lrx_pruned_fwd_y<TRC>(bank_cur, active_kz, n_active_z);
                    m7f::store_x(bank_cur, y + br * ex.u_stride, t, sp, scale,
                                 pinfo[p_cur], pinfo[p_nxt2],
                                 (br + 1 == n_br) ? (col0 + 2 * cstep) : sp.ce,
                                 kout_sm, apnt_sm, n_active_pnt);
                    cur_meta = nxt_meta;
                    buf ^= 1;
                }
            }
        }
#else
        for (int par = 0; col0 < ce; col0 += cstep, par ^= 1) {
#if LRX_M7W
            m7f::gather_w(smw, ex.wp, ex.wt, ex.tw, pinfo[par]);
            const lrx_c2* kptr = smw;
#else
            const lrx_c2* kptr = kern;
#endif
            for (int br = 0; br < n_br; ++br) {
                m7f::gather(sm, gp + br * ex.g_stride, gt + br * ex.g_stride, t, pinfo[par], spin_sm, stag_sm);
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse, 2>(sm);
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse, 1>(sm);
                m7f::mid_x(sm, kptr, sp, pinfo[par]);
                lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward, 2>(sm);
                lrx_pruned_fwd_y<TRC>(sm, active_kz, n_active_z);
                m7f::store_x(sm, y + br * ex.u_stride, t, sp, scale, pinfo[par], pinfo[par ^ 1],
                             (br + 1 == n_br) ? (col0 + cstep) : sp.ce,
                             kout_sm, apnt_sm, n_active_pnt);
            }
        }
#endif
    }
#else
#if LRX_M7W
    constexpr int TPP = TRC / SSO;
    lrx_c2* smw = sm + (long long)TRC * KG::RS;
    const M7WLoad wld{ex.wp, ex.wt, &ex.tw, xb, my, pairs, 0};
#else
    const M7Mid mid{kern, xb, my, 0};
#endif
    for (long long col0 = cb + (long long)blockIdx.x * TRC; col0 < ce; col0 += (long long)gridDim.x * TRC) {
#if LRX_M7W
        lrx_kbox::stage_tile<NX, NY, NZ, TPP>(smw, col0 / SSO, ce / SSO, wld);
        lrx_kbox::transform3<NX, NY, NZ, TPP, LRX_SM, fft_direction::inverse>(smw);
        const M7MidWBank mid{smw, col0 / SSO};
#endif
        for (int br = 0; br < n_br; ++br) {
            const M7Load ld{gp + br * ex.g_stride, gt + br * ex.g_stride, &t, my, pairs, 0};
            const M7Store stb{y + br * ex.u_stride, &t, xb.rows, my, scale, 0};
            lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, col0, ce, ld);
            lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
            lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, SSO>(sm, col0, ce, mid);
            lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward>(sm);
            lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, col0, ce, stb);
        }
    }
#endif
    for (int br = 0; br < n_br; ++br) {
        const M7Store stb{y + br * ex.u_stride, &t, xb.rows, my, scale, 0};
        lrx_kbox::zero_dead<KG::NK, lrx_c2>(ncols, lv, stb);
    }
}
#endif
#elif LRX_MODE == 8
// Mode 8 runs on the k-box stage (kbox_stage.cuh) in two arms, chosen at build by kbox_plan from the
// grid and the opt-in shared memory (a tile of whole spin groups, ns^2 columns each):
//   LRX_ARM 0, single pass, when a spin group fits: stage_tile with the unfolded Green as a direct
//            Load (every spin element of a pair, formed as the family's unfold load forms it), the
//            inverse transform, the vertex sum as a group Mid (one thread per (k, pair)), the
//            forward transform, the scaled kout Store: the resident kernel it replaced, on the
//            stage's padded bank.
//   LRX_ARM 1, the split arm, where it does not, chunked over pairs through the (nk, npairs * SS)
//            intermediate y:
//     phase 0  plane (z, y) inverse of the unfolded Green -> y
//     phase 1  group pencil: the x inverse of every member; each (member, t) thread forms its
//              member's vertex sum from the group's values and V[k, x, A, y, B] (staged by cp.async)
//     phase 2  plane (z, y) forward, y -> y
//     phase 3  pencil x forward, the scales, the store into U (kout rows)
// Per (k, pair, a, b), with g = s_g * (the transformed Green), the sum runs block by block in (A, B)
// order: acc += (i^code g[perm_A[a]][perm_B[b]]) * V[A, B], XLA's product (no FMA) and __dadd_rn
// from zero, as the scan over blocks did; the transforms run z,y then x each way.  Both arms round
// alike, and as the resident kernel they replaced (one thread per (k, pair), 182 registers: its
// Mid ran on PB*NK threads, 144 of 256 on CrI3 6x6 ns 4).
#include "kbox_stage.cuh"
static_assert(NR == NS, "mode 8 loads Greens: one spin width");
constexpr int TRC = LRX_TR;                    // tile columns (whole spin groups)

struct LorArgs {
    const lrx_c2 *gp, *gt, *kern;              // parent Green, partner, V (nk, mx, na, my, nb)
    lrx_c2* u;                                 // (n_out, NS, mx, NS, my)
    lrx_c2* y;                                 // split arm: the (NK, npairs * SS) intermediate
    long long p0, npairs, mx, my;              // this launch's pairs [p0, p0 + npairs)
    const lrx_c2 *wp, *wt;                     // LRX_WA: the interaction's parent tile and partner
    lrx_c2* yw;                                // LRX_WA split arm: the (NK, npairs * WS) W_R chunk
    double sw;                                 // LRX_WA: the interaction's inverse-transform scale
    const int* live;                           // the window rows [live[0], live[1]) of a padded pass; null: all
};

// LRX_WA > 0: the interaction is read from its irreducible-q parent tile (nA = LRX_WA, nB = LRX_WB
// Lorentz components per endpoint) through its own unfold tables tw, on the load of its inverse
// transform (mode 9's WedgeLoad): no full-q W and no full-grid W_R.  A pair's nA*nB W columns sit
// beside its NS*NS Green columns in the tile; the vertex Mid reads W_R = sw * IFFT(unfolded W)
// from the bank, the value mode 9 stores, so the result is the two-call chain's bit for bit.
#ifndef LRX_WA
#define LRX_WA 0
#define LRX_WB 0
#endif
// Mode 8 unfold: 2-pass in-SMEM U_k * G * U_{r,k}^H holding only 1 row/col in registers
// (8 regs at 4x4 vs 192 regs for g+u+ur; 0 extra SMEM, 0 extra global reads, 0 extra barriers).
template <int SL, int SR, class View>
__device__ __forceinline__ void lor_unfold_direct(
    const View& view, const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, const UnfoldTab& t,
    long long p0, long long my, long long pairs, int k0, int k1, long long col0, int width) {
    constexpr int SSO_ = SL * SR;
    const XBlock xb = lrx_x_block<SL>(t);
    const int groups = width / SSO_;
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t.spin);
    const lrx_c2* __restrict__ spin_r = reinterpret_cast<const lrx_c2*>(t.spin_r ? t.spin_r : t.spin);
    for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
        const int k = k0 + i / groups, j = i % groups;
        const long long pr = p0 + col0 / SSO_ + j;
        const long long rx = pr / my, yy = pr - rx * my, xx = lrx_x_of(xb, rx);
        if (pr < pairs && xx < xb.mx) {
            const bool anti = t.trs[k] != 0, conj_row = anti && t.conj_trs == 1;
            const bool conj_src = anti && t.conj_trs == 2;
            const lrx_c2* src = ((anti && t.conj_trs == 0) ? gt : gp) + (long long)t.row[k] * t.ml * t.nl;
            const lrx_c2* __restrict__ uk = spin + (long long)k * SL * SL;
            const lrx_c2* __restrict__ urk = spin_r + (long long)k * SR * SR;
            // Pass 1: row c -> R[c, b] = sum_d g[c, d] * conj(Ur[b, d]) stored in thread-private SMEM view
#pragma unroll 1
            for (int c = 0; c < SL; ++c) {
                const long long li = (long long)k * t.ml + xx * SL + c;
                const int ls = t.lsrc[li];
                const lrx_c2 mp = mph[li];
                lrx_c2 row[SR];
#pragma unroll
                for (int d = 0; d < SR; ++d) {
                    const long long rj = (long long)k * t.nl + yy * SR + d;
                    const int rs = t.rsrc[rj];
                    lrx_c2 v = {0.0, 0.0};
                    if (ls >= 0 && rs >= 0) {
                        lrx_c2 sv = src[(long long)ls * t.nl + rs];
                        if (conj_src) sv.y = -sv.y;
                        v = lrx_mulf(lrx_mulf(mp, sv), nph[rj]);
                        if (conj_row) v.y = -v.y;
                    }
                    row[d] = v;
                }
#pragma unroll
                for (int b = 0; b < SR; ++b) {
                    lrx_c2 v = {0.0, 0.0};
#pragma unroll
                    for (int d = 0; d < SR; ++d) lrx_cmac_conj(v, row[d], urk[b * SR + d]);
                    view(k, j * SSO_ + c * SR + b) = v;
                }
            }
            // Pass 2: col b -> V[a, b] = sum_c U[a, c] * R[c, b] in place in SMEM view
#pragma unroll 1
            for (int b = 0; b < SR; ++b) {
                lrx_c2 col[SL];
#pragma unroll
                for (int c = 0; c < SL; ++c) col[c] = view(k, j * SSO_ + c * SR + b);
#pragma unroll
                for (int a = 0; a < SL; ++a) {
                    lrx_c2 v = {0.0, 0.0};
#pragma unroll
                    for (int c = 0; c < SL; ++c) lrx_cmac(v, uk[a * SL + c], col[c]);
                    view(k, j * SSO_ + a * SR + b) = v;
                }
            }
        } else {
#pragma unroll
            for (int ab = 0; ab < SSO_; ++ab) view(k, j * SSO_ + ab) = {0.0, 0.0};
        }
    }
}

#if LRX_WA > 0
constexpr int WA = LRX_WA, WB = LRX_WB, WS = WA * WB;
struct LorWLoad {                              // W column c: pair p0 + c / WS, block (c % WS) / WB, c % WB
    static constexpr bool kDirect = true, kFinish = false;
    const LorArgs* a;
    const UnfoldTab* t;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width,
                           long long ncols) const {
        lor_unfold_direct<WA, WB>(view, a->wp, a->wt, *t, a->p0, a->my, a->p0 + ncols / WS,
                                  k0, k1, col0, width);
    }
};
#endif

struct LorLoad {                               // tile column c: pair p0 + c / SS, member c % SS
    static constexpr bool kDirect = true, kFinish = false;
    const LorArgs* a;
    const UnfoldTab* t;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width,
                           long long ncols) const {
        lor_unfold_direct<NS, NS>(view, a->gp, a->gt, *t, a->p0, a->my, a->p0 + ncols / SS,
                                  k0, k1, col0, width);
    }
};

// A member's vertex tables, bit-packed into 4 regs instead of 33 (eliminates split phase-1 spills):
// block e = (A, B) reads group element (src >> 4*e) & 15 with quarter turn (code >> 2*e) & 3.
struct LorMember {
    unsigned long long src;
    unsigned int code;
    int ne;
};
__device__ __forceinline__ LorMember lor_member(const LorentzTab& v, int member) {
    LorMember m{0ull, 0u, v.na * v.nb};
    const int ma = member / NS, mb = member % NS;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        if (e < m.ne) {
            const int ia = e / v.nb, ib = e % v.nb;
            const int pa = (int)((v.perm_l >> (16 * ia + 4 * ma)) & 15);
            const int ca = (int)((v.phase_l >> (8 * ia + 2 * ma)) & 3);
            const int pb = (int)((v.perm_r >> (16 * ib + 4 * mb)) & 15);
            const int cb = (int)((v.phase_r >> (8 * ib + 2 * mb)) & 3);
            m.src |= (unsigned long long)(pa * NS + pb) << (4 * e);
            m.code |= (unsigned int)((ca + 4 - cb) & 3) << (2 * e);
        }
    }
    return m;
}

struct LorFinal {                              // (z s_f) mult
    double s_f, mult;
    __device__ lrx_c2 operator()(int, long long, lrx_c2 z) const {
        return {__dmul_rn(__dmul_rn(z.x, s_f), mult), __dmul_rn(__dmul_rn(z.y, s_f), mult)};
    }
};

// The functors hold the kernel arguments they use by value: a store through a->u could alias the
// argument struct in the compiler's view and reload it after every store.
struct LorStore {                              // U[(ko, a, x, b, y)], full-k row k at kout[k]
    lrx_c2* u;
    const int* kout;
    long long p0, mx, my, nl;
    __device__ LorStore(const LorArgs& a, const UnfoldTab& t)
        : u(a.u), kout(t.kout), p0(a.p0), mx(a.mx), my(a.my), nl(t.nl) {}
    __device__ void put(int k, long long col, lrx_c2 v) const {
        const long long ko = kout ? (long long)kout[k] : (long long)k;
        if (ko < 0) return;
        const long long pr = p0 + col / SS, xx = pr / my, yy = pr - xx * my;
        const int m = int(col % SS), ma = m / NS, mb = m % NS;
        u[((ko * NS + ma) * mx + xx) * nl + mb * my + yy] = v;
    }
};

#if LRX_ARM == 0
// The vertex sum as a group Mid: one thread per (k, pair) holds the pair's NS*NS transformed
// values and accumulates every member, block by block in (A, B) order, reading V through L1 (the
// resident kernel's Mid, not a member Mid: ffi.fft's kernel lessons).
struct LorGroupMid {
    const lrx_c2* kern;
    long long p0, mx, my;
    LorentzTab v;
#if LRX_WA > 0
    const lrx_c2* wbank;                       // the tile's W columns, transformed, unscaled
    long long g0;                              // the tile's first pair (group) index
    double sw;
#endif
    template <class Get>
    __device__ void group(int k, long long grp, const Get& get) const {
        lrx_c2 acc[SS];
#pragma unroll
        for (int ab = 0; ab < SS; ++ab) {
            acc[ab].x = 0.0;
            acc[ab].y = 0.0;
        }
#if LRX_WA > 0
        constexpr int RSW = lrx_kbox::Geo<NX, NY, NZ>::RS;
        const lrx_c2* __restrict__ w = wbank + (grp - g0) * WS * RSW + lrx_kbox::Geo<NX, NY, NZ>::at(k);
#else
        const long long pr = p0 + grp, xx = pr / my, yy = pr - xx * my;
        const long long wy = my * v.nb, wx = (long long)v.na * wy;
        const lrx_c2* __restrict__ w = kern + ((long long)k * mx + xx) * wx + yy * v.nb;
#endif
#pragma unroll 1
        for (int ia = 0; ia < v.na; ++ia) {
#pragma unroll 1
            for (int ib = 0; ib < v.nb; ++ib) {
#if LRX_WA > 0
                const lrx_c2 wz = w[(ia * WB + ib) * RSW];
                const lrx_c2 wv = {__dmul_rn(wz.x, sw), __dmul_rn(wz.y, sw)};
#else
                const lrx_c2 wv = w[ia * wy + ib];
#endif
#pragma unroll
                for (int aa = 0; aa < NS; ++aa) {
                    const int pa = (int)((v.perm_l >> (16 * ia + 4 * aa)) & 15);
                    const int ca = (int)((v.phase_l >> (8 * ia + 2 * aa)) & 3);
#pragma unroll
                    for (int bb = 0; bb < NS; ++bb) {
                        const int pb = (int)((v.perm_r >> (16 * ib + 4 * bb)) & 15);
                        const int cb = (int)((v.phase_r >> (8 * ib + 2 * bb)) & 3);
                        // g = s_g * (the transformed value), read from the bank where it is used (a
                        // runtime-indexed register array would live in local memory)
                        const lrx_c2 z = get(pa * NS + pb);
                        const lrx_c2 g = {__dmul_rn(z.x, v.s_g), __dmul_rn(z.y, v.s_g)};
                        const lrx_c2 p = lrx_mul_xla(lrx_phase(g, (ca + 4 - cb) & 3), wv);
                        acc[aa * NS + bb].x = __dadd_rn(acc[aa * NS + bb].x, p.x);
                        acc[aa * NS + bb].y = __dadd_rn(acc[aa * NS + bb].y, p.y);
                    }
                }
            }
        }
#pragma unroll
        for (int ab = 0; ab < SS; ++ab) get(ab) = acc[ab];
    }
};

struct LorScaledStore {
    LorStore st;
    LorFinal fin;
    __device__ void put(int k, long long col, lrx_c2 z) const { st.put(k, col, fin(k, col, z)); }
};

#ifndef LRX_MINB
#define LRX_MINB 1
#endif
#ifndef LRX_M8_PRUNE
#define LRX_M8_PRUNE 0
#endif
extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_MINB) lrx_kconv(LorArgs a, UnfoldTab t, LorentzTab v,
                                                                              int phase, UnfoldTab tw) {
    extern __shared__ lrx_c2 sm[];
    using namespace cufftdx;
    (void)phase;
    (void)tw;
    const long long ncols = a.npairs * SS;
    const LorLoad ld{&a, &t};
    const LorScaledStore st{LorStore(a, t), LorFinal{v.s_f, v.mult}};
#if LRX_WA > 0
    // The W columns of the tile's pairs follow its Green columns in the bank (same padded row
    // stride), so one inverse transform of TRC + TRW rows serves both.
    constexpr int TRW = (TRC / SS) * WS;
    lrx_c2* smw = sm + (long long)TRC * lrx_kbox::Geo<NX, NY, NZ>::RS;
    const long long nw = a.npairs * WS;
    const LorWLoad wld{&a, &tw};
#endif
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(a.live, a.my * SS, a.p0 * SS, true);
    const long long ce = lv.e(ncols);
    const long long cstart = lv.b() + (long long)blockIdx.x * TRC;
#if LRX_M8_PRUNE
    __shared__ unsigned short m8_apnt[NY * NZ];
    __shared__ unsigned short m8_akz[NZ];
    __shared__ int m8_napnt, m8_nakz;
    const bool prune_out = (t.kout != nullptr);
    if (prune_out && cstart < ce) {
        lrx_mark_out_plane(t, m8_apnt);
        __syncthreads();
        lrx_compact_out_plane(m8_apnt, m8_akz, m8_napnt, m8_nakz);
        __syncthreads();
    }
#endif
    for (long long c0 = cstart; c0 < ce; c0 += (long long)gridDim.x * TRC) {
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, c0, ce, ld);
#if LRX_WA > 0
        lrx_kbox::stage_tile<NX, NY, NZ, TRW>(smw, (c0 / SS) * WS, (ce / SS) * WS, wld);
        lrx_kbox::transform3<NX, NY, NZ, TRC + TRW, LRX_SM, fft_direction::inverse>(sm);
        const LorGroupMid mid{a.kern, a.p0, a.mx, a.my, v, smw, c0 / SS, a.sw};
#else
        lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
        const LorGroupMid mid{a.kern, a.p0, a.mx, a.my, v};
#endif
        // k fastest across threads: consecutive threads read one group's column at consecutive k,
        // distinct banks (pairs fastest put a phase's 8 threads 16 padded columns apart, one bank).
        lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, SS, true, true>(sm, c0, ce, mid);
#if LRX_M8_PRUNE
        if (prune_out) {
            lrx_kbox::axis_pass<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward, 2>(sm);
            lrx_pruned_fwd_y<TRC>(sm, m8_akz, m8_nakz);
            lrx_pruned_fwd_x<TRC>(sm, m8_apnt, m8_napnt);
            lrx_pruned_store_tile<TRC>(sm, c0, ce, st, m8_apnt, m8_napnt);
        } else {
            lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward>(sm);
            lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, c0, ce, st);
        }
#else
        lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::forward>(sm);
        lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, c0, ce, st);
#endif
    }
    lrx_kbox::zero_dead<lrx_kbox::Geo<NX, NY, NZ>::NK, lrx_c2>(ncols, lv, st);
}
#else
// Split arm, phase 1 (the vertex pencil, kbox_stage.cuh pencil_group_warp_pass with a pair's SS
// columns on one warp): a member's vertex sum from the group's values and V, in the staged
// pencil's order (bitwise), V read through L1; the R-space line goes back to y.
struct LorWarpMid {                            // held by value: a store through y must not reload them
    lrx_c2* y;
    const lrx_c2 *kern, *yw;
    long long ncols, npairs, p0, mx, my;
    LorentzTab v;
    LorMember mem;
    template <class Get>
    __device__ lrx_c2 value(int k, long long inst, int, const Get& get) const {
#if LRX_WA > 0
        const lrx_c2* __restrict__ aux = yw + ((long long)k * npairs + inst) * WS;
#else
        const long long pr = p0 + inst, xx = pr / my, yy = pr - xx * my, sa = my * v.nb;   // sa: V's A stride
        const lrx_c2* __restrict__ aux = kern + (((long long)k * mx + xx) * v.na * my + yy) * v.nb;
#endif
        lrx_c2 acc = {0.0, 0.0};
#pragma unroll 1
        for (int e = 0; e < mem.ne; ++e) {
            const lrx_c2 z = get((int)((mem.src >> (4 * e)) & 15ull));
            const lrx_c2 g = {__dmul_rn(z.x, v.s_g), __dmul_rn(z.y, v.s_g)};
#if LRX_WA > 0
            const lrx_c2 ve = aux[e];
#else
            const lrx_c2 ve = aux[(e / v.nb) * sa + e % v.nb];
#endif
            const lrx_c2 q = lrx_mul_xla(lrx_phase(g, (int)((mem.code >> (2 * e)) & 3u)), ve);
            acc.x = __dadd_rn(acc.x, q.x);
            acc.y = __dadd_rn(acc.y, q.y);
        }
        return acc;
    }
    __device__ void finish(long long p, long long inst, int member, bool live, const lrx_c2 (&g)[NX]) const {
        if (!live) return;
        // 3-pass palindrome: fuse forward x-FFT directly in registers before writing y!
        lrx_c2 f[NX];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) f[kx] = g[kx];
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::forward>(f, 1);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) y[((long long)kx * NY * NZ + p) * ncols + inst * SS + member] = f[kx];
    }
};

struct LorScaledStore {
    LorStore st;
    LorFinal fin;
    __device__ void put(int k, long long col, lrx_c2 z) const { st.put(k, col, fin(k, col, z)); }
};

struct LorYLoad {                              // the intermediate, staged by cp.async
    static constexpr bool kDirect = false, kFinish = false;
    const lrx_c2* y;
    long long n;
    __device__ const lrx_c2* stage(int k, long long c) const { return y + (long long)k * n + c; }
};

#if LRX_WA > 0
struct LorWScale {                             // the chunk's W_R scale, as mode 9's store applies it
    double sw;
    __device__ lrx_c2 operator()(int, long long, lrx_c2 v) const { return {v.x * sw, v.y * sw}; }
};
#endif

// Split arm: two entry points of one program, each at its own thread count (one kernel held every
// pass at the heaviest pass's 176 registers, one 256-thread block per SM).  lrx_kconv at LRX_THREADS
// (512, <= 128 registers): 0 the Green's plane from the load, 1 the vertex pencil (a spill, but
// 16 warps: ffi.fft's kernel lessons), 2 the forward plane, 3 the x pencil and
// the store, 5 W_R's x pencil; lrx_kconv_heavy at LRX_THREADS2 (256): 4, W_R's plane from its
// parents (a 4x4 Lorentz block per (k, pair), 212 registers; its 107 KB tile holds one block per
// SM anyway).  Both gathers walk their tiles tile-major (a parent's star members, on other kx
// planes, find its sources in L2).
template <bool HEAVY, int NT>
__device__ __forceinline__ void lor_split_pass(const LorArgs& a, const UnfoldTab& t, const LorentzTab& v, int phase,
                                               const UnfoldTab& tw) {
    extern __shared__ lrx_c2 sm[];
    using namespace cufftdx;
    (void)tw;
    const long long ncols = a.npairs * SS;
    const lrx_kbox::Plain<lrx_c2> yy{a.y, ncols};
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(a.live, a.my * SS, a.p0 * SS, phase == 2);
#if LRX_WA > 0
    // W_R into yw (NK, npairs*WS), as phase 0 does the Green's: a plane (z, y) inverse of the unfolded
    // W on plane tiles of LRX_TRW whole Lorentz groups (the grouped load reads a pair's tables once
    // per (k, pair)), then the x inverse with mode 9's scale in place.  Same lines, same axis order:
    // mode 9's single arm bit for bit.
    const long long nw = a.npairs * WS;
    const lrx_kbox::Live lw = lrx_kbox::Live::rows(a.live, a.my * WS, a.p0 * WS, false);
#endif
    if constexpr (HEAVY) {
#if LRX_WA > 0
        lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, fft_direction::inverse, LRX_TRW, false, true>(
            sm, nw, LorWLoad{&a, &tw}, lrx_kbox::Plain<lrx_c2>{a.yw, nw}, lw);
#endif
    } else {
#if LRX_WA > 0
        if (phase == 5) {
            lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, false, fft_direction::inverse>(a.yw, nw, LorWScale{a.sw}, lw);
            return;
        }
#endif
        if (phase == 0) {
            lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, fft_direction::inverse, TRC, false, true>(
                sm, ncols, LorLoad{&a, &t}, yy, lv);
        } else if (phase == 1) {
            const LorWarpMid mid{a.y, a.kern, a.yw, ncols, a.npairs, a.p0, a.mx, a.my, v,
                                 lor_member(v, (int)(threadIdx.x % SS))};
            lrx_kbox::pencil_group_warp_pass<NX, NY, NZ, LRX_SM, SS, NT>(
                a.y, ncols, a.npairs, mid, lrx_kbox::Live::rows(a.live, a.my, a.p0, false));
        } else {
            // Palindrome phase 2: pruned forward (z, y) plane pass + LorScaledStore (eliminates phase 3!).
            lrx_pruned_plane_fwd_store<TRC>(sm, ncols, LorYLoad{a.y, ncols},
                                            LorScaledStore{LorStore(a, t), LorFinal{v.s_f, v.mult}},
                                            t.kout, lv);
        }
    }
}
#ifndef LRX_MINB
#define LRX_MINB 1
#endif
extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_MINB) lrx_kconv(LorArgs a, UnfoldTab t, LorentzTab v,
                                                                              int phase, UnfoldTab tw) {
    lor_split_pass<false, LRX_THREADS>(a, t, v, phase, tw);
}
extern "C" __global__ void __launch_bounds__(LRX_THREADS2) lrx_kconv_heavy(LorArgs a, UnfoldTab t, LorentzTab v,
                                                                         int phase, UnfoldTab tw) {
    lor_split_pass<true, LRX_THREADS2>(a, t, v, phase, tw);
}
#endif
#elif LRX_MODE == 9
// Mode 9: mode 3's inverse transform of the interaction unfolded on its load from the wedge tiles.
// Tile column c is row (pair, A, B) = (c / SS, (c % SS) / NR, c % NR); Y k-LEADING (nk, ml, nl) at
// merged endpoints (x*NS + A, y*NR + B), scaled as mode 3 scales.  The tiles hold whole spin groups:
// one thread per (k, pair) reads the pair's sources once and forms every (A, B) of U O Ur^dagger.
// Single arm (two groups fit a block): one HBM pass.  Split arm (as modes 2/3): phase 0 the plane
// (z, y) pass from the load into Y unscaled, phase 1 the x pencil and the scale in place on Y (a
// pure transform: Y's own columns serve).  The values, the thread FFTs and their axis order are
// the resident kernel's either way, so the result is too, bit for bit.
#include "kbox_stage.cuh"
constexpr int TRC = LRX_TR;                    // tile columns (whole spin groups)

struct WedgeLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab* t;
    long long my;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width,
                           long long ncols) const {
        lrx_unfold_direct(view, gp, gt, *t, 0, my, ncols / SS, k0, k1, col0, width, ncols);
    }
};

#ifndef LRX_W2
#define LRX_W2 0
#endif
#if LRX_W2
// The batched gather of a scalar interaction (n_l = n_r = 1, single arm; the host sets LRX_W2): the
// same lanes as lrx_unfold_direct (TRC consecutive pairs of one k, so the right tables and sources are
// runs), but a thread's items are issued together -- eight index sets at a time, each raw source by
// cp.async straight into its bank cell -- and finished from the bank in batches of four, so the
// load has a few dependent rounds per tile instead of two per item.  The products and their order
// are lrx_unfold_pair's and lrx_spin_row's.
static_assert(NS == 1 && NR == 1, "the batched gather serves a scalar interaction");
static_assert(LRX_THREADS % TRC == 0, "a thread keeps one pair of the tile");
struct WedgeLoadW2 {
    static constexpr bool kDirect = true, kFinish = false;
    const lrx_c2 *gp, *gt;
    const UnfoldTab* t;
    long long my;
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width,
                           long long ncols) const {
        (void)k0; (void)k1; (void)width;
        // Batches sized to the register budget of two blocks of 256 threads (128 registers a thread).
        constexpr int KS = LRX_THREADS / TRC, NU = (NK + KS - 1) / KS;
        constexpr int B = 8, BF = 4;
        const int j = threadIdx.x % TRC, kq = threadIdx.x / TRC;
        const long long ml = t->ml, nl = t->nl, pr = col0 + j;
        const bool pl = pr < ncols;
        const long long xx = pl ? pr / my : 0, yy = pl ? pr - (pr / my) * my : 0;
        const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t->mph);
        const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t->nph);
        const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t->spin);
        const lrx_c2* __restrict__ spin_r = reinterpret_cast<const lrx_c2*>(t->spin_r ? t->spin_r : t->spin);
        for (int u0 = 0; u0 < NU; u0 += B) {
            int ls[B], rs[B], rw[B];
            bool an[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const int k = kq + (u0 + b) * KS;
                const bool kl = u0 + b < NU && k < NK;
                const int kk = kl ? k : 0;
                an[b] = t->trs[kk] != 0;
                rw[b] = t->row[kk];
                ls[b] = kl ? t->lsrc[(long long)kk * ml + xx] : -1;
                rs[b] = t->rsrc[(long long)kk * nl + yy];
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const int k = kq + (u0 + b) * KS;
                if (u0 + b < NU && k < NK) {
                    const lrx_c2* src = ((an[b] && t->conj_trs == 0) ? gt : gp) + (long long)rw[b] * ml * nl;
                    const bool v = pl && ls[b] >= 0 && rs[b] >= 0;
                    lrx_async::cell16(&view(k, j), v ? src + (long long)ls[b] * nl + rs[b] : gp, v);
                }
            }
        }
        lrx_async::commit();
        lrx_async::wait_all();
        for (int u0 = 0; u0 < NU; u0 += BF) {
            lrx_c2 mp[BF], nq[BF], uu[BF], ur[BF];
            bool cr[BF];
#pragma unroll
            for (int b = 0; b < BF; ++b) {
                const int k = kq + (u0 + b) * KS;
                const int kk = (u0 + b < NU && k < NK) ? k : 0;
                cr[b] = t->trs[kk] != 0 && t->conj_trs == 1;
                mp[b] = mph[(long long)kk * ml + xx];
                nq[b] = nph[(long long)kk * nl + yy];
                uu[b] = spin[kk];
                ur[b] = spin_r[kk];
            }
#pragma unroll
            for (int b = 0; b < BF; ++b) {
                const int k = kq + (u0 + b) * KS;
                if (u0 + b < NU && k < NK) {
                    lrx_c2 g = lrx_mulf(lrx_mulf(mp[b], view(k, j)), nq[b]);
                    if (cr[b]) g.y = -g.y;
                    lrx_c2 left = {0.0, 0.0}, out = {0.0, 0.0};
                    lrx_cmac(left, uu[b], g);
                    lrx_cmac_conj(out, left, ur[b]);
                    view(k, j) = out;
                }
            }
        }
    }
};
#endif

struct WedgeStore {
    lrx_c2* y;
    const UnfoldTab* t;
    long long my;
    double scale;
    __device__ void put(int k, long long c, lrx_c2 v) const {
        const long long pr = c / SS, xx = pr / my, yy = pr - xx * my;
        const int a = (int)((c % SS) / NR), b = (int)(c % NR);
        y[((long long)k * t->ml + xx * NS + a) * t->nl + yy * NR + b] = {v.x * scale, v.y * scale};
    }
};

struct WedgeScale {                            // the split arm's last axis: the store's scale
    double scale;
    __device__ lrx_c2 operator()(int, long long, lrx_c2 v) const { return {v.x * scale, v.y * scale}; }
};

// live: the window rows [live[0], live[1]) of a padded pass (null: all); a row is my * SS tile
// columns, and as many of Y's own columns (the split arm's pencil).
// LRX_W2: two blocks a SM bound the batched gather's registers.
extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_W2 ? 2 : 1) lrx_kconv(
    const lrx_c2* __restrict__ gp, const lrx_c2* __restrict__ gt, lrx_c2* __restrict__ y,
    UnfoldTab t, double scale, int phase, const int* __restrict__ live) {
    extern __shared__ lrx_c2 sm[];
    using namespace cufftdx;
    const long long my = t.nl / NR, ncols = (t.ml / NS) * my * SS;
#if LRX_W2
    const WedgeLoadW2 ld{gp, gt, &t, my};
#else
    const WedgeLoad ld{gp, gt, &t, my};
#endif
#if LRX_ARM == 0
    (void)phase;
    const WedgeStore st{y, &t, my, scale};
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(live, my * SS, 0, true);
    const long long ce = lv.e(ncols);
    for (long long c0 = lv.b() + (long long)blockIdx.x * TRC; c0 < ce; c0 += (long long)gridDim.x * TRC) {
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, c0, ce, ld);
        lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
        if constexpr (LRX_THREADS % TRC == 0) {
            // store_tile with each thread's column fixed: its (pair, A, B) offset once per tile, then
            // k-steps of the row stride ml*nl.  WedgeStore::put's elements and scale: bitwise.
            using G = lrx_kbox::Geo<NX, NY, NZ>;
            const int j = threadIdx.x % TRC;
            const long long c = c0 + j;
            if (c < ce) {
                const long long pr = c / SS, xx = pr / my, yy = pr - xx * my;
                const int a = (int)((c % SS) / NR), b = (int)(c % NR);
                lrx_c2* y0 = y + (xx * NS + a) * t.nl + yy * NR + b;
                const long long ks = t.ml * t.nl;
                const lrx_c2* colp = sm + j * G::RS;
#pragma unroll 4
                for (int k = threadIdx.x / TRC; k < G::NK; k += LRX_THREADS / TRC) {
                    const lrx_c2 v = colp[G::at(k)];
                    y0[k * ks] = {v.x * scale, v.y * scale};
                }
            }
            __syncthreads();
        } else {
            lrx_kbox::store_tile<NX, NY, NZ, TRC>(sm, c0, ce, st);
        }
    }
    lrx_kbox::zero_dead<lrx_kbox::Geo<NX, NY, NZ>::NK, lrx_c2>(ncols, lv, st);
#else
    if (phase == 0)
        lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, fft_direction::inverse, TRC>(
            sm, ncols, ld, WedgeStore{y, &t, my, 1.0}, lrx_kbox::Live::rows(live, my * SS, 0, false));
    else
        lrx_kbox::pencil_pass<NX, NY, NZ, LRX_SM, false, fft_direction::inverse>(
            y, ncols, WedgeScale{scale}, lrx_kbox::Live::rows(live, my * SS, 0, true));
#endif
}
#else
// Mode 11: the chi0 two-operand pass on the k-box stage (kbox_stage.cuh).
// Tile column c of pair p = c / GRP: operand c % GRP / SS (0 = Gv, 1 = Gc) and
// spin element (a, b) = (c % SS) / NS, c % NS, the unfolded parent Green
// U_k G[row(k)] U_k^dagger of that operand (mode 7's load; conj_trs = 2 reads
// the antiunitary partner as conj(G)).  Inverse k-transform, then per (k, pair)
//     v = sum_ab conj(si Gc'_ab) * (si Gv'_ab)          (a-major, as the spin-pair stream)
//     v = v + conj(v)                                   (LRX_COMPLETE: a real contour)
//     acc[o, k, x, y] += alpha[o] * v                   (o < n_out)
// chi_R accumulates in R space; one forward transform follows the tau sum.
#include "kbox_stage.cuh"
static_assert(NR == NS, "mode 11 loads Greens: one spin width");
constexpr int GRP = 2 * SS;                    // columns per pair
constexpr int TRC = LRX_TR;                    // tile columns (the plan's tr groups * GRP)

struct ChiArgs {
    const lrx_c2 *gv, *gvt, *gc, *gct;         // parent Greens and partners (unread for conj_trs 1, 2)
    lrx_c2* acc;                               // (n_out, nk, mx, my), accumulated in place
    const lrx_c2* alpha;                       // (n_out,)
    lrx_c2* y;                                 // split arm: the (nk, ncols) intermediate
    long long p0, npairs, pairs, my;           // this launch's pairs [p0, p0 + npairs) of pairs
    int n_out;
    double si;                                 // the inverse transform's scale
    // LRX_VTX: the four-current channels.  Vertex i of a side is packed as mode 8's LorentzTab
    // (perm entry (i, a) at bits 16*i + 4*a, phase code (i, a) at bits 8*i + 2*a); channel
    // ch = i*vnb + j writes acc planes [ch*n_out, (ch+1)*n_out).  vch0: the split arm's first
    // channel of this pencil pass (members vch0 .. vch0 + GRP - 1).
    unsigned long long vperm_l, vphase_l, vperm_r, vphase_r;
    int vna, vnb, vch0;
    const double* sgn_c;                       // LRX_VTX: (nk) real +-1 on the Gc operand's load; null: none
    const int* live;                           // the window rows [live[0], live[1]) of a padded pass; null: all
    int overwrite;                             // LRX_M11F: acc = 0 + alpha v (no read), dead pairs written 0
    // LRX_M11Q (n_out 1, overwrite): the forward transform of alpha v in the tile and only the rows
    // qsel[0..nsel) stored, y[r * pairs + pair] = sf * FFT_k(acc)[qsel[r]] (mode 3's transform and
    // scale, then the row gather); acc is unread and unwritten.
    const int* qsel;
    int nsel;
    double sf;
    lrx_c2* yq;                                // split-arm LRX_M11Q: (nk, npairs) forward-x scratch
};

#ifndef LRX_M11Q
#define LRX_M11Q 0
#endif
#ifndef LRX_REAL_ACC
#define LRX_REAL_ACC 0
#endif

struct ChiLoad {
    static constexpr bool kDirect = true, kFinish = false;
    const ChiArgs* a;
    const UnfoldTab* t;
    // Every (k, operand group) of the tile: the NS*NS spin elements of one operand of one pair.
    template <class View>
    __device__ void direct(const View& view, int k0, int k1, long long col0, int width,
                           long long ncols) const {
        constexpr int og = SS;
        const int groups = width / og;
        for (int i = threadIdx.x; i < (k1 - k0) * groups; i += blockDim.x) {
            const int k = k0 + i / groups, j = i % groups;
            const long long c0 = col0 + (long long)j * og;
            const long long pr = a->p0 + c0 / GRP;
            const int op = int((c0 % GRP) / og);
            if (c0 < ncols) {
                const long long xx = pr / a->my, yy = pr - xx * a->my;
                lrx_c2 g[NS][NR], u[NS][NS], ur[NR][NR];
                lrx_unfold_pair(op ? a->gc : a->gv, op ? a->gct : a->gvt, *t, k, xx, yy, g, u, ur);
#if LRX_VTX
                // A Dirac-half quadrant's own sign p_k relative to the shared tables (exact).
                const double sg = (op && a->sgn_c) ? a->sgn_c[k] : 1.0;
#endif
#pragma unroll
                for (int r = 0; r < NS; ++r) {
                    lrx_c2 out[NR];
                    lrx_spin_row(u, ur, g, r, out);
#pragma unroll
                    for (int b = 0; b < NR; ++b) {
#if LRX_VTX
                        out[b].x *= sg; out[b].y *= sg;
#endif
                        view(k, j * og + r * NR + b) = out[b];
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < og; ++e) view(k, j * og + e) = {0.0, 0.0};
            }
        }
    }
};

// The pair's R-space value from its GRP transformed values g(q) (q < SS: Gv, else Gc).
template <class Get>
__device__ __forceinline__ lrx_c2 lrx_chi_value(const Get& g, double si) {
    lrx_c2 v = {0.0, 0.0};
#pragma unroll
    for (int q = 0; q < SS; ++q) {
        const lrx_c2 gv = g(q), gc = g(SS + q);
        const lrx_c2 a = {gc.x * si, -(gc.y * si)};
        const lrx_c2 b = {gv.x * si, gv.y * si};
        lrx_cmac(v, a, b);
    }
#if LRX_COMPLETE
    v = {__dadd_rn(v.x, v.x), __dsub_rn(v.y, v.y)};
#endif
    return v;
}

// acc[o, k, pair] += alpha[o] * v for every output o.  acc is (n_out, nk, mx, my) and a pair is
// x*my + y, so the element sits at (o*nk + k)*pairs + pair.
// With LRX_REAL_ACC (complete == 1), acc and alpha are float64 (2x HBM R/W cut).
__device__ __forceinline__ void lrx_chi_acc(const ChiArgs& a, int k, long long pr, lrx_c2 v) {
#if LRX_REAL_ACC
    double* __restrict__ acc_r = reinterpret_cast<double*>(a.acc);
    const double* __restrict__ alpha_r = reinterpret_cast<const double*>(a.alpha);
    for (int o = 0; o < a.n_out; ++o) {
        double* e = acc_r + ((long long)o * NK + k) * a.pairs + pr;
        *e = fma(alpha_r[o], v.x, *e);
    }
#else
    for (int o = 0; o < a.n_out; ++o) {
        lrx_c2* e = a.acc + ((long long)o * NK + k) * a.pairs + pr;
        lrx_c2 w = *e;
        lrx_cmac(w, a.alpha[o], v);
        *e = w;
    }
#endif
}

#if LRX_VTX
// Channel ch = (i, j): the four-current trace of the pair's two transformed operands,
//     v = sum_ab conj(ph_l[i,a]) ph_r[j,b] conj(si Gc'[pl a, pr b]) (si Gv'_ab)   (a-major)
// the product conj(ph_l conj(ph_r) si Gc') being an exact rotation; the identity vertex is
// lrx_chi_value's product bit for bit.  The vertices act on the Gc operand's spin indices.
template <class Get>
__device__ __forceinline__ lrx_c2 lrx_chi_vertex(const Get& g, const ChiArgs& a, int ch) {
    const int i = ch / a.vnb, j = ch - (ch / a.vnb) * a.vnb;
    lrx_c2 v = {0.0, 0.0};
#pragma unroll
    for (int p = 0; p < NS; ++p) {
        const int pa = (int)((a.vperm_l >> (16 * i + 4 * p)) & 15);
        const int ca = (int)((a.vphase_l >> (8 * i + 2 * p)) & 3);
#pragma unroll
        for (int r = 0; r < NS; ++r) {
            const int pb = (int)((a.vperm_r >> (16 * j + 4 * r)) & 15);
            const int cb = (int)((a.vphase_r >> (8 * j + 2 * r)) & 3);
            const lrx_c2 gv = g(p * NS + r), gc = g(SS + pa * NS + pb);
            const lrx_c2 w = lrx_phase({gc.x * a.si, gc.y * a.si}, (ca + 4 - cb) & 3);
            const lrx_c2 x = {w.x, -w.y};
            const lrx_c2 y = {gv.x * a.si, gv.y * a.si};
            lrx_cmac(v, x, y);
        }
    }
    return v;
}

// acc plane ch*n_out + o += alpha[o] * v.
__device__ __forceinline__ void lrx_chi_acc_ch(const ChiArgs& a, int k, long long pr, int ch, lrx_c2 v) {
    for (int o = 0; o < a.n_out; ++o) {
        lrx_c2* e = a.acc + ((long long)(ch * a.n_out + o) * NK + k) * a.pairs + pr;
        lrx_c2 w = *e;
        lrx_cmac(w, a.alpha[o], v);
        *e = w;
    }
}
#endif

// Single arm: the group Mid reduces the pair's GRP transformed values and accumulates them.
// mid_group_tile runs one thread per (k, pair) of the tile, so every thread of the block takes
// part in the accumulation (a column-wise Store would leave it to the pairs' leading columns).
struct ChiMid {
    const ChiArgs* a;
    template <class Get>
    __device__ void group(int k, long long g, const Get& get) const {
#if LRX_VTX
        for (int ch = 0; ch < a->vna * a->vnb; ++ch)
            lrx_chi_acc_ch(*a, k, a->p0 + g, ch, lrx_chi_vertex(get, *a, ch));
#else
        lrx_chi_acc(*a, k, a->p0 + g, lrx_chi_value(get, a->si));
#endif
    }
};

#if LRX_M11Q && LRX_ARM == 0
// Shared 2-stage (y, x) IBZ output pruning helpers for universal single-arm Mode 11 q-row store
// (serves m11f, single, and tt across ns in {1, 2, 4}).
__device__ __forceinline__ void chi_q_setup(const int* __restrict__ qsel, int nsel,
                                            unsigned short* __restrict__ apnt,
                                            unsigned short* __restrict__ akz,
                                            int& n_apnt, int& n_akz) {
    for (int p = threadIdx.x; p < NY * NZ; p += blockDim.x) apnt[p] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < nsel; r += blockDim.x) {
        const int qr = __ldg(qsel + r);
        apnt[qr % (NY * NZ)] = 1;
    }
    __syncthreads();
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
    __syncthreads();
}

template <int TPP, int CSTRIDE>
__device__ __forceinline__ void chi_q_pruned_fwd3(lrx_c2* __restrict__ bank,
                                                  const unsigned short* __restrict__ apnt, int n_apnt,
                                                  const unsigned short* __restrict__ akz, int n_akz) {
    using G = lrx_kbox::Geo<NX, NY, NZ>;
    // 1. Forward z-FFT on all NX * NY lines of columns jp * CSTRIDE.
    lrx_kbox::axis_pass<NX, NY, NZ, TPP, LRX_SM, cufftdx::fft_direction::forward, 2, CSTRIDE>(bank);
    // 2. Pruned forward y-FFT ONLY on active kz in akz[0..n_akz).
    if constexpr (NY > 1) {
        const int n_lines = NX * n_akz;
        if (n_lines > 0) {
            int j, li;
            for (int l = threadIdx.x; l < TPP * n_lines; l += blockDim.x) {
                lrx_kbox::line_of<TPP>(l, n_lines, j, li);
                const int kx = li / n_akz, kz = int(akz[li - kx * n_akz]);
                lrx_kbox::line_fft<NY, LRX_SM, cufftdx::fft_direction::forward>(
                    bank + j * CSTRIDE + kx * NY * G::ZP + kz, G::ZP);
            }
        }
        __syncthreads();
    }
    // 3. Pruned forward x-FFT ONLY on active (ky, kz) in apnt[0..n_apnt).
    if constexpr (NX > 1) {
        if (n_apnt > 0) {
            int j, li;
            for (int l = threadIdx.x; l < TPP * n_apnt; l += blockDim.x) {
                lrx_kbox::line_of<TPP>(l, n_apnt, j, li);
                const int pnt = int(apnt[li]);
                lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::forward>(
                    bank + j * CSTRIDE + G::plane_at(pnt), NY * G::ZP);
            }
        }
        __syncthreads();
    }
}

template <int TPP>
__device__ __forceinline__ void chi_tile_mid_q(lrx_c2* __restrict__ bank, const ChiArgs& a,
                                               long long col0, long long ce,
                                               const unsigned short* __restrict__ apnt, int n_apnt,
                                               const unsigned short* __restrict__ akz, int n_akz) {
    using G = lrx_kbox::Geo<NX, NY, NZ>;
    for (int i = threadIdx.x; i < TPP * G::NK; i += blockDim.x) {
        const int k = i / TPP, jp = i - k * TPP;
        if (col0 + (long long)jp * GRP < ce) {
            lrx_c2* c0 = bank + (jp * GRP) * G::RS + G::at(k);
            const lrx_c2 v = lrx_chi_value([&](int q) -> lrx_c2& { return c0[q * G::RS]; }, a.si);
            lrx_c2 w = {0.0, 0.0};
            lrx_cmac(w, a.alpha[0], v);
            *c0 = w;
        }
    }
    __syncthreads();
    chi_q_pruned_fwd3<TPP, GRP * G::RS>(bank, apnt, n_apnt, akz, n_akz);
    for (int i = threadIdx.x; i < TPP * a.nsel; i += blockDim.x) {
        const int r = i / TPP, jp = i - r * TPP;
        const long long c = col0 + (long long)jp * GRP;
        if (c < ce) {
            const long long pr = a.p0 + c / GRP;
            const lrx_c2 v = bank[jp * GRP * G::RS + G::at(__ldg(a.qsel + r))];
            a.acc[(long long)r * a.pairs + pr] = {v.x * a.sf, v.y * a.sf};
        }
    }
    __syncthreads();
}
#endif

__device__ __forceinline__ void chi_zero_dead_q(const ChiArgs& a, long long pb, long long pe) {
    const long long nd = a.pairs - (pe - pb);
    for (long long d = (long long)blockIdx.x * blockDim.x + threadIdx.x; d < nd;
         d += (long long)gridDim.x * blockDim.x) {
        lrx_c2* e = a.acc + (d < pb ? d : d + (pe - pb));
        for (int r = 0; r < a.nsel; ++r) e[(long long)r * a.pairs] = {0.0, 0.0};
    }
}

#ifndef LRX_M11F
#define LRX_M11F 0
#endif
#if LRX_M11F && LRX_ARM == 0 && !LRX_TT && !LRX_VTX
// The fused single-arm tile of mode 11 (LRX_M11F: the host sets it for the single arm's register
// load of n_s = 2 without vertices or tile tables; 512 threads).  The same lines, products and axis
// order as stage_tile / transform3 / mid_group_tile (bitwise), with the thread-to-data map, the tile
// order and the shared-memory round trips changed (as mode 7's m7f):
//   gather (see gather() below): one thread per (k, pair) reads the pair's indices once for BOTH
//      operands; the 2 * NS * NS raw source cells go by cp.async straight into the bank, issued
//      by eight lanes per item so a warp instruction touches four items' sectors; the same thread
//      then forms the phases, the conjugations and U g U^dagger in place (lrx_unfold_pair /
//      lrx_spin_row's products), its phases loaded beside the cell wait.
//   inverse z, y passes in shared memory (transform3's); inverse x in registers, one thread per
//      ((ky, kz), column).
//   Mid: one thread per (k, pair): lrx_chi_value and the accumulation (a.overwrite: from zero,
//      no read of acc; the dead pairs of a live window are written as zeros), or with LRX_M11Q the
//      forward transform of the pair's value in the tile and the store of the selected q rows.
// Tile order: the live pairs in kbox_stage.cuh's orbit_pair order instead of row by row.
namespace m11f {
using KG = lrx_kbox::Geo<NX, NY, NZ>;
constexpr int NT = TRC;
constexpr int TPP = TRC / GRP;                 // pairs per tile
static_assert(TRC % GRP == 0, "tiles hold whole pairs");
struct Span { long long cb, ce, lo; int nrow, my; };
// Per-thread tile pair (xx < 0: dead, past ce).  Since TPP divides LRX_THREADS, every thread
// handles a single tile pair jp = threadIdx.x % TPP across gather, mid and mid_q — no static SMEM.
struct PInfo { int xx, yy; };
__device__ __forceinline__ PInfo pair_of(const Span& s, long long col) {
    if (col >= s.ce) return PInfo{-1, 0};
    int rx, yy;
    lrx_kbox::orbit_pair((col - s.cb) / GRP, s.nrow, s.my, rx, yy);
    return PInfo{rx + int(s.lo), yy};
}
constexpr int GITEMS = KG::NK * TPP;           // (k, pair) items of a tile
// A0 + A1 + A2 over chunks of blockDim items; item i = i0 + threadIdx.x is read (A0) and finished
// (A2) by its own thread, and its 2 * NS * NS cells are issued (A1) by the 8 lanes of one round of
// the same warp:
//   A0 the item's thread reads row, trs and its endpoint indices once (one int2 each) and forms the
//      parent row offset and partner flag, all loads independent;
//   A1 round r of warp w issues the cells of items i0 + 32 w + 4 r .. + 3, lane l the cell e = l % 8
//      (operand e / 4, c = (e / 2) % 2, d = e % 2) of item 4 r + l / 8, shuffling ls/rs and forming
//      (int64)ls[c] * nl + rs[d] (no 32-bit overflow): a warp instruction touches 4 items' sectors;
//   A2 the item's thread: the phases (loaded before the cell wait), U_k (after it), the conjugations
//      and U g U^dagger in place.
// NS = 2 (8 cells per item, 4 items per round).
static_assert(NS == 2 && LRX_THREADS % 32 == 0 && LRX_THREADS % TPP == 0,
              "the lane-per-cell gather maps NS = 2 with one pair per thread");
__device__ __forceinline__ void gather(lrx_c2* __restrict__ bank, const ChiArgs& a, const UnfoldTab& t,
                                       PInfo p) {
    const lrx_c2* __restrict__ mph = reinterpret_cast<const lrx_c2*>(t.mph);
    const lrx_c2* __restrict__ nph = reinterpret_cast<const lrx_c2*>(t.nph);
    const lrx_c2* __restrict__ spin = reinterpret_cast<const lrx_c2*>(t.spin);
    const int lane = threadIdx.x & 31, jp = threadIdx.x % TPP;
    const int e = lane & 7, op = e >> 2, c = (e >> 1) & 1, d = e & 1;
    for (int i0 = 0; i0 < GITEMS; i0 += blockDim.x) {
        // A0
        const int i = i0 + threadIdx.x;
        const int k = (i < GITEMS ? i : 0) / TPP;
        const bool fin = i < GITEMS && p.xx >= 0;
        int2 ls = {-1, -1}, rs = {-1, -1};
        long long roff = 0;                        // the parent row offset; -1 - offset: the partner tile
        bool anti = false;
        if (fin) {
            anti = t.trs[k] != 0;
            ls = *reinterpret_cast<const int2*>(t.lsrc + (long long)k * t.ml + (long long)p.xx * NS);
            rs = *reinterpret_cast<const int2*>(t.rsrc + (long long)k * t.nl + (long long)p.yy * NS);
            roff = (long long)t.row[k] * t.ml * t.nl;
            if (anti && t.conj_trs == 0) roff = -1 - roff;
        }
        // A1
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int sl = 4 * r + (lane >> 3);    // the source item's lane
            const int ii = i0 + (threadIdx.x & ~31) + sl;
            const long long ro = __shfl_sync(0xffffffffu, roff, sl);
            const int ql0 = __shfl_sync(0xffffffffu, ls.x, sl), ql1 = __shfl_sync(0xffffffffu, ls.y, sl);
            const int qr0 = __shfl_sync(0xffffffffu, rs.x, sl), qr1 = __shfl_sync(0xffffffffu, rs.y, sl);
            const int l = c ? ql1 : ql0, r_idx = d ? qr1 : qr0;
            if (ii < GITEMS) {
                const int kk = ii / TPP, jj = ii % TPP;
                const bool ok = l >= 0 && r_idx >= 0;
                const bool part = ro < 0;
                const lrx_c2* base = op ? (part ? a.gct : a.gc) : (part ? a.gvt : a.gv);
                const lrx_c2* src = base + (part ? -1 - ro : ro) + (long long)l * t.nl + r_idx;
                lrx_async::cell16(bank + (jj * GRP + e) * KG::RS + KG::at(kk), ok ? src : a.gv, ok);
            }
        }
        // A2's phases for this thread's item, in flight beside the cells.
        lrx_c2 mp[NS], nq[NS], uu[NS][NS];
        if (fin) {
#pragma unroll
            for (int cc = 0; cc < NS; ++cc) mp[cc] = mph[(long long)k * t.ml + (long long)p.xx * NS + cc];
#pragma unroll
            for (int dd = 0; dd < NS; ++dd) nq[dd] = nph[(long long)k * t.nl + (long long)p.yy * NS + dd];
        }
        const unsigned vm = ((ls.x >= 0 && rs.x >= 0) ? 1u : 0u) | ((ls.x >= 0 && rs.y >= 0) ? 2u : 0u) |
                            ((ls.y >= 0 && rs.x >= 0) ? 4u : 0u) | ((ls.y >= 0 && rs.y >= 0) ? 8u : 0u);
        lrx_async::commit();
        lrx_async::wait_all();
        __syncwarp();                              // the warp's cells, issued by its other lanes
        if (fin) {                                 // A2
#pragma unroll
            for (int aa = 0; aa < NS; ++aa)
#pragma unroll
                for (int bb = 0; bb < NS; ++bb) uu[aa][bb] = spin[((long long)k * NS + aa) * NS + bb];
            lrx_c2* cell = bank + (jp * GRP) * KG::RS + KG::at(k);
            const bool conj_row = anti && t.conj_trs == 1, conj_src = anti && t.conj_trs == 2;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                lrx_c2* oc = cell + o * SS * KG::RS;
                lrx_c2 g[NS][NS];
#pragma unroll
                for (int cc = 0; cc < NS; ++cc) {
#pragma unroll
                    for (int dd = 0; dd < NS; ++dd) {
                        lrx_c2 v = {0.0, 0.0};
                        if (vm & (1u << (cc * NS + dd))) {
                            lrx_c2 sv = oc[(cc * NS + dd) * KG::RS];
                            if (conj_src) sv.y = -sv.y;
                            v = lrx_mulf(lrx_mulf(mp[cc], sv), nq[dd]);
                            if (conj_row) v.y = -v.y;
                        }
                        g[cc][dd] = v;
                    }
                }
#pragma unroll
                for (int aa = 0; aa < NS; ++aa) {
                    lrx_c2 out[NS];
                    lrx_spin_row(uu, uu, g, aa, out);
#pragma unroll
                    for (int bb = 0; bb < NS; ++bb) oc[(aa * NS + bb) * KG::RS] = out[bb];
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();
}
// The Mid: one thread per (k, pair), pairs fastest.
__device__ __forceinline__ void mid(lrx_c2* __restrict__ bank, const ChiArgs& a, PInfo p) {
    if (p.xx >= 0) {
        const int jp = threadIdx.x % TPP;
        const long long pr = (long long)p.xx * a.my + p.yy;
        for (int i = threadIdx.x; i < TPP * KG::NK; i += blockDim.x) {
            const int k = i / TPP;
            const lrx_c2 v = lrx_chi_value(
                [&](int q) -> lrx_c2& { return bank[(jp * GRP + q) * KG::RS + KG::at(k)]; }, a.si);
#if LRX_REAL_ACC
            double* __restrict__ acc_r = reinterpret_cast<double*>(a.acc);
            const double* __restrict__ alpha_r = reinterpret_cast<const double*>(a.alpha);
            for (int o = 0; o < a.n_out; ++o) {
                double* e = acc_r + ((long long)o * NK + k) * a.pairs + pr;
                const double w = a.overwrite ? 0.0 : *e;
                *e = fma(alpha_r[o], v.x, w);
            }
#else
            for (int o = 0; o < a.n_out; ++o) {
                lrx_c2* e = a.acc + ((long long)o * NK + k) * a.pairs + pr;
                lrx_c2 w = {0.0, 0.0};
                if (!a.overwrite) w = *e;
                lrx_cmac(w, a.alpha[o], v);
                *e = w;
            }
#endif
        }
    }
    __syncthreads();
}
#if LRX_M11Q
// The Mid of the q-row store with 2-stage (y, x) IBZ output pruning from qsel.
__device__ __forceinline__ void mid_q(lrx_c2* __restrict__ bank, const ChiArgs& a, PInfo p,
                                      const unsigned short* __restrict__ apnt, int n_apnt,
                                      const unsigned short* __restrict__ akz, int n_akz) {
    const int jp = threadIdx.x % TPP;
    if (p.xx >= 0) {
        for (int i = threadIdx.x; i < TPP * KG::NK; i += blockDim.x) {
            const int k = i / TPP;
            lrx_c2* c0 = bank + (jp * GRP) * KG::RS + KG::at(k);
            const lrx_c2 v = lrx_chi_value([&](int q) -> lrx_c2& { return c0[q * KG::RS]; }, a.si);
            lrx_c2 w = {0.0, 0.0};
            lrx_cmac(w, a.alpha[0], v);
            *c0 = w;
        }
    }
    __syncthreads();
    chi_q_pruned_fwd3<TPP, GRP * KG::RS>(bank, apnt, n_apnt, akz, n_akz);
    if (p.xx >= 0) {
        const long long pr = (long long)p.xx * a.my + p.yy;
        for (int i = threadIdx.x; i < TPP * a.nsel; i += blockDim.x) {
            const int r = i / TPP;
            const lrx_c2 v = bank[jp * GRP * KG::RS + KG::at(__ldg(a.qsel + r))];
            a.acc[(long long)r * a.pairs + pr] = {v.x * a.sf, v.y * a.sf};
        }
    }
    __syncthreads();
}
#endif
// a.overwrite: the dead pairs of a live window (outside [pb, pe)) as zeros, grid-wide.
// One thread per dead pair (consecutive threads consecutive pairs), looping over the planes.
__device__ __forceinline__ void zero_dead(const ChiArgs& a, long long pb, long long pe) {
    const long long nd = a.pairs - (pe - pb), planes = (long long)NK * a.n_out;
    for (long long d = (long long)blockIdx.x * blockDim.x + threadIdx.x; d < nd; d += (long long)gridDim.x * blockDim.x) {
#if LRX_REAL_ACC
        double* e = reinterpret_cast<double*>(a.acc) + (d < pb ? d : d + (pe - pb));
        for (long long ok = 0; ok < planes; ++ok) e[ok * a.pairs] = 0.0;
#else
        lrx_c2* e = a.acc + (d < pb ? d : d + (pe - pb));
        for (long long ok = 0; ok < planes; ++ok) e[ok * a.pairs] = {0.0, 0.0};
#endif
    }
}
}  // namespace m11f
#endif

#if LRX_ARM == 1
// Split arm, pencil pass (phase 1; kbox_stage.cuh pencil_group_warp_pass with a pair's GRP columns
// on one warp).  Per kx every lane of the pair forms the value lrx_chi_value / lrx_chi_vertex forms on
// the single arm, from the same operands in the same order.  The plain pass spreads the accumulation
// over the pair's lanes (lane m takes kx = m, m + GRP, ...); a vertex pass accumulates channel
// vch0 + m on lane m (all kx).  Each lane issues its acc loads before its stores: one lane updating
// 20 kx serially (the stores may alias the next load) was the pass's latency.
struct ChiWarpMid {
    const ChiArgs* a;
    int ch, chv;                                  // vertex pass: this lane's channel; chv < channels
    unsigned long long kx_mask;                   // LRX_M11Q: active kx bitmask from qsel
    template <class Get>
    __device__ lrx_c2 value(int, long long, int, const Get& get) const {
#if LRX_VTX
        return lrx_chi_vertex(get, *a, chv);      // a lane past the channels computes chv and discards
#else
        return lrx_chi_value(get, a->si);
#endif
    }
    __device__ void finish(long long p, long long inst, int member, bool live, const lrx_c2 (&v)[NX]) const {
        constexpr long long PL = (long long)NY * NZ;
        const long long pr = a->p0 + inst;
#if LRX_VTX
        (void)kx_mask;
        if (!live || ch >= a->vna * a->vnb) return;
        constexpr int CH = 4;                         // acc loads in flight per lane
        for (int o = 0; o < a->n_out; ++o) {
            lrx_c2* e = a->acc + ((long long)(ch * a->n_out + o) * NK + p) * a->pairs + pr;
#pragma unroll
            for (int k0 = 0; k0 < NX; k0 += CH) {
                lrx_c2 w4[CH];
#pragma unroll
                for (int i = 0; i < CH; ++i)
                    if (k0 + i < NX) w4[i] = e[(long long)(k0 + i) * PL * a->pairs];
#pragma unroll
                for (int i = 0; i < CH; ++i)
                    if (k0 + i < NX) { lrx_cmac(w4[i], a->alpha[o], v[k0 + i]); e[(long long)(k0 + i) * PL * a->pairs] = w4[i]; }
            }
        }
#elif LRX_M11Q
        (void)pr;
        if (!live || member != 0) return;
        lrx_c2 f[NX];
        const lrx_c2 al = a->alpha[0];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) {
            lrx_c2 w = {0.0, 0.0};
            lrx_cmac(w, al, v[kx]);
            f[kx] = w;
        }
        if constexpr (NX > 1) lrx_kbox::line_fft<NX, LRX_SM, cufftdx::fft_direction::forward>(f, 1);
#pragma unroll
        for (int kx = 0; kx < NX; ++kx) {
            if ((kx_mask >> kx) & 1ull)
                a->yq[((long long)kx * PL + p) * a->npairs + inst] = f[kx];
        }
#elif LRX_REAL_ACC
        (void)kx_mask;
        constexpr int J = (NX + GRP - 1) / GRP;
        double mine[J];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx)
            if (kx % GRP == member) mine[kx / GRP] = v[kx].x;
        if (!live) return;
        double* __restrict__ acc_r = reinterpret_cast<double*>(a->acc);
        const double* __restrict__ alpha_r = reinterpret_cast<const double*>(a->alpha);
        for (int o = 0; o < a->n_out; ++o) {
            double* e = acc_r + ((long long)o * NK + p) * a->pairs + pr;
            double w3[J];
#pragma unroll
            for (int j = 0; j < J; ++j)
                if (member + j * GRP < NX) w3[j] = e[(long long)(member + j * GRP) * PL * a->pairs];
#pragma unroll
            for (int j = 0; j < J; ++j)
                if (member + j * GRP < NX)
                    e[(long long)(member + j * GRP) * PL * a->pairs] = fma(alpha_r[o], mine[j], w3[j]);
        }
#else
        (void)kx_mask;
        constexpr int J = (NX + GRP - 1) / GRP;       // kx rows per lane
        lrx_c2 mine[J];
#pragma unroll
        for (int kx = 0; kx < NX; ++kx)
            if (kx % GRP == member) mine[kx / GRP] = v[kx];
        if (!live) return;
        for (int o = 0; o < a->n_out; ++o) {
            lrx_c2* e = a->acc + ((long long)o * NK + p) * a->pairs + pr;
            lrx_c2 w3[J];
#pragma unroll
            for (int j = 0; j < J; ++j)
                if (member + j * GRP < NX) w3[j] = e[(long long)(member + j * GRP) * PL * a->pairs];
#pragma unroll
            for (int j = 0; j < J; ++j)
                if (member + j * GRP < NX) {
                    lrx_cmac(w3[j], a->alpha[o], mine[j]);
                    e[(long long)(member + j * GRP) * PL * a->pairs] = w3[j];
                }
        }
#endif
    }
};
#endif

// LRX_MINB: blocks per SM the plan's shared memory admits (2 with the tile tables); the register
// budget follows it.
#ifndef LRX_MINB
#define LRX_MINB 1
#endif
extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_MINB) lrx_kconv(ChiArgs a, UnfoldTab t, int phase) {
    extern __shared__ lrx_c2 sm[];
    using namespace cufftdx;
    const long long ncols = a.npairs * GRP;
    const ChiLoad ld{&a, &t};
    // The live columns [cb, ce) (whole pairs); dead pairs add nothing to the accumulator.
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(a.live, a.my * GRP, a.p0 * GRP, false);
    const long long cb = lv.b(), ce = lv.e(ncols);
#if LRX_ARM == 0 && LRX_TT
    (void)phase;
    (void)ld;
    // A persistent grid (the host launches the resident blocks): tile n + 1's tables load beside
    // tile n's gather, then the finish, the inverse transform and the accumulating Mid (or q-store).
    const ChiMid mid{&a};
    static_assert(TRC == TT_ROWS, "the host passes the tile's pairs and columns together");
    const TileTabs s{reinterpret_cast<char*>(sm + TRC * lrx_kbox::Geo<NX, NY, NZ>::RS)};
    const long long stride = (long long)gridDim.x * TRC;
    auto npr_of = [&](long long c0) { return (int)min((long long)TP, (ce - c0) / GRP); };
    long long col0 = cb + (long long)blockIdx.x * TRC;
    tt_fixed(t, s);
    if (col0 < ce) tt_tile(t, s, 0, a.p0 + col0 / GRP, npr_of(col0), a.my, nullptr, 0);
    lrx_async::commit();
#if LRX_M11Q
    __shared__ unsigned short q_apnt[NY * NZ];
    __shared__ unsigned short q_akz[NZ];
    __shared__ int q_napnt, q_nakz;
    chi_q_setup(a.qsel, a.nsel, q_apnt, q_akz, q_napnt, q_nakz);
#endif
    for (int b = 0; col0 < ce; col0 += stride, b ^= 1) {
        lrx_async::wait_all();
        __syncthreads();                               // tables b in; the previous tile's bank reads done
        const int npr = npr_of(col0);
        tt_gather(a.gv, a.gvt, a.gc, a.gct, t, s, b, npr, sm);
        lrx_async::commit();
        if (col0 + stride < ce)
            tt_tile(t, s, b ^ 1, a.p0 + (col0 + stride) / GRP, npr_of(col0 + stride), a.my, nullptr, 0);
        lrx_async::commit();
        lrx_async::wait_prior<1>();                     // this tile's cells (not the next tables)
        __syncthreads();
        tt_finish(s, b, npr, sm);
        lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
#if LRX_M11Q
        (void)mid;
        chi_tile_mid_q<TP>(sm, a, col0, ce, q_apnt, q_napnt, q_akz, q_nakz);
#else
        lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, GRP, false>(sm, col0, ce, mid);   // the loop top syncs
#endif
    }
#if LRX_M11Q
    chi_zero_dead_q(a, cb / GRP, ce / GRP);
#endif
#elif LRX_ARM == 0 && LRX_M11F && !LRX_VTX
    (void)phase;
    (void)ld;
    const m11f::Span sp{cb, ce, cb / (a.my * GRP), int((ce - cb) / (a.my * GRP)), int(a.my)};
    const long long cstep = (long long)gridDim.x * TRC;
#if LRX_M11Q
    __shared__ unsigned short q_apnt[NY * NZ];
    __shared__ unsigned short q_akz[NZ];
    __shared__ int q_napnt, q_nakz;
    chi_q_setup(a.qsel, a.nsel, q_apnt, q_akz, q_napnt, q_nakz);
#endif
    for (long long col0 = cb + (long long)blockIdx.x * TRC; col0 < ce; col0 += cstep) {
        const m11f::PInfo p = m11f::pair_of(sp, col0 + (long long)(threadIdx.x % m11f::TPP) * GRP);
        m11f::gather(sm, a, t, p);
        lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
#if LRX_M11Q
        m11f::mid_q(sm, a, p, q_apnt, q_napnt, q_akz, q_nakz);
#else
        m11f::mid(sm, a, p);
#endif
    }
#if LRX_M11Q
    chi_zero_dead_q(a, cb / GRP, ce / GRP);
#else
    if (a.overwrite) m11f::zero_dead(a, cb / GRP, ce / GRP);
#endif
#elif LRX_ARM == 0
    (void)phase;
    const ChiMid mid{&a};
#if LRX_M11Q
    constexpr int TPP = TRC / GRP;
    __shared__ unsigned short q_apnt[NY * NZ];
    __shared__ unsigned short q_akz[NZ];
    __shared__ int q_napnt, q_nakz;
    chi_q_setup(a.qsel, a.nsel, q_apnt, q_akz, q_napnt, q_nakz);
    (void)mid;
#endif
    for (long long col0 = cb + (long long)blockIdx.x * TRC; col0 < ce; col0 += (long long)gridDim.x * TRC) {
        lrx_kbox::stage_tile<NX, NY, NZ, TRC>(sm, col0, ce, ld);
        lrx_kbox::transform3<NX, NY, NZ, TRC, LRX_SM, fft_direction::inverse>(sm);
#if LRX_M11Q
        chi_tile_mid_q<TPP>(sm, a, col0, ce, q_apnt, q_napnt, q_akz, q_nakz);
#else
        lrx_kbox::mid_group_tile<NX, NY, NZ, TRC, GRP>(sm, col0, ce, mid);
#endif
    }
#if LRX_M11Q
    chi_zero_dead_q(a, cb / GRP, ce / GRP);
#endif
#else
    // Split arm, phase 0: the plane pass here, tile-major (a parent's star members, on other kx
    // planes, find its sources in L2); phase 1, the group pencil, is lrx_kconv_pencil; with
    // LRX_M11Q, phase 2 is lrx_kconv_qplane (pruned forward z,y plane pass + qsel store).
    (void)phase;
    lrx_kbox::plane_pass<NX, NY, NZ, LRX_SM, fft_direction::inverse, TRC, false, true>(
        sm, ncols, ld, lrx_kbox::Plain<lrx_c2>{a.y, ncols}, lv);
#endif
}
#if LRX_ARM == 1
extern "C" __global__ void __launch_bounds__(LRX_THREADS2) lrx_kconv_pencil(ChiArgs a, UnfoldTab t, int phase) {
    (void)t; (void)phase;
    const long long ncols = a.npairs * GRP;
    const int ch = a.vch0 + (int)(threadIdx.x % GRP), nch = a.vna * a.vnb;
    unsigned long long kx_mask = ~0ull;
#if LRX_M11Q
    kx_mask = 0ull;
    constexpr int PL = NY * NZ;
    for (int r = 0; r < a.nsel; ++r) {
        const int kx = __ldg(a.qsel + r) / PL;
        kx_mask |= (1ull << kx);
    }
#endif
    lrx_kbox::pencil_group_warp_pass<NX, NY, NZ, LRX_SM, GRP, LRX_THREADS2>(
        a.y, ncols, a.npairs, ChiWarpMid{&a, ch, ch < nch ? ch : nch - 1, kx_mask},
        lrx_kbox::Live::rows(a.live, a.my, a.p0, false));
}
#if LRX_M11Q
#ifndef LRX_TRQ
#define LRX_TRQ 1
#endif
// Split-arm m11q phase 2: pruned forward (z, y) plane pass on compact a.yq (NK, npairs) + qsel store.
// Skips every kx plane that has no qsel row, and on active kx planes runs forward y-FFT only on active kz.
extern "C" __global__ void __launch_bounds__(LRX_THREADS3) lrx_kconv_qplane(ChiArgs a, UnfoldTab t, int phase) {
    extern __shared__ lrx_c2 sm[];
    (void)t;
    using G = lrx_kbox::Geo<NX, NY, NZ>;
    constexpr int PL = NY * NZ;
    constexpr int TRQ = LRX_TRQ;
    __shared__ unsigned short akz_sm[NZ];
    __shared__ unsigned char kz_flag[NZ];
    __shared__ int n_akz;
    const lrx_kbox::Live lv = lrx_kbox::Live::rows(a.live, a.my, a.p0, false);
    const long long b = lv.b(), e = lv.e(a.npairs), nct = (e - b + TRQ - 1) / TRQ;
    for (long long w = blockIdx.x; w < (long long)NX * nct; w += gridDim.x) {
        const int kx = int(w / nct);
        const long long c0 = b + (w % nct) * TRQ;
        for (int kz = threadIdx.x; kz < NZ; kz += blockDim.x) kz_flag[kz] = 0u;
        __syncthreads();
        for (int r = threadIdx.x; r < a.nsel; r += blockDim.x) {
            const int qr = __ldg(a.qsel + r);
            if (qr / PL == kx) kz_flag[(qr % PL) % NZ] = 1u;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int nz = 0;
            for (int kz = 0; kz < NZ; ++kz)
                if (kz_flag[kz]) akz_sm[nz++] = static_cast<unsigned short>(kz);
            n_akz = nz;
        }
        __syncthreads();
        if (n_akz == 0) continue;
        for (int i = threadIdx.x; i < PL * TRQ; i += blockDim.x) {
            const int tt_c = i % TRQ, p = i / TRQ, k = kx * PL + p;
            lrx_c2* dst = sm + tt_c * G::PR + G::plane_at(p);
            if (c0 + tt_c < e) lrx_async::copy<16>(dst, a.yq + (long long)k * a.npairs + (c0 + tt_c));
            else { dst->x = 0.0; dst->y = 0.0; }
        }
        lrx_async::commit();
        lrx_async::wait_all();
        __syncthreads();
        if constexpr (NZ > 1) {
            for (int l = threadIdx.x; l < TRQ * NY; l += blockDim.x) {
                int j, li;
                lrx_kbox::line_of<TRQ>(l, NY, j, li);
                lrx_kbox::line_fft<NZ, LRX_SM, cufftdx::fft_direction::forward>(
                    sm + j * G::PR + li * G::ZP, 1);
            }
            __syncthreads();
        }
        if constexpr (NY > 1) {
            for (int l = threadIdx.x; l < TRQ * n_akz; l += blockDim.x) {
                int j, li;
                lrx_kbox::line_of<TRQ>(l, n_akz, j, li);
                const int kz = int(akz_sm[li]);
                lrx_kbox::line_fft<NY, LRX_SM, cufftdx::fft_direction::forward>(
                    sm + j * G::PR + kz, G::ZP);
            }
            __syncthreads();
        }
        for (int r = 0; r < a.nsel; ++r) {
            const int qr = __ldg(a.qsel + r);
            if (qr / PL != kx) continue;
            const int p = qr - kx * PL;
            for (int tt_c = threadIdx.x; tt_c < TRQ; tt_c += blockDim.x) {
                if (c0 + tt_c < e) {
                    const lrx_c2 v = sm[tt_c * G::PR + G::plane_at(p)];
                    a.acc[(long long)r * a.pairs + (a.p0 + c0 + tt_c)] = {v.x * a.sf, v.y * a.sf};
                }
            }
        }
        __syncthreads();
    }
    if (phase == 1) {
        const lrx_kbox::Live lv_all = lrx_kbox::Live::rows(a.live, a.my, 0, false);
        chi_zero_dead_q(a, lv_all.b(), lv_all.e(a.pairs));
    }
}
#endif
#endif
#endif
#endif
)__lrx__";

// ---------------------------------------------------------------------------
//  Mode 10: the plane FFT with gather-on-load.  Its own embedded source: it
//  shares the build, the NVRTC options and the cubin cache with the family,
//  not its kernels.  Compile-time: LRX_NX = n_b, LRX_NY = n_c (the plane),
//  LRX_NZ = b1, LRX_NS = c1: the Good-Thomas splits n_b = b1*b2 and
//  n_c = c1*c2 (gcd 1, every factor <= 40; b2 = 1 only for a prime power <= 40), so
//  every line FFT is a cuFFTDx thread FFT and the splits need index maps only,
//  no twiddle.  A block keeps LRX_PB whole (n_b, n_c|1) planes in shared
//  memory: row passes on the occupied rows, column passes on all columns, one
//  coalesced store.  HBM traffic is one read of the cylinder and one write of
//  the plane.
// ---------------------------------------------------------------------------
static const char* kPlaneSrc = R"__lrx__(
#include <cufftdx.hpp>
#include "lrx_async_gather.cuh"

struct __align__(16) lrx_c2 { double x, y; };
struct PlaneGather {
    const int* gidx;       // (rows, n_c): cylinder column of each cell of an occupied row, -1 = empty
    const int* row_of;     // (rows,): the plane row b of occupied row r
    const int* start;      // () slab start on F's axis 1
    long long rows, n_col, planes, s_len, n_pg, inner;
};

constexpr int NB = LRX_NX, NC = LRX_NY;
constexpr int B1 = LRX_NZ, B2 = NB / B1, C1 = LRX_NS, C2 = NC / C1;
constexpr int LD = NC | 1;             // odd row pitch: the column lines read conflict-free
constexpr int ROWS = LRX_ROWS;         // the table's occupied rows (the loops also guard the run-time count)
constexpr bool STAGE = LRX_STAGE;      // a (ROWS, NC) staging block per plane fits beside the planes
constexpr int PB = LRX_PB;             // planes per block

template <int M>
using TFFT = decltype(cufftdx::Size<M>() + cufftdx::Precision<double>() +
                      cufftdx::Type<cufftdx::fft_type::c2c>() +
                      cufftdx::Direction<cufftdx::fft_direction::forward>() +
                      cufftdx::Thread() + cufftdx::SM<LRX_SM>());

// Good-Thomas when gcd(N1, N2) == 1 (zero twiddles): length-N DFT is the N1 x N2 DFT of
// x[(N2 i1 + N1 i2) mod N], output frequency k at slot(k) = (N2 (k%N1) + N1 (k%N2)) mod N.
// Cooley-Tukey when gcd(N1, N2) > 1 (prime powers 64=8*8, 81=9*9, 128=16*8, ...):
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

// One factor pass on one line of length M (N1 on FIRST, else N2) along `base` (element stride es).
// `live` (first column pass only) reads a dead plane row as zero; `src` (first row pass with
// staging) reads the line from the staging block and writes it to `base`.
template <int N, int N1, int N2, bool FIRST, bool SRC = false>
__device__ __forceinline__ void pfa_line(lrx_c2* base, int es, int i, const unsigned char* live,
                                         const lrx_c2* src = nullptr) {
    constexpr int M = FIRST ? N1 : N2;
    if constexpr (M > 1) {
        using F = TFFT<M>;
        using V = typename F::value_type;
        constexpr bool pfa = (N2 == 1) || lrx_coprime(N1, N2);
        V v[F::storage_size];
#pragma unroll
        for (int e = 0; e < M; ++e) {
            const int p = pfa ? (((FIRST ? N2 : N1) * e + (FIRST ? N1 : N2) * i) % N)
                              : (FIRST ? (e * N2 + i) : (i * N2 + e));
            lrx_c2 z = {0.0, 0.0};
            if constexpr (SRC) z = src[p * es];               // the staged row (es = 1)
            else if (live == nullptr || live[p]) z = base[p * es];
            v[e].x = z.x; v[e].y = z.y;
        }
        F().execute(v);
#pragma unroll
        for (int e = 0; e < M; ++e) {
            const int p = pfa ? (((FIRST ? N2 : N1) * e + (FIRST ? N1 : N2) * i) % N)
                              : (FIRST ? (e * N2 + i) : (i * N2 + e));
            double rx = v[e].x, ry = v[e].y;
            if constexpr (!pfa && FIRST) {
                if (i > 0 && e > 0) {
                    double sy, cx;
                    sincospi(-2.0 * static_cast<double>(i * e) / static_cast<double>(N), &sy, &cx);
                    const double nx = rx * cx - ry * sy;
                    ry = rx * sy + ry * cx;
                    rx = nx;
                }
            }
            base[p * es].x = rx; base[p * es].y = ry;
        }
    }
}

// PB planes per block (small planes share a block, so a pass has enough lines);
// LRX_RB blocks per SM the shared memory allows (capped at 2), so the register
// cap lets them all in.  Blocks are persistent (the host caps the grid at the
// resident count).  With STAGE the next group's occupied cells are gathered
// asynchronously (lrx_async, cp.async) into a (ROWS, NC) staging block per
// plane while this group's passes run; the first row pass reads them there.
// The table is a run-time argument; its row count ROWS is compiled in, so the
// index math divides by constants (a run-time count cost 2-15% at 25^2-54^2).
extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_RB) lrx_kconv(
    const lrx_c2* __restrict__ fin, lrx_c2* __restrict__ yout, PlaneGather g) {
    extern __shared__ lrx_c2 buf[];                  // PB planes of (NB, LD), then PB staging (ROWS, NC)
    constexpr int PS = NB * LD, SS = ROWS * NC;
    lrx_c2* stg = buf + PB * PS;
    __shared__ unsigned char live[NB];
    __shared__ int rowb[ROWS];
    __shared__ long long foff[PB];
    const int rows = static_cast<int>(g.rows);       // <= ROWS
    for (int b = threadIdx.x; b < NB; b += blockDim.x) live[b] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < rows; r += blockDim.x) { rowb[r] = g.row_of[r]; live[g.row_of[r]] = 1; }
    // Output plane (a, j, r) of Y (A, n_pg, inner) reads F plane (a, start + j, r)
    // of F (A, s_len, inner): the slab F[:, start:start+n_pg] in place.
    long long st = *g.start;
    st = st < 0 ? 0 : (st > g.s_len - g.n_pg ? g.s_len - g.n_pg : st);
    const long long groups = (g.planes + PB - 1) / PB;
    // The cylinder offsets of group gi's planes, then one async gather of their
    // occupied cells (zeros implicit) into the staging blocks or the planes.
    auto issue = [&](long long gi) {
        const long long p0 = gi * PB;
        const int np = g.planes - p0 < PB ? static_cast<int>(g.planes - p0) : PB;
        if (threadIdx.x < np) {
            const long long plane = p0 + threadIdx.x;
            const long long a = plane / (g.n_pg * g.inner), rem = plane - a * g.n_pg * g.inner;
            foff[threadIdx.x] = ((a * g.s_len + st) * g.inner + rem) * g.n_col;
        }
        __syncthreads();
        for (int t = threadIdx.x; t < np * SS; t += blockDim.x) {
            const int q = t / SS, u = t - q * SS, r = u / NC;
            if (r >= rows) continue;
            const int col = g.gidx[u];
            lrx_c2* dst = STAGE ? stg + t : buf + q * PS + rowb[r] * LD + (u - r * NC);
            lrx_async::cell16(dst, fin + foff[q] + (col >= 0 ? col : 0), col >= 0);
        }
        lrx_async::commit();
    };
    if (static_cast<long long>(blockIdx.x) < groups) issue(blockIdx.x);
    for (long long gi = blockIdx.x; gi < groups; gi += gridDim.x) {
        const long long p0 = gi * PB;
        const int np = g.planes - p0 < PB ? static_cast<int>(g.planes - p0) : PB;
        lrx_async::wait_all();
        __syncthreads();
        // Row FFTs (along c) on the occupied rows only; with STAGE the first
        // factor pass reads the staged rows and writes the planes.
        for (int l = threadIdx.x; l < np * ROWS * C2; l += blockDim.x) {
            const int q = l / (ROWS * C2), u = l - q * ROWS * C2, r = u / C2;
            if (r >= rows) continue;
            pfa_line<NC, C1, C2, true, STAGE>(buf + q * PS + rowb[r] * LD, 1, u % C2, nullptr,
                                              stg + q * SS + r * NC);
        }
        __syncthreads();
        const long long gn = gi + gridDim.x;
        if (STAGE && gn < groups) issue(gn);         // the staging is free: prefetch
        if constexpr (C2 > 1) {
            for (int l = threadIdx.x; l < np * ROWS * C1; l += blockDim.x) {
                const int q = l / (ROWS * C1), u = l - q * ROWS * C1, r = u / C1;
                if (r >= rows) continue;
                pfa_line<NC, C1, C2, false>(buf + q * PS + rowb[r] * LD, 1, u % C1, nullptr);
            }
            __syncthreads();
        }
        // Column FFTs (along b) on every column; a dead row loads as zero.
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
        if (!STAGE && gn < groups) issue(gn);        // the planes are free
    }
}
)__lrx__";

// ---------------------------------------------------------------------------
//  Build and cache
// ---------------------------------------------------------------------------
struct Built { CUfunction fn = nullptr; int rb = 1; int smem = 0; double compile_ms = 0.0; int threads = kThreads;
               long long grid_cap = 0;     // grid_cap: mode 10's resident blocks (0 = none)
               // Mode 11 (k-box stage): arm 0 single pass (tr tile columns, smem), arm 1 split:
               // the plane pass (tr = its tile columns, smem) and the group pencil (threads2, smem2).
               int arm = 0, tr = 0, ty = 0, threads2 = 0, smem2 = 0, sms = 0;
               // Mode 8 with the interaction read from its parents (variant wa*8 + wb), split arm: the
               // W_R chunk pass (phase 4), tiles of trw columns at threads3 / smem3.
               int trw = 0, threads3 = 0, smem3 = 0;
               // Mode 7, split arm: the mid (fn2 at threads2) and pass (fn3 at threads3 / smem3) entries.
               CUfunction fn2 = nullptr, fn3 = nullptr;
               // m7s: arm 2's whole-group passes (LRX_M7S), its column blocks per SM (0 = not m7s).
               int m7s = 0;
               int m11f = 0;               // mode 11: the fused single-arm tile (writes acc on overwrite)
               const char* arm_name = "";  // the build log's arm (tests/test_kconv_xla_gate.py arm_cases)
               };
// A split arm's plane tile of whole groups of ss columns.  Every caller (modes 7, 8, 9 and mode 8's
// W_R chunk) passes wide: the most whole groups the opt-in memory holds, one block per SM.  The
// non-wide branch (two blocks per SM) is unused; at CrI3 24x24 it measured 1.09-1.12x per mode-8
// call, below the bar for keeping a second rule (KCONV 2026-10-09).  The tile's pairs share their per-k
// unfold tables (20^3 ns 2: 24 columns, the mode-7 gather 3.88 -> 3.65 ms against 16; one column per
// plane wrote 16-byte runs and ran mode 9 no faster than its single arm, KCOLRES).
static int split_plane_tile(int nky, int nkz, long long pr, int ss, long long smem_optin, bool wide = false) {
    if (wide) return static_cast<int>(std::max<long long>(1, smem_optin / (pr * 16) / ss)) * ss;
    int grp = 1;
    while (static_cast<long long>(nky) * nkz * grp < kThreads && 2LL * ss * (2 * grp) * pr * 16 <= smem_optin)
        grp *= 2;
    return ss * grp;
}
// GATE mathdx-kconv-kbox-residency for mode 7's split arm when its plane tile (whole groups of ss
// columns) exceeds the opt-in memory even at one group: "" when it fits (e.g. ns 4 at >= 26^3 on an
// A100).  Mode 9's split tile is checked with the k-box family's other tiles.
static std::string split_tile_refusal(int mode, int nkx, int nky, int nkz, int ns, long long pr, int tile,
                                      long long smem_optin) {
    const long long need = static_cast<long long>(tile) * pr * 16;
    if (need <= smem_optin) return "";
    std::ostringstream os;
    os << "GATE mathdx-kconv-kbox-residency: got k-grid (" << nkx << "," << nky << "," << nkz << ") with ns=" << ns
       << " (mode " << mode << "), whose split plane tile of one spin group needs " << need << " B; want <= "
       << smem_optin << " B of opt-in shared memory on this device; why: the plane pass keeps a (ky, kz) plane "
          "of whole spin groups resident; fix: a smaller k-grid";
    return os.str();
}
// ctx, mode, nkx, nky, nkz, ns, nsr, f32, variant (mode 11: the static completion; mode 7: its output spin
// block; mode 8: wa*8 + wb, the interaction's Lorentz widths when it is read from its parents, 0 = V_R)
using Key = std::tuple<CUcontext, int, int, int, int, int, int, int, int>;
constexpr int kLiveBit = 1 << 16;                  // build(variant | kLiveBit): the kconv call's live program
constexpr int kKfBit = 1 << 17;                    // build(7, variant | kKfBit): the call carries lkf / rkf
constexpr int kM7WBit = 1 << 18;                   // build(7, variant | kM7WBit): fused Mode 9->7 scalar W unfold
static std::mutex g_mu;
static std::map<Key, Built> g_cache;
static std::map<Key, std::string> g_fail;

using rtc::exists;
using rtc::toolkit_include;

// The tile-table plan of modes 7 and 11 (kbox_stage.cuh UnfoldTiles).  A block holds tp pairs'
// bank (bank_pair bytes each) and the tables; the load needs <= 64 registers at 256 threads, so
// shared memory sets the residency, up to four blocks per SM, and never fewer than two (one
// block per SM serialises its phases: U2b, ncu).  Among the tiles of at most tp_max pairs (a
// power of two): most_blocks takes the one that keeps the most blocks resident (mode 11: one
// transform and a reduction per tile), else the largest (mode 7: two transforms and a store per
// tile, whose axis passes idle a block below ~256 lines); tp = 0: none fits.  Measured on the
// 6x6 bispinor harnesses (A100, U2c): mode 11 96.6 ms at 1 pair x 4 blocks vs 100.7 at 2 x 2;
// mode 7 65.6 ms at 2 pairs x 3 blocks vs 80.5 at 1 x 4.
//
// The tables pay only where the register load cannot keep two blocks resident: it holds a
// pair's g, U and Ur live per thread, 3 ns^2 complex values = 12 ns^2 registers, against 128 per
// thread at two blocks of 256.  At ns = 4 that is 192 (172-254 measured, one block per SM; the
// tables won 1.7-1.9x); at ns = 2 it is 48 and the register load already runs three blocks per
// SM, while the tables, O(ns) per pair against an O(ns^2) bank, shrink the tile to two pairs (CrI3
// 8x8 ns 2: Sigma tau 5.58 -> 6.24 s on the tables).  So: the tables when 12 ns^2 > 64.
static bool tile_tables_pay(int ns) { return 12 * ns * ns > 64; }
struct DevProps {
    int dev = 0, cc_major = 0, cc_minor = 0, smem_optin = 0;
    int smem_sm = 0, smem_rsv = 0, thr_sm = 0, sms = 0;
};
static bool get_dev_props(int dev, DevProps* out, std::string* why) {
    static std::mutex mu;
    static std::map<int, DevProps> cache;
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = cache.find(dev); it != cache.end()) { *out = it->second; return true; }
    DevProps dp{};
    dp.dev = dev;
    auto attr = [&](cudaDeviceAttr a, int* dst, const char* name) {
        cudaError_t e = cudaDeviceGetAttribute(dst, a, dev);
        if (e != cudaSuccess) { *why = std::string(name) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    if (!attr(cudaDevAttrComputeCapabilityMajor, &dp.cc_major, "cc major") ||
        !attr(cudaDevAttrComputeCapabilityMinor, &dp.cc_minor, "cc minor") ||
        !attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, &dp.smem_optin, "opt-in shared memory") ||
        !attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor, &dp.smem_sm, "shared memory per SM") ||
        !attr(cudaDevAttrReservedSharedMemoryPerBlock, &dp.smem_rsv, "reserved shared memory") ||
        !attr(cudaDevAttrMaxThreadsPerMultiProcessor, &dp.thr_sm, "threads per SM") ||
        !attr(cudaDevAttrMultiProcessorCount, &dp.sms, "SM count"))
        return false;
    *out = cache[dev] = dp;
    return true;
}

struct TilePlan { int tp = 0, blocks = 0; long long smem = 0; };
static TilePlan tile_table_plan(const DevProps& dp, int tp_max, long long bank_pair, int nk, int ns, int nw,
                                bool most_blocks) {
    TilePlan p;
    for (int tp = std::max(1, tp_max); tp >= 1; tp /= 2) {
        const long long blk = tp * bank_pair + lrx_kbox::UnfoldTiles{nk, ns, ns, tp, nw}.bytes();
        const int nb = blk <= dp.smem_optin ? static_cast<int>(std::min<long long>(4, dp.smem_sm / (blk + dp.smem_rsv))) : 0;
        if (nb >= 2 && nb > p.blocks) { p.tp = tp; p.blocks = nb; p.smem = blk; }
        if (!most_blocks && p.tp) break;
    }
    return p;
}

struct Prepared {
    rtc::Program prog;
    std::string dir, path, key_hex, missing;
    Built b;
    int variant_clean = 0;
    int chi_minb = 1, chi_carve = 100, m1_carve = 0, lor_minb = 1;
    bool fn2_is_smem3 = false;
    const char* err_where = nullptr;
    std::string err_why;
    ffi::ErrorCode err_code = ffi::ErrorCode::kInternal;
};

// Pure-CPU planning shared by build() and background sibling pre-warming: decides arm/tile/SMEM/defs
// and computes the content-addressed disk cache key without touching any CUDA context.
static bool prepare_program(const DevProps& dp, int mode, int nkx, int nky, int nkz, int ns, int nsr,
                            bool f32, int variant, std::string_view mathdx_root, std::string_view cubin_dir,
                            Prepared* out) {
    if (nsr == 0) nsr = ns;
    const int live_prog = (variant & kLiveBit) ? 1 : 0;
    const bool kf_tabs = (variant & kKfBit) != 0;      // mode 7: the k-fastest tables m7f reads
    const bool m7_w = (mode == 7) && ((variant & kM7WBit) != 0);
    variant &= ~(kLiveBit | kKfBit | kM7WBit);
    out->variant_clean = variant;
    auto bad = [&](const char* where, const std::string& why, ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
        out->err_where = where; out->err_why = why; out->err_code = code; return false;
    };
    const int cc_major = dp.cc_major, cc_minor = dp.cc_minor, smem_optin = dp.smem_optin;
    const int nk = nkx * nky * nkz, sp = nk | 1;
    // Modes 0/1/6 keep (2 + n_vtx) nk-long banks per row (complex128); small-nk grids raise RB past
    // kRowsMax=16 up to ceil(256/lines) so 1^3/2^3/3^3 fill all 8 warps.  Mode 1 hoists D reads
    // (m1_stage=1: stage phased V_l[/V_r] once -> (1 or 2)*ns^2 reads instead of 2*ns^4, 1 sincospi)
    // or the combined phase (m1_stage=2: 1 sincospi) out of the (a,b) loop when SMEM permits.
    const bool pair = mode < 2 || mode == 6;
    const int pair_close_conj = pair ? (variant & 1) : 0;
    const int pair_eq_win = pair ? ((variant >> 1) & 1) : 0;
    const int pair_nvtx = pair ? (1 + ((variant >> 2) & 3)) : 1;
    const int pair_qsel = pair ? ((variant >> 4) & 1) : 0;
    long long row_bytes = (2LL + pair_nvtx) * 16 * sp;
    long long rb = 1;
    int m1_stage = 0;
    long long m1_extra = 0;
    if (pair) {
        const long long qsel_stat = pair_qsel
            ? (((2LL * nky * nkz + 15) / 16) * 16 + ((2LL * nkz + 15) / 16) * 16 + 16) : 0;
        const long long eff_optin = std::max(0LL, static_cast<long long>(smem_optin) - qsel_stat);
        const int max_ax = std::max({nkx, nky, nkz});
        const int lines = std::max(1, nk / max_ax);
        const long long rb_cap = std::min<long long>(kThreads, std::max<long long>(kRowsMax, (kThreads + lines - 1) / lines));
        const long long pair_stat = mode == 6 ? 16 : (mode == 1 ? 8 : 0);
        const long long pair_row = row_bytes + pair_stat;
        const long long budget = std::min<long long>(kSmemBudget, eff_optin);
        rb = std::min<long long>(rb_cap, budget / pair_row);
        if (rb < 1) rb = std::min<long long>(rb_cap, eff_optin / pair_row);
        if (mode == 1 && ns > 1 && rb >= 1) {
            const long long v_extra = (pair_eq_win ? 1LL : 2LL) * ns * ns * nk * 16;
            const long long v_row = pair_row + v_extra;
            const long long two_blk_budget = std::min<long long>(eff_optin, dp.smem_sm / 2 - dp.smem_rsv - qsel_stat);
            long long rb_v = std::min<long long>(rb_cap, std::max(0LL, two_blk_budget) / v_row);
            if (rb_v < std::min<long long>(4, rb)) rb_v = std::min<long long>(rb_cap, eff_optin / v_row);
            if (rb_v >= std::min<long long>(4, rb)) {
                m1_stage = 1; m1_extra = v_extra; rb = rb_v;
                if (2 * (rb * (row_bytes + m1_extra) + pair_stat * rb + qsel_stat + dp.smem_rsv) <= dp.smem_sm)
                    out->m1_carve = 100;
            } else {
                const long long p_extra = static_cast<long long>(nk) * 16;
                const long long p_row = pair_row + p_extra;
                const long long rb_p = std::min<long long>(rb_cap, eff_optin / p_row);
                if (rb_p >= std::min<long long>(rb, 2)) { m1_stage = 2; m1_extra = p_extra; rb = rb_p; }
            }
        }
    }
    const int lor_wa = mode == 8 ? variant / 8 : 0, lor_wb = mode == 8 ? variant % 8 : 0;
    const int lor_ws = lor_wa * lor_wb;
    const lrx_kbox::Plan lor_plan = mode == 8
        ? lrx_kbox::kbox_plan(nkx, nky, nkz, ns * ns + lor_ws, 1, 16, smem_optin, 2, 1) : lrx_kbox::Plan{};
    const bool lor_split = mode == 8 && lor_plan.arm == 1;
    const int chi_grp = 2 * ns * ns;
    const bool chi_q = (mode == 11) && (((variant >> 2) & 1) != 0);
    const bool chi_real = (mode == 11) && (((variant >> 3) & 1) != 0);
    lrx_kbox::Plan kplan{};
    int chi_trc = 0, chi_ty = 0, chi_threads = 0, chi_threads2 = 0, chi_tt = 0, chi_minb = 1, chi_carve = 100;
    int chi_m11f = 0, chi_trq = 0, chi_threads3 = 0;
    long long chi_smem = 0, chi_smem2 = 0, chi_smem3 = 0;
    if (mode == 11) {
        const long long chi_q_stat = chi_q
            ? (((2LL * nky * nkz + 15) / 16) * 16 + ((2LL * nkz + 15) / 16) * 16 + 16) : 0;
        kplan = lrx_kbox::kbox_plan(nkx, nky, nkz, ns * ns, 2, 16,
                                    static_cast<int>(std::max(0LL, static_cast<long long>(smem_optin) - chi_q_stat)),
                                    1, 1);
        const lrx_kbox::Geometry g{nkx, nky, nkz};
        rb = 1;
        chi_ty = std::max(1, kThreads / chi_grp);
        if (kplan.arm == 0) {
            chi_trc = kplan.tr * chi_grp;
            chi_threads = kplan.threads;
            chi_smem = kplan.smem;
            if (cc_major >= 8 && kplan.threads == kThreads && tile_tables_pay(ns) && !(variant & 2)) {
                const TilePlan tt = tile_table_plan(dp, kplan.tr, static_cast<long long>(chi_grp) * g.rs() * 16,
                                                    nk, ns, 0, true);
                if (tt.tp > 0 && tt.smem + chi_q_stat <= smem_optin) {
                    chi_tt = tt.tp; chi_minb = tt.blocks; chi_trc = tt.tp * chi_grp; chi_smem = tt.smem;
                }
            }
            if (!chi_tt && !tile_tables_pay(ns)) {
                if (ns == 2 && !(variant & 2)) {
                    chi_m11f = 1;
                    const long long gitems = static_cast<long long>(chi_trc / chi_grp) * nk;
                    chi_threads = gitems > kThreads ? 2 * kThreads : kThreads;
                }
                chi_minb = static_cast<int>(std::max<long long>(1, std::min<long long>(2, dp.smem_sm / (chi_smem + chi_q_stat + dp.smem_rsv))));
            }
        } else {
            const bool wide = nkx <= ((variant & 2) ? 12 : 20);
            chi_trc = kplan.tr;
            chi_smem = static_cast<long long>(chi_trc) * g.pr() * 16;
            chi_smem2 = 0;
            const bool two = 2 * (chi_smem + dp.smem_rsv) <= dp.smem_sm;
            chi_threads = two ? kThreads : 2 * kThreads;
            chi_threads2 = wide ? 2 * kThreads : kThreads;
            chi_ty = chi_threads2 / chi_grp;
            chi_minb = two ? 2 : 1;
            chi_carve = static_cast<int>(std::min<long long>(
                100, (100LL * chi_minb * (chi_smem + dp.smem_rsv) + dp.smem_sm - 1) / dp.smem_sm));
            if (chi_q) {
                chi_trq = split_plane_tile(nky, nkz, g.pr(), 1, std::max(0LL, static_cast<long long>(smem_optin) - 256), true);
                chi_smem3 = static_cast<long long>(chi_trq) * g.pr() * 16;
                chi_threads3 = kThreads;
            }
        }
    }
    const bool kbox_rows = (mode >= 2 && mode <= 5) || mode == 9;
    const bool kbox_single_only = mode == 4 || mode == 5;
    int kb_arm = 0, kb_tr = 0, kb_ty = 0, kb_threads = 0, kb_threads2 = 0;
    long long kb_smem = 0, kb_smem2 = 0;
    int lor_trw = 0, lor_minb = 1, kb_threads3 = 0, m8_prune = 0;
    long long kb_smem3 = 0;
    if (kbox_rows || mode == 8) {
        const lrx_kbox::Geometry g{nkx, nky, nkz};
        rb = 1;
        if (mode == 9) {
            const int ss = ns * nsr;
            const lrx_kbox::Plan kp = lrx_kbox::kbox_plan(nkx, nky, nkz, ss, 1, 16, smem_optin, 1, 1);
            kb_arm = kp.arm != 0 || kp.tr * ss < 2 ? 1 : 0;
            kb_tr = kb_arm == 0 ? kp.tr * ss : split_plane_tile(nky, nkz, g.pr(), ss, smem_optin, true);
            kb_threads = kb_arm == 0 ? kp.threads : (nkx <= 20 ? 2 * kThreads : kThreads);
            kb_smem = kb_arm == 0 ? kp.smem : static_cast<long long>(kb_tr) * g.pr() * 16;
        } else if (kbox_rows) {
            const lrx_kbox::Plan kp = lrx_kbox::kbox_plan(nkx, nky, nkz, 1, 1, f32 ? 8 : 16, smem_optin,
                                                          mode == 2 || mode == 4 ? 2 : 1,
                                                          kbox_single_only ? 1 : 2);
            kb_arm = kp.arm; kb_tr = kp.tr; kb_threads = kp.arm == 0 ? kp.threads : kThreads; kb_smem = kp.smem;
        } else if (!lor_split) {
            kb_arm = 0; kb_tr = lor_plan.tr * ns * ns; kb_threads = kThreads; kb_smem = lor_plan.smem;
            const int smem_bps = static_cast<int>(std::max<long long>(
                1, dp.smem_sm / (kb_smem + dp.smem_rsv)));
            // With lor_unfold_direct (<= 112 regs at ns=4, <= 80 regs at ns<=2), pin >= 2 blocks/SM
            // where SMEM allows so single-arm Mode 8 leaves the 6.25%-occupancy 1-block cliff.
            lor_minb = std::min(smem_bps, (ns <= 2 && lor_ws <= 4) ? 3 : 2);
            const long long prune_stat = ((2LL * nky * nkz + 15) / 16) * 16 + ((2LL * nkz + 15) / 16) * 16 + 16;
            m8_prune = (kb_smem + prune_stat <= smem_optin &&
                        dp.smem_sm / (kb_smem + prune_stat + dp.smem_rsv) >= lor_minb) ? 1 : 0;
        } else {
            const int ss = ns * ns;
            kb_arm = 1;
            kb_tr = split_plane_tile(nky, nkz, g.pr(), ss, std::max(0LL, static_cast<long long>(smem_optin) - 256), true);
            kb_threads = 2 * kThreads; kb_threads2 = kb_threads; kb_ty = kb_threads2 / ss;
            kb_smem = static_cast<long long>(kb_tr) * g.pr() * 16; kb_smem2 = 0;
            if (lor_ws > 0) {
                lor_trw = split_plane_tile(nky, nkz, g.pr(), lor_ws, smem_optin, true);
                kb_smem3 = static_cast<long long>(lor_trw) * g.pr() * 16;
                kb_threads3 = 2 * kThreads;
            }
        }
        if (kb_smem > smem_optin || kb_smem2 > smem_optin || kb_smem3 > smem_optin ||
            (kbox_single_only && kb_arm != 0)) {
            std::ostringstream os;
            os << "GATE mathdx-kconv-kbox-residency: got k-grid (" << nkx << "," << nky << "," << nkz << ") with ns="
               << ns << " (mode " << mode << "), whose k-box " << (kb_arm ? "plane/pencil" : "tile") << " needs "
               << kb_smem << " / " << kb_smem2 << " / " << kb_smem3 << " B; want <= " << smem_optin
               << " B of opt-in shared memory on "
                  "this device" << (kbox_single_only ? " for one whole column (modes 4 and 5 have no split arm)" : "")
               << "; why: the stage keeps a (ky, kz) plane of its tile columns resident; fix: a smaller k-grid";
            return bad("residency", os.str(), ffi::ErrorCode::kInvalidArgument);
        }
    }
    const int blk = (mode == 7 && variant > 0) ? variant : ns;
    int m7_tp = 0, m7_blocks = 0, m7_tr = 0, m7_threads = 0, m7_arm = 0, m7_mid = 0, m7_pass = 0, m7_s = 0;
    int m7_f = 0, m7_col_bps = 1, m7_f_kout = 0, m7_f_spin = 0, m7_f_db = 0, m7_tt_prune = 0;
    long long m7_smem = 0, m7_col_smem = 0;
    if (mode == 7) {
        const lrx_kbox::Geometry g{nkx, nky, nkz};
        const int sso = blk * blk;
        const int grp_cols = m7_w ? (sso + 1) : sso;
        const lrx_kbox::Plan kp = lrx_kbox::kbox_plan(nkx, nky, nkz, grp_cols, 1, 16, smem_optin, 2, 1);
        m7_arm = kp.arm != 0 || kp.tr < 1 || (!m7_w && kp.tr * sso < 2) ? 1 : 0;
        if (m7_arm != 0) {
            const long long plane_budget = (g.rs() * 16 <= smem_optin)
                ? static_cast<long long>(smem_optin)
                : std::max(0LL, static_cast<long long>(smem_optin) - 256);
            m7_tr = split_plane_tile(nky, nkz, g.pr(), sso, plane_budget, true);
            const std::string why = split_tile_refusal(7, nkx, nky, nkz, ns, g.pr(), m7_tr, plane_budget);
            if (!why.empty()) return bad("residency", why, ffi::ErrorCode::kInvalidArgument);
            m7_threads = ns <= 2 ? 2 * kThreads : kThreads;
            m7_mid = kThreads; m7_pass = 2 * kThreads;
            m7_smem = static_cast<long long>(m7_tr) * g.pr() * 16; m7_blocks = 1;
            if (g.rs() * 16 <= smem_optin) {
                m7_arm = 2; m7_mid = 2 * kThreads; m7_col_smem = g.rs() * 16;
                const long long tpp = m7_tr / sso;
                const long long m7s_z_stat = ((2LL * nkz + 15) / 16) * 16 + ((nkz + 15) / 16) * 16 + 16;
                m7_s = (blk == ns && nsr == ns && ns == 2 && m7_smem + tpp * 16 <= smem_optin &&
                        m7_col_smem + static_cast<long long>(nky) * nkz * 8 + m7s_z_stat <= smem_optin) ? 1 : 0;
                if (m7_s) {
                    const long long pl = static_cast<long long>(nky) * nkz;
                    m7_mid = static_cast<int>(std::min<long long>(512, std::max<long long>(256, (pl + 31) / 32 * 32)));
                    m7_col_bps = static_cast<int>(std::max(1LL, std::min<long long>(
                        {2LL, dp.smem_sm / (m7_col_smem + pl * 8 + m7s_z_stat + dp.smem_rsv),
                         static_cast<long long>(dp.thr_sm) / m7_mid})));
                }
            }
        } else {
            m7_tr = kp.tr * sso;
            m7_threads = tile_tables_pay(ns) ? kThreads : kp.threads;
            m7_smem = static_cast<long long>(kp.tr) * grp_cols * g.rs() * 16;
            if (blk == ns && nsr == ns && cc_major >= 8 && tile_tables_pay(ns)) {
                const TilePlan tt = tile_table_plan(dp, kp.tr, static_cast<long long>(grp_cols) * g.rs() * 16,
                                                    nk, ns, m7_w ? 0 : 1, false);
                if (tt.tp > 0) {
                    m7_tp = tt.tp; m7_blocks = tt.blocks; m7_smem = tt.smem; m7_tr = tt.tp * sso;
                    const long long tt_prune_stat = ((2LL * nky * nkz + 15) / 16) * 16 + ((2LL * nkz + 15) / 16) * 16 + 16;
                    m7_tt_prune = (m7_smem + tt_prune_stat <= smem_optin &&
                                   dp.smem_sm / (m7_smem + tt_prune_stat + dp.smem_rsv) >= m7_blocks) ? 1 : 0;
                }
            }
            const long long apnt_bytes = ((2LL * nky * nkz + 15) / 16) * 16;
            const long long m7_f_stat = 32LL * (m7_tr / sso) + ((2LL * nkz + 15) / 16) * 16 + 16;
            m7_f = (kf_tabs && m7_tp == 0 && blk == ns && ns <= 2 &&
                    m7_smem + apnt_bytes + m7_f_stat <= smem_optin) ? 1 : 0;
            if (m7_f) {
                const long long thr_cap = std::max(1LL, static_cast<long long>(dp.thr_sm) / m7_threads);
                const long long base_blk = std::max(1LL, std::min<long long>(
                    {2LL, thr_cap, dp.smem_sm / (m7_smem + apnt_bytes + m7_f_stat + dp.smem_rsv)}));
                long long dyn_extra = apnt_bytes;
                const long long kout_bytes = ((4LL * nk + 15) / 16) * 16;
                if (m7_smem + dyn_extra + kout_bytes + m7_f_stat <= smem_optin &&
                    dp.smem_sm / (m7_smem + dyn_extra + kout_bytes + m7_f_stat + dp.smem_rsv) >= base_blk) {
                    m7_f_kout = 1;
                    dyn_extra += kout_bytes;
                }
                const long long spin_bytes = 16LL * nk * ns * ns;
                const long long stag_bytes = ((nk + 15) / 16) * 16;
                if (m7_smem + dyn_extra + spin_bytes + m7_f_stat <= smem_optin &&
                    dp.smem_sm / (m7_smem + dyn_extra + spin_bytes + m7_f_stat + dp.smem_rsv) >= base_blk) {
                    m7_f_spin = 1;
                    dyn_extra += spin_bytes;
                } else if (m7_smem + dyn_extra + stag_bytes + m7_f_stat <= smem_optin &&
                           dp.smem_sm / (m7_smem + dyn_extra + stag_bytes + m7_f_stat + dp.smem_rsv) >= base_blk) {
                    m7_f_spin = 2;
                    dyn_extra += stag_bytes;
                }
                m7_smem += dyn_extra;
                m7_blocks = static_cast<int>(std::max(1LL, std::min<long long>(
                    {2LL, thr_cap, dp.smem_sm / (m7_smem + m7_f_stat + dp.smem_rsv)})));
                // Double-buffer G bank across consecutive (tile, br) items when GCHUNKS == 1
                // and runtime opt-in + per-SM SMEM fit without reducing block residency
                // (portable across sm_80 A100, sm_90 H100, and future architectures).
                const long long m7_tpp = m7_tr / sso;
                const long long m7_gitems = static_cast<long long>(nk) * m7_tpp;
                const long long smem_g = static_cast<long long>(m7_tr) * g.rs() * 16;
                const long long db_stat_extra = 16LL * m7_tpp;
                if (cc_major >= 8 && m7_gitems <= m7_threads &&
                    m7_smem + smem_g + m7_f_stat + db_stat_extra <= smem_optin &&
                    dp.smem_sm / (m7_smem + smem_g + m7_f_stat + db_stat_extra + dp.smem_rsv) >= m7_blocks) {
                    m7_f_db = 1;
                    m7_smem += smem_g;
                }
            } else if (!tile_tables_pay(ns)) {
                m7_blocks = static_cast<int>(std::max(1LL, std::min(2LL, dp.smem_sm / (m7_smem + dp.smem_rsv))));
            }
        }
        rb = m7_tr;
    }
    long long plane_minb = 1, plane_static = 0, plane_stage = 0;
    const int plane_c1 = ns & 255, plane_rows = ns >> 8;
    if (mode == 10) {
        row_bytes = 16LL * nkx * (nky | 1);
        auto stat = [&](long long pb) { return 5LL * nkx + 8 * pb + 16; };
        rb = row_bytes + stat(1) <= smem_optin
            ? std::max(1LL, std::min(8LL, kPlaneGroupBytes / row_bytes)) : 0;
        const long long stage = 16LL * plane_rows * nky;
        if (rb >= 1 && stage > 0) {
            long long pb = std::max(1LL, std::min(8LL, kPlaneGroupBytes / (row_bytes + stage)));
            if (pb * (row_bytes + stage) + stat(pb) <= smem_optin) { rb = pb; plane_stage = stage; }
        }
        plane_static = stat(std::max(1LL, rb));
        if (rb < 1) {
            std::ostringstream os;
            os << "GATE mathdx-plane-residency: got plane (" << nkx << "," << nky << ") whose resident "
                  "plane needs 16*n_b*(n_c|1) + static tables = " << row_bytes << " + " << plane_static
               << " B; want <= " << smem_optin << " B of opt-in shared memory on this device; why: the plane "
                  "FFT keeps one plane and its row tables in shared memory; fix: "
                  "ffi.fft.make_plane_fft_gather routes such a plane to the XLA route at plan build";
            return bad("residency", os.str(), ffi::ErrorCode::kInvalidArgument);
        }
        plane_minb = std::max<long long>(
            1, std::min<long long>(2, dp.smem_sm / (rb * (row_bytes + plane_stage) + plane_static + 1024)));
    }
    if (mode == 11 && (kplan.arm == 1 ? (chi_trc % (ns * ns) != 0 || chi_smem > smem_optin || chi_smem2 > smem_optin)
                                      : chi_smem > smem_optin)) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-chi-residency: got k-grid (" << nkx << "," << nky << "," << nkz << ") with ns="
           << ns << ", whose k-box " << (kplan.arm ? "split" : "single") << " arm needs " << chi_smem << " / "
           << chi_smem2 << " B; want <= " << smem_optin << " B of opt-in shared memory and plane tiles of whole "
              "spin groups; why: mode 11 forms each pair from its 2*ns^2 transformed columns; fix: none here -- "
              "the router sends a grid whose split-arm plane tile does not fit to the XLA backend "
              "(ffi.fft.mathdx_refusal), so reaching this gate means that rule and this one disagree";
        return bad("residency", os.str(), ffi::ErrorCode::kInvalidArgument);
    }
    if (rb < 1) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-residency: got k-grid (" << nkx << "," << nky << "," << nkz
           << ") whose resident row needs 3*16*(nk|1)=" << row_bytes << " B"
           << "; want <= " << smem_optin << " B of opt-in shared memory on this device; why: the fused "
              "one-pass family keeps a k-row in shared memory; fix: a smaller k-grid (the "
              "family has no out-of-core arm)";
        return bad("residency", os.str(), ffi::ErrorCode::kInvalidArgument);
    }
    std::string why;
    const std::string cuda_inc = toolkit_include(&why);
    if (cuda_inc.empty()) return bad("CUDA toolkit headers for NVRTC", why);
    const std::string root(mathdx_root);
    const std::string inc = root + "/include";
    if (!exists(inc + "/cufftdx.hpp"))
        return bad("GATE mathdx-headers",
                   "got no cufftdx.hpp under " + inc + "; want the nvidia-mathdx wheel; fix: "
                   "pip install nvidia-mathdx", ffi::ErrorCode::kFailedPrecondition);
    // Options that decide the cubin.  CUFFTDX_DISABLE_CUTLASS_DEPENDENCY skips unused CUTLASS/CuTe
    // headers; omitting --generate-line-info keeps SASS identical while cutting cubin size ~4x
    // (8 MB -> 2 MB) and NVRTC wall time ~11%.
    std::vector<std::string> defs = {
        "--std=c++17", "--device-as-default-execution-space",
        "-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY",
        "--gpu-architecture=sm_" + std::to_string(cc_major) + std::to_string(cc_minor),
        "-DLRX_MODE=" + std::to_string(mode), "-DLRX_NX=" + std::to_string(nkx),
        "-DLRX_NY=" + std::to_string(nky), "-DLRX_NZ=" + std::to_string(nkz),
        "-DLRX_NS=" + std::to_string(mode == 10 ? plane_c1 : ns), "-DLRX_NSR=" + std::to_string(nsr),
        "-DLRX_RB=" + std::to_string(mode == 10 ? plane_minb : rb),
        "-DLRX_F32=" + std::string(f32 ? "1" : "0"),
        "-DLRX_SM=" + std::to_string(cc_major * 100 + cc_minor * 10)};
    if (mode == 1) defs.push_back("-DLRX_M1_STAGE=" + std::to_string(m1_stage));
    if (pair) {
        if (pair_nvtx > 1) defs.push_back("-DLRX_VTX=" + std::to_string(pair_nvtx));
        if (pair_close_conj) defs.push_back("-DLRX_CLOSE_CONJ=1");
        if (pair_eq_win) defs.push_back("-DLRX_EQ_WIN=1");
        if (pair_qsel) defs.push_back("-DLRX_QSEL=1");
    }
    if (mode == 7 || mode == 8 || mode == 9 || mode == 11) defs.push_back("-DLRX_LIVE=" + std::to_string(live_prog));
    const int plane_threads = mode == 10 && plane_minb == 1 ? 512 : kThreads;
    if (mode == 7 && blk != ns) defs.push_back("-DLRX_NA=" + std::to_string(blk));
    if (mode == 7) {
        if (m7_w) defs.push_back("-DLRX_M7W=1");
        defs.push_back("-DLRX_ARM=" + std::to_string(m7_arm));
        defs.push_back("-DLRX_TT=" + std::string(m7_tp ? "1" : "0"));
        defs.push_back("-DLRX_TP=" + std::to_string(m7_tp));
        defs.push_back("-DLRX_MINB=" + std::to_string(std::max(1, m7_blocks)));
        defs.push_back("-DLRX_TR=" + std::to_string(m7_tr));
        defs.push_back("-DLRX_THREADS=" + std::to_string(m7_threads));
        defs.push_back("-DLRX_M7F=" + std::to_string(m7_f));
        if (m7_f) {
            defs.push_back("-DLRX_M7F_SMEM_KOUT=" + std::to_string(m7_f_kout));
            defs.push_back("-DLRX_M7F_SMEM_SPIN=" + std::to_string(m7_f_spin));
            if (m7_f_db) defs.push_back("-DLRX_M7F_DB=1");
        }
        if (m7_tp) defs.push_back("-DLRX_M7_TT_PRUNE=" + std::to_string(m7_tt_prune));
        if (m7_arm) defs.push_back("-DLRX_THREADS2=" + std::to_string(m7_mid));
        if (m7_arm == 1) defs.push_back("-DLRX_THREADS3=" + std::to_string(m7_pass));
        defs.push_back("-DLRX_M7S=" + std::to_string(m7_s));
        if (m7_s) defs.push_back("-DLRX_MINB2=" + std::to_string(m7_col_bps));
    }
    bool w2 = false;
    if (kbox_rows || mode == 8) {
        defs.push_back("-DLRX_ARM=" + std::to_string(kb_arm));
        if (mode == 9) {
            w2 = kb_arm == 0 && ns == 1 && nsr == 1 && cc_major >= 8 && kb_threads % kb_tr == 0 && nk >= 128;
            defs.push_back("-DLRX_W2=" + std::string(w2 ? "1" : "0"));
        }
        defs.push_back("-DLRX_TR=" + std::to_string(kb_tr));
        defs.push_back("-DLRX_TY=" + std::to_string(kb_ty));
        defs.push_back("-DLRX_THREADS=" + std::to_string(kb_threads));
        if (mode == 8 && kb_arm == 0) {
            defs.push_back("-DLRX_MINB=" + std::to_string(lor_minb));
            defs.push_back("-DLRX_M8_PRUNE=" + std::to_string(m8_prune));
        }
        if (mode == 8 && kb_arm == 1)
            defs.push_back("-DLRX_THREADS2=" + std::to_string(kb_threads3 ? kb_threads3 : kThreads));
        if (mode == 8 && lor_ws > 0) {
            defs.push_back("-DLRX_WA=" + std::to_string(lor_wa));
            defs.push_back("-DLRX_WB=" + std::to_string(lor_wb));
            defs.push_back("-DLRX_TRW=" + std::to_string(lor_trw));
        }
    }
    if (mode == 11) {
        defs.push_back("-DLRX_ARM=" + std::to_string(kplan.arm));
        defs.push_back("-DLRX_TR=" + std::to_string(chi_trc));
        defs.push_back("-DLRX_TY=" + std::to_string(chi_ty));
        defs.push_back("-DLRX_THREADS=" + std::to_string(chi_threads));
        if (kplan.arm == 1) defs.push_back("-DLRX_THREADS2=" + std::to_string(chi_threads2));
        defs.push_back("-DLRX_COMPLETE=" + std::to_string(variant & 1));
        defs.push_back("-DLRX_VTX=" + std::to_string((variant >> 1) & 1));
        defs.push_back("-DLRX_TT=" + std::to_string(chi_tt ? 1 : 0));
        defs.push_back("-DLRX_TP=" + std::to_string(chi_tt));
        defs.push_back("-DLRX_MINB=" + std::to_string(chi_minb));
        defs.push_back("-DLRX_M11F=" + std::to_string(chi_m11f));
        if (chi_m11f || chi_q) defs.push_back("-DLRX_M11Q=" + std::to_string(chi_q ? 1 : 0));
        if (chi_real) defs.push_back("-DLRX_REAL_ACC=1");
        if (kplan.arm == 1 && chi_q) {
            defs.push_back("-DLRX_TRQ=" + std::to_string(chi_trq));
            defs.push_back("-DLRX_THREADS3=" + std::to_string(chi_threads3));
        }
    }
    if (mode == 10) {
        defs.push_back("-DLRX_PB=" + std::to_string(rb));
        defs.push_back("-DLRX_ROWS=" + std::to_string(std::max(1, plane_rows)));
        defs.push_back("-DLRX_STAGE=" + std::string(plane_stage > 0 ? "1" : "0"));
        defs.push_back("-DLRX_THREADS=" + std::to_string(plane_threads));
    }
    namespace ag = lorrax_ffi::async_gather;
    rtc::Program& prog = out->prog;
    prog.src = mode == 10 ? kPlaneSrc : kSrc;
    prog.name = "lrx_kconv_mathdx.cu";
    if (std::string_view(prog.src).find(ag::kHeaderName) != std::string_view::npos)
        prog.headers = {{ag::kHeaderName, ag::kHeaderSrc}};
    if (mode == 7 || mode == 8 || mode == 11 || kbox_rows)
        prog.headers.push_back({kbox::kHeaderName, kbox::kHeaderSrc});
    prog.defs = std::move(defs);
    rtc::mathdx_toolchain(root, cuda_inc, "cufftdx", &prog);
    prog.kernel = "lrx_kconv";
    if (mode == 7 && m7_arm == 1) prog.entries = {"lrx_kconv_mid", "lrx_kconv_pass"};
    if (mode == 7 && m7_arm == 2) prog.entries = {"lrx_kconv_col"};
    if (mode == 8 && kb_arm == 1) prog.entries = {"lrx_kconv_heavy"};
    if (mode == 11 && kplan.arm == 1) {
        prog.entries = {"lrx_kconv_pencil"};
        if (chi_q) prog.entries.push_back("lrx_kconv_qplane");
    }
    out->key_hex = rtc::hex16(rtc::key(prog, &out->missing));
    out->dir = out->missing.empty() ? std::string(cubin_dir) : std::string();
    if (!out->dir.empty()) {
        std::ostringstream name;
        name << out->dir << "/kconv_m" << mode << (mode == 8 && variant ? "w" + std::to_string(variant) : std::string())
             << "_" << nkx << "x" << nky << "x" << nkz << "_ns" << ns
             << (nsr != ns ? "x" + std::to_string(nsr) : std::string()) << (f32 ? "_c64" : "") << "_sm" << cc_major << cc_minor << "_" << out->key_hex << ".cubin";
        out->path = name.str();
    }
    Built& b = out->b;
    b.rb = static_cast<int>(rb);
    b.threads = plane_threads;
    b.smem = static_cast<int>(rb * (row_bytes + (mode == 10 ? plane_stage : m1_extra)));
    if (kbox_rows || mode == 8) {
        b.arm = kb_arm; b.tr = kb_tr; b.rb = kb_tr; b.ty = kb_ty; b.threads = kb_threads;
        b.smem = static_cast<int>(kb_smem); b.threads2 = kb_threads2; b.smem2 = static_cast<int>(kb_smem2);
        b.sms = dp.sms; b.trw = lor_trw; b.threads3 = kb_threads3; b.smem3 = static_cast<int>(kb_smem3);
        out->fn2_is_smem3 = (mode == 8 && kb_arm == 1);
        out->lor_minb = lor_minb;
        if (mode == 8) b.arm_name = kb_arm ? "split" : "single";
        if (mode == 9) b.arm_name = kb_arm ? "split" : (w2 ? "w2" : "single");
    }
    if (mode == 11) {
        b.arm = kplan.arm; b.tr = chi_trc; b.rb = chi_trc; b.ty = chi_ty; b.threads = chi_threads;
        b.smem = static_cast<int>(chi_smem); b.threads2 = chi_grp * chi_ty;
        b.smem2 = static_cast<int>(chi_smem2); b.sms = dp.sms; b.m11f = chi_m11f;
        b.trw = chi_trq; b.threads3 = chi_threads3; b.smem3 = static_cast<int>(chi_smem3);
        if (chi_tt) b.grid_cap = static_cast<long long>(dp.sms) * chi_minb;
        b.arm_name = kplan.arm ? (chi_q ? "split_q" : "split")
                   : chi_tt ? (chi_q ? "tt_q" : "tt")
                   : !chi_m11f ? (chi_q ? "single_q" : "single")
                   : chi_q ? "m11q" : "m11f";
        out->chi_minb = chi_minb; out->chi_carve = chi_carve;
    }
    if (mode == 7) {
        b.tr = m7_tr; b.rb = m7_tr; b.threads = m7_threads; b.smem = static_cast<int>(m7_smem);
        b.arm = m7_arm; b.sms = dp.sms;
        if (m7_arm) b.threads2 = m7_mid;
        if (m7_arm == 1) { b.threads3 = m7_pass; b.smem3 = b.smem; }
        if (m7_arm == 2) b.smem2 = static_cast<int>(m7_col_smem);
        b.m7s = m7_s ? m7_col_bps : 0;
        if (m7_tp || m7_f) b.grid_cap = static_cast<long long>(dp.sms) * m7_blocks;
        b.arm_name = m7_arm == 1 ? "arm1" : m7_arm == 2 ? (m7_s ? "m7s" : "arm2")
                   : m7_tp ? "tt" : m7_f ? "m7f" : "chain";
    }
    if (mode == 10) b.grid_cap = static_cast<long long>(dp.sms) * plane_minb;
    return true;
}

// Background NVRTC disk-cache pre-warming pool: pure CPU compilation via rtc::try_precompile
// (never touches CUDA driver state or g_mu), coordinated across ranks via atomic .lock files,
// with deterministic RAII shutdown so worker threads never outlive static globals.
struct PrewarmTask {
    rtc::Program prog;
    std::string dir, path, key_hex;
};
class PrewarmPool {
  public:
    static PrewarmPool& instance() {
        static PrewarmPool pool;
        return pool;
    }
    void enqueue(PrewarmTask task, bool urgent = false) {
        if (task.path.empty() || task.dir.empty() || rtc::exists(task.path)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || !seen_.insert(task.path).second) return;
        if (workers_.empty()) {
            for (int i = 0; i < 3; ++i) workers_.emplace_back([this] { run(); });
        }
        if (urgent) queue_.push_front(std::move(task));
        else queue_.push_back(std::move(task));
        cv_.notify_one();
    }
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return queue_.empty() && active_ == 0; });
    }
    ~PrewarmPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }
  private:
    void run() {
        while (true) {
            PrewarmTask task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                task = std::move(queue_.front());
                queue_.pop_front();
                ++active_;
            }
            rtc::try_precompile(task.prog, task.dir, task.path, task.key_hex);
            {
                std::lock_guard<std::mutex> lk(mu_);
                --active_;
                if (queue_.empty() && active_ == 0) cv_done_.notify_all();
            }
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, cv_done_;
    std::deque<PrewarmTask> queue_;
    std::unordered_set<std::string> seen_;
    std::vector<std::thread> workers_;
    int active_ = 0;
    bool stop_ = false;
};

static void enqueue_one(const DevProps& dp, int mode, int nkx, int nky, int nkz, int ns, int nsr,
                        int variant, std::string_view mathdx_root, std::string_view cubin_dir,
                        bool urgent = false) {
    Prepared prep;
    if (!prepare_program(dp, mode, nkx, nky, nkz, ns, nsr, false, variant, mathdx_root, cubin_dir, &prep))
        return;
    if (!prep.path.empty() && !rtc::exists(prep.path))
        PrewarmPool::instance().enqueue(PrewarmTask{std::move(prep.prog), std::move(prep.dir),
                                                    std::move(prep.path), std::move(prep.key_hex)},
                                        urgent);
}

// Precompile the sibling GWJAX cubins for (kgrid, ns) in parallel across background threads & peer ranks.
// The immediate trigger mode starts first (unrotated, urgent) so it never queues behind later stages;
// the remaining siblings rotate by PID so 4 ranks claim distinct cubins simultaneously with zero duplicates.
static void enqueue_siblings(const DevProps& dp, int trigger_mode, bool include_trigger,
                             int nkx, int nky, int nkz, int ns,
                             std::string_view mathdx_root, std::string_view cubin_dir) {
    if (cubin_dir.empty() || nkx * nky * nkz <= 2 || ns < 1 || ns > 4) return;
    if (include_trigger && (trigger_mode == 1 || trigger_mode == 6))
        enqueue_one(dp, trigger_mode, nkx, nky, nkz, ns, ns, 0, mathdx_root, cubin_dir, /*urgent=*/true);
    struct Spec { int mode, ns, nsr, variant; };
    std::vector<Spec> specs;
    if (trigger_mode != 6) specs.push_back({6, ns, ns, 0});
    // Mode 11: universal m11q (variant=4) across all ns in {1,2,4} and both single/split arms;
    // GWJAX bank.dispatch.direct always passes a padded window `live` operand (kLiveBit).
    const int v11 = 4 | kLiveBit;
    specs.push_back({11, ns, ns, v11});
    // Mode 7 fused with Mode 9 scalar W unfold (kM7WBit; m7f kKfBit when ns<=2 and single-arm fits).
    const long long rs7 = (static_cast<long long>(nkx) * nky * (nkz | 1) | 1) * 16;
    const int grp7 = ns * ns + 1;
    const bool m7_single = grp7 * rs7 <= dp.smem_optin;
    specs.push_back({7, ns, ns, kM7WBit | ((ns <= 2 && m7_single) ? kKfBit : 0)});
    if (specs.empty()) return;
    const size_t rot = static_cast<size_t>(getpid()) % specs.size();
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[(i + rot) % specs.size()];
        enqueue_one(dp, s.mode, nkx, nky, nkz, s.ns, s.nsr, s.variant, mathdx_root, cubin_dir);
    }
}

// nsr: the right endpoint width of mode 9 (0 = ns, every other mode).
static ffi::Error build(int mode, int nkx, int nky, int nkz, int ns, bool f32,
                        std::string_view mathdx_root, std::string_view cubin_dir, const Built** out,
                        int nsr = 0, int variant = 0) {
    if (nsr == 0) nsr = ns;
    const DriverApi& api = driver_api();
    if (!api.ok) return fail("driver-api resolve", api.err);
    CUcontext ctx = nullptr;
    CUresult cr = api.CtxGetCurrent(&ctx);
    if (cr != CUDA_SUCCESS || ctx == nullptr) {
        LRX_CUDA_CHECK(cudaFree(nullptr), "context bind (cudaFree(0))");
        cr = api.CtxGetCurrent(&ctx);
        if (cr != CUDA_SUCCESS || ctx == nullptr) return fail("cuCtxGetCurrent", err_string(cr));
    }
    const Key key{ctx, mode, nkx, nky, nkz, ns, nsr, f32 ? 1 : 0, variant};
    std::lock_guard<std::mutex> lock(g_mu);
    if (auto it = g_cache.find(key); it != g_cache.end()) { *out = &it->second; return ffi::Error::Success(); }
    if (auto it = g_fail.find(key); it != g_fail.end()) return fail("kernel build (cached failure)", it->second);
    auto sticky = [&](const char* where, const std::string& why,
                      ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
        g_fail.emplace(key, std::string(where) + " -- " + why);
        return fail(where, why, code);
    };

    int dev = 0;
    LRX_CUDA_CHECK(cudaGetDevice(&dev), "cudaGetDevice");
    DevProps dp{};
    std::string dp_why;
    if (!get_dev_props(dev, &dp, &dp_why)) return fail("device attributes", dp_why);
    Prepared prep;
    if (!prepare_program(dp, mode, nkx, nky, nkz, ns, nsr, f32, variant, mathdx_root, cubin_dir, &prep))
        return sticky(prep.err_where, prep.err_why, prep.err_code);
    if (!prep.missing.empty() && !cubin_dir.empty() && (mklpin::announce_here() || log_enabled()))
        std::fprintf(stderr, "[kconv_mathdx] disk cubin cache OFF for this build: empty version header(s) %s "
                     "would drop out of the key\n", prep.missing.c_str());
    // On a cold miss of an early GWJAX pair kernel (mode 1 or 6), kick off parallel background
    // compilation of the remaining sibling cubins BEFORE entering rtc::build's lockfile wait so peer
    // ranks compile distinct siblings concurrently instead of sleeping idle on our lock.
    if (!prep.path.empty() && !rtc::exists(prep.path) && (mode == 1 || mode == 6))
        enqueue_siblings(dp, mode, false, nkx, nky, nkz, ns, mathdx_root, cubin_dir);

    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prep.prog, prep.dir, prep.path, prep.key_hex, &img, &where, &err))
        return sticky(where.c_str(), err);
    Built b = prep.b;
    b.fn = img.fn;
    if (!img.fns.empty()) b.fn2 = img.fns[0];
    if (img.fns.size() > 1) b.fn3 = img.fns[1];
    b.compile_ms = img.ms;
    auto set_smem = [&](CUfunction fn, int dyn) -> ffi::Error {
        if (!fn || (dyn <= 0 && mode != 10)) return ffi::Error::Success();
        int stat_smem = 0;
        CUresult gr = api.FuncGetAttribute(&stat_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
        if (gr != CUDA_SUCCESS) return sticky("cuFuncGetAttribute", err_string(gr));
        const long long total = static_cast<long long>(dyn) + stat_smem;
        if (total > dp.smem_optin) {
            std::ostringstream os;
            os << (mode == 10 ? "GATE mathdx-plane-residency" : "GATE mathdx-kconv-residency")
               << ": got " << dyn << " B dynamic + " << stat_smem << " B static = " << total
               << " B shared memory; want <= " << dp.smem_optin << " B of opt-in shared memory on this device";
            return sticky("residency", os.str(), ffi::ErrorCode::kInvalidArgument);
        }
        if (total > 49152 || mode == 10) {
            CUresult sr = api.FuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn);
            if (sr != CUDA_SUCCESS && mode == 10) {
                std::ostringstream os;
                os << "GATE mathdx-plane-residency: got plane (" << nkx << "," << nky << "), " << dyn
                   << " B of dynamic shared memory (+ " << stat_smem << " B static) that this device refused ("
                   << err_string(sr) << "); want <= " << dp.smem_optin << " B in all; fix: "
                      "ffi.fft.make_plane_fft_gather routes such a plane to the XLA route at plan build";
                return sticky("cuFuncSetAttribute", os.str(), ffi::ErrorCode::kInvalidArgument);
            }
            if (sr != CUDA_SUCCESS) return sticky("cuFuncSetAttribute", err_string(sr));
        }
        return ffi::Error::Success();
    };
    if (auto se = set_smem(b.fn, b.smem); !se.success()) return se;
    if (b.fn2) {
        if (auto se = set_smem(b.fn2, prep.fn2_is_smem3 ? b.smem3 : b.smem2); !se.success()) return se;
    }
    if (b.fn3) {
        if (auto se = set_smem(b.fn3, b.smem3); !se.success()) return se;
    }
    if ((mode == 11 && prep.chi_minb > 1) || mode == 7 || (mode == 1 && prep.m1_carve > 0) ||
        (mode == 8 && ((b.arm == 0 && prep.lor_minb > 1) || b.smem > 49152))) {
        const int carve = mode == 11 && b.arm == 1 ? prep.chi_carve : 100;
        cr = api.FuncSetAttribute(b.fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carve);
        for (CUfunction f : {b.smem2 > 0 ? b.fn2 : nullptr, b.fn3})
            if (cr == CUDA_SUCCESS && f && mode == 7)
                cr = api.FuncSetAttribute(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
        if (cr == CUDA_SUCCESS && mode == 8 && b.arm == 1 && b.fn2 && b.smem3 > 49152)
            cr = api.FuncSetAttribute(b.fn2, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
        if (cr == CUDA_SUCCESS && mode == 11 && b.arm == 1 && b.fn3 && b.smem3 > 49152)
            cr = api.FuncSetAttribute(b.fn3, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
        if (cr != CUDA_SUCCESS) return sticky("cuFuncSetAttribute(carveout)", err_string(cr));
    }
    if (mklpin::announce_here() || log_enabled()) {
        std::fprintf(stderr, "[kconv_mathdx] %s mode=%d%s kgrid=(%d,%d,%d) ns=%d variant=%d arm=%s sm_%d%d in %.1f ms "
                     "(rows/block=%d, smem=%d B, cubin %s)\n",
                     img.from_disk ? "disk-cache hit" : (img.rebuilt_bad ? "NVRTC rebuilt (cached image refused)" : "NVRTC built"),
                     mode, f32 ? " c64" : "", nkx, nky, nkz, ns, prep.variant_clean,
                     *b.arm_name ? b.arm_name : "-", dp.cc_major, dp.cc_minor, img.ms, b.rb, b.smem,
                     prep.path.empty() ? "not cached (no cubin_dir)"
                                       : (img.from_disk ? prep.path.c_str() : (img.stored ? "stored" : "store FAILED")));
    }
    *out = &(g_cache[key] = b);
    return ffi::Error::Success();
}

static bool has_shape(const ffi::AnyBuffer& x, ffi::DataType t, std::initializer_list<int64_t> dims) {
    auto d = x.dimensions();
    return x.element_type() == t && d.size() == dims.size() && std::equal(d.begin(), d.end(), dims.begin());
}

static bool pack_attrs(ffi::Span<const int64_t> perm, ffi::Span<const int64_t> phase, int64_t ns,
                       const char* side, unsigned long long* pp, unsigned long long* hp, std::string* why) {
    if (perm.size() != static_cast<size_t>(ns) || phase.size() != static_cast<size_t>(ns)) {
        *why = std::string(side) + " perm/phase lengths != ns"; return false;
    }
    unsigned seen = 0; *pp = 0; *hp = 0;
    for (int64_t i = 0; i < ns; ++i) {
        if (perm[i] < 0 || perm[i] >= ns || phase[i] < 0 || phase[i] > 3 || (seen & (1u << perm[i]))) {
            *why = std::string(side) + " perm must be a permutation of [0,ns) and phase codes in [0,3]";
            return false;
        }
        seen |= 1u << perm[i];
        *pp |= static_cast<unsigned long long>(perm[i]) << (4 * i);
        *hp |= static_cast<unsigned long long>(phase[i]) << (2 * i);
    }
    return true;
}

static bool pack_vertices(ffi::Span<const int64_t> perm, ffi::Span<const int64_t> phase, int64_t count,
                          int64_t ns, const char* side, unsigned long long* pp, unsigned long long* hp,
                          std::string* why) {
    if (perm.size() != static_cast<size_t>(count * ns) || phase.size() != static_cast<size_t>(count * ns)) {
        *why = std::string(side) + " perm/phase lengths != (vertices * ns)"; return false;
    }
    for (int64_t i = 0; i < count; ++i) {
        unsigned long long p1 = 0, h1 = 0;
        if (!pack_attrs(ffi::Span<const int64_t>(perm.begin() + i * ns, ns),
                        ffi::Span<const int64_t>(phase.begin() + i * ns, ns), ns, side, &p1, &h1, why))
            return false;
        *pp |= p1 << (16 * i);
        *hp |= h1 << (8 * i);
    }
    return true;
}

static ffi::Error Launch(cudaStream_t stream, int mode, ffi::AnyBuffer A, ffi::AnyBuffer B,
                         ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz,
                         double scale, ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
                         ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r,
                         std::string_view mathdx_root, std::string_view cubin_dir,
                         const ParentTables* parent, PlaneTab* plane = nullptr,
                         const ffi::AnyBuffer* q_sel = nullptr, bool close_conj = false,
                         bool equal_windows = false) {
    if (A.element_type() != ffi::DataType::C128 || B.element_type() != ffi::DataType::C128 ||
        U->element_type() != ffi::DataType::C128)
        return fail("contract", "complex128 only", ffi::ErrorCode::kInvalidArgument);
    if (q_sel && (q_sel->element_type() != ffi::DataType::S32 || q_sel->dimensions().size() != 1))
        return fail("contract", "q_sel must be rank-1 int32", ffi::ErrorCode::kInvalidArgument);
    const bool use_qsel = (q_sel != nullptr && q_sel->element_count() > 0);
    auto ad = A.dimensions(), bd = B.dimensions(), ud = U->dimensions();
    int64_t ns = 0, rows = 0, n_vtx = 1;
    const int64_t nk = nkx * nky * nkz;
    const int64_t n_q_out = use_qsel ? static_cast<int64_t>(q_sel->element_count()) : nk;
    bool shape_ok = nkx >= 1 && nky >= 1 && nkz >= 1;
    if (plane) {                                      // D (nk,g,ns,c or 2c,ns,p), F (nk,g,p), U ([nv,]nq,c,g*p)
        shape_ok = shape_ok && ad.size() == 6 && bd.size() == 3 &&
                   (ud.size() == 3 || ud.size() == 4) &&
                   ad[0] == nk && ad[4] == ad[2] && bd[0] == nk &&
                   bd[1] == ad[1] && bd[2] == ad[5];
        if (shape_ok) {
            ns = ad[2];
            const size_t uo = ud.size() == 4 ? 1 : 0;
            n_vtx = ud.size() == 4 ? ud[0] : 1;
            const int64_t uc = ud[uo + 1];
            const bool eq_by_shape = (ad[3] == uc);
            const bool pair_by_shape = (ad[3] == 2 * uc);
            shape_ok = (eq_by_shape || pair_by_shape) && ud[uo] == n_q_out && ud[uo + 2] == ad[1] * ad[5];
            if (shape_ok) {
                equal_windows = eq_by_shape;
                plane->g = ad[1]; plane->c = uc; plane->p = ad[5];
                plane->phase = static_cast<const double*>(B.untyped_data());
                rows = plane->c * plane->g * plane->p;
            }
        }
    } else {
        const size_t rank = parent ? 5 : 7;
        const size_t base_urank = parent ? 3 : 5;
        if (ad.size() != rank || bd.size() != rank ||
            !(ud.size() == base_urank || (parent && ud.size() == base_urank + 1)))
            return fail("contract", "operand ranks", ffi::ErrorCode::kInvalidArgument);
        for (size_t i = 0; i < rank; ++i)
            if (ad[i] != bd[i]) return fail("contract", "A/B shapes differ", ffi::ErrorCode::kInvalidArgument);
        ns = ad[parent ? 1 : 3];
        const int64_t d0 = ad[parent ? 2 : 4], d1 = ad[parent ? 4 : 5];
        rows = d0 * d1;
        if (parent) {
            const size_t uo = ud.size() == 4 ? 1 : 0;
            n_vtx = ud.size() == 4 ? ud[0] : 1;
            shape_ok = shape_ok && ad[3] == ns && ud[uo] == n_q_out && ud[uo + 1] == d0 && ud[uo + 2] == d1;
        } else {
            shape_ok = shape_ok && !use_qsel && !close_conj && !equal_windows &&
                       ad[0] == nkx && ad[1] == nky && ad[2] == nkz && ad[6] == ns &&
                       ud[0] == nkx && ud[1] == nky && ud[2] == nkz && ud[3] == d0 && ud[4] == d1;
        }
    }
    if (!shape_ok || ns < 1 || ns > 4 || n_vtx < 1 || n_vtx > 4)
        return fail("contract", "shape/attribute mismatch", ffi::ErrorCode::kInvalidArgument);
    if (nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis <= " << kAxisMax << " (the fp64 cuFFTDx thread-FFT limit)";
        return fail("axis cap", os.str(), ffi::ErrorCode::kInvalidArgument);
    }
    unsigned long long pl = 0, hl = 0, pr = 0, hr = 0; std::string why;
    if (!pack_vertices(perm_l, phase_l, n_vtx, ns, "left", &pl, &hl, &why) ||
        !pack_vertices(perm_r, phase_r, n_vtx, ns, "right", &pr, &hr, &why))
        return fail("vertex attributes", why, ffi::ErrorCode::kInvalidArgument);
    if (rows == 0) return ffi::Error::Success();
    const int variant = (close_conj ? 1 : 0) | (equal_windows ? 2 : 0) |
                        (static_cast<int>(n_vtx - 1) << 2) | (use_qsel ? 16 : 0);
    const Built* k = nullptr;
    ffi::Error e = build(mode, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                         static_cast<int>(ns), false, mathdx_root, cubin_dir, &k, 0, variant);
    if (!e.success()) return e;
    const auto* ap = static_cast<const double*>(A.untyped_data());
    const auto* bp = static_cast<const double*>(B.untyped_data());
    auto* up = static_cast<double*>(U->untyped_data());
    long long rr = rows; double sc = scale;
    ParentTables none{};
    ParentTables tab = parent ? *parent : none;
    PlaneTab flat{};
    PlaneTab pt = plane ? *plane : flat;
    pt.qsel = use_qsel ? static_cast<const int*>(q_sel->untyped_data()) : nullptr;
    pt.n_q = static_cast<int>(n_q_out);
    pt.flags = (close_conj ? 1 : 0) | (equal_windows ? 2 : 0);
    pt.n_vtx = static_cast<int>(n_vtx);
    void* args[] = {(void*)&ap, (void*)&bp, (void*)&up, &rr, &sc, &pl, &hl, &pr, &hr, &tab, &pt};
    const long long blocks = (rows + k->rb - 1) / k->rb;
    if (blocks > 2147483647LL) return fail("launch", "grid.x overflow", ffi::ErrorCode::kInvalidArgument);
    CUresult cr = driver_api().LaunchKernel(k->fn, static_cast<unsigned>(blocks), 1, 1, kThreads, 1, 1,
                                            static_cast<unsigned>(k->smem),
                                            reinterpret_cast<CUstream>(stream), args, nullptr);
    if (cr != CUDA_SUCCESS) return fail("cuLaunchKernel", err_string(cr));
    return ffi::Error::Success();
}

static ffi::Error PairDispatch(cudaStream_t stream, ffi::AnyBuffer A, ffi::AnyBuffer B,
                               ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz,
                               double scale, ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
                               ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r,
                               std::string_view mathdx_root, std::string_view cubin_dir) {
    return Launch(stream, 0, A, B, U, nkx, nky, nkz, scale, perm_l, phase_l, perm_r, phase_r,
                  mathdx_root, cubin_dir, nullptr);
}

static ffi::Error ParentDispatch(
    cudaStream_t stream, ffi::AnyBuffer A, ffi::AnyBuffer B, ffi::AnyBuffer irr, ffi::AnyBuffer sym,
    ffi::AnyBuffer left, ffi::AnyBuffer right, ffi::AnyBuffer L, ffi::AnyBuffer R, ffi::AnyBuffer q,
    ffi::AnyBuffer trs, ffi::AnyBuffer coef_l, ffi::AnyBuffer coef_r, ffi::RemainingArgs rest,
    ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz, double scale,
    int64_t centroid_major, ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
    ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r, std::string_view mathdx_root,
    std::string_view cubin_dir) {
    const auto ad = A.dimensions();
    if (ad.size() != 5) return fail("parent contract", "D must have rank 5", ffi::ErrorCode::kInvalidArgument);
    const int64_t nk = nkx * nky * nkz, ns = ad[1], mu = ad[2], nu = ad[4];
    auto ld = left.dimensions();
    const int64_t ops = ld.size() == 2 ? ld[0] : 0;
    const int64_t cm = centroid_major & 1;
    const bool close_conj = (centroid_major & 2) != 0;
    const bool equal_windows = (centroid_major & 4) != 0;
    if ((centroid_major < 0 || centroid_major > 7) || mu < 1 || nu < 1 || ops < 1 ||
        rest.size() > 1 ||
        !has_shape(irr, ffi::DataType::S32, {nk}) || !has_shape(sym, ffi::DataType::S32, {nk}) ||
        !has_shape(trs, ffi::DataType::S32, {nk}) || !has_shape(left, ffi::DataType::S32, {ops, mu}) ||
        !has_shape(right, ffi::DataType::S32, {ops, nu}) || !has_shape(L, ffi::DataType::F64, {ops, mu, 3}) ||
        !has_shape(R, ffi::DataType::F64, {ops, nu, 3}) || !has_shape(q, ffi::DataType::F64, {ad[0], 3}) ||
        !has_shape(coef_l, ffi::DataType::C128, {nk, ns * ns, ns * ns}) ||
        !has_shape(coef_r, ffi::DataType::C128, {nk, ns * ns, ns * ns}))
        return fail("parent tables", "typed table shape/dtype mismatch", ffi::ErrorCode::kInvalidArgument);
    std::optional<ffi::AnyBuffer> q_sel_buf;
    if (rest.size() == 1) {
        auto qb = rest.get<ffi::AnyBuffer>(0);
        if (!qb.has_value()) return qb.error();
        q_sel_buf = *qb;
    }
    ParentTables t{static_cast<const int*>(irr.untyped_data()), static_cast<const int*>(sym.untyped_data()),
                   static_cast<const int*>(left.untyped_data()), static_cast<const int*>(right.untyped_data()),
                   static_cast<const int*>(trs.untyped_data()), static_cast<const double*>(L.untyped_data()),
                   static_cast<const double*>(R.untyped_data()), static_cast<const double*>(q.untyped_data()),
                   static_cast<const double*>(coef_l.untyped_data()),
                   static_cast<const double*>(coef_r.untyped_data()),
                   static_cast<int>(mu), static_cast<int>(nu), static_cast<int>(cm)};
    return Launch(stream, 1, A, B, U, nkx, nky, nkz, scale, perm_l, phase_l, perm_r, phase_r,
                  mathdx_root, cubin_dir, &t, nullptr, q_sel_buf ? &*q_sel_buf : nullptr,
                  close_conj, equal_windows);
}

// Mode 6: D (nk, g, ns, c or 2c, ns, p) as the route-G D-plane transform left it,
// F (nk, g, p) its Bloch phase; optional [q_sel[, close_conj_sentinel]]; U ([nv,] n_q, c, g*p).
static ffi::Error PlaneDispatch(cudaStream_t stream, ffi::AnyBuffer D, ffi::AnyBuffer F,
                                ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> U,
                                int64_t nkx, int64_t nky, int64_t nkz, double scale,
                                ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
                                ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r,
                                std::string_view mathdx_root, std::string_view cubin_dir) {
    if (rest.size() > 2)
        return fail("plane contract", "expected at most 2 optional buffers (q_sel, close_conj)",
                    ffi::ErrorCode::kInvalidArgument);
    std::optional<ffi::AnyBuffer> q_sel_buf;
    bool close_conj = false;
    if (rest.size() >= 1) {
        auto qb = rest.get<ffi::AnyBuffer>(0);
        if (!qb.has_value()) return qb.error();
        q_sel_buf = *qb;
    }
    if (rest.size() == 2) {
        auto cb = rest.get<ffi::AnyBuffer>(1);
        if (!cb.has_value()) return cb.error();
        close_conj = (cb->element_count() > 0);
    }
    PlaneTab plane{};
    return Launch(stream, 6, D, F, U, nkx, nky, nkz, scale, perm_l, phase_l, perm_r, phase_r,
                  mathdx_root, cubin_dir, nullptr, &plane,
                  q_sel_buf ? &*q_sel_buf : nullptr, close_conj, false);
}

// Modes 2-5 (the k-box stage).  `mode` fixes the layout; shapes are checked
// against it here, geometry derived from the operand dimensions.
static ffi::Error LaunchRows(cudaStream_t stream, int mode, ffi::AnyBuffer X, const ffi::AnyBuffer* K,
                             ffi::Result<ffi::AnyBuffer> Y, int64_t nkx, int64_t nky, int64_t nkz,
                             double scale, int64_t forward, int64_t out_layout,
                             std::string_view mathdx_root, std::string_view cubin_dir) {
    const char* what[] = {"", "", "klead conv", "klead fft", "kminor conv", "kminor fft"};
    auto bad = [&](const std::string& why) {
        return fail(what[mode], why, ffi::ErrorCode::kInvalidArgument);
    };
    const ffi::DataType dt = X.element_type();
    if ((dt != ffi::DataType::C128 && dt != ffi::DataType::C64) || Y->element_type() != dt ||
        (K && K->element_type() != dt))
        return bad("operands must all be complex128 or all complex64");
    const bool f32 = dt == ffi::DataType::C64;
    if (nkx < 1 || nky < 1 || nkz < 1) return bad("k-grid axes must be >= 1");
    if (nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis <= " << kAxisMax << " (the fp64 cuFFTDx thread-FFT limit)";
        return bad(os.str());
    }
    const int64_t nk = nkx * nky * nkz;
    auto xd = X.dimensions(), yd = Y->dimensions();
    RowGeo g{};
    g.scale = scale; g.forward = forward ? 1 : 0; g.out_layout = static_cast<int>(out_layout);
    auto same = [](auto a, auto b) { return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin()); };
    if (mode == 2) {                                   // T (nk,a,mx,b,my), V (nk,mx,my)
        auto kd = K->dimensions();
        if (xd.size() != 5 || kd.size() != 3 || !same(xd, yd) || xd[0] != nk || kd[0] != nk ||
            kd[1] != xd[2] || kd[2] != xd[4])
            return bad("want T=U (nk,a,mx,b,my) and V (nk,mx,my) with nk = nkx*nky*nkz");
        g.rows = xd[1] * xd[2] * xd[3] * xd[4];
        g.m0 = xd[4]; g.m1 = xd[3] * xd[4]; g.m2 = xd[2];
    } else if (mode == 4) {                            // X (d0..d4,nk), K (d1,d2,nk)
        auto kd = K->dimensions();
        if (xd.size() != 6 || kd.size() != 3 || xd[5] != nk || kd[0] != xd[1] || kd[1] != xd[2] ||
            kd[2] != nk || (out_layout != 0 && out_layout != 1))
            return bad("want X (d0,d1,d2,d3,d4,nk), K (d1,d2,nk), out_layout 0|1");
        const int64_t want1[6] = {xd[0], nk, xd[3], xd[1], xd[4], xd[2]};
        if (yd.size() != 6 || !(out_layout == 0 ? same(xd, yd) : std::equal(yd.begin(), yd.end(), want1)))
            return bad("output shape does not match out_layout");
        g.rows = xd[0] * xd[1] * xd[2] * xd[3] * xd[4];
        g.m0 = xd[1] * xd[2]; g.m1 = xd[3] * xd[4];
        g.d1 = xd[1]; g.d2 = xd[2]; g.d3 = xd[3]; g.d4 = xd[4];
    } else {                                           // 3: (nk, rows)   5: (rows, nk)
        if (xd.size() != 2 || !same(xd, yd) || xd[mode == 3 ? 0 : 1] != nk)
            return bad(mode == 3 ? "want X=Y (nk, rows)" : "want X=Y (rows, nk)");
        g.rows = xd[mode == 3 ? 1 : 0];
    }
    if (g.rows == 0) return ffi::Error::Success();
    const Built* k = nullptr;
    ffi::Error e = build(mode, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz), 1,
                         f32, mathdx_root, cubin_dir, &k);
    if (!e.success()) return e;
    const void* xp = X.untyped_data();
    const void* kp = K ? K->untyped_data() : nullptr;
    void* yp = Y->untyped_data();
    // The k-box stage: the single arm, or modes 2/3's split passes.
    auto launch = [&](int phase, long long blocks, int threads, int smem) -> ffi::Error {
        blocks = std::max(1LL, std::min(blocks, 2147483647LL));
        void* args[] = {(void*)&xp, (void*)&kp, (void*)&yp, (void*)&g, (void*)&phase};
        CUresult cr = driver_api().LaunchKernel(k->fn, static_cast<unsigned>(blocks), 1, 1, threads, 1, 1,
                                                static_cast<unsigned>(smem),
                                                reinterpret_cast<CUstream>(stream), args, nullptr);
        if (cr != CUDA_SUCCESS) return fail("cuLaunchKernel", err_string(cr));
        return ffi::Error::Success();
    };
    if (k->arm == 0) {                             // one block per tile; mode 2 tiles each a slab
        const long long seg = mode == 2 ? g.m2 * g.m1 : g.rows;
        return launch(0, (g.rows / seg) * ((seg + k->tr - 1) / k->tr), k->threads, k->smem);
    }
    const long long cap = static_cast<long long>(k->sms) * 8;
    const long long plane = nkx * ((g.rows + k->tr - 1) / k->tr);
    const long long pencil = (nky * nkz * g.rows + kThreads - 1) / kThreads;
    const int phases = mode == 2 ? 3 : 2;          // conv: z,y inv | x inv.V.fwd | z,y fwd.s ; fft: z,y | x.s
    for (int ph = 0; ph < phases; ++ph) {
        const bool is_plane = ph % 2 == 0;
        if (auto e = launch(ph, std::min(is_plane ? plane : pencil, cap), kThreads, is_plane ? k->smem : 0);
            !e.success())
            return e;
    }
    return ffi::Error::Success();
}

// Mode 7 optional fused scalar W parent tables (mode 9 -> mode 7 fusion).
struct M7WParent {
    ffi::AnyBuffer Wp, Wt, row, trs, lsrc, rsrc, mph, nph, spin_l, spin_r;
    int64_t conj_trs;
};

// Mode 7: the Sigma k-leading convolution read from the raw-parent Green tiles
// through the typed-unfold tables; U ([B,] n_out, ns, mx, ns, my) spin-major, full-k
// row k stored at kout[k] (-1 = not stored).  kout == nullptr is the previous
// target's contract (every k at its own row, n_out = nk), kept so an older
// source tree still runs on this library.  bx > 0 stores the x block of rows
// r in [0, xn*bx), left centroid (r / bx)*xs + x0 + r % bx (x >= mx a zero
// padding row), U ([B,] n_out, ns, xn*bx, ns, my): the pass reads only those pairs'
// sources, so a caller that bounds the output tile by x blocks reads the Green
// and W once in all (output spin blocks re-read them per block).
// When W != nullptr (LRX_M7W), scalar W is unfolded & inverse-FFT'd directly inside
// Mode 7 without materializing W_R to HBM; multi-bracket rank-4 Gp/Gt (B, np, ml, nl)
// share W_R across all B brackets in registers/SMEM/chunk scratch.
static ffi::Error KleadUnfoldImpl(
    cudaStream_t stream, ffi::ScratchAllocator& scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    const ffi::AnyBuffer* kout, ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx,
    int64_t nky, int64_t nkz, double scale, std::string_view mathdx_root, std::string_view cubin_dir,
    int64_t conj_src = 0, int64_t spin_block = 0, int64_t a0 = 0, int64_t b0 = 0, int64_t x0 = 0,
    int64_t bx = 0, int64_t xs = 0, int64_t xn = 0, const ffi::AnyBuffer* live = nullptr,
    const ffi::AnyBuffer* lkf = nullptr, const ffi::AnyBuffer* rkf = nullptr,
    const M7WParent* W = nullptr) {
    auto bad = [](const std::string& why) {
        return fail("klead unfold conv", why, ffi::ErrorCode::kInvalidArgument);
    };
    if (live && (live->element_type() != ffi::DataType::S32 || live->element_count() != 2))
        return bad("want live s32 [2]: the window rows [lo, hi) of a padded pass");
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis in [1, " << kAxisMax << "] (the fp64 cuFFTDx thread-FFT limit)";
        return bad(os.str());
    }
    const int64_t nk = nkx * nky * nkz;
    const auto gd = Gp.dimensions(), sd = spin.dimensions(), ud = U->dimensions();
    if ((gd.size() != 3 && gd.size() != 4) || sd.size() != 3)
        return bad("want Gp ([B,] n_parent, ml, nl) and spin (nk, ns, ns)");
    const bool multi_br = (gd.size() == 4);
    const int64_t n_br = multi_br ? gd[0] : 1;
    const size_t go = multi_br ? 1 : 0;
    const int64_t np = gd[go], ml = gd[go + 1], nl = gd[go + 2], ns = sd[1];
    const int64_t mx = ns > 0 ? ml / ns : 0, my = ns > 0 ? nl / ns : 0;
    const int64_t nx = (ns > 0 && bx > 0) ? xn * bx : mx;   // stored x rows
    const auto C = ffi::DataType::C128, I = ffi::DataType::S32;
    const int64_t d = spin_block ? spin_block : ns;
    const bool g_ok = multi_br
        ? (has_shape(Gp, C, {n_br, np, ml, nl}) && has_shape(Gt, C, {n_br, np, ml, nl}))
        : (has_shape(Gp, C, {np, ml, nl}) && has_shape(Gt, C, {np, ml, nl}));
    const size_t uo = multi_br ? 1 : 0;
    const bool u_ok = U->element_type() == C && ud.size() == (multi_br ? 6 : 5) &&
                      (!multi_br || ud[0] == n_br) && ud[uo] >= 1 &&
                      (kout != nullptr || ud[uo] == nk) &&
                      ud[uo + 1] == d && ud[uo + 2] == nx && ud[uo + 3] == d && ud[uo + 4] == my;
    const bool v_ok = W != nullptr ? true : has_shape(V, C, {nk, mx, my});
    if ((ns != 1 && ns != 2 && ns != 4) || ml % ns || nl % ns || np < 1 || n_br < 1 || !g_ok ||
        !has_shape(row, I, {nk}) || !has_shape(trs, I, {nk}) ||
        !has_shape(lsrc, I, {nk, ml}) || !has_shape(rsrc, I, {nk, nl}) ||
        !has_shape(mph, C, {nk, ml}) || !has_shape(nph, C, {nk, nl}) ||
        !has_shape(spin, C, {nk, ns, ns}) || !v_ok ||
        (kout != nullptr && !has_shape(*kout, I, {nk})) || !u_ok)
        return bad("want c128 Gp=Gt ([B,]np,ml,nl); s32 row,trs,kout (nk), lsrc (nk,ml), rsrc (nk,nl); c128 "
                   "mph (nk,ml), nph (nk,nl), spin (nk,ns,ns), V (nk,ml/ns,nl/ns) or W parent; U "
                   "([B,]n_out,ns,ml/ns or xn*bx,ns,nl/ns), n_out = nk without kout");
    if (W != nullptr) {
        const auto wd = W->Wp.dimensions();
        if (wd.size() != 3 || wd[0] < 1 || (W->conj_trs < 0 || W->conj_trs > 2) ||
            !has_shape(W->Wp, C, {wd[0], mx, my}) || !has_shape(W->Wt, C, {wd[0], mx, my}) ||
            !has_shape(W->row, I, {nk}) || !has_shape(W->trs, I, {nk}) ||
            !has_shape(W->lsrc, I, {nk, mx}) || !has_shape(W->rsrc, I, {nk, my}) ||
            !has_shape(W->mph, C, {nk, mx}) || !has_shape(W->nph, C, {nk, my}) ||
            !has_shape(W->spin_l, C, {nk, 1, 1}) || !has_shape(W->spin_r, C, {nk, 1, 1}))
            return bad("want c128 Wp=Wt (nq_w,mx,my); s32 wrow,wtrs (nk), wlsrc (nk,mx), wrsrc (nk,my); "
                       "c128 wmph (nk,mx), wnph (nk,my), wspin_l=wspin_r (nk,1,1); w_conj_trs in [0,2]");
    }
    // The output spin block: rows [a0, a0 + d) x [b0, b0 + d) of the spin group (d = ns: all).
    if (d < 1 || ns % d || a0 < 0 || b0 < 0 || a0 % d || b0 % d || a0 >= ns || b0 >= ns)
        return bad("want spin_block d dividing ns and block origins a0, b0 in [0, ns), multiples of d");
    // The x block stores the whole spin group (a spin block and an x block do not combine); its
    // pieces [x0, x0 + bx) at stride xs do not overlap and start inside the tile.
    if (bx < 0 || (bx > 0 && (d != ns || xn < 1 || x0 < 0 || xs < x0 + bx || x0 >= mx)))
        return bad("want the x block 0 <= x0 < ml/ns, bx >= 1, x0 + bx <= xs, xn >= 1, whole spin group");
    if (lkf && !(has_shape(*lkf, I, {mx, nk, ns}) && rkf && has_shape(*rkf, I, {my, nk, ns})))
        return bad("want s32 lkf (ml/ns, nk, ns) and rkf (nl/ns, nk, ns): lsrc / rsrc k-fastest");
    const int64_t n_out = ud[uo];
    const int64_t pairs = nx * my;
    if (pairs == 0) return ffi::Error::Success();
    const bool m7_w = (W != nullptr);
    const Built* k = nullptr;
    ffi::Error e = build(7, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                         static_cast<int>(ns), false, mathdx_root, cubin_dir, &k, 0,
                         (d == ns ? 0 : static_cast<int>(d)) | (live ? kLiveBit : 0) |
                         (lkf ? kKfBit : 0) | (m7_w ? kM7WBit : 0));
    if (!e.success()) return e;
    if (k->arm == 0 && (ml >= (1LL << 31) || nl >= (1LL << 31) || nx >= (1LL << 31)))
        return bad("single-arm unfold indexes local centroids in 32 bits; want ml, nl and stored x rows below 2^31");
    if (k->m7s && (ml * nl >= (1LL << 31) || nk * std::max(ml, nl) >= (1LL << 31)))
        return bad("the split arm's gather indexes a parent tile and the (nk, m) tables in 32 bits; want "
                   "ml * nl and nk * max(ml, nl) below 2^31");
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin.untyped_data()), ml, nl,
                kout ? static_cast<const int*>(kout->untyped_data()) : nullptr, (conj_src & 1) ? 2 : 0, nullptr,
                static_cast<int>(a0), static_cast<int>(b0), static_cast<long long>(x0),
                static_cast<long long>(bx), static_cast<long long>(xs), static_cast<long long>(xn),
                lkf ? static_cast<const int*>(lkf->untyped_data()) : nullptr,
                rkf ? static_cast<const int*>(rkf->untyped_data()) : nullptr};
    M7Extra ex{};
    ex.g_stride = np * ml * nl;
    ex.u_stride = n_out * d * nx * d * my;
    ex.n_br = static_cast<int>(n_br);
    if (m7_w) {
        ex.wp = W->Wp.untyped_data();
        ex.wt = W->Wt.untyped_data();
        ex.tw = UnfoldTab{
            static_cast<const int*>(W->row.untyped_data()), static_cast<const int*>(W->trs.untyped_data()),
            static_cast<const int*>(W->lsrc.untyped_data()), static_cast<const int*>(W->rsrc.untyped_data()),
            static_cast<const double*>(W->mph.untyped_data()), static_cast<const double*>(W->nph.untyped_data()),
            static_cast<const double*>(W->spin_l.untyped_data()), mx, my, nullptr,
            static_cast<int>(W->conj_trs), static_cast<const double*>(W->spin_r.untyped_data()), 0, 0};
    }
    const void* gpp = Gp.untyped_data();
    const void* gtp = Gt.untyped_data();
    const void* vp = m7_w ? nullptr : V.untyped_data();
    void* up = U->untyped_data();
    double sc = scale;
    void* yb = nullptr;
    long long p0 = 0, npairs = pairs;
    int phase = 0;
    const void* livep = live ? live->untyped_data() : nullptr;
    void* args[] = {(void*)&gpp, (void*)&gtp, (void*)&vp, (void*)&up, (void*)&t, (void*)&sc,
                    (void*)&yb, (void*)&p0, (void*)&npairs, (void*)&phase, (void*)&livep, (void*)&ex};
    const long long ncols = pairs * d * d;
    auto launch = [&](long long blocks, int threads, int smem, CUfunction fn) -> ffi::Error {
        blocks = std::max(1LL, blocks);
        if (blocks > 2147483647LL) return bad("grid.x overflow");
        CUresult cr = driver_api().LaunchKernel(fn, static_cast<unsigned>(blocks), 1, 1, threads, 1, 1,
                                                static_cast<unsigned>(smem), reinterpret_cast<CUstream>(stream),
                                                args, nullptr);
        return cr == CUDA_SUCCESS ? ffi::Error::Success() : fail("cuLaunchKernel", err_string(cr));
    };
    if (k->arm == 0) {
        long long blocks = (ncols + k->tr - 1) / k->tr;                 // one block per tile
        if (k->grid_cap > 0) blocks = std::min(blocks, k->grid_cap);   // the tile tables' persistent grid
        return launch(blocks, k->threads, k->smem, k->fn);
    }
    // Split arm: chunks of pairs through a (nk, chunk * d^2) intermediate of at most 1 GiB (the
    // mode-11 and mode-8 bound); a chunk only groups pairs into launches.  m7s and LRX_M7W add the
    // chunk's scalar W_R (nk per pair) inside the same bound and round a chunk to whole waves of
    // plane tiles.  ffi.fft.klead_unfold_scratch_bytes prices this request.
    const bool need_yw = m7_w || (k->m7s != 0);
    const long long per_pair = nk * d * d * 16 + (need_yw ? nk * 16 : 0), cap = static_cast<long long>(k->sms) * 8;
    long long chunk = std::max(1LL, std::min<long long>(pairs, (1LL << 30) / per_pair));
    if (k->m7s && chunk < pairs) {
        const long long wave = static_cast<long long>(k->sms) * std::max(1, k->tr / static_cast<int>(d * d));
        if (chunk >= wave) chunk = chunk / wave * wave;
    }
    auto ybuf = scratch.Allocate(static_cast<size_t>(chunk * per_pair));
    if (!ybuf.has_value()) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-unfold-scratch: got a refused " << chunk * per_pair << " B intermediate ("
           << chunk << " pairs); want the XLA scratch allocator to grant it";
        return fail("scratch", os.str(), ffi::ErrorCode::kResourceExhausted);
    }
    yb = *ybuf;
    if (m7_w) ex.yw = reinterpret_cast<char*>(*ybuf) + chunk * nk * d * d * 16;
    const char* gp_base = static_cast<const char*>(Gp.untyped_data());
    const char* gt_base = static_cast<const char*>(Gt.untyped_data());
    char* u_base = static_cast<char*>(U->untyped_data());
    for (p0 = 0; p0 < pairs; p0 += chunk) {
        npairs = std::min(chunk, pairs - p0);
        const long long nc = npairs * d * d;
        const long long plane = std::min(nkx * ((nc + k->tr - 1) / k->tr), cap);
        auto pencil = [&](int threads) { return std::min((nky * nkz * nc + threads - 1) / threads, cap); };
        if (m7_w) {
            const long long wpencil = std::min((nky * nkz * npairs + k->threads - 1) / k->threads, cap);
            if (k->m7s) {
                const long long tpp = std::max(1, k->tr / static_cast<int>(d * d));
                const long long wgrid = std::min<long long>((npairs + tpp - 1) / tpp, k->sms);
                phase = -1;
                if (auto ew0 = launch(wgrid, k->threads, k->smem, k->fn); !ew0.success()) return ew0;
                phase = -2;
                if (auto ew1 = launch(wpencil, k->threads, 0, k->fn); !ew1.success()) return ew1;
            } else {
                const long long wplane = std::min(nkx * ((npairs + k->tr - 1) / k->tr), cap);
                phase = -1;
                if (auto ew0 = launch(wplane, k->threads, k->smem, k->fn); !ew0.success()) return ew0;
                phase = -2;
                if (auto ew1 = launch(wpencil, k->threads, 0, k->fn); !ew1.success()) return ew1;
            }
        }
        for (int64_t br = 0; br < n_br; ++br) {
            gpp = gp_base + br * ex.g_stride * 16;
            gtp = gt_base + br * ex.g_stride * 16;
            up = u_base + br * ex.u_stride * 16;
            if (k->arm == 2) {                         // the plane pass, then the resident columns
                phase = k->m7s
                    ? (m7_w ? static_cast<int>(chunk) : (br == 0 ? static_cast<int>(chunk) : -static_cast<int>(chunk)))
                    : 0;
                const long long pgrid = k->m7s ? std::min<long long>((nc + k->tr - 1) / k->tr, k->sms) : plane;
                if (auto e0 = launch(pgrid, k->threads, k->smem, k->fn); !e0.success()) return e0;
                if (!k->m7s) phase = 1;
                const long long cols = std::min(nc, k->m7s ? static_cast<long long>(k->sms) * k->m7s : cap);
                if (auto e1 = launch(cols, k->threads2, k->smem2, k->fn2); !e1.success()) return e1;
                continue;
            }
            // arm 1: 3-pass palindrome (plane z,y inv | x inv * W_R + x fwd | pruned plane z,y fwd + store).
            phase = 0;
            if (auto e0 = launch(plane, k->threads, k->smem, k->fn); !e0.success()) return e0;
            phase = 1;
            if (auto e1 = launch(pencil(k->threads2), k->threads2, 0, k->fn2); !e1.success()) return e1;
            phase = 2;
            if (auto e2 = launch(plane, k->threads3, k->smem3, k->fn3); !e2.success()) return e2;
        }
    }
    return ffi::Error::Success();
}

static ffi::Error parse_m7_rest(const ffi::AnyBuffer& V, int64_t conj_src, ffi::RemainingArgs rest,
                                std::optional<ffi::AnyBuffer>* live_out, std::optional<M7WParent>* w_out) {
    const size_t n = rest.size();
    if (n == 0) return ffi::Error::Success();
    if (n == 1) {
        auto lb = rest.get<ffi::AnyBuffer>(0);
        if (!lb.has_value()) return lb.error();
        *live_out = *lb;
        return ffi::Error::Success();
    }
    if (n == 9 || n == 10) {
        std::array<std::optional<ffi::AnyBuffer>, 9> wb;
        for (size_t i = 0; i < 9; ++i) {
            auto b = rest.get<ffi::AnyBuffer>(i);
            if (!b.has_value()) return b.error();
            wb[i] = *b;
        }
        *w_out = M7WParent{V, *wb[0], *wb[1], *wb[2], *wb[3], *wb[4], *wb[5], *wb[6], *wb[7], *wb[8],
                           (conj_src >> 1) & 3};
        if (n == 10) {
            auto lb = rest.get<ffi::AnyBuffer>(9);
            if (!lb.has_value()) return lb.error();
            *live_out = *lb;
        }
        return ffi::Error::Success();
    }
    return fail("klead unfold conv",
                "expected 0/1 optional buffers ([live]) or 9/10 fused W-parent buffers (Wt,wtab[8][,live])",
                ffi::ErrorCode::kInvalidArgument);
}

// The parent-row targets.  `_rows` keeps its historical signature (every older source tree calls
// it); `_block` adds the conj-on-load partner and the output spin block (U2).
static ffi::Error KleadUnfoldRowsConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer kout, ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky,
    int64_t nkz, double scale, std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadUnfoldImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, &kout, V, U, nkx, nky,
                           nkz, scale, mathdx_root, cubin_dir);
}
static ffi::Error KleadUnfoldBlockConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer kout, ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky,
    int64_t nkz, double scale, int64_t conj_src, int64_t spin_block, int64_t a0, int64_t b0,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadUnfoldImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, &kout, V, U, nkx, nky,
                           nkz, scale, mathdx_root, cubin_dir, conj_src, spin_block, a0, b0);
}
// `_xblock`: the conj-on-load partner, stored x block, optional fused scalar W-parent (9 bufs),
// and optional live window rows [lo, hi).
static ffi::Error KleadUnfoldXBlockConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer kout, ffi::AnyBuffer V, ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> U,
    int64_t nkx, int64_t nky, int64_t nkz, double scale, int64_t conj_src, int64_t x0, int64_t bx, int64_t xs,
    int64_t xn, std::string_view mathdx_root, std::string_view cubin_dir) {
    std::optional<ffi::AnyBuffer> live;
    std::optional<M7WParent> wp;
    if (auto e = parse_m7_rest(V, conj_src, rest, &live, &wp); !e.success()) return e;
    return KleadUnfoldImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, &kout, V, U, nkx, nky,
                           nkz, scale, mathdx_root, cubin_dir, conj_src, 0, 0, 0, x0, bx, xs, xn,
                           live ? &*live : nullptr, nullptr, nullptr, wp ? &*wp : nullptr);
}
// `_kf` (this tree's target): `_xblock` plus the k-fastest copies of the endpoint tables that the
// fused single arm reads, lkf (ml/ns, nk, ns) and rkf (nl/ns, nk, ns), which the factory forms in
// XLA (ffi.fft.make_kconv_klead_unfold).  The legacy targets carry none: their single arm is the
// chain (the same values).
static ffi::Error KleadUnfoldKfConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer kout, ffi::AnyBuffer V, ffi::AnyBuffer lkf, ffi::AnyBuffer rkf, ffi::RemainingArgs rest,
    ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz, double scale, int64_t conj_src, int64_t x0,
    int64_t bx, int64_t xs, int64_t xn, std::string_view mathdx_root, std::string_view cubin_dir) {
    std::optional<ffi::AnyBuffer> live;
    std::optional<M7WParent> wp;
    if (auto e = parse_m7_rest(V, conj_src, rest, &live, &wp); !e.success()) return e;
    return KleadUnfoldImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, &kout, V, U, nkx, nky,
                           nkz, scale, mathdx_root, cubin_dir, conj_src, 0, 0, 0, x0, bx, xs, xn,
                           live ? &*live : nullptr, &lkf, &rkf, wp ? &*wp : nullptr);
}
static ffi::Error KleadUnfoldConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz, double scale,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadUnfoldImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, nullptr, V, U, nkx, nky,
                           nkz, scale, mathdx_root, cubin_dir);
}

// Mode 8: mode 7's load plus the Lorentz vertex sum; V (nk, mx, nA, my, nB) in R
// space, perm/phase (nA*ns) left and (nB*ns) right, U (n_out, ns, mx, ns, my)
// through mode 7's kout row map (nullptr: the previous target, n_out = nk).
// Mode 8's split-arm arguments, as the embedded source declares them (LorArgs).
struct LorentzArgs {
    const void *gp, *gt, *kern;
    void* u;
    void* y;
    long long p0, npairs, mx, my;
    const void *wp, *wt;
    void* yw;
    double sw;
    const void* live;
};

// The interaction read from its irreducible-q parent tiles (the `_wparent` target): the tile, its
// partner and its unfold tables, as mode 9 takes them (conj_trs 0: the partner tile).
struct WParent {
    ffi::AnyBuffer Wp, Wt, row, trs, lsrc, rsrc, mph, nph, spin_l, spin_r;
    double scale;
};

static ffi::Error KleadLorentzImpl(
    cudaStream_t stream, ffi::ScratchAllocator& scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    const ffi::AnyBuffer* kout, ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx,
    int64_t nky, int64_t nkz, double scale_g, double scale_f, double mult,
    ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l, ffi::Span<const int64_t> perm_r,
    ffi::Span<const int64_t> phase_r, std::string_view mathdx_root, std::string_view cubin_dir,
    int64_t conj_src = 0, const WParent* W = nullptr, const ffi::AnyBuffer* live = nullptr) {
    auto bad = [](const std::string& why) {
        return fail("klead lorentz conv", why, ffi::ErrorCode::kInvalidArgument);
    };
    if (live && (live->element_type() != ffi::DataType::S32 || live->element_count() != 2))
        return bad("want live s32 [2]: the window rows [lo, hi) of a padded pass");
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis in [1, " << kAxisMax << "] (the fp64 cuFFTDx thread-FFT limit)";
        return bad(os.str());
    }
    const int64_t nk = nkx * nky * nkz;
    const auto gd = Gp.dimensions(), sd = spin.dimensions();
    if (gd.size() != 3 || sd.size() != 3)
        return bad("want Gp (n_parent, ml, nl) and spin (nk, ns, ns)");
    const int64_t np = gd[0], ml = gd[1], nl = gd[2], ns = sd[1];
    // The interaction: V (nk, mx, nA, my, nB) in R space, or (W != nullptr) its parent tile
    // Wp (nq_irr, mx*nA, my*nB) with spin_l (nk, nA, nA) and spin_r (nk, nB, nB).
    int64_t na = 0, nb = 0, nwq = 0;
    if (W == nullptr) {
        const auto vd = V.dimensions();
        if (vd.size() != 5) return bad("want V (nk, mx, nA, my, nB)");
        na = vd[2];
        nb = vd[4];
    } else {
        const auto wd = W->Wp.dimensions(), ld = W->spin_l.dimensions(), rd = W->spin_r.dimensions();
        if (wd.size() != 3 || ld.size() != 3 || rd.size() != 3)
            return bad("want Wp (nq_irr, mx*nA, my*nB), spin_l (nk, nA, nA), spin_r (nk, nB, nB)");
        na = ld[1];
        nb = rd[1];
        nwq = wd[0];
    }
    const auto C = ffi::DataType::C128, I = ffi::DataType::S32;
    if (W != nullptr) {
        const int64_t wl = (ml / std::max<int64_t>(ns, 1)) * na, wr = (nl / std::max<int64_t>(ns, 1)) * nb;
        if (na < 1 || na > 4 || nb < 1 || nb > 4 || nwq < 1 || !has_shape(W->Wp, C, {nwq, wl, wr}) ||
            !has_shape(W->Wt, C, {nwq, wl, wr}) || !has_shape(W->row, I, {nk}) || !has_shape(W->trs, I, {nk}) ||
            !has_shape(W->lsrc, I, {nk, wl}) || !has_shape(W->rsrc, I, {nk, wr}) || !has_shape(W->mph, C, {nk, wl}) ||
            !has_shape(W->nph, C, {nk, wr}) || !has_shape(W->spin_l, C, {nk, na, na}) || !has_shape(W->spin_r, C, {nk, nb, nb}))
            return bad("want c128 Wp=Wt (nq_irr, mx*nA, my*nB) on the Green's pair grid; s32 wrow, wtrs (nk), "
                       "wlsrc (nk, mx*nA), wrsrc (nk, my*nB); c128 wmph, wnph, spin_l (nk,nA,nA), "
                       "spin_r (nk,nB,nB) with nA, nB in [1,4]");
    }
    if ((ns != 1 && ns != 2 && ns != 4) || ml % ns || nl % ns || np < 1 || na < 1 || na > 4 || nb < 1 ||
        nb > 4 || !has_shape(Gp, C, {np, ml, nl}) || !has_shape(Gt, C, {np, ml, nl}) || !has_shape(row, I, {nk}) ||
        !has_shape(trs, I, {nk}) || !has_shape(lsrc, I, {nk, ml}) || !has_shape(rsrc, I, {nk, nl}) || !has_shape(mph, C, {nk, ml}) ||
        !has_shape(nph, C, {nk, nl}) || !has_shape(spin, C, {nk, ns, ns}) ||
        (W == nullptr && !has_shape(V, C, {nk, ml / ns, na, nl / ns, nb})) ||
        (kout != nullptr && !has_shape(*kout, I, {nk})) ||
        !(U->element_type() == C && U->dimensions().size() == 5 && U->dimensions()[0] >= 1 &&
          (kout != nullptr || U->dimensions()[0] == nk) &&
          U->dimensions()[1] == ns && U->dimensions()[2] == ml / ns && U->dimensions()[3] == ns &&
          U->dimensions()[4] == nl / ns))
        return bad("want c128 Gp=Gt (np,ml,nl); s32 row,trs,kout (nk), lsrc (nk,ml), rsrc (nk,nl); c128 "
                   "mph (nk,ml), nph (nk,nl), spin (nk,ns,ns), V (nk,ml/ns,nA,nl/ns,nB) with nA,nB in "
                   "[1,4]; U (n_out,ns,ml/ns,ns,nl/ns), n_out = nk without kout");
    LorentzTab v{};
    std::string why;
    if (!pack_vertices(perm_l, phase_l, na, ns, "left", &v.perm_l, &v.phase_l, &why) ||
        !pack_vertices(perm_r, phase_r, nb, ns, "right", &v.perm_r, &v.phase_r, &why))
        return fail("vertex attributes", why, ffi::ErrorCode::kInvalidArgument);
    v.na = static_cast<int>(na); v.nb = static_cast<int>(nb);
    v.s_g = scale_g; v.s_f = scale_f; v.mult = mult;
    const int64_t pairs = (ml / ns) * (nl / ns);
    if (pairs == 0) return ffi::Error::Success();
    const Built* k = nullptr;
    ffi::Error e = build(8, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                         static_cast<int>(ns), false, mathdx_root, cubin_dir, &k, 0,
                         (W ? static_cast<int>(na * 8 + nb) : 0) | (live ? kLiveBit : 0));
    if (!e.success()) return e;
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin.untyped_data()), ml, nl,
                kout ? static_cast<const int*>(kout->untyped_data()) : nullptr, conj_src ? 2 : 0, nullptr, 0, 0};
    UnfoldTab tw{};
    if (W != nullptr)
        tw = UnfoldTab{static_cast<const int*>(W->row.untyped_data()), static_cast<const int*>(W->trs.untyped_data()),
                       static_cast<const int*>(W->lsrc.untyped_data()), static_cast<const int*>(W->rsrc.untyped_data()),
                       static_cast<const double*>(W->mph.untyped_data()), static_cast<const double*>(W->nph.untyped_data()),
                       static_cast<const double*>(W->spin_l.untyped_data()), (ml / ns) * na, (nl / ns) * nb, nullptr, 0,
                       static_cast<const double*>(W->spin_r.untyped_data()), 0, 0};
    const long long ss = ns * ns, ws = W ? na * nb : 0;
    LorentzArgs a{Gp.untyped_data(), Gt.untyped_data(), W ? nullptr : V.untyped_data(), U->untyped_data(), nullptr,
                  0, pairs, ml / ns, nl / ns, W ? W->Wp.untyped_data() : nullptr,
                  W ? W->Wt.untyped_data() : nullptr, nullptr, W ? W->scale : 0.0,
                  live ? live->untyped_data() : nullptr};
    auto launch = [&](int phase, long long blocks, int threads, int smem) -> ffi::Error {
        blocks = std::max(1LL, std::min(blocks, 2147483647LL));
        void* args[] = {(void*)&a, (void*)&t, (void*)&v, (void*)&phase, (void*)&tw};
        // The split arm's W_R plane on its own entry.
        CUfunction fn = k->arm == 1 && phase == 4 ? k->fn2 : k->fn;
        CUresult cr = driver_api().LaunchKernel(fn, static_cast<unsigned>(blocks), 1, 1, threads, 1, 1,
                                                static_cast<unsigned>(smem),
                                                reinterpret_cast<CUstream>(stream), args, nullptr);
        if (cr != CUDA_SUCCESS) return fail("cuLaunchKernel", err_string(cr));
        return ffi::Error::Success();
    };
    if (k->arm == 0)                                   // the single arm: one block per tile of whole spin groups
        return launch(0, (pairs * ss + k->tr - 1) / k->tr, k->threads, k->smem);
    // The k-box split arm, chunked over pairs through a (nk, chunk * ns^2) intermediate no
    // larger than U itself (the budget: the output this call writes, n_out >= 1 rows of nk).
    // From W parents the chunk's W_R rides beside it: (nk, chunk * nA*nB), the same bound over ns^2.
    // The intermediate is also capped at 1 GiB (the mode-11 tile bound): a chunk only groups pairs
    // into launches, so the values do not depend on it (Fe 20^3 P36 TT: 38 GB of scratch otherwise).
    const long long per_pair = nk * (ss + ws) * 16;
    const long long n_out = U->dimensions()[0];
    const long long chunk = std::max(1LL, std::min<long long>(std::min<long long>(pairs, pairs * n_out / nk),
                                                             (1LL << 30) / per_pair));
    auto y = scratch.Allocate(static_cast<size_t>(chunk * per_pair));
    if (!y.has_value()) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-lorentz-scratch: got a refused " << chunk * per_pair << " B intermediate ("
           << chunk << " pairs); want the XLA scratch allocator to grant it";
        return fail("scratch", os.str(), ffi::ErrorCode::kResourceExhausted);
    }
    a.y = *y;
    if (W != nullptr) a.yw = reinterpret_cast<char*>(*y) + chunk * nk * ss * 16;
    const long long cap = static_cast<long long>(k->sms) * 8;
    for (long long p0 = 0; p0 < pairs; p0 += chunk) {
        a.p0 = p0;
        a.npairs = std::min(chunk, pairs - p0);
        const long long ncols = a.npairs * ss;
        const long long plane = nkx * ((ncols + k->tr - 1) / k->tr);
        const long long group = nky * nkz * ((a.npairs + k->ty - 1) / k->ty);
        if (auto e = launch(0, std::min(plane, cap), k->threads, k->smem); !e.success()) return e;
        if (W != nullptr) {
            const long long nw = a.npairs * ws;
            const long long wplane = nkx * ((nw + k->trw - 1) / k->trw);
            const long long wpencil = (nky * nkz * nw + k->threads - 1) / k->threads;
            if (auto e = launch(4, std::min(wplane, cap), k->threads3, k->smem3); !e.success()) return e;
            if (auto e = launch(5, std::min(wpencil, cap), k->threads, 0); !e.success()) return e;
        }
        // 3-pass palindrome: phase 1 fuses inv_x + Lorentz vertex sum + fwd_x in registers;
        // phase 2 runs pruned forward (z, y) plane FFT + M8Store (no phase 3).
        if (auto e = launch(1, std::min(group, cap), k->threads2, k->smem2); !e.success()) return e;
        if (auto e = launch(2, std::min(plane, cap), k->threads, k->smem); !e.success()) return e;
    }
    return ffi::Error::Success();
}

static ffi::Error KleadLorentzRowsConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer kout, ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky,
    int64_t nkz, double scale_g, double scale_f, double mult, ffi::Span<const int64_t> perm_l,
    ffi::Span<const int64_t> phase_l, ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadLorentzImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, &kout, V, U, nkx, nky, nkz,
                            scale_g, scale_f, mult, perm_l, phase_l, perm_r, phase_r, mathdx_root, cubin_dir);
}
static ffi::Error KleadLorentzConjConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer kout, ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky,
    int64_t nkz, double scale_g, double scale_f, double mult, ffi::Span<const int64_t> perm_l,
    ffi::Span<const int64_t> phase_l, ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r,
    int64_t conj_src, std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadLorentzImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, &kout, V, U, nkx, nky, nkz,
                            scale_g, scale_f, mult, perm_l, phase_l, perm_r, phase_r, mathdx_root, cubin_dir,
                            conj_src);
}
// `_wparent`: the interaction read from its irreducible-q parent tiles (W never full-q, W_R never
// full-grid); the V operand of the other targets is absent.
static ffi::Error KleadLorentzWParentConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row,
    ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph,
    ffi::AnyBuffer spin, ffi::AnyBuffer kout, ffi::AnyBuffer Wp, ffi::AnyBuffer Wt, ffi::AnyBuffer wrow,
    ffi::AnyBuffer wtrs, ffi::AnyBuffer wlsrc, ffi::AnyBuffer wrsrc, ffi::AnyBuffer wmph, ffi::AnyBuffer wnph,
    ffi::AnyBuffer wspin_l, ffi::AnyBuffer wspin_r, std::optional<ffi::AnyBuffer> live,
    ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz, double scale_g, double scale_f,
    double mult, double scale_w, ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
    ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r, int64_t conj_src,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    const WParent w{Wp, Wt, wrow, wtrs, wlsrc, wrsrc, wmph, wnph, wspin_l, wspin_r, scale_w};
    return KleadLorentzImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, &kout, Wp, U, nkx, nky,
                            nkz, scale_g, scale_f, mult, perm_l, phase_l, perm_r, phase_r, mathdx_root, cubin_dir,
                            conj_src, &w, live ? &*live : nullptr);
}
static ffi::Error KleadLorentzConv(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin,
    ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz,
    double scale_g, double scale_f, double mult, ffi::Span<const int64_t> perm_l,
    ffi::Span<const int64_t> phase_l, ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadLorentzImpl(stream, scratch, Gp, Gt, row, trs, lsrc, rsrc, mph, nph, spin, nullptr, V, U, nkx, nky,
                            nkz, scale_g, scale_f, mult, perm_l, phase_l, perm_r, phase_r, mathdx_root,
                            cubin_dir);
}

// Mode 9: an interaction's inverse k-transform read from its wedge tiles
// through the unfold tables; Y (nk, ml, nl) k-leading R space.  Wt is the
// partner tile (pair_transpose) and is not read when conj_trs = 1.
static ffi::Error KleadUnfoldFftImpl(
    cudaStream_t stream, ffi::AnyBuffer Wp, ffi::AnyBuffer Wt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin_l,
    ffi::AnyBuffer spin_r, const ffi::AnyBuffer* live, ffi::Result<ffi::AnyBuffer> Y, int64_t nkx, int64_t nky,
    int64_t nkz, double scale, int64_t conj_trs, std::string_view mathdx_root, std::string_view cubin_dir) {
    auto bad = [](const std::string& why) {
        return fail("klead unfold fft", why, ffi::ErrorCode::kInvalidArgument);
    };
    if (live && (live->element_type() != ffi::DataType::S32 || live->element_count() != 2))
        return bad("want live s32 [2]: the window rows [lo, hi) of a padded pass");
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis in [1, " << kAxisMax << "] (the fp64 cuFFTDx thread-FFT limit)";
        return bad(os.str());
    }
    const int64_t nk = nkx * nky * nkz;
    const auto wd = Wp.dimensions(), ld = spin_l.dimensions(), rd = spin_r.dimensions();
    if (wd.size() != 3 || ld.size() != 3 || rd.size() != 3)
        return bad("want Wp (n_parent, ml, nl), spin_l (nk, nl_s, nl_s) and spin_r (nk, nr_s, nr_s)");
    const int64_t np = wd[0], ml = wd[1], nl = wd[2], nsl = ld[1], nsr = rd[1];
    const auto C = ffi::DataType::C128, I = ffi::DataType::S32;
    if (nsl < 1 || nsl > 4 || nsr < 1 || nsr > 4 || ml % nsl || nl % nsr || np < 1 ||
        (conj_trs != 0 && conj_trs != 1) ||
        !has_shape(Wp, C, {np, ml, nl}) || !has_shape(Wt, C, {np, ml, nl}) || !has_shape(row, I, {nk}) || !has_shape(trs, I, {nk}) ||
        !has_shape(lsrc, I, {nk, ml}) || !has_shape(rsrc, I, {nk, nl}) || !has_shape(mph, C, {nk, ml}) || !has_shape(nph, C, {nk, nl}) ||
        !has_shape(spin_l, C, {nk, nsl, nsl}) || !has_shape(spin_r, C, {nk, nsr, nsr}) || !has_shape(*Y, C, {nk, ml, nl}))
        return bad("want c128 Wp=Wt (np,ml,nl); s32 row,trs (nk), lsrc (nk,ml), rsrc (nk,nl); c128 "
                   "mph (nk,ml), nph (nk,nl), spin_l (nk,nl_s,nl_s), spin_r (nk,nr_s,nr_s) with "
                   "nl_s, nr_s in [1,4]; Y (nk,ml,nl); conj_trs 0|1");
    const int64_t pairs = (ml / nsl) * (nl / nsr);
    if (pairs == 0) return ffi::Error::Success();
    const Built* k = nullptr;
    ffi::Error e = build(9, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                         static_cast<int>(nsl), false, mathdx_root, cubin_dir, &k, static_cast<int>(nsr),
                         live ? kLiveBit : 0);
    if (!e.success()) return e;
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin_l.untyped_data()), ml, nl, nullptr,
                static_cast<int>(conj_trs), static_cast<const double*>(spin_r.untyped_data()), 0, 0};
    const void* wpp = Wp.untyped_data();
    const void* wtp = Wt.untyped_data();
    void* yp = Y->untyped_data();
    double sc = scale;
    int phase = 0;
    const void* livep = live ? live->untyped_data() : nullptr;
    void* args[] = {(void*)&wpp, (void*)&wtp, (void*)&yp, (void*)&t, (void*)&sc, (void*)&phase, (void*)&livep};
    const long long rows = pairs * nsl * nsr, cap = static_cast<long long>(k->sms) * 8;
    auto launch = [&](long long blocks, int threads, int smem) -> ffi::Error {
        CUresult cr = driver_api().LaunchKernel(k->fn, static_cast<unsigned>(std::min(blocks, 2147483647LL)), 1, 1,
                                                threads, 1, 1, static_cast<unsigned>(smem),
                                                reinterpret_cast<CUstream>(stream), args, nullptr);
        return cr == CUDA_SUCCESS ? ffi::Error::Success() : fail("cuLaunchKernel", err_string(cr));
    };
    if (k->arm == 0) return launch((rows + k->tr - 1) / k->tr, k->threads, k->smem);   // one block per tile
    const long long tiles = (rows + k->tr - 1) / k->tr;
    if (auto e0 = launch(std::min(nkx * tiles, cap), k->threads, k->smem); !e0.success()) return e0;
    phase = 1;
    return launch(std::min((nky * nkz * rows + k->threads - 1) / k->threads, cap), k->threads, 0);
}
static ffi::Error KleadUnfoldFft(
    cudaStream_t stream, ffi::AnyBuffer Wp, ffi::AnyBuffer Wt, ffi::AnyBuffer row, ffi::AnyBuffer trs,
    ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin_l,
    ffi::AnyBuffer spin_r, std::optional<ffi::AnyBuffer> live, ffi::Result<ffi::AnyBuffer> Y, int64_t nkx,
    int64_t nky, int64_t nkz, double scale, int64_t conj_trs, std::string_view mathdx_root,
    std::string_view cubin_dir) {
    return KleadUnfoldFftImpl(stream, Wp, Wt, row, trs, lsrc, rsrc, mph, nph, spin_l, spin_r, live ? &*live : nullptr,
                              Y, nkx, nky, nkz, scale, conj_trs, mathdx_root, cubin_dir);
}

// Mode 11 geometry, as the embedded source declares it (ChiArgs).
struct ChiArgs {
    const void *gv, *gvt, *gc, *gct;
    void* acc;
    const void* alpha;
    void* y;
    long long p0, npairs, pairs, my;
    int n_out;
    double si;
    unsigned long long vperm_l, vphase_l, vperm_r, vphase_r;
    int vna, vnb, vch0;
    const void* sgn_c;
    const void* live;
    int overwrite;
    const void* qsel;
    int nsel;
    double sf;
    void* yq;
};

// Mode 11: chi_R accumulation from the raw-parent Green pair.  acc (n_out, nk, mx, my) in place
// (or float64 when complete == 1, !vtx, !qsel for 2x HBM R/W cut); with vertices (na, nb > 0)
// acc (na*nb*n_out, nk, mx, my), channel-major; with qsel universal m11q across ns in {1,2,4}
// and both single/split arms.
static ffi::Error KleadChiUnfoldImpl(
    cudaStream_t stream, ffi::ScratchAllocator& scratch, ffi::AnyBuffer Gv, ffi::AnyBuffer Gvt,
    ffi::AnyBuffer Gc, ffi::AnyBuffer Gct, ffi::AnyBuffer row, ffi::AnyBuffer trs, ffi::AnyBuffer lsrc,
    ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha,
    ffi::AnyBuffer acc_in, ffi::Result<ffi::AnyBuffer> acc, int64_t nkx, int64_t nky, int64_t nkz, double si,
    int64_t conj_trs, int64_t complete, int64_t scratch_bytes, std::string_view mathdx_root,
    std::string_view cubin_dir, ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
    ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r, int64_t na, int64_t nb,
    const ffi::AnyBuffer* sgn_c = nullptr, const ffi::AnyBuffer* live = nullptr,
    const ffi::AnyBuffer* qsel = nullptr, double sf = 0.0) {
    auto bad = [](const std::string& why) {
        return fail("klead chi unfold", why, ffi::ErrorCode::kInvalidArgument);
    };
    // qsel (s32 [nsel]): the q-row store (KleadChiUnfoldQ): acc is (1, nsel, mx, my), the rows qsel
    // of the forward transform (scale sf) of alpha[0] * chi_tau.
    if (qsel && (qsel->element_type() != ffi::DataType::S32 || qsel->dimensions().size() != 1 ||
                 qsel->element_count() < 1))
        return bad("want qsel s32 [nsel >= 1]: the stored q rows");
    const int64_t nsel = qsel ? static_cast<int64_t>(qsel->element_count()) : 0;
    if (live && (live->element_type() != ffi::DataType::S32 || live->element_count() != 2))
        return bad("want live s32 [2]: the window rows [lo, hi) of a padded pass");
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis in [1, " << kAxisMax << "] (the fp64 cuFFTDx thread-FFT limit)";
        return bad(os.str());
    }
    const int64_t nk = nkx * nky * nkz;
    const auto rd = acc->dimensions(), id = acc_in.dimensions();
    const bool placeholder = id.size() == 1 && acc_in.element_count() == 1 &&
                             !(rd.size() == 1 && rd[0] == 1);
    const bool overwrite = qsel || placeholder;
    const auto gd = Gv.dimensions(), sd = spin.dimensions(), ad = overwrite ? acc->dimensions() : acc_in.dimensions();
    if (gd.size() != 3 || sd.size() != 3 || ad.size() != 4)
        return bad("want Gv (n_parent, ml, nl), spin (nk, ns, ns) and acc (n_out, nk, mx, my)");
    // Vertices: na x nb channels, each n_out planes (channel-major); none: one channel.
    const bool vtx = na > 0 || nb > 0;
    if (vtx && (na < 1 || nb < 1 || na > 3 || nb > 3 || complete != 0))
        return bad("want vertex counts na, nb in [1, 3] (or both 0) and no static completion with vertices");
    const int64_t n_ch = vtx ? na * nb : 1;
    if (ad.size() == 4 && ad[0] % n_ch)
        return bad("want acc planes = na * nb * n_out");
    const int64_t np = gd[0], ml = gd[1], nl = gd[2], ns = sd[1], n_out = ad.size() == 4 ? ad[0] / n_ch : 0;
    const auto C = ffi::DataType::C128, F = ffi::DataType::F64, I = ffi::DataType::S32;
    const bool real_acc = (acc->element_type() == F);
    if (real_acc && (complete != 1 || vtx || qsel != nullptr))
        return bad("float64 acc requires complete == 1, no vertices, and no qsel");
    const ffi::DataType A = real_acc ? F : C;
    if ((ns != 1 && ns != 2 && ns != 4) || ml % ns || nl % ns || np < 1 || n_out < 1 ||
        (conj_trs != 0 && conj_trs != 2) || (complete != 0 && complete != 1) ||
        !has_shape(Gv, C, {np, ml, nl}) || !has_shape(Gvt, C, {np, ml, nl}) || !has_shape(Gc, C, {np, ml, nl}) ||
        !has_shape(Gct, C, {np, ml, nl}) || !has_shape(row, I, {nk}) || !has_shape(trs, I, {nk}) || !has_shape(lsrc, I, {nk, ml}) ||
        !has_shape(rsrc, I, {nk, nl}) || !has_shape(mph, C, {nk, ml}) || !has_shape(nph, C, {nk, nl}) || !has_shape(spin, C, {nk, ns, ns}) ||
        !has_shape(alpha, A, {n_out}) || (!overwrite && !has_shape(acc_in, A, {n_ch * n_out, nk, ml / ns, nl / ns})) ||
        !has_shape(*acc, A, {n_ch * n_out, qsel ? nsel : nk, ml / ns, nl / ns}) || (qsel && (vtx || n_out != 1)))
        return bad("want c128 Gv=Gvt=Gc=Gct (np,ml,nl); s32 row,trs (nk), lsrc (nk,ml), rsrc (nk,nl); c128 "
                   "mph (nk,ml), nph (nk,nl), spin (nk,ns,ns), alpha (n_out,), acc (n_out,nk,ml/ns,nl/ns) c128 or f64 (complete=1); "
                   "conj_trs 0 (partner tiles) | 2 (the partner is conj(G)); complete 0|1");
    if (sgn_c && !has_shape(*sgn_c, F, {nk}))
        return bad("want the Gc sign (nk,) f64");
    unsigned long long vpl = 0, vhl = 0, vpr = 0, vhr = 0;
    if (vtx) {
        std::string why;
        if (!pack_vertices(perm_l, phase_l, na, ns, "left", &vpl, &vhl, &why) ||
            !pack_vertices(perm_r, phase_r, nb, ns, "right", &vpr, &vhr, &why))
            return bad(why);
    }
    const int64_t my = nl / ns, pairs = (ml / ns) * my;
    if (pairs == 0) return ffi::Error::Success();
    const Built* k = nullptr;
    // variant: bit 0 complete, bit 1 four-current vertices (LRX_VTX), bit 2 qsel (LRX_M11Q),
    // bit 3 float64 real accumulator (LRX_REAL_ACC).
    const int variant = static_cast<int>(complete) | (vtx ? 2 : 0) | (qsel ? 4 : 0) |
                        (real_acc ? 8 : 0) | (live ? kLiveBit : 0);
    ffi::Error e = build(11, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                         static_cast<int>(ns), false, mathdx_root, cubin_dir, &k, 0, variant);
    if (!e.success()) return e;
    if (k->m11f && (ml >= (1LL << 31) || nl >= (1LL << 31) || n_out >= (1LL << 31) ||
                    nsel >= (1LL << 31) / std::max<int64_t>(1, k->tr / (2 * ns * ns))))
        return bad("m11f/m11q indexes local centroids and tile items in 32 bits; want ml, nl, n_out and "
                   "tile*nsel below 2^31");
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin.untyped_data()), ml, nl, nullptr, static_cast<int>(conj_trs),
                nullptr, 0, 0};
    // acc is aliased to acc_in (input_output_aliases); a copy only if XLA did not alias.  Overwrite:
    // m11f and universal m11q write every live element (and zero dead rows); every other arm accumulates onto zeros.
    if (overwrite && !k->m11f && !qsel)
        LRX_CUDA_CHECK(cudaMemsetAsync(acc->untyped_data(), 0, acc->size_bytes(), stream), "acc zero");
    else if (!overwrite && acc->untyped_data() != acc_in.untyped_data())
        LRX_CUDA_CHECK(cudaMemcpyAsync(acc->untyped_data(), acc_in.untyped_data(), acc_in.size_bytes(),
                                       cudaMemcpyDeviceToDevice, stream), "acc copy");
    const long long grp = 2 * ns * ns;
    ChiArgs a{Gv.untyped_data(), Gvt.untyped_data(), Gc.untyped_data(), Gct.untyped_data(),
              acc->untyped_data(), alpha.untyped_data(), nullptr,
              0, pairs, pairs, my,
              static_cast<int>(n_out), si, vpl, vhl, vpr, vhr, static_cast<int>(vtx ? na : 0),
              static_cast<int>(vtx ? nb : 0), 0, sgn_c ? sgn_c->untyped_data() : nullptr,
              live ? live->untyped_data() : nullptr, overwrite && k->m11f ? 1 : 0,
              qsel ? qsel->untyped_data() : nullptr, static_cast<int>(nsel), sf, nullptr};
    auto launch = [&](CUfunction fn, int phase, long long blocks, int threads, int smem) -> ffi::Error {
        blocks = std::max(1LL, std::min(blocks, 2147483647LL));
        void* args[] = {(void*)&a, (void*)&t, (void*)&phase};
        CUresult cr = driver_api().LaunchKernel(fn, static_cast<unsigned>(blocks), 1, 1,
                                                threads, 1, 1,
                                                static_cast<unsigned>(smem),
                                                reinterpret_cast<CUstream>(stream), args, nullptr);
        if (cr != CUDA_SUCCESS) return fail("cuLaunchKernel", err_string(cr));
        return ffi::Error::Success();
    };
    if (k->arm == 0) {
        const long long tiles = (pairs * grp + k->tr - 1) / k->tr;
        return launch(k->fn, 2, k->grid_cap > 0 ? std::min(tiles, k->grid_cap) : tiles, k->threads, k->smem);
    }
    // Split arm: chunks of pairs through a (nk, chunk * GRP) intermediate (+ (nk, chunk) yq for m11q)
    // of at most eff_scratch bytes (1 GiB default for m11q).
    const long long per_pair = nk * (grp + (qsel ? 1 : 0)) * 16;
    const int64_t eff_scratch = (qsel && scratch_bytes <= 0) ? (1LL << 30) : std::max<int64_t>(scratch_bytes, 0);
    const long long chunk = std::max(1LL, std::min<long long>(pairs, eff_scratch / per_pair));
    auto y = scratch.Allocate(static_cast<size_t>(chunk * per_pair));
    if (!y.has_value()) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-chi-scratch: got a refused " << chunk * per_pair << " B intermediate ("
           << chunk << " pairs); want the XLA scratch allocator to grant it; fix: a smaller scratch_bytes";
        return fail("scratch", os.str(), ffi::ErrorCode::kResourceExhausted);
    }
    a.y = *y;
    a.yq = qsel ? (reinterpret_cast<char*>(*y) + chunk * nk * grp * 16) : nullptr;
    const long long cap = static_cast<long long>(k->sms) * 8;
    for (long long p0 = 0; p0 < pairs; p0 += chunk) {
        a.p0 = p0;
        a.npairs = std::min(chunk, pairs - p0);
        const long long ncols = a.npairs * grp;
        const long long plane_items = nkx * ((ncols + k->tr - 1) / k->tr);
        const long long pencil_items = nky * nkz * ((a.npairs + k->ty - 1) / k->ty);
        if (auto e0 = launch(k->fn, 0, std::min(plane_items, cap), k->threads, k->smem); !e0.success()) return e0;
        if (qsel) {
            if (auto e1 = launch(k->fn2, 1, std::min(pencil_items, cap), k->threads2, k->smem2); !e1.success())
                return e1;
            const long long qplane_items = nkx * ((a.npairs + std::max(1, k->trw) - 1) / std::max(1, k->trw));
            const int qphase = (p0 + chunk >= pairs) ? 1 : 0;
            if (auto e2 = launch(k->fn3, qphase, std::min(qplane_items, cap), k->threads3, k->smem3); !e2.success())
                return e2;
        } else {
            // One pencil pass per GRP channels (one pass without vertices): member m carries channel
            // vch0 + m, re-reading the same intermediate.
            for (int64_t c0 = 0; c0 < n_ch; c0 += grp) {
                a.vch0 = static_cast<int>(c0);
                if (auto e1 = launch(k->fn2, 1, std::min(pencil_items, cap), k->threads2, k->smem2); !e1.success())
                    return e1;
            }
        }
    }
    return ffi::Error::Success();
}

static ffi::Error KleadChiUnfold(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gv, ffi::AnyBuffer Gvt,
    ffi::AnyBuffer Gc, ffi::AnyBuffer Gct, ffi::AnyBuffer row, ffi::AnyBuffer trs, ffi::AnyBuffer lsrc,
    ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha,
    ffi::AnyBuffer acc_in, std::optional<ffi::AnyBuffer> live, ffi::Result<ffi::AnyBuffer> acc, int64_t nkx,
    int64_t nky, int64_t nkz, double si, int64_t conj_trs, int64_t complete, int64_t scratch_bytes,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadChiUnfoldImpl(stream, scratch, Gv, Gvt, Gc, Gct, row, trs, lsrc, rsrc, mph, nph, spin, alpha,
                              acc_in, acc, nkx, nky, nkz, si, conj_trs, complete, scratch_bytes, mathdx_root,
                              cubin_dir, {}, {}, {}, {}, 0, 0, nullptr, live ? &*live : nullptr);
}

// Mode 11 with the q-row store: y (1, nsel, mx, my) = sf * FFT_k(alpha[0] * chi_tau)[qsel], the
// accumulate call on zeros followed by the flat-k forward transform (mode 3) and the row gather,
// bit for bit, with no full-k accumulator.  The fused single arm only (KleadChiUnfoldImpl's gate).
static ffi::Error KleadChiUnfoldQ(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gv, ffi::AnyBuffer Gvt,
    ffi::AnyBuffer Gc, ffi::AnyBuffer Gct, ffi::AnyBuffer row, ffi::AnyBuffer trs, ffi::AnyBuffer lsrc,
    ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha,
    ffi::AnyBuffer qsel, std::optional<ffi::AnyBuffer> live, ffi::Result<ffi::AnyBuffer> y, int64_t nkx,
    int64_t nky, int64_t nkz, double si, double sf, int64_t conj_trs, int64_t complete,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    return KleadChiUnfoldImpl(stream, scratch, Gv, Gvt, Gc, Gct, row, trs, lsrc, rsrc, mph, nph, spin, alpha,
                              qsel, y, nkx, nky, nkz, si, conj_trs, complete, 0, mathdx_root,
                              cubin_dir, {}, {}, {}, {}, 0, 0, nullptr, live ? &*live : nullptr, &qsel, sf);
}

// Mode 11 with the four-current vertices: na x nb channels of (perm, phase) monomials on the Gc
// operand's spin indices (mode 8's packing), acc (na*nb*n_out, nk, mx, my), channel-major.
static ffi::Error KleadChiVertex(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gv, ffi::AnyBuffer Gvt,
    ffi::AnyBuffer Gc, ffi::AnyBuffer Gct, ffi::AnyBuffer row, ffi::AnyBuffer trs, ffi::AnyBuffer lsrc,
    ffi::AnyBuffer rsrc, ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha,
    ffi::AnyBuffer sgn_c, ffi::AnyBuffer acc_in, std::optional<ffi::AnyBuffer> live, ffi::Result<ffi::AnyBuffer> acc,
    int64_t nkx, int64_t nky, int64_t nkz, double si, int64_t conj_trs, int64_t scratch_bytes, int64_t signed_c,
    ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
    ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r, int64_t na, int64_t nb,
    std::string_view mathdx_root, std::string_view cubin_dir) {
    if (na < 1 || nb < 1)
        return fail("klead chi vertex", "want na, nb >= 1 (the plain pass is lorrax_mathdx_kconv_chi_unfold)",
                    ffi::ErrorCode::kInvalidArgument);
    return KleadChiUnfoldImpl(stream, scratch, Gv, Gvt, Gc, Gct, row, trs, lsrc, rsrc, mph, nph, spin, alpha,
                              acc_in, acc, nkx, nky, nkz, si, conj_trs, 0, scratch_bytes, mathdx_root,
                              cubin_dir, perm_l, phase_l, perm_r, phase_r, na, nb, signed_c ? &sgn_c : nullptr,
                              live ? &*live : nullptr);
}

static ffi::Error KleadConv(cudaStream_t s, ffi::AnyBuffer T, ffi::AnyBuffer V, ffi::Result<ffi::AnyBuffer> U,
                            int64_t nkx, int64_t nky, int64_t nkz, double scale,
                            std::string_view mathdx_root, std::string_view cubin_dir) {
    return LaunchRows(s, 2, T, &V, U, nkx, nky, nkz, scale, 0, 0, mathdx_root, cubin_dir);
}
static ffi::Error KleadFft(cudaStream_t s, ffi::AnyBuffer X, ffi::Result<ffi::AnyBuffer> Y,
                           int64_t nkx, int64_t nky, int64_t nkz, double scale, int64_t forward,
                           std::string_view mathdx_root, std::string_view cubin_dir) {
    return LaunchRows(s, 3, X, nullptr, Y, nkx, nky, nkz, scale, forward, 0, mathdx_root, cubin_dir);
}
static ffi::Error KminorConv(cudaStream_t s, ffi::AnyBuffer X, ffi::AnyBuffer K, ffi::Result<ffi::AnyBuffer> U,
                             int64_t nkx, int64_t nky, int64_t nkz, double scale, int64_t out_layout,
                             std::string_view mathdx_root, std::string_view cubin_dir) {
    return LaunchRows(s, 4, X, &K, U, nkx, nky, nkz, scale, 0, out_layout, mathdx_root, cubin_dir);
}
static ffi::Error KminorFft(cudaStream_t s, ffi::AnyBuffer X, ffi::Result<ffi::AnyBuffer> Y,
                            int64_t nkx, int64_t nky, int64_t nkz, double scale, int64_t forward,
                            std::string_view mathdx_root, std::string_view cubin_dir) {
    return LaunchRows(s, 5, X, nullptr, Y, nkx, nky, nkz, scale, forward, 0, mathdx_root, cubin_dir);
}

// Mode 10 operand tables (the embedded plane source declares the same struct).
struct PlaneGather {
    const int* gidx;       // (rows, n_c) cylinder column of each cell of an occupied row, -1 = empty
    const int* row_of;     // (rows,) plane row of each occupied row
    const int* start;      // () slab start on F's axis 1 (clamped as lax.dynamic_slice clamps)
    long long rows, n_col, planes, s_len, n_pg, inner;
};

// Mode 10: Y (A, n_pg, *R, n_b, n_c) = the forward unscaled 2-D FFT of the
// planes that the slab F[:, start:start+n_pg] of F (A, S, *R, n_col) fills
// through the static tables (the plain form is n_pg = S, start = 0); b1 | n_b
// and c1 | n_c are the Good-Thomas splits ffi.fft.plane_fft_split chose.
static ffi::Error PlaneFftGather(cudaStream_t stream, ffi::AnyBuffer F, ffi::AnyBuffer gidx,
                                 ffi::AnyBuffer row_of, ffi::AnyBuffer start,
                                 ffi::Result<ffi::AnyBuffer> Y, int64_t nb,
                                 int64_t nc, int64_t b1, int64_t c1, std::string_view mathdx_root,
                                 std::string_view cubin_dir) {
    auto bad = [](const std::string& why) {
        return fail("plane fft gather", why, ffi::ErrorCode::kInvalidArgument);
    };
    auto split_ok = [](int64_t n, int64_t n1) {
        return n >= 2 && n1 >= 2 && n % n1 == 0 && n1 <= kAxisMax && n / n1 <= kAxisMax;
    };
    if (!split_ok(nb, b1) || !split_ok(nc, c1)) {
        std::ostringstream os;
        os << "GATE mathdx-plane-split: got plane (" << nb << "," << nc << ") with splits (" << b1 << ","
           << c1 << "); want n = n1*n2 with 2 <= n1 <= " << kAxisMax << " and 1 <= n2 <= " << kAxisMax
           << "; why: every line FFT is a cuFFTDx thread FFT; "
              "fix: ffi.fft.make_plane_fft_gather routes such a plane to the XLA route at plan build";
        return bad(os.str());
    }
    const auto C = ffi::DataType::C128, I = ffi::DataType::S32;
    auto fd = F.dimensions(), yd = Y->dimensions(), gd = gidx.dimensions(), rd = row_of.dimensions();
    if (F.element_type() != C || Y->element_type() != C || gidx.element_type() != I ||
        row_of.element_type() != I || start.element_type() != I || start.dimensions().size() != 0 ||
        fd.size() < 1 || yd.size() != fd.size() + 1 || yd[yd.size() - 2] != nb ||
        yd[yd.size() - 1] != nc || gd.size() != 2 || gd[1] != nc || rd.size() != 1 || rd[0] != gd[0] ||
        gd[0] > nb)
        return bad("want F (A, S, *R, n_col) c128, Y (A, n_pg, *R, n_b, n_c) c128, gidx (rows, n_c) s32, "
                   "row_of (rows,) s32 with rows <= n_b and start () s32");
    // F's L batch axes read as (A, S, *R): A, S (F) / n_pg (Y) and inner = prod(R).
    const size_t L = fd.size() - 1;
    const long long A = L >= 1 ? fd[0] : 1, S = L >= 2 ? fd[1] : 1, n_pg = L >= 2 ? yd[1] : 1;
    long long inner = 1;
    for (size_t i = 2; i < L; ++i) {
        if (fd[i] != yd[i]) return bad("F and Y trailing batch dimensions differ");
        inner *= fd[i];
    }
    if ((L >= 1 && yd[0] != A) || n_pg > S) return bad("want Y (A, n_pg <= S, *R, n_b, n_c)");
    const long long planes = A * n_pg * inner;
    if (planes == 0) return ffi::Error::Success();
    const Built* k = nullptr;
    // ns carries (c1, occupied rows): the passes' trip counts and the staging are
    // compile-time, so every index divisor is a constant.  A kconv call's table is fixed
    // for its run, so this is one image per run, as keying on the shape alone was.
    const int64_t row_cap = std::max<int64_t>(1, gd[0]);
    ffi::Error e = build(10, static_cast<int>(nb), static_cast<int>(nc), static_cast<int>(b1),
                         static_cast<int>(c1 | (row_cap << 8)), false, mathdx_root, cubin_dir, &k);
    if (!e.success()) return e;
    PlaneGather g{static_cast<const int*>(gidx.untyped_data()), static_cast<const int*>(row_of.untyped_data()),
                  static_cast<const int*>(start.untyped_data()), gd[0], fd[fd.size() - 1], planes, S, n_pg,
                  inner};
    const void* fp = F.untyped_data();
    void* yp = Y->untyped_data();
    void* args[] = {(void*)&fp, (void*)&yp, (void*)&g};
    long long groups = (planes + k->rb - 1) / k->rb;
    if (k->grid_cap > 0) groups = std::min(groups, k->grid_cap);
    const unsigned blocks = static_cast<unsigned>(std::min<long long>(groups, 2147483647LL));
    CUresult cr = driver_api().LaunchKernel(k->fn, blocks, 1, 1, k->threads, 1, 1, static_cast<unsigned>(k->smem),
                                            reinterpret_cast<CUstream>(stream), args, nullptr);
    if (cr != CUDA_SUCCESS) return fail("cuLaunchKernel", err_string(cr));
    return ffi::Error::Success();
}

}  // namespace lorrax_ffi::kconv_mathdx

// Non-blocking background disk-cache pre-warm C hooks called from ffi/fft.py at factory
// construction so NVRTC compiles overlap XLA compilation and peer ranks compile distinct cubins.
extern "C" void lrx_kconv_prewarm_grid(int dev, int mode, int nkx, int nky, int nkz, int ns,
                                       const char* mathdx_root, const char* cubin_dir) {
    if (!mathdx_root || !cubin_dir || !*mathdx_root || !*cubin_dir) return;
    lorrax_ffi::kconv_mathdx::DevProps dp{};
    std::string why;
    if (!lorrax_ffi::kconv_mathdx::get_dev_props(dev, &dp, &why)) return;
    lorrax_ffi::kconv_mathdx::enqueue_siblings(dp, mode, true, nkx, nky, nkz, ns, mathdx_root, cubin_dir);
}

extern "C" void lrx_kconv_prewarm_plane(int dev, int nb, int nc, int b1, int c1, int rows,
                                        const char* mathdx_root, const char* cubin_dir) {
    if (!mathdx_root || !cubin_dir || !*mathdx_root || !*cubin_dir) return;
    lorrax_ffi::kconv_mathdx::DevProps dp{};
    std::string why;
    if (!lorrax_ffi::kconv_mathdx::get_dev_props(dev, &dp, &why)) return;
    const int row_cap = rows > 0 ? rows : 1;
    lorrax_ffi::kconv_mathdx::enqueue_one(dp, 10, nb, nc, b1, c1 | (row_cap << 8),
                                          c1 | (row_cap << 8), 0, mathdx_root, cubin_dir, /*urgent=*/true);
}

extern "C" void lrx_kconv_prewarm_drain() {
    lorrax_ffi::kconv_mathdx::PrewarmPool::instance().drain();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxPairCudaFfi, lorrax_ffi::kconv_mathdx::PairDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxPlaneCudaFfi, lorrax_ffi::kconv_mathdx::PlaneDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .RemainingArgs()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxParentCudaFfi, lorrax_ffi::kconv_mathdx::ParentDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .RemainingArgs()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("centroid_major")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

#define LRX_KCONV_GRID_ATTRS                     \
    .Attr<int64_t>("nkx")                         \
    .Attr<int64_t>("nky")                         \
    .Attr<int64_t>("nkz")                         \
    .Attr<double>("scale")

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadCudaFfi, lorrax_ffi::kconv_mathdx::KleadConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadUnfoldCudaFfi, lorrax_ffi::kconv_mathdx::KleadUnfoldConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp
        .Arg<xla::ffi::AnyBuffer>()   // Gt
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // V (R space)
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadLorentzCudaFfi, lorrax_ffi::kconv_mathdx::KleadLorentzConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp
        .Arg<xla::ffi::AnyBuffer>()   // Gt
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // V (nk, mx, nA, my, nB), R space
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale_g")
        .Attr<double>("scale_f")
        .Attr<double>("mult")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

// The row-map targets: the same kernels with the kout operand (full-k row k
// stored at kout[k], -1 = not stored).  The two targets above are the previous
// contract (every k stored) for older source trees on this library.
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadUnfoldRowsCudaFfi, lorrax_ffi::kconv_mathdx::KleadUnfoldRowsConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp
        .Arg<xla::ffi::AnyBuffer>()   // Gt
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // kout
        .Arg<xla::ffi::AnyBuffer>()   // V (R space)
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadUnfoldBlockCudaFfi, lorrax_ffi::kconv_mathdx::KleadUnfoldBlockConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp
        .Arg<xla::ffi::AnyBuffer>()   // Gt (unread when conj_src)
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // kout
        .Arg<xla::ffi::AnyBuffer>()   // V (R space)
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<int64_t>("conj_src")    // 1: the antiunitary partner is conj(Gp); Gt unread
        .Attr<int64_t>("spin_block")  // d: store the (d x d) output spin block at (a0, b0); 0 = all
        .Attr<int64_t>("a0")
        .Attr<int64_t>("b0")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadUnfoldXBlockCudaFfi, lorrax_ffi::kconv_mathdx::KleadUnfoldXBlockConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp ([B,] np, ml, nl)
        .Arg<xla::ffi::AnyBuffer>()   // Gt (unread when conj_src & 1)
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // kout
        .Arg<xla::ffi::AnyBuffer>()   // V (R space) or Wp (fused Mode 9->7)
        .RemainingArgs()              // [live] or [Wt, wrow, wtrs, wlsrc, wrsrc, wmph, wnph, wspin_l, wspin_r[, live]]
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<int64_t>("conj_src")    // bit0: G partner conj(Gp); bits1..2: W conj_trs (0=Wt,1=conj_row,2=conj_src)
        .Attr<int64_t>("x0")          // the stored x block: rows r in [0, xn*bx) are the left
        .Attr<int64_t>("bx")          //   centroids (r / bx)*xs + x0 + r % bx; bx = 0: every x
        .Attr<int64_t>("xs")
        .Attr<int64_t>("xn")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadUnfoldKfCudaFfi, lorrax_ffi::kconv_mathdx::KleadUnfoldKfConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp ([B,] np, ml, nl)
        .Arg<xla::ffi::AnyBuffer>()   // Gt (unread when conj_src & 1)
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // kout
        .Arg<xla::ffi::AnyBuffer>()   // V (R space) or Wp (fused Mode 9->7)
        .Arg<xla::ffi::AnyBuffer>()   // lkf (ml/ns, nk, ns) s32: lsrc k-fastest
        .Arg<xla::ffi::AnyBuffer>()   // rkf (nl/ns, nk, ns) s32: rsrc k-fastest
        .RemainingArgs()              // [live] or [Wt, wrow, wtrs, wlsrc, wrsrc, wmph, wnph, wspin_l, wspin_r[, live]]
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<int64_t>("conj_src")
        .Attr<int64_t>("x0")
        .Attr<int64_t>("bx")
        .Attr<int64_t>("xs")
        .Attr<int64_t>("xn")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadLorentzRowsCudaFfi, lorrax_ffi::kconv_mathdx::KleadLorentzRowsConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp
        .Arg<xla::ffi::AnyBuffer>()   // Gt
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // kout
        .Arg<xla::ffi::AnyBuffer>()   // V (nk, mx, nA, my, nB), R space
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale_g")
        .Attr<double>("scale_f")
        .Attr<double>("mult")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadLorentzConjCudaFfi, lorrax_ffi::kconv_mathdx::KleadLorentzConjConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp
        .Arg<xla::ffi::AnyBuffer>()   // Gt
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // kout
        .Arg<xla::ffi::AnyBuffer>()   // V (nk, mx, nA, my, nB), R space
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale_g")
        .Attr<double>("scale_f")
        .Attr<double>("mult")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<int64_t>("conj_src")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadLorentzWParentCudaFfi, lorrax_ffi::kconv_mathdx::KleadLorentzWParentConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gp
        .Arg<xla::ffi::AnyBuffer>()   // Gt
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // kout
        .Arg<xla::ffi::AnyBuffer>()   // Wp (nq_irr, mx*nA, my*nB): the interaction's parent tile
        .Arg<xla::ffi::AnyBuffer>()   // Wt (its partner tile, pair_transpose)
        .Arg<xla::ffi::AnyBuffer>()   // wrow
        .Arg<xla::ffi::AnyBuffer>()   // wtrs
        .Arg<xla::ffi::AnyBuffer>()   // wlsrc
        .Arg<xla::ffi::AnyBuffer>()   // wrsrc
        .Arg<xla::ffi::AnyBuffer>()   // wmph
        .Arg<xla::ffi::AnyBuffer>()   // wnph
        .Arg<xla::ffi::AnyBuffer>()   // wspin_l (nk, nA, nA)
        .Arg<xla::ffi::AnyBuffer>()   // wspin_r (nk, nB, nB)
        .OptionalArg<xla::ffi::AnyBuffer>()   // live (s32 [2]): a padded pass's live window rows [lo, hi)
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale_g")
        .Attr<double>("scale_f")
        .Attr<double>("mult")
        .Attr<double>("scale_w")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<int64_t>("conj_src")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KFftMathdxKleadUnfoldCudaFfi, lorrax_ffi::kconv_mathdx::KleadUnfoldFft,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()   // Wp (wedge tiles)
        .Arg<xla::ffi::AnyBuffer>()   // Wt (partner tiles; unread when conj_trs)
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin_l
        .Arg<xla::ffi::AnyBuffer>()   // spin_r
        .OptionalArg<xla::ffi::AnyBuffer>()   // live (s32 [2]): a padded pass's live window rows [lo, hi)
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_trs")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxChiUnfoldCudaFfi, lorrax_ffi::kconv_mathdx::KleadChiUnfold,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gv (raw-parent valence Green)
        .Arg<xla::ffi::AnyBuffer>()   // Gvt (its partner tiles; unread when conj_trs = 2)
        .Arg<xla::ffi::AnyBuffer>()   // Gc (raw-parent conduction Green)
        .Arg<xla::ffi::AnyBuffer>()   // Gct
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // alpha (n_out,)
        .Arg<xla::ffi::AnyBuffer>()   // acc (n_out, nk, mx, my) aliased to the result, or the write placeholder
        .OptionalArg<xla::ffi::AnyBuffer>()   // live (s32 [2]): a padded pass's live window rows [lo, hi)
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("si")
        .Attr<int64_t>("conj_trs")
        .Attr<int64_t>("complete")
        .Attr<int64_t>("scratch_bytes")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxChiUnfoldQCudaFfi, lorrax_ffi::kconv_mathdx::KleadChiUnfoldQ,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gv (raw-parent valence Green)
        .Arg<xla::ffi::AnyBuffer>()   // Gvt (its partner tiles; unread when conj_trs = 2)
        .Arg<xla::ffi::AnyBuffer>()   // Gc (raw-parent conduction Green)
        .Arg<xla::ffi::AnyBuffer>()   // Gct
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // alpha (1,)
        .Arg<xla::ffi::AnyBuffer>()   // qsel (nsel,) s32: the stored q rows
        .OptionalArg<xla::ffi::AnyBuffer>()   // live (s32 [2]): a padded pass's live window rows [lo, hi)
        .Ret<xla::ffi::AnyBuffer>()   // y (1, nsel, mx, my)
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("si")
        .Attr<double>("sf")
        .Attr<int64_t>("conj_trs")
        .Attr<int64_t>("complete")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxChiVertexCudaFfi, lorrax_ffi::kconv_mathdx::KleadChiVertex,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Gv (raw-parent lower Green quadrant)
        .Arg<xla::ffi::AnyBuffer>()   // Gvt
        .Arg<xla::ffi::AnyBuffer>()   // Gc (raw-parent upper Green quadrant; the vertices act on it)
        .Arg<xla::ffi::AnyBuffer>()   // Gct
        .Arg<xla::ffi::AnyBuffer>()   // row
        .Arg<xla::ffi::AnyBuffer>()   // trs
        .Arg<xla::ffi::AnyBuffer>()   // lsrc
        .Arg<xla::ffi::AnyBuffer>()   // rsrc
        .Arg<xla::ffi::AnyBuffer>()   // mph
        .Arg<xla::ffi::AnyBuffer>()   // nph
        .Arg<xla::ffi::AnyBuffer>()   // spin
        .Arg<xla::ffi::AnyBuffer>()   // alpha (n_out,)
        .Arg<xla::ffi::AnyBuffer>()   // sgn_c (nk,) f64: the Gc operand's per-k sign (read when signed_c)
        .Arg<xla::ffi::AnyBuffer>()   // acc (na*nb*n_out, nk, mx, my), aliased to the result
        .OptionalArg<xla::ffi::AnyBuffer>()   // live (s32 [2]): a padded pass's live window rows [lo, hi)
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("si")
        .Attr<int64_t>("conj_trs")
        .Attr<int64_t>("scratch_bytes")
        .Attr<int64_t>("signed_c")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<int64_t>("na")
        .Attr<int64_t>("nb")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KFftMathdxKleadCudaFfi, lorrax_ffi::kconv_mathdx::KleadFft,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<int64_t>("forward")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKminorCudaFfi, lorrax_ffi::kconv_mathdx::KminorConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<int64_t>("out_layout")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KFftMathdxKminorCudaFfi, lorrax_ffi::kconv_mathdx::KminorFft,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        LRX_KCONV_GRID_ATTRS
        .Attr<int64_t>("forward")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PlaneFftGatherMathdxCudaFfi, lorrax_ffi::kconv_mathdx::PlaneFftGather,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nb")
        .Attr<int64_t>("nc")
        .Attr<int64_t>("b1")
        .Attr<int64_t>("c1")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));
