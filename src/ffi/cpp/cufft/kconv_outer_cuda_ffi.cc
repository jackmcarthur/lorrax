// kconv_outer_cuda_ffi.cc -- the k-convolution family's outer-product load (the BSE W term).
//
//   U[k,a,x,b,y] = s * FFT_k( IFFT_k T[.,a,x,b,y] * V[x,y,k] ),   V k-MINOR (the W_R tile as built)
//   T[k,a,x,b,y] = sum_K L[k,a,x,K] * R[k,K,b,y]          (formed on the load, never stored)
//                  (conj(R) with the attribute conj_r = 1: the BSE right leg is conj(psi_v),
//                   read from psi_v itself, so no conjugated copy is made)
//
// Mode 2 of kconv_mathdx_cuda_ffi.cc (the k-leading stored-kernel convolution on the k-box
// stage) with its T operand replaced by the rank-K sum the BSE encode builds.  The BSE T is
// 2.15 GB per rank per trial on CrI3 8x8 (mu 1448 at P4) and its encode has K = min(n_c, n_v)
// (8 to 14): a ZGEMM that writes T to HBM at ~7 flop/B, which the convolution then reads back.
// Here T exists only in shared memory.  The transforms, the kernel multiply and the scaled
// store are mode 2's (kbox_stage.cuh transform3, the family's lrx_mul, the store-side scale).
// The K sum runs on the fp64 tensor cores (mma.m8n8k4.f64) as Re += Lr Rr - Li Ri,
// Im += Lr Ri + Li Rr per 4-wide K chunk, in K order: measured bit for bit equal to XLA's
// batched ZGEMM of the same contraction (A100, cuBLAS DMMA), so U equals the XLA encode +
// mode 2 chain exactly (BSEMAX, 2026-09-26).
//
// Tile.  A block holds 64 columns: an 8 x 8 box of (x, y) at one (a, b), one m8n8 block per k.
// Warp w forms T at k = w, w + 16, ...: each lane reads one complex L[k, a, x0 + lane/4, K]
// and one R[k, K, b, y0 + lane/4] per chunk straight from global memory (the legs, ~12 MB
// each, are L2-resident; no shared staging), so shared memory is the k-box bank alone and two
// 512-thread blocks share an A100 SM.  A work item is (y block, b, group of (x block, a)
// pairs); the na x nb visits of one V tile are adjacent in time (a fastest inside an item, b
// fastest across items), so V leaves HBM about once and U is written once.
//
// Measured alternatives (CrI3 per-rank shape, warm, A100; runs/CrI3/500_bsemax_20260926):
// an fp64-FMA load with the R leg register-resident (one thread per (k, y)) ran 5.44-6.4 ms
// against this arm's 4.70 ms (25% occupancy); a 4 x 8 tile at four blocks/SM 5.32 ms.
//
// Limits (named refusals; ffi.fft.klead_outer_refusal mirrors them and routes such a shape to
// the unfused chain): the 64-column bank in opt-in shared memory, every axis <= 40 (the fp64
// cuFFTDx thread FFT), K a multiple of 4 (the kconv call zero-pads), complex128 only.
//
// The NVRTC build, the disk cache and the version keying are common/rtc_build.h's, exactly
// as the family's (the same mathdx toolchain headers enter the key).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>

#include "../common/mkl_thread_pin.h"
#include "../common/rtc_build.h"
#include "kbox_stage.cuh"          // host half: Geometry
#include "kbox_stage_src.h"        // the same file as text, embedded into the NVRTC program

#include <cuda.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace lorrax_ffi::kconv_outer {

namespace ffi = ::xla::ffi;

static constexpr int kAxisMax = 40;        // cuFFTDx fp64 thread-FFT limit
static constexpr int kThreads = 512;       // 16 warps; one line per thread in each axis pass
static constexpr int kTile = 8;            // the m8n8 block: 8 x rows by 8 y columns

struct OuterGeo {                          // the embedded source declares the same struct
    long long na, mx, nb, my;              // U (nk, na, mx, nb, my)
    long long nxb, nyb;                    // x blocks, y blocks
    long long ngrp, per;                   // (x block, a) groups per (y block, b), pairs per group
    long long items;                       // nyb * nb * ngrp
    double scale;
    int conj_r;                            // 1: the load reads conj(R) (the BSE right leg is conj(psi))
};

static ffi::Error fail(const char* where, const std::string& detail,
                       ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
    std::ostringstream os;
    os << "kconv_outer (fused outer-product k-convolution): " << where << " failed -- " << detail;
    return ffi::Error(code, os.str());
}

static const char* kOuterSrc = R"__lrx__(
#include <cufftdx.hpp>
typedef double lrx_real;
struct __align__(16) lrx_c2 { double x, y; };
#include "kbox_stage.cuh"

struct OuterGeo {
    long long na, mx, nb, my;
    long long nxb, nyb;
    long long ngrp, per;
    long long items;
    double scale;
    int conj_r;
};

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NK = NX * NY * NZ;
constexpr int KK = LRX_K, XB = 8, YB = 8, TR = XB * YB, NWARP = LRX_THREADS / 32;
static_assert(KK % 4 == 0, "K is a multiple of the m8n8k4 chunk (the kconv call zero-pads)");
using GK = lrx_kbox::Geo<NX, NY, NZ>;

// The family's kernel multiply (kconv_mathdx_cuda_ffi.cc lrx_mul), spelled identically.
__device__ __forceinline__ lrx_c2 lrx_mul(lrx_c2 a, lrx_c2 b) {
    lrx_c2 z = {a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x};
    return z;
}
#if LRX_VREAL
using lrx_v_t = double;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, double b) {
    lrx_c2 z = {a.x * b, a.y * b};
    return z;
}
#else
using lrx_v_t = lrx_c2;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, lrx_c2 b) {
    return lrx_mul(a, b);
}
#endif

// D += A B: A 8x4 row (lane: row lane/4, col lane%4), B 4x8 col (lane: row lane%4, col lane/4),
// D 8x8 (lane: row lane/4, cols 2(lane%4) + {0, 1}).  On the fp64 tensor cores, or (LRX_FMA, the
// ksum=1 build, kept buildable) the same fragment contract on the FP64 FMA pipe, as the decode.
#if LRX_FMA
__device__ __forceinline__ void lrx_dmma(double& d0, double& d1, double a, double b) {
    const int l = threadIdx.x & 31, r = l >> 2, c0 = 2 * (l & 3);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const double aq = __shfl_sync(0xffffffffu, a, r * 4 + q);
        const double b0 = __shfl_sync(0xffffffffu, b, c0 * 4 + q);
        const double b1 = __shfl_sync(0xffffffffu, b, (c0 + 1) * 4 + q);
        d0 = fma(aq, b0, d0);
        d1 = fma(aq, b1, d1);
    }
}
#else
__device__ __forceinline__ void lrx_dmma(double& d0, double& d1, double a, double b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+d"(d0), "+d"(d1) : "d"(a), "d"(b));
}
#endif

extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_MINB) lrx_kconv_outer(
    const lrx_c2* __restrict__ L, const lrx_c2* __restrict__ R, const lrx_v_t* __restrict__ V,
    lrx_c2* __restrict__ U, OuterGeo g) {
    extern __shared__ lrx_c2 bank[];
    using namespace cufftdx;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int gr = lane >> 2, tg = lane & 3;
    const long long ucols = g.na * g.mx * g.nb * g.my;           // U columns per k
    const long long rk = g.nb * g.my;                             // R stride between K rows
    const long long pairs = g.na * g.nxb;
    // 32-bit offsets from per-tile 64-bit bases: every operand holds < 2^31 elements (the handler
    // checks), so only the bases need 64 bits -- fewer live registers at the 64-register cap.
    const int kl = (int)(g.na * g.mx * KK), ku = (int)ucols;
    const int nbmy = (int)(g.nb * g.my), rkk = (int)rk;
    for (long long it = blockIdx.x; it < g.items; it += gridDim.x) {
        const long long grp = it % g.ngrp, yb_ = it / g.ngrp;
        const int b = (int)(yb_ % g.nb), y0 = (int)(yb_ / g.nb) * YB;
        const int ylim = min(YB, (int)g.my - y0);
        const bool yok = gr < ylim;
        const double2* rb = reinterpret_cast<const double2*>(R + (long long)b * g.my + y0 + gr);
        const long long p0 = grp * g.per, p1 = min(pairs, p0 + g.per);
        for (long long p = p0; p < p1; ++p) {
            const int a = (int)(p % g.na), x0 = (int)(p / g.na) * XB;
            const int xlim = min(XB, (int)g.mx - x0);
            const bool xok = gr < xlim;
            const double2* lb = reinterpret_cast<const double2*>(L + ((long long)a * g.mx + x0 + gr) * KK);
            // Load: T[k, a, x, b, y] = sum_K L[k, a, x, K] R[k, K, b, y] on the tensor cores.  With
            // conj_r the pair (-Li)(-Ri) is spelled Li Ri: IEEE products ignore a shared sign flip.
            for (int k = warp; k < NK; k += NWARP) {
                const double2* lp = lb + k * kl;
                const double2* rp = rb + k * KK * rkk;
                double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
#pragma unroll
                for (int h = 0; h < KK / 4; ++h) {
                    const int q = 4 * h + tg;
                    const double2 lv = xok ? __ldg(lp + q) : make_double2(0.0, 0.0);
                    const double2 rv = yok ? __ldg(rp + q * rkk) : make_double2(0.0, 0.0);
                    lrx_dmma(re0, re1, lv.x, rv.x);
                    if (g.conj_r) {
                        lrx_dmma(re0, re1, lv.y, rv.y);
                        lrx_dmma(im0, im1, lv.x, -rv.y);
                    } else {
                        lrx_dmma(re0, re1, -lv.y, rv.y);
                        lrx_dmma(im0, im1, lv.x, rv.y);
                    }
                    lrx_dmma(im0, im1, lv.y, rv.x);
                }
                lrx_c2 v0, v1;
                v0.x = re0; v0.y = im0; v1.x = re1; v1.y = im1;
                bank[(gr * YB + 2 * tg) * GK::RS + GK::at(k)] = v0;
                bank[(gr * YB + 2 * tg + 1) * GK::RS + GK::at(k)] = v1;
            }
            __syncthreads();
            lrx_kbox::transform3<NX, NY, NZ, TR, LRX_SM, fft_direction::inverse>(bank);
            // Mid: the stored kernel V[x, y, k] (R space, k-MINOR: the caller's W_R tile as it is
            // built, no transpose), mode 2's KernMid product.  k runs fastest across threads, so a
            // warp reads 32 consecutive k of one (x, y) and walks one bank column.
            const lrx_v_t* vb = V + ((long long)x0 * g.my + y0) * NK;
            for (int i = threadIdx.x; i < TR * NK; i += blockDim.x) {
                const int k = i % NK, j = i / NK, xi = j / YB, yi = j % YB;
                if (xi < xlim && yi < ylim) {
                    lrx_c2* e = bank + j * GK::RS + GK::at(k);
                    *e = lrx_vmul(*e, vb[(xi * (int)g.my + yi) * NK + k]);
                }
            }
            __syncthreads();
            lrx_kbox::transform3<NX, NY, NZ, TR, LRX_SM, fft_direction::forward>(bank);
            // Store: mode 2's RowStore (v * scale), U k-leading (nk, na, mx, nb, my).
            lrx_c2* ub = U + (((long long)a * g.mx + x0) * g.nb + b) * g.my + y0;
            for (int i = threadIdx.x; i < TR * NK; i += blockDim.x) {
                const int j = i % TR, k = i / TR, xi = j / YB, yi = j % YB;
                if (xi < xlim && yi < ylim) {
                    const lrx_c2 v = bank[j * GK::RS + GK::at(k)];
                    lrx_c2 w;
                    w.x = v.x * g.scale;
                    w.y = v.y * g.scale;
                    ub[k * ku + xi * nbmy + yi] = w;
                }
            }
            __syncthreads();
        }
    }
}
)__lrx__";

using rtc::DriverApi;
using rtc::driver_api;
using rtc::err_string;

struct Built {
    CUfunction fn = nullptr;
    int smem = 0, minb = 1, sms = 0, l2_bytes = 0, threads = kThreads, reg_mode = 0, bt_reg = 1;
};
using Key = std::tuple<CUcontext, int, int, int, int, int, int>;   // ctx, nkx, nky, nkz, K, fma, vreal
static std::mutex g_mu;
static std::map<Key, Built> g_cache;
static std::map<Key, std::string> g_fail;

static ffi::Error build(int nkx, int nky, int nkz, int K, int fma, int vreal, std::string_view mathdx_root,
                        std::string_view cubin_dir, const Built** out) {
    const DriverApi& api = driver_api();
    if (!api.ok) return fail("driver-api resolve", api.err);
    CUcontext ctx = nullptr;
    CUresult cr = api.CtxGetCurrent(&ctx);
    if (cr != CUDA_SUCCESS || ctx == nullptr) {
        if (cudaFree(nullptr) != cudaSuccess) return fail("context bind", "cudaFree(0)");
        cr = api.CtxGetCurrent(&ctx);
        if (cr != CUDA_SUCCESS || ctx == nullptr) return fail("cuCtxGetCurrent", err_string(cr));
    }
    const Key key{ctx, nkx, nky, nkz, K, fma, vreal};
    std::lock_guard<std::mutex> lock(g_mu);
    if (auto it = g_cache.find(key); it != g_cache.end()) { *out = &it->second; return ffi::Error::Success(); }
    if (auto it = g_fail.find(key); it != g_fail.end()) return fail("kernel build (cached failure)", it->second);
    auto sticky = [&](const char* where, const std::string& why,
                      ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
        g_fail.emplace(key, std::string(where) + " -- " + why);
        return fail(where, why, code);
    };
    int dev = 0, cc_major = 0, cc_minor = 0, smem_optin = 0, smem_sm = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return sticky("device attributes", "cudaDeviceGetAttribute");
    if (cc_major < 8)
        return sticky("GATE mathdx-kconv-outer-arch", "got sm_" + std::to_string(cc_major * 10 + cc_minor) +
                      "; want sm_80+ (fp64 mma.m8n8k4); fix: none here -- the router keeps the unfused chain",
                      ffi::ErrorCode::kFailedPrecondition);
    const lrx_kbox::Geometry geo{nkx, nky, nkz};
    const long long smem = static_cast<long long>(kTile) * kTile * geo.rs() * 16;
    if (smem > smem_optin) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-outer-tile: got k-grid (" << nkx << "," << nky << "," << nkz << ") whose "
           << kTile * kTile << "-column bank needs " << smem << " B; want <= " << smem_optin << " B of opt-in "
              "shared memory; why: the load forms one 8 x 8 block per k in a resident k-box tile; fix: none "
              "here -- ffi.fft.klead_outer_refusal routes such a grid to the unfused encode + mode 2 chain";
        return sticky("tile", os.str(), ffi::ErrorCode::kInvalidArgument);
    }
    const int minb = std::max(1, std::min<int>(2, static_cast<int>(smem_sm / (smem + 1024))));
    std::string why;
    const std::string cuda_inc = rtc::toolkit_include(&why);
    if (cuda_inc.empty()) return sticky("CUDA toolkit headers for NVRTC", why);
    const std::string root(mathdx_root);
    if (!rtc::exists(root + "/include/cufftdx.hpp"))
        return sticky("GATE mathdx-headers", "got no cufftdx.hpp under " + root + "/include; want the "
                      "nvidia-mathdx wheel; fix: pip install nvidia-mathdx", ffi::ErrorCode::kFailedPrecondition);
    rtc::Program prog;
    prog.src = kOuterSrc;
    prog.name = "lrx_kconv_outer.cu";
    prog.headers = {{kbox::kHeaderName, kbox::kHeaderSrc}};
    prog.defs = {
        "--std=c++17", "--device-as-default-execution-space", "--generate-line-info",
        "--gpu-architecture=sm_" + std::to_string(cc_major) + std::to_string(cc_minor),
        "-DLRX_NX=" + std::to_string(nkx), "-DLRX_NY=" + std::to_string(nky), "-DLRX_NZ=" + std::to_string(nkz),
        "-DLRX_K=" + std::to_string(K), "-DLRX_THREADS=" + std::to_string(kThreads),
        "-DLRX_MINB=" + std::to_string(minb), "-DLRX_SM=" + std::to_string(cc_major * 100 + cc_minor * 10),
        "-DLRX_FMA=" + std::to_string(fma), "-DLRX_VREAL=" + std::to_string(vreal)};
    rtc::mathdx_toolchain(root, cuda_inc, "cufftdx", &prog);
    prog.kernel = "lrx_kconv_outer";
    std::string missing;
    const std::string key_hex = rtc::hex16(rtc::key(prog, &missing));
    const std::string dir(missing.empty() ? std::string(cubin_dir) : std::string());
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/kconv_outer_" << nkx << "x" << nky << "x" << nkz << "_K" << K
             << (vreal ? "_vr" : "") << "_sm" << cc_major << cc_minor << "_" << key_hex << ".cubin";
        path = name.str();
    }
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &err)) return sticky(where.c_str(), err);
    Built b;
    b.fn = img.fn;
    b.smem = static_cast<int>(smem);
    b.minb = minb;
    b.sms = sms;
    cr = api.FuncSetAttribute(b.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, b.smem);
    if (cr != CUDA_SUCCESS) return sticky("cuFuncSetAttribute", err_string(cr));
    if (mklpin::announce_here() || mklpin::debug_print_here()) {
        std::fprintf(stderr, "[kconv_outer] %s kgrid=(%d,%d,%d) K=%d %s sm_%d%d in %.1f ms (8x8 tile, %d threads, "
                     "%d blocks/SM, smem=%d B, cubin %s)\n",
                     img.from_disk ? "disk-cache hit" : "NVRTC built", nkx, nky, nkz, K, fma ? "fma" : "dmma",
                     cc_major, cc_minor, img.ms,
                     kThreads, minb, b.smem,
                     path.empty() ? "not cached (no cubin_dir)"
                                  : (img.from_disk ? path.c_str() : (img.stored ? "stored" : "store FAILED")));
    }
    *out = &(g_cache[key] = b);
    return ffi::Error::Success();
}

// L (nk, na, mx, K), R (nk, K, nb, my), V (mx, my, nk) -> U (nk, na, mx, nb, my), complex128.
static ffi::Error KleadOuterConvImpl(cudaStream_t stream, ffi::AnyBuffer L, ffi::AnyBuffer R, ffi::AnyBuffer V,
                                     ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz,
                                     double scale, int64_t conj_r, int64_t ksum, std::string_view mathdx_root,
                                     std::string_view cubin_dir) {
    auto bad = [](const std::string& why) { return fail("klead outer conv", why, ffi::ErrorCode::kInvalidArgument); };
    if (ksum != 0 && ksum != 1) return bad("ksum must be 0 (fp64 tensor cores) or 1 (fp64 FMA)");
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis in [1, " << kAxisMax << "] (the fp64 cuFFTDx thread-FFT limit)";
        return bad(os.str());
    }
    const auto C = ffi::DataType::C128;
    const auto F = ffi::DataType::F64;
    if (L.element_type() != C || R.element_type() != C || U->element_type() != C ||
        (V.element_type() != C && V.element_type() != F))
        return bad("operands L, R, U must be complex128 and V must be complex128 or float64");
    const int vreal = V.element_type() == F ? 1 : 0;
    const int64_t nk = nkx * nky * nkz;
    auto ld = L.dimensions(), rd = R.dimensions(), vd = V.dimensions(), ud = U->dimensions();
    if (ld.size() != 4 || rd.size() != 4 || vd.size() != 3 || ud.size() != 5)
        return bad("want L (nk,na,mx,K), R (nk,K,nb,my), V (mx,my,nk), U (nk,na,mx,nb,my)");
    const int64_t na = ld[1], mx = ld[2], K = ld[3], nb = rd[2], my = rd[3];
    if (ld[0] != nk || rd[0] != nk || rd[1] != K || vd[0] != mx || vd[1] != my || vd[2] != nk ||
        ud[0] != nk || ud[1] != na || ud[2] != mx || ud[3] != nb || ud[4] != my)
        return bad("want L (nk,na,mx,K), R (nk,K,nb,my), V (mx,my,nk), U (nk,na,mx,nb,my) with nk = nkx*nky*nkz");
    if (K < 4 || K % 4) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-outer-rank: got K=" << K << "; want a positive multiple of 4 (the m8n8k4 "
              "chunk); fix: ffi.fft.make_local_kconv_klead_outer zero-pads the legs";
        return bad(os.str());
    }
    if (na * mx * nb * my == 0) return ffi::Error::Success();
    if (nk * na * mx * nb * my >= (int64_t(1) << 31) || nk * na * mx * K >= (int64_t(1) << 31) ||
        nk * K * nb * my >= (int64_t(1) << 31))
        return bad("an operand holds >= 2^31 elements (the load's 32-bit offsets); split the call");
    const Built* k = nullptr;
    if (ffi::Error e = build(static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                             static_cast<int>(K), static_cast<int>(ksum), vreal, mathdx_root, cubin_dir, &k);
        !e.success())
        return e;
    OuterGeo g{};
    g.na = na; g.mx = mx; g.nb = nb; g.my = my;
    g.nxb = (mx + kTile - 1) / kTile;
    g.nyb = (my + kTile - 1) / kTile;
    // Groups of (x block, a) pairs per (y block, b): about eight resident waves of items, so
    // the last wave is short.
    const long long slots = static_cast<long long>(k->sms) * k->minb;
    const long long base = nb * g.nyb, pairs = na * g.nxb;
    g.ngrp = std::max(1LL, std::min(pairs, (8 * slots + base - 1) / base));
    g.per = (pairs + g.ngrp - 1) / g.ngrp;
    g.items = base * g.ngrp;
    g.scale = scale;
    g.conj_r = conj_r ? 1 : 0;
    const void* lp = L.untyped_data();
    const void* rp = R.untyped_data();
    const void* vp = V.untyped_data();
    void* up = U->untyped_data();
    void* args[] = {(void*)&lp, (void*)&rp, (void*)&vp, (void*)&up, (void*)&g};
    const long long blocks = std::min(g.items, 2147483647LL);
    CUresult cr = driver_api().LaunchKernel(k->fn, static_cast<unsigned>(blocks), 1, 1, kThreads, 1, 1,
                                            static_cast<unsigned>(k->smem), reinterpret_cast<CUstream>(stream),
                                            args, nullptr);
    if (cr != CUDA_SUCCESS) return fail("cuLaunchKernel", err_string(cr));
    return ffi::Error::Success();
}

// The tensor-core target (every source tree calls it) and the A/B target that takes the K-sum pipe.
static ffi::Error KleadOuterConv(cudaStream_t stream, ffi::AnyBuffer L, ffi::AnyBuffer R, ffi::AnyBuffer V,
                                 ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz,
                                 double scale, int64_t conj_r, std::string_view mathdx_root,
                                 std::string_view cubin_dir) {
    return KleadOuterConvImpl(stream, L, R, V, U, nkx, nky, nkz, scale, conj_r, 0, mathdx_root, cubin_dir);
}
static ffi::Error KleadOuterConvKsum(cudaStream_t stream, ffi::AnyBuffer L, ffi::AnyBuffer R, ffi::AnyBuffer V,
                                     ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz,
                                     double scale, int64_t conj_r, int64_t ksum, std::string_view mathdx_root,
                                     std::string_view cubin_dir) {
    return KleadOuterConvImpl(stream, L, R, V, U, nkx, nky, nkz, scale, conj_r, ksum, mathdx_root, cubin_dir);
}


// ---------------------------------------------------------------------------------------------
// The decode fused into the store (BSEC, 2026-09-26): U never reaches HBM.
//
//   A[k,c,b,y] = s * sum_{a,x} conj(Pc[k,c,a,x]) FFT_k( IFFT_k T[.,a,x,b,y] * V[x,y,k] )
//
// the first contraction of bse_stack_matvec._decode ((t, mu) first), on the outer load's tile:
// after the forward transform each warp folds its k columns into registers, A[k, c, nu] +=
// conj(Pc)[c, mu] U[mu, nu] on the fp64 tensor cores, over the (a, x block) pairs of one
// (b, y block) item.  The (s, nu) contraction with Pv stays main's einsum (the caller's).
//
// Work: an item's pairs are cut into ngrp phases of `per` pairs; the combos (phase, item) are
// dealt round robin in phase-major order to one resident block per SM, so the blocks of a wave
// sweep the same x window together and psi_c, L and the V tiles stay in L2.  A combo writes its
// scaled partial to its own slot; the combo that completes an item (a counter) sums the item's
// slots in phase order into A (nk, n_c, b, my): deterministic, no atomics on data, no waiting.
// The handler plans ngrp from the wave count, with the slots capped at 1/16 of U's bytes.
// Operands arrive in fragment order from the kconv call, so every warp load is 512 contiguous bytes
// and needs no predicate:
//   Lr  (na, nxb, NK, H, 8, 4)      lane (g, t) of chunk h at k:  L[k, a, 8 xb + g, 4h + t]
//   Rr  (nb, nyb, NK, H, 8, 4)      lane (g, t) of chunk h at k:  R[k, 4h + t, b, 8 yb + g]
//   Pcr (na, nxb, NK, MB, 2, 8, 4)  lane (g, t) of (mb, h) at k:  Pc[k, 8 mb + g, a, 8 xb + 4h + t]
// zero-padded past mx, my, n_c and K, so a padded cell of the tile holds T = 0 and adds 0.
//
// Ping-pong (BSEPP, 2026-09-27).  Two groups of 8 warps, two banks.  Group g convolves the
// combo's pairs p0 + 2s + g into bank g -- load (T on DMMA, K chunks in order, as the U arm),
// inverse transform3, Mid, forward transform3 -- on its own named barrier, so one group's
// barrier waits and L2 latency are covered by the other group's issue.  The decode keeps one
// owner per accumulator: warp w holds A at k = w + 16 kk (all c blocks), as with one group, and
// each group decodes both banks for its own k in pair order (bank 0, then bank 1).  Every
// accumulator therefore sums the same products in the same order as the one-group kernel
// (bitwise), and the accumulator stays NK * MB * 8 * 8 complex per block (128 KB at 8x8, n_c 14),
// half the register file: one block per SM.  Hand-off per step s on named barriers (arrive by
// the producer, sync by the consumer, 512 threads):
//   FULL g   group g's forward transform of bank g is done       (the other group then decodes it)
//   EMPTY g  the other group has decoded bank g                  (group g then loads into it)
//   VREADY   the staged V tile is complete (staged arm only)
// An odd last pair runs on group 0 alone.  Group 1 starts its first load after group 0's first
// load, so the groups run offset by one phase; the hand-off keeps an offset of up to one bank
// decode without waits.
// V (the Mid's kernel) has two arms, chosen from the device's opt-in shared memory at build:
//   staged (LRX_VSTAGE = 1, the two banks plus one V tile fit: H100 and later at 8x8, A100 on
//          small grids): group 0 stages its pair's V tile by cp.async at the start of its step;
//          group 1 reads it when its pair has the same tile (consecutive pairs share one when
//          na is even, the BSE spinor case), else from L2;
//   L2     (LRX_VSTAGE = 0, A100 at 8x8): the Mid reads V[x, y, k] from L2, k fastest (512
//          contiguous bytes per warp), eight loads in flight per thread (four: 1% slower).
// The bank column of tile cell (x, y) is x*8 + (y ^ f(x)), f(x) = 3(x&1) + 4((x>>1)&1): the load's
// D-fragment stores and the decode's B-fragment reads then each hit 8 distinct 16-byte bank
// groups per phase (RS is 1 mod 8).  The transforms, Mid and the K sum are the U arm's, so A is
// main's contraction of the same U in a different summation order (round-off class).
static const char* kDecodeSrc = R"__lrx__(
#include <cufftdx.hpp>
typedef double lrx_real;
struct __align__(16) lrx_c2 { double x, y; };
#include "kbox_stage.cuh"

struct DecodeGeo {
    long long na, nxb, nxh, nb, nyb, mx, my, nc;
    long long pairs, items, per, combos;
    long long bt, t_groups, work, ngrp, n_chunks, chunk_pairs;
    long long l_stride, r_stride, a_stride;
    double scale;
};

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NK = NX * NY * NZ;
constexpr int KK = LRX_K, H = KK / 4, MB = LRX_MB, TR = 64, NWARP = LRX_THREADS / 32;
constexpr int GT = LRX_THREADS / 2, GW = NWARP / 2;   // threads and warps of one group
constexpr int KW = (NK + NWARP - 1) / NWARP;
constexpr unsigned SLOT = NK * MB * 64;            // one combo's partial, complex elements
static_assert(KK % 4 == 0, "K is a multiple of the m8n8k4 chunk (the kconv call zero-pads)");
static_assert(LRX_THREADS == 512, "two groups of 8 warps");
using GK = lrx_kbox::Geo<NX, NY, NZ>;

// Named barriers: 0 is __syncthreads; 1, 2 the groups; the rest the hand-off (512 threads).
constexpr int BAR_G = 1, BAR_FULL = 3, BAR_EMPTY = 5, BAR_GO = 8;
#if LRX_VSTAGE
constexpr int BAR_VREADY = 7;
#endif
__device__ __forceinline__ void bar_sync(int id, int n) {
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
struct GroupSync {
    int id;
    __device__ void operator()() const { bar_sync(id, GT); }
};

__device__ __forceinline__ lrx_c2 lrx_mul(lrx_c2 a, lrx_c2 b) {
    lrx_c2 z = {a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x};
    return z;
}
#if LRX_VREAL
using lrx_v_t = double;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, double b) {
    lrx_c2 z = {a.x * b, a.y * b};
    return z;
}
__device__ __forceinline__ double lrx_vzero() { return 0.0; }
__device__ __forceinline__ double lrx_vldg(const double* p) { return __ldg(p); }
#else
using lrx_v_t = lrx_c2;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, lrx_c2 b) {
    return lrx_mul(a, b);
}
__device__ __forceinline__ lrx_c2 lrx_vzero() { lrx_c2 z = {0.0, 0.0}; return z; }
__device__ __forceinline__ lrx_c2 lrx_vldg(const lrx_c2* p) {
    const double2 v = __ldg(reinterpret_cast<const double2*>(p));
    lrx_c2 z = {v.x, v.y};
    return z;
}
#endif
#if LRX_FMA
// The same m8n8k4 fragment contract on the FP64 FMA pipe (lane shuffles, fma in K order), for a
// GPU whose FP64 tensor-core rate does not beat its FMA rate; round-off class against DMMA.
__device__ __forceinline__ void lrx_dmma(double& d0, double& d1, double a, double b) {
    const int l = threadIdx.x & 31, r = l >> 2, c0 = 2 * (l & 3);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const double aq = __shfl_sync(0xffffffffu, a, r * 4 + q);
        const double b0 = __shfl_sync(0xffffffffu, b, c0 * 4 + q);
        const double b1 = __shfl_sync(0xffffffffu, b, (c0 + 1) * 4 + q);
        d0 = fma(aq, b0, d0);
        d1 = fma(aq, b1, d1);
    }
}
#else
__device__ __forceinline__ void lrx_dmma(double& d0, double& d1, double a, double b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+d"(d0), "+d"(d1) : "d"(a), "d"(b));
}
#endif
__device__ __forceinline__ int fperm(int x) { return 3 * (x & 1) + 4 * ((x >> 1) & 1); }
__device__ __forceinline__ int pcol(int x, int y) { return x * 8 + (y ^ fperm(x)); }

// Load: bank[pcol(x, y), k] = T[k, a, 8 xb + x, b, 8 yb + y] = sum_K L R on the tensor cores.
__device__ __forceinline__ void load_t(lrx_c2* bank, const double2* lb, const double2* rb, int wl, int gr,
                                       int tk) {
#pragma unroll 2
    for (int k = wl; k < NK; k += GW) {
        double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const double2 lv = __ldg(lb + (unsigned)((k * H + h) * 32));
            const double2 rv = __ldg(rb + (unsigned)((k * H + h) * 32));
            lrx_dmma(re0, re1, lv.x, rv.x);
#if LRX_CONJ
            lrx_dmma(im0, im1, lv.x, -rv.y);
            lrx_dmma(re0, re1, lv.y, rv.y);
#else
            lrx_dmma(im0, im1, lv.x, rv.y);
            lrx_dmma(re0, re1, -lv.y, rv.y);
#endif
            lrx_dmma(im0, im1, lv.y, rv.x);
        }
        lrx_c2 v0, v1;
        v0.x = re0; v0.y = im0; v1.x = re1; v1.y = im1;
        bank[pcol(gr, 2 * tk) * GK::RS + GK::at(k)] = v0;
        bank[pcol(gr, 2 * tk + 1) * GK::RS + GK::at(k)] = v1;
    }
}

#if LRX_VSTAGE
// cp.async of the (xb, yb) V tile into vs[j * NK + k], bank column order; padded cells zeroed.
__device__ __forceinline__ void stage_v(lrx_v_t* vs, const lrx_v_t* __restrict__ V, int xb, int yb,
                                        const DecodeGeo& g, int tid) {
    const int x0 = xb * 8, y0 = yb * 8;
    const int xlim = min(8, (int)g.mx - x0), ylim = min(8, (int)g.my - y0);
    const lrx_v_t* vb = V + ((long long)x0 * g.my + y0) * NK;
    for (int o = tid; o < TR * NK; o += GT) {
        const int k = o % NK, j = o / NK, x = j >> 3, y = (j & 7) ^ fperm(x);
        if (x < xlim && y < ylim)
            lrx_kbox::cp_async<static_cast<int>(sizeof(lrx_v_t))>(
                vs + o, vb + (unsigned)((x * (int)g.my + y) * NK + k));
        else
            vs[o] = lrx_vzero();
    }
    lrx_kbox::cp_async_commit();
}
#endif

struct MidL2 {
    const lrx_v_t* vb;
    int my, xlim, ylim;
    __device__ __forceinline__ lrx_c2 operator()(int j, int k, lrx_c2 val) const {
        const int x = j >> 3, y = (j & 7) ^ fperm(x);
        if (x < xlim && y < ylim)
            return lrx_vmul(val, lrx_vldg(vb + (unsigned)((x * my + y) * NK + k)));
        return val;
    }
};
#if LRX_VSTAGE
struct MidStaged {
    const lrx_v_t* vs;
    int xlim, ylim;
    __device__ __forceinline__ lrx_c2 operator()(int j, int k, lrx_c2 val) const {
        const int x = j >> 3, y = (j & 7) ^ fperm(x);
        return (x < xlim && y < ylim) ? lrx_vmul(val, vs[j * NK + k]) : val;
    }
};
struct MidStagedOrL2 {
    const lrx_v_t* vs;
    const lrx_v_t* vb;
    int my, xlim, ylim;
    bool use_staged;
    __device__ __forceinline__ lrx_c2 operator()(int j, int k, lrx_c2 val) const {
        const int x = j >> 3, y = (j & 7) ^ fperm(x);
        if (x < xlim && y < ylim) {
            if (use_staged) return lrx_vmul(val, vs[j * NK + k]);
            return lrx_vmul(val, lrx_vldg(vb + (unsigned)((x * my + y) * NK + k)));
        }
        return val;
    }
};
struct WaitVGrp0 {
    GroupSync gsync;
    bool two;
    __device__ __forceinline__ void operator()() const {
        lrx_kbox::cp_async_wait_all();
        gsync();
        if (two) bar_arrive(BAR_VREADY, LRX_THREADS);
    }
};
struct WaitVGrp1 {
    __device__ __forceinline__ void operator()() const { bar_sync(BAR_VREADY, LRX_THREADS); }
};
#endif

// Decode: A[k, c, nu] += conj(Pc[k, c, a, 8 xb + mu]) U[k, mu, nu] for this warp's k.
__device__ __forceinline__ void decode_bank(double (&acc)[KW][MB][4], const lrx_c2* bank, const double2* pb,
                                            int warp, int gr, int tk) {
#pragma unroll
    for (int kk = 0; kk < KW; ++kk) {
        const int k = warp + kk * NWARP;
        if (k < NK) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const lrx_c2 ub = bank[pcol(4 * h + tk, gr) * GK::RS + GK::at(k)];
                double2 pc[MB];
#pragma unroll
                for (int mb = 0; mb < MB; ++mb) pc[mb] = __ldg(pb + (unsigned)(((k * MB + mb) * 2 + h) * 32));
#pragma unroll
                for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc[mb].x, ub.x);
#pragma unroll
                for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], pc[mb].x, ub.y);
#pragma unroll
                for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc[mb].y, ub.y);
#pragma unroll
                for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], -pc[mb].y, ub.x);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(LRX_THREADS, 1) lrx_kconv_outer_decode(
    const lrx_c2* __restrict__ Lr, const lrx_c2* __restrict__ Rr, const lrx_v_t* __restrict__ V,
    const lrx_c2* __restrict__ Pcr, lrx_c2* __restrict__ A, lrx_c2* __restrict__ slots,
    int* __restrict__ count, DecodeGeo g) {
    extern __shared__ lrx_c2 smem[];
    __shared__ int last;
    using namespace cufftdx;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int gr = lane >> 2, tk = lane & 3;
    const int grp = warp / GW, wl = warp % GW, gtid = threadIdx.x % GT;
    lrx_c2* const bank0 = smem;
    lrx_c2* const bank1 = smem + TR * GK::RS;
#if LRX_VSTAGE
    lrx_v_t* const vs = reinterpret_cast<lrx_v_t*>(smem + 2 * TR * GK::RS);
#endif
    const GroupSync gsync{BAR_G + grp};
    const double2* L2 = reinterpret_cast<const double2*>(Lr) + lane;
    const double2* R2 = reinterpret_cast<const double2*>(Rr) + lane;
    const double2* P2 = reinterpret_cast<const double2*>(Pcr) + lane;
    const int nb = (int)g.nb, na = (int)g.na, nyb = (int)g.nyb, items = (int)g.items;
    const int ngrp = (int)g.ngrp, n_chunks = (int)g.n_chunks, c_pairs = (int)g.chunk_pairs, bt = (int)g.bt;
    const int t_groups = (int)g.t_groups, n_work = (int)g.work, my = (int)g.my;
    const int nt_b = nb * t_groups, per_ph = nyb * nt_b;
    double acc[KW][MB][4];
#pragma unroll
    for (int kk = 0; kk < KW; ++kk)
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) acc[kk][mb][0] = acc[kk][mb][1] = acc[kk][mb][2] = acc[kk][mb][3] = 0.0;
    for (int blk = blockIdx.x; blk < n_work; blk += gridDim.x) {
        // ph outer, yb middle, (b, tgrp) inner: concurrent SMs share one yb slice of W_R in L2.
        const int ph = blk / per_ph;
        const int rem = blk - ph * per_ph;
        const int yb = rem / nt_b;
        const int rem2 = rem - yb * nt_b;
        const int b = rem2 / t_groups;
        const int tgrp = rem2 - b * t_groups;
        const int it = yb * nb + b;
        const int c = ph * items + it;
        const int t_beg = (tgrp * bt) / t_groups, t_end = ((tgrp + 1) * bt) / t_groups;
        const int p0_ph = ph * (int)g.per, p1_ph = min((int)g.pairs, p0_ph + (int)g.per);
        const int ylim = min(8, my - yb * 8);
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int p0 = p0_ph + ch * c_pairs;
            if (p0 >= p1_ph) break;
            const int p1 = min(p1_ph, p0 + c_pairs);
            const bool first_ch = (ch == 0);
            const bool last_ch = (p1 >= p1_ph);
            const int nstep = (p1 - p0 + 1) / 2;
            for (int t = t_beg; t < t_end; ++t) {
                const double2* L2t = L2 + (long long)t * g.l_stride;
                const double2* R2t = R2 + (long long)t * g.r_stride;
                const double2* rb = R2t + (unsigned)(b * nyb + yb) * (unsigned)(NK * H * 32);
                for (int s = 0; s < nstep; ++s) {
                    const int pa = p0 + 2 * s, pb_ = pa + 1;
                    const bool two = pb_ < p1;
                    const bool two_next = pa + 3 < p1;
                    const int aA = pa % na, xA = pa / na;
                    const double2* pcA = P2 + (unsigned)(aA * (int)g.nxb + xA) * (unsigned)(NK * MB * 64);
                    if (grp == 0) {
                        if (s > 0) bar_sync(BAR_EMPTY + 0, LRX_THREADS);
#if LRX_VSTAGE
                        stage_v(vs, V, xA, yb, g, gtid);
#endif
                        load_t(bank0, L2t + (unsigned)(aA * (int)g.nxb + xA) * (unsigned)(NK * H * 32), rb, wl, gr, tk);
                        gsync();
                        if (s == 0 && two) bar_arrive(BAR_GO, LRX_THREADS);
                        const int xlim = min(8, (int)g.mx - xA * 8);
#if LRX_VSTAGE
                        lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
                            bank0, MidStaged{vs, xlim, ylim}, WaitVGrp0{gsync, two}, gtid, GT, gsync);
#else
                        const lrx_v_t* vb = V + ((long long)xA * 8 * my + yb * 8) * NK;
                        lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
                            bank0, MidL2{vb, my, xlim, ylim}, gtid, GT, gsync);
#endif
                        bar_arrive(BAR_FULL + 0, LRX_THREADS);
                        decode_bank(acc, bank0, pcA, warp, gr, tk);
                        if (two) {
                            const int aB = pb_ % na, xB = pb_ / na;
                            bar_sync(BAR_FULL + 1, LRX_THREADS);
                            decode_bank(acc, bank1, P2 + (unsigned)(aB * (int)g.nxb + xB) * (unsigned)(NK * MB * 64),
                                        warp, gr, tk);
                            if (two_next) bar_arrive(BAR_EMPTY + 1, LRX_THREADS);
                        }
                    } else {
                        if (two) {
                            const int aB = pb_ % na, xB = pb_ / na;
                            if (s > 0) bar_sync(BAR_EMPTY + 1, LRX_THREADS);
                            if (s == 0) bar_sync(BAR_GO, LRX_THREADS);
                            load_t(bank1, L2t + (unsigned)(aB * (int)g.nxb + xB) * (unsigned)(NK * H * 32), rb, wl, gr, tk);
                            gsync();
                            const int xlim = min(8, (int)g.mx - xB * 8);
#if LRX_VSTAGE
                            const lrx_v_t* vb = V + ((long long)xB * 8 * my + yb * 8) * NK;
                            lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
                                bank1, MidStagedOrL2{vs, vb, my, xlim, ylim, xB == xA}, WaitVGrp1{}, gtid, GT, gsync);
#else
                            const lrx_v_t* vb = V + ((long long)xB * 8 * my + yb * 8) * NK;
                            lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
                                bank1, MidL2{vb, my, xlim, ylim}, gtid, GT, gsync);
#endif
                            bar_arrive(BAR_FULL + 1, LRX_THREADS);
                            bar_sync(BAR_FULL + 0, LRX_THREADS);
                            decode_bank(acc, bank0, pcA, warp, gr, tk);
                            if (s + 1 < nstep) bar_arrive(BAR_EMPTY + 0, LRX_THREADS);
                            decode_bank(acc, bank1, P2 + (unsigned)(aB * (int)g.nxb + xB) * (unsigned)(NK * MB * 64),
                                        warp, gr, tk);
                        } else {
                            bar_sync(BAR_FULL + 0, LRX_THREADS);
                            decode_bank(acc, bank0, pcA, warp, gr, tk);
                        }
                    }
                }
                __syncthreads();
                lrx_c2* At = A + (long long)t * g.a_stride;
                const int nc = (int)g.nc, y0 = yb * 8;
                if (ngrp == 1) {
#pragma unroll
                    for (int kk = 0; kk < KW; ++kk) {
                        const int k = warp + kk * NWARP;
#pragma unroll
                        for (int mb = 0; mb < MB; ++mb) {
                            if (k < NK) {
                                const int cc = mb * 8 + gr;
                                if (cc < nc) {
                                    const int nu0 = 2 * tk;
                                    const int nu1 = nu0 + 1;
                                    lrx_c2* ap = At + (((long long)k * nc + cc) * nb + b) * my + y0;
                                    if (y0 + nu0 < my) {
                                        double rx = acc[kk][mb][0], ry = acc[kk][mb][2];
                                        if (!first_ch) { const lrx_c2 prev = ap[nu0]; rx += prev.x; ry += prev.y; }
                                        if (last_ch) { rx *= g.scale; ry *= g.scale; }
                                        lrx_c2 w; w.x = rx; w.y = ry;
                                        ap[nu0] = w;
                                    }
                                    if (y0 + nu1 < my) {
                                        double rx = acc[kk][mb][1], ry = acc[kk][mb][3];
                                        if (!first_ch) { const lrx_c2 prev = ap[nu1]; rx += prev.x; ry += prev.y; }
                                        if (last_ch) { rx *= g.scale; ry *= g.scale; }
                                        lrx_c2 w; w.x = rx; w.y = ry;
                                        ap[nu1] = w;
                                    }
                                }
                            }
                            acc[kk][mb][0] = acc[kk][mb][1] = acc[kk][mb][2] = acc[kk][mb][3] = 0.0;
                        }
                    }
                    __syncthreads();
                } else {
                    const unsigned long long t_off = (unsigned long long)t * (unsigned long long)g.combos;
                    lrx_c2* sb = slots + (t_off + (unsigned long long)c) * SLOT;
#pragma unroll
                    for (int kk = 0; kk < KW; ++kk) {
                        const int k = warp + kk * NWARP;
#pragma unroll
                        for (int mb = 0; mb < MB; ++mb) {
                            if (k < NK) {
                                lrx_c2 a0, a1;
                                a0.x = acc[kk][mb][0] * g.scale; a0.y = acc[kk][mb][2] * g.scale;
                                a1.x = acc[kk][mb][1] * g.scale; a1.y = acc[kk][mb][3] * g.scale;
                                lrx_c2* q = sb + ((k * MB + mb) * 8 + gr) * 8 + 2 * tk;
                                q[0] = a0;
                                q[1] = a1;
                            }
                            acc[kk][mb][0] = acc[kk][mb][1] = acc[kk][mb][2] = acc[kk][mb][3] = 0.0;
                        }
                    }
                    __threadfence();
                    __syncthreads();
                    if (threadIdx.x == 0) last = atomicAdd(count + t * items + it, 1) == ngrp - 1;
                    __syncthreads();
                    if (last) {
                        __threadfence();
                        for (int e = threadIdx.x; e < NK * nc * 8; e += blockDim.x) {
                            const int nu = e % 8, cc = (e / 8) % nc, k = e / (8 * nc);
                            if (y0 + nu < my) {
                                const unsigned o = (unsigned)((k * MB * 8 + cc) * 8 + nu);
                                double2 s_val = __ldcg(reinterpret_cast<const double2*>(
                                    slots + (t_off + (unsigned long long)it) * SLOT + o));
                                for (int q = 1; q < ngrp; ++q) {
                                    const double2 tv = __ldcg(reinterpret_cast<const double2*>(
                                        slots + (t_off + (unsigned long long)q * items + it) * SLOT + o));
                                    s_val.x += tv.x; s_val.y += tv.y;
                                }
                                lrx_c2 w; w.x = s_val.x; w.y = s_val.y;
                                At[(((long long)k * nc + cc) * nb + b) * my + y0 + nu] = w;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
}
)__lrx__";

// Register-resident 3-D cuFFTDx + fused Mid outer-product decode for nk <= 64 (Phase 10 P5):
//   * TR = 32 (4 x 8 x-half tile, xh in {0, 1}): packs two a-components (or two trials when na is
//     odd and R is shared) into one m8n8k4 DMMA, halving bank size (RS = NK | 1, no zp=5 padding)
//     to unlock LRX_VSTAGE = 1 AND 2 blocks/SM (256 threads, 82.9 KiB/blk <= 166,912/2 on A100).
//   * REG_MODE == 1 (NK <= 8): full 3-D box per lane, 0 shuffles, 0 barriers, cufftdx::Thread<N>.
//   * REG_MODE == 2 (8 < NK <= 64, power-of-2 axes <= 8): warp-shuffle register-resident 3-D
//     cufftdx::Thread<N> FFTs + XOR-swizzled bank-conflict-free register-fused Mid, 0 barriers.
//   * t-inner register blocking (BT_REG in {1, 2, 4}): reuses staged vs (W_R) and L1 Pcr across
//     all a and BT_REG trials; yb-outer block schedule shares W_R across concurrent SMs in L2.
static const char* kDecodeRegSrc = R"__lrx__(
#include <cufftdx.hpp>
typedef double lrx_real;
struct __align__(16) lrx_c2 { double x, y; };
#include "kbox_stage.cuh"

struct DecodeGeo {
    long long na, nxb, nxh, nb, nyb, mx, my, nc;
    long long pairs, items, per, combos;
    long long bt, t_groups, work, ngrp, n_chunks, chunk_pairs;
    long long l_stride, r_stride, a_stride;
    double scale;
};

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NK = NX * NY * NZ;
constexpr int KK = LRX_K, H = KK / 4, MB = LRX_MB, TR = 32, NWARP = LRX_THREADS / 32;
constexpr int KW = (NK + NWARP - 1) / NWARP;
constexpr int RS = NK | 1;                          // flat-k odd stride (no zp padding)
#if LRX_VSTAGE
constexpr int VRS = NK | 1;                         // odd staged-V stride (bank-conflict-free)
#endif
constexpr int BT_REG = LRX_BTREG;
constexpr int REG_MODE = LRX_REGMODE;
constexpr unsigned SLOT = NK * MB * 64;
static_assert(KK % 4 == 0, "K is a multiple of the m8n8k4 chunk (the kconv call zero-pads)");
static_assert(REG_MODE == 1 || REG_MODE == 2, "register-resident decode requires REG_MODE 1 or 2");
static_assert(BT_REG == 1 || BT_REG == 2 || BT_REG == 4, "BT_REG must be 1, 2, or 4");

__device__ __forceinline__ lrx_c2 lrx_mul(lrx_c2 a, lrx_c2 b) {
    lrx_c2 z = {a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x};
    return z;
}
#if LRX_VREAL
using lrx_v_t = double;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, double b) {
    lrx_c2 z = {a.x * b, a.y * b};
    return z;
}
__device__ __forceinline__ double lrx_vzero() { return 0.0; }
__device__ __forceinline__ double lrx_vldg(const double* p) { return __ldg(p); }
#else
using lrx_v_t = lrx_c2;
__device__ __forceinline__ lrx_c2 lrx_vmul(lrx_c2 a, lrx_c2 b) {
    return lrx_mul(a, b);
}
__device__ __forceinline__ lrx_c2 lrx_vzero() { lrx_c2 z = {0.0, 0.0}; return z; }
__device__ __forceinline__ lrx_c2 lrx_vldg(const lrx_c2* p) {
    const double2 v = __ldg(reinterpret_cast<const double2*>(p));
    lrx_c2 z = {v.x, v.y};
    return z;
}
#endif

#if LRX_FMA
__device__ __forceinline__ void lrx_dmma(double& d0, double& d1, double a, double b) {
    const int l = threadIdx.x & 31, r = l >> 2, c0 = 2 * (l & 3);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const double aq = __shfl_sync(0xffffffffu, a, r * 4 + q);
        const double b0 = __shfl_sync(0xffffffffu, b, c0 * 4 + q);
        const double b1 = __shfl_sync(0xffffffffu, b, (c0 + 1) * 4 + q);
        d0 = fma(aq, b0, d0);
        d1 = fma(aq, b1, d1);
    }
}
#else
__device__ __forceinline__ void lrx_dmma(double& d0, double& d1, double a, double b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+d"(d0), "+d"(d1) : "d"(a), "d"(b));
}
#endif

__device__ __forceinline__ int fperm(int x) { return 3 * (x & 1) + 4 * ((x >> 1) & 1); }
__device__ __forceinline__ int pcol4(int x4, int y) { return x4 * 8 + (y ^ fperm(x4)); }

__device__ __forceinline__ lrx_c2 shfl_xor_c2(lrx_c2 v, int mask) {
    lrx_c2 r;
    r.x = __shfl_xor_sync(0xffffffffu, v.x, mask);
    r.y = __shfl_xor_sync(0xffffffffu, v.y, mask);
    return r;
}

template <class T>
__device__ __forceinline__ T pick4_v(T v0, T v1, T v2, T v3, int idx) {
    const T a = (idx & 1) ? v1 : v0;
    const T b = (idx & 1) ? v3 : v2;
    return (idx & 2) ? b : a;
}
template <class T>
__device__ __forceinline__ T pick8_v(const T* v, int idx) {
    const T lo = pick4_v(v[0], v[1], v[2], v[3], idx);
    const T hi = pick4_v(v[4], v[5], v[6], v[7], idx);
    return (idx & 4) ? hi : lo;
}

// Compile-time bit-permutation planner for REG_MODE == 2 (8 < NK <= 64, power-of-2 axes <= 8).
__host__ __device__ constexpr int ilog2_ct(int n) {
    int r = 0;
    while ((1 << r) < n) ++r;
    return r;
}
__host__ __device__ constexpr int max3_ct(int a, int b, int c) {
    return (a > b ? (a > c ? a : c) : (b > c ? b : c));
}

#if LRX_REGMODE == 2
constexpr int E_REG = max3_ct(NX, NY, NZ);
constexpr int S_LANE = NK / E_REG;
constexpr int LOG_E = ilog2_ct(E_REG);
constexpr int LOG_S = ilog2_ct(S_LANE);
constexpr int BPW = 32 / S_LANE;
constexpr int LX = ilog2_ct(NX), LY = ilog2_ct(NY), LZ = ilog2_ct(NZ);

struct BitMap {
    int reg[3];
    int lane[4];
};
struct AxisSwap {
    int w;
    int lane_pos[3];
    int pre_perm[8];
    int inv_pre[8];
    int post_perm[8];
    int inv_post[8];
    BitMap after;
};

__host__ __device__ constexpr BitMap init_bitmap() {
    BitMap bm{{0, 0, 0}, {0, 0, 0, 0}};
    for (int p = 0; p < LOG_S; ++p) bm.lane[p] = p;
    for (int i = 0; i < LOG_E; ++i) bm.reg[i] = LOG_S + i;
    return bm;
}

__host__ __device__ constexpr AxisSwap plan_bring(BitMap cur, int ax_lo, int ax_len) {
    AxisSwap sp{0, {0, 0, 0}, {0,1,2,3,4,5,6,7}, {0,1,2,3,4,5,6,7},
                {0,1,2,3,4,5,6,7}, {0,1,2,3,4,5,6,7}, cur};
    if (ax_len <= 0) return sp;
    int w = 0;
    for (int p = 0; p < LOG_S; ++p) {
        if (cur.lane[p] >= ax_lo && cur.lane[p] < ax_lo + ax_len) sp.lane_pos[w++] = p;
    }
    sp.w = w;
    int evict[3] = {0, 0, 0}, keep[3] = {0, 0, 0};
    int ne = 0, nk_ = 0;
    for (int i = 0; i < LOG_E; ++i) {
        const bool in_ax = (cur.reg[i] >= ax_lo && cur.reg[i] < ax_lo + ax_len);
        if (!in_ax && ne < w) evict[ne++] = i;
        else keep[nk_++] = i;
    }
    int src_pre[3] = {0, 0, 0};
    int mid_reg[3] = {0, 0, 0};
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
    for (int i = 0; i < LOG_E; ++i) {
        if (sw_reg[i] < ax_lo || sw_reg[i] >= ax_lo + ax_len) nxt.reg[nr++] = sw_reg[i];
    }
    int src_post[3] = {0, 0, 0};
    for (int d = 0; d < LOG_E; ++d) {
        for (int i = 0; i < LOG_E; ++i) {
            if (sw_reg[i] == nxt.reg[d]) { src_post[d] = i; break; }
        }
    }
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
__host__ __device__ constexpr AxisSwap sw_step() {
    constexpr AxisSwap sw_x = plan_bring(init_bitmap(), LY + LZ, LX);
    if constexpr (STEP == 0) return sw_x;
    constexpr AxisSwap sw_y = plan_bring(sw_x.after, LZ, LY);
    if constexpr (STEP == 1) return sw_y;
    return plan_bring(sw_y.after, 0, LZ);
}
__host__ __device__ constexpr BitMap bm_mid_ct() { return sw_step<2>().after; }

template <int W, int M0, int M1, int M2>
__device__ __forceinline__ void warp_swap_mask(lrx_c2 (&r)[E_REG], int sl) {
    if constexpr (W == 1) {
        const int b = (sl & M0) ? 1 : 0;
#pragma unroll
        for (int g = 0; g < E_REG; g += 2) {
            const lrx_c2 send = b ? r[g] : r[g + 1];
            const lrx_c2 recv = shfl_xor_c2(send, M0);
            if (b) r[g] = recv;
            else r[g + 1] = recv;
        }
    } else if constexpr (W == 2) {
        const int b = ((sl & M0) ? 1 : 0) | ((sl & M1) ? 2 : 0);
#pragma unroll
        for (int g = 0; g < E_REG; g += 4) {
            lrx_c2 p0 = pick4_v(r[g], r[g + 1], r[g + 2], r[g + 3], b ^ 0);
            lrx_c2 p1 = pick4_v(r[g], r[g + 1], r[g + 2], r[g + 3], b ^ 1);
            lrx_c2 p2 = pick4_v(r[g], r[g + 1], r[g + 2], r[g + 3], b ^ 2);
            lrx_c2 p3 = pick4_v(r[g], r[g + 1], r[g + 2], r[g + 3], b ^ 3);
            p1 = shfl_xor_c2(p1, M0);
            p2 = shfl_xor_c2(p2, M1);
            p3 = shfl_xor_c2(p3, M0 | M1);
            r[g + 0] = pick4_v(p0, p1, p2, p3, b ^ 0);
            r[g + 1] = pick4_v(p0, p1, p2, p3, b ^ 1);
            r[g + 2] = pick4_v(p0, p1, p2, p3, b ^ 2);
            r[g + 3] = pick4_v(p0, p1, p2, p3, b ^ 3);
        }
    } else if constexpr (W == 3) {
        const int b = ((sl & M0) ? 1 : 0) | ((sl & M1) ? 2 : 0) | ((sl & M2) ? 4 : 0);
        lrx_c2 p[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) p[d] = pick8_v(r, b ^ d);
        p[1] = shfl_xor_c2(p[1], M0);
        p[2] = shfl_xor_c2(p[2], M1);
        p[3] = shfl_xor_c2(p[3], M0 | M1);
        p[4] = shfl_xor_c2(p[4], M2);
        p[5] = shfl_xor_c2(p[5], M0 | M2);
        p[6] = shfl_xor_c2(p[6], M1 | M2);
        p[7] = shfl_xor_c2(p[7], M0 | M1 | M2);
#pragma unroll
        for (int d = 0; d < 8; ++d) r[d] = pick8_v(p, b ^ d);
    }
}

__host__ __device__ constexpr bool perm_is_id(const int (&p)[8]) {
    for (int e = 0; e < E_REG; ++e) if (p[e] != e) return false;
    return true;
}

template <int STEP>
__device__ __forceinline__ void apply_bring(lrx_c2 (&r)[E_REG], int sl) {
    constexpr AxisSwap sp = sw_step<STEP>();
    if constexpr (!perm_is_id(sp.pre_perm)) {
        lrx_c2 t[E_REG];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) t[e] = r[sp.pre_perm[e]];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) r[e] = t[e];
    }
    if constexpr (sp.w > 0) {
        constexpr int m0 = 1 << sp.lane_pos[0];
        constexpr int m1 = sp.w > 1 ? (1 << sp.lane_pos[1]) : 0;
        constexpr int m2 = sp.w > 2 ? (1 << sp.lane_pos[2]) : 0;
        warp_swap_mask<sp.w, m0, m1, m2>(r, sl);
    }
    if constexpr (!perm_is_id(sp.post_perm)) {
        lrx_c2 t[E_REG];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) t[e] = r[sp.post_perm[e]];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) r[e] = t[e];
    }
}

template <int STEP>
__device__ __forceinline__ void undo_bring(lrx_c2 (&r)[E_REG], int sl) {
    constexpr AxisSwap sp = sw_step<STEP>();
    if constexpr (!perm_is_id(sp.inv_post)) {
        lrx_c2 t[E_REG];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) t[e] = r[sp.inv_post[e]];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) r[e] = t[e];
    }
    if constexpr (sp.w > 0) {
        constexpr int m0 = 1 << sp.lane_pos[0];
        constexpr int m1 = sp.w > 1 ? (1 << sp.lane_pos[1]) : 0;
        constexpr int m2 = sp.w > 2 ? (1 << sp.lane_pos[2]) : 0;
        warp_swap_mask<sp.w, m0, m1, m2>(r, sl);
    }
    if constexpr (!perm_is_id(sp.inv_pre)) {
        lrx_c2 t[E_REG];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) t[e] = r[sp.inv_pre[e]];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) r[e] = t[e];
    }
}

template <int N, cufftdx::fft_direction Dir>
__device__ __forceinline__ void run_axis_cufftdx(lrx_c2 (&r)[E_REG]) {
    if constexpr (N > 1) {
#pragma unroll
        for (int g = 0; g < E_REG; g += N)
            lrx_kbox::line_fft<N, LRX_SM, Dir>(r + g, 1);
    }
}
#endif

// Dual-a / dual-t half-tile DMMA load: lanes 0..15 compute bank0 (x4 = 0..3), lanes 16..31 compute
// bank1 (x4 = 0..3) against the same R[k, K, b, 8 yb + y] fragment -> 100% DMMA efficiency.
__device__ __forceinline__ void load_t_dual(lrx_c2* bank0, lrx_c2* bank1, const double2* lb0,
                                            const double2* lb1, const double2* rb, int warp, int lane,
                                            bool has_second) {
    const double2* lb = (lane < 16) ? lb0 : (has_second ? lb1 : lb0);
    const int x4 = (lane >> 2) & 3;
    const int tk = lane & 3;
    const int col0 = pcol4(x4, 2 * tk) * RS;
    const int col1 = pcol4(x4, 2 * tk + 1) * RS;
#pragma unroll 2
    for (int k = warp; k < NK; k += NWARP) {
        double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const double2 lv = __ldg(lb + (unsigned)((k * H + h) * 32));
            const double2 rv = __ldg(rb + (unsigned)((k * H + h) * 32));
            lrx_dmma(re0, re1, lv.x, rv.x);
#if LRX_CONJ
            lrx_dmma(im0, im1, lv.x, -rv.y);
            lrx_dmma(re0, re1, lv.y, rv.y);
#else
            lrx_dmma(im0, im1, lv.x, rv.y);
            lrx_dmma(re0, re1, -lv.y, rv.y);
#endif
            lrx_dmma(im0, im1, lv.y, rv.x);
        }
        lrx_c2 v0, v1;
        v0.x = re0; v0.y = im0; v1.x = re1; v1.y = im1;
        if (lane < 16) {
            bank0[col0 + k] = v0;
            bank0[col1 + k] = v1;
        } else if (has_second) {
            bank1[col0 + k] = v0;
            bank1[col1 + k] = v1;
        }
    }
}

#if LRX_VSTAGE
__device__ __forceinline__ void stage_v_half(lrx_v_t* vs, const lrx_v_t* __restrict__ V, int xb, int xh,
                                             int yb, const DecodeGeo& g, int tid) {
    const int x0 = xb * 8 + xh * 4, y0 = yb * 8;
    const int xlim = min(4, (int)g.mx - x0), ylim = min(8, (int)g.my - y0);
    const lrx_v_t* vb = V + ((long long)x0 * g.my + y0) * NK;
    for (int o = tid; o < TR * NK; o += LRX_THREADS) {
        const int k = o % NK, j = o / NK, x4 = j >> 3, y = (j & 7) ^ fperm(x4);
        if (x4 < xlim && y < ylim)
            lrx_kbox::cp_async<static_cast<int>(sizeof(lrx_v_t))>(
                vs + j * VRS + k, vb + (unsigned)((x4 * (int)g.my + y) * NK + k));
        else
            vs[j * VRS + k] = lrx_vzero();
    }
    lrx_kbox::cp_async_commit();
}
#endif

// Register-resident 3-D cuFFTDx convolution + fused Mid across bank0 (and bank1 if has_second).
__device__ __forceinline__ void conv3_reg(lrx_c2* bank0, lrx_c2* bank1,
                                          const lrx_v_t* __restrict__ v_src, int my, int xlim, int ylim,
                                          int warp, int lane, bool has_second) {
    using cufftdx::fft_direction;
    const int nboxes = has_second ? (2 * TR) : TR;
#if LRX_REGMODE == 1
    for (int b0 = warp * 32; b0 < nboxes; b0 += NWARP * 32) {
        const int bx = b0 + lane;
        lrx_c2* bptr = (bx < TR) ? bank0 : bank1;
        const int j = bx & 31;
        lrx_c2 v[NK];
#pragma unroll
        for (int k = 0; k < NK; ++k) v[k] = bptr[j * RS + k];
        if constexpr (NZ > 1) {
#pragma unroll
            for (int m = 0; m < NX * NY; ++m)
                lrx_kbox::line_fft<NZ, LRX_SM, fft_direction::inverse>(v + m * NZ, 1);
        }
        if constexpr (NY > 1) {
#pragma unroll
            for (int ix = 0; ix < NX; ++ix)
#pragma unroll
                for (int iz = 0; iz < NZ; ++iz)
                    lrx_kbox::line_fft<NY, LRX_SM, fft_direction::inverse>(v + ix * NY * NZ + iz, NZ);
        }
        if constexpr (NX > 1) {
#pragma unroll
            for (int m = 0; m < NY * NZ; ++m)
                lrx_kbox::line_fft<NX, LRX_SM, fft_direction::inverse>(v + m, NY * NZ);
        }
#if LRX_VSTAGE
        const lrx_v_t* vj = v_src + j * VRS;
#pragma unroll
        for (int k = 0; k < NK; ++k) v[k] = lrx_vmul(v[k], vj[k]);
#else
        const int x4 = j >> 3, y = (j & 7) ^ fperm(x4);
        if (x4 < xlim && y < ylim) {
            const lrx_v_t* vj = v_src + (unsigned)((x4 * my + y) * NK);
#pragma unroll
            for (int k = 0; k < NK; ++k) v[k] = lrx_vmul(v[k], lrx_vldg(vj + k));
        } else {
#pragma unroll
            for (int k = 0; k < NK; ++k) { v[k].x = 0.0; v[k].y = 0.0; }
        }
#endif
        if constexpr (NX > 1) {
#pragma unroll
            for (int m = 0; m < NY * NZ; ++m)
                lrx_kbox::line_fft<NX, LRX_SM, fft_direction::forward>(v + m, NY * NZ);
        }
        if constexpr (NY > 1) {
#pragma unroll
            for (int ix = 0; ix < NX; ++ix)
#pragma unroll
                for (int iz = 0; iz < NZ; ++iz)
                    lrx_kbox::line_fft<NY, LRX_SM, fft_direction::forward>(v + ix * NY * NZ + iz, NZ);
        }
        if constexpr (NZ > 1) {
#pragma unroll
            for (int m = 0; m < NX * NY; ++m)
                lrx_kbox::line_fft<NZ, LRX_SM, fft_direction::forward>(v + m * NZ, 1);
        }
#pragma unroll
        for (int k = 0; k < NK; ++k) bptr[j * RS + k] = v[k];
    }
#else
    constexpr BitMap bm_mid = bm_mid_ct();
    const int sl = lane & (S_LANE - 1);
    const int box_in_warp = lane >> LOG_S;
    int lane_k = 0;
#pragma unroll
    for (int p = 0; p < LOG_S; ++p) lane_k |= (((sl >> p) & 1) << bm_mid.lane[p]);
    for (int b0 = warp * BPW; b0 < nboxes; b0 += NWARP * BPW) {
        const int bx = b0 + box_in_warp;
        lrx_c2* bptr = (bx < TR) ? bank0 : bank1;
        const int j = bx & 31;
        lrx_c2 r[E_REG];
#pragma unroll
        for (int e = 0; e < E_REG; ++e) r[e] = bptr[j * RS + e * S_LANE + sl];
        apply_bring<0>(r, sl);
        run_axis_cufftdx<NX, fft_direction::inverse>(r);
        apply_bring<1>(r, sl);
        run_axis_cufftdx<NY, fft_direction::inverse>(r);
        apply_bring<2>(r, sl);
        run_axis_cufftdx<NZ, fft_direction::inverse>(r);
        // Register-fused Mid: XOR-swizzled SMEM reads when reg holds low bits -> 1.00-way bank-free.
#if LRX_VSTAGE
        const lrx_v_t* vj = v_src + j * VRS;
        constexpr bool low_bits_e4 = (E_REG == 4 && bm_mid.reg[0] == 0 && bm_mid.reg[1] == 1 && S_LANE >= 8);
        constexpr bool low_bits_e8 = (E_REG == 8 && bm_mid.reg[0] == 0 && bm_mid.reg[1] == 1 &&
                                      bm_mid.reg[2] == 2 && S_LANE >= 8);
        if constexpr (low_bits_e4) {
            const int sft = LRX_VREAL ? ((lane_k >> 4) & 3) : ((lane_k >> 3) & 3);
            const lrx_v_t vt0 = vj[lane_k | (0 ^ sft)];
            const lrx_v_t vt1 = vj[lane_k | (1 ^ sft)];
            const lrx_v_t vt2 = vj[lane_k | (2 ^ sft)];
            const lrx_v_t vt3 = vj[lane_k | (3 ^ sft)];
            r[0] = lrx_vmul(r[0], pick4_v(vt0, vt1, vt2, vt3, 0 ^ sft));
            r[1] = lrx_vmul(r[1], pick4_v(vt0, vt1, vt2, vt3, 1 ^ sft));
            r[2] = lrx_vmul(r[2], pick4_v(vt0, vt1, vt2, vt3, 2 ^ sft));
            r[3] = lrx_vmul(r[3], pick4_v(vt0, vt1, vt2, vt3, 3 ^ sft));
        } else if constexpr (low_bits_e8) {
            const int sft = (lane_k >> 3) & 7;
            lrx_v_t vt[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) vt[e] = vj[lane_k | (e ^ sft)];
#pragma unroll
            for (int e = 0; e < 8; ++e) r[e] = lrx_vmul(r[e], pick8_v(vt, e ^ sft));
        } else {
#pragma unroll
            for (int e = 0; e < E_REG; ++e) {
                const int rk = ((e & 1) << bm_mid.reg[0]) | (((e >> 1) & 1) << bm_mid.reg[1]) |
                               (LOG_E > 2 ? (((e >> 2) & 1) << bm_mid.reg[2]) : 0);
                r[e] = lrx_vmul(r[e], vj[lane_k | rk]);
            }
        }
#else
        const int x4 = j >> 3, y = (j & 7) ^ fperm(x4);
        if (x4 < xlim && y < ylim) {
            const lrx_v_t* vj = v_src + (unsigned)((x4 * my + y) * NK);
#pragma unroll
            for (int e = 0; e < E_REG; ++e) {
                const int rk = ((e & 1) << bm_mid.reg[0]) | (((e >> 1) & 1) << bm_mid.reg[1]) |
                               (LOG_E > 2 ? (((e >> 2) & 1) << bm_mid.reg[2]) : 0);
                r[e] = lrx_vmul(r[e], lrx_vldg(vj + (lane_k | rk)));
            }
        } else {
#pragma unroll
            for (int e = 0; e < E_REG; ++e) { r[e].x = 0.0; r[e].y = 0.0; }
        }
#endif
        run_axis_cufftdx<NZ, fft_direction::forward>(r);
        undo_bring<2>(r, sl);
        run_axis_cufftdx<NY, fft_direction::forward>(r);
        undo_bring<1>(r, sl);
        run_axis_cufftdx<NX, fft_direction::forward>(r);
        undo_bring<0>(r, sl);
#pragma unroll
        for (int e = 0; e < E_REG; ++e) bptr[j * RS + e * S_LANE + sl] = r[e];
    }
#endif
    (void)my; (void)xlim; (void)ylim;
}

// Half-tile decode: contracts 4 x-rows (xh in {0, 1}) of Pcr with 4x8 bank on m8n8k4 DMMA.
__device__ __forceinline__ void decode_half(double (&acc)[KW][MB][4], const lrx_c2* bank,
                                            const double2* pb, int xh, int warp, int gr, int tk) {
#pragma unroll
    for (int kk = 0; kk < KW; ++kk) {
        const int k = warp + kk * NWARP;
        if (k < NK) {
            const lrx_c2 ub = bank[pcol4(tk, gr) * RS + k];
            double2 pc[MB];
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) pc[mb] = __ldg(pb + (unsigned)(((k * MB + mb) * 2 + xh) * 32));
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc[mb].x, ub.x);
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], pc[mb].x, ub.y);
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc[mb].y, ub.y);
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], -pc[mb].y, ub.x);
        }
    }
}

__device__ __forceinline__ void flush_trial(double (&acc)[KW][MB][4], lrx_c2* A, lrx_c2* slots,
                                            int* count, int& last_sh, int t, int c, int it, int b, int yb,
                                            bool first_ch, bool last_ch, int warp, int gr, int tk,
                                            const DecodeGeo& g) {
    lrx_c2* At = A + (long long)t * g.a_stride;
    const int nc = (int)g.nc, nb = (int)g.nb, my = (int)g.my, y0 = yb * 8;
    const int ngrp = (int)g.ngrp, items = (int)g.items;
    if (ngrp == 1) {
#pragma unroll
        for (int kk = 0; kk < KW; ++kk) {
            const int k = warp + kk * NWARP;
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
                if (k < NK) {
                    const int cc = mb * 8 + gr;
                    if (cc < nc) {
                        const int nu0 = 2 * tk;
                        const int nu1 = nu0 + 1;
                        lrx_c2* ap = At + (((long long)k * nc + cc) * nb + b) * my + y0;
                        if (y0 + nu0 < my) {
                            double rx = acc[kk][mb][0], ry = acc[kk][mb][2];
                            if (!first_ch) { const lrx_c2 prev = ap[nu0]; rx += prev.x; ry += prev.y; }
                            if (last_ch) { rx *= g.scale; ry *= g.scale; }
                            lrx_c2 w; w.x = rx; w.y = ry;
                            ap[nu0] = w;
                        }
                        if (y0 + nu1 < my) {
                            double rx = acc[kk][mb][1], ry = acc[kk][mb][3];
                            if (!first_ch) { const lrx_c2 prev = ap[nu1]; rx += prev.x; ry += prev.y; }
                            if (last_ch) { rx *= g.scale; ry *= g.scale; }
                            lrx_c2 w; w.x = rx; w.y = ry;
                            ap[nu1] = w;
                        }
                    }
                }
                acc[kk][mb][0] = acc[kk][mb][1] = acc[kk][mb][2] = acc[kk][mb][3] = 0.0;
            }
        }
    } else {
        const unsigned long long t_off = (unsigned long long)t * (unsigned long long)g.combos;
        lrx_c2* sb = slots + (t_off + (unsigned long long)c) * SLOT;
#pragma unroll
        for (int kk = 0; kk < KW; ++kk) {
            const int k = warp + kk * NWARP;
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
                if (k < NK) {
                    lrx_c2 a0, a1;
                    a0.x = acc[kk][mb][0] * g.scale; a0.y = acc[kk][mb][2] * g.scale;
                    a1.x = acc[kk][mb][1] * g.scale; a1.y = acc[kk][mb][3] * g.scale;
                    lrx_c2* q = sb + ((k * MB + mb) * 8 + gr) * 8 + 2 * tk;
                    q[0] = a0;
                    q[1] = a1;
                }
                acc[kk][mb][0] = acc[kk][mb][1] = acc[kk][mb][2] = acc[kk][mb][3] = 0.0;
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) last_sh = atomicAdd(count + t * items + it, 1) == ngrp - 1;
        __syncthreads();
        if (last_sh) {
            __threadfence();
            for (int e = threadIdx.x; e < NK * nc * 8; e += blockDim.x) {
                const int nu = e % 8, cc = (e / 8) % nc, k = e / (8 * nc);
                if (y0 + nu < my) {
                    const unsigned o = (unsigned)((k * MB * 8 + cc) * 8 + nu);
                    double2 s_val = __ldcg(reinterpret_cast<const double2*>(
                        slots + (t_off + (unsigned long long)it) * SLOT + o));
                    for (int q = 1; q < ngrp; ++q) {
                        const double2 tv = __ldcg(reinterpret_cast<const double2*>(
                            slots + (t_off + (unsigned long long)q * items + it) * SLOT + o));
                        s_val.x += tv.x; s_val.y += tv.y;
                    }
                    lrx_c2 w; w.x = s_val.x; w.y = s_val.y;
                    At[(((long long)k * nc + cc) * nb + b) * my + y0 + nu] = w;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(LRX_THREADS, LRX_MINB) lrx_kconv_outer_decode(
    const lrx_c2* __restrict__ Lr, const lrx_c2* __restrict__ Rr, const lrx_v_t* __restrict__ V,
    const lrx_c2* __restrict__ Pcr, lrx_c2* __restrict__ A, lrx_c2* __restrict__ slots,
    int* __restrict__ count, DecodeGeo g) {
    extern __shared__ lrx_c2 smem[];
    __shared__ int last;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int gr = lane >> 2, tk = lane & 3, l16 = lane & 15;
    lrx_c2* const bank0 = smem;
    lrx_c2* const bank1 = smem + TR * RS;
#if LRX_VSTAGE
    lrx_v_t* const vs = reinterpret_cast<lrx_v_t*>(smem + 2 * TR * RS);
#endif
    const double2* L_raw = reinterpret_cast<const double2*>(Lr) + l16;
    const double2* R_raw = reinterpret_cast<const double2*>(Rr) + lane;
    const double2* P_raw = reinterpret_cast<const double2*>(Pcr) + lane;
    const int na = (int)g.na, nxb = (int)g.nxb, nxh = (int)g.nxh;
    const int nb = (int)g.nb, nyb = (int)g.nyb, items = (int)g.items, my = (int)g.my;
    const int n_chunks = (int)g.n_chunks, c_xh = (int)g.chunk_pairs, bt = (int)g.bt;
    const int t_groups = (int)g.t_groups, n_work = (int)g.work;
    const int nt_b = nb * t_groups, per_ph = nyb * nt_b;
    const unsigned l_step = (unsigned)(NK * H * 32);
    const unsigned p_step = (unsigned)(NK * MB * 64);

    double acc[BT_REG][KW][MB][4];
#pragma unroll
    for (int ti = 0; ti < BT_REG; ++ti)
#pragma unroll
        for (int kk = 0; kk < KW; ++kk)
#pragma unroll
            for (int mb = 0; mb < MB; ++mb)
                acc[ti][kk][mb][0] = acc[ti][kk][mb][1] = acc[ti][kk][mb][2] = acc[ti][kk][mb][3] = 0.0;

    for (int blk = blockIdx.x; blk < n_work; blk += gridDim.x) {
        // ph outer, yb middle, (b, tgrp) inner -> concurrent SMs share W_R[:, yb, :] in L2.
        const int ph = blk / per_ph;
        const int rem = blk - ph * per_ph;
        const int yb = rem / nt_b;
        const int rem2 = rem - yb * nt_b;
        const int b = rem2 / t_groups;
        const int tgrp = rem2 - b * t_groups;
        const int it = yb * nb + b;
        const int c = ph * items + it;
        const int t_beg = (tgrp * bt) / t_groups, t_end = ((tgrp + 1) * bt) / t_groups;
        const int xh0_ph = ph * (int)g.per, xh1_ph = min(nxh, xh0_ph + (int)g.per);
        const int ylim = min(8, my - yb * 8);
        const unsigned r_off = (unsigned)(b * nyb + yb) * l_step;

        for (int ch = 0; ch < n_chunks; ++ch) {
            const int xh0 = xh0_ph + ch * c_xh;
            if (xh0 >= xh1_ph) break;
            const int xh1 = min(xh1_ph, xh0 + c_xh);
            const bool first_ch = (ch == 0);
            const bool last_ch = (xh1 >= xh1_ph);

            for (int t_base = t_beg; t_base < t_end; t_base += BT_REG) {
                const int t_cur = min(BT_REG, t_end - t_base);
                for (int xh_idx = xh0; xh_idx < xh1; ++xh_idx) {
                    const int xb = xh_idx >> 1, xh = xh_idx & 1;
                    const int xlim = min(4, (int)g.mx - (xb * 8 + xh * 4));
#if LRX_VSTAGE
                    stage_v_half(vs, V, xb, xh, yb, g, threadIdx.x);
                    const lrx_v_t* v_src = vs;
                    bool v_pending = true;
#else
                    const lrx_v_t* v_src = V + ((long long)(xb * 8 + xh * 4) * my + yb * 8) * NK;
#endif
                    for (int a0 = 0; a0 < na; a0 += 2) {
                        const bool pair_a = (a0 + 1 < na);
                        const double2* pc0 = P_raw + (unsigned)(a0 * nxb + xb) * p_step;
                        if constexpr (BT_REG >= 2) {
                            if (!pair_a && g.r_stride == 0) {
                                // Odd trailing a (e.g. scalar na=1) with shared R across trials: pair (ti, ti+1).
                                const double2* rb = R_raw + r_off;
#pragma unroll
                                for (int ti = 0; ti < BT_REG; ti += 2) {
                                    if (ti < t_cur) {
                                        const bool pair_t = (ti + 1 < t_cur);
                                        const int t0 = t_base + ti;
                                        const int t1 = pair_t ? (t0 + 1) : t0;
                                        const double2* lb0 = L_raw + (long long)t0 * g.l_stride + xh * 16 +
                                                             (unsigned)(a0 * nxb + xb) * l_step;
                                        const double2* lb1 = L_raw + (long long)t1 * g.l_stride + xh * 16 +
                                                             (unsigned)(a0 * nxb + xb) * l_step;
                                        load_t_dual(bank0, bank1, lb0, lb1, rb, warp, lane, pair_t);
#if LRX_VSTAGE
                                        if (v_pending) { lrx_kbox::cp_async_wait_all(); v_pending = false; }
#endif
                                        __syncthreads();
                                        conv3_reg(bank0, bank1, v_src, my, xlim, ylim, warp, lane, pair_t);
                                        __syncthreads();
                                        decode_half(acc[ti], bank0, pc0, xh, warp, gr, tk);
                                        if (pair_t) decode_half(acc[ti + 1], bank1, pc0, xh, warp, gr, tk);
                                        __syncthreads();
                                    }
                                }
                                continue;
                            }
                        }
                        const double2* pc1 = pair_a ? (P_raw + (unsigned)((a0 + 1) * nxb + xb) * p_step) : pc0;
#pragma unroll
                        for (int ti = 0; ti < BT_REG; ++ti) {
                            if (ti < t_cur) {
                                const int t = t_base + ti;
                                const double2* Lt = L_raw + (long long)t * g.l_stride + xh * 16;
                                const double2* rb = R_raw + (long long)t * g.r_stride + r_off;
                                const double2* lb0 = Lt + (unsigned)(a0 * nxb + xb) * l_step;
                                const double2* lb1 = pair_a ? (Lt + (unsigned)((a0 + 1) * nxb + xb) * l_step) : lb0;
                                load_t_dual(bank0, bank1, lb0, lb1, rb, warp, lane, pair_a);
#if LRX_VSTAGE
                                if (v_pending) { lrx_kbox::cp_async_wait_all(); v_pending = false; }
#endif
                                __syncthreads();
                                conv3_reg(bank0, bank1, v_src, my, xlim, ylim, warp, lane, pair_a);
                                __syncthreads();
                                decode_half(acc[ti], bank0, pc0, xh, warp, gr, tk);
                                if (pair_a) decode_half(acc[ti], bank1, pc1, xh, warp, gr, tk);
                                __syncthreads();
                            }
                        }
                    }
                }
#pragma unroll
                for (int ti = 0; ti < BT_REG; ++ti) {
                    if (ti < t_cur)
                        flush_trial(acc[ti], A, slots, count, last, t_base + ti, c, it, b, yb,
                                    first_ch, last_ch, warp, gr, tk, g);
                }
                __syncthreads();
            }
        }
    }
}
)__lrx__";

struct DecodeGeo {                          // the embedded sources declare the same struct
    long long na, nxb, nxh, nb, nyb, mx, my, nc;
    long long pairs, items, per, combos;
    long long bt, t_groups, work, ngrp, n_chunks, chunk_pairs;
    long long l_stride, r_stride, a_stride;
    double scale;
};

static bool is_pow2_le8(int n) { return n >= 1 && n <= 8 && (n & (n - 1)) == 0; }

static int select_reg_mode(int nkx, int nky, int nkz) {
    const int nk = nkx * nky * nkz;
    if (nk <= 8) return 1;
    if (nk <= 64 && is_pow2_le8(nkx) && is_pow2_le8(nky) && is_pow2_le8(nkz)) return 2;
    return 0;
}

// ctx, nkx, nky, nkz, K, MB, conj_r, fma, vstage, vreal
using DKey = std::tuple<CUcontext, int, int, int, int, int, int, int, int, int>;
static std::map<DKey, Built> g_dcache;
static std::map<DKey, std::string> g_dfail;

static ffi::Error build_decode(int nkx, int nky, int nkz, int K, int mb, int conj_r, int fma, int vreal,
                               std::string_view mathdx_root, std::string_view cubin_dir, const Built** out) {
    const DriverApi& api = driver_api();
    if (!api.ok) return fail("driver-api resolve", api.err);
    CUcontext ctx = nullptr;
    CUresult cr = api.CtxGetCurrent(&ctx);
    if (cr != CUDA_SUCCESS || ctx == nullptr) {
        if (cudaFree(nullptr) != cudaSuccess) return fail("context bind", "cudaFree(0)");
        cr = api.CtxGetCurrent(&ctx);
        if (cr != CUDA_SUCCESS || ctx == nullptr) return fail("cuCtxGetCurrent", err_string(cr));
    }
    int dev = 0, cc_major = 0, cc_minor = 0, smem_optin = 0, smem_sm = 0, sms = 0, l2_bytes = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return fail("device attributes", "cudaDeviceGetAttribute");
    if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) != cudaSuccess) l2_bytes = 0;

    const lrx_kbox::Geometry geo{nkx, nky, nkz};
    const long long nk = static_cast<long long>(nkx) * nky * nkz;
    const long long v_elem_bytes = vreal ? 8LL : 16LL;
    const int reg_mode = select_reg_mode(nkx, nky, nkz);

    long long smem2 = 0, smemv = 0;
    int threads = kThreads, minb = 1, bt_reg = 1;
    if (reg_mode > 0) {
        const long long rs = nk | 1LL;
        const long long vrs = nk | 1LL;
        smem2 = 2LL * 32LL * rs * 16LL;
        smemv = smem2 + 32LL * vrs * v_elem_bytes;
    } else {
        smem2 = 2LL * kTile * kTile * geo.rs() * 16LL;
        smemv = smem2 + static_cast<long long>(kTile) * kTile * nk * v_elem_bytes;
    }
    const int vstage = smemv + 16 <= smem_optin ? 1 : 0;
    const long long smem = vstage ? smemv : smem2;
    if (reg_mode > 0) {
        const long long kw256 = (nk + 7) / 8;
        if (2LL * (smem + 16) <= smem_sm && kw256 * mb <= 8) {
            threads = 256;
            minb = 2;
        } else {
            threads = 512;
            minb = 1;
        }
        const long long kw = (nk + (threads / 32) - 1) / (threads / 32);
        const int max_axis = std::max({nkx, nky, nkz});
        // E_REG == 8 uses 32 fp64-half regs in conv3_reg, so cap acc to 4 blocks to stay spill-free.
        const int max_acc_blocks = (reg_mode == 2 && max_axis == 8) ? 4 : 8;
        if (kw * mb <= 8) {
            const int raw_bt = static_cast<int>(max_acc_blocks / std::max(1LL, kw * mb));
            bt_reg = raw_bt >= 4 ? 4 : (raw_bt >= 2 ? 2 : 1);
        }
    }

    const DKey key{ctx, nkx, nky, nkz, K, mb, conj_r, fma, vstage, vreal};
    std::lock_guard<std::mutex> lock(g_mu);
    if (auto it = g_dcache.find(key); it != g_dcache.end()) { *out = &it->second; return ffi::Error::Success(); }
    if (auto it = g_dfail.find(key); it != g_dfail.end()) return fail("kernel build (cached failure)", it->second);
    auto sticky = [&](const char* where, const std::string& why,
                      ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
        g_dfail.emplace(key, std::string(where) + " -- " + why);
        return fail(where, why, code);
    };
    if (cc_major < 8)
        return sticky("GATE mathdx-kconv-outer-arch", "got sm_" + std::to_string(cc_major * 10 + cc_minor) +
                      "; want sm_80+ (fp64 mma.m8n8k4); fix: none here -- the router keeps the unfused chain",
                      ffi::ErrorCode::kFailedPrecondition);
    const long long kw = (nk + threads / 32 - 1) / (threads / 32);
    if (smem2 + 16 > smem_optin || kw * mb > 8) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-outer-decode-tile: got k-grid (" << nkx << "," << nky << "," << nkz << "), "
           << mb << " c blocks: two banks " << smem2 << " B (want <= " << smem_optin << " B of opt-in shared "
              "memory) and " << kw * mb << " accumulator blocks per lane (want <= 8, the register file); fix: none "
              "here -- ffi.fft.klead_outer_decode_refusal routes such a shape to the outer conv + XLA decode";
        return sticky("tile", os.str(), ffi::ErrorCode::kInvalidArgument);
    }
    std::string why;
    const std::string cuda_inc = rtc::toolkit_include(&why);
    if (cuda_inc.empty()) return sticky("CUDA toolkit headers for NVRTC", why);
    const std::string root(mathdx_root);
    if (!rtc::exists(root + "/include/cufftdx.hpp"))
        return sticky("GATE mathdx-headers", "got no cufftdx.hpp under " + root + "/include; want the "
                      "nvidia-mathdx wheel; fix: pip install nvidia-mathdx", ffi::ErrorCode::kFailedPrecondition);
    rtc::Program prog;
    prog.src = reg_mode > 0 ? kDecodeRegSrc : kDecodeSrc;
    prog.name = reg_mode > 0 ? "lrx_kconv_outer_decode_reg.cu" : "lrx_kconv_outer_decode.cu";
    prog.headers = {{kbox::kHeaderName, kbox::kHeaderSrc}};
    prog.defs = {
        "--std=c++17", "--device-as-default-execution-space", "--generate-line-info",
        "--gpu-architecture=sm_" + std::to_string(cc_major) + std::to_string(cc_minor),
        "-DLRX_NX=" + std::to_string(nkx), "-DLRX_NY=" + std::to_string(nky), "-DLRX_NZ=" + std::to_string(nkz),
        "-DLRX_K=" + std::to_string(K), "-DLRX_THREADS=" + std::to_string(threads),
        "-DLRX_MINB=" + std::to_string(minb), "-DLRX_MB=" + std::to_string(mb),
        "-DLRX_CONJ=" + std::to_string(conj_r), "-DLRX_FMA=" + std::to_string(fma),
        "-DLRX_VSTAGE=" + std::to_string(vstage), "-DLRX_VREAL=" + std::to_string(vreal),
        "-DLRX_REGMODE=" + std::to_string(reg_mode), "-DLRX_BTREG=" + std::to_string(bt_reg),
        "-DLRX_SM=" + std::to_string(cc_major * 100 + cc_minor * 10)};
    rtc::mathdx_toolchain(root, cuda_inc, "cufftdx", &prog);
    prog.kernel = "lrx_kconv_outer_decode";
    std::string missing;
    const std::string key_hex = rtc::hex16(rtc::key(prog, &missing));
    const std::string dir(missing.empty() ? std::string(cubin_dir) : std::string());
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/kconv_outer_dec_" << nkx << "x" << nky << "x" << nkz << "_K" << K << "_mb" << mb
             << "_c" << conj_r << (fma ? "_fma" : "") << (vstage ? "_vs" : "_vl2") << (vreal ? "_vr" : "")
             << "_r" << reg_mode << "_b" << bt_reg << "_sm" << cc_major << cc_minor << "_" << key_hex << ".cubin";
        path = name.str();
    }
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &err)) return sticky(where.c_str(), err);
    Built b;
    b.fn = img.fn;
    b.smem = static_cast<int>(smem);
    b.minb = minb;
    b.sms = sms;
    b.l2_bytes = l2_bytes;
    b.threads = threads;
    b.reg_mode = reg_mode;
    b.bt_reg = bt_reg;
    cr = api.FuncSetAttribute(b.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, b.smem);
    if (cr != CUDA_SUCCESS) return sticky("cuFuncSetAttribute", err_string(cr));
    if (mklpin::announce_here() || mklpin::debug_print_here()) {
        std::fprintf(stderr, "[kconv_outer] decode %s kgrid=(%d,%d,%d) K=%d c-blocks=%d conj_r=%d K-sum=%s "
                     "V=%s/%s mode=%s bt_reg=%d sm_%d%d in %.1f ms (%d threads, %d blocks/SM, smem=%d B of %d, "
                     "cubin %s)\n",
                     img.from_disk ? "disk-cache hit" : "NVRTC built", nkx, nky, nkz, K, mb, conj_r,
                     fma ? "fma" : "dmma", vstage ? "staged" : "L2", vreal ? "f64" : "c128",
                     reg_mode == 2 ? "reg-shfl" : (reg_mode == 1 ? "reg-1lane" : "smem-fusedx"), bt_reg,
                     cc_major, cc_minor, img.ms, threads, minb, b.smem, smem_optin,
                     path.empty() ? "not cached (no cubin_dir)"
                                  : (img.from_disk ? path.c_str() : (img.stored ? "stored" : "store FAILED")));
    }
    *out = &(g_dcache[key] = b);
    return ffi::Error::Success();
}

struct DecodePlan {
    long long ngrp;
    long long t_groups;
    long long n_chunks;
    long long chunk_units;
};

// Unified 2-D (ngrp, t_groups) cost search: jointly balances SM wave occupancy (over slots_resident
// = sms * minb), scratch cost (capped to <= 256 MiB and bt * u_bytes / 16), in-SMEM/L2 W_R reuse
// across trials, and yb-outer L2 chunking (with n_chunks = 1 whenever a single pass fits or tb <= bt_reg).
static DecodePlan plan_decode_grid(long long items, long long work_units, long long bt,
                                   long long slots_resident, long long slot_bytes, long long u_bytes,
                                   long long l2_bytes, long long nb, long long nyb, long long v_unit_bytes,
                                   long long a_tile_bytes, long long na, int bt_reg, bool is_reg_mode) {
    DecodePlan best{1, 1, 1, work_units};
    double best_cost = 1e30;
    const long long max_scratch = std::min(256LL << 20, std::max(bt * items * slot_bytes, (bt * u_bytes) / 16));
    const long long slots = std::max(1LL, slots_resident);
    const long long reg_cap = std::max(1LL, static_cast<long long>(bt_reg));

    for (long long t_grp = 1; t_grp <= bt; ++t_grp) {
        const long long tb_max = (bt + t_grp - 1) / t_grp;
        const long long actual_tg = (bt + tb_max - 1) / tb_max;
        if (actual_tg != t_grp) continue;
        // Per-trial effective work factor: slight advantage when bt_reg > 1 reuses staged V across trials.
        const double reuse_div = static_cast<double>(std::min(tb_max, reg_cap));
        const double trial_factor = 1.0 + 0.08 / reuse_div;

        for (long long ngrp = 1; ngrp <= work_units; ++ngrp) {
            const long long per = (work_units + ngrp - 1) / ngrp;
            const long long actual_ng = (work_units + per - 1) / per;
            if (actual_ng != ngrp) continue;
            if (ngrp > 1 && bt * items * ngrp * slot_bytes > max_scratch) break;

            const long long total_blocks = items * ngrp * t_grp;
            const long long waves = (total_blocks + slots - 1) / slots;
            const double flush_pen = (ngrp > 1) ? (3.5 * static_cast<double>(tb_max)) : 0.5;
            const double cost = static_cast<double>(waves) *
                                (static_cast<double>(per * tb_max) * trial_factor + flush_pen);
            if (cost < best_cost) {
                best_cost = cost;
                best.ngrp = ngrp;
                best.t_groups = t_grp;
                best.chunk_units = per;
            }
            if (ngrp > 1 && total_blocks >= 4 * slots) break;
        }
    }

    best.n_chunks = 1;
    const long long tb_max = (bt + best.t_groups - 1) / best.t_groups;
    const long long passes_per_block = (tb_max + reg_cap - 1) / reg_cap;
    const long long x_tiles = is_reg_mode ? work_units : (work_units / std::max(1LL, na));
    if (best.ngrp == 1 && passes_per_block > 1 && l2_bytes > 0 && x_tiles > 1) {
        // With yb-outer, (b, tgrp) inner: at most ceil(slots / (nb * t_groups)) distinct yb tiles
        // are active concurrently in L2.
        const long long active_yb = std::min(nyb, (slots + nb * best.t_groups - 1) / (nb * best.t_groups));
        const long long l2_budget = (l2_bytes * 3) / 5;
        const long long max_x = std::max(1LL, l2_budget / std::max(1LL, active_yb * v_unit_bytes));
        if (max_x < x_tiles) {
            const long long cand_chunks = (x_tiles + max_x - 1) / max_x;
            const long long v_saved = (passes_per_block - 1) * x_tiles * v_unit_bytes;
            const long long a_extra = 2LL * (cand_chunks - 1) * tb_max * a_tile_bytes;
            if (v_saved > a_extra) {
                const long long chunk_x = (x_tiles + cand_chunks - 1) / cand_chunks;
                best.chunk_units = is_reg_mode ? chunk_x : (chunk_x * na);
                best.n_chunks = (work_units + best.chunk_units - 1) / best.chunk_units;
            }
        }
    }
    return best;
}

// Lr ([bl,] na, nxb, nk, H, 8, 4), Rr ([br,] nb, nyb, nk, H, 8, 4), V (mx, my, nk) [c128 or f64],
// Pcr (na, nxb, nk, MB, 2, 8, 4) -> A ([bt,] nk, nc, nb, my), complex128.
// Scratch: the combo slots and one counter per (t, item) when ngrp > 1; zero scratch when ngrp == 1.
static ffi::Error KleadOuterDecode(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Lr,
                                   ffi::AnyBuffer Rr, ffi::AnyBuffer V, ffi::AnyBuffer Pcr,
                                   ffi::Result<ffi::AnyBuffer> A, int64_t nkx, int64_t nky, int64_t nkz,
                                   double scale, int64_t conj_r, int64_t ksum, std::string_view mathdx_root,
                                   std::string_view cubin_dir) {
    auto bad = [](const std::string& why) { return fail("klead outer decode", why, ffi::ErrorCode::kInvalidArgument); };
    if (ksum != 0 && ksum != 1) return bad("ksum must be 0 (fp64 tensor cores) or 1 (fp64 FMA)");
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-axis: got k-grid (" << nkx << "," << nky << "," << nkz
           << "); want every axis in [1, " << kAxisMax << "] (the fp64 cuFFTDx thread-FFT limit)";
        return bad(os.str());
    }
    const auto C = ffi::DataType::C128;
    const auto F = ffi::DataType::F64;
    if (Lr.element_type() != C || Rr.element_type() != C || Pcr.element_type() != C || A->element_type() != C ||
        (V.element_type() != C && V.element_type() != F))
        return bad("operands Lr, Rr, Pcr, A must be complex128 and V must be complex128 or float64");
    const int vreal = V.element_type() == F ? 1 : 0;
    const int64_t nk = nkx * nky * nkz;
    auto ld = Lr.dimensions(), rd = Rr.dimensions(), vd = V.dimensions(), pd = Pcr.dimensions(), ad = A->dimensions();
    const bool l_bat = ld.size() == 7;
    const bool r_bat = rd.size() == 7;
    const bool a_bat = ad.size() == 5;
    if ((!l_bat && ld.size() != 6) || (!r_bat && rd.size() != 6) || vd.size() != 3 || pd.size() != 7 ||
        (a_bat != (l_bat || r_bat)) || (!a_bat && ad.size() != 4))
        return bad("want Lr ([bl,]na,nxb,nk,H,8,4), Rr ([br,]nb,nyb,nk,H,8,4), V (mx,my,nk), "
                   "Pcr (na,nxb,nk,MB,2,8,4), A ([bt,]nk,nc,nb,my)");
    const int lo = l_bat ? 1 : 0, ro = r_bat ? 1 : 0, ao = a_bat ? 1 : 0;
    const int64_t bl = l_bat ? ld[0] : 1;
    const int64_t br = r_bat ? rd[0] : 1;
    const int64_t bt = a_bat ? ad[0] : 1;
    if ((bl != 1 && bl != bt) || (br != 1 && br != bt) || bt < 0)
        return bad("batched trial counts bl/br must be 1 or match A's batch dimension bt");
    const int64_t na = ld[lo + 0], nxb = ld[lo + 1], H = ld[lo + 3];
    const int64_t nb = rd[ro + 0], nyb = rd[ro + 1], mx = vd[0], my = vd[1], mb = pd[3];
    const int64_t nxh = (mx + 3) / 4;
    const int64_t nc = ad[ao + 1], items = nb * nyb, pairs = na * nxb;
    if (ld[lo + 2] != nk || ld[lo + 4] != 8 || ld[lo + 5] != 4 || rd[ro + 2] != nk || rd[ro + 3] != H ||
        rd[ro + 4] != 8 || rd[ro + 5] != 4 || vd[2] != nk || pd[0] != na || pd[1] != nxb || pd[2] != nk ||
        pd[4] != 2 || pd[5] != 8 || pd[6] != 4 || nxb != (mx + 7) / 8 || nyb != (my + 7) / 8 || H < 1 || mb < 1 ||
        nc < 1 || nc > 8 * mb || ad[ao + 0] != nk || ad[ao + 2] != nb || ad[ao + 3] != my)
        return bad("operand shapes disagree (ffi.fft.make_local_kconv_klead_outer_decode builds them)");
    if (mx * my * nk >= (int64_t(1) << 31) || na * nxb * nk * mb * 64 >= (int64_t(1) << 31) ||
        na * nxb * nk * H * 32 >= (int64_t(1) << 31) || nb * nyb * nk * H * 32 >= (int64_t(1) << 31) ||
        nk * nc * nb * my >= (int64_t(1) << 31))
        return bad("an operand holds >= 2^31 elements (the load's 32-bit offsets); split the call");
    if (bt * items * pairs == 0) return ffi::Error::Success();
    const Built* k = nullptr;
    if (ffi::Error e = build_decode(static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                                    static_cast<int>(4 * H), static_cast<int>(mb), conj_r ? 1 : 0, static_cast<int>(ksum),
                                    vreal, mathdx_root, cubin_dir, &k);
        !e.success())
        return e;
    const bool is_reg = k->reg_mode > 0;
    const long long work_units = is_reg ? nxh : pairs;
    const long long slot_bytes = nk * mb * 64 * 16;
    const long long slots_resident = static_cast<long long>(k->sms) * k->minb;
    const long long v_unit_bytes = (is_reg ? 32LL : 64LL) * nk * (vreal ? 8LL : 16LL);
    const long long a_tile_bytes = nk * nc * 8LL * 16LL;
    const DecodePlan plan = plan_decode_grid(
        items, work_units, bt, slots_resident, slot_bytes, nk * na * mx * nb * my * 16,
        k->l2_bytes, nb, nyb, v_unit_bytes, a_tile_bytes, na, k->bt_reg, is_reg);
    const long long ngrp = plan.ngrp;
    const long long t_groups = plan.t_groups;
    const long long combos = items * ngrp;

    DecodeGeo g{};
    g.na = na; g.nxb = nxb; g.nxh = nxh; g.nb = nb; g.nyb = nyb; g.mx = mx; g.my = my; g.nc = nc;
    g.pairs = pairs; g.items = items;
    g.per = (work_units + ngrp - 1) / ngrp;
    g.combos = combos;
    g.bt = bt; g.t_groups = t_groups; g.work = combos * t_groups;
    g.ngrp = ngrp; g.n_chunks = plan.n_chunks; g.chunk_pairs = plan.chunk_units;
    g.l_stride = bl > 1 ? na * nxb * nk * H * 32 : 0;
    g.r_stride = br > 1 ? nb * nyb * nk * H * 32 : 0;
    g.a_stride = nk * nc * nb * my;
    g.scale = scale;
    if (g.work >= (int64_t(1) << 31) || bt * items >= (int64_t(1) << 31))
        return bad("too many (trial_group, phase, item) blocks for 32-bit indices");
    void* sp = nullptr;
    void* np = nullptr;
    if (ngrp > 1) {
        auto sl = scratch.Allocate(static_cast<size_t>(bt * g.combos * slot_bytes));
        auto cn = scratch.Allocate(static_cast<size_t>(bt * items * sizeof(int)));
        if (!sl.has_value() || !cn.has_value())
            return fail("klead outer decode", "scratch allocation (slots, counters)");
        if (cudaMemsetAsync(*cn, 0, static_cast<size_t>(bt * items * sizeof(int)), stream) != cudaSuccess)
            return fail("klead outer decode", "cudaMemsetAsync(counters)");
        sp = *sl;
        np = *cn;
    }
    const void* lp = Lr.untyped_data();
    const void* rp = Rr.untyped_data();
    const void* vp = V.untyped_data();
    const void* cp = Pcr.untyped_data();
    void* ap = A->untyped_data();
    void* args[] = {(void*)&lp, (void*)&rp, (void*)&vp, (void*)&cp, (void*)&ap, (void*)&sp, (void*)&np, (void*)&g};
    const long long grid = std::min<long long>(slots_resident, g.work);
    CUresult cr = driver_api().LaunchKernel(k->fn, static_cast<unsigned>(grid), 1, 1,
                                            static_cast<unsigned>(k->threads), 1, 1,
                                            static_cast<unsigned>(k->smem), reinterpret_cast<CUstream>(stream),
                                            args, nullptr);
    if (cr != CUDA_SUCCESS) return fail("cuLaunchKernel", err_string(cr));
    return ffi::Error::Success();
}

}  // namespace lorrax_ffi::kconv_outer

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadOuterCudaFfi, lorrax_ffi::kconv_outer::KleadOuterConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()   // L (nk, na, mx, K)
        .Arg<xla::ffi::AnyBuffer>()   // R (nk, K, nb, my)
        .Arg<xla::ffi::AnyBuffer>()   // V (mx, my, nk), R space, k-minor
        .Ret<xla::ffi::AnyBuffer>()   // U (nk, na, mx, nb, my)
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_r")
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadOuterKsumCudaFfi, lorrax_ffi::kconv_outer::KleadOuterConvKsum,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>()   // L (nk, na, mx, K)
        .Arg<xla::ffi::AnyBuffer>()   // R (nk, K, nb, my)
        .Arg<xla::ffi::AnyBuffer>()   // V (mx, my, nk), R space, k-minor
        .Ret<xla::ffi::AnyBuffer>()   // U (nk, na, mx, nb, my)
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_r")
        .Attr<int64_t>("ksum")        // 0: K sums on the fp64 tensor cores, 1: fp64 FMA (A/B)
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadOuterDecodeCudaFfi, lorrax_ffi::kconv_outer::KleadOuterDecode,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()   // Lr (na, nxb, nk, H, 8, 4)
        .Arg<xla::ffi::AnyBuffer>()   // Rr (nb, nyb, nk, H, 8, 4)
        .Arg<xla::ffi::AnyBuffer>()   // V (mx, my, nk), R space, k-minor
        .Arg<xla::ffi::AnyBuffer>()   // Pcr (na, nxb, nk, MB, 2, 8, 4)
        .Ret<xla::ffi::AnyBuffer>()   // A (nk, nc, nb, my)
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_r")
        .Attr<int64_t>("ksum")        // 0: K sums on the fp64 tensor cores (default), 1: fp64 FMA
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));
