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

#include "../common/kconv_abi.h"
#include "../common/mkl_thread_pin.h"
#include "../common/rtc_build.h"
#include "kbox_stage.cuh"          // host half: Geometry
#include "kbox_stage_src.h"        // the same file as text, embedded into the NVRTC program
#include "kconv_abi_src.h"         // shared pure-POD ABI structs as text for NVRTC

#include <cuda.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace lorrax_ffi::kconv_outer {

namespace ffi = ::xla::ffi;

static constexpr int kAxisMax = 40;        // cuFFTDx fp64 thread-FFT limit
static constexpr int kThreads = 512;       // 16 warps; one line per thread in each axis pass
static constexpr int kTile = 8;            // the m8n8 block: 8 x rows by 8 y columns

using lorrax_ffi::kconv_abi::OuterGeo;
using lorrax_ffi::kconv_abi::DecodeGeo;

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
#include "kconv_abi.h"
using lorrax_ffi::kconv_abi::OuterGeo;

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
// Fresh threadIdx.x read with an empty asm barrier: stops nvcc LICM from hoisting thread-derived
// addresses/offsets (Lr+lane, Rr+lane, Pcr+lane, pcol, v_swiz) across conv3_group (E_REG == 8),
// which otherwise pushes live regs over 128 on 8x8x1 and spills loop-invariant scalars into local mem.
__device__ __forceinline__ int lrx_tid_fresh() {
    int t = threadIdx.x;
    asm volatile("" : "+r"(t));
    return t;
}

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
    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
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
    int smem = 0, smem_1v = 0, minb = 1, sms = 0, l2_bytes = 0, threads = kThreads, reg_mode = 0, bt_reg = 1;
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
    prog.headers = {{kbox::kHeaderName, kbox::kHeaderSrc},
                    {kconv_abi_src::kHeaderName, kconv_abi_src::kHeaderSrc}};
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
    b.smem_1v = static_cast<int>(smem);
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
// Unified TR=64 split-warp-group (512 threads = 2 groups x 8 warps, minb = 1) ping-pong outer
// decode kernel covering all k-grids:
//   * REG_MODE == 1 (NK <= 8): 1 full 3-D box per lane, 0 shuffles, 0 barriers, cufftdx::Thread<N>.
//   * REG_MODE == 2 (8 < NK <= 64, pow2 axes <= 8): warp-shuffle register-resident 3-D
//     cufftdx::Thread<N> FFTs (Z->Y->X with 2-stage/3-stage split-.x/.y butterfly swap, 0 pick4/pick8)
//     + bank-conflict-free XOR-swizzled V (VRS = NK, 16-byte cp.async.cg, scalarized vt).
//   * REG_MODE == 0 (general / larger grids): kbox_stage::conv3_fused_x on padded bank (RS = GK::RS).
//   * t-inner register blocking (BT_REG in {1, 2, 4}): pairs (a, ti) & (a, ti+1) on bank0/bank1
//     with decode_bank_dual (loads pc once for both trials) and stages V once per xb; single/odd
//     trials pair (a0, a0+1) on the same xb (sharing staged V) or (xb, xb+1) when na == 1.
static const char* kDecodeSrc = R"__lrx__(
#include <cufftdx.hpp>
typedef double lrx_real;
struct __align__(16) lrx_c2 { double x, y; };
#include "kbox_stage.cuh"
#include "kconv_abi.h"
using lorrax_ffi::kconv_abi::DecodeGeo;

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NK = NX * NY * NZ;
constexpr int KK = LRX_K, H = KK / 4, MB = LRX_MB, TR = 64, NWARP = LRX_THREADS / 32;
constexpr int GT = LRX_THREADS / 2, GW = NWARP / 2;   // 256 threads and 8 warps per group
constexpr int KW = (NK + NWARP - 1) / NWARP;
constexpr int REG_MODE = LRX_REGMODE;
constexpr int BT_REG = LRX_BTREG;
constexpr unsigned SLOT = NK * MB * 64;               // one combo's partial, complex elements
static_assert(KK % 4 == 0, "K is a multiple of the m8n8k4 chunk (the kconv call zero-pads)");
static_assert(LRX_THREADS == 512, "two groups of 8 warps");
static_assert(REG_MODE == 0 || REG_MODE == 1 || REG_MODE == 2, "REG_MODE must be 0, 1, or 2");
static_assert(BT_REG == 1 || BT_REG == 2 || BT_REG == 4, "BT_REG must be 1, 2, or 4");
using GK = lrx_kbox::Geo<NX, NY, NZ>;
#if LRX_REGMODE > 0
constexpr int RS = NK | 1;
#else
constexpr int RS = GK::RS;
#endif
#if LRX_VSTAGE
#if LRX_REGMODE == 2
constexpr int VRS = NK;
#elif LRX_REGMODE == 1
constexpr int VRS = NK | 1;
#else
constexpr int VRS = NK;
#endif
constexpr bool V_CP16 = (!LRX_VREAL) || ((VRS % 2 == 0) && (NK % 2 == 0));
#endif

// Named barriers: 0 is __syncthreads; 1, 2 the two warp groups; 7 V-ready hand-off (512 threads).
constexpr int BAR_G = 1;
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
    __device__ __forceinline__ void operator()() const { bar_sync(id, GT); }
};
#if LRX_VSTAGE
__device__ __forceinline__ void cp_async_cg16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem) : "memory");
}
#endif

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

// Fresh threadIdx.x read with an empty asm barrier: stops nvcc LICM from hoisting thread-derived
// addresses/offsets (Lr+lane, Rr+lane, Pcr+lane, pcol, v_swiz) across conv3_group (E_REG == 8),
// which otherwise pushes live regs over 128 on 8x8x1 and spills loop-invariant scalars into local mem.
__device__ __forceinline__ int lrx_tid_fresh() {
    int t = threadIdx.x;
    asm volatile("" : "+r"(t));
    return t;
}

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
    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+d"(d0), "+d"(d1) : "d"(a), "d"(b));
}
#endif
__device__ __forceinline__ int fperm(int x) { return 3 * (x & 1) + 4 * ((x >> 1) & 1); }
__device__ __forceinline__ int pcol(int x, int y) { return x * 8 + (y ^ fperm(x)); }

#if LRX_REGMODE == 2
__host__ __device__ constexpr int ilog2_ct(int n) {
    int r = 0;
    while ((1 << r) < n) ++r;
    return r;
}
__host__ __device__ constexpr int max3_ct(int a, int b, int c) {
    return (a > b ? (a > c ? a : c) : (b > c ? b : c));
}

constexpr int E_REG = max3_ct(NX, NY, NZ);
constexpr int S_LANE = NK / E_REG;
constexpr int LOG_E = ilog2_ct(E_REG);
constexpr int LOG_S = ilog2_ct(S_LANE);
constexpr int BPW = 32 / S_LANE;
constexpr int LX = ilog2_ct(NX), LY = ilog2_ct(NY), LZ = ilog2_ct(NZ);
constexpr bool BANK_YXZ = (LZ >= LY);

// Bank k-index permutation: puts Z in the high bits (loaded directly into registers for the
// first Z-axis pass, 0 swap when NZ == E_REG) and Y/X in the low lane bits so that after
// Z -> Y -> X passes, bit 0 is ALWAYS in `lane` -> 16-byte aligned, 0-bank-conflict V swizzle.
__device__ __forceinline__ int bank_k(int k) {
    const int kz = k & (NZ - 1);
    const int ky = (k >> LZ) & (NY - 1);
    const int kx = k >> (LY + LZ);
    if constexpr (BANK_YXZ) return (kz << (LX + LY)) | (kx << LY) | ky;
    else                    return (kz << (LX + LY)) | (ky << LX) | kx;
}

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
    constexpr AxisSwap sw_z = plan_bring(init_bitmap(), 0, LZ);
    if constexpr (STEP == 0) return sw_z;
    constexpr AxisSwap sw_y = plan_bring(sw_z.after, LZ, LY);
    if constexpr (STEP == 1) return sw_y;
    return plan_bring(sw_y.after, LY + LZ, LX);
}
__host__ __device__ constexpr BitMap bm_mid_ct() { return sw_step<2>().after; }

struct SwizPlan {
    int n;
    int bit[4];
};
__host__ __device__ constexpr SwizPlan v_swiz_plan() {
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
__host__ __device__ constexpr bool v_swiz_valid() {
    constexpr SwizPlan sp = v_swiz_plan();
    for (int d = 0; d < sp.n; ++d)
        if (sp.bit[d] <= 0 || sp.bit[d] >= LX + LY + LZ) return false;
    return true;
}
static_assert(v_swiz_valid(), "v_swiz must preserve bit 0 (16B alignment) and stay < NK");

__device__ __forceinline__ int v_swiz(int j) {
    constexpr SwizPlan sp = v_swiz_plan();
    int x = 0;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        if (d < sp.n) x |= (((j >> d) & 1) << sp.bit[d]);
    }
    return x;
}

// 1-bit split-.x/.y butterfly stage: swaps register bit log2(STRIDE) with lane bit MASK.
// Processes all .x halves then all .y halves so peak live temps stay <= 4 regs (W=2) / 8 regs (W=3)
// and SEL count drops 3-4.7x vs pick4_v/pick8_v (96->32 for W=2, 448->96 for W=3).
template <int N_ELEM, int STRIDE, int MASK>
__device__ __forceinline__ void butterfly_stage(lrx_c2* p, int sl) {
    const bool b = (sl & MASK) != 0;
#pragma unroll
    for (int i = 0; i < N_ELEM; i += 2 * STRIDE) {
#pragma unroll
        for (int k = 0; k < STRIDE; ++k) {
            const int a = i + k, c = a + STRIDE;
            const double sx = b ? p[a].x : p[c].x;
            const double rx = __shfl_xor_sync(0xffffffffu, sx, MASK);
            if (b) p[a].x = rx;
            else p[c].x = rx;
        }
    }
#pragma unroll
    for (int i = 0; i < N_ELEM; i += 2 * STRIDE) {
#pragma unroll
        for (int k = 0; k < STRIDE; ++k) {
            const int a = i + k, c = a + STRIDE;
            const double sy = b ? p[a].y : p[c].y;
            const double ry = __shfl_xor_sync(0xffffffffu, sy, MASK);
            if (b) p[a].y = ry;
            else p[c].y = ry;
        }
    }
}

template <int W, int M0, int M1, int M2>
__device__ __forceinline__ void warp_swap_mask(lrx_c2 (&r)[E_REG], int sl) {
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
#elif LRX_REGMODE == 1
constexpr int E_REG = 0;
__device__ __forceinline__ int bank_k(int k) { return k; }
__device__ __forceinline__ int v_swiz(int /*j*/) { return 0; }
#else
constexpr int E_REG = 0;
__device__ __forceinline__ int bank_k(int k) { return GK::at(k); }
__device__ __forceinline__ int v_swiz(int /*j*/) { return 0; }
#endif

// Load: bank[pcol(x, y) * RS + bank_k(k)] = T[k, a, 8 xb + x, b, 8 yb + y] = sum_K L R.
// Software-pipelined prefetch: issue next (k, h) __ldg loads into separate registers BEFORE
// issuing the current 4 DMMAs so ptxas overlaps L2/L1 load latency with tensor-core execution.
// For BT_REG >= 2 or E_REG >= 8, step constant-offset pointers lp/rp from a fresh tid so nvcc
// emits [base + imm] loads and does not keep Lr+lane/Rr+lane/col0/col1 live across conv3_group.
__device__ __forceinline__ void load_t(lrx_c2* bank, const double2* lb, const double2* rb,
                                       int wl, int gr, int tk) {
    constexpr bool STEP_PTR = (BT_REG >= 2) || (E_REG >= 8);
    int lane_l = 0;
    if constexpr (STEP_PTR) {
        const int tid_l = lrx_tid_fresh();
        lane_l = tid_l & 31;
        wl = (tid_l >> 5) & 7;
        gr = lane_l >> 2;
        tk = lane_l & 3;
    }
    (void)lane_l;
    const int col0 = pcol(gr, 2 * tk) * RS;
    const int col1 = pcol(gr, 2 * tk + 1) * RS;
    constexpr bool FULL_2K = (NK >= 2 * GW) && (NK % (2 * GW) == 0);
    auto dmma4 = [](double& re0, double& re1, double& im0, double& im1, double2 lv, double2 rv) {
        lrx_dmma(re0, re1, lv.x, rv.x);
#if LRX_CONJ
        lrx_dmma(im0, im1, lv.x, -rv.y);
        lrx_dmma(re0, re1, lv.y, rv.y);
#else
        lrx_dmma(im0, im1, lv.x, rv.y);
        lrx_dmma(re0, re1, -lv.y, rv.y);
#endif
        lrx_dmma(im0, im1, lv.y, rv.x);
    };
    if constexpr (STEP_PTR) {
        const double2* lp = lb + (unsigned)(wl * H * 32 + lane_l);
        const double2* rp = rb + (unsigned)(wl * H * 32 + lane_l);
        constexpr int K_STEP = GW * H * 32;
        if constexpr (FULL_2K) {
            double2 lv0 = __ldg(lp);
            double2 rv0 = __ldg(rp);
#pragma unroll 1
            for (int k = wl; k < NK; k += 2 * GW) {
                const int k1 = k + GW;
                double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
                double2 lv1, rv1;
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    const int off = (h + 1 == H) ? K_STEP : ((h + 1) * 32);
                    if ((h & 1) == 0) {
                        lv1 = __ldg(lp + off);
                        rv1 = __ldg(rp + off);
                        dmma4(re0, re1, im0, im1, lv0, rv0);
                    } else {
                        lv0 = __ldg(lp + off);
                        rv0 = __ldg(rp + off);
                        dmma4(re0, re1, im0, im1, lv1, rv1);
                    }
                }
                const int bk0 = bank_k(k);
                bank[col0 + bk0] = {re0, im0};
                bank[col1 + bk0] = {re1, im1};
                lp += K_STEP;
                rp += K_STEP;
                double2 lcur = (H & 1) ? lv1 : lv0;
                double2 rcur = (H & 1) ? rv1 : rv0;
                re0 = re1 = im0 = im1 = 0.0;
                const int k2 = k + 2 * GW;
                const bool has_k2 = (k2 < NK);
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    double2 lnxt, rnxt;
                    if (h + 1 < H) {
                        lnxt = __ldg(lp + (h + 1) * 32);
                        rnxt = __ldg(rp + (h + 1) * 32);
                    } else if (has_k2) {
                        lnxt = __ldg(lp + K_STEP);
                        rnxt = __ldg(rp + K_STEP);
                    }
                    dmma4(re0, re1, im0, im1, lcur, rcur);
                    lcur = lnxt;
                    rcur = rnxt;
                }
                lv0 = lcur;
                rv0 = rcur;
                lp += K_STEP;
                rp += K_STEP;
                const int bk1 = bank_k(k1);
                bank[col0 + bk1] = {re0, im0};
                bank[col1 + bk1] = {re1, im1};
            }
        } else {
#pragma unroll 1
            for (int k = wl; k < NK; k += GW) {
                double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
                double2 lv = __ldg(lp);
                double2 rv = __ldg(rp);
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    double2 lv_nxt, rv_nxt;
                    if (h + 1 < H) {
                        lv_nxt = __ldg(lp + (h + 1) * 32);
                        rv_nxt = __ldg(rp + (h + 1) * 32);
                    }
                    dmma4(re0, re1, im0, im1, lv, rv);
                    if (h + 1 < H) { lv = lv_nxt; rv = rv_nxt; }
                }
                lp += K_STEP;
                rp += K_STEP;
                const int bk = bank_k(k);
                bank[col0 + bk] = {re0, im0};
                bank[col1 + bk] = {re1, im1};
            }
        }
    } else if constexpr (FULL_2K) {
        double2 lv0 = __ldg(lb + (unsigned)((wl * H) * 32));
        double2 rv0 = __ldg(rb + (unsigned)((wl * H) * 32));
#pragma unroll 1
        for (int k = wl; k < NK; k += 2 * GW) {
            const int k1 = k + GW;
            // Step A: k (prefetched in lv0, rv0)
            double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
            double2 lv1, rv1;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const bool last_h = (h + 1 == H);
                const unsigned nxt = last_h ? (unsigned)((k1 * H) * 32)
                                            : (unsigned)((k * H + h + 1) * 32);
                if ((h & 1) == 0) {
                    lv1 = __ldg(lb + nxt);
                    rv1 = __ldg(rb + nxt);
                    dmma4(re0, re1, im0, im1, lv0, rv0);
                } else {
                    lv0 = __ldg(lb + nxt);
                    rv0 = __ldg(rb + nxt);
                    dmma4(re0, re1, im0, im1, lv1, rv1);
                }
            }
            const int bk0 = bank_k(k);
            bank[col0 + bk0] = {re0, im0};
            bank[col1 + bk0] = {re1, im1};
            // Step B: k1 = k + GW (prefetched in lv1 if H odd else lv0)
            double2 lcur = (H & 1) ? lv1 : lv0;
            double2 rcur = (H & 1) ? rv1 : rv0;
            re0 = re1 = im0 = im1 = 0.0;
            const int k2 = k + 2 * GW;
            const bool has_k2 = (k2 < NK);
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const bool last_h = (h + 1 == H);
                double2 lnxt, rnxt;
                if (!last_h) {
                    const unsigned nxt = (unsigned)((k1 * H + h + 1) * 32);
                    lnxt = __ldg(lb + nxt);
                    rnxt = __ldg(rb + nxt);
                } else if (has_k2) {
                    const unsigned nxt = (unsigned)((k2 * H) * 32);
                    lnxt = __ldg(lb + nxt);
                    rnxt = __ldg(rb + nxt);
                }
                dmma4(re0, re1, im0, im1, lcur, rcur);
                lcur = lnxt;
                rcur = rnxt;
            }
            lv0 = lcur;
            rv0 = rcur;
            const int bk1 = bank_k(k1);
            bank[col0 + bk1] = {re0, im0};
            bank[col1 + bk1] = {re1, im1};
        }
    } else {
#pragma unroll 1
        for (int k = wl; k < NK; k += GW) {
            double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
            double2 lv = __ldg(lb + (unsigned)((k * H) * 32));
            double2 rv = __ldg(rb + (unsigned)((k * H) * 32));
#pragma unroll
            for (int h = 0; h < H; ++h) {
                double2 lv_nxt, rv_nxt;
                if (h + 1 < H) {
                    lv_nxt = __ldg(lb + (unsigned)((k * H + h + 1) * 32));
                    rv_nxt = __ldg(rb + (unsigned)((k * H + h + 1) * 32));
                }
                dmma4(re0, re1, im0, im1, lv, rv);
                if (h + 1 < H) { lv = lv_nxt; rv = rv_nxt; }
            }
            const int bk = bank_k(k);
            bank[col0 + bk] = {re0, im0};
            bank[col1 + bk] = {re1, im1};
        }
    }
}

#if LRX_VSTAGE
// cp.async of the (xb, yb) V tile into vs[j * VRS + (k ^ v_swiz(j))]; padded cells zeroed.
__device__ __forceinline__ void stage_v(lrx_v_t* vs, const lrx_v_t* __restrict__ V, int xb, int yb,
                                        const DecodeGeo& g, int tid) {
    if constexpr (BT_REG >= 2 || E_REG >= 8) tid = lrx_tid_fresh() & (GT - 1);
    const int x0 = xb * 8, y0 = yb * 8;
    const int xlim = min(8, (int)g.mx - x0), ylim = min(8, (int)g.my - y0);
    const int my = (int)g.my;
    const lrx_v_t* vb = V + ((long long)x0 * g.my + y0) * NK;
    if constexpr (V_CP16 && LRX_VREAL) {
        constexpr int NK2 = (NK >= 2) ? (NK / 2) : 1;
        for (int o = tid; o < TR * NK2; o += GT) {
            const int k = (o % NK2) * 2, j = o / NK2;
            const int x = j >> 3, y = (j & 7) ^ fperm(x);
            lrx_v_t* dst = vs + j * VRS + (k ^ v_swiz(j));
            if (x < xlim && y < ylim)
                cp_async_cg16(dst, vb + (unsigned)((x * my + y) * NK + k));
            else
                *reinterpret_cast<double2*>(dst) = make_double2(0.0, 0.0);
        }
    } else if constexpr (V_CP16) {
        for (int o = tid; o < TR * NK; o += GT) {
            const int k = o % NK, j = o / NK;
            const int x = j >> 3, y = (j & 7) ^ fperm(x);
            lrx_v_t* dst = vs + j * VRS + (k ^ v_swiz(j));
            if (x < xlim && y < ylim)
                cp_async_cg16(dst, vb + (unsigned)((x * my + y) * NK + k));
            else
                *dst = lrx_vzero();
        }
    } else {
        for (int o = tid; o < TR * NK; o += GT) {
            const int k = o % NK, j = o / NK;
            const int x = j >> 3, y = (j & 7) ^ fperm(x);
            lrx_v_t* dst = vs + j * VRS + k;
            if (x < xlim && y < ylim)
                lrx_kbox::cp_async<static_cast<int>(sizeof(lrx_v_t))>(
                    dst, vb + (unsigned)((x * my + y) * NK + k));
            else
                *dst = lrx_vzero();
        }
    }
    lrx_kbox::cp_async_commit();
}

struct WaitVBoth {
    GroupSync gsync;
    bool active;
    bool is_g0;
    bool notify_g1;
    __device__ __forceinline__ void operator()() const {
        if (active) {
            if (is_g0) {
                lrx_kbox::cp_async_wait_all();
                gsync();
                if (notify_g1) bar_arrive(BAR_VREADY, LRX_THREADS);
            } else {
                bar_sync(BAR_VREADY, LRX_THREADS);
            }
        }
    }
};
struct WaitVGrp0 {
    GroupSync gsync;
    bool active;
    bool notify_g1;
    __device__ __forceinline__ void operator()() const {
        if (active) {
            lrx_kbox::cp_async_wait_all();
            gsync();
            if (notify_g1) bar_arrive(BAR_VREADY, LRX_THREADS);
        }
    }
};
struct WaitVGrp1 {
    bool active;
    __device__ __forceinline__ void operator()() const {
        if (active) bar_sync(BAR_VREADY, LRX_THREADS);
    }
};
#else
struct WaitVBoth {
    __device__ __forceinline__ void operator()() const {}
};
struct WaitVGrp0 {
    __device__ __forceinline__ void operator()() const {}
};
struct WaitVGrp1 {
    __device__ __forceinline__ void operator()() const {}
};
#endif

#if LRX_REGMODE == 0
struct MidL2 {
    const lrx_v_t* vb;
    int my, xlim, ylim;
    __device__ __forceinline__ lrx_c2 operator()(int j, int k, lrx_c2 val) const {
        const int x = j >> 3, y = (j & 7) ^ fperm(x);
        if (x < xlim && y < ylim)
            return lrx_vmul(val, lrx_vldg(vb + (unsigned)((x * my + y) * NK + k)));
        lrx_c2 z = {0.0, 0.0};
        return z;
    }
};
#if LRX_VSTAGE
struct MidStaged {
    const lrx_v_t* vs;
    int xlim, ylim;
    __device__ __forceinline__ lrx_c2 operator()(int j, int k, lrx_c2 val) const {
        const int x = j >> 3, y = (j & 7) ^ fperm(x);
        if (x < xlim && y < ylim) return lrx_vmul(val, vs[j * VRS + k]);
        lrx_c2 z = {0.0, 0.0};
        return z;
    }
};
#endif
#endif

// Per-group 3-D convolution + fused Mid on one TR=64 bank (8 warps = 256 threads).
// Calls wait_v() after box-0 IFFT (REG_MODE > 0) or z,y IFFT (REG_MODE == 0) so stage_v hides
// behind load_t + initial IFFT; all 256 group threads execute wait_v() unconditionally.
template <bool USE_STAGED, class WaitV>
__device__ __forceinline__ void conv3_group(
    lrx_c2* bank, const lrx_v_t* vs, const lrx_v_t* __restrict__ vb,
    int my, int xlim, int ylim, const WaitV& wait_v, int gtid, int wl, int lane,
    const GroupSync& gsync) {
    using cufftdx::fft_direction;
#if LRX_REGMODE == 0
    (void)wl; (void)lane;
#if LRX_VSTAGE
    if constexpr (USE_STAGED) {
        (void)vb; (void)my;
        lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
            bank, MidStaged{vs, xlim, ylim}, wait_v, gtid, GT, gsync);
    } else
#endif
    {
        (void)vs; (void)wait_v;
        lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
            bank, MidL2{vb, my, xlim, ylim}, gtid, GT, gsync);
    }
#elif LRX_REGMODE == 1
    (void)gtid; (void)gsync;
    const int j = wl * 32 + lane;
    lrx_c2 v[NK];
    if (wl < 2) {
#pragma unroll
        for (int k = 0; k < NK; ++k) v[k] = bank[j * RS + k];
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
    }
    wait_v();
    if (wl < 2) {
#if LRX_VSTAGE
        if constexpr (USE_STAGED) {
            (void)vb; (void)my; (void)xlim; (void)ylim;
            const lrx_v_t* vj = vs + j * VRS;
#pragma unroll
            for (int k = 0; k < NK; ++k) v[k] = lrx_vmul(v[k], vj[k]);
        } else
#endif
        {
            (void)vs;
            const int x = j >> 3, y = (j & 7) ^ fperm(x);
            if (x < xlim && y < ylim) {
                const lrx_v_t* vj = vb + (unsigned)((x * my + y) * NK);
#pragma unroll
                for (int k = 0; k < NK; ++k) v[k] = lrx_vmul(v[k], lrx_vldg(vj + k));
            } else {
#pragma unroll
                for (int k = 0; k < NK; ++k) { v[k].x = 0.0; v[k].y = 0.0; }
            }
        }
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
        for (int k = 0; k < NK; ++k) bank[j * RS + k] = v[k];
    }
#else  // LRX_REGMODE == 2
    (void)gtid; (void)gsync;
    if constexpr (BT_REG >= 2 || E_REG >= 8) {
        const int tid_c = lrx_tid_fresh();
        lane = tid_c & 31;
        wl = (tid_c >> 5) & 7;
    }
    constexpr BitMap bm_mid = bm_mid_ct();
    const int sl = lane & (S_LANE - 1);
    const int box_in_warp = lane >> LOG_S;
    int lane_k = 0;
#pragma unroll
    for (int p = 0; p < LOG_S; ++p) lane_k |= (((sl >> p) & 1) << bm_mid.lane[p]);
    constexpr int N_ITERS = (TR + GW * BPW - 1) / (GW * BPW);
#pragma unroll 1
    for (int iter = 0; iter < N_ITERS; ++iter) {
        const int j = (iter * GW + wl) * BPW + box_in_warp;
        const bool active = (TR % (GW * BPW) == 0) || (j < TR);
        lrx_c2 r[E_REG];
        if (active) {
            lrx_c2* bj = bank + j * RS + sl;
#pragma unroll
            for (int e = 0; e < E_REG; ++e) r[e] = bj[e * S_LANE];
            apply_bring<0>(r, sl);
            run_axis_cufftdx<NZ, fft_direction::inverse>(r);
            apply_bring<1>(r, sl);
            run_axis_cufftdx<NY, fft_direction::inverse>(r);
            apply_bring<2>(r, sl);
            run_axis_cufftdx<NX, fft_direction::inverse>(r);
        }
        if (iter == 0) wait_v();
        if (active) {
#if LRX_VSTAGE
            if constexpr (USE_STAGED) {
                (void)vb; (void)my; (void)xlim; (void)ylim;
                const lrx_v_t* vj = vs + j * VRS;
                const int lane_ks = lane_k ^ v_swiz(j);
#pragma unroll
                for (int e = 0; e < E_REG; ++e) {
                    const int rk = ((e & 1) << bm_mid.reg[0]) | (((e >> 1) & 1) << bm_mid.reg[1]) |
                                   (LOG_E > 2 ? (((e >> 2) & 1) << bm_mid.reg[2]) : 0);
                    const lrx_v_t vt = vj[lane_ks ^ rk];
                    r[e] = lrx_vmul(r[e], vt);
                }
            } else
#endif
            {
                (void)vs;
                const int x = j >> 3, y = (j & 7) ^ fperm(x);
                if (x < xlim && y < ylim) {
                    const lrx_v_t* vj = vb + (unsigned)((x * my + y) * NK);
                    constexpr int V_BATCH = (E_REG <= 4) ? E_REG : 4;
#pragma unroll
                    for (int e0 = 0; e0 < E_REG; e0 += V_BATCH) {
                        lrx_v_t vt[V_BATCH];
#pragma unroll
                        for (int q = 0; q < V_BATCH; ++q) {
                            const int e = e0 + q;
                            const int rk = ((e & 1) << bm_mid.reg[0]) | (((e >> 1) & 1) << bm_mid.reg[1]) |
                                           (LOG_E > 2 ? (((e >> 2) & 1) << bm_mid.reg[2]) : 0);
                            vt[q] = lrx_vldg(vj + (lane_k | rk));
                        }
#pragma unroll
                        for (int q = 0; q < V_BATCH; ++q) r[e0 + q] = lrx_vmul(r[e0 + q], vt[q]);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < E_REG; ++e) { r[e].x = 0.0; r[e].y = 0.0; }
                }
            }
            run_axis_cufftdx<NX, fft_direction::forward>(r);
            undo_bring<2>(r, sl);
            run_axis_cufftdx<NY, fft_direction::forward>(r);
            undo_bring<1>(r, sl);
            run_axis_cufftdx<NZ, fft_direction::forward>(r);
            undo_bring<0>(r, sl);
            lrx_c2* bj = bank + j * RS + sl;
#pragma unroll
            for (int e = 0; e < E_REG; ++e) bj[e * S_LANE] = r[e];
        }
    }
#endif
}

// Streaming evict-first load for one-shot Pcr tiles (avoids evicting reused Rr/V from L2).
__device__ __forceinline__ double2 lrx_ldcs_pc(const double2* __restrict__ p) {
    return __ldcs(p);
}

// Single-bank decode: A[k, c, nu] += conj(Pc[k, c, a, 8 xb + mu]) U[k, mu, nu].
// Software-pipelined 1-step-ahead prefetch of next (kk, h, mb) Pcr via __ldcs BEFORE issuing
// the current 4 DMMAs (single-buffered SMEM u to keep register pressure <= 128, 0 spills).
__device__ __forceinline__ void decode_bank(double (&acc)[KW][MB][4], const lrx_c2* bank,
                                            const double2* pb, int warp, int gr, int tk) {
    const int c0 = pcol(tk, gr) * RS;
    const int c1 = pcol(4 + tk, gr) * RS;
    constexpr int TOTAL = KW * 2 * MB;
    constexpr bool FULL_K = (NK % NWARP == 0);
    constexpr bool USE_PBK0 = (BT_REG >= 2) || (MB == 1);
    const double2* const pb_k0 = USE_PBK0 ? (pb + (unsigned)(warp * MB * 64)) : pb;
    auto pc_at = [&](int kk, int h, int mb) -> double2 {
        if constexpr (USE_PBK0) {
            return lrx_ldcs_pc(pb_k0 + ((kk * NWARP * MB + mb) * 2 + h) * 32);
        } else {
            const int k = warp + kk * NWARP;
            return lrx_ldcs_pc(pb + (unsigned)(((k * MB + mb) * 2 + h) * 32));
        }
    };
    if constexpr (FULL_K && TOTAL >= 2 && (USE_PBK0 || LRX_SM < 900)) {
        double2 pc = pc_at(0, 0, 0);
#pragma unroll
        for (int s = 0; s < TOTAL; ++s) {
            const int kk = s / (2 * MB);
            const int rem = s - kk * (2 * MB);
            const int h = rem / MB;
            const int mb = rem - h * MB;
            const lrx_c2 ub = bank[(h == 0 ? c0 : c1) + bank_k(warp + kk * NWARP)];
            double2 pc_nxt;
            if (s + 1 < TOTAL) {
                const int sn = s + 1;
                const int kkn = sn / (2 * MB);
                const int remn = sn - kkn * (2 * MB);
                const int hn = remn / MB;
                const int mbn = remn - hn * MB;
                pc_nxt = pc_at(kkn, hn, mbn);
            }
            lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc.x, ub.x);
            lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], pc.x, ub.y);
            lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc.y, ub.y);
            lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], -pc.y, ub.x);
            if (s + 1 < TOTAL) pc = pc_nxt;
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < KW; ++kk) {
            const int k = warp + kk * NWARP;
            if (k < NK) {
                const int bk = bank_k(k);
                double2 pc = pc_at(kk, 0, 0);
#pragma unroll
                for (int s = 0; s < 2 * MB; ++s) {
                    const int h = s / MB, mb = s - h * MB;
                    const lrx_c2 ub = bank[(h == 0 ? c0 : c1) + bk];
                    double2 pc_nxt;
                    if (s + 1 < 2 * MB) {
                        const int hn = (s + 1) / MB, mbn = (s + 1) - hn * MB;
                        pc_nxt = pc_at(kk, hn, mbn);
                    }
                    lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc.x, ub.x);
                    lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], pc.x, ub.y);
                    lrx_dmma(acc[kk][mb][0], acc[kk][mb][1], pc.y, ub.y);
                    lrx_dmma(acc[kk][mb][2], acc[kk][mb][3], -pc.y, ub.x);
                    if (s + 1 < 2 * MB) pc = pc_nxt;
                }
            }
        }
    }
}

// Dual-trial decode sharing one Pc load across bank0 (ti) and bank1 (ti+1), interleaving DMMAs
// and prefetching the next (kk, h, mb) Pcr via __ldcs from a single constant-offset base pointer
// pb_k0 (eliminates per-load 64-bit LEA/IMAD chains and prevents register spills on 8x8x1).
__device__ __forceinline__ void decode_bank_dual(double (&acc0)[KW][MB][4], double (&acc1)[KW][MB][4],
                                                 const lrx_c2* bank0, const lrx_c2* bank1,
                                                 const double2* pb, int /*warp_*/, int /*gr_*/, int /*tk_*/) {
    const int tid_d = lrx_tid_fresh();
    const int warp = tid_d >> 5, lane_d = tid_d & 31;
    const int gr = lane_d >> 2, tk = lane_d & 3;
    const int c0 = pcol(tk, gr) * RS;
    const int c1 = pcol(4 + tk, gr) * RS;
    constexpr int TOTAL = KW * 2 * MB;
    constexpr bool FULL_K = (NK % NWARP == 0);
    const double2* const pb_k0 = pb + (unsigned)(warp * MB * 64 + lane_d);
    auto pc_at = [&](int kk, int h, int mb) -> double2 {
        return lrx_ldcs_pc(pb_k0 + ((kk * NWARP * MB + mb) * 2 + h) * 32);
    };
    if constexpr (FULL_K && TOTAL >= 2) {
        double2 pc = pc_at(0, 0, 0);
#pragma unroll
        for (int s = 0; s < TOTAL; ++s) {
            const int kk = s / (2 * MB);
            const int rem = s - kk * (2 * MB);
            const int h = rem / MB;
            const int mb = rem - h * MB;
            const int col = (h == 0 ? c0 : c1) + bank_k(warp + kk * NWARP);
            const lrx_c2 u0 = bank0[col];
            const lrx_c2 u1 = bank1[col];
            double2 pc_nxt;
            if (s + 1 < TOTAL) {
                const int sn = s + 1;
                const int kkn = sn / (2 * MB);
                const int remn = sn - kkn * (2 * MB);
                const int hn = remn / MB;
                const int mbn = remn - hn * MB;
                pc_nxt = pc_at(kkn, hn, mbn);
            }
            lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc.x, u0.x);
            lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc.x, u1.x);
            lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], pc.x, u0.y);
            lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], pc.x, u1.y);
            lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc.y, u0.y);
            lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc.y, u1.y);
            lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], -pc.y, u0.x);
            lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], -pc.y, u1.x);
            if (s + 1 < TOTAL) pc = pc_nxt;
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < KW; ++kk) {
            const int k = warp + kk * NWARP;
            if (k < NK) {
                const int bk = bank_k(k);
                double2 pc = pc_at(kk, 0, 0);
#pragma unroll
                for (int s = 0; s < 2 * MB; ++s) {
                    const int h = s / MB, mb = s - h * MB;
                    const int col = (h == 0 ? c0 : c1) + bk;
                    const lrx_c2 u0 = bank0[col];
                    const lrx_c2 u1 = bank1[col];
                    double2 pc_nxt;
                    if (s + 1 < 2 * MB) {
                        const int hn = (s + 1) / MB, mbn = (s + 1) - hn * MB;
                        pc_nxt = pc_at(kk, hn, mbn);
                    }
                    lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc.x, u0.x);
                    lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc.x, u1.x);
                    lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], pc.x, u0.y);
                    lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], pc.x, u1.y);
                    lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc.y, u0.y);
                    lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc.y, u1.y);
                    lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], -pc.y, u0.x);
                    lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], -pc.y, u1.x);
                    if (s + 1 < 2 * MB) pc = pc_nxt;
                }
            }
        }
    }
}

// Single-trial pass over xb in [xb0, xb1): pairs (a, a+1) on the same xb when na >= 2 (1x stage_v
// shared by both groups), or pairs (xb, xb+1) when na == 1 (100% warp utilization).
__device__ __forceinline__ void run_single_trial(
    double (&acc)[KW][MB][4], int t, int xb0, int xb1, int b, int yb, int ylim,
    lrx_c2* bank0, lrx_c2* bank1, lrx_v_t* vs,
    const lrx_c2* __restrict__ Lr, const lrx_c2* __restrict__ Rr,
    const lrx_v_t* __restrict__ V, const lrx_c2* __restrict__ Pcr,
    const DecodeGeo& g, int warp, int lane, int gr, int tk, int grp, int wl, int gtid,
    const GroupSync& gsync) {
    const unsigned l_step = (unsigned)(NK * H * 32);
    const unsigned p_step = (unsigned)(NK * MB * 64);
    const int lane_lr = (BT_REG >= 2 || E_REG >= 8) ? 0 : lane;
    if ((int)g.na >= 2) {
        for (int xb = xb0; xb < xb1; ++xb) {
            for (int a0 = 0; a0 < (int)g.na; a0 += 2) {
                const bool pair_a = (a0 + 1 < (int)g.na);
#if LRX_VSTAGE
                const bool do_stage = (a0 == 0);
#endif
                if (grp == 0) {
                    {
                        const double2* lb = reinterpret_cast<const double2*>(Lr) + lane_lr +
                            (long long)t * g.l_stride + (unsigned)(a0 * (int)g.nxb + xb) * l_step;
                        const double2* rb = reinterpret_cast<const double2*>(Rr) + lane_lr +
                            (long long)t * g.r_stride + (unsigned)(b * (int)g.nyb + yb) * l_step;
#if LRX_VSTAGE
                        if (do_stage) stage_v(vs, V, xb, yb, g, gtid);
#endif
                        load_t(bank0, lb, rb, wl, gr, tk);
                    }
                    gsync();
#if LRX_VSTAGE
                    conv3_group<true>(bank0, vs, nullptr, (int)g.my, 8, ylim,
                                      WaitVGrp0{gsync, do_stage, pair_a}, gtid, wl, lane, gsync);
#else
                    const int xlim = min(8, (int)g.mx - xb * 8);
                    const lrx_v_t* vb = V + ((long long)xb * 8 * g.my + yb * 8) * NK;
                    conv3_group<false>(bank0, vs, vb, (int)g.my, xlim, ylim,
                                       WaitVGrp0{}, gtid, wl, lane, gsync);
#endif
                } else if (pair_a) {
                    {
                        const double2* lb = reinterpret_cast<const double2*>(Lr) + lane_lr +
                            (long long)t * g.l_stride + (unsigned)((a0 + 1) * (int)g.nxb + xb) * l_step;
                        const double2* rb = reinterpret_cast<const double2*>(Rr) + lane_lr +
                            (long long)t * g.r_stride + (unsigned)(b * (int)g.nyb + yb) * l_step;
                        load_t(bank1, lb, rb, wl, gr, tk);
                    }
                    gsync();
#if LRX_VSTAGE
                    conv3_group<true>(bank1, vs, nullptr, (int)g.my, 8, ylim,
                                      WaitVGrp1{do_stage}, gtid, wl, lane, gsync);
#else
                    const int xlim = min(8, (int)g.mx - xb * 8);
                    const lrx_v_t* vb = V + ((long long)xb * 8 * g.my + yb * 8) * NK;
                    conv3_group<false>(bank1, vs, vb, (int)g.my, xlim, ylim,
                                       WaitVGrp1{}, gtid, wl, lane, gsync);
#endif
                }
                __syncthreads();
                {
                    int warp_d = warp, lane_d = threadIdx.x & 31, gr_d = gr, tk_d = tk;
                    if constexpr (BT_REG >= 2 || MB == 1) {
                        const int tid_d = lrx_tid_fresh();
                        warp_d = tid_d >> 5; lane_d = tid_d & 31; gr_d = lane_d >> 2; tk_d = lane_d & 3;
                    } else {
                        asm volatile("" : "+r"(lane_d) :: "memory");
                    }
                    const double2* P2 = reinterpret_cast<const double2*>(Pcr) + lane_d;
                    decode_bank(acc, bank0, P2 + (unsigned)(a0 * (int)g.nxb + xb) * p_step, warp_d, gr_d, tk_d);
                    if (pair_a)
                        decode_bank(acc, bank1, P2 + (unsigned)((a0 + 1) * (int)g.nxb + xb) * p_step,
                                    warp_d, gr_d, tk_d);
                }
                __syncthreads();
            }
        }
    } else {
        // na == 1: pair xb (bank0, grp 0) and xb + 1 (bank1, grp 1).
        for (int xb = xb0; xb < xb1; xb += 2) {
            const bool two = (xb + 1 < xb1);
            if (grp == 0) {
                {
                    const double2* lb = reinterpret_cast<const double2*>(Lr) + lane_lr +
                        (long long)t * g.l_stride + (unsigned)xb * l_step;
                    const double2* rb = reinterpret_cast<const double2*>(Rr) + lane_lr +
                        (long long)t * g.r_stride + (unsigned)(b * (int)g.nyb + yb) * l_step;
#if LRX_VSTAGE
                    stage_v(vs, V, xb, yb, g, gtid);
#endif
                    load_t(bank0, lb, rb, wl, gr, tk);
                }
                gsync();
#if LRX_VSTAGE
                conv3_group<true>(bank0, vs, nullptr, (int)g.my, 8, ylim,
                                  WaitVGrp0{gsync, true, false}, gtid, wl, lane, gsync);
#else
                const int xlim = min(8, (int)g.mx - xb * 8);
                const lrx_v_t* vb = V + ((long long)xb * 8 * g.my + yb * 8) * NK;
                conv3_group<false>(bank0, vs, vb, (int)g.my, xlim, ylim,
                                   WaitVGrp0{}, gtid, wl, lane, gsync);
#endif
            } else if (two) {
                const int xb1_ = xb + 1;
                {
                    const double2* lb = reinterpret_cast<const double2*>(Lr) + lane_lr +
                        (long long)t * g.l_stride + (unsigned)xb1_ * l_step;
                    const double2* rb = reinterpret_cast<const double2*>(Rr) + lane_lr +
                        (long long)t * g.r_stride + (unsigned)(b * (int)g.nyb + yb) * l_step;
#if LRX_VSTAGE >= 2
                    lrx_v_t* const vs1 = vs + TR * VRS;
                    stage_v(vs1, V, xb1_, yb, g, gtid);
#endif
                    load_t(bank1, lb, rb, wl, gr, tk);
                }
                gsync();
#if LRX_VSTAGE >= 2
                lrx_v_t* const vs1 = vs + TR * VRS;
                conv3_group<true>(bank1, vs1, nullptr, (int)g.my, 8, ylim,
                                  WaitVGrp0{gsync, true, false}, gtid, wl, lane, gsync);
#else
                const int xlim = min(8, (int)g.mx - xb1_ * 8);
                const lrx_v_t* vb = V + ((long long)xb1_ * 8 * g.my + yb * 8) * NK;
                conv3_group<false>(bank1, vs, vb, (int)g.my, xlim, ylim,
                                   WaitVGrp1{}, gtid, wl, lane, gsync);
#endif
            }
            __syncthreads();
            {
                int warp_d = warp, lane_d = threadIdx.x & 31, gr_d = gr, tk_d = tk;
                if constexpr (BT_REG >= 2 || MB == 1) {
                    const int tid_d = lrx_tid_fresh();
                    warp_d = tid_d >> 5; lane_d = tid_d & 31; gr_d = lane_d >> 2; tk_d = lane_d & 3;
                } else {
                    asm volatile("" : "+r"(lane_d) :: "memory");
                }
                const double2* P2 = reinterpret_cast<const double2*>(Pcr) + lane_d;
                decode_bank(acc, bank0, P2 + (unsigned)xb * p_step, warp_d, gr_d, tk_d);
                if (two) decode_bank(acc, bank1, P2 + (unsigned)(xb + 1) * p_step, warp_d, gr_d, tk_d);
            }
            __syncthreads();
        }
    }
}

// Dump MB_CNT c-blocks [mb_beg, mb_beg + MB_CNT) of one trial's register accumulator into
// dead shared memory (bank0/bank1: 64*NK elements for MB_CNT=1, 128*NK for MB_CNT=2).
// Frees all acc registers before touching A/slots/count so flush never competes with acc for regs.
template <int MB_CNT>
__device__ __forceinline__ void store_acc_smem(lrx_c2* buf, const double (&acc)[KW][MB][4],
                                               int mb_beg, int warp, int gr, int tk) {
    static_assert(MB_CNT == 1 || MB_CNT == 2, "MB_CNT must be 1 or 2");
    if constexpr (BT_REG >= 2 || E_REG >= 8) {
        const int tid_s = lrx_tid_fresh();
        warp = tid_s >> 5;
        const int lane_s = tid_s & 31;
        gr = lane_s >> 2;
        tk = lane_s & 3;
    }
#pragma unroll
    for (int kk = 0; kk < KW; ++kk) {
        const int k = warp + kk * NWARP;
        if (k < NK) {
#pragma unroll
            for (int mo = 0; mo < MB_CNT; ++mo) {
                const int mb = mb_beg + mo;
                const int idx = ((k * MB_CNT + mo) * 8 + gr) * 8 + 2 * tk;
                lrx_c2 a0 = {acc[kk][mb][0], acc[kk][mb][2]};
                lrx_c2 a1 = {acc[kk][mb][1], acc[kk][mb][3]};
                buf[idx] = a0;
                buf[idx + 1] = a1;
            }
        }
    }
}

template <int MB_CNT>
__device__ __forceinline__ void flush_smem_slice(const lrx_c2* buf, int mb_beg, lrx_c2* A,
                                                 lrx_c2* slots, int* count, int& last_sh,
                                                 int t, int c, int it, int b, int yb,
                                                 bool first_ch, bool last_ch, bool finish_ngrp,
                                                 const DecodeGeo& g) {
    const int tid = threadIdx.x;
    lrx_c2* At = A + (long long)t * g.a_stride;
    const int nc = (int)g.nc, nb = (int)g.nb, my = (int)g.my, y0 = yb * 8;
    const int ngrp = (int)g.ngrp, items = (int)g.items;
    const int total = NK * MB_CNT * 64;
    if (ngrp == 1) {
        for (int e = tid; e < total; e += blockDim.x) {
            const int nu = e & 7;
            const int gr_e = (e >> 3) & 7;
            const int km = e >> 6;
            const int mo = (MB_CNT == 1) ? 0 : (km & 1);
            const int k = (MB_CNT == 1) ? km : (km >> 1);
            const int cc = (mb_beg + mo) * 8 + gr_e;
            if (cc < nc && y0 + nu < my) {
                lrx_c2 v = buf[e];
                lrx_c2* ap = At + (((long long)k * nc + cc) * nb + b) * my + y0 + nu;
                if (!first_ch) { const lrx_c2 prev = *ap; v.x += prev.x; v.y += prev.y; }
                if (last_ch) { v.x *= g.scale; v.y *= g.scale; }
                *ap = v;
            }
        }
    } else {
        const unsigned long long t_off = (unsigned long long)t * (unsigned long long)g.combos;
        lrx_c2* sb = slots + (t_off + (unsigned long long)c) * SLOT;
        for (int e = tid; e < total; e += blockDim.x) {
            const int nu = e & 7;
            const int gr_e = (e >> 3) & 7;
            const int km = e >> 6;
            const int mo = (MB_CNT == 1) ? 0 : (km & 1);
            const int k = (MB_CNT == 1) ? km : (km >> 1);
            const int mb = mb_beg + mo;
            lrx_c2 v = buf[e];
            v.x *= g.scale; v.y *= g.scale;
            sb[((k * MB + mb) * 8 + gr_e) * 8 + nu] = v;
        }
        if (finish_ngrp) {
            __threadfence();
            __syncthreads();
            if (tid == 0) last_sh = atomicAdd(count + t * items + it, 1) == ngrp - 1;
            __syncthreads();
            if (last_sh) {
                __threadfence();
                for (int e = tid; e < NK * nc * 8; e += blockDim.x) {
                    const int nu = e & 7, cc = (e >> 3) % nc, k = (e >> 3) / nc;
                    if (y0 + nu < my) {
                        const unsigned o = (unsigned)((k * MB * 8 + cc) * 8 + nu);
                        double2 s_val = __ldcg(reinterpret_cast<const double2*>(
                            slots + (t_off + (unsigned long long)it) * SLOT + o));
                        for (int q = 1; q < ngrp; ++q) {
                            const double2 tv = __ldcg(reinterpret_cast<const double2*>(
                                slots + (t_off + (unsigned long long)q * items + it) * SLOT + o));
                            s_val.x += tv.x; s_val.y += tv.y;
                        }
                        lrx_c2 w = {s_val.x, s_val.y};
                        At[(((long long)k * nc + cc) * nb + b) * my + y0 + nu] = w;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void flush_single_acc(const double (&acc)[KW][MB][4], lrx_c2* smem,
                                                 lrx_c2* A, lrx_c2* slots, int* count, int& last_sh,
                                                 int t, int c, int it, int b, int yb,
                                                 bool first_ch, bool last_ch,
                                                 int warp, int gr, int tk, const DecodeGeo& g) {
    if constexpr (MB == 1) {
        store_acc_smem<1>(smem, acc, 0, warp, gr, tk);
        __syncthreads();
        flush_smem_slice<1>(smem, 0, A, slots, count, last_sh, t, c, it, b, yb,
                            first_ch, last_ch, true, g);
        __syncthreads();
    } else if constexpr (MB == 2) {
        store_acc_smem<2>(smem, acc, 0, warp, gr, tk);
        __syncthreads();
        flush_smem_slice<2>(smem, 0, A, slots, count, last_sh, t, c, it, b, yb,
                            first_ch, last_ch, true, g);
        __syncthreads();
    } else {
        for (int mb0 = 0; mb0 < MB; mb0 += 2) {
            if (mb0 + 2 <= MB) {
                store_acc_smem<2>(smem, acc, mb0, warp, gr, tk);
                __syncthreads();
                flush_smem_slice<2>(smem, mb0, A, slots, count, last_sh, t, c, it, b, yb,
                                    first_ch, last_ch, mb0 + 2 >= MB, g);
                __syncthreads();
            } else {
                store_acc_smem<1>(smem, acc, mb0, warp, gr, tk);
                __syncthreads();
                flush_smem_slice<1>(smem, mb0, A, slots, count, last_sh, t, c, it, b, yb,
                                    first_ch, last_ch, true, g);
                __syncthreads();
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
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gr = lane >> 2, tk = lane & 3;
    const int grp = warp >> 3, wl = warp & 7, gtid = threadIdx.x & (GT - 1);
    lrx_c2* const bank0 = smem;
    lrx_c2* const bank1 = smem + TR * RS;
#if LRX_VSTAGE
    lrx_v_t* const vs = reinterpret_cast<lrx_v_t*>(smem + 2 * TR * RS);
#else
    lrx_v_t* const vs = nullptr;
#endif
    const GroupSync gsync{BAR_G + grp};

    for (int blk = blockIdx.x; blk < (int)g.work; blk += gridDim.x) {
        // ph outer, yb middle, (b, tgrp) inner: concurrent SMs share one yb slice of W_R in L2.
        const int nt_b = (int)g.nb * (int)g.t_groups;
        const int per_ph = (int)g.nyb * nt_b;
        const int ph = blk / per_ph;
        const int rem = blk - ph * per_ph;
        const int yb = rem / nt_b;
        const int rem2 = rem - yb * nt_b;
        const int b = rem2 / (int)g.t_groups;
        const int tgrp = rem2 - b * (int)g.t_groups;
        const int t_beg = (tgrp * (int)g.bt) / (int)g.t_groups;
        const int t_end = ((tgrp + 1) * (int)g.bt) / (int)g.t_groups;
        const int xb0_ph = ph * (int)g.per;
        const int xb1_ph = min((int)g.nxb, xb0_ph + (int)g.per);
        const int ylim = min(8, (int)g.my - yb * 8);

        for (int ch = 0; ch < (int)g.n_chunks; ++ch) {
            const int xb0 = xb0_ph + ch * (int)g.chunk_xb;
            if (xb0 >= xb1_ph) break;
            const int xb1 = min(xb1_ph, xb0 + (int)g.chunk_xb);
            const int it = yb * (int)g.nb + b;
            const int c = ph * (int)g.items + it;
            const bool first_ch = (ch == 0);
            const bool last_ch = (xb1 >= xb1_ph);

            for (int t_base = t_beg; t_base < t_end; t_base += BT_REG) {
                const int t_cur = min(BT_REG, t_end - t_base);
                if constexpr (BT_REG >= 2) {
                    if (t_cur >= 2) {
                        double acc[BT_REG][KW][MB][4];
#pragma unroll
                        for (int ti = 0; ti < BT_REG; ++ti)
#pragma unroll
                            for (int kk = 0; kk < KW; ++kk)
#pragma unroll
                                for (int mb = 0; mb < MB; ++mb)
                                    acc[ti][kk][mb][0] = acc[ti][kk][mb][1] =
                                        acc[ti][kk][mb][2] = acc[ti][kk][mb][3] = 0.0;
                        for (int xb = xb0; xb < xb1; ++xb) {
#if !LRX_VSTAGE
                            const int xlim = min(8, (int)g.mx - xb * 8);
                            const lrx_v_t* vb = V + ((long long)xb * 8 * g.my + yb * 8) * NK;
#endif
                            const unsigned l_step = (unsigned)(NK * H * 32);
                            const unsigned r_off = (unsigned)(b * (int)g.nyb + yb) * l_step;
                            for (int a = 0; a < (int)g.na; ++a) {
#pragma unroll
                                for (int ti = 0; ti + 1 < BT_REG; ti += 2) {
                                    if (ti + 1 < t_cur) {
#if LRX_VSTAGE
                                        const bool do_stage = (a == 0 && ti == 0);
#endif
                                        {
                                            const int t_g = t_base + ti + grp;
                                            const double2* lb = reinterpret_cast<const double2*>(Lr) +
                                                (long long)t_g * g.l_stride +
                                                (unsigned)(a * (int)g.nxb + xb) * l_step;
                                            const double2* rb = reinterpret_cast<const double2*>(Rr) +
                                                (long long)t_g * g.r_stride + r_off;
#if LRX_VSTAGE
                                            if (grp == 0 && do_stage) stage_v(vs, V, xb, yb, g, gtid);
#endif
                                            load_t(grp == 0 ? bank0 : bank1, lb, rb, wl, gr, tk);
                                        }
                                        gsync();
#if LRX_VSTAGE
                                        conv3_group<true>(grp == 0 ? bank0 : bank1, vs, nullptr, (int)g.my, 8, ylim,
                                                          WaitVBoth{gsync, do_stage, grp == 0, true},
                                                          gtid, wl, lane, gsync);
#else
                                        conv3_group<false>(grp == 0 ? bank0 : bank1, vs, vb, (int)g.my, xlim, ylim,
                                                           WaitVBoth{}, gtid, wl, lane, gsync);
#endif
                                        __syncthreads();
                                        {
                                            const double2* pc = reinterpret_cast<const double2*>(Pcr) +
                                                (unsigned)(a * (int)g.nxb + xb) * (unsigned)(NK * MB * 64);
                                            decode_bank_dual(acc[ti], acc[ti + 1], bank0, bank1, pc,
                                                             warp, gr, tk);
                                        }
                                        __syncthreads();
                                    }
                                }
                            }
                        }
                        if constexpr (MB == 1) {
#pragma unroll
                            for (int ti = 0; ti + 1 < BT_REG; ti += 2) {
                                if (ti + 1 < t_cur) {
                                    store_acc_smem<1>(bank0, acc[ti], 0, warp, gr, tk);
                                    store_acc_smem<1>(bank1, acc[ti + 1], 0, warp, gr, tk);
                                    __syncthreads();
                                    for (int s = 0; s < 2; ++s) {
                                        flush_smem_slice<1>(s == 0 ? bank0 : bank1, 0, A, slots, count, last,
                                                            t_base + ti + s, c, it, b, yb, first_ch, last_ch,
                                                            true, g);
                                    }
                                    __syncthreads();
                                }
                            }
                        } else {
#pragma unroll
                            for (int ti = 0; ti + 1 < BT_REG; ti += 2) {
                                if (ti + 1 < t_cur) {
                                    flush_single_acc(acc[ti], smem, A, slots, count, last, t_base + ti,
                                                     c, it, b, yb, first_ch, last_ch, warp, gr, tk, g);
                                    flush_single_acc(acc[ti + 1], smem, A, slots, count, last,
                                                     t_base + ti + 1, c, it, b, yb, first_ch, last_ch,
                                                     warp, gr, tk, g);
                                }
                            }
                        }
                    }
                }
                if (t_cur & 1) {
                    double acc_odd[KW][MB][4];
#pragma unroll
                    for (int kk = 0; kk < KW; ++kk)
#pragma unroll
                        for (int mb = 0; mb < MB; ++mb)
                            acc_odd[kk][mb][0] = acc_odd[kk][mb][1] =
                                acc_odd[kk][mb][2] = acc_odd[kk][mb][3] = 0.0;
                    const int t_odd = t_base + (t_cur - 1);
                    run_single_trial(acc_odd, t_odd, xb0, xb1, b, yb, ylim,
                                     bank0, bank1, vs, Lr, Rr, V, Pcr, g,
                                     warp, lane, gr, tk, grp, wl, gtid, gsync);
                    flush_single_acc(acc_odd, smem, A, slots, count, last, t_odd,
                                     c, it, b, yb, first_ch, last_ch, warp, gr, tk, g);
                }
            }
        }
    }
}
)__lrx__";

    // DecodeGeo is imported from common/kconv_abi.h at namespace scope above.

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
    const int threads = kThreads;
    const int minb = 1;

    const long long rs = (reg_mode > 0) ? (nk | 1LL) : geo.rs();
    const long long vrs = (reg_mode == 2) ? nk : ((reg_mode == 1) ? (nk | 1LL) : nk);
    const long long smem2 = 2LL * static_cast<long long>(kTile) * kTile * rs * 16LL;
    const long long smem_v_slot = static_cast<long long>(kTile) * kTile * vrs * v_elem_bytes;
    const long long smemv = smem2 + smem_v_slot;
    const long long smemv2 = smem2 + 2LL * smem_v_slot;
    const int vstage = (smemv2 + 16 <= smem_optin) ? 2 : ((smemv + 16 <= smem_optin) ? 1 : 0);
    const long long smem = (vstage == 2) ? smemv2 : ((vstage == 1) ? smemv : smem2);
    const long long smem_1v = (vstage >= 1) ? smemv : smem2;

    const long long kw = (nk + (threads / 32) - 1) / (threads / 32);
    int bt_reg = 1;
    if (kw * mb <= 8) {
        if (reg_mode > 0) {
            const int max_axis = std::max({nkx, nky, nkz});
            // E_REG == 8 (8x8x1: KW=4, MB=1) fits BT_REG=2 (8 acc blocks + 32 FFT regs <= 128);
            // keep MB >= 2 capped at BT_REG=1 so register count stays spill-free.
            const int max_acc_blocks = (reg_mode == 2 && max_axis == 8 && kw * mb > 4) ? 4 : 8;
            const int raw_bt = static_cast<int>(max_acc_blocks / std::max(1LL, kw * mb));
            bt_reg = raw_bt >= 4 ? 4 : (raw_bt >= 2 ? 2 : 1);
        } else {
            bt_reg = (kw * mb <= 4 && nkx <= 12) ? 2 : 1;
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
    prog.src = kDecodeSrc;
    prog.name = "lrx_kconv_outer_decode.cu";
    prog.headers = {{kbox::kHeaderName, kbox::kHeaderSrc},
                    {kconv_abi_src::kHeaderName, kconv_abi_src::kHeaderSrc}};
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
             << "_c" << conj_r << (fma ? "_fma" : "") << (vstage == 2 ? "_vs2" : (vstage ? "_vs" : "_vl2"))
             << (vreal ? "_vr" : "")
             << "_r" << reg_mode << "_b" << bt_reg << "_sm" << cc_major << cc_minor << "_" << key_hex << ".cubin";
        path = name.str();
    }
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &err)) return sticky(where.c_str(), err);
    Built b;
    b.fn = img.fn;
    b.smem = static_cast<int>(smem);
    b.smem_1v = static_cast<int>(smem_1v);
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
                     fma ? "fma" : "dmma", vstage == 2 ? "staged2" : (vstage ? "staged" : "L2"), vreal ? "f64" : "c128",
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

// Unified 2-D (ngrp, t_groups) cost search over work_units = nxb: jointly balances SM wave
// occupancy (slots_resident = sms * minb), scratch cost (<= 256 MiB and bt * u_bytes / 16),
// realistic trial-blocking reuse of staged V and Pc, and yb-outer L2 chunking.
static DecodePlan plan_decode_grid(long long items, long long work_units, long long bt,
                                   long long slots_resident, long long slot_bytes, long long u_bytes,
                                   long long l2_bytes, long long nb, long long nyb, long long v_unit_bytes,
                                   long long a_tile_bytes, long long na = 1, int bt_reg = 1,
                                   bool is_reg_mode = true) {
    (void)na;
    (void)is_reg_mode;
    DecodePlan best{1, 1, 1, work_units};
    double best_cost = 1e30;
    const long long max_scratch = std::min(256LL << 20, std::max(bt * items * slot_bytes, (bt * u_bytes) / 16));
    const long long slots = std::max(1LL, slots_resident);
    const long long reg_cap = std::max(1LL, static_cast<long long>(bt_reg));

    for (long long t_grp = 1; t_grp <= bt; ++t_grp) {
        const long long tb_max = (bt + t_grp - 1) / t_grp;
        const long long actual_tg = (bt + tb_max - 1) / tb_max;
        if (actual_tg != t_grp) continue;
        const long long full_batches = (tb_max + reg_cap - 1) / reg_cap;
        const double eff_reg = static_cast<double>(tb_max) / static_cast<double>(full_batches);
        const double trial_factor = 0.75 + 0.25 / eff_reg + 0.05 / static_cast<double>(tb_max);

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
    const long long x_tiles = work_units;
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
                best.chunk_units = chunk_x;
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
    const long long work_units = nxb;
    const long long slot_bytes = nk * mb * 64 * 16;
    const long long slots_resident = static_cast<long long>(k->sms) * k->minb;
    const long long v_unit_bytes = 64LL * nk * (vreal ? 8LL : 16LL);
    const long long a_tile_bytes = nk * nc * 8LL * 16LL;
    const DecodePlan plan = plan_decode_grid(
        items, work_units, bt, slots_resident, slot_bytes, nk * na * mx * nb * my * 16,
        k->l2_bytes, nb, nyb, v_unit_bytes, a_tile_bytes, na, k->bt_reg, k->reg_mode > 0);
    const long long ngrp = plan.ngrp;
    const long long t_groups = plan.t_groups;
    const long long combos = items * ngrp;

    DecodeGeo g{};
    g.na = na; g.nxb = nxb; g.nb = nb; g.nyb = nyb; g.mx = mx; g.my = my; g.nc = nc;
    g.items = items;
    g.per = (work_units + ngrp - 1) / ngrp;
    g.combos = combos;
    g.bt = bt; g.t_groups = t_groups; g.work = combos * t_groups;
    g.ngrp = ngrp; g.n_chunks = plan.n_chunks; g.chunk_xb = plan.chunk_units;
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
    const int launch_smem = (na == 1) ? k->smem : k->smem_1v;
    CUresult cr = driver_api().LaunchKernel(k->fn, static_cast<unsigned>(grid), 1, 1,
                                            static_cast<unsigned>(k->threads), 1, 1,
                                            static_cast<unsigned>(launch_smem), reinterpret_cast<CUstream>(stream),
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
