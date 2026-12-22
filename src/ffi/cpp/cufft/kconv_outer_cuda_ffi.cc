// kconv_outer_cuda_ffi.cc -- fused BSE W-term outer-product k-convolution & decode (cuFFTDx + DMMA).
//
//   U[k,a,x,b,y] = s * FFT_k( IFFT_k T[.,a,x,b,y] * V[x,y,k] ),   V k-minor (W_R tile)
//   T[k,a,x,b,y] = sum_K L[k,a,x,K] * R[k,K,b,y]  (or conj(R) when conj_r=1; never materialized to HBM)
//
// Fuses encode (mma.m8n8k4.f64), 3-D k-box FFT (kbox_stage.cuh WarpFft3D or SMEM fused-x),
// V multiply, and optional decode (Pcr -> A[bt, nk, nc, nb, my]) into a single HBM pass.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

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
#if LRX_FMA || !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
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
    int mb_chunk = 1;
};
struct CudaEnv {
    CUcontext ctx = nullptr;
    int dev = 0, cc_major = 0, cc_minor = 0, smem_optin = 0, smem_sm = 0, sms = 0, l2_bytes = 0;
};
static ffi::Error query_cuda_env(CudaEnv* e) {
    const DriverApi& api = driver_api();
    if (!api.ok) return fail("driver-api resolve", api.err);
    CUresult cr = api.CtxGetCurrent(&e->ctx);
    if (cr != CUDA_SUCCESS || e->ctx == nullptr) {
        if (cudaFree(nullptr) != cudaSuccess) return fail("context bind", "cudaFree(0)");
        cr = api.CtxGetCurrent(&e->ctx);
        if (cr != CUDA_SUCCESS || e->ctx == nullptr) return fail("cuCtxGetCurrent", err_string(cr));
    }
    if (cudaGetDevice(&e->dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&e->cc_major, cudaDevAttrComputeCapabilityMajor, e->dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&e->cc_minor, cudaDevAttrComputeCapabilityMinor, e->dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&e->smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, e->dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&e->smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, e->dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&e->sms, cudaDevAttrMultiProcessorCount, e->dev) != cudaSuccess)
        return fail("device attributes", "cudaDeviceGetAttribute");
    if (cudaDeviceGetAttribute(&e->l2_bytes, cudaDevAttrL2CacheSize, e->dev) != cudaSuccess) e->l2_bytes = 0;
    return ffi::Error::Success();
}
static ffi::Error check_nvrtc_env(const CudaEnv& env, std::string_view mathdx_root,
                                  std::string* cuda_inc, std::string* root) {
    if (env.cc_major < 8)
        return fail("GATE mathdx-kconv-outer-arch", "got sm_" + std::to_string(env.cc_major * 10 + env.cc_minor) +
                    "; want sm_80+ (fp64 mma.m8n8k4); fix: none here -- the router keeps the unfused chain",
                    ffi::ErrorCode::kFailedPrecondition);
    std::string why;
    *cuda_inc = rtc::toolkit_include(&why);
    if (cuda_inc->empty()) return fail("CUDA toolkit headers for NVRTC", why);
    *root = std::string(mathdx_root);
    if (!rtc::exists(*root + "/include/cufftdx.hpp"))
        return fail("GATE mathdx-headers", "got no cufftdx.hpp under " + *root + "/include; want the "
                    "nvidia-mathdx wheel; fix: pip install nvidia-mathdx", ffi::ErrorCode::kFailedPrecondition);
    return ffi::Error::Success();
}
static bool is_transient_build_error(std::string_view msg) {
    return msg.find("timeout") != std::string_view::npos ||
           msg.find("lock") != std::string_view::npos ||
           msg.find("OUT_OF_MEMORY") != std::string_view::npos ||
           msg.find("out of memory") != std::string_view::npos ||
           msg.find("INVALID_CONTEXT") != std::string_view::npos ||
           msg.find("CONTEXT_IS_DESTROYED") != std::string_view::npos ||
           msg.find("NOT_INITIALIZED") != std::string_view::npos ||
           msg.find("DEINITIALIZED") != std::string_view::npos ||
           msg.find("EBUSY") != std::string_view::npos ||
           msg.find("EAGAIN") != std::string_view::npos;
}

static ffi::Error compile_outer_prog(const char* src, const char* prog_name,
                                     const char* kernel, std::vector<std::string> defs,
                                     const std::string& root, const std::string& cuda_inc,
                                     std::string_view cubin_dir, const std::string& file_stem,
                                     int smem, int smem_optin, rtc::Image* img, std::string* path_out,
                                     const char* extra_tag = nullptr) {
    rtc::Program prog;
    prog.src = src;
    prog.name = prog_name;
    prog.headers = {{kbox::kHeaderName, kbox::kHeaderSrc},
                    {kconv_abi_src::kHeaderName, kconv_abi_src::kHeaderSrc}};
    prog.defs = std::move(defs);
    rtc::mathdx_toolchain(root, cuda_inc, "cufftdx", &prog);
    if (extra_tag != nullptr && extra_tag[0] != '\0') {
        prog.extra_key += ":";
        prog.extra_key += extra_tag;
    }
    prog.kernel = kernel;
    std::string missing;
    const std::string key_hex = rtc::hex16(rtc::key(prog, &missing));
    const std::string dir(missing.empty() ? std::string(cubin_dir) : std::string());
    if (!dir.empty()) *path_out = dir + "/" + file_stem + "_" + key_hex + ".cubin";
    std::string where, err;
    if (!rtc::build(prog, dir, *path_out, key_hex, img, &where, &err)) return fail(where.c_str(), err);
    struct ModGuard {
        rtc::Module mod = nullptr;
        ~ModGuard() {
            if (mod != nullptr && driver_api().ModuleUnload != nullptr)
                (void)driver_api().ModuleUnload(mod);
        }
    } mod_guard{img->mod};
    int stat_smem = 0;
    const CUresult gr = driver_api().FuncGetAttribute(
        &stat_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, img->fn);
    if (gr != CUDA_SUCCESS) return fail("cuFuncGetAttribute", err_string(gr));
    const long long total_smem = static_cast<long long>(smem) + static_cast<long long>(stat_smem);
    if (total_smem > smem_optin) {
        std::ostringstream os;
        os << "got " << smem << " B dynamic + " << stat_smem << " B static = " << total_smem
           << " B shared memory; want <= " << smem_optin << " B of opt-in shared memory on this device";
        return fail("residency", os.str(), ffi::ErrorCode::kInvalidArgument);
    }
    const CUresult cr = driver_api().FuncSetAttribute(
        img->fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem);
    if (cr != CUDA_SUCCESS) return fail("cuFuncSetAttribute", err_string(cr));
    mod_guard.mod = nullptr;
    return ffi::Error::Success();
}

using Key = std::tuple<CUcontext, int, int, int, int, int, int>;   // ctx, nkx, nky, nkz, K, fma, vreal
static std::mutex g_mu;
static std::map<Key, Built> g_cache;
static std::map<Key, std::string> g_fail;

static bool has_full_rate_dmma(int cc_major, int cc_minor) {
    const int sm = cc_major * 10 + cc_minor;
    return sm == 80 || sm == 90 || sm == 100;
}

static ffi::Error build(int nkx, int nky, int nkz, int K, int fma, int vreal, std::string_view mathdx_root,
                        std::string_view cubin_dir, const Built** out) {
    CudaEnv env;
    if (ffi::Error e = query_cuda_env(&env); !e.success()) return e;
    const int eff_fma = (fma != 0 || !has_full_rate_dmma(env.cc_major, env.cc_minor)) ? 1 : 0;
    const Key key{env.ctx, nkx, nky, nkz, K, eff_fma, vreal};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (auto it = g_cache.find(key); it != g_cache.end()) { *out = &it->second; return ffi::Error::Success(); }
        if (auto it = g_fail.find(key); it != g_fail.end()) return fail("kernel build (cached failure)", it->second);
    }
    auto sticky = [&](ffi::Error e) {
        if (!is_transient_build_error(e.message())) {
            std::lock_guard<std::mutex> lock(g_mu);
            g_fail.emplace(key, e.message());
        }
        return e;
    };
    std::string cuda_inc, root;
    if (ffi::Error e = check_nvrtc_env(env, mathdx_root, &cuda_inc, &root); !e.success()) return sticky(e);
    const lrx_kbox::Geometry geo{nkx, nky, nkz};
    const long long smem = static_cast<long long>(kTile) * kTile * geo.rs() * 16;
    if (smem > env.smem_optin) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-outer-tile: got k-grid (" << nkx << "," << nky << "," << nkz << ") whose "
           << kTile * kTile << "-column bank needs " << smem << " B; want <= " << env.smem_optin << " B of opt-in "
              "shared memory; why: the load forms one 8 x 8 block per k in a resident k-box tile; fix: none "
              "here -- ffi.fft.klead_outer_refusal routes such a grid to the unfused encode + mode 2 chain";
        return sticky(fail("tile", os.str(), ffi::ErrorCode::kInvalidArgument));
    }
    const int minb = std::max(1, std::min<int>(2, static_cast<int>(env.smem_sm / (smem + 1024))));
    std::vector<std::string> defs = {
        "--std=c++17", "--device-as-default-execution-space",
        "--gpu-architecture=sm_" + std::to_string(env.cc_major) + std::to_string(env.cc_minor),
        "-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY",
        "-DLRX_NX=" + std::to_string(nkx), "-DLRX_NY=" + std::to_string(nky), "-DLRX_NZ=" + std::to_string(nkz),
        "-DLRX_K=" + std::to_string(K), "-DLRX_THREADS=" + std::to_string(kThreads),
        "-DLRX_MINB=" + std::to_string(minb), "-DLRX_SM=" + std::to_string(env.cc_major * 100 + env.cc_minor * 10),
        "-DLRX_FMA=" + std::to_string(eff_fma), "-DLRX_VREAL=" + std::to_string(vreal)};
    std::ostringstream stem;
    stem << "kconv_outer_" << nkx << "x" << nky << "x" << nkz << "_K" << K
         << (eff_fma ? "_fma" : "") << (vreal ? "_vr" : "") << "_sm" << env.cc_major << env.cc_minor;
    rtc::Image img;
    std::string path;
    if (ffi::Error e = compile_outer_prog(kOuterSrc, "lrx_kconv_outer.cu", "lrx_kconv_outer",
                                          std::move(defs), root, cuda_inc, cubin_dir, stem.str(),
                                          static_cast<int>(smem), env.smem_optin, &img, &path); !e.success())
        return sticky(e);
    Built b;
    b.fn = img.fn; b.smem = b.smem_1v = static_cast<int>(smem); b.minb = minb; b.sms = env.sms;
    if (mklpin::announce_here() || mklpin::debug_print_here()) {
        const char* build_kind = img.from_disk
            ? (img.lock_wait_ms > 0.0 ? "peer-lock-wait + disk-cache hit" : "disk-cache hit")
            : "NVRTC built";
        const std::string wait_note = img.lock_wait_ms > 0.0
            ? (" [lock_wait=" + std::to_string(static_cast<long long>(img.lock_wait_ms + 0.5)) + " ms]")
            : std::string();
        mklpin::diag_fprintf("[kconv_outer] %s kgrid=(%d,%d,%d) K=%d %s sm_%d%d in %.1f ms%s (8x8 tile, %d threads, "
                     "%d blocks/SM, smem=%d B, cubin %s)\n",
                     build_kind, nkx, nky, nkz, K, eff_fma ? "fma" : "dmma",
                     env.cc_major, env.cc_minor, img.ms, wait_note.c_str(),
                     kThreads, minb, b.smem,
                     path.empty() ? "not cached (no cubin_dir)"
                                  : (img.from_disk ? path.c_str() : (img.stored ? "stored" : "store FAILED")));
    }
    std::lock_guard<std::mutex> lock(g_mu);
    auto [it, inserted] = g_cache.emplace(key, b);
    if (!inserted && img.mod != nullptr && driver_api().ModuleUnload != nullptr) {
        (void)driver_api().ModuleUnload(img.mod);
    }
    *out = &it->second;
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
//   staged2 (LRX_VSTAGE = 2, two V tiles fit: A100 on the small grids the fused decode serves):
//          as staged, and where the two groups' pairs have different tiles (the na == 1
//          single-trial pair on (xb, xb + 1)) each group stages and waits for its own
//          (WaitVBoth::own);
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

#ifndef LRX_CCHUNK
#define LRX_CCHUNK 0
#endif

constexpr int NX = LRX_NX, NY = LRX_NY, NZ = LRX_NZ, NK = NX * NY * NZ;
constexpr int KK = LRX_K, H = KK / 4, MB = LRX_MB, TR = 64, NWARP = LRX_THREADS / 32;
constexpr int GT = LRX_THREADS / 2, GW = NWARP / 2;   // 256 threads and 8 warps per group
constexpr int KW = (NK + NWARP - 1) / NWARP;
constexpr int REG_MODE = LRX_REGMODE;
constexpr int BT_REG = LRX_BTREG;
constexpr int CCHUNK = LRX_CCHUNK;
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

#if LRX_FMA || !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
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
// Shared warp-register 3D FFT from kbox_stage.cuh (cufftdx::Thread + butterfly_stage shuffles).
using WFFT = lrx_kbox::WarpFft3D<NX, NY, NZ, LRX_SM>;
constexpr int E_REG = WFFT::E_REG, S_LANE = WFFT::S_LANE, LOG_S = WFFT::LOG_S, BPW = WFFT::BPW;
constexpr bool v_swiz_valid() { return WFFT::v_swiz_valid(); }
static_assert(v_swiz_valid(), "v_swiz must preserve bit 0 (16B alignment) and stay < NK");
__device__ __forceinline__ int bank_k(int k) { return WFFT::bank_k(k); }
__device__ __forceinline__ int v_swiz(int j) { return WFFT::v_swiz(j); }
#elif LRX_REGMODE == 1
constexpr int E_REG = 0;
__device__ __forceinline__ int bank_k(int k) { return k; }
__device__ __forceinline__ int v_swiz(int /*j*/) { return 0; }
#else
constexpr int E_REG = 0;
__device__ __forceinline__ int bank_k(int k) { return GK::at(k); }
__device__ __forceinline__ int v_swiz(int /*j*/) { return 0; }
#endif

// CTA-uniform outer-loop scalars staged in static SMEM (written by tid == 0) so the 4x4x4 / 8x8x1
// register-resident loops never carry outer-loop scalars across load_t / conv3_group / decode.
struct BlockState {
    int blk, yb, b, t_beg, t_end, xb0_ph, xb1_ph;
    int ch, xb0, xb1, it, c, first_ch, last_ch;
    int t_base, t_cur, last_sh;
    int mb_base, cid;
};
static_assert(sizeof(BlockState) <= 128, "BlockState must fit kBlockStateSmem (128 B)");

// Load: bank[pcol(x, y) * RS + bank_k(k)] = T[k, a, 8 xb + x, b, 8 yb + y] = sum_K L R.
// Steps constant-offset pointers lp/rp from a fresh tid so nvcc emits [base + imm] loads and
// never hoists Lr+lane/Rr+lane/col0/col1 across conv3_group (keeps 4x4x4 & 8x8x1 at 0 spills).
__device__ __forceinline__ void load_t(lrx_c2* bank, const double2* lb, const double2* rb) {
    const int tid_l = lrx_tid_fresh();
    const int lane_l = tid_l & 31, wl = (tid_l >> 5) & 7;
    const int gr = lane_l >> 2, tk = lane_l & 3;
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
            const bool has_k2 = (k + 2 * GW < NK);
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
}

#if LRX_VSTAGE
// cp.async of the (xb, yb) V tile into vs[j * VRS + (k ^ v_swiz(j))]; padded cells zeroed.
__device__ __forceinline__ void stage_v(lrx_v_t* vs, const lrx_v_t* __restrict__ V, int xb, int yb,
                                        const DecodeGeo& g) {
    const int tid = lrx_tid_fresh() & (GT - 1);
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

// Wait for the staged V tile before the Mid reads it.  Shared tile (own = false): group 0 staged
// the one tile both groups read; it waits for its copies at its group barrier and, with
// notify_g1, arrives at VREADY, where group 1 waits (512 threads: group 1's sync + group 0's
// arrive).  A caller may pass notify_g1 = false only when group 1 does not wait.  Own tile
// (own = true, LRX_VSTAGE >= 2, the na == 1 single-trial pair on (xb, xb + 1)): each group staged
// its own tile and waits for its own copies at its own group barrier; nobody touches VREADY.
struct WaitVBoth {
    bool active;
    bool notify_g1;
    bool own = false;
    __device__ __forceinline__ void operator()() const {
        if (active) {
            const int grp = lrx_tid_fresh() >> 8;
            if (own || grp == 0) {
                lrx_kbox::cp_async_wait_all();
                GroupSync{BAR_G + grp}();
                if (!own && notify_g1) bar_arrive(BAR_VREADY, LRX_THREADS);
            } else {
                bar_sync(BAR_VREADY, LRX_THREADS);
            }
        }
    }
};
#else
struct WaitVBoth {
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
    lrx_c2* bank, const lrx_v_t* vs, const lrx_v_t* __restrict__ V,
    int xb, int yb, const DecodeGeo& g, const WaitV& wait_v) {
    using cufftdx::fft_direction;
    const int tid_c = lrx_tid_fresh();
    const int gtid = tid_c & (GT - 1), lane = tid_c & 31, wl = (tid_c >> 5) & 7;
#if LRX_REGMODE == 0
    (void)wl; (void)lane;
    const GroupSync gsync{BAR_G + (tid_c >> 8)};
    const int xlim = min(8, (int)g.mx - xb * 8), ylim = min(8, (int)g.my - yb * 8);
#if LRX_VSTAGE
    if constexpr (USE_STAGED) {
        (void)V;
        lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
            bank, MidStaged{vs, xlim, ylim}, wait_v, gtid, GT, gsync);
    } else
#endif
    {
        (void)vs; (void)wait_v;
        const lrx_v_t* vb = V + ((long long)xb * 8 * g.my + yb * 8) * NK;
        lrx_kbox::conv3_fused_x<NX, NY, NZ, TR, LRX_SM>(
            bank, MidL2{vb, (int)g.my, xlim, ylim}, gtid, GT, gsync);
    }
#elif LRX_REGMODE == 1
    (void)gtid;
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
            (void)V; (void)xb; (void)yb; (void)g;
            const lrx_v_t* vj = vs + j * VRS;
#pragma unroll
            for (int k = 0; k < NK; ++k) v[k] = lrx_vmul(v[k], vj[k]);
        } else
#endif
        {
            (void)vs;
            const int x = j >> 3, y = (j & 7) ^ fperm(x);
            const int xlim = min(8, (int)g.mx - xb * 8), ylim = min(8, (int)g.my - yb * 8);
            if (x < xlim && y < ylim) {
                const lrx_v_t* vj = V + (((long long)xb * 8 + x) * g.my + yb * 8 + y) * NK;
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
    (void)gtid;
    constexpr auto bm_mid = WFFT::bm_mid_ct();
    const int sl = lane & (S_LANE - 1);
    const int box_in_warp = lane >> LOG_S;
    const int lane_k = WFFT::lane_k(bm_mid, sl);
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
            WFFT::fft_inv(r, sl);
        }
        if (iter == 0) wait_v();
        if (active) {
#if LRX_VSTAGE
            if constexpr (USE_STAGED) {
                (void)V; (void)xb; (void)yb; (void)g;
                const lrx_v_t* vj = vs + j * VRS;
                const int lane_ks = lane_k ^ v_swiz(j);
#pragma unroll
                for (int e = 0; e < E_REG; ++e) {
                    const lrx_v_t vt = vj[lane_ks ^ WFFT::reg_k(bm_mid, e)];
                    r[e] = lrx_vmul(r[e], vt);
                }
            } else
#endif
            {
                (void)vs;
                const int x = j >> 3, y = (j & 7) ^ fperm(x);
                const int xlim = min(8, (int)g.mx - xb * 8), ylim = min(8, (int)g.my - yb * 8);
                if (x < xlim && y < ylim) {
                    const lrx_v_t* vj = V + (((long long)xb * 8 + x) * g.my + yb * 8 + y) * NK;
                    constexpr int V_BATCH = (!LRX_VREAL && E_REG >= 8) ? 1 : ((E_REG <= 4) ? E_REG : 4);
#pragma unroll
                    for (int e0 = 0; e0 < E_REG; e0 += V_BATCH) {
                        lrx_v_t vt[V_BATCH];
#pragma unroll
                        for (int q = 0; q < V_BATCH; ++q)
                            vt[q] = lrx_vldg(vj + (lane_k | WFFT::reg_k(bm_mid, e0 + q)));
#pragma unroll
                        for (int q = 0; q < V_BATCH; ++q) r[e0 + q] = lrx_vmul(r[e0 + q], vt[q]);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < E_REG; ++e) { r[e].x = 0.0; r[e].y = 0.0; }
                }
            }
            WFFT::fft_fwd(r, sl);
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

// Step-to-(kk, h, mb) mapping: when MB == 1, walk kk inner (h outer) so consecutive DMMAs target
// distinct acc[kk][0] registers (zero back-to-back RAW stalls, bitwise identical h=0 then h=1).
__device__ __forceinline__ void decode_step_coords(int s, int& kk, int& h, int& mb) {
    if constexpr (MB == 1) {
        h = s / KW;
        kk = s - h * KW;
        mb = 0;
    } else {
        kk = s / (2 * MB);
        const int rem = s - kk * (2 * MB);
        h = rem / MB;
        mb = rem - h * MB;
    }
}

// Single-bank decode: A[k, c, nu] += conj(Pc[k, c, a, 8 xb + mu]) U[k, mu, nu].
__device__ __forceinline__ void decode_bank(double (&acc)[KW][MB][4], const lrx_c2* bank,
                                            const double2* pb, int mb_base, int mb_tot) {
    const int tid_d = lrx_tid_fresh();
    const int warp = tid_d >> 5, lane_d = tid_d & 31;
    const int gr = lane_d >> 2, tk = lane_d & 3;
    const int c0 = pcol(tk, gr) * RS;
    const int c1 = pcol(4 + tk, gr) * RS;
    constexpr int TOTAL = KW * 2 * MB;
    constexpr bool FULL_K = (NK % NWARP == 0);
#if LRX_CCHUNK
    const double2* const pb_k0 = pb + (unsigned)((warp * mb_tot + mb_base) * 64 + lane_d);
    auto pc_at = [&](int kk, int h, int mb) -> double2 {
        if (mb_base + mb >= mb_tot) return make_double2(0.0, 0.0);
        return lrx_ldcs_pc(pb_k0 + ((kk * NWARP * mb_tot + mb) * 2 + h) * 32);
    };
#else
    (void)mb_base;
    (void)mb_tot;
    const double2* const pb_k0 = pb + (unsigned)(warp * MB * 64 + lane_d);
    auto pc_at = [&](int kk, int h, int mb) -> double2 {
        return lrx_ldcs_pc(pb_k0 + ((kk * NWARP * MB + mb) * 2 + h) * 32);
    };
#endif
    if constexpr (FULL_K && TOTAL >= 2 && (MB == 1)) {
        double2 pc = pc_at(0, 0, 0);
#pragma unroll
        for (int s = 0; s < TOTAL; ++s) {
            int kk, h, mb;
            decode_step_coords(s, kk, h, mb);
            const lrx_c2 ub = bank[(h == 0 ? c0 : c1) + bank_k(warp + kk * NWARP)];
            double2 pc_nxt;
            if (s + 1 < TOTAL) {
                int kkn, hn, mbn;
                decode_step_coords(s + 1, kkn, hn, mbn);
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

// Dual-trial decode sharing one Pc load across bank0 (ti) and bank1 (ti+1):
// pc0 was pre-issued via __ldcs(pb_k0) BEFORE __syncthreads(); prefetches Pcr 2 steps ahead
// (pc0, pc1) and double-buffers bank0/bank1 SMEM loads (u0, u1) across the 8 DMMAs.
__device__ __forceinline__ void decode_bank_dual(double (&acc0)[KW][MB][4], double (&acc1)[KW][MB][4],
                                                 const lrx_c2* bank0, const lrx_c2* bank1,
                                                 const double2* pb_k0, double2 pc_init,
                                                 int mb_base, int mb_tot) {
    const int tid_d = lrx_tid_fresh();
    const int warp = tid_d >> 5, lane_d = tid_d & 31;
    const int gr = lane_d >> 2, tk = lane_d & 3;
    const int c0 = pcol(tk, gr) * RS;
    const int c1 = pcol(4 + tk, gr) * RS;
    constexpr int TOTAL = KW * 2 * MB;
    constexpr bool FULL_K = (NK % NWARP == 0);
#if LRX_CCHUNK
    auto pc_at = [&](int kk, int h, int mb) -> double2 {
        if (mb_base + mb >= mb_tot) return make_double2(0.0, 0.0);
        return lrx_ldcs_pc(pb_k0 + ((kk * NWARP * mb_tot + mb) * 2 + h) * 32);
    };
#else
    (void)mb_base;
    (void)mb_tot;
    auto pc_at = [&](int kk, int h, int mb) -> double2 {
        return lrx_ldcs_pc(pb_k0 + ((kk * NWARP * MB + mb) * 2 + h) * 32);
    };
#endif
    if constexpr (FULL_K && TOTAL >= 2) {
        double2 pc0 = pc_init;
        int kk1, h1, mb1;
        decode_step_coords(1, kk1, h1, mb1);
        double2 pc1 = pc_at(kk1, h1, mb1);
        const int col0 = c0 + bank_k(warp);
        lrx_c2 u0_c = bank0[col0];
        lrx_c2 u1_c = bank1[col0];
#pragma unroll
        for (int s = 0; s < TOTAL; ++s) {
            int kk, h, mb;
            decode_step_coords(s, kk, h, mb);
            double2 pc_nxt;
            if (s + 2 < TOTAL) {
                int kk2, h2, mb2;
                decode_step_coords(s + 2, kk2, h2, mb2);
                pc_nxt = pc_at(kk2, h2, mb2);
            }
            lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc0.x, u0_c.x);
            lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc0.x, u1_c.x);
            lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], pc0.x, u0_c.y);
            lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], pc0.x, u1_c.y);
            lrx_c2 u0_n, u1_n;
            if (s + 1 < TOTAL) {
                int kkn, hn, mbn;
                decode_step_coords(s + 1, kkn, hn, mbn);
                const int col_n = (hn == 0 ? c0 : c1) + bank_k(warp + kkn * NWARP);
                u0_n = bank0[col_n];
                u1_n = bank1[col_n];
            }
            lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc0.y, u0_c.y);
            lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc0.y, u1_c.y);
            lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], -pc0.y, u0_c.x);
            lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], -pc0.y, u1_c.x);
            pc0 = pc1;
            if (s + 2 < TOTAL) pc1 = pc_nxt;
            if (s + 1 < TOTAL) { u0_c = u0_n; u1_c = u1_n; }
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < KW; ++kk) {
            const int k = warp + kk * NWARP;
            if (k < NK) {
                const int bk = bank_k(k);
                double2 pc0 = (kk == 0) ? pc_init : pc_at(kk, 0, 0);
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
                    lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc0.x, u0.x);
                    lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc0.x, u1.x);
                    lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], pc0.x, u0.y);
                    lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], pc0.x, u1.y);
                    lrx_dmma(acc0[kk][mb][0], acc0[kk][mb][1], pc0.y, u0.y);
                    lrx_dmma(acc1[kk][mb][0], acc1[kk][mb][1], pc0.y, u1.y);
                    lrx_dmma(acc0[kk][mb][2], acc0[kk][mb][3], -pc0.y, u0.x);
                    lrx_dmma(acc1[kk][mb][2], acc1[kk][mb][3], -pc0.y, u1.x);
                    if (s + 1 < 2 * MB) pc0 = pc_nxt;
                }
            }
        }
    }
}

// Single-trial pass over xb in [bs.xb0, bs.xb1): pairs (a, a+1) on the same xb when na >= 2
// (1x stage_v shared by both groups), or pairs (xb, xb+1) when na == 1 (100% warp utilization).
__device__ __forceinline__ void run_single_trial(
    double (&acc)[KW][MB][4], int t, const BlockState& bs,
    lrx_c2* bank0, lrx_c2* bank1, lrx_v_t* vs,
    const lrx_c2* __restrict__ Lr, const lrx_c2* __restrict__ Rr,
    const lrx_v_t* __restrict__ V, const lrx_c2* __restrict__ Pcr, const DecodeGeo& g) {
    const unsigned l_step = (unsigned)(NK * H * 32);
    const int mb_tot = CCHUNK ? (int)g.mb_total : MB;
    const int mb_base = CCHUNK ? bs.mb_base : 0;
    const unsigned p_step = (unsigned)(NK * mb_tot * 64);
    const int grp = lrx_tid_fresh() >> 8;
    const GroupSync gsync{BAR_G + grp};
    if ((int)g.na >= 2) {
        for (int xb = bs.xb0; xb < bs.xb1; ++xb) {
#if LRX_VSTAGE
            if (grp == 0) stage_v(vs, V, xb, bs.yb, g);
#endif
            for (int a0 = 0; a0 < (int)g.na; a0 += 2) {
                const bool pair_a = (a0 + 1 < (int)g.na);
                if (grp == 0 || pair_a) {
                    const int ag = a0 + grp;
                    lrx_c2* const b_g = (grp == 0) ? bank0 : bank1;
                    const double2* lb = reinterpret_cast<const double2*>(Lr) +
                        (long long)t * g.l_stride + (unsigned)(ag * (int)g.nxb + xb) * l_step;
                    const double2* rb = reinterpret_cast<const double2*>(Rr) +
                        (long long)t * g.r_stride + (unsigned)(bs.b * (int)g.nyb + bs.yb) * l_step;
                    load_t(b_g, lb, rb);
                    gsync();
#if LRX_VSTAGE
                    conv3_group<true>(b_g, vs, V, xb, bs.yb, g, WaitVBoth{a0 == 0, pair_a});
#else
                    conv3_group<false>(b_g, vs, V, xb, bs.yb, g, WaitVBoth{});
#endif
                }
                __syncthreads();
                {
                    const double2* P2 = reinterpret_cast<const double2*>(Pcr);
                    decode_bank(acc, bank0, P2 + (unsigned)(a0 * (int)g.nxb + xb) * p_step, mb_base, mb_tot);
                    if (pair_a) decode_bank(acc, bank1, P2 + (unsigned)((a0 + 1) * (int)g.nxb + xb) * p_step, mb_base, mb_tot);
                }
                __syncthreads();
            }
        }
    } else {
        for (int xb = bs.xb0; xb < bs.xb1; xb += 2) {
            const bool two = (xb + 1 < bs.xb1);
            if (grp == 0 || two) {
                const int xb_g = xb + grp;
                lrx_c2* const b_g = (grp == 0) ? bank0 : bank1;
#if LRX_VSTAGE
                const bool use_st = (grp == 0) || (LRX_VSTAGE >= 2);
                lrx_v_t* const vs_g = (grp == 0) ? vs : (vs + TR * VRS);
                if (use_st) stage_v(vs_g, V, xb_g, bs.yb, g);
#endif
                const double2* lb = reinterpret_cast<const double2*>(Lr) +
                    (long long)t * g.l_stride + (unsigned)xb_g * l_step;
                const double2* rb = reinterpret_cast<const double2*>(Rr) +
                    (long long)t * g.r_stride + (unsigned)(bs.b * (int)g.nyb + bs.yb) * l_step;
                load_t(b_g, lb, rb);
                gsync();
#if LRX_VSTAGE
                // Each group staged its own tile when LRX_VSTAGE >= 2 (group 1 reads L2 otherwise),
                // so each waits for its own copies; group 1 must not wait at VREADY, where group 0
                // never arrives on this path (the 3x3x1 k-grid deadlock, 2026-12-08).
                if (grp == 0) {
                    conv3_group<true>(b_g, vs, V, xb_g, bs.yb, g, WaitVBoth{true, false, true});
                } else if constexpr (LRX_VSTAGE >= 2) {
                    conv3_group<true>(b_g, vs + TR * VRS, V, xb_g, bs.yb, g, WaitVBoth{true, false, true});
                } else {
                    conv3_group<false>(b_g, vs, V, xb_g, bs.yb, g, WaitVBoth{});
                }
#else
                conv3_group<false>(b_g, vs, V, xb_g, bs.yb, g, WaitVBoth{});
#endif
            }
            __syncthreads();
            {
                const double2* P2 = reinterpret_cast<const double2*>(Pcr);
                decode_bank(acc, bank0, P2 + (unsigned)xb * p_step, mb_base, mb_tot);
                if (two) decode_bank(acc, bank1, P2 + (unsigned)(xb + 1) * p_step, mb_base, mb_tot);
            }
            __syncthreads();
        }
    }
}

// Dump MB_CNT c-blocks [mb_beg, mb_beg + MB_CNT) of one trial's register accumulator into
// dead shared memory (bank0/bank1: 64*NK elements for MB_CNT=1, 128*NK for MB_CNT=2).
template <int MB_CNT>
__device__ __forceinline__ void store_acc_smem(lrx_c2* buf, const double (&acc)[KW][MB][4], int mb_beg) {
    static_assert(MB_CNT == 1 || MB_CNT == 2, "MB_CNT must be 1 or 2");
    const int tid_s = lrx_tid_fresh();
    const int warp = tid_s >> 5, lane_s = tid_s & 31;
    const int gr = lane_s >> 2, tk = lane_s & 3;
#pragma unroll
    for (int kk = 0; kk < KW; ++kk) {
        const int k = warp + kk * NWARP;
        if (k < NK) {
#pragma unroll
            for (int mo = 0; mo < MB_CNT; ++mo) {
                const int mb = mb_beg + mo;
                const int idx = ((k * MB_CNT + mo) * 8 + gr) * 8 + 2 * tk;
                buf[idx]     = {acc[kk][mb][0], acc[kk][mb][2]};
                buf[idx + 1] = {acc[kk][mb][1], acc[kk][mb][3]};
            }
        }
    }
}

template <int MB_CNT>
__device__ __forceinline__ void flush_smem_slice(const lrx_c2* buf, int mb_beg, lrx_c2* A,
                                                 lrx_c2* slots, int* count, BlockState& bs,
                                                 int t, bool finish_ngrp, const DecodeGeo& g) {
    const int tid = threadIdx.x;
    lrx_c2* At = A + (long long)t * g.a_stride;
    const int nc = (int)g.nc, nb = (int)g.nb, my = (int)g.my, y0 = bs.yb * 8;
    const int b = bs.b, c = bs.c;
    const int mb_base = CCHUNK ? bs.mb_base : 0;
    const int cid = CCHUNK ? bs.cid : bs.it;
    const int citems = CCHUNK ? ((int)g.n_cblk * (int)g.items) : (int)g.items;
    const bool first_ch = bs.first_ch != 0, last_ch = bs.last_ch != 0;
    const int ngrp = (int)g.ngrp;
    const int total = NK * MB_CNT * 64;
    if (ngrp == 1) {
        for (int e = tid; e < total; e += blockDim.x) {
            const int nu = e & 7;
            const int gr_e = (e >> 3) & 7;
            const int km = e >> 6;
            const int mo = (MB_CNT == 1) ? 0 : (km & 1);
            const int k = (MB_CNT == 1) ? km : (km >> 1);
            const int cc = (mb_base + mb_beg + mo) * 8 + gr_e;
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
            if (tid == 0) bs.last_sh = atomicAdd(count + (long long)t * citems + cid, 1) == ngrp - 1;
            __syncthreads();
            if (bs.last_sh) {
                __threadfence();
                const int c_base = mb_base * 8;
                const int nc_chunk = CCHUNK ? max(0, min(MB * 8, nc - c_base)) : nc;
                for (int e = tid; e < NK * nc_chunk * 8; e += blockDim.x) {
                    const int nu = e & 7, c_loc = (e >> 3) % nc_chunk, k = (e >> 3) / nc_chunk;
                    const int cc = c_base + c_loc;
                    if (y0 + nu < my) {
                        const unsigned o = (unsigned)((k * MB * 8 + c_loc) * 8 + nu);
                        double2 s_val = __ldcg(reinterpret_cast<const double2*>(
                            slots + (t_off + (unsigned long long)cid) * SLOT + o));
                        for (int q = 1; q < ngrp; ++q) {
                            const double2 tv = __ldcg(reinterpret_cast<const double2*>(
                                slots + (t_off + (unsigned long long)q * (unsigned long long)citems + (unsigned long long)cid) * SLOT + o));
                            s_val.x += tv.x; s_val.y += tv.y;
                        }
                        At[(((long long)k * nc + cc) * nb + b) * my + y0 + nu] = {s_val.x, s_val.y};
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void flush_single_acc(const double (&acc)[KW][MB][4], lrx_c2* smem,
                                                 lrx_c2* A, lrx_c2* slots, int* count, BlockState& bs,
                                                 int t, const DecodeGeo& g) {
    if constexpr (MB == 1) {
        store_acc_smem<1>(smem, acc, 0);
        __syncthreads();
        flush_smem_slice<1>(smem, 0, A, slots, count, bs, t, true, g);
        __syncthreads();
    } else if constexpr (MB == 2) {
        store_acc_smem<2>(smem, acc, 0);
        __syncthreads();
        flush_smem_slice<2>(smem, 0, A, slots, count, bs, t, true, g);
        __syncthreads();
    } else {
        for (int mb0 = 0; mb0 < MB; mb0 += 2) {
            if (mb0 + 2 <= MB) {
                store_acc_smem<2>(smem, acc, mb0);
                __syncthreads();
                flush_smem_slice<2>(smem, mb0, A, slots, count, bs, t, mb0 + 2 >= MB, g);
                __syncthreads();
            } else {
                store_acc_smem<1>(smem, acc, mb0);
                __syncthreads();
                flush_smem_slice<1>(smem, mb0, A, slots, count, bs, t, true, g);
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
    __shared__ BlockState bs;
    auto bank_of = [&](int gidx) -> lrx_c2* { return smem + gidx * (TR * RS); };
#if LRX_VSTAGE
    auto vs_ptr = [&]() -> lrx_v_t* { return reinterpret_cast<lrx_v_t*>(smem + 2 * TR * RS); };
#else
    auto vs_ptr = [&]() -> lrx_v_t* { return nullptr; };
#endif
    constexpr bool FULL_K = (NK % NWARP == 0);

    if (threadIdx.x == 0) bs.blk = static_cast<int>(blockIdx.x);
    __syncthreads();
    while (bs.blk < (int)g.work) {
        if (threadIdx.x == 0) {
            // ph outer, yb middle, (b, c_blk, tgrp) inner: concurrent SMs share V/Lr/Rr in L2.
            const int blk = bs.blk;
#if LRX_CCHUNK
            const int n_cblk = (int)g.n_cblk;
            const int nt_c = n_cblk * (int)g.t_groups;
            const int nt_cb = (int)g.nb * nt_c;
            const int per_ph = (int)g.nyb * nt_cb;
            const int ph = blk / per_ph;
            const int rem = blk - ph * per_ph;
            const int yb = rem / nt_cb;
            const int rem2 = rem - yb * nt_cb;
            const int b = rem2 / nt_c;
            const int rem3 = rem2 - b * nt_c;
            const int c_blk = rem3 / (int)g.t_groups;
            const int tgrp = rem3 - c_blk * (int)g.t_groups;
            const int it = yb * (int)g.nb + b;
            const int cid = c_blk * (int)g.items + it;
            const int citems = n_cblk * (int)g.items;
            bs.yb = yb;
            bs.b = b;
            bs.it = it;
            bs.cid = cid;
            bs.mb_base = c_blk * MB;
            bs.c = ph * citems + cid;
#else
            const int nt_b = (int)g.nb * (int)g.t_groups;
            const int per_ph = (int)g.nyb * nt_b;
            const int ph = blk / per_ph;
            const int rem = blk - ph * per_ph;
            const int yb = rem / nt_b;
            const int rem2 = rem - yb * nt_b;
            const int b = rem2 / (int)g.t_groups;
            const int tgrp = rem2 - b * (int)g.t_groups;
            bs.yb = yb;
            bs.b = b;
            bs.it = yb * (int)g.nb + b;
            bs.cid = bs.it;
            bs.mb_base = 0;
            bs.c = ph * (int)g.items + bs.it;
#endif
            bs.t_beg = (tgrp * (int)g.bt) / (int)g.t_groups;
            bs.t_end = ((tgrp + 1) * (int)g.bt) / (int)g.t_groups;
            bs.xb0_ph = ph * (int)g.per;
            bs.xb1_ph = min((int)g.nxb, bs.xb0_ph + (int)g.per);
            bs.ch = 0;
        }
        __syncthreads();

        while (bs.ch < (int)g.n_chunks && bs.xb0_ph + bs.ch * (int)g.chunk_xb < bs.xb1_ph) {
            if (threadIdx.x == 0) {
                bs.xb0 = bs.xb0_ph + bs.ch * (int)g.chunk_xb;
                bs.xb1 = min(bs.xb1_ph, bs.xb0 + (int)g.chunk_xb);
                bs.first_ch = (bs.ch == 0) ? 1 : 0;
                bs.last_ch = (bs.xb1 >= bs.xb1_ph) ? 1 : 0;
                bs.t_base = bs.t_beg;
            }
            __syncthreads();

            while (bs.t_base < bs.t_end) {
                if (threadIdx.x == 0) bs.t_cur = min(BT_REG, bs.t_end - bs.t_base);
                __syncthreads();
                if constexpr (BT_REG >= 2) {
                    if (bs.t_cur >= 2) {
                        double acc[BT_REG][KW][MB][4];
#pragma unroll
                        for (int ti = 0; ti < BT_REG; ++ti)
#pragma unroll
                            for (int kk = 0; kk < KW; ++kk)
#pragma unroll
                                for (int mb = 0; mb < MB; ++mb)
                                    acc[ti][kk][mb][0] = acc[ti][kk][mb][1] =
                                        acc[ti][kk][mb][2] = acc[ti][kk][mb][3] = 0.0;
                        for (int xb = bs.xb0; xb < bs.xb1; ++xb) {
#if LRX_VSTAGE
                            if constexpr (E_REG <= 4) {
                                if ((lrx_tid_fresh() >> 8) == 0) stage_v(vs_ptr(), V, xb, bs.yb, g);
                            }
#endif
                            for (int a = 0; a < (int)g.na; ++a) {
#pragma unroll
                                for (int ti = 0; ti + 1 < BT_REG; ti += 2) {
                                    if (ti + 1 < bs.t_cur) {
                                        const int grp = lrx_tid_fresh() >> 8;
                                        lrx_c2* const b_g = bank_of(grp);
#if LRX_VSTAGE
                                        if constexpr (E_REG > 4) {
                                            if (grp == 0 && a == 0 && ti == 0)
                                                stage_v(vs_ptr(), V, xb, bs.yb, g);
                                        }
#endif
                                        {
                                            const unsigned l_step = (unsigned)(NK * H * 32);
                                            const int t_g = bs.t_base + ti + grp;
                                            const double2* lb = reinterpret_cast<const double2*>(Lr) +
                                                (long long)t_g * g.l_stride +
                                                (unsigned)(a * (int)g.nxb + xb) * l_step;
                                            const double2* rb = reinterpret_cast<const double2*>(Rr) +
                                                (long long)t_g * g.r_stride +
                                                (unsigned)(bs.b * (int)g.nyb + bs.yb) * l_step;
                                            load_t(b_g, lb, rb);
                                        }
                                        GroupSync{BAR_G + grp}();
#if LRX_VSTAGE
                                        conv3_group<true>(b_g, vs_ptr(), V, xb, bs.yb, g,
                                                          WaitVBoth{a == 0 && ti == 0, true});
#else
                                        conv3_group<false>(b_g, nullptr, V, xb, bs.yb, g, WaitVBoth{});
#endif
                                        // Issue initial Pcr __ldcs BEFORE __syncthreads() to hide HBM latency
                                        // behind the inter-group barrier wait!
                                        const int tid_p = lrx_tid_fresh();
                                        const int warp_p = tid_p >> 5;
                                        const int mb_tot = CCHUNK ? (int)g.mb_total : MB;
                                        const int mb_base = CCHUNK ? bs.mb_base : 0;
                                        const double2* const pb_k0 = reinterpret_cast<const double2*>(Pcr) +
                                            (unsigned)(a * (int)g.nxb + xb) * (unsigned)(NK * mb_tot * 64) +
                                            (unsigned)((warp_p * mb_tot + mb_base) * 64 + (tid_p & 31));
                                        double2 pc_init = make_double2(0.0, 0.0);
                                        if (FULL_K || warp_p < NK) pc_init = lrx_ldcs_pc(pb_k0);
                                        __syncthreads();
                                        decode_bank_dual(acc[ti], acc[ti + 1], bank_of(0), bank_of(1),
                                                         pb_k0, pc_init, mb_base, mb_tot);
                                        __syncthreads();
                                    }
                                }
                            }
                        }
                        if constexpr (MB == 1) {
#pragma unroll
                            for (int ti = 0; ti + 1 < BT_REG; ti += 2) {
                                if (ti + 1 < bs.t_cur) {
                                    store_acc_smem<1>(bank_of(0), acc[ti], 0);
                                    store_acc_smem<1>(bank_of(1), acc[ti + 1], 0);
                                    __syncthreads();
                                    for (int s = 0; s < 2; ++s) {
                                        flush_smem_slice<1>(bank_of(s), 0, A, slots, count, bs,
                                                            bs.t_base + ti + s, true, g);
                                    }
                                    __syncthreads();
                                }
                            }
                        } else {
#pragma unroll
                            for (int ti = 0; ti + 1 < BT_REG; ti += 2) {
                                if (ti + 1 < bs.t_cur) {
                                    flush_single_acc(acc[ti], smem, A, slots, count, bs, bs.t_base + ti, g);
                                    flush_single_acc(acc[ti + 1], smem, A, slots, count, bs, bs.t_base + ti + 1, g);
                                }
                            }
                        }
                    }
                }
                if (bs.t_cur & 1) {
                    double acc_odd[KW][MB][4];
#pragma unroll
                    for (int kk = 0; kk < KW; ++kk)
#pragma unroll
                        for (int mb = 0; mb < MB; ++mb)
                            acc_odd[kk][mb][0] = acc_odd[kk][mb][1] =
                                acc_odd[kk][mb][2] = acc_odd[kk][mb][3] = 0.0;
                    const int t_odd = bs.t_base + (bs.t_cur - 1);
                    run_single_trial(acc_odd, t_odd, bs, bank_of(0), bank_of(1), vs_ptr(), Lr, Rr, V, Pcr, g);
                    flush_single_acc(acc_odd, smem, A, slots, count, bs, t_odd, g);
                }
                __syncthreads();
                if (threadIdx.x == 0) bs.t_base += BT_REG;
                __syncthreads();
            }
            if (threadIdx.x == 0) ++bs.ch;
            __syncthreads();
        }
        if (threadIdx.x == 0) bs.blk += static_cast<int>(gridDim.x);
        __syncthreads();
    }
}
)__lrx__";

static bool is_pow2_le8(int n) { return n >= 1 && n <= 8 && (n & (n - 1)) == 0; }
static int select_reg_mode(int nkx, int nky, int nkz) {
    const int nk = nkx * nky * nkz;
    if (nk <= 8) return 1;
    if (nk <= 64 && is_pow2_le8(nkx) && is_pow2_le8(nky) && is_pow2_le8(nkz)) return 2;
    return 0;
}

// ctx, nkx, nky, nkz, K, mb_chunk, cchunk, conj_r, fma, vstage, vreal
using DKey = std::tuple<CUcontext, int, int, int, int, int, int, int, int, int, int>;
static std::map<DKey, Built> g_dcache;
static std::map<DKey, std::string> g_dfail;

static ffi::Error build_decode(int nkx, int nky, int nkz, int K, int mb, int conj_r, int fma, int vreal,
                               std::string_view mathdx_root, std::string_view cubin_dir, const Built** out) {
    CudaEnv env;
    if (ffi::Error e = query_cuda_env(&env); !e.success()) return e;
    const lrx_kbox::Geometry geo{nkx, nky, nkz};
    const long long nk = static_cast<long long>(nkx) * nky * nkz;
    const long long v_elem_bytes = vreal ? 8LL : 16LL;
    const int reg_mode = select_reg_mode(nkx, nky, nkz);
    const int threads = kThreads;
    const int minb = 1;

    const long long rs = (reg_mode > 0) ? (nk | 1LL) : geo.rs();
    const long long vrs = (reg_mode == 1) ? (nk | 1LL) : nk;
    const long long smem2 = 2LL * static_cast<long long>(kTile) * kTile * rs * 16LL;
    const long long smem_v_slot = static_cast<long long>(kTile) * kTile * vrs * v_elem_bytes;
    const long long smemv = smem2 + smem_v_slot;
    const long long smemv2 = smem2 + 2LL * smem_v_slot;
    constexpr long long kBlockStateSmem = 128LL;   // static SMEM for __shared__ BlockState bs
    const int vstage = (smemv2 + kBlockStateSmem <= env.smem_optin) ? 2
                     : ((smemv + kBlockStateSmem <= env.smem_optin) ? 1 : 0);
    const long long smem = (vstage == 2) ? smemv2 : ((vstage == 1) ? smemv : smem2);
    const long long smem_1v = (vstage >= 1) ? smemv : smem2;

    const long long kw = (nk + (threads / 32) - 1) / (threads / 32);
    const int max_axis = std::max({nkx, nky, nkz});
    // E_REG == 8 (reg_mode == 2, max_axis == 8, e.g. 8x8x1) spills at MB >= 2 on sm_80;
    // capping mb_cap = 1 keeps 0 spills (127 regs) and unlocks BT_REG = 2 dual-trial decode.
    const int mb_cap = (kw > 0 && kw <= 8)
        ? ((reg_mode == 2 && max_axis == 8) ? 1 : std::max(1, static_cast<int>(8 / kw)))
        : 1;
    const int mb_chunk = std::max(1, std::min(mb, mb_cap));
    const int n_cblk = (mb > 0) ? ((mb + mb_chunk - 1) / mb_chunk) : 1;
    const int cchunk = (n_cblk > 1) ? 1 : 0;

    int bt_reg = 1;
    if (kw * mb_chunk <= 8) {
        if (reg_mode > 0) {
            // E_REG == 8 (8x8x1: KW=4, MB=1) fits BT_REG=2 when V is staged (vstage >= 1: 8 acc
            // blocks + 32 FFT regs <= 128); cap at BT_REG=1 when vstage == 0 or kw * mb_chunk > 4.
            const int max_acc_blocks = (reg_mode == 2 && max_axis == 8 && (kw * mb_chunk > 4 || vstage == 0)) ? 4 : 8;
            const int raw_bt = static_cast<int>(max_acc_blocks / std::max(1LL, kw * mb_chunk));
            bt_reg = raw_bt >= 4 ? 4 : (raw_bt >= 2 ? 2 : 1);
        } else {
            bt_reg = (kw * mb_chunk <= 4 && nkx <= 12) ? 2 : 1;
        }
    }

    const int eff_fma = (fma != 0 || !has_full_rate_dmma(env.cc_major, env.cc_minor)) ? 1 : 0;
    const DKey key{env.ctx, nkx, nky, nkz, K, mb_chunk, cchunk, conj_r, eff_fma, vstage, vreal};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (auto it = g_dcache.find(key); it != g_dcache.end()) { *out = &it->second; return ffi::Error::Success(); }
        if (auto it = g_dfail.find(key); it != g_dfail.end()) return fail("kernel build (cached failure)", it->second);
    }
    auto sticky = [&](ffi::Error e) {
        if (!is_transient_build_error(e.message())) {
            std::lock_guard<std::mutex> lock(g_mu);
            g_dfail.emplace(key, e.message());
        }
        return e;
    };
    std::string cuda_inc, root;
    if (ffi::Error e = check_nvrtc_env(env, mathdx_root, &cuda_inc, &root); !e.success()) return sticky(e);
    if (smem2 + kBlockStateSmem > env.smem_optin || kw > 8 || mb < 1) {
        std::ostringstream os;
        os << "GATE mathdx-kconv-outer-decode-tile: got k-grid (" << nkx << "," << nky << "," << nkz << "), "
           << mb << " c blocks: two banks " << smem2 << " B (want <= " << env.smem_optin << " B of opt-in shared "
              "memory) and kw=" << kw << " k-blocks per lane (want <= 8, the register file); fix: none "
              "here -- ffi.fft.klead_outer_decode_refusal routes such a shape to the outer conv + XLA decode";
        return sticky(fail("tile", os.str(), ffi::ErrorCode::kInvalidArgument));
    }
    std::vector<std::string> defs = {
        "--std=c++17", "--device-as-default-execution-space",
        "--gpu-architecture=sm_" + std::to_string(env.cc_major) + std::to_string(env.cc_minor),
        "-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY",
        "-DLRX_NX=" + std::to_string(nkx), "-DLRX_NY=" + std::to_string(nky), "-DLRX_NZ=" + std::to_string(nkz),
        "-DLRX_K=" + std::to_string(K), "-DLRX_THREADS=" + std::to_string(threads),
        "-DLRX_MINB=" + std::to_string(minb), "-DLRX_MB=" + std::to_string(mb_chunk),
        "-DLRX_CCHUNK=" + std::to_string(cchunk),
        "-DLRX_CONJ=" + std::to_string(conj_r), "-DLRX_FMA=" + std::to_string(eff_fma),
        "-DLRX_VSTAGE=" + std::to_string(vstage), "-DLRX_VREAL=" + std::to_string(vreal),
        "-DLRX_REGMODE=" + std::to_string(reg_mode), "-DLRX_BTREG=" + std::to_string(bt_reg),
        "-DLRX_SM=" + std::to_string(env.cc_major * 100 + env.cc_minor * 10)};
    std::ostringstream stem;
    stem << "kconv_outer_dec_" << nkx << "x" << nky << "x" << nkz << "_K" << K << "_mb" << mb_chunk
         << (cchunk ? "_cc1" : "")
         << "_c" << conj_r << (eff_fma ? "_fma" : "") << (vstage == 2 ? "_vs2" : (vstage ? "_vs" : "_vl2"))
         << (vreal ? "_vr" : "") << "_r" << reg_mode << "_b" << bt_reg
         << "_sm" << env.cc_major << env.cc_minor;
    rtc::Image img;
    std::string path;
    if (ffi::Error e = compile_outer_prog(kDecodeSrc, "lrx_kconv_outer_decode.cu", "lrx_kconv_outer_decode",
                                          std::move(defs), root, cuda_inc, cubin_dir, stem.str(),
                                          static_cast<int>(smem), env.smem_optin, &img, &path,
                                          "kconv-outer-dec-v2"); !e.success())
        return sticky(e);
    Built b;
    b.fn = img.fn; b.smem = static_cast<int>(smem); b.smem_1v = static_cast<int>(smem_1v);
    b.minb = minb; b.sms = env.sms; b.l2_bytes = env.l2_bytes; b.threads = threads;
    b.reg_mode = reg_mode; b.bt_reg = bt_reg; b.mb_chunk = mb_chunk;
    if (mklpin::announce_here() || mklpin::debug_print_here()) {
        const char* build_kind = img.from_disk
            ? (img.lock_wait_ms > 0.0 ? "peer-lock-wait + disk-cache hit" : "disk-cache hit")
            : "NVRTC built";
        const std::string wait_note = img.lock_wait_ms > 0.0
            ? (" [lock_wait=" + std::to_string(static_cast<long long>(img.lock_wait_ms + 0.5)) + " ms]")
            : std::string();
        mklpin::diag_fprintf("[kconv_outer] decode %s kgrid=(%d,%d,%d) K=%d c-blocks=%d/%d cchunk=%d conj_r=%d K-sum=%s "
                     "V=%s/%s mode=%s bt_reg=%d sm_%d%d in %.1f ms%s (%d threads, %d blocks/SM, smem=%d B of %d, "
                     "cubin %s)\n",
                     build_kind, nkx, nky, nkz, K, mb_chunk, mb, cchunk, conj_r,
                     eff_fma ? "fma" : "dmma", vstage == 2 ? "staged2" : (vstage ? "staged" : "L2"), vreal ? "f64" : "c128",
                     reg_mode == 2 ? "reg-shfl" : (reg_mode == 1 ? "reg-1lane" : "smem-fusedx"), bt_reg,
                     env.cc_major, env.cc_minor, img.ms, wait_note.c_str(), threads, minb, b.smem, env.smem_optin,
                     path.empty() ? "not cached (no cubin_dir)"
                                  : (img.from_disk ? path.c_str() : (img.stored ? "stored" : "store FAILED")));
    }
    std::lock_guard<std::mutex> lock(g_mu);
    auto [it, inserted] = g_dcache.emplace(key, b);
    if (!inserted && img.mod != nullptr && driver_api().ModuleUnload != nullptr) {
        (void)driver_api().ModuleUnload(img.mod);
    }
    *out = &it->second;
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
                                   bool is_reg_mode = true, long long n_cblk = 1) {
    (void)na; (void)is_reg_mode;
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
        // With yb-outer, (b, c_blk, tgrp) inner: at most ceil(slots / (nb * n_cblk * t_groups))
        // distinct yb tiles are active concurrently in L2.
        const long long eff_cblk = std::max(1LL, n_cblk);
        const long long active_yb = std::min(
            nyb, (slots + nb * eff_cblk * best.t_groups - 1) / (nb * eff_cblk * best.t_groups));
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
    if (bt * items * pairs == 0) {
        if (A->size_bytes() > 0) {
            if (cudaMemsetAsync(A->untyped_data(), 0, A->size_bytes(), stream) != cudaSuccess)
                return fail("klead outer decode", "cudaMemsetAsync(empty A)");
        }
        return ffi::Error::Success();
    }
    const Built* k = nullptr;
    if (ffi::Error e = build_decode(static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                                    static_cast<int>(4 * H), static_cast<int>(mb), conj_r ? 1 : 0, static_cast<int>(ksum),
                                    vreal, mathdx_root, cubin_dir, &k);
        !e.success())
        return e;
    const long long work_units = nxb;
    const long long mb_chunk = k->mb_chunk;
    const long long n_cblk = (mb + mb_chunk - 1) / mb_chunk;
    const long long citems = n_cblk * items;
    const long long slot_bytes = nk * mb_chunk * 64 * 16;
    const long long slots_resident = static_cast<long long>(k->sms) * k->minb;
    const long long v_unit_bytes = 64LL * nk * (vreal ? 8LL : 16LL);
    const long long a_tile_bytes = nk * std::min<long long>(nc, 8 * mb_chunk) * 8LL * 16LL;
    const DecodePlan plan = plan_decode_grid(
        citems, work_units, bt, slots_resident, slot_bytes, nk * na * mx * nb * my * 16,
        k->l2_bytes, nb, nyb, v_unit_bytes, a_tile_bytes, na, k->bt_reg, k->reg_mode > 0, n_cblk);
    const long long ngrp = plan.ngrp;
    const long long t_groups = plan.t_groups;
    const long long combos = citems * ngrp;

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
    g.n_cblk = n_cblk;
    g.mb_total = mb;
    g.scale = scale;
    if (g.work >= (int64_t(1) << 31) || bt * citems >= (int64_t(1) << 31))
        return bad("too many (trial_group, phase, c_blk, item) blocks for 32-bit indices");
    void* sp = nullptr;
    void* np = nullptr;
    if (ngrp > 1) {
        auto sl = scratch.Allocate(static_cast<size_t>(bt * g.combos * slot_bytes));
        auto cn = scratch.Allocate(static_cast<size_t>(bt * citems * sizeof(int)));
        if (!sl.has_value() || !cn.has_value())
            return fail("klead outer decode", "scratch allocation (slots, counters)");
        if (cudaMemsetAsync(*cn, 0, static_cast<size_t>(bt * citems * sizeof(int)), stream) != cudaSuccess)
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

#define LRX_OUTER_COMMON_ATTRS \
    .Attr<int64_t>("nkx").Attr<int64_t>("nky").Attr<int64_t>("nkz").Attr<double>("scale").Attr<int64_t>("conj_r")
#define LRX_OUTER_TAIL_ATTRS \
    .Attr<std::string_view>("mathdx_root").Attr<std::string_view>("cubin_dir")

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadOuterCudaFfi, lorrax_ffi::kconv_outer::KleadOuterConv,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>().Arg<xla::ffi::AnyBuffer>().Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        LRX_OUTER_COMMON_ATTRS LRX_OUTER_TAIL_ATTRS);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadOuterKsumCudaFfi, lorrax_ffi::kconv_outer::KleadOuterConvKsum,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::AnyBuffer>().Arg<xla::ffi::AnyBuffer>().Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        LRX_OUTER_COMMON_ATTRS .Attr<int64_t>("ksum") LRX_OUTER_TAIL_ATTRS);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KConvMathdxKleadOuterDecodeCudaFfi, lorrax_ffi::kconv_outer::KleadOuterDecode,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>().Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>().Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>().Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
        LRX_OUTER_COMMON_ATTRS .Attr<int64_t>("ksum") LRX_OUTER_TAIL_ATTRS);
