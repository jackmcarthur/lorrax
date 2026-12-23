// active_gemm_device_ffi.cc -- the active-range local GEMM with DEVICE-side bounds.
//
//   lorrax_active_gemm_device      C = alpha A[:, :, lo:hi] diag(w) B[:, lo:hi] + beta C_in
//   lorrax_active_gemm_device_out  the same with no C operand (beta 0; every row written)
//
// The same operation, operands and layouts as cublas/local_active_gemm_ffi.cc (the
// lorrax_cublas_local_* targets: row-major (nq,m,K) @ (nq,K,n), int32 bounds (1|nq, 2)), with
// two differences that are the point of this family:
//   * the bounds stay on the device: the kernel (active_gemm_kernel.h) reads them, so a call
//     makes NO device-to-host copy and NO stream synchronization (the cuBLAS handler's
//     per-call read + sync drains the stream inside Sigma's tau loop: on MI250X Fe Sigma tau
//     13.5 s against 9.1 s for the masked XLA route);
//   * the weights are an operand applied on load, so no weighted copy of A is formed, and no
//     workspace is needed (nothing from XLA scratch).
// Invalid bounds cannot be refused without reading them: they give an all-NaN result (the
// guarded Python arm's contract), never a clamped interval.
//
// Leg-neutral: written against lrx::gpu (gpu_runtime.h) and rtc (rtc_build.h) only; the
// kernel text has no vendor spelling except the matrix-core arm each leg selects by its
// device (MFMA on gfx90a / gfx94x, DMMA on CUDA compute capability >= 8.0).  CMake builds it
// into both legs (the CUDA leg in the NVRTC object library beside rtc_build.cc).
// Images: one program, two entry points (complex128, float64), compiled once per (device)
// and disk-cached as active_gemm_t<TM>x<TN>x<TK>_<arch>_<key><ext> with the common key rule.
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "../common/c_abi.h"
#include "../common/ffi_helpers.h"
#include "../common/gpu_runtime.h"
#include "../common/rtc_build.h"
#include "generated/active_gemm_src.h"

namespace lorrax_ffi::active_gemm {

constexpr int kTm = 64, kTn = 64, kTk = 8, kThreads = 256;   // = active_gemm_kernel.h defaults
constexpr int kTkD = 16;   // CUDA DMMA f64 K-slab width (128 B/row, matching c128 TK=8)

static ffi::Error fail(const char* gate, const std::string& why,
                       ffi::ErrorCode code = ffi::ErrorCode::kInvalidArgument) {
    return ffi::Error(code, std::string("GATE ") + gate + ": " + why);
}

struct Kernels {
    rtc::Function z = nullptr, d = nullptr, z32 = nullptr, d32 = nullptr, d128 = nullptr;
    rtc::Function zc = nullptr, z32c = nullptr;    // conj_b: B conjugated on load
    unsigned smem_z = 0, smem_d = 0, smem_z32 = 0, smem_d32 = 0, smem_d128 = 0;  // dynamic SMEM bytes (DMMA)
    int tm = kTm, tn = kTn;                                                      // primary block tile
};

// Targets with FP64 MFMA (v_mfma_f64_16x16x4f64): CDNA2 gfx90a, CDNA3 gfx94x, CDNA4 gfx950.
static bool mfma_target(const std::string& arch) {
#if defined(LRX_LEG_ROCM)
    return arch.rfind("gfx90a", 0) == 0 || arch.rfind("gfx94", 0) == 0 ||
           arch.rfind("gfx950", 0) == 0;
#else
    (void)arch;
    return false;
#endif
}
static int parse_cuda_sm(const std::string& arch) {
    if (arch.rfind("sm_", 0) != 0 || arch.size() < 5) return 0;
    const std::string digits = arch.substr(3);
    for (char ch : digits)
        if (ch < '0' || ch > '9') return 0;
    return std::stoi(digits);
}
// Targets with full-rate FP64 tensor cores (mma.sync.m8n8k4 f64): Ampere sm_80 (A100/A30),
// Hopper sm_90 (H100/H200/GH200), and datacenter Blackwell sm_100 (B100/B200/GB200).
// Consumer/Ada/workstation parts (sm_86, sm_89, sm_120) lack full-rate FP64 tensor cores
// and take the portable FMA path.
static bool dmma_target(const std::string& arch) {
#if defined(LRX_LEG_ROCM)
    (void)arch;
    return false;
#else
    const int sm = parse_cuda_sm(arch);
    return sm == 80 || sm == 90 || sm == 100;
#endif
}
static std::mutex g_mu;
static std::map<int, Kernels> g_cache;
static std::map<int, std::string> g_fail;

struct Prepared {
    rtc::Program prog;
    std::string arch, dir, path, key_hex;
    int mfma = 0, dmma = 0;
    int tm = kTm, tn = kTn;
    int dmma_stages = 2, dmma_d128_stages = 2;
};

static ffi::Error prepare_program(int dev, std::string_view cache_dir, Prepared* out) {
    std::string arch;
    LORRAX_GPU_CHECK(lrx::gpu::device_arch(dev, &arch));
    rtc::Program prog;
    prog.src = kKernelSrc;
    prog.name = "lrx_active_gemm";
    prog.kernel = "lrx_active_gemm_z";
    prog.entries = {"lrx_active_gemm_d", "lrx_active_gemm_zc"};
    // The FP64 matrix-core path where the device has one (ROCM gfx90a / gfx94x / gfx950: MFMA f64
    // 16x16x4; CUDA sm_80 / sm_90 / sm_100: DMMA m8n8k4 f64); every other target takes the FMA path.
    const int mfma = mfma_target(arch) ? 1 : 0;
    const int dmma = dmma_target(arch) ? 1 : 0;
    int tm = kTm, tn = kTn;
    int dmma_stages = 2;
    int dmma_d128_stages = 2;
#if defined(LRX_LEG_CUDA)
    if (dmma) {
        const int sm = parse_cuda_sm(arch);
        int optin = 0, sm_sm = 0, rsv = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&rsv, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess) {
            if (sm == 90 || sm == 100) {
                // Hopper / datacenter Blackwell (H100/H200/GH200/B100/B200/GB200): 128x64 tile
                // lifts arithmetic intensity to 21.3 FLOP/B and uses live optin_smem for up to 6 stages.
                const int stage_bytes_128 = kTk * (128 + 64) * 16;   // 24 KiB per c128 stage
                if (3 * stage_bytes_128 <= optin && (3 * stage_bytes_128 + rsv) <= sm_sm) {
                    tm = 128;
                    tn = 64;
                    dmma_stages = 3;
                    for (int s = 6; s >= 4; --s) {
                        const int need = s * stage_bytes_128;
                        if (need <= optin && (need + rsv) <= sm_sm) {
                            dmma_stages = s;
                            break;
                        }
                    }
                } else {
                    const int need3 = 3 * kTk * (tm + tn) * 16;
                    if (need3 <= optin && 2 * (need3 + rsv) <= sm_sm) dmma_stages = 3;
                }
            } else {
                // A100 sm_80: 3-stage TK=8 for 64x64 c128 (and 3-stage TK_D=16 for 64x64 f64):
                // 49152 B (keeps 2 blocks/SM).
                const int need3 = 3 * kTk * (tm + tn) * 16;
                if (need3 <= optin && 2 * (need3 + rsv) <= sm_sm) dmma_stages = 3;
            }
            // 128x128x16 f64 DMMA (32 KiB/stage): 4 stages (128 KiB) on sm_80, up to 6 (192 KiB) on sm_90/100.
            const int stage_bytes_d128 = kTkD * (128 + 128) * 8;
            const int max_d128_stages = (sm == 80) ? 4 : 6;
            for (int s = max_d128_stages; s >= 2; --s) {
                const int need = s * stage_bytes_d128;
                if (need <= optin && (need + rsv) <= sm_sm) {
                    dmma_d128_stages = s;
                    break;
                }
            }
        }
    }
#endif
    if (mfma) {
        prog.entries = {"lrx_active_gemm_d", "lrx_active_gemm_zc", "lrx_active_gemm_z32",
                        "lrx_active_gemm_d32", "lrx_active_gemm_z32c", "lrx_active_gemm_d128"};
        prog.extra_key = "mfma-d128-v2";
    } else if (dmma) {
        prog.entries = {"lrx_active_gemm_d", "lrx_active_gemm_zc", "lrx_active_gemm_z32",
                        "lrx_active_gemm_d32", "lrx_active_gemm_z32c", "lrx_active_gemm_d128"};
        prog.extra_key = "dmma-d128-v1";
    }
    prog.defs = {rtc::kOptOption, "-std=c++17", rtc::arch_option(arch),
                 "-DLRX_TM=" + std::to_string(tm), "-DLRX_TN=" + std::to_string(tn),
                 "-DLRX_TK=" + std::to_string(kTk), "-DLRX_MFMA=" + std::to_string(mfma),
                 "-DLRX_DMMA=" + std::to_string(dmma)};
    if (dmma) {
        prog.defs.push_back("-DLRX_DMMA_STAGES=" + std::to_string(dmma_stages));
        prog.defs.push_back("-DLRX_DMMA_D128_STAGES=" + std::to_string(dmma_d128_stages));
    }
    const std::string key_hex = rtc::hex16(rtc::key(prog, nullptr));
    const std::string dir(cache_dir);
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/active_gemm_t" << tm << "x" << tn << "x" << kTk
             << (mfma ? "_mfma" : (dmma ? "_dmma" : "")) << "_"
             << rtc::arch_tag(arch) << "_" << key_hex << rtc::kImageExt;
        path = name.str();
    }
    out->prog = std::move(prog);
    out->arch = std::move(arch);
    out->dir = dir;
    out->path = std::move(path);
    out->key_hex = key_hex;
    out->mfma = mfma;
    out->dmma = dmma;
    out->tm = tm;
    out->tn = tn;
    out->dmma_stages = dmma_stages;
    out->dmma_d128_stages = dmma_d128_stages;
    return ffi::Error::Success();
}

static ffi::Error kernels(std::string_view cache_dir, Kernels* out) {
    int dev = 0;
    LORRAX_GPU_CHECK(lrx::gpu::get_device(&dev));
    std::lock_guard<std::mutex> lock(g_mu);
    if (auto it = g_cache.find(dev); it != g_cache.end()) { *out = it->second; return ffi::Error::Success(); }
    if (auto it = g_fail.find(dev); it != g_fail.end())
        return fail("active-gemm-build", "(cached failure) " + it->second, ffi::ErrorCode::kInternal);
    Prepared prep;
    FFI_RETURN_IF_ERROR(prepare_program(dev, cache_dir, &prep));
    const int mfma = prep.mfma, dmma = prep.dmma;
    const int tm = prep.tm, tn = prep.tn;
    const int dmma_stages = prep.dmma_stages, dmma_d128_stages = prep.dmma_d128_stages;
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prep.prog, prep.dir, prep.path, prep.key_hex, &img, &where, &err)) {
        g_fail.emplace(dev, where + " -- " + err);
        return fail("active-gemm-build", where + " -- " + err, ffi::ErrorCode::kInternal);
    }
    struct ModuleGuard {
        rtc::Module mod = nullptr;
        ~ModuleGuard() {
            if (mod != nullptr && rtc::driver_api().ModuleUnload != nullptr)
                (void)rtc::driver_api().ModuleUnload(mod);
        }
    } mod_guard{img.mod};
    if (!img.from_disk)
        std::fprintf(stderr, "[active_gemm] " LRX_RTC_API " %s tile %dx%dx%d%s %s in %.1f ms%s\n",
                     img.rebuilt_bad ? "rebuilt (cached image refused)" : "built", tm, tn, kTk,
                     mfma ? " mfma" : (dmma ? " dmma" : ""), prep.arch.c_str(), img.ms,
                     img.stored ? " (stored)" : "");
    Kernels k;
    k.tm = tm;
    k.tn = tn;
    k.z = img.fn;
    k.d = img.fns.empty() ? nullptr : img.fns[0];
    if (img.fns.size() >= 2) k.zc = img.fns[1];
    if (img.fns.size() >= 5) { k.z32 = img.fns[2]; k.d32 = img.fns[3]; k.z32c = img.fns[4]; }
    if (img.fns.size() >= 6) k.d128 = img.fns[5];
    if (k.d == nullptr || k.zc == nullptr)
        return fail("active-gemm-build", "entry lrx_active_gemm_d or lrx_active_gemm_zc missing", ffi::ErrorCode::kInternal);
    if ((mfma || dmma) && k.d128 == nullptr)
        return fail("active-gemm-build", "entry lrx_active_gemm_d128 missing", ffi::ErrorCode::kInternal);
    if (dmma) {
        k.smem_z = static_cast<unsigned>(dmma_stages * kTk * (tm + tn) * 16);
        k.smem_d = static_cast<unsigned>(dmma_stages * kTkD * (tm + tn) * 8);
        k.smem_z32 = static_cast<unsigned>(3 * 2 * kTk * 32 * 16);
        k.smem_d32 = static_cast<unsigned>(3 * 2 * kTkD * 32 * 8);
        k.smem_d128 = static_cast<unsigned>(dmma_d128_stages * kTkD * (128 + 128) * 8);
#if defined(LRX_LEG_CUDA)
        const rtc::DriverApi& api = rtc::driver_api();
        auto set_optin = [&](rtc::Function f, unsigned bytes) -> ffi::Error {
            if (f == nullptr) return ffi::Error::Success();
            if (bytes >= 49152u) {
                const CUresult cr = api.FuncSetAttribute(
                    f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(bytes));
                if (cr != CUDA_SUCCESS)
                    return fail("active-gemm-smem", "cuFuncSetAttribute(max_dyn): " + rtc::err_string(cr),
                                ffi::ErrorCode::kInternal);
            }
            if (bytes > 32768u) {
                const CUresult cr = api.FuncSetAttribute(
                    f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                if (cr != CUDA_SUCCESS)
                    return fail("active-gemm-smem", "cuFuncSetAttribute(carveout): " + rtc::err_string(cr),
                                ffi::ErrorCode::kInternal);
            }
            return ffi::Error::Success();
        };
        FFI_RETURN_IF_ERROR(set_optin(k.z, k.smem_z));
        FFI_RETURN_IF_ERROR(set_optin(k.zc, k.smem_z));
        FFI_RETURN_IF_ERROR(set_optin(k.d, k.smem_d));
        FFI_RETURN_IF_ERROR(set_optin(k.z32, k.smem_z32));
        FFI_RETURN_IF_ERROR(set_optin(k.z32c, k.smem_z32));
        FFI_RETURN_IF_ERROR(set_optin(k.d32, k.smem_d32));
        FFI_RETURN_IF_ERROR(set_optin(k.d128, k.smem_d128));
#endif
    }
    mod_guard.mod = nullptr;
    g_cache.emplace(dev, k);
    *out = k;
    return ffi::Error::Success();
}

// c_in == nullptr: the `_out` binding (no C operand, beta = 0).
static ffi::Error Launch(lrx::gpu::Stream stream, ffi::AnyBuffer a, ffi::AnyBuffer b,
                         ffi::AnyBuffer w, ffi::BufferR2<ffi::S32> bounds,
                         const ffi::AnyBuffer* c_in, ffi::Result<ffi::AnyBuffer> c_out,
                         int64_t nq, int64_t m, int64_t k, int64_t n, int64_t weighted,
                         double alpha_re, double alpha_im, double beta_re, double beta_im,
                         int64_t conj_b, std::string_view cache_dir) {
    const auto bad = [](const std::string& why) { return fail("active-gemm-operands", why); };
    if (nq < 1 || m < 1 || k < 1 || n < 1)
        return bad("want positive nq, m, K, n");
    if (nq > 65535 || m > 65535LL * kTm || n > 2147483647LL || k > INT32_MAX - 128 ||
        m * k > (1LL << 62) / nq || k * n > (1LL << 62) / nq || m * n > (1LL << 62) / nq)
        return fail("active-gemm-grid", "got nq=" + std::to_string(nq) + ", m=" + std::to_string(m) +
                    "; want nq <= 65535 and m <= " + std::to_string(65535LL * kTm) +
                    " (one grid z-plane per row, 64-row tiles in y)");
    const ffi::DataType dt = a.element_type();
    if (dt != ffi::DataType::C128 && dt != ffi::DataType::F64)
        return bad("want complex128 or float64 operands");
    if (b.element_type() != dt || c_out->element_type() != dt || (c_in && c_in->element_type() != dt) ||
        (weighted && w.element_type() != dt))
        return bad("want every operand in one dtype");
    const auto ad = a.dimensions(), bd = b.dimensions(), od = c_out->dimensions();
    if (ad.size() != 3 || bd.size() != 3 || od.size() != 3 || ad[0] != nq || ad[1] != m ||
        ad[2] != k || bd[0] != nq || bd[1] != k || bd[2] != n || od[0] != nq || od[1] != m || od[2] != n)
        return bad("want A (nq,m,K), B (nq,K,n), C (nq,m,n)");
    if (c_in) {
        const auto cd = c_in->dimensions();
        if (cd.size() != 3 || cd[0] != nq || cd[1] != m || cd[2] != n)
            return bad("want the C input to match the result shape (nq,m,n)");
    }
    if (!c_in && (beta_re != 0.0 || beta_im != 0.0))
        return bad("the no-C binding requires beta = 0");
    if (dt == ffi::DataType::F64 && (alpha_im != 0.0 || beta_im != 0.0))
        return bad("real operands require real alpha/beta");
    const auto wd = w.dimensions();
    if (weighted && (wd.size() != 2 || wd[0] != nq || wd[1] != k))
        return bad("want weights (nq,K) when weighted = 1");
    const auto bnd = bounds.dimensions();
    if (bnd[1] != 2 || (bnd[0] != 1 && bnd[0] != nq))
        return bad("want bounds (1|nq, 2)");

    Kernels ks;
    FFI_RETURN_IF_ERROR(kernels(cache_dir, &ks));
    // Block tile per call: 64 x 64, or 32 x 32 (matrix-core images) where it pads clearly less --
    // Fe's W synthesis (m = n = 156): 64-row tiles cover 192 x 192 (66 % useful), 32-row tiles
    // 160 x 160 (95 %).  A pure function of (m, n): no device or host data is read.
    const auto useful = [&](int64_t t) {
        return double(m) * double(n) / (double((m + t - 1) / t * t) * double((n + t - 1) / t * t));
    };
    const auto useful_rect = [&](int64_t tm, int64_t tn) {
        return double(m) * double(n) / (double((m + tm - 1) / tm * tm) * double((n + tn - 1) / tn * tn));
    };
    const bool small = ks.z32 != nullptr &&
                       (useful(32) > useful(64) + 0.05 ||
                        (ks.tm != kTm && useful(32) > useful_rect(ks.tm, ks.tn) + 0.15)) &&
                       (m + 31) / 32 <= 65535;
    // Large f64 on MFMA/DMMA: 128 x 128 lifts arithmetic intensity from 8 to 16 FLOP/B when enough
    // blocks exist to saturate the device's CUs/SMs without material edge padding.
    int dev = 0;
    LORRAX_GPU_CHECK(lrx::gpu::get_device(&dev));
    const bool d_big = dt == ffi::DataType::F64 && ks.d128 != nullptr && !small &&
                       m >= 256 && n >= 256 &&
                       nq * ((m + 127) / 128) * ((n + 127) / 128) >= 2 * lrx::gpu::device_multiprocessor_count(dev) &&
                       useful(128) >= useful(64) - 0.05;
    const int64_t bt_m = d_big ? 128 : (small ? 32 : ks.tm);
    const int64_t bt_n = d_big ? 128 : (small ? 32 : ks.tn);
    const bool cj = conj_b != 0 && dt == ffi::DataType::C128;   // real B: conj is the identity
    rtc::Function fn = dt == ffi::DataType::C128
        ? (cj ? (small ? ks.z32c : ks.zc) : (small ? ks.z32 : ks.z))
        : (d_big ? ks.d128 : (small ? ks.d32 : ks.d));
    const void* A = a.untyped_data();
    const void* B = b.untyped_data();
    const void* W = weighted ? w.untyped_data() : nullptr;
    const int* BD = bounds.typed_data();
    void* C = c_out->untyped_data();
    const void* C_in = c_in ? c_in->untyped_data() : C;
    int bstride = bnd[0] == 1 ? 0 : 2, nb = static_cast<int>(bnd[0]);
    int mi = static_cast<int>(m), ki = static_cast<int>(k), ni = static_cast<int>(n);
    int read_c = (c_in && (beta_re != 0.0 || beta_im != 0.0)) ? 1 : 0;
    void* args[] = {&A, &B, &W, &BD, &bstride, &nb, &C_in, &C, &mi, &ki, &ni,
                    &alpha_re, &alpha_im, &beta_re, &beta_im, &read_c};
    const unsigned gx = static_cast<unsigned>((n + bt_n - 1) / bt_n);
    const unsigned gy = static_cast<unsigned>((m + bt_m - 1) / bt_m);
    const unsigned smem = dt == ffi::DataType::C128
        ? (small ? ks.smem_z32 : ks.smem_z)
        : (d_big ? ks.smem_d128 : (small ? ks.smem_d32 : ks.smem_d));
    const rtc::Result r = rtc::driver_api().LaunchKernel(
        fn, gx, gy, static_cast<unsigned>(nq), kThreads, 1, 1, smem,
        reinterpret_cast<rtc::Stream>(stream), args, nullptr);
    if (r != rtc::kOk)
        return fail("active-gemm-launch", LRX_MODULE_API "ModuleLaunchKernel: " + rtc::err_string(r),
                    ffi::ErrorCode::kInternal);
    return ffi::Error::Success();
}

static ffi::Error Dispatch(lrx::gpu::Stream s, ffi::AnyBuffer a, ffi::AnyBuffer b, ffi::AnyBuffer w,
                           ffi::BufferR2<ffi::S32> bounds, ffi::AnyBuffer c_in,
                           ffi::Result<ffi::AnyBuffer> c_out, int64_t nq, int64_t m, int64_t k,
                           int64_t n, int64_t weighted, double alpha_re, double alpha_im,
                           double beta_re, double beta_im, int64_t conj_b,
                           std::string_view cubin_dir) {
    return Launch(s, a, b, w, bounds, &c_in, c_out, nq, m, k, n, weighted, alpha_re, alpha_im,
                  beta_re, beta_im, conj_b, cubin_dir);
}

static ffi::Error OutDispatch(lrx::gpu::Stream s, ffi::AnyBuffer a, ffi::AnyBuffer b,
                              ffi::AnyBuffer w, ffi::BufferR2<ffi::S32> bounds,
                              ffi::Result<ffi::AnyBuffer> c_out, int64_t nq, int64_t m, int64_t k,
                              int64_t n, int64_t weighted, double alpha_re, double alpha_im,
                              int64_t conj_b, std::string_view cubin_dir) {
    return Launch(s, a, b, w, bounds, nullptr, c_out, nq, m, k, n, weighted, alpha_re, alpha_im,
                  0.0, 0.0, conj_b, cubin_dir);
}

}  // namespace lorrax_ffi::active_gemm

extern "C" int LRX_C_ENTRY(lrx_active_gemm_prebuild)(
    int dev, const char* cache_dir, char* why, int why_len) {
    auto say = [&](const std::string& m) {
        if (why && why_len > 0) std::snprintf(why, static_cast<size_t>(why_len), "%s", m.c_str());
        return 1;
    };
    if (!cache_dir || !*cache_dir) return say("cache_dir is empty");
    if (dev < 0 && lrx::gpu::get_device(&dev) != lrx::gpu::kSuccess)
        return say("could not query device");
    lorrax_ffi::active_gemm::Prepared prep;
    const xla::ffi::Error e = lorrax_ffi::active_gemm::prepare_program(dev, cache_dir, &prep);
    if (!e.success()) return say(e.message());
    if (!prep.path.empty() && !lorrax_ffi::rtc::exists(prep.path))
        (void)lorrax_ffi::rtc::try_precompile(prep.prog, prep.dir, prep.path, prep.key_hex);
    return 0;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ActiveGemmDeviceFfi, lorrax_ffi::active_gemm::Dispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Arg<xla::ffi::AnyBuffer>()                    // A (nq, m, K)
        .Arg<xla::ffi::AnyBuffer>()                    // B (nq, K, n)
        .Arg<xla::ffi::AnyBuffer>()                    // w (nq, K), or any 1-element buffer
        .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()      // bounds (1|nq, 2), read on the device
        .Arg<xla::ffi::AnyBuffer>()                    // C input (may share storage with the result)
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq")
        .Attr<int64_t>("m")
        .Attr<int64_t>("k")
        .Attr<int64_t>("n")
        .Attr<int64_t>("weighted")
        .Attr<double>("alpha_re")
        .Attr<double>("alpha_im")
        .Attr<double>("beta_re")
        .Attr<double>("beta_im")
        .Attr<int64_t>("conj_b")                       // 1: B read conjugated on load
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ActiveGemmDeviceOutFfi, lorrax_ffi::active_gemm::OutDispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::AnyBuffer>()
        .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nq")
        .Attr<int64_t>("m")
        .Attr<int64_t>("k")
        .Attr<int64_t>("n")
        .Attr<int64_t>("weighted")
        .Attr<double>("alpha_re")
        .Attr<double>("alpha_im")
        .Attr<int64_t>("conj_b")
        .Attr<std::string_view>("cubin_dir"));
