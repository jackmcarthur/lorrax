// hipfft/fourier_plan_rocm_ffi.cc -- lorrax_fourier_plan_rocm: local separable
// DFT with per-axis supports as ONE custom call (ROCM leg of LocalFourierPlan).
//
// Libraries: none linked.  rocBLAS and hipFFT are resolved from the mapped
// ROCm wheel libraries (RTLD_NOLOAD closure, one ROCm per process).  The
// unified remap/phase kernel is hipRTC-built via common/rtc_build and disk-cached.
// Workspace (hipFFT + rocBLAS + ping-pong banks) arrives as an explicit uint8
// result sized by lrx_fourier_plan_workspace_bytes.
#include "../common/leg.h"
#if !defined(LRX_LEG_ROCM)
#  error "hipfft/fourier_plan_rocm_ffi.cc is ROCM-leg only (the CUDA leg is cufft/fourier_plan_cuda_ffi.cc)"
#endif

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../common/c_abi.h"
#include "../common/ffi_helpers.h"
#include "../common/fourier_plan_common.h"
#include "../common/gpu_runtime.h"
#include "../common/mkl_thread_pin.h"
#include "../common/rtc_build.h"

namespace lorrax_ffi::fourier_plan_rocm {

namespace ffi = ::xla::ffi;
namespace fpc = ::lorrax_ffi::fourier_plan_common;
using fpc::RemapShape;
using fpc::RemapT2D;
using fpc::fill_fast_div32;
using fpc::fits_int;
using fpc::kIntMax;
using fpc::match_remap_t2d;
using fpc::prod;

static ffi::Error err(const std::string& what) {
    return ffi::Error(ffi::ErrorCode::kInternal, "lorrax_fourier_plan_rocm: " + what);
}
static ffi::Error bad(const std::string& what) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "lorrax_fourier_plan_rocm: " + what);
}

// ---- rocBLAS / hipFFT C ABI (no vendor headers linked) -----------------------
struct Z { double x, y; };
using RbHandle = void*;
using RbStatus = int;
constexpr int kRbOpNone = 111, kRbOpTrans = 112;
using RbZgemm = RbStatus (*)(RbHandle, int, int, int32_t, int32_t, int32_t, const Z*, const Z*,
                             int32_t, const Z*, int32_t, const Z*, Z*, int32_t);
using RbZgemmSb = RbStatus (*)(RbHandle, int, int, int32_t, int32_t, int32_t, const Z*, const Z*,
                               int32_t, int64_t, const Z*, int32_t, int64_t, const Z*, Z*,
                               int32_t, int64_t, int32_t);
using FftHandle = void*;
using FftResult = int;
constexpr int kFftZ2Z = 0x69;
constexpr int kFftForward = -1, kFftBackward = 1;

struct Api {
    RbStatus (*rb_create)(RbHandle*) = nullptr;
    RbStatus (*rb_set_stream)(RbHandle, lrx::gpu::Stream) = nullptr;
    RbStatus (*rb_set_workspace)(RbHandle, void*, size_t) = nullptr;
    RbStatus (*rb_start_query)(RbHandle) = nullptr;
    RbStatus (*rb_stop_query)(RbHandle, size_t*) = nullptr;
    RbZgemm zgemm = nullptr;
    RbZgemmSb zgemm_sb = nullptr;
    FftResult (*fft_create)(FftHandle*) = nullptr;
    FftResult (*fft_set_auto)(FftHandle, int) = nullptr;
    FftResult (*fft_make_many)(FftHandle, int, int*, int*, int, int, int*, int, int, int, int, size_t*) = nullptr;
    FftResult (*fft_set_stream)(FftHandle, lrx::gpu::Stream) = nullptr;
    FftResult (*fft_set_work)(FftHandle, void*) = nullptr;
    FftResult (*fft_exec_z2z)(FftHandle, Z*, Z*, int) = nullptr;
    FftResult (*fft_destroy)(FftHandle) = nullptr;
    std::string rocblas_path, hipfft_path, err;
};

static std::string loaded_path(void* sym) {
    Dl_info info{};
    return (sym && dladdr(sym, &info) && info.dli_fname) ? std::string(info.dli_fname) : std::string("?");
}

// Resolve any candidate SONAME from the already-mapped copy or beside a mapped ROCm wheel library.
static void* open_mapped(std::initializer_list<const char*> sonames, std::string* where) {
    for (const char* soname : sonames) {
        if (void* h = dlopen(soname, RTLD_NOW | RTLD_NOLOAD)) return h;
    }
    static const char* kSiblings[] = {
        "librocblas.so.5", "librocblas.so.4", "librocblas.so",
        "libhipfft.so.0", "libhipfft.so.1", "libhipfft.so",
        "librocfft.so.0", "librocfft.so",
        "librocsolver.so.0", "librocsolver.so.1", "librocsolver.so",
        "libhipblaslt.so.1", "libhipblaslt.so",
        "libhipsolver.so.1", "libhipsolver.so",
        "libhipblas.so.3", "libhipblas.so"};
    static const char* kProbes[] = {"rocblas_create_handle", "hipfftCreate", "rocfft_setup",
                                    "rocsolver_get_version_string", "hipblasLtCreate",
                                    "hipsolverCreate", "hipblasCreate"};
    for (const char* s : kSiblings) {
        void* h = dlopen(s, RTLD_NOW | RTLD_NOLOAD);
        if (h == nullptr) continue;
        void* any = nullptr;
        for (const char* sym : kProbes) {
            if ((any = dlsym(h, sym)) != nullptr) break;
        }
        Dl_info info{};
        if (any == nullptr || !dladdr(any, &info) || info.dli_fname == nullptr) continue;
        std::string dir(info.dli_fname);
        const std::string base = dir.substr(0, dir.find_last_of('/'));
        for (const char* soname : sonames) {
            const std::string path = base + "/" + soname;
            if (void* h2 = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) { *where = path; return h2; }
        }
    }
    return nullptr;
}

static const Api& api() {
    static const Api a = [] {
        Api r;
        std::string w1, w2;
        void* hb = open_mapped({"librocblas.so.5", "librocblas.so.4", "librocblas.so"}, &w1);
        void* hf = open_mapped({"libhipfft.so.0", "libhipfft.so.1", "libhipfft.so"}, &w2);
        if (hb == nullptr || hf == nullptr) {
            r.err = std::string("GATE fourier-plan-rocm-mapped: ") +
                    (hb == nullptr ? "librocblas.so.5/librocblas.so " : "") +
                    (hf == nullptr ? "libhipfft.so.0/libhipfft.so " : "") +
                    "is neither mapped in this process nor beside a mapped ROCm wheel library; want "
                    "the copies the JAX ROCm plugin maps (one ROCm per process); fix: import jax with "
                    "the rocm plugin before the first call";
            return r;
        }
        auto need = [&](void* h, const char* name) {
            void* p = dlsym(h, name);
            if (p == nullptr) r.err += std::string(r.err.empty() ? "" : ", ") + name;
            return p;
        };
#define LRX_BIND(lib, field, name) r.field = reinterpret_cast<decltype(r.field)>(need(lib, name))
        LRX_BIND(hb, rb_create, "rocblas_create_handle");
        LRX_BIND(hb, rb_set_stream, "rocblas_set_stream");
        LRX_BIND(hb, rb_set_workspace, "rocblas_set_workspace");
        LRX_BIND(hb, rb_start_query, "rocblas_start_device_memory_size_query");
        LRX_BIND(hb, rb_stop_query, "rocblas_stop_device_memory_size_query");
        LRX_BIND(hb, zgemm, "rocblas_zgemm");
        LRX_BIND(hb, zgemm_sb, "rocblas_zgemm_strided_batched");
        LRX_BIND(hf, fft_create, "hipfftCreate");
        LRX_BIND(hf, fft_set_auto, "hipfftSetAutoAllocation");
        LRX_BIND(hf, fft_make_many, "hipfftMakePlanMany");
        LRX_BIND(hf, fft_set_stream, "hipfftSetStream");
        LRX_BIND(hf, fft_set_work, "hipfftSetWorkArea");
        LRX_BIND(hf, fft_exec_z2z, "hipfftExecZ2Z");
        LRX_BIND(hf, fft_destroy, "hipfftDestroy");
#undef LRX_BIND
        if (!r.err.empty()) {
            r.err = "GATE fourier-plan-rocm-symbols: dlsym found no " + r.err;
            return r;
        }
        r.rocblas_path = loaded_path(reinterpret_cast<void*>(r.zgemm));
        r.hipfft_path = loaded_path(reinterpret_cast<void*>(r.fft_exec_z2z));
        return r;
    }();
    return a;
}

// ---- Unified hipRTC remap + optional phase kernel ----------------------------
// kvecs == nullptr performs plain remap/scale; kvecs != nullptr fuses exp(2*pi*i * k.r).
struct RemapPhaseDesc {
    const int32_t* pm[3];
    double inv_n[3];
    uint32_t k_fd_d;
    uint32_t k_fd_mul;
    uint32_t k_fd_sh1;
    uint32_t k_fd_sh2;
    int64_t k_stride;
};

static const char* kRemapPhaseSrc = R"__lrx__(
struct Z { double x, y; };
struct RemapShape {
    int d;
    int k_ax[3];
    long long batch;
    long long out_ext[3];
    long long in_stride[3];
    long long in_vol;
    const int* map[3];
    unsigned int fd_d[3];
    unsigned int fd_mul[3];
    unsigned int fd_sh1[3];
    unsigned int fd_sh2[3];
};
struct RemapPhaseDesc {
    const int* pm[3];
    double inv_n[3];
    unsigned int k_fd_d;
    unsigned int k_fd_mul;
    unsigned int k_fd_sh1;
    unsigned int k_fd_sh2;
    long long k_stride;
};
__device__ __forceinline__ unsigned int lrx_fast_divmod32(
    unsigned int x, unsigned int d, unsigned int mul, unsigned int sh1, unsigned int sh2,
    unsigned int& rem_out) {
    const unsigned int t = __umulhi(mul, x);
    const unsigned int q = (t + ((x - t) >> sh1)) >> sh2;
    rem_out = x - q * d;
    return q;
}
extern "C" __global__ void __launch_bounds__(256)
lrx_plan_remap_phase(const Z* __restrict__ in, Z* __restrict__ out, RemapShape sh,
                     RemapPhaseDesc pd, const double* __restrict__ kvecs,
                     long long total, double sr, double si) {
    const bool use_u32 = (sh.fd_d[0] != 0u);
    const bool has_phase = (kvecs != nullptr);
    const bool unit = (sr == 1.0 && si == 0.0);
    const bool real_scale = (si == 0.0);
    const long long step = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
        long long src = 0, b = 0;
        long long coord[3] = {0, 0, 0};
        bool zero = false;
        if (use_u32) {
            unsigned int rem = (unsigned int)i;
#pragma unroll
            for (int a = 2; a >= 0; --a) {
                if (a < sh.d) {
                    unsigned int o = 0u;
                    rem = lrx_fast_divmod32(rem, sh.fd_d[a], sh.fd_mul[a], sh.fd_sh1[a], sh.fd_sh2[a], o);
                    const long long j = sh.map[a] ? (long long)sh.map[a][o] : (long long)o;
                    zero |= (j < 0);
                    src += j * sh.in_stride[a];
                    if (has_phase) coord[a] = pd.pm[a] ? (long long)pd.pm[a][o] : (long long)o;
                }
            }
            b = (long long)rem;
            src += b * sh.in_vol;
        } else {
            long long rem = i;
            for (int a = sh.d - 1; a >= 0; --a) {
                const long long o = rem % sh.out_ext[a];
                rem /= sh.out_ext[a];
                const long long j = sh.map[a] ? (long long)sh.map[a][o] : o;
                zero |= (j < 0);
                src += j * sh.in_stride[a];
                if (has_phase) coord[a] = pd.pm[a] ? (long long)pd.pm[a][o] : o;
            }
            b = rem;
            src += b * sh.in_vol;
        }
        if (zero) {
            out[i] = Z{0.0, 0.0};
            continue;
        }
        Z v = in[src];
        if (has_phase) {
            long long k_idx = b;
            if (pd.k_stride > 1) {
                if (use_u32 && pd.k_fd_d != 0u) {
                    unsigned int unused_rem = 0u;
                    k_idx = (long long)lrx_fast_divmod32((unsigned int)b, pd.k_fd_d, pd.k_fd_mul,
                                                         pd.k_fd_sh1, pd.k_fd_sh2, unused_rem);
                } else {
                    k_idx = b / pd.k_stride;
                }
            }
            const double* kv = kvecs + k_idx * sh.d;
            double phi = 0.0;
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                if (a < sh.d) phi += kv[sh.k_ax[a]] * ((double)coord[a] * pd.inv_n[a]);
            }
            double sp = 0.0, cp = 1.0;
            sincospi(2.0 * phi, &sp, &cp);
            v = Z{v.x * cp - v.y * sp, v.x * sp + v.y * cp};
        }
        if (unit) out[i] = v;
        else if (real_scale) out[i] = Z{sr * v.x, sr * v.y};
        else out[i] = Z{sr * v.x - si * v.y, sr * v.y + si * v.x};
    }
}
)__lrx__";

static const char* kRemapT2DSrc = R"__lrx__(
struct Z { double x, y; };
struct RemapT2D {
    long long batch;
    long long r_in;
    long long c_in;
    long long c_out;
    long long r_out;
    const int* map_c;
    const int* map_r;
};
extern "C" __global__ void __launch_bounds__(256)
lrx_plan_remap_t2d(const Z* __restrict__ in, Z* __restrict__ out, RemapT2D t2d,
                   long long tiles_c, long long tiles_r, long long total_tiles,
                   double sr, double si) {
    __shared__ Z tile[16][17];
    const bool unit = (sr == 1.0 && si == 0.0);
    const bool real_scale = (si == 0.0);
    for (long long tidx = (long long)blockIdx.x; tidx < total_tiles; tidx += (long long)gridDim.x) {
        const long long tr = tidx % tiles_r;
        const long long tmp = tidx / tiles_r;
        const long long tc = tmp % tiles_c;
        const long long b = tmp / tiles_c;
        const long long ro0 = tr * 16;
        const long long co0 = tc * 16;
        const long long ro = ro0 + (long long)threadIdx.y;
        const long long co = co0 + (long long)threadIdx.x;
        if (ro < t2d.r_out && co < t2d.c_out) {
            const long long ri = t2d.map_r ? (long long)t2d.map_r[ro] : ro;
            const long long ci = t2d.map_c ? (long long)t2d.map_c[co] : co;
            Z v = (ri < 0 || ci < 0) ? Z{0.0, 0.0} : in[(b * t2d.r_in + ri) * t2d.c_in + ci];
            if (!unit) v = real_scale ? Z{sr * v.x, sr * v.y} : Z{sr * v.x - si * v.y, sr * v.y + si * v.x};
            tile[threadIdx.y][threadIdx.x] = v;
        }
        __syncthreads();
        const long long co_w = co0 + (long long)threadIdx.y;
        const long long ro_w = ro0 + (long long)threadIdx.x;
        if (co_w < t2d.c_out && ro_w < t2d.r_out) {
            out[(b * t2d.c_out + co_w) * t2d.r_out + ro_w] = tile[threadIdx.x][threadIdx.y];
        }
        __syncthreads();
    }
}
)__lrx__";

static ffi::Error remap_t2d_kernel(int dev, const std::string& cache_dir, rtc::Function* out) {
    static std::mutex mu;
    static std::map<int, rtc::Function> built;
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = built.find(dev); it != built.end()) { *out = it->second; return ffi::Error::Success(); }
    const rtc::DriverApi& dapi = rtc::driver_api();
    if (!dapi.ok) return err("remap_t2d: module API: " + dapi.err);
    std::string arch;
    LORRAX_GPU_CHECK(lrx::gpu::device_arch(dev, &arch));
    rtc::Program prog;
    prog.src = kRemapT2DSrc;
    prog.name = "lrx_plan_remap_t2d.hip";
    prog.kernel = "lrx_plan_remap_t2d";
    prog.defs = {rtc::kOptOption, "-std=c++17", rtc::arch_option(arch)};
    std::string missing;
    const std::string key_hex = rtc::hex16(rtc::key(prog, &missing));
    const std::string dir = missing.empty() ? cache_dir : std::string();
    const std::string path =
        dir.empty() ? std::string() : dir + "/plan_remap_t2d_" + rtc::arch_tag(arch) + "_" + key_hex + rtc::kImageExt;
    rtc::Image img;
    std::string where, e;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &e)) return err("remap_t2d: " + where + ": " + e);
    if (mklpin::announce_here())
        std::fprintf(stderr, "[fourier_plan] ROCM remap_t2d kernel %s: %s in %.1f ms (%s)\n", arch.c_str(),
                     img.from_disk ? "disk-cache hit" : "hipRTC built", img.ms,
                     path.empty() ? "not cached" : (img.from_disk || img.stored ? path.c_str() : "store FAILED"));
    *out = built[dev] = img.fn;
    return ffi::Error::Success();
}

static ffi::Error launch_remap_t2d(rtc::Function fn, const void* in, void* out, const RemapT2D& t2d,
                                   double sr, double si, lrx::gpu::Stream stream) {
    long long tiles_c = (t2d.c_out + 15) / 16;
    long long tiles_r = (t2d.r_out + 15) / 16;
    long long total_tiles = t2d.batch * tiles_c * tiles_r;
    if (total_tiles == 0) return ffi::Error::Success();
    long long blocks = std::min<long long>(total_tiles, 65535LL * 64);
    const void* X = in;
    void* Y = out;
    RemapT2D desc = t2d;
    void* args[] = {&X, &Y, &desc, &tiles_c, &tiles_r, &total_tiles, &sr, &si};
    const rtc::Result r = rtc::driver_api().LaunchKernel(fn, unsigned(blocks), 1, 1, 16u, 16u, 1u, 0,
                                                         reinterpret_cast<rtc::Stream>(stream), args, nullptr);
    if (r != rtc::kOk)
        return err(std::string(LRX_MODULE_API "ModuleLaunchKernel (remap_t2d): ") + rtc::err_string(r));
    return ffi::Error::Success();
}

static ffi::Error remap_kernel(int dev, const std::string& cache_dir, rtc::Function* out) {
    static std::mutex mu;
    static std::map<int, rtc::Function> built;
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = built.find(dev); it != built.end()) { *out = it->second; return ffi::Error::Success(); }
    const rtc::DriverApi& dapi = rtc::driver_api();
    if (!dapi.ok) return err("remap: module API: " + dapi.err);
    std::string arch;
    LORRAX_GPU_CHECK(lrx::gpu::device_arch(dev, &arch));
    rtc::Program prog;
    prog.src = kRemapPhaseSrc;
    prog.name = "lrx_plan_remap_phase.hip";
    prog.kernel = "lrx_plan_remap_phase";
    prog.defs = {rtc::kOptOption, "-std=c++17", rtc::arch_option(arch)};
    std::string missing;
    const std::string key_hex = rtc::hex16(rtc::key(prog, &missing));
    const std::string dir = missing.empty() ? cache_dir : std::string();
    const std::string path =
        dir.empty() ? std::string() : dir + "/plan_remap_phase_" + rtc::arch_tag(arch) + "_" + key_hex + rtc::kImageExt;
    rtc::Image img;
    std::string where, e;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &e)) return err("remap: " + where + ": " + e);
    if (mklpin::announce_here())
        std::fprintf(stderr, "[fourier_plan] ROCM remap_phase kernel %s: %s in %.1f ms (%s)\n", arch.c_str(),
                     img.from_disk ? "disk-cache hit" : "hipRTC built", img.ms,
                     path.empty() ? "not cached" : (img.from_disk || img.stored ? path.c_str() : "store FAILED"));
    *out = built[dev] = img.fn;
    return ffi::Error::Success();
}

static ffi::Error launch_remap_phase(rtc::Function fn, const void* in, void* out, const RemapShape& sh,
                                     double sr, double si, const double* kvecs, int64_t k_stride,
                                     const double inv_n[3], const int32_t* const pm[3],
                                     lrx::gpu::Stream stream) {
    long long total = sh.batch;
    for (int a = 0; a < sh.d; ++a) total *= sh.out_ext[a];
    if (total == 0) return ffi::Error::Success();
    constexpr unsigned kThreads = 256;
    long long blocks = std::min<long long>((total + kThreads - 1) / kThreads, 65535LL * 64);
    RemapShape s = sh;
    fill_fast_div32(s, total);
    RemapPhaseDesc pd{};
    pd.k_stride = k_stride;
    if (kvecs != nullptr) {
        for (int a = 0; a < 3; ++a) { pd.pm[a] = pm[a]; pd.inv_n[a] = inv_n[a]; }
        if (k_stride >= 1 && k_stride <= 0x7fffffffLL) {
            const fpc::FastDiv32 fd = fpc::make_fast_div32(static_cast<uint32_t>(k_stride));
            pd.k_fd_d = fd.d; pd.k_fd_mul = fd.mul; pd.k_fd_sh1 = fd.sh1; pd.k_fd_sh2 = fd.sh2;
        }
    }
    const void* X = in;
    void* Y = out;
    const void* K = kvecs;
    void* args[] = {&X, &Y, &s, &pd, &K, &total, &sr, &si};
    const rtc::Result r = rtc::driver_api().LaunchKernel(fn, unsigned(blocks), 1, 1, kThreads, 1, 1, 0,
                                                         reinterpret_cast<rtc::Stream>(stream), args, nullptr);
    if (r != rtc::kOk)
        return err(std::string(LRX_MODULE_API "ModuleLaunchKernel (remap_phase): ") + rtc::err_string(r));
    return ffi::Error::Success();
}

// ---- Plans & device handles --------------------------------------------------
struct Step {
    enum Kind { kGemm, kRemap, kFft } kind;
    int axis = -1;
    Z* mat = nullptr;
    RemapShape remap{};
    double sr = 1.0, si = 0.0;
    FftHandle fft = nullptr;
    int64_t loops = 1, loop_stride = 0;
    size_t work = 0;
    int64_t in_ext[3]{}, out_ext[3]{};
    int dst_slot = -1;
    bool in_place = false;
};

struct Plan {
    int dev = -1;
    int d = 0;
    int64_t batch = 1;
    int sign = -1;
    double inv_n[3] = {1.0, 1.0, 1.0};
    int64_t kin[3] = {1, 1, 1};
    int64_t kout[3] = {1, 1, 1};
    int32_t* in_pos[3] = {nullptr, nullptr, nullptr};
    int32_t* out_pos[3] = {nullptr, nullptr, nullptr};
    std::vector<Step> steps;
    int64_t max_elems = 0;
    int64_t buf_elems[2] = {0, 0};
    size_t max_work = 0;
    bool rb_ws_known = false;
    size_t rb_ws = 0;
    std::vector<void*> owned;
    std::vector<std::vector<uint8_t>> host_staging;
    std::mutex exec_mu;
    lrx::gpu::Event upload_ev = nullptr;
    lrx::gpu::Stream upload_stream = nullptr;
    bool has_upload_ev = false;
    bool upload_done = true;
    lrx::gpu::Event last_use_ev = nullptr;
    lrx::gpu::Stream last_use_stream = nullptr;
    bool has_last_use = false;
};

static void free_plan(Plan& p) {
    struct ScopedDevice {
        int prev = -1;
        bool switched = false;
        explicit ScopedDevice(int target) {
            if (target >= 0 && lrx::gpu::get_device(&prev) == lrx::gpu::kSuccess && prev != target) {
                if (lrx::gpu::set_device(target) == lrx::gpu::kSuccess) switched = true;
            }
        }
        ~ScopedDevice() {
            if (switched) (void)lrx::gpu::set_device(prev);
        }
    } dev_guard(p.dev);
    if (p.has_last_use && p.last_use_ev != nullptr) {
        (void)lrx::gpu::event_synchronize(p.last_use_ev);
        p.has_last_use = false;
    }
    p.last_use_stream = nullptr;
    if (!p.upload_done && p.has_upload_ev && p.upload_ev != nullptr) {
        (void)lrx::gpu::event_synchronize(p.upload_ev);
        p.upload_done = true;
    }
    if (p.last_use_ev != nullptr) {
        (void)lrx::gpu::event_destroy(p.last_use_ev);
        p.last_use_ev = nullptr;
    }
    if (p.upload_ev != nullptr) {
        (void)lrx::gpu::event_destroy(p.upload_ev);
        p.upload_ev = nullptr;
        p.has_upload_ev = false;
    }
    const Api& A = api();
    for (Step& st : p.steps) {
        if (st.kind == Step::kFft && st.fft != nullptr && A.fft_destroy != nullptr)
            (void)A.fft_destroy(st.fft);
    }
    for (void* ptr : p.owned) (void)LRX_GPU_SYM(Free)(ptr);
    p.steps.clear();
    p.owned.clear();
    p.host_staging.clear();
}

struct PlanEntry {
    fpc::PlanKey meta;
    std::shared_ptr<Plan> plan;
    uint64_t lru_tick = 0;
};

static constexpr size_t kMaxPlans = 64;
static std::mutex g_mu;
static std::unordered_map<uint64_t, std::vector<PlanEntry>> g_plans;
static uint64_t g_lru_tick = 0;
static size_t g_plan_count = 0;

static void evict_lru_locked(std::vector<std::shared_ptr<Plan>>* evicted) {
    while (g_plan_count > kMaxPlans) {
        auto best_bucket = g_plans.end();
        size_t best_idx = 0;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (auto it = g_plans.begin(); it != g_plans.end(); ++it) {
            auto& vec = it->second;
            for (size_t i = 0; i < vec.size(); ++i) {
                if (vec[i].plan.use_count() == 1 && vec[i].lru_tick < best_tick) {
                    best_tick = vec[i].lru_tick;
                    best_bucket = it;
                    best_idx = i;
                }
            }
        }
        if (best_bucket == g_plans.end()) break;  // all cached plans are currently in flight
        auto& vec = best_bucket->second;
        evicted->push_back(std::move(vec[best_idx].plan));
        vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(best_idx));
        if (vec.empty()) g_plans.erase(best_bucket);
        --g_plan_count;
    }
}

template <class T>
static ffi::Error upload(Plan& p, const std::vector<T>& h, T** dptr, lrx::gpu::Stream stream) {
    const size_t bytes = h.size() * sizeof(T);
    void* ptr = nullptr;
    LORRAX_GPU_CHECK(lrx::gpu::device_malloc(&ptr, bytes));
    std::vector<uint8_t> staged(bytes);
    if (bytes > 0) std::memcpy(staged.data(), h.data(), bytes);
    const lrx::gpu::Error copy_err =
        lrx::gpu::memcpy_async(ptr, staged.data(), bytes, lrx::gpu::kHostToDevice, stream);
    if (copy_err != lrx::gpu::kSuccess) {
        (void)LRX_GPU_SYM(Free)(ptr);
        return err(std::string(LRX_GPU_API "MemcpyAsync: ") + lrx::gpu::error_string(copy_err));
    }
    p.owned.push_back(ptr);
    p.host_staging.push_back(std::move(staged));
    *dptr = static_cast<T*>(ptr);
    return ffi::Error::Success();
}

static ffi::Error build_plan(Plan& p, int dev, int64_t batch, const fpc::PlanAttrs& a, int sign,
                             lrx::gpu::Stream stream) {
    const Api& A = api();
    fpc::PlanSchedule sched;
    std::string bad_err;
    if (!fpc::build_schedule(a, batch, /*pair_optin_smem=*/0, "hipFFT", &sched, &bad_err))
        return bad(bad_err);

    const int d = sched.d;
    p.dev = dev;
    p.d = d;
    p.batch = batch;
    p.sign = sign;
    p.max_elems = sched.max_elems;
    p.buf_elems[0] = sched.buf_elems[0];
    p.buf_elems[1] = sched.buf_elems[1];
    for (int ax = 0; ax < d; ++ax) {
        p.inv_n[ax] = sched.inv_n[ax];
        p.kin[ax] = sched.kin[ax];
        p.kout[ax] = sched.kout[ax];
        if (!sched.in_pos[ax].empty())
            if (auto e = upload(p, sched.in_pos[ax], &p.in_pos[ax], stream); e.failure()) return e;
        if (!sched.out_pos[ax].empty())
            if (auto e = upload(p, sched.out_pos[ax], &p.out_pos[ax], stream); e.failure()) return e;
    }

    for (const fpc::SchedStep& ss : sched.steps) {
        Step st;
        st.sr = ss.sr;
        st.dst_slot = ss.dst_slot;
        st.in_place = ss.in_place;
        for (int b = 0; b < d; ++b) { st.in_ext[b] = ss.in_ext[b]; st.out_ext[b] = ss.out_ext[b]; }
        if (ss.kind == fpc::SchedStep::kGemm) {
            st.kind = Step::kGemm;
            st.axis = ss.axis;
            auto h = fpc::fourier_matrix<Z>(
                a.n[ss.axis], a.out_idx.ptr + sched.ooff[ss.axis], a.kout[ss.axis],
                a.in_idx.ptr + sched.ioff[ss.axis], a.kin[ss.axis], sign, a.scale[ss.axis]);
            if (auto e = upload(p, h, &st.mat, stream); e.failure()) return e;
        } else if (ss.kind == fpc::SchedStep::kRemap) {
            st.kind = Step::kRemap;
            st.remap.d = d;
            st.remap.batch = batch;
            st.remap.in_vol = ss.in_vol;
            for (int ax = 0; ax < d; ++ax) {
                st.remap.out_ext[ax] = ss.out_ext[ax];
                st.remap.in_stride[ax] = ss.in_stride[ax];
                st.remap.k_ax[ax] = ss.k_ax[ax];
                if (!ss.maps[ax].empty()) {
                    int32_t* dm = nullptr;
                    if (auto e = upload(p, ss.maps[ax], &dm, stream); e.failure()) return e;
                    st.remap.map[ax] = dm;
                }
            }
        } else {
            st.kind = Step::kFft;
            const fpc::FftRunGeom& g = ss.fft;
            if (g.box > 1) {
                FftHandle h = nullptr;
                if (A.fft_create(&h) != 0) return err("hipfftCreate");
                if (A.fft_set_auto(h, 0) != 0) {
                    A.fft_destroy(h);
                    return err("hipfftSetAutoAllocation");
                }
                int nn[3] = {g.nn[0], g.nn[1], g.nn[2]};
                size_t work = 0;
                const FftResult r = A.fft_make_many(
                    h, g.rank, nn, nn, g.stride, g.dist, nn, g.stride, g.dist, kFftZ2Z, g.howmany, &work);
                if (r != 0) {
                    A.fft_destroy(h);
                    return err("hipfftMakePlanMany failed (" + std::to_string(r) + ")");
                }
                st.fft = h;
                st.loops = g.loops;
                st.loop_stride = g.loop_stride;
                st.work = work;
                p.max_work = std::max(p.max_work, work);
            }
        }
        p.steps.push_back(st);
    }
    LORRAX_GPU_CHECK(lrx::gpu::event_create_with_flags(&p.last_use_ev, lrx::gpu::kEventDisableTiming));
    if (!p.host_staging.empty()) {
        LORRAX_GPU_CHECK(lrx::gpu::event_create_with_flags(&p.upload_ev, lrx::gpu::kEventDisableTiming));
        LORRAX_GPU_CHECK(lrx::gpu::event_record(p.upload_ev, stream));
        p.upload_stream = stream;
        p.has_upload_ev = true;
        p.upload_done = false;
    }
    return ffi::Error::Success();
}

struct DeviceHandle {
    RbHandle h = nullptr;
    std::mutex m;
};

static ffi::Error device_handle(int dev, DeviceHandle** out) {
    static std::mutex mu;
    static std::map<int, std::unique_ptr<DeviceHandle>> handles;
    std::lock_guard<std::mutex> lk(mu);
    auto& slot = handles[dev];
    if (!slot) {
        auto dh = std::make_unique<DeviceHandle>();
        LORRAX_LIB_CHECK(api().rb_create(&dh->h), 0, "rocblas_create_handle");
        LORRAX_LIB_CHECK(api().rb_set_workspace(dh->h, nullptr, 0), 0, "rocblas_set_workspace (initialize)");
        slot = std::move(dh);
    }
    *out = slot.get();
    return ffi::Error::Success();
}

static RbStatus gemm_step(const Api& A, RbHandle h, const Step& st, int d, int64_t batch,
                          const void* src, void* dst, std::string* refusal) {
    const fpc::GemmDims g = fpc::gemm_dims(d, batch, st.in_ext, st.out_ext, st.axis);
    if (!fits_int({g.L, g.R, g.K, g.Np, g.K * g.R, g.Np * g.R})) {
        std::ostringstream os;
        os << "GATE fourier-plan-int32: the GEMM on axis " << st.axis << " has (L, K, N', R) = ("
           << g.L << ", " << g.K << ", " << g.Np << ", " << g.R
           << "); want each <= 2^31-1 (rocBLAS sizes are int); fix: split the batch";
        *refusal = os.str();
        return -1;
    }
    const Z alpha{st.sr, st.si}, beta{0.0, 0.0};
    const Z* X = static_cast<const Z*>(src);
    Z* Y = static_cast<Z*>(dst);
    if (g.R == 1)
        return A.zgemm(h, kRbOpTrans, kRbOpNone, int32_t(g.Np), int32_t(g.L), int32_t(g.K), &alpha,
                       st.mat, int32_t(g.K), X, int32_t(g.K), &beta, Y, int32_t(g.Np));
    return A.zgemm_sb(h, kRbOpNone, kRbOpNone, int32_t(g.R), int32_t(g.Np), int32_t(g.K), &alpha, X,
                      int32_t(g.R), g.K * g.R, st.mat, int32_t(g.K), 0, &beta, Y, int32_t(g.R),
                      g.Np * g.R, int32_t(g.L));
}

static ffi::Error get_plan(int dev, int64_t batch, const fpc::PlanAttrs& a, int64_t sign,
                           lrx::gpu::Stream stream, std::shared_ptr<Plan>* out) {
    const uint64_t hash = fpc::plan_hash(dev, batch, a, sign);
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_plans.find(hash);
        if (it != g_plans.end()) {
            for (auto& entry : it->second) {
                if (entry.meta.matches(dev, batch, a, sign)) {
                    entry.lru_tick = ++g_lru_tick;
                    *out = entry.plan;
                    return ffi::Error::Success();
                }
            }
        }
    }
    auto np = std::make_shared<Plan>();
    if (auto e = build_plan(*np, dev, batch, a, int(sign), stream); e.failure()) {
        if (!np->owned.empty() || !np->host_staging.empty()) (void)lrx::gpu::stream_synchronize(stream);
        free_plan(*np);
        return e;
    }
    std::vector<std::shared_ptr<Plan>> to_free;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto& bucket = g_plans[hash];
        for (auto& entry : bucket) {
            if (entry.meta.matches(dev, batch, a, sign)) {
                entry.lru_tick = ++g_lru_tick;
                *out = entry.plan;
                to_free.push_back(std::move(np));
                break;
            }
        }
        if (to_free.empty()) {
            *out = np;
            bucket.push_back(PlanEntry{fpc::PlanKey::from(dev, batch, a, sign),
                                       std::move(np), ++g_lru_tick});
            ++g_plan_count;
            evict_lru_locked(&to_free);
        }
    }
    for (auto& ev : to_free) free_plan(*ev);
    return ffi::Error::Success();
}

static ffi::Error size_workspace(int dev, Plan* p) {
    bool any_gemm = false;
    for (const Step& st : p->steps) any_gemm |= st.kind == Step::kGemm;
    if (!any_gemm) return ffi::Error::Success();
    DeviceHandle* dh = nullptr;
    FFI_RETURN_IF_ERROR(device_handle(dev, &dh));
    std::lock_guard<std::mutex> lock(dh->m);
    if (p->rb_ws_known) return ffi::Error::Success();
    const Api& A = api();
    size_t ws = 0;
    LORRAX_LIB_CHECK(A.rb_start_query(dh->h), 0, "rocblas_start_device_memory_size_query");
    for (const Step& st : p->steps) {
        if (st.kind != Step::kGemm) continue;
        std::string refusal;
        const RbStatus status = gemm_step(A, dh->h, st, p->d, p->batch, nullptr, nullptr, &refusal);
        if (!refusal.empty()) { A.rb_stop_query(dh->h, &ws); return bad(refusal); }
        if (status != 0 && status != 9 && status != 10) {
            A.rb_stop_query(dh->h, &ws);
            return err("rocBLAS workspace query failed (" + std::to_string(status) + ")");
        }
    }
    LORRAX_LIB_CHECK(A.rb_stop_query(dh->h, &ws), 0, "rocblas_stop_device_memory_size_query");
    p->rb_ws = ws;
    p->rb_ws_known = true;
    return ffi::Error::Success();
}

static ffi::Error workspace_layout(const Plan& p, size_t* total, size_t offsets[3]) {
    size_t sizes[3] = {std::max(p.max_work, p.rb_ws), 0, 0};
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    for (int i = 0; i < 2; ++i) {
        if (p.buf_elems[i] < 0 || static_cast<uint64_t>(p.buf_elems[i]) > limit / sizeof(Z))
            return bad("workspace intermediate byte count overflows size_t");
        sizes[i + 1] = size_t(p.buf_elems[i]) * sizeof(Z);
    }
    *total = 0;
    for (int i = 0; i < 3; ++i) {
        if (*total > limit - 255) return bad("workspace alignment overflows size_t");
        offsets[i] = (*total + 255) & ~size_t(255);
        if (sizes[i] > limit - offsets[i]) return bad("workspace total overflows size_t");
        *total = offsets[i] + sizes[i];
    }
    return ffi::Error::Success();
}

template <class T>
static fpc::Slice<T> to_slice(ffi::Span<const T> s) { return {s.begin(), s.size()}; }

static ffi::Error run(lrx::gpu::Stream stream, ffi::AnyBuffer x, ffi::RemainingArgs rest,
                      ffi::Result<ffi::AnyBuffer> y, ffi::Result<ffi::Buffer<ffi::U8>> workspace,
                      ffi::Span<const int64_t> n, ffi::Span<const int64_t> kin,
                      ffi::Span<const int64_t> kout, ffi::Span<const int64_t> in_idx,
                      ffi::Span<const int64_t> out_idx, ffi::Span<const int64_t> sup_in,
                      ffi::Span<const int64_t> sup_out, ffi::Span<const int64_t> gemm,
                      ffi::Span<const double> scale, ffi::Span<const int64_t> order, int64_t sign,
                      std::string_view cubin_dir) {
    const Api& A = api();
    if (!A.err.empty()) return ffi::Error(ffi::ErrorCode::kFailedPrecondition, A.err);
    if (x.element_type() != ffi::DataType::C128 || y->element_type() != ffi::DataType::C128)
        return bad("complex128 only");
    const int d = int(n.size());
    auto xd = x.dimensions();
    auto yd = y->dimensions();
    if (d < 1 || d > 3 || int(xd.size()) < d || yd.size() != xd.size())
        return bad("1 to 3 trailing transform axes and matching x/y rank");
    int64_t batch = 1;
    for (size_t i = 0; i + d < xd.size(); ++i) {
        if (yd[i] != xd[i]) return bad("x and y leading batch dimensions differ");
        batch *= xd[i];
    }
    const fpc::PlanAttrs attrs{to_slice(n), to_slice(kin), to_slice(kout), to_slice(in_idx),
                               to_slice(out_idx), to_slice(sup_in), to_slice(sup_out),
                               to_slice(gemm), to_slice(order), to_slice(scale)};
    std::string attr_err;
    if (!fpc::validate_plan_attrs(attrs, batch, &attr_err)) return bad(attr_err);
    for (int ax = 0; ax < d; ++ax) {
        if (xd[xd.size() - d + ax] != kin[ax]) return bad("x extent does not match kin");
        if (yd[yd.size() - d + ax] != kout[ax]) return bad("y extent does not match kout");
    }

    fpc::PhaseArgs ph;
    ffi::Error parse_err = ffi::Error::Success();
    if (!fpc::parse_phase_args<ffi::AnyBuffer>(
            rest, ffi::DataType::F64, d, batch, &ph,
            [&](ffi::Error e) { parse_err = std::move(e); },
            [&](const char* msg) { parse_err = bad(msg); }))
        return parse_err;
    if (batch == 0) return ffi::Error::Success();
    int dev = 0;
    LORRAX_GPU_CHECK(lrx::gpu::get_device(&dev));
    std::shared_ptr<Plan> p;
    FFI_RETURN_IF_ERROR(get_plan(dev, batch, attrs, sign, stream, &p));
    {
        std::lock_guard<std::mutex> elk(p->exec_mu);
        if (!p->upload_done && p->has_upload_ev) {
            const lrx::gpu::Error qst = LRX_GPU_SYM(EventQuery)(p->upload_ev);
            if (qst == lrx::gpu::kSuccess) {
                p->upload_done = true;
                p->host_staging.clear();
            } else if (qst == hipErrorNotReady) {
                if (hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
                if (stream != p->upload_stream) {
                    LORRAX_GPU_CHECK(lrx::gpu::stream_wait_event(stream, p->upload_ev, 0));
                }
            } else {
                return err(std::string("hipEventQuery(upload): ") + lrx::gpu::error_string(qst));
            }
        }
    }
    FFI_RETURN_IF_ERROR(size_workspace(dev, p.get()));
    size_t total = 0, offsets[3];
    FFI_RETURN_IF_ERROR(workspace_layout(*p, &total, offsets));
    if (workspace->element_count() != total)
        return bad("explicit workspace result has " + std::to_string(workspace->element_count()) +
                   " bytes; exact plan requires " + std::to_string(total));
    auto* arena = workspace->typed_data();

    const bool fuse_pre = (ph.pre_k != nullptr && !p->steps.empty() && p->steps[0].kind == Step::kRemap);
    const bool pre_before_fft = (ph.pre_k != nullptr && !fuse_pre && !p->steps.empty() &&
                                 p->steps[0].kind == Step::kFft);
    const bool fuse_post = (ph.post_k != nullptr && !p->steps.empty() &&
                            p->steps.back().kind == Step::kRemap &&
                            !(fuse_pre && p->steps.size() == 1));
    if (ph.pre_k != nullptr && !fuse_pre && !pre_before_fft && !p->steps.empty())
        return bad("ROCm pre_kvecs requires leading remap or FFT step (apply pre-phase before leading GEMM)");

    bool need_remap = (ph.pre_k != nullptr || ph.post_k != nullptr), need_t2d = false, any_gemm = false;
    for (size_t i = 0; i < p->steps.size(); ++i) {
        const Step& st = p->steps[i];
        const bool last = (i + 1 == p->steps.size());
        if (st.kind == Step::kRemap) {
            RemapT2D dummy{};
            const bool phased = (i == 0 && fuse_pre) || (last && fuse_post);
            if (!phased && match_remap_t2d(st.remap, &dummy)) need_t2d = true;
            else need_remap = true;
        }
        any_gemm |= (st.kind == Step::kGemm);
    }
    rtc::Function remap_fn = nullptr, remap_t2d_fn = nullptr;
    if (need_remap) FFI_RETURN_IF_ERROR(remap_kernel(dev, std::string(cubin_dir), &remap_fn));
    if (need_t2d) FFI_RETURN_IF_ERROR(remap_t2d_kernel(dev, std::string(cubin_dir), &remap_t2d_fn));

    void* work = std::max(p->max_work, p->rb_ws) ? arena + offsets[0] : nullptr;
    void* buf[2] = {p->buf_elems[0] ? arena + offsets[1] : nullptr,
                    p->buf_elems[1] ? arena + offsets[2] : nullptr};
    DeviceHandle* dh = nullptr;
    std::unique_lock<std::mutex> lk;
    if (any_gemm) {
        FFI_RETURN_IF_ERROR(device_handle(dev, &dh));
        lk = std::unique_lock<std::mutex>(dh->m);
        LORRAX_LIB_CHECK(A.rb_set_stream(dh->h, stream), 0, "rocblas_set_stream");
        LORRAX_LIB_CHECK(A.rb_set_workspace(dh->h, p->rb_ws ? work : nullptr, p->rb_ws), 0, "rocblas_set_workspace");
    }

    auto execute = [&]() -> ffi::Error {
        static constexpr double kUnitInv[3] = {1.0, 1.0, 1.0};
        static constexpr const int32_t* kNullPm[3] = {nullptr, nullptr, nullptr};
        const void* src = x.untyped_data();
        for (size_t i = 0; i < p->steps.size(); ++i) {
            Step& st = p->steps[i];
            const bool last = (i + 1 == p->steps.size());
            void* dst = (st.dst_slot < 0) ? y->untyped_data() : buf[st.dst_slot];
            if (st.kind == Step::kGemm) {
                std::string refusal;
                const RbStatus s = gemm_step(A, dh->h, st, d, batch, src, dst, &refusal);
                if (!refusal.empty()) return bad(refusal);
                if (s != 0)
                    return err("rocBLAS failed (" + std::to_string(s) + ") on axis " +
                               std::to_string(st.axis) + " (" + A.rocblas_path + ")");
            } else if (st.kind == Step::kRemap) {
                if (i == 0 && fuse_pre) {
                    double inv_p[3] = {1.0, 1.0, 1.0};
                    const int32_t* pm[3] = {nullptr, nullptr, nullptr};
                    for (int ax = 0; ax < d; ++ax) {
                        const int lax = st.remap.k_ax[ax];
                        inv_p[ax] = p->inv_n[lax];
                        pm[ax] = st.remap.map[ax] ? nullptr : p->in_pos[lax];
                    }
                    FFI_RETURN_IF_ERROR(launch_remap_phase(remap_fn, src, dst, st.remap, st.sr, st.si,
                                                           ph.pre_k, ph.pre_stride, inv_p, pm, stream));
                } else if (last && fuse_post) {
                    FFI_RETURN_IF_ERROR(launch_remap_phase(remap_fn, src, dst, st.remap, st.sr, st.si,
                                                           ph.post_k, ph.post_stride, p->inv_n, p->out_pos, stream));
                } else {
                    RemapT2D t2d{};
                    if (remap_t2d_fn != nullptr && match_remap_t2d(st.remap, &t2d)) {
                        FFI_RETURN_IF_ERROR(launch_remap_t2d(remap_t2d_fn, src, dst, t2d, st.sr, st.si, stream));
                    } else {
                        FFI_RETURN_IF_ERROR(launch_remap_phase(remap_fn, src, dst, st.remap, st.sr, st.si,
                                                               nullptr, 1, kUnitInv, kNullPm, stream));
                    }
                }
            } else {
                if (i == 0 && pre_before_fft) {
                    FFI_RETURN_IF_ERROR(launch_remap_phase(remap_fn, src, dst, fpc::make_id_remap(d, batch, p->kin),
                                                           1.0, 0.0, ph.pre_k, ph.pre_stride,
                                                           p->inv_n, p->in_pos, stream));
                    src = dst;
                }
                if (st.fft == nullptr) {
                    if (src != dst) {
                        LORRAX_GPU_CHECK(lrx::gpu::memcpy_async(
                            dst, src, size_t(batch) * prod(st.in_ext, d) * sizeof(Z),
                            lrx::gpu::kDeviceToDevice, stream));
                    }
                } else {
                    const int dir = p->sign < 0 ? kFftForward : kFftBackward;
                    if (A.fft_set_stream(st.fft, stream) != 0) return err("hipfftSetStream");
                    if (st.work > 0 && A.fft_set_work(st.fft, work) != 0) return err("hipfftSetWorkArea");
                    auto* in = const_cast<Z*>(static_cast<const Z*>(src));
                    auto* out = static_cast<Z*>(dst);
                    for (int64_t l = 0; l < st.loops; ++l)
                        if (A.fft_exec_z2z(st.fft, in + l * st.loop_stride, out + l * st.loop_stride, dir) != 0)
                            return err("hipfftExecZ2Z (" + A.hipfft_path + ")");
                }
            }
            LORRAX_GPU_CHECK(lrx::gpu::peek_at_last_error());
            src = dst;
        }
        if (p->steps.empty()) {
            if (ph.pre_k != nullptr) {
                FFI_RETURN_IF_ERROR(launch_remap_phase(remap_fn, x.untyped_data(), y->untyped_data(),
                                                       fpc::make_id_remap(d, batch, p->kin), 1.0, 0.0,
                                                       ph.pre_k, ph.pre_stride, p->inv_n, p->in_pos, stream));
            } else {
                LORRAX_GPU_CHECK(lrx::gpu::memcpy_async(y->untyped_data(), x.untyped_data(),
                                                        size_t(batch) * prod(kin.begin(), d) * sizeof(Z),
                                                        lrx::gpu::kDeviceToDevice, stream));
            }
        }
        if (ph.post_k != nullptr && !fuse_post) {
            FFI_RETURN_IF_ERROR(launch_remap_phase(remap_fn, y->untyped_data(), y->untyped_data(),
                                                   fpc::make_id_remap(d, batch, p->kout), 1.0, 0.0,
                                                   ph.post_k, ph.post_stride, p->inv_n, p->out_pos, stream));
            LORRAX_GPU_CHECK(lrx::gpu::peek_at_last_error());
        }
        return ffi::Error::Success();
    };
    ffi::Error result = ffi::Error::Success();
    {
        // Serialize plan execution (hipFFT handle stream/work-area binding) and
        // order cross-stream reuse BEFORE launching kernels on `stream`.
        std::lock_guard<std::mutex> elk(p->exec_mu);
        if (p->last_use_ev != nullptr && p->has_last_use && p->last_use_stream != stream) {
            const lrx::gpu::Error wst = lrx::gpu::stream_wait_event(stream, p->last_use_ev, 0);
            if (wst != lrx::gpu::kSuccess)
                result = err(std::string("hipStreamWaitEvent(last_use): ") + lrx::gpu::error_string(wst));
        }
        if (result.success()) result = execute();
        if (p->last_use_ev != nullptr) {
            if (lrx::gpu::event_record(p->last_use_ev, stream) == lrx::gpu::kSuccess) {
                p->has_last_use = true;
                p->last_use_stream = stream;
            }
        }
    }
    if (any_gemm) {
        const RbStatus status = A.rb_set_workspace(dh->h, nullptr, 0);
        if (result.failure()) return result;
        LORRAX_LIB_CHECK(status, 0, "rocblas_set_workspace (detach)");
    }
    return result;
}

}  // namespace lorrax_ffi::fourier_plan_rocm

extern "C" int LRX_C_ENTRY(lrx_fourier_plan_workspace_bytes)(
    int d, int64_t batch, const int64_t* n, const int64_t* kin, const int64_t* kout,
    const int64_t* in_idx, const int64_t* out_idx, const int64_t* sup_in,
    const int64_t* sup_out, const int64_t* gemm, const double* scale,
    const int64_t* order, int64_t order_size, int64_t sign,
    uint64_t* out, char* error, size_t capacity) {
    using namespace lorrax_ffi::fourier_plan_rocm;
    auto report = [&](const std::string& message) {
        if (error != nullptr && capacity > 0) {
            const size_t length = std::min(message.size(), capacity - 1);
            std::memcpy(error, message.data(), length);
            error[length] = '\0';
        }
        return 1;
    };
    if (out == nullptr) return report("workspace query needs an output pointer");
    *out = 0;
    if (d < 1 || d > 3 || batch < 0 || order_size < 1 || order_size > d + 1 ||
        (sign != -1 && sign != 1) || !n || !kin || !kout || !in_idx || !out_idx ||
        !sup_in || !sup_out || !gemm || !scale || !order)
        return report("workspace query needs a complete 1..3-axis descriptor");
    int64_t ni = 0, no = 0;
    uint64_t full = 1, input = 1, output = 1;
    constexpr uint64_t limit = std::numeric_limits<int64_t>::max() / sizeof(Z);
    for (int a = 0; a < d; ++a) {
        if (n[a] < 1 || kin[a] < 1 || kout[a] < 1 ||
            n[a] > kIntMax || kin[a] > kIntMax || kout[a] > kIntMax ||
            full > limit / uint64_t(n[a]) || input > limit / uint64_t(kin[a]) ||
            output > limit / uint64_t(kout[a]))
            return report("workspace query axis/product exceeds the native range");
        full *= n[a]; input *= kin[a]; output *= kout[a];
        ni += kin[a]; no += kout[a];
    }
    if (uint64_t(batch) > limit / std::max({full, input, output}))
        return report("workspace query batch byte span overflows int64");
    if (batch == 0) return 0;
    try {
        if (!api().err.empty()) return report(api().err);
        int dev = 0;
        if (auto status = lrx::gpu::get_device(&dev); status != lrx::gpu::kSuccess)
            return report(lrx::gpu::error_string(status));
        const fpc::PlanAttrs attrs{{n, size_t(d)}, {kin, size_t(d)}, {kout, size_t(d)},
                                   {in_idx, size_t(ni)}, {out_idx, size_t(no)},
                                   {sup_in, size_t(d)}, {sup_out, size_t(d)},
                                   {gemm, size_t(d)}, {order, size_t(order_size)},
                                   {scale, size_t(d)}};
        std::shared_ptr<Plan> p;
        if (auto e = get_plan(dev, batch, attrs, sign, /*stream=*/nullptr, &p); e.failure())
            return report(e.message());
        if (auto e = size_workspace(dev, p.get()); e.failure()) return report(e.message());
        size_t total = 0, offsets[3];
        if (auto e = workspace_layout(*p, &total, offsets); e.failure()) return report(e.message());
        *out = total;
        return 0;
    } catch (const std::exception& e) {
        return report(e.what());
    }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LorraxFourierPlanRocmFfi, lorrax_ffi::fourier_plan_rocm::run,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Arg<xla::ffi::AnyBuffer>()
        .RemainingArgs()
        .Ret<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::Buffer<xla::ffi::U8>>()
        .Attr<xla::ffi::Span<const int64_t>>("n")
        .Attr<xla::ffi::Span<const int64_t>>("kin")
        .Attr<xla::ffi::Span<const int64_t>>("kout")
        .Attr<xla::ffi::Span<const int64_t>>("in_idx")
        .Attr<xla::ffi::Span<const int64_t>>("out_idx")
        .Attr<xla::ffi::Span<const int64_t>>("sup_in")
        .Attr<xla::ffi::Span<const int64_t>>("sup_out")
        .Attr<xla::ffi::Span<const int64_t>>("gemm")
        .Attr<xla::ffi::Span<const double>>("scale")
        .Attr<xla::ffi::Span<const int64_t>>("order")
        .Attr<int64_t>("sign")
        .Attr<std::string_view>("cubin_dir"));
