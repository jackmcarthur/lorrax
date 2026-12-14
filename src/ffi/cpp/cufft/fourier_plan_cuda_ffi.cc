// lorrax_fourier_plan_mathdx: local separable DFT with per-axis supports as ONE
// custom call (CUDA leg of common.fourier_plan.LocalFourierPlan).
// `lorrax_fourier_plan` is the same handler without fused-pair build attrs.
//
//   y = R_out · F_{sign} · E_in · x   over the d <= 3 trailing axes of x,
//
// row-major in and out: cuBLAS ZGEMM axes, optional cuBLASDx fused trailing
// pair (NVRTC via common/rtc_build), cuFFT Z2Z runs (scratch work area from
// XLA), and remap/phase kernels from fourier_plan.cu.
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cufft.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xla/ffi/api/ffi.h"

#include "../common/mkl_thread_pin.h"
#include "../common/rtc_build.h"
#include "fourier_plan.h"

namespace lorrax_ffi::fourier_plan {

void launch_remap_phase(const void* in, void* out, const RemapShape& sh, double sr, double si,
                        const double* kvecs, int64_t k_stride,
                        double inv0, double inv1, double inv2,
                        const int32_t* pm0, const int32_t* pm1, const int32_t* pm2,
                        cudaStream_t stream);

namespace ffi = ::xla::ffi;
namespace fpc = ::lorrax_ffi::fourier_plan_common;
using fpc::fits_int;
using fpc::prod;

static ffi::Error err(const std::string& what) {
    return ffi::Error(ffi::ErrorCode::kInternal, "lorrax_fourier_plan: " + what);
}
static ffi::Error bad(const std::string& what) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "lorrax_fourier_plan: " + what);
}

template <class T>
static fpc::Slice<T> to_slice(ffi::Span<const T> s) { return {s.begin(), s.size()}; }

static fpc::PlanAttrs make_attrs(
    ffi::Span<const int64_t> n, ffi::Span<const int64_t> kin, ffi::Span<const int64_t> kout,
    ffi::Span<const int64_t> in_idx, ffi::Span<const int64_t> out_idx,
    ffi::Span<const int64_t> sup_in, ffi::Span<const int64_t> sup_out,
    ffi::Span<const int64_t> gemm, ffi::Span<const double> scale,
    ffi::Span<const int64_t> order) {
    return {to_slice(n), to_slice(kin), to_slice(kout), to_slice(in_idx), to_slice(out_idx),
            to_slice(sup_in), to_slice(sup_out), to_slice(gemm), to_slice(order), to_slice(scale)};
}

struct Step {
    enum Kind { kGemm, kRemap, kFft, kPair } kind;
    int axis = -1;
    cuDoubleComplex* mat = nullptr;
    cuDoubleComplex* mat2 = nullptr;
    CUfunction fn = nullptr;
    int threads = 0, smem = 0, grid = 0;
    RemapShape remap{};
    double sr = 1.0, si = 0.0;
    cufftHandle fft = 0;
    int64_t loops = 1, loop_stride = 0;
    size_t work = 0;
    int64_t in_ext[3]{}, out_ext[3]{};
    int dst_slot = -1;
    bool in_place = false;
    bool has_pre_k = false;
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
    std::vector<void*> owned;
    std::vector<std::vector<uint8_t>> host_staging;
    std::mutex exec_mu;
    cudaEvent_t upload_ev = nullptr;
    cudaStream_t upload_stream = nullptr;
    bool has_upload_ev = false;
    bool upload_done = true;
    cudaEvent_t last_use_ev = nullptr;
    cudaStream_t last_use_stream = nullptr;
    bool has_last_use = false;
};

static void free_plan(Plan& p) {
    struct ScopedDevice {
        int prev = -1;
        bool switched = false;
        explicit ScopedDevice(int target) {
            if (target >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != target) {
                if (cudaSetDevice(target) == cudaSuccess) switched = true;
            }
        }
        ~ScopedDevice() {
            if (switched) (void)cudaSetDevice(prev);
        }
    } dev_guard(p.dev);
    if (p.has_last_use && p.last_use_ev != nullptr) {
        (void)cudaEventSynchronize(p.last_use_ev);
        p.has_last_use = false;
    }
    p.last_use_stream = nullptr;
    if (!p.upload_done && p.has_upload_ev && p.upload_ev != nullptr) {
        (void)cudaEventSynchronize(p.upload_ev);
        p.upload_done = true;
    }
    if (p.last_use_ev != nullptr) {
        (void)cudaEventDestroy(p.last_use_ev);
        p.last_use_ev = nullptr;
    }
    if (p.upload_ev != nullptr) {
        (void)cudaEventDestroy(p.upload_ev);
        p.upload_ev = nullptr;
        p.has_upload_ev = false;
    }
    for (Step& st : p.steps) {
        if (st.kind == Step::kFft && st.fft != 0) cufftDestroy(st.fft);
    }
    for (void* ptr : p.owned) cudaFree(ptr);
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
static ffi::Error upload(Plan& p, const std::vector<T>& h, T** dptr, cudaStream_t stream) {
    const size_t bytes = h.size() * sizeof(T);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return err("cudaMalloc");
    std::vector<uint8_t> staged(bytes);
    if (bytes > 0) std::memcpy(staged.data(), h.data(), bytes);
    if (cudaMemcpyAsync(ptr, staged.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaFree(ptr);
        return err("cudaMemcpyAsync");
    }
    p.owned.push_back(ptr);
    p.host_staging.push_back(std::move(staged));
    *dptr = static_cast<T*>(ptr);
    return ffi::Error::Success();
}

// ---- Fused supported trailing pair (cuBLASDx untiled, NVRTC-compiled per shape) ---
// Separable pre_kvecs Bloch phase is compiled ONLY when LRX_HAS_PRE_K == 1 (keeps
// phase-free kernels free of trig code/register bloat and prevents load-loop unroll blowup).
static const char* kPairSrc = R"__lrx__(
#include <cublasdx.hpp>
constexpr int N1 = LRX_N1, K1 = LRX_K1, N2 = LRX_N2, K2 = LRX_K2;
using G1 = decltype(cublasdx::Size<N1, K2, K1>() + cublasdx::Precision<double>() +
                    cublasdx::Type<cublasdx::type::complex>() + cublasdx::Function<cublasdx::function::MM>() +
                    cublasdx::Arrangement<cublasdx::row_major, cublasdx::row_major, cublasdx::row_major>() +
                    cublasdx::SM<LRX_SM>() + cublasdx::Block() + cublasdx::BlockDim<LRX_THREADS>());
using G2 = decltype(cublasdx::Size<N1, N2, K2>() + cublasdx::Precision<double>() +
                    cublasdx::Type<cublasdx::type::complex>() + cublasdx::Function<cublasdx::function::MM>() +
                    cublasdx::Arrangement<cublasdx::row_major, cublasdx::col_major, cublasdx::row_major>() +
                    cublasdx::SM<LRX_SM>() + cublasdx::Block() + cublasdx::BlockDim<LRX_THREADS>());
using T = typename G1::c_value_type;

#if LRX_HAS_PRE_K
__device__ __forceinline__ void lrx_pair_sincospi2(double dot, double* s_out, double* c_out) {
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

struct PairPlanePhase {
    double phi0, k1_inv1, k2_inv2;
    const int* p1;
    const int* p2;
    bool active;
};

__device__ __forceinline__ PairPlanePhase lrx_pair_plane_phase(
    long long p, const double* __restrict__ pre_k, long long pre_stride, int d_axes,
    long long i0_ext, double inv0, double inv1, double inv2,
    const int* __restrict__ p0, const int* __restrict__ p1, const int* __restrict__ p2) {
    if (pre_k == nullptr) return PairPlanePhase{0.0, 0.0, 0.0, nullptr, nullptr, false};
    const long long b = (d_axes == 3) ? (p / i0_ext) : p;
    const long long k_idx = (pre_stride > 1) ? (b / pre_stride) : b;
    const double* kv = pre_k + k_idx * d_axes;
    double phi0 = 0.0, k1v = kv[0], k2v = kv[1];
    if (d_axes == 3) {
        const long long i0 = p - b * i0_ext;
        const long long c0 = p0 ? static_cast<long long>(p0[i0]) : i0;
        phi0 = kv[0] * (static_cast<double>(c0) * inv0);
        k1v = kv[1];
        k2v = kv[2];
    }
    return PairPlanePhase{phi0, k1v * inv1, k2v * inv2, p1, p2, true};
}

__device__ __forceinline__ T lrx_pair_pre_phase(T v, int r, int c, const PairPlanePhase& pp) {
    if (!pp.active) return v;
    const long long c1 = pp.p1 ? static_cast<long long>(pp.p1[r]) : static_cast<long long>(r);
    const long long c2 = pp.p2 ? static_cast<long long>(pp.p2[c]) : static_cast<long long>(c);
    const double phi = pp.phi0 + pp.k1_inv1 * static_cast<double>(c1)
                     + pp.k2_inv2 * static_cast<double>(c2);
    if (phi == 0.0) return v;
    double sp = 0.0, cp = 1.0;
    lrx_pair_sincospi2(phi, &sp, &cp);
    return v * T{cp, sp};
}
#endif

extern "C" __global__ void __launch_bounds__(LRX_THREADS)
lrx_plan_pair(const T* __restrict__ X, T* __restrict__ Y, const T* __restrict__ A1,
              const T* __restrict__ A2, long long n_planes, double ar, double ai
#if LRX_HAS_PRE_K
              , const double* __restrict__ pre_k, long long pre_stride, int d_axes,
              long long i0_ext, double inv0, double inv1, double inv2,
              const int* __restrict__ p0, const int* __restrict__ p1, const int* __restrict__ p2
#endif
              ) {
    extern __shared__ __align__(16) unsigned char smem[];
    const T alpha{ar, ai}, one{1.0, 0.0}, zero{0.0, 0.0};
    T* s1 = reinterpret_cast<T*>(smem);
    T* s2 = s1 + N1 * K1;
    T* sT = s2 + N2 * K2;
    // sP and sQ alias safely onto the trailing max(K1*K2, N1*N2) bank.
    T* sP = sT + N1 * K2;
    T* sQ = sP;
#pragma unroll 1
    for (int i = threadIdx.x; i < N1 * K1; i += LRX_THREADS) s1[i] = A1[i];
#pragma unroll 1
    for (int i = threadIdx.x; i < N2 * K2; i += LRX_THREADS) s2[i] = A2[i];
    auto a1 = cublasdx::make_tensor(s1, G1::get_layout_smem_a());
    auto b1 = cublasdx::make_tensor(sP, G1::get_layout_smem_b());
    auto c1 = cublasdx::make_tensor(sT, G1::get_layout_smem_c());
    auto a2 = cublasdx::make_tensor(sT, G2::get_layout_smem_a());
    auto b2 = cublasdx::make_tensor(s2, G2::get_layout_smem_b());
    auto c2 = cublasdx::make_tensor(sQ, G2::get_layout_smem_c());
    for (long long p = blockIdx.x; p < n_planes; p += gridDim.x) {
        const T* src = X + p * (K1 * K2);
#if LRX_HAS_PRE_K
        const PairPlanePhase pp = lrx_pair_plane_phase(
            p, pre_k, pre_stride, d_axes, i0_ext, inv0, inv1, inv2, p0, p1, p2);
#endif
        __syncthreads();
#if LRX_HAS_PRE_K
#pragma unroll 1
        for (int i = threadIdx.x; i < K1 * K2; i += LRX_THREADS) {
            sP[i] = lrx_pair_pre_phase(src[i], i / K2, i % K2, pp);
        }
#else
#pragma unroll 1
        for (int i = threadIdx.x; i < K1 * K2; i += LRX_THREADS) sP[i] = src[i];
#endif
        __syncthreads();
        G1().execute(alpha, a1, b1, zero, c1);
        __syncthreads();
        G2().execute(one, a2, b2, zero, c2);
        __syncthreads();
        T* dst = Y + p * (N1 * N2);
#pragma unroll 1
        for (int i = threadIdx.x; i < N1 * N2; i += LRX_THREADS) dst[i] = sQ[i];
    }
}
)__lrx__";

struct PairKernel {
    CUfunction fn = nullptr;
    int threads = 0, smem = 0, grid = 0;
};

struct PreparedPair {
    rtc::Program prog;
    std::string dir, path, key_hex;
    PairKernel k;
    int cc_major = 0, cc_minor = 0, optin = 0;
    ffi::ErrorCode err_code = ffi::ErrorCode::kInternal;
    std::string err_why;
};

// Pure-CPU planning shared by pair_kernel() and background pre-warming (no CUDA context/module load).
static bool prepare_pair_program(int dev, int64_t n1, int64_t k1, int64_t n2, int64_t k2,
                                 const std::string& root, const std::string& cubin_dir,
                                 bool has_pre_k, PreparedPair* out) {
    auto fail_prep = [&](std::string msg, ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
        out->err_code = code;
        out->err_why = std::move(msg);
        return false;
    };
    int cc_major = 0, cc_minor = 0, sms = 0, smem_sm = 0, optin = 0, max_thr_sm = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_thr_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev) != cudaSuccess)
        return fail_prep("pair: cudaDeviceGetAttribute");
    if (!fpc::pair_fits_smem(n1, k1, n2, k2, optin))
        return fail_prep("pair: shape exceeds opt-in shared memory");
    std::string why;
    const std::string cuda_inc = rtc::toolkit_include(&why);
    if (cuda_inc.empty()) return fail_prep("pair: CUDA toolkit headers for NVRTC: " + why);
    if (!rtc::exists(root + "/include/cublasdx.hpp"))
        return fail_prep("GATE mathdx-headers: got no cublasdx.hpp under " + root +
                             "/include; want the nvidia-mathdx wheel (the fused supported pair is built "
                             "from its cuBLASDx headers); fix: pip install nvidia-mathdx",
                         ffi::ErrorCode::kFailedPrecondition);
    PairKernel k;
    k.smem = int(fpc::pair_smem(n1, k1, n2, k2));
    const int64_t tile_min = std::min(n1 * k2, n1 * n2);
    k.threads = tile_min < 128 ? 32 : 128;
    const int per_sm = std::max(1, std::min(smem_sm / (k.smem + 1024), max_thr_sm / k.threads));
    k.grid = sms * per_sm;
    rtc::Program& prog = out->prog;
    prog.src = kPairSrc;
    prog.name = "lrx_plan_pair.cu";
    // Guard suppresses CCCL 3 / CUTLASS 3.9 tuple_size redeclaration conflict under NVRTC.
    prog.defs = {"--std=c++17", "--device-as-default-execution-space", "-diag-suppress=1215",
                 "-D_CUDA_STD___TUPLE_STRUCTURED_BINDINGS_H",
                 "--gpu-architecture=sm_" + std::to_string(cc_major) + std::to_string(cc_minor),
                 "-DLRX_N1=" + std::to_string(n1), "-DLRX_K1=" + std::to_string(k1),
                 "-DLRX_N2=" + std::to_string(n2), "-DLRX_K2=" + std::to_string(k2),
                 "-DLRX_HAS_PRE_K=" + std::to_string(has_pre_k ? 1 : 0),
                 "-DLRX_THREADS=" + std::to_string(k.threads),
                 "-DLRX_SM=" + std::to_string(cc_major * 100 + cc_minor * 10)};
    rtc::mathdx_toolchain(root, cuda_inc, "cublasdx", &prog);
    prog.kernel = "lrx_plan_pair";
    std::string missing;
    out->key_hex = rtc::hex16(rtc::key(prog, &missing));
    out->dir = missing.empty() ? cubin_dir : std::string();
    out->path.clear();
    if (!out->dir.empty()) {
        std::ostringstream name;
        name << out->dir << "/plan_pair_" << n1 << "x" << k1 << "_" << n2 << "x" << k2;
        if (has_pre_k) name << "_pk";
        name << "_sm" << cc_major << cc_minor << "_" << out->key_hex << ".cubin";
        out->path = name.str();
    }
    out->k = k;
    out->cc_major = cc_major;
    out->cc_minor = cc_minor;
    out->optin = optin;
    return true;
}

static ffi::Error pair_kernel(int dev, int64_t n1, int64_t k1, int64_t n2, int64_t k2,
                              const std::string& root, const std::string& cubin_dir,
                              bool has_pre_k, PairKernel* out) {
    static std::mutex pair_mu;
    static std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, bool>, PairKernel> built;
    const auto key = std::make_tuple(dev, n1, k1, n2, k2, has_pre_k);
    {
        std::lock_guard<std::mutex> lk(pair_mu);
        if (auto it = built.find(key); it != built.end()) { *out = it->second; return ffi::Error::Success(); }
    }
    const rtc::DriverApi& api = rtc::driver_api();
    if (!api.ok) return err("pair: driver API: " + api.err);
    PreparedPair prep;
    if (!prepare_pair_program(dev, n1, k1, n2, k2, root, cubin_dir, has_pre_k, &prep))
        return ffi::Error(prep.err_code, "lorrax_fourier_plan: " + prep.err_why);
    PairKernel k = prep.k;
    rtc::Image img;
    std::string where, e;
    if (!rtc::build(prep.prog, prep.dir, prep.path, prep.key_hex, &img, &where, &e))
        return err("pair: " + where + ": " + e);
    k.fn = img.fn;
    int stat_smem = 0;
    if (api.FuncGetAttribute != nullptr) {
        const CUresult gr = api.FuncGetAttribute(&stat_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, k.fn);
        if (gr != CUDA_SUCCESS) return err("pair: cuFuncGetAttribute: " + rtc::err_string(gr));
        if (static_cast<int64_t>(stat_smem) + k.smem > prep.optin) {
            std::ostringstream os;
            os << "pair: total shared memory " << stat_smem << " (static) + " << k.smem
               << " (dynamic) = " << (static_cast<int64_t>(stat_smem) + k.smem)
               << " B exceeds opt-in limit " << prep.optin << " B";
            return err(os.str());
        }
    }
    if (static_cast<int64_t>(stat_smem) + k.smem > 49152) {
        const CUresult cr = api.FuncSetAttribute(k.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, k.smem);
        if (cr != CUDA_SUCCESS) return err("pair: cuFuncSetAttribute: " + rtc::err_string(cr));
    }
    if (mklpin::announce_here())
        std::fprintf(stderr, "[fourier_plan] fused pair (%lld,%lld)x(%lld,%lld)%s sm_%d%d: %s in %.1f ms (%s)\n",
                     (long long)n1, (long long)k1, (long long)n2, (long long)k2,
                     has_pre_k ? " [pre_k]" : "", prep.cc_major, prep.cc_minor,
                     img.from_disk ? "disk-cache hit" : "NVRTC built", img.ms,
                     prep.path.empty() ? "not cached" : (img.from_disk || img.stored ? prep.path.c_str() : "store FAILED"));
    {
        std::lock_guard<std::mutex> lk(pair_mu);
        auto it = built.emplace(key, k).first;
        *out = it->second;
    }
    return ffi::Error::Success();
}

static ffi::Error build_plan(Plan& p, int dev, int64_t batch, const fpc::PlanAttrs& a, int sign,
                             const std::string& mathdx_root, const std::string& cubin_dir,
                             bool has_pre_k, cudaStream_t stream) {
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
        return err("cudaDeviceGetAttribute(max opt-in shared memory)");
    fpc::PlanSchedule sched;
    std::string bad_err;
    if (!fpc::build_schedule(a, batch, mathdx_root.empty() ? 0 : optin, "cuFFT", &sched, &bad_err))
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

    for (size_t si = 0; si < sched.steps.size(); ++si) {
        const fpc::SchedStep& ss = sched.steps[si];
        Step st;
        st.sr = ss.sr;
        st.dst_slot = ss.dst_slot;
        st.in_place = ss.in_place;
        for (int b = 0; b < d; ++b) { st.in_ext[b] = ss.in_ext[b]; st.out_ext[b] = ss.out_ext[b]; }
        if (ss.kind == fpc::SchedStep::kPair) {
            st.kind = Step::kPair;
            const bool step_pre_k = (si == 0 && has_pre_k);
            PairKernel k;
            if (auto e = pair_kernel(dev, ss.out_ext[d - 2], ss.in_ext[d - 2],
                                     ss.out_ext[d - 1], ss.in_ext[d - 1], mathdx_root, cubin_dir,
                                     step_pre_k, &k);
                e.failure())
                return e;
            st.fn = k.fn; st.threads = k.threads; st.smem = k.smem; st.grid = k.grid;
            st.has_pre_k = step_pre_k;
            for (int ax : {d - 2, d - 1}) {
                auto h = fourier_plan_common::fourier_matrix<cuDoubleComplex>(
                    a.n[ax], a.out_idx.ptr + sched.ooff[ax], a.kout[ax],
                    a.in_idx.ptr + sched.ioff[ax], a.kin[ax], sign, a.scale[ax]);
                if (auto e = upload(p, h, ax == d - 2 ? &st.mat : &st.mat2, stream); e.failure()) return e;
            }
        } else if (ss.kind == fpc::SchedStep::kGemm) {
            st.kind = Step::kGemm;
            st.axis = ss.axis;
            auto h = fourier_plan_common::fourier_matrix<cuDoubleComplex>(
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
                cufftHandle h;
                if (cufftCreate(&h) != CUFFT_SUCCESS) return err("cufftCreate");
                if (cufftSetAutoAllocation(h, 0) != CUFFT_SUCCESS) {
                    cufftDestroy(h);
                    return err("cufftSetAutoAllocation");
                }
                int nn[3] = {g.nn[0], g.nn[1], g.nn[2]};
                size_t work = 0;
                const cufftResult r = cufftMakePlanMany(
                    h, g.rank, nn, nn, g.stride, g.dist, nn, g.stride, g.dist, CUFFT_Z2Z, g.howmany, &work);
                if (r != CUFFT_SUCCESS) {
                    cufftDestroy(h);
                    return err("cufftMakePlanMany failed (" + std::to_string(int(r)) + ")");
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
    if (cudaEventCreateWithFlags(&p.last_use_ev, cudaEventDisableTiming) != cudaSuccess)
        return err("cudaEventCreateWithFlags(last_use)");
    if (!p.host_staging.empty()) {
        if (cudaEventCreateWithFlags(&p.upload_ev, cudaEventDisableTiming) != cudaSuccess)
            return err("cudaEventCreateWithFlags(upload)");
        if (cudaEventRecord(p.upload_ev, stream) != cudaSuccess)
            return err("cudaEventRecord(upload)");
        p.upload_stream = stream;
        p.has_upload_ev = true;
        p.upload_done = false;
    }
    return ffi::Error::Success();
}

static bool step0_is_pair(int dev, const fpc::PlanAttrs& a, std::string_view mathdx_root) {
    const int d = int(a.n.len);
    if (mathdx_root.empty() || d != 2 || a.order.len < 2) return false;
    const int64_t a0 = a.order[0], a1 = a.order[1];
    if (a0 < 0 || a1 < 0 || a0 + a1 != 2 * d - 3 || std::min(a0, a1) != d - 2) return false;
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
        return false;
    return fpc::pair_fits_smem(a.kout[d - 2], a.kin[d - 2], a.kout[d - 1], a.kin[d - 1], optin);
}

struct DeviceCublasHandle {
    cublasHandle_t h = nullptr;
    std::mutex m;
};

// One mutex-protected cuBLAS handle per device (no thread_local leaks across
// XLA worker threads; workspace is bound per call from XLA's ScratchAllocator).
static constexpr size_t kCublasWorkspaceBytes = size_t(32) << 20;

static ffi::Error device_cublas_handle(int dev, DeviceCublasHandle** out) {
    static std::mutex mu;
    static std::map<int, std::unique_ptr<DeviceCublasHandle>> handles;
    std::lock_guard<std::mutex> lk(mu);
    auto& slot = handles[dev];
    if (!slot) {
        auto dh = std::make_unique<DeviceCublasHandle>();
        if (cublasCreate(&dh->h) != CUBLAS_STATUS_SUCCESS) return err("cublasCreate");
        if (cublasSetWorkspace(dh->h, nullptr, 0) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(dh->h);
            return err("cublasSetWorkspace (initialize)");
        }
        slot = std::move(dh);
    }
    *out = slot.get();
    return ffi::Error::Success();
}

static ffi::Error run_impl(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x,
                           const fpc::PhaseArgs& ph, ffi::Result<ffi::AnyBuffer> y,
                           const fpc::PlanAttrs& a, int64_t sign,
                           std::string_view mathdx_root, std::string_view cubin_dir) {
    if (x.element_type() != ffi::DataType::C128 || y->element_type() != ffi::DataType::C128)
        return bad("complex128 only");
    const int d = int(a.n.len);
    auto xd = x.dimensions();
    auto yd = y->dimensions();
    if (d < 1 || d > 3 || int(xd.size()) < d || yd.size() != xd.size())
        return bad("1 to 3 trailing transform axes and matching x/y rank");
    int64_t batch = 1;
    for (size_t i = 0; i + d < xd.size(); ++i) {
        if (yd[i] != xd[i]) return bad("x and y leading batch dimensions differ");
        batch *= xd[i];
    }
    std::string attr_err;
    if (!fpc::validate_plan_attrs(a, batch, &attr_err)) return bad(attr_err);
    for (int ax = 0; ax < d; ++ax) {
        if (xd[xd.size() - d + ax] != a.kin[ax]) return bad("x extent does not match kin");
        if (yd[yd.size() - d + ax] != a.kout[ax]) return bad("y extent does not match kout");
    }
    if (batch == 0) return ffi::Error::Success();

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return err("cudaGetDevice");
    const bool want_pair_pre_k = (ph.pre_k != nullptr && step0_is_pair(dev, a, mathdx_root));
    std::string key_extra0(mathdx_root);
    if (want_pair_pre_k) key_extra0 += "#pk";
    const uint64_t hash = fpc::plan_hash(dev, batch, a, sign, key_extra0, cubin_dir);
    std::shared_ptr<Plan> p;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_plans.find(hash);
        if (it != g_plans.end()) {
            for (auto& entry : it->second) {
                if (entry.meta.matches(dev, batch, a, sign, key_extra0, cubin_dir)) {
                    entry.lru_tick = ++g_lru_tick;
                    p = entry.plan;
                    break;
                }
            }
        }
    }
    if (!p) {
        // Release g_mu across build_plan (which may invoke an 8-13s cold NVRTC compile).
        auto np = std::make_shared<Plan>();
        if (auto e = build_plan(*np, dev, batch, a, int(sign),
                                std::string(mathdx_root), std::string(cubin_dir),
                                want_pair_pre_k, stream);
            e.failure()) {
            if (!np->owned.empty() || !np->host_staging.empty()) (void)cudaStreamSynchronize(stream);
            free_plan(*np);
            return e;
        }
        std::vector<std::shared_ptr<Plan>> to_free;
        {
            std::lock_guard<std::mutex> lock(g_mu);
            auto& bucket = g_plans[hash];
            for (auto& entry : bucket) {
                if (entry.meta.matches(dev, batch, a, sign, key_extra0, cubin_dir)) {
                    entry.lru_tick = ++g_lru_tick;
                    p = entry.plan;
                    break;
                }
            }
            if (!p) {
                p = np;
                bucket.push_back(PlanEntry{fpc::PlanKey::from(dev, batch, a, sign, key_extra0, cubin_dir),
                                           std::move(np), ++g_lru_tick});
                ++g_plan_count;
                evict_lru_locked(&to_free);
            } else {
                to_free.push_back(std::move(np));
            }
        }
        for (auto& ev : to_free) free_plan(*ev);
    }
    {
        std::lock_guard<std::mutex> elk(p->exec_mu);
        if (!p->upload_done && p->has_upload_ev) {
            const cudaError_t qst = cudaEventQuery(p->upload_ev);
            if (qst == cudaSuccess) {
                p->upload_done = true;
                p->host_staging.clear();
            } else if (qst == cudaErrorNotReady) {
                if (stream != p->upload_stream &&
                    cudaStreamWaitEvent(stream, p->upload_ev, 0) != cudaSuccess)
                    return err("cudaStreamWaitEvent(upload)");
            } else {
                return err(std::string("cudaEventQuery(upload): ") + cudaGetErrorString(qst));
            }
        }
    }

    bool any_gemm = false;
    for (const Step& st : p->steps) any_gemm |= (st.kind == Step::kGemm);

    void* work = nullptr;
    const size_t work_bytes = std::max(p->max_work, any_gemm ? kCublasWorkspaceBytes : size_t(0));
    if (work_bytes > 0) {
        auto w = scratch.Allocate(work_bytes);
        if (!w.has_value()) return err("scratch allocation (cuFFT/cuBLAS work area)");
        work = *w;
    }
    void* buf[2] = {nullptr, nullptr};
    for (size_t k = 0; k < 2; ++k) {
        if (p->buf_elems[k] > 0) {
            const size_t bytes = size_t(p->buf_elems[k]) * sizeof(cuDoubleComplex);
            auto s = scratch.Allocate(bytes);
            if (!s.has_value()) return err("scratch allocation");
            buf[k] = *s;
        }
    }

    DeviceCublasHandle* dh = nullptr;
    std::unique_lock<std::mutex> blas_lk;
    cublasHandle_t hb = nullptr;
    if (any_gemm) {
        if (auto e = device_cublas_handle(dev, &dh); e.failure()) return e;
        blas_lk = std::unique_lock<std::mutex>(dh->m);
        hb = dh->h;
        if (cublasSetStream(hb, stream) != CUBLAS_STATUS_SUCCESS) return err("cublasSetStream");
        if (cublasSetWorkspace(hb, work, work_bytes) != CUBLAS_STATUS_SUCCESS)
            return err("cublasSetWorkspace");
    }

    const bool fuse_pre = (ph.pre_k != nullptr && !p->steps.empty() &&
                           (p->steps[0].kind == Step::kRemap ||
                            (p->steps[0].kind == Step::kPair && p->steps[0].has_pre_k)));
    const bool pre_before_fft = (ph.pre_k != nullptr && !fuse_pre && !p->steps.empty() &&
                                 p->steps[0].kind == Step::kFft);
    const bool fuse_post = (ph.post_k != nullptr && !p->steps.empty() &&
                            p->steps.back().kind == Step::kRemap &&
                            !(fuse_pre && p->steps.size() == 1));

    auto execute = [&]() -> ffi::Error {
        const void* src = x.untyped_data();
        if (ph.pre_k != nullptr && !fuse_pre && !pre_before_fft && !p->steps.empty()) {
            const size_t in_bytes = size_t(batch) * size_t(prod(p->kin, d)) * sizeof(cuDoubleComplex);
            auto sp = scratch.Allocate(in_bytes);
            if (!sp.has_value()) return err("scratch allocation (pre-phase)");
            launch_remap_phase(src, *sp, fpc::make_id_remap(d, batch, p->kin), 1.0, 0.0,
                               ph.pre_k, ph.pre_stride, p->inv_n[0], p->inv_n[1], p->inv_n[2],
                               p->in_pos[0], p->in_pos[1], p->in_pos[2], stream);
            if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch (pre-phase)");
            src = *sp;
        }

        for (size_t i = 0; i < p->steps.size(); ++i) {
            Step& st = p->steps[i];
            const bool last = (i + 1 == p->steps.size());
            void* dst = (st.dst_slot < 0) ? y->untyped_data() : buf[st.dst_slot];
            if (st.kind == Step::kGemm) {
                const fpc::GemmDims g = fpc::gemm_dims(d, batch, st.in_ext, st.out_ext, st.axis);
                if (!fits_int({g.L, g.R, g.K, g.Np})) {
                    std::ostringstream os;
                    os << "GATE fourier-plan-int32: the GEMM on axis " << st.axis << " has (L, K, N', R) = ("
                       << g.L << ", " << g.K << ", " << g.Np << ", " << g.R
                       << "); want each <= 2^31-1 (cuBLAS sizes are int); fix: split the batch";
                    return bad(os.str());
                }
                const cuDoubleComplex alpha = make_cuDoubleComplex(st.sr, st.si);
                const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
                const auto* X = static_cast<const cuDoubleComplex*>(src);
                auto* Y = static_cast<cuDoubleComplex*>(dst);
                cublasStatus_t s = (g.R == 1)
                    ? cublasZgemm(hb, CUBLAS_OP_T, CUBLAS_OP_N, int(g.Np), int(g.L), int(g.K),
                                  &alpha, st.mat, int(g.K), X, int(g.K), &beta, Y, int(g.Np))
                    : cublasZgemmStridedBatched(hb, CUBLAS_OP_N, CUBLAS_OP_N, int(g.R), int(g.Np), int(g.K),
                                                &alpha, X, int(g.R), g.K * g.R, st.mat, int(g.K), 0,
                                                &beta, Y, int(g.R), g.Np * g.R, int(g.L));
                if (s != CUBLAS_STATUS_SUCCESS)
                    return err("cuBLAS failed (" + std::to_string(int(s)) + ") on axis " + std::to_string(st.axis));
            } else if (st.kind == Step::kPair) {
                long long planes = batch;
                for (int b = 0; b < d - 2; ++b) planes *= st.in_ext[b];
                const void* X = src;
                void* Y = dst;
                double ar = st.sr, ai = st.si;
                const unsigned grid = unsigned(std::min<long long>(planes, st.grid));
                CUresult cr = CUDA_SUCCESS;
                if (st.has_pre_k) {
                    const double* pre_k_ptr = (i == 0 && fuse_pre) ? ph.pre_k : nullptr;
                    long long pre_stride = (i == 0 && fuse_pre) ? ph.pre_stride : 1LL;
                    int d_axes = d;
                    long long i0_ext = (d == 3) ? st.in_ext[0] : 1LL;
                    double inv0 = (d == 3) ? p->inv_n[0] : 1.0;
                    double inv1 = (d == 3) ? p->inv_n[1] : p->inv_n[0];
                    double inv2 = (d == 3) ? p->inv_n[2] : p->inv_n[1];
                    const int32_t* p0 = (d == 3) ? p->in_pos[0] : nullptr;
                    const int32_t* p1 = (d == 3) ? p->in_pos[1] : p->in_pos[0];
                    const int32_t* p2 = (d == 3) ? p->in_pos[2] : p->in_pos[1];
                    void* args[] = {&X, &Y, &st.mat, &st.mat2, &planes, &ar, &ai,
                                    &pre_k_ptr, &pre_stride, &d_axes, &i0_ext,
                                    &inv0, &inv1, &inv2, &p0, &p1, &p2};
                    cr = rtc::driver_api().LaunchKernel(
                        st.fn, grid, 1, 1, unsigned(st.threads), 1, 1, unsigned(st.smem),
                        reinterpret_cast<CUstream>(stream), args, nullptr);
                } else {
                    void* args[] = {&X, &Y, &st.mat, &st.mat2, &planes, &ar, &ai};
                    cr = rtc::driver_api().LaunchKernel(
                        st.fn, grid, 1, 1, unsigned(st.threads), 1, 1, unsigned(st.smem),
                        reinterpret_cast<CUstream>(stream), args, nullptr);
                }
                if (cr != CUDA_SUCCESS) return err("pair launch: " + rtc::err_string(cr));
            } else if (st.kind == Step::kRemap) {
                if (i == 0 && fuse_pre) {
                    double inv_p[3] = {1.0, 1.0, 1.0};
                    const int32_t* pm[3] = {nullptr, nullptr, nullptr};
                    for (int ax = 0; ax < d; ++ax) {
                        const int lax = st.remap.k_ax[ax];
                        inv_p[ax] = p->inv_n[lax];
                        pm[ax] = st.remap.map[ax] ? nullptr : p->in_pos[lax];
                    }
                    launch_remap_phase(src, dst, st.remap, st.sr, st.si, ph.pre_k, ph.pre_stride,
                                       inv_p[0], inv_p[1], inv_p[2], pm[0], pm[1], pm[2], stream);
                } else if (last && fuse_post) {
                    launch_remap_phase(src, dst, st.remap, st.sr, st.si, ph.post_k, ph.post_stride,
                                       p->inv_n[0], p->inv_n[1], p->inv_n[2],
                                       p->out_pos[0], p->out_pos[1], p->out_pos[2], stream);
                } else {
                    launch_remap(src, dst, st.remap, st.sr, st.si, stream);
                }
            } else {
                if (i == 0 && pre_before_fft) {
                    launch_remap_phase(src, dst, fpc::make_id_remap(d, batch, p->kin), 1.0, 0.0,
                                       ph.pre_k, ph.pre_stride, p->inv_n[0], p->inv_n[1], p->inv_n[2],
                                       p->in_pos[0], p->in_pos[1], p->in_pos[2], stream);
                    if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch (pre-phase)");
                    src = dst;
                }
                if (st.fft == 0) {
                    if (src != dst &&
                        cudaMemcpyAsync(dst, src, size_t(batch) * prod(st.in_ext, d) * sizeof(cuDoubleComplex),
                                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                        return err("cudaMemcpyAsync");
                } else {
                    const auto dir = p->sign < 0 ? CUFFT_FORWARD : CUFFT_INVERSE;
                    if (cufftSetStream(st.fft, stream) != CUFFT_SUCCESS) return err("cufftSetStream");
                    if (st.work > 0 && cufftSetWorkArea(st.fft, work) != CUFFT_SUCCESS) return err("cufftSetWorkArea");
                    auto* in = const_cast<cufftDoubleComplex*>(static_cast<const cufftDoubleComplex*>(src));
                    auto* out = static_cast<cufftDoubleComplex*>(dst);
                    for (int64_t l = 0; l < st.loops; ++l)
                        if (cufftExecZ2Z(st.fft, in + l * st.loop_stride, out + l * st.loop_stride, dir) != CUFFT_SUCCESS)
                            return err("cufftExecZ2Z");
                }
            }
            if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch");
            src = dst;
        }
        if (p->steps.empty()) {
            if (ph.pre_k != nullptr) {
                launch_remap_phase(x.untyped_data(), y->untyped_data(), fpc::make_id_remap(d, batch, p->kin),
                                   1.0, 0.0, ph.pre_k, ph.pre_stride, p->inv_n[0], p->inv_n[1], p->inv_n[2],
                                   p->in_pos[0], p->in_pos[1], p->in_pos[2], stream);
                if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch (pre-phase)");
            } else if (cudaMemcpyAsync(y->untyped_data(), x.untyped_data(),
                                       size_t(batch) * prod(a.kin.ptr, d) * sizeof(cuDoubleComplex),
                                       cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return err("cudaMemcpyAsync");
            }
        }
        if (ph.post_k != nullptr && !fuse_post) {
            launch_remap_phase(y->untyped_data(), y->untyped_data(), fpc::make_id_remap(d, batch, p->kout),
                               1.0, 0.0, ph.post_k, ph.post_stride, p->inv_n[0], p->inv_n[1], p->inv_n[2],
                               p->out_pos[0], p->out_pos[1], p->out_pos[2], stream);
            if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch (post-phase)");
        }
        return ffi::Error::Success();
    };
    ffi::Error result = ffi::Error::Success();
    {
        // Serialize plan execution (cuFFT handle stream/work-area binding) and
        // order cross-stream reuse BEFORE launching kernels on `stream`.
        std::lock_guard<std::mutex> elk(p->exec_mu);
        if (p->last_use_ev != nullptr && p->has_last_use && p->last_use_stream != stream) {
            if (cudaStreamWaitEvent(stream, p->last_use_ev, 0) != cudaSuccess)
                result = err("cudaStreamWaitEvent(last_use)");
        }
        if (result.success()) result = execute();
        if (p->last_use_ev != nullptr) {
            if (cudaEventRecord(p->last_use_ev, stream) == cudaSuccess) {
                p->has_last_use = true;
                p->last_use_stream = stream;
            }
        }
    }
    if (any_gemm) {
        const cublasStatus_t detach_st = cublasSetWorkspace(hb, nullptr, 0);
        if (result.failure()) return result;
        if (detach_st != CUBLAS_STATUS_SUCCESS) return err("cublasSetWorkspace (detach)");
    }
    return result;
}

static ffi::Error run(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x,
                      ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> y, ffi::Span<const int64_t> n,
                      ffi::Span<const int64_t> kin, ffi::Span<const int64_t> kout,
                      ffi::Span<const int64_t> in_idx, ffi::Span<const int64_t> out_idx,
                      ffi::Span<const int64_t> sup_in, ffi::Span<const int64_t> sup_out,
                      ffi::Span<const int64_t> gemm, ffi::Span<const double> scale,
                      ffi::Span<const int64_t> order, int64_t sign, std::string_view mathdx_root,
                      std::string_view cubin_dir) {
    const int d = int(n.size());
    auto xd = x.dimensions();
    if (d < 1 || d > 3 || int(xd.size()) < d) return bad("1 to 3 trailing transform axes");
    int64_t batch = 1;
    for (size_t i = 0; i + d < xd.size(); ++i) batch *= xd[i];
    fpc::PhaseArgs ph;
    ffi::Error parse_err = ffi::Error::Success();
    if (!fpc::parse_phase_args<ffi::AnyBuffer>(
            rest, ffi::DataType::F64, d, batch, &ph,
            [&](ffi::Error e) { parse_err = std::move(e); },
            [&](const char* msg) { parse_err = bad(msg); }))
        return parse_err;
    return run_impl(stream, std::move(scratch), x, ph, y,
                    make_attrs(n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, scale, order),
                    sign, mathdx_root, cubin_dir);
}

static ffi::Error run_no_pair(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x,
                              ffi::Result<ffi::AnyBuffer> y, ffi::Span<const int64_t> n,
                              ffi::Span<const int64_t> kin, ffi::Span<const int64_t> kout,
                              ffi::Span<const int64_t> in_idx, ffi::Span<const int64_t> out_idx,
                              ffi::Span<const int64_t> sup_in, ffi::Span<const int64_t> sup_out,
                              ffi::Span<const int64_t> gemm, ffi::Span<const double> scale,
                              ffi::Span<const int64_t> order, int64_t sign) {
    return run_impl(stream, std::move(scratch), x, fpc::PhaseArgs{}, y,
                    make_attrs(n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, scale, order),
                    sign, "", "");
}

}  // namespace lorrax_ffi::fourier_plan

extern "C" void lrx_fourier_plan_prewarm_pair_ex(int dev, int64_t n1, int64_t k1, int64_t n2, int64_t k2,
                                                 const char* mathdx_root, const char* cubin_dir,
                                                 int has_pre_k) {
    if (!mathdx_root || !cubin_dir || !*mathdx_root || !*cubin_dir) return;
    if (n1 <= 0 || k1 <= 0 || n2 <= 0 || k2 <= 0) return;
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return;
    if (lorrax_ffi::fourier_plan_common::pair_smem(n1, k1, n2, k2) > optin) return;
    lorrax_ffi::fourier_plan::PreparedPair prep;
    if (!lorrax_ffi::fourier_plan::prepare_pair_program(dev, n1, k1, n2, k2, mathdx_root, cubin_dir,
                                                        has_pre_k != 0, &prep))
        return;
    if (!prep.path.empty() && !lorrax_ffi::rtc::exists(prep.path))
        lorrax_ffi::rtc::prewarm_enqueue(
            lorrax_ffi::rtc::PrewarmTask{std::move(prep.prog), std::move(prep.dir),
                                         std::move(prep.path), std::move(prep.key_hex)},
            /*urgent=*/true);
}

extern "C" void lrx_fourier_plan_prewarm_pair(int dev, int64_t n1, int64_t k1, int64_t n2, int64_t k2,
                                              const char* mathdx_root, const char* cubin_dir) {
    lrx_fourier_plan_prewarm_pair_ex(dev, n1, k1, n2, k2, mathdx_root, cubin_dir, /*has_pre_k=*/0);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LorraxFourierPlanCudaFfi, lorrax_ffi::fourier_plan::run_no_pair,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .Ret<xla::ffi::AnyBuffer>()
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
        .Attr<int64_t>("sign"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LorraxFourierPlanMathdxCudaFfi, lorrax_ffi::fourier_plan::run,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()
        .RemainingArgs()
        .Ret<xla::ffi::AnyBuffer>()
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
        .Attr<std::string_view>("mathdx_root")
        .Attr<std::string_view>("cubin_dir"));
