// lorrax_fourier_plan_mathdx: one local separable DFT with per-axis supports,
// as ONE custom call (the CUDA leg of common.fourier_plan.LocalFourierPlan).
// `lorrax_fourier_plan` is the same handler without the fused pair's build
// attributes, kept for older source trees (they never build a pair).
//
//   y = R_out · F_{sign} · E_in · x   over the d ≤ 3 trailing axes of x,
//
// row-major in and out: x (B…, K_0, …, K_{d-1}) → y (B…, K'_0, …, K'_{d-1}).
// Each axis is a GEMM with a Fourier matrix stored in the plan (built once per
// device and plan key, in float64 with exact integer phase reduction) or part
// of one cuFFT group.  The Python entry point chooses the backend per axis and the
// stage order; this handler executes it:
//
//   * GEMM axis a, current shape (L, K, R): R = 1 is one cublasZgemm (op T on
//     the matrix); otherwise one cublasZgemmStridedBatched over L with the
//     matrix's stride 0.  No transposes, the output stays row-major.
//   * FFT group: one remap pass that zero-fills and gathers the embedded axes
//     (never a separate zero pass), one cuFFT Z2Z plan per contiguous run of
//     FFT axes (a GEMM axis between two FFT axes splits the group; the
//     transform is separable, so the runs compose to the group's transform),
//     one remap pass for the restricted axes.  The FFT axes' scale rides the
//     first GEMM's alpha, else a remap pass, else a final scale remap.
//   * Fused pair: when the two trailing axes are GEMM axes that run one
//     after the other, one cuBLASDx kernel does both per plane,
//     Q (N1' × N2') = α · A1 (N1' × K1) · P (K1 × K2) · A2ᵀ (K2 × N2'), with
//     the plane, both matrices and the intermediate in shared memory: the
//     intermediate never reaches HBM and the GEMMs run on the tensor cores
//     at plane size (A100, Fe 25³ × 256, K = 13: 207 → 165 µs for the whole
//     sphere → box chain).  Chosen when the plan is built, from the shape and
//     the device's opt-in shared memory; a pair that does not fit runs as two
//     cuBLAS GEMMs.  The kernel is NVRTC-built per (N1', K1, N2', K2) from the
//     nvidia-mathdx wheel (`mathdx_root`, passed only on a wheel in
//     ffi.fft.PAIR_MATHDX_WHEELS, see pair_kernel) through common/rtc_build, disk cached under
//     `cubin_dir` by that service's key rule.
//
// Plans (device matrices, remap tables, cuFFT plans) are cached per
// (device, attributes, shape) for the process lifetime.  cuFFT's work areas
// are NOT owned by the plans: auto-allocation is off, and each call takes
// the largest work area from XLA's scratch allocator (inside the pool).
// Every cuFFT and cuBLAS size is checked against INT_MAX and refused by name.
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cufft.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <algorithm>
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

#include <cuda.h>

#include "xla/ffi/api/ffi.h"

#include "fourier_plan.h"
#include "../common/mkl_thread_pin.h"
#include "../common/rtc_build.h"

namespace lorrax_ffi::fourier_plan {

void launch_remap_phase(const void* in, void* out, const RemapShape& sh, double sr, double si,
                        const double* kvecs, int64_t k_stride,
                        double inv0, double inv1, double inv2,
                        const int32_t* pm0, const int32_t* pm1, const int32_t* pm2,
                        cudaStream_t stream);

namespace ffi = ::xla::ffi;

static ffi::Error err(const std::string& what) {
    return ffi::Error(ffi::ErrorCode::kInternal, "lorrax_fourier_plan: " + what);
}
static ffi::Error bad(const std::string& what) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "lorrax_fourier_plan: " + what);
}

// One executable step of a plan.
struct Step {
    enum Kind { kGemm, kRemap, kFft, kPair } kind;
    int axis = -1;                         // GEMM axis
    cuDoubleComplex* mat = nullptr;        // device (N' × K) row-major; pair: axis d-2's
    cuDoubleComplex* mat2 = nullptr;       // pair: axis d-1's (N2' × K2)
    CUfunction fn = nullptr;               // pair: the plane kernel
    int threads = 0, smem = 0, grid = 0;   // pair: its launch
    RemapShape remap{};                    // remap geometry (maps are device pointers)
    double sr = 1.0, si = 0.0;             // remap scale, or GEMM alpha
    cufftHandle fft = 0;                   // one contiguous FFT run: one handle, looped `loops` times (0 = box==1 copy)
    int64_t loops = 1, loop_stride = 0;
    size_t work = 0;                       // its cuFFT work area, bytes (from XLA scratch per call)
    int64_t in_ext[3]{}, out_ext[3]{};     // current extents before / after the step
};

struct Plan {
    int d = 0;
    int64_t batch = 1;
    int sign = -1;
    double inv_n[3] = {1.0, 1.0, 1.0};
    int64_t kin[3] = {1, 1, 1};
    int64_t kout[3] = {1, 1, 1};
    int32_t* in_pos[3] = {nullptr, nullptr, nullptr};
    int32_t* out_pos[3] = {nullptr, nullptr, nullptr};
    std::vector<Step> steps;
    int64_t max_elems = 0;                 // largest intermediate
    size_t max_work = 0;                   // largest cuFFT work area over the steps
    std::vector<void*> owned;              // device allocations
};

struct PlanMeta {
    int dev = 0;
    int64_t batch = 0, sign = 0;
    std::vector<int64_t> n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, order;
    std::vector<double> scale;
    std::string mathdx_root, cubin_dir;

    template <class T>
    static bool eq(const std::vector<T>& v, ffi::Span<const T> s) {
        return v.size() == s.size() && std::equal(v.begin(), v.end(), s.begin());
    }
    bool matches(int d, int64_t b, ffi::Span<const int64_t> n_, ffi::Span<const int64_t> kin_,
                 ffi::Span<const int64_t> kout_, ffi::Span<const int64_t> ii, ffi::Span<const int64_t> oi,
                 ffi::Span<const int64_t> si_, ffi::Span<const int64_t> so_, ffi::Span<const int64_t> g_,
                 ffi::Span<const double> sc_, ffi::Span<const int64_t> ord_, int64_t sgn,
                 std::string_view mr, std::string_view cd) const {
        return dev == d && batch == b && sign == sgn && mathdx_root == mr && cubin_dir == cd &&
               eq(n, n_) && eq(kin, kin_) && eq(kout, kout_) && eq(in_idx, ii) && eq(out_idx, oi) &&
               eq(sup_in, si_) && eq(sup_out, so_) && eq(gemm, g_) && eq(order, ord_) && eq(scale, sc_);
    }
};

struct PlanEntry {
    PlanMeta meta;
    std::unique_ptr<Plan> plan;
};

constexpr int64_t kIntMax = 2147483647LL;

// cuFFT's plan API and cuBLAS take int sizes: refuse, by name, anything past INT_MAX.
static bool fits_int(std::initializer_list<int64_t> v) {
    for (int64_t x : v) if (x < 0 || x > kIntMax) return false;
    return true;
}

constexpr double kPi = 3.14159265358979323846;

static std::mutex g_mu;
static std::unordered_map<uint64_t, std::vector<PlanEntry>> g_plans;

// A[j', j] = s·exp(sign·2πi·(o[j']·i[j] mod n)/n), row-major (n_out × n_in).
static std::vector<cuDoubleComplex> fourier_matrix(int64_t n, const int64_t* o, int64_t n_out,
                                                    const int64_t* in, int64_t n_in, int sign,
                                                    double s) {
    std::vector<cuDoubleComplex> a(size_t(n_out) * size_t(n_in));
    for (int64_t r = 0; r < n_out; ++r)
        for (int64_t c = 0; c < n_in; ++c) {
            int64_t m = ((o[r] % n) * (in[c] % n)) % n;
            if (2 * m > n) m -= n;
            const double ang = sign * 2.0 * kPi * double(m) / double(n);
            a[size_t(r) * n_in + c] = make_cuDoubleComplex(s * std::cos(ang), s * std::sin(ang));
        }
    return a;
}

template <class T>
static ffi::Error upload(Plan& p, const std::vector<T>& h, T** dptr) {
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, h.size() * sizeof(T)) != cudaSuccess) return err("cudaMalloc");
    if (cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
        return err("cudaMemcpy");
    p.owned.push_back(ptr);
    *dptr = static_cast<T*>(ptr);
    return ffi::Error::Success();
}

static int64_t prod(const int64_t* e, int d) {
    int64_t r = 1;
    for (int a = 0; a < d; ++a) r *= e[a];
    return r;
}

// ---- the fused supported pair ------------------------------------------------
// Kept 2026-09-25 (FP): real-space GW's sphere<->box transforms on Fe-class cubic boxes run
// at 0.64-0.82 of the cuBLAS chain (claim 2764), about 8-18% of that path's FFT time at Fe 8^3 (estimate).
// One block per plane (grid-stride): load P, T = α·A1·P, Q = T·A2ᵀ, store Q.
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

extern "C" __global__ void __launch_bounds__(LRX_THREADS)
lrx_plan_pair(const T* __restrict__ X, T* __restrict__ Y, const T* __restrict__ A1,
              const T* __restrict__ A2, long long n_planes, double ar, double ai) {
    extern __shared__ __align__(16) unsigned char smem[];
    T* s1 = reinterpret_cast<T*>(smem);
    T* s2 = s1 + N1 * K1;
    T* sT = s2 + N2 * K2;
    // sP is dead after G1().execute + __syncthreads() and sQ is dead before the next plane's
    // __syncthreads() + sP load, so sP and sQ alias safely onto the trailing max(K1*K2, N1*N2) bank.
    T* sP = sT + N1 * K2;
    T* sQ = sP;
    for (int i = threadIdx.x; i < N1 * K1; i += LRX_THREADS) s1[i] = A1[i];
    for (int i = threadIdx.x; i < N2 * K2; i += LRX_THREADS) s2[i] = A2[i];
    const T alpha{ar, ai}, one{1.0, 0.0}, zero{0.0, 0.0};
    auto a1 = cublasdx::make_tensor(s1, G1::get_layout_smem_a());
    auto b1 = cublasdx::make_tensor(sP, G1::get_layout_smem_b());
    auto c1 = cublasdx::make_tensor(sT, G1::get_layout_smem_c());
    auto a2 = cublasdx::make_tensor(sT, G2::get_layout_smem_a());
    auto b2 = cublasdx::make_tensor(s2, G2::get_layout_smem_b());
    auto c2 = cublasdx::make_tensor(sQ, G2::get_layout_smem_c());
    for (long long p = blockIdx.x; p < n_planes; p += gridDim.x) {
        const T* src = X + p * (K1 * K2);
        __syncthreads();
        for (int i = threadIdx.x; i < K1 * K2; i += LRX_THREADS) sP[i] = src[i];
        __syncthreads();
        G1().execute(alpha, a1, b1, zero, c1);
        __syncthreads();
        G2().execute(one, a2, b2, zero, c2);
        __syncthreads();
        T* dst = Y + p * (N1 * N2);
        for (int i = threadIdx.x; i < N1 * N2; i += LRX_THREADS) dst[i] = sQ[i];
    }
}
)__lrx__";

struct PairKernel {
    CUfunction fn = nullptr;
    int threads = 0, smem = 0, grid = 0;
};

// Shared memory of one pair block: A1, A2, T, and aliased P/Q (complex128).
static int64_t pair_smem(int64_t n1, int64_t k1, int64_t n2, int64_t k2) {
    return 16 * (n1 * k1 + n2 * k2 + n1 * k2 + std::max(k1 * k2, n1 * n2));
}

// Build (or reuse) the pair kernel for (N1', K1, N2', K2) on the current device.
static ffi::Error pair_kernel(int dev, int64_t n1, int64_t k1, int64_t n2, int64_t k2,
                              const std::string& root, const std::string& cubin_dir, PairKernel* out) {
    static std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t>, PairKernel> built;
    const auto key = std::make_tuple(dev, n1, k1, n2, k2);
    if (auto it = built.find(key); it != built.end()) { *out = it->second; return ffi::Error::Success(); }
    const rtc::DriverApi& api = rtc::driver_api();
    if (!api.ok) return err("pair: driver API: " + api.err);
    int cc_major = 0, cc_minor = 0, sms = 0, smem_sm = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess)
        return err("pair: cudaDeviceGetAttribute");
    std::string why;
    const std::string cuda_inc = rtc::toolkit_include(&why);
    if (cuda_inc.empty()) return err("pair: CUDA toolkit headers for NVRTC: " + why);
    if (!rtc::exists(root + "/include/cublasdx.hpp"))
        return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                          "lorrax_fourier_plan: GATE mathdx-headers: got no cublasdx.hpp under " + root +
                              "/include; want the nvidia-mathdx wheel (the fused supported pair is built "
                              "from its cuBLASDx headers); fix: pip install nvidia-mathdx");
    PairKernel k;
    k.smem = int(pair_smem(n1, k1, n2, k2));
    // A warp when the smaller GEMM output has < 128 elements (16³ box → sphere, (8,16)x(8,16):
    // 20 µs at 32 threads against 82 µs at 128), else 128 (best or within 5% from 12 to 48).
    k.threads = std::min(n1 * k2, n1 * n2) < 128 ? 32 : 128;
    const int per_sm = std::max(1, std::min(smem_sm / (k.smem + 1024), 2048 / k.threads));
    k.grid = sms * per_sm;
    rtc::Program prog;
    prog.src = kPairSrc;
    prog.name = "lrx_plan_pair.cu";
    // The nvidia-mathdx 25.6 wheel's CUTLASS 3.9 declares std::tuple_size/tuple_element
    // variadic under NVRTC, and CCCL 3 (CUDA 13) declares them with one parameter in
    // cuda/std/__tuple_dir/structured_bindings.h: NVRTC refuses the pair.  Its include guard
    // is defined, so CCCL's declarations (structured bindings of cuda::std types, unused
    // here) drop out and CUTLASS's stand.  The wheel version is checked where a plan builds
    // the pair (ffi.fft.pair_build_attrs: another wheel passes no mathdx_root, so the plan runs
    // the cuBLAS chain) and keys the cubin.
    prog.defs = {"--std=c++17", "--device-as-default-execution-space", "-diag-suppress=1215",
                 "-D_CUDA_STD___TUPLE_STRUCTURED_BINDINGS_H",
                 "--gpu-architecture=sm_" + std::to_string(cc_major) + std::to_string(cc_minor),
                 "-DLRX_N1=" + std::to_string(n1), "-DLRX_K1=" + std::to_string(k1),
                 "-DLRX_N2=" + std::to_string(n2), "-DLRX_K2=" + std::to_string(k2),
                 "-DLRX_THREADS=" + std::to_string(k.threads),
                 "-DLRX_SM=" + std::to_string(cc_major * 100 + cc_minor * 10)};
    rtc::mathdx_toolchain(root, cuda_inc, "cublasdx", &prog);
    prog.kernel = "lrx_plan_pair";
    std::string missing;
    const std::string key_hex = rtc::hex16(rtc::key(prog, &missing));
    const std::string dir = missing.empty() ? cubin_dir : std::string();
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/plan_pair_" << n1 << "x" << k1 << "_" << n2 << "x" << k2 << "_sm" << cc_major
             << cc_minor << "_" << key_hex << ".cubin";
        path = name.str();
    }
    rtc::Image img;
    std::string where, e;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &e)) return err("pair: " + where + ": " + e);
    k.fn = img.fn;
    if (k.smem > 49152) {
        const CUresult cr = api.FuncSetAttribute(k.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, k.smem);
        if (cr != CUDA_SUCCESS) return err("pair: cuFuncSetAttribute: " + rtc::err_string(cr));
    }
    if (mklpin::announce_here())
        std::fprintf(stderr, "[fourier_plan] fused pair (%lld,%lld)x(%lld,%lld) sm_%d%d: %s in %.1f ms (%s)\n",
                     (long long)n1, (long long)k1, (long long)n2, (long long)k2, cc_major, cc_minor,
                     img.from_disk ? "disk-cache hit" : "NVRTC built", img.ms,
                     path.empty() ? "not cached" : (img.from_disk || img.stored ? path.c_str() : "store FAILED"));
    *out = built[key] = k;
    return ffi::Error::Success();
}

// Build a plan.  Attributes (per transform axis a = 0..d-1):
//   n[a] full extent; kin[a], kout[a] compact extents; in_idx/out_idx the
//   supports concatenated (identity ranges where an axis has none);
//   sup_in/sup_out 0/1; gemm 0/1; scale[a] the axis' jnp.fft scale;
//   order: GEMM axes in execution order with -1 where the FFT group runs;
//   mathdx_root, cubin_dir: the fused pair's build ("" = no pair).
static ffi::Error build_plan(Plan& p, int dev, int64_t batch, ffi::Span<const int64_t> n,
                             ffi::Span<const int64_t> kin, ffi::Span<const int64_t> kout,
                             ffi::Span<const int64_t> in_idx, ffi::Span<const int64_t> out_idx,
                             ffi::Span<const int64_t> sup_in, ffi::Span<const int64_t> sup_out,
                             ffi::Span<const int64_t> gemm, ffi::Span<const double> scale,
                             ffi::Span<const int64_t> order, int sign, const std::string& mathdx_root,
                             const std::string& cubin_dir) {
    const int d = int(n.size());
    p.d = d;
    p.batch = batch;
    p.sign = sign;
    std::vector<int64_t> ioff(d, 0), ooff(d, 0);
    for (int a = 1; a < d; ++a) {
        ioff[a] = ioff[a - 1] + kin[a - 1];
        ooff[a] = ooff[a - 1] + kout[a - 1];
    }
    int64_t cur[3] = {1, 1, 1};
    for (int a = 0; a < d; ++a) {
        cur[a] = kin[a];
        p.inv_n[a] = 1.0 / double(n[a]);
        p.kin[a] = kin[a];
        p.kout[a] = kout[a];
        if (sup_in[a]) {
            std::vector<int32_t> pos(size_t(kin[a]));
            for (int64_t j = 0; j < kin[a]; ++j)
                pos[size_t(j)] = int32_t(in_idx[ioff[a] + j] % n[a]);
            if (auto e = upload(p, pos, &p.in_pos[a]); e.failure()) return e;
        }
        if (sup_out[a]) {
            std::vector<int32_t> pos(size_t(kout[a]));
            for (int64_t j = 0; j < kout[a]; ++j)
                pos[size_t(j)] = int32_t(out_idx[ooff[a] + j] % n[a]);
            if (auto e = upload(p, pos, &p.out_pos[a]); e.failure()) return e;
        }
    }
    p.max_elems = batch * prod(cur, d);

    double fft_scale = 1.0;
    bool any_fft = false, any_gemm = false;
    for (int a = 0; a < d; ++a) {
        if (gemm[a]) any_gemm = true;
        else { any_fft = true; fft_scale *= scale[a]; }
    }
    // The FFT axes' scale rides the first GEMM's alpha (a scalar commutes with
    // every stage); with no GEMM it rides a remap pass of the FFT group.
    bool fft_scale_pending = any_fft && fft_scale != 1.0 && !any_gemm;
    bool alpha_pending = any_fft && fft_scale != 1.0 && any_gemm;

    auto push_remap = [&](const int64_t* out_ext, std::vector<std::vector<int32_t>>& maps,
                          double sr) -> ffi::Error {
        Step st;
        st.kind = Step::kRemap;
        st.remap.d = d;
        st.remap.batch = batch;
        for (int a = 0; a < d; ++a) {
            st.remap.in_ext[a] = cur[a];
            st.remap.out_ext[a] = out_ext[a];
            st.remap.map[a] = nullptr;
            if (!maps[a].empty()) {
                int32_t* dm = nullptr;
                if (auto e = upload(p, maps[a], &dm); e.failure()) return e;
                st.remap.map[a] = dm;
            }
            st.in_ext[a] = cur[a];
            st.out_ext[a] = out_ext[a];
            cur[a] = out_ext[a];
        }
        st.sr = sr;
        p.steps.push_back(st);
        p.max_elems = std::max(p.max_elems, batch * prod(cur, d));
        return ffi::Error::Success();
    };

    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
        return err("cudaDeviceGetAttribute(max opt-in shared memory)");
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int64_t ax = order[oi];
        // The fused pair: the two trailing axes' GEMMs back to back, fitting one block.
        if (d >= 2 && !mathdx_root.empty() && ax >= 0 && oi + 1 < order.size() && order[oi + 1] >= 0 &&
            ax + order[oi + 1] == 2 * d - 3 && std::min(ax, order[oi + 1]) == d - 2 &&
            pair_smem(kout[d - 2], cur[d - 2], kout[d - 1], cur[d - 1]) <= optin) {
            Step st;
            st.kind = Step::kPair;
            PairKernel k;
            if (auto e = pair_kernel(dev, kout[d - 2], cur[d - 2], kout[d - 1], cur[d - 1], mathdx_root,
                                     cubin_dir, &k);
                e.failure())
                return e;
            st.fn = k.fn;
            st.threads = k.threads;
            st.smem = k.smem;
            st.grid = k.grid;
            for (int a : {d - 2, d - 1}) {
                auto h = fourier_matrix(n[a], out_idx.begin() + ooff[a], kout[a],
                                        in_idx.begin() + ioff[a], kin[a], sign, scale[a]);
                if (auto e = upload(p, h, a == d - 2 ? &st.mat : &st.mat2); e.failure()) return e;
            }
            if (alpha_pending) {
                st.sr = fft_scale;
                alpha_pending = false;
            }
            for (int b = 0; b < d; ++b) st.in_ext[b] = cur[b];
            cur[d - 2] = kout[d - 2];
            cur[d - 1] = kout[d - 1];
            for (int b = 0; b < d; ++b) st.out_ext[b] = cur[b];
            p.steps.push_back(st);
            p.max_elems = std::max(p.max_elems, batch * prod(cur, d));
            ++oi;
            continue;
        }
        if (ax >= 0) {                                    // one GEMM axis
            const int a = int(ax);
            Step st;
            st.kind = Step::kGemm;
            st.axis = a;
            auto h = fourier_matrix(n[a], out_idx.begin() + ooff[a], kout[a],
                                    in_idx.begin() + ioff[a], kin[a], sign, scale[a]);
            if (auto e = upload(p, h, &st.mat); e.failure()) return e;
            if (alpha_pending) {
                st.sr = fft_scale;
                alpha_pending = false;
            }
            for (int b = 0; b < d; ++b) st.in_ext[b] = cur[b];
            cur[a] = kout[a];
            for (int b = 0; b < d; ++b) st.out_ext[b] = cur[b];
            p.steps.push_back(st);
            p.max_elems = std::max(p.max_elems, batch * prod(cur, d));
            continue;
        }
        // The FFT group: embed (zero-fill + gather), transform, restrict.
        std::vector<std::vector<int32_t>> maps(d);
        int64_t ext[3] = {1, 1, 1};
        bool embed = false;
        for (int a = 0; a < d; ++a) {
            ext[a] = cur[a];
            if (!gemm[a] && sup_in[a]) {
                embed = true;
                ext[a] = n[a];
                maps[a].assign(size_t(n[a]), -1);
                for (int64_t j = 0; j < kin[a]; ++j)
                    maps[a][size_t(in_idx[ioff[a] + j] % n[a])] = int32_t(j);
            }
        }
        if (embed) {
            if (auto e = push_remap(ext, maps, fft_scale_pending ? fft_scale : 1.0); e.failure())
                return e;
            fft_scale_pending = false;
        }
        // cuFFT over each maximal contiguous run [f0, f1] of FFT axes.
        for (int f0 = 0; f0 < d;) {
            if (gemm[f0]) { ++f0; continue; }
            int f1 = f0;
            while (f1 + 1 < d && !gemm[f1 + 1]) ++f1;
            Step st;
            st.kind = Step::kFft;
            int rank = f1 - f0 + 1;
            int nn[3];
            for (int a = f0; a <= f1; ++a) nn[a - f0] = int(n[a]);
            const int64_t left = batch * prod(cur, f0);
            int64_t right = 1;
            for (int a = f1 + 1; a < d; ++a) right *= cur[a];
            int64_t box = 1;
            for (int q = 0; q < rank; ++q) box *= nn[q];
            if (!fits_int({box, left, right, box * right})) {
                std::ostringstream os;
                os << "GATE fourier-plan-int32: the FFT run over axes [" << f0 << "," << f1 << "] has box "
                   << box << ", " << left << " lines before and " << right << " after (box*after "
                   << box * right << "); want each <= 2^31-1 (cuFFT's plan sizes are int); fix: split "
                      "the batch";
                return bad(os.str());
            }
            if (box == 1) {
                for (int b = 0; b < d; ++b) st.in_ext[b] = st.out_ext[b] = cur[b];
                p.steps.push_back(st);
                f0 = f1 + 1;
                continue;
            }
            cufftHandle h;
            if (cufftCreate(&h) != CUFFT_SUCCESS) return err("cufftCreate");
            // The work area comes from XLA's scratch allocator on every call.
            if (cufftSetAutoAllocation(h, 0) != CUFFT_SUCCESS) return err("cufftSetAutoAllocation");
            cufftResult r;
            size_t work = 0;
            if (right == 1) {
                r = cufftMakePlanMany(h, rank, nn, nn, 1, int(box), nn, 1, int(box), CUFFT_Z2Z, int(left),
                                      &work);
                st.loops = 1;
            } else if (left <= right) {
                r = cufftMakePlanMany(h, rank, nn, nn, int(right), 1, nn, int(right), 1, CUFFT_Z2Z,
                                      int(right), &work);
                st.loops = left;
                st.loop_stride = box * right;
            } else {
                r = cufftMakePlanMany(h, rank, nn, nn, int(right), int(box * right), nn, int(right),
                                      int(box * right), CUFFT_Z2Z, int(left), &work);
                st.loops = right;
                st.loop_stride = 1;
            }
            if (r != CUFFT_SUCCESS) {
                cufftDestroy(h);
                std::ostringstream os;
                os << "cufftMakePlanMany failed (" << int(r) << ")";
                return err(os.str());
            }
            st.fft = h;
            st.work = work;
            p.max_work = std::max(p.max_work, work);
            for (int b = 0; b < d; ++b) st.in_ext[b] = st.out_ext[b] = cur[b];
            p.steps.push_back(st);
            f0 = f1 + 1;
        }
        // Restriction of the FFT axes with an output support.
        std::vector<std::vector<int32_t>> tmaps(d);
        int64_t text[3] = {1, 1, 1};
        bool take = false;
        for (int a = 0; a < d; ++a) {
            text[a] = cur[a];
            if (!gemm[a] && sup_out[a]) {
                take = true;
                text[a] = kout[a];
                tmaps[a].resize(size_t(kout[a]));
                for (int64_t j = 0; j < kout[a]; ++j)
                    tmaps[a][size_t(j)] = int32_t(out_idx[ooff[a] + j] % n[a]);
            }
        }
        if (take || fft_scale_pending) {
            if (auto e = push_remap(text, tmaps, fft_scale_pending ? fft_scale : 1.0); e.failure())
                return e;
            fft_scale_pending = false;
        }
    }
    return ffi::Error::Success();
}

// Zero-allocation FNV-1a hash over the plan attributes (verified by PlanMeta::matches).
static uint64_t plan_hash(int dev, int64_t batch, ffi::Span<const int64_t> n,
                          ffi::Span<const int64_t> kin, ffi::Span<const int64_t> kout,
                          ffi::Span<const int64_t> in_idx, ffi::Span<const int64_t> out_idx,
                          ffi::Span<const int64_t> sup_in, ffi::Span<const int64_t> sup_out,
                          ffi::Span<const int64_t> gemm, ffi::Span<const double> scale,
                          ffi::Span<const int64_t> order, int64_t sign, std::string_view mathdx_root,
                          std::string_view cubin_dir) {
    uint64_t h = 1469598103934665603ULL;
    auto add = [&](const void* p, size_t bytes) {
        h = rtc::fnv1a(std::string_view(static_cast<const char*>(p), bytes), h);
    };
    add(&dev, sizeof dev);
    add(&batch, sizeof batch);
    add(&sign, sizeof sign);
    for (auto s : {n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, order}) {
        const int64_t len = int64_t(s.size());
        add(&len, sizeof len);
        add(s.begin(), s.size() * sizeof(int64_t));
    }
    add(scale.begin(), scale.size() * sizeof(double));
    for (std::string_view v : {mathdx_root, cubin_dir}) {
        const int64_t len = int64_t(v.size());
        add(&len, sizeof len);
        add(v.data(), v.size());
    }
    return h;
}

static ffi::Error parse_phase_buf(const ffi::AnyBuffer& buf, int d, int64_t batch,
                                  const double** ptr_out, int64_t* stride_out) {
    if (buf.element_type() != ffi::DataType::F64) return bad("phase kvecs must be float64");
    auto dims = buf.dimensions();
    if (dims.size() != 2 || int(dims[1]) != d) return bad("phase kvecs must have shape (nk, d)");
    const int64_t nk = dims[0];
    if (nk == 0) {
        *ptr_out = nullptr;
        *stride_out = 1;
        return ffi::Error::Success();
    }
    if (batch % nk != 0) return bad("batch size must be divisible by phase kvecs leading dimension");
    *ptr_out = static_cast<const double*>(buf.untyped_data());
    *stride_out = batch / nk;
    return ffi::Error::Success();
}

static ffi::Error run_impl(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x,
                           const double* pre_k, int64_t pre_stride,
                           const double* post_k, int64_t post_stride,
                           ffi::Result<ffi::AnyBuffer> y, ffi::Span<const int64_t> n,
                           ffi::Span<const int64_t> kin, ffi::Span<const int64_t> kout,
                           ffi::Span<const int64_t> in_idx, ffi::Span<const int64_t> out_idx,
                           ffi::Span<const int64_t> sup_in, ffi::Span<const int64_t> sup_out,
                           ffi::Span<const int64_t> gemm, ffi::Span<const double> scale,
                           ffi::Span<const int64_t> order, int64_t sign, std::string_view mathdx_root,
                           std::string_view cubin_dir) {
    if (x.element_type() != ffi::DataType::C128 || y->element_type() != ffi::DataType::C128)
        return bad("complex128 only");
    const int d = int(n.size());
    auto xd = x.dimensions();
    if (d < 1 || d > 3 || int(xd.size()) < d) return bad("1 to 3 trailing transform axes");
    int64_t batch = 1;
    for (size_t i = 0; i + d < xd.size(); ++i) batch *= xd[i];
    for (int a = 0; a < d; ++a)
        if (xd[xd.size() - d + a] != kin[a]) return bad("x extent does not match kin");
    if (batch == 0) return ffi::Error::Success();

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return err("cudaGetDevice");
    const uint64_t hash =
        plan_hash(dev, batch, n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, scale, order, sign,
                  mathdx_root, cubin_dir);
    Plan* p = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto& bucket = g_plans[hash];
        for (const auto& entry : bucket) {
            if (entry.meta.matches(dev, batch, n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, scale,
                                   order, sign, mathdx_root, cubin_dir)) {
                p = entry.plan.get();
                break;
            }
        }
        if (p == nullptr) {
            auto np = std::make_unique<Plan>();
            if (auto e = build_plan(*np, dev, batch, n, kin, kout, in_idx, out_idx, sup_in, sup_out,
                                    gemm, scale, order, int(sign), std::string(mathdx_root),
                                    std::string(cubin_dir));
                e.failure())
                return e;
            auto vec = [](auto s) { return std::vector(s.begin(), s.end()); };
            PlanMeta meta{dev, batch, sign, vec(n), vec(kin), vec(kout), vec(in_idx), vec(out_idx),
                          vec(sup_in), vec(sup_out), vec(gemm), vec(order), vec(scale),
                          std::string(mathdx_root), std::string(cubin_dir)};
            p = np.get();
            bucket.push_back(PlanEntry{std::move(meta), std::move(np)});
        }
    }

    thread_local int last_dev = -1;
    thread_local cublasHandle_t last_hb = nullptr;
    thread_local std::map<int, cublasHandle_t> handles;
    cublasHandle_t hb = (dev == last_dev && last_hb != nullptr) ? last_hb : handles[dev];
    if (hb == nullptr) {
        if (cublasCreate(&hb) != CUBLAS_STATUS_SUCCESS) return err("cublasCreate");
        handles[dev] = hb;
    }
    last_dev = dev;
    last_hb = hb;
    if (cublasSetStream(hb, stream) != CUBLAS_STATUS_SUCCESS) return err("cublasSetStream");

    // cuFFT's work area for this call, from XLA's scratch allocator.
    void* work = nullptr;
    if (p->max_work > 0) {
        auto w = scratch.Allocate(p->max_work);
        if (!w.has_value()) return err("scratch allocation (cuFFT work area)");
        work = *w;
    }
    // Ping-pong through two scratch buffers; the last step writes y.
    const size_t bytes = size_t(p->max_elems) * sizeof(cuDoubleComplex);
    void* buf[2] = {nullptr, nullptr};
    if (p->steps.size() > 1) {
        auto s0 = scratch.Allocate(bytes);
        if (!s0.has_value()) return err("scratch allocation");
        buf[0] = *s0;
        if (p->steps.size() > 2) {
            auto s1 = scratch.Allocate(bytes);
            if (!s1.has_value()) return err("scratch allocation");
            buf[1] = *s1;
        }
    }

    const bool fuse_pre = (pre_k != nullptr && !p->steps.empty() && p->steps[0].kind == Step::kRemap);
    const bool pre_before_fft = (pre_k != nullptr && !fuse_pre && !p->steps.empty() &&
                                 p->steps[0].kind == Step::kFft);
    const bool fuse_post = (post_k != nullptr && !p->steps.empty() &&
                            p->steps.back().kind == Step::kRemap &&
                            !(fuse_pre && p->steps.size() == 1));

    auto make_id_remap = [&](const int64_t* ext) {
        RemapShape sh{};
        sh.d = d;
        sh.batch = batch;
        for (int a = 0; a < d; ++a) {
            sh.in_ext[a] = ext[a];
            sh.out_ext[a] = ext[a];
            sh.map[a] = nullptr;
        }
        return sh;
    };

    const void* src = x.untyped_data();
    if (pre_k != nullptr && !fuse_pre && !pre_before_fft && !p->steps.empty()) {
        const size_t in_bytes = size_t(batch) * size_t(prod(p->kin, d)) * sizeof(cuDoubleComplex);
        auto sp = scratch.Allocate(in_bytes);
        if (!sp.has_value()) return err("scratch allocation (pre-phase)");
        const RemapShape id_in = make_id_remap(p->kin);
        launch_remap_phase(src, *sp, id_in, 1.0, 0.0, pre_k, pre_stride,
                           p->inv_n[0], p->inv_n[1], p->inv_n[2],
                           p->in_pos[0], p->in_pos[1], p->in_pos[2], stream);
        if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch (pre-phase)");
        src = *sp;
    }

    int which = 0;
    for (size_t i = 0; i < p->steps.size(); ++i) {
        Step& st = p->steps[i];
        const bool last = (i + 1 == p->steps.size());
        void* dst = last ? y->untyped_data() : buf[which];
        if (st.kind == Step::kGemm) {
            const int a = st.axis;
            int64_t L = batch, R = 1;
            for (int b = 0; b < a; ++b) L *= st.in_ext[b];
            for (int b = a + 1; b < d; ++b) R *= st.in_ext[b];
            const int64_t K = st.in_ext[a], Np = st.out_ext[a];
            if (!fits_int({L, R, K, Np})) {
                std::ostringstream os;
                os << "GATE fourier-plan-int32: the GEMM on axis " << a << " has (L, K, N', R) = (" << L
                   << ", " << K << ", " << Np << ", " << R << "); want each <= 2^31-1 (cuBLAS sizes are "
                      "int); fix: split the batch";
                return bad(os.str());
            }
            const cuDoubleComplex alpha = make_cuDoubleComplex(st.sr, st.si);
            const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
            const auto* X = static_cast<const cuDoubleComplex*>(src);
            auto* Y = static_cast<cuDoubleComplex*>(dst);
            cublasStatus_t s;
            if (R == 1) {   // Y (L × N') = X (L × K) · Aᵀ, row-major
                s = cublasZgemm(hb, CUBLAS_OP_T, CUBLAS_OP_N, int(Np), int(L), int(K), &alpha,
                                st.mat, int(K), X, int(K), &beta, Y, int(Np));
            } else {        // per l: Y_l (N' × R) = A (N' × K) · X_l (K × R), A shared
                s = cublasZgemmStridedBatched(hb, CUBLAS_OP_N, CUBLAS_OP_N, int(R), int(Np), int(K),
                                              &alpha, X, int(R), K * R, st.mat, int(K), 0, &beta,
                                              Y, int(R), Np * R, int(L));
            }
            if (s != CUBLAS_STATUS_SUCCESS) {
                std::ostringstream os;
                os << "cuBLAS failed (" << int(s) << ") on axis " << a;
                return err(os.str());
            }
        } else if (st.kind == Step::kPair) {
            long long planes = batch;
            for (int b = 0; b < d - 2; ++b) planes *= st.in_ext[b];
            const void* X = src;
            void* Y = dst;
            double ar = st.sr, ai = st.si;
            void* args[] = {&X, &Y, &st.mat, &st.mat2, &planes, &ar, &ai};
            const unsigned grid = unsigned(std::min<long long>(planes, st.grid));
            const CUresult cr = rtc::driver_api().LaunchKernel(
                st.fn, grid, 1, 1, unsigned(st.threads), 1, 1, unsigned(st.smem),
                reinterpret_cast<CUstream>(stream), args, nullptr);
            if (cr != CUDA_SUCCESS) return err("pair launch: " + rtc::err_string(cr));
        } else if (st.kind == Step::kRemap) {
            if (i == 0 && fuse_pre) {
                const int32_t* pm[3] = {
                    st.remap.map[0] ? nullptr : p->in_pos[0],
                    st.remap.map[1] ? nullptr : p->in_pos[1],
                    st.remap.map[2] ? nullptr : p->in_pos[2],
                };
                launch_remap_phase(src, dst, st.remap, st.sr, st.si, pre_k, pre_stride,
                                   p->inv_n[0], p->inv_n[1], p->inv_n[2],
                                   pm[0], pm[1], pm[2], stream);
            } else if (last && fuse_post) {
                launch_remap_phase(src, dst, st.remap, st.sr, st.si, post_k, post_stride,
                                   p->inv_n[0], p->inv_n[1], p->inv_n[2],
                                   p->out_pos[0], p->out_pos[1], p->out_pos[2], stream);
            } else {
                launch_remap(src, dst, st.remap, st.sr, st.si, stream);
            }
        } else {
            if (i == 0 && pre_before_fft) {
                const RemapShape id_in = make_id_remap(p->kin);
                launch_remap_phase(src, dst, id_in, 1.0, 0.0, pre_k, pre_stride,
                                   p->inv_n[0], p->inv_n[1], p->inv_n[2],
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
                cufftHandle h = st.fft;
                if (cufftSetStream(h, stream) != CUFFT_SUCCESS) return err("cufftSetStream");
                if (st.work > 0 && cufftSetWorkArea(h, work) != CUFFT_SUCCESS) return err("cufftSetWorkArea");
                auto* in = const_cast<cufftDoubleComplex*>(static_cast<const cufftDoubleComplex*>(src));
                auto* out = static_cast<cufftDoubleComplex*>(dst);
                for (int64_t l = 0; l < st.loops; ++l) {
                    if (cufftExecZ2Z(h, in + l * st.loop_stride, out + l * st.loop_stride, dir) !=
                        CUFFT_SUCCESS)
                        return err("cufftExecZ2Z");
                }
            }
        }
        if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch");
        src = dst;
        which ^= 1;
    }
    if (p->steps.empty()) {
        if (pre_k != nullptr) {
            const RemapShape id_in = make_id_remap(p->kin);
            launch_remap_phase(x.untyped_data(), y->untyped_data(), id_in, 1.0, 0.0, pre_k, pre_stride,
                               p->inv_n[0], p->inv_n[1], p->inv_n[2],
                               p->in_pos[0], p->in_pos[1], p->in_pos[2], stream);
            if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch (pre-phase)");
        } else if (cudaMemcpyAsync(y->untyped_data(), x.untyped_data(),
                                   size_t(batch) * prod(kin.begin(), d) * sizeof(cuDoubleComplex),
                                   cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return err("cudaMemcpyAsync");
        }
    }
    if (post_k != nullptr && !fuse_post) {
        const RemapShape id_out = make_id_remap(p->kout);
        launch_remap_phase(y->untyped_data(), y->untyped_data(), id_out, 1.0, 0.0, post_k, post_stride,
                           p->inv_n[0], p->inv_n[1], p->inv_n[2],
                           p->out_pos[0], p->out_pos[1], p->out_pos[2], stream);
        if (cudaPeekAtLastError() != cudaSuccess) return err("kernel launch (post-phase)");
    }
    return ffi::Error::Success();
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
    const double *pre_k = nullptr, *post_k = nullptr;
    int64_t pre_stride = 1, post_stride = 1;
    if (rest.size() == 1) {
        auto b = rest.get<ffi::AnyBuffer>(0);
        if (!b.has_value()) return b.error();
        if (auto e = parse_phase_buf(*b, d, batch, &post_k, &post_stride); e.failure()) return e;
    } else if (rest.size() == 2) {
        auto b0 = rest.get<ffi::AnyBuffer>(0);
        if (!b0.has_value()) return b0.error();
        auto b1 = rest.get<ffi::AnyBuffer>(1);
        if (!b1.has_value()) return b1.error();
        if (auto e = parse_phase_buf(*b0, d, batch, &pre_k, &pre_stride); e.failure()) return e;
        if (auto e = parse_phase_buf(*b1, d, batch, &post_k, &post_stride); e.failure()) return e;
    } else if (rest.size() > 2) {
        return bad("expected at most 2 optional phase buffers");
    }
    return run_impl(stream, std::move(scratch), x, pre_k, pre_stride, post_k, post_stride, y, n, kin, kout,
                    in_idx, out_idx, sup_in, sup_out, gemm, scale, order, sign, mathdx_root, cubin_dir);
}

}  // namespace lorrax_ffi::fourier_plan

namespace lorrax_ffi::fourier_plan {
static ffi::Error run_no_pair(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer x,
                              ffi::Result<ffi::AnyBuffer> y, ffi::Span<const int64_t> n,
                              ffi::Span<const int64_t> kin, ffi::Span<const int64_t> kout,
                              ffi::Span<const int64_t> in_idx, ffi::Span<const int64_t> out_idx,
                              ffi::Span<const int64_t> sup_in, ffi::Span<const int64_t> sup_out,
                              ffi::Span<const int64_t> gemm, ffi::Span<const double> scale,
                              ffi::Span<const int64_t> order, int64_t sign) {
    return run_impl(stream, std::move(scratch), x, nullptr, 1, nullptr, 1, y, n, kin, kout, in_idx, out_idx,
                    sup_in, sup_out, gemm, scale, order, sign, "", "");
}
}  // namespace lorrax_ffi::fourier_plan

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
