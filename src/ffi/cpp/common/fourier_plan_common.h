// fourier_plan_common.h -- Header-only, zero-export host helpers shared between
// cufft/fourier_plan_{cuda_ffi.cc,h,cu} and hipfft/fourier_plan_rocm_ffi.cc.
//
// Pure C++17 standard headers only (ZERO vendor or XLA headers, ZERO exported
// symbols: every function is `static inline` inside `namespace lorrax_ffi::fourier_plan_common`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace lorrax_ffi::fourier_plan_common {

inline constexpr int64_t kIntMax = 2147483647LL;
inline constexpr double kPi = 3.14159265358979323846;

// cuFFT / hipFFT / cuBLAS / rocBLAS take 32-bit int sizes: refuse outside [0, INT_MAX].
static inline bool fits_int(std::initializer_list<int64_t> v) {
    for (int64_t x : v) {
        if (x < 0 || x > kIntMax) return false;
    }
    return true;
}

static inline int64_t prod(const int64_t* e, int d) {
    int64_t r = 1;
    for (int a = 0; a < d; ++a) r *= e[a];
    return r;
}

// A[j', j] = s * exp(sign * 2*pi*i * (o[j'] * in[j] mod n) / n), row-major (n_out x n_in),
// with exact integer modular reduction before converting to double.
template <class Complex>
static inline std::vector<Complex> fourier_matrix(int64_t n, const int64_t* o, int64_t n_out,
                                                  const int64_t* in, int64_t n_in, int sign,
                                                  double s) {
    std::vector<Complex> a(static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    for (int64_t r = 0; r < n_out; ++r) {
        for (int64_t c = 0; c < n_in; ++c) {
            int64_t m = ((o[r] % n) * (in[c] % n)) % n;
            if (2 * m > n) m -= n;
            const double ang = sign * 2.0 * kPi * static_cast<double>(m) / static_cast<double>(n);
            Complex z{};
            z.x = s * std::cos(ang);
            z.y = s * std::sin(ang);
            a[static_cast<size_t>(r) * static_cast<size_t>(n_in) + static_cast<size_t>(c)] = z;
        }
    }
    return a;
}

// Granlund-Montgomery unsigned 32-bit invariant fast-divmod:
// exact for all x in [0, 2^32 - 1] and all d in [1, 2^31].
struct FastDiv32 {
    uint32_t d;
    uint32_t mul;
    uint32_t sh1;
    uint32_t sh2;
};

static inline FastDiv32 make_fast_div32(uint32_t d) {
    if (d <= 1u) return FastDiv32{1u, 0u, 0u, 0u};
    uint32_t l = 0u, p = 1u;
    while (p < d) { p <<= 1; ++l; }
    const uint64_t diff = static_cast<uint64_t>(p) - static_cast<uint64_t>(d);
    const uint32_t mul =
        (diff == 0u) ? 0u : static_cast<uint32_t>(((diff << 32) / static_cast<uint64_t>(d)) + 1ULL);
    return FastDiv32{d, mul, 1u, l - 1u};
}

// out[b, o_0, ...] = s * in[b, map_0[o_0], ...], 0 where any map entry is < 0.
struct RemapShape {
    int d;                 // transform axes, 1..3 (trailing)
    int64_t batch;         // product of the leading axes
    int64_t out_ext[3];    // output extents of the transform axes
    int64_t in_ext[3];     // input extents
    const int32_t* map[3]; // device: out index -> in index, -1 = zero; nullptr = identity
    uint32_t fd_d[3];      // Granlund-Montgomery 32-bit fast-divmod (fd_d[0] == 0: 64-bit fallback)
    uint32_t fd_mul[3];
    uint32_t fd_sh1[3];
    uint32_t fd_sh2[3];
};

static_assert(sizeof(RemapShape) == 136, "RemapShape ABI size mismatch");

static inline void fill_fast_div32(RemapShape& s, int64_t total) {
    bool u32 = (total <= 0xffffffffLL);
    for (int a = 0; a < 3; ++a) {
        if (a < s.d && s.out_ext[a] >= 1 && s.out_ext[a] <= 0x7fffffffLL) {
            const FastDiv32 fd = make_fast_div32(static_cast<uint32_t>(s.out_ext[a]));
            s.fd_d[a] = fd.d; s.fd_mul[a] = fd.mul; s.fd_sh1[a] = fd.sh1; s.fd_sh2[a] = fd.sh2;
        } else {
            if (a < s.d) u32 = false;
            s.fd_d[a] = 1u; s.fd_mul[a] = 0u; s.fd_sh1[a] = 0u; s.fd_sh2[a] = 0u;
        }
    }
    if (!u32) s.fd_d[0] = 0u;
}

static inline RemapShape make_id_remap(int d, int64_t batch, const int64_t* ext) {
    RemapShape sh{};
    sh.d = d;
    sh.batch = batch;
    for (int a = 0; a < d; ++a) {
        sh.in_ext[a] = ext[a];
        sh.out_ext[a] = ext[a];
        sh.map[a] = nullptr;
    }
    return sh;
}

// Shared memory (bytes) of one fused cuBLASDx pair block: A1, A2, T, aliased P/Q.
static inline int64_t pair_smem(int64_t n1, int64_t k1, int64_t n2, int64_t k2) {
    return 16 * (n1 * k1 + n2 * k2 + n1 * k2 + std::max(k1 * k2, n1 * n2));
}

// ---- Non-owning plan attribute view, zero-alloc hash, and cache key ----------
template <class T>
struct Slice {
    const T* ptr = nullptr;
    size_t len = 0;
    const T& operator[](size_t i) const { return ptr[i]; }
    const T* begin() const { return ptr; }
    const T* end() const { return ptr + len; }
    size_t size() const { return len; }
};

struct PlanAttrs {
    Slice<int64_t> n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, order;
    Slice<double> scale;
};

static inline uint64_t fnv1a_bytes(const void* data, size_t len, uint64_t h) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i) h = (h ^ uint64_t(p[i])) * 1099511628211ULL;
    return h;
}

static inline uint64_t plan_hash(int dev, int64_t batch, const PlanAttrs& a, int64_t sign,
                                 std::string_view extra0 = {}, std::string_view extra1 = {}) {
    uint64_t h = 1469598103934665603ULL;
    auto add = [&](const void* p, size_t bytes) { h = fnv1a_bytes(p, bytes, h); };
    add(&dev, sizeof dev);
    add(&batch, sizeof batch);
    add(&sign, sizeof sign);
    for (Slice<int64_t> s : {a.n, a.kin, a.kout, a.in_idx, a.out_idx, a.sup_in, a.sup_out, a.gemm, a.order}) {
        const int64_t len = int64_t(s.len);
        add(&len, sizeof len);
        add(s.ptr, s.len * sizeof(int64_t));
    }
    add(a.scale.ptr, a.scale.len * sizeof(double));
    for (std::string_view v : {extra0, extra1}) {
        const int64_t len = int64_t(v.size());
        add(&len, sizeof len);
        add(v.data(), v.size());
    }
    return h;
}

struct PlanKey {
    int dev = 0;
    int64_t batch = 0, sign = 0;
    std::vector<int64_t> n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, order;
    std::vector<double> scale;
    std::string extra0, extra1;

    template <class T>
    static bool eq(const std::vector<T>& v, Slice<T> s) {
        return v.size() == s.len && std::equal(v.begin(), v.end(), s.ptr);
    }
    bool matches(int d, int64_t b, const PlanAttrs& a, int64_t sgn,
                 std::string_view e0 = {}, std::string_view e1 = {}) const {
        return dev == d && batch == b && sign == sgn && extra0 == e0 && extra1 == e1 &&
               eq(n, a.n) && eq(kin, a.kin) && eq(kout, a.kout) && eq(in_idx, a.in_idx) &&
               eq(out_idx, a.out_idx) && eq(sup_in, a.sup_in) && eq(sup_out, a.sup_out) &&
               eq(gemm, a.gemm) && eq(order, a.order) && eq(scale, a.scale);
    }
    static PlanKey from(int d, int64_t b, const PlanAttrs& a, int64_t sgn,
                        std::string_view e0 = {}, std::string_view e1 = {}) {
        auto cp = [](auto s) { return std::vector(s.begin(), s.end()); };
        return PlanKey{d, b, sgn, cp(a.n), cp(a.kin), cp(a.kout), cp(a.in_idx), cp(a.out_idx),
                       cp(a.sup_in), cp(a.sup_out), cp(a.gemm), cp(a.order), cp(a.scale),
                       std::string(e0), std::string(e1)};
    }
};

// ---- Phase buffer parsing (duck-typed on XLA FFI AnyBuffer / RemainingArgs) ---
struct PhaseArgs {
    const double* pre_k = nullptr;
    const double* post_k = nullptr;
    int64_t pre_stride = 1;
    int64_t post_stride = 1;
};

template <class AnyBuffer, class F64Tag, class BadFn>
static inline bool parse_phase_buf(const AnyBuffer& buf, F64Tag f64_tag, int d, int64_t batch,
                                   const double** ptr_out, int64_t* stride_out, BadFn&& on_bad) {
    if (buf.element_type() != f64_tag) { on_bad("phase kvecs must be float64"); return false; }
    auto dims = buf.dimensions();
    if (dims.size() != 2 || int(dims[1]) != d) { on_bad("phase kvecs must have shape (nk, d)"); return false; }
    const int64_t nk = dims[0];
    if (nk == 0) { *ptr_out = nullptr; *stride_out = 1; return true; }
    if (batch % nk != 0) {
        on_bad("batch size must be divisible by phase kvecs leading dimension");
        return false;
    }
    *ptr_out = static_cast<const double*>(buf.untyped_data());
    *stride_out = batch / nk;
    return true;
}

template <class AnyBuffer, class RemainingArgs, class F64Tag, class ErrFn, class BadFn>
static inline bool parse_phase_args(RemainingArgs& rest, F64Tag f64_tag, int d, int64_t batch,
                                    PhaseArgs* out, ErrFn&& on_err, BadFn&& on_bad) {
    *out = PhaseArgs{};
    if (rest.size() == 0) return true;
    if (rest.size() == 1) {
        auto b = rest.template get<AnyBuffer>(0);
        if (!b.has_value()) { on_err(b.error()); return false; }
        return parse_phase_buf(*b, f64_tag, d, batch, &out->post_k, &out->post_stride, on_bad);
    }
    if (rest.size() == 2) {
        auto b0 = rest.template get<AnyBuffer>(0);
        if (!b0.has_value()) { on_err(b0.error()); return false; }
        auto b1 = rest.template get<AnyBuffer>(1);
        if (!b1.has_value()) { on_err(b1.error()); return false; }
        return parse_phase_buf(*b0, f64_tag, d, batch, &out->pre_k, &out->pre_stride, on_bad) &&
               parse_phase_buf(*b1, f64_tag, d, batch, &out->post_k, &out->post_stride, on_bad);
    }
    on_bad("expected at most 2 optional phase buffers");
    return false;
}

// ---- Host-only separable DFT step schedule (shared by CUDA & ROCm) -----------
struct FftRunGeom {
    int f0 = 0, f1 = 0, rank = 0;
    int nn[3] = {1, 1, 1};
    int stride = 1, dist = 1, howmany = 1;
    int64_t box = 1, left = 1, right = 1, loops = 1, loop_stride = 0;
};

struct SchedStep {
    enum Kind { kGemm, kRemap, kFft, kPair } kind = kGemm;
    int axis = -1;
    double sr = 1.0;
    int64_t in_ext[3] = {1, 1, 1};
    int64_t out_ext[3] = {1, 1, 1};
    std::vector<int32_t> maps[3];  // kRemap: per-axis gather map (empty = identity)
    FftRunGeom fft{};              // kFft
};

struct PlanSchedule {
    int d = 0;
    int64_t ioff[3] = {0, 0, 0};
    int64_t ooff[3] = {0, 0, 0};
    double inv_n[3] = {1.0, 1.0, 1.0};
    int64_t kin[3] = {1, 1, 1};
    int64_t kout[3] = {1, 1, 1};
    std::vector<int32_t> in_pos[3];
    std::vector<int32_t> out_pos[3];
    std::vector<SchedStep> steps;
    int64_t max_elems = 0;
    int64_t buf_elems[2] = {0, 0};
};

// Build the vendor-independent host step schedule.  Pass pair_optin_smem > 0 on
// CUDA when mathdx_root is available to fuse trailing back-to-back GEMM pairs.
static inline bool build_schedule(const PlanAttrs& a, int64_t batch, int64_t pair_optin_smem,
                                  const char* fft_lib_name, PlanSchedule* out, std::string* bad_err) {
    PlanSchedule& s = *out;
    s = PlanSchedule{};
    const int d = int(a.n.len);
    s.d = d;
    for (int ax = 1; ax < d; ++ax) {
        s.ioff[ax] = s.ioff[ax - 1] + a.kin[ax - 1];
        s.ooff[ax] = s.ooff[ax - 1] + a.kout[ax - 1];
    }
    int64_t cur[3] = {1, 1, 1};
    for (int ax = 0; ax < d; ++ax) {
        cur[ax] = a.kin[ax];
        s.inv_n[ax] = 1.0 / double(a.n[ax]);
        s.kin[ax] = a.kin[ax];
        s.kout[ax] = a.kout[ax];
        if (a.sup_in[ax]) {
            s.in_pos[ax].resize(size_t(a.kin[ax]));
            for (int64_t j = 0; j < a.kin[ax]; ++j)
                s.in_pos[ax][size_t(j)] = int32_t(a.in_idx[size_t(s.ioff[ax] + j)] % a.n[ax]);
        }
        if (a.sup_out[ax]) {
            s.out_pos[ax].resize(size_t(a.kout[ax]));
            for (int64_t j = 0; j < a.kout[ax]; ++j)
                s.out_pos[ax][size_t(j)] = int32_t(a.out_idx[size_t(s.ooff[ax] + j)] % a.n[ax]);
        }
    }
    s.max_elems = batch * prod(cur, d);

    double fft_scale = 1.0;
    bool any_fft = false, any_gemm = false;
    for (int ax = 0; ax < d; ++ax) {
        if (a.gemm[ax]) any_gemm = true;
        else { any_fft = true; fft_scale *= a.scale[ax]; }
    }
    bool fft_scale_pending = any_fft && fft_scale != 1.0 && !any_gemm;
    bool alpha_pending = any_fft && fft_scale != 1.0 && any_gemm;

    auto push_remap = [&](const int64_t* out_ext, std::vector<int32_t> maps[3], double sr) {
        SchedStep st;
        st.kind = SchedStep::kRemap;
        st.sr = sr;
        for (int ax = 0; ax < d; ++ax) {
            st.in_ext[ax] = cur[ax];
            st.out_ext[ax] = out_ext[ax];
            st.maps[ax] = std::move(maps[ax]);
            cur[ax] = out_ext[ax];
        }
        s.steps.push_back(std::move(st));
        s.max_elems = std::max(s.max_elems, batch * prod(cur, d));
    };

    for (size_t oi = 0; oi < a.order.len; ++oi) {
        const int64_t ax = a.order[oi];
        if (pair_optin_smem > 0 && d >= 2 && ax >= 0 && oi + 1 < a.order.len && a.order[oi + 1] >= 0 &&
            ax + a.order[oi + 1] == 2 * d - 3 && std::min(ax, a.order[oi + 1]) == d - 2 &&
            pair_smem(a.kout[d - 2], cur[d - 2], a.kout[d - 1], cur[d - 1]) <= pair_optin_smem) {
            SchedStep st;
            st.kind = SchedStep::kPair;
            if (alpha_pending) { st.sr = fft_scale; alpha_pending = false; }
            for (int b = 0; b < d; ++b) st.in_ext[b] = cur[b];
            cur[d - 2] = a.kout[d - 2];
            cur[d - 1] = a.kout[d - 1];
            for (int b = 0; b < d; ++b) st.out_ext[b] = cur[b];
            s.steps.push_back(std::move(st));
            s.max_elems = std::max(s.max_elems, batch * prod(cur, d));
            ++oi;
            continue;
        }
        if (ax >= 0) {
            const int ia = int(ax);
            SchedStep st;
            st.kind = SchedStep::kGemm;
            st.axis = ia;
            if (alpha_pending) { st.sr = fft_scale; alpha_pending = false; }
            for (int b = 0; b < d; ++b) st.in_ext[b] = cur[b];
            cur[ia] = a.kout[ia];
            for (int b = 0; b < d; ++b) st.out_ext[b] = cur[b];
            s.steps.push_back(std::move(st));
            s.max_elems = std::max(s.max_elems, batch * prod(cur, d));
            continue;
        }
        // FFT group: embed -> contiguous FFT runs -> restrict.
        std::vector<int32_t> maps[3];
        int64_t ext[3] = {1, 1, 1};
        bool embed = false;
        for (int i = 0; i < d; ++i) {
            ext[i] = cur[i];
            if (!a.gemm[i] && a.sup_in[i]) {
                embed = true;
                ext[i] = a.n[i];
                maps[i].assign(size_t(a.n[i]), -1);
                for (int64_t j = 0; j < a.kin[i]; ++j)
                    maps[i][size_t(a.in_idx[size_t(s.ioff[i] + j)] % a.n[i])] = int32_t(j);
            }
        }
        if (embed) {
            push_remap(ext, maps, fft_scale_pending ? fft_scale : 1.0);
            fft_scale_pending = false;
        }
        for (int f0 = 0; f0 < d;) {
            if (a.gemm[f0]) { ++f0; continue; }
            int f1 = f0;
            while (f1 + 1 < d && !a.gemm[f1 + 1]) ++f1;
            SchedStep st;
            st.kind = SchedStep::kFft;
            FftRunGeom& g = st.fft;
            g.f0 = f0; g.f1 = f1; g.rank = f1 - f0 + 1;
            g.box = 1;
            for (int i = f0; i <= f1; ++i) { g.nn[i - f0] = int(a.n[i]); g.box *= a.n[i]; }
            g.left = batch * prod(cur, f0);
            g.right = 1;
            for (int i = f1 + 1; i < d; ++i) g.right *= cur[i];
            if (!fits_int({g.box, g.left, g.right, g.box * g.right})) {
                std::ostringstream os;
                os << "GATE fourier-plan-int32: the FFT run over axes [" << f0 << "," << f1
                   << "] has box " << g.box << ", " << g.left << " lines before and " << g.right
                   << " after (box*after " << g.box * g.right << "); want each <= 2^31-1 ("
                   << fft_lib_name << "'s plan sizes are int); fix: split the batch";
                *bad_err = os.str();
                return false;
            }
            if (g.right == 1) {
                g.stride = 1; g.dist = int(g.box); g.howmany = int(g.left);
                g.loops = 1; g.loop_stride = 0;
            } else if (g.left <= g.right) {
                g.stride = int(g.right); g.dist = 1; g.howmany = int(g.right);
                g.loops = g.left; g.loop_stride = g.box * g.right;
            } else {
                g.stride = int(g.right); g.dist = int(g.box * g.right); g.howmany = int(g.left);
                g.loops = g.right; g.loop_stride = 1;
            }
            for (int b = 0; b < d; ++b) st.in_ext[b] = st.out_ext[b] = cur[b];
            s.steps.push_back(std::move(st));
            f0 = f1 + 1;
        }
        std::vector<int32_t> tmaps[3];
        int64_t text[3] = {1, 1, 1};
        bool take = false;
        for (int i = 0; i < d; ++i) {
            text[i] = cur[i];
            if (!a.gemm[i] && a.sup_out[i]) {
                take = true;
                text[i] = a.kout[i];
                tmaps[i].resize(size_t(a.kout[i]));
                for (int64_t j = 0; j < a.kout[i]; ++j)
                    tmaps[i][size_t(j)] = int32_t(a.out_idx[size_t(s.ooff[i] + j)] % a.n[i]);
            }
        }
        if (take || fft_scale_pending) {
            push_remap(text, tmaps, fft_scale_pending ? fft_scale : 1.0);
            fft_scale_pending = false;
        }
    }
    for (size_t i = 0; i + 1 < s.steps.size(); ++i) {
        s.buf_elems[i % 2] = std::max(s.buf_elems[i % 2], batch * prod(s.steps[i].out_ext, d));
    }
    return true;
}

struct GemmDims { int64_t L, K, Np, R; };

static inline GemmDims gemm_dims(int d, int64_t batch, const int64_t* in_ext,
                                 const int64_t* out_ext, int axis) {
    int64_t L = batch, R = 1;
    for (int b = 0; b < axis; ++b) L *= in_ext[b];
    for (int b = axis + 1; b < d; ++b) R *= in_ext[b];
    return GemmDims{L, in_ext[axis], out_ext[axis], R};
}

}  // namespace lorrax_ffi::fourier_plan_common
