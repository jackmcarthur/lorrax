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
#include <utility>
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

static inline bool fits_int_mul(int64_t a, int64_t b) {
    if (a < 0 || a > kIntMax || b < 0 || b > kIntMax) return false;
    return b == 0 || a <= kIntMax / b;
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

// out[b, o_0, ...] = s * in[b, ...], with per-output-axis input stride `in_stride[a]`
// (supporting fused axis transposes) and per-axis gather map `map[a]` (-1 = zero).
struct RemapShape {
    int32_t d;             // transform axes, 1..3 (trailing)
    int32_t k_ax[3];       // logical plan axis (0..d-1) at each output axis (for Bloch phase)
    int64_t batch;         // product of the leading axes
    int64_t out_ext[3];    // output extents of the transform axes
    int64_t in_stride[3];  // input element stride per output axis
    int64_t in_vol;        // input batch stride = prod(in_ext, d)
    const int32_t* map[3]; // device: out index -> in index, -1 = zero; nullptr = identity
    uint32_t fd_d[3];      // Granlund-Montgomery 32-bit fast-divmod (fd_d[0] == 0: 64-bit fallback)
    uint32_t fd_mul[3];
    uint32_t fd_sh1[3];
    uint32_t fd_sh2[3];
};

static_assert(sizeof(RemapShape) == 152, "RemapShape ABI size mismatch");

// Pattern match a RemapShape onto a coalesced 16x16 SMEM-tiled 2D transpose:
//   in  (batch, r_in,  c_in)  -> out (batch, c_out, r_out)
//   out[b, co, ro] = scale * in[b, map_r(ro), map_c(co)]  (0 if either < 0).
// Covers 2D swap (1,0), 3D cyclic left (1,2,0), 3D cyclic right (2,0,1), and 3D trailing swap (0,2,1).
struct RemapT2D {
    int64_t batch = 0;
    int64_t r_in = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    int64_t r_out = 0;
    const int32_t* map_c = nullptr;
    const int32_t* map_r = nullptr;
};

static inline bool match_remap_t2d(const RemapShape& sh, RemapT2D* out) {
    if (sh.batch <= 0 || sh.in_vol <= 0) return false;
    RemapT2D m{};
    if (sh.d == 2) {
        if (sh.in_stride[0] == 1 && sh.in_stride[1] > 1 && (sh.in_vol % sh.in_stride[1]) == 0) {
            m.batch = sh.batch;
            m.c_in = sh.in_stride[1];
            m.r_in = sh.in_vol / m.c_in;
            m.c_out = sh.out_ext[0];
            m.r_out = sh.out_ext[1];
            m.map_c = sh.map[0];
            m.map_r = sh.map[1];
        } else {
            return false;
        }
    } else if (sh.d == 3) {
        if (sh.map[0] == nullptr && sh.map[1] == nullptr && sh.in_stride[1] == 1 &&
            sh.in_stride[0] == sh.out_ext[1] && sh.in_stride[2] == sh.out_ext[0] * sh.out_ext[1] &&
            sh.in_stride[2] > 1 && (sh.in_vol % sh.in_stride[2]) == 0) {
            // Cyclic left-shift (1, 2, 0): in (I0, I1*I2) -> out (I1*I2, O2)
            m.batch = sh.batch;
            m.c_in = sh.in_stride[2];
            m.r_in = sh.in_vol / m.c_in;
            m.c_out = sh.in_stride[2];
            m.r_out = sh.out_ext[2];
            m.map_c = nullptr;
            m.map_r = sh.map[2];
        } else if (sh.map[1] == nullptr && sh.map[2] == nullptr && sh.in_stride[0] == 1 &&
                   sh.in_stride[2] > 1 && sh.in_stride[1] == sh.out_ext[2] * sh.in_stride[2] &&
                   sh.in_vol == sh.out_ext[1] * sh.in_stride[1]) {
            // Cyclic right-shift (2, 0, 1): in (I0*I1, I2) -> out (O0, I0*I1)
            m.batch = sh.batch;
            m.c_in = sh.in_stride[2];
            m.r_in = sh.out_ext[1] * sh.out_ext[2];
            m.c_out = sh.out_ext[0];
            m.r_out = m.r_in;
            m.map_c = sh.map[0];
            m.map_r = nullptr;
        } else if (sh.map[0] == nullptr && sh.in_stride[1] == 1 && sh.in_stride[2] > 1 &&
                   sh.in_stride[0] > sh.in_stride[2] && (sh.in_stride[0] % sh.in_stride[2]) == 0 &&
                   sh.in_vol == sh.out_ext[0] * sh.in_stride[0]) {
            // Trailing-2 swap (0, 2, 1): in (B*I0, I1, I2) -> out (B*I0, O1, O2)
            m.batch = sh.batch * sh.out_ext[0];
            m.c_in = sh.in_stride[2];
            m.r_in = sh.in_stride[0] / m.c_in;
            m.c_out = sh.out_ext[1];
            m.r_out = sh.out_ext[2];
            m.map_c = sh.map[1];
            m.map_r = sh.map[2];
        } else {
            return false;
        }
    } else {
        return false;
    }
    if (m.r_in <= 0 || m.c_in <= 0 || m.c_out <= 0 || m.r_out <= 0) return false;
    if (m.c_out < 8 && m.r_out < 8) return false;
    *out = m;
    return true;
}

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
    int64_t stride = 1;
    for (int a = d - 1; a >= 0; --a) {
        sh.out_ext[a] = ext[a];
        sh.in_stride[a] = stride;
        sh.k_ax[a] = a;
        sh.map[a] = nullptr;
        stride *= ext[a];
    }
    sh.in_vol = stride;
    return sh;
}

// Shared memory (bytes) of one untiled fused cuBLASDx pair block: A1, A2, T, aliased P/Q.
static inline int64_t pair_smem(int64_t n1, int64_t k1, int64_t n2, int64_t k2) {
    return 16 * (n1 * k1 + n2 * k2 + n1 * k2 + std::max(k1 * k2, n1 * n2));
}

static inline bool pair_fits_smem(int64_t n1, int64_t k1, int64_t n2, int64_t k2,
                                  int64_t optin_smem) {
    if (optin_smem <= 0 || n1 <= 0 || k1 <= 0 || n2 <= 0 || k2 <= 0) return false;
    return pair_smem(n1, k1, n2, k2) <= optin_smem;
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
    int64_t in_stride[3] = {1, 1, 1}; // kRemap: per-output-axis stride in input
    int64_t in_vol = 1;               // kRemap: input batch stride = prod(in_ext, d)
    int32_t k_ax[3] = {0, 1, 2};      // kRemap: logical axis (0..d-1) at each output axis
    std::vector<int32_t> maps[3];     // kRemap: per-axis gather map (empty = identity)
    FftRunGeom fft{};                 // kFft
    int dst_slot = -1;                // 0 or 1 = scratch buf[slot]; -1 = output y
    bool in_place = false;            // true on unit-stride kFft steps (i > 0) reusing src buffer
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

// Fill contiguous row-major strides for an identity-permutation kRemap step.
static inline void set_id_remap_strides(SchedStep& st, int d, const int64_t* in_ext) {
    int64_t stride = 1;
    for (int ax = d - 1; ax >= 0; --ax) {
        st.in_stride[ax] = stride;
        st.k_ax[ax] = ax;
        stride *= in_ext[ax];
    }
    st.in_vol = stride;
}

// Validate plan attribute spans, positive extents, order bounds, and nonnegative
// index arrays before indexing into any span or computing modulo positions.
static inline bool validate_plan_attrs(const PlanAttrs& a, int64_t batch, std::string* bad_err) {
    const int d = int(a.n.len);
    if (d < 1 || d > 3) {
        if (bad_err) *bad_err = "1 to 3 trailing transform axes required";
        return false;
    }
    if (batch < 0) {
        if (bad_err) *bad_err = "batch size must be >= 0";
        return false;
    }
    if (a.kin.len != size_t(d) || a.kout.len != size_t(d) ||
        a.sup_in.len != size_t(d) || a.sup_out.len != size_t(d) ||
        a.gemm.len != size_t(d) || a.scale.len != size_t(d)) {
        if (bad_err) *bad_err = "plan attribute span length mismatch (must equal d)";
        return false;
    }
    int64_t total_in = 0, total_out = 0;
    for (int ax = 0; ax < d; ++ax) {
        if (a.n[ax] < 1 || a.kin[ax] < 1 || a.kout[ax] < 1) {
            if (bad_err) *bad_err = "n[ax], kin[ax], and kout[ax] must be >= 1";
            return false;
        }
        if (a.n[ax] > kIntMax || a.kin[ax] > kIntMax || a.kout[ax] > kIntMax) {
            if (bad_err) *bad_err = "plan axis extent exceeds int32";
            return false;
        }
        total_in += a.kin[ax];
        total_out += a.kout[ax];
    }
    if (a.in_idx.len != size_t(total_in) || a.out_idx.len != size_t(total_out)) {
        if (bad_err) *bad_err = "in_idx/out_idx span length does not match sum(kin)/sum(kout)";
        return false;
    }
    for (size_t i = 0; i < a.in_idx.len; ++i) {
        if (a.in_idx[i] < 0) {
            if (bad_err) *bad_err = "in_idx entries must be >= 0";
            return false;
        }
    }
    for (size_t i = 0; i < a.out_idx.len; ++i) {
        if (a.out_idx[i] < 0) {
            if (bad_err) *bad_err = "out_idx entries must be >= 0";
            return false;
        }
    }
    for (size_t i = 0; i < a.order.len; ++i) {
        if (a.order[i] >= d) {
            if (bad_err) *bad_err = "order axis out of range [0, d)";
            return false;
        }
    }
    return true;
}

// Build the vendor-independent host step schedule.  Pass pair_optin_smem > 0 on
// CUDA when mathdx_root is available to fuse trailing back-to-back GEMM pairs.
static inline bool build_schedule(const PlanAttrs& a, int64_t batch, int64_t pair_optin_smem,
                                  const char* fft_lib_name, PlanSchedule* out, std::string* bad_err) {
    PlanSchedule& s = *out;
    s = PlanSchedule{};
    if (!validate_plan_attrs(a, batch, bad_err)) return false;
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

    auto make_embed_map = [&](int ax) {
        std::vector<int32_t> m(size_t(a.n[ax]), -1);
        for (int64_t j = 0; j < a.kin[ax]; ++j)
            m[size_t(a.in_idx[size_t(s.ioff[ax] + j)] % a.n[ax])] = int32_t(j);
        return m;
    };
    auto make_restrict_map = [&](int ax) {
        std::vector<int32_t> m(size_t(a.kout[ax]));
        for (int64_t j = 0; j < a.kout[ax]; ++j)
            m[size_t(j)] = int32_t(a.out_idx[size_t(s.ooff[ax] + j)] % a.n[ax]);
        return m;
    };

    auto push_remap = [&](const int64_t* out_ext, std::vector<int32_t> maps[3], double sr) {
        SchedStep st;
        st.kind = SchedStep::kRemap;
        st.sr = sr;
        set_id_remap_strides(st, d, cur);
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
        if (pair_optin_smem > 0 && d == 2 && ax >= 0 && oi + 1 < a.order.len && a.order[oi + 1] >= 0 &&
            ax + a.order[oi + 1] == 2 * d - 3 && std::min(ax, a.order[oi + 1]) == d - 2) {
            if (pair_fits_smem(a.kout[d - 2], cur[d - 2], a.kout[d - 1], cur[d - 1], pair_optin_smem)) {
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

        // FFT group: try staged pruned 1D FFTs (each unit-stride on the trailing axis,
        // with cyclic/2D axis transposes fused into embed/restrict remaps) whenever
        // >= 2 FFT axes exist and at least one axis prunes input or output support.
        std::vector<int> f_axes;
        bool has_in_prune = false, has_out_prune = false;
        int64_t full_ext[3] = {1, 1, 1}, fin_ext[3] = {1, 1, 1};
        int64_t fft_full_vol = 1, fft_out_vol = 1;
        for (int i = 0; i < d; ++i) {
            full_ext[i] = a.gemm[i] ? cur[i] : a.n[i];
            fin_ext[i] = a.gemm[i] ? cur[i] : a.kout[i];
            if (!a.gemm[i]) {
                f_axes.push_back(i);
                fft_full_vol *= a.n[i];
                fft_out_vol *= a.kout[i];
                if (a.sup_in[i] && a.kin[i] < a.n[i]) has_in_prune = true;
                if (a.sup_out[i] && a.kout[i] < a.n[i]) has_out_prune = true;
            }
        }
        // Small L2-resident pure-FFT output-only (box->sphere) boxes (<= 1 MiB/wfn) with moderate fill
        // (e.g. Si 32^3, 19^3/32^3 = 0.209) run faster as one monolithic multi-D FFT than
        // 3-stage 1D FFT + 3 transposes.
        const bool small_b2s_box =
            (!any_gemm && !has_in_prune && has_out_prune && fft_full_vol <= 65536 &&
             double(fft_out_vol) > 0.16 * double(fft_full_vol));
        bool used_staged = false;
        if (f_axes.size() >= 2 && (has_in_prune || has_out_prune) && !small_b2s_box) {
            const int n_fft = int(f_axes.size());
            const double v_in = double(batch) * double(prod(cur, d));
            const double v_full = double(batch) * double(prod(full_ext, d));
            const double v_out = double(batch) * double(prod(fin_ext, d));
            const double mono_cost =
                (has_in_prune ? (v_in + v_full) : 0.0) +
                2.0 * double(n_fft) * v_full +
                (has_out_prune ? (2.0 * v_out) : 0.0);

            auto build_cand = [&](const std::vector<int>& seq, std::vector<SchedStep>* csteps,
                                  double* cost_out) -> bool {
                csteps->clear();
                *cost_out = 0.0;
                int layout[3] = {0, 1, 2};
                int64_t ext[3] = {cur[0], cur[1], cur[2]};
                bool need_e[3] = {false, false, false};
                bool need_r[3] = {false, false, false};
                for (int i = 0; i < d; ++i) {
                    need_e[i] = (!a.gemm[i] && a.sup_in[i]);
                    need_r[i] = (!a.gemm[i] && a.sup_out[i]);
                }
                auto emit_remap = [&](const int next_layout[3], int r_ax, int e_ax) {
                    bool perm_diff = false;
                    for (int p = 0; p < d; ++p) perm_diff |= (next_layout[p] != layout[p]);
                    const bool do_r = (r_ax >= 0 && need_r[r_ax]);
                    const bool do_e = (e_ax >= 0 && need_e[e_ax]);
                    if (!perm_diff && !do_r && !do_e) return;
                    int64_t strides[3] = {1, 1, 1};
                    int64_t st_acc = 1;
                    for (int p = d - 1; p >= 0; --p) { strides[p] = st_acc; st_acc *= ext[p]; }
                    SchedStep st;
                    st.kind = SchedStep::kRemap;
                    st.in_vol = st_acc;
                    int64_t next_ext[3] = {1, 1, 1};
                    for (int p = 0; p < d; ++p) {
                        st.in_ext[p] = ext[p];
                        const int lax = next_layout[p];
                        int sp = 0;
                        while (sp < d && layout[sp] != lax) ++sp;
                        st.in_stride[p] = strides[sp];
                        st.k_ax[p] = lax;
                        if (do_r && lax == r_ax) {
                            next_ext[p] = a.kout[lax];
                            st.maps[p] = make_restrict_map(lax);
                            need_r[lax] = false;
                        } else if (do_e && lax == e_ax) {
                            next_ext[p] = a.n[lax];
                            st.maps[p] = make_embed_map(lax);
                            need_e[lax] = false;
                        } else {
                            next_ext[p] = ext[sp];
                        }
                        st.out_ext[p] = next_ext[p];
                    }
                    const double iv = double(batch) * double(st.in_vol);
                    const double ov = double(batch) * double(prod(next_ext, d));
                    *cost_out += std::min(iv, ov) + ov;
                    for (int p = 0; p < d; ++p) { layout[p] = next_layout[p]; ext[p] = next_ext[p]; }
                    csteps->push_back(std::move(st));
                };
                auto pick_layout = [&](int target_ax, bool is_last, int next_l[3]) {
                    for (int p = 0; p < d; ++p) next_l[p] = layout[p];
                    if (layout[d - 1] == target_ax) return;
                    if (d == 2) {
                        next_l[0] = layout[1]; next_l[1] = layout[0];
                        return;
                    }
                    // d == 3: prefer canonical on last axis if target_ax == 2, else 2D cyclic/trailing swap.
                    if (is_last && target_ax == 2) {
                        next_l[0] = 0; next_l[1] = 1; next_l[2] = 2;
                        return;
                    }
                    if (layout[0] == target_ax) {
                        next_l[0] = layout[1]; next_l[1] = layout[2]; next_l[2] = layout[0];
                    } else if (a.gemm[layout[0]]) {
                        next_l[0] = layout[0]; next_l[1] = layout[2]; next_l[2] = layout[1];
                    } else {
                        next_l[0] = layout[2]; next_l[1] = layout[0]; next_l[2] = layout[1];
                    }
                };
                int prev_ax = -1;
                for (int k = 0; k < n_fft; ++k) {
                    const int fax = seq[size_t(k)];
                    int next_l[3] = {0, 1, 2};
                    pick_layout(fax, k + 1 == n_fft, next_l);
                    emit_remap(next_l, prev_ax, fax);
                    const int64_t howmany = batch * prod(ext, d - 1);
                    if (!fits_int({a.n[fax], howmany})) return false;
                    SchedStep st;
                    st.kind = SchedStep::kFft;
                    st.fft.f0 = d - 1;
                    st.fft.f1 = d - 1;
                    st.fft.rank = 1;
                    st.fft.nn[0] = int(a.n[fax]);
                    st.fft.box = a.n[fax];
                    st.fft.left = howmany;
                    st.fft.right = 1;
                    st.fft.stride = 1;
                    st.fft.dist = int(a.n[fax]);
                    st.fft.howmany = int(howmany);
                    st.fft.loops = 1;
                    st.fft.loop_stride = 0;
                    for (int p = 0; p < d; ++p) st.in_ext[p] = st.out_ext[p] = ext[p];
                    *cost_out += 2.0 * double(batch) * double(prod(ext, d));
                    csteps->push_back(std::move(st));
                    prev_ax = fax;
                }
                const int canon[3] = {0, 1, 2};
                emit_remap(canon, prev_ax, -1);
                // Safety: flush any remaining supports (never expected when every FFT axis ran).
                for (int i = 0; i < d; ++i) {
                    if (need_e[i] || need_r[i]) return false;
                }
                return true;
            };

            std::vector<int> perm = f_axes;
            std::sort(perm.begin(), perm.end());
            double best_cost = mono_cost;
            int best_t2d = -1;
            std::vector<SchedStep> best_steps;
            auto count_t2d = [&](const std::vector<SchedStep>& steps) {
                int cnt = 0;
                for (const SchedStep& st : steps) {
                    if (st.kind != SchedStep::kRemap) continue;
                    RemapShape sh{};
                    sh.d = d; sh.batch = batch; sh.in_vol = st.in_vol;
                    for (int p = 0; p < d; ++p) {
                        sh.out_ext[p] = st.out_ext[p];
                        sh.in_stride[p] = st.in_stride[p];
                        sh.map[p] = st.maps[p].empty() ? nullptr : st.maps[p].data();
                    }
                    RemapT2D dummy{};
                    if (match_remap_t2d(sh, &dummy)) ++cnt;
                }
                return cnt;
            };
            do {
                std::vector<SchedStep> csteps;
                double ccost = 0.0;
                if (build_cand(perm, &csteps, &ccost) && ccost <= mono_cost) {
                    const int ct2d = count_t2d(csteps);
                    if (best_steps.empty() || ccost < best_cost - 1e-6 ||
                        (std::abs(ccost - best_cost) <= 1e-6 && ct2d > best_t2d)) {
                        best_cost = ccost;
                        best_t2d = ct2d;
                        best_steps = std::move(csteps);
                    }
                }
            } while (std::next_permutation(perm.begin(), perm.end()));

            if (!best_steps.empty()) {
                if (fft_scale_pending) {
                    // Fold scalar normalization into the smallest-volume kRemap step (free).
                    size_t min_idx = best_steps.size();
                    int64_t min_vol = 0;
                    for (size_t si = 0; si < best_steps.size(); ++si) {
                        if (best_steps[si].kind == SchedStep::kRemap) {
                            const int64_t ov = prod(best_steps[si].out_ext, d);
                            if (min_idx == best_steps.size() || ov < min_vol) {
                                min_idx = si;
                                min_vol = ov;
                            }
                        }
                    }
                    if (min_idx < best_steps.size()) {
                        best_steps[min_idx].sr *= fft_scale;
                        fft_scale_pending = false;
                    }
                }
                for (SchedStep& st : best_steps) {
                    s.max_elems = std::max(s.max_elems, batch * prod(st.out_ext, d));
                    s.steps.push_back(std::move(st));
                }
                for (int i = 0; i < d; ++i) cur[i] = fin_ext[i];
                if (fft_scale_pending) {
                    std::vector<int32_t> empty_maps[3];
                    push_remap(cur, empty_maps, fft_scale);
                    fft_scale_pending = false;
                }
                used_staged = true;
            }
        }

        if (!used_staged) {
            // Monolithic FFT group: process embed -> kFft -> restrict per contiguous FFT run [f0..f1].
            // Non-trailing runs with left > 1 && right > 1 (where strided execution would emit
            // min(left, right) > 1 serial cuFFT/hipFFT launches) transpose [f0..f1] to trailing
            // unit-stride slots via kRemap (fusing embed into pre_st and restrict into post_st,
            // matching RemapT2D) so the FFT runs as a single in-place unit-stride launch (loops == 1).
            bool need_e[3] = {false, false, false};
            bool need_r[3] = {false, false, false};
            for (int i = 0; i < d; ++i) {
                need_e[i] = (!a.gemm[i] && a.sup_in[i]);
                need_r[i] = (!a.gemm[i] && a.sup_out[i]);
            }
            for (int f0 = 0; f0 < d;) {
                if (a.gemm[f0]) { ++f0; continue; }
                int f1 = f0;
                while (f1 + 1 < d && !a.gemm[f1 + 1]) ++f1;
                const int rank = f1 - f0 + 1;
                int64_t box = 1;
                for (int i = f0; i <= f1; ++i) box *= a.n[i];
                const int64_t left = batch * prod(cur, f0);
                int64_t right = 1;
                for (int i = f1 + 1; i < d; ++i) right *= cur[i];

                const bool transpose_run =
                    (box > 1 && left > 1 && right > 1 &&
                     fits_int({box, left, right}) && fits_int_mul(left, right));
                if (transpose_run) {
                    int perm[3] = {0, 1, 2};
                    int pos = 0;
                    for (int i = 0; i < f0; ++i) perm[pos++] = i;
                    for (int i = f1 + 1; i < d; ++i) perm[pos++] = i;
                    for (int i = f0; i <= f1; ++i) perm[pos++] = i;

                    int64_t in_st[3] = {1, 1, 1};
                    int64_t in_vol = 1;
                    for (int ax = d - 1; ax >= 0; --ax) {
                        in_st[ax] = in_vol;
                        in_vol *= cur[ax];
                    }

                    SchedStep pre_st;
                    pre_st.kind = SchedStep::kRemap;
                    pre_st.in_vol = in_vol;
                    if (fft_scale_pending) {
                        pre_st.sr = fft_scale;
                        fft_scale_pending = false;
                    }
                    int64_t perm_ext[3] = {1, 1, 1};
                    for (int p = 0; p < d; ++p) {
                        const int lax = perm[p];
                        pre_st.in_ext[p] = cur[p];
                        pre_st.in_stride[p] = in_st[lax];
                        pre_st.k_ax[p] = lax;
                        if (lax >= f0 && lax <= f1 && need_e[lax]) {
                            perm_ext[p] = a.n[lax];
                            pre_st.maps[p] = make_embed_map(lax);
                            need_e[lax] = false;
                        } else {
                            perm_ext[p] = cur[lax];
                        }
                        pre_st.out_ext[p] = perm_ext[p];
                    }
                    for (int i = f0; i <= f1; ++i) cur[i] = a.n[i];
                    s.max_elems = std::max(s.max_elems, batch * prod(perm_ext, d));
                    s.steps.push_back(std::move(pre_st));

                    SchedStep fft_st;
                    fft_st.kind = SchedStep::kFft;
                    FftRunGeom& g = fft_st.fft;
                    g.f0 = d - rank;
                    g.f1 = d - 1;
                    g.rank = rank;
                    for (int i = f0; i <= f1; ++i) g.nn[i - f0] = int(a.n[i]);
                    g.box = box;
                    g.left = left * right;
                    g.right = 1;
                    g.stride = 1;
                    g.dist = int(box);
                    g.howmany = int(left * right);
                    g.loops = 1;
                    g.loop_stride = 0;
                    for (int p = 0; p < d; ++p) fft_st.in_ext[p] = fft_st.out_ext[p] = perm_ext[p];
                    s.steps.push_back(std::move(fft_st));

                    int64_t p_st[3] = {1, 1, 1};
                    int64_t p_vol = 1;
                    for (int p = d - 1; p >= 0; --p) {
                        p_st[p] = p_vol;
                        p_vol *= perm_ext[p];
                    }
                    int inv_p[3] = {0, 1, 2};
                    for (int p = 0; p < d; ++p) inv_p[perm[p]] = p;

                    SchedStep post_st;
                    post_st.kind = SchedStep::kRemap;
                    post_st.in_vol = p_vol;
                    for (int lax = 0; lax < d; ++lax) {
                        const int sp = inv_p[lax];
                        post_st.in_ext[lax] = perm_ext[lax];
                        post_st.in_stride[lax] = p_st[sp];
                        post_st.k_ax[lax] = lax;
                        if (lax >= f0 && lax <= f1 && need_r[lax]) {
                            post_st.out_ext[lax] = a.kout[lax];
                            post_st.maps[lax] = make_restrict_map(lax);
                            need_r[lax] = false;
                            cur[lax] = a.kout[lax];
                        } else {
                            post_st.out_ext[lax] = perm_ext[sp];
                        }
                    }
                    s.max_elems = std::max(s.max_elems, batch * prod(cur, d));
                    s.steps.push_back(std::move(post_st));
                } else {
                    std::vector<int32_t> maps[3];
                    int64_t ext[3] = {1, 1, 1};
                    bool embed = false;
                    for (int i = 0; i < d; ++i) {
                        ext[i] = cur[i];
                        if (i >= f0 && i <= f1 && need_e[i]) {
                            embed = true;
                            ext[i] = a.n[i];
                            maps[i] = make_embed_map(i);
                            need_e[i] = false;
                        }
                    }
                    if (embed) {
                        push_remap(ext, maps, fft_scale_pending ? fft_scale : 1.0);
                        fft_scale_pending = false;
                    }
                    SchedStep st;
                    st.kind = SchedStep::kFft;
                    FftRunGeom& g = st.fft;
                    g.f0 = f0; g.f1 = f1; g.rank = rank;
                    g.box = box;
                    for (int i = f0; i <= f1; ++i) g.nn[i - f0] = int(a.n[i]);
                    g.left = left;
                    g.right = right;
                    if (!fits_int({g.box, g.left, g.right}) || !fits_int_mul(g.box, g.right)) {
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

                    std::vector<int32_t> tmaps[3];
                    int64_t text[3] = {1, 1, 1};
                    bool take = false;
                    for (int i = 0; i < d; ++i) {
                        text[i] = cur[i];
                        if (i >= f0 && i <= f1 && need_r[i]) {
                            take = true;
                            text[i] = a.kout[i];
                            tmaps[i] = make_restrict_map(i);
                            need_r[i] = false;
                        }
                    }
                    if (take) {
                        push_remap(text, tmaps, fft_scale_pending ? fft_scale : 1.0);
                        fft_scale_pending = false;
                    }
                }
                f0 = f1 + 1;
            }
            if (fft_scale_pending) {
                std::vector<int32_t> empty_maps[3];
                push_remap(cur, empty_maps, fft_scale);
                fft_scale_pending = false;
            }
        }
    }

    // Assign exact buffer slots and scratch sizes: unit-stride kFft steps after step 0
    // run in-place (dst == src), halving L2 footprint and cutting Sphere->Box scratch to 0.75 V.
    for (size_t i = 1; i < s.steps.size(); ++i) {
        if (s.steps[i].kind == SchedStep::kFft && s.steps[i].fft.loops == 1) {
            s.steps[i].in_place = true;
        }
    }
    int last_oop = -1;
    for (int i = int(s.steps.size()) - 1; i >= 0; --i) {
        if (!s.steps[size_t(i)].in_place) { last_oop = i; break; }
    }
    int which = 0;
    for (size_t i = 0; i < s.steps.size(); ++i) {
        SchedStep& st = s.steps[i];
        if (st.in_place) {
            st.dst_slot = s.steps[i - 1].dst_slot;
        } else if (int(i) == last_oop) {
            st.dst_slot = -1;
        } else {
            st.dst_slot = which;
            s.buf_elems[which] = std::max(s.buf_elems[which], batch * prod(st.out_ext, d));
            which ^= 1;
        }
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
