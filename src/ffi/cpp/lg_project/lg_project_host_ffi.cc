// lg_project_host_ffi.cc -- CPU host leg of the fused shard-local little-group projector.
//
// Exact same XLA FFI target name ("lorrax_lg_project") and operand/attribute contract as
// lg_project_device_ffi.cc, compiled CUDA-free into liblorrax_ffi_host.so with OpenMP threading.
#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../common/ffi_helpers.h"

namespace lorrax_ffi::lg_project_host {

static constexpr double kPi = 3.141592653589793238462643383279502884;

static ffi::Error fail(const char* gate, const std::string& why,
                       ffi::ErrorCode code = ffi::ErrorCode::kInvalidArgument) {
    return ffi::Error(code, std::string("GATE ") + gate + ": " + why);
}

// Exact range-reduced (cos(pi*x), sin(pi*x)) so integer x yields exact (+/-1, 0) and
// half-integer x yields exact (0, +/-1), matching device sincospi to ~1 ulp.
static inline void host_sincospi(double x, double& s, double& c) {
    const double r = std::remainder(x, 2.0);
    if (r == 0.0) {
        c = 1.0; s = 0.0;
    } else if (r == 1.0 || r == -1.0) {
        c = -1.0; s = 0.0;
    } else if (r == 0.5) {
        c = 0.0; s = 1.0;
    } else if (r == -0.5) {
        c = 0.0; s = -1.0;
    } else {
        const double rad = kPi * r;
        s = std::sin(rad);
        c = std::cos(rad);
    }
}

template <typename Real>
static void run_host(
    const std::complex<Real>* plus,
    const std::complex<Real>* partner,
    int x_rank, int y_rank,
    const int* local_x, const int* local_y, const int* wraps,
    const int* op_offsets, const int* op_ids, const int* op_anti,
    const int* parent_mode, const double* parent_scale,
    const double* q_frac, const int* q2_int,
    std::complex<Real>* w_out, std::complex<Real>* wt_out,
    int64_t b, int64_t ml, int64_t nl, int64_t m_global, bool partner_transposed) {

    const int64_t x_off = static_cast<int64_t>(x_rank) * ml;
    const int64_t y_off = static_cast<int64_t>(y_rank) * nl;
    const int64_t tile = ml * nl;

    for (int64_t p = 0; p < b; ++p) {
        const int raw_mode = parent_mode[p];
        const int mode = raw_mode & 7;
        const bool skip_wt = (raw_mode & 8) != 0;
        const double scale = parent_scale[p];
        const std::complex<Real>* p_plus = plus + p * tile;
        const std::complex<Real>* p_part =
            (partner_transposed && (x_rank == y_rank)) ? p_plus : (partner + p * tile);
        std::complex<Real>* o_w = w_out + p * tile;
        std::complex<Real>* o_wt = wt_out + p * tile;

        if (mode == 3 || mode == 5) {
            const bool need_part = (mode == 5) || (!skip_wt);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < ml; ++i) {
                for (int64_t j = 0; j < nl; ++j) {
                    const int64_t dst = i * nl + j;
                    const double pr = static_cast<double>(p_plus[dst].real());
                    const double pi = static_cast<double>(p_plus[dst].imag());
                    if (mode == 3) {
                        o_w[dst] = {static_cast<Real>(pr), static_cast<Real>(pi)};
                        if (!skip_wt) {
                            const int64_t psrc = partner_transposed ? (j * ml + i) : dst;
                            o_wt[dst] = p_part[psrc];
                        }
                    } else {
                        const int64_t psrc = partner_transposed ? (j * ml + i) : dst;
                        const double tr = static_cast<double>(p_part[psrc].real());
                        const double ti = static_cast<double>(p_part[psrc].imag());
                        const std::complex<Real> avg(
                            static_cast<Real>(0.5 * (pr + tr)),
                            static_cast<Real>(0.5 * (pi + ti)));
                        o_w[dst] = avg;
                        if (!skip_wt) o_wt[dst] = avg;
                    }
                    (void)need_part;
                }
            }
            continue;
        }

        const int k_begin = op_offsets[p];
        const int k_end = op_offsets[p + 1];
        const int k_cnt = k_end - k_begin;

        if (mode == 2) {
            // Paired-TRIM trivial +1 phases: pre-sum S = plus + partner once per element.
            std::vector<double> sr(static_cast<size_t>(tile));
            std::vector<double> si(static_cast<size_t>(tile));
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < ml; ++i) {
                for (int64_t j = 0; j < nl; ++j) {
                    const int64_t dst = i * nl + j;
                    const int64_t psrc = partner_transposed ? (j * ml + i) : dst;
                    sr[static_cast<size_t>(dst)] =
                        static_cast<double>(p_plus[dst].real()) +
                        static_cast<double>(p_part[psrc].real());
                    si[static_cast<size_t>(dst)] =
                        static_cast<double>(p_plus[dst].imag()) +
                        static_cast<double>(p_part[psrc].imag());
                }
            }
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < ml; ++i) {
                std::vector<double> ar(static_cast<size_t>(nl), 0.0);
                std::vector<double> ai(static_cast<size_t>(nl), 0.0);
                for (int ko = 0; ko < k_cnt; ++ko) {
                    const int s = op_ids[k_begin + ko];
                    const int64_t row_s = static_cast<int64_t>(s) * m_global;
                    const int64_t lx = local_x[row_s + x_off + i];
                    const int* ly_row = local_y + row_s + y_off;
                    const double* sr_row = sr.data() + static_cast<size_t>(lx * nl);
                    const double* si_row = si.data() + static_cast<size_t>(lx * nl);
                    for (int64_t j = 0; j < nl; ++j) {
                        const int64_t ly = ly_row[j];
                        ar[static_cast<size_t>(j)] += sr_row[ly];
                        ai[static_cast<size_t>(j)] += si_row[ly];
                    }
                }
                for (int64_t j = 0; j < nl; ++j) {
                    const std::complex<Real> v(
                        static_cast<Real>(ar[static_cast<size_t>(j)] * scale),
                        static_cast<Real>(ai[static_cast<size_t>(j)] * scale));
                    o_w[i * nl + j] = v;
                    if (!skip_wt) o_wt[i * nl + j] = v;
                }
            }
            continue;
        }

        if (mode == 1) {
            // Paired-TRIM signed +/-1 phases: pre-sum S = plus + partner once + precompute sy.
            std::vector<double> sr(static_cast<size_t>(tile));
            std::vector<double> si(static_cast<size_t>(tile));
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < ml; ++i) {
                for (int64_t j = 0; j < nl; ++j) {
                    const int64_t dst = i * nl + j;
                    const int64_t psrc = partner_transposed ? (j * ml + i) : dst;
                    sr[static_cast<size_t>(dst)] =
                        static_cast<double>(p_plus[dst].real()) +
                        static_cast<double>(p_part[psrc].real());
                    si[static_cast<size_t>(dst)] =
                        static_cast<double>(p_plus[dst].imag()) +
                        static_cast<double>(p_part[psrc].imag());
                }
            }
            const int64_t q2_0 = q2_int[3 * p + 0];
            const int64_t q2_1 = q2_int[3 * p + 1];
            const int64_t q2_2 = q2_int[3 * p + 2];
            std::vector<double> sy_tab(static_cast<size_t>(k_cnt) * static_cast<size_t>(nl));
            for (int ko = 0; ko < k_cnt; ++ko) {
                const int s = op_ids[k_begin + ko];
                const int64_t row_s = static_cast<int64_t>(s) * m_global;
                double* sy_row = sy_tab.data() + static_cast<size_t>(ko) * static_cast<size_t>(nl);
                for (int64_t j = 0; j < nl; ++j) {
                    const int64_t gy = row_s + y_off + j;
                    const int64_t par = (static_cast<int64_t>(wraps[3 * gy + 0]) * q2_0 +
                                         static_cast<int64_t>(wraps[3 * gy + 1]) * q2_1 +
                                         static_cast<int64_t>(wraps[3 * gy + 2]) * q2_2) & 1LL;
                    sy_row[j] = par ? -1.0 : 1.0;
                }
            }
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < ml; ++i) {
                std::vector<double> ar(static_cast<size_t>(nl), 0.0);
                std::vector<double> ai(static_cast<size_t>(nl), 0.0);
                for (int ko = 0; ko < k_cnt; ++ko) {
                    const int s = op_ids[k_begin + ko];
                    const int64_t row_s = static_cast<int64_t>(s) * m_global;
                    const int64_t gx = row_s + x_off + i;
                    const int64_t lx = local_x[gx];
                    const int64_t par_x = (static_cast<int64_t>(wraps[3 * gx + 0]) * q2_0 +
                                           static_cast<int64_t>(wraps[3 * gx + 1]) * q2_1 +
                                           static_cast<int64_t>(wraps[3 * gx + 2]) * q2_2) & 1LL;
                    const double sx = par_x ? -1.0 : 1.0;
                    const int* ly_row = local_y + row_s + y_off;
                    const double* sy_row = sy_tab.data() + static_cast<size_t>(ko) * static_cast<size_t>(nl);
                    const double* sr_row = sr.data() + static_cast<size_t>(lx * nl);
                    const double* si_row = si.data() + static_cast<size_t>(lx * nl);
                    for (int64_t j = 0; j < nl; ++j) {
                        const int64_t ly = ly_row[j];
                        const double sgn = sx * sy_row[j];
                        ar[static_cast<size_t>(j)] += sgn * sr_row[ly];
                        ai[static_cast<size_t>(j)] += sgn * si_row[ly];
                    }
                }
                for (int64_t j = 0; j < nl; ++j) {
                    const std::complex<Real> v(
                        static_cast<Real>(ar[static_cast<size_t>(j)] * scale),
                        static_cast<Real>(ai[static_cast<size_t>(j)] * scale));
                    o_w[i * nl + j] = v;
                    if (!skip_wt) o_wt[i * nl + j] = v;
                }
            }
            continue;
        }

        // General path: mode 0 (general) and mode 4 (general + fixed_q_trs).
        const double q0 = q_frac[3 * p + 0];
        const double q1 = q_frac[3 * p + 1];
        const double q2 = q_frac[3 * p + 2];
        const bool fixed_trs = (mode == 4);

        std::vector<double> phyr_tab(static_cast<size_t>(k_cnt) * static_cast<size_t>(nl));
        std::vector<double> phyi_tab(static_cast<size_t>(k_cnt) * static_cast<size_t>(nl));
        for (int ko = 0; ko < k_cnt; ++ko) {
            const int s = op_ids[k_begin + ko];
            const int64_t row_s = static_cast<int64_t>(s) * m_global;
            double* pr_row = phyr_tab.data() + static_cast<size_t>(ko) * static_cast<size_t>(nl);
            double* pi_row = phyi_tab.data() + static_cast<size_t>(ko) * static_cast<size_t>(nl);
            for (int64_t j = 0; j < nl; ++j) {
                const int64_t gy = row_s + y_off + j;
                const double dot_y = q0 * static_cast<double>(wraps[3 * gy + 0])
                                   + q1 * static_cast<double>(wraps[3 * gy + 1])
                                   + q2 * static_cast<double>(wraps[3 * gy + 2]);
                host_sincospi(-2.0 * dot_y, pi_row[j], pr_row[j]);
            }
        }

#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < ml; ++i) {
            std::vector<double> wr(static_cast<size_t>(nl), 0.0);
            std::vector<double> wi(static_cast<size_t>(nl), 0.0);
            std::vector<double> wtr(static_cast<size_t>(nl), 0.0);
            std::vector<double> wti(static_cast<size_t>(nl), 0.0);
            for (int ko = 0; ko < k_cnt; ++ko) {
                const int s = op_ids[k_begin + ko];
                const int anti = op_anti[k_begin + ko];
                const int64_t row_s = static_cast<int64_t>(s) * m_global;
                const int64_t gx = row_s + x_off + i;
                const int64_t lx = local_x[gx];
                const double dot_x = q0 * static_cast<double>(wraps[3 * gx + 0])
                                   + q1 * static_cast<double>(wraps[3 * gx + 1])
                                   + q2 * static_cast<double>(wraps[3 * gx + 2]);
                double pxr = 1.0, pxi = 0.0;
                host_sincospi(2.0 * dot_x, pxi, pxr);
                const int* ly_row = local_y + row_s + y_off;
                const double* pyr_row = phyr_tab.data() + static_cast<size_t>(ko) * static_cast<size_t>(nl);
                const double* pyi_row = phyi_tab.data() + static_cast<size_t>(ko) * static_cast<size_t>(nl);
                const std::complex<Real>* plus_row = p_plus + lx * nl;
                for (int64_t j = 0; j < nl; ++j) {
                    const int64_t ly = ly_row[j];
                    const double pyr = pyr_row[j], pyi = pyi_row[j];
                    const double pr = std::fma(pxr, pyr, -(pxi * pyi));
                    const double pi = std::fma(pxr, pyi,   pxi * pyr);
                    const std::complex<Real> vp = plus_row[ly];
                    const std::complex<Real> vt = partner_transposed
                        ? p_part[ly * ml + lx]
                        : p_part[lx * nl + ly];
                    const double vpr = static_cast<double>(vp.real());
                    const double vpi = static_cast<double>(vp.imag());
                    const double vtr = static_cast<double>(vt.real());
                    const double vti = static_cast<double>(vt.imag());
                    const double tp_r = std::fma(pr, vpr, -(pi * vpi));
                    const double tp_i = std::fma(pr, vpi,   pi * vpr);
                    const double tt_r = std::fma(pr, vtr,   pi * vti);
                    const double tt_i = std::fma(pr, vti, -(pi * vtr));
                    const size_t ju = static_cast<size_t>(j);
                    if (fixed_trs) {
                        wr[ju] += tp_r; wi[ju] += tp_i;
                        wtr[ju] += tt_r; wti[ju] += tt_i;
                    } else if (!anti) {
                        wr[ju] += tp_r; wi[ju] += tp_i;
                        if (!skip_wt) { wtr[ju] += tt_r; wti[ju] += tt_i; }
                    } else {
                        wr[ju] += tt_r; wi[ju] += tt_i;
                        if (!skip_wt) { wtr[ju] += tp_r; wti[ju] += tp_i; }
                    }
                }
            }
            for (int64_t j = 0; j < nl; ++j) {
                const size_t ju = static_cast<size_t>(j);
                double ow_r = wr[ju] * scale, ow_i = wi[ju] * scale;
                double owt_r = wtr[ju] * scale, owt_i = wti[ju] * scale;
                if (fixed_trs) {
                    const double ar = 0.5 * (ow_r + owt_r);
                    const double ai = 0.5 * (ow_i + owt_i);
                    ow_r = owt_r = ar;
                    ow_i = owt_i = ai;
                }
                o_w[i * nl + j] = {static_cast<Real>(ow_r), static_cast<Real>(ow_i)};
                if (!skip_wt) o_wt[i * nl + j] = {static_cast<Real>(owt_r), static_cast<Real>(owt_i)};
            }
        }
    }
}

static ffi::Error Dispatch(
    ffi::AnyBuffer plus,
    ffi::AnyBuffer partner,
    ffi::BufferR0<ffi::S32> x_idx,
    ffi::BufferR0<ffi::S32> y_idx,
    ffi::BufferR2<ffi::S32> local_x,
    ffi::BufferR2<ffi::S32> local_y,
    ffi::BufferR3<ffi::S32> wraps,
    ffi::BufferR1<ffi::S32> op_offsets,
    ffi::BufferR1<ffi::S32> op_ids,
    ffi::BufferR1<ffi::S32> op_anti,
    ffi::BufferR1<ffi::S32> parent_mode,
    ffi::BufferR1<ffi::F64> parent_scale,
    ffi::BufferR2<ffi::F64> q_frac,
    ffi::BufferR2<ffi::S32> q2_int,
    ffi::Result<ffi::AnyBuffer> w_out,
    ffi::Result<ffi::AnyBuffer> wt_out,
    int64_t partner_transposed,
    std::string_view cubin_dir) {
    (void)cubin_dir;

    const auto bad = [](const std::string& why) { return fail("lg-project-operands", why); };
    const ffi::DataType dt = plus.element_type();
    if (dt != ffi::DataType::C128 && dt != ffi::DataType::C64) {
        return bad("want complex128 or complex64 operands");
    }
    if (partner.element_type() != dt || w_out->element_type() != dt || wt_out->element_type() != dt) {
        return bad("want matching complex dtype on plus, partner, w_out, wt_out");
    }
    const auto pd = plus.dimensions();
    const auto td = partner.dimensions();
    const auto od = w_out->dimensions();
    const auto otd = wt_out->dimensions();
    if (pd.size() != 3 || td.size() != 3 || od.size() != 3 || otd.size() != 3 ||
        pd[0] != td[0] || pd[1] != td[1] || pd[2] != td[2] ||
        pd[0] != od[0] || pd[1] != od[1] || pd[2] != od[2] ||
        pd[0] != otd[0] || pd[1] != otd[1] || pd[2] != otd[2]) {
        return bad("want matching 3D shapes (B, ml, nl) on plus, partner, w_out, wt_out");
    }
    const int64_t b = pd[0], ml = pd[1], nl = pd[2];
    if (b < 1 || ml < 1 || nl < 1) {
        return bad("want positive (B, ml, nl)");
    }
    if (partner_transposed && ml != nl) {
        return bad("partner_transposed=1 requires square local shards (ml == nl)");
    }
    const auto lxd = local_x.dimensions(), lyd = local_y.dimensions(), wd = wraps.dimensions();
    const int64_t n_used = lxd[0], m_global = lxd[1];
    if (n_used < 1 || m_global < ml || m_global < nl ||
        lyd[0] != n_used || lyd[1] != m_global ||
        wd[0] != n_used || wd[1] != m_global || wd[2] != 3) {
        return bad("want local_x/local_y (n_used, M) and wraps (n_used, M, 3) with M >= max(ml, nl)");
    }
    if (op_offsets.dimensions()[0] != b + 1 ||
        op_ids.dimensions()[0] < 1 || op_anti.dimensions()[0] != op_ids.dimensions()[0] ||
        parent_mode.dimensions()[0] != b || parent_scale.dimensions()[0] != b ||
        q_frac.dimensions()[0] != b || q_frac.dimensions()[1] != 3 ||
        q2_int.dimensions()[0] != b || q2_int.dimensions()[1] != 3) {
        return bad("CSR / per-parent table shape mismatch");
    }
    const int x_rank = *x_idx.typed_data();
    const int y_rank = *y_idx.typed_data();
    if (x_rank < 0 || y_rank < 0 ||
        static_cast<int64_t>(x_rank) * ml + ml > m_global ||
        static_cast<int64_t>(y_rank) * nl + nl > m_global) {
        return bad("shard indices (x_idx, y_idx) out of global centroid extent M");
    }

    if (dt == ffi::DataType::C128) {
        run_host<double>(
            static_cast<const std::complex<double>*>(plus.untyped_data()),
            static_cast<const std::complex<double>*>(partner.untyped_data()),
            x_rank, y_rank,
            local_x.typed_data(), local_y.typed_data(), wraps.typed_data(),
            op_offsets.typed_data(), op_ids.typed_data(), op_anti.typed_data(),
            parent_mode.typed_data(), parent_scale.typed_data(),
            q_frac.typed_data(), q2_int.typed_data(),
            static_cast<std::complex<double>*>(w_out->untyped_data()),
            static_cast<std::complex<double>*>(wt_out->untyped_data()),
            b, ml, nl, m_global, partner_transposed != 0);
    } else {
        run_host<float>(
            static_cast<const std::complex<float>*>(plus.untyped_data()),
            static_cast<const std::complex<float>*>(partner.untyped_data()),
            x_rank, y_rank,
            local_x.typed_data(), local_y.typed_data(), wraps.typed_data(),
            op_offsets.typed_data(), op_ids.typed_data(), op_anti.typed_data(),
            parent_mode.typed_data(), parent_scale.typed_data(),
            q_frac.typed_data(), q2_int.typed_data(),
            static_cast<std::complex<float>*>(w_out->untyped_data()),
            static_cast<std::complex<float>*>(wt_out->untyped_data()),
            b, ml, nl, m_global, partner_transposed != 0);
    }
    return ffi::Error::Success();
}

}  // namespace lorrax_ffi::lg_project_host

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LgProjectHostFfi, lorrax_ffi::lg_project_host::Dispatch,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()                  // plus (B, ml, nl)
        .Arg<xla::ffi::AnyBuffer>()                  // partner (B, ml, nl)
        .Arg<xla::ffi::BufferR0<xla::ffi::S32>>()    // x_idx
        .Arg<xla::ffi::BufferR0<xla::ffi::S32>>()    // y_idx
        .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()    // local_x (n_used, M)
        .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()    // local_y (n_used, M)
        .Arg<xla::ffi::BufferR3<xla::ffi::S32>>()    // wraps (n_used, M, 3)
        .Arg<xla::ffi::BufferR1<xla::ffi::S32>>()    // op_offsets (B + 1)
        .Arg<xla::ffi::BufferR1<xla::ffi::S32>>()    // op_ids (S_tot)
        .Arg<xla::ffi::BufferR1<xla::ffi::S32>>()    // op_anti (S_tot)
        .Arg<xla::ffi::BufferR1<xla::ffi::S32>>()    // parent_mode (B)
        .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()    // parent_scale (B)
        .Arg<xla::ffi::BufferR2<xla::ffi::F64>>()    // q_frac (B, 3)
        .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()    // q2_int (B, 3)
        .Ret<xla::ffi::AnyBuffer>()                  // w_out (B, ml, nl)
        .Ret<xla::ffi::AnyBuffer>()                  // wt_out (B, ml, nl)
        .Attr<int64_t>("partner_transposed")
        .Attr<std::string_view>("cubin_dir"));
