// kbox_rspace_ffi.cc -- the ROCM leg's k-box R-space modes of docs/architecture/kconv.md as
// run-time-compiled kernels on the k-box stage (kdft/kbox_rspace_kernel.h on cufft/kbox_stage.cuh,
// its line transform the O(N log N) mixed-radix Cooley-Tukey / Winograd / Rader FFT under hipRTC):
//
//   lorrax_kdft_kfft_klead_unfold    Y = scale * ifftn(U W~ Ur^dagger)               (mode 9)
//   lorrax_kdft_kconv_chi_unfold     acc += alpha * sum_ab conj(Gc') Gv' (+ c.c.)    (mode 11, C128 or F64 acc)
//   lorrax_kdft_kconv_chi_unfold_q   y[qsel] = sf * fftn(alpha[0] * chi_tau)[qsel]   (universal m11q, ns=1,2,4)
//   lorrax_kdft_kconv_chi_vertex     acc[ch] += the four-current channel traces      (mode 11, LRX_VTX)
//
// 100% ABI-backward-compatible with all existing ROCm handlers (KDftKfftKleadUnfoldFfi,
// KDftKconvChiUnfoldFfi, KDftKconvChiVertexFfi, lrx_kbox_rspace_prebuild).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "../common/c_abi.h"
#include "../common/ffi_helpers.h"
#include "../common/gpu_runtime.h"
#include "../common/leg.h"
#include "../common/rtc_build.h"
#include "../cufft/kbox_stage.cuh"          // the host half: the k-box launch rule (kbox_plan)
#include "generated/kbox_stage_src.h"       // the same file as text: the kernel's named header
#include "generated/kbox_rspace_src.h"

namespace lorrax_ffi::kbox_rspace {

static constexpr long long kLds = LRX_LEG_BLOCK_LDS;   // 64 KiB on ROCM (common/leg.h)
static constexpr int kAxisMaxWedge = 40;     // mode 9
static constexpr int kAxisMaxChi = 40;       // mode 11
static constexpr int kGridBlocksPerCu = 16;  // grid-stride: enough tiles in flight per CU
static constexpr int kWedgeSingleMinCols = 16;
static constexpr int kChiSingleMinLines = 96;
static constexpr int kPlaneMinCols = 16;
static constexpr int kPencilThreads = 256;
static constexpr int64_t kQScratchCap = 1LL << 30;     // 1 GiB cap for split-arm m11q

static ffi::Error fail(const char* gate, const std::string& why,
                       ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
    return ffi::Error(code, std::string("GATE ") + gate + ": " + why);
}

// The device structs of kbox_rspace_kernel.h, field for field.
struct UnfoldTab {
    const int *row, *trs, *lsrc, *rsrc;
    const double *mph, *nph, *spin, *spin_r;
    long long ml, nl;
    int conj_trs;
};
struct ChiArgs {
    const void *gv, *gvt, *gc, *gct;
    void* acc;
    const void* alpha;
    void* y;
    long long p0, npairs, pairs, my;
    int n_out;
    double si;
    unsigned long long vperm_l, vphase_l, vperm_r, vphase_r;
    int vna, vnb, vch0;
    const void* sgn_c;
    const void* live;
    int overwrite;
    const int* qsel;
    int nsel;
    double sf;
    void* qbuf;
};

// One image: single arm (fn), or split arm (plane fn, pencil fn2, optional ypass fn3,
// optional split m11q fused qplane+qsel fn_qp).
struct Built {
    rtc::Function fn = nullptr, fn2 = nullptr, fn3 = nullptr;
    rtc::Function fn_qp = nullptr;
    int arm = 0, tr = 0, threads = 0, threads2 = 0, try_ = 0, qtp = 1, m11f = 0;
    long long smem = 0, smem_y = 0, smem_q = 0;
};
// dev, mode, grid, ns, nsr, variant, live, arm_force
using Key = std::tuple<int, int, int, int, int, int, int, int, int, int>;
static std::mutex g_mu;
static std::map<Key, Built> g_cache;
static std::map<Key, std::string> g_fail;

struct ArmPlan {
    int arm = 0, trc = 0, threads = 0, threads2 = 0, try_ = 0, qtp = 1, m11f = 0;
    int bank_xor = 0, smem_spin = 0, zero_static = 0, minb = 1, qminb = 1, minw = 1;
    long long smem = 0, smem_y = 0, smem_q = 0;
};

static long long align16(long long n) { return ((n + 15) / 16) * 16; }

// True when n has any prime factor >= 11 (Rader prime butterfly in dft::bfly):
// factoring out {2, 3, 5, 7} leaves n > 1 iff a Rader prime factor is present.
static constexpr bool has_rader_factor(int n) {
    if (n <= 1) return false;
    while ((n % 2) == 0) n /= 2;
    while ((n % 3) == 0) n /= 3;
    while ((n % 5) == 0) n /= 5;
    while ((n % 7) == 0) n /= 7;
    return n > 1;
}

static std::string plan(int mode, int nkx, int nky, int nkz, int ns, int nsr, int variant, int force, ArmPlan* out) {
    const int ss = ns * nsr, operands = mode == 11 ? 2 : 1;
    const bool vtx = mode == 11 && ((variant & 2) != 0);
    const bool m11q = mode == 11 && ((variant & 4) != 0);
    const lrx_kbox::Geometry g{nkx, nky, nkz};
    const lrx_kbox::Plan kp = lrx_kbox::kbox_plan(nkx, nky, nkz, ss, operands, 16, kLds, 1, 1);
    const long long pinfo_b = (mode == 11 && !vtx) ? align16(static_cast<long long>(kp.tr) * 8) : 0;
    const bool single_fits = kp.arm == 0 && kp.tr >= 1 && kp.smem + pinfo_b <= kLds;
    const long long lines = static_cast<long long>(kp.tr) * ss * operands * nkx * nky * nkz /
                            std::max(nkx, std::max(nky, nkz));
    // For m11q, prefer single arm whenever a full pair fits LDS (zero scratch, single HBM pass).
    const bool single_rule = single_fits && (
        mode == 11 ? (m11q ? true : (2 * kp.smem <= kLds && lines >= kChiSingleMinLines))
                   : (kp.tr * ss >= kWedgeSingleMinCols));
    const int grp = ss * operands;
    int tile = static_cast<int>(std::max<long long>(1, kLds / (g.pr() * 16) / ss)) * ss;
    if (mode == 11 && tile >= grp) tile = (tile / grp) * grp;
    const bool split_fits = static_cast<long long>(tile) * g.pr() * 16 <= kLds;
    const bool three_ok = nkz > 1;
    // Account for fused lrx_kbox_m11_qplane's static tables (qx_list[NX], akz[NZ],
    // match_r[256], match_p[256]) and prefer half LDS (2 blocks/CU at 256 threads, minB=2)
    // whenever at least 1 column fits (e.g. 12^3: qtp=12 in 31.8 KiB <= 32 KiB).
    const long long q_static = align16(nkx) + align16(nkz) + 1024 + 512 + 64;
    const long long q_half = kLds / 2 - q_static;
    const long long q_full = kLds - q_static;
    const long long q_budget = (q_half >= g.pr() * 16) ? q_half : q_full;
    const int qtp = static_cast<int>(std::max<long long>(1, q_budget / (g.pr() * 16)));
    const long long smem_q = static_cast<long long>(qtp) * g.pr() * 16;
    const bool q_fits = (smem_q + q_static <= kLds);
    const int qminb = (smem_q + q_static <= kLds / 2) ? 2 : 1;
    if (force == 1 ? single_fits : force >= 2 ? !split_fits && single_rule : single_rule) {
        const long long nk = static_cast<long long>(nkx) * nky * nkz;
        const int max_axis = std::max({nkx, nky, nkz});
        const int use_m11f = (mode == 11 && !vtx && kp.smem + pinfo_b <= kLds) ? 1 : 0;
        ArmPlan ap{};
        ap.arm = 0;
        ap.trc = kp.tr * ss * operands;
        ap.threads = kp.threads;
        ap.qtp = qtp;
        ap.m11f = use_m11f;
        ap.qminb = qminb;
        ap.smem = kp.smem;
        ap.smem_q = smem_q;
        if (use_m11f) {
            // At NK==64 (4x4x4, 8x8x1, ...), unpadded BANK_XOR (RS=64 -> 1024 B/col) lifts ns=2
            // TPP=2 -> TPP=4 (exact 32 KiB -> 2 blocks/CU = 8 pairs/CU with zero static LDS via
            // wave64 __ballot spin tags) and ns=4 TPP=1 -> exact 32 KiB (2 blocks/CU).
            if (nk == 64) {
                const long long per_pair_xor = static_cast<long long>(grp) * 64 * 16;
                int tpp = static_cast<int>(std::max<long long>(1, (kLds / 2) / per_pair_xor));
                if (tpp > 12) tpp = 12;
                while (tpp > 1 && ((tpp * grp) % 8) != 0) --tpp;
                const int trc_xor = tpp * grp;
                if ((trc_xor % 8) == 0 && static_cast<long long>(trc_xor) * 64 * 16 <= kLds / 2) {
                    const long long bank_b = static_cast<long long>(trc_xor) * 64 * 16;
                    ap.trc = trc_xor;
                    ap.bank_xor = 1;
                    ap.threads = 256;
                    ap.minb = (max_axis <= 8) ? 2 : 1;
                    if (bank_b == kLds / 2) {
                        ap.zero_static = 1;
                        ap.smem = bank_b;
                    } else {
                        const long long pi_b = align16(static_cast<long long>(tpp) * 8);
                        const long long spin_b = 16LL * nk * ss;
                        const long long tag_b = align16(nk);
                        long long used = bank_b + pi_b;
                        if (used + spin_b <= kLds / 2) {
                            ap.smem_spin = 1;
                            used += spin_b;
                        } else if (used + tag_b <= kLds / 2) {
                            ap.smem_spin = 2;
                            used += tag_b;
                        }
                        ap.smem = used - pi_b;
                    }
                }
            } else {
                const long long occ_cap = (2 * (kp.smem + pinfo_b) <= kLds) ? (kLds / 2) : kLds;
                long long used = kp.smem + pinfo_b;
                const long long spin_b = 16LL * nk * ss;
                const long long tag_b = align16(nk);
                if (used + spin_b <= occ_cap) {
                    ap.smem_spin = 1;
                    used += spin_b;
                } else if (used + tag_b <= occ_cap) {
                    ap.smem_spin = 2;
                    used += tag_b;
                }
                ap.smem = used - pinfo_b;
                ap.minb = (used <= kLds / 2 && ap.threads <= 512 && max_axis <= 8) ? 2 : 1;
            }
        } else {
            ap.minb = (kp.smem <= kLds / 2 && kp.threads <= 512 && max_axis <= 8) ? 2 : 1;
        }
        *out = ap;
        return "";
    }
    // gfx90a-register-calibrated 3-tier plane thread count:
    //   1024 threads (4 waves/SIMD, <=128 VGPR ceiling): smooth axes max(ny,nz) <= 12 (no Rader).
    //    512 threads (2 waves/SIMD, <=256 VGPR ceiling): smooth composite axes <= 16 (no Rader).
    //    256 threads (1 wave/SIMD,  unconstrained):      Rader prime factors (>=11) or axes > 16.
    const int max_yz = std::max(nky, nkz);
    const int threads = (ss <= 4 && max_yz <= 12 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 1024
        : (ss <= 4 && max_yz <= 16 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 512
        : 256;
    const bool three = three_ok && (force == 4 || (force != 3 && (!split_fits || tile < kPlaneMinCols)));
    if (three) {
        const long long zl = (nkz | 1) * 16, yl = (nky | 1) * 16;
        int zt = static_cast<int>(std::max<long long>(1, kLds / zl / ss)) * ss;
        if (mode == 11 && zt >= grp) zt = (zt / grp) * grp;
        const int yt = static_cast<int>(std::max<long long>(1, kLds / yl));
        if (zt * zl <= kLds && yt * yl <= kLds && (!m11q || q_fits)) {
            ArmPlan ap{};
            ap.arm = 2; ap.trc = zt; ap.threads = threads; ap.threads2 = kPencilThreads;
            ap.try_ = yt; ap.qtp = qtp; ap.qminb = qminb;
            ap.smem = zt * zl; ap.smem_y = yt * yl; ap.smem_q = smem_q;
            ap.minw = std::clamp((ap.smem <= kLds / 2) ? (2 * threads / 256) : (threads / 256), 1, 4);
            *out = ap;
            return "";
        }
    }
    if (split_fits && (!m11q || q_fits)) {
        ArmPlan ap{};
        ap.arm = 1; ap.trc = tile; ap.threads = threads; ap.threads2 = kPencilThreads;
        ap.qtp = qtp; ap.qminb = qminb;
        ap.smem = static_cast<long long>(tile) * g.pr() * 16; ap.smem_q = smem_q;
        ap.minw = std::clamp((ap.smem <= kLds / 2) ? (2 * threads / 256) : (threads / 256), 1, 4);
        *out = ap;
        return "";
    }
    std::ostringstream os;
    os << "got k-grid (" << nkx << "," << nky << "," << nkz << ") ns=" << ns;
    if (mode == 9) os << " nsr=" << nsr;
    os << ", whose split plane tile of one spin group (" << ss << " columns of a padded (ky, kz) plane) needs "
       << static_cast<long long>(tile) * g.pr() * 16 << " B; want it in a block's " << kLds / 1024
       << " KiB of LDS; the router keeps such grids on XLA (ffi.fft."
       << (mode == 11 ? "kdft_kbox_chi_refusal" : "kdft_kbox_wedge_refusal") << ")";
    return os.str();
}

static int arm_override() {
    const char* v = std::getenv("LORRAX_KDFT_KBOX_ARM");
    if (!v) return 0;
    const std::string s(v);
    return s == "single" ? 1 : s == "split" ? 2 : s == "split2" ? 3 : s == "split3" ? 4 : 0;
}

// variant: mode 11 bit 0 complete, bit 1 vtx (LRX_VTX), bit 2 m11q (LRX_M11Q), bit 3 acc_f64 (LRX_ACC_F64).
static ffi::Error build(int mode, int nkx, int nky, int nkz, int ns, int nsr, int variant, bool live,
                        std::string_view cache_dir, const Built** out) {
    int dev = 0;
    LORRAX_GPU_CHECK(lrx::gpu::get_device(&dev));
    const int force = arm_override();
    const Key key{dev, mode, nkx, nky, nkz, ns, nsr, variant, live ? 1 : 0, force};
    std::lock_guard<std::mutex> lock(g_mu);
    if (auto it = g_cache.find(key); it != g_cache.end()) { *out = &it->second; return ffi::Error::Success(); }
    if (auto it = g_fail.find(key); it != g_fail.end()) return fail("kdft-kbox-build", "(cached failure) " + it->second);
    ArmPlan ap{};
    if (std::string why = plan(mode, nkx, nky, nkz, ns, nsr, variant, force, &ap); !why.empty())
        return fail("kdft-kbox-residency", why, ffi::ErrorCode::kInvalidArgument);
    std::string arch;
    LORRAX_GPU_CHECK(lrx::gpu::device_arch(dev, &arch));

    const bool m11q = mode == 11 && ((variant & 4) != 0);
    const bool acc_f64 = mode == 11 && ((variant & 8) != 0);

    rtc::Program prog;
    prog.src = kKernelSrc;
    prog.name = "lrx_kbox_rspace";
    const char* base = mode == 11 ? "lrx_kbox_m11" : "lrx_kbox_m9";
    static const char* const kPencil[2] = {"lrx_kbox_m9_pencil", "lrx_kbox_m11_pencil"};
    static const char* const kPlane[2] = {"lrx_kbox_m9_plane", "lrx_kbox_m11_plane"};
    static const char* const kYpass[2] = {"lrx_kbox_m9_ypass", "lrx_kbox_m11_ypass"};
    prog.kernel = ap.arm == 0 ? base : kPlane[mode == 11];
    if (ap.arm == 1) prog.entries = {kPencil[mode == 11]};
    if (ap.arm == 2) prog.entries = {kPencil[mode == 11], kYpass[mode == 11]};
    if (ap.arm >= 1 && m11q) {
        prog.entries.push_back("lrx_kbox_m11_qplane");
    }
    prog.headers = {{lorrax_ffi::kbox::kHeaderName, lorrax_ffi::kbox::kHeaderSrc}};
    prog.defs = {rtc::kOptOption, "-std=c++17", rtc::arch_option(arch), "-DLRX_MODE=" + std::to_string(mode),
                 "-DLRX_NX=" + std::to_string(nkx), "-DLRX_NY=" + std::to_string(nky),
                 "-DLRX_NZ=" + std::to_string(nkz), "-DLRX_NS=" + std::to_string(ns),
                 "-DLRX_NSR=" + std::to_string(nsr), "-DLRX_TR=" + std::to_string(ap.trc),
                 "-DLRX_NT=" + std::to_string(ap.threads), "-DLRX_MINB=" + std::to_string(ap.minb),
                 "-DLRX_MINW=" + std::to_string(ap.minw), "-DLRX_QMINB=" + std::to_string(ap.qminb),
                 "-DLRX_BANK_XOR=" + std::to_string(ap.bank_xor),
                 "-DLRX_M11F_SMEM_SPIN=" + std::to_string(ap.smem_spin),
                 "-DLRX_M11F_ZERO_STATIC_LDS=" + std::to_string(ap.zero_static),
                 std::string("-DLRX_LIVE=") + (live ? "1" : "0")};
    if (ap.arm >= 1) {
        prog.defs.push_back("-DLRX_ARM=" + std::to_string(ap.arm));
        prog.defs.push_back("-DLRX_NT2=" + std::to_string(ap.threads2));
    }
    if (ap.arm == 2) prog.defs.push_back("-DLRX_TRY=" + std::to_string(ap.try_));
    if (mode == 11) {
        prog.defs.push_back("-DLRX_COMPLETE=" + std::to_string(variant & 1));
        prog.defs.push_back("-DLRX_VTX=" + std::to_string((variant >> 1) & 1));
        prog.defs.push_back("-DLRX_M11F=" + std::to_string(ap.m11f));
        prog.defs.push_back("-DLRX_M11Q=" + std::to_string(m11q ? 1 : 0));
        prog.defs.push_back("-DLRX_ACC_F64=" + std::to_string(acc_f64 ? 1 : 0));
        if (ap.arm >= 1 && m11q) prog.defs.push_back("-DLRX_QTP=" + std::to_string(ap.qtp));
    }
    prog.extra_key = "kbox-rspace-v3";
    const std::string key_hex = rtc::hex16(rtc::key(prog, nullptr));
    const std::string dir(cache_dir);
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/kbox_m" << mode << (ap.arm == 1 ? "s" : ap.arm == 2 ? "s3" : (ap.m11f ? "f" : ""))
             << "_" << nkx << "x" << nky << "x" << nkz << "_ns" << ns;
        if (mode == 9) name << "x" << nsr;
        if (mode == 11 && (variant & 1)) name << "_c";
        if (mode == 11 && (variant & 2)) name << "_v";
        if (mode == 11 && m11q) name << "_q";
        if (mode == 11 && acc_f64) name << "_f64";
        name << (live ? "_live" : "") << "_" << rtc::arch_tag(arch) << "_" << key_hex << rtc::kImageExt;
        path = name.str();
    }
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &err)) {
        g_fail.emplace(key, where + " -- " + err);
        return fail("kdft-kbox-build", where + " -- " + err);
    }
    if (!img.from_disk)
        std::fprintf(stderr, "[kconv_kbox] " LRX_RTC_API " %s mode=%d kgrid=(%d,%d,%d) ns=%d nsr=%d variant=%d%s %s"
                     " arm=%s tr=%d threads=%d/%d lds=%lld B in %.1f ms%s\n",
                     img.rebuilt_bad ? "rebuilt (cached image refused)" : "built", mode, nkx, nky, nkz, ns, nsr,
                     variant, live ? " live" : "", arch.c_str(),
                     ap.arm == 2 ? "split3" : ap.arm ? "split" : (ap.m11f ? "m11f" : "single"),
                     ap.trc, ap.threads, ap.threads2, ap.smem, img.ms, img.stored ? " (stored)" : "");
    Built b;
    b.fn = img.fn;
    size_t idx = 0;
    if (ap.arm >= 1) {
        const size_t need = static_cast<size_t>(ap.arm) + (m11q ? 1u : 0u);
        if (img.fns.size() != need) {
            g_fail.emplace(key, "split arm entry count mismatch");
            return fail("kdft-kbox-build", "split arm entry count mismatch");
        }
        b.fn2 = img.fns[idx++];
        if (!b.fn2) return fail("kdft-kbox-build", "split pencil entry missing");
        if (ap.arm == 2) {
            b.fn3 = img.fns[idx++];
            if (!b.fn3) return fail("kdft-kbox-build", "split ypass entry missing");
        }
        if (m11q) {
            b.fn_qp = img.fns[idx++];
            if (!b.fn_qp)
                return fail("kdft-kbox-build", "split m11q qplane entry missing");
        }
    }
    b.try_ = ap.try_;
    b.qtp = ap.qtp;
    b.m11f = ap.m11f;
    b.smem_y = ap.smem_y;
    b.smem_q = ap.smem_q;
    b.arm = ap.arm;
    b.tr = ap.trc;
    b.threads = ap.threads;
    b.threads2 = ap.threads2;
    b.smem = ap.smem;
    *out = &g_cache.emplace(key, b).first->second;
    return ffi::Error::Success();
}

static ffi::Error launch_fn(rtc::Function fn, long long blocks, int threads, long long smem, lrx::gpu::Stream stream,
                            void** args) {
    const long long grid_cap = static_cast<long long>(lrx::gpu::current_device_multiprocessor_count()) * kGridBlocksPerCu;
    blocks = std::max(1LL, std::min<long long>(blocks, grid_cap));
    const rtc::Result r = rtc::driver_api().LaunchKernel(
        fn, static_cast<unsigned>(blocks), 1, 1, static_cast<unsigned>(threads), 1, 1, static_cast<unsigned>(smem),
        reinterpret_cast<rtc::Stream>(stream), args, nullptr);
    if (r != rtc::kOk) return fail("kdft-kbox-launch", LRX_MODULE_API "ModuleLaunchKernel: " + rtc::err_string(r));
    return ffi::Error::Success();
}

static ffi::Error launch(const Built* b, long long ncols, lrx::gpu::Stream stream, void** args) {
    return launch_fn(b->fn, (ncols + b->tr - 1) / b->tr, b->threads, b->smem, stream, args);
}

static ffi::Error launch_plane(const Built* b, int nkx, int nky, int nkz, long long ncols, lrx::gpu::Stream stream,
                               void** args) {
    if (b->arm == 1) return launch_fn(b->fn, nkx * ((ncols + b->tr - 1) / b->tr), b->threads, b->smem, stream, args);
    FFI_RETURN_IF_ERROR(launch_fn(b->fn, static_cast<long long>(nkx) * nky * ((ncols + b->tr - 1) / b->tr),
                                  b->threads, b->smem, stream, args));
    return launch_fn(b->fn3, nkx * ((nkz * ncols + b->try_ - 1) / b->try_), b->threads, b->smem_y, stream, args);
}

static bool is(ffi::AnyBuffer x, ffi::DataType t, std::initializer_list<int64_t> dims) {
    auto d = x.dimensions();
    return x.element_type() == t && d.size() == dims.size() && std::equal(d.begin(), d.end(), dims.begin());
}

static ffi::Error axis_ok(int64_t nkx, int64_t nky, int64_t nkz, int max_axis) {
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > max_axis || nky > max_axis || nkz > max_axis)
        return fail("kdft-axis", "want every k axis in [1, " + std::to_string(max_axis) + "] (mixed-radix FFT); the "
                    "router keeps longer axes on XLA", ffi::ErrorCode::kInvalidArgument);
    return ffi::Error::Success();
}

static ffi::Error live_of(ffi::RemainingArgs rest, ffi::AnyBuffer* buf, const ffi::AnyBuffer** live) {
    auto bad = [](const std::string& why) { return fail("kdft-kbox-operands", why, ffi::ErrorCode::kInvalidArgument); };
    *live = nullptr;
    if (rest.size() > 1) return bad("want at most one trailing operand: live s32 [2]");
    if (rest.size() == 1) {
        auto l = rest.get<ffi::AnyBuffer>(0);
        if (l.has_error()) return bad("live: not a buffer");
        *buf = *l;
        if (buf->element_type() != ffi::DataType::S32 || buf->element_count() != 2)
            return bad("want live s32 [2]: the window rows [lo, hi) of a padded pass");
        *live = buf;
    }
    return ffi::Error::Success();
}

// ---- mode 9 ---------------------------------------------------------------------------------
static ffi::Error KleadUnfoldFft(lrx::gpu::Stream stream, ffi::AnyBuffer Wp, ffi::AnyBuffer Wt, ffi::AnyBuffer row,
                                 ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph,
                                 ffi::AnyBuffer nph, ffi::AnyBuffer spin_l, ffi::AnyBuffer spin_r,
                                 ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> Y, int64_t nkx, int64_t nky,
                                 int64_t nkz, double scale, int64_t conj_trs, std::string_view cubin_dir) {
    auto bad = [](const std::string& why) { return fail("kdft-kbox-operands", why, ffi::ErrorCode::kInvalidArgument); };
    ffi::AnyBuffer live_buf = Wp;
    const ffi::AnyBuffer* live = nullptr;
    FFI_RETURN_IF_ERROR(live_of(rest, &live_buf, &live));
    FFI_RETURN_IF_ERROR(axis_ok(nkx, nky, nkz, kAxisMaxWedge));
    const int64_t nk = nkx * nky * nkz;
    const auto wd = Wp.dimensions(), ld = spin_l.dimensions(), rd = spin_r.dimensions();
    if (wd.size() != 3 || ld.size() != 3 || rd.size() != 3)
        return bad("want Wp (n_parent, ml, nl), spin_l (nk, nl_s, nl_s) and spin_r (nk, nr_s, nr_s)");
    const int64_t np = wd[0], ml = wd[1], nl = wd[2], nsl = ld[1], nsr = rd[1];
    const auto C = ffi::DataType::C128, I = ffi::DataType::S32;
    if (nsl < 1 || nsl > 4 || nsr < 1 || nsr > 4 || ml % nsl || nl % nsr || np < 1 ||
        (conj_trs != 0 && conj_trs != 1) || !is(Wp, C, {np, ml, nl}) || !is(Wt, C, {np, ml, nl}) ||
        !is(row, I, {nk}) || !is(trs, I, {nk}) || !is(lsrc, I, {nk, ml}) || !is(rsrc, I, {nk, nl}) ||
        !is(mph, C, {nk, ml}) || !is(nph, C, {nk, nl}) || !is(spin_l, C, {nk, nsl, nsl}) ||
        !is(spin_r, C, {nk, nsr, nsr}) || !is(*Y, C, {nk, ml, nl}))
        return bad("want c128 Wp=Wt (np,ml,nl); s32 row,trs (nk), lsrc (nk,ml), rsrc (nk,nl); c128 mph (nk,ml), "
                   "nph (nk,nl), spin_l (nk,nl_s,nl_s), spin_r (nk,nr_s,nr_s) with nl_s, nr_s in [1,4]; "
                   "Y (nk,ml,nl); conj_trs 0|1");
    const int64_t pairs = (ml / nsl) * (nl / nsr);
    if (pairs == 0) return ffi::Error::Success();
    const Built* b = nullptr;
    FFI_RETURN_IF_ERROR(build(9, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                              static_cast<int>(nsl), static_cast<int>(nsr), 0, live != nullptr, cubin_dir, &b));
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin_l.untyped_data()),
                spin_r.untyped_data() == spin_l.untyped_data() ? nullptr : static_cast<const double*>(spin_r.untyped_data()),
                ml, nl, static_cast<int>(conj_trs)};
    const void* wpp = Wp.untyped_data();
    const void* wtp = Wt.untyped_data();
    void* yp = Y->untyped_data();
    double sc = scale;
    const void* livep = live ? live->untyped_data() : nullptr;
    void* args[] = {&wpp, &wtp, &yp, &t, &sc, &livep};
    const long long ncols = pairs * nsl * nsr;
    if (b->arm == 0) return launch(b, ncols, stream, args);
    FFI_RETURN_IF_ERROR(launch_plane(b, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz), ncols,
                                     stream, args));
    return launch_fn(b->fn2, (nky * nkz * ncols + b->threads2 - 1) / b->threads2, b->threads2, 0, stream, args);
}

// ---- mode 11 --------------------------------------------------------------------------------
static bool pack_vertex(const int64_t* perm, const int64_t* phase, int64_t ns, const char* side,
                        unsigned long long* pp, unsigned long long* hp, std::string* why) {
    unsigned seen = 0;
    *pp = 0;
    *hp = 0;
    for (int64_t i = 0; i < ns; ++i) {
        if (perm[i] < 0 || perm[i] >= ns || phase[i] < 0 || phase[i] > 3 || (seen & (1u << perm[i]))) {
            *why = std::string(side) + " perm must be a permutation of [0,ns) and phase codes in [0,3]";
            return false;
        }
        seen |= 1u << perm[i];
        *pp |= static_cast<unsigned long long>(perm[i]) << (4 * i);
        *hp |= static_cast<unsigned long long>(phase[i]) << (2 * i);
    }
    return true;
}

static ffi::Error ChiImpl(lrx::gpu::Stream stream, ffi::ScratchAllocator* scratch, int64_t scratch_bytes,
                          ffi::AnyBuffer Gv, ffi::AnyBuffer Gvt, ffi::AnyBuffer Gc, ffi::AnyBuffer Gct,
                          ffi::AnyBuffer row, ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc,
                          ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha,
                          ffi::AnyBuffer acc_in, const ffi::AnyBuffer* sgn_c, const ffi::AnyBuffer* live,
                          ffi::Result<ffi::AnyBuffer> acc, int64_t nkx, int64_t nky, int64_t nkz, double si,
                          int64_t conj_trs, int64_t complete, ffi::Span<const int64_t> perm_l,
                          ffi::Span<const int64_t> phase_l, ffi::Span<const int64_t> perm_r,
                          ffi::Span<const int64_t> phase_r, int64_t na, int64_t nb, std::string_view cubin_dir) {
    auto bad = [](const std::string& why) { return fail("kdft-kbox-operands", why, ffi::ErrorCode::kInvalidArgument); };
    FFI_RETURN_IF_ERROR(axis_ok(nkx, nky, nkz, kAxisMaxChi));
    const int64_t nk = nkx * nky * nkz;
    const auto gd = Gv.dimensions(), sd = spin.dimensions(), od = acc->dimensions();
    if (gd.size() != 3 || sd.size() != 3 || od.size() != 4)
        return bad("want Gv (n_parent, ml, nl), spin (nk, ns, ns) and acc (n_out, nk, mx, my)");
    const bool vtx = na > 0 || nb > 0;
    if (vtx && (na < 1 || nb < 1 || na > 3 || nb > 3 || complete != 0))
        return bad("want vertex counts na, nb in [1, 3] (or both 0) and no static completion with vertices");
    const int64_t n_ch = vtx ? na * nb : 1;
    if (od[0] % n_ch) return bad("want acc planes = na * nb * n_out");
    const int64_t np = gd[0], ml = gd[1], nl = gd[2], ns = sd[1], n_out = od[0] / n_ch;
    const auto C = ffi::DataType::C128, F = ffi::DataType::F64, I = ffi::DataType::S32;
    const ffi::DataType acc_dt = acc->element_type();
    const bool acc_f64 = (acc_dt == F);
    if (acc_dt != C && !(acc_f64 && complete == 1 && !vtx))
        return bad("want acc c128 (or f64 when complete=1 and non-vertex)");
    const bool overwrite = (!vtx && acc_in.dimensions().size() == 1 && acc_in.dimensions()[0] == 1 &&
                            acc_in.element_type() == acc_dt);
    if ((ns != 1 && ns != 2 && ns != 4) || ml % ns || nl % ns || np < 1 || n_out < 1 ||
        (conj_trs != 0 && conj_trs != 2) || (complete != 0 && complete != 1) || !is(Gv, C, {np, ml, nl}) ||
        !is(Gvt, C, {np, ml, nl}) || !is(Gc, C, {np, ml, nl}) || !is(Gct, C, {np, ml, nl}) || !is(row, I, {nk}) ||
        !is(trs, I, {nk}) || !is(lsrc, I, {nk, ml}) || !is(rsrc, I, {nk, nl}) || !is(mph, C, {nk, ml}) ||
        !is(nph, C, {nk, nl}) || !is(spin, C, {nk, ns, ns}) || !is(alpha, acc_dt, {n_out}) ||
        (!overwrite && !is(acc_in, acc_dt, {n_ch * n_out, nk, ml / ns, nl / ns})) ||
        !is(*acc, acc_dt, {n_ch * n_out, nk, ml / ns, nl / ns}))
        return bad("want c128 Gv=Gvt=Gc=Gct (np,ml,nl); s32 row,trs (nk), lsrc (nk,ml), rsrc (nk,nl); c128 mph "
                   "(nk,ml), nph (nk,nl), spin (nk,ns,ns); matching alpha (n_out,), acc (n_ch*n_out,nk,ml/ns,nl/ns) "
                   "c128 (or f64 with complete=1); conj_trs 0|2; complete 0|1");
    if (sgn_c && !is(*sgn_c, F, {nk})) return bad("want the Gc sign (nk,) f64");
    unsigned long long vpl = 0, vhl = 0, vpr = 0, vhr = 0;
    if (vtx) {
        std::string why;
        auto pack = [&](ffi::Span<const int64_t> perm, ffi::Span<const int64_t> phase, int64_t count, const char* side,
                        unsigned long long* pp, unsigned long long* hp) {
            if (perm.size() != static_cast<size_t>(count * ns) || phase.size() != static_cast<size_t>(count * ns)) {
                why = std::string(side) + " perm/phase lengths != (vertices * ns)";
                return false;
            }
            const std::vector<int64_t> pv(perm.begin(), perm.end()), hv(phase.begin(), phase.end());
            for (int64_t i = 0; i < count; ++i) {
                unsigned long long p1 = 0, h1 = 0;
                if (!pack_vertex(pv.data() + i * ns, hv.data() + i * ns, ns, side, &p1, &h1, &why)) return false;
                *pp |= p1 << (16 * i);
                *hp |= h1 << (8 * i);
            }
            return true;
        };
        if (!pack(perm_l, phase_l, na, "left", &vpl, &vhl) || !pack(perm_r, phase_r, nb, "right", &vpr, &vhr))
            return bad(why);
    }
    const int64_t my = nl / ns, pairs = (ml / ns) * my;
    if (!overwrite && acc->untyped_data() != acc_in.untyped_data())
        LORRAX_GPU_CHECK(lrx::gpu::memcpy_async(acc->untyped_data(), acc_in.untyped_data(), acc_in.size_bytes(),
                                                lrx::gpu::kDeviceToDevice, stream));
    if (pairs == 0) return ffi::Error::Success();
    const Built* b = nullptr;
    const int variant = static_cast<int>(complete) + (vtx ? 2 : 0) + (acc_f64 ? 8 : 0);
    FFI_RETURN_IF_ERROR(build(11, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                              static_cast<int>(ns), static_cast<int>(ns), variant, live != nullptr, cubin_dir, &b));
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin.untyped_data()), nullptr, ml, nl, static_cast<int>(conj_trs)};
    ChiArgs a{Gv.untyped_data(), Gvt.untyped_data(), Gc.untyped_data(), Gct.untyped_data(), acc->untyped_data(),
              alpha.untyped_data(), nullptr, 0, pairs, pairs, my, static_cast<int>(n_out), si, vpl, vhl, vpr, vhr,
              static_cast<int>(vtx ? na : 0), static_cast<int>(vtx ? nb : 0), 0,
              sgn_c ? sgn_c->untyped_data() : nullptr, live ? live->untyped_data() : nullptr,
              overwrite ? 1 : 0, nullptr, 0, 1.0, nullptr};
    void* args[] = {&a, &t};
    const long long grp = 2 * ns * ns;
    if (b->arm == 0) return launch(b, pairs * grp, stream, args);
    if (overwrite && live != nullptr)
        LORRAX_GPU_CHECK(lrx::gpu::memset_async(acc->untyped_data(), 0, acc->size_bytes(), stream));
    const long long per_pair = nk * grp * 16;
    const long long chunk = std::max(1LL, std::min<long long>(pairs, std::max<int64_t>(scratch_bytes, 0) / per_pair));
    std::optional<void*> y = scratch->Allocate(static_cast<size_t>(chunk * per_pair));
    if (!y.has_value())
        return fail("kdft-kbox-chi-scratch", "got a refused " + std::to_string(chunk * per_pair) + " B intermediate (" +
                    std::to_string(chunk) + " pairs) from XLA's scratch allocator for mode 11's split arm; fix: a "
                    "smaller scratch_bytes", ffi::ErrorCode::kResourceExhausted);
    a.y = *y;
    for (long long p0 = 0; p0 < pairs; p0 += chunk) {
        a.p0 = p0;
        a.npairs = std::min(chunk, pairs - p0);
        FFI_RETURN_IF_ERROR(launch_plane(b, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                                         a.npairs * grp, stream, args));
        const long long per_block = b->threads2 / grp;
        const long long items = nky * nkz * ((a.npairs + per_block - 1) / per_block);
        for (int64_t c0 = 0; c0 < n_ch; c0 += grp) {
            a.vch0 = static_cast<int>(c0);
            FFI_RETURN_IF_ERROR(launch_fn(b->fn2, items, b->threads2, 0, stream, args));
        }
    }
    return ffi::Error::Success();
}

// Universal m11q (ns = 1, 2, 4; single or split arm; alpha C128 or F64 when complete=1).
static ffi::Error ChiUnfoldQ(lrx::gpu::Stream stream, ffi::ScratchAllocator scratch,
                             ffi::AnyBuffer Gv, ffi::AnyBuffer Gvt, ffi::AnyBuffer Gc, ffi::AnyBuffer Gct,
                             ffi::AnyBuffer row, ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc,
                             ffi::AnyBuffer mph, ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha,
                             ffi::AnyBuffer qsel, ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> y_out,
                             int64_t nkx, int64_t nky, int64_t nkz, double si, double sf, int64_t conj_trs,
                             int64_t complete, std::string_view cubin_dir) {
    auto bad = [](const std::string& why) { return fail("kdft-kbox-operands", why, ffi::ErrorCode::kInvalidArgument); };
    ffi::AnyBuffer live_buf = Gv;
    const ffi::AnyBuffer* live = nullptr;
    FFI_RETURN_IF_ERROR(live_of(rest, &live_buf, &live));
    FFI_RETURN_IF_ERROR(axis_ok(nkx, nky, nkz, kAxisMaxChi));
    const int64_t nk = nkx * nky * nkz;
    const auto gd = Gv.dimensions(), sd = spin.dimensions(), qd = qsel.dimensions();
    if (gd.size() != 3 || sd.size() != 3 || qd.size() != 1 || qd[0] < 1)
        return bad("want Gv (n_parent, ml, nl), spin (nk, ns, ns) and qsel (nsel,) s32");
    const int64_t np = gd[0], ml = gd[1], nl = gd[2], ns = sd[1], nsel = qd[0];
    const auto C = ffi::DataType::C128, F = ffi::DataType::F64, I = ffi::DataType::S32;
    const bool alpha_f64 = (alpha.element_type() == F);
    if (alpha.element_type() != C && !(alpha_f64 && complete == 1))
        return bad("want alpha (1,) c128 (or f64 when complete=1)");
    if ((ns != 1 && ns != 2 && ns != 4) || ml % ns || nl % ns || np < 1 ||
        (conj_trs != 0 && conj_trs != 2) || (complete != 0 && complete != 1) || !is(Gv, C, {np, ml, nl}) ||
        !is(Gvt, C, {np, ml, nl}) || !is(Gc, C, {np, ml, nl}) || !is(Gct, C, {np, ml, nl}) || !is(row, I, {nk}) ||
        !is(trs, I, {nk}) || !is(lsrc, I, {nk, ml}) || !is(rsrc, I, {nk, nl}) || !is(mph, C, {nk, ml}) ||
        !is(nph, C, {nk, nl}) || !is(spin, C, {nk, ns, ns}) || !is(alpha, alpha.element_type(), {1}) ||
        !is(qsel, I, {nsel}) || !is(*y_out, C, {1, nsel, ml / ns, nl / ns}))
        return bad("invalid m11q operand shapes or dtypes");
    const int64_t my = nl / ns, pairs = (ml / ns) * my;
    if (pairs == 0) return ffi::Error::Success();
    const Built* b = nullptr;
    const int variant = static_cast<int>(complete) + 4 + (alpha_f64 ? 8 : 0);
    FFI_RETURN_IF_ERROR(build(11, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                              static_cast<int>(ns), static_cast<int>(ns), variant, live != nullptr, cubin_dir, &b));
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin.untyped_data()), nullptr, ml, nl, static_cast<int>(conj_trs)};
    ChiArgs a{Gv.untyped_data(), Gvt.untyped_data(), Gc.untyped_data(), Gct.untyped_data(),
              y_out->untyped_data(), alpha.untyped_data(), y_out->untyped_data(),
              0, pairs, pairs, my, 1, si, 0, 0, 0, 0, 0, 0, 0, nullptr,
              live ? live->untyped_data() : nullptr, 1,
              static_cast<const int*>(qsel.untyped_data()), static_cast<int>(nsel), sf, nullptr};
    void* args[] = {&a, &t};
    const long long grp = 2 * ns * ns;
    if (b->arm == 0) return launch(b, pairs * grp, stream, args);
    // Split-arm m11q: allocate one combined scratch holding (nk, chunk * grp) + (nk, chunk) qbuf.
    const long long per_pair = nk * (grp + 1) * 16;
    const long long chunk = std::max(1LL, std::min<long long>(pairs, kQScratchCap / per_pair));
    std::optional<void*> buf = scratch.Allocate(static_cast<size_t>(chunk * per_pair));
    if (!buf.has_value())
        return fail("kdft-kbox-chi-scratch", "refused " + std::to_string(chunk * per_pair) +
                    " B intermediate for split-arm m11q", ffi::ErrorCode::kResourceExhausted);
    char* base_ptr = static_cast<char*>(*buf);
    a.y = base_ptr;
    a.qbuf = base_ptr + static_cast<size_t>(chunk * nk * grp * 16);
    for (long long p0 = 0; p0 < pairs; p0 += chunk) {
        a.p0 = p0;
        a.npairs = std::min(chunk, pairs - p0);
        FFI_RETURN_IF_ERROR(launch_plane(b, static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                                         a.npairs * grp, stream, args));
        const long long per_block = b->threads2 / grp;
        const long long items = nky * nkz * ((a.npairs + per_block - 1) / per_block);
        FFI_RETURN_IF_ERROR(launch_fn(b->fn2, items, b->threads2, 0, stream, args));
        const long long qp_blocks = nkx * ((a.npairs + b->qtp - 1) / b->qtp);
        FFI_RETURN_IF_ERROR(launch_fn(b->fn_qp, qp_blocks, b->threads2, b->smem_q, stream, args));
    }
    return ffi::Error::Success();
}

static ffi::Error ChiUnfold(lrx::gpu::Stream stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gv,
                            ffi::AnyBuffer Gvt, ffi::AnyBuffer Gc, ffi::AnyBuffer Gct, ffi::AnyBuffer row,
                            ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph,
                            ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha, ffi::AnyBuffer acc_in,
                            ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> acc, int64_t nkx, int64_t nky,
                            int64_t nkz, double si, int64_t conj_trs, int64_t complete, int64_t scratch_bytes,
                            std::string_view cubin_dir) {
    ffi::AnyBuffer live_buf = Gv;
    const ffi::AnyBuffer* live = nullptr;
    FFI_RETURN_IF_ERROR(live_of(rest, &live_buf, &live));
    return ChiImpl(stream, &scratch, scratch_bytes, Gv, Gvt, Gc, Gct, row, trs, lsrc, rsrc, mph, nph, spin, alpha,
                   acc_in, nullptr, live, acc, nkx, nky, nkz, si, conj_trs, complete, {}, {}, {}, {}, 0, 0, cubin_dir);
}

static ffi::Error ChiVertex(lrx::gpu::Stream stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer Gv,
                            ffi::AnyBuffer Gvt, ffi::AnyBuffer Gc, ffi::AnyBuffer Gct, ffi::AnyBuffer row,
                            ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph,
                            ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer alpha, ffi::AnyBuffer sgn_c,
                            ffi::AnyBuffer acc_in, ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> acc,
                            int64_t nkx, int64_t nky, int64_t nkz, double si, int64_t conj_trs, int64_t scratch_bytes,
                            int64_t signed_c, ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
                            ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r, int64_t na, int64_t nb,
                            std::string_view cubin_dir) {
    if (na < 1 || nb < 1)
        return fail("kdft-kbox-operands", "want na, nb >= 1 (the plain pass is lorrax_kdft_kconv_chi_unfold)",
                    ffi::ErrorCode::kInvalidArgument);
    ffi::AnyBuffer live_buf = Gv;
    const ffi::AnyBuffer* live = nullptr;
    FFI_RETURN_IF_ERROR(live_of(rest, &live_buf, &live));
    return ChiImpl(stream, &scratch, scratch_bytes, Gv, Gvt, Gc, Gct, row, trs, lsrc, rsrc, mph, nph, spin, alpha,
                   acc_in, signed_c ? &sgn_c : nullptr, live, acc, nkx, nky, nkz, si, conj_trs, 0, perm_l, phase_l,
                   perm_r, phase_r, na, nb, cubin_dir);
}

}  // namespace lorrax_ffi::kbox_rspace

extern "C" int LRX_C_ENTRY(lrx_kbox_rspace_prebuild)(int dev, int mode, int nkx, int nky, int nkz, int ns, int nsr,
                                                     int variant, int live, const char* cache_dir, char* why,
                                                     int why_len) {
    auto say = [&](const std::string& m) {
        if (why && why_len > 0) std::snprintf(why, static_cast<size_t>(why_len), "%s", m.c_str());
        return 1;
    };
    if (mode != 9 && mode != 11) return say("want mode 9 or 11");
    int prev = 0;
    if (dev >= 0 && (lrx::gpu::get_device(&prev) != lrx::gpu::kSuccess || lrx::gpu::set_device(dev) != lrx::gpu::kSuccess))
        return say("could not select device " + std::to_string(dev));
    const lorrax_ffi::kbox_rspace::Built* b = nullptr;
    const xla::ffi::Error e = lorrax_ffi::kbox_rspace::build(mode, nkx, nky, nkz, ns, nsr, variant, live != 0,
                                                             cache_dir ? cache_dir : "", &b);
    if (dev >= 0) lrx::gpu::set_device(prev);
    return e.success() ? 0 : say(e.message());
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKfftKleadUnfoldFfi, lorrax_ffi::kbox_rspace::KleadUnfoldFft,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Arg<xla::ffi::AnyBuffer>()     // Wp (the wedge rows)
        .Arg<xla::ffi::AnyBuffer>()     // Wt (its partner; unread when conj_trs = 1)
        .Arg<xla::ffi::AnyBuffer>()     // row
        .Arg<xla::ffi::AnyBuffer>()     // trs
        .Arg<xla::ffi::AnyBuffer>()     // lsrc
        .Arg<xla::ffi::AnyBuffer>()     // rsrc
        .Arg<xla::ffi::AnyBuffer>()     // mph
        .Arg<xla::ffi::AnyBuffer>()     // nph
        .Arg<xla::ffi::AnyBuffer>()     // spin_l
        .Arg<xla::ffi::AnyBuffer>()     // spin_r
        .RemainingArgs()                // live (optional)
        .Ret<xla::ffi::AnyBuffer>()     // Y (nk, ml, nl)
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_trs")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKconvChiUnfoldFfi, lorrax_ffi::kbox_rspace::ChiUnfold,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()     // Gv
        .Arg<xla::ffi::AnyBuffer>()     // Gvt
        .Arg<xla::ffi::AnyBuffer>()     // Gc
        .Arg<xla::ffi::AnyBuffer>()     // Gct
        .Arg<xla::ffi::AnyBuffer>()     // row
        .Arg<xla::ffi::AnyBuffer>()     // trs
        .Arg<xla::ffi::AnyBuffer>()     // lsrc
        .Arg<xla::ffi::AnyBuffer>()     // rsrc
        .Arg<xla::ffi::AnyBuffer>()     // mph
        .Arg<xla::ffi::AnyBuffer>()     // nph
        .Arg<xla::ffi::AnyBuffer>()     // spin
        .Arg<xla::ffi::AnyBuffer>()     // alpha (n_out,) C128 or F64
        .Arg<xla::ffi::AnyBuffer>()     // acc (n_out, nk, mx, my) C128 or F64, or (1,) write placeholder
        .RemainingArgs()                // live (optional)
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("si")
        .Attr<int64_t>("conj_trs")
        .Attr<int64_t>("complete")
        .Attr<int64_t>("scratch_bytes")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKconvChiUnfoldQFfi, lorrax_ffi::kbox_rspace::ChiUnfoldQ,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()     // Gv
        .Arg<xla::ffi::AnyBuffer>()     // Gvt
        .Arg<xla::ffi::AnyBuffer>()     // Gc
        .Arg<xla::ffi::AnyBuffer>()     // Gct
        .Arg<xla::ffi::AnyBuffer>()     // row
        .Arg<xla::ffi::AnyBuffer>()     // trs
        .Arg<xla::ffi::AnyBuffer>()     // lsrc
        .Arg<xla::ffi::AnyBuffer>()     // rsrc
        .Arg<xla::ffi::AnyBuffer>()     // mph
        .Arg<xla::ffi::AnyBuffer>()     // nph
        .Arg<xla::ffi::AnyBuffer>()     // spin
        .Arg<xla::ffi::AnyBuffer>()     // alpha (1,) C128 or F64
        .Arg<xla::ffi::AnyBuffer>()     // qsel (nsel,) s32
        .RemainingArgs()                // live (optional)
        .Ret<xla::ffi::AnyBuffer>()     // y (1, nsel, mx, my) C128
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("si")
        .Attr<double>("sf")
        .Attr<int64_t>("conj_trs")
        .Attr<int64_t>("complete")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKconvChiVertexFfi, lorrax_ffi::kbox_rspace::ChiVertex,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()     // Gv (lower Green quadrant)
        .Arg<xla::ffi::AnyBuffer>()     // Gvt
        .Arg<xla::ffi::AnyBuffer>()     // Gc (upper Green quadrant; the vertices act on it)
        .Arg<xla::ffi::AnyBuffer>()     // Gct
        .Arg<xla::ffi::AnyBuffer>()     // row
        .Arg<xla::ffi::AnyBuffer>()     // trs
        .Arg<xla::ffi::AnyBuffer>()     // lsrc
        .Arg<xla::ffi::AnyBuffer>()     // rsrc
        .Arg<xla::ffi::AnyBuffer>()     // mph
        .Arg<xla::ffi::AnyBuffer>()     // nph
        .Arg<xla::ffi::AnyBuffer>()     // spin
        .Arg<xla::ffi::AnyBuffer>()     // alpha (n_out,)
        .Arg<xla::ffi::AnyBuffer>()     // sgn_c (nk,) f64 (read when signed_c)
        .Arg<xla::ffi::AnyBuffer>()     // acc (na*nb*n_out, nk, mx, my), aliased to the result
        .RemainingArgs()                // live (optional)
        .Ret<xla::ffi::AnyBuffer>()
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("si")
        .Attr<int64_t>("conj_trs")
        .Attr<int64_t>("scratch_bytes")
        .Attr<int64_t>("signed_c")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<int64_t>("na")
        .Attr<int64_t>("nb")
        .Attr<std::string_view>("cubin_dir"));
