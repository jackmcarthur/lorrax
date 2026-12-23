// lg_project_device_ffi.cc -- fused shard-local little-group projector + fixed-q TRS average.
//
//   lorrax_lg_project  (plus, partner, x_idx, y_idx, tables...) -> (w_out, wt_out)
//
// Leg-neutral: written against lrx::gpu (gpu_runtime.h) and rtc (rtc_build.h) only, built into
// both CUDA (NVRTC) and ROCM (hipRTC) legs.  All rank indices (x_idx, y_idx) and parent tables
// stay on the device: zero D2H copy, zero stream sync, zero intermediate tiles, one kernel launch
// per tau node.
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
#include "generated/lg_project_src.h"

namespace lorrax_ffi::lg_project {

constexpr int kBm = 16;
constexpr int kBn = 32;
constexpr int kThreads = 256;

static ffi::Error fail(const char* gate, const std::string& why,
                       ffi::ErrorCode code = ffi::ErrorCode::kInvalidArgument) {
    return ffi::Error(code, std::string("GATE ") + gate + ": " + why);
}

struct Kernels {
    rtc::Function z0 = nullptr;
    rtc::Function z1 = nullptr;
    rtc::Function c0 = nullptr;
    rtc::Function c1 = nullptr;
    rtc::Function z_ps0 = nullptr;
    rtc::Function z_ps1 = nullptr;
    rtc::Function c_ps0 = nullptr;
    rtc::Function c_ps1 = nullptr;
    rtc::Function z_cp = nullptr;
    rtc::Function c_cp = nullptr;
};

static std::mutex g_mu;
static std::map<int, Kernels> g_cache;
static std::map<int, std::string> g_fail;

struct Prepared {
    rtc::Program prog;
    std::string arch, dir, path, key_hex;
};

static ffi::Error prepare_program(int dev, std::string_view cache_dir, Prepared* out) {
    std::string arch;
    LORRAX_GPU_CHECK(lrx::gpu::device_arch(dev, &arch));

    rtc::Program prog;
    prog.src = kKernelSrc;
    prog.name = "lrx_lg_project";
    prog.kernel = "lrx_lg_project_z_pt0";
    prog.entries = {
        "lrx_lg_project_z_pt1", "lrx_lg_project_c_pt0", "lrx_lg_project_c_pt1",
        "lrx_lg_presum_z_pt0", "lrx_lg_presum_z_pt1", "lrx_lg_presum_c_pt0", "lrx_lg_presum_c_pt1",
        "lrx_lg_copy_trim_z", "lrx_lg_copy_trim_c",
    };
    prog.defs = {rtc::kOptOption, "-std=c++17", rtc::arch_option(arch)};
    prog.extra_key = "lg-project-v4";

    const std::string key_hex = rtc::hex16(rtc::key(prog, nullptr));
    const std::string dir(cache_dir);
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/lg_project_" << rtc::arch_tag(arch) << "_" << key_hex << rtc::kImageExt;
        path = name.str();
    }
    out->prog = std::move(prog);
    out->arch = std::move(arch);
    out->dir = dir;
    out->path = std::move(path);
    out->key_hex = key_hex;
    return ffi::Error::Success();
}

static ffi::Error kernels(std::string_view cache_dir, Kernels* out) {
    int dev = 0;
    LORRAX_GPU_CHECK(lrx::gpu::get_device(&dev));
    std::lock_guard<std::mutex> lock(g_mu);
    if (auto it = g_cache.find(dev); it != g_cache.end()) {
        *out = it->second;
        return ffi::Error::Success();
    }
    if (auto it = g_fail.find(dev); it != g_fail.end()) {
        return fail("lg-project-build", "(cached failure) " + it->second, ffi::ErrorCode::kInternal);
    }
    Prepared prep;
    FFI_RETURN_IF_ERROR(prepare_program(dev, cache_dir, &prep));
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prep.prog, prep.dir, prep.path, prep.key_hex, &img, &where, &err)) {
        g_fail.emplace(dev, where + " -- " + err);
        return fail("lg-project-build", where + " -- " + err, ffi::ErrorCode::kInternal);
    }
    if (!img.from_disk) {
        std::fprintf(stderr, "[lg_project] " LRX_RTC_API " %s %s in %.1f ms%s\n",
                     img.rebuilt_bad ? "rebuilt (cached image refused)" : "built",
                     prep.arch.c_str(), img.ms, img.stored ? " (stored)" : "");
    }
    Kernels ks;
    ks.z0 = img.fn;
    if (img.fns.size() == 9) {
        ks.z1 = img.fns[0];
        ks.c0 = img.fns[1];
        ks.c1 = img.fns[2];
        ks.z_ps0 = img.fns[3];
        ks.z_ps1 = img.fns[4];
        ks.c_ps0 = img.fns[5];
        ks.c_ps1 = img.fns[6];
        ks.z_cp = img.fns[7];
        ks.c_cp = img.fns[8];
    }
    if (ks.z0 == nullptr || ks.z1 == nullptr || ks.c0 == nullptr || ks.c1 == nullptr ||
        ks.z_ps0 == nullptr || ks.z_ps1 == nullptr || ks.c_ps0 == nullptr || ks.c_ps1 == nullptr ||
        ks.z_cp == nullptr || ks.c_cp == nullptr) {
        return fail("lg-project-build",
                    "missing entry lrx_lg_{project,presum,copy_trim}_{z,c}",
                    ffi::ErrorCode::kInternal);
    }
    g_cache.emplace(dev, ks);
    *out = ks;
    return ffi::Error::Success();
}

static ffi::Error Dispatch(
    lrx::gpu::Stream stream,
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
    const bool pt = (partner_transposed & 1) != 0;
    const bool no_trim_parents = (partner_transposed & 2) != 0;   // caller guarantees n_mode1==0 && n_mode2==0
    const bool skip_copy_trim = (partner_transposed & 4) != 0;    // caller guarantees SKIP_WT_BIT on TRIM parents
    if (pt && ml != nl) {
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
    if (b > 65535 || (ml + kBm - 1) / kBm > 65535 || nl > 2147483647LL || m_global > 2147483647LL) {
        return fail("lg-project-grid",
                    "got B=" + std::to_string(b) + ", ml=" + std::to_string(ml) +
                    ", nl=" + std::to_string(nl) + "; exceeds 3D grid launch bounds");
    }

    Kernels ks;
    FFI_RETURN_IF_ERROR(kernels(cubin_dir, &ks));
    const bool is_c128 = (dt == ffi::DataType::C128);
    rtc::Function fn = is_c128 ? (pt ? ks.z1 : ks.z0) : (pt ? ks.c1 : ks.c0);
    rtc::Function fn_ps = is_c128 ? (pt ? ks.z_ps1 : ks.z_ps0) : (pt ? ks.c_ps1 : ks.c_ps0);
    rtc::Function fn_cp = is_c128 ? ks.z_cp : ks.c_cp;

    const void* p_plus = plus.untyped_data();
    const void* p_partner = partner.untyped_data();
    const int* p_x = x_idx.typed_data();
    const int* p_y = y_idx.typed_data();
    const int* p_lx = local_x.typed_data();
    const int* p_ly = local_y.typed_data();
    const int* p_w = wraps.typed_data();
    const int* p_off = op_offsets.typed_data();
    const int* p_ids = op_ids.typed_data();
    const int* p_anti = op_anti.typed_data();
    const int* p_mode = parent_mode.typed_data();
    const double* p_scale = parent_scale.typed_data();
    const double* p_qf = q_frac.typed_data();
    const int* p_q2 = q2_int.typed_data();
    void* p_out_w = w_out->untyped_data();
    void* p_out_wt = wt_out->untyped_data();
    int ml_i = static_cast<int>(ml);
    int nl_i = static_cast<int>(nl);
    int mg_i = static_cast<int>(m_global);
    // Use wt_out as zero-allocation scratch for pre-summed TRIM S = plus + partner whenever
    // wt_out is distinct from plus/partner/w_out AND there may be multi-op mode 1/2 parents.
    // Skip launching both empty presum/copy_trim kernels when no_trim_parents (n_mode1==0 &&
    // n_mode2==0) or when total CSR entries <= 2 (all-identity or <=2-op batches where direct
    // 1-launch projection does strictly less HBM traffic with 0 extra launches).
    const int64_t s_tot = op_ids.dimensions()[0];
    const bool can_presum = !no_trim_parents && (s_tot > 2) &&
                            (p_out_wt != p_plus && p_out_wt != p_partner && p_out_wt != p_out_w);
    const bool run_copy_trim = can_presum && !skip_copy_trim;
    int use_presum_i = can_presum ? 1 : 0;

    const unsigned gx = static_cast<unsigned>((nl + kBn - 1) / kBn);
    const unsigned gy = static_cast<unsigned>((ml + kBm - 1) / kBm);
    const unsigned gz = static_cast<unsigned>(b);
    auto rstream = reinterpret_cast<rtc::Stream>(stream);

    if (can_presum) {
        void* ps_args[] = {&p_plus, &p_partner, &p_x, &p_y, &p_mode, &p_out_wt, &ml_i, &nl_i};
        const rtc::Result r_ps = rtc::driver_api().LaunchKernel(
            fn_ps, gx, gy, gz, kThreads, 1, 1, 0, rstream, ps_args, nullptr);
        if (r_ps != rtc::kOk) {
            return fail("lg-project-launch",
                        LRX_MODULE_API "ModuleLaunchKernel (presum): " + rtc::err_string(r_ps),
                        ffi::ErrorCode::kInternal);
        }
    }

    void* args[] = {
        &p_plus, &p_partner, &p_x, &p_y, &p_lx, &p_ly, &p_w,
        &p_off, &p_ids, &p_anti, &p_mode, &p_scale, &p_qf, &p_q2,
        &p_out_w, &p_out_wt, &ml_i, &nl_i, &mg_i, &use_presum_i
    };
    const rtc::Result r = rtc::driver_api().LaunchKernel(
        fn, gx, gy, gz, kThreads, 1, 1, 0, rstream, args, nullptr);
    if (r != rtc::kOk) {
        return fail("lg-project-launch",
                    LRX_MODULE_API "ModuleLaunchKernel: " + rtc::err_string(r),
                    ffi::ErrorCode::kInternal);
    }

    if (run_copy_trim) {
        void* cp_args[] = {&p_mode, &p_out_w, &p_out_wt, &ml_i, &nl_i};
        const rtc::Result r_cp = rtc::driver_api().LaunchKernel(
            fn_cp, gx, gy, gz, kThreads, 1, 1, 0, rstream, cp_args, nullptr);
        if (r_cp != rtc::kOk) {
            return fail("lg-project-launch",
                        LRX_MODULE_API "ModuleLaunchKernel (copy_trim): " + rtc::err_string(r_cp),
                        ffi::ErrorCode::kInternal);
        }
    }
    return ffi::Error::Success();
}

}  // namespace lorrax_ffi::lg_project

extern "C" int LRX_C_ENTRY(lrx_lg_project_prebuild)(
    int dev, const char* cache_dir, char* why, int why_len) {
    auto say = [&](const std::string& m) {
        if (why && why_len > 0) std::snprintf(why, static_cast<size_t>(why_len), "%s", m.c_str());
        return 1;
    };
    if (!cache_dir || !*cache_dir) return say("cache_dir is empty");
    if (dev < 0 && lrx::gpu::get_device(&dev) != lrx::gpu::kSuccess)
        return say("could not query device");
    lorrax_ffi::lg_project::Prepared prep;
    const xla::ffi::Error e = lorrax_ffi::lg_project::prepare_program(dev, cache_dir, &prep);
    if (!e.success()) return say(e.message());
    if (!prep.path.empty() && !lorrax_ffi::rtc::exists(prep.path))
        (void)lorrax_ffi::rtc::try_precompile(prep.prog, prep.dir, prep.path, prep.key_hex);
    return 0;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LgProjectFfi, lorrax_ffi::lg_project::Dispatch,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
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
