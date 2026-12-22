// kbox_unfold_ffi.cc -- the ROCM leg's k-box symmetry unfold: mode 7 of docs/architecture/kconv.md
// (the Sigma k-leading convolution read from the raw-parent Green) as a run-time-compiled kernel on
// the k-box stage (kdft/kbox_unfold_kernel.h on cufft/kbox_stage.cuh, its line transform the
// O(N log N) mixed-radix Cooley-Tukey / Winograd / Rader FFT under hipRTC).
//
//   lorrax_kdft_kconv_klead_unfold          U = scale * fftn(ifftn(U G~ U^dagger) * V)[kout]
//   lorrax_kdft_kconv_klead_unfold_wparent  fused W_wedge (scalar WA=WB=1 or Lorentz WA x WB)
//
// Arms (chosen byte-driven from k-grid, ns, and LRX_LEG_BLOCK_LDS):
//   arm 0  single pass (fused m7f: orbit_pair, wavefront SSO broadcast of W_R, SMEM kout/spin
//          caching, spin identity/diag/antidiag fast-paths, 2-stage (y,x) IBZ output pruning;
//          or fused W_wedge with multi-branch W reuse in LDS).
//   arm 2  column-resident split pass (plane inverse -> k-minor scratch -> pruned column pass;
//          supports both plain Mode 7 and scalar W_wedge sharing chunk W_R across branches).
//   arm 1  3-pass palindrome split pass (plane inverse -> x pencil + Mid/Lorentz + fwd x ->
//          pruned forward plane + store; supports plain Mode 7 and scalar/Lorentz W_wedge).
//
// Leg-neutral host code (lrx::gpu, rtc); CMake lists it in the ROCM leg.  100% ABI-backward-
// compatible with KDftKconvKleadUnfoldFfi & KDftKconvKleadUnfoldWParentFfi (both also accept
// rank-4 Gp/Gt (B, np, ml, nl) -> rank-6 U (B, n_out, ns, nx, ns, my) sharing W once across B).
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

#include "../common/ffi_helpers.h"
#include "../common/gpu_runtime.h"
#include "../common/leg.h"
#include "../common/rtc_build.h"
#include "../cufft/kbox_stage.cuh"          // the host half: the k-box launch rule (kbox_plan)
#include "generated/kbox_stage_src.h"       // the same file as text: the kernel's named header
#include "generated/kbox_unfold_src.h"

namespace lorrax_ffi::kbox_unfold {

static constexpr long long kLds = LRX_LEG_BLOCK_LDS;   // 64 KiB on ROCM (common/leg.h)
static constexpr int kAxisMax = 40;
static constexpr int kGridBlocksPerCu = 16;  // grid-stride: enough tiles in flight per CU
static constexpr int64_t kSplitScratchCap = 1LL << 30;  // 1 GiB split-arm scratch cap

static ffi::Error fail(const char* gate, const std::string& why,
                       ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
    return ffi::Error(code, std::string("GATE ") + gate + ": " + why);
}

// The device structs of kbox_unfold_kernel.h, field for field.
struct UnfoldTab {
    const int *row, *trs, *lsrc, *rsrc;
    const double *mph, *nph, *spin, *spin_r;
    long long ml, nl;
    const int* kout;
    int conj_trs;
    long long x0, bx, xs, xn;
    long long g_stride, u_stride;
    int n_br;
};
struct WedgeArgs {
    const void *wp, *wt;
    double sw;
    unsigned long long perm_l, phase_l, perm_r, phase_r;
};

struct Built {
    rtc::Function fn = nullptr, fn2 = nullptr, fn3 = nullptr;
    rtc::Function fn_wp = nullptr, fn_wx = nullptr;  // wparent split: W plane & W x-pencil
    int arm = 0, tr = 0, trw = 0, threads = 0, threads2 = 0, m7f = 0;
    long long smem = 0, smem2 = 0, smem_w = 0;
};
// dev, nkx, nky, nkz, ns, wa, wb, live, force
using Key = std::tuple<int, int, int, int, int, int, int, int, int>;
static std::mutex g_mu;
static std::map<Key, Built> g_cache;
static std::map<Key, std::string> g_fail;

static int arm_override() {
    const char* v = std::getenv("LORRAX_KDFT_KBOX_ARM");
    if (!v) return 0;
    const std::string s(v);
    return s == "single" ? 1 : s == "split" ? 2 : s == "col" ? 3 : 0;
}

struct M7Plan {
    int arm = 0, tr = 0, trw = 0, threads = 0, threads2 = 0;
    int m7f = 0, smem_kout = 0, smem_spin = 0, bank_xor = 0, minb = 1, minw = 1;
    long long smem = 0, smem2 = 0, smem_w = 0;
};

static long long align16(long long n) { return ((n + 15) / 16) * 16; }

// True when n has any prime factor >= 11 (Rader prime butterfly in dft::bfly).
static constexpr bool has_rader_factor(int n) {
    if (n <= 1) return false;
    while ((n % 2) == 0) n /= 2;
    while ((n % 3) == 0) n /= 3;
    while ((n % 5) == 0) n /= 5;
    while ((n % 7) == 0) n /= 7;
    return n > 1;
}

static std::string plan_m7(int nkx, int nky, int nkz, int ns, int force, M7Plan* out) {
    const int ss = ns * ns;
    const long long nk = static_cast<long long>(nkx) * nky * nkz;
    const lrx_kbox::Geometry g{nkx, nky, nkz};
    const lrx_kbox::Plan kp = lrx_kbox::kbox_plan(nkx, nky, nkz, ss, 1, 16, kLds, 2, 1);
    const long long prune_static = align16(2LL * nky * nkz) + align16(2LL * nkz) + 32;
    const bool single_fits = kp.arm == 0 && kp.tr * ss >= 2 && kp.smem + prune_static <= kLds;

    const long long pr_bytes = g.pr() * 16;
    const long long fwd_static = align16(nkz) + 16;  // <= 64 B for lrx_pruned_plane_fwd_store
    const long long split_avail = kLds - fwd_static;
    const int full_split_tile = static_cast<int>(std::max<long long>(1, split_avail / pr_bytes / ss)) * ss;
    const bool split_fits = static_cast<long long>(full_split_tile) * pr_bytes <= split_avail;
    // Prefer half-LDS plane tiles (2 blocks/CU = 2 waves/SIMD at 256 thr, e.g. 12^3 ns=2: 24 -> 12
    // in 30 KiB <= 32 KiB) whenever at least 128 Z/Y lines stay active per block.
    const int min_yz = (nkz > 1) ? std::min(nky, nkz) : 1;
    auto pick_plane_tile = [&](long long avail, int full_t) -> int {
        const long long half_avail = kLds / 2 - (kLds - avail);
        if (half_avail > 0) {
            const int half_t = static_cast<int>((half_avail / pr_bytes) / ss) * ss;
            if (half_t >= ss && half_t * min_yz >= 128) return half_t;
        }
        return full_t;
    };
    const int split_tile = pick_plane_tile(split_avail, full_split_tile);
    const long long col_bytes = g.rs() * 16;
    const bool col_fits = split_fits && (col_bytes + prune_static <= kLds);

    const bool want_single = (force == 1) ? single_fits : (force >= 2 ? false : single_fits);
    if (want_single) {
        const int tr = kp.tr * ss;
        const int max_axis = std::max({nkx, nky, nkz});
        const int bx_cand = (nk == 64 && (tr % 8) == 0) ? 1 : 0;
        const long long bank_bytes_pad = static_cast<long long>(tr) * g.rs() * 16;
        const long long bank_bytes_m7f = static_cast<long long>(tr) * (bx_cand ? 64LL : g.rs()) * 16;
        const long long apnt_bytes = align16(2LL * nky * nkz);
        const long long m7f_static = align16(2LL * kp.tr * 16) + align16(2LL * nkz) + 32;
        M7Plan p{};
        p.arm = 0;
        p.tr = tr;
        p.threads = kp.threads;
        p.smem = bank_bytes_pad;
        p.minb = (bank_bytes_pad + prune_static <= kLds / 2 && kp.threads <= 512 && max_axis <= 8) ? 2 : 1;
        if (bank_bytes_m7f + apnt_bytes + m7f_static <= kLds && (tr % ss) == 0 && (kp.threads % 64) == 0) {
            p.m7f = 1;
            p.bank_xor = bx_cand;
            const long long occ_cap = (2 * (bank_bytes_m7f + apnt_bytes + m7f_static) <= kLds) ? (kLds / 2) : kLds;
            long long used = bank_bytes_m7f + apnt_bytes + m7f_static;
            const long long kout_b = align16(4LL * nk);
            if (used + kout_b <= occ_cap) {
                p.smem_kout = 1;
                used += kout_b;
            }
            const long long spin_b = 16LL * nk * ss;
            const long long tag_b = align16(nk);
            if (used + spin_b <= occ_cap) {
                p.smem_spin = 1;
                used += spin_b;
            } else if (used + tag_b <= occ_cap) {
                p.smem_spin = 2;
                used += tag_b;
            }
            p.smem = used - m7f_static;
            p.minb = (used <= kLds / 2 && kp.threads <= 512 && max_axis <= 8) ? 2 : 1;
        }
        *out = p;
        return "";
    }
    // For ns >= 2 on MI250X, m7_col reads k-leading W_R at 16 KiB stride x ss spin columns and
    // stores U at 64 KiB stride; route ns >= 2 to arm 1 (100% coalesced W_R & U) unless forced.
    const int max_yz = std::max(nky, nkz);
    const int plane_threads = (ns <= 2 && max_yz <= 16 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 512 : 256;
    const int minw_cap = (max_yz <= 12) ? 8 : 2;
    const bool want_col = col_fits && (force == 3 || (force != 2 && ns == 1));
    if (want_col) {
        const int full_col_tile = static_cast<int>(std::max<long long>(1, kLds / pr_bytes / ss)) * ss;
        const int col_plane_tile = pick_plane_tile(kLds, full_col_tile);
        M7Plan p{};
        p.arm = 2;
        p.tr = col_plane_tile;
        p.threads = plane_threads;
        p.threads2 = 256;
        p.smem = static_cast<long long>(col_plane_tile) * pr_bytes;
        p.smem2 = col_bytes;
        p.minw = std::clamp((p.smem <= kLds / 2) ? (2 * p.threads / 256) : (p.threads / 256), 1, minw_cap);
        *out = p;
        return "";
    }
    if (split_fits) {
        M7Plan p{};
        p.arm = 1;
        p.tr = split_tile;
        p.threads = plane_threads;
        p.threads2 = 256;
        p.smem = static_cast<long long>(split_tile) * pr_bytes;
        p.minw = std::clamp((p.smem + fwd_static <= kLds / 2) ? (2 * p.threads / 256) : (p.threads / 256), 1, minw_cap);
        *out = p;
        return "";
    }
    std::ostringstream os;
    os << "got k-grid (" << nkx << "," << nky << "," << nkz << ") ns=" << ns << ", whose split plane tile of one "
       << "spin group (" << ss << " columns) needs " << static_cast<long long>(full_split_tile) * pr_bytes
       << " B; want it in a block's " << kLds / 1024 << " KiB of LDS; the router keeps such grids on XLA";
    return os.str();
}

static std::string plan_wparent(int nkx, int nky, int nkz, int ns, int wa, int wb, int force, M7Plan* out) {
    const int ss = ns * ns;
    const int ws = wa * wb;
    const int tgrp = ss + ws;
    const lrx_kbox::Geometry g{nkx, nky, nkz};
    const long long prune_static = align16(2LL * nky * nkz) + align16(2LL * nkz) + 32;
    const long long avail = kLds - prune_static;
    const lrx_kbox::Plan kp = (avail > 0)
        ? lrx_kbox::kbox_plan(nkx, nky, nkz, tgrp, 1, 16, avail, 2, 1)
        : lrx_kbox::Plan{1, 0, 0, 0, 0};
    const bool single_fits = avail > 0 && kp.arm == 0 && kp.tr >= 1 && kp.smem <= avail;

    const long long pr_bytes = g.pr() * 16;
    const long long fwd_static = align16(nkz) + 16;  // <= 64 B for lrx_pruned_plane_fwd_store
    const long long split_avail = kLds - fwd_static;
    const int full_tile_g = static_cast<int>(std::max<long long>(1, split_avail / pr_bytes / ss)) * ss;
    const int split_tile_w = static_cast<int>(std::max<long long>(1, kLds / pr_bytes / ws)) * ws;
    const bool split_fits = (static_cast<long long>(full_tile_g) * pr_bytes <= split_avail) &&
                            (static_cast<long long>(split_tile_w) * pr_bytes <= kLds);
    const int min_yz = (nkz > 1) ? std::min(nky, nkz) : 1;
    auto pick_plane_tile = [&](long long a, int full_t) -> int {
        const long long half_avail = kLds / 2 - (kLds - a);
        if (half_avail > 0) {
            const int half_t = static_cast<int>((half_avail / pr_bytes) / ss) * ss;
            if (half_t >= ss && half_t * min_yz >= 128) return half_t;
        }
        return full_t;
    };
    const int split_tile_g = pick_plane_tile(split_avail, full_tile_g);
    const long long col_bytes = g.rs() * 16;
    // Column-resident split arm (arm 2) serves scalar W (wa=wb=1) when 1 padded column fits LDS;
    // Lorentz (wa > 1 || wb > 1) couples all SS spin components per pair and uses arm 1 warp-shuffle mid.
    const bool col_fits = split_fits && (wa == 1 && wb == 1) && (col_bytes + prune_static <= kLds);

    const bool want_single = (force == 1) ? single_fits : (force >= 2 ? false : single_fits);
    if (want_single) {
        const long long nk = static_cast<long long>(nkx) * nky * nkz;
        const int max_axis = std::max({nkx, nky, nkz});
        const int bx = (nk == 64) ? 1 : 0;
        const long long rs = bx ? 64LL : g.rs();
        const long long smem = static_cast<long long>(kp.tr) * tgrp * rs * 16;
        M7Plan p{};
        p.arm = 0;
        p.tr = kp.tr * tgrp;
        p.threads = kp.threads;
        p.bank_xor = bx;
        p.smem = smem;
        p.minb = (smem + prune_static <= kLds / 2 && kp.threads <= 512 && max_axis <= 8) ? 2 : 1;
        *out = p;
        return "";
    }
    const int max_yz = std::max(nky, nkz);
    const int plane_threads = (ns <= 2 && max_yz <= 16 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 512 : 256;
    const int minw_cap = (max_yz <= 12) ? 8 : 2;
    const bool want_col = col_fits && (force == 3 || (force != 2 && ns == 1));
    if (want_col) {
        const int full_col_tile_g = static_cast<int>(std::max<long long>(1, kLds / pr_bytes / ss)) * ss;
        const int col_tile_g = pick_plane_tile(kLds, full_col_tile_g);
        M7Plan p{};
        p.arm = 2;
        p.tr = col_tile_g;
        p.trw = split_tile_w;
        p.threads = plane_threads;
        p.threads2 = 256;
        p.smem = static_cast<long long>(col_tile_g) * pr_bytes;
        p.smem2 = col_bytes;
        p.smem_w = static_cast<long long>(split_tile_w) * pr_bytes;
        p.minw = std::clamp((p.smem <= kLds / 2) ? (2 * p.threads / 256) : (p.threads / 256), 1, minw_cap);
        *out = p;
        return "";
    }
    if (split_fits) {
        M7Plan p{};
        p.arm = 1;
        p.tr = split_tile_g;
        p.trw = split_tile_w;
        p.threads = plane_threads;
        p.threads2 = 256;
        p.smem = static_cast<long long>(split_tile_g) * pr_bytes;
        p.smem_w = static_cast<long long>(split_tile_w) * pr_bytes;
        p.minw = std::clamp((p.smem + fwd_static <= kLds / 2) ? (2 * p.threads / 256) : (p.threads / 256), 1, minw_cap);
        *out = p;
        return "";
    }
    std::ostringstream os;
    os << "got k-grid (" << nkx << "," << nky << "," << nkz << ") ns=" << ns << " W=(" << wa << "," << wb
       << "), whose split plane tile needs G=" << static_cast<long long>(full_tile_g) * pr_bytes
       << " B, W=" << static_cast<long long>(split_tile_w) * pr_bytes << " B; want each in a block's "
       << kLds / 1024 << " KiB of LDS";
    return os.str();
}

static ffi::Error build(int nkx, int nky, int nkz, int ns, int wa, int wb, bool live,
                        std::string_view cache_dir, const Built** out) {
    int dev = 0;
    LORRAX_GPU_CHECK(lrx::gpu::get_device(&dev));
    const int force = arm_override();
    const Key key{dev, nkx, nky, nkz, ns, wa, wb, live ? 1 : 0, force};
    std::lock_guard<std::mutex> lock(g_mu);
    if (auto it = g_cache.find(key); it != g_cache.end()) { *out = &it->second; return ffi::Error::Success(); }
    if (auto it = g_fail.find(key); it != g_fail.end()) return fail("kdft-kbox-build", "(cached failure) " + it->second);

    M7Plan mp{};
    std::string why = (wa > 0) ? plan_wparent(nkx, nky, nkz, ns, wa, wb, force, &mp)
                               : plan_m7(nkx, nky, nkz, ns, force, &mp);
    if (!why.empty()) return fail("kdft-kbox-residency", why, ffi::ErrorCode::kInvalidArgument);

    std::string arch;
    LORRAX_GPU_CHECK(lrx::gpu::device_arch(dev, &arch));

    rtc::Program prog;
    prog.src = kKernelSrc;
    prog.name = "lrx_kbox_unfold";
    if (wa > 0) {
        if (mp.arm == 0) {
            prog.kernel = "lrx_kbox_m7_wparent";
        } else if (mp.arm == 2) {
            prog.kernel = "lrx_kbox_m7w_gplane";
            prog.entries = {"lrx_kbox_m7w_col", "lrx_kbox_m7w_wplane", "lrx_kbox_m7w_wpencil"};
        } else {
            prog.kernel = "lrx_kbox_m7w_gplane";
            prog.entries = {"lrx_kbox_m7w_mid", "lrx_kbox_m7w_pass", "lrx_kbox_m7w_wplane", "lrx_kbox_m7w_wpencil"};
        }
    } else if (mp.arm == 0) {
        prog.kernel = "lrx_kbox_m7";
    } else if (mp.arm == 2) {
        prog.kernel = "lrx_kbox_m7_plane";
        prog.entries = {"lrx_kbox_m7_col"};
    } else {
        prog.kernel = "lrx_kbox_m7_plane";
        prog.entries = {"lrx_kbox_m7_mid", "lrx_kbox_m7_pass"};
    }
    prog.headers = {{lorrax_ffi::kbox::kHeaderName, lorrax_ffi::kbox::kHeaderSrc}};
    prog.defs = {rtc::kOptOption, "-std=c++17", rtc::arch_option(arch),
                 "-DLRX_NX=" + std::to_string(nkx), "-DLRX_NY=" + std::to_string(nky),
                 "-DLRX_NZ=" + std::to_string(nkz), "-DLRX_NS=" + std::to_string(ns),
                 "-DLRX_TR=" + std::to_string(mp.tr), "-DLRX_NT=" + std::to_string(mp.threads),
                 "-DLRX_MINB=" + std::to_string(mp.minb), "-DLRX_MINW=" + std::to_string(mp.minw),
                 "-DLRX_BANK_XOR=" + std::to_string(mp.bank_xor),
                 "-DLRX_ARM=" + std::to_string(mp.arm), "-DLRX_M7F=" + std::to_string(mp.m7f),
                 "-DLRX_M7F_SMEM_KOUT=" + std::to_string(mp.smem_kout),
                 "-DLRX_M7F_SMEM_SPIN=" + std::to_string(mp.smem_spin),
                 "-DLRX_WA=" + std::to_string(wa), "-DLRX_WB=" + std::to_string(wb),
                 std::string("-DLRX_LIVE=") + (live ? "1" : "0")};
    if (mp.arm >= 1) prog.defs.push_back("-DLRX_NT2=" + std::to_string(mp.threads2));
    if (wa > 0 && mp.arm >= 1) prog.defs.push_back("-DLRX_TRW=" + std::to_string(mp.trw));
    prog.extra_key = "kbox-unfold-v3";

    const std::string key_hex = rtc::hex16(rtc::key(prog, nullptr));
    const std::string dir(cache_dir);
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/kbox_m7";
        if (wa > 0) {
            name << "w" << wa << "x" << wb;
            if (mp.arm == 2) name << "c";
            else if (mp.arm == 1) name << "s";
        } else if (mp.arm == 2) name << "c";
        else if (mp.arm == 1) name << "s";
        else if (mp.m7f) name << "f";
        name << "_" << nkx << "x" << nky << "x" << nkz << "_ns" << ns << (live ? "_live" : "")
             << "_" << rtc::arch_tag(arch) << "_" << key_hex << rtc::kImageExt;
        path = name.str();
    }
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &err)) {
        g_fail.emplace(key, where + " -- " + err);
        return fail("kdft-kbox-build", where + " -- " + err);
    }
    if (!img.from_disk)
        std::fprintf(stderr, "[kconv_kbox] " LRX_RTC_API " %s mode=7%s%s kgrid=(%d,%d,%d) ns=%d%s %s tr=%d"
                     " threads=%d lds=%lld B in %.1f ms%s\n",
                     img.rebuilt_bad ? "rebuilt (cached image refused)" : "built",
                     wa > 0 ? "w" : "",
                     mp.arm == 2 ? "c" : mp.arm == 1 ? "s" : (wa == 0 && mp.m7f) ? "f" : "",
                     nkx, nky, nkz, ns, live ? " live" : "", arch.c_str(), mp.tr, mp.threads, mp.smem,
                     img.ms, img.stored ? " (stored)" : "");
    Built b;
    b.fn = img.fn;
    if (wa > 0) {
        if (mp.arm == 2) {
            if (img.fns.size() != 3 || !img.fns[0] || !img.fns[1] || !img.fns[2])
                return fail("kdft-kbox-build", "m7w col split entries missing");
            b.fn2 = img.fns[0];
            b.fn_wp = img.fns[1];
            b.fn_wx = img.fns[2];
        } else if (mp.arm == 1) {
            if (img.fns.size() != 4 || !img.fns[0] || !img.fns[1] || !img.fns[2] || !img.fns[3])
                return fail("kdft-kbox-build", "m7w split entries missing");
            b.fn2 = img.fns[0];
            b.fn3 = img.fns[1];
            b.fn_wp = img.fns[2];
            b.fn_wx = img.fns[3];
        }
    } else if (mp.arm == 2) {
        if (img.fns.size() != 1 || !img.fns[0]) return fail("kdft-kbox-build", "m7_col entry missing");
        b.fn2 = img.fns[0];
    } else if (mp.arm == 1) {
        if (img.fns.size() != 2 || !img.fns[0] || !img.fns[1])
            return fail("kdft-kbox-build", "m7_mid / m7_pass entries missing");
        b.fn2 = img.fns[0];
        b.fn3 = img.fns[1];
    }
    b.arm = mp.arm;
    b.tr = mp.tr;
    b.trw = mp.trw;
    b.threads = mp.threads;
    b.threads2 = mp.threads2;
    b.m7f = mp.m7f;
    b.smem = mp.smem;
    b.smem2 = mp.smem2;
    b.smem_w = mp.smem_w;
    *out = &g_cache.emplace(key, b).first->second;
    return ffi::Error::Success();
}

static ffi::Error launch_fn(rtc::Function fn, long long blocks, int threads, long long smem,
                            lrx::gpu::Stream stream, void** args) {
    const long long grid_cap = static_cast<long long>(lrx::gpu::current_device_multiprocessor_count()) * kGridBlocksPerCu;
    blocks = std::max(1LL, std::min<long long>(blocks, grid_cap));
    const rtc::Result r = rtc::driver_api().LaunchKernel(
        fn, static_cast<unsigned>(blocks), 1, 1, static_cast<unsigned>(threads), 1, 1,
        static_cast<unsigned>(smem), reinterpret_cast<rtc::Stream>(stream), args, nullptr);
    if (r != rtc::kOk) return fail("kdft-kbox-launch", LRX_MODULE_API "ModuleLaunchKernel: " + rtc::err_string(r));
    return ffi::Error::Success();
}

static bool is_buf(ffi::AnyBuffer x, ffi::DataType t, std::initializer_list<int64_t> dims) {
    auto d = x.dimensions();
    return x.element_type() == t && d.size() == dims.size() && std::equal(d.begin(), d.end(), dims.begin());
}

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

static ffi::Error KleadUnfold(lrx::gpu::Stream stream, ffi::ScratchAllocator scratch,
                              ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row,
                              ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph,
                              ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer kout, ffi::AnyBuffer V,
                              ffi::RemainingArgs rest, ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky,
                              int64_t nkz, double scale, int64_t conj_src, int64_t x0, int64_t bx, int64_t xs,
                              int64_t xn, std::string_view cubin_dir) {
    auto bad = [](const std::string& why) { return fail("kdft-kbox-operands", why, ffi::ErrorCode::kInvalidArgument); };
    const ffi::AnyBuffer* live = nullptr;
    ffi::AnyBuffer live_buf = Gp;
    if (rest.size() > 1) return bad("want at most one operand after V: live s32 [2]");
    if (rest.size() == 1) {
        auto l = rest.get<ffi::AnyBuffer>(0);
        if (l.has_error()) return bad("live: not a buffer");
        live_buf = *l;
        live = &live_buf;
        if (live->element_type() != ffi::DataType::S32 || live->element_count() != 2)
            return bad("want live s32 [2]: the window rows [lo, hi) of a padded pass");
    }
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax)
        return fail("kdft-axis", "want every k axis in [1, " + std::to_string(kAxisMax) + "] (mixed-radix FFT); the "
                    "router keeps longer axes on XLA", ffi::ErrorCode::kInvalidArgument);
    const int64_t nk = nkx * nky * nkz;
    const auto gd = Gp.dimensions(), sd = spin.dimensions();
    if ((gd.size() != 3 && gd.size() != 4) || sd.size() != 3)
        return bad("want Gp ([B,] n_parent, ml, nl) and spin (nk, ns, ns)");
    const bool multi_br = (gd.size() == 4);
    const int64_t n_br = multi_br ? gd[0] : 1;
    const size_t go = multi_br ? 1 : 0;
    const int64_t np = gd[go], ml = gd[go + 1], nl = gd[go + 2], ns = sd[1];
    const auto C = ffi::DataType::C128, I = ffi::DataType::S32;
    const bool g_ok = multi_br
        ? (is_buf(Gp, C, {n_br, np, ml, nl}) && is_buf(Gt, C, {n_br, np, ml, nl}))
        : (is_buf(Gp, C, {np, ml, nl}) && is_buf(Gt, C, {np, ml, nl}));
    if ((ns != 1 && ns != 2 && ns != 4) || ml % ns || nl % ns || np < 1 || n_br < 1 || !g_ok ||
        !is_buf(row, I, {nk}) || !is_buf(trs, I, {nk}) ||
        !is_buf(lsrc, I, {nk, ml}) || !is_buf(rsrc, I, {nk, nl}) || !is_buf(mph, C, {nk, ml}) ||
        !is_buf(nph, C, {nk, nl}) || !is_buf(spin, C, {nk, ns, ns}) ||
        !is_buf(V, C, {nk, ml / ns, nl / ns}) || !is_buf(kout, I, {nk}))
        return bad("want c128 Gp=Gt ([B,]np,ml,nl); s32 row,trs,kout (nk), lsrc (nk,ml), rsrc (nk,nl); c128 mph "
                   "(nk,ml), nph (nk,nl), spin (nk,ns,ns), V (nk,ml/ns,nl/ns)");
    if (bx < 0 || (bx > 0 && (xn < 1 || x0 < 0 || xs < x0 + bx || x0 >= ml / ns)))
        return bad("want the x block 0 <= x0 < ml/ns, bx >= 1, x0 + bx <= xs, xn >= 1");
    const int64_t nx = bx > 0 ? xn * bx : ml / ns, my = nl / ns;
    const auto ud = U->dimensions();
    const size_t uo = multi_br ? 1 : 0;
    if (!(U->element_type() == C && ud.size() == (multi_br ? 6 : 5) && (!multi_br || ud[0] == n_br) &&
          ud[uo] >= 1 && ud[uo + 1] == ns && ud[uo + 2] == nx && ud[uo + 3] == ns && ud[uo + 4] == my))
        return bad("want U ([B,] n_out, ns, ml/ns or xn*bx, ns, nl/ns) c128");
    const int64_t n_out = ud[uo];
    const int64_t pairs = nx * my;
    if (pairs == 0) return ffi::Error::Success();
    const Built* b = nullptr;
    FFI_RETURN_IF_ERROR(build(static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                              static_cast<int>(ns), 0, 0, live != nullptr, cubin_dir, &b));
    const long long g_stride = static_cast<long long>(np) * ml * nl;
    const long long u_stride = static_cast<long long>(n_out) * ns * nx * ns * my;
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin.untyped_data()), nullptr, ml, nl,
                static_cast<const int*>(kout.untyped_data()), conj_src ? 2 : 0, x0, bx, xs, xn,
                g_stride, u_stride, static_cast<int>(n_br)};
    const void* gpp = Gp.untyped_data();
    const void* gtp = Gt.untyped_data();
    const void* vp = V.untyped_data();
    void* up = U->untyped_data();
    double sc = scale;
    const void* livep = live ? live->untyped_data() : nullptr;
    const long long ss = ns * ns;
    if (b->arm == 0) {
        void* args[] = {&gpp, &gtp, &vp, &up, &t, &sc, &livep};
        return launch_fn(b->fn, (pairs * ss + b->tr - 1) / b->tr, b->threads, b->smem, stream, args);
    }
    // Split arms (arm 2: column-resident; arm 1: 3-pass palindrome): pair-chunked scratch intermediate yb.
    const long long per_pair = nk * ss * 16;
    const long long chunk = std::max(1LL, std::min<long long>(pairs, kSplitScratchCap / per_pair));
    std::optional<void*> yb_opt = scratch.Allocate(static_cast<size_t>(chunk * per_pair));
    if (!yb_opt.has_value())
        return fail("kdft-kbox-m7-scratch", "refused " + std::to_string(chunk * per_pair) +
                    " B intermediate for mode 7 split arm", ffi::ErrorCode::kResourceExhausted);
    void* yb = *yb_opt;
    const char* gp_base = static_cast<const char*>(Gp.untyped_data());
    const char* gt_base = static_cast<const char*>(Gt.untyped_data());
    char* u_base = static_cast<char*>(U->untyped_data());
    for (long long pb0 = 0; pb0 < pairs; pb0 += chunk) {
        long long npairs = std::min(chunk, pairs - pb0);
        int phase = 0;
        const long long nc = npairs * ss;
        const long long plane_blocks = nkx * ((nc + b->tr - 1) / b->tr);
        const long long pen_blocks = (nky * nkz * nc + b->threads2 - 1) / b->threads2;
        for (int64_t br = 0; br < n_br; ++br) {
            gpp = gp_base + static_cast<size_t>(br) * static_cast<size_t>(g_stride) * 16;
            gtp = gt_base + static_cast<size_t>(br) * static_cast<size_t>(g_stride) * 16;
            up = u_base + static_cast<size_t>(br) * static_cast<size_t>(u_stride) * 16;
            void* args[] = {&gpp, &gtp, &vp, &up, &t, &sc, &yb, &pb0, &npairs, &phase, &livep};
            FFI_RETURN_IF_ERROR(launch_fn(b->fn, plane_blocks, b->threads, b->smem, stream, args));
            if (b->arm == 2) {
                FFI_RETURN_IF_ERROR(launch_fn(b->fn2, nc, b->threads2, b->smem2, stream, args));
            } else {
                FFI_RETURN_IF_ERROR(launch_fn(b->fn2, pen_blocks, b->threads2, 0, stream, args));
                FFI_RETURN_IF_ERROR(launch_fn(b->fn3, plane_blocks, b->threads, b->smem, stream, args));
            }
        }
    }
    return ffi::Error::Success();
}

// Mode 7 fused W_wedge (scalar WA=WB=1 or Lorentz WA x WB): single arm, col-resident split (scalar),
// or 3-pass palindrome split (scalar & Lorentz), with optional multi-branch B > 1 sharing W once.
static ffi::Error KleadUnfoldWParent(
    lrx::gpu::Stream stream, ffi::ScratchAllocator scratch,
    ffi::AnyBuffer Gp, ffi::AnyBuffer Gt, ffi::AnyBuffer row,
    ffi::AnyBuffer trs, ffi::AnyBuffer lsrc, ffi::AnyBuffer rsrc, ffi::AnyBuffer mph,
    ffi::AnyBuffer nph, ffi::AnyBuffer spin, ffi::AnyBuffer kout,
    ffi::AnyBuffer Wp, ffi::AnyBuffer Wt, ffi::AnyBuffer wrow, ffi::AnyBuffer wtrs,
    ffi::AnyBuffer wlsrc, ffi::AnyBuffer wrsrc, ffi::AnyBuffer wmph, ffi::AnyBuffer wnph,
    ffi::AnyBuffer wspin_l, ffi::AnyBuffer wspin_r, ffi::RemainingArgs rest,
    ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz,
    double scale, double scale_w, int64_t conj_src, int64_t w_conj_trs,
    ffi::Span<const int64_t> perm_l, ffi::Span<const int64_t> phase_l,
    ffi::Span<const int64_t> perm_r, ffi::Span<const int64_t> phase_r,
    std::string_view cubin_dir) {
    auto bad = [](const std::string& why) { return fail("kdft-kbox-operands", why, ffi::ErrorCode::kInvalidArgument); };
    const ffi::AnyBuffer* live = nullptr;
    ffi::AnyBuffer live_buf = Gp;
    if (rest.size() > 1) return bad("want at most one trailing operand: live s32 [2]");
    if (rest.size() == 1) {
        auto l = rest.get<ffi::AnyBuffer>(0);
        if (l.has_error()) return bad("live: not a buffer");
        live_buf = *l;
        live = &live_buf;
        if (live->element_type() != ffi::DataType::S32 || live->element_count() != 2)
            return bad("want live s32 [2]");
    }
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax)
        return fail("kdft-axis", "want every k axis in [1, " + std::to_string(kAxisMax) + "]",
                    ffi::ErrorCode::kInvalidArgument);
    const int64_t nk = nkx * nky * nkz;
    const auto gd = Gp.dimensions(), sd = spin.dimensions(), wd = Wp.dimensions();
    const auto wld = wspin_l.dimensions(), wrd = wspin_r.dimensions();
    if ((gd.size() != 3 && gd.size() != 4) || sd.size() != 3 || wd.size() != 3 || wld.size() != 3 || wrd.size() != 3)
        return bad("want Gp ([B,] n_parent, ml, nl), Wp rank-3, and spin, wspin_l, wspin_r rank-3");
    const bool multi_br = (gd.size() == 4);
    const int64_t n_br = multi_br ? gd[0] : 1;
    const size_t go = multi_br ? 1 : 0;
    const int64_t np = gd[go], ml = gd[go + 1], nl = gd[go + 2], ns = sd[1];
    const int64_t nwp = wd[0], wml = wd[1], wnl = wd[2], wa = wld[1], wb = wrd[1];
    const auto C = ffi::DataType::C128, I = ffi::DataType::S32;
    const bool g_ok = multi_br
        ? (is_buf(Gp, C, {n_br, np, ml, nl}) && is_buf(Gt, C, {n_br, np, ml, nl}))
        : (is_buf(Gp, C, {np, ml, nl}) && is_buf(Gt, C, {np, ml, nl}));
    if ((ns != 1 && ns != 2 && ns != 4) || wa < 1 || wa > 4 || wb < 1 || wb > 4 ||
        ml % ns || nl % ns || np < 1 || n_br < 1 || nwp < 1 ||
        wml != (ml / ns) * wa || wnl != (nl / ns) * wb ||
        (w_conj_trs != 0 && w_conj_trs != 1) || !g_ok ||
        !is_buf(row, I, {nk}) || !is_buf(trs, I, {nk}) ||
        !is_buf(lsrc, I, {nk, ml}) || !is_buf(rsrc, I, {nk, nl}) || !is_buf(mph, C, {nk, ml}) ||
        !is_buf(nph, C, {nk, nl}) || !is_buf(spin, C, {nk, ns, ns}) || !is_buf(kout, I, {nk}) ||
        !is_buf(Wp, C, {nwp, wml, wnl}) || !is_buf(Wt, C, {nwp, wml, wnl}) || !is_buf(wrow, I, {nk}) ||
        !is_buf(wtrs, I, {nk}) || !is_buf(wlsrc, I, {nk, wml}) || !is_buf(wrsrc, I, {nk, wnl}) ||
        !is_buf(wmph, C, {nk, wml}) || !is_buf(wnph, C, {nk, wnl}) ||
        !is_buf(wspin_l, C, {nk, wa, wa}) || !is_buf(wspin_r, C, {nk, wb, wb}))
        return bad("invalid Mode 7 W_wedge operand shapes or dtypes");
    const int64_t mx = ml / ns, my = nl / ns;
    const auto ud = U->dimensions();
    const size_t uo = multi_br ? 1 : 0;
    if (!(U->element_type() == C && ud.size() == (multi_br ? 6 : 5) && (!multi_br || ud[0] == n_br) &&
          ud[uo] >= 1 && ud[uo + 1] == ns && ud[uo + 2] == mx && ud[uo + 3] == ns && ud[uo + 4] == my))
        return bad("want U ([B,] n_out, ns, mx, ns, my) c128");
    const int64_t n_out = ud[uo];
    unsigned long long pl = 0, hl = 0, pr = 0, hr = 0;
    if (wa > 1 || wb > 1) {
        std::string why;
        auto pack = [&](ffi::Span<const int64_t> perm, ffi::Span<const int64_t> phase, int64_t count,
                        const char* side, unsigned long long* pp, unsigned long long* hp) {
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
        if (!pack(perm_l, phase_l, wa, "left", &pl, &hl) || !pack(perm_r, phase_r, wb, "right", &pr, &hr))
            return bad(why);
    }
    const int64_t pairs = mx * my;
    if (pairs == 0) return ffi::Error::Success();
    const Built* b = nullptr;
    FFI_RETURN_IF_ERROR(build(static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz),
                              static_cast<int>(ns), static_cast<int>(wa), static_cast<int>(wb),
                              live != nullptr, cubin_dir, &b));
    const long long g_stride = static_cast<long long>(np) * ml * nl;
    const long long u_stride = static_cast<long long>(n_out) * ns * mx * ns * my;
    UnfoldTab t{static_cast<const int*>(row.untyped_data()), static_cast<const int*>(trs.untyped_data()),
                static_cast<const int*>(lsrc.untyped_data()), static_cast<const int*>(rsrc.untyped_data()),
                static_cast<const double*>(mph.untyped_data()), static_cast<const double*>(nph.untyped_data()),
                static_cast<const double*>(spin.untyped_data()), nullptr, ml, nl,
                static_cast<const int*>(kout.untyped_data()), conj_src ? 2 : 0, 0, 0, 0, 0,
                g_stride, u_stride, static_cast<int>(n_br)};
    UnfoldTab tw{static_cast<const int*>(wrow.untyped_data()), static_cast<const int*>(wtrs.untyped_data()),
                 static_cast<const int*>(wlsrc.untyped_data()), static_cast<const int*>(wrsrc.untyped_data()),
                 static_cast<const double*>(wmph.untyped_data()), static_cast<const double*>(wnph.untyped_data()),
                 static_cast<const double*>(wspin_l.untyped_data()),
                 wspin_r.untyped_data() == wspin_l.untyped_data() ? nullptr : static_cast<const double*>(wspin_r.untyped_data()),
                 wml, wnl, nullptr, static_cast<int>(w_conj_trs), 0, 0, 0, 0, 0, 0, 1};
    WedgeArgs warg{Wp.untyped_data(), Wt.untyped_data(), scale_w, pl, hl, pr, hr};
    const void* gpp = Gp.untyped_data();
    const void* gtp = Gt.untyped_data();
    void* up = U->untyped_data();
    double sc = scale;
    const void* livep = live ? live->untyped_data() : nullptr;
    const long long ss = ns * ns, ws = wa * wb;
    if (b->arm == 0) {
        void* args[] = {&gpp, &gtp, &up, &t, &tw, &warg, &sc, &livep};
        const long long tgrp = ss + ws;
        return launch_fn(b->fn, (pairs * tgrp + b->tr - 1) / b->tr, b->threads, b->smem, stream, args);
    }
    // Split arms (arm 2: scalar col-resident; arm 1: scalar/Lorentz 3-pass palindrome):
    // single chunked scratch holding yb (chunk * nk * ss) + yw (chunk * nk * ws); W is unfolded
    // and inverse-FFT'd once per chunk and shared across all n_br branches.
    const long long per_pair = nk * (ss + ws) * 16;
    const long long chunk = std::max(1LL, std::min<long long>(pairs, kSplitScratchCap / per_pair));
    std::optional<void*> buf_opt = scratch.Allocate(static_cast<size_t>(chunk * per_pair));
    if (!buf_opt.has_value())
        return fail("kdft-kbox-m7w-scratch", "refused " + std::to_string(chunk * per_pair) +
                    " B intermediate for mode 7 W_wedge split arm", ffi::ErrorCode::kResourceExhausted);
    void* yb = *buf_opt;
    void* yw = static_cast<char*>(*buf_opt) + static_cast<size_t>(chunk * nk * ss * 16);
    const char* gp_base = static_cast<const char*>(Gp.untyped_data());
    const char* gt_base = static_cast<const char*>(Gt.untyped_data());
    char* u_base = static_cast<char*>(U->untyped_data());
    for (long long pb0 = 0; pb0 < pairs; pb0 += chunk) {
        long long npairs = std::min(chunk, pairs - pb0);
        const long long nw = npairs * ws;
        const long long nc = npairs * ss;
        const long long wplane_blocks = nkx * ((nw + b->trw - 1) / b->trw);
        const long long wpencil_blocks = (nky * nkz * nw + b->threads2 - 1) / b->threads2;
        const long long gplane_blocks = nkx * ((nc + b->tr - 1) / b->tr);
        const long long mid_blocks = (wa == 1 && wb == 1)
            ? ((nky * nkz * nc + b->threads2 - 1) / b->threads2)
            : (nky * nkz * ((npairs + (b->threads2 / ss) - 1) / (b->threads2 / ss)));
        gpp = gp_base;
        gtp = gt_base;
        up = u_base;
        void* w_args[] = {&gpp, &gtp, &up, &t, &tw, &warg, &sc, &yb, &yw, &pb0, &npairs, &livep};
        FFI_RETURN_IF_ERROR(launch_fn(b->fn_wp, wplane_blocks, b->threads, b->smem_w, stream, w_args));
        FFI_RETURN_IF_ERROR(launch_fn(b->fn_wx, wpencil_blocks, b->threads2, 0, stream, w_args));
        for (int64_t br = 0; br < n_br; ++br) {
            gpp = gp_base + static_cast<size_t>(br) * static_cast<size_t>(g_stride) * 16;
            gtp = gt_base + static_cast<size_t>(br) * static_cast<size_t>(g_stride) * 16;
            up = u_base + static_cast<size_t>(br) * static_cast<size_t>(u_stride) * 16;
            void* g_args[] = {&gpp, &gtp, &up, &t, &tw, &warg, &sc, &yb, &yw, &pb0, &npairs, &livep};
            FFI_RETURN_IF_ERROR(launch_fn(b->fn, gplane_blocks, b->threads, b->smem, stream, g_args));
            if (b->arm == 2) {
                FFI_RETURN_IF_ERROR(launch_fn(b->fn2, nc, b->threads2, b->smem2, stream, g_args));
            } else {
                FFI_RETURN_IF_ERROR(launch_fn(b->fn2, mid_blocks, b->threads2, 0, stream, g_args));
                FFI_RETURN_IF_ERROR(launch_fn(b->fn3, gplane_blocks, b->threads, b->smem, stream, g_args));
            }
        }
    }
    return ffi::Error::Success();
}

}  // namespace lorrax_ffi::kbox_unfold

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKconvKleadUnfoldFfi, lorrax_ffi::kbox_unfold::KleadUnfold,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()     // Gp
        .Arg<xla::ffi::AnyBuffer>()     // Gt
        .Arg<xla::ffi::AnyBuffer>()     // row
        .Arg<xla::ffi::AnyBuffer>()     // trs
        .Arg<xla::ffi::AnyBuffer>()     // lsrc
        .Arg<xla::ffi::AnyBuffer>()     // rsrc
        .Arg<xla::ffi::AnyBuffer>()     // mph
        .Arg<xla::ffi::AnyBuffer>()     // nph
        .Arg<xla::ffi::AnyBuffer>()     // spin
        .Arg<xla::ffi::AnyBuffer>()     // kout
        .Arg<xla::ffi::AnyBuffer>()     // V (W_R)
        .RemainingArgs()                // live (optional)
        .Ret<xla::ffi::AnyBuffer>()     // U
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_src")
        .Attr<int64_t>("x0")
        .Attr<int64_t>("bx")
        .Attr<int64_t>("xs")
        .Attr<int64_t>("xn")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKconvKleadUnfoldWParentFfi, lorrax_ffi::kbox_unfold::KleadUnfoldWParent,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Ctx<xla::ffi::ScratchAllocator>()
        .Arg<xla::ffi::AnyBuffer>()     // Gp ([B,] np, ml, nl)
        .Arg<xla::ffi::AnyBuffer>()     // Gt
        .Arg<xla::ffi::AnyBuffer>()     // row
        .Arg<xla::ffi::AnyBuffer>()     // trs
        .Arg<xla::ffi::AnyBuffer>()     // lsrc
        .Arg<xla::ffi::AnyBuffer>()     // rsrc
        .Arg<xla::ffi::AnyBuffer>()     // mph
        .Arg<xla::ffi::AnyBuffer>()     // nph
        .Arg<xla::ffi::AnyBuffer>()     // spin
        .Arg<xla::ffi::AnyBuffer>()     // kout
        .Arg<xla::ffi::AnyBuffer>()     // Wp
        .Arg<xla::ffi::AnyBuffer>()     // Wt
        .Arg<xla::ffi::AnyBuffer>()     // wrow
        .Arg<xla::ffi::AnyBuffer>()     // wtrs
        .Arg<xla::ffi::AnyBuffer>()     // wlsrc
        .Arg<xla::ffi::AnyBuffer>()     // wrsrc
        .Arg<xla::ffi::AnyBuffer>()     // wmph
        .Arg<xla::ffi::AnyBuffer>()     // wnph
        .Arg<xla::ffi::AnyBuffer>()     // wspin_l
        .Arg<xla::ffi::AnyBuffer>()     // wspin_r
        .RemainingArgs()                // live (optional)
        .Ret<xla::ffi::AnyBuffer>()     // U
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<double>("scale_w")
        .Attr<int64_t>("conj_src")
        .Attr<int64_t>("w_conj_trs")
        .Attr<xla::ffi::Span<const int64_t>>("perm_l")
        .Attr<xla::ffi::Span<const int64_t>>("phase_l")
        .Attr<xla::ffi::Span<const int64_t>>("perm_r")
        .Attr<xla::ffi::Span<const int64_t>>("phase_r")
        .Attr<std::string_view>("cubin_dir"));
