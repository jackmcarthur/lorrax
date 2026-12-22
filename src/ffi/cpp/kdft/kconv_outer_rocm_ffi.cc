// kconv_outer_rocm_ffi.cc -- the ROCM leg's outer-product k-convolution (the BSE W term): the port of
// cufft/kconv_outer_cuda_ffi.cc on the k-box stage (kdft/kconv_outer_kernel.h on cufft/kbox_stage.cuh,
// its line transform the O(N log N) kdft FFT / WarpFft3D64 under hipRTC).
//
//   lorrax_kdft_kconv_klead_outer          U = s * fftn(ifftn(T) * V),  T = sum_K L R'  (never stored)
//   lorrax_kdft_kconv_klead_outer_decode   A = sum_{a,x} conj(Pc) U                     (U never stored)
//
// The operation, layouts and attributes of lorrax_mathdx_kconv_klead_outer: L (nk, na, mx, K),
// R (nk, K, nb, my), V (mx, my, nk) k-MINOR, U (nk, na, mx, nb, my), conj_r; less mathdx_root and
// the K padding (the coalesced wave-broadcast K sum takes any K).  The decode takes Pc (nk, nc, na, mx)
// natively as the BSE holds psi^X_c and returns A ([bt,] nk, nc, nb, my).
//
// MI250X (gfx90a / CDNA2+) upgrades:
//   * Unpadded XOR-swizzled fused-X 3-D FFT (reg_mode == 0, bank_xor == 1 at NK == 64: 4x4x4,
//     8x8x1, etc.) removes z/y/row padding (RS = 64 -> 1024 B/col -> 64-col tile fits exact 64 KiB
//     LDS with 0 bank conflicts on all 3 axes, load_t, store, and MFMA decode, avoiding CDNA2
//     ds_bpermute bottlenecks from WarpFft3D64).
//   * General grids (reg_mode == 0, bank_xor == 0: 5x5x1, 6x6x1, 12x12x1, 6x6x6, ...) use
//     conv3_fused_x (4 fewer LDS sweeps and 2 fewer barriers) and balanced 4x4/4x8/8x8 tiles
//     (4x-8x R reuse vs old 1x8).  Small grids (NK <= 8) stay register-resident (reg_mode == 1).
//   * Coalesced wave-broadcast load_t (64-256 B coalesced L/R fetches, zero redundant loads).
//   * CDNA2 v_mfma_f64_16x16x4f64 decode (LRX_DECODE_MFMA == 1) on 4x16 tiles (100% N=16 MFMA fill,
//     16x Pc reuse, software-pipelined Pc loads, <= 160 AGPRs -> 0 spills, 2-pass c-chunking for
//     NC = 17..32 at NK = 64, t_groups trial parallelism, 0 static LDS), plus YB-reusing scalar
//     decode fallback for large NK > 80 (12x12x1, 6x6x6, 8x8x8, 12x12x12) or non-MFMA targets.
//
// Leg-neutral host code (lrx::gpu, rtc); CMake lists it in the ROCM leg.  Images: one per (k-grid,
// K, conj, decode nc, vreal, device architecture), disk-cached as kconv_outer_*_<arch>_<key>.hsaco.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "../common/c_abi.h"
#include "../common/ffi_helpers.h"
#include "../common/gpu_runtime.h"
#include "../common/leg.h"
#include "../common/rtc_build.h"
#include "../cufft/kbox_stage.cuh"          // the host half: Geometry (the padded bank row)
#include "generated/kbox_stage_src.h"       // the same file as text: the kernel's named header
#include "generated/kconv_outer_src.h"

namespace lorrax_ffi::kconv_outer_rocm {

static constexpr long long kLds = LRX_LEG_BLOCK_LDS;   // the leg's block LDS (common/leg.h; 64 KiB on ROCM)
static constexpr int kAxisMax = 40;                     // the stage's direct-DFT line (KDFT_KBOX_AXIS_MAX)
static constexpr int kThreads = 512;                    // primary block size (8 wavefronts = 2 waves/SIMD on gfx90a)
static constexpr int kThreads1024 = 1024;               // high-occupancy full-LDS block size (16 waves = 4 waves/SIMD)
static constexpr int kAccMax = 32;                      // scalar decode accumulators per thread (complex)
static constexpr int kMfmaTileMax = 8;                  // <= 128 AGPRs/lane at 512 threads (<= 256 total regs, 0 spills)
static constexpr int kMfmaTileMaxHighOcc = 4;           // <= 64 AGPRs/lane at 1024 thr or 2 blks/CU (<= 128 total regs)
static constexpr int kMaxCBlocks = 8;                   // max c-chunks in MFMA decode (up to NC<=128 at NK=64)

static ffi::Error fail(const char* gate, const std::string& why,
                       ffi::ErrorCode code = ffi::ErrorCode::kInternal) {
    return ffi::Error(code, std::string("GATE ") + gate + ": " + why);
}

// The device struct of kconv_outer_kernel.h, field for field.
struct OuterGeo {
    int na, mx, nb, my;
    int nxb, nyb;
    int ngrp, per;
    int items, combos;
    int nc;
    int bt, t_groups, n_cblk, work;
    int _pad;
    long long l_stride, r_stride, a_stride;
    double scale;
};
static constexpr int64_t kSaddrMaxElems = (1LL << 28) - (1LL << 20);  // < 4 GiB / 16 B with partial-tile margin

struct Tile {
    int xb = 0, yb = 0, bpc = 0;
    long long smem = 0;
};

static int select_reg_mode(int nkx, int nky, int nkz) {
    const int nk = nkx * nky * nkz;
    return (nk <= 8) ? 1 : 0;
}

static long long bank_rs(int nkx, int nky, int nkz, int reg_mode, int bank_xor) {
    const long long nk = static_cast<long long>(nkx) * nky * nkz;
    if (reg_mode == 0) return bank_xor ? nk : lrx_kbox::Geometry{nkx, nky, nkz}.rs();
    if (reg_mode == 1) return nk | 1LL;
    return bank_xor ? nk : (nk | 1LL);
}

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

// Tile selection:
//   * MFMA decode (use_mfma == true): prefers 4x16 (100% N=16 MFMA fill, 16x Pc reuse, 1 k4 step)
//     in half LDS then full LDS, else 4x8, else 4x4.
//   * U kernel and scalar decode: prefers 8x8 or 4x8 in half LDS (2+ blocks/CU), else balanced
//     8x8 / 4x8 / 4x4 in full LDS (4x-8x L/R reuse and 64-128 B coalesced stores; unblocks
//     4x4x4, 8x8x1, 12x12x1, 6x6x6), else smaller fallback tiles (2x4, 1x8, 1x4, 1x2, 1x1).
static Tile plan_tile(int nkx, int nky, int nkz, int reg_mode, int bank_xor, bool use_mfma,
                      bool prefer_half_lds = false) {
    const long long col = 16LL * bank_rs(nkx, nky, nkz, reg_mode, bank_xor);
    const int nk = nkx * nky * nkz;
    const int lines_min = nk / std::max({nkx, nky, nkz});
    auto make_tile = [&](int xb, int yb) -> Tile {
        const long long bytes = static_cast<long long>(xb) * yb * col;
        return Tile{xb, yb, static_cast<int>(std::max(1LL, kLds / bytes)), bytes};
    };
    if (use_mfma) {
        const std::pair<int, int> mfma_cands[] = {{4, 16}, {4, 8}, {4, 4}};
        for (const auto& [xb, yb] : mfma_cands) {
            if (static_cast<long long>(xb) * yb * col <= kLds / 2) return make_tile(xb, yb);
            if (static_cast<long long>(xb) * yb * col <= kLds) return make_tile(xb, yb);
        }
        return Tile{};
    }
    if (64LL * col <= kLds / 2) return make_tile(8, 8);
    if (32LL * col <= kLds / 2) {
        // When 4x8 yields fewer than 512 lines (e.g. 8x8x1: 32 * 8 = 256) and 8x8 fits kLds,
        // prefer 8x8 for U (512 lines = 1/thr at 512 thr, 1.5x fewer L+R global loads), unless
        // prefer_half_lds requests 2 blocks/CU residency (e.g. nc <= 8 scalar decode).
        if (!prefer_half_lds && 32 * lines_min < kThreads && 64LL * col <= kLds) return make_tile(8, 8);
        return make_tile(4, 8);
    }
    const std::pair<int, int> full_bal[] = {{8, 8}, {4, 8}, {4, 4}};
    for (const auto& [xb, yb] : full_bal)
        if (static_cast<long long>(xb) * yb * col <= kLds) return make_tile(xb, yb);
    const std::pair<int, int> tail[] = {{2, 4}, {1, 8}, {1, 4}, {1, 2}, {1, 1}};
    for (long long budget : {kLds / 2, kLds})
        for (const auto& [xb, yb] : tail)
            if (static_cast<long long>(xb) * yb * col <= budget) return make_tile(xb, yb);
    return Tile{};
}

struct DecodePlan {
    long long ngrp = 1;
    long long t_groups = 1;
};

// Joint 2-D (t_groups, ngrp) search over base = n_cblk * nb * nyb items and `pairs` (a, xb) pairs:
// L2-aware co-scheduling across MI250X's 8 MiB L2: ROCm has BT_REG = 1 (zero register reuse across
// sequential trials), so tb_max > 1 re-reads V/Pc/trial-invariant leg from HBM tb_max times when
// active_v exceeds L2. Prefer t_groups = bt so all trials of the same yb tile run concurrently on
// neighboring CUs and share V, Pc, and the trial-invariant leg in L2, before splitting pairs across
// phases (ngrp > 1) when total blocks under-fill CUs.
static DecodePlan plan_decode_grid(long long base, long long pairs, long long bt,
                                   long long slots_resident, long long slot_bytes, long long u_bytes,
                                   long long v_unit_bytes = 0, long long nxb = 1,
                                   long long nb_cblk = 1, long long nyb = 1) {
    DecodePlan best{1, 1};
    double best_cost = 1e30;
    const long long slots = std::max(1LL, slots_resident);
    const long long u_cap = std::max(bt * base * slot_bytes, std::min(256LL << 20, bt * u_bytes));
    const long long max_scratch = std::min(u_cap, std::max(32LL << 20, (bt * u_bytes) / 4));
    constexpr long long kL2Budget = 6LL << 20;  // effective usable share of MI250X 8 MiB L2
    const long long eff_nbc = std::max(1LL, nb_cblk);
    const long long eff_nyb = std::max(1LL, nyb);
    const long long eff_nxb = std::max(1LL, nxb);
    for (long long t_grp = 1; t_grp <= bt; ++t_grp) {
        const long long tb_max = (bt + t_grp - 1) / t_grp;
        const long long actual_tg = (bt + tb_max - 1) / tb_max;
        if (actual_tg != t_grp) continue;
        const long long active_yb = std::min(
            eff_nyb, (slots + eff_nbc * t_grp - 1) / (eff_nbc * t_grp));
        for (long long ngrp = 1; ngrp <= pairs; ++ngrp) {
            const long long per = (pairs + ngrp - 1) / ngrp;
            const long long actual_ng = (pairs + per - 1) / per;
            if (actual_ng != ngrp) continue;
            if (ngrp > 1 && bt * base * ngrp * slot_bytes > max_scratch) break;
            const long long total_blocks = base * ngrp * t_grp;
            const long long waves = (total_blocks + slots - 1) / slots;
            double trial_factor = 1.0;
            if (tb_max > 1) {
                const long long x_strip = std::min(eff_nxb, per);
                const long long active_v = active_yb * x_strip * v_unit_bytes;
                const double evict = (active_v > kL2Budget)
                    ? 1.0
                    : (0.15 * static_cast<double>(active_v) / static_cast<double>(kL2Budget));
                trial_factor = 1.0 + (0.08 + 0.50 * evict) *
                               static_cast<double>(tb_max - 1) / static_cast<double>(tb_max);
            }
            const double flush_pen = ((ngrp > 1) ? 3.5 : 0.5) * static_cast<double>(tb_max);
            const double cost = static_cast<double>(waves) *
                                (static_cast<double>(per * tb_max) * trial_factor + flush_pen);
            if (cost < best_cost) {
                best_cost = cost;
                best.ngrp = ngrp;
                best.t_groups = t_grp;
            }
            if (ngrp > 1 && total_blocks >= 4 * slots) break;
        }
    }
    return best;
}

struct Built {
    rtc::Function fn = nullptr;
    Tile tile;
    int threads = 0;
    int minb = 1;
    int reg_mode = 0;
    int use_mfma = 0;
    int n_cblk = 1;
    int nc_chunk = 1;
};
using Key = std::tuple<int, int, int, int, int, int, int, int, int>;  // dev, nkx, nky, nkz, K, conj, decode nc (0: U), vreal, saddr32
static std::mutex g_mu;
static std::map<Key, Built> g_cache;
static std::map<Key, std::string> g_fail;

static ffi::Error build(int nkx, int nky, int nkz, int K, int conj, int nc, int vreal, int saddr32,
                        std::string_view cache_dir, const Built** out) {
    int dev = 0;
    LORRAX_GPU_CHECK(lrx::gpu::get_device(&dev));
    const Key key{dev, nkx, nky, nkz, K, conj, nc, vreal, saddr32};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (auto it = g_cache.find(key); it != g_cache.end()) { *out = &it->second; return ffi::Error::Success(); }
        if (auto it = g_fail.find(key); it != g_fail.end())
            return fail("kdft-kconv-outer-build", "(cached failure) " + it->second);
    }
    std::string arch;
    LORRAX_GPU_CHECK(lrx::gpu::device_arch(dev, &arch));

    const int nk = nkx * nky * nkz;
    const int reg_mode = select_reg_mode(nkx, nky, nkz);
    const int bank_xor = (reg_mode == 0 && nk == 64) ? 1 : 0;
    const long long col_bytes = 16LL * bank_rs(nkx, nky, nkz, reg_mode, bank_xor);
    // Unlock 4x16 MFMA at nc >= 8 (50%+ MFMA fill = 23.9 TF/s = 2x scalar FP64 VALU plus 16x Pc
    // reuse and coalesced 64-byte Pc loads).  For nc < 8 (e.g. nc <= 4), when a half-LDS balanced
    // tile (8x8 or 4x8, <= 32 KiB) fits, keep coalesced full-occupancy (k, c, yi) scalar decode at
    // 2 blocks/CU (0 AGPRs, 100% active lanes on 5x5x1 and 4x4x4).
    const bool scalar_half_lds = (nc > 0 && nc < 8) && (32LL * col_bytes <= kLds / 2);

    const int max_axis = std::max({nkx, nky, nkz});
    int use_mfma = 0, mb_chunk = 1, n_cblk = 1, nc_chunk = std::max(nc, 1);
    int mfma_threads = kThreads;
    if (nc > 0 && !scalar_half_lds && mfma_target(arch)) {
        const Tile mt = plan_tile(nkx, nky, nkz, reg_mode, bank_xor, /*use_mfma=*/true);
        if (mt.xb >= 4 && mt.yb >= 4) {
            const int mb16 = (nc + 15) / 16;
            // Full-LDS MFMA grids with max_axis <= 6 (e.g. 4x4x4, 6x6x1, 4x4x3): unlock 1024
            // threads (NW=16, 4 waves/SIMD = 16 waves/CU) when KW <= 4 (<= 64 AGPRs, <= 128 total
            // regs -> 0 spills, 2x occupancy, 1-pass load_t and FFT).
            int cand_thr = kThreads;
            int tile_max = kMfmaTileMax;
            if (mt.bpc == 1 && max_axis <= 6) {
                constexpr int nw16 = kThreads1024 / 64;
                const int kw16 = (nk + nw16 - 1) / nw16;
                if (kw16 <= kMfmaTileMaxHighOcc) {
                    cand_thr = kThreads1024;
                    tile_max = kMfmaTileMaxHighOcc;
                }
            }
            const int nw = cand_thr / 64;
            const int kw = (nk + nw - 1) / nw;
            if (kw <= tile_max) {
                const int cand_mb = std::min(mb16, std::max(1, tile_max / kw));
                const int cand_cblk = (mb16 + cand_mb - 1) / cand_mb;
                if (cand_cblk <= kMaxCBlocks) {
                    use_mfma = 1;
                    mfma_threads = cand_thr;
                    mb_chunk = cand_mb;
                    n_cblk = cand_cblk;
                    nc_chunk = (n_cblk == 1) ? nc : (mb_chunk * 16);
                }
            }
        }
    }

    const Tile t = plan_tile(nkx, nky, nkz, reg_mode, bank_xor, use_mfma != 0,
                             /*prefer_half_lds=*/scalar_half_lds);
    if (t.xb == 0) {
        std::ostringstream os;
        os << "got k-grid (" << nkx << "," << nky << "," << nkz << ") whose padded column needs "
           << col_bytes << " B; want it in a block's " << kLds / 1024
           << " KiB of LDS (the outer load's resident k-box tile); the router keeps such grids on the XLA "
              "encode + kdft mode 2 chain (ffi.fft.klead_outer_refusal)";
        return fail("kdft-kconv-outer-tile", os.str(), ffi::ErrorCode::kInvalidArgument);
    }

    int threads = kThreads;
    int e_kc = 1;
    if (nc == 0) {
        const int lines_min = nk / std::max({nkx, nky, nkz});
        // Drop to 256 threads only when >= 2 blocks/CU fit AND all lines finish in 1 pass (<= 256);
        // keeps 512 threads on 4x4x4 (32*16 = 512, 16 waves/CU) and 5x5x1 (64*5 = 320, 1 pass).
        threads = (t.bpc >= 2 && t.xb * t.yb * lines_min <= 256) ? 256 : kThreads;
    } else if (use_mfma) {
        threads = mfma_threads;
    } else if (scalar_half_lds) {
        const long long kcy = static_cast<long long>(nk) * nc * t.yb;
        const int lines_min = nk / std::max({nkx, nky, nkz});
        threads = (kcy <= 256 && t.xb * t.yb * lines_min <= 256) ? 256 : kThreads;
        e_kc = static_cast<int>((kcy + threads - 1) / threads);
    } else {
        const long long kcy = static_cast<long long>(nk) * nc * t.yb;
        long long cand = (kcy + threads - 1) / threads;
        if (cand > kAccMax) {
            threads = 2 * kThreads;
            cand = (kcy + threads - 1) / threads;
        }
        if (cand > kAccMax) {
            std::ostringstream os;
            os << "got k-grid (" << nkx << "," << nky << "," << nkz << ") nc=" << nc << ", " << cand
               << " decode accumulators per thread at " << threads << " threads; want <= " << kAccMax
               << " (registers); the router keeps such shapes on the outer conv + XLA decode "
                  "(ffi.fft.klead_outer_decode_refusal)";
            return fail("kdft-kconv-outer-decode-tile", os.str(), ffi::ErrorCode::kInvalidArgument);
        }
        e_kc = static_cast<int>(cand);
    }
    // Occupancy target (blocks/CU):
    //   * MFMA half-LDS (bpc >= 2, threads <= 512): minb = 2 (16 waves/CU = 4 waves/SIMD, 128 reg cap)
    //     when AGPRs fit with >= 64 VGPR headroom (<= 64 AGPR for max_axis <= 6, <= 32 AGPR for <= 8).
    //   * MFMA full-LDS 1024-thr: minb = 1 (already 16 waves/CU = 4 waves/SIMD via LRX_WAVES_PER_EU).
    //   * U / scalar decode: minb = 2 when half-LDS, threads <= 512, max_axis <= 8, and e_kc <= 12.
    const int kw_used = use_mfma ? ((nk + (threads / 64) - 1) / (threads / 64)) : 0;
    int minb = 1;
    if (use_mfma) {
        if (t.bpc >= 2 && threads <= kThreads &&
            ((max_axis <= 6 && kw_used * mb_chunk <= kMfmaTileMaxHighOcc) ||
             (max_axis <= 8 && kw_used * mb_chunk <= 2))) {
            minb = 2;
        }
    } else if (t.bpc >= 2 && threads <= kThreads && max_axis <= 8 && (nc == 0 || e_kc <= 12)) {
        minb = 2;
    }

    rtc::Program prog;
    prog.src = kKernelSrc;
    prog.name = "lrx_kconv_outer";
    prog.kernel = nc > 0 ? "lrx_kconv_outer_decode" : "lrx_kconv_outer";
    prog.headers = {{lorrax_ffi::kbox::kHeaderName, lorrax_ffi::kbox::kHeaderSrc}};
    prog.defs = {rtc::kOptOption, "-std=c++17", rtc::arch_option(arch),
                 "-DLRX_NX=" + std::to_string(nkx), "-DLRX_NY=" + std::to_string(nky),
                 "-DLRX_NZ=" + std::to_string(nkz), "-DLRX_K=" + std::to_string(K),
                 "-DLRX_XB=" + std::to_string(t.xb), "-DLRX_YB=" + std::to_string(t.yb),
                 "-DLRX_NT=" + std::to_string(threads), "-DLRX_MINB=" + std::to_string(minb),
                 "-DLRX_CONJ=" + std::to_string(conj),
                 "-DLRX_DECODE=" + std::to_string(nc > 0 ? 1 : 0), "-DLRX_NC=" + std::to_string(std::max(nc, 1)),
                 "-DLRX_VREAL=" + std::to_string(vreal), "-DLRX_REGMODE=" + std::to_string(reg_mode),
                 "-DLRX_BANK_XOR=" + std::to_string(bank_xor),
                 "-DLRX_DECODE_MFMA=" + std::to_string(use_mfma),
                 "-DLRX_MB_CHUNK=" + std::to_string(mb_chunk),
                 "-DLRX_NC_CHUNK=" + std::to_string(nc_chunk),
                 "-DLRX_E_KC=" + std::to_string(e_kc),
                 "-DLRX_SADDR32=" + std::to_string(saddr32)};
    prog.extra_key = "kconv-outer-v6";
    const std::string key_hex = rtc::hex16(rtc::key(prog, nullptr));
    const std::string dir(cache_dir);
    std::string path;
    if (!dir.empty()) {
        std::ostringstream name;
        name << dir << "/kconv_outer_" << (nc > 0 ? "decode_" : "") << nkx << "x" << nky << "x" << nkz << "_K" << K
             << (nc > 0 ? "_nc" + std::to_string(nc) : std::string()) << (conj ? "_conj" : "")
             << (vreal ? "_vr" : "") << (use_mfma ? "_mfma" : "") << "_r" << reg_mode
             << (bank_xor ? "_bx" : "") << (saddr32 ? "" : "_a64")
             << "_" << rtc::arch_tag(arch) << "_" << key_hex << rtc::kImageExt;
        path = name.str();
    }
    rtc::Image img;
    std::string where, err;
    if (!rtc::build(prog, dir, path, key_hex, &img, &where, &err)) {
        std::lock_guard<std::mutex> lock(g_mu);
        g_fail.emplace(key, where + " -- " + err);
        return fail("kdft-kconv-outer-build", where + " -- " + err);
    }
    if (!img.from_disk)
        std::fprintf(stderr, "[kconv_outer] " LRX_RTC_API " %s %s kgrid=(%d,%d,%d) K=%d%s%s%s%s %s tile=%dx%d "
                     "reg=%d bx=%d threads=%d minb=%d cblk=%d lds=%lld B in %.1f ms%s\n",
                     img.rebuilt_bad ? "rebuilt (cached image refused)" : "built",
                     nc > 0 ? "decode" : "U", nkx, nky, nkz, K, conj ? " conj" : "",
                     vreal ? " vr" : "", use_mfma ? " mfma" : "",
                     nc > 0 ? (" nc=" + std::to_string(nc)).c_str() : "", arch.c_str(), t.xb, t.yb,
                     reg_mode, bank_xor, threads, minb, n_cblk, t.smem, img.ms, img.stored ? " (stored)" : "");
    Built b;
    b.fn = img.fn;
    b.tile = t;
    b.threads = threads;
    b.minb = minb;
    b.reg_mode = reg_mode;
    b.use_mfma = use_mfma;
    b.n_cblk = n_cblk;
    b.nc_chunk = nc_chunk;
    std::lock_guard<std::mutex> lock(g_mu);
    auto [it, inserted] = g_cache.emplace(key, b);
    if (!inserted && img.mod != nullptr && rtc::driver_api().ModuleUnload != nullptr) {
        (void)rtc::driver_api().ModuleUnload(img.mod);
    }
    *out = &it->second;
    return ffi::Error::Success();
}

// Shape checks shared by both targets; fills the geometry's (na, mx, nb, my, K, vreal, bl, br).
static ffi::Error check(ffi::AnyBuffer L, ffi::AnyBuffer R, ffi::AnyBuffer V, int64_t nkx, int64_t nky,
                        int64_t nkz, bool allow_batch, OuterGeo* g, int64_t* K, int* vreal, int64_t* bl_out,
                        int64_t* br_out) {
    auto bad = [](const std::string& why) { return fail("kdft-kconv-outer-operands", why, ffi::ErrorCode::kInvalidArgument); };
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > kAxisMax || nky > kAxisMax || nkz > kAxisMax)
        return fail("kdft-axis", "want every k axis in [1, " + std::to_string(kAxisMax) + "] (the stage's direct-DFT "
                    "line); the router keeps longer axes on the unfused chain", ffi::ErrorCode::kInvalidArgument);
    const auto C = ffi::DataType::C128;
    const auto F = ffi::DataType::F64;
    if (L.element_type() != C || R.element_type() != C || (V.element_type() != C && V.element_type() != F))
        return bad("operands L, R must be complex128 and V must be complex128 or float64");
    *vreal = V.element_type() == F ? 1 : 0;
    const int64_t nk = nkx * nky * nkz;
    auto ld = L.dimensions(), rd = R.dimensions(), vd = V.dimensions();
    const bool lb = allow_batch && ld.size() == 5;
    const bool rb = allow_batch && rd.size() == 5;
    if ((!lb && ld.size() != 4) || (!rb && rd.size() != 4) || vd.size() != 3)
        return bad("want L ([bl,]nk,na,mx,K), R ([br,]nk,K,nb,my), V (mx,my,nk)");
    const int lo = lb ? 1 : 0, ro = rb ? 1 : 0;
    const int64_t bl = lb ? ld[0] : 1, br = rb ? rd[0] : 1;
    const int64_t na = ld[lo + 1], mx = ld[lo + 2], k = ld[lo + 3], nb = rd[ro + 2], my = rd[ro + 3];
    if (ld[lo + 0] != nk || rd[ro + 0] != nk || rd[ro + 1] != k || vd[0] != mx || vd[1] != my || vd[2] != nk || k < 1)
        return bad("want L ([bl,]nk,na,mx,K), R ([br,]nk,K,nb,my), V (mx,my,nk) with nk = nkx*nky*nkz, K >= 1");
    if (na >= (1LL << 31) || mx >= (1LL << 31) || nb >= (1LL << 31) || my >= (1LL << 31) ||
        k >= (1LL << 31) || bl >= (1LL << 31) || br >= (1LL << 31))
        return bad("operand dimensions exceed int32 OuterGeo range");
    g->na = static_cast<int>(na); g->mx = static_cast<int>(mx);
    g->nb = static_cast<int>(nb); g->my = static_cast<int>(my);
    *K = k;
    *bl_out = bl;
    *br_out = br;
    return ffi::Error::Success();
}

static ffi::Error launch(const Built* b, long long blocks, lrx::gpu::Stream stream, void** args) {
    const rtc::Result r = rtc::driver_api().LaunchKernel(
        b->fn, static_cast<unsigned>(blocks), 1, 1, b->threads, 1, 1, static_cast<unsigned>(b->tile.smem),
        reinterpret_cast<rtc::Stream>(stream), args, nullptr);
    if (r != rtc::kOk) return fail("kdft-kconv-outer-launch", LRX_MODULE_API "ModuleLaunchKernel: " + rtc::err_string(r));
    return ffi::Error::Success();
}

// L (nk, na, mx, K), R (nk, K, nb, my), V (mx, my, nk) [c128 or f64] -> U (nk, na, mx, nb, my), complex128.
static ffi::Error KleadOuter(lrx::gpu::Stream stream, ffi::AnyBuffer L, ffi::AnyBuffer R, ffi::AnyBuffer V,
                             ffi::Result<ffi::AnyBuffer> U, int64_t nkx, int64_t nky, int64_t nkz, double scale,
                             int64_t conj_r, std::string_view cubin_dir) {
    OuterGeo g{};
    int64_t K = 0, bl = 1, br = 1;
    int vreal = 0;
    FFI_RETURN_IF_ERROR(check(L, R, V, nkx, nky, nkz, false, &g, &K, &vreal, &bl, &br));
    (void)bl;
    (void)br;
    const int64_t nk = nkx * nky * nkz;
    auto ud = U->dimensions();
    if (U->element_type() != ffi::DataType::C128 || ud.size() != 5 || ud[0] != nk || ud[1] != g.na ||
        ud[2] != g.mx || ud[3] != g.nb || ud[4] != g.my)
        return fail("kdft-kconv-outer-operands", "want U (nk,na,mx,nb,my) c128", ffi::ErrorCode::kInvalidArgument);
    if (g.na == 0 || g.mx == 0 || g.nb == 0 || g.my == 0) return ffi::Error::Success();
    const int saddr32 = (nk * g.na * g.mx * K < kSaddrMaxElems && nk * K * g.nb * g.my < kSaddrMaxElems) ? 1 : 0;
    const Built* b = nullptr;
    FFI_RETURN_IF_ERROR(build(static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz), static_cast<int>(K),
                              conj_r ? 1 : 0, 0, vreal, saddr32, cubin_dir, &b));
    const long long nxb = ((long long)g.mx + b->tile.xb - 1) / b->tile.xb;
    const long long nyb = ((long long)g.my + b->tile.yb - 1) / b->tile.yb;
    // Groups of (x block, a) pairs per (y block, b): about eight resident waves of items (the CUDA rule).
    const long long slots = static_cast<long long>(lrx::gpu::current_device_multiprocessor_count()) * b->tile.bpc;
    const long long base = (long long)g.nb * nyb, pairs = (long long)g.na * nxb;
    long long ngrp = std::max(1LL, std::min(pairs, (8 * slots + base - 1) / base));
    const long long per = (pairs + ngrp - 1) / ngrp;
    ngrp = std::max(1LL, (pairs + per - 1) / per);
    const long long items = base * ngrp;
    if (pairs >= (1LL << 31) || items >= (1LL << 31))
        return fail("kdft-kconv-outer-operands", "too many (pair, item) blocks for int32 OuterGeo");
    g.nxb = static_cast<int>(nxb);
    g.nyb = static_cast<int>(nyb);
    g.ngrp = static_cast<int>(ngrp);
    g.per = static_cast<int>(per);
    g.items = static_cast<int>(items);
    g.combos = static_cast<int>(items);
    g.nc = 0;
    g.bt = 1; g.t_groups = 1; g.n_cblk = 1; g.work = g.items;
    g.l_stride = 0; g.r_stride = 0; g.a_stride = 0;
    g.scale = scale;
    const void* lp = L.untyped_data();
    const void* rp = R.untyped_data();
    const void* vp = V.untyped_data();
    void* up = U->untyped_data();
    void* args[] = {(void*)&lp, (void*)&rp, (void*)&vp, (void*)&up, (void*)&g};
    return launch(b, std::min<long long>(g.items, 2147483647LL), stream, args);
}

// L ([bl,] nk, na, mx, K), R ([br,] nk, K, nb, my), V (mx, my, nk) [c128 or f64], Pc (nk, nc, na, mx)
// -> A ([bt,] nk, nc, nb, my), complex128.  Scratch: the combo slots and one counter per (t, c_blk, item)
// (only when an item is split into phases).
static ffi::Error KleadOuterDecode(lrx::gpu::Stream stream, ffi::ScratchAllocator scratch, ffi::AnyBuffer L,
                                   ffi::AnyBuffer R, ffi::AnyBuffer V, ffi::AnyBuffer Pc,
                                   ffi::Result<ffi::AnyBuffer> A, int64_t nkx, int64_t nky, int64_t nkz,
                                   double scale, int64_t conj_r, std::string_view cubin_dir) {
    OuterGeo g{};
    int64_t K = 0, bl = 1, br = 1;
    int vreal = 0;
    FFI_RETURN_IF_ERROR(check(L, R, V, nkx, nky, nkz, true, &g, &K, &vreal, &bl, &br));
    const int64_t nk = nkx * nky * nkz;
    auto pd = Pc.dimensions(), ad = A->dimensions();
    const bool any_bat = L.dimensions().size() == 5 || R.dimensions().size() == 5;
    const bool a_bat = ad.size() == 5;
    const auto C = ffi::DataType::C128;
    if (Pc.element_type() != C || A->element_type() != C || pd.size() != 4 || (a_bat != any_bat) ||
        (!a_bat && ad.size() != 4))
        return fail("kdft-kconv-outer-operands", "want Pc (nk,nc,na,mx) and A ([bt,]nk,nc,nb,my) c128",
                    ffi::ErrorCode::kInvalidArgument);
    const int ao = a_bat ? 1 : 0;
    const int64_t bt = a_bat ? ad[0] : 1;
    if ((bl != 1 && bl != bt) || (br != 1 && br != bt) || bt < 0 || pd[0] != nk || pd[2] != g.na ||
        pd[3] != g.mx || ad[ao + 0] != nk || ad[ao + 1] != pd[1] || ad[ao + 2] != g.nb || ad[ao + 3] != g.my ||
        pd[1] < 1)
        return fail("kdft-kconv-outer-operands", "want Pc (nk,nc,na,mx) and A ([bt,]nk,nc,nb,my) c128",
                    ffi::ErrorCode::kInvalidArgument);
    if (pd[1] >= (1LL << 31) || bt >= (1LL << 31))
        return fail("kdft-kconv-outer-operands", "nc or bt exceeds int32 OuterGeo range",
                    ffi::ErrorCode::kInvalidArgument);
    g.nc = static_cast<int>(pd[1]);
    if (bt == 0 || g.na == 0 || g.mx == 0 || g.nb == 0 || g.my == 0) {
        if (A->size_bytes() > 0) {
            LORRAX_GPU_CHECK(lrx::gpu::memset_async(A->untyped_data(), 0, A->size_bytes(), stream));
        }
        return ffi::Error::Success();
    }
    const int saddr32 = (nk * g.na * g.mx * K < kSaddrMaxElems &&
                         nk * K * g.nb * g.my < kSaddrMaxElems &&
                         nk * g.nc * g.na * g.mx < kSaddrMaxElems) ? 1 : 0;
    const Built* b = nullptr;
    FFI_RETURN_IF_ERROR(build(static_cast<int>(nkx), static_cast<int>(nky), static_cast<int>(nkz), static_cast<int>(K),
                              conj_r ? 1 : 0, g.nc, vreal, saddr32, cubin_dir, &b));
    const long long nxb = ((long long)g.mx + b->tile.xb - 1) / b->tile.xb;
    const long long nyb = ((long long)g.my + b->tile.yb - 1) / b->tile.yb;
    const long long items = (long long)g.nb * nyb, pairs = (long long)g.na * nxb;
    const long long n_cblk = b->n_cblk;
    const long long citems = n_cblk * items;
    const long long slot_bytes = nk * b->nc_chunk * b->tile.yb * 16;
    // Half-LDS MFMA with minb=2 achieves 2 resident blocks/CU (16 waves/CU); full-LDS 1024-thr
    // MFMA runs 1 block/CU (16 waves/CU); scalar half-LDS decode with minb=2 runs up to 1024/threads.
    const int eff_bpc = b->use_mfma
        ? std::min(b->tile.bpc, b->minb)
        : std::min(b->tile.bpc, std::max(1, (b->minb >= 2 ? 1024 : 512) / b->threads));
    const long long resident = static_cast<long long>(lrx::gpu::current_device_multiprocessor_count()) * eff_bpc;
    const long long v_unit_bytes = static_cast<long long>(b->tile.xb) * b->tile.yb * nk * (vreal ? 8LL : 16LL);
    const DecodePlan dp = plan_decode_grid(
        citems, pairs, bt, resident, slot_bytes, nk * (long long)g.na * g.mx * g.nb * g.my * 16,
        v_unit_bytes, nxb, (long long)g.nb * n_cblk, nyb);
    const long long per = (pairs + dp.ngrp - 1) / dp.ngrp;
    const long long combos = citems * dp.ngrp;
    const long long work = combos * dp.t_groups;
    if (pairs >= (int64_t(1) << 31) || work >= (int64_t(1) << 31) || bt * citems >= (int64_t(1) << 31))
        return fail("kdft-kconv-outer-operands", "too many (trial_group, phase, c_blk, item) blocks");
    g.nxb = static_cast<int>(nxb);
    g.nyb = static_cast<int>(nyb);
    g.ngrp = static_cast<int>(dp.ngrp);
    g.t_groups = static_cast<int>(dp.t_groups);
    g.n_cblk = static_cast<int>(n_cblk);
    g.per = static_cast<int>(per);
    g.items = static_cast<int>(items);
    g.combos = static_cast<int>(combos);
    g.work = static_cast<int>(work);
    g.bt = static_cast<int>(bt);
    g.l_stride = bl > 1 ? nk * (long long)g.na * g.mx * K : 0;
    g.r_stride = br > 1 ? nk * K * (long long)g.nb * g.my : 0;
    g.a_stride = nk * (long long)g.nc * g.nb * g.my;
    g.scale = scale;
    void* sp = nullptr;
    void* np = nullptr;
    if (g.ngrp > 1) {
        std::optional<void*> sl = scratch.Allocate(static_cast<size_t>(bt * g.combos * slot_bytes));
        std::optional<void*> cn = scratch.Allocate(static_cast<size_t>(bt * citems * sizeof(int)));
        if (!sl.has_value() || !cn.has_value())
            return fail("kdft-kconv-outer-scratch", "scratch allocation (slots, counters)");
        sp = *sl;
        np = *cn;
        LORRAX_GPU_CHECK(lrx::gpu::memset_async(np, 0, static_cast<size_t>(bt * citems * sizeof(int)), stream));
    }
    const void* lp = L.untyped_data();
    const void* rp = R.untyped_data();
    const void* vp = V.untyped_data();
    const void* cp = Pc.untyped_data();
    void* ap = A->untyped_data();
    void* args[] = {(void*)&lp, (void*)&rp, (void*)&vp, (void*)&cp, (void*)&ap, (void*)&sp, (void*)&np, (void*)&g};
    const long long grid = (g.ngrp == 1) ? std::min<long long>(g.work, 2147483647LL)
                                         : std::min<long long>(g.work, resident);
    return launch(b, grid, stream, args);
}

}  // namespace lorrax_ffi::kconv_outer_rocm

extern "C" int LRX_C_ENTRY(lrx_kconv_outer_prebuild)(int dev, int nkx, int nky, int nkz, int K, int conj, int nc,
                                                     int vreal, const char* cache_dir, char* why, int why_len) {
    auto say = [&](const std::string& m) {
        if (why && why_len > 0) std::snprintf(why, static_cast<size_t>(why_len), "%s", m.c_str());
        return 1;
    };
    if (nkx < 1 || nky < 1 || nkz < 1 || nkx > lorrax_ffi::kconv_outer_rocm::kAxisMax ||
        nky > lorrax_ffi::kconv_outer_rocm::kAxisMax || nkz > lorrax_ffi::kconv_outer_rocm::kAxisMax || K < 1 ||
        nc < 0)
        return say("invalid kconv_outer prebuild parameters");
    int prev = 0;
    if (dev >= 0 && (lrx::gpu::get_device(&prev) != lrx::gpu::kSuccess || lrx::gpu::set_device(dev) != lrx::gpu::kSuccess))
        return say("could not select device " + std::to_string(dev));
    const lorrax_ffi::kconv_outer_rocm::Built* b = nullptr;
    const xla::ffi::Error e = lorrax_ffi::kconv_outer_rocm::build(
        nkx, nky, nkz, K, conj ? 1 : 0, nc, vreal ? 1 : 0, /*saddr32=*/1, cache_dir ? cache_dir : "", &b);
    if (dev >= 0) lrx::gpu::set_device(prev);
    return e.success() ? 0 : say(e.message());
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKconvKleadOuterFfi, lorrax_ffi::kconv_outer_rocm::KleadOuter,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Arg<xla::ffi::AnyBuffer>()     // L (nk, na, mx, K)
        .Arg<xla::ffi::AnyBuffer>()     // R (nk, K, nb, my)
        .Arg<xla::ffi::AnyBuffer>()     // V (mx, my, nk), R space, k-minor
        .Ret<xla::ffi::AnyBuffer>()     // U (nk, na, mx, nb, my)
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_r")
        .Attr<std::string_view>("cubin_dir"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KDftKconvKleadOuterDecodeFfi, lorrax_ffi::kconv_outer_rocm::KleadOuterDecode,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<lrx::gpu::Stream>>()
        .Ctx<xla::ffi::ScratchAllocator>()   // the combo slots and the item counters
        .Arg<xla::ffi::AnyBuffer>()     // L ([bl,] nk, na, mx, K)
        .Arg<xla::ffi::AnyBuffer>()     // R ([br,] nk, K, nb, my)
        .Arg<xla::ffi::AnyBuffer>()     // V (mx, my, nk), R space, k-minor
        .Arg<xla::ffi::AnyBuffer>()     // Pc (nk, nc, na, mx)
        .Ret<xla::ffi::AnyBuffer>()     // A ([bt,] nk, nc, nb, my)
        .Attr<int64_t>("nkx")
        .Attr<int64_t>("nky")
        .Attr<int64_t>("nkz")
        .Attr<double>("scale")
        .Attr<int64_t>("conj_r")
        .Attr<std::string_view>("cubin_dir"));
