"""Wave 47 unit tests (Builder W47-B): Dual-cluster kconv_outer_decode invariants.

Pure-Python + lightweight g++ checks (no GPU or heavy XLA execution required):
1. CUDA ``klead_outer_decode_refusal`` accepts ``4x4x4 nc=24/32/48``, ``8x8x1 nc=24/32``,
   and odd ``nc`` tails via in-kernel ``c_blk`` (gated on ``kw <= 8``), with exact ``rs = nk | 1``
   SMEM parity for ``reg_mode > 0`` vs padded ``reg_mode == 0``.
2. ROCm ``kdft_outer_decode_refusal`` 1:1 parity with ``kconv_outer_rocm_ffi.cc::build`` across
   420 ``(kgrid, nc, mfma)`` combinations (``kMaxCBlocks = 8``, ``kMfmaTileMax = 8``,
   ``kMfmaTileMaxHighOcc = 4``, ``LRX_NT = 1024`` on full-LDS ``max_axis <= 6``, ``nc < 8``
   half-LDS scalar boundary, and ``ceil(nk * nc * yb / threads) <= 32``).
3. ``DecodeGeo`` ABI layout (``sizeof == 176``, 8-byte aligned ``n_cblk`` / ``mb_total``, 0 exports)
   and CUDA ``plan_decode_grid`` ``n_cblk`` co-scheduling behavior.
4. ROCm MI250X ``kconv-outer-v5`` invariants: ``LRX_KBOX_NO_UNROLL_DFT`` before
   ``kbox_stage.cuh``, HIP ``LRX_WAVES_PER_EU`` / ``LRX_LAUNCH_BOUNDS``, VGPR trim + ``v_pref`` +
   ``Pc`` pipelining + ``lrx_sched_barrier``, and C++ behavioral verification of L2-aware
   ``plan_decode_grid`` ``t_groups == bt`` co-scheduling on MI250X.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_CPP = _REPO / "src" / "ffi" / "cpp"
_COMMON = _CPP / "common"
_CUFFT = _CPP / "cufft"
_KDFT = _CPP / "kdft"


def _fake_mesh():
    dev = SimpleNamespace(process_index=0, local_hardware_id=0)
    return SimpleNamespace(devices=np.array([[dev]]), shape={"x": 1, "y": 1})


# ---------------------------------------------------------------------------
# 1. CUDA klead_outer_decode_refusal: kw <= 8 & reg_mode > 0 rs parity
# ---------------------------------------------------------------------------


def test_cuda_klead_outer_decode_refusal_cblk_and_rs_parity(monkeypatch):
    from ffi import fft as F
    from ffi.common import ffi_loader

    mesh = _fake_mesh()
    monkeypatch.setattr(F, "klead_outer_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(F, "kconv_backend", lambda *_a, **_k: "mathdx")
    monkeypatch.setattr(ffi_loader, "probe_target", lambda *_a, **_k: (True, "available"))

    # A100 opt-in SMEM (166,912 B) & H100 (232,448 B): 4x4x4 and 8x8x1 accept arbitrarily large nc!
    for kg in ((4, 4, 4), (8, 8, 1)):
        for nc in (4, 8, 16, 20, 24, 28, 32, 36, 48, 64):
            assert F.klead_outer_decode_refusal(mesh, kg, nc, optin=166_912) is None, (kg, nc)
            assert F.klead_outer_decode_refusal(mesh, kg, nc, optin=232_448) is None, (kg, nc)

    # Invalid n_c < 1 refused.
    assert F.klead_outer_decode_refusal(mesh, (4, 4, 4), 0, optin=166_912) is not None

    # kw > 8 (nk > 128) refused even with huge SMEM.
    why_kw = F.klead_outer_decode_refusal(mesh, (12, 12, 1), 8, optin=1 << 20)
    assert why_kw is not None and "kw=" in why_kw

    # Exact rs parity with kconv_outer_cuda_ffi.cc::build_decode:
    # reg_mode > 0 uses (nk | 1); reg_mode == 0 uses ((nx * ny * (nz | 1)) | 1).
    for kg, expect_rm, expect_rs in (
        ((2, 2, 2), 1, 9),    # nk=8 <= 8 -> reg_mode=1 -> rs=9 (was padded 13 before W47)
        ((4, 4, 4), 2, 65),   # nk=64 pow2<=8 -> reg_mode=2 -> rs=65
        ((8, 8, 1), 2, 65),   # nk=64 pow2<=8 -> reg_mode=2 -> rs=65
        ((3, 3, 3), 0, 27),   # non-pow2 -> reg_mode=0 -> rs=27
        ((6, 6, 1), 0, 37),   # non-pow2 -> reg_mode=0 -> rs=37
        ((4, 4, 2), 2, 33),   # nk=32 pow2<=8 -> reg_mode=2 -> rs=33
    ):
        assert F._cuda_outer_decode_reg_mode(kg) == expect_rm
        need = 2 * 64 * 16 * expect_rs
        refuse = F.klead_outer_decode_refusal(mesh, kg, 32, optin=need + 127)
        assert refuse is not None and "+ 128 B" in refuse
        assert F.klead_outer_decode_refusal(mesh, kg, 32, optin=need + 128) is None


# ---------------------------------------------------------------------------
# 2. ROCm kdft_outer_decode_refusal 1:1 parity with kconv_outer_rocm_ffi.cc
# ---------------------------------------------------------------------------


def test_rocm_kdft_outer_decode_refusal_parity_with_cpp(monkeypatch, tmp_path):
    from ffi import fft as F

    monkeypatch.delenv("LORRAX_KDFT_OUTER", raising=False)

    assert F.KDFT_OUTER_THREADS == 512
    assert F.KDFT_OUTER_THREADS_1024 == 1024
    assert F.KDFT_OUTER_MFMA_TILE_MAX == 8
    assert F.KDFT_OUTER_MFMA_TILE_MAX_1024 == 4
    assert F.KDFT_OUTER_MAX_CBLOCKS == 8

    # Key W47 unlocks & boundaries.
    for nc in (1, 4, 7, 8, 16, 20, 24, 28, 32, 36, 48, 64, 65, 96, 128):
        assert F.kdft_outer_decode_refusal((4, 4, 4), nc) == "", (4, 4, 4, nc)
        assert F.kdft_outer_decode_refusal((8, 8, 1), nc) == "", (8, 8, 1, nc)
    assert "GATE kdft-kconv-outer-decode-tile" in F.kdft_outer_decode_refusal((4, 4, 4), 129)
    assert "GATE kdft-kconv-outer-decode-tile" in F.kdft_outer_decode_refusal((8, 8, 1), 129)
    assert F.kdft_outer_decode_refusal((4, 4, 4), 64, mfma=False) == ""
    assert "GATE kdft-kconv-outer-decode-tile" in F.kdft_outer_decode_refusal((4, 4, 4), 65, mfma=False)
    # 5x5x1 & 3x3x3: half-LDS MFMA + 8 c-blocks (up to 256 bands at mb_chunk=2).
    assert F.kdft_outer_decode_refusal((5, 5, 1), 48) == ""
    assert F.kdft_outer_decode_refusal((3, 3, 3), 48) == ""

    if shutil.which("g++") is None:
        return

    rocm_cc = (_KDFT / "kconv_outer_rocm_ffi.cc").read_text(encoding="utf-8")
    m_funcs = re.search(
        r"(struct Tile \{.*?static Tile plan_tile.*?\n\})", rocm_cc, re.S
    )
    assert m_funcs is not None
    # Compile exact C++ tile + MFMA + scalar acceptance mirror from kconv_outer_rocm_ffi.cc.
    grids = [
        (2, 2, 2), (3, 3, 1), (3, 3, 3), (4, 4, 1), (4, 4, 2), (4, 4, 3), (4, 4, 4),
        (5, 5, 1), (5, 5, 2), (5, 5, 3), (6, 6, 1), (6, 6, 6), (8, 8, 1), (12, 12, 1),
        (8, 8, 8), (12, 12, 12),
    ]
    ncs = [1, 4, 7, 8, 12, 16, 20, 24, 32, 48, 64, 65, 128, 129]
    cases_cpp = []
    expected = []
    for kg in grids:
        for nc in ncs:
            for mfma in (1, 0):
                cases_cpp.append(f"{{{kg[0]}, {kg[1]}, {kg[2]}, {nc}, {mfma}}}")
                expected.append((kg, nc, bool(mfma), F.kdft_outer_decode_refusal(kg, nc, mfma=bool(mfma)) == ""))

    cc_path = tmp_path / "rocm_parity.cc"
    exe_path = tmp_path / "rocm_parity"
    cc_path.write_text(
        "#include <algorithm>\n#include <cstdio>\n#include <string>\n#include <utility>\n"
        f'#include "{_CUFFT / "kbox_stage.cuh"}"\n'
        "static constexpr long long kLds = 64LL * 1024;\n"
        "static constexpr int kThreads = 512;\n"
        "static constexpr int kThreads1024 = 1024;\n"
        "static constexpr int kAccMax = 32;\n"
        "static constexpr int kMfmaTileMax = 8;\n"
        "static constexpr int kMfmaTileMaxHighOcc = 4;\n"
        "static constexpr int kMaxCBlocks = 8;\n"
        + m_funcs.group(1)
        + """
struct Case { int nx, ny, nz, nc, mfma; };
static int cpp_accepts(int nkx, int nky, int nkz, int nc, int has_mfma) {
    (void)&mfma_target;
    const int nk = nkx * nky * nkz;
    const int reg_mode = select_reg_mode(nkx, nky, nkz);
    const int bank_xor = (reg_mode == 0 && nk == 64) ? 1 : 0;
    const long long col_bytes = 16LL * bank_rs(nkx, nky, nkz, reg_mode, bank_xor);
    const bool scalar_half_lds = (nc > 0 && nc < 8) && (32LL * col_bytes <= kLds / 2);
    const int max_axis = std::max({nkx, nky, nkz});
    int use_mfma = 0;
    if (nc > 0 && !scalar_half_lds && has_mfma) {
        const Tile mt = plan_tile(nkx, nky, nkz, reg_mode, bank_xor, true);
        if (mt.xb >= 4 && mt.yb >= 4) {
            const int mb16 = (nc + 15) / 16;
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
                if (cand_cblk <= kMaxCBlocks) use_mfma = 1;
            }
        }
    }
    const Tile t = plan_tile(nkx, nky, nkz, reg_mode, bank_xor, use_mfma != 0, scalar_half_lds);
    if (t.xb == 0) return 0;
    if (use_mfma || scalar_half_lds) return 1;
    int threads = kThreads;
    const long long kcy = static_cast<long long>(nk) * nc * t.yb;
    long long cand = (kcy + threads - 1) / threads;
    if (cand > kAccMax) {
        threads = 2 * kThreads;
        cand = (kcy + threads - 1) / threads;
    }
    return cand <= kAccMax ? 1 : 0;
}
int main() {
    const Case cases[] = {"""
        + ", ".join(cases_cpp)
        + """};
    for (const auto& c : cases) {
        std::printf("%d\\n", cpp_accepts(c.nx, c.ny, c.nz, c.nc, c.mfma));
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cc_path), "-o", str(exe_path)],
        check=True,
    )
    out = subprocess.check_output([str(exe_path)], text=True).strip().splitlines()
    assert len(out) == len(expected)
    for got_s, (kg, nc, mfma, py_ok) in zip(out, expected):
        cpp_ok = (got_s == "1")
        assert cpp_ok == py_ok, f"Python/C++ parity mismatch at kg={kg} nc={nc} mfma={mfma}: py={py_ok} cpp={cpp_ok}"


# ---------------------------------------------------------------------------
# 3. DecodeGeo ABI layout (176 B) & CUDA c_blk invariants
# ---------------------------------------------------------------------------


def test_decode_geo_abi_layout_and_cuda_cblk_invariants(tmp_path):
    abi = (_COMMON / "kconv_abi.h").read_text(encoding="utf-8")
    cuda_cc = (_CUFFT / "kconv_outer_cuda_ffi.cc").read_text(encoding="utf-8")

    assert "long long n_cblk, mb_total;" in abi
    assert "static_assert(sizeof(DecodeGeo)    == 176" in abi
    for tok in (
        "#define LRX_CCHUNK 0",
        "static_assert(sizeof(BlockState) <= 128",
        "kconv-outer-dec-v2",
        "g.n_cblk = n_cblk;",
        "g.mb_total = mb;",
        "kw > 8 || mb < 1",
        "const long long eff_cblk = std::max(1LL, n_cblk);",
    ):
        assert tok in cuda_cc, f"missing {tok!r} in kconv_outer_cuda_ffi.cc"

    if shutil.which("g++") is None:
        return

    # Verify DecodeGeo exact size/alignment and CUDA plan_decode_grid n_cblk behavior.
    m_plan = re.search(r"(struct DecodePlan \{.*?static DecodePlan plan_decode_grid.*?\n\})", cuda_cc, re.S)
    assert m_plan is not None
    cc_path = tmp_path / "cuda_cblk_check.cc"
    exe_path = tmp_path / "cuda_cblk_check"
    cc_path.write_text(
        "#include <algorithm>\n#include <cassert>\n#include <cstddef>\n#include <cstdint>\n"
        f'#include "{_COMMON / "kconv_abi.h"}"\n'
        + m_plan.group(1)
        + """
int main() {
    using lorrax_ffi::kconv_abi::DecodeGeo;
    static_assert(sizeof(DecodeGeo) == 176);
    static_assert(offsetof(DecodeGeo, n_cblk) % 8 == 0);
    static_assert(offsetof(DecodeGeo, mb_total) % 8 == 0);
    static_assert(offsetof(DecodeGeo, scale) == 168);

    // 4x4x4 nc=32 (n_cblk=2, mb_chunk=2, bt_reg=1): citems = 2 * 32 = 64.
    auto p4 = plan_decode_grid(64, 32, 4, 108, 64*2*64*16, 64*256*256*16,
                               40LL << 20, 1, 32, 64*64*8, 64*16*8*16, 1, 1, true, 2);
    assert(p4.ngrp == 1 && p4.t_groups >= 2);
    // 8x8x1 nc=32 (n_cblk=4, mb_chunk=1, bt_reg=2): citems = 4 * 32 = 128.
    auto p8 = plan_decode_grid(128, 32, 8, 108, 64*1*64*16, 64*256*256*16,
                               40LL << 20, 1, 32, 64*64*8, 64*8*8*16, 1, 2, true, 4);
    assert(p8.ngrp == 1 && p8.t_groups >= 2);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cc_path), "-o", str(exe_path)],
        check=True,
    )
    subprocess.run([str(exe_path)], check=True)


# ---------------------------------------------------------------------------
# 4. ROCm MI250X kconv-outer-v5 invariants & t_groups co-scheduling
# ---------------------------------------------------------------------------


def test_rocm_kconv_outer_v5_occupancy_vgpr_trim_and_tgroups_cosched(tmp_path):
    rocm_cc = (_KDFT / "kconv_outer_rocm_ffi.cc").read_text(encoding="utf-8")
    rocm_h = (_KDFT / "kconv_outer_kernel.h").read_text(encoding="utf-8")

    # Host planner / cache key / constant invariants.
    for tok in (
        "static constexpr int kThreads1024 = 1024;",
        "static constexpr int kMfmaTileMax = 8;",
        "static constexpr int kMfmaTileMaxHighOcc = 4;",
        "static constexpr int kMaxCBlocks = 8;",
        'prog.extra_key = "kconv-outer-v5";',
        "std::min(b->tile.bpc, b->minb)",
    ):
        assert tok in rocm_cc, f"missing {tok!r} in kconv_outer_rocm_ffi.cc"
    assert "0.08 / static_cast<double>(tb_max)" not in rocm_cc, (
        "old trial_factor penalty forcing t_groups=1 must be removed"
    )

    # Device kernel invariants: LRX_KBOX_NO_UNROLL_DFT before kbox_stage.cuh, HIP waves/EU
    # launch bounds, VGPR trims, V prefetch, Pc prefetch & pipelining, sched barriers.
    no_unroll_pos = rocm_h.find("#define LRX_KBOX_NO_UNROLL_DFT 1")
    kbox_inc_pos = rocm_h.find('#include "kbox_stage.cuh"')
    assert 0 <= no_unroll_pos < kbox_inc_pos
    for tok in (
        "#define LRX_WAVES_PER_EU",
        "#define LRX_LAUNCH_BOUNDS __launch_bounds__(LRX_NT, LRX_WAVES_PER_EU)",
        "__builtin_amdgcn_sched_barrier(0)",
        "constexpr bool kPrefetchV = (TR * n <= LRX_NT) && (NX <= kPrefetchMaxNx);",
        "auto prefetch_pc0 = [&]()",
        "rq += rk;",
        "lrx_sched_barrier();",
    ):
        assert tok in rocm_h, f"missing {tok!r} in kconv_outer_kernel.h"
    assert "__launch_bounds__(LRX_NT, 1)" not in rocm_h
    assert "#pragma unroll 4" not in rocm_h

    # Preprocessor balance on both ROCm files.
    for name, txt in (("kconv_outer_rocm_ffi.cc", rocm_cc), ("kconv_outer_kernel.h", rocm_h)):
        depth = 0
        for ln, line in enumerate(txt.splitlines(), 1):
            s = line.strip()
            if re.match(r"^#\s*(if|ifdef|ifndef)\b", s):
                depth += 1
            elif re.match(r"^#\s*endif\b", s):
                depth -= 1
                assert depth >= 0, f"{name}:{ln}: unmatched #endif"
        assert depth == 0, f"{name}: unbalanced #if/#endif (depth={depth})"

    if shutil.which("g++") is None:
        return

    # Behavioral C++ check of ROCm plan_decode_grid: MI250X L2 co-scheduling picks t_groups == bt!
    m_plan = re.search(r"(struct DecodePlan \{.*?static DecodePlan plan_decode_grid.*?\n\})", rocm_cc, re.S)
    assert m_plan is not None
    cc_path = tmp_path / "rocm_plan_check.cc"
    exe_path = tmp_path / "rocm_plan_check"
    cc_path.write_text(
        "#include <algorithm>\n#include <cassert>\n#include <cstdint>\n"
        + m_plan.group(1)
        + """
int main() {
    // MI250X si34 4x4x4 nc=32 (n_cblk=2, nyb=64, nb=1 -> base=128, nxb=256, pairs=256, bt=8, 110 CUs):
    // V tile = 4*16*64*8 = 32 KiB; strip = 8 MiB -> must co-schedule all 8 trials (t_groups == 8)!
    auto si34_8 = plan_decode_grid(128, 256, 8, 110, 64LL*16*16*16, 64LL*1024*1024*16,
                                   32768LL, 256, 2, 64);
    assert(si34_8.t_groups == 8 && si34_8.ngrp == 1);

    // Larger si34 (my=2048 -> nyb=128, base=256, nxb=512, bt=8): must still pick t_groups == 8!
    auto si34_big = plan_decode_grid(256, 512, 8, 110, 64LL*16*16*16, 64LL*2048*2048*16,
                                     32768LL, 512, 2, 128);
    assert(si34_big.t_groups == 8 && si34_big.ngrp == 1);

    // 4-trial Davidson block on 5x5x1 half-LDS (eff_bpc=2 -> 220 resident blocks):
    // base=64 -> 256 blocks (1.16 waves) co-schedules all 4 trials & splits phases to avoid tail waste;
    // base=110 -> 440 blocks (exact 2 waves) co-schedules all 4 trials with zero scratch (ngrp == 1).
    auto p4 = plan_decode_grid(64, 128, 4, 220, 25LL*16*16*16, 25LL*512*512*16,
                               12800LL, 128, 1, 64);
    assert(p4.t_groups == 4);
    auto p4_full = plan_decode_grid(110, 128, 4, 220, 25LL*16*16*16, 25LL*1024*1024*16,
                                    12800LL, 128, 1, 110);
    assert(p4_full.t_groups == 4 && p4_full.ngrp == 1);

    // Small base=4, bt=8, 110 CUs: co-schedules all 8 trials AND splits phases (ngrp >= 2) to fill CUs.
    auto p_small = plan_decode_grid(4, 32, 8, 110, 64LL*16*16*16, 64LL*128*64*16,
                                    32768LL, 32, 1, 4);
    assert(p_small.t_groups == 8 && p_small.ngrp >= 2);

    // Single trial bt=1 -> t_groups == 1.
    auto p1 = plan_decode_grid(32, 64, 1, 110, 64LL*16*16*16, 64LL*256*256*16,
                               32768LL, 64, 1, 32);
    assert(p1.t_groups == 1 && p1.ngrp >= 2);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cc_path), "-o", str(exe_path)],
        check=True,
    )
    subprocess.run([str(exe_path)], check=True)
