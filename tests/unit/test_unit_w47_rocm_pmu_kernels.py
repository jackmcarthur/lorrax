"""Wave 47 PMU-guided MI250X (gfx90a) kernel occupancy, L2, and direct-DFT unit tests.

Pure-Python static & quantitative verification (no JAX/GPU required) covering:
  1. lg_project: split LRX_LG_BOUNDS_PT0 (256, 6 on ROCm) vs LRX_LG_BOUNDS_PT1 (256, 2),
     AMDGCN ext_vector_type(2) __builtin_nontemporal_store ONLY on write-only w_out/wt_out
     in lrx_lg_project_impl (NEVER in lrx_lg_presum_impl), and cache key lg-project-v3.
  2. Mode 7 unfold (kbox_unfold): 512-thread non-Rader <=16 split plane tier + LRX_MINW
     launch bounds (2 -> 4 waves/SIMD on 12^3 ns=2), lrx_pruned_plane_fwd_store (last_kx
     caching, tmp[4] batched yb staging, ko < 0 check before LDS read, M7Store nt store),
     plane-major (TILEMAJOR=false) + non-temporal scratch writes, and cache key kbox-unfold-v3.
  3. Mode 11/9 rspace (kbox_rspace): widened 1024-thread non-Rader <=12 plane tier + LRX_MINW
     launch bounds, unmerged op=0/1 ChiLoad::direct on split arm (LRX_ARM >= 1) with hoisted
     trs/row loads, plane-major (TILEMAJOR=false) + non-temporal a.y scratch writes, and
     cache key kbox-rspace-v3.
  4. kbox_stage.cuh: LRX_KBOX_NO_UNROLL_DFT guard in axis_pass, line_of<TP> conflict-free
     plane_zy indexing, store_nt + defaulted Plain<C, NT=false> / PlainK<C, NT=false>, and
     CUDA kconv_mathdx_cuda_ffi.cc untouched.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
CPP = ROOT / "src" / "ffi" / "cpp"
KDFT = CPP / "kdft"


def _read(rel: str) -> str:
    return (CPP / rel).read_text(encoding="utf-8")


def _has_rader_factor(n: int) -> bool:
    if n <= 1:
        return False
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n > 1


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


# ---------------------------------------------------------------------------
# 1. Fix 1: lg_project_kernel.h & lg_project_device_ffi.cc
# ---------------------------------------------------------------------------

def test_w47_lg_project_bounds_split_nt_stores_and_cache_key() -> None:
    kh = _read("lg_project/lg_project_kernel.h")
    cc = _read("lg_project/lg_project_device_ffi.cc")

    # Headerless NVRTC/hipRTC invariant preserved.
    assert "#include" not in kh

    # Split bounds: CUDA keeps (256, 4), ROCm gets PT0=(256, 6) and PT1=(256, 2).
    assert "#define LRX_LG_BOUNDS_PT0 __launch_bounds__(LRX_LG_NT, 4)" in kh
    assert "#define LRX_LG_BOUNDS_PT1 __launch_bounds__(LRX_LG_NT, 4)" in kh
    assert "#define LRX_LG_BOUNDS_PT0 __launch_bounds__(LRX_LG_NT, 6)" in kh
    assert "#define LRX_LG_BOUNDS_PT1 __launch_bounds__(LRX_LG_NT, 2)" in kh

    # Every pt0 / copy_trim entrypoint uses LRX_LG_BOUNDS_PT0; every pt1 uses LRX_LG_BOUNDS_PT1.
    for sym in (
        "LRX_LG_ENTRY(lrx_lg_project_z_pt0, lrx_z64, false, LRX_LG_BOUNDS_PT0)",
        "LRX_LG_ENTRY(lrx_lg_project_z_pt1, lrx_z64, true,  LRX_LG_BOUNDS_PT1)",
        "LRX_LG_ENTRY(lrx_lg_project_c_pt0, lrx_z32, false, LRX_LG_BOUNDS_PT0)",
        "LRX_LG_ENTRY(lrx_lg_project_c_pt1, lrx_z32, true,  LRX_LG_BOUNDS_PT1)",
        "LRX_LG_PRESUM_ENTRY(lrx_lg_presum_z_pt0, lrx_z64, false, LRX_LG_BOUNDS_PT0)",
        "LRX_LG_PRESUM_ENTRY(lrx_lg_presum_z_pt1, lrx_z64, true,  LRX_LG_BOUNDS_PT1)",
        "LRX_LG_PRESUM_ENTRY(lrx_lg_presum_c_pt0, lrx_z32, false, LRX_LG_BOUNDS_PT0)",
        "LRX_LG_PRESUM_ENTRY(lrx_lg_presum_c_pt1, lrx_z32, true,  LRX_LG_BOUNDS_PT1)",
    ):
        assert sym in kh, f"missing {sym!r} in lg_project_kernel.h"
    assert "extern \"C\" __global__ void LRX_LG_BOUNDS_PT0 NAME(" in kh

    # AMDGCN ext_vector_type(2) + static_asserts + __builtin_nontemporal_store helper.
    assert "typedef double lrx_nt_v2f64 __attribute__((ext_vector_type(2), __may_alias__));" in kh
    assert "typedef float  lrx_nt_v2f32 __attribute__((ext_vector_type(2), __may_alias__));" in kh
    assert "static_assert(sizeof(lrx_nt_v2f64) == sizeof(lrx_z64) && alignof(lrx_nt_v2f64) == alignof(lrx_z64)" in kh
    assert "static_assert(sizeof(lrx_nt_v2f32) == sizeof(lrx_z32) && alignof(lrx_nt_v2f32) == alignof(lrx_z32)" in kh
    assert kh.count("__builtin_nontemporal_store(") == 2

    # lrx_lg_run_ops and lrx_lg_project_impl use lrx_store_z_nt on w_out/wt_out.
    run_ops_start = kh.index("void lrx_lg_run_ops(")
    presum_start = kh.index("void lrx_lg_presum_impl(")
    copy_start = kh.index("void lrx_lg_copy_trim_impl(")
    proj_start = kh.index("void lrx_lg_project_impl(")

    run_ops_body = kh[run_ops_start:presum_start]
    presum_body = kh[presum_start:copy_start]
    proj_body = kh[proj_start:]

    assert "lrx_store_z_nt(o_w, dst," in run_ops_body
    assert "lrx_store_z_nt(o_wt, dst," in run_ops_body
    assert "lrx_store_z(" not in run_ops_body
    assert "lrx_store_z_nt(o_w, dst," in proj_body
    assert "lrx_store_z_nt(o_wt, dst," in proj_body

    # NEVER use non-temporal store in lrx_lg_presum_impl (sum_out is immediately read by project).
    assert "lrx_store_z_nt" not in presum_body
    assert "__builtin_nontemporal_store" not in presum_body
    assert "lrx_store_z(p_sum, d0," in presum_body
    assert "lrx_store_z(p_sum, d1," in presum_body

    # Cache key bumped for fresh Frontier HSACO rebuild.
    assert 'prog.extra_key = "lg-project-v3";' in cc


# ---------------------------------------------------------------------------
# 2. Fix 2: kbox_unfold_ffi.cc & kbox_unfold_kernel.h
# ---------------------------------------------------------------------------

def test_w47_kbox_unfold_occupancy_minw_pruned_pass_and_nt_stores() -> None:
    cc = _read("kdft/kbox_unfold_ffi.cc")
    kh = _read("kdft/kbox_unfold_kernel.h")

    # Host planner: has_rader_factor, 512-thread non-Rader <=16 split tier, LRX_MINW, cache key v3.
    assert "static constexpr bool has_rader_factor(int n)" in cc
    assert cc.count(
        "const int plane_threads = (ns <= 2 && max_yz <= 16 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 512 : 256;"
    ) == 2
    assert '"-DLRX_MINW=" + std::to_string(mp.minw)' in cc
    assert 'prog.extra_key = "kbox-unfold-v3";' in cc

    # Quantitative split-arm occupancy model for 12^3 ns=2, 16^3 ns=2, 11^3 ns=2, 20^3 ns=2, 12^3 ns=4.
    lds = 65536
    def _m7_split_plan(ny: int, nz: int, ns: int) -> tuple[int, int, int]:
        ss = ns * ns
        pr = ((ny * (nz | 1)) | 1) * 16
        fwd_static = _align16(nz) + 16
        split_avail = lds - fwd_static
        full_t = max(1, split_avail // pr // ss) * ss
        min_yz = min(ny, nz) if nz > 1 else 1
        half_avail = lds // 2 - fwd_static
        half_t = ((half_avail // pr) // ss) * ss if half_avail > 0 else 0
        tile = half_t if (half_t >= ss and half_t * min_yz >= 128) else full_t
        smem = tile * pr
        threads = 512 if (ns <= 2 and max(ny, nz) <= 16 and not _has_rader_factor(ny) and not _has_rader_factor(nz)) else 256
        minw = max(1, min(8, (2 * threads // 256) if (smem + fwd_static <= lds // 2) else (threads // 256)))
        return threads, smem, minw

    t12, s12, w12 = _m7_split_plan(12, 12, 2)
    assert (t12, s12, w12) == (512, 12 * 157 * 16, 4)
    assert s12 + _align16(12) + 16 <= lds // 2  # 30.1 KiB fits 2 blk/CU * 512 thr = 4 waves/SIMD
    assert _m7_split_plan(16, 16, 2)[0] == 512
    assert _m7_split_plan(11, 11, 2)[0] == 256  # Rader prime 11 stays 256
    assert _m7_split_plan(20, 20, 2)[0] == 256  # > 16 stays 256
    assert _m7_split_plan(12, 12, 4)[0] == 256  # ns=4 stays 256

    # Device kernel launch bounds with LRX_MINW + default guard.
    assert "#ifndef LRX_MINW\n#define LRX_MINW 1\n#endif" in kh
    for kern in ("lrx_kbox_m7_plane", "lrx_kbox_m7_pass", "lrx_kbox_m7w_gplane", "lrx_kbox_m7w_pass"):
        assert re.search(rf"__launch_bounds__\(LRX_NT,\s*LRX_MINW\)\s+{kern}\(", kh) is not None, kern

    # lrx_pruned_plane_fwd_store: last_kx cache, tmp[4] batching, ko < 0 check BEFORE sm[...] LDS read.
    p_start = kh.index("void lrx_pruned_plane_fwd_store(")
    p_end = kh.index("struct M7Load {", p_start)
    p_body = kh[p_start:p_end]
    assert "int last_kx = -1;" in p_body
    assert "if (kx != last_kx) {" in p_body
    assert "constexpr int kBatch = 4;" in p_body
    assert "lrx_c2 tmp[kBatch];" in p_body
    assert "if (i < kStageElems)" in p_body
    store_loop = p_body[p_body.index("const int n_pts = NY * n_akz;"):]
    ko_idx = store_loop.index("if (ko < 0) continue;")
    sm_read_idx = store_loop.index("sm[t * G::PR + G::plane_at(p)]")
    assert ko_idx < sm_read_idx, "ko < 0 check must precede LDS read sm[...] in lrx_pruned_plane_fwd_store"

    # M7Store uses non-temporal store_nt.
    s_start = kh.index("struct M7Store {")
    s_end = kh.index("};", s_start)
    assert "lrx_kbox::store_nt(" in kh[s_start:s_end]

    # Plane-major (TILEMAJOR=false under LRX_KBOX_DIRECT_DFT) + non-temporal scratch writes.
    assert "#if LRX_KBOX_DIRECT_DFT\nconstexpr bool kPlaneTileMajor = false;" in kh
    assert kh.count("kPlaneTileMajor") >= 6
    assert "lrx_kbox::Plain<lrx_c2, true>{yb, nc}" in kh
    assert "lrx_kbox::PlainK<lrx_c2, true>{yb," in kh

    # Hoisted trs/row loads above vm==0 check in m7f::gather.
    g_start = kh.index("void gather(lrx_c2* __restrict__ bank, const lrx_c2* __restrict__ gp,")
    g_end = kh.index("void mid_x(", g_start)
    g_body = kh[g_start:g_end]
    assert g_body.index("const int trs_k = t.trs[k];") < g_body.index("if (vm == 0u)")
    assert g_body.index("const int row_k = t.row[k];") < g_body.index("if (vm == 0u)")


# ---------------------------------------------------------------------------
# 3. Fix 3: kbox_rspace_ffi.cc & kbox_rspace_kernel.h
# ---------------------------------------------------------------------------

def test_w47_kbox_rspace_occupancy_unmerged_chiload_hoist_and_nt_stores() -> None:
    cc = _read("kdft/kbox_rspace_ffi.cc")
    kh = _read("kdft/kbox_rspace_kernel.h")

    # Host planner: widened 1024-thread non-Rader <=12 tier, 16^3 stays 512, LRX_MINW, cache key v3.
    assert "(ss <= 4 && max_yz <= 12 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 1024" in cc
    assert "(ss <= 4 && max_yz <= 16 && !has_rader_factor(nky) && !has_rader_factor(nkz)) ? 512" in cc
    assert '"-DLRX_MINW=" + std::to_string(ap.minw)' in cc
    assert 'prog.extra_key = "kbox-rspace-v3";' in cc

    # Quantitative tier verification.
    def _rspace_threads(ss: int, ny: int, nz: int) -> int:
        myz = max(ny, nz)
        if ss <= 4 and myz <= 12 and not _has_rader_factor(ny) and not _has_rader_factor(nz):
            return 1024
        if ss <= 4 and myz <= 16 and not _has_rader_factor(ny) and not _has_rader_factor(nz):
            return 512
        return 256

    assert _rspace_threads(4, 8, 8) == 1024
    assert _rspace_threads(4, 10, 10) == 1024
    assert _rspace_threads(4, 12, 12) == 1024
    assert _rspace_threads(1, 12, 12) == 1024
    assert _rspace_threads(4, 11, 11) == 256   # Rader prime 11
    assert _rspace_threads(4, 14, 14) == 512
    assert _rspace_threads(4, 16, 16) == 512   # 16^3 stays 512
    assert _rspace_threads(4, 13, 13) == 256   # Rader prime 13
    assert _rspace_threads(4, 20, 20) == 256
    assert _rspace_threads(16, 12, 12) == 256  # ns=4 stays 256

    # Device kernel: LRX_MINW launch bounds on m11_plane and m9_plane.
    assert "#ifndef LRX_MINW\n#define LRX_MINW 1\n#endif" in kh
    assert re.search(r"__launch_bounds__\(LRX_NT,\s*LRX_MINW\)\s+lrx_kbox_m11_plane\(", kh) is not None
    assert len(re.findall(r"__launch_bounds__\(LRX_NT,\s*LRX_MINW\)\s+lrx_kbox_m9_plane\(", kh)) == 2

    # ChiLoad::direct: single arm keeps merged TRC%GRP==0, split arm unmerges op=0/1 onto adjacent lanes,
    # and both hoist trs[k]/row[k] above vm==0 check.
    c_start = kh.index("struct ChiLoad {")
    c_end = kh.index("lrx_chi_value(", c_start)
    c_body = kh[c_start:c_end]
    arm0_part, arm1_part = c_body.split("#else", 1)
    assert "if constexpr (TRC % GRP == 0)" in arm0_part
    assert arm0_part.index("const int trs_k = t->trs[k];") < arm0_part.index("if (vm == 0u)")
    assert arm0_part.index("const int row_k = t->row[k];") < arm0_part.index("if (vm == 0u)")

    assert "const int groups = width / SS;" in arm1_part
    assert "(g >> 1)" in arm1_part
    assert "(g & 1)" in arm1_part
    assert "static_cast<int>((c0 % GRP) / SS)" in arm1_part
    assert "view(k, g * SS + r * NS + b) = out[r][b];" in arm1_part
    assert arm1_part.index("const int trs_k = t->trs[k];") < arm1_part.index("if (vm == 0u)")
    assert arm1_part.index("const int row_k = t->row[k];") < arm1_part.index("if (vm == 0u)")

    # m11f::gather also hoists trs/row above vm==0.
    g_start = kh.index("void gather(lrx_c2* __restrict__ bank, const ChiArgs& a,")
    g_end = kh.index("void mid(", g_start)
    g_body = kh[g_start:g_end]
    assert g_body.index("const int trs_k = t.trs[k];") < g_body.index("if (vm == 0u)")
    assert g_body.index("const int row_k = t.row[k];") < g_body.index("if (vm == 0u)")

    # Plane-major (TILEMAJOR=false under LRX_KBOX_DIRECT_DFT) + non-temporal a.y scratch store.
    assert "#if LRX_KBOX_DIRECT_DFT\nconstexpr bool kPlaneTileMajor = false;" in kh
    m11p_start = kh.index("lrx_kbox_m11_plane(")
    m11p_end = kh.index("lrx_kbox_m11_pencil(", m11p_start)
    m11p_body = kh[m11p_start:m11p_end]
    assert "kPlaneTileMajor" in m11p_body
    assert "lrx_kbox::Plain<lrx_c2, true>{a.y, ncols}" in m11p_body


# ---------------------------------------------------------------------------
# 4. Fix 4: kbox_stage.cuh (shared header dual-cluster hygiene)
# ---------------------------------------------------------------------------

def test_w47_kbox_stage_no_unroll_guard_plane_zy_line_of_and_nt_helper() -> None:
    st = _read("cufft/kbox_stage.cuh")

    # Direct-DFT unroll guard in axis_pass, opt-in via LRX_KBOX_NO_UNROLL_DFT only.
    ap_start = st.index("void axis_pass(")
    ap_end = st.index("void transform3(", ap_start)
    ap_body = st[ap_start:ap_end]
    assert "#if defined(LRX_KBOX_NO_UNROLL_DFT) && LRX_KBOX_NO_UNROLL_DFT\n#pragma unroll 1\n#endif" in ap_body

    # Confirm m7, m11, m6, and CUDA Mode-6 do NOT define LRX_KBOX_NO_UNROLL_DFT.
    for rel in (
        "kdft/kbox_unfold_kernel.h",
        "kdft/kbox_rspace_kernel.h",
        "kdft/kbox_plane_kernel.h",
        "cufft/kconv_mathdx_cuda_ffi.cc",
    ):
        assert "LRX_KBOX_NO_UNROLL_DFT" not in _read(rel), f"unexpected LRX_KBOX_NO_UNROLL_DFT in {rel}"

    # plane_zy uses line_of<TP> across square & general Z/Y passes.
    pz_start = st.index("void plane_zy(")
    pz_end = st.index("orbit_pair(", pz_start)
    pz_body = st[pz_start:pz_end]
    assert pz_body.count("line_of<TP>(") == 3

    # Verify zero 16B LDS bank conflicts on every 8-lane phase when TP % 8 == 0 (e.g. TP=16, 24)
    # for 12^3 (NY=NZ=12, ZP=13, PR=157).
    ny, nz = 12, 12
    zp = nz | 1
    pr = (ny * zp) | 1
    for tp in (16, 24):
        for line_stride in (zp, 1):
            for base in range(0, tp * ny, 8):
                banks = {((l % tp) * pr + (l // tp) * line_stride) % 8 for l in range(base, base + 8)}
                assert len(banks) == 8, f"bank conflict at tp={tp} stride={line_stride} base={base}: {banks}"

    # store_nt helper + defaulted NT=false on Plain and PlainK (preserves CUDA callers verbatim).
    assert "typedef double lrx_kbox_v2f64 __attribute__((ext_vector_type(2), __may_alias__));" in st
    assert "typedef float  lrx_kbox_v2f32 __attribute__((ext_vector_type(2), __may_alias__));" in st
    assert "__builtin_nontemporal_store(" in st
    assert "template <class C, bool NT = false>\nstruct Plain {" in st
    assert "template <class C, bool NT = false>\nstruct PlainK {" in st


# ---------------------------------------------------------------------------
# 5. Preprocessor balance & zero __syncthreads_and hygiene
# ---------------------------------------------------------------------------

def test_w47_modified_files_preprocessor_balance_and_no_syncthreads_and() -> None:
    files = [
        "lg_project/lg_project_kernel.h",
        "lg_project/lg_project_device_ffi.cc",
        "kdft/kbox_unfold_ffi.cc",
        "kdft/kbox_unfold_kernel.h",
        "kdft/kbox_rspace_ffi.cc",
        "kdft/kbox_rspace_kernel.h",
        "cufft/kbox_stage.cuh",
    ]
    for rel in files:
        text = _read(rel)
        assert "__syncthreads_and" not in text, f"__syncthreads_and found in {rel}"
        depth = 0
        for ln, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if re.match(r"^#\s*(if|ifdef|ifndef)\b", s):
                depth += 1
            elif re.match(r"^#\s*endif\b", s):
                depth -= 1
                assert depth >= 0, f"{rel}:{ln}: unmatched #endif"
        assert depth == 0, f"{rel}: unbalanced #if/#endif (final depth={depth})"
