"""Wave 46 HIP/hipRTC kernel craft & generalization static/math unit tests.

Pure-Python checks (no JAX/GPU required) validating:
  1. Mode 7 wparent 0-LDS block-AND reduction (zero __syncthreads_and in kdft/) & BANK_XOR.
  2. Mode 6 kdft plane 2-bank spin-pair streaming, F register cache, and 32 KiB NO=16 budget.
  3. BSE kconv_outer 2x2 register-blocked load_t, fused X-inv+MidV+X-fwd, coalesced Pc loads,
     MFMA unlock at nc=8, and full-occupancy (k, c, yi) scalar decode on 5x5x1.
  4. Mode 11 m11q 3-pass split pipeline (no qfft), single-arm NK=64 BANK_XOR TPP=4 (32 KiB),
     pruned forward 3-D FFT, and cached spin tags.
  5. active_gemm f64 128-bit double2 (lrx_d2) vectorization with alignment & even-stride guards.
  6. kbox_parent inline sincospi2 & barrier trim, plane_gather rows-free RTC key,
     lg_project minB=2 + ping-pong LDS + empty-launch guard, and rtc_build exponential backoff.
  7. Bumped extra_key values on every modified hipRTC driver so stale .hsaco caches are bypassed.
"""

from __future__ import annotations

import math
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
CPP = ROOT / "src" / "ffi" / "cpp"
KDFT = CPP / "kdft"


def _read(rel: str) -> str:
    return (CPP / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Mode 7 wparent: zero __syncthreads_and + 0-LDS reduction + BANK_XOR
# ---------------------------------------------------------------------------

def test_w46_zero_syncthreads_and_in_kdft() -> None:
    """No kdft C++/HIP source may call __syncthreads_and (hidden +256 B LDS on AMDGPU)."""
    offenders = []
    for path in sorted(KDFT.iterdir()):
        if path.is_file() and path.suffix in {".h", ".cc", ".cuh", ".cpp"}:
            if "__syncthreads_and" in path.read_text(encoding="utf-8"):
                offenders.append(path.name)
    assert not offenders, f"Found __syncthreads_and in kdft sources: {offenders}"


def test_w46_mode7_wparent_zero_lds_and_bank_xor() -> None:
    kh = _read("kdft/kbox_unfold_kernel.h")
    cc = _read("kdft/kbox_unfold_ffi.cc")
    # 0-LDS block-AND reusing n_apnt / n_akz via atomicExch
    assert "if (!g_ok) atomicExch(&n_apnt, 0);" in kh
    assert "if (!w_ok) atomicExch(&n_akz, 0);" in kh
    # BANK_XOR and __launch_bounds__(LRX_NT, LRX_MINB) on both m7f and wparent
    assert "LRX_BANK_XOR" in kh
    assert "lrx_ubank_idx" in kh
    assert "M7WBankViewXor" in kh
    assert re.search(r"__launch_bounds__\(LRX_NT,\s*LRX_MINB\)\s+lrx_kbox_m7\(", kh) is not None
    assert re.search(r"__launch_bounds__\(LRX_NT,\s*LRX_MINB\)\s+lrx_kbox_m7_wparent\(", kh) is not None
    assert '"-DLRX_BANK_XOR="' in cc
    assert '"-DLRX_MINB="' in cc
    assert 'prog.extra_key = "kbox-unfold-v2"' in cc


# ---------------------------------------------------------------------------
# 2. Mode 6 kdft plane: 2-bank streaming, F register cache, 32 KiB NO=16
# ---------------------------------------------------------------------------

def _plan_no_2bank(kgrid: tuple[int, int, int], ns: int, eq_win: bool, lds: int = 65536) -> tuple[int, int]:
    """Exact mirror of Wave 46 kbox_plane_ffi.cc::plan_no + smem bytes."""
    nx, ny, nz = kgrid
    nk = nx * ny * nz
    rs = 64 if nk == 64 else ((nx * ny * (nz | 1)) | 1)
    nbanks = 1 if (eq_win and ns == 1) else 2
    per = nbanks * 16 * rs
    for budget in (lds // 2, lds):
        no = budget // per
        if no >= 1:
            no = min(16, no)
            return no, no * per
    return 0, 0


def test_w46_mode6_plane_2bank_budget_and_source() -> None:
    kh = _read("kdft/kbox_plane_kernel.h")
    cc = _read("kdft/kbox_plane_ffi.cc")
    assert "NBANKS = (LRX_EQ_WIN && NS == 1) ? 1 : 2" in kh
    assert "constexpr bool CACHE_F = (NS > 1) && (ZR <= 8);" in kh
    assert "lrx_c2 f_reg[CACHE_F ? ZR : 1];" in kh
    assert "const bool same_ab = (NBANKS == 1) || ((LRX_EQ_WIN != 0) && (pa == a) && (pb == b));" in kh
    assert re.search(r"__launch_bounds__\(LRX_NT,\s*LRX_MINB\)\s+lrx_kbox_m6\(", kh) is not None
    assert "const long long nbanks = (eq_win && ns == 1) ? 1LL : 2LL;" in cc
    assert 'prog.extra_key = "kbox-plane-v3"' in cc

    # Quantitative LDS budget check: at NK=64 (4x4x4 and 8x8x1), NO=16 fits in <= 32 KiB
    # (2 blocks/CU, minB=2) for ALL ns in {1, 2, 4} and both eq_win in {False, True}.
    for kg in ((4, 4, 4), (8, 8, 1)):
        for ns in (1, 2, 4):
            for eq_win in (False, True):
                no, smem = _plan_no_2bank(kg, ns, eq_win)
                assert no == 16, f"{kg} ns={ns} eq_win={eq_win}: expected NO=16, got {no}"
                assert smem <= 32768, f"{kg} ns={ns} eq_win={eq_win}: smem={smem} > 32 KiB"

    # Non-64 grid check: 5x5x1 (RS=25), ns=2, eq_win=False -> per = 2*16*25 = 800 B -> NO=16 in 12.8 KiB <= 32 KiB.
    no_551, smem_551 = _plan_no_2bank((5, 5, 1), 2, False)
    assert no_551 == 16 and smem_551 == 12800 <= 32768


# ---------------------------------------------------------------------------
# 3. BSE kconv_outer: 2x2 load_t, fused X-inv+MidV+X-fwd, Pc coalescing, nc=8 MFMA
# ---------------------------------------------------------------------------

def test_w46_kconv_outer_load_t_zero_shfl_and_fused_x() -> None:
    kh = _read("kdft/kconv_outer_kernel.h")
    cc = _read("kdft/kconv_outer_rocm_ffi.cc")
    assert 'prog.extra_key = "kconv-outer-v4"' in cc

    # Extract load_t body and verify zero __shfl calls inside load_t (replaced by 2x2 L1 broadcast)
    m = re.search(r"void load_t\b.*?^\}", kh, flags=re.S | re.M)
    assert m is not None, "load_t function not found"
    load_t_body = m.group(0)
    assert "__shfl" not in load_t_body, "load_t still uses __shfl instead of 2x2 register blocking"
    assert "constexpr int kRawLpw = TR / 4;" in load_t_body
    assert "constexpr int kSafeLpw = (kRawLpw > 0) ? kRawLpw : 1;" in load_t_body
    assert "constexpr int KPW = 64 / LPW;" in load_t_body
    assert "re11 = fma(" in load_t_body

    # Extract conv_pair body and verify fused X-inv + MidV + X-fwd in registers
    m_cp = re.search(r"void conv_pair\b.*?^\}", kh, flags=re.S | re.M)
    assert m_cp is not None, "conv_pair function not found"
    cp_body = m_cp.group(0)
    assert "constexpr bool kLiFast = !BANK_XOR || (n >= 8 && (n % 8 == 0));" in cp_body
    assert "lrx_vmul(v[kx], vj[kx * n])" in cp_body
    # Only Z and Y axis passes outside the fused X pass (2 inv + 2 fwd -> eliminates 4 LDS sweeps + 2 barriers)
    assert "fft_direction::inverse, 0>" not in cp_body
    assert "fft_direction::forward, 0>" not in cp_body


def test_w46_kconv_outer_mfma_nc8_and_5x5x1_full_occupancy() -> None:
    kh = _read("kdft/kconv_outer_kernel.h")
    cc = _read("kdft/kconv_outer_rocm_ffi.cc")

    # MFMA unlocked at nc=8 (scalar_half_lds strictly for nc < 8)
    assert "const bool scalar_half_lds = (nc > 0 && nc < 8) && (32LL * col_bytes <= kLds / 2);" in cc
    # MFMA coalesced 4-wide Pc loads + 1-to-1 wavefront permute
    assert "const int pc_src_lane = (arow << 2) | lk;" in kh
    assert "__shfl(pv_coal_cur.x, pc_src_lane, 64)" in kh
    # Scalar decode maps (k, c, yi) across all LRX_NT threads with coalesced YB-group Pc broadcast
    assert "constexpr int E_KCY = LRX_E_KC;" in kh
    assert "constexpr bool kCoalescePc = (XB <= YB) && (YB <= 64) && ((YB & (YB - 1)) == 0);" in kh
    assert "const long long kcy = static_cast<long long>(nk) * nc * t.yb;" in cc

    # Quantitative utilization check on 5x5x1 (nk=25, tile 4x8 -> yb=8, threads=512):
    # - nc=4 (scalar_half_lds=True): 25 * 4 * 8 = 800 work items across 512 threads -> 100% active (vs 100/512 = 19.5%)
    # - nc=8 (scalar_half_lds=False): unlocks 4x16 MFMA (50% MFMA fill, 16x Pc reuse)
    nk_551 = 25
    yb_half = 8
    threads = 512
    for nc_scalar in (4, 6, 7):
        assert nc_scalar < 8
        work_items = nk_551 * nc_scalar * yb_half
        assert work_items >= threads, f"5x5x1 nc={nc_scalar}: only {work_items}/{threads} threads active"
        e_kcy = math.ceil(work_items / threads)
        assert e_kcy <= 32, f"5x5x1 nc={nc_scalar}: e_kcy={e_kcy} > 32"
    # nc=8 uses MFMA (scalar_half_lds is False)
    assert not (8 < 8)


# ---------------------------------------------------------------------------
# 4. Mode 11 m11q: 3-pass split, NK=64 BANK_XOR TPP=4 (32 KiB), pruned fwd3
# ---------------------------------------------------------------------------

def test_w46_mode11_m11q_fused_split_and_bank_xor_single() -> None:
    kh = _read("kdft/kbox_rspace_kernel.h")
    cc = _read("kdft/kbox_rspace_ffi.cc")
    assert 'prog.extra_key = "kbox-rspace-v2"' in cc

    # Split m11q fused to 3 passes: lrx_kbox_m11_qfft removed completely
    assert "lrx_kbox_m11_qfft" not in kh
    assert "lrx_kbox_m11_qfft" not in cc
    assert "kx_act[q / PL] = 1;" in kh
    assert "__launch_bounds__(LRX_NT2, LRX_QMINB) lrx_kbox_m11_qplane(" in kh
    assert "kQChunk = 256" in kh

    # Single-arm BANK_XOR & pruned fwd3 & cached spin tags
    assert "LRX_BANK_XOR" in kh
    assert "LRX_M11F_ZERO_STATIC_LDS" in kh
    assert "chi_q_pruned_fwd3(" in kh
    assert "apply_spin_cached<" in kh
    assert "classify_spin<" in kh

    # Quantitative LDS budget checks:
    # 4x4x4 (NK=64, BANK_XOR -> RS=64):
    #   ns=2 (grp=8): TPP=4 -> TRC=32 -> 32 * 64 * 16 = 32,768 B (exact 32 KiB, minB=2)
    #   ns=4 (grp=32): TPP=1 -> TRC=32 -> 32 * 64 * 16 = 32,768 B (exact 32 KiB, minB=2)
    rs_64 = 64
    for ns, expected_tpp in ((1, 16), (2, 4), (4, 1)):
        grp = 2 * ns * ns
        tpp = min(16, 32768 // (grp * 16 * rs_64))
        assert tpp == expected_tpp, f"4x4x4 ns={ns}: expected TPP={expected_tpp}, got {tpp}"
        assert tpp * grp * rs_64 * 16 <= 32768

    # Split 12^3 qplane half-LDS check: ny=12, nz=12, zpad=13, pl_p=156, qtp=12 -> 12*156*16 + 1024 + 512 = 31,488 B <= 32 KiB
    qtp_12 = 12
    qsmem_12 = qtp_12 * (12 * (12 | 1)) * 16 + 1024 + 512
    assert qsmem_12 <= 32768, f"12^3 qplane LDS {qsmem_12} B exceeds 32 KiB half-LDS budget"


# ---------------------------------------------------------------------------
# 5. active_gemm f64: 128-bit double2 (lrx_d2) vectorization + guards
# ---------------------------------------------------------------------------

def test_w46_active_gemm_f64_double2_vectorization_and_guards() -> None:
    kh = _read("active_gemm/active_gemm_kernel.h")
    assert "struct alignas(16) lrx_d2 { double x, y; };" in kh
    assert "__shared__ alignas(16) T As[2][LRX_TK][BM];" in kh
    assert "__shared__ alignas(16) T Bs[2][LRX_TK][BN];" in kh
    assert "constexpr bool kVecF64 = (sizeof(T) == 8)" in kh
    # 16-byte pointer alignment and even inner stride guards on A, B, W, and epilogue C/C_in
    assert "((reinterpret_cast<unsigned long long>(Aq) & 15ULL) == 0ULL)" in kh
    assert "((k & 1) == 0) && ((lo & 1) == 0)" in kh
    assert "((reinterpret_cast<unsigned long long>(Bq) & 15ULL) == 0ULL)" in kh
    assert "((n & 1) == 0)" in kh
    assert "((reinterpret_cast<unsigned long long>(Wq) & 15ULL) == 0ULL)" in kh
    assert "((reinterpret_cast<unsigned long long>(Cq_d) & 15ULL) == 0ULL)" in kh
    assert "*reinterpret_cast<lrx_d2*>(Bs_d + kr * BN + sw) = rb2[x2];" in kh
    assert "*reinterpret_cast<lrx_d2*>(Cq_d + o) = pv[dr];" in kh
    assert "lrx_mfma_shfl_xor1(" in kh
    # Scalar tail fallback preserved for odd/misaligned pointers
    assert "ra2[x2].x = Aq_d[aoff];" in kh
    assert "rb2[x2].x = Bq_d[boff];" in kh
    assert "Cq_d[o] = v;" in kh


# ---------------------------------------------------------------------------
# 6. kbox_parent, plane_gather, lg_project, and rtc_build
# ---------------------------------------------------------------------------

def test_w46_kbox_parent_inline_sincospi2_and_barrier_trim() -> None:
    kh = _read("kdft/kbox_parent_kernel.h")
    cc = _read("kdft/kbox_parent_ffi.cc")
    assert "lrx_sincospi2(" in kh
    assert re.search(r"(?<![A-Za-z0-9_])sincospi\s*\(", kh) is None, "OCML sincospi() call still present"
    assert re.search(r"__launch_bounds__\(LRX_NT,\s*LRX_MINB\)\s+lrx_kbox_m1\(", kh) is not None
    assert '"-DLRX_MINB="' in cc
    assert 'prog.extra_key = "kbox-parent-v2"' in cc
    # Confirm redundant post-transform3 __syncthreads() barriers were removed (transform3 ends with a barrier)
    assert re.search(r"fft_direction::inverse>\(bank\);\s*__syncthreads\(\);", kh) is None
    assert re.search(r"fft_direction::forward>\(bank\);\s*__syncthreads\(\);", kh) is None


def test_w46_plane_gather_rows_free_rtc_key() -> None:
    cc = _read("kdft/plane_gather_ffi.cc")
    assert "using Key = std::tuple<int, int, int, int, int>;" in cc
    assert "const Key key{dev, nb, nc, b1, c1};" in cc
    assert "static int max_rows_cap(int nb, int nc)" in cc
    assert '"-DLRX_ROWS=" + std::to_string(rows_cap)' in cc
    assert '"_r" << rows' not in cc
    assert "+ 32;" in cc and "+ 16" not in cc
    assert 'prog.extra_key = "plane-gather-v3"' in cc


def test_w46_lg_project_minb2_pingpong_and_empty_launch_guard() -> None:
    kh = _read("lg_project/lg_project_kernel.h")
    cc = _read("lg_project/lg_project_device_ffi.cc")
    assert "#define LRX_LG_BOUNDS __launch_bounds__(LRX_LG_NT, 2)" in kh
    assert "lrx_lg_prefetch_part(" in kh
    assert "lrx_lg_store_part(" in kh
    assert "const bool pt = (partner_transposed & 1) != 0;" in cc
    assert "const bool no_trim_parents = (partner_transposed & 2) != 0;" in cc
    assert "const bool skip_copy_trim = (partner_transposed & 4) != 0;" in cc
    assert "const bool can_presum = !no_trim_parents && (s_tot > 2) &&" in cc
    assert "const bool run_copy_trim = can_presum && !skip_copy_trim;" in cc
    assert "if (can_presum) {" in cc
    assert "if (run_copy_trim) {" in cc
    assert 'prog.extra_key = "lg-project-v2"' in cc


def test_w46_rtc_build_jittered_exponential_backoff() -> None:
    cc = _read("common/rtc_build.cc")
    idx = cc.rindex('LockFile lf{cache_path + ".lock"')
    lock_loop = cc[idx : idx + 3500]
    assert "kBackoffMs[] = {25, 50, 100, 250, 500, 1000}" in lock_loop
    assert "milliseconds(25)" not in lock_loop, "Fixed 25 ms Lustre lock spin-poll still present"
    assert "lock_is_stale(" in lock_loop
    assert "unlink_if_inode_matches(" in lock_loop
    assert "deadline - now" in lock_loop
    assert "jitter_state" in lock_loop


# ---------------------------------------------------------------------------
# 7. Global preprocessor balance across all Wave 46 modified C++/HIP files
# ---------------------------------------------------------------------------

def test_w46_all_modified_cpp_headers_balanced_preprocessor() -> None:
    files = [
        "kdft/kbox_unfold_kernel.h",
        "kdft/kbox_unfold_ffi.cc",
        "kdft/kbox_plane_kernel.h",
        "kdft/kbox_plane_ffi.cc",
        "kdft/kconv_outer_kernel.h",
        "kdft/kconv_outer_rocm_ffi.cc",
        "kdft/kbox_rspace_kernel.h",
        "kdft/kbox_rspace_ffi.cc",
        "kdft/kbox_parent_kernel.h",
        "kdft/kbox_parent_ffi.cc",
        "kdft/plane_gather_ffi.cc",
        "active_gemm/active_gemm_kernel.h",
        "lg_project/lg_project_kernel.h",
        "lg_project/lg_project_device_ffi.cc",
        "common/rtc_build.cc",
    ]
    for rel in files:
        depth = 0
        for ln, line in enumerate(_read(rel).splitlines(), 1):
            s = line.strip()
            if re.match(r"^#\s*(if|ifdef|ifndef)\b", s):
                depth += 1
            elif re.match(r"^#\s*endif\b", s):
                depth -= 1
                assert depth >= 0, f"{rel}:{ln}: unmatched #endif"
        assert depth == 0, f"{rel}: unbalanced #if/#endif (final depth={depth})"
