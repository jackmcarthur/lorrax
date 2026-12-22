"""Wave 47 unit tests (Builder W47-A): CUDA active_gemm f64 DMMA d128 + TK_D=16 upgrade.

Pure-Python static, math, bank-conflict, swizzle, and numerical-model checks (no JAX/GPU required):
  1. Host FFI source contracts (`active_gemm_device_ffi.cc`): `dmma-d128-v1` cache key,
     `lrx_active_gemm_d128` entry, `LRX_DMMA_D128_STAGES`, `smem_d128`, `set_optin`,
     SMEM dispatch (`d_big ? ks.smem_d128`), and preserved Hopper/Blackwell/MFMA contracts.
  2. Device kernel source contracts (`active_gemm_kernel.h`): `lrx_active_gemm_dmma_f64`,
     untransposed `double[BM][kTkD]` (`kTkD = 16`), `cp.async.cg` + `cp.async.ca` fallback,
     zero `ci` array in the real-f64 DMMA path, `double2` Wq & epilogue with alignment/even-stride
     guards, 8-row grouped CTA swizzle, `c128` path untouched, headerless NVRTC hygiene, and
     balanced preprocessor/braces.
  3. SMEM stage & byte budget verification on A100 (`sm_80`), H100 (`sm_90`), and B200 (`sm_100`).
  4. Exhaustive 0-bank-conflict & exact element-mapping verification across all 5 SMEM accesses
     on `(32, 32)`, `(64, 64)`, `(128, 64)`, and `(128, 128)`.
  5. Exact 1-to-1 bijection of 8-row grouped CTA swizzle across diverse `(gx, gy)` grids and
     dispatch threshold verification (`d128`, `d`, `d32`).
  6. Pure-Python reference simulation of the exact swizzled SMEM + DMMA `m8n8k4` + `double2`/scalar
     epilogue kernel on odd/even shapes, poisoned NaNs, weighted/unweighted, and `beta=0`/`beta=1`.
"""
from __future__ import annotations

import math
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
ACTIVE_GEMM = ROOT / "src" / "ffi" / "cpp" / "active_gemm"


def _read(name: str) -> str:
    return (ACTIVE_GEMM / name).read_text(encoding="utf-8")


def _extract_braced_function(src: str, signature_prefix: str) -> str:
    start = src.index(signature_prefix)
    brace_open = src.index("{", start)
    depth = 0
    for idx in range(brace_open, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unclosed brace for {signature_prefix}")


# ---------------------------------------------------------------------------
# 1. Host FFI source contracts (active_gemm_device_ffi.cc)
# ---------------------------------------------------------------------------

def test_w47_cuda_active_gemm_ffi_host_contracts() -> None:
    cc = _read("active_gemm_device_ffi.cc")

    # Cache key bump & 6-entry DMMA list including lrx_active_gemm_d128 (MFMA key preserved).
    assert 'prog.extra_key = "dmma-d128-v1";' in cc
    assert 'prog.extra_key = "mfma-d128-v2";' in cc
    dmma_blk = cc[cc.index("else if (dmma)"):cc.index("prog.defs =")]
    assert '"lrx_active_gemm_d128"' in dmma_blk
    assert '"dmma-d128-v1"' in dmma_blk
    assert '"-DLRX_DMMA_D128_STAGES="' in cc

    # Stage sizing, Kernels::smem_d128, set_optin, and launch SMEM dispatch.
    assert "constexpr int kTkD = 16;" in cc
    assert "smem_d128 = 0" in cc
    assert "if ((mfma || dmma) && k.d128 == nullptr)" in cc
    assert "k.smem_d = static_cast<unsigned>(dmma_stages * kTkD * (tm + tn) * 8);" in cc
    assert "k.smem_d32 = static_cast<unsigned>(3 * 2 * kTkD * 32 * 8);" in cc
    assert "k.smem_d128 = static_cast<unsigned>(dmma_d128_stages * kTkD * (128 + 128) * 8);" in cc
    assert "FFI_RETURN_IF_ERROR(set_optin(k.d128, k.smem_d128));" in cc
    assert "d_big ? ks.smem_d128 : (small ? ks.smem_d32 : ks.smem_d)" in cc

    # Existing W30/W42/W45/ROCm unit-test literal strings preserved.
    for token in (
        "sm == 80 || sm == 90 || sm == 100",
        "if (sm == 90 || sm == 100)",
        "tm = 128;",
        "for (int s = 6; s >= 4; --s)",
        "nq * ((m + 127) / 128) * ((n + 127) / 128) >= 2 * lrx::gpu::device_multiprocessor_count(dev)",
        "useful(128) >= useful(64) - 0.05",
        "useful(32) > useful(64) + 0.05",
    ):
        assert token in cc, f"preserved token missing: {token!r}"
    assert ">= 800" not in cc


# ---------------------------------------------------------------------------
# 2. Device kernel source contracts (active_gemm_kernel.h)
# ---------------------------------------------------------------------------

def test_w47_cuda_active_gemm_kernel_contracts() -> None:
    kh = _read("active_gemm_kernel.h")

    # Headerless NVRTC/hipRTC safety: zero #include, zero uintptr_t, zero >= 800.
    assert "#include" not in kh
    assert "uintptr_t" not in kh
    assert ">= 800" not in kh

    # Macros & cp.async helpers.
    assert "#define LRX_DMMA_D128_STAGES 4" in kh
    assert "#define LRX_LAUNCH_BOUNDS_D128 __launch_bounds__(LRX_NT, 1)" in kh
    assert 'cp.async.cg.shared.global [%0], [%1], 16, %2;' in kh
    assert 'cp.async.ca.shared.global [%0], [%1], 8, %2;' in kh
    assert "void lrx_cp_async_cg16(" in kh
    assert "void lrx_cp_async_ca8(" in kh

    # Dedicated f64 DMMA loop & entry body: zero `ci` array, untransposed SMEM, double2 Wq & epilogue.
    loop_fn = _extract_braced_function(kh, "void lrx_dmma_loop_f64_cpasync(")
    body_fn = _extract_braced_function(kh, "void lrx_active_gemm_dmma_f64(")

    assert "constexpr int kTkD = 16;" in loop_fn
    assert "using StageAs = double[BM][kTkD];" in loop_fn
    assert "using StageBs = double[kTkD][BN];" in loop_fn
    assert "a_off_issue" in loop_fn and "b_off_issue" in loop_fn
    assert "lrx_cp_async_cg16(" in loop_fn and "lrx_cp_async_ca8(" in loop_fn
    assert "((k & 1) == 0) && ((lo & 1) == 0)" in loop_fn
    assert "((n & 1) == 0)" in loop_fn
    assert "constexpr bool kPrefetchFrag = (BM >= 64);" in loop_fn
    assert "double2* slot = reinterpret_cast<double2*>(&As[cur]" in loop_fn
    assert re.search(r"\bci\b", loop_fn) is None, "dead imaginary accumulator `ci` leaked into f64 loop"

    # 16-arg PR #30 ABI + zero `ci` + CTA swizzle + double2 epilogue with scalar fallback.
    sig_m = re.search(r"void\s+lrx_active_gemm_dmma_f64\s*\((.*?)\)", body_fn, re.S)
    assert sig_m is not None
    params = [p.strip() for p in sig_m.group(1).split(",") if p.strip()]
    assert len(params) == 16
    assert "C_in" in params[6] and "const" in params[6]
    assert params[7].endswith("C") and "const" not in params[7]
    assert re.search(r"\bci\b", body_fn) is None, "dead imaginary accumulator `ci` leaked into f64 body"
    assert "constexpr unsigned kGroupM = 8u;" in body_fn
    assert "const bool c_vec_ok =" in body_fn
    assert "*reinterpret_cast<double2*>(Cq + o) = out2;" in body_fn
    assert "if (j0 + 1 < n)" in body_fn and "Cq[o + 1] = v1;" in body_fn

    # Entry routing: f64 DMMA uses lrx_active_gemm_dmma_f64; c128 stays untouched on lrx_active_gemm_dmma.
    assert (
        "LRX_ACTIVE_GEMM_ENTRY(lrx_active_gemm_d, double, "
        "(lrx_active_gemm_dmma_f64<LRX_TM, LRX_TN, LRX_DMMA_STAGES>))"
    ) in kh
    assert (
        "LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_d128, double, "
        "(lrx_active_gemm_dmma_f64<128, 128, LRX_DMMA_D128_STAGES>), LRX_LAUNCH_BOUNDS_D128)"
    ) in kh
    assert (
        "LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_d32, double, "
        "(lrx_active_gemm_dmma_f64<32, 32, 3>), LRX_LAUNCH_BOUNDS_32)"
    ) in kh
    assert "LRX_ACTIVE_GEMM_ENTRY(lrx_active_gemm_z, lrx_z, (LRX_GEMM_BODY(lrx_z, false)))" in kh
    assert "LRX_ACTIVE_GEMM_ENTRY(lrx_active_gemm_zc, lrx_z, (LRX_GEMM_BODY(lrx_z, true)))" in kh
    assert (
        "LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_z32, lrx_z, "
        "(lrx_active_gemm_dmma<lrx_z, 32, 32, false>), LRX_LAUNCH_BOUNDS_32)"
    ) in kh
    assert (
        "LRX_ACTIVE_GEMM_ENTRY_LB(lrx_active_gemm_z32c, lrx_z, "
        "(lrx_active_gemm_dmma<lrx_z, 32, 32, true>), LRX_LAUNCH_BOUNDS_32)"
    ) in kh


def test_w47_balanced_preprocessor_and_braces() -> None:
    for fname in ("active_gemm_kernel.h", "active_gemm_device_ffi.cc"):
        text = _read(fname)
        pp_depth = 0
        for ln, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if re.match(r"^#\s*(if|ifdef|ifndef)\b", s):
                pp_depth += 1
            elif re.match(r"^#\s*endif\b", s):
                pp_depth -= 1
                assert pp_depth >= 0, f"{fname}:{ln}: unmatched #endif"
        assert pp_depth == 0, f"{fname}: unbalanced preprocessor (depth={pp_depth})"

        # Strip comments and string literals before checking brace balance.
        clean = re.sub(r"//[^\n]*", "", text)
        clean = re.sub(r"/\*.*?\*/", "", clean, flags=re.S)
        clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', clean)
        clean = re.sub(r"'(?:\\.|[^'\\])*'", "''", clean)
        brace_depth = 0
        for ch in clean:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                assert brace_depth >= 0, f"{fname}: negative brace depth"
        assert brace_depth == 0, f"{fname}: unbalanced braces (depth={brace_depth})"


# ---------------------------------------------------------------------------
# 3. Quantitative SMEM budgets & dispatch thresholds (sm_80 / sm_90 / sm_100)
# ---------------------------------------------------------------------------

def _host_smem_plan(sm: int, optin: int, sm_sm: int, rsv: int) -> dict[str, int]:
    """Mirror of active_gemm_device_ffi.cc stage & dynamic SMEM calculation."""
    k_tk, k_tk_d = 8, 16
    tm, tn = 64, 64
    dmma_stages = 2
    dmma_d128_stages = 2
    if sm in (90, 100):
        stage_bytes_128 = k_tk * (128 + 64) * 16
        if 3 * stage_bytes_128 <= optin and (3 * stage_bytes_128 + rsv) <= sm_sm:
            tm, tn = 128, 64
            dmma_stages = 3
            for s in range(6, 3, -1):
                need = s * stage_bytes_128
                if need <= optin and (need + rsv) <= sm_sm:
                    dmma_stages = s
                    break
        else:
            need3 = 3 * k_tk * (tm + tn) * 16
            if need3 <= optin and 2 * (need3 + rsv) <= sm_sm:
                dmma_stages = 3
    else:
        need3 = 3 * k_tk * (tm + tn) * 16
        if need3 <= optin and 2 * (need3 + rsv) <= sm_sm:
            dmma_stages = 3

    stage_bytes_d128 = k_tk_d * (128 + 128) * 8
    max_d128_stages = 4 if sm == 80 else 6
    for s in range(max_d128_stages, 1, -1):
        need = s * stage_bytes_d128
        if need <= optin and (need + rsv) <= sm_sm:
            dmma_d128_stages = s
            break

    return {
        "tm": tm,
        "tn": tn,
        "dmma_stages": dmma_stages,
        "dmma_d128_stages": dmma_d128_stages,
        "smem_d": dmma_stages * k_tk_d * (tm + tn) * 8,
        "smem_d32": 3 * 2 * k_tk_d * 32 * 8,
        "smem_d128": dmma_d128_stages * k_tk_d * (128 + 128) * 8,
    }


def test_w47_smem_budgets_and_dispatch_thresholds() -> None:
    specs = {
        "a100_sm80": (80, 163 * 1024, 164 * 1024, 1024, 108, 64, 64, 3, 4, 49152, 24576, 131072),
        "h100_sm90": (90, 227 * 1024, 228 * 1024, 1024, 132, 128, 64, 6, 6, 147456, 24576, 196608),
        "b200_sm100": (100, 227 * 1024, 228 * 1024, 1024, 148, 128, 64, 6, 6, 147456, 24576, 196608),
    }
    for name, (sm, optin, sm_sm, rsv, sms, e_tm, e_tn, e_st, e_d128_st, e_sd, e_sd32, e_sd128) in specs.items():
        plan = _host_smem_plan(sm, optin, sm_sm, rsv)
        assert (plan["tm"], plan["tn"]) == (e_tm, e_tn), name
        assert plan["dmma_stages"] == e_st, name
        assert plan["dmma_d128_stages"] == e_d128_st, name
        assert plan["smem_d"] == e_sd and plan["smem_d"] <= optin and (plan["smem_d"] + rsv) <= sm_sm, name
        assert plan["smem_d32"] == e_sd32 and 4 * (plan["smem_d32"] + rsv) <= sm_sm, name
        assert plan["smem_d128"] == e_sd128 and plan["smem_d128"] <= optin and (plan["smem_d128"] + rsv) <= sm_sm, name
        if sm == 80:
            # 64x64 f64 maintains 2 blocks/SM occupancy on A100.
            assert 2 * (plan["smem_d"] + rsv) <= sm_sm

        # Verify d_big / small dispatch thresholds on canonical shapes.
        def dispatch(nq: int, m: int, n: int) -> str:
            useful = lambda t: (m * n) / (math.ceil(m / t) * t * math.ceil(n / t) * t)
            useful_rect = lambda tm_, tn_: (m * n) / (math.ceil(m / tm_) * tm_ * math.ceil(n / tn_) * tn_)
            small = (
                useful(32) > useful(64) + 0.05
                or (plan["tm"] != 64 and useful(32) > useful_rect(plan["tm"], plan["tn"]) + 0.15)
            ) and math.ceil(m / 32) <= 65535
            d_big = (
                not small
                and m >= 256
                and n >= 256
                and nq * math.ceil(m / 128) * math.ceil(n / 128) >= 2 * sms
                and useful(128) >= useful(64) - 0.05
            )
            return "d128" if d_big else ("d32" if small else "d")

        assert dispatch(1, 4096, 4096) == "d128", name
        assert dispatch(4, 2048, 2048) == "d128", name
        assert dispatch(5, 1021, 1019) == "d128", name
        assert dispatch(2, 384, 384) == "d", name
        assert dispatch(2, 381, 383) == "d", name
        assert dispatch(4, 156, 156) == "d32", name


# ---------------------------------------------------------------------------
# 4. Exhaustive 0-bank-conflict & exact element-mapping verification
# ---------------------------------------------------------------------------

def _assert_zero_bank_conflicts(byte_addrs: list[int], width_bytes: int, label: str) -> None:
    group = 16 if width_bytes == 8 else 8
    banks_per_lane = width_bytes // 4
    for warp in range(8):
        for g0 in range(0, 32, group):
            bank_hits: list[set[int]] = [set() for _ in range(32)]
            for lane in range(g0, g0 + group):
                addr = byte_addrs[warp * 32 + lane]
                assert addr % width_bytes == 0, f"{label}: misaligned addr {addr}"
                b0 = (addr // 4) % 32
                for k in range(banks_per_lane):
                    bank_hits[(b0 + k) % 32].add(addr)
            ways = max(len(s) for s in bank_hits)
            assert ways == 1, f"{label}: {ways}-way bank conflict in warp {warp} group {g0}"


def test_w47_smem_zero_bank_conflicts_and_mapping() -> None:
    tkd = 16
    for bm, bn in ((32, 32), (64, 64), (128, 64), (128, 128)):
        k_warp_m = 4 if bm > bn else 2
        k_warp_n = 8 // k_warp_m
        wm, wn = bm // k_warp_m, bn // k_warp_n
        rt_max, ct_max = wm // 8, wn // 8
        ea2 = bm // 32
        bn2 = bn // 2
        b_row_step = 256 // bn2
        eb2 = tkd // b_row_step

        # 1 & 2. As cp.async.cg 16B & Wq LDS.128/STS.128
        as_mat: list[list[tuple[int, int] | None]] = [[None] * tkd for _ in range(bm)]
        for x in range(ea2):
            addrs = []
            for t in range(256):
                c0 = 2 * (t & 7)
                r0 = t >> 3
                r = r0 + x * 32
                a_sw = c0 ^ ((r0 & 3) << 2)
                assert a_sw % 2 == 0 and 0 <= a_sw <= tkd - 2
                assert as_mat[r][a_sw] is None and as_mat[r][a_sw + 1] is None
                as_mat[r][a_sw] = (r, c0)
                as_mat[r][a_sw + 1] = (r, c0 + 1)
                addrs.append((r * tkd + a_sw) * 8)
            _assert_zero_bank_conflicts(addrs, 16, f"As_16B_{bm}x{bn}_x{x}")

        # 3. Bs cp.async.cg 16B
        bs_mat: list[list[tuple[int, int] | None]] = [[None] * bn for _ in range(tkd)]
        for x in range(eb2):
            addrs = []
            for t in range(256):
                kr0 = t // bn2
                jc0 = 2 * (t & (bn2 - 1))
                kr = kr0 + x * b_row_step
                b_sw = jc0 ^ ((kr0 & 3) << 2)
                assert b_sw % 2 == 0 and 0 <= b_sw <= bn - 2
                assert bs_mat[kr][b_sw] is None and bs_mat[kr][b_sw + 1] is None
                bs_mat[kr][b_sw] = (kr, jc0)
                bs_mat[kr][b_sw + 1] = (kr, jc0 + 1)
                addrs.append((kr * bn + b_sw) * 8)
            _assert_zero_bank_conflicts(addrs, 16, f"Bs_16B_{bm}x{bn}_x{x}")

        as_flat = [as_mat[r][c] for r in range(bm) for c in range(tkd)]
        bs_flat = [bs_mat[kr][c] for kr in range(tkd) for c in range(bn)]

        # 4. As DMMA LDS.64
        for ks in range(4):
            for rt in range(rt_max):
                addrs = []
                for t in range(256):
                    lane, warp = t & 31, t >> 5
                    wr, g, kq = warp // k_warp_n, lane >> 2, lane & 3
                    row_base = wr * wm
                    a_off = (row_base + g) * tkd + (((ks ^ (g & 3)) << 2) | kq)
                    idx = a_off + rt * (8 * tkd)
                    assert as_flat[idx] == (row_base + rt * 8 + g, ks * 4 + kq)
                    addrs.append(idx * 8)
                _assert_zero_bank_conflicts(addrs, 8, f"As_LDS64_{bm}x{bn}_ks{ks}_rt{rt}")

        # 5. Bs DMMA LDS.64
        for ks in range(4):
            for ct in range(ct_max):
                addrs = []
                for t in range(256):
                    lane, warp = t & 31, t >> 5
                    wc, g, kq = warp % k_warp_n, lane >> 2, lane & 3
                    col_base = wc * wn
                    b_even = kq * bn + ((col_base + g) ^ (kq << 2))
                    b_odd = kq * bn + ((col_base + 8 + g) ^ (kq << 2))
                    idx = (b_odd if (ct & 1) else b_even) + ks * (4 * bn) + (ct >> 1) * 16
                    assert bs_flat[idx] == (ks * 4 + kq, col_base + ct * 8 + g)
                    addrs.append(idx * 8)
                _assert_zero_bank_conflicts(addrs, 8, f"Bs_LDS64_{bm}x{bn}_ks{ks}_ct{ct}")


# ---------------------------------------------------------------------------
# 5. 8-row grouped CTA swizzle bijection
# ---------------------------------------------------------------------------

def test_w47_cta_swizzle_bijection() -> None:
    group_m = 8
    for gx, gy in ((1, 1), (1, 7), (7, 1), (3, 11), (8, 8), (9, 17), (16, 16), (32, 17), (5, 25)):
        seen: set[tuple[int, int]] = set()
        for by in range(gy):
            for bx in range(gx):
                lin = by * gx + bx
                grp_sz = group_m * gx
                grp = lin // grp_sz
                rem = lin - grp * grp_sz
                by0 = grp * group_m
                gm = min(group_m, gy - by0)
                sw_bx = rem // gm
                sw_by = by0 + (rem - sw_bx * gm)
                assert 0 <= sw_bx < gx and 0 <= sw_by < gy
                seen.add((sw_bx, sw_by))
        assert len(seen) == gx * gy, f"CTA swizzle not bijection for {(gx, gy)}"


# ---------------------------------------------------------------------------
# 6. Behavioral reference simulation of the f64 DMMA swizzled kernel
# ---------------------------------------------------------------------------

def _simulate_dmma_f64_tile(
    a: list[list[float]],
    b: list[list[float]],
    w: list[float] | None,
    c_in: list[list[float]],
    lo: int,
    hi: int,
    alpha: float,
    beta: float,
    read_c: bool,
    bm: int,
    bn: int,
) -> list[list[float]]:
    """Exact lane-by-lane simulation of lrx_active_gemm_dmma_f64 over a full (m, n) matrix."""
    m, n = len(a), len(b[0])
    tkd = 16
    k_warp_m = 4 if bm > bn else 2
    k_warp_n = 8 // k_warp_m
    wm, wn = bm // k_warp_m, bn // k_warp_n
    rt_max, ct_max = wm // 8, wn // 8
    ea2 = bm // 32
    bn2 = bn // 2
    b_row_step = 256 // bn2
    eb2 = tkd // b_row_step
    gx, gy = math.ceil(n / bn), math.ceil(m / bm)
    c_out = [[-999.0] * n for _ in range(m)]
    nan = float("nan")

    for by in range(gy):
        for bx in range(gx):
            # 8-row grouped CTA swizzle
            lin = by * gx + bx
            grp = lin // (8 * gx)
            rem = lin - grp * (8 * gx)
            by0 = grp * 8
            gm = min(8, gy - by0)
            sw_bx = rem // gm
            sw_by = by0 + (rem - sw_bx * gm)
            row0, col0 = sw_by * bm, sw_bx * bn

            # Accumulators indexed by [warp][rt][ct][g][kq][2]
            cr = [
                [[[[[0.0, 0.0] for _ in range(4)] for _ in range(8)] for _ in range(ct_max)] for _ in range(rt_max)]
                for _ in range(8)
            ]
            for k0 in range(lo, hi, tkd):
                as_flat = [nan] * (bm * tkd)
                bs_flat = [nan] * (tkd * bn)
                # Load As & Bs (including odd-hi zero-fill)
                for t in range(256):
                    c0 = 2 * (t & 7)
                    r0 = t >> 3
                    a_sw = c0 ^ ((r0 & 3) << 2)
                    kk = k0 + c0
                    for x in range(ea2):
                        r = r0 + x * 32
                        i = row0 + r
                        base_a = r * tkd + a_sw
                        as_flat[base_a] = a[i][kk] if (i < m and kk < hi) else 0.0
                        as_flat[base_a + 1] = a[i][kk + 1] if (i < m and kk + 1 < hi) else 0.0
                    kr0 = t // bn2
                    jc0 = 2 * (t & (bn2 - 1))
                    b_sw = jc0 ^ ((kr0 & 3) << 2)
                    jj0 = col0 + jc0
                    for x in range(eb2):
                        kr = kr0 + x * b_row_step
                        kb = k0 + kr
                        base_b = kr * bn + b_sw
                        bs_flat[base_b] = b[kb][jj0] if (kb < hi and jj0 < n) else 0.0
                        bs_flat[base_b + 1] = b[kb][jj0 + 1] if (kb < hi and jj0 + 1 < n) else 0.0
                # In-place double2 Wq weighting
                if w is not None:
                    for t in range(256):
                        c0 = 2 * (t & 7)
                        r0 = t >> 3
                        a_sw = c0 ^ ((r0 & 3) << 2)
                        kk = k0 + c0
                        if kk < hi:
                            w0 = w[kk]
                            w1 = w[kk + 1] if (kk + 1 < hi) else 0.0
                            for x in range(ea2):
                                r = r0 + x * 32
                                if row0 + r < m:
                                    base_a = r * tkd + a_sw
                                    as_flat[base_a] *= w0
                                    as_flat[base_a + 1] *= w1
                # DMMA m8n8k4 over ks = 0..3 using exact swizzled offsets
                for ks in range(4):
                    b_ks = ks * (4 * bn)
                    for warp in range(8):
                        wr, wc = warp // k_warp_n, warp % k_warp_n
                        row_base, col_base = wr * wm, wc * wn
                        a_tile = [[[0.0] * 4 for _ in range(8)] for _ in range(rt_max)]
                        b_tile = [[[0.0] * 8 for _ in range(4)] for _ in range(ct_max)]
                        for lane in range(32):
                            g, kq = lane >> 2, lane & 3
                            a_off = (row_base + g) * tkd + (((ks ^ (g & 3)) << 2) | kq)
                            for rt in range(rt_max):
                                a_tile[rt][g][kq] = as_flat[a_off + rt * (8 * tkd)]
                            b_even = kq * bn + ((col_base + g) ^ (kq << 2))
                            b_odd = kq * bn + ((col_base + 8 + g) ^ (kq << 2))
                            for ct in range(ct_max):
                                idx = (b_odd if (ct & 1) else b_even) + b_ks + (ct >> 1) * 16
                                b_tile[ct][kq][g] = bs_flat[idx]
                        for rt in range(rt_max):
                            at = a_tile[rt]
                            for ct in range(ct_max):
                                bt = b_tile[ct]
                                acc = cr[warp][rt][ct]
                                for g in range(8):
                                    ag = at[g]
                                    acc_g = acc[g]
                                    for kq in range(4):
                                        j0_loc = 2 * kq
                                        s0 = ag[0] * bt[0][j0_loc] + ag[1] * bt[1][j0_loc] + ag[2] * bt[2][j0_loc] + ag[3] * bt[3][j0_loc]
                                        s1 = ag[0] * bt[0][j0_loc + 1] + ag[1] * bt[1][j0_loc + 1] + ag[2] * bt[2][j0_loc + 1] + ag[3] * bt[3][j0_loc + 1]
                                        acc_g[kq][0] += s0
                                        acc_g[kq][1] += s1

            # Epilogue (vectorized double2 when even n, scalar tail when odd n)
            for warp in range(8):
                wr, wc = warp // k_warp_n, warp % k_warp_n
                row_base, col_base = wr * wm, wc * wn
                for lane in range(32):
                    g, kq = lane >> 2, lane & 3
                    for rt in range(rt_max):
                        i = row0 + row_base + rt * 8 + g
                        if i >= m:
                            continue
                        for ct in range(ct_max):
                            j0 = col0 + col_base + ct * 8 + 2 * kq
                            if j0 >= n:
                                continue
                            v0 = alpha * cr[warp][rt][ct][g][kq][0]
                            if read_c:
                                v0 += beta * c_in[i][j0]
                            c_out[i][j0] = v0
                            if j0 + 1 < n:
                                v1 = alpha * cr[warp][rt][ct][g][kq][1]
                                if read_c:
                                    v1 += beta * c_in[i][j0 + 1]
                                c_out[i][j0 + 1] = v1
    return c_out


def test_w47_dmma_f64_behavioral_simulation() -> None:
    rng = random.Random(47)
    nan = float("nan")
    cases = [
        # (bm, bn, m, k, n, lo, hi, weighted, beta)
        (32, 32, 37, 35, 39, 3, 30, True, 0.0),     # odd M/N/K/lo/hi, poisoned NaN C
        (64, 64, 67, 50, 68, 4, 49, True, 1.0),     # even K/lo + odd hi (src_bytes=8 tail) + accumulate
        (128, 64, 130, 36, 70, 0, 36, False, 0.5),  # 128x64 Hopper/Blackwell warp grid (4x2), unweighted
        (128, 128, 131, 35, 129, 5, 5, True, 0.0),  # empty interval on d128 with poisoned NaN A/B/W/C
        (128, 128, 131, 35, 129, 2, 33, True, 1.0), # d128 odd M/N/K/hi + weighted + accumulate
    ]
    for bm, bn, m, k, n, lo, hi, weighted, beta in cases:
        a0 = [[rng.gauss(0.0, 1.0) for _ in range(k)] for _ in range(m)]
        b0 = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(k)]
        w0 = [rng.gauss(0.0, 1.0) for _ in range(k)]
        c0 = [[nan if beta == 0.0 else rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]
        # Poison all inactive A/B/W slices with NaNs.
        a = [[a0[i][j] if lo <= j < hi else nan for j in range(k)] for i in range(m)]
        b = [[b0[j][c] if lo <= j < hi else nan for c in range(n)] for j in range(k)]
        w = [w0[j] if lo <= j < hi else nan for j in range(k)]
        alpha = 1.25
        got = _simulate_dmma_f64_tile(
            a, b, w if weighted else None, c0, lo, hi, alpha, beta, read_c=(beta != 0.0), bm=bm, bn=bn
        )
        max_err, max_ref = 0.0, 0.0
        for i in range(m):
            ai = a0[i]
            for j in range(n):
                s = 0.0
                for kk in range(lo, hi):
                    s += (ai[kk] * w0[kk] if weighted else ai[kk]) * b0[kk][j]
                ref = alpha * s + (beta * c0[i][j] if beta != 0.0 else 0.0)
                val = got[i][j]
                assert math.isfinite(val), f"Non-finite output at ({i},{j}) for case {(bm, bn, m, k, n, lo, hi)}"
                max_err = max(max_err, abs(val - ref))
                max_ref = max(max_ref, abs(ref))
        rel = max_err / max(max_ref, 1.0)
        assert rel < 1e-13, f"Mismatch {rel:.2e} for case {(bm, bn, m, k, n, lo, hi)}"
