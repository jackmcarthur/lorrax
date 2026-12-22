"""Wave 44 unit tests (Builder W44-D): ROCm kdft router parity, splits, and prewarm.

Pure-Python / mocked tests (no GPU or heavy XLA execution required):
1. ``kdft_outer_tile``, ``kdft_outer_refusal``, ``kdft_outer_decode_refusal`` parity with
   ``src/ffi/cpp/kdft/kconv_outer_rocm_ffi.cc``, default unlock for ``nk >= 32``, and
   ``LORRAX_KDFT_OUTER=0/off`` disable kill-switch.
2. ``plane_fft_split`` Cooley-Tukey non-coprime splits (``32=(8,4)``, ``64=(8,8)``,
   ``81=(9,9)``, ``128=(16,8)``), ``KDFT_PLANE_FFT_SLOW_AXES == ()``, and
   ``kdft_plane_fft_refusal``.
3. ``KDFT_KBOX_PLANE_MIN_COLS == 16``, ``kdft_kbox_arm`` parity with ``kbox_rspace_ffi.cc``,
   and ``kdft_plane_no`` unpadded XOR ``RS=64`` parity with ``kbox_plane_ffi.cc``.
4. Leader-partitioned ROCm ``prewarm_plane_fft`` and ``prewarm_bse_kgrid`` call graphs
   (both C-hook background path and lockstep-FFI fallback path, zero CUDA leakage).
5. C++ source-level parity assertions on edited ``src/ffi/cpp/kdft/*`` files.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_KDFT_CPP = _REPO / "src" / "ffi" / "cpp" / "kdft"


# ---------------------------------------------------------------------------
# 1. BSE kconv_outer & kconv_outer_dec router / tile parity + kill-switch
# ---------------------------------------------------------------------------


def test_kdft_outer_tile_and_refusal_default_unlock_and_kill_switch(monkeypatch):
    from ffi import fft as F

    monkeypatch.delenv("LORRAX_KDFT_OUTER", raising=False)

    # Exact mirror of kconv_outer_rocm_ffi.cc::plan_tile
    assert F.kdft_outer_tile((5, 5, 1)) == (8, 8)
    assert F.kdft_outer_tile((5, 5, 1), use_mfma=True) == (4, 16)
    assert F.kdft_outer_tile((4, 4, 4)) == (4, 8)
    assert F.kdft_outer_tile((4, 4, 4), prefer_half_lds=True) == (4, 8)
    assert F.kdft_outer_tile((4, 4, 4), use_mfma=True) == (4, 16)
    assert F.kdft_outer_tile((8, 8, 1)) == (8, 8)
    assert F.kdft_outer_tile((8, 8, 1), prefer_half_lds=True) == (4, 8)
    assert F.kdft_outer_tile((8, 8, 1), use_mfma=True) == (4, 16)
    assert F.kdft_outer_tile((6, 6, 1)) == (8, 8)
    assert F.kdft_outer_tile((6, 6, 1), prefer_half_lds=True) == (4, 8)
    assert F.kdft_outer_tile((6, 6, 6)) == (4, 4)
    assert F.kdft_outer_tile((12, 12, 1)) == (4, 4)
    assert F.kdft_outer_tile((8, 8, 8)) == (1, 2)
    assert F.kdft_outer_tile((12, 12, 12)) == (1, 1)
    assert F.kdft_outer_tile((16, 16, 16)) == (0, 0)

    # Default (unset) unlocks all supported BSE grids (including nk >= 32) for BOTH outer & decode.
    for kg in ((5, 5, 1), (4, 4, 4), (8, 8, 1), (6, 6, 1), (6, 6, 6), (12, 12, 1), (12, 12, 12)):
        assert F.kdft_outer_refusal(kg) == "", f"expected {kg} outer unlocked by default"
    for kg, nc in (
        ((5, 5, 1), 4),
        ((5, 5, 1), 8),
        ((5, 5, 1), 16),
        ((4, 4, 4), 8),
        ((4, 4, 4), 16),
        ((4, 4, 4), 32),
        ((8, 8, 1), 8),
        ((8, 8, 1), 32),
        ((6, 6, 1), 8),
        ((6, 6, 6), 8),
        ((6, 6, 6), 32),
        ((12, 12, 1), 16),
        ((12, 12, 12), 1),
    ):
        assert F.kdft_outer_decode_refusal(kg, nc) == "", f"expected {(kg, nc)} decode unlocked by default"

    # Half-LDS scalar nc <= 8 succeeds even without MFMA.
    assert F.kdft_outer_decode_refusal((4, 4, 4), 8, mfma=False) == ""
    assert F.kdft_outer_decode_refusal((5, 5, 1), 8, mfma=False) == ""

    # Hardware/tile limits are still refused by exact GATE name (kMaxCBlocks=8 unlocks up to nc=128 on 4x4x4).
    assert "GATE kdft-kconv-outer-tile" in F.kdft_outer_refusal((16, 16, 16))
    assert "GATE kdft-axis" in F.kdft_outer_refusal((41, 1, 1))
    assert "GATE kdft-kconv-outer-decode-tile" in F.kdft_outer_decode_refusal((8, 8, 8), 64)
    assert "GATE kdft-kconv-outer-decode-tile" in F.kdft_outer_decode_refusal((4, 4, 4), 0)
    assert F.kdft_outer_decode_refusal((4, 4, 4), 48) == ""
    assert F.kdft_outer_decode_refusal((4, 4, 4), 128) == ""
    assert "GATE kdft-kconv-outer-decode-tile" in F.kdft_outer_decode_refusal((4, 4, 4), 129)
    assert "GATE kdft-kconv-outer-decode-tile" in F.kdft_outer_decode_refusal((4, 4, 4), 65, mfma=False)

    # Explicit enabled values keep native routing enabled.
    for val in ("", "measured", "all", "1", "on", "true", "ALL"):
        monkeypatch.setenv("LORRAX_KDFT_OUTER", val)
        assert F.kdft_outer_refusal((4, 4, 4)) == ""
        assert F.kdft_outer_decode_refusal((4, 4, 4), 8) == ""

    # Explicit disable kill-switch values disable BOTH outer and outer_decode cleanly.
    for val in ("0", "off", "false", "disabled", "none", "OFF"):
        monkeypatch.setenv("LORRAX_KDFT_OUTER", val)
        assert "GATE kdft-kconv-outer-disabled" in F.kdft_outer_refusal((4, 4, 4))
        assert "GATE kdft-kconv-outer-disabled" in F.kdft_outer_decode_refusal((4, 4, 4), 8)

    # Invalid LORRAX_KDFT_OUTER value refuses loudly.
    monkeypatch.setenv("LORRAX_KDFT_OUTER", "bogus_mode")
    with pytest.raises(ValueError, match="LORRAX_KDFT_OUTER"):
        F.kdft_outer_refusal((4, 4, 4))


# ---------------------------------------------------------------------------
# 2. Mode 10 plane_fft_split (Cooley-Tukey) + KDFT_PLANE_FFT_SLOW_AXES
# ---------------------------------------------------------------------------


def test_plane_fft_split_noncoprime_and_slow_axes():
    from ffi import fft as F

    # Backward-compatible default (allow_noncoprime=False)
    assert F.plane_fft_split(64) is None
    assert F.plane_fft_split(32) == (32, 1)
    assert F.plane_fft_split(36) == (9, 4)

    # Non-coprime Cooley-Tukey splits (allow_noncoprime=True)
    assert F.plane_fft_split(32, allow_noncoprime=True) == (8, 4)
    assert F.plane_fft_split(64, allow_noncoprime=True) == (8, 8)
    assert F.plane_fft_split(81, allow_noncoprime=True) == (9, 9)
    assert F.plane_fft_split(128, allow_noncoprime=True) == (16, 8)
    assert F.plane_fft_split(25, allow_noncoprime=True) == (5, 5)
    assert F.plane_fft_split(27, allow_noncoprime=True) == (9, 3)
    assert F.plane_fft_split(16, allow_noncoprime=True) == (16, 1)
    assert F.plane_fft_split(36, allow_noncoprime=True) == (9, 4)
    assert F.plane_fft_split(37, allow_noncoprime=True) == (37, 1)
    assert F.plane_fft_split(41, allow_noncoprime=True) is None

    # 32 removed from KDFT_PLANE_FFT_SLOW_AXES; 32x32 & 64x32 pass refusal cleanly.
    assert F.KDFT_PLANE_FFT_SLOW_AXES == ()
    assert F.kdft_plane_fft_refusal(32, 32, 32) == ""
    assert F.kdft_plane_fft_refusal(64, 32, 32) == ""
    assert "GATE kdft-plane-split" in F.kdft_plane_fft_refusal(41, 32, 16)


# ---------------------------------------------------------------------------
# 3. Mode 11 kPlaneMinCols == 16 & Mode 6 unpadded XOR RS=64 parity
# ---------------------------------------------------------------------------


def test_kbox_plane_xor_and_rspace_plane_min_cols_parity(monkeypatch):
    from ffi import fft as F

    monkeypatch.delenv("LORRAX_KDFT_KBOX_ARM", raising=False)

    assert F.KDFT_KBOX_PLANE_MIN_COLS == 16
    # 12^3 ns=2 now takes 2-pass split (tile=24 >= 16) instead of 3-pass split3.
    assert F.kdft_kbox_arm(11, (12, 12, 12), 2) == ("split", 24)
    # 12^3 ns=4 has tile=16 (< grp=32): stays 16 without rounding to 0.
    assert F.kdft_kbox_arm(11, (12, 12, 12), 4) == ("split", 16)
    # 16^3 ns=4 still cannot fit 2-pass plane and stays on split3.
    assert F.kdft_kbox_arm(11, (16, 16, 16), 4)[0] == "split3"
    # Mode 9 16^3 ns=1 has tile=15 < 16 -> split3.
    assert F.kdft_kbox_arm(9, (16, 16, 16), 1, 1)[0] == "split3"

    # Mode 6 2-bank spin-pair streaming (W46 kbox-plane-v3): fits no=16 in <= 32 KiB LDS
    # regardless of ns (4x larger batch than legacy ns=2 no=4, 16x larger than ns=4 no=1).
    assert F.kdft_plane_no((4, 4, 4), 2) == 16
    assert F.kdft_plane_no((8, 8, 1), 2) == 16
    assert F.kdft_plane_no((4, 4, 4), 2, equal_windows=True) == 16
    assert F.kdft_plane_no((4, 4, 4), 4) == 16
    assert F.kdft_plane_no((4, 4, 4), 4, equal_windows=True) == 16
    assert F.kdft_plane_refusal((4, 4, 4), 2) == ""


# ---------------------------------------------------------------------------
# 4. ROCm prewarm_plane_fft & prewarm_bse_kgrid (mocked, leader-partitioned)
# ---------------------------------------------------------------------------


def _fake_rocm_mesh(px: int = 2, py: int = 2):
    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=3, device_kind="AMD Instinct MI250X")
    return SimpleNamespace(devices=np.array([[fake_dev]]), shape={"x": px, "y": py})


def test_rocm_prewarm_plane_fft_leader_partition_and_p1(monkeypatch):
    from ffi import fft as F
    from ffi import gate as fgate
    from ffi.common import ffi_loader

    mesh = _fake_rocm_mesh()
    calls: list[tuple] = []
    reg_calls: list[tuple] = []

    def _fake_plane_prebuild(dev, nb, nc, b1, c1, rows, cdir, why, why_len):
        calls.append((dev, nb, nc, b1, c1, rows, cdir.decode()))
        return 0

    fake_lib = SimpleNamespace(lrx_plane_gather_prebuild_rocm=_fake_plane_prebuild)
    monkeypatch.setattr(ffi_loader, "loaded_lib", lambda leg: fake_lib if leg == "ROCM" else None)
    monkeypatch.setattr(ffi_loader, "get_lib", lambda leg: fake_lib)
    monkeypatch.setattr(F, "kconv_backend", lambda m, kg=None: "xla")
    monkeypatch.setattr(fgate, "mesh_ffi_platform", lambda m: "ROCM")
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake_rocm_cache")
    monkeypatch.setattr(F, "_KDFT_DOWN", [])
    monkeypatch.setattr(
        F, "_register_prewarm_coordination",
        lambda scope, leaders, **kw: reg_calls.append((scope, leaders, kw.get("my_rank"), kw.get("platform"), kw.get("drain_fn"))),
    )

    # P = 1: spawns background prebuild with 32 = (8, 4) split on BOTH nb and nc -> b1=8, c1=8.
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    F.prewarm_plane_fft(mesh, 32, 32, 32)
    F._drain_rocm_prewarm_threads()
    assert calls == [(3, 32, 32, 8, 8, 32, "/tmp/fake_rocm_cache")]
    assert reg_calls == []

    # P = 4 with default leader_rank=None: only rank 0 builds; all 4 register ROCM coordination.
    calls.clear()
    reg_calls.clear()
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(F, "_cubin_cache_locality", lambda _c: (True, int(jax.process_index()), 4, ""))
    for rank in range(4):
        monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
        F.prewarm_plane_fft(mesh, 32, 64, 20)
    F._drain_rocm_prewarm_threads()
    assert calls == [(3, 32, 64, 8, 8, 20, "/tmp/fake_rocm_cache")]
    assert len(reg_calls) == 4
    assert all(leaders == (0,) and plat == "ROCM" for _, leaders, _, plat, _ in reg_calls)

    # P = 4 with explicit leader_rank=2: only rank 2 builds; caller owns coordination.
    calls.clear()
    reg_calls.clear()
    for rank in range(4):
        mesh.devices.flat[0].process_index = rank
        monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
        F.prewarm_plane_fft(mesh, 32, 32, 16, leader_rank=2)
    F._drain_rocm_prewarm_threads()
    assert calls == [(3, 32, 32, 8, 8, 16, "/tmp/fake_rocm_cache")]
    assert reg_calls == []


def test_rocm_prewarm_bse_kgrid_leader_partition_and_fallback(monkeypatch):
    from ffi import fft as F
    from ffi import gate as fgate
    from ffi.common import ffi_loader

    mesh = _fake_rocm_mesh(px=2, py=2)
    c_calls_by_rank: dict[int, list[tuple]] = {}
    ffi_exec_by_rank: dict[int, list[tuple]] = {}
    prep_calls_by_rank: dict[int, list[tuple]] = {}
    reg_calls: list[tuple] = []

    monkeypatch.delenv("LORRAX_KDFT_OUTER", raising=False)
    monkeypatch.setattr(F, "kconv_backend", lambda m, kg=None: "xla")
    monkeypatch.setattr(fgate, "mesh_ffi_platform", lambda m: "ROCM")
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake_rocm_bse")
    monkeypatch.setattr(F, "_KDFT_DOWN", [])
    monkeypatch.setattr(ffi_loader, "probe_target", lambda target, leg: (True, ""))
    monkeypatch.setattr(
        F, "_prewarm_mathdx",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("CUDA _prewarm_mathdx must not run on ROCm")),
    )
    monkeypatch.setattr(
        F, "_register_prewarm_coordination",
        lambda scope, leaders, **kw: reg_calls.append((scope, leaders, kw.get("my_rank"), kw.get("platform"))),
    )
    monkeypatch.setattr(jax, "block_until_ready", lambda x: x)

    # Path A: C prebuild hook present for kconv_outer[_dec] + lockstep FFI for kfft_kminor/kconv_klead.
    cur_rank = [0]

    def _fake_outer_prebuild(dev, nkx, nky, nkz, K, conj, nc, vreal, cdir, why, why_len):
        c_calls_by_rank.setdefault(cur_rank[0], []).append((dev, nkx, nky, nkz, K, conj, nc, vreal))
        return 0

    fake_lib = SimpleNamespace(lrx_kconv_outer_prebuild_rocm=_fake_outer_prebuild)
    monkeypatch.setattr(ffi_loader, "loaded_lib", lambda leg: fake_lib if leg == "ROCM" else None)
    monkeypatch.setattr(ffi_loader, "get_lib", lambda leg: fake_lib)

    def _fake_prepare(m, ffi_targets, cdir):
        r = cur_rank[0]
        prep_calls_by_rank[r] = list(ffi_targets)
        return {t: (lambda _t=t, _r=r: ffi_exec_by_rank.setdefault(_r, []).append(_t)) for t in ffi_targets}

    orig_prepare = F._prepare_rocm_bse_ffi_prewarm
    monkeypatch.setattr(F, "_prepare_rocm_bse_ffi_prewarm", _fake_prepare)
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(F, "_cubin_cache_locality", lambda _c: (True, cur_rank[0], 4, ""))

    for rank in range(4):
        cur_rank[0] = rank
        mesh.devices.flat[0].process_index = rank
        monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
        F.prewarm_bse_kgrid(
            mesh, (4, 4, 4), ns=1, leader_partition=True,
            n_val=6, n_cond=8, tda=True, v_real=True,
            include_grid=True, include_outer_decode=True,
        )
        F._drain_rocm_prewarm_threads()

    # Exact ROCm K = min(6, 8) = 6 (NOT padded to 8 like CUDA!), nc = 8, v_real = 1.
    all_c = [x for vals in c_calls_by_rank.values() for x in vals]
    assert sorted(all_c) == sorted([
        (3, 4, 4, 4, 6, 0, 8, 1),
        (3, 4, 4, 4, 6, 1, 8, 1),
        (3, 4, 4, 4, 6, 0, 0, 1),
        (3, 4, 4, 4, 6, 1, 0, 1),
    ])
    # All 4 ranks prepared identical FFI targets in lockstep (0 compile divergence).
    expected_ffi = [("kfft_kminor", 4, 4, 4), ("kconv_klead", 4, 4, 4)]
    assert all(prep_calls_by_rank[r] == expected_ffi for r in range(4))
    # Each FFI target executed exactly once across the 4 ranks (round-robin indices 4, 5 -> ranks 0, 1).
    all_ffi_exec = [x for vals in ffi_exec_by_rank.values() for x in vals]
    assert sorted(all_ffi_exec) == sorted(expected_ffi)
    assert len(reg_calls) == 4
    assert all(leaders == (0, 1, 2, 3) and plat == "ROCM" for _, leaders, _, plat in reg_calls)

    # Path B: C prebuild hook absent -> outer[_dec] joins lockstep FFI list; collective NOT-ready skips cleanly.
    fake_lib_no_c = SimpleNamespace()
    monkeypatch.setattr(ffi_loader, "loaded_lib", lambda leg: fake_lib_no_c if leg == "ROCM" else None)
    monkeypatch.setattr(ffi_loader, "get_lib", lambda leg: fake_lib_no_c)
    c_t, ffi_t = F._rocm_bse_prewarm_targets(
        mesh, (4, 4, 4), n_val=6, n_cond=8, tda=True, v_real=False,
        include_grid=True, include_outer_decode=True, has_outer_cfunc=False,
    )
    assert c_t == []
    assert [t[0] for t in ffi_t] == ["kfft_kminor", "kconv_klead", "outer_dec", "outer_dec", "outer", "outer"]

    # Collective readiness gate in real _prepare_rocm_bse_ffi_prewarm prevents partial-rank compile.
    monkeypatch.setattr(F, "_prepare_rocm_bse_ffi_prewarm", orig_prepare)
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: object())
    import ffi.common.broadcast as _bc
    monkeypatch.setattr(
        _bc, "reduce_bytes_to_all",
        lambda buf, *, key, reduce: reduce([buf, np.asarray([0], np.uint8)]),
    )
    monkeypatch.setattr(
        F, "_rocm_kfft_kminor_prewarm_program",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not compile when peer is not ready")),
    )
    assert F._prepare_rocm_bse_ffi_prewarm(mesh, [("kfft_kminor", 4, 4, 4)], "/tmp/fake_rocm_bse") == {}


# ---------------------------------------------------------------------------
# 5. C++ source-level parity assertions
# ---------------------------------------------------------------------------


def test_cpp_kdft_constants_and_structural_parity():
    rspace_cc = (_KDFT_CPP / "kbox_rspace_ffi.cc").read_text(encoding="utf-8")
    rspace_h = (_KDFT_CPP / "kbox_rspace_kernel.h").read_text(encoding="utf-8")
    outer_cc = (_KDFT_CPP / "kconv_outer_rocm_ffi.cc").read_text(encoding="utf-8")
    outer_h = (_KDFT_CPP / "kconv_outer_kernel.h").read_text(encoding="utf-8")
    plane_cc = (_KDFT_CPP / "kbox_plane_ffi.cc").read_text(encoding="utf-8")
    plane_h = (_KDFT_CPP / "kbox_plane_kernel.h").read_text(encoding="utf-8")
    gather_cc = (_KDFT_CPP / "plane_gather_ffi.cc").read_text(encoding="utf-8")
    gather_h = (_KDFT_CPP / "plane_gather_kernel.h").read_text(encoding="utf-8")
    unfold_cc = (_KDFT_CPP / "kbox_unfold_ffi.cc").read_text(encoding="utf-8")
    unfold_h = (_KDFT_CPP / "kbox_unfold_kernel.h").read_text(encoding="utf-8")

    # Mode 11: kPlaneMinCols=16, m11_qgather eliminated, merged ChiLoad op=0,1.
    assert "kPlaneMinCols = 16;" in rspace_cc
    assert "lrx_kbox_m11_qgather" not in rspace_cc
    assert "lrx_kbox_m11_qgather" not in rspace_h
    assert "if constexpr (TRC % GRP == 0)" in rspace_h

    # BSE kconv_outer: fused X-inv+MidV+X-fwd (W46), W47 1024-thr/minb=2/t_groups co-sched, W48 zero-spill v6, prebuild symbol.
    assert "conv3_fused_x_xor" not in outer_h
    assert "LRX_C_ENTRY(lrx_kconv_outer_prebuild)" in outer_cc
    assert 'prog.extra_key = "kconv-outer-v6"' in outer_cc
    assert "scalar_half_lds" in outer_cc

    # Mode 6: unpadded XOR RS=64 at NK==64, LRX_EQ_WIN preserved.
    assert "LRX_BANK_XOR" in plane_h and "LRX_EQ_WIN" in plane_h
    assert "use_bank_xor" in plane_cc and "kThreads512" in plane_cc

    # Mode 10: Cooley-Tukey non-coprime split + inline lrx_sincospi2 + prebuild symbol.
    assert "lrx_coprime" in gather_h and "lrx_sincospi2" in gather_h
    assert "LRX_C_ENTRY(lrx_plane_gather_prebuild)" in gather_cc

    # Mode 7: NS==1 && WA==1 && WB==1 bypass + ns==1 col gate + half-LDS plane tile.
    assert "NS == 1 && WA == 1 && WB == 1" in unfold_h
    assert "pick_plane_tile" in unfold_cc and "force != 2 && ns == 1" in unfold_cc
