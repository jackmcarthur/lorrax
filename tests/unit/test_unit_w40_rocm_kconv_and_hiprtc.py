"""Wave 40 unit tests (Builder F2): ROCm Mode-6 Route-G gating, Mode-7 split/col
arms + ``prune_static`` + scratch accounting + ``has_fused_w_parent`` parity, and
hipRTC ``.hsaco`` cache / ``_require_target`` / ``_probe_kdft`` / ``_kbox_prebuild`` /
ROCm ``prewarm_gw_kgrid`` coordination.

Lightweight pure-Python / mock tests (zero heavy XLA compiles).
"""
from __future__ import annotations

import ast
import inspect
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. ROI #2: Mode-7 prune_static + single/col/split arms + scratch bytes
# ---------------------------------------------------------------------------


def test_w40_kdft_kbox_refusal_prune_static_and_split_col_arms(monkeypatch):
    """kdft_kbox_refusal mirrors kbox_unfold_ffi.cc::plan_m7 byte-for-byte,
    accounting for prune_static and unblocking Mode-7 col/split arms on ROCm."""
    from ffi import fft as F

    monkeypatch.delenv("LORRAX_KDFT_KBOX_ARM", raising=False)

    # Single-arm grids still take arm == "single" with zero scratch.
    for kg, ns in [((4, 4, 4), 2), ((6, 6, 6), 1), ((4, 4, 4), 1)]:
        arm, single_fits, _col, _split, _st, _pr = F._kdft_kbox_m7_plan(kg, ns)
        assert single_fits is True
        assert arm == "single"
        assert F.kdft_kbox_refusal(kg, ns) == ""
        assert F.kdft_kbox_m7_scratch_bytes(kg, ns, 256) == 0

    # prune_static boundary: (1, 32, 31) ns=2 has tr=1, per_col=63552 <= 65536,
    # but prune_static = align16(2*32*31) + align16(2*31) + 32 = 1984 + 64 + 32 = 2080,
    # so 63552 + 2080 = 65632 > 65536 -> single_fits=False, falls cleanly onto col arm.
    tr, per_col = F._kbox_single_arm((1, 32, 31), 4, 1, F.KDFT_KBOX_LDS)
    assert tr == 1 and per_col == 63552 and per_col <= F.KDFT_KBOX_LDS
    prune_static = F._align16(2 * 32 * 31) + F._align16(2 * 31) + 32
    assert prune_static == 2080
    assert per_col + prune_static == 65632 > F.KDFT_KBOX_LDS
    arm, single_fits, col_fits, split_fits, _st, _pr = F._kdft_kbox_m7_plan((1, 32, 31), 2)
    assert single_fits is False
    assert col_fits is True and split_fits is True
    assert arm == "col"
    assert F.kdft_kbox_refusal((1, 32, 31), 2) == ""
    assert F.kdft_kbox_m7_scratch_bytes((1, 32, 31), 2, 10) == 10 * (1 * 32 * 31) * 4 * 16

    # Newly unblocked Mode-7 grids (col & split arms).
    expected_arms = [
        ((12, 12, 12), 2, "col"),
        ((20, 20, 20), 1, "split"),
        ((20, 20, 20), 2, "split"),
        ((8, 8, 8), 4, "col"),
    ]
    for kg, ns, want_arm in expected_arms:
        arm, single_fits, col_fits, split_fits, _st, _pr = F._kdft_kbox_m7_plan(kg, ns)
        assert single_fits is False
        assert split_fits is True
        assert (col_fits if want_arm == "col" else not col_fits)
        assert arm == want_arm
        assert F.kdft_kbox_refusal(kg, ns) == ""

    # Grids whose split tile exceeds 64 KiB LDS or violate axis/ns limits remain refused.
    assert "GATE kdft-kbox-residency" in F.kdft_kbox_refusal((16, 16, 16), 4)
    assert "GATE kdft-kbox-residency" in F.kdft_kbox_refusal((20, 20, 20), 4)
    assert "GATE kdft-axis" in F.kdft_kbox_refusal((41, 1, 1), 1)
    assert "GATE kdft-kbox-operands" in F.kdft_kbox_refusal((4, 4, 4), 3)


def test_w40_kdft_kbox_m7_scratch_bytes_exact_cpp_mirror(monkeypatch):
    """kdft_kbox_m7_scratch_bytes matches kbox_unfold_ffi.cc ScratchAllocator
    (0 on single arm; chunk * nk * ns^2 * 16 capped at 1 GiB on split/col arms)."""
    from ffi import fft as F

    monkeypatch.delenv("LORRAX_KDFT_KBOX_ARM", raising=False)
    cap = 1 << 30

    # Zero for non-positive pairs, refused grids, and single-arm grids.
    assert F.kdft_kbox_m7_scratch_bytes((12, 12, 12), 2, 0) == 0
    assert F.kdft_kbox_m7_scratch_bytes((12, 12, 12), 2, -5) == 0
    assert F.kdft_kbox_m7_scratch_bytes((16, 16, 16), 4, 100) == 0
    assert F.kdft_kbox_m7_scratch_bytes((4, 4, 4), 2, 1000) == 0

    # Exact uncapped and capped values across col & split grids.
    for kg, ns in [((12, 12, 12), 2), ((20, 20, 20), 1), ((20, 20, 20), 2), ((8, 8, 8), 4)]:
        nk = int(np.prod(kg))
        per_pair = nk * ns * ns * 16
        assert F.kdft_kbox_m7_scratch_bytes(kg, ns, 17) == 17 * per_pair
        big_pairs = 500_000
        want_chunk = max(1, min(big_pairs, cap // per_pair))
        got_capped = F.kdft_kbox_m7_scratch_bytes(kg, ns, big_pairs)
        assert got_capped == want_chunk * per_pair
        assert 0 < got_capped <= cap

    # LORRAX_KDFT_KBOX_ARM=split forces split arm even on a single-arm grid.
    monkeypatch.setenv("LORRAX_KDFT_KBOX_ARM", "split")
    assert F.kdft_kbox_m7_scratch_bytes((4, 4, 4), 2, 10) == 10 * 64 * 4 * 16

    # LORRAX_KDFT_KBOX_ARM=single on a grid where single does not fit still falls to col arm.
    monkeypatch.setenv("LORRAX_KDFT_KBOX_ARM", "single")
    assert F.kdft_kbox_m7_scratch_bytes((12, 12, 12), 2, 5) == 5 * 1728 * 4 * 16


# ---------------------------------------------------------------------------
# 2. ROI #2: has_fused_w_parent + stage_inventory / ppm_tau_kernel parity
# ---------------------------------------------------------------------------


def test_w40_has_fused_w_parent_capability_matrix(monkeypatch):
    """has_fused_w_parent is platform-neutral: True on CUDA mathdx or ROCm
    kbox_wparent-capable grids, False on CPU, xla_reference, or refused ROCm grids."""
    from ffi import fft as F

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", process_index=0, local_hardware_id=0, id=0)
    mesh_with_devs = SimpleNamespace(devices=np.array([[fake_dev]]))

    # CUDA mathdx -> True even for large 20^3 grid.
    monkeypatch.setattr(F, "kconv_backend", lambda m, kg=None: "mathdx")
    assert F.has_fused_w_parent(mesh_with_devs, (20, 20, 20), 2) is True

    # xla_reference() forces False unconditionally.
    with F.xla_reference():
        assert F.has_fused_w_parent(mesh_with_devs, (4, 4, 4), 1) is False

    # ROCm real mesh delegates to rocm_kbox_wparent_target(mesh, kgrid, ns, 1, 1).
    monkeypatch.setattr(F, "kconv_backend", lambda m, kg=None: "xla")
    monkeypatch.setattr(
        F, "rocm_kbox_wparent_target",
        lambda m, kg, ns, wa=1, wb=1: (
            F.KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET
            if F.kdft_kbox_wparent_refusal(kg, ns, wa, wb) == ""
            else None
        ),
    )
    assert F.has_fused_w_parent(mesh_with_devs, (4, 4, 4), 1) is True
    assert F.has_fused_w_parent(mesh_with_devs, (20, 20, 20), 2) is True
    assert F.has_fused_w_parent(mesh_with_devs, (20, 20, 20), 4) is False

    # Mock mesh without .devices (e.g. planner unit tests) falls back via mesh_platform.
    import distrib_la
    mock_mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(F, "_KDFT_DOWN", [])
    assert F.has_fused_w_parent(mock_mesh, (4, 4, 4), 1) is True
    assert F.has_fused_w_parent(mock_mesh, (20, 20, 20), 2) is True
    assert F.has_fused_w_parent(mock_mesh, (20, 20, 20), 4) is False

    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CPU")
    assert F.has_fused_w_parent(mock_mesh, (4, 4, 4), 1) is False


def test_w40_stage_inventory_and_ppm_tau_kernel_rocm_parity(monkeypatch):
    """Analytical stage_inventory._sigma_platform_spec and runtime ppm_tau_kernel
    agree identically on ROCm fused_w, stores_rows_in_kernel, Mode-7 split scratch,
    and live_in=None for ROCm kbox_wparent."""
    from ffi import fft as F
    from gw import ppm_tau_kernel as PTK
    from gw import stage_inventory as SI

    monkeypatch.delenv("LORRAX_KDFT_KBOX_ARM", raising=False)

    # Case A: small ROCm grid (4^3, ns=1) -> fits kbox_wparent single arm -> fused_w=True, scratch=0.
    deck_small = SI.Deck(
        nk=64, n_parent=10, nq=10, ns=1, nb=64, nb_qp=16, ng=256,
        fft=(16, 16, 16), nmu=128, kgrid=(4, 4, 4),
    )
    _plat_s, _u_s, _sizes_s, fused_s, stores_s, _cuts_s, scr_fn_s = SI._sigma_platform_spec(
        deck_small, P=4, static=False, platform="ROCM",
    )
    assert fused_s is True
    # ROCm kbox_wparent does not take output_blocks, so stores_rows_in_kernel is False
    # when fused wparent owns the call (P1-1 planner/runtime parity).
    assert stores_s is False
    assert scr_fn_s(32)(64) == 0

    # Case B: large ROCm grid (20^3, ns=2) -> wparent split arm active
    # -> fused_w=True, stores_rows_in_kernel=False, scratch == kdft_kbox_wparent_scratch_bytes!
    deck_big = SI.Deck(
        nk=8000, n_parent=500, nq=500, ns=2, nb=64, nb_qp=16, ng=512,
        fft=(24, 24, 24), nmu=256, kgrid=(20, 20, 20),
    )
    _plat_b, _u_b, _sizes_b, fused_b, stores_b, _cuts_b, scr_fn_b = SI._sigma_platform_spec(
        deck_big, P=4, static=False, platform="ROCM",
    )
    assert fused_b is True
    assert stores_b is False
    assert scr_fn_b(32)(64) == F.kdft_kbox_wparent_scratch_bytes((20, 20, 20), 2, 64 * 32)
    assert scr_fn_b(32)(64) > 0

    # Runtime choose_sigma_subtile_plan(analytical=False) must agree with analytical=True
    # on BOTH Case A (ROCm wparent single arm) and Case B (ROCm wparent split arm)!
    import distrib_la
    from common import gpu_utils
    from gw import greens_function_kernel as GFK

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", process_index=0, local_hardware_id=0, id=0)
    rocm_mesh = SimpleNamespace(
        shape={"x": 2, "y": 2},
        axis_names=("x", "y"),
        size=4,
        devices=np.array([[fake_dev, fake_dev], [fake_dev, fake_dev]]),
    )
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "xla")
    monkeypatch.setattr(
        F, "rocm_kbox_target",
        lambda _m, kg, op, ns=1: (
            F.KDFT_KCONV_KLEAD_UNFOLD_TARGET if F.kdft_kbox_refusal(kg, ns) == "" else None
        ),
    )
    monkeypatch.setattr(
        F, "rocm_kbox_wparent_target",
        lambda _m, kg, ns, wa=1, wb=1: (
            F.KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET
            if F.kdft_kbox_wparent_refusal(kg, ns, wa, wb) == ""
            else None
        ),
    )
    monkeypatch.setattr(GFK, "sigma_kconv_scratch", lambda **_kw: 0)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda _m=None, _ctx=None: 4.0e9)

    for deck, bud in ((deck_small, 4.0e9), (deck_big, 0.5e9)):
        _plat_a, _u_a, sizes_ana, fw_ana, st_ana, cuts_ana, scr_ana = SI._sigma_platform_spec(
            deck, P=4, static=False, platform="ROCM",
        )
        n_par, nq, ns = deck.n_parent, deck.nq, deck.ns
        px, py = 2, 2
        mu_loc = deck.nmu // px
        nu_loc = deck.nmu // py
        face_shape = (n_par, deck.nb, deck.nmu, ns)
        k_plan = SimpleNamespace(
            kgrid=deck.kgrid, n_parent=n_par, parent_full_rows=n_par,
            has_trs=deck.trs, rsrc=None,
        )
        q_wedge = SimpleNamespace(nq=nq, rsrc=None)
        g_src = np.broadcast_to(
            np.arange(mu_loc * ns, dtype=np.int32)[None, None, :], (1, px, mu_loc * ns)
        ).reshape(1, -1)
        w_src = np.broadcast_to(
            np.arange(mu_loc, dtype=np.int32)[None, None, :], (1, px, mu_loc)
        ).reshape(1, -1)
        g_tbl = SimpleNamespace(lsrc=g_src, rsrc=g_src)
        w_tbl = SimpleNamespace(lsrc=w_src, rsrc=w_src)
        monkeypatch.setattr(
            PTK, "_sigma_table_setup",
            lambda *_a, _s=sizes_ana, _kg=deck.kgrid, _lr=mu_loc, _lc=nu_loc, _gt=g_tbl, _wt=w_tbl, **_kw: (
                _kg, dict(_s), _gt, _wt, "xla", _lr, _lc,
            ),
        )
        plan_ana = PTK.choose_sigma_subtile_plan(
            sizes=sizes_ana, platform="ROCM",
            fused_w=fw_ana, stores_rows_in_kernel=st_ana,
            scratch_for=scr_ana, cuts_fn=cuts_ana,
            n_br=1, static=False, is_tangential_synth=True,
            budget_bytes=bud, analytical=True,
        )
        plan_rt = PTK.choose_sigma_subtile_plan(
            k_unfold_plan=k_plan, q_wedge=q_wedge,
            face_shape=face_shape, face_band_extent=deck.nb_qp,
            mesh_xy=rocm_mesh, kgrid=deck.kgrid,
            n_br=1, static=False, is_tangential_synth=True,
            budget_bytes=bud, analytical=False,
        )
        if plan_ana is None:
            assert plan_rt is None
        else:
            assert plan_rt is not None
            assert (plan_rt.n_row_slabs, plan_rt.n_col_slabs) == plan_ana["subtile_2d"]
            assert plan_rt.R == plan_ana["R"]
            assert abs(plan_rt.S_rows - plan_ana["s_mu"]) <= plan_rt.R
            assert plan_rt.S_cols == plan_ana["s_nu"]

    # Verify ppm_tau_kernel passes live_in=None for both mathdx and ROCm kbox_wparent.
    src_kernel = inspect.getsource(PTK._sigma_subtile_kernel)
    assert "fused_w_capable = has_fused_w_parent(mesh_xy, kgrid, ns, backend=backend)" in src_kernel
    assert "live_in=(None if (fused_w_capable and use_fused_w) else rows_live)" in src_kernel


# ---------------------------------------------------------------------------
# 3. ROI #1: Mode-6 Route-G ROCm gating + direct q_static slicing in fft.py
# ---------------------------------------------------------------------------


def test_w40_kconv_plane_capability_queries(monkeypatch):
    """Mode-6/Mode-1 equal_windows capability queries return True on CUDA mathdx and
    on eligible ROCm kdft grids (including 8^3 ns=2 via LRX_EQ_WIN=1), False on CPU/refused
    grids; in-kernel q_sel stays CUDA mathdx only."""
    import distrib_la
    from ffi import fft as F

    mesh = SimpleNamespace()
    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "mathdx")
    assert F.kconv_plane_supports_in_kernel_qsel(mesh, (4, 4, 4)) is True
    assert F.kconv_plane_supports_equal_windows(mesh, (4, 4, 4), ns=2) is True
    assert F.kconv_parent_supports_equal_windows(mesh, (4, 4, 4), ns=2) is True

    # ROCm mock mesh (kconv_backend == "xla", mesh_platform == "ROCM"): LRX_EQ_WIN=1 unblocks 4^3..8^3 ns=2.
    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "xla")
    monkeypatch.setattr(F, "_KDFT_DOWN", [])
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "ROCM")
    assert F.kconv_plane_supports_in_kernel_qsel(mesh, (4, 4, 4)) is False
    assert F.kconv_plane_supports_equal_windows(mesh, (4, 4, 4), ns=2) is True
    assert F.kconv_plane_supports_equal_windows(mesh, (8, 8, 8), ns=2) is True
    assert F.kconv_parent_supports_equal_windows(mesh, (8, 8, 8), ns=2) is True
    # Wave-46 2-bank streaming unlocks (8,8,8) ns=2 for both equal_windows=False/True;
    # the 1-bank equal_windows=True ns=1 boundary is at (12,12,16) (rs=2449: 78 KiB vs 39 KiB).
    assert F.kdft_plane_refusal((8, 8, 8), 2, equal_windows=False) == ""
    assert F.kdft_plane_refusal((8, 8, 8), 2, equal_windows=True) == ""
    assert F.kdft_plane_refusal((12, 12, 16), 1, equal_windows=False) != ""
    assert F.kdft_plane_refusal((12, 12, 16), 1, equal_windows=True) == ""
    assert F.kconv_plane_supports_equal_windows(mesh, (12, 12, 16), ns=4) is False

    # CPU/FFTW: equal_windows native support is False.
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CPU")
    for backend in ("xla", "fftw"):
        monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None, _b=backend: _b)
        assert F.kconv_plane_supports_in_kernel_qsel(mesh, (4, 4, 4)) is False
        assert F.kconv_plane_supports_equal_windows(mesh, (4, 4, 4), ns=2) is False
        assert F.kconv_parent_supports_equal_windows(mesh, (4, 4, 4), ns=2) is False


def test_w40_route_g_rocm_gates_equal_windows_and_qsel_keeps_nlr1(monkeypatch):
    """On ROCm, route_g._prepare_route_g_planes_spec enables native Mode-6 LRX_EQ_WIN=1
    (equal_windows=True) when eligible while keeping q_sel=None (post-slice) and preserving
    spec['n_lr']=1; when Mode-6 equal_windows is ineligible, equal_windows falls back to False."""
    from common import fft_helpers, fourier_plan
    from ffi import fft as F
    from isdf import route_g
    from runtime.padding import padded_axis

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", id=0)
    mesh = SimpleNamespace(
        shape={"x": 1, "y": 1},
        axis_names=("x", "y"),
        devices=np.array([[fake_dev]]),
    )
    calls: list[dict] = []

    def _fake_make_kplane(*args, **kwargs):
        calls.append(dict(kwargs))
        return lambda d, bl: d

    monkeypatch.setattr(fft_helpers, "make_fused_conv_kplane", _fake_make_kplane)
    monkeypatch.setattr(fourier_plan, "LocalFourierPlan", lambda *a, **k: SimpleNamespace(shape=a))

    common_kwargs = dict(
        mesh=mesh, kgrid=(2, 2, 2), fft_grid=(4, 4, 4), ns=1, b=2,
        q_sel=np.array([0, 3, 5], dtype=np.int32),
        q_axis=padded_axis(3, 1, name="q"),
        q_neg=None,
        qvec_frac=np.zeros((3, 3), dtype=np.float64),
        n_col=16, n_s=1,
        plane_from_col=np.arange(16, dtype=np.int32),
        n_pg=2, axis=0, n_src=1, vertices=(0,),
        equal_windows=True,
    )

    # ROCm eligible (kconv_backend == "xla", native Mode 6 LRX_EQ_WIN=1) -> equal_windows=True, q_sel=None.
    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "xla")
    monkeypatch.setattr(F, "rocm_plane_target", lambda _m, _kg, _ns, *, close_conj=False, equal_windows=False: F.KDFT_KCONV_PLANE_TARGET)
    calls.clear()
    spec_rocm = route_g._prepare_route_g_planes_spec(**common_kwargs)
    assert len(calls) == 1
    assert calls[0]["equal_windows"] is True
    assert calls[0]["q_sel"] is None
    assert spec_rocm["equal_windows"] is True
    assert spec_rocm["kplane_equal_windows"] is True
    assert spec_rocm["in_kernel_qsel"] is None
    assert spec_rocm["n_lr"] == 1

    # ROCm ineligible (rocm_plane_target returns None) -> equal_windows=False, q_sel=None; n_lr stays 1.
    monkeypatch.setattr(F, "rocm_plane_target", lambda _m, _kg, _ns, *, close_conj=False, equal_windows=False: None)
    calls.clear()
    spec_rocm_noeq = route_g._prepare_route_g_planes_spec(**common_kwargs)
    assert len(calls) == 1
    assert calls[0]["equal_windows"] is False
    assert calls[0]["q_sel"] is None
    assert spec_rocm_noeq["equal_windows"] is True
    assert spec_rocm_noeq["kplane_equal_windows"] is False
    assert spec_rocm_noeq["in_kernel_qsel"] is None
    assert spec_rocm_noeq["n_lr"] == 1

    # CUDA (kconv_backend == "mathdx") -> equal_windows=True, q_sel passed to kplane.
    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "mathdx")
    calls.clear()
    spec_cuda = route_g._prepare_route_g_planes_spec(**common_kwargs)
    assert len(calls) == 1
    assert calls[0]["equal_windows"] is True
    assert np.array_equal(calls[0]["q_sel"], np.array([0, 3, 5], dtype=np.int32))
    assert spec_cuda["kplane_equal_windows"] is True
    assert spec_cuda["in_kernel_qsel"] is not None
    assert spec_cuda["spec_key"] != spec_rocm["spec_key"]

    # _build_route_g_planes_local duplicates along axis 3 only when equal_windows and not kplane_equal_windows.
    src_local = inspect.getsource(route_g._build_route_g_planes_local)
    assert "jnp.concatenate((d, d), axis=3)" in src_local
    assert "if (equal_windows and not kplane_equal_windows) else d" in src_local
    assert "if in_kernel_qsel is None:" in src_local


def test_w40_make_fused_conv_kplane_rocm_direct_qsel_stays_native(monkeypatch):
    """Direct make_fused_conv_kplane(..., q_sel=...) callers on ROCm stay on native
    lorrax_kdft_kconv_plane[_conj] and slice axis 0 to len(q_sel)."""
    import jax
    import jax.numpy as jnp
    from ffi import fft as F

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", process_index=0, local_hardware_id=0, id=0)
    rocm_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))

    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "xla")
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake-rocm-cache")
    monkeypatch.setattr(
        F, "rocm_plane_target",
        lambda _m, _kg, _ns, *, close_conj=False, equal_windows=False: (
            F.KDFT_KCONV_PLANE_CONJ_TARGET if close_conj else F.KDFT_KCONV_PLANE_TARGET
        ),
    )

    ffi_calls: list[tuple[str, tuple[int, ...], dict]] = []

    def _fake_ffi_call(target_name, out_type):
        def _invoke(*args, **attrs):
            shape = tuple(int(v) for v in out_type.shape)
            ffi_calls.append((target_name, shape, dict(attrs)))
            total = int(np.prod(shape))
            return np.arange(total, dtype=np.complex128).reshape(shape)
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", _fake_ffi_call)
    monkeypatch.setattr(jnp, "asarray", lambda x, dtype=None: np.asarray(x, dtype=dtype))
    monkeypatch.setattr(jnp, "take", lambda a, idx, axis=0: np.take(a, idx, axis=axis))

    D = SimpleNamespace(ndim=6, dtype=jnp.complex128, shape=(8, 2, 1, 6, 1, 4))  # nk=8, G=2, ns=1, 2c=6 -> c=3, P=4
    F_bl = SimpleNamespace(ndim=3, dtype=jnp.complex128, shape=(8, 2, 4))

    # Case 1: q_sel=None, close_conj=False -> full (8, 3, 8) output via native target.
    fn_full = F.make_fused_conv_kplane(
        rocm_mesh, (2, 2, 2), 1,
        perm_l=[0], phase_l=[1.0], perm_r=[0], phase_r=[1.0],
        equal_windows=False, close_conj=False, q_sel=None,
    )
    out_full = fn_full(D, F_bl)
    assert out_full.shape == (8, 3, 8)
    assert ffi_calls[-1][0] == F.KDFT_KCONV_PLANE_TARGET
    assert ffi_calls[-1][1] == (8, 3, 8)

    # Case 2: q_sel=[1, 4, 7], close_conj=True -> native conj target with (8, 3, 8) FFI out,
    # sliced along axis 0 to (3, 3, 8) matching out_full[[1, 4, 7]].
    q_sel = np.array([1, 4, 7], dtype=np.int32)
    fn_q = F.make_fused_conv_kplane(
        rocm_mesh, (2, 2, 2), 1,
        perm_l=[0], phase_l=[1.0], perm_r=[0], phase_r=[1.0],
        equal_windows=False, close_conj=True, q_sel=q_sel,
    )
    out_q = fn_q(D, F_bl)
    assert out_q.shape == (3, 3, 8)
    assert ffi_calls[-1][0] == F.KDFT_KCONV_PLANE_CONJ_TARGET
    assert ffi_calls[-1][1] == (8, 3, 8)
    assert ffi_calls[-1][2].get("conj_close") == np.int64(1)
    assert np.array_equal(out_q, out_full[q_sel])


# ---------------------------------------------------------------------------
# 4. P1 #7 + ROI #3: RTC_IMAGE_EXTS, _require_target, /mnt/bb, probe & prewarm
# ---------------------------------------------------------------------------


def test_w40_rtc_image_exts_hsaco_in_summary_and_seed_cache(tmp_path, monkeypatch):
    """RTC_IMAGE_EXTS includes both .cubin and .hsaco; seed_cubin_cache and
    _cubin_cache_summary handle both extensions cleanly."""
    import jax
    from ffi import fft as F

    assert F.RTC_IMAGE_EXTS == (".cubin", ".hsaco")

    store = tmp_path / "store"
    cache = tmp_path / "cache"
    store.mkdir()
    (store / "a.hsaco").write_bytes(b"hsaco-a")
    (store / "b.hsaco").write_bytes(b"hsaco-bb")
    (store / "c.cubin").write_bytes(b"cubin-ccc")
    (store / "ignore.txt").write_bytes(b"ignored")

    monkeypatch.setattr(jax, "process_count", lambda: 1)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: str(cache))
    monkeypatch.setattr(F, "CUBIN_STORE", tmp_path / "empty_store")

    F.seed_cubin_cache.cache_clear()
    try:
        linked = F.seed_cubin_cache(str(store), str(cache))
        assert linked == 3
        assert (cache / "a.hsaco").is_symlink()
        assert (cache / "b.hsaco").is_symlink()
        assert (cache / "c.cubin").is_symlink()
        assert not (cache / "ignore.txt").exists()

        summary = F._cubin_cache_summary()
        assert "3 images" in summary
        assert str(cache) in summary
    finally:
        F.seed_cubin_cache.cache_clear()


def test_w40_require_target_uses_leg_build_script_and_so_name(monkeypatch):
    """_require_target uses LEGS[platform].so_name and LEGS[platform].build_script
    instead of hardcoding build_ffi_cuda.sh on ROCm/CPU."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    monkeypatch.setattr(ffi_loader, "probe_target", lambda _t, _p: (False, "symbol missing"))

    with pytest.raises(RuntimeError) as exc_rocm:
        F._require_target("lorrax_kdft_kconv_plane", "ROCM")
    msg_rocm = str(exc_rocm.value)
    assert "liblorrax_ffi_rocm.so" in msg_rocm
    assert "config/frontier/build_ffi_rocm.sh" in msg_rocm
    assert "build_ffi_cuda.sh" not in msg_rocm

    with pytest.raises(RuntimeError) as exc_cuda:
        F._require_target("lorrax_mathdx_kconv_plane", "CUDA")
    msg_cuda = str(exc_cuda.value)
    assert "liblorrax_ffi.so" in msg_cuda
    assert "config/perlmutter/build_ffi_cuda.sh" in msg_cuda

    with pytest.raises(RuntimeError) as exc_cpu:
        F._require_target("lorrax_fftw_plan", "cpu")
    msg_cpu = str(exc_cpu.value)
    assert "liblorrax_ffi_host.so" in msg_cpu
    assert "build_ffi_host.sh" in msg_cpu
    assert "build_ffi_cuda.sh" not in msg_cpu


def test_w40_frontier_nvme_bb_cache_dir_and_node_local_detection(tmp_path, monkeypatch):
    """_is_node_local_path, _cubin_cache_locality, and cubin_cache_dir recognize
    Frontier node-local NVMe ($BBPATH, $SLURM_TMPDIR, /mnt/bb/$USER)."""
    import jax
    from ffi import fft as F
    from file_io import _rank_local_scratch as rls

    bb_dir = tmp_path / "bb_nvme"
    bb_dir.mkdir()
    st_dir = tmp_path / "slurm_tmp"
    st_dir.mkdir()

    # /mnt/bb/... is always recognized as node-local.
    assert F._is_node_local_path("/mnt/bb/alice/lorrax/kconv_mathdx/images") is True

    monkeypatch.setenv("BBPATH", str(bb_dir))
    assert F._is_node_local_path(str(bb_dir / "lorrax" / "images")) is True

    monkeypatch.delenv("BBPATH", raising=False)
    monkeypatch.setenv("SLURM_TMPDIR", str(st_dir))
    assert F._is_node_local_path(str(st_dir / "lorrax" / "images")) is True

    # _cubin_cache_locality falls back to _is_node_local_path when fstype_of_path is empty.
    monkeypatch.setattr(jax, "process_count", lambda: 16)
    monkeypatch.setattr(jax, "process_index", lambda: 8)
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "8")
    monkeypatch.setattr(rls, "fstype_of_path", lambda _p: "")
    is_shared, eff_rank, eff_world, host_tag = F._cubin_cache_locality("/mnt/bb/alice/images")
    assert is_shared is False
    assert eff_rank == 0
    assert eff_world == 8
    assert host_tag.startswith("|")

    # cubin_cache_dir() falls back to BBPATH when LORRAX_CACHE_ROOT/SCRATCH/XDG are unset.
    monkeypatch.setattr(rls, "fstype_of_path", lambda p: "tmpfs" if "tmpfs" in str(p) else "xfs")
    for key in ("LORRAX_CACHE_ROOT", "SCRATCH", "XDG_CACHE_HOME", "LORRAX_PREFIX", "SLURM_TMPDIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BBPATH", str(bb_dir))
    assert F.cubin_cache_dir() == str(bb_dir / "lorrax" / "kconv_mathdx" / "images")

    # Explicit LORRAX_CACHE_ROOT still takes precedence over BBPATH.
    explicit = tmp_path / "explicit_cache"
    monkeypatch.setenv("LORRAX_CACHE_ROOT", str(explicit))
    assert F.cubin_cache_dir() == str(explicit / "kconv_mathdx" / "images")

    # /mnt/bb/$USER wins over tmpfs SLURM_TMPDIR (P2-4).
    tmpfs_dir = tmp_path / "tmpfs_slurm"
    tmpfs_dir.mkdir()
    monkeypatch.delenv("LORRAX_CACHE_ROOT", raising=False)
    monkeypatch.delenv("BBPATH", raising=False)
    monkeypatch.setenv("SLURM_TMPDIR", str(tmpfs_dir))
    monkeypatch.setenv("USER", "frontier_user")
    real_isdir = os.path.isdir
    real_access = os.access
    monkeypatch.setattr(os.path, "isdir", lambda p: True if str(p) == "/mnt/bb/frontier_user" else real_isdir(p))
    monkeypatch.setattr(os, "access", lambda p, m: True if str(p) == "/mnt/bb/frontier_user" else real_access(p, m))
    assert F._frontier_nvme_cache_base() == Path("/mnt/bb/frontier_user/lorrax/kconv_mathdx")


def test_w40_probe_kdft_per_node_stamp_and_kv_lockstep_hsaco_build(tmp_path, monkeypatch):
    """_probe_kdft writes readiness stamps on eff_rank == 0 (per-node leader for
    node-local cache; global rank 0 for shared cache) and coordinates cold .hsaco
    build over KV while keeping .lower().compile() lockstep across all ranks."""
    import jax
    import jax.numpy as jnp
    from ffi import fft as F
    from ffi.common import broadcast

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", process_index=0, local_hardware_id=0, id=0)
    mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    cache_dir = str(tmp_path / "rocm_cache")

    monkeypatch.setattr(F, "_local_mesh_dev", lambda _m: fake_dev)
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: cache_dir)
    monkeypatch.setattr(F, "_kdft_ready_stamp_payload", lambda _d: {"schema": 1})
    monkeypatch.setattr(F, "_has_valid_kconv_ready_stamp", lambda _d, _p: False)
    monkeypatch.setattr(jax, "default_device", lambda _d: _NoOpCtx())
    monkeypatch.setattr(jnp, "asarray", lambda x, dtype=None: np.asarray(x, dtype=dtype))
    monkeypatch.setattr(
        broadcast, "reduce_bytes_to_all",
        lambda arr, **_kw: np.asarray([1], dtype=np.uint8),
    )

    # (a) Node-local cache on Node 1 (global rank 8, local rank 0 -> eff_rank=0): writes stamp!
    stamps_written: list[str] = []
    monkeypatch.setattr(F, "_write_kconv_ready_stamp", lambda d, _p: stamps_written.append(d))
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: None)
    monkeypatch.setattr(F, "_probe_kdft_jit", lambda x, _d: np.asarray([[1.0], [1.0]], dtype=np.complex128))
    monkeypatch.setattr(jax, "process_count", lambda: 16)
    monkeypatch.setattr(jax, "process_index", lambda: 8)
    monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (False, 0, 8, "|frontier02"))
    F._probe_kdft(mesh)
    assert stamps_written == [cache_dir]

    # (b) Node-local cache follower (eff_rank=1): does NOT write stamp.
    stamps_written.clear()
    monkeypatch.setattr(jax, "process_index", lambda: 9)
    monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (False, 1, 8, "|frontier02"))
    F._probe_kdft(mesh)
    assert stamps_written == []

    # (c) Shared cache rank 8 (eff_rank=8): does NOT write stamp.
    stamps_written.clear()
    monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (True, 8, 16, ""))
    F._probe_kdft(mesh)
    assert stamps_written == []

    # (d) P > 1 KV-coordinated lockstep .lower().compile():
    #     eff_rank==0: lower -> compile -> exec -> kv_set
    #     eff_rank==1: lower -> compile -> wait_for_key -> exec
    events: list[tuple] = []

    class _FakeCompiled:
        def __call__(self, _x):
            events.append(("exec",))
            return np.asarray([[1.0], [1.0]], dtype=np.complex128)

    class _FakeLowered:
        def compile(self):
            events.append(("compile",))
            return _FakeCompiled()

    class _FakeLowerableJit:
        def lower(self, _x, _cdir):
            events.append(("lower",))
            return _FakeLowered()

    class _FakeKV:
        def key_value_set_bytes(self, key: str, val: bytes):
            events.append(("kv_set", key, val))

    monkeypatch.setattr(F, "_probe_kdft_jit", _FakeLowerableJit())
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: _FakeKV())
    monkeypatch.setattr(
        broadcast, "wait_for_key",
        lambda _c, key, _t, **_kw: events.append(("kv_wait", key)) or b"1",
    )

    events.clear()
    monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (False, 0, 8, "|frontier02"))
    F._probe_kdft(mesh)
    assert [e[0] for e in events] == ["lower", "compile", "exec", "kv_set"]
    leader_key = events[-1][1]
    assert leader_key.startswith("lorrax/kconv/kdft_probe_hsaco/v1/")
    assert "|frontier02/ready" in leader_key

    events.clear()
    monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (False, 1, 8, "|frontier02"))
    F._probe_kdft(mesh)
    assert [e[0] for e in events] == ["lower", "compile", "kv_wait", "exec"]
    assert "|frontier02/ready" in events[2][1]


def test_w40_require_kconv_rocm_defer_probe_and_ensure_probed(monkeypatch):
    """require_kconv(..., defer_probe=True) defers cold-cache ROCm kdft probing
    until _ensure_kdft_probed runs on the first full-world ROCm kconv plan build."""
    import jax
    from ffi import fft as F
    from ffi import gate as G

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", process_index=0, local_hardware_id=0, id=0)
    rocm_mesh = SimpleNamespace(devices=np.array([[fake_dev]]), size=1)

    saved_deferred = F._KDFT_PROBE_DEFERRED[0]
    saved_down = list(F._KDFT_DOWN)
    try:
        F._KDFT_PROBE_DEFERRED[0] = False
        F._KDFT_DOWN.clear()

        probe_calls: list[int] = []
        monkeypatch.setattr(jax, "process_count", lambda: 1)
        monkeypatch.setattr(jax, "process_index", lambda: 0)
        monkeypatch.setattr(jax, "device_count", lambda: 1)
        from ffi.common import ffi_loader
        monkeypatch.setattr(ffi_loader, "probe_target", lambda _t, _p: (True, ""))
        monkeypatch.setattr(G, "mesh_ffi_platform", lambda _m: "ROCM")
        monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "xla")
        monkeypatch.setattr(F, "_probe_kdft", lambda _m: probe_calls.append(1))

        # Cold cache -> defer_probe=True skips eager probe and sets deferred flag.
        monkeypatch.setattr(F, "has_valid_kdft_ready_stamp", lambda _m: False)
        F.require_kconv(rocm_mesh, announce=False, defer_probe=True)
        assert probe_calls == []
        assert F._KDFT_PROBE_DEFERRED[0] is True

        # First _ensure_kdft_probed runs _probe_kdft once and clears deferred flag.
        F._ensure_kdft_probed(rocm_mesh)
        assert probe_calls == [1]
        assert F._KDFT_PROBE_DEFERRED[0] is False

        # Subsequent call is a no-op.
        F._ensure_kdft_probed(rocm_mesh)
        assert probe_calls == [1]

        # Warm cache (valid stamp) -> defer_probe=True leaves deferred flag False.
        monkeypatch.setattr(F, "has_valid_kdft_ready_stamp", lambda _m: True)
        F.require_kconv(rocm_mesh, announce=False, defer_probe=True)
        assert F._KDFT_PROBE_DEFERRED[0] is False
        assert probe_calls == [1]
    finally:
        F._KDFT_PROBE_DEFERRED[0] = saved_deferred
        F._KDFT_DOWN[:] = saved_down


def test_w40_kbox_prebuild_kv_coordination_and_rocm_prewarm_gw_kgrid(monkeypatch):
    """_kbox_prebuild coordinates .hsaco compilation over KV at P > 1, and
    prewarm_gw_kgrid partitions real ROCm lrx_kbox_rspace_prebuild targets across
    leader ranks on background threads without touching CUDA prewarm paths."""
    import jax
    from ffi import fft as F
    from ffi import gate as G
    from ffi.common import broadcast, ffi_loader

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", process_index=0, local_hardware_id=0, id=0)
    rocm_mesh = SimpleNamespace(devices=np.array([[fake_dev]]), size=4)
    rocm_submesh = SimpleNamespace(devices=np.array([[fake_dev]]), size=1)

    # Part A: _kbox_prebuild KV coordination on P > 1.
    events: list[tuple] = []

    def _fake_prebuild(dev, mode, nx, ny, nz, ns, nsr, var, live, cdir_b, why, why_len):
        events.append(("prebuild", dev, mode, (nx, ny, nz), ns, nsr, var, live))
        return 0

    class _FakeKV:
        def key_value_set_bytes(self, key: str, val: bytes):
            events.append(("kv_set", key))

    fake_lib = SimpleNamespace(lrx_kbox_rspace_prebuild=_fake_prebuild)
    monkeypatch.setattr(ffi_loader, "get_lib", lambda _p: fake_lib)
    monkeypatch.setattr(ffi_loader, "loaded_lib", lambda _p: fake_lib)
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake-rocm-cache")
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: _FakeKV())
    monkeypatch.setattr(
        broadcast, "wait_for_key",
        lambda _c, key, _t, **_kw: events.append(("kv_wait", key)) or b"1",
    )
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "device_count", lambda: 4)
    monkeypatch.setattr(jax, "process_index", lambda: 0)

    saved_prebuilt = set(F._KBOX_PREBUILT)
    try:
        F._KBOX_PREBUILT.clear()
        monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (True, 0, 4, ""))
        F._kbox_prebuild(rocm_mesh, 11, (4, 4, 4), 2, 2, 5, False)
        assert [e[0] for e in events] == ["prebuild", "kv_set"]
        key_leader = events[1][1]
        assert key_leader.startswith("lorrax/ffi/kbox_prebuild/")

        events.clear()
        F._KBOX_PREBUILT.clear()
        monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (True, 1, 4, ""))
        F._kbox_prebuild(rocm_mesh, 11, (4, 4, 4), 2, 2, 5, False)
        assert [e[0] for e in events] == ["kv_wait", "prebuild"]
        assert events[0][1] == key_leader

        # Sub-mesh (mesh.size < jax.device_count()) must NOT wait on KV (P1-2).
        events.clear()
        F._KBOX_PREBUILT.clear()
        monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d: (True, 1, 4, ""))
        F._kbox_prebuild(rocm_submesh, 11, (4, 4, 4), 2, 2, 5, False)
        assert [e[0] for e in events] == ["prebuild"]
    finally:
        F._KBOX_PREBUILT.clear()
        F._KBOX_PREBUILT.update(saved_prebuilt)

    # Part B: prewarm_gw_kgrid on ROCm at P=4 partitions real Mode 9/11 targets across leaders.
    monkeypatch.setattr(F, "_KDFT_DOWN", [])
    monkeypatch.setattr(G, "mesh_ffi_platform", lambda _m: "ROCM")
    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "xla")
    monkeypatch.setattr(ffi_loader, "probe_target", lambda _t, _p: (True, ""))
    monkeypatch.setattr(F, "_prewarm_mathdx", lambda *a, **k: (_ for _ in ()).throw(AssertionError("CUDA prewarm called on ROCm")))
    monkeypatch.setattr(F, "prewarm_fourier_pair", lambda *a, **k: (_ for _ in ()).throw(AssertionError("CUDA fourier_pair called on ROCm")))

    targets = F._rocm_gw_kbox_targets((4, 4, 4), 2, minimax=True, tangential=True, include_m7=True)
    assert targets == [
        (11, 4, 4, 4, 2, 2, 5, 0),
        (11, 4, 4, 4, 2, 2, 9, 0),
        (11, 4, 4, 4, 2, 2, 1, 0),
        (9, 4, 4, 4, 1, 1, 0, 0),
    ]

    reg_calls: list[dict] = []
    monkeypatch.setattr(
        F, "_register_prewarm_coordination",
        lambda scope, leaders, **kw: reg_calls.append({"scope": scope, "leaders": leaders, **kw}),
    )

    built_by_rank: dict[int, list[tuple]] = {0: [], 1: []}
    lock = threading.Lock()
    with F._PREWARM_COORD_LOCK:
        saved_kgrids = set(F._PREWARM_KGRIDS)
    try:
        for rank in (0, 1):
            def _rec(dev, mode, nx, ny, nz, ns, nsr, var, live, cdir_b, why, why_len, _r=rank):
                with lock:
                    built_by_rank[_r].append((mode, nx, ny, nz, ns, nsr, var, live))
                return 0

            monkeypatch.setattr(ffi_loader, "loaded_lib", lambda _p, _fn=_rec: SimpleNamespace(lrx_kbox_rspace_prebuild=_fn))
            monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d, _r=rank: (True, _r, 4, ""))
            F.prewarm_gw_kgrid(
                rocm_mesh, (4, 4, 4), 2,
                pair_variant=0,
                minimax=True, tangential=True, include_m7=True,
                plane_spec=(16, 16, 4),  # must NOT leak into CUDA plane prewarm!
            )
            F._drain_rtc_prewarm("ROCM")
    finally:
        with F._PREWARM_COORD_LOCK:
            F._PREWARM_KGRIDS.clear()
            F._PREWARM_KGRIDS.update(saved_kgrids)

    assert built_by_rank[0] == [targets[0]]
    assert built_by_rank[1] == [targets[1]]
    assert len(reg_calls) == 2
    assert all(r["platform"] == "ROCM" and r["leaders"] == (0, 1, 2, 3) for r in reg_calls)


def test_w40_new_exports_in_fft_all():
    """All new Wave 40 helper symbols are exported in src/ffi/fft.py::__all__."""
    src = (_REPO / "src" / "ffi" / "fft.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    all_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__all__":
                    assert isinstance(node.value, (ast.List, ast.Tuple))
                    for elt in node.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            all_names.add(elt.value)
    for sym in (
        "RTC_IMAGE_EXTS",
        "kconv_plane_supports_in_kernel_qsel",
        "kconv_plane_supports_equal_windows",
        "kdft_kbox_m7_scratch_bytes",
        "kdft_kbox_wparent_scratch_bytes",
        "has_fused_w_parent",
        "has_valid_kdft_ready_stamp",
    ):
        assert sym in all_names, f"{sym} missing from ffi.fft.__all__"


def test_w40_kdft_kbox_wparent_refusal_and_scratch_bytes(monkeypatch):
    """kdft_kbox_wparent_refusal and kdft_kbox_wparent_scratch_bytes mirror
    kbox_unfold_ffi.cc::plan_wparent / KleadUnfoldWParent byte-for-byte."""
    from ffi import fft as F

    monkeypatch.delenv("LORRAX_KDFT_KBOX_ARM", raising=False)
    cap = 1 << 30

    # Single-arm grids: arm == "single", refusal == "", scratch == 0.
    for kg, ns, wa, wb in [((4, 4, 4), 1, 1, 1), ((2, 2, 2), 2, 2, 2)]:
        arm, single_fits, _col, _split, *_ = F._kdft_kbox_wparent_plan(kg, ns, wa, wb)
        assert single_fits is True
        assert arm == "single"
        assert F.kdft_kbox_wparent_refusal(kg, ns, wa, wb) == ""
        assert F.kdft_kbox_wparent_scratch_bytes(kg, ns, 256, wa, wb) == 0

    # Split/col arms: scalar col (12^3 ns=2), scalar split (20^3 ns=1, 20^3 ns=2),
    # and Lorentz split (8^3 ns=2 wa=wb=3 -> col_fits=False even when col fits LDS).
    cases = [
        ((12, 12, 12), 2, 1, 1, "col"),
        ((20, 20, 20), 1, 1, 1, "split"),
        ((20, 20, 20), 2, 1, 1, "split"),
        ((8, 8, 8), 2, 3, 3, "split"),
    ]
    for kg, ns, wa, wb, want_arm in cases:
        arm, single_fits, col_fits, split_fits, *_ = F._kdft_kbox_wparent_plan(kg, ns, wa, wb)
        assert single_fits is False
        assert split_fits is True
        assert (col_fits if want_arm == "col" else not col_fits)
        assert arm == want_arm
        assert F.kdft_kbox_wparent_refusal(kg, ns, wa, wb) == ""

        nk = int(np.prod(kg))
        per_pair = nk * (ns * ns + wa * wb) * 16
        assert F.kdft_kbox_wparent_scratch_bytes(kg, ns, 11, wa, wb) == 11 * per_pair
        big_pairs = 500_000
        want_chunk = min(big_pairs, max(1, cap // per_pair))
        got_capped = F.kdft_kbox_wparent_scratch_bytes(kg, ns, big_pairs, wa, wb)
        assert got_capped == want_chunk * per_pair
        assert 0 < got_capped <= cap

    # LORRAX_KDFT_KBOX_ARM overrides: force split on single-arm grid; col skips Lorentz.
    monkeypatch.setenv("LORRAX_KDFT_KBOX_ARM", "split")
    assert F.kdft_kbox_wparent_scratch_bytes((4, 4, 4), 1, 7, 1, 1) == 7 * 64 * 2 * 16
    monkeypatch.setenv("LORRAX_KDFT_KBOX_ARM", "col")
    assert F._kdft_kbox_wparent_plan((4, 4, 4), 1, 1, 1)[0] == "col"
    assert F._kdft_kbox_wparent_plan((4, 4, 4), 2, 2, 2)[0] == "split"
    monkeypatch.delenv("LORRAX_KDFT_KBOX_ARM", raising=False)

    # Refusals & zero scratch: LDS overflow (G-side & W-side), 40^3 ns=4, invalid operands/axis.
    assert "GATE kdft-kbox-residency" in F.kdft_kbox_wparent_refusal((20, 20, 20), 4, 1, 1)
    assert "GATE kdft-kbox-residency" in F.kdft_kbox_wparent_refusal((16, 16, 16), 1, 4, 4)
    assert F.kdft_kbox_wparent_refusal((40, 40, 40), 4, 1, 1) != ""
    assert F._kdft_kbox_wparent_plan((40, 40, 40), 4, 1, 1)[0] is None
    assert "GATE kdft-kbox-operands" in F.kdft_kbox_wparent_refusal((4, 4, 4), 3, 1, 1)
    assert "GATE kdft-kbox-operands" in F.kdft_kbox_wparent_refusal((4, 4, 4), 2, 5, 1)
    assert "GATE kdft-axis" in F.kdft_kbox_wparent_refusal((41, 1, 1), 1, 1, 1)
    assert F.kdft_kbox_wparent_scratch_bytes((40, 40, 40), 4, 100, 1, 1) == 0
    assert F.kdft_kbox_wparent_scratch_bytes((20, 20, 20), 4, 100, 1, 1) == 0
    assert F.kdft_kbox_wparent_scratch_bytes((12, 12, 12), 2, 0, 1, 1) == 0


def test_w40_rocm_make_kconv_klead_unfold_multibranch_single_ffi_call(monkeypatch):
    """On ROCm kbox & kbox_wparent, make_kconv_klead_unfold dispatches multi-branch
    B=2 G (ndim==6) in a single rank-4 -> rank-6 FFI call while keeping rank-3 -> rank-5
    single-branch calls unchanged."""
    import jax
    import jax.numpy as jnp
    from ffi import fft as F
    from symmetry_maps import UnfoldLoadTables

    fake_dev = SimpleNamespace(platform="gpu", device_kind="AMD MI250X", process_index=0, local_hardware_id=0, id=0)
    rocm_mesh = SimpleNamespace(
        shape={"x": 1, "y": 1},
        axis_names=("x", "y"),
        size=1,
        devices=np.array([[fake_dev]]),
    )
    kg = (2, 2, 2)
    nk, n_par, n_wp, mx, my, ns = 8, 3, 2, 4, 5, 2
    store_rows = [0, 3, 5]
    n_out = len(store_rows)

    def _tbl(n_p, n_s):
        return UnfoldLoadTables(
            row=np.zeros((nk,), np.int32),
            trs=np.zeros((nk,), np.int32),
            lsrc=np.zeros((nk, mx * n_s), np.int32),
            rsrc=np.zeros((nk, my * n_s), np.int32),
            mph=np.ones((nk, mx * n_s), np.complex128),
            nph=np.ones((nk, my * n_s), np.complex128),
            spin=np.broadcast_to(np.eye(n_s, dtype=np.complex128), (nk, n_s, n_s)).copy(),
            n_parent=n_p,
            mesh_shape=(1, 1),
            conj_trs=0,
            spin_r=None,
        )

    t_g = _tbl(n_par, ns)
    t_w = _tbl(n_wp, 1)

    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "xla")
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake-rocm-cache")
    monkeypatch.setattr(F, "rocm_kbox_target", lambda _m, _kg, _op, _ns: F.KDFT_KCONV_KLEAD_UNFOLD_TARGET)
    monkeypatch.setattr(F, "rocm_kbox_wparent_target", lambda _m, _kg, _ns, wa=1, wb=1: F.KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET)
    monkeypatch.setattr(F, "make_local_kfft_klead", lambda *a, **k: (lambda x: x))
    monkeypatch.setattr(F, "_cached_sharded", lambda _mesh, build_fn: (lambda *key: build_fn(*key)[0]))
    monkeypatch.setattr(F, "_resolve_load_tables", lambda tbl, _placed: tbl)
    monkeypatch.setattr(F, "_check_complex", lambda *a: None)
    monkeypatch.setattr(jnp, "asarray", lambda x, dtype=None: np.asarray(x, dtype=dtype))

    calls: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def _fake_ffi_call(target, out_type):
        def _invoke(*args, **_attrs):
            out_shape = tuple(int(v) for v in out_type.shape)
            calls.append((target, tuple(args[0].shape), tuple(args[1].shape), out_shape))
            return np.zeros(out_shape, dtype=np.complex128)
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", _fake_ffi_call)

    G2 = np.zeros((2, n_par, mx, ns, my, ns), dtype=np.complex128)
    G1 = np.zeros((n_par, mx, ns, my, ns), dtype=np.complex128)
    V_k = np.zeros((nk, mx, my), dtype=np.complex128)
    W_p = np.zeros((n_wp, mx, my), dtype=np.complex128)

    # 1. Plain kbox (w_tables=None): B=2 -> single rank-4 -> rank-6 FFI call; B=1 -> rank-3 -> rank-5.
    fn_kbox = F.make_kconv_klead_unfold(rocm_mesh, kg, t_g, store_rows=store_rows)
    assert fn_kbox.stores_rows_in_kernel is True
    calls.clear()
    out2 = fn_kbox(G2, G2, V_k)
    assert len(calls) == 1
    assert calls[0] == (
        F.KDFT_KCONV_KLEAD_UNFOLD_TARGET,
        (2, n_par, mx * ns, my * ns),
        (2, n_par, mx * ns, my * ns),
        (2, n_out, ns, mx, ns, my),
    )
    assert out2.shape == (2, n_out, ns, mx, ns, my)

    calls.clear()
    out1 = fn_kbox(G1, G1, V_k)
    assert len(calls) == 1
    assert calls[0] == (
        F.KDFT_KCONV_KLEAD_UNFOLD_TARGET,
        (n_par, mx * ns, my * ns),
        (n_par, mx * ns, my * ns),
        (n_out, ns, mx, ns, my),
    )
    assert out1.shape == (n_out, ns, mx, ns, my)

    # 2. Fused kbox_wparent (w_tables=t_w): B=2 -> single rank-4 -> rank-6 FFI call; B=1 -> rank-3 -> rank-5.
    fn_wp = F.make_kconv_klead_unfold(rocm_mesh, kg, t_g, store_rows=store_rows, w_tables=t_w)
    assert fn_wp.stores_rows_in_kernel is False
    calls.clear()
    out2_wp = fn_wp(G2, G2, W_p, Wt=W_p)
    assert len(calls) == 1
    assert calls[0] == (
        F.KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET,
        (2, n_par, mx * ns, my * ns),
        (2, n_par, mx * ns, my * ns),
        (2, n_out, ns, mx, ns, my),
    )
    assert out2_wp.shape == (2, n_out, ns, mx, ns, my)

    calls.clear()
    out1_wp = fn_wp(G1, G1, W_p, Wt=W_p)
    assert len(calls) == 1
    assert calls[0] == (
        F.KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET,
        (n_par, mx * ns, my * ns),
        (n_par, mx * ns, my * ns),
        (n_out, ns, mx, ns, my),
    )
    assert out1_wp.shape == (n_out, ns, mx, ns, my)


class _NoOpCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False
