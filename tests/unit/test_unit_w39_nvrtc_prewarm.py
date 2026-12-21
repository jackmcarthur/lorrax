"""Wave 39 unit tests: pure-Python NVRTC prewarm deferral, balanced prewarm
partitioning (fourier_pair rank 1 + staged-pair mode 3), Sigma fused-W / kLiveBit=0
parity, and sole-writer compile-pool thread scaling.

Lightweight and pure-Python / zero XLA compile so the suite runs in < 1 s.
"""
from __future__ import annotations

import ast
import inspect
import pathlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Trace-time wait_prewarm deferral + P > 1 factory prewarm guard
# ---------------------------------------------------------------------------


def test_w39_mathdx_common_and_pair_build_attrs_default_wait_prewarm_false(monkeypatch):
    """_mathdx_common() and pair_build_attrs() default wait_prewarm=False so tracing
    never drains PrewarmPool before WFN I/O; opt-in wait_prewarm=True still drains."""
    import jax
    from ffi import fft as F

    assert inspect.signature(F._mathdx_common).parameters["wait_prewarm"].default is False
    assert inspect.signature(F.pair_build_attrs).parameters["wait_prewarm"].default is False

    waits: list[int] = []
    monkeypatch.setattr(F, "wait_prewarm_ready", lambda *a, **k: waits.append(1) or 0)
    monkeypatch.setattr(F, "stage_nvrtc_headers", lambda: "")
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake-cubins")
    monkeypatch.setattr(F, "mathdx_root", lambda: "/tmp/fake-mathdx")
    monkeypatch.setattr(F, "_pkg_version_cached", lambda _name: "25.1.0")
    monkeypatch.setattr(F, "_mathdx_wheel_supported", lambda _w: True)

    # Default trace-time calls MUST NOT invoke wait_prewarm_ready().
    assert F._mathdx_common() == {"mathdx_root": "/tmp/fake-mathdx", "cubin_dir": "/tmp/fake-cubins"}
    assert F.pair_build_attrs() == {"mathdx_root": "/tmp/fake-mathdx", "cubin_dir": "/tmp/fake-cubins"}
    assert waits == []

    # Explicit opt-in wait_prewarm=True drains as requested.
    F._mathdx_common(wait_prewarm=True)
    F.pair_build_attrs(wait_prewarm=True)
    assert len(waits) == 2

    # P > 1 factory guard: once a prewarm scope is pending/done, factories do not
    # re-enqueue all siblings onto every rank.
    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=0, device_kind="NVIDIA A100")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    prewarm_calls: list[tuple] = []
    monkeypatch.setattr(F, "kconv_backend", lambda mesh, kg=None: "mathdx")
    monkeypatch.setattr(F, "pair_resident_refusal", lambda *a, **k: "")
    monkeypatch.setattr(F, "_require_target", lambda *a, **k: None)
    monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: prewarm_calls.append((kind, *ints)))

    with F._PREWARM_COORD_LOCK:
        saved_pending = dict(F._PREWARM_PENDING)
        saved_done = set(F._PREWARM_DONE)
        saved_kgrids = set(F._PREWARM_KGRIDS)
        saved_planes = set(F._PREWARM_PLANES)
    try:
        # P > 1 with active kgrid scope -> factories skip _prewarm_mathdx for THAT kgrid.
        monkeypatch.setattr(jax, "process_count", lambda: 4)
        with F._PREWARM_COORD_LOCK:
            F._PREWARM_PENDING.clear()
            F._PREWARM_DONE.clear()
            F._PREWARM_KGRIDS.clear()
            F._PREWARM_PLANES.clear()
            F._PREWARM_PENDING["lorrax/ffi/prewarm/test_w39"] = ((0, 2, 3), 1)
            F._PREWARM_KGRIDS.add((4, 4, 4))
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True,
        )
        F.make_fused_conv_kplane(
            fake_mesh, (4, 4, 4), 2,
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True,
        )
        assert prewarm_calls == []

        # P > 1 with done scope -> still skipped for (4, 4, 4), but a DIFFERENT
        # kgrid (6, 6, 1) still gets factory prewarm (per-kgrid scoping!).
        with F._PREWARM_COORD_LOCK:
            F._PREWARM_PENDING.clear()
            F._PREWARM_DONE.add("lorrax/ffi/prewarm/test_w39")
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
        )
        assert prewarm_calls == []
        F.make_fused_conv_kparent(
            fake_mesh, (6, 6, 1), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
        )
        assert len(prewarm_calls) == 1

        # P == 1 -> factory prewarm remains active even for (4, 4, 4).
        monkeypatch.setattr(jax, "process_count", lambda: 1)
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
        )
        assert len(prewarm_calls) == 2
    finally:
        with F._PREWARM_COORD_LOCK:
            F._PREWARM_PENDING.clear()
            F._PREWARM_PENDING.update(saved_pending)
            F._PREWARM_DONE.clear()
            F._PREWARM_DONE.update(saved_done)
            F._PREWARM_KGRIDS.clear()
            F._PREWARM_KGRIDS.update(saved_kgrids)
            F._PREWARM_PLANES.clear()
            F._PREWARM_PLANES.update(saved_planes)


# ---------------------------------------------------------------------------
# 2. Balanced prewarm_gw_kgrid + staged-pair mode=3 + fourier_pair leader_rank=1
# ---------------------------------------------------------------------------


def test_w39_prewarm_gw_kgrid_staged_pair_mode3_and_balanced_slots(monkeypatch):
    """On pair_resident_refusal (e.g. Fe 20x20x20), prewarm_gw_kgrid skips doomed
    mode 1/6, emits chi_flags=16|1 for mode=3, and reserves slot 1 for deferred fourier_pair."""
    import jax
    from ffi import fft as F

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=0, device_kind="NVIDIA A100")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    monkeypatch.setattr(F, "kconv_backend", lambda mesh, kg=None: "mathdx")
    monkeypatch.setattr(F, "_optin_smem_bytes", lambda: 163840)
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake-cubins")
    monkeypatch.setattr(F, "stage_nvrtc_headers", lambda: "")

    # Confirm 20x20x20 triggers pair_resident_refusal on A100 164 KiB opt-in SMEM.
    assert F.pair_resident_refusal((20, 20, 20)) != ""

    # 2a. P=4 tangential (minimax=False, fourier_pair=None):
    #     slot 0 -> rank 0: plane
    #     slot 1 -> rank 1: reserved None (deferred _prewarm_zeta_fourier_pair)
    #     slot 2 -> rank 2: run(..., 16|1) [mode=3 + m11f]
    #     slot 3 -> rank 3: run(..., 16|4) [m11q]
    #     slot 4 -> rank 0: run(..., 16|8) [m7_w]
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    seen_leaders: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        F, "_register_prewarm_coordination",
        lambda _scope, leaders, **_kw: seen_leaders.append(tuple(leaders)),
    )
    by_rank: dict[int, list[tuple]] = {}
    for rank in range(4):
        calls: list[tuple] = []
        monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d, r=rank: (True, r, 4, ""))
        monkeypatch.setattr(F, "prewarm_plane_fft", lambda m, nb, nc, rows, **kw: calls.append(("plane", nb, nc, rows)))
        monkeypatch.setattr(F, "prewarm_fourier_pair", lambda m, *a, **kw: calls.append(("pair", *a)))
        monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: calls.append((kind, *ints)))
        F.prewarm_gw_kgrid(
            fake_mesh, (20, 20, 20), 2,
            pair_variant=17, minimax=False, tangential=True, include_m7=True,
            plane_spec=(36, 36, 18), fourier_pair=None,
        )
        by_rank[rank] = calls

    assert by_rank[0] == [("plane", 36, 36, 18), ("run", 20, 20, 20, 2, 17, 16 | 8)]
    assert by_rank[1] == []  # Reserved for deferred fourier_pair(leader_rank=1)!
    assert by_rank[2] == [("run", 20, 20, 20, 2, 17, 16 | 1)]
    assert by_rank[3] == [("run", 20, 20, 20, 2, 17, 16 | 4)]
    assert all(ld == (0, 2, 3) for ld in seen_leaders)
    all_flags = [c[-1] for cs in by_rank.values() for c in cs if c[0] == "run"]
    assert 0 not in all_flags  # Doomed mode 1/6 skipped!

    # 2b. P=16 with minimax=True on staged_pair: chi_flags=16|1 is NOT duplicated.
    monkeypatch.setattr(jax, "process_count", lambda: 16)
    seen_leaders.clear()
    by_rank_16: dict[int, list[tuple]] = {}
    for rank in range(8):
        calls = []
        monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d, r=rank: (True, r, 16, ""))
        monkeypatch.setattr(F, "prewarm_plane_fft", lambda m, nb, nc, rows, **kw: calls.append(("plane", nb, nc, rows)))
        monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: calls.append((kind, *ints)))
        F.prewarm_gw_kgrid(
            fake_mesh, (20, 20, 20), 2,
            pair_variant=17, minimax=True, tangential=True, include_m7=True,
            plane_spec=(36, 36, 18), fourier_pair=None,
        )
        by_rank_16[rank] = calls

    flags_16 = [c[-1] for cs in by_rank_16.values() for c in cs if c[0] == "run"]
    assert flags_16.count(16 | 1) == 1
    assert flags_16 == [16 | 1, 16 | 4, 16 | 8, 16 | 2]
    assert by_rank_16[1] == []
    assert all(ld == (0, 2, 3, 4, 5) for ld in seen_leaders)

    # 2c. P=1 staged_pair still enables mode=3 via 16|1 even when minimax=False.
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    p1_calls: list[tuple] = []
    monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: p1_calls.append((kind, *ints)))
    F.prewarm_gw_kgrid(
        fake_mesh, (20, 20, 20), 2,
        pair_variant=17, minimax=False, tangential=True, include_m7=True,
    )
    assert p1_calls == [("run", 20, 20, 20, 2, 17, 16 | 1 | 4 | 8)]


def test_w39_prewarm_zeta_fourier_pair_leader_rank_1_and_kv_registration(monkeypatch):
    """_prewarm_zeta_fourier_pair pins leader_rank=1 at P > 1 (and 0 at P == 1),
    and standalone prewarm_fourier_pair(..., leader_rank=1) registers KV coord for rank 1."""
    import jax
    from ffi import fft as F
    from gw import gw_jax

    seen_calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        gw_jax, "_derive_zeta_prewarm_specs",
        lambda *_a, **_k: (None, (18, 36, 19, 36)),
    )
    monkeypatch.setattr(
        F, "prewarm_fourier_pair",
        lambda *a, **kw: seen_calls.append((a, kw)),
    )

    mesh_p4 = SimpleNamespace(size=4, devices=np.zeros((2, 2), dtype=object))
    mesh_p1 = SimpleNamespace(size=1, devices=np.zeros((1, 1), dtype=object))
    gw_jax._prewarm_zeta_fourier_pair(mesh_p4, SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    gw_jax._prewarm_zeta_fourier_pair(mesh_p1, SimpleNamespace(), SimpleNamespace(), SimpleNamespace())

    assert len(seen_calls) == 2
    assert seen_calls[0][1] == {"has_pre_k": True, "leader_rank": 1}
    assert seen_calls[1][1] == {"has_pre_k": True, "leader_rank": 0}

    # Test real prewarm_fourier_pair(..., leader_rank=1) at P=4 registers KV coord with owner=1.
    monkeypatch.undo()
    from ffi.common import ffi_loader

    pair_ex_calls: list[tuple] = []
    coord_calls: list[tuple] = []
    fake_lib = SimpleNamespace(
        lrx_fourier_plan_prewarm_pair_ex=lambda *a: pair_ex_calls.append(a),
    )
    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=1, device_kind="NVIDIA A100")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))

    with patch("ffi.gate.mesh_ffi_platform", return_value="CUDA"), \
         patch.object(F, "pair_build_attrs", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(F, "stage_nvrtc_headers", return_value=""), \
         patch.object(ffi_loader, "get_lib", return_value=fake_lib), \
         patch.object(jax, "process_count", return_value=4), \
         patch.object(F, "_register_prewarm_coordination",
                      side_effect=lambda scope, leaders, **kw: coord_calls.append((leaders, kw.get("my_rank")))):
        for r in range(4):
            with patch.object(F, "_cubin_cache_locality", return_value=(True, r, 4, "")):
                F.prewarm_fourier_pair(fake_mesh, 18, 36, 19, 36, has_pre_k=True, leader_rank=1)

    assert len(pair_ex_calls) == 1  # Executed ONLY on rank 1!
    assert coord_calls == [((1,), 0), ((1,), 1), ((1,), 2), ((1,), 3)]


# ---------------------------------------------------------------------------
# 3 & 4. Sigma _should_share_w_fft thresholds, non-CUDA parity, and live_in=None
# ---------------------------------------------------------------------------


def test_w39_ppm_tau_share_w_fft_thresholds_and_planner_parity():
    """_should_share_w_fft keeps fused_w=True on nk=9, n_br=2 and only shares W_R when
    nk >= 256 and n_br >= 3 (plus static budget bounds), matching runtime & planners."""
    from gw import ppm_tau_kernel as ptk

    assert ptk._SHARE_W_FFT_MIN_NK == 256
    assert ptk._SHARE_W_FFT_MIN_BR == 3

    # MoS2 nk=9, n_br=2 -> MUST keep fused_w (no cold mode=9 + duplicate mode=7).
    assert ptk._should_share_w_fft(9, 2, static=False) is False
    assert ptk._should_share_w_fft(64, 2, static=False) is False
    assert ptk._should_share_w_fft(512, 2, static=False) is False
    assert ptk._should_share_w_fft(128, 4, static=False) is False
    assert ptk._should_share_w_fft(512, 4, static=True) is False

    # Large k-grid + >= 3 brackets -> pure predicate agrees between planners and runtime.
    assert ptk._should_share_w_fft(256, 3, static=False) is True
    assert ptk._should_share_w_fft(512, 4, static=False) is True

    # Planner parity: choose_sigma_3axis_plan keeps fused_w=True on nk=9, n_br=2
    # (micro-row bytes do NOT charge +16*nk*nu W_prep!).
    mesh = SimpleNamespace(shape={"x": 2, "y": 2}, size=4)
    pl_9_2 = ptk.choose_sigma_3axis_plan(
        nk=9, n_parent=5, n_w=5, n_mu=64, nb=16, nb_sig=8, ns=1, kmax=16,
        mesh_xy=mesh, kgrid=(3, 3, 1), budget_bytes=16e9, fused_w=True, n_br=2,
        scratch_fn=lambda _p: 0,
    )
    pl_9_1 = ptk.choose_sigma_3axis_plan(
        nk=9, n_parent=5, n_w=5, n_mu=64, nb=16, nb_sig=8, ns=1, kmax=16,
        mesh_xy=mesh, kgrid=(3, 3, 1), budget_bytes=16e9, fused_w=True, n_br=1,
        scratch_fn=lambda _p: 0,
    )
    assert pl_9_2["m_micro"] == pytest.approx(pl_9_1["m_micro"], rel=1e-12)

    # On nk=512, n_br=3 -> planner switches eff_fused_w=False (+16*nk*nu W_prep).
    pl_512_3 = ptk.choose_sigma_3axis_plan(
        nk=512, n_parent=32, n_w=32, n_mu=64, nb=16, nb_sig=8, ns=1, kmax=16,
        mesh_xy=mesh, kgrid=(8, 8, 8), budget_bytes=16e9, fused_w=True, n_br=3,
        scratch_fn=lambda _p: 0,
    )
    pl_512_1 = ptk.choose_sigma_3axis_plan(
        nk=512, n_parent=32, n_w=32, n_mu=64, nb=16, nb_sig=8, ns=1, kmax=16,
        mesh_xy=mesh, kgrid=(8, 8, 8), budget_bytes=16e9, fused_w=True, n_br=1,
        scratch_fn=lambda _p: 0,
    )
    assert pl_512_3["m_micro"] > pl_512_1["m_micro"]


def test_w39_sigma_subtile_kernel_use_fused_w_and_live_in_none(monkeypatch):
    """Verify _sigma_subtile_kernel:
    1. nk=9, n_br=2 on mathdx keeps use_fused_w=True (no kconv9, w_tables passed)
    2. nk=512, n_br=4 on mathdx (small W_R) builds kconv9 (use_fused_w=False)
    3. non-CUDA backend with n_br=1 NEVER forces use_fused_w=True
    4. output_blocks == (None,) on mathdx fused_w passes live_in=None (kLiveBit=0)
    """
    import common.contract_bands as cb
    import common.fft_helpers as fh
    import common.gpu_utils as gu
    import distrib_la as dla
    from ffi import fft as F
    from gw import ppm_tau_kernel as ptk

    def _run_build(*, kgrid, backend, brackets):
        nk = int(np.prod(kgrid))
        n_rmu, ns, px, py = 8, 1, 2, 2
        mesh = SimpleNamespace(shape={"x": px, "y": py}, size=px * py)
        lsrc = np.zeros((nk, n_rmu * ns), dtype=np.int32)
        mph = np.ones((nk, n_rmu * ns), dtype=np.complex128)
        rsrc = np.zeros((nk, n_rmu * ns), dtype=np.int32)
        nph = np.ones((nk, n_rmu * ns), dtype=np.complex128)
        trs = np.zeros((nk,), dtype=np.int32)

        class _Tbl:
            def __init__(self, n_par):
                self.n_parent = n_par
                self.lsrc = lsrc
                self.mph = mph
                self.rsrc = rsrc
                self.nph = nph
                self.trs = trs

            def _replace(self, **kw):
                out = _Tbl(self.n_parent)
                for k in ("lsrc", "mph", "rsrc", "nph", "trs"):
                    setattr(out, k, kw.get(k, getattr(self, k)))
                return out

        g_tbl = _Tbl(2)
        w_tbl = _Tbl(2)
        k_plan = SimpleNamespace(
            n_parent=2, parent_full_rows=np.arange(nk, dtype=np.int32),
            sym_idx=np.zeros((nk,), dtype=np.int32), n_sym_spatial=1,
            unfold_load_tables=lambda: g_tbl,
        )
        # dataclasses.replace works on a real frozen dataclass
        import dataclasses

        @dataclasses.dataclass(frozen=True)
        class _QW:
            values: object = None
            load: object = None
            trs_rule: str = "pair_transpose"

            def load_tables(self, _m):
                return w_tbl

        rec = {"kconv9_built": False, "conv_w_tables": None}

        def _fake_kconv9(*_a, **_k):
            rec["kconv9_built"] = True
            return lambda *a, **k: None

        def _fake_conv(*_a, **kw):
            rec["conv_w_tables"] = kw.get("w_tables")
            fn = lambda *a, **k: None
            fn.stores_rows_in_kernel = (backend == "mathdx")
            return fn

        monkeypatch.setattr(fh, "kconv_backend", lambda _m, _kg: backend)
        monkeypatch.setattr(fh, "make_kfft_klead_unfold", _fake_kconv9)
        monkeypatch.setattr(fh, "make_kconv_klead_unfold", _fake_conv)
        monkeypatch.setattr(fh, "klead_unfold_scratch_bytes", lambda *a, **k: 0)
        monkeypatch.setattr(gu, "device_budget_bytes", lambda: 32e9)
        monkeypatch.setattr(dla, "gemm_plan", lambda *a, **k: SimpleNamespace())
        monkeypatch.setattr(
            cb, "contract_bands_block_reshard",
            lambda *a, **k: SimpleNamespace(finish=lambda x, **_kw: x, accumulate=lambda *a, **k: None),
        )
        monkeypatch.setattr(ptk, "sigma_row_plan", lambda **k: (4, ((0, 0, 4),)))
        from gw import greens_function_kernel as gfk
        monkeypatch.setattr(gfk, "uses_device_conj_b", lambda _m: False)
        monkeypatch.setattr(gfk, "sigma_kconv_scratch", lambda **k: 0)
        from lxkit import memory as lxmem
        monkeypatch.setattr(lxmem, "book", lambda *a, **k: None)
        monkeypatch.setattr(ptk, "NamedSharding", lambda m, p: (m, p))

        ptk._sigma_subtile_kernel(
            mesh_xy=mesh, kgrid=kgrid, brackets=brackets,
            face_shape=(2, 8, n_rmu, ns), face_band_extent=4,
            energy_windows=False, k_unfold_plan=k_plan, q_wedge=_QW(),
            static=False, sum_layout="axis",
        )
        return rec

    # 1. MoS2 nk=9, n_br=2 on CUDA mathdx -> fused_w=True, NO kconv9!
    r1 = _run_build(kgrid=(3, 3, 1), backend="mathdx", brackets=((0, 4), (4, 8)))
    assert r1["kconv9_built"] is False
    assert r1["conv_w_tables"] is not None

    # 2. Large k-grid nk=512, n_br=4 on CUDA mathdx -> shares W_R (kconv9 built, w_tables=None).
    r2 = _run_build(kgrid=(8, 8, 8), backend="mathdx", brackets=((0, 2), (2, 4), (4, 6), (6, 8)))
    assert r2["kconv9_built"] is True
    assert r2["conv_w_tables"] is None

    # 3. Non-CUDA (xla/ROCm): n_br=1 keeps use_fused_w=True (preserving ROCm's
    #    rocm_kbox_wparent_target), while n_br=2 builds kconv9 (use_fused_w=False).
    r3 = _run_build(kgrid=(3, 3, 1), backend="xla", brackets=None)
    assert r3["kconv9_built"] is False
    assert r3["conv_w_tables"] is not None
    r3b = _run_build(kgrid=(3, 3, 1), backend="xla", brackets=((0, 4), (4, 8)))
    assert r3b["kconv9_built"] is True
    assert r3b["conv_w_tables"] is None

    # 4. Verify live_in=None expression on output_blocks == (None,) and wait_prewarm_ready()
    #    invocation at _get_sigma_kij_kernel entry.
    src = (_REPO / "src" / "gw" / "ppm_tau_kernel.py").read_text(encoding="utf-8")
    assert 'live_in=(None if (fused_w_capable and use_fused_w) else rows_live)' in src
    assert "live_in=stored_live" in src  # output_blocks != (None,) untouched!

    waits: list[int] = []
    monkeypatch.setattr(F, "wait_prewarm_ready", lambda *a, **k: waits.append(1) or 0)
    monkeypatch.setattr(ptk, "_sigma_subtile_kernel", lambda **k: (SimpleNamespace(), {}))
    monkeypatch.setattr(ptk, "_sigma_kij_kernel_cache", {})
    dummy_qw = SimpleNamespace(wedge_key=lambda: ("w39",))
    ptk._get_sigma_kij_kernel(
        mesh_xy=SimpleNamespace(shape={"x": 2, "y": 2}, size=4),
        kgrid=(3, 3, 1), face_shape=(2, 8, 8, 1),
        k_unfold_plan=object(), q_wedge=dummy_qw,
    )
    assert len(waits) == 1


def test_w39_isdf_fitting_calls_wait_prewarm_ready_at_runtime_entries():
    """Verify isdf_fitting calls wait_prewarm_ready() in fit_zeta_to_h5, _fit_mubatch,
    and _Tier3ChannelRunner.run_pass."""
    tree = ast.parse((_REPO / "src" / "gw" / "isdf_fitting.py").read_text(encoding="utf-8"))

    def _has_wait_call(fn_node: ast.FunctionDef) -> bool:
        return any(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Name) and n.func.id == "wait_prewarm_ready")
                or (isinstance(n.func, ast.Attribute) and n.func.attr == "wait_prewarm_ready")
            )
            for n in ast.walk(fn_node)
        )

    funcs = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("fit_zeta_to_h5", "_fit_mubatch", "run_pass"):
            funcs[node.name] = node
    for name in ("fit_zeta_to_h5", "_fit_mubatch", "run_pass"):
        assert name in funcs, f"missing {name}"
        assert _has_wait_call(funcs[name]), f"{name} must call wait_prewarm_ready()"

    # Verify all remaining BSE, non-tangential GW, and LocalFourierPlan runtime entries wait.
    for rel, fn_names in (
        ("src/bse/bse_densify.py", ("densify_w", "densify_w_srlr")),
        ("src/bse/bse_solve.py", ("solve_bse_sharded",)),
        ("src/bse/absorption_haydock.py", ("haydock_coefficients",)),
        ("src/gw/w_isdf.py", ("_run_minimax_chi", "compute_chi0_matsubara", "compute_chi0_direct_fractional")),
        ("src/gw/w_photon.py", ("compute_no_pair_dirac_current_blocks",)),
        ("src/gw/cohsex_sigma.py", ("compute_cohsex_sigma", "compute_sigma_x")),
        ("src/common/fourier_plan.py", ("__call__",)),
    ):
        t_mod = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
        found = {
            n.name: n for n in ast.walk(t_mod)
            if isinstance(n, ast.FunctionDef) and n.name in fn_names
        }
        for fname in fn_names:
            assert fname in found, f"{rel}: missing {fname}"
            assert _has_wait_call(found[fname]), f"{rel}:{fname} must call wait_prewarm_ready()"


def test_w39_local_fourier_plan_in_gather_has_build_attr_and_waits_only_eager(monkeypatch):
    """Regression guard: LocalFourierPlan(in_gather=...) returns early before setting
    regular _build legs; calling it inside jax.jit must not raise AttributeError or
    block tracing, while calling eagerly waits on pending prewarm."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from common.fourier_plan import LocalFourierPlan
    from ffi import fft as F

    waits: list[int] = []
    monkeypatch.setattr(F, "wait_prewarm_ready", lambda *a, **k: waits.append(1) or 0)
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    pfc = np.zeros(16, dtype=np.int32)
    pfc[3] = 1
    plan = LocalFourierPlan((4, 4), (-2, -1), sign=-1, norm="backward", in_gather=(pfc, 2), mesh=mesh)
    assert hasattr(plan, "_build")
    x = jnp.ones((1, 2), dtype=jnp.complex128)

    # Inside jax.jit tracing: MUST NOT call wait_prewarm_ready() or raise AttributeError.
    jitted = jax.jit(lambda a: plan(a))
    lowered = jitted.lower(x)
    assert lowered is not None
    assert waits == []

    # Eager call outside jax.jit: drains wait_prewarm_ready().
    out = plan(x)
    assert out.shape == (1, 4, 4)
    assert len(waits) == 1


# ---------------------------------------------------------------------------
# 5. Sole-writer compile-pool thread scaling in jax_compile_cache
# ---------------------------------------------------------------------------


def test_w39_compile_pool_workers_sole_writer_scaling(monkeypatch):
    """Sole shared-FS cache writer at P > 1 with KV dedup caps at min(4, max(1, cores - 1))
    (leaving a core free for the main Python/MPI thread on 7-core Frontier ranks), while
    non-writers and unbound masks divide cleanly across local ranks."""
    import runtime as rt
    from common import jax_compile_cache as jcc

    assert jcc.COMPILE_THREADS_MAX == 4
    assert jcc.COMPILE_THREADS_SOLE_WRITER_MAX == 4

    for env_key in jcc._LOCAL_RANK_ENV_VARS:
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4")
    # Simulate an unbound affinity mask so follower ranks divide by local_ranks=4.
    monkeypatch.setattr(jcc, "_affinity_is_unbound_for_local_ranks", lambda _lr: True)

    s = jcc._STATE
    saved = (
        s.enabled, s.n_proc, s.is_cache_writer, s.node_local,
        s.compile_agreement_enabled, s._compile_client,
    )
    try:
        # Active sole shared-FS writer at P=4 with KV dedup -> min(4, max(1, cores - 1))!
        s.enabled = True
        s.n_proc = 4
        s.is_cache_writer = True
        s.node_local = False
        s.compile_agreement_enabled = True
        s._compile_client = object()

        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 16)
        assert jcc._compile_pool_workers() == 4
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 6)
        assert jcc._compile_pool_workers() == 4
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 3)
        assert jcc._compile_pool_workers() == 2

        # Follower rank (is_cache_writer=False) -> capped at min(4, cores // 4).
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 16)
        s.is_cache_writer = False
        assert jcc._compile_pool_workers() == 4
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 8)
        assert jcc._compile_pool_workers() == 2

        # Node-local cache -> stays capped at min(4, cores // local_ranks).
        s.is_cache_writer = True
        s.node_local = True
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 16)
        assert jcc._compile_pool_workers() == 4

        # Without KV compile client / agreement -> stays capped (test_unit_w36 compatibility!).
        s.node_local = False
        s.compile_agreement_enabled = False
        assert jcc._compile_pool_workers() == 4
        s.compile_agreement_enabled = True
        s._compile_client = None
        assert jcc._compile_pool_workers() == 4

        # Single-process P == 1 -> stays capped at COMPILE_THREADS_MAX=4.
        s._compile_client = object()
        s.n_proc = 1
        assert jcc._compile_pool_workers() == 4
    finally:
        (
            s.enabled, s.n_proc, s.is_cache_writer, s.node_local,
            s.compile_agreement_enabled, s._compile_client,
        ) = saved
