"""Round-2 Builder B4 unit tests: ``ppm_sigma``, ``_tdgw_window_sigma``, ``gw_init``, ``isdf_fitting``.

Covers every P0-5 / P1-3 / P1-5 deliverable:
1. ``ppm_sigma``:
   - Bucketed ``resolve_room(...)[1]`` + divisor-snapped ``pole_batch_size`` (zero tail recompile,
     zero allocator-jitter compile-cache bust).
   - Cached jitted ``_filter_shared_poles_program`` on multi-device sharded ``(K, n_q, mu, mu)``.
   - Collapsed ``_compute_invalid_static_with_brackets`` SX+COH bracket parity (resident + host spill
     + monkeypatch fallback) and full ``gw._tdgw_window_sigma`` re-export identity on ``gw.ppm_sigma``.
   - Rule 3B ratchet removed for ``src/gw/ppm_sigma.py``.
2. ``gw_init``:
   - Hybrid restart ``V_q_hyb_sr`` passes ``return_host_spill=bool(_v_host_spill or _lazy_disk_v)``
     when ``return_v_host_spill=None``.
   - Restart error unwind releases ``QHostSpill``, ``QDiskSpill``, AND device ``jax.Array`` buffers
     (not only ``is_disk_spill``) for ``V_qmunu``/``V_q_scr``/``V_q_hyb_sr``.
   - ``_vq_host_budget_per_device`` divides collective ``host_bytes_per_process(0.80)`` by
     ``len(mesh_xy.local_devices)`` (per-device unit parity) and never swallows exceptions.
   - Deduplicated ``_unwind_isdf_resources`` handles ZStores, ``parent_psi``, ``zeta_path``, and V tensors.
3. ``isdf_fitting``:
   - ``_SpilledParentPsiG.release()`` + ``_release_fit_channels_and_zstores`` + ``fit_zeta_to_h5``
     error unwind releases spilled ``parent_psi`` AND cancels/drains ``_fut_pre`` from ``_compile_ahead``.
   - ``_release_tier3_slab`` handles dicts, device ``jax.Array``s, nested tuples/lists, and aliasing
     guards (``keep=...``), and symmetric Tier-3 ``device_passes`` deletes temporary
     ``_conj_donate_program(...)`` outputs and ``psi_a``/``psi_b``.
   - Zero raw ``make_array_from_*`` calls and zero Rule 7B bare ``except Exception: pass`` hits in
     ``src/gw/isdf_fitting.py`` (Rule 7B ratchet burned).
"""
from __future__ import annotations

import ast
from concurrent.futures import Future, ThreadPoolExecutor
import inspect
from pathlib import Path
import threading
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh(shape=(2, 2)) -> Mesh:
    n = int(shape[0]) * int(shape[1])
    devs = jax.devices("cpu")
    if len(devs) < n:
        return Mesh(np.array(devs[:1]).reshape((1, 1)), ("x", "y"))
    return Mesh(np.array(devs[:n]).reshape(shape), ("x", "y"))


def _mesh_1x1() -> Mesh:
    devs = jax.devices("cpu")
    return Mesh(np.array(devs[:1]).reshape((1, 1)), ("x", "y"))


# =============================================================================
# 1. ppm_sigma: bucketed room + divisor-snapped pole_batch_size + jitted filter
# =============================================================================


def test_ppm_sigma_snap_pole_batch_divisor_always_divides_k_live():
    """``_snap_pole_batch_divisor`` snaps only within >= 75% of hi (no prime/25 collapse to pb=1)."""
    import math
    from gw.ppm_sigma import _select_shared_pole_batch_size, _snap_pole_batch_divisor

    for k_live in (1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 16, 18, 23, 24, 25, 30, 36, 48, 64, 72):
        for raw_pb in (1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 24, 64, 100):
            pb = _snap_pole_batch_divisor(raw_pb, k_live)
            hi = min(64, k_live, raw_pb)
            lo = max(1, int(math.ceil(0.75 * hi)))
            assert lo <= pb <= hi
            divs = [d for d in range(hi, lo - 1, -1) if k_live % d == 0]
            expected = divs[0] if divs else hi
            assert pb == expected, f"k_live={k_live}, raw_pb={raw_pb} -> pb={pb} != {expected}"

    # Non-divisor cases within >= 75% still snap cleanly to avoid a 2nd tail compile:
    assert _snap_pole_batch_divisor(5, 24) == 4   # [5,5,5,5,4] -> [4]*6 (4 >= ceil(3.75))
    assert _snap_pole_batch_divisor(8, 12) == 6   # [8,4] -> [6,6] (6 >= ceil(6.0))
    # Prime / 25-pole HL-PPM never collapse to pb=1 (3.6x-16x sweep blowup prevented):
    assert _snap_pole_batch_divisor(4, 25) == 4
    assert _snap_pole_batch_divisor(8, 23) == 8
    assert _snap_pole_batch_divisor(4, 10) == 4

    # Bucketed room stability: 30.1 GiB vs 30.8 GiB bucket to the same 30 GiB -> identical pb
    from common.stage_plan import resolve_room
    r1 = resolve_room("ppm_sigma", room_bytes=int(30.1 * (1 << 30)))[1]
    r2 = resolve_room("ppm_sigma", room_bytes=int(30.8 * (1 << 30)))[1]
    assert r1 == r2 == (30 << 30)
    q_face_b = 2.0 * (1 << 30)  # 0.35 * 30 GiB / 2 GiB = 5 -> snaps to divisor 4 of 24
    pb1 = _select_shared_pole_batch_size(
        24, host_staged=True, is_accel=True, bucketed_room_bytes=r1, q_face_bytes=q_face_b,
    )
    pb2 = _select_shared_pole_batch_size(
        24, host_staged=True, is_accel=True, bucketed_room_bytes=r2, q_face_bytes=q_face_b,
    )
    assert pb1 == pb2 == 4
    assert 24 % pb1 == 0


def test_ppm_sigma_compute_uses_bucketed_room_and_divisor_snapped_pb(monkeypatch):
    """End-to-end check inside ``compute_sigma_c_ppm_omega_grid``:
    1) Reads ``resolve_room(...)[1]`` (bucketed), NOT unbucketed ``[0]``.
    2) Passes divisor-snapped ``pole_batch_size`` to ``compute_sigma_c_mpa_omega_grid``
       so jittered ``room_bytes`` within one GiB bucket yield identical batch sizes
       and every batch has equal width (zero tail recompile).
    """
    from common import collectives as coll
    from gw import ppm_sigma as S
    from gw.mpa import sigma as M

    mesh = _mesh_1x1()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))

    # Simulate an accelerator mesh via proxy local_devices platform="cuda" while keeping CPU execution.
    orig_dev = mesh.local_devices[0]
    fake_accel_dev = SimpleNamespace(platform="cuda")
    fake_mesh = SimpleNamespace(
        size=int(mesh.size),
        shape=mesh.shape,
        devices=mesh.devices,
        local_devices=[fake_accel_dev],
    )

    k_poles = 12
    nq, mu = 2, 4
    # Make a tiny host-staged QHostSpill per pole so SharedPoleSource is host_staged=True
    b_poles_host = [
        coll.spill_to_q_host(
            jax.device_put(np.ones((nq, mu, mu), dtype=np.complex128) * (p + 1), sh_3d),
            delete=True,
        )
        for p in range(k_poles)
    ]
    w_nodes = np.linspace(0.5, 6.0, k_poles, dtype=np.float64)
    ppm = S.PPMBuildResult(
        omega_p=1.0,
        Wc0_q=None,
        B_q=None,
        Omega_q=None,
        valid_mask_q=None,
        unfulfilled_fraction=0.0,
        n_nodes_static=0,
        shared_omega_ry=w_nodes,
        shared_B_poles=b_poles_host,
        shared_W_static_q=None,
        shared_pole_live=np.ones(k_poles, dtype=bool),
        fit_protocol="hl_fsum",
    )

    captured_pb: list[int] = []
    seen_room_calls: list[tuple[int, int]] = []

    from common import stage_plan as sp_mod
    orig_resolve_room = sp_mod.resolve_room

    def spy_resolve_room(*args, **kwargs):
        pair = orig_resolve_room(*args, **kwargs)
        seen_room_calls.append(pair)
        return pair

    monkeypatch.setattr(sp_mod, "resolve_room", spy_resolve_room)

    # Intercept SharedPoleSource so we don't need real CUDA devices on fake_mesh,
    # while preserving exact _mu_shape, ledger["n_q"], host_staged, and n_poles.
    class _FakeSharedPoleSource:
        def __init__(self, om, b_list, *, n_mu_logical, mesh_xy, **kw):
            self.n_poles = int(len(om))
            self.host_staged = True
            self._mu_shape = (1024, 1024)  # 16 * 128 * 1024^2 = 2 GiB per pole face
            self.ledger = {"n_q": 128}
            self.disk_backed = False
            self.owns_disk_spills = False

        def release(self):
            pass

    monkeypatch.setattr(M, "SharedPoleSource", _FakeSharedPoleSource)

    plan = SimpleNamespace(n_brackets=1, bounds=((0, 4),), counts=(4,))
    monkeypatch.setattr(S, "_resolve_ppm_band_plan", lambda *a, **k: plan)

    def fake_mpa_exec(wfns, poles, meta, mesh_xy, **kw):
        captured_pb.append(int(kw["pole_batch_size"]))
        return SimpleNamespace(
            sigma_c_kij=np.zeros((1, 2, 4, 4), dtype=np.complex128),
            band_axis=None,
            sigma_c_odd_kij=None,
            band_counts=(4,),
            omega_ry=np.array([0.0]),
            omega_ev=np.array([0.0]),
            branches=None,
        )

    monkeypatch.setattr(M, "compute_sigma_c_mpa_omega_grid", fake_mpa_exec)

    wfns = SimpleNamespace(
        slices=SimpleNamespace(full=slice(0, 4), b4=4, b4_sigma=4, b4_logical=4, b0=0),
        enk=jnp.array([[-1.0, -0.5, 0.5, 1.0], [-0.9, -0.4, 0.6, 1.1]]),
        occ=jnp.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]),
    )
    meta = SimpleNamespace(nk_tot=2, n_rmu=4, mu_basis=None)

    # Pick two room_bytes inside the SAME 1-GiB bucket (30 GiB) where:
    # q_face_b = 16 * 128 * 1024 * 1024 = 2 GiB
    # 0.35 * 30 GiB / 2 GiB = 5.25 -> raw_pb = 5 -> snaps to divisor 4 of 12!
    # Unbucketed 30.9 GiB would give 0.35 * 30.9 / 2 = 5.4 -> also 5, whereas
    # 28.0 GiB -> 4.9 -> raw_pb = 4 vs 28.9 GiB -> 5.057 -> unbucketed would flip 4->5!
    try:
        for rb in (int(28.05 * (1 << 30)), int(28.95 * (1 << 30))):
            S.compute_sigma_c_ppm_omega_grid(
                wfns, ppm, meta, fake_mesh,
                ppm_cfg=SimpleNamespace(invalid_mode="static_limit", fallback_omega=2.0),
                sigma_cfg=SimpleNamespace(
                    regularization_ev=0.1, window_edge_factor=1.0,
                    quadrature_eps=1e-4, omega_step_ev=0.1,
                ),
                mpa_cfg=SimpleNamespace(pole_batch_size=4),
                ansatz="hl_ppm",
                screening_diagrams="w_rpa",
                omega_grid_ry=np.array([0.0]),
                plan=plan,
                consume_ppm=False,
                room_bytes=rb,
            )
    finally:
        for sp in b_poles_host:
            coll.release_host_spill(sp)

    assert len(seen_room_calls) == 2
    # Both unbucketed values differ, both bucket to 28 GiB
    assert seen_room_calls[0][0] != seen_room_calls[1][0]
    assert seen_room_calls[0][1] == seen_room_calls[1][1] == (28 << 30)
    # 0.35 * 28 GiB / 2 GiB = 4.9 -> raw_pb = 4, divides 12 cleanly -> pb = 4 for BOTH
    assert captured_pb == [4, 4]
    assert all(k_poles % pb == 0 for pb in captured_pb)
    del orig_dev


def test_ppm_sigma_cached_jitted_shared_pole_filter():
    """``_filter_shared_poles_program`` filters resident 4D sharded poles via cached jit (no eager take)."""
    from gw.ppm_sigma import _filter_shared_poles_program

    mesh = _mesh((2, 2))
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(42)
    arr_np = (rng.standard_normal((6, 2, 4, 4)) + 1j * rng.standard_normal((6, 2, 4, 4))).astype(np.complex128)
    b_dev = jax.device_put(arr_np, sh_4d)
    live_idx = np.array([0, 2, 5], dtype=np.int32)
    idx_dev = jax.device_put(live_idx, rep)

    _filter_shared_poles_program.cache_clear()
    fn1 = _filter_shared_poles_program(mesh)
    fn2 = _filter_shared_poles_program(mesh)
    assert fn1 is fn2
    out = fn1(b_dev, idx_dev)
    assert out.sharding == sh_4d
    np.testing.assert_array_equal(np.asarray(out), arr_np[live_idx])


# =============================================================================
# 2. ppm_sigma: collapsed invalid-static helper parity & _tdgw_window_sigma re-exports
# =============================================================================


def test_ppm_sigma_invalid_static_with_brackets_helper_parity_and_monkeypatch(monkeypatch):
    """``_compute_invalid_static_with_brackets`` matches direct SX+COH across resident, host, and monkeypatched modes."""
    from gw import ppm_sigma as S

    mesh = _mesh_1x1()
    nk, nb = 2, 4
    rng = np.random.default_rng(77)
    sx_ref = (rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))).astype(np.complex128)
    coh_b0 = (rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))).astype(np.complex128)
    coh_b1 = (rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))).astype(np.complex128)
    diag_b0 = np.einsum("kii->ki", coh_b0)
    diag_b1 = np.einsum("kii->ki", coh_b1)

    wfns = SimpleNamespace(slices=SimpleNamespace(nb_sigma=nb))
    meta = SimpleNamespace(nk_tot=nk)
    plan_multi = SimpleNamespace(n_brackets=2, bounds=((0, 2), (2, 4)))
    plan_single = SimpleNamespace(n_brackets=1, bounds=((0, 4),))

    # Case A: Host fast path (_unpatched == True, sigma_sx_k._host_batch present, n_brackets > 1)
    host_batch_calls: list[dict] = []

    class _FakeHostSx:
        def _host_batch(self, wfns_, Gij_, W_op_, **kw):
            host_batch_calls.append(kw)
            return [jnp.asarray(sx_ref), jnp.asarray(coh_b0), jnp.asarray(coh_b1)]

    monkeypatch.setattr(S, "_invalid_static_kernels", lambda *a, **k: (_FakeHostSx(), None, "W_OP"))
    from gw import cohsex_sigma as cs_mod
    monkeypatch.setattr(cs_mod, "_build_occ_kn", lambda *a, **k: "GIJ")

    sig_h, coh_h = S._compute_invalid_static_with_brackets(
        wfns, "W_HOST", None, meta, mesh,
        plan=plan_multi, occupation_state=None, q_wedge=None,
        want_coh=True, is_host_source=True, receipt_label="hl_ppm_static",
    )
    assert len(host_batch_calls) == 1
    assert host_batch_calls[0]["receipt_label"] == "hl_ppm_static"
    assert host_batch_calls[0]["coh_brackets"] == [(0, 2), (2, 4)]
    np.testing.assert_allclose(np.asarray(sig_h), sx_ref + coh_b0 + coh_b1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        np.einsum("bkii->bki", coh_h),
        np.stack([diag_b0, diag_b0 + diag_b1], axis=0),
        rtol=0, atol=1e-14,
    )

    # Case B: Monkeypatched _compute_invalid_static_sigma / _invalid_static_coh_by_bracket
    # must bypass _host_batch, match resident + host results identically, and emit log_stage_row!
    logged_rows: list[tuple[str, str]] = []
    from gw import production_report as pr_mod
    monkeypatch.setattr(pr_mod, "log_stage_row", lambda k, v: logged_rows.append((k, v)))

    def fake_static(wfns_, wc, inv, meta_, mesh_, *, coulomb_hole=True, **kw):
        return jnp.asarray(sx_ref + (coh_b0 + coh_b1 if coulomb_hole else 0.0))

    def fake_bracket(wfns_, wc, inv, meta_, mesh_, bounds, *, return_total=False, **kw):
        diags = np.stack([diag_b0, diag_b1], axis=0)
        if return_total:
            return diags, jnp.asarray(coh_b0 + coh_b1)
        return S._diag_to_compat_cube(diags)

    monkeypatch.setattr(S, "_compute_invalid_static_sigma", fake_static)
    monkeypatch.setattr(S, "_invalid_static_coh_by_bracket", fake_bracket)

    for is_host, mode_lbl in ((False, "resident"), (True, "host-stream")):
        sig_m, coh_m = S._compute_invalid_static_with_brackets(
            wfns, "W_SRC", None, meta, mesh,
            plan=plan_multi, occupation_state=None, q_wedge=None,
            want_coh=True, is_host_source=is_host,
            log_mode=mode_lbl, n_invalid=3, n_total_modes=10,
        )
        np.testing.assert_allclose(np.asarray(sig_m), sx_ref + coh_b0 + coh_b1, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            np.einsum("bkii->bki", coh_m),
            np.stack([diag_b0, diag_b0 + diag_b1], axis=0),
            rtol=0, atol=1e-14,
        )
        sig_nocoh, coh_nocoh = S._compute_invalid_static_with_brackets(
            wfns, "W_SRC", None, meta, mesh,
            plan=plan_multi, occupation_state=None, q_wedge=None,
            want_coh=False, is_host_source=is_host,
        )
        np.testing.assert_allclose(np.asarray(sig_nocoh), sx_ref, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            np.einsum("bkii->bki", coh_nocoh),
            np.stack([diag_b0, diag_b0 + diag_b1], axis=0),
            rtol=0, atol=1e-14,
        )
        sig_1b, coh_1b = S._compute_invalid_static_with_brackets(
            wfns, "W_SRC", None, meta, mesh,
            plan=plan_single, occupation_state=None, q_wedge=None,
            want_coh=True, is_host_source=is_host,
        )
        assert coh_1b is None
        np.testing.assert_allclose(np.asarray(sig_1b), sx_ref + coh_b0 + coh_b1, rtol=0, atol=1e-14)

    assert len(host_batch_calls) == 1  # monkeypatched paths never invoked _host_batch
    assert ("layout", "invalid_static: resident (3/10 modes)") in logged_rows
    assert ("layout", "invalid_static: host-stream (3/10 modes)") in logged_rows


def test_tdgw_window_sigma_extracted_and_reexported_on_ppm_sigma():
    """All public and tested TDGW window Sigma symbols live in ``gw._tdgw_window_sigma`` and re-export on ``gw.ppm_sigma``."""
    from gw import _tdgw_window_sigma as tdgw
    from gw import ppm_sigma as ps

    expected = (
        "_population_state",
        "_population_branches",
        "InternalBands",
        "window_sigma_plan",
        "_window_rotation_fn",
        "_window_rotation_nmu_fn",
        "_rotate_faces",
        "LINE_PAIRINGS",
        "_line_insert_fn",
        "_insert_columns",
        "_line_live",
        "_line_head",
        "_window_lines",
        "_window_rho",
        "_with_frequencies",
        "_window_block_fn",
        "_head_branch_rows",
        "add_window_parts",
        "tangential_window_source",
        "fresh_tangential_capacity",
        "_tangential_window_run",
        "window_sigma_c",
    )
    for name in expected:
        assert hasattr(tdgw, name), f"gw._tdgw_window_sigma missing {name}"
        assert hasattr(ps, name), f"gw.ppm_sigma missing re-export {name}"
        assert getattr(ps, name) is getattr(tdgw, name), f"re-export mismatch for {name}"
        obj = getattr(tdgw, name)
        if hasattr(obj, "__module__"):
            assert obj.__module__ == "gw._tdgw_window_sigma"

    # Rule 3B ratchet for src/gw/ppm_sigma.py is burned to 0 (removed).
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "t3_lint", _REPO_ROOT / "tools/lint/test_thread_collective_safety_lint.py",
    )
    t3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t3)
    assert "src/gw/ppm_sigma.py" not in t3._RULE_3B_RATCHET
    for rel in ("src/gw/ppm_sigma.py", "src/gw/_tdgw_window_sigma.py"):
        assert t3.scan_undrained_thread_futures((_REPO_ROOT / rel).read_text(encoding="utf-8"), rel) == []


# =============================================================================
# 3. gw_init: hybrid restart return_host_spill, non-disk unwind, host budget unit fix
# =============================================================================


@pytest.mark.parametrize(
    ("lazy_disk_v", "v_host_spill", "expected_rhs"),
    [
        (False, False, False),
        (False, True, True),
        (True, False, True),
    ],
)
def test_gw_init_hybrid_restart_passes_resolved_host_spill_flag(
    monkeypatch, tmp_path, lazy_disk_v, v_host_spill, expected_rhs,
):
    """``_prepare_restart_isdf`` passes ``return_host_spill=bool(_v_host_spill or _lazy_disk_v)``
    to ``compute_all_V_q_g_flat`` when ``return_v_host_spill=None`` (eliminating hybrid restart OOM).
    """
    from gw import gw_init as gi

    mesh = _mesh_1x1()
    zeta_file = tmp_path / "zeta_q.h5"
    zeta_file.write_bytes(b"stub")

    captured_rhs: list[bool] = []

    monkeypatch.setattr(gi, "_should_use_lazy_disk_v_restart", lambda *a, **k: lazy_disk_v)
    monkeypatch.setattr(gi, "_should_return_v_host_spill_restart", lambda *a, **k: v_host_spill)
    monkeypatch.setattr(gi, "is_split_screened_coulomb", lambda *a, **k: False)
    monkeypatch.setattr(gi, "hybrid_sr_screening_parameter", lambda *a, **k: 0.106)
    monkeypatch.setattr(gi, "_vcoul_bvec_and_cutoff", lambda *a, **k: (np.eye(3), 10.0))
    monkeypatch.setattr(gi, "off_box_lattice", lambda lat, fg: lat)

    from file_io import qp_wfn as qpw_mod, commit_state as cs_mod, paths as paths_mod
    monkeypatch.setattr(
        qpw_mod, "authenticate_restart_qp_state_source_for_wfn",
        lambda **k: (SimpleNamespace(), "fp_bind"),
    )
    monkeypatch.setattr(paths_mod, "resolve_v_bispinor_path", lambda td, for_write=False: str(tmp_path / "v_b.h5"))
    monkeypatch.setattr(paths_mod, "resolve_zeta_path", lambda td, for_write=False: str(zeta_file))
    monkeypatch.setattr(cs_mod, "rank0_read_payload", lambda path, stage, read, mesh: read())

    v_stub = SimpleNamespace(shape=(2, 4, 4))
    rs_stub = SimpleNamespace(bare_lr_channels=None)
    monkeypatch.setattr(gi, "_read_authenticated_restart", lambda *a, **k: (rs_stub, "z_rcpt", v_stub))
    monkeypatch.setattr(gi, "_restart_charge_basis", lambda *a, **k: (True, "c_rcpt"))
    monkeypatch.setattr(gi, "_restart_charge_carrier", lambda *a, **k: ("wfns", "sig_c", "grn_c", None))
    monkeypatch.setattr(gi, "_restart_gamma_vectors", lambda *a, **k: None)
    monkeypatch.setattr(gi, "_backfill_missing_zeta_on_restart", lambda *a, **k: False)

    class _FakeZetaLoader:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(gi, "ZetaLoader", _FakeZetaLoader)

    from gw import v_q_g_flat as vqg_mod, restart_q_storage as rqs_mod
    monkeypatch.setattr(rqs_mod, "clear_bare_lr_channels", lambda: None)
    monkeypatch.setattr(rqs_mod, "take_pre_unfold", lambda name: None)

    def fake_compute_vq(*args, **kwargs):
        captured_rhs.append(bool(kwargs["return_host_spill"]))
        return ("V_HYB_SR", None)

    monkeypatch.setattr(vqg_mod, "compute_all_V_q_g_flat", fake_compute_vq)

    cfg = SimpleNamespace(
        bispinor=False,
        head=SimpleNamespace(mc_average_placement="off"),
        memory=SimpleNamespace(vq_g_chunk_size=0),
        compute_mode="gn_ppm",
    )
    meta = SimpleNamespace(
        sys_dim=3, kgrid=(1, 1, 1), fft_grid=(4, 4, 4), cell_volume=100.0,
        mu_basis=SimpleNamespace(lattice=(2, 2, 2), n_packed=2),
    )
    wfn = SimpleNamespace(bdot=np.eye(3))
    state_out: dict = {}

    gi._prepare_restart_isdf(
        WavefunctionBasisReceipt=object,
        _basis_band_interval=lambda *a: (0, 4),
        _to_run_order=lambda x: x,
        band_slices=SimpleNamespace(),
        basis_T=None,
        centroid_indices=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        cfg=cfg,
        charge_basis_receipt=None,
        mesh_xy=mesh,
        meta=meta,
        photon_g0_vectors=None,
        print0=lambda *a, **k: None,
        sym=SimpleNamespace(),
        tensors_filename=str(tmp_path / "gw_restart.h5"),
        tmp_dir=str(tmp_path),
        transverse_basis_receipt=None,
        wfn=wfn,
        return_v_host_spill=None,  # production default!
        state_out=state_out,
    )
    assert captured_rhs == [expected_rhs]
    assert state_out["V_q_hyb_sr"] == "V_HYB_SR"


def test_gw_init_restart_unwind_releases_qhostspill_qdiskspill_and_device_arrays(monkeypatch, tmp_path):
    """On restart failure, ``_prepare_restart_isdf`` releases ``QHostSpill`` AND device ``jax.Array``
    buffers (not only ``is_disk_spill``) for ``V_qmunu``, ``V_q_scr``, and ``V_q_hyb_sr``.
    """
    from common import collectives as coll
    from gw import gw_init as gi

    mesh = _mesh_1x1()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))

    # Create real QHostSpill (for V_qmunu), real jax.Array (for V_q_scr), and wrapped QHostSpill (for V_q_hyb_sr)
    v_host = coll.spill_to_q_host(
        jax.device_put(np.ones((2, 4, 4), dtype=np.complex128), sh_3d),
        delete=True,
    )
    v_dev = jax.device_put(np.ones((2, 4, 4), dtype=np.complex128) * 2.0, sh_3d)
    assert v_host.slot_valid(0) and v_host.slot_valid(1)
    assert not v_dev.is_deleted()

    monkeypatch.setattr(gi, "_should_use_lazy_disk_v_restart", lambda *a, **k: False)
    monkeypatch.setattr(gi, "_should_return_v_host_spill_restart", lambda *a, **k: True)
    monkeypatch.setattr(gi, "is_split_screened_coulomb", lambda *a, **k: True)
    from file_io import qp_wfn as qpw_mod
    monkeypatch.setattr(
        qpw_mod, "authenticate_restart_qp_state_source_for_wfn",
        lambda **k: (SimpleNamespace(), "fp_bind"),
    )
    rs_stub = SimpleNamespace(V_qmunu_scr=SimpleNamespace(values=v_dev), bare_lr_channels=None)
    monkeypatch.setattr(
        gi, "_read_authenticated_restart",
        lambda *a, **k: (rs_stub, "z_rcpt", SimpleNamespace(values=v_host)),
    )

    def _boom(*a, **k):
        raise RuntimeError("injected restart failure after loading V")

    monkeypatch.setattr(gi, "_restart_charge_basis", _boom)

    cfg = SimpleNamespace(bispinor=False, head=SimpleNamespace(mc_average_placement="off"))
    meta = SimpleNamespace(sys_dim=3, kgrid=(1, 1, 1), fft_grid=(4, 4, 4))

    with pytest.raises(RuntimeError, match="injected restart failure"):
        gi._prepare_restart_isdf(
            WavefunctionBasisReceipt=object,
            _basis_band_interval=lambda *a: (0, 4),
            _to_run_order=lambda x: x,
            band_slices=SimpleNamespace(),
            basis_T=None,
            centroid_indices=None,
            cfg=cfg,
            charge_basis_receipt=None,
            mesh_xy=mesh,
            meta=meta,
            photon_g0_vectors=None,
            print0=lambda *a, **k: None,
            sym=SimpleNamespace(),
            tensors_filename=str(tmp_path / "gw_restart.h5"),
            tmp_dir=str(tmp_path),
            transverse_basis_receipt=None,
            wfn=SimpleNamespace(),
        )

    # Both non-disk buffers MUST be released!
    assert not v_host.slot_valid(0) and not v_host.slot_valid(1)
    assert v_dev.is_deleted()


def test_gw_init_vq_host_budget_per_device_units_and_no_except_swallow(monkeypatch):
    """``_vq_host_budget_per_device`` converts per-process bytes to per-device bytes and propagates errors."""
    from common import gpu_utils
    from gw import gw_init as gi

    mesh_4 = SimpleNamespace(local_devices=[object(), object(), object(), object()])
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.9: 400.0e9 * frac)
    assert gi._vq_host_budget_per_device(mesh_4, fraction=0.80) == pytest.approx(80.0e9)

    mesh_1 = SimpleNamespace(local_devices=[object()])
    assert gi._vq_host_budget_per_device(mesh_1, fraction=0.80) == pytest.approx(320.0e9)

    def _collective_boom(frac=0.9):
        raise RuntimeError("collective failed")

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", _collective_boom)
    with pytest.raises(RuntimeError, match="collective failed"):
        gi._vq_host_budget_per_device(mesh_4, fraction=0.80)

    # Confirm _prepare_fresh_isdf no longer has a swallowing except Exception around host_bytes_per_process
    src = inspect.getsource(gi._prepare_fresh_isdf)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            has_swallowing_exc = any(
                (h.type is None or (isinstance(h.type, ast.Name) and h.type.id == "Exception"))
                for h in node.handlers
            )
            if has_swallowing_exc:
                body_txt = "\n".join(ast.unparse(s) for s in node.body)
                assert "host_bytes_per_process" not in body_txt
                assert "_vq_host_budget_per_device" not in body_txt


def test_gw_init_unwind_isdf_resources_deduplicates_and_isolates_errors():
    """Deduplicated ``_unwind_isdf_resources`` closes unique ZStores once and continues past cleanup errors."""
    from gw.gw_init import _unwind_isdf_resources

    events: list[str] = []

    class _ZStore:
        def __init__(self, tag, fail=False):
            self.tag = tag
            self.fail = fail

        def close(self):
            events.append(f"close:{self.tag}")
            if self.fail:
                raise RuntimeError("close fail")

    class _Ppsi:
        def __init__(self, tag):
            self.tag = tag

        def release(self):
            events.append(f"release:{self.tag}")

    zs_shared = _ZStore("shared", fail=True)
    zs_other = _ZStore("other")
    zeta_p = _ZStore("zeta_path")
    mesh = _mesh_1x1()
    arr = jax.device_put(np.ones((2, 2), dtype=np.complex128), NamedSharding(mesh, P()))

    _unwind_isdf_resources(
        zstores=(zs_shared,),
        chunk_boxes=(
            {"precomputed_zstores": {0: zs_shared, 1: zs_other}, "parent_psi": _Ppsi("p1")},
            None,
        ),
        zeta_path=zeta_p,
        v_tensors=(SimpleNamespace(values=arr), SimpleNamespace(values=arr)),
        context="unit_test",
    )
    assert events == ["close:shared", "close:other", "release:p1", "close:zeta_path"]
    assert arr.is_deleted()


# =============================================================================
# 4. isdf_fitting: spilled parent_psi + _fut_pre cleanup, Tier-3 slab cleanup,
#    zero raw make_array_from_callback & Rule 7B ratchet burned
# =============================================================================


def test_isdf_fitting_spilled_parent_psi_and_precompiled_future_cleanup():
    """``_SpilledParentPsiG.release()`` and ``_release_fit_channels_and_zstores`` release spilled
    ``parent_psi`` AND cancel/drain ``_compile_ahead`` futures without touching unspilled caller inputs.
    """
    from common.psi_G_store import ParentPsiG
    from gw.gw_init import spill_parent_psi_g
    from gw.isdf_fitting import _release_fit_channels_and_zstores

    mesh = _mesh_1x1()
    sh_g = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    psi_g = jax.device_put(np.ones((1, 2, 1, 4), dtype=np.complex128), sh_g)
    parent = ParentPsiG(psi_g, None, jnp.zeros((1, 4), dtype=jnp.int32), np.zeros((1, 3)), (0, 2), None)
    spilled = spill_parent_psi_g(parent)
    assert spilled._spill is not None

    # Create two futures: one pending/cancellable and one actively running on a worker thread.
    gate = threading.Event()
    started = threading.Event()
    finished = threading.Event()

    def _running_task():
        started.set()
        gate.wait(timeout=2.0)
        finished.set()
        return "done"

    pending_fut: Future = Future()
    with ThreadPoolExecutor(max_workers=1) as pool:
        running_fut = pool.submit(_running_task)
        assert started.wait(timeout=2.0)
        # Release gate asynchronously after 20 ms so _drain_precompiled_futures waits for completion
        t_rel = threading.Timer(0.02, gate.set)
        t_rel.start()
        try:
            precompiled = {
                (1, 1): ("mb", 1, 1, {}, None, pending_fut),
                (2, 1): ("mb", 1, 1, {}, None, running_fut),
            }
            _release_fit_channels_and_zstores(
                [],
                None,
                precompiled_route_g=precompiled,
                parent_psi=spilled,
                parent_psi_spilled=True,
            )
        finally:
            t_rel.cancel()
            gate.set()

    assert precompiled == {}
    assert pending_fut.cancelled()
    assert finished.is_set()
    assert spilled._spill is None
    with pytest.raises(RuntimeError, match="already consumed"):
        spilled.restore()

    # Restored ParentPsiG owned by spill is also deleted when parent_psi_spilled=True,
    # while caller-owned unspilled ParentPsiG is untouched when parent_psi_spilled=False.
    psi_restored = jax.device_put(np.ones((1, 2, 1, 4), dtype=np.complex128), sh_g)
    restored = ParentPsiG(psi_restored, None, jnp.zeros((1, 4), dtype=jnp.int32), np.zeros((1, 3)), (0, 2), None)
    _release_fit_channels_and_zstores(
        [], None, parent_psi=None, parent_psi_for_fit=restored, parent_psi_spilled=True,
    )
    assert psi_restored.is_deleted()

    psi_caller = jax.device_put(np.ones((1, 2, 1, 4), dtype=np.complex128), sh_g)
    caller_p = ParentPsiG(psi_caller, None, jnp.zeros((1, 4), dtype=jnp.int32), np.zeros((1, 3)), (0, 2), None)
    _release_fit_channels_and_zstores(
        [], None, parent_psi=caller_p, parent_psi_for_fit=caller_p, parent_psi_spilled=False,
    )
    assert not psi_caller.is_deleted()
    psi_caller.delete()


def test_isdf_fitting_release_tier3_slab_handles_arrays_tuples_dicts_and_aliasing():
    """``_release_tier3_slab`` handles host dicts, device ``jax.Array``s, nested tuples/lists, and aliasing."""
    from gw.isdf_fitting import _release_tier3_slab

    mesh = _mesh_1x1()
    sh = NamedSharding(mesh, P())
    a = jax.device_put(np.ones((2, 2), dtype=np.complex128), sh)
    b = jax.device_put(np.ones((2, 2), dtype=np.complex128) * 2.0, sh)
    c = jax.device_put(np.ones((2, 2), dtype=np.complex128) * 3.0, sh)

    # Aliasing guard: releasing (a, b, b) with keep=(a,) deletes b once and keeps a alive!
    _release_tier3_slab((a, b, b), keep=(a,))
    assert not a.is_deleted()
    assert b.is_deleted()

    # Dict slab clears dict and deletes non-kept array values while sparing kept values.
    d = {"x": a, "y": c}
    _release_tier3_slab(d, keep=(a,))
    assert d == {}
    assert not a.is_deleted()
    assert c.is_deleted()

    # Final release deletes a; calling again is idempotent.
    _release_tier3_slab(a)
    assert a.is_deleted()
    _release_tier3_slab(a)


def test_isdf_fitting_symmetric_tier3_device_passes_deletes_conj_temps_and_slabs(monkeypatch):
    """Symmetric Tier-3 ``device_passes`` deletes ``_conj_donate_program`` outputs and ``psi_a``/``psi_b``."""
    from gw import isdf_fitting as ifit
    from common import psi_G_store as pgs_mod

    mesh = _mesh_1x1()
    sh_g = NamedSharding(mesh, P(None, None, None, ("x", "y")))

    conj_outputs: list[jax.Array] = []
    seen_psi_a: list[jax.Array] = []
    seen_psi_b: list[jax.Array] = []

    orig_conj = ifit._conj_donate_program

    def spy_conj_program(m):
        fn = orig_conj(m)

        def _wrapped(arr):
            out = fn(arr)
            conj_outputs.append(out)
            return out

        return _wrapped

    monkeypatch.setattr(ifit, "_conj_donate_program", spy_conj_program)

    def fake_load_parent_psi_G(**kw):
        b0, b1 = kw["band_range"]
        if kw["placement"] == "none":
            # Emit one chunk per block via on_g_chunk for diagonal passes
            if kw.get("on_g_chunk") is not None:
                for lo in range(b0, b1, 2):
                    wc = min(2, b1 - lo)
                    chunk = jax.device_put(np.ones((1, wc, 1, 4), dtype=np.complex128), sh_g)
                    kw["on_g_chunk"](lo, wc, [chunk])
            return SimpleNamespace(faces=None, extra_faces=())
        arr = jax.device_put(np.ones((1, b1 - b0, 1, 4), dtype=np.complex128), sh_g)
        return SimpleNamespace(psi_G=arr)

    monkeypatch.setattr(pgs_mod, "load_parent_psi_G", fake_load_parent_psi_G)

    class _FakeRunner:
        def __init__(self, **kw):
            self.resolved_plan = SimpleNamespace(placement="host", store_bytes=0)
            self.stores = {0: "ZSTORE"}

        def run_pass(self, *, l_len, r_len, psi_l, psi_r, diag, **kw):
            if not diag:
                seen_psi_a.append(psi_l)
                seen_psi_b.append(psi_r)
                assert not psi_l.is_deleted()
                assert not psi_r.is_deleted()

        def take_stores(self):
            return self.stores

        def close(self):
            pass

    monkeypatch.setattr(ifit, "_Tier3ChannelRunner", _FakeRunner)

    from common import stage_plan as sp_mod
    monkeypatch.setattr(
        sp_mod, "ensure_stage_plan",
        lambda *a, **k: SimpleNamespace(entry_room_bytes=1 << 30, host_budget_bytes=1 << 30),
    )

    k_unfold_plan = SimpleNamespace(n_parent=1)
    wfn = SimpleNamespace(
        nkpts=1,
        nspinor=1,
        ngkmax=4,
        nbands=4,
        box_index=lambda k="ibz": np.zeros((1, 4), dtype=np.int32),
        release_read_staging=lambda: None,
    )
    meta = SimpleNamespace(
        nspinor=1,
        nk_tot=1,
        kgrid=(1, 1, 1),
        fft_grid=(4, 4, 4),
        n_rmu=2,
        n_rmu_padded=2,
        mu_basis=SimpleNamespace(lattice=(2, 2, 2), n_packed=2),
    )
    plan = SimpleNamespace(
        source="device_passes",
        r_passes=2,
        nb_l_car=2,
        nb_r_car=2,
        wfn_chunk=2,
        band_chunk=2,
        g_tile=4,
        c=1,
        n_blk=1,
        host_budget_bytes=1 << 30,
        budget_bytes=1 << 30,
    )

    out = ifit.stream_parent_psi_and_zstores(
        wfn=wfn,
        meta=meta,
        centroid_indices=np.array([0, 1], dtype=np.int32),
        mesh_xy=mesh,
        plan=plan,
        k_unfold_plan=k_unfold_plan,
        band_range_read=(0, 4),
        band_range_left=(0, 4),
        band_range_right=(0, 4),
        vertices=(0,),
        vertex_terms=((1.0,),),
        q_irr_full_idx=np.array([0], dtype=np.int32),
        q_neg_idx=None,
        q_frac=np.zeros((1, 3), dtype=np.float64),
        sphere_idx=np.zeros((1, 4), dtype=np.int32),
        ngk_per_q=np.array([4], dtype=np.int32),
        gvec_components=np.zeros((1, 4, 3), dtype=np.int32),
        scratch_dir="/tmp",
        r_pass_splits=[(0, 2), (2, 4)],
        print_fn=lambda *a, **k: None,
    )
    assert out.zstores == {0: "ZSTORE"}
    # 2 diagonal chunks + 1 off-diagonal pair (pa, pb) = 4 conj outputs; ALL must be deleted!
    assert len(conj_outputs) == 4
    assert all(arr.is_deleted() for arr in conj_outputs), "temporary _conj_donate_program output leaked!"
    assert len(seen_psi_a) == 1 and len(seen_psi_b) == 1
    assert seen_psi_a[0].is_deleted(), "symmetric Tier-3 device_passes leaked psi_a!"
    assert seen_psi_b[0].is_deleted(), "symmetric Tier-3 device_passes leaked psi_b!"

    # Also verify exception inside off-diagonal run_pass still deletes psi_a, psi_b, and conj outputs!
    conj_outputs.clear()
    seen_psi_a.clear()
    seen_psi_b.clear()

    class _BoomRunner(_FakeRunner):
        def run_pass(self, *, l_len, r_len, psi_l, psi_r, diag, **kw):
            if not diag:
                seen_psi_a.append(psi_l)
                seen_psi_b.append(psi_r)
                raise RuntimeError("injected off-diagonal pass failure")

    monkeypatch.setattr(ifit, "_Tier3ChannelRunner", _BoomRunner)
    with pytest.raises(RuntimeError, match="injected off-diagonal pass failure"):
        ifit.stream_parent_psi_and_zstores(
            wfn=wfn,
            meta=meta,
            centroid_indices=np.array([0, 1], dtype=np.int32),
            mesh_xy=mesh,
            plan=plan,
            k_unfold_plan=k_unfold_plan,
            band_range_read=(0, 4),
            band_range_left=(0, 4),
            band_range_right=(0, 4),
            vertices=(0,),
            vertex_terms=((1.0,),),
            q_irr_full_idx=np.array([0], dtype=np.int32),
            q_neg_idx=None,
            q_frac=np.zeros((1, 3), dtype=np.float64),
            sphere_idx=np.zeros((1, 4), dtype=np.int32),
            ngk_per_q=np.array([4], dtype=np.int32),
            gvec_components=np.zeros((1, 4, 3), dtype=np.int32),
            scratch_dir="/tmp",
            r_pass_splits=[(0, 2), (2, 4)],
            print_fn=lambda *a, **k: None,
        )
    assert len(conj_outputs) == 4 and all(arr.is_deleted() for arr in conj_outputs)
    assert len(seen_psi_a) == 1 and seen_psi_a[0].is_deleted()
    assert len(seen_psi_b) == 1 and seen_psi_b[0].is_deleted()


def test_isdf_fitting_zero_raw_make_array_and_rule_7b_ratchet_burned():
    """``src/gw/isdf_fitting.py`` has 0 raw ``make_array_from_*`` calls and 0 Rule 7B hits."""
    import importlib.util
    import sys

    def _load(rel_path: str, name: str):
        spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    t10 = _load("tools/lint/test_internal_imports_and_callbacks_lint.py", "t10_lint")
    t7 = _load("tools/lint/test_solver_and_error_hygiene_lint.py", "t7_lint")

    isdf_path = _REPO_ROOT / "src/gw/isdf_fitting.py"
    src = isdf_path.read_text(encoding="utf-8")
    summary = t10._analyze_source(src, "src/gw/isdf_fitting.py", "gw.isdf_fitting", False)
    assert summary.raw_make_array_calls == [], f"Unexpected raw make_array calls: {summary.raw_make_array_calls}"
    assert summary.callback_hazards == []

    assert "src/gw/isdf_fitting.py" not in t7._RULE_7B_RATCHET
    assert t7.scan_bare_except_pass(src, "src/gw/isdf_fitting.py") == []
