"""Wave 24J unit tests (P=4 CPU):
- Canonical Coulomb all-q validation ``"parents"`` zero-unfold fallback route
  under tight room and ``ModuleDoesNotFit``, multiplicity-weighted NaN/Inf
  parity, warning/no-warning reciprocity semantics, ``LORRAX_SANITY=strict``
  refusal to skip full-BZ unfold, and ``_finalize_vq_views`` guard.
- Hoisted ``_prepare_oneshot_host_staging`` spilling ``V_q`` to ``QHostSpill``
  right after ``sigma.exchange`` (clearing ``isdf.V_qmunu``), Stage-2 guard in
  ``_prepare_oneshot_response``, ``_persist_screening`` releasing
  ``W_by_role["_gamma_rows"]``, and ``_finalize_oneshot_host_staging_v``
  cleanup.
- Retirement of legacy Route-G ``io_callback`` helpers while retaining
  ``route_g_band_chunk_widths(..., psi_source='host')`` and streaming restore
  in ``ZetaG._contract_v_face_1q_host``.
"""
from __future__ import annotations

import gc
import inspect
import logging
import weakref
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _make_qirr_op(mesh, *, n: int = 32, nq: int = 12, nq_irr: int = 4, seed: int = 2400):
    from common.collectives import device_put_process_local
    from symmetry_maps import QirrOperator, QirrTables

    rng = np.random.default_rng(seed)
    face = NamedSharding(mesh, P(None, "x", "y"))
    parents = np.zeros((nq_irr, n, n), np.complex128)
    for p_i in range(nq_irr):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        parents[p_i] = a @ a.conj().T
    parents[0] = parents[0].real
    perm = np.tile(np.arange(n, dtype=np.int32), (4, 1))
    perm[1] = np.roll(np.arange(n, dtype=np.int32), 5)
    perm[3] = perm[1]
    wraps = np.zeros((4, n, 3), np.int64)
    wraps[1] = rng.integers(-1, 2, (n, 3))
    wraps[3] = wraps[1]
    irr = np.zeros(nq, np.int32)
    sym = np.zeros(nq, np.int32)
    irr[1:nq_irr] = np.arange(1, nq_irr)
    for r in range(1, nq // 2 + 1):
        if r >= nq_irr:
            irr[r], sym[r] = 1 + (r % (nq_irr - 1)), 1
        irr[nq - r], sym[nq - r] = irr[r], sym[r] + 2
    qpts = rng.uniform(-0.5, 0.5, (nq_irr, 3))
    qpts[0] = 0.0
    tables = QirrTables(irr, sym, qpts, perm, wraps, 2)
    return QirrOperator.from_tables(device_put_process_local(parents, face), tables)


def test_canonical_coulomb_parents_fallback_parity_and_warnings(mesh_2x2, monkeypatch, caplog):
    from common import sanity
    from common.collectives import device_put_process_local, gather_to_host
    from common.gpu_utils import device_budget_bytes
    from gw import gw_init, gw_init_vcoul
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    device_budget_bytes()
    mesh = mesh_2x2
    op = _make_qirr_op(mesh, n=32, nq=12, nq_irr=4, seed=2401)
    # Inject distinct defects on two parents with known multiplicities so
    # both n_bad > n_nan and exact multiplicity weighting are verified.
    vals_np = np.asarray(gather_to_host(op.values)).copy()
    vals_np[1, 2, 3] = np.nan + 1j * np.inf
    vals_np[2, 5, 7] = np.inf + 0.0j
    bad_op = op.with_values(device_put_process_local(vals_np, op.values.sharding))

    # Ground truth: exact multiplicity weighting of parent defects & full-BZ max_abs.
    mult = np.bincount(np.asarray(bad_op.irr_idx, dtype=np.int64), minlength=vals_np.shape[0])
    full = np.asarray(gather_to_host(bad_op.unfold(mesh)))
    fin = np.isfinite(full.real) & np.isfinite(full.imag)
    exp_bad = int(mult[1] + mult[2])
    exp_nan = int(mult[1])
    exp_max = float(np.max(np.where(fin, np.abs(full), 0.0)))
    assert exp_bad == int((~fin).sum())
    assert exp_bad > exp_nan > 0

    # AOT footprint of _parent_finite_stats_program must be O(1) (< 1 MB, tiny output).
    p_prog = gw_init._parent_finite_stats_program(mesh)
    ma = p_prog.lower(bad_op.values).compile().memory_analysis()
    assert ma.temp_size_in_bytes < 1 << 20
    assert ma.output_size_in_bytes <= 128

    # Force tight room so route 1 exceeds room while "parents" fits.
    orig_parent_prog = gw_init._parent_finite_stats_program
    parent_calls = []

    def _spy_parent_prog(m):
        parent_calls.append(m)
        return orig_parent_prog(m)

    monkeypatch.setattr(gw_init_vcoul, "_parent_finite_stats_program", _spy_parent_prog)
    monkeypatch.setattr(memory, "room", lambda *a, **kw: 256)

    with sanity.forced_level("warn"):
        with caplog.at_level(logging.WARNING, logger="gw.gw_init"):
            caplog.clear()
            stats, pair, gamma, tr, herm = gw_init._canonical_coulomb_stats(
                bad_op, (12, 1, 1), reciprocity=True,
                return_gamma_checks=True, return_gamma=False,
            )
        assert len(parent_calls) == 1
        assert gamma is None
        assert pair is None
        assert stats[:2] == (exp_bad, exp_nan)
        assert stats[3] == full.size
        np.testing.assert_allclose(stats[2], exp_max, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(tr, float(np.trace(full[0]).real), rtol=1e-13)
        np.testing.assert_allclose(
            herm[0], float(np.max(np.abs(full[0] - full[0].conj().T))),
            rtol=1e-13, atol=1e-14,
        )
        assert any("reciprocity" in rec.message for rec in caplog.records)

        # reciprocity=False: still takes "parents", returns pair=(0.0, 0.0) with NO warning.
        with caplog.at_level(logging.WARNING, logger="gw.gw_init"):
            caplog.clear()
            stats_nr, pair_nr, _ = gw_init._canonical_coulomb_stats(
                bad_op, (12, 1, 1), reciprocity=False, return_gamma=False,
            )
        assert len(parent_calls) == 2
        assert pair_nr == (0.0, 0.0)
        assert stats_nr == stats
        assert not caplog.records

    # Weakref hygiene: fallback must never retain bad_op.values.
    ref = weakref.ref(bad_op.values)
    del bad_op, full
    jax.effects_barrier()
    gc.collect()
    assert ref() is None


def test_canonical_coulomb_strict_never_uses_parents_and_finalize_guard(mesh_2x2, monkeypatch):
    from common import sanity
    from common.collectives import device_put_process_local, gather_to_host
    from common.gpu_utils import device_budget_bytes
    from gw import gw_init, gw_init_vcoul
    from lxkit import memory
    from runtime.aot_memory import ModuleDoesNotFit

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    device_budget_bytes()
    mesh = mesh_2x2
    op = _make_qirr_op(mesh, n=32, nq=12, nq_irr=4, seed=2402)
    full = np.asarray(gather_to_host(op.unfold(mesh)))
    neg = (-np.arange(12)) % 12
    exp_pair = (float(np.max(np.abs(full - np.conj(full[neg])))), float(np.max(np.abs(full))))

    orig_parent_prog = gw_init._parent_finite_stats_program
    parent_calls = []

    def _spy_parent_prog(m):
        parent_calls.append(m)
        return orig_parent_prog(m)

    monkeypatch.setattr(gw_init_vcoul, "_parent_finite_stats_program", _spy_parent_prog)

    # 1. Generous room: route 1 fits -> zero compile/call of _parent_finite_stats_program.
    monkeypatch.setattr(memory, "room", lambda *a, **kw: 1 << 30)
    with sanity.forced_level("warn"):
        _, pair_ok, _ = gw_init._canonical_coulomb_stats(op, (12, 1, 1), return_gamma=False)
    assert len(parent_calls) == 0
    np.testing.assert_allclose(pair_ok, exp_pair, rtol=1e-13, atol=1e-14)

    # 2. Tight room under strict: NEVER takes "parents", runs full-BZ reciprocity.
    monkeypatch.setattr(memory, "room", lambda *a, **kw: 256)
    with sanity.forced_level("strict"):
        stats_s, pair_s, _ = gw_init._canonical_coulomb_stats(op, (12, 1, 1), return_gamma=False)
    assert len(parent_calls) == 0
    assert stats_s[:2] == (0, 0)
    np.testing.assert_allclose(pair_s, exp_pair, rtol=1e-13, atol=1e-14)

    # 3. _finalize_vq_views with QirrOperator under tight room must NOT fall back to
    #    sanity.check_q_conjugate_reciprocity when pair is None, whereas dense V_q MUST.
    rep = NamedSharding(mesh, P())
    g0 = device_put_process_local(np.ones((32,), dtype=np.complex128), rep)
    meta = SimpleNamespace(kgrid=(12, 1, 1))
    reciprocity_calls = []

    def _spy_reciprocity(label, arr, kgrid, **kw):
        reciprocity_calls.append((label, type(arr).__name__))
        return True

    monkeypatch.setattr(sanity, "check_q_conjugate_reciprocity", _spy_reciprocity)
    with sanity.forced_level("warn"):
        gw_init._finalize_vq_views(g0, op, None, meta, None, lambda *_a, **_kw: None)
        assert reciprocity_calls == []
        dense_v = device_put_process_local(full, op.values.sharding)
        gw_init._finalize_vq_views(g0, dense_v, None, meta, None, lambda *_a, **_kw: None)
        assert len(reciprocity_calls) == 1

    # 4. ModuleDoesNotFit on route 1: falls back to "parents" under warn, re-raises under strict.
    def _boom_full(*_a, **_kw):
        raise ModuleDoesNotFit("simulated OOM on full-BZ unfold")

    monkeypatch.setattr(gw_init_vcoul, "_canonical_coulomb_stats_program", _boom_full)
    with sanity.forced_level("warn"):
        stats_f, pair_f, _ = gw_init._canonical_coulomb_stats(op, (12, 1, 1), return_gamma=False)
        assert pair_f is None
        assert stats_f[:2] == (0, 0)
        assert len(parent_calls) >= 1
    with sanity.forced_level("strict"):
        with pytest.raises(ModuleDoesNotFit):
            gw_init._canonical_coulomb_stats(op, (12, 1, 1), return_gamma=False)


@pytest.mark.parametrize("mode_name", ["GN_PPM", "HL_PPM"])
def test_prepare_oneshot_host_staging_spills_vq_and_clears_isdf(mesh_2x2, monkeypatch, mode_name):
    from common import collectives
    from gw import gw_jax, ppm_pipeline, screening, sigma_dispatch
    from gw.gw_config import ComputeMode, QPSolver
    from symmetry_maps import QirrOperator

    mesh = mesh_2x2
    mode = getattr(ComputeMode, mode_name)
    op = _make_qirr_op(mesh, n=16, nq=6, nq_irr=3, seed=2403)
    expected_v = np.asarray(collectives.gather_to_host(op.values))
    isdf = SimpleNamespace(V_qmunu=op, head_channel=None, mu_bases=None)
    config = SimpleNamespace(
        do_G0=False,
        bispinor=False,
        write_restart_tensors=False,
        screening=SimpleNamespace(diagrams="w_rpa", source="compute"),
    )
    meta = SimpleNamespace(n_rmu=16, nk_tot=6)

    seen_live_v = []

    def _fake_plan(*_a, **_kw):
        return SimpleNamespace(mode="host_staged", dyson_tier=1)

    def _fake_bare_x(_wfns, v_in, _meta, _mesh, **_kw):
        # V_q must still be live on device during sigma.exchange, BEFORE spill.
        assert not isinstance(getattr(v_in, "values", v_in), collectives.QHostSpill)
        seen_live_v.append(True)
        return (jnp.ones((2, 4, 4), dtype=jnp.complex128), None)

    monkeypatch.setattr(screening, "screening_host_staging_plan_for_run", _fake_plan)
    monkeypatch.setattr(sigma_dispatch, "compute_bare_exchange_channel", _fake_bare_x)
    monkeypatch.setattr(gw_jax, "uses_static_photon_response", lambda _c: False)
    monkeypatch.setattr(gw_jax, "driver_persists_w0", lambda _m, _c: False)
    monkeypatch.setattr(ppm_pipeline, "observing_window_source", lambda: False)

    V_out, pre_sx, plan, rel_v, rel_w0, cohsex_op = gw_jax._prepare_oneshot_host_staging(
        V_q=op, bispinor_v_q_path=None, config=config, do_screened=True,
        head_resolver=None, isdf=isdf, mesh_xy=mesh, meta=meta, mode=mode,
        oneshot_occupation_state=None, qp_solver=QPSolver.ONE_SHOT_DFT, sym=None,
        tensors_filename="/nonexistent/tensors.h5", wfns_screening=None,
        wfns_sigma=None, wfns_transverse=None,
    )
    assert seen_live_v == [True]
    assert plan.mode == "host_staged"
    assert rel_v is True
    assert rel_w0 is True
    assert cohsex_op is None
    assert pre_sx is not None and pre_sx[1] is None
    assert isdf.V_qmunu is None
    assert isinstance(V_out, QirrOperator)
    assert isinstance(V_out.values, collectives.QHostSpill)
    restored = np.asarray(collectives.gather_to_host(
        collectives.restore_q_host_spill(V_out.values, consume=False)))
    np.testing.assert_array_equal(restored, expected_v)

    # _finalize_oneshot_host_staging_v releases any remaining QHostSpill slices and returns None.
    fin_v = gw_jax._finalize_oneshot_host_staging_v(
        V_out, isdf, {"ppm_prefitted": object()}, release_v=True, cohsex_v_host_op=None,
    )
    assert fin_v is None
    assert collectives.q_host_spill_nbytes(V_out.values) == 0


def test_persist_screening_pops_and_clears_gamma_rows_and_stage2_guard(mesh_2x2, monkeypatch):
    from common import collectives
    from gw import gw_jax, gw_output, ppm_pipeline, restart_q_storage, tangential_screening
    from gw.gw_config import ComputeMode, QPSolver, ScreeningDiagrams
    from symmetry_maps import QirrOperator

    mesh = mesh_2x2
    face = NamedSharding(mesh, P(None, "x", "y"))
    arr = collectives.device_put_process_local(
        np.ones((3, 8, 8), dtype=np.complex128), face)
    w0_spill = collectives.spill_to_q_host(arr, delete=False)
    g_static = collectives.HostSpill(
        shape=(1, 8, 8), sharding=face,
        shards=[(dev, np.ones((1, 4, 4), dtype=np.complex128)) for dev in mesh.local_devices],
    )
    g_probe = collectives.HostSpill(
        shape=(1, 8, 8), sharding=face,
        shards=[(dev, np.ones((1, 4, 4), dtype=np.complex128)) for dev in mesh.local_devices],
    )
    W_by_role = {
        "ppm_prefitted": object(),
        "static": QirrOperator.whole_zone(w0_spill),
        "_gamma_rows": {"static": g_static, "probe": g_probe},
    }
    config = SimpleNamespace(
        screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA),
    )

    monkeypatch.setattr(gw_jax, "_load_deps", lambda: None)
    monkeypatch.setattr(gw_output, "stamp_w0_route", lambda *_a, **_kw: None)
    monkeypatch.setattr(gw_jax, "driver_persists_w0", lambda *_a, **_kw: False)
    monkeypatch.setattr(tangential_screening, "release_coulomb_cache", lambda: None)
    monkeypatch.setattr(restart_q_storage, "take_pre_unfold", lambda *_a, **_kw: None)
    monkeypatch.setattr(restart_q_storage, "take_lr_channels", lambda: None)
    monkeypatch.setattr(restart_q_storage, "clear_bare_lr_channels", lambda: None)
    monkeypatch.setattr(ppm_pipeline, "release_cusolvermp_workspace", lambda *_a, **_kw: None)

    gw_jax._persist_screening(
        None, W_by_role, None, config, None, mesh, None, ComputeMode.GN_PPM,
        lambda *_a: None, QPSolver.ONE_SHOT_DFT, None, "/nonexistent/tensors.h5",
    )
    assert "_gamma_rows" not in W_by_role
    assert "static" not in W_by_role
    assert len(g_static.shards) == 0
    assert len(g_probe.shards) == 0
    assert collectives.q_host_spill_nbytes(w0_spill) == 0

    # Stage 2 open guard: when Stage 2 is already open before _prepare_oneshot_response
    # (with do_screened=True), it must NOT be opened a second time; when stages.current
    # is None, it MUST open Stage 2 once.
    open_calls = []

    class _FakeStages:
        one_shot = True

        def __init__(self, current):
            self.current = current

        def open(self, *args, **kwargs):
            open_calls.append((args, kwargs))
            self.current = object()
            return self.current

    monkeypatch.setattr(
        gw_jax, "build_static_quadrature",
        lambda *_a, **_kw: (SimpleNamespace(node_count=1, tau=np.array([1.0])), 0.0),
    )
    monkeypatch.setattr(gw_jax.quadrature_log, "record_minimax", lambda *_a, **_kw: None)
    monkeypatch.setattr(gw_jax, "folds_scalar_head", lambda *_a, **_kw: False)
    from gw import production_report
    monkeypatch.setattr(production_report, "log_chi_rules", lambda *_a, **_kw: None)
    cfg_screened = SimpleNamespace(
        minimax_config=SimpleNamespace(target_error=1e-4),
        screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA, source="compute"),
    )
    gw_jax._prepare_oneshot_response(
        config=cfg_screened, do_screened=True, input_dir=".", material_class="semiconductor",
        mesh_xy=mesh, meta=SimpleNamespace(), mode=ComputeMode.GN_PPM,
        print0=lambda *_a: None, qp_solver=QPSolver.ONE_SHOT_DFT,
        wfn=None, wfns=None, wfns_sigma=None, stages=_FakeStages(current=object()),
    )
    assert open_calls == []
    gw_jax._prepare_oneshot_response(
        config=cfg_screened, do_screened=True, input_dir=".", material_class="semiconductor",
        mesh_xy=mesh, meta=SimpleNamespace(), mode=ComputeMode.GN_PPM,
        print0=lambda *_a: None, qp_solver=QPSolver.ONE_SHOT_DFT,
        wfn=None, wfns=None, wfns_sigma=None, stages=_FakeStages(current=None),
    )
    assert len(open_calls) == 1 and open_calls[0][0][0] == 2

    # Verify _prepare_oneshot_response opens Stage 2 once and runs
    # _prepare_oneshot_host_staging BEFORE build_static_quadrature / gw.head_dft.
    events = []

    def _spy_quad(*_a, **_kw):
        events.append("quad")
        return (SimpleNamespace(node_count=1, tau=np.array([1.0])), 0.0)

    def _spy_stage(*_a, **_kw):
        events.append("host_staging")
        return ("spilled_vq", None, None, False, False, None)

    monkeypatch.setattr(gw_jax, "build_static_quadrature", _spy_quad)
    monkeypatch.setattr(gw_jax, "_prepare_oneshot_host_staging", _spy_stage)
    res_staged = gw_jax._prepare_oneshot_response(
        config=cfg_screened, do_screened=True, input_dir=".", material_class="semiconductor",
        mesh_xy=mesh, meta=SimpleNamespace(), mode=ComputeMode.GN_PPM,
        print0=lambda *_a: None, qp_solver=QPSolver.ONE_SHOT_DFT,
        wfn=None, wfns=None, wfns_sigma=None, stages=_FakeStages(current=None),
        host_staging_inputs=dict(
            V_q=None, bispinor_v_q_path=None, head_resolver=None,
            isdf=None, sym=None, tensors_filename=None,
            wfns_screening=None, wfns_transverse=None,
        ),
    )
    assert events == ["host_staging", "quad"]
    assert res_staged[-1][0] == "spilled_vq"
    src_resp = inspect.getsource(gw_jax._prepare_oneshot_response)
    assert src_resp.index("_prepare_oneshot_host_staging(") < src_resp.index("build_dft_head_response(")


def test_legacy_io_callback_retired_and_streaming_restore_wired():
    from isdf import zeta_mubatch as zmb

    for removed in (
        "_HOST_PSI_REGISTRY",
        "_HOST_PSI_NEXT_ID",
        "register_host_psi_reader",
        "unregister_host_psi_reader",
        "_dispatch_host_psi",
        "make_host_psi_reader",
    ):
        assert not hasattr(zmb, removed), f"legacy helper {removed} should be retired"

    sig = inspect.signature(zmb.make_route_g_kernel)
    for removed_kw in ("psi_source", "psi_local_shape", "psi_r_local_shape"):
        assert removed_kw not in sig.parameters

    # route_g_band_chunk_widths must KEEP psi_source='host' (used by RouteGHostPipeline).
    w_res = zmb.route_g_band_chunk_widths(
        n_pc=2, ns=2, b=16, ngk_l=200_000, nb_tot=5_000, psi_source="resident")
    w_host = zmb.route_g_band_chunk_widths(
        n_pc=2, ns=2, b=16, ngk_l=200_000, nb_tot=5_000, psi_source="host")
    assert w_host[0] <= w_res[0]

    # _contract_v_face_1q_host must use streaming restore (directly or via QStore.materialize_device).
    src_1q = inspect.getsource(zmb.ZetaG._contract_v_face_1q_host)
    assert ("restore_q_host_spill_streaming(" in src_1q) or ("materialize_device(" in src_1q)
    assert "restore_q_host_spill(" not in src_1q
