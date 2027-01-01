"""Comprehensive unit tests for Lane O2 GW-JAX / ISDF / Tangential / CD disk-spill hardening.

Covers all Auditor 3 deliverables on a P=4 (2x2) CPU virtual device mesh:
- P0-4: HL-PPM plan is_ppm & full-BZ probe pricing; W0_host disk spill with direct_w0=None;
  HL-PPM real-axis probe DiskPoleStore promotion; two-pass fit factor L_q disk spill.
- P0-1: VSource agreed disk reads; _DysonVPlusCache flush(agree=True), agreed reads &
  prefetch lookahead (P1-4); screening._on_probe_q agreed reads; isdf/core
  _identity_pad_block_diagonal flush(agree=True) & agreed error handling.
- P0-5: tangential_screening.screen_tangential_poles ResidentBankPayload exception cleanup.
- P0-6: response_bank StreamedBank reset_group() + closing(reader) cleanup on exception.
- P0-7: gw.cd.sigma host/disk-spilled V_q & V_q_scr normalization & bit-exact parity.
- P1-1: _bank_coulomb cross-rank tier agreement & _CoulombRootHolder.tier;
  _bank_moments tier_pin_policy & parenthesization fix.
- P1-3: tangential_constructor tiered host/disk park (gram + panels);
  response_bank._spill_line_panels tiered host/disk spill, _widest & cleanup.
- P1-5: minimax_screening opaque q_partner disk streaming & host np.packbits parity.
- P2-2: response_bank._live_v_plus_host_bytes excludes disk-staged Coulomb roots.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
_ = runtime
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape((2, 2)), ("x", "y"))


def _make_disk_q_store(arr_np: np.ndarray, sh: NamedSharding, scratch_dir: str, tag: str):
    from common import collectives, q_store

    store = q_store.allocate_q_store(
        arr_np.shape, arr_np.dtype, sh, tier="disk", scratch_dir=scratch_dir, tag=tag,
    )
    arr_dev = collectives.device_put_process_local(arr_np, sh)
    store.put_device(0, arr_dev, delete=True)
    store.flush(agree=True)
    return store


def _make_host_q_store(arr_np: np.ndarray, sh: NamedSharding):
    from common import collectives, q_store

    store = q_store.allocate_q_store(arr_np.shape, arr_np.dtype, sh, tier="host")
    arr_dev = collectives.device_put_process_local(arr_np, sh)
    store.put_device(0, arr_dev, delete=True)
    return store


def _gather_np(arr: jax.Array) -> np.ndarray:
    return np.asarray(jax.device_get(arr))


# ---------------------------------------------------------------------------
# 1. P0-4: HL-PPM plan (is_ppm + full-BZ pricing), W0_host disk spill, L_q two-pass spill
# ---------------------------------------------------------------------------


def test_p0_4_hl_ppm_plan_is_ppm_and_full_bz_probe_pricing(monkeypatch):
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan

    M = 16.0 * (10000.0 ** 2) / 4.0  # 400 MB/rank
    QM = 5.0 * M                     # 2.0 GB/rank (IBZ n_q=5)
    QM_full = 64.0 * M               # 25.6 GB/rank (full BZ nk_full=64)

    # 1) Default G-space HL-PPM keeps resident_peak == COHSEX (IBZ static screening).
    p_hl_res = screening_host_staging_plan(
        n_mu=10000, n_q=5, nk_full=64, ranks=4, F_bytes=1.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.HL_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True, eager_head_fold=True,
    )
    p_coh_res = screening_host_staging_plan(
        n_mu=10000, n_q=5, nk_full=64, ranks=4, F_bytes=1.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.COHSEX,
        trs_allowed=True, persist_w0=True, persist_v=True, eager_head_fold=True,
    )
    assert p_hl_res.resident_peak_bytes == pytest.approx(p_coh_res.resident_peak_bytes)
    assert p_hl_res.mode == "resident"

    # 2) Forced disk poles (LORRAX_DISK_POLES=1 / _force_disk_poles=True) works for HL-PPM.
    p_hl_dp = screening_host_staging_plan(
        n_mu=10000, n_q=5, nk_full=64, ranks=4, F_bytes=1.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.HL_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True, eager_head_fold=True,
        _force_disk_poles=True,
    )
    assert p_hl_dp.mode == "host_staged"
    assert p_hl_dp.disk_backed_poles is True

    # 3) Tight host RAM triggers disk_backed_w0 & disk_backed_poles for HL-PPM.
    #    Here 1.5625*QM + F = 4.125 GB > 1.5*QM = 3.0 GB -> both disk_backed_w0 and disk_backed_poles engage!
    p_hl_tight = screening_host_staging_plan(
        n_mu=10000, n_q=5, nk_full=64, ranks=4, F_bytes=1.0e9,
        budget_bytes=1.0e9, platform="CUDA", mode=ComputeMode.HL_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True, eager_head_fold=True,
        host_budget_bytes=1.5 * QM,
    )
    assert p_hl_tight.mode == "host_staged"
    assert p_hl_tight.disk_backed_w0 is True
    assert p_hl_tight.disk_backed_poles is True

    # 4) Full-BZ real-axis HL-PPM probe (hl_full_bz_probe=True) prices nk_full (64*M),
    # engaging disk_backed_w0, disk_backed_poles, and disk_backed_chi0 at a host budget
    # (10*QM = 20 GB) that easily fits IBZ 5*M but overflows full-BZ 64*M.
    p_hl_full = screening_host_staging_plan(
        n_mu=10000, n_q=5, nk_full=64, ranks=4, F_bytes=1.0e9,
        budget_bytes=1.0e9, platform="CUDA", mode=ComputeMode.HL_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True, eager_head_fold=True,
        hl_full_bz_probe=True, host_budget_bytes=10.0 * QM,
    )
    assert p_hl_full.mode == "host_staged"
    assert p_hl_full.disk_backed_w0 is True
    assert p_hl_full.disk_backed_poles is True
    assert p_hl_full.disk_backed_chi0 is True
    assert p_hl_full.host_bytes < QM_full


def test_p0_4_two_pass_fit_factor_prespill_respects_disk_policy(monkeypatch, tmp_path):
    from common import collectives, q_store
    from gw.gw_init_vcoul import _maybe_prespill_fit_factor_for_two_pass

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1041)
    lq_np = (rng.normal(size=(3, 8, 8)) + 1j * rng.normal(size=(3, 8, 8))).astype(np.complex128)
    meta = NS(tmp_dir=str(tmp_path))

    # 1) Disk spill enabled -> QDiskSpill + flush(agree=True) + exact data parity.
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    flush_calls: list[bool] = []
    orig_flush = q_store._SpillQStoreBase.flush

    def _spy_flush(self, *, agree: bool = False):
        if self.tier == "disk":
            flush_calls.append(bool(agree))
        return orig_flush(self, agree=agree)

    monkeypatch.setattr(q_store._SpillQStoreBase, "flush", _spy_flush)
    zeta_disk = NS(
        contract_v=lambda *a, **k: None,
        L_q=collectives.device_put_process_local(lq_np, sh),
        store=NS(Q=3),
        mesh=mesh,
    )
    _maybe_prespill_fit_factor_for_two_pass(zeta_disk, return_host_spill=True, meta=meta)
    try:
        assert collectives.is_disk_spill(zeta_disk.L_q)
        assert flush_calls == [True]
        restored = collectives.restore_any_host_spill(zeta_disk.L_q, consume=False)
        np.testing.assert_allclose(_gather_np(restored), lq_np, rtol=0.0, atol=0.0)
    finally:
        collectives.release_host_spill(zeta_disk.L_q)

    # 2) Disk spill off -> QHostSpill.
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "0")
    zeta_host = NS(
        contract_v=lambda *a, **k: None,
        L_q=collectives.device_put_process_local(lq_np, sh),
        store=NS(Q=3),
        mesh=mesh,
    )
    _maybe_prespill_fit_factor_for_two_pass(zeta_host, return_host_spill=True, meta=meta)
    try:
        assert collectives.is_q_spill(zeta_host.L_q)
        assert not collectives.is_disk_spill(zeta_host.L_q)
    finally:
        collectives.release_host_spill(zeta_host.L_q)


def test_p0_4_static_w0_disk_spill_direct_w0_none_and_gamma_survival(monkeypatch, tmp_path):
    from common import collectives, sanity
    from gw import screening
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1042)
    nq, mu = 4, 8
    v_np = np.zeros((nq, mu, mu), dtype=np.complex128)
    chi_np = np.zeros((nq, mu, mu), dtype=np.complex128)
    for q in range(nq):
        a = rng.normal(size=(mu, mu)) + 1j * rng.normal(size=(mu, mu))
        v_np[q] = a @ a.conj().T + np.eye(mu)
        b = rng.normal(size=(mu, mu)) + 1j * rng.normal(size=(mu, mu))
        chi_np[q] = -0.05 * (b @ b.conj().T)
    # Enforce q <-> -q conjugation symmetry on kgrid=(2,2,1): every q is TRIM so real symmetric.
    v_np = v_np.real.astype(np.complex128)
    chi_np = chi_np.real.astype(np.complex128)

    meta = NS(n_rmu=mu, nk_tot=nq, kgrid=(2, 2, 1))
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(nq, dtype=np.int32))
    cfg = NS(screening=NS(w_band_tail=True), head=NS(correction="off"), write_restart_tensors=False)

    monkeypatch.setattr(screening, "q_wedge", lambda **k: None, raising=False)
    monkeypatch.setattr("gw.v_q_g_flat.q_wedge", lambda **k: None)
    monkeypatch.setattr(sanity, "sanity_enabled", lambda: True)

    def _fake_build_chi0(*args, **kwargs):
        return collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, sh), delete=True), False

    def _fake_solve_w(V_in, chi_in, meta_, mesh_, *, v_slice_fn=None, on_q_solved=None,
                      out_host=None, release_chi=True, write_output=True, **kw):
        for q in range(nq):
            vq = v_slice_fn(q) if v_slice_fn is not None else collectives.slice_host_spill(V_in, q, q + 1)
            cq = collectives.slice_host_spill(chi_in, q, q + 1)
            wq = vq + 0.25 * cq
            if on_q_solved is not None:
                res = on_q_solved(q, wq)
                if res is not None:
                    wq = res
            if write_output and out_host is not None:
                collectives.write_q_host_slice(out_host, q, wq, delete=True)
            else:
                collectives.release_host_spill(wq)
            collectives.release_host_spill(vq)
            collectives.release_host_spill(cq)
        return out_host

    monkeypatch.setattr(screening, "_build_chi0_for_role", _fake_build_chi0)
    monkeypatch.setattr("gw.w_isdf.solve_w", _fake_solve_w)
    monkeypatch.setattr("gw.ppm_pipeline.release_la_workspace", lambda _m: None)

    v_host = collectives.spill_to_q_host(collectives.device_put_process_local(v_np, sh), delete=True)
    v_op_host = QirrOperator.whole_zone(v_host)

    # Run with LORRAX_DISK_Q_SPILL=1 and direct_w0_path=None.
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    flush_agree: list[bool] = []
    from file_io._disk_spill import QDiskSpill
    orig_ds_flush = QDiskSpill.flush

    def _spy_ds_flush(self, *, agree: bool = False):
        flush_agree.append(bool(agree))
        return orig_ds_flush(self, agree=agree)

    monkeypatch.setattr(QDiskSpill, "flush", _spy_ds_flush)

    w0_op_disk, w0_gamma_disk = screening._compute_static_w_host_staged(
        None, v_op_host, None, e_ref=0.0, sym=sym, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh, direct_w0_path=None,
        run_dir=str(tmp_path), print_fn=lambda *a, **k: None,
    )
    try:
        assert collectives.is_disk_spill(w0_op_disk.values)
        assert any(flush_agree), "QDiskSpill W0_host must be flushed with agree=True"
        w0_disk_np = _gather_np(collectives.restore_any_host_spill(w0_op_disk.values, consume=False))
        np.testing.assert_allclose(w0_disk_np, v_np + 0.25 * chi_np, rtol=1e-13, atol=1e-13)

        # W0_gamma must survive closing W0_op_disk.values!
        collectives.release_host_spill(w0_op_disk.values)
        assert w0_gamma_disk is not None and not w0_gamma_disk.is_deleted()
        g0_np = _gather_np(collectives.slice_host_spill(w0_gamma_disk, 0, 1))
        np.testing.assert_allclose(g0_np, (v_np + 0.25 * chi_np)[0:1], rtol=1e-13, atol=1e-13)
    finally:
        collectives.release_host_spill(w0_op_disk.values)
        collectives.release_host_spill(w0_gamma_disk)
        collectives.release_host_spill(v_host)


def test_p0_4_p0_1_screening_probe_disk_poles_promotion_and_agreed_reads(monkeypatch, tmp_path):
    """Verify HL-PPM real-axis probe promotes DiskPoleStore and _on_probe_q passes agree=True."""
    from common import collectives, sanity
    from gw import screening
    from gw._screening_plan import ScreeningHostStagingPlan
    from gw.screening import ScreeningRequest
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 2, 4
    v_np = np.stack([np.eye(mu) * (2.0 + q) for q in range(nq)]).astype(np.complex128)
    w0_np = np.stack([np.eye(mu) * (1.5 + 0.5 * q) for q in range(nq)]).astype(np.complex128)
    chi_np = np.stack([-0.1 * np.eye(mu) for _ in range(nq)]).astype(np.complex128)
    wp_np = np.stack([np.eye(mu) * (1.8 + 0.2 * q) for q in range(nq)]).astype(np.complex128)

    v_disk = _make_disk_q_store(v_np, sh, str(tmp_path), "v_probe").raw
    w0_disk = _make_disk_q_store(w0_np, sh, str(tmp_path), "w0_probe").raw
    w0_op = QirrOperator.whole_zone(w0_disk)
    v_op = QirrOperator.whole_zone(v_disk)

    meta = NS(n_rmu=mu, nk_tot=nq, kgrid=(2, 1, 1), mu_active_mask=np.ones(mu, dtype=bool))
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(nq, dtype=np.int32))
    cfg = NS(
        ppm=NS(fallback_omega=1.0),
        head=NS(correction="off"),
        screening=NS(w_band_tail=True),
        write_restart_tensors=False,
    )
    # Intentionally pass disk_backed_poles=False in host_plan while LORRAX_DISK_POLES=1!
    monkeypatch.setenv("LORRAX_DISK_POLES", "1")
    host_plan = ScreeningHostStagingPlan(
        mode="host_staged", dyson_tier=2, disk_backed_w0=False, reason="test_hl_probe",
        resident_peak_bytes=1e9, staged_peak_bytes=1e8, dyson_t2_bytes=1e8,
        budget_bytes=1e9, host_bytes=1e8, disk_backed_poles=False, disk_backed_chi0=False,
    )

    monkeypatch.setattr(sanity, "sanity_enabled", lambda: False)
    monkeypatch.setattr("gw.gw_init_vcoul.resolve_screened_coulomb", lambda V, **k: (V, False))
    monkeypatch.setattr(screening, "_stage_v_host_operator", lambda op, **k: (op, None, False))
    monkeypatch.setattr(screening, "_compute_static_w_host_staged", lambda *a, **k: (w0_op, None))
    monkeypatch.setattr(
        screening, "_build_probe_quadrature",
        lambda *a, **k: (NS(node_count=1), False, True),  # on_real=True -> is_hl=True
    )
    monkeypatch.setattr(
        screening, "_build_chi0_for_role",
        lambda *a, **k: (collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, sh), delete=True), False),
    )
    monkeypatch.setattr("gw.ppm_pipeline.release_la_workspace", lambda _m: None)

    slice_agrees: list[tuple[bool, bool]] = []
    orig_slice = collectives.slice_host_spill

    def _spy_slice(sp, q0, q1, *, agree: bool = False):
        if sp is w0_disk or sp is v_disk:
            slice_agrees.append((collectives.is_disk_spill(sp), bool(agree)))
        return orig_slice(sp, q0, q1, agree=agree)

    monkeypatch.setattr(collectives, "slice_host_spill", _spy_slice)

    def _fake_solve_w(V_in, chi_in, meta_, mesh_, *, on_q_solved=None, **kw):
        for q in range(nq):
            wq = collectives.device_put_process_local(wp_np[q : q + 1], sh)
            on_q_solved(q, wq)
            collectives.release_host_spill(wq)
        collectives.release_host_spill(chi_in)

    monkeypatch.setattr("gw.w_isdf.solve_w", _fake_solve_w)

    res = screening.compute_screening_host_staged(
        None, v_op,
        [ScreeningRequest(omega_ry=0.0j, role="static"), ScreeningRequest(omega_ry=2.0 + 0.0j, role="probe")],
        quad=NS(node_count=1), e_ref=0.0, sym=sym, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh, host_plan=host_plan,
        run_dir=str(tmp_path), _force_posix_io=False, print_fn=lambda *a, **k: None,
    )
    try:
        assert res.get("_poles_disk_backed") is True
        assert res["ppm_prefitted"].disk_pole_store is not None
        assert len(slice_agrees) >= 2 * nq
        assert all(is_d and ag for is_d, ag in slice_agrees), f"Expected agree=True on disk reads: {slice_agrees}"
    finally:
        screening.release_screening_spills(res)
        collectives.release_host_spill(v_disk)
        collectives.release_host_spill(w0_disk)


# ---------------------------------------------------------------------------
# 2. P0-1 & P1-4: VSource agreed reads, _DysonVPlusCache flush/agree/prefetch, ISDF pad flush
# ---------------------------------------------------------------------------


def test_p0_1_v_source_agreed_reads_disk_vs_host(monkeypatch, tmp_path):
    from gw.v_source import VSource

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1011)
    arr_np = (rng.normal(size=(3, 8, 8)) + 1j * rng.normal(size=(3, 8, 8))).astype(np.complex128)

    disk_store = _make_disk_q_store(arr_np, sh, str(tmp_path), "vsrc_disk")
    host_store = _make_host_q_store(arr_np, sh)
    try:
        seen: list[tuple[str, bool]] = []
        orig_gd = disk_store.__class__.get_device

        def _spy_gd(self, q0, q1=None, *, mesh_xy=None, consume=False, copy_if_resident=False, agree=False):
            seen.append((self.tier, bool(agree)))
            return orig_gd(self, q0, q1, mesh_xy=mesh_xy, consume=consume,
                           copy_if_resident=copy_if_resident, agree=agree)

        monkeypatch.setattr(type(disk_store), "get_device", _spy_gd)
        monkeypatch.setattr(type(host_store), "get_device", _spy_gd)

        v_disk = VSource.of(disk_store, mesh_xy=mesh)
        v_host = VSource.of(host_store, mesh_xy=mesh)

        np.testing.assert_allclose(_gather_np(v_disk.read_1q(0, mesh)), arr_np[0:1])
        np.testing.assert_allclose(_gather_np(v_disk.read_1q_3d(1, sh)), arr_np[1:2])
        np.testing.assert_allclose(_gather_np(v_disk.read_q_span(0, 3, mesh)), arr_np)
        assert seen == [("disk", True), ("disk", True), ("disk", True)]

        seen.clear()
        np.testing.assert_allclose(_gather_np(v_host.read_1q(0, mesh)), arr_np[0:1])
        np.testing.assert_allclose(_gather_np(v_host.read_1q_3d(1, sh)), arr_np[1:2])
        np.testing.assert_allclose(_gather_np(v_host.read_q_span(0, 3, mesh)), arr_np)
        assert seen == [("host", False), ("host", False), ("host", False)]

        # Fault injection: single-rank OSError on disk read must go through spill.agree_io!
        agreed_ctx: list[BaseException | None] = []
        orig_agree_io = disk_store.raw.agree_io

        def _spy_agree_io(stage, *, context_error=None, extra_error=None, full_stage=None):
            agreed_ctx.append(context_error)
            return orig_agree_io(stage, context_error=context_error, extra_error=extra_error, full_stage=full_stage)

        monkeypatch.setattr(disk_store.raw, "agree_io", _spy_agree_io)
        monkeypatch.setattr(disk_store.raw, "get_slot_host", lambda *a, **k: (_ for _ in ()).throw(OSError("EIO rank1")))
        with pytest.raises(OSError, match="EIO rank1"):
            v_disk.read_1q(0, mesh)
        assert any(isinstance(e, OSError) for e in agreed_ctx)
    finally:
        disk_store.release()
        host_store.release()


def test_p0_1_p1_4_dyson_v_plus_cache_disk_flush_agree_and_prefetch(monkeypatch, tmp_path):
    from common import collectives, q_store
    from gw import response_bank as rb

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1012)
    nq, n = 4, 8
    h_np = (rng.normal(size=(nq, n, n)) + 1j * rng.normal(size=(nq, n, n))).astype(np.complex128)
    h_np = 0.5 * (h_np + np.swapaxes(h_np.conj(), -1, -2))
    v_expected = np.matmul(h_np, h_np)

    monkeypatch.setattr(rb, "_V_PLUS_DISK_MIN_N", 1)
    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(collectives, "should_use_disk_q_spill", lambda **_k: True)
    monkeypatch.setattr("common.stage_plan.resolve_host_budget", lambda *_a, **_k: 1 << 20)

    cache = rb._DysonVPlusCache(
        mesh_xy=mesh, n_q=nq, n=n, reuse_expected=True, scratch_dir=str(tmp_path),
    )
    assert cache.face_enabled and cache._face_tier == "disk"

    flush_agrees: list[bool] = []
    read_agrees: list[bool] = []
    prefetches: list[object] = []

    orig_flush = q_store.DiskQStore.flush
    orig_get = q_store.DiskQStore.get_device
    orig_pf = q_store.DiskQStore.prefetch

    monkeypatch.setattr(
        q_store.DiskQStore, "flush",
        lambda self, *, agree=False: (flush_agrees.append(bool(agree)), orig_flush(self, agree=agree))[1],
    )
    monkeypatch.setattr(
        q_store.DiskQStore, "get_device",
        lambda self, q0, q1=None, **k: (read_agrees.append(bool(k.get("agree", False))), orig_get(self, q0, q1, **k))[1],
    )
    monkeypatch.setattr(
        q_store.DiskQStore, "prefetch",
        lambda self, q: (prefetches.append(q), orig_pf(self, q))[1],
    )

    try:
        # 1) 1-q writes flush(agree=True)
        for q in (0, 1):
            h_1q = collectives.device_put_process_local(h_np[q : q + 1], sh)
            v_1q = cache.compute_and_store_1q(q, h_1q, consume_h=True)
            np.testing.assert_allclose(_gather_np(v_1q), v_expected[q : q + 1], rtol=1e-12, atol=1e-12)
            collectives.release_host_spill(v_1q)
        assert flush_agrees == [True, True]

        # 2) span write flushes with agree=True
        h_span = collectives.device_put_process_local(h_np[2:4], sh)
        v_span = cache.compute_and_store_span(2, 4, h_span, donate_h=True)
        np.testing.assert_allclose(_gather_np(v_span), v_expected[2:4], rtol=1e-12, atol=1e-12)
        collectives.release_host_spill(v_span)
        assert flush_agrees == [True, True, True]

        # 3) read_1q(0) uses agree=True and prefetches lookahead q=1
        v0 = cache.read_1q(0)
        np.testing.assert_allclose(_gather_np(v0), v_expected[0:1], rtol=1e-12, atol=1e-12)
        collectives.release_host_spill(v0)
        assert read_agrees[-1] is True
        assert 1 in prefetches

        # 4) read_span(0, 2) uses agree=True and prefetches consecutive span [2, 3]
        prefetches.clear()
        v02 = cache.read_span(0, 2)
        np.testing.assert_allclose(_gather_np(v02), v_expected[0:2], rtol=1e-12, atol=1e-12)
        collectives.release_host_spill(v02)
        assert read_agrees[-1] is True
        assert [2, 3] in prefetches
    finally:
        cache.close()


def test_p0_1_isdf_identity_pad_block_diagonal_disk_flush_and_error(monkeypatch, tmp_path):
    from common import collectives, q_store
    from file_io._disk_spill import QDiskSpill
    from isdf.core import _identity_pad_block_diagonal

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1013)
    nq, n_pad, n_log = 2, 8, 6
    m_np = (rng.normal(size=(nq, n_pad, n_pad)) + 1j * rng.normal(size=(nq, n_pad, n_pad))).astype(np.complex128)
    ref = _gather_np(_identity_pad_block_diagonal(
        collectives.device_put_process_local(m_np, sh),
        n_rmu_logical=n_log, mesh_xy=mesh, donate=False,
    ))

    for donate in (False, True):
        st = _make_disk_q_store(m_np, sh, str(tmp_path), f"isdf_pad_{int(donate)}")
        flushes: list[bool] = []
        agree_io_calls: list[tuple[str, BaseException | None, str, str]] = []
        agreed_paths: list[tuple[BaseException | None, str | None]] = []
        orig_fl = q_store.DiskQStore.flush
        orig_aio = QDiskSpill.agree_io
        orig_ag = collectives.agree_io_error
        with monkeypatch.context() as mp:
            mp.setattr(
                q_store.DiskQStore, "flush",
                lambda self, *, agree=False: (flushes.append(bool(agree)), orig_fl(self, agree=agree))[1],
            )
            mp.setattr(
                QDiskSpill, "agree_io",
                lambda self, stage, *, context_error=None, extra_error=None, full_stage=None: (
                    agree_io_calls.append((stage, extra_error, str(self._agree_path), str(self.path))),
                    orig_aio(
                        self, stage, context_error=context_error,
                        extra_error=extra_error, full_stage=full_stage,
                    ),
                )[1],
            )
            mp.setattr(
                collectives, "agree_io_error",
                lambda err, **kw: (
                    agreed_paths.append((err, kw.get("path")))
                    if kw.get("stage") == "isdf.identity_pad_diag" else None,
                    orig_ag(err, **kw),
                )[1],
            )
            out = _identity_pad_block_diagonal(
                st, n_rmu_logical=n_log, mesh_xy=mesh, donate=donate, scratch_dir=str(tmp_path),
            )
        try:
            assert out.tier == "disk"
            assert flushes and flushes[-1] is True
            assert len(agree_io_calls) == 1
            stage_c, extra_c, agree_key, raw_path = agree_io_calls[0]
            assert stage_c == "isdf.identity_pad_diag" and extra_c is None
            # Critic P0-1: agree_io_error MUST receive replicated logical key _agree_path, NOT rank-local path!
            assert agreed_paths == [(None, agree_key)]
            assert agree_key != raw_path
            got = _gather_np(out.get_device(0, nq, mesh_xy=mesh, agree=True))
            np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)
        finally:
            out.release()
            if not donate:
                st.release()

    # Critic P0-1 & P0-2: both OSError and non-OSError (ValueError) on diagonal ranks route
    # through QDiskSpill.agree_io("isdf.identity_pad_diag", extra_error=diag_err) using the
    # replicated logical key _agree_path, raise RuntimeError collectively, and release target_store.
    for exc_cls, msg in ((OSError, "diag pwrite EIO"), (ValueError, "diag non-os failure")):
        st_err = _make_disk_q_store(m_np, sh, str(tmp_path), f"isdf_pad_{exc_cls.__name__}")
        agreed_err: list[tuple[BaseException | None, str | None]] = []
        created_targets: list[object] = []
        orig_ag = collectives.agree_io_error
        from common import q_sweep as _qs_mod
        orig_alloc_out = _qs_mod.allocate_q_spill_output
        try:
            with monkeypatch.context() as mp:
                mp.setattr(
                    _qs_mod, "allocate_q_spill_output",
                    lambda *a, **k: (created_targets.append(orig_alloc_out(*a, **k)), created_targets[-1])[1],
                )
                mp.setattr(
                    QDiskSpill, "add_diag_elements",
                    lambda *a, **k: (_ for _ in ()).throw(exc_cls(msg)),
                )
                mp.setattr(
                    collectives, "agree_io_error",
                    lambda err, **kw: (
                        agreed_err.append((err, kw.get("path")))
                        if kw.get("stage") == "isdf.identity_pad_diag" else None,
                        orig_ag(err, **kw),
                    )[1],
                )
                with pytest.raises(RuntimeError, match=msg):
                    _identity_pad_block_diagonal(
                        st_err, n_rmu_logical=n_log, mesh_xy=mesh, donate=False, scratch_dir=str(tmp_path),
                    )
            assert len(created_targets) == 1
            tgt = created_targets[0]
            assert tgt.is_deleted(), "target_store must be released on diagonal exception when donate=False"
            assert len(agreed_err) == 1
            assert isinstance(agreed_err[0][0], exc_cls)
            assert agreed_err[0][1] == tgt.raw._agree_path
            assert agreed_err[0][1] != tgt.raw.path
        finally:
            st_err.release()


# ---------------------------------------------------------------------------
# 3. P0-5: tangential_screening ResidentBankPayload exception cleanup
# ---------------------------------------------------------------------------


def test_p0_5_tangential_screening_releases_resident_on_exception(monkeypatch, tmp_path):
    from gw import tangential_screening as ts

    mesh = _mesh2x2()
    released: list[str] = []

    class _FakeResident:
        fits = True

        def release(self):
            released.append("released")

    ledger = NS(live_stages=())
    meta = NS(
        mu_basis=NS(n_packed=4, n_logical=4, lattice=np.eye(3), canonical_indices=np.arange(4)),
        tangential_capacity=ledger,
        tangential_recipe={},
        n_rmu=4,
        nk_tot=1,
        nspinor=1,
        kgrid=(1, 1, 1),
    )
    cfg = NS(
        bispinor=False,
        restart=False,
        write_poles=False,
        debug=NS(write_w=False),
        head=NS(correction="off"),
        screening=NS(diagrams="w_rpa"),
    )
    sym = NS(trs_allowed=True, q_irr_full_idx=np.array([0], dtype=np.int32))
    fake_res = _FakeResident()

    monkeypatch.setattr(ts, "tangential_identity", lambda *a, **k: {"id": 1})
    monkeypatch.setattr(ts, "_tangential_tables", lambda *a, **k: {})
    monkeypatch.setattr(ts, "_bank_residence", lambda *a, **k: (fake_res, {"residence": "file", "stage": "bank_res", "reason": "test"}))
    monkeypatch.setattr("file_io.tangential_store.initialize_tangential_bank", lambda *a, **k: None)
    monkeypatch.setattr(ts, "_record_receipt", lambda *a, **k: None)
    monkeypatch.setattr("gw.w_isdf.produce_w_bank", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bank boom")))

    with pytest.raises(RuntimeError, match="bank boom"):
        ts.screen_tangential_poles(
            NS(), None, meta, cfg, mesh_xy=mesh, sym=sym,
            centroid_indices=np.arange(4), run_dir=str(tmp_path), label="test_exc",
            wfn=None, wfn_fingerprint_binding=None, tensors_filename=None,
            occupation_state=None, print_fn=lambda *a, **k: None,
        )
    assert released == ["released"]
    assert ledger.live_stages == ()


# ---------------------------------------------------------------------------
# 4. P0-6 & P1-3 & P2-2: response_bank reset_group, closing(reader), _spill_line_panels, _live_v_plus_host_bytes
# ---------------------------------------------------------------------------


def test_p0_6_response_bank_reset_group_and_closing_reader_source_and_behavior(monkeypatch, tmp_path):
    """Verify _produce_sample_bank_impl calls reset_group()/written[:]=False and closes reader on exception."""
    import inspect
    from contextlib import ExitStack, closing
    from gw import response_bank as rb

    # Verify structural wiring in _produce_sample_bank_impl and StreamedBank.reset_group:
    from file_io._slab_io_rank import StreamedBank
    src = inspect.getsource(rb._produce_sample_bank_impl)
    assert "stream_bank.reset_group()" in src
    assert "written[:] = False" in inspect.getsource(StreamedBank.reset_group)
    assert "closing(stream_bank.reader(_reader_schedule))" in src

    # Behavioral check on closing() + reset_group() semantics with a real generator + StreamedBank-like mock.
    closed_flag = [False]
    reset_calls = [0]

    class _MockStreamBank:
        def __init__(self):
            self.written = np.ones((4, 2), dtype=bool)

        def reset_group(self):
            reset_calls[0] += 1
            self.written[:] = False

        def reader(self, schedule):
            try:
                for item in schedule:
                    yield item
            finally:
                closed_flag[0] = True

    sb = _MockStreamBank()
    sb.reset_group()
    assert reset_calls == [1]
    assert not sb.written.any()

    # Simulate _active_reader_ctx unwinding on mid-group exception:
    active_ctx = None
    with pytest.raises(RuntimeError, match="mid-group dyson failure"):
        try:
            active_ctx = ExitStack()
            gen = active_ctx.enter_context(closing(sb.reader([(0, 2, None), (2, 4, None)])))
            assert next(gen) == (0, 2, None)
            raise RuntimeError("mid-group dyson failure")
        finally:
            if active_ctx is not None:
                active_ctx.close()
    assert closed_flag == [True]


def test_p1_3_response_bank_spill_line_panels_disk_widest_and_cleanup(monkeypatch, tmp_path):
    from common import collectives, q_store
    from gw import response_bank as rb

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(10131)
    p0_np = (rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))).astype(np.complex128)
    p1_np = (rng.normal(size=(2, 4, 6)) + 1j * rng.normal(size=(2, 4, 6))).astype(np.complex128)
    c0_np = (rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))).astype(np.complex128)
    c1_np = (rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))).astype(np.complex128)

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    sp0 = rb._spill_line_panels(
        dict(
            sample=0,
            panels={"charge": collectives.device_put_process_local(p0_np, sh)},
            cross={"charge": collectives.device_put_process_local(c0_np, sh)},
        ),
        scratch_dir=str(tmp_path),
    )
    sp1 = rb._spill_line_panels(
        dict(
            sample=0,
            panels={"charge": collectives.device_put_process_local(p1_np, sh)},
            cross={"charge": collectives.device_put_process_local(c1_np, sh)},
        ),
        scratch_dir=str(tmp_path),
    )
    assert q_store.is_q_store(sp0["panels"]["charge"]) and sp0["panels"]["charge"].tier == "disk"
    assert q_store.is_q_store(sp1["panels"]["charge"]) and sp1["panels"]["charge"].tier == "disk"
    assert q_store.is_q_store(sp0["cross"]["charge"]) and sp0["cross"]["charge"].tier == "disk"

    # _widest restores with agree=True, zero-pads p0 to width=6, and releases stores.
    out_spans = []
    for span, out in rb._widest(mesh, [((0, 2), sp0), ((2, 4), sp1)]):
        out_spans.append((span, _gather_np(out["panels"]["charge"]), _gather_np(out["cross"]["charge"])))
    assert out_spans[0][1].shape == (2, 4, 6)
    np.testing.assert_allclose(out_spans[0][1][:, :, :4], p0_np)
    np.testing.assert_allclose(out_spans[0][1][:, :, 4:], 0.0)
    np.testing.assert_allclose(out_spans[1][1], p1_np)
    np.testing.assert_allclose(out_spans[0][2], c0_np)
    np.testing.assert_allclose(out_spans[1][2], c1_np)
    assert sp0["panels"]["charge"].is_deleted() and sp1["panels"]["charge"].is_deleted()

    # _release_line_panels cleanly releases DiskQStore on exception path.
    sp_err = rb._spill_line_panels(
        dict(sample=1, panels={"charge": collectives.device_put_process_local(p0_np, sh)}),
        scratch_dir=str(tmp_path),
    )
    assert not sp_err["panels"]["charge"].is_deleted()
    rb._release_line_panels([((0, 2), sp_err)])
    assert sp_err["panels"]["charge"].is_deleted()


def test_p2_2_live_v_plus_host_bytes_excludes_disk_roots_and_holder_tier(monkeypatch, tmp_path):
    from gw import _bank_coulomb as bc
    from gw import response_bank as rb
    from gw.v_source import VSource

    mesh = _mesh2x2()
    nq, face_bytes = 8, 1024 * 1024

    b_host = rb._live_v_plus_host_bytes(
        {}, nq=nq, face_bytes=face_bytes, roots_staged=True, roots_tier="host",
        stream_bank=None, bank_residence=None, mesh_xy=mesh,
    )
    b_disk = rb._live_v_plus_host_bytes(
        {}, nq=nq, face_bytes=face_bytes, roots_staged=True, roots_tier="disk",
        stream_bank=None, bank_residence=None, mesh_xy=mesh,
    )
    b_dev = rb._live_v_plus_host_bytes(
        {}, nq=nq, face_bytes=face_bytes, roots_staged=False, roots_tier="device",
        stream_bank=None, bank_residence=None, mesh_xy=mesh,
    )
    assert b_host == 2 * nq * face_bytes
    assert b_disk == 0
    assert b_dev == 0

    # _CoulombRootHolder.tier reports "disk" before AND after ensure_for_dyson when disk spill active.
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    holder = bc._CoulombRootHolder(
        meta=NS(mu_basis=None), config=NS(), bank_io={}, mesh_xy=mesh,
        n_q=nq, n=8, dyson=NS(), dyson_is_local=False,
        spill_cache_fn=lambda **k: None,
        predict_staged_fn=lambda *a, **k: True,
    )
    assert holder.roots_staged is True
    assert holder.tier == "disk"

    sh = NamedSharding(mesh, P(None, "x", "y"))
    st_disk = _make_disk_q_store(np.zeros((2, 4, 4), dtype=np.complex128), sh, str(tmp_path), "holder_d")
    st_host = _make_host_q_store(np.zeros((2, 4, 4), dtype=np.complex128), sh)
    try:
        holder._staged_source = VSource.of(st_disk, mesh_xy=mesh)
        assert holder.tier == "disk"
        holder._staged_source = VSource.of(st_host, mesh_xy=mesh)
        assert holder.tier == "host"
    finally:
        holder._staged_source = None
        holder.release_held_spans()
        st_disk.release()
        st_host.release()


# ---------------------------------------------------------------------------
# 5. P1-1: _bank_coulomb cross-rank tier agreement & _bank_moments tier_pin/parens
# ---------------------------------------------------------------------------


def test_p1_1_coulomb_roots_staged_1q_agrees_tier_across_ranks(monkeypatch, tmp_path):
    from common import collectives, q_store
    from gw import _bank_coulomb as bc

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 2, 4
    v_np = np.stack([np.eye(n) * (2.0 + q) for q in range(nq)]).astype(np.complex128)
    v_dev = collectives.device_put_process_local(v_np, sh)

    token = "test_p1_1_coulomb_agree_op"
    bc._COULOMB_OPERATORS[token] = v_dev
    try:
        # Rank 0 locally evaluates use_disk=False, while rank 1 reports 1 via all_gather_processes!
        monkeypatch.setattr(collectives, "should_use_disk_q_spill", lambda **k: False)
        monkeypatch.setattr(collectives, "process_count", lambda: 2)
        monkeypatch.setattr(collectives, "all_gather_processes", lambda _a: np.asarray([0, 1], dtype=np.int8))

        allocated_tiers: list[str] = []
        orig_alloc = q_store.allocate_q_store

        def _spy_alloc(*a, **k):
            allocated_tiers.append(str(k.get("tier")))
            return orig_alloc(*a, **k)

        monkeypatch.setattr(q_store, "allocate_q_store", _spy_alloc)

        basis = NS(n_packed=n, n_logical=n, n_canonical=n)
        meta = NS(mu_basis=basis)
        h_src, hi_src, ranks = bc._coulomb_roots_staged_1q(
            meta, basis, {"operator": token}, "face", mesh, (0, nq),
            bank_io={"root": str(tmp_path)}, room_bytes=1 << 30,
        )
        try:
            assert allocated_tiers == ["disk", "disk"]
            assert h_src.tier == "disk" and hi_src.tier == "disk"
            assert ranks == [n, n]
            h_got = _gather_np(h_src.read_q_span(0, nq, mesh))
            for q in range(nq):
                np.testing.assert_allclose(h_got[q], np.eye(n) * np.sqrt(2.0 + q), rtol=1e-12, atol=1e-12)
        finally:
            h_src.release()
            hi_src.release()
    finally:
        bc._COULOMB_OPERATORS.pop(token, None)


def test_p1_1_bank_moments_tier_pin_and_parenthesization(monkeypatch):
    from common import collectives, gpu_utils
    from file_io import slab_io
    from gw import response_bank
    import gw.w_isdf as _w_isdf
    from lxkit import memory as lx_memory

    mesh = _mesh2x2()
    recorded_kinds: list[str] = []

    class _SpyStreamedBank:
        def __init__(self, _mesh, *, root, label, kind, n_out, q, segments, tile):
            recorded_kinds.append(kind)
            self.fits = False

    monkeypatch.setattr(slab_io, "StreamedBank", _SpyStreamedBank)
    monkeypatch.setattr(
        response_bank, "response_weights",
        lambda _w, _m: (np.zeros((1, 2)), np.ones((1, 2)), np.zeros((1, 2)), 0.0, None),
    )
    monkeypatch.setattr(response_bank, "_stream_scratch", lambda *_a, **_kw: 0)
    monkeypatch.setattr(_w_isdf, "_w_solve_pref_scalar", lambda _m: 1.0)
    monkeypatch.setattr(response_bank, "stream_segments", lambda *_a, **_kw: ([(8, 8, 0)], (8, 8), None))
    monkeypatch.setattr(response_bank, "stream_weights", lambda *_a, **_kw: None)

    # nbytes = 1 * 2 * 16 * 1 * 64 = 2048 B
    meta = NS(
        tangential_capacity=NS(live_stages=(), room_bytes_per_rank=lambda _s: 0),
        _last_direct_stream=None,
        mu_basis=NS(n_packed=8),
    )
    kw = dict(
        mesh_xy=mesh, qids=(0,), width=1, ordered=False,
        vertex=NS(n=8), root=None, execute=lambda *_a, **_kw: None,
        receipt={"correlation_count": 0},
    )

    # 1) Parenthesization check: H = 10000, hr = 4000 ->
    #    correct (H - hr) // 2 = 3000 >= nbytes(2048) -> "host"
    #    (old bug H // 2 - hr = 1000 < 2048 would wrongly pick "file"!)
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda: 10000)
    monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: 10000)
    monkeypatch.setattr(collectives, "disk_q_spill_policy", lambda: "auto")
    monkeypatch.setattr(collectives, "tier_pin_policy", lambda: "auto")
    response_bank.streamed_moment_totals(NS(), meta, host_reserved=4000, **kw)
    assert recorded_kinds[-1] == "host"

    # 2) With hr = 7000 -> (10000 - 7000) // 2 = 1500 < 2048 -> "file".
    response_bank.streamed_moment_totals(NS(), meta, host_reserved=7000, **kw)
    assert recorded_kinds[-1] == "file"

    # 3) tier_pin_policy() in ("host", "gpu") keeps kind="host" even when nbytes > host_cap!
    monkeypatch.setattr(collectives, "tier_pin_policy", lambda: "host")
    response_bank.streamed_moment_totals(NS(), meta, host_reserved=7000, **kw)
    assert recorded_kinds[-1] == "host"

    # Critic P1-2: tier_pin_policy() == "gpu" must ALSO disable disk spill (matching all other gates).
    monkeypatch.setattr(collectives, "tier_pin_policy", lambda: "gpu")
    response_bank.streamed_moment_totals(NS(), meta, host_reserved=7000, **kw)
    assert recorded_kinds[-1] == "host"

    # 4) Explicit disk_q_spill_policy() == "on" forces kind="file".
    monkeypatch.setattr(collectives, "disk_q_spill_policy", lambda: "on")
    response_bank.streamed_moment_totals(NS(), meta, host_reserved=0, **kw)
    assert recorded_kinds[-1] == "file"


# ---------------------------------------------------------------------------
# 6. P1-3: tangential_constructor tiered host/disk park (gram + panels)
# ---------------------------------------------------------------------------


def test_p1_3_tangential_constructor_tiered_disk_park_and_cleanup(monkeypatch, tmp_path):
    from common import collectives
    import gw.tangential_constructor as tc

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(10132)
    nq, side, n = 2, 4, 4

    gram_np = np.stack([
        (a := rng.normal(size=(side, side)) + 1j * rng.normal(size=(side, side))) @ a.conj().T + np.eye(side)
        for _ in range(nq)
    ]).astype(np.complex128)
    out_eq_np = (rng.normal(size=(nq, n, side)) + 1j * rng.normal(size=(nq, n, side))).astype(np.complex128)
    g_inf_np = (rng.normal(size=(nq, side, 2)) + 1j * rng.normal(size=(nq, side, 2))).astype(np.complex128)
    q_f_np = (rng.normal(size=(nq, n, 2)) + 1j * rng.normal(size=(nq, n, 2))).astype(np.complex128)
    rb_np = np.ones((nq,), dtype=np.float64) * 1e-12

    def _fake_members(panels, inf_in, nodes, active, *, mesh, density_gram, real_paired):
        return dict(
            g_eq=collectives.device_put_process_local(gram_np, sh),
            output_eq=collectives.device_put_process_local(out_eq_np, sh),
            g_inf=collectives.device_put_process_local(g_inf_np, sh),
            q_f=collectives.device_put_process_local(q_f_np, sh),
            rounding_bound=collectives.device_put_process_local(rb_np, rep),
        )

    reloaded_ok = [False]
    parked_tiers: list[str] = []
    parked_stores: list[object] = []

    class _FakeGramPlan:
        def solves_in_place(self, shape, dtype):
            return True

        def batched(self, gram, cut=0.0, donate=False, last=None, reload=None):
            assert callable(reload)
            rel_gram = reload()
            np.testing.assert_allclose(_gather_np(rel_gram), gram_np, rtol=0.0, atol=0.0)
            collectives.release_host_spill(rel_gram)
            reloaded_ok[0] = True
            gamma = collectives.device_put_process_local(np.ones((nq, side), dtype=np.float64) * 2.0, rep)
            u = collectives.device_put_process_local(np.broadcast_to(np.eye(side, dtype=np.complex128), (nq, side, side)).copy(), sh)
            return gamma, u

    class _FakeRitzPlan:
        def batched(self, t):
            return (
                collectives.device_put_process_local(np.ones((nq, side), dtype=np.float64), rep),
                collectives.device_put_process_local(np.broadcast_to(np.eye(side, dtype=np.complex128), (nq, side, side)).copy(), sh),
            )

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    monkeypatch.setattr(tc, "_over_live_room", lambda _m, _p: True)
    monkeypatch.setattr("gw.tangential_execution.kept_by_iteration", lambda *a, **k: False)
    monkeypatch.setattr("gw.tangential_execution.face_even_members", _fake_members)
    monkeypatch.setattr("gw.tangential_local.pack_panels", lambda *a, **k: [None, None, None])
    monkeypatch.setattr("gw.tangential_execution.even_gram_action_program", lambda *a, **k: (lambda g, ga, u: jnp.copy(g)))
    monkeypatch.setattr(tc, "_even_basis_program", lambda *a, **k: (lambda vecs, ga, u: jnp.copy(vecs["gz0"])))
    monkeypatch.setattr(
        "gw.tangential_execution.face_even_project",
        lambda st, basis, *, mesh: (
            np.testing.assert_allclose(_gather_np(st["output_eq"]), out_eq_np, rtol=0.0, atol=0.0),
            np.testing.assert_allclose(_gather_np(st["g_inf"]), g_inf_np, rtol=0.0, atol=0.0),
            np.testing.assert_allclose(_gather_np(st["q_f"]), q_f_np, rtol=0.0, atol=0.0),
            dict(t=basis),
        )[-1],
    )
    monkeypatch.setattr(
        "gw.tangential_execution._even_stage_programs",
        lambda *a, **k: (None, None, lambda st, poles, rot: ((st["t"], poles, rot), None, {})),
    )
    monkeypatch.setattr(tc, "_precompile_even_stage3_ahead", lambda *a, **k: None)

    from common import q_sweep as _qs_mod
    orig_alloc_out = _qs_mod.allocate_q_spill_output

    def _spy_alloc_out(*a, **k):
        st = orig_alloc_out(*a, **k)
        parked_tiers.append(st.tier)
        parked_stores.append(st)
        return st

    monkeypatch.setattr(_qs_mod, "allocate_q_spill_output", _spy_alloc_out)

    z_arr = collectives.device_put_process_local(np.zeros((nq, n, side), dtype=np.complex128), sh)
    tables = dict(
        points=np.ones((nq, side), dtype=np.complex128),
        order=np.zeros((nq, side), dtype=np.int32),
        active=np.ones((nq, side), dtype=bool),
    )
    states = [(None, z_arr, z_arr, z_arr)]
    model, _, _, _, _, _ = tc._face_reduce_even_compact(
        states, (z_arr,), tables,
        mesh=mesh, eigh_plans=(_FakeGramPlan(), _FakeRitzPlan()),
        width=nq, keep_budget=side, carrier=side,
        scratch_dir=str(tmp_path),
    )
    assert reloaded_ok == [True]
    assert parked_tiers == ["disk", "disk", "disk", "disk"]
    assert all(st.is_deleted() for st in parked_stores), "All parked DiskQStores must be released!"
    del model

    # Exception during gram_plan.batched must still release every parked DiskQStore!
    parked_stores.clear()

    class _BoomGramPlan(_FakeGramPlan):
        def batched(self, *a, **k):
            raise RuntimeError("eigh boom")

    with pytest.raises(RuntimeError, match="eigh boom"):
        tc._face_reduce_even_compact(
            [(None, z_arr, z_arr, z_arr)], (z_arr,), tables,
            mesh=mesh, eigh_plans=(_BoomGramPlan(), _FakeRitzPlan()),
            width=nq, keep_budget=side, carrier=side,
            scratch_dir=str(tmp_path),
        )
    assert len(parked_stores) == 4
    assert all(st.is_deleted() for st in parked_stores)


# ---------------------------------------------------------------------------
# 7. P0-7: CD (gw.cd.sigma) handles host/disk-spilled V_q & V_q_scr seamlessly
# ---------------------------------------------------------------------------


def _pin_cpu_room(monkeypatch, *, bytes_val: int = 4 << 30):
    """Keep tiny CPU CD unit tests deterministic when live host MemAvailable dips."""
    from common import gpu_utils
    from lxkit import memory as lx_mem

    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: float(bytes_val))
    monkeypatch.setattr(lx_mem, "room", lambda *, bucketed=True: int(bytes_val))


def test_p0_7_cd_sigma_handles_host_and_disk_spilled_vq_and_vq_scr(monkeypatch, tmp_path):
    from common import collectives
    from gw.cd import sigma as cd
    from symmetry_maps import QirrOperator

    _pin_cpu_room(monkeypatch)
    mesh = _mesh2x2()
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, "x", None, "y"))
    rng = np.random.default_rng(1007)

    grid = (2, 1, 1)
    nk, nb, ns, n = 2, 6, 1, 4
    c = lambda *s: (rng.normal(size=s) + 1j * rng.normal(size=s)).astype(np.complex128)
    psi = c(nk, nb, ns, n) / 4.0
    enk = np.sort(rng.uniform(-0.4, 0.4, (nk, nb)), axis=1)
    efermi = 0.0
    occ = (enk < efermi).astype(np.float64)
    a_v = c(nk, n, n) / 3.0
    b_v = c(nk, n, n) / 3.0
    v_np = np.einsum("qij,qkj->qik", a_v, a_v.conj()) + 0.5 * np.eye(n)[None]
    v_scr_np = np.einsum("qij,qkj->qik", b_v, b_v.conj()) + 0.4 * np.eye(n)[None]
    kq = np.array([[
        np.ravel_multi_index(
            tuple((np.array(np.unravel_index(k, grid)) - np.array(np.unravel_index(q, grid))) % grid), grid
        )
        for k in range(nk)
    ] for q in range(nk)])
    sym = NS(
        q_irr_full_idx=np.arange(nk), kq_map=kq.T,
        irr_idx_k=np.arange(nk), sym_idx_k=np.zeros(nk, int),
        sym_mats_k=np.zeros((2, 3, 3)), nk_red=nk, trs_allowed=True,
    )
    meta = NS(
        kgrid=grid, nkx=2, nky=1, nkz=1, nk_tot=nk, nspin=1, nspinor_wfnfile=1,
        b_id_4_chi_user=nb,
        mu_basis=NS(n_packed=n, n_logical=n, pack_operator=None),
    )
    m0, m1 = 1, 3
    slices = NS(sigma=slice(m0, m1), sigma_sum=slice(0, nb), full=slice(0, nb), b0=0, b4_logical=nb)
    wfns = NS(
        enk=jnp.asarray(enk), occ=jnp.asarray(occ), slices=slices,
        psi_nmu=jax.device_put(psi, face4), green_parent=None,
    )
    chi_b = c(nk, n, n) / 40.0

    def _fake_bank_chi0(wfns_, meta_, mesh_, z_ry, *, q_ids, mu_ry, rule_tolerance, slots, windows=None,
                        rule_capacity=None, rules_file=None, time_reversal=False, save_path=None, allow_partial=False,
                        band_windows=False, remote_margin_ry=None, print_fn=print):
        sh4 = NamedSharding(mesh_, P(None, None, "x", "y"))

        def chi(points):
            z = np.asarray(points, np.complex128).ravel()[:, None, None, None]
            return jax.device_put(
                chi_b[None] / (z - 0.9) - np.conj(np.swapaxes(chi_b, 1, 2))[None] / (z + 0.9), sh4,
            )

        return chi, dict(
            source="analytic test chi0", points=int(np.asarray(z_ry).size), windows=len(windows or []),
            rule_groups=[dict(sampled_error=0.0)], rule_nodes=0, rule_tolerance=float(rule_tolerance),
            band_windows=None,
        )

    monkeypatch.setattr(cd, "bank_chi0", _fake_bank_chi0)
    omega_grid = np.array([-0.15, 0.15], dtype=np.float64)

    v_dev = collectives.device_put_process_local(v_np, face3)
    v_scr_dev = collectives.device_put_process_local(v_scr_np, face3)

    def _run_cd(tag, vq_arg, vq_scr_arg):
        rdir = tmp_path / f"cd_{tag}"
        rdir.mkdir(exist_ok=True)
        handle = dict(
            V_q=vq_arg, V_q_scr=vq_scr_arg,
            imaginary_nodes=6, knot_step_ev=0.5, residue_reach_ev="auto",
            knot_chunk=4, band_tile=2, run_dir=str(rdir), dyson_layout="local",
        )
        res = cd.compute_sigma_c_cd_omega_grid(
            wfns, handle, meta, mesh, sym=sym, config=None,
            omega_grid_ry=omega_grid, efermi_ry=efermi,
            regularization_width_ry=0.05, print_fn=lambda *a: None, run_dir=str(rdir),
        )
        npz = np.load(rdir / "cd_sigma_own_energy.npz")
        return _gather_np(res.sigma_c_kij), np.asarray(npz["sigma_x_diag_ry"])

    ref_sc, ref_sx = _run_cd("ref", QirrOperator.whole_zone(v_dev), QirrOperator.whole_zone(v_scr_dev))

    v_hspill = collectives.spill_to_q_host(v_dev, delete=False)
    vs_hspill = collectives.spill_to_q_host(v_scr_dev, delete=False)
    v_dstore = _make_disk_q_store(v_np, face3, str(tmp_path), "cd_vq_disk")
    vs_dstore = _make_disk_q_store(v_scr_np, face3, str(tmp_path), "cd_vqscr_disk")
    v_hstore = _make_host_q_store(v_np, face3)
    vs_hstore = _make_host_q_store(v_scr_np, face3)
    try:
        variants = [
            ("QHostSpill", QirrOperator.whole_zone(v_hspill), QirrOperator.whole_zone(vs_hspill)),
            ("QDiskSpill", QirrOperator.whole_zone(v_dstore.raw), QirrOperator.whole_zone(vs_dstore.raw)),
            ("DiskQStore", QirrOperator.whole_zone(v_dstore), QirrOperator.whole_zone(vs_dstore)),
            ("HostQStore_raw", v_hstore, vs_hstore),
        ]
        for label, vq_v, vqs_v in variants:
            got_sc, got_sx = _run_cd(label, vq_v, vqs_v)
            np.testing.assert_allclose(got_sx, ref_sx, rtol=1e-12, atol=1e-12, err_msg=label)
            np.testing.assert_allclose(got_sc, ref_sc, rtol=1e-12, atol=1e-12, err_msg=label)
    finally:
        collectives.release_host_spill(v_hspill)
        collectives.release_host_spill(vs_hspill)
        v_dstore.release()
        vs_dstore.release()
        v_hstore.release()
        vs_hstore.release()


# ---------------------------------------------------------------------------
# 8. P1-5: minimax_screening opaque q_partner disk streaming & bitpacked host parity
# ---------------------------------------------------------------------------


def test_p1_5_minimax_screening_opaque_q_partner_disk_and_bitpacked_host(tmp_path):
    from common import collectives
    from gw import minimax_screening as ms

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(1015)

    # Use non-multiple-of-8 local extent (30 -> 15x15 local = 225 elems) to test packbits tail padding
    # while keeping n_valid = 3600 large enough for nonzero GN_PPM_EXTREME_TAIL_DIVISOR budget!
    nq, n_mu = 4, 30
    om_np = rng.uniform(0.5, 2.0, size=(nq, n_mu, n_mu)).astype(np.float64)
    # Plant orbit-closed extreme tails strictly within budget (n_valid=3600 -> budget=7; 4 <= 7)!
    om_np[0, 0, 1] = om_np[0, 1, 0] = om_np[3, 0, 1] = om_np[3, 1, 0] = 1e-4
    om_np[1, 0, 1] = om_np[1, 1, 0] = om_np[2, 0, 1] = om_np[2, 1, 0] = 5e2
    # Also plant one unmatched outlier (2 modes) that orbit closure should rescue (total low cands = 6 <= 7)
    om_np[0, 6, 7] = om_np[0, 7, 6] = 2e-4
    om_np[3, 6, 7] = om_np[3, 7, 6] = 1.1

    val_np = np.ones((nq, n_mu, n_mu), dtype=bool)
    b_np = (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)
    p_rows = np.array([3, 2, 1, 0], dtype=np.int32)
    q_star = np.ones(nq, dtype=np.int64)
    n_valid = int(np.sum(val_np))
    fallback_omega = 1.25

    def _opaque_partner(arr):
        return arr[jnp.asarray(p_rows)]

    # 1) Reference via q_partner_table on host
    om_ref_s = _make_host_q_store(om_np, sh)
    b_ref_s = _make_host_q_store(b_np, sh)
    v_ref_s = _make_host_q_store(val_np, sh)
    om_ref_out, b_ref_out, _, stats_ref = ms.finalize_host_staged_gn_ppm_fit(
        om_ref_s.raw, b_ref_s.raw, v_ref_s.raw,
        z_probe=1j, fallback_omega=fallback_omega, n_valid=n_valid,
        omega_min_raw=float(om_np.min()), omega_max_raw=float(om_np.max()),
        coarsen_extreme_tails=True, ordered=False,
        q_star=q_star, q_partner=_opaque_partner,
        q_partner_table=(p_rows, None), xy_mesh=mesh,
    )
    om_ref_arr = _gather_np(collectives.restore_any_host_spill(om_ref_out, consume=True))
    b_ref_arr = _gather_np(collectives.restore_any_host_spill(b_ref_out, consume=True))
    v_ref_s.release()
    assert stats_ref["n_tail_low"] > 0 and stats_ref["n_tail_high"] > 0

    # 2) Opaque q_partner (q_partner_table=None) on HOST tier (np.packbits bitpacked candidates)
    om_h_s = _make_host_q_store(om_np, sh)
    b_h_s = _make_host_q_store(b_np, sh)
    v_h_s = _make_host_q_store(val_np, sh)
    om_h_out, b_h_out, _, stats_h = ms.finalize_host_staged_gn_ppm_fit(
        om_h_s.raw, b_h_s.raw, v_h_s.raw,
        z_probe=1j, fallback_omega=fallback_omega, n_valid=n_valid,
        omega_min_raw=float(om_np.min()), omega_max_raw=float(om_np.max()),
        coarsen_extreme_tails=True, ordered=False,
        q_star=q_star, q_partner=_opaque_partner,
        q_partner_table=None, xy_mesh=mesh,
    )
    om_h_arr = _gather_np(collectives.restore_any_host_spill(om_h_out, consume=True))
    b_h_arr = _gather_np(collectives.restore_any_host_spill(b_h_out, consume=True))
    v_h_s.release()

    assert stats_h == stats_ref
    np.testing.assert_array_equal(om_h_arr, om_ref_arr)
    np.testing.assert_allclose(b_h_arr, b_ref_arr, rtol=0.0, atol=0.0)

    # 3) Opaque q_partner (q_partner_table=None) on DISK tier (streamed directly to DiskQStore, 0 cand RAM)
    om_d_s = _make_disk_q_store(om_np, sh, str(tmp_path), "mm_om")
    b_d_s = _make_disk_q_store(b_np, sh, str(tmp_path), "mm_b")
    v_d_s = _make_disk_q_store(val_np, sh, str(tmp_path), "mm_val")
    try:
        om_d_out, b_d_out, _, stats_d = ms.finalize_host_staged_gn_ppm_fit(
            om_d_s.raw, b_d_s.raw, v_d_s.raw,
            z_probe=1j, fallback_omega=fallback_omega, n_valid=n_valid,
            omega_min_raw=float(om_np.min()), omega_max_raw=float(om_np.max()),
            coarsen_extreme_tails=True, ordered=False,
            q_star=q_star, q_partner=_opaque_partner,
            q_partner_table=None, xy_mesh=mesh,
        )
        om_d_arr = _gather_np(collectives.restore_any_host_spill(om_d_out, consume=True))
        b_d_arr = _gather_np(collectives.restore_any_host_spill(b_d_out, consume=True))
        assert stats_d == stats_ref
        np.testing.assert_array_equal(om_d_arr, om_ref_arr)
        np.testing.assert_allclose(b_d_arr, b_ref_arr, rtol=0.0, atol=0.0)
    finally:
        om_d_s.release()
        b_d_s.release()
        v_d_s.release()


# ---------------------------------------------------------------------------
# 9. Critic O2 Regression Tests (P0-3, P0-4, P1-3, P1-4, P1-5, P2-1..P2-4)
# ---------------------------------------------------------------------------


def _make_cd_fixture(mesh, *, nk: int = 2, nb: int = 6, n: int = 4, m0: int = 0, m1: int = 3, fast_sx: bool = False):
    from common import collectives

    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, "x", None, "y"))
    rng = np.random.default_rng(2026)
    grid = (nk, 1, 1)
    c = lambda *s: (rng.normal(size=s) + 1j * rng.normal(size=s)).astype(np.complex128)
    psi = c(nk, nb, 1, n) / 4.0
    enk = np.sort(rng.uniform(-0.4, 0.4, (nk, nb)), axis=1)
    efermi = 0.0
    occ = (enk < efermi).astype(np.float64)
    a_v = c(nk, n, n) / 3.0
    b_v = c(nk, n, n) / 3.0
    v_np = np.einsum("qij,qkj->qik", a_v, a_v.conj()) + 0.5 * np.eye(n)[None]
    v_scr_np = np.einsum("qij,qkj->qik", b_v, b_v.conj()) + 0.4 * np.eye(n)[None]
    kq = np.array([[
        np.ravel_multi_index(
            tuple((np.array(np.unravel_index(k, grid)) - np.array(np.unravel_index(q, grid))) % grid), grid
        )
        for k in range(nk)
    ] for q in range(nk)])
    sym = NS(
        q_irr_full_idx=np.arange(nk), kq_map=kq.T,
        irr_idx_k=np.arange(nk), sym_idx_k=np.zeros(nk, int),
        sym_mats_k=np.zeros((2, 3, 3)), nk_red=nk, trs_allowed=True,
    )
    meta_kw = dict(
        kgrid=grid, nkx=nk, nky=1, nkz=1, nk_tot=nk, nspin=1, nspinor_wfnfile=1,
        b_id_4_chi_user=nb,
        mu_basis=NS(n_packed=n, n_logical=n, pack_operator=None),
    )
    if fast_sx:
        meta_kw.update(nb_sigma=nb, nelec=2, nspinor=1, n_rmu=n)
    meta = NS(**meta_kw)
    slices = NS(sigma=slice(m0, m1), sigma_sum=slice(0, nb), full=slice(0, nb), b0=0, b4_logical=nb)
    wfns_kw = dict(
        enk=jnp.asarray(enk), occ=jnp.asarray(occ), slices=slices,
        psi_nmu=jax.device_put(psi, face4), green_parent=None,
    )
    if fast_sx:
        wfns_kw.update(layout="face", psi_mun=jax.device_put(psi, face4))
    wfns = NS(**wfns_kw)
    chi_b = c(nk, n, n) / 40.0

    def _fake_bank_chi0(wfns_, meta_, mesh_, z_ry, *, q_ids, mu_ry, rule_tolerance, slots, windows=None,
                        rule_capacity=None, rules_file=None, time_reversal=False, save_path=None, allow_partial=False,
                        band_windows=False, remote_margin_ry=None, print_fn=print):
        sh4 = NamedSharding(mesh_, P(None, None, "x", "y"))

        def chi(points):
            z = np.asarray(points, np.complex128).ravel()[:, None, None, None]
            return jax.device_put(
                chi_b[None] / (z - 0.9) - np.conj(np.swapaxes(chi_b, 1, 2))[None] / (z + 0.9), sh4,
            )

        return chi, dict(
            source="analytic test chi0", points=int(np.asarray(z_ry).size), windows=len(windows or []),
            rule_groups=[dict(sampled_error=0.0)], rule_nodes=0, rule_tolerance=float(rule_tolerance),
            band_windows=None,
        )

    v_dev = collectives.device_put_process_local(v_np, face3)
    v_scr_dev = collectives.device_put_process_local(v_scr_np, face3)
    return NS(
        face3=face3, wfns=wfns, meta=meta, sym=sym, efermi=efermi,
        v_np=v_np, v_scr_np=v_scr_np, v_dev=v_dev, v_scr_dev=v_scr_dev,
        fake_bank_chi0=_fake_bank_chi0, omega_grid=np.array([-0.15, 0.15], dtype=np.float64),
    )


def test_critic_p0_3_cd_fast_sx_unwraps_device_q_store_and_resident_vsource(monkeypatch, tmp_path):
    """P0-3: _use_fast_sx=True must unwrap resident DeviceQStore/VSource to raw jax.Array,
    while keeping QStoreRowView and DiskQStore wrapped in VSource for cohsex_sigma."""
    from common import q_store
    from gw import cohsex_sigma
    from gw.cd import sigma as cd
    from gw.v_source import VSource
    from symmetry_maps import QirrOperator

    _pin_cpu_room(monkeypatch)
    mesh = _mesh2x2()
    fx = _make_cd_fixture(mesh, nk=2, nb=6, n=4, m0=0, m1=3, fast_sx=True)
    monkeypatch.setattr(cd, "bank_chi0", fx.fake_bank_chi0)

    seen_sx_args: list[object] = []

    def _spy_compute_sigma_x(wfns_, vq_arg, meta_, mesh_, *, occupation_state=None):
        seen_sx_args.append(vq_arg)
        return jnp.zeros((2, 6, 6), dtype=jnp.complex128)

    monkeypatch.setattr(cohsex_sigma, "compute_sigma_x", _spy_compute_sigma_x)

    dev_store = q_store.wrap_q_store(fx.v_dev, mesh_xy=mesh)
    row_view = dev_store.select_rows((0, 1))
    disk_store = _make_disk_q_store(fx.v_np, fx.face3, str(tmp_path), "p03_disk")

    def _run(tag, vq_in):
        seen_sx_args.clear()
        rdir = tmp_path / f"p03_{tag}"
        rdir.mkdir(exist_ok=True)
        handle = dict(
            V_q=vq_in, V_q_scr=QirrOperator.whole_zone(fx.v_scr_dev),
            imaginary_nodes=6, knot_step_ev=0.5, residue_reach_ev="auto",
            knot_chunk=4, band_tile=2, run_dir=str(rdir), dyson_layout="local",
        )
        cd.compute_sigma_c_cd_omega_grid(
            fx.wfns, handle, fx.meta, mesh, sym=fx.sym, config=None,
            omega_grid_ry=fx.omega_grid, efermi_ry=fx.efermi,
            regularization_width_ry=0.05, print_fn=lambda *a: None, run_dir=str(rdir),
        )
        assert len(seen_sx_args) == 1
        return seen_sx_args[0]

    try:
        # 1) QirrOperator(DeviceQStore) -> unwrapped raw jax.Array (NOT VSource!)
        arg1 = _run("qirr_dev_store", QirrOperator.whole_zone(dev_store))
        assert isinstance(arg1, QirrOperator)
        assert arg1.values is fx.v_dev
        assert not cohsex_sigma._is_host_interaction(arg1)

        # 2) Bare DeviceQStore -> unwrapped raw jax.Array
        arg2 = _run("bare_dev_store", dev_store)
        assert arg2 is fx.v_dev
        assert not cohsex_sigma._is_host_interaction(arg2)

        # 3) Resident VSource (_row_indices=None) -> unwrapped raw jax.Array
        arg3 = _run("resident_vsource", QirrOperator.whole_zone(VSource.of(fx.v_dev, mesh_xy=mesh)))
        assert isinstance(arg3, QirrOperator)
        assert arg3.values is fx.v_dev
        assert not cohsex_sigma._is_host_interaction(arg3)

        # 4) QStoreRowView on DeviceQStore -> stays VSource with _row_indices=(0, 1)
        arg4 = _run("dev_row_view", QirrOperator.whole_zone(row_view))
        assert isinstance(arg4, QirrOperator)
        assert isinstance(arg4.values, VSource)
        assert arg4.values._row_indices == (0, 1)
        assert cohsex_sigma._is_host_interaction(arg4)

        # 5) DiskQStore -> wrapped in disk VSource
        arg5 = _run("disk_store", QirrOperator.whole_zone(disk_store))
        assert isinstance(arg5, QirrOperator)
        assert isinstance(arg5.values, VSource)
        assert arg5.values.tier == "disk"
        assert cohsex_sigma._is_host_interaction(arg5)
    finally:
        disk_store.release()


def test_critic_p0_4_cd_materialize_coulomb_preserves_caller_owned_resident_row_view(monkeypatch, tmp_path):
    """P0-4: Resident QStoreRowView / VSource covering all rows (zero-copy alias of caller's jax.Array)
    must NEVER be deleted by CD's _materialize_cd_coulomb or finally cleanup."""
    from common import collectives, q_store
    from gw.cd import sigma as cd
    from gw.v_source import VSource
    from symmetry_maps import QirrOperator

    _pin_cpu_room(monkeypatch)
    mesh = _mesh2x2()

    # Case 1: 2-q full-row view (unpacked, need_pack=False) + 1-q full-row view (need_pack=True & False).
    for nk_case, need_pack_case in ((2, False), (1, False), (1, True)):
        fx = _make_cd_fixture(mesh, nk=nk_case, nb=6, n=4, m0=1, m1=3, fast_sx=False)
        monkeypatch.setattr(cd, "bank_chi0", fx.fake_bank_chi0)
        if need_pack_case:
            # Pad caller's resident array to width 6 with pack_operator slicing back to n=4.
            v_pad = np.zeros((nk_case, 6, 6), dtype=np.complex128)
            v_pad[:, :4, :4] = fx.v_np
            vs_pad = np.zeros((nk_case, 6, 6), dtype=np.complex128)
            vs_pad[:, :4, :4] = fx.v_scr_np
            v_caller = collectives.device_put_process_local(v_pad, fx.face3)
            vs_caller = collectives.device_put_process_local(vs_pad, fx.face3)

            def _pack_op(arr, *, spec=None, consume=False):
                # Must NEVER receive consume=True for caller-owned resident alias!
                assert consume is False, "pack_operator received consume=True for caller-owned resident alias!"
                return collectives.device_put_process_local(
                    np.asarray(jax.device_get(arr))[:, :4, :4], fx.face3,
                )

            fx.meta.mu_basis = NS(n_packed=4, n_logical=4, pack_operator=_pack_op)
        else:
            v_caller = fx.v_dev
            vs_caller = fx.v_scr_dev

        rows_all = tuple(range(nk_case))
        v_rv = VSource.of(q_store.wrap_q_store(v_caller, mesh_xy=mesh).select_rows(rows_all), mesh_xy=mesh)
        vs_rv = q_store.wrap_q_store(vs_caller, mesh_xy=mesh).select_rows(rows_all)

        rdir = tmp_path / f"p04_nk{nk_case}_pack{int(need_pack_case)}"
        rdir.mkdir(exist_ok=True)
        handle = dict(
            V_q=QirrOperator.whole_zone(v_rv),
            V_q_scr=QirrOperator.whole_zone(vs_rv),
            imaginary_nodes=6, knot_step_ev=0.5, residue_reach_ev="auto",
            knot_chunk=4, band_tile=2, run_dir=str(rdir), dyson_layout="local",
        )
        cd.compute_sigma_c_cd_omega_grid(
            fx.wfns, handle, fx.meta, mesh, sym=fx.sym, config=None,
            omega_grid_ry=fx.omega_grid, efermi_ry=fx.efermi,
            regularization_width_ry=0.05, print_fn=lambda *a: None, run_dir=str(rdir),
        )
        assert not v_caller.is_deleted(), f"Caller V_q deleted! nk={nk_case} pack={need_pack_case}"
        assert not vs_caller.is_deleted(), f"Caller V_q_scr deleted! nk={nk_case} pack={need_pack_case}"
        # Values still readable and intact
        _ = _gather_np(v_caller)
        _ = _gather_np(vs_caller)


def test_critic_p1_3_no_class4_double_subtraction_of_committed_host_spills(monkeypatch, tmp_path):
    """P1-3: screening._compute_static_w_host_staged, response_bank._spill_line_panels,
    and tangential_constructor._face_reduce_even_compact must pass live_host_bytes=0.0
    for already-committed host spills (no Class-4 MemAvailable double-subtraction)."""
    from common import collectives, q_sweep as qs_mod, sanity
    from gw import response_bank as rb, screening, tangential_constructor as tc
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(1303)
    nq, mu = 2, 4

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "0")
    recorded_live: list[tuple[str, float]] = []
    orig_alloc = qs_mod.allocate_q_spill_output

    def _spy_alloc(*args, **kwargs):
        recorded_live.append((str(kwargs.get("tag", "")), float(kwargs.get("live_host_bytes", 0.0))))
        return orig_alloc(*args, **kwargs)

    monkeypatch.setattr(qs_mod, "allocate_q_spill_output", _spy_alloc)

    # 1) response_bank._spill_line_panels with 3 host-spilled arrays -> every call gets live_host_bytes=0.0
    arr = lambda: collectives.device_put_process_local(
        (rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))).astype(np.complex128), sh,
    )
    sp = rb._spill_line_panels(
        dict(sample=0, panels={"charge": arr(), "spin": arr()}, cross={"charge": arr()}),
        scratch_dir=str(tmp_path),
    )
    try:
        lp_calls = [(t, v) for t, v in recorded_live if t.startswith("line_panel_")]
        assert len(lp_calls) == 3
        assert all(v == 0.0 for _, v in lp_calls), f"Unexpected live_host_bytes in _spill_line_panels: {lp_calls}"
    finally:
        rb._release_line_panels([((0, nq), sp)])

    # 2) screening._compute_static_w_host_staged -> w0_static receives live_host_bytes=0.0
    recorded_live.clear()
    v_np = np.stack([np.eye(mu) * (2.0 + q) for q in range(nq)]).astype(np.complex128)
    chi_np = np.stack([-0.05 * np.eye(mu) for _ in range(nq)]).astype(np.complex128)
    v_host = collectives.spill_to_q_host(collectives.device_put_process_local(v_np, sh), delete=True)
    meta = NS(n_rmu=mu, nk_tot=nq, kgrid=(2, 1, 1))
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(nq, dtype=np.int32))
    cfg = NS(screening=NS(w_band_tail=True), head=NS(correction="off"), write_restart_tensors=False)
    monkeypatch.setattr("gw.v_q_g_flat.q_wedge", lambda **k: None)
    monkeypatch.setattr(sanity, "sanity_enabled", lambda: False)
    monkeypatch.setattr(
        screening, "_build_chi0_for_role",
        lambda *a, **k: (collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, sh), delete=True), False),
    )
    monkeypatch.setattr("gw.ppm_pipeline.release_la_workspace", lambda _m: None)

    def _fake_solve(V_in, chi_in, meta_, mesh_, *, out_host=None, **kw):
        for q in range(nq):
            wq = collectives.device_put_process_local(v_np[q : q + 1], sh)
            collectives.write_q_host_slice(out_host, q, wq, delete=True)
        collectives.release_host_spill(chi_in)
        return out_host

    monkeypatch.setattr("gw.w_isdf.solve_w", _fake_solve)
    w0_op, w0_g = screening._compute_static_w_host_staged(
        None, QirrOperator.whole_zone(v_host), None, e_ref=0.0, sym=sym, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh, direct_w0_path=None,
        run_dir=str(tmp_path), print_fn=lambda *a, **k: None,
    )
    try:
        w0_calls = [(t, v) for t, v in recorded_live if t == "w0_static"]
        assert w0_calls == [("w0_static", 0.0)]
    finally:
        collectives.release_host_spill(w0_op.values)
        collectives.release_host_spill(w0_g)
        collectives.release_host_spill(v_host)

    # 3) tangential_constructor._face_reduce_even_compact -> all 4 parked host stores pass live_host_bytes=0.0
    recorded_live.clear()
    gram_np = np.stack([np.eye(mu) * 2.0 for _ in range(nq)]).astype(np.complex128)
    monkeypatch.setattr(tc, "_over_live_room", lambda _m, _p: True)
    monkeypatch.setattr("gw.tangential_execution.kept_by_iteration", lambda *a, **k: False)
    monkeypatch.setattr(
        "gw.tangential_execution.face_even_members",
        lambda *a, **k: dict(
            g_eq=collectives.device_put_process_local(gram_np, sh),
            output_eq=arr(), g_inf=collectives.device_put_process_local(np.zeros((nq, mu, 2), np.complex128), sh),
            q_f=collectives.device_put_process_local(np.zeros((nq, mu, 2), np.complex128), sh),
            rounding_bound=collectives.device_put_process_local(np.ones((nq,), np.float64) * 1e-12, rep),
        ),
    )
    monkeypatch.setattr("gw.tangential_local.pack_panels", lambda *a, **k: [None, None, None])
    monkeypatch.setattr("gw.tangential_execution.even_gram_action_program", lambda *a, **k: (lambda g, ga, u: jnp.copy(g)))
    monkeypatch.setattr(tc, "_even_basis_program", lambda *a, **k: (lambda vecs, ga, u: jnp.copy(vecs["gz0"])))
    monkeypatch.setattr("gw.tangential_execution.face_even_project", lambda st, basis, *, mesh: dict(t=basis))
    monkeypatch.setattr(
        "gw.tangential_execution._even_stage_programs",
        lambda *a, **k: (None, None, lambda st, poles, rot: ((st["t"], poles, rot), None, {})),
    )
    monkeypatch.setattr(tc, "_precompile_even_stage3_ahead", lambda *a, **k: None)

    class _GP:
        def solves_in_place(self, s, d): return True
        def batched(self, gram, cut=0.0, donate=False, last=None, reload=None):
            return (
                collectives.device_put_process_local(np.ones((nq, mu), np.float64), rep),
                collectives.device_put_process_local(gram_np, sh),
            )

    class _RP:
        def batched(self, t):
            return (
                collectives.device_put_process_local(np.ones((nq, mu), np.float64), rep),
                collectives.device_put_process_local(gram_np, sh),
            )

    z_arr = collectives.device_put_process_local(np.zeros((nq, mu, mu), dtype=np.complex128), sh)
    tables = dict(
        points=np.ones((nq, mu), dtype=np.complex128),
        order=np.zeros((nq, mu), dtype=np.int32),
        active=np.ones((nq, mu), dtype=bool),
    )
    tc._face_reduce_even_compact(
        [(None, z_arr, z_arr, z_arr)], (z_arr,), tables,
        mesh=mesh, eigh_plans=(_GP(), _RP()),
        width=nq, keep_budget=mu, carrier=mu, scratch_dir=str(tmp_path),
    )
    tc_calls = [(t, v) for t, v in recorded_live if t.startswith("tan_park_")]
    assert len(tc_calls) == 4
    assert all(v == 0.0 for _, v in tc_calls), f"Unexpected live_host_bytes in tangential_constructor: {tc_calls}"


def test_critic_p1_4_cd_fast_sx_skips_or_releases_v_irr_and_unwinds_on_error(monkeypatch, tmp_path):
    """P1-4:
    (a) _use_fast_sx=True & V_q_scr is not V_q -> V_q is never materialized before compute_sigma_x.
    (b) _use_fast_sx=True & V_q_scr is V_q -> owned v_irr is released before bank_chi0 runs.
    (c) _use_fast_sx=False & bank_chi0 raises -> owned v_irr is released in finally."""
    from common import q_store
    from gw import cohsex_sigma, response_bank as rb
    from gw.cd import sigma as cd
    from symmetry_maps import QirrOperator

    _pin_cpu_room(monkeypatch)
    mesh = _mesh2x2()

    # (a) _use_fast_sx=True, distinct V_q (disk) and V_q_scr (disk) -> 0 reads on V_q before compute_sigma_x
    fx_a = _make_cd_fixture(mesh, nk=2, nb=6, n=4, m0=0, m1=3, fast_sx=True)
    vq_disk = _make_disk_q_store(fx_a.v_np, fx_a.face3, str(tmp_path), "p14a_vq")
    vqs_disk = _make_disk_q_store(fx_a.v_scr_np, fx_a.face3, str(tmp_path), "p14a_vqs")
    vq_reads_before_sx = [0]
    in_sx = [False]
    orig_get = q_store.DiskQStore.get_device

    def _spy_get(self, *a, **k):
        if self is vq_disk and not in_sx[0]:
            vq_reads_before_sx[0] += 1
        return orig_get(self, *a, **k)

    def _spy_sx(wfns_, vq_arg, meta_, mesh_, *, occupation_state=None):
        in_sx[0] = True
        return jnp.zeros((2, 6, 6), dtype=jnp.complex128)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(cd, "bank_chi0", fx_a.fake_bank_chi0)
            mp.setattr(q_store.DiskQStore, "get_device", _spy_get)
            mp.setattr(cohsex_sigma, "compute_sigma_x", _spy_sx)
            rdir = tmp_path / "p14a"
            rdir.mkdir()
            handle = dict(
                V_q=QirrOperator.whole_zone(vq_disk),
                V_q_scr=QirrOperator.whole_zone(vqs_disk),
                imaginary_nodes=6, knot_step_ev=0.5, residue_reach_ev="auto",
                knot_chunk=4, band_tile=2, run_dir=str(rdir), dyson_layout="local",
            )
            cd.compute_sigma_c_cd_omega_grid(
                fx_a.wfns, handle, fx_a.meta, mesh, sym=fx_a.sym, config=None,
                omega_grid_ry=fx_a.omega_grid, efermi_ry=fx_a.efermi,
                regularization_width_ry=0.05, print_fn=lambda *a: None, run_dir=str(rdir),
            )
        assert vq_reads_before_sx == [0], "V_q must not be materialized before compute_sigma_x when V_q_scr is not V_q"
        assert in_sx == [True]
    finally:
        vq_disk.release()
        vqs_disk.release()

    # (b) _use_fast_sx=True, V_q_scr is V_q (disk) -> v_irr deleted immediately after sqrt_v, before bank_chi0
    fx_b = _make_cd_fixture(mesh, nk=2, nb=6, n=4, m0=0, m1=3, fast_sx=True)
    vq_disk_b = _make_disk_q_store(fx_b.v_np, fx_b.face3, str(tmp_path), "p14b_vq")
    captured_v: list[object] = []
    deleted_at_bank_chi0 = [False]
    orig_alg = rb._coulomb_algebra

    def _spy_alg(*a, **k):
        fn = orig_alg(*a, **k)

        def _wrapped(v_in):
            captured_v.append(v_in)
            return fn(v_in)

        return _wrapped

    def _spy_bank_chi0(*a, **k):
        assert len(captured_v) == 1
        deleted_at_bank_chi0[0] = bool(captured_v[0].is_deleted())
        return fx_b.fake_bank_chi0(*a, **k)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(rb, "_coulomb_algebra", _spy_alg)
            mp.setattr(cd, "bank_chi0", _spy_bank_chi0)
            mp.setattr(
                cohsex_sigma, "compute_sigma_x",
                lambda *a, **k: jnp.zeros((2, 6, 6), dtype=jnp.complex128),
            )
            rdir = tmp_path / "p14b"
            rdir.mkdir()
            handle = dict(
                V_q=QirrOperator.whole_zone(vq_disk_b),
                imaginary_nodes=6, knot_step_ev=0.5, residue_reach_ev="auto",
                knot_chunk=4, band_tile=2, run_dir=str(rdir), dyson_layout="local",
            )
            cd.compute_sigma_c_cd_omega_grid(
                fx_b.wfns, handle, fx_b.meta, mesh, sym=fx_b.sym, config=None,
                omega_grid_ry=fx_b.omega_grid, efermi_ry=fx_b.efermi,
                regularization_width_ry=0.05, print_fn=lambda *a: None, run_dir=str(rdir),
            )
        assert deleted_at_bank_chi0 == [True], "Owned v_irr must be freed immediately after sqrt_v when _use_fast_sx=True"
    finally:
        vq_disk_b.release()

    # (c) _use_fast_sx=False, disk V_q, exception in bank_chi0 -> owned v_irr released in finally
    fx_c = _make_cd_fixture(mesh, nk=2, nb=6, n=4, m0=1, m1=3, fast_sx=False)
    vq_disk_c = _make_disk_q_store(fx_c.v_np, fx_c.face3, str(tmp_path), "p14c_vq")
    captured_c: list[object] = []

    def _spy_alg_c(*a, **k):
        fn = orig_alg(*a, **k)

        def _wrapped(v_in):
            captured_c.append(v_in)
            return fn(v_in)

        return _wrapped

    try:
        with monkeypatch.context() as mp:
            mp.setattr(rb, "_coulomb_algebra", _spy_alg_c)
            mp.setattr(cd, "bank_chi0", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("chi0 boom")))
            rdir = tmp_path / "p14c"
            rdir.mkdir()
            handle = dict(
                V_q=QirrOperator.whole_zone(vq_disk_c),
                imaginary_nodes=6, knot_step_ev=0.5, residue_reach_ev="auto",
                knot_chunk=4, band_tile=2, run_dir=str(rdir), dyson_layout="local",
            )
            with pytest.raises(RuntimeError, match="chi0 boom"):
                cd.compute_sigma_c_cd_omega_grid(
                    fx_c.wfns, handle, fx_c.meta, mesh, sym=fx_c.sym, config=None,
                    omega_grid_ry=fx_c.omega_grid, efermi_ry=fx_c.efermi,
                    regularization_width_ry=0.05, print_fn=lambda *a: None, run_dir=str(rdir),
                )
        assert len(captured_c) == 1 and captured_c[0].is_deleted()
    finally:
        vq_disk_c.release()


def test_critic_p1_5_screening_host_hold_and_probe_growth_disk_w0(monkeypatch, tmp_path):
    """P1-5: When W0_op_host.values is QDiskSpill (direct_w0=None), record_host_hold must pass
    disk_backed_w0=True and _probe_host_growth must NOT subtract _qm_live for disk-backed W0."""
    import contextlib
    from common import collectives, gpu_utils, sanity
    from gw import screening
    from gw._screening_plan import ScreeningHostStagingPlan, _screening_host_bytes
    from gw.screening import ScreeningRequest
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 2, 4
    v_np = np.stack([np.eye(mu) * (2.0 + q) for q in range(nq)]).astype(np.complex128)
    w0_np = np.stack([np.eye(mu) * (1.5 + 0.5 * q) for q in range(nq)]).astype(np.complex128)
    chi_np = np.stack([-0.1 * np.eye(mu) for _ in range(nq)]).astype(np.complex128)
    wp_np = np.stack([np.eye(mu) * (1.8 + 0.2 * q) for q in range(nq)]).astype(np.complex128)

    meta = NS(n_rmu=mu, nk_tot=nq, kgrid=(2, 1, 1), mu_active_mask=np.ones(mu, dtype=bool))
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(nq, dtype=np.int32))
    cfg = NS(
        ppm=NS(fallback_omega=1.0),
        head=NS(correction="off"),
        screening=NS(w_band_tail=True),
        write_restart_tensors=False,
    )
    host_plan = ScreeningHostStagingPlan(
        mode="host_staged", dyson_tier=2, disk_backed_w0=False, reason="test_p15",
        resident_peak_bytes=1e9, staged_peak_bytes=1e8, dyson_t2_bytes=1e8,
        budget_bytes=1e9, host_bytes=1e8, disk_backed_poles=False, disk_backed_chi0=False,
    )
    monkeypatch.setenv("LORRAX_DISK_POLES", "0")
    monkeypatch.setattr(sanity, "sanity_enabled", lambda: False)
    monkeypatch.setattr("gw.gw_init_vcoul.resolve_screened_coulomb", lambda V, **k: (V, False))
    monkeypatch.setattr(screening, "_stage_v_host_operator", lambda op, **k: (op, None, False))
    monkeypatch.setattr(
        screening, "_build_probe_quadrature",
        lambda *a, **k: (NS(node_count=1), True, False),  # on_imag=True, on_real=False -> GN-PPM
    )
    monkeypatch.setattr(
        screening, "_build_chi0_for_role",
        lambda *a, **k: (collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, sh), delete=True), False),
    )
    monkeypatch.setattr("gw.ppm_pipeline.release_la_workspace", lambda _m: None)
    monkeypatch.setattr("gw.v_q_g_flat.q_wedge", lambda **k: None)

    holds: list[float] = []
    growths: list[float] = []
    monkeypatch.setattr(gpu_utils, "record_host_hold", lambda _k, b: holds.append(float(b)))
    monkeypatch.setattr(
        screening, "vacate_psi_faces_for_class2",
        lambda *a, **k: (growths.append(float(k.get("pending_host_growth_bytes", -1.0))), contextlib.nullcontext())[1],
    )

    def _fake_solve_w(V_in, chi_in, meta_, mesh_, *, on_q_solved=None, **kw):
        for q in range(nq):
            wq = collectives.device_put_process_local(wp_np[q : q + 1], sh)
            on_q_solved(q, wq)
            collectives.release_host_spill(wq)
        collectives.release_host_spill(chi_in)

    monkeypatch.setattr("gw.w_isdf.solve_w", _fake_solve_w)

    # Expected _m_live and _qm_live (ranks = 4 on 2x2 mesh):
    m_live = float(16 * mu * mu) / 4.0
    qm_live = float(nq) * m_live

    # Case 1: Static-only with disk W0 -> record_host_hold gets disk_backed_w0=True
    v_host_1 = collectives.spill_to_q_host(collectives.device_put_process_local(v_np, sh), delete=True)
    w0_disk_1 = _make_disk_q_store(w0_np, sh, str(tmp_path), "p15_w0_s").raw
    monkeypatch.setattr(screening, "_compute_static_w_host_staged", lambda *a, **k: (QirrOperator.whole_zone(w0_disk_1), None))
    res1 = screening.compute_screening_host_staged(
        None, QirrOperator.whole_zone(v_host_1),
        [ScreeningRequest(omega_ry=0.0j, role="static")],
        quad=NS(node_count=1), e_ref=0.0, sym=sym, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh, host_plan=host_plan,
        run_dir=str(tmp_path), _force_posix_io=False, print_fn=lambda *a, **k: None,
    )
    try:
        exp_static = _screening_host_bytes(
            qm_live, is_ppm=False, trs_allowed=True, disk_backed_v=False, disk_backed_w0=True,
            m_bytes=m_live, release_v=False, release_w0=False, eager_head_fold=False,
        )
        assert holds[-1] == pytest.approx(exp_static)
    finally:
        screening.release_screening_spills(res1)
        collectives.release_host_spill(v_host_1)
        collectives.release_host_spill(w0_disk_1)

    # Case 2: Static + Probe with disk V and disk W0, release_v=True, release_w0=True, ordered=False
    # Neither disk V nor disk W0 frees host RAM, so _probe_host_growth == 0.5625 * nq * m_live (NOT 0.0!).
    holds.clear()
    growths.clear()
    v_disk_2 = _make_disk_q_store(v_np, sh, str(tmp_path), "p15_v_p").raw
    w0_disk_2 = _make_disk_q_store(w0_np, sh, str(tmp_path), "p15_w0_p").raw
    monkeypatch.setattr(screening, "_compute_static_w_host_staged", lambda *a, **k: (QirrOperator.whole_zone(w0_disk_2), None))
    res2 = screening.compute_screening_host_staged(
        None, QirrOperator.whole_zone(v_disk_2),
        [ScreeningRequest(omega_ry=0.0j, role="static"), ScreeningRequest(omega_ry=1.0j, role="probe")],
        quad=NS(node_count=1), e_ref=0.0, sym=sym, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh, host_plan=host_plan,
        release_v=True, release_w0=True,
        run_dir=str(tmp_path), _force_posix_io=False, print_fn=lambda *a, **k: None,
    )
    try:
        exp_probe_hold = _screening_host_bytes(
            qm_live, is_ppm=True, trs_allowed=True, disk_backed_v=True, disk_backed_w0=True,
            m_bytes=m_live, release_v=True, release_w0=True, eager_head_fold=False,
            disk_backed_poles=False, disk_backed_chi0=False,
        )
        assert holds[-1] == pytest.approx(exp_probe_hold)
        assert growths[-1] == pytest.approx(0.5625 * qm_live), (
            f"Disk V/W0 must not be subtracted from _probe_host_growth: got {growths[-1]}"
        )
    finally:
        screening.release_screening_spills(res2)
        collectives.release_host_spill(v_disk_2)
        collectives.release_host_spill(w0_disk_2)


def test_critic_p2_1_tangential_screening_unwinding_and_secondary_release_error(monkeypatch, tmp_path):
    """P2-1: _unwinding is captured before inner try: so secondary release errors are suppressed
    when unwinding an original exception, while the original exception propagates."""
    import inspect
    from gw import tangential_screening as ts

    src = inspect.getsource(ts.screen_tangential_poles)
    assert "_unwinding = (_sys_rel.exc_info()[1] is not None)" in src
    assert "if not _unwinding:" in src

    mesh = _mesh2x2()
    rel_calls = [0]

    class _BoomResident:
        fits = True

        def release(self):
            rel_calls[0] += 1
            raise OSError("secondary release failure")

    ledger = NS(live_stages=())
    meta = NS(
        mu_basis=NS(n_packed=4, n_logical=4, lattice=np.eye(3), canonical_indices=np.arange(4)),
        tangential_capacity=ledger,
        tangential_recipe={},
        n_rmu=4, nk_tot=1, nspinor=1, kgrid=(1, 1, 1),
    )
    cfg = NS(
        bispinor=False, restart=False, write_poles=False,
        debug=NS(write_w=False), head=NS(correction="off"), screening=NS(diagrams="w_rpa"),
    )
    sym = NS(trs_allowed=True, q_irr_full_idx=np.array([0], dtype=np.int32))
    monkeypatch.setattr(ts, "tangential_identity", lambda *a, **k: {"id": 1})
    monkeypatch.setattr(ts, "_tangential_tables", lambda *a, **k: {})
    monkeypatch.setattr(ts, "_bank_residence", lambda *a, **k: (_BoomResident(), {"residence": "file", "stage": "s", "reason": "r"}))
    monkeypatch.setattr("file_io.tangential_store.initialize_tangential_bank", lambda *a, **k: None)
    monkeypatch.setattr(ts, "_record_receipt", lambda *a, **k: None)
    monkeypatch.setattr("gw.w_isdf.produce_w_bank", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("primary bank boom")))

    with pytest.raises(RuntimeError, match="primary bank boom"):
        ts.screen_tangential_poles(
            NS(), None, meta, cfg, mesh_xy=mesh, sym=sym,
            centroid_indices=np.arange(4), run_dir=str(tmp_path), label="p21",
            wfn=None, wfn_fingerprint_binding=None, tensors_filename=None,
            occupation_state=None, print_fn=lambda *a, **k: None,
        )
    assert rel_calls == [1]
    assert ledger.live_stages == ()


def test_critic_p2_2_bank_coulomb_resolve_host_budget_and_cent1_fallback(monkeypatch, tmp_path):
    """P2-2: _CoulombRootHolder delegates stage_plan host cap to resolve_host_budget(..., host_fraction=0.50)
    and checks cent[1] when cent[0] is None in .tier."""
    from common import stage_plan as sp_mod
    from gw import _bank_coulomb as bc

    mesh = _mesh2x2()
    seen_budget_calls: list[tuple[str, float]] = []

    def _spy_resolve(stage_name, *, stage_plan=None, host_fraction=1.0, **kw):
        seen_budget_calls.append((stage_name, float(host_fraction)))
        return 1.0  # tiny budget forces predicted tier = "disk"

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "auto")
    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(sp_mod, "resolve_host_budget", _spy_resolve)

    fake_sp = NS(host_budget_bytes=10 << 30)
    holder = bc._CoulombRootHolder(
        meta=NS(mu_basis=None), config=NS(), bank_io={}, mesh_xy=mesh,
        n_q=4, n=8, dyson=NS(), dyson_is_local=False,
        spill_cache_fn=lambda **k: None,
        predict_staged_fn=lambda *a, **k: True,
        stage_plan=fake_sp,
    )
    assert seen_budget_calls == [("response_bank.coulomb_roots_host", 0.5)]
    assert holder.tier == "disk"

    # cent[0] is None, cent[1] is a HostQStore -> .tier falls back to cent[1] and returns "host"
    sh = NamedSharding(mesh, P(None, "x", "y"))
    st_host = _make_host_q_store(np.zeros((2, 4, 4), dtype=np.complex128), sh)
    cache_key = ("p22_key",)
    cache_dict = {cache_key: (None, st_host)}
    try:
        holder._coulomb_roots_cache = lambda: cache_dict
        holder._cache_key = lambda: cache_key
        assert holder.tier == "host"
    finally:
        st_host.release()


def test_critic_p2_3_dyson_v_plus_cache_failed_flush_not_populated(monkeypatch, tmp_path):
    """P2-3: If DiskQStore.flush(agree=True) raises, failed slots must NOT be marked in _populated
    and self.computes must NOT be incremented."""
    from common import collectives, q_store
    from gw import response_bank as rb

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 4
    h_np = np.stack([np.eye(n) * (1.0 + q) for q in range(nq)]).astype(np.complex128)

    monkeypatch.setattr(rb, "_V_PLUS_DISK_MIN_N", 1)
    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(collectives, "should_use_disk_q_spill", lambda **_k: True)
    monkeypatch.setattr("common.stage_plan.resolve_host_budget", lambda *_a, **_k: 1 << 20)

    cache = rb._DysonVPlusCache(
        mesh_xy=mesh, n_q=nq, n=n, reuse_expected=True, scratch_dir=str(tmp_path),
    )
    assert cache._face_tier == "disk"
    orig_flush = q_store.DiskQStore.flush
    fail_flush = [True]

    def _maybe_fail_flush(self, *, agree=False):
        if fail_flush[0]:
            raise RuntimeError("disk flush EIO")
        return orig_flush(self, agree=agree)

    monkeypatch.setattr(q_store.DiskQStore, "flush", _maybe_fail_flush)
    try:
        # 1) compute_and_store_1q fails on flush -> q=0 not in _populated, computes == 0
        with pytest.raises(RuntimeError, match="disk flush EIO"):
            cache.compute_and_store_1q(0, collectives.device_put_process_local(h_np[0:1], sh), consume_h=True)
        assert 0 not in cache._populated and cache.computes == 0

        # 2) Unpopulated compute_and_store_span fails on flush -> [1, 2] not in _populated, computes == 0
        with pytest.raises(RuntimeError, match="disk flush EIO"):
            cache.compute_and_store_span(1, 3, collectives.device_put_process_local(h_np[1:3], sh), donate_h=True)
        assert not cache._populated and cache.computes == 0

        # 3) Partially-populated compute_and_store_span: populate q=0 cleanly, then fail flush on [0, 2)
        fail_flush[0] = False
        v0 = cache.compute_and_store_1q(0, collectives.device_put_process_local(h_np[0:1], sh), consume_h=True)
        collectives.release_host_spill(v0)
        assert cache._populated == {0} and cache.computes == 1

        fail_flush[0] = True
        with pytest.raises(RuntimeError, match="disk flush EIO"):
            cache.compute_and_store_span(0, 2, collectives.device_put_process_local(h_np[0:2], sh), donate_h=True)
        assert cache._populated == {0} and cache.computes == 1
    finally:
        fail_flush[0] = False
        cache.close()


def test_critic_p2_4_spill_line_panels_releases_remaining_unspilled_arrays(monkeypatch, tmp_path):
    """P2-4: On mid-dict exception in _spill_line_panels, already-spilled stores AND remaining
    unspilled GPU arrays in panels/cross are all released."""
    from common import collectives, q_sweep as qs_mod
    from gw import response_bank as rb

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    arr_a = collectives.device_put_process_local(np.ones((2, 4, 4), dtype=np.complex128), sh)
    arr_b = collectives.device_put_process_local(np.ones((2, 4, 4), dtype=np.complex128), sh)
    arr_c = collectives.device_put_process_local(np.ones((2, 4, 4), dtype=np.complex128), sh)

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    orig_alloc = qs_mod.allocate_q_spill_output
    allocated: list[object] = []

    def _fail_on_second(*a, **k):
        if len(allocated) >= 1:
            raise RuntimeError("alloc boom on second panel")
        st = orig_alloc(*a, **k)
        allocated.append(st)
        return st

    monkeypatch.setattr(qs_mod, "allocate_q_spill_output", _fail_on_second)
    with pytest.raises(RuntimeError, match="alloc boom on second panel"):
        rb._spill_line_panels(
            dict(sample=0, panels={"a": arr_a, "b": arr_b}, cross={"c": arr_c}),
            scratch_dir=str(tmp_path),
        )
    assert len(allocated) == 1 and allocated[0].is_deleted()
    assert arr_a.is_deleted()
    assert arr_b.is_deleted()
    assert arr_c.is_deleted()
