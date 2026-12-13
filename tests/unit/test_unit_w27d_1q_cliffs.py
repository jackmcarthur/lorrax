"""Wave 27D Builder B P4 unit tests (4-device CPU 2x2 mesh):
1. MF-A: R82 + HloEvaluator-safe outer-schedule optimization_barrier in
   isdf.core._c_q_parent_program (ns=1, 2, 4 single-term & multi-term).
2. Cliff #1: Direct QHostSpill streaming in c_q_from_psi_sm (0 B full-C_q GPU alloc)
   -> factor_c_q(C_host) 1-q QHostSpill eigh without re-spill (ns=1 & ns=2,
   with/without pad_active_mask, nt > 1, ahead precompile, < 1e-13 parity).
3. Cliff #2a: ZetaG._contract_v_face_1q_host(..., return_host_spill=True)
   returns QHostSpill directly without restore_q_host_spill_streaming (< 1e-13 parity),
   plus full C_host -> B_host -> V_host chain parity.
4. End-to-end Stage-1/Stage-2 QHostSpill V_q handoff:
   - v_q_g_flat _measure_covariance_host_spill & _project_fixed_q_host_spill parity
   - gw_init _canonical_coulomb_stats (parents & strict 1-q reciprocity) & _coulomb_on_wedge 1-q packing
   - file_io.restart_bundle.open_restart_bundle_v3_session 1-q streaming write of QHostSpill V_qmunu
   - gw_jax._prepare_oneshot_host_staging & _format_isdf_layout_receipt zero-restore handoff.
"""
from __future__ import annotations

import contextlib
import dataclasses
import inspect
from types import SimpleNamespace

import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _kconv_xla_fallback_on_ffiless_cpu():
    """Use native kconv when available; fall back to xla_reference on FFI-less CPU."""
    from ffi import fft as ffi_fft

    use_xla = False
    if jax.devices()[0].platform == "cpu":
        try:
            from ffi.common import ffi_loader
            ok, _ = ffi_loader.probe_target("lorrax_mklfft_flat_k", "cpu")
            use_xla = not ok
        except Exception:
            use_xla = True
    ctx = ffi_fft.xla_reference() if use_xla else contextlib.nullcontext()
    with ctx:
        yield


@pytest.fixture(autouse=True)
def _stable_cpu_budget(monkeypatch):
    from lxkit import memory
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    monkeypatch.setattr(memory, "_HOOK", dict(memory._HOOK))
    memory.set_budget(2 << 30)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip(f"needs 4 devices (2x2 mesh), got {devs.size}")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _rand_c128(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


def _make_cct_fixture(mesh, *, ns: int, seed: int, n_logical: int = 14):
    """Build a 2x2 square-mesh CentroidKUnfoldPlan + parent faces (supports ns=1,2,4 & pad)."""
    from common.collectives import device_put_process_local
    from common.grouped_layout import build_square_grouped_shard_layout
    from distrib_la import gemm_plan
    from gw.centroid_k_unfold import CentroidKUnfoldPlan

    rng = np.random.default_rng(seed)
    kgrid = (2, 2, 1)
    nk, np_, nb = 4, 2, 6
    labels = np.arange(n_logical) // 2
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    mu = int(layout.axis.n_padded)
    # Non-trivial orbit-preserving permutation across 2 symmetry ops so LPT bins exercise
    # non-trivial column indices.
    perm0 = np.arange(n_logical, dtype=np.int32)
    perm1 = perm0.copy()
    for g in range(n_logical // 2):
        perm1[2 * g], perm1[2 * g + 1] = perm0[2 * g + 1], perm0[2 * g]
    sym_perm = layout.axis.pack_permutations_host(np.stack([perm0, perm1], axis=0))
    wraps = np.zeros((2, mu, 3), dtype=np.int32)
    irr = np.array([0, 1, 0, 1], dtype=np.int32)
    sym = np.array([0, 0, 1, 1], dtype=np.int32)
    kp = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    if ns == 1:
        u = np.ones((nk, 1, 1), dtype=np.complex128)
    elif ns == 2:
        u = np.broadcast_to(np.eye(2, dtype=np.complex128), (nk, 2, 2)).copy()
    else:
        assert ns == 4
        # Bispinor diag(U, p U) with parity p in {+1, -1}
        u = np.zeros((nk, 4, 4), dtype=np.complex128)
        for k in range(nk):
            p_sign = 1.0 if (k % 2 == 0) else -1.0
            u[k, :2, :2] = np.eye(2, dtype=np.complex128)
            u[k, 2:, 2:] = p_sign * np.eye(2, dtype=np.complex128)

    plan = CentroidKUnfoldPlan(mesh, layout, irr, sym, sym_perm, wraps, kp, u, 2, ns)
    psi = _rand_c128(rng, (np_, ns, mu, nb))
    psi[:, :, ~layout.axis.active_mask, :] = 0.0
    pm = device_put_process_local(psi, NamedSharding(mesh, P(None, None, "x", "y")))
    pn = device_put_process_local(
        psi.transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, "x", None, "y"))
    )
    wl = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    wr = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    hs = min(ns, 2)
    gemm = gemm_plan(
        mesh, m=hs * mu, n=hs * mu, k=nb, nq=np_,
        dtype=np.complex128, layout="face", warmup=False,
    )
    q_rows = np.array([0, 1, 2], dtype=np.int32)
    q_neg = np.array([0, 1, 2, 3], dtype=np.int32)
    return SimpleNamespace(
        plan=plan, layout=layout, kgrid=kgrid, nk=nk, np_=np_, nb=nb, ns=ns, mu=mu,
        pm=pm, pn=pn, wl=wl, wr=wr, gemm=gemm, q_rows=q_rows, q_neg=q_neg,
        active_mask=np.asarray(layout.axis.active_mask, dtype=bool),
        n_logical=float(n_logical),
    )


# ---------------------------------------------------------------------------
# 1. MF-A: R82 + HloEvaluator-safe outer-schedule optimization_barrier
# ---------------------------------------------------------------------------


def test_w27d_mfa_r82_outer_schedule_barrier_contract_and_compile(monkeypatch):
    """MF-A: outer constant schedules are behind optimization_barrier before lax.scan,
    inner R82 barriers couple (c, beta) and (total, h, g), and ns=1/2/4 compile+run cleanly."""
    from common.collectives import gather_to_host
    from ffi import fft as ffi_fft
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import tiles

    cq_src = inspect.getsource(isdf_core._c_q_parent_program)
    # Preserves W27C HloEvaluator safety guard (no bare opt-barrier on hg or beta)
    assert "optimization_barrier(hg)" not in cq_src
    assert "optimization_barrier(beta)" not in cq_src
    # Outer schedules wrapped in optimization_barrier before lax.scan
    assert "hg_sched = jax.lax.optimization_barrier(" in cq_src
    assert "beta_sched = jax.lax.optimization_barrier(" in cq_src
    # Single R82 barrier coupling carry + loop indices inside each loop body
    assert "c, beta = jax.lax.optimization_barrier((c, beta))" in cq_src
    assert "total, h, g = jax.lax.optimization_barrier((total, hg[0], hg[1]))" in cq_src

    mesh = _mesh2x2()
    monkeypatch.setattr(memory, "room", lambda *a, **k: int(1 << 32))
    monkeypatch.setattr(tiles, "TILE_BYTES", 512)
    saved_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_futs = dict(isdf_core._isdf_ahead_futures)
    try:
        with ffi_fft.xla_reference():
            for ns in (1, 2, 4):
                isdf_core._isdf_pipeline_cache.clear()
                isdf_core._isdf_ahead_futures.clear()
                fx = _make_cct_fixture(mesh, ns=ns, seed=2700 + ns)
                out = np.asarray(gather_to_host(isdf_core.c_q_from_psi_sm(
                    fx.pm, fx.pn, fx.wl, fx.wr,
                    k_unfold_plan=fx.plan, kgrid=fx.kgrid, mesh_xy=mesh, gemm=fx.gemm,
                    q_rows=fx.q_rows, q_neg_idx=fx.q_neg,
                )))
                assert out.shape == (len(fx.q_rows), fx.mu, fx.mu)
                assert np.all(np.isfinite(out))
                if ns == 4:
                    # Also compile & execute multi-term quarter_grp scan
                    terms = [(1.0 + 0.0j, 0, 0), (0.5j, 1, 1)]
                    out_mt = np.asarray(gather_to_host(isdf_core.c_q_from_psi_sm(
                        fx.pm, fx.pn, fx.wl, fx.wr,
                        k_unfold_plan=fx.plan, kgrid=fx.kgrid, mesh_xy=mesh, gemm=fx.gemm,
                        q_rows=fx.q_rows, q_neg_idx=fx.q_neg, terms=terms,
                    )))
                    assert out_mt.shape == (len(fx.q_rows), fx.mu, fx.mu)
                    assert np.all(np.isfinite(out_mt))
    finally:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_futs)


# ---------------------------------------------------------------------------
# 2. Cliff #1: Direct QHostSpill streaming in c_q_from_psi_sm -> factor_c_q
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("fuse_pad", [False, True])
def test_w27d_cliff1_c_q_direct_qhostspill_parity_and_factor_handoff(ns, fuse_pad, monkeypatch):
    """Direct QHostSpill c_q_from_psi_sm matches resident C_q to < 1e-13 across ns=1,2
    and fuse_pad=False/True with nt > 1, produces no full (Q,mu,mu) GPU array, and hands
    off cleanly to factor_c_q without re-spilling."""
    from common import collectives as coll
    from common.collectives import QHostSpill, gather_to_host, slice_host_spill
    from common import timing
    from ffi import fft as ffi_fft
    from gw.gw_jax import _format_isdf_layout_receipt
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import tiles

    mesh = _mesh2x2()
    fx = _make_cct_fixture(mesh, ns=ns, seed=2710 + ns * 10 + int(fuse_pad), n_logical=14)
    monkeypatch.setattr(memory, "room", lambda *a, **k: int(1 << 32))
    monkeypatch.setattr(tiles, "TILE_BYTES", 512)

    saved_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_futs = dict(isdf_core._isdf_ahead_futures)
    try:
        with ffi_fft.xla_reference():
            isdf_core._isdf_pipeline_cache.clear()
            isdf_core._isdf_ahead_futures.clear()

            # Resident reference (equal_windows=True produces Hermitian PSD C_q for factor_c_q).
            pad_kw = (
                dict(pad_active_mask=fx.active_mask, n_logical=fx.n_logical)
                if fuse_pad else {}
            )
            C_res = isdf_core.c_q_from_psi_sm(
                fx.pm, fx.pn, fx.wl, fx.wl,
                k_unfold_plan=fx.plan, kgrid=fx.kgrid, mesh_xy=mesh, gemm=fx.gemm,
                q_rows=fx.q_rows, equal_windows=True, **pad_kw,
            )
            C_ref_np = np.asarray(gather_to_host(C_res))

            # Precompile ahead for host-stream single-tile mode and verify future is consumed.
            fut = isdf_core.precompile_cct_ahead(
                k_unfold_plan=fx.plan, kgrid=fx.kgrid, mesh_xy=mesh,
                nb=fx.nb, n_q_rows=len(fx.q_rows), layout="face",
                has_partners=False, fft_close=False, fuse_pad_diag=fuse_pad,
                equal_windows=True, return_q_host_spill=True,
            )
            assert fut is not None and fut.result() is not None
            assert len(isdf_core._isdf_ahead_futures) == 1
            _, _, ahead_meta = next(iter(isdf_core._isdf_ahead_futures.values()))
            assert ahead_meta["tiles"] > 1
            # Single-tile executable NEVER allocates full (nq, mu, mu) output!
            assert ahead_meta["output_shape"][2] < fx.mu

            timing.reset()
            C_host = isdf_core.c_q_from_psi_sm(
                fx.pm, fx.pn, fx.wl, fx.wl,
                k_unfold_plan=fx.plan, kgrid=fx.kgrid, mesh_xy=mesh, gemm=fx.gemm,
                q_rows=fx.q_rows, equal_windows=True, return_q_host_spill=True, **pad_kw,
            )
            assert len(isdf_core._isdf_ahead_futures) == 0
            assert isinstance(C_host, QHostSpill)
            assert C_host.shape == (len(fx.q_rows), fx.mu, fx.mu)

            # Bit-exact / < 1e-13 per-q parity against resident C_q.
            for q in range(len(fx.q_rows)):
                sl = slice_host_spill(C_host, q, q + 1)
                np.testing.assert_allclose(
                    np.asarray(gather_to_host(sl))[0], C_ref_np[q], rtol=1e-13, atol=1e-13
                )

            # Layout receipt surfaces C_q host-stream note.
            receipt = _format_isdf_layout_receipt(
                SimpleNamespace(V_qmunu=C_host), timing.records()
            )
            assert "C_q host-stream" in receipt

            # Factor handoff: factor_c_q consumes QHostSpill C_host directly with ZERO re-spill!
            spill_calls = []
            orig_spill = coll.spill_to_q_host

            def _spy_spill(*a, **kw):
                spill_calls.append(1)
                return orig_spill(*a, **kw)

            monkeypatch.setattr(coll, "spill_to_q_host", _spy_spill)
            n_log_solve = fx.mu if fuse_pad else int(fx.n_logical)
            B_ref = np.asarray(gather_to_host(
                isdf_core.factor_c_q(
                    C_res, mesh, n_rmu_logical=n_log_solve, zeta_rcond=1e-6, consume=True
                )
            ))
            B_host = isdf_core.factor_c_q(
                C_host, mesh, n_rmu_logical=n_log_solve, zeta_rcond=1e-6,
                consume=True, return_q_host_spill=True,
            )
            assert isinstance(B_host, QHostSpill)
            assert spill_calls == [], "factor_c_q(QHostSpill) must never call spill_to_q_host"
            for q in range(len(fx.q_rows)):
                bq = np.asarray(gather_to_host(slice_host_spill(B_host, q, q + 1)))[0]
                # Compare C^+ = B B^H (gauge-invariant across eigh eigenvector phases)
                np.testing.assert_allclose(
                    bq @ bq.conj().T, B_ref[q] @ B_ref[q].conj().T, rtol=1e-12, atol=1e-12
                )
    finally:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_futs)


# ---------------------------------------------------------------------------
# 3. Cliff #2a: _contract_v_face_1q_host(..., return_host_spill=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("Q,use_packed_basis", [
    (3, False),
    (3, True),
    (1, False),
])
def test_w27d_cliff2a_contract_v_return_host_spill_zero_restore_and_parity(
    Q, use_packed_basis, tmp_path, monkeypatch
):
    """ZetaG.contract_v(..., return_host_spill=True) returns QHostSpill directly
    without invoking restore_q_host_spill_streaming and matches resident V_q to < 1e-13."""
    from common import collectives as coll
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import (
        QHostSpill, device_put_process_local, gather_to_host,
        q_host_spill_nbytes, slice_host_spill,
    )
    from common.grouped_layout import build_square_grouped_shard_layout
    from isdf.core import factor_c_q
    from isdf.zeta_mubatch import ZStore, ZetaG
    from runtime.padding import padded_axis

    mesh = _mesh2x2()
    rng = np.random.default_rng(2730 + Q * 10 + int(use_packed_basis))
    P_ = 4
    n_rmu, ngkmax = 12, 16
    if use_packed_basis:
        groups = np.array([0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 5, 5], dtype=np.int32)
        layout = build_square_grouped_shard_layout(groups, (2, 2))
        mu_pad = int(layout.axis.n_padded)
        cidx = np.stack(
            [np.arange(n_rmu) % 4, (np.arange(n_rmu) // 2) % 4, np.zeros(n_rmu)], axis=1
        ).astype(np.int32)
        basis = PackedCentroidBasis(
            mesh_xy=mesh, layout=layout, canonical_indices=cidx,
            n_canonical=int(padded_axis(n_rmu, P_, name="canon").carrier),
            lattice=(4, 4, 4),
        )
        n_log = mu_pad
    else:
        basis = None
        mu_pad = 16
        n_log = n_rmu

    C_np = np.zeros((Q, mu_pad, mu_pad), dtype=np.complex128)
    for q in range(Q):
        x = _rand_c128(rng, (n_log, n_log))
        u, _ = np.linalg.qr(x)
        lam = np.geomspace(1e-2, 10.0, n_log) * (1.0 + 0.1 * q)
        C_np[q, :n_log, :n_log] = (u * lam[None, :]) @ u.conj().T
        if n_log < mu_pad:
            C_np[q, n_log:, n_log:] = 5.0 * np.eye(mu_pad - n_log)

    face = NamedSharding(mesh, P(None, "x", "y"))
    B_ref = factor_c_q(
        device_put_process_local(C_np, face), mesh, n_rmu_logical=n_log, consume=True
    )
    B_host = factor_c_q(
        coll.spill_to_q_host(device_put_process_local(C_np, face), delete=True),
        mesh, n_rmu_logical=n_log, consume=True, return_q_host_spill=True,
    )
    assert isinstance(B_host, QHostSpill)

    b = int(padded_axis(max(P_, mu_pad // 2), P_, name="b").carrier)
    g_tile = 8
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngkmax, g_tile, name="g")
    n_batch = (mu_pad + b - 1) // b
    Z_rows = [_rand_c128(rng, (Q, b, g_axis.carrier)) for _ in range(n_batch)]
    v_table = (1.0 + rng.random((Q, ngkmax))).astype(np.complex128)
    ngk_per_q = np.array([ngkmax - (q % 3) for q in range(Q)], dtype=np.int32)
    keep = np.array([[0, min(2, ngk_per_q[q] - 1)] for q in range(Q)], dtype=np.int32)
    gvec_comp = np.zeros((Q, 3, ngkmax), dtype=np.int32)

    def _mk_zeta(factor_obj, tag: str):
        st = ZStore(
            mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
            placement="host", scratch_path=str(tmp_path / f"z_{tag}.h5"),
        )
        for beta, rows in enumerate(Z_rows):
            r_dev = device_put_process_local(
                rows, NamedSharding(mesh, P(None, ("x", "y"), None))
            )
            st.write_batch(beta, r_dev)
        st.sync()
        return ZetaG(
            st, mesh=mesh, L_q=factor_obj, lu_piv=None, solver_kind="rank_truncate",
            batched_route="auto", n_rmu_solve=n_log, n_rmu=n_rmu, mu_basis=basis,
            ngk_per_q=ngk_per_q, gvec_components=gvec_comp,
            path=str(tmp_path / f"zeta_{tag}.h5"),
        )

    z_ref = _mk_zeta(B_ref, "ref")
    V_ref = np.asarray(gather_to_host(z_ref.contract_v(v_table, keep=keep, consume_fit_factor=True)))
    S_ref = np.asarray(gather_to_host(z_ref.shell))
    z_ref.close()

    # Guard: restore_q_host_spill_streaming MUST NOT be called when return_host_spill=True!
    restore_calls = []
    orig_restore = coll.restore_q_host_spill_streaming

    def _spy_restore(*a, **kw):
        restore_calls.append(1)
        return orig_restore(*a, **kw)

    monkeypatch.setattr(coll, "restore_q_host_spill_streaming", _spy_restore)

    z_hs = _mk_zeta(B_host, "hs")
    for f in z_hs.precompile_contract_v_ahead(
        keep.shape[1], with_v=True, with_zeta_io=False,
        consume_fit_factor=True, return_host_spill=True,
    ):
        f.result()
    V_host = z_hs.contract_v(
        v_table, keep=keep, consume_fit_factor=True, return_host_spill=True
    )
    S_hs = np.asarray(gather_to_host(z_hs.shell))
    z_hs.close()

    assert restore_calls == [], "return_host_spill=True must NEVER call restore_q_host_spill_streaming"
    assert isinstance(V_host, QHostSpill)
    assert V_host.shape == V_ref.shape
    assert q_host_spill_nbytes(V_host) > 0
    np.testing.assert_allclose(S_hs, S_ref, rtol=1e-13, atol=1e-13)
    for q in range(Q):
        vq = np.asarray(gather_to_host(slice_host_spill(V_host, q, q + 1)))[0]
        np.testing.assert_allclose(vq, V_ref[q], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Stage-1 / Stage-2 V_q QHostSpill validation, restart HDF5, packing & gw_jax handoff
# ---------------------------------------------------------------------------


def test_w27d_vq_host_spill_validation_restart_pack_and_gw_jax_handoff(tmp_path, monkeypatch):
    """End-to-end QHostSpill V_q parity across covariance/project_fixed_q,
    _canonical_coulomb_stats (parents & strict), open_restart_bundle_v3_session,
    _coulomb_on_wedge 1-q packing, and gw_jax._prepare_oneshot_host_staging."""
    from common import collectives as coll
    from common import sanity
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import (
        QHostSpill, device_put_process_local, gather_to_host,
        slice_host_spill, spill_to_q_host,
    )
    from common.grouped_layout import build_square_grouped_shard_layout
    from file_io.restart_bundle import open_restart_bundle_v3_session
    from gw import gw_init, gw_jax, v_q_g_flat
    from gw.gw_config import ComputeMode, QPSolver
    from runtime.padding import padded_axis
    from symmetry_maps import QirrOperator, QirrTables, build_qgrid_trs_policy

    mesh = _mesh2x2()
    rng = np.random.default_rng(2740)
    n, nq, nq_irr = 16, 4, 3
    face = NamedSharding(mesh, P(None, "x", "y"))

    parents = np.zeros((nq_irr, n, n), dtype=np.complex128)
    for p_i in range(nq_irr):
        a = _rand_c128(rng, (n, n))
        parents[p_i] = a @ a.conj().T
    # Give q=0 a tiny imaginary perturbation so project_fixed_q actually acts!
    parents[0] = parents[0] + 1e-4j * (parents[0] - parents[0].T)
    parents[0] = 0.5 * (parents[0] + parents[0].conj().T)

    perm = np.tile(np.arange(n, dtype=np.int32), (2, 1))
    wraps = np.zeros((2, n, 3), dtype=np.int64)
    irr = np.array([0, 1, 2, 1], dtype=np.int32)
    sym_idx = np.array([0, 0, 0, 1], dtype=np.int32)
    qpts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    q_full_idx = np.array([0, 1, 2], dtype=np.int32)
    kgrid = (4, 1, 1)
    sym_mats_k = np.array([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)])

    policy = build_qgrid_trs_policy(
        trs_measured=True,
        irr_idx_q=irr, sym_idx_q=sym_idx, q_irr_full_idx=q_full_idx,
        kgrid=kgrid, n_sym_spatial=1,
        active_symmetry_rows=np.array([0, 1], dtype=np.int32),
        context="w27d_test",
    )

    # 4a. _measure_covariance_host_spill & _project_fixed_q_host_spill parity
    v_dev = device_put_process_local(parents, face)
    v_host = spill_to_q_host(device_put_process_local(parents, face), delete=True)

    cov_ref = policy.measure_covariance(
        v_dev, q_irr_frac=qpts, q_irr_full_idx=q_full_idx,
        sym_mats_k=sym_mats_k, sym_perm=perm, L_table=wraps,
    )
    cov_hs = v_q_g_flat._measure_covariance_host_spill(
        policy, v_host, q_irr_frac=qpts, q_irr_full_idx=q_full_idx,
        sym_mats_k=sym_mats_k, sym_perm=perm, L_table=wraps,
    )
    assert cov_hs["n_parents"] == cov_ref["n_parents"]
    assert cov_hs["n_ops_available"] == cov_ref["n_ops_available"]

    v_proj_ref, rem_ref = policy.project_fixed_q(v_dev, q_full_idx, donate=False)
    v_proj_hs, rem_hs = v_q_g_flat._project_fixed_q_host_spill(policy, v_host, q_full_idx)
    assert isinstance(v_proj_hs, QHostSpill)
    np.testing.assert_allclose(rem_hs, rem_ref, rtol=1e-13, atol=1e-14)
    v_proj_ref_np = np.asarray(gather_to_host(v_proj_ref))
    for q in range(nq_irr):
        np.testing.assert_allclose(
            np.asarray(gather_to_host(slice_host_spill(v_proj_hs, q, q + 1)))[0],
            v_proj_ref_np[q], rtol=1e-14, atol=1e-14,
        )

    # 4b. _canonical_coulomb_stats on QirrOperator(values=QHostSpill) — normal & strict!
    tables = QirrTables(irr, policy.unfold_sym_idx, qpts, perm, wraps, 1)
    op_ref = QirrOperator.from_tables(v_proj_ref, tables)
    op_host = dataclasses.replace(
        QirrOperator.from_tables(
            jax.ShapeDtypeStruct(v_proj_hs.shape, v_proj_hs.dtype, sharding=v_proj_hs.sharding),
            tables,
        ),
        values=v_proj_hs,
    )
    with sanity.forced_level("warn"):
        st_ref, _, _, tr_ref, herm_ref = gw_init._canonical_coulomb_stats(
            op_ref, kgrid, reciprocity=True, return_gamma_checks=True, return_gamma=False,
        )
        st_hs, pair_hs, _, tr_hs, herm_hs = gw_init._canonical_coulomb_stats(
            op_host, kgrid, reciprocity=True, return_gamma_checks=True, return_gamma=False,
        )
    assert st_hs == st_ref
    assert pair_hs is None  # parents route under non-strict warn
    np.testing.assert_allclose(tr_hs, tr_ref, rtol=1e-13)
    np.testing.assert_allclose(herm_hs, herm_ref, rtol=1e-13, atol=1e-14)

    with sanity.forced_level("strict"):
        st_s_ref, pair_s_ref, _, tr_s_ref, herm_s_ref = gw_init._canonical_coulomb_stats(
            op_ref, kgrid, reciprocity=True, return_gamma_checks=True, return_gamma=False,
        )
        st_s_hs, pair_s_hs, _, tr_s_hs, herm_s_hs = gw_init._canonical_coulomb_stats(
            op_host, kgrid, reciprocity=True, return_gamma_checks=True, return_gamma=False,
        )
    assert st_s_hs == st_s_ref
    np.testing.assert_allclose(pair_s_hs, pair_s_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(tr_s_hs, tr_s_ref, rtol=1e-13)
    np.testing.assert_allclose(herm_s_hs, herm_s_ref, rtol=1e-13, atol=1e-14)

    # 4c. open_restart_bundle_v3_session 1-q streaming write of QHostSpill V_qmunu
    n_log = 14
    h5_ref = str(tmp_path / "restart_ref.h5")
    h5_hs = str(tmp_path / "restart_hs.h5")
    with open_restart_bundle_v3_session(
        h5_ref, n_rmu_logical=n_log, V_qmunu=v_proj_ref, init_W0=True, mesh=mesh, kgrid=kgrid,
    ):
        pass
    with open_restart_bundle_v3_session(
        h5_hs, n_rmu_logical=n_log, V_qmunu=v_proj_hs, init_W0=True, mesh=mesh, kgrid=kgrid,
    ):
        pass
    with h5py.File(h5_ref, "r") as f_ref, h5py.File(h5_hs, "r") as f_hs:
        assert f_hs["V_qmunu"].shape == (nq_irr, n_log, n_log)
        np.testing.assert_array_equal(f_hs["V_qmunu"][:], f_ref["V_qmunu"][:])
        assert f_hs["W0_qmunu"].shape == f_ref["W0_qmunu"].shape

    # 4d. _coulomb_on_wedge 1-q packing with non-identity PackedCentroidBasis
    groups = np.array([0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 5, 5, 6, 6], dtype=np.int32)
    layout = build_square_grouped_shard_layout(groups, (2, 2))
    cidx = np.stack(
        [np.arange(n_log) % 4, (np.arange(n_log) // 2) % 4, np.zeros(n_log)], axis=1
    ).astype(np.int32)
    basis = PackedCentroidBasis(
        mesh_xy=mesh, layout=layout, canonical_indices=cidx,
        n_canonical=int(padded_axis(n_log, 4, name="canon").carrier),
        lattice=(4, 4, 4),
    )
    meta_pack = SimpleNamespace(mu_basis=basis, n_rmu=int(layout.axis.n_padded), nk_tot=nq)
    packed_ref = gw_init._coulomb_on_wedge(v_proj_ref, q_tables=None, meta=meta_pack, consume=False)
    packed_hs = gw_init._coulomb_on_wedge(v_proj_hs, q_tables=None, meta=meta_pack, consume=True)
    assert isinstance(packed_hs.values, QHostSpill)
    packed_ref_np = np.asarray(gather_to_host(packed_ref.values))
    for q in range(nq_irr):
        np.testing.assert_allclose(
            np.asarray(gather_to_host(slice_host_spill(packed_hs.values, q, q + 1)))[0],
            packed_ref_np[q], rtol=1e-13, atol=1e-13,
        )

    # 4e. gw_jax._prepare_oneshot_host_staging passes QHostSpill directly into Sigma_x
    # without monolithic restore, and clears isdf.V_qmunu when release_v=True!
    from gw import ppm_pipeline as _ppm, screening as _scr, sigma_dispatch as _sdisp

    seen_sigma_x_v = []
    fake_plan = SimpleNamespace(mode="host_staged", dyson_tier=1, disk_backed_v=False)
    monkeypatch.setattr(_scr, "screening_host_staging_plan_for_run", lambda *a, **kw: fake_plan)
    monkeypatch.setattr(
        _sdisp, "compute_bare_exchange_channel",
        lambda wfns_s, v_in, *a, **kw: (seen_sigma_x_v.append(v_in) or (jnp.zeros((1, 2, 2)), None)),
    )
    monkeypatch.setattr(gw_jax, "uses_static_photon_response", lambda _c: False)
    monkeypatch.setattr(gw_jax, "driver_persists_w0", lambda _m, _c: False)
    monkeypatch.setattr(_ppm, "observing_window_source", lambda: False)
    monkeypatch.setattr(
        coll, "restore_q_host_spill",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected restore_q_host_spill")),
    )
    monkeypatch.setattr(
        coll, "restore_q_host_spill_streaming",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("unexpected restore_q_host_spill_streaming")
        ),
    )

    isdf_stub = SimpleNamespace(V_qmunu=packed_hs, mu_bases=(basis, None), head_channel=None)
    cfg_stub = SimpleNamespace(
        do_G0=False, bispinor=False, bispinor_gw=None, write_restart_tensors=False,
        screening=SimpleNamespace(diagrams="w_rpa", source="compute"),
        photon=None, head=SimpleNamespace(correction="off"),
    )
    V_out, pre_sx, _, rel_v, _, cohsex_op = gw_jax._prepare_oneshot_host_staging(
        V_q=packed_hs, bispinor_v_q_path=None, config=cfg_stub, do_screened=True,
        head_resolver=None, isdf=isdf_stub, mesh_xy=mesh, meta=meta_pack,
        mode=ComputeMode.GN_PPM, oneshot_occupation_state=None,
        qp_solver=QPSolver.ONE_SHOT_DFT, sym=None, tensors_filename="/nonexistent/tensors.h5",
        wfns_screening=None, wfns_sigma=None, wfns_transverse=None,
    )
    assert len(seen_sigma_x_v) == 1
    assert isinstance(seen_sigma_x_v[0].values, QHostSpill)
    assert isinstance(V_out.values, QHostSpill)
    assert pre_sx is not None
    assert rel_v is True
    assert cohsex_op is None
    assert isdf_stub.V_qmunu is None

    # COHSEX with already-host-staged V_q also keeps QHostSpill and cohsex_v_host_op=None
    isdf_coh = SimpleNamespace(V_qmunu=V_out, mu_bases=(basis, None), head_channel=None)
    V_coh, pre_sx_c, _, rel_v_c, _, coh_op = gw_jax._prepare_oneshot_host_staging(
        V_q=V_out, bispinor_v_q_path=None, config=cfg_stub, do_screened=True,
        head_resolver=None, isdf=isdf_coh, mesh_xy=mesh, meta=meta_pack,
        mode=ComputeMode.COHSEX, oneshot_occupation_state=None,
        qp_solver=QPSolver.ONE_SHOT_DFT, sym=None, tensors_filename="/nonexistent/tensors.h5",
        wfns_screening=None, wfns_sigma=None, wfns_transverse=None,
    )
    assert isinstance(V_coh.values, QHostSpill)
    assert pre_sx_c is None
    assert rel_v_c is False
    assert coh_op is None
    fin_coh = gw_jax._finalize_oneshot_host_staging_v(
        V_coh, isdf_coh, {"static": object()}, release_v=False, cohsex_v_host_op=coh_op,
    )
    assert isinstance(fin_coh.values, QHostSpill)
    coll.release_host_spill(fin_coh.values)


def test_w27d_should_return_v_host_spill_policy_and_disk_backed_v_drop(monkeypatch):
    """Verify _should_return_v_host_spill auto-routing policy and disk_backed_v QHostSpill drop."""
    from common import collectives as coll
    from gw import gw_config, gw_init, gw_jax, ppm_pipeline, screening, sigma_dispatch
    from gw.gw_config import ComputeMode, QPSolver
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    fake_gpu_mesh = SimpleNamespace(
        local_devices=[SimpleNamespace(platform="gpu")], size=4,
    )
    face = NamedSharding(mesh, P(None, "x", "y"))
    l_q_spill = coll.allocate_q_host_spill((4, 8, 8), np.complex128, face)
    zeta_gpu = SimpleNamespace(
        contract_v=lambda *a, **kw: None,
        store=SimpleNamespace(Q=4),
        L_q=l_q_spill,
    )
    meta = SimpleNamespace(n_rmu=8, nk_tot=4)
    monkeypatch.setattr(gw_config, "uses_static_photon_response", lambda _c: False)
    monkeypatch.setattr(
        screening, "screening_host_staging_plan_for_run",
        lambda mode, *_a, **_kw: SimpleNamespace(
            mode="host_staged" if mode in (ComputeMode.GN_PPM, ComputeMode.HL_PPM, ComputeMode.COHSEX) else "resident"
        ),
    )

    cfg_ppm = SimpleNamespace(
        bispinor=False, compute_mode=ComputeMode.GN_PPM,
        qp_solver=QPSolver.ONE_SHOT_DFT,
        head=SimpleNamespace(mc_average_placement="off", uses_bgw_metal_q0shift=False),
    )
    # CPU mesh -> False; GPU mesh -> True; explicit override always honored.
    assert gw_init._should_return_v_host_spill(cfg_ppm, meta, mesh, None, None, zeta_gpu) is False
    assert gw_init._should_return_v_host_spill(cfg_ppm, meta, fake_gpu_mesh, None, None, zeta_gpu) is True
    assert gw_init._should_return_v_host_spill(
        cfg_ppm, meta, mesh, None, None, zeta_gpu, return_v_host_spill=True
    ) is True
    assert gw_init._should_return_v_host_spill(
        cfg_ppm, meta, fake_gpu_mesh, None, None, zeta_gpu, return_v_host_spill=False
    ) is False

    # QSGW SELF_CONSISTENT (GN_PPM/HL_PPM/COHSEX) -> True (Wave 27G P0-3);
    # Q=1, head_channel active, and MPA -> False; X_ONLY with L_q spill -> True.
    cfg_sc = SimpleNamespace(**{**vars(cfg_ppm), "qp_solver": QPSolver.SELF_CONSISTENT})
    assert gw_init._should_return_v_host_spill(cfg_sc, meta, fake_gpu_mesh, None, None, zeta_gpu) is True
    zeta_q1 = SimpleNamespace(contract_v=zeta_gpu.contract_v, store=SimpleNamespace(Q=1), L_q=l_q_spill)
    assert gw_init._should_return_v_host_spill(cfg_ppm, meta, fake_gpu_mesh, None, None, zeta_q1) is False
    cfg_hc = SimpleNamespace(**{
        **vars(cfg_ppm),
        "head": SimpleNamespace(mc_average_placement="full", uses_bgw_metal_q0shift=False),
    })
    assert gw_init._should_return_v_host_spill(cfg_hc, meta, fake_gpu_mesh, None, None, zeta_gpu) is False
    cfg_mpa = SimpleNamespace(**{**vars(cfg_ppm), "compute_mode": ComputeMode.MPA})
    assert gw_init._should_return_v_host_spill(cfg_mpa, meta, fake_gpu_mesh, None, None, zeta_gpu) is False
    cfg_x = SimpleNamespace(**{**vars(cfg_ppm), "compute_mode": ComputeMode.X_ONLY})
    assert gw_init._should_return_v_host_spill(cfg_x, meta, fake_gpu_mesh, None, None, zeta_gpu) is True

    # disk_backed_v=True drops pre-staged QHostSpill to 0 B live without restoring to GPU.
    v_spill = coll.spill_to_q_host(
        coll.device_put_process_local(np.ones((4, 8, 8), dtype=np.complex128), face),
        delete=True,
    )
    assert coll.q_host_spill_nbytes(v_spill) > 0
    v_op = QirrOperator.whole_zone(v_spill)
    monkeypatch.setattr(
        screening, "screening_host_staging_plan_for_run",
        lambda *a, **kw: SimpleNamespace(mode="host_staged", dyson_tier=2, disk_backed_v=True),
    )
    monkeypatch.setattr(screening, "_disk_v_restart_allowed", lambda *a, **kw: True)
    monkeypatch.setattr(screening, "_probe_disk_v", lambda *a, **kw: object())
    monkeypatch.setattr(
        sigma_dispatch, "compute_bare_exchange_channel",
        lambda *a, **kw: (jnp.zeros((1, 2, 2)), None),
    )
    monkeypatch.setattr(gw_jax, "uses_static_photon_response", lambda _c: False)
    monkeypatch.setattr(gw_jax, "driver_persists_w0", lambda _m, _c: False)
    monkeypatch.setattr(ppm_pipeline, "observing_window_source", lambda: False)
    isdf_stub = SimpleNamespace(V_qmunu=v_op, mu_bases=(None, None), head_channel=None)
    V_out, _, _, rel_v, _, _ = gw_jax._prepare_oneshot_host_staging(
        V_q=v_op, bispinor_v_q_path=None,
        config=SimpleNamespace(do_G0=False, bispinor=False, write_restart_tensors=True),
        do_screened=True, head_resolver=None, isdf=isdf_stub, mesh_xy=mesh, meta=meta,
        mode=ComputeMode.GN_PPM, oneshot_occupation_state=None,
        qp_solver=QPSolver.ONE_SHOT_DFT, sym=None, tensors_filename="/tmp/fake_tensors.h5",
        wfns_screening=None, wfns_sigma=None, wfns_transverse=None,
    )
    assert rel_v is True
    assert isdf_stub.V_qmunu is None
    assert isinstance(V_out.values, coll.QHostSpill)
    assert coll.q_host_spill_nbytes(V_out.values) == 0


def test_w27d_mf1_noncontiguous_lpt_scatter_and_strip_chunking(monkeypatch):
    """MF-1 regression: unequal orbit sizes force non-contiguous LPT column scatter
    (is_prefix_contig == False), covering both len(lcols) == ml (square silent-transpose
    trap!) and len(lcols) != ml, plus strip-chunked h < ml and unvisited padding zeroing."""
    from common import collectives as coll
    from common.collectives import QHostSpill, allocate_q_host_spill, device_put_process_local, gather_to_host, slice_host_spill
    from common.grouped_layout import build_square_grouped_shard_layout
    from distrib_la import gemm_plan
    from ffi import fft as ffi_fft
    from gw.centroid_k_unfold import CentroidKUnfoldPlan
    from isdf import core as isdf_core
    from lxkit import memory

    mesh = _mesh2x2()
    rng = np.random.default_rng(27901)
    # Unequal orbit sizes: [3, 3, 3, 3, 2, 2, 1, 1] -> n_logical = 18, padded to mu = 20 (ml = nl = 10).
    # On 2 y-ranks: each rank owns orbits of sizes (3, 3, 2, 1) plus 1 unvisited padding column (col 9).
    # Under column tile width=5 (2 bins), LPT assigns:
    #   bin 0: size-3 (0..2) + size-2 (6..7) -> [0, 1, 2, 6, 7] (is_prefix_contig == False!)
    #   bin 1: size-3 (3..5) + size-1 (8)    -> [3, 4, 5, 8]    (is_prefix_contig == False!)
    # leaving local col 9 unvisited (exercises unvisited padding zeroing too).
    labels = np.array(
        [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7], dtype=np.int32
    )
    n_logical = int(labels.size)
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    mu = int(layout.axis.n_padded)
    ml = nl = mu // 2
    assert ml == 10
    # Orbit-preserving permutation on each orbit (cycles of length 3, 2, 1).
    perm0 = np.arange(n_logical, dtype=np.int32)
    perm1 = np.array(
        [1, 2, 0, 4, 5, 3, 7, 8, 6, 10, 11, 9, 13, 12, 15, 14, 16, 17], dtype=np.int32
    )
    sym_perm = layout.axis.pack_permutations_host(np.stack([perm0, perm1], axis=0))
    wraps = np.zeros((2, mu, 3), dtype=np.int32)
    kgrid = (2, 2, 1)
    nk, np_, nb, ns = 4, 2, 6, 1
    irr = np.array([0, 1, 0, 1], dtype=np.int32)
    sym = np.array([0, 0, 1, 1], dtype=np.int32)
    kp = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    u = np.ones((nk, 1, 1), dtype=np.complex128)
    plan = CentroidKUnfoldPlan(mesh, layout, irr, sym, sym_perm, wraps, kp, u, 2, ns)

    # Asymmetric left/right weights so C_q is non-Hermitian (catches silent transpose immediately!).
    psi = _rand_c128(rng, (np_, ns, mu, nb))
    psi[:, :, ~layout.axis.active_mask, :] = 0.0
    pm = device_put_process_local(psi, NamedSharding(mesh, P(None, None, "x", "y")))
    pn = device_put_process_local(
        psi.transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, "x", None, "y"))
    )
    wl = np.array([1.0, 0.7, 0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    wr = np.array([0.0, 0.2, 0.9, 1.0, 0.5, 0.0], dtype=np.float64)
    gemm = gemm_plan(mesh, m=mu, n=mu, k=nb, nq=np_, dtype=np.complex128, layout="face", warmup=False)
    q_rows = np.array([0, 1, 2], dtype=np.int32)

    # Verify LPT host tables actually generate a non-contiguous column scatter at width=5.
    mu_tiles_w5 = isdf_core._cct_plan_host_tables(plan, 5, ns)[0]
    saw_noncontig = False
    for beta in range(mu_tiles_w5.shape[0]):
        for yi in range(2):
            gcols = mu_tiles_w5[beta, yi]
            valid = gcols[gcols >= 0] - yi * nl
            if valid.size and not np.array_equal(valid, np.arange(valid[0], valid[0] + valid.size)):
                saw_noncontig = True
    assert saw_noncontig, f"Expected non-contiguous LPT columns in {mu_tiles_w5!r}"

    monkeypatch.setattr(memory, "room", lambda *a, **k: int(1 << 32))
    # Choose TILE_BYTES so width = 5 (triggering the exact non-contiguous LPT bins above).
    orig_sizing = isdf_core._cct_column_sizing
    monkeypatch.setattr(
        isdf_core, "_cct_column_sizing",
        lambda *a, **k: (*orig_sizing(*a, **k)[:-1], 5),
    )
    saved_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_futs = dict(isdf_core._isdf_ahead_futures)
    try:
        with ffi_fft.xla_reference():
            isdf_core._isdf_pipeline_cache.clear()
            isdf_core._isdf_ahead_futures.clear()
            C_res = isdf_core.c_q_from_psi_sm(
                pm, pn, wl, wr,
                k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                q_rows=q_rows, equal_windows=False,
                pad_active_mask=np.asarray(layout.axis.active_mask, dtype=bool),
                n_logical=float(n_logical),
            )
            C_ref_np = np.asarray(gather_to_host(C_res))

            C_host = isdf_core.c_q_from_psi_sm(
                pm, pn, wl, wr,
                k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                q_rows=q_rows, equal_windows=False,
                pad_active_mask=np.asarray(layout.axis.active_mask, dtype=bool),
                n_logical=float(n_logical),
                return_q_host_spill=True,
            )
            assert isinstance(C_host, QHostSpill)
            for q in range(len(q_rows)):
                got_q = np.asarray(gather_to_host(slice_host_spill(C_host, q, q + 1)))[0]
                np.testing.assert_allclose(got_q, C_ref_np[q], rtol=1e-13, atol=1e-13)
    finally:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_futs)

    # Direct verification of _write_cct_tile_to_q_host_spill across ALL 3 branches
    # (CPU, GPU full-slab strip_rows >= ml, GPU strip-chunked h < ml) for BOTH
    # len(lcols) == ml (square silent-transpose trap!) and len(lcols) != ml.
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    dev_coords = isdf_core._mesh_device_coords(mesh)
    nq_d, ml_d, nl_d = 2, 4, 6
    # Asymmetric source tile: (nq=2, mu_l=8, width*py=12) where each rank gets (2, 4, 6)
    for case_name, gcols_y0, gcols_y1 in [
        # Square silent-transpose trap: len(lcols) == ml == 4 with non-contiguous order!
        ("square_eq_ml", [2, 0, 5, 1, -1, -1], [8, 6, 11, 7, -1, -1]),
        # Rectangular trap (old code raised ValueError): len(lcols) == 3 != ml == 4!
        ("rect_ne_ml", [0, 2, 5, -1, -1, -1], [6, 9, 11, -1, -1, -1]),
    ]:
        mu_beta = np.asarray([gcols_y0, gcols_y1], dtype=np.int32)
        width_d = mu_beta.shape[1]
        u_np = _rand_c128(rng, (nq_d, 2 * ml_d, 2 * width_d))
        # Build exact expected global (nq_d, 2*ml_d, 2*nl_d) reference
        exp = np.zeros((nq_d, 2 * ml_d, 2 * nl_d), dtype=np.complex128)
        for yi in range(2):
            gc = mu_beta[yi]
            src_c = np.flatnonzero(gc >= 0)
            dst_g = gc[src_c]
            exp[:, :, dst_g] = u_np[:, :, yi * width_d + src_c]

        for mode_name, fake_non_cpu, chunk_bytes in [
            ("cpu", False, 1 << 29),
            ("gpu_full_slab", True, 1 << 29),
            ("gpu_strip_h_lt_ml", True, 2 * width_d * 16),  # forces strip_rows = 2 < ml = 4
        ]:
            C_sp = allocate_q_host_spill((nq_d, 2 * ml_d, 2 * nl_d), np.complex128, face_sh, preallocate=True)
            for q in range(nq_d):
                for dev in C_sp.q_shards[q]:
                    C_sp.q_shards[q][dev][...] = 0
            u_arr = device_put_process_local(u_np, face_sh)
            with monkeypatch.context() as mp:
                if fake_non_cpu:
                    mp.setattr(coll, "_is_cpu_array", lambda _a: False)
                mp.setattr(coll, "_H2D_CHUNK_BYTES", int(chunk_bytes))
                isdf_core._write_cct_tile_to_q_host_spill(
                    C_sp, u_arr, mu_beta, dev_coords, nl_d, delete=True,
                )
            for q in range(nq_d):
                got_q = np.asarray(gather_to_host(slice_host_spill(C_sp, q, q + 1)))[0]
                np.testing.assert_allclose(
                    got_q, exp[q], rtol=0, atol=0,
                    err_msg=f"MF-1 failed for case={case_name}, mode={mode_name}, q={q}",
                )
