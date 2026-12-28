"""Round-2 Wave-3 unit tests: Lustre prestriping on BGW exporters and Dyson ``V_+ = H @ H`` reuse.

Verifies:
1. ``bse.bsemat_export._create_bsemat_skeleton`` and ``gw.epsmat_export._create_epsmat_skeleton``
   call ``file_io.commit_state.prestripe_new_file`` with positive accurate ``expected_bytes``
   and ``nranks=int(mesh.devices.size)`` strictly BEFORE the HDF5 file inode is created.
2. ``gw.response_bank`` ``_DysonVPlusCache`` + ``_dyson_staged_1q_sweep_with_v`` +
   ``dyson.pair_v`` / ``dyson.slope_v`` / ``_dyson_ordered_pair_kernel(..., with_v=True)``:
   - Matches uncached Dyson to ``< 1e-12`` EVEN when raw ``V_q`` has large clipped negative
     eigenvalues (``support_rank < N_mu``), where raw ``V_q`` substitution would fail.
   - Drops ``H @ H`` GEMM count from ``N_samples`` to ``1`` per parent ``q``.
   - Releases ``h_1q`` BEFORE loading cached ``V_+`` on cache hits (strictly ``<= 3M`` HBM).
   - Enforces disk-breakeven, single-sample skip, photon skip, GPU vacate/restore, and cleanup.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 virtual CPU devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


@pytest.fixture(autouse=True)
def _clean_memory_budget(monkeypatch):
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(4 << 30)


def _rand_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, _ = np.linalg.qr(a.astype(np.complex128))
    return q.astype(np.complex128)


def _make_rank_deficient_coulomb(
    rng: np.random.Generator, nq: int, n: int, *, n_neg: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build raw ``V_q`` with clipped negative eigenvalues, exact ``H = V_+^{1/2}``, and ``V_+ = H @ H``."""
    v_raw = np.empty((nq, n, n), dtype=np.complex128)
    h_pos = np.empty((nq, n, n), dtype=np.complex128)
    v_plus = np.empty((nq, n, n), dtype=np.complex128)
    n_pos = n - n_neg
    pos_eigs = np.geomspace(4.0, 0.1, n_pos)
    neg_eigs = -np.linspace(0.35, 0.85, n_neg)
    for q in range(nq):
        u = _rand_unitary(rng, n)
        lam = np.concatenate([pos_eigs * (1.0 + 0.05 * q), neg_eigs])
        lam_pos = np.where(lam > 0.0, lam, 0.0)
        vr = (u * lam[None, :]) @ u.conj().T
        vp = (u * lam_pos[None, :]) @ u.conj().T
        hp = (u * np.sqrt(lam_pos)[None, :]) @ u.conj().T
        v_raw[q] = 0.5 * (vr + vr.conj().T)
        v_plus[q] = 0.5 * (vp + vp.conj().T)
        h_pos[q] = 0.5 * (hp + hp.conj().T)
    return v_raw, h_pos, v_plus


# ---------------------------------------------------------------------------
# 1. Lustre prestriping on bsemat_export and epsmat_export
# ---------------------------------------------------------------------------


def _make_tiny_wfn_h5(path):
    """Write a minimal valid ``mf_header`` HDF5 fixture for real BGW skeleton creation."""
    import h5py

    with h5py.File(path, "w") as f:
        f.create_dataset("mf_header/gspace/ng", data=np.int32(32))
    return str(path)


def test_bsemat_export_prestripes_before_file_creation(tmp_path, monkeypatch):
    """``bsemat_export._create_bsemat_skeleton`` invokes ``prestripe_new_file`` ONCE with ``nranks`` before HDF5 creation."""
    from bse import bsemat_export
    from file_io import bgw_bsemat as F
    from file_io import commit_state

    wfn_path = _make_tiny_wfn_h5(tmp_path / "WFN_co.h5")
    dummy_mesh = SimpleNamespace(devices=np.empty((4, 4), dtype=object))
    assert int(dummy_mesh.devices.size) == 16

    for extended, nvb, ncb in ((False, 4, 6), (True, 4, 6)):
        nk = 8
        n1b = (nvb + ncb) if extended else nvb
        n2b = (nvb + ncb) if extended else ncb
        shape = F.matrix_shape(nk, n1b, n2b)
        want_bytes = len(F.MATRICES) * math.prod(shape) * 8
        assert bsemat_export._bsemat_expected_bytes(shape) == want_bytes
        assert want_bytes > 0

        target = tmp_path / f"bsemat_ext{int(extended)}.h5.tmp"
        events: list[dict] = []

        def _fake_prestripe(path, *, expected_bytes=None, nranks=None, **_kw):
            events.append({
                "path": os.fspath(path),
                "expected_bytes": expected_bytes,
                "nranks": nranks,
                "exists_before": os.path.exists(path),
            })
            return (16, 4 << 20)

        with monkeypatch.context() as mp:
            mp.setattr(commit_state, "prestripe_new_file", _fake_prestripe)
            mp.setattr(F, "prestripe_new_file", _fake_prestripe)
            got_shape = bsemat_export._create_bsemat_skeleton(
                str(target),
                shape=shape,
                mesh_xy=dummy_mesh,
                wfn_file=wfn_path,
                kpts=np.zeros((nk, 3), dtype=np.float64),
                kgrid=np.array([2, 2, 2], dtype=np.int32),
                nvb=nvb,
                ncb=ncb,
                extended=extended,
                icutv=0,
                ecuts=10.0,
                ecutg=10.0,
                efermi=0.0,
                nspinor=1,
                qflag=1,
                exciton_Q_shift=np.zeros(3, dtype=np.float64),
            )

        assert got_shape == shape
        assert len(events) == 1, f"expected single prestripe call (no unlink clobber), got {events}"
        rec = events[0]
        assert rec["path"] == str(target)
        assert rec["exists_before"] is False
        assert rec["expected_bytes"] == want_bytes
        assert rec["nranks"] == 16
        assert target.is_file()


def test_epsmat_export_prestripes_before_file_creation(tmp_path, monkeypatch):
    """``epsmat_export._create_epsmat_skeleton`` invokes ``prestripe_new_file`` ONCE with ``nranks`` before HDF5 creation."""
    from file_io import bgw_epsmat as be
    from file_io import commit_state
    from gw import epsmat_export

    wfn_path = _make_tiny_wfn_h5(tmp_path / "WFN.h5")
    dummy_mesh = SimpleNamespace(devices=np.empty((2, 2), dtype=object))
    assert int(dummy_mesh.devices.size) == 4

    nmtx = [120, 180, 160]
    want_bytes = math.prod(be.matrix_shape(len(nmtx), max(nmtx), 1)) * 8
    assert want_bytes == len(nmtx) * (max(nmtx) ** 2) * 16
    assert epsmat_export._epsmat_expected_bytes(len(nmtx), max(nmtx)) == want_bytes

    target = tmp_path / "epsmat.h5.tmp"
    events: list[dict] = []

    def _fake_prestripe(path, *, expected_bytes=None, nranks=None, **_kw):
        events.append({
            "path": os.fspath(path),
            "expected_bytes": expected_bytes,
            "nranks": nranks,
            "exists_before": os.path.exists(path),
        })
        return (4, 1 << 20)

    with monkeypatch.context() as mp:
        mp.setattr(commit_state, "prestripe_new_file", _fake_prestripe)
        mp.setattr(be, "prestripe_new_file", _fake_prestripe)
        epsmat_export._create_epsmat_skeleton(
            str(target),
            mesh=dummy_mesh,
            wfn_file=wfn_path,
            qpts=np.zeros((len(nmtx), 3), dtype=np.float64),
            qgrid=np.array([2, 2, 1], dtype=np.int32),
            nmtx=nmtx,
            ecuts=12.0,
            nband=32,
            efermi_ry=0.5,
            icutv=6,
        )

    assert len(events) == 1, f"expected single prestripe call (no unlink clobber), got {events}"
    rec = events[0]
    assert rec["path"] == str(target)
    assert rec["exists_before"] is False
    assert rec["expected_bytes"] == want_bytes
    assert rec["nranks"] == 4
    assert target.is_file()


# ---------------------------------------------------------------------------
# 2. response_bank Dyson V_+ = H @ H reuse (rank-deficient / clipped V_q)
# ---------------------------------------------------------------------------


def test_response_bank_v_plus_reuse_staged_1q_clipped_rank_and_gemm_count(mesh2x2, monkeypatch):
    """Staged 1-q Dyson ``V_+ = H @ H`` reuse matches uncached to <1e-12 with clipped V_q and 1 GEMM/q."""
    from common import collectives
    from gw import response_bank as rb
    from gw import w_dyson
    from gw.v_source import VSource

    rng = np.random.default_rng(20261218)
    nq, n, n_samples = 3, 8, 5
    pref = 0.65
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    v_raw_np, h_np, v_plus_np = _make_rank_deficient_coulomb(rng, nq, n, n_neg=2)
    # Sanity: raw V_q differs strongly from V_+ = H @ H on the clipped negative modes.
    assert np.max(np.abs(v_raw_np - v_plus_np)) > 0.1
    np.testing.assert_allclose(np.matmul(h_np, h_np), v_plus_np, rtol=1e-13, atol=1e-13)

    # Mix HPD imaginary-axis and non-Hermitian complex-frequency samples.
    chi_samples = []
    dchi_samples = []
    for s in range(n_samples):
        c = np.empty((nq, n, n), dtype=np.complex128)
        dc = np.empty((nq, n, n), dtype=np.complex128)
        for q in range(nq):
            m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            if s % 2 == 0:
                ch = -0.12 * (m @ m.conj().T) / float(n)
                c[q] = 0.5 * (ch + ch.conj().T)
            else:
                c[q] = 0.06 * m
            dc[q] = 0.04 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        chi_samples.append(c)
        dchi_samples.append(dc)

    # Prove raw V_q substitution WOULD fail on the clipped negative modes!
    wc_raw_check, dwc_raw_check = w_dyson.dyson_sym_pair(
        jnp.asarray(h_np[0]), jnp.asarray(chi_samples[0][0]), jnp.asarray(dchi_samples[0][0]),
        n=n, pref=pref, mm=jnp.matmul, solve=w_dyson.solve_local_hpd_or_lu,
        v=jnp.asarray(v_raw_np[0]),
    )
    wc_true_check, dwc_true_check = w_dyson.dyson_sym_pair(
        jnp.asarray(h_np[0]), jnp.asarray(chi_samples[0][0]), jnp.asarray(dchi_samples[0][0]),
        n=n, pref=pref, mm=jnp.matmul, solve=w_dyson.solve_local_hpd_or_lu,
    )
    assert np.max(np.abs(np.asarray(dwc_raw_check) - np.asarray(dwc_true_check))) > 1e-3, (
        "Expected clipped negative modes in raw V_q to corrupt dW_c/ds if substituted blindly"
    )
    del wc_raw_check, dwc_raw_check, wc_true_check, dwc_true_check

    h_spill = collectives.spill_to_q_host(collectives.device_put_process_local(h_np, face), delete=True)
    roots_src = VSource.of(h_spill)
    v_cache = rb._DysonVPlusCache(
        mesh_xy=mesh2x2,
        n_q=nq,
        n=n,
        reuse_expected=True,
        force="host",
    )

    # Reference uncached sweep across all N_samples (room=1 forces 1-q donated path).
    refs = []
    for s in range(n_samples):
        wc_r, dwc_r = w_dyson.dyson_sym_sweep_1q(
            roots_src,
            chi_1q_fn=lambda pos, _q, arr=chi_samples[s]: collectives.device_put_process_local(
                arr[pos : pos + 1], face,
            ),
            dchi_1q_fn=lambda pos, _q, arr=dchi_samples[s]: collectives.device_put_process_local(
                arr[pos : pos + 1], face,
            ),
            q_indices=range(nq),
            n=n,
            pref=pref,
            mesh_xy=mesh2x2,
            backend="off",
            room=1,
        )
        refs.append((np.asarray(jax.device_get(wc_r)), np.asarray(jax.device_get(dwc_r))))
        collectives.release_host_spill(wc_r)
        collectives.release_host_spill(dwc_r)

    # Cached sweep: forbid w_dyson._sym_dyson_add_hh_1q_program completely,
    # count exact H @ H GEMMs via _dyson_v_plus_face_program, and assert HBM <= 3M
    # (h_1q deleted BEFORE v_1q_fn runs on cache hits!).
    hh_gemm_calls = 0
    orig_v_plus_prog = rb._dyson_v_plus_face_program
    orig_donated = w_dyson.dyson_sym_1q_donated
    h_deleted_before_v_on_hit: list[bool] = []

    def _counting_v_plus_prog(mesh_xy, n_ext: int, donate_h: bool = False):
        fn = orig_v_plus_prog(mesh_xy, n_ext, donate_h=donate_h)

        def _wrapped(h_face):
            nonlocal hh_gemm_calls
            hh_gemm_calls += int(h_face.shape[0])
            return fn(h_face)

        return _wrapped

    def _forbid_add_hh(*args, **kwargs):
        raise AssertionError("w_dyson._sym_dyson_add_hh_1q_program must not run when V_+ reuse is active")

    def _observing_donated(h_1q, chi_1q, *args, v_1q_fn=None, consume_h=False, **kwargs):
        if consume_h and v_1q_fn is not None:
            orig_v_fn = v_1q_fn

            def _check_h_freed():
                h_deleted_before_v_on_hit.append(bool(h_1q.is_deleted()))
                return orig_v_fn()

            v_1q_fn = _check_h_freed
        return orig_donated(h_1q, chi_1q, *args, v_1q_fn=v_1q_fn, consume_h=consume_h, **kwargs)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(rb, "_dyson_v_plus_face_program", _counting_v_plus_prog)
            mp.setattr(w_dyson, "_sym_dyson_add_hh_1q_program", _forbid_add_hh)
            mp.setattr(w_dyson, "dyson_sym_1q_donated", _observing_donated)
            for s in range(n_samples):
                wc_c, dwc_c = rb._dyson_staged_1q_sweep_with_v(
                    roots_src,
                    v_cache,
                    q_indices=range(nq),
                    n=n,
                    pref=pref,
                    mesh_xy=mesh2x2,
                    chi_1q_fn=lambda pos, _q, arr=chi_samples[s]: collectives.device_put_process_local(
                        arr[pos : pos + 1], face,
                    ),
                    dchi_1q_fn=lambda pos, _q, arr=dchi_samples[s]: collectives.device_put_process_local(
                        arr[pos : pos + 1], face,
                    ),
                    backend="off",
                )
                np.testing.assert_allclose(
                    np.asarray(jax.device_get(wc_c)), refs[s][0], rtol=1e-12, atol=1e-12,
                )
                np.testing.assert_allclose(
                    np.asarray(jax.device_get(dwc_c)), refs[s][1], rtol=1e-12, atol=1e-12,
                )
                collectives.release_host_spill(wc_c)
                collectives.release_host_spill(dwc_c)

            # Slope-only reuse (dyson_sym_slope_1q with h_1q=None) adds 0 H @ H GEMMs.
            for q in range(nq):
                wc_1q = collectives.device_put_process_local(refs[0][0][q : q + 1], face)
                dchi_1q = collectives.device_put_process_local(dchi_samples[0][q : q + 1], face)
                v_1q = v_cache.read_1q(q)
                dwc_s = w_dyson.dyson_sym_slope_1q(
                    None, wc_1q, dchi_1q, n=n, pref=pref, mesh_xy=mesh2x2,
                    donate_dchi=True, v_1q=v_1q, donate_v=True,
                )
                np.testing.assert_allclose(
                    np.asarray(jax.device_get(dwc_s)), refs[0][1][q : q + 1], rtol=1e-12, atol=1e-12,
                )
                collectives.release_host_spill(wc_1q)
                collectives.release_host_spill(dwc_s)

        assert hh_gemm_calls == nq, f"Expected 1 H@H GEMM per q ({nq}), got {hh_gemm_calls}"
        assert v_cache.computes == nq
        assert v_cache.hits == (n_samples - 1) * nq + nq
        assert len(h_deleted_before_v_on_hit) == (n_samples - 1) * nq
        assert all(h_deleted_before_v_on_hit), "h_1q must be released BEFORE v_1q_fn loads V_+ (<=3M HBM)"
    finally:
        v_cache.close()
        collectives.release_host_spill(h_spill)
    assert v_cache._face_store is None


def test_response_bank_v_plus_reuse_local_pair_ordered_pair_and_face_slope(mesh2x2, monkeypatch):
    """Local ``pair_v``, ``_dyson_ordered_pair_kernel(with_v=True)``, face ``slope_v``, and cache policies."""
    from common import collectives
    from distrib_la import batch_layout
    from gw import response_bank as rb

    rng = np.random.default_rng(20261219)
    nq, n = 4, 8
    pref = 0.5
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    _, h_np, _ = _make_rank_deficient_coulomb(rng, nq, n, n_neg=2)
    h_face = collectives.device_put_process_local(h_np, face)
    h_batch = batch_layout(h_face, mesh2x2)

    chi_np = 0.05 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))
    dchi_np = 0.03 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))
    chi_m_np = 0.05 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))
    dchi_m_np = 0.03 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))

    v_cache = rb._DysonVPlusCache(
        mesh_xy=mesh2x2, n_q=nq, n=n, reuse_expected=True, force="host",
    )
    try:
        # 1. Local pair_v ("face" and "batch") + GPU vacate/restore across groups.
        built_loc = rb._response_programs(mesh2x2, n, "off", "batch_reshard", pref, False, None)
        dyson_loc, _, _ = built_loc.bind(None)

        v_batch = v_cache.get_held_v_span(0, nq, nq, h_batch, room_bytes=1 << 30)
        assert v_batch is not None
        assert v_cache.computes == nq and v_cache.hits == 0

        for lay in ("face", "batch"):
            chi_d = collectives.device_put_process_local(chi_np, face)
            dchi_d = collectives.device_put_process_local(dchi_np, face)
            w_ref, dw_ref = dyson_loc.pair(lay)(h_batch, chi_d, dchi_d)
            w_got, dw_got = dyson_loc.pair_v(lay)(h_batch, v_batch, chi_d, dchi_d)
            np.testing.assert_allclose(
                np.asarray(jax.device_get(w_got)), np.asarray(jax.device_get(w_ref)),
                rtol=1e-12, atol=1e-12, err_msg=f"pair_v:{lay} Wc",
            )
            np.testing.assert_allclose(
                np.asarray(jax.device_get(dw_got)), np.asarray(jax.device_get(dw_ref)),
                rtol=1e-12, atol=1e-12, err_msg=f"pair_v:{lay} dWc",
            )

        # Vacate GPU batch span and verify subsequent call restores from host with 0 recomputes.
        v_cache.vacate_gpu()
        v_batch_restored = v_cache.get_held_v_span(0, nq, nq, h_batch, room_bytes=1 << 30)
        assert v_batch_restored is not None
        assert v_cache.computes == nq and v_cache.hits == nq

        # 2. _dyson_ordered_pair_kernel(with_v=True) for BOTH 2*nb<=P (nb=2) and else (nb=4).
        for nb_test in (2, 4):
            h_sub_b = batch_layout(h_face[:nb_test], mesh2x2)
            v_sub_b = rb._dyson_v_plus_batch_program(mesh2x2)(h_sub_b)
            cp_d = collectives.device_put_process_local(chi_np[:nb_test], face)
            dcp_d = collectives.device_put_process_local(dchi_np[:nb_test], face)
            cm_d = collectives.device_put_process_local(chi_m_np[:nb_test], face)
            dcm_d = collectives.device_put_process_local(dchi_m_np[:nb_test], face)
            ref_p, ref_m = rb._dyson_ordered_pair_kernel(mesh2x2, n, pref, nb_test, with_v=False)(
                h_sub_b, cp_d, dcp_d, cm_d, dcm_d,
            )
            got_p, got_m = rb._dyson_ordered_pair_kernel(mesh2x2, n, pref, nb_test, with_v=True)(
                h_sub_b, v_sub_b, cp_d, dcp_d, cm_d, dcm_d,
            )
            for got_arr, ref_arr in (*zip(got_p, ref_p), *zip(got_m, ref_m)):
                np.testing.assert_allclose(
                    np.asarray(jax.device_get(got_arr)), np.asarray(jax.device_get(ref_arr)),
                    rtol=1e-12, atol=1e-12, err_msg=f"ordered_pair nb={nb_test}",
                )

        # 3. Distributed face slope_v with compute_and_store_span + read_span.
        built_dist = rb._response_programs(mesh2x2, n, "distributed", "auto", pref, False, None)
        dyson_dist, _, _ = built_dist.bind(None)
        slope_dist = built_dist.bind_slope(None)
        wc_d = collectives.device_put_process_local(chi_np, face)
        dchi_d = collectives.device_put_process_local(dchi_np, face)
        sl_ref = slope_dist(h_face, wc_d, jnp.copy(dchi_d))

        c_before = v_cache.computes
        v_face0 = v_cache.compute_and_store_span(0, nq, h_face, donate_h=False)
        sl_got0 = dyson_dist.slope_v(v_face0, wc_d, jnp.copy(dchi_d))
        collectives.release_host_spill(v_face0)
        assert v_cache.computes == c_before + nq
        np.testing.assert_allclose(
            np.asarray(jax.device_get(sl_got0)), np.asarray(jax.device_get(sl_ref)),
            rtol=1e-12, atol=1e-12,
        )

        # Cache hit on subsequent frequency sample (0 new computes).
        v_face1 = v_cache.read_span(0, nq)
        sl_got1 = dyson_dist.slope_v(v_face1, wc_d, jnp.copy(dchi_d))
        collectives.release_host_spill(v_face1)
        assert v_cache.computes == c_before + nq
        np.testing.assert_allclose(
            np.asarray(jax.device_get(sl_got1)), np.asarray(jax.device_get(sl_ref)),
            rtol=1e-12, atol=1e-12,
        )
    finally:
        v_cache.close()

    # 4. Enablement / disk-breakeven policy checks.
    c_single = rb._DysonVPlusCache(mesh_xy=mesh2x2, n_q=nq, n=n, reuse_expected=False)
    assert not c_single.face_enabled and not c_single.batch_enabled

    c_photon = rb._DysonVPlusCache(mesh_xy=mesh2x2, n_q=nq, n=n, reuse_expected=True, vertex="photon")
    assert not c_photon.face_enabled and not c_photon.batch_enabled

    c_off = rb._DysonVPlusCache(mesh_xy=mesh2x2, n_q=nq, n=n, reuse_expected=True, force=False)
    assert not c_off.face_enabled and not c_off.batch_enabled

    with monkeypatch.context() as mp:
        mp.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
        mp.setattr("common.collectives.should_use_disk_q_spill", lambda **_k: True)
        mp.setattr("common.stage_plan.resolve_host_budget", lambda *_a, **_k: 1 << 20)
        c_small_disk = rb._DysonVPlusCache(mesh_xy=mesh2x2, n_q=nq, n=64, reuse_expected=True)
        assert not c_small_disk.face_enabled, "Small n must not spill V_+ to slow disk"
        c_big_disk = rb._DysonVPlusCache(
            mesh_xy=mesh2x2, n_q=nq, n=rb._V_PLUS_DISK_MIN_N, reuse_expected=True,
        )
        assert c_big_disk.face_enabled and c_big_disk._face_tier == "disk"


# ---------------------------------------------------------------------------
# 3. Wave 4 Roofline: _build_local_coulomb_cached k=8 probe & idle-rank skip
# ---------------------------------------------------------------------------


def test_build_local_coulomb_cached_probe_residual_and_idle_rank_skip(mesh2x2, monkeypatch):
    """_build_local_coulomb_cached uses k=8 probe residual + idle-rank cond skip matching full eigh to <1e-12."""
    import distrib_la
    from common import collectives
    from gw import _bank_coulomb as bc
    from gw import response_bank as rb

    rng = np.random.default_rng(20261221)
    n_packed, n_logical = 8, 6
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    # 1. Exact parity across nb=1,2,3 (idle ranks r >= nb) and nb=4 (full mesh) with zero-padding + PSD rank deficiency.
    prog = rb._build_local_coulomb_cached(mesh2x2, n_packed, n_logical, "local")
    for nb in (1, 2, 3, 4):
        v_stack = np.zeros((nb, n_packed, n_packed), dtype=np.complex128)
        h_ref = np.zeros_like(v_stack)
        hi_ref = np.zeros_like(v_stack)
        want_ranks = []
        for q in range(nb):
            u = _rand_unitary(rng, n_logical)
            # Rank n_logical - 1 PSD spectrum on the active logical block.
            lam_q = np.concatenate([np.geomspace(5.0, 0.05, n_logical - 1), [0.0]])
            vq = (u * lam_q[None, :]) @ u.conj().T
            vq = 0.5 * (vq + vq.conj().T)
            v_stack[q, :n_logical, :n_logical] = vq
            w_np, u_np = np.linalg.eigh(v_stack[q])
            tol = float(n_logical * np.finfo(np.float64).eps)
            sup = w_np > tol * np.max(np.abs(w_np))
            rt = np.sqrt(np.where(sup, w_np, 0.0))
            irt = np.where(sup, 1.0 / np.where(sup, rt, 1.0), 0.0)
            h_ref[q] = (u_np * rt[None, :]) @ u_np.conj().T
            hi_ref[q] = (u_np * irt[None, :]) @ u_np.conj().T
            want_ranks.append(int(np.sum(sup)))

        v_face = collectives.device_put_process_local(v_stack, face)
        (h_got, hi_got, neg_g, ranks_g), fail_g = prog._local(v_face)
        assert not bool(jax.device_get(fail_g)), f"unexpected fail_g for nb={nb}"
        assert not bool(jax.device_get(neg_g)), f"unexpected neg_g for nb={nb}"
        np.testing.assert_array_equal(
            np.asarray(jax.device_get(ranks_g)), np.asarray(want_ranks, dtype=np.int64),
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(h_got)), h_ref, rtol=1e-12, atol=1e-12,
            err_msg=f"H parity nb={nb}",
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(hi_got)), hi_ref, rtol=1e-12, atol=1e-12,
            err_msg=f"H_pinv parity nb={nb}",
        )

    # 2. Negative eigenvalue detection still triggers neg_g while fail_g stays False.
    v_neg = np.zeros((2, n_packed, n_packed), dtype=np.complex128)
    u0 = _rand_unitary(rng, n_logical)
    v_neg[0, :n_logical, :n_logical] = (u0 * np.array([2.0, 1.0, 0.5, 0.2, 0.1, -0.4])[None, :]) @ u0.conj().T
    v_neg[1, :n_logical, :n_logical] = np.eye(n_logical, dtype=np.complex128)
    v_neg = 0.5 * (v_neg + np.conj(np.swapaxes(v_neg, -1, -2)))
    (_, _, neg_flag, _), fail_flag = prog._local(collectives.device_put_process_local(v_neg, face))
    assert not bool(jax.device_get(fail_flag))
    assert bool(jax.device_get(neg_flag))

    # 3. Corrupted finite eigenvectors are caught by the k=8 probe residual (fail_g == True).
    v_good = np.zeros((2, n_packed, n_packed), dtype=np.complex128)
    for q in range(2):
        u_q = _rand_unitary(rng, n_logical)
        v_good[q, :n_logical, :n_logical] = (u_q * np.geomspace(4.0, 0.2, n_logical)[None, :]) @ u_q.conj().T
    v_good = 0.5 * (v_good + np.conj(np.swapaxes(v_good, -1, -2)))
    v_good_face = collectives.device_put_process_local(v_good, face)

    orig_checked_eigh = distrib_la.checked_local_eigh

    def _corrupt_eigh(a):
        lam, vec = orig_checked_eigh(a)
        bad_vec = jnp.broadcast_to(jnp.eye(a.shape[-1], dtype=vec.dtype), vec.shape)
        return lam, bad_vec

    bc._build_local_coulomb_cached.cache_clear()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(distrib_la, "checked_local_eigh", _corrupt_eigh)
            bad_prog = bc._build_local_coulomb_cached(mesh2x2, n_packed, n_logical, "local")
            _, fail_corrupt = bad_prog._local(v_good_face)
            assert bool(jax.device_get(fail_corrupt)), "k=8 probe must reject corrupted eigenvectors"
    finally:
        bc._build_local_coulomb_cached.cache_clear()

    # 4. Lowered IR confirms lax.cond guards the per-rank body (idle-rank skip).
    prog_clean = bc._build_local_coulomb_cached(mesh2x2, n_packed, n_logical, "local")
    hlo_text = prog_clean._local.lower(v_good_face).as_text()
    assert "stablehlo.case" in hlo_text or "stablehlo.if" in hlo_text, (
        "Expected lax.cond branch guarding idle ranks in _build_local_coulomb_cached"
    )


def test_wave4_staged_coulomb_timer_and_execute_receipt_binding(mesh2x2, tmp_path):
    """_bank_execution exposes _receipt and _coulomb_roots_staged_1q records coulomb_sqrt_dispatch."""
    from common import collectives
    from gw import response_bank as rb
    from gw.tangential_recipe import CapacityLedger
    from gw.v_source import is_v_source

    rng = np.random.default_rng(20261222)
    nq, n = 2, 8
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    v_np = np.empty((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        u = _rand_unitary(rng, n)
        vq = (u * np.geomspace(3.0, 0.2, n)[None, :]) @ u.conj().T
        v_np[q] = 0.5 * (vq + vq.conj().T)

    v_dev = collectives.device_put_process_local(v_np, face)
    v_host = collectives.spill_to_q_host(v_dev, delete=True)

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _HashableBasis:
        n_packed: int
        n_logical: int
        n_canonical: int
        is_identity: bool = True

    basis = _HashableBasis(n_packed=n, n_logical=n, n_canonical=n)
    meta = SimpleNamespace(nk_tot=nq, nspinor=1, n_rmu=n, mu_basis=basis)
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh2x2, device_budget_bytes=1 << 34)
    meta.tangential_capacity.live_stages = ()
    cfg = SimpleNamespace(backend=SimpleNamespace(linalg="off"), debug=SimpleNamespace(sigma_freq_debug_output=False))

    rb.release_coulomb_cache()
    try:
        tok = rb._operator_token(v_host)
        resource = dict(path=None, operator=tok, basis="canonical", q_irr_full_idx=list(range(nq)))
        bank_io = dict(
            coulomb=resource,
            identity={"test": "wave4_timer"},
            root=str(tmp_path),
            _force_staged_roots="host",
        )
        rcpt = rb._receipt("samples", {}, bank_io)
        exe = rb._bank_execution(meta, mesh2x2, rcpt, cfg)
        assert getattr(exe, "_receipt", None) is rcpt

        h_src, hi_src, ranks = rb._coulomb_batch(
            meta, cfg, bank_io, mesh2x2, (0, nq), exe,
            allow_staged=True, need_sqrt=True, need_inv=False, cache_inv=True,
        )
        assert is_v_source(h_src) and hi_src is None
        assert ranks == [n] * nq
        assert rcpt["seconds"].get("coulomb_sqrt_dispatch", 0.0) > 0.0
    finally:
        rb.release_coulomb_cache()
        collectives.release_host_spill(v_host)


def test_p0_1_dyson_lu_only_hlo_and_host_budget_accounting(mesh2x2):
    """P0-1: response_bank local Dyson is LU-only (zero cholesky dual-branch bloat in HLO),
    w_dyson._fused_batch_sym_dyson_program solves Hermitian positive-definite operators by Cholesky with
    LU as the other branch, and host_reserved / _v_plus_live_host include lazy line panels,
    H + H_pinv (2x), and host-spilled V_q."""
    from common import collectives
    from distrib_la import batch_layout
    from gw import response_bank as rb
    from gw import w_dyson

    rng = np.random.default_rng(20261226)
    nq, n = 4, 8
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    rep = NamedSharding(mesh2x2, P())
    _, h_np, _ = _make_rank_deficient_coulomb(rng, nq, n, n_neg=1)
    chi_np = -0.05 * np.matmul(h_np, h_np)
    dchi_np = 0.03 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))

    h_face = collectives.device_put_process_local(h_np, face)
    h_batch = batch_layout(h_face, mesh2x2)
    chi_face = collectives.device_put_process_local(chi_np, face)
    dchi_face = collectives.device_put_process_local(dchi_np, face)
    pref_d = collectives.device_put_process_local(np.float64(0.5), rep)

    # 1. response_bank local Dyson programs emit ZERO cholesky in lowered HLO (LU-only)
    built = rb._response_programs(mesh2x2, n, "off", "batch_reshard", 0.5, False, None)
    dyson_loc, _, _ = built.bind(None)
    pair_hlo = dyson_loc.pair("face").lower(h_batch, chi_face, dchi_face).as_text().lower()
    val_hlo = dyson_loc.value.lower(h_face, chi_face).as_text().lower()
    assert "cholesky" not in pair_hlo, "response_bank local pair program must be LU-only (no cholesky bloat)"
    assert "cholesky" not in val_hlo, "response_bank local value program must be LU-only (no cholesky bloat)"

    # 2. w_dyson._fused_batch_sym_dyson_program holds one solve: Cholesky (static and imaginary axis)
    #    with the LU branch for everything else.
    fused_pair = w_dyson._fused_batch_sym_dyson_program(mesh2x2, n, has_dchi=True, output_layout="face")
    fused_val = w_dyson._fused_batch_sym_dyson_program(mesh2x2, n, has_dchi=False, output_layout="face")
    for lowered in (fused_pair.lower(h_face, chi_face, dchi_face, pref_d), fused_val.lower(h_face, chi_face, pref_d)):
        hlo = lowered.as_text().lower()
        assert hlo.count("call @cholesky(") == 1 and "getrf" in hlo

    # 3. _planned_host_bank_bytes respects residence_bytes_per_rank and ignores non-host tiers
    class _FakeBankPath:
        def __init__(self, memory_kind: str, actual: int):
            self.memory_kind = memory_kind
            self._actual = actual

        def payload_bytes_per_rank(self):
            return self._actual

    assert rb._planned_host_bank_bytes(
        {"path": _FakeBankPath("file", 100), "residence_bytes_per_rank": 500},
        SimpleNamespace(), ordered=False, nq=nq, mesh_xy=mesh2x2,
    ) == 0
    assert rb._planned_host_bank_bytes(
        {"path": _FakeBankPath("host", 100), "residence_bytes_per_rank": 500},
        SimpleNamespace(), ordered=False, nq=nq, mesh_xy=mesh2x2,
    ) == 500

    # 4. _live_v_plus_host_bytes counts BOTH H and H_pinv (2x) + host-spilled V_q + host stream_bank
    face_bytes = 16 * n * n // int(mesh2x2.size)
    v_host = collectives.spill_to_q_host(h_face, delete=False)
    try:
        tok = rb._operator_token(v_host)
        bank_io = {"coulomb": {"path": None, "operator": tok}}
        got_bytes = rb._live_v_plus_host_bytes(
            bank_io,
            nq=nq,
            face_bytes=face_bytes,
            roots_staged=True,
            stream_bank=object(),
            bank_residence={"residence": "host", "bytes_per_rank": 4096},
            mesh_xy=mesh2x2,
        )
        # 2 * nq * face_bytes (H + H_pinv) + 1 * nq * face_bytes (host V_q) + 4096 (host stream_bank)
        assert got_bytes == 3 * nq * face_bytes + 4096
        got_no_staged = rb._live_v_plus_host_bytes(
            bank_io,
            nq=nq,
            face_bytes=face_bytes,
            roots_staged=False,
            stream_bank=None,
            bank_residence=None,
            mesh_xy=mesh2x2,
        )
        assert got_no_staged == nq * face_bytes
    finally:
        collectives.release_host_spill(v_host)
        rb._COULOMB_OPERATORS.clear()
        rb._OPERATOR_DIGESTS.clear()

