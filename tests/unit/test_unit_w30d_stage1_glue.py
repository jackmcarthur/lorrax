"""Wave 30-D unit tests: Stage-1 GWJAX memory-lowering JAX glue hardening.

Covers every P0, P1, P2, and slop-consolidation fix across:
- ``src/gw/isdf_fitting.py``, ``src/isdf/core.py``, ``src/isdf/cplus.py``
- ``src/isdf/zeta_mubatch.py``, ``src/gw/gflat_memory_model.py``
- ``src/common/psi_G_store.py``, ``src/common/wfn_transforms.py``
- ``src/gw/v_q_g_flat.py``
"""
from __future__ import annotations

import ast
from concurrent.futures import Future
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(shape=(2, 2)) -> Mesh:
    n = int(shape[0]) * int(shape[1])
    devs = jax.devices("cpu")
    if len(devs) < n:
        pytest.skip(f"requires {n} virtual CPU devices; have {len(devs)}")
    return Mesh(np.array(devs[:n]).reshape(shape), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ).astype(np.complex128)


def _make_spd_matrix(rng: np.random.Generator, n: int, evals: np.ndarray) -> np.ndarray:
    A = _rand_c128(rng, (n, n))
    Q, _ = np.linalg.qr(A)
    C = (Q * evals[None, :]) @ Q.conj().T
    return 0.5 * (C + C.conj().T)


# =============================================================================
# P0-1: CCT live host bytes sync + cross-rank max agreement; no room swallowing
# =============================================================================


def test_p0_1_cct_host_syncs_zstores_max_agrees_and_no_room_swallow():
    """Verify P0-1 guarantees in ``gw.isdf_fitting.fit_zeta_to_h5``:
    1) ``precomputed_zstores`` are synced before ``_estimate_live_host_bytes_for_cct``.
    2) ``_c_live_host`` is cross-rank max-agreed via ``-_agreed_chunk(-int(...))`` before
       ``_should_disk_q`` so ranks can never diverge on ``_c_disk_spill``.
    3) ``shared_device_room("zeta_fit.cholesky")`` is NOT wrapped in a try/except that
       swallows single-rank errors into ``_eigh_room = None``.
    """
    from gw import isdf_fitting

    src = inspect.getsource(isdf_fitting.fit_zeta_to_h5)
    pos_sync = src.find("_zs.sync()")
    pos_est = src.find("_estimate_live_host_bytes_for_cct")
    pos_agree = src.find("-_agreed_chunk(-int(_c_live_host))")
    pos_disk_q = src.find("_should_disk_q(")
    assert pos_sync != -1, "fit_zeta_to_h5 must sync precomputed_zstores before host-bytes estimation"
    assert pos_est != -1 and pos_sync < pos_est, "precomputed_zstores sync must precede _estimate_live_host_bytes_for_cct"
    assert pos_agree != -1 and pos_est < pos_agree < pos_disk_q, (
        "_c_live_host must be cross-rank max-agreed BEFORE _should_disk_q"
    )
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            body_text = "\n".join(ast.unparse(s) for s in node.body)
            handler_text = "\n".join(ast.unparse(h) for h in node.handlers)
            if "zeta_fit.cholesky" in body_text and "_eigh_room = None" in handler_text:
                raise AssertionError(
                    "shared_device_room('zeta_fit.cholesky') must not swallow exceptions into _eigh_room = None"
                )


# =============================================================================
# P0-2: Pad-mode exclusion in cplus & core.factor_c_q across GPU/QHost/QDisk
# =============================================================================


def test_zeta_rank_keeps_the_same_number_of_functions(cpu_mesh_2x2, monkeypatch):
    """A cut of 1 or more is how many functions every q keeps, those of the largest eigenvalues, with pads between them and on
    the face.  One that would reach below the default ratio keeps fewer and says so.  The deck calls it ``zeta_rank``."""
    from gw.gw_config import ZETA_RCOND_DEFAULT, _zeta_cut
    from isdf import core, cplus
    rng, n = np.random.default_rng(31), 12
    spectra = [2.0 ** -np.arange(0.0, 4 * n, 4)[::-1], 2.0 ** -np.arange(0.0, 2 * n, 2)[::-1]]
    assert [int((e > ZETA_RCOND_DEFAULT).sum()) for e in spectra] == [7, 12]        # what the cutoff keeps
    c = np.stack([_make_spd_matrix(rng, n, e) for e in spectra])

    def best(number):
        """``C^+`` of the ``number`` largest eigenvalues."""
        w, v = np.linalg.eigh(c)
        return np.stack([(v[q][:, -k:] / w[q][-k:]) @ v[q][:, -k:].conj().T for q, k in enumerate(number)])
    live = np.array([0, 1, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15])
    wide = np.zeros((2, 16, 16), complex)
    wide[:, live[:, None], live] = c
    pads = np.isin(np.arange(16), live, invert=True)
    said = []
    monkeypatch.setattr(cplus.log, "warning", lambda text, **_kw: said.append(text))
    for number, kept in ((3, (3, 3)), (7, (7, 7)), (9, (7, 9))):
        want = best(kept)
        for tag, a, more in (("whole", c, dict(n_logical=n)), ("pads between", wide, dict(pad_mask=jnp.asarray(pads)))):
            b, figures = cplus.factor_from_eigh(*map(jnp.asarray, np.linalg.eigh(a)), rcond=float(number), rank_log=True, **more)
            got = np.asarray(b) @ np.asarray(b).conj().swapaxes(1, 2)
            got = got if tag == "whole" else got[:, live[:, None], live]
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6 * np.abs(want).max(), err_msg=f"{tag} {number}")
            assert tuple(np.asarray(figures["rank"][0])) == kept, (tag, number)
        said.clear()
        b = np.asarray(core.factor_c_q(jax.device_put(c, jax.NamedSharding(cpu_mesh_2x2, jax.P(None, "x", "y"))), cpu_mesh_2x2,
                                       zeta_rcond=float(number)))
        np.testing.assert_allclose(b @ b.conj().swapaxes(1, 2), want, rtol=1e-6, atol=1e-6 * np.abs(want).max())
        assert len(said) == (number == 9) and all("zeta_rank = 9, but only 7" in text for text in said)
        text = cplus.rank_text(cplus.take_rank())
        assert text == f"{'7-9' if number == 9 else number} of 12 kept per q (zeta_rank {number})"

    assert _zeta_cut(dict(zeta_rcond=1e-8, zeta_rank=5)) == 5.0 and _zeta_cut(dict(zeta_rcond=1e-6)) == 1e-6
    for bad in (dict(zeta_rcond=1e-6, zeta_rank=5), dict(zeta_rcond=1e-8, zeta_rank=-1)):
        with pytest.raises(ValueError, match="GATE zeta_rank"):
            _zeta_cut(bad)


@pytest.mark.parametrize("case", ["well_conditioned", "tiny_neg_roundoff", "rank_deficient"])
def test_p0_2_cplus_factor_from_eigh_pad_mask_and_suffix_parity(case):
    """``cplus.factor_from_eigh`` with interleaved ``pad_mask`` or suffix ``n_logical``
    produces identical physical ``n_drop``, ``n_keep``, ``bound``, ``lam_min``, ``margin``,
    ``dropped_w``, and ``C^+ = B B^H`` to the unpadded physical matrix."""
    from isdf import cplus

    rng = np.random.default_rng(30021 + sum(ord(c) for c in case))
    n_phys = 10
    n_car = 16
    rcond = 1e-10
    if case == "well_conditioned":
        evals = np.geomspace(1e-7, 1.0, n_phys)
    elif case == "tiny_neg_roundoff":
        evals = np.concatenate(([-1e-15], np.geomspace(1e-5, 1.0, n_phys - 1)))
    else:
        evals = np.concatenate(([1e-13, 2e-13], np.geomspace(1e-4, 1.0, n_phys - 2)))

    C_phys = _make_spd_matrix(rng, n_phys, evals)
    # 1) Reference unpadded physical matrix
    lam_ref, V_ref = np.linalg.eigh(C_phys)
    B_ref, fig_ref = cplus.factor_from_eigh(
        jnp.asarray(lam_ref[None]), jnp.asarray(V_ref[None]),
        rcond=rcond, rank_log=True, where="ref", n_logical=n_phys,
    )
    Cplus_ref = np.asarray(B_ref[0]) @ np.asarray(B_ref[0]).conj().T

    # 2) Interleaved pad_mask (scattered active & pad rows/cols)
    active_idx = np.array([0, 2, 3, 5, 6, 8, 9, 11, 13, 15], dtype=np.int32)
    pad_mask = np.ones((n_car,), dtype=bool)
    pad_mask[active_idx] = False
    C_inter = np.zeros((n_car, n_car), dtype=np.complex128)
    C_inter[np.ix_(active_idx, active_idx)] = C_phys
    lam_i, V_i = np.linalg.eigh(C_inter)
    B_i, fig_i = cplus.factor_from_eigh(
        jnp.asarray(lam_i[None]), jnp.asarray(V_i[None]),
        rcond=rcond, rank_log=True, where="interleaved", pad_mask=jnp.asarray(pad_mask),
    )

    # 3) Suffix-padded matrix (pad at [n_phys:n_car])
    C_suf = np.zeros((n_car, n_car), dtype=np.complex128)
    C_suf[:n_phys, :n_phys] = C_phys
    lam_s, V_s = np.linalg.eigh(C_suf)
    B_s, fig_s = cplus.factor_from_eigh(
        jnp.asarray(lam_s[None]), jnp.asarray(V_s[None]),
        rcond=rcond, rank_log=True, where="suffix", n_logical=n_phys,
    )

    # figures["rank"] = (n_keep, lam_max, lam_keep_min, kappa_eff, lam_drop_hi, lam_min_phys, margin)
    # figures["certify"] = (kappa, n_drop, dropped_w, over)
    rk_ref = tuple(np.asarray(x) for x in fig_ref["rank"])
    cert_ref = tuple(np.asarray(x) for x in fig_ref["certify"])

    for tag, fig_x, B_x, idx_x in (
        ("interleaved", fig_i, B_i, active_idx),
        ("suffix", fig_s, B_s, np.arange(n_phys)),
    ):
        rk_x = tuple(np.asarray(x) for x in fig_x["rank"])
        cert_x = tuple(np.asarray(x) for x in fig_x["certify"])
        # Exact rank & certify parity
        assert int(rk_x[0][0]) == int(rk_ref[0][0]), f"{case}/{tag}: n_keep mismatch"
        assert int(cert_x[1][0]) == int(cert_ref[1][0]), f"{case}/{tag}: n_drop mismatch"
        assert bool(cert_x[3][0]) == bool(cert_ref[3][0]), f"{case}/{tag}: over/bound mismatch"
        np.testing.assert_allclose(rk_x[1], rk_ref[1], rtol=1e-12, atol=1e-14)  # lam_max
        np.testing.assert_allclose(rk_x[2], rk_ref[2], rtol=1e-12, atol=1e-14)  # lam_keep_min
        np.testing.assert_allclose(rk_x[5], rk_ref[5], rtol=1e-12, atol=1e-14)  # lam_min_phys
        np.testing.assert_allclose(rk_x[6], rk_ref[6], rtol=1e-12, atol=1e-14)  # margin
        np.testing.assert_allclose(cert_x[2], cert_ref[2], rtol=1e-12, atol=1e-14)  # dropped_w
        # C^+ = B B^H matches on active block (within kappa * eps_mach), zero on pad rows/cols
        B_np = np.asarray(B_x[0])
        Cplus_x = B_np @ B_np.conj().T
        np.testing.assert_allclose(
            Cplus_x[np.ix_(idx_x, idx_x)], Cplus_ref, rtol=1e-8, atol=1e-8,
        )
        pad_idx = np.setdiff1d(np.arange(n_car), idx_x)
        assert float(np.max(np.abs(Cplus_x[pad_idx, :]))) == 0.0
        assert float(np.max(np.abs(Cplus_x[:, pad_idx]))) == 0.0
        if case == "well_conditioned":
            assert int(cert_x[1][0]) == 0, f"{tag}: pad modes leaked into n_drop"
            assert int(rk_x[0][0]) == n_phys
            assert bool(cert_x[3][0]) is False


def test_p0_2_factor_c_q_interleaved_pad_gpu_vs_qhost_vs_qdisk_parity(
    tmp_path, monkeypatch,
):
    """``isdf.core.factor_c_q`` with interleaved ``pad_mask`` produces identical ``B B^H``
    and identical physical ``rank`` & ``certify`` figures on device, ``QHostSpill``, and ``QDiskSpill``."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import restore_any_host_spill, spill_to_q_disk, spill_to_q_host
    from common.grouped_layout import build_square_grouped_shard_layout
    from gw import isdf_fitting
    from isdf import cplus
    from isdf.core import factor_c_q
    from runtime.padding import padded_mu_extent

    src_fit = inspect.getsource(isdf_fitting.fit_zeta_to_h5)
    assert "_pass_pad_diag = bool(need_pad_diag and v != 0)" in src_fit

    mesh = _mesh((2, 2))
    n_log = 10
    labels = np.array([0] * 7 + [1] * 3)  # unequal groups -> interleaved pad slots!
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    r_frac = np.stack((np.arange(n_log), np.zeros(n_log), np.zeros(n_log)), axis=1).astype(np.int32)
    basis = PackedCentroidBasis(
        mesh, layout, r_frac, int(padded_mu_extent(n_log, mesh)), (n_log, 1, 1),
    )
    assert not np.all(basis.active_mask[:n_log]), "test fixture must have interleaved pad slots"
    n_car = int(basis.n_packed)
    pad_mask = ~np.asarray(basis.active_mask, dtype=bool)
    active_idx = np.flatnonzero(~pad_mask)
    Q_cnt = 2

    rng = np.random.default_rng(30022)
    C_full = np.zeros((Q_cnt, n_car, n_car), dtype=np.complex128)
    for q in range(Q_cnt):
        evals = np.geomspace(1e-6 * (q + 1), 1.0, n_log)
        C_phys = _make_spd_matrix(rng, n_log, evals)
        C_full[q][np.ix_(active_idx, active_idx)] = C_phys

    captured_figs = []
    orig_report = cplus.report

    def _spy_report(figures, *, rcond, n_log, where="zeta rank_truncate"):
        captured_figs.append({k: tuple(np.asarray(x) for x in v) if isinstance(v, tuple) else np.asarray(v)
                              for k, v in figures.items()})
        return orig_report(figures, rcond=rcond, n_log=n_log, where=where)

    monkeypatch.setattr(cplus, "report", _spy_report)

    sh = NamedSharding(mesh, P(None, "x", "y"))
    C_dev = jax.device_put(C_full, sh)
    C_qhost = spill_to_q_host(jax.device_put(C_full, sh), delete=True)
    C_qdisk = spill_to_q_disk(
        jax.device_put(C_full, sh),
        scratch_dir=str(tmp_path / "c_qdisk"),
        tag="p02_c",
        delete=True,
    )
    try:
        B_dev = factor_c_q(
            C_dev, mesh, n_rmu_logical=n_log, pad_mask=pad_mask,
            solver_kind="rank_truncate",
        )
        B_qhost = factor_c_q(
            C_qhost, mesh, n_rmu_logical=n_log, pad_mask=pad_mask,
            solver_kind="rank_truncate",
            return_q_host_spill=True,
        )
        B_qdisk = factor_c_q(
            C_qdisk, mesh, n_rmu_logical=n_log, pad_mask=pad_mask,
            solver_kind="rank_truncate",
            return_q_host_spill=True,
            use_disk_spill=True,
            disk_spill_dir=str(tmp_path / "b_qdisk"),
        )
        try:
            assert len(captured_figs) == 3
            fig_dev, fig_host, fig_disk = captured_figs
            for tag, fx in (("qhost", fig_host), ("qdisk", fig_disk)):
                np.testing.assert_array_equal(fx["certify"][1], np.zeros(Q_cnt, dtype=int))  # n_drop == 0!
                np.testing.assert_array_equal(fx["rank"][0], np.full(Q_cnt, n_log, dtype=int))  # n_keep == n_log!
                np.testing.assert_array_equal(fx["certify"][3], np.zeros(Q_cnt, dtype=bool))  # over == False!
                np.testing.assert_allclose(fx["rank"][5], fig_dev["rank"][5], rtol=1e-12, atol=1e-14)
            B_dev_np = np.asarray(jax.device_get(B_dev))
            B_host_np = np.asarray(jax.device_get(restore_any_host_spill(B_qhost)))
            B_disk_np = np.asarray(jax.device_get(restore_any_host_spill(B_qdisk)))
            for q in range(Q_cnt):
                Cp_dev = B_dev_np[q] @ B_dev_np[q].conj().T
                Cp_host = B_host_np[q] @ B_host_np[q].conj().T
                Cp_disk = B_disk_np[q] @ B_disk_np[q].conj().T
                np.testing.assert_allclose(Cp_host, Cp_dev, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(Cp_disk, Cp_dev, rtol=1e-11, atol=1e-11)
        finally:
            if hasattr(B_qhost, "close"):
                B_qhost.close()
            if hasattr(B_qdisk, "close"):
                B_qdisk.close()
    finally:
        C_qdisk.close()


# =============================================================================
# P0-3 & P1-2: _fit_mubatch syncs lookahead stores & closes stores on exception
# =============================================================================


def test_p0_3_fit_mubatch_lookahead_sync_and_exception_cleanup():
    """Verify P0-3 (``for st in stores: st.sync()`` after lookahead ``else:`` loop) and
    P1-2 (``_fit_succeeded`` unwind closes every store with ``collective=False, suppress_error=True``)."""
    from gw import isdf_fitting

    src = inspect.getsource(isdf_fitting._fit_mubatch)
    pos_lookahead = src.find("_st0_rank_local_lookahead")
    pos_else = src.find("else:", pos_lookahead)
    pos_post_sync = src.find("st.sync()", pos_else)
    pos_finally = src.find("finally:", pos_else)
    assert pos_lookahead != -1 and pos_else != -1 and pos_else < pos_post_sync < pos_finally, (
        "_fit_mubatch must call st.sync() on all stores after the else: lookahead loop"
    )
    assert "_fit_succeeded = False" in src
    assert "_fit_succeeded = True" in src
    assert "st.close(collective=False, suppress_error=True)" in src

    closed_calls = []

    class _SpyStore:
        def close(self, *, collective=True, suppress_error=False):
            closed_calls.append((collective, suppress_error))

    channels = [SimpleNamespace(L_q=None, lu_piv=None)]
    isdf_fitting._release_fit_channels_and_zstores(channels, {0: _SpyStore(), 1: _SpyStore()})
    assert closed_calls == [(False, True), (False, True)]


# =============================================================================
# P0-4: _allow_2gemm_for_branch headroom on ALL branches & consume_fit_factor
# =============================================================================


def test_p0_4_allow_2gemm_for_branch_enforces_headroom_all_branches():
    """``_allow_2gemm_for_branch`` enforces 3.5*M <= 0.85*eff_room on 1-q host,
    resident Q == 1, and resident Q > 1 (including live_room <= qm_bytes -> False)."""
    from isdf.zeta_mubatch import _allow_2gemm_for_branch

    one_q_m = 1.0e9
    assert _allow_2gemm_for_branch(
        Q=1, one_q_m=one_q_m, qm_bytes=one_q_m, agreed_room=3.0e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is False
    assert _allow_2gemm_for_branch(
        Q=1, one_q_m=one_q_m, qm_bytes=one_q_m, agreed_room=5.0e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is True
    qm_bytes = 4.0 * one_q_m
    assert _allow_2gemm_for_branch(
        Q=4, one_q_m=one_q_m, qm_bytes=qm_bytes, agreed_room=3.0e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is False
    assert _allow_2gemm_for_branch(
        Q=4, one_q_m=one_q_m, qm_bytes=qm_bytes, agreed_room=6.0e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is False
    assert _allow_2gemm_for_branch(
        Q=4, one_q_m=one_q_m, qm_bytes=qm_bytes, agreed_room=9.0e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is True
    assert _allow_2gemm_for_branch(
        Q=4, one_q_m=one_q_m, qm_bytes=qm_bytes, agreed_room=2.0e9,
        use_1q_host_v=True, b_is_host_spill=True, consume_fit_factor=True,
    ) is False
    assert _allow_2gemm_for_branch(
        Q=4, one_q_m=one_q_m, qm_bytes=qm_bytes, agreed_room=2.0e9,
        use_1q_host_v=True, b_is_host_spill=False, consume_fit_factor=True,
    ) is True


def test_p0_4_consume_fit_factor_uniform_and_release_fit_factor_contract(monkeypatch):
    """``release_fit_factor()`` default (``delete=False``) preserves external device refs;
    ``consume_fit_factor=True`` uniformly frees/deletes ``L_q`` across Q==1 2-GEMM,
    Q>1 3-GEMM resident, and 1-q host V_q, while ``consume_fit_factor=False`` preserves it."""
    from common import gpu_utils
    from common.collectives import spill_to_q_host
    from isdf import zeta_mubatch as zm
    from runtime.padding import padded_axis

    mesh = _mesh((2, 2))
    P_ = int(mesh.size)
    rng = np.random.default_rng(30041)
    mu, ng, g_tile = 8, 8, 4
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    ext_ref = jax.device_put(_rand_c128(rng, (1, mu, mu)), face_sh)
    z_chk = object.__new__(zm.ZetaG)
    z_chk.L_q = ext_ref
    z_chk.lu_piv = None
    z_chk.release_fit_factor()
    assert z_chk.L_q is None
    assert not ext_ref.is_deleted(), "release_fit_factor(delete=False) must NOT delete aliased external ref"

    z_chk.L_q = ext_ref
    z_chk.release_fit_factor(delete=True)
    assert z_chk.L_q is None
    assert ext_ref.is_deleted(), "release_fit_factor(delete=True) must delete device array"

    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _s: 1 << 30)
    for mode, Q_val, use_1q, force_2g in (
        ("q1_2gemm", 1, False, True),
        ("q2_3gemm", 2, False, False),
        ("q2_1q_host", 2, True, False),
    ):
        for consume in (False, True):
            q_ax = padded_axis(Q_val, P_, name="q")
            g_ax = padded_axis(ng, g_tile, name="g")
            st = zm.ZStore(
                mesh=mesh, q_axis=q_ax, mu_pad=mu, g_axis=g_ax, b=mu,
                placement="host", n_batch=1,
            )
            Z_np = _rand_c128(rng, (Q_val, mu, ng))
            st.write_batch(
                0, jax.device_put(Z_np, NamedSharding(mesh, P(None, ("x", "y"), None))),
                consume_rows=True,
            )
            B_np = _rand_c128(rng, (Q_val, mu, mu))
            B_dev = jax.device_put(B_np, face_sh)
            B_in = spill_to_q_host(B_dev, delete=True) if use_1q else B_dev
            v_tbl = rng.uniform(0.5, 1.5, (Q_val, ng)).astype(np.complex128)
            keep = np.zeros((Q_val, 1), dtype=np.int32)
            z = zm.ZetaG(
                store=st, mesh=mesh, L_q=B_in, lu_piv=None,
                solver_kind="rank_truncate", batched_route="auto",
                n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
                ngk_per_q=np.full(Q_val, ng, dtype=np.int32),
                gvec_components=np.zeros((Q_val, 3, ng), dtype=np.int32),
                path="unused.h5",
            )
            try:
                V_out = z.contract_v(
                    v_tbl, keep=keep,
                    consume_fit_factor=consume,
                    return_host_spill=use_1q,
                    _use_2gemm=force_2g,
                )
                if consume:
                    assert z.L_q is None, f"{mode}: L_q must be None when consume_fit_factor=True"
                    assert B_in.is_deleted(), f"{mode}: factor must be deleted/released when consume_fit_factor=True"
                else:
                    assert z.L_q is B_in, f"{mode}: L_q must be preserved when consume_fit_factor=False"
                    assert not B_in.is_deleted(), f"{mode}: factor must remain alive when consume_fit_factor=False"
                if hasattr(V_out, "delete"):
                    V_out.delete()
            finally:
                st.close()


# =============================================================================
# P0 Abort-Commit + P1-2 + P2-7: ZStore init/close error propagation & barriers
# =============================================================================


def test_p0_zstore_refuses_removed_phdf5_backend(tmp_path):
    """Legacy ``disk_backend='phdf5'`` is pruned and refuses clearly with ``ValueError``."""
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh((1, 1))
    with pytest.raises(ValueError, match="phdf5.*removed|rank_local"):
        ZStore(
            mesh=mesh, q_axis=padded_axis(2, 1, name="q"), mu_pad=4,
            g_axis=padded_axis(8, 4, name="g"), b=4,
            placement="disk", scratch_path=str(tmp_path / "z_phdf5.h5"), n_batch=1,
            disk_backend="phdf5",
        )
    with pytest.raises(ValueError, match="unknown disk_backend"):
        ZStore(
            mesh=mesh, q_axis=padded_axis(2, 1, name="q"), mu_pad=4,
            g_axis=padded_axis(8, 4, name="g"), b=4,
            placement="disk", scratch_path=str(tmp_path / "z_bad.h5"), n_batch=1,
            disk_backend="bogus",
        )


def test_p0_zstore_close_propagates_async_err_and_no_barrier(
    tmp_path, monkeypatch,
):
    """Verify:
    1) Pending async host-write errors propagate from ``close(suppress_error=False)``.
    2) ``close(collective=False, suppress_error=True)`` NEVER invokes ``barrier`` on host or rank_local disk.
    """
    from common import collectives as coll
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    barrier_tags = []
    monkeypatch.setattr(coll, "barrier", lambda tag="": barrier_tags.append(tag))

    mesh = _mesh((1, 1))
    st_host = ZStore(
        mesh=mesh, q_axis=padded_axis(2, 1, name="q"), mu_pad=4,
        g_axis=padded_axis(8, 4, name="g"), b=4,
        placement="host", n_batch=1, async_write=True,
    )
    fut = Future()
    fut.set_exception(OSError("simulated async host write EIO"))
    st_host._pending_future = fut

    with pytest.raises(OSError, match="simulated async host write EIO"):
        st_host.close(collective=False, suppress_error=False)
    assert barrier_tags == [], "close() must NEVER call barrier() when collective=False"

    st_disk = ZStore(
        mesh=mesh, q_axis=padded_axis(2, 1, name="q"), mu_pad=4,
        g_axis=padded_axis(8, 4, name="g"), b=4,
        placement="disk", scratch_path=str(tmp_path / "z_rl_close"), n_batch=1,
    )
    st_disk.close(collective=False, suppress_error=True)
    assert barrier_tags == []


def test_p0_zstore_wait_async_awaits_zspill_and_no_double_shutdown(tmp_path):
    """``ZStore._wait_async()`` awaits ``self._zspill.flush()`` when present, and
    ``ZStore.close()`` on rank-local disk does NOT double-shutdown ``_writer_exec``."""
    from common.collectives import device_put_process_local
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh((1, 1))
    st = ZStore(
        mesh=mesh, q_axis=padded_axis(2, 1, name="q"), mu_pad=4,
        g_axis=padded_axis(8, 4, name="g"), b=4,
        placement="disk", scratch_path=str(tmp_path / "z_rl"), n_batch=1,
    )
    flush_calls = []
    orig_flush = st._zspill.flush

    def _spy_flush(*a, **kw):
        flush_calls.append(kw.get("agree"))
        return orig_flush(*a, **kw)

    st._zspill.flush = _spy_flush
    arr = np.ones((2, 4, 8), dtype=np.complex128)
    st.write_batch(0, device_put_process_local(arr, NamedSharding(mesh, P(None, ("x", "y"), None))))
    st._wait_async(agree=True)
    assert flush_calls == [True], "_wait_async must await self._zspill.flush(agree=...)"

    shutdown_count = [0]
    exec_obj = st._writer_exec
    orig_shutdown = exec_obj.shutdown

    def _spy_shutdown(*a, **kw):
        shutdown_count[0] += 1
        return orig_shutdown(*a, **kw)

    exec_obj.shutdown = _spy_shutdown
    st.close()
    assert shutdown_count[0] <= 1, f"redundant _writer_exec.shutdown() called {shutdown_count[0]} times"


# =============================================================================
# P1-1: Terminal face donation & ShapeDtypeStruct compile-ahead
# =============================================================================


def test_p1_1_finish_centroid_faces_donates_and_start_ahead_uses_abstract(monkeypatch):
    """Verify:
    1) ``_finish_centroid_faces(..., donate=None)`` without ``convert`` preserves inputs.
    2) ``_finish_centroid_faces(..., donate=True)`` donates inputs (no 2x face spike).
    3) ``load_parent_psi_G`` passes ``ShapeDtypeStruct`` (never concrete ``jax.Array``)
       to ``compile_ahead`` and donates accumulator buffers on terminal exchange.
    """
    from common import jax_compile_cache, psi_G_store as pgs, wfn_transforms as wt

    mesh = _mesh((2, 2))
    sh_y = NamedSharding(mesh, P(None, "x", None, "y"))
    sh_x = NamedSharding(mesh, P(None, "x", "y", None))
    y_in = jax.device_put(np.ones((2, 4, 1, 4), dtype=np.complex128), sh_y)
    x_in = jax.device_put(np.ones((2, 4, 4, 1), dtype=np.complex128), sh_x)

    def _id_finish(y, x, _nk):
        return y * 2.0, (None if x is None else x * 3.0)

    out_y, out_x = wt._finish_centroid_faces(_id_finish, (y_in, x_in), 2)
    assert not y_in.is_deleted() and not x_in.is_deleted()
    np.testing.assert_allclose(np.asarray(jax.device_get(out_y)), 2.0)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_x)), 3.0)

    y_don = jax.device_put(np.ones((2, 4, 1, 4), dtype=np.complex128), sh_y)
    x_don = jax.device_put(np.ones((2, 4, 4, 1), dtype=np.complex128), sh_x)
    out_y2, out_x2 = wt._finish_centroid_faces(_id_finish, (y_don, x_don), 2, donate=True)
    assert y_don.is_deleted() and x_don.is_deleted(), "donate=True must donate terminal face inputs"
    np.testing.assert_allclose(np.asarray(jax.device_get(out_y2)), 2.0)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_x2)), 3.0)

    seen_concrete_in_compile_ahead = []
    orig_ca = jax_compile_cache.compile_ahead

    def _spy_ca(kern, *args):
        for leaf in jax.tree.leaves(args):
            if isinstance(leaf, jax.Array):
                seen_concrete_in_compile_ahead.append(type(leaf).__name__)
        return orig_ca(kern, *args)

    monkeypatch.setattr(jax_compile_cache, "compile_ahead", _spy_ca)

    fft_grid = (4, 4, 4)
    nk, nb, ns, ng = 2, 4, 1, 8
    rng = np.random.default_rng(30110)
    psi_np = _rand_c128(rng, (nk, nb, ns, ng))
    sidx = np.tile(np.arange(ng, dtype=np.int32), (nk, 1))
    kvecs = np.zeros((nk, 3), dtype=np.float64)
    cidx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)

    class _MiniLoader:
        def __init__(self):
            self.nkpts = nk
            self.nbands = nb
            self.nspinor = ns
            self.ngkmax = ng

        def box_index(self, k="ibz"):
            return sidx

        def kvecs(self, k="ibz"):
            return kvecs

        def load(self, bands, *, k="ibz", sharding=None, bispinor=False, bispinor_lift=None):
            b0, b1 = bands
            arr = psi_np[:, b0:b1]
            return jax.device_put(arr, NamedSharding(mesh, sharding))

    meta = SimpleNamespace(
        fft_grid=fft_grid, nspinor=ns, nk_tot=nk, b_id_4_user=nb,
        mu_basis=None,
    )
    wt._EXECUTABLES.clear()
    for sf in (False, True):
        res = pgs.load_parent_psi_G(
            wfn=_MiniLoader(), mesh_xy=mesh, meta=meta,
            band_range=(0, nb), band_chunk=4,
            centroid_indices=cidx, centroid_lattice=fft_grid,
            placement="none", single_face=sf, show_progress=False,
            print_fn=lambda *_a: None,
        )
        assert res.faces is not None
        assert res.faces[0].shape == (nk, nb, ns, 4)
        if sf:
            assert res.faces[1] is None
        else:
            assert res.faces[1].shape == (nk, 4, nb, ns)
    assert seen_concrete_in_compile_ahead == [], (
        f"_start_ahead must never pass concrete jax.Array to compile_ahead: {seen_concrete_in_compile_ahead}"
    )


# =============================================================================
# P1-3: Stage-0 memory pricing (no ph_b, Tier-3 IFFT box) & band-chunked face gather
# =============================================================================


def test_p1_3_stage0_memory_pricing_removes_ph_b_and_prices_ifft_box():
    """Verify:
    1) ``route_g_host_stage0_peak_bytes(..., fft_box_vol=0)`` has NO stale ``ph_b`` term.
    2) ``fft_box_vol > 0`` accurately prices the Tier-3 tiled 3D IFFT box.
    3) ``plan_zeta_route_g`` prices Tier 3 > Tier 2 by the 3D IFFT box term.
    """
    from gw.gflat_memory_model import plan_zeta_route_g
    from isdf.zeta_mubatch import route_g_host_stage0_peak_bytes

    p_no_fft = route_g_host_stage0_peak_bytes(
        n_src=4, n_pc=2, ns=1, b=16, c=4, ngk_l=100, P=4,
        nb_c_max=8, equal_windows=True, rows_bytes=0, fft_box_vol=0,
    )
    # Exact formula without ph_b:
    # d_own = 16 * 4 * 1 * 4 * 1 * (4 * 100 + 1) = 102656
    # xb_b = 16 * 2 * 8 * 1 * 16 = 4096; psi_c = 16 * 2 * 8 * 1 * 100 = 25600
    # d_loc = 16 * 2 * 1 * 16 * 1 * 100 = 51200; in_flight = max(3*4096 + 3*25600 + 51200, 2*51200) = 140288
    expected_no_phb = 102656 + 140288
    assert p_no_fft == expected_no_phb

    # With fft_box_vol = 64**3 = 262144: ws_tile = min(8*1, 128MiB // (16*2*262144)) = 8
    # fft_box = 2 * 16 * 2 * 8 * 262144 = 134_217_728
    p_with_fft = route_g_host_stage0_peak_bytes(
        n_src=4, n_pc=2, ns=1, b=16, c=4, ngk_l=100, P=4,
        nb_c_max=8, equal_windows=True, rows_bytes=0, fft_box_vol=262144,
    )
    assert p_with_fft == expected_no_phb + 2 * 16 * 2 * 8 * 262144

    mesh = _mesh((2, 2))
    meta = SimpleNamespace(
        fft_grid=(64, 64, 64), nspinor=1, nk_tot=4, nk_ibz=2,
        n_rmu=16, n_rmu_padded=16, n_rmu_c=16,
        b_id_0=0, b_id_3=4, b_id_4=16, b_id_4_user=16,
    )
    plan_t2 = plan_zeta_route_g(
        meta=meta, mesh_xy=mesh, n_q_selected=2, ngkmax=64,
        n_col=16, n_s=16,
        budget_gb=10.0, host_budget_bytes=20e9, force_source="host",
        psi_ngkmax=64, fit_nb=16, backend="CUDA",
    )
    plan_t3 = plan_zeta_route_g(
        meta=meta, mesh_xy=mesh, n_q_selected=2, ngkmax=64,
        n_col=16, n_s=16,
        budget_gb=10.0, host_budget_bytes=20e9, force_source="host_passes",
        psi_ngkmax=64, fit_nb=16, backend="CUDA",
    )
    # Tier 3 prices the 2 * 128 MiB tiled 3D IFFT box in Stage 0 (min_config_bytes);
    # Tier 2 uses band-chunked face gather (0 B 3D IFFT box).
    assert plan_t3.min_config_bytes > plan_t2.min_config_bytes + 200 * 2**20


@pytest.mark.parametrize("band_offset", [0, 2])
def test_p1_3_and_p1_6_band_chunked_face_gather_matches_full_face_and_band_offset(band_offset):
    """Band-chunked ``_gather_xb_chunk_from_face`` (``face_direct=True``) matches full-face
    ``_gather_xb_p_from_face`` + ``_slice_xb_band_chunk_from_face`` AND direct reference
    to ``< 1e-13`` for both ``band_offset=0`` and non-zero ``band_offset``."""
    from isdf.zeta_mubatch import (
        _route_g_stage0_face_xb_kernel,
        _route_g_stage0_step_kernel,
    )

    mesh = _mesh((2, 2))
    P_ = int(mesh.size)
    rng = np.random.default_rng(30130 + band_offset)
    n_src, nb_face, ns, mu_pad = 3, 12, 2, 8
    n_pc, width, b, ngk_l = 2, 4, 4, 6
    nb_fit = 8
    assert band_offset + nb_fit <= nb_face

    psi_face_np = _rand_c128(rng, (n_src, nb_face, ns, mu_pad))
    psi_c_np = _rand_c128(rng, (n_pc, width, ns, ngk_l * P_))
    slots_np = np.array([1, 5, 2, 7], dtype=np.int32)
    live_np = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float64)
    wl_np = rng.uniform(0.5, 2.0, (nb_fit,)).astype(np.float64)

    face_sh = NamedSharding(mesh, P(None, "x", None, "y"))
    psi_c_sh = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    rep_sh = NamedSharding(mesh, P())
    d_sh = NamedSharding(mesh, P(None, None, None, None, ("x", "y")))

    psi_face_d = jax.device_put(psi_face_np, face_sh)
    psi_c_d = jax.device_put(psi_c_np, psi_c_sh)
    slots_d = jax.device_put(slots_np, rep_sh)
    live_d = jax.device_put(live_np, rep_sh)
    wl_d = jax.device_put(wl_np, rep_sh)
    p0_d = jax.device_put(np.int32(1), rep_sh)
    b0_d = jax.device_put(np.int32(2), rep_sh)
    off_d = jax.device_put(np.int32(0), rep_sh)
    hi_d = jax.device_put(np.int32(width), rep_sh)
    d_init = jax.device_put(np.zeros((n_pc, ns, b, ns, ngk_l * P_), dtype=np.complex128), d_sh)

    # Path A: legacy pre-gathered xb_p_x (face_direct=False)
    k_xb = _route_g_stage0_face_xb_kernel(mesh, n_pc, ns)
    xb_p_x = k_xb(psi_face_d, slots_d, live_d, p0_d)
    k_step_old = _route_g_stage0_step_kernel(
        mesh, (4, 4, 4), width, both=False,
        use_psi_face=True, face_direct=False, band_offset=band_offset,
    )
    d_old, _ = k_step_old(d_init, psi_c_d, xb_p_x, wl_d, b0_d, off_d, hi_d)

    # Path B: band-chunked O(width) direct gather (face_direct=True)
    d_init2 = jax.device_put(np.zeros((n_pc, ns, b, ns, ngk_l * P_), dtype=np.complex128), d_sh)
    k_step_new = _route_g_stage0_step_kernel(
        mesh, (4, 4, 4), width, both=False,
        use_psi_face=True, face_direct=True, band_offset=band_offset,
        n_pc=n_pc, ns=ns,
    )
    d_new, _ = k_step_new(d_init2, psi_c_d, psi_face_d, slots_d, live_d, p0_d, wl_d, b0_d, off_d, hi_d)

    xb_ref = (
        psi_face_np[1:1 + n_pc, band_offset + 2:band_offset + 2 + width, :, :][:, :, :, slots_np]
        * live_np[None, None, None, :]
    )
    d_ref = np.einsum("pnsb,n,pnrg->psbrg", xb_ref, wl_np[2:2 + width], psi_c_np)

    np.testing.assert_allclose(np.asarray(jax.device_get(d_old)), d_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(jax.device_get(d_new)), d_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(d_new)), np.asarray(jax.device_get(d_old)),
        rtol=1e-14, atol=1e-14,
    )


# =============================================================================
# P1-4 & P2-2: n_loc in prepare_rows, gflat host budget & g_disk_cap recompute,
#              psi_G_store D2H prefetch_small_shards_to_host_async + strip fallback
# =============================================================================


def test_p1_4_zstore_prepare_rows_accounts_for_n_loc(monkeypatch):
    """``ZStore.prepare_rows`` scales the process pinned-pool ceiling down by ``n_loc``."""
    from common import collectives as coll
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh4 = _mesh((2, 2))  # n_loc = 4
    mesh1 = _mesh((1, 1))  # n_loc = 1
    rng = np.random.default_rng(30140)
    monkeypatch.setattr(coll, "_H2D_CHUNK_BYTES", 10240)
    monkeypatch.setattr(coll, "PINNED_BURST_FLUSH_BYTES", 10240)

    st1 = ZStore(
        mesh=mesh1, q_axis=padded_axis(4, 1, name="q1"), mu_pad=2,
        g_axis=padded_axis(16, 4, name="g1"), b=2,
        placement="host", n_batch=1,
    )
    st4 = ZStore(
        mesh=mesh4, q_axis=padded_axis(4, 4, name="q4"), mu_pad=8,
        g_axis=padded_axis(16, 4, name="g4"), b=8,
        placement="host", n_batch=1,
    )
    r1 = jax.device_put(_rand_c128(rng, (4, 2, 16)), NamedSharding(mesh1, P(None, ("x", "y"), None)))
    r4 = jax.device_put(_rand_c128(rng, (4, 8, 16)), NamedSharding(mesh4, P(None, ("x", "y"), None)))
    p1 = st1.prepare_rows(r1, consume=True)
    p4 = st4.prepare_rows(r4, consume=True)
    assert not isinstance(p1, tuple), "n_loc=1 (2048 <= 5120) should NOT split"
    assert isinstance(p4, tuple) and len(p4) == 2, (
        f"n_loc=4 (2048 > 5120//4=1280) MUST split into 2 strips; got {type(p4)}"
    )
    st1.close()
    st4.close()


def test_p1_4_and_p2_2_gflat_per_device_host_budget_and_g_disk_cap_recompute(monkeypatch):
    """Verify:
    1) ``plan_zeta_route_g`` divides ``host_bytes_per_process`` by ``_local_device_count(mesh_xy)``.
    2) When ``g_disk_cap`` shrinks ``g_tile`` in ``plan_zeta_route_g``, ``hwm``, ``store_bytes``,
       ``n_r_passes``, and ``host_budget_bytes`` are recomputed consistently for the shrunk ``g_tile``.
    """
    from common import gpu_utils
    from gw import gflat_memory_model as gm

    mesh4 = _mesh((2, 2))
    assert gm._local_device_count(mesh4) == 4
    assert gm._local_device_count(None) == 1

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac: 40e9 * frac)
    meta = SimpleNamespace(
        fft_grid=(12, 12, 12), nspinor=1, nk_tot=4, nk_ibz=2,
        n_rmu=32, n_rmu_padded=32, n_rmu_c=32,
        b_id_0=0, b_id_3=4, b_id_4=16, b_id_4_user=16,
    )
    p4 = gm.plan_zeta_route_g(
        meta=meta, mesh_xy=mesh4, n_q_selected=4, ngkmax=64,
        n_col=16, n_s=16,
        budget_gb=10.0, psi_ngkmax=64, fit_nb=16, backend="CUDA",
    )
    # Per-device raw host budget = (40e9 * _ZSTORE_HOST_FRAC) / 4 = 8.0e9 (not 32.0e9!)
    expected_per_dev = (40e9 * gm._ZSTORE_HOST_FRAC) / 4.0
    assert abs(p4.host_budget_bytes - expected_per_dev) < 1e6

    monkeypatch.setattr(gm, "_ZSTORE_DISK_READ_RETAIN_BYTES", 4096)
    p_shrunk = gm.plan_zeta_route_g(
        meta=meta, mesh_xy=mesh4, n_q_selected=4, ngkmax=256,
        n_col=16, n_s=16,
        budget_gb=10.0, host_budget_bytes=1.0,
        psi_ngkmax=64, fit_nb=16, backend="CUDA",
    )
    assert p_shrunk.placement == "disk"
    assert p_shrunk.g_tile <= 32, f"expected g_disk_cap to shrink g_tile, got {p_shrunk.g_tile}"
    n_Gt_eff = math.ceil(256 / p_shrunk.g_tile)
    exp_store, exp_pl = gm.zstore_layout(
        4, p_shrunk.n_batch * p_shrunk.b, n_Gt_eff * p_shrunk.g_tile,
        n_vertex=1, n_ranks=4, host_budget_bytes=p_shrunk.host_budget_bytes,
    )
    assert exp_pl == "disk"
    assert p_shrunk.store_bytes == exp_store
    assert abs(p_shrunk.hwm_bytes - sum(p_shrunk.breakdown.values())) < 1e-6


@pytest.mark.parametrize("nk_val", [1, 3])
@pytest.mark.parametrize("store_conj", [False, True])
def test_p1_4_psi_g_store_d2h_prefetch_gate_and_bounded_strip_fallback(
    monkeypatch, nk_val, store_conj,
):
    """``load_parent_psi_G(..., placement='host')`` routes D2H through
    ``prefetch_small_shards_to_host_async`` and falls back cleanly when chunk bytes
    exceed ``_pinned_burst_cap()``."""
    from common import collectives as coll, psi_G_store as pgs

    mesh = _mesh((2, 2))
    fft_grid = (4, 4, 4)
    nb, ns, ng = 8, 1, 8
    rng = np.random.default_rng(30145 + nk_val + int(store_conj) * 10)
    psi_np = _rand_c128(rng, (nk_val, nb, ns, ng))
    sidx = np.tile(np.arange(ng, dtype=np.int32), (nk_val, 1))
    kvecs = np.zeros((nk_val, 3), dtype=np.float64)

    class _Loader:
        def __init__(self):
            self.nkpts = nk_val
            self.nbands = nb
            self.nspinor = ns
            self.ngkmax = ng

        def box_index(self, k="ibz"):
            return sidx

        def kvecs(self, k="ibz"):
            return kvecs

        def load(self, bands, *, k="ibz", sharding=None, bispinor=False, bispinor_lift=None):
            b0, b1 = bands
            return jax.device_put(psi_np[:, b0:b1], NamedSharding(mesh, sharding))

    meta = SimpleNamespace(fft_grid=fft_grid, nspinor=ns, nk_tot=nk_val, b_id_4_user=nb)
    p_dev = pgs.load_parent_psi_G(
        wfn=_Loader(), mesh_xy=mesh, meta=meta, band_range=(0, nb), band_chunk=4,
        placement="device", show_progress=False, print_fn=lambda *_a: None,
    )

    pf_calls = []
    orig_pf = coll.prefetch_small_shards_to_host_async

    def _spy_pf(arr):
        res = orig_pf(arr)
        pf_calls.append(res)
        return res

    monkeypatch.setattr(coll, "prefetch_small_shards_to_host_async", _spy_pf)
    monkeypatch.setattr(coll, "_H2D_CHUNK_BYTES", 128)
    monkeypatch.setattr(coll, "PINNED_BURST_FLUSH_BYTES", 128)

    p_host = pgs.load_parent_psi_G(
        wfn=_Loader(), mesh_xy=mesh, meta=meta, band_range=(0, nb), band_chunk=4,
        placement="host", store_conj=store_conj, show_progress=False,
        print_fn=lambda *_a: None,
    )
    assert len(pf_calls) == 2 and all(r is False for r in pf_calls), (
        f"prefetch_small_shards_to_host_async must refuse chunks > cap: {pf_calls}"
    )
    coords = pgs._mesh_device_coords(mesh)
    for sh in p_dev.psi_G.addressable_shards:
        xy = coords[id(sh.device)]
        ref = np.asarray(jax.device_get(sh.data))
        if store_conj:
            ref = np.conjugate(ref)
        np.testing.assert_array_equal(p_host.host_tiles[xy], ref)


# =============================================================================
# P1-5: NaN propagation & generic HostSpill support in gw.v_q_g_flat
# =============================================================================


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("pos", ["first", "middle", "last"])
def test_p1_5_scan_max_abs_and_2imag_propagates_nan(large, pos):
    """``_scan_max_abs_and_2imag_parallel`` propagates NaN in both single- and multi-threaded paths."""
    from gw.v_q_g_flat import _scan_max_abs_and_2imag_parallel

    shape = (32, 10240) if large else (8, 16)
    arr = np.ones(shape, dtype=np.complex128) * (2.0 + 0.5j)
    idx = 0 if pos == "first" else (shape[0] // 2 if pos == "middle" else shape[0] - 1)
    arr[idx, 3] = np.nan + 0.0j
    s_val, d_val = _scan_max_abs_and_2imag_parallel(arr, want_imag=True)
    assert math.isnan(s_val), f"NaN in real part swallowed (large={large}, pos={pos})"
    assert not math.isnan(d_val)

    arr2 = np.ones(shape, dtype=np.complex128) * (2.0 + 0.5j)
    arr2[idx, 3] = 1.0 + 1j * np.nan
    s_val2, d_val2 = _scan_max_abs_and_2imag_parallel(arr2, want_imag=True)
    assert math.isnan(s_val2) and math.isnan(d_val2), (
        f"NaN in imag part swallowed (large={large}, pos={pos})"
    )


@pytest.mark.parametrize("spill_kind", ["qhost", "qdisk", "generic_host_np", "generic_host_cpu_jax"])
def test_p1_5_project_fixed_q_and_measure_covariance_host_spill_and_nan(
    tmp_path, spill_kind,
):
    """``_project_fixed_q_host_spill`` and ``_measure_covariance_host_spill``:
    1) Support generic ``HostSpill`` (both read-only NumPy shards AND CPU JAX array shards)
       without ``TypeError`` or ``AttributeError``.
    2) Match exact finite TRS projection bit-for-bit across all spill types.
    3) Propagate ``NaN`` faithfully in fixed rows, non-fixed rows, and covariance scale/residual.
    """
    from common.collectives import (
        HostSpill, restore_any_host_spill, spill_to_host, spill_to_q_disk, spill_to_q_host,
    )
    from gw.v_q_g_flat import _measure_covariance_host_spill, _project_fixed_q_host_spill

    mesh = _mesh((2, 2))
    kgrid = (4, 1, 1)
    q_full_idx = np.array([0, 1, 2], dtype=np.int64)
    q_frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    policy = SimpleNamespace(kgrid=kgrid, trs_measured=True)
    sh = NamedSharding(mesh, P(None, "x", "y"))

    def _make_spill(arr_np, tag, *, readonly=False):
        dev = jax.device_put(arr_np, sh)
        if spill_kind == "qhost":
            sp = spill_to_q_host(dev, delete=True)
            if readonly:
                for slot in sp.q_shards:
                    if slot is not None:
                        for b in slot.values():
                            b.flags.writeable = False
            return sp
        if spill_kind == "qdisk":
            return spill_to_q_disk(
                dev, scratch_dir=str(tmp_path / f"v_{tag}"), tag=f"v_{tag}", delete=True,
            )
        if spill_kind == "generic_host_np":
            shards = []
            for s in dev.addressable_shards:
                arr_s = np.array(s.data, copy=True, order="C")
                if readonly:
                    arr_s.flags.writeable = False
                shards.append((s.device, arr_s))
            dev.delete()
            return HostSpill(tuple(int(x) for x in arr_np.shape), sh, shards)
        return spill_to_host(dev, delete=True)

    def _materialize(sp):
        arr = restore_any_host_spill(sp)
        out = np.asarray(jax.device_get(arr))
        arr.delete()
        return out

    rng = np.random.default_rng(30150)
    V_fin = _rand_c128(rng, (3, 4, 4))
    sp_fin = _make_spill(V_fin, "fin", readonly=True)
    try:
        sp_out, rem = _project_fixed_q_host_spill(policy, sp_fin, q_full_idx)
        assert sp_out is sp_fin
        expected_dev = float(np.max(2.0 * np.abs(V_fin[[0, 2]].imag)))
        expected_scale = float(np.max(np.abs(V_fin)))
        np.testing.assert_allclose(rem, expected_dev / expected_scale, rtol=1e-14, atol=1e-14)
        V_after = _materialize(sp_out)
        assert float(np.max(np.abs(V_after[[0, 2]].imag))) == 0.0
        np.testing.assert_array_equal(V_after[[0, 2]].real, V_fin[[0, 2]].real)
        np.testing.assert_array_equal(V_after[1], V_fin[1])
    finally:
        if hasattr(sp_fin, "close"):
            sp_fin.close()

    V_nan_nf = V_fin.copy()
    V_nan_nf[1, 2, 3] = np.nan + 0.0j
    sp_nan_nf = _make_spill(V_nan_nf, "nan_nf")
    try:
        _, rem_nf = _project_fixed_q_host_spill(policy, sp_nan_nf, q_full_idx)
        assert math.isnan(rem_nf), f"{spill_kind}: NaN in non-fixed row swallowed in projector!"
    finally:
        if hasattr(sp_nan_nf, "close"):
            sp_nan_nf.close()

    V_nan_f = V_fin.copy()
    V_nan_f[2, 1, 1] = 1.0 + 1j * np.nan
    sp_nan_f = _make_spill(V_nan_f, "nan_f")
    try:
        _, rem_f = _project_fixed_q_host_spill(policy, sp_nan_f, q_full_idx)
        assert math.isnan(rem_f), f"{spill_kind}: NaN in fixed row swallowed in projector!"
    finally:
        if hasattr(sp_nan_f, "close"):
            sp_nan_f.close()

    cov_policy = SimpleNamespace(
        kgrid=kgrid,
        measure_covariance=lambda *_a, **_kw: {
            "max_abs": 1e-3, "worst_sym": 0, "n_ops_sampled": 1, "n_ops_available": 1,
        },
    )
    sp_cov_nan = _make_spill(V_nan_nf, "cov_nan")
    try:
        rep = _measure_covariance_host_spill(
            cov_policy, sp_cov_nan,
            q_irr_frac=q_frac, q_irr_full_idx=q_full_idx,
            sym_mats_k=None, sym_perm=None, L_table=None,
        )
        assert math.isnan(rep["scale"]), f"{spill_kind}: NaN scale swallowed in _measure_covariance_host_spill"
        assert math.isnan(rep["max_rel"]), f"{spill_kind}: NaN max_rel swallowed when scale is NaN"
    finally:
        if hasattr(sp_cov_nan, "close"):
            sp_cov_nan.close()

    cov_policy_nan_res = SimpleNamespace(
        kgrid=kgrid,
        measure_covariance=lambda *_a, **_kw: {
            "max_abs": float("nan"), "worst_sym": 2, "n_ops_sampled": 1, "n_ops_available": 1,
        },
    )
    sp_cov_fin = _make_spill(V_fin, "cov_fin")
    try:
        rep2 = _measure_covariance_host_spill(
            cov_policy_nan_res, sp_cov_fin,
            q_irr_frac=q_frac, q_irr_full_idx=q_full_idx,
            sym_mats_k=None, sym_perm=None, L_table=None,
        )
        assert math.isnan(rep2["max_abs"]) and math.isnan(rep2["max_rel"])
    finally:
        if hasattr(sp_cov_fin, "close"):
            sp_cov_fin.close()


# =============================================================================
# P1-6: Sub-window band_offset guard in _fit_mubatch / fit_zeta_to_h5
# =============================================================================


def test_p1_6_fit_mubatch_refuses_b_lo_below_meta_b_id_0():
    """``_fit_mubatch`` refuses ``band_range_full`` starting below ``meta.b_id_0``."""
    from gw import isdf_fitting

    mesh = _mesh((1, 1))
    meta = SimpleNamespace(
        fft_grid=(4, 4, 4), kgrid=(1, 1, 1), nspinor=1, nk_tot=1, n_rmu=2, n_rmu_padded=2,
        b_id_0=4, b_id_4=8, b_id_4_user=8,
    )
    wfn = SimpleNamespace(
        ngkmax=4, nkpts=1, nbands=8, nspinor=1,
        kvecs=lambda k="full_bz": np.zeros((1, 3), dtype=np.float64),
    )
    ch0 = SimpleNamespace(vertex=0, factor=None, solver_kind="rank_truncate", pending_file=None)
    with pytest.raises(ValueError, match="starts before parent face band origin"):
        isdf_fitting._fit_mubatch(
            wfn=wfn, meta=meta, centroid_indices=np.zeros((2, 3), np.int32),
            mesh_xy=mesh,
            plan=SimpleNamespace(source="resident", g_tile=4, b=2, r_sub=1, min_c=1, n_planes=4),
            parent_psi=SimpleNamespace(
                psi_G=jax.device_put(np.zeros((1, 4, 1, 4), np.complex128),
                                     NamedSharding(mesh, P(None, None, None, ("x", "y")))),
                host_tiles=None, host_tile=None, band_range=(2, 6),
                global_shape=lambda _m: (1, 4, 1, 4),
                sphere_index=jnp.zeros((1, 4), jnp.int32),
                sidx=jnp.zeros((1, 4), jnp.int32), kvecs=jnp.zeros((1, 3)),
            ),
            band_range_full=(2, 6),  # b_lo=2 < meta.b_id_0=4!
            bispinor=False, bispinor_lift=None,
            k_unfold_plan=SimpleNamespace(
                n_parent=1, parent_k_idx=np.array([0], np.int32),
                k_parent_frac=np.zeros((1, 3), dtype=np.float64),
                lattice=(4, 4, 4),
                sym=SimpleNamespace(parent_k_domain="ibz"),
            ),
            weight_l_face=jnp.ones((4,)), weight_r_face=jnp.ones((4,)),
            channels=[ch0], vertex_terms=(),
            distrib_la_batched_route=None, n_rmu_solve=2,
            q_irr_full_idx=np.array([0], np.int32), q_neg_idx=np.array([0], np.int32),
            q_frac=np.zeros((1, 3)), sphere_idx=np.zeros((1, 4), np.int32),
            ngk_per_q=np.array([4], np.int32), mu_basis=None,
            gvec_components=np.zeros((1, 4, 3), np.int32),
            scratch_dir="/tmp", print_fn=lambda *_a: None,
            psi_nmu_parent=jnp.zeros((1, 4, 1, 2), jnp.complex128),
        )


# =============================================================================
# P1-7: should_stage_charge_cct_host includes ctx1_pending and psi_g_dev_bytes
# =============================================================================


def test_p1_7_should_stage_charge_cct_host_includes_ctx1_pending_and_psi_g_dev():
    """``should_stage_charge_cct_host`` accounts for ``psi_g_dev_bytes`` and ``ctx1_pending_bytes``."""
    from gw.isdf_fitting import should_stage_charge_cct_host

    fake_gpu = SimpleNamespace(platform="gpu", device_kind="NVIDIA A100")
    fake_mesh = SimpleNamespace(shape={"x": 2, "y": 2}, local_devices=(fake_gpu,))
    plan = SimpleNamespace(budget_bytes=45 * 2**20, b_host_staged=False)
    base_kw = dict(
        mesh_xy=fake_mesh, n_q_disk=4, n_rmu_padded=1024,
        faces_bytes=10 * 2**20, mubatch_plan=plan,
    )
    assert should_stage_charge_cct_host(
        **base_kw, psi_g_dev_bytes=0.0, ctx1_pending_bytes=0.0,
    ) is False
    assert should_stage_charge_cct_host(
        **base_kw, psi_g_dev_bytes=10 * 2**20, ctx1_pending_bytes=0.0,
    ) is True
    assert should_stage_charge_cct_host(
        **base_kw, psi_g_dev_bytes=0.0, ctx1_pending_bytes=10 * 2**20,
    ) is True


# =============================================================================
# P2-1, P2-3, P2-5 & Slop consolidation
# =============================================================================


def test_p2_1_slop_dedup_consume_rows_and_sym_tail_early_out():
    """Verify P2-1 & slop fixes in ``gw.isdf_fitting``:
    1) ``_log_split_timing`` helper deduplicates split_kernels debug blocks.
    2) ``consume_rows=rows_uniq`` is used in ``_fit_mubatch`` and ``_Tier3ChannelRunner.run_pass``.
    3) ``_on_g_chunk_sym`` has trailing-band early-out ``if state["blk_idx"] >= len(sym_blocks):``.
    """
    from gw import isdf_fitting

    src_fit = inspect.getsource(isdf_fitting._fit_mubatch)
    assert "def _log_split_timing(" in src_fit
    assert src_fit.count("_log_split_timing(") >= 3  # 1 def + 2 calls
    assert "rows_uniq" in src_fit and "consume_rows=rows_uniq" in src_fit
    src_t3 = inspect.getsource(isdf_fitting._Tier3ChannelRunner.run_pass)
    assert "rows_uniq" in src_t3 and "consume_rows=rows_uniq" in src_t3
    src_stream = inspect.getsource(isdf_fitting.stream_parent_psi_and_zstores)
    assert 'if state["blk_idx"] >= len(sym_blocks):' in src_stream


def test_p2_3_contract_v_group_face_divides_prefetch_budget_by_n_zetas(
    tmp_path, monkeypatch,
):
    """``_contract_v_group_face`` divides host prefetch budget by ``len(zetas)``."""
    from common import gpu_utils
    from isdf import zeta_mubatch as zm
    from runtime.padding import padded_axis

    mesh = _mesh((2, 2))
    P_ = int(mesh.size)
    rng = np.random.default_rng(30230)
    Q_val, mu, ng, g_tile = 2, 8, 8, 4
    n_ch = 3
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _s: 1 << 30)
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda frac: 9.0e9 * frac)

    seen_budgets = []
    zetas = []
    stores = []
    for ch_i in range(n_ch):
        st = zm.ZStore(
            mesh=mesh, q_axis=padded_axis(Q_val, P_, name="q"), mu_pad=mu,
            g_axis=padded_axis(ng, g_tile, name="g"), b=mu,
            placement="disk", scratch_path=str(tmp_path / f"z_grp_{ch_i}"),
            n_batch=1,
        )
        st.write_batch(
            0, jax.device_put(_rand_c128(rng, (Q_val, mu, ng)), NamedSharding(mesh, P(None, ("x", "y"), None))),
            consume_rows=True,
        )
        st.sync()
        orig_sess = st.read_prefetch_session

        def _spy_sess(*a, _orig=orig_sess, **kw):
            seen_budgets.append(kw.get("host_avail_bytes"))
            return _orig(*a, **kw)

        st.read_prefetch_session = _spy_sess
        stores.append(st)
        zetas.append(zm.ZetaG(
            store=st, mesh=mesh,
            L_q=jax.device_put(_rand_c128(rng, (Q_val, mu, mu)), face_sh),
            lu_piv=None, solver_kind="rank_truncate", batched_route="auto",
            n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
            ngk_per_q=np.full(Q_val, ng, dtype=np.int32),
            gvec_components=np.zeros((Q_val, 3, ng), dtype=np.int32),
            path="unused.h5",
        ))
    try:
        pairs = [(0, 0), (1, 1), (2, 2)]
        weights = rng.uniform(0.5, 1.5, (len(pairs), Q_val, ng)).astype(np.complex128)
        keep = np.zeros((Q_val, 1), dtype=np.int32)
        outs = zm.contract_v_group(zetas, pairs, weights, keep=keep)
        assert len(outs) == len(pairs)
        assert len(seen_budgets) == n_ch
        expected_cap = (9.0e9 * 0.9) / float(n_ch)
        for b_avail in seen_budgets:
            assert b_avail is not None and abs(b_avail - expected_cap) < 1.0
    finally:
        for st in stores:
            st.close()


def test_p2_5_gslot_face_kernel_no_cache_fragmentation_and_no_host_tiles_with_on_g_chunk():
    """Verify P2-5:
    1) ``_gslot_face_kernel`` normalizes 4-tuples & legacy 5-tuples (discarding dead ``mu_t``)
       so varying ``mu_t`` / ``mu_tile_bytes`` produces ZERO ``@lru_cache`` fragmentation.
    2) ``load_parent_psi_G(..., placement='host', on_g_chunk=cb)`` does NOT allocate
       unused zero-filled ``host_tiles``.
    """
    from common import psi_G_store as pgs

    mesh = _mesh((2, 2))
    pgs._gslot_face_kernel.cache_clear()
    k1 = pgs._gslot_face_kernel(mesh, (4, 4, 4), 2, 4, 1, 8, ((8, 1, 1, (4, 4, 4)),))
    k2 = pgs._gslot_face_kernel(mesh, (4, 4, 4), 2, 4, 1, 8, ((8, 4, 1, 1, (4, 4, 4)),))
    k3 = pgs._gslot_face_kernel(mesh, (4, 4, 4), 2, 4, 1, 8, ((8, 8, 1, 1, (4, 4, 4)),))
    assert k1 is k2 is k3
    info = pgs._gslot_face_kernel.cache_info()
    assert info.misses == 1 and info.hits == 2, f"expected 1 miss + 2 hits, got {info}"

    nk, nb, ns, ng = 2, 4, 1, 8
    psi_np = np.ones((nk, nb, ns, ng), dtype=np.complex128)
    sidx = np.tile(np.arange(ng, dtype=np.int32), (nk, 1))
    kvecs = np.zeros((nk, 3), dtype=np.float64)

    class _MiniLoader:
        nkpts, nbands, nspinor, ngkmax = nk, nb, ns, ng

        def box_index(self, k="ibz"):
            return sidx

        def kvecs(self, k="ibz"):
            return kvecs

        def load(self, bands, *, k="ibz", sharding=None, bispinor=False, bispinor_lift=None):
            b0, b1 = bands
            return jax.device_put(psi_np[:, b0:b1], NamedSharding(mesh, sharding))

    seen_chunks = []

    def _on_g(lo, wc, g_box):
        seen_chunks.append((lo, wc, tuple(g_box[0].shape)))
        g_box[0].delete()

    meta = SimpleNamespace(fft_grid=(4, 4, 4), nspinor=ns, nk_tot=nk, b_id_4_user=nb)
    res = pgs.load_parent_psi_G(
        wfn=_MiniLoader(), mesh_xy=mesh, meta=meta,
        band_range=(0, nb), band_chunk=4,
        placement="host", on_g_chunk=_on_g,
        show_progress=False, print_fn=lambda *_a: None,
    )
    assert len(seen_chunks) == 1
    assert res.host_tiles is None and res.host_tile is None
    assert res.conjugated is False
