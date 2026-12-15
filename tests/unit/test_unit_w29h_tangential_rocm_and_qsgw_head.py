"""Wave 29H H4 unit tests: tangential/tail/rSVD ROCm eigh stability & qsgw_head fixes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"requires >= 4 devices for 2x2 mesh (found {len(devs)})")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _put(arr, mesh: Mesh, spec: P):
    return jax.device_put(jnp.asarray(arr), NamedSharding(mesh, spec))


# ---------------------------------------------------------------------------
# 1. _rsvd_face_kernel rank-(0,0) broadcast & finite eigenvector guards
# ---------------------------------------------------------------------------


def test_rsvd_face_kernel_r0_broadcast_prevents_multirank_phase_tearing():
    """Rank-(0,0) broadcast eliminates multi-rank eigenvector phase tearing in _rsvd_face_kernel."""
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh_2x2()
    n, ell = 16, 8
    rng = np.random.default_rng(20261214)

    # Construct rank-deficient (rank = 4 < ell = 8) matrices with an exact 2-fold
    # degenerate singular value so independent rank-local eigh would tear phases.
    q1, _ = np.linalg.qr(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))
    sv_ref = np.array([5.0, 2.5, 2.5, 0.8], dtype=np.float64)
    w0 = (q1 * sv_ref[None, :]) @ q2.conj().T
    q3, _ = np.linalg.qr(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))
    w1 = (q3 * np.array([4.0, 1.5, 1.5, 0.4])[None, :]) @ q2.conj().T
    w_host = np.stack([w0, w1], axis=0).astype(np.complex128)
    w_face = _put(w_host, mesh, P(None, "x", "y"))

    real_eigh = distrib_la.checked_local_eigh

    def _phase_torn_eigh(a):
        w_val, v_val = real_eigh(a)
        # Inject a distinct per-rank unitary phase twist inside shard_map;
        # without rank-(0,0) broadcast before _tile_small, stitched V is non-unitary.
        ix = jax.lax.axis_index("x").astype(jnp.float64)
        iy = jax.lax.axis_index("y").astype(jnp.float64)
        phase = jnp.exp(1j * (0.73 * ix + 1.19 * iy))
        return w_val, v_val * phase

    td._rsvd_face_kernel.cache_clear()
    try:
        with patch.object(distrib_la, "checked_local_eigh", side_effect=_phase_torn_eigh):
            s_dev, v_dev = td._rsvd_face_kernel(mesh, n, ell)(w_face)
    finally:
        td._rsvd_face_kernel.cache_clear()

    s_out = np.asarray(jax.device_get(s_dev))
    v_out = np.asarray(jax.device_get(v_dev))
    assert np.all(np.isfinite(s_out))
    assert np.all(np.isfinite(v_out))
    for i in range(2):
        ref_s = np.linalg.svd(w_host[i], compute_uv=False)
        np.testing.assert_allclose(s_out[i, :4], ref_s[:4], rtol=1e-12, atol=1e-12)
        # Active 4 right singular vectors must be orthonormal (no phase tearing!)
        v_act = v_out[i, :, :4]
        np.testing.assert_allclose(v_act.conj().T @ v_act, np.eye(4), atol=1e-12)
        # And satisfy W^H W V = V diag(s^2)
        gram_v = w_host[i].conj().T @ (w_host[i] @ v_act)
        np.testing.assert_allclose(gram_v, v_act * (s_out[i, :4] ** 2)[None, :], atol=1e-11)

    # Silent NaN eigenvector failure (finite w, NaN v) MUST poison s with NaN.
    def _nan_vec_eigh(a):
        w_val, v_val = real_eigh(a)
        return w_val, jnp.full_like(v_val, jnp.nan)

    td._rsvd_face_kernel.cache_clear()
    try:
        with patch.object(distrib_la, "checked_local_eigh", side_effect=_nan_vec_eigh):
            s_bad, _ = td._rsvd_face_kernel(mesh, n, ell)(w_face)
    finally:
        td._rsvd_face_kernel.cache_clear()
    assert np.all(np.isnan(np.asarray(jax.device_get(s_bad))))


def test_rsvd_batch_and_leading_dense_poison_on_nonfinite_eigenvectors():
    """_rsvd_batch_kernel_impl & _leading_dense_batch_kernel poison s/lam on NaN eigenvectors."""
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh_2x2()
    n, ell = 12, 6
    rng = np.random.default_rng(109)
    # Rank-deficient (rank = 3 < ell = 6) stack across 4 ranks, 3 live + 1 synthetic slot.
    mats = []
    for k in range(4):
        u, _ = np.linalg.qr(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
        v, _ = np.linalg.qr(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
        sv = np.array([3.0 + k, 1.2, 0.4])
        mats.append((u * sv[None, :]) @ v.conj().T)
    w_host = np.stack(mats, axis=0).astype(np.complex128)
    w_batch = _put(w_host, mesh, P(("x", "y"), None, None))
    n_real = _put(np.int32(3), mesh, P())

    # 1. Healthy rank-deficient batch solve matches exact SVD < 1e-12.
    td._rsvd_batch_kernel_impl.cache_clear()
    s_dev, v_dev = td._rsvd_batch_kernel_impl(mesh, n, ell)(w_batch, n_real)
    s_out = np.asarray(jax.device_get(s_dev))
    v_out = np.asarray(jax.device_get(v_dev))
    assert np.all(np.isfinite(s_out)) and np.all(np.isfinite(v_out))
    for i in range(3):
        ref_s = np.linalg.svd(w_host[i], compute_uv=False)
        np.testing.assert_allclose(s_out[i, :3], ref_s[:3], rtol=1e-12, atol=1e-12)

    # 2. Silent NaN eigenvectors in checked_local_eigh poison live rows of s_all.
    real_eigh = distrib_la.checked_local_eigh

    def _nan_vec(a):
        w_val, v_val = real_eigh(a)
        return w_val, jnp.full_like(v_val, jnp.nan)

    td._rsvd_batch_kernel_impl.cache_clear()
    try:
        with patch.object(distrib_la, "checked_local_eigh", side_effect=_nan_vec):
            s_bad, _ = td._rsvd_batch_kernel_impl(mesh, n, ell)(w_batch, n_real)
    finally:
        td._rsvd_batch_kernel_impl.cache_clear()
    s_bad_h = np.asarray(jax.device_get(s_bad))
    assert np.all(np.isnan(s_bad_h[:3]))
    assert np.all(s_bad_h[3] == 0.0)

    # 3. _leading_dense_batch_kernel poisons lam_all when native_eigh returns NaN vectors.
    h_mats = 0.5 * (w_host + np.conj(np.swapaxes(w_host, -1, -2)))
    h_batch = _put(h_mats, mesh, P(("x", "y"), None, None))
    herm_sign = _put(np.float64(0.0), mesh, P())

    def _bad_native(a):
        w_val, v_val = real_eigh(a)
        return w_val, jnp.full_like(v_val, jnp.nan)

    td._leading_dense_batch_kernel.cache_clear()
    try:
        lam_bad, _ = td._leading_dense_batch_kernel(mesh, n, _bad_native, "complex128")(
            h_batch, n_real, herm_sign
        )
    finally:
        td._leading_dense_batch_kernel.cache_clear()
    lam_bad_h = np.asarray(jax.device_get(lam_bad))
    assert np.all(np.isnan(lam_bad_h[:3]))
    assert np.all(lam_bad_h[3] == 0.0)


# ---------------------------------------------------------------------------
# 2. Ordered tangential distinct sentinels, ritz_eigh_finite, sectors & incident
# ---------------------------------------------------------------------------


def _synthetic_ordered_pencil(rng, *, n_out=4, n_poles_pos=2, n_poles_neg=2, n_pad_pairs=2):
    """Build an exact broken-TRS ordered pencil with both +mu and -mu poles + padded columns."""
    from gw.tangential_pencil import assemble_ordered_tangential_pencil
    from gw.tangential_reduction import _local_matmul

    # Positive poles omega_p > 0 and negative poles omega_n < 0 in signed resolvent
    # W(z) = sum c_j c_j^H / (z * mu_j - 1) where mu_j = +1/omega_p or -1/|omega_n|.
    mus = np.array([1.0 / 0.6, 1.0 / 1.4, -1.0 / 0.9, -1.0 / 2.1])[: n_poles_pos + n_poles_neg]
    c_true = rng.standard_normal((n_out, len(mus))) + 1j * rng.standard_normal((n_out, len(mus)))

    def eval_w(z):
        # W(z) = sum_j c_j c_j^H / (z * mu_j - 1)
        denom = z * mus - 1.0
        return (c_true / denom[None, :]) @ c_true.conj().T

    def eval_dw(z):
        denom = z * mus - 1.0
        return (-c_true * (mus / (denom ** 2))[None, :]) @ c_true.conj().T

    nodes_pos = np.array([0.3j, 0.8j, 1.5j], dtype=np.complex128)
    n_live = len(nodes_pos)
    half = n_live + n_pad_pairs
    points_half = np.concatenate([nodes_pos, np.full(n_pad_pairs, 1.0j, dtype=np.complex128)])
    points = np.concatenate([points_half, -points_half])[None, :]  # (1, 2*half)
    active_half = np.array([True] * n_live + [False] * n_pad_pairs)
    active = np.concatenate([active_half, active_half])[None, :]

    q_half = rng.standard_normal((n_out, half)) + 1j * rng.standard_normal((n_out, half))
    q_half[:, n_live:] = 0.0
    q_full = np.concatenate([q_half, q_half], axis=1)[None, :, :]
    o_cols = []
    d_cols = []
    for k in range(2 * half):
        zk = points[0, k]
        qk = q_full[0, :, k]
        o_cols.append(eval_w(zk) @ qk if active[0, k] else np.zeros(n_out, dtype=np.complex128))
        d_cols.append(eval_dw(zk) @ qk if active[0, k] else np.zeros(n_out, dtype=np.complex128))
    o_full = np.stack(o_cols, axis=1)[None, :, :]
    d_full = np.stack(d_cols, axis=1)[None, :, :]

    pencil = assemble_ordered_tangential_pencil(
        [(jnp.asarray(points), jnp.asarray(q_full), jnp.asarray(o_full), jnp.asarray(d_full))],
        None,
        matmul=_local_matmul,
    )
    return pencil, jnp.asarray(active), mus, c_true


def test_ordered_tangential_distinct_sentinels_ritz_eigh_finite_and_parity():
    """Ordered reduction uses distinct negative sentinels on reduced, emits ritz_eigh_finite, and matches unpadded ref."""
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates
    from gw.tangential_reduction import (
        _local_eigh,
        _local_matmul,
        keep_stage,
        output_stage,
        paired_members,
        paired_stage,
        reduce_ordered_tangential_pencil,
    )

    rng = np.random.default_rng(77)
    pencil_pad, active_pad, mus, c_true = _synthetic_ordered_pencil(rng, n_pad_pairs=2)

    # 1. Inspect paired_stage: reduced must carry strictly distinct negative sentinels on ~keep_r.
    s1 = paired_members(pencil_pad, active_pad, gates=gates)
    gamma, u = _local_eigh(s1["h_vv"])
    s2 = keep_stage(s1, gamma, u, matmul=_local_matmul, gates=gates)
    assert bool(np.all(np.asarray(s2["hvv_eigh_finite"])))
    gamma_r, u_r = _local_eigh(s2["schur"])
    s3 = paired_stage(s2, gamma_r, u_r, matmul=_local_matmul, gates=gates)
    assert bool(np.all(np.asarray(s3["schur_eigh_finite"])))

    keep_r = np.asarray(s3["keep_r"][0])
    reduced = np.asarray(s3["reduced"][0])
    inert = np.flatnonzero(~keep_r)
    assert inert.size >= 2, "test pencil must have >= 2 inert columns to check sentinel distinctness"
    inert_diag = np.real(np.diag(reduced)[inert])
    assert np.all(inert_diag < -1.0)
    assert len(np.unique(np.round(inert_diag, 12))) == len(inert_diag), (
        f"inert sentinels on ordered reduced must be strictly distinct, got {inert_diag}"
    )

    # 2. Full ordered solve emits ritz_eigh_finite=True and reproduces BOTH +mu and -mu poles < 1e-12.
    (b, poles2, pos), (c, mu, ret), diag = reduce_ordered_tangential_pencil(
        pencil_pad, active_pad, eigh=_local_eigh, matmul=_local_matmul, gates=gates
    )
    assert "ritz_eigh_finite" in diag
    assert bool(np.all(np.asarray(diag["ritz_eigh_finite"])))
    assert int(np.asarray(diag["positive_count"])[0]) == 2
    assert int(np.asarray(diag["negative_count"])[0]) == 2
    mu_ret = np.sort(np.asarray(mu[0])[np.asarray(ret[0])])
    np.testing.assert_allclose(mu_ret, np.sort(mus), rtol=1e-11, atol=1e-11)

    # Reconstruct W(z_test) from signed (c, mu, ret) and compare to exact ground truth.
    z_test = 0.55 + 0.41j
    c_np = np.asarray(c[0])[:, np.asarray(ret[0])]
    mu_np = np.asarray(mu[0])[np.asarray(ret[0])]
    w_fit = (c_np / (z_test * mu_np - 1.0)[None, :]) @ c_np.conj().T
    w_ref = (c_true / (z_test * mus - 1.0)[None, :]) @ c_true.conj().T
    np.testing.assert_allclose(w_fit, w_ref, rtol=1e-11, atol=1e-11)

    # 3. Inside JIT (matching round_program/face_program), silent NaN eigenvectors in
    #    ANY of the 3 eighs MUST propagate to ritz_eigh_finite=False so Jacobi retry fires.
    for fail_idx in (0, 1, 2):
        def _run_failing(p_in, a_in, _target=fail_idx):
            call_no = {"k": 0}

            def _failing_eigh(a, cut=None):
                w_val, v_val = _local_eigh(a, cut=cut)
                idx = call_no["k"]
                call_no["k"] += 1
                if idx == _target:
                    return w_val, jnp.full_like(v_val, jnp.nan)
                return w_val, v_val

            return reduce_ordered_tangential_pencil(
                p_in, a_in, eigh=_failing_eigh, matmul=_local_matmul, gates=gates
            )

        _, _, diag_bad = jax.jit(_run_failing)(pencil_pad, active_pad)
        assert not bool(np.all(np.asarray(diag_bad["ritz_eigh_finite"]))), (
            f"ritz_eigh_finite failed to catch NaN eigenvectors on ordered eigh #{fail_idx}"
        )

    # 4. NaN solely on the negative-pole column of rotation (finite mu) MUST set ritz_eigh_finite=False.
    mu_ok, rot_ok = _local_eigh(s3["reduced"])
    neg_cols = np.flatnonzero(
        (np.arange(mu_ok.shape[-1]) >= mu_ok.shape[-1] - int(s3["count_r"][0]))
        & (np.asarray(mu_ok[0]) < 0.0)
    )
    assert neg_cols.size >= 1
    rot_nan_neg = rot_ok.at[0, 0, int(neg_cols[0])].set(jnp.nan)
    _, _, diag_neg = output_stage(s3, mu_ok, rot_nan_neg, matmul=_local_matmul, gates=gates)
    assert not bool(np.all(np.asarray(diag_neg["ritz_eigh_finite"])))


def test_tangential_sectors_ct_retry_logic_and_sector_gates_and_incident_bounds():
    """CT eigh_finite fires when metric eigh passed & Ritz eigh returned NaN vecs; _sector_gates & incident bounds guard finiteness."""
    import inspect
    from gw import tangential_incident as ti, tangential_sectors as ts
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates
    from gw.tangential_reduction import _local_eigh, _local_matmul

    # 1. Verify construct_cross_sector_round no longer guards Jacobi retry with `if not gated and`.
    src_ct = inspect.getsource(ts.construct_cross_sector_round)
    assert "not gated" not in src_ct
    assert "GATE tangential_sector_eigh_finite" in src_ct

    # 2. Construct a healthy CT joint pencil; inject finite values + NaN rotation on the 2nd eigh ONLY.
    rng = np.random.default_rng(42)
    side = 6
    a = rng.standard_normal((1, side, side)) + 1j * rng.standard_normal((1, side, side))
    metric = jnp.asarray(a @ np.conj(np.swapaxes(a, -1, -2)) + 0.5 * np.eye(side)[None])
    b = rng.standard_normal((1, side, side)) + 1j * rng.standard_normal((1, side, side))
    value = jnp.asarray(0.5 * (b + np.conj(np.swapaxes(b, -1, -2))))
    oc = jnp.asarray(rng.standard_normal((1, 4, side)) + 1j * rng.standard_normal((1, 4, side)))
    ot = jnp.asarray(rng.standard_normal((1, 4, side)) + 1j * rng.standard_normal((1, 4, side)))

    calls = {"n": 0}

    def _second_eigh_nan_vec(mat, cut=None):
        w_val, v_val = _local_eigh(mat, cut=cut)
        calls["n"] += 1
        if calls["n"] == 2:
            return w_val, jnp.full_like(v_val, jnp.nan)
        return w_val, v_val

    _, diag = ts.reduce_sector_pencil(
        (metric, value, oc, ot), eigh=_second_eigh_nan_vec, matmul=_local_matmul, gates=gates
    )
    # 1st eigh succeeded => gram_valid & retained_metric_positive are BOTH True,
    # yet eigh_finite MUST be False!
    assert bool(np.all(np.asarray(diag["gram_valid"])))
    assert bool(np.all(np.asarray(diag["retained_metric_positive"])))
    assert not bool(np.all(np.asarray(diag["eigh_finite"])))

    # 3. _sector_gates must refuse when ritz_eigh_finite is False or missing.
    good_red = dict(
        orientation_paired=np.array([True]),
        gram_diagonal_positive=np.array([True]),
        gram_valid=np.array([True]),
        retained_metric_positive=np.array([True]),
        gram_min_relative=np.array([0.1]),
        paired_min_relative=np.array([0.1]),
        infinite_weight_fraction=np.array([0.0]),
        ritz_eigh_finite=np.array([False]),
    )
    good_zero = dict(
        zero_policy=np.array([True]),
        dropped_factor_weight_fraction=np.array([0.0]),
        dropped_count=np.array([0]),
        retained_rank=np.array([2]),
        factor_weight=np.array([1.0]),
    )
    with pytest.raises(ValueError, match="GATE tangential_sector_ritz_eigh_finite"):
        ts._sector_gates((good_red, good_zero, {}, {}), "CC", [0], 1)

    # 4. tangential_incident.bounds uses distinct negative sentinels on ~active rows and checks finiteness.
    seen_mats = []

    def _spy_eigh(mat):
        seen_mats.append(np.asarray(mat))
        return _local_eigh(mat)

    n_inc, width_inc = 6, 4
    r_inc = rng.standard_normal((1, n_inc, n_inc)) + 1j * rng.standard_normal((1, n_inc, n_inc))
    g_inc = jnp.asarray(r_inc @ np.conj(np.swapaxes(r_inc, -1, -2)) + np.eye(n_inc)[None])
    h_inc = jnp.asarray(0.5 * g_inc + np.eye(n_inc)[None])
    tags = jnp.asarray(np.array([[1j, 1j, 2j, 2j, 3j, 3j]]))
    strengths = jnp.ones((1, n_inc), dtype=jnp.float64)
    live = jnp.ones((1, n_inc), dtype=bool)
    anchors = jnp.asarray(np.array([[True, True, False, False, False, False]]))  # 2 active of width 4

    _, _, valid_ok, fin_ok = ti.bounds(
        g_inc, h_inc, tags, strengths, live, anchors, width_inc, 1e-10, 1.0, _spy_eigh, return_finite=True
    )
    assert bool(valid_ok[0]) and bool(fin_ok[0])
    inert_diag_inc = np.real(np.diag(seen_mats[0][0])[2:])
    assert np.all(inert_diag_inc < -1.0)
    assert len(np.unique(np.round(inert_diag_inc, 12))) == 2

    def _nan_inc_eigh(mat):
        w_val, v_val = _local_eigh(mat)
        return w_val, jnp.full_like(v_val, jnp.nan)

    _, _, valid_bad, fin_bad = ti.bounds(
        g_inc, h_inc, tags, strengths, live, anchors, width_inc, 1e-10, 1.0, _nan_inc_eigh, return_finite=True
    )
    assert not bool(valid_bad[0]) and not bool(fin_bad[0])


# ---------------------------------------------------------------------------
# 3. Optical balanced tail & ordered optical tail distinct sentinels + parity
# ---------------------------------------------------------------------------


def test_optical_tail_and_ordered_tail_distinct_sentinels_parity_and_nan_rejection():
    """tangential_tail & tangential_ordered_tail stamp distinct sentinels, match unpadded ref < 1e-12, and catch NaN vecs."""
    from gw import tangential_ordered_tail as tot, tangential_tail as tt
    from gw.tangential_reduction import _local_eigh, _local_matmul

    rng = np.random.default_rng(314)
    # 1. tangential_tail: far=8 with high=5 (3 inert slots), kept=5 with requested=3 (2 inert slots).
    n_mu, n_poles = 6, 8
    omegas = np.array([0.4, 0.7, 1.2, 1.8, 2.5, 3.3, 4.5, 6.0])
    poles2 = jnp.asarray((omegas ** 2)[None, :])
    factor = jnp.asarray((rng.standard_normal((1, n_mu, n_poles)) + 1j * rng.standard_normal((1, n_mu, n_poles))))
    active = jnp.ones((1, n_poles), dtype=bool)
    counts = jnp.asarray([[2, 5, 3]], dtype=jnp.int64)  # low=2, high=5, requested=3
    transfer = jnp.asarray(0.5, dtype=jnp.float64)

    seen_gram, seen_proj = [], []

    def _spy0(m):
        seen_gram.append(np.asarray(m))
        return _local_eigh(m)

    def _spy1(m):
        seen_proj.append(np.asarray(m))
        return _local_eigh(m)

    b_pad, w_pad, live_pad, bound_pad = tt.balanced_tail(
        factor, poles2, active, counts, transfer,
        far=8, kept=5, matmul=_local_matmul, eigens=(_spy0, _spy1),
    )
    # Reference with zero padding (far=5, kept=3).
    b_ref, w_ref, live_ref, bound_ref = tt.balanced_tail(
        factor, poles2, active, counts, transfer,
        far=5, kept=3, matmul=_local_matmul, eigens=(_local_eigh, _local_eigh),
    )
    # Distinct sentinels on ~valid (3 inert) and ~on (2 inert).
    g_inert = np.real(np.diag(seen_gram[0][0])[5:])
    assert len(np.unique(np.round(g_inert, 12))) == 3 and np.all(g_inert < 0.0)
    p_inert = np.real(np.diag(seen_proj[0][0])[3:])
    assert len(np.unique(np.round(p_inert, 12))) == 2 and np.all(p_inert > 0.0)

    # Exact parity < 1e-12 against unpadded reference!
    np.testing.assert_allclose(np.asarray(w_pad), np.asarray(w_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(bound_pad), np.asarray(bound_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(live_pad), np.asarray(live_ref))
    # Reconstruct W(z) from factors (invariant under eigenvector phase).
    z0 = 0.2j
    m_pad = np.asarray(b_pad[0])[:, np.asarray(live_pad[0])]
    m_ref = np.asarray(b_ref[0])[:, np.asarray(live_ref[0])]
    p_np = np.asarray(w_pad[0])[np.asarray(live_pad[0])]
    w_z_pad = (m_pad / (z0 ** 2 - p_np)[None, :]) @ m_pad.conj().T
    w_z_ref = (m_ref / (z0 ** 2 - p_np)[None, :]) @ m_ref.conj().T
    np.testing.assert_allclose(w_z_pad, w_z_ref, rtol=1e-12, atol=1e-12)

    # NaN eigenvectors in eigens[0] or eigens[1] poison bound to NaN, and _trace_rank returns -1.
    def _nan_vec(m):
        wv, vv = _local_eigh(m)
        return wv, jnp.full_like(vv, jnp.nan)

    _, _, _, bound_nan0 = tt.balanced_tail(
        factor, poles2, active, counts, transfer,
        far=8, kept=5, matmul=_local_matmul, eigens=(_nan_vec, _local_eigh),
    )
    _, _, _, bound_nan1 = tt.balanced_tail(
        factor, poles2, active, counts, transfer,
        far=8, kept=5, matmul=_local_matmul, eigens=(_local_eigh, _nan_vec),
    )
    assert np.isnan(np.asarray(bound_nan0)[0])
    assert np.isnan(np.asarray(bound_nan1)[0])
    tr_bad = tt._trace_rank(
        factor, poles2, counts, transfer,
        trace_fraction=1e-3, far=8, matmul=_local_matmul, eigen=_nan_vec,
        matrix_sharding=None, multiplet_tol=1e-6,
    )
    assert int(np.asarray(tr_bad)[0]) == -1

    # 2. tangential_ordered_tail: _pad_nulls & _ritz distinct sentinels and ok flags.
    g_raw = jnp.asarray(np.eye(6, dtype=np.complex128)[None])
    live_mask = jnp.array([True, True, True, False, False, False])
    g_padded = np.asarray(tot._pad_nulls(g_raw, live_mask)[0])
    inert_ord = np.real(np.diag(g_padded)[3:])
    assert np.all(inert_ord < 0.0)
    assert len(np.unique(np.round(inert_ord, 12))) == 3

    indices = jnp.minimum(2 + jnp.arange(8), n_poles - 1)
    t_all = jnp.sqrt(poles2[0])
    a_o, raw_o, t_o, opt_v, v_o, opt_ok = tot._optical_metric(
        factor, t_all, indices, 5, transfer, matmul=_local_matmul, eigh=_local_eigh, face=None
    )
    assert bool(opt_ok)
    _, _, _, _, _, opt_bad = tot._optical_metric(
        factor, t_all, indices, 5, transfer, matmul=_local_matmul, eigh=_nan_vec, face=None
    )
    assert not bool(opt_bad)

    limits = jnp.array([0.5, 3.0, 3.0, 0.05])
    ci = jnp.clip(8 - 1 - 2 - jnp.arange(6), 0, 7)
    comp_o, ext_v, ev_o, ext_ok = tot._exterior_metric(
        raw_o, t_o, v_o, ci, 3, limits, matmul=_local_matmul, eigh=_local_eigh, face=None
    )
    assert bool(ext_ok)
    _, _, _, ext_bad = tot._exterior_metric(
        raw_o, t_o, v_o, ci, 3, limits, matmul=_local_matmul, eigh=_nan_vec, face=None
    )
    assert not bool(ext_bad)

    seen_ord_ritz = []

    def _spy_ord_ritz(m):
        seen_ord_ritz.append(np.asarray(m))
        return _local_eigh(m)

    oi = jnp.maximum(0, 7 - jnp.arange(6))
    ei = jnp.clip(5 - (jnp.arange(6) - 2), 0, 5)
    _, _, ritz_ok = tot._ritz(
        a_o, t_o, v_o, comp_o, ev_o, oi, ei, 2, 1,
        matmul=_local_matmul, eigh=_spy_ord_ritz, face=None,
    )
    assert bool(ritz_ok)
    ritz_inert = np.real(np.diag(seen_ord_ritz[0][0])[3:])
    assert np.all(ritz_inert > 0.0)
    assert len(np.unique(np.round(ritz_inert, 12))) == 3

    _, _, ritz_bad = tot._ritz(
        a_o, t_o, v_o, comp_o, ev_o, oi, ei, 2, 1,
        matmul=_local_matmul, eigh=_nan_vec, face=None,
    )
    assert not bool(ritz_bad)


# ---------------------------------------------------------------------------
# 4. isdf/cplus.py, response_bank.py, response_pencil.py, tangential_head_scalar.py
# ---------------------------------------------------------------------------


def test_isdf_cplus_response_bank_pencil_and_head_scalar_finite_guards():
    """GATE isdf_cplus_finite, response_bank finite recon, _checked_eigh_2d & _one_parent_eigh."""
    from gw import response_bank as rb, response_pencil as rp, tangential_head_scalar as ths
    from isdf import cplus

    rng = np.random.default_rng(2026)
    mesh = _mesh_2x2()

    # 1. isdf.cplus.factor deflates zero-padded rows and checks finiteness; report refuses NaN V.
    n_log, n_pad = 6, 8
    a = rng.standard_normal((2, n_log, n_log)) + 1j * rng.standard_normal((2, n_log, n_log))
    c_log = a @ np.conj(np.swapaxes(a, -1, -2)) + 0.2 * np.eye(n_log)[None]
    c_pad = np.zeros((2, n_pad, n_pad), dtype=np.complex128)
    c_pad[:, :n_log, :n_log] = c_log
    B_ok, figs_ok = cplus.factor(jnp.asarray(c_pad), rcond=1e-8, rank_log=True, n_log=n_log)
    assert bool(np.all(np.asarray(figs_ok["finite"])))
    cplus.report(figs_ok, rcond=1e-8, n_log=n_log, where="test_ok")
    B_np = np.asarray(B_ok)
    for q in range(2):
        # B B^H == C^+ on the live logical block.
        np.testing.assert_allclose(
            B_np[q, :n_log] @ B_np[q, :n_log].conj().T @ c_log[q],
            np.eye(n_log),
            atol=1e-11,
        )

    lam_ok, v_ok = np.linalg.eigh(c_pad)
    v_nan = v_ok.copy()
    v_nan[1, 0, -1] = np.nan
    _, figs_bad = cplus.factor_from_eigh(
        jnp.asarray(lam_ok), jnp.asarray(v_nan), rcond=1e-8, rank_log=True
    )
    assert not bool(np.all(np.asarray(figs_bad["finite"])))
    with pytest.raises(ValueError, match="GATE isdf_cplus_finite"):
        cplus.report(figs_bad, rcond=1e-8, n_log=n_log, where="test_nan_v")

    # 2. response_bank._coulomb_recon_1q_program returns finite flags and catches NaN vectors.
    n_p = 8
    m_spd = rng.standard_normal((1, n_p, n_p)) + 1j * rng.standard_normal((1, n_p, n_p))
    v_spd = m_spd @ np.conj(np.swapaxes(m_spd, -1, -2)) + 0.5 * np.eye(n_p)[None]
    lam_c, vec_c = np.linalg.eigh(v_spd)
    vec_face = _put(vec_c, mesh, P(None, "x", "y"))
    lam_rep = _put(lam_c, mesh, P())

    recon_s = rb._coulomb_recon_1q_program(mesh, n_p, n_p, power="sqrt", donate_vectors=False)
    recon_i = rb._coulomb_recon_1q_program(mesh, n_p, n_p, power="inv_sqrt", donate_vectors=False)
    h_1q, neg_q, rank_q, fin_h = recon_s(vec_face, lam_rep)
    hi_1q, fin_hi = recon_i(vec_face, lam_rep)
    assert bool(jax.device_get(fin_h)) and bool(jax.device_get(fin_hi))
    assert not bool(jax.device_get(neg_q))
    assert int(np.asarray(jax.device_get(rank_q)).reshape(-1)[0]) == n_p
    h_np = np.asarray(jax.device_get(h_1q))[0]
    hi_np = np.asarray(jax.device_get(hi_1q))[0]
    np.testing.assert_allclose(h_np @ h_np, v_spd[0], atol=1e-11)
    np.testing.assert_allclose(h_np @ hi_np, np.eye(n_p), atol=1e-11)

    vec_nan_face = _put(np.where(np.arange(n_p)[None, :, None] == 0, np.nan, vec_c), mesh, P(None, "x", "y"))
    _, _, _, fin_h_bad = recon_s(vec_nan_face, lam_rep)
    _, fin_hi_bad = recon_i(vec_nan_face, lam_rep)
    assert not bool(jax.device_get(fin_h_bad))
    assert not bool(jax.device_get(fin_hi_bad))

    # 3. _build_local_coulomb_cached on 2x2 mesh handles zero-padded + synthetic slots cleanly.
    v_stack = np.zeros((3, n_p, n_p), dtype=np.complex128)
    for q in range(3):
        a_q = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
        v_stack[q, :6, :6] = a_q @ a_q.conj().T + 0.3 * np.eye(6)
    v_face = _put(v_stack, mesh, P(None, "x", "y"))
    prog = rb._build_local_coulomb_cached(mesh, n_p, 6, "local")
    (h_loc, hi_loc, neg_g, ranks_g), fail_g = prog._local(v_face)
    assert not bool(jax.device_get(fail_g))
    assert not bool(jax.device_get(neg_g))
    np.testing.assert_array_equal(np.asarray(jax.device_get(ranks_g)), np.array([6, 6, 6]))
    h_loc_np = np.asarray(jax.device_get(h_loc))
    for q in range(3):
        np.testing.assert_allclose(h_loc_np[q] @ h_loc_np[q], v_stack[q], atol=1e-11)

    # 4. tangential_head_scalar._one_parent_eigh & response_pencil._checked_eigh_2d on zero-padded matrices.
    w_hs, v_hs = ths._one_parent_eigh(jnp.asarray(c_pad[:1]))
    np.testing.assert_allclose(np.asarray(w_hs[0]), lam_ok[0], atol=1e-12)
    assert np.all(np.isfinite(np.asarray(v_hs)))

    w_rp, v_rp = rp._checked_eigh_2d(jnp.asarray(c_pad[0]))
    np.testing.assert_allclose(np.asarray(w_rp), lam_ok[0], atol=1e-12)
    assert np.all(np.isfinite(np.asarray(v_rp)))


# ---------------------------------------------------------------------------
# 5. qsgw_head.py live bugs & dead-code verification
# ---------------------------------------------------------------------------


def test_qsgw_head_2d_sys_dim_closes_hl_head_3d_only_bypass():
    """All 3 HeadSample constructors in qsgw_head.py propagate sys_dim=meta.sys_dim, closing GATE hl_head_3d_only."""
    from gw import head_correction as hc, qsgw_head as qh
    from gw.gw_config import HeadCorrection

    mesh = _mesh_2x2()
    meta_2d = SimpleNamespace(sys_dim=2, cell_volume=100.0)
    cfg_off = SimpleNamespace(head=SimpleNamespace(correction=HeadCorrection.OFF))
    resp_dummy = qh.IterationHeadResponse(
        omegas=(0.0j, 0.5j),
        S_direct=jnp.zeros((2, 3, 3), dtype=jnp.complex128),
        Y_x=None,
        Z_y=None,
        static_kappa2_bohr2=None,
        static_Y_x=None,
        static_Z_y=None,
        sigma_energies_ry=np.zeros((1, 2)),
        sigma_occupations=np.zeros((1, 2)),
        efermi_ry=0.0,
    )

    # 1. iteration_head_sample_terms (HeadCorrection.OFF)
    s_off1 = qh.iteration_head_sample_terms(resp_dummy, 0, meta=meta_2d, config=cfg_off, mesh=mesh)
    assert isinstance(s_off1, hc.HeadSample)
    assert s_off1.sys_dim == 2

    # 2. finalize_iteration_head_samples (HeadCorrection.OFF)
    out_off = qh.finalize_iteration_head_samples(
        resp_dummy, wfn=None, meta=meta_2d, config=cfg_off, mesh=mesh
    )
    assert all(s.sys_dim == 2 for s in out_off.samples)

    # 3. head_samples_from_s (live full head path) -> must propagate sys_dim=2 AND trigger GATE hl_head_3d_only!
    cfg_full = SimpleNamespace(
        head=SimpleNamespace(
            correction=HeadCorrection.FULL,
            vhead=None,
            whead_0freq=None,
            whead_imfreq=None,
            head_minibz_average=False,
            analytic_q0_sphere=False,
        )
    )
    S_arr = np.zeros((1, 3, 3), dtype=np.complex128)
    S_arr[0] = np.diag([-0.05, -0.05, 0.0])
    with patch("gw.head_correction.compute_q0_averages_screened", return_value=(12.0 + 0.0j, [4.0 + 0.0j])):
        samples_2d = qh.head_samples_from_s(
            S_arr, [0.0j], wfn=None, meta=meta_2d, config=cfg_full
        )
    assert len(samples_2d) == 1
    assert samples_2d[0].sys_dim == 2

    # Feeding that 2D HeadSample to HL-PPM MUST fire GATE hl_head_3d_only (no silent 3D bulk fallback!).
    with pytest.raises(ValueError, match="GATE hl_head_3d_only"):
        hc.fit_head_hl_analytic_from_sample(samples_2d[0], omega_p_sq_ry=0.5)


def test_qsgw_head_is_2d_propagation_signed_weights_and_parts_key():
    """is_2d=(sys_dim==2) propagates in head_velocity_terms/build_dft_head_response; signed weights & parent_only parts_key work."""
    from gw import qsgw_head as qh

    mesh = _mesh_2x2()

    # 1. head_velocity_terms propagates is_2d=True for sys_dim=2 and is_2d=False for sys_dim=3.
    seen_is_2d = []

    def _spy_metal_model(*args, **kwargs):
        seen_is_2d.append(kwargs.get("is_2d"))
        return np.eye(3), None, None

    nb = 4
    nk = 2
    v_dft = _put(np.zeros((3, nk, nb, nb), dtype=np.complex128), mesh, P(None, None, "x", "y"))
    u_rot = _put(np.broadcast_to(np.eye(nb, dtype=np.complex128)[None], (nk, nb, nb)), mesh, P(None, "x", "y"))
    vel = qh.QPVelocity(
        dft_cart=v_dft, label="test", base=v_dft, correction=None, bound=None, zeroed=None
    )
    wfn_stub = SimpleNamespace(nspin=1)
    for dim in (2, 3):
        meta_d = SimpleNamespace(sys_dim=dim, cell_volume=50.0, nk_tot=nk, nspinor_wfnfile=1)
        with patch.object(qh, "metal_intraband_model", side_effect=_spy_metal_model):
            qh.head_velocity_terms(
                vel,
                u_rot,
                np.zeros((nk, nb)),
                np.ones((nk, nb)),
                surface_weight_qp_kn=np.ones((nk, nb)),
                mesh=mesh,
                kgrid=(2, 1, 1),
                bvec_cart=np.eye(3),
                nb_logical=nb,
                wfn=wfn_stub,
                meta=meta_d,
            )
    assert seen_is_2d == [True, False]

    # 2. static_intraband_body_program supports strictly negative signed weights (host != 0.0 fix).
    rng = np.random.default_rng(55)
    n_mu = 4
    psi_nmu_h = rng.standard_normal((nk, nb, 1, n_mu)) + 1j * rng.standard_normal((nk, nb, 1, n_mu))
    psi_mun_h = np.transpose(psi_nmu_h, (0, 2, 3, 1))
    wfns = SimpleNamespace(
        layout="face",
        psi_nmu=_put(psi_nmu_h, mesh, P(None, "x", None, "y")),
        psi_mun=_put(psi_mun_h, mesh, P(None, None, "x", "y")),
        slices=None,
    )
    w_pos = np.zeros((nk, nb), dtype=np.float64)
    w_pos[:, 2] = [0.7, 0.3]
    w_neg = -w_pos
    chi_pos = np.asarray(
        jax.device_get(
            qh.static_intraband_body_sharded(
                wfns, w_pos, mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=1
            )
        )
    )
    chi_neg = np.asarray(
        jax.device_get(
            qh.static_intraband_body_sharded(
                wfns, w_neg, mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=1
            )
        )
    )
    assert np.linalg.norm(chi_pos) > 1e-6
    np.testing.assert_allclose(chi_neg, -chi_pos, rtol=1e-13, atol=1e-13)

    # 3. Dead code removed from qsgw_head.
    for dead_name in (
        "_wing_transport",
        "_static_wing_transport",
        "_head_wing_kernel",
        "build_iteration_head_samples",
    ):
        assert not hasattr(qh, dead_name), f"dead symbol {dead_name} should be removed"
    assert "build_iteration_head_samples" not in qh.__all__

    # 4. build_dft_head_response includes parent_only in parts_key so cached parent-only velocity
    #    never collides with a subsequent full-BZ call.
    import inspect

    src_dft = inspect.getsource(qh.build_dft_head_response)
    assert "bool(parent_only_ctx is not None)" in src_dft
    assert "is_2d=(_meta_sys_dim(meta) == 2)" in src_dft


def test_qsgw_head_unified_provenance_single_open_and_head_source_mesh(tmp_path):
    """Unified HUBBARD/vnl/nspinor/TRS provenance across loaders, single SlabIO open, and head_source WfnLoader(mesh=mesh)."""
    from common.parallel_transport import wfn_fingerprint
    from file_io.parallel_transport import HUBBARD_PROVENANCE_ATTR, SCHEMA_VERSION
    from file_io.slab_io import SlabIO
    from gw import qsgw_head as qh

    mesh = _mesh_2x2()
    nb = 4
    nk = 2
    kgrid = np.array([2, 1, 1], dtype=np.int32)
    bvec = np.eye(3, dtype=np.float64)
    blat = 1.0
    # Minimal WFN stub satisfying wfn_fingerprint & loader metadata checks.
    wfn = SimpleNamespace(
        kgrid=kgrid,
        bvec=bvec,
        blat=blat,
        avec=np.eye(3, dtype=np.float64),
        alat=1.0,
        kpoints=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        nspin=1,
        nspinor=1,
        nband=nb,
        nbands=nb,
        nelec=2,
        ecutwfc=20.0,
        energies=np.zeros((1, nk, nb), dtype=np.float64),
        occupations=np.ones((1, nk, nb), dtype=np.float64),
        occupations_are_exact_integer=True,
        atom_types=np.array([1], dtype=np.int32),
        atom_positions=np.zeros((1, 3), dtype=np.float64),
        symmetry=lambda: SimpleNamespace(trs_allowed=True),
    )
    fp = wfn_fingerprint(wfn)
    meta = SimpleNamespace(
        b_id_0=0,
        b_id_4_user=nb,
        b_id_4_chi_user=nb,
        nk_tot=nk,
        nspinor=1,
        nspinor_wfnfile=1,
        nelec=2,
        sys_dim=3,
    )
    # Time-odd velocity satisfying v(-k) = -conj(v(k)) at TRIM k=0, 0.5 (purely imaginary Hermitian -> anti-sym!).
    v_good = np.zeros((3, nk, nb, nb), dtype=np.complex128)
    v_good[0, :, 0, 1] = 1.0j
    v_good[0, :, 1, 0] = -1.0j  # Hermitian and v(-k) = v(k) = -conj(v(k)) -> residual 0!
    # Inverted TRS parity: real symmetric diagonal trace => v(-k) = +conj(v(k)) -> residual 2.0!
    v_bad_trs = np.zeros((3, nk, nb, nb), dtype=np.complex128)
    v_bad_trs[0, :, 0, 0] = 1.0
    v_bad_trs[0, :, 1, 1] = 1.0

    def _write_pt_file(fname, *, vnl=1, eff_nspinor=1, bispinor=0, hubbard="none", vel=v_good):
        p = tmp_path / fname
        with h5py.File(p, "w") as h5:
            h5.create_dataset("schema_version", data=np.int64(SCHEMA_VERSION))
            h5.create_dataset("band_start", data=np.int64(0))
            h5.create_dataset("band_stop", data=np.int64(nb))
            h5.create_dataset("effective_nspinor", data=np.int64(eff_nspinor))
            h5.create_dataset("bispinor", data=np.int64(bispinor))
            h5.create_dataset("connection_complete", data=np.int64(1))
            h5.create_dataset("velocity_validation_complete", data=np.int64(1))
            h5.create_dataset("velocity_validation_passed", data=np.int64(1))
            h5.create_dataset("kgrid", data=kgrid)
            h5.create_dataset("reciprocal_lattice_cart", data=bvec * blat)
            h5.create_dataset("wfn_fingerprint_utf8", data=np.frombuffer(fp.encode("utf-8"), dtype=np.uint8))
            h5.create_dataset(HUBBARD_PROVENANCE_ATTR, data=np.frombuffer(hubbard.encode("utf-8"), dtype=np.uint8))
            if vnl is not None:
                h5.create_dataset("vnl_included", data=np.int32(vnl))
            h5.create_dataset("velocity_dft_cart", data=vel)
            # Collapsed axes [1, 2] for kgrid=(2, 1, 1)
            h5.create_dataset("collapsed_position_reduced", data=np.zeros((3, nk, nb, nb), dtype=np.complex128))
        return str(p)

    cfg_stub = SimpleNamespace(hubbard_input="", hubbard_occupations="", input_dir=str(tmp_path))

    # 1. load_dft_velocity_head rejects effective_nspinor mismatch, bispinor mismatch, vnl_included=0, and inverted TRS!
    p_nspinor = _write_pt_file("bad_nspinor.h5", eff_nspinor=2)
    with pytest.raises(ValueError, match="effective_nspinor=2"):
        qh.load_dft_velocity_head(p_nspinor, mesh=mesh, wfn=wfn, meta=meta, config=cfg_stub)

    p_bispinor = _write_pt_file("bad_bispinor.h5", bispinor=1)
    with pytest.raises(ValueError, match="bispinor convention differs"):
        qh.load_dft_velocity_head(p_bispinor, mesh=mesh, wfn=wfn, meta=meta, config=cfg_stub)

    p_novnl = _write_pt_file("no_vnl.h5", vnl=0)
    with pytest.raises(ValueError, match="vnl_included=0"):
        qh.load_dft_velocity_head(p_novnl, mesh=mesh, wfn=wfn, meta=meta, config=cfg_stub)

    from common.sanity import SanityError
    p_bad_trs = _write_pt_file("bad_trs.h5", vel=v_bad_trs)
    with pytest.raises(SanityError, match="time-reversal parity is inverted"):
        qh.load_dft_velocity_head(p_bad_trs, mesh=mesh, wfn=wfn, meta=meta, config=cfg_stub)

    # 2. load_parallel_transport_head rejects HUBBARD mismatch and vnl_included=0!
    p_hub = _write_pt_file("bad_hubbard.h5", hubbard="hubbard_v1_fake")
    with pytest.raises(ValueError, match="DFT\\+U stamp differs"):
        qh.load_parallel_transport_head(
            p_hub, mesh=mesh, sym=wfn.symmetry(), wfn=wfn, meta=meta, config=cfg_stub
        )
    with pytest.raises(ValueError, match="vnl_included=0"):
        qh.load_parallel_transport_head(
            p_novnl, mesh=mesh, sym=wfn.symmetry(), wfn=wfn, meta=meta, config=cfg_stub
        )

    # 3. load_interband_commutator_head opens SlabIO ONCE (not twice!) and enforces vnl_included=1.
    p_good = _write_pt_file("good_ic.h5", vnl=1)
    open_count = {"n": 0}
    orig_slab_init = SlabIO.__init__

    def _counting_init(self, path, *a, **kw):
        if str(path) == p_good:
            open_count["n"] += 1
        return orig_slab_init(self, path, *a, **kw)

    with patch.object(SlabIO, "__init__", _counting_init):
        ic = qh.load_interband_commutator_head(p_good, mesh=mesh, wfn=wfn, meta=meta, config=cfg_stub)
    assert open_count["n"] == 1, f"load_interband_commutator_head must open SlabIO once, opened {open_count['n']} times"
    assert ic.nb_logical == nb

    with pytest.raises(ValueError, match="GATE sc_head_interband_commutator_velocity_operator"):
        qh.load_interband_commutator_head(p_novnl, mesh=mesh, wfn=wfn, meta=meta, config=cfg_stub)

    # 4. head_source passes mesh=mesh to WfnLoader and closes it via context manager (even on error).
    wfn_calls = []

    class _FakeWfnLoader:
        def __init__(self, path, *, mesh=None, **kw):
            wfn_calls.append(("init", path, mesh))
            self.nspinor = 99  # triggers GATE head_dense_operator to also verify __exit__ on exception!
            self.nspin = 1
            self.ecutwfc = 20.0
            self.closed = False

        def __enter__(self):
            wfn_calls.append(("enter",))
            return self

        def __exit__(self, *args):
            self.closed = True
            wfn_calls.append(("exit",))

    cfg_dense = SimpleNamespace(
        head=SimpleNamespace(dense_file=str(tmp_path / "dense_dipole.h5")),
        input_dir=str(tmp_path),
        bispinor=False,
        bispinor_gw="bare_transverse",
        hubbard_input="",
        hubbard_occupations="",
    )
    fake_attrs = {"prov_wfn_file": b"/fake/dense_WFN.h5", "prov_bispinor": False}
    with patch("file_io.restart_bundle.read_dipole_metadata", return_value=fake_attrs), \
            patch("file_io.restart_bundle.dipole_operator_mismatches", return_value=[]), \
            patch("wfn_loader.WfnLoader", _FakeWfnLoader), \
            patch.object(qh, "expected_hubbard_stamp", return_value="none"):
        with pytest.raises(ValueError, match="GATE head_dense_operator"):
            qh.head_source(cfg_dense, wfn=wfn, meta=meta, input_dir=str(tmp_path), mesh=mesh)

    assert ("init", "/fake/dense_WFN.h5", mesh) in wfn_calls
    assert ("enter",) in wfn_calls
    assert ("exit",) in wfn_calls
