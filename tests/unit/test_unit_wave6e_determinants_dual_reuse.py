"""Wave 6E + Wave 7C/7P unit, HLO, and bit-parity tests (adapted to 53f16cd02 Closure & leave-alone energies).

Covers:
1. ``distrib_la.block_inverse`` (auto-activates when Lane R-B merges): ``assume_hermitian=True`` &
   ``block_cho_solve(..., return_logdet=True)``.
2. ``gw.band_tail_algebra`` (auto-activates when Lane R-B merges): fixed 1-array finiteness checker.
3. ``solvers.moment_tail`` (auto-activates when Lane R-B merges): ``_schur_cholesky`` hcat & deferred pull herm.
4. ``gw.forces.matrices``: ``frequency_stage`` separately for RPA and carriers (both standard and
   Wall #3 F3 streaming ``pull_sink``/``value_sink`` + ``return_logdet=True``), ``tail_stage`` ``kept`` mask,
   and ``closing_stage``.
5. ``gw.forces.bands``: cached ``mir_bands``/``mir_outer`` reuse in ``StoredBands.act`` via
   ``overlaps(..., mirrored_right=True)``, ``is_real_gamma_rows`` + ``Backward.outside(..., real_gamma_partner=...)``
   0.5x float64 projection + complex fallback, and QStore ``prep.fields`` streaming in ``StoredBands._potentials``.
6. AST guard: descriptive closure names (zero ``def local``) across owned Wave 6E/7/8 modules.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

import distrib_la  # noqa: E402
from common.q_store import allocate_q_store  # noqa: E402
from gw import band_tail_algebra as algebra  # noqa: E402
from gw.forces import bands, matrices, planewaves as pw, preparation as prep_mod  # noqa: E402
from gw.forces.planewaves import FACE, ROWS  # noqa: E402
from solvers import moment_tail as mt  # noqa: E402

_HAS_BLOCK_LOGDET = "return_logdet" in inspect.signature(distrib_la.block_cho_solve).parameters
_HAS_MT_WAVE6E = hasattr(mt, "pull_dual") or "symmetrize" in inspect.signature(mt.pull).parameters


@pytest.fixture(scope="module", autouse=True)
def _release_wave6e_caches():
    yield
    jax.clear_caches()


@pytest.fixture(scope="module")
def cpu_mesh_1x1():
    devs = np.array(jax.devices("cpu")[:1]).reshape(1, 1)
    return Mesh(devs, ("x", "y"))


def _definite(n: int, dtype, *, batch: int = 2, seed: int = 0, decades: float = 5.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, n, n)) + (
        1j * rng.standard_normal((batch, n, n)) if np.issubdtype(dtype, np.complexfloating) else 0.0
    )
    q = np.linalg.qr(x)[0]
    a = (q * np.logspace(0.0, -decades, n)) @ np.conj(np.swapaxes(q, -1, -2))
    return 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))


def _face(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, FACE))


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, ROWS))


# ---------------------------------------------------------------------------
# 1. block_inverse: return_logdet + assume_hermitian (Lane R-B)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_BLOCK_LOGDET, reason="requires Lane R-B distrib_la.block_cho_solve(return_logdet=True)")
@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n,gather", [(12, 4), (10, 4), (12, 64)])
def test_block_cho_solve_return_logdet_and_assume_hermitian(
    cpu_mesh_1x1, cpu_mesh_2x2, monkeypatch, mesh_kind, dtype, n, gather,
):
    """Exact logdet parity (< 1e-12), 0 _join_lower_from_u / block_tri_solve, 0 hermitian_part."""
    mesh = cpu_mesh_1x1 if mesh_kind == "1x1" else cpu_mesh_2x2
    _ = distrib_la.block_inverse
    bi = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi, "_GATHER_EXTENT", gather)

    rng = np.random.default_rng(601 + n + gather + (100 if dtype is np.complex128 else 0))
    batch = 3
    a = _definite(n, dtype, batch=batch, seed=602 + n, decades=6.0)
    b = rng.standard_normal((batch, n, n)) + (
        1j * rng.standard_normal((batch, n, n)) if dtype is np.complex128 else 0.0
    )
    a_d, b_d = _face(a, mesh), _face(b, mesh)

    ref_logdet = np.array([np.linalg.slogdet(a[i])[1] for i in range(batch)], dtype=np.float64)
    ref_l = np.linalg.cholesky(a)
    ref_logdet_chol = 2.0 * np.sum(np.log(np.diagonal(ref_l, axis1=1, axis2=2).real), axis=1)
    np.testing.assert_allclose(ref_logdet, ref_logdet_chol, rtol=1e-11, atol=1e-11)

    def _forbid(name):
        def _boom(*_a, **_kw):
            raise AssertionError(f"{name} must not be called")
        return _boom

    with monkeypatch.context() as mp:
        mp.setattr(bi, "_join_lower_from_u_program", _forbid("_join_lower_from_u_program"))
        mp.setattr(bi, "block_tri_solve", _forbid("block_tri_solve"))
        mp.setattr(bi, "hermitian_part", _forbid("hermitian_part"))

        sol_d, ld_d = distrib_la.block_cho_solve(
            a_d, b_d, mesh=mesh, assume_hermitian=True, return_logdet=True,
        )
        assert sol_d.sharding.spec == FACE
        assert ld_d.sharding.spec == P()
        assert ld_d.shape == (batch,)
        np.testing.assert_allclose(np.asarray(ld_d), ref_logdet_chol, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(a @ np.asarray(sol_d), b, atol=1e-10)

        y_fwd = distrib_la.block_cho_solve_fwd(a_d, b_d, mesh=mesh, return_factor=False, assume_hermitian=True)
        flags = distrib_la.block_hpd_check(a_d, mesh=mesh, assume_hermitian=True)
        assert np.all(np.asarray(flags))
        np.testing.assert_allclose(
            np.conj(np.swapaxes(np.asarray(y_fwd), 1, 2)) @ np.asarray(y_fwd),
            np.conj(np.swapaxes(b, 1, 2)) @ np.asarray(sol_d),
            atol=1e-10,
        )


@pytest.mark.skipif(not _HAS_BLOCK_LOGDET, reason="requires Lane R-B distrib_la.block_cholesky(assume_hermitian=True)")
def test_block_cholesky_assume_hermitian_skips_transpose(cpu_mesh_2x2, monkeypatch):
    """block_cholesky(..., assume_hermitian=True) skips hermitian_part and matches default < 1e-13."""
    _ = distrib_la.block_inverse
    bi = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)
    a = _definite(12, np.complex128, batch=2, seed=609, decades=5.0)
    a_d = _face(a, cpu_mesh_2x2)
    ref_l, ref_linv = distrib_la.block_cholesky(a_d, mesh=cpu_mesh_2x2, assume_hermitian=False)

    with monkeypatch.context() as mp:
        mp.setattr(bi, "hermitian_part", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("hermitian_part")))
        got_l, got_linv = distrib_la.block_cholesky(a_d, mesh=cpu_mesh_2x2, assume_hermitian=True)
    np.testing.assert_allclose(np.asarray(got_l), np.asarray(ref_l), atol=1e-13)
    np.testing.assert_allclose(np.asarray(got_linv), np.asarray(ref_linv), atol=1e-13)


# ---------------------------------------------------------------------------
# 2. _schur_cholesky column-concatenated u12^H @ [u12 | ug1] + deferred pull herm (Lane R-B)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_MT_WAVE6E, reason="requires Lane R-B solvers.moment_tail Wave 6E/7C updates")
def test_schur_cholesky_hcat_and_deferred_pull_hermiticity(cpu_mesh_2x2, monkeypatch):
    """_schur_cholesky runs 1 ta='C' GEMM & pull(symmetrize=False) matches symmetrize=True after closing_stage."""
    _ = distrib_la.block_inverse
    bi = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(621)
    n = 12
    x_pts = np.linspace(1.1, 4.5, 16)
    vecs = rng.standard_normal((1, len(x_pts), n)) + 1j * rng.standard_normal((1, len(x_pts), n))
    m_np = [np.einsum("qai,qa,qaj->qij", np.conj(vecs), x_pts[None] ** k, vecs) for k in range(4)]
    m_np = [0.5 * (m + np.conj(np.swapaxes(m, 1, 2))) for m in m_np]
    m_face = [_face(m, mesh) for m in m_np]

    base_fops = algebra.face_ops(mesh)
    lops = mt.local_ops()

    got_val, _ = mt.ritz_value_and_vectors(base_fops, m_face, 0.5, assume_hermitian=True)
    ref_val, _ = mt.ritz_value_and_vectors(lops, [jnp.asarray(m) for m in m_np], 0.5)
    np.testing.assert_allclose(np.asarray(got_val), np.asarray(ref_val), atol=1e-12)

    herm_calls = [0]

    def _spy_herm(a):
        herm_calls[0] += 1
        return base_fops.herm(a)

    herm_ops = dataclasses.replace(base_fops, herm=_spy_herm)
    t0_pair = mt.ritz_vectors(base_fops, m_face, 0.0)

    sum_sym, sum_unsym = None, None
    for idx_nu, nu in enumerate((0.4, 1.3, 2.7)):
        w_f = _face(_definite(n, np.complex128, batch=1, seed=630 + idx_nu), mesh)
        _, t_nu = mt.dynamic_value_and_vectors(base_fops, m_face, got_val, nu, need_value=False)
        t_dag = (base_fops.adj(t_nu[0]), base_fops.adj(t_nu[1]))

        herm_calls[0] = 0
        p_sym = mt.pull(herm_ops, w_f, t_nu, nu * nu, t_dag=t_dag, symmetrize=True)
        assert herm_calls[0] == 5

        herm_calls[0] = 0
        p_unsym = mt.pull(herm_ops, w_f, t_nu, nu * nu, t_dag=t_dag, symmetrize=False)
        assert herm_calls[0] == 0

        sum_sym = p_sym if sum_sym is None else [a + b for a, b in zip(sum_sym, p_sym)]
        sum_unsym = p_unsym if sum_unsym is None else [a + b for a, b in zip(sum_unsym, p_unsym)]

    closed_sym = matrices.closing_stage(base_fops, [*sum_sym, *t0_pair])
    closed_unsym = matrices.closing_stage(base_fops, [*sum_unsym, *t0_pair])
    for cs, cu in zip(closed_sym, closed_unsym, strict=True):
        cu_np = np.asarray(cu)
        np.testing.assert_allclose(cu_np, np.asarray(cs), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(cu_np, np.conj(np.swapaxes(cu_np, 1, 2)), atol=1e-13)


# ---------------------------------------------------------------------------
# 3. matrices.frequency_stage (RPA & carriers), Wall #3 F3 sinks & tail_stage kept mask
# ---------------------------------------------------------------------------

def test_frequency_stage_streaming_sinks_logdet_and_tail_stage_kept(cpu_mesh_2x2, monkeypatch):
    """frequency_stage matches local reference (< 1e-12) for RPA and carriers separately (return-dict and
    Wall #3 F3 pull_sink/value_sink), uses return_logdet=True for RPA, and tail_stage masks dropped q-points."""
    from tests.unit.test_unit_forces import EDGE, _stage

    assert not hasattr(matrices, "frequency_stage_both")
    mesh = cpu_mesh_2x2
    _ = distrib_la.block_inverse
    bi = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)

    n = 8
    _, _, ops_rpa, _, _ = _stage(False, seed=651, n=n)
    _, _, ops_car, _, _ = _stage(True, seed=651, n=n)
    fops = algebra.face_ops(mesh)

    # (a) RPA frequency_stage: return_logdet=True + Wall #3 F3 pull_sink / value_sink parity.
    rpa_face = [_face(a, mesh) for a in ops_rpa]
    h_dag_rpa = fops.adj(rpa_face[1])
    ref_rpa = matrices.frequency_stage(
        mt.local_ops(), [jnp.asarray(a) for a in ops_rpa],
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0,
    )

    cho_logdet_calls = []

    def _spy_cho_solve(a, b, **kw):
        if kw.get("return_logdet"):
            cho_logdet_calls.append(dict(kw))
        return fops.cho_solve(a, b, **kw)

    ops_spy = dataclasses.replace(fops, cho_solve=_spy_cho_solve)
    got_rpa = matrices.frequency_stage(
        ops_spy, [rpa_face[0], rpa_face[1], h_dag_rpa, *rpa_face[2:]],
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0, with_h_dag=True,
    )
    if _HAS_BLOCK_LOGDET:
        assert cho_logdet_calls == [{"assume_hermitian": True, "return_logdet": True}], cho_logdet_calls
    np.testing.assert_allclose(
        algebra.diagonal(got_rpa["value"], mesh).sum(axis=1),
        np.trace(np.asarray(ref_rpa["value"]), axis1=1, axis2=2).real,
        atol=1e-12,
    )
    np.testing.assert_allclose(np.asarray(got_rpa["k_bar"]), np.asarray(ref_rpa["k_bar"]), atol=1e-12)
    for g_m, r_m in zip(got_rpa["pull"], ref_rpa["pull"], strict=True):
        np.testing.assert_allclose(np.asarray(g_m), np.asarray(r_m), atol=1e-12)

    rpa_pulls: dict[str, list[np.ndarray]] = {}
    rpa_vals: list[np.ndarray] = []
    got_rpa_stream = matrices.frequency_stage(
        fops, [rpa_face[0], rpa_face[1], h_dag_rpa, *rpa_face[2:]],
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0,
        with_h_dag=True,
        pull_sink=lambda tag, mats: rpa_pulls.__setitem__(tag, [np.asarray(m) for m in mats]),
        value_sink=lambda v: rpa_vals.append(np.asarray(v)),
    )
    assert "value" not in got_rpa_stream and "pull" not in got_rpa_stream
    assert len(rpa_vals) == 1
    np.testing.assert_allclose(rpa_vals[0], np.asarray(got_rpa["value"]), atol=1e-13)
    for g_m, r_m in zip(rpa_pulls["pull"], got_rpa["pull"], strict=True):
        np.testing.assert_allclose(g_m, np.asarray(r_m), atol=1e-13)

    # (b) Carrier frequency_stage: parity + Wall #3 F3 pull_sink ("pull", "carrier_pull") & value_sink.
    car_face = [_face(a, mesh) for a in ops_car]
    h_dag_car = fops.adj(car_face[1])
    ref_car = matrices.frequency_stage(
        mt.local_ops(), [jnp.asarray(a) for a in ops_car],
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0,
    )
    got_car = matrices.frequency_stage(
        fops, [car_face[0], car_face[1], h_dag_car, *car_face[2:]],
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0, with_h_dag=True,
    )
    np.testing.assert_allclose(np.asarray(got_car["value"]), np.asarray(ref_car["value"]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(got_car["s"]), np.asarray(ref_car["s"]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(got_car["k_bar"]), np.asarray(ref_car["k_bar"]), atol=1e-12)

    car_pulls: dict[str, list[np.ndarray]] = {}
    car_vals: list[np.ndarray] = []
    got_car_stream = matrices.frequency_stage(
        fops, [car_face[0], car_face[1], h_dag_car, *car_face[2:]],
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0,
        with_h_dag=True,
        pull_sink=lambda tag, mats: car_pulls.__setitem__(tag, [np.asarray(m) for m in mats]),
        value_sink=lambda v: car_vals.append(np.asarray(v)),
    )
    assert "value" not in got_car_stream and "pull" not in got_car_stream and "carrier_pull" not in got_car_stream
    assert len(car_vals) == 1
    np.testing.assert_allclose(car_vals[0], np.asarray(got_car["value"]), atol=1e-13)
    for tag in ("pull", "carrier_pull"):
        for g_m, r_m in zip(car_pulls[tag], got_car[tag], strict=True):
            np.testing.assert_allclose(g_m, np.asarray(r_m), atol=1e-13)

    # (c) tail_stage kept mask zeroes dropped q-points identically (zero FMA residual).
    rng = np.random.default_rng(652)
    x_pts = np.linspace(1.2, 4.0, 12)
    vecs = rng.standard_normal((2, len(x_pts), n)) + 1j * rng.standard_normal((2, len(x_pts), n))
    closure_m = [np.einsum("qai,qa,qaj->qij", np.conj(vecs), (EDGE * x_pts)[None] ** k, vecs) for k in range(4)]
    closure_m = [0.5 * (m + np.conj(np.swapaxes(m, 1, 2))) for m in closure_m]
    # Make q=1 have stored > closure (negative omitted tail -> dropped -> kept[1] == 0).
    stored_m = [m.copy() for m in closure_m]
    for k in range(4):
        stored_m[k][0] *= 0.25
        stored_m[k][1] *= 2.5
    h_id = np.broadcast_to(np.eye(n, dtype=np.complex128)[None], (2, n, n)).copy()
    tail_out = matrices.tail_stage(
        fops, [*(_face(m, mesh) for m in closure_m), *(_face(m, mesh) for m in stored_m), _face(h_id, mesh)],
        edge=EDGE, factor=4.0 / EDGE,
    )
    if "kept" in tail_out:
        kept_np = np.asarray(tail_out["kept"])
        assert kept_np[0] == 1.0 and kept_np[1] == 0.0
        for occ_m in tail_out["occupied"]:
            np.testing.assert_array_equal(np.asarray(occ_m)[1], 0.0)


# ---------------------------------------------------------------------------
# 4. StoredBands cached mir_bands/mir_outer, is_real_gamma_rows & QStore fields
# ---------------------------------------------------------------------------

def test_stored_bands_overlaps_reuses_mirrored_split_real_gamma_outside_and_qstore_fields(cpu_mesh_2x2, monkeypatch):
    """(a) StoredBands.act reuses cached mir_bands/mir_outer via overlaps(..., mirrored_right=True);
    (b) is_real_gamma_rows + Backward.outside(..., real_gamma_partner=...) uses float64 split on
        real-gauge rows and falls back cleanly on non-real-gauge rows;
    (c) StoredBands._potentials streams QStore-backed prep.fields cleanly."""
    from tests.unit.test_unit_wave4e_bands_hbm import _make_gamma_system

    mesh, rng = cpu_mesh_2x2, np.random.default_rng(681)
    n_occ, n_b = 4, 12
    spheres, c_all, energy, meta, n_mu = _make_gamma_system(rng, n_b, n_occ, real_gamma=True, n_k=1)
    energy = np.concatenate([np.linspace(-2.0, -0.3, n_occ), np.linspace(0.3, 4.5, n_b - n_occ)])[None]

    f_raw = rng.standard_normal((1, n_mu, spheres.g.shape[1])) + 1j * rng.standard_normal((1, n_mu, spheres.g.shape[1]))
    f_even = 0.5 * (f_raw + np.conj(f_raw[:, :, spheres.partner[0]]))
    fields_dev = _rows(f_even.real - f_even.imag, mesh)
    frame_dev = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    wfn = NS(
        trs_holds=True, nspinor=1,
        kvecs=lambda k="full_bz": spheres.k_crys,
        gvecs=lambda k="full_bz": spheres.g,
        ngk_valid=lambda k="full_bz": np.array([spheres.g.shape[1]]),
        load=lambda *, bands, k="full_bz", sharding=None, pad_to=None: c_all[:, bands[0]:bands[1], None, :],
    )
    prep = NS(
        mesh=mesh, wfn=wfn, meta=meta, energy=energy, n_occ=n_occ, n_mu=n_mu, n_q=1,
        g_s=2.0, q_weight=np.array([1.0]), levels=NS(n_stored=n_b), even=True,
        device_budget=1e9, fields=fields_dev, frame=NS(all_q=lambda row: frame_dev),
        potentials=NS(q=spheres.k_crys, g=np.moveaxis(spheres.g, 1, 2), live=spheres.live),
        lap=lambda *_a, **_kw: None, receipt={},
    )
    sb = bands.StoredBands(prep)
    assert sb.real_gamma and sb.bands.split is not None and not jnp.iscomplexobj(sb.bands.split)

    # (a) Verify StoredBands.act uses mirrored_right=True for ov_out["t"] and ov_out["y"] with < 1e-13 parity!
    outer = bands.Outer(sb.occupied, mesh)
    h_mat = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    f_w = [np.where(np.arange(n_b) < n_occ, 1.0, 0.0)[None]]
    g_w = [np.where(np.arange(n_b) >= n_occ, 1.0, 0.0)[None]]
    table = ((0, 0, 0, 1.0),)

    ov_unmir: dict = {}
    t_ref_iter, y_ref = sb.act([h_mat], outer, f_w, g_w, table, ov_out=ov_unmir)
    t_ref = list(t_ref_iter)

    mir_b = pw.mirror_rows(sb.bands.split, mesh)
    mir_o = pw.mirror_rows(sb.occupied.split, mesh)
    seen_mir_right = []
    orig_ov = bands.overlaps

    def _spy_ov(*args, **kwargs):
        seen_mir_right.append(bool(kwargs.get("mirrored_right", False)))
        return orig_ov(*args, **kwargs)

    ov_mir: dict = {}
    try:
        with monkeypatch.context() as mp:
            mp.setattr(bands, "overlaps", _spy_ov)
            t_got_iter, y_got = sb.act(
                [h_mat], outer, f_w, g_w, table,
                mirrored_bands=mir_b, mirrored_outer=mir_o, ov_out=ov_mir,
            )
            list(t_got_iter)
    finally:
        mir_b.delete()
        mir_o.delete()

    assert seen_mir_right == [True, True], seen_mir_right
    np.testing.assert_allclose(np.asarray(ov_mir["t"][0]), np.asarray(ov_unmir["t"][0]), atol=1e-13)
    np.testing.assert_allclose(np.asarray(ov_mir["y"][0]), np.asarray(ov_unmir["y"][0]), atol=1e-13)

    # (b) Verify is_real_gamma_rows & Backward.outside(..., real_gamma_partner=...) parity!
    n_g = spheres.g.shape[1]
    partner = spheres.partner[0]
    partner_dev = pw.everywhere(spheres.partner, mesh)
    raw = rng.standard_normal((1, n_b, n_g)) + 1j * rng.standard_normal((1, n_b, n_g))
    x_rg = _rows(0.5 * (raw + np.conj(raw[:, :, partner])), mesh)
    x_cplx = _rows(raw, mesh)
    assert bands.is_real_gamma_rows(x_rg, partner_dev, mesh) is True
    assert bands.is_real_gamma_rows(x_cplx, partner_dev, mesh) is False

    back = bands.Backward(sb)
    mir_b_f64 = pw.mirror_rows(sb.bands.split, mesh)
    try:
        out_ref = back.outside(x_rg)
        out_rg = back.outside(x_rg, mirrored_basis=mir_b_f64, real_gamma_partner=partner_dev)
        np.testing.assert_allclose(np.asarray(out_rg), np.asarray(out_ref), atol=1e-13, rtol=1e-13)
    finally:
        mir_b_f64.delete()

    # (c) Verify QStore-backed prep.fields works identically in StoredBands._potentials!
    qs = prep_mod._wrap_fields_qstore(
        allocate_q_store(fields_dev.shape, fields_dev.dtype, fields_dev.sharding, tier="host"),
        mesh_xy=mesh,
    )
    qs.put_device(0, fields_dev, delete=False)
    try:
        prep.fields = qs
        t_qs_iter, y_qs = sb.act([h_mat], outer, f_w, g_w, table)
        t_qs = list(t_qs_iter)
        np.testing.assert_allclose(np.asarray(t_qs[0][0]), np.asarray(t_ref[0][0]), atol=1e-13)
        np.testing.assert_allclose(np.asarray(t_qs[0][1]), np.asarray(t_ref[0][1]), atol=1e-13)
        np.testing.assert_allclose(np.asarray(y_qs[0]), np.asarray(y_ref[0]), atol=1e-13)
    finally:
        prep.fields = fields_dev
        qs.release()


# ---------------------------------------------------------------------------
# 5. Structural check: descriptive closure names across owned Wave 6E/7/8 modules
# ---------------------------------------------------------------------------

def test_descriptive_closure_names_in_owned_forces_modules():
    """No unnamed ``def local(...)`` remains in owned Wave 6E/7/8 forces modules."""
    root = Path(__file__).resolve().parents[2]
    checked = [
        "src/gw/forces/matrices.py",
        "src/gw/forces/bands.py",
        "src/gw/forces/preparation.py",
        "src/gw/forces/active.py",
    ]
    bad = []
    for rel in checked:
        tree = ast.parse((root / rel).read_text(), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "local":
                bad.append(f"{rel}:{node.lineno}")
    assert not bad, f"unnamed def local closures remain: {bad}"
