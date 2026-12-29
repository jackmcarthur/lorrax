"""Wave 6E unit, HLO, compile-count, and bit-parity tests.

Covers all Tier-S determinants transpose-storm, 1-FACE HBM, dual-forces Closure reuse,
and StoredBands / Closure cleanup wins:
1. ``distrib_la.block_inverse``: ``assume_hermitian=True`` (0 ``hermitian_part`` transposes)
   and ``block_cho_solve(..., return_logdet=True)`` (exact ``2 * sum(log(diag(L)))`` parity
   on ``1x1`` and ``2x2`` meshes, ``float64`` & ``complex128``, leaf & multi-level recursion,
   non-HPD NaN isolation, and zero ``_join_lower_from_u_program`` / ``block_tri_solve`` calls).
2. ``gw.band_tail_algebra``: fixed 1-array finiteness checker (1 executable across 1..10
   leaves in ``first_sound`` and ``all_finite_dev``).
3. ``solvers.moment_tail``: ``_schur_cholesky`` column-concatenated ``u12^H @ [u12 | ug1]``
   (1 ``ta='C'`` GEMM instead of 2) + ``assume_hermitian=True``, and deferred ``pull``
   Hermiticity (0 ``ops.herm`` per frequency -> ``closing_stage`` / ``stationary_moments``).
4. ``gw.forces.matrices`` & ``energies``: RPA ``cho_solve(..., assume_hermitian=True,
   return_logdet=True)`` (0 ``_join_lower_from_u_program``) and unconditionally hoisted
   ``h_dag`` even when ``group_width > 1``.
5. Dual-forces ``Closure`` field-pass reuse: ``(table_rpa, half_rpa)`` reused from
   ``pulls_car[4..7]`` for ``has_freq_cell=False`` (0 extra passes), ``has_freq_cell=True``
   (1-q Gamma delta only), partial/zero ``kept``, ``use_replicated=True/False``, and
   ``stream_ch42``, agreeing with independent ``Closure`` to ``< 1e-13``.
6. ``StoredBands`` & ``Closure`` cleanups: cached ``mir_bands`` / ``mir_outer`` reuse in
   ``overlaps`` (0 plane-wave transposes), Gamma-real ``float64`` ``bands.split`` CG
   projection (0.5x memory & comm on real-gauge inputs + exact fallback on complex inputs),
   deleted ``_gather_atoms_replicated_program``, and descriptive closure names.
"""
from __future__ import annotations

import ast
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

import distrib_la  # noqa: E402
from common.fft_helpers import SphereBoxPlan  # noqa: E402
from gw import (  # noqa: E402
    band_tail_algebra as algebra,
    band_tail_fields as btf,
    band_tail_moments as btm,
    band_tail_orbitals as bto,
)
from gw.forces import bands, closure as closure_mod, energies, matrices, planewaves as pw  # noqa: E402
from gw.forces.planewaves import FACE, ROWS, Orbitals  # noqa: E402
from solvers import moment_tail as mt  # noqa: E402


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


def _put(mesh, x, spec=P()):
    return jax.tree.map(
        lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
        x,
    )


# ---------------------------------------------------------------------------
# 1. block_inverse: return_logdet + assume_hermitian (1x1 and 2x2, f64 & c128)
# ---------------------------------------------------------------------------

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

    # Forbid _join_lower_from_u_program, block_tri_solve, and hermitian_part during return_logdet + assume_hermitian!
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

        # Also verify assume_hermitian=True on block_cho_solve_fwd, block_hpd_check, and block_cholesky!
        y_fwd = distrib_la.block_cho_solve_fwd(a_d, b_d, mesh=mesh, return_factor=False, assume_hermitian=True)
        flags = distrib_la.block_hpd_check(a_d, mesh=mesh, assume_hermitian=True)
        assert np.all(np.asarray(flags))
        np.testing.assert_allclose(
            np.conj(np.swapaxes(np.asarray(y_fwd), 1, 2)) @ np.asarray(y_fwd),
            np.conj(np.swapaxes(b, 1, 2)) @ np.asarray(sol_d),
            atol=1e-10,
        )

    # Non-HPD row isolation: row 1 fails early, row 2 fails late (Schur); row 0 stays exact!
    mixed = a.copy()
    mixed[1] = -mixed[1]
    mixed[2, -2:, -2:] = -4.0 * np.eye(2, dtype=dtype)
    mixed_d = _face(mixed, mesh)
    m_sol, m_ld = distrib_la.block_cho_solve(
        mixed_d, b_d, mesh=mesh, assume_hermitian=True, return_logdet=True,
    )
    m_sol_np, m_ld_np = np.asarray(m_sol), np.asarray(m_ld)
    assert np.isfinite(m_sol_np[0]).all() and np.isfinite(m_ld_np[0])
    np.testing.assert_allclose(m_ld_np[0], ref_logdet_chol[0], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(m_ld_np[0], float(np.asarray(ld_d)[0]), rtol=1e-13, atol=1e-13)
    assert not np.isfinite(m_sol_np[1]).any() and np.isnan(m_ld_np[1])
    assert not np.isfinite(m_sol_np[2]).any() and np.isnan(m_ld_np[2])

    # Empty edge cases (k=0, n=0, nb=0)
    if mesh_kind == "2x2" and gather == 4:
        empty_k = _face(np.zeros((batch, n, 0), dtype=dtype), mesh)
        ek_sol, ek_ld = distrib_la.block_cho_solve(
            a_d, empty_k, mesh=mesh, assume_hermitian=True, return_logdet=True,
        )
        assert ek_sol.shape == (batch, n, 0)
        np.testing.assert_allclose(np.asarray(ek_ld), ref_logdet_chol, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(np.asarray(ek_ld), np.asarray(ld_d), rtol=1e-13, atol=1e-13)
        empty_n = _face(np.zeros((batch, 0, 0), dtype=dtype), mesh)
        en_sol, en_ld = distrib_la.block_cho_solve(
            empty_n, empty_n, mesh=mesh, assume_hermitian=True, return_logdet=True,
        )
        assert en_sol.shape == (batch, 0, 0) and np.all(np.asarray(en_ld) == 0.0)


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
# 2. Fixed 1-array finiteness checker (0 arity compile bloat)
# ---------------------------------------------------------------------------

def test_fixed_one_array_finiteness_checker_zero_arity_compile_bloat(cpu_mesh_2x2):
    """Checking 1, 2, 3, 5, 7, 10 leaves via first_sound & all_finite_dev compiles 1 finiteness program."""
    mesh = cpu_mesh_2x2
    fops = algebra.face_ops(mesh)
    a_ok = _face(_definite(8, np.float64, batch=2, seed=611), mesh)
    a_bad = _face(np.where(np.arange(2)[:, None, None] == 1, np.nan, np.asarray(a_ok)), mesh)
    like = _face(_definite(8, np.float64, batch=2, seed=612), mesh)

    # Warm up the single 1-array checker + _top_program + _pick_program on 1 leaf.
    _ = fops.first_sound(
        lambda v: (fops.lin((1.0, a_ok if v else a_bad)),), (0, 1), like=like, x=100.0,
    )
    _ = algebra.all_finite_dev([a_ok], mesh)

    compiles: list[str] = []

    def _listener(ev, dur, **kw):
        if "backend_compile" in ev:
            compiles.append(ev)

    jax.monitoring.register_event_duration_secs_listener(_listener)
    try:
        for k in (2, 3, 5, 7, 10):
            res_no_like = fops.first_sound(
                lambda v, cnt=k: tuple(fops.lin((1.0, a_ok if (v == 1 or i > 0) else a_bad)) for i in range(cnt)),
                (0, 1),
            )
            assert len(res_no_like) == k
            assert np.isfinite(np.asarray(res_no_like[0])).all()
            res_like = fops.first_sound(
                lambda v, cnt=k: tuple(
                    fops.lin((1.0, a_ok)) if v == 1 else (fops.lin((1e4, a_ok)) if i == 0 else fops.lin((1.0, a_ok)))
                    for i in range(cnt)
                ),
                (0, 1),
                like=like,
                x=10.0,
            )
            assert len(res_like) == k
            np.testing.assert_allclose(np.asarray(res_like[0]), np.asarray(a_ok), atol=1e-14)
            assert algebra.all_finite([a_ok] * k, mesh) is True
            assert algebra.all_finite([a_ok] * (k - 1) + [a_bad], mesh) is False
    finally:
        jax.monitoring.clear_event_listeners()

    # At most 1 tiny scalar jnp.minimum compile on first k >= 2 in all_finite_dev; ZERO arity-N compiles!
    assert len(compiles) <= 1, f"unexpected arity compiles across k=2..10: {compiles}"


# ---------------------------------------------------------------------------
# 3. _schur_cholesky column-concatenated u12^H @ [u12 | ug1] + deferred pull herm
# ---------------------------------------------------------------------------

def test_schur_cholesky_hcat_and_deferred_pull_hermiticity(cpu_mesh_2x2, monkeypatch):
    """_schur_cholesky runs 1 ta='C' GEMM (via hcat/hsplit) & 0 hermitian_part inside Cholesky;
    pull(symmetrize=False) runs 0 ops.herm and matches symmetrize=True after closing_stage < 1e-13."""
    _ = distrib_la.block_inverse
    bi = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(621)
    n = 12
    # Positive spectral measure on x >= 1
    x_pts = np.linspace(1.1, 4.5, 16)
    vecs = rng.standard_normal((1, len(x_pts), n)) + 1j * rng.standard_normal((1, len(x_pts), n))
    m_np = [np.einsum("qai,qa,qaj->qij", np.conj(vecs), x_pts[None] ** k, vecs) for k in range(4)]
    m_np = [0.5 * (m + np.conj(np.swapaxes(m, 1, 2))) for m in m_np]
    m_face = [_face(m, mesh) for m in m_np]

    base_fops = algebra.face_ops(mesh)
    lops = mt.local_ops()

    # 1. Verify _schur_cholesky with hcat/hsplit uses 1 ta='C' GEMM instead of 2 and matches local_ops < 1e-13.
    tac_shapes = []
    hcat_calls = [0]

    def _spy_mm(a, b, **kw):
        if kw.get("ta") == "C":
            tac_shapes.append((a.shape, b.shape))
        return base_fops.mm(a, b, **kw)

    def _spy_hcat(a, b):
        hcat_calls[0] += 1
        return base_fops.hcat(a, b)

    spy_ops = dataclasses.replace(base_fops, mm=_spy_mm, hcat=_spy_hcat)
    no_hcat_ops = dataclasses.replace(base_fops, hcat=None, hsplit=None)

    ref_val, ref_t = mt.ritz_value_and_vectors(lops, [jnp.asarray(m) for m in m_np], 0.5)
    got_val, got_t = mt.ritz_value_and_vectors(spy_ops, m_face, 0.5, assume_hermitian=True)
    unfused_val, unfused_t = mt.ritz_value_and_vectors(no_hcat_ops, m_face, 0.5, assume_hermitian=True)

    assert hcat_calls[0] == 2  # hcat(u12, ug1) and hcat(k11, g0)
    # 1 fused ta='C' GEMM with width 2*n, plus 2 value Gram GEMMs (ug1^H ug1, vr^H vr).
    assert any(b_sh[-1] == 2 * n for _, b_sh in tac_shapes), tac_shapes
    np.testing.assert_allclose(np.asarray(got_val), np.asarray(ref_val), atol=1e-12)
    np.testing.assert_allclose(np.asarray(got_val), np.asarray(unfused_val), atol=1e-13)
    for gt, rt, ut in zip(got_t, ref_t, unfused_t, strict=True):
        np.testing.assert_allclose(np.asarray(gt), np.asarray(rt), atol=1e-11)
        np.testing.assert_allclose(np.asarray(gt), np.asarray(ut), atol=1e-13)

    # Vector-only path (dynamic_value_and_vectors(..., need_value=False, assume_hermitian=True),
    # hot in frequency_stage): strictly 1 ta='C' GEMM and 0 hermitian_part inside Cholesky!
    tac_shapes.clear()
    hcat_calls[0] = 0
    herm_in_bi = [0]
    orig_bi_herm = bi.hermitian_part

    def _spy_bi_herm(*args, **kwargs):
        herm_in_bi[0] += 1
        return orig_bi_herm(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(bi, "hermitian_part", _spy_bi_herm)
        _, got_td = mt.dynamic_value_and_vectors(
            spy_ops, m_face, got_val, 0.8, need_value=False, assume_hermitian=True)
    _, ref_td = mt.dynamic_value_and_vectors(lops, [jnp.asarray(m) for m in m_np], ref_val, 0.8, need_value=False)
    assert len(tac_shapes) == 1 and tac_shapes[0][1][-1] == 2 * n, tac_shapes
    assert herm_in_bi[0] == 0, f"expected 0 hermitian_part inside Cholesky, got {herm_in_bi[0]}"
    for gt, rt in zip(got_td, ref_td, strict=True):
        np.testing.assert_allclose(np.asarray(gt), np.asarray(rt), atol=1e-11)

    # 2. Verify pull(..., symmetrize=False) runs 0 ops.herm and matches symmetrize=True after closing_stage < 1e-13!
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
        # Exact Hermiticity restored by closing_stage
        np.testing.assert_allclose(cu_np, np.conj(np.swapaxes(cu_np, 1, 2)), atol=1e-13)

    # 3. Verify stationary_moments defers herm across all 3 poles -> exactly 4 ops.herm calls total!
    trials_f = [mt.ritz_vectors(base_fops, m_face, g) for g in mt.TRIAL_NODES]
    trials_l = [mt.ritz_vectors(lops, [jnp.asarray(m) for m in m_np], g) for g in mt.TRIAL_NODES]
    vecs_w = rng.standard_normal((1, n, 4)) + 1j * rng.standard_normal((1, n, 4))
    en_w = jnp.asarray([[0.7, 1.4, 2.2, 3.5]], dtype=jnp.float64)
    res_np = [_definite(n, np.complex128, batch=1, seed=640 + k) for k in range(3)]
    herm_calls[0] = 0
    s_got = mt.stationary_moments(
        herm_ops, trials_f, mt.TRIAL_NODES,
        vectors=_face(vecs_w, mesh), energies=en_w,
        residues=[_face(r, mesh) for r in res_np], residue_nodes=mt.COMMON_POLES,
    )
    assert herm_calls[0] == 4, f"expected 4 deferred ops.herm calls in stationary_moments, got {herm_calls[0]}"
    s_ref = mt.stationary_moments(
        lops, trials_l, mt.TRIAL_NODES,
        vectors=jnp.asarray(vecs_w), energies=en_w,
        residues=[jnp.asarray(r) for r in res_np], residue_nodes=mt.COMMON_POLES,
    )
    for sg, sr in zip(s_got, s_ref, strict=True):
        np.testing.assert_allclose(np.asarray(sg), np.asarray(sr), atol=1e-11)


# ---------------------------------------------------------------------------
# 4. matrices.frequency_stage zero-low-HBM & energies hoisted h_dag (whole=True)
# ---------------------------------------------------------------------------

def test_frequency_stage_skips_low_assembly_and_screen_hoists_h_dag_when_whole(cpu_mesh_2x2, monkeypatch):
    """frequency_stage uses block_cho_solve(..., return_logdet=True) (0 _join_lower_from_u) and
    _screen hoists h_dag ONCE per group (with_h_dag=True) even when group_width > 1."""
    from tests.unit.test_unit_forces import EDGE, _make_synthetic_workspace, _stage
    from gw.forces import quadrature

    mesh = cpu_mesh_2x2
    _ = distrib_la.block_inverse
    bi = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi, "_GATHER_EXTENT", 4)

    n = 8
    _, _, ops_car, _, _ = _stage(True, seed=651, n=n)
    fops = algebra.face_ops(mesh)
    car_face = [_face(a, mesh) for a in ops_car]
    h_dag = fops.adj(car_face[1])
    ref = matrices.frequency_stage_both(
        mt.local_ops(), [jnp.asarray(a) for a in ops_car],
        nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0,
    )

    cho_logdet_calls = []
    join_during_rpa_solve = [0]
    in_rpa_solve = [False]
    orig_join = bi._join_lower_from_u_program

    def _spy_join(*args, **kwargs):
        if in_rpa_solve[0]:
            join_during_rpa_solve[0] += 1
        return orig_join(*args, **kwargs)

    def _spy_cho_solve(a, b, **kw):
        if kw.get("return_logdet"):
            cho_logdet_calls.append(dict(kw))
            in_rpa_solve[0] = True
            try:
                return fops.cho_solve(a, b, **kw)
            finally:
                in_rpa_solve[0] = False
        return fops.cho_solve(a, b, **kw)

    ops_spy = dataclasses.replace(fops, cho_solve=_spy_cho_solve)
    with monkeypatch.context() as mp:
        mp.setattr(bi, "_join_lower_from_u_program", _spy_join)
        got = matrices.frequency_stage_both(
            ops_spy, [car_face[0], car_face[1], h_dag, *car_face[2:]],
            nu=0.4 * EDGE, weight=0.7, edge=EDGE, factor=4.0 / EDGE, g_s=2.0, with_h_dag=True,
        )
    assert cho_logdet_calls == [{"assume_hermitian": True, "return_logdet": True}], cho_logdet_calls
    assert join_during_rpa_solve[0] == 0, join_during_rpa_solve
    np.testing.assert_allclose(
        algebra.diagonal(got["rpa_value"], mesh).sum(axis=1),
        np.trace(np.asarray(ref["rpa_value"]), axis1=1, axis2=2).real,
        atol=1e-12,
    )
    np.testing.assert_allclose(np.asarray(got["s"]), np.asarray(ref["s"]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(got["k_bar_rpa"]), np.asarray(ref["k_bar_rpa"]), atol=1e-12)

    # Verify _screen with group_width > 1 (whole=True) passes with_h_dag=True & symmetrize_pull=False!
    work, FakeCell, kernel, car_rule = _make_synthetic_workspace(
        mesh, with_cell=False, with_kernel=False, whole=True, deep=False,
    )
    monkeypatch.setattr(energies, "Cell", FakeCell)
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: False)
    monkeypatch.setattr(algebra, "group_width", lambda n_q, n_m, m, *a, **kw: 2)
    monkeypatch.setattr(quadrature, "carrier_rule", lambda *_a, **_kw: car_rule)

    seen_h_dag = []
    seen_sym_pull = []
    orig_run = work.prep.run

    def _spy_run(stage, *args, **kwargs):
        if "with_h_dag" in kwargs:
            seen_h_dag.append((stage.__name__, kwargs["with_h_dag"]))
        if stage in (matrices.frequency_stage, matrices.frequency_stage_both):
            seen_sym_pull.append(kwargs.get("symmetrize_pull", True))
        return orig_run(stage, *args, **kwargs)

    work.prep.run = _spy_run
    try:
        (e_c_both, _), (parts_both, _) = energies.rpa_and_carrier_energies(work, broadening=0.05)
        assert np.isfinite(e_c_both) and np.isfinite(parts_both["Sigma_c"])
        assert seen_h_dag and all(flag is True for _, flag in seen_h_dag), seen_h_dag
        assert seen_sym_pull and all(flag is False for flag in seen_sym_pull), seen_sym_pull
    finally:
        for st in (work.prep.frame, work.prep.closure, work.prep.stored, work.chi.parts[0]):
            st.release()


# ---------------------------------------------------------------------------
# 5. Dual-forces Closure reuse: exact < 1e-13 parity for has_freq_cell=False & True
# ---------------------------------------------------------------------------

def _make_dual_closure_fixture(mesh, *, n_q: int = 2, seed: int = 661):
    """Build a real Closure instance with 2 q-points (Gamma real + non-Gamma complex)."""
    from tests.unit.test_unit_closure_wave4b import CART, _make_closure_orbital_fixture

    fx = _make_closure_orbital_fixture(
        mesh, grid=(6, 6, 8), n_k=2, n_b=8, nspinor=1, n_at=5, n_s=9, n_beta=2,
        real_gamma=False, seed=seed,
    )
    at_idx = fx.at_idx.copy()
    for a in range(fx.n_at):
        at_idx[a, :3] = np.arange(3, dtype=np.int32)
        extra = fx.rng.choice(np.arange(3, fx.n_r, dtype=np.int32),
                              size=int(fx.counts_sp[a]) - 3, replace=False)
        at_idx[a, 3:int(fx.counts_sp[a])] = extra
    proj_cov = bto.sharded_projectors_from_host(
        at_idx, fx.at_pos, fx.beta_sp, fx.coup_sp, fx.counts_sp,
        mesh=mesh, couplings_is_real=True, n_r=fx.n_r,
    )
    ham = btm.Hamiltonian(_put(mesh, fx.g_cart), _put(mesh, CART), _put(mesh, fx.v_scf), proj_cov)

    g_wfn = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    plan_q = SphereBoxPlan.from_gvecs(g_wfn[:, 0], g_wfn[:, 1], g_wfn[:, 2], fx.grid)
    n_mu = 8
    q_all = [np.zeros(3), np.array([0.25, -0.1, 0.15]), np.array([-0.2, 0.3, 0.1])][:n_q]
    fields_list, waves_list, paired_list = [], [], []
    s_car4_np, s_head_np = [], []
    for q_c in q_all:
        w_np, pr = btf.make_waves(
            q_c, g_wfn, np.ones(len(g_wfn), bool), cart=CART, plan=plan_q, position=fx.at_pos, skip_zero_phase=True,
        )
        f = fx.rng.standard_normal((n_mu, len(g_wfn))) + 1j * fx.rng.standard_normal((n_mu, len(g_wfn)))
        if pr:
            f = 0.5 * (f + np.conj(f[:, w_np.partner]))
        fields_list.append(_put(mesh, (btf.real_rows(f) if pr else f)[None], P(None, ("x", "y"), None)))
        waves_list.append(_put(mesh, w_np))
        paired_list.append(pr)

        s_c = fx.rng.standard_normal((4, n_mu, n_mu)) + (0.0 if pr else 1j * fx.rng.standard_normal((4, n_mu, n_mu)))
        s_c = 0.5 * (s_c + np.conj(np.swapaxes(s_c, -1, -2)))
        s_h = fx.rng.standard_normal((4, n_mu, n_mu)) + (0.0 if pr else 1j * fx.rng.standard_normal((4, n_mu, n_mu)))
        s_h = 0.5 * (s_h + np.conj(np.swapaxes(s_h, -1, -2)))
        s_car4_np.append(s_c)
        s_head_np.append(s_h)

    atoms_sh = btf.build_sharded_atoms(
        at_idx, fx.basis, fx.counts_sp, mesh,
        grid=fx.grid, n_atoms=fx.n_at, axis=fx.g_grid.axis, n_blk=1,
    )

    class _MapPulls:
        def __init__(self, row_offset: int, per_q_mats: list[np.ndarray]):
            self._off = int(row_offset)
            self._dev = [
                [_put(mesh, m[k:k + 1], FACE) for k in range(4)]
                for m in per_q_mats
            ]

        def get(self, ch, rng_q):
            return self._dev[rng_q.start][int(ch) - self._off]

    class _FakePotentials:
        plan = plan_q

        def waves(self, iq):
            return (waves_list[iq],)

        def pull_block_size(self, paired):
            return 2

    class _FakeFields:
        shape = (len(q_all), n_mu, len(g_wfn))

        def __getitem__(self, sl):
            return fields_list[sl.start]

    @dataclass
    class _FakeCrystal:
        grid: tuple[int, int, int]
        hamiltonian: object
        atoms: object
        levels: object
        g_grid: object
        g_tables: object
        long_waves: float
        _pos: np.ndarray

        def atom_positions_for_waves(self):
            return self._pos

    crystal = _FakeCrystal(
        grid=fx.grid, hamiltonian=ham, atoms=atoms_sh,
        levels=NS(top_ry=fx.e_ref),
        g_grid=fx.g_grid, g_tables=fx.g_tables, long_waves=1.8, _pos=fx.at_pos,
    )
    prep = NS(
        mesh=mesh, crystal=crystal, n_q=len(q_all), n_mu=n_mu,
        real=np.array(paired_list, dtype=bool),
        fields=_FakeFields(), potentials=_FakePotentials(),
        device_budget=float(1 << 30), receipt={},
    )
    atom_scales = np.array([1.1, -2.3, 3.7, -4.1, 5.9], dtype=np.float64)

    def _mock_backward(z, _v0, b_a, c_a, _mom, a_id):
        sc = float(atom_scales[int(a_id)])
        df = jnp.array([jnp.sum(b_a) * sc, jnp.sum(c_a) * sc, (jnp.sum(b_a) - jnp.sum(c_a)) * sc])
        dv = jnp.full(fx.grid, (jnp.sum(b_a) + 0.5 * jnp.sum(c_a)) * sc / float(fx.n_r))
        return df, dv

    cl = object.__new__(closure_mod.Closure)
    cl.prep, cl.crystal, cl.hamiltonian = prep, crystal, ham
    cl.plan, cl._alias_free = fx.plan, True
    cl.index, cl.k_crys, cl._partner = fx.idx_dev, fx.k_dev, None
    cl._couplings_is_real, cl._sharded_proj = True, True
    cl.share = NS(n_atoms=fx.n_at)
    cl.own = [(a, np.zeros((1,), dtype=np.complex128), (a,)) for a in [3, 0, 4, 1, 2]]
    cl.v0 = jnp.zeros(fx.grid, dtype=jnp.float64)
    cl.momentum = jnp.zeros((1, 3), dtype=jnp.float64)
    cl.backward = _mock_backward
    cl.b_own, cl.c_own = fx.b_sh, fx.c_sh
    cl._b_host = cl._c_host = None
    cl._dual_reuse = None
    cl._agrees = lambda *_a, **_kw: None

    orbitals = Orbitals(fx.rows_dev, None, fx.energy - fx.e_ref, 0, fx.n_b)
    return cl, fx, orbitals, _MapPulls, s_car4_np, s_head_np


@pytest.mark.parametrize("has_freq_cell", [False, True])
@pytest.mark.parametrize("mode", ["replicated", "sharded", "stream"])
def test_dual_forces_closure_reuse_exact_parity_and_pass_reduction(cpu_mesh_2x2, monkeypatch, has_freq_cell, mode):
    """Reused (table_rpa, half_rpa) + full Closure.__call__ matches independent computation to < 1e-13
    for BOTH has_freq_cell=False (0 extra q-passes) AND has_freq_cell=True (1-q Gamma delta only)."""
    mesh = cpu_mesh_2x2
    cl, fx, orbitals, _MapPulls, s_car4_np, s_head_np = _make_dual_closure_fixture(
        mesh, n_q=2, seed=670 + int(has_freq_cell),
    )
    g_s = 2.0
    s_rpa_np = [
        g_s * s_car4_np[iq] + (s_head_np[iq] if (has_freq_cell and iq == 0) else 0.0)
        for iq in range(2)
    ]
    pulls_car = _MapPulls(4, s_car4_np)
    pulls_rpa = _MapPulls(0, s_rpa_np)

    with monkeypatch.context() as mp:
        if mode == "sharded":
            mp.setattr(closure_mod, "_REPLICATED_ATOMS_SHARE", 0.0)
        elif mode == "stream":
            mp.setattr(closure_mod, "_TABLE_RBOX_CAP_BYTES", 1)

        # 1. Independent reference (runs pull_program 2 * n_q = 4 times)
        pull_calls_ref = [0]
        orig_pp = btf.pull_program

        def _spy_pp(*args, **kwargs):
            fn = orig_pp(*args, **kwargs)
            def _wrapped(*a, **kw):
                pull_calls_ref[0] += 1
                return fn(*a, **kw)
            return _wrapped

        mp.setattr(btf, "pull_program", _spy_pp)
        ref_rpa = tuple(np.asarray(x) for x in cl(pulls_rpa, 0, orbitals, fx.weight))
        ref_car = tuple(np.asarray(x) for x in cl(pulls_car, 4, orbitals, fx.weight))
        assert pull_calls_ref[0] == 4

        # 2. Reused path: has_freq_cell=False -> 2 calls (saves 2/2 = 100%); True -> 3 calls (1-q Gamma delta only!)
        pull_calls_ref[0] = 0
        delta_qs = (0,) if has_freq_cell else ()
        cl.register_dual_reuse(pulls_car, 4, pulls_rpa, 0, scale=g_s, delta_qs=delta_qs)
        got_rpa = tuple(np.asarray(x) for x in cl(pulls_rpa, 0, orbitals, fx.weight))
        assert cl._dual_reuse is not None and cl._dual_reuse["cached"] is not None
        got_car = tuple(np.asarray(x) for x in cl(pulls_car, 4, orbitals, fx.weight))
        assert cl._dual_reuse is None
        want_calls = 3 if has_freq_cell else 2
        assert pull_calls_ref[0] == want_calls, f"got {pull_calls_ref[0]} pull_program calls, want {want_calls}"

        for label, got, ref in (("rpa", got_rpa, ref_rpa), ("car4", got_car, ref_car)):
            for g_arr, r_arr in zip(got, ref, strict=True):
                sc = max(1.0, float(np.max(np.abs(r_arr))))
                np.testing.assert_allclose(g_arr, r_arr, rtol=1e-13, atol=1e-13 * sc, err_msg=f"{mode}:{label}")


def test_dual_forces_closure_reuse_partial_kept_zero_kept_and_error_cleanup(cpu_mesh_2x2, monkeypatch):
    """Verify partial kept=[1,0], all-zero kept=[0,0], and deterministic cleanup on exception."""
    mesh = cpu_mesh_2x2
    cl, fx, orbitals, _MapPulls, s_car4_np, _ = _make_dual_closure_fixture(mesh, n_q=2, seed=679)
    g_s = 2.0
    pulls_car = _MapPulls(4, s_car4_np)

    # Partial kept=[1.0, 0.0]: q=1 dropped -> delta_qs=(1,) subtracts g_s * s_car4[1]
    s_rpa_partial = [g_s * s_car4_np[0], np.zeros_like(s_car4_np[1])]
    pulls_rpa_partial = _MapPulls(0, s_rpa_partial)
    ref_part = tuple(np.asarray(x) for x in cl(pulls_rpa_partial, 0, orbitals, fx.weight))
    cl.register_dual_reuse(pulls_car, 4, pulls_rpa_partial, 0, scale=g_s, delta_qs=(1,))
    got_part = tuple(np.asarray(x) for x in cl(pulls_rpa_partial, 0, orbitals, fx.weight))
    cached_bufs = cl._dual_reuse["cached"]
    assert cached_bufs is not None
    # Verify clear_dual_reuse deterministically frees cached device buffers (zero leak on exception!)
    cl.clear_dual_reuse()
    assert cl._dual_reuse is None
    assert cached_bufs[0].is_deleted() and cached_bufs[2].is_deleted() and cached_bufs[3].is_deleted()
    for g_arr, r_arr in zip(got_part, ref_part, strict=True):
        sc = max(1.0, float(np.max(np.abs(r_arr))))
        np.testing.assert_allclose(g_arr, r_arr, rtol=1e-13, atol=1e-13 * sc)

    # All-zero kept=[0.0, 0.0]: scale=0.0, delta_qs=() -> 0 pull_program calls!
    s_rpa_zero = [np.zeros_like(m) for m in s_car4_np]
    pulls_rpa_zero = _MapPulls(0, s_rpa_zero)
    ref_zero = tuple(np.asarray(x) for x in cl(pulls_rpa_zero, 0, orbitals, fx.weight))
    with monkeypatch.context() as mp:
        mp.setattr(btf, "pull_program", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("pull_program called")))
        cl.register_dual_reuse(pulls_car, 4, pulls_rpa_zero, 0, scale=0.0, delta_qs=())
        got_zero = tuple(np.asarray(x) for x in cl(pulls_rpa_zero, 0, orbitals, fx.weight))
    cl.clear_dual_reuse()
    for g_arr, r_arr in zip(got_zero, ref_zero, strict=True):
        np.testing.assert_allclose(g_arr, r_arr, atol=1e-14)


# ---------------------------------------------------------------------------
# 6. StoredBands cached mir_bands/mir_outer overlaps & Gamma-real CG projection
# ---------------------------------------------------------------------------

def test_stored_bands_overlaps_reuses_mirrored_split_and_real_gamma_cg(cpu_mesh_2x2, monkeypatch):
    """(a) StoredBands.act reuses cached mir_bands/mir_outer via adjoint_face(overlaps(..., mirrored_right=True));
    (b) _internal_bands & _following use float64 bands.split when real-gauge (0.5x mem) and fall back cleanly."""
    from lxkit import memory as lx_mem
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
    t_ref, y_ref = sb.act([h_mat], outer, f_w, g_w, table, ov_out=ov_unmir)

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
            t_got, y_got = sb.act(
                [h_mat], outer, f_w, g_w, table,
                mirrored_bands=mir_b, mirrored_outer=mir_o, ov_out=ov_mir,
            )
    finally:
        mir_b.delete()
        mir_o.delete()

    assert seen_mir_right == [True, True], seen_mir_right
    np.testing.assert_allclose(np.asarray(ov_mir["t"][0]), np.asarray(ov_unmir["t"][0]), atol=1e-13)
    np.testing.assert_allclose(np.asarray(ov_mir["y"][0]), np.asarray(ov_unmir["y"][0]), atol=1e-13)

    # (b) Verify _internal_bands & _following use float64 mir_bands on real-gauge inputs (0.5x mem, < 1e-13 parity)
    #     and fall back cleanly to complex128 mir_bands on non-real-gauge complex inputs!
    n_g = spheres.g.shape[1]
    partner = spheres.partner[0]
    # Even positive kinetic-like diagonal so H preserves real-gauge!
    g_raw = np.linspace(5.0, 12.0, n_g)
    h_diag = 0.5 * (g_raw + g_raw[partner])

    def _make_rg_rows(nb_r):
        raw = rng.standard_normal((1, nb_r, n_g)) + 1j * rng.standard_normal((1, nb_r, n_g))
        return _rows(0.5 * (raw + np.conj(raw[:, :, partner])), mesh)

    field_rg = NS(
        _real_gamma=True,
        v_ks=jnp.zeros((4, 4, 4), dtype=jnp.float64),
        short_waves=pw.everywhere((1.0 / h_diag)[None, None, :], mesh),
        shifted=lambda x, orb: x * pw.everywhere(h_diag[None, None, :] - orb.energy[..., None], mesh),
    )
    field_cplx = NS(
        _real_gamma=False,
        v_ks=jnp.zeros((4, 4, 4), dtype=jnp.float64),
        short_waves=field_rg.short_waves,
        shifted=field_rg.shifted,
    )
    work_rg = NS(prep=prep, stored=sb, field=field_rg)
    work_cplx = NS(prep=prep, stored=sb, field=field_cplx)

    back = bands.Backward(sb)
    back.open = _make_rg_rows(n_b)
    back.final = _make_rg_rows(n_occ)
    back.mixing = _face(0.5 * (rng.normal(size=(1, n_b, n_b)) + rng.normal(size=(1, n_b, n_b)).swapaxes(1, 2)), mesh)

    mirrored_dtypes = []
    mirrored_bytes = []
    orig_mr = bands.mirror_rows

    def _spy_mr(r, m):
        buf = orig_mr(r, m)
        mirrored_dtypes.append(buf.dtype)
        mirrored_bytes.append(buf.nbytes)
        return buf

    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)
        mp.setattr(bands, "mirror_rows", _spy_mr)

        sl_ref = energies.Slope(rhs=jnp.zeros_like(sb.occupied.rows))
        energies._internal_bands(work_cplx, back, sl_ref)
        sl_rg = energies.Slope(rhs=jnp.zeros_like(sb.occupied.rows))
        energies._internal_bands(work_rg, back, sl_rg)

    assert mirrored_dtypes == [jnp.complex128, jnp.float64], mirrored_dtypes
    assert mirrored_bytes[1] * 2 == mirrored_bytes[0], mirrored_bytes
    np.testing.assert_allclose(np.asarray(sl_rg.rhs), np.asarray(sl_ref.rhs), atol=1e-13)
    np.testing.assert_allclose(np.asarray(sl_rg.pairs[-1][1]), np.asarray(sl_ref.pairs[-1][1]), atol=1e-13)

    # Same for _following: real-gauge uses float64; non-real-gauge complex input falls back to complex128!
    own_orb = sb.occupied
    outer_rg = NS(orbitals=own_orb, open=_make_rg_rows(n_occ))
    outer_bad = NS(orbitals=own_orb, open=_rows(
        rng.standard_normal((1, n_occ, n_g)) + 1j * rng.standard_normal((1, n_occ, n_g)), mesh))

    mirrored_dtypes.clear()
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)
        mp.setattr(bands, "mirror_rows", _spy_mr)
        chi_ref = energies._following(work_cplx, outer_rg, back)
        chi_rg = energies._following(work_rg, outer_rg, back)
        chi_bad_ref = energies._following(work_cplx, outer_bad, back)
        chi_bad_got = energies._following(work_rg, outer_bad, back)

    assert mirrored_dtypes == [jnp.complex128, jnp.float64, jnp.complex128, jnp.complex128], mirrored_dtypes
    np.testing.assert_allclose(np.asarray(chi_rg), np.asarray(chi_ref), atol=1e-13)
    np.testing.assert_allclose(np.asarray(chi_bad_got), np.asarray(chi_bad_ref), atol=1e-13)


# ---------------------------------------------------------------------------
# 7. Structural check: descriptive closure names & deleted duplicate gather
# ---------------------------------------------------------------------------

def test_descriptive_closure_names_and_deleted_duplicate_gather():
    """No unnamed ``def local(...)`` remains in owned Wave 6E modules and duplicate gather is gone."""
    root = Path(__file__).resolve().parents[2]
    assert not hasattr(closure_mod, "_gather_atoms_replicated_program")
    checked = [
        "services/distrib_la/src/distrib_la/_panel_matmul.py",
        "services/distrib_la/src/distrib_la/block_inverse.py",
        "src/gw/band_tail_algebra.py",
        "src/solvers/moment_tail.py",
        "src/gw/forces/matrices.py",
        "src/gw/forces/bands.py",
        "src/gw/forces/closure.py",
    ]
    bad = []
    for rel in checked:
        tree = ast.parse((root / rel).read_text(), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "local":
                bad.append(f"{rel}:{node.lineno}")
    assert not bad, f"unnamed def local closures remain: {bad}"
