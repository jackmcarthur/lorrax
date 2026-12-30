"""The pole fit's large matrices: one Gram tile, one solve in it, one support at a time.

- ``gram_tiles_program``/``face_even_members``: the Gram matrix written into the derivative
  product's tile is the assembled pencil's, for complex and for real-paired states;
- ``_face_reduce_even_compact`` around an in-place solver gives the same model;
- ``face_kept_subspace``: the large eigenvalues of a Gram matrix from products with it, its own
  measure of its error, and the eigensolver taking over where that is too large;
- the same iteration for the wide direction selections on the imaginary axis;
- the estimate of the fit against measured peaks.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)
FACE = P(None, "x", "y")


@pytest.fixture(scope="module")
def mesh():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 devices")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _hermitian(rng, nq, n, dtype):
    a = rng.standard_normal((nq, n, n))
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.standard_normal((nq, n, n))
    return (0.5 * (a + np.swapaxes(a.conj(), -1, -2))).astype(dtype)


# ---------------------------------------------------------------- the pencil's side


def _system(real, seed=11, b=2, n=16, k=10):
    """States of W(s) = B (s - L)^-1 B^H at two conjugate line pairs and two real nodes (one repeated, so
    that confluent blocks lie off the diagonal), an infinity block, and inert columns: real B for real pairs."""
    rng = np.random.default_rng(seed)
    lam = np.geomspace(0.4, 9.0, k)
    c = rng.standard_normal((b, n, k)) / np.sqrt(n)
    if not real:
        c = c + 1j * rng.standard_normal((b, n, k)) / np.sqrt(n)
    h = np.swapaxes(c.conj(), 1, 2)
    act = lambda f, q: (c * f) @ (h @ q)

    def directions(r, cplx):
        g = rng.standard_normal((b, n, r)) + (1j * rng.standard_normal((b, n, r)) if cplx else 0)
        return np.linalg.qr(g)[0]
    states = []
    for s, r in ((0.8 + 0.6j, 4), (1.7 + 0.3j, 2)):
        q = directions(r, True)
        o, d = act(1 / (s - lam), q), act(-1 / (s - lam) ** 2, q)
        states.append((s, q, o, d))
        if real:
            states.append((np.conj(s), q.conj(), o.conj(), d.conj()))
        else:
            sc = np.conj(s)
            states.append((sc, o, act(1 / (sc - lam), o), act(-1 / (sc - lam) ** 2, o)))
    for s, r in ((-0.35 + 0j, 4), (-0.35 + 0j, 2)):
        q = directions(r, not real)
        states.append((s, q, act(1 / (s - lam), q), act(-1 / (s - lam) ** 2, q)))
    zero = np.zeros((b, n, 2))
    states.append((-2.0 + 0j, zero, zero, zero))
    qi = directions(4, not real)
    return states, (qi, 0.5 * act(np.ones(k), qi), 0.5 * act(lam, qi)), lam, c


@pytest.mark.parametrize("density_gram", [False, True])
@pytest.mark.parametrize("real", [False, True])
def test_gram_matrix_in_the_derivative_tile_is_the_assembled_one(mesh, real, density_gram):
    from gw.tangential_execution import face_even_members
    from gw.tangential_pencil import (assemble_tangential_pencil, assemble_tangential_pencil_real_paired,
                                      col_norm2, real_pair_states)
    from gw.tangential_reduction import (_local_matmul, even_density_gram_weights,
                                         even_density_gram_weights_real_paired, even_members)
    states, infinity, _, _ = _system(real)
    live = np.tile(np.arange(20) < 18, (2, 1))                                  # the last state is inert
    dtype = np.float64 if real else np.complex128
    inf = tuple(np.asarray(a, dtype) for a in infinity)
    if real:
        q, o, d, sigma, omega, pair, live = real_pair_states(
            [(s, *(jnp.asarray(a, jnp.complex128) for a in t)) for s, *t in states], jnp.asarray(live))
        nodes = tuple(np.asarray(v) for v in (sigma, omega, pair))
    else:
        q, o, d = (np.concatenate([np.asarray(st[i], dtype) for st in states], -1) for i in (1, 2, 3))
        nodes = (np.concatenate([np.full((2, st[1].shape[-1]), st[0], np.complex128) for st in states], -1),)
    active = np.concatenate((np.asarray(live), np.ones((2, 4), bool)), -1)
    q, o, d = (np.asarray(a, dtype) for a in (q, o, d))
    f, r = q.shape[-1], 4

    # the reference: the assembled pencil on whole matrices, finite columns first
    qn2 = col_norm2(jnp.asarray(q))
    weights = None
    if density_gram:
        weights = (even_density_gram_weights_real_paired(*nodes, (jnp.asarray(o), None), active, q_norm2=qn2) if real
                   else even_density_gram_weights(jnp.asarray(nodes[0]), None, active, q_norm2=qn2))
    if real:
        pencil = assemble_tangential_pencil_real_paired(
            *map(jnp.asarray, (q, o, d)), tuple(map(jnp.asarray, inf)), sigma=nodes[0], omega=nodes[1], pair=nodes[2],
            matmul=_local_matmul, phase_weights=weights, q_norm2=qn2)
    else:
        pencil = assemble_tangential_pencil(
            [(jnp.asarray(nodes[0]), *map(jnp.asarray, (q, o, d)))], tuple(map(jnp.asarray, inf)),
            matmul=_local_matmul, need_h=False, phase_weights=weights, q_norm2=qn2)
    rounding = dict(points=jnp.asarray(nodes[0]), derivative_norm=jnp.linalg.norm(jnp.asarray(d), axis=-2), rows=16)
    ref = even_members(pencil, active, rounding=rounding, density_gram=density_gram, r_inf=r)

    put = lambda a: jax.device_put(a, NamedSharding(mesh, FACE))
    panels = [put(q), put(o), put(d)]
    given = list(panels)
    got = face_even_members(panels, tuple(map(put, inf)), nodes, active, mesh=mesh,
                            density_gram=density_gram, real_paired=real)
    assert panels == [] and given[1].is_deleted() and given[2].is_deleted()      # W Q and dW Q are spent
    # tile order on 2 ranks: [finite 0 | infinity 0 | finite 1 | infinity 1]
    at = np.concatenate([np.concatenate((np.arange(x * f // 2, (x + 1) * f // 2),
                                         f + np.arange(x * r // 2, (x + 1) * r // 2))) for x in range(2)])
    g_ref, g_got = np.asarray(ref["g_eq"]), np.asarray(got["g_eq"])
    assert g_got.dtype == dtype
    np.testing.assert_allclose(g_got, g_ref[:, at][:, :, at], atol=1e-13)
    np.testing.assert_allclose(g_got, np.swapaxes(g_got.conj(), 1, 2), atol=1e-14)
    np.testing.assert_allclose(np.asarray(got["output_eq"]), np.asarray(ref["output_eq"])[:, :, at], atol=1e-13)
    np.testing.assert_allclose(np.asarray(got["scale"]), np.asarray(ref["scale"])[:, at], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(got["g_inf"]), np.asarray(ref["g_inf"])[:, at], atol=1e-13)
    np.testing.assert_allclose(np.asarray(got["rounding_bound"]), np.asarray(ref["rounding_bound"]), rtol=1e-10)
    assert bool(np.all(np.asarray(got["diagonal_ok"])))


class _InPlace:
    """A plan that consumes its operand and returns the last columns only, as cuSOLVERMp's does."""

    batched_route = "backend_batched"

    def __init__(self, mesh):
        self.mesh, self.calls = mesh, []

    def solves_in_place(self, shape, dtype):
        return True

    def mesh_bytes(self, *_a):
        return 0

    def batched(self, a, *, cut, donate, last, reload):
        assert donate
        whole = np.asarray(a).copy()
        a.delete()
        self.calls.append((whole.shape, last))
        np.testing.assert_array_equal(np.asarray(reload()), whole)         # the host copy is the matrix
        w, v = np.linalg.eigh(0.5 * (whole + np.swapaxes(whole.conj(), 1, 2)))
        return (jax.device_put(w, NamedSharding(self.mesh, P())),
                jax.device_put(v[..., -last:], NamedSharding(self.mesh, FACE)))


@pytest.mark.parametrize("budget", [8, None])
def test_reduction_around_an_in_place_solver_gives_the_same_model(mesh, monkeypatch, budget):
    from gw import tangential_constructor as tc
    from gw.tangential_capacity import _local_eigenplan
    states, infinity, lam, c = _system(True, b=1)
    monkeypatch.setattr(tc, "_over_live_room", lambda *_a: True)            # and with the panels parked
    # The CPU backend's host copy is the device buffer itself; a real one survives the operand.
    from common import host_spill
    monkeypatch.setattr(host_spill, "_is_cpu_array", lambda _a: False)
    put = lambda a: jax.device_put(np.asarray(a, np.complex128), NamedSharding(mesh, FACE))
    wide = lambda a: np.pad(a, ((0, 0), (0, 0), (0, 4 - a.shape[-1]))) if a.shape[-1] < 4 else a
    counts = np.asarray([[st[1].shape[-1] for st in states[:-1]]])
    models = []
    for plan in (_InPlace(mesh), None):
        given = [(s, *(put(wide(a)) for a in t)) for s, *t in states[:-1]]
        st, inf, tables = tc.prepare_real_paired_face_round(
            given, tuple(put(a) for a in infinity), counts, [4] * 6, [4], 4, mesh=mesh,
            column_extent=lambda w: max(2, -(-int(w) // 2) * 2), consume=True)
        assert all(a.is_deleted() for a in given[0][1:])                    # a pair's complex panels are spent
        side = tables["active"].shape[-1]
        plans = (plan or _local_eigenplan(mesh, side), _local_eigenplan(mesh, side))
        model, *_ = tc._face_reduce_even_compact(
            st, inf, tables, mesh=mesh, eigh_plans=plans, width=1, keep_budget=budget, density_gram=True,
            consume_states=True, resolve_ritz_plan=lambda w: (_local_eigenplan(mesh, int(w)), None), min_side=0,
            real_paired=True)
        live = np.asarray(model[2])[0]
        models.append((np.asarray(model[1])[0][live], np.asarray(model[0])[0][:, live]))
        [np.asarray(a) for a in inf]                                        # the caller reads them again
        if plan is not None:
            assert plan.calls == [((1, side, side), side if budget is None else 8)]
    (p0, b0), (p1, b1) = models
    np.testing.assert_allclose(p0, p1, rtol=1e-10)
    np.testing.assert_allclose(b0 @ b0.T, b1 @ b1.T, atol=1e-11)
    if budget is None:
        np.testing.assert_allclose(p0, lam, rtol=1e-9)


# ---------------------------------------------------------------- the kept subspace by iteration


def _gram_with(lam, dtype, nq=1, seed=8):
    n = len(lam)
    basis = np.linalg.eigh(_hermitian(np.random.default_rng(seed), nq, n, dtype))[1]
    return (basis * lam) @ np.swapaxes(basis.conj(), 1, 2), basis


@pytest.mark.parametrize("dtype,nq", [(np.float64, 1), (np.complex128, 2)])
def test_iteration_finds_the_subspace_and_knows_what_it_missed(mesh, monkeypatch, dtype, nq):
    """Eigenvalues falling by e every eight, 24 of 96 kept from 32 columns: the reported errors are the true
    ones, of the worst kept eigenvalue and of all of them over the dropped weight, and G U is G on the
    vectors returned."""
    from gw import tangential_execution as te
    from gw.tangential_capacity import _local_eigenplan
    n, width = 96, 24
    lam = np.exp(-np.arange(n) / 8.0)
    g, basis = _gram_with(lam, dtype, nq)
    monkeypatch.setattr(te, "SUBSPACE_ERROR", 1.0)                       # one check: see what three products give
    monkeypatch.setattr(te, "SUBSPACE_PRODUCTS", 3)
    gram = jax.device_put(g, NamedSharding(mesh, FACE))
    gamma, u, gu, receipt = te.face_kept_subspace(
        gram, width, mesh=mesh, columns=32, cut=1e-8, eigh_plan=lambda m: _local_eigenplan(mesh, m))
    assert gram.is_deleted() and u.shape == gu.shape == (nq, n, width) and gamma.shape == (nq, n)
    assert receipt["columns"] == 32 and receipt["products"] == 3 and len(receipt["missed_weight"]) == 1
    gamma, u, gu = map(np.asarray, (gamma, u, gu))
    assert np.all(gamma[:, :n - 32] == 0) and np.all(np.diff(gamma, axis=-1) >= -1e-15)
    np.testing.assert_allclose(gu, g @ u, atol=1e-13)
    np.testing.assert_allclose(np.swapaxes(u.conj(), 1, 2) @ u, np.broadcast_to(np.eye(width), (nq, width, width)), atol=1e-12)
    true_loss = np.max((lam[:width].sum() - gamma[:, -width:].sum(axis=-1)) / (lam.sum() - gamma[:, -width:].sum(axis=-1)))
    assert 0 < true_loss < 0.05
    assert true_loss / 3 < receipt["missed_weight"][0] < 10 * true_loss
    true_error = np.max(lam[:width][::-1] / gamma[:, -width:] - 1)
    assert true_error / 3 < receipt["value_error"][0] < 10 * true_error
    outside = basis[..., :8] - u @ (np.swapaxes(u.conj(), 1, 2) @ basis[..., :8])
    # Two products on an orthonormal basis: what mixes lies at the cut, the eight largest are in to (l33/l8)^2.
    assert np.linalg.norm(outside, axis=1).max() < 3 * (lam[32] / lam[7]) ** 2


@pytest.mark.parametrize("dtype,decays", [(np.float64, (16,)), (np.float64, (8,)), (np.complex128, (3, 16))])
def test_iteration_counts_the_missing_products(mesh, monkeypatch, dtype, decays):
    """Eigenvalues falling by e every 3, 8 or 16, 24 of 96 kept from 32 columns: after three products and a
    check the missing ones come at once, fewer than powers of G need, and the result is as exact as it says."""
    from gw import tangential_execution as te
    from gw.tangential_capacity import _local_eigenplan
    monkeypatch.setattr(te, "SUBSPACE_PRODUCTS", 3)
    lam = np.exp(-np.arange(96) / np.asarray(decays, float)[:, None])
    g = np.concatenate([_gram_with(row, dtype, seed=i)[0] for i, row in enumerate(lam)])
    gamma, u, gu, receipt = te.face_kept_subspace(
        jax.device_put(g, NamedSharding(mesh, FACE)), 24, mesh=mesh, columns=32, cut=1e-14,
        eigh_plan=lambda m: _local_eigenplan(mesh, m))
    first, *_, final = receipt["value_error"]
    assert final <= te.SUBSPACE_ERROR < first
    np.testing.assert_allclose(np.asarray(gamma)[:, -24:], lam[:, 23::-1], rtol=2e-7)
    np.testing.assert_allclose(np.asarray(gu), g @ np.asarray(u), atol=1e-13)
    assert receipt["products"] < 3 + np.log(first / te.SUBSPACE_ERROR) * max(decays) / (2 * 8)


def test_iteration_leaves_a_spectrum_without_decay_to_the_eigensolver(mesh):
    """One check shows that no affordable number of products separates the kept values; the matrix is intact."""
    from gw import tangential_execution as te
    from gw.tangential_capacity import _local_eigenplan
    flat = _gram_with(np.linspace(1.0, 0.9, 96), np.float64)[0]
    gram = jax.device_put(flat, NamedSharding(mesh, FACE))
    gamma, u, gu, receipt = te.face_kept_subspace(
        gram, 24, mesh=mesh, columns=32, cut=1e-8, eigh_plan=lambda m: _local_eigenplan(mesh, m))
    assert gamma is None and u is None and gu is None
    assert receipt["products"] == te.SUBSPACE_PRODUCTS and len(receipt["value_error"]) == 1
    np.testing.assert_array_equal(np.asarray(gram), flat)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_deflation_takes_the_basis_in_pieces(mesh, monkeypatch, dtype):
    """24 orthonormal columns, the rows of 8 at a time on a rank: what is left of 16 others is orthogonal to all."""
    from gw import tangential_execution as te
    rng, put = np.random.default_rng(5), lambda a: jax.device_put(a, NamedSharding(mesh, FACE))
    draw = lambda k: (rng.normal(size=(2, 96, k)) + 1j * rng.normal(size=(2, 96, k))).astype(dtype) if dtype == np.complex128 \
        else rng.normal(size=(2, 96, k))
    q, c = np.linalg.qr(draw(24))[0], draw(16)
    monkeypatch.setattr(te, "DEFLATION_COLUMNS", 8)
    te._subspace_programs.cache_clear()
    try:
        left = np.asarray(te._subspace_programs(mesh).deflate(put(q), put(c)))
    finally:
        te._subspace_programs.cache_clear()
    np.testing.assert_allclose(left, c - q @ (np.swapaxes(q.conj(), 1, 2) @ c), atol=1e-13)
    np.testing.assert_allclose(np.swapaxes(q.conj(), 1, 2) @ left, 0, atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("apart", [0.0, 1e-8, 1e-10, 1e-14])
def test_nearly_dependent_columns_get_an_orthonormal_basis(mesh, dtype, apart):
    """Two of 32 columns repeat others up to ``apart``, one within its panel of 8 and one across panels. One pass
    leaves overlaps of rounding over ``apart``; the basis handed on is exact, zero where nothing is left."""
    from gw import tangential_execution as te
    rng, put = np.random.default_rng(7), lambda a: jax.device_put(a, NamedSharding(mesh, FACE))
    draw = lambda *k: rng.normal(size=k) + (1j * rng.normal(size=k) if dtype == np.complex128 else 0.0)
    y = draw(1, 96, 32).astype(dtype)
    for twin, column in ((6, 5), (20, 3)):
        y[..., twin] = y[..., column] + apart * draw(1, 96)
    run = te._subspace_programs(mesh)
    if apart == 1e-10:
        once = np.asarray(te._orthonormal_columns(put(y), run, 8))[0]
        assert abs(once.conj().T @ once - np.eye(32)).max() > 1e-9
    q, defect = te._orthonormal_basis(put(y), run, 8)
    q = np.asarray(q)[0]
    unit = np.linalg.norm(q, axis=0) > 0.5
    assert unit.sum() == (32 if apart > 1e-12 else 30)
    assert (defect > te.BASIS_DEFECT) == (apart > 1e-12)                # found, and only then done again
    np.testing.assert_allclose(q.conj().T @ q, np.diag(unit.astype(float)), atol=1e-13)
    np.testing.assert_allclose(q @ (q.conj().T @ y[0]), y[0], atol=1e-12)


def test_shifts_are_the_least_polynomial_that_suffices():
    from gw.tangential_execution import SUBSPACE_ERROR, _next_shifts
    x = np.linspace(0, 1, 2001)[:, None]
    for ratio, error in ((1.6, 5e-3), (3.0, 1e-4), (16.0, 5e-7), (1e9, 1e-3)):
        shifts = _next_shifts(np.array([error]), np.array([ratio]), np.array([1.0]))[:, 0]
        assert shifts[0] == 0 and np.all((shifts >= 0) & (shifts < 1))
        gain = lambda s: abs(np.prod(ratio - s) / np.abs(np.prod(x - s, axis=1)).max())
        assert gain(shifts) ** 2 >= 4 * error / SUBSPACE_ERROR
        assert len(shifts) == 1 or gain(shifts) > 1.5 ** (len(shifts) - 1) * ratio ** len(shifts)
    two = _next_shifts(np.array([5e-3, 0.0]), np.array([1.6, 0.0]), np.array([1.0, 0.0]))
    assert two.shape[1] == 2 and np.all(two[:, 1] == 0)                 # a zero matrix beside the real one
    assert _next_shifts(np.array([np.nan]), np.array([2.0]), np.array([1.0])) is None
    assert _next_shifts(np.array([1e-2]), np.array([1.0]), np.array([1.0])) is None


def test_where_the_iteration_applies():
    import distrib_la
    from gw.tangential_execution import kept_by_iteration
    grid = NS(shape=dict(x=4, y=4), size=16)
    whole, own = NS(batched_route="backend_batched"), NS(batched_route=distrib_la.ROUTE_BATCH_RESHARD)
    assert kept_by_iteration(grid, 52736, 15000, whole)
    assert kept_by_iteration(grid, 17408, 4800, own)                    # one matrix, fifteen idle devices
    assert not kept_by_iteration(grid, 17408, 4800, own, 16)            # a matrix for every device
    assert not kept_by_iteration(grid, 10752, 3072, whole)              # solved whole in seconds
    assert not kept_by_iteration(grid, 52736, 20000, whole)             # its block would pass half the side
    assert not kept_by_iteration(NS(shape=dict(x=1, y=1), size=1), 52736, 15000, whole)
    # P1-4: rectangular mesh and backend/requested='off' never enter face_kept_subspace.
    assert not kept_by_iteration(NS(shape=dict(x=2, y=4), size=8), 52736, 15000, whole)
    assert not kept_by_iteration(grid, 52736, 15000, NS(batched_route="backend_batched", backend="off"))
    assert not kept_by_iteration(grid, 52736, 15000, NS(batched_route="backend_batched", backend="native", requested="off"))


def test_p14_staged_eigh_library_guard_and_zero_gram_subspace(mesh, monkeypatch):
    """P1-4: staged_eigh checks distributed_backend_available & catches LibraryNotBuilt;
    face_kept_subspace guards trace==0 / dropped==0 against 0/0 NaN."""
    import distrib_la
    from lxkit import LibraryNotBuilt
    from gw import tangential_execution as te
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_recipe import CapacityLedger

    # 1. face_kept_subspace on all-zero Gram matrix: zero 0/0 NaN in receipt.
    zero_gram = jax.device_put(np.zeros((2, 16, 16), dtype=np.float64), NamedSharding(mesh, FACE))
    gamma, u, gu, receipt = te.face_kept_subspace(
        zero_gram, 4, mesh=mesh, columns=8, cut=1e-8,
        eigh_plan=lambda m: _local_eigenplan(mesh, m),
    )
    assert gamma is not None and u is not None and gu is not None
    assert all(np.isfinite(v) and v == 0.0 for v in receipt["value_error"])
    assert all(np.isfinite(v) and v == 0.0 for v in receipt["missed_weight"])
    assert np.isfinite(receipt["dropped_weight"]) and receipt["dropped_weight"] == 0.0

    # 2. staged_eigh uses distributed_backend_available and catches LibraryNotBuilt gracefully.
    ledger = CapacityLedger(NS(nk_tot=1, nspinor=1, n_rmu=128), mesh_xy=mesh, device_budget_bytes=4 << 30)
    monkeypatch.setattr(distrib_la, "distributed_backend_available", lambda *_a, **_kw: False)
    seen_avail = []
    orig_decide = distrib_la.decide_route

    def _spy_decide(*a, **kw):
        seen_avail.append(kw.get("whole_mesh_available"))
        return orig_decide(*a, **kw)

    monkeypatch.setattr(distrib_la, "decide_route", _spy_decide)
    plan_local = te.staged_eigh(mesh, (1, 16, 16), 0, ledger=ledger, live=(), label="p14", backend="auto")
    assert seen_avail == [False]
    assert plan_local.batched_route == distrib_la.ROUTE_BATCH_RESHARD

    # Force prefer_mesh_speed=True and verify LibraryNotBuilt from _mesh_eigh is caught cleanly.
    monkeypatch.setattr(distrib_la, "distributed_backend_available", lambda *_a, **_kw: True)
    monkeypatch.setattr(distrib_la, "decide_route", lambda *_a, **_kw: NS(local_batch=False, reason="forced"))
    monkeypatch.setattr(te, "_mesh_eigh", lambda *_a, **_kw: (_ for _ in ()).throw(LibraryNotBuilt("no lib")))
    plan_fb = te.staged_eigh(mesh, (1, 16, 16), 0, ledger=ledger, live=(), label="p14_lib", backend="auto")
    assert plan_fb.batched_route == distrib_la.ROUTE_BATCH_RESHARD



@pytest.mark.parametrize("accepted", [1e-7, -1.0])
def test_model_on_the_iterated_subspace_is_the_eigensolver_s(mesh, monkeypatch, accepted):
    """W has ten poles, the budget keeps twelve directions: both routes find the same ten, and so does the
    eigensolver that takes over when nothing is accepted."""
    from gw import tangential_constructor as tc, tangential_execution as te
    from gw.tangential_capacity import _local_eigenplan
    states, infinity, lam, _ = _system(True, b=1)
    put = lambda a: jax.device_put(np.asarray(a, np.complex128), NamedSharding(mesh, FACE))
    wide = lambda a: np.pad(a, ((0, 0), (0, 0), (0, 4 - a.shape[-1]))) if a.shape[-1] < 4 else a
    counts = np.asarray([[st[1].shape[-1] for st in states[:-1]]])
    monkeypatch.setattr(te, "SUBSPACE_ERROR", accepted)
    # No room beside the Gram matrix: the wide panels wait on a host that is not the device.
    from common import host_spill
    monkeypatch.setattr(host_spill, "_is_cpu_array", lambda _a: False)
    monkeypatch.setattr(tc, "_over_live_room", lambda *_a: True)
    models, solved = [], []

    class Watched:
        batched_route = "batch_reshard"

        def __init__(self, plan):
            self.plan = plan

        def solves_in_place(self, *_a):
            return False

        def batched(self, a, **kw):
            solved.append(a.shape[-1])
            return self.plan.batched(a, **kw)
    for iterate in (True, False):
        monkeypatch.setattr(te, "kept_by_iteration", lambda *_a, iterate=iterate: iterate)
        solved.clear()
        st, inf, tables = tc.prepare_real_paired_face_round(
            [(s, *(put(wide(a)) for a in t)) for s, *t in states[:-1]], tuple(put(a) for a in infinity), counts,
            [4] * 6, [4], 4, mesh=mesh, column_extent=lambda w: max(2, -(-int(w) // 2) * 2), consume=True)
        side, receipt = tables["active"].shape[-1], {}
        model, *_ = tc._face_reduce_even_compact(
            st, inf, tables, mesh=mesh, receipt=receipt, eigh_plans=(Watched(_local_eigenplan(mesh, side)),
                                                    _local_eigenplan(mesh, side)), width=1, keep_budget=12,
            density_gram=True, consume_states=True, min_side=0, real_paired=True,
            resolve_ritz_plan=lambda w: (_local_eigenplan(mesh, int(w)), None))
        assert solved == ([] if iterate and accepted > 0 else [side])
        assert ("kept_subspace" in receipt) == iterate
        [np.asarray(a) for a in inf]                                        # the caller reads them again
        live = np.asarray(model[2])[0]
        models.append((np.asarray(model[1])[0][live], np.asarray(model[0])[0][:, live]))
    (p0, b0), (p1, b1) = models
    np.testing.assert_allclose(p0, lam, rtol=1e-9)
    np.testing.assert_allclose(p0, p1, rtol=1e-9)
    np.testing.assert_allclose(b0 @ b0.T, b1 @ b1.T, atol=1e-10)


# ---------------------------------------------------------------- the directions of W on the imaginary axis


@pytest.mark.parametrize("accepted", [1e-7, -1.0])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_wide_directions_come_from_the_iteration_or_from_the_eigensolver(mesh, monkeypatch, dtype, accepted):
    """A fifth of the spectrum of -W, the last wanted eigenvalue double: twenty asked, twenty-one returned,
    the same span and values from the iteration as from the whole eigenproblem, W itself untouched."""
    from gw import tangential_directions as td, tangential_execution as te
    from gw.tangential_capacity import _local_eigenplan
    n, width = 96, 20
    lam = np.exp(-np.arange(n) / 4.0)
    lam[width] = lam[width - 1]
    g, basis = _gram_with(lam, dtype)
    w = jax.device_put(-g[:, None], NamedSharding(mesh, P(None, None, "x", "y")))
    monkeypatch.setattr(te, "SUBSPACE_ERROR", accepted)
    monkeypatch.setattr(te, "kept_by_iteration", lambda *_a: True)
    monkeypatch.setattr(te, "_mesh_eigh", lambda m, k, _b: _local_eigenplan(m, k))
    monkeypatch.setattr(td, "_subspace_face_bucket", lambda *_a, **_k: None)
    done, kept = [], te.face_kept_subspace

    def seen(*a, **k):
        out = kept(*a, **k)
        done.append(out[0] is not None)
        return out
    monkeypatch.setattr(te, "face_kept_subspace", seen)
    q, spectra = td.leading_response_directions(
        w, width, eigh_plan=_local_eigenplan(mesh, n), column_extent=lambda c: 4 * -(-int(c) // 4),
        multiplet_tol=1e-6, herm_sign=-1.0, min_extent=20)
    assert done == [accepted > 0]
    np.testing.assert_array_equal(np.asarray(w), -g[:, None])
    q, values = np.asarray(q)[0, 0], np.asarray(spectra[0][0])
    assert values.shape == (21,) and q.shape == (n, 24) and np.all(q[:, 21:] == 0)
    np.testing.assert_allclose(values, lam[:21], rtol=1e-6)
    q = q[:, :21]
    np.testing.assert_allclose(q.conj().T @ q, np.eye(21), atol=1e-12)
    top = basis[0][:, :21]
    np.testing.assert_allclose(np.linalg.svd(top.conj().T @ q, compute_uv=False), 1.0, atol=1e-6)


# ---------------------------------------------------------------- the estimate


def test_estimate_of_the_fit_is_what_the_runs_took(monkeypatch):
    """Allocator peaks of the reduction on four A100, float64: 39.1 GB with 28,000 points (side 73,728) and
    20.0 GB with 20,000 (side 52,736), both in the assembly. The plan, the sweep's ceiling and the ledger
    read the same figure."""
    from gw.screening import tangential_fit_bytes, tangential_stage4_ritz_1q_ws
    from gw.tangential_capacity import even_reduction_entries
    from gw.tangential_execution import face_reduction_bytes, staged_scalar_bytes
    from gw.tangential_recipe import ROLE_CODES
    from gw.tangential_screening import _tangential_stage4_peak_with_f
    gb = lambda entries: 8 * entries / 4 / 1e9
    assert gb(sum(even_reduction_entries(side=73728, packed=28000, infinity=3584, kept=22528))) == pytest.approx(39.1, rel=0.05)
    twenty = sum(even_reduction_entries(side=52736, packed=20000, infinity=2560, kept=15360))
    assert gb(twenty) == pytest.approx(20.0, rel=0.05)
    # the ledger's two rows of an even round
    stacks, ((side, gram), (kept, _)) = staged_scalar_bytes(
        parents=1, ranks=4, side=52736, carrier=15360, packed=20000, ordered=False, infinity_width=2560, item=8)
    beside = face_reduction_bytes(NS(shape=dict(x=2, y=2)), 1, rows=20000, side=52736, carrier=15360, ordered=False, item=8)
    assert (side, kept) == (52736, 15360) and gram == 2 * 52736 ** 2 and stacks + beside == pytest.approx(2 * twenty)
    # the plan, from the number of points alone: the root of V and the compact recipe's 2.625 N directions
    plan = tangential_fit_bytes(20000, 2, 2, n_q=1, trs_allowed=True)
    assert plan == pytest.approx(1.6e9 + 2 * twenty, rel=0.03)
    assert tangential_fit_bytes(20000, 2, 2, n_q=4, trs_allowed=True) == pytest.approx(1.6e9 + 4 * twenty, rel=0.03)
    assert tangential_fit_bytes(20000, 2, 2, n_q=1, trs_allowed=False) == tangential_stage4_ritz_1q_ws(20000, 2, 2)[1]
    # 16 GPUs: everything goes over the mesh, 5.7 GB measured with the root of V, and so with 50,000 points;
    # with 14,000 the Ritz problem, 11,264, runs whole on one of them, eight matrices there
    assert tangential_fit_bytes(20000, 4, 4, n_q=1, trs_allowed=True, room=58e9) == pytest.approx(5.7e9, rel=0.07)
    assert tangential_fit_bytes(14000, 4, 4, n_q=1, trs_allowed=True, room=58e9) == pytest.approx(64 * 11264 ** 2, rel=0.08)
    fifty = sum(even_reduction_entries(side=131250, packed=50000, infinity=6250, kept=37500))
    assert tangential_fit_bytes(50000, 4, 4, n_q=1, trs_allowed=True, room=58e9) == pytest.approx(2.5e9 + fifty / 2, rel=0.03)
    # a small pencil is solved whole: matrix, vectors and three more in float64
    r, small = tangential_stage4_ritz_1q_ws(4000, 2, 2, even=True, real=True)
    assert small > 5 * 2 * r * r
    # the run, from its recipe
    roles = [ROLE_CODES["line"]] * 14 + [ROLE_CODES["imaginary"]] * 3
    recipe = dict(census=dict(trs_allowed=True), role=np.array(roles), held=np.zeros(17, bool), distinct_id=np.arange(17),
                  line_direction_cap=1250, imaginary_width=5000, infinity_width=2500)
    mesh4 = NS(shape=dict(x=2, y=2), size=4, axis_names=("x", "y"))
    meta = NS(mu_basis=NS(n_packed=20000), nk_tot=1, tangential_recipe=recipe)
    monkeypatch.setattr("gw.screening.psi_face_bytes_per_rank", lambda *_a: 0.3e9)
    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: 62e9)
    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
    assert _tangential_stage4_peak_with_f(None, meta, mesh4) == pytest.approx(0.3e9 + 1.6e9 + plan, rel=0.05)
