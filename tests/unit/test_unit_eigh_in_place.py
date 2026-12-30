"""The whole-mesh eigh in its operand's own tiles (``Plan.batched(..., donate=True)``, cuSOLVERMp).

It returns the eigenvectors the caller keeps, in order, whatever the block size and the padding, and
solves again from the caller's copy when its check fails.
"""
from __future__ import annotations

import importlib
from functools import partial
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


@pytest.fixture
def raw_solver(mesh, monkeypatch):
    """cuSOLVERMp's in-place eigh as the library returns it: the operand's tile destroyed, and local
    row ``c mb + t`` of the raw vectors holding eigenvector ``(c p + y) mb + t``."""
    from distrib_la import _cusolvermp as mp, loader

    def ffi_call(target, _outputs, **_kw):
        assert target == mp._BATCHED_EIGH_DONATED_TARGET

        def solve(local_a, *, nq, n, mb, transpose_q, **_attrs):
            tile = int(local_a.shape[-1])
            whole = jax.lax.all_gather(jax.lax.all_gather(local_a, "y", axis=2, tiled=True), "x", axis=1, tiled=True)
            values, vectors = jnp.linalg.eigh(whole)
            slot = jnp.arange(tile)
            index = ((slot // mb) * 2 + jax.lax.axis_index("y")) * mb + slot % mb
            rows = jax.lax.dynamic_slice_in_dim(vectors, jax.lax.axis_index("x") * tile, tile, axis=1)
            q = jnp.take(rows, index, axis=2)
            return (values, q if transpose_q else jnp.swapaxes(q, 1, 2), jnp.zeros((nq,), jnp.int32),
                    jnp.zeros_like(local_a))
        return solve
    monkeypatch.setattr(loader, "has_target",
                        lambda t, _p: t in (mp._BATCHED_EIGH_TARGET, mp._BATCHED_EIGH_DONATED_TARGET))
    monkeypatch.setattr(loader, "get_lib", lambda _p: NS())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 77)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (2, 2))
    monkeypatch.setattr(jax.ffi, "ffi_call", ffi_call)
    saved = dict(mp._JIT_CACHE)
    mp._JIT_CACHE.clear()
    yield mp
    mp._JIT_CACHE.clear()
    mp._JIT_CACHE.update(saved)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("nq,n,side,mb,last,kept", [
    (1, 48, 48, 4, None, 48),       # everything
    (1, 48, 48, 4, 9, 16),          # nine wanted: two rounds of blocks of 4 on 2 ranks
    (3, 48, 48, 4, 16, 16),         # a stack
    (1, 48, 48, 24, 9, 48),         # one block per rank: no cut without an exchange
    (1, 44, 48, 4, 9, 16),          # solved on a padded side
    (1, 44, 48, 4, None, 44),
])
def test_in_place_eigh_returns_the_wanted_eigenvectors_in_order(mesh, raw_solver, dtype, nq, n, side, mb, last, kept):
    a = _hermitian(np.random.default_rng(3), nq, n, dtype)
    operand = jax.device_put(a, NamedSharding(mesh, FACE))
    w, q = raw_solver.batched_distributed_eigh(operand, mesh=mesh, block=mb, side=side, _columns=True,
                                               donate=True, last=last)
    assert operand.is_deleted()
    assert q.shape == (nq, n, kept) and q.sharding.is_equivalent_to(NamedSharding(mesh, FACE), 3)
    w, q = np.asarray(w), np.asarray(q)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(a), atol=1e-12)
    np.testing.assert_allclose(a @ q, q * w[:, None, n - kept:], atol=1e-11)
    np.testing.assert_allclose(np.swapaxes(q.conj(), 1, 2) @ q, np.broadcast_to(np.eye(kept), (nq, kept, kept)), atol=1e-12)


def _in_place_plan(mesh, n):
    pm = importlib.import_module("distrib_la.plan")
    return pm.Plan(op="eigh", requested="cusolvermp", backend="cusolvermp", mesh=mesh, n=n,
                   in_sharding=NamedSharding(mesh, P("x", "y")), batch_in_sharding=NamedSharding(mesh, FACE))


def test_failed_in_place_eigh_solves_the_reloaded_operand_again(mesh, monkeypatch):
    """Two wrong answers, then a right one: the check sees both, the operand comes back twice, and the
    zero rows, the shift and the kept columns leave the spectrum of the original matrix."""
    from distrib_la import _cusolvermp as mp
    pm = importlib.import_module("distrib_la.plan")
    monkeypatch.setattr(pm.Plan, "_whole_mesh_eigh_route", lambda *_a, **_k: pm.ROUTE_BACKEND_BATCHED)
    n, last = 16, 6
    solve = partial(_in_place_plan(mesh, n).batched, _route=pm.ROUTE_BACKEND_BATCHED, donate=True, last=last)
    a = _hermitian(np.random.default_rng(4), 1, n, np.float64)
    a[:, 5] = a[:, :, 5] = 0.0
    face, calls = NamedSharding(mesh, FACE), []

    def solver(operand, *, mesh, _columns, donate, last, block=None, **_kw):
        assert donate and _columns and last == 6
        w, v = np.linalg.eigh(np.asarray(operand))
        calls.append((block, float(np.trace(np.asarray(operand)[0]))))
        if len(calls) < 3:
            v = np.roll(v, 1, axis=1)
        operand.delete()
        return jax.device_put(w, NamedSharding(mesh, P())), jax.device_put(v[..., n - last:], face)
    monkeypatch.setattr(mp, "batched_distributed_eigh", solver)
    monkeypatch.setattr(mp, "retry_block", lambda _n, _p: 2)
    reloaded = []

    def reload():
        reloaded.append(1)
        return jax.device_put(a, face)
    w, v = solve(jax.device_put(a, face), reload=reload)
    assert len(reloaded) == 2 and [c[0] for c in calls] == [None, 2, None]
    assert calls[2][1] > calls[0][1] + 1.0                      # the third attempt is the shifted one
    w, v = np.asarray(w), np.asarray(v)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(a), atol=1e-12)
    np.testing.assert_allclose(a @ v, v * w[:, None, n - last:], atol=1e-11)

    calls.clear()
    with pytest.raises(ValueError, match="distrib_la_result_check"):
        solve(jax.device_put(a, face))


def test_p13_partial_vectors_with_dead_rows_and_negative_live_tail(mesh, monkeypatch):
    """P1-3: donated eigh with last < n and dead rows keeps eigenvalues & tail eigenvectors aligned
    even when live negative eigenvalues occupy the kept slice and dead-row zeros sort into it."""
    from distrib_la import _cusolvermp as mp
    pm = importlib.import_module("distrib_la.plan")
    monkeypatch.setattr(pm.Plan, "_whole_mesh_eigh_route", lambda *_a, **_k: pm.ROUTE_BACKEND_BATCHED)

    n, last = 16, 8
    face = NamedSharding(mesh, FACE)
    solve = partial(_in_place_plan(mesh, n).batched, _route=pm.ROUTE_BACKEND_BATCHED, donate=True, last=last)

    def solver(operand, *, mesh, _columns, donate, last, block=None, **_kw):
        assert donate and _columns and last == 8
        w, v = np.linalg.eigh(np.asarray(operand))
        operand.delete()
        return jax.device_put(w, NamedSharding(mesh, P())), jax.device_put(v[..., n - last:], face)

    monkeypatch.setattr(mp, "batched_distributed_eigh", solver)

    rng = np.random.default_rng(1337)
    # Batch of 3:
    # 0: 2 dead rows (3, 11) + mostly negative live eigenvalues (only 2 positive -> zeros sort into tail!)
    # 1: 3 dead rows (0, 7, 15) + all negative live eigenvalues (all 3 dead zeros land at end of tail!)
    # 2: 0 dead rows + mostly negative live eigenvalues
    mats = []
    for case_idx, (dead_rows, shift_neg) in enumerate((((3, 11), -3.5), ((0, 7, 15), -6.0), ((), -3.0))):
        base = _hermitian(rng, 1, n, np.complex128)[0]
        # Shift live submatrix negative so the kept tail includes negative live eigenvalues.
        base = base + shift_neg * np.eye(n)
        if case_idx == 0:
            # Make exactly 2 positive live modes on indices outside dead_rows
            u = np.zeros(n, dtype=np.complex128)
            u[1] = 1.0
            v2 = np.zeros(n, dtype=np.complex128)
            v2[2] = 1.0
            base = base + 8.0 * np.outer(u, u.conj()) + 10.0 * np.outer(v2, v2.conj())
        for r in dead_rows:
            base[r, :] = 0.0
            base[:, r] = 0.0
        mats.append(base)
    a = np.stack(mats, axis=0)

    w, v = solve(jax.device_put(a, face))
    assert v.shape == (3, n, last)
    w_np, v_np = np.asarray(w), np.asarray(v)
    w_ref = np.linalg.eigvalsh(a)
    np.testing.assert_allclose(w_np, w_ref, atol=1e-12)
    np.testing.assert_allclose(a @ v_np, v_np * w_np[:, None, n - last:], atol=1e-11)
    gram = np.swapaxes(v_np.conj(), 1, 2) @ v_np
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(last), (3, last, last)), atol=1e-12)

