"""One real operand halves a distributed product; a real V has a real root, and W, its slope and moments follow."""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devices = jax.devices("cpu")
    if len(devices) < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devices[:4]).reshape(2, 2), ("x", "y"))


def _put(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, P(*(None,) * (a.ndim - 2), "x", "y")))


_OP = {"N": lambda a: a, "T": lambda a: np.swapaxes(a, -1, -2), "C": lambda a: np.conj(np.swapaxes(a, -1, -2))}


@pytest.mark.parametrize("route, backend", (("auto", "distributed"), ("batch_reshard", "off")))
@pytest.mark.parametrize("left_is_real", (True, False))
@pytest.mark.parametrize("transa, transb", tuple(itertools.product("NTC", repeat=2)))
def test_product_of_a_real_with_a_complex_matrix(mesh2x2, transa, transb, left_is_real, route, backend):
    from distrib_la import matmul
    rng = np.random.default_rng(3)
    shape = lambda m, k, op: (2, m, k) if op == "N" else (2, k, m)
    a, b = rng.normal(size=shape(6, 8, transa)), rng.normal(size=shape(8, 10, transb))
    if left_is_real:
        b = b + 1j * rng.normal(size=b.shape)
    else:
        a = a + 1j * rng.normal(size=a.shape)
    out = matmul(_put(a, mesh2x2), _put(b, mesh2x2), mesh=mesh2x2, transa=transa, transb=transb,
                 alpha=0.5 - 0.25j, backend=backend, batched_route=route)
    assert out.dtype == jnp.complex128 and out.sharding.spec == P(None, "x", "y")
    np.testing.assert_allclose(np.asarray(out), (0.5 - 0.25j) * (_OP[transa](a) @ _OP[transb](b)), atol=1e-13)


def test_real_with_complex_takes_no_addend_and_no_other_dtypes(mesh2x2):
    from distrib_la import matmul
    a, b = _put(np.ones((4, 4)), mesh2x2), _put(np.ones((4, 4), complex), mesh2x2)
    assert matmul(a, b, mesh=mesh2x2, backend="distributed", batched_route="auto").shape == (4, 4)
    with pytest.raises(ValueError, match="dtypes disagree"):
        matmul(a, b, b, mesh=mesh2x2, beta=1.0)
    with pytest.raises(ValueError, match="dtypes disagree"):
        matmul(a.astype(jnp.float32), b, mesh=mesh2x2)


@pytest.mark.parametrize("ordered", (False, True))
def test_a_real_root_gives_the_same_w_slope_and_moments(mesh2x2, ordered):
    from gw import response_bank as rb
    n, rng = 8, np.random.default_rng(5)
    x = rng.normal(size=(n, n))
    lam, u = np.linalg.eigh(x @ x.T)
    h = ((u * np.sqrt(lam)) @ u.T).astype(complex)[None]
    chi, dchi, *more = ((c + c.swapaxes(1, 2)) / 40 for c in
                        rng.normal(size=(6, 1, n, n)) + 1j * rng.normal(size=(6, 1, n, n)))
    solve = lambda a, b: jnp.linalg.solve(a, b)
    out = []
    for real_root in (False, True):
        built = rb._response_programs(mesh2x2, n, "distributed", "auto", -0.25, ordered, None, real_root)
        args = lambda *xs: tuple(_put(a, mesh2x2) for a in xs)
        wc = built.program_for("value", solve)(*args(h, chi))
        dyson, moments, _ = built.bind(None)
        slope = built.bind_slope(None)(*args(h, np.asarray(wc), dchi))
        fused = moments.fused(*args(h, *more)) if ordered else moments(*args(h, *more[:2]))
        out.append([np.asarray(a) for a in (wc, slope, *fused)])
    s = -0.25 * h[0] @ chi[0] @ h[0]
    np.testing.assert_allclose(out[1][0][0], h[0] @ np.linalg.solve(np.eye(n) - s, s) @ h[0], atol=1e-12)
    for a, b in zip(*out, strict=True):
        assert a.dtype == b.dtype == np.complex128
        np.testing.assert_allclose(b, a, atol=1e-12 * max(1.0, np.abs(a).max()))


def test_v_is_real_only_for_one_q_in_memory(mesh2x2, monkeypatch):
    from gw import _bank_coulomb as bc
    v = np.eye(8)[None] + 0j
    held = {"one": _put(v, mesh2x2), "two": _put(np.concatenate([v, v]), mesh2x2),
            "complex": _put(v + 1e-9j, mesh2x2), "rounding": _put(v + 1e-14j, mesh2x2)}
    monkeypatch.setattr(bc, "_COULOMB_OPERATORS", held)
    monkeypatch.setattr(bc, "_rb_attr", lambda name, default=None: default)
    real = lambda name, n_q=1, **kw: bc.coulomb_is_real({"operator": name, **kw}, n_q, mesh2x2)
    assert real("one") and real("rounding")
    assert not real("complex") and not real("two") and not real("two", 2) and not real("gone")
    assert not real("one", path="v.h5") and not bc.coulomb_is_real(None, 1, mesh2x2)


def _dyson_matrix(n, z, rng, gamma=True):
    """``1 - h chi(z) h`` of transitions with energies around ``z`` (time reversal: poles in z^2); ``gamma``: at
    q = 0, with real pair densities."""
    m, d = rng.normal(size=(n, 3 * n)), np.linspace(0.3, 4.0, 3 * n)
    if not gamma:
        m = (m + 1j * rng.normal(size=m.shape)) / np.sqrt(2)
    return np.eye(n) + (m * (2 * d / (d ** 2 - z ** 2) * 0.4 / n)) @ m.conj().T


def _split_into_blocks(monkeypatch):
    """Two levels of blocks already at 16 rows; whole, such a matrix is inverted with pivots on one device."""
    import importlib
    monkeypatch.setattr(importlib.import_module("distrib_la.block_inverse"), "_GATHER_EXTENT", 4)


@pytest.mark.parametrize("gamma", (True, False))
@pytest.mark.parametrize("z", (0.4j, 0.35 + 0.05j, 1.5 + 0.05j, 4.5 + 0.05j))
def test_the_dyson_solve_by_products(mesh2x2, z, gamma, monkeypatch):
    from distrib_la import complement_solve
    _split_into_blocks(monkeypatch)
    a = np.stack([_dyson_matrix(16, z, np.random.default_rng(s), gamma) for s in (1, 2)]).astype(complex)
    refuse = lambda a, b: pytest.fail("the pivoted solve ran")
    x = complement_solve(refuse, mesh=mesh2x2)(_put(a, mesh2x2), _put(np.eye(16) - a, mesh2x2))
    np.testing.assert_allclose(np.asarray(x), np.linalg.inv(a) - np.eye(16), atol=1e-11)


def test_the_pivoted_solve_takes_over_where_the_products_fail(mesh2x2, monkeypatch):
    from distrib_la import checked_program, complement_solve
    _split_into_blocks(monkeypatch)
    n, calls = 16, []

    def pivoted(a, b):
        calls.append(a.shape)
        return jnp.linalg.solve(a, b)
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    solve = checked_program(complement_solve(pivoted, mesh=mesh2x2), mesh2x2, face, in_shardings=(face, face))
    good = _dyson_matrix(n, 1.5 + 0.05j, np.random.default_rng(4))[None].astype(complex)
    np.testing.assert_allclose(np.asarray(solve(*(_put(m, mesh2x2) for m in (good, np.eye(n) - good)))),
                               np.linalg.inv(good) - np.eye(n), atol=1e-11)
    assert not calls
    bad = np.fliplr(np.eye(n, dtype=complex))[None] + 1e-3 * good      # invertible, its leading blocks are nearly zero
    bad[0, :n // 2, :n // 2] = 0.0
    out = np.asarray(solve(*(_put(m, mesh2x2) for m in (bad, np.eye(n) - bad))))
    assert calls
    np.testing.assert_allclose(out, np.linalg.inv(bad) - np.eye(n), atol=1e-9)


def test_w_by_products_equals_w_by_lu(mesh2x2, monkeypatch):
    from types import SimpleNamespace
    from gw import response_bank as rb
    lu = lambda solve: SimpleNamespace(batched=solve, decision=lambda a, b: ("test", 0, 1), backend="test")
    n, rng = 16, np.random.default_rng(9)
    x = rng.normal(size=(n, 2 * n))
    lam, u = np.linalg.eigh(x @ x.T / n)
    h = ((u * np.sqrt(lam)) @ u.T).astype(complex)[None]
    m, d, z = rng.normal(size=(n, 3 * n)), np.linspace(0.3, 4.0, 3 * n), 1.2 + 0.07j
    chi = (-(m * (2 * d / (d ** 2 - z ** 2) * 0.4 / n)) @ m.T)[None]
    s = h[0] @ chi[0] @ h[0]
    want = h[0] @ np.linalg.solve(np.eye(n) - s, s) @ h[0]
    for real_root, even in ((False, True), (True, True), (True, False)):
        pivoted = (lambda a, b: pytest.fail("the LU ran")) if even else jnp.linalg.solve
        monkeypatch.setattr(rb, "_dyson_plan", lambda *a, _lu=lu(pivoted), **kw: _lu)
        dyson, _, _ = rb._response_programs(mesh2x2, n, "distributed", "auto", 1.0, False, None, real_root, even).bind(None)
        out = np.asarray(dyson.value(_put(h, mesh2x2), _put(chi, mesh2x2)))
        np.testing.assert_allclose(out[0], want, atol=1e-11 * np.abs(want).max(), err_msg=f"{real_root} {even}")


def test_without_room_for_the_lu_only_the_lu_is_refused(mesh2x2, monkeypatch):
    """Beside a group of samples and the direction choice the ledger may have no room left: that stops a solve
    by the LU, not one by products (50,000 points on 16 GPUs)."""
    from types import SimpleNamespace
    import distrib_la
    from gw import response_bank as rb
    monkeypatch.setattr(distrib_la, "plan", lambda *a, **kw: SimpleNamespace(backend="test", supports_chunk_room=False))
    assert rb._dyson_plan(mesh2x2, 5000, "distributed", "auto", 0, runs=False).backend == "test"
    with pytest.raises(RuntimeError, match="GATE response_dyson_capacity"):
        rb._dyson_plan(mesh2x2, 5000, "distributed", "auto", 0)
