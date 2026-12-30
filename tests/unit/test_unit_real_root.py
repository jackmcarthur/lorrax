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
