"""``panel_matmul(..., c=C)`` and ``matmul(A, B, C, beta=...)`` on the provider route: ``C + A@B`` exactly as before."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(p):
    devs = np.array(jax.devices())
    if devs.size < p * p:
        pytest.skip(f"needs {p * p} devices, got {devs.size}")
    return Mesh(devs[:p * p].reshape(p, p), ("x", "y"))


def _rand(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize("p", [2])
@pytest.mark.parametrize("k,panel_cols", [(8, 1000), (16, 2), (32, 2), (64, 1)])
@pytest.mark.parametrize("transb", ["N", "T"])
def test_panel_matmul_accumulates_into_c(p, k, panel_cols, transb):
    from distrib_la._panel_matmul import panel_matmul
    mesh = _mesh(p)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(k + panel_cols)
    q, m, n = 3, 8, 12
    a = _rand(rng, (q, m, k))
    b = _rand(rng, (q, k, n)) if transb == "N" else _rand(rng, (q, n, k))
    c = _rand(rng, (q, m, n))
    ref = c + (a @ (b if transb == "N" else np.swapaxes(b, 1, 2)))
    per_column = 16 * q * (m // p + n // p)
    out = panel_matmul(jax.device_put(a, face), jax.device_put(b, face), mesh=mesh,
                       panel_bytes=panel_cols * per_column, transb=transb,
                       c=jax.device_put(c, face))
    assert out.sharding.is_equivalent_to(face, 3)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-12)


def test_panel_matmul_refuses_c_with_partner():
    from distrib_la._panel_matmul import panel_matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    z = jax.device_put(np.zeros((1, 4, 4), complex), face)
    with pytest.raises(ValueError, match="accumulator"):
        panel_matmul(z, z, mesh=mesh, panel_bytes=1 << 20, partner=True, c=z)


@pytest.mark.parametrize("beta", [1.0, 0.5 - 0.25j, 0.0])
def test_matmul_provider_beta(beta):
    from distrib_la import matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(3)
    a, b, c = _rand(rng, (2, 8, 16)), _rand(rng, (2, 8, 16)), _rand(rng, (2, 8, 8))
    ref = a @ np.swapaxes(b, 1, 2) + beta * c
    out = matmul(jax.device_put(a, face), jax.device_put(b, face),
                 None if beta == 0 else jax.device_put(c, face), beta=beta,
                 transb="T", mesh=mesh, batched_route="auto")
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-12)


def test_matmul_provider_accumulates_inside_a_donating_jit():
    """The face-finalize pattern: V donated by the outer program, the Gram added into it."""
    from distrib_la import matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(4)
    z, w, v = _rand(rng, (3, 8, 16)), rng.standard_normal((3, 16)), _rand(rng, (3, 8, 8))
    ref = v + (np.conj(z) * w[:, None, :]) @ np.swapaxes(z, 1, 2)

    @jax.jit
    def plain(z, w, V):
        return V + matmul(jnp.conj(z) * w[:, None, :], z, transb="T", mesh=mesh, batched_route="auto")

    step = jax.jit(lambda z, w, V: matmul(jnp.conj(z) * w[:, None, :], z, V, beta=1.0, transb="T",
                                          mesh=mesh, batched_route="auto"), donate_argnums=(2,))
    out_plain = plain(jax.device_put(z, face), jnp.asarray(w), jax.device_put(v, face))
    out = step(jax.device_put(z, face), jnp.asarray(w), jax.device_put(v, face))
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out), np.asarray(out_plain), rtol=0, atol=1e-12)


@pytest.mark.parametrize("k,panel_cols", [(8, 1000), (16, 2), (32, 2)])
def test_panel_matmul_2x2_aliases_c_and_handles_alpha_beta(k, panel_cols):
    """2x2 (including n_panel <= 2) aliases c in-place and applies complex alpha/beta accurately."""
    import warnings
    from distrib_la._panel_matmul import _interleaved_kernel, _interleaved_width, panel_matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(100 + k + panel_cols)
    q, m, n = 3, 16, 16
    a_np = _rand(rng, (q, m, k))
    b_np = _rand(rng, (q, k, n))
    c_np = _rand(rng, (q, m, n))
    alpha = 1.75 - 0.5j
    beta = -0.25 + 0.625j
    ref = alpha * (a_np @ b_np) + beta * c_np
    per_col = 16 * q * (m // 2 + n // 2)
    panel_bytes = panel_cols * per_col

    # Verify AOT buffer aliasing on 2x2 (including n_panel=1 and n_panel=2)
    limit = max(1, int(panel_bytes) // per_col)
    width = _interleaved_width(k, 2, limit)
    kern = _interleaved_kernel(
        mesh, q, m, k, n, width, False, False, False, "N", "N", None, True,
        (alpha.real, alpha.imag), (beta.real, beta.imag), True)
    a_d = jax.device_put(a_np, face)
    b_d = jax.device_put(b_np, face)
    c_d = jax.device_put(c_np, face)
    ma = kern.lower(a_d, b_d, c_d).compile().memory_analysis()
    local_c_bytes = q * (m // 2) * (n // 2) * 16
    assert ma.alias_size_in_bytes == local_c_bytes, (
        f"Expected c aliased ({local_c_bytes} B), got alias={ma.alias_size_in_bytes}")

    out = panel_matmul(a_d, b_d, mesh=mesh, panel_bytes=panel_bytes,
                       c=c_d, alpha=alpha, beta=beta)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-12)

    # Nested inside outer donating jit: strips inner donate_argnums without warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outer = jax.jit(
            lambda x, y, z: panel_matmul(
                x, y, mesh=mesh, panel_bytes=panel_bytes, c=z, alpha=alpha, beta=beta),
            donate_argnums=(2,))
        out2 = outer(jax.device_put(a_np, face), jax.device_put(b_np, face),
                     jax.device_put(c_np, face))
        np.testing.assert_allclose(np.asarray(out2), ref, rtol=0, atol=1e-12)
    donate_warns = [w for w in caught if "donat" in str(w.message).lower()]
    assert not donate_warns, f"Unexpected nested donation warnings: {[str(w.message) for w in donate_warns]}"


@pytest.mark.parametrize("alpha", [1.0, -0.5 + 1.25j])
@pytest.mark.parametrize("beta", [0.0, 1.0, 0.4 - 0.3j])
def test_matmul_and_gemm_plan_face_alpha_beta_and_aliasing(alpha, beta):
    from distrib_la import gemm_plan, matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(2026)
    q, m, k, n = 2, 16, 16, 16
    a_np, b_np, c_np = _rand(rng, (q, m, k)), _rand(rng, (q, k, n)), _rand(rng, (q, m, n))
    ref = alpha * (a_np @ b_np) + (0.0 if beta == 0 else beta * c_np)

    out_mm = matmul(
        jax.device_put(a_np, face), jax.device_put(b_np, face),
        None if beta == 0 else jax.device_put(c_np, face),
        mesh=mesh, alpha=alpha, beta=beta, batched_route="auto")
    np.testing.assert_allclose(np.asarray(out_mm), ref, rtol=0, atol=1e-12)

    plan = gemm_plan(mesh, m=m, k=k, n=n, nq=q, dtype=jnp.complex128,
                     alpha=alpha, beta=beta, layout="face")
    if beta != 0:
        ma = plan._fn_with_c.lower(
            jax.device_put(a_np, face), jax.device_put(b_np, face),
            jax.device_put(c_np, face)).compile().memory_analysis()
        assert ma.alias_size_in_bytes == q * (m // 2) * (n // 2) * 16
        out_p = plan(jax.device_put(a_np, face), jax.device_put(b_np, face),
                     jax.device_put(c_np, face))
    else:
        out_p = plan(jax.device_put(a_np, face), jax.device_put(b_np, face))
    np.testing.assert_allclose(np.asarray(out_p), ref, rtol=0, atol=1e-12)

    # Active-range with partial bounds (skipping empty panels) + weights + alpha/beta
    bounds_np = np.array([[0, 5], [10, 14]], dtype=np.int32)
    w_np = _rand(rng, (q, k))
    ref_act = np.zeros((q, m, n), dtype=np.complex128)
    for qi in range(q):
        lo, hi = bounds_np[qi]
        ref_act[qi] = alpha * ((a_np[qi, :, lo:hi] * w_np[qi, None, lo:hi]) @ b_np[qi, lo:hi, :])
    if beta != 0:
        ref_act = ref_act + beta * c_np
        ma_act = plan._active_fn_with_c.lower(
            jax.device_put(a_np, face), jax.device_put(b_np, face),
            jax.device_put(bounds_np, rep), jax.device_put(w_np, rep),
            jax.device_put(c_np, face)).compile().memory_analysis()
        assert ma_act.alias_size_in_bytes == q * (m // 2) * (n // 2) * 16
    out_act = plan.active_range(
        jax.device_put(a_np, face), jax.device_put(b_np, face),
        bounds_np[:, 0], bounds_np[:, 1],
        None if beta == 0 else jax.device_put(c_np, face),
        weights=jax.device_put(w_np, rep))
    np.testing.assert_allclose(np.asarray(out_act), ref_act, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bounds_list", [
    [[0, 0], [0, 0]],          # all panels empty
    [[0, 4], [0, 6]],          # only first panels active (owner 0 prefix)
    [[14, 22], [15, 19]],      # crosses owner 0 -> owner 1 boundary
    [[26, 32], [28, 32]],      # only trailing panels active
])
@pytest.mark.parametrize("partner", [False, True])
def test_panel_matmul_active_skips_empty_panels_exact(bounds_list, partner):
    from distrib_la._panel_matmul import panel_matmul
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(77 + int(partner))
    q, m, k, n = 2, 8, 32, 8
    a_np = _rand(rng, (q, m, k))
    b_np = _rand(rng, (q, k, n))
    w_np = _rand(rng, (q, k))
    bounds_np = np.asarray(bounds_list, dtype=np.int32)
    # Force multiple panels (kl = 16, width = 2 -> 8 panels) so empty panels exist.
    per_col = 16 * q * (m // 2 + n // 2)
    panel_bytes = 4 * per_col
    ref = np.zeros((q, m, n), dtype=np.complex128)
    ref_p = np.zeros((q, m, n), dtype=np.complex128)
    for qi in range(q):
        lo, hi = bounds_np[qi]
        ref[qi] = (a_np[qi, :, lo:hi] * w_np[qi, None, lo:hi]) @ b_np[qi, lo:hi, :]
        ref_p[qi] = (np.conj(a_np[qi, :, lo:hi]) * w_np[qi, None, lo:hi]) @ np.conj(b_np[qi, lo:hi, :])
    res = panel_matmul(
        jax.device_put(a_np, face), jax.device_put(b_np, face),
        mesh=mesh, panel_bytes=panel_bytes,
        bounds=jax.device_put(bounds_np, rep),
        weights=jax.device_put(w_np, rep), partner=partner)
    if partner:
        np.testing.assert_allclose(np.asarray(res[0]), ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(res[1]), ref_p, rtol=0, atol=1e-12)
    else:
        np.testing.assert_allclose(np.asarray(res), ref, rtol=0, atol=1e-12)
