"""W28 unit tests: CUDA local_eigh Jacobi NaN fallback.

Covers ``distrib_la.local_eigh`` (``eigh_local`` and ``_solve``): CUDA non-finite
(NaN/Inf) fallback to ``eigh_local_jacobi`` for both 2D and batched (3D+)
finite Hermitian matrices, with one-shot structured warning and strict
non-hiding of NaN/Inf inputs.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest


def _make_hermitian(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.complexfloating):
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    else:
        raw = rng.normal(size=shape)
    h = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    return h.astype(dtype)


def test_w28_cuda_eigh_local_and_solve_jacobi_fallback_single_and_batched(monkeypatch, caplog):
    """CUDA eigh_local/_solve retry finite Hermitian NaN/Inf outputs via Jacobi (2D & 3D) and never hide NaN inputs."""
    import jax
    import jax.numpy as jnp
    from distrib_la import local_eigh as le

    jax.config.update("jax_enable_x64", True)
    monkeypatch.setattr(le, "_process_leg_key", lambda: "CUDA")
    monkeypatch.setattr(le, "_JACOBI_FALLBACK_WARNED", set())

    real_eigh = jnp.linalg.eigh
    jacobi_calls: list[np.ndarray] = []

    def fake_jacobi(a):
        jax.debug.callback(lambda x: jacobi_calls.append(np.asarray(x).copy()), a)
        return real_eigh(a)

    # Simulate cuSOLVER returning NaN vectors (silent failure) when a[..., 0, 0].real < -10,
    # and +Inf eigenvalues when a[..., 0, 0].real > +10.
    def flaky_cusolver_eigh(a, UPLO=None, symmetrize_input=True):
        w, v = real_eigh(a, UPLO=UPLO, symmetrize_input=symmetrize_input)
        diag0 = jnp.real(a[..., 0, 0])
        bad_nan = diag0 < -10.0
        bad_inf = diag0 > 10.0
        v_out = jnp.where(bad_nan[..., None, None], jnp.nan, v)
        w_out = jnp.where(bad_inf[..., None], jnp.inf, w)
        return w_out, v_out

    monkeypatch.setattr(le, "eigh_local_jacobi", fake_jacobi)
    monkeypatch.setattr(jnp.linalg, "eigh", flaky_cusolver_eigh)

    rng = np.random.default_rng(20261213)

    # ------------------------------------------------------------------
    # (1) Batched 3D (4, 12, 12) complex128 under jax.jit (SVQB Gram path):
    #     slice 0, 3 healthy; slice 1 NaN-fail; slice 2 NaN INPUT (must NOT retry).
    # ------------------------------------------------------------------
    batch = _make_hermitian(rng, (4, 12, 12), np.complex128)
    for i in range(4):
        batch[i, 0, 0] = 2.0  # keep healthy diagonal in (-10, 10)
    batch[1, 0, 0] = -25.0  # finite Hermitian, triggers flaky_cusolver NaN
    batch_finite_1 = batch[1].copy()
    batch[2, 3, 3] = np.nan  # non-finite INPUT: must NOT be retried or hidden

    eigh_jit = jax.jit(le.eigh_local)
    with caplog.at_level(logging.WARNING, logger="lorrax.distrib_la"):
        w_b, v_b = eigh_jit(jnp.asarray(batch))
        jax.block_until_ready((w_b, v_b))
        jax.effects_barrier()

    w_b_np, v_b_np = np.asarray(w_b), np.asarray(v_b)
    # Only slice 1 entered Jacobi!
    assert len(jacobi_calls) == 1
    np.testing.assert_array_equal(jacobi_calls[0], batch_finite_1)
    # Healthy slices 0 and 3 match primary eigh bit-for-bit
    for idx in (0, 3):
        w_ref, v_ref = real_eigh(jnp.asarray(batch[idx]))
        np.testing.assert_array_equal(w_b_np[idx], np.asarray(w_ref))
        np.testing.assert_array_equal(v_b_np[idx], np.asarray(v_ref))
    # Failed finite slice 1 is cleanly repaired to machine precision
    np.testing.assert_allclose(batch_finite_1 @ v_b_np[1], v_b_np[1] * w_b_np[1][None], atol=1e-13)
    np.testing.assert_allclose(v_b_np[1].conj().T @ v_b_np[1], np.eye(12), atol=1e-13)
    # Non-finite input slice 2 stays non-finite (never hidden)
    assert not (np.isfinite(w_b_np[2]).all() and np.isfinite(v_b_np[2]).all())
    # Structured warning emitted once for (CUDA, complex128)
    fb_recs = [r for r in caplog.records if getattr(r, "lorrax", {}).get("id") == "local_eigh_jacobi_fallback"]
    assert len(fb_recs) == 1

    # ------------------------------------------------------------------
    # (2) Single 2D _solve + eigh_local (Inf failure, float64, UPLO='L' with NaN upper triangle)
    #     and verify one-shot warning does NOT spam on repeat complex128 failures.
    # ------------------------------------------------------------------
    jacobi_calls.clear()
    a_inf = _make_hermitian(rng, (8, 8), np.complex128)
    a_inf[0, 0] = 25.0  # triggers +Inf eigenvalues
    w_s, v_s = jax.jit(le._solve)(jnp.asarray(a_inf))
    jax.block_until_ready((w_s, v_s))
    jax.effects_barrier()
    assert len(jacobi_calls) == 1
    np.testing.assert_allclose(a_inf @ np.asarray(v_s), np.asarray(v_s) * np.asarray(w_s)[None], atol=1e-13)
    # Still only ONE complex128 warning (one-shot deduplication)
    fb_c128 = [r for r in caplog.records if "complex128" in r.getMessage()]
    assert len(fb_c128) == 1

    # UPLO='L', symmetrize_input=False with NaN in the UNREAD upper triangle
    jacobi_calls.clear()
    a_low = _make_hermitian(rng, (6, 6), np.complex128)
    a_low[0, 0] = -25.0
    a_low_ref = a_low.copy()
    a_low[np.triu_indices(6, 1)] = np.nan
    w_l, v_l = le.eigh_local(jnp.asarray(a_low), UPLO="L", symmetrize_input=False)
    assert len(jacobi_calls) == 1
    np.testing.assert_allclose(a_low_ref @ np.asarray(v_l), np.asarray(v_l) * np.asarray(w_l)[None], atol=1e-13)

    # Real float64 eager fallback
    jacobi_calls.clear()
    a_f64 = _make_hermitian(rng, (6, 6), np.float64)
    a_f64[0, 0] = -25.0
    w_r, v_r = le.eigh_local(jnp.asarray(a_f64))
    assert len(jacobi_calls) == 1
    np.testing.assert_allclose(a_f64 @ np.asarray(v_r), np.asarray(v_r) * np.asarray(w_r)[None], atol=1e-13)
    fb_f64 = [r for r in caplog.records if "float64" in r.getMessage()]
    assert len(fb_f64) == 1

    # ------------------------------------------------------------------
    # (3) jax.vmap(eigh_local) on an ALL-HEALTHY batch must NOT emit false warnings
    # ------------------------------------------------------------------
    monkeypatch.setattr(le, "_JACOBI_FALLBACK_WARNED", set())
    caplog.clear()
    healthy = _make_hermitian(rng, (4, 6, 6), np.complex128)
    for i in range(4):
        healthy[i, 0, 0] = 1.5
    with caplog.at_level(logging.WARNING, logger="lorrax.distrib_la"):
        w_v, v_v = jax.jit(jax.vmap(le.eigh_local))(jnp.asarray(healthy))
        jax.block_until_ready((w_v, v_v))
        jax.effects_barrier()
    assert len(caplog.records) == 0
    assert np.isfinite(np.asarray(w_v)).all() and np.isfinite(np.asarray(v_v)).all()

    # ------------------------------------------------------------------
    # (4) If BOTH primary and Jacobi fail, non-finite stays non-finite;
    #     and CPU leg stays untouched (never calls Jacobi).
    # ------------------------------------------------------------------
    monkeypatch.setattr(
        le, "eigh_local_jacobi",
        lambda a: (jnp.full(a.shape[:-1], jnp.nan, dtype=a.real.dtype), jnp.full_like(a, jnp.nan)),
    )
    w_both, v_both = jax.jit(le.eigh_local)(jnp.asarray(a_inf))
    assert np.isnan(np.asarray(w_both)).all() and np.isnan(np.asarray(v_both)).all()

    monkeypatch.setattr(le, "_process_leg_key", lambda: "CPU")
    monkeypatch.setattr(
        le, "eigh_local_jacobi",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CPU must not invoke Jacobi")),
    )
    w_cpu, v_cpu = le.eigh_local(jnp.asarray(a_inf))
    assert np.isinf(np.asarray(w_cpu)).all()

