"""R2 W3-B unit tests: Hermitian Taylor M^{-1/2}, duplicate metric elimination, and Ritz compaction.

Verifies:
1. ``_metric_inverse_root`` 1-term (0 GEMM) and 2-term (1 GEMM) Hermitian Taylor
   fast paths achieve ``< 1e-13`` parity against coupled Newton–Schulz and exact
   eigendecomposition across ``float64`` and ``complex128``, ``b=1`` and ``b=2``,
   and both local and ``2x2`` face layouts (preserving exact Hermiticity, TRIM
   transpose/unitary symmetry covariance, and seamless Newton–Schulz fallback at
   ``||E||_inf = 1e-2`` or on mixed / tightened-tolerance batches).
2. ``even_keep_stage`` / ``reduce_tangential_pencil`` eliminate duplicate
   ``Z^H G_eq Z`` recomputation (6 ``R^3`` GEMMs at ``||E||_inf ~ 1.77e-6``,
   5 at ``<= 9e-8``, vs 15 previously) with ``< 1e-12`` parity on poles,
   residues, ``M1``/``M3`` moments, and ``retained_metric_relative``.
3. ``_dense_round_extent_estimate`` eliminates ``line:0`` ``dense_cap_sum``
   padding bloat while preserving saturated-metal headroom and ordered partner
   rules.
4. ``compact_ritz_carrier``, fail-closed ``compact_width``, and
   ``_face_reduce_even_compact`` achieve ``< 1e-12`` end-to-end parity against
   uncompacted ``face_reduce_decoupled`` and local ``reduce_round`` on both
   padded (``K_kept << R``) and full-rank inputs on a ``2x2`` mesh (``face``
   and ``batch``, ``b=1`` and ``b=2``).
"""
from __future__ import annotations

import numpy as np
import pytest


def _rand_unitary(rng: np.random.Generator, n: int, *, complex_dtype: bool) -> np.ndarray:
    if complex_dtype:
        z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    else:
        z = rng.standard_normal((n, n))
    q, _ = np.linalg.qr(z)
    return q


def _make_near_identity_hermitian(
    rng: np.random.Generator,
    n: int,
    target_inf_norm: float,
    *,
    complex_dtype: bool,
    real_symmetric_trim: bool = False,
) -> np.ndarray:
    """Build Hermitian M = I - E with exact ||E||_inf == target_inf_norm."""
    if real_symmetric_trim:
        a = rng.standard_normal((n, n))
        e = 0.5 * (a + a.T)
        if complex_dtype:
            e = e.astype(np.complex128)
    elif complex_dtype:
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        e = 0.5 * (a + a.conj().T)
    else:
        a = rng.standard_normal((n, n))
        e = 0.5 * (a + a.T)
    inf_cur = float(np.max(np.sum(np.abs(e), axis=-1)))
    e = e * (float(target_inf_norm) / max(inf_cur, 1e-30))
    dt = np.complex128 if complex_dtype else np.float64
    return (np.eye(n, dtype=dt) - e).astype(dt)


def _exact_inv_sqrt(m_batch: np.ndarray) -> np.ndarray:
    out = np.empty_like(m_batch)
    for i in range(m_batch.shape[0]):
        w, v = np.linalg.eigh(0.5 * (m_batch[i] + m_batch[i].conj().T))
        out[i] = (v * (1.0 / np.sqrt(w))[None, :]) @ v.conj().T
    return out


def _reference_newton_schulz(m_batch: np.ndarray, *, target: float = 32.0 * np.finfo(np.float64).eps) -> np.ndarray:
    """Pure-NumPy coupled Newton–Schulz reference matching the pre-Taylor algorithm."""
    out = np.empty_like(m_batch)
    eye = np.eye(m_batch.shape[-1], dtype=m_batch.dtype)
    for i in range(m_batch.shape[0]):
        y = m_batch[i].copy()
        z = eye.copy()
        d = float(np.max(np.sum(np.abs(eye - y), axis=-1)))
        iters = 0 if d <= target else int(max(0, np.ceil(np.log2(np.log(target) / np.log(d)))))
        for _ in range(iters):
            t = 0.5 * (3.0 * eye - z @ y)
            y = y @ t
            z = t @ z
        out[i] = z
    return out


def _local_mm(a, b, *, transa="N", transb="N"):
    import jax.numpy as jnp

    if transa == "C":
        a = jnp.conj(jnp.swapaxes(a, -1, -2))
    elif transa == "T":
        a = jnp.swapaxes(a, -1, -2)
    if transb == "C":
        b = jnp.conj(jnp.swapaxes(b, -1, -2))
    elif transb == "T":
        b = jnp.swapaxes(b, -1, -2)
    return jnp.matmul(a, b)


# ---------------------------------------------------------------------------
# 1. Hermitian Taylor M^{-1/2}: parity, Hermiticity, TRIM covariance, GEMMs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("batch_b", [1, 2])
@pytest.mark.parametrize("layout", ["local", "face"])
def test_metric_inverse_root_taylor_parity_hermiticity_trim_and_fallback(
    mesh_2x2, dtype, batch_b, layout,
):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw.tangential_execution import face_matmul
    from gw.tangential_reduction import _metric_inverse_root

    jax.config.update("jax_enable_x64", True)
    is_cpx = np.dtype(dtype) == np.dtype(np.complex128)
    n = 16
    tol = 1.0e-10
    rng = np.random.default_rng(3101 + (100 if is_cpx else 0) + 10 * batch_b + (1 if layout == "face" else 0))

    face_sh = NamedSharding(mesh_2x2, P(None, "x", "y")) if layout == "face" else None
    base_mm = face_matmul(mesh_2x2) if layout == "face" else _local_mm

    def _run(m_np, *, reference_side=None, tolerance=tol):
        calls = {"n": 0}

        def _spy_mm(a, b, **kw):
            jax.debug.callback(lambda _: calls.__setitem__("n", calls["n"] + 1), jnp.int32(0))
            return base_mm(a, b, **kw)

        m_dev = (
            device_put_process_local(m_np, face_sh)
            if face_sh is not None else jnp.asarray(m_np)
        )
        corr, ok, diag, corr_m = _metric_inverse_root(
            m_dev,
            matmul=_spy_mm,
            tolerance=tolerance,
            matrix_sharding=face_sh,
            reference_side=reference_side,
            return_corrected=True,
        )
        jax.effects_barrier()
        if face_sh is not None:
            assert corr.sharding.spec == P(None, "x", "y")
            assert corr_m.sharding.spec == P(None, "x", "y")
        assert corr.dtype == np.dtype(dtype)
        return (
            np.asarray(jax.device_get(corr)),
            np.asarray(jax.device_get(ok)),
            {k: np.asarray(jax.device_get(v)) for k, v in diag.items()},
            np.asarray(jax.device_get(corr_m)),
            calls["n"],
        )

    # (a) Identity (0 GEMMs), 1-term Taylor (0 GEMMs), 2-term Taylor (1 GEMM at 1.77e-6 & 1e-5),
    #     and Newton-Schulz fallback (at 1e-2).
    regimes = [
        ("identity", 1.0e-16, 0, 0),
        ("taylor1", 1.0e-9, 0, 1),
        ("taylor2_l6", 1.77e-6, 1, 1),
        ("taylor2_edge", 1.0e-5, 1, 1),
        ("ns_fallback", 1.0e-2, None, None),
    ]
    for label, d_inf, exp_gemms, exp_iters in regimes:
        m_np = np.stack([
            _make_near_identity_hermitian(rng, n, d_inf * (1.0 - 0.1 * i), complex_dtype=is_cpx)
            for i in range(batch_b)
        ], axis=0)
        c_got, ok, diag, cm_got, n_gemm = _run(m_np)
        c_ref_eig = _exact_inv_sqrt(m_np)
        c_ref_ns = _reference_newton_schulz(m_np)

        assert np.all(ok), f"{label}: metric_ok failed ({diag})"
        if exp_gemms is not None:
            assert n_gemm == exp_gemms, f"{label}: expected {exp_gemms} GEMMs, got {n_gemm}"
        else:
            assert n_gemm >= 8, f"{label}: expected Newton-Schulz GEMMs (>= 8), got {n_gemm}"
        if exp_iters is not None:
            assert np.all(diag["metric_inverse_root_iterations"] == exp_iters), (label, diag)
        else:
            assert np.all(diag["metric_inverse_root_iterations"] >= 2), (label, diag)

        # Parity vs both exact M^{-1/2} and Newton-Schulz to < 1e-13.
        assert np.max(np.abs(c_got - c_ref_eig)) < 1.0e-13, label
        assert np.max(np.abs(c_got - c_ref_ns)) < 1.0e-13, label

        # Exact Hermiticity C == C^H and actual C M C == I.
        for i in range(batch_b):
            herm_err = np.max(np.abs(c_got[i] - c_got[i].conj().T))
            assert herm_err < 1.0e-15, f"{label}[{i}]: Hermiticity err {herm_err:.3e}"
            actual_cmc = c_got[i] @ m_np[i] @ c_got[i]
            cmc_err = np.linalg.norm(actual_cmc - np.eye(n)) / np.sqrt(n)
            assert cmc_err < 1.0e-13, f"{label}[{i}]: ||C M C - I||/sqrt(n) = {cmc_err:.3e}"
            assert np.max(np.abs(cm_got[i] - actual_cmc)) < 1.0e-13, label

        # Residual diagnostic contract: relative == fro / sqrt(n).
        np.testing.assert_allclose(
            diag["metric_inverse_root_residual_relative"],
            diag["metric_inverse_root_residual_fro"] / np.sqrt(n),
            rtol=1.0e-14,
            atol=0.0,
        )

    # (b) TRIM transpose symmetry & unitary multiplet covariance on 2-term Taylor (d = 1e-5).
    m_trim = np.stack([
        _make_near_identity_hermitian(rng, n, 1.0e-5, complex_dtype=is_cpx, real_symmetric_trim=True)
        for _ in range(batch_b)
    ], axis=0)
    c_trim, ok_trim, _, _, n_gemm_trim = _run(m_trim)
    assert np.all(ok_trim) and n_gemm_trim == 1
    for i in range(batch_b):
        assert np.max(np.abs(c_trim[i] - c_trim[i].T)) < 1.0e-15, "TRIM transpose symmetry broken"

    # Unitary covariance: M' = U M U^H => C(M') == U C(M) U^H to machine precision.
    u_sym = _rand_unitary(rng, n, complex_dtype=is_cpx)
    m_rot = np.einsum("ij,bjk,lk->bil", u_sym, m_trim, u_sym.conj())
    c_rot, ok_rot, _, _, _ = _run(m_rot)
    assert np.all(ok_rot)
    c_expected = np.einsum("ij,bjk,lk->bil", u_sym, c_trim, u_sym.conj())
    assert np.max(np.abs(c_rot - c_expected)) < 1.0e-14, "Unitary multiplet covariance broken"

    # (c) Mixed batch (one Taylor row + one NS row) falls back cleanly to Newton-Schulz.
    if batch_b == 2:
        m_mix = np.stack([
            _make_near_identity_hermitian(rng, n, 1.0e-6, complex_dtype=is_cpx),
            _make_near_identity_hermitian(rng, n, 1.0e-2, complex_dtype=is_cpx),
        ], axis=0)
        c_mix, ok_mix, diag_mix, _, n_gemm_mix = _run(m_mix)
        assert np.all(ok_mix)
        assert np.all(diag_mix["metric_inverse_root_iterations"] >= 2)
        assert n_gemm_mix >= 8
        assert np.max(np.abs(c_mix - _exact_inv_sqrt(m_mix))) < 1.0e-13

    # (d) Default 3-tuple return signature (return_corrected=False) stays intact.
    m_small = np.stack([
        _make_near_identity_hermitian(rng, n, 1.0e-5, complex_dtype=is_cpx)
        for _ in range(batch_b)
    ], axis=0)
    m_dev_s = device_put_process_local(m_small, face_sh) if face_sh is not None else jnp.asarray(m_small)
    res3 = _metric_inverse_root(m_dev_s, matmul=base_mm, tolerance=tol, matrix_sharding=face_sh)
    assert len(res3) == 3 and bool(np.all(jax.device_get(res3[1])))


def test_metric_inverse_root_taylor_bound_fallthrough_to_newton_schulz():
    """When the Taylor certified bound exceeds ``target`` (e.g. non-Hermitian ||E||_1 >> ||E||_inf),
    ``_metric_inverse_root`` routes via ONE 3-way ``lax.switch`` cleanly to Newton–Schulz."""
    import ast
    import inspect
    import textwrap
    import jax
    import jax.numpy as jnp
    from gw.tangential_reduction import _metric_inverse_root

    # Structural P1-2 check: single 3-way jax.lax.switch with zero sequential lax.cond
    # so err / corr_a / corr_m_a are never held live across the Newton–Schulz branch.
    tree = ast.parse(textwrap.dedent(inspect.getsource(_metric_inverse_root)))
    lax_calls = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("switch", "cond")
    ]
    assert lax_calls == ["switch"], f"expected 1 lax.switch and 0 lax.cond, got {lax_calls}"

    jax.config.update("jax_enable_x64", True)
    n = 16
    # Non-Hermitian E with small ||E||_inf = 1.5e-5 (one column filled with 1.5e-5)
    # so ||E||_1 = n * 1.5e-5 = 2.4e-4 > taylor2_cutoff -> triggers NS fallback cleanly.
    e = np.zeros((1, n, n), dtype=np.complex128)
    e[0, :, 0] = 1.5e-5
    m = np.eye(n, dtype=np.complex128)[None] - e

    calls = {"n": 0}

    def _spy_mm(a, b, **kw):
        jax.debug.callback(lambda _: calls.__setitem__("n", calls["n"] + 1), jnp.int32(0))
        return _local_mm(a, b, **kw)

    corr, ok, diag = _metric_inverse_root(jnp.asarray(m), matmul=_spy_mm, tolerance=1.0e-10)
    jax.effects_barrier()
    assert bool(np.asarray(ok)[0])
    assert int(np.asarray(diag["metric_inverse_root_iterations"])[0]) >= 2
    assert calls["n"] >= 8
    c_np = np.asarray(corr)[0]
    assert np.linalg.norm(c_np @ m[0] @ c_np - np.eye(n)) < 1.0e-13


# ---------------------------------------------------------------------------
# 2. even_keep_stage GEMM count reduction & duplicate-metric elimination parity
# ---------------------------------------------------------------------------

def test_even_keep_stage_gemm_count_and_exact_parity():
    """Verify ``even_keep_stage`` drops from 15 to 6 (or 5) R^3 GEMMs while preserving
    < 1e-12 parity on poles, residues, M1/M3 moments, and retained_metric_relative."""
    import jax
    import jax.numpy as jnp
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import even_keep_stage, even_output_stage

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(3201)
    n_out, side, k_keep, r_inf = 20, 16, 12, 4

    # Construct an exact PSD equilibrated Gram G_eq with k_keep retained eigenvalues
    # and a slightly perturbed eigenbasis u_pert giving ||I - Z^H G_eq Z||_inf ~ 1.77e-6.
    q_true = _rand_unitary(rng, side, complex_dtype=True)
    eigs_g = np.concatenate([
        np.geomspace(1.0e-14, 1.0e-11, side - k_keep),
        np.geomspace(1.0e-4, 1.0, k_keep),
    ])
    g_eq_np = (q_true * eigs_g[None, :]) @ q_true.conj().T
    g_eq_np = 0.5 * (g_eq_np + g_eq_np.conj().T)

    # Physical H_eq = X^H T X with positive poles on the kept span.
    q_h = _rand_unitary(rng, side, complex_dtype=True)
    poles_true = np.geomspace(0.4, 8.0, side)
    h_eq_np = (q_h * poles_true[None, :]) @ q_h.conj().T
    h_eq_np = 0.5 * (h_eq_np + h_eq_np.conj().T)

    o_eq_np = (rng.standard_normal((n_out, side)) + 1j * rng.standard_normal((n_out, side))) / np.sqrt(n_out)
    g_inf_np = g_eq_np[:, -r_inf:]

    # Perturb u by a tiny anti-Hermitian rotation on the kept block so ||E||_inf ~ 1.77e-6.
    a_skew = rng.standard_normal((side, side)) + 1j * rng.standard_normal((side, side))
    a_skew = 0.5 * (a_skew - a_skew.conj().T)
    u_pert = q_true @ (np.eye(side) + 3.0e-8 * a_skew)
    # Check actual initial ||E||_inf sits squarely in the 2-term Taylor band (9e-8, 2e-5].
    z0 = u_pert[:, -k_keep:] / np.sqrt(eigs_g[-k_keep:])[None, :]
    m0 = z0.conj().T @ g_eq_np @ z0
    d0 = float(np.max(np.sum(np.abs(np.eye(k_keep) - m0), axis=-1)))
    assert 1.0e-7 < d0 < 2.0e-5, f"expected d0 in 2-term Taylor regime, got {d0:.3e}"

    stage_in = dict(
        g_eq=jnp.asarray(g_eq_np[None]),
        h_eq=jnp.asarray(h_eq_np[None]),
        output_eq=jnp.asarray(o_eq_np[None]),
        g_inf=jnp.asarray(g_inf_np[None]),
        scale=jnp.ones((1, side), dtype=jnp.float64),
        diagonal_ok=jnp.ones((1,), dtype=bool),
        rounding_bound=jnp.zeros((1,), dtype=jnp.float64),
    )

    sq_gemms = {"n": 0}

    def _counting_mm(a, b, **kw):
        # Count every runtime R/W-dimensioned GEMM (excluding n_out x R and W x r_inf rectangular projections).
        m_dim = int(a.shape[-1] if kw.get("transa", "N") != "N" else a.shape[-2])
        n_dim = int(b.shape[-2] if kw.get("transb", "N") != "N" else b.shape[-1])
        if m_dim == side and n_dim == side:
            jax.debug.callback(lambda _: sq_gemms.__setitem__("n", sq_gemms["n"] + 1), jnp.int32(0))
        return _local_mm(a, b, **kw)

    kept_out = even_keep_stage(
        stage_in, jnp.asarray(eigs_g[None]), jnp.asarray(u_pert[None]),
        matmul=_counting_mm, gates=gates,
    )
    jax.effects_barrier()
    # 2 (G_eq@Z, Z^H@G_eq@Z) + 1 (E@E) + 1 (Z@C) + 2 (H_eq@Z, Z^H@H_eq@Z) = 6 (was 15!).
    assert sq_gemms["n"] == 6, f"Expected 6 R^3 GEMMs on 2-term Taylor path, got {sq_gemms['n']}"
    assert int(np.asarray(kept_out["m_metric_inverse_root_iterations"])[0]) == 1
    assert bool(np.asarray(kept_out["metric_ok"])[0])

    # Run Stage 3 (Ritz eigh + even_output_stage) and compare against an exact NS reference.
    poles_opt, rot_opt = jnp.linalg.eigh(kept_out["t"])
    model_opt, _, (red_opt, zero_opt, ret_opt, _) = even_output_stage(
        kept_out, poles_opt, rot_opt, matmul=_local_mm, gates=gates,
    )
    assert bool(np.asarray(zero_opt["zero_policy"])[0])
    assert float(np.asarray(ret_opt["M1"])[0]) < 1.0e-12
    assert float(np.asarray(ret_opt["M3"])[0]) < 1.0e-12
    assert float(np.asarray(red_opt["retained_metric_relative"])[0]) < 1.0e-12

    # Reference: exact Newton-Schulz + explicit recomputed Z_new^H G_eq Z_new.
    z_ref = np.zeros((side, side), dtype=np.complex128)
    z_ref[:, -k_keep:] = z0
    m_ref_in = np.eye(side, dtype=np.complex128)
    m_ref_in[-k_keep:, -k_keep:] = 0.5 * (m0 + m0.conj().T)
    c_ref = _reference_newton_schulz(m_ref_in[None])[0]
    z_ref = z_ref @ c_ref
    z_ref[:, :-k_keep] = 0.0
    m_ref_after = z_ref.conj().T @ g_eq_np @ z_ref
    np.testing.assert_allclose(m_ref_after[-k_keep:, -k_keep:], np.eye(k_keep), atol=1.0e-12)
    h_ref = z_ref.conj().T @ h_eq_np @ z_ref
    t_ref = 0.5 * (h_ref[-k_keep:, -k_keep:] + h_ref[-k_keep:, -k_keep:].conj().T)
    poles_ref, rot_ref = np.linalg.eigh(t_ref)
    b_ref = o_eq_np @ z_ref[:, -k_keep:] @ rot_ref

    b_opt = np.asarray(model_opt[0])[0]
    p_opt = np.asarray(model_opt[1])[0]
    a_opt = np.asarray(model_opt[2])[0]
    assert int(a_opt.sum()) == k_keep
    np.testing.assert_allclose(np.sort(p_opt[a_opt]), poles_ref, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(
        b_opt[:, a_opt] @ b_opt[:, a_opt].conj().T,
        b_ref @ b_ref.conj().T,
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    # Also check exact eigenbasis (d0 <= 9e-8 -> 1-term Taylor / identity): <= 5 R^3 GEMMs!
    sq_gemms_exact = {"n": 0}

    def _counting_mm2(a, b, **kw):
        m_dim = int(a.shape[-1] if kw.get("transa", "N") != "N" else a.shape[-2])
        n_dim = int(b.shape[-2] if kw.get("transb", "N") != "N" else b.shape[-1])
        if m_dim == side and n_dim == side:
            jax.debug.callback(lambda _: sq_gemms_exact.__setitem__("n", sq_gemms_exact["n"] + 1), jnp.int32(0))
        return _local_mm(a, b, **kw)

    even_keep_stage(
        stage_in, jnp.asarray(eigs_g[None]), jnp.asarray(q_true[None]),
        matmul=_counting_mm2, gates=gates,
    )
    jax.effects_barrier()
    assert sq_gemms_exact["n"] == 5, f"Expected 5 R^3 GEMMs on <=9e-8 path, got {sq_gemms_exact['n']}"


# ---------------------------------------------------------------------------
# 3. Fix 2A: eliminate line:0 dense_cap_sum padding bloat
# ---------------------------------------------------------------------------

def test_dense_round_extent_estimate_eliminates_line0_padding_bloat():
    from gw.tangential_constructor import _dense_round_extent_estimate
    from runtime.padding import ladder_extent

    col_ext = lambda w: int(2 * ladder_extent(-(-max(1, int(w)) // 2)))

    # L6_mos2-like layout: 2 dense imaginary supports (width 1536), 1 dense line:0
    # (cap 768, actual rank 40), and 4 stored line panels in sample_span [3, 7).
    roles = [[
        {"role": "imaginary:0", "sample_id": 0, "conjugate": False},
        {"role": "imaginary:1", "sample_id": 1, "conjugate": False},
        {"role": "line:0", "sample_id": 2, "conjugate": False},
        {"role": "line:1", "sample_id": 3, "conjugate": False},
        {"role": "line:1", "sample_id": 3, "conjugate": True},
    ]]
    widths = [1536, 1536, 768, 768, 768]
    counts = np.array([[1410, 1410, 40, 300, 300]], dtype=np.int64)

    for exec_mode in ("face", "local"):
        est = _dense_round_extent_estimate(
            roles, counts, widths,
            half_states=5, real=1, line_lo=3, line_hi=7,
            column_extent=col_ext, execution=exec_mode,
        )
        # Old dense_cap_sum was 1536 + 1536 + 768 = 3840; new is 1536 + 1536 + col_ext(50) = 3136!
        assert est == 1536 + 1536 + col_ext(50), (exec_mode, est)
        assert 3840 - est >= 700

    # Saturated metal (line:0 count 240 with cap 256): stays capped at 256 (zero recompiles).
    widths_metal = [512, 512, 256]
    roles_metal = [[
        {"role": "imaginary:0", "sample_id": 0, "conjugate": False},
        {"role": "imaginary:1", "sample_id": 1, "conjugate": False},
        {"role": "line:0", "sample_id": 2, "conjugate": False},
    ]]
    counts_metal = np.array([[512, 512, 240]], dtype=np.int64)
    est_metal = _dense_round_extent_estimate(
        roles_metal, counts_metal, widths_metal,
        half_states=3, real=1, line_lo=10, line_hi=20,
        column_extent=col_ext, execution="face",
    )
    assert est_metal == 512 + 512 + 256

    # Ordered conjugate imaginary partner: face uses actual width, local keeps cap.
    roles_ord = [[
        {"role": "imaginary:0", "sample_id": 0, "conjugate": False},
        {"role": "imaginary:0", "sample_id": 0, "conjugate": True},
    ]]
    widths_ord = [1024, 1024]
    counts_ord = np.array([[1024, 60]], dtype=np.int64)
    assert _dense_round_extent_estimate(
        roles_ord, counts_ord, widths_ord,
        half_states=2, real=1, line_lo=5, line_hi=10,
        column_extent=col_ext, execution="face",
    ) == 1024 + col_ext(60)
    assert _dense_round_extent_estimate(
        roles_ord, counts_ord, widths_ord,
        half_states=2, real=1, line_lo=5, line_hi=10,
        column_extent=col_ext, execution="local",
    ) == 2048


# ---------------------------------------------------------------------------
# 4. Fix 2B: compact_ritz_carrier bucketing & fail-closed compact_width guard
# ---------------------------------------------------------------------------

def test_compact_ritz_carrier_bucketing_and_fail_closed_guard(mesh_2x2):
    import jax
    import jax.numpy as jnp
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import compact_ritz_carrier, even_keep_stage, face_ritz_carrier

    jax.config.update("jax_enable_x64", True)

    # L6_mos2 exact kept counts on 2x2 mesh: q0,q1,q2,q4 collapse onto ONE bucket (4608),
    # while q3 (5629 -> 6144 > 0.875 * 6400) stays at side=6400 (zero extra compile).
    side, kb = 6400, 11280
    fc = face_ritz_carrier(mesh_2x2, kb)
    got = [compact_ritz_carrier(mesh_2x2, side, k, keep_budget=kb, carrier=fc)
           for k in (4097, 4188, 4186, 5629, 4186)]
    assert got == [4608, 4608, 4608, 6400, 4608], got
    assert all(w % 2 == 0 for w in got)

    # Small side < min_side stays uncompacted (zero extra compiles).
    assert compact_ritz_carrier(mesh_2x2, 512, 128, keep_budget=512) == 512

    # Fail-closed guard: compact_width < retained count refuses eagerly AND inside @jit.
    n = 8
    g_eq = jnp.asarray(np.eye(n, dtype=np.complex128)[None])
    stage = dict(
        g_eq=g_eq, h_eq=g_eq, output_eq=g_eq,
        scale=jnp.ones((1, n), dtype=jnp.float64),
        diagonal_ok=jnp.ones((1,), dtype=bool),
        rounding_bound=jnp.zeros((1,), dtype=jnp.float64),
    )
    gamma = jnp.ones((1, n), dtype=jnp.float64)
    u = g_eq
    with pytest.raises(ValueError, match="GATE tangential_compact_width"):
        even_keep_stage(stage, gamma, u, matmul=_local_mm, gates=gates, compact_width=4)

    jitted_keep = jax.jit(
        lambda st, g, v: even_keep_stage(st, g, v, matmul=_local_mm, gates=gates, compact_width=4)
    )
    out_jit = jitted_keep(stage, gamma, u)
    assert not bool(np.asarray(out_jit["metric_ok"])[0])


# ---------------------------------------------------------------------------
# 5. End-to-end 2x2 mesh parity (face & batch, b=1 & b=2, padded & full-rank)
# ---------------------------------------------------------------------------

def _build_even_pencil_fixture(mesh, *, batch_b: int, n_out: int, k_ranks: list[int], width: int, iw: int, seed: int):
    """Build exact TRS-even tangential states, infinity panels, and host tables."""
    from gw.tangential_directions import port_extent
    from gw.tangential_local import round_tables

    rng = np.random.default_rng(seed)
    extent = port_extent(mesh)
    # Two well-separated finite imaginary s-nodes s = -u^2 (negative real s on the TRS-even route).
    s_nodes = [-0.25 + 0.0j, -4.0 + 0.0j]

    models = []
    for p in range(batch_b):
        k_p = int(k_ranks[p])
        poles = np.sort(rng.uniform(0.4, 8.0, k_p))
        c = (rng.standard_normal((n_out, k_p)) + 1j * rng.standard_normal((n_out, k_p))) / np.sqrt(n_out)
        models.append((poles, c))

    def eval_w(poles, c, s):
        return (c * (1.0 / (s - poles))[None, :]) @ c.conj().T

    def eval_dw(poles, c, s):
        return (c * (-1.0 / (s - poles) ** 2)[None, :]) @ c.conj().T

    def eval_m1(poles, c):
        return 0.5 * (c @ c.conj().T)

    def eval_m3(poles, c):
        return 0.5 * ((c * poles[None, :]) @ c.conj().T)

    states = []
    for s_val in s_nodes:
        qs = np.stack([_rand_unitary(rng, n_out, complex_dtype=True)[:, :width] for _ in range(batch_b)], axis=0)
        os_ = np.stack([eval_w(*models[p], s_val) @ qs[p] for p in range(batch_b)], axis=0)
        ds = np.stack([eval_dw(*models[p], s_val) @ qs[p] for p in range(batch_b)], axis=0)
        states.append((np.full(batch_b, s_val, np.complex128), qs, os_, ds))

    m1 = np.stack([eval_m1(*models[p]) for p in range(batch_b)], axis=0)
    m3 = np.stack([eval_m3(*models[p]) for p in range(batch_b)], axis=0)
    qi = np.stack([np.linalg.eigh(0.5 * (m1[p] + m1[p].conj().T))[1][:, -iw:] for p in range(batch_b)], axis=0)
    infinity = (
        qi,
        np.einsum("pij,pjk->pik", m1, qi),
        np.einsum("pij,pjk->pik", m3, qi),
    )

    counts = np.full((batch_b, len(states)), width, dtype=np.int64)
    w_carr = extent(width)
    iw_carr = extent(iw)
    widths = [w_carr] * len(states)
    tables = round_tables(
        counts, widths, [st[0][0] for st in states], [iw] * batch_b, iw_carr,
        column_extent=extent, ordered=False, odd_moments=False,
    )
    return states, infinity, tables, w_carr, iw_carr


def _place_even_fixture(states, infinity, w_carr: int, iw_carr: int, sharding):
    from common.collectives import device_put_process_local

    def _pad(a, w):
        return np.pad(a, ((0, 0), (0, 0), (0, w - a.shape[-1])))

    put = lambda a: device_put_process_local(np.asarray(a, dtype=np.complex128), sharding)
    placed_states = [
        (st[0], put(_pad(st[1], w_carr)), put(_pad(st[2], w_carr)), put(_pad(st[3], w_carr)))
        for st in states
    ]
    placed_inf = tuple(put(_pad(a, iw_carr)) for a in infinity)
    return placed_states, placed_inf


@pytest.mark.parametrize("batch_b", [1, 2])
@pytest.mark.parametrize("mode", ["padded_low_rank", "full_rank"])
def test_face_reduce_even_compact_end_to_end_parity_2x2_face_and_batch(mesh_2x2, batch_b, mode):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_constructor import _face_reduce_even_compact
    from gw.tangential_execution import face_reduce_decoupled
    from gw.tangential_local import BATCH, reduce_round

    jax.config.update("jax_enable_x64", True)
    n_out = 24
    if mode == "padded_low_rank":
        # Pencil side = 2 * 10 + 4 = 24, while true physical rank is 6 (or [4, 8] for b=2),
        # forcing r_keep < side compaction on 2x2!
        width, iw = 10, 4
        k_ranks = [6] if batch_b == 1 else [4, 8]
    else:
        # Pencil side = 2 * 4 + 4 = 12, true physical rank = 24 >= side -> full rank (no compaction).
        width, iw = 4, 4
        k_ranks = [24] * batch_b

    states, infinity, tables, w_carr, iw_carr = _build_even_pencil_fixture(
        mesh_2x2,
        batch_b=batch_b,
        n_out=n_out,
        k_ranks=k_ranks,
        width=width,
        iw=iw,
        seed=3301 + 10 * batch_b + (0 if mode == "padded_low_rank" else 1),
    )
    side = int(tables["active"].shape[-1])
    face_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    plan_side = _local_eigenplan(mesh_2x2, side)

    # 1. Compacted face route (_face_reduce_even_compact with min_side=0 so small side compacts).
    fs_c, fi_c = _place_even_fixture(states, infinity, w_carr, iw_carr, face_sh)
    resolved_widths = []

    def _resolve_ritz(r_keep_w: int):
        resolved_widths.append(int(r_keep_w))
        return _local_eigenplan(mesh_2x2, int(r_keep_w)), None

    m_cmp, _, _, diag_cmp, _, r_keep = _face_reduce_even_compact(
        fs_c, fi_c, tables,
        mesh=mesh_2x2,
        eigh_plans=(plan_side, plan_side),
        width=batch_b,
        keep_budget=None,
        carrier=None,
        consume_states=True,
        resolve_ritz_plan=_resolve_ritz,
        min_side=0,
    )
    assert m_cmp[0].sharding.spec == P(None, "x", "y")
    assert int(m_cmp[0].shape[-1]) == r_keep
    if mode == "padded_low_rank":
        assert r_keep < side, f"expected compaction r_keep < side={side}, got {r_keep}"
        assert resolved_widths == [r_keep]
        assert r_keep % 2 == 0
    else:
        assert r_keep == side
        assert resolved_widths == []

    # 2. Uncompacted decoupled face route reference.
    fs_ref, fi_ref = _place_even_fixture(states, infinity, w_carr, iw_carr, face_sh)
    m_ref, _, _, diag_ref = face_reduce_decoupled(
        fs_ref, fi_ref, tables,
        mesh=mesh_2x2,
        eigh_plans=(plan_side, plan_side),
        width=batch_b,
        ordered=False,
        odd_moments=False,
        keep_budget=None,
        carrier=None,
        consume_states=True,
    )

    # 3. Local batch route reference (padded to P=4 slots for 2x2 batch layout).
    p_ranks = int(mesh_2x2.size)
    idx_pad = [min(i, batch_b - 1) for i in range(p_ranks)]
    st_pad = [(st[0][idx_pad], st[1][idx_pad], st[2][idx_pad], st[3][idx_pad]) for st in states]
    inf_pad = tuple(a[idx_pad] for a in infinity)
    tab_pad = {
        k: (v[idx_pad] if isinstance(v, np.ndarray) and v.shape[0] == batch_b else v)
        for k, v in tables.items()
    }
    bs_loc, bi_loc = _place_even_fixture(st_pad, inf_pad, w_carr, iw_carr, NamedSharding(mesh_2x2, P(BATCH)))
    m_loc, _, _, diag_loc = reduce_round(
        bs_loc, bi_loc, tab_pad,
        real=batch_b,
        mesh_xy=mesh_2x2,
        native_eigh=plan_side.native_fn,
        ordered=False,
        odd_moments=False,
        keep_budget=None,
    )

    # Compare compacted face vs uncompacted face AND local batch across all physical parents.
    b_cmp, p_cmp, a_cmp = (np.asarray(jax.device_get(x)) for x in m_cmp)
    b_ref, p_ref, a_ref = (np.asarray(jax.device_get(x)) for x in m_ref)
    b_loc, p_loc, a_loc = (np.asarray(jax.device_get(x))[:batch_b] for x in m_loc)

    red_cmp, zero_cmp, ret_cmp, _ = jax.tree.map(np.asarray, diag_cmp)
    red_ref, zero_ref, ret_ref, _ = jax.tree.map(np.asarray, diag_ref)
    red_loc, zero_loc, ret_loc, _ = jax.tree.map(lambda x: np.asarray(x)[:batch_b], diag_loc)

    assert np.all(red_cmp["gram_valid"]) and np.all(red_cmp["retained_metric_positive"])
    assert np.all(red_cmp["ritz_eigh_finite"]) and np.all(zero_cmp["zero_policy"])
    assert np.array_equal(red_cmp["retained_rank"], red_ref["retained_rank"])
    assert np.array_equal(red_cmp["retained_rank"], red_loc["retained_rank"])
    assert np.all(red_cmp["retained_metric_relative"] < 1.0e-12)
    assert np.all(ret_cmp["M1"] < 1.0e-12) and np.all(ret_cmp["M3"] < 1.0e-12)
    np.testing.assert_allclose(ret_cmp["M1"], ret_ref["M1"], rtol=1.0e-6, atol=1.0e-12)
    np.testing.assert_allclose(ret_cmp["M3"], ret_ref["M3"], rtol=1.0e-6, atol=1.0e-12)
    np.testing.assert_allclose(ret_cmp["M1"], ret_loc["M1"], rtol=1.0e-6, atol=1.0e-12)
    np.testing.assert_allclose(ret_cmp["M3"], ret_loc["M3"], rtol=1.0e-6, atol=1.0e-12)

    s_probe = -1.2 + 0.35j
    for p in range(batch_b):
        k_c = int(a_cmp[p].sum())
        assert k_c == int(a_ref[p].sum()) == int(a_loc[p].sum())
        np.testing.assert_allclose(p_cmp[p, :k_c], p_ref[p, :k_c], rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(p_cmp[p, :k_c], p_loc[p, :k_c], rtol=1.0e-12, atol=1.0e-12)

        # Residue M1 / M3 and off-axis transfer function W(s) invariant to pole gauge.
        for (ba, pa, ka), (bb, pb, kb_i), tag in (
            ((b_cmp[p], p_cmp[p], k_c), (b_ref[p], p_ref[p], k_c), "cmp_vs_face"),
            ((b_cmp[p], p_cmp[p], k_c), (b_loc[p], p_loc[p], k_c), "cmp_vs_batch"),
        ):
            ba_k, pa_k = ba[:, :ka], pa[:ka]
            bb_k, pb_k = bb[:, :kb_i], pb[:kb_i]
            np.testing.assert_allclose(ba_k @ ba_k.conj().T, bb_k @ bb_k.conj().T, rtol=1.0e-12, atol=1.0e-12, err_msg=tag)
            np.testing.assert_allclose(
                (ba_k * pa_k[None, :]) @ ba_k.conj().T,
                (bb_k * pb_k[None, :]) @ bb_k.conj().T,
                rtol=1.0e-12,
                atol=1.0e-12,
                err_msg=tag,
            )
            wa = (ba_k / (s_probe - pa_k)[None, :]) @ ba_k.conj().T
            wb = (bb_k / (s_probe - pb_k)[None, :]) @ bb_k.conj().T
            np.testing.assert_allclose(wa, wb, rtol=1.0e-12, atol=1.0e-12, err_msg=tag)


def test_one_round_extent_is_tight_and_tiles_the_mesh(mesh_2x2):
    """A pencil no other round repeats holds its directions with few zero columns, in blocks of 256."""
    from gw.tangential_directions import one_round_extent, port_extent
    from gw.tangential_local import round_tables

    rungs = port_extent(mesh_2x2)
    for counts, infinity in (((194,) * 32 + (776,) * 4, 512), ((833, 833, 685, 7093), 3584), ((5, 3), 4)):
        extent, least = one_round_extent([counts], infinity, mesh_2x2)
        tables = round_tables([counts], [rungs(c) for c in counts], [0j] * len(counts), [infinity], infinity,
                              column_extent=extent, ordered=False, odd_moments=False, min_extent=least)
        side = tables["active"].shape[-1]
        assert sum(counts) + infinity <= side <= 1.07 * (sum(counts) + infinity) + 2 * len(counts)
        assert side % 2 == 0 and (side < 4096 or side % 512 == 0)
        assert side <= rungs(sum(rungs(c) for c in counts)) + infinity


# ---------------------------------------------------------------------------
# 6. Wave 4: bounded 2-rung r_keep compaction cache
# ---------------------------------------------------------------------------

def test_bounded_two_rung_compact_ritz_history_cache(mesh_2x2):
    """2-rung bounded history lets Rounds 1+ compact after wide Round 0 while capping compiled rungs <= 2."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_constructor import _face_reduce_even_compact, _select_bounded_compact_width

    jax.config.update("jax_enable_x64", True)

    # (a) L6_mos2 sequence: Round 0 (q3 -> 6400) does NOT block Rounds 1-4 from compacting to 4608,
    #     and subsequent distinct widths snap cleanly up onto the 2 cached rungs {4608, 6400}.
    base_w = 6400
    rungs: tuple[int, ...] = ()
    chosen_seq: list[int] = []
    for req in (6400, 4608, 4608, 3584, 5120, 4608):
        w_sel, rungs = _select_bounded_compact_width(req, base_w, rungs)
        assert w_sel >= req and w_sel <= base_w
        assert len(rungs) <= 2 and list(rungs) == sorted(rungs)
        chosen_seq.append(w_sel)
    assert chosen_seq == [6400, 4608, 4608, 4608, 6400, 4608]
    assert rungs == (4608, 6400)
    assert len(set(chosen_seq)) <= 2

    # (b) Adversarial rising sequence: once 2 compact rungs are cached, larger requests snap to base_w
    #     without ever truncating below req or growing the cache past 2 entries.
    rungs_adv: tuple[int, ...] = ()
    adv_seq: list[int] = []
    for req in (3072, 4608, 5120, 5632, 2560, 4096):
        w_sel, rungs_adv = _select_bounded_compact_width(req, base_w, rungs_adv)
        assert w_sel >= req and w_sel <= base_w
        assert len(rungs_adv) <= 2 and list(rungs_adv) == sorted(rungs_adv)
        adv_seq.append(w_sel)
    assert adv_seq == [3072, 4608, 6400, 6400, 3072, 4608]
    assert rungs_adv == (3072, 4608)

    # (c) End-to-end _face_reduce_even_compact: given Round-0 history=(side,), Round 1 still compacts < side!
    states, infinity, tables, w_carr, iw_carr = _build_even_pencil_fixture(
        mesh_2x2, batch_b=1, n_out=24, k_ranks=[6], width=10, iw=4, seed=3401,
    )
    side = int(tables["active"].shape[-1])
    face_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    plan_side = _local_eigenplan(mesh_2x2, side)
    fs_c, fi_c = _place_even_fixture(states, infinity, w_carr, iw_carr, face_sh)
    _, _, _, diag_c, _, r_keep_1 = _face_reduce_even_compact(
        fs_c, fi_c, tables,
        mesh=mesh_2x2, eigh_plans=(plan_side, plan_side), width=1,
        keep_budget=None, carrier=None, consume_states=True,
        resolve_ritz_plan=lambda rw: (_local_eigenplan(mesh_2x2, int(rw)), None),
        min_side=0, compact_rungs=(side,),
    )
    assert r_keep_1 < side, f"Round 1 should compact below side={side} even after Round 0 used side; got {r_keep_1}"
    assert bool(np.asarray(diag_c[0]["retained_metric_positive"])[0])

    # (d) Real lxkit.memory.contexts() returns a Term (not int); verify .at(P) evaluates cleanly
    #     and tangential_constructor._resolve_compact_ritz uses .at(...) rather than int(contexts()).
    from pathlib import Path
    from lxkit import memory as _lx_mem
    ctx_term = _lx_mem.contexts()
    assert isinstance(ctx_term, _lx_mem.Term)
    assert int(ctx_term.at(int(mesh_2x2.size))) >= 0
    tc_src = (Path(__file__).resolve().parents[2] / "src/gw/tangential_constructor.py").read_text(encoding="utf-8")
    assert "int(_lx_mem_c.contexts())" not in tc_src
    assert "_lx_mem_c.contexts().at(" in tc_src


