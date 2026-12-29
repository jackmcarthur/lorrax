"""Unit & HLO-memory regression tests for scanned HPD/LU and fused batch Dyson (gpu_5 fix).

Verifies:
1. ``distrib_la.local_lu.solve_local_hpd_or_lu``:
   - Single symmetrization via ``jax.lax.linalg.cholesky(a, symmetrize_input=bool(check_hermitian))``
     (zero redundant ``a_h`` allocation).
   - Per-matrix ``lax.scan(..., unroll=1)`` for large batched stacks (``k_batch > 1`` and
     ``n^2 * itemsize >= 1 MiB``) vs batched execution for tiny stacks, across ``float64`` and
     ``complex128``, 2D matrix RHS and 1D vector RHS, 3D and 4D leading batch shapes, and
     mixed HPD + Hermitian-indefinite + non-Hermitian batches (proving independent per-slice
     HPD-vs-LU dispatch).
   - Exact parity ``< 1e-13`` against ``jnp.linalg.solve``.
2. ``gw.w_dyson._fused_batch_sym_dyson_program``:
   - Scanned per-matrix path (``k_loc > 1, n_ext >= 256``) matches unscanned reference to
     ``< 1e-13`` for both ``has_dchi=False`` (``dyson_sym_wc``) and ``has_dchi=True``
     (``dyson_sym_pair``), across ``output_layout="face"`` (donated & undonated),
     ``output_layout="batch"``, and scalar / size-1 ``pref`` shapes.
   - Compiled HLO ``temp_size_in_bytes`` matches the pre-regression ``_to_batch`` floor at
     the exact ``gpu_5`` shape (``nq=16, n=1024, P=4``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 virtual CPU devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_hpd(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    m = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        m = m + 1j * rng.standard_normal((n, n))
    a = (m @ m.conj().T) / float(n) + 2.0 * np.eye(n, dtype=dtype)
    return (0.5 * (a + a.conj().T)).astype(dtype)


def _make_indef_herm(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    m = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        m = m + 1j * rng.standard_normal((n, n))
    a = 0.5 * (m + m.conj().T) / float(np.sqrt(n))
    diag = np.linspace(-3.0, 3.0, n)
    diag[np.abs(diag) < 0.5] = 0.75
    a[np.diag_indices(n)] = diag
    return a.astype(dtype)


def _make_non_herm(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    a = _make_hpd(rng, n, dtype)
    skew = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        skew = skew + 1j * rng.standard_normal((n, n))
    skew = 0.5 * (skew - skew.conj().T)
    return (a + 0.3 * skew + (0.25j * np.eye(n) if np.issubdtype(dtype, np.complexfloating) else 0.3 * np.triu(np.ones((n, n)), 1))).astype(dtype)


def _rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(got - ref) / max(1e-30, float(np.linalg.norm(ref))))


@pytest.mark.parametrize("dtype,n_large", [(np.float64, 368), (np.complex128, 256)])
def test_solve_local_hpd_or_lu_scanned_batched_parity_and_per_slice_dispatch(
    dtype, n_large, monkeypatch,
):
    """Per-matrix scan at >= 1 MiB gives <1e-13 parity and independent per-slice HPD/LU dispatch."""
    import distrib_la
    from distrib_la.local_lu import _HPD_SCAN_MIN_MATRIX_BYTES, solve_local_hpd_or_lu

    assert n_large * n_large * np.dtype(dtype).itemsize >= _HPD_SCAN_MIN_MATRIX_BYTES
    rng = np.random.default_rng(20261229 if dtype is np.complex128 else 20261230)

    chol_calls: list[bool] = []
    lu_calls: list[int] = []
    orig_chol = jax.lax.linalg.cholesky
    orig_solve = distrib_la.solve_local

    def _spy_chol(x, *, symmetrize_input=True):
        sym_flag = bool(symmetrize_input)
        jax.debug.callback(lambda: chol_calls.append(sym_flag))
        return orig_chol(x, symmetrize_input=symmetrize_input)

    def _spy_lu(a, b):
        jax.debug.callback(lambda: lu_calls.append(1))
        return orig_solve(a, b)

    monkeypatch.setattr(jax.lax.linalg, "cholesky", _spy_chol)
    monkeypatch.setattr(distrib_la, "solve_local", _spy_lu)

    run_checked = jax.jit(solve_local_hpd_or_lu)
    run_unchecked = jax.jit(lambda a, b: solve_local_hpd_or_lu(a, b, check_hermitian=False))

    # 1. Small batch (n=16, < 1 MiB) stays batched (1 Cholesky call for the whole batch).
    n_small = 16
    a_sm = np.stack([_make_hpd(rng, n_small, dtype) for _ in range(3)], axis=0)
    b_sm = (
        rng.standard_normal((3, n_small, 4))
        + (1j * rng.standard_normal((3, n_small, 4)) if dtype is np.complex128 else 0.0)
    ).astype(dtype)
    chol_calls.clear()
    lu_calls.clear()
    x_sm = np.asarray(run_checked(jnp.asarray(a_sm), jnp.asarray(b_sm)))
    jax.effects_barrier()
    assert chol_calls == [True] and len(lu_calls) == 0
    ref_sm = np.asarray(jnp.linalg.solve(jnp.asarray(a_sm), jnp.asarray(b_sm)))
    assert _rel_err(x_sm, ref_sm) < 1e-13

    # 2. Large batched HPD (k=3, >= 1 MiB/matrix) scans per matrix -> 3 Cholesky, 0 LU.
    a_hpd3 = np.stack([_make_hpd(rng, n_large, dtype) for _ in range(3)], axis=0)
    b_mat3 = (
        rng.standard_normal((3, n_large, 5))
        + (1j * rng.standard_normal((3, n_large, 5)) if dtype is np.complex128 else 0.0)
    ).astype(dtype)
    chol_calls.clear()
    lu_calls.clear()
    x_mat3 = np.asarray(run_checked(jnp.asarray(a_hpd3), jnp.asarray(b_mat3)))
    jax.effects_barrier()
    assert chol_calls == [True, True, True] and len(lu_calls) == 0
    ref_mat3 = np.asarray(jnp.linalg.solve(jnp.asarray(a_hpd3), jnp.asarray(b_mat3)))
    assert _rel_err(x_mat3, ref_mat3) < 1e-13

    # 1D vector RHS (3, n_large) also scans cleanly and matches exact solve to < 1e-13.
    b_vec3 = b_mat3[:, :, 0]
    chol_calls.clear()
    lu_calls.clear()
    x_vec3 = np.asarray(run_checked(jnp.asarray(a_hpd3), jnp.asarray(b_vec3)))
    jax.effects_barrier()
    assert x_vec3.shape == (3, n_large)
    assert chol_calls == [True, True, True] and len(lu_calls) == 0
    ref_vec3 = np.asarray(jnp.linalg.solve(jnp.asarray(a_hpd3), jnp.asarray(b_vec3)[..., None])[..., 0])
    assert _rel_err(x_vec3, ref_vec3) < 1e-13

    # check_hermitian=False forwards symmetrize_input=False with zero redundant symmetrization.
    chol_calls.clear()
    lu_calls.clear()
    x_unchk = np.asarray(run_unchecked(jnp.asarray(a_hpd3), jnp.asarray(b_mat3)))
    jax.effects_barrier()
    assert chol_calls == [False, False, False] and len(lu_calls) == 0
    assert _rel_err(x_unchk, ref_mat3) < 1e-13

    # 3. Mixed batch [HPD, HPD, Hermitian-indefinite, non-Hermitian]:
    #    proves per-slice HPD-vs-LU fallback (slices 0,1 stay on Cholesky; slice 2 tries
    #    Cholesky then falls back to LU; slice 3 skips Cholesky completely -> LU only).
    a_mix = np.stack([
        _make_hpd(rng, n_large, dtype),
        _make_hpd(rng, n_large, dtype),
        _make_indef_herm(rng, n_large, dtype),
        _make_non_herm(rng, n_large, dtype),
    ], axis=0)
    b_mix = (
        rng.standard_normal((4, n_large, 4))
        + (1j * rng.standard_normal((4, n_large, 4)) if dtype is np.complex128 else 0.0)
    ).astype(dtype)
    chol_calls.clear()
    lu_calls.clear()
    x_mix = np.asarray(run_checked(jnp.asarray(a_mix), jnp.asarray(b_mix)))
    jax.effects_barrier()
    assert len(chol_calls) == 3, f"expected 3 Cholesky tries (2 HPD + 1 indef), got {len(chol_calls)}"
    assert len(lu_calls) == 2, f"expected 2 LU solves (1 indef + 1 non-Herm), got {len(lu_calls)}"
    ref_mix = np.asarray(jnp.linalg.solve(jnp.asarray(a_mix), jnp.asarray(b_mix)))
    for i in range(4):
        assert _rel_err(x_mix[i], ref_mix[i]) < 1e-13, f"slice {i} error exceeded 1e-13"

    # 4. 4D leading batch (2, 2, n_large, n_large) with both matrix and vector RHS.
    a_4d = a_mix.reshape((2, 2, n_large, n_large))
    b_4d = b_mix.reshape((2, 2, n_large, 4))
    x_4d = np.asarray(run_checked(jnp.asarray(a_4d), jnp.asarray(b_4d)))
    assert x_4d.shape == (2, 2, n_large, 4)
    assert _rel_err(x_4d, ref_mix.reshape((2, 2, n_large, 4))) < 1e-13

    b_4d_vec = b_mix[:, :, 0].reshape((2, 2, n_large))
    x_4d_vec = np.asarray(run_checked(jnp.asarray(a_4d), jnp.asarray(b_4d_vec)))
    assert x_4d_vec.shape == (2, 2, n_large)
    assert _rel_err(x_4d_vec, ref_mix[:, :, 0].reshape((2, 2, n_large))) < 1e-13


def test_fused_batch_sym_dyson_program_scanned_wc_and_pair_parity(mesh2x2):
    """Scanned _fused_batch_sym_dyson_program (k_loc=2, n_ext=256) matches unscanned ref < 1e-13."""
    from common import collectives
    from distrib_la import batch_layout
    from gw import w_dyson

    rng = np.random.default_rng(20261231)
    nq, n_ext = 8, 256  # k_loc = nq // 4 = 2 > 1 and n_ext >= 256 -> scanned path
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    rep = NamedSharding(mesh2x2, P())
    pref = 0.35

    h_np = np.empty((nq, n_ext, n_ext), dtype=np.complex128)
    chi_np = np.empty((nq, n_ext, n_ext), dtype=np.complex128)
    dchi_np = np.empty((nq, n_ext, n_ext), dtype=np.complex128)
    for q in range(nq):
        h_np[q] = 0.25 * _make_hpd(rng, n_ext, np.complex128)
        if q % 2 == 0:
            # HPD Dyson operator: I - pref * H chi H >= I (chi Hermitian NSD)
            chi_np[q] = -0.15 * _make_hpd(rng, n_ext, np.complex128)
        elif q % 4 == 1:
            # Non-Hermitian real-axis chi -> skips Cholesky, runs LU
            chi_np[q] = 0.08 * _make_non_herm(rng, n_ext, np.complex128)
        else:
            # Indefinite Hermitian chi (large positive mode makes I - X indefinite) -> LU fallback
            chi_np[q] = 1.5 * _make_indef_herm(rng, n_ext, np.complex128)
        dchi_np[q] = 0.04 * (
            rng.standard_normal((n_ext, n_ext)) + 1j * rng.standard_normal((n_ext, n_ext))
        )

    # Unscanned reference via dyson_sym_wc / dyson_sym_pair + exact jnp.linalg.solve.
    wc_ref, dwc_ref = w_dyson.dyson_sym_pair(
        jnp.asarray(h_np),
        jnp.asarray(chi_np),
        jnp.asarray(dchi_np),
        n=n_ext,
        pref=np.complex128(pref),
        mm=jnp.matmul,
        solve=jnp.linalg.solve,
    )
    wc_ref_np = np.asarray(wc_ref)
    dwc_ref_np = np.asarray(dwc_ref)

    pref_0d = collectives.device_put_process_local(np.complex128(pref), rep)
    pref_1d = collectives.device_put_process_local(np.asarray([pref], dtype=np.complex128), rep)

    # 1. dyson_sym_wc (has_dchi=False), face layout (donated & undonated) + size-1 pref
    for donate_chi, pref_arg in ((True, pref_0d), (False, pref_1d)):
        h_d = collectives.device_put_process_local(h_np, face)
        chi_d = collectives.device_put_process_local(chi_np, face)
        prog_wc = w_dyson._fused_batch_sym_dyson_program(
            mesh2x2, n_ext, has_dchi=False, output_layout="face",
            donate_h=False, donate_chi=donate_chi,
        )
        wc_got = np.asarray(prog_wc(h_d, chi_d, pref_arg))
        assert _rel_err(wc_got, wc_ref_np) < 1e-13

    # 2. dyson_sym_pair (has_dchi=True), face layout (donated)
    h_d = collectives.device_put_process_local(h_np, face)
    chi_d = collectives.device_put_process_local(chi_np, face)
    dchi_d = collectives.device_put_process_local(dchi_np, face)
    prog_pair = w_dyson._fused_batch_sym_dyson_program(
        mesh2x2, n_ext, has_dchi=True, output_layout="face",
        donate_h=False, donate_chi=True, donate_dchi=True,
    )
    wc_p, dwc_p = prog_pair(h_d, chi_d, dchi_d, pref_0d)
    assert _rel_err(np.asarray(wc_p), wc_ref_np) < 1e-13
    assert _rel_err(np.asarray(dwc_p), dwc_ref_np) < 1e-13

    # 3. output_layout="batch" (both wc and pair)
    h_d = collectives.device_put_process_local(h_np, face)
    chi_d = collectives.device_put_process_local(chi_np, face)
    dchi_d = collectives.device_put_process_local(dchi_np, face)
    prog_pair_b = w_dyson._fused_batch_sym_dyson_program(
        mesh2x2, n_ext, has_dchi=True, output_layout="batch",
    )
    wc_b, dwc_b = prog_pair_b(h_d, chi_d, dchi_d, pref_0d)
    wc_ref_b = np.asarray(batch_layout(collectives.device_put_process_local(wc_ref_np, face), mesh2x2))
    dwc_ref_b = np.asarray(batch_layout(collectives.device_put_process_local(dwc_ref_np, face), mesh2x2))
    assert _rel_err(np.asarray(wc_b), wc_ref_b) < 1e-13
    assert _rel_err(np.asarray(dwc_b), dwc_ref_b) < 1e-13


def test_fused_batch_sym_dyson_program_hlo_temp_memory_floor(mesh2x2):
    """Exact gpu_5 shape (nq=16, n=1024, P=4): compiled temp memory stays at _to_batch floor."""
    from distrib_la.local_lu import solve_local_hpd_or_lu
    from gw import w_dyson

    mib = 1 << 20
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    rep = NamedSharding(mesh2x2, P())
    h_s = jax.ShapeDtypeStruct((16, 1024, 1024), jnp.complex128, sharding=face)
    c_s = jax.ShapeDtypeStruct((16, 1024, 1024), jnp.complex128, sharding=face)
    d_s = jax.ShapeDtypeStruct((16, 1024, 1024), jnp.complex128, sharding=face)
    p_s = jax.ShapeDtypeStruct((), jnp.complex128, sharding=rep)

    # 1. Fused Dyson wc (gpu_5): temp <= 384 MiB (was 512 MiB pre-fix; 352 MiB CPU / 256 MiB GPU).
    prog_wc = w_dyson._fused_batch_sym_dyson_program(
        mesh2x2, 1024, has_dchi=False, output_layout="face", donate_h=False, donate_chi=True,
    )
    comp_wc = prog_wc.lower(h_s, c_s, p_s).compile()
    ma_wc = comp_wc.memory_analysis()
    assert ma_wc is not None
    assert "while(" in comp_wc.as_text(), "scanned _fused_batch_sym_dyson_program must emit a while loop"
    assert ma_wc.temp_size_in_bytes <= 384 * mib, (
        f"gpu_5 fused wc temp regression: {ma_wc.temp_size_in_bytes / mib:.1f} MiB > 384 MiB"
    )

    # 2. Fused Dyson pair (has_dchi=True): temp <= 512 MiB (480 MiB CPU, vs 592 MiB naive scan).
    prog_pair = w_dyson._fused_batch_sym_dyson_program(
        mesh2x2, 1024, has_dchi=True, output_layout="face",
        donate_h=False, donate_chi=True, donate_dchi=True,
    )
    comp_pair = prog_pair.lower(h_s, c_s, d_s, p_s).compile()
    ma_pair = comp_pair.memory_analysis()
    assert ma_pair is not None
    assert ma_pair.temp_size_in_bytes <= 512 * mib, (
        f"gpu_5 fused pair temp regression: {ma_pair.temp_size_in_bytes / mib:.1f} MiB > 512 MiB"
    )

    # 3. Standalone solve_local_hpd_or_lu((4, 1024, 1024)): temp <= 160 MiB (was 320 MiB pre-fix).
    a_s = jax.ShapeDtypeStruct((4, 1024, 1024), jnp.complex128)
    b_s = jax.ShapeDtypeStruct((4, 1024, 1024), jnp.complex128)
    comp_lu = jax.jit(solve_local_hpd_or_lu).lower(a_s, b_s).compile()
    ma_lu = comp_lu.memory_analysis()
    assert ma_lu is not None
    assert ma_lu.temp_size_in_bytes <= 160 * mib, (
        f"solve_local_hpd_or_lu temp regression: {ma_lu.temp_size_in_bytes / mib:.1f} MiB > 160 MiB"
    )
