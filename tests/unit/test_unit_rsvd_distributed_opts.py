"""Unit tests for Speedup #13b: distributed line-selection rSVD optimizations.

Exercises on a 2x2 CPU mesh (P = 4):
1. Complex-symmetric ``W^T = W`` (TRS-even TRIM ``q = -q``) one-sided Takagi path
   in ``_rsvd_face_distributed`` and ``_rsvd_face_kernel``:
   - ``< 1e-12`` parity vs exact NumPy SVD and general ``symmetric_complex=False``
     across high-dynamic-range (``s[20] = 1e-5``), slow-decay Takagi, and
     rank-deficient spectra;
   - ZERO ``mm_ct_fn`` calls and ZERO ``collective-permute`` of ``W`` in
     ``finish_dil_fn`` HLO;
   - fewer ``W @ V`` GEMMs than two-sided power iteration.
2. Non-symmetric ``W^T != W`` safety & strict TRS/TRIM gating:
   - ``symmetric_complex=False`` uses ``mm_ct_fn`` and matches exact SVD to ``< 1e-12``;
   - ``LineSelection`` / ``charge_line_selection`` disable ``symmetric_complex`` on
     ``ordered=True`` (broken-TRS magnetic SOC / vertex) and non-TRIM grids.
3. Warm-started adaptive ladder rungs (``ell_1 > ell_0``):
   - ``_rsvd_face_warm_seed`` preserves span, self-heals zero/NaN columns, and
     materializes zero replicated ``(n, ell)`` tensors;
   - warm-started distributed & face-kernel ladders converge cleanly with fewer
     or equal ``W`` GEMMs and ``< 1e-12`` certified accuracy.
4. Raised ``_use_chol_ortho`` cap (``ell <= 6144`` bounded by 4 GiB / 15% room)
   and amortized block-level host syncs (``<= 2`` ``jax.device_get`` calls on
   a converged round, down from per-half-step stalls).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import distrib_la
from common.collectives import device_put_process_local
from gw import tangential_directions as td


def _mesh2x2() -> Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip(f"Need >= 4 CPU devices for 2x2 mesh test, got {len(devs)}")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _rand_unitary(rng: np.random.Generator, rows: int, cols: int | None = None) -> np.ndarray:
    c = rows if cols is None else cols
    z = rng.standard_normal((rows, c)) + 1j * rng.standard_normal((rows, c))
    q, _ = np.linalg.qr(z)
    return q


def _projector_err(v_got: np.ndarray, v_ref: np.ndarray) -> float:
    return float(np.linalg.norm(v_got @ v_got.conj().T - v_ref @ v_ref.conj().T))


def _takagi_closure_err(w: np.ndarray, v_got: np.ndarray) -> float:
    wv = w @ v_got
    vbar = v_got.conj()
    return float(np.linalg.norm(wv - vbar @ (vbar.conj().T @ wv)) / max(1e-300, np.linalg.norm(wv)))


# ---------------------------------------------------------------------------
# 1. Complex-symmetric W^T = W: parity (<1e-12), ZERO mm_ct_fn, ZERO W ppermute
# ---------------------------------------------------------------------------


def test_rsvd_face_distributed_symmetric_complex_parity_high_dr_and_zero_mm_ct(monkeypatch):
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(13001)

    n, ell, k_cert = 128, 48, 20
    u_full = _rand_unitary(rng, n)
    # High dynamic range with s[20] = 1e-5 (gap above/below k_cert=20)
    s_hdr = np.concatenate([
        np.geomspace(1.0, 1.5e-4, k_cert),
        np.array([1.0e-5]),
        np.geomspace(5.0e-6, 1.0e-10, n - k_cert - 1),
    ])
    w_hdr = (u_full * s_hdr[None, :]) @ u_full.T
    w_hdr = 0.5 * (w_hdr + w_hdr.T)

    # Slow-decay Takagi spectrum with degenerate doublet inside top-16
    u_slow = _rand_unitary(rng, n)
    s_slow = 0.88 ** np.arange(n)
    s_slow[6] = s_slow[5]
    w_slow = (u_slow * s_slow[None, :]) @ u_slow.T
    w_slow = 0.5 * (w_slow + w_slow.T)

    # Strictly rank-deficient complex-symmetric matrix (rank=12 < ell=48) -> tests eigh ortho fallback
    rank_rd = 12
    u_rd = _rand_unitary(rng, n, rank_rd)
    s_rd = np.geomspace(1.0, 0.05, rank_rd)
    w_rd = (u_rd * s_rd[None, :]) @ u_rd.T
    w_rd = 0.5 * (w_rd + w_rd.T)

    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")

    # (a) Verify finish_dil_fn HLO has ZERO collective-permute of W when symmetric_complex=True
    #     (while symmetric_complex=False requires collective-permute for W^H = mm(w, u, transa="C")),
    #     and mm_ct_fn is shared (zero duplicate proj_r_fn compile).
    _, _, mm_ct_sym, _, _, _, finish_sym, _, _ = td._rsvd_face_dist_helpers(
        mesh, n, ell, k_cert=k_cert, cert_floor=1e-5, symmetric_complex=True,
    )
    _, _, mm_ct_gen, _, _, _, finish_gen, _, _ = td._rsvd_face_dist_helpers(
        mesh, n, ell, k_cert=k_cert, cert_floor=1e-5, symmetric_complex=False,
    )
    assert mm_ct_sym is mm_ct_gen
    assert len(td._rsvd_face_dist_extras(mesh, n, ell)) == 4
    S = jax.ShapeDtypeStruct
    rep = NamedSharding(mesh, P())
    w_spec = S((1, n, n), jnp.complex128, sharding=face)
    q_spec = S((1, n, ell), jnp.complex128, sharding=face)
    wd_spec = S((1, 2 * ell), jnp.float64, sharding=rep)
    ev_spec = S((1, 2 * ell, 2 * ell), jnp.complex128, sharding=face)
    hlo_sym = finish_sym.lower(w_spec, q_spec, q_spec, wd_spec, ev_spec).compile().as_text()
    hlo_gen = finish_gen.lower(w_spec, q_spec, q_spec, wd_spec, ev_spec).compile().as_text()
    w_tile_shape = f"c128[1,{n // 2},{n // 2}]"
    w_pperm_sym = [
        ln for ln in hlo_sym.splitlines()
        if "collective-permute(" in ln and w_tile_shape in ln
    ]
    w_pperm_gen = [
        ln for ln in hlo_gen.splitlines()
        if "collective-permute(" in ln and w_tile_shape in ln
    ]
    assert w_pperm_sym == [], f"symmetric_complex=True finish_dil_fn transposed W: {w_pperm_sym}"
    assert len(w_pperm_gen) >= 1, "Expected general finish_dil_fn to transpose W via collective-permute"

    # (b) Spy on mm_ct_fn and W-GEMM counts across all three complex-symmetric regimes!
    orig_helpers = td._rsvd_face_dist_helpers
    orig_extras = td._rsvd_face_dist_extras
    counts = {"mm_ct": 0, "w_gemms": 0}

    def _spy_helpers(*args, **kwargs):
        tup = orig_helpers(*args, **kwargs)
        probe, mm_fn, mm_ct_fn, *rest = tup

        def _mm_wrap(a, b):
            if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                counts["w_gemms"] += 1
            return mm_fn(a, b)

        def _mm_ct_wrap(a, b):
            if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                counts["mm_ct"] += 1
                counts["w_gemms"] += 1
            return mm_ct_fn(a, b)

        return (probe, _mm_wrap, _mm_ct_wrap, *rest)

    def _spy_extras(*args, **kwargs):
        mm_conj_b_fn, *rest = orig_extras(*args, **kwargs)

        def _mm_cb_wrap(a, b):
            if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                counts["w_gemms"] += 1
            return mm_conj_b_fn(a, b)

        return (_mm_cb_wrap, *rest)

    for tag, w_np, k_chk, cf in (
        ("high_dr", w_hdr, k_cert, 1e-5),
        ("slow_takagi", w_slow, 16, 1e-4),
        ("rank_deficient", w_rd, rank_rd, 1e-4),
    ):
        w_dev = device_put_process_local(w_np[None], face)
        with monkeypatch.context() as mp:
            mp.setattr(td, "_rsvd_face_dist_helpers", _spy_helpers)
            mp.setattr(td, "_rsvd_face_dist_extras", _spy_extras)

            counts["mm_ct"] = 0
            counts["w_gemms"] = 0
            s_sym, v_sym = td._rsvd_face_distributed(
                w_dev, mesh, n, ell, eigh_plan=eigh_plan,
                k_cert=k_chk, cert_floor=cf, symmetric_complex=True,
            )
            sym_mm_ct = counts["mm_ct"]
            sym_w_gemms = counts["w_gemms"]

            counts["mm_ct"] = 0
            counts["w_gemms"] = 0
            s_gen, v_gen = td._rsvd_face_distributed(
                w_dev, mesh, n, ell, eigh_plan=eigh_plan,
                k_cert=k_chk, cert_floor=cf, symmetric_complex=False,
            )
            gen_mm_ct = counts["mm_ct"]
            gen_w_gemms = counts["w_gemms"]

        assert sym_mm_ct == 0, f"{tag}: symmetric_complex=True made {sym_mm_ct} mm_ct_fn calls (want 0)"
        assert gen_mm_ct > 0, f"{tag}: symmetric_complex=False should call mm_ct_fn"
        if tag == "high_dr":
            # One-sided Takagi uses 6 W-GEMMs in loop+y_ext vs 11 in two-sided (plus 1 inside finish_dil_fn).
            assert sym_w_gemms < gen_w_gemms, (
                f"{tag}: expected symmetric_complex=True W GEMMs ({sym_w_gemms}) < general ({gen_w_gemms})"
            )

        s_sym_h = np.asarray(jax.device_get(s_sym), dtype=np.float64)[0]
        v_sym_h = np.asarray(jax.device_get(v_sym), dtype=np.complex128)[0]
        s_gen_h = np.asarray(jax.device_get(s_gen), dtype=np.float64)[0]
        v_gen_h = np.asarray(jax.device_get(v_gen), dtype=np.complex128)[0]
        assert np.all(np.isfinite(s_sym_h)), f"{tag}: symmetric_complex=True returned non-finite s"

        _, s_ref, vh_ref = np.linalg.svd(w_np)
        v_ref = vh_ref[:k_chk].conj().T
        np.testing.assert_allclose(s_sym_h[:k_chk], s_ref[:k_chk], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_sym_h[:k_chk], s_gen_h[:k_chk], rtol=1e-12, atol=1e-12)
        # At s_min=1.5e-4, even exact np.linalg.svd has ~1-3e-12 projector error (matching test_unit_response_and_minimax.py).
        proj_tol = 5e-12 if tag == "high_dr" else 1e-12
        assert _projector_err(v_sym_h[:, :k_chk], v_ref) < proj_tol, f"{tag}: subspace mismatch vs SVD"
        assert _projector_err(v_sym_h[:, :k_chk], v_gen_h[:, :k_chk]) < proj_tol, f"{tag}: subspace mismatch vs general"
        assert _takagi_closure_err(w_np, v_sym_h[:, :k_chk]) < 1e-12, f"{tag}: Takagi closure violated"
        np.testing.assert_allclose(
            v_sym_h[:, :k_chk].conj().T @ v_sym_h[:, :k_chk], np.eye(k_chk), atol=1e-12,
        )

    # (c) Also verify _rsvd_face_kernel(symmetric_complex=True) parity (<1e-12) on high-DR W_hdr.
    kern_sym = td._rsvd_face_kernel(mesh, n, ell, k_cert=k_cert, cert_floor=1e-5, symmetric_complex=True)
    s_k, v_k = kern_sym(device_put_process_local(w_hdr[None], face))
    s_k_h = np.asarray(jax.device_get(s_k), dtype=np.float64)[0]
    v_k_h = np.asarray(jax.device_get(v_k), dtype=np.complex128)[0]
    assert np.all(np.isfinite(s_k_h))
    np.testing.assert_allclose(s_k_h[:k_cert], s_hdr[:k_cert], rtol=1e-12, atol=1e-12)
    assert _projector_err(v_k_h[:, :k_cert], u_full[:, :k_cert].conj()) < 5e-12


# ---------------------------------------------------------------------------
# 2. Non-symmetric W^T != W uses mm_ct_fn + strict TRS/TRIM gating
# ---------------------------------------------------------------------------


def test_rsvd_face_distributed_nonsymmetric_uses_mm_ct_and_strict_gating(monkeypatch):
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(13002)

    n, ell, k_cert = 128, 48, 16
    u_ns = _rand_unitary(rng, n)
    v_ns = _rand_unitary(rng, n)
    s_ns = np.concatenate([np.geomspace(1.0, 2e-4, k_cert), np.geomspace(1e-5, 1e-9, n - k_cert)])
    w_ns = (u_ns * s_ns[None, :]) @ v_ns.conj().T
    # Confirm genuinely non-symmetric W^T != W (non-TRIM q / broken-TRS magnetic SOC)
    assert float(np.linalg.norm(w_ns - w_ns.T) / np.linalg.norm(w_ns)) > 0.5

    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")
    orig_helpers = td._rsvd_face_dist_helpers
    mm_ct_calls = [0]

    def _spy_helpers(*args, **kwargs):
        tup = orig_helpers(*args, **kwargs)
        probe, mm_fn, mm_ct_fn, *rest = tup

        def _mm_ct_wrap(a, b):
            if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                mm_ct_calls[0] += 1
            return mm_ct_fn(a, b)

        return (probe, mm_fn, _mm_ct_wrap, *rest)

    with monkeypatch.context() as mp:
        mp.setattr(td, "_rsvd_face_dist_helpers", _spy_helpers)
        s_dev, v_dev = td._rsvd_face_distributed(
            device_put_process_local(w_ns[None], face), mesh, n, ell,
            eigh_plan=eigh_plan, k_cert=k_cert, cert_floor=1e-5,
        )
    assert mm_ct_calls[0] > 0, "Non-symmetric W must call mm_ct_fn"
    s_got = np.asarray(jax.device_get(s_dev), dtype=np.float64)[0]
    v_got = np.asarray(jax.device_get(v_dev), dtype=np.complex128)[0]
    assert np.all(np.isfinite(s_got))
    np.testing.assert_allclose(s_got[:k_cert], s_ns[:k_cert], rtol=1e-12, atol=1e-12)
    assert _projector_err(v_got[:, :k_cert], v_ns[:, :k_cert]) < 1e-12

    # P0 negative control: rank-1 non-symmetric W = u v^H (u != v*) MUST fail
    # symmetric_complex=True self-certification (return NaN, never silently accept
    # wrong s = |v^H u^*|!) in BOTH _rsvd_face_distributed and _rsvd_face_kernel,
    # and _randomized_right_singular_vectors must fall back cleanly to exact SVD.
    u1 = u_ns[:, :1]
    v1 = (0.5 * u_ns[:, :1].conj() + np.sqrt(0.75) * u_ns[:, 1:2].conj())
    w_r1 = (2.5 * u1) @ v1.conj().T
    assert float(np.linalg.norm(w_r1 - w_r1.T) / np.linalg.norm(w_r1)) > 0.5
    w_r1_dev = device_put_process_local(w_r1[None], face)
    s_r1_dist, _ = td._rsvd_face_distributed(
        w_r1_dev, mesh, n, ell, eigh_plan=eigh_plan, k_cert=4, cert_floor=1e-5,
        symmetric_complex=True,
    )
    assert not np.all(np.isfinite(np.asarray(jax.device_get(s_r1_dist)))), (
        "_rsvd_face_distributed(symmetric_complex=True) silently certified non-symmetric rank-1 W!"
    )
    s_r1_kern, _ = td._rsvd_face_kernel(
        mesh, n, ell, k_cert=4, cert_floor=1e-5, symmetric_complex=True,
    )(w_r1_dev)
    assert not np.all(np.isfinite(np.asarray(jax.device_get(s_r1_kern)))), (
        "_rsvd_face_kernel(symmetric_complex=True) silently certified non-symmetric rank-1 W!"
    )
    q_r1_fb, s_r1_fb = td._randomized_right_singular_vectors(
        w_r1_dev, 1e-4, eigh_plan=eigh_plan, column_extent=lambda r: max(4, -(-int(r) // 4) * 4),
        multiplet_tol=1e-6, max_rank=8, symmetric_complex=True,
    )
    assert len(s_r1_fb[0]) == 1
    np.testing.assert_allclose(s_r1_fb[0], [2.5], rtol=1e-12, atol=1e-12)
    assert _projector_err(np.asarray(jax.device_get(q_r1_fb))[0, :, :1], v1) < 1e-12

    # Strict gating in LineSelection and charge_line_selection:
    recipe = {
        "line_direction_cap": 16,
        "direction_cutoff": 1e-3,
        "multiplet_relative_tolerance": 1e-6,
    }

    def _make_meta(nkx, nky, nkz, trs_allowed=True):
        return SimpleNamespace(
            nkx=nkx, nky=nky, nkz=nkz,
            trs_allowed=trs_allowed,
            n_rmu=n,
            tangential_recipe=recipe,
            mu_basis=SimpleNamespace(n_packed=n, active_mask=np.ones(n, dtype=bool)),
        )

    # (a) Broken-TRS / ordered=True OR meta.trs_allowed=False MUST force symmetric_complex=False even at Gamma!
    sel_mag = td.charge_line_selection(
        _make_meta(1, 1, 1), mesh_xy=mesh, ordered=True, execution="face",
        nq=1, eigh_backend="off", room=4 << 30,
    )
    assert sel_mag.symmetric_complex is False
    sel_mag_explicit = td.charge_line_selection(
        _make_meta(1, 1, 1), mesh_xy=mesh, ordered=True, execution="face",
        nq=1, eigh_backend="off", room=4 << 30, symmetric_complex=True,
    )
    assert sel_mag_explicit.symmetric_complex is False
    sel_notrs = td.charge_line_selection(
        _make_meta(1, 1, 1, trs_allowed=False), mesh_xy=mesh, ordered=False, execution="face",
        nq=1, eigh_backend="off", room=4 << 30, symmetric_complex=True,
    )
    assert sel_notrs.symmetric_complex is False

    # (b) Non-TRIM grid (3x3x1) with TRS-even MUST keep symmetric_complex=False!
    sel_nontrim = td.charge_line_selection(
        _make_meta(3, 3, 1), mesh_xy=mesh, ordered=False, execution="face",
        nq=5, eigh_backend="off", room=4 << 30,
    )
    assert sel_nontrim.symmetric_complex is False

    # (c) TRIM-only grids (1x1x1 Gamma supercell and 2x2x2) with TRS-even enable symmetric_complex=True!
    for grid in ((1, 1, 1), (2, 2, 2)):
        sel_trim = td.charge_line_selection(
            _make_meta(*grid), mesh_xy=mesh, ordered=False, execution="face",
            nq=1, eigh_backend="off", room=4 << 30,
        )
        assert sel_trim.symmetric_complex is True, f"Expected symmetric_complex=True for TRS-even TRIM {grid}"


# ---------------------------------------------------------------------------
# 3. Warm-start adaptive ladder rungs (ell_1 > ell_0)
# ---------------------------------------------------------------------------


def test_rsvd_warm_start_seed_and_adaptive_ladder_convergence(monkeypatch):
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(13003)

    # (a) _rsvd_face_warm_seed: span preservation, zero/NaN self-healing, zero replicated (n, ell) in HLO
    n_s, ell0, ell1 = 128, 32, 64
    v0_np = _rand_unitary(rng, n_s, ell0)
    v0_dev = device_put_process_local(v0_np[None], face)
    warm_fn = td._rsvd_face_warm_seed(mesh, n_s, ell0, ell1)
    hlo_warm = warm_fn.lower(v0_dev).compile().as_text()
    assert f"c128[{n_s},{ell1}]" not in hlo_warm
    assert f"c128[1,{n_s},{ell1}]" not in hlo_warm

    seed_dev = warm_fn(v0_dev)
    seed_h = np.asarray(jax.device_get(seed_dev), dtype=np.complex128)[0]
    assert seed_h.shape == (n_s, ell1) and np.all(np.isfinite(seed_h))
    q_seed, _ = np.linalg.qr(seed_h)
    span_err = float(np.linalg.norm(v0_np - q_seed @ (q_seed.conj().T @ v0_np)))
    assert span_err < 1e-13, f"Warm seed lost v_prev span: {span_err:.3e}"
    # Condition number O(1) so Pass-1 CholQR2 succeeds without shift
    sv_seed = np.linalg.svd(seed_h, compute_uv=False)
    assert float(sv_seed[0] / sv_seed[-1]) < 10.0

    # Zero & NaN column self-healing (e.g. rank-deficient or failed previous rung)
    v0_bad = v0_np.copy()
    v0_bad[:, 0] = 0.0
    v0_bad[5, 3] = np.nan
    seed_healed = np.asarray(
        jax.device_get(warm_fn(device_put_process_local(v0_bad[None], face))),
        dtype=np.complex128,
    )[0]
    assert np.all(np.isfinite(seed_healed))
    col_norms = np.linalg.norm(seed_healed, axis=0)
    assert float(np.min(col_norms)) > 0.5

    # (b) Direct _rsvd_face_distributed warm start uses strictly fewer W GEMMs than cold start!
    # Realistic rung transition: 20 active modes + guard already captured in rung 0 (ell0=24),
    # stepping up to ell1=48 to satisfy the adaptive guard margin.
    n_d, ell0_d, ell1_d, cap_d = 128, 24, 48, 20
    u_d = _rand_unitary(rng, n_d, 64)
    s_d = np.concatenate([np.geomspace(1.0, 0.05, cap_d), np.geomspace(1e-4, 1e-10, 64 - cap_d)])
    w_sym_d = (u_d * s_d[None, :]) @ u_d.T
    w_sym_d = 0.5 * (w_sym_d + w_sym_d.T)
    w_face_d = device_put_process_local(w_sym_d[None], face)
    eigh_d = distrib_la.plan("eigh", mesh, n=n_d, backend="auto")

    _, v_rung0 = td._rsvd_face_distributed(
        w_face_d, mesh, n_d, ell0_d, eigh_plan=eigh_d, k_cert=16, cert_floor=5e-3,
        symmetric_complex=True,
    )
    orig_helpers = td._rsvd_face_dist_helpers
    orig_extras = td._rsvd_face_dist_extras
    gemm_counter = [0]

    def _count_helpers(*args, **kwargs):
        tup = orig_helpers(*args, **kwargs)
        probe, mm_fn, mm_ct_fn, *rest = tup

        def _mm_w(a, b):
            if int(a.shape[-2]) == n_d and int(a.shape[-1]) == n_d:
                gemm_counter[0] += 1
            return mm_fn(a, b)

        def _mm_ct_w(a, b):
            if int(a.shape[-2]) == n_d and int(a.shape[-1]) == n_d:
                gemm_counter[0] += 1
            return mm_ct_fn(a, b)

        return (probe, _mm_w, _mm_ct_w, *rest)

    def _count_extras(*args, **kwargs):
        mm_conj_b_fn, *rest = orig_extras(*args, **kwargs)

        def _mm_cb_w(a, b):
            if int(a.shape[-2]) == n_d and int(a.shape[-1]) == n_d:
                gemm_counter[0] += 1
            return mm_conj_b_fn(a, b)

        return (_mm_cb_w, *rest)

    for sym_flag in (False, True):
        with monkeypatch.context() as mp:
            mp.setattr(td, "_rsvd_face_dist_helpers", _count_helpers)
            mp.setattr(td, "_rsvd_face_dist_extras", _count_extras)

            gemm_counter[0] = 0
            s_cold, v_cold = td._rsvd_face_distributed(
                w_face_d, mesh, n_d, ell1_d, eigh_plan=eigh_d, k_cert=cap_d, cert_floor=5e-3,
                symmetric_complex=sym_flag, v_init=None,
            )
            cold_gemms = gemm_counter[0]

            gemm_counter[0] = 0
            s_warm, v_warm = td._rsvd_face_distributed(
                w_face_d, mesh, n_d, ell1_d, eigh_plan=eigh_d, k_cert=cap_d, cert_floor=5e-3,
                symmetric_complex=sym_flag, v_init=v_rung0,
            )
            warm_gemms = gemm_counter[0]

        assert warm_gemms < cold_gemms, (
            f"sym={sym_flag}: expected warm-start W GEMMs ({warm_gemms}) < cold ({cold_gemms})"
        )
        s_warm_h = np.asarray(jax.device_get(s_warm), dtype=np.float64)[0]
        v_warm_h = np.asarray(jax.device_get(v_warm), dtype=np.complex128)[0]
        assert np.all(np.isfinite(s_warm_h))
        np.testing.assert_allclose(s_warm_h[:cap_d], s_d[:cap_d], rtol=1e-12, atol=1e-12)
        assert _projector_err(v_warm_h[:, :cap_d], u_d[:, :cap_d].conj()) < 1e-12
        # Verify caller's v_rung0 was NOT deleted by _rsvd_face_distributed!
        assert not v_rung0.is_deleted()

    # (c) End-to-end adaptive ladder in _randomized_right_singular_vectors:
    #     n=400, cap=98 -> ladder=(128, 196); 105 active modes > tau=1e-2 exceeds rung-0
    #     k_cert=96 (c=98 > 96) and warm-starts rung 1 (196) on BOTH distributed & kernel paths!
    n_l, cap = 400, 98
    u_l = _rand_unitary(rng, n_l, 130)
    s_l = np.concatenate([np.geomspace(1.0, 0.05, 105), np.geomspace(1e-4, 1e-8, 25)])
    w_sym = (u_l * s_l[None, :]) @ u_l.T
    w_sym = 0.5 * (w_sym + w_sym.T)
    w_face = device_put_process_local(w_sym[None], face)
    eigh_p = distrib_la.plan("eigh", mesh, n=n_l, backend="off")
    extent = lambda r: max(4, -(-int(r) // 4) * 4)

    seen_dist_calls: list[tuple[int, bool]] = []
    orig_dist = td._rsvd_face_distributed

    def _spy_dist(*args, **kwargs):
        seen_dist_calls.append((int(args[3]), kwargs.get("v_init") is not None))
        return orig_dist(*args, **kwargs)

    with (
        monkeypatch.context() as mp,
        patch.object(distrib_la, "right_singular_vectors", side_effect=AssertionError("Unexpected fallback!")),
    ):
        mp.setattr(td, "_should_use_distributed_rsvd_dilation", lambda *a, **kw: True)
        mp.setattr(td, "_rsvd_face_distributed", _spy_dist)
        q_dist, s_dist = td._randomized_right_singular_vectors(
            w_face, 1e-2, eigh_plan=eigh_p, column_extent=extent,
            multiplet_tol=1e-6, max_rank=cap, symmetric_complex=True,
        )
    assert seen_dist_calls == [(128, False), (196, True)], (
        f"Expected cold rung 128 -> warm rung 196, got {seen_dist_calls}"
    )
    assert len(s_dist[0]) == cap
    np.testing.assert_allclose(s_dist[0], s_l[:cap], rtol=1e-11, atol=1e-11)
    q_dist_h = np.asarray(jax.device_get(q_dist))[0, :, :cap]
    assert _projector_err(q_dist_h, u_l[:, :cap].conj()) < 1e-11

    # Also exercise the _rsvd_face_kernel warm ladder (128 -> 176) end-to-end!
    with patch.object(distrib_la, "right_singular_vectors", side_effect=AssertionError("Unexpected fallback!")):
        q_kern, s_kern = td._randomized_right_singular_vectors(
            w_face, 1e-2, eigh_plan=eigh_p, column_extent=extent,
            multiplet_tol=1e-6, max_rank=cap, symmetric_complex=True,
        )
    assert len(s_kern[0]) == cap
    np.testing.assert_allclose(s_kern[0], s_l[:cap], rtol=1e-11, atol=1e-11)
    q_kern_h = np.asarray(jax.device_get(q_kern))[0, :, :cap]
    assert _projector_err(q_kern_h, u_l[:, :cap].conj()) < 1e-11


# ---------------------------------------------------------------------------
# 4. Raised _use_chol_ortho cap & amortized host syncs
# ---------------------------------------------------------------------------


def test_rsvd_face_chol_ortho_cap_and_amortized_host_syncs(monkeypatch):
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))

    # (a) _should_use_rsvd_face_chol_ortho allows ell up to 6144 when budget permits
    #     (avoiding 4 distributed eighs/step for ell in (2560, 6144]), while strictly
    #     respecting the 4 GiB and 15% room caps and square-mesh requirement.
    fake_4x4 = SimpleNamespace(shape={"x": 4, "y": 4})
    fake_rect = SimpleNamespace(shape={"x": 2, "y": 4})
    for ell_ok in (2560, 3548, 4096, 6144):
        assert td._should_use_rsvd_face_chol_ortho(fake_4x4, 1, ell_ok, 16, 40 << 30) is True
    # Above 6144 -> False (stays safely inside face_chol_qr2's 4 GiB row-slab ceiling)
    assert td._should_use_rsvd_face_chol_ortho(fake_4x4, 1, 6148, 16, 64 << 30) is False
    # Tight room (4 GiB -> 15% = 644 MB < 6*16*4096^2 = 1.61 GB) -> False
    assert td._should_use_rsvd_face_chol_ortho(fake_4x4, 1, 4096, 16, 4 << 30) is False
    # Non-square mesh -> False
    assert td._should_use_rsvd_face_chol_ortho(fake_rect, 1, 1024, 16, 40 << 30) is False

    # (b) Amortized host syncs inside _rsvd_face_distributed:
    #     A converged round performs <= 2 jax.device_get calls (1 block ortho check + 1 need_more)
    #     instead of 12+ per-half-step pipeline stalls, with ZERO ell x ell ortho eighs!
    rng = np.random.default_rng(13004)
    n, ell, k_cert = 128, 32, 12
    u = _rand_unitary(rng, n)
    sv = np.concatenate([np.geomspace(1.0, 1e-3, k_cert), np.geomspace(1e-6, 1e-18, n - k_cert)])
    w_np = (u * sv[None, :]) @ u.T
    w_np = 0.5 * (w_np + w_np.T)
    w_dev = device_put_process_local(w_np[None], face)
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")

    orig_device_get = jax.device_get
    plan_cls = type(eigh_plan)
    orig_batched = plan_cls.batched

    for sym_flag in (False, True):
        sync_calls: list[int] = []
        eigh_sizes: list[int] = []
        in_eigh = [0]

        def _spy_get(x):
            if in_eigh[0] == 0:
                sync_calls.append(1)
            return orig_device_get(x)

        def _spy_batched(self, a, *args, **kwargs):
            eigh_sizes.append(int(a.shape[-1]))
            in_eigh[0] += 1
            try:
                return orig_batched(self, a, *args, **kwargs)
            finally:
                in_eigh[0] -= 1

        with monkeypatch.context() as mp:
            mp.setattr(jax, "device_get", _spy_get)
            mp.setattr(plan_cls, "batched", _spy_batched)
            s_dev, v_dev = td._rsvd_face_distributed(
                w_dev, mesh, n, ell, eigh_plan=eigh_plan,
                k_cert=k_cert, cert_floor=1e-4, symmetric_complex=sym_flag,
            )

        assert len(sync_calls) == 2 * len(eigh_sizes) and len(sync_calls) <= 2, (
            f"sym={sym_flag}: expected exactly 2 rSVD host syncs on 1-round convergence, "
            f"got {len(sync_calls)} syncs across {len(eigh_sizes)} rounds"
        )
        assert eigh_sizes == [2 * ell], (
            f"sym={sym_flag}: expected single 2*ell={2 * ell} dilation eigh (0 ortho eighs), got {eigh_sizes}"
        )
        s_h = np.asarray(orig_device_get(s_dev), dtype=np.float64)[0]
        assert np.all(np.isfinite(s_h))
        np.testing.assert_allclose(s_h[:k_cert], sv[:k_cert], rtol=1e-12, atol=1e-12)
