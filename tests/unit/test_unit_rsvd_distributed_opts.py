"""Unit tests for Speedup #13b: distributed line-selection rSVD optimizations.

Exercises on a 2x2 CPU mesh (P = 4):
1. Complex-symmetric ``W^T = W`` (TRS-even TRIM ``q = -q``) one-sided Takagi path
   in ``_rsvd_face_distributed`` and ``_rsvd_face_kernel``:
   - ``< 1e-12`` parity vs exact NumPy SVD and general ``symmetric_complex=False``
     across high-dynamic-range (``s[20] = 1e-5``), slow-decay Takagi, and
     rank-deficient spectra;
   - ZERO ``mm_ct_fn`` calls and ZERO ``collective-permute`` of ``W`` in
     ``finish_dil_fn`` HLO;
   - exact ``2 * n_steps`` polynomial degree matching ``symmetric_complex=False``
     round counts on hard near-pole spectra with ``< 1e-13`` residual parity.
2. Non-symmetric ``W^T != W`` safety & strict TRS/TRIM gating:
   - ``symmetric_complex=False`` uses ``mm_ct_fn`` and matches exact SVD to ``< 1e-12``;
   - ``LineSelection`` / ``charge_line_selection`` disable ``symmetric_complex`` on
     ``ordered=True`` (broken-TRS magnetic SOC / vertex) and non-TRIM grids.
3. Warm-started adaptive ladder rungs (``ell_1 > ell_0``):
   - ``_rsvd_face_warm_seed`` preserves span, self-heals zero/NaN columns, and
     materializes zero replicated ``(n, ell)`` tensors;
   - tight warm starts (``ell_prev >= int(0.75 * ell)``) save W GEMMs, while 4x
     ladder jumps (``ell_prev < int(0.75 * ell)``) keep full power depth so new
     Gaussian columns certify on Round 0 with zero extra dilation ``eigh`` rounds.
4. Raised ``_use_chol_ortho`` cap (``ell <= 6144`` bounded by 4 GiB / 15% room)
   and in-place ``face_chol_qr2`` failure recovery (zero ortho ``eigh``s on
   well-conditioned spectra; immediate in-place ``_ortho_eigh_dist`` recovery
   with zero discarded ``W @ V`` GEMMs and ``chol_active = False`` latch on
   rank-deficient or mid-loop CholQR failures).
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


def test_rounds_the_matrix_before_needed_come_before_the_first_check():
    """A complex symmetric W whose spectrum falls slowly: five steps miss the tolerance, nine meet it. The next
    one like it makes the nine at once, one eigenproblem of side 2 ell instead of two, and finds the same
    values; one with an easy spectrum keeps its five steps and one check."""
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    n, ell, k_cert = 128, 48, 20
    u = _rand_unitary(np.random.default_rng(31), n)
    plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")
    solved = []

    class Counted:
        def __getattr__(self, name):
            return getattr(plan, name)

        def batched(self, a, **kw):
            solved.append(int(a.shape[-1]))
            return plan.batched(a, **kw)

    def select(decay, rounds):
        w = (u * decay ** np.arange(n)) @ u.T
        solved.clear()
        s, v = td._rsvd_face_distributed(
            jax.device_put(0.5 * (w + w.T)[None], face), mesh, n, ell, eigh_plan=Counted(), k_cert=k_cert,
            cert_floor=5e-4, symmetric_complex=True, rounds=rounds)
        return np.asarray(s)[0, :k_cert], np.asarray(v)[0, :, :k_cert], list(solved)

    rounds = [0]
    s1, v1, checks = select(0.95, rounds)
    assert checks == [2 * ell] * 2 and rounds == [1]
    s2, v2, checks = select(0.95, rounds)
    assert checks == [2 * ell] and rounds == [1]
    np.testing.assert_allclose(s1, 0.95 ** np.arange(k_cert), rtol=1e-9)
    np.testing.assert_allclose(s2, s1, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.svd(v1.conj().T @ v2, compute_uv=False), 1.0, atol=1e-12)
    easy = [0]
    assert select(0.8, easy)[2] == [2 * ell] and easy == [0]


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
            # Full-degree Takagi runs 2*n_steps + 1 = 11 W-GEMMs (matching two-sided degree exactly,
            # while eliminating all 5 W^H ppermute transposes in the power loop + 1 in finish_dil_fn).
            assert sym_w_gemms == gen_w_gemms, (
                f"{tag}: expected symmetric_complex=True W GEMMs ({sym_w_gemms}) == general ({gen_w_gemms})"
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

    # (b) Direct _rsvd_face_distributed warm start:
    #     - Tight warm start (ell0=36 -> ell1=48, >= 75% warm) shortens n_init_steps and uses
    #       strictly fewer W GEMMs than cold start;
    #     - Wide ladder jump (ell0=24 -> ell1=48, < 75% warm) keeps full n_init_steps so newly
    #       added Gaussian columns certify on Round 0 without extra dilation eigh rounds!
    n_d, ell0_tight, ell0_jump, ell1_d, cap_d = 128, 36, 24, 48, 20
    u_d = _rand_unitary(rng, n_d, 64)
    s_d = np.concatenate([np.geomspace(1.0, 0.05, cap_d), np.geomspace(1e-4, 1e-10, 64 - cap_d)])
    w_sym_d = (u_d * s_d[None, :]) @ u_d.T
    w_sym_d = 0.5 * (w_sym_d + w_sym_d.T)
    w_face_d = device_put_process_local(w_sym_d[None], face)
    eigh_d = distrib_la.plan("eigh", mesh, n=n_d, backend="auto")

    _, v_rung_tight = td._rsvd_face_distributed(
        w_face_d, mesh, n_d, ell0_tight, eigh_plan=eigh_d, k_cert=cap_d, cert_floor=5e-3,
        symmetric_complex=True,
    )
    _, v_rung_jump = td._rsvd_face_distributed(
        w_face_d, mesh, n_d, ell0_jump, eigh_plan=eigh_d, k_cert=16, cert_floor=5e-3,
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
            s_warm_tight, v_warm_tight = td._rsvd_face_distributed(
                w_face_d, mesh, n_d, ell1_d, eigh_plan=eigh_d, k_cert=cap_d, cert_floor=5e-3,
                symmetric_complex=sym_flag, v_init=v_rung_tight,
            )
            tight_warm_gemms = gemm_counter[0]

            gemm_counter[0] = 0
            s_warm_jump, v_warm_jump = td._rsvd_face_distributed(
                w_face_d, mesh, n_d, ell1_d, eigh_plan=eigh_d, k_cert=cap_d, cert_floor=5e-3,
                symmetric_complex=sym_flag, v_init=v_rung_jump,
            )
            jump_warm_gemms = gemm_counter[0]

        assert tight_warm_gemms < cold_gemms, (
            f"sym={sym_flag}: expected >=75% warm-start W GEMMs ({tight_warm_gemms}) < cold ({cold_gemms})"
        )
        assert jump_warm_gemms == cold_gemms, (
            f"sym={sym_flag}: expected <75% ladder jump to keep full n_init_steps ({jump_warm_gemms} != {cold_gemms})"
        )
        for s_w, v_w in ((s_warm_tight, v_warm_tight), (s_warm_jump, v_warm_jump)):
            s_warm_h = np.asarray(jax.device_get(s_w), dtype=np.float64)[0]
            v_warm_h = np.asarray(jax.device_get(v_w), dtype=np.complex128)[0]
            assert np.all(np.isfinite(s_warm_h))
            np.testing.assert_allclose(s_warm_h[:cap_d], s_d[:cap_d], rtol=1e-12, atol=1e-12)
            assert _projector_err(v_warm_h[:, :cap_d], u_d[:, :cap_d].conj()) < 1e-12
        # Verify caller's v_init rungs were NOT deleted by _rsvd_face_distributed!
        assert not v_rung_tight.is_deleted() and not v_rung_jump.is_deleted()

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

    # (b) Fast-path CholQR2 inside _rsvd_face_distributed:
    #     A converged round runs ZERO ell x ell ortho eighs (only the single 2*ell dilation eigh),
    #     with one fused rank-agreed scalar check per _step_ortho + one need_more check so any
    #     mid-loop CholQR failure can recover that exact panel in place without discarding GEMMs.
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
    # seed ortho + 2*(n_power-1) half-step orthos + y_ext ortho + need_more = 13 scalar checks
    expected_syncs = (2 * (td._RSVD_POWER_STEPS - 1) + 2) + 1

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

        assert len(sync_calls) == expected_syncs, (
            f"sym={sym_flag}: expected {expected_syncs} fused scalar checks on 1-round convergence, "
            f"got {len(sync_calls)}"
        )
        assert eigh_sizes == [2 * ell], (
            f"sym={sym_flag}: expected single 2*ell={2 * ell} dilation eigh (0 ortho eighs), got {eigh_sizes}"
        )
        s_h = np.asarray(orig_device_get(s_dev), dtype=np.float64)[0]
        assert np.all(np.isfinite(s_h))
        np.testing.assert_allclose(s_h[:k_cert], sv[:k_cert], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Wave 4F regression: hard near-pole Takagi degree, 4x jump, & in-place CholQR recovery
# ---------------------------------------------------------------------------


def _svd_residual_max(w_np: np.ndarray, s_got: np.ndarray, v_got: np.ndarray, k_chk: int) -> float:
    """Relative right-singular residual max_{j < k_chk} ||W^H u_j - s_j v_j||_2 / s_0."""
    wv = w_np @ v_got[:, :k_chk]
    s_safe = np.maximum(s_got[:k_chk], 1e-300)
    u_est = wv / s_safe[None, :]
    res = np.linalg.norm(w_np.conj().T @ u_est - v_got[:, :k_chk] * s_got[:k_chk][None, :], axis=0)
    return float(np.max(res) / max(1e-300, float(s_got[0])))


def test_w4f_nearpole_takagi_full_degree_4x_jump_and_inplace_cholqr_recovery(monkeypatch):
    """Regression test for the 16-GPU Perlmutter line_selection (+490 s) root causes:

    1. Hard near-pole complex-symmetric spectra (clustered modes near tau & slow tail decay):
       ``symmetric_complex=True`` certifies in the EXACT same number of dilation rounds
       (0 extra rounds on Round-0 near-pole spectrum, identical round count on slower-decay
       near-pole spectrum, 0 full-eigh fallbacks) as ``symmetric_complex=False``, with ZERO
       ``mm_ct_fn`` calls on ``W`` and ``< 1e-13`` residual & subspace parity vs exact SVD
       on BOTH ``_rsvd_face_distributed`` and ``_rsvd_face_kernel``.
    2. 4x adaptive ladder jump (``ell_prev = 16 -> ell = 64``, 75% brand-new Gaussian noise,
       with active modes residing in columns ``16..31``): keeps full ``n_init_steps`` so
       newly discovered modes certify on Round 0 (1 dilation ``eigh``, 0 extra rounds,
       ``< 1e-13`` residual & subspace parity).
    3. Rank-deficient AND mid-loop ``face_chol_qr2`` failure recovery: recovers THAT EXACT
       panel in place via ``_ortho_eigh_dist`` without discarding prior ``W @ V`` GEMMs
       (exact 11 W-GEMMs, never 22!), latches ``chol_active = False``, and certifies to
       ``< 1e-13`` residual.
    """
    # Both paths to the same tolerance: this compares their polynomial degrees.
    monkeypatch.setattr(td, "_RSVD_SYMMETRIC_RESIDUAL_TOL", td._RSVD_RESIDUAL_TOL)
    td._rsvd_face_dist_helpers.cache_clear()
    td._rsvd_face_kernel.cache_clear()
    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(40046)

    # --- (1) Hard near-pole spectra: Round-0 boundary & multi-round slow decay ---
    n, ell, k_cert, tau = 192, 48, 24, 1.0e-2
    cert_floor = td._rsvd_cert_floor_for_tau(tau)
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")
    plan_cls = type(eigh_plan)
    orig_batched = plan_cls.batched
    orig_helpers = td._rsvd_face_dist_helpers
    orig_extras = td._rsvd_face_dist_extras

    # (1a) Near-pole clustered spectrum with guard column s[k_cert] = 9e-3 and tail s[ell] = 2.5e-4
    #      (ratio ~0.028): full degree (W^H W)^5 -> 0.028^10 ~ 3e-16 certifies on Round 0 (0 extra
    #      rounds!), whereas buggy half-degree Takagi (0.028^5 ~ 1.7e-8) failed Round 0!
    u_np0 = _rand_unitary(rng, n)
    s_np0 = np.concatenate([
        np.geomspace(1.0, 2.5e-2, k_cert - 3),
        np.array([2.0e-2, 2.0e-2 * (1.0 - 5e-5), 2.0e-2 * (1.0 - 1e-4)]),  # near-degenerate cluster
        np.geomspace(9.0e-3, 4.0e-4, ell - k_cert),
        np.geomspace(2.5e-4, 1.0e-7, n - ell),
    ])
    w_np0 = (u_np0 * s_np0[None, :]) @ u_np0.T
    w_np0 = 0.5 * (w_np0 + w_np0.T)

    # (1b) Slower-decay near-pole spectrum with s[ell]/s[k_cert-1] = 0.28:
    #      Requires identical extra rounds for sym_cpx=True and sym_cpx=False (0 fallback!).
    u_np1 = _rand_unitary(rng, n)
    s_np1 = np.concatenate([
        np.geomspace(1.0, 4.0e-2, k_cert),
        np.geomspace(3.0e-2, 1.3e-2, ell - k_cert),
        np.geomspace(1.12e-2, 1.0e-6, n - ell),
    ])
    w_np1 = (u_np1 * s_np1[None, :]) @ u_np1.T
    w_np1 = 0.5 * (w_np1 + w_np1.T)

    for tag, w_mat, s_true, u_true, expect_rounds in (
        ("nearpole_r0_clustered", w_np0, s_np0, u_np0, 1),
        ("nearpole_slow_decay", w_np1, s_np1, u_np1, None),
    ):
        w_dev = device_put_process_local(w_mat[None], face)
        results = {}
        for sym_flag in (False, True):
            stats = {"mm_ct": 0, "w_gemms": 0, "dil_eighs": 0}

            def _spy_helpers(*args, **kwargs):
                tup = orig_helpers(*args, **kwargs)
                probe, mm_fn, mm_ct_fn, *rest = tup

                def _mm_w(a, b):
                    if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                        stats["w_gemms"] += 1
                    return mm_fn(a, b)

                def _mm_ct_w(a, b):
                    if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                        stats["mm_ct"] += 1
                        stats["w_gemms"] += 1
                    return mm_ct_fn(a, b)

                return (probe, _mm_w, _mm_ct_w, *rest)

            def _spy_extras(*args, **kwargs):
                mm_conj_b_fn, *rest = orig_extras(*args, **kwargs)

                def _mm_cb_w(a, b):
                    if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                        stats["w_gemms"] += 1
                    return mm_conj_b_fn(a, b)

                return (_mm_cb_w, *rest)

            def _spy_batched(self, a, *args, **kwargs):
                if int(a.shape[-1]) == 2 * ell:
                    stats["dil_eighs"] += 1
                return orig_batched(self, a, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(td, "_rsvd_face_dist_helpers", _spy_helpers)
                mp.setattr(td, "_rsvd_face_dist_extras", _spy_extras)
                mp.setattr(plan_cls, "batched", _spy_batched)
                s_dev, v_dev = td._rsvd_face_distributed(
                    w_dev, mesh, n, ell, eigh_plan=eigh_plan,
                    k_cert=k_cert, cert_floor=cert_floor, symmetric_complex=sym_flag,
                )

            s_h = np.asarray(jax.device_get(s_dev), dtype=np.float64)[0]
            v_h = np.asarray(jax.device_get(v_dev), dtype=np.complex128)[0]
            assert np.all(np.isfinite(s_h)), f"{tag} sym={sym_flag}: failed to certify (NaN)"
            results[sym_flag] = (stats, s_h, v_h)

        st_gen, s_gen, v_gen = results[False]
        st_sym, s_sym, v_sym = results[True]
        assert st_sym["mm_ct"] == 0, f"{tag}: sym_cpx=True called mm_ct_fn {st_sym['mm_ct']} times"
        assert st_gen["mm_ct"] > 0
        assert st_sym["dil_eighs"] == st_gen["dil_eighs"], (
            f"{tag}: sym_cpx=True took {st_sym['dil_eighs']} rounds vs general {st_gen['dil_eighs']}"
        )
        assert st_sym["w_gemms"] == st_gen["w_gemms"], (
            f"{tag}: sym_cpx=True W GEMMs ({st_sym['w_gemms']}) != general ({st_gen['w_gemms']})"
        )
        if expect_rounds is not None:
            assert st_sym["dil_eighs"] == expect_rounds, (
                f"{tag}: expected {expect_rounds} dilation round (0 extra), got {st_sym['dil_eighs']}"
            )

        v_ref = u_true[:, :k_cert].conj()
        np.testing.assert_allclose(s_sym[:k_cert], s_true[:k_cert], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(s_sym[:k_cert], s_gen[:k_cert], rtol=1e-13, atol=1e-13)
        assert _svd_residual_max(w_mat, s_sym, v_sym, k_cert) < 1e-13, f"{tag}: residual >= 1e-13"
        assert _projector_err(v_sym[:, :k_cert], v_ref) < 1e-13, f"{tag}: subspace err >= 1e-13"

        # Also check _rsvd_face_kernel(symmetric_complex=True) achieves < 1e-13 on the same matrix!
        kern_sym = td._rsvd_face_kernel(
            mesh, n, ell, k_cert=k_cert, cert_floor=cert_floor, symmetric_complex=True,
        )
        s_k, v_k = kern_sym(w_dev)
        s_kh = np.asarray(jax.device_get(s_k), dtype=np.float64)[0]
        v_kh = np.asarray(jax.device_get(v_k), dtype=np.complex128)[0]
        assert np.all(np.isfinite(s_kh)), f"{tag}: _rsvd_face_kernel(sym=True) failed to certify"
        np.testing.assert_allclose(s_kh[:k_cert], s_true[:k_cert], rtol=1e-13, atol=1e-13)
        assert _svd_residual_max(w_mat, s_kh, v_kh, k_cert) < 1e-13
        assert _projector_err(v_kh[:, :k_cert], v_ref) < 1e-13

        # End-to-end _randomized_right_singular_vectors MUST certify with ZERO full-eigh fallback!
        with (
            monkeypatch.context() as mp,
            patch.object(distrib_la, "right_singular_vectors", side_effect=AssertionError("Unexpected fallback!")),
        ):
            mp.setattr(td, "_should_use_distributed_rsvd_dilation", lambda *a, **kw: True)
            q_e2e, s_e2e = td._randomized_right_singular_vectors(
                w_dev, tau, eigh_plan=eigh_plan, column_extent=lambda r: max(4, -(-int(r) // 4) * 4),
                multiplet_tol=1e-6, max_rank=k_cert, symmetric_complex=True,
            )
        assert len(s_e2e[0]) == k_cert
        np.testing.assert_allclose(s_e2e[0], s_true[:k_cert], rtol=1e-13, atol=1e-13)
        q_e2e_h = np.asarray(jax.device_get(q_e2e), dtype=np.complex128)[0, :, :k_cert]
        assert _projector_err(q_e2e_h, v_ref) < 1e-13

    # --- (2) 4x adaptive ladder jump (ell0 = 16 -> ell1 = 64, 75% brand-new Gaussian columns!) ---
    n_j, ell0_j, ell1_j, k_j = 256, 16, 64, 32
    u_j = _rand_unitary(rng, n_j)
    # 32 active modes > tau (16 of them strictly outside rung 0's ell0=16 span!), guard s[k_j]=9e-3,
    # tail s[ell1_j]=2.5e-4 (ratio 0.028): full n_init_steps=5 -> 0.028^10 ~ 3e-16 certifies on Round 0,
    # whereas starved warm n_init_steps=3 -> 0.028^6 ~ 5e-10 (or 0.028^3 ~ 2e-5) failed Round 0!
    s_j = np.concatenate([
        np.geomspace(1.0, 2.5e-2, k_j),
        np.geomspace(9.0e-3, 4.0e-4, ell1_j - k_j),
        np.geomspace(2.5e-4, 1.0e-7, n_j - ell1_j),
    ])
    w_j = (u_j * s_j[None, :]) @ u_j.T
    w_j = 0.5 * (w_j + w_j.T)
    w_j_dev = device_put_process_local(w_j[None], face)
    eigh_j = distrib_la.plan("eigh", mesh, n=n_j, backend="auto")
    plan_j_cls = type(eigh_j)
    orig_j_batched = plan_j_cls.batched

    _, v_j0 = td._rsvd_face_distributed(
        w_j_dev, mesh, n_j, ell0_j, eigh_plan=eigh_j, k_cert=12, cert_floor=cert_floor,
        symmetric_complex=True,
    )
    for sym_flag in (False, True):
        dil_rounds = [0]

        def _spy_j_batched(self, a, *args, **kwargs):
            if int(a.shape[-1]) == 2 * ell1_j:
                dil_rounds[0] += 1
            return orig_j_batched(self, a, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(plan_j_cls, "batched", _spy_j_batched)
            s_j1, v_j1 = td._rsvd_face_distributed(
                w_j_dev, mesh, n_j, ell1_j, eigh_plan=eigh_j,
                k_cert=k_j, cert_floor=cert_floor, symmetric_complex=sym_flag, v_init=v_j0,
            )
        s_j1_h = np.asarray(jax.device_get(s_j1), dtype=np.float64)[0]
        v_j1_h = np.asarray(jax.device_get(v_j1), dtype=np.complex128)[0]
        assert np.all(np.isfinite(s_j1_h)), f"4x jump sym={sym_flag}: failed to certify"
        assert dil_rounds[0] == 1, (
            f"4x jump (16->64) sym={sym_flag}: starved new columns, took {dil_rounds[0]} rounds (want 1)"
        )
        np.testing.assert_allclose(s_j1_h[:k_j], s_j[:k_j], rtol=1e-13, atol=1e-13)
        assert _svd_residual_max(w_j, s_j1_h, v_j1_h, k_j) < 1e-13
        assert _projector_err(v_j1_h[:, :k_j], u_j[:, :k_j].conj()) < 1e-13

        # Also verify _rsvd_face_kernel.call_warm on the exact same 4x jump!
        seed_j = td._rsvd_face_warm_seed(mesh, n_j, ell0_j, ell1_j)(v_j0)
        kern_j = td._rsvd_face_kernel(
            mesh, n_j, ell1_j, k_cert=k_j, cert_floor=cert_floor, symmetric_complex=sym_flag,
        )
        s_jk, v_jk = kern_j.call_warm(w_j_dev, seed_j)
        s_jk_h = np.asarray(jax.device_get(s_jk), dtype=np.float64)[0]
        v_jk_h = np.asarray(jax.device_get(v_jk), dtype=np.complex128)[0]
        assert np.all(np.isfinite(s_jk_h)), f"4x jump kernel sym={sym_flag}: failed to certify"
        np.testing.assert_allclose(s_jk_h[:k_j], s_j[:k_j], rtol=1e-13, atol=1e-13)
        assert _svd_residual_max(w_j, s_jk_h, v_jk_h, k_j) < 1e-13
        assert _projector_err(v_jk_h[:, :k_j], u_j[:, :k_j].conj()) < 1e-13

    # --- (3) In-place face_chol_qr2 failure recovery: 0 discarded W @ V GEMMs! ---
    expected_w_gemms_r0 = 2 * (td._RSVD_POWER_STEPS - 1) + 1  # 11 W-GEMMs (10 loop + 1 y_ext)

    # (3a) Genuine rank-deficient complex-symmetric matrix (rank=12 < ell=48):
    #      seed passes CholQR2, y0 = W @ v fails CholQR2 -> immediate in-place _ortho_eigh_dist(y0)
    #      + latch chol_active=False -> exact 11 W-GEMMs (NEVER 22!) and chol_calls == 2!
    rank_rd = 12
    u_rd = _rand_unitary(rng, n, rank_rd)
    s_rd = np.geomspace(1.0, 0.05, rank_rd)
    w_rd = (u_rd * s_rd[None, :]) @ u_rd.T
    w_rd = 0.5 * (w_rd + w_rd.T)

    orig_chol_ortho = td._rsvd_face_chol_ortho
    for case_tag, w_case, s_case, u_case, k_case, fail_on_call in (
        ("rank_deficient_step1", w_rd, s_rd, u_rd, rank_rd, None),
        ("injected_midloop_step4", w_np0, s_np0, u_np0, k_cert, 4),
    ):
        w_case_dev = device_put_process_local(w_case[None], face)
        rec_stats = {"w_gemms": 0, "mm_ct": 0, "chol_calls": 0, "ortho_eighs": 0, "dil_eighs": 0}

        def _spy_rec_helpers(*args, **kwargs):
            tup = orig_helpers(*args, **kwargs)
            probe, mm_fn, mm_ct_fn, *rest = tup

            def _mm_w(a, b):
                if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                    rec_stats["w_gemms"] += 1
                return mm_fn(a, b)

            def _mm_ct_w(a, b):
                if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                    rec_stats["mm_ct"] += 1
                    rec_stats["w_gemms"] += 1
                return mm_ct_fn(a, b)

            return (probe, _mm_w, _mm_ct_w, *rest)

        def _spy_rec_extras(*args, **kwargs):
            mm_conj_b_fn, *rest = orig_extras(*args, **kwargs)

            def _mm_cb_w(a, b):
                if int(a.shape[-2]) == n and int(a.shape[-1]) == n:
                    rec_stats["w_gemms"] += 1
                return mm_conj_b_fn(a, b)

            return (_mm_cb_w, *rest)

        def _spy_rec_chol(*args, **kwargs):
            real_fn = orig_chol_ortho(*args, **kwargs)

            def _wrapped_chol(y):
                idx_call = rec_stats["chol_calls"]
                rec_stats["chol_calls"] += 1
                q_out, ok_k = real_fn(y)
                if fail_on_call is not None and idx_call == fail_on_call:
                    return q_out, jnp.bool_(False)
                return q_out, ok_k

            return _wrapped_chol

        def _spy_rec_batched(self, a, *args, **kwargs):
            sz = int(a.shape[-1])
            if sz == ell:
                rec_stats["ortho_eighs"] += 1
            elif sz == 2 * ell:
                rec_stats["dil_eighs"] += 1
            return orig_batched(self, a, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(td, "_rsvd_face_dist_helpers", _spy_rec_helpers)
            mp.setattr(td, "_rsvd_face_dist_extras", _spy_rec_extras)
            mp.setattr(td, "_rsvd_face_chol_ortho", _spy_rec_chol)
            mp.setattr(plan_cls, "batched", _spy_rec_batched)
            s_rec, v_rec = td._rsvd_face_distributed(
                w_case_dev, mesh, n, ell, eigh_plan=eigh_plan,
                k_cert=k_case, cert_floor=cert_floor, symmetric_complex=True,
            )

        s_rec_h = np.asarray(jax.device_get(s_rec), dtype=np.float64)[0]
        v_rec_h = np.asarray(jax.device_get(v_rec), dtype=np.complex128)[0]
        assert np.all(np.isfinite(s_rec_h)), f"{case_tag}: recovery failed to certify"
        assert rec_stats["mm_ct"] == 0
        assert rec_stats["dil_eighs"] == 1, f"{case_tag}: expected 1 dilation round, got {rec_stats['dil_eighs']}"
        assert rec_stats["w_gemms"] == expected_w_gemms_r0, (
            f"{case_tag}: discarded W @ V GEMMs on CholQR failure! got {rec_stats['w_gemms']} "
            f"(want exact {expected_w_gemms_r0})"
        )
        want_chol_calls = 2 if fail_on_call is None else (fail_on_call + 1)
        assert rec_stats["chol_calls"] == want_chol_calls, (
            f"{case_tag}: chol_active did not latch False! chol_calls={rec_stats['chol_calls']} "
            f"(want {want_chol_calls})"
        )
        # Only steps from the failing step onward use _ortho_eigh_dist (2 eighs per step):
        # total ortho calls = 12 -> failing at step 1 => 11*2 = 22 ortho eighs; step 4 => 8*2 = 16!
        want_ortho_eighs = 2 * ((2 * (td._RSVD_POWER_STEPS - 1) + 2) - (want_chol_calls - 1))
        assert rec_stats["ortho_eighs"] == want_ortho_eighs, (
            f"{case_tag}: expected {want_ortho_eighs} ortho eighs, got {rec_stats['ortho_eighs']}"
        )
        np.testing.assert_allclose(s_rec_h[:k_case], s_case[:k_case], rtol=1e-13, atol=1e-13)
        assert _svd_residual_max(w_case, s_rec_h, v_rec_h, k_case) < 1e-13
        assert _projector_err(v_rec_h[:, :k_case], u_case[:, :k_case].conj()) < 1e-13


def test_w4f_trim_symmetrize_and_twosided_rsvd_fallback(monkeypatch):
    """LU-perturbed complex-symmetric TRIM faces (~1e-11 asymmetry) certify via
    _symmetrize_trim_face_program in Takagi mode, and if ever left un-symmetrized,
    fall back to two-sided O(N^2 ell) rSVD rather than O(N^3) full eigh."""
    from gw.response_bank import _symmetrize_trim_face_program

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(13009)
    n, k_sig, ell = 128, 12, 40

    u = _rand_unitary(rng, n, 48)
    s = np.concatenate([np.geomspace(1.0, 2e-3, k_sig), np.geomspace(1e-5, 1e-9, 48 - k_sig)])
    w_exact = (u * s[None, :]) @ u.T
    w_exact = 0.5 * (w_exact + w_exact.T)

    # Inject 1e-11 asymmetric LU noise (passes 1e-10 pair_sym_ok, breaks 7.5e-14 Takagi cert)
    # and a 1e-3 genuinely non-symmetric second row (must NOT be altered by _symmetrize_trim_face_program).
    noise = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    noise = 0.5 * (noise - noise.T)
    noise *= 1.0 / np.max(np.abs(noise))
    w_lu = w_exact + 5e-11 * np.max(np.abs(w_exact)) * noise
    w_nonsym = w_exact + 1e-3 * np.max(np.abs(w_exact)) * noise

    sym_fn = _symmetrize_trim_face_program(mesh)
    cleaned = np.asarray(jax.device_get(sym_fn(device_put_process_local(np.stack([w_lu, w_nonsym]), face))))
    assert float(np.max(np.abs(cleaned[0] - cleaned[0].T))) == 0.0
    np.testing.assert_allclose(cleaned[0], w_exact, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(cleaned[1], w_nonsym)

    # Cleaned matrix certifies directly in symmetric_complex=True Takagi mode with zero mm_ct.
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")
    s_clean, v_clean = td._rsvd_face_distributed(
        device_put_process_local(cleaned[0:1], face), mesh, n, ell,
        eigh_plan=eigh_plan, k_cert=k_sig, cert_floor=5e-4, symmetric_complex=True,
    )
    s_clean_h = np.asarray(jax.device_get(s_clean), dtype=np.float64)[0]
    v_clean_h = np.asarray(jax.device_get(v_clean), dtype=np.complex128)[0]
    assert np.all(np.isfinite(s_clean_h))
    np.testing.assert_allclose(s_clean_h[:k_sig], s[:k_sig], rtol=1e-13, atol=1e-13)
    assert _projector_err(v_clean_h[:, :k_sig], u[:, :k_sig].conj()) < 1e-12

    # Un-cleaned 5e-11 LU-perturbed matrix MUST recover via two-sided symmetric_complex=False rSVD
    # WITHOUT calling full O(N^3) distrib_la.right_singular_vectors!
    full_svd_calls = [0]
    orig_rsv = distrib_la.right_singular_vectors

    def _spy_rsv(*args, **kwargs):
        full_svd_calls[0] += 1
        return orig_rsv(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "right_singular_vectors", _spy_rsv)
        q_fb, s_fb = td._randomized_right_singular_vectors(
            device_put_process_local(w_lu[None], face), 1e-3,
            eigh_plan=eigh_plan,
            column_extent=lambda r: max(4, -(-int(r) // 4) * 4),
            multiplet_tol=1e-6, max_rank=24, symmetric_complex=True,
        )
    assert full_svd_calls[0] == 0, f"Unexpected O(N^3) full SVD fallback ({full_svd_calls[0]} calls)"
    _, s_ref, vh_ref = np.linalg.svd(w_lu)
    k_got = len(s_fb[0])
    assert k_got >= k_sig
    np.testing.assert_allclose(s_fb[0][:k_sig], s_ref[:k_sig], rtol=1e-11, atol=1e-11)
    assert _projector_err(np.asarray(jax.device_get(q_fb))[0, :, :k_sig], vh_ref[:k_sig].conj().T) < 1e-11

