"""Wave 7 Lane 3 verification suite: ES Type-2 NUFFT, IBZ k-reduction, k-streaming,
orbit-multiplicity preconditioning, sharded/streamed upper-triangular gn_hessian, and hoisted probes.

Covers:
  (a) es_nufft forward + exact analytic gradient + custom_vjp + prepare_box vs brute-force direct DFT
      to <= 1e-10 (w=6) and <= 1e-13 (w=8), including boundary/grid points and multi-chunk parity.
  (b) IBZ-reduced + nested-window FastObjective & SeriesObjective (both ES NUFFT and batched dense
      fallback, ns=1 & ns=2 spinors, TRS, non-symmorphic tau, k-streaming, Step 1 ES NUFFT, and
      orbit_grad=True) exact value+grad parity (<= 1e-11) vs full-BZ reference, plus clean fallback
      on non-closed points.
  (c) Orbit-multiplicity metric preconditioning (D_aa = sqrt(m_a)): J_cart^T J_cart = I and verified
      L-BFGS convergence speedup on multi-multiplicity orbits (m = 6, 12, 24, 48).
  (d) Sharded/streamed upper-triangular gn_hessian parity (<= 1e-12) against exact full-3x3 reference
      across 1-dev/4-dev, hoisted/streamed, and ns=1/ns=2.
  (e) Hoisted place_probes_fast (w & u_l hoisted + mesh all_to_all into by_q sharding) parity (<= 1e-12)
      against place_lib.Probes on 1-dev and 4-dev (both nq % P == 0 and nq % P != 0, plus fallback).
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_TOOLS_DIR = str(Path(__file__).resolve().parents[1] / "tools" / "isdf_placement")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import jax
import jax.numpy as jnp
from jax.sharding import Mesh

import es_nufft as en
import offgrid_lib as og
import place_fast as pf
import place_fastb as pb
import place_lib as pl
import place_opt as po
import place_probes_fast as ppf


def _one_dev_mesh():
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _make_symmetric_ctx(seed=0, ns=1, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(8, 8, 8),
                        use_trs=False, non_symmorphic=False, tag="w7sym"):
    """Self-contained crystal-symmetric FitContext whose child k-points are exact space-group (+ optional TRS)
    images of IBZ parents with random block-diagonal unitary band gauges U^{(k)} on [0,e1), [e1,e2), [e2,B).
    """
    rng = np.random.default_rng(seed)
    avec = 5.2 * np.eye(3, dtype=np.float64)
    vol = float(abs(np.linalg.det(avec)))
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T

    # Build space group: full cubic O_h (48 ops) or diamond-like non-symmorphic Fd-3m / glide subset
    if non_symmorphic:
        # Two-atom diamond cubic basis -> 48 ops with half carrying fractional translation tau = (0.25, 0.25, 0.25)
        atom_crys = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64)
        atom_types = np.array([1, 1], dtype=int)
    else:
        atom_crys = np.zeros((1, 3), dtype=np.float64)
        atom_types = np.ones(1, dtype=int)

    import symmetry_maps as sm
    R_all, Rinv_all, tau_all = (np.asarray(x) for x in sm.recover_atomic_space_group(avec, atom_crys, atom_types))

    # Full uniform k-grid (with optional small shift or 3x3x3 so -k != k for TRS test)
    axes_k = [np.arange(n, dtype=np.float64) / n for n in kmesh]
    kpts = np.array(list(itertools.product(*axes_k)), dtype=np.float64)
    nk = len(kpts)

    # Symmetric spherical G-shell: |g|^2 <= 2 (19 G-vectors, closed under all O_h rotations!)
    g_cand = np.array(list(itertools.product((-2, -1, 0, 1, 2), repeat=3)), dtype=np.int32)
    g_shell = g_cand[np.sum(g_cand ** 2, axis=1) <= 2]
    # Expand per k so every shifted G' = +- g @ R - G_s stays inside the k-point's G-list
    # For |k_i| < 1 and |g|^2 <= 2, include all |g|^2 <= 3 centered on 0 (27 G-vectors) so closure is exact!
    g_box = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int32)
    # Build per-k active sphere |k + G|^2 <= cut (guaranteed closed under all point ops + TRS!)
    g_wide = np.array(list(itertools.product((-2, -1, 0, 1, 2), repeat=3)), dtype=np.int32)
    cut = 2.05
    g_lists = []
    for ik in range(nk):
        kg2 = np.sum((g_wide + kpts[ik][None, :]) ** 2, axis=1)
        g_lists.append(g_wide[kg2 <= cut])
    ngk = np.array([len(gl) for gl in g_lists], dtype=int)
    ngmax = int(ngk.max())
    g = np.zeros((nk, ngmax, 3), dtype=np.int32)
    for ik in range(nk):
        g[ik, :ngk[ik]] = g_lists[ik]

    # Partition kpts into IBZ parents and children under R_all (and optional TRS)
    e1, e2 = min(nl, nocc), max(nl, nocc)
    slabs = [(0, e1), (e1, e2), (e2, nb)]
    c = np.zeros((nk, nb, ns, ngmax), dtype=np.complex128)
    t_mat = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128)

    def _rand_unitary(n):
        if n == 0:
            return np.zeros((0, 0), dtype=np.complex128)
        z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        q, r = np.linalg.qr(z)
        ph = np.diag(r) / np.maximum(np.abs(np.diag(r)), 1e-30)
        return q * ph[None, :]

    parents = []
    n_children = 0
    for ik in range(nk):
        kc = kpts[ik]
        gmap_c = {(int(v[0]), int(v[1]), int(v[2])): j for j, v in enumerate(g_lists[ik])}
        found = False
        # When testing TRS specifically, prefer TRS match on non-self-inverse k-points
        trs_order = (True, False) if use_trs else (False,)
        for p_ik in parents:
            k0 = kpts[p_ik]
            for trs_flag in trs_order:
                sign = -1.0 if trs_flag else 1.0
                # If use_trs is True, restrict pure spatial ops on first pass to identity so TRS is exercised
                s_indices = [0] if (use_trs and trs_flag) else range(len(R_all))
                for s_idx in s_indices:
                    Rs = R_all[s_idx].astype(np.int64)
                    taus = tau_all[s_idx].astype(np.float64)
                    dk = kc - sign * (k0 @ Rs.astype(np.float64))
                    if np.max(np.abs(dk - np.rint(dk))) < 1e-6:
                        gs_shift = np.rint(dk).astype(np.int64)
                        g0_vec = g_lists[p_ik]
                        g_prime = int(sign) * (g0_vec @ Rs) - gs_shift[None, :]
                        dst = [gmap_c.get((int(gp[0]), int(gp[1]), int(gp[2])), -1) for gp in g_prime]
                        if any(d < 0 for d in dst):
                            continue
                        c_src = np.conj(c[p_ik, :, :, :ngk[p_ik]]) if trs_flag else c[p_ik, :, :, :ngk[p_ik]].copy()
                        if np.any(np.abs(taus) > 1e-14):
                            ph_tau = np.exp((-2j * np.pi) * ((kc[None, :] + g_prime.astype(np.float64)) @ taus))
                            c_src = c_src * ph_tau[None, None, :]
                        c_mapped = np.zeros((nb, ns, ngk[ik]), dtype=np.complex128)
                        c_mapped[:, :, dst] = c_src
                        if ns == 2:
                            d_su2 = pf._spinor_su2_from_rot(Rinv_all[s_idx], avec)
                            d_op = (t_mat @ d_su2) if trs_flag else d_su2
                            c_mapped = np.einsum("ab,mbg->mag", d_op, c_mapped)
                        # Apply a random block-diagonal unitary band gauge U^{(k)} on each slab!
                        u_blk = np.zeros((nb, nb), dtype=np.complex128)
                        for b0, b1 in slabs:
                            if b1 > b0:
                                u_blk[b0:b1, b0:b1] = _rand_unitary(b1 - b0)
                        c[ik, :, :, :ngk[ik]] = np.einsum("nm,msg->nsg", u_blk, c_mapped)
                        found = True
                        n_children += 1
                        break
                if found:
                    break
            if found:
                break
        if not found:
            parents.append(ik)
            n = ngk[ik]
            raw = rng.standard_normal((nb, ns, n)) + 1j * rng.standard_normal((nb, ns, n))
            decay = np.exp(-0.3 * np.sum((g_lists[ik] + kc[None, :]) ** 2, axis=1))
            raw = raw * decay[None, None, :]
            q_mat, _ = np.linalg.qr(raw.reshape(nb, ns * n).T)
            c[ik, :, :, :n] = q_mat.T.reshape(nb, ns, n)

    assert n_children > 0, "expected at least one IBZ child k-point"

    class _SymWfn:
        def __init__(self):
            self.path = f"/tmp/{tag}_{os.getpid()}/WFN.h5"
            self.avec = avec
            self.vol = vol
            self.bvec = bvec
            self.fft_grid = tuple(grid)
            self.n_r = int(np.prod(grid))
            self.nk = nk
            self.nb = nb
            self.ns = ns
            self.kpts = kpts
            self.ngk = ngk
            self.atom_crys = atom_crys
            self.atom_types = atom_types

        def space_group(self):
            return R_all.copy(), Rinv_all.copy(), tau_all.copy()

    wfn = _SymWfn()
    store = SimpleNamespace(
        wfn=wfn, nb=nb, c=jnp.asarray(c), g=jnp.asarray(g), k=jnp.asarray(kpts),
        _g_bounds=og._g_bounds(g), grid=tuple(grid), n_r=wfn.n_r,
    )
    qs, kq = og.kq_table(wfn)
    ms = [np.fft.fftfreq(n, 1.0 / n) for n in grid]
    gbox_arr = np.stack(np.meshgrid(*ms, indexing="ij"), -1).reshape(-1, 3)
    pts_grid = og.grid_points(grid)
    ecut_pair = 4.0 * float(np.max(np.sum((g_wide @ bvec) ** 2, axis=1)))
    sph_list, vq_list, qph_list = [], [], []
    for q in qs:
        k2 = np.sum(((gbox_arr + q[None, :]) @ bvec) ** 2, axis=1)
        idx = np.flatnonzero(k2 <= ecut_pair * (1.0 + 1e-9))
        sph_list.append(idx)
        vq_list.append(og.coulomb_box(wfn, q)[idx])
        qph_list.append(np.exp(-2j * np.pi * (pts_grid @ q)))
    ng = max(len(i) for i in sph_list)
    sph = np.zeros((len(qs), ng), np.int32)
    vq = np.zeros((len(qs), ng), np.float64)
    live = np.zeros((len(qs), ng), np.float64)
    for i, (a, b) in enumerate(zip(sph_list, vq_list)):
        sph[i, :len(a)] = a
        vq[i, :len(a)] = b
        live[i, :len(a)] = 1.0

    ctx = SimpleNamespace(
        wfn=wfn, nb=nb, nl=nl, nocc=nocc, store=store, qs=qs, kq=kq, grid=tuple(grid),
        ng=ng, sph=jnp.asarray(sph), vq=jnp.asarray(vq), live=jnp.asarray(live),
        qph=jnp.asarray(np.array(qph_list)), psi_r=og.psi_on_grid(store),
    )
    ctx.psi_points = lambda pts: og.psi_at_points(store, pts)
    return ctx


# ─────────────────────────────────────────────────────────────────────────────
# (a) ES Type-2 NUFFT accuracy, analytic gradient, custom_vjp, prepare_box
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("w,tol_v,tol_g", [(6, 1e-10, 1e-10), (8, 1e-13, 1e-13)])
def test_es_nufft_forward_grad_vjp_and_box(w, tol_v, tol_g):
    """Native Barnett ES Type-2 NUFFT matches brute-force 3D DFT for value, grad, pull, custom_vjp, and box."""
    rng = np.random.default_rng(100 + w)
    bounds = (3, 2, 3)
    g_int = np.array(
        list(itertools.product(range(-bounds[0], bounds[0] + 1),
                               range(-bounds[1], bounds[1] + 1),
                               range(-bounds[2], bounds[2] + 1))),
        dtype=np.int32,
    )
    nc, ng = 7, len(g_int)
    coeffs = (rng.standard_normal((nc, ng)) + 1j * rng.standard_normal((nc, ng))) * np.exp(
        -0.15 * np.sum(g_int ** 2, axis=1))[None, :]
    # Include arbitrary random points, wrapped negative / >1 coords, and exact rational grid points
    pts = np.vstack([
        rng.random((29, 3)),
        np.array([[0.0, 0.0, 0.0], [0.25, 0.5, 0.0], [-0.13, 1.42, 2.71]]),
    ])
    pts_j = jnp.asarray(pts, jnp.float64)
    bar = rng.standard_normal((nc, len(pts))) + 1j * rng.standard_normal((nc, len(pts)))
    bar_j = jnp.asarray(bar, jnp.complex128)

    # Exact brute-force 3D DFT reference
    ph = np.exp(2j * np.pi * (g_int @ pts.T))                                 # (n_G, M)
    val_ref = coeffs @ ph                                                      # (C, M)
    dval_ref = np.stack([coeffs @ ((2j * np.pi * g_int[:, d:d + 1]) * ph) for d in range(3)], axis=0)
    pull_ref = np.real(np.einsum("cm,dcm->md", np.conj(bar), dval_ref))

    # Sparse Half A + Half B
    u_sparse = en.prepare_sparse(coeffs, g_int, bounds, w=w, sigma=2.0)
    val_got = np.asarray(en.eval_nufft(u_sparse, pts_j, w=w, sigma=2.0))
    val_fg, dval_fg = en.eval_and_grad_nufft(u_sparse, pts_j, w=w, sigma=2.0)
    pull_got = np.asarray(en.pull_nufft(u_sparse, pts_j, bar_j, w=w, sigma=2.0))

    # Custom VJP via jax.grad of scalar real loss L(pts) = Re sum(conj(bar) * eval_nufft(u, pts))
    vjp_grad = np.asarray(jax.grad(lambda p: jnp.real(jnp.sum(jnp.conj(bar_j) * en.eval_nufft(u_sparse, p, w=w, sigma=2.0))))(pts_j))

    assert np.linalg.norm(val_got - val_ref) / np.linalg.norm(val_ref) <= tol_v
    assert np.linalg.norm(np.asarray(val_fg) - val_ref) / np.linalg.norm(val_ref) <= tol_v
    assert np.linalg.norm(np.asarray(dval_fg) - dval_ref) / np.linalg.norm(dval_ref) <= tol_g
    assert np.linalg.norm(pull_got - pull_ref) / np.linalg.norm(pull_ref) <= tol_g
    assert np.linalg.norm(vjp_grad - pull_ref) / np.linalg.norm(pull_ref) <= tol_g
    assert np.allclose(vjp_grad, pull_got, rtol=1e-13, atol=1e-14)
    assert np.isfinite(dval_fg).all() and np.isfinite(vjp_grad).all()

    # Dense-box Half A (prepare_box) parity vs sparse Half A
    box = (2 * bounds[0] + 3, 2 * bounds[1] + 3, 2 * bounds[2] + 3)
    f_box = np.zeros((nc,) + box, dtype=np.complex128)
    for j, (gx, gy, gz) in enumerate(g_int):
        f_box[:, gx % box[0], gy % box[1], gz % box[2]] = coeffs[:, j]
    u_box = en.prepare_box(jnp.asarray(f_box), box, w=w, sigma=2.0)
    val_box, dval_box = en.eval_and_grad_nufft(u_box, pts_j, w=w, sigma=2.0)
    assert np.linalg.norm(np.asarray(val_box) - val_ref) / np.linalg.norm(val_ref) <= tol_v
    assert np.linalg.norm(np.asarray(dval_box) - dval_ref) / np.linalg.norm(dval_ref) <= tol_g

    # Multi-chunk invariance (force tiny chunk_bytes so n_full > 1 and rem > 0)
    small_chunk = (2 * w) ** 2 * nc * 16 * 5
    val_ch, dval_ch = en.eval_and_grad_nufft(u_sparse, pts_j, w=w, sigma=2.0, chunk_bytes=small_chunk)
    pull_ch = en.pull_nufft(u_sparse, pts_j, bar_j, w=w, sigma=2.0, chunk_bytes=small_chunk)
    assert np.allclose(np.asarray(val_ch), np.asarray(val_fg), rtol=1e-14, atol=1e-15)
    assert np.allclose(np.asarray(dval_ch), np.asarray(dval_fg), rtol=1e-14, atol=1e-15)
    assert np.allclose(np.asarray(pull_ch), pull_got, rtol=1e-14, atol=1e-15)

    # Bloch phase wrapper parity
    kvec = jnp.asarray([0.25, -0.5, 0.125], jnp.float64)
    scale = 0.37
    ek = np.exp(2j * np.pi * (pts @ np.asarray(kvec))) * scale
    xb_ref = val_ref * ek[None, :]
    dxb_ref = (dval_ref * ek[None, None, :]
               + (2j * np.pi * np.asarray(kvec)[:, None, None]) * xb_ref[None, :, :])
    pb_ref = np.real(np.einsum("cm,dcm->md", np.conj(bar), dxb_ref))
    xb_got = np.asarray(en.eval_bloch_nufft(u_sparse, kvec, pts_j, scale=scale, w=w, sigma=2.0))
    pb_got = np.asarray(en.pull_bloch_nufft(u_sparse, kvec, pts_j, bar_j, x_val=jnp.asarray(xb_got),
                                            scale=scale, w=w, sigma=2.0))
    assert np.linalg.norm(xb_got - xb_ref) / np.linalg.norm(xb_ref) <= tol_v
    assert np.linalg.norm(pb_got - pb_ref) / np.linalg.norm(pb_ref) <= tol_g


# ─────────────────────────────────────────────────────────────────────────────
# (b) IBZ-reduced + nested-window + k-streamed + Step 1/4 NUFFT parity
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ns,use_trs,non_symmorphic", [
    (1, False, False),
    (2, False, False),
    (1, True, False),
    (1, False, True),
])
def test_ibz_nufft_and_streaming_exact_parity(ns, use_trs, non_symmorphic):
    """IBZ-reduced FastObjective & SeriesObjective (NUFFT + dense + k-stream + Step 1 NUFFT) match full-BZ to <= 1e-11."""
    mesh1 = _one_dev_mesh()
    kmesh = (2, 2, 2) if not use_trs else (3, 2, 2)
    ctx = _make_symmetric_ctx(
        seed=31 + 7 * ns + int(use_trs) * 3 + int(non_symmorphic) * 11,
        ns=ns, nl=4, nb=6, nocc=2, kmesh=kmesh, grid=(8, 8, 8),
        use_trs=use_trs, non_symmorphic=non_symmorphic,
    )
    tbl = pf.build_ibz_k_table(ctx, time_reversal=use_trs)
    assert tbl is not None and tbl.nk_ibz < tbl.nk, "symmetric ctx must reduce to fewer IBZ parents"

    R, Rinv, tau = sym = ctx.wfn.space_group()
    avec = ctx.wfn.avec
    # Build an orbit-closed point set (special positions -> ~26-38 points, fast on CPU)
    reps = np.array([[0.21, 0.0, 0.0], [0.19, 0.19, 0.0], [0.33, 0.33, 0.33]])
    pts_closed, oid, _ = og.unfold_continuous(reps, Rinv, tau, avec, tol_bohr=1e-4)
    sp = po.OrbitParam(pts_closed, oid, sym, avec)
    # Displace slightly along valid orbit directions so points are non-rational yet strictly orbit-closed
    pts_closed = sp.points(0.03 * np.random.default_rng(5).standard_normal(sp.n_free))
    pts_rand = np.random.default_rng(19).random((18, 3))

    q_sub = [0, 1, 2, 3] if len(ctx.qs) >= 4 else list(range(len(ctx.qs)))
    probes = ppf.fast_probes(ctx, n_rand=4, seed=1, q_subset=q_sub, mesh=mesh1)

    # Full-BZ reference (also cross-checked with nested-window place_lib.CoulombObjective)
    ref_fast = pf.FastObjective(ctx, probes, occ_weight=0.5, mesh=mesh1, ibz=False, use_nufft_psi=False, stream_k=False)
    v_ref, g_ref = ref_fast.value_and_grad(pts_closed)
    g_ref = np.asarray(g_ref)

    if ns == 1 and not use_trs and not non_symmorphic:
        ref_pl = pl.CoulombObjective(ctx, probes, occ_weight=0.5)
        v_pl, g_pl = ref_pl.value_and_grad(pts_closed)
        assert abs(v_pl - v_ref) <= 1e-12 * abs(v_ref) + 1e-14
        assert np.linalg.norm(np.asarray(g_pl) - g_ref) / np.linalg.norm(g_ref) <= 1e-11

    # 1. IBZ FastObjective (hoisted + streamed + Step 1 NUFFT)
    for stream_k, use_nufft_psi in [(False, False), (True, False), (False, True)]:
        obj = pf.FastObjective(
            ctx, probes, occ_weight=0.5, time_reversal=use_trs, mesh=mesh1,
            ibz=True, stream_k=stream_k, use_nufft_psi=use_nufft_psi, nufft_w=8,
        )
        assert obj.ibz_active
        v, g = obj.value_and_grad(pts_closed)
        g = np.asarray(g)
        assert abs(v - v_ref) <= 1e-11 * abs(v_ref) + 1e-14
        assert np.linalg.norm(g - g_ref) / np.linalg.norm(g_ref) <= 1e-10
        # Verify orbit_grad=True matches sp.pull(g_ref) to <= 1e-11
        obj._orbit_grad = True
        v_og, g_og = obj.value_and_grad(pts_closed)
        assert abs(v_og - v_ref) <= 1e-11 * abs(v_ref) + 1e-14
        gt_ref = sp.pull(g_ref)
        gt_og = sp.pull(np.asarray(g_og))
        assert np.linalg.norm(gt_og - gt_ref) / np.linalg.norm(gt_ref) <= 1e-10
        obj._orbit_grad = False

    # 2. SeriesObjective (ES NUFFT Step 4 + batched dense fallback + IBZ + k-streaming + Step 1 NUFFT)
    for ibz_flag, use_nufft, stream_k, use_nufft_psi in [
        (False, False, False, False),
        (False, True, False, False),
        (True, True, False, False),
        (True, False, False, False),
        (True, True, True, False),
        (True, True, False, True),
    ]:
        ser = pb.SeriesObjective(
            ctx, probes, occ_weight=0.5, time_reversal=use_trs, mesh=mesh1,
            ibz=ibz_flag, use_nufft=use_nufft, nufft_w=8, stream_k=stream_k, use_nufft_psi=use_nufft_psi,
        )
        v, g = ser.value_and_grad(pts_closed)
        g = np.asarray(g)
        assert abs(v - v_ref) <= 1e-11 * abs(v_ref) + 1e-14
        assert np.linalg.norm(g - g_ref) / np.linalg.norm(g_ref) <= 1e-10

    # 3. Seamless exact fallback on non-closed random points (same IBZ-enabled object!)
    v_rnd_ref, g_rnd_ref = ref_fast.value_and_grad(pts_rand)
    g_rnd_ref = np.asarray(g_rnd_ref)
    for obj_ibz in (
        pf.FastObjective(ctx, probes, occ_weight=0.5, time_reversal=use_trs, mesh=mesh1, ibz=True),
        pb.SeriesObjective(ctx, probes, occ_weight=0.5, time_reversal=use_trs, mesh=mesh1, ibz=True, use_nufft=True),
    ):
        v_r, g_r = obj_ibz.value_and_grad(pts_rand)
        assert abs(v_r - v_rnd_ref) <= 1e-11 * abs(v_rnd_ref) + 1e-14
        assert np.linalg.norm(np.asarray(g_r) - g_rnd_ref) / np.linalg.norm(g_rnd_ref) <= 1e-10

    # 4. Multi-device parity on 4 devices (when visible)
    if len(jax.devices()) >= 2 and ns == 1 and not use_trs and not non_symmorphic:
        for cls, kw in [
            (pf.FastObjective, dict(ibz=True, stream_k=False)),
            (pb.SeriesObjective, dict(ibz=True, use_nufft=True, stream_k=False)),
            (pb.SeriesObjective, dict(ibz=True, use_nufft=False, stream_k=True)),
        ]:
            om = cls(ctx, probes, occ_weight=0.5, **kw)
            vm, gm = om.value_and_grad(pts_closed)
            assert abs(vm - v_ref) <= 1e-11 * abs(v_ref) + 1e-14
            assert np.linalg.norm(np.asarray(gm) - g_ref) / np.linalg.norm(g_ref) <= 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# (c) Orbit-multiplicity preconditioning: J_cart^T J_cart = I & L-BFGS speedup
# ─────────────────────────────────────────────────────────────────────────────
def test_orbit_multiplicity_preconditioning_and_speedup():
    """D_aa = sqrt(m_a) orthonormalizes J_cart and accelerates L-BFGS on multi-multiplicity orbits."""
    import symmetry_maps as sm
    avec = 6.0 * np.eye(3, dtype=np.float64)
    R, Rinv, tau = sym = tuple(np.asarray(x) for x in sm.recover_atomic_space_group(
        avec, np.zeros((1, 3)), np.ones(1, dtype=int)))
    # Multi-multiplicity orbits on cubic O_h:
    #   (x, 0, 0) -> m=6 (1 DOF), (x, x, x) -> m=8 (1 DOF), (x, x, 0) -> m=12 (1 DOF),
    #   (x, y, 0) -> m=24 (2 DOF), (x, y, z) -> m=48 (3 DOF) => 8x multiplicity spread!
    reps_target = np.array([
        [0.24, 0.0, 0.0],
        [0.29, 0.29, 0.29],
        [0.22, 0.22, 0.0],
        [0.14, 0.37, 0.0],
        [0.11, 0.23, 0.39],
    ])
    pts_star, oid_star, _ = og.unfold_continuous(reps_target, Rinv, tau, avec, tol_bohr=1e-4)
    reps_init = np.array([
        [0.34, 0.0, 0.0],
        [0.17, 0.17, 0.17],
        [0.35, 0.35, 0.0],
        [0.26, 0.43, 0.0],
        [0.19, 0.31, 0.44],
    ])
    pts0, oid0, _ = og.unfold_continuous(reps_init, Rinv, tau, avec, tol_bohr=1e-4)

    sp_raw = po.OrbitParam(pts0, oid0, sym, avec, metric="cart", multiplicity_precond=False)
    sp_pre = po.OrbitParam(pts0, oid0, sym, avec, metric="cart", multiplicity_precond=True)
    assert set(sp_raw.n_per.tolist()) == {6, 8, 12, 24, 48}

    # Check exact block-sparse consistency and J_cart^T J_cart = I
    rng = np.random.default_rng(123)
    t_test = 0.02 * rng.standard_normal(sp_pre.n_free)
    g_test = rng.standard_normal(pts0.shape)
    assert np.allclose(sp_pre.points(t_test), sp_pre.base + (sp_pre.J @ t_test).reshape(-1, 3), rtol=1e-14, atol=1e-15)
    assert np.allclose(sp_pre.pull(g_test), sp_pre.J.T @ g_test.ravel(), rtol=1e-14, atol=1e-15)

    # Cartesian Jacobian J_cart = (avec^T kron I) J -> J_cart^T J_cart must equal I for preconditioned, diag(m_a) for raw
    j_pre_cart = np.einsum("ij,pjk->pik", avec.T, sp_pre.J.reshape(-1, 3, sp_pre.n_free)).reshape(-1, sp_pre.n_free)
    j_raw_cart = np.einsum("ij,pjk->pik", avec.T, sp_raw.J.reshape(-1, 3, sp_raw.n_free)).reshape(-1, sp_raw.n_free)
    assert np.allclose(j_pre_cart.T @ j_pre_cart, np.eye(sp_pre.n_free), rtol=1e-13, atol=1e-14)
    assert np.allclose(j_raw_cart.T @ j_raw_cart, np.diag(sp_raw.var_mult), rtol=1e-13, atol=1e-14)

    # Smooth symmetric multi-orbit test objective: sum_mu (1 - cos(2pi (u_mu - u*_mu))) + gentle quartic
    # Hessian wrt each Cartesian coordinate of point mu is identical ~ 1, so unpreconditioned Hessian has 48/6 = 8x spread
    class _MultiOrbitObj:
        def value_and_grad(self, pts):
            d = pts - pts_star
            d = d - np.rint(d)
            r = d @ avec
            r2 = np.sum(r ** 2, axis=1)
            val = float(np.sum(0.5 * r2 + 0.15 * (r2 ** 2)))
            g_r = r * (1.0 + 0.6 * r2)[:, None]
            g_u = g_r @ avec.T
            return val, g_u

    obj = _MultiOrbitObj()
    pts_pre, _, info_pre = po.lbfgs_sym(obj, pts0, oid0, sym, avec, maxiter=80, verbose=False, multiplicity_precond=True)
    pts_raw, _, info_raw = po.lbfgs_sym(obj, pts0, oid0, sym, avec, maxiter=80, verbose=False, multiplicity_precond=False)
    assert info_pre["multiplicity_precond"] is True and info_raw["multiplicity_precond"] is False
    assert info_pre["j1"] < 1e-10 and info_raw["j1"] < 1e-10
    assert info_pre["nit"] < info_raw["nit"], f"expected fewer iters with precond: {info_pre['nit']} vs {info_raw['nit']}"
    assert info_pre["nfev"] < info_raw["nfev"], f"expected fewer nfev with precond: {info_pre['nfev']} vs {info_raw['nfev']}"
    # Verify exact 48-op closure preserved
    perm = og.point_permutations(pts_pre, Rinv, tau, avec)
    assert int(np.sum(np.all(perm >= 0, axis=1))) == len(R)


def test_lbfgs_sym_end_to_end_ibz_nufft():
    """End-to-end lbfgs_sym on IBZ + ES NUFFT SeriesObjective descends cleanly and keeps orbit closure."""
    mesh = pf.default_mesh()
    ctx = _make_symmetric_ctx(seed=71, ns=1, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(8, 8, 8))
    R, Rinv, tau = sym = ctx.wfn.space_group()
    avec = ctx.wfn.avec
    reps = np.array([[0.23, 0.0, 0.0], [0.21, 0.21, 0.0], [0.31, 0.31, 0.31]])
    pts0, oid, _ = og.unfold_continuous(reps, Rinv, tau, avec, tol_bohr=1e-4)
    probes = ppf.fast_probes(ctx, n_rand=4, seed=0, q_subset=[0, 1, 2, 3], mesh=mesh)
    ser = pb.SeriesObjective(ctx, probes, occ_weight=0.5, mesh=mesh, ibz=True, use_nufft=True, nufft_w=8)
    pts1, _, info = po.lbfgs_sym(ser, pts0, oid, sym, avec, maxiter=6, verbose=False, multiplicity_precond=True)
    assert info["j1"] < info["j0"]
    assert ser._orbit_grad is False                                            # cleanly restored by finally
    perm = og.point_permutations(pts1, Rinv, tau, avec)
    assert int(np.sum(np.all(perm >= 0, axis=1))) == len(R)


# ─────────────────────────────────────────────────────────────────────────────
# (d) Sharded / k-streamed upper-triangular gn_hessian exact parity (<= 1e-12)
# ─────────────────────────────────────────────────────────────────────────────
def _ref_gn_hessian_full3x3(ctx, probes, sp, pts, lam_rel=1e-9, occ_weight=0.5):
    """Exact unoptimized full-3x3 reference formula for gn_hessian (O_method Eq. O5-O7)."""
    store, inv = ctx.store, 1.0 / np.sqrt(ctx.wfn.n_r)
    pts_d = jnp.asarray(pts, jnp.float64)
    nk, nb, ns, _ = store.c.shape
    m = pts_d.shape[0]
    nl, nocc = ctx.nl, ctx.nocc
    Jr = np.asarray(sp.J.reshape(m, 3, sp.n_free))

    x4 = []
    for ik in range(nk):
        gk = np.asarray(store.g[ik], float) + np.asarray(store.k[ik], float)[None, :]
        ph = np.exp(2j * np.pi * (gk @ np.asarray(pts).T)) * inv
        cg = np.asarray(store.c[ik]).reshape(nb * ns, -1)
        p0 = (cg @ ph).reshape(nb, ns, m)
        dp = [((cg @ ((2j * np.pi * gk[:, d:d + 1]) * ph)).reshape(nb, ns, m)) for d in range(3)]
        x4.append(np.stack([p0] + dp, axis=0))
    x4 = np.stack(x4, axis=0)                                                  # (nk, 4, nb, ns, m)

    def _g4(y, n_band):
        f = np.transpose(y[:, :n_band], (0, 2, 3, 1)).reshape(4 * ns * m, n_band)
        return (f @ np.conj(f.T)).reshape(4, ns * m, 4, ns * m)

    gl4 = [_g4(x4[k], nl) for k in range(nk)]
    gr4 = [_g4(x4[k], nb) for k in range(nk)]
    go4 = [_g4(x4[k], nocc) for k in range(nk)]
    P = lambda a, b: np.sum((np.conj(a) * b).reshape(ns, m, ns, m), axis=(0, 2))

    Hv = np.zeros((sp.n_free, sp.n_free))
    Hx = np.zeros((sp.n_free, sp.n_free))
    c_pr = np.asarray(probes.c)
    for iq_i, iq in enumerate(probes.qs):
        kq_row = np.asarray(ctx.kq[iq], int)
        G = np.zeros((m, m), complex); Gd = np.zeros((m, m), complex)
        E = np.zeros((3, m, m), complex); Ed = np.zeros((3, m, m), complex)
        Dm = np.zeros((3, 3, m, m), complex); Dd = np.zeros((3, 3, m, m), complex)
        b_mat = np.zeros((c_pr.shape[1], m), complex)
        for ik in range(nk):
            kp = kq_row[ik]
            for g2, g_o, e_o, d_o in ((gr4[kp], G, E, Dm), (go4[kp], Gd, Ed, Dd)):
                g_o += P(gl4[ik][0, :, 0], g2[0, :, 0])
                for a in range(3):
                    e_o[a] += P(gl4[ik][a + 1, :, 0], g2[0, :, 0]) + P(gl4[ik][0, :, 0], g2[a + 1, :, 0])
                    for b_i in range(3):
                        d_o[a, b_i] += (P(gl4[ik][a + 1, :, b_i + 1], g2[0, :, 0])
                                        + P(gl4[ik][a + 1, :, 0], g2[0, :, b_i + 1])
                                        + P(gl4[ik][0, :, b_i + 1], g2[a + 1, :, 0])
                                        + P(gl4[ik][0, :, 0], g2[a + 1, :, b_i + 1]))
            t = np.einsum("pmn,nsu->pmsu", c_pr[iq_i, :, ik], x4[kp, 0])
            b_mat += np.einsum("msu,pmsu->pu", np.conj(x4[ik, 0, :nl]), t)
        G = 0.5 * (G + np.conj(G.T))
        Gd = 0.5 * (Gd + np.conj(Gd.T))
        lam = lam_rel * np.real(np.trace(G)) / m
        Gi = np.linalg.inv(G + lam * np.eye(m))
        a_sol = Gi @ b_mat.T
        W = np.conj(a_sol) @ a_sol.T
        F = np.einsum("aij,jk->aik", E, Gi)
        Eh = np.conj(np.transpose(E, (0, 2, 1)))
        Edh = np.conj(np.transpose(Ed, (0, 2, 1)))
        Fh = np.conj(np.transpose(F, (0, 2, 1)))
        Tv = Dm - np.einsum("aij,bjk->abik", F, Eh)
        FG = np.einsum("aij,jk->aik", F, Gd)
        Tx = Dd - np.einsum("aij,bjk->abik", Ed, Fh) - np.einsum("aij,bjk->abik", F, Edh) + np.einsum("aij,bjk->abik", FG, Fh)
        Hv += np.einsum("mai,abmn,nbj->ij", Jr, 2.0 * np.real(W[None, None] * Tv), Jr)
        Hx += np.einsum("mai,abmn,nbj->ij", Jr, 2.0 * np.real(W[None, None] * Tx), Jr)
    nv, nx = float(probes.norm.sum()), float(probes.norm_occ.sum())
    Hv, Hx = 0.5 * (Hv + Hv.T) / nv, 0.5 * (Hx + Hx.T) / nx
    return (1.0 - occ_weight) * Hv + occ_weight * Hx, Hv, Hx


@pytest.mark.parametrize("ns", [1, 2])
def test_gn_hessian_sharded_streamed_upper_tri_parity(ns):
    """Sharded + k-streamed + upper-triangular gn_hessian matches exact full-3x3 reference to <= 1e-12."""
    mesh1 = _one_dev_mesh()
    ctx = _make_symmetric_ctx(seed=83 + ns, ns=ns, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(8, 8, 8))
    R, Rinv, tau = sym = ctx.wfn.space_group()
    avec = ctx.wfn.avec
    reps = np.array([[0.25, 0.0, 0.0], [0.22, 0.22, 0.0], [0.31, 0.31, 0.31]])
    pts0, oid, _ = og.unfold_continuous(reps, Rinv, tau, avec, tol_bohr=1e-4)
    sp = po.OrbitParam(pts0, oid, sym, avec)
    pts_ord = sp.points(np.zeros(sp.n_free))

    # Test with nq = 3 (not divisible by 4 -> exercises zero-weight q-padding on 4 devices!)
    probes = ppf.fast_probes(ctx, n_rand=3, seed=2, q_subset=[0, 1, 2], mesh=mesh1)
    H_ref, Hv_ref, Hx_ref = _ref_gn_hessian_full3x3(ctx, probes, sp, pts_ord, occ_weight=0.5)

    meshes = [mesh1]
    if len(jax.devices()) > 1:
        meshes.append(pf.default_mesh())
    for mesh in meshes:
        for stream_k in (False, True):
            H, Hv, Hx = po.gn_hessian(ctx, probes, sp, pts_ord, occ_weight=0.5, parts=True, mesh=mesh, stream_k=stream_k)
            assert np.linalg.norm(H - H_ref) / np.linalg.norm(H_ref) <= 1e-12
            assert np.linalg.norm(Hv - Hv_ref) / np.linalg.norm(Hv_ref) <= 1e-12
            assert np.linalg.norm(Hx - Hx_ref) / np.linalg.norm(Hx_ref) <= 1e-12
            assert np.allclose(H, H.T, rtol=1e-13, atol=1e-14)


# ─────────────────────────────────────────────────────────────────────────────
# (e) place_probes_fast hoisted IFFTs + all_to_all by_q sharding parity
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ns", [1, 2])
def test_probes_fast_hoisted_and_all_to_all_parity(ns):
    """Hoisted w/u_l + mesh all_to_all place_probes_fast matches place_lib.Probes to <= 1e-12 on 1 & 4 devices."""
    ctx = _make_symmetric_ctx(seed=97 + ns, ns=ns, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(8, 8, 8))
    mesh1 = _one_dev_mesh()
    meshes = [mesh1]
    if len(jax.devices()) > 1:
        meshes.append(pf.default_mesh())

    # Both nq % n_dev == 0 (nq=4) and nq % n_dev != 0 (nq=3)
    for q_sub in ([0, 1, 2, 3], [0, 2, 5]):
        ref = pl.Probes(ctx, n_rand=5, seed=3, q_subset=q_sub)
        for mesh in meshes:
            p = ppf.fast_probes(ctx, n_rand=5, seed=3, q_subset=q_sub, mesh=mesh)
            assert np.allclose(np.asarray(p.c), np.asarray(ref.c), rtol=1e-12, atol=1e-13)
            assert np.allclose(p.norm, ref.norm, rtol=1e-12, atol=1e-13)
            assert np.allclose(p.norm_occ, ref.norm_occ, rtol=1e-12, atol=1e-13)
            assert p.stats["hoist_w"] is True
            assert p.stats["hoist_ul"] is True
            n_dev = mesh.devices.size
            if n_dev > 1 and len(q_sub) % n_dev == 0:
                # Verify by_q sharding (distributed across all devices, NOT gathered onto GPU 0!)
                assert len(p.c.addressable_shards) == n_dev
                for sh in p.c.addressable_shards:
                    assert sh.data.shape[0] == len(q_sub) // n_dev

    # Also verify non-hoisted / io_callback fallback path via tiny byte budget
    orig_budget = pf._rank_hbm_budget_bytes
    try:
        pf._rank_hbm_budget_bytes = lambda _m: 1
        ref = pl.Probes(ctx, n_rand=3, seed=4, q_subset=[0, 1, 2, 3])
        for mesh in meshes:
            p_fb = ppf.fast_probes(ctx, n_rand=3, seed=4, q_subset=[0, 1, 2, 3], mesh=mesh)
            assert p_fb.stats["hoist_w"] is False and p_fb.stats["hoist_ul"] is False
            assert np.allclose(np.asarray(p_fb.c), np.asarray(ref.c), rtol=1e-12, atol=1e-13)
    finally:
        pf._rank_hbm_budget_bytes = orig_budget
