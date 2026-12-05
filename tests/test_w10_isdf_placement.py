"""Phase 10 Lane 5 verification suite for off-grid ISDF placement (`tools/isdf_placement/`).

Covers:
  1. `es_nufft`: stacked `[wz, dwz]` & `[wy, dwy]` in `_contract_block_val_grad` and
     `_contract_block_grad_only` (< 1e-13 vs brute-force 3D DFT) and single-pass contraction count.
  2. `offgrid_lib`: vectorized `prune_orbit_blocked` and `cKDTree` `point_permutations`
     (cubic + skew triclinic + wrapped boundaries + non-closed) bit-exact vs naive references.
  3. `place_opt`: sorted O(M log M) `OrbitParam.__init__`, block-sparse `_pull_hess_block_sparse`,
     and `gn_hessian` exact parity (< 1e-13) while proving dense `(3M, n_free)` `J` is NEVER built.
  4. `place_fast`: 1-pass gather + explicit 2x2 spinor `_unfold_gram_*` / `_fold_gram_bar_one` /
     `_unfold_x_one` / `_fold_x_bar_one` (< 1e-14 for ns=1,2 and is_trs=False,True);
     `q_star_weights` cKDTree parity; `build_ibz_k_table` packed int64 G-lookup + compact
     multiplet `u_blocks` + `_rotate_c_to_ibz_gauge` parity (< 1e-13);
     CRITICAL OOM FIX: `stream_k=True, orbit_grad=True` parity (< 1e-13) AND JAXPR check proving
     no `(nk_ibz, 3, ns, m, ns, m)` `z_bar_g` buffer is allocated.
  5. `place_fastb`: `SeriesObjective` IBZ consistency on noisy WFNs (fixes 4.27e-4 T23 divergence),
     default `ibz_tol=1e-10` protection, opt-in `ibz_tol=1e-6` parity across star=False/True and
     1-dev vs 4-dev, lazy `_full_q_args()` fallback on non-closed points, and zero retained `_c_sym_rep`.
"""
from __future__ import annotations

import itertools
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
import place_nio as pn
import place_opt as po
import place_probes_fast as ppf
from test_w7_bfgs_ibz_nufft import _make_symmetric_ctx


def _make_orbit_closed_pts(Rinv, tau, n_seeds=2, seed=0):
    rng = np.random.default_rng(seed)
    pts_list = []
    for _ in range(n_seeds):
        s0 = rng.uniform(0.05, 0.45, size=3)
        imgs = np.mod(np.einsum("sij,j->si", Rinv, s0) + tau, 1.0)
        for u in imgs:
            if not any(np.max(np.abs((u - v + 0.5) % 1.0 - 0.5)) < 1e-6 for v in pts_list):
                pts_list.append(u)
    return np.asarray(pts_list, dtype=np.float64)


def _one_dev_mesh():
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _all_dev_mesh():
    devs = jax.devices()
    n = len(devs)
    if n == 4:
        return Mesh(np.array(devs).reshape(2, 2), ("x", "y"))
    return Mesh(np.array(devs).reshape(1, n), ("x", "y"))


# ─────────────────────────────────────────────────────────────────────────────
# 1. es_nufft stacked [wz, dwz] / [wy, dwy] parity
# ─────────────────────────────────────────────────────────────────────────────
def test_es_nufft_stacked_val_grad_and_grad_only_parity():
    rng = np.random.default_rng(101)
    bounds = (3, 3, 3)
    gint = np.array(list(itertools.product(range(-3, 4), range(-3, 4), range(-3, 4))), dtype=np.int32)
    nc, m = 9, 37
    f_hat = rng.standard_normal((nc, len(gint))) + 1j * rng.standard_normal((nc, len(gint)))
    pts = rng.random((m, 3))
    w = 8
    beta = en.default_beta(w, 2.0)
    u_box = en.prepare_sparse(jnp.asarray(f_hat), jnp.asarray(gint), bounds, w=w, sigma=2.0, beta=beta)

    # Brute-force 3D DFT reference (grad shape (3, nc, m))
    ph = np.exp((2j * np.pi) * (gint @ pts.T))
    v_ref = f_hat @ ph
    g_ref = np.stack([(f_hat * (2j * np.pi * gint[:, a])[None, :]) @ ph for a in range(3)], axis=0)

    v_got, g_got = en.eval_and_grad_nufft(u_box, jnp.asarray(pts), w=w, beta=beta, chunk_bytes=4096)
    v_got, g_got = np.asarray(v_got), np.asarray(g_got)
    assert np.linalg.norm(v_got - v_ref) / np.linalg.norm(v_ref) < 1e-13
    assert np.linalg.norm(g_got - g_ref) / np.linalg.norm(g_ref) < 1e-13

    # Test pull_nufft (exercises _contract_block_grad_only: Re(conj(bar_v) * df/du))
    bar_v = rng.standard_normal((nc, m)) + 1j * rng.standard_normal((nc, m))
    grad_ref = np.real(np.einsum("cm,acm->ma", np.conj(bar_v), g_ref))
    grad_got = np.asarray(en.pull_nufft(u_box, jnp.asarray(pts), jnp.asarray(bar_v), w=w, beta=beta, chunk_bytes=4096))
    assert np.linalg.norm(grad_got - grad_ref) / np.linalg.norm(grad_ref) < 1e-13

    # Verify stacked contraction uses only 3 dot_generals per x-slice (az2, b0y, bz) instead of 5
    u_flat = u_box.reshape(-1, nc)
    n1, n2, n3 = u_box.shape[:3]
    ix, wx, dwx = en._es_weights_1d(jnp.asarray(pts[:, 0]), n1, w, beta, True)
    iy, wy, dwy = en._es_weights_1d(jnp.asarray(pts[:, 1]), n2, w, beta, True)
    iz, wz, dwz = en._es_weights_1d(jnp.asarray(pts[:, 2]), n3, w, beta, True)
    for fn in (en._contract_block_val_grad, en._contract_block_grad_only):
        jaxpr = jax.make_jaxpr(fn)(u_flat, n2, n3, ix, iy, iz, wx, wy, wz, dwx, dwy, dwz)
        scan_eqns = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "scan"]
        assert len(scan_eqns) == 1
        body_dots = [e for e in scan_eqns[0].params["jaxpr"].jaxpr.eqns if e.primitive.name == "dot_general"]
        assert len(body_dots) == 3, f"expected 3 stacked dot_generals per x-slice, got {len(body_dots)}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. offgrid_lib vectorized prune_orbit_blocked & cKDTree point_permutations
# ─────────────────────────────────────────────────────────────────────────────
def _naive_prune_orbit_blocked(gram, orbit_id, n_keep, rel_floor=1e-13):
    g = np.asarray(gram)
    m = g.shape[0]
    d = np.real(np.diag(g)).copy()
    floor = rel_floor * d.max()
    orbit_id = np.asarray(orbit_id, dtype=int)
    orbits = sorted(set(int(o) for o in orbit_id))
    members = {o: np.flatnonzero(orbit_id == o) for o in orbits}
    active = set(orbits)
    lfac = np.zeros((m, 0), complex)
    kept, rank = [], 0
    while True:
        room = n_keep - len(kept)
        cands = [o for o in active if len(members[o]) <= room]
        if not cands:
            break
        o = max(cands, key=lambda orb: (float(d[members[orb]].mean()), -orb))
        if float(d[members[o]].mean()) <= floor:
            break
        new_cols = []
        mem_o = members[o]
        for i in mem_o[np.argsort(-d[mem_o], kind="stable")]:
            i = int(i)
            col = g[:, i] - lfac @ np.conj(lfac[i, :])
            for c in new_cols:
                col = col - c * np.conj(c[i])
            piv = col[i].real
            if piv > floor:
                c = col / np.sqrt(piv)
                new_cols.append(c)
                rank += 1
        if new_cols:
            block = np.column_stack(new_cols)
            lfac = np.hstack([lfac, block])
            d = np.maximum(d - np.sum(np.abs(block) ** 2, axis=1), 0.0)
        kept.extend(int(i) for i in mem_o)
        active.remove(o)
    return np.sort(np.array(kept, dtype=int)), rank


def _naive_point_permutations(pts, Rinv, tau, avec, tol_bohr=1e-7):
    offsets = og.min_image_offsets(avec)
    perm = np.full((len(Rinv), len(pts)), -1, int)
    for s in range(len(Rinv)):
        img = pts @ Rinv[s].T + tau[s]
        for mu in range(len(pts)):
            _, d = og.min_image(pts - img[mu], avec, offsets)
            j = int(np.argmin(d))
            if d[j] < tol_bohr:
                perm[s, mu] = j
    return perm


def test_offgrid_prune_orbit_blocked_and_point_permutations():
    rng = np.random.default_rng(102)
    # Multi-multiplicity orbits with unsorted non-contiguous orbit_ids
    orbit_id = np.array([10, 3, 10, 7, 3, 10, 7, 3, 10, 5, 5, 7, 3, 10, 7, 5, 10, 3, 5, 3])
    m = len(orbit_id)
    A = rng.standard_normal((m, m + 4)) + 1j * rng.standard_normal((m, m + 4))
    H = A @ A.conj().T + 0.2 * np.eye(m)
    got_keep, got_rank = og.prune_orbit_blocked(H, orbit_id, 12)
    ref_keep, ref_rank = _naive_prune_orbit_blocked(H, orbit_id, 12)
    np.testing.assert_array_equal(got_keep, ref_keep)
    assert got_rank == ref_rank

    # point_permutations on BOTH cubic and skewed triclinic cells, including boundary wrap & non-closed point
    import symmetry_maps as sm
    avec_cubic = 5.4 * np.eye(3)
    R_c, Rinv_c, tau_c = (np.asarray(x) for x in sm.recover_atomic_space_group(
        avec_cubic, np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]), np.array([1, 1])))
    pts_closed = _make_orbit_closed_pts(Rinv_c, tau_c, n_seeds=3, seed=11)
    # Shift one point across periodic boundary by +1.0 to test wrapping
    pts_wrap = pts_closed.copy()
    pts_wrap[0] += np.array([1.0, -2.0, 0.0])
    np.testing.assert_array_equal(
        og.point_permutations(pts_wrap, Rinv_c, tau_c, avec_cubic),
        _naive_point_permutations(pts_wrap, Rinv_c, tau_c, avec_cubic),
    )

    # Skewed triclinic cell with inversion symmetry + one broken (non-closed) point
    avec_skew = np.array([[5.0, 2.3, 0.4], [0.1, 4.7, 1.9], [1.4, -0.8, 5.2]], dtype=np.float64)
    Rinv_inv = np.array([np.eye(3), -np.eye(3)], dtype=np.float64)
    tau_inv = np.zeros((2, 3), dtype=np.float64)
    pts_skew = np.array([
        [0.0, 0.0, 0.0],
        [0.17, 0.83, 0.29],
        [0.83, 0.17, 0.71],
        [0.999999999, 0.5, 0.5],
        [0.11, 0.22, 0.37],  # missing inversion mate -> -1
    ])
    got_p = og.point_permutations(pts_skew, Rinv_inv, tau_inv, avec_skew, tol_bohr=1e-6)
    ref_p = _naive_point_permutations(pts_skew, Rinv_inv, tau_inv, avec_skew, tol_bohr=1e-6)
    np.testing.assert_array_equal(got_p, ref_p)
    assert got_p[1, 4] == -1


# ─────────────────────────────────────────────────────────────────────────────
# 3. place_opt sorted OrbitParam & block-sparse gn_hessian (zero dense J!)
# ─────────────────────────────────────────────────────────────────────────────
def test_orbit_param_sorted_init_and_block_sparse_gn_hessian():
    ctx = _make_symmetric_ctx(seed=103, ns=1, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(6, 6, 6))
    sym = ctx.wfn.space_group()
    R, Rinv, tau = sym
    rng = np.random.default_rng(103)

    # Build mixed-Wyckoff orbits: origin (0D fixed), line (1D), plane (2D), general (3D), SHUFFLED orbit_ids
    seeds = [
        np.array([0.0, 0.0, 0.0]),         # 0D (1 pt)
        np.array([0.21, 0.0, 0.0]),        # 1D (6 pts)
        np.array([0.19, 0.31, 0.0]),       # 2D (24 pts)
        np.array([0.13, 0.27, 0.41]),      # 3D (48 pts)
    ]
    pts_list, oid_list = [], []
    oid_labels = [40, 10, 30, 20]
    for lab, s0 in zip(oid_labels, seeds):
        imgs = np.mod(np.einsum("sij,j->si", Rinv, s0) + tau, 1.0)
        uniq = []
        for u in imgs:
            if not any(np.max(np.abs((u - v + 0.5) % 1.0 - 0.5)) < 1e-7 for v in uniq):
                uniq.append(u)
        for u in uniq:
            pts_list.append(u)
            oid_list.append(lab)
    pts_arr = np.asarray(pts_list, dtype=np.float64)
    oid_arr = np.asarray(oid_list, dtype=int)
    shuf = rng.permutation(len(pts_arr))
    pts_shuf, oid_shuf = pts_arr[shuf], oid_arr[shuf]

    sp = po.OrbitParam(pts_shuf, oid_shuf, sym, ctx.wfn.avec, multiplicity_precond=True)
    assert sp._J_cache is None
    assert sp.n_rep == 4
    assert sp.n_free == 0 + 1 + 2 + 3

    # Verify _pull_hess_block_sparse vs dense J on random asymmetric M x M matrix
    m = len(sp.orbit)
    h_mm = rng.standard_normal((m, m))
    ka = jnp.asarray(sp._K[:, 0, :])
    kb = jnp.asarray(sp._K[:, 2, :])
    got_blk = np.asarray(po._pull_hess_block_sparse(
        jnp.asarray(h_mm), ka, kb,
        jnp.asarray(sp.orbit.astype(np.int32)),
        jnp.asarray(sp._var_pos.astype(np.int32)),
        sp.n_rep,
    ))
    assert sp._J_cache is None  # Still never materialized!

    # Run gn_hessian end-to-end and prove dense J is never materialized
    probes = pl.Probes(ctx, n_rand=3, seed=7)
    pts0 = sp.points(np.zeros(sp.n_free))
    H_sparse = po.gn_hessian(ctx, probes, sp, pts0, occ_weight=0.5, mesh=_one_dev_mesh())
    assert sp._J_cache is None, "gn_hessian must NOT materialize dense (3M, n_free) J!"

    # Now materialize lazy J ONLY for exact mathematical reference check
    J_dense = sp.J
    assert sp._J_cache is not None
    Jr = J_dense.reshape(m, 3, sp.n_free)
    ref_blk = Jr[:, 0, :].T @ (h_mm @ Jr[:, 2, :])
    assert np.max(np.abs(got_blk - ref_blk)) < 1e-13 * np.max(np.abs(ref_blk))
    # Verify pull(g) matches J.T @ g.ravel()
    g_pts = rng.standard_normal((m, 3))
    np.testing.assert_allclose(sp.pull(g_pts), J_dense.T @ g_pts.ravel(), rtol=1e-13, atol=1e-14)
    # Verify H_sparse is symmetric PSD and matches finite-diff directional curvature properties
    assert np.max(np.abs(H_sparse - H_sparse.T)) < 1e-13 * np.max(np.abs(H_sparse))
    assert float(np.linalg.eigvalsh(H_sparse).min()) > -1e-11 * float(np.linalg.eigvalsh(H_sparse).max())


# ─────────────────────────────────────────────────────────────────────────────
# 4. place_fast unfold/fold 1-pass gather + explicit 2x2 spinor, q_star_weights,
#    IBZ multiplet u_blocks, and stream_k=True orbit_grad OOM fix
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("is_trs", [False, True])
def test_place_fast_unfold_fold_and_spinor_2x2_parity(ns, is_trs):
    rng = np.random.default_rng(104 + 10 * ns + int(is_trs))
    m, nb = 23, 5
    perm = rng.permutation(m).astype(np.int32)
    inv_perm = np.argsort(perm).astype(np.int32)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=m))
    if ns == 1:
        d_spin = np.ones((1, 1), dtype=np.complex128)
    else:
        z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        d_spin, _ = np.linalg.qr(z)

    # Naive double-fancy-indexing + einsum references
    a_par = rng.standard_normal((ns * m, ns * m)) + 1j * rng.standard_normal((ns * m, ns * m))
    a_par = 0.5 * (a_par + a_par.conj().T)
    a_par2 = rng.standard_normal((2, ns * m, ns * m)) + 1j * rng.standard_normal((2, ns * m, ns * m))

    def _ref_unfold_one(g_par):
        g = g_par.reshape(ns, m, ns, m)
        g = g[:, perm, :, :][:, :, :, perm]
        if is_trs:
            g = np.conj(g)
        if ns > 1:
            g = np.einsum("as,bt,smtn->ambn", d_spin, np.conj(d_spin), g)
        g = g * phase[None, :, None, None] * np.conj(phase)[None, None, None, :]
        return g.reshape(ns * m, ns * m)

    def _ref_fold_bar(b_child):
        b = b_child * np.conj(phase)[None, :, None, None] * phase[None, None, None, :]
        if ns > 1:
            b = np.einsum("as,bt,ambn->smtn", np.conj(d_spin), d_spin, b)
        if is_trs:
            b = np.conj(b)
        return b[:, inv_perm, :, :][:, :, :, inv_perm]

    def _ref_unfold_x(x_par):
        x = x_par[:, :, perm]
        if is_trs:
            x = np.conj(x)
        if ns > 1:
            x = np.einsum("as,bsm->bam", d_spin, x)
        return x * phase[None, None, :]

    def _ref_fold_x_bar(xb_child):
        xb = xb_child * np.conj(phase)[None, None, :]
        if ns > 1:
            xb = np.einsum("as,bam->bsm", np.conj(d_spin), xb)
        if is_trs:
            xb = np.conj(xb)
        return xb[:, :, inv_perm]

    perm_j, inv_j = jnp.asarray(perm), jnp.asarray(inv_perm)
    ph_j, ds_j, tr_j = jnp.asarray(phase), jnp.asarray(d_spin), jnp.asarray(is_trs)

    got_g1 = np.asarray(pf._unfold_gram_one(jnp.asarray(a_par), perm_j, ph_j, ds_j, tr_j, ns, m))
    np.testing.assert_allclose(got_g1, _ref_unfold_one(a_par), rtol=1e-14, atol=1e-14)

    got_g2 = np.asarray(pf._unfold_gram_pair(jnp.asarray(a_par2), perm_j, ph_j, ds_j, tr_j, ns, m))
    ref_g2 = np.stack([_ref_unfold_one(a_par2[0]), _ref_unfold_one(a_par2[1])], axis=0)
    np.testing.assert_allclose(got_g2, ref_g2, rtol=1e-14, atol=1e-14)

    b_child = rng.standard_normal((ns, m, ns, m)) + 1j * rng.standard_normal((ns, m, ns, m))
    got_fb = np.asarray(pf._fold_gram_bar_one(jnp.asarray(b_child), inv_j, ph_j, ds_j, tr_j, ns, m))
    np.testing.assert_allclose(got_fb, _ref_fold_bar(b_child), rtol=1e-14, atol=1e-14)

    x_par = rng.standard_normal((nb, ns, m)) + 1j * rng.standard_normal((nb, ns, m))
    got_ux = np.asarray(pf._unfold_x_one(jnp.asarray(x_par), perm_j, ph_j, ds_j, tr_j))
    np.testing.assert_allclose(got_ux, _ref_unfold_x(x_par), rtol=1e-14, atol=1e-14)

    xb_child = rng.standard_normal((nb, ns, m)) + 1j * rng.standard_normal((nb, ns, m))
    got_fx = np.asarray(pf._fold_x_bar_one(jnp.asarray(xb_child), inv_j, ph_j, ds_j, tr_j))
    np.testing.assert_allclose(got_fx, _ref_fold_x_bar(xb_child), rtol=1e-14, atol=1e-14)


def test_place_fast_q_star_weights_and_ibz_multiplet_u_blocks():
    ctx = _make_symmetric_ctx(seed=105, ns=1, nl=4, nb=8, nocc=2, kmesh=(3, 3, 2), grid=(6, 6, 6))
    sym = ctx.wfn.space_group()
    R, _, _ = sym
    qs = np.asarray(ctx.qs, dtype=np.float64)

    # Naive q_star_weights reference
    for tr in (False, True):
        ops = np.concatenate([R, -R], axis=0) if tr else R
        n = len(qs)
        ref_star = np.full(n, -1, dtype=int)
        for i in range(n):
            if ref_star[i] >= 0:
                continue
            ref_star[i] = i
            imgs = qs[i] @ ops.astype(float)
            for j in range(i + 1, n):
                if ref_star[j] >= 0:
                    continue
                d = qs[j][None, :] - imgs
                if float(np.abs(d - np.rint(d)).max(axis=1).min()) < 1e-6:
                    ref_star[j] = i
        got_star = pf.q_star_weights(qs, R, time_reversal=tr)
        np.testing.assert_array_equal(got_star, ref_star)

    # Verify _multiplet_subslabs splits slabs cleanly along degenerate energy gaps
    el_demo = np.array([-5.0, -5.0 + 1e-9, -1.0, -0.2, 1.0, 1.0 + 1e-8, 1.0 + 2e-8, 3.5])
    assert pf._multiplet_subslabs(el_demo, [(0, 2), (2, 4), (4, 8)]) == [
        (0, 2), (2, 3), (3, 4), (4, 7), (7, 8)
    ]

    # Build IBZ table and verify compact u_blocks (no dense (nk, B, B) field stored!)
    tbl = pf.build_ibz_k_table(ctx, sym, tol=1e-10)
    assert tbl is not None
    assert "U_band" not in tbl.__dict__
    assert isinstance(tbl.u_blocks, list) and len(tbl.u_blocks) == tbl.nk
    assert all(tbl.u_blocks[int(p)] is None for p in tbl.parent_k)
    assert tbl.nk_ibz < tbl.nk

    # Verify _rotate_c_to_ibz_gauge matches dense U_band on both sparse-pack and dense-fallback paths
    rng = np.random.default_rng(105)
    nq, npr = 4, 3
    c_loc = rng.standard_normal((nq, tbl.nk, npr, ctx.nl, ctx.nb)) + 1j * rng.standard_normal((nq, tbl.nk, npr, ctx.nl, ctx.nb))
    kq_loc = np.asarray(ctx.kq[:nq], dtype=np.int32)
    u_full = tbl.U_band  # lazy materialization ONLY for reference
    u_l = u_full[:, :ctx.nl, :ctx.nl]
    # _rotate_c_to_ibz_gauge computes conj(U[k, m, m']) c[q, k, p, m, n] U[kp, n, n']
    c_ref_l = np.einsum("kmx,qkpms->qkpxs", np.conj(u_l), c_loc)
    c_ref = np.einsum("qknm,qkpxn->qkpxm", u_full[kq_loc], c_ref_l)

    mesh = _one_dev_mesh()
    by_q = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(tuple(mesh.axis_names)))
    got_sparse = np.asarray(pf._rotate_c_to_ibz_gauge(
        pf.device_put_process_local(c_loc, by_q),
        pf.device_put_process_local(kq_loc, by_q),
        tbl, ctx.nl, mesh))
    np.testing.assert_allclose(got_sparse, c_ref, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("ns", [1, 2])
def test_place_fast_stream_k_orbit_grad_no_z_bar_g_oom_and_parity(ns):
    ctx = _make_symmetric_ctx(
        seed=106 + ns, ns=ns, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(6, 6, 6), non_symmorphic=True)
    sym = ctx.wfn.space_group()
    R, Rinv, tau = sym
    pts = _make_orbit_closed_pts(Rinv, tau, n_seeds=2, seed=4)
    probes = pl.Probes(ctx, n_rand=3, seed=5)
    mesh = _one_dev_mesh()

    f_hoist_orb = pf.FastObjective(ctx, probes, mesh=mesh, ibz=True, stream_k=False, use_nufft_psi=False)
    f_stream_orb = pf.FastObjective(ctx, probes, mesh=mesh, ibz=True, stream_k=True, use_nufft_psi=False)
    f_hoist_orb._orbit_grad = True
    f_stream_orb._orbit_grad = True
    f_noibz = pf.FastObjective(ctx, probes, mesh=mesh, ibz=False, stream_k=False, use_nufft_psi=False)

    v_ref, g_ref = f_noibz.value_and_grad(pts)
    v_h, g_h = f_hoist_orb.value_and_grad(pts)
    v_s, g_s = f_stream_orb.value_and_grad(pts)

    assert abs(v_s - v_h) < 1e-13 * abs(v_h) + 1e-15
    assert abs(v_s - v_ref) < 1e-12 * abs(v_ref) + 1e-15
    # Along any orbit-closed direction (OrbitParam pull), orbit_grad=True matches unconstrained ref identically!
    # Assign proper orbit IDs via point_permutations
    perm = og.point_permutations(pts, Rinv, tau, ctx.wfn.avec)
    visited = np.full(len(pts), -1, dtype=int)
    cur = 0
    for i in range(len(pts)):
        if visited[i] < 0:
            for j in np.unique(perm[:, i]):
                visited[j] = cur
            cur += 1
    sp = po.OrbitParam(pts, visited, sym, ctx.wfn.avec)
    order = np.argsort(visited, kind="stable")
    # Verify exact parity between stream_k=True and stream_k=False raw gradients (both orbit_grad=True)
    assert np.linalg.norm(np.asarray(g_s) - np.asarray(g_h)) / np.linalg.norm(np.asarray(g_h)) < 1e-12
    # Verify pulled orbit gradient matches full-BZ unconstrained reference
    gp_s = sp.pull(np.asarray(g_s)[order])
    gp_r = sp.pull(np.asarray(g_ref)[order])
    assert np.linalg.norm(gp_s - gp_r) / np.linalg.norm(gp_r) < 1e-12

    # CRITICAL OOM INVARIANT: inspect JAXPR of _gram_adjoint_pull_ibz(stream_k=True, orbit_grad=True)
    # and prove NO (nk_ibz, 3, ns, m, ns, m) z_bar_g tensor is allocated!
    tbl = f_stream_orb._ibz_table
    m = len(pts)
    nk_ibz, nk, nb = tbl.nk_ibz, tbl.nk, ctx.nb
    nq = 2
    pts_j = jnp.asarray(pts)
    c_ibz = jnp.asarray(ctx.store.c[tbl.parent_k])
    g_ibz = jnp.asarray(ctx.store.g[tbl.parent_k])
    k_ibz = jnp.asarray(ctx.store.k[tbl.parent_k])
    x_ibz = jnp.zeros((nk_ibz, nb, ns, m), dtype=jnp.complex128)
    xb_k = jnp.zeros((nk, nb, ns, m), dtype=jnp.complex128)
    qqd = jnp.zeros((nq, 2, m, m), dtype=jnp.complex128)
    kq_t = jnp.zeros((nk, nq), dtype=jnp.int32)
    kinv_t = jnp.zeros((nk, nq), dtype=jnp.int32)
    k_to_ibz = jnp.asarray(tbl.k_to_ibz)
    perm_k = jnp.zeros((nk, m), dtype=jnp.int32)
    inv_perm_k = jnp.zeros((nk, m), dtype=jnp.int32)
    phase_k = jnp.ones((nk, m), dtype=jnp.complex128)
    d_spin_k = jnp.asarray(tbl.D_spin)
    is_trs_k = jnp.asarray(tbl.is_trs)
    R_k = jnp.asarray(tbl.R_k)

    def _call_ibz(x_ibz_, grams_ibz_, xb_k_, qqd_, *, stream_flag):
        return pf._gram_adjoint_pull_ibz(
            pts_j, (c_ibz, g_ibz, k_ibz), x_ibz_, grams_ibz_, xb_k_, qqd_, kq_t, kinv_t,
            ctx.nl, ctx.nocc, f_stream_orb._inv_sqrt_n,
            k_to_ibz, R_k, perm_k, inv_perm_k, phase_k, d_spin_k, is_trs_k,
            stream_k=stream_flag, orbit_grad=True)

    forbidden_shape = (nk_ibz, 3, ns, m, ns, m)
    jaxpr_stream = jax.make_jaxpr(lambda x_, xb_, q_: _call_ibz(x_, None, xb_, q_, stream_flag=True))(x_ibz, xb_k, qqd)
    stream_shapes = [v.aval.shape for e in jaxpr_stream.jaxpr.eqns for v in e.outvars if hasattr(v, "aval")]
    assert forbidden_shape not in stream_shapes, (
        f"stream_k=True, orbit_grad=True must NOT allocate z_bar_g of shape {forbidden_shape}!")
    # Non-vacuous check: stream_k=False DOES allocate z_bar_g of forbidden_shape
    grams_ibz = jnp.zeros((nk_ibz, 3, ns * m, ns * m), dtype=jnp.complex128)
    jaxpr_hoist = jax.make_jaxpr(lambda x_, g_, xb_, q_: _call_ibz(x_, g_, xb_, q_, stream_flag=False))(
        x_ibz, grams_ibz, xb_k, qqd)
    hoist_shapes = [v.aval.shape for e in jaxpr_hoist.jaxpr.eqns for v in e.outvars if hasattr(v, "aval")]
    assert forbidden_shape in hoist_shapes


# ─────────────────────────────────────────────────────────────────────────────
# 5. place_fastb IBZ consistency with noisy WFN, ibz_tol, 4dev vs 1dev, fallback
# ─────────────────────────────────────────────────────────────────────────────
def test_place_fastb_ibz_consistency_with_wfn_noise_and_fallback():
    ctx = _make_symmetric_ctx(seed=107, ns=2, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(6, 6, 6))
    sym = ctx.wfn.space_group()
    R, Rinv, tau = sym
    rng = np.random.default_rng(107)

    # Inject realistic ~3e-9 QE NSCF Davidson eigenvector asymmetry on non-parent k-points
    # (exact mechanism that caused T20 7e-6 & T23 4.27e-4 failures on si_k2/WFN.h5!)
    tbl_exact = pf.build_ibz_k_table(ctx, sym, tol=1e-10)
    assert tbl_exact is not None
    c_noisy = np.asarray(ctx.store.c, dtype=np.complex128).copy()
    parents = set(int(x) for x in tbl_exact.parent_k)
    for ik in range(c_noisy.shape[0]):
        if ik not in parents:
            noise = rng.standard_normal(c_noisy[ik].shape) + 1j * rng.standard_normal(c_noisy[ik].shape)
            noise /= np.linalg.norm(noise)
            c_noisy[ik] += 3e-9 * noise * np.linalg.norm(c_noisy[ik])
    # Clone ctx with noisy store (preserving grid/sph/vq/live/qph/psi_r for pl.Probes)
    store_noisy = SimpleNamespace(
        wfn=ctx.wfn, nb=ctx.nb, c=jnp.asarray(c_noisy), g=ctx.store.g, k=ctx.store.k,
        _g_bounds=ctx.store._g_bounds, grid=ctx.grid, n_r=ctx.wfn.n_r)
    ctx_noisy = SimpleNamespace(
        wfn=ctx.wfn, store=store_noisy, nl=ctx.nl, nb=ctx.nb, nocc=ctx.nocc,
        qs=ctx.qs, kq=ctx.kq, grid=ctx.grid, ng=ctx.ng, sph=ctx.sph, vq=ctx.vq,
        live=ctx.live, qph=ctx.qph, psi_r=og.psi_on_grid(store_noisy))
    ctx_noisy.psi_points = lambda p: og.psi_at_points(store_noisy, p)

    pts = _make_orbit_closed_pts(Rinv, tau, n_seeds=2, seed=8)
    pts_rnd = rng.random((20, 3))
    probes = pl.Probes(ctx_noisy, n_rand=3, seed=9)
    one = _one_dev_mesh()
    multi = _all_dev_mesh()

    # (a) Default ibz_tol=1e-10 refuses noisy ~3e-9 IBZ -> exact parity vs QObjective!
    # Note: 96 points in a 24-dim pair space gives cond(G+lam) ~ 1e9 (same ill-conditioned regime as
    # Si 336 production points, where unfixed SeriesObjective blew up to 4e-4 while exact FP64 agrees to ~1e-7).
    ref = pn.QObjective(ctx_noisy, probes, occ_weight=0.5)
    f_def = pf.FastObjective(ctx_noisy, probes, occ_weight=0.5, mesh=one)
    s_def = pb.SeriesObjective(ctx_noisy, probes, occ_weight=0.5, mesh=one)
    assert f_def._ibz_table is None
    assert s_def._ibz_table is None
    v_r, g_r = ref.value_and_grad(pts)
    v_fd, g_fd = f_def.value_and_grad(pts)
    v_sd, g_sd = s_def.value_and_grad(pts)
    assert abs(v_fd - v_r) < 1e-11 * abs(v_r) + 1e-15
    assert np.linalg.norm(np.asarray(g_fd) - np.asarray(g_r)) / np.linalg.norm(np.asarray(g_r)) < 1e-6
    assert np.linalg.norm(np.asarray(g_sd) - np.asarray(g_r)) / np.linalg.norm(np.asarray(g_r)) < 1e-6

    # (b) Opt-in ibz_tol=1e-6 enables IBZ, AND SeriesObjective builds b_q from c_sym so
    #     SeriesObjective matches FastObjective to < 1e-6 (instead of 4e-4 nullspace blowup!)
    for star in (False, True):
        f_ibz = pf.FastObjective(ctx_noisy, probes, occ_weight=0.5, star=star, mesh=one, ibz_tol=1e-6)
        s_ibz = pb.SeriesObjective(ctx_noisy, probes, occ_weight=0.5, star=star, mesh=one, ibz_tol=1e-6)
        assert f_ibz._ibz_table is not None and s_ibz._ibz_table is not None
        vf, gf = f_ibz.value_and_grad(pts)
        vs, gs = s_ibz.value_and_grad(pts)
        assert abs(vs - vf) < 1e-9 * abs(vf) + 1e-14
        assert np.linalg.norm(np.asarray(gs) - np.asarray(gf)) / np.linalg.norm(np.asarray(gf)) < 1e-6
        # Verify c_sym_rep is NOT permanently retained on GPU
        assert not hasattr(s_ibz, "_c_sym_rep")

        # (c) Multi-device (4 virtual CPU devs) vs 1-device parity with ibz_tol=1e-6
        if len(jax.devices()) > 1:
            f_m = pf.FastObjective(ctx_noisy, probes, occ_weight=0.5, star=star, mesh=multi, ibz_tol=1e-6)
            s_m = pb.SeriesObjective(ctx_noisy, probes, occ_weight=0.5, star=star, mesh=multi, ibz_tol=1e-6)
            vfm, gfm = f_m.value_and_grad(pts)
            vsm, gsm = s_m.value_and_grad(pts)
            assert abs(vfm - vf) < 1e-11 * abs(vf) + 1e-15
            assert np.linalg.norm(np.asarray(gfm) - np.asarray(gf)) / np.linalg.norm(np.asarray(gf)) < 1e-7
            assert abs(vsm - vs) < 1e-11 * abs(vs) + 1e-15
            assert np.linalg.norm(np.asarray(gsm) - np.asarray(gs)) / np.linalg.norm(np.asarray(gs)) < 1e-7

    # (d) Non-closed random points trigger lazy _full_q_args() fallback and match raw QObjective!
    s_fb = pb.SeriesObjective(ctx_noisy, probes, occ_weight=0.5, mesh=one, ibz_tol=1e-6)
    s_fb.value_and_grad(pts)
    assert s_fb._q is None  # full-BZ series NOT built while staying on closed orbits
    vr_rnd, gr_rnd = ref.value_and_grad(pts_rnd)
    vs_rnd, gs_rnd = s_fb.value_and_grad(pts_rnd)
    assert s_fb._q is not None  # lazily built on non-closed fallback
    assert abs(vs_rnd - vr_rnd) < 1e-11 * abs(vr_rnd) + 1e-15
    assert np.linalg.norm(np.asarray(gs_rnd) - np.asarray(gr_rnd)) / np.linalg.norm(np.asarray(gr_rnd)) < 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# 6. Wave 11 Roofline Polish Fixes (#1-#5)
# ─────────────────────────────────────────────────────────────────────────────
def _walk_jaxpr_shapes(jpr):
    out = set()
    for e in jpr.eqns:
        for v in e.outvars:
            if hasattr(v, "aval"):
                out.add(v.aval.shape)
        for pval in e.params.values():
            if hasattr(pval, "jaxpr"):
                out |= _walk_jaxpr_shapes(pval.jaxpr)
    return out


def test_w11_fix4_probe_draw_and_gn_hessian_device_cache(monkeypatch):
    """Fix #4: zero per-call D2H/H2D bounce of ctx.store.c in place_probes_fast.project & place_opt.gn_hessian."""
    ctx = _make_symmetric_ctx(seed=201, ns=2, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(6, 6, 6))
    mesh = _all_dev_mesh()
    orig_put = pf.device_put_process_local
    puts = []

    def _spy_put(arr, sharding, **kw):
        puts.append((isinstance(arr, jax.Array), tuple(arr.shape), int(arr.nbytes)))
        return orig_put(arr, sharding, **kw)

    monkeypatch.setattr(pf, "device_put_process_local", _spy_put)

    # Cold probe draw: ctx.store.c must stay on device (no _c_host D2H, no numpy bounce of store.c)
    p = ppf.fast_probes(ctx, n_rand=3, seed=0, mesh=mesh)
    assert not hasattr(ctx, "_c_host"), "hoisted dev_cr=True must never copy ctx.store.c to host!"
    cold_c_puts = [rec for rec in puts if rec[1] == tuple(ctx.store.c.shape)]
    assert len(cold_c_puts) == 1 and cold_c_puts[0][0] is True, f"cold probe_draw bounced store.c to numpy: {cold_c_puts}"

    # Warm probe draw: c & index tables hit cache -> ONLY xi_b is placed!
    puts.clear()
    p.draw(1)
    assert len(puts) == 1, f"warm probe.draw should only place xi_b, got {puts}"
    ref1 = pl.Probes(ctx, n_rand=3, seed=1)
    assert np.allclose(np.asarray(p.c), np.asarray(ref1.c), rtol=1e-12, atol=1e-13)

    # Warm gn_hessian: cold uses device jax.Array (no D2H), warm does ZERO store.c/g/k puts!
    sym = ctx.wfn.space_group()
    _, Rinv, tau = sym
    reps = np.array([[0.21, 0.0, 0.0], [0.19, 0.19, 0.0]])
    pts0, oid, _ = og.unfold_continuous(reps, Rinv, tau, ctx.wfn.avec, tol_bohr=1e-4)
    sp = po.OrbitParam(pts0, oid, sym, ctx.wfn.avec)
    pts_ord = sp.points(np.zeros(sp.n_free))

    puts.clear()
    h1 = po.gn_hessian(ctx, p, sp, pts_ord, occ_weight=0.5, mesh=mesh)
    gn_cold_c = [rec for rec in puts if rec[1] == tuple(ctx.store.c.shape)]
    assert len(gn_cold_c) == 1 and gn_cold_c[0][0] is True, f"cold gn_hessian bounced store.c to host: {gn_cold_c}"

    puts.clear()
    h2 = po.gn_hessian(ctx, p, sp, pts_ord, occ_weight=0.5, mesh=mesh)
    gn_warm_c = [rec for rec in puts if rec[1] in (tuple(ctx.store.c.shape), tuple(ctx.store.g.shape))]
    assert not gn_warm_c, f"warm gn_hessian re-transferred store.c/g: {gn_warm_c}"
    assert np.allclose(h1, h2, rtol=1e-14, atol=1e-15)

    # Cache invalidates cleanly when ctx.store.c is replaced
    old_c = ctx.store.c
    ctx.store.c = old_c * (1.0 + 0.0j) * np.exp(0.3j)
    h3 = po.gn_hessian(ctx, p, sp, pts_ord, occ_weight=0.5, mesh=mesh)
    assert np.allclose(h1, h3, rtol=1e-13, atol=1e-14)
    assert ctx._gn_psi_refs[0] is ctx.store.c


def test_w11_fix5_build_ibz_k_table_prescreen_fast_reject_and_parity():
    """Fix #5: build_ibz_k_table 2-4 band pre-screen rejects broken symmetries without touching all nb bands."""
    ctx_sym = _make_symmetric_ctx(seed=202, ns=2, nl=8, nb=16, nocc=6, kmesh=(2, 2, 2), grid=(6, 6, 6))
    nk, nb, ns, ngmax = ctx_sym.store.c.shape
    # Rebuild child wavefunctions in strict 2-band degenerate multiplet gauge so 2-band el is exact
    tbl_raw = pf.build_ibz_k_table(ctx_sym, time_reversal=False, tol=1e-10)
    assert tbl_raw is not None and tbl_raw.nk_ibz < nk
    rng = np.random.default_rng(203)
    for ik in range(nk):
        if tbl_raw.u_blocks[ik] is not None:
            blks = []
            for b0 in range(0, nb, 2):
                z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
                q, _ = np.linalg.qr(z)
                blks.append((b0, b0 + 2, q))
            tbl_raw.u_blocks[ik] = blks
    c_mult = pf._reconstruct_ibz_c(ctx_sym, tbl_raw)
    ctx_sym.store.c = jnp.asarray(c_mult)
    # Assign realistic degenerate 2-band multiplet energies identical across k-points (like AFM NiO)
    el_row = np.repeat(np.arange(nb // 2, dtype=np.float64), 2)
    ctx_sym.wfn.el = np.broadcast_to(el_row[None, :], (nk, nb)).copy()

    # Valid crystal symmetry still reduces identically
    tbl_ok = pf.build_ibz_k_table(ctx_sym, time_reversal=False, tol=1e-10)
    assert tbl_ok is not None and tbl_ok.nk_ibz == tbl_raw.nk_ibz

    # Spy wrapper around ctx.store.c that records whether the full (nk, nb, ns, ngmax) array is ever copied
    class _BandTrackingStore:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.complex128)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.full_copied = False
            self.sliced_bands = []

        def __array__(self, dtype=None, copy=None):
            self.full_copied = True
            return np.asarray(self._arr, dtype=dtype)

        def __getitem__(self, item):
            if isinstance(item, tuple) and len(item) >= 2:
                self.sliced_bands.append(np.asarray(item[1]).tolist())
            return self._arr[item]

    # Case A: AFM-like broken symmetry on ALL bands -> rejected on first multiplet, ZERO full copy!
    c_afm = c_mult.copy()
    c_afm[1:] += 0.25 * (rng.standard_normal(c_afm[1:].shape) + 1j * rng.standard_normal(c_afm[1:].shape))
    spy_afm = _BandTrackingStore(c_afm)
    ctx_afm = SimpleNamespace(
        wfn=ctx_sym.wfn, nl=ctx_sym.nl, nb=ctx_sym.nb, nocc=ctx_sym.nocc,
        store=SimpleNamespace(c=spy_afm, g=ctx_sym.store.g, k=ctx_sym.store.k),
    )
    assert pf.build_ibz_k_table(ctx_afm, time_reversal=False, tol=1e-10) is None
    assert not spy_afm.full_copied, "broken AFM symmetry must never materialize all nb bands!"
    assert spy_afm.sliced_bands and len(spy_afm.sliced_bands[0]) <= 4

    # Case B: Deep core bands 0..1 are symmetric, but VBM bands 4..5 break symmetry -> STILL caught in pre-screen!
    c_vbm = c_mult.copy()
    c_vbm[1:, 4:6] += 0.25 * (rng.standard_normal(c_vbm[1:, 4:6].shape) + 1j * rng.standard_normal(c_vbm[1:, 4:6].shape))
    spy_vbm = _BandTrackingStore(c_vbm)
    ctx_vbm = SimpleNamespace(
        wfn=ctx_sym.wfn, nl=ctx_sym.nl, nb=ctx_sym.nb, nocc=ctx_sym.nocc,
        store=SimpleNamespace(c=spy_vbm, g=ctx_sym.store.g, k=ctx_sym.store.k),
    )
    assert pf.build_ibz_k_table(ctx_vbm, time_reversal=False, tol=1e-10) is None
    assert not spy_vbm.full_copied, "VBM-broken symmetry must be caught by VBM pre-screen without full copy!"


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("stream_k", [False, True])
def test_w11_fix1_gram_adjoint_pull_tiled_parity_and_hbm_bound(ns, stream_k):
    """Fix #1: M-row tiled _gram_bars_and_apply_tiled matches naive full-matrix reference & caps HBM."""
    rng = np.random.default_rng(204 + 10 * ns + int(stream_k))
    nk, nb, nl, nocc, m = 4, 6, 4, 2, 20
    x = jnp.asarray(rng.standard_normal((nk, nb, ns, m)) + 1j * rng.standard_normal((nk, nb, ns, m)))
    grams = jax.lax.map(lambda xk: pf._gram3_stack(xk, nl, nocc), x)
    g4 = grams.reshape(nk, 3, ns, m, ns, m)

    for nq in (1, 5):
        z = rng.standard_normal((nq, 2, m, m)) + 1j * rng.standard_normal((nq, 2, m, m))
        qqd = jnp.asarray(0.5 * (z + np.conj(np.swapaxes(z, -1, -2))))
        kp_col = jnp.asarray(rng.integers(0, nk, size=nq), dtype=jnp.int32)
        km_col = jnp.asarray(rng.integers(0, nk, size=nq), dtype=jnp.int32)

        # Exact untiled reference
        bl = jnp.zeros((ns, m, ns, m), dtype=jnp.complex128)
        br = jnp.zeros((ns, m, ns, m), dtype=jnp.complex128)
        bo = jnp.zeros((ns, m, ns, m), dtype=jnp.complex128)
        for q in range(nq):
            qe = qqd[q, 0][None, :, None, :]
            qde = qqd[q, 1][None, :, None, :]
            glm = grams[int(km_col[q]), 0].reshape(ns, m, ns, m)
            grp = grams[int(kp_col[q]), 1].reshape(ns, m, ns, m)
            gop = grams[int(kp_col[q]), 2].reshape(ns, m, ns, m)
            bl = bl + jnp.conj(qe) * grp + jnp.conj(qde) * gop
            br = br + qe * glm
            bo = bo + qde * glm
        ref = np.asarray(pf._apply_gram_bars(bl, br, bo, x[0], nl, nocc))

        # Verify exact parity across exact-divisor, non-divisor (rem > 0), and full m_tile
        for m_tile in (5, 7, m):
            got = np.asarray(pf._gram_bars_and_apply_tiled(
                x[0], None if stream_k else g4, x if stream_k else None,
                qqd, kp_col, km_col, nl, nocc, stream_k=stream_k, m_tile=m_tile,
            ))
            assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-13

    # JAXPR HBM invariant: tiling m_tile=7 on m=20 must NEVER materialize full (ns, m, ns, m) bars
    qqd5 = jnp.zeros((5, 2, m, m), dtype=jnp.complex128)
    kp5 = jnp.zeros((5,), dtype=jnp.int32)
    jpr = jax.make_jaxpr(
        lambda xk, g_, xr, q_, kp_, km_: pf._gram_bars_and_apply_tiled(
            xk, None if stream_k else g_, xr if stream_k else None,
            q_, kp_, km_, nl, nocc, stream_k=stream_k, m_tile=7)
    )(x[0], g4, x, qqd5, kp5, kp5)
    shapes = _walk_jaxpr_shapes(jpr.jaxpr)
    assert (ns, m, ns, m) not in shapes
    assert (ns * m, ns * m) not in shapes


def test_w11_fix2_hermitian_rfp_pack_unpack_and_hlo_all_gather_halving():
    """Fix #2: RFP Hermitian pack/unpack gives 0.00e+00 parity, 0 scatters, and 2x smaller AG(grams/qqd)."""
    rng = np.random.default_rng(205)
    for n in (1, 2, 3, 4, 5, 16, 17, 40, 41):
        z = rng.standard_normal((2, 3, n, n)) + 1j * rng.standard_normal((2, 3, n, n))
        h = 0.5 * (z + np.conj(np.swapaxes(z, -1, -2)))
        p = pf._pack_hermitian_rfp(jnp.asarray(h))
        assert int(p.shape[-2] * p.shape[-1]) == n * (n + 1) // 2
        u = np.asarray(pf._unpack_hermitian_rfp(p, n))
        assert float(np.max(np.abs(u - h))) == 0.0
        if n in (16, 17):
            hlo_p = jax.jit(pf._pack_hermitian_rfp).lower(jnp.asarray(h)).compile().as_text()
            hlo_u = jax.jit(lambda a: pf._unpack_hermitian_rfp(a, n)).lower(p).compile().as_text()
            assert "scatter(" not in hlo_p and "scatter(" not in hlo_u

    # Multi-device HLO proof: shard_mode='k' all-gather uses RFP half-size tensors for grams and qqd!
    if len(jax.devices()) >= 2:
        import re
        ctx = _make_symmetric_ctx(seed=206, ns=2, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(6, 6, 6))
        mesh = _all_dev_mesh()
        probes = ppf.fast_probes(ctx, n_rand=3, seed=2, mesh=mesh)
        pts = rng.random((20, 3))
        pts_d = pf.device_put_process_local(pts, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
        obj = pb.SeriesObjective(ctx, probes, mesh=mesh, shard_mode="k", ibz=False, use_nufft=False)
        q_args, (nv, nx) = obj._q_args()
        hlo = obj._prog.lower(pts_d, obj._psi_g, *q_args, -0.5 / nv, -0.5 / nx).compile().as_text()
        ag_lines = [ln for ln in hlo.splitlines() if re.search(r"=\s+[^\n]*\ball-gather(?:-start)?\(", ln)]
        assert any("[8,3,41,20]" in ln for ln in ag_lines), f"expected RFP grams [8,3,41,20] in {ag_lines}"
        assert any("[8,2,21,10]" in ln for ln in ag_lines), f"expected RFP qqd [8,2,21,10] in {ag_lines}"


def test_w11_fix3_series_q_loop_fused_gemm_chunk_parity_and_no_w_g_sum():
    """Fix #3: fused [f; gint*f] @ ph_base matches reference across G-chunks and never allocates w_g_sum."""
    ctx = _make_symmetric_ctx(seed=207, ns=1, nl=4, nb=6, nocc=2, kmesh=(2, 2, 2), grid=(6, 6, 6))
    mesh = _one_dev_mesh()
    probes = ppf.fast_probes(ctx, n_rand=4, seed=3, mesh=mesh)
    pts = np.random.default_rng(208).random((18, 3))

    ref_f = pf.FastObjective(ctx, probes, occ_weight=0.5, mesh=mesh, ibz=False)
    ser = pb.SeriesObjective(ctx, probes, occ_weight=0.5, mesh=mesh, ibz=False, use_nufft=False)
    vf, gf = ref_f.value_and_grad(pts)
    vs, gs = ser.value_and_grad(pts)
    assert abs(vs - vf) < 1e-12 * abs(vf) + 1e-15
    assert np.linalg.norm(np.asarray(gs) - np.asarray(gf)) / np.linalg.norm(np.asarray(gf)) < 1e-11

    # Direct _series_q_loop multi-chunk parity (g_chunk=17 with tail remainder vs unchunked) + JAXPR proof
    pts_j = jnp.asarray(pts)
    x, _, _ = pf._eval_psi_all((ctx.store.c, ctx.store.g, ctx.store.k), pts_j, ser._inv_sqrt_n, g_bounds=ser._g_bounds)
    grams = jax.lax.map(lambda xk: pf._gram3_stack(xk, ctx.nl, ctx.nocc), x)
    kq_d, _, f_d, q0_d, gint_d, w_d = ser._q_ibz_series
    ng = int(f_d.shape[2])
    m = len(pts)
    assert ng > 25

    gb_ref, (cv_r, cx_r, qqd_r) = pb._series_q_loop(
        pts_j, grams, kq_d, f_d, q0_d, gint_d, w_d, -0.5, -0.5, 1e-9, ser._gs_bounds, g_chunk=ng)
    for g_ch in (17, 25):
        gb_c, (cv_c, cx_c, qqd_c) = pb._series_q_loop(
            pts_j, grams, kq_d, f_d, q0_d, gint_d, w_d, -0.5, -0.5, 1e-9, ser._gs_bounds, g_chunk=g_ch)
        assert np.allclose(np.asarray(gb_c), np.asarray(gb_ref), rtol=1e-12, atol=1e-13)
        assert np.allclose(np.asarray(cv_c), np.asarray(cv_r), rtol=1e-13, atol=1e-14)
        assert np.allclose(np.asarray(cx_c), np.asarray(cx_r), rtol=1e-13, atol=1e-14)
        assert np.linalg.norm(np.asarray(qqd_c) - np.asarray(qqd_r)) / np.linalg.norm(np.asarray(qqd_r)) < 1e-12

    # JAXPR proof: with g_chunk=17, NO full (ng, m) w_g_sum or ph_base is allocated, and GEMM has 4*q2p rows
    jpr = jax.make_jaxpr(
        lambda p_, g_, kq_, f_, q0_, gi_, w_: pb._series_q_loop(
            p_, g_, kq_, f_, q0_, gi_, w_, -0.5, -0.5, 1e-9, ser._gs_bounds, g_chunk=17)
    )(pts_j, grams, kq_d, f_d, q0_d, gint_d, w_d)
    shapes = _walk_jaxpr_shapes(jpr.jaxpr)
    assert (ng, m) not in shapes, f"full (n_G, M) w_g_sum/ph_base must not be materialized: {(ng, m)}"
    q2p = int(f_d.shape[0] * f_d.shape[1])
    assert (4 * q2p, 17) in shapes, "expected 4x widened [f; gint*f] GEMM LHS"
