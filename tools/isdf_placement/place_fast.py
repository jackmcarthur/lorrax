"""place_fast: the Coulomb-weighted placement objective of place_lib as ONE compiled program on a device mesh
(speed campaign, lane K, 2026-12-03).  Same value and gradient as place_nio.QObjective and place_mem.StagedObjective
(check: t20_place_fast.py); conventions and notation of the place_lib module docstring.

What is computed (one call = one value and gradient), for points u_mu, mu < M:

  hoisted, per device, k by k (``lax.map``):
    X_k[n, s, mu]  = psi_nks(u_mu)                                           (``og._psi_points_one``)
    F_k[s mu, n]   = X_k flattened; A^W_k = F_k[:, W] F_k[:, W]^+ for W = L, R, occ, built from the Grams of
                     the disjoint band segments [0, e1), [e1, e2), [e2, B) (e1 <= e2 the sorted edges of L and
                     occ): B columns of GEMM instead of L + B + N_occ                      (``_gram3``)
  per q of this device's shard (``lax.scan``), q weight w_q (1, or the star multiplicity):
    G_q   = sum_k pair(A^L_k, A^R_[k+q]),   G^D_q = sum_k pair(A^L_k, A^occ_[k+q]),
            pair(a, b)[mu, nu] = sum_ss' conj(a[s mu, s' nu]) b[s mu, s' nu]
    T_qk[p, m, s, mu] = sum_n c_q[p, k, m, n] X_[k+q][n, s, mu]   one GEMM, split at N_occ so that the occupied
            part T^D is a by-product;  b_q[p, mu] = sum_k sum_ms conj(X_k[m, s, mu]) T_qk[p, m, s, mu], b^D alike
    a = (G + lam)^-1 b,  cap_v = tr b^+ a,  cap_x = 2 Re tr a^+ b^D - tr a^+ G^D a          (place_lib, J_v, J_x)
    analytic adjoint of the solve (place_mem, stage 3), S = w_v cap_v + w_x cap_x:
        dS = Re tr(Q^+ dG) + Re tr(Q_D^+ dG^D) + Re tr(Bb^+ db) + Re tr(Bd^+ db^D)          (``_solve_adjoint``)
    adjoint of b, with T kept from the forward pass (two GEMMs per (q, k) in all, forward and back):
        Xbar_k[m]     += sum_p conj(Bb[p, mu]) T[p, m, s, mu] + conj(Bd[p, mu]) T^D[p, m, s, mu]
        Xbar_[k+q][n] += sum_pm conj(c[p, m, n]) (Bb[p, mu] + [n occ] Bd[p, mu]) X_k[m, s, mu]
  per k (``lax.scan``), the adjoint of the Gram factors is built from the M x M matrices Q_q, Q^D_q of this
  device's q, used and dropped (nothing of size n_k (n_s M)^2 beyond the three Gram stacks is held):
        Abar^L_k = sum_q conj(Q_q) o A^R_[k+q] + conj(Q^D_q) o A^occ_[k+q],   Abar^R_k = sum_q Q_q o A^L_[k-q],
        Abar^occ_k = sum_q Q^D_q o A^L_[k-q]         (o: elementwise, Q broadcast over the spin blocks)
        Xbar_k += 2 Abar^W_k F_k[:, W]               (the Abar are Hermitian), again by band segment
        grad[mu] += Re sum_ns conj(Xbar_k[n, s, mu]) d psi_nks(u_mu) / d u_mu                (``_pull_psi_one``)

Convention of every adjoint ("bar") array here: dS = Re sum conj(bar) d(array).

Distribution: the q (or the star representatives) are sharded over ALL axes of the mesh (axis names taken from
the mesh, never a shape), one ``shard_map`` whose body is the scans above; each device evaluates the hoisted
stages itself (they are needed whole by every q) and returns its part of the sums, combined with ``lax.psum``.
The probe coefficients c are sharded along q (never replicated); psi(G) of the window is a replicated argument
(NiO: 0.55 GB per device; the production route for it is the ``io_callback`` of common/psi_G_store.py).
Host arrays are placed with ``lxkit.device_put_process_local`` and the replicated results are read from this
rank's own copy, so nothing here needs a fully addressable mesh; a launch at one rank per GPU under
``jax.distributed`` (place_fast_cli.py --ranks) gives the same value and gradient as one device (NiO 2112: 2e-10 / 6e-8)
but pays 46-77 s of communicator start-up; one process holding all devices is the recommended form.

Stars of q: for a point set closed under the space group, tr[Pi_q V_q] and tr V_q are equal for all q of a star
(``q_star_weights``; verified numerically by t20_place_fast.py), so ``star=True`` sums the representatives with
their multiplicities, on the probes of the representatives only: the same exact quantity, another estimator
(fewer probe vectors in total).  ``star=False`` (the default) is the full q set and reproduces the reference.
"""
from __future__ import annotations

import os
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec
try:
    from jax.experimental.layout import Layout as _Layout, with_layout_constraint as _with_layout_constraint
except ImportError:
    _Layout = None
    _with_layout_constraint = None

from lxkit import device_put_process_local      # jax.device_put without the hidden all-gather on a multi-rank mesh

import offgrid_lib as og
import place_lib as pl


def q_star_weights(qs, rot, time_reversal=False):
    """Stars of a q list under the point operations.

    Parameters
    ----------
    qs : (n_q, 3) fractional reciprocal coordinates.
    rot : (n_sym, 3, 3) integer rotations of ``Wfn.space_group()[0]`` (the image of q is ``q @ rot[s]``).
    time_reversal : also identify q with -q.  Only sound when time reversal (possibly with a rotation that is
        already in ``rot``) is a symmetry of the Hamiltonian: off by default, never assumed.

    Returns
    -------
    star : (n_q,) index of the first member of the star of every q.
    """
    qs = np.asarray(qs, float)
    star = -np.ones(len(qs), int)
    for i in range(len(qs)):
        if star[i] >= 0:
            continue
        img = qs[i] @ np.asarray(rot, float)
        if time_reversal:
            img = np.concatenate([img, -img])
        d = img[:, None, :] - qs[None, :, :]
        hit = np.abs(d - np.rint(d)).max(axis=2).min(axis=0) < 1e-6
        star[hit & (star < 0)] = i
    return star


def _flat(y):
    """(n, s, M) -> F (s M, n)."""
    return jnp.transpose(y, (1, 2, 0)).reshape(y.shape[1] * y.shape[2], y.shape[0])


def _gram_segments(f, nl, nocc):
    """Cumulative Grams ``(A^L, A^R, A^occ)`` of ``f (rows, B)`` from disjoint band segments [0, e1), [e1, e2), [e2, B)."""
    e1, e2 = min(nl, nocc), max(nl, nocc)
    gram = lambda a: a @ jnp.conj(a.T)
    s1 = gram(f[:, :e1])
    s2 = s1 + gram(f[:, e1:e2]) if e2 > e1 else s1
    s3 = s2 + gram(f[:, e2:]) if f.shape[1] > e2 else s2
    return (s1 if nl == e1 else s2), s3, (s1 if nocc == e1 else s2)


def _gram3(x_k, nl, nocc):
    """A^L, A^R, A^occ (each (n_s M, n_s M)) of one k from ``_gram_segments(_flat(x_k), nl, nocc)``."""
    return _gram_segments(_flat(x_k), nl, nocc)


def _gram3_stack(x_k, nl, nocc):
    """Stacked ``(3, n_s M, n_s M)`` array ``[A^L, A^R, A^occ]`` of one k (zero-copy packing for all_gather)."""
    return jnp.stack(_gram3(x_k, nl, nocc), axis=0)


def _grams_as_stack(grams):
    """Accept either packed ``(nk, 3, nsm, nsm)`` or tuple ``(gl, gr, go)`` and return ``(nk, 3, nsm, nsm)``."""
    return jnp.stack(grams, axis=1) if isinstance(grams, tuple) else grams


def _pair(a, b, ns, m):
    """pair(a, b)[mu, nu] = sum_ss' conj(a[s mu, s' nu]) b[s mu, s' nu] -> (M, M)."""
    return jnp.sum((jnp.conj(a) * b).reshape(ns, m, ns, m), axis=(0, 2))


def _pair_both(g_l, g_ro, ns, m):
    """Fused (pair(g_l, g_r), pair(g_l, g_o)) -> (2, M, M): reads g_l once against contiguous g_ro (2, nsm, nsm)."""
    cgl = jnp.conj(g_l.reshape(ns, m, ns, m))
    return jnp.sum(cgl[None] * g_ro.reshape(2, ns, m, ns, m), axis=(1, 3))


def _q_forward(x, grams, kq_row, c_q, nl, nocc, c_k_first=False):
    """G_q, G^D_q (M, M), b_q, b^D_q (P, M) and the kept T^D, T^vir (n_k, P, L, n_s, M) of one q.

    x : (n_k, B, n_s, M);  grams : (n_k, 3, n_s M, n_s M) or 3-tuple;  kq_row : (n_k,) index of [k+q];
    c_q : (n_k, P, L, B) if ``c_k_first`` else (P, n_k, L, B).
    """
    g_all = _grams_as_stack(grams)
    nk, nb, ns, m = x.shape
    c_seq = c_q if c_k_first else jnp.moveaxis(c_q, 1, 0)
    npr = c_seq.shape[1]

    def step(acc, a):
        ik, kp, c_k = a
        fr = x[kp].reshape(nb, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        t_occ = (c2[:, :nocc] @ fr[:nocc]).reshape(npr, nl, ns, m)
        xl = jnp.conj(x[ik, :nl])
        bd_k = jnp.einsum("msu,pmsu->pu", xl, t_occ)
        if nb > nocc:
            t_vir = (c2[:, nocc:] @ fr[nocc:]).reshape(npr, nl, ns, m)
            b_k = bd_k + jnp.einsum("msu,pmsu->pu", xl, t_vir)
        else:
            t_vir = None
            b_k = bd_k
        g2, b, bd = acc
        acc = (g2 + _pair_both(g_all[ik, 0], g_all[kp, 1:], ns, m), b + b_k, bd + bd_k)
        return acc, (t_occ, t_vir)

    z2, zb = jnp.zeros((2, m, m), x.dtype), jnp.zeros((npr, m), x.dtype)
    (g2, b, bd), (t_occ, t_vir) = lax.scan(step, (z2, zb, zb), (jnp.arange(nk), kq_row, c_seq))
    return g2[0], g2[1], b, bd, t_occ, t_vir


def _solve_adjoint(g, gd, b, bd, wv, wx, lam_rel):
    """cap_v, cap_x of one q and the adjoint matrices of S = wv cap_v + wx cap_x (place_mem, stage 3).

    g, gd : (M, M);  b, bd : (P, M).  a = (G + lam)^-1 b^T, lam = lam_rel tr G / M,
    cap_v = tr b^+ a, cap_x = 2 Re tr a^+ b^D - tr a^+ G^D a, z = (G + lam)^-1 (b^D - G^D a),
    Q = -wv a a^+ - wx (z a^+ + a z^+) + (lam_rel / M) tr[.] 1,  Q_D = -wx a a^+,  Bb = 2 (wv a + wx z),  Bd = 2 wx a.
    Returns cap_v, cap_x, Q (M, M), Q_D (M, M), Bb (P, M), Bd (P, M).
    """
    m = g.shape[0]
    idx = jnp.arange(m)
    g = 0.5 * (g + jnp.conj(g.T))
    gd = 0.5 * (gd + jnp.conj(gd.T))
    lam = lam_rel * jnp.real(jnp.trace(g)) / m
    chol = jnp.linalg.cholesky(g.at[idx, idx].add(lam))
    lower = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True)
    upper = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True, trans="C")
    bm, bdm = b.T, bd.T
    y = lower(bm)
    cap_v = jnp.sum(jnp.abs(y) ** 2)
    a = upper(y)
    ga = gd @ a
    cap_x = 2 * jnp.sum(jnp.real(jnp.conj(a) * bdm)) - jnp.sum(jnp.real(jnp.conj(a) * ga))
    z = upper(lower(bdm - ga))
    aa = a @ jnp.conj(a.T)
    za = z @ jnp.conj(a.T)
    q0 = -wv * aa - wx * (za + jnp.conj(za.T))
    q = q0.at[idx, idx].add((lam_rel / m) * jnp.real(jnp.trace(q0)))
    return cap_v, cap_x, q, -wx * aa, (2 * (wv * a + wx * z)).T, (2 * wx * a).T


def _b_adjoint(xb, x, kq_row, c_q, t_occ, t_vir, bb, bdb, nl, nocc, c_k_first=False):
    """Add the adjoint of b_q, b^D_q to Xbar (n_k, B, n_s, M); shapes as ``_q_forward``; bb, bdb : (P, M)."""
    nk, nb, ns, m = x.shape
    c_seq = c_q if c_k_first else jnp.moveaxis(c_q, 1, 0)
    npr = c_seq.shape[1]
    bb_occ = bb + bdb
    cbb_occ, cbb = jnp.conj(bb_occ), jnp.conj(bb)

    def step(xb, a):
        ik, kp, c_k, to_k, tv_k = a
        bar_l = jnp.einsum("pu,pmsu->msu", cbb_occ, to_k)
        if nb > nocc:
            bar_l = bar_l + jnp.einsum("pu,pmsu->msu", cbb, tv_k)
        xl = x[ik, :nl]
        y_occ = (bb_occ[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        bar_occ = jnp.conj(c2[:, :nocc]).T @ y_occ
        if nb > nocc:
            y_vir = (bb[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
            bar_r = jnp.concatenate([bar_occ, jnp.conj(c2[:, nocc:]).T @ y_vir], axis=0).reshape(nb, ns, m)
        else:
            bar_r = bar_occ.reshape(nb, ns, m)
        return xb.at[ik, :nl].add(bar_l).at[kp].add(bar_r), None

    xb, _ = lax.scan(step, xb, (jnp.arange(nk), kq_row, c_seq, t_occ, t_vir))
    return xb


def _pull_psi_one(cg, g, kvec, pts, bar, inv_sqrt_n, ph=None):
    """grad[mu, :] = Re sum_ns conj(bar[n, s, mu]) d psi_nks(u_mu) / d u_mu for one k: (M, 3).

    psi_nks(u) = inv_sqrt_n sum_G c[n, s, G] exp(2 pi i (k + G).u), so with W[G, mu] = sum_ns c[n, s, G]
    conj(bar[n, s, mu]) (one GEMM), grad[mu, j] = -2 pi inv_sqrt_n sum_G (k + G)_j Im(exp(2 pi i (k+G).u_mu) W[G, mu]).
    cg : (B, n_s, n_G) (pad slots zero);  g : (n_G, 3) int;  bar : (B, n_s, M).
    """
    gk = g.astype(pts.dtype) + kvec[None, :]
    if ph is None:
        ph = jnp.exp(2j * jnp.pi * (gk @ pts.T))
    nb, ns, ng = cg.shape
    w = cg.reshape(nb * ns, ng).T @ jnp.conj(bar.reshape(nb * ns, -1))
    return (-2.0 * jnp.pi * inv_sqrt_n) * (jnp.imag(ph * w).T @ gk)


def _eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=None):
    """Evaluate psi at ``pts (M, 3)`` for all k; returns ``(x, tables, ek)`` (reusing 1D phase tables)."""
    if g_bounds is None:
        return lax.map(lambda a: og._psi_points_one(a[0], a[1], a[2], pts, inv_sqrt_n), psi_g), None, None
    tables = og._phase_tables_1d(pts, g_bounds)
    ek = jnp.exp((2j * jnp.pi) * (psi_g[2] @ pts.T))
    m = pts.shape[0]

    def one_k(a):
        cg, g, ek_s = a
        ph = og._phases_from_tables(g, ek_s, tables, g_bounds)
        # Pin row-major output layout {1,0} so cuBLAS uses the same GEMM kernel whether x is
        # consumed locally (q-sharded / 1-dev) or via all_gather (k-sharded), preventing 1-ULP
        # layout-induced drift from amplifying through ill-conditioned (G + lam)^-1 solves.
        y = cg.reshape(-1, cg.shape[-1]) @ ph
        if _with_layout_constraint is not None:
            y = _with_layout_constraint(y, _Layout((0, 1)))
        return y.reshape(cg.shape[:2] + (m,))

    return lax.map(one_k, (psi_g[0], psi_g[1], ek * inv_sqrt_n)), tables, ek


_PSI_G_HBM_FRACTION = 0.15
_K_SHARD_NVLINK_MIN_BYTES = 64 << 20   # intra-node NVLink: shard heavy k-GEMMs when psi_g >= 64 MiB and nk >= P


def _rank_hbm_budget_bytes(mesh):
    """Per-device HBM/RAM budget in bytes (generalizes across CUDA, ROCm, and CPU)."""
    devs = [d for d in mesh.devices.flat if d.process_index == jax.process_index()] or list(jax.local_devices())
    limits = []
    for d in devs:
        stats = (d.memory_stats() or {}) if hasattr(d, "memory_stats") else {}
        lim = int(stats.get("bytes_limit") or 0)
        if lim > 0:
            limits.append(lim)
    if limits:
        return min(limits)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        pgsz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and pgsz > 0:
            return int(pages * pgsz) // max(1, len(devs))
    except (AttributeError, OSError, ValueError):
        pass
    return 1 << 34


def _pack_psum_outputs(cv_s, cx_s, grad, axes):
    """Pack (cv_s, cx_s, grad) into a single float all-reduce (1 NCCL collective)."""
    if not axes:
        return cv_s, cx_s, grad
    packed = jnp.concatenate([jnp.stack([cv_s, cx_s]).astype(grad.dtype), grad.reshape(-1)])
    reduced = lax.psum(packed, axes)
    return reduced[0], reduced[1], reduced[2:].reshape(grad.shape)


def _gram_adjoint_pull(pts, psi_g, x, grams, xb, qqd_all, kq_t, kinv_t, nl, nocc, inv_sqrt_n,
                       tables=None, ek=None, g_bounds=None):
    """Position gradient (M, 3) for the local k-points ``psi_g``, ``x``, ``xb`` (optional): per k, the adjoint of the
    three Gram factors from ``qqd_all (n_q, 2, M, M)`` (or ``(q_all, qd_all)`` tuple), their pull-back to Xbar_k,
    and the pull-back to positions.

    psi_g : (c (nk_loc, B, n_s, n_G), g (nk_loc, n_G, 3), k (nk_loc, 3));
    grams : (nk, 3, n_s M, n_s M) packed stack (or 3-tuple);
    kq_t, kinv_t : (nk_loc, n_q) indices of [k+q] and [k-q] into ``grams`` (all real k).
    """
    g_all = _grams_as_stack(grams)
    qqd = jnp.stack(qqd_all, axis=1) if isinstance(qqd_all, tuple) else qqd_all
    nk_loc, nb, ns, m = x.shape
    e1, e2 = min(nl, nocc), max(nl, nocc)
    r4 = lambda a: a.reshape(ns, m, ns, m)
    zero = jnp.zeros((ns, m, ns, m), x.dtype)
    ek_seq = jnp.zeros((nk_loc, 1), pts.dtype) if ek is None else ek
    has_xb = xb is not None
    nq_local = qqd.shape[0]

    def step(grad, a):
        if has_xb:
            cg, g, kvec, x_k, xb_k, kq_col, kinv_col, ek_k = a
        else:
            cg, g, kvec, x_k, kq_col, kinv_col, ek_k = a

        if nq_local == 1:
            qe, qde = qqd[0, 0][None, :, None, :], qqd[0, 1][None, :, None, :]
            glm = r4(g_all[kinv_col[0], 0])
            kp0 = kq_col[0]
            bl = jnp.conj(qe) * r4(g_all[kp0, 1]) + jnp.conj(qde) * r4(g_all[kp0, 2])
            br = qe * glm
            bo = qde * glm
        else:
            def acc(bars, b):
                qqd_i, kp, km = b
                qe, qde = qqd_i[0][None, :, None, :], qqd_i[1][None, :, None, :]
                glm = r4(g_all[km, 0])
                return (bars[0] + jnp.conj(qe) * r4(g_all[kp, 1]) + jnp.conj(qde) * r4(g_all[kp, 2]),
                        bars[1] + qe * glm, bars[2] + qde * glm), None

            (bl, br, bo), _ = lax.scan(acc, (zero, zero, zero), (qqd, kq_col, kinv_col))
        f = _flat(x_k)
        mid4 = br + (bl if nl >= nocc else bo)
        low = (mid4 + (bo if nl >= nocc else bl)).reshape(ns * m, ns * m)
        parts = [low @ f[:, :e1]]
        if e2 > e1:
            parts.append(mid4.reshape(ns * m, ns * m) @ f[:, e1:e2])
        if nb > e2:
            parts.append(br.reshape(ns * m, ns * m) @ f[:, e2:])
        bar_f = 2.0 * (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1))
        bar_g = jnp.transpose(bar_f.reshape(ns, m, nb), (2, 0, 1))
        bar_x = xb_k + bar_g if has_xb else bar_g
        ph = None if tables is None else og._phases_from_tables(g, ek_k, tables, g_bounds)
        return grad + _pull_psi_one(cg, g, kvec, pts, bar_x, inv_sqrt_n, ph=ph), None

    xs = psi_g + ((x, xb, kq_t, kinv_t, ek_seq) if has_xb else (x, kq_t, kinv_t, ek_seq))
    grad, _ = lax.scan(step, jnp.zeros_like(pts), xs)
    return grad


def _k_forward_gather(pts, psi_g_loc, nk, nl, nocc, inv_sqrt_n, g_bounds, axes, need_x=True):
    """Evaluate local k-points' psi and stacked 3 band Grams (nk_loc, 3, nsm, nsm); zero-copy all_gather."""
    x_loc, tables, ek_loc = _eval_psi_all(psi_g_loc, pts, inv_sqrt_n, g_bounds=g_bounds)
    g_loc = lax.map(lambda x_k: _gram3_stack(x_k, nl, nocc), x_loc)
    if not axes:
        return x_loc, tables, ek_loc, (x_loc if need_x else None), g_loc
    x = lax.all_gather(x_loc, axes, axis=0, tiled=True)[:nk] if need_x else None
    g_all = lax.all_gather(g_loc, axes, axis=0, tiled=True)[:nk]
    return x_loc, tables, ek_loc, x, g_all


def _k_backward_pull(pts, psi_g_loc, x_loc, grams, xb, qqd_loc, kq_t_loc, kinv_t_loc,
                     nk, nk_pad, nl, nocc, inv_sqrt_n, tables, ek_loc, g_bounds, axes):
    """Zero-copy packed all_gather of (Q, Q_D) over q, reduce-scatter Xbar over k (if given), pull on local k."""
    qqd_full = lax.all_gather(qqd_loc, axes, axis=0, tiled=True) if axes else qqd_loc
    if xb is None:
        xb_loc = None
    elif axes:
        xb_pad = xb if nk_pad == nk else jnp.pad(xb, ((0, nk_pad - nk), (0, 0), (0, 0), (0, 0)))
        xb_loc = lax.psum_scatter(xb_pad, axes, scatter_dimension=0, tiled=True)
    else:
        xb_loc = xb
    return _gram_adjoint_pull(pts, psi_g_loc, x_loc, grams, xb_loc, qqd_full, kq_t_loc, kinv_t_loc,
                              nl, nocc, inv_sqrt_n, tables=tables, ek=ek_loc, g_bounds=g_bounds)


def _fast_q_loop(x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first):
    """Per-q scan of FastObjective: forward Gram/b, Cholesky solve & adjoint, b-adjoint into Xbar."""
    def one_q(xb, a):
        kq_row, c_q, w_q = a
        g, gd, b, bd, t_occ, t_vir = _q_forward(x, grams, kq_row, c_q, nl, nocc, c_k_first=c_k_first)
        cap_v, cap_x, q, qd, bb, bdb = _solve_adjoint(g, gd, b, bd, w_q * wv, w_q * wx, lam_rel)
        xb = _b_adjoint(xb, x, kq_row, c_q, t_occ, t_vir, bb, bdb, nl, nocc, c_k_first=c_k_first)
        return xb, (w_q * cap_v, w_q * cap_x, jnp.stack([q, qd], axis=0))

    if kq.shape[0] == 1:
        xb, (cv0, cx0, qqd0) = one_q(jnp.zeros_like(x), (kq[0], c[0], w[0]))
        return xb, (cv0[None], cx0[None], qqd0[None])
    return lax.scan(one_q, jnp.zeros_like(x), (kq, c, w))


def device_value_and_grad(pts, psi_g, kq, kinv, c, w, wv, wx, nl, nocc, lam_rel, inv_sqrt_n,
                          g_bounds=None, c_k_first=False):
    """Single-device value and gradient: (sum_q w_q cap_v_q, sum_q w_q cap_x_q, grad of sum_q w_q (wv cap_v + wx cap_x))."""
    x, tables, ek = _eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=g_bounds)
    grams = lax.map(lambda x_k: _gram3_stack(x_k, nl, nocc), x)
    xb, (cv, cx, qqd_all) = _fast_q_loop(x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first)
    grad = _gram_adjoint_pull(pts, psi_g, x, grams, xb, qqd_all, kq.T, kinv.T, nl, nocc, inv_sqrt_n,
                              tables=tables, ek=ek, g_bounds=g_bounds)
    return jnp.sum(cv), jnp.sum(cx), grad


def default_mesh(n_dev=None):
    """First ``n_dev`` (default: all) devices of this process as a ('x', 'y') mesh (square if square, else n x 1)."""
    dev = jax.devices()
    n = len(dev) if n_dev is None else int(n_dev)
    nx = int(round(np.sqrt(n)))
    shape = (nx, nx) if nx * nx == n else (n, 1)
    return Mesh(np.array(dev[:n]).reshape(shape), ("x", "y"))


def compile_value_and_grad(mesh, nk, nk_pad, nl, nocc, lam_rel, inv_sqrt_n, g_bounds=None, c_k_first=False,
                           shard_mode="k"):
    """The jitted mesh program -> (cap_v, cap_x, grad (M, 3)).

    shard_mode == "q": q-sharded fast-path (replicated psi_g, local x/grams, 1 packed psum collective).
        Signature: (pts, psi_g_rep, kq, kinv, c, w, wv, wx).
    shard_mode == "k": k+q-sharded path (k-sharded psi_g, 4 packed collectives: fwd all_gather,
        q/qd all_gather, xb psum_scatter, output psum).
        Signature: (pts, psi_g_k, kq, kq_t, kinv_t, c, w, wv, wx).
    """
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    c_axes = axes if n_dev > 1 else ()
    rep, by_all = PartitionSpec(), PartitionSpec(axes)

    if shard_mode == "q":
        def body_q(pts, psi_g, kq, kinv, c, w, wv, wx):
            x, tables, ek = _eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=g_bounds)
            grams = lax.map(lambda x_k: _gram3_stack(x_k, nl, nocc), x)
            xb, (cv, cx, qqd_all) = _fast_q_loop(
                x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first)
            grad = _gram_adjoint_pull(
                pts, psi_g, x, grams, xb, qqd_all, kq.T, kinv.T,
                nl, nocc, inv_sqrt_n, tables=tables, ek=ek, g_bounds=g_bounds)
            return _pack_psum_outputs(jnp.sum(cv), jnp.sum(cx), grad, c_axes)

        return jax.jit(shard_map(
            body_q, mesh=mesh,
            in_specs=(rep, (rep, rep, rep), by_all, by_all, by_all, by_all, rep, rep),
            out_specs=(rep, rep, rep), check_vma=False))

    if shard_mode != "k":
        raise ValueError(f"unknown shard_mode={shard_mode!r}; expected 'q' or 'k'")

    def body_k(pts, psi_g_loc, kq, kq_t_loc, kinv_t_loc, c, w, wv, wx):
        x_loc, tables, ek_loc, x, grams = _k_forward_gather(
            pts, psi_g_loc, nk, nl, nocc, inv_sqrt_n, g_bounds, c_axes, need_x=True)
        xb, (cv, cx, qqd_all) = _fast_q_loop(x, grams, kq, c, w, wv, wx, nl, nocc, lam_rel, c_k_first)
        grad = _k_backward_pull(pts, psi_g_loc, x_loc, grams, xb, qqd_all, kq_t_loc, kinv_t_loc,
                                nk, nk_pad, nl, nocc, inv_sqrt_n, tables, ek_loc, g_bounds, c_axes)
        return _pack_psum_outputs(jnp.sum(cv), jnp.sum(cx), grad, c_axes)

    return jax.jit(shard_map(
        body_k, mesh=mesh,
        in_specs=(rep, (by_all, by_all, by_all), by_all, by_all, by_all, by_all, by_all, rep, rep),
        out_specs=(rep, rep, rep), check_vma=False))


def _pad0(a, pad):
    return a if not pad else np.pad(a, ((0, pad),) + ((0, 0),) * (a.ndim - 1))


class FastObjective(pl.CoulombObjective):
    """Drop-in for place_nio.QObjective / place_mem.StagedObjective: value = (1 - occ_weight) J_v + occ_weight J_x.

    FastObjective(ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None,
                  shard_mode="auto")
      star        one q per star of ``probes.qs`` with the star multiplicity as weight (module docstring); the
                  default False sums every q of ``probes.qs`` and reproduces the reference numbers
      mesh        a ``jax.sharding.Mesh`` (any axis names); default: every device of the process
      shard_mode  "auto" (default): uses "q" (replicated psi_g, 1 packed psum/eval) when n_q >= P and psi_g fits
                  in rank HBM budget, else "k" (k-sharded psi_g, 4 packed collectives/eval); or force "q" / "k".
    ``value_and_grad(pts)`` -> (value, grad (M, 3));  ``parts(pts)`` -> (J_v, J_x);  ``residual(pts)`` -> value.
    ``probes`` and ``occ_weight`` may be swapped between calls.  ``t_calls``: seconds of every evaluation (the
    first of a point count includes the compilation), ``t_vg`` their sum, ``n_call`` the count of value_and_grad.
    One program per point count serves all three methods (the value-only calls discard the gradient).
    """

    def __init__(self, ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None,
                 shard_mode="auto"):
        if shard_mode not in ("auto", "q", "k"):
            raise ValueError(f"shard_mode must be 'auto', 'q', or 'k'; got {shard_mode!r}")
        self.ctx, self.probes, self.fresh, self.occ_weight = ctx, probes, 0, float(occ_weight)
        self.n_call, self.n_draw, self.t_vg, self.t_calls = 0, 0, 0.0, []
        self.mesh = default_mesh() if mesh is None else mesh
        self.star, self.time_reversal = bool(star), bool(time_reversal)
        self.n_dev = int(np.prod([self.mesh.shape[a] for a in self.mesh.axis_names]))
        self._rep = NamedSharding(self.mesh, PartitionSpec())
        self._by_q = NamedSharding(self.mesh, PartitionSpec(tuple(self.mesh.axis_names)))
        self._shard_mode_req = shard_mode
        self._rank_budget_bytes = _rank_hbm_budget_bytes(self.mesh)
        store = ctx.store
        self._nk = int(store.c.shape[0])
        self._nk_pad = -(-self._nk // self.n_dev) * self.n_dev
        self._psi_g_bytes = int(store.c.nbytes + store.g.nbytes + store.k.nbytes)
        self._g_bounds = getattr(store, "_g_bounds", None) or og._g_bounds(store.g)
        self._inv_sqrt_n = 1.0 / np.sqrt(ctx.wfn.n_r)
        self._lam_rel = lam_rel
        self._psi_g = None
        self._prog = None
        self.shard_mode = None
        self._q_key = None
        sel = self._select_q()[0]
        self._set_shard_mode(self._choose_shard_mode(len(sel)))

    def _choose_shard_mode(self, n_q):
        if self._shard_mode_req in ("q", "k"):
            return self._shard_mode_req
        if self.n_dev <= 1:
            return "q"
        fits_psi = self._psi_g_bytes <= int(_PSI_G_HBM_FRACTION * self._rank_budget_bytes)
        if not (int(n_q) >= self.n_dev and fits_psi):
            return "k"
        # Intra-node single-process NVLink with heavy k-GEMMs (nk >= P and large psi_g): splitting k-GEMMs
        # across GPUs with zero-copy packed all_gather beats replicating k-GEMMs; multi-process/multi-node
        # fabric or small k-work prefers the 1-collective q-sharded floor.
        if jax.process_count() == 1 and self._nk >= self.n_dev and self._psi_g_bytes >= _K_SHARD_NVLINK_MIN_BYTES:
            return "k"
        return "q"

    def _set_shard_mode(self, mode):
        if mode == self.shard_mode and self._psi_g is not None:
            return
        store = self.ctx.store
        if mode == "q":
            self._psi_g = tuple(
                device_put_process_local(np.asarray(a), self._rep)
                for a in (store.c, store.g, store.k))
        else:
            kpad = self._nk_pad - self._nk
            self._psi_g = tuple(
                device_put_process_local(_pad0(np.asarray(a), kpad), self._by_q)
                for a in (store.c, store.g, store.k))
        self.shard_mode = mode
        self._prog = self._build_prog()

    def _build_prog(self):
        return compile_value_and_grad(
            self.mesh, self._nk, self._nk_pad, self.ctx.nl, self.ctx.nocc, self._lam_rel, self._inv_sqrt_n,
            g_bounds=self._g_bounds, c_k_first=True, shard_mode=self.shard_mode)

    def _select_q(self):
        """Host-side active q selection and mesh padding (shared with SeriesObjective)."""
        p = self.probes
        nq = len(p.qs)
        w = np.ones(nq)
        if self.star:
            star = q_star_weights(np.asarray(self.ctx.qs)[p.qs], self.ctx.wfn.space_group()[0], self.time_reversal)
            w = np.array([np.sum(star == j) if star[j] == j else 0 for j in range(nq)], float)
        sel = np.nonzero(w)[0]
        pad = (-len(sel)) % self.n_dev                                  # weight-0 copies of the first q
        sel_p = np.concatenate([sel, np.repeat(sel[:1], pad)])
        w_p = np.concatenate([w[sel], np.zeros(pad)])
        kq = np.asarray(self.ctx.kq)[np.asarray(p.qs)[sel_p]].astype(np.int32)
        kinv = np.argsort(kq, axis=1).astype(np.int32)
        kpad = self._nk_pad - self._nk
        kq_t = _pad0(np.ascontiguousarray(kq.T), kpad)
        kinv_t = _pad0(np.ascontiguousarray(kinv.T), kpad)
        norm = float(np.asarray(p.norm) @ w), float(np.asarray(p.norm_occ) @ w)
        return sel, sel_p, pad, w, w_p, kq, kinv, kq_t, kinv_t, norm

    def _q_args(self):
        """Device q-arguments on the mesh and the two normalisations for the present ``probes`` (cached)."""
        p = self.probes
        if self._q_key != id(p.c):
            sel, sel_p, _, w, w_p, kq, kinv, kq_t, kinv_t, self._norm = self._select_q()
            mode = self._choose_shard_mode(len(sel))
            self._set_shard_mode(mode)
            c_sel = p.c if np.array_equal(sel_p, np.arange(len(p.qs))) else p.c[jnp.asarray(sel_p)]
            c_kf = jnp.moveaxis(c_sel, 2, 1)                            # (n_q_pad, n_k, P, L, B): no moveaxis per call
            if mode == "q":
                self._q = tuple(device_put_process_local(a, self._by_q) for a in (kq, kinv, c_kf, w_p))
            else:
                self._q = tuple(device_put_process_local(a, self._by_q) for a in (kq, kq_t, kinv_t, c_kf, w_p))
            self.q_used, self.q_weight, self._q_key = np.asarray(p.qs)[sel], w[sel], id(p.c)
        return self._q, self._norm

    def _run(self, pts):
        q, (nv, nx) = self._q_args()
        alpha = self.occ_weight
        t0 = time.time()
        pts = device_put_process_local(np.asarray(pts, np.float64), self._rep)
        out = self._prog(pts, self._psi_g, *q, -(1.0 - alpha) / nv, -alpha / nx)
        cv = float(out[0].addressable_data(0))
        cx = float(out[1].addressable_data(0))
        grad = out[2].addressable_data(0)                               # replicated: keep on device 0 (no CPU bounce)
        grad.block_until_ready()
        jv, jx = 1.0 - cv / nv, 1.0 - cx / nx
        self.t_calls.append(time.time() - t0)
        return (1.0 - alpha) * jv + alpha * jx, (jv, jx), grad

    def parts(self, pts):
        return self._run(pts)[1]

    def residual(self, pts):
        return self._run(pts)[0]

    def value_and_grad(self, pts):
        v, _, grad = self._run(pts)
        self.n_call += 1
        self.t_vg += self.t_calls[-1]
        return v, grad
