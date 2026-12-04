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

import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec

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


def _gram3(x_k, nl, nocc):
    """A^L, A^R, A^occ (each (n_s M, n_s M)) of one k from the Grams of the disjoint band segments.

    x_k : (B, n_s, M).  A^W = F[:, :n_W] F[:, :n_W]^+ with F = ``_flat(x_k)``; windows all start at band 0.
    """
    f = _flat(x_k)
    e1, e2 = min(nl, nocc), max(nl, nocc)
    gram = lambda a: a @ jnp.conj(a.T)
    s1 = gram(f[:, :e1])
    s2 = s1 + gram(f[:, e1:e2]) if e2 > e1 else s1
    s3 = s2 + gram(f[:, e2:]) if f.shape[1] > e2 else s2
    return (s1 if nl == e1 else s2), s3, (s1 if nocc == e1 else s2)


def _pair(a, b, ns, m):
    """pair(a, b)[mu, nu] = sum_ss' conj(a[s mu, s' nu]) b[s mu, s' nu] -> (M, M)."""
    return jnp.sum((jnp.conj(a) * b).reshape(ns, m, ns, m), axis=(0, 2))


def _q_forward(x, grams, kq_row, c_q, nl, nocc):
    """G_q, G^D_q (M, M), b_q, b^D_q (P, M) and the kept T, T^D (n_k, P, L, n_s, M) of one q.

    x : (n_k, B, n_s, M);  grams : (A^L, A^R, A^occ), each (n_k, n_s M, n_s M);  kq_row : (n_k,) index of [k+q];
    c_q : (P, n_k, L, B).
    """
    gl, gr, go = grams
    nk, nb, ns, m = x.shape
    npr = c_q.shape[0]

    def step(acc, a):
        ik, kp, c_k = a
        fr = x[kp].reshape(nb, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        t_occ = c2[:, :nocc] @ fr[:nocc]
        t = (t_occ + c2[:, nocc:] @ fr[nocc:]).reshape(npr, nl, ns, m)
        t_occ = t_occ.reshape(npr, nl, ns, m)
        xl = jnp.conj(x[ik, :nl])
        g, gd, b, bd = acc
        acc = (g + _pair(gl[ik], gr[kp], ns, m), gd + _pair(gl[ik], go[kp], ns, m),
               b + jnp.einsum("msu,pmsu->pu", xl, t), bd + jnp.einsum("msu,pmsu->pu", xl, t_occ))
        return acc, (t, t_occ)

    z2, zb = jnp.zeros((m, m), x.dtype), jnp.zeros((npr, m), x.dtype)
    (g, gd, b, bd), (t, t_occ) = lax.scan(step, (z2, z2, zb, zb), (jnp.arange(nk), kq_row, jnp.moveaxis(c_q, 1, 0)))
    return g, gd, b, bd, t, t_occ


def _solve_adjoint(g, gd, b, bd, wv, wx, lam_rel):
    """cap_v, cap_x of one q and the adjoint matrices of S = wv cap_v + wx cap_x (place_mem, stage 3).

    g, gd : (M, M);  b, bd : (P, M).  a = (G + lam)^-1 b^T, lam = lam_rel tr G / M,
    cap_v = tr b^+ a, cap_x = 2 Re tr a^+ b^D - tr a^+ G^D a, z = (G + lam)^-1 (b^D - G^D a),
    Q = -wv a a^+ - wx (z a^+ + a z^+) + (lam_rel / M) tr[.] 1,  Q_D = -wx a a^+,  Bb = 2 (wv a + wx z),  Bd = 2 wx a.
    Returns cap_v, cap_x, Q (M, M), Q_D (M, M), Bb (P, M), Bd (P, M).
    """
    m = g.shape[0]
    g = 0.5 * (g + jnp.conj(g.T))
    gd = 0.5 * (gd + jnp.conj(gd.T))
    lam = lam_rel * jnp.real(jnp.trace(g)) / m
    chol = jnp.linalg.cholesky(g + lam * jnp.eye(m, dtype=g.dtype))
    lower = lambda rhs: jax.scipy.linalg.solve_triangular(chol, rhs, lower=True)
    upper = lambda rhs: jax.scipy.linalg.solve_triangular(jnp.conj(chol.T), rhs, lower=False)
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
    q = q0 + (lam_rel / m) * jnp.real(jnp.trace(q0)) * jnp.eye(m, dtype=g.dtype)
    return cap_v, cap_x, q, -wx * aa, (2 * (wv * a + wx * z)).T, (2 * wx * a).T


def _b_adjoint(xb, x, kq_row, c_q, t, t_occ, bb, bdb, nl, nocc):
    """Add the adjoint of b_q, b^D_q to Xbar (n_k, B, n_s, M); shapes as ``_q_forward``; bb, bdb : (P, M)."""
    nk, nb, ns, m = x.shape
    npr = c_q.shape[0]

    def step(xb, a):
        ik, kp, c_k, t_k, to_k = a
        bar_l = jnp.einsum("pu,pmsu->msu", jnp.conj(bb), t_k) + jnp.einsum("pu,pmsu->msu", jnp.conj(bdb), to_k)
        xl = x[ik, :nl]
        y = (bb[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
        yd = (bdb[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
        ch = jnp.conj(c_k.reshape(npr * nl, nb)).T
        bar_r = jnp.concatenate([ch[:nocc] @ (y + yd), ch[nocc:] @ y]).reshape(nb, ns, m)
        return xb.at[ik, :nl].add(bar_l).at[kp].add(bar_r), None

    xb, _ = lax.scan(step, xb, (jnp.arange(nk), kq_row, jnp.moveaxis(c_q, 1, 0), t, t_occ))
    return xb


def _pull_psi_one(cg, g, kvec, pts, bar, inv_sqrt_n):
    """grad[mu, :] = Re sum_ns conj(bar[n, s, mu]) d psi_nks(u_mu) / d u_mu for one k: (M, 3).

    psi_nks(u) = inv_sqrt_n sum_G c[n, s, G] exp(2 pi i (k + G).u), so with W[G, mu] = sum_ns c[n, s, G]
    conj(bar[n, s, mu]) (one GEMM), grad[mu, j] = -2 pi inv_sqrt_n sum_G (k + G)_j Im(exp(2 pi i (k+G).u_mu) W[G, mu]).
    cg : (B, n_s, n_G) (pad slots zero);  g : (n_G, 3) int;  bar : (B, n_s, M).
    """
    gk = g.astype(pts.dtype) + kvec[None, :]
    ph = jnp.exp(2j * jnp.pi * (gk @ pts.T))
    nb, ns, ng = cg.shape
    w = cg.reshape(nb * ns, ng).T @ jnp.conj(bar.reshape(nb * ns, -1))
    return (-2.0 * jnp.pi * inv_sqrt_n) * (jnp.imag(ph * w).T @ gk)


def _gram_adjoint_pull(pts, psi_g, x, grams, xb, q_all, qd_all, kq, kinv, nl, nocc, inv_sqrt_n):
    """Position gradient (M, 3) of this device's q: per k, the adjoint of the three Gram factors from the Q_q,
    their pull-back to Xbar_k, and the pull-back of Xbar_k to the positions (module docstring, last block).

    psi_g : (c (n_k, B, n_s, n_G), g (n_k, n_G, 3), k (n_k, 3));  q_all, qd_all : (n_q, M, M);
    kq, kinv : (n_q, n_k) indices of [k+q] and [k-q].
    """
    gl, gr, go = grams
    nk, nb, ns, m = x.shape
    e1, e2 = min(nl, nocc), max(nl, nocc)
    r4 = lambda a: a.reshape(ns, m, ns, m)
    zero = jnp.zeros((ns, m, ns, m), x.dtype)

    def step(grad, a):
        cg, g, kvec, x_k, xb_k, kq_col, kinv_col = a

        def acc(bars, b):
            q, qd, kp, km = b
            qe, qde, glm = q[None, :, None, :], qd[None, :, None, :], r4(gl[km])
            return (bars[0] + jnp.conj(qe) * r4(gr[kp]) + jnp.conj(qde) * r4(go[kp]),
                    bars[1] + qe * glm, bars[2] + qde * glm), None

        (bl, br, bo), _ = lax.scan(acc, (zero, zero, zero), (q_all, qd_all, kq_col, kinv_col))
        f = _flat(x_k)
        low = (bl + br + bo).reshape(ns * m, ns * m)
        mid = (br + (bl if nl > nocc else bo)).reshape(ns * m, ns * m)
        bar_f = 2.0 * jnp.concatenate([low @ f[:, :e1], mid @ f[:, e1:e2], br.reshape(ns * m, ns * m) @ f[:, e2:]], axis=1)
        bar_x = xb_k + jnp.transpose(bar_f.reshape(ns, m, nb), (2, 0, 1))
        return grad + _pull_psi_one(cg, g, kvec, pts, bar_x, inv_sqrt_n), None

    grad, _ = lax.scan(step, jnp.zeros_like(pts), psi_g + (x, xb, kq.T, kinv.T))
    return grad


def device_value_and_grad(pts, psi_g, kq, kinv, c, w, wv, wx, nl, nocc, lam_rel, inv_sqrt_n):
    """The part of one device: (sum_q w_q cap_v_q, sum_q w_q cap_x_q, grad of sum_q w_q (wv cap_v + wx cap_x)).

    pts : (M, 3) fractional;  psi_g : (c, g, k) of the window, all k;  kq, kinv : (n_q, n_k) int;
    c : (n_q, P, n_k, L, B) probe coefficients of this device's q;  w : (n_q,) q weights;  wv, wx : scalars.
    """
    x = lax.map(lambda a: og._psi_points_one(a[0], a[1], a[2], pts, inv_sqrt_n), psi_g)
    grams = lax.map(lambda x_k: _gram3(x_k, nl, nocc), x)

    def one_q(xb, a):
        kq_row, c_q, w_q = a
        g, gd, b, bd, t, t_occ = _q_forward(x, grams, kq_row, c_q, nl, nocc)
        cap_v, cap_x, q, qd, bb, bdb = _solve_adjoint(g, gd, b, bd, w_q * wv, w_q * wx, lam_rel)
        xb = _b_adjoint(xb, x, kq_row, c_q, t, t_occ, bb, bdb, nl, nocc)
        return xb, (w_q * cap_v, w_q * cap_x, q, qd)

    xb, (cv, cx, q_all, qd_all) = lax.scan(one_q, jnp.zeros_like(x), (kq, c, w))
    grad = _gram_adjoint_pull(pts, psi_g, x, grams, xb, q_all, qd_all, kq, kinv, nl, nocc, inv_sqrt_n)
    return jnp.sum(cv), jnp.sum(cx), grad


def default_mesh():
    """All devices of this process as a ('x', 'y') mesh (square when the count is a square, else n x 1)."""
    dev = jax.devices()
    nx = int(round(np.sqrt(len(dev))))
    shape = (nx, nx) if nx * nx == len(dev) else (len(dev), 1)
    return Mesh(np.array(dev).reshape(shape), ("x", "y"))


def compile_value_and_grad(mesh, nl, nocc, lam_rel, inv_sqrt_n):
    """The jitted mesh program: (pts, psi_g, kq, kinv, c, w, wv, wx) -> (cap_v, cap_x, grad (M, 3)).

    kq, kinv, c, w carry q on their leading axis, sharded over all axes of ``mesh`` (their length is a multiple of
    the device count); everything else is replicated.  The sums over devices are ``lax.psum`` inside.
    """
    axes = tuple(mesh.axis_names)
    rep, by_q = PartitionSpec(), PartitionSpec(axes)

    def body(pts, psi_g, kq, kinv, c, w, wv, wx):
        cv, cx, grad = device_value_and_grad(pts, psi_g, kq, kinv, c, w, wv, wx, nl, nocc, lam_rel, inv_sqrt_n)
        return lax.psum(cv, axes), lax.psum(cx, axes), lax.psum(grad, axes)

    return jax.jit(shard_map(body, mesh=mesh, in_specs=(rep, (rep, rep, rep), by_q, by_q, by_q, by_q, rep, rep),
                             out_specs=(rep, rep, rep), check_vma=False))


class FastObjective(pl.CoulombObjective):
    """Drop-in for place_nio.QObjective / place_mem.StagedObjective: value = (1 - occ_weight) J_v + occ_weight J_x.

    FastObjective(ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None)
      star    one q per star of ``probes.qs`` with the star multiplicity as weight (module docstring); the
              default False sums every q of ``probes.qs`` and reproduces the reference numbers
      mesh    a ``jax.sharding.Mesh`` (any axis names; the q are sharded over all of them); default: every
              device of the process
    ``value_and_grad(pts)`` -> (value, grad (M, 3));  ``parts(pts)`` -> (J_v, J_x);  ``residual(pts)`` -> value.
    ``probes`` and ``occ_weight`` may be swapped between calls.  ``t_calls``: seconds of every evaluation (the
    first of a point count includes the compilation), ``t_vg`` their sum, ``n_call`` the count of value_and_grad.
    One program per point count serves all three methods (the value-only calls discard the gradient).
    """

    def __init__(self, ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None):
        self.ctx, self.probes, self.fresh, self.occ_weight = ctx, probes, 0, float(occ_weight)
        self.n_call, self.n_draw, self.t_vg, self.t_calls = 0, 0, 0.0, []
        self.mesh = default_mesh() if mesh is None else mesh
        self.star, self.time_reversal = bool(star), bool(time_reversal)
        self.n_dev = int(np.prod([self.mesh.shape[a] for a in self.mesh.axis_names]))
        self._rep = NamedSharding(self.mesh, PartitionSpec())
        self._by_q = NamedSharding(self.mesh, PartitionSpec(tuple(self.mesh.axis_names)))
        store = ctx.store
        self._psi_g = tuple(device_put_process_local(a, self._rep) for a in (store.c, store.g, store.k))
        self._prog = compile_value_and_grad(self.mesh, ctx.nl, ctx.nocc, lam_rel, 1.0 / np.sqrt(ctx.wfn.n_r))
        self._q_key = None

    def _q_args(self):
        """(kq, kinv, c, w) on the mesh and the two normalisations for the present ``probes`` (cached)."""
        p = self.probes
        if self._q_key != id(p.c):
            nq = len(p.qs)
            w = np.ones(nq)
            if self.star:
                star = q_star_weights(np.asarray(self.ctx.qs)[p.qs], self.ctx.wfn.space_group()[0], self.time_reversal)
                w = np.array([np.sum(star == j) if star[j] == j else 0 for j in range(nq)], float)
            sel = np.nonzero(w)[0]
            pad = (-len(sel)) % self.n_dev                              # weight-0 copies of the first q
            sel_p = np.concatenate([sel, np.repeat(sel[:1], pad)])
            w_p = np.concatenate([w[sel], np.zeros(pad)])
            kq = np.asarray(self.ctx.kq)[np.asarray(p.qs)[sel_p]].astype(np.int32)
            c = p.c if np.array_equal(sel_p, np.arange(nq)) else p.c[jnp.asarray(sel_p)]
            self._q = tuple(device_put_process_local(a, self._by_q)
                            for a in (kq, np.argsort(kq, axis=1).astype(np.int32), c, w_p))
            self._norm = float(np.asarray(p.norm) @ w), float(np.asarray(p.norm_occ) @ w)
            self.q_used, self.q_weight, self._q_key = np.asarray(p.qs)[sel], w[sel], id(p.c)
        return self._q, self._norm

    def _run(self, pts):
        q, (nv, nx) = self._q_args()
        alpha = self.occ_weight
        t0 = time.time()
        pts = device_put_process_local(np.asarray(pts, np.float64), self._rep)
        out = self._prog(pts, self._psi_g, *q, -(1.0 - alpha) / nv, -alpha / nx)
        cv, cx, grad = (np.asarray(o.addressable_data(0)) for o in out)     # replicated: this rank's copy
        jv, jx = 1.0 - float(cv) / nv, 1.0 - float(cx) / nx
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
        return v, jnp.asarray(grad)
