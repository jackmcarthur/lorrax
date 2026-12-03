"""exact_lib: the Coulomb tensor of the pair densities in PAIR SPACE, exactly (no probes), for small systems
(second placement campaign, lane C, 2026-12-03).

Conventions of place_lib / offgrid_lib.  Pair index P = (k, m, n) at fixed q in C order (k slowest, n fastest),
m in the left window [0, nl) at k, n in the right window [0, nb) at [k+q]:

    A_q[P, G] = sqrt(v_q(G)) rho^_P(G),  rho^_P(G) = sum_r exp(-2 pi i (q+G).u_r) rho_P(r)   (pair sphere),
    V_q       = conj(A_q) A_q^T          (n_pair, n_pair), Hermitian PSD:  V[P, P'] = sum_G conj(rho^_P) v rho^_P'.

For points u_mu:  C_q[mu, P] = rho_P(u_mu),  G_q = C C^dagger,  Pi_q = C^dagger G^+ C  (orthogonal projector of
rank <= N in pair space; G^+ with the referee's relative eigenvalue cut ``rcond``),

    J_v = sum_q tr[(1 - Pi) V] / sum_q tr V,
    J_x = sum_q sum_{P: n occ} [(1 - Pi) V (1 - Pi)]_PP / sum_q sum_{P: n occ} V_PP,
    Sigma_x error of (k, m) = -unit sum_q sum_{n occ} ([Pi V Pi]_PP - V_PP),  unit = HA_EV / (n_k Omega).

Floors (Eckart-Young; METHOD.md section 7):  tr[(1 - Pi_q) V_q] >= sum_{i > N} lambda_i(V_q), and the J_x numerator
of q >= sum_{i > N} lambda_i(D V_q D) with D the restriction to occupied right bands.

``Exact(S)``: builds (or loads from ``$SP/C/<tag>/``) V_q of every q, eigenvalues of V_q and of D V_q D, and the
leading eigenvectors.  ``metrics(pts)`` -> exact J_v, J_x, exchange rms / max (meV), per-q parts, cond, rank.
``eig_probes(r)`` -> a place_lib.Probes-like object whose c are sqrt(lambda_i) e_i (i < r): sum_p c_p c_p^dagger
= V_q up to the tail beyond r, so place_lib.CoulombObjective on it IS the exact objective (truncation stated).
"""
from __future__ import annotations

import os
import time
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

import offgrid_lib as og

SP = os.environ.get("ISDF_EXACT_CACHE", "/pscratch/sd/j/jackm/isdf_placement2_20261203/C")   # campaign path: override


@partial(jax.jit, static_argnames=("grid",))
def _a_block(left, right, qph, idx, sv, grid):
    """A rows of one k: (nl * nb, ng).  left (nl, ns, n_r) at k, right (nb, ns, n_r) at [k+q]."""
    rho = jnp.einsum("msr,nsr->mnr", jnp.conj(left), right) * qph[None, None, :]
    rg = jnp.fft.fftn(rho.reshape(rho.shape[:2] + grid), axes=(-3, -2, -1)).reshape(rho.shape)
    return (jnp.take(rg, idx, axis=2) * sv[None, None, :]).reshape(rho.shape[0] * rho.shape[1], -1)


@jax.jit
def _c_rows(xl, xr):
    """C[mu, (k m n)] for one q: xl (nk, nl, ns, M) at k, xr (nk, nb, ns, M) at [k+q] -> (M, nk nl nb)."""
    c = jnp.einsum("kmsu,knsu->ukmn", jnp.conj(xl), xr)
    return c.reshape(c.shape[0], -1)


@jax.jit
def _eval_q(c, v, occ_mask, rcond):
    """Exact parts of one q.  c (M, n_pair), v (n_pair, n_pair), occ_mask (n_pair,) 1 where n is occupied."""
    gram = c @ jnp.conj(c.T)
    gram = 0.5 * (gram + jnp.conj(gram.T))
    w, u = jnp.linalg.eigh(gram)
    keep = w > rcond * w[-1]
    winv = jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0)
    y = (u * winv[None, :]) @ (jnp.conj(u.T) @ c)                    # G^+ C, (M, n_pair)
    cv = c @ v                                                       # (M, n_pair)
    t = cv @ jnp.conj(c.T)                                           # C V C^dagger
    d_pv = jnp.real(jnp.sum(jnp.conj(y) * cv, axis=0))               # (Pi V)_PP
    d_pvp = jnp.real(jnp.sum(jnp.conj(y) * (t @ y), axis=0))         # (Pi V Pi)_PP
    d_v = jnp.real(jnp.diagonal(v))
    cap_v = jnp.sum(d_pv)
    num_x = jnp.sum(occ_mask * (d_v - 2 * d_pv + d_pvp))
    return cap_v, num_x, d_pvp, w, jnp.sum(keep)


class Exact:
    def __init__(self, S, tag=None, n_vec=None, build=True, verbose=True):
        self.S, self.ctx = S, S.ctx
        ctx, w = S.ctx, S.w
        self.nk, self.nl, self.nb, self.nocc = w.nk, ctx.nl, ctx.nb, ctx.nocc
        self.nq = len(ctx.qs)
        self.npair = self.nk * self.nl * self.nb
        self.tag = tag or S.name
        self.dir = os.path.join(SP, self.tag)
        os.makedirs(self.dir, exist_ok=True)
        self.unit = og.HA_EV / (w.nk * w.vol)
        m = np.zeros((self.nk, self.nl, self.nb))
        m[:, :, :self.nocc] = 1.0
        self.occ_mask = m.ravel()
        self.verbose = verbose
        self._v = {}
        f_eig = os.path.join(self.dir, "eig.npz")
        if not os.path.isfile(f_eig):
            assert build, f"no {f_eig}"
            self._build(n_vec)
        z = np.load(f_eig)
        self.lam, self.lam_occ, self.trv, self.trv_occ = z["lam"], z["lam_occ"], z["trv"], z["trv_occ"]
        self.dv = z["dv"]                                            # (nq, n_pair) diagonal of V
        self.t_build = float(z["seconds"])

    # ── construction ─────────────────────────────────────────────────────────────────────────────────────
    def a_q(self, iq):
        ctx = self.ctx
        sv = jnp.sqrt(ctx.vq[iq] * ctx.live[iq])
        rows = [_a_block(ctx.psi_r[ik, :self.nl], ctx.psi_r[int(ctx.kq[iq, ik])], ctx.qph[iq], ctx.sph[iq], sv,
                         tuple(int(g) for g in ctx.grid)) for ik in range(self.nk)]
        return jnp.concatenate(rows)                                 # (n_pair, ng)

    def _build(self, n_vec=None):
        t0 = time.time()
        n_vec = n_vec or min(self.npair, 2400)
        lam, lam_occ, trv, trv_occ, dv = [], [], [], [], []
        occ = np.flatnonzero(self.occ_mask)
        for iq in range(self.nq):
            a = self.a_q(iq)
            v = np.asarray(jnp.conj(a) @ a.T)
            v = 0.5 * (v + v.conj().T)
            del a
            np.save(os.path.join(self.dir, f"v_q{iq}.npy"), v)
            wv, uv = np.linalg.eigh(v)
            wv, uv = wv[::-1], uv[:, ::-1]
            np.save(os.path.join(self.dir, f"evec_q{iq}.npy"), uv[:, :n_vec].astype(np.complex128))
            lam.append(wv)
            lam_occ.append(np.linalg.eigvalsh(v[np.ix_(occ, occ)])[::-1])
            d = np.real(np.diag(v))
            dv.append(d)
            trv.append(d.sum())
            trv_occ.append(d[occ].sum())
            if self.verbose:
                print(f"[exact] q {iq + 1}/{self.nq}: n_pair {self.npair}, tr V {trv[-1]:.6e}, lambda_1 / tr "
                      f"{wv[0] / trv[-1]:.4f}, {time.time() - t0:.0f} s", flush=True)
            del v, uv
        np.savez(os.path.join(self.dir, "eig.npz"), lam=np.array(lam), lam_occ=np.array(lam_occ), trv=np.array(trv),
                 trv_occ=np.array(trv_occ), dv=np.array(dv), seconds=time.time() - t0, n_vec=n_vec)

    def v(self, iq):
        if iq not in self._v:
            self._v[iq] = jnp.asarray(np.load(os.path.join(self.dir, f"v_q{iq}.npy")))
        return self._v[iq]

    # ── floors ───────────────────────────────────────────────────────────────────────────────────────────
    def floor(self, n):
        """(J_v floor, J_x floor, J_m floor) for n points: tails of the spectra beyond n, summed over q."""
        n = int(n)
        fv = float(np.clip(self.lam[:, n:], 0, None).sum() / self.trv.sum())
        fx = float(np.clip(self.lam_occ[:, n:], 0, None).sum() / self.trv_occ.sum())
        return fv, fx, 0.5 * (fv + fx)

    # ── exact receipts of a point set ────────────────────────────────────────────────────────────────────
    def metrics(self, pts, rcond=1e-13):
        ctx = self.ctx
        x = ctx.psi_points(jnp.asarray(np.asarray(pts, float)))
        capv, numx, cond, rank = [], [], [], []
        dsx = np.zeros((self.nk, self.nl))
        om = jnp.asarray(self.occ_mask)
        for iq in range(self.nq):
            c = _c_rows(x[:, :self.nl], x[np.asarray(ctx.kq[iq])])
            cv, nx, d_pvp, w, nkeep = _eval_q(c, self.v(iq), om, rcond)
            w = np.asarray(w)
            capv.append(float(cv)); numx.append(float(nx)); cond.append(float(w[-1] / max(w[0], 1e-300))); rank.append(int(nkeep))
            d = (np.asarray(d_pvp) - self.dv[iq]).reshape(self.nk, self.nl, self.nb)[:, :, :self.nocc].sum(axis=2)
            dsx += -d                                                # Sigma_x^ISDF - Sigma_x^exact, in units of ``unit``
        capv, numx = np.array(capv), np.array(numx)
        err = dsx * self.unit * 1e3
        jv = float(1.0 - capv.sum() / self.trv.sum())
        jx = float(numx.sum() / self.trv_occ.sum())
        return dict(n=int(len(pts)), jv=jv, jx=jx, jm=0.5 * (jv + jx), rms=float(np.sqrt(np.mean(err ** 2))),
                    max=float(np.abs(err).max()), mean=float(err.mean()), jv_q=(1.0 - capv / self.trv).tolist(),
                    jx_q=(numx / self.trv_occ).tolist(), cond_max=float(max(cond)), rank_min=int(min(rank)))

    # ── the exact objective as "probes" ──────────────────────────────────────────────────────────────────
    def eig_probes(self, r, qs=None):
        """place_lib.Probes-like object with c[j, p] = sqrt(lambda_p) e_p of V_q (p < r).  Truncation: the
        objective built on it misses sum_{i >= r} lambda_i of every q (``self.floor(r)`` gives the fraction)."""
        import place_lib as pl
        p = pl.Probes.__new__(pl.Probes)
        p.ctx, p.n_rand, p.n_det, p.weight, p.batch = self.ctx, 0, int(r), "eig", 0
        p.qs = list(range(self.nq)) if qs is None else [int(q) for q in qs]
        p.n_probe = int(r)
        cs = []
        for iq in p.qs:
            e = np.load(os.path.join(self.dir, f"evec_q{iq}.npy"), mmap_mode="r")[:, :r]
            c = np.asarray(e) * np.sqrt(np.clip(self.lam[iq, :r], 0, None))[None, :]
            cs.append(c.T.reshape(r, self.nk, self.nl, self.nb))
        p.c = jnp.asarray(np.array(cs))
        # normalise by the EXACT traces, so that the value is J up to the truncated tail (which then counts as
        # uncovered: value = exact J of the rank-r truncation + tail fraction)
        p.norm = self.trv[p.qs].copy()
        p.norm_occ = self.trv_occ[p.qs].copy()
        p.t_project = 0.0
        return p


def random_sym(S, n, seed, tol=0.0):
    """Uniformly random orbit-closed set of exactly n points when possible: random general-position
    representatives (orbits of the full group size), the remainder filled by nothing (n must be a multiple of
    the group order; otherwise the nearest lower multiple).  A YARDSTICK ONLY (not a method)."""
    R, Rinv, tau = S.sym
    rng = np.random.default_rng(seed + 9001)
    n_orb = n // len(R)
    reps = rng.random((n_orb, 3))
    pts, oid, _ = og.unfold_continuous(reps, Rinv, tau, S.w.avec, 0.0)
    return pts, oid


def floor_sym(E, n, n_orb_q):
    """Proven J_v floor of an orbit-closed set of n points with ``n_orb_q[iq]`` orbits under the little group of
    q (c1_symfloor.py, METHOD.md 9.3).  Returns (floor, plain tail floor on the same truncated spectra)."""
    z = np.load(os.path.join(E.dir, "symfloor.npz"))
    tot = plain = 0.0
    for iq in range(E.nq):
        t = float(np.clip(E.lam[iq, n:z["s_sym"].shape[1]], 0, None).sum())
        plain += t
        if not z["ok"][iq]:
            tot += t
            continue
        c1 = np.concatenate([[0.0], np.cumsum(z["s_sym"][iq])]); c2 = np.concatenate([[0.0], np.cumsum(z["s_rest"][iq])])
        r1 = np.arange(0, min(int(n_orb_q[iq]), n) + 1)
        tot += float(np.min((c1[-1] - c1[np.minimum(r1, len(c1) - 1)]) + (c2[-1] - c2[np.minimum(n - r1, len(c2) - 1)])))
    return tot / E.trv.sum(), plain / E.trv.sum()


def little_orbits(E, pts):
    """Number of orbits of the point set under the little group of every q (points modulo lattice vectors)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    z = np.load(os.path.join(E.dir, "symfloor.npz"))
    R, Rinv, tau = E.S.sym
    perm = og.point_permutations(np.asarray(pts), Rinv, tau, E.S.w.avec)        # (n_ops, N)
    n = perm.shape[1]
    out = []
    for iq in range(E.nq):
        p = perm[z["little"][iq]]
        assert (p >= 0).all(), "set not closed under the little group"
        i = np.tile(np.arange(n), len(p))
        out.append(connected_components(coo_matrix((np.ones(i.size), (i, p.ravel())), shape=(n, n)), directed=False)[0])
    return np.array(out)


def floor_spec(name, n):
    """(J_v floor, J_x floor) from the star-weighted spectra of c1_spec.py."""
    z = np.load(os.path.join(SP, name, "spec.npz"))
    w = z["weight"][:, None]
    return (float((w * np.clip(z["lam"][:, n:], 0, None)).sum() / (z["weight"] * z["trv"]).sum()),
            float((w * np.clip(z["lam_occ"][:, n:], 0, None)).sum() / (z["weight"] * z["trv_occ"]).sum()))


class ExactObjective:
    """The placement objective WITHOUT probes: value = (1 - occ_weight) J_v + occ_weight J_x with the exact pair-space
    tensors V_q of ``Exact`` (small crystals only), Tikhonov lam_rel as place_lib.CoulombObjective, reverse-mode
    gradient per q.  Same interface as CoulombObjective for place_mem.optimise_sym (value_and_grad, residual, parts).
    With lam_rel -> 0 the parts are those of Exact.metrics (check: c3_local.py prints both)."""

    def __init__(self, E, lam_rel=1e-9, occ_weight=0.5):
        self.E, self.occ_weight, self.n_call, self.t_vg = E, float(occ_weight), 0, 0.0
        ctx = E.ctx
        nl = E.nl
        om = jnp.asarray(E.occ_mask)

        def caps(pts, v, kq_row):
            x = og.psi_at_points(ctx.store, pts)
            c = _c_rows(x[:, :nl], x[kq_row])
            m = c.shape[0]
            gram = c @ jnp.conj(c.T)
            gram = 0.5 * (gram + jnp.conj(gram.T))
            chol = jnp.linalg.cholesky(gram + lam_rel * jnp.real(jnp.trace(gram)) / m * jnp.eye(m, dtype=gram.dtype))
            y = jax.scipy.linalg.cho_solve((chol, True), c)
            cv = c @ v
            d_pv = jnp.real(jnp.sum(jnp.conj(y) * cv, axis=0))
            d_pvp = jnp.real(jnp.sum(jnp.conj(y) * ((cv @ jnp.conj(c.T)) @ y), axis=0))
            return jnp.sum(d_pv), jnp.sum(om * (2 * d_pv - d_pvp))

        def val(pts, v, kq_row, wv, wx):
            cv, cx = caps(pts, v, kq_row)
            return wv * cv + wx * cx, (cv, cx)

        self._caps = jax.jit(caps)
        self._vg = jax.jit(jax.value_and_grad(val, has_aux=True))
        self._kq = [jnp.asarray(np.asarray(ctx.kq[iq])) for iq in range(E.nq)]

    def parts(self, pts):
        pts = jnp.asarray(pts, jnp.float64)
        cv = cx = 0.0
        for iq in range(self.E.nq):
            a, b = self._caps(pts, self.E.v(iq), self._kq[iq])
            cv, cx = cv + float(a), cx + float(b)
        return 1.0 - cv / self.E.trv.sum(), 1.0 - cx / self.E.trv_occ.sum()

    def residual(self, pts):
        jv, jx = self.parts(pts)
        return (1.0 - self.occ_weight) * jv + self.occ_weight * jx

    def value_and_grad(self, pts):
        t0 = time.time()
        pts = jnp.asarray(pts, jnp.float64)
        a = self.occ_weight
        wv, wx = -(1.0 - a) / self.E.trv.sum(), -a / self.E.trv_occ.sum()
        val, grad = 1.0, 0.0
        for iq in range(self.E.nq):
            (s, _), g = self._vg(pts, self.E.v(iq), self._kq[iq], wv, wx)
            val, grad = val + float(s), grad + g
        self.n_call += 1
        self.t_vg += time.time() - t0
        return val, grad


def q_stars(S):
    """Symmetry stars of the q grid (q ~ +-q R_g modulo reciprocal lattice vectors): (representatives, weights)."""
    qs = np.asarray(S.ctx.qs, float)
    R = S.sym[0]
    star = -np.ones(len(qs), int)
    for i in range(len(qs)):
        if star[i] >= 0:
            continue
        img = np.concatenate([qs[i] @ R, -(qs[i] @ R)])
        for j in range(len(qs)):
            d = img - qs[j][None, :]
            if star[j] < 0 and np.abs(d - np.rint(d)).max(axis=1).min() < 1e-6:
                star[j] = i
    reps = np.unique(star)
    return reps, np.array([int(np.sum(star == r)) for r in reps])


def star_probes(S, n_rand=32, seed=0):
    """place_lib.Probes on one q per star, weighted by the star size (exact for orbit-closed sets up to the probe
    noise: the q of one star contribute equally)."""
    import place_lib as pl
    reps, w = q_stars(S)
    p = pl.Probes(S.ctx, n_rand=n_rand, seed=seed, q_subset=[int(r) for r in reps])
    p.c = p.c * jnp.sqrt(jnp.asarray(w, jnp.float64))[:, None, None, None, None]
    p.norm, p.norm_occ = p.norm * w, p.norm_occ * w
    return p
