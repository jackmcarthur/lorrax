"""place_fast with the probe contraction b taken from the Fourier series of the probe functions.

    b_q[p, mu] = sum_k sum_{m in L, n in R, s} conj(psi_mk,s(u_mu)) c_q[p, k, m, n] psi_n[k+q],s(u_mu)

is the value at the point u_mu of a function that does not depend on the points,

    f_qp(u) = sum_G F_q[p, G] exp(2 pi i (q0 + G).u),      q0 = k_[k+q] - k at the first k,

a finite series: with h_j the largest |G_j| of the stored wave functions, a product of two of them spans 4 h_j + 1
integers along j and the folding of k + q moves it by at most one, so a box of N_j = 4 h_j + 3 holds it without
aliasing.  ``probe_series`` finds F ONCE per probe set: f at the N_1 N_2 N_3 grid points by the contraction of
place_fast (the cost of N / M evaluations of b), one FFT per probe, the G with coefficients above ``tol`` (rounding)
kept.  After that the probes play the role of bands: b and its position gradient are one GEMM of 2P x n_G x M each
per q (offgrid_lib._psi_points_one, place_fast._pull_psi_one), against 2 n_k GEMMs of P L x B x n_s M in
place_fast, and b needs no T and no Xbar.  The pair Grams, the solve and the Gram adjoint are those of place_fast.
Nothing is approximated: the series is exact to rounding (checked against place_fast by t23_place_fastb.py),
PROVIDED k_[k+q] - k = q0 + integer holds to rounding for every k.  A file whose k-points are stored to nine
digits (hBN: 0.333333333) breaks that by 1e-9 and gives 8e-12 in b, which the solve at lam_rel 1e-9 turns into
1e-6 in the value: ``probe_series`` raises there.  ponytail: one series per distinct shift would lift this.

SeriesObjective(ctx, probes, ...) is used like place_fast.FastObjective.  ponytail: the setup runs on the first
device of one process (not under one rank per GPU); shard it over q when the setup time matters.
"""
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

import offgrid_lib as og
import place_fast as pf


def _b_only(x, kq_row, c_q, nl, nocc):
    """b_q and b^D_q stacked, (2P, M), of one q: the b part of place_fast._q_forward.

    x : (n_k, B, n_s, M);  kq_row : (n_k,) index of [k+q];  c_q : (P, n_k, L, B).
    """
    nk, nb, ns, m = x.shape
    npr = c_q.shape[0]

    def step(acc, a):
        ik, kp, c_k = a
        fr = x[kp].reshape(nb, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        t_occ = c2[:, :nocc] @ fr[:nocc]
        t = t_occ + c2[:, nocc:] @ fr[nocc:]
        xl = jnp.conj(x[ik, :nl])
        con = lambda t_: jnp.einsum("msu,pmsu->pu", xl, t_.reshape(npr, nl, ns, m))
        return (acc[0] + con(t), acc[1] + con(t_occ)), None

    zb = jnp.zeros((npr, m), x.dtype)
    (b, bd), _ = lax.scan(step, (zb, zb), (jnp.arange(nk), kq_row, jnp.moveaxis(c_q, 1, 0)))
    return jnp.concatenate([b, bd])


def series_box(ctx):
    """N_j = 4 h_j + 3 (module docstring): the box that holds the series without aliasing, (3,) int."""
    return 4 * np.abs(np.asarray(ctx.store.g)).reshape(-1, 3).max(axis=0) + 3


def series_exact(ctx, kq=None):
    """(largest distance of k_[k+q] - k - q0 from an integer over the rows ``kq`` (default: all q), q0 (n_q, 3)).
    The series is exact only where the first is rounding (<= 1e-13)."""
    kv, kq = np.asarray(ctx.store.k), np.asarray(ctx.kq if kq is None else kq)
    q0 = kv[kq[:, 0]] - kv[0]
    dk = kv[kq] - kv[None] - q0[:, None, :]                                       # integers on an exact k grid
    return float(np.abs(dk - np.rint(dk)).max()), q0


def series_gain(ctx):
    """Size of the GEMMs of b per q in place_fast (n_k of P L x B x n_s M) over those of the series (2P x n_G x M),
    estimated before the setup with n_G = 8 times the plane waves of one wave function (NiO: 28632 against 29874)."""
    w = ctx.wfn
    return w.nk * ctx.nl * ctx.nb * w.ns / (2.0 * 8 * int(np.max(w.ngk)))


def probe_series(ctx, c, kq, tol=1e-14, chunk=2048):
    """Fourier series of the probe functions (module docstring).

    Parameters
    ----------
    c : (n_q, P, n_k, L, B) probe coefficients;  kq : (n_q, n_k) index of [k+q].
    tol : coefficients below ``tol`` times the largest one (for every q and probe) are dropped.

    Returns
    -------
    f : (n_q, 2P, n_G) complex, rows 0..P-1 for b_q and P..2P-1 for b^D_q (occupied right window);
    gq : (n_q, n_G, 3) float, q0 + G;  box : (3,) the N_j.
    """
    st = ctx.store
    nl, nocc, inv = ctx.nl, ctx.nocc, 1.0 / np.sqrt(ctx.wfn.n_r)
    box = series_box(ctx)
    grid = np.stack(np.meshgrid(*[np.arange(n) / n for n in box], indexing="ij"), -1).reshape(-1, 3)
    kq = np.asarray(kq)
    off, q0 = series_exact(ctx, kq)
    if off > 1e-13:                                   # measured: hBN k-points stored to 1e-9 give 8e-12 in b
        raise ValueError(f"probe_series: k_[k+q] - k differs from q0 + integer by {off:.1e} (k-points stored to few "
                         "digits): one series per q would carry an error in b; use place_fast.FastObjective")

    @jax.jit
    def at(pts, psi_g, kq_, c_):
        x = lax.map(lambda a: og._psi_points_one(a[0], a[1], a[2], pts, inv), psi_g)
        return lax.map(lambda a: _b_only(x, a[0], a[1], nl, nocc), (kq_, c_))     # (n_q, 2P, chunk)

    c, kq_d, psi_g = jnp.asarray(c), jnp.asarray(kq), (st.c, st.g, st.k)
    vals = np.empty((len(kq), 2 * c.shape[1], len(grid)), complex)
    for i0 in range(0, len(grid), chunk):                                        # last chunk padded with its end
        p = grid[np.minimum(np.arange(i0, i0 + chunk), len(grid) - 1)]
        vals[:, :, i0:i0 + chunk] = np.asarray(at(p, psi_g, kq_d, c))[:, :, :len(grid) - i0]
    vals *= np.exp(-2j * np.pi * (q0 @ grid.T))[:, None, :]                       # the periodic part
    f = np.fft.fftn(vals.reshape(vals.shape[:2] + tuple(box)), axes=(2, 3, 4)).reshape(vals.shape) / len(grid)
    gint = np.stack(np.meshgrid(*[np.fft.fftfreq(n, 1.0 / n) for n in box], indexing="ij"), -1).reshape(-1, 3)
    amp = np.abs(f).max(axis=(0, 1))
    keep = amp > tol * amp.max()
    return np.ascontiguousarray(f[:, :, keep]), q0[:, None, :] + gint[keep][None], box


def device_value_and_grad(pts, psi_g, kq, kinv, f, gq, w, wv, wx, nl, nocc, lam_rel, inv_sqrt_n):
    """As place_fast.device_value_and_grad with f (n_q, 2P, n_G), gq (n_q, n_G, 3) in place of c."""
    x = lax.map(lambda a: og._psi_points_one(a[0], a[1], a[2], pts, inv_sqrt_n), psi_g)
    grams = lax.map(lambda x_k: pf._gram3(x_k, nl, nocc), x)
    gl, gr, go = grams
    nk, nb, ns, m = x.shape
    zero3, z2 = jnp.zeros(3, pts.dtype), jnp.zeros((m, m), x.dtype)

    def one_q(grad, a):
        kq_row, f_q, gq_q, w_q = a
        pair = lambda acc, b: ((acc[0] + pf._pair(gl[b[0]], gr[b[1]], ns, m),
                                acc[1] + pf._pair(gl[b[0]], go[b[1]], ns, m)), None)
        (g, gd), _ = lax.scan(pair, (z2, z2), (jnp.arange(nk), kq_row))
        npr = f_q.shape[0] // 2
        b2 = og._psi_points_one(f_q[:, None, :], gq_q, zero3, pts, 1.0)[:, 0, :]          # (2P, M)
        cap_v, cap_x, q, qd, bb, bdb = pf._solve_adjoint(g, gd, b2[:npr], b2[npr:], w_q * wv, w_q * wx, lam_rel)
        bar = jnp.concatenate([bb, bdb])[:, None, :]
        return grad + pf._pull_psi_one(f_q[:, None, :], gq_q, zero3, pts, bar, 1.0), (w_q * cap_v, w_q * cap_x, q, qd)

    grad_b, (cv, cx, q_all, qd_all) = lax.scan(one_q, jnp.zeros_like(pts), (kq, f, gq, w))
    grad = pf._gram_adjoint_pull(pts, psi_g, x, grams, jnp.zeros_like(x), q_all, qd_all, kq, kinv, nl, nocc, inv_sqrt_n)
    return jnp.sum(cv), jnp.sum(cx), grad + grad_b


def compile_value_and_grad(mesh, nl, nocc, lam_rel, inv_sqrt_n):
    """The jitted mesh program (pts, psi_g, kq, kinv, f, gq, w, wv, wx) -> (cap_v, cap_x, grad (M, 3)); q sharded."""
    axes = tuple(mesh.axis_names)
    rep, by_q = pf.PartitionSpec(), pf.PartitionSpec(axes)

    def body(pts, psi_g, kq, kinv, f, gq, w, wv, wx):
        cv, cx, grad = device_value_and_grad(pts, psi_g, kq, kinv, f, gq, w, wv, wx, nl, nocc, lam_rel, inv_sqrt_n)
        return lax.psum(cv, axes), lax.psum(cx, axes), lax.psum(grad, axes)

    return jax.jit(pf.shard_map(body, mesh=mesh, in_specs=(rep, (rep, rep, rep), by_q, by_q, by_q, by_q, by_q, rep, rep),
                                out_specs=(rep, rep, rep), check_vma=False))


class SeriesObjective(pf.FastObjective):
    """place_fast.FastObjective with b from the probe series; same constructor plus ``tol`` of ``probe_series``.

    ``t_setup``: seconds of the last series setup (once per probe set);  ``n_g``: series length;  ``box``: N_j.
    """

    def __init__(self, ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None, tol=1e-14):
        super().__init__(ctx, probes, lam_rel, occ_weight, star, time_reversal, mesh)
        self._prog = compile_value_and_grad(self.mesh, ctx.nl, ctx.nocc, lam_rel, 1.0 / np.sqrt(ctx.wfn.n_r))
        self._tol, self.t_setup = tol, 0.0

    def _q_args(self):
        if self._q_key != id(self.probes.c):
            t0 = time.time()
            (kq, kinv, c, w), _ = super()._q_args()
            f, gq, self.box = probe_series(self.ctx, np.asarray(c), np.asarray(kq), self._tol)
            self._q = (kq, kinv) + tuple(pf.device_put_process_local(a, self._by_q) for a in (f, gq)) + (w,)
            self.t_setup, self.n_g = time.time() - t0, f.shape[2]
        return self._q, self._norm
