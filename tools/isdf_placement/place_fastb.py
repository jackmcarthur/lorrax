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
from jax.sharding import NamedSharding, PartitionSpec as PS

from common.fft_helpers import local_fftn3, local_ifftn3

import offgrid_lib as og
import place_fast as pf
import place_probes_fast as ppf

_SERIES_KERNELS = {}


def series_box(ctx):
    """Smooth ``N_j >= 4 h_j + 3`` (module docstring): the box that holds the series without aliasing, (3,) int."""
    raw = 4 * np.abs(np.asarray(ctx.store.g)).reshape(-1, 3).max(axis=0) + 3
    return np.array([ppf._smooth(int(x)) for x in raw], dtype=int)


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


def _series_kernel(mesh, box, nl, nb, nocc, ns, npr, inv_sqrt_n):
    """Cached sharded GPU-IFFT kernel computing full-box Fourier coefficients ``f (nq_pad, 2P, N_box)`` per q."""
    axes = tuple(mesh.axis_names)
    key = (tuple(mesh.devices.flat), axes, tuple(box), nl, nb, nocc, ns, npr, float(inv_sqrt_n))
    if key in _SERIES_KERNELS:
        return _SERIES_KERNELS[key]
    n1, n2, n3 = (int(x) for x in box)
    n_box = n1 * n2 * n3
    s23 = n2 * n3
    scale = n_box * inv_sqrt_n
    b_blk = 128

    def body(c_psi, flat_g, kq, g0, c_q):
        nk = c_psi.shape[0]
        i1_grid = jnp.arange(n1, dtype=jnp.float64) / n1
        i2_grid = jnp.arange(n2, dtype=jnp.float64) / n2
        i3_grid = jnp.arange(n3, dtype=jnp.float64) / n3

        def ifft_bands(cg, fg):
            bc = cg.shape[0]
            scat = jnp.zeros((bc, ns, n_box), cg.dtype).at[:, :, fg].add(cg)
            return local_ifftn3(scat.reshape(bc, ns, n1, n2, n3)) * scale

        def one_q(qa):
            kq_row, g0_row, c_qk = qa

            def one_k(acc, ka):
                ik, kp, g0_k, c_k = ka
                u_l = jnp.transpose(ifft_bands(c_psi[ik, :nl], flat_g[ik]).reshape(nl, ns, n1, s23), (2, 0, 1, 3))
                c2 = c_k.reshape(npr * nl, nb)
                fg_r = flat_g[kp]

                def accum_span(b0, b1):
                    out = jnp.zeros((npr, n1, s23), c_psi.dtype)
                    for s0 in range(b0, b1, b_blk):
                        s1 = min(s0 + b_blk, b1)
                        u_r = jnp.transpose(
                            ifft_bands(c_psi[kp, s0:s1], fg_r).reshape(s1 - s0, ns, n1, s23), (2, 0, 1, 3))
                        cb = c2[:, s0:s1]

                        def one_slab(sl):
                            ul_s, ur_s = sl
                            t = (cb @ ur_s.reshape(s1 - s0, ns * s23)).reshape(npr, nl, ns, s23)
                            return jnp.einsum("msu,pmsu->pu", jnp.conj(ul_s), t)

                        out = out + jnp.transpose(lax.map(one_slab, (u_l, u_r)), (1, 0, 2))
                    return out

                bd_k = accum_span(0, nocc)
                b_k = bd_k + accum_span(nocc, nb) if nb > nocc else bd_k
                p1 = jnp.exp((2j * jnp.pi) * g0_k[0] * i1_grid)
                p2 = jnp.exp((2j * jnp.pi) * g0_k[1] * i2_grid)
                p3 = jnp.exp((2j * jnp.pi) * g0_k[2] * i3_grid)
                ph = (p1[:, None, None] * p2[None, :, None] * p3[None, None, :]).reshape(1, n1, s23)
                return (acc[0] + b_k * ph, acc[1] + bd_k * ph), None

            z = jnp.zeros((npr, n1, s23), c_psi.dtype)
            (vb, vbd), _ = lax.scan(one_k, (z, z), (jnp.arange(nk), kq_row, g0_row, c_qk))
            vals_q = jnp.concatenate([vb, vbd], axis=0).reshape(2 * npr, n1, n2, n3)
            return local_fftn3(vals_q).reshape(2 * npr, n_box) / n_box

        return lax.map(one_q, (kq, g0, c_q))

    rep, by_q = PS(), PS(axes)
    fn = jax.jit(pf.shard_map(body, mesh=mesh, in_specs=(rep, rep, by_q, by_q, by_q), out_specs=by_q, check_vma=False))
    _SERIES_KERNELS[key] = fn
    return fn


def _probe_series_factored(ctx, c, kq, tol=1e-14, mesh=None, c_psi_rep=None):
    """GPU-IFFT mesh-sharded Fourier series returning ``(f (nq, 2P, n_G), gint (n_G, 3) int32, q0 (nq, 3), box)``."""
    st = ctx.store
    nl, nb, nocc, ns = ctx.nl, ctx.nb, ctx.nocc, ctx.wfn.ns
    inv = 1.0 / np.sqrt(ctx.wfn.n_r)
    box = series_box(ctx)
    kq = np.asarray(kq, np.int32)
    off, q0 = series_exact(ctx, kq)
    if off > 1e-13:                                   # measured: hBN k-points stored to 1e-9 give 8e-12 in b
        raise ValueError(f"probe_series: k_[k+q] - k differs from q0 + integer by {off:.1e} (k-points stored to few "
                         "digits): one series per q would carry an error in b; use place_fast.FastObjective")
    kv = np.asarray(st.k)
    g0 = np.rint(kv[kq] - kv[None] - q0[:, None, :]).astype(np.int32)
    mesh = pf.default_mesh() if mesh is None else mesh
    n_dev = int(np.prod([mesh.shape[a] for a in mesh.axis_names]))
    rep = NamedSharding(mesh, PS())
    by_q = NamedSharding(mesh, PS(tuple(mesh.axis_names)))
    nq, npr = c.shape[0], c.shape[1]
    pad = (-nq) % n_dev
    idx_p = np.concatenate([np.arange(nq), np.zeros(pad, dtype=np.int32)])
    c_kf = jnp.moveaxis(c if pad == 0 else c[jnp.asarray(idx_p)], 2, 1)
    c_psi = pf.device_put_process_local(st.c, rep) if c_psi_rep is None else c_psi_rep
    flat_g = pf.device_put_process_local(ppf._flat(np.asarray(st.g, np.int64), box), rep)
    kq_d = pf.device_put_process_local(kq[idx_p], by_q)
    g0_d = pf.device_put_process_local(g0[idx_p], by_q)
    c_d = pf.device_put_process_local(c_kf, by_q)
    fn = _series_kernel(mesh, tuple(int(x) for x in box), nl, nb, nocc, ns, npr, inv)
    f_box = fn(c_psi, flat_g, kq_d, g0_d, c_d)[:nq]
    amp = np.asarray(jnp.max(jnp.abs(f_box), axis=(0, 1)))
    keep = np.flatnonzero(amp > tol * amp.max())
    f_sel = f_box[:, :, jnp.asarray(keep)]
    if len(mesh.local_devices) < n_dev:
        from jax.experimental.multihost_utils import process_allgather
        f_sel = process_allgather(f_sel, tiled=True)
    f_keep = np.ascontiguousarray(np.asarray(f_sel))
    gint = np.stack(np.meshgrid(*[np.fft.fftfreq(int(n), 1.0 / int(n)) for n in box], indexing="ij"), -1).reshape(-1, 3)
    gint_keep = np.rint(gint[keep]).astype(np.int32)
    return f_keep, gint_keep, q0, box


def probe_series(ctx, c, kq, tol=1e-14, chunk=2048, mesh=None):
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
    del chunk
    f_keep, gint_keep, q0, box = _probe_series_factored(ctx, jnp.asarray(c), kq, tol=tol, mesh=mesh)
    return f_keep, q0[:, None, :] + gint_keep.astype(float)[None], box


def _pair_chunk_size(nk, ns, m, itemsize, budget_bytes):
    """Roofline byte-driven k-chunk size for fused pair-Gram contraction (generalizes to CUDA/ROCm/CPU).

    Batches k when each (ns*M)^2 Gram is small (launch-bound, cutting kernel launches by up to nk*2x),
    and streams fused k=1 (zero gather copy, reading gl once for both gr and go) once per-k matrices
    already saturate GPU HBM bandwidth.
    """
    bytes_per_k = max(1, int(itemsize) * (int(ns) * int(m)) ** 2)
    chunk_budget = max(32 << 20, int(budget_bytes) // 256)
    k_max = max(1, min(int(nk), chunk_budget // (2 * bytes_per_k)))
    if k_max >= nk:
        return int(nk)
    if k_max == 1:
        return 1
    n_chunks = -(-int(nk) // k_max)
    return max(1, min(k_max, -(-int(nk) // n_chunks)))


def _pair_sum_chunked(grams, kq_row, ns, m, k_blk):
    """Compute (G_q, G^D_q) = sum_k (pair(gl[k], gr[kq[k]]), pair(gl[k], go[kq[k]])).

    Accepts stacked ``grams (nk, 3, nsm, nsm)`` (or 3-tuple). Fuses gr and go into a single reduction so
    ``gl`` is read once (25% less HBM traffic) and batches ``k_blk`` k-points when launch-bound.
    """
    g_all = pf._grams_as_stack(grams)
    nk = g_all.shape[0]
    z2 = jnp.zeros((2, m, m), g_all.dtype)

    if k_blk <= 1:
        def step1(acc, a):
            ik, kp = a
            return acc + pf._pair_both(g_all[ik, 0], g_all[kp, 1:], ns, m), None

        g2, _ = lax.scan(step1, z2, (jnp.arange(nk), kq_row))
        return g2[0], g2[1]

    def reduce_chunk(gl_c, kp_c):
        cgl = jnp.conj(gl_c.reshape(-1, 1, ns, m, ns, m))
        gr_go = g_all[kp_c, 1:].reshape(-1, 2, ns, m, ns, m)
        return jnp.sum(cgl * gr_go, axis=(0, 2, 4))

    if k_blk >= nk:
        g2 = reduce_chunk(g_all[:, 0], kq_row)
        return g2[0], g2[1]

    n_full = nk // k_blk
    rem = nk - n_full * k_blk
    if n_full > 0:
        gl_blocks = g_all[:n_full * k_blk, 0].reshape(n_full, k_blk, ns * m, ns * m)
        kp_blocks = kq_row[:n_full * k_blk].reshape(n_full, k_blk)

        def step(acc, blk):
            return acc + reduce_chunk(blk[0], blk[1]), None

        g2, _ = lax.scan(step, z2, (gl_blocks, kp_blocks))
    else:
        g2 = z2
    if rem > 0:
        g2 = g2 + reduce_chunk(g_all[n_full * k_blk:, 0], kq_row[n_full * k_blk:])
    return g2[0], g2[1]


def _series_q_loop(pts, grams, kq, f, q0, gint, w, wv, wx, lam_rel, gs_bounds, rank_budget_bytes=None):
    """Per-q loop of SeriesObjective: fused chunked/vectorized pair Grams + factored probe series b & grad_b."""
    g_all = pf._grams_as_stack(grams)
    nk = g_all.shape[0]
    m = pts.shape[0]
    ns = g_all.shape[2] // m
    budget = (1 << 34) if rank_budget_bytes is None else int(rank_budget_bytes)
    k_blk = _pair_chunk_size(nk, ns, m, jnp.dtype(g_all.dtype).itemsize, budget)
    gint_f = gint.astype(pts.dtype)
    if gs_bounds is not None:
        tables_s = og._phase_tables_1d(pts, gs_bounds)
        hs0, hs1, hs2 = gs_bounds
        ph_base = tables_s[0][gint[:, 0] + hs0] * tables_s[1][gint[:, 1] + hs1] * tables_s[2][gint[:, 2] + hs2]
    else:
        ph_base = jnp.exp((2j * jnp.pi) * (gint_f @ pts.T))
    eq0 = jnp.exp((2j * jnp.pi) * (q0 @ pts.T))                                     # (n_q_local, M)

    def one_q(grad, a):
        kq_row, f_q, q0_q, eq_q, w_q = a
        g, gd = _pair_sum_chunked(g_all, kq_row, ns, m, k_blk)
        npr = f_q.shape[0] // 2
        b2 = (f_q @ ph_base) * eq_q[None, :]                                        # (2P, M)
        cap_v, cap_x, q, qd, bb, bdb = pf._solve_adjoint(g, gd, b2[:npr], b2[npr:], w_q * wv, w_q * wx, lam_rel)
        bar = jnp.concatenate([bb, bdb])                                            # (2P, M)
        w_g = f_q.T @ (jnp.conj(bar) * eq_q[None, :])                               # (n_G, M)
        grad_g = (-2.0 * jnp.pi) * (jnp.imag(ph_base * w_g).T @ gint_f)
        grad_q0 = (-2.0 * jnp.pi) * jnp.imag(jnp.sum(jnp.conj(bar) * b2, axis=0))[:, None] * q0_q[None, :]
        return grad + grad_g + grad_q0, (w_q * cap_v, w_q * cap_x, jnp.stack([q, qd], axis=0))

    if kq.shape[0] == 1:
        grad_b, (cv0, cx0, qqd0) = one_q(jnp.zeros_like(pts), (kq[0], f[0], q0[0], eq0[0], w[0]))
        return grad_b, (cv0[None], cx0[None], qqd0[None])
    return lax.scan(one_q, jnp.zeros_like(pts), (kq, f, q0, eq0, w))


def device_value_and_grad(pts, psi_g, kq, kinv, f, q0, gint, w, wv, wx, nl, nocc, lam_rel, inv_sqrt_n,
                          g_bounds=None, gs_bounds=None, rank_budget_bytes=None):
    """Single-device value and gradient with factored probe series ``f (n_q, 2P, n_G)``, ``q0 (n_q, 3)``,
    shared integer ``gint (n_G, 3)``."""
    x, tables, ek = pf._eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=g_bounds)
    grams = lax.map(lambda x_k: pf._gram3_stack(x_k, nl, nocc), x)
    grad_b, (cv, cx, qqd_all) = _series_q_loop(
        pts, grams, kq, f, q0, gint, w, wv, wx, lam_rel, gs_bounds, rank_budget_bytes=rank_budget_bytes)
    grad = pf._gram_adjoint_pull(pts, psi_g, x, grams, None, qqd_all, kq.T, kinv.T,
                                 nl, nocc, inv_sqrt_n, tables=tables, ek=ek, g_bounds=g_bounds)
    return jnp.sum(cv), jnp.sum(cx), grad + grad_b


def compile_value_and_grad(mesh, nk, nk_pad, nl, nocc, lam_rel, inv_sqrt_n, g_bounds=None, gs_bounds=None,
                           shard_mode="k", rank_budget_bytes=None):
    """The jitted mesh program -> (cap_v, cap_x, grad).

    shard_mode == "q": q-sharded fast-path (replicated psi_g, local x/grams, 1 packed psum collective).
        Signature: (pts, psi_g_rep, kq, kinv, f, q0, gint, w, wv, wx).
    shard_mode == "k": k+q-sharded path (k-sharded psi_g, 3 zero-copy packed collectives: grams all_gather,
        q/qd all_gather, output psum; no x all_gather needed).
        Signature: (pts, psi_g_k, kq, kq_t, kinv_t, f, q0, gint, w, wv, wx).
    """
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    c_axes = axes if n_dev > 1 else ()
    rep, by_all = pf.PartitionSpec(), pf.PartitionSpec(axes)
    budget = pf._rank_hbm_budget_bytes(mesh) if rank_budget_bytes is None else int(rank_budget_bytes)

    if shard_mode == "q":
        def body_q(pts, psi_g, kq, kinv, f, q0, gint, w, wv, wx):
            x, tables, ek = pf._eval_psi_all(psi_g, pts, inv_sqrt_n, g_bounds=g_bounds)
            grams = lax.map(lambda x_k: pf._gram3_stack(x_k, nl, nocc), x)
            grad_b, (cv, cx, qqd_all) = _series_q_loop(
                pts, grams, kq, f, q0, gint, w, wv, wx, lam_rel, gs_bounds, rank_budget_bytes=budget)
            grad_k = pf._gram_adjoint_pull(
                pts, psi_g, x, grams, None, qqd_all, kq.T, kinv.T,
                nl, nocc, inv_sqrt_n, tables=tables, ek=ek, g_bounds=g_bounds)
            return pf._pack_psum_outputs(jnp.sum(cv), jnp.sum(cx), grad_k + grad_b, c_axes)

        return jax.jit(pf.shard_map(
            body_q, mesh=mesh,
            in_specs=(rep, (rep, rep, rep), by_all, by_all, by_all, by_all, rep, by_all, rep, rep),
            out_specs=(rep, rep, rep), check_vma=False))

    if shard_mode != "k":
        raise ValueError(f"unknown shard_mode={shard_mode!r}; expected 'q' or 'k'")

    def body_k(pts, psi_g_loc, kq, kq_t_loc, kinv_t_loc, f, q0, gint, w, wv, wx):
        x_loc, tables, ek_loc, _, grams = pf._k_forward_gather(
            pts, psi_g_loc, nk, nl, nocc, inv_sqrt_n, g_bounds, c_axes, need_x=False)
        grad_b, (cv, cx, qqd_all) = _series_q_loop(
            pts, grams, kq, f, q0, gint, w, wv, wx, lam_rel, gs_bounds, rank_budget_bytes=budget)
        grad_k = pf._k_backward_pull(pts, psi_g_loc, x_loc, grams, None, qqd_all, kq_t_loc, kinv_t_loc,
                                     nk, nk_pad, nl, nocc, inv_sqrt_n, tables, ek_loc, g_bounds, c_axes)
        return pf._pack_psum_outputs(jnp.sum(cv), jnp.sum(cx), grad_k + grad_b, c_axes)

    return jax.jit(pf.shard_map(
        body_k, mesh=mesh,
        in_specs=(rep, (by_all, by_all, by_all), by_all, by_all, by_all, by_all, by_all, rep, by_all, rep, rep),
        out_specs=(rep, rep, rep), check_vma=False))


class SeriesObjective(pf.FastObjective):
    """place_fast.FastObjective with b from the probe series; same constructor plus ``tol`` of ``probe_series``.

    ``t_setup``: seconds of the last series setup (once per probe set);  ``n_g``: series length;  ``box``: N_j.
    """

    def __init__(self, ctx, probes, lam_rel=1e-9, occ_weight=0.5, star=False, time_reversal=False, mesh=None,
                 tol=1e-14, shard_mode="auto"):
        self._tol, self.t_setup = tol, 0.0
        self._gs_bounds = None
        super().__init__(ctx, probes, lam_rel, occ_weight, star, time_reversal, mesh, shard_mode=shard_mode)

    def _build_prog(self):
        return None                                                                 # compiled once gs_bounds is known

    def _q_args(self):
        p = self.probes
        if self._q_key != id(p.c):
            t0 = time.time()
            sel, _, pad, w, w_p, kq_p, kinv_p, kq_t, kinv_t, self._norm = self._select_q()
            mode = self._choose_shard_mode(len(sel))
            self._set_shard_mode(mode)
            kq_sel = np.asarray(self.ctx.kq)[np.asarray(p.qs)[sel]].astype(np.int32)
            c_sel = p.c if np.array_equal(sel, np.arange(len(p.qs))) else p.c[jnp.asarray(sel)]
            c_psi_rep = self._psi_g[0] if mode == "q" else None
            f, gint, q0, self.box = _probe_series_factored(
                self.ctx, c_sel, kq_sel, tol=self._tol, mesh=self.mesh, c_psi_rep=c_psi_rep)
            gs_bounds = og._g_bounds(gint)
            if self._prog is None or gs_bounds != self._gs_bounds:
                self._gs_bounds = gs_bounds
                self._prog = compile_value_and_grad(
                    self.mesh, self._nk, self._nk_pad, self.ctx.nl, self.ctx.nocc,
                    self._lam_rel, self._inv_sqrt_n, g_bounds=self._g_bounds, gs_bounds=gs_bounds,
                    shard_mode=mode, rank_budget_bytes=self._rank_budget_bytes)
            if pad:
                f = np.concatenate([f, np.repeat(f[:1], pad, axis=0)], axis=0)
                q0 = np.concatenate([q0, np.repeat(q0[:1], pad, axis=0)], axis=0)
            if mode == "q":
                self._q = (
                    pf.device_put_process_local(kq_p, self._by_q),
                    pf.device_put_process_local(kinv_p, self._by_q),
                    pf.device_put_process_local(f, self._by_q),
                    pf.device_put_process_local(q0, self._by_q),
                    pf.device_put_process_local(gint, self._rep),
                    pf.device_put_process_local(w_p, self._by_q),
                )
            else:
                self._q = (
                    pf.device_put_process_local(kq_p, self._by_q),
                    pf.device_put_process_local(kq_t, self._by_q),
                    pf.device_put_process_local(kinv_t, self._by_q),
                    pf.device_put_process_local(f, self._by_q),
                    pf.device_put_process_local(q0, self._by_q),
                    pf.device_put_process_local(gint, self._rep),
                    pf.device_put_process_local(w_p, self._by_q),
                )
            self.q_used, self.q_weight, self._q_key = np.asarray(p.qs)[sel], w[sel], id(p.c)
            self.t_setup, self.n_g = time.time() - t0, f.shape[2]
        return self._q, self._norm
