"""Value and gradient of the Coulomb placement objective ``J`` of an ISDF point set: one mesh program.

For points ``u_mu = rows_mu / lattice`` (crystal, dimensionless), ``mu < N``, and the probe couplings
``c[q, p, k, m, n]`` of ``centroid.refine_probes`` (Eq. 6: ``sum_p c_p c_p^dag`` estimates ``V_q = Z_q^dag v_q Z_q``)
this module computes, per call,

    J   = 1/2 (J_v + J_x)                                                                   (Eq. 5)
    J_v = 1 - sum_qp w_q b^dag (G_q + lambda_q)^-1 b / sum_qp w_q |c|^2                     (Eq. 3 via Eq. 7)
    J_x = 1 - sum_qp w_q [2 Re a^dag b_D - a^dag G_D a] / sum_qp w_q |D c|^2,  a = (G_q + lambda_q)^-1 b   (Eq. 4)
    lambda_q = ridge_rel tr(G_q) / N

and ``dJ/du (N, 3)``, with (spin index ``s`` summed wherever it appears)

    X[k, n, s, mu] = exp(2 pi i k.u_mu) sum_G psi[k, n, s, G] exp(2 pi i G.u_mu)    psi at the points: A2's
                     ``common.gvec_fft_box.lattice_phase_tile`` (exact integer residues) times psi(G);
                     no second evaluator
    C_q[mu, (k m n)] = conj(X[k, m, mu]) X[k+q, n, mu]           pair densities at the points, m in left, n in right
    G_q = C_q C_q^dag,  G_D = C_q D C_q^dag,  b[mu, p] = sum_P C_q[mu, P] c[q, p, P],  b_D the same on D c,

``D`` the projector on pairs whose right band is occupied (band index < ``n_occ``).  ``G_q`` is formed from the band
Grams ``A^W[k] = F_k[:, W] F_k[:, W]^dag`` (``F_k[(s mu), n] = X[k, n, s, mu]``) of the left, right and occupied
windows, each a sum of the Grams of the disjoint band segments cut at the window edges (``_gram_windows``), as
``G_q[mu, nu] = sum_k sum_ss' conj(A^L[k])[s mu, s' nu] A^R[k+q][s mu, s' nu]`` (``_pair``).  The gradient is the
hand-written adjoint of the speed campaign (``tools/isdf_placement/place_fast.py`` of
``claude/isdf-placement-fast-20261203`` b89efcc33, checked there against tape and staged references): the
cotangents of the solve (``_solve_adjoint``), of ``b`` (``_b_adjoint``), of the band Grams (``_gram_adjoint_pull``)
and of the phase tile (``_pull_psi_one``, ``d/du`` multiplies by ``2 pi i (k + G)``).  Adjoint convention:
``dS = Re sum conj(bar) d(array)``.

Distribution (one rank per GPU, step 1 of the design, ``notes/B_DESIGN.md`` 3.5): one jitted ``shard_map`` over ALL
mesh axes by name.  The q axis of ``couplings``, ``kq``, ``q_weight`` is sharded over ``mesh.axis_names`` (padded to
a multiple of the device count with weight-0 copies of the first q, on the mesh); ``rows`` and psi(G) are replicated;
each device evaluates X, the band Grams and their adjoint itself (they do not depend on q) and its q, and the sums
over q are ``ordered_psum`` (terms added in rank order, so every rank holds bitwise the same J and gradient).  psi(G)
of the windows is pulled ONCE per problem through ``io_callback(read_psi_G)`` by a setup ``shard_map`` and kept
device-resident (``_resident``); it reaches the program as that device array, never as a host array and never as a
closure constant (replicated: the known deviation of step 1, 0.55 GB per card on NiO).  The replicated results are
read from this rank's own copy (``addressable_data(0)``): no gather.  Known cost of step 1: every device repeats the
q-independent stages and holds the three Gram stacks ``3 n_k (n_s N)^2`` complex128 (NiO 2112 points: 2.3 GB each);
step 2 (k-sharded hoisted stages, ``make_flat_k_fft`` for the pair Grams) is designed in ``B_DESIGN.md`` 3.5 and not
built.

``RIDGE_REL = 1e-9``: TUNED BY NOTHING; inherited from the prototype's objective.  It keeps the Cholesky of
``G_q + lambda_q`` defined at rounding level; whether it should be the regularisation of the production zeta fit
(``common/rank_criterion.py``) is the owner's call (``B_DESIGN.md`` section 12).
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import io_callback
from jax.sharding import NamedSharding, PartitionSpec

from common.collectives import device_put_process_local, ordered_psum
from common.gvec_fft_box import lattice_phase_tile

RIDGE_REL = 1e-9    # lambda_q = RIDGE_REL tr(G_q) / N; status in the module docstring


class RefineProblem(NamedTuple):
    """Everything the objective needs besides the points (shapes: ``n_k`` k, ``n_q`` q, ``P`` probes per q).

    read_psi_G : host ``k -> (n_band, n_s, n_G) complex128``, pad slots 0, band axis = hull of the two windows,
        normalised to ``sum_G |c|^2 = 1``; called behind ``io_callback`` once per k per problem.
    miller (n_k, n_G, 3) int32 signed Miller indices;  live (n_k, n_G) bool.
    kpts (n_k, 3) float64 crystal: the exact grid nodes;  kq (n_q, n_k) int32 index of ``k + q``.
    couplings : (n_q, P, n_k, L, B) complex128 (Eq. 6), numpy or a jax array on the mesh; None for a problem used
        only by ``refine_probes.project_probes``.
    q_weight (n_q,) float64 star multiplicities (ones on the full grid).
    left, right : half-open band windows ``[lo, hi)`` on the band axis of ``read_psi_G``; ``L``, ``B`` their sizes.
    n_occ : right bands with index ``< n_occ`` are occupied (the projector ``D`` of ``J_x``).
    ridge_rel : ``lambda_q = ridge_rel tr(G_q) / N`` (``RIDGE_REL``).
    """
    read_psi_G: Callable[[int], np.ndarray]
    miller: np.ndarray
    live: np.ndarray
    kpts: np.ndarray
    kq: np.ndarray
    couplings: object
    q_weight: np.ndarray
    left: tuple
    right: tuple
    n_occ: int
    ridge_rel: float = RIDGE_REL


class RefineValue(NamedTuple):
    """``value`` J (Eq. 5), ``j_v`` (Eq. 3), ``j_x`` (Eq. 4): floats, dimensionless; ``grad (N, 3) float64`` dJ/du
    (crystal), the same on every rank."""
    value: float
    j_v: float
    j_x: float
    grad: np.ndarray


# ── window bookkeeping (static) ──────────────────────────────────────────────────────────────────────────────────────
def _windows(left, right, n_occ):
    """Segments ``[(lo, hi, in_L, in_R, in_O)]`` cut at the window edges, and the occupied count of the right window.

    The occupied window is ``O = [r0, o1)``, ``o1 = clip(n_occ, r0, r1)``.  Only segments inside ``L | R`` are kept.
    """
    (l0, l1), (r0, r1) = (int(a) for a in left), (int(a) for a in right)
    o1 = min(max(int(n_occ), r0), r1)
    edges = sorted({l0, l1, r0, r1, o1})
    segs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        flags = (l0 <= lo and hi <= l1, r0 <= lo and hi <= r1, r0 <= lo and hi <= o1)
        if hi > lo and (flags[0] or flags[1]):
            segs.append((lo, hi) + flags)
    return tuple(segs), o1 - r0


def _flat(y):
    """``(n, s, N) -> F ((s N), n)``."""
    return jnp.transpose(y, (1, 2, 0)).reshape(y.shape[1] * y.shape[2], y.shape[0])


def _gram_windows(x_k, segs):
    """``A^L, A^R, A^O`` of one k, each ``((n_s N), (n_s N))``, as sums of the Grams of the band segments.

    ``x_k (n_band, n_s, N)``; ``A^W = F[:, W] F[:, W]^dag`` with ``F = _flat(x_k)``.
    """
    f = _flat(x_k)
    out = [jnp.zeros((f.shape[0], f.shape[0]), f.dtype) for _ in range(3)]
    for lo, hi, *flags in segs:
        a = f[:, lo:hi]
        s = a @ jnp.conj(a.T)
        out = [o + s if on else o for o, on in zip(out, flags)]
    return tuple(out)


def _pair(a, b, ns, m):
    """``pair(a, b)[mu, nu] = sum_ss' conj(a[s mu, s' nu]) b[s mu, s' nu]`` -> ``(N, N)``."""
    return jnp.sum((jnp.conj(a) * b).reshape(ns, m, ns, m), axis=(0, 2))


# ── per-q forward and adjoint ────────────────────────────────────────────────────────────────────────────────────────
def _q_forward(x, grams, kq_row, c_q, left, right, no):
    """``G_q, G_D (N, N)``, ``b, b_D (P, N)`` and the kept ``T, T_D (n_k, P, L, n_s, N)`` of one q.

    ``x (n_k, n_band, n_s, N)``; ``grams`` = three ``(n_k, (n_s N), (n_s N))`` stacks; ``kq_row (n_k,)``;
    ``c_q (P, n_k, L, B)``.  ``T[p, m] = sum_n c[p, k, m, n] X[k+q, r0 + n]``, split at the occupied count ``no``.
    """
    gl, gr, go = grams
    nk, _, ns, m = x.shape
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    npr = c_q.shape[0]

    def step(acc, a):
        ik, kp, c_k = a
        fr = x[kp, r0:r1].reshape(nb, ns * m)
        c2 = c_k.reshape(npr * nl, nb)
        t_occ = c2[:, :no] @ fr[:no]
        t = (t_occ + c2[:, no:] @ fr[no:]).reshape(npr, nl, ns, m)
        t_occ = t_occ.reshape(npr, nl, ns, m)
        xl = jnp.conj(x[ik, l0:l1])
        g, gd, b, bd = acc
        acc = (g + _pair(gl[ik], gr[kp], ns, m), gd + _pair(gl[ik], go[kp], ns, m),
               b + jnp.einsum("msu,pmsu->pu", xl, t), bd + jnp.einsum("msu,pmsu->pu", xl, t_occ))
        return acc, (t, t_occ)

    z2, zb = jnp.zeros((m, m), x.dtype), jnp.zeros((npr, m), x.dtype)
    (g, gd, b, bd), (t, t_occ) = lax.scan(step, (z2, z2, zb, zb), (jnp.arange(nk), kq_row, jnp.moveaxis(c_q, 1, 0)))
    return g, gd, b, bd, t, t_occ


def _solve_adjoint(g, gd, b, bd, wv, wx, ridge_rel):
    """``cap_v, cap_x`` of one q and the cotangents of ``S = wv cap_v + wx cap_x``.

    ``a = (G + lambda)^-1 b^T``, ``cap_v = tr b^dag a``, ``cap_x = 2 Re tr a^dag b_D - tr a^dag G_D a``,
    ``z = (G + lambda)^-1 (b_D - G_D a)``; ``Q = -wv a a^dag - wx (z a^dag + a z^dag) + (ridge_rel / N) tr[.] 1``,
    ``Q_D = -wx a a^dag``, ``Bb = 2 (wv a + wx z)``, ``Bd = 2 wx a``.
    Returns cap_v, cap_x, Q, Q_D (N, N), Bb, Bd (P, N).
    """
    m = g.shape[0]
    g = 0.5 * (g + jnp.conj(g.T))
    gd = 0.5 * (gd + jnp.conj(gd.T))
    lam = ridge_rel * jnp.real(jnp.trace(g)) / m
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
    q = q0 + (ridge_rel / m) * jnp.real(jnp.trace(q0)) * jnp.eye(m, dtype=g.dtype)
    return cap_v, cap_x, q, -wx * aa, (2 * (wv * a + wx * z)).T, (2 * wx * a).T


def _b_adjoint(xb, x, kq_row, c_q, t, t_occ, bb, bdb, left, right, no):
    """Add the cotangent of ``b, b_D`` (``bb, bdb (P, N)``) to ``xb (n_k, n_band, n_s, N)``; shapes as ``_q_forward``.
    """
    nk, _, ns, m = x.shape
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    npr = c_q.shape[0]

    def step(xb, a):
        ik, kp, c_k, t_k, to_k = a
        bar_l = jnp.einsum("pu,pmsu->msu", jnp.conj(bb), t_k) + jnp.einsum("pu,pmsu->msu", jnp.conj(bdb), to_k)
        xl = x[ik, l0:l1]
        y = (bb[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
        yd = (bdb[:, None, None, :] * xl[None]).reshape(npr * nl, ns * m)
        ch = jnp.conj(c_k.reshape(npr * nl, nb)).T
        bar_r = jnp.concatenate([ch[:no] @ (y + yd), ch[no:] @ y]).reshape(nb, ns, m)
        return xb.at[ik, l0:l1].add(bar_l).at[kp, r0:r1].add(bar_r), None

    xb, _ = lax.scan(step, xb, (jnp.arange(nk), kq_row, jnp.moveaxis(c_q, 1, 0), t, t_occ))
    return xb


# ── psi at the points and its pull-back ──────────────────────────────────────────────────────────────────────────────
def _bloch_tile(miller_k, live_k, kvec, rows, lattice):
    """``ph[G, mu] = exp(2 pi i (k + G).u_mu)`` (n_G, N): A2's integer-residue tile times the Bloch phase."""
    u = rows.astype(jnp.float64) / lattice.astype(jnp.float64)
    return lattice_phase_tile(miller_k, live_k, rows, lattice) * jnp.exp(2j * jnp.pi * (u @ kvec))[None, :]


def _psi_points(psi_k, ph):
    """``X[n, s, mu] = sum_G psi[n, s, G] ph[G, mu]``: ``psi_k (n_band, n_s, n_G)`` -> ``(n_band, n_s, N)``."""
    nb, ns, ng = psi_k.shape
    return (psi_k.reshape(nb * ns, ng) @ ph).reshape(nb, ns, -1)


def _pull_psi_one(psi_k, miller_k, kvec, ph, bar):
    """``grad[mu, j] = Re sum_ns conj(bar[n, s, mu]) dX[n, s, mu] / du_mu_j`` of one k: ``(N, 3)``.

    With ``W[G, mu] = sum_ns psi[n, s, G] conj(bar[n, s, mu])`` (one GEMM),
    ``grad[mu, j] = -2 pi sum_G (k + G)_j Im(ph[G, mu] W[G, mu])``.  Pad slots have ``ph = 0``.
    """
    gk = miller_k.astype(jnp.float64) + kvec[None, :]
    nb, ns, ng = psi_k.shape
    w = psi_k.reshape(nb * ns, ng).T @ jnp.conj(bar.reshape(nb * ns, -1))
    return -2.0 * jnp.pi * (jnp.imag(ph * w).T @ gk)


def _gram_adjoint_pull(rows, lattice, psi, x, grams, xb, q_all, qd_all, kq, kinv, segs):
    """``dS/du (N, 3)`` of this device's q: per k, the cotangents of the three band Grams from the ``Q_q``,
    their pull-back to ``Xbar_k`` (by segment), and the pull-back of ``Xbar_k`` through the phase tile.

    ``Abar^L_k = sum_q conj(Q_q) o A^R[k+q] + conj(Q_D,q) o A^O[k+q]``, ``Abar^R_k = sum_q Q_q o A^L[k-q]``,
    ``Abar^O_k = sum_q Q_D,q o A^L[k-q]`` (``o`` elementwise, Q broadcast over the spin blocks);
    ``Xbar_k[:, seg] += 2 (sum_{W containing seg} Abar^W_k) F_k[:, seg]`` (the Abar are Hermitian).
    ``psi = (psi (n_k, n_band, n_s, n_G), miller (n_k, n_G, 3), live (n_k, n_G), kpts (n_k, 3))``;
    ``q_all, qd_all (n_q_local, N, N)``; ``kq, kinv (n_q_local, n_k)`` indices of ``k+q`` and ``k-q``.
    """
    gl, gr, go = grams
    nk, nb, ns, m = x.shape
    r4 = lambda a: a.reshape(ns, m, ns, m)
    zero = jnp.zeros((ns, m, ns, m), x.dtype)

    def step(grad, a):
        psi_k, miller_k, live_k, kvec, x_k, xb_k, kq_col, kinv_col = a

        def acc(bars, b):
            q, qd, kp, km = b
            qe, qde, glm = q[None, :, None, :], qd[None, :, None, :], r4(gl[km])
            return (bars[0] + jnp.conj(qe) * r4(gr[kp]) + jnp.conj(qde) * r4(go[kp]),
                    bars[1] + qe * glm, bars[2] + qde * glm), None

        bars, _ = lax.scan(acc, (zero, zero, zero), (q_all, qd_all, kq_col, kinv_col))
        f = _flat(x_k)
        bar_x = xb_k
        for lo, hi, *flags in segs:
            tot = sum(bw for bw, on in zip(bars, flags) if on).reshape(ns * m, ns * m)
            bar_f = 2.0 * (tot @ f[:, lo:hi])                                         # ((s N), seg)
            bar_x = bar_x.at[lo:hi].add(jnp.transpose(bar_f.reshape(ns, m, hi - lo), (2, 0, 1)))
        ph = _bloch_tile(miller_k, live_k, kvec, rows, lattice)
        return grad + _pull_psi_one(psi_k, miller_k, kvec, ph, bar_x), None

    grad, _ = lax.scan(step, jnp.zeros((m, 3), jnp.float64), psi + (x, xb, kq.T, kinv.T))
    return grad


def _device_value_and_grad(rows, lattice, psi, kq, kinv, c, w, *, left, right, n_occ, ridge_rel, axes):
    """One device's part, summed over the mesh: ``(J, J_v, J_x, dJ/du (N, 3))`` replicated.

    ``rows (N, 3) int32``, ``lattice (3,) int32``, ``psi`` as ``_gram_adjoint_pull``: replicated.
    ``kq, kinv (n_q_local, n_k) int32``, ``c (n_q_local, P, n_k, L, B)``, ``w (n_q_local,)``: this device's q.
    """
    segs, no = _windows(left, right, n_occ)
    left, right = tuple(int(a) for a in left), tuple(int(a) for a in right)
    norm_v, norm_x = ordered_psum((jnp.sum(w * jnp.sum(jnp.abs(c) ** 2, axis=(1, 2, 3, 4))),
                                   jnp.sum(w * jnp.sum(jnp.abs(c[..., :no]) ** 2, axis=(1, 2, 3, 4)))), axes)
    wv, wx = -0.5 / norm_v, -0.5 / norm_x

    def points_one_k(a):
        psi_k, miller_k, live_k, kvec = a
        return _psi_points(psi_k, _bloch_tile(miller_k, live_k, kvec, rows, lattice))

    x = lax.map(points_one_k, psi)                                                     # (n_k, n_band, n_s, N)
    grams = lax.map(lambda x_k: _gram_windows(x_k, segs), x)

    def one_q(xb, a):
        kq_row, c_q, w_q = a
        g, gd, b, bd, t, t_occ = _q_forward(x, grams, kq_row, c_q, left, right, no)
        cap_v, cap_x, q, qd, bb, bdb = _solve_adjoint(g, gd, b, bd, w_q * wv, w_q * wx, ridge_rel)
        xb = _b_adjoint(xb, x, kq_row, c_q, t, t_occ, bb, bdb, left, right, no)
        return xb, (w_q * cap_v, w_q * cap_x, q, qd)

    xb, (cv, cx, q_all, qd_all) = lax.scan(one_q, jnp.zeros_like(x), (kq, c, w))
    grad = _gram_adjoint_pull(rows, lattice, psi, x, grams, xb, q_all, qd_all, kq, kinv, segs)
    cap_v, cap_x, grad = ordered_psum((jnp.sum(cv), jnp.sum(cx), grad), axes)
    j_v, j_x = 1.0 - cap_v / norm_v, 1.0 - cap_x / norm_x
    return 0.5 * (j_v + j_x), j_v, j_x, grad


def k_minus_q(kq) -> np.ndarray:
    """``kinv (n_q, n_k) int32``, ``kinv[q, k]`` = the index of ``k - q`` (``kq[q, kinv[q, k]] == k``).

    Refuses (``GATE refine_kq_table``) a ``kq (n_q, n_k)`` row that is not a permutation of the k points.
    """
    kq = np.asarray(kq, np.int64)
    kinv = np.argsort(kq, axis=1)
    if not np.array_equal(np.take_along_axis(kq, kinv, axis=1), np.broadcast_to(np.arange(kq.shape[1]), kq.shape)):
        bad = int(np.flatnonzero([len(set(r)) != len(r) or set(r) != set(range(len(r))) for r in kq.tolist()])[0])
        raise ValueError(f"GATE refine_kq_table: got kq[{bad}] = {kq[bad].tolist()}; want a permutation of the "
                         f"{kq.shape[1]} k points for every q; why: every k needs its partner k + q and k - q on the "
                         "full grid; fix: build kq from the exact grid nodes (refine_stage.grid_kpoints).")
    return kinv.astype(np.int32)


# ── the cached programs and device-resident inputs ───────────────────────────────────────────────────────────────────
_PROGRAMS: dict = {}     # (mesh, left, right, n_occ, ridge_rel) -> program; ('pad_q', mesh) -> q padding;
                         # jax caches each per (N, shapes)
_RESIDENT: dict = {}     # one entry: (id(read_psi_G), mesh) -> (read_psi_G, device-resident psi tuple)
_Q_SIDE: dict = {}       # one entry: (ids of couplings, kq, q_weight; mesh) -> (refs, q-sharded arrays)


def _program(mesh, left, right, n_occ, ridge_rel):
    """The jitted mesh program ``(rows, lattice, psi, kq, kinv, c, w) -> (J, J_v, J_x, grad)``, cached."""
    key = (mesh, tuple(left), tuple(right), int(n_occ), float(ridge_rel))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        rep, by_q = PartitionSpec(), PartitionSpec(axes)

        def body(rows, lattice, psi, kq, kinv, c, w):
            return _device_value_and_grad(rows, lattice, psi, kq, kinv, c, w, left=left, right=right,
                                          n_occ=n_occ, ridge_rel=ridge_rel, axes=axes)

        _PROGRAMS[key] = jax.jit(shard_map(
            body, mesh=mesh, in_specs=(rep, rep, (rep, rep, rep, rep), by_q, by_q, by_q, by_q),
            out_specs=(rep, rep, rep, rep), check_vma=False))
    return _PROGRAMS[key]


def load_psi_resident(read_psi_G, n_k, shape, mesh):
    """psi(G) of every k on every device of ``mesh``, pulled through ``io_callback(read_psi_G)`` once.

    ``shape = (n_band, n_s, n_G)``.  Returns a ``(n_k, n_band, n_s, n_G)`` complex128 array replicated over the mesh
    (step 1: every device holds all k; NiO 2x2x2, bands 1-606, 60^3 sphere: 0.55 GB).  Each rank's callback reads
    its own host copy; nothing is gathered.
    """
    sds = jax.ShapeDtypeStruct(tuple(int(a) for a in shape), jnp.complex128)
    fetch = lambda k: np.asarray(read_psi_G(int(k)), dtype=np.complex128)

    def body():
        return lax.map(lambda k: io_callback(fetch, sds, k, ordered=False), jnp.arange(n_k, dtype=jnp.int32))

    return jax.jit(shard_map(body, mesh=mesh, in_specs=(), out_specs=PartitionSpec(), check_vma=False))()


def _resident(problem, mesh):
    """Device-resident ``(psi, miller, live, kpts)`` of ``problem`` on ``mesh`` (one problem cached at a time)."""
    key = (id(problem.read_psi_G), mesh)
    hit = _RESIDENT.get(key)
    if hit is None or hit[0] is not problem.read_psi_G:
        _RESIDENT.clear()
        rep = NamedSharding(mesh, PartitionSpec())
        psi = load_psi_resident(problem.read_psi_G, len(problem.live), np.shape(problem.read_psi_G(0)), mesh)
        tables = tuple(device_put_process_local(np.asarray(a, dt), rep) for a, dt in
                       ((problem.miller, np.int32), (problem.live, bool), (problem.kpts, np.float64)))
        hit = _RESIDENT[key] = (problem.read_psi_G, (psi,) + tables)
    return hit[1]


def _q_side(problem, mesh):
    """``(kq, kinv, c, w)`` sharded on q over all mesh axes, padded with weight-0 copies of the first q."""
    refs = (problem.couplings, problem.kq, problem.q_weight)
    key = tuple(id(r) for r in refs) + (mesh,)
    hit = _Q_SIDE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]
    _Q_SIDE.clear()
    n_dev = mesh.devices.size
    kq = np.asarray(problem.kq, np.int32)
    n_q = len(kq)
    sel = np.concatenate([np.arange(n_q), np.zeros((-n_q) % n_dev, np.int64)])
    w = np.concatenate([np.asarray(problem.q_weight, np.float64), np.zeros(len(sel) - n_q)])
    kinv = k_minus_q(kq)
    by_q = NamedSharding(mesh, PartitionSpec(tuple(mesh.axis_names)))
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), by_q)
    c = problem.couplings
    if isinstance(c, jax.Array):                                                     # re-shard on the mesh, no gather
        if ("pad_q", mesh) not in _PROGRAMS:
            _PROGRAMS["pad_q", mesh] = jax.jit(lambda a, i: a[i], out_shardings=by_q)
        rep = NamedSharding(mesh, PartitionSpec())
        c = _PROGRAMS["pad_q", mesh](c, device_put_process_local(sel.astype(np.int32), rep))
    else:
        c = put(np.asarray(c, np.complex128)[sel])
    hit = _Q_SIDE[key] = (refs, (put(kq[sel]), put(kinv[sel]), c, put(w)))
    return hit[1]


def value_and_grad(problem: RefineProblem, rows, lattice, *, mesh) -> RefineValue:
    """``J`` (Eq. 5), ``J_v``, ``J_x`` and ``dJ/du (N, 3)`` at ``u = rows / lattice`` (module docstring).

    ``rows (N, 3)`` integers in ``[0, lattice_a)``; ``lattice`` the 3 extents (``refuse_residue_overflow`` is the
    caller's gate); ``mesh`` the runtime's mesh, q sharded over all of its axes by name.  Every rank gets the same
    numbers (the copies of one rank-ordered sum).
    """
    rep = NamedSharding(mesh, PartitionSpec())
    psi = _resident(problem, mesh)
    kq, kinv, c, w = _q_side(problem, mesh)
    prog = _program(mesh, problem.left, problem.right, problem.n_occ, problem.ridge_rel)
    rows_d = device_put_process_local(np.asarray(rows, np.int32), rep)
    lat_d = device_put_process_local(np.asarray(lattice, np.int32).reshape(3), rep)
    out = prog(rows_d, lat_d, psi, kq, kinv, c, w)
    j, j_v, j_x, grad = (np.asarray(o.addressable_data(0)) for o in out)               # replicated: this rank's copy
    return RefineValue(float(j), float(j_v), float(j_x), grad.astype(np.float64))
