"""Coulomb-weighted refinement of the ISDF points (``centroid.refine_*``): the referee and the refusals.

The refinement stage (``kmeans_cli --refine coulomb``) moves an orbit-closed point set downhill in

    J = 1/2 (J_v + J_x),
    J_v = sum_q w_q tr[(1 - Pi_q) V_q] / sum_q w_q tr V_q,                    V_q = Z_q^dag v_q Z_q,
    J_x = sum_q w_q tr[D (1 - Pi_q) V_q (1 - Pi_q)^dag D] / sum_q w_q tr[D V_q D],
    Pi_q = C_q^dag (C_q C_q^dag + lambda_q)^-1 C_q,   lambda_q = ridge_rel tr(C_q C_q^dag) / N,

with ``Z_q[r, P]`` the pair densities ``rho_P(r) = conj(psi_mk(r)) psi_n,k+q(r)`` (``P = (k, m in left, n in right)``),
``C_q[mu, P] = rho_P(u_mu)`` their values at the N points, ``v_q(G) = 4 pi / |q + G|^2`` and ``D`` the projector on the
pairs whose right band is occupied.  The fast code never builds ``Z``: it works from the probe couplings
``c[q, p, k, m, n] = (1 / N_r) sum_r conj(rho_P(r)) w_p(r)`` (``V_q = sum_p c_p c_p^dag`` when the probes are complete).

This file holds an INDEPENDENT brute-force evaluation of that definition (numpy, dense ``Z``, dense ``Pi``; no FFT of
the code under test, no symmetry service) on a synthetic crystal: 8 k (2x2x2), <= 20 plane waves, 7 bands, one spin
component, space group C4v about an axis that does not pass through the origin (so the translations are nonzero), no
wavefunction file.  It is the referee the port is judged by; do not edit it to make the port pass.

(a) ``refine_objective.value_and_grad`` at rows of the fine lattice equals the referee (complete probes: the paper's
    trace exactly; random probes: the estimator of the same couplings); its gradient equals fourth-order finite
    differences of the referee; the value is invariant and the gradient covariant under every group operation applied
    to a set that is NOT closed; a star-reduced q list with multiplicities gives the full-grid value on a closed set;
    a 2x2 emulated mesh gives what one device gives.
(b) ``refine_probes``: the projection equals the grid sum above; the drawn probes have power spectrum ``v_q(G)``.
(c) ``refine_descent.refine_points``: the refined set lies on the fine lattice, is closed EXACTLY (integer set
    equality under every operation, no tolerance), keeps the point count and orbit sizes, lowers J, and reports the J
    of the rows it returns.  "Exact degeneracy" is measured on the ISDF-fitted exchange block of an E doublet at
    Gamma, ``S[m, m'] = - sum_q sum_{n occ} (Pi V Pi)[(0 m n), (0 m' n)]``: its distance from a multiple of the
    identity, relative to its trace, is rounding (< 1e-9) for the refined set and finite (> 1e-6) once one row is
    moved off its orbit (negative control).
(d) Every refusal fires by name.
(e) The flag defaults to ``auto`` (``refine_stage.refine_policy`` decides; ``tests/test_centroid_refine_policy.py``);
    ``--refine none`` is the selection without the stage, and ``kmeans_cli`` does not import the stage at module level.
(f) Slab: with ``sys_dim = 2`` the stage's ``v_q(G)`` (the production V_q builder with the deck's keys) is the
    Ismail-Beigi truncated kernel written out by hand, the probes drawn from it reproduce the truncated ``V_q`` and
    the objective on them is the referee; a Coulomb setting the refinement cannot honour refuses by name.
"""
from __future__ import annotations

import ast
import functools
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BOX = (12, 12, 12)                      # FFT box of the synthetic wavefunctions; the start set lives on it
FINE = (483840, 483840, 483840)         # the fine invariant lattice (2^9 3^3 5 7 per axis)
AVEC = np.diag([6.0, 6.0, 7.8])         # bohr, rows = lattice vectors (tetragonal)
ECUT = 1.2                              # hartree; keeps |G_a| <= 2, so pair densities are exact on BOX
LEFT, RIGHT, N_OCC = (1, 7), (0, 7), 4  # half-open band windows and the occupied count (no multiplet is cut)
RIDGE = 1e-9
V_HEAD = 40.0                           # v_{q=0}(G=0): any finite constant (bohr^2); the referee and the probes share it
REPS_BOX = [(1, 1, 3), (4, 2, 9), (1, 2, 3), (3, 4, 1), (3, 0, 5)]   # orbits of 8, 8, 4, 4, 1: 25 points


def _mesh(shape):
    import jax
    from jax.sharding import Mesh
    world = int(np.prod(shape))
    if len(jax.devices()) < world:
        pytest.skip(f"needs {world} virtual CPU devices")
    return Mesh(np.asarray(jax.devices()[:world]).reshape(shape), ("x", "y"))


# ── the synthetic crystal ────────────────────────────────────────────────────────────────────────────────────────────
def _group():
    """C4v about the axis through s = (1/4, 0, z): ``W (8, 3, 3) int64``, ``w (8, 3)``; action ``u' = W u + w``."""
    c4, mx = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.diag([-1, 1, 1])
    rots, r = [], np.eye(3, dtype=np.int64)
    for _ in range(4):
        rots += [r, r @ mx]
        r = c4 @ r
    W = np.array(rots, dtype=np.int64)
    s = np.array([0.25, 0.0, 0.0])
    return W, (s - W @ s) % 1.0


def _act(rows, lattice, s):
    """Image of integer rows under operation ``s`` on a uniform lattice: exact integer arithmetic."""
    W, w = _group()
    m = np.asarray(lattice, dtype=np.int64)
    t = np.rint(w[s] * m).astype(np.int64)
    assert np.array_equal(t, w[s] * m)
    return (np.asarray(rows, dtype=np.int64) @ W[s].T + t) % m


def _orbits(reps, lattice):
    """Distinct images of every representative: ``rows (n, 3) int64``, ``orbit_id (n,)``."""
    rows, oid = [], []
    for o, rep in enumerate(reps):
        img = {tuple(_act(np.asarray([rep]), lattice, s)[0]) for s in range(8)}
        rows += sorted(img)
        oid += [o] * len(img)
    assert len(set(rows)) == len(rows)
    return np.array(rows, dtype=np.int64), np.array(oid)


def _is_closed(rows, lattice):
    have = set(map(tuple, np.asarray(rows).tolist()))
    return len(have) == len(rows) and all(set(map(tuple, _act(rows, lattice, s).tolist())) == have for s in range(8))


@functools.lru_cache(maxsize=None)
def _system():
    """Bloch states of ``H_k = |k + G|^2 / 2 + V`` with a random real ``V`` averaged over the group.

    psi (n_k, 7, 1, n_G) complex128, sum_G |psi|^2 = 1, zero on pad slots; miller (n_k, n_G, 3) int32; live (n_k, n_G);
    kpts (n_k, 3) crystal; kq (n_q, n_k) index of k + q (q = kpts[iq]); V[iq] (P, P) = Z^dag v Z from the grid;
    rho_t[iq] (n_r, P) = pair densities at q + G; vq[iq] (n_r,); gint (n_r, 3) the signed integer G of the box.
    """
    W, w = _group()
    n = np.array(BOX)
    n_r = int(np.prod(n))
    grid = np.stack(np.meshgrid(*[np.arange(m) for m in BOX], indexing="ij"), -1).reshape(-1, 3)
    v0 = np.random.default_rng(2).standard_normal(BOX)
    vsym = sum(v0[tuple(_act(grid, BOX, s).T)] for s in range(8)).reshape(BOX) * (2.0 / 8)
    v_g = np.fft.fftn(vsym) / n_r
    bvec = 2 * np.pi * np.linalg.inv(AVEC).T
    kpts = np.array(list(itertools.product([0.0, 0.5], repeat=3)))
    cube = np.array(list(itertools.product(range(-2, 3), repeat=3)))
    spheres, coeffs, energies = [], [], []
    for k in kpts:
        kin = 0.5 * np.sum(((k + cube) @ bvec) ** 2, axis=1)
        g = cube[kin <= ECUT]
        d = (g[:, None, :] - g[None, :, :]) % n
        e, c = np.linalg.eigh(np.diag(kin[kin <= ECUT]) + v_g[d[..., 0], d[..., 1], d[..., 2]])
        spheres.append(g), coeffs.append(c[:, :RIGHT[1]].T), energies.append(e[:RIGHT[1] + 1])
    n_g = max(len(g) for g in spheres)
    n_k = len(kpts)
    miller = np.zeros((n_k, n_g, 3), np.int32)
    live = np.zeros((n_k, n_g), bool)
    psi = np.zeros((n_k, RIGHT[1], 1, n_g), np.complex128)
    for i, (g, c) in enumerate(zip(spheres, coeffs)):
        miller[i, :len(g)], live[i, :len(g)], psi[i, :, 0, :len(g)] = g, True, c
    energies = np.array(energies)
    for edge in (LEFT[0], LEFT[1], RIGHT[1], N_OCC):                     # a window edge inside a multiplet would break (a)
        assert np.min(energies[:, edge] - energies[:, edge - 1]) > 1e-3, (edge, energies)
    kq = np.array([[int(np.argmin(np.abs(((k + q) % 1.0)[None] - kpts).sum(1))) for k in kpts] for q in kpts], np.int32)
    psi_r = np.stack([_fourier(psi[i, :, 0], miller[i], kpts[i], grid / n) for i in range(n_k)])    # (n_k, n_b, n_r)
    gint = np.stack(np.meshgrid(*[np.fft.fftfreq(m, 1.0 / m) for m in BOX], indexing="ij"), -1).reshape(-1, 3)
    V, rho_t, vq = [], [], []
    for iq, q in enumerate(kpts):
        rho = (np.conj(psi_r[:, LEFT[0]:LEFT[1], None, :]) * psi_r[kq[iq]][:, None, RIGHT[0]:RIGHT[1], :])
        rho = rho.reshape(-1, n_r) * np.exp(-2j * np.pi * (grid / n) @ q)[None, :]
        rt = (np.fft.fftn(rho.reshape(-1, *BOX), axes=(1, 2, 3)) / n_r).reshape(-1, n_r).T          # (n_r, P)
        q2 = np.sum(((q + gint) @ bvec) ** 2, axis=1)
        v = np.where(q2 > 1e-12, 4 * np.pi / np.where(q2 > 1e-12, q2, 1.0), V_HEAD)
        V.append((rt.conj().T * v) @ rt), rho_t.append(rt), vq.append(v)
    return SimpleNamespace(psi=psi, miller=miller, live=live, kpts=kpts, kq=kq, V=V, rho_t=rho_t, vq=vq, gint=gint,
                           energies=energies, n_r=n_r)


def _fourier(c, miller, k, u):
    """``X[b, j] = sum_G c[b, G] exp(2 pi i (k + G) . u_j)``: the referee's own evaluator of psi at points."""
    return c @ np.exp(2j * np.pi * (k + miller) @ np.asarray(u, dtype=np.float64).T)


# ── the referee ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _projector(u, iq):
    """``Pi_q (P, P)`` of the docstring for points ``u (N, 3)`` in crystal coordinates."""
    s = _system()
    x = np.stack([_fourier(s.psi[i, :, 0], s.miller[i], s.kpts[i], u) for i in range(len(s.kpts))])  # (n_k, n_b, N)
    c = (np.conj(x[:, LEFT[0]:LEFT[1], None, :]) * x[s.kq[iq]][:, None, RIGHT[0]:RIGHT[1], :]).reshape(-1, len(u)).T
    g = c @ c.conj().T
    lam = RIDGE * np.trace(g).real / len(u)
    return c.conj().T @ np.linalg.solve(g + lam * np.eye(len(u)), c)


def _occ_pairs():
    n = np.arange(RIGHT[0], RIGHT[1])
    return np.tile(n < N_OCC, 8 * (LEFT[1] - LEFT[0]))


def referee(u, *, qs=None, weights=None, couplings=None):
    """``(J, J_v, J_x)`` by dense linear algebra.  ``couplings (n_q, p, n_k, L, B)`` replaces the grid ``V_q`` by
    ``sum_p c_p c_p^dag`` (the estimator); ``qs``/``weights`` restrict the q sum (star representatives)."""
    s = _system()
    qs = range(len(s.kpts)) if qs is None else qs
    weights = np.ones(len(qs)) if weights is None else weights
    occ = _occ_pairs()
    nv = dv = nx = dx = 0.0
    for j, (iq, wq) in enumerate(zip(qs, weights)):
        if couplings is None:
            v = s.V[iq]
        else:
            cm = couplings[j].reshape(couplings.shape[1], -1).T
            v = cm @ cm.conj().T
        r = np.eye(len(v)) - _projector(u, iq)
        nv, dv = nv + wq * np.trace(r @ v).real, dv + wq * np.trace(v).real
        nx += wq * np.trace((r @ v @ r.conj().T)[np.ix_(occ, occ)]).real
        dx += wq * np.trace(v[np.ix_(occ, occ)]).real
    return 0.5 * (nv / dv + nx / dx), nv / dv, nx / dx


def referee_grad(u, **kw):
    """dJ/du (N, 3) by fourth-order central differences of the referee (step 1e-3 of the cell)."""
    h, g = 1e-3, np.zeros_like(u)
    for idx in np.ndindex(*u.shape):
        f = []
        for step in (-2, -1, 1, 2):
            up = u.copy()
            up[idx] += step * h
            f.append(referee(up, **kw)[0])
        g[idx] = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h)
    return g


def multiplet_defect(u):
    """Distance of the fitted exchange block of the E doublet at Gamma from a multiple of the identity, relative to
    its trace (``u=None``: the unfitted block, the control of the crystal itself)."""
    s = _system()
    e = s.energies[0]
    m0 = next(m for m in range(LEFT[0], LEFT[1] - 1) if abs(e[m + 1] - e[m]) < 1e-9)
    n_l, n_b = LEFT[1] - LEFT[0], RIGHT[1] - RIGHT[0]
    blk = np.zeros((2, 2), np.complex128)
    for iq in range(len(s.kpts)):
        v = s.V[iq]
        if u is not None:
            pi = _projector(u, iq)
            v = pi @ v @ pi
        for a, b, n in itertools.product(range(2), range(2), range(N_OCC)):
            blk[a, b] -= v[(m0 - LEFT[0] + a) * n_b + n, (m0 - LEFT[0] + b) * n_b + n]     # k = 0: pair index m n_b + n
    assert n_l > m0 - LEFT[0] + 1
    mean = np.trace(blk) / 2
    return float(np.linalg.norm(blk - mean * np.eye(2)) / abs(mean))


def brute_couplings(xi, probe_miller, qs=None):
    """``c[q, p, k, m, n] = sum_G xi[q, p, G] conj(rho~_P(q + G))`` from the grid pair densities."""
    s = _system()
    qs = range(len(s.kpts)) if qs is None else qs
    flat = np.ravel_multi_index((np.asarray(probe_miller) % np.array(BOX)).T, BOX)
    shape = (xi.shape[1], len(s.kpts), LEFT[1] - LEFT[0], RIGHT[1] - RIGHT[0])
    return np.stack([(xi[j] @ np.conj(s.rho_t[iq][flat])).reshape(shape) for j, iq in enumerate(qs)])


def complete_probes(qs=None):
    """One probe per G that any pair density reaches: ``xi_p(G) = delta(G, G_p) sqrt(v_q(G_p))``, so that
    ``sum_p c_p c_p^dag = V_q`` exactly.  Returns ``(probe_miller (n_g, 3) int32, xi (n_q, n_g, n_g))``."""
    s = _system()
    qs = list(range(len(s.kpts))) if qs is None else qs
    used = np.flatnonzero(np.max([np.abs(s.rho_t[iq]).max(axis=1) for iq in qs], axis=0) > 1e-13)
    probe_miller = s.gint[used].astype(np.int32)
    xi = np.stack([np.diag(np.sqrt(s.vq[iq][used])).astype(np.complex128) for iq in qs])
    return probe_miller, xi


def _stars():
    """q indices of one representative per star of the group and the star sizes."""
    s = _system()
    W, _ = _group()
    seen, reps, mult = set(), [], []
    for iq, q in enumerate(s.kpts):
        if iq in seen:
            continue
        star = {int(np.argmin(np.abs(((np.linalg.inv(Ws).T @ q) % 1.0)[None] - s.kpts).sum(1))) for Ws in W}
        seen |= star
        reps.append(iq), mult.append(float(len(star)))
    return reps, np.array(mult)


def _problem(couplings, qs=None, weights=None):
    from centroid.refine_objective import RefineProblem
    s = _system()
    qs = list(range(len(s.kpts))) if qs is None else qs
    return RefineProblem(
        read_psi_G=lambda k: s.psi[int(k)],            # host reader behind io_callback: (n_band, n_s, n_G) complex128
        miller=s.miller, live=s.live, kpts=s.kpts,     # (n_k, n_G, 3) int32, (n_k, n_G) bool, (n_k, 3) crystal
        kq=s.kq[qs],                                   # (n_q, n_k) int32
        couplings=couplings,                           # (n_q, p, n_k, L, B) complex128
        q_weight=np.ones(len(qs)) if weights is None else weights,
        left=LEFT, right=RIGHT, n_occ=N_OCC, ridge_rel=RIDGE)


def _general_rows(n_points=20, seed=3):
    return np.random.default_rng(seed).integers(0, FINE[0], size=(n_points, 3), dtype=np.int64)


# ── the tests ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_objective_matches_referee_and_is_mesh_invariant():
    from centroid.refine_objective import value_and_grad
    one, four = _mesh((1, 1)), _mesh((2, 2))
    lat = np.asarray(FINE, dtype=np.float64)
    assert multiplet_defect(None) < 1e-11                              # the crystal has the symmetry it claims

    # (a1) complete probes: the paper's trace, value and gradient, on a set with no symmetry
    probe_miller, xi = complete_probes()
    exact = _problem(brute_couplings(xi, probe_miller))
    rows = _general_rows()
    got = value_and_grad(exact, rows, FINE, mesh=one)
    want = referee(rows / lat)
    np.testing.assert_allclose([got.value, got.j_v, got.j_x], want, rtol=1e-9)
    grad_fd = referee_grad(rows / lat)
    assert got.grad.shape == rows.shape
    assert np.linalg.norm(got.grad - grad_fd) < 1e-6 * np.linalg.norm(grad_fd)

    # (a2) invariance of the value and covariance of the gradient under every operation
    W, _ = _group()
    for s in range(1, 8):
        img = value_and_grad(exact, _act(rows, FINE, s), FINE, mesh=one)
        assert abs(img.value - got.value) < 1e-10 * got.value
        np.testing.assert_allclose(img.grad @ W[s], got.grad, atol=1e-8 * np.abs(got.grad).max())

    # (a3) random probes: the estimator of the same couplings (deterministic given c)
    rng = np.random.default_rng(11)
    xi_r = rng.standard_normal((8, 5, len(probe_miller))) + 1j * rng.standard_normal((8, 5, len(probe_miller)))
    c_r = brute_couplings(xi_r, probe_miller)
    est = value_and_grad(_problem(c_r), rows, FINE, mesh=one)
    np.testing.assert_allclose([est.value, est.j_v, est.j_x], referee(rows / lat, couplings=c_r), rtol=1e-9)

    # (a4) one q per star with multiplicities = the full grid, on a closed set; 6 stars on 4 devices pads the q axis
    closed, _ = _orbits([tuple(int(x) * (FINE[0] // BOX[0]) + d for x, d in zip(rep, (0, 0, 7))) for rep in REPS_BOX],
                        FINE)
    reps, mult = _stars()
    star = _problem(brute_couplings(xi[reps], probe_miller, reps), reps, mult)
    full_1 = value_and_grad(exact, closed, FINE, mesh=one)
    star_1 = value_and_grad(star, closed, FINE, mesh=one)
    assert len(reps) == 6 and abs(star_1.value - full_1.value) < 1e-10 * full_1.value
    np.testing.assert_allclose(full_1.value, referee(closed / lat)[0], rtol=1e-9)

    # (a5) the emulated 2x2 mesh computes what one device computes
    for prob, ref in ((exact, full_1), (star, star_1)):
        multi = value_and_grad(prob, closed, FINE, mesh=four)
        assert abs(multi.value - ref.value) < 1e-12 * ref.value
        np.testing.assert_allclose(multi.grad, ref.grad, atol=1e-9 * np.abs(ref.grad).max())


def test_probe_projection_and_spectrum():
    from centroid.refine_probes import draw_probes, project_probes
    s = _system()
    probe_miller, _ = complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(BOX)).T, BOX)
    sqrt_v = np.sqrt(np.stack(s.vq)[:, flat])                                       # (n_q, n_g)

    # Eq. 6: the probes of one q have power spectrum v_q(G) exactly (random phases plus the deterministic head probe)
    xi = draw_probes(sqrt_v, n_random=7, n_det=1, seed=0)
    assert xi.shape == (8, 8, len(probe_miller)) and xi.dtype == np.complex128
    np.testing.assert_allclose(np.sum(np.abs(xi) ** 2, axis=1), sqrt_v ** 2, rtol=1e-12)
    assert np.array_equal(xi, draw_probes(sqrt_v, n_random=7, n_det=1, seed=0))
    assert not np.array_equal(xi, draw_probes(sqrt_v, n_random=7, n_det=1, seed=1))

    # the projection is the grid sum c = (1/N_r) sum_r psi_mk(r) conj(psi_n,k+q(r)) w_p(r), on one device and on four
    want = brute_couplings(xi, probe_miller)
    scale = np.abs(want).max()
    for shape in ((1, 1), (2, 2)):
        got = project_probes(_problem(None), s.kpts, probe_miller, xi, fft_grid=BOX, mesh=_mesh(shape))
        assert got.shape == want.shape
        np.testing.assert_allclose(np.asarray(got), want, atol=1e-11 * scale)


def test_probe_projection_in_left_band_blocks(monkeypatch):
    """The projection cut into blocks of left bands (the memory bound of large boxes: CrI3 needed 119 GB per card in
    one block) gives the grid sum: blocks of one band, and blocks of four of the six left bands, the last padded with
    two zero bands; on one device and on four.  ``_blocks`` keeps a window that fits in one block."""
    from centroid import refine_probes
    from centroid.refine_probes import draw_probes, project_probes
    s = _system()
    probe_miller, _ = complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(BOX)).T, BOX)
    xi = draw_probes(np.sqrt(np.stack(s.vq)[:, flat]), n_random=7, n_det=1, seed=0)
    want = brute_couplings(xi, probe_miller)
    scale = np.abs(want).max()
    nl = LEFT[1] - LEFT[0]
    assert refine_probes._blocks(nl, 8, 1, 12 ** 3, 8)[:2] == (nl, 1)              # fits: one block, as before
    per_band = 2 * 3 * 2 * 1000 * 16
    monkeypatch.setattr(refine_probes, "_BLOCK_BYTES", 3 * per_band + 1)
    assert refine_probes._blocks(7, 3, 2, 1000, 16)[:2] == (3, 3)                  # 7 bands: 3 blocks of 3, 2 padded
    for lb in (1, 4):
        monkeypatch.setattr(refine_probes, "_blocks",
                            lambda nl_, nq, ns, m_r, n_p, lb=lb: (lb, -(-nl_ // lb), 2, -(-n_p // 2)))
        refine_probes._KERNEL.clear()
        for shape in ((1, 1), (2, 2)):
            got = project_probes(_problem(None), s.kpts, probe_miller, xi, fft_grid=BOX, mesh=_mesh(shape))
            assert got.shape == want.shape
            np.testing.assert_allclose(np.asarray(got), want, atol=1e-11 * scale)
    refine_probes._KERNEL.clear()


def test_slab_kernel_is_the_runs_and_the_objective_weighs_by_it():
    """``sys_dim = 2``: the stage's ``v_q(G)`` (``refine_stage.coulomb_table``, the production V_q builder with the
    deck's keys) is the Ismail-Beigi slab kernel written out here by hand; probes drawn from it reproduce the
    truncated ``V_q = Z^dag v Z`` of the grid; the objective on those couplings is the dense referee; a Coulomb
    setting the refinement cannot honour refuses by name.  The cell is the synthetic crystal read as a slab along c
    (the identity tested needs no vacuum)."""
    from centroid.refine_stage import coulomb_table
    s = _system()
    bvec = 2 * np.pi * np.linalg.inv(AVEC).T                                        # rows b_i, 1/bohr
    omega = float(np.linalg.det(AVEC))
    wfn = SimpleNamespace(blat=1.0, bvec=bvec, cell_volume=omega, ecutwfc=30.0, kgrid=np.array([2, 2, 2]))
    # vhead (deck key; GW reads it only beside whead_0freq) stands for the slab's q -> 0 cell average, which the
    # service computes only for N_kz = 1
    deck = dict(sys_dim=2, bare_coulomb_cutoff=None, mc_average_vcoul_body=True, vhead=V_HEAD * 7.8, whead_0freq=1.0,
                use_bgw_vcoul=False,
                mc_average_placement="off", bgw_metal_q0_treatment="exact", head_minibz_average=False)
    v = coulomb_table(deck, wfn, s.kpts, s.gint)                                    # (n_q, n_r) Ry / Omega

    zc = np.pi / bvec[2, 2]                                                         # half the cell height
    kc = (s.kpts[:, None, :] + s.gint[None]) @ bvec                                 # (n_q, n_r, 3) Cartesian q + G
    k2 = np.sum(kc ** 2, axis=-1)
    head = k2 < 1e-12
    trunc = 1.0 - np.exp(-zc * np.hypot(kc[..., 0], kc[..., 1])) * np.cos(zc * kc[..., 2])
    want = np.where(head, 0.0, 8 * np.pi / np.where(head, 1.0, k2) * trunc / omega)
    want[k2 > 30.0] = 0.0                                                           # bare_coulomb_cutoff = ecutwfc
    want[head] = V_HEAD * 7.8 / omega                                               # GW's rank-1 bare head / Omega
    assert np.count_nonzero(head) == 1 and want[head][0] > 0
    np.testing.assert_allclose(v, want, rtol=1e-12, atol=1e-14 * np.abs(want).max())
    # GW's head policy: the legacy do_G0 = false and head_correction = off leave the q + G = 0 slot out
    for off in (dict(deck, do_G0=False), dict(deck, head_correction="off")):
        assert np.all(coulomb_table(off, wfn, s.kpts, s.gint)[head] == 0.0)
    assert np.count_nonzero((v == 0) & ~head & (k2 <= 30.0)) > 0                   # the slab zeroes G_xy = 0, even G_z

    # Coulomb settings the refinement does not reproduce refuse by name
    for bad in (None, dict(deck, sys_dim=0), dict(deck, use_bgw_vcoul=True), dict(deck, mc_average_placement="bgw")):
        with pytest.raises(ValueError, match="GATE refine_coulomb_settings"):
            coulomb_table(bad, wfn, s.kpts, s.gint)

    # complete probes of the slab kernel reproduce the truncated V_q of the grid, and the objective weighs by it
    used = np.flatnonzero(np.max([np.abs(s.rho_t[iq]).max(axis=1) for iq in range(8)], axis=0) > 1e-13)
    probe_miller = s.gint[used].astype(np.int32)
    xi = np.stack([np.diag(np.sqrt(v[iq][used])).astype(np.complex128) for iq in range(8)])
    c = brute_couplings(xi, probe_miller)
    for iq in range(8):
        cm = c[iq].reshape(c.shape[1], -1).T
        v_slab = (s.rho_t[iq].conj().T * want[iq]) @ s.rho_t[iq]                    # Z^dag v_slab Z, by hand
        np.testing.assert_allclose(cm @ cm.conj().T, v_slab, atol=1e-12 * np.abs(v_slab).max())
    from centroid.refine_objective import value_and_grad
    rows = _general_rows()
    got = value_and_grad(_problem(c), rows, FINE, mesh=_mesh((1, 1)))
    np.testing.assert_allclose([got.value, got.j_v, got.j_x], referee(rows / np.asarray(FINE, np.float64),
                                                                     couplings=c), rtol=1e-9)


def test_kernel_contracts_the_referee_leaves_open(monkeypatch):
    """(1) The production seam: ``project_probes`` on 4 devices hands its couplings to ``value_and_grad`` as a device
    array (6 star q on 4 devices: not divisible, so replicated and padded by the objective); the result is the
    referee's estimator with the same probes, and what host couplings on one device give for the same points written
    as rows of the fine lattice.  (2) Windows that start anywhere: left bands 1-4, right 2-6 (occupied 2-3), band 0 in
    neither: projection, value and gradient against the referee on those windows.  (3) The refusal fires by name."""
    from centroid.refine_objective import value_and_grad
    from centroid.refine_probes import draw_probes, project_probes
    s = _system()
    probe_miller, _ = complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(BOX)).T, BOX)
    reps, mult = _stars()
    xi = draw_probes(np.sqrt(np.stack(s.vq)[reps][:, flat]), n_random=7, n_det=1, seed=2)
    base = _problem(None, reps, mult)
    c_dev = project_probes(base, s.kpts[reps], probe_miller, xi, fft_grid=BOX, mesh=_mesh((2, 2)))
    closed, _ = _orbits(REPS_BOX, BOX)
    got = value_and_grad(base._replace(couplings=c_dev), closed, BOX, mesh=_mesh((2, 2)))
    c_host = brute_couplings(xi, probe_miller, reps)
    want = referee(closed / np.asarray(BOX, np.float64), qs=reps, weights=mult, couplings=c_host)
    np.testing.assert_allclose([got.value, got.j_v, got.j_x], want, rtol=1e-9)
    one = value_and_grad(base._replace(couplings=c_host), closed * (FINE[0] // BOX[0]), FINE, mesh=_mesh((1, 1)))
    assert abs(one.value - got.value) < 1e-10 * got.value
    np.testing.assert_allclose(one.grad, got.grad, atol=1e-8 * np.abs(got.grad).max())

    # (2) general windows; the referee's couplings for windows inside LEFT x RIGHT are a slice of the full ones
    import sys
    probe_miller, xi_c = complete_probes()
    c_full = brute_couplings(xi_c, probe_miller)
    (l0, l1), (r0, r1) = (1, 5), (2, 7)
    c_win = np.ascontiguousarray(c_full[..., l0 - LEFT[0]:l1 - LEFT[0], r0 - RIGHT[0]:r1 - RIGHT[0]])
    monkeypatch.setattr(sys.modules[__name__], "LEFT", (l0, l1))
    monkeypatch.setattr(sys.modules[__name__], "RIGHT", (r0, r1))
    proj = project_probes(_problem(None), s.kpts, probe_miller, xi_c, fft_grid=BOX, mesh=_mesh((2, 2)))
    np.testing.assert_allclose(np.asarray(proj), c_win, atol=1e-11 * np.abs(c_win).max())
    rows = _general_rows()
    lat = np.asarray(FINE, dtype=np.float64)
    win = value_and_grad(_problem(c_win), rows, FINE, mesh=_mesh((1, 1)))
    np.testing.assert_allclose([win.value, win.j_v, win.j_x], referee(rows / lat, couplings=c_win), rtol=1e-9)
    grad_fd = referee_grad(rows / lat, couplings=c_win)
    assert np.linalg.norm(win.grad - grad_fd) < 1e-6 * np.linalg.norm(grad_fd)

    # (3) the kernels' one refusal fires by name: a kq row that is not a permutation; k + q - k[kq] off the integers
    from centroid.refine_objective import k_minus_q
    bad = s.kq.copy()
    bad[3, 1] = bad[3, 0]
    with pytest.raises(ValueError, match="GATE refine_kq_table"):
        k_minus_q(bad)
    with pytest.raises(ValueError, match="GATE refine_kq_table"):
        project_probes(base, s.kpts[reps] + 1e-3, probe_miller, xi, fft_grid=BOX, mesh=_mesh((1, 1)))


def test_refined_set_is_closed_and_degenerate():  # needs landing/a1
    from centroid.refine_descent import refine_points
    from centroid.refine_objective import value_and_grad
    W, w = _group()
    mesh = _mesh((1, 1))
    probe_miller, xi = complete_probes()
    problem = _problem(brute_couplings(xi, probe_miller))

    def objective(rows, lattice):
        out = value_and_grad(problem, rows, lattice, mesh=mesh)
        return out.value, out.grad

    rows0, orbit0 = _orbits(REPS_BOX, BOX)
    res = refine_points(objective, rows0, BOX, W, w, AVEC, fine_lattice=FINE, max_iters=200, stop=(5, 0.03))

    assert tuple(res.lattice) == FINE and res.rows.dtype == np.int64
    assert _is_closed(res.rows, FINE)                                               # integers: no tolerance
    sizes = sorted(len({tuple(_act(r[None], FINE, s)[0]) for s in range(8)}) for r in res.rows)
    assert len(res.rows) == len(rows0) and sizes == sorted(np.bincount(orbit0)[orbit0].tolist())
    u = res.rows / np.asarray(FINE, dtype=np.float64)
    np.testing.assert_allclose(res.value_start, referee(rows0 / np.asarray(BOX, dtype=np.float64))[0], rtol=1e-9)
    np.testing.assert_allclose(res.value, referee(u)[0], rtol=1e-9)                 # the J of the rows returned
    assert res.value < 0.9 * res.value_start and res.n_evals <= 200

    assert multiplet_defect(u) < 1e-9
    moved = res.rows.copy()
    moved[0] = (moved[0] + (4000, 9000, 2000)) % FINE[0]                            # ~0.1 bohr off its orbit
    assert not _is_closed(moved, FINE)
    assert multiplet_defect(moved / np.asarray(FINE, dtype=np.float64)) > 1e-6


def test_refusals_fire_by_name():
    from centroid import refine_stage
    from centroid.refine_descent import refine_points
    W, w = _group()
    rows0, _ = _orbits(REPS_BOX, BOX)

    def bowl(rows, lattice):                 # a smooth objective that never meets the stopping rule in three steps
        d = np.sin(2 * np.pi * rows / np.asarray(lattice, dtype=np.float64))
        return float(np.sum(d ** 2)) + 1.0, 2 * np.pi * np.sin(4 * np.pi * rows / np.asarray(lattice, dtype=np.float64))

    # a set that lost orbit closure (the symmetry service refuses; the stage does not repair)  # needs landing/a1
    with pytest.raises(ValueError, match="GATE centroid_orbit_closure"):
        refine_points(bowl, rows0[1:], BOX, W, w, AVEC, fine_lattice=FINE, max_iters=60, stop=(5, 0.03))
    # non-convergence: the cap is reached while J still falls faster than the rule allows
    with pytest.raises(ValueError, match="GATE refine_not_converged"):
        refine_points(bowl, rows0, BOX, W, w, AVEC, fine_lattice=FINE, max_iters=3, stop=(5, 0.03))

    # unusable wavefunction file, 1: the stored k list is not the declared uniform grid.  k stored to nine digits is
    # NOT refused: it is identified with its grid node and the exact rational is used from there on.
    nodes = np.array(list(itertools.product(range(3), range(3), range(2))))
    exact = nodes / np.array([3.0, 3.0, 2.0])
    np.testing.assert_array_equal(refine_stage.grid_kpoints(np.round(exact, 9), (3, 3, 2), (0.0, 0.0, 0.0)), exact)
    broken = exact.copy()
    broken[4] = broken[5]
    with pytest.raises(ValueError, match="GATE refine_wfn_kgrid"):
        refine_stage.grid_kpoints(broken, (3, 3, 2), (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="GATE refine_wfn_kgrid"):
        refine_stage.grid_kpoints(exact[:-1], (3, 3, 2), (0.0, 0.0, 0.0))
    # 2: no band count that is occupied at every k (a metal, or smeared occupations): J_x has no projector D
    occ = np.zeros((4, 6))
    occ[:, :2] = 1.0
    assert refine_stage.occupied_count(occ) == 2
    occ[1, 2] = 1.0
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        refine_stage.occupied_count(occ)
    # 3: the transverse (current) channel has no Coulomb objective here
    refine_stage.require_charge_channel("scalar")
    with pytest.raises(ValueError, match="GATE refine_density_mode"):
        refine_stage.require_charge_channel("current")


def test_tensor_file_of_another_point_set_is_refused():  # needs landing/a2
    """A zeta file written for the selection must not be read with the refined set (or the reverse): the header
    carries rows and lattice and the reader compares both.  Interface: ``$D/notes/A_INTERFACE.md`` (lane B asks)."""
    h5py = pytest.importorskip("h5py")
    from file_io import isdf_header
    rows_box, _ = _orbits(REPS_BOX, BOX)
    rows_fine = rows_box * (FINE[0] // BOX[0])                                      # the same points, as fine rows
    with h5py.File("refine_header.h5", "w", driver="core", backing_store=False) as f:
        isdf_header.write_centroid_coordinates(f.create_group("isdf"), rows_fine, rows_fine / np.asarray(FINE, np.float64),
                                               isdf_header.off_box_lattice(FINE, BOX))
        isdf_header.require_centroid_rows(f["isdf"], rows_fine, FINE, BOX)          # the set it was made with
        other = rows_fine.copy()
        other[0, 2] += 1                                                            # one row, one fine step
        for rows, lattice in ((other, FINE), (rows_box, BOX)):
            with pytest.raises(ValueError, match="GATE isdf_centroid_lattice"):
                isdf_header.require_centroid_rows(f["isdf"], rows, lattice, BOX)


def test_refine_default_is_auto_and_none_is_main():
    from centroid import kmeans_cli
    args = kmeans_cli.build_parser().parse_args(["16"])
    assert args.refine == "auto" and args.refine_iterations == 200 and args.refine_probes == 16
    bare = kmeans_cli.build_parser().parse_args([])
    kmeans_cli.validate_mode_policy(bare)
    assert bare.n_centroids == "auto" and bare.n_centroids_default and bare.refine == "auto"
    assert kmeans_cli.build_parser().parse_args(["16", "--refine", "none"]).refine == "none"
    with pytest.raises(SystemExit):
        kmeans_cli.build_parser().parse_args(["16", "--refine", "kmeans"])
    tree = ast.parse(Path(kmeans_cli.__file__).read_text())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top for a in n.names] + [n.module or "" for n in top if isinstance(n, ast.ImportFrom)]
    assert not any("refine" in name for name in names)          # the stage is imported only inside its branch


def test_w19_roofline_gather_bucket_fused_q_and_nondiv_probes(monkeypatch):
    """Regression guard for Wave 19.6 roofline fixes:
      1. ``_gather_2d_5d`` under ``jax.vmap`` uses compact 1D ``(B, M, 1)`` gather indices (zero 5D index tensor).
      2. ``_bucket_m`` maps 392/408 -> 448 and 2187 -> 2240; CrI3 40/80 GB gets ``stream_k=False``, ``cache_t=True``,
         and ``k_blk=1`` pure 2D ``zgemm`` in ``_eval_psi_all``.
      3. Single-q fused ``_fast_q_loop`` with disjoint ``t_occ``/``t_vir`` matches ``cache_t=False`` to < 1e-13.
      4. ``project_probes`` with ``nq % n_dev != 0`` (3 on 2 devs, 5 on 4 devs) matches ``brute_couplings`` and
         never enables ``hoist_ul_blk`` when ``not dev_cr`` (reads each ``kp`` once, not ``nlb`` times).
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec
    from centroid import refine_objective as ro
    from centroid import refine_probes as rp

    jax.config.update("jax_enable_x64", True)

    # (1) Zero 5D index tensor in vmap(_gather_2d_5d)
    g_sds = jax.ShapeDtypeStruct((64, 3, 2, 2, 448, 448), jnp.complex128)
    p_sds = jax.ShapeDtypeStruct((64, 448), jnp.int32)
    hlo_g = jax.jit(jax.vmap(ro._gather_2d_5d)).lower(g_sds, p_sds).as_text()
    assert "iota" not in hlo_g and "448x448x5" not in hlo_g and "tensor<64x448x1xi32>" in hlo_g

    # (2) _bucket_m + CrI3 40GB/80GB policy + k_blk=1 pure 2D zgemm
    assert ro._bucket_m(392) == 448 and ro._bucket_m(408) == 448
    assert ro._bucket_m(2187) == 2240 and ro._bucket_m(4224) == 4224
    bud_40, bud_80 = int(35.2e9), int(70.4e9)
    plan_c = ro._window_plan((0, 144), (0, 1018), 130)
    assert not ro._should_stream_k(9, plan_c.n_u, 2, 2240, bud_40, "auto")
    assert 9 * 144 * 16 * 2 * 2240 * 16 * 2 <= int(0.12 * bud_40)
    psi_c = (
        jax.ShapeDtypeStruct((3, 1018, 2, 76533), jnp.complex128),
        jax.ShapeDtypeStruct((3, 76533, 3), jnp.int32),
        jax.ShapeDtypeStruct((3, 76533), jnp.bool_),
        jax.ShapeDtypeStruct((3, 3), jnp.float64),
    )
    hlo_eval = jax.jit(lambda p, r, l: ro._eval_psi_all(p, r, l, (20, 20, 60), budget=bud_80)[0]).lower(
        psi_c, jax.ShapeDtypeStruct((2240, 3), jnp.int32), jax.ShapeDtypeStruct((3,), jnp.int32)).as_text()
    assert "tensor<2036x2240xcomplex<f64>>" in hlo_eval and "tensor<2x2036x2240xcomplex<f64>>" not in hlo_eval

    # (3) Single-q fused scan cache_t=True vs cache_t=False parity (< 1e-13)
    four = _mesh((2, 2))
    two = _mesh((1, 2))
    s = _system()
    probe_miller, xi = complete_probes()
    c_exact = brute_couplings(xi, probe_miller)
    rows = _general_rows(n_points=18, seed=17)
    rep = NamedSharding(four, PartitionSpec())
    r_d = ro.device_put_process_local(rows.astype(np.int32), rep)
    l_d = ro.device_put_process_local(np.asarray(FINE, np.int32), rep)
    prob = _problem(c_exact)._replace(ridge_rel=1e-4)
    plan = ro._window_plan(prob.left, prob.right, prob.n_occ)
    psi_pack, g_bounds, (nb_i, ns_i, _) = ro._resident(prob, four)
    kq_d, kinv_d, _, _, c_kf_d, w_d, _ = ro._q_side(prob, four)
    p_t = ro._program_full(four, 8, 8, plan, 1e-4, g_bounds, "q", False, False, nb_i, ns_i, 8, 2.0, 16 << 20, budget=1 << 34)
    p_f = ro._program_full(four, 8, 8, plan, 1e-4, g_bounds, "q", False, False, nb_i, ns_i, 8, 2.0, 16 << 20, budget=1)
    o_t = [np.asarray(a.addressable_data(0)) for a in p_t(r_d, l_d, psi_pack, kq_d, kinv_d, c_kf_d, w_d)]
    o_f = [np.asarray(a.addressable_data(0)) for a in p_f(r_d, l_d, psi_pack, kq_d, kinv_d, c_kf_d, w_d)]
    for k_i in range(3):
        assert abs(float(o_t[k_i]) - float(o_f[k_i])) < 1e-13
    np.testing.assert_allclose(o_t[3], o_f[3], rtol=1e-13, atol=1e-13)

    # (4) project_probes nq % n_dev != 0 (nq=3 on 2 devs, nq=5 on 4 devs) & dev_cr=False reads once per kp
    flat = np.ravel_multi_index((probe_miller % np.array(BOX)).T, BOX)
    sqrt_v = np.sqrt(np.stack(s.vq)[:, flat])
    for nq_t, m_t in ((3, two), (5, four)):
        qs = list(range(nq_t))
        xi_q = rp.draw_probes(sqrt_v[qs], n_random=7, n_det=1, seed=5)
        want = brute_couplings(xi_q, probe_miller, qs)
        got = rp.project_probes(_problem(None, qs), s.kpts[qs], probe_miller, xi_q, fft_grid=BOX, mesh=m_t)
        assert got.shape == want.shape
        np.testing.assert_allclose(np.asarray(got), want, atol=1e-12 * np.abs(want).max())

    reads: list[int] = []
    prob_r = _problem(None, [0, 1, 2, 3, 4])._replace(read_psi_G=lambda k: (reads.append(int(k)), s.psi[int(k)])[1])
    xi_5 = rp.draw_probes(sqrt_v[:5], n_random=7, n_det=1, seed=9)
    want_5 = brute_couplings(xi_5, probe_miller, [0, 1, 2, 3, 4])
    monkeypatch.setattr(rp, "_CR_DEV_HBM_FRACTION", 0.0)
    monkeypatch.setattr(rp, "_blocks", lambda nl_, nq_, ns_, m_r_, n_p_: (2, -(-nl_ // 2), 4, -(-n_p_ // 4)))
    rp._KERNEL.clear()
    rp._PROBE_TBL_CACHE.clear()
    rp._PROBE_C_CACHE.clear()
    jax.block_until_ready(rp.project_probes(prob_r, s.kpts[:5], probe_miller, xi_5, fft_grid=BOX, mesh=four))
    reads.clear()
    got_5 = rp.project_probes(prob_r, s.kpts[:5], probe_miller, xi_5, fft_grid=BOX, mesh=four)
    np.testing.assert_allclose(np.asarray(got_5), want_5, atol=1e-12 * np.abs(want_5).max())
    assert len(reads) == len(s.kpts)
    rp._KERNEL.clear()
    rp._PROBE_TBL_CACHE.clear()
    rp._PROBE_C_CACHE.clear()


# ── (g) exchange sums of the fitted couplings by k and band (the quality score of a refined set) ────────────────────
def band_referee(u, *, qs=None, weights=None, couplings=None):
    """Exchange sums by dense linear algebra, ``(n_k, L, 3)``: over q (weights) and the occupied right bands
    ``[sum V_jj, sum (Pi V Pi)_jj, Re sum (Pi V)_jj]`` (the columns of ``RefineValue.band_caps``).  The fitted
    exchange of left band ``m`` at k is ``-`` column 1, the exact one ``-`` column 0."""
    s = _system()
    qs = range(len(s.kpts)) if qs is None else qs
    weights = np.ones(len(qs)) if weights is None else weights
    n_l, n_b = LEFT[1] - LEFT[0], RIGHT[1] - RIGHT[0]
    occ = _occ_pairs().reshape(len(s.kpts), n_l, n_b)
    out = np.zeros((len(s.kpts), n_l, 3))
    for j, (iq, wq) in enumerate(zip(qs, weights)):
        if couplings is None:
            v = s.V[iq]
        else:
            cm = couplings[j].reshape(couplings.shape[1], -1).T
            v = cm @ cm.conj().T
        pi = _projector(u, iq)
        diags = (np.diag(v).real, np.diag(pi @ v @ pi.conj().T).real, np.diag(pi @ v).real)
        for col, d in enumerate(diags):
            out[..., col] += wq * np.sum(np.where(occ, d.reshape(occ.shape), 0.0), axis=2)
    return out


def _multiplet_sums(caps):
    """Partial sums of ``(n_k, L, 3)`` over the left bands between the edges that cut no multiplet at any k."""
    e = _system().energies
    cuts = [0] + [m - LEFT[0] for m in range(LEFT[0] + 1, LEFT[1]) if np.min(e[:, m] - e[:, m - 1]) > 1e-6]
    return np.add.reduceat(np.asarray(caps), cuts, axis=1)


def _k_orbits():
    """Label of the orbit of every k under the group (the q grid is the k grid: the stars of ``_stars``)."""
    s = _system()
    W, _ = _group()
    labels = -np.ones(len(s.kpts), dtype=np.int64)
    for ik, k in enumerate(s.kpts):
        if labels[ik] >= 0:
            continue
        for Ws in W:
            labels[int(np.argmin(np.abs(((np.linalg.inv(Ws).T @ k) % 1.0)[None] - s.kpts).sum(1)))] = ik
    return labels


def test_band_caps_match_referee_and_are_mesh_invariant():
    from centroid.refine_objective import value_and_grad
    from centroid.refine_stage import orbit_mean
    one, four = _mesh((1, 1)), _mesh((2, 2))
    lat = np.asarray(FINE, dtype=np.float64)

    # (g1) complete probes on a set with no symmetry: the dense diagonals, k by k and band by band; the J_x identity
    probe_miller, xi = complete_probes()
    exact = _problem(brute_couplings(xi, probe_miller))
    rows = _general_rows()
    got = value_and_grad(exact, rows, FINE, mesh=one)
    want = band_referee(rows / lat)
    tiny = 1e-12 * want[..., 0].max()
    assert got.band_caps.shape == (len(_system().kpts), LEFT[1] - LEFT[0], 3)
    np.testing.assert_allclose(got.band_caps, want, rtol=1e-9, atol=tiny)
    t0, t1, t2 = (got.band_caps[..., i] for i in range(3))
    np.testing.assert_allclose(np.sum(t0 - 2 * t2 + t1) / np.sum(t0), got.j_x, rtol=1e-8)
    assert np.all(t0 > 0) and np.any(np.abs(t1 - t0) > 1e-6 * t0)             # a 20-point fit is not exact

    # (g2) random probes: the estimator of the same couplings
    rng = np.random.default_rng(11)
    xi_r = rng.standard_normal((8, 5, len(probe_miller))) + 1j * rng.standard_normal((8, 5, len(probe_miller)))
    c_r = brute_couplings(xi_r, probe_miller)
    est = value_and_grad(_problem(c_r), rows, FINE, mesh=one)
    np.testing.assert_allclose(est.band_caps, band_referee(rows / lat, couplings=c_r), rtol=1e-9, atol=tiny)

    # (g3) a closed set.  Full q grid: every (k, m) without the reduction, every (k, multiplet) with it (the
    # reduction rotates inside multiplets).  One q per star: the same after the mean over the orbit of each k.
    closed, _ = _orbits([tuple(int(x) * (FINE[0] // BOX[0]) + d for x, d in zip(rep, (0, 0, 7))) for rep in REPS_BOX],
                        FINE)
    reps, mult = _stars()
    star = _problem(brute_couplings(xi[reps], probe_miller, reps), reps, mult)
    ref_c = band_referee(closed / lat)
    want_c = _multiplet_sums(ref_c)
    assert want_c.shape[1] >= 2
    orbits = _k_orbits()
    assert len(np.unique(orbits)) == len(reps) < len(orbits)
    np.testing.assert_allclose(orbit_mean(ref_c, orbits), ref_c, rtol=1e-9, atol=10 * tiny)   # the sums are symmetric
    full_1 = value_and_grad(exact, closed, FINE, mesh=one)
    star_1 = value_and_grad(star, closed, FINE, mesh=one)
    plain_1 = value_and_grad(exact, closed, FINE, mesh=one, ibz=False)
    np.testing.assert_allclose(plain_1.band_caps, ref_c, rtol=1e-8, atol=10 * tiny)
    np.testing.assert_allclose(_multiplet_sums(full_1.band_caps), want_c, rtol=1e-8, atol=10 * tiny)
    assert np.abs(_multiplet_sums(star_1.band_caps) - want_c).max() > 1e-6 * want_c.max()    # not before the mean
    np.testing.assert_allclose(_multiplet_sums(orbit_mean(star_1.band_caps, orbits)), want_c, rtol=1e-8,
                               atol=10 * tiny)

    # (g4) the emulated 2x2 mesh computes what one device computes
    for prob, ref in ((exact, full_1), (star, star_1)):
        multi = value_and_grad(prob, closed, FINE, mesh=four)
        np.testing.assert_allclose(multi.band_caps, ref.band_caps, rtol=1e-10, atol=tiny)
    multi_g = value_and_grad(exact, rows, FINE, mesh=four)
    np.testing.assert_allclose(multi_g.band_caps, got.band_caps, rtol=1e-10, atol=tiny)


def test_the_descent_ends_where_the_callers_criterion_holds():
    from centroid.refine_descent import refine_points
    W, w = _group()
    rows0, _ = _orbits(REPS_BOX, BOX)

    def bowl(rows, lattice):
        d = np.sin(2 * np.pi * rows / np.asarray(lattice, dtype=np.float64))
        return float(np.sum(d ** 2)) + 1.0, 2 * np.pi * np.sin(4 * np.pi * rows / np.asarray(lattice, dtype=np.float64))

    seen = []

    def met(rows):
        seen.append(None if rows is None else rows.copy())
        return len(seen) == 3

    res = refine_points(bowl, rows0, BOX, W, w, AVEC, fine_lattice=FINE, max_iters=60, stop=(5, 0.03), met=met)
    assert res.stop == 'tolerance' and len(res.history) - 1 == 3
    np.testing.assert_array_equal(res.rows, seen[-1])                    # the written set is the iterate that met it
    free = refine_points(bowl, rows0, BOX, W, w, AVEC, fine_lattice=FINE, max_iters=60, stop=(5, 0.03))
    assert free.stop != 'tolerance' and len(free.history) - 1 > 3
