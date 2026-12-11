"""Consolidated LORRAX test suite: ``tests/unit/test_unit_centroid_refine.py``.

Covers: test_centroid_coulomb_refine, test_centroid_refine_policy.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_centroid_coulomb_refine.py
# ==========================================================================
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
    from tests._wave_fixtures import _lazy_import_driver
    kmeans_cli = _lazy_import_driver("centroid.kmeans_cli")
    args = kmeans_cli.build_parser().parse_args(["16"])
    assert args.refine == "auto" and args.refine_iterations == 200 and args.refine_probes is None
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
    p_t = ro._program_full(four, 8, 8, plan, 1e-4, g_bounds, "q", False, nb_i, ns_i, budget=1 << 34)
    p_f = ro._program_full(four, 8, 8, plan, 1e-4, g_bounds, "q", False, nb_i, ns_i, budget=1)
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


# ==========================================================================
# Source: tests/test_centroid_refine_policy.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest

from centroid import refine_stage
from centroid.refine_stage import (OCC_TOL, device_bytes_estimate, exact_translations, occupied_count,
                                   refine_policy)


def test_occupations_within_gw_tolerance_count_as_filled():
    occ = np.zeros((4, 8))
    occ[:, :3] = 1.0 - 3e-9                     # a smeared insulator's edge, insulating for GW
    occ[:, 3:] = 2e-10
    assert occupied_count(occ) == 3
    occ[1, 2] = 1.0 - 10 * OCC_TOL              # a partly filled band at one k: a metal
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        occupied_count(occ)


def test_translations_snapped_to_exact_fractions():
    tau = np.array([[0.5 + 5e-8, 1 / 3 + 3e-7, 0.123456], [0.25, 0.0, 0.75 - 2e-6]])
    got = exact_translations(tau)
    assert got[0, 0] == 0.5 and got[0, 1] == 1 / 3 and got[1, 0] == 0.25 and got[1, 1] == 0.0
    assert got[0, 2] == 0.123456 and got[1, 2] == 0.75 - 2e-6      # not a small fraction / too far: unchanged
    assert np.array_equal(exact_translations(got), got)


def test_memory_estimate_against_the_measured_cases():
    """NiO, 4224 points on 2 x 2 x 2 k: 36.4 GB measured per card; CrI3 144/1018 on 3 x 3 x 1 at the predicted
    2185 points fits an 80 GB card; Si on a 20 x 20 x 20 grid does not, at any useful count."""
    nio = device_bytes_estimate(n_k=8, n_band=606, n_s=2, n_g=3000, n_points=4224, n_q=8, n_probes=16,
                                n_left=64, n_right=606, n_dev=4)
    assert 30e9 < nio < 60e9
    cri3 = device_bytes_estimate(n_k=9, n_band=1018, n_s=2, n_g=76500, n_points=2185, n_q=9, n_probes=16,
                                 n_left=144, n_right=1018, n_dev=4)
    assert cri3 < 0.85 * 80e9
    si = device_bytes_estimate(n_k=8000, n_band=52, n_s=2, n_g=300, n_points=270, n_q=8000, n_probes=16,
                               n_left=16, n_right=52, n_dev=4)
    assert si > 80e9


def _args(**over):
    # refine_step="kernel": these tests are the kernel step's (the default step is the face step)
    base = dict(density_mode="scalar", refine_probes=16, refine_iterations=60, refine_step="kernel")
    base.update(over)
    return SimpleNamespace(**base)


def _wfn():
    return SimpleNamespace(occs=np.repeat([[1.0] * 4 + [0.0] * 8], 8, axis=0), kgrid=(2, 2, 2), shift=(0, 0, 0),
                           kvecs=lambda k: np.array(list(np.ndindex(2, 2, 2))) / 2.0, nspinor=2, ngkmax=500)


def test_auto_decides_and_coulomb_refuses(monkeypatch):
    mesh = SimpleNamespace(devices=np.zeros(4))
    windows, box, group = ((0, 8), (0, 12)), (24, 24, 24), (None, None)
    call = lambda args, deck, n=100, strict=False: refine_policy(args, _wfn(), deck, windows, box, group, n, mesh,
                                                                  strict=strict)
    ok, why = call(_args(density_mode="current"), {"sys_dim": 3})
    assert not ok and "current" in why
    ok, why = call(_args(), None)
    assert not ok and "-i" in why
    ok, why = call(_args(), {"sys_dim": 3, "bispinor": True})
    assert not ok and "bispinor" in why
    with pytest.raises(ValueError, match="GATE refine_bispinor"):
        call(_args(), {"sys_dim": 3, "bispinor": "true"}, strict=True)
    # the static conditions pass (stubbed: they need the Coulomb service); memory decides
    monkeypatch.setattr(refine_stage, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(refine_stage, "_device_limit", lambda deck: 80e9)
    assert call(_args(), {"sys_dim": 3}) == (True, None)
    ok, why = call(_args(), {"sys_dim": 3}, n=200000)
    assert not ok and "GB per card" in why
    with pytest.raises(ValueError, match="GATE refine_memory"):
        call(_args(), {"sys_dim": 3}, n=200000, strict=True)
    # a refusal of the static conditions becomes the reason under auto, and stays a refusal under coulomb
    def smeared(*a, **k):
        raise ValueError("GATE refine_occupations: got: k-point 0 with occupations [0.5]; want: x; why: y; fix: z")
    monkeypatch.setattr(refine_stage, "preflight", smeared)
    ok, why = call(_args(), {"sys_dim": 3})
    assert not ok and why.startswith("refine_occupations: got: k-point 0")
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        call(_args(), {"sys_dim": 3}, strict=True)


def test_a_step_that_merges_points_is_refused_not_fatal():
    """Two points pulled together (J = their squared distance): every trial that would put them on one lattice row
    is refused by the line search; the descent ends with two distinct rows and a lower J."""
    from centroid.refine_descent import refine_points
    box, fine = (8, 8, 8), (64, 64, 64)
    rows = np.array([[1, 1, 1], [5, 5, 5]])
    ident = np.eye(3, dtype=np.int64)[None]

    def pull(r, lattice):
        u = r / np.asarray(lattice, dtype=np.float64)
        d = u[0] - u[1]
        return float(d @ d) + 1e-3, np.stack([2 * d, -2 * d])

    res = refine_points(pull, rows, box, ident, np.zeros((1, 3)), np.eye(3) * 6.0, fine_lattice=fine,
                        max_iters=60, stop=(5, 0.03), accept_cap=True)
    assert len(np.unique(res.rows, axis=0)) == 2 and res.value < res.value_start


def test_exchange_score_and_near_gap_bands():
    """The probe estimate of a set's exchange error: which bands count, the unit, the orbit mean."""
    from centroid.refine_stage import RY_EV, exchange_score, near_gap_bands, orbit_mean

    ev = np.array([-40.0, -40.0, -12.0, -6.0, -3.0, 0.0, 2.0, 5.0]) / RY_EV
    e = np.tile(ev, (4, 1))
    e[1, 5] += 0.3 / RY_EV                                    # the VBM is the maximum over k: threshold -9.7 eV
    assert near_gap_bands(e, (1, 8), 6).tolist() == [False, False, True, True, True, True, True]
    assert near_gap_bands(None, (1, 8), 6) is None and near_gap_bands(e, (1, 8), 0) is None

    # q weights summing to 4: one unit of the sums of (m, k) is RY_EV / 4 eV of |Sigma_x|.  Two k, three bands.
    u = 4.0 / 1e3                                             # the sums that make 1 meV * RY_EV
    caps = np.zeros((2, 3, 3))
    caps[..., 0] = 16.0
    caps[0, :, 1] = 16.0 + np.array([3.0, -1.0, 0.0]) * u     # signed (meV / RY_EV): k0 = [3, -1, 0]
    caps[1, :, 1] = 16.0 + np.array([-1.0, -1.0, 8.0]) * u    #                       k1 = [-1, -1, 8]
    caps[..., 2] = 16.0
    near = np.array([True, True, False])
    got = exchange_score(caps, near, q_weight_sum=4.0)
    np.testing.assert_allclose(got["signed"], RY_EV * np.array([[3.0, -1.0, 0.0], [-1.0, -1.0, 8.0]]), rtol=1e-9)
    np.testing.assert_allclose(got["near_rms"], RY_EV * np.sqrt((9 + 1 + 1 + 1) / 4.0), rtol=1e-9)
    np.testing.assert_allclose(got["near_max"], 3.0 * RY_EV, rtol=1e-9)
    np.testing.assert_allclose(got["near_kmean"], RY_EV * np.sqrt((1.0 + 1.0) / 2.0), rtol=1e-9)   # k-means 1, -1
    np.testing.assert_allclose(got["all_rms"], RY_EV * np.sqrt((9 + 1 + 0 + 1 + 1 + 64) / 6.0), rtol=1e-9)
    np.testing.assert_allclose(got["near_sx"], RY_EV * 16.0 / 4.0, rtol=1e-9)
    assert got["near_bands"] == 2
    assert exchange_score(caps, None, q_weight_sum=4.0)["near_bands"] == 3              # no energies: every band

    # one q per star: both k in one orbit, the sums are averaged over it before anything is read
    np.testing.assert_allclose(orbit_mean(caps, np.array([7, 7]))[0], caps.mean(axis=0))
    star = exchange_score(caps, near, q_weight_sum=4.0, k_class=np.array([7, 7]))
    np.testing.assert_allclose(star["near_rms"], RY_EV * 1.0, rtol=1e-9)                # [1, -1] at both k
    np.testing.assert_allclose(star["near_kmean"], star["near_rms"], rtol=1e-12)
    two = exchange_score(caps, near, q_weight_sum=4.0, k_class=np.array([0, 1]))        # orbits of one k: no change
    np.testing.assert_allclose(two["signed"], got["signed"], rtol=1e-12)


def test_exchange_row_says_how_the_start_was_chosen():
    """The stage's exchange error row: met at the first start, met later, not met, or --starts K."""
    from tests._wave_fixtures import _lazy_import_driver
    kmeans_cli = _lazy_import_driver("centroid.kmeans_cli")
    r = dict(x_near=3.21, x_near_max=9.5, x_near_bands=36)
    head = "3.21 meV rms (max 9.50) over k and the 36 bands within 10 eV of the gap, estimated from the probes; 5 meV asked"
    assert kmeans_cli._exchange_text(r, 5.0, 1, 3, True, False) == head
    assert kmeans_cli._exchange_text(r, 5.0, 2, 3, True, False) == head + "; start 2 is the first to meet it"
    assert kmeans_cli._exchange_text(r, 5.0, 6, 6, False, True) == head + "; the lowest of 6 starts"
    late = kmeans_cli._exchange_text(dict(r, x_near=6.1), 5.0, 3, 3, False, False)
    assert "the lowest of 3 starts, none meets it" in late and "a larger count lowers it" in late
    assert kmeans_cli.FEW_ORBITS == 12 and kmeans_cli.FEW_ORBIT_STARTS == 10 and kmeans_cli.MORE_STARTS == 3


# ==========================================================================
# Source: hsuite --refine auto + n_centroids auto unit coverage
# ==========================================================================
def test_hsuite_kmeans_auto_refine_policy_and_comparator(tmp_path):
    """Verify hsuite's ``kmeans_auto_refine`` stage wiring, H2- vs Na refine_policy,
    and ``auto_refine_centroid_problems`` comparator end-to-end on CPU."""
    import logging
    from pathlib import Path
    import shutil
    from types import SimpleNamespace
    import numpy as np
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import Mesh
    import symmetry_maps
    from wfn_loader import WfnLoader
    from gw.gw_config import read_lorrax_input
    from centroid.count_rule import count_rule_for_windows
    from centroid.kmeans_isdf import BOHR_TO_ANG, weighted_kmeans_jax
    from centroid.production_output import format_centroid_header
    from centroid.refine_stage import (
        prepare_refine_context,
        receipt_line,
        refine_policy,
        refine_selection,
    )
    from centroid.sampling_metric import build_feature_metric_diagonal
    from file_io.centroids import write_centroid_file
    from tests.hsuite import chain

    # 1. Stage registration & self-verifying contract
    stage_map = {name: (mod, argv) for name, mod, argv in chain.STAGES}
    assert "kmeans_auto_refine" in stage_map
    mod, argv = stage_map["kmeans_auto_refine"]
    assert mod == "centroid.kmeans_cli"
    assert argv[:5] == ["auto", "-i", "gnppm.in", "--refine", "auto"]
    assert "--out-suffix" in argv and "_auto_refine" in argv
    assert chain.CHECKS["kmeans_auto_refine"] == {"auto_refine_centroid": "_auto_refine"}
    assert "kmeans_auto_refine" in chain.REQUIRED_LINES
    assert "kmeans_auto_refine" in chain._PREPARE

    # 2. Live refine_policy on H2- (insulator -> True) vs bcc Na (metal -> False)
    h2_dir = tmp_path / "h2"
    shutil.copytree(Path(__file__).resolve().parents[1] / "hsuite" / "fixture", h2_dir)
    chain.ensure_auto_refine_deck(h2_dir)
    deck_h2 = read_lorrax_input(str(h2_dir / "gnppm.in"))
    wfn_h2 = WfnLoader(str(h2_dir / "WFN.h5"))
    sym_h2 = wfn_h2.symmetry()
    fft_h2 = tuple(int(v) for v in wfn_h2.fft_grid)
    devs = jax.devices("cpu")
    side = 2 if len(devs) >= 4 else 1
    mesh = Mesh(np.array(devs[: side * side]).reshape(side, side), ("x", "y"))
    wfn_h2.adopt_mesh(mesh)
    R, Rinv, tau = symmetry_maps.recover_atomic_space_group(
        np.asarray(wfn_h2.avec), np.asarray(wfn_h2.atom_crys), np.asarray(wfn_h2.atom_types)
    )
    args = SimpleNamespace(
        density_mode="scalar", refine="auto", refine_probes=16, refine_iterations=200,
        seed=42, fit_window=None, sigma_ncond=2, tolerance=5.0,
        refine_step="kernel",                   # the kernel step's context and descent are what this test drives
    )
    windows = ((0, 5), (0, 7))
    ok_h2, reason_h2 = refine_policy(args, wfn_h2, deck_h2, windows, fft_h2, (Rinv, tau), 16, mesh, strict=False)
    assert ok_h2 is True and reason_h2 is None

    na_dir = tmp_path / "na"
    shutil.copytree(Path(__file__).resolve().parents[1] / "hsuite" / "fixture_na", na_dir)
    chain.write_na_deck(na_dir)
    deck_na = read_lorrax_input(str(na_dir / "na.in"))
    wfn_na = WfnLoader(str(na_dir / "WFN.h5"))
    wfn_na.adopt_mesh(mesh)
    R_na, Rinv_na, tau_na = symmetry_maps.recover_atomic_space_group(
        np.asarray(wfn_na.avec), np.asarray(wfn_na.atom_crys), np.asarray(wfn_na.atom_types)
    )
    ok_na, reason_na = refine_policy(
        args, wfn_na, deck_na, ((0, 8), (0, 13)), tuple(int(v) for v in wfn_na.fft_grid),
        (Rinv_na, tau_na), 56, mesh, strict=False,
    )
    assert ok_na is False and "refine_occupations" in (reason_na or "")

    # 3. End-to-end auto count rule + Coulomb refinement + chain comparator (green + red twin)
    diag, (rho_l, rho_r) = build_feature_metric_diagonal(
        wfn_h2, sym_h2, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh,
        verbose=False, return_densities=True, density_windows=windows,
    )
    rule, _ = count_rule_for_windows(
        left=windows[0], right=windows[1], nspinor=int(wfn_h2.nspinor),
        n_occ_bands=int(wfn_h2.nelec), n_electrons=float(wfn_h2.num_electrons),
        atomic_numbers=[int(z) for z in np.asarray(wfn_h2.atom_types)],
        tolerance_mev=5.0, densities=(rho_l, rho_r), cell_volume=float(wfn_h2.cell_volume),
    )
    n_auto = rule.predicted(True)
    assert n_auto >= 16
    avec_ang = np.asarray(wfn_h2.avec) * float(wfn_h2.alat) * BOHR_TO_ANG
    weight = np.maximum(diag, 0.0) ** (5.0 / 6.0)
    _, centroids, _, _ = weighted_kmeans_jax(
        avec_ang, weight, N_c=int(np.ceil(n_auto / len(R))), seed=42,
        mesh=mesh, mesh_axis=("x", "y"), R=R, Rinv=Rinv, tau=tau, return_labels=False,
    )
    rows, _ = symmetry_maps.unfold_orbits_on_lattice(
        symmetry_maps.snap_representatives_to_lattice(np.asarray(centroids), fft_h2, Rinv, tau),
        fft_h2, Rinv, tau,
    )
    ctx = prepare_refine_context(
        args, wfn_h2, sym_h2, fft_h2, group=(Rinv, tau), windows=windows,
        deck=deck_h2, mesh=mesh, log=logging.getLogger("test_hsuite_auto_refine"),
    )
    res = refine_selection(
        args, wfn_h2, sym_h2, rows, fft_h2, group=(Rinv, tau), windows=windows,
        deck=deck_h2, mesh=mesh, log=logging.getLogger("test_hsuite_auto_refine"),
        accept_cap=True, context=ctx,
    )
    assert res.receipt["j_end"] < res.receipt["j_start"]
    assert res.receipt["closed_wfn_ops"] is True
    hdr = format_centroid_header(
        feature_fit="hsuite auto refine", source_wfn="WFN.h5", weight_label="occupied",
        num_electrons=3.0, occupied_boundary=3, fft_grid=fft_h2, kgrid=(5, 5, 1), shift=(0, 0, 0),
        seed=42, requested=n_auto, candidates=len(rows), written=len(res.rows),
        pruning="not applied", prune_rank=None, prune_left=windows[0], prune_right=windows[1],
        prune_label="deck", orbit_aware=True, n_sym=len(R), density_mode="scalar",
        pool=len(rows), lattice=res.lattice,
    ) + "\n" + receipt_line(res.receipt)
    cfile = h2_dir / f"centroids_frac_{len(res.rows)}_auto_refine.txt"
    write_centroid_file(str(cfile), res.rows, res.lattice, fft_h2, header=hdr)
    (h2_dir / "kmeans_auto_refine.out").write_text(
        f"  refine  coulomb (auto)\n  count   auto: {n_auto} = the count rule\n"
    )
    assert chain.auto_refine_centroid_problems(h2_dir, "kmeans_auto_refine", "_auto_refine") == []
    # Red twin: broken J descent must fail comparator
    cfile.write_text(cfile.read_text().replace(
        f"-> {res.receipt['j_end']:.6e}", f"-> {res.receipt['j_start'] * 2.0:.6e}"
    ))
    bad = chain.auto_refine_centroid_problems(h2_dir, "kmeans_auto_refine", "_auto_refine")
    assert any("strict J descent" in p for p in bad), bad


# ==========================================================================
# Source: 4 Pareto-proven exact-G Coulomb refinement speedups
# ==========================================================================
def test_choose_refine_kgrid_and_coarse_q_stars():
    """Verify k-axis downsampling table (1..24), hex/cubic invariance, mixed-stride & shift guards, and coarse q-stars."""
    from centroid.refine_stage import _choose_refine_kgrid, q_stars_for_context

    want_axis = {
        1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 3, 7: 7, 8: 4, 9: 3, 10: 5, 11: 11, 12: 4,
        13: 13, 14: 7, 15: 3, 16: 4, 17: 17, 18: 3, 19: 19, 20: 4, 21: 3, 22: 22, 23: 23, 24: 4,
    }
    for n, tgt in want_axis.items():
        kg_c, st = _choose_refine_kgrid((n, 1, 1), None)
        assert kg_c == (tgt, 1, 1) and st == (n // tgt, 1, 1), (n, kg_c, st)

    # Hexagonal C6 + TRS: 8x8x1 -> 4x4x1, 6x6x1 -> 3x3x1, 3x3x1 -> unchanged
    c6 = np.array([[0, -1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.int64)
    hex_mats = np.stack([np.linalg.matrix_power(c6, p) for p in range(6)]
                        + [-np.linalg.matrix_power(c6, p) for p in range(6)])
    sym_hex = SimpleNamespace(sym_mats_k=hex_mats)
    assert _choose_refine_kgrid((8, 8, 1), sym_hex) == ((4, 4, 1), (2, 2, 1))
    assert _choose_refine_kgrid((6, 6, 1), sym_hex) == ((3, 3, 1), (2, 2, 1))
    assert _choose_refine_kgrid((3, 3, 1), sym_hex) == ((3, 3, 1), (1, 1, 1))

    # Cubic swap/inversion: 8x8x8 -> 4x4x4, 4x4x4 -> unchanged
    swap_xy = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    sym_cub = SimpleNamespace(sym_mats_k=np.stack([np.eye(3, dtype=np.int64), swap_xy, -np.eye(3, dtype=np.int64)]))
    assert _choose_refine_kgrid((8, 8, 8), sym_cub) == ((4, 4, 4), (2, 2, 2))
    assert _choose_refine_kgrid((4, 4, 4), sym_cub) == ((4, 4, 4), (1, 1, 1))

    # Anisotropic sublattice invariance: (target_a * S_{ab}) % target_b == 0
    # (8, 4, 4) -> (4, 4, 4) IS swap_xy-invariant; (6, 4, 4) -> (3, 4, 4) and (10, 8, 8) -> (5, 4, 4) are NOT
    assert _choose_refine_kgrid((8, 4, 4), sym_cub) == ((4, 4, 4), (2, 1, 1))
    assert _choose_refine_kgrid((6, 4, 4), sym_cub) == ((6, 4, 4), (1, 1, 1))
    assert _choose_refine_kgrid((10, 8, 8), sym_cub) == ((10, 8, 8), (1, 1, 1))
    # Shear S = [[1, 2, 0], [0, 1, 0], [0, 0, 1]]: preserves (18, 12, 1) and stride (6, 3, 1), but breaks (3, 4, 1);
    # preserves both (12, 8, 1) and (4, 4, 1) despite stride (3, 2, 1).
    shear = np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    sym_shear = SimpleNamespace(sym_mats_k=np.stack([np.eye(3, dtype=np.int64), shear]))
    assert _choose_refine_kgrid((18, 12, 1), sym_shear) == ((18, 12, 1), (1, 1, 1))
    assert _choose_refine_kgrid((12, 8, 1), sym_shear) == ((4, 4, 1), (3, 2, 1))
    # active_symmetry_rows filters inactive ops
    sym_inactive = SimpleNamespace(sym_mats_k=sym_shear.sym_mats_k, active_symmetry_rows=np.array([0]))
    assert _choose_refine_kgrid((18, 12, 1), sym_inactive) == ((3, 4, 1), (6, 3, 1))

    # Shifted grid symmetry guard: (0.5, 0.5, 0.5) on 8x8x8 breaks -I under stride (2,2,2),
    # (0.5, 0, 0) on 8x8x1 breaks swap_xy under stride (2,2,1), whereas shift along z=(0,0,0.5) still downsamples
    assert _choose_refine_kgrid((8, 8, 8), sym_cub, shift=(0.5, 0.5, 0.5)) == ((8, 8, 8), (1, 1, 1))
    assert _choose_refine_kgrid((8, 8, 1), sym_cub, shift=(0.5, 0.0, 0.0)) == ((8, 8, 1), (1, 1, 1))
    assert _choose_refine_kgrid((8, 8, 1), sym_hex, shift=(0.0, 0.0, 0.5)) == ((4, 4, 1), (2, 2, 1))

    # Coarse q_stars_for_context on hex 8x8x1 -> 4x4x1
    from gw import qgrid_symmetry
    kx, ky, kz = np.meshgrid(np.arange(8), np.arange(8), np.arange(1), indexing="ij")
    k_int = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=1)
    # Partition 8x8x1 into hex stars
    star_id = np.full(64, -1, dtype=np.int64)
    nxt = 0
    for i in range(64):
        if star_id[i] >= 0:
            continue
        imgs = (hex_mats @ k_int[i]) % np.array([8, 8, 1])
        flat = np.ravel_multi_index(tuple(imgs.T), (8, 8, 1))
        star_id[flat] = nxt
        nxt += 1
    sym_mock = SimpleNamespace(kvecs_asints=k_int, irr_idx_q=star_id)
    cx, cy, cz = np.meshgrid(np.arange(4), np.arange(4), np.arange(1), indexing="ij")
    q_c = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1) / np.array([4.0, 4.0, 1.0])
    ctx = SimpleNamespace(kgrid_full=(8, 8, 1), kgrid_refine=(4, 4, 1), coarse_k_idx=np.arange(16), q_all=q_c)
    orig = qgrid_symmetry.resolve_qgrid_symmetry_tables
    try:
        qgrid_symmetry.resolve_qgrid_symmetry_tables = lambda **kw: SimpleNamespace(use_ibz=True)
        reps, weights, use_ibz = q_stars_for_context(sym_mock, np.zeros((1, 3), dtype=np.int64), (12, 12, 12), ctx)
        assert use_ibz is True and int(weights.sum()) == 16 and len(reps) < 16
        qgrid_symmetry.resolve_qgrid_symmetry_tables = lambda **kw: SimpleNamespace(use_ibz=False)
        reps_f, weights_f, use_ibz_f = q_stars_for_context(sym_mock, np.zeros((1, 3), dtype=np.int64), (12, 12, 12), ctx)
        assert use_ibz_f is False and len(reps_f) == 16 and np.all(weights_f == 1.0)
    finally:
        qgrid_symmetry.resolve_qgrid_symmetry_tables = orig


def test_coulomb_table_kgrid_override_scales_head_cleanly():
    """Passing ``kgrid=kgrid_c`` to ``coulomb_table`` scales the q=0 head to match the coarse q-grid identically."""
    from centroid.refine_stage import coulomb_table

    avec_3d = np.diag([6.0, 6.0, 6.0])
    bvec_3d = 2.0 * np.pi * np.linalg.inv(avec_3d).T
    omega_3d = float(np.linalg.det(avec_3d))
    wfn_full = SimpleNamespace(blat=1.0, bvec=bvec_3d, cell_volume=omega_3d, ecutwfc=20.0, kgrid=np.array([8, 8, 8]))
    wfn_coarse = SimpleNamespace(blat=1.0, bvec=bvec_3d, cell_volume=omega_3d, ecutwfc=20.0, kgrid=np.array([4, 4, 4]))
    deck_3d = dict(sys_dim=3, bare_coulomb_cutoff=None, mc_average_vcoul_body=False,
                   use_bgw_vcoul=False, mc_average_placement="off", bgw_metal_q0_treatment="exact",
                   head_minibz_average=True)
    qpts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
    miller = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int32)

    v_full = coulomb_table(deck_3d, wfn_full, qpts, miller)
    v_override = coulomb_table(deck_3d, wfn_full, qpts, miller, kgrid=(4, 4, 4))
    v_native = coulomb_table(deck_3d, wfn_coarse, qpts, miller)
    np.testing.assert_allclose(v_override, v_native, rtol=1e-13, atol=1e-15)
    assert v_override[0, 0] > 0.0 and v_full[0, 0] > v_override[0, 0]
    np.testing.assert_allclose(v_full[0, 0] / v_override[0, 0], 4.0, rtol=1e-2)  # 3D head scales as N_q^(2/3)
    np.testing.assert_allclose(v_override[:, 1:], v_full[:, 1:], rtol=1e-13)

    # Explicit vhead + whead_0freq override rescales by exact q0_average(kgrid) / q0_average(kgrid_full)
    from vcoul import CoulombGeometry, get_kernel
    geom_3d = CoulombGeometry.from_wfn(wfn_full)
    q0_3d_full = float(np.real(complex(get_kernel(3).q0_average(geom_3d, (8, 8, 8), epshead=1.0, analytic_sphere=True)[0])))
    q0_3d_coarse = float(np.real(complex(get_kernel(3).q0_average(geom_3d, (4, 4, 4), epshead=1.0, analytic_sphere=True)[0])))
    deck_ov = dict(deck_3d, vhead=12.0, whead_0freq=1.0)
    v_ov_full = coulomb_table(deck_ov, wfn_full, qpts, miller)
    v_ov_coarse = coulomb_table(deck_ov, wfn_full, qpts, miller, kgrid=(4, 4, 4))
    np.testing.assert_allclose(v_ov_full[0, 0], 12.0 / omega_3d, rtol=1e-13)
    np.testing.assert_allclose(v_ov_coarse[0, 0], (12.0 / omega_3d) * (q0_3d_coarse / q0_3d_full), rtol=1e-13)
    np.testing.assert_allclose(v_ov_coarse[0, 0] / v_ov_full[0, 0], 0.25, rtol=1e-2)  # 3D: N_k^(2/3) -> 1/4, not 1/8
    np.testing.assert_allclose(v_ov_coarse[:, 1:], v_ov_full[:, 1:], rtol=1e-13)
    # Exact parity with unset vhead when explicit vhead == q0_average(full)
    v_ov_parity = coulomb_table(dict(deck_3d, vhead=q0_3d_full, whead_0freq=1.0), wfn_full, qpts, miller, kgrid=(4, 4, 4))
    np.testing.assert_allclose(v_ov_parity, v_override, rtol=1e-13, atol=1e-15)

    wfn_2d = SimpleNamespace(blat=1.0, bvec=bvec_3d, cell_volume=omega_3d, ecutwfc=20.0, kgrid=np.array([8, 8, 1]))
    geom_2d = CoulombGeometry.from_wfn(wfn_2d)
    q0_2d_full = float(np.real(complex(get_kernel(2).q0_average(geom_2d, (8, 8, 1), epshead=1.0)[0])))
    q0_2d_coarse = float(np.real(complex(get_kernel(2).q0_average(geom_2d, (4, 4, 1), epshead=1.0)[0])))
    deck_2d_unset = dict(deck_3d, sys_dim=2, head_minibz_average=False)
    deck_2d_ov = dict(deck_2d_unset, vhead=12.0, whead_0freq=1.0)
    v_2d_full = coulomb_table(deck_2d_ov, wfn_2d, qpts, miller)
    v_2d_coarse = coulomb_table(deck_2d_ov, wfn_2d, qpts, miller, kgrid=(4, 4, 1))
    np.testing.assert_allclose(v_2d_coarse[0, 0], v_2d_full[0, 0] * (q0_2d_coarse / q0_2d_full), rtol=1e-13)
    v_2d_unset_c = coulomb_table(deck_2d_unset, wfn_2d, qpts, miller, kgrid=(4, 4, 1))
    v_2d_parity = coulomb_table(dict(deck_2d_unset, vhead=q0_2d_full, whead_0freq=1.0), wfn_2d, qpts, miller, kgrid=(4, 4, 1))
    np.testing.assert_allclose(v_2d_parity, v_2d_unset_c, rtol=1e-13, atol=1e-15)


def test_virtual_band_sketch_exactness_and_ibz_invariance():
    """Verify ``_build_virtual_sketch`` properties, exact orthogonal invariance, and ``< 1e-13`` IBZ parity."""
    from centroid.refine_objective import IBZKTable, RefineProblem, value_and_grad
    from centroid.refine_probes import draw_probes, project_probes
    from centroid.refine_stage import (
        VIRTUAL_SKETCH_TARGET,
        _build_virtual_sketch,
        _sketch_ibz_table,
        _sketch_psi_bands,
        _unfold_child_psi_G,
    )

    # (1) Threshold & orthogonality properties
    assert _build_virtual_sketch(100, 16) is None
    assert _build_virtual_sketch(144 + VIRTUAL_SKETCH_TARGET, 144) is None
    s_mat = _build_virtual_sketch(1018, 144, seed=7)
    assert s_mat is not None and s_mat.shape == (VIRTUAL_SKETCH_TARGET, 874) and s_mat.dtype == np.float64
    np.testing.assert_allclose(s_mat @ s_mat.T, (874.0 / VIRTUAL_SKETCH_TARGET) * np.eye(VIRTUAL_SKETCH_TARGET),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(np.trace(s_mat.T @ s_mat)), 874.0, rtol=1e-12)
    assert np.array_equal(s_mat, _build_virtual_sketch(1018, 144, seed=7))
    assert not np.array_equal(s_mat, _build_virtual_sketch(1018, 144, seed=8))

    # (2) End-to-end synthetic multi-band test with IBZ unfolding (both spatial ops and TRS)
    s = _system()
    W, w = _group()
    mesh = _mesh((1, 1))
    # Build 16 synthetic virtual bands on top of exact bands [0..4) by unfolding IBZ parents cleanly
    # Parent k indices on the 2x2x2 C4v grid: find orbits under W (+ TRS via -W)
    nk, _, ns, ng = s.psi.shape
    l_top = N_OCC  # 4 exact bands
    n_vir = 12
    nb_full = l_top + n_vir
    rng = np.random.default_rng(19)
    # Build IBZ mapping over s.kpts using W (and -W for TRS)
    parent_k_list, k_to_ibz = [], np.zeros(nk, dtype=np.int32)
    R_k = np.zeros((nk, 3, 3), dtype=np.float64)
    tau_k = np.zeros((nk, 3), dtype=np.float64)
    is_trs = np.zeros(nk, dtype=bool)
    k_to_uniq = np.zeros(nk, dtype=np.int32)
    seen_k: dict[int, int] = {}
    for ik in range(nk):
        if ik in seen_k:
            continue
        p_slot = len(parent_k_list)
        parent_k_list.append(ik)
        seen_k[ik] = p_slot
        k_to_ibz[ik] = p_slot
        R_k[ik] = np.eye(3)
        for s_i in range(len(W)):
            for tr in (False, True):
                sign = -1.0 if tr else 1.0
                k_img = (sign * (s.kpts[ik] @ W[s_i])) % 1.0
                jk = int(np.argmin(np.abs(s.kpts - k_img[None, :]).sum(axis=1)))
                if jk not in seen_k:
                    seen_k[jk] = p_slot
                    k_to_ibz[jk] = p_slot
                    R_k[jk] = W[s_i].astype(np.float64)
                    tau_k[jk] = w[s_i]
                    is_trs[jk] = tr
                    k_to_uniq[jk] = s_i
    parent_k = np.array(parent_k_list, dtype=np.int32)
    assert len(parent_k) < nk
    tbl_full = IBZKTable(
        nk=nk, nk_ibz=len(parent_k), nb=nb_full, parent_k=parent_k, k_to_ibz=k_to_ibz,
        R_k=R_k, tau_k=tau_k, is_trs=is_trs, D_spin=np.ones((nk, 1, 1), dtype=np.complex128),
        u_blocks=[None] * nk, R_uniq=W.astype(np.float64), tau_uniq=w.astype(np.float64),
        k_to_uniq=k_to_uniq, k_parent_vec=s.kpts[parent_k[k_to_ibz]], is_sym_exact=True,
    )
    # Populate parent wavefunctions (exact prefix + synthetic virtual bands), unfold children exactly
    psi_ibz_full = np.zeros((len(parent_k), nb_full, ns, ng), dtype=np.complex128)
    for p_slot, p_ik in enumerate(parent_k):
        psi_ibz_full[p_slot, :l_top] = s.psi[p_ik, :l_top]
        lv = s.live[p_ik]
        ng_lv = int(np.count_nonzero(lv))
        raw = rng.standard_normal((n_vir, ng_lv)) + 1j * rng.standard_normal((n_vir, ng_lv))
        q_v, _ = np.linalg.qr(raw.T, mode="reduced")
        psi_ibz_full[p_slot, l_top:, 0, lv] = q_v
    psi_bz_full = np.stack([_unfold_child_psi_G(psi_ibz_full, tbl_full, ki, s.miller, s.live, s.kpts)
                            for ki in range(nk)])

    # Sketch n_vir=12 -> r_v=6
    r_v = 6
    s_vir = _build_virtual_sketch(nb_full, l_top, target=r_v, seed=3)
    assert s_vir is not None and s_vir.shape == (r_v, n_vir)
    nb_eff = l_top + r_v
    psi_ibz_sk = _sketch_psi_bands(psi_ibz_full, l_top, s_vir)
    psi_bz_sk = _sketch_psi_bands(psi_bz_full, l_top, s_vir)
    tbl_sk = _sketch_ibz_table(tbl_full, nb_eff, l_top)
    assert tbl_sk is not None and tbl_sk.nb == nb_eff and tbl_sk.k_perm_grp is None

    # Verify child unfolding of sketched parent matches sketching of unfolded child to < 1e-14
    for ki in range(nk):
        unfolded = _unfold_child_psi_G(psi_ibz_sk, tbl_sk, ki, s.miller, s.live, s.kpts)
        np.testing.assert_allclose(unfolded, psi_bz_sk[ki], atol=1e-14, rtol=1e-13)

    # Project probes and compare sketched IBZ vs sketched full-BZ value_and_grad (< 1e-13!)
    probe_miller, _ = complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(BOX)).T, BOX)
    xi = draw_probes(np.sqrt(np.stack(s.vq)[:, flat]), n_random=7, n_det=1, seed=5)
    closed, _ = _orbits(REPS_BOX, BOX)

    prob_bz_sk = RefineProblem(
        read_psi_G=lambda k: psi_bz_sk[int(k)], miller=s.miller, live=s.live, kpts=s.kpts,
        kq=s.kq, couplings=None, q_weight=np.ones(nk), left=(0, l_top), right=(0, nb_eff),
        n_occ=l_top, ridge_rel=RIDGE,
    )
    c_bz_sk = project_probes(prob_bz_sk, s.kpts, probe_miller, xi, fft_grid=BOX, mesh=mesh)
    prob_bz_sk = prob_bz_sk._replace(couplings=c_bz_sk)

    parent_map = {int(parent_k[p]): p for p in range(len(parent_k))}
    prob_ibz_sk = prob_bz_sk._replace(
        read_psi_G=lambda k: psi_ibz_sk[parent_map[int(k)]] if int(k) in parent_map else psi_bz_sk[int(k)],
        ibz_table=tbl_sk,
    )
    c_ibz_sk = project_probes(prob_ibz_sk._replace(couplings=None), s.kpts, probe_miller, xi, fft_grid=BOX, mesh=mesh)
    np.testing.assert_allclose(np.asarray(c_ibz_sk), np.asarray(c_bz_sk), atol=1e-12 * float(np.abs(c_bz_sk).max()))
    prob_ibz_sk = prob_ibz_sk._replace(couplings=c_ibz_sk)

    val_bz = value_and_grad(prob_bz_sk, closed, BOX, mesh=mesh, ibz=False)
    val_ibz = value_and_grad(prob_ibz_sk, closed, BOX, mesh=mesh, ibz=True)
    assert abs(val_ibz.value - val_bz.value) < 1e-13 * max(1.0, abs(val_bz.value))
    assert abs(val_ibz.j_v - val_bz.j_v) < 1e-13 * max(1.0, abs(val_bz.j_v))
    assert abs(val_ibz.j_x - val_bz.j_x) < 1e-13 * max(1.0, abs(val_bz.j_x))
    np.testing.assert_allclose(val_ibz.grad, val_bz.grad, rtol=1e-12, atol=1e-13 * max(1.0, float(np.abs(val_bz.grad).max())))

    # Also verify J_v parity: sketched J_v is bounded and close to full J_v (and exact under full orthogonal rotation)
    prob_full = RefineProblem(
        read_psi_G=lambda k: psi_bz_full[int(k)], miller=s.miller, live=s.live, kpts=s.kpts,
        kq=s.kq, couplings=None, q_weight=np.ones(nk), left=(0, l_top), right=(0, nb_full),
        n_occ=l_top, ridge_rel=RIDGE,
    )
    c_full = project_probes(prob_full, s.kpts, probe_miller, xi, fft_grid=BOX, mesh=mesh)
    val_full = value_and_grad(prob_full._replace(couplings=c_full), closed, BOX, mesh=mesh, ibz=False)
    assert 0.0 < val_bz.j_v < 1.0 and abs(val_bz.j_v - val_full.j_v) < 0.25 * max(val_full.j_v, 0.1)


def test_resolve_refine_probes_and_preflight():
    """Verify adaptive probe schedule and preflight acceptance of ``refine_probes=None``."""
    from centroid.refine_stage import preflight, resolve_refine_probes

    assert resolve_refine_probes(None, 1) == 16
    assert resolve_refine_probes(None, 4) == 16
    assert resolve_refine_probes(None, 5) == 13
    assert resolve_refine_probes(None, 8) == 8
    assert resolve_refine_probes(None, 9) == 8
    assert resolve_refine_probes(None, 16) == 8
    assert resolve_refine_probes(0, 16) == 8
    assert resolve_refine_probes(24, 16) == 24
    assert resolve_refine_probes(16, 64) == 16
    assert resolve_refine_probes(None, 8, n_g=2313) == 16
    assert resolve_refine_probes(None, 9, n_g=81345) == 8

    wfn = SimpleNamespace(occs=np.repeat([[1.0] * 4 + [0.0] * 4], 2, axis=0),
                          blat=1.0, bvec=np.eye(3), cell_volume=100.0, ecutwfc=10.0, kgrid=np.array([2, 1, 1]))
    deck = dict(sys_dim=3, bare_coulomb_cutoff=10.0, mc_average_vcoul_body=False, head_correction="off",
                use_bgw_vcoul=False, mc_average_placement="off", bgw_metal_q0_treatment="exact")
    # refine_probes=None passes preflight cleanly; explicit < 2 still refuses GATE refine_options
    # refine_step="kernel": the adaptive probe count is the kernel step's
    preflight(SimpleNamespace(density_mode="scalar", refine_probes=None, refine_iterations=20, refine_step="kernel"),
              wfn, deck, ((0, 4), (0, 8)))
    with pytest.raises(ValueError, match="GATE refine_options"):
        preflight(SimpleNamespace(density_mode="scalar", refine_probes=1, refine_iterations=20, refine_step="kernel"),
                  wfn, deck, ((0, 4), (0, 8)))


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
    from centroid.refine_objective import band_caps, value_and_grad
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
    np.testing.assert_allclose(band_caps(exact, rows, FINE, mesh=one), got.band_caps, rtol=1e-13, atol=tiny)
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

    # (g4) the emulated 2x2 mesh (including use_ub=True & standalone band_caps) computes what one device computes
    for prob, ref in ((exact, full_1), (star, star_1)):
        multi = value_and_grad(prob, closed, FINE, mesh=four)
        np.testing.assert_allclose(multi.band_caps, ref.band_caps, rtol=1e-10, atol=tiny)
        np.testing.assert_allclose(band_caps(prob, closed, FINE, mesh=four), ref.band_caps, rtol=1e-10, atol=tiny)
    multi_ub = value_and_grad(exact, closed, FINE, mesh=four, use_ub=True)
    np.testing.assert_allclose(_multiplet_sums(multi_ub.band_caps), want_c, rtol=1e-8, atol=10 * tiny)
    multi_g = value_and_grad(exact, rows, FINE, mesh=four)
    np.testing.assert_allclose(multi_g.band_caps, got.band_caps, rtol=1e-10, atol=tiny)


def test_ibz_sharded_reader_zero_wfn_rereads_and_context_metadata(monkeypatch, tmp_path):
    """Prove IBZ ng-sharded WFN is read at most ONCE per parent across project_probes + refine + band_caps,
    and verify ctx.energies (under virtual sketching) & ctx.k_class (under k-downsampling)."""
    import logging
    import shutil
    from centroid import refine_descent as rd
    from centroid import refine_objective as ro
    from centroid import refine_probes as rp
    from centroid import refine_stage as rs
    from gw.gw_config import read_lorrax_input
    from tests.hsuite import chain
    from wfn_loader import IBZRows, WfnLoader

    assert rd._MAX_LS_EVALS == 10
    four = _mesh((2, 2))
    s = _system()
    W, w = _group()
    nk, nb, ns, ng = s.psi.shape

    # Build an exact scalar-gauge IBZ table from the C4v parent wavefunctions (R_s = W_s^-1: R_s (u' - w_s) = u)
    W_inv = np.rint(np.linalg.inv(W)).astype(np.int64)
    parent_k_list, k_to_ibz = [], np.zeros(nk, dtype=np.int32)
    R_k = np.zeros((nk, 3, 3), dtype=np.float64)
    tau_k = np.zeros((nk, 3), dtype=np.float64)
    is_trs = np.zeros(nk, dtype=bool)
    k_to_uniq = np.zeros(nk, dtype=np.int32)
    seen_k: dict[int, int] = {}
    for ik in range(nk):
        if ik in seen_k:
            continue
        p_slot = len(parent_k_list)
        parent_k_list.append(ik)
        seen_k[ik] = p_slot
        k_to_ibz[ik] = p_slot
        R_k[ik] = np.eye(3)
        for s_i in range(len(W)):
            for tr in (False, True):
                sign = -1.0 if tr else 1.0
                k_img = (sign * (s.kpts[ik] @ W_inv[s_i])) % 1.0
                jk = int(np.argmin(np.abs(s.kpts - k_img[None, :]).sum(axis=1)))
                if jk not in seen_k:
                    seen_k[jk] = p_slot
                    k_to_ibz[jk] = p_slot
                    R_k[jk] = W_inv[s_i].astype(np.float64)
                    tau_k[jk] = w[s_i]
                    is_trs[jk] = tr
                    k_to_uniq[jk] = s_i
    parent_k = np.array(parent_k_list, dtype=np.int32)
    nk_ibz = len(parent_k)
    assert nk_ibz < nk
    tbl = ro.IBZKTable(
        nk=nk, nk_ibz=nk_ibz, nb=nb, parent_k=parent_k, k_to_ibz=k_to_ibz,
        R_k=R_k, tau_k=tau_k, is_trs=is_trs, D_spin=np.ones((nk, 1, 1), dtype=np.complex128),
        u_blocks=[None] * nk, R_uniq=W_inv.astype(np.float64), tau_uniq=w.astype(np.float64),
        k_to_uniq=k_to_uniq, k_parent_vec=s.kpts[parent_k[k_to_ibz]], is_sym_exact=True,
    )
    psi_ibz = np.ascontiguousarray(s.psi[parent_k])
    psi_bz = np.stack([rs._unfold_child_psi_G(psi_ibz, tbl, ki, s.miller, s.live, s.kpts) for ki in range(nk)])

    # 1) Read-counting fake WFN through _make_sharded_ibz_reader: read ONCE per parent, ZERO re-reads afterwards
    wfn_reads: list[tuple] = []

    class _CountingWfn:
        nspinor = ns
        ngkmax = ng

        def load_process_local(self, *, bands, k):
            wfn_reads.append((bands, k))
            b0, b1 = bands
            if isinstance(k, IBZRows):
                return np.ascontiguousarray(psi_ibz[list(k.rows), b0:b1])
            return np.ascontiguousarray(psi_bz[list(k), b0:b1])

    used_irr = np.arange(nk_ibz, dtype=np.int64)
    _, raw_reader = rs._make_sharded_ibz_reader(
        _CountingWfn(), used_irr, tbl, 0, nb, s.miller, s.live, s.kpts, four)
    assert len(wfn_reads) == nk_ibz, f"expected 1 read per IBZ parent, got {len(wfn_reads)}"

    # Wrap reader to FORBID direct full-k reads (simulates multi-process ng-sharding where g_lo/g_hi != [0, ng])
    parent_set = set(int(p) for p in parent_k)
    slice_reads: list[tuple[int, int, int]] = []

    def _strict_reader(k):
        raise AssertionError(f"direct WFN re-read of k={int(k)} forbidden in ng-sharded IBZ mode!")

    def _strict_slice(k, s0, s1):
        ki = int(k)
        assert ki in parent_set, f"read_slice called for non-parent k={ki}"
        slice_reads.append((ki, int(s0), int(s1)))
        return raw_reader.read_slice(ki, s0, s1)

    _strict_reader.psi_shape = raw_reader.psi_shape
    _strict_reader.read_slice = _strict_slice

    probe_miller, _ = complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(BOX)).T, BOX)
    xi = rp.draw_probes(np.sqrt(np.stack(s.vq)[:, flat]), n_random=5, n_det=1, seed=13)
    prob_strict = ro.RefineProblem(
        read_psi_G=_strict_reader, miller=s.miller, live=s.live, kpts=s.kpts, kq=s.kq,
        couplings=None, q_weight=np.ones(nk), left=LEFT, right=RIGHT, n_occ=N_OCC,
        ridge_rel=RIDGE, ibz_table=tbl,
    )
    prob_bz = ro.RefineProblem(
        read_psi_G=lambda k: psi_bz[int(k)], miller=s.miller, live=s.live, kpts=s.kpts, kq=s.kq,
        couplings=None, q_weight=np.ones(nk), left=LEFT, right=RIGHT, n_occ=N_OCC, ridge_rel=RIDGE,
    )
    ro._IBZ_PSI_CACHE.clear()
    rp._PROBE_C_CACHE.clear()

    # project_probes with dev_cr=True -> loads parent ng-shards ONCE, ZERO direct WFN re-reads
    c_ibz = rp.project_probes(prob_strict, s.kpts, probe_miller, xi, fft_grid=BOX, mesh=four)
    c_ref = rp.project_probes(prob_bz, s.kpts, probe_miller, xi, fft_grid=BOX, mesh=four)
    np.testing.assert_allclose(np.asarray(c_ibz), np.asarray(c_ref), atol=1e-12 * float(np.abs(c_ref).max()))
    assert len(wfn_reads) == nk_ibz
    assert len(slice_reads) == nk_ibz * int(four.devices.size)

    # project_probes with dev_cr=False (streaming IBZ parents on GPU, CrI3 8x8 -> 4x4 regime!) -> ZERO new reads!
    slice_reads.clear()
    rp._PROBE_C_CACHE.clear()
    with monkeypatch.context() as mp:
        mp.setattr(rp, "_CR_DEV_HBM_FRACTION", 0.0)
        c_stream = rp.project_probes(prob_strict, s.kpts, probe_miller, xi, fft_grid=BOX, mesh=four)
    np.testing.assert_allclose(np.asarray(c_stream), np.asarray(c_ref), atol=1e-12 * float(np.abs(c_ref).max()))
    assert not slice_reads and len(wfn_reads) == nk_ibz

    # refine_points_device (use_ub=False AND use_ub=True) + band_caps -> ZERO new reads!
    closed, _ = _orbits(REPS_BOX, BOX)
    prob_strict = prob_strict._replace(couplings=c_ibz)
    prob_bz = prob_bz._replace(couplings=c_ref)
    for ub_flag in (False, True):
        res, _, _ = rd.refine_points_device(
            prob_strict, closed, BOX, W, w, AVEC, mesh=four, fine_lattice=FINE,
            max_iters=3, stop=(2, 1e-6), accept_cap=True, ibz=True, use_ub=ub_flag, use_kconv=False)
        assert res.value < res.value_start
    caps_ibz = ro.band_caps(prob_strict, res.rows, FINE, mesh=four, ibz=True)
    caps_bz = ro.band_caps(prob_bz, res.rows, FINE, mesh=four, ibz=False)
    np.testing.assert_allclose(caps_ibz, caps_bz, rtol=1e-10, atol=1e-11 * float(np.abs(caps_bz).max()))
    assert not slice_reads and len(wfn_reads) == nk_ibz

    # 2) Verify CRITICAL FIX 1 (ctx.energies preserved under virtual sketching) & CRITICAL FIX 2 (ctx.k_class)
    import symmetry_maps
    h2_dir = tmp_path / "h2_ctx"
    shutil.copytree(Path(__file__).resolve().parents[1] / "hsuite" / "fixture", h2_dir)
    chain.ensure_auto_refine_deck(h2_dir)
    deck_h2 = read_lorrax_input(str(h2_dir / "gnppm.in"))
    wfn_h2 = WfnLoader(str(h2_dir / "WFN.h5"))
    wfn_h2.adopt_mesh(four)
    sym_h2 = wfn_h2.symmetry()
    fft_h2 = tuple(int(v) for v in wfn_h2.fft_grid)
    _, Rinv, tau = symmetry_maps.recover_atomic_space_group(
        np.asarray(wfn_h2.avec), np.asarray(wfn_h2.atom_crys), np.asarray(wfn_h2.atom_types))
    args = SimpleNamespace(
        density_mode="scalar", refine="auto", refine_probes=8, refine_iterations=10,
        seed=42, fit_window=None, sigma_ncond=2, tolerance=5.0,
        refine_step="kernel",                   # the kernel step's context (coarse k grid, virtual sketch)
    )
    windows = ((0, 5), (0, 7))
    orig_sk = rs._build_virtual_sketch
    with monkeypatch.context() as mp:
        mp.setattr(rs, "_build_virtual_sketch", lambda nb_h, lt, seed=0: orig_sk(nb_h, lt, target=1, seed=seed))
        ctx_sk = rs.prepare_refine_context(
            args, wfn_h2, sym_h2, fft_h2, group=(Rinv, tau), windows=windows,
            deck=deck_h2, mesh=four, log=logging.getLogger("test_ctx_sk"),
        )
    assert ctx_sk.right_rel == (0, 6)    # n_vir=2 sketched to target=1 -> 5 + 1 = 6 effective bands
    assert ctx_sk.energies is not None and ctx_sk.energies.shape == (len(ctx_sk.kpts), windows[0][1])
    near = rs.near_gap_bands(ctx_sk.energies, ctx_sk.left_rel, ctx_sk.n_occ_rel)
    assert near is not None and near.shape == (windows[0][1] - windows[0][0],) and bool(np.any(near))
    assert ctx_sk.k_class is not None and len(ctx_sk.k_class) == len(ctx_sk.kpts)
    np.testing.assert_array_equal(ctx_sk.k_class, np.asarray(sym_h2.irr_idx_k, dtype=np.int64))

    # 3) Collective GPU virtual-band sketch parity across full / ng / k modes on 4 devices
    import jax
    from jax.sharding import NamedSharding
    rng_sk = np.random.default_rng(7)
    nk_s, nb_s, ns_s, ng_s = 5, 29, 2, 19
    psi_s = rng_sk.standard_normal((nk_s, nb_s, ns_s, ng_s)) + 1j * rng_sk.standard_normal((nk_s, nb_s, ns_s, ng_s))

    class _FakeCollectiveWfn:
        nspinor, ngkmax, _mesh = ns_s, ng_s, four

        def load(self, *, bands, k, sharding=None):
            b0, b1 = bands
            nb_l = b1 - b0
            nb_p = -(-nb_l // 4) * 4
            arr = np.zeros((nk_s, nb_p, ns_s, ng_s), dtype=np.complex128)
            arr[:, :nb_l] = psi_s[:, b0:b1]
            return jax.device_put(arr, NamedSharding(four, sharding))

    s_vir_t = orig_sk(nb_s, 7, target=6, seed=3)
    ref_sk = rs._sketch_psi_bands(psi_s, 7, s_vir_t)
    wfn_col = _FakeCollectiveWfn()
    np.testing.assert_allclose(
        ro._load_sketched_sharded_gpu(wfn_col, 0, nb_s, "full_bz", nk_s, 7, s_vir_t, four, "full"),
        ref_sk, atol=1e-13, rtol=1e-13)
    o_ng, g0, g1 = ro._load_sketched_sharded_gpu(wfn_col, 0, nb_s, "full_bz", nk_s, 7, s_vir_t, four, "ng")
    np.testing.assert_allclose(o_ng, ref_sk[:, :, :, g0:g1], atol=1e-13, rtol=1e-13)
    o_k = ro._load_sketched_sharded_gpu(wfn_col, 0, nb_s, "full_bz", nk_s, 7, s_vir_t, four, "k")
    for ki in range(nk_s):
        np.testing.assert_allclose(o_k[ki], ref_sk[ki], atol=1e-13, rtol=1e-13)


def test_w20_centroid_hardening_guards_stash_sharding_and_cache_release(monkeypatch, tmp_path):
    """Verify Wave 20 centroid hardening:
      1. Virtual-sketch safety guards (``right_rel[0] > l_top`` and pair-space rank collapse ``< 4 * n_points``)
         in both ``prepare_refine_context`` and ``refine_policy`` (plus ``sym`` passed into ``refine_policy``).
      2. Subset ``preloaded_psi`` stash reuse across ``downsample_k=True`` and ``process_count() > 1``, plus
         direct ``PartitionSpec(axes, None, None, None)`` ``all_to_all`` resharding in ``target_kind='k'``.
      3. Multi-process ``_choose_shard_mode`` enables ``'k'`` sharding when ``jax.process_count() > 1``.
      4. ``release_refine_caches()`` / ``RefineContext.release()``, ``_resident()`` clearing ``_RESIDENT_K``,
         and ``project_probes(..., keep_padded=True/False)`` avoiding full replication.
    """
    import logging
    import shutil
    import jax
    import symmetry_maps
    from gw.gw_config import read_lorrax_input
    from tests.hsuite import chain
    from wfn_loader import WfnLoader
    from centroid import refine_descent as rd
    from centroid import refine_objective as ro
    from centroid import refine_probes as rp
    from centroid import refine_stage as rs

    four = _mesh((2, 2))
    h2_dir = tmp_path / "h2_w20"
    shutil.copytree(Path(__file__).resolve().parents[1] / "hsuite" / "fixture", h2_dir)
    chain.ensure_auto_refine_deck(h2_dir)
    deck_h2 = read_lorrax_input(str(h2_dir / "gnppm.in"))
    wfn_h2 = WfnLoader(str(h2_dir / "WFN.h5"))
    wfn_h2.adopt_mesh(four)
    sym_h2 = wfn_h2.symmetry()
    fft_h2 = tuple(int(v) for v in wfn_h2.fft_grid)
    _, Rinv, tau = symmetry_maps.recover_atomic_space_group(
        np.asarray(wfn_h2.avec), np.asarray(wfn_h2.atom_crys), np.asarray(wfn_h2.atom_types))
    args = SimpleNamespace(
        density_mode="scalar", refine="auto", refine_probes=8, refine_iterations=10,
        seed=42, fit_window=None, sigma_ncond=2, tolerance=5.0,
        refine_step="kernel",                   # the kernel step's context (coarse k grid, virtual sketch)
    )
    orig_sk = rs._build_virtual_sketch
    log = logging.getLogger("test_w20_hardening")

    # (1a) Virtual-sketch guards in prepare_refine_context: r0 > l_top AND pair_dim < 4 * n_points
    with monkeypatch.context() as mp:
        mp.setattr(rs, "_build_virtual_sketch", lambda nb_h, lt, seed=0: orig_sk(nb_h, lt, target=1, seed=seed))
        # right=(4, 7) with left=(0, 3), n_occ=3 -> l_top=3 < right_rel[0]=4: MUST skip sketching
        ctx_gap = rs.prepare_refine_context(
            args, wfn_h2, sym_h2, fft_h2, group=(Rinv, tau), windows=((0, 3), (4, 7)),
            deck=deck_h2, mesh=four, log=log,
        )
        assert ctx_gap.right_rel == (4, 7)
        assert ctx_gap.read_psi_G.psi_shape[0] == 7
        ctx_gap.release()

        # n_k=25, left=(0, 5), right=(0, 7), l_top=5, target=1 -> pair_dim = 25 * 5 * 6 = 750
        ctx_ok = rs.prepare_refine_context(
            args, wfn_h2, sym_h2, fft_h2, group=(Rinv, tau), windows=((0, 5), (0, 7)),
            deck=deck_h2, mesh=four, log=log, n_points=100,
        )
        assert ctx_ok.right_rel == (0, 6)
        ctx_ok.release()

        ctx_rank = rs.prepare_refine_context(
            args, wfn_h2, sym_h2, fft_h2, group=(Rinv, tau), windows=((0, 5), (0, 7)),
            deck=deck_h2, mesh=four, log=log, n_points=200,
        )
        assert ctx_rank.right_rel == (0, 7)
        ctx_rank.release()

        # Valence/conduction split right_rel[0] == l_top: n_k=25, left=(0, 3), right=(3, 7), l_top=3, target=1
        # -> n_r_eff = 1, pair_dim = 25 * 3 * 1 = 75 (NOT 25 * 3 * 4 = 300!)
        ctx_vc_skip = rs.prepare_refine_context(
            args, wfn_h2, sym_h2, fft_h2, group=(Rinv, tau), windows=((0, 3), (3, 7)),
            deck=deck_h2, mesh=four, log=log, n_points=50,
        )
        assert ctx_vc_skip.right_rel == (3, 7)
        ctx_vc_skip.release()

        ctx_vc_ok = rs.prepare_refine_context(
            args, wfn_h2, sym_h2, fft_h2, group=(Rinv, tau), windows=((0, 3), (3, 7)),
            deck=deck_h2, mesh=four, log=log, n_points=18,
        )
        assert ctx_vc_ok.right_rel == (3, 4)
        ctx_vc_ok.release()

    # (1b) refine_policy uses sym for _choose_refine_kgrid and honors both virtual-sketch guards
    wfn_pol = SimpleNamespace(
        occs=np.repeat([[1.0] * 16 + [0.0] * 584], 18 * 12, axis=0),
        kgrid=(18, 12, 1), shift=(0.0, 0.0, 0.0),
        kvecs=lambda k: np.array(list(np.ndindex(18, 12, 1)), dtype=np.float64) / np.array([18.0, 12.0, 1.0]),
        nspinor=1, ngkmax=2000,
    )
    shear = np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    sym_veto = SimpleNamespace(sym_mats_k=np.stack([np.eye(3, dtype=np.int64), shear]))
    seen_est: list[dict] = []
    with monkeypatch.context() as mp:
        mp.setattr(rs, "preflight", lambda *a, **k: None)
        mp.setattr(rs, "_device_limit", lambda deck: 80e9)
        orig_est = rs.device_bytes_estimate

        def _spy_est(**kw):
            seen_est.append(kw)
            return orig_est(**kw)

        mp.setattr(rs, "device_bytes_estimate", _spy_est)
        # With sym_veto: (18, 12, 1) cannot downsample -> n_k = 216 (not 12!)
        rs.refine_policy(args, wfn_pol, {"sys_dim": 3}, ((0, 16), (0, 600)), (24, 24, 24),
                         (None, None), 500, four, strict=False, sym=sym_veto)
        assert seen_est[-1]["n_k"] == 216 and seen_est[-1]["n_band"] == 16 + rs.VIRTUAL_SKETCH_TARGET
        # r0 > l_top in refine_policy disables sketching in memory estimate (n_band stays 600)
        rs.refine_policy(args, wfn_pol, {"sys_dim": 3}, ((0, 16), (20, 600)), (24, 24, 24),
                         (None, None), 500, four, strict=False, sym=sym_veto)
        assert seen_est[-1]["n_band"] == 600 and seen_est[-1]["n_right"] == 580
        # Gamma-only rank collapse: n_k=1, n_l=16, l_top+256=272 -> 4352 < 4*2000=8000 -> no sketch (n_band=600)
        wfn_gam = SimpleNamespace(
            occs=np.array([[1.0] * 16 + [0.0] * 584]), kgrid=(1, 1, 1), shift=(0.0, 0.0, 0.0),
            kvecs=lambda k: np.zeros((1, 3)), nspinor=1, ngkmax=2000,
        )
        rs.refine_policy(args, wfn_gam, {"sys_dim": 3}, ((0, 16), (0, 600)), (24, 24, 24),
                         (None, None), 2000, four, strict=False)
        assert seen_est[-1]["n_band"] == 600 and seen_est[-1]["n_right"] == 600
        # Valence/conduction split right_rel[0] == l_top on Gamma-only: n_r_eff = 256 -> pair_dim = 4096 (not 4352)
        rs.refine_policy(args, wfn_gam, {"sys_dim": 3}, ((0, 16), (16, 600)), (24, 24, 24),
                         (None, None), 1050, four, strict=False)
        assert seen_est[-1]["n_band"] == 600 and seen_est[-1]["n_right"] == 584
        rs.refine_policy(args, wfn_gam, {"sys_dim": 3}, ((0, 16), (16, 600)), (24, 24, 24),
                         (None, None), 1000, four, strict=False)
        assert seen_est[-1]["n_band"] == 16 + rs.VIRTUAL_SKETCH_TARGET and seen_est[-1]["n_right"] == rs.VIRTUAL_SKETCH_TARGET

    # (2) Subset preloaded_psi stash reuse across full/ng/k, multi-k-chunk, and simulated process_count() > 1
    rng = np.random.default_rng(123)
    n_par, nb_tot, ns_t, ng_t = 6, 12, 2, 15
    psi_all = rng.standard_normal((n_par, nb_tot, ns_t, ng_t)) + 1j * rng.standard_normal((n_par, nb_tot, ns_t, ng_t))
    parents_raw = np.array([0, 2, 5, 7, 11, 13], dtype=np.int64)

    def _make_stash():
        # 2 k-chunks (0..3, 3..6) x 2 band-chunks (0..8, 8..12) sharded across 4 devices on axis 1
        chunks = []
        shards = {}
        for c0, c1 in ((0, 3), (3, 6)):
            for lo, hi in ((0, 8), (8, 12)):
                nb_c = hi - lo
                nb_loc = nb_c // 4
                b_sl = tuple((d * nb_loc, (d + 1) * nb_loc) for d in range(4))
                parts = [np.ascontiguousarray(psi_all[c0:c1, lo + bs:lo + be]) for bs, be in b_sl]
                chunks.append((c0, c1, lo, hi, b_sl, nb_c))
                shards[(c0, lo)] = parts
        return dict(parents=parents_raw.copy(), union_lo=0, union_hi=nb_tot,
                    nspinor=ns_t, ngkmax=ng_t, chunks=chunks, shards=shards)

    sub_slots = np.array([1, 3, 5], dtype=np.int64)
    want_sub = psi_all[sub_slots, 2:10]
    # full at P=1 and simulated P=2
    got_f1 = ro._reshard_stash_to_local_host(_make_stash(), 2, 10, four, "full", parent_slots=sub_slots)
    np.testing.assert_allclose(got_f1, want_sub, atol=1e-14, rtol=1e-14)
    with monkeypatch.context() as mp:
        mp.setattr(jax, "process_count", lambda: 2)
        got_f2 = ro._reshard_stash_to_local_host(_make_stash(), 2, 10, four, "full", parent_slots=sub_slots)
    np.testing.assert_allclose(got_f2, want_sub, atol=1e-14, rtol=1e-14)
    # ng with subset parents
    got_ng, g0, g1 = ro._reshard_stash_to_local_host(_make_stash(), 2, 10, four, "ng", parent_slots=sub_slots)
    np.testing.assert_allclose(got_ng, want_sub[:, :, :, g0:g1], atol=1e-14, rtol=1e-14)
    # k with both full (multi-k-chunk bins routing) and subset parents -> direct all_to_all (no replication!)
    got_k_all = ro._reshard_stash_to_local_host(_make_stash(), 2, 10, four, "k")
    for ki in range(n_par):
        np.testing.assert_allclose(got_k_all[ki], psi_all[ki, 2:10], atol=1e-14, rtol=1e-14)
    got_k_sub = ro._reshard_stash_to_local_host(_make_stash(), 2, 10, four, "k", parent_slots=sub_slots)
    for ki in range(len(sub_slots)):
        np.testing.assert_allclose(got_k_sub[ki], want_sub[ki], atol=1e-14, rtol=1e-14)
    assert ("k_sharded", four) in ro._STASH_RESHARD_CACHE

    # _make_sharded_ibz_reader reuses subset stash with ZERO WFN reads at both P=1 and simulated P=2
    class _ForbidReadWfn:
        nspinor, ngkmax = ns_t, ng_t

        def load_process_local(self, **kw):
            raise AssertionError(f"stash should avoid WFN read: {kw}")

        def load(self, **kw):
            raise AssertionError(f"stash should avoid collective WFN read: {kw}")

    tbl_sub = SimpleNamespace(nk_ibz=3, parent_k=np.array([0, 1, 2], dtype=np.int32))
    dummy_m = np.zeros((3, ng_t, 3), dtype=np.int32)
    dummy_l = np.ones((3, ng_t), dtype=bool)
    dummy_k = np.zeros((3, 3), dtype=np.float64)
    for pc in (1, 2):
        with monkeypatch.context() as mp:
            mp.setattr(jax, "process_count", lambda pc=pc: pc)
            psi_r, reader = rs._make_sharded_ibz_reader(
                _ForbidReadWfn(), np.array([2, 7, 13], dtype=np.int64), tbl_sub, 2, 10,
                dummy_m, dummy_l, dummy_k, four, preloaded_psi=_make_stash())
        np.testing.assert_allclose(psi_r, want_sub, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(reader(1), want_sub[1], atol=1e-14, rtol=1e-14)

    # (3) _choose_shard_mode multi-process k-sharding
    bud_80 = int(70.4e9)
    with monkeypatch.context() as mp:
        mp.setattr(jax, "process_count", lambda: 4)
        assert ro._choose_shard_mode("auto", 4, 9, 9, 5 << 30, bud_80) == "k"
        assert ro._choose_shard_mode("auto", 4, 8, 8, 1 << 20, bud_80) == "q"
        assert ro._choose_shard_mode("q", 4, 9, 9, 5 << 30, bud_80) == "q"

    # (4) project_probes keep_padded=True/False sharding, _resident clearing _RESIDENT_K, and release_refine_caches()
    s = _system()
    probe_miller, _ = complete_probes()
    flat = np.ravel_multi_index((probe_miller % np.array(BOX)).T, BOX)
    sqrt_v = np.sqrt(np.stack(s.vq)[:5, flat])
    xi_5 = rp.draw_probes(sqrt_v, n_random=7, n_det=1, seed=11)
    want_5 = brute_couplings(xi_5, probe_miller, list(range(5)))
    prob_5 = _problem(None, list(range(5)))
    ro.release_refine_caches()
    c_pad = rp.project_probes(prob_5, s.kpts[:5], probe_miller, xi_5, fft_grid=BOX, mesh=four, keep_padded=True)
    assert c_pad.shape[0] == 8 and not c_pad.sharding.is_fully_replicated
    assert len(ro._RESIDENT_K) == 1
    c_trim = rp.project_probes(prob_5, s.kpts[:5], probe_miller, xi_5, fft_grid=BOX, mesh=four, keep_padded=False)
    assert c_trim.shape == want_5.shape and not c_trim.sharding.is_fully_replicated
    np.testing.assert_allclose(np.asarray(c_trim), want_5, atol=1e-12 * np.abs(want_5).max())
    rows = _general_rows(n_points=18, seed=3)
    v_pad = ro.value_and_grad(prob_5._replace(couplings=c_pad), rows, FINE, mesh=four, shard_mode="q", ibz=False)
    # _resident() promoted _RESIDENT_K into _RESIDENT and cleared _RESIDENT_K so both never coexist!
    assert len(ro._RESIDENT) == 1 and len(ro._RESIDENT_K) == 0
    v_ref = ro.value_and_grad(prob_5._replace(couplings=want_5), rows, FINE, mesh=four, shard_mode="q", ibz=False)
    assert abs(v_pad.value - v_ref.value) < 1e-13 * max(1.0, abs(v_ref.value))
    np.testing.assert_allclose(v_pad.grad, v_ref.grad, rtol=1e-12, atol=1e-12 * np.abs(v_ref.grad).max())

    # Populate descent cache too, then verify release_refine_caches() clears ALL 18 module caches
    rd._DEVICE_LBFGS_CACHE[("sentinel",)] = True
    ro.release_refine_caches()
    for cache in (
        ro._RESIDENT, ro._RESIDENT_K, ro._IBZ_PSI_CACHE, ro._UB_CACHE, ro._KCONV_CACHE,
        ro._Q_SIDE, ro._IBZ_Q_CACHE, ro._IBZ_PERM_CACHE, ro._IBZ_TBL_CACHE, ro._PROGRAMS,
        ro._BAND_CAPS_PROGRAMS, ro._SKETCH_LOAD_CACHE, ro._STASH_RESHARD_CACHE,
        rp._PROBE_C_CACHE, rp._PROBE_TBL_CACHE, rp._KERNEL, rp._SLICE_Q_CACHE,
        rd._DEVICE_LBFGS_CACHE,
    ):
        assert len(cache) == 0
