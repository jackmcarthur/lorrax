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
    base = dict(density_mode="scalar", refine_probes=16, refine_iterations=60)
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


def test_auto_count_grows_until_the_tolerances_residual():
    """``n_centroids auto`` with the refinement: a set whose refined J_v already meets the tolerance's J_v (within
    the slack) is kept; a set 6 times short grows, each step within GROW_STEP, until its J_v meets it or the rounds
    run out (cells with deep kept shells were 1.05 to 1.74 times short of the count)."""
    from centroid.refine_stage import GROW_ROUNDS, GROW_SLACK, GROW_STEP, grow_to_tolerance
    rule = SimpleNamespace(residual=1e-5, L=16.0, B=52.0, n_atoms=2, tolerance_mev=5.0)
    dens = {"left": np.ones((12, 12, 12)), "right": np.ones((12, 12, 12))}
    wfn = SimpleNamespace(cell_volume=270.0)
    rows = []
    row = lambda label, text: rows.append((label, text))
    assert grow_to_tolerance(None, rule, dens, wfn, None, {"j_v_end": 1.1e-5}, 272, row,
                             place=None, refine=None) is None
    assert rows[-1][0] == "count check" and rows[-1][1].endswith("kept")
    placed = []

    def place(n):
        placed.append(n)
        return np.zeros((n, 3), dtype=np.int64), n

    def refine(rows_in):                       # J_v falls as N^-6 (an exponential tail seen locally)
        n = len(rows_in)
        return SimpleNamespace(rows=rows_in, lattice=(1, 1, 1), receipt={"j_v_end": 6e-5 * (272 / n) ** 6})

    got = grow_to_tolerance(None, rule, dens, wfn, None, {"j_v_end": 6e-5}, 272, row, place=place, refine=refine)
    assert got.receipt["grown_from"] == 272 and 1 <= got.receipt["rounds"] <= GROW_ROUNDS
    steps = [b / a for a, b in zip([272] + placed[:-1], placed)]
    assert all(GROW_STEP[0] - 0.01 <= s <= GROW_STEP[1] + 0.01 for s in steps)
    assert got.receipt["j_v_end"] <= GROW_SLACK * rule.residual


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
