"""Unit tests for Balanced Strong-Wolfe rank-0 FACE descent, zero-SciPy centroid stack,
--require-probe-rms gating, and atomic centroid publication.
"""
from __future__ import annotations

import ast
import builtins
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from centroid import refine_descent as rd


# ── 1. Strong Wolfe & exact cubic Hermite interpolation ──────────────────────────────────────────────────────────

def test_cubic_step_hermite_exact_quadratic_and_cubic_both_orientations():
    """_cubic_step_np(..., hermite=True) matches Nocedal & Wright Eq. 3.59 in both a < b and a > b order."""
    # Exact quadratic minimum at t = 0.3: f(t) = (t - 0.3)^2
    f_q = lambda t: (t - 0.3) ** 2
    g_q = lambda t: 2.0 * (t - 0.3)
    assert rd._cubic_step_np(0.0, f_q(0.0), g_q(0.0), 1.0, f_q(1.0), g_q(1.0), hermite=True) == pytest.approx(0.3, abs=1e-13)
    assert rd._cubic_step_np(1.0, f_q(1.0), g_q(1.0), 0.0, f_q(0.0), g_q(0.0), hermite=True) == pytest.approx(0.3, abs=1e-13)

    # Exact cubic minimum at t = 0.4: f(t) = t^3 - 0.1 t^2 - 0.4 t  (f'(0.4) = 0, f''(0.4) = 2.2 > 0)
    f_c = lambda t: t ** 3 - 0.1 * t ** 2 - 0.4 * t
    g_c = lambda t: 3.0 * t ** 2 - 0.2 * t - 0.4
    assert rd._cubic_step_np(0.0, f_c(0.0), g_c(0.0), 1.0, f_c(1.0), g_c(1.0), hermite=True) == pytest.approx(0.4, abs=1e-13)
    assert rd._cubic_step_np(1.0, f_c(1.0), g_c(1.0), 0.0, f_c(0.0), g_c(0.0), hermite=True) == pytest.approx(0.4, abs=1e-13)


def test_strong_wolfe_prevents_far_wall_overshoot_on_narrow_valley():
    """Where Weak Wolfe accepts an uphill far-wall slope (dg_t > -c2 * dg0 > 0), Strong Wolfe zooms to the valley bottom."""
    # 1D along x-axis in a 64-bohr cubic cell: start at x0 = 16.0 bohr, minimum at x* = 16.505 bohr.
    # Unit step a = 1.0 lands at x = 17.0: f(17.0) = 0.495^2 < f(16.0) + c1*dg0 (Armijo holds!),
    # and dg_t = +0.99 > -c2*dg0 = +0.909 (Weak Wolfe would accept a=1.0 with J=0.245, far-wall overshoot!).
    # Strong Wolfe rejects a=1.0, enters zoom with (lo=1.0, hi=0.0), and Hermite jumps straight to x* = 16.505!
    cell_len = 64.0
    avec = np.eye(3, dtype=np.float64) * cell_len
    Rinv = np.eye(3, dtype=np.int64)[None]
    tau = np.zeros((1, 3), dtype=np.float64)
    start = np.array([[1, 1, 1]], dtype=np.int64)  # u = (0.25, 0.25, 0.25) -> x = (16, 16, 16) bohr
    target = np.array([[16.505, 16.0, 16.0]], dtype=np.float64)

    eval_x: list[float] = []

    def narrow_valley(rows, lattice):
        u = np.asarray(rows, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
        x_bohr = u * cell_len
        eval_x.append(float(x_bohr[0, 0]))
        diff = x_bohr - target
        val = float(np.sum(diff ** 2))
        grad_u = 2.0 * diff * cell_len
        return val, grad_u

    res = rd.refine_points_face(
        narrow_valley, start, (4, 4, 4), Rinv, tau, avec,
        fine_lattice=(1 << 18,) * 3, max_iters=1, stop=(5, 0.03), accept_cap=True,
    )
    # First trial probed a=1.0 (x=17.0), rejected it via Strong Wolfe, and zoomed straight onto x*=16.505!
    assert eval_x[0] == pytest.approx(16.0, abs=1e-3)
    assert eval_x[1] == pytest.approx(17.0, abs=1e-3)
    assert len(eval_x) >= 3
    assert res.value < 1e-6, f"Strong Wolfe should have zoomed to the minimum, got J={res.value} at evals={eval_x}"

    # Also verify non-zoom far-wall overshoot AFTER expansion (ls > 0):
    # C1 asymmetric valley in t = x - 16 with minimum at t* = 2.5:
    #   t <= 2.5: f(t) = (2.5 - t)^1.2 (gentle near slope -> a=1 has |dg(1)| > 0.9|dg(0)|, so expands to a=4!)
    #   t >  2.5: f(t) = 0.7 (t - 2.5)^2 (at a=4: f(4) = 1.575 < f(1) = 1.627, dg(4) = +2.1 > +0.9|dg(0)|).
    # Strong Wolfe must enter zoom (lo=4, hi=1) instead of accepting a=4 or expanding uphill to a=16!
    eval_x2: list[float] = []

    def expanded_valley(rows, lattice):
        u = np.asarray(rows, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
        x_bohr = u * cell_len
        t = float(x_bohr[0, 0] - 16.0)
        eval_x2.append(float(x_bohr[0, 0]))
        if t <= 2.5:
            dt = max(2.5 - t, 0.0)
            val = float(dt ** 1.2)
            gx = -1.2 * (dt ** 0.2) if dt > 0.0 else 0.0
        else:
            dt = t - 2.5
            val = float(0.7 * dt * dt)
            gx = 1.4 * dt
        y_err = x_bohr[0, 1] - 16.0
        z_err = x_bohr[0, 2] - 16.0
        val += float(y_err * y_err + z_err * z_err)
        grad_u = np.array([[gx * cell_len, 2.0 * y_err * cell_len, 2.0 * z_err * cell_len]], dtype=np.float64)
        return val, grad_u

    res2 = rd.refine_points_face(
        expanded_valley, start, (4, 4, 4), Rinv, tau, avec,
        fine_lattice=(1 << 18,) * 3, max_iters=1, stop=(5, 0.03), accept_cap=True,
    )
    assert eval_x2[1] == pytest.approx(17.0, abs=1e-3) and eval_x2[2] == pytest.approx(20.0, abs=1e-3)
    assert max(eval_x2) < 20.5, f"Should not expand uphill past a=4 (x=20); saw {eval_x2}"
    # Far-wall overshoot at a=4 has J=1.575; zoom (lo=4, hi=1) drops straight into the valley bottom (J < 0.05)
    # and satisfies Strong Wolfe |dg_final| <= 0.9 * |dg0|.
    assert res2.value < 0.05, f"Zoom from (lo=4, hi=1) should hit valley near t*=2.5, got J={res2.value}"
    _, g0_ev = expanded_valley(start, (4, 4, 4))
    _, gf_ev = expanded_valley(res2.rows, res2.lattice)
    assert abs(float(gf_ev[0, 0])) <= rd._C2 * abs(float(g0_ev[0, 0])) + 1e-9


# ── 2. _fit_orbit_diagonal invariants ────────────────────────────────────────────────────────────────────────────

def _synthetic_secants(m: int = 6, *, n_repeats: int = 3, contrast: tuple[float, float] = (0.01, 100.0)):
    # Mix of fixed (d=0), axis (d=1), mirror (d=2), and general (d=3) orbits.
    active = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1], [1, 0, 1]] * n_repeats,
        dtype=bool,
    )
    movable = active[active.any(axis=1)]
    orbit = np.nonzero(movable)[0]
    k = np.repeat(list(contrast), len(movable) // 2)
    if len(k) < len(movable):
        k = np.concatenate([k, np.full(len(movable) - len(k), contrast[1])])
    rng = np.random.default_rng(75)
    signs = rng.choice([-1.0, 1.0], size=(m, len(orbit)))
    S = signs / np.sqrt((movable.sum(axis=1) * k)[orbit])
    Y = S * k[orbit]
    rho = 1.0 / np.sum(S * Y, axis=1)
    return S, Y, rho, active, orbit, k


def test_fit_orbit_diagonal_thresholds_scale_rotation_and_spd():
    S, Y, rho, active, orbit, k = _synthetic_secants(m=6)

    # Fix noisy early toggle: require m_hist >= 4 (NOT m >= 3!)
    for m_small in (0, 1, 2, 3):
        assert rd._fit_orbit_diagonal(S, Y, rho, m_small, m_small, active) is None

    # Require at least 8 movable orbits (7 movable + 4 fixed -> None)
    active_7 = np.vstack([np.zeros((4, 3), dtype=bool), np.ones((7, 3), dtype=bool)])
    S7 = np.ones((6, 21), dtype=np.float64)
    Y7 = S7 * np.repeat(np.array([0.01, 0.01, 0.01, 100.0, 100.0, 100.0, 100.0]), 3)[None, :]
    rho7 = 1.0 / np.sum(S7 * Y7, axis=1)
    assert rd._fit_orbit_diagonal(S7, Y7, rho7, 6, 0, active_7) is None

    # At m=4 and m=6 with >= 8 movable orbits, diagonal activates and is strictly SPD in [0.1, 10]
    diag4 = rd._fit_orbit_diagonal(S, Y, rho, 4, 4, active)
    diag6 = rd._fit_orbit_diagonal(S, Y, rho, 6, 0, active)
    assert diag4 is not None and diag6 is not None
    assert diag6.shape == (S.shape[1],)
    assert np.all(np.isfinite(diag6)) and np.all((diag6 >= 0.1) & (diag6 <= 10.0))

    # Exact closed-form Cauchy-Schwarz check (symmetric contrast -> unclamped unit geometric mean)
    u, v = 1.0 / k, k
    expected = np.sqrt((u + 0.05 * u.mean()) / (v + 0.05 * v.mean()))
    np.testing.assert_allclose(diag6, expected[orbit], atol=1e-14)
    # Unit geometric mean across movable orbits (when unclamped)
    movable_first = np.array([np.flatnonzero(orbit == o)[0] for o in range(len(k))])
    assert np.exp(np.mean(np.log(diag6[movable_first]))) == pytest.approx(1.0, rel=1e-13)

    # Strict scale invariance under objective rescaling (Y -> c Y, rho -> rho / c)
    # and coordinate rescaling (S -> c S, rho -> rho / c)
    diag_y = rd._fit_orbit_diagonal(S, 1e-9 * Y, 1e9 * rho, 6, 0, active)
    diag_s = rd._fit_orbit_diagonal(1e4 * S, Y, 1e-4 * rho, 6, 0, active)
    np.testing.assert_allclose(diag_y, diag6, atol=1e-14)
    np.testing.assert_allclose(diag_s, diag6, atol=1e-14)

    # Strict basis-rotation invariance within 2D and 3D stabilizer subspaces
    rng = np.random.default_rng(2026)
    S_rot = S.copy()
    Y_rot = Y.copy()
    for o in range(len(k)):
        cols = np.flatnonzero(orbit == o)
        d_o = len(cols)
        if d_o > 1:
            Q, _ = np.linalg.qr(rng.standard_normal((d_o, d_o)))
            S_rot[:, cols] = S[:, cols] @ Q
            Y_rot[:, cols] = Y[:, cols] @ Q
    rho_rot = 1.0 / np.sum(S_rot * Y_rot, axis=1)
    diag_rot = rd._fit_orbit_diagonal(S_rot, Y_rot, rho_rot, 6, 0, active)
    np.testing.assert_allclose(diag_rot, diag6, atol=1e-14)
    # Equal scalar across all d_o axes of each orbit
    for o in range(len(k)):
        cols = np.flatnonzero(orbit == o)
        np.testing.assert_allclose(diag6[cols], diag6[cols[0]], atol=1e-15)

    # Extreme stiffness contrast saturates cleanly in [0.1, 10.0]
    Se, Ye, rhoe, active_e, _, _ = _synthetic_secants(m=6, contrast=(1e-6, 1e6))
    diag_ext = rd._fit_orbit_diagonal(Se, Ye, rhoe, 6, 0, active_e)
    assert diag_ext is not None
    assert float(diag_ext.min()) >= 0.1 - 1e-15 and float(diag_ext.max()) <= 10.0 + 1e-15

    # Oren-Luenberger scaling inside _lbfgs_dir_np cancels any global constant on diag and preserves descent
    g_test = rng.standard_normal(S.shape[1])
    d1 = rd._lbfgs_dir_np(g_test, S, Y, rho, 6, 0, diag6)
    d2 = rd._lbfgs_dir_np(g_test, S, Y, rho, 6, 0, 7.5 * diag6)
    np.testing.assert_allclose(d1, d2, rtol=1e-13, atol=1e-13)
    assert float(np.dot(g_test, d1)) < 0.0

    # Ring-buffer wrapping invariance with NaN unused slots + unsafe/uninformative histories return None
    for head in (0, 1, 4, 6):
        buf_S = np.full((rd.L_BFGS_MEMORY, S.shape[1]), np.nan)
        buf_Y = np.full((rd.L_BFGS_MEMORY, Y.shape[1]), np.nan)
        buf_r = np.full(rd.L_BFGS_MEMORY, np.nan)
        slots = np.arange(head - 6, head) % rd.L_BFGS_MEMORY
        buf_S[slots], buf_Y[slots], buf_r[slots] = S, Y, rho
        np.testing.assert_allclose(rd._fit_orbit_diagonal(buf_S, buf_Y, buf_r, 6, head, active), diag6, atol=1e-14)

    assert rd._fit_orbit_diagonal(S, S, 1.0 / np.sum(S * S, axis=1), 6, 0, active) is None
    assert rd._fit_orbit_diagonal(S, Y * 0.0, rho, 6, 0, active) is None
    S_flip, Y_flip = S.copy(), Y.copy()
    S_flip[1::2], Y_flip[1::2] = Y[1::2].copy(), S[1::2].copy()
    assert rd._fit_orbit_diagonal(S_flip, Y_flip, rho, 6, 0, active) is None


# ── 3. Safe Phase B periodic unwrapping (> 0.5 fractional steps on oblique Wyckoff planes) ───────────────────────

def test_phase_b_unwrapped_displacement_handles_large_step_on_oblique_wyckoff_plane():
    """Steps moving > 0.5 fractional on an oblique Wyckoff plane must unwrap without aliasing or plane desync."""
    # Exact order-2 integer reflection Rinv = [[1, 0, 0], [1, -1, 0], [0, 0, 1]]:
    #   Rinv^2 = I, det = -1, fixed mirror plane is u0 = 2 * u1 (oblique in crystal coords!).
    # Standard 120-deg hexagonal cell: a1 = (2, 0, 0), a2 = (-1, sqrt(3), 0), a3 = (0, 0, 2).
    # Check: G = avec @ avec.T = [[4, -2, 0], [-2, 4, 0], [0, 0, 4]], Rinv.T @ G @ Rinv == G!
    avec = np.array([[2.0, 0.0, 0.0], [-1.0, np.sqrt(3.0), 0.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    Rinv = np.array([
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, -1, 0], [0, 0, 1]],
    ], dtype=np.int64)
    tau = np.zeros((2, 3), dtype=np.float64)
    G = avec @ avec.T
    np.testing.assert_allclose(Rinv[1].T @ G @ Rinv[1], G, atol=1e-14)

    box = (10, 10, 10)
    fine = (10000, 10000, 10000)
    # Orbit 0 sits ON the oblique mirror plane u0 = 2*u1: row (2, 1, 0) -> u = (0.2, 0.1, 0.0).
    # Orbit 1 is a general 2-point orbit off the plane: (1, 3, 5) and image (1, 1-3=-2 mod 10 = 8, 5).
    rows0 = np.array([[2, 1, 0], [1, 3, 5], [1, 8, 5]], dtype=np.int64)

    (_, m, Rinv_arr, tau_arr, r0_fine, orbit_id, rep_index, stabilizer, _, _, u0,
     A_op, t_op, _, basis, basis_pinv, active, _) = rd._orbit_setup(rows0, box, Rinv, tau, avec, fine, True)
    m_f64 = m.astype(np.float64)

    # First verify the exact unwrapped algebra directly on a > 0.5 fractional move along the mirror plane!
    # Continuous move du_true = (0.64, 0.32, 0.0) on orbit 0 (lies on u0 = 2*u1, wraps u0 past 0.5!).
    du_true = np.zeros((len(u0), 3), dtype=np.float64)
    du_true[0] = [0.64, 0.32, 0.0]
    x_prev = np.zeros(int(active.sum()), dtype=np.float64)
    s_true = np.einsum("oab,ob->oa", basis_pinv, du_true)[active]
    x_trial = x_prev + s_true

    from symmetry_maps import snap_representatives_to_lattice
    t_trial = np.zeros(active.shape, dtype=np.float64)
    t_trial[active] = x_trial
    u_trial = u0 + np.einsum("oab,ob->oa", basis, t_trial)
    reps_new = snap_representatives_to_lattice(u_trial, fine, Rinv_arr, tau_arr, stabilizer=stabilizer)
    r_new = (np.einsum("iab,ib->ia", A_op, reps_new[orbit_id]) + t_op) % m

    # Old naive du - rint(du) aliases u0=+0.64 to -0.36 while keeping u1=+0.32 -> OFF the mirror plane!
    du_snapped = (r_new[rep_index] - r0_fine[rep_index]) / m_f64[None, :]
    du_naive = du_snapped - np.rint(du_snapped)
    s_naive = np.einsum("oab,ob->oa", basis_pinv, du_naive)[active]
    assert np.linalg.norm(s_naive - s_true) > 0.5, "Naive wrap should alias >0.5 fractional move"

    # Unwrapped formula recovers the exact winding (1, 0, 0) and keeps x_new synced with r_new!
    du_unwrapped = du_snapped + np.rint((u_trial - u0) - du_snapped)
    s_unwrapped = np.einsum("oab,ob->oa", basis_pinv, du_unwrapped)[active]
    np.testing.assert_allclose(s_unwrapped, s_true, atol=1e-4)
    # Normal small step (< 0.5 fractional): unwrapped equals naive du - rint(du) identically
    du_small = np.zeros((len(u0), 3), dtype=np.float64)
    du_small[0] = [0.12, 0.06, 0.0]
    s_small = np.einsum("oab,ob->oa", basis_pinv, du_small)[active]
    t_small = np.zeros(active.shape, dtype=np.float64)
    t_small[active] = s_small
    u_small = u0 + np.einsum("oab,ob->oa", basis, t_small)
    reps_sm = snap_representatives_to_lattice(u_small, fine, Rinv_arr, tau_arr, stabilizer=stabilizer)
    r_sm = (np.einsum("iab,ib->ia", A_op, reps_sm[orbit_id]) + t_op) % m
    du_sm_snap = (r_sm[rep_index] - r0_fine[rep_index]) / m_f64[None, :]
    np.testing.assert_allclose(
        du_sm_snap + np.rint((u_small - u0) - du_sm_snap),
        du_sm_snap - np.rint(du_sm_snap),
        atol=1e-15,
    )

    # End-to-end Phase B descent on the oblique mirror plane with a single step jumping > 0.5 fractional in u0!
    # In this hexagonal cell |2 a1 + a2| = 2*sqrt(3) = 3.464 bohr, so from u = (0.2, 0.1, 0) to
    # u* = (0.84, 0.42, 0) is du = (+0.64, +0.32, 0) (~1.11 bohr): the first unit step moves du0 ~ +0.58 > 0.5!
    # Minimize 1 - cos(2*pi*(u1 - 0.42)) + 1 - cos(2*pi*u2) on orbit 0 (unique minimum on u0=2*u1 at (0.84, 0.42, 0)).
    target_u = np.array([[0.84, 0.42, 0.0], [0.1, 0.3, 0.5], [0.1, 0.8, 0.5]], dtype=np.float64)

    def periodic_oblique_bowl(rows, lattice):
        u = np.asarray(rows, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
        # Weight u0=0 for orbit 0 so the unique global minimum on the mirror plane u0 = 2*u1 is (0.84, 0.42, 0)
        w = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        ang = 2.0 * np.pi * (u - target_u)
        val = float(np.sum(w * (1.0 - np.cos(ang))))
        grad = w * (2.0 * np.pi * np.sin(ang))
        return val, grad

    res = rd.refine_points_face(
        periodic_oblique_bowl, rows0, box, Rinv, tau, avec,
        fine_lattice=fine, max_iters=30, stop=(5, 1e-8), accept_cap=True,
    )
    assert res.value < 1e-6
    u_end = res.rows[0] / np.asarray(res.lattice, dtype=np.float64)
    # Orbit 0 remains strictly on the oblique mirror plane (u0 - 2*u1 in Z) and reached (0.84, 0.42, 0)
    assert abs((u_end[0] - 2.0 * u_end[1]) - round(u_end[0] - 2.0 * u_end[1])) < 1e-12
    np.testing.assert_allclose(u_end, [0.84, 0.42, 0.0], atol=1e-3)


# ── 4. Multi-process Rank-0 coordination (bit-exact trials & identical RefineResult under peer FP noise) ────────

def test_multiprocess_rank0_coordination_lockstep_and_peer_noise_immunity(monkeypatch):
    """Rank 0 drives L-BFGS; non-zero ranks follow bit-exact trial_rows and return identical RefineResult
    even when non-zero ranks suffer floating-point perturbations or raise TrialStepRejected."""
    from common import collectives

    world = 3
    tls = threading.local()

    # Deterministic in-process collective simulator across 3 virtual ranks (threads)
    bcast_barrier = threading.Barrier(world)
    bcast_slot: list[np.ndarray | None] = [None]

    def fake_rank_world():
        return int(tls.rank), world

    def fake_broadcast(x, *, src_rank: int = 0, mesh=None):
        arr = np.asarray(x)
        if int(tls.rank) == int(src_rank):
            bcast_slot[0] = arr.copy()
        bcast_barrier.wait()
        out = bcast_slot[0].copy()
        bcast_barrier.wait()
        return out

    gather_barrier = threading.Barrier(world)
    gather_slots: list[np.ndarray | None] = [None] * world

    def fake_all_gather(x, *, tiled: bool = False):
        arr = np.asarray(x)
        gather_slots[int(tls.rank)] = arr.copy()
        gather_barrier.wait()
        stacked = np.stack([s.copy() for s in gather_slots], axis=0)
        gather_barrier.wait()
        return stacked.reshape((-1,) + arr.shape[1:]) if tiled else stacked

    monkeypatch.setattr(collectives, "process_rank_world", fake_rank_world)
    monkeypatch.setattr(collectives, "broadcast_from_process", fake_broadcast)
    monkeypatch.setattr(collectives, "all_gather_processes", fake_all_gather)

    avec = np.eye(3, dtype=np.float64) * 10.0
    Rinv = np.eye(3, dtype=np.int64)[None]
    tau = np.zeros((1, 3), dtype=np.float64)
    start = np.array([[1, 2, 3], [5, 4, 2]], dtype=np.int64)
    target = np.array([[0.33, 0.41, 0.52], [0.71, 0.22, 0.18]], dtype=np.float64)

    seen_trials: dict[int, list[np.ndarray]] = {r: [] for r in range(world)}
    seen_iters: dict[int, list[tuple[int, list[float]]]] = {r: [] for r in range(world)}
    seen_mets: dict[int, list[np.ndarray]] = {r: [] for r in range(world)}
    results: dict[int, rd.RefineResult] = {}
    errors: queue.Queue[BaseException] = queue.Queue()

    def run_rank(r: int):
        tls.rank = r
        call_n = [0]

        def noisy_objective(rows, lattice):
            call_n[0] += 1
            seen_trials[r].append(np.asarray(rows, dtype=np.int64).copy())
            # Rank 1 injects a recoverable TrialStepRejected on eval #2 (Rank 0 does NOT!):
            # cross-rank status agreement must reject cleanly on ALL ranks with zero deadlock.
            if r == 1 and call_n[0] == 2:
                raise rd.TrialStepRejected("rank-1 transient non-PD trial")
            u = np.asarray(rows, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
            diff = ((u - target + 0.5) % 1.0) - 0.5
            # Anisotropic curvature across axes so L-BFGS takes >= 4 iterates to reach met()
            w_aniso = np.array([[1.0, 7.0, 25.0], [3.0, 13.0, 0.5]], dtype=np.float64)
            # Perturb local floating-point values on non-zero ranks (would diverge without rank-0 coordination!)
            noise = 1.0 + 1e-3 * r
            val = float(np.sum(w_aniso * (diff ** 2))) * noise
            grad = (2.0 * w_aniso * diff) * (1.0 - 2e-3 * r)
            return val, grad

        def on_iter(it, hist, cap):
            seen_iters[r].append((int(it), list(hist)))

        def met(rows):
            seen_mets[r].append(np.asarray(rows, dtype=np.int64).copy())
            # Non-zero ranks even disagree on met(): Rank 0's verdict must govern!
            if r != 0:
                return True
            return len(seen_mets[r]) >= 4

        try:
            results[r] = rd.refine_points_face(
                noisy_objective, start, (8, 8, 8), Rinv, tau, avec,
                fine_lattice=(1 << 16,) * 3, max_iters=10, stop=(5, 1e-6),
                accept_cap=True, met=met, on_iter=on_iter, mesh=object(),
            )
        except BaseException as exc:  # noqa: BLE001
            errors.put(exc)

    threads = [threading.Thread(target=run_rank, args=(r,)) for r in range(world)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15.0)
        assert not th.is_alive(), "Deadlock detected in multi-process rank-0 coordination!"

    assert errors.empty(), f"Worker raised: {errors.get()!r}"
    assert len(results) == world

    ref = results[0]
    assert ref.stop == "tolerance" and ref.value < ref.value_start
    for r in range(1, world):
        res_r = results[r]
        np.testing.assert_array_equal(res_r.rows, ref.rows)
        assert res_r.lattice == ref.lattice
        assert res_r.value_start == ref.value_start
        assert res_r.value == ref.value
        assert res_r.n_evals == ref.n_evals
        assert res_r.stop == ref.stop
        np.testing.assert_array_equal(res_r.history, ref.history)
        # Bit-identical trial_rows, on_iter, and met sequences across all ranks!
        assert len(seen_trials[r]) == len(seen_trials[0])
        for a, b in zip(seen_trials[r], seen_trials[0]):
            np.testing.assert_array_equal(a, b)
        assert seen_iters[r] == seen_iters[0]
        assert len(seen_mets[r]) == len(seen_mets[0])
        for a, b in zip(seen_mets[r], seen_mets[0]):
            np.testing.assert_array_equal(a, b)


# ── 5. Two-phase b_iters starvation guard & Phase A warm-up ──────────────────────────────────────────────────────

def test_two_phase_b_iters_guard_and_phase_a_warmup(monkeypatch):
    """Clamp a_iters so b_iters >= window + 2 without violating explicit max_iters when max_iters >= window + 4."""
    seen: list[tuple[int, bool, bool, bool]] = []

    def stub_single(objective, rows, lattice, *args, max_iters, face, use_balanced_metric, warmup, **kwargs):
        seen.append((int(max_iters), bool(face), bool(use_balanced_metric), bool(warmup)))
        return rd.RefineResult(
            rows=rows, lattice=lattice, value_start=1.0, value=0.5,
            n_evals=int(max_iters) + 1, history=np.linspace(1.0, 0.5, int(max_iters) + 1), stop="cap",
        )

    monkeypatch.setattr(rd, "_refine_points_host_single", stub_single)

    # max_iters = 12, window = 5 (12 >= 5 + 4 = 9), overly large phase_a_max_iters = 10:
    # a_iters clamped to 12 - 7 = 5, b_iters = 7 = window + 2, total 5 + 7 == 12!
    rd.refine_points_two_phase(
        object(), object(), None, None, None, None, None,
        fine_lattice=None, max_iters=12, stop=(5, 0.03),
        phase_a_max_iters=10, method="balanced",
    )
    assert seen == [(5, True, False, True), (7, True, True, False)]

    # Alias "face" matches "balanced"; "host" disables face/balanced/warmup; unknown refuses
    seen.clear()
    rd.refine_points_two_phase(
        object(), object(), None, None, None, None, None,
        fine_lattice=None, max_iters=20, stop=(5, 0.03), method="face",
    )
    assert seen == [(6, True, False, True), (14, True, True, False)]

    seen.clear()
    rd.refine_points_two_phase(
        object(), object(), None, None, None, None, None,
        fine_lattice=None, max_iters=20, stop=(5, 0.03), method="host",
    )
    assert seen == [(6, False, False, False), (14, False, False, False)]

    with pytest.raises(ValueError, match="GATE refine_options"):
        rd.refine_points_two_phase(
            object(), object(), None, None, None, None, None,
            fine_lattice=None, max_iters=12, stop=(5, 0.03), method="scipy",
        )


def test_phase_a_continuous_expansion_and_zero_scipy_runtime(monkeypatch):
    """Phase A warm-up uses L-BFGS-B-like unbracketed expansion (1, 5, 21, ...) and never imports SciPy."""
    real_import = builtins.__import__

    def no_scipy(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            pytest.fail(f"Unexpected SciPy import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    phases: list[list[np.ndarray]] = [[], []]

    def phase_a(rows, lattice):
        x = rows / np.asarray(lattice, dtype=np.float64) * 64.0
        phases[0].append(x.copy())
        delta = x - np.array([[29.4, 16.0, 16.0]])
        return float(1e-7 * np.sum(delta ** 2)), 1e-7 * 128.0 * delta

    def phase_b(rows, lattice):
        phases[1].append(rows.copy())
        delta = rows / np.asarray(lattice, dtype=np.float64) - 0.3
        return float(np.sum(delta ** 2)), 2.0 * delta

    res = rd.refine_points_face(
        phase_b, np.array([[1, 1, 1]], dtype=np.int64), (4, 4, 4),
        np.eye(3, dtype=np.int64)[None], np.zeros((1, 3)), np.eye(3) * 64.0,
        fine_lattice=(1 << 18,) * 3, max_iters=16, stop=(3, 0.03),
        phase_a_objective=phase_a, phase_a_max_iters=2, accept_cap=True,
    )
    # Unbracketed warm-up expansion probes 16, 17 (a=1), 21 (a=5)
    np.testing.assert_allclose(np.array(phases[0])[:3, 0, 0], [16.0, 17.0, 21.0], atol=1e-3)
    assert res.n_evals == sum(len(p) for p in phases)
    assert np.all(np.diff(res.history) < 0.0)
    assert res.value == phase_b(res.rows, res.lattice)[0]


# ── 6. Zero SciPy imports across src/centroid/*.py + pure-NumPy kmeans_plot ──────────────────────────────────────

def test_zero_scipy_imports_across_src_centroid_and_pure_numpy_plot():
    """Every module in src/centroid/ must have zero scipy imports (top-level or lazy)."""
    centroid_dir = Path(__file__).resolve().parents[2] / "src" / "centroid"
    py_files = sorted(centroid_dir.glob("*.py"))
    assert len(py_files) >= 10

    offenders: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scipy" or alias.name.startswith("scipy."):
                        offenders.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "scipy" or mod.startswith("scipy."):
                    offenders.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not offenders, f"Found forbidden scipy imports in src/centroid/: {offenders}"
    assert not hasattr(rd, "refine_points_scipy")

    # Verify pure-NumPy periodic linear interpolation in kmeans_plot
    from centroid.kmeans_plot import interpolate_density

    rho = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    assert interpolate_density(rho, (1, 1, 1)) is rho
    const = np.full((4, 5, 6), 3.25)
    np.testing.assert_allclose(interpolate_density(const, (2.0, 1.5, 3.0)), 3.25, atol=1e-14)

    # Periodic linear 1D/3D check: doubling a 4-grid [0, 1, 2, 1] gives [0, 0.5, 1, 1.5, 2, 1.5, 1, 0.5]
    wave = np.array([0.0, 1.0, 2.0, 1.0])[:, None, None] * np.ones((1, 2, 2))
    up = interpolate_density(wave, (2.0, 1.0, 1.0))
    assert up.shape == (8, 2, 2)
    np.testing.assert_allclose(up[:, 0, 0], [0.0, 0.5, 1.0, 1.5, 2.0, 1.5, 1.0, 0.5], atol=1e-14)
    with pytest.raises(ValueError, match="zoom_factors"):
        interpolate_density(rho, (0.0, 1.0, 1.0))


# ── 7. --require-probe-rms CLI validation, --starts >= 0, & atomic _publish_selection ───────────────────────────

def test_require_probe_rms_cli_and_multistart_gate(monkeypatch):
    """CLI validation, unpruned pool retries, unrounded < check, peer agreement, and QRCP/none refusals."""
    from tests._wave_fixtures import _lazy_import_driver
    from centroid import refine_stage as stage
    from common import collectives

    cli = _lazy_import_driver("centroid.kmeans_cli")
    parser = cli.build_parser()
    for bad in ("0", "-1", "inf", "-inf", "nan"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--require-probe-rms", bad])
    with pytest.raises(SystemExit):
        parser.parse_args(["--starts", "-1"])

    cli._load_deps()
    released: list[bool] = []
    scores: list[float] = []
    wfn = SimpleNamespace(
        fft_grid=(16, 16, 16), avec=np.eye(3), alat=1.0,
        symmetry=lambda: SimpleNamespace(nk_tot=1), adopt_mesh=lambda mesh: None,
    )
    xyz = np.zeros((16, 3), dtype=np.int64)
    xyz[:, 0] = np.arange(16)
    windows = ((0, 2), (0, 4))
    monkeypatch.setattr(cli, "_resolve_symmetry", lambda *a: (None, None, None, 1, False))
    monkeypatch.setattr(cli, "_resolve_sigma_window", lambda *a: (2, 2))
    monkeypatch.setattr(cli, "resolve_sigma_ncond", lambda *a: None)
    monkeypatch.setattr(cli, "prune_band_ranges", lambda *a: (*windows, None))
    monkeypatch.setattr(cli, "_count_rule", lambda *a: None)
    monkeypatch.setattr(cli, "_resolve_weight", lambda *a, **kw: (np.ones(wfn.fft_grid), "unit", windows))
    monkeypatch.setattr(cli, "_kmeans_isdf", SimpleNamespace())
    monkeypatch.setattr(cli, "weighted_kmeans_jax", lambda *a, **kw: (None, xyz / 16.0, 1, 0.0))
    monkeypatch.setattr(cli, "_snap_and_unfold", lambda *a, **kw: (xyz, xyz / 16.0, 16, None))
    monkeypatch.setattr(stage, "refine_policy", lambda *a, **kw: (True, None))
    monkeypatch.setattr(stage, "keep_face_bands", lambda *a, **kw: None)
    monkeypatch.setattr(
        stage, "prepare_refine_context",
        lambda *a, **kw: SimpleNamespace(release=lambda: released.append(True)),
    )

    def evaluate(*a, **kw):
        receipt = dict(
            x_near=scores.pop(0), step="face", x_near_bands=2, x_near_max=2.0,
            j_start=1.0, j_end=0.1, evals=3,
        )
        return SimpleNamespace(rows=xyz, lattice=wfn.fft_grid, receipt=receipt)

    monkeypatch.setattr(stage, "refine_selection", evaluate)

    def select(*flags):
        args = parser.parse_args(["16", *flags])
        args.sigma_deck = {"sys_dim": 2}
        return cli._select_points_with_wfn(
            args, wfn, "dummy", mode=args.refine, init_mesh=object(),
            keep_weight=False, stages=cli._NoStages(), row=cli._NoStages.row, report=None,
        )

    gate = ["--require-probe-rms", "1"]
    # Without gate, unpruned slab tries 1 start and accepts 1.5; with gate, retries unpruned pool
    # until unrounded < 1.0 (1.0 fails strict <, 0.999871 passes, 0.75 left unconsumed).
    scores[:] = [1.5, 1.0, 0.999871, 0.75]
    assert select().refine["x_near"] == 1.5
    auto = select(*gate)
    assert len(auto.starts) == 2 and auto.refine["x_near"] == 0.999871
    assert scores == [0.75] and len(released) == 2

    # Exact tie 1.0 fails strict < 1.0 under --starts 1
    scores[:] = [1.0, 0.8, 0.7, 0.9]
    with pytest.raises(ValueError, match="GATE refine_probe_rms"):
        select(*gate, "--starts", "1")
    fixed = select(*gate, "--starts", "3")
    assert len(fixed.starts) == 3 and fixed.refine["x_near"] == 0.7
    assert fixed.refine["kmeans_seed"] == fixed.starts[1][0]

    # Refuse --starts > 1 with QRCP pruning (oversample > 1)
    with pytest.raises(ValueError, match="GATE refine_probe_rms.*QRCP"):
        select(*gate, "--oversample", "2", "--starts", "2")

    # Refuse --refine none, all-failing starts, and NaN score
    scores[:] = [1.1, 1.5, 1.0, np.nan]
    for flags in ([], ["--starts", "1"], ["--refine", "none"]):
        with pytest.raises(ValueError, match="GATE refine_probe_rms"):
            select(*gate, *flags)
    assert not scores

    # Cross-rank validation: passing rank 0 cannot mask invalid or disagreeing peer score
    for peer in (np.nan, np.inf, -0.5, 1.0):
        scores[:] = [0.5]
        monkeypatch.setattr(collectives, "all_gather_processes", lambda local: np.array([local, [peer]]))
        with pytest.raises(ValueError, match="GATE refine_probe_rms"):
            select(*gate, "--starts", "1")

    # Auto-fallback from refine_policy refuses with reason attached
    monkeypatch.setattr(stage, "refine_policy", lambda *a, **kw: (False, "memory"))
    with pytest.raises(ValueError, match="GATE refine_probe_rms.*memory"):
        select(*gate)


@pytest.mark.parametrize("lattice", [(8, 8, 8), (32, 32, 32)])
def test_atomic_publish_selection_consensus_and_roundtrip(tmp_path, monkeypatch, lattice):
    """_publish_selection verifies 6-field SHA-256 consensus across ranks and atomic write + reader round-trip."""
    from tests._wave_fixtures import _lazy_import_driver
    from common import collectives
    from file_io import centroids

    cli = _lazy_import_driver("centroid.kmeans_cli")
    cli._load_deps()
    path = tmp_path / "centroids_frac_2.txt"
    sel = SimpleNamespace(
        lattice=lattice, fft_grid=(8, 8, 8), n_unique=2,
        indices=np.array([[0, 2, 3], [1, 0, 7]], dtype=np.int64),
    )

    # Capture SHA-256 digest sensitivity across all 6 consensus fields (path, lattice, fft_grid, shape, dtype, bytes)
    captured: list[bytes] = []
    real_gather = collectives.all_gather_processes

    def capture_digest(h, *a, **kw):
        captured.append(np.asarray(h, dtype=np.uint8).tobytes())
        return real_gather(h, *a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(collectives, "all_gather_processes", capture_digest)
        patch.setattr(collectives, "rank0_atomic_file_transaction", lambda *a, **kw: None)
        cli._publish_selection(path, sel, "h")
        cli._publish_selection(tmp_path / "other.txt", sel, "h")
        cli._publish_selection(path, SimpleNamespace(**{**sel.__dict__, "lattice": (16, 16, 16)}), "h")
        cli._publish_selection(path, SimpleNamespace(**{**sel.__dict__, "fft_grid": (10, 10, 10)}), "h")
        cli._publish_selection(
            path, SimpleNamespace(**{**sel.__dict__, "indices": sel.indices.astype(np.int32)}), "h",
        )
        cli._publish_selection(
            path, SimpleNamespace(**{**sel.__dict__, "indices": sel.indices.reshape(1, 6)}), "h",
        )
    assert len(set(captured)) == len(captured), "Digest must distinguish path, lattice, fft_grid, dtype, and shape"

    # Real atomic publish + round-trip verification
    cli._publish_selection(path, sel, "original")
    original = path.read_bytes()
    _, rows, grid, count = centroids.read_centroid_table(path, sel.fft_grid)
    assert count == 2 and grid == lattice
    np.testing.assert_array_equal(rows, sel.indices)

    # Cross-rank digest disagreement refuses GATE centroid_consensus and leaves existing file untouched
    with monkeypatch.context() as patch:
        patch.setattr(collectives, "all_gather_processes", lambda h: np.stack([h, h ^ 1]))
        with pytest.raises(ValueError, match="GATE centroid_consensus"):
            cli._publish_selection(path, sel, "disagree")
    assert path.read_bytes() == original

    # Truncated write fails round-trip validation, cleans up temp staging file, and preserves original file
    writer = centroids.write_centroid_file

    def truncate(staged, indices, *args, **kw):
        writer(staged, indices[:1], *args, **kw)

    monkeypatch.setattr(centroids, "write_centroid_file", truncate)
    with pytest.raises(RuntimeError, match="GATE io_global_commit.*did not reproduce"):
        cli._publish_selection(path, sel, "incomplete")
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
