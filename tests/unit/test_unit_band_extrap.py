"""Unit tests for band extrapolation fixes and semicore broadening / HeadSigmaDiag consistency."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest


def test_band_extrapolation_high_band_invariance_kweights_and_weyl_monotonicity():
    """fit_band_extrapolation_spectral must compute omega_lo strictly from the +-10 eV
    fitting pool (invariant to adding +40/+80 eV bands), and build_band_ladder must
    normalize kweights and enforce Weyl monotonicity (c > 0, e_weyl[0] >= e_mean[-1])."""
    from common.units import RYD_TO_EV
    from gw.band_extrapolation import (
        SHELL_OK,
        build_band_ladder,
        fit_band_extrapolation_spectral,
        pooled_state_mask,
    )

    # 1. kweights normalization on BandLadder.
    n_dft = 60
    ns = np.arange(1, n_dft + 1, dtype=np.float64)
    e_k0 = (-5.0 + 3.0 * ns ** (2.0 / 3.0)) / RYD_TO_EV
    e_k1 = (-5.0 + 5.0 * ns ** (2.0 / 3.0)) / RYD_TO_EV
    enk_ry = np.vstack([e_k0, e_k1])
    lad_w0 = build_band_ladder(enk_ry=enk_ry, kweights=np.array([3.0, 1.0]), n_target=200)
    np.testing.assert_allclose(lad_w0.w_k, np.array([0.75, 0.25]), rtol=1e-14)
    assert lad_w0.c_ev > 0.0

    # 2. Weyl monotonicity validation: negative/flat slope c <= 0 must raise ValueError.
    enk_desc = np.vstack([50.0 - 0.1 * ns, 50.0 - 0.1 * ns]) / RYD_TO_EV
    with pytest.raises(ValueError, match="c > 0"):
        build_band_ladder(enk_ry=enk_desc, n_target=200)

    # 3. Shell-closing step at the top of a valid DFT ladder keeps e_weyl strictly monotonic
    #    with e_weyl[0] >= e_mean[-1] (and >= e_dft_ev[-1] for Gamma-only).
    e_step = (-2.0 + 4.0 * ns ** (2.0 / 3.0)) / RYD_TO_EV
    e_step[-1] += 3.0 / RYD_TO_EV
    lad_step = build_band_ladder(enk_ry=e_step[None, :], n_target=200)
    assert lad_step.c_ev > 0.0
    assert float(lad_step.e_weyl_ev[0]) >= float(lad_step.e_dft_ev[-1, 0]) - 1.0e-12
    assert np.all(np.diff(lad_step.e_weyl_ev) > 0.0)

    # 4. High-band ceiling guard: adding extreme unpooled conduction bands (+95 eV,
    #    pushing max(e) - floor past SHELL_OMEGA_GRID_EV[1]=40 eV) must not collapse the
    #    Omega search grid and must keep omega_ev, beta, residual_ev, tail_ratio, and s_inf
    #    on the +-10 eV pool bit-identical!
    n_dft2 = 120
    ns2 = np.arange(1, n_dft2 + 1, dtype=np.float64)
    enk2_ry = ((-6.0 + 3.5 * ns2 ** (2.0 / 3.0)) / RYD_TO_EV)[None, :]
    ladder = build_band_ladder(enk_ry=enk2_ry, n_target=1000)
    counts = np.array([60, 90, 120], dtype=np.int64)
    a1, a2, a3 = 60, 90, 120
    floor = ladder.floor_ev(a1)
    assert 40.0 < floor < 60.0  # ensure +95 eV pushes max(e) - floor + 2 > 40 eV!

    def _synth_sigma(e_states_ev, omega_true=10.0, beta_true=3.0):
        # Exact model cumulative sums S(N_j) = S_0 + a_i * sum_{m<=N_j} (E_m - E_i + omega)^-beta.
        s_out = np.zeros((3,) + e_states_ev.shape, dtype=np.complex128)
        for idx_s, ei in np.ndenumerate(e_states_ev):
            om_eff = max(omega_true, float(ei) - floor + 2.0)
            amp = -1.2e4
            base = -2.5 - 0.02 * float(ei)
            for j, nj in enumerate((a1, a2, a3)):
                e_b, w_b = ladder._terms(a1, nj)
                val = base + amp * float(np.sum(w_b * (e_b - float(ei) + om_eff) ** (-beta_true)))
                s_out[(j,) + idx_s] = val - 0.05j
        return s_out

    e_near = np.array([[-4.0, -1.0, 2.0, 6.0]])
    s_near = _synth_sigma(e_near)
    fit_near = fit_band_extrapolation_spectral(
        counts, s_near, ladder, e_state_ev=e_near, fit_mask=pooled_state_mask(e_near))

    e_with_high = np.array([[-4.0, -1.0, 2.0, 6.0, 40.0, 95.0]])
    s_with_high = _synth_sigma(e_with_high)
    fit_with_high = fit_band_extrapolation_spectral(
        counts, s_with_high, ladder, e_state_ev=e_with_high,
        fit_mask=pooled_state_mask(e_with_high))

    assert fit_with_high.omega_ev == fit_near.omega_ev
    assert fit_with_high.beta == fit_near.beta
    assert fit_with_high.residual_ev == fit_near.residual_ev
    np.testing.assert_array_equal(fit_with_high.tail_ratio[:, :4], fit_near.tail_ratio)
    np.testing.assert_array_equal(fit_with_high.s_inf[:, :4], fit_near.s_inf)
    # High unpooled bands (+40, +80 eV) stay finite, valid, and SHELL_OK without shifting Omega.
    assert np.all(fit_with_high.failure == SHELL_OK)
    assert np.isfinite(fit_with_high.tail_ratio).all()
    assert np.all(fit_with_high.tail_ratio > 0.0)


def test_semicore_stencil_boundary_guard_and_head_sigma_eta_consistency():
    """Semicore patch planning must never let a Z finite-difference stencil straddle the
    coarse-to-near eta jump, sigma_box_plan must reject mixed-eta coarse groups, and
    HeadSigmaDiag must keep exact closed-form deck broadening across band_rows, at_slots, on_shell."""
    from common.units import RYD_TO_EV
    from gw.head_correction import HeadSigmaDiag
    from gw.qp_support import (
        SEMICORE_ETA_EV,
        oneshot_support_ev,
        read_halfwidth_ev,
        semicore_patch_escapes,
        semicore_patches_ev,
        stencil_eta_uniform,
        window_labels,
    )

    h = read_halfwidth_ev()
    sigma = SimpleNamespace(omega_step_ev=0.25, coarse_windows_ev=lambda: ())
    deck_grid = np.arange(-12.0, 12.01, 0.25)

    # 1. Coarse state at -17.0 eV with near_lo = -15.5 eV: _snap would push hi to -15.0,
    #    but semicore_patches_ev caps hi at near_lo - h - edge (-16.001), avoiding a 1 meV cliff.
    e_deep = np.array([[-17.0, -5.0, 2.0]])
    patches = semicore_patches_ev(e_deep, np.array([[True, False, False]]), near_lo_ev=-15.5)
    assert len(patches) == 1
    assert patches[0][1] <= -15.5 - h - 1.0e-3 + 1.0e-12
    assert not semicore_patch_escapes(
        e_deep, np.array([[True, False, False]]), -15.5, patches).any()

    # 2. Coarse state at -15.7 eV (within h = 0.5 eV of near_lo = -15.5 eV):
    #    semicore_patch_escapes must report True (no abuts bypass allowing a straddling stencil!).
    e_straddle = np.array([[-15.7, -5.0, 2.0]])
    abuts_patch = ((-20.0, -15.501, SEMICORE_ETA_EV),)
    assert semicore_patch_escapes(
        e_straddle, np.array([[True, False, False]]), -15.5, abuts_patch).any()

    # 3. oneshot_support_ev absorbs a boundary coarse state (-12.2 eV, straddling deck near_lo=-12.0)
    #    onto the near grid so EVERY state's [E-h, E+h] stencil reads one uniform eta!
    e_all = np.array([[-45.0, -12.2, -5.0, 2.0]])
    req = np.array([[False, False, True, True]])
    coarse = np.array([[True, True, False, False]])
    grid, windows = oneshot_support_ev(sigma, deck_grid, e_all, req, coarse)
    uniform = stencil_eta_uniform(grid, e_all, windows, eta_ev=0.25)
    assert uniform.all(), f"expected uniform stencil eta for all states, got {uniform}"
    # The -45 eV deep semicore stays on its own coarse patch; -12.2 eV moved onto the near grid.
    assert len(windows) == 1 and windows[0][1] < -35.0
    assert grid[0] <= -45.0 - h and float(np.min(grid[grid > windows[0][1]])) <= -12.2 - h

    # 4. HeadSigmaDiag keeps exact closed-form deck broadening (never blurred by SEMICORE_ETA_EV=5 eV,
    #    which would bias metallic plasmon heads like Na by ~40%) across band_rows, at_slots, on_shell.
    base_eta_ev = 0.25
    base_eta_ry = base_eta_ev / RYD_TO_EV
    eta_grid_ev, _ = window_labels(grid, windows, base_eta_ev)
    omega_ry = grid / RYD_TO_EV
    omega_eta_ry = eta_grid_ev / RYD_TO_EV
    enk_ry = e_all / RYD_TO_EV
    occ = (enk_ry < 0.0).astype(np.float64)
    poles = np.array([1.1 - 1j * base_eta_ry, 2.3 - 0.15j])
    residues = np.array([-0.4, -0.2])

    head = HeadSigmaDiag.build(
        omega_grid_ry=omega_ry, enk_ry=enk_ry, efermi_ry=0.0, occupations=occ,
        poles_ry=poles, residues_ry=residues, cell_volume=250.0, nk_tot=4,
    )
    rows = head.band_rows(0, enk_ry.shape[1])
    near_mask = np.isclose(eta_grid_ev, base_eta_ev)
    coarse_mask = ~near_mask
    slot_c = int(np.flatnonzero(coarse_mask)[0])
    slot_n = int(np.flatnonzero(near_mask)[0])
    slots = np.array([np.full(enk_ry.shape, slot_c), np.full(enk_ry.shape, slot_n)])
    got_slots = head.at_slots(slots)
    np.testing.assert_array_equal(got_slots[0], rows[slot_c])
    np.testing.assert_array_equal(got_slots[1], rows[slot_n])
    val, deriv = head.on_shell(enk_ry)
    dw = 1.0e-6
    fd = (head.on_shell(enk_ry + dw)[0] - head.on_shell(enk_ry - dw)[0]) / (2.0 * dw)
    np.testing.assert_allclose(deriv, fd, rtol=1.0e-6, atol=1.0e-8)
    restored = HeadSigmaDiag(**asdict(head))
    np.testing.assert_array_equal(restored.band_rows(0, enk_ry.shape[1]), rows)

    # 5. sigma_box_plan rejects non-uniform omega_eta within a coarse group or near mismatch.
    from gw.ppm_windows import branches_for_omega_grid
    from gw.sigma_box_plan import plan_sigma_windows
    from gw.mpa.sigma_windows import summarize_tangential_poles

    branches = branches_for_omega_grid(
        omega_ry, E_cond=enk_ry, H_val=-enk_ry, cond_mask=occ == 0, val_mask=occ > 0)
    p2 = np.array([[0.5, 2.0]])
    cnt = np.array([2], dtype=np.int64)
    summ = summarize_tangential_poles(
        p2, cnt, branches, regularization_width_ry=base_eta_ry, edge_factor=1.5)
    _, grp = window_labels(grid, windows, base_eta_ev)
    bad_eta = omega_eta_ry.copy()
    bad_eta[np.flatnonzero(grp == 0)[0]] += 0.1
    with pytest.raises(ValueError, match="uniform within coarse omega_group"):
        plan_sigma_windows(
            summ, branches, omega_ry, base_eta_ry, eps=1.0e-3, scope=None,
            print_fn=lambda *_: None, omega_eta_ry=bad_eta, omega_group=grp)
