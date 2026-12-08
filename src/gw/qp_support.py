"""The sampled Σ(ω) support: the one owner of where the dynamic Σ grid reaches.

Invariant (owner 2026-09-27). The support the one-shot and every SC map sample
stays inside

    D  ∪  [ min_{n∈R} E_in,n − P ,  max_{n∈R} E_in,n + P ]

* ``D`` is the deck's explicit request (``sigma_omega_min_ev`` /
  ``sigma_omega_max_ev``, or the patch list): a fixed interval that never grows.
  Unset edges give the sample next to E_F.
* ``R`` is the requested states: the QP-window identities (nval/ncond) the W
  model treats as active (``tangential_recipe.active_band_mask``), outside
  ``sc_frozen_core_bands``, and quasiparticles at the previous map
  (:func:`quasiparticle_mask`).  Under ``clamp``/``static`` only those inside
  the padded requested window (``scissor.sc_padded_window_ev``).
* ``E_in`` is each state's input energy for the map: DFT at the one-shot and SC
  map 0, the carried QP eigenvalue after.  It is never a root: eqp0, eqp1, Z
  and a fixed-point solve do not enter this module.
* ``P`` is flat: :data:`SUPPORT_PAD_EV` = 2 eV at the one plan (the one-shot
  and SC map 0; owner 2026-09-28: one plan, held).  Later maps hold the
  support and move an edge only when a requested state's read support
  [E − h, E + h] (h = :func:`read_halfwidth_ev`, the Z stencil) leaves it, to
  E ± P, the plan's own pad around that state.  The envelope is the union
  over the maps since the plan.

A requested state with Z ∉ (0, 1] at the previous map has no quasiparticle
(UNIFY §2.4: its energy sits within ~η of a pole cluster of Σ_n).  It leaves
``R``: its energy never moves the support, and while it lies off the support
it reads the out-of-grid rule of ``qsgw_utils.sigma_eval_omega`` and is named
in the log.  This is what keeps a runaway state (Na 8^3 b63, Z ≈ −382;
Fe 4^3 k4 b26, Z = 2.82) from growing the grid.

:func:`assert_support_in_envelope` refuses a support that leaves the
invariant; every caller checks the grid it is about to sample.
"""

from __future__ import annotations

import numpy as np

#: Flat support pad of the one plan (one-shot, SC map 0) and of every
#: extension, in eV (owner 2026-09-27: "highest requested state + 2 eV";
#: 2026-09-28: plan once, hold, rebuild by the same rule on an escape).  An
#: extension triggers when a requested state's read support E ± h (h = 0.5 eV)
#: leaves the grid, and moves that edge to E ± 2 eV, the edge the plan would
#: set for that state: 1.5 eV of free motion before it can trigger again.
#: Tempting, and why not: the map-1 re-plan at 1 eV.  It changed the grid,
#: and so every Sigma executable's frequency extent, on every SC run (a
#: recompile at map 1), while the held rules already paid for the map-0 grid.
SUPPORT_PAD_EV = 2.0


def read_halfwidth_ev():
    """Half-width of the Σ(ω) samples one state's evaluation reads.

    A state is counted on its grid while [E − dE, E + dE] is, dE the Z
    stencil spacing (``eqp_bgw.Z_FINITE_DIFFERENCE_EV``): the omega-grid Z
    (``sigma_omega_grid_debug``) reads Σ at E ± dE; on shell Z is exact, so
    this is only the support pad's coverage margin.
    """
    from .eqp_bgw import Z_FINITE_DIFFERENCE_EV
    return float(Z_FINITE_DIFFERENCE_EV)


def quasiparticle_mask(z_kn):
    """``Z ∈ (0, 1]`` per state: a quasiparticle.

    The upper bound is read on the build grid (``sigma_box_plan.snap_outward``,
    1e-4 cells): a flat-Σ state sits at Z = 1 to within its round-off, and an exact ``z <= 1`` lets round-off drop it (Fe 4^3 SC: 76 vs 75
    tail samples).
    """
    from .sigma_box_plan import snap_outward
    z = np.asarray(z_kn, dtype=np.float64)
    finite = np.where(np.isfinite(z) & (z > 0.0), z, 0.0)
    z_down = np.vectorize(lambda x: snap_outward(x, 1., -1))(finite)
    return np.isfinite(z) & (z > 0.0) & (z_down <= 1.0)


def requested_states(sigma, frozen_core_bands, energy_relative_ev, required_kn,
                     active_n=None, quasiparticle_kn=None):
    """The requested set ``R`` of this map (module docstring), ``(nk, nb)`` bool."""
    energy = np.asarray(energy_relative_ev, dtype=np.float64)
    required = np.array(np.broadcast_to(
        np.asarray(required_kn, dtype=bool), energy.shape))
    # Frozen core blocks stay at DFT in the SC Hamiltonian; they never
    # require a Sigma sample.
    required[:, :int(frozen_core_bands)] = False
    if sigma.out_of_grid == "cover":
        if active_n is not None:
            required &= np.asarray(active_n, dtype=bool)[None, :]
    else:
        from .gw_config import sigma_classification_window_ev
        from .scissor import sc_padded_window_ev
        win_lo, win_hi = sc_padded_window_ev(*sigma_classification_window_ev(sigma))
        required &= (energy >= win_lo) & (energy <= win_hi)
    if quasiparticle_kn is not None:
        required &= np.asarray(quasiparticle_kn, dtype=bool)
    return required


def support_envelope_ev(energy_relative_ev, requested_kn, pad_ev):
    """``[min_R E − pad, max_R E + pad]`` in eV, or None when ``R`` is empty."""
    energy = np.asarray(energy_relative_ev, dtype=np.float64)
    requested = np.broadcast_to(np.asarray(requested_kn, dtype=bool), energy.shape)
    if not requested.any():
        return None
    return (float(np.min(energy[requested])) - float(pad_ev),
            float(np.max(energy[requested])) + float(pad_ev))


def requested_reads_ev(energy_relative_ev, requested_kn, step_ev, pad_ev=SUPPORT_PAD_EV):
    """The energies around the requested states that W's line must cover, ``E - mu`` (eV), 1-D.

    Each requested state's input energy at every offset of ``[-pad, +pad]`` on the
    Sigma step.  The W recipe passes its own pad (``tangential_recipe
    .SUPPORT_READ_PAD_EV``, 5 eV), wider than the plan's 2 eV.  The one source of where
    W's line supports must hold (``tangential_recipe.support_rule_line_sites``);
    the caller passes its own requested mask (one-shot or SC map), so neither
    path's semicore rule is decided here.  Empty when nothing is requested.
    """
    energy = np.asarray(energy_relative_ev, dtype=np.float64)
    requested = np.broadcast_to(np.asarray(requested_kn, dtype=bool), energy.shape)
    step, pad = float(step_ev), float(pad_ev)
    offsets = step * np.arange(-int(np.floor(pad / step + 1e-9)),
                               int(np.floor(pad / step + 1e-9)) + 1)
    return (energy[requested][:, None] + offsets[None, :]).ravel()


def union_envelope(first, second):
    """The smallest interval holding both envelopes (None is empty)."""
    if first is None:
        return second
    if second is None:
        return first
    return (min(first[0], second[0]), max(first[1], second[1]))


def screening_transfer_reads_ev(sigma, energy_relative_ev, requested_kn, frame_mu_ev):
    """Absolute physical reads setting the support of a window-aware W model."""
    if sigma.w_accuracy == "optical":
        return frame_mu_ev + np.asarray(sigma.w_qp_window_ev)
    if sigma.w_accuracy in ("compact", "compact_narrow", "ordered_optical"):
        return frame_mu_ev + required_transfer_reads_ev(sigma, energy_relative_ev, requested_kn)
    return None


def required_transfer_reads_ev(sigma, energy_relative_ev, requested_kn):
    """Physical W coverage for the explicit Sigma range and protected states with the native pad."""
    from .gw_config import sigma_requested_edges_ev
    return np.asarray(union_envelope(
        sigma_requested_edges_ev(sigma),
        support_envelope_ev(energy_relative_ev, requested_kn, SUPPORT_PAD_EV)))


def assert_support_in_envelope(grid_ev, deck_grid_ev, envelope_ev, step_ev, *,
                               context):
    """Refuse a sampled support that leaves ``D ∪ envelope`` (module docstring).

    A grown edge lands on the step lattice, so it may overshoot its envelope
    edge by less than one step; one step is the tolerance.
    """
    grid = np.asarray(grid_ev, dtype=np.float64)
    deck = np.asarray(deck_grid_ev, dtype=np.float64)
    lo, hi = float(deck[0]), float(deck[-1])
    if envelope_ev is not None:
        lo, hi = min(lo, float(envelope_ev[0])), max(hi, float(envelope_ev[1]))
    tol = float(step_ev) * (1.0 + 1e-9)
    if grid[0] < lo - tol or grid[-1] > hi + tol:
        raise ValueError(
            f"GATE sigma_support_envelope ({context}): the sampled Sigma support "
            f"[{grid[0]:+.4f}, {grid[-1]:+.4f}] eV leaves the deck request "
            f"[{deck[0]:+.4f}, {deck[-1]:+.4f}] eV joined with the requested-state "
            f"envelope {envelope_ev} eV (E_in of the requested quasiparticles "
            f"+/- the plan pad).  FALSE case: every sampled frequency is the deck's "
            f"or within a pad of a requested state's input energy.  A root, a "
            f"no-quasiparticle state or a state outside the Sigma window may not "
            f"grow the grid; see gw/qp_support.py.")


def grow_support_ev(grid_ev, energy_relative_ev, requested_kn, step_ev, *,
                    pad_ev, trigger_ev):
    """Extend only the outer samples of ``grid_ev`` over the triggering states.

    A requested state triggers when E ∓ ``trigger_ev`` leaves the grid; the
    crossed edge moves to E ∓ ``pad_ev`` on the ``step_ev`` lattice.  Every
    old sample is kept, and an interior hole of a patched grid keeps its
    refusal (``qsgw_utils.assert_omega_grid_covers``).
    """
    from common.units import RYD_TO_EV
    from .qsgw_utils import assert_omega_grid_covers

    grid = np.asarray(grid_ev, dtype=np.float64)
    energy = np.asarray(energy_relative_ev, dtype=np.float64)
    requested = np.asarray(requested_kn, dtype=bool)
    step = float(step_ev)
    if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0.0)
            or not np.isfinite(step) or step <= 0.0):
        raise ValueError("Sigma support requires an ascending finite grid and positive step")
    if energy.ndim != 2 or requested.shape not in ((energy.shape[1],), energy.shape):
        raise ValueError("Sigma support: energies and requested identity masks disagree")
    requested = np.broadcast_to(requested, energy.shape)
    if not np.isfinite(energy[requested]).all():
        raise ValueError("Sigma support: requested energies must be finite")
    trigger, pad = float(trigger_ev), float(pad_ev)
    if not (np.isfinite(trigger) and trigger >= 0.0 and np.isfinite(pad) and pad >= trigger):
        raise ValueError("Sigma support: need 0 <= trigger_ev <= pad_ev")
    assert_omega_grid_covers(
        energy / RYD_TO_EV, requested, grid / RYD_TO_EV,
        context="Sigma requested-state support")
    below = requested & (energy - trigger < grid[0])
    above = requested & (energy + trigger > grid[-1])
    if not (below.any() or above.any()):
        return grid
    lower = float(np.min(energy[below])) - pad if below.any() else float(grid[0])
    upper = float(np.max(energy[above])) + pad if above.any() else float(grid[-1])
    n_lower = int(np.ceil((grid[0] - lower) / step))
    n_upper = int(np.ceil((upper - grid[-1]) / step))
    return np.concatenate((
        grid[0] - step * np.arange(n_lower, 0, -1), grid,
        grid[-1] + step * np.arange(1, n_upper + 1)))


def plan_support_ev(sigma, deck_grid_ev, energy_relative_ev, requested_kn):
    """The plan: ``D ∪ [min_R E − P, max_R E + P]`` with P = SUPPORT_PAD_EV.

    Returns ``(grid, envelope)``.
    """
    pad = SUPPORT_PAD_EV
    grid = grow_support_ev(deck_grid_ev, energy_relative_ev, requested_kn,
                           float(sigma.omega_step_ev), pad_ev=pad, trigger_ev=pad)
    envelope = support_envelope_ev(energy_relative_ev, requested_kn, pad)
    assert_support_in_envelope(grid, deck_grid_ev, envelope, sigma.omega_step_ev,
                               context="plan")
    return grid, envelope


def hold_support_ev(sigma, deck_grid_ev, held_grid_ev, held_envelope,
                    energy_relative_ev, requested_kn):
    """A held map: keep ``held_grid_ev`` unless a requested read support leaves it.

    Returns ``(grid, envelope, event)`` with event ``"hold"`` or ``"extend"``;
    the envelope is the running union since the last plan.
    """
    grid = grow_support_ev(held_grid_ev, energy_relative_ev, requested_kn,
                           float(sigma.omega_step_ev), pad_ev=SUPPORT_PAD_EV,
                           trigger_ev=read_halfwidth_ev())
    envelope = union_envelope(held_envelope, support_envelope_ev(
        energy_relative_ev, requested_kn, SUPPORT_PAD_EV))
    assert_support_in_envelope(grid, deck_grid_ev, envelope, sigma.omega_step_ev,
                               context="held map")
    event = "hold" if grid.size == np.asarray(held_grid_ev).size else "extend"
    return grid, envelope, event


# ---------------------------------------------------------------------------
# The semicore patch (owner 2026-09-28/29)
# ---------------------------------------------------------------------------
# Coarse ("semicore") states (``band_partition.semicore_floor``: occupied, below
# the minimum energy of the lowest requested valence band) stay in the QP
# matrix with their full Sigma
# rows, but are read at their own energy on ONE held patch of the grid, below
# the near support and at SEMICORE_ETA_EV, instead of stretching the near grid
# (and its crossing windows) down to them at the deck eta.  The patch is
# planned at SC map 0 over the semicore DFT energies with the plan's pad and
# held; a semicore read support that leaves it extends it by the same rule
# (never shrinks), as the near support does.  A semicore state that rises into
# the near grid reads the near grid.

#: Broadening of the automatic coarse (semicore) windows (eV).  Owner
#: 2026-09-29: "i don't care if the broadening is like, 8 eV or something.
#: there should be some broadening that works".  Converged fixed points at
#: coarse eps 3e-3, far windows at 1 eV (claim 2960), E_F +- 1 eV std/max
#: against the smallest converged eta: Fe 4^3 charge (ref 1 eV) 1.2/8.0 meV at
#: 3 eV, 3.6/15.9 at 5, 8.2/26.7 at 8; MoS2 3x3 (ref: deck eta) 2.9/20.0 at 5,
#: 4.6/31.8 at 8.  5 eV is the largest with a few meV std on both; the coarse
#: windows then add 47 (Fe) and 37 (MoS2) tau pairs per map, and every
#: coarse Z stays in (0, 1].
SEMICORE_ETA_EV = 5.0
#: Patch sampling step (eV): eta_semi / 2 resolves the broadened Sigma.
SEMICORE_PATCH_STEP_EV = 0.5 * SEMICORE_ETA_EV
#: A patch's top sample stays this far (eV) below the near grid's bottom (and
#: an automatic patch this far outside a user window), so the joined grid
#: ascends strictly with no uncovered sliver.
SEMICORE_PATCH_EDGE_EV = 1.0e-3
#: Certificate tolerance of the coarse windows (peak-relative, never tighter
#: than the deck's sigma_quadrature_eps; owner 2026-09-29: "maybe like 3e-3 for
#: that error is a good place to start").  The crossing count falls with
#: ln(1/eps): the Fe 4^3 coarse window takes 188 nodes at 3e-3 against 253 at
#: 1e-4, MoS2 3x3 125 against 186 (closed-form law, eta 1 eV).  Its semicore QP
#: bias and protected feedback are measured in claim 2960 (WINSPLIT).
SEMICORE_EPS = 3.0e-3


def _snap(lo, hi, step):
    return float(np.floor(lo / step) * step), float(np.ceil(hi / step) * step)


def semicore_patches_ev(energy_rel_ev, semicore_kn, near_lo_ev, *, pad_ev=SUPPORT_PAD_EV,
                        previous=(), min_eta_ev=SEMICORE_ETA_EV):
    """The held automatic patches, one per coarse manifold: ``((lo, hi, eta), ...)``.

    Each masked energy below the near grid is padded by ``pad_ev``; padded
    intervals that touch merge, so the manifolds are the coarse levels
    separated by global gaps wider than twice the pad.  Each is snapped
    outward to SEMICORE_PATCH_STEP_EV, joined with ``previous`` (a patch only
    grows) and its top kept below ``near_lo_ev`` with a ``read_halfwidth_ev``
    buffer whenever the patch's coarse energies allow, so a coarse patch
    never artificially abuts the near grid by 1 meV.
    How manifolds share Sigma rule windows is the planner's choice
    (``sigma_box_plan.plan_sigma_windows``, the closed-form node law).
    """
    e = np.asarray(energy_rel_ev, float)[np.asarray(semicore_kn, bool)]
    e = np.sort(e[e < float(near_lo_ev)])
    step, pad = SEMICORE_PATCH_STEP_EV, float(pad_ev)
    h = read_halfwidth_ev()
    prev_spans = [(float(p[0]), float(p[1])) for p in (previous or ())]
    spans = [_snap(x - pad, x + pad, step) for x in e] + prev_spans
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    top = float(near_lo_ev) - SEMICORE_PATCH_EDGE_EV
    guard_top = float(near_lo_ev) - h - SEMICORE_PATCH_EDGE_EV
    out = []
    for lo, hi in merged:
        if lo >= top:
            continue
        hi_cap = min(hi, top)
        if hi_cap > guard_top:
            e_in = e[(e >= lo) & (e <= hi)]
            req_hi = max(guard_top, float(e_in[-1]) + h) if e_in.size else guard_top
            prev_hi = max((p_hi for p_lo, p_hi in prev_spans if p_lo <= hi and p_hi >= lo),
                          default=-np.inf)
            hi_cap = min(hi_cap, max(req_hi, prev_hi))
        if hi_cap > lo:
            out.append((lo, hi_cap, max(float(SEMICORE_ETA_EV), float(min_eta_ev))))
    return tuple(out)


def _inside_any(e, windows):
    inside = np.zeros(np.shape(e), bool)
    for w in windows or ():
        inside |= (e >= float(w[0])) & (e <= float(w[1]))
    return inside


def semicore_patch_escapes(energy_rel_ev, semicore_kn, near_lo_ev, patches, user_windows=()):
    """Coarse states below the near grid, outside every user window, whose read
    support [E-h, E+h] leaves the automatic patches.

    A stencil [E-h, E+h] must stay strictly within one uniform-eta patch and
    never straddle the coarse-to-near broadening jump at ``near_lo_ev``."""
    e = np.asarray(energy_rel_ev, float)
    h = read_halfwidth_ev()
    below = (np.asarray(semicore_kn, bool) & (e < float(near_lo_ev))
             & ~_inside_any(e, user_windows))
    ok = np.zeros(e.shape, bool)
    for lo, hi, _ in patches or ():
        ok |= (e - h >= float(lo)) & (e + h <= float(hi))
    return below & ~ok


def patch_on_grid_ev(patch, near_lo_ev):
    """A held window as sampled on this map: its top clipped below the near grid."""
    return (float(patch[0]), min(float(patch[1]), float(near_lo_ev) - SEMICORE_PATCH_EDGE_EV),
            float(patch[2]))


def coarse_windows_ev(near_lo_ev, patches, user_windows=()):
    """The coarse windows of this map, ascending: ``((lo, hi, eta, fixed), ...)``.

    User windows (``sigma_omega_patches_ev`` triples) are fixed; an automatic
    patch is clipped below the near grid and outside every user window, and
    may split around one.  ``fixed`` windows are never grouped with another.
    """
    edge = SEMICORE_PATCH_EDGE_EV
    users = sorted((float(u[0]), float(u[1]), float(u[2])) for u in (user_windows or ()))
    out = [(lo, min(hi, float(near_lo_ev) - edge), eta, True) for lo, hi, eta in users
           if lo < float(near_lo_ev) - edge]
    for p in patches or ():
        pieces = [patch_on_grid_ev(p, near_lo_ev)[:2]]
        for u_lo, u_hi, _ in users:
            cut = []
            for lo, hi in pieces:
                if hi < u_lo - edge or lo > u_hi + edge:
                    cut.append((lo, hi))
                    continue
                if lo < u_lo - edge:
                    cut.append((lo, u_lo - edge))
                if hi > u_hi + edge:
                    cut.append((u_hi + edge, hi))
            pieces = cut
        out += [(lo, hi, float(p[2]), False) for lo, hi in pieces if hi > lo]
    return tuple(sorted(out))


def window_grid_ev(window):
    """One coarse window's samples at eta/2, ending exactly at its top."""
    lo, hi, eta = float(window[0]), float(window[1]), float(window[2])
    n = int(np.ceil((hi - lo) / (0.5 * eta) - 1e-9)) + 1
    return np.linspace(lo, hi, max(n, 2))


def joined_grid_ev(near_grid_ev, windows):
    """The sampled Sigma support: every coarse window's samples, then the near grid."""
    near = np.asarray(near_grid_ev, dtype=np.float64)
    if not windows:
        return near
    return np.concatenate([window_grid_ev(w) for w in windows] + [near])


def window_labels(omega_ev, windows, eta_ev):
    """Per sample: its broadening (eV) and its coarse window index (-1 = near grid)."""
    w = np.asarray(omega_ev, dtype=np.float64)
    eta = np.full(w.shape, float(eta_ev))
    group = np.full(w.shape, -1, dtype=np.int64)
    for g, win in enumerate(windows or ()):
        inside = (w >= float(win[0]) - 1e-9) & (w <= float(win[1]) + 1e-9)
        is_fixed = bool(win[3]) if len(win) > 3 else False
        win_eta = float(win[2]) if is_fixed else max(float(win[2]), float(eta_ev))
        eta[inside], group[inside] = win_eta, g
    return eta, group


def stencil_eta_uniform(omega_ev, eval_ev, windows, eta_ev, halfwidth_ev=None):
    """Per evaluation energy, whether its [E-h, E, E+h] interpolation stencil reads one eta.

    Checks every active bracketing grid slot (interpolation weight > 1e-12) at
    the clamped probes ``E - h``, ``E``, and ``E + h`` so no finite-difference
    derivative or linear interpolation straddles a broadening jump between a
    coarse window and the near grid (or between two windows of different eta).
    """
    omega = np.asarray(omega_ev, dtype=np.float64).reshape(-1)
    ev = np.asarray(eval_ev, dtype=np.float64)
    if omega.size < 2:
        return np.ones(ev.shape, dtype=bool)
    h = read_halfwidth_ev() if halfwidth_ev is None else float(halfwidth_ev)
    grid_eta, _ = window_labels(omega, windows, eta_ev)
    lo, hi = float(omega[0]), float(omega[-1])
    probes = (np.clip(ev - h, lo, hi), np.clip(ev, lo, hi), np.clip(ev + h, lo, hi))
    eta_min = np.full(ev.shape, np.inf, dtype=np.float64)
    eta_max = np.full(ev.shape, -np.inf, dtype=np.float64)
    for p in probes:
        idx_hi = np.clip(np.searchsorted(omega, p, side="left"), 1, omega.size - 1)
        idx_lo = idx_hi - 1
        denom = np.where(omega[idx_hi] > omega[idx_lo], omega[idx_hi] - omega[idx_lo], 1.0)
        w_hi = (p - omega[idx_lo]) / denom
        use_lo = w_hi < 1.0 - 1.0e-12
        use_hi = w_hi > 1.0e-12
        e_lo = grid_eta[idx_lo]
        e_hi = grid_eta[idx_hi]
        eta_min = np.where(use_lo, np.minimum(eta_min, e_lo), eta_min)
        eta_max = np.where(use_lo, np.maximum(eta_max, e_lo), eta_max)
        eta_min = np.where(use_hi, np.minimum(eta_min, e_hi), eta_min)
        eta_max = np.where(use_hi, np.maximum(eta_max, e_hi), eta_max)
    return (eta_max - eta_min) <= 1.0e-9 * np.maximum(1.0, eta_max)


def coarse_identities(coarse_class, e_dft_ry, compute_mode):
    """Coarse (semicore) identities: DFT energy below ``meta.coarse_class``'s floor
    on a route that reads the patch (:func:`semicore_patch_route`), a bool mask."""
    from common.units import RYD_TO_EV
    e_ev = np.asarray(e_dft_ry, dtype=np.float64) * RYD_TO_EV
    if (coarse_class is None or not coarse_class.n_coarse
            or not semicore_patch_route(compute_mode)):
        return np.zeros(e_ev.shape, dtype=bool)
    return e_ev < float(coarse_class.coarse_floor_ev)


def coarse_windows_plan(sigma, energy_rel_ev, semicore_kn, near_lo_ev, held=None):
    """The coarse windows of a map: ``(patch, event, windows)``; one rule for the
    one-shot and every SC map.

    ``held=None`` plans (the one-shot and SC map 0); a held patch is kept, or
    extended when a coarse read support leaves it.  The deck's ``lo:hi:eta``
    windows serve only the coarse class and refuse without one.
    """
    users = getattr(sigma, "coarse_windows_ev", tuple)()
    semicore = np.asarray(semicore_kn, dtype=bool)
    if not semicore.any():
        if users:
            raise ValueError(
                "GATE sigma_coarse_window: sigma_omega_patches_ev lo:hi:eta windows serve "
                "the coarse (semicore) class of dynamic Sigma (MPA/tangential or "
                "GN/HL-PPM, scalar or sector), and no occupied state of this run lies "
                "below the coarse floor (or its Sigma is static).")
        return None, "", ()
    auto = semicore & ~_inside_any(energy_rel_ev, users)
    base_eta_ev = float(getattr(sigma, "regularization_ev", 0.0) or 0.0)
    min_eta_ev = max(float(SEMICORE_ETA_EV), base_eta_ev)
    if held is None:
        patch, event = semicore_patches_ev(
            energy_rel_ev, auto, near_lo_ev, min_eta_ev=min_eta_ev), "plan"
    elif semicore_patch_escapes(energy_rel_ev, semicore, near_lo_ev, held, users).any():
        candidate = semicore_patches_ev(
            energy_rel_ev, auto, near_lo_ev, previous=held, min_eta_ev=min_eta_ev)
        if candidate == tuple(held):
            patch, event = held, "hold"
        else:
            patch, event = candidate, "extend"
    else:
        patch, event = held, "hold"
    return patch, event, coarse_windows_ev(near_lo_ev, patch, users)


def oneshot_support_ev(sigma, deck_grid_ev, energy_rel_ev, requested_kn, coarse_kn):
    """The one-shot's sampled support: ``(grid, coarse windows)``.

    The near grid is the plan over the requested set (:func:`plan_support_ev`),
    the near grid SC map 0 plans.  A coarse window reads Sigma broadened by its
    own eta, so only the coarse states the near grid never reads use one: those
    outside the requested set, which would otherwise take Sigma(omega = 0)
    (``qsgw_utils.sigma_eval_omega``), tens of eV from their own energy.  A
    requested coarse state keeps its read at the deck eta, and any unrequested
    coarse state whose [E-h, E+h] read stencil would straddle the near-grid
    lower edge is absorbed into the near grid so its stencil keeps uniform eta.
    """
    energy = np.asarray(energy_rel_ev, dtype=np.float64)
    req = np.array(np.broadcast_to(np.asarray(requested_kn, dtype=bool), energy.shape))
    coarse = np.broadcast_to(np.asarray(coarse_kn, dtype=bool), energy.shape)
    users = getattr(sigma, "coarse_windows_ev", tuple)()
    h = read_halfwidth_ev()
    while True:
        near, _ = plan_support_ev(sigma, deck_grid_ev, energy, req)
        off = coarse & ~req
        straddle = (off & ~_inside_any(energy, users)
                    & (energy + h > float(near[0]) - SEMICORE_PATCH_EDGE_EV)
                    & (energy - h < float(near[0])))
        if not straddle.any():
            break
        req |= straddle
    if not off.any() and users:
        # The deck's lo:hi:eta windows serve coarse reads; a one-shot whose
        # coarse states are all requested reads none, so they are ignored
        # (an SC map still refuses them: sc_iteration._sc_sampled_support).
        import warnings
        warnings.warn("sigma_omega_patches_ev coarse windows have no state to serve in this "
                      "one-shot (every coarse state is requested); ignored",
                      RuntimeWarning, stacklevel=2)
        return near, ()
    _, _, windows = coarse_windows_plan(sigma, energy, off, float(near[0]))
    return joined_grid_ev(near, windows), windows


def semicore_patch_route(compute_mode):
    """THE one predicate for a Sigma route that reads the semicore patch.

    Every dynamic Sigma route (MPA/tangential, scalar or sector, and GN/HL-PPM)
    runs the one pole executor and window planner
    (``mpa.sigma.compute_sigma_c_mpa_omega_grid``; ``mpa.sector_sigma`` calls
    it once per sector pair with the same options), so the coarse class
    (``meta.coarse_class``, built once in ``gw_init.coarse_class_for_deck``)
    and its windows are route-independent.
    """
    from .gw_config import ComputeMode
    return ComputeMode(getattr(compute_mode, 'value', compute_mode)).is_dynamic
