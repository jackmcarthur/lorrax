"""W from a few complete samples on the imaginary axis (``w_imaginary_samples``).

With the band tail the response of all transitions is known at any imaginary frequency without a pole
model.  Between the Coulomb-orthonormal fields of :mod:`gw.band_tail`

    K(i u) = K_stored(i u) + K_t(i u),        S(i u) = (1 + K)^-1 K = 1 - h^-1 W(i u) h^-+,

``K_stored`` from the stored bands, ``K_t`` from the closure moments of the omitted ones.  ``S`` is sampled at
:data:`N_SAMPLES` fixed frequencies ``u_a`` with one factorization each and represented with
:data:`N_ENERGIES` fixed energies ``g_p``,

    S(i u) = sum_p D_p g_p^2 / (g_p^2 + u^2),        D_p = sum_a C_pa S(i u_a).

With eight samples the energies are matched to the frequencies and ``C`` interpolates.  More samples do not
add energies: ``C`` is then a least-squares fit, so that a further sample cannot make the result worse.

``Sigma_c`` of a state at the energy ``E`` is linear in the samples.  A stored internal state ``m`` gives

    +- sum_p (g_p / 2) Re 1 / (+-(E - e_m) - g_p + i eta) <n m|D_p|n m>,

upper signs for an empty ``m``: an exchange energy with weights for every ``D_p``.  The omitted internal
states, the products outside of the interpolation space and the exact product read the ``D_p`` in the place of
the common poles of :mod:`gw.band_tail`.  No W model is fitted and nothing is integrated over time.

The ``g_p`` begin 2.5 eV above the energy window of the wanted states, and excitations of W below them are
not resolved one by one.  Where a wanted state can come close to an excitation (the lowest transition energy
less than :data:`_POLE_REACH_EV` above the half width of the window) the excitations below the lowest ``g_p``
are single poles of the W model of the run, which are taken out of the samples.

Sigma_c of the stored internal states is formed for the band diagonal only, so a run with the samples writes
the band-diagonal quasiparticle energies and no matrix of Sigma_c, no rotation of the states and no
``WFN_qp.h5``.  Theory: docs/theory/band-tail.md, section 5e.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.units import RYD_TO_EV
from solvers.moment_tail import (
    DenseOps, cap_psd, cho_solve_fwd, positive_part, ritz_vectors, stationary_moments)

#: Number of imaginary frequencies, the first of them zero, and of the energies between them.  The energies
#: cover the spectrum up to the plane-wave cutoff; more samples than energies are fitted, not interpolated.
N_SAMPLES = 8
N_ENERGIES = 8
#: The second frequency (eV); the last one and the highest energy in units of the plane-wave cutoff of the
#: orbitals, above which no omitted state lies much higher.
_FIRST_EV, _LAST, _HIGHEST = 4.0, 0.4, 1.08
#: The lowest energy lies this far (eV) above the half width of the window of the wanted states.
_MARGIN_EV = 2.5
#: Half width of that window (eV) where ``sigma_w_qp_window_ev`` is not given, and what the energies
#: of the fit of Sigma_c reach beyond it.
WINDOW_EV, _REACH_EV = 2.5, 0.2
#: Largest error of the stored bands' response, relative to its value for every transition.
_TIME_ERROR = 1.0e-6
#: Times are taken for transitions up to this multiple of the highest one: the short ones give the
#: odd powers of a transition energy far below a frequency.
_WIDER = 30.0
#: Occupations further than this from 0 and 1 belong to a metal.
_WHOLE = 1.0e-6
#: Single poles are taken when the lowest transition lies less than this (eV) above the half width of the
#: window.  A state at the end of the window is then close to an excitation that the energies, which begin
#: :data:`_MARGIN_EV` above the window, do not resolve.
_POLE_REACH_EV = 2.5
#: The trial functions of the single poles are interpolated between zero and the lowest three energies: the
#: poles lie below all of them, and a polynomial through every energy up to the cutoff oscillates there.
_POLE_TRIALS = 4

_FACE4 = P(None, None, "x", "y")


@dataclass(frozen=True)
class SampleRule:
    """Frequencies ``u_a`` and energies ``g_p`` (Ry), the weights ``C_pa`` between them, the window (Ry)."""

    nodes: np.ndarray                   # (n,), the first is zero
    energies: np.ndarray                # (N_ENERGIES,)
    weights: np.ndarray                 # (N_ENERGIES, n): D_p = sum_a weights[p, a] S(i u_a)
    window: float                       # range on each side of the gap that Sigma_c is fitted in
    n_energy: int                       # energies of that fit on each side
    ceiling: float | None = None        # excitations of W below it are single poles of a W model
    lowest: float | None = None         # the lowest transition energy of the run


def markov_energies(nodes, lowest: float, highest: float) -> np.ndarray:
    """The energies that interpolate best between samples at ``nodes`` for excitations in ``[lowest, highest]``.

    ``w^2 / (w^2 + u^2)`` is a rational function of ``w^2`` with its pole at ``-u^2``.  The interpolation
    error of a sum of them is smallest, uniformly over the interval, at the zeros of the Chebyshev-Markov
    function with these poles: its phase rises by pi from one zero to the next.
    """
    a, b = float(lowest) ** 2, float(highest) ** 2
    y = (-2.0 * np.asarray(nodes, float) ** 2 - a - b) / (b - a)
    inside = y + np.sqrt(y * y - 1.0)                               # the poles, mapped into the unit disk
    theta = np.concatenate([[0.0], np.geomspace(1.0e-7, np.pi, 20001)])
    theta = np.unique(np.concatenate([theta, np.pi - theta]))
    circle, phase = np.exp(1.0j * theta), np.zeros(len(theta))
    for x in inside:
        phase = phase + np.unwrap(np.angle((circle - x) / (1.0 - x * circle)))
    at = np.interp((np.arange(len(inside)) + 0.5) * np.pi, phase, theta)
    return np.sqrt(np.sort(0.5 * (np.cos(at) * (b - a) + a + b)))


def sample_weights(nodes, energies) -> np.ndarray:
    """``C`` ``(p, a)`` with ``D_p = sum_a C_pa S(i u_a)`` for ``S(i u) = sum_p D_p g_p^2 / (g_p^2 + u^2)``.

    As many samples as energies: the inverse of ``R_ap = g_p^2 / (g_p^2 + u_a^2)``.  More samples: the
    least-squares fit, whose norm does not grow with their number (the inverse for as many energies as
    samples does: its largest row sum is 180 for 8, 950 for 10 and 5400 for 12 at 80 Ry; the fit stays at 220).
    """
    nodes, energies = np.asarray(nodes, float), np.asarray(energies, float)
    value = energies[None] ** 2 / (energies[None] ** 2 + nodes[:, None] ** 2)
    if len(nodes) == len(energies):
        scale = 1.0 / np.abs(value).max(axis=1)
        return np.linalg.inv(value * scale[:, None]) * scale
    return np.linalg.pinv(value)


def sample_rule(cutoff_ry: float, window_ev: float = WINDOW_EV, n: int | None = None, *,
                poles: bool = False) -> SampleRule:
    """The rule for orbitals with the plane-wave cutoff ``cutoff_ry`` and states within ``window_ev`` of the gap.

    Frequencies: zero and a geometric series of ``n - 1`` (:data:`N_SAMPLES`) from 4 eV to 0.4 cutoffs.
    Energies: :data:`N_ENERGIES` from 2.5 eV above the window to 1.08 cutoffs, matched to the series of as many
    frequencies.  Nothing depends on the material.  ``poles``: the excitations below the lowest energy are
    single poles.
    """
    n = N_SAMPLES if n is None else int(n)
    cutoff_ev = float(cutoff_ry) * RYD_TO_EV
    if not _LAST * cutoff_ev > 2.0 * _FIRST_EV:
        raise ValueError(
            f"GATE w_imaginary_samples_cutoff: got: a plane-wave cutoff of {cutoff_ry:g} Ry; want: more than "
            f"{2.0 * _FIRST_EV / _LAST / RYD_TO_EV:.1f} Ry; why: the frequencies run from {_FIRST_EV:g} eV to "
            f"{_LAST:g} cutoffs; fix: set w_imaginary_samples = false.")
    if n < N_ENERGIES:
        raise ValueError(f"sample_rule: {n} samples cannot fix {N_ENERGIES} energies")

    def series(count):
        return np.concatenate([[0.0], np.geomspace(_FIRST_EV, _LAST * cutoff_ev, count - 1)]) / RYD_TO_EV
    nodes = series(n)
    energies = markov_energies(series(N_ENERGIES), (float(window_ev) + _MARGIN_EV) / RYD_TO_EV,
                               _HIGHEST * float(cutoff_ry))
    return SampleRule(nodes, energies, sample_weights(nodes, energies), (float(window_ev) + _REACH_EV) / RYD_TO_EV,
                      5 + 2 * int(np.ceil(max(float(window_ev) - WINDOW_EV, 0.0) / WINDOW_EV)),
                      (float(window_ev) + _MARGIN_EV) / RYD_TO_EV if poles else None)


def rule_for_run(wfns, wfn, meta, config, *, closures: bool) -> SampleRule:
    """The rule of a run; refuses what the samples do not describe.

    A state farther from its band edge than the lowest excitation of W can emit it, and one that comes close
    to that is nearly resonant with excitations which the energies, beginning 2.5 eV above the window, do not
    resolve.  Where the lowest transition energy lies less than :data:`_POLE_REACH_EV` above the half width of
    the window, the excitations below the window half width plus 2.5 eV are therefore taken as single poles
    from the W model of the run and subtracted from the samples (``w_samples_without_poles`` leaves them out,
    for comparisons).  Metals refuse.
    """
    if not closures:
        raise ValueError(
            "GATE w_imaginary_samples_tail: got: w_imaginary_samples without sigma_band_tail, or with forces; "
            "want: both closures in a run without forces; why: Sigma_c of all internal states is read from the "
            "samples, and the forces hand over no matrices for them; fix: set sigma_band_tail = true and drop the "
            "forces, or set w_imaginary_samples = false.")
    sigma, screening = config.sigma, config.screening
    window = sigma.w_qp_window_ev if bool(getattr(sigma, "w_qp_window_given", False)) else (-WINDOW_EV, WINDOW_EV)
    window_ev = max(abs(float(e)) for e in window)
    lowest_ev = transitions(wfns, meta)[3] * RYD_TO_EV
    poles = (lowest_ev < window_ev + _POLE_REACH_EV
             and not bool(getattr(screening, "w_samples_without_poles", False)))
    return replace(sample_rule(float(wfn.ecutwfc), window_ev, poles=poles), lowest=lowest_ev / RYD_TO_EV)


def pole_weights(rule: SampleRule, x, filled, eta: float) -> np.ndarray:
    """Weights ``(p, ...)`` of the ``D_p`` for internal states at ``x = E - e_m`` (Ry); ``filled`` says which are occupied.

    The excitation ``g`` of W and an empty state give ``(g / 2) / (x - g + i eta)``, a filled one
    ``(g / 2) / (x + g - i eta)``; the real part is taken, as everywhere in Sigma_c.
    """
    x, filled = np.asarray(x, float), np.asarray(filled, bool)
    g = rule.energies.reshape(-1, *([1] * x.ndim))
    return np.where(filled, -1.0, 1.0)[None] * (0.5 * g / (np.where(filled, -x, x)[None] + 1.0j * float(eta) - g)).real


def line_weights(rule: SampleRule, x, filled, eta: float) -> np.ndarray:
    """The same for the samples, ``c_a = sum_p C_pa w_p`` ``(a, ...)``: how Sigma_c reads ``S(i u_a)``."""
    return np.tensordot(rule.weights.T, pole_weights(rule, x, filled, eta), axes=1)


def amplification(rule: SampleRule, x, filled, eta: float) -> np.ndarray:
    """``sum_a |c_a| / |sum_a c_a|`` at ``x``: by how much an error of one sample counts more than in a positive sum."""
    c = line_weights(rule, x, filled, eta)
    return np.abs(c).sum(axis=0) / np.abs(c.sum(axis=0))


def condition(rule: SampleRule) -> float:
    """Condition number of ``R_ap = g_p^2 / (g_p^2 + u_a^2)``."""
    return float(np.linalg.cond(rule.energies[None] ** 2 / (rule.energies[None] ** 2 + rule.nodes[:, None] ** 2)))


def exponential_rule(nodes, lowest: float, highest: float, *, tol: float = _TIME_ERROR) -> tuple:
    """``(tau, c, error)`` with ``x / (x^2 + u_a^2) = sum_l c[a, l] exp(-x tau_l)`` for ``lowest <= x <= highest``.

    The times are LorraX's best ones for ``1/x`` (:mod:`minimax`) on a wider interval, and zero; the weights of
    every frequency come from a least-squares fit of the relative error.  ``error`` is the largest one left.
    """
    from minimax import noncrossing_levelled
    nodes = np.asarray(nodes, float)
    ratio = max(float(highest) / float(lowest), 1.5)
    x = lowest * ratio ** (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 400)))
    fine = lowest * ratio ** np.linspace(0.0, 1.0, 3000)

    def target(at):
        return at[None] / (at[None] ** 2 + nodes[:, None] ** 2)
    best = None
    for eps in 10.0 ** -np.arange(5.0, 12.5, 1.0):
        tau = np.concatenate([[0.0], np.sort(np.asarray(noncrossing_levelled(_WIDER * ratio, eps)[0])) / lowest])
        basis = np.exp(-x[:, None] * tau[None])
        c = np.stack([np.linalg.lstsq(basis / t[:, None], np.ones(len(x)), rcond=1.0e-14)[0] for t in target(x)])
        error = float(np.abs(np.exp(-fine[:, None] * tau[None]) @ c.T / target(fine).T - 1.0).max())
        if best is None or error < best[2]:
            best = (tau, c, error)
        if error <= tol:
            break
    return best


# ---------------------------------------------------------------------------
# The stored bands at the frequencies
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _mix_program(mesh):
    """``old[a] + sum_j c[a, j] x[j]`` for the four sums ``x`` of one call."""
    def mix(x, c, old):
        for j in range(int(x.shape[0])):
            old = old + c[:, j, None, None, None] * x[j][None]
        return old
    return jax.jit(mix, out_shardings=NamedSharding(mesh, _FACE4))


def transitions(wfns, meta) -> tuple:
    """``(energy - midgap, f, u, lowest, highest)`` of the screening bands (Ry); refuses a metal."""
    from ._bank_quadrature import response_weights
    energy, f, u, _, _ = response_weights(wfns, meta)
    filled, empty = f > 0.5, u > 0.5
    whole = (np.abs(f - filled) < _WHOLE).all() and (np.abs(u - empty) < _WHOLE).all()
    gap = float(energy[empty].min() - energy[filled].max()) if (filled.any() and empty.any()) else -1.0
    if not (whole and gap > 0.0):
        raise ValueError(
            "GATE w_imaginary_samples_gap: got: partly filled bands or no gap between filled and empty ones; "
            "want: an insulator; why: excitations below the energy window need single poles of W, which this "
            "form does not build yet; fix: set w_imaginary_samples = false.")
    middle = 0.5 * float(energy[empty].min() + energy[filled].max())
    return energy - middle, f, u, gap, float(energy[empty].max() - energy[filled].min())


def stored_response(wfns, meta, config, qids, mesh, nodes, *, store, receipt: dict | None = None,
                    available_device_bytes: float | None = None):
    """``X(i u_a) = (1/N_k) sum_ia rho_ai rho_ai^+ x / (x^2 + u_a^2)`` of the stored bands, row ``a n_q + iq``.

    ``x = e_a - e_i`` between a filled ``i`` and an empty stored ``a``.  ``exp(-x tau)`` separates the two
    states, so every time is one sum of :func:`gw._bank_moments.stored_band_products`, four at a call.  A call
    convolves over the whole k mesh whatever q it is asked for, so as many q as memory allows are taken at a
    call, as for the stored moments: with all q at once the work is that of one moment per four times,
    O(N_k).  Orientation and normalization are those of the stored moments: ``2 g_s h^+ X h`` is the response
    between the fields.
    """
    from common.collectives import device_put_process_local
    from common.host_spill import safe_delete
    from ._bank_moments import stored_band_products
    from .response_bank import _bank_execution
    try:
        e, f, u, lowest, highest = transitions(wfns, meta)
        tau, c, error = exponential_rule(nodes, lowest, highest)
        if receipt is not None:
            receipt.update(sample_times=len(tau), sample_time_error=error)
        filled, empty = f > 0.5, u > 0.5
        below, above = np.where(filled, e, 0.0), np.where(empty, e, 0.0)
        execute = _bank_execution(meta, mesh, dict(seconds={}, memory=[], compiled=[]), config)
        rep, n_q, n = NamedSharding(mesh, P()), len(qids), len(nodes)
        # One q holds the sums of all frequencies twice while four products are mixed into them.
        ranks, size = max(1, int(mesh.size)), float(int(meta.mu_basis.n_packed)) ** 2
        width = n_q
        if available_device_bytes is not None:
            room = float(available_device_bytes) - (16.0 * n * n_q * size / ranks if store.is_resident else 0.0)
            width = min(n_q, max(1, int(0.25 * max(0.0, room) // (16.0 * (2 * n + 4) * size / ranks))))
        if receipt is not None:
            receipt.update(sample_q_at_once=width)
        for q0 in (min(q, n_q - width) for q in range(0, n_q, width)):
            total = device_put_process_local(np.zeros((), np.complex128), rep)
            for first in range(0, len(tau), 4):
                times = tau[first:first + 4]
                left, right = np.zeros((4, *e.shape)), np.zeros((4, *e.shape))
                for j, t in enumerate(times):
                    left[j], right[j] = filled * np.exp(below * t), empty * np.exp(-above * t)
                x = stored_band_products(wfns, meta, left, right, waves=False, mesh_xy=mesh,
                                         q_ids=tuple(int(q) for q in qids[q0:q0 + width]), execute=execute)
                part = np.zeros((n, 4))
                part[:, :len(times)] = c[:, first:first + 4]
                new = _mix_program(mesh)(x, device_put_process_local(part, rep), total)
                safe_delete(x, total)
                total = new
            for a in range(n):
                store.put_device(a * n_q + q0, total[a], delete=True)
            safe_delete(total)
        if not store.is_resident:
            store.flush(agree=True)
        return store
    except BaseException:
        store.release()
        raise


# ---------------------------------------------------------------------------
# The two stages of the algebra
# ---------------------------------------------------------------------------

def screened(ops: DenseOps, k):
    """``S = (1 + K)^-1 K`` of a positive ``K`` from one Cholesky factorization, without ``1 - (1 + K)^-1``."""
    one_plus_k = ops.lin((1.0, k), one=1.0)
    low, y = cho_solve_fwd(ops, one_plus_k, k, return_factor=True, assume_hermitian=True)
    del one_plus_k
    s = ops.tri_solve(low, y, trans="C")
    del low, y
    return ops.herm(s)


def samples_stage(ops: DenseOps, operands, *, n_sets: int = 1, g_s: float, edge: float, first: float,
                  nodes: tuple, weights: tuple, with_v: bool = False, return_trials: bool = True) -> dict:
    """The samples ``S(i u_a)`` of a group of q and their ``D_p``, in the place of :func:`gw.band_tail_algebra.static_stage`.

    ``operands``: closure moments and stored moments (set by set) and ``h_sub`` as there, with ``with_v`` the
    Coulomb matrix ``V`` or a function that returns it, with five moments the fifth ones of the closure and of
    the stored bands (set by set), then the stored bands' ``X(i u_a)`` between centroids, or functions that
    return them (on faces each is then read when its sample is formed, not held beside the closure).  ``nodes``:
    the frequencies over the edge; ``weights[p][a]``: ``C_pa``.  ``weak`` is ``D_1``, ``change`` the other
    ``D_p = sum_a C_pa S(i u_a)`` (they take the places of the static stage's matrices between the stages, and
    the samples themselves are not kept); ``tail`` the size of the static response of the omitted
    bands of every q; ``v_screen`` (with ``with_v``) the Coulomb matrix
    ``V~ = V - h_sub K_t(0) [1 + K_t(0)]^-1 h_sub^+`` a W model for the single poles is built with, as in the
    static stage.  The response of the omitted bands is the mean of the two bounds with five moments and the
    lower bound with four.
    """
    from .band_tail_algebra import fourth_moment, omitted_moments, response_lower, response_mean, trial_stage
    n, at = len(nodes), 8 * n_sets + (2 if with_v else 1)
    between = list(operands[len(operands) - n:])
    more = list(operands[at:len(operands) - n])
    if len(more) not in (0, 2 * n_sets):
        raise ValueError(f"samples_stage: expected 0 or {2 * n_sets} fifth-moment operands, got {len(more)}")
    fourth = [tuple(more[i::n_sets]) for i in range(n_sets)] if more else [None] * n_sets
    h_sub = operands[8 * n_sets]
    v = operands[8 * n_sets + 1] if with_v else None
    factor = 2.0 * g_s / edge
    closure, stored = ([operands[4 * (k + i):4 * (k + i + 1)] for i in range(n_sets)] for k in (0, n_sets))
    operands.clear()                                                # each is used once
    del more
    moments, regular, k0, static = omitted_moments(
        ops, closure[0], stored[0], h_sub, edge, factor=factor, return_static=True)
    if fourth[0] is None:
        values = response_lower(ops, moments, regular, k0, static, factor, tuple(nodes))
    else:
        m4 = fourth_moment(ops, moments, regular, h_sub, *fourth[0], edge)
        fourth[0] = None
        values = response_mean(ops, [*moments, m4], regular, nodes=tuple(nodes))
        del m4
    del moments, regular, k0, static
    # The response of the omitted bands: positive, and falling along the imaginary axis.
    k_tail = [positive_part(ops, ops.lin((factor, values.pop(0))))]
    while values:
        k_tail.append(cap_psd(ops, k_tail[-1], ops.lin((factor, values.pop(0)))))
    tail = ops.top(k_tail[0])
    v_screen = None
    if with_v:
        hw = ops.mm(h_sub, screened(ops, k_tail[0]))
        v_screen = ops.herm(ops.mm(hw, h_sub, tb="C", alpha=-1.0, c=ops.lin((1.0, v() if callable(v) else v))))
        del hw, v
    h_dag, parts = ops.adj(h_sub), []
    for a in range(n):
        x, between[a] = between[a], None
        xh = ops.mm(x() if callable(x) else x, h_sub)
        del x
        framed = ops.herm(ops.mm(h_dag, xh))
        del xh
        k = ops.lin((2.0 * g_s, framed), (1.0, k_tail[a]))
        k_tail[a] = None
        del framed
        sample = screened(ops, k)
        del k
        # D_p = sum_a C_pa S(i u_a) sample by sample: the D_p and one sample are held, not all samples beside them.
        for p, row in enumerate(weights):
            if a == 0:
                parts.append(ops.lin((float(row[a]), sample)))
            else:
                parts[p] = ops.lin((1.0, parts[p]), (float(row[a]), sample))
        del sample
    del h_dag
    out = dict(weak=parts[0], change=parts[1:], tail=tail, window=[], trials=[], check=[])
    if with_v:
        out["v_screen"] = v_screen
    if n_sets == 2:
        tr = trial_stage(ops, closure[1], stored[1], h_sub, edge=edge, first=first,
                         return_trials=return_trials, fourth=fourth[1])
        out["window"], out["trials"], out["check"] = tr["window"], tr["trials"], tr["check"]
    return out


def linear_stage(ops: DenseOps, operands, poles2=None, *, edge: float, first: float, poles: tuple,
                 weights: tuple = (), nodes: tuple = (), ceiling: float = 0.0, reach: tuple | None = None) -> dict:
    """What Sigma_c reads of the ``D_p``, in the place of :func:`gw.band_tail_algebra.pole_stage`.

    ``operands``: ``h_sub``, the ``D_p`` of :func:`samples_stage`, and the matrices of the window: five (then the
    omitted internal states get the mean of the two bounds) or four (their lower bound).  ``poles``: the
    energies ``g_p`` over the edge.  ``residues[p]`` is ``h D_p h^+`` between centroids, for the stored internal
    states; ``pull`` and ``low`` are the matrices of the omitted internal states, and ``dressed``, ``between``
    the interactions of :mod:`gw.band_tail_exact` (with ``reach``), all with ``D_p`` at ``g_p``.

    With ``poles2`` ``(q, m)`` (Ry^2) of a W model, ``h_inv`` and its vectors ``b`` ``(q, n, m)`` follow
    ``h_sub``: the poles below ``ceiling`` (Ry) are taken out of the samples, that is their values at ``nodes``
    (over the edge) times ``weights[p][a] = C_pa`` out of ``D_p``, and enter the omitted internal states and the
    exact product as single poles; the stored internal states read them from the model itself.  ``n_low`` is
    their number for every q.
    """
    from .band_tail_algebra import upper_moments
    n = len(poles)
    h = operands[0]
    vectors = energies = n_low = None
    if poles2 is not None:
        v = ops.mm(operands[1], operands[2])
        del operands[1:3]
        low = (poles2 > 0.0) & (poles2 < ceiling**2)
        n_low = jnp.sum(low, axis=1).astype(jnp.float64)
        safe = jnp.where(low, poles2, 1.0)
    parts, window = list(operands[1:1 + n]), list(operands[1 + n:])
    if len(window) not in (4, 5):
        raise ValueError(f"linear_stage: expected the 4 or 5 matrices of the window, got {len(window)}")
    operands.clear()
    if poles2 is not None:
        for p in range(n):
            share = sum(float(c) / (safe + (nu * edge) ** 2) for c, nu in zip(weights[p], nodes))
            part = ops.mm(ops.col_scale(v, jnp.where(low, share, 0.0)), v, tb="C")
            parts[p] = ops.lin((1.0, parts[p]), (-1.0, ops.herm(part)))
            del part
        vectors = ops.lin((1.0 / edge, ops.col_scale(v, jnp.where(low, 1.0, 0.0))))
        energies = jnp.where(low, jnp.sqrt(safe), 0.0) / edge
        del v

    def between_centroids(d):
        hd = ops.mm(h, d)
        return ops.herm(ops.mm(hd, h, tb="C"))

    residues = [between_centroids(d) for d in parts]
    trial_nodes = (0.0, *poles)
    pairs = [ritz_vectors(ops, window[:4], g, assume_hermitian=True) for g in trial_nodes]
    s = stationary_moments(ops, pairs, trial_nodes, vectors=vectors, energies=energies, residues=parts,
                           residue_nodes=poles, vector_trials=_POLE_TRIALS)
    del pairs
    if len(window) == 5:
        upper = upper_moments(ops, window, vectors, energies, parts, first=first, poles=poles,
                              vector_trials=_POLE_TRIALS)
        s = [ops.lin((0.5, x), (0.5, y)) for x, y in zip(s, upper)] + [ops.lin((0.5, upper[4]))]
        del upper
    del window
    pull = [x if power == 0 else ops.lin((edge ** -power, x)) for power, x in enumerate(s)]
    del s
    out = dict(residues=residues, pull=pull, low=[between_centroids(x) for x in pull])
    if n_low is not None:
        out["n_low"] = n_low
    if reach is not None:
        from .band_tail_exact import interactions
        out["dressed"], out["between"] = interactions(
            ops, h, vectors, energies, parts, poles, pull, edge=edge, filled=reach[0], empty=reach[1])
    return out


# ---------------------------------------------------------------------------
# Sigma_c of the stored internal states
# ---------------------------------------------------------------------------

def window_fit(energy, values, grid, width: float) -> np.ndarray:
    """Value and slope ``(2, ...)`` at ``energy`` of the polynomial through ``values`` ``(n, ...)`` at ``grid``.

    Outside of the range of the grid by more than 2 % of ``width`` the value is that at its end, with no slope.
    """
    grid = np.asarray(grid, float)
    middle = grid.mean()
    at = np.clip(energy, middle - 0.51 * width, middle + 0.51 * width)
    powers = np.stack([(grid - middle) ** p for p in range(len(grid))], axis=1)
    c = np.linalg.solve(powers, np.asarray(values).reshape(len(grid), -1)).reshape(np.shape(values))
    u = at - middle
    value = sum(c[p] * u**p for p in range(len(grid)))
    slope = (energy == at) * sum(p * c[p] * u ** (p - 1) for p in range(1, len(grid)))
    return np.stack([value, slope])


def stored_electron_sigma(tail, wfns, meta, mesh_xy, *, irr_idx, eta: float, room_bytes: int | None = None):
    """``(value, slope)`` ``(n_k, n_external)`` of Sigma_c from the stored internal states, and the energies they belong to.

    Every ``D_p`` is contracted like an exchange energy with the weights :func:`pole_weights` of the internal
    states, at :attr:`SampleRule.n_energy` Chebyshev energies below the highest filled level and as many above
    the lowest empty one; between them Sigma_c is a polynomial.  ``tail.residues`` are used up.  The receipt
    gets the amplification of sample errors at the smallest and the largest distance of an internal state.
    """
    from . import cohsex_sigma
    from ._bank_quadrature import response_weights
    from .band_tail_electrons import symmetrized
    rule, levels, n = tail.samples, tail.crystal.levels, int(tail.n_external)
    energy = np.asarray(response_weights(wfns, meta)[0], float)[:, : levels.band_energy.shape[1]]
    filled = np.zeros(energy.shape, bool)
    filled[:, : levels.occupation.shape[1]] = levels.occupation > 0.5
    internal = np.arange(energy.shape[1]) < levels.n_internal
    top, bottom = float(energy[filled].max()), float(energy[~filled & internal[None]].min())
    half, n_p = 0.5 * rule.window, len(rule.energies)
    points = half * np.cos(np.pi * (np.arange(rule.n_energy) + 0.5) / rule.n_energy)
    grids = [top - half + points, bottom + half + points]
    at = np.concatenate(grids)
    weights = [pole_weights(rule, e_ext - energy, filled, eta) * internal[None] for e_ext in at]
    # Distance of an internal state from the external energy, positive away from resonance.
    distance = np.stack([np.where(filled, e_ext - energy, energy - e_ext) for e_ext in at])[:, :, internal]
    ends = np.array([distance.min(), distance.max()])
    tail.receipt.update(sample_distance_ev=[round(float(d) * RYD_TO_EV, 2) for d in ends], sample_amplification=[
        round(float(a), 1) for a in amplification(rule, -ends, np.zeros(2, bool), eta)])
    pairs = [(p, i * n_p + p) for i in range(len(at)) for p in range(n_p)]
    stores, tail.residues = tail.residues, []
    kw = {} if room_bytes is None else dict(room_bytes=room_bytes)
    diagonals = cohsex_sigma.compute_sigma_x_stored_tail(
        wfns, stores, tail.wedge, [w[p] for w in weights for p in range(n_p)], pairs, meta, mesh_xy,
        nb_out=n, **kw)
    got = np.zeros((len(at), energy.shape[0], n))
    for (_, m), d in zip(pairs, diagonals):
        got[m // n_p] -= np.real(d)[:, :n]
    own = energy[:, :n]
    below = own <= 0.5 * (top + bottom)
    fit = [window_fit(own, got[i * rule.n_energy:(i + 1) * rule.n_energy], grid, rule.window)
           for i, grid in enumerate(grids)]
    out = np.where(below[None], fit[0], fit[1])
    # Levels outside of the two ranges have the value at the nearer end and no slope: they are named in the log.
    outside = (own < top - rule.window) | (own > bottom + rule.window)
    bands = np.flatnonzero(outside.any(axis=0))
    tail.receipt.update(
        sample_window_ev=[round(float(e) * RYD_TO_EV, 3) for e in (top - rule.window, top, bottom, bottom + rule.window)],
        sample_outside=dict(states=int(outside.sum()), of=int(outside.size), bands=[int(i) + 1 for i in bands]))
    return symmetrized(out, levels.energy[:, :n], irr_idx), own


def empty_body(wfns, request, mesh_xy, *, n_k: int):
    """A Sigma_c of zero on the states of ``request``, laid out as a sweep over a pole model returns it."""
    from .ppm_sigma import OnShellSigma, SigmaOmegaResult, sigma_band_axis
    axis = sigma_band_axis(int(wfns.slices.nb_sigma), mesh_xy, ansatz="dynamic")
    face = NamedSharding(mesh_xy, _FACE4)
    carrier = int(axis.carrier)
    pair = jnp.zeros((2, int(n_k), carrier, carrier), jnp.complex128, device=face)
    slots = jnp.zeros((int(request.n_slot), int(n_k), carrier, int(mesh_xy.shape["y"])), jnp.complex128,
                      device=face)
    return SigmaOmegaResult(
        sigma_c_kij=OnShellSigma(pair=pair, slots=slots, request=request, mesh_xy=mesh_xy),
        band_axis=axis, band_counts=(), omega_ry=None, omega_ev=None)
