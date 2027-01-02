"""Frequencies and times of the forces.  Energies in Ry.

:class:`ResponseRule`: chi0 at imaginary frequencies from a few exponentials that separate the
empty state of a pair from the occupied one.

:class:`CarrierRule`: the internal line of Sigma_c for carriers at or inside the band edges,

    Re 1/(X + w + i eta) = sum_l g_l(X) sum_s c[s, l] r_s(w),

``X`` the distance of the internal state from the carrier, ``w`` an excitation of the screening, ``g_l``
a decaying exponential of ``X`` or cosine and sine of a complex time, ``r_s`` the samples of W: at the
imaginary frequencies and, for carriers that can emit an excitation, real and imaginary part at a few
points next to the real axis.  Times come from LorraX's rules (:mod:`minimax`), the weights from one
damped least-squares fit.  Theory: docs/theory/rpa-forces.md, docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_POWERS = 4
#: Transitions (Ry) the frequencies are made for, from the gap up to here.
_HIGHEST_TRANSITION = 60.0
#: Largest error of the frequency integral, and of the slope of chi0 in a transition energy at each frequency, relative to the
#: value at that energy.  Forces see slopes, and those of a sum of exponentials are ten times less accurate than its values.
_FREQUENCY_ERROR, _TIME_ERROR = 1.0e-4, 1.0e-3
#: The same next to the real axis, where the weights of the samples are several times larger.
_DEEP_TIME_ERROR = 2.0e-4
#: Weight of the slopes beside the values where the times of chi0 are chosen.
_SLOPES = 0.3
#: A carrier may lie inside the bands by this part of the gap before W next to the real axis is needed.
REACH = 0.75
#: Height of the points over the real axis in units of the broadening, and the largest error of the
#: best sum over them next to a pole.
_HEIGHT, _POINT_ERROR = 1.5, 1.0e-3
#: Error of chi0 at the points, relative to the peak of a pair there, and most times one rule shares.
_RESPONSE_ERROR, _RESPONSE_TIMES = 1.0e-5, 96
#: Internal states this much (Ry) further from their edge than the carriers cannot cross.
_MARGIN = 0.15
#: Errors of LorraX's rules for windows that hold a pole and for the others.  The slope of the fitted function, which the
#: forces need, is less accurate than its value: five times next to a pole, up to 100 times at the ends of the others.
_CROSSING_ERROR, _DEFINITE_ERROR = 3.0e-4, 1.0e-5
#: Largest error of 1/(X + w) for the carriers, relative to its size, that a run accepts.
_LARGEST_ERROR = 0.05
#: Damping of the weights: they would amplify errors of the samples.
_NOISE = 1.0e-6
#: Points per broadening of the grid of the fit.
_STEPS = 8.0


# ---------------------------------------------------------------------------
# chi0 on the imaginary axis
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResponseRule:
    """``x / (x^2 + nu^2) = sum_l c[nu, l] exp(-x tau_l) + sum_p c[nu, n_tau + p] x^p``, p odd."""

    nu: np.ndarray                      # (n_nu,)
    weight: np.ndarray                  # (n_nu,), with the 1/(2 pi)
    tau: np.ndarray                     # (n_tau,)
    c: np.ndarray                       # (n_nu, n_tau + 4)
    static: np.ndarray                  # (n_tau + 4,): the same for 1/x, nu = 0
    error: float                        # largest error of the slope x d/dx, relative to the value
    frequency_error: float              # of the frequency integral for two transitions


def frequency_rule(n: int, lowest: float) -> tuple:
    """``(nu, weight / 2 pi, error)`` of the best ``n`` frequencies for transitions between ``lowest`` and the highest one.

    Two transitions ask for ``int dnu/2pi 4ab / [(a^2+nu^2)(b^2+nu^2)] = 1/(a+b)``, a difference of single ones.  For those
    ``sum_k 4 weight_k x / (x^2 + nu_k^2)`` must be 1 at every ``x``: Zolotarev's rational function next to ``sign(x)``.  Its
    points are ``lowest sn/cn`` at odd multiples of ``K/2n``, modulus ``sqrt(1 - (lowest/highest)^2)``; between those lie the
    zeros that give the weights.  The largest relative error of the integral is returned.
    """
    from scipy.special import ellipj, ellipkm1
    low = (lowest / _HIGHEST_TRANSITION) ** 2
    sn, cn, *_ = ellipj(np.arange(1, 2 * int(n)) * ellipkm1(low) / (2 * int(n)), 1.0 - low)
    poles, zeros = (lowest * sn / cn)[0::2] ** 2, (lowest * sn / cn)[1::2] ** 2
    weight = np.array([np.prod((zeros - x) / np.delete(poles - x, k)) for k, x in enumerate(poles)])
    x = lowest * (_HIGHEST_TRANSITION / lowest) ** np.linspace(0.0, 1.0, 4000)
    ripple = (x[:, None] * weight / (x[:, None] ** 2 + poles)).sum(axis=1)
    nu, weight = np.sqrt(poles), 0.5 * weight / (ripple.max() + ripple.min())
    a = lowest * (_HIGHEST_TRANSITION / lowest) ** np.linspace(0.0, 1.0, 60)
    line = 2.0 * a[:, None] / (a[:, None] ** 2 + nu[None] ** 2)
    value = (line * weight) @ line.T * (a[:, None] + a[None])
    return nu, weight, float(np.abs(value - 1.0).max())


def _decays(ratio: float, eps: float) -> np.ndarray:
    from minimax import noncrossing_levelled
    found = noncrossing_levelled(ratio, eps)
    return np.asarray(found[0] if isinstance(found, tuple) else found.tau)


def response_rule(lowest: float, highest: float, n_nu: int = 0, *, deep: bool = False, closest: float | None = None) -> ResponseRule:
    """The rule for transitions between ``lowest`` and ``highest``; ``n_nu = 0``: as many as they need.

    ``deep``: some carrier needs W next to the real axis.  ``closest``: the smallest ``X + w`` of a carrier's step ``X`` and an
    excitation ``w``; ``1/(X + w)`` is no sum over frequencies that all lie above it, so they start at half of it.
    """
    if not (np.isfinite(lowest) and float(lowest) > 0.0):
        raise ValueError(
            f"GATE forces_quadrature: got: lowest transition {lowest!r} Ry; want: strictly positive gap > 0; "
            "why: imaginary-axis response quadrature requires a positive gap; fix: use an insulating system.")
    if not (np.isfinite(highest) and float(highest) > 0.0):
        raise ValueError(
            f"GATE forces_quadrature: got: highest transition {highest!r} Ry; want: finite positive span; "
            "why: response quadrature spans [lowest, highest]; fix: check WFN band energies.")
    start = float(lowest) if closest is None else min(float(lowest), 0.5 * float(closest))
    if n_nu <= 0:
        n_nu = next((n for n in range(8, 65, 2) if frequency_rule(n, start)[2] < _FREQUENCY_ERROR), 64)
    nu, weight, frequency_error = frequency_rule(n_nu, start)
    from scipy.optimize import least_squares
    ratio, best, points = max(float(highest) / float(lowest), 1.5), None, np.append(nu, 0.0)[:, None]

    def relative(x, tau=None):
        """``x / (x^2 + nu^2)`` and its slope over that value, or what the times ``tau`` have for them: ``(nu, x[, l])``."""
        value = x / (x**2 + points**2)
        if tau is None:
            return np.ones_like(value), (points**2 - x**2) / (x**2 + points**2)
        r = x[:, None] / highest
        decay = np.exp(-x[:, None] * tau)
        waves = np.concatenate([decay, r, r**3], axis=1), np.concatenate([-x[:, None] * tau * decay, r, 3.0 * r**3], axis=1)
        return tuple(a / value[..., None] for a in waves)

    def both(parts):
        return np.concatenate([parts[0], _SLOPES * parts[1]], axis=1)
    x = lowest * ratio ** (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 160)))
    fine, target = lowest * ratio ** np.linspace(0.0, 1.0, 2000), both(relative(x))

    def missed(log_tau):
        q, _ = np.linalg.qr(both(relative(x, np.exp(log_tau))))
        return (target - np.einsum("vxl,vl->vx", q, np.einsum("vxl,vx->vl", q, target))).ravel()
    for eps in 10.0 ** -np.arange(3.0, 10.5, 0.5):                  # the best times for 1/x, to start from
        tau = np.exp(np.sort(least_squares(missed, np.log(_decays(ratio, eps) / lowest)).x))
        found = np.stack([np.linalg.lstsq(a, b, rcond=1e-13)[0] for a, b in zip(both(relative(x, tau)), target)])
        error = float(np.abs(np.einsum("vxl,vl->vx", relative(fine, tau)[1], found) - relative(fine)[1]).max())
        if best is None or error < best.error or not np.isfinite(best.error):
            c = np.zeros((len(points), len(tau) + N_POWERS))
            c[:, :len(tau)] = found[:, :-2]
            c[:, len(tau) + 1], c[:, len(tau) + 3] = found[:, -2] / highest, found[:, -1] / highest**3
            best = ResponseRule(nu, weight, tau, c[:-1], c[-1], error, frequency_error)
        if error <= (_DEEP_TIME_ERROR if deep else _TIME_ERROR):
            break
    return best


# ---------------------------------------------------------------------------
# The internal line of Sigma_c
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Window:
    """Internal electrons and holes between two distances from their band edge, and their times.

    A kind that is not in the window has the range ``(0, 0)``.
    """

    electrons: tuple
    holes: tuple
    times: np.ndarray                   # complex, exp(i t X), Im t >= 0


@dataclass(frozen=True)
class CarrierRule:
    """Rows are samples of W: the imaginary frequencies, then ``Re W`` and ``Im W`` at the points."""

    windows: tuple
    c: np.ndarray                       # (n_nu + 2 n_z, channels), see channels()
    points: np.ndarray                  # (n_z,) complex
    response_times: np.ndarray          # complex times of chi0 at the points
    response_c: np.ndarray              # (2 n_z, channels) of those times: Re and Im of chi0
    error: float
    lowest: float                       # lowest excitation of the screening

    @property
    def angles(self) -> np.ndarray:
        """For :func:`gw.forces.matrices.near_axis_stage`: half the largest phase of chi0."""
        return 0.5 * np.angle(1.0 / (self.lowest**2 - self.points**2))


def channels(times) -> list:
    """``(cos, sin)`` channel of every time; ``sin`` is None for a decaying exponential."""
    out, n = [], 0
    for t in np.asarray(times, complex):
        out.append((n, None if t.real == 0.0 else n + 1))
        n += 1 if t.real == 0.0 else 2
    return out


def _waves(times, x) -> np.ndarray:
    """The functions of :func:`channels` at ``x``: ``(n_x, channels)``."""
    e = np.exp(1.0j * np.asarray(times)[None] * np.asarray(x)[:, None])
    return np.concatenate([np.stack([e[:, i].real] + ([] if sin is None else [e[:, i].imag]), 1)
                           for i, (_, sin) in enumerate(channels(times))], axis=1)


def _axis_points(depth: float, lowest: float, eta: float) -> np.ndarray:
    """Points ``a + 1.5 i eta`` for carriers up to ``depth`` inside the bands.

    Next to a pole ``zeta`` the best sum over the points misses by ``prod_j |(zeta - z_j)/(zeta - z_j^*)|``.
    Each new point goes where this is largest.
    """
    a = np.arange(0.0, depth + 4.0 * eta, eta / 10.0)
    start = min(lowest - 2.0 * eta, REACH * lowest)
    zeta, inside = a + 1.0j * eta, (a <= depth) & (a >= start)
    error, points, free = np.zeros(len(a)), [], a >= max(start - 2.0 * eta, 0.5 * eta)
    while inside.any() and error[inside].max() > np.log(_POINT_ERROR) and free.any():
        worst = a[inside][np.argmax(error[inside])]
        best = a[free][np.argmin(np.abs(a[free] - worst))]
        points.append(complex(best, _HEIGHT * eta))
        free &= np.abs(a - best) > 0.7 * eta
        for node in (points[-1], -np.conj(points[-1])):
            error = error + np.log(np.abs((zeta - node) / (zeta - np.conj(node))))
    return np.array(sorted(points, key=lambda p: p.real), complex)


def _samples(w, nu, points) -> np.ndarray:
    """``r_s(w) = 2w/(w^2 - z^2)`` ``(n_w, n_nu + 2 n_z)``."""
    s = 2.0 * w[:, None] / (w[:, None] ** 2 - np.concatenate([1.0j * nu, points])[None] ** 2)
    return np.concatenate([s.real, s[:, len(nu):].imag], axis=1)


def _fit(basis, samples, target, size) -> np.ndarray:
    """``c[s, l]`` with ``target[x, w] = sum basis[x, l] c[s, l] samples[w, s]`` in units of ``size[x, w]``."""
    def reduced(a, weight):
        scale = np.abs(a * weight[:, None]).max(axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        u, s, vt = np.linalg.svd(a * weight[:, None] / scale, full_matrices=False)
        if s.size == 0 or not (np.isfinite(s[0]) and s[0] > 0.0):
            raise ValueError(
                "GATE carrier_rule: got: singular quadrature basis (s[0] == 0); want: non-degenerate basis; "
                "why: least-squares fit is undefined; fix: check carrier depth and broadening.")
        keep = s > 1.0e-10 * s[0]
        return u[:, keep] / weight[:, None], s[keep], vt[keep] / scale
    row = 1.0 / size.min(axis=1)
    u, su, vu = reduced(basis, row / row.max())
    v, sv, vv = reduced(samples, np.ones(len(samples)))
    r2, n_u, n_v = 1.0 / size**2, len(su), len(sv)
    inner = np.einsum("wj,xw,wn->xjn", v, r2, v, optimize=True)
    normal = np.einsum("xi,xm,xjn->ijmn", u, u, inner, optimize=True).reshape(n_u * n_v, -1)
    right = np.einsum("xi,xw,wj->ij", u, r2 * target, v, optimize=True).ravel()
    damping = (_NOISE**2 * np.trace(normal) / (n_u * n_v)
               * (1.0 / (su[:, None] * sv[None])).ravel() ** 2)
    found = np.linalg.solve(normal + np.diag(damping), right).reshape(n_u, n_v)
    return (vu.T @ (found / (su[:, None] * sv[None])) @ vv).T


def _distances(low, high, eta, *, scale: float | None = None) -> np.ndarray:
    """Values between two bounds: dense where a denominator can be small."""
    span = max(float(high) - float(low), 1.0e-12)
    if eta == 0.0:
        denom = max(float(low), 1.0e-6) if scale is None else max(float(scale), 1.0e-6)
        first = max(1.0e-12 * span, min(1.0e-3 * span, 0.05 * denom))
        return np.concatenate([[low], low + first * (span / first) ** np.linspace(0.0, 1.0, 150)])
    start = min(max(low, 0.0) + 6.0 * eta, high)
    first = max(start, 1.0e-3 * high)
    return np.concatenate([np.arange(low, start, eta / _STEPS),
                           first * (high / first) ** np.linspace(0.0, 1.0, 70)])


def _low_excitations(lowest: float, eta: float) -> np.ndarray:
    """Excitation energies from ``lowest`` up to the broadening: as many per factor e as there are per broadening above.

    With steps of ``eta / _STEPS`` alone, a lowest excitation far below the broadening has its next neighbour many times
    higher.  The samples at the lowest imaginary frequencies vary with ``w`` itself there, and a fit that knows only the two
    ends of that step is wrong between them.
    """
    if not lowest < eta:
        return np.zeros(0)
    return lowest * (eta / lowest) ** np.linspace(0.0, 1.0, 2 + int(_STEPS * np.log(eta / lowest)))


def _box_times(
    low: float, high: float, eta: float, close: bool, *, x_high: float | None = None,
) -> np.ndarray:
    """LorraX's times for ``1/(d + i eta)``, ``low <= d <= high``; those of ``1/d`` far from a pole.

    Not in a window ``close`` to one: its ``high`` leaves out large excitations, which plain decays miss.
    When ``x_high`` is given (carrier ``X`` upper bound ``x_max + lowest``), scale the minimax error by
    the actual carrier ``X``-ratio ``x_high / low`` instead of ``(x_max + 20 * edge) / low``.
    """
    if low >= 2.0 * eta and not (close and eta):
        r = high / low
        r_x = r if x_high is None else max(1.0, float(x_high) / float(low))
        eps = max(1.0e-12, min(0.1 * _DEFINITE_ERROR, 10.0 * _DEFINITE_ERROR / r_x))
        return 1.0j * _decays(r, eps) / low
    from minimax import analytic_box_rule
    eps = _CROSSING_ERROR if low <= 0.0 else _DEFINITE_ERROR
    rule = analytic_box_rule((low, high, eta, eta), eps)
    if not rule.sup_error <= eps:
        raise ValueError(
            f"GATE carrier_times: got: a time rule with error {rule.sup_error:.1e} for denominators "
            f"between {low:.3f} and {high:.3f} Ry; want: {eps:.0e}; why: states deep inside the bands "
            "cross the poles of W; fix: a larger sigma_regularization_ev, or leave them out.")
    times = np.asarray(rule.times)
    return times[np.argsort(np.abs(times))]


def carrier_rule(rule: ResponseRule, *, depth: tuple, lowest: float, far: tuple, edge: float,
                 eta: float) -> CarrierRule:
    """The rule for electrons and holes up to ``depth`` (a number each) inside the bands.

    ``lowest``: the lowest excitation of the screening, also the gap; ``far``: how far internal electrons
    and holes lie from their band edge; ``edge``: distance of the omitted bands from the carriers.
    ``eta`` broadens every pair, but only if some carrier can come near a pole.
    """
    lowest_f = float(lowest)
    if not (np.isfinite(lowest_f) and lowest_f > 0.0):
        raise ValueError(
            f"GATE forces_quadrature: got: lowest transition {lowest!r} Ry; want: strictly positive gap > 0; "
            "why: carrier response quadrature requires a positive band gap; fix: use an insulating system.")
    edge_f = float(edge)
    if not (np.isfinite(edge_f) and edge_f > lowest_f):
        raise ValueError(
            f"GATE forces_quadrature: got: carrier closure edge {edge!r} Ry <= lowest transition {lowest_f!r} Ry; "
            "want: finite edge > lowest (carrier depth must stay below the stored-band closure edge); "
            "why: a non-positive or sub-gap edge makes the screening frequency span invalid and produces NaN; "
            "fix: raise number_bands or remove carriers near the top of the stored band window.")
    depth_t = tuple(float(d) for d in depth)
    if len(depth_t) != 2 or not all(np.isfinite(d) and d >= 0.0 for d in depth_t):
        raise ValueError(
            f"GATE forces_quadrature: got: carrier depths {depth!r}; want: two finite non-negative depths (e, h); "
            "why: carrier quadrature windows require finite non-negative distances from the band edges; "
            "fix: check carrier weights and band energies.")
    deep = tuple(bool(d > REACH * lowest_f) for d in depth_t)
    eta_f = float(eta)
    if not np.isfinite(eta_f) or eta_f < 0.0 or (any(deep) and eta_f <= 0.0):
        raise ValueError(
            f"GATE forces_quadrature: got: broadening eta = {eta!r} Ry with deep={deep} "
            f"(depths={depth_t}, threshold={REACH * lowest_f:.4f} Ry); "
            "want: finite strictly positive eta > 0 whenever any carrier is deeper than 0.75 * gap "
            "(and eta >= 0 otherwise); "
            "why: deep carriers cross poles of W near the real axis where eta <= 0 divides by zero or produces NaN; "
            "fix: set sigma_regularization_ev > 0 or leave out deep carriers.")
    lowest, edge, depth = lowest_f, edge_f, depth_t
    eta = eta_f if any(deep) else 0.0
    points = _axis_points(max(depth), lowest, eta) if eta else np.zeros(0, complex)
    cut = tuple(min(d + _MARGIN, f) if near else 0.0 for near, d, f in zip(deep, depth, far))
    # (range of electrons, range of holes, smallest and largest X, whether a pole is inside)
    plans = [((0.0, cut[0]), (0.0, 0.0), -depth[0], cut[0] + lowest + depth[1], True)] * deep[0]
    plans += [((0.0, 0.0), (0.0, cut[1]), -depth[1], cut[1] + lowest + depth[0], True)] * deep[1]
    plans += [((cut[0], np.inf), (cut[1], np.inf), min(c - d for c, d in zip(cut, depth)),
               lowest + max(far[0] + depth[1], far[1] + depth[0]), False)]
    w_max, n_nu, windows, blocks, error = 20.0 * edge, len(rule.nu), [], [], 0.0
    for electrons, holes, x_min, x_max, close in plans:
        x, own = _distances(x_min, x_max, eta, scale=max(x_min + lowest, 1.0e-6)), -x_min
        w = lowest * (w_max / lowest) ** np.linspace(0.0, 1.0, 90)
        if close:                                                   # dense up to the last point, and below eta
            w = np.unique(np.concatenate([
                _distances(lowest, w_max, eta), np.arange(lowest, max(depth) + 8.0 * eta, eta / _STEPS),
                _low_excitations(lowest, eta)]))
        times = _box_times(
            x_min + lowest, x_max + (own + 4.0 * eta if close else w_max), eta, close,
            x_high=x_max + lowest,
        )
        d, basis = x[:, None] + w[None], _waves(times, x)
        size = np.sqrt(d * d + eta * eta)
        # Far from a pole the imaginary frequencies are enough, and all that is well posed.
        near = points if close else points[:0]
        # The same relative error everywhere: a larger one at the poles would spoil the slopes there.
        c = _fit(basis, _samples(w, rule.nu, near), d / size**2, 1.0 / size)
        # A fit with too few points is good at them and wrong between them: look there as well.
        x, w = (np.sort(np.append(grid, 0.5 * (grid[1:] + grid[:-1]))) for grid in (x, w))
        d = x[:, None] + w[None]
        size = np.sqrt(d * d + eta * eta)
        found = _waves(times, x) @ c.T @ _samples(w, rule.nu, near).T
        error = max(error, float((np.abs(found - d / size**2) * size).max()))
        blocks.append(np.pad(c, ((0, n_nu + 2 * len(points) - len(c)), (0, 0))))
        windows.append(Window(electrons, holes, times))
    if not error <= _LARGEST_ERROR:
        raise ValueError(
            f"GATE carrier_rule: got: an error of {error:.1e} in 1/(X + w) for carriers {depth[0]:.3f} and "
            f"{depth[1]:.3f} Ry inside the bands and a gap of {lowest:.3f} Ry; want: {_LARGEST_ERROR:.0e}; why: "
            "their forces would be wrong by about as much; fix: leave out the deepest carriers.")
    times, chi = _response_near_axis(points, lowest, lowest + sum(far))
    return CarrierRule(tuple(windows), np.concatenate(blocks, axis=1), points, times, chi, error, lowest)


def _response_near_axis(points, lowest: float, highest: float) -> tuple:
    """``x/(x^2 - z^2)`` at the points from LorraX's times for W: ``(times, c (2 n_z, channels))``."""
    from minimax import response_group_rules
    if not len(points):
        return np.zeros(0, complex), np.zeros((0, 0))
    times, blocks = [], []
    for group in response_group_rules(lowest, highest, points, rel_tol=_RESPONSE_ERROR,
                                      capacity=_RESPONSE_TIMES):
        # 1/(x - z) = sum_l a_l exp(-(x - r) t_l), and 1/(x + z) = sum_l b_l exp(-(x - r) t_l^*).
        t = np.asarray(group["t"])[:group["count"]]
        a, b = (np.asarray(group["value"])[:, side, :len(t)] * np.exp(group["reference_ry"] * s)
                for side, s in ((0, t), (1, np.conj(t))))
        cos, sin = 0.5 * (a + b), 0.5j * (a - b)
        columns = []
        for i, (_, second) in enumerate(channels(1.0j * t)):
            columns += [cos[:, i]] + ([] if second is None else [sin[:, i]])
        block = np.zeros((len(points), len(columns)), complex)
        block[np.asarray(group["members"])] = np.stack(columns, axis=1)
        times.append(1.0j * t)
        blocks.append(block)
    c = np.concatenate(blocks, axis=1)
    return np.concatenate(times), np.concatenate([c.real, c.imag])


def shared(make, *, mesh=None):
    """The result of ``make()`` on the first rank, for all: round-off may change the number of times."""
    from common.collectives import rank0_compute_broadcast
    from runtime.blas_env import blas_thread_pool

    def _run():
        with blas_thread_pool(cap=16):                              # a GPU rank starts with one
            return make()

    return rank0_compute_broadcast(_run, mesh=mesh)
