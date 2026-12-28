"""States of a density matrix deeper inside the bands than the lowest excitation of the screening.

Such a state can emit an excitation ``w``: its denominator ``X + w`` crosses zero.  The full-frequency
Sigma_c treats this with windows of internal states and complex times, one rule per box of
denominators (:func:`minimax.analytic_box_rule`), and with ``W`` at complex frequencies.  The same is
done here, with the same broadening for every pair:

    Re 1/(X + w + i eta) = sum_l Re or Im exp(i t_l X) sum_k c[k, l] s_k(w).

**Windows.**  Internal states within ``depth + _MARGIN`` of their band edge can cross; the deeper ones
cannot, and get a rule of their own.  The box of the first window ends where the last excitation
that can be emitted does.  LorraX splits the excitations there too; here the weights, one linear
least-squares fit, carry the higher ones along.

**W between the samples.**  A Sigma run reads W near the real axis from a model with poles.  A gradient
must come from the samples themselves, so they lie closer: next to the imaginary frequencies,
``z_j = a_j + 1.5 i eta``.  With ``s(z, w) = 2w/(w^2 - z^2)`` the ``s_k`` are ``s(i nu_k)`` and the real and
imaginary part of ``s(z_j)``.  The best sum over the points alone has at ``zeta = -X + i eta`` the relative
error ``prod_j |(zeta - z_j)/(zeta - z_j^*)|``, for points a distance ``D`` apart about ``exp(-2 pi eta / D)``.
As in the compact sampling of the W model each new point goes where this product is largest, or next
to there, until it is below ``_POINT_ERROR``.

**chi0** is needed at the same points, where pairs of low energy cross.  Its times and weights are
those of a Sigma run (:func:`minimax.response_group_rules`); they resolve ``1.5 eta`` here and 2.6 eV
there, which is why there are more of them.

Every sum over states stays a sum of products of functions of two energies
(:meth:`gw.rpa_stored.Term.parts`), and the bands above the stored ones, tens of eV away, answer at these
points as at zero frequency.  Theory: docs/theory/rpa-forces.md.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np

from .rpa_algebra import N_POWERS
from .rpa_stored import PACKED, PAIR, Term, empty_bands, power_terms, states_weight

#: An external state may lie inside the bands by this part of the gap before all this is needed.
REACH = 0.75
#: Height of the points over the real axis, in units of the broadening.
_HEIGHT = 1.5
#: Largest error of the best sum over the samples next to a pole, relative to the pole.
_POINT_ERROR = 0.01
#: Error of chi0 at the points, relative to the peak of a pair there, and most times one rule shares.
_RESPONSE_ERROR, _RESPONSE_TIMES = 1.0e-5, 96
#: Internal states this much (Ry) further from their edge than the external ones cannot cross.
_MARGIN = 0.15
#: Error of LorraX's rules for one window, in the units of :func:`minimax.analytic_box_rule`.
_CROSSING_ERROR, _DEFINITE_ERROR = 3.0e-3, 1.0e-3
#: Damping of the weights: components of the fit that the samples hold with less than this are left.
_NOISE = 1.0e-6
#: Points per broadening of the grid of the fit.  With 3 it misses by 7 % between them, with 5 by 1 %.
_STEPS = 5.0
#: Threads of the fits at most.  LorraX's rules set their own and are slow under any other number.
_THREADS = 16


@dataclass(frozen=True)
class Window:
    """Internal electrons or holes between two distances from their band edge (Ry)."""

    electrons: bool
    near: float
    far: float
    times: np.ndarray                   # (n_t,) complex, Im >= 0


@dataclass(frozen=True)
class DeepLine:
    """What :class:`gw.sigma_density.Line` is for states near the band edges.

    Channels are cosine and sine of every time in turn, window after window.  ``c``, ``even``, ``odd``:
    per imaginary frequency, as there; ``near``: per point next to the real axis the angle for
    :func:`gw.rpa_algebra.screened_near_axis`, the weights of chi0 at that point (real and imaginary
    part) and those of the channels in ``Re S``, ``Im S`` and next to an omitted band.
    """

    windows: tuple
    c: np.ndarray                       # (n_nu, n_channels)
    even: np.ndarray
    odd: np.ndarray
    points: np.ndarray                  # (n_z,) complex, Ry
    chi_times: np.ndarray               # (n_w,) complex
    near: tuple
    error: float
    lowest: float

    @property
    def n_channels(self) -> int:
        return 2 * sum(len(w.times) for w in self.windows)

    @property
    def key(self) -> tuple:
        def rows(a, pad):
            return tuple(tuple(map(float, r)) + (0.0,) * pad for r in a)
        return (self.n_channels, rows(self.c, 0), rows(self.even, N_POWERS),
                rows(self.odd, N_POWERS))


# ---------------------------------------------------------------------------
# Samples and weights
# ---------------------------------------------------------------------------

def axis_points(*, depth: float, lowest: float, eta: float) -> np.ndarray:
    """Points ``a + 1.5 i eta`` for states up to ``depth`` inside the bands.

    They reach the accuracy without help from the imaginary frequencies, whose weights would have to
    be large for that and would amplify the errors of chi0 there.
    """
    a = np.arange(0.0, depth + 4.0 * eta, eta / 10.0)
    # Further below the lowest excitation no state comes near a pole.
    zeta, inside = a + 1.0j * eta, (a <= depth) & (a >= lowest - 2.0 * eta)
    # At a = 0 a point would be one more imaginary frequency, without an imaginary part of chi0.
    error, points, free = np.zeros(len(a)), [], a >= max(lowest - 4.0 * eta, 0.5 * eta)
    while inside.any() and error[inside].max() > np.log(_POINT_ERROR) and free.any():
        worst = a[inside][np.argmax(error[inside])]
        best = a[free][np.argmin(np.abs(a[free] - worst))]
        z = complex(best, _HEIGHT * eta)
        points.append(z)
        free &= np.abs(a - best) > 0.7 * eta
        for node in (z, -np.conj(z)):                               # s(z) is even in z
            error = error + np.log(np.abs((zeta - node) / (zeta - np.conj(node))))
    return np.array(sorted(points, key=lambda p: p.real), complex)


def sampled(w, nu, points) -> np.ndarray:
    """``s_k(w)`` ``(n_w, n_nu + 2 n_z)``: at the ``i nu``, then real and imaginary parts at the points."""
    z = np.concatenate([1.0j * np.asarray(nu), points])
    s = 2.0 * w[:, None] / (w[:, None] ** 2 - z[None] ** 2)
    return np.concatenate([s.real, s[:, len(nu):].imag], axis=1)


def waves(times, x) -> np.ndarray:
    """``Re, Im exp(i t x)`` in turn, ``(n_x, 2 n_t)``."""
    e = np.exp(1.0j * np.asarray(times)[None] * np.asarray(x)[:, None])
    return np.stack([e.real, e.imag], axis=2).reshape(len(x), -1)


def two_sided_fit(basis, samples, target, size) -> np.ndarray:
    """``c[k, l]`` with ``target[x, w] = sum basis[x, l] c[k, l] samples[w, k]`` in units of ``size[x, w]``."""
    from runtime.blas_env import blas_thread_pool
    with blas_thread_pool(cap=_THREADS):                            # a GPU rank starts with one
        return _two_sided_fit(basis, samples, target, size)


def _two_sided_fit(basis, samples, target, size) -> np.ndarray:
    def reduced(a, weight):
        scale = np.abs(a * weight[:, None]).max(axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        u, s, vt = np.linalg.svd(a * weight[:, None] / scale, full_matrices=False)
        keep = s > 1.0e-10 * s[0]
        return u[:, keep] / weight[:, None], s[keep], vt[keep] / scale
    row = 1.0 / size.min(axis=1)
    u, su, vu = reduced(basis, row / row.max())
    v, sv, vv = reduced(samples, np.ones(len(samples)))
    r2 = 1.0 / size**2
    n_u, n_v = len(su), len(sv)
    inner = np.einsum("wj,xw,wn->xjn", v, r2, v, optimize=True)
    normal = np.einsum("xi,xm,xjn->ijmn", u, u, inner, optimize=True).reshape(n_u * n_v, -1)
    right = np.einsum("xi,xw,wj->ij", u, r2 * target, v, optimize=True).ravel()
    # Weights so large that they amplify errors of the samples are worth less than the fit.
    damping = (_NOISE**2 * np.trace(normal) / (n_u * n_v)
               * (1.0 / (su[:, None] * sv[None])).ravel() ** 2)
    found = np.linalg.solve(normal + np.diag(damping), right).reshape(n_u, n_v)
    return (vu.T @ (found / (su[:, None] * sv[None])) @ vv).T


def _tolerance(d, eta):
    """Allowed error of ``1/(d + i eta)``: a tenth as much of it away from the pole as next to it."""
    r2 = d * d + eta * eta
    return (0.1 + 0.9 * eta * eta / r2) / np.sqrt(r2)


def _distances(low, high, eta) -> np.ndarray:
    """Values between two bounds: dense where a denominator can be small."""
    start = min(max(low, 0.0) + 6.0 * eta, high)
    fine = np.arange(low, start, eta / _STEPS)
    first = max(start, 1.0e-3 * high)
    return np.concatenate([fine, first * (high / first) ** np.linspace(0.0, 1.0, 70)])


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def _box_times(low: float, high: float, eta: float) -> np.ndarray:
    """LorraX's times for ``1/(d + i eta)``, ``low <= d <= high``; those of ``1/d`` far from a pole."""
    from minimax import analytic_box_rule, noncrossing_levelled
    if low >= 2.0 * eta:
        found = noncrossing_levelled(high / low, 0.1 * _DEFINITE_ERROR)
        return 1.0j * np.asarray(found[0] if isinstance(found, tuple) else found.tau) / low
    eps = _CROSSING_ERROR if low <= 0.0 else _DEFINITE_ERROR
    rule = analytic_box_rule((low, high, eta, eta), eps)
    if not rule.sup_error <= eps:
        raise ValueError(
            f"GATE sigma_deep_times: got: a time rule with error {rule.sup_error:.1e} for denominators "
            f"between {low:.3f} and {high:.3f} Ry; want: {eps:.0e}; why: states deep inside the bands "
            "cross the poles of W; fix: a larger sigma_regularization_ev, or leave them out.")
    times = np.asarray(rule.times)
    return times[np.argsort(np.abs(times))]


def shared_deep_line(rule, **options) -> DeepLine:
    """:func:`make_deep_line` of the first rank, for all: round-off may change the number of times."""
    from common.collectives import broadcast_from_process, process_rank_world
    (rank, world), result = process_rank_world(), None
    if rank == 0:
        try:
            result = make_deep_line(rule, **options)
        except Exception as error:                                  # noqa: BLE001
            if world == 1:
                raise
            result = f"{type(error).__name__}: {error}"             # the other ranks wait for news
    if world == 1:
        return result
    data = np.frombuffer(pickle.dumps(result), np.uint8)
    size = int(broadcast_from_process(np.array([len(data)], np.int32))[0])
    data = broadcast_from_process(data if rank == 0 else np.zeros(size, np.uint8))
    result = pickle.loads(np.ascontiguousarray(data).tobytes())
    if isinstance(result, str):
        raise ValueError(result)
    return result


def make_deep_line(rule, *, depth: tuple, lowest: float, far: tuple, edge: float,
                   eta: float) -> DeepLine:
    """The rule for external electrons and holes up to ``depth`` (Ry, a number each) inside the bands.

    ``lowest``: the lowest excitation of the screening, also the gap; ``far``: how far internal electrons
    and holes lie from their band edge; ``edge``: distance of the omitted bands from external states.
    """
    points = axis_points(depth=max(depth), lowest=lowest, eta=eta)
    w_max, windows, blocks, pairs, error = 20.0 * edge, [], [], [], 0.0
    for electrons, own, other, top in ((True, *depth, far[0]), (False, *depth[::-1], far[1])):
        cuts = [0.0, top]
        deep = own > REACH * lowest
        if deep and own + _MARGIN < top:
            cuts.insert(1, own + _MARGIN)
        for near_edge, far_edge in zip(cuts, cuts[1:]):
            # X = distance of the internal state plus where the external one stands.
            x = _distances(near_edge - own, far_edge + lowest + other, eta)
            low, close = x[0] + lowest, deep and near_edge == 0.0
            w = lowest * (w_max / lowest) ** np.linspace(0.0, 1.0, 90)
            if close:                                               # dense up to the last crossing
                w = np.unique(np.concatenate([
                    _distances(lowest, w_max, eta), np.arange(lowest, own + 8.0 * eta, eta / _STEPS)]))
            high = x[-1] + (w_max if low > 0.0 else own + 4.0 * eta)
            window = Window(electrons, near_edge, far_edge, _box_times(low, high, eta))
            # Far from a pole the imaginary frequencies are enough, and all that is well posed.
            use = points if close else points[:0]
            d, basis, s = x[:, None] + w[None], waves(window.times, x), sampled(w, rule.nu, use)
            target, size = d / (d * d + eta * eta), _tolerance(d, eta)
            c = two_sided_fit(basis, s, target, size)
            error = max(error, float((np.abs(basis @ c.T @ s.T - target)
                                      * np.sqrt(d * d + eta * eta)).max()))
            windows.append(window)
            none = np.zeros((2 * (len(points) - len(use)), basis.shape[1]))
            blocks.append(np.concatenate([c, none]))
            pairs.append(np.concatenate([
                _pair_weights(rule, use, x, w, basis, edge, eta) if electrons else
                np.zeros((2 * len(rule.nu) + 2 * len(use), basis.shape[1])), none]))
    c, p = np.concatenate(blocks, axis=1), np.concatenate(pairs, axis=1)
    n, n_z, scale = len(rule.nu), len(points), 0.5 / rule.weight[:, None]
    chi_times, chi = response_weights(points, lowest, lowest + far[0] + far[1])
    near = tuple(
        (float(0.5 * np.angle(1.0 / (lowest**2 - z**2))),
         *(tuple(map(float, r)) for r in (chi[j].real, chi[j].imag)),
         *(tuple(map(float, r)) for r in (c[n + j], c[n + n_z + j])),
         *(tuple(map(float, 0.5 * r)) + (0.0,) * N_POWERS
           for r in (p[2 * n + j], p[2 * n + n_z + j])))
        for j, z in enumerate(points))
    return DeepLine(tuple(windows), c[:n], scale * p[:n], scale * p[n:2 * n], points, chi_times,
                    near, error, lowest)


def _pair_weights(rule, points, x, w, basis, edge: float, eta: float) -> np.ndarray:
    """The same for ``1/[(X + w)(y + w)]``, the product with a trial function of an omitted band.

    Its parts even and odd in ``nu`` are sampled apart, those next to the real axis at ``1/y``.
    """
    y, w = (a.ravel() for a in np.meshgrid(edge * 12.0 ** np.linspace(0.0, 1.0, 5), w[::3],
                                           indexing="ij"))
    n, s = len(rule.nu), sampled(w, rule.nu, points)
    middle = s[:, :n] / (y[:, None] ** 2 + rule.nu[None] ** 2)
    samples = np.concatenate([middle * y[:, None], -middle * rule.nu[None], s[:, n:] / y[:, None]],
                             axis=1)
    d = x[:, None] + w[None]
    return two_sided_fit(basis, samples, d / (d * d + eta * eta) / (y + w)[None],
                         _tolerance(d, eta) / (y + w)[None])


def response_weights(points, lowest: float, highest: float) -> tuple:
    """``(times, weights)``: ``x/(x^2 - z_j^2)`` as a sum over cosine and sine of LorraX's shared times.

    ``weights[j]`` is complex; its real part gives the real part.  The rule is
    ``1/(x - z) = sum_l f_l exp(-(x - r) t_l)`` and ``1/(x + z)`` the same with ``t_l^*``.
    """
    from minimax import response_group_rules
    if not len(points):
        return np.zeros(0, complex), np.zeros((0, 0), complex)
    times, blocks = [], []
    for group in response_group_rules(lowest, highest, points, rel_tol=_RESPONSE_ERROR,
                                      capacity=_RESPONSE_TIMES):
        t = np.asarray(group["t"])[:group["count"]]
        forward, reverse = (np.asarray(group["value"])[:, side, :len(t)]
                            * np.exp(group["reference_ry"] * a)
                            for side, a in ((0, t), (1, np.conj(t))))
        block = np.zeros((len(points), len(t), 2), complex)
        block[np.asarray(group["members"])] = np.stack(
            [0.5 * (forward + reverse), 0.5j * (forward - reverse)], axis=2)
        times.append(1.0j * t)
        blocks.append(block.reshape(len(points), -1))
    return np.concatenate(times), np.concatenate(blocks, axis=1)


# ---------------------------------------------------------------------------
# Sums over states
# ---------------------------------------------------------------------------

def _leg(t: complex, sign: float, x):
    """``exp(+- i t x)`` and its derivative."""
    value = np.exp(sign * 1.0j * t * x)
    return value, sign * 1.0j * t * value


def _decays(t: complex) -> bool:
    """A time on the imaginary axis: no sine, and a term that is its own conjugate."""
    return t.real == 0.0


def deep_terms(states, line: DeepLine, gap: float):
    """The internal states of every window, as :func:`gw.sigma_density.line_terms`.

    ``exp(i t X)`` with ``X = E_a - E`` for an electron, which counts negative, and ``E - E_i`` for a hole.
    """
    e, empty, channel = states.bands.energy - states.top_ry, empty_bands(states), 0
    for window in line.windows:
        inside, distance = _members(window, e, empty, gap)
        for t in window.times:
            g, dg = _leg(t, 1.0, distance)
            if window.electrons:
                yield Term(channel, lambda x, t=t: _leg(t, -1.0, x - gap)[0],
                           lambda x, t=t: _leg(t, -1.0, x - gap)[1],
                           states_weight(states.bands, -inside * g),
                           states_weight(states.bands, -inside * dg), wave=PACKED, real=_decays(t))
            else:                                                   # distance = -E_i
                yield Term(channel, lambda x, t=t: _leg(t, 1.0, x)[0],
                           lambda x, t=t: _leg(t, 1.0, x)[1],
                           states_weight(states.bands, inside * g),
                           states_weight(states.bands, -inside * dg), wave=PACKED, real=_decays(t))
            channel += 1


def deep_coupling_terms(states, line: DeepLine, gap: float):
    """Internal electrons once more, for their coupling to omitted bands, then the powers."""
    e, empty, channel = states.bands.energy - states.top_ry, empty_bands(states), 0
    for window in line.windows:
        inside, distance = _members(window, e, empty, gap)
        for t in window.times:
            if window.electrons:
                g, dg = _leg(t, 1.0, distance)
                yield Term(channel, lambda x, t=t: _leg(t, -1.0, x - gap)[0], None,
                           states_weight(states.bands, inside * g),
                           states_weight(states.bands, inside * dg), wave=PAIR, real=_decays(t))
            channel += 2
    yield from power_terms(states, line.n_channels)


def _members(window: Window, energy, empty, gap: float) -> tuple:
    """Which bands are in a window (0 or 1), and their distance from the edge (0 for the others)."""
    kind = empty > 0.0 if window.electrons else empty == 0.0
    distance = np.maximum(energy - gap if window.electrons else -energy, 0.0)
    last = np.inf if window.near > 0.0 or window.far >= distance[kind].max() else window.far
    inside = kind & (distance >= window.near) & (distance < last)
    return inside * 1.0, np.where(inside, distance, 0.0)
