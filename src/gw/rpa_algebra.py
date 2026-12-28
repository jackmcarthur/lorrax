"""RPA correlation energy per q and the matrices its derivative is made of.

With ``K(i nu)`` the response between Coulomb-orthonormal fields ``F_mu`` (positive),

    E_c = (1/N_q) sum_q int_0^inf dnu/2pi  { ln det[1 + K_q(i nu)] - Tr K_q(i nu) },
    dE_c = -(1/N_q) sum_q int dnu/2pi  Tr[S_q dK_q],        S = 1 - (1 + K)^-1 .

``K`` is the sum over the stored bands, ``2 g_s x / (x^2 + nu^2)`` per transition ``x``, plus the
tail of the omitted ones from four closure moments (:mod:`solvers.moment_tail`).

**Stored part.**  :class:`Rule` writes ``x / (x^2 + nu^2)`` as a few decaying exponentials and the
powers ``x`` and ``x^3``.  Odd powers may count the occupied bands among the final states: pairs
of occupied states cancel.  So everything is built from ``sum_ia w(E_a - E_i) rho rho^+`` with
``w = exp(-x tau_j)`` and ``x^0 .. x^3``.

**Tail.**  At fixed trial vectors ``t_0, t_1`` its value is a stationary functional of the moments,
so its derivative is ``sum_kappa Tr[s_kappa dM_kappa]`` with four matrices ``s_kappa``.

**Stored bands and tail together.**  Differentiating the propagator, not the bands, leaves one more
coupling: a stored empty band ``a`` and the omitted part of ``F psi`` and of ``(H - E) F psi``.  Its
weights are functions of ``E_a - E`` and take the same exponentials and powers.  No response of a
stored band is needed, and no smooth border (docs/theory/rpa-forces.md).

So the derivative needs, per q, three families of matrices ``X``, one member per exponential and one
per power 0 .. 3 in each:

    main:    pairs of stored bands;
    first:   stored empty band  x  omitted part of  F psi;
    second:  stored empty band  x  omitted part of  (H - E) F psi ;

and the four ``s_kappa`` for the closure.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from solvers.moment_tail import DenseOps, dynamic_sum, dynamic_vectors, ritz_vectors

from .band_tail_algebra import _REGULAR, omitted_moments

N_POWERS = 4


@dataclass(frozen=True)
class Rule:
    """Imaginary frequencies and the exponentials that serve them; energies in Ry.

    ``x / (x^2 + nu_n^2) = sum_j even[n, j] exp(-x tau_j) + sum_p even[n, n_tau + p] x^p``, p odd;
    ``nu_n / (x^2 + nu_n^2)`` the same with ``odd`` and p even.
    """

    nu: np.ndarray                      # (n_nu,)
    weight: np.ndarray                  # (n_nu,), with the 1/(2 pi)
    tau: np.ndarray                     # (n_tau,)
    even: np.ndarray                    # (n_nu, n_tau + 4)
    odd: np.ndarray
    error: float                        # largest error, relative to the maximum over x
    frequency_error: float              # that of the frequency integral for two transitions

    @property
    def key(self) -> tuple:
        """Hashable, for compiled stages."""
        return tuple((float(v), float(w), tuple(map(float, e)), tuple(map(float, o)))
                     for v, w, e, o in zip(self.nu, self.weight, self.even, self.odd))


#: Transitions (Ry) the frequencies are made for, from the gap up to here.
_HIGHEST_TRANSITION = 60.0


def frequency_rule(n: int, lowest: float) -> tuple:
    """``(nu, weight / 2 pi, error)``: Gauss-Legendre points mapped to ``nu = c (1+t)/(1-t)``.

    ``c = sqrt(lowest highest)`` gives the smallest error of ``int dnu/2pi 4ab / [(a^2+nu^2)(b^2+nu^2)]
    = 1/(a+b)``, two transitions between those energies.  That largest relative error is returned.
    """
    t, w = np.polynomial.legendre.leggauss(int(n))
    c = np.sqrt(lowest * _HIGHEST_TRANSITION)
    nu, weight = c * (1 + t) / (1 - t), w * c / (1 - t) ** 2 / np.pi
    a = lowest * (_HIGHEST_TRANSITION / lowest) ** np.linspace(0.0, 1.0, 60)
    line = 2.0 * a[:, None] / (a[:, None] ** 2 + nu[None] ** 2)
    value = (line * weight) @ line.T * (a[:, None] + a[None])
    return nu, weight, float(np.abs(value - 1.0).max())


def make_rule(lowest: float, highest: float, *, n_nu: int, tol: float = 1.0e-3) -> Rule:
    """The rule for transitions between ``lowest`` and ``highest`` (Ry).

    The times are the minimax times of ``1/x``, their number the first that meets ``tol``; the
    weights are fitted for every frequency.
    """
    from minimax import noncrossing_levelled
    nu, weight, frequency_error = frequency_rule(n_nu, float(lowest))
    ratio = max(float(highest) / float(lowest), 1.5)
    x = lowest * ratio ** (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 600)))
    best = None
    for eps in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
        found = noncrossing_levelled(ratio, eps)
        tau = np.asarray(found[0] if isinstance(found, tuple) else found.tau) / lowest
        weights, error = [], 0.0
        for top, powers in ((x[:, None], (1, 3)), (nu[None], (0, 2))):
            basis = np.concatenate([np.exp(-x[:, None] * tau[None]),
                                    np.stack([(x / highest) ** p for p in powers], 1)], axis=1)
            target = top / (x[:, None] ** 2 + nu[None] ** 2)
            c = np.linalg.lstsq(basis, target, rcond=1e-13)[0].T
            error = max(error, float((np.abs(c @ basis.T - target.T).max(1)
                                      / target.max(0)).max()))
            full = np.zeros((len(nu), len(tau) + N_POWERS))
            full[:, :len(tau)] = c[:, :len(tau)]
            for i, p in enumerate(powers):
                full[:, len(tau) + p] = c[:, len(tau) + i] / highest**p
            weights.append(full)
        if best is None or error < best.error:
            best = Rule(nu, weight, tau, *weights, error, frequency_error)
        if best.error <= tol:
            break
    return best


def add(ops: DenseOps, total, x: float, *terms):
    """``total + x * terms``; terms with weight zero are skipped, ``None`` is an empty total."""
    terms = [(x * c, a) for c, a in terms if x * c != 0.0]
    if not terms:
        return total
    return ops.lin(*terms) if total is None else ops.lin((1.0, total), *terms)


#: So many matrices wait in a compiled stage before they are combined.
_AT_ONCE = 8


class Family:
    """``sum_p w_p[c] a_p`` for a number of channels ``c``, of matrices ``a_p`` that come one by one."""

    def __init__(self, ops: DenseOps, n: int):
        self.ops, self.out, self.weights, self.waiting = ops, [None] * n, [], []

    def add(self, weights, a, x: float = 1.0) -> None:
        if not any(weights):
            return
        if self.ops.mix is None:
            for c, weight in enumerate(weights):
                self.out[c] = add(self.ops, self.out[c], x * weight, (1.0, a))
            return
        self.weights.append(x * np.asarray(weights, float))
        self.waiting.append(a)
        if len(self.waiting) == _AT_ONCE:
            self._combine()

    def add_to(self, c: int, x: float, *terms) -> None:
        self.out[c] = add(self.ops, self.out[c], x, *terms)

    def _combine(self) -> None:
        if self.waiting:
            for c, a in enumerate(self.ops.mix(np.stack(self.weights, axis=1), self.waiting)):
                if a is not None:
                    self.out[c] = add(self.ops, self.out[c], 1.0, (1.0, a))
        self.weights, self.waiting = [], []

    def channels(self) -> list:
        """The sums; None where nothing came."""
        self._combine()
        return self.out


class Later:
    """A list whose elements are made when they are asked for, and not kept."""

    def __init__(self, n: int, make):
        self.n, self.make = n, make

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        return (self.make(i) for i in range(self.n))


def on_demand(ops: DenseOps, n: int, make):
    """A :class:`Later`; the results of a compiled stage are all there at its end anyway."""
    return Later(n, make) if ops.mix is None else [make(i) for i in range(n)]


def waves_of(ops: DenseOps, weights, arrays):
    """``C + iS`` per complex time, ``C`` and ``S`` the sums of ``arrays`` over two columns of ``weights``.

    ``weights[p][c]``: matrix ``p``, channel ``c``.  Both are Hermitian, so both can be read off.
    """
    weights = np.asarray(weights, float).T

    def one(m):
        c, s = (None if not np.any(row) else
                ops.lin(*((float(x), a) for x, a in zip(row, arrays) if x != 0.0))
                for row in weights[2 * m:2 * m + 2])
        if c is None and s is None:
            return None
        return (0.0 if c is None else c) + (0.0 if s is None else 1.0j * s)
    if ops.mix is None:
        return Later(len(weights) // 2, one)
    mixed = ops.mix(weights, arrays)
    return [None if c is None and s is None else (0.0 if c is None else c)
            + (0.0 if s is None else 1.0j * s) for c, s in zip(mixed[::2], mixed[1::2])]


class Tail:
    """Resolvent sums of the omitted bands on the imaginary axis, from four moments.

    ``trial`` are regularized moments (:func:`gw.band_tail_algebra.omitted_moments`), energies over
    ``unit``.  Their Ritz vectors at ``z = +- i nu`` split into a part even in ``nu``, ``(a, b)``, and an
    odd one, ``(a_i, b_i)``.  At fixed vectors the value is a stationary functional of the moments.
    """

    def __init__(self, ops: DenseOps, trial, unit: float):
        from solvers.moment_tail import shifted_sum
        self.ops, self.trial, self.unit = ops, trial, float(unit)
        self.static = shifted_sum(ops, trial)
        self.r0, self.r1 = ritz_vectors(ops, trial, 0.0)

    def vectors(self, nu: float) -> tuple:
        ops, n = self.ops, nu / self.unit
        a, b = dynamic_vectors(ops, self.trial, self.static, n)
        ai = ops.mm(self.r0, a, c=ops.lin((1.0, b)))
        return a, b, ops.lin((-n, ai)), ops.mm(self.r1, a, alpha=-n)

    def own_value(self, vectors):
        """``int dmu x / (x^2 + nu^2)`` of the trial moments themselves, in units of ``1 / unit``."""
        ops, (a, b, _, _) = self.ops, vectors
        return ops.herm(ops.mm(self.trial[1], b, c=ops.mm(self.trial[0], a)))

    def value(self, m, vectors, nu: float):
        """The same for other moments ``m`` (over powers of ``unit``), with these vectors."""
        ops, n, (a, b, ai, bi) = self.ops, nu / self.unit, vectors

        def form(x, k, y):
            return ops.mm(x, ops.mm(k, y), ta="C")
        linear = ops.mm(m[1], b, c=ops.mm(m[0], a))
        cross = ops.lin((1.0, form(a, m[2], b)), (-1.0, form(ai, m[2], bi)))
        turned = ops.lin((1.0, form(a, m[0], ai)), (1.0, form(a, m[1], bi)), (1.0, form(ai, m[1], b)),
                         (1.0, form(b, m[2], bi)))
        return ops.lin(
            (2.0, ops.herm(linear)), (-2.0, ops.herm(cross)), (2.0 * n, ops.herm(turned)),
            (-1.0, form(a, m[1], a)), (1.0, form(ai, m[1], ai)),
            (-1.0, form(b, m[3], b)), (1.0, form(bi, m[3], bi)))

    def pull(self, w, vectors, nu: float, weights: tuple, pull, families=None) -> None:
        """Add the cotangents of one frequency.

        ``w`` is the Hermitian cotangent of ``1/(X + z)`` for each of ``z = +- i nu`` (Ry).  ``pull``
        collects the four matrices of the moments.  ``families`` = ``(first, second)`` the coupling
        to stored bands; ``weights`` ``(e, o)`` represent ``X/(X^2 + nu^2)`` and ``nu/(X^2 + nu^2)`` by the
        exponentials and powers those lists stand for.
        """
        ops, unit, n, (a, b, ai, bi) = self.ops, self.unit, nu / self.unit, vectors
        aw, aiw, bw, biw = (ops.mm(t, w, alpha=1.0 / unit) for t in (a, ai, b, bi))
        aa = ops.mm(aiw, ai, tb="C", alpha=-1.0, c=ops.mm(aw, a, tb="C"))
        ba = ops.mm(biw, ai, tb="C", alpha=-1.0, c=ops.mm(bw, a, tb="C"))
        bb = ops.mm(biw, bi, tb="C", alpha=-1.0, c=ops.mm(bw, b, tb="C"))
        # x_i w y^+ + x w y_i^+ for (a, a), (b, a), (b, b); of the first and last twice the
        # Hermitian part of one term.
        aa_i = ops.herm(ops.mm(aiw, a, tb="C"))
        ba_i = ops.mm(bw, ai, tb="C", c=ops.mm(biw, a, tb="C"))
        bb_i = ops.herm(ops.mm(biw, b, tb="C"))
        for kappa, terms in enumerate((
                ((4.0, ops.herm(aw)), (4.0 * n, aa_i)),
                ((4.0, ops.herm(bw)), (-2.0, aa), (4.0 * n, ops.herm(ba_i))),
                ((-4.0, ops.herm(ba)), (4.0 * n, bb_i)),
                ((-2.0, bb),))):
            pull[kappa] = add(ops, pull[kappa], unit**-kappa, *terms)
        if families is None:
            return
        (first, second), (even, odd) = families, weights
        for weight, x, y in ((even, aw, bw), (odd, aiw, biw)):
            first.add(weight, x, -2.0)
            second.add(weight, y, -2.0 / unit)
        p = len(even) - N_POWERS
        for c, terms in enumerate((((2.0, aa), (-2.0, bw), (-2.0 * n, ba_i)),
                                   ((4.0, ops.herm(ba)), (-4.0 * n, bb_i)),
                                   ((2.0, bb),))):
            first.add_to(p + c, unit ** -(c + 1), *terms)
        for c, terms in enumerate((((2.0, ba),), ((2.0, bb),))):
            second.add_to(p + c, unit ** -(c + 2), *terms)


    def couple(self, w, vectors, even, families) -> None:
        """The coupling to stored bands alone, of a function that omitted bands themselves lack."""
        if any(even):
            for family, t, x in zip(families, vectors, (-2.0, -2.0 / self.unit)):
                family.add(even, self.ops.mm(t, w, alpha=1.0 / self.unit), x)


class Response:
    """``K(i nu)`` between orthonormal fields, and what its cotangent turns into."""

    def __init__(self, ops: DenseOps, operands, n_tau: int, *, g_s: float, edge: float,
                 tail: bool):
        """``operands`` = closure moments (4, if ``tail``), stored powers (4), stored exponentials;
        ``h`` is the last.  They are consumed."""
        self.ops, self.g_s, self.edge, self.h = ops, g_s, edge, operands[-1]
        closure = [operands.pop(0) for _ in range(4)] if tail else []
        stored = [operands.pop(0) for _ in range(N_POWERS)]
        exponentials = [operands.pop(0) for _ in range(n_tau)]
        self.basis = [self.framed(x) for x in exponentials]
        self.basis += [None, self.framed(stored[1]), None, self.framed(stored[3])]
        self.tail, self.n = None, n_tau + N_POWERS
        self.static, self.near, self.near_weights, self.near_total = None, [], [], None
        self.main, self.first, self.second = (Family(ops, self.n) for _ in range(3))
        self.pull = [None] * 4
        if tail:
            moments, self.regular, _ = omitted_moments(
                ops, closure, stored, self.h, edge, factor=2.0 * g_s / edge)
            self.tail = Tail(ops, moments, edge)

    def framed(self, x):
        ops = self.ops
        return ops.herm(ops.mm(ops.mm(self.h, x, ta="C"), self.h))

    def at(self, nu: float, even) -> tuple:
        """``(K, vectors of the tail)`` at one frequency."""
        terms = [(2.0 * self.g_s * c, b) for c, b in zip(even, self.basis) if b is not None]
        vectors = None
        if self.tail is not None:
            factor, n = 2.0 * self.g_s / self.edge, nu / self.edge
            vectors = self.tail.vectors(nu)
            terms += [(factor, self.tail.own_value(vectors)),
                      (-factor * sum(c * x / (x * x + n * n) for x, c in _REGULAR), self.regular)]
        return self.ops.lin(*terms), vectors

    def add_cotangent(self, k_bar, vectors, nu: float, even, odd, *, coupled: bool) -> None:
        """``dE = Tr[k_bar dK(i nu)]``."""
        self.main.add(even, k_bar, 2.0 * self.g_s)
        if self.tail is not None:
            self.tail.pull(self.ops.lin((self.g_s, k_bar)), vectors, nu, (even, odd), self.pull,
                           (self.first, self.second) if coupled else None)

    def near_axis(self, x_re, x_im) -> tuple:
        """``(Re K, Im K)`` at a point ``z`` next to the real axis from the stored sums there.

        Both parts are Hermitian: ``K(z) = sum_x rho rho^+ 2x/(x^2 - z^2)``.  The omitted bands lie far
        above ``|z|`` and answer as at zero frequency.
        """
        if self.tail is not None and self.static is None:
            self.static = self.at(0.0, (0.0,) * self.n)
        still = () if self.static is None else ((1.0, self.static[0]),)
        return self.ops.lin((2.0 * self.g_s, x_re), *still), self.ops.lin((2.0 * self.g_s, x_im))

    def add_near_axis(self, re_bar, im_bar, weights: tuple) -> None:
        """``dE = Tr[re_bar dRe K] + Tr[im_bar dIm K]``; ``weights`` of the stored sums in both."""
        self.near += [re_bar, im_bar]
        self.near_weights += [2.0 * self.g_s * np.asarray(row) for row in weights]
        if self.tail is not None:
            self.near_total = add(self.ops, self.near_total, self.g_s, (1.0, re_bar))

    def result(self) -> dict:
        """``pull`` for the closure moments (Ry), and the families as ``h X^+`` per channel.

        ``waves``: the one matrix ``X_C + i X_S`` for cosine and sine at each complex time.  Their
        ``first`` is ``near[0] X`` and their ``second`` ``near[1] X``: next to the real axis the vectors of
        the tail are the same at all points.
        """
        ops, p, out = self.ops, self.n - N_POWERS, {}
        if self.near_total is not None:
            nothing, (a, b, _, _) = (0.0,) * self.n, self.static[1]
            self.tail.pull(self.near_total, self.static[1], 0.0, (nothing, nothing), self.pull,
                           (self.first, self.second))
            out["near"] = [ops.lin((-1.0 / self.edge, a)), ops.lin((-1.0 / self.edge**2, b))]
        if self.tail is not None:
            for kappa in range(4):
                self.main.add_to(p + kappa, -1.0, (1.0, self.pull[kappa]))
        out.update(pull=self.pull, **{
            name: half(ops, self.h, family.channels()) for name, family in (
                ("main", self.main), ("first", self.first), ("second", self.second))})
        if self.near:
            out["waves"] = waves_of(ops, self.near_weights, self.near)
        return out


def half(ops: DenseOps, h, family) -> list:
    """``h X^+``: conjugated, it turns rows of ``F`` into rows of ``F X h^+``."""
    return [None if x is None else ops.mm(h, x, tb="C") for x in family]


def screened(ops: DenseOps, k) -> tuple:
    """``(l, (1 + K)^-1)`` with ``l l^+ = 1 + K``."""
    low, low_inv = ops.cholesky(ops.lin((1.0, k), one=1.0))
    return low, ops.mm(low_inv, low_inv, ta="C")


def screened_near_axis(ops: DenseOps, k_re, k_im, angle: float) -> tuple:
    """``(1 + K)^-1 = v_re + i v_im`` for ``K = k_re + i k_im``, all Hermitian.

    The numbers ``2x/(x^2 - z^2)`` have phases between 0 and ``2 angle < pi``.  So ``exp(-i angle) (1 + K) = p + i q``
    with ``p`` positive definite, and with ``p = l l^+``, ``t = l^-1 q l^-+`` the inverse is
    ``l^-+ (1 - i t) (1 + t^2)^-1 l^-1``: two Cholesky factors, real where the matrices are.
    """
    c, s = float(np.cos(angle)), float(np.sin(angle))
    p = ops.lin((c, k_re), (s, k_im), one=c)
    q = ops.lin((c, k_im), (-s, k_re), one=-s)
    _, low_inv = ops.cholesky(p)
    t = ops.herm(ops.mm(ops.mm(low_inv, q), low_inv, tb="C"))
    _, square_inv = ops.cholesky(ops.mm(t, t, c=ops.lin((0.0, t), one=1.0)))
    even = ops.mm(square_inv, square_inv, ta="C")
    a = ops.herm(ops.mm(low_inv, ops.mm(even, low_inv), ta="C"))
    b = ops.herm(ops.mm(low_inv, ops.mm(ops.mm(t, even), low_inv), ta="C", alpha=-1.0))
    return ops.lin((c, a), (s, b)), ops.lin((c, b), (-s, a))


def energy_stage(ops: DenseOps, operands, *, g_s: float, edge: float, rule: tuple, n_tau: int,
                 tail: bool, coupled: bool) -> dict:
    """The RPA energy of a group of q.  ``operands`` as in :class:`Response`, then ``h``.

    The stored ones are ``(1/N_k) sum f_i w(E_a - E_i) rho rho^+`` between centroids, energies in Ry,
    the powers over all stored bands, the exponentials over the empty ones.  ``energy``: its diagonal
    sums to ``int dnu/2pi {ln det - Tr}``; the rest is :meth:`Response.result`.  No weight of q.
    """
    response, energy = Response(ops, operands, n_tau, g_s=g_s, edge=edge, tail=tail), None
    for nu, w, even, odd in rule:
        k, vectors = response.at(nu, even)
        low, inverse = screened(ops, k)
        logs = 2.0 * jnp.log(jnp.where(low.real > 0.0, low.real, 1.0))
        energy = add(ops, energy, w, (1.0, logs - k))
        response.add_cotangent(ops.lin((w, inverse), one=-w), vectors, nu, even, odd,
                               coupled=coupled)
    return dict(energy=energy, **response.result())
