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

So the derivative needs, per q, one matrix per exponential and one per power 0 .. 3 for the
stored bands, and the ``s_kappa`` for the closure.  The space of the stored bands counts as fixed;
what that leaves out is a few tenths of a per cent of the force (docs/theory/rpa-forces.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from solvers.moment_tail import DenseOps, dynamic_vectors, ritz_vectors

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

    @property
    def key(self) -> tuple:
        """Hashable, for compiled stages."""
        return tuple((float(v), float(w), tuple(map(float, e)), tuple(map(float, o)))
                     for v, w, e, o in zip(self.nu, self.weight, self.even, self.odd))


def frequency_rule(n: int, scale: float = 1.4) -> tuple:
    """``(nu, weight / 2 pi)``: Gauss-Legendre points mapped to ``nu = scale (1+t)/(1-t)``."""
    t, w = np.polynomial.legendre.leggauss(int(n))
    return scale * (1 + t) / (1 - t), w * scale / (1 - t) ** 2 / np.pi


def make_rule(lowest: float, highest: float, *, n_nu: int, tol: float = 1.0e-3) -> Rule:
    """The rule for transitions between ``lowest`` and ``highest`` (Ry).

    The times are the minimax times of ``1/x``, their number the first that meets ``tol``; the
    weights are fitted for every frequency.
    """
    from minimax.levelled import noncrossing_levelled
    nu, weight = frequency_rule(n_nu)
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
            best = Rule(nu, weight, tau, *weights, error)
        if best.error <= tol:
            break
    return best


def energy_stage(ops: DenseOps, operands, *, g_s: float, edge: float, rule: tuple,
                 tail: bool) -> dict:
    """``operands`` = closure moments (4, if ``tail``), stored powers (4), stored exponentials, ``h``.

    The stored ones are ``(1/N_k) sum f_i w(E_a - E_i) rho rho^+`` between centroids, energies in Ry,
    the powers over all stored bands, the exponentials over the empty ones.  Returns

    * ``energy``: its diagonal sums to ``int dnu/2pi {ln det - Tr}``;
    * ``pull[kappa]``: ``dE = sum Tr[pull_kappa dM_kappa]`` for the closure moments (Ry);
    * ``stored[c]``: ``h X_c`` with ``dE = sum Tr[X_c d(h^+ Y_c h)]``, ``Y_c`` the stored exponentials
      and then the powers (None where the energy does not depend on one).

    No weight of q is included.
    """
    h = operands[-1]
    first_stored = 4 if tail else 0
    closure = operands[:first_stored]
    stored = operands[first_stored:first_stored + N_POWERS]
    exponentials = operands[first_stored + N_POWERS:-1]
    operands.clear()
    n_tau, factor = len(exponentials), 2.0 * g_s / edge

    def framed(x):
        return ops.herm(ops.mm(ops.mm(h, x, ta="C"), h))
    basis = [framed(x) for x in exponentials] + [None, framed(stored[1]), None, framed(stored[3])]
    del exponentials
    if tail:
        moments, regular, k0 = omitted_moments(ops, closure, stored, h, edge, factor=factor)
        a0 = ops.lin((1.0 / factor, k0), (sum(c / x for x, c in _REGULAR), regular))
        r0, r1 = ritz_vectors(ops, moments, 0.0)

    def add(total, x, *terms):
        """``total += x * terms`` where ``x`` is not zero."""
        terms = [(x * c, a) for c, a in terms if x * c != 0.0]
        if not terms:
            return total
        return ops.lin(*terms) if total is None else ops.lin((1.0, total), *terms)
    energy, n_c = None, n_tau + N_POWERS
    main = [None] * n_c
    pull = [None] * 4
    for nu, w, even, odd in rule:
        n = nu / edge
        terms = [(2.0 * g_s * c, b) for c, b in zip(even, basis) if b is not None]
        if tail:
            a, b = dynamic_vectors(ops, moments, a0, n)             # even in nu
            value = ops.herm(ops.mm(moments[1], b, c=ops.mm(moments[0], a)))
            terms += [(factor, value),
                      (-factor * sum(c * x / (x * x + n * n) for x, c in _REGULAR), regular)]
        k = ops.lin(*terms)
        low, low_inv = ops.cholesky(ops.lin((1.0, k), one=1.0))
        logs = 2.0 * jnp.log(jnp.where(low.real > 0.0, low.real, 1.0))
        energy = add(energy, w, (1.0, logs - k))
        # The cotangent of ``K`` in units of the resolvent 1 / (x / edge +- i n), one sign each.
        s = ops.lin((1.0, ops.mm(low_inv, low_inv, ta="C")), one=-1.0)
        del low, low_inv, k
        size = 0.5 * w * factor                                     # W = size * s, negative
        for c in range(n_c):
            main[c] = add(main[c], 2.0 * edge * size * even[c], (1.0, s))
        if not tail:
            continue
        # Odd in nu.
        ai = ops.mm(r0, a, c=ops.lin((1.0, b)))
        ai, bi = ops.lin((-n, ai)), ops.mm(r1, a, alpha=-n)
        aw, aiw, bw, biw = (ops.mm(t, s, alpha=size) for t in (a, ai, b, bi))
        aa = ops.mm(aiw, ai, tb="C", alpha=-1.0, c=ops.mm(aw, a, tb="C"))
        ba = ops.mm(biw, ai, tb="C", alpha=-1.0, c=ops.mm(bw, a, tb="C"))
        bb = ops.mm(biw, bi, tb="C", alpha=-1.0, c=ops.mm(bw, b, tb="C"))
        # x_i w y_r^+ + x_r w y_i^+ for (a, a), (b, a), (b, b); of the first and last twice the
        # Hermitian part of one term.
        aa_i = ops.herm(ops.mm(aiw, a, tb="C"))
        ba_i = ops.mm(bw, ai, tb="C", c=ops.mm(biw, a, tb="C"))
        bb_i = ops.herm(ops.mm(biw, b, tb="C"))
        parts = (((4.0, ops.herm(aw)), (4.0 * n, aa_i)),
                 ((4.0, ops.herm(bw)), (-2.0, aa), (4.0 * n, ops.herm(ba_i))),
                 ((-4.0, ops.herm(ba)), (4.0 * n, bb_i)),
                 ((-2.0, bb),))
        for kappa, terms in enumerate(parts):
            pull[kappa] = add(pull[kappa], edge**-kappa, *terms)
    if tail:
        for kappa in range(4):
            main[n_tau + kappa] = add(main[n_tau + kappa], -1.0, (1.0, pull[kappa]))

    return dict(energy=energy, pull=pull if tail else [],
                stored=[None if x is None else ops.mm(h, x) for x in main])
