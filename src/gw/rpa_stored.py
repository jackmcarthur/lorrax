"""The stored bands' part of a many-body force: one response function per band.

Everything the stored bands contribute is a sum of separable terms

    L = (1/N_k) sum_q sum_k sum_ia  f(E_i) g(E_a)  <a,k+q| F |i,k> X_q <F i,k|a,k+q> ,

one per decaying exponential and, for the subtraction in the closure moments, one per power of
``E_a - E_i`` (:mod:`gw.rpa_algebra`).  For chi0 the inner states ``i`` are the occupied orbitals.  Its
derivative has four parts:

* ``f(E_i) sum_a g(E_a) ...`` acting on ``psi_i``: the right-hand side ``R_i`` of the response of an
  occupied orbital.  One leg of the pair is the varied orbital, whose products were never fitted
  by the interpolation vectors, so this leg is evaluated on the FFT grid;
* the rotation of the stored bands among themselves; the same for the occupied ones;
* occupied bands as final states: the part of ``R`` outside the stored bands;
* the coupling of a stored empty band to the omitted part of ``F psi_i`` and ``(H - E_i) F psi_i``.

They are returned as orbitals: ``dE = sum_n 2 Re <psi_n|dH|chi_n> + sum_i 2 Re <dpsi_i|R_i>``.

A time off the imaginary axis (:mod:`gw.sigma_deep`) makes ``f`` and ``g`` complex.  The sum is then
``Re f g`` with one matrix plus ``Im f g`` with another, taken as the term and its complex conjugate,
half of each (:meth:`Term.parts`).
Cost per term: a few products ``N_mu N_G N_band`` and ``N_mu`` transforms of the k-grid times the FFT
grid; plus ``N_mu^2 N_G`` per matrix ``X``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from common import collectives

from . import band_tail_algebra as algebra
from .rpa_algebra import N_POWERS
from .rpa_rows import (
    Hamiltonian, Orbitals, Sandwich, add_rotation, combine, grid_place, load_orbitals, overlaps,
    read_spheres)


@dataclass
class States:
    """The bands of one ground state as rows, and the fields of every q."""

    spheres: object
    occupied: Orbitals
    bands: Orbitals
    fields: jax.Array                   # (n_q, mu, n_G): the rows F_nu
    run: Sandwich
    hamiltonian: Hamiltonian
    top_ry: float                       # energies in weights count from here
    mesh: object
    frame: object                       # the store of h, V = h h^+

    @property
    def n_k(self) -> int:
        return len(self.spheres.k_crys)


def load_states(preparation) -> States:
    """From a :class:`gw.rpa_energy.Preparation` made with ``keep_fields = True``."""
    prep = preparation
    levels, fields, mesh = prep.levels, prep.potentials, prep.mesh
    spheres = read_spheres(prep.wfn, prep.meta)
    scale = 1.0 / np.sqrt(np.prod(spheres.grid))
    occupied, bands = (load_orbitals(prep.wfn, spheres, levels.band_energy, n, prep.meta, mesh,
                                     scale=scale) for n in (prep.n_occ, levels.n_stored))
    rows = jnp.concatenate([collectives.restore_from_host(f) for f, _ in prep.fields])
    run = Sandwich(spheres, fields.q, np.moveaxis(fields.g, 1, 2), fields.live,
                   grid_place(fields.q, spheres.kgrid), mesh)
    return States(spheres, occupied, bands, rows, run,
                  Hamiltonian(prep.crystal.hamiltonian, spheres, mesh), levels.top_ry, mesh, prep.h)


class Inner:
    """Inner states of a sum, each with its own weight: ``sum_i |psi_i> w_i f(E_i) <psi_i|``."""

    def __init__(self, orbitals: Orbitals, top_ry: float, mesh, weight=None):
        self.orbitals, self.rows = orbitals, orbitals.rows
        self.energy = orbitals.energy - top_ry
        self.weight = np.ones(self.energy.shape) if weight is None else np.asarray(weight, float)
        self.points = collectives.transpose_xy(orbitals.points, mesh)

    def weights(self, f) -> np.ndarray:
        return states_weight(self.orbitals, self.weight * f(self.energy))

    def matrix(self, f):
        """``M`` with ``sum_i psi_i w_i f(E_i) psi_i(r_mu)^* = sum_i conj(M[mu, i]) psi_i``."""
        return self.points * jnp.asarray(np.conj(self.weights(f)))[:, None]


def states_weight(orbitals: Orbitals, values) -> np.ndarray:
    return np.where(orbitals.live, values, 0.0)


#: How the matrices of a complex term are kept: :class:`Term`.
PACKED, PAIR = 1, 2


def product(a, b, mesh, *, adjoint: bool):
    """``a b`` or ``a b^+`` of faces."""
    import distrib_la
    return distrib_la.matmul(a, b, mesh=mesh, transb="C" if adjoint else "N", batched_route="auto")


@dataclass(frozen=True)
class Term:
    """One separable term: matrix ``channel``, ``f(E_i)`` with its derivative, ``g(E_a)`` with its.

    With ``wave`` they are complex: a matrix ``C`` stands with ``Re f g``, a matrix ``S`` with ``Im f g``.
    Where both are Hermitian the host holds ``C + iS`` for them (``PACKED``), else ``h (C -+ iS)^+`` in two
    channels in turn (``PAIR``).
    """

    channel: int
    f: object
    df: object
    g: np.ndarray                       # (n_k, bands)
    dg: np.ndarray
    wave: int = 0
    real: bool = False                  # f and g are real all the same: S is zero
    turned: bool = False                # the complex conjugate of such a term

    def parts(self) -> tuple:
        """Terms whose sum is the real one: ``Re f g C + Im f g S = [f g (C - iS) + (f g)^* (C + iS)] / 2``."""
        if self.real or not self.wave:
            return (self,)

        def conjugate(h):
            return None if h is None else lambda x: np.conj(h(x))
        return (replace(self, g=0.5 * self.g, dg=0.5 * self.dg),
                replace(self, f=conjugate(self.f), df=conjugate(self.df), turned=True,
                        g=0.5 * np.conj(self.g), dg=0.5 * np.conj(self.dg)))

    def half(self, family, frame, mesh):
        """``h X^+`` of this term out of a family on the host, or None; ``frame`` is ``h`` of every q."""
        store = family[self.channel + (self.turned if self.wave == PAIR else 0)]
        if store is None:
            return None
        x = store.materialize_device(consume=False)
        return x if self.wave != PACKED else product(frame, x, mesh, adjoint=self.turned)


def power_terms(states: States, first_channel: int):
    """``(E_a - E_i)^kappa`` over all stored bands, in channels ``first_channel + kappa``."""
    e = states.bands.energy - states.top_ry
    for kappa in range(N_POWERS):
        for m in range(kappa + 1):
            c, p = float(comb(kappa, m)), kappa - m
            yield Term(first_channel + kappa,
                       lambda x, c=c, p=p: c * (-x) ** p,
                       lambda x, c=c, p=p: -p * c * (-x) ** max(p - 1, 0),
                       states_weight(states.bands, e**m),
                       states_weight(states.bands, m * e ** max(m - 1, 0)))


def response_terms(states: States, rule):
    """The terms of chi0: exponentials over the empty bands, then the powers."""
    e, empty = states.bands.energy - states.top_ry, empty_bands(states)
    for j, tau in enumerate(rule.tau):
        g = states_weight(states.bands, empty * np.exp(-np.maximum(e, 0.0) * tau))
        yield Term(j, lambda x, t=tau: np.exp(np.minimum(x, 0.0) * t),
                   lambda x, t=tau: t * np.exp(np.minimum(x, 0.0) * t), g, -tau * g)
    yield from power_terms(states, len(rule.tau))


def wave_terms(states: States, times):
    """``exp(i t (E_a - E_i))`` of the empty bands, one term per complex time ``t``, ``Im t >= 0``."""
    e, empty = states.bands.energy - states.top_ry, empty_bands(states)
    for m, t in enumerate(times):
        g = states_weight(states.bands, empty * np.exp(1.0j * t * np.maximum(e, 0.0)))
        yield Term(m, lambda x, t=t: np.exp(-1.0j * t * np.minimum(x, 0.0)),
                   lambda x, t=t: -1.0j * t * np.exp(-1.0j * t * np.minimum(x, 0.0)),
                   g, 1.0j * t * g, wave=PACKED)


def empty_bands(states: States) -> np.ndarray:
    n_k, n = states.bands.energy.shape
    return np.tile((np.arange(n) >= states.occupied.count) * 1.0, (n_k, 1))


class Contraction:
    """Collects the terms of one or several scalars; :meth:`result` gives the orbitals."""

    def __init__(self, states: States):
        self.states = states

        def zeros(orbitals):
            n = orbitals.rows.shape[1]
            return jnp.zeros_like(orbitals.points, shape=(states.n_k, n, n))
        self.d_bands, self.d_occupied = zeros(states.bands), zeros(states.occupied)
        self.rhs = self.final = 0.0
        self.right = [None, None, None]     # beside (H - e0)^0 of `first`, ^1 and ^0 of `second`
        self.value = 0.0

    def _rows(self, term, families: dict, held: dict) -> dict:
        """The fields one term is contracted with, by family; not those without a matrix.

        ``held`` keeps what every complex term needs on the device.
        """
        s, packed = self.states, term.wave == PACKED
        if packed and not held:
            held["frame"] = s.frame.materialize_device(consume=False)
            held["near"] = [x.materialize_device(consume=False) for x in families.get("near", ())]
        main, out = term.half(families["main"], held.get("frame"), s.mesh), {}
        if main is not None:
            out["main"] = self._fields(main)
        for i, name in enumerate(("first", "second")):
            half = None
            if packed and held["near"] and main is not None:
                # Next to the real axis the coupling to omitted bands is a fixed matrix times this.
                half = product(main, held["near"][i], s.mesh, adjoint=True)
            elif name in families:
                main, half = None, term.half(families[name], held.get("frame"), s.mesh)
            if half is not None:
                out[name] = self._fields(half)
        return out

    def _fields(self, half):
        return combine(half, self.states.fields, self.states.mesh, conj=True)

    def _parts(self, term, families: dict, respond: bool) -> tuple:
        """Mixing of the stored bands takes the Hermitian part of a sum by itself; the rest does not."""
        alone = not (respond or "first" in families or "second" in families
                     or np.any(term.g[:, :self.states.occupied.count]))
        return (term,) if alone else term.parts()

    def add(self, families: dict, terms, inner, *, respond: bool) -> None:
        """``respond``: the inner states are the occupied orbitals and follow the Hamiltonian."""
        s, mesh, at, rows, held = self.states, self.states.mesh, None, None, {}
        to_bands = collectives.transpose_xy(s.bands.points, mesh)
        empty, n_occ = empty_bands(s), s.occupied.rows.shape[1]
        for term in (part for t in terms for part in self._parts(t, families, respond)):
            if at != (term.channel, term.turned):
                rows = None                                         # frees the last ones first
                at, rows = (term.channel, term.turned), self._rows(term, families, held)
            if not rows:
                continue
            v = combine(inner.matrix(term.f), inner.rows, mesh, conj=True)
            if "main" in rows:
                if respond:
                    outer = combine(to_bands * jnp.asarray(term.g)[:, None], s.bands.rows, mesh,
                                    conj=True)
                    t, y = s.run(rows["main"], v, outer)
                    self._rotate_occupied(term, inner, y)
                    del outer, y
                else:
                    t = s.run.inner(rows["main"], v)
                self._rotate_bands(term, t)
                if np.any(term.g[:, :s.occupied.count]):
                    weight = states_weight(s.occupied, term.g[:, :n_occ]) / s.n_k
                    self.final = self.final + combine(s.occupied.points, t, mesh) * jnp.asarray(
                        weight)[..., None]
                del t
            g = jnp.asarray(empty * term.g / s.n_k)[..., None]
            if "first" in rows:
                self._couple(0, s.run.inner(rows["first"], v), g)
            if "second" in rows:
                self._couple(1, s.run.inner(rows["second"], v), g)
                v = combine(inner.matrix(lambda x, f=term.f: x * f(x)), inner.rows, mesh, conj=True)
                self._couple(2, s.run.inner(rows["second"], v), g)

    def _couple(self, slot: int, t, g) -> None:
        x = combine(self.states.bands.points, t, self.states.mesh) * g
        self.right[slot] = x if self.right[slot] is None else self.right[slot] + x

    def _rotate_bands(self, term, t) -> None:
        s = self.states
        o = overlaps(s.bands.rows, combine(s.bands.points, t, s.mesh), s.mesh)
        self.d_bands = add_rotation(self.d_bands, o, s.bands.energy, term.g, term.dg, s.mesh)
        value = (algebra.diagonal(o, s.mesh) * term.g if not term.wave else
                 algebra.diagonal(o * jnp.asarray(term.g)[:, None], s.mesh))
        self.value += float(value.sum()) / s.n_k

    def _rotate_occupied(self, term, inner, y) -> None:
        s = self.states
        q = combine(s.occupied.points, y, s.mesh)                   # the adjoint operator on psi_i
        f = np.conj(inner.weights(term.f))
        o = overlaps(s.occupied.rows, q, s.mesh)
        self.d_occupied = add_rotation(self.d_occupied, o, s.occupied.energy, f,
                                       np.conj(inner.weights(term.df)), s.mesh)
        self.rhs = self.rhs + q * (jnp.asarray(f) / s.n_k)[..., None]

    def result(self) -> tuple:
        """``(chi of the bands, chi of the occupied, R of the occupied)`` as rows."""
        s, mesh = self.states, self.states.mesh

        def response(d, orbitals):
            return combine(algebra._herm_program(mesh)(d), orbitals.rows, mesh,
                           conj=True) * (0.5 / s.n_k)

        def outside(x):                                             # the stored bands
            return x - combine(overlaps(x, s.bands.rows, mesh), s.bands.rows, mesh, conj=True)
        chi, rhs = response(self.d_bands, s.bands), self.rhs
        first, second, second_e = self.right
        if first is not None:
            chi = chi + outside(first + s.hamiltonian(second, s.top_ry) - second_e)
        if not isinstance(self.final, float):
            # Their mixing with stored bands is in the rotation already.
            rhs = rhs + outside(self.final)
        return chi, response(self.d_occupied, s.occupied), rhs
