"""A one-body density against the GW Hamiltonian, and its gradient for all atoms in one pass.

For a density matrix ``P`` between Kohn-Sham states of a few bands,

    J = sum_k Tr[P_k (H_KS - V_xc + Sigma_x + Sigma_c)],
    <m|Sigma_c|n> = [<m|Sigma_c(E_m)|n> + <m|Sigma_c(E_n)|n>] / 2 ,

every state at its own energy.  With the electron and hole density matrices of an exciton for ``P``
this is the quasiparticle part of its energy.  The gradient is ``sum_k Tr[P_k d(...)/dR]``: the
states ``m, n`` and the energies ``E`` stay what they are, as in the matrix elements
``<m,k|dSigma/dR|n,k>`` of GW perturbation theory, but no matrix element is ever formed.

**Everything on the imaginary axis.**  Between fields, ``S(i nu) = 1 - (1 + K)^-1`` is ``V - W``, and
an internal state ``j`` contributes ``-S`` at distance ``X = E_j - E`` (empty) or ``+S`` at
``X = E - E_j`` (occupied) through ``int dnu/pi X/(X^2 + nu^2) S(i nu)``.  For an excitation ``w`` of the
screening that is ``1/(X + w)``, a smooth function as long as ``X > -w``.  So states up to one gap inside
the bands need neither residues nor W on the real axis: :func:`make_line` fits ``1/(X + w)`` by
decaying exponentials of ``X`` times the sampled ``2w/(w^2 + nu^2)``.  A state deeper inside can emit
the lowest excitations of the screening.  Then the windows and complex times of the full-frequency
Sigma_c take over, with its broadening and with W at a few points next to the real axis
(:mod:`gw.sigma_deep`).

**The backward pass** is that of the RPA energy with other matrices put in.  With ``L(nu)`` the
internal Green's function contracted with ``P``, ``J_c = sum_nu Tr[S L]`` and

    dJ_c = sum_nu Tr[(1+K)^-1 L (1+K)^-1 dK] + Tr[S dL] :

the first term goes through chi0, the second is the same kind of sum with the external states in
place of the occupied ones.  In both, internal bands above the stored ones are closed by moments.
Theory: docs/theory/rpa-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from jax import lax

from common.log import get_logger
from common.units import RYD_TO_EV
from solvers.moment_tail import (
    DenseOps, confine_zeroth, consistent_third, dynamic_sum, shifted_sum)

from . import band_tail_algebra as algebra
from .rpa_algebra import (
    N_POWERS, Family, Response, Tail, add, half, screened, screened_near_axis, waves_of)
from .rpa_closure import ClosureStates, closure_response, moments_of_sets, orbital_sets
from .rpa_energy import Preparation
from .rpa_forces import occupied_closure
from .rpa_relaxation import Relaxation, moved_projectors
from .rpa_rows import (
    _FACE, _REP, Orbitals, _compiled, _everywhere, combine, grid_place, load_orbitals, overlaps,
    row_products)
from .rpa_stored import (
    Contraction, Inner, Term, empty_bands, load_states, power_terms, response_terms, states_weight,
    wave_terms)
from .sigma_deep import REACH, DeepLine, deep_coupling_terms, deep_terms, shared_deep_line

log = get_logger(__name__)

#: Share of the density matrix in states deeper than all others, read at the energy of those.
_LEFT_OUT = 5.0e-3
#: Deeper inside (eV) nothing has been compared with exact sums, and the bands above the stored
#: ones are no longer far away.
_DEEPEST_EV = 6.0


# ---------------------------------------------------------------------------
# Quadrature
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Line:
    """Times and weights of the internal electron.

    ``1/(X + w) = sum_lk exp(-X tau_l) c[k, l] 2w/(w^2 + nu_k^2)``.  ``even`` and ``odd`` ``[k, l]`` do the
    same for ``1/[(X + w)(y + w)]``, the product with a trial function ``1/(y + z)`` of an omitted band:
    its parts even and odd in ``nu_k`` are sampled apart.  They are divided by the frequency weight.
    """

    tau: np.ndarray
    c: np.ndarray
    even: np.ndarray
    odd: np.ndarray
    error: float

    near = ()                           # no points next to the real axis, as DeepLine has them
    chi_times = ()

    @property
    def n_channels(self) -> int:
        return len(self.tau)

    @property
    def key(self) -> tuple:
        n = len(self.tau)

        def rows(a, pad):
            return tuple(tuple(map(float, r)) + (0.0,) * pad for r in a)
        return n, rows(self.c, 0), rows(self.even, N_POWERS), rows(self.odd, N_POWERS)


def make_line(rule, *, reach: float, lowest: float, x_max: float, edge: float,
              tol: float = 1.0e-3) -> Line:
    """``reach``: how far (Ry) external states lie inside the bands, less than ``lowest``, the lowest
    excitation of the screening; ``x_max``: largest ``X`` of a stored band; ``edge``: smallest of an
    omitted one."""
    from minimax import noncrossing_levelled
    w_max, start = 20.0 * edge, lowest - reach
    x = -reach + (x_max + reach) * np.linspace(0.0, 1.0, 400) ** 2
    w = lowest * (w_max / lowest) ** np.linspace(0.0, 1.0, 400)
    nu2 = rule.nu[None] ** 2
    # Residues of S grow at most like w / 2: measured against that, the targets are bounded.
    samples = (0.5 * w)[:, None] * 2.0 * w[:, None] / (w[:, None] ** 2 + nu2)
    target = 0.5 * w / (x[:, None] + w[None])
    y, wy = (a.ravel() for a in np.meshgrid(
        edge * 12.0 ** np.linspace(0.0, 1.0, 12), w[::8], indexing="ij"))
    size = wy * y
    s = size[:, None] * 2.0 * wy[:, None] / (wy[:, None] ** 2 + nu2) / (y[:, None] ** 2 + nu2)
    pairs = np.concatenate([s * y[:, None], -s * rule.nu[None]], axis=1)
    pair_target = (size / (y + wy))[None] / (x[:, None] + wy[None])
    best = None
    for eps in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        found = noncrossing_levelled((x_max + w_max) / start, eps)
        tau = np.asarray(found[0] if isinstance(found, tuple) else found.tau) / start
        tau = tau[tau * start < 60.0]
        basis = np.exp(-(x[:, None] + reach) * tau[None])
        left = np.linalg.pinv(basis, rcond=1e-10)
        c = left @ target @ np.linalg.pinv(samples, rcond=1e-10).T
        error = float(np.abs(basis @ c @ samples.T - target).max())
        if best is None or error < best.error:
            p = left @ pair_target @ np.linalg.pinv(pairs, rcond=1e-9).T
            n = len(rule.nu)
            back = np.exp(-reach * tau)[:, None]
            scale = 0.5 / rule.weight[None]
            best = Line(tau, (back * c).T, (back * p[:, :n] * scale).T,
                        (back * p[:, n:] * scale).T, error)
        if error <= tol:
            break
    return best


# ---------------------------------------------------------------------------
# Algebra of one q
# ---------------------------------------------------------------------------

#: ``(regular part in the weight that was subtracted, isotropic part of that)`` of the external
#: trial, the first that works; as :data:`gw.band_tail_algebra._REGULAR_CHOICES`.
_TRIAL_CHOICES = ((0.01, 0.0), (0.01, 1.0e-4), (0.01, 1.0e-3), (0.1, 1.0e-2), (1.0, 0.1))


def external_trial(ops: DenseOps, everything, removed, unit: float, highest: float) -> list:
    """Moments of the omitted bands next to a few states, fit to be inverted at any frequency.

    :func:`gw.band_tail_algebra.omitted_moments` for a trial, and more careful: ``everything`` minus
    ``removed`` is a small difference for single states, and noise may leave no positive measure.
    """
    bare = [ops.herm(ops.lin((unit**-k, a), (-(unit**-k), b)))
            for k, (a, b) in enumerate(zip(everything, removed))]

    def made(choice):
        weight, isotropic = choice[0], choice[1]
        regular = ops.lin((weight, ops.lift(removed[0], isotropic / weight)))
        m = [ops.lin((1.0, a), (sum(c * x**k for x, c in algebra._REGULAR), regular))
             for k, a in enumerate(bare)]
        m[3] = consistent_third(ops, m)
        m[0] = confine_zeroth(ops, m)
        static = shifted_sum(ops, m)
        return (*m, static, dynamic_sum(ops, m, static, highest / unit))
    return list(ops.first_sound(made, _TRIAL_CHOICES)[:4])


def density_stage(ops: DenseOps, operands, *, g_s: float, edge: float, rule: tuple, n_tau: int,
                  tail: bool, line: tuple, unit: float, exchange: float, near: tuple = (),
                  n_waves: int = 0, paired: bool = False, sums=None, waves=None) -> dict:
    """``operands``: what :class:`gw.rpa_algebra.Response` takes; the stored sums ``L_l`` between
    interpolation points and fields, one per time, and that of exchange; if ``tail`` the closure
    moments of the two sets of external states (positive and negative weights) and their stored
    parts, 4 each; ``h``.  ``near`` are the points next to the real axis (:mod:`gw.sigma_deep`); chi0 there
    takes ``n_waves`` more stored sums, between points and fields too, given before the ``L_l``.  ``paired``:
    these and the ``L_l`` are cosine and sine of complex times in turn.  Instead of standing in ``operands``
    both may come as iterables ``waves`` and ``sums``, ``sums`` one that can be run through twice: no more
    than one of their matrices is held.

    ``value``: its elements sum to ``J_c``; ``exchange``: those of ``J_x``, ``exchange`` times its stored
    sum.  The families of chi0, those of the external states (``ext_``) and, as ``line``, ``h S_l^+`` per
    time, or ``S_C + i S_S`` per complex one.
    """
    n_line, c, even_l, odd_l = line
    h, n_ext, n_z = operands[-1], 16 if tail else 0, len(near)
    outer = operands[-1 - n_ext:-1]
    bare = operands[-2 - n_ext]
    del operands[-2 - n_ext:-1]
    if sums is None:
        at = len(operands) - 1 - n_line
        waves, sums = operands[at - n_waves:at], operands[at:-1]
        del operands[at - n_waves:-1]

    def framed(x):
        return ops.herm(ops.mm(h, x, ta="C"))

    def combined(rows, arrays):
        """``sum_l rows[p][l] a_l`` for every ``p``; the ``a_l`` pass one by one."""
        out = Family(ops, len(rows))
        for column, x in zip(zip(*rows), arrays):
            out.add(column, framed(x))
        return out.channels()
    response = Response(ops, operands, n_tau, g_s=g_s, edge=edge, tail=tail)
    # With more times than frequencies only the combinations stay, first those of the imaginary axis.
    totals = combined(c, sums) if paired else None
    if not paired:
        sums = [framed(x) for x in sums]
    bare_exchange = ops.lin((exchange, framed(bare)))
    if tail:
        moments = []
        for i in (0, 4):
            moments.append([ops.herm(ops.lin((unit**-k, outer[i + k]),
                                             (-(unit**-k), framed(outer[8 + i + k]))))
                            for k in range(4)])
        removed = [ops.lin((1.0, framed(outer[8 + k])), (1.0, framed(outer[12 + k])))
                   for k in range(4)]
        everything = [ops.lin((1.0, outer[k]), (1.0, outer[4 + k])) for k in range(4)]
        signed = [ops.lin((1.0, a), (-1.0, b)) for a, b in zip(*moments)]
        outside = Tail(ops, external_trial(ops, everything, removed, unit, rule[-1][0]), unit)
        del moments, removed, everything
    del outer
    n_c, pull, value = n_line + N_POWERS, [None] * 4, None
    first, second, times = Family(ops, n_c), Family(ops, n_c), Family(ops, n_line)
    seen, weights = [], []                                          # S at every frequency
    for i, (nu, w, even, odd) in enumerate(rule):
        k, vectors = response.at(nu, even)
        _, inverse = screened(ops, k)
        s = ops.lin((-1.0, inverse), one=1.0)
        if paired:
            total, totals[i] = totals[i], None
        else:
            total = add(ops, None, 1.0, *zip(c[i], sums))
        if tail:
            own = outside.vectors(nu)
            total = ops.lin((1.0, total), (-2.0 * w / unit, outside.value(signed, own, nu)))
        total = ops.herm(total)
        value = add(ops, value, 1.0, (1.0, jnp.conj(s) * total))
        k_bar = ops.herm(ops.mm(inverse, ops.mm(total, inverse)))
        response.add_cotangent(k_bar, vectors, nu, even, odd, coupled=True)
        if paired:
            seen, weights = seen + [s], weights + [c[i]]
        else:
            times.add(c[i], s)
        if tail:
            outside.pull(ops.lin((-w, s)), own, nu, (even_l[i], odd_l[i]), pull, (first, second))
    if near:
        own = outside.vectors(0.0) if tail else None
        chi_near = combined([p[1] for p in near] + [p[2] for p in near], waves)
        totals = combined([p[3] for p in near] + [p[4] for p in near], sums)
    for j, (angle, chi_re, chi_im, c_re, c_im, pair_re, pair_im) in enumerate(near):
        k_re, k_im = response.near_axis(chi_near[j], chi_near[n_z + j])
        l_re, l_im = totals[j], totals[n_z + j]
        chi_near[j] = chi_near[n_z + j] = totals[j] = totals[n_z + j] = None
        v_re, v_im = screened_near_axis(ops, k_re, k_im, angle)
        s_re, s_im = ops.lin((-1.0, v_re), one=1.0), ops.lin((-1.0, v_im))
        value = add(ops, value, 1.0, (1.0, jnp.conj(s_re) * l_re), (1.0, jnp.conj(s_im) * l_im))
        # (1+K)^-1 (l_re - i l_im) (1+K)^-1 = y_re + i y_im, both Hermitian.
        p_re = ops.mm(v_im, l_im, c=ops.mm(v_re, l_re))
        p_im = ops.mm(v_re, l_im, c=ops.mm(v_im, l_re), alpha=-1.0)
        y_re = ops.herm(ops.mm(p_im, v_im, c=ops.mm(p_re, v_re), alpha=-1.0))
        y_im = ops.herm(ops.mm(p_im, v_re, c=ops.mm(p_re, v_im)))
        response.add_near_axis(y_re, ops.lin((-1.0, y_im)), (chi_re, chi_im))
        seen, weights = seen + [s_re, s_im], weights + [c_re, c_im]
        if tail:
            for part, row in ((s_re, pair_re), (s_im, pair_im)):
                outside.couple(ops.lin((-1.0, part)), own, row, (first, second))
    main = [None] * n_c
    if tail:
        for kappa in range(4):
            main[n_line + kappa] = add(ops, None, -1.0, (1.0, pull[kappa]))
    couplings = [half(ops, h, family.channels()) for family in (first, second)]
    if paired:
        couplings = [_in_turn(x, n_line) for x in couplings]
    return dict(value=value, exchange=bare_exchange, **response.result(),
                line=(waves_of(ops, weights, seen) if paired else half(ops, h, times.channels())),
                ext_main=half(ops, h, main), ext_pull=pull, ext_first=couplings[0],
                ext_second=couplings[1])


def _in_turn(halves: list, n: int) -> list:
    """``h C^+, h S^+`` of the first ``n`` channels as ``h (C -+ iS)^+``: a term and its conjugate."""
    out = list(halves)
    for c in range(0, n, 2):
        if halves[c] is not None and halves[c + 1] is not None:
            out[c:c + 2] = (halves[c] + x * halves[c + 1] for x in (1.0j, -1.0j))
        elif halves[c] is not None:
            out[c + 1] = halves[c]
        elif halves[c + 1] is not None:
            out[c:c + 2] = (x * halves[c + 1] for x in (1.0j, -1.0j))
    return out


# ---------------------------------------------------------------------------
# External states
# ---------------------------------------------------------------------------

class External:
    """The states of the density matrix: bands ``0 .. n - 1`` of every k and ``P`` between them.

    ``density`` ``(n_k, n, n)`` is Hermitian, ``rho_k = sum_mn |m> P_mn <n|``; ``energy`` ``(n_k, n)``, the
    energies (Ry) at which Sigma_c is read, are those of the bands unless given.  The closures work
    with the eigenstates of ``P``: positive weights (electrons) and negative ones (holes) apart.
    """

    def __init__(self, preparation: Preparation, states, density, energy=None):
        prep, mesh = preparation, preparation.mesh
        density = np.asarray(density, np.complex128)
        n_k, n = density.shape[:2]
        if np.abs(density - np.conj(np.swapaxes(density, 1, 2))).max() > 1e-10 * max(
                np.abs(density).max(), 1e-300):
            raise ValueError("GATE sigma_density_hermitian: got: a density matrix that is not "
                             "Hermitian; want: a Hermitian one; why: J must be real; fix: "
                             "symmetrize it.")
        spheres, bands = states.spheres, prep.levels.band_energy[:, :n]
        self.states, self.mesh, self.top = states, mesh, states.top_ry
        self.orbitals = load_orbitals(prep.wfn, spheres, prep.levels.band_energy, n, prep.meta,
                                      mesh, scale=1.0 / np.sqrt(np.prod(spheres.grid)))
        self.rows, pad = self.orbitals.rows, self.orbitals.rows.shape[1] - n
        self.density = np.pad(density, ((0, 0), (0, pad), (0, pad)))
        given = np.pad(bands if energy is None else np.asarray(energy, float),
                       ((0, 0), (0, pad)), mode="edge") - self.top
        self.reach = _reach_of(given, np.abs(np.einsum("knn->kn", self.density)), prep.gap_ry)
        # The few states beyond are read at the end of that window: their exponentials overflow.
        self.energy = np.clip(given, -self.reach, prep.gap_ry + self.reach)
        #: How deep electrons and holes lie, each kind by itself.
        held = np.abs(self.density).max(axis=2) > 0.0
        self.depth = tuple(float(max(np.max(np.where(held, d, 0.0)), 0.0))
                           for d in (self.energy - prep.gap_ry, -self.energy))
        self._by_point = None
        # Eigenstates of P, the energy each is read at, and (H - E) of them.
        self.weight, u = np.linalg.eigh(self.density)
        size = np.abs(u) ** 2
        mean = np.einsum("knm,kn->km", size, self.energy) / size.sum(axis=1)
        self.natural_energy = mean + self.top
        back = _everywhere(np.swapaxes(u, 1, 2), mesh)              # phi_m = sum_n u[n, m] psi_n
        off = np.pad(bands, ((0, 0), (0, pad)), mode="edge")[:, :, None] - self.natural_energy[
            :, None]
        self.natural = Orbitals(
            combine(_face(back, mesh), self.rows, mesh), _mix_points(
                back, self.orbitals.points, mesh),
            self.natural_energy, np.ones(n + pad, bool))
        self.extra = None
        if np.abs(off * u * (np.abs(self.weight)[:, None] > 0)).max() > 1.0e-9:
            self.extra = tuple(
                combine(_face(_everywhere(np.swapaxes(u * off**p, 1, 2), mesh), mesh), self.rows,
                        mesh) for p in (1, 2))

    def closure_weights(self) -> np.ndarray:
        """``(2, n_k, n)``: positive and negative eigenvalues of ``P``, both as positive numbers."""
        return np.stack([np.maximum(self.weight, 0.0), np.maximum(-self.weight, 0.0)])

    def closure_states(self, atoms) -> ClosureStates:
        return ClosureStates(self.natural.rows, self.natural_energy, self.weight, atoms,
                             self.extra)

    def natural_inner(self) -> Inner:
        return Inner(self.natural, self.top, self.mesh, weight=self.weight * len(self.weight))

    def mixed(self, rows, weight=1.0):
        """``sum_m P_mn weight_mn rows_m``."""
        p = np.swapaxes(self.density * weight, 1, 2)
        return combine(_face(_everywhere(p, self.mesh), self.mesh), rows, self.mesh)

    def matrix(self, f):
        """``M[mu, m]`` with ``rho_f = sum conj(M[mu, m]) psi_m psi(r_mu)..``, ``P_mn [f(E_m) + f(E_n)] / 2``.

        Counted ``N_k`` fold: the sums over k divide by it.
        """
        v = f(self.energy)
        p = self.density * 0.5 * (v[:, :, None] + v[:, None, :]) * len(v)
        return _weighted_points(_everywhere(p, self.mesh), self.orbitals.points, self.mesh)


def _reach_of(energy, weight, gap: float) -> float:
    """How far (Ry) states lie inside the bands, the deepest ones with little weight left out."""
    depth = np.maximum(np.maximum(energy - gap, -energy), 0.0).ravel()
    order = np.argsort(depth)
    beyond = weight.sum() - np.cumsum(weight.ravel()[order])
    return float(depth[order][np.argmax(beyond <= _LEFT_OUT * weight.sum())])


@lru_cache(maxsize=2)
def _face_program(mesh):
    def cut(x):
        for axis, name in ((1, "x"), (2, "y")):
            n = x.shape[axis] // int(mesh.shape[name])
            x = lax.dynamic_slice_in_dim(x, lax.axis_index(name) * n, n, axis=axis)
        return x
    return _compiled(mesh, cut, (_REP,), _FACE)


def _face(a, mesh):
    """The tiles of a small matrix that every rank has."""
    return _face_program(mesh)(a)


def _mix_points(back, points, mesh):
    """``sum_n back[m, n] points[n, mu]`` for a small replicated matrix."""
    import distrib_la
    return distrib_la.matmul(_face(back, mesh), points, mesh=mesh, batched_route="auto")


def _weighted_points(p, points, mesh):
    """``M[mu, m] = sum_n conj(P[m, n]) psi_n(r_mu)``."""
    from common.collectives import transpose_xy
    return transpose_xy(_mix_points(jnp.conj(p), points, mesh), mesh)


# ---------------------------------------------------------------------------
# The value and its gradient
# ---------------------------------------------------------------------------

@dataclass
class DensityEnergy:
    """``J`` part by part (Ry), and what its gradient needs."""

    correlation: float
    exchange: float
    preparation: Preparation
    states: object
    external: External
    line: Line | DeepLine
    unit: float
    atoms: object = None
    families: dict = field(default_factory=dict)


def line_terms(states, line, gap: float):
    """Internal electrons and holes, one term each per time; energies count from the band edges."""
    if isinstance(line, DeepLine):
        yield from deep_terms(states, line, gap)
        return
    e, empty = states.bands.energy - states.top_ry, empty_bands(states)
    filled = 1.0 - empty
    for l, tau in enumerate(line.tau):
        g = states_weight(states.bands, -empty * np.exp(-np.maximum(e - gap, -gap) * tau * empty))
        yield Term(l, lambda x, t=tau: np.exp((x - gap) * t),
                   lambda x, t=tau: t * np.exp((x - gap) * t), g, -tau * g)
        g = states_weight(states.bands, filled * np.exp(np.minimum(e, 0.0) * tau * filled))
        yield Term(l, lambda x, t=tau: np.exp(-x * t),
                   lambda x, t=tau: -t * np.exp(-x * t), g, tau * g)


def coupling_terms(states, line, gap: float):
    """The natural states' terms: exponentials for the coupling to omitted bands, then the powers."""
    if isinstance(line, DeepLine):
        yield from deep_coupling_terms(states, line, gap)
        return
    e, empty = states.bands.energy - states.top_ry, empty_bands(states)
    for l, tau in enumerate(line.tau):
        g = states_weight(states.bands, empty * np.exp(-np.maximum(e - gap, -gap) * tau * empty))
        yield Term(l, lambda x, t=tau: np.exp((x - gap) * t), None, g, -tau * g)
    yield from power_terms(states, len(line.tau))


def exchange_term(states):
    e = states.bands.energy
    yield Term(0, np.ones_like, None, states_weight(states.bands, 1.0 - empty_bands(states)),
               np.zeros(e.shape))


def _pair_sum(external_matrix, rows, term, to_bands, states):
    """``sum_k rho_f G_g`` between interpolation points and fields: ``(n_q, mu, nu)``."""
    mesh = states.mesh
    v = combine(external_matrix, rows, mesh, conj=True)
    g = combine(to_bands * jnp.asarray(term.g)[:, None], states.bands.rows, mesh, conj=True)
    return overlaps(states.run.pair(v, g), states.fields, mesh)


def density_energy(preparation: Preparation, density, *, energy=None,
                   broadening: float = 0.25 / RYD_TO_EV) -> DensityEnergy:
    """``J_c`` and ``J_x`` of ``density`` ``(n_k, n, n)`` between the lowest ``n`` bands of every k.

    ``preparation`` was made with ``keep_fields = True``.  ``broadening`` (Ry) is that of the
    full-frequency Sigma_c; it enters only if a state lies deep enough to emit an excitation.
    """
    from common.collectives import transpose_xy
    prep = preparation
    states = load_states(prep)
    _refuse_partners(density, prep, states.spheres)
    ext = External(prep, states, density, energy)
    levels, gap, lap = prep.levels, prep.gap_ry, prep.lap
    band = levels.band_energy[:, :levels.n_stored]
    reach, low, high = ext.reach, levels.top_ry - ext.reach, levels.top_ry + gap + ext.reach
    unit = levels.edge_ry + levels.top_ry - high
    if reach * RYD_TO_EV > _DEEPEST_EV:
        raise ValueError(
            f"GATE sigma_density_reach: got: external states {reach * RYD_TO_EV:.1f} eV inside the "
            f"bands; want: at most {_DEEPEST_EV:g}; why: no comparison with exact sums goes further, "
            "and W there reaches towards the plasmons; fix: leave these states out of the density.")
    deep = reach > REACH * gap
    if deep:
        line = shared_deep_line(
            prep.rule, depth=ext.depth, lowest=gap, edge=unit, eta=float(broadening),
            far=(float(band.max() - levels.top_ry - gap), float(levels.top_ry - band.min())))
    else:
        line = make_line(prep.rule, reach=reach, lowest=gap, edge=unit,
                         x_max=float(max(band.max() - low, high - band.min())))
    out = DensityEnergy(0.0, 0.0, prep, states, ext, line, unit)
    lap("external states")
    to_bands = transpose_xy(states.bands.points, prep.mesh)

    def summed(matrix, rows, terms, count):
        """One row per channel; the terms of one follow each other."""
        store, at, total = prep.store(count * prep.n_q), None, None
        for term in terms:
            x = _pair_sum(matrix(term.f), rows, term, to_bands, states)
            if term.channel == at:
                total = total + x
                continue
            if total is not None:
                store.put_device(at * prep.n_q, total)
            at, total = term.channel, x
        store.put_device(at * prep.n_q, total)
        return store
    n_line, n_waves = line.n_channels, len(line.chi_times)
    n_rows = n_line // 2 if deep else n_line
    sums = summed(ext.matrix, ext.rows, line_terms(states, line, gap), n_rows + 1)
    term, = exchange_term(states)
    sums.put_device(n_rows * prep.n_q, _pair_sum(ext.matrix(term.f), ext.rows, term, to_bands,
                                                 states))
    lap("external times stored bands")
    more = None
    if n_waves:
        occupied = Inner(states.occupied, states.top_ry, prep.mesh)
        more = summed(occupied.matrix, occupied.rows, wave_terms(states, line.chi_times), n_waves)
        lap("chi0 next to the real axis")
    closed = inside = None
    if prep.tail:
        weights = ext.closure_weights()
        out.atoms, sets = orbital_sets(prep, ext.closure_states(None), weights, states.spheres,
                                       unit=unit)
        closed = moments_of_sets(prep, out.atoms, sets)
        inside = _stored_powers(prep, states, ext, weights, to_bands)
        lap("external closure")
    value, exchange, static = 0.0, 0.0, dict(line=line.key, unit=unit, exchange=-1.0,
                                             **prep.response_options())
    if deep:
        static.update(near=line.near, n_waves=2 * n_waves, paired=True)
    # More matrices per q than usual, where they are all there at once.
    extra = 6 * n_line + 5 * n_waves + 8 * len(line.near) if deep else 0
    whole = prep.width_with(extra) > 1
    for rows in prep.groups(extra):
        operands = prep.operands(rows)
        streams = dict(waves=prep.each(more, n_waves, rows, turned=True),
                       sums=prep.each(sums, n_rows, rows, turned=deep))
        if whole:
            operands += [*streams["waves"], *streams["sums"]]
            streams = {}
        operands += prep.rows(sums, 1, rows, first=n_rows)
        if prep.tail:
            operands += prep.rows(closed, 8, rows) + prep.rows(inside, 8, rows)
        res = prep.run(density_stage, operands + prep.rows(prep.h, 1, rows), more=extra, **static,
                       **streams)
        w = prep.q_weight[rows.start:rows.stop]
        value += float(w @ algebra.column_sums(res.pop("value"), prep.mesh).sum(axis=1))
        exchange += float(w @ algebra.diagonal(res.pop("exchange"), prep.mesh).sum(axis=1))
        if "near" in res:
            prep.keep(out.families, dict(near=res.pop("near")), rows, weighted=False)
        prep.keep(out.families, res, rows)
        prep.keep(out.families, dict(bare=[-1.0 * prep.h.get_device(rows.start, rows.stop)]), rows)
    lap("self-energy algebra")
    for store in (sums, more, closed, inside):
        if store is not None:
            store.release()
    if not np.isfinite(value):
        raise ValueError(
            "GATE sigma_density_finite: got: a self-energy that is not finite; want: moments of the "
            "omitted bands that belong to a positive measure; why: the stored bands are subtracted "
            "from a closure, and an error of the interpolation exceeds what is left; fix: more "
            "interpolation points, or raise number_bands.")
    out.correlation, out.exchange = value, exchange
    prep.receipt.update(line_error=line.error, n_line=n_rows, reach_ev=reach * RYD_TO_EV,
                        n_near=len(line.near), n_chi_times=n_waves)
    log.info(f"  density against Sigma: correlation {value * RYD_TO_EV:.6f} eV, exchange "
             f"{exchange * RYD_TO_EV:.6f} eV; {n_rows} times (error {line.error:.1e}), states up to "
             f"{reach * RYD_TO_EV:.2f} eV inside the bands")
    if deep:
        log.info(f"  they can emit excitations of the screening: every pair broadened by "
                 f"{broadening * RYD_TO_EV:.2f} eV, W at {len(line.near)} points next to the real "
                 f"axis, chi0 there from {n_waves} complex times")
    return out


def _refuse_partners(density, prep, spheres) -> None:
    """Every q counts with its weight, so its partners must give the same for this density.

    They do without crystal symmetry if ``P`` is even under time reversal: ``psi_-k = psi_k^*``.
    """
    if np.ptp(prep.q_weight) < 1.0e-12 and prep.n_q == len(spheres.k_crys):
        return
    opposite = grid_place(-spheres.k_crys, spheres.kgrid)
    at = np.argsort(spheres.place)[opposite]
    density = np.asarray(density)
    odd = np.abs(density[at] - np.conj(density)).max() / max(np.abs(density).max(), 1.0e-300)
    if int(prep.wfn.ntran) != 1 or odd > 1.0e-6:
        raise ValueError(
            f"GATE sigma_density_symmetry: got: {prep.n_q} of {len(spheres.k_crys)} q points, "
            f"{int(prep.wfn.ntran)} symmetry operations, a density {odd:.0e} odd in time; want: "
            "every q, or time reversal alone and an even density; why: q points that symmetry "
            "relates act differently on a single state; fix: a WFN without symmetry (nosym, noinv).")


def _stored_powers(prep, states, ext, weights, to_bands):
    """Stored part of the external closure moments: a store, row ``(4 set + kappa) n_q + iq``."""
    out = prep.store(4 * len(weights) * prep.n_q)
    n_k = len(ext.weight)
    for s, w in enumerate(weights):
        inner = Inner(ext.natural, ext.top, ext.mesh, weight=w * n_k)
        total = [None] * N_POWERS
        for term in power_terms(states, 0):
            x = _pair_sum(inner.matrix(term.f), inner.rows, term, to_bands, states)
            total[term.channel] = x if total[term.channel] is None else total[term.channel] + x
        for kappa, x in enumerate(total):
            out.put_device((4 * s + kappa) * prep.n_q, x)
    return out


def density_action(result: DensityEnergy, *, slopes: bool = False):
    """``Sigma_c`` on the states of the density matrix, for all plane waves of their spheres.

    Rows ``W[k, n] = dJ_c / d<psi_n| = sum_m P_mn (1/2) [Sigma_c(E_m) + Sigma_c(E_n)] |psi_m>``: with
    ``P = 1`` for one state it is ``Sigma_c(E_n) |psi_n>``, with its matrix elements to every other
    state, however high.  The open leg is on the FFT grid and was never fitted; no sum over the
    high states and no frequencies beyond those of ``J_c``.  With ``slopes`` also ``dJ_c/dE_n``
    ``(n_k, n)``, the change with the energies at which ``Sigma_c`` is read.
    """
    from common.collectives import transpose_xy
    prep, states, ext, families = result.preparation, result.states, result.external, result.families
    mesh, n_k, n_line = prep.mesh, len(ext.weight), result.line.n_channels
    to_bands = transpose_xy(states.bands.points, mesh)
    natural = ext.natural_inner()

    def acted(family, terms, points, rows, weight, slope):
        """``sum_terms weight(f) F^+ X F`` of the bands in one term, on orbitals given by ``points``;
        and the sum of ``slope(f')``."""
        total, changed, key, fields = 0.0, 0.0, None, None
        frame = (states.frame.materialize_device(consume=False)
                 if isinstance(result.line, DeepLine) else None)
        for term in (part for t in terms for part in t.parts()):
            if key != (term.channel, term.turned):
                key, fields = (term.channel, term.turned), None
                x = term.half(family, frame, mesh)
                fields = None if x is None else combine(x, states.fields, mesh, conj=True)
                del x
            if fields is None:
                continue
            outer = combine(to_bands * jnp.asarray(term.g)[:, None], states.bands.rows, mesh,
                            conj=True)
            # The first output belongs to changes of the bands and is not used here; the second
            # is the adjoint operator on the state, hence the conjugates.
            y = states.run(fields, combine(rows(term.f), ext.rows, mesh, conj=True), outer)[1]
            x = combine(points, y, mesh)
            total = total + weight(lambda e, f=term.f: np.conj(f(e)), x)
            if slopes:
                changed = changed + slope(lambda e, f=term.df: np.conj(f(e)), x)
        return total, changed

    def pairs(f, x):
        """``sum_m P_mn [f(E_m) + f(E_n)] / 2 x_m``."""
        v = f(ext.energy)
        return ext.mixed(x, 0.5 * (v[:, :, None] + v[:, None, :]))

    def pairs_slope(df, x):
        return row_products(ext.rows, ext.mixed(x) * jnp.asarray(df(ext.energy))[..., None], mesh)

    def own(f, x):
        return x * jnp.asarray(natural.weights(f) / n_k)[..., None]

    def own_slope(df, x):
        return natural.weights(df) / n_k * row_products(ext.natural.rows, x, mesh)
    out, slope = acted(families["line"], line_terms(states, result.line, prep.gap_ry),
                       ext.orbitals.points, ext.matrix, pairs, pairs_slope)
    if prep.tail:
        inside, natural_slope = acted(families["ext_main"], power_terms(states, n_line),
                                      ext.natural.points, natural.matrix, own, own_slope)
        closure = closure_response(prep, families["ext_pull"], ext.closure_states(result.atoms),
                                   states.spheres)
        # The closure takes (H - E) psi for given; it follows psi.
        beside = states.hamiltonian(closure.beside, 0.0) - closure.beside * jnp.asarray(
            ext.natural_energy)[..., None]
        _, u = np.linalg.eigh(ext.density)
        out = out + combine(_face(_everywhere(np.conj(u), mesh), mesh),
                            inside + closure.rhs + beside, mesh)
        if slopes:                                                  # E also stands in (H - E) psi
            natural_slope = (natural_slope + row_products(ext.natural.rows, closure.slope, mesh)
                             - 2.0 * row_products(ext.natural.rows, closure.beside, mesh))
            slope = slope + np.einsum("knm,km->kn", np.abs(u) ** 2, natural_slope)
    return (out, slope) if slopes else out


def density_gradient(result: DensityEnergy, *, one_body: bool = True, exchange: bool = True,
                     follow: bool = False) -> tuple:
    """``dJ/dR`` ``(n_at, 3)`` in Ry / bohr and its parts by name.

    ``one_body`` adds ``H_KS - V_xc``; without ``exchange`` it is the gradient of ``J_c`` alone.
    The states of the density matrix and the energies at which ``Sigma_c`` is read stay what they are:
    ``sum_k Tr[P_k <m|dH_GW/dR|n>]``.  With ``follow`` they move with the atoms
    (:mod:`gw.sigma_follow`): then it is the slope of an energy, and it sums to zero over the atoms.
    """
    prep, states, ext, families = result.preparation, result.states, result.external, result.families
    mesh, lap, spheres, gap = prep.mesh, prep.lap, states.spheres, prep.gap_ry
    # W changes: as for the RPA energy.
    sums, occupied = Contraction(states), Inner(states.occupied, states.top_ry, mesh)
    sums.add(families, response_terms(states, prep.rule), occupied, respond=True)
    if "waves" in families:
        sums.add(dict(main=families["waves"], near=families.get("near", ())),
                 wave_terms(states, result.line.chi_times), occupied, respond=True)
    del occupied
    # The internal Green's function changes: external states in place of the occupied ones.
    sums.add(dict(main=families["line"]), line_terms(states, result.line, gap), ext, respond=False)
    if exchange:
        sums.add(dict(main=families["bare"]), exchange_term(states), ext, respond=False)
    if prep.tail:
        sums.add({name: families["ext_" + name] for name in ("main", "first", "second")},
                 coupling_terms(states, result.line, gap), ext.natural_inner(), respond=False)
    chi_bands, chi_occupied, rhs = sums.result()
    lap("stored bands", chi_bands, rhs)
    problem = Relaxation(prep.crystal, states, prep.wfn, mesh)
    moved = None if prep.crystal.atoms is None else moved_projectors(prep.crystal, mesh)
    if follow:
        from .sigma_follow import moving_states
        chi_more, rhs_more = moving_states(result, problem, one_body=one_body, exchange=exchange)
        chi_bands, rhs = chi_bands + chi_more, rhs + rhs_more
        del chi_more, rhs_more
        lap("moving states", chi_bands, rhs)
    n_bands, g_bands = problem.pairs(states.bands.rows, chi_bands, moved)
    parts, explicit = dict(bands=g_bands), n_bands
    if prep.tail:
        closure = closure_response(prep, families["pull"], occupied_closure(prep, states), spheres)
        chi_occupied, rhs = (chi_occupied + closure.rotation(states.occupied.rows, mesh),
                             rhs + closure.rhs)
        outer = closure_response(prep, families["ext_pull"], ext.closure_states(result.atoms),
                                 spheres)
        n_outer, g_outer = problem.pairs(ext.natural.rows, outer.beside, moved)
        explicit = explicit + closure.potential + outer.potential + n_outer
        parts.update({"closure projectors": closure.projector + outer.projector,
                      "external": g_outer})
        lap("closure")
    n_occupied, g_occupied = problem.pairs(states.occupied.rows, chi_occupied, moved)
    explicit = explicit + n_occupied
    charge = None
    if one_body:
        half_p = _everywhere(0.5 * ext.density, mesh)               # rho = sum |m> P_mn <n|
        charge, parts["one-body"] = problem.pairs(
            combine(_face(jnp.swapaxes(half_p, 1, 2), mesh), ext.rows, mesh), ext.rows, moved)
    lap("explicit terms")
    z, n_z, (steps, residual) = problem.solve(rhs, explicit, charge)
    n_relaxed, g_relaxed = problem.pairs(states.occupied.rows, z, moved)
    lap("occupied response")
    parts.update(occupied=g_occupied, relaxation=g_relaxed,
                 local=problem.local_gradient(explicit + n_relaxed, charge))
    gradient = sum(x for x in parts.values() if x.size)
    lap("ionic contraction")
    prep.receipt.update(relaxation_steps=steps, relaxation_residual=residual, value=sums.value)
    return gradient, parts
