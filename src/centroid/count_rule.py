"""The count rule for charge ISDF centroids: how many points a tolerance on
the bare exchange needs, from the band windows, the atoms and the semicore
count.  Pure arithmetic; ``centroid.production_output.count_rule_lines``
prints it in ``kmeans.out`` and ``kmeans_cli auto`` uses its number.

    N        = BUFFER * GAMMA * N_floor(J_v)      refined, orbit-closed points
    N_floor  = (1/2) [ s' + b ln(J*/J_v) ]^3
    s'^3     = [ (L - N_sc)^(1/3) + (B - N_sc)^(1/3) ]^3 + 6 N_sc
    b        = A_ATOM N_at^(1/3) + A_BAND (L^(1/3) + B^(1/3))
    J_v      = J_0 (B / N_occ)^p

``L`` and ``B`` are the tops of the left and right pair-density windows and
``N_occ`` the occupied bands, all in spinor bands (a scalar file counts each
band twice); ``N_at`` the atoms of the cell.  The k grid is not an input.

Where each piece comes from:

* volume ``s'^3 / 2`` (derived): products of plane waves below two Fermi-like
  radii fill a sphere of radius ``k_L + k_B``, so the pair space has a sharp
  edge at ``(L^(1/3) + B^(1/3))^3 / 2`` functions per cell; the ``1/2`` is
  the Kramers pair.
* semicore ``N_sc`` (argued, coefficient 6 fitted): electrons of shells below
  each atom's outermost s shell that the pseudopotentials keep (Na 2s2p: 8;
  Ga or Br 3d: 10; Ni 3s3p3d: 16).  Their pair densities are atom-like and
  add a count of their own instead of widening the sphere.  Read here as
  the electrons minus the outer-shell electrons of the atoms
  (:func:`semicore_bands`); it is the one quantity that depends on the
  species.
* skin ``b ln(J*/J_v)`` (argued, ``A_ATOM``, ``A_BAND``, ``J*`` fitted): past
  the edge the Coulomb-weighted spectrum of the pair densities falls
  exponentially, at a rate set by the atoms, so a residual ``J_v`` costs a
  shell whose thickness grows as the logarithm.
* residual ``J_v`` (fitted, per tolerance): the fit residual
  ``J_v = sum tr[(1 - Pi) V] / sum tr V`` at which the RMS error of the bare
  exchange of the left-window bands reaches the tolerance.
* ``GAMMA`` = 1.45 (fitted): what refined points need above the best
  subspace of the same size; ``UNREFINED`` = 1.65 (measured): what the
  unrefined selection needs above refined points; ``BUFFER`` = 1.10 (owner's
  choice, 2026-12-04): the largest shortfall seen in a real compound.

The floor against 35 exact spectra of primitive cells: 20 two-atom spectra
set the skin constants (2.7 % rms), seven set the semicore coefficient
(4.7 %), eight were blind (6.9 %); all 35: 4.0 %.  Three 8-atom cells (Si
ideal and with displaced atoms, MgO) came later, within 6 %.  There the
displaced cell, which has no symmetry, needed fewer refined points than the
rule gives (below 0.72 of it), and the ideal cell with 192 operations
needed 0.90 of it; the unrefined selection was erratic in that ideal cell
and stayed above 5 meV at ``UNREFINED`` times the refined count.  ``TESTED``
is the range the spectra cover; outside it the rule extrapolates and
``kmeans.out`` says so.  Counts are the exchange's; quasiparticle energies
with the pole model tied to the point count have needed up to 1.8 times
more (manual: theory/isdf.md#isdf-budget).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

#: The positional count of ``kmeans_cli`` that asks for the rule's number.
AUTO_COUNT = "auto"


def count_argument(text: str):
    """The positional ``n_centroids``: a positive integer, or ``auto``.

    Lives here, in a module without the runtime's imports, because the
    command line builds its parser before the runtime starts.
    """
    if str(text).strip().lower() == AUTO_COUNT:
        return AUTO_COUNT
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"n_centroids must be a positive integer or 'auto', got {text!r}"
        ) from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(
            f"n_centroids must be positive, got {value}")
    return value


A_ATOM = 0.1425
A_BAND = 0.0157
J_STAR = 1.855e-4
SEMICORE = 6.0
GAMMA = 1.45
BUFFER = 1.10
UNREFINED = 1.65
#: Exchange tolerance (meV) -> ``(J_0, p)`` of ``J_v = J_0 (B/N_occ)^p``.
TOLERANCES = {10: (3.10e-6, 1.43), 5: (1.16e-6, 1.34), 1: (9.4e-8, 1.34)}
DEFAULT_TOLERANCE = 5
#: What the fitted and blind spectra cover: window tops (spinor bands), atoms
#: per cell, residual.  ``(low, high)`` each.
TESTED = {"L": (8, 72), "B": (40, 380), "atoms": (1, 8), "J_v": (1e-6, 1e-3)}

#: s and p electrons of the valence period, neutral ground state, Z = 1..86.
_OUTER_SHELL = (
    1, 2,
    1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 2, 2, 1, 1, 2, 1, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 1, 1, 2, 3, 4, 5, 6, 7, 8,
)


def outer_shell_electrons(z: int) -> int:
    """Electrons of the outermost s shell and the p shell of the same period
    in the neutral atom ``z`` (Si: 4, Cr: 1, Ni: 2, Pd: 0)."""
    z = int(z)
    if not 1 <= z <= len(_OUTER_SHELL):
        raise ValueError(
            f"count rule: no outer-shell count for atomic number {z} "
            f"(1 to {len(_OUTER_SHELL)}); pass --semicore-bands")
    return _OUTER_SHELL[z - 1]


def semicore_bands(n_electrons: float, atomic_numbers):
    """``(N_sc, species)``: the electrons the pseudopotentials keep below the
    atoms' outermost s shells, as ``n_electrons`` minus the outer-shell
    electrons of the atoms, never negative; ``species`` lists
    ``(Z, atoms, outer-shell electrons per atom)`` in order of appearance."""
    counts: dict[int, int] = {}
    for z in atomic_numbers:
        counts[int(z)] = counts.get(int(z), 0) + 1
    species = tuple((z, n, outer_shell_electrons(z)) for z, n in counts.items())
    outer = sum(n * per for _, n, per in species)
    return max(0, int(round(float(n_electrons))) - outer), species


@dataclass(frozen=True)
class CountRule:
    """The rule's inputs and every intermediate, for one tolerance."""

    L: float
    B: float
    n_occ: float
    n_atoms: int
    n_semicore: float
    tolerance_mev: int
    volume: float        # s'^3
    skin: float          # b
    residual: float      # J_v
    log_term: float      # ln(J*/J_v); negative when J_v is above J*
    floor: float         # N_floor

    @property
    def refined(self) -> int:
        """Predicted count of refined, orbit-closed points."""
        return int(round(BUFFER * GAMMA * self.floor))

    @property
    def unrefined(self) -> int:
        """Predicted count of the unrefined selection."""
        return int(round(UNREFINED * BUFFER * GAMMA * self.floor))

    def predicted(self, refined: bool) -> int:
        return self.refined if refined else self.unrefined

    def outside_tested(self) -> tuple[str, ...]:
        """The inputs outside ``TESTED``, as ``'B = 1040 (40 to 380)'``."""
        values = (("L", self.L), ("B", self.B), ("atoms", self.n_atoms),
                  ("J_v", self.residual))
        return tuple(
            f"{name} = {value:.2e} ({TESTED[name][0]:g} to {TESTED[name][1]:g})"
            if name == "J_v" else
            f"{name} = {value:g} ({TESTED[name][0]:g} to {TESTED[name][1]:g})"
            for name, value in values
            if not TESTED[name][0] <= value <= TESTED[name][1])


def count_rule(*, L: float, B: float, n_occ: float, n_atoms: int,
               n_semicore: float, tolerance_mev: int = DEFAULT_TOLERANCE
               ) -> CountRule:
    """The rule at one tolerance; band counts in spinor bands."""
    if int(tolerance_mev) not in TOLERANCES:
        raise ValueError(
            f"count rule: tolerance {tolerance_mev} meV is not one of "
            f"{sorted(TOLERANCES)}")
    if not (L > 0 and B > 0 and n_occ > 0 and n_atoms > 0):
        raise ValueError(
            f"count rule needs positive L, B, N_occ, N_at; got {L}, {B}, "
            f"{n_occ}, {n_atoms}")
    j0, p = TOLERANCES[int(tolerance_mev)]
    n_sc = min(max(0.0, float(n_semicore)), float(L), float(B))
    cbrt = lambda x: float(x) ** (1.0 / 3.0)
    volume = (cbrt(L - n_sc) + cbrt(B - n_sc)) ** 3 + SEMICORE * n_sc
    skin = A_ATOM * cbrt(n_atoms) + A_BAND * (cbrt(L) + cbrt(B))
    residual = j0 * (float(B) / float(n_occ)) ** p
    # The fit runs from J = 1e-3, above J*: the logarithm keeps its sign.
    log_term = math.log(J_STAR / residual)
    floor = 0.5 * max(0.0, cbrt(volume) + skin * log_term) ** 3
    return CountRule(L=float(L), B=float(B), n_occ=float(n_occ),
                     n_atoms=int(n_atoms), n_semicore=n_sc,
                     tolerance_mev=int(tolerance_mev), volume=volume,
                     skin=skin, residual=residual, log_term=log_term,
                     floor=floor)


def count_rule_for_windows(*, left, right, nspinor: int, n_occ_bands: int,
                           n_electrons: float, atomic_numbers,
                           tolerance_mev: int = DEFAULT_TOLERANCE,
                           n_semicore: float | None = None):
    """``(rule, species)`` for the selector's windows.

    ``left`` and ``right`` are 0-based half-open band windows of the file and
    ``n_occ_bands`` its occupied-band boundary; a scalar file (``nspinor``
    1) counts each band twice.  ``n_semicore`` (spinor bands) overrides the
    count read from the atoms; ``species`` is then ``None``.
    """
    per = 1.0 if int(nspinor) == 2 else 2.0
    L, B, n_occ = per * int(left[1]), per * int(right[1]), per * int(n_occ_bands)
    species = None
    if n_semicore is None:
        electrons = (float(n_electrons) if math.isfinite(float(n_electrons))
                     and float(n_electrons) > 0 else n_occ)
        n_semicore, species = semicore_bands(electrons, atomic_numbers)
    rule = count_rule(L=L, B=B, n_occ=n_occ, n_atoms=len(list(atomic_numbers)),
                      n_semicore=n_semicore, tolerance_mev=tolerance_mev)
    return rule, species


__all__ = [
    "A_ATOM", "A_BAND", "AUTO_COUNT", "BUFFER", "CountRule",
    "DEFAULT_TOLERANCE", "GAMMA", "count_argument",
    "J_STAR", "SEMICORE", "TESTED", "TOLERANCES", "UNREFINED", "count_rule",
    "count_rule_for_windows", "outer_shell_electrons", "semicore_bands",
]
