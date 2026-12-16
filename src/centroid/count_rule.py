"""The count rule for charge ISDF centroids: how many points a tolerance on
the bare exchange needs.  Pure arithmetic (numpy only);
``centroid.production_output.count_rule_lines`` prints it in ``kmeans.out``
and ``kmeans_cli auto`` uses its number.

    N        = BUFFER * GAMMA * N_floor(J_v)      refined, orbit-closed points
    J_v      = J_0 (B / N_occ)^p

**The floor from the two window densities** (:func:`phase_space_floor`, used
whenever the selector has the densities).  The points interpolate the
entrywise product of the two windows' density matrices.  In phase space that
product is, at each point r, the overlap n(r, k) of two Fermi balls of radii
k_X(r) = (3 pi^2 rho_X(r))^(1/3), with rho_X the density of the bands of
window X, and the number of functions needed for a residual J is a level-set
volume,

    N_floor(J) = int d^3r int d^3k/(2 pi)^3  theta[ (4 pi/k^2) n(r,k) - lam ],
                 lam set by   int_{v n < lam} v n  =  J  int v n .

The Wigner convolution is exact; counting eigenvalues by phase-space volume
(Weyl) and filling local Fermi balls (Thomas-Fermi) are semiclassical.  It
gives the old volume term as a bound, reached when the two densities are
proportional; a head law N -> S (1 - c J^(1/3))^3 with no constant; nothing
in vacuum, because n <= (4 pi/3) k_L(r)^3; and about 3 functions per
semicore band without a term for them.  Beyond the edge k_L + k_B the
overlap is continued by exp(-k/kappa), value and slope matched at
k_L + k_B - 2 kappa, with kappa from the skin law of the band-count rule
(the two fitted constants A_ATOM, A_BAND) evaluated in the material volume
(rho_L > MATERIAL_DENSITY).  Sixteen exact spectra, bulk, 8-atom cells and
monolayers at two vacuum sizes: 7.5 % rms for 1e-5 <= J <= 1e-3.  Known
failures: hard shells below J ~ 1e-5 (MoS2 a factor 1.8 low at 1e-6), solid
methane +20 to +26 %, antiferromagnetic NiO +21 % at 1e-3.

**The band-count form** (:func:`count_rule` without densities; in
``kmeans.out`` as the by-hand line with B replaced by the right-window bands
inside the material):

    N_floor  = (1/2) [ s' + b ln(J*/J_v) ]^3
    s'^3     = [ (L - N_sc)^(1/3) + (B - N_sc)^(1/3) ]^3 + 6 N_sc
    b        = A_ATOM N_at^(1/3) + A_BAND (L^(1/3) + B^(1/3))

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
more (manual: theory/isdf.md#isdf-budget).  A CrI3 monolayer with windows
144 and 1018 (two thirds of the cell vacuum, 507 of the 1018 bands inside
the material) needed 1720 to 1840 refined points for 5 meV: the band-count
form gives 3100, the count from the densities 2185.  A factor for the cell
size in J_v (errors of the occupied partners adding incoherently) was tried
and over-corrects: CrI3 reaches 5 meV at 1.9 times the J_v above, not 16.

**What the tolerance covers** (measured 2026-12-06 and 07, refined points
at the predicted count, 5 meV asked).  The bands within 10 eV of the gap,
with the selector's defaults (seeds tried until the refinement's estimate of
this error meets the tolerance, ``kmeans_cli.FEW_ORBITS``): 1.0 to 6.0 meV
on fifteen cells, fourteen at or under 5; nine light ones (hBN the highest,
5.95: none of its seeds passes) and six whose pseudopotentials keep deep
shells (1.4 to 4.7 meV, Hf with 4f among them).  From the best of three or
ten seeds, with the error falling as N^-5, the count each cell needs is 0.67
to 1.08 of the prediction, and the six heavy cells sit at 0.80 to 1.00: no
term for the pseudopotential is needed, the two densities carry it.  The
levels of the kept shells themselves, 10 to 100 eV below the gap, converge
later and shell by shell (1 to 45 meV at that count; under 9 meV at 1.15
times it, the Hf 4f levels 16 meV); an RMS over all left bands counts them,
which is what made these cells look 1.05 to 1.74 times short.  The fit
residual J_v does not order the near-gap error, across materials (NaBr and
hBN at their J_v: 7 to 9 meV; heavy cells at 2 to 4 times theirs: 3 to 5
meV) or across the k-means seeds of one cell (NaBr: equal J, 0.66 and 8.54
meV), so the selector writes the predicted count, does not grow a set on
J_v, and ranks seeds by the estimate of ``refine_stage.exchange_score``.
The draw decides more than the count: one seed gave 1.4 to 22.6 meV on the
cells whose first passing seed gives 1.4 to 4.7.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace

#: The positional count of ``kmeans_cli`` that asks for the rule's number.
AUTO_COUNT = "auto"
#: Default current-centroid count factor relative to the charge count rule (~1/2 as many current centroids).
CURRENT_COUNT_SCALE = 0.5


def tolerance_argument(text: str) -> float:
    """``--tolerance`` / ``--eqp-tolerance``: a number of meV inside :data:`TOLERANCE_RANGE` (parser type, no runtime imports)."""
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--tolerance/--eqp-tolerance must be a number of meV, got {text!r}") from exc
    lo, hi = TOLERANCE_RANGE
    if not (math.isfinite(value) and lo <= value <= hi):
        raise argparse.ArgumentTypeError(
            f"--tolerance/--eqp-tolerance {value:g} meV is outside {lo:g} to {hi:g} meV, the "
            "range the count rule is calibrated on")
    return value


def residual_coefficients(tolerance_mev: float) -> tuple[float, float]:
    """``(J_0, p)`` of ``J_v = J_0 (B/N_occ)^p`` at a tolerance in :data:`TOLERANCE_RANGE`:
    ``J_0 = J5 (eps / 5 meV)^Q_EPS``, ``p = P_BAND`` (fitted; see the constants).  Refuses outside the range.
    """
    eps = float(tolerance_mev)
    lo, hi = TOLERANCE_RANGE
    if not lo * (1.0 - 1e-9) <= eps <= hi * (1.0 + 1e-9):
        raise ValueError(f"count rule: tolerance {eps:g} meV is outside {lo:g} to {hi:g} meV")
    eps = min(max(eps, lo), hi)
    return J5 * (eps / DEFAULT_TOLERANCE) ** Q_EPS, P_BAND


def same_tolerance(a: float, b: float) -> bool:
    """Two tolerances (meV) that are the same number."""
    return abs(float(a) - float(b)) <= 1e-9 * max(abs(float(a)), abs(float(b)))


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
#: The residual for a tolerance eps (meV): ``J_v = J5 (eps / 5)^Q (B/N_occ)^P`` (fitted: 122 rows of residual
#: against rms error from 27 refined primitive sets; within a set eps ~ J^(1/2), across sets J ~ eps^1.73).  The
#: three per-tolerance fits it replaces, ``(J_0, p)`` = (3.10e-6, 1.43), (1.16e-6, 1.34), (9.4e-8, 1.34) at 10, 5
#: and 1 meV, lie within 2 and 3 % in N of it at 10 and 1 meV.
J5, Q_EPS, P_BAND = 1.16e-6, 1.73, 1.34
#: Tolerances the log lists beside the chosen one (meV).
TOLERANCES = (10, 5, 1)
DEFAULT_TOLERANCE = 5
#: Tolerances the rule accepts (meV): the calibrated span.
TOLERANCE_RANGE = (1.0, 10.0)
#: The left window is "there" where its density exceeds this (bohr^-3): the
#: material volume of the skin law, and of the by-hand line of the log.
MATERIAL_DENSITY = 1.0e-3
#: Outer valence-density cutoff (bohr^-3, ~3.5 A from outermost nuclei): below this,
#: deep vacuum receives exact zero k-means weight while (VACUUM_SUPPORT_DENSITY,
#: MATERIAL_DENSITY) smoothly tapers across the ~2 A bound-conduction / vdW surface skin.
VACUUM_SUPPORT_DENSITY = 1.0e-5


def material_support_weight(
    rho_val,
    cell_volume: float,
    *,
    n_val_electrons: float,
    material_density: float = MATERIAL_DENSITY,
    vacuum_density: float = VACUUM_SUPPORT_DENSITY,
) -> tuple:
    """Compactly supported C^1 valence-density envelope ``m in [0, 1]`` and ``vacuum_fraction``.

    Rescales ``rho_val`` to ``n_val_electrons`` (electrons / bohr^3). Because valence
    density decays exponentially into vacuum (``rho ~ exp(-2 kappa z)``), a cubic
    smoothstep in ``ln(rho_val)`` between ``vacuum_density`` and ``material_density``
    is a linear-in-distance taper over the ~2 A surface/Rydberg skin:
      * ``rv >= material_density``  -> ``m == 1.0`` (full conduction-included Tr(D_L D_R) weight)
      * ``vacuum_density < rv < material_density`` -> ``t^2 (3 - 2t)`` in log-density
      * ``rv <= vacuum_density``    -> ``m == 0.0`` (exact zero in deep vacuum)
    Falls back to all-ones if no grid point exceeds ``vacuum_density``.
    """
    import numpy as np
    rv = np.maximum(np.asarray(rho_val, dtype=np.float64), 0.0)
    omega = float(cell_volume)
    dv = omega / max(rv.size, 1)
    total = float(rv.sum()) * dv
    if rv.size == 0 or total <= 0.0 or omega <= 0.0 or float(n_val_electrons) <= 0.0:
        return np.ones_like(rv, dtype=np.float64), 0.0
    rv = rv * (float(n_val_electrons) / total)
    vac_mask = rv <= float(vacuum_density)
    vac_frac = float(np.mean(vac_mask))
    if bool(np.all(vac_mask)):
        return np.ones_like(rv, dtype=np.float64), vac_frac
    lo = math.log(float(vacuum_density))
    hi = math.log(float(material_density))
    if hi <= lo:
        return (~vac_mask).astype(np.float64), vac_frac
    safe_rv = np.where(vac_mask, float(vacuum_density), rv)
    t = np.clip((np.log(safe_rv) - lo) / (hi - lo), 0.0, 1.0)
    m = t * t * (3.0 - 2.0 * t)
    m = np.where(vac_mask, 0.0, np.where(rv >= float(material_density), 1.0, m))
    return m, vac_frac
#: What the fitted and blind spectra cover: window tops (spinor bands), atoms
#: per cell, residual.  ``(low, high)`` each.
TESTED = {"L": (8, 72), "B": (40, 380), "atoms": (1, 8), "J_v": (1e-5, 1e-3)}
#: Largest residual the count uses: the top of the tested range.  The map J_0 (B/N_occ)^p was fitted up to
#: B/N_occ = 47; at the right windows of production runs (B/N_occ of 100 and more) it would exceed this, and
#: at B/N_occ = 1e4 and 10 meV it gives J_v > 1, a count of zero.  Capped, the count errs high.
J_V_MAX = 1.0e-3
#: Atoms from Rb on whose pseudopotentials keep shells below the outer s shell (principal quantum number 4 or more:
#: Mo 4s4p, Hf 4f, Cs 5p, Au 5d) are the one class the count misses: the floor 10 to 13 % low at J = 1e-5 and up to
#: 2 times low at 1e-6; refined sets 5 to 13 % short at 5 meV (MoS2, CsAu, HfO2 with 4f).  A warning, not a factor.
HARD_SHELL_Z = 37

#: s and p electrons of the valence period, neutral ground state, Z = 1..118 (actinides and 6d atoms counted
#: like the lanthanides and 5d atoms of period 6: 7s2).
_OUTER_SHELL = (
    1, 2,
    1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 2, 2, 1, 1, 2, 1, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 1, 1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8,
)


def outer_shell_electrons(z: int) -> int:
    """Electrons of the outermost s shell and the p shell of the same period
    in the neutral atom ``z`` (Si: 4, Cr: 1, Ni: 2, Pd: 0)."""
    z = int(z)
    if not 1 <= z <= len(_OUTER_SHELL):
        raise ValueError(
            f"count rule: no outer-shell count for atomic number {z} "
            f"(1 to {len(_OUTER_SHELL)})")
    return _OUTER_SHELL[z - 1]


def hard_shell_atoms(n_semicore: float, atomic_numbers) -> tuple[int, ...]:
    """Atomic numbers from :data:`HARD_SHELL_Z` on in a cell whose pseudopotentials keep semicore electrons
    (``n_semicore > 0``): the cells whose kept shells' own levels need more points than the count gives (the count
    holds for their bands near the gap).  Flags the cell, not the atom that keeps them."""
    if float(n_semicore) <= 0:
        return ()
    return tuple(sorted({int(z) for z in atomic_numbers if int(z) >= HARD_SHELL_Z}))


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
    tolerance_mev: float
    volume: float        # s'^3
    skin: float          # b
    residual: float      # J_v
    log_term: float      # ln(J*/J_v); negative when J_v is above J*
    floor: float         # N_floor: from the densities when given, else the band-count form
    by_hand: float | None = None            # band-count floor with B -> right_material (densities given)
    edge: float | None = None               # sharp edge of the local count, (1/2) int (rho_L^1/3 + rho_R^1/3)^3
    material_fraction: float | None = None  # Omega_mat / Omega
    right_material: float | None = None     # right-window bands inside the material
    others: tuple = ()                      # ((tolerance, refined, unrefined), ...) at the other tolerances
    scale: float = 1.0                      # channel multiplier (1.0 charge, CURRENT_COUNT_SCALE current)

    @property
    def refined(self) -> int:
        """Predicted count of refined, orbit-closed points."""
        return max(1, int(round(float(self.scale) * BUFFER * GAMMA * self.floor)))

    @property
    def unrefined(self) -> int:
        """Predicted count of the unrefined selection."""
        return max(1, int(round(float(self.scale) * UNREFINED * BUFFER * GAMMA * self.floor)))

    def predicted(self, refined: bool) -> int:
        return self.refined if refined else self.unrefined

    def outside_tested(self) -> tuple[str, ...]:
        """The inputs outside ``TESTED``, as ``'B = 1040 (40 to 380)'``."""
        j0, p = residual_coefficients(self.tolerance_mev)
        values = (("L", self.L), ("B", self.B), ("atoms", self.n_atoms),
                  ("J_v", j0 * (self.B / self.n_occ) ** p))
        return tuple(
            f"J_v = {value:.2e} ({TESTED[name][0]:g} to {TESTED[name][1]:g}; "
            f"{'capped at ' + format(J_V_MAX, '.0e') if value > J_V_MAX else 'used'})"
            if name == "J_v" else
            f"{name} = {value:g} ({TESTED[name][0]:g} to {TESTED[name][1]:g})"
            for name, value in values
            if not TESTED[name][0] <= value <= TESTED[name][1])


def count_rule(*, L: float, B: float, n_occ: float, n_atoms: int,
               n_semicore: float, tolerance_mev: float = DEFAULT_TOLERANCE
               ) -> CountRule:
    """The rule at one tolerance (meV, inside :data:`TOLERANCE_RANGE`); band counts in spinor bands."""
    j0, p = residual_coefficients(tolerance_mev)
    if not (L > 0 and B > 0 and n_occ > 0 and n_atoms > 0):
        raise ValueError(
            f"count rule needs positive L, B, N_occ, N_at; got {L}, {B}, "
            f"{n_occ}, {n_atoms}")
    n_sc = min(max(0.0, float(n_semicore)), float(L), float(B))
    cbrt = lambda x: float(x) ** (1.0 / 3.0)
    volume = (cbrt(L - n_sc) + cbrt(B - n_sc)) ** 3 + SEMICORE * n_sc
    skin = A_ATOM * cbrt(n_atoms) + A_BAND * (cbrt(L) + cbrt(B))
    residual = min(J_V_MAX, j0 * (float(B) / float(n_occ)) ** p)
    # The fit runs from J = 1e-3, above J*: the logarithm keeps its sign.
    log_term = math.log(J_STAR / residual)
    floor = 0.5 * max(0.0, cbrt(volume) + skin * log_term) ** 3
    return CountRule(L=float(L), B=float(B), n_occ=float(n_occ),
                     n_atoms=int(n_atoms), n_semicore=n_sc,
                     tolerance_mev=float(tolerance_mev), volume=volume,
                     skin=skin, residual=residual, log_term=log_term,
                     floor=floor)


def _lens(k, r, R):
    """Overlap volume of two balls of radii ``r <= R`` at separation ``k``."""
    import numpy as np
    full = 4.0 * np.pi / 3.0 * r ** 3
    kk = np.maximum(k, 1e-12)
    part = (np.pi * (R + r - kk) ** 2
            * (kk ** 2 + 2.0 * kk * (r + R) - 3.0 * (r - R) ** 2) / (12.0 * kk))
    return np.where(k <= R - r, full, np.where(k >= R + r, 0.0, part))


@dataclass(frozen=True)
class PhaseSpace:
    """The count from the two window densities at the residuals asked."""

    residuals: tuple
    floors: tuple                # N_floor(J) for each residual
    edge: float                  # (1/2) int (rho_L^1/3 + rho_R^1/3)^3 d^3r
    material_fraction: float     # Omega_mat / Omega
    left_material: float         # left-window bands inside the material
    right_material: float        # right-window bands inside the material
    tail: float                  # kappa, bohr^-1


def phase_space_floor(rho_left, rho_right, cell_volume: float, *,
                      left_bands: float, right_bands: float, n_atoms: int,
                      residuals, n_bins: int = 70, n_k: int = 400,
                      rho_occ=None, n_occ_spinor: float | None = None,
                      support=None,
                      ) -> PhaseSpace:
    """N_floor(J) from the densities of the two band windows (module
    docstring).

    Parameters
    ----------
    rho_left, rho_right : arrays on the FFT grid (any shape, the same), the
        density of the bands of each window, spinor trace, k average.  Only
        their shape matters: each is rescaled so that its cell integral is
        ``left_bands`` / ``right_bands`` (spinor bands).
    cell_volume : bohr^3.  n_atoms : atoms in the cell (skin law).
    residuals : the J values asked, each in (0, 1).

    The grid points are binned in ``(ln k_L, ln k_B)`` (``n_bins`` per axis)
    and each bin's momentum axis is sampled at ``n_k`` points up to its edge
    plus 30 tail lengths; phase-space cells are then sorted by their
    Coulomb-weighted overlap.
    """
    import numpy as np
    rl = np.maximum(np.asarray(rho_left, dtype=np.float64).ravel(), 0.0)
    rb = np.maximum(np.asarray(rho_right, dtype=np.float64).ravel(), 0.0)
    if rl.size != rb.size or rl.size == 0:
        raise ValueError("phase_space_floor needs two densities on one grid")
    omega = float(cell_volume)
    dv = omega / rl.size
    if not (rl.sum() > 0.0 and rb.sum() > 0.0 and omega > 0.0):
        raise ValueError("phase_space_floor needs positive densities and volume")
    rl = rl * (float(left_bands) / (rl.sum() * dv))
    rb = rb * (float(right_bands) / (rb.sum() * dv))
    if rho_occ is not None and n_occ_spinor is not None and float(n_occ_spinor) > 0.0:
        rv = np.maximum(np.asarray(rho_occ, dtype=np.float64).ravel(), 0.0)
        if rv.size == rl.size and rv.sum() > 0.0:
            rv_scaled = rv * (float(n_occ_spinor) / (rv.sum() * dv))
            if support is not None:
                sup_arr = np.asarray(support, dtype=np.float64).ravel()
                if sup_arr.size != rl.size:
                    raise ValueError(
                        f"phase_space_floor support size {sup_arr.size} != grid size {rl.size}")
            else:
                sup_arr, _ = material_support_weight(
                    rv_scaled, omega, n_val_electrons=float(n_occ_spinor))
            rl = rl * sup_arr
            material = rv_scaled > MATERIAL_DENSITY
        else:
            material = rl > MATERIAL_DENSITY
    else:
        material = rl > MATERIAL_DENSITY
    rb = np.maximum(rb, rl)                  # the right window holds the left one
    k_l = (3.0 * np.pi ** 2 * rl) ** (1.0 / 3.0)
    k_b = (3.0 * np.pi ** 2 * rb) ** (1.0 / 3.0)
    edge = dv * float(np.sum((k_l + k_b) ** 3)) / (6.0 * np.pi ** 2)

    if not material.any():
        material = np.ones_like(material)
    omega_mat = omega * float(material.mean())
    l_mat = float(rl[material].sum() * dv)
    b_mat = float(rb[material].sum() * dv)
    kappa = ((3.0 * np.pi ** 2 / omega_mat) ** (1.0 / 3.0)
             * (A_ATOM * float(n_atoms) ** (1.0 / 3.0)
                + A_BAND * (l_mat ** (1.0 / 3.0) + b_mat ** (1.0 / 3.0))))

    low = max(float(k_l.max()) * 1e-5, 1e-8)
    a = np.log(np.maximum(k_l, low))
    b = np.log(np.maximum(k_b, low))
    hist, ea, eb = np.histogram2d(a, b, bins=int(n_bins))
    sum_l, _, _ = np.histogram2d(a, b, bins=[ea, eb], weights=k_l)
    sum_b, _, _ = np.histogram2d(a, b, bins=[ea, eb], weights=k_b)
    filled = hist > 0
    volume = hist[filled] * dv
    r = sum_l[filled] / hist[filled]
    big = np.maximum(sum_b[filled] / hist[filled], r)
    k_edge = r + big
    x = (np.arange(int(n_k)) + 0.5) / int(n_k)
    k_max = k_edge + 30.0 * kappa
    k = x[None, :] * k_max[:, None]
    dk = k_max[:, None] / int(n_k)
    overlap = _lens(k, r[:, None], big[:, None])
    k_join = np.maximum(k_edge - 2.0 * kappa, 0.5 * k_edge)[:, None]
    at_join = _lens(k_join, r[:, None], big[:, None])
    overlap = np.where(k > k_join, at_join * np.exp(-(k - k_join) / kappa), overlap)
    weight = 4.0 * np.pi / k ** 2 * overlap
    cells = volume[:, None] * 4.0 * np.pi * k ** 2 * dk / (2.0 * np.pi) ** 3
    order = np.argsort(-weight, axis=None)
    w_sorted = weight.ravel()[order]
    c_sorted = cells.ravel()[order]
    count = np.cumsum(c_sorted)
    covered = np.cumsum(w_sorted * c_sorted)
    left_out = np.maximum(1.0 - covered / covered[-1], 1e-300)
    js = tuple(float(j) for j in residuals)
    floors = tuple(float(np.interp(-math.log(j), -np.log(left_out), count))
                   for j in js)
    return PhaseSpace(residuals=js, floors=floors, edge=edge,
                      material_fraction=omega_mat / omega, left_material=l_mat,
                      right_material=b_mat, tail=float(kappa))


def count_rule_for_windows(*, left, right, nspinor: int, n_occ_bands: int,
                           n_electrons: float, atomic_numbers,
                           tolerance_mev: float = DEFAULT_TOLERANCE,
                           n_semicore: float | None = None,
                           densities=None, cell_volume: float | None = None,
                           rho_occ=None, support=None,
                           count_scale: float = 1.0):
    """``(rule, species)`` for the selector's windows.

    ``left`` and ``right`` are 0-based half-open band windows of the file and
    ``n_occ_bands`` its occupied-band boundary; a scalar file (``nspinor``
    1) counts each band twice.  ``n_semicore`` (spinor bands) overrides the
    count read from the atoms; ``species`` is then ``None``.

    ``densities`` = ``(rho_left, rho_right)`` on the FFT grid with
    ``cell_volume`` (bohr^3) makes the floor the count from the densities
    (:func:`phase_space_floor`); the band-count form then stays in the rule
    as ``by_hand``, with B replaced by the right-window bands inside the
    material.  Without them the floor is the band-count form.
    """
    per = 1.0 if int(nspinor) >= 2 else 2.0
    l0, l1 = int(left[0]), int(left[1])
    r0, r1 = int(right[0]), int(right[1])
    interior = (l0 > 0) or (r0 > 0)
    if interior:
        L = per * (l1 - l0)
        B = per * (r1 - r0)
    else:
        L, B = per * l1, per * r1
    n_occ_full = per * int(n_occ_bands)
    # In J_v = J_0 (B / N_occ)^p, N_occ is the left-window scale of a [0, N_occ) GW fit.
    # For an interior BSE window [l0, l1) x [r0, r1) with L < N_occ_full, using the full
    # occupied count pushes B/N_occ below 1 and artificially tightens J_v by ~5x.
    n_occ = min(n_occ_full, L) if interior else n_occ_full
    species = None
    if n_semicore is None:
        electrons = (float(n_electrons) if math.isfinite(float(n_electrons))
                     and float(n_electrons) > 0 else n_occ_full)
        n_semicore, species = semicore_bands(electrons, atomic_numbers)
        if interior:
            # Deep semicore bands below the interior window floor do not enter
            # the pair densities of the BSE/downfold window.
            n_semicore = max(0.0, float(n_semicore) - per * min(l0, r0))
    n_atoms = len(list(atomic_numbers))
    scale = float(count_scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"count_rule_for_windows: count_scale must be finite and positive; got {count_scale!r}")
    rule = replace(
        count_rule(L=L, B=B, n_occ=n_occ, n_atoms=n_atoms,
                   n_semicore=n_semicore, tolerance_mev=tolerance_mev),
        scale=scale,
    )
    if densities is None:
        return rule, species
    if cell_volume is None:
        raise ValueError("count_rule_for_windows: densities need cell_volume")
    tol = float(tolerance_mev)
    calibrated = [float(t) for t in sorted(TOLERANCES, reverse=True)]
    tolerances = [tol] + [t for t in calibrated if not same_tolerance(t, tol)]
    residual = [min(J_V_MAX, residual_coefficients(t)[0] * (B / n_occ) ** residual_coefficients(t)[1])
                for t in tolerances]
    space = phase_space_floor(
        densities[0], densities[1], cell_volume, left_bands=L, right_bands=B,
        n_atoms=n_atoms, residuals=residual,
        rho_occ=rho_occ,
        n_occ_spinor=(n_occ_full if rho_occ is not None else None),
        support=support)
    floor = space.floors
    b_mat = min(B, max(space.right_material, L))
    hand = count_rule(L=L, B=b_mat, n_occ=n_occ, n_atoms=n_atoms,
                      n_semicore=n_semicore, tolerance_mev=tolerance_mev)
    # the by-hand line keeps the residual of the full windows
    hand_floor = 0.5 * max(0.0, hand.volume ** (1.0 / 3.0)
                           + hand.skin * math.log(J_STAR / rule.residual)) ** 3
    others = tuple(
        (t, max(1, int(round(scale * BUFFER * GAMMA * f))),
         max(1, int(round(scale * UNREFINED * BUFFER * GAMMA * f))))
        for t, f in zip(tolerances[1:], floor[1:]))
    rule = replace(rule, floor=floor[0], by_hand=hand_floor,
                   edge=space.edge, material_fraction=space.material_fraction,
                   right_material=space.right_material, others=others, scale=scale)
    return rule, species


__all__ = [
    "A_ATOM", "A_BAND", "AUTO_COUNT", "BUFFER", "CURRENT_COUNT_SCALE", "CountRule", "J_V_MAX",
    "DEFAULT_TOLERANCE", "GAMMA", "MATERIAL_DENSITY", "VACUUM_SUPPORT_DENSITY",
    "material_support_weight", "PhaseSpace",
    "count_argument", "phase_space_floor",
    "J_STAR", "SEMICORE", "TESTED", "TOLERANCES", "TOLERANCE_RANGE", "UNREFINED", "count_rule",
    "residual_coefficients", "same_tolerance", "tolerance_argument", "J5", "Q_EPS", "P_BAND", "HARD_SHELL_Z",
    "hard_shell_atoms",
    "count_rule_for_windows", "outer_shell_electrons", "semicore_bands",
]
