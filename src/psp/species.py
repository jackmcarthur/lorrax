"""psp/species.py — Extract radial data from UPF pseudopotentials.

One clean pass: UPF object → SpeciesData with all radial functions,
angular quantum numbers, and D-matrix.  No try/except, no string matching.
Fails hard on malformed UPF — that's a pseudopotential bug, not ours.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from psp.pseudos import symbol_to_Z


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class SpeciesData:
    """All radial data for one atomic species, ready for Hankel transforms.

    Deliberately carries NO spin fields: every array here is a radial
    function or an ℓ label, identical for nspinor=1 and nspinor=2 runs.
    The spin structure (j resolution, E^{σσ'} blocks) is owned by
    ``psp.radial.build_projectors_qe`` / ``psp.vnl_ops``, which read j
    from the UPF itself (``beta.jjj``) rather than from a stored copy.
    """
    element: str
    z_valence: float
    z_atomic: int

    # Radial grid (shared by all channels)
    r: np.ndarray           # (n_r,) bohr
    rab: np.ndarray         # (n_r,) dr weights (QE log grid: rab = r * dx)

    # l=0 channels
    vloc_r: np.ndarray      # (n_r,) full local potential in Ry (includes -Z/r tail)
    rho_core_r: np.ndarray  # (n_r,) NLCC core charge (zeros if no NLCC)
    has_nlcc: bool

    # Nonlocal projectors: one entry per beta function
    n_proj: int
    beta_r: np.ndarray      # (n_proj, n_r) β(r)/r radial functions
    proj_l: np.ndarray      # (n_proj,) int — angular momentum per projector
    dij: np.ndarray         # (n_proj, n_proj) D-matrix in Ry
    # QE's upf%kkbeta: β radial integrals run over EXACTLY this many mesh
    # points (max cutoff_radius_index over the betas; upflib/beta_mod.f90
    # init_tab_beta).  Integrating β over the full mesh with generic
    # Simpson weights instead disagrees with QE at the cutoff point —
    # ONCVPSP l=2 betas end on ~1e-4 nonzero values there — which showed
    # up as a +0.004 meV constant on every V_NL diagonal vs QE.  Falls
    # back to the full mesh when the UPF carries no cutoff index.
    kkbeta: int = 0

    @property
    def projector_reach(self) -> float:
        """Outer radius (bohr) of this species' nonlocal projectors (0 if local-only)."""
        return projector_reach(self)


def projector_reach(sp: SpeciesData) -> float:
    """Outer radius (bohr) of a species' nonlocal projectors (0 for local-only species).

    Uses QE's ``kkbeta`` cutoff index when ``0 < kkbeta < len(r)``; when the
    UPF omitted ``cutoff_radius_index`` (so ``kkbeta`` defaulted to ``len(r)``),
    falls back to the outermost radial point where ``max_p |beta_p(r)/r|``
    exceeds ``1e-12 * peak``.
    """
    beta_r = np.asarray(sp.beta_r, dtype=np.float64)
    r = np.asarray(sp.r, dtype=np.float64)
    if int(sp.n_proj) == 0 or beta_r.size == 0 or r.size == 0:
        return 0.0
    n_r = len(r)
    kb = int(getattr(sp, "kkbeta", 0))
    if 0 < kb < n_r:
        return float(r[kb - 1])
    amp = np.max(np.abs(beta_r), axis=0)
    peak = float(amp.max())
    if peak <= 0.0:
        return 0.0
    nz = np.flatnonzero(amp > 1.0e-12 * peak)
    return float(r[int(nz[-1])]) if nz.size > 0 else 0.0


def extract_species(pseudos: dict) -> list[SpeciesData]:
    """Extract SpeciesData from all loaded pseudopotentials.

    Parameters
    ----------
    pseudos : dict from load_pseudopotentials (element → UPF object)
    """
    species = []
    for element, pseudo in pseudos.items():
        hdr = pseudo.pp_header
        mesh = pseudo.pp_mesh

        r = np.asarray(mesh.pp_r.value, dtype=np.float64)
        rab = np.asarray(mesh.pp_rab.value, dtype=np.float64)
        z_val = float(hdr.z_valence)
        z_at = symbol_to_Z(element)

        # Local potential
        vloc_r = np.asarray(pseudo.pp_local.value, dtype=np.float64)

        # NLCC core charge.  ``core_correction`` is a UpfLogical member (bool()
        # of ANY member, FALSE included, is True) or, for a spelling outside
        # the schema such as the ``true`` of QE 7.4, the raw string.  The
        # PP_NLCC payload must also exist: the flag cannot supply a radial grid.
        flag = getattr(hdr.core_correction, "value", hdr.core_correction)
        has_nlcc = str(flag).strip().strip(".").lower() in ("t", "true")
        if has_nlcc and hasattr(pseudo, "pp_nlcc") and pseudo.pp_nlcc is not None:
            rho_core_r = np.asarray(pseudo.pp_nlcc.value, dtype=np.float64)
        else:
            rho_core_r = np.zeros_like(r)
            has_nlcc = False

        # Nonlocal projectors
        pp_nl = pseudo.pp_nonlocal
        n_proj = int(hdr.number_of_proj)
        beta_r = np.zeros((n_proj, len(r)), dtype=np.float64)
        proj_l = np.zeros(n_proj, dtype=np.int32)

        kkbeta = 0
        for ip in range(n_proj):
            beta_obj = pp_nl.pp_beta[ip]
            raw = np.asarray(beta_obj.value, dtype=np.float64)
            # UPF stores β(r), we want β(r)/r for the Hankel transform
            safe_r = np.where(r > 0, r, 1.0)
            beta_r[ip] = np.where(r > 0, raw / safe_r, 0.0)
            proj_l[ip] = int(beta_obj.angular_momentum)
            kb = getattr(beta_obj, "cutoff_radius_index", None)
            kkbeta = max(kkbeta, int(kb) if kb else len(r))
        kkbeta = min(kkbeta, len(r)) if n_proj else len(r)

        # D-matrix (local-only pseudopotentials such as He/H may have n_proj == 0 and pp_dij is None)
        if n_proj > 0 and pp_nl is not None and getattr(pp_nl, "pp_dij", None) is not None:
            dij_flat = np.asarray(pp_nl.pp_dij.value, dtype=np.float64)
            dij = dij_flat.reshape(n_proj, n_proj)
        else:
            dij = np.zeros((n_proj, n_proj), dtype=np.float64)

        species.append(SpeciesData(
            element=element, z_valence=z_val, z_atomic=z_at,
            r=r, rab=rab,
            vloc_r=vloc_r, rho_core_r=rho_core_r, has_nlcc=has_nlcc,
            n_proj=n_proj, beta_r=beta_r, proj_l=proj_l,
            dij=dij, kkbeta=kkbeta,
        ))
    return species


def build_atom_species_map(crystal, species_list: list[SpeciesData]):
    """Map atoms in the crystal to species indices.

    Returns
    -------
    species_natoms : (n_species,) int
    species_tau : (n_species, max_atoms, 3) crystal coordinates
    """
    atom_types = np.asarray(crystal.atom_types, dtype=int)
    atom_crys = np.asarray(crystal.atom_crys, dtype=np.float64)

    z_to_idx = {sp.z_atomic: i for i, sp in enumerate(species_list)}
    n_species = len(species_list)

    atoms_per = [[] for _ in range(n_species)]
    for iat in range(len(atom_types)):
        idx = z_to_idx.get(int(atom_types[iat]))
        if idx is not None:
            atoms_per[idx].append(atom_crys[iat])

    max_atoms = max((len(a) for a in atoms_per), default=1)
    species_tau = np.zeros((n_species, max_atoms, 3), dtype=np.float64)
    species_natoms = np.zeros(n_species, dtype=np.int32)
    for i, ats in enumerate(atoms_per):
        species_natoms[i] = len(ats)
        for j, pos in enumerate(ats):
            species_tau[i, j] = pos

    return species_natoms, species_tau, max_atoms
