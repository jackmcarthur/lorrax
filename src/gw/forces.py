"""The forces a GW run writes: deck keys ``rpa_forces`` and ``gw_density_file``.

* ``rpa_forces``: what the RPA energy at the PBE orbitals adds to the forces of the DFT run, to
  ``rpa_forces.dat``: minus the gradients of ``E_x - E_xc`` and of the RPA correlation energy
  (:func:`gw.rpa_forces.exchange_gradient`, :func:`gw.rpa_forces.rpa_gradient`).
* ``gw_density_file``: minus the gradient of ``sum_k Tr[P_k H_GW]``, one row per atom, to
  ``gw_density_forces.dat`` (:mod:`gw.sigma_density`), the states of ``P`` moving with the atoms
  (:mod:`gw.sigma_follow`) unless ``gw_density_states = fixed``.  ``P`` comes from the file: an HDF5 file with a
  dataset ``density`` ``(n_k, n, n)`` between the lowest ``n`` bands, or a BerkeleyGW
  ``eigenvectors.h5``, of which the exciton ``gw_density_state`` gives its electrons and holes.

Both share one :class:`gw.rpa_energy.Preparation`.  Theory: docs/theory/rpa-forces.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.units import BOHR_TO_ANG, RYD_TO_EV
from common.log import get_logger

log = get_logger(__name__)


def exciton_density(amplitude, n_occ: int) -> np.ndarray:
    """``P`` ``(n_k, n, n)`` of ``sum A[k, c, v] |v k -> c k>``, electrons minus holes.

    ``rho_k = sum_mn |m> P_mn <n|`` over the lowest ``n = n_occ + n_c`` bands; both bands of ``A``
    ascend and its valence bands end at the highest occupied one.
    """
    a = np.asarray(amplitude, np.complex128)
    n_k, n_c, n_v = a.shape
    a = a / np.linalg.norm(a)
    n = n_occ + n_c
    out = np.zeros((n_k, n, n), np.complex128)
    out[:, n_occ:, n_occ:] = np.einsum("kcv,kdv->kcd", a, np.conj(a))
    out[:, n_occ - n_v:n_occ, n_occ - n_v:n_occ] = -np.einsum("kcv,kcw->kvw", np.conj(a), a)
    return out


def read_density(path: str, state: int, *, n_occ: int, k_crys, mesh) -> tuple:
    """``(P, its name)`` in the order ``k_crys`` ``(n_k, 3)`` of the full zone."""
    from file_io.commit_state import open_h5_settled, rank0_read_payload

    def read():
        with open_h5_settled(path, "r") as f:
            if "exciton_data" in f:
                basis = f["exciton_header"].attrs.get("transition_basis", "")
                if basis == "qp_rotations":
                    raise ValueError(
                        f"GATE gw_density_file: got: {path} with amplitudes between quasiparticle "
                        "states (qp_rotations_file); want: between DFT bands; why: P multiplies the "
                        "states of the WFN; fix: write U P U^+ over the Sigma window as 'density'.")
                return None
            if "density" not in f:
                raise ValueError(
                    f"GATE gw_density_file: got: {path} without a dataset 'density' or "
                    "'exciton_data'; want: one of them; why: it holds the density matrix; fix: "
                    "write 'density' (n_k, n, n), or name an eigenvectors.h5.")
            return np.asarray(f["density"][()]), np.asarray(f["kpts"][()]) if "kpts" in f else None
    found = rank0_read_payload(path, stage="gw.density", read=read, mesh=mesh)
    if found is not None:
        density, k = found
        name = "density matrix"
    else:
        from bse.absorption_common import load_eigenvectors_h5
        energy, a, params = load_eigenvectors_h5(path, state_slice=(state - 1, state), mesh=mesh)
        density, k = exciton_density(np.asarray(a)[0], n_occ), params["kpts"]
        name = f"exciton {state} at {float(energy[0]) * RYD_TO_EV:.4f} eV"
    if density.shape[0] != len(k_crys):
        raise ValueError(
            f"GATE gw_density_file: got: {density.shape[0]} k points in {path}; want: the "
            f"{len(k_crys)} of the full zone; why: P is given for every k; fix: rebuild the file.")
    if k is None:
        return density, name
    d = np.asarray(k_crys)[:, None] - np.asarray(k, float).reshape(-1, 3)[None]
    d = np.abs(d - np.rint(d)).max(axis=2)
    if d.min(axis=1).max() > 1.0e-5:
        raise ValueError(
            f"GATE gw_density_file: got: k points in {path} that are not those of the WFN; want: "
            "the same grid; why: P multiplies its states; fix: rebuild the file with this WFN.")
    return density[d.argmin(axis=1)], name


def write_forces(path, wfn, forces: dict, header) -> None:
    """``forces``: blocks ``(n_at, 3)`` in Ry / bohr by name, side by side as eV / Angstrom.  Rank 0."""
    from file_io.tangential_store import atomic_write_text
    table = np.concatenate(list(forces.values()), axis=1) * RYD_TO_EV / BOHR_TO_ANG
    rows = [f"# {line}" for line in header]
    rows.append("# atom    Z" + "".join(f"{name + ' (x, y, z)':>45s}" for name in forces))
    for i, (z, f) in enumerate(zip(np.asarray(wfn.atom_types), table)):
        rows.append(f"{i + 1:6d} {int(z):4d}" + "".join(f" {x:14.6f}" for x in f))
    atomic_write_text(Path(path), "\n".join(rows) + "\n")


def forces_enabled(config) -> bool:
    group = getattr(config, "forces", None)
    return group is not None and (group.rpa or bool(group.density_file))


def run_forces(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy) -> dict:
    """Both stages, as the deck asks; the gradients (Ry / bohr) by name."""
    from common.collectives import process_rank
    from .rpa_energy import Preparation, rpa_energy
    from .rpa_forces import exchange_gradient, rpa_gradient
    group, out, root = config.forces, {}, int(process_rank()) == 0
    prep = Preparation(wfns, wfn, meta, config, sym=sym, V_q=V_q, zeta_source=zeta_source,
                       mesh_xy=mesh_xy, n_nu=group.frequencies, keep_fields=True)
    note = (f"{prep.levels.n_stored} stored bands and the closure above them, {prep.n_mu} "
            f"interpolation points, {len(prep.rule.nu)} frequencies")
    if group.rpa:
        energy = rpa_energy(prep, derivative=True)
        correlation, _ = rpa_gradient(energy)
        _release(energy.families)
        exchange, _, e_x = exchange_gradient(prep)
        out.update(rpa=exchange + correlation, rpa_exchange=exchange, rpa_correlation=correlation)
        if root:
            write_forces("rpa_forces.dat", wfn, {
                "to add to the DFT forces": -out["rpa"], "of E_x - E_xc[DFT]": -exchange,
                "of E_c[RPA]": -correlation}, (
                "Forces of the RPA energy at the PBE orbitals, eV/Angstrom: E_DFT - E_xc + E_x + E_c.",
                "Not in the file: the forces of the DFT run itself.",
                f"E_c = {energy.energy_ry * RYD_TO_EV:.6f} eV per cell, E_x = {e_x * RYD_TO_EV:.6f} "
                "eV without its q + G = 0 term (a constant)", note))
    if group.density_file:
        from .rpa_rows import read_spheres
        from .sigma_density import density_energy, density_gradient
        density, name = read_density(
            group.density_file, group.density_state, n_occ=prep.n_occ,
            k_crys=read_spheres(wfn, meta).k_crys, mesh=mesh_xy)
        moving = group.density_states == "moving"
        value = density_energy(prep, density,
                               broadening=config.sigma.regularization_ev / RYD_TO_EV)
        out["density"], _ = density_gradient(value, follow=moving)
        _release(value.families)
        if root:
            write_forces("gw_density_forces.dat", wfn, {"force": -out["density"]}, (
                f"Minus the gradient of Tr[P (H_KS - V_xc + Sigma)], eV/Angstrom: {name} of "
                f"{group.density_file}",
                "the DFT states and the energies in Sigma_c " + (
                    "move with the atoms" if moving else "are held fixed: not a force")
                + "; no derivative of an electron-hole kernel",
                f"Sigma_c {value.correlation * RYD_TO_EV:.6f} eV, Sigma_x "
                f"{value.exchange * RYD_TO_EV:.6f} eV; {note}"))
    return out


def _release(families) -> None:
    for family in families.values():
        for store in family:
            if store is not None:
                store.release()
    families.clear()
