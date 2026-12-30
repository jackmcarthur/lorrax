"""From the deck to the force files: the weights of the carriers, the two energies, the output."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.log import get_logger
from common.units import BOHR_TO_ANG, RYD_TO_EV

log = get_logger(__name__)
#: Difference (eV) between the exciton energy here and in the BSE run from which on the latter had other band energies.
_OTHER_ENERGIES = 0.2
#: With stored bands that end lower (eV above the valence edge) the closure can miss more than 2 % of the E_c force.
_LOWEST_EDGE = 45.0
#: Largest sum of the forces over the atoms, as a share of their size, that still fits an error of about 2 %.
_NET_FORCE = 0.05


def forces_enabled(config) -> bool:
    group = getattr(config, "forces", None)
    return group is not None and (group.rpa or bool(group.density_file))


def exciton_weights(amplitude, n_occ: int) -> np.ndarray:
    """``p`` ``(n_k, n)`` of ``sum A[k, c, v] |v k -> c k>``: electrons ``sum_v |A|^2``, holes ``-sum_c |A|^2``.

    Both bands of ``A`` ascend and its valence bands end at the highest occupied one.
    """
    share = np.abs(np.asarray(amplitude)) ** 2
    share = share / share.sum()
    n_k, n_c, n_v = share.shape
    p = np.zeros((n_k, n_occ + n_c))
    p[:, n_occ:] = share.sum(axis=2)
    p[:, n_occ - n_v:n_occ] = -share.sum(axis=1)
    return p


def without_small(p, share: float = 2.0e-3) -> np.ndarray:
    """``p`` without the smallest weights of either sign, up to ``share`` of their sum, which the others keep.

    An eigenvector gives every band of its window some weight, and one state deep inside the bands decides
    which quadrature all of them need.
    """
    out = np.zeros(np.shape(p))
    for sign in (1.0, -1.0):
        part = np.maximum(sign * np.asarray(p), 0.0)
        if part.any():
            rising = np.sort(part, axis=None)
            idx = min(int(np.searchsorted(np.cumsum(rising), share * part.sum(), side="right")), len(rising) - 1)
            least = rising[idx]
            kept = np.where(part >= (1.0 - 1.0e-3) * least, part, 0.0)     # equal ones stay together
            out += sign * kept * part.sum() / kept.sum()
    return out


def read_weights(path: str, state: int, *, n_occ: int, k_crys, energy, mesh) -> tuple:
    """``(p (n_k, n), its name)`` in the order ``k_crys`` of the full zone, even among degenerate bands."""
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from ..degen_average import TOL_DEGENERACY_RY, average_within_degenerate_sets

    def read():
        with open_h5_settled(path, "r") as f:
            if "exciton_data" in f:
                if f["exciton_header"].attrs.get("transition_basis", "") == "qp_rotations":
                    raise ValueError(
                        f"GATE gw_density_file: got: {path} with amplitudes between quasiparticle states "
                        "(qp_rotations_file); want: between DFT bands; why: p counts the states of the WFN; "
                        "fix: write 'density' (n_k, n) between DFT bands.")
                return None
            if "density" not in f:
                raise ValueError(
                    f"GATE gw_density_file: got: {path} without a dataset 'density' or 'exciton_data'; want: "
                    "one of them; why: it holds the weights of the bands; fix: write 'density' (n_k, n), or "
                    "name an eigenvectors.h5.")
            return np.asarray(f["density"][()]), np.asarray(f["kpts"][()]) if "kpts" in f else None
    found = rank0_read_payload(path, stage="forces.density", read=read, mesh=mesh)
    if found is not None:
        (p, k), name = found, "weights"
        if p.ndim == 3:                                             # a matrix between bands: its diagonal
            p = np.einsum("knn->kn", p)
        p = np.real(p)
    else:
        from bse.absorption_common import load_eigenvectors_h5
        omega, a, params = load_eigenvectors_h5(path, state_slice=(state - 1, state), mesh=mesh)
        p, k = exciton_weights(np.asarray(a)[0], n_occ), params["kpts"]
        name = f"exciton {state} at {float(omega[0]) * RYD_TO_EV:.4f} eV"
    from common.kpoint_utils import match_kpoints_periodic
    if len(p) != len(k_crys):
        raise ValueError(
            f"GATE gw_density_file: got: {len(p)} k points in {path} that are not the {len(k_crys)} of the "
            "WFN's full zone; want: the same grid; why: every state has its own weight; fix: rebuild the "
            "file with this WFN.")
    if k is not None:
        try:
            order, _ = match_kpoints_periodic(
                np.asarray(k_crys, float), np.asarray(k, float).reshape(-1, 3),
                sign=-1, tol=1.0e-5, require_bijection=True,
            )
        except ValueError:
            raise ValueError(
                f"GATE gw_density_file: got: {len(p)} k points in {path} that are not the {len(k_crys)} of the "
                "WFN's full zone; want: the same grid; why: every state has its own weight; fix: rebuild the "
                "file with this WFN.") from None
        p = p[order]
    energy = np.asarray(energy)
    _refuse_empty_weights(p, path)
    stop = p.shape[1]                                               # up to the end of a degenerate set
    while stop < energy.shape[1] and np.any(energy[:, stop] - energy[:, stop - 1] < TOL_DEGENERACY_RY):
        stop += 1
    p = np.pad(p, ((0, 0), (0, stop - p.shape[1])))
    even = average_within_degenerate_sets(p, energy[:, :stop], TOL_DEGENERACY_RY)
    _refuse_empty_weights(even, path)
    if np.abs(even - p).max() > 1.0e-3 * np.abs(p).max():
        log.warning("gw_density_file treats degenerate bands differently; only the slope of all of them "
                    "together is defined, so they get the same weight")
    return even, name


def write_forces(path: str, wfn, columns: dict, header) -> None:
    """``columns``: forces ``(n_at, 3)`` in Ry / bohr by name, side by side as eV / Angstrom."""
    from common.collectives import rank0_transaction
    from common.provenance import provenance_header
    from common.sanity import refuse_nonfinite
    from file_io.tangential_store import atomic_write_text
    table = np.concatenate(list(columns.values()), axis=1) * RYD_TO_EV / BOHR_TO_ANG
    refuse_nonfinite(path, table)
    rows = [provenance_header().rstrip("\n"), *(f"# {line}" for line in header),
            "# atom    Z" + "".join(f"{name + ' (x, y, z)':>45s}" for name in columns)]
    rows += [f"{i + 1:6d} {int(z):4d}" + "".join(f" {x:14.6f}" for x in f)
             for i, (z, f) in enumerate(zip(np.asarray(wfn.atom_types), table))]
    rank0_transaction(path, stage="forces.write",
                      write=lambda: atomic_write_text(Path(path), "\n".join(rows) + "\n"))
    log.info(f"  wrote {path}")


def run_forces(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy,
               return_handoff: bool = False, handoff_defer_frame: bool = False):
    """What the deck asks for; the gradients (Ry / bohr) by name.

    When ``return_handoff=True``, returns ``(out, handoff)`` where ``handoff`` is a
    :class:`gw.band_tail.BandTailHandoff` owning the reusable ground-state crystal,
    frame, fields, and moments for :func:`gw.band_tail.build_band_tail`.
    """
    from .._bank_quadrature import response_weights
    from .energies import (
        Workspace, carrier_energy, exchange_minus_xc, rpa_and_carrier_energies, rpa_correlation)
    from .kernel import read_kernel
    from .preparation import Preparation
    from .active import States
    group, out, carriers, kernel, states, name = config.forces, {}, None, None, None, ""
    base = Path(getattr(config, "input_dir", None) or ".")
    if group.density_file:
        from .quadrature import REACH
        energy, f, *_ = response_weights(wfns, meta)
        n_occ_d = int(np.flatnonzero((f > 0.5).any(axis=0)).max()) + 1
        path, k_crys = str(base / group.density_file), np.asarray(wfn.kvecs(k="full_bz"), float)
        carriers, name = read_weights(
            path, group.density_state, n_occ=n_occ_d, k_crys=k_crys, energy=energy, mesh=mesh_xy)
        kernel = read_kernel(path, k_crys, mesh_xy)
        if kernel is not None:
            _refuse_split_kernel_window(kernel, energy)
        e_arr = np.asarray(energy, dtype=np.float64)
        top_ry = float(e_arr[:, :n_occ_d].max())
        gap = float((e_arr[:, n_occ_d:] - top_ry).min()) if n_occ_d < e_arr.shape[1] else 0.0
        n_c = min(int(carriers.shape[1]), int(e_arr.shape[1]))
        if n_c > 0:
            c_sub = carriers[:, :n_c]
            e_rel = e_arr[:, :n_c] - top_ry
            max_depth = max(
                float(max(np.max(np.where(c_sub != 0.0, e_rel - gap, 0.0)), 0.0)),
                float(max(np.max(np.where(c_sub != 0.0, -e_rel, 0.0)), 0.0)),
            )
        else:
            max_depth = 0.0
        if kernel is None or carriers.shape[1] > e_arr.shape[1] or not (gap > 0.0 and max_depth <= REACH * gap):
            carriers = without_small(carriers)
        _refuse_empty_weights(carriers, path)
        if kernel is not None and kernel.rotation is not None:
            states = States.of(kernel, e_arr - top_ry)
            carriers = states.diagonal()
        _refuse_symmetry(wfn, sym, carriers)
        _refuse_unfitted(carriers, int(meta.b_id_3))
    prep = work = handoff = None
    try:
        prep_kw = (
            dict(keep_handoff=True, handoff_defer_frame=bool(handoff_defer_frame))
            if return_handoff else {}
        )
        prep = Preparation(wfns, wfn, meta, config, sym=sym, V_q=V_q, zeta_source=zeta_source, mesh_xy=mesh_xy,
                           carriers=carriers, states=states, **prep_kw)
        work = Workspace.of(prep, group.frequencies)
        note = (f"{prep.levels.n_stored} stored bands and the closure above them, {prep.n_mu} interpolation "
                f"points, {len(work.rule.nu)} frequencies, {len(work.rule.tau)} times")

        check_edge(float(prep.energy[:, -1].min()) * RYD_TO_EV)

        def gradient(label, slope, *, symmetrize: bool = True):
            with prep.fields_aside(), work.closure.aside():
                found = work.field.force(slope, symmetrize=symmetrize)
            prep.lap(f"response, {label}")
            check_net_force(label, 1000.0 * RYD_TO_EV * found)
            return found
        broadening = config.sigma.regularization_ev / RYD_TO_EV if carriers is not None else 0.0
        if group.rpa and carriers is not None:
            (e_c, rpa_slope), (parts, carrier_slope) = rpa_and_carrier_energies(
                work, broadening=broadening, kernel=kernel)
        elif group.rpa:
            e_c, rpa_slope = rpa_correlation(work)
            parts = carrier_slope = None
        elif carriers is not None:
            e_c = rpa_slope = None
            parts, carrier_slope = carrier_energy(work, broadening=broadening, kernel=kernel)
        else:
            e_c = rpa_slope = parts = carrier_slope = None
        if group.rpa:
            out["rpa_correlation"] = gradient("RPA correlation force", rpa_slope)
            del rpa_slope
            e_x, slope = exchange_minus_xc(work)
            out["rpa_exchange"] = gradient("force of E_x - E_xc", slope)
            out["rpa"] = out["rpa_correlation"] + out["rpa_exchange"]
            write_forces(str(base / "rpa_forces.dat"), wfn, {
                "to add to the DFT forces": -out["rpa"], "of E_x - E_xc[DFT]": -out["rpa_exchange"],
                "of E_c[RPA]": -out["rpa_correlation"]}, (
                "Forces of the RPA energy at the PBE orbitals, eV/Angstrom: E_DFT - E_xc + E_x + E_c.",
                "Not in the file: the forces of the DFT run itself.",
                f"E_c = {e_c * RYD_TO_EV:.8f} eV per cell, E_x = {e_x * RYD_TO_EV:.8f} eV without its "
                "q + G = 0 term", "The cell around q = 0, for E_x and E_c together, "
                + (f"is in E_c: {prep.receipt['cell_energy_ev']:.7f} eV" if "cell_energy_ev" in prep.receipt
                   else "is left out: head_correction = off"),
                *([f"The DFT run had other local potentials: {prep.receipt['start_ev']:.8f} eV per cell to add to its "
                   "energy"] if work.field.other is not None else []), note))
        if carriers is not None:
            total = sum(parts.values())
            if kernel is not None:
                name = f"excitons of mean energy {kernel.omega * RYD_TO_EV:.5f} eV"
                log.info(f"  excitons: {total * RYD_TO_EV:.5f} eV here, {kernel.omega * RYD_TO_EV:.5f} eV in the BSE run")
                if abs(total - kernel.omega) * RYD_TO_EV > _OTHER_ENERGIES:
                    log.warning("gw_density_file: the exciton energy here is not that of the BSE run.  If that run had neither "
                                "eqp_corrections = eqp0.dat nor the qp_rotations_file of this GW run, its excitons are not "
                                "eigenstates here and the force is not the slope of their energy; else compare the parts in "
                                "the force file with those of the GW run")
            out["carriers"] = gradient("force of the carriers", carrier_slope, symmetrize=False)
            del carrier_slope
            write_forces(str(base / "gw_density_forces.dat"), wfn, {"force": -out["carriers"]}, (
                f"Minus the gradient of {'sum p_n E^GW_n' if kernel is None else 'the exciton energy'}, eV/Angstrom: "
                f"{name} of {group.density_file}",
                "Not in the file: " + ("the attraction of electron and hole, and " if kernel is None else "") + (
                    "the forces of the ground state."),
                "Energies count from the highest occupied state; the force is that of absolute energies.",
                ("Sums of p_n times " if kernel is None else "Its parts: ")
                + ", ".join(f"{k} {v * RYD_TO_EV:.6f}" for k, v in parts.items())
                + f"; together {total * RYD_TO_EV:.6f} eV" + (
                    "" if "head" in parts else ", without the terms of q + G = 0" if kernel is None
                    else "; the terms of q + G = 0 cancel"), note))
        seconds = prep.receipt["seconds"]
        log.info("  forces, seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in seconds.items() if v >= 0.5))
        out["receipt"] = prep.receipt
        if return_handoff:
            handoff = prep.extract_handoff()
            return out, handoff
        return out
    except BaseException:
        if handoff is not None:
            handoff.release()
        raise
    finally:
        if work is not None:
            work.release()
        if prep is not None and hasattr(prep, "release"):
            prep.release()


def check_edge(edge: float) -> None:
    """Says where the stored bands end; ``edge`` in eV above the valence edge."""
    log.info(f"  stored bands up to {edge:.1f} eV above the valence edge")
    if edge < _LOWEST_EDGE:
        log.warning(
            f"forces: the stored bands end {edge:.0f} eV above the valence edge, and the force of E_c can be more than "
            "2 % off; raise number_bands to about 55 eV and choose the interpolation points for these bands")


def check_net_force(label: str, force) -> None:
    """Forces ``(n_at, 3)`` in meV/bohr cancel over the atoms.  Symmetry can hide an error; a large sum shows one.

    Independent errors of the atoms add up to a sum that grows with the root of their number, so it is divided by it.
    """
    size, net = float(np.sqrt(np.mean(force**2))), float(np.sqrt(np.mean(force.sum(axis=0)**2) / len(force)))
    log.info(f"  {label}: largest component {np.abs(force).max():.2f} meV/bohr, sum over the atoms "
             f"{np.abs(force.sum(axis=0)).max():.3f}, an error per atom of {100.0 * net / max(size, 1.0e-12):.1f} %")
    if size > 1.0 and net > _NET_FORCE * size:
        log.warning(
            f"forces: the {label} does not sum to zero over the atoms, an error per atom of {100.0 * net / size:.0f} %; "
            "choose the interpolation points for the stored bands of this run, or with a smaller tolerance")


def _refuse_split_kernel_window(kernel, energy) -> None:
    """Fail closed if BSE kernel window ``[first, stop)`` splits a degenerate multiplet at any k."""
    from ..degen_average import TOL_DEGENERACY_RY
    e = np.asarray(energy, dtype=np.float64)
    first, stop, n_b = int(kernel.first), int(kernel.stop), int(e.shape[1])
    split_lo = 0 < first < n_b and bool(np.any(np.abs(e[:, first] - e[:, first - 1]) < TOL_DEGENERACY_RY))
    split_hi = 0 < stop < n_b and bool(np.any(np.abs(e[:, stop] - e[:, stop - 1]) < TOL_DEGENERACY_RY))
    if split_lo or split_hi:
        raise ValueError(
            f"GATE exciton_gradient_orbitals: got: BSE window [{first}, {stop}) splitting a degenerate "
            f"multiplet (within {TOL_DEGENERACY_RY:.1e} Ry); want: multiplet-closed BSE window; why: "
            "exciton slopes across a split degenerate multiplet mix omitted partners and are gauge-dependent; "
            "fix: align BSE nval/ncond to closed degenerate multiplet boundaries.")


def _refuse_empty_weights(p, path: str) -> None:
    """Fail closed with ``GATE gw_density_file`` on all-zero or non-finite carrier weights."""
    arr = np.asarray(p)
    if not np.isfinite(arr).all() or not np.any(arr):
        raise ValueError(
            f"GATE gw_density_file: got: all-zero or non-finite weights in {path}; want: finite weights with at "
            "least one nonzero band entry; why: an empty density defines no carrier state and leaves band windows "
            "and norms undefined; fix: write nonzero weights in 'density' or choose a populated exciton state.")


def _refuse_unfitted(p, fitted: int) -> None:
    """Interpolation vectors are fitted to pairs of any stored band with the lowest ``fitted``, up to Sigma's window."""
    _refuse_empty_weights(p, "<weights>")
    stop = int(np.flatnonzero(np.any(p, axis=0)).max()) + 1
    if stop > fitted:
        raise ValueError(
            f"GATE gw_density_window: got: weights up to band {stop}; want: none above band {fitted}, the last one of "
            "Sigma's window; why: the interpolation vectors were not fitted to pairs with higher bands; fix: a larger "
            "ncond in the whole chain, or no weights up there.")


def _refuse_symmetry(wfn, sym, p) -> None:
    """The q points of the wedge stand for all: true for weights without crystal symmetry, even in time."""
    if int(sym.nk_tot) == len(np.asarray(sym.q_irr_full_idx)):
        return
    from .preparation import uneven_in_time
    odd = uneven_in_time(wfn, p)
    if int(wfn.ntran) != 1 or odd > 1.0e-6:
        raise ValueError(
            f"GATE gw_density_symmetry: got: {int(wfn.ntran)} symmetry operations in the WFN, weights "
            f"{odd:.0e} odd in time; want: no crystal symmetry and even weights; why: q points that symmetry "
            "relates act differently on a single state; fix: a WFN made with nosym and noinv.")
