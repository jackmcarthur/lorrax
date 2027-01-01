"""From the deck to the force files: the weights of the carriers, the two energies, the output."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, is_dataclass, replace
import inspect
from pathlib import Path
import time
from typing import Any, Sequence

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


def _accepts_kwarg(fn, name: str) -> bool:
    """True when ``fn`` (or its ``__init__`` if a class) accepts keyword argument ``name`` or ``**kwargs``."""
    target = fn.__init__ if isinstance(fn, type) else fn
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _check_energy_pseudos(config, wfn, mesh_xy) -> None:
    """``GATE forces_energy_pseudos``: fail closed on missing/incomplete ``energy_pseudo_dir`` (no fallback)."""
    energy_pseudos = str(getattr(getattr(config, "forces", None), "energy_pseudos", "") or "").strip()
    if not energy_pseudos or wfn is None or not hasattr(wfn, "atom_types"):
        return
    from psp.pseudos import load_pseudopotentials_agreed, symbol_to_Z
    base = str(getattr(config, "input_dir", None) or ".")
    ep_dir = str(Path(base) / energy_pseudos)
    found, _ = load_pseudopotentials_agreed(ep_dir, base, mesh=mesh_xy, allow_fallback=False)
    present_z = {int(z) for z in np.asarray(wfn.atom_types).ravel()}
    found_z = {symbol_to_Z(sym_name) for sym_name in (found or {})}
    missing_z = sorted(present_z - found_z)
    if not found or missing_z:
        raise ValueError(
            f"GATE forces_energy_pseudos: got: energy_pseudo_dir = {energy_pseudos!r} "
            f"(resolved {ep_dir!r}) loaded elements {sorted(found or {})} "
            f"(missing atomic numbers {missing_z}); "
            f"want: UPF files directly in {ep_dir!r} covering all WFN elements {sorted(present_z)}; "
            "why: falling back to the DFT pseudopotential directory would silently cancel the "
            "energy_pseudo_dir difference; "
            "fix: point energy_pseudo_dir to a directory containing UPF files for every WFN element."
        )


def forces_enabled(config) -> bool:
    group = getattr(config, "forces", None)
    return group is not None and (
        bool(group.rpa)
        or bool(getattr(group, "density_file", ""))
        or bool(getattr(group, "density_files", ()))
    )


@dataclass(frozen=True)
class ForceStateSpec:
    """One carrier or exciton state resolved from the deck for :class:`ForceSession`."""

    name: str
    carriers: np.ndarray
    kind: str = "carriers"
    description: str = ""
    kernel: object = None
    states: object = None
    source_file: str = ""
    density_state: int | None = None
    bse_omega_ry: float | None = None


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


def _prune_block(block: np.ndarray, share: float) -> np.ndarray:
    """Prune the smallest weights of each sign in ``block`` up to ``share`` of that sign's sum."""
    out = np.zeros_like(block, dtype=np.float64)
    for sign in (1.0, -1.0):
        part = np.maximum(sign * block, 0.0)
        if part.any():
            rising = np.sort(part, axis=None)
            idx = min(int(np.searchsorted(np.cumsum(rising), share * part.sum(), side="right")), len(rising) - 1)
            least = rising[idx]
            kept = np.where(part >= (1.0 - 1.0e-3) * least, part, 0.0)     # equal ones stay together
            out += sign * kept * (part.sum() / kept.sum())
    return out


def without_small(p, share: float = 2.0e-3, *, n_occ: int | None = None) -> np.ndarray:
    """``p`` without the smallest weights of either sign, up to ``share`` of their sum, which the others keep.

    An eigenvector gives every band of its window some weight, and one state deep inside the bands decides
    which quadrature all of them need.  When ``n_occ`` is provided, valence (``:n_occ``) and conduction
    (``n_occ:``) are pruned and renormalized separately (keeping the sign split inside each half) so signed
    carrier differences conserve electron and hole numbers independently.
    """
    arr = np.asarray(p, dtype=np.float64)
    if n_occ is None or arr.ndim < 2:
        return _prune_block(arr, share)
    cut = max(0, min(int(n_occ), int(arr.shape[1])))
    out = np.zeros_like(arr, dtype=np.float64)
    if cut > 0:
        out[:, :cut] = _prune_block(arr[:, :cut], share)
    if cut < arr.shape[1]:
        out[:, cut:] = _prune_block(arr[:, cut:], share)
    return out


def _shallow(p, energy, n_occ: int) -> bool:
    """True if no state with a weight lies so deep that it can emit an excitation; ``energy`` (Ry) from the valence edge."""
    from .quadrature import REACH
    n = min(int(np.shape(p)[1]), int(energy.shape[1]))
    if n_occ >= energy.shape[1] or n < np.shape(p)[1]:
        return False
    gap, held, e = float(energy[:, n_occ:].min()), np.asarray(p)[:, :n] != 0.0, energy[:, :n]
    return gap > 0.0 and float(np.max(np.where(held, np.maximum(e - gap, -e), 0.0))) <= REACH * gap


def _normalize_weights_array(
    p_in, k_in, *, path: str, k_crys, energy, has_kernel: bool = False, has_rotation: bool = False,
) -> np.ndarray:
    """Align ``p_in`` to ``k_crys`` and enforce multiplet degeneracy averaging/checks."""
    from common.kpoint_utils import match_kpoints_periodic
    from ..degen_average import TOL_DEGENERACY_RY, average_within_degenerate_sets

    p = np.asarray(p_in)
    if p.ndim == 3:
        p = np.einsum("knn->kn", p)
    p = np.real(p).astype(np.float64, copy=False)
    if len(p) != len(k_crys):
        raise ValueError(
            f"GATE gw_density_file: got: {len(p)} k points in {path} that are not the {len(k_crys)} of the "
            "WFN's full zone; want: the same grid; why: every state has its own weight; fix: rebuild the "
            "file with this WFN.")
    if k_in is not None:
        try:
            order, _ = match_kpoints_periodic(
                np.asarray(k_crys, float), np.asarray(k_in, float).reshape(-1, 3),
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
    if has_kernel:
        if has_rotation:
            return p
        # Exciton gradient files carry a coupled density_matrix: never silently average p independently
        # of kernel.density_matrix. Verify p does not split a degenerate DFT multiplet and keep p exact.
        e_sub = energy[:, :p.shape[1]]
        even_k = average_within_degenerate_sets(p, e_sub, TOL_DEGENERACY_RY)
        p_scale = max(float(np.abs(p).max()), 1.0e-30)
        split_tail = (
            p.shape[1] < energy.shape[1]
            and bool(np.any(np.abs(energy[:, p.shape[1]] - energy[:, p.shape[1] - 1]) < TOL_DEGENERACY_RY))
            and bool(np.any(np.abs(p[:, p.shape[1] - 1]) > 1.0e-12 * p_scale))
        )
        if split_tail or float(np.abs(even_k - p).max()) > 1.0e-3 * p_scale:
            raise ValueError(
                f"GATE exciton_weights_degeneracy: got: {path} splits a degenerate DFT multiplet "
                f"(within {TOL_DEGENERACY_RY:.1e} Ry); want: uniform exciton weights across degenerate "
                "DFT bands; why: silently averaging p would desynchronize GW weights from "
                "kernel.density_matrix; fix: assign equal exciton_weights to every member of the "
                "degenerate exciton multiplet and align BSE nval/ncond to closed multiplets.")
        return p
    stop = p.shape[1]                                               # up to the end of a degenerate set
    while stop < energy.shape[1] and np.any(energy[:, stop] - energy[:, stop - 1] < TOL_DEGENERACY_RY):
        stop += 1
    p = np.pad(p, ((0, 0), (0, stop - p.shape[1])))
    even = average_within_degenerate_sets(p, energy[:, :stop], TOL_DEGENERACY_RY)
    _refuse_empty_weights(even, path)
    if np.abs(even - p).max() > 1.0e-3 * np.abs(p).max():
        log.warning("gw_density_file treats degenerate bands differently; only the slope of all of them "
                    "together is defined, so they get the same weight")
    return even


def read_weights(path: str, state: int, *, n_occ: int, k_crys, energy, mesh) -> tuple:
    """``(p (n_k, n), its name)`` in the order ``k_crys`` of the full zone, even among degenerate bands."""
    from file_io.commit_state import assert_committed, open_h5_settled, rank0_read_payload

    def read():
        with open_h5_settled(path, "r") as f:
            assert_committed(f, path=path)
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
            return (
                np.asarray(f["density"][()]),
                np.asarray(f["kpts"][()]) if "kpts" in f else None,
                "pair_distribution" in f,
                "rotation" in f,
            )
    found = rank0_read_payload(path, stage="forces.density", read=read, mesh=mesh)
    has_kernel = has_rotation = False
    if found is not None:
        (p, k, has_kernel, has_rotation), name = found, "weights"
    else:
        from bse.absorption_common import load_eigenvectors_h5
        omega, a, params = load_eigenvectors_h5(path, state_slice=(state - 1, state), mesh=mesh)
        p, k = exciton_weights(np.asarray(a)[0], n_occ), params["kpts"]
        name = f"exciton {state} at {float(omega[0]) * RYD_TO_EV:.4f} eV"
    p_norm = _normalize_weights_array(
        p, k, path=path, k_crys=k_crys, energy=energy, has_kernel=has_kernel, has_rotation=has_rotation,
    )
    return p_norm, name


def _probe_density_file(path: str, *, mesh) -> tuple[str, Any]:
    """Rank-0-broadcast probe distinguishing multi-state ``/states/<label>/density``, ``eigenvectors.h5``, and single."""
    import h5py
    from file_io.commit_state import assert_committed, open_h5_settled, rank0_read_payload

    def _read():
        with open_h5_settled(path, "r") as f:
            assert_committed(f, path=path)
            if "states" in f and isinstance(f["states"], h5py.Group) and "density" not in f and "exciton_data" not in f:
                root_k = np.asarray(f["kpts"][()]) if "kpts" in f else None
                entries = []
                for lbl in sorted(f["states"].keys()):
                    sg = f["states"][lbl]
                    if not isinstance(sg, h5py.Group) or "density" not in sg:
                        continue
                    k_lbl = np.asarray(sg["kpts"][()]) if "kpts" in sg else root_k
                    desc = str(sg.attrs.get("description", f"state {lbl}"))
                    entries.append((str(lbl), np.asarray(sg["density"][()]), k_lbl, desc))
                if not entries:
                    raise ValueError(
                        f"GATE gw_density_file: got: {path} with /states group but no /states/<label>/density datasets; "
                        "want: at least one /states/<label>/density dataset; why: each subgroup defines a carrier state; "
                        "fix: write /states/<label>/density (n_k, n) datasets."
                    )
                return ("multi_states", entries)
            if "exciton_data" in f:
                return ("eigenvectors", None)
            return ("single", None)

    return rank0_read_payload(path, stage="forces.density.probe", read=_read, mesh=mesh)


def _disambiguate_file_stems(raw_files: Sequence[str]) -> list[str]:
    """Disambiguate colliding file stems across ``multi_file`` via parent directory or 1-based index."""
    stems = [Path(f).stem for f in raw_files]
    stem_counts = Counter(stems)
    cands: list[str] = []
    for idx, (raw_f, stem) in enumerate(zip(raw_files, stems)):
        if stem_counts[stem] == 1:
            cands.append(stem)
        else:
            parent = Path(raw_f).parent.name
            if parent and parent not in (".", ".."):
                cands.append(f"{parent}_{stem}")
            else:
                cands.append(f"{stem}_{idx + 1}")
    cand_counts = Counter(cands)
    out: list[str] = []
    used: set[str] = set()
    for idx, (stem, cand) in enumerate(zip(stems, cands)):
        chosen = cand
        if cand_counts[cand] > 1 and stem_counts[stem] > 1:
            chosen = f"{stem}_{idx + 1}"
        if chosen in used:
            suffix = idx + 1
            while f"{stem}_{suffix}" in used:
                suffix += 1
            chosen = f"{stem}_{suffix}"
        used.add(chosen)
        out.append(chosen)
    return out


def resolve_state_specs(config, wfns, wfn, meta, sym, *, mesh_xy) -> list[ForceStateSpec]:
    """Resolve all carrier/exciton states declared in ``config.forces`` into validated :class:`ForceStateSpec`s."""
    from file_io.forces_output import sanitize_state_name
    from .._bank_quadrature import response_weights
    from ..gw_config import _parse_density_files
    from .active import States
    from .kernel import read_kernel

    group = config.forces
    raw_files = tuple(getattr(group, "density_files", ()) or ())
    if not raw_files and getattr(group, "density_file", ""):
        raw_files = _parse_density_files(group.density_file)
    if not raw_files:
        return []
    raw_states = tuple(getattr(group, "density_states", ()) or (int(getattr(group, "density_state", 1)),))
    base = Path(getattr(config, "input_dir", None) or ".")

    rw = response_weights(wfns, meta)
    energy, f = rw[0], rw[1]
    census = rw[4] if len(rw) >= 5 and isinstance(rw[4], dict) else None
    e_arr = np.asarray(energy, dtype=np.float64)
    n_occ_d = int(np.flatnonzero((f > 0.5).any(axis=0)).max()) + 1
    top_ry = float(e_arr[:, :n_occ_d].max())
    k_crys = np.asarray(wfn.kvecs(k="full_bz"), float)

    n_stored_candidates = [int(e_arr.shape[1])]
    if census is not None and census.get("band_stop") is not None:
        n_stored_candidates.append(int(census["band_stop"]))
    for attr in ("b_id_4_chi_user", "b_id_4_user", "b_id_4"):
        val = getattr(meta, attr, None)
        if val is not None and int(val) > 0:
            n_stored_candidates.append(int(val))
    n_fitted = min(int(meta.b_id_3), min(n_stored_candidates))

    specs: list[ForceStateSpec] = []
    seen_names: list[str] = []
    multi_file = len(raw_files) > 1
    file_stems = _disambiguate_file_stems(raw_files)

    from file_io.commit_state import agreed_path_exists

    for raw_f, stem in zip(raw_files, file_stems):
        path = str(base / raw_f)
        if agreed_path_exists(path, is_file=True, mesh=mesh_xy):
            kind_tag, payload = _probe_density_file(path, mesh=mesh_xy)
        else:
            kind_tag, payload = "single", None
        if kind_tag != "eigenvectors" and len(raw_states) > 1:
            raise ValueError(
                f"GATE forces_values: got: gw_density_state = {list(raw_states)} with non-eigenvectors "
                f"file {raw_f!r} (kind={kind_tag}); want: a single default state for density / "
                "exciton_gradient / multi-state HDF5 files; why: gw_density_state indexes eigenvectors.h5 "
                "roots only and extra states would otherwise be ignored; "
                "fix: remove extra gw_density_state entries or supply an eigenvectors.h5 file."
            )
        if kind_tag == "multi_states":
            for lbl, p_raw, k_raw, desc in payload:
                clean = sanitize_state_name(lbl, allow_rpa=False, existing=seen_names)
                seen_names.append(clean)
                p = _normalize_weights_array(p_raw, k_raw, path=path, k_crys=k_crys, energy=energy)
                p = without_small(p, n_occ=n_occ_d)
                _refuse_empty_weights(p, path)
                _refuse_symmetry(wfn, sym, p, energy=energy)
                _refuse_unfitted(p, n_fitted)
                specs.append(ForceStateSpec(
                    name=clean, carriers=p, kind="carriers", description=desc, source_file=str(raw_f),
                ))
        elif kind_tag == "eigenvectors":
            for st_id in raw_states:
                p, desc = read_weights(path, int(st_id), n_occ=n_occ_d, k_crys=k_crys, energy=energy, mesh=mesh_xy)
                p = without_small(p, n_occ=n_occ_d)
                _refuse_empty_weights(p, path)
                _refuse_symmetry(wfn, sym, p, energy=energy)
                _refuse_unfitted(p, n_fitted)
                raw_name = f"{stem}_exciton_{int(st_id)}" if multi_file else f"exciton_{int(st_id)}"
                clean = sanitize_state_name(raw_name, allow_rpa=False, existing=seen_names)
                seen_names.append(clean)
                specs.append(ForceStateSpec(
                    name=clean, carriers=p, kind="exciton", description=desc,
                    source_file=str(raw_f), density_state=int(st_id),
                ))
        else:
            st_id0 = int(raw_states[0])
            p, desc = read_weights(path, st_id0, n_occ=n_occ_d, k_crys=k_crys, energy=energy, mesh=mesh_xy)
            kernel = read_kernel(path, k_crys, mesh_xy)
            states = None
            if kernel is not None:
                if kernel.rotation is not None:
                    rot_first = int(kernel.rotation_first)
                    rot_stop = rot_first + int(kernel.rotation.shape[1])
                    _refuse_split_kernel_window(kernel, energy, first=rot_first, stop=rot_stop)
                    states = (
                        States.of(kernel, e_arr - top_ry, mesh=mesh_xy)
                        if _accepts_kwarg(States.of, "mesh")
                        else States.of(kernel, e_arr - top_ry)
                    )
                    p = states.diagonal()
                else:
                    _refuse_split_kernel_window(kernel, energy)
                    _refuse_split_kernel_degeneracy(kernel, energy)
                    if not _shallow(p, e_arr - top_ry, n_occ_d):    # one small weight deep in the bands decides the quadrature of all
                        p = without_small(p, n_occ=n_occ_d)
            else:
                p = without_small(p, n_occ=n_occ_d)
            _refuse_empty_weights(p, path)
            _refuse_symmetry(wfn, sym, p, energy=energy)
            _refuse_unfitted(p, n_fitted)
            if multi_file:
                raw_name = stem
            elif kernel is not None:
                ew = getattr(kernel, "exciton_weights", None)
                nz = np.flatnonzero(np.asarray(ew, dtype=np.float64) > 0.0) if ew is not None else np.array([], int)
                raw_name = f"exciton_{int(nz[0]) + 1}" if nz.size == 1 else "exciton"
            else:
                raw_name = "carriers"
            clean = sanitize_state_name(raw_name, allow_rpa=False, existing=seen_names)
            seen_names.append(clean)
            specs.append(ForceStateSpec(
                name=clean,
                carriers=p,
                kind=("exciton" if kernel is not None else "carriers"),
                description=(f"excitons of mean energy {kernel.omega * RYD_TO_EV:.5f} eV" if kernel is not None else desc),
                kernel=kernel,
                states=states,
                source_file=str(raw_f),
                density_state=(None if kernel is not None else st_id0),
                bse_omega_ry=(float(kernel.omega) if kernel is not None else None),
            ))
    return specs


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


def _spec_max_depth(spec: ForceStateSpec, energy: np.ndarray, gap: float) -> float:
    if spec.states is not None:
        return float(max(spec.states.depth(gap)))
    p = np.zeros(energy.shape, dtype=np.float64)
    n = min(energy.shape[1], spec.carriers.shape[1])
    p[:, :n] = spec.carriers[:, :n]
    return float(max(
        float(max(np.max(np.where(p != 0.0, energy - gap, 0.0)), 0.0)),
        float(max(np.max(np.where(p != 0.0, -energy, 0.0)), 0.0)),
    ))


def _snapshot_receipt(receipt: dict) -> tuple[int, int, int, int]:
    above = receipt.get("steps_above")
    n_above = len(above) if isinstance(above, (list, tuple)) else (1 if "steps_above" in receipt else 0)
    return (
        len(receipt.get("response_steps", ())),
        len(receipt.get("steps_border", ())),
        len(receipt.get("closure_error", ())),
        n_above,
    )


def _extract_state_diag(
    receipt: dict,
    before: tuple[int, ...],
    *,
    after: tuple[int, ...] | None = None,
    resp_slice: tuple[int, int] | None = None,
    wall_s: float,
    include_above: bool = False,
) -> dict[str, Any]:
    r0, b0, c0 = before[0], before[1], before[2]
    a0 = before[3] if len(before) > 3 else 0
    r1 = after[0] if after is not None else None
    b1 = after[1] if after is not None else None
    c1 = after[2] if after is not None else None
    a1 = (after[3] if len(after) > 3 else None) if after is not None else None
    rs0, rs1 = (r0, r1) if resp_slice is None else resp_slice
    diag: dict[str, Any] = {"wall_s": float(wall_s)}
    resp_steps = receipt.get("response_steps", ())[rs0:rs1]
    resp_res = receipt.get("response_residuals", ())[rs0:rs1]
    if resp_steps:
        diag["cg_response_steps"] = int(sum(int(s) for s in resp_steps))
    if resp_res:
        diag["cg_response_residual"] = float(max(float(r) for r in resp_res))
    bord_steps = receipt.get("steps_border", ())[b0:b1]
    bord_res = receipt.get("border_residuals", ())[b0:b1]
    if bord_steps:
        diag["cg_border_steps"] = int(sum(int(s) for s in bord_steps))
    if bord_res:
        diag["cg_border_residual"] = float(max(float(r) for r in bord_res))
    if include_above and "steps_above" in receipt:
        raw_above = receipt["steps_above"]
        if isinstance(raw_above, (list, tuple)):
            ab_steps = raw_above[a0:a1]
            if ab_steps:
                diag["cg_above_steps"] = int(sum(int(s) for s in ab_steps))
            raw_ares = receipt.get("above_residual", ())
            ab_res = raw_ares[a0:a1] if isinstance(raw_ares, (list, tuple)) else ()
            if ab_res:
                diag["cg_above_residual"] = float(max(float(r) for r in ab_res))
        else:
            diag["cg_above_steps"] = int(raw_above)
            if "above_residual" in receipt:
                diag["cg_above_residual"] = float(receipt["above_residual"])
    clos_errs = receipt.get("closure_error", ())[c0:c1]
    if clos_errs:
        diag["closure_error"] = float(max(float(e) for e in clos_errs))
    return diag


def _build_run_metadata(prep, work, config, *, wfn, meta) -> Any:
    from file_io.forces_output import ForceRunMetadata

    rule = getattr(work, "rule", None)
    nu = np.asarray(getattr(rule, "nu", ()), dtype=np.float64) if rule is not None else np.zeros((0,), dtype=np.float64)
    nu_w = np.asarray(getattr(rule, "weight", ()), dtype=np.float64) if rule is not None else None
    tau = np.asarray(getattr(rule, "tau", ()), dtype=np.float64) if rule is not None else np.zeros((0,), dtype=np.float64)
    head_cfg = getattr(config, "head", None)
    raw_hc = getattr(head_cfg, "correction", "full") if head_cfg is not None else "full"
    hc_str = str(getattr(raw_hc, "value", raw_hc) or "full")
    paths = getattr(config, "paths", None)
    forces_cfg = getattr(config, "forces", None)
    receipt = getattr(prep, "receipt", {}) or {}
    levels = getattr(prep, "levels", None)
    edge_ry = float(getattr(levels, "edge_ry", 0.0))
    top_ry = float(getattr(levels, "top_ry", 0.0))
    energy = getattr(prep, "energy", None)
    stored_edge_ev = float(energy[:, -1].min()) * RYD_TO_EV if (energy is not None and np.size(energy)) else 0.0
    kgrid_src = getattr(meta, "kgrid", getattr(wfn, "kgrid", (1, 1, 1)))
    fft_src = getattr(meta, "fft_grid", getattr(wfn, "fft_grid", (1, 1, 1)))
    q_ids = getattr(prep, "qids", None)
    q_weights = getattr(prep, "q_weight", None)
    q_is_real = getattr(prep, "real", None)
    tail_mask = receipt.get("tail_kept_mask", None)
    return ForceRunMetadata(
        n_k=(int(len(energy)) if energy is not None else 0),
        n_q=int(getattr(prep, "n_q", 0)),
        n_occ=int(getattr(prep, "n_occ", 0)),
        n_stored=int(getattr(levels, "n_stored", 0)),
        n_mu=int(getattr(prep, "n_mu", 0)),
        n_nu=int(nu.size),
        n_tau=int(tau.size),
        kgrid=tuple(int(x) for x in list(kgrid_src)[:3]),
        fft_grid=tuple(int(x) for x in list(fft_src)[:3]),
        force_frequencies_requested=int(getattr(forces_cfg, "frequencies", 0) if forces_cfg is not None else 0),
        head_correction=hc_str,
        gap_ry=float(getattr(prep, "gap", 0.0)),
        vbm_ry=top_ry,
        stored_band_edge_ev=stored_edge_ev,
        frequency_error=float(getattr(rule, "frequency_error", 0.0)) if rule is not None else 0.0,
        time_fit_error=float(getattr(rule, "error", 0.0)) if rule is not None else 0.0,
        sigma_regularization_ev=float(getattr(getattr(config, "sigma", None), "regularization_ev", 0.0)),
        nlcc=bool(getattr(config, "nlcc", False)),
        level_shift=str(getattr(config, "level_shift", "") or ""),
        energy_pseudo_dir=str(getattr(forces_cfg, "energy_pseudos", "") or "") if forces_cfg is not None else "",
        start_potential_active=(getattr(getattr(work, "field", None), "other", None) is not None),
        wfn_file=str(getattr(paths, "wfn_file", "") or "") if paths is not None else "",
        centroids_file=str(getattr(paths, "centroids_file", "") or "") if paths is not None else "",
        host_gb_per_rank=float(receipt.get("host_gb_per_rank", 0.0)),
        q_ids=(None if q_ids is None else np.asarray(q_ids, dtype=np.int64)),
        q_weights=(None if q_weights is None else np.asarray(q_weights, dtype=np.float64)),
        q_is_real=(None if q_is_real is None else np.asarray(q_is_real, dtype=bool)),
        nu_ry=(nu if nu.size else None),
        nu_weights_ry=(nu_w if (nu_w is not None and nu_w.size) else None),
        tau_ry_inv=(tau if tau.size else None),
        edge_ry=edge_ry,
        tail_kept_mask=(None if tail_mask is None else np.asarray(tail_mask, dtype=bool)),
        band_tail_receipt={
            k: v for k, v in receipt.items()
            if k not in ("seconds", "tail_kept_mask", "cell_tensor",
                         "response_steps", "response_residuals", "steps_border", "border_residuals",
                         "steps_above", "above_residual", "closure_error")
        },
        timings_s=dict(receipt.get("seconds", {})),
    )


class ForceSession:
    """Context manager amortizing one :class:`Preparation` + :class:`Workspace` across RPA and M carrier states."""

    def __init__(
        self,
        wfns,
        wfn,
        meta,
        config,
        *,
        sym,
        V_q,
        zeta_source,
        mesh_xy,
        specs: Sequence[ForceStateSpec] = (),
        rpa: bool = False,
        frequencies: int = 0,
        return_handoff: bool = False,
        handoff_defer_frame: bool = False,
        allow_dynamic_states: bool = False,
    ):
        self.wfns, self.wfn, self.meta, self.config = wfns, wfn, meta, config
        self.sym, self.V_q, self.zeta_source, self.mesh_xy = sym, V_q, zeta_source, mesh_xy
        self.specs: tuple[ForceStateSpec, ...] = tuple(specs)
        self.rpa = bool(rpa)
        self.frequencies = int(frequencies)
        self.return_handoff = bool(return_handoff)
        self.handoff_defer_frame = bool(handoff_defer_frame)
        self.allow_dynamic_states = bool(allow_dynamic_states)
        self._carrier_reuse_enabled = False
        self.prep = None
        self.work = None
        self.note = ""
        self.records: list[Any] = []
        self.gradients: dict[str, np.ndarray] = {}

    def __enter__(self) -> "ForceSession":
        from . import energies as _energies, preparation as _prep_mod

        first_spec = self.specs[0] if self.specs else None
        multi_state = len(self.specs) > 1
        keep_reuse = bool(multi_state or self.allow_dynamic_states)
        self._carrier_reuse_enabled = keep_reuse
        _check_energy_pseudos(self.config, self.wfn, self.mesh_xy)
        prep_kw: dict[str, Any] = {}
        if self.return_handoff:
            prep_kw["keep_handoff"] = True
            prep_kw["handoff_defer_frame"] = bool(self.handoff_defer_frame)
        if keep_reuse and _accepts_kwarg(_prep_mod.Preparation, "keep_carrier_reuse"):
            prep_kw["keep_carrier_reuse"] = True
        try:
            self.prep = _prep_mod.Preparation(
                self.wfns, self.wfn, self.meta, self.config,
                sym=self.sym, V_q=self.V_q, zeta_source=self.zeta_source, mesh_xy=self.mesh_xy,
                carriers=(None if first_spec is None else first_spec.carriers),
                states=(None if first_spec is None else first_spec.states),
                **prep_kw,
            )
            work_kw: dict[str, Any] = {"kernel": (None if first_spec is None else first_spec.kernel)}
            if multi_state:
                from . import quadrature as _quad
                depths = [_spec_max_depth(sp, self.prep.energy, self.prep.gap) for sp in self.specs]
                work_kw["max_depth_override"] = max(depths)
                shallow_max = max((d for d in depths if d <= _quad.REACH * self.prep.gap), default=0.0)
                work_kw["closest_override"] = self.prep.gap - shallow_max
            self.work = _energies.Workspace.of(self.prep, self.frequencies, **work_kw)
            self.note = (
                f"{self.prep.levels.n_stored} stored bands and the closure above them, {self.prep.n_mu} interpolation "
                f"points, {len(self.work.rule.nu)} frequencies, {len(self.work.rule.tau)} times"
            )
            check_edge(float(self.prep.energy[:, -1].min()) * RYD_TO_EV)
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self) -> None:
        work, self.work = self.work, None
        prep, self.prep = self.prep, None
        if work is not None:
            work.release()
        if prep is not None and hasattr(prep, "release"):
            prep.release()

    def extract_handoff(self):
        return self.prep.extract_handoff()

    def _gradient(self, label: str, slope, *, symmetrize: bool = True) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        from .energies import _eval_field_force
        fields_cm = self.prep.fields_aside() if hasattr(self.prep, "fields_aside") else nullcontext()
        clos = getattr(self.work, "closure", None)
        clos_cm = clos.aside() if hasattr(clos, "aside") else nullcontext()
        with fields_cm, clos_cm:
            found, parts = _eval_field_force(self.work.field, slope, symmetrize=symmetrize, return_parts=True)
        self.prep.lap(f"response, {label}")
        check_net_force(label, 1000.0 * RYD_TO_EV * found)
        return found, parts

    def _record_rpa(
        self, e_c: float, rpa_slope, *, t0: float, snap: tuple[int, ...],
        snap_after: tuple[int, ...] | None = None,
        resp_start: int | None = None,
        extra_wall_s: float = 0.0,
    ) -> dict[str, Any]:
        from file_io.forces_output import ForceStateRecord
        from . import energies as _energies

        g_corr, p_corr = self._gradient("RPA correlation force", rpa_slope, symmetrize=True)
        del rpa_slope
        e_x, ex_slope = _energies.exchange_minus_xc(self.work)
        e_xc = self.work.field.e_xc() if hasattr(self.work.field, "e_xc") else None
        g_ex, p_ex = self._gradient("force of E_x - E_xc", ex_slope, symmetrize=True)
        del ex_slope
        g_tot = g_corr + g_ex
        wall_s = float(extra_wall_s) + (time.monotonic() - t0)
        receipt = self.prep.receipt
        resp_slice = None if resp_start is None else (resp_start, len(receipt.get("response_steps", ())))
        diag = _extract_state_diag(
            receipt, snap, after=snap_after, resp_slice=resp_slice, wall_s=wall_s, include_above=False,
        )
        comps = {
            "exchange_minus_xc": -g_ex,
            "rpa_correlation": -g_corr,
        }
        identities = ["total_force == exchange_minus_xc + rpa_correlation"]
        if p_corr and p_ex:
            for k in ("local_ionic_nlcc", "nonlocal", "nonlocal_explicit"):
                if k in p_corr and k in p_ex:
                    comps[k] = -(p_corr[k] + p_ex[k])
            if "local_ionic_nlcc" in comps and "nonlocal" in comps:
                identities.append("total_force == local_ionic_nlcc + nonlocal")
        en_ry: dict[str, float] = {
            "e_c": float(e_c),
            "e_x": float(e_x),
            "e_total": float(e_c + e_x),
        }
        if e_xc is not None:                                        # what E_x and E_c replace in the energy of the DFT run
            en_ry["e_xc"] = float(e_xc)
        if getattr(self.prep, "exterior", None) is not None:        # the part of e_c outside of the interpolation space
            en_ry["e_c_outside"] = float(self.prep.exterior.energy)
        if "cell_energy_ev" in receipt:
            en_ry["cell"] = float(receipt["cell_energy_ev"]) / RYD_TO_EV
        if "start_ev" in receipt and getattr(self.work.field, "other", None) is not None:
            en_ry["start_potential"] = float(receipt["start_ev"]) / RYD_TO_EV
        head_inc = "cell_energy_ev" in receipt
        sym_applied = bool(self.wfn is not None and int(getattr(self.wfn, "ntran", 1)) > 1)
        rec = ForceStateRecord(
            name="rpa",
            kind="rpa",
            total_force_ry_bohr=-g_tot,
            description="RPA ground-state correction (E_x - E_xc + E_c[RPA]) at DFT orbitals",
            includes_dft_forces=False,
            includes_ground_state=True,
            symmetrized=sym_applied,
            head_included=head_inc,
            components_ry_bohr=comps,
            decomposition_identities=tuple(identities),
            energies_ry=en_ry,
            diagnostics=diag,
        )
        self.records.append(rec)
        self.gradients["rpa"] = g_tot
        return {
            "rpa": g_tot,
            "rpa_correlation": g_corr,
            "rpa_exchange": g_ex,
            "e_c": float(e_c),
            "e_x": float(e_x),
            "e_xc": e_xc,
            "record": rec,
        }

    def _record_carrier(
        self, spec: ForceStateSpec, parts: dict[str, float], carrier_slope, *,
        t0: float, snap: tuple[int, ...],
        snap_after: tuple[int, ...] | None = None,
        resp_start: int | None = None,
        extra_wall_s: float = 0.0,
    ) -> dict[str, Any]:
        from file_io.forces_output import ForceStateRecord

        total_ry = float(sum(parts.values()))
        kernel = spec.kernel
        desc = spec.description
        if kernel is not None:
            desc = f"excitons of mean energy {kernel.omega * RYD_TO_EV:.5f} eV"
            log.info(f"  excitons: {total_ry * RYD_TO_EV:.5f} eV here, {kernel.omega * RYD_TO_EV:.5f} eV in the BSE run")
            if abs(total_ry - kernel.omega) * RYD_TO_EV > _OTHER_ENERGIES:
                log.warning("gw_density_file: the exciton energy here is not that of the BSE run.  If that run had neither "
                            "eqp_corrections = eqp0.dat nor the qp_rotations_file of this GW run, its excitons are not "
                            "eigenstates here and the force is not the slope of their energy; else compare the parts in "
                            "the force file with those of the GW run")
        g_car, f_parts = self._gradient("force of the carriers", carrier_slope, symmetrize=False)
        del carrier_slope
        wall_s = float(extra_wall_s) + (time.monotonic() - t0)
        receipt = self.prep.receipt
        resp_slice = None if resp_start is None else (resp_start, len(receipt.get("response_steps", ())))
        diag = _extract_state_diag(
            receipt, snap, after=snap_after, resp_slice=resp_slice, wall_s=wall_s, include_above=True,
        )
        comps: dict[str, np.ndarray] = {}
        identities: list[str] = []
        if f_parts:
            for k in ("local_ionic_nlcc", "nonlocal", "nonlocal_explicit"):
                if k in f_parts:
                    comps[k] = -f_parts[k]
            if "local_ionic_nlcc" in comps and "nonlocal" in comps:
                identities.append("total_force == local_ionic_nlcc + nonlocal")
        en_ry: dict[str, float] = {str(k): float(v) for k, v in parts.items()}
        en_ry["total"] = total_ry
        if kernel is not None:
            en_ry["bse_omega"] = float(kernel.omega)
        n_occ = int(getattr(self.prep, "n_occ", 0))
        p_arr = np.asarray(spec.carriers, dtype=np.float64)
        n_e = float(p_arr[:, n_occ:].sum()) if p_arr.shape[1] > n_occ else 0.0
        n_h = float(-p_arr[:, :min(n_occ, p_arr.shape[1])].sum()) if n_occ > 0 else 0.0
        extra_attrs: dict[str, Any] = {
            "source_file": str(spec.source_file),
            "has_kernel": bool(kernel is not None),
            "has_rotation": bool(spec.states is not None),
            "n_electrons": n_e,
            "n_holes": n_h,
        }
        if spec.density_state is not None:
            extra_attrs["density_state"] = int(spec.density_state)
        if kernel is not None:
            extra_attrs["bse_omega_ry"] = float(kernel.omega)
            extra_attrs["bse_omega_ev"] = float(kernel.omega) * RYD_TO_EV
            if getattr(kernel, "exciton_weights", None) is not None:
                extra_attrs["exciton_weights"] = np.asarray(kernel.exciton_weights, dtype=np.float64)
        for rk in ("carrier_depth_ev", "carrier_rule_error", "n_line", "n_near"):
            if rk in receipt:
                extra_attrs[rk] = receipt[rk]
        rec = ForceStateRecord(
            name=spec.name,
            kind=spec.kind,
            total_force_ry_bohr=-g_car,
            description=desc,
            includes_dft_forces=False,
            includes_ground_state=False,
            symmetrized=False,
            head_included=("head" in parts),
            components_ry_bohr=comps,
            decomposition_identities=tuple(identities),
            energies_ry=en_ry,
            diagnostics=diag,
            attrs=extra_attrs,
        )
        self.records.append(rec)
        self.gradients[spec.name] = g_car
        return {
            "name": spec.name,
            "description": desc,
            "grad": g_car,
            "parts": parts,
            "total": total_ry,
            "spec": spec,
            "record": rec,
        }

    def run_rpa(self, *, release_forward: bool = False) -> dict[str, Any]:
        from . import energies as _energies
        t0 = time.monotonic()
        snap = _snapshot_receipt(self.prep.receipt)
        rpa_kw = (
            {"release_forward": bool(release_forward)}
            if _accepts_kwarg(_energies.rpa_correlation, "release_forward")
            else {}
        )
        e_c, rpa_slope = _energies.rpa_correlation(self.work, **rpa_kw)
        return self._record_rpa(e_c, rpa_slope, t0=t0, snap=snap)

    def run_rpa_and_first(self, spec0: ForceStateSpec, *, broadening: float,
                          release_forward: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run RPA and the first carrier/exciton state sequentially with strictly separate trial vectors."""
        return (
            self.run_rpa(release_forward=False),
            self.run_state(spec0, broadening=broadening, is_first=True, release_forward=release_forward),
        )

    def run_state(self, spec: ForceStateSpec, *, broadening: float, is_first: bool = False,
                  release_forward: bool = False) -> dict[str, Any]:
        from . import energies as _energies
        from .preparation import Joined
        from .quadrature import N_POWERS
        t0 = time.monotonic()
        if not is_first:
            if not (self._carrier_reuse_enabled or bool(getattr(self.prep, "_keep_carrier_reuse", False))):
                raise ValueError(
                    "GATE forces_carrier_reuse: got: ForceSession.run_state(..., is_first=False) "
                    "without carrier reuse enabled; want: len(specs) > 1 or allow_dynamic_states=True; "
                    "why: reusing Preparation across states requires keep_carrier_reuse=True at init; "
                    "fix: pass all specs to ForceSession(..., specs=...) or set allow_dynamic_states=True."
                )
            if self.work is not None and hasattr(self.work.closure, "clear_dual_reuse"):
                self.work.closure.clear_dual_reuse()
            old_stored = getattr(self.prep, "stored", None)
            old_crystal = getattr(self.prep, "crystal", None)
            old_local_fn = getattr(self.prep, "local_functions", None)
            self.prep.update_carriers(spec.carriers, states=spec.states)
            if (
                self.work is not None
                and isinstance(getattr(self.work, "chi", None), Joined)
                and (
                    self.prep.stored is not old_stored
                    or self.work.chi.parts[1] is not self.prep.stored
                )
            ):
                self.work.chi = Joined(self.work.chi.parts[0], self.prep.stored, N_POWERS)
            # Keep Closure's set-0 atoms/local intact while syncing updated crystal levels and blocks.
            clos = getattr(self.work, "closure", None) if self.work is not None else None
            if (
                clos is not None
                and getattr(self.prep, "crystal", None) is not old_crystal
                and getattr(clos, "crystal", None) is not None
                and is_dataclass(clos.crystal)
            ):
                clos.crystal = replace(
                    clos.crystal,
                    levels=self.prep.levels,
                    blocks=getattr(self.prep.crystal, "blocks", clos.crystal.blocks),
                )
            elif (
                clos is not None
                and getattr(self.prep, "local_functions", None) is not old_local_fn
                and getattr(clos, "local", None) is not None
                and getattr(self.work, "field", None) is not None
                and getattr(self.work, "stored", None) is not None
                and getattr(self.prep, "local_functions", None) is not None
            ):
                self.work.closure = None
                if hasattr(clos, "release"):
                    clos.release()
                self.work.closure = _energies.Closure(
                    self.prep, self.work.field.setup, self.work.stored.spheres,
                )
        snap = _snapshot_receipt(self.prep.receipt)
        car_kw = (
            {"release_forward": bool(release_forward)}
            if _accepts_kwarg(_energies.carrier_energy, "release_forward")
            else {}
        )
        parts, carrier_slope = _energies.carrier_energy(
            self.work, broadening=broadening, kernel=spec.kernel, **car_kw,
        )
        return self._record_carrier(spec, parts, carrier_slope, t0=t0, snap=snap)


def _write_rpa_dat(base: Path, wfn, prep, work, rpa_res: dict[str, Any], note: str) -> str:
    path = str(base / "rpa_forces.dat")
    e_c, e_x, e_xc = rpa_res["e_c"], rpa_res["e_x"], rpa_res.get("e_xc")
    write_forces(path, wfn, {
        "to add to the DFT forces": -rpa_res["rpa"],
        "of E_x - E_xc[DFT]": -rpa_res["rpa_exchange"],
        "of E_c[RPA]": -rpa_res["rpa_correlation"],
    }, (
        "Forces of the RPA energy at the PBE orbitals, eV/Angstrom: E_DFT - E_xc + E_x + E_c.",
        "Not in the file: the forces of the DFT run itself.",
        f"E_c = {e_c * RYD_TO_EV:.8f} eV per cell, E_x = {e_x * RYD_TO_EV:.8f} eV without its "
        "q + G = 0 term",
        *([] if e_xc is None else [
            f"To add to the energy of the DFT run: E_x - E_xc + E_c = {(e_x + e_c - e_xc) * RYD_TO_EV:.8f} eV per cell, where "
            f"E_xc = {e_xc * RYD_TO_EV:.8f} eV is that of the valence density" + (
                " alone; E_DFT keeps what the core charge adds to it" if getattr(work.field, "nlcc", False)
                else " and the core charge")]),
        *([f"E_c holds the pairs of omitted transitions outside of the interpolation space, in second order: "
           f"{prep.exterior.energy * RYD_TO_EV:.8f} eV (rpa_forces_outside)"]
          if getattr(prep, "exterior", None) is not None else []),
        "The cell around q = 0, for E_x and E_c together, "
        + (f"is in E_c: {prep.receipt['cell_energy_ev']:.7f} eV" if "cell_energy_ev" in prep.receipt
           else "is left out: head_correction = off"),
        "Note: columns 2 (E_x - E_xc[DFT]) and 3 (E_c[RPA]) individually omit the cancelling "
        "finite-Gamma q + G = 0 exchange/trace term; their sum (column 1) is the physical RPA force.",
        *([f"The DFT run had other local potentials: {prep.receipt['start_ev']:.8f} eV per cell to add to its "
           "energy"] if getattr(work.field, "other", None) is not None else []),
        note,
    ))
    return path


def _write_carrier_dat(path: str, wfn, car_res: dict[str, Any], note: str) -> str:
    spec: ForceStateSpec = car_res["spec"]
    parts = car_res["parts"]
    total = car_res["total"]
    kernel = spec.kernel
    write_forces(path, wfn, {"force": -car_res["grad"]}, (
        f"Minus the gradient of {'sum p_n E^GW_n' if kernel is None else 'the exciton energy'}, eV/Angstrom: "
        f"{car_res['description']} of {spec.source_file}",
        "Not in the file: " + ("the attraction of electron and hole, and " if kernel is None else "") + (
            "the forces of the ground state."),
        "Energies count from the highest occupied state; the force is that of absolute energies.",
        ("Sums of p_n times " if kernel is None else "Its parts: ")
        + ", ".join(f"{k} {v * RYD_TO_EV:.6f}" for k, v in parts.items())
        + f"; together {total * RYD_TO_EV:.6f} eV" + (
            "" if "head" in parts else ", without the terms of q + G = 0" if kernel is None
            else "; the terms of q + G = 0 cancel"),
        note,
    ))
    return path


def run_forces(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy,
               return_handoff: bool = False, handoff_defer_frame: bool = False):
    """What the deck asks for; the gradients (Ry / bohr) by name.

    When ``return_handoff=True``, returns ``(out, handoff)`` where ``handoff`` is a
    :class:`gw.band_tail.BandTailHandoff` owning the reusable ground-state crystal,
    frame, fields, and moments for :func:`gw.band_tail.build_band_tail`.
    """
    from common.production_report import emit_file_written, emit_milestone
    from file_io.forces_output import (
        FORCES_H5_FILENAME,
        ForceSystem,
        format_forces_state_card,
        write_forces_h5,
    )

    group, out = config.forces, {}
    base = Path(getattr(config, "input_dir", None) or ".")
    specs = resolve_state_specs(config, wfns, wfn, meta, sym, mesh_xy=mesh_xy)
    broadening = config.sigma.regularization_ev / RYD_TO_EV if specs else 0.0
    handoff = None
    try:
        with ForceSession(
            wfns, wfn, meta, config, sym=sym, V_q=V_q, zeta_source=zeta_source, mesh_xy=mesh_xy,
            specs=specs, rpa=bool(group.rpa), frequencies=int(group.frequencies),
            return_handoff=return_handoff, handoff_defer_frame=handoff_defer_frame,
        ) as session:
            prep, work, note = session.prep, session.work, session.note
            car_results: list[dict[str, Any]] = []
            can_release = not session.allow_dynamic_states
            if group.rpa:
                rpa_res = session.run_rpa(release_forward=(can_release and not specs))
            else:
                rpa_res = None
            for idx, sp in enumerate(specs):
                car_results.append(
                    session.run_state(
                        sp, broadening=broadening, is_first=(idx == 0),
                        release_forward=(can_release and idx == len(specs) - 1),
                    )
                )

            if rpa_res is not None:
                out["rpa_correlation"] = rpa_res["rpa_correlation"]
                out["rpa_exchange"] = rpa_res["rpa_exchange"]
                out["rpa"] = rpa_res["rpa"]
                rpa_dat = _write_rpa_dat(base, wfn, prep, work, rpa_res, note)
                emit_file_written("rpa_forces.dat", rpa_dat, note="RPA ground-state force table (eV/A)")
            if car_results:
                out["carriers"] = car_results[0]["grad"]
                dat0 = _write_carrier_dat(str(base / "gw_density_forces.dat"), wfn, car_results[0], note)
                emit_file_written("gw_density_forces.dat", dat0, note=f"{car_results[0]['name']} force table (eV/A)")
                if len(car_results) > 1:
                    for cres in car_results:
                        fname = f"gw_density_forces_{cres['name']}.dat"
                        p_i = _write_carrier_dat(str(base / fname), wfn, cres, note)
                        emit_file_written(fname, p_i, note=f"{cres['name']} force table (eV/A)")

            out["states"] = dict(session.gradients)
            out["forces_h5"] = None
            if wfn is not None and session.records and hasattr(wfn, "avec"):
                system = ForceSystem.from_wfn(wfn, meta=meta, sym=sym)
                run_meta = _build_run_metadata(prep, work, config, wfn=wfn, meta=meta)
                h5_path = write_forces_h5(
                    base / FORCES_H5_FILENAME, system, run_meta, session.records,
                    mode="replace", mesh=mesh_xy,
                )
                out["forces_h5"] = str(h5_path)
                for rec in session.records:
                    title, details, raw_lines = format_forces_state_card(rec.name, rec, system, run_meta)
                    emit_milestone(
                        title,
                        elapsed_s=rec.diagnostics.get("wall_s"),
                        details=details,
                        raw_lines=raw_lines,
                    )
                emit_file_written(
                    FORCES_H5_FILENAME,
                    str(h5_path),
                    note=f"Schema v1 · {len(session.records)} state(s): {', '.join(r.name for r in session.records)}",
                )

            seconds = prep.receipt["seconds"]
            log.info("  forces, seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in seconds.items() if v >= 0.5))
            if "exterior" in prep.receipt:
                log.info("  " + _exterior_line(prep.receipt))
            out["receipt"] = prep.receipt
            if return_handoff:
                handoff = session.extract_handoff()
        if return_handoff:
            return out, handoff
        return out
    except BaseException:
        if handoff is not None:
            handoff.release()
        raise


def _exterior_line(receipt: dict) -> str:
    """What ``rpa_forces_outside`` found: the space, the pair energies outside of it, the energy."""
    r = receipt["exterior"]
    head = (f"outside of the interpolation space: {r['rank']:.0f} functions of {r['charges']:.0f} plane waves of "
            "the interaction per q")
    if "skipped_reason" in r:
        return head + "; nothing is outside, no term"
    t, c = r["moments"], r["coefficients"]
    errors = receipt.get("closure_error", ())
    return (head + f"; pair energies from {r['low_ha']:.2f} to {r['high_ha']:.2f} Ha, width {r['width_ha']:.2f} Ha; "
            f"moments {t[0]:.6e}, {t[1]:.6e}, {t[2]:.6e} (powers of Ry); 1/s from {c[0]:.4e}, {c[1]:.4e}, {c[2]:.4e}; "
            f"next order {r['next_order']:.4f}; E = {r['energy_ry'] * RYD_TO_EV:.8f} eV"
            + (f"; closure values agree to {max(errors):.1e}" if len(errors) else ""))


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
    arr = np.asarray(force, dtype=np.float64)
    n_at = max(1, int(arr.shape[0]))
    total = arr.sum(axis=0)
    total_norm = float(np.linalg.norm(total))
    per_atom_norm = total_norm / n_at
    size = float(np.sqrt(np.mean(arr**2)))
    net = float(np.sqrt(np.mean(total**2) / n_at))
    log.info(
        f"  {label}: largest component {np.abs(arr).max():.2f} meV/bohr, "
        f"net |sum F| {total_norm:.3f} meV/bohr ({per_atom_norm:.4f} meV/bohr/atom, "
        f"per-atom RMS error {100.0 * net / max(size, 1.0e-12):.1f} % of RMS force)"
    )
    if size > 1.0 and net > _NET_FORCE * size:
        log.warning(
            f"forces: the {label} has per-atom net force {per_atom_norm:.3f} meV/bohr/atom "
            f"(|sum F| = {total_norm:.3f} meV/bohr over {n_at} atoms, "
            f"per-atom RMS error {100.0 * net / size:.0f} % of RMS force), not zero; choose "
            "the interpolation points for the stored bands of this run, or with a smaller tolerance"
        )


def _refuse_split_kernel_degeneracy(kernel, energy) -> None:
    """Fail closed if ``kernel.density_matrix`` splits a degenerate DFT multiplet."""
    from ..degen_average import TOL_DEGENERACY_RY, average_within_degenerate_sets
    dm = np.asarray(kernel.density_matrix)
    scale = float(np.max(np.abs(dm))) if dm.size else 0.0
    if scale <= 0.0:
        return
    e = np.asarray(energy, dtype=np.float64)
    first, stop = int(kernel.first), int(kernel.stop)
    if stop > e.shape[1]:
        return
    e_win = e[:, first:stop]
    diag_dm = np.einsum("knn->kn", dm).real
    even_dm = average_within_degenerate_sets(diag_dm, e_win, TOL_DEGENERACY_RY)
    diag_err = float(np.max(np.abs(even_dm - diag_dm)))
    degen_off = (
        (np.abs(e_win[:, :, None] - e_win[:, None, :]) < TOL_DEGENERACY_RY)
        & (~np.eye(stop - first, dtype=bool)[None, :, :])
    )
    off_err = float(np.max(np.abs(dm[degen_off]))) if np.any(degen_off) else 0.0
    if diag_err > 1.0e-3 * scale or off_err > 1.0e-3 * scale:
        raise ValueError(
            f"GATE exciton_weights_degeneracy: got: kernel.density_matrix in {kernel.path} splits a "
            f"degenerate DFT multiplet (diag defect {diag_err:.2e}, off-diag {off_err:.2e}, "
            f"tol {1.0e-3 * scale:.2e}); want: density_matrix proportional to identity inside every "
            "degenerate DFT multiplet; why: GW forces evaluate diagonal <n|Sigma|n> weights and cannot "
            "independently average p without desynchronizing kernel.density_matrix; fix: assign equal "
            "exciton_weights across the full degenerate exciton multiplet.")


def _refuse_split_kernel_window(kernel, energy, *, first: int | None = None, stop: int | None = None) -> None:
    """Fail closed if BSE kernel window ``[first, stop)`` splits a degenerate multiplet at any k."""
    from ..degen_average import TOL_DEGENERACY_RY
    e = np.asarray(energy, dtype=np.float64)
    lo = int(kernel.first if first is None else first)
    hi = int(kernel.stop if stop is None else stop)
    n_b = int(e.shape[1])
    split_lo = 0 < lo < n_b and bool(np.any(np.abs(e[:, lo] - e[:, lo - 1]) < TOL_DEGENERACY_RY))
    split_hi = 0 < hi < n_b and bool(np.any(np.abs(e[:, hi] - e[:, hi - 1]) < TOL_DEGENERACY_RY))
    if split_lo or split_hi:
        raise ValueError(
            f"GATE exciton_gradient_orbitals: got: BSE window [{lo}, {hi}) splitting a degenerate "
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


def _refuse_symmetry(wfn, sym, p, *, energy=None) -> None:
    """The q points of the wedge stand for all: true for weights without crystal symmetry, even in time."""
    if int(sym.nk_tot) == len(np.asarray(sym.q_irr_full_idx)):
        return
    from .preparation import uneven_in_time
    odd = (
        uneven_in_time(wfn, p, energy=energy)
        if _accepts_kwarg(uneven_in_time, "energy")
        else uneven_in_time(wfn, p)
    )
    if int(wfn.ntran) != 1 or odd > 1.0e-6:
        raise ValueError(
            f"GATE gw_density_symmetry: got: {int(wfn.ntran)} symmetry operations in the WFN, weights "
            f"{odd:.0e} odd in time; want: no crystal symmetry and even weights; why: q points that symmetry "
            "relates act differently on a single state; fix: a WFN made with nosym and noinv.")
