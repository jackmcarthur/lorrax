"""Structured HDF5 force output (``forces.h5``, Schema v1) and 92-col report formatter.

Publishes atomic, commit-receipt-guarded HDF5 force artifacts containing crystal geometry,
basis/band-tail provenance, canonical forces (``F = -dE/dR`` in ``Ry/bohr`` and
``eV/Angstrom``), additive component decompositions, energies, and ASR/CG diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from common.units import BOHR_TO_ANG, RYD_TO_EV

FORCES_H5_FILENAME = "forces.h5"
FORCES_SCHEMA_VERSION = 1
RY_PER_BOHR_TO_EV_PER_ANG = RYD_TO_EV / BOHR_TO_ANG

_STATE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FORCE_REPORT_MAX_ALL_ATOMS = 32
_FORCE_REPORT_TOP_ATOMS = 16


def _symbol_for_z(z: int) -> str:
    from file_io.qe2wfn import _ELEMENTS
    zi = int(z)
    if 1 <= zi <= len(_ELEMENTS):
        return _ELEMENTS[zi - 1]
    return f"Z{zi}"


def _resolve_git_sha() -> str:
    from common.provenance import read_git_head_short
    return read_git_head_short(str(Path(__file__).resolve().parents[2]))


def _check_finite_array(label: str, arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        n_bad = int(np.size(a) - np.count_nonzero(np.isfinite(a)))
        raise ValueError(
            f"GATE forces_nonfinite: got: {n_bad} non-finite entries in {label}; "
            "want: all finite float64 values; why: forces.h5 refuses to publish NaN or Inf results; "
            "fix: inspect screening, closure, and CG residuals before retrying."
        )
    return a


def _check_finite_scalar(label: str, val: float) -> float:
    fval = float(val)
    if not np.isfinite(fval):
        raise ValueError(
            f"GATE forces_nonfinite: got: {label} = {fval!r}; "
            "want: a finite scalar; why: forces.h5 refuses to publish NaN or Inf energies/diagnostics; "
            "fix: inspect force evaluation residuals."
        )
    return fval


def sanitize_state_name(
    raw: str,
    *,
    allow_rpa: bool = False,
    existing: Collection[str] = (),
) -> str:
    """Validate an HDF5 ``/states/<name>`` label under ``GATE forces_state_name``."""
    name = str(raw).strip() if raw is not None else ""
    if not name or name in (".", "..") or _STATE_NAME_RE.fullmatch(name) is None:
        raise ValueError(
            f"GATE forces_state_name: got: {raw!r}; want: non-empty label matching [A-Za-z0-9._-]+; "
            "why: state labels map directly to HDF5 group keys under /states/<name>; "
            "fix: use only ASCII letters, digits, '.', '_', and '-'."
        )
    if not allow_rpa and name.lower() == "rpa":
        raise ValueError(
            f"GATE forces_state_name: got: {name!r}; want: a non-reserved carrier/exciton label; "
            "why: 'rpa' is reserved for the RPA ground-state force record; "
            "fix: rename the carrier or exciton state."
        )
    if name in existing:
        raise ValueError(
            f"GATE forces_state_name: got: duplicate state name {name!r}; want: unique state names; "
            "why: every state occupies its own group under /states/<name>; "
            "fix: assign distinct labels to all states."
        )
    return name


@dataclass(frozen=True)
class ForceSystem:
    """Crystal geometry and symmetry descriptors written to ``/system``."""

    cell_bohr: np.ndarray
    atom_positions_crys: np.ndarray
    atom_z: np.ndarray
    sys_dim: int = 3
    nspin: int = 1
    nspinor: int = 1
    g_s: float = 2.0
    ntran: int = 1
    trs_holds: bool = True
    alat_bohr: float = 1.0
    cell_volume_bohr3: float | None = None
    recip_bohr_inv: np.ndarray | None = None

    def __post_init__(self) -> None:
        cell = _check_finite_array("system.cell_bohr", np.asarray(self.cell_bohr, dtype=np.float64))
        pos = _check_finite_array("system.atom_positions_crys", np.asarray(self.atom_positions_crys, dtype=np.float64))
        z = np.asarray(self.atom_z, dtype=np.int32).reshape(-1)
        if cell.shape != (3, 3):
            raise ValueError(f"GATE forces_system: got: cell_bohr shape {cell.shape}; want: (3, 3)")
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] != z.shape[0]:
            raise ValueError(
                f"GATE forces_system: got: atom_positions_crys {pos.shape} and atom_z {z.shape}; "
                "want: (nat, 3) and (nat,)"
            )
        vol = (
            abs(float(np.linalg.det(cell)))
            if self.cell_volume_bohr3 is None
            else _check_finite_scalar("system.cell_volume_bohr3", float(self.cell_volume_bohr3))
        )
        recip = (
            2.0 * np.pi * np.linalg.inv(cell).T
            if self.recip_bohr_inv is None
            else _check_finite_array("system.recip_bohr_inv", np.asarray(self.recip_bohr_inv, dtype=np.float64))
        )
        if recip.shape != (3, 3):
            raise ValueError(f"GATE forces_system: got: recip_bohr_inv shape {recip.shape}; want: (3, 3)")
        object.__setattr__(self, "cell_bohr", np.ascontiguousarray(cell, dtype=np.float64))
        object.__setattr__(self, "atom_positions_crys", np.ascontiguousarray(pos, dtype=np.float64))
        object.__setattr__(self, "atom_z", np.ascontiguousarray(z, dtype=np.int32))
        object.__setattr__(self, "cell_volume_bohr3", float(vol))
        object.__setattr__(self, "recip_bohr_inv", np.ascontiguousarray(recip, dtype=np.float64))

    @property
    def nat(self) -> int:
        return int(self.atom_z.shape[0])

    @property
    def cell_ang(self) -> np.ndarray:
        return self.cell_bohr * BOHR_TO_ANG

    @property
    def atom_positions_bohr(self) -> np.ndarray:
        return self.atom_positions_crys @ self.cell_bohr

    @property
    def atom_positions_ang(self) -> np.ndarray:
        return self.atom_positions_bohr * BOHR_TO_ANG

    @property
    def atom_symbols(self) -> tuple[str, ...]:
        return tuple(_symbol_for_z(int(z)) for z in self.atom_z)

    @classmethod
    def from_wfn(cls, wfn, *, meta=None, sym=None) -> "ForceSystem":
        alat = float(getattr(wfn, "alat", 1.0))
        cell_bohr = alat * np.asarray(wfn.avec, dtype=np.float64)
        blat = float(getattr(wfn, "blat", 1.0))
        bvec = getattr(wfn, "bvec", None)
        recip = (blat * np.asarray(bvec, dtype=np.float64)) if bvec is not None else None
        atom_crys = np.asarray(getattr(wfn, "atom_crys", np.zeros((0, 3))), dtype=np.float64)
        atom_z = np.asarray(getattr(wfn, "atom_types", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
        nspin = int(getattr(wfn, "nspin", getattr(meta, "nspin_wfnfile", 1)))
        nspinor = int(getattr(wfn, "nspinor", getattr(meta, "nspinor_wfnfile", 1)))
        sys_dim = int(getattr(meta, "sys_dim", 3)) if meta is not None else 3
        ntran = int(getattr(wfn, "ntran", 1))
        trs = bool(getattr(wfn, "trs_holds", True)) and bool(getattr(sym, "trs_allowed", True) if sym is not None else True)
        vol = getattr(wfn, "cell_volume", None)
        return cls(
            cell_bohr=cell_bohr,
            atom_positions_crys=atom_crys,
            atom_z=atom_z,
            sys_dim=sys_dim,
            nspin=nspin,
            nspinor=nspinor,
            g_s=2.0 / max(1, nspinor),
            ntran=ntran,
            trs_holds=trs,
            alat_bohr=alat,
            cell_volume_bohr3=(None if vol is None else float(vol)),
            recip_bohr_inv=recip,
        )


@dataclass(frozen=True)
class ForceRunMetadata:
    """Basis, quadrature, band-tail, and timing metadata written to ``/calculation``."""

    n_k: int
    n_q: int
    n_occ: int
    n_stored: int
    n_mu: int
    n_nu: int
    n_tau: int
    kgrid: tuple[int, int, int]
    fft_grid: tuple[int, int, int]
    force_frequencies_requested: int = 0
    head_correction: str = "full"
    gap_ry: float = 0.0
    vbm_ry: float = 0.0
    stored_band_edge_ev: float = 0.0
    frequency_error: float = 0.0
    time_fit_error: float = 0.0
    sigma_regularization_ev: float = 0.0
    nlcc: bool = False
    level_shift: str = ""
    energy_pseudo_dir: str = ""
    start_potential_active: bool = False
    wfn_file: str = ""
    centroids_file: str = ""
    host_gb_per_rank: float = 0.0
    q_ids: np.ndarray | None = None
    q_weights: np.ndarray | None = None
    q_is_real: np.ndarray | None = None
    nu_ry: np.ndarray | None = None
    nu_weights_ry: np.ndarray | None = None
    tau_ry_inv: np.ndarray | None = None
    edge_ry: float = 0.0
    tail_kept_mask: np.ndarray | None = None
    band_tail_receipt: Mapping[str, Any] = field(default_factory=dict)
    timings_s: Mapping[str, float] = field(default_factory=dict)
    git_sha: str | None = None
    lorrax_version: str | None = None
    timestamp_utc: str | None = None
    provenance_attrs: Mapping[str, str] | None = None


@dataclass(frozen=True)
class ForceStateRecord:
    """One named force record written to ``/states/<name>`` (canonical ``F = -dE/dR`` in ``Ry/bohr``)."""

    name: str
    kind: str
    total_force_ry_bohr: np.ndarray
    description: str = ""
    includes_dft_forces: bool = False
    includes_ground_state: bool = False
    symmetrized: bool = False
    head_included: bool = False
    components_ry_bohr: Mapping[str, np.ndarray] = field(default_factory=dict)
    decomposition_identities: tuple[str, ...] = ()
    energies_ry: Mapping[str, float] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    attrs: Mapping[str, Any] = field(default_factory=dict)


def _asr_metrics(force_ry: np.ndarray) -> tuple[np.ndarray, float, float, float, float, float, float, float]:
    """Return ``(net_ry, max_abs_ry, rms_ry, net_norm_ry, per_atom_max_ry, per_atom_rms_ry, rel_rms_pct, sqrt_n_rel_pct)``."""
    arr = _check_finite_array("force", force_ry)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"GATE forces_shape: got: force shape {arr.shape}; want: (nat, 3)")
    n_at = max(1, int(arr.shape[0]))
    net = np.sum(arr, axis=0)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    net_norm = float(np.linalg.norm(net))
    per_atom_max = float(np.max(np.abs(net))) / float(n_at)
    per_atom_rms = float(np.sqrt(np.mean((net / float(n_at)) ** 2)))
    sqrt_n_rms = float(np.sqrt(np.mean(net ** 2) / float(n_at)))
    rel_pct = (100.0 * per_atom_rms / rms) if rms > 1.0e-15 else 0.0
    sqrt_n_pct = (100.0 * sqrt_n_rms / rms) if rms > 1.0e-15 else 0.0
    return net, max_abs, rms, net_norm, per_atom_max, per_atom_rms, rel_pct, sqrt_n_pct


def compute_force_diagnostics(
    total_force_ry_bohr: np.ndarray,
    *,
    components: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute acoustic-sum-rule (ASR) and magnitude diagnostics for a ``(nat, 3)`` force array."""
    net_ry, max_ry, rms_ry, norm_ry, pa_max_ry, pa_rms_ry, rel_pct, sqrt_n_pct = _asr_metrics(total_force_ry_bohr)
    c = RY_PER_BOHR_TO_EV_PER_ANG
    out: dict[str, Any] = {
        "net_force_ry_bohr": np.ascontiguousarray(net_ry, dtype=np.float64),
        "net_force_ev_a": np.ascontiguousarray(net_ry * c, dtype=np.float64),
        "max_abs_force_ry_bohr": max_ry,
        "max_abs_force_ev_a": max_ry * c,
        "rms_force_ry_bohr": rms_ry,
        "rms_force_ev_a": rms_ry * c,
        "asr_net_norm_ry_bohr": norm_ry,
        "asr_net_norm_ev_a": norm_ry * c,
        "asr_per_atom_max_ry_bohr": pa_max_ry,
        "asr_per_atom_max_ev_a": pa_max_ry * c,
        "asr_per_atom_rms_ry_bohr": pa_rms_ry,
        "asr_per_atom_rms_ev_a": pa_rms_ry * c,
        "asr_rel_rms_pct": rel_pct,
        "asr_sqrt_n_rel_rms_pct": sqrt_n_pct,
    }
    if components:
        for comp_key, diag_key in (
            ("exchange_minus_xc", "asr_exchange_rel_rms_pct"),
            ("rpa_correlation", "asr_correlation_rel_rms_pct"),
        ):
            if comp_key in components:
                out[diag_key] = _asr_metrics(components[comp_key])[6]
    return out


def _canon_f64_bytes(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype="<f8").copy()
    a[a == 0.0] = 0.0  # normalize -0.0 -> +0.0
    return a.tobytes()


def system_basis_fingerprint(system: ForceSystem, run_meta: ForceRunMetadata) -> str:
    """Deterministic 64-char SHA-256 hex digest of geometry, basis, and physics flags."""
    h = hashlib.sha256()
    h.update(_canon_f64_bytes(system.cell_bohr))
    h.update(_canon_f64_bytes(system.atom_positions_crys))
    h.update(np.ascontiguousarray(system.atom_z, dtype="<i4").tobytes())
    payload = {
        "sys_dim": int(system.sys_dim),
        "nspin": int(system.nspin),
        "nspinor": int(system.nspinor),
        "n_k": int(run_meta.n_k),
        "n_q": int(run_meta.n_q),
        "n_occ": int(run_meta.n_occ),
        "n_stored": int(run_meta.n_stored),
        "n_mu": int(run_meta.n_mu),
        "fft_grid": [int(x) for x in run_meta.fft_grid],
        "kgrid": [int(x) for x in run_meta.kgrid],
        "head_correction": str(run_meta.head_correction).strip().lower(),
        "nlcc": bool(run_meta.nlcc),
        "level_shift": str(run_meta.level_shift or "").strip(),
        "energy_pseudo_dir": str(run_meta.energy_pseudo_dir or "").strip(),
    }
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _set_attr_safe(attrs, key: str, value: Any) -> None:
    import h5py
    if value is None:
        return
    if isinstance(value, (bool, np.bool_)):
        attrs[key] = np.bool_(value)
    elif isinstance(value, (int, np.integer)):
        attrs[key] = np.int64(value)
    elif isinstance(value, (float, np.floating)):
        attrs[key] = np.float64(value)
    elif isinstance(value, str):
        attrs[key] = value
    elif isinstance(value, bytes):
        attrs[key] = value.decode("utf-8", "replace")
    elif isinstance(value, (list, tuple)):
        if len(value) == 0:
            attrs[key] = np.asarray([], dtype=np.float64)
        elif all(isinstance(v, str) for v in value):
            attrs[key] = np.asarray(list(value), dtype=h5py.string_dtype("utf-8"))
        else:
            attrs[key] = np.asarray(value)
    elif isinstance(value, np.ndarray):
        if value.dtype.kind in ("U", "S", "O"):
            attrs[key] = np.asarray([str(v) for v in value.ravel()], dtype=h5py.string_dtype("utf-8"))
        else:
            attrs[key] = np.ascontiguousarray(value)
    else:
        attrs[key] = str(value)


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (np.bytes_, np.str_)):
        return _decode_attr(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("S", "U", "O"):
            return [_decode_attr(v) for v in value.ravel().tolist()]
        return np.asarray(value)
    return value


def _write_state_group(states_grp, rec: ForceStateRecord, *, nat: int) -> None:
    import h5py
    f_ry = _check_finite_array(f"state.{rec.name}.total_force", rec.total_force_ry_bohr)
    if f_ry.shape != (nat, 3):
        raise ValueError(
            f"GATE forces_shape: got: state {rec.name!r} force shape {f_ry.shape}; want: ({nat}, 3)"
        )
    g = states_grp.create_group(rec.name)
    _set_attr_safe(g.attrs, "kind", str(rec.kind))
    _set_attr_safe(g.attrs, "description", str(rec.description))
    _set_attr_safe(g.attrs, "includes_dft_forces", bool(rec.includes_dft_forces))
    _set_attr_safe(g.attrs, "includes_ground_state", bool(rec.includes_ground_state))
    _set_attr_safe(g.attrs, "symmetrized", bool(rec.symmetrized))
    _set_attr_safe(g.attrs, "head_included", bool(rec.head_included))
    for k, v in (rec.attrs or {}).items():
        if k not in g.attrs:
            _set_attr_safe(g.attrs, str(k), v)

    ds_ry = g.create_dataset("total_force", data=np.ascontiguousarray(f_ry, dtype=np.float64))
    ds_ry.attrs["units"] = "Ry/bohr"
    ds_ev = g.create_dataset("total_force_ev_a", data=np.ascontiguousarray(f_ry * RY_PER_BOHR_TO_EV_PER_ANG, dtype=np.float64))
    ds_ev.attrs["units"] = "eV/Angstrom"

    comp_grp = g.create_group("components")
    if rec.decomposition_identities:
        comp_grp.attrs["decomposition_identities"] = np.asarray(
            [str(s) for s in rec.decomposition_identities], dtype=h5py.string_dtype("utf-8"),
        )
    else:
        comp_grp.attrs["decomposition_identities"] = np.asarray([], dtype=h5py.string_dtype("utf-8"))
    validated_comps: dict[str, np.ndarray] = {}
    for ck, carr in (rec.components_ry_bohr or {}).items():
        ca = _check_finite_array(f"state.{rec.name}.components.{ck}", carr)
        if ca.shape != (nat, 3):
            raise ValueError(
                f"GATE forces_shape: got: component {ck!r} shape {ca.shape}; want: ({nat}, 3)"
            )
        validated_comps[str(ck)] = ca
        ds_c = comp_grp.create_dataset(str(ck), data=np.ascontiguousarray(ca, dtype=np.float64))
        ds_c.attrs["units"] = "Ry/bohr"

    en_grp = g.create_group("energies")
    for ek, eval_ry in (rec.energies_ry or {}).items():
        ev_ry = _check_finite_scalar(f"state.{rec.name}.energies.{ek}", eval_ry)
        _set_attr_safe(en_grp.attrs, f"{ek}_ry", ev_ry)
        _set_attr_safe(en_grp.attrs, f"{ek}_ev", ev_ry * RYD_TO_EV)

    diag_grp = g.create_group("diagnostics")
    diag = compute_force_diagnostics(f_ry, components=validated_comps)
    for dk, dv in (rec.diagnostics or {}).items():
        if isinstance(dv, (float, np.floating)):
            _check_finite_scalar(f"state.{rec.name}.diagnostics.{dk}", dv)
        diag[str(dk)] = dv
    for dk, dv in diag.items():
        if isinstance(dv, np.ndarray):
            diag_grp.create_dataset(dk, data=np.ascontiguousarray(dv, dtype=np.float64))
        else:
            _set_attr_safe(diag_grp.attrs, dk, dv)


def _write_system_and_calc(h5, system: ForceSystem, run_meta: ForceRunMetadata, *, fp: str, state_names: list[str]) -> None:
    import h5py
    from common.provenance import lorrax_version, run_provenance

    ts = run_meta.timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _set_attr_safe(h5.attrs, "schema_name", "lorrax.forces")
    _set_attr_safe(h5.attrs, "schema_version", int(FORCES_SCHEMA_VERSION))
    _set_attr_safe(h5.attrs, "lorrax_version", str(run_meta.lorrax_version or lorrax_version()))
    _set_attr_safe(h5.attrs, "git_sha", str(run_meta.git_sha or _resolve_git_sha()))
    _set_attr_safe(h5.attrs, "timestamp_utc", str(ts))
    _set_attr_safe(h5.attrs, "sign_convention", "force = -dE/dR")
    _set_attr_safe(h5.attrs, "force_units_canonical", "Ry/bohr")
    _set_attr_safe(h5.attrs, "energy_units_canonical", "Ry")
    _set_attr_safe(h5.attrs, "length_units_canonical", "bohr")
    _set_attr_safe(h5.attrs, "ry_to_ev", float(RYD_TO_EV))
    _set_attr_safe(h5.attrs, "bohr_to_ang", float(BOHR_TO_ANG))
    _set_attr_safe(h5.attrs, "ry_per_bohr_to_ev_per_ang", float(RY_PER_BOHR_TO_EV_PER_ANG))
    _set_attr_safe(h5.attrs, "system_basis_fingerprint", str(fp))
    _set_attr_safe(h5.attrs, "state_names", list(state_names))
    prov = run_meta.provenance_attrs if run_meta.provenance_attrs is not None else run_provenance()
    for pk, pv in prov.items():
        _set_attr_safe(h5.attrs, str(pk), str(pv))

    sg = h5.create_group("system")
    for k, v in (
        ("nat", system.nat),
        ("sys_dim", int(system.sys_dim)),
        ("cell_volume_bohr3", float(system.cell_volume_bohr3)),
        ("alat_bohr", float(system.alat_bohr)),
        ("nspin", int(system.nspin)),
        ("nspinor", int(system.nspinor)),
        ("g_s", float(system.g_s)),
        ("ntran", int(system.ntran)),
        ("trs_holds", bool(system.trs_holds)),
    ):
        _set_attr_safe(sg.attrs, k, v)
    sg.create_dataset("cell_bohr", data=system.cell_bohr)
    sg.create_dataset("cell_ang", data=system.cell_ang)
    sg.create_dataset("recip_bohr_inv", data=system.recip_bohr_inv)
    sg.create_dataset("atom_positions_crys", data=system.atom_positions_crys)
    sg.create_dataset("atom_positions_bohr", data=system.atom_positions_bohr)
    sg.create_dataset("atom_positions_ang", data=system.atom_positions_ang)
    sg.create_dataset("atom_z", data=system.atom_z)
    sg.create_dataset(
        "atom_symbols",
        data=np.asarray(list(system.atom_symbols), dtype=h5py.string_dtype("utf-8")),
    )

    cg = h5.create_group("calculation")
    for k, v in (
        ("n_k", int(run_meta.n_k)),
        ("n_q", int(run_meta.n_q)),
        ("n_occ", int(run_meta.n_occ)),
        ("n_stored", int(run_meta.n_stored)),
        ("n_mu", int(run_meta.n_mu)),
        ("n_nu", int(run_meta.n_nu)),
        ("n_tau", int(run_meta.n_tau)),
        ("kgrid", np.asarray(run_meta.kgrid, dtype=np.int64)),
        ("fft_grid", np.asarray(run_meta.fft_grid, dtype=np.int64)),
        ("force_frequencies_requested", int(run_meta.force_frequencies_requested)),
        ("head_correction", str(run_meta.head_correction)),
        ("gap_ry", float(run_meta.gap_ry)),
        ("gap_ev", float(run_meta.gap_ry) * RYD_TO_EV),
        ("vbm_ry", float(run_meta.vbm_ry)),
        ("stored_band_edge_ev", float(run_meta.stored_band_edge_ev)),
        ("frequency_error", float(run_meta.frequency_error)),
        ("time_fit_error", float(run_meta.time_fit_error)),
        ("sigma_regularization_ev", float(run_meta.sigma_regularization_ev)),
        ("nlcc", bool(run_meta.nlcc)),
        ("level_shift", str(run_meta.level_shift or "")),
        ("energy_pseudo_dir", str(run_meta.energy_pseudo_dir or "")),
        ("start_potential_active", bool(run_meta.start_potential_active)),
        ("wfn_file", str(run_meta.wfn_file or "")),
        ("centroids_file", str(run_meta.centroids_file or "")),
        ("host_gb_per_rank", float(run_meta.host_gb_per_rank)),
    ):
        _set_attr_safe(cg.attrs, k, v)
    for dname, darr, dt in (
        ("q_ids", run_meta.q_ids, np.int64),
        ("q_weights", run_meta.q_weights, np.float64),
        ("q_is_real", run_meta.q_is_real, np.bool_),
        ("nu_ry", run_meta.nu_ry, np.float64),
        ("nu_weights_ry", run_meta.nu_weights_ry, np.float64),
        ("tau_ry_inv", run_meta.tau_ry_inv, np.float64),
    ):
        if darr is not None:
            cg.create_dataset(dname, data=np.ascontiguousarray(darr, dtype=dt))

    btg = cg.create_group("band_tail")
    edge_ry = float(run_meta.edge_ry)
    _set_attr_safe(btg.attrs, "edge_ry", edge_ry)
    _set_attr_safe(btg.attrs, "edge_ev", edge_ry * RYD_TO_EV)
    if run_meta.tail_kept_mask is not None:
        mask = np.asarray(run_meta.tail_kept_mask, dtype=bool).reshape(-1)
        btg.create_dataset("tail_kept_mask", data=mask)
        n_kept = int(np.count_nonzero(mask))
        n_drop = int(mask.size - n_kept)
    else:
        n_kept, n_drop = int(run_meta.n_q), 0
    _set_attr_safe(btg.attrs, "n_q_tail_kept", n_kept)
    _set_attr_safe(btg.attrs, "n_q_tail_dropped", n_drop)
    for rk, rv in (run_meta.band_tail_receipt or {}).items():
        if rk in ("seconds", "tail_kept_mask", "cell_tensor"):
            continue
        if isinstance(rv, (bool, int, float, str, np.generic, np.ndarray, list, tuple)):
            _set_attr_safe(btg.attrs, str(rk), rv)

    tg = cg.create_group("timings_s")
    for tk, tv in (run_meta.timings_s or {}).items():
        if isinstance(tv, (int, float, np.integer, np.floating)) and np.isfinite(float(tv)):
            _set_attr_safe(tg.attrs, str(tk), float(tv))


def write_forces_h5(
    path: str | os.PathLike,
    system: ForceSystem,
    run_meta: ForceRunMetadata,
    states: Sequence[ForceStateRecord],
    *,
    mode: str = "replace",
    mesh=None,
) -> Path:
    """Atomically write (or fingerprint-checked merge) ``forces.h5`` Schema v1."""
    from common.collectives import rank0_atomic_file_transaction
    from file_io.commit_state import (
        agreed_path_exists,
        assert_committed,
        create_aligned_h5,
        open_h5_settled,
        prestripe_new_file,
        rank0_read_payload,
        set_commit_state,
    )

    if mode not in ("replace", "merge"):
        raise ValueError(
            f"GATE forces_h5_mode: got: mode = {mode!r}; want: 'replace' or 'merge'; "
            "why: unsupported HDF5 write mode; fix: pass mode='replace' or mode='merge'."
        )
    records = list(states)
    if not records:
        raise ValueError(
            "GATE forces_empty: got: 0 state records; want: at least one ForceStateRecord; "
            "why: forces.h5 must contain at least one force state; fix: supply computed states."
        )
    seen: list[str] = []
    sanitized_records: list[ForceStateRecord] = []
    for rec in records:
        clean_name = sanitize_state_name(rec.name, allow_rpa=(str(rec.kind).lower() == "rpa"), existing=seen)
        seen.append(clean_name)
        _check_finite_array(f"state.{clean_name}.total_force", rec.total_force_ry_bohr)
        for ck, carr in (rec.components_ry_bohr or {}).items():
            _check_finite_array(f"state.{clean_name}.components.{ck}", carr)
        for ek, ev in (rec.energies_ry or {}).items():
            _check_finite_scalar(f"state.{clean_name}.energies.{ek}", ev)
        sanitized_records.append(rec if clean_name == rec.name else ForceStateRecord(
            name=clean_name, kind=rec.kind, total_force_ry_bohr=rec.total_force_ry_bohr,
            description=rec.description, includes_dft_forces=rec.includes_dft_forces,
            includes_ground_state=rec.includes_ground_state, symmetrized=rec.symmetrized,
            head_included=rec.head_included, components_ry_bohr=rec.components_ry_bohr,
            decomposition_identities=rec.decomposition_identities,
            energies_ry=rec.energies_ry, diagnostics=rec.diagnostics, attrs=rec.attrs,
        ))

    dst = Path(path)
    fp = system_basis_fingerprint(system, run_meta)
    # Rule 4D: collectively agree existence BEFORE entering rank0_atomic_file_transaction.
    dst_exists = agreed_path_exists(dst, is_file=True, mesh=mesh) if mode == "merge" else False
    # Pre-validate committed state and fingerprint before starting the atomic staging transaction
    # so GATE io_global_commit and GATE forces_h5_mismatch raise ValueError directly on all ranks.
    existing_names: list[str] = []
    if mode == "merge" and dst_exists:
        def _check_merge_source() -> tuple[str, list[str]]:
            with open_h5_settled(str(dst), "r") as src_h5:
                assert_committed(src_h5, path=str(dst))
                old_fp = str(_decode_attr(src_h5.attrs.get("system_basis_fingerprint", "")))
                names: list[str] = []
                if "states" in src_h5:
                    raw_names = _decode_attr(src_h5.attrs.get("state_names", list(src_h5["states"].keys())))
                    names = [str(n) for n in raw_names if str(n) in src_h5["states"]]
                return old_fp, names

        old_fp, existing_names = rank0_read_payload(
            str(dst), stage="forces.check_merge_source", read=_check_merge_source, mesh=mesh,
        )
        if old_fp != fp:
            raise ValueError(
                f"GATE forces_h5_mismatch: got: existing fingerprint {old_fp!r} in {dst} "
                f"!= {fp!r}; want: identical system_basis_fingerprint; "
                "why: merging forces from incompatible geometry, basis, or physics flags corrupts forces.h5; "
                "fix: write to a fresh path or use mode='replace'."
            )

    est_bytes = max(65536, 1024 * (system.nat + 32) * (len(sanitized_records) + len(existing_names) + 1))

    def _write(staging: str) -> None:
        incoming_set = {r.name for r in sanitized_records}
        prestripe_new_file(staging, expected_bytes=est_bytes)
        src_h5 = None
        try:
            if mode == "merge" and dst_exists:
                src_h5 = open_h5_settled(str(dst), "r")
                assert_committed(src_h5, path=str(dst))
            merged_names = [n for n in existing_names if n not in incoming_set] + [r.name for r in sanitized_records]
            with create_aligned_h5(staging, align_bytes=0) as h5:
                set_commit_state(h5, False)
                _write_system_and_calc(h5, system, run_meta, fp=fp, state_names=merged_names)
                states_grp = h5.create_group("states")
                if src_h5 is not None and "states" in src_h5:
                    for old_n in existing_names:
                        if old_n not in incoming_set:
                            src_h5.copy(f"states/{old_n}", states_grp, name=old_n)
                for rec in sanitized_records:
                    _write_state_group(states_grp, rec, nat=system.nat)
                set_commit_state(h5, True)
        finally:
            if src_h5 is not None:
                src_h5.close()

    def _validate(staging: str) -> None:
        with open_h5_settled(staging, "r") as h5:
            assert_committed(h5, path=staging)
            if int(h5.attrs.get("schema_version", -1)) != FORCES_SCHEMA_VERSION:
                raise ValueError(f"GATE forces_h5_corrupt: bad schema_version in {staging}")
            if "states" not in h5 or len(h5["states"]) == 0:
                raise ValueError(f"GATE forces_h5_corrupt: missing /states in {staging}")

    rank0_atomic_file_transaction(dst, stage="forces.write_h5", write=_write, validate_file=_validate)
    return dst


def read_forces_h5(path: str | os.PathLike, *, mesh=None) -> dict[str, Any]:
    """Read a committed ``forces.h5`` file (rank-0 broadcast when ``mesh`` is supplied)."""
    from file_io.commit_state import assert_committed, open_h5_settled, rank0_read_payload

    target = os.fspath(path)

    def _read() -> dict[str, Any]:
        with open_h5_settled(target, "r") as h5:
            assert_committed(h5, path=target)
            ver = int(h5.attrs.get("schema_version", -1))
            if ver != FORCES_SCHEMA_VERSION:
                raise ValueError(
                    f"GATE forces_h5_version: got: schema_version = {ver} in {target}; "
                    f"want: {FORCES_SCHEMA_VERSION}; why: unsupported forces.h5 schema; "
                    "fix: regenerate forces.h5 with this LORRAX version."
                )
            root_attrs = {str(k): _decode_attr(v) for k, v in h5.attrs.items()}
            sys_g = h5["system"]
            sys_dict: dict[str, Any] = {"attrs": {str(k): _decode_attr(v) for k, v in sys_g.attrs.items()}}
            for dk in sys_g.keys():
                val = sys_g[dk][()]
                sys_dict[str(dk)] = _decode_attr(val) if dk == "atom_symbols" else np.asarray(val)

            calc_g = h5["calculation"]
            calc_dict: dict[str, Any] = {"attrs": {str(k): _decode_attr(v) for k, v in calc_g.attrs.items()}}
            for dk in calc_g.keys():
                item = calc_g[dk]
                if dk == "band_tail":
                    bt_d: dict[str, Any] = {"attrs": {str(k): _decode_attr(v) for k, v in item.attrs.items()}}
                    for bdk in item.keys():
                        bt_d[str(bdk)] = np.asarray(item[bdk][()])
                    calc_dict["band_tail"] = bt_d
                elif dk == "timings_s":
                    calc_dict["timings_s"] = {str(k): float(v) for k, v in item.attrs.items()}
                else:
                    calc_dict[str(dk)] = np.asarray(item[()])

            states_out: dict[str, dict[str, Any]] = {}
            st_g = h5["states"]
            ordered_names = root_attrs.get("state_names")
            names = [str(n) for n in ordered_names if str(n) in st_g] if isinstance(ordered_names, list) else list(st_g.keys())
            for k in st_g.keys():
                if str(k) not in names:
                    names.append(str(k))
            for sname in names:
                sg = st_g[sname]
                s_entry: dict[str, Any] = {
                    "attrs": {str(k): _decode_attr(v) for k, v in sg.attrs.items()},
                    "total_force": np.asarray(sg["total_force"][()], dtype=np.float64),
                    "total_force_ev_a": np.asarray(sg["total_force_ev_a"][()], dtype=np.float64),
                    "components": {},
                    "decomposition_identities": [],
                    "energies": {},
                    "diagnostics": {},
                }
                if "components" in sg:
                    cg_s = sg["components"]
                    raw_ids = _decode_attr(cg_s.attrs.get("decomposition_identities", []))
                    s_entry["decomposition_identities"] = list(raw_ids) if isinstance(raw_ids, list) else []
                    for ck in cg_s.keys():
                        s_entry["components"][str(ck)] = np.asarray(cg_s[ck][()], dtype=np.float64)
                if "energies" in sg:
                    s_entry["energies"] = {str(k): _decode_attr(v) for k, v in sg["energies"].attrs.items()}
                if "diagnostics" in sg:
                    dg_s = sg["diagnostics"]
                    diag_d = {str(k): _decode_attr(v) for k, v in dg_s.attrs.items()}
                    for dk in dg_s.keys():
                        diag_d[str(dk)] = np.asarray(dg_s[dk][()])
                    s_entry["diagnostics"] = diag_d
                states_out[sname] = s_entry

            return {
                "schema_name": str(root_attrs.get("schema_name", "lorrax.forces")),
                "schema_version": ver,
                "attrs": root_attrs,
                "system": sys_dict,
                "calculation": calc_dict,
                "states": states_out,
            }

    if mesh is not None:
        return rank0_read_payload(target, stage="forces.read_h5", read=_read, mesh=mesh)
    return _read()


def merge_forces_h5(
    dst: str | os.PathLike,
    srcs: Sequence[str | os.PathLike],
    *,
    mesh=None,
    overwrite: bool = True,
) -> Path:
    """Atomically merge multiple committed ``forces.h5`` files with identical ``system_basis_fingerprint``."""
    from common.collectives import rank0_atomic_file_transaction
    from file_io.commit_state import (
        agreed_path_exists,
        assert_committed,
        create_aligned_h5,
        open_h5_settled,
        prestripe_new_file,
        rank0_read_payload,
        set_commit_state,
    )

    src_paths = [Path(s) for s in srcs]
    if not src_paths:
        raise ValueError("GATE forces_empty: merge_forces_h5 requires at least one source forces.h5 file")
    for sp in src_paths:
        if not agreed_path_exists(sp, is_file=True, mesh=mesh):
            raise FileNotFoundError(f"merge_forces_h5: source file not found: {sp}")
    target = Path(dst)

    def _check_sources() -> list[tuple[str, list[str]]]:
        info: list[tuple[str, list[str]]] = []
        for sp in src_paths:
            with open_h5_settled(str(sp), "r") as fh:
                assert_committed(fh, path=str(sp))
                cur_fp = str(_decode_attr(fh.attrs.get("system_basis_fingerprint", "")))
                names_here: list[str] = []
                if "states" in fh:
                    raw_names = _decode_attr(fh.attrs.get("state_names", list(fh["states"].keys())))
                    names_here = (
                        [str(n) for n in raw_names if str(n) in fh["states"]]
                        if isinstance(raw_names, list)
                        else list(fh["states"].keys())
                    )
                info.append((cur_fp, names_here))
        return info

    src_info = rank0_read_payload(
        str(src_paths[0]), stage="forces.check_merge_sources", read=_check_sources, mesh=mesh,
    )
    ref_fp = src_info[0][0]
    for sp, (cur_fp, _names) in zip(src_paths[1:], src_info[1:]):
        if cur_fp != ref_fp:
            raise ValueError(
                f"GATE forces_h5_mismatch: got: {sp} fingerprint {cur_fp!r} != {ref_fp!r} ({src_paths[0]}); "
                "want: identical system_basis_fingerprint; why: cannot merge forces from incompatible runs; "
                "fix: merge only files from the same crystal geometry, basis, and physics flags."
            )
    if not overwrite:
        seen_merge: set[str] = set()
        for _fp, names_here in src_info:
            for sname in names_here:
                if sname in seen_merge:
                    raise ValueError(
                        f"GATE forces_state_name: got: duplicate state {sname!r} during merge; "
                        "want: distinct state names (or overwrite=True)."
                    )
                seen_merge.add(sname)

    def _write(staging: str) -> None:
        prestripe_new_file(staging, expected_bytes=65536 * len(src_paths))
        handles = []
        try:
            for sp in src_paths:
                fh = open_h5_settled(str(sp), "r")
                handles.append(fh)
                assert_committed(fh, path=str(sp))
            state_src: dict[str, Any] = {}
            order: list[str] = []
            for fh, (_fp, names_here) in zip(handles, src_info):
                for sname in names_here:
                    if sname not in state_src:
                        order.append(sname)
                    state_src[sname] = fh
            with create_aligned_h5(staging, align_bytes=0) as out:
                set_commit_state(out, False)
                for k, v in handles[0].attrs.items():
                    if str(k) != "state_names":
                        out.attrs[k] = v
                _set_attr_safe(out.attrs, "state_names", order)
                handles[0].copy("system", out, name="system")
                handles[0].copy("calculation", out, name="calculation")
                st_out = out.create_group("states")
                for sname in order:
                    state_src[sname].copy(f"states/{sname}", st_out, name=sname)
                set_commit_state(out, True)
        finally:
            for fh in handles:
                fh.close()

    def _validate(staging: str) -> None:
        with open_h5_settled(staging, "r") as h5:
            assert_committed(h5, path=staging)
            if "states" not in h5 or len(h5["states"]) == 0:
                raise ValueError(f"GATE forces_h5_corrupt: merged file {staging} has no /states")

    rank0_atomic_file_transaction(target, stage="forces.merge_h5", write=_write, validate_file=_validate)
    return target


def format_forces_state_card(
    state_name: str,
    record: ForceStateRecord,
    system: ForceSystem,
    run_meta: ForceRunMetadata,
) -> tuple[str, list[tuple[str, str]], list[str]]:
    """Format a <= 92-col ASCII (+ ``·``/``†``) ``emit_milestone`` card for one force state."""
    from common.report_blocks import table_lines

    c = RY_PER_BOHR_TO_EV_PER_ANG
    f_ry = np.asarray(record.total_force_ry_bohr, dtype=np.float64)
    f_ev = f_ry * c
    diag = compute_force_diagnostics(f_ry, components=record.components_ry_bohr)
    diag.update(record.diagnostics or {})

    if run_meta.tail_kept_mask is not None:
        mask = np.asarray(run_meta.tail_kept_mask, dtype=bool).reshape(-1)
        n_kept = int(np.count_nonzero(mask))
        n_q_tot = int(mask.size)
    else:
        n_kept = int(run_meta.n_q)
        n_q_tot = int(run_meta.n_q)
    n_drop = max(0, n_q_tot - n_kept)
    edge_ev = float(run_meta.edge_ry) * RYD_TO_EV if run_meta.edge_ry else float(run_meta.stored_band_edge_ev)

    title = f"Forces · {state_name} ({record.kind})"
    details: list[tuple[str, str]] = [
        (
            "basis",
            f"{run_meta.n_stored} bands (edge {run_meta.stored_band_edge_ev:.1f} eV) · "
            f"{run_meta.n_mu} pts · {run_meta.n_nu} nu · {run_meta.n_tau} tau",
        ),
        ("band tail", f"{n_kept}/{n_q_tot} q kept ({n_drop} dropped) · edge {edge_ev:.1f} eV"),
        (
            "head / sym",
            f"head={run_meta.head_correction} ({'included' if record.head_included else 'excluded'}) · "
            f"sym={'yes' if record.symmetrized else 'no'} · nlcc={'on' if run_meta.nlcc else 'off'}",
        ),
    ]
    if record.energies_ry:
        e_items = [f"{k}={float(v) * RYD_TO_EV:.4f} eV" for k, v in list(record.energies_ry.items())[:4]]
        details.append(("energies", " · ".join(e_items)))
    cg_parts = []
    if "cg_response_steps" in diag:
        res_s = f" ({float(diag['cg_response_residual']):.1e})" if "cg_response_residual" in diag else ""
        cg_parts.append(f"resp {int(diag['cg_response_steps'])}{res_s}")
    if "cg_border_steps" in diag:
        res_b = f" ({float(diag['cg_border_residual']):.1e})" if "cg_border_residual" in diag else ""
        cg_parts.append(f"border {int(diag['cg_border_steps'])}{res_b}")
    if "cg_above_steps" in diag:
        res_a = f" ({float(diag['cg_above_residual']):.1e})" if "cg_above_residual" in diag else ""
        cg_parts.append(f"above {int(diag['cg_above_steps'])}{res_a}")
    if cg_parts:
        details.append(("CG steps", " · ".join(cg_parts)))
    details.append((
        "ASR check",
        f"|sum F|={float(diag['asr_net_norm_ev_a']):.2e} eV/A · "
        f"{float(diag['asr_per_atom_max_ev_a']):.2e} eV/A/at ({float(diag['asr_sqrt_n_rel_rms_pct']):.2f}% rms)",
    ))

    # Every raw_line is prefixed by 13 spaces in milestone_card -> keep each line <= 79 cols!
    raw_lines: list[str] = []
    if record.components_ry_bohr:
        has_rpa_split = ("exchange_minus_xc" in record.components_ry_bohr and "rpa_correlation" in record.components_ry_bohr)
        comp_rows = []
        for ck, carr in record.components_ry_bohr.items():
            ca_ev = np.asarray(carr, dtype=np.float64) * c
            c_max = float(np.max(np.abs(ca_ev))) if ca_ev.size else 0.0
            c_rms = float(np.sqrt(np.mean(ca_ev ** 2))) if ca_ev.size else 0.0
            c_net = float(np.linalg.norm(np.sum(ca_ev, axis=0))) if ca_ev.size else 0.0
            lbl = f"{ck}†" if (has_rpa_split and ck in ("exchange_minus_xc", "rpa_correlation")) else str(ck)
            comp_rows.append((lbl[:22], f"{c_max:12.5f}", f"{c_rms:12.5f}", f"{c_net:13.3e}"))
        comp_rows.append((
            "total",
            f"{float(diag['max_abs_force_ev_a']):12.5f}",
            f"{float(diag['rms_force_ev_a']):12.5f}",
            f"{float(diag['asr_net_norm_ev_a']):13.3e}",
        ))
        legend = (("†", "split omits cancelling q+G=0 term; sum is physical"),) if has_rpa_split else ()
        raw_lines.extend(table_lines(
            ("Component", "max|F| (eV/A)", "RMS (eV/A)", "|sum F| (eV/A)"),
            comp_rows,
            widths=(22, 13, 12, 14),
            align="lrrr",
            indent=0,
            legend=legend,
        ))
        raw_lines.append("")

    nat = system.nat
    syms = system.atom_symbols
    norms = np.linalg.norm(f_ev, axis=1) if nat > 0 else np.zeros((0,), dtype=np.float64)
    if nat <= _FORCE_REPORT_MAX_ALL_ATOMS:
        order = list(range(nat))
        footer = None
    else:
        order = np.argsort(-norms, kind="mergesort")[:_FORCE_REPORT_TOP_ATOMS].tolist()
        footer = f"Top {_FORCE_REPORT_TOP_ATOMS} of {nat} atoms by |F|; full table in forces.h5 (/states/{state_name})"
    atom_rows = [
        (
            f"{idx + 1:d}",
            syms[idx],
            f"{f_ev[idx, 0]:+11.5f}",
            f"{f_ev[idx, 1]:+11.5f}",
            f"{f_ev[idx, 2]:+11.5f}",
            f"{norms[idx]:10.5f}",
        )
        for idx in order
    ]
    raw_lines.extend(table_lines(
        ("Atom", "El", "Fx (eV/A)", "Fy (eV/A)", "Fz (eV/A)", "|F| (eV/A)"),
        atom_rows,
        widths=(5, 3, 11, 11, 11, 10),
        align="rlrrrr",
        indent=0,
    ))
    if footer is not None:
        raw_lines.append(footer[:79])
    return title, details, raw_lines
