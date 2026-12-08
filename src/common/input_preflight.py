"""Upfront input-file preflight and shared ``INPUT FILES`` card for all LORRAX drivers.

Every driver calls :func:`validate_input_files` once at startup (immediately
after reading the deck / WFN header, before Stage 1 compute begins).  Rank 0
inspects file existence, byte sizes, and lightweight HDF5/text metadata (no
bulk arrays are read) and broadcasts both the verified summary rows and any
refusal message across MPI ranks via :func:`common.collectives.rank0_read`.

Missing, unreadable, mismatched, or band-deficient inputs fail immediately with
an actionable ``GATE input_*`` error naming the exact upstream driver to run,
instead of aborting hours into a calculation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from common.report_blocks import fmt_bytes, table_lines


@dataclass(frozen=True)
class InputFileSpec:
    """Declaration of one input file a driver reads."""

    role: str
    path: str | None
    kind: str = "generic"          # deck|wfn|centroids|restart|dipole|kin_ion|parallel_transport|eqp|qp_rotations|zeta|galerkin_cache|upf|generic
    required: bool = True
    remedy: str = ""
    min_bands: int | None = None
    expected_nk: int | None = None
    expected_nspinor: int | None = None
    need_W: bool = True
    note: str = ""                 # optional precomputed note (e.g. orbit closure)


@dataclass(frozen=True)
class InputFileRow:
    """One verified row for the top-of-log ``INPUT FILES`` table."""

    role: str
    filename: str
    size: str
    details: str


_DEFAULT_REMEDY = {
    "wfn": "check `wfn_file` in the input deck and ensure pw2bgw produced WFN.h5",
    "centroids": "run `python -m centroid.kmeans_cli -i deck.in` to generate the centroid table",
    "dipole": "run `python -m psp.get_dipole_mtxels -i deck.in` to generate dipole.h5",
    "kin_ion": "run `python -m gw.kin_ion_io -i deck.in` to generate kin_ion.h5",
    "parallel_transport": (
        "run `python -m psp.get_dipole_mtxels -i deck.in` (without --no-parallel-transport) "
        "or set `sc_head_update = dft_velocity`"
    ),
    "restart": "run GWJAX (`python -m gw.gw_jax -i deck.in` with `write_restart_tensors = true`) first",
    "eqp": "run GWJAX (`python -m gw.gw_jax -i deck.in`) to produce eqp1.dat, or remove `eqp_corrections` to use DFT energies",
    "qp_rotations": "run GWJAX with full-matrix QP output to produce qp_wfn_rotations.h5",
    "zeta": "run GWJAX with full-BZ zeta output (`write_zeta = true`) first, or pass `--vq-mode refit`",
    "upf": "place the QE pseudopotential *.upf file(s) in the run directory",
    "deck": "check the `-i` / `--input` path",
}


def _remedy(spec: InputFileSpec) -> str:
    return spec.remedy or _DEFAULT_REMEDY.get(spec.kind, f"check `{spec.role}` path in the input deck")


def _band_slice(lo: int, hi: int) -> str:
    return f"[{int(lo) + 1}:{int(hi)}]"


def _open_h5(path: str):
    from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
    return open_h5_settled(path, "r", settle_s=GUARD_SETTLE_S)


def _read_scalar_h5(h5, name: str):
    if name in h5.attrs:
        return h5.attrs[name]
    if name in h5:
        arr = np.asarray(h5[name])
        return arr.item() if arr.ndim == 0 else arr.reshape(-1)[0]
    return None


def _inspect_eqp(path: str, spec: InputFileSpec) -> tuple[str, str | None]:
    """Validate BerkeleyGW eqp*.dat header and band coverage (fast text scan)."""
    n_k = 0
    bands: list[int] = []
    cur_bands: list[int] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                parts = raw.split()
                if not parts or parts[0].startswith("#"):
                    continue
                if len(parts) == 4:
                    try:
                        int(parts[0])
                    except ValueError:
                        # k-block header: kx ky kz nb
                        if cur_bands and not bands:
                            bands = cur_bands
                        cur_bands = []
                        n_k += 1
                        continue
                    # band row: spin band E_DFT E_QP
                    cur_bands.append(int(parts[1]))
    except OSError as exc:
        return "unreadable", (
            f"GATE input_file_invalid: cannot read {spec.role} ({os.path.basename(path)}): {exc}; "
            f"fix: {_remedy(spec)}"
        )
    if cur_bands and not bands:
        bands = cur_bands
    if n_k == 0 or not bands:
        return "invalid", (
            f"GATE input_eqp_invalid: {os.path.basename(path)} contains no valid k-blocks or band rows; "
            f"want: BerkeleyGW eqp1.dat from a GWJAX run; fix: {_remedy(spec)}"
        )
    b_lo, b_hi = min(bands), max(bands)
    if spec.min_bands is not None and b_hi < int(spec.min_bands):
        return f"{n_k} k, bands [{b_lo}:{b_hi}]", (
            f"GATE input_bands_insufficient: {spec.role} ({os.path.basename(path)}) ends at band {b_hi}; "
            f"want: at least band {int(spec.min_bands)}; fix: widen `ncond` in GWJAX or reduce BSE conduction bands"
        )
    k_lbl = f"{n_k} IBZ k" if (spec.expected_nk and n_k < int(spec.expected_nk)) else f"{n_k} k"
    return f"{k_lbl}, bands [{b_lo}:{b_hi}]", None


def _inspect_centroids(path: str, spec: InputFileSpec) -> tuple[str, str | None]:
    """Count centroid rows and inspect optional header without loading into JAX."""
    n_rows = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if s and not s.startswith("#"):
                    n_rows += 1
    except OSError as exc:
        return "unreadable", (
            f"GATE input_file_invalid: cannot read {spec.role} ({os.path.basename(path)}): {exc}; "
            f"fix: {_remedy(spec)}"
        )
    if n_rows == 0:
        return "empty", (
            f"GATE input_file_invalid: {spec.role} ({os.path.basename(path)}) has 0 centroid rows; "
            f"fix: {_remedy(spec)}"
        )
    extra = f" ({spec.note})" if spec.note else ""
    return f"{n_rows} sites{extra}", None


def _inspect_h5(path: str, spec: InputFileSpec) -> tuple[str, str | None]:
    """Lightweight HDF5 metadata/shape validation (never reads bulk arrays)."""
    name = os.path.basename(path)
    try:
        with _open_h5(path) as h5:
            if spec.kind == "dipole":
                attrs = h5.attrs
                nb_have = None
                nk_stored = None
                k_mode = ""
                if "dipole_cart" in h5:
                    ds = h5["dipole_cart"]
                    shape = tuple(int(v) for v in ds.shape)
                    if len(shape) >= 4:
                        nk_stored = shape[1]
                        nb_have = shape[-1]
                        k_mode = str(ds.attrs.get("k_storage", "")).lower()
                elif "band_energies" in h5:
                    shape = tuple(int(v) for v in h5["band_energies"].shape)
                    if len(shape) >= 2:
                        nk_stored = shape[0]
                        nb_have = shape[-1]
                else:
                    return "invalid HDF5", (
                        f"GATE input_file_invalid: {name} is missing `dipole_cart` / `band_energies`; "
                        f"fix: {_remedy(spec)}"
                    )
                if (spec.expected_nspinor and "prov_nspinor" in attrs
                        and int(attrs["prov_nspinor"]) != int(spec.expected_nspinor)):
                    return "nspinor mismatch", (
                        f"GATE input_wfn_mismatch: {name} has nspinor={int(attrs['prov_nspinor'])}, "
                        f"want: {int(spec.expected_nspinor)} (WFN); fix: {_remedy(spec)}"
                    )
                if spec.min_bands is not None and nb_have is not None and nb_have < int(spec.min_bands):
                    return f"bands [1:{nb_have}]", (
                        f"GATE input_bands_insufficient: {name} carries {nb_have} bands; "
                        f"want: at least {int(spec.min_bands)} bands; fix: regenerate {name} with more bands "
                        f"(`python -m psp.get_dipole_mtxels -i deck.in`) or reduce `nband`"
                    )
                k_txt = ""
                if nk_stored is not None:
                    is_ibz = "ibz" in k_mode or (spec.expected_nk and nk_stored < int(spec.expected_nk))
                    k_txt = f"{nk_stored} IBZ k" if is_ibz else f"{nk_stored} k"
                b_txt = f"bands [1:{nb_have}]" if nb_have is not None else ""
                parts = [p for p in (k_txt, b_txt) if p]
                return (", ".join(parts) + ", WFN ok") if parts else "ok", None

            if spec.kind == "kin_ion":
                if "kin_ion" not in h5:
                    return "invalid HDF5", (
                        f"GATE input_file_invalid: {name} is missing dataset `kin_ion`; "
                        f"fix: {_remedy(spec)}"
                    )
                ds = h5["kin_ion"]
                attrs = ds.attrs
                nb_have = int(attrs["nb"]) if "nb" in attrs else (int(ds.shape[-1]) if ds.ndim >= 2 else None)
                nk_have = int(attrs["nk"]) if "nk" in attrs else (int(ds.shape[0]) if ds.ndim >= 1 else None)
                nrk = int(attrs.get("nrk", nk_have)) if nk_have is not None else None
                if bool(attrs.get("has_hartree", False)):
                    return "retired format", (
                        f"GATE input_file_invalid: {name} has retired `has_hartree=True`; "
                        f"fix: {_remedy(spec)}"
                    )
                if (spec.expected_nspinor and "nspinor" in attrs
                        and int(attrs["nspinor"]) != int(spec.expected_nspinor)):
                    return "nspinor mismatch", (
                        f"GATE input_wfn_mismatch: {name} has nspinor={int(attrs['nspinor'])}, "
                        f"want: {int(spec.expected_nspinor)}; fix: {_remedy(spec)}"
                    )
                if spec.expected_nk and nk_have is not None and nk_have != int(spec.expected_nk):
                    return f"nk={nk_have} mismatch", (
                        f"GATE input_wfn_mismatch: {name} has nk={nk_have}, "
                        f"want: {int(spec.expected_nk)}; fix: {_remedy(spec)}"
                    )
                if spec.min_bands is not None and nb_have is not None and nb_have < int(spec.min_bands):
                    return f"bands [1:{nb_have}]", (
                        f"GATE input_bands_insufficient: {name} carries {nb_have} bands; "
                        f"want: at least {int(spec.min_bands)} protected bands; fix: {_remedy(spec)}"
                    )
                k_txt = (f"{nrk} IBZ k" if (nrk is not None and nk_have is not None and nrk < nk_have)
                         else f"{nk_have} k" if nk_have is not None else "")
                b_txt = f"bands [1:{nb_have}]" if nb_have is not None else ""
                parts = [p for p in (k_txt, b_txt) if p]
                return (", ".join(parts) + ", WFN ok") if parts else "ok", None

            if spec.kind == "parallel_transport":
                b0 = _read_scalar_h5(h5, "band_start")
                b1 = _read_scalar_h5(h5, "band_stop")
                nb_have = int(b1) if b1 is not None else None
                if nb_have is None and "links" in h5:
                    nb_have = int(h5["links"].shape[-1])
                elif nb_have is None and "velocity_dft" in h5:
                    nb_have = int(h5["velocity_dft"].shape[-1])
                if spec.min_bands is not None and nb_have is not None and nb_have < int(spec.min_bands):
                    return f"bands [1:{nb_have}]", (
                        f"GATE input_bands_insufficient: {name} covers up to band {nb_have}; "
                        f"want: at least {int(spec.min_bands)}; fix: {_remedy(spec)}"
                    )
                b_txt = (_band_slice(int(b0), int(b1)) if (b0 is not None and b1 is not None)
                         else f"[1:{nb_have}]" if nb_have is not None else "")
                k_txt = (f"{int(h5['links'].shape[0])} IBZ links" if "links" in h5
                         else f"{int(h5['velocity_dft'].shape[1])} k vel" if "velocity_dft" in h5 else "")
                parts = [p for p in (k_txt, f"bands {b_txt}" if b_txt else "") if p]
                note = f" ({spec.note})" if spec.note else ""
                return (", ".join(parts) + note) if parts else (spec.note or "ok"), None

            if spec.kind == "restart":
                has_w = any(k in h5 for k in ("W0_qmunu", "W_q", "W0_q"))
                has_v = any(k in h5 for k in ("V_q", "V_qmunu", "Vq"))
                if spec.need_W and not has_w and not has_v:
                    return "missing W/V", (
                        f"GATE input_file_invalid: {name} does not hold GW/BSE restart tensors (W0_qmunu / V_q); "
                        f"fix: {_remedy(spec)}"
                    )
                n_mu = None
                for k in ("W0_qmunu", "V_q", "V_qmunu", "psi_at_centroids", "psi_mu"):
                    if k in h5 and h5[k].ndim >= 2:
                        n_mu = int(h5[k].shape[-1])
                        break
                kgrid = h5.attrs.get("kgrid")
                if kgrid is None and "kgrid" in h5:
                    kgrid = np.asarray(h5["kgrid"][()]).reshape(-1)
                kg_s = (f"{int(kgrid[0])}x{int(kgrid[1])}x{int(kgrid[2])} k"
                        if (kgrid is not None and len(kgrid) >= 3) else "")
                mu_s = f"{n_mu} centroids" if n_mu is not None else ""
                parts = [p for p in (mu_s, kg_s) if p]
                return ", ".join(parts) if parts else "ok", None

            if spec.kind == "qp_rotations":
                if "U_mnk" not in h5 or "E_qp_nk_rydberg" not in h5:
                    return "invalid HDF5", (
                        f"GATE input_file_invalid: {name} is missing `U_mnk` / `E_qp_nk_rydberg`; "
                        f"fix: {_remedy(spec)}"
                    )
                br = np.asarray(h5["band_range"][()], dtype=np.int64).reshape(-1) if "band_range" in h5 else None
                nk_r = int(h5["U_mnk"].shape[0])
                b_txt = f"bands [{int(br[0]) + 1}:{int(br[1])}]" if (br is not None and br.size == 2) else ""
                if spec.min_bands is not None and br is not None and br.size == 2 and int(br[1]) < int(spec.min_bands):
                    return b_txt, (
                        f"GATE input_bands_insufficient: {name} covers {b_txt}; "
                        f"want: at least band {int(spec.min_bands)}; fix: {_remedy(spec)}"
                    )
                return ", ".join(p for p in (f"{nk_r} k", b_txt) if p) or "ok", None

            if spec.kind == "zeta":
                n_q = n_mu = None
                for k in ("zeta_q", "zeta", "Zeta_q"):
                    if k in h5 and h5[k].ndim >= 2:
                        n_q = int(h5[k].shape[0])
                        n_mu = int(h5[k].shape[1])
                        break
                parts = [p for p in (f"{n_q} q" if n_q else "", f"{n_mu} centroids" if n_mu else "") if p]
                return ", ".join(parts) if parts else "ok", None

            return spec.note or "ok", None
    except Exception as exc:  # noqa: BLE001
        return "unreadable", (
            f"GATE input_file_invalid: cannot open {spec.role} ({name}): {exc}; "
            f"fix: {_remedy(spec)}"
        )


def _inspect_one(spec: InputFileSpec) -> tuple[InputFileRow | None, str | None]:
    """Inspect one InputFileSpec on rank 0."""
    if not spec.path:
        if spec.required:
            return None, (
                f"GATE input_file_missing: required {spec.role} was not specified; "
                f"fix: {_remedy(spec)}"
            )
        return None, None
    path = os.fspath(spec.path)
    name = os.path.basename(path)
    if not os.path.isfile(path):
        if spec.kind == "galerkin_cache" and not spec.required:
            return InputFileRow(spec.role, name, "-", spec.note or "not cached (will fit)"), None
        if not spec.required:
            return (InputFileRow(spec.role, name, "-", spec.note) if spec.note else None), None
        return None, (
            f"GATE input_file_missing: {spec.role} not found at {path}; "
            f"fix: {_remedy(spec)}"
        )
    try:
        size_str = fmt_bytes(os.path.getsize(path))
    except OSError:
        size_str = "-"

    if spec.kind == "wfn":
        return InputFileRow(spec.role, name, size_str, spec.note or "ok"), None
    if spec.kind in ("deck", "upf", "generic", "galerkin_cache"):
        return InputFileRow(spec.role, name, size_str, spec.note or "ok"), None
    if spec.kind == "centroids":
        detail, err = _inspect_centroids(path, spec)
        return InputFileRow(spec.role, name, size_str, detail), err
    if spec.kind == "eqp":
        detail, err = _inspect_eqp(path, spec)
        return InputFileRow(spec.role, name, size_str, detail), err
    detail, err = _inspect_h5(path, spec)
    return InputFileRow(spec.role, name, size_str, detail), err


def validate_input_files(
    specs: Sequence[InputFileSpec],
    *,
    strict: bool = True,
    collective: bool = True,
    stage: str = "input_preflight",
) -> list[InputFileRow]:
    """Inspect all declared input files up front (rank-0 metadata read + broadcast).

    When ``strict=True`` (default for live driver runs), raises ``ValueError``
    with a ``GATE input_*`` message on the first missing, unreadable,
    mismatched, or band-deficient required input file so runs fail cleanly
    before Stage 1 compute begins.
    """
    def _run_on_rank0():
        out_rows: list[tuple[str, str, str, str]] = []
        errors: list[str] = []
        for sp in specs:
            row, err = _inspect_one(sp)
            if err is not None:
                errors.append(err)
            if row is not None:
                out_rows.append((row.role, row.filename, row.size, row.details))
        return out_rows, errors

    if collective:
        try:
            from common.collectives import rank0_read
            key = f"preflight:{stage}:" + ",".join(
                f"{s.role}={os.path.basename(str(s.path or ''))}" for s in specs
            )
            raw_rows, errors = rank0_read(key, stage=stage, read=_run_on_rank0)
        except Exception:  # noqa: BLE001 - single-process / pre-mesh fallback
            raw_rows, errors = _run_on_rank0()
    else:
        raw_rows, errors = _run_on_rank0()

    if strict and errors:
        raise ValueError(errors[0])
    return [InputFileRow(*r) for r in raw_rows]


def input_files_table_lines(rows: Sequence[InputFileRow]) -> list[str]:
    """Render the upfront ``INPUT FILES`` table (<= 92 cols)."""
    if not rows:
        return []
    role_w = min(max(12, *(len(r.role) for r in rows)), 22)
    file_w = min(max(12, *(len(r.filename) for r in rows)), 26)
    size_w = min(max(6, *(len(r.size) for r in rows)), 9)
    # 2 (indent) + role_w + 1 + file_w + 1 + size_w + 1 + details <= 92
    det_room = max(20, 92 - 2 - role_w - 1 - file_w - 1 - size_w - 1)
    table_rows = []
    for r in rows:
        det = r.details if len(r.details) <= det_room else r.details[:det_room - 3].rstrip() + "..."
        fname = r.filename if len(r.filename) <= file_w else r.filename[:file_w - 3] + "..."
        table_rows.append((r.role[:role_w], fname, r.size, det))
    return table_lines(
        ("role", "file", "size", "status / details"),
        table_rows,
        widths=(role_w, file_w, size_w, det_room),
        align="llrl",
    )


__all__ = [
    "InputFileRow",
    "InputFileSpec",
    "input_files_table_lines",
    "validate_input_files",
]
