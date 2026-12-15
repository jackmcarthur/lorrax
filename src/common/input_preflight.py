"""Upfront input-file preflight and shared ``INPUT FILES`` table for all LORRAX drivers.

Rank 0 verifies existence, byte sizes, and lightweight HDF5/text metadata before
Stage 1 compute, broadcasting rows and errors via :func:`common.collectives.rank0_read`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from common.report_blocks import fmt_bytes, table_lines


@dataclass(frozen=True)
class InputFileSpec:
    role: str
    path: str | None
    kind: str = "generic"
    required: bool = True
    remedy: str = ""
    min_bands: int | None = None
    expected_nk: int | None = None
    expected_nspinor: int | None = None
    expected_wfn_fingerprint: str | None = None
    need_W: bool = True
    note: str = ""


@dataclass(frozen=True)
class InputFileRow:
    role: str
    filename: str
    size: str
    details: str


_REMEDIES = {
    "wfn": "check `wfn_file` in the deck and ensure pw2bgw or `python -m file_io.qe2wfn` produced WFN.h5",
    "centroids": "run `python -m centroid.kmeans_cli -i deck.in` to generate centroids",
    "dipole": "run `python -m psp.get_dipole_mtxels -i deck.in` to generate dipole.h5",
    "kin_ion": "run `python -m gw.kin_ion_io -i deck.in` to generate kin_ion.h5",
    "parallel_transport": "run `python -m psp.get_dipole_mtxels -i deck.in` or set `sc_head_update = dft_velocity`",
    "restart": "run GWJAX (`python -m gw.gw_jax -i deck.in` with `write_restart_tensors = true`) first",
    "eqp": "run GWJAX (`python -m gw.gw_jax -i deck.in`) to produce eqp1.dat, or drop `eqp_corrections`",
    "qp_rotations": "run GWJAX with full-matrix QP output to produce qp_wfn_rotations.h5",
    "zeta": "run GWJAX with `write_zeta_file = true` first, or pass `--vq-mode refit`",
    "upf": "stage the QE pseudopotential *.upf file(s) in the run directory",
    "deck": "check the `-i` / `--input` path",
}


def _gate(code: str, msg: str, sp: InputFileSpec) -> str:
    fix = sp.remedy or _REMEDIES.get(sp.kind, f"check `{sp.role}` path in the input deck")
    return f"GATE {code}: {msg}; fix: {fix}"


def _scalar_h5(h5, key: str):
    if key in h5.attrs:
        return h5.attrs[key]
    if key in h5:
        arr = np.asarray(h5[key])
        return arr.item() if arr.ndim == 0 else arr.reshape(-1)[0]
    return None


def _parse_eqp_body_row(raw: str) -> tuple[int, int, float, float] | None:
    """Parse one BGW ``(2i8, 2f15.9)`` eqp body row, with ``.split()`` fallback."""
    line = raw.rstrip("\r\n")
    if len(line) >= 46:
        try:
            ispin = int(line[0:8])
            iband = int(line[8:16])
            edft = float(line[16:31])
            eqp = float(line[31:46])
            if ispin >= 1 and iband >= 1:
                return ispin, iband, edft, eqp
        except ValueError:
            pass
    parts = line.split()
    if len(parts) >= 4:
        try:
            ispin = int(parts[0])
            iband = int(parts[1])
            edft = float(parts[2])
            eqp = float(parts[3])
            if ispin >= 1 and iband >= 1:
                return ispin, iband, edft, eqp
        except ValueError:
            pass
    return None


def _inspect_eqp(path: str, sp: InputFileSpec) -> tuple[str, str | None]:
    n_k, bands, cur = 0, [], []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                parts = raw.split()
                if not parts or parts[0].startswith("#"):
                    continue
                body = _parse_eqp_body_row(raw) if n_k > 0 else None
                if body is not None:
                    cur.append(body[1])
                    continue
                if len(parts) == 4:
                    try:
                        float(parts[0])
                        float(parts[1])
                        float(parts[2])
                        int(parts[3])
                    except ValueError:
                        continue
                    if cur and not bands:
                        bands = cur
                    cur, n_k = [], n_k + 1
    except OSError as exc:
        return "unreadable", _gate("input_file_invalid", f"cannot read {sp.role} ({os.path.basename(path)}): {exc}", sp)
    bands = bands or cur
    if not n_k or not bands:
        return "invalid", _gate("input_eqp_invalid", f"{os.path.basename(path)} has no valid k-blocks or bands", sp)
    lo, hi = min(bands), max(bands)
    if sp.min_bands is not None and hi < int(sp.min_bands):
        return f"{n_k} k, bands [{lo}:{hi}]", (
            f"GATE input_bands_insufficient: {sp.role} ({os.path.basename(path)}) ends at band {hi}; "
            f"want: at least band {int(sp.min_bands)}; fix: widen `ncond` in GWJAX or reduce BSE conduction bands"
        )
    k_lbl = f"{n_k} IBZ k" if (sp.expected_nk and n_k < int(sp.expected_nk)) else f"{n_k} k"
    return f"{k_lbl}, bands [{lo}:{hi}]", None


def _inspect_centroids(path: str, sp: InputFileSpec) -> tuple[str, str | None]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            n_rows = sum(1 for ln in fh if ln.strip() and not ln.lstrip().startswith("#"))
    except OSError as exc:
        return "unreadable", _gate("input_file_invalid", f"cannot read {sp.role} ({os.path.basename(path)}): {exc}", sp)
    if n_rows == 0:
        return "empty", _gate("input_file_invalid", f"{os.path.basename(path)} has 0 centroid rows", sp)
    return f"{n_rows} sites" + (f" ({sp.note})" if sp.note else ""), None


def _inspect_h5(path: str, sp: InputFileSpec) -> tuple[str, str | None]:
    from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
    name = os.path.basename(path)
    try:
        with open_h5_settled(path, "r", settle_s=GUARD_SETTLE_S) as h5:
            k = sp.kind
            if k == "dipole":
                if "dipole_cart" in h5:
                    ds = h5["dipole_cart"]
                    nk_s, nb = (int(ds.shape[1]), int(ds.shape[-1])) if ds.ndim >= 4 else (None, None)
                    k_mode = str(ds.attrs.get("k_storage", "")).lower()
                elif "band_energies" in h5:
                    sh = h5["band_energies"].shape
                    nk_s, nb, k_mode = (int(sh[0]), int(sh[-1]), "") if len(sh) >= 2 else (None, None, "")
                else:
                    return "invalid HDF5", _gate("input_file_invalid", f"{name} missing `dipole_cart`/`band_energies`", sp)
                if sp.expected_nspinor and "prov_nspinor" in h5.attrs and int(h5.attrs["prov_nspinor"]) != int(sp.expected_nspinor):
                    return "nspinor mismatch", _gate("input_wfn_mismatch", f"{name} nspinor={int(h5.attrs['prov_nspinor'])}, want {sp.expected_nspinor}", sp)
                wfn_verified = False
                if sp.expected_wfn_fingerprint:
                    raw_fp = h5.attrs.get("prov_wfn_sha256", h5.attrs.get("wfn_fingerprint"))
                    if isinstance(raw_fp, bytes):
                        raw_fp = raw_fp.decode("utf-8", "replace")
                    got_fp = str(raw_fp or "").strip()
                    if not got_fp:
                        return "unstamped WFN", _gate("input_wfn_mismatch", f"{name} lacks WFN fingerprint stamp (prov_wfn_sha256)", sp)
                    if got_fp != str(sp.expected_wfn_fingerprint):
                        return "WFN mismatch", _gate("input_wfn_mismatch", f"{name} WFN fingerprint mismatch ({got_fp[:12]} != {str(sp.expected_wfn_fingerprint)[:12]})", sp)
                    wfn_verified = True
                if sp.min_bands is not None and nb is not None and nb < int(sp.min_bands):
                    return f"bands [1:{nb}]", _gate("input_bands_insufficient", f"{name} has {nb} bands; want >= {sp.min_bands}", sp)
                from file_io.dipole import DIPOLE_FORMAT_ATTR, DIPOLE_FORMAT_VERSION
                _raw_fv = h5.attrs.get(DIPOLE_FORMAT_ATTR, 1)
                _fv = int(np.asarray(_raw_fv).reshape(-1)[0])
                if _fv != DIPOLE_FORMAT_VERSION:
                    return f"format v{_fv} (want v{DIPOLE_FORMAT_VERSION})", _gate(
                        "dipole_format_version",
                        f"{name} has dipole format version {_fv}; want {DIPOLE_FORMAT_VERSION} "
                        f"(pre-v{DIPOLE_FORMAT_VERSION} files may hold a velocity other than i[H, r])",
                        sp,
                    )
                k_txt = (f"{nk_s} IBZ k" if ("ibz" in k_mode or (sp.expected_nk and nk_s < int(sp.expected_nk))) else f"{nk_s} k") if nk_s else ""
                parts = [p for p in (k_txt, f"bands [1:{nb}]" if nb else "") if p]
                tag = ", WFN ok" if wfn_verified else ", shapes ok"
                return (", ".join(parts) + tag) if parts else ("WFN ok" if wfn_verified else "shapes ok"), None

            if k == "kin_ion":
                if "kin_ion" not in h5:
                    return "invalid HDF5", _gate("input_file_invalid", f"{name} missing dataset `kin_ion`", sp)
                ds = h5["kin_ion"]
                a = ds.attrs
                nb = int(a["nb"]) if "nb" in a else (int(ds.shape[-1]) if ds.ndim >= 2 else None)
                nk = int(a["nk"]) if "nk" in a else (int(ds.shape[0]) if ds.ndim >= 1 else None)
                nrk = int(a.get("nrk", nk)) if nk is not None else None
                if bool(a.get("has_hartree", False)):
                    return "retired format", _gate("input_file_invalid", f"{name} has retired `has_hartree=True`", sp)
                if sp.expected_nspinor and "nspinor" in a and int(a["nspinor"]) != int(sp.expected_nspinor):
                    return "nspinor mismatch", _gate("input_wfn_mismatch", f"{name} nspinor={int(a['nspinor'])}, want {sp.expected_nspinor}", sp)
                if sp.expected_nk and nk is not None and nk != int(sp.expected_nk):
                    return f"nk={nk} mismatch", _gate("input_wfn_mismatch", f"{name} nk={nk}, want {sp.expected_nk}", sp)
                wfn_verified = False
                if sp.expected_wfn_fingerprint:
                    got_fp = ""
                    for _src in (a, h5.attrs):
                        for _fk in ("prov_wfn_sha256", "wfn_fingerprint"):
                            raw_fp = _src.get(_fk)
                            if isinstance(raw_fp, bytes):
                                raw_fp = raw_fp.decode("utf-8", "replace")
                            cand = str(raw_fp or "").strip()
                            if cand:
                                got_fp = cand
                                break
                        if got_fp:
                            break
                    if not got_fp:
                        return "unstamped WFN", _gate("input_wfn_mismatch", f"{name} lacks WFN fingerprint stamp (prov_wfn_sha256 / wfn_fingerprint)", sp)
                    if got_fp != str(sp.expected_wfn_fingerprint):
                        return "WFN mismatch", _gate("input_wfn_mismatch", f"{name} WFN fingerprint mismatch ({got_fp[:12]} != {str(sp.expected_wfn_fingerprint)[:12]})", sp)
                    wfn_verified = True
                if sp.min_bands is not None and nb is not None and nb < int(sp.min_bands):
                    return f"bands [1:{nb}]", _gate("input_bands_insufficient", f"{name} has {nb} bands; want >= {sp.min_bands}", sp)
                k_txt = (f"{nrk} IBZ k" if (nrk is not None and nk is not None and nrk < nk) else f"{nk} k" if nk else "")
                parts = [p for p in (k_txt, f"bands [1:{nb}]" if nb else "") if p]
                tag = ", WFN ok" if wfn_verified else ", shapes ok"
                return (", ".join(parts) + tag) if parts else ("WFN ok" if wfn_verified else "shapes ok"), None

            if k == "parallel_transport":
                b0, b1 = _scalar_h5(h5, "band_start"), _scalar_h5(h5, "band_stop")
                nb = int(b1) if b1 is not None else (int(h5["links"].shape[-1]) if "links" in h5 else int(h5["velocity_dft"].shape[-1]) if "velocity_dft" in h5 else None)
                if sp.min_bands is not None and nb is not None and nb < int(sp.min_bands):
                    return f"bands [1:{nb}]", _gate("input_bands_insufficient", f"{name} covers band {nb}; want >= {sp.min_bands}", sp)
                b_txt = f"[{int(b0) + 1}:{int(b1)}]" if (b0 is not None and b1 is not None) else (f"[1:{nb}]" if nb else "")
                k_txt = f"{int(h5['links'].shape[0])} IBZ k" if "links" in h5 else (f"{int(h5['velocity_dft'].shape[1])} k vel" if "velocity_dft" in h5 else "")
                parts = [p for p in (k_txt, f"bands {b_txt}" if b_txt else "") if p]
                note = f" ({sp.note})" if sp.note else ""
                return (", ".join(parts) + note) if parts else (sp.note or "ok"), None

            if k == "restart":
                if sp.need_W:
                    w_key = next((key for key in ("W0_qmunu", "W_q", "W0_q") if key in h5), None)
                    if w_key is None:
                        return "missing W0", _gate("input_file_invalid", f"{name} missing screened W restart tensor (W0_qmunu/W_q/W0_q)", sp)
                    if "W0_ready" in h5[w_key].attrs and not bool(h5[w_key].attrs["W0_ready"]):
                        return "W0_ready=False", _gate("input_file_invalid", f"{name} has {w_key} with W0_ready=False (incomplete screened W0)", sp)
                n_mu = next((int(h5[key].shape[-1]) for key in ("W0_qmunu", "W_q", "W0_q", "V_q", "V_qmunu", "Vq", "psi_at_centroids", "psi_mu") if key in h5 and h5[key].ndim >= 2), None)
                kg = h5.attrs.get("kgrid")
                if kg is None and "kgrid" in h5:
                    kg = np.asarray(h5["kgrid"][()]).reshape(-1)
                parts = [p for p in (f"{n_mu} centroids" if n_mu else "", f"{int(kg[0])}x{int(kg[1])}x{int(kg[2])} k" if (kg is not None and len(kg) >= 3) else "") if p]
                return ", ".join(parts) or "ok", None

            if k == "qp_rotations":
                if "U_mnk" not in h5 or "E_qp_nk_rydberg" not in h5:
                    return "invalid HDF5", _gate("input_file_invalid", f"{name} missing `U_mnk`/`E_qp_nk_rydberg`", sp)
                br = np.asarray(h5["band_range"][()], dtype=np.int64).reshape(-1) if "band_range" in h5 else None
                b_txt = f"bands [{int(br[0]) + 1}:{int(br[1])}]" if (br is not None and br.size == 2) else ""
                if sp.min_bands is not None and br is not None and br.size == 2 and int(br[1]) < int(sp.min_bands):
                    return b_txt, _gate("input_bands_insufficient", f"{name} covers {b_txt}; want >= band {sp.min_bands}", sp)
                return ", ".join(p for p in (f"{int(h5['U_mnk'].shape[0])} k", b_txt) if p) or "ok", None

            if k == "zeta":
                key = next((key for key in ("zeta_q", "zeta", "Zeta_q") if key in h5 and h5[key].ndim >= 2), None)
                return (f"{int(h5[key].shape[0])} q, {int(h5[key].shape[1])} centroids" if key else "ok"), None

            return sp.note or "ok", None
    except Exception as exc:  # noqa: BLE001
        return "unreadable", _gate("input_file_invalid", f"cannot open {sp.role} ({name}): {exc}", sp)


def _inspect_one(sp: InputFileSpec) -> tuple[InputFileRow | None, str | None]:
    if not sp.path:
        return (None, _gate("input_file_missing", f"required {sp.role} was not specified", sp)) if sp.required else (None, None)
    path = os.fspath(sp.path)
    name = os.path.basename(path)
    if not os.path.isfile(path):
        if sp.kind == "galerkin_cache" and not sp.required:
            return InputFileRow(sp.role, name, "-", sp.note or "not cached (will fit)"), None
        if not sp.required:
            return (InputFileRow(sp.role, name, "-", sp.note) if sp.note else None), None
        return None, _gate("input_file_missing", f"{sp.role} not found at {path}", sp)
    try:
        sz = fmt_bytes(os.path.getsize(path))
    except OSError:
        sz = "-"
    if sp.kind in ("wfn", "deck", "upf", "generic", "galerkin_cache"):
        return InputFileRow(sp.role, name, sz, sp.note or "ok"), None
    fn = _inspect_centroids if sp.kind == "centroids" else _inspect_eqp if sp.kind == "eqp" else _inspect_h5
    detail, err = fn(path, sp)
    return InputFileRow(sp.role, name, sz, detail), err


def validate_input_files(
    specs: Sequence[InputFileSpec],
    *,
    strict: bool = True,
    collective: bool = True,
    stage: str = "input_preflight",
) -> list[InputFileRow]:
    """Verify declared inputs on rank 0 and broadcast rows + errors."""
    def _run():
        rows, errs = [], []
        for sp in specs:
            r, e = _inspect_one(sp)
            if e is not None:
                errs.append(e)
            if r is not None:
                rows.append((r.role, r.filename, r.size, r.details))
        return rows, errs

    if collective:
        from common.collectives import rank0_read
        key = f"preflight:{stage}"
        raw_rows, errs = rank0_read(key, stage=stage, read=_run)
    else:
        raw_rows, errs = _run()

    if strict and errs:
        raise ValueError("\n".join(errs))
    return [InputFileRow(*r) for r in raw_rows]


def input_files_table_lines(rows: Sequence[InputFileRow]) -> list[str]:
    """Render the upfront ``INPUT FILES`` table (<= 92 cols)."""
    if not rows:
        return []
    role_w = min(max(12, *(len(r.role) for r in rows)), 22)
    file_w = min(max(12, *(len(r.filename) for r in rows)), 26)
    size_w = min(max(6, *(len(r.size) for r in rows)), 9)
    det_w = max(20, 92 - 2 - role_w - 1 - file_w - 1 - size_w - 1)
    body = [
        (
            r.role[:role_w],
            r.filename if len(r.filename) <= file_w else r.filename[:file_w - 3] + "...",
            r.size,
            r.details if len(r.details) <= det_w else r.details[:det_w - 3].rstrip() + "...",
        )
        for r in rows
    ]
    return table_lines(("role", "file", "size", "status / details"), body, widths=(role_w, file_w, size_w, det_w), align="llrl")


__all__ = ["InputFileRow", "InputFileSpec", "input_files_table_lines", "validate_input_files"]
