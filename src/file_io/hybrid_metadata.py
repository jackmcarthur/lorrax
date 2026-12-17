"""Single-source-of-truth hybrid DFT starting-point provenance.

Standard BerkeleyGW ``WFN.h5`` (format version 1) stores only ``/mf_header/*``
and ``/wfns/*`` and has no built-in dataset or attribute for hybrid /
exact-exchange parameters.  ``file_io.qe2wfn`` therefore stamps three
BGW-compatible root HDF5 attributes on every converted ``WFN.h5``:

* ``exx_fraction``        — ``float64`` exact-exchange mixing ``alpha >= 0``
                            (``0.0`` for semilocal functionals such as PBE/LDA,
                            ``0.25`` for HSE06/PBE0, ``1.0`` for HF).
* ``screening_parameter`` — ``float64`` range-separation inverse length ``mu``
                            in ``bohr^-1`` (``0.0`` for global hybrids and
                            semilocal DFT; ``0.106`` bohr^-1 for HSE06).
* ``dft_functional``      — UTF-8 string functional label (e.g. ``"HSE"``,
                            ``"PBE0"``, ``"PBE"``).

:func:`resolve_hybrid_metadata` is the ONE resolver for downstream consumers
(``WfnLoader``, ``psp.get_onebody_mtxels``, ``gw.gw_jax``, ``gw.qsgw_head``):
``WFN.h5`` supplies the baseline, and Quantum ESPRESSO ``data-file-schema.xml``
overrides when present — cross-checking both sources and emitting an explicit
warning if both declare metadata and disagree.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from .commit_state import open_h5_settled, rank0_read_payload

log = logging.getLogger(f"lorrax.{__name__}")

WFN_ATTR_EXX_FRACTION = "exx_fraction"
WFN_ATTR_SCREENING_PARAMETER = "screening_parameter"
WFN_ATTR_DFT_FUNCTIONAL = "dft_functional"

_FLOAT_RTOL = 1.0e-6
_FLOAT_ATOL = 1.0e-9

__all__ = [
    "ResolvedHybridMetadata",
    "WFN_ATTR_DFT_FUNCTIONAL",
    "WFN_ATTR_EXX_FRACTION",
    "WFN_ATTR_SCREENING_PARAMETER",
    "read_qe_xml_hybrid_attrs",
    "read_wfn_hybrid_attrs",
    "resolve_hybrid_metadata",
    "resolve_wfn_hybrid_metadata",
    "write_wfn_hybrid_attrs",
]


@dataclass(frozen=True)
class ResolvedHybridMetadata:
    """Resolved hybrid exact-exchange starting-point parameters for one WFN."""

    exx_fraction: float = 0.0
    screening_parameter: float = 0.0
    dft_functional: str = ""
    source: str = "none"
    wfn_path: str | None = None
    xml_path: str | None = None
    mismatch_warnings: tuple[str, ...] = ()

    @property
    def is_hybrid(self) -> bool:
        """True iff exact-exchange mixing ``exx_fraction > 0``."""
        return float(self.exx_fraction) > 0.0

    @property
    def is_range_separated(self) -> bool:
        """True iff hybrid with finite range-separation ``screening_parameter > 0``."""
        return float(self.exx_fraction) > 0.0 and float(self.screening_parameter) > 0.0

    def summary_line(self) -> str:
        """Concise human-readable provenance summary for ``gw.out`` / logs."""
        func = self.dft_functional or ("HSE" if self.is_range_separated else "hybrid")
        if self.is_range_separated:
            scr = f"screening_parameter = {self.screening_parameter:.6g} bohr^-1"
        elif self.is_hybrid:
            scr = "unscreened (mu = 0, bare Coulomb)"
        else:
            scr = "semilocal (exx_fraction = 0)"
        if not self.is_hybrid:
            return f"{self.dft_functional or 'semilocal'} ({scr}; source: {self.source})"
        return (
            f"{func} (exx_fraction = {self.exx_fraction:.6g}, {scr}; "
            f"source: {self.source})"
        )


def _decode_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bytes, np.bytes_)):
        return bytes(val).decode("utf-8", errors="replace").strip()
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return _decode_str(val.item())
    return str(val).strip()


def _parse_nonneg_float(val: Any, *, name: str, where: str) -> float:
    if isinstance(val, (bytes, np.bytes_)):
        val = bytes(val).decode("ascii", errors="replace")
    if isinstance(val, np.ndarray) and val.size == 1:
        val = val.reshape(()).item()
    if isinstance(val, str):
        val = val.strip().replace("D", "E").replace("d", "e")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: invalid {name}={val!r} (expected float)") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(
            f"{where}: {name} must be finite and >= 0, got {out!r}"
        )
    return out


def write_wfn_hybrid_attrs(
    h5f,
    *,
    dft_functional: str = "",
    exx_fraction: float = 0.0,
    screening_parameter: float | None = None,
) -> None:
    """Stamp canonical hybrid-DFT provenance attrs onto an open ``WFN.h5`` root."""
    alpha = _parse_nonneg_float(
        exx_fraction, name=WFN_ATTR_EXX_FRACTION, where="write_wfn_hybrid_attrs",
    )
    mu = (
        0.0
        if screening_parameter is None
        else _parse_nonneg_float(
            screening_parameter,
            name=WFN_ATTR_SCREENING_PARAMETER,
            where="write_wfn_hybrid_attrs",
        )
    )
    func = _decode_str(dft_functional).upper()
    h5f.attrs[WFN_ATTR_DFT_FUNCTIONAL] = func
    h5f.attrs[WFN_ATTR_EXX_FRACTION] = np.float64(alpha)
    h5f.attrs[WFN_ATTR_SCREENING_PARAMETER] = np.float64(mu)


def read_wfn_hybrid_attrs(h5_or_path) -> dict[str, Any] | None:
    """Read hybrid provenance attrs from an open HDF5 file or ``WFN.h5`` path.

    Returns ``None`` when the file carries none of the canonical hybrid attrs
    (for example, a stock BerkeleyGW ``pw2bgw`` / ``wfn2hdf`` ``WFN.h5``).
    """
    if isinstance(h5_or_path, (str, os.PathLike)):
        path_str = os.fspath(h5_or_path)
        with open_h5_settled(path_str, "r") as handle:
            return read_wfn_hybrid_attrs(handle)

    attrs = getattr(h5_or_path, "attrs", None)
    if attrs is None:
        return None
    has_exx = WFN_ATTR_EXX_FRACTION in attrs
    has_scr = WFN_ATTR_SCREENING_PARAMETER in attrs
    has_func = WFN_ATTR_DFT_FUNCTIONAL in attrs
    if not (has_exx or has_scr or has_func):
        return None

    where = str(getattr(h5_or_path, "filename", "WFN.h5"))
    alpha = (
        _parse_nonneg_float(attrs[WFN_ATTR_EXX_FRACTION], name=WFN_ATTR_EXX_FRACTION, where=where)
        if has_exx else 0.0
    )
    mu = (
        _parse_nonneg_float(
            attrs[WFN_ATTR_SCREENING_PARAMETER], name=WFN_ATTR_SCREENING_PARAMETER, where=where,
        )
        if has_scr else 0.0
    )
    func = _decode_str(attrs[WFN_ATTR_DFT_FUNCTIONAL]).upper() if has_func else ""
    return {
        WFN_ATTR_EXX_FRACTION: float(alpha),
        WFN_ATTR_SCREENING_PARAMETER: float(mu),
        WFN_ATTR_DFT_FUNCTIONAL: func,
        "has_exx_attr": bool(has_exx),
        "has_screening_attr": bool(has_scr),
        "has_functional_attr": bool(has_func),
    }


def _xml_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_child(elem: ET.Element | None, name: str) -> ET.Element | None:
    if elem is None:
        return None
    for ch in elem:
        if _xml_local(ch.tag) == name:
            return ch
    return None


def _xml_child_text(elem: ET.Element | None, name: str) -> str | None:
    ch = _xml_child(elem, name)
    if ch is None or ch.text is None:
        return None
    txt = ch.text.strip()
    return txt if txt else None


def read_qe_xml_hybrid_attrs(xml_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse ``exx_fraction``, ``screening_parameter``, and ``dft_functional`` from QE XML."""
    p = Path(xml_path).expanduser()
    if p.is_dir():
        p = p / "data-file-schema.xml"
    where = str(p)
    root = ET.parse(p).getroot()
    out_el = _xml_child(root, "output")
    inp_el = _xml_child(root, "input")
    dft_out = _xml_child(out_el, "dft")
    dft_in = _xml_child(inp_el, "dft")
    dft_el = dft_out if dft_out is not None else dft_in

    func = (_xml_child_text(dft_el, "functional") or "").upper()
    if not func and dft_in is not None and dft_in is not dft_el:
        func = (_xml_child_text(dft_in, "functional") or "").upper()

    hyb_el = _xml_child(dft_out, "hybrid") if dft_out is not None else None
    if hyb_el is None and dft_in is not None:
        hyb_el = _xml_child(dft_in, "hybrid")

    if hyb_el is None:
        return {
            WFN_ATTR_EXX_FRACTION: 0.0,
            WFN_ATTR_SCREENING_PARAMETER: 0.0,
            WFN_ATTR_DFT_FUNCTIONAL: func,
            "has_hybrid_block": False,
        }

    exx_t = _xml_child_text(hyb_el, "exx_fraction")
    scr_t = _xml_child_text(hyb_el, "screening_parameter")
    alpha = (
        _parse_nonneg_float(exx_t, name="exx_fraction", where=where)
        if exx_t is not None else 0.0
    )
    mu = (
        _parse_nonneg_float(scr_t, name="screening_parameter", where=where)
        if scr_t is not None else 0.0
    )
    return {
        WFN_ATTR_EXX_FRACTION: float(alpha),
        WFN_ATTR_SCREENING_PARAMETER: float(mu),
        WFN_ATTR_DFT_FUNCTIONAL: func,
        "has_hybrid_block": True,
    }


def resolve_hybrid_metadata(
    wfn_path: str | os.PathLike[str] | None = None,
    xml_path: str | os.PathLike[str] | None = None,
    *,
    wfn_attrs: dict[str, Any] | None = None,
    mesh=None,
    warn: bool = True,
) -> ResolvedHybridMetadata:
    """Resolve starting-point hybrid metadata from ``WFN.h5`` and optional QE XML.

    Resolution order:
    1. Read ``exx_fraction``, ``screening_parameter``, and ``dft_functional``
       from ``WFN.h5`` (or pre-read ``wfn_attrs``) as the baseline.
    2. When ``xml_path`` is supplied, parse QE ``data-file-schema.xml`` and let
       XML override the ``WFN.h5`` baseline.
    3. If BOTH sources declare metadata and disagree on ``exx_fraction``,
       ``screening_parameter``, or ``dft_functional``, record mismatch details
       in :attr:`ResolvedHybridMetadata.mismatch_warnings` and emit a warning
       (when ``warn=True``).
    """
    wfn_str = None if wfn_path is None else str(Path(wfn_path).expanduser())
    xml_str = None if xml_path is None else str(Path(xml_path).expanduser())
    if xml_str is not None and os.path.isdir(xml_str):
        xml_str = os.path.join(xml_str, "data-file-schema.xml")

    def _read_both() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        w_meta = dict(wfn_attrs) if wfn_attrs is not None else None
        if w_meta is None and wfn_str is not None and os.path.isfile(wfn_str):
            w_meta = read_wfn_hybrid_attrs(wfn_str)
        x_meta = None
        if xml_str is not None:
            if not os.path.isfile(xml_str):
                raise FileNotFoundError(
                    f"resolve_hybrid_metadata: QE XML file not found: {xml_str}"
                )
            x_meta = read_qe_xml_hybrid_attrs(xml_str)
        return w_meta, x_meta

    if mesh is not None:
        key_path = wfn_str or xml_str or "hybrid_metadata"
        w_meta, x_meta = rank0_read_payload(
            key_path, stage="hybrid_metadata.resolve", read=_read_both, mesh=mesh,
        )
    else:
        w_meta, x_meta = _read_both()

    mismatches: list[str] = []
    if w_meta is not None and x_meta is not None:
        w_exx = float(w_meta[WFN_ATTR_EXX_FRACTION])
        x_exx = float(x_meta[WFN_ATTR_EXX_FRACTION])
        w_scr = float(w_meta[WFN_ATTR_SCREENING_PARAMETER])
        x_scr = float(x_meta[WFN_ATTR_SCREENING_PARAMETER])
        w_func = str(w_meta[WFN_ATTR_DFT_FUNCTIONAL]).upper()
        x_func = str(x_meta[WFN_ATTR_DFT_FUNCTIONAL]).upper()

        if w_meta.get("has_exx_attr", True) and not math.isclose(
            w_exx, x_exx, rel_tol=_FLOAT_RTOL, abs_tol=_FLOAT_ATOL,
        ):
            mismatches.append(
                f"exx_fraction mismatch: WFN.h5={w_exx:.6g} vs "
                f"data-file-schema.xml={x_exx:.6g} (using XML value {x_exx:.6g})"
            )
        if w_meta.get("has_screening_attr", True) and not math.isclose(
            w_scr, x_scr, rel_tol=_FLOAT_RTOL, abs_tol=_FLOAT_ATOL,
        ):
            mismatches.append(
                f"screening_parameter mismatch: WFN.h5={w_scr:.6g} bohr^-1 vs "
                f"data-file-schema.xml={x_scr:.6g} bohr^-1 (using XML value {x_scr:.6g} bohr^-1)"
            )
        if w_func and x_func and w_func != x_func:
            mismatches.append(
                f"dft_functional mismatch: WFN.h5={w_func!r} vs "
                f"data-file-schema.xml={x_func!r} (using XML value {x_func!r})"
            )
        if mismatches and warn:
            for msg in mismatches:
                log.warning("Hybrid metadata override: %s", msg)
        return ResolvedHybridMetadata(
            exx_fraction=x_exx,
            screening_parameter=x_scr,
            dft_functional=x_func or w_func,
            source="wfn_h5+xml",
            wfn_path=wfn_str,
            xml_path=xml_str,
            mismatch_warnings=tuple(mismatches),
        )

    if x_meta is not None:
        return ResolvedHybridMetadata(
            exx_fraction=float(x_meta[WFN_ATTR_EXX_FRACTION]),
            screening_parameter=float(x_meta[WFN_ATTR_SCREENING_PARAMETER]),
            dft_functional=str(x_meta[WFN_ATTR_DFT_FUNCTIONAL]).upper(),
            source="xml",
            wfn_path=wfn_str,
            xml_path=xml_str,
        )

    if w_meta is not None:
        return ResolvedHybridMetadata(
            exx_fraction=float(w_meta[WFN_ATTR_EXX_FRACTION]),
            screening_parameter=float(w_meta[WFN_ATTR_SCREENING_PARAMETER]),
            dft_functional=str(w_meta[WFN_ATTR_DFT_FUNCTIONAL]).upper(),
            source="wfn_h5",
            wfn_path=wfn_str,
            xml_path=xml_str,
        )

    return ResolvedHybridMetadata(
        exx_fraction=0.0,
        screening_parameter=0.0,
        dft_functional="",
        source="none",
        wfn_path=wfn_str,
        xml_path=xml_str,
    )


def resolve_wfn_hybrid_metadata(
    wfn,
    *,
    mesh=None,
    warn: bool = True,
) -> ResolvedHybridMetadata:
    """Resolve hybrid metadata for an open :class:`WfnLoader` (or WFN-like stub).

    Reuses ``wfn``'s cached root-attribute dictionary (zero extra WFN opens)
    and its authenticated QE ``data-file-schema.xml`` binding when available.
    """
    cached = getattr(wfn, "_resolved_hybrid_metadata", None)
    if isinstance(cached, ResolvedHybridMetadata):
        return cached
    method = getattr(wfn, "resolve_hybrid_metadata", None)
    if callable(method):
        return method(warn=warn)
    wfn_path = (
        getattr(wfn, "_path", None)
        or getattr(wfn, "path", None)
        or getattr(wfn, "filepath", None)
        or getattr(wfn, "filename", None)
        or getattr(wfn, "_filename", None)
    )
    wfn_attrs = getattr(wfn, "_hybrid_wfn_attrs", None)
    xml_path = None
    resolve_qe = getattr(wfn, "resolve_qe_symmetry", None)
    if callable(resolve_qe):
        binding = resolve_qe()
        if binding is not None:
            xml_path = getattr(binding, "schema_path", None)
    elif getattr(wfn, "qe_symmetry_binding", None) is not None:
        xml_path = getattr(wfn.qe_symmetry_binding, "schema_path", None)
    return resolve_hybrid_metadata(
        wfn_path=wfn_path,
        xml_path=xml_path,
        wfn_attrs=wfn_attrs,
        mesh=mesh,
        warn=warn,
    )
