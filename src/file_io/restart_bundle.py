"""The post-891047f4 GW bundle reader.

Canonical files carry raw parent faces and logical centroid order. This module
owns format admission, per-rank SlabIO reads, family selection and the single
symmetry-service unfold. Drivers request semantic payloads; HDF5 transports
and stream-handle ownership stay in this module and its I/O services.
"""
from __future__ import annotations

import contextlib
import functools
import glob
import json
import os
from types import SimpleNamespace
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.units import RYD_TO_EV
from common.log import get_logger, message as log_message
import common.timing as timing
from common.collectives import device_put_process_local, to_transpose_partner
from runtime.padding import (authenticate_axis, authenticate_padded_axis,
    mesh_divisor, pad_to_axis, padded_axis, padded_mu_axis, padded_mu_extent,
    pad_axis)
from .tagged_arrays import (BAND_WINDOW_SCHEMA_DATASET, BAND_WINDOW_SCHEMA_VERSION,
    BAND_WINDOW_CARRIER_DATASET, BISPINOR_V_RECEIPT_DATASET,
    CHARGE_ZETA_IDENTITY_DATASET, COULOMB_POLICY_DATASET,
    DOWNFOLD_PROVENANCE_GROUP, RESTART_LOGICAL_SHAPE_ATTR,
    RESTART_CARRIER_SHAPE_ATTR, RESTART_PADDED_AXES_ATTR,
    ZETA_FIT_WINDOWS_DATASET, _band_window_receipts,
    _decode_charge_zeta_identity, _encode_charge_zeta_identity,
    _loaded_band_axis, _log_restart_write, _logical_storage_shape,
    _mu_logical_shape, _restart_write_log_on, _shape_receipt_attrs,
    _stamp_qirr, _validate_shape_receipt, coulomb_policy_from_config,
    compare_coulomb_policy, parse_coulomb_policy, format_coulomb_policy)
from .commit_state import (GUARD_SETTLE_S, open_h5_settled,
                           rank0_read_payload, set_commit_state)

log = get_logger(__name__)

if TYPE_CHECKING:
    from zeta_loader import ZetaLoader

    from .isdf_header import IsdfHeader

#: Current restart format version (v3 drops duplicate on-disk ``*_mun`` parent
#: wavefunction datasets and derives them on-device on load; v2 bundles stay
#: 100% readable).
RESTART_FORMAT_VERSION = 3
RESTART_FORMAT_VERSION_LEGACY = 2
_UNSET = object()

_REGENERATE = (
    "this bundle predates the raw-parent format; "
    "regenerate it with gwjax at main >= 891047f4")


def _restart_format_version(f) -> int:
    """Stored ``restart_format_version`` (defaults to legacy v2 when absent)."""
    if "restart_format_version" in f:
        return int(np.asarray(f["restart_format_version"])[()])
    return RESTART_FORMAT_VERSION_LEGACY


def _require_current(f):
    """Refuse retired full-k bundles once, before any payload read.

    Accepts both schema v3 (single-orientation ``psi_parent_y``) and legacy
    schema v2 (``psi_parent_y`` + ``psi_parent_y_mun``).
    """
    from .commit_state import assert_committed
    assert_committed(f)
    fmt = _restart_format_version(f)
    if fmt not in (RESTART_FORMAT_VERSION_LEGACY, RESTART_FORMAT_VERSION):
        raise ValueError(
            f"Restart file has unsupported restart_format_version={fmt}; "
            f"supported versions are {RESTART_FORMAT_VERSION_LEGACY} and "
            f"{RESTART_FORMAT_VERSION}.")
    required = ("psi_parent_y", "psi_parent_k_rows",
                "band_window", "band_window_schema", "enk_full", "kgrid")
    if fmt == RESTART_FORMAT_VERSION_LEGACY:
        required = required + ("psi_parent_y_mun",)
    if (any(name not in f for name in required)
            or any(name.startswith("psi_full_") for name in f)
            or int(f["band_window_schema"][()]) != BAND_WINDOW_SCHEMA_VERSION):
        raise ValueError(_REGENERATE)


@functools.lru_cache(maxsize=16)
def _psi_nmu_to_mun_program(mesh_xy, mun_spec):
    """Cached on-device transpose+reshard ``(k, n, s, μ) -> (k, s, μ, n)``.

    On a square mesh (``px == py``) with canonical face specs
    ``P(None, 'x', None, 'y') -> P(None, None, 'x', 'y')``, each rank's
    transposed tile is its transpose partner's exact tile — one point-to-point
    ``to_transpose_partner`` swap of 1/P bytes with zero all-gather.
    """
    from jax import shard_map

    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])
    if px == py and mun_spec == P(None, None, "x", "y"):
        def _local_swap(psi_nmu):
            transposed = jnp.transpose(psi_nmu, (0, 2, 3, 1))
            return to_transpose_partner(transposed, px)

        fn = shard_map(
            _local_swap,
            mesh=mesh_xy,
            in_specs=P(None, "x", None, "y"),
            out_specs=P(None, None, "x", "y"),
            check_vma=False,
        )
        return jax.jit(fn)

    out_sh = NamedSharding(mesh_xy, mun_spec)

    def _transpose_reshard(psi_nmu):
        return jnp.transpose(psi_nmu, (0, 2, 3, 1))

    return jax.jit(_transpose_reshard, out_shardings=out_sh)


def _munu_slab_request(ds_shape, n_rmu_pad):
    """Read canonical trailing μ/ν axes with their XY sharding."""
    if len(ds_shape) not in (2, 3, 5):
        raise ValueError(_REGENERATE)
    shape = tuple(ds_shape[:-2]) + (int(n_rmu_pad),) * 2
    return (0,) * len(shape), shape, P(*([None] * (len(shape)-2)), "x", "y")


def _read_coulomb_policy_from_open_h5(f) -> dict | None:
    """Read Coulomb policy stamp from an already-open HDF5 handle; ``None`` if absent."""
    if COULOMB_POLICY_DATASET not in f:
        return None
    return parse_coulomb_policy(f[COULOMB_POLICY_DATASET][()])


def read_coulomb_policy_from_h5(filename) -> dict | None:
    """Read the stamp off a restart file with serial h5py; ``None`` if absent.

    Scalar-class metadata, read the same way ``assert_restart_window_matches``
    reads the band window — no SlabIO handle, no collective, safe to call on
    any rank before the tensors move.
    """
    try:
        with open_h5_settled(filename, "r", settle_s=GUARD_SETTLE_S) as f:
            return _read_coulomb_policy_from_open_h5(f)
    except (OSError, KeyError):
        return None


def read_downfold_provenance(filename) -> dict | None:
    """The ``downfold_provenance`` group of a restart bundle; ``None`` if absent.

    ``None`` means "natively fitted, as far as this file says" — a bundle
    written by ``gw.gw_jax`` carries no such group, and so does one written
    by a downfold predating the stamp.  Both are read as not-downfolded,
    which is the safe direction: every consumer's existing behaviour is what
    it gets.

    WHY A READER LIVES HERE AT ALL.  A downfolded bundle is deliberately
    indistinguishable from a natively fitted one BY SHAPE — that is what
    makes it a drop-in for ``bse.bse_jax``.  But two facts about it are not
    derivable from shape and are load-bearing for any consumer that has to
    build something NEW in the same ISDF basis rather than only read the
    stored tensors: which centroid table the parent basis came from, and
    which of the parent's centroid rows survived.  ``bse.exciton_bands``
    needs both (its htransform leg fits ψ in the PARENT basis and slices the
    result to the kept rows), and this is the one place either is recorded.

    Serial h5py, no SlabIO handle, no collective — the same contract as
    :func:`read_coulomb_policy_from_h5`, so it is safe to call on any rank
    before the tensors move.

    Returns the group's attributes as a plain dict (bytes decoded to str),
    plus ``keep_idx`` / ``retained_rank_per_q`` as numpy arrays when present.
    """
    try:
        with open_h5_settled(filename, "r", settle_s=GUARD_SETTLE_S) as f:
            if DOWNFOLD_PROVENANCE_GROUP not in f:
                return None
            g = f[DOWNFOLD_PROVENANCE_GROUP]
            out = {}
            for k, v in g.attrs.items():
                out[k] = v.decode("utf-8") if isinstance(v, bytes) else v
            for name in ("keep_idx", "retained_rank_per_q"):
                if name in g:
                    out[name] = np.asarray(g[name][:])
            return out
    except (OSError, KeyError):
        return None


def describe_coulomb_policy_stamp(filename) -> str:
    """One line naming the Coulomb policy a restart file's tensors carry.

    For readers that CONSUME W rather than rebuild V — the BSE, which by
    its own note "does NOT compute W, it READS it off the GW restart".
    They have no Coulomb config of their own to compare against, so the
    honest disclosure is the stored policy itself, not a match verdict.
    Without this line a BSE run's log has no record of which averaging
    convention its screening was built under, which is exactly the gap
    that made the cross-code residual arguable in the first place.
    """
    stamped = read_coulomb_policy_from_h5(filename)
    if stamped is None:
        return ("  [restart stamp] Coulomb-kernel policy: NOT STAMPED "
                "(GW restart predates the stamp) - the screening in this "
                "file was built under an unrecorded averaging convention.")
    return ("  [restart stamp] screening built under Coulomb policy: "
            + ";".join(f"{k}={v}" for k, v in stamped.items()))


def describe_coulomb_policy_match(filename, cfg, meta=None, *,
                                  stamped=_UNSET) -> str:
    """One line for a restart log: matched, mismatched, or legacy-unstamped.

    Returns the text; the caller prints it, so this stays importable from
    the BSE side (which reads the same file and owes the same disclosure)
    without either side owning the other's print function.  Pass ``stamped``
    when the restart metadata open already read the policy to avoid a second
    serial HDF5 open.
    """
    running = coulomb_policy_from_config(cfg, meta)
    if stamped is _UNSET:
        stamped = read_coulomb_policy_from_h5(filename)
    if stamped is None:
        return ("  [restart stamp] Coulomb-kernel policy: NOT STAMPED "
                "(file predates the stamp). Read as legacy — the stored V/W "
                "were built under whatever averaging policy that run used, "
                "and this run cannot tell which. Running policy is "
                f"{format_coulomb_policy(running)}")
    diffs = compare_coulomb_policy(stamped, running)
    if not diffs:
        return (f"  [restart stamp] Coulomb-kernel policy matches: "
                f"{format_coulomb_policy(stamped)}")
    detail = "; ".join(f"{k}: file={a!r} run={b!r}" for k, a, b in diffs)
    return (
        "  [restart stamp] WARNING - Coulomb-kernel policy MISMATCH between "
        "this restart file and the running config. The restart reuses "
        "V_qmunu verbatim and never re-runs compute_V_q, so the stored "
        "tensors carry the FILE's policy and every other guard will pass. "
        f"Differences -> {detail}. Rerun with restart = false if the "
        "running policy is the one you meant.")


def _validate_band_window_receipts(stored_w, stored_carrier, filename):
    """Authenticate the logical window and its producer's padded carrier."""
    logical, carrier = np.asarray(stored_w), np.asarray(stored_carrier)
    if (logical.shape != (5,) or carrier.shape != (5,)
            or not np.issubdtype(logical.dtype, np.integer)
            or not np.issubdtype(carrier.dtype, np.integer)):
        raise ValueError(
            f"Restart file {filename} has malformed band-window receipts: "
            f"logical={stored_w}, carrier={stored_carrier}; expected two "
            "integer five-edge windows.")
    logical, carrier = tuple(map(int, logical)), tuple(map(int, carrier))
    if (logical[0] < 0 or any(a > b for a, b in zip(logical, logical[1:]))
            or logical[:4] != carrier[:4] or carrier[4] < logical[4]):
        raise ValueError(
            f"Restart file {filename} has inconsistent logical/carrier "
            f"band receipts: logical={logical}, carrier={carrier}. The "
            "carrier may add only a zero-pad tail above the logical b4.")
    return logical, carrier


def _extract_window_receipt(f) -> dict:
    """Capture the small window/commit receipt fields from an already-open HDF5 handle."""
    from .commit_state import COMMIT_STATE
    return dict(
        committed=(None if COMMIT_STATE not in f else int(f[COMMIT_STATE][0])),
        stored_w=np.asarray(f["band_window"]).tolist() if "band_window" in f else None,
        stored_split=(np.asarray(f["band_window_split"]).tolist()
                      if "band_window_split" in f else None),
        stored_schema=(
            int(np.asarray(f[BAND_WINDOW_SCHEMA_DATASET])[()])
            if BAND_WINDOW_SCHEMA_DATASET in f else None),
        stored_carrier=(
            np.asarray(f[BAND_WINDOW_CARRIER_DATASET]).tolist()
            if BAND_WINDOW_CARRIER_DATASET in f else None),
        stored_mu=(int(np.asarray(f["n_rmu_logical"])[()])
                   if "n_rmu_logical" in f else None),
    )


def _validate_window_receipt(receipt: dict, filename, band_slices=None,
                             n_rmu_logical=None) -> None:
    """Validate pre-extracted window/commit receipt fields (no HDF5 reopen)."""
    committed = receipt["committed"]
    if committed is not None and committed != 1:
        raise ValueError(
            f"GATE io_global_commit: path={filename}; "
            "stage=restart read; artifact is not globally committed. "
            "Do not reuse this incomplete artifact; rebuild in a new run directory.")
    stored_w = receipt["stored_w"]
    stored_split = receipt["stored_split"]
    stored_schema = receipt["stored_schema"]
    stored_carrier = receipt["stored_carrier"]
    stored_mu = receipt["stored_mu"]

    if stored_schema is not None:
        if stored_schema != BAND_WINDOW_SCHEMA_VERSION:
            raise ValueError(
                f"Restart file {filename} has unsupported band-window schema "
                f"{stored_schema}; this reader supports "
                f"{BAND_WINDOW_SCHEMA_VERSION}.")
        if stored_w is None or stored_carrier is None or stored_split is None:
            raise ValueError(
                f"Restart file {filename} declares band-window schema "
                f"{stored_schema} but is missing band_window, "
                f"band_window_split, or {BAND_WINDOW_CARRIER_DATASET}. The "
                "geometry receipt is torn.")
        _validate_band_window_receipts(stored_w, stored_carrier, filename)

    # THE χ COUNT MUST MATCH; THE Σ COUNT NEED NOT, and the asymmetry is the
    # point.  Every tensor in this file is a function of the SCREENING side or
    # of the loaded extent: ``V_qmunu`` / ``W0_qmunu`` are built from the χ0
    # band sum, ``psi_parent_y`` / ``enk_full`` / ζ span [b0, b4) =
    # max(chi, sigma) — which ``band_window``'s b4 already pins.  NOTHING on
    # disk is a function of ``number_bands_sigma``: Σ slices [0, b4_sigma) out
    # of tensors that already exist.
    #
    # So a Σ-count sweep at fixed χ reuses this file legitimately — which is
    # the case the split exists to make cheap (χ at full bands, Σ short and
    # extrapolated), and it is why this is a targeted check rather than a
    # blanket "no restart under a split".  Changing χ is refused, for exactly
    # the reason the 5-tuple check above exists.
    if band_slices is not None:
        want_b4_logical = int(
            getattr(band_slices, "b4_logical", 0) or band_slices.b4)
        want_split = (
            min(int(band_slices.b4_chi), want_b4_logical),
            min(int(band_slices.b4_sigma), want_b4_logical),
        )
        if stored_split is not None and int(stored_split[0]) != want_split[0]:
            raise ValueError(
                f"Restart file {filename} was written with a chi0/W band sum "
                f"topping out at band {int(stored_split[0])}, but this run "
                f"has number_bands_chi -> band {want_split[0]}.  V_qmunu and "
                f"W0_qmunu ARE the screening, so reusing them would run this "
                f"deck's Sigma against the OTHER deck's W and report rc=0 "
                f"(the same silent-misindex class as the band-window check "
                f"below; see job 7874375).  Either restore the original "
                f"number_bands_chi, or set restart=false.  Note that "
                f"number_bands_SIGMA may be changed freely on a restart: no "
                f"tensor in this file depends on it.")

    if stored_w is not None and band_slices is not None:
        want_b4 = int(band_slices.b4)
        if stored_schema == BAND_WINDOW_SCHEMA_VERSION:
            want_b4 = int(
                getattr(band_slices, "b4_logical", 0) or band_slices.b4)
        want = [int(band_slices.b0), int(band_slices.b1), int(band_slices.b2),
                int(band_slices.b3), want_b4]
        stored_stable = [int(stored_w[index]) for index in (0, 1, 2, 4)]
        want_stable = [want[index] for index in (0, 1, 2, 4)]
        if stored_stable != want_stable:
            raise ValueError(
                f"Restart file {filename} was written under stable restart "
                f"window (b0,b1,b2,b4)={tuple(stored_stable)} but this run "
                f"has {tuple(want_stable)}. V_qmunu / psi_parent_y / enk_full "
                f"are indexed by that window, so reusing them would MISINDEX "
                f"Sigma silently (no crash, wrong QP energies -- see job "
                f"7874375). Either restore the original nval and loaded/chi "
                f"band extent, or set restart=false to rebuild the tensors. "
                f"The Sigma-only b3 edge may change because no restart "
                f"tensor depends on number_bands_sigma."
            )
    if stored_mu is not None and n_rmu_logical is not None:
        if int(stored_mu) != int(n_rmu_logical):
            raise ValueError(
                f"Restart file {filename} was written with n_rmu={stored_mu} "
                f"but this run has n_rmu={int(n_rmu_logical)}.  The ISDF basis "
                f"differs, so V_qmunu / psi_parent_y are not reusable.  Set "
                f"restart=false (or point at the matching centroid file)."
            )


def _validate_window_from_open_h5(f, filename, band_slices=None,
                                  n_rmu_logical=None) -> None:
    """Authenticate a current bundle's window and centroid receipts on an open handle."""
    _require_current(f)
    _validate_window_receipt(
        _extract_window_receipt(f), filename,
        band_slices=band_slices, n_rmu_logical=n_rmu_logical)


def assert_restart_window_matches(filename, band_slices=None,
                                 n_rmu_logical=None) -> None:
    """Authenticate a current bundle and its logical band and centroid receipts."""
    with open_h5_settled(filename, "r") as f:
        _validate_window_from_open_h5(
            f, filename, band_slices=band_slices, n_rmu_logical=n_rmu_logical)


def _check_nspinor(nspinor: int, where: str) -> int:
    """Gate the ψ spinor axis.  1 (scalar), 2 (spinor), 4 (bispinor).

    THE GATE THE PAD AUDIT ASKED FOR.  The μ axis of every restart tensor
    is padded to a mesh-divisible extent and the pad rows are exact zeros
    by construction; the SPINOR axis is not padded by anything here and
    must not be.  It is read at its on-disk extent and carried through
    replicated, so a 2-component spinor restart and a 4-component
    bispinor restart differ only in that extent.

    The failure this refuses is a file whose spinor axis is neither —
    which, unchecked, would sail through as a perfectly shardable
    replicated axis and misindex every downstream ψ contraction with no
    shape error.  ``nspinor`` is small and replicated, so there is no
    cost to checking it.
    """
    ns = int(nspinor)
    if ns not in (1, 2, 4):
        raise ValueError(
            f"{where}: ψ spinor axis has extent {ns}; expected 1 (scalar), "
            f"2 (spinor) or 4 (bispinor).  The restart file is not one this "
            f"pipeline wrote — regenerate it (restart = false).")
    return ns


def _pack_qirr_tables(tables):
    """Plain-dict encoding of ``QirrTables`` for :func:`rank0_read_payload`."""
    if tables is None:
        return None
    return {
        "irr_idx_q": tables.irr_idx_q,
        "sym_idx_q": tables.sym_idx_q,
        "q_irr_frac": tables.q_irr_frac,
        "sym_perm": tables.sym_perm,
        "L_table": tables.L_table,
        "n_sym_spatial": int(tables.n_sym_spatial),
    }


def _unpack_qirr_tables(data):
    """Restore ``QirrTables`` from :func:`_pack_qirr_tables`."""
    if data is None:
        return None
    from symmetry_maps import QirrTables
    return QirrTables(**data)


def _pack_qirr_header(header):
    """Plain-dict encoding of ``QirrHeader`` for :func:`rank0_read_payload`."""
    if header is None:
        return None
    import dataclasses
    return dataclasses.asdict(header)


def _unpack_qirr_header(data):
    """Restore ``QirrHeader`` from :func:`_pack_qirr_header`."""
    if data is None:
        return None
    from symmetry_maps import QirrHeader
    return QirrHeader(**data)


def _qirr_wedge_tables(f):
    """Read the symmetry-service tables attached to q-IBZ tensors."""
    from symmetry_maps import read_tables, dataset_q_storage
    return {name: read_tables(f, name)
            for name in ("V_qmunu", "S_qmunu", "V0_noG0_munu", "W0_qmunu")
            if name in f and dataset_q_storage(f[name]) == "ibz"}


def _unfold_wedge(A, tables, n_rmu_pad, mesh_xy, *, retain_wedge=False):
    """Restore q-IBZ tiles through the producer symmetry action; current full-q tiles pass through."""
    if tables is None:
        return A
    from symmetry_maps import unfold_isdf_operator
    t = tables.padded(int(n_rmu_pad))
    if retain_wedge:
        from symmetry_maps import QirrOperator
        return QirrOperator.from_tables(A, t)
    return unfold_isdf_operator(
        A, irr_idx=t.irr_idx_q, sym_idx=t.sym_idx_q, sym_perm=t.sym_perm,
        L_table=t.L_table, q_irr_frac=t.q_irr_frac, mesh_xy=mesh_xy,
        n_sym_spatial=int(t.n_sym_spatial))


def _read_centroid_and_charge_stamps_from_open_h5(f):
    """Read centroid hashes and charge representation attrs from an open HDF5 handle."""
    def _str_attr(name):
        if name not in f.attrs:
            return None
        val = f.attrs[name]
        if isinstance(val, bytes):
            return val.decode("utf-8")
        return str(np.asarray(val).astype(str))

    return (
        {
            "charge": _str_attr("centroids_charge_md5"),
            "current": _str_attr("centroids_transverse_md5"),
        },
        _str_attr("charge_representation"),
    )


def read_restart_state_from_h5(filename, mesh_xy, *,
                               band_receipt=None, n_band_carrier=None,
                               retain_v_wedge=False,
                               validate_window: bool = False,
                               band_slices=None, n_rmu_logical=None):
    """Read raw parent faces (band-distributed) and canonical tensors through SlabIO.

    All metadata, window validation, Coulomb policy, and centroid/charge stamps
    are read in ONE rank-0 serial open and broadcast once across ranks.  Schema
    v3 files store only ``psi_parent_y`` (and ``psi_parent_y_transverse``) and
    derive the ``*_mun`` orientation on-device; legacy v2 files read their
    stored ``*_mun`` datasets directly.
    """
    from .slab_io import SlabIO

    # ---- pass 1: geometry + metadata + window check, ONE rank-0 open & broadcast ---
    transverse_name = "psi_parent_y_transverse"

    def _read_pass1():
        with open_h5_settled(filename, "r") as f:
            if validate_window or band_slices is not None or n_rmu_logical is not None:
                _validate_window_from_open_h5(
                    f, filename, band_slices=band_slices,
                    n_rmu_logical=n_rmu_logical)
            else:
                _require_current(f)
            fmt = _restart_format_version(f)
            parent_T = transverse_name in f
            has_T_mun = (transverse_name + "_mun") in f
            if fmt == RESTART_FORMAT_VERSION_LEGACY:
                if parent_T != has_T_mun:
                    raise ValueError("Restart has torn transverse parent faces")
            elif has_T_mun and not parent_T:
                raise ValueError("Restart has torn transverse parent faces")
            p_k_rows = np.asarray(f["psi_parent_k_rows"][()], dtype=np.int64)
            wt = {k: _pack_qirr_tables(v) for k, v in _qirr_wedge_tables(f).items()}
            sh = {k: tuple(int(s) for s in f[k].shape)
                  for k in ("V_qmunu", "S_qmunu", "V0_noG0_munu",
                            "psi_parent_y", "psi_parent_y_mun",
                            "psi_parent_y_transverse", "psi_parent_y_transverse_mun")
                  if k in f}
            if parent_T and sh[transverse_name][0] != sh["psi_parent_y"][0]:
                raise ValueError("Restart parent-row count differs between charge and current families.")
            dt = {k: f[k].dtype for k in sh}
            for name in sh:
                _validate_shape_receipt(name, f[name])
            st_T = (int(np.asarray(f["n_rmu_transverse_logical"])[()])
                    if "n_rmu_transverse_logical" in f else None)
            cz_id = (
                _decode_charge_zeta_identity(
                    f[CHARGE_ZETA_IDENTITY_DATASET][()],
                    where=f"Restart file {filename}")
                if CHARGE_ZETA_IDENTITY_DATASET in f else None)
            coulomb_policy = _read_coulomb_policy_from_open_h5(f)
            centroid_hashes, charge_rep = (
                _read_centroid_and_charge_stamps_from_open_h5(f))
            return {
                "format_version": fmt,
                "parent_k_rows": p_k_rows,
                "wedge_tables": wt,
                "shapes": sh,
                "dtypes": dt,
                "has_enk": "enk_full" in f,
                "has_G0": "G0_mu_nu" in f,
                "stored_T": st_T,
                "charge_zeta_identity": cz_id,
                "coulomb_policy": coulomb_policy,
                "centroid_hashes": centroid_hashes,
                "charge_representation": charge_rep,
            }

    meta = rank0_read_payload(
        filename, stage="restart.read_state/pass1", read=_read_pass1, mesh=mesh_xy)
    format_version = int(meta["format_version"])
    parent_k_rows = meta["parent_k_rows"]
    wedge_tables = {k: _unpack_qirr_tables(v) for k, v in meta["wedge_tables"].items()}
    shapes = meta["shapes"]
    dtypes = meta["dtypes"]
    has_enk = meta["has_enk"]
    has_G0 = meta["has_G0"]
    stored_T = meta["stored_T"]
    charge_zeta_identity = meta["charge_zeta_identity"]
    coulomb_policy = meta["coulomb_policy"]
    centroid_hashes = meta["centroid_hashes"]
    charge_representation = meta["charge_representation"]

    divisor = mesh_divisor(mesh_xy)
    n_rmu_disk = int(shapes["V_qmunu"][-1])
    mu_axis = padded_mu_axis(n_rmu_disk, divisor)
    n_rmu_pad = mu_axis.carrier
    nspinor = _check_nspinor(
        shapes["psi_parent_y"][2],
        f"read_restart_state_from_h5({filename})")

    # Integrity cross-check of the stamped transverse extent against the
    # dataset it describes (audit 2026-07-28: the stamp used to be
    # write-only shadow metadata, QUALITY_PATTERNS #3 — a mismatch means a
    # torn or hand-edited file and must refuse loudly rather than feed
    # downstream re-padding, #7).  Checked on the SHAPE, before any bytes
    # move, so a bad file costs nothing.
    if transverse_name in shapes and stored_T is not None:
        disk_T = int(shapes[transverse_name][-1])
        if stored_T != disk_T:
            raise ValueError(
                f"Restart file {filename}: stamped "
                f"n_rmu_transverse_logical={stored_T} does not match the "
                f"psi_parent_y_transverse μ extent on disk ({disk_T}).  The "
                f"file is internally inconsistent (torn write or "
                f"hand-edited) — regenerate the restart tensors "
                f"(restart=false).")

    # ---- pass 2: the N_mu²-class and ψ tensors, one tile per rank -------
    from common.wfn_layout import psi_specs
    psi_nmu_spec, psi_mun_spec = psi_specs("face")

    def _read_munu(io, name):
        if name not in shapes:
            return None
        off, shape, spec = _munu_slab_request(shapes[name], n_rmu_pad)
        with timing.section(
                f"gw_jax.restart.read.{name}", announce=True,
                label=f"restart SlabIO read {name}"):
            arr = io.read_slab(name, shape=shape, dtype=dtypes[name],
                               offset=off, mesh=mesh_xy,
                               partition_spec=spec)
            jax.block_until_ready(arr)
        with timing.section(
                f"gw_jax.restart.wedge_transform.{name}", announce=True,
                label=f"restart wedge transform {name}"):

            authenticate_axis(
                arr, mu_axis, axis=-2,
                where=f"read_restart_state_from_h5 dataset {name!r}")
            authenticate_axis(
                arr, mu_axis, axis=-1,
                where=f"read_restart_state_from_h5 dataset {name!r}")
        # THE UNFOLD, AFTER THE READ AND BEFORE THE CALLER SEES IT.  The
        # request above derives its q extent from the dataset shape, so a
        # wedge simply arrives as (n_q_ibz, mu_pad, nu_pad) on the same spec
        # the unfold takes and returns.  A no-op on every non-wedge file.
            arr = _unfold_wedge(
                arr, wedge_tables.get(name), n_rmu_pad, mesh_xy,
                retain_wedge=retain_v_wedge and name == 'V_qmunu')
            jax.block_until_ready(getattr(arr, 'values', arr))
        return arr

    def _read_psi(io, name, n_mu_logical, *, spec, mu_axis=-1,
                  spinor_axis=2, band_axis=1):
        """One direct hyperslab of a ψ dataset, μ padded, at ``spec``.

        ``mu_axis``/``spinor_axis`` default to the nmu axis order
        (nk, n, s, μ); the mun face (nk, s, μ, n) passes both explicitly
        — its μ is axis -2 and its spinor is axis 1, not axis -1/2.  NO
        RESHARD happens here regardless of ``spec``: this is a straight
        SlabIO hyperslab read, so a face spec costs exactly what the
        axis spec costs (one direct read), never a transpose collective.
        """
        if name not in shapes:
            return None
        ds = shapes[name]
        _check_nspinor(ds[spinor_axis], f"{name} in {filename}")
        mu_tag = padded_mu_axis(int(n_mu_logical), divisor)
        shape = list(int(s) for s in ds)
        mu_index = int(mu_axis) % len(shape)
        shape[mu_index] = mu_tag.carrier
        b_axis = int(band_axis) % len(shape)
        band_tag = (band_receipt if band_receipt is not None else
                    _loaded_band_axis(int(ds[b_axis]), mesh_xy))
        if n_band_carrier is not None:
            band_tag = authenticate_padded_axis(
                band_tag.logical, int(n_band_carrier), band_tag.divisor,
                name=band_tag.name)
        shape[b_axis] = band_tag.carrier
        with timing.section(
                f"gw_jax.restart.read.{name}", announce=True,
                label=f"restart SlabIO read {name}"):
            arr = io.read_slab(
                name, shape=tuple(shape), dtype=dtypes[name],
                mesh=mesh_xy, partition_spec=spec)
            jax.block_until_ready(arr)
        authenticate_axis(
            arr, mu_tag, axis=mu_index,
            where=f"read_restart_state_from_h5 dataset {name!r}")
        authenticate_axis(
            arr, band_tag, axis=b_axis,
            where=f"read_restart_state_from_h5 dataset {name!r}")
        return arr

    n_rmu_T_disk = (int(shapes[transverse_name][-1])
                    if transverse_name in shapes else None)

    with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
        V_qmunu = _read_munu(io, "V_qmunu")
        S_qmunu = _read_munu(io, "S_qmunu")
        V0_noG0_munu = _read_munu(io, "V0_noG0_munu")
        psi_nmu_parent = None
        psi_mun_parent = None
        psi_nmu_parent_T = psi_mun_parent_T = None
        psi_nmu_parent = _read_psi(io, "psi_parent_y", n_rmu_disk,
                                    spec=psi_nmu_spec)
        if "psi_parent_y_mun" in shapes:
            psi_mun_parent = _read_psi(io, "psi_parent_y_mun", n_rmu_disk,
                                       spec=psi_mun_spec, mu_axis=-2,
                                       spinor_axis=1, band_axis=-1)
        elif psi_nmu_parent is not None:
            # Schema v3: derive (k, s, μ_X, n_Y) on-device from (k, n_X, s, μ_Y)
            # without storing a duplicate transposed copy on disk.
            with timing.section(
                    "gw_jax.restart.derive.psi_parent_y_mun", announce=True,
                    label="restart on-device transpose psi_parent_y_mun"):
                psi_mun_parent = _psi_nmu_to_mun_program(
                    mesh_xy, psi_mun_spec)(psi_nmu_parent)
                jax.block_until_ready(psi_mun_parent)
        if n_rmu_T_disk is not None:
            psi_nmu_parent_T = _read_psi(io, transverse_name, n_rmu_T_disk,
                                        spec=psi_nmu_spec)
            if (transverse_name + "_mun") in shapes:
                psi_mun_parent_T = _read_psi(
                    io, transverse_name + "_mun", n_rmu_T_disk,
                    spec=psi_mun_spec, mu_axis=-2,
                    spinor_axis=1, band_axis=-1)
            elif psi_nmu_parent_T is not None:
                with timing.section(
                        "gw_jax.restart.derive.psi_parent_y_transverse_mun",
                        announce=True,
                        label="restart on-device transpose psi_parent_y_transverse_mun"):
                    psi_mun_parent_T = _psi_nmu_to_mun_program(
                        mesh_xy, psi_mun_spec)(psi_nmu_parent_T)
                    jax.block_until_ready(psi_mun_parent_T)
        G0_mu_nu = io.read_small("G0_mu_nu") if has_G0 else None
        enk_full = io.read_small("enk_full") if has_enk else None

    # G0 is the canonical one-dimensional head vector. Pad and shard
    # it on the same centroid extent as the restored tensors.
    if G0_mu_nu is not None:
        if G0_mu_nu.ndim != 1:
            raise ValueError(_REGENERATE)
        G0_mu_nu = np.asarray(pad_to_axis(
            G0_mu_nu, mu_axis, axis=-1))
        # ``device_put_process_local``, NOT ``jax.device_put`` (AA.1):
        # G0 is host numpy read identically on every rank, and a plain
        # device_put onto a multi-process NamedSharding fires a hidden
        # assert_equal all-gather to prove exactly that.  The old reader
        # used ``with_sharding_constraint`` here, which was only ever
        # exercised at P=1 because the reader was refused above it -- so
        # there was no proven multi-process spelling to inherit.
        G0_mu_nu = device_put_process_local(
            np.ascontiguousarray(G0_mu_nu),
            NamedSharding(mesh_xy, P("y")))
    if enk_full is not None:
        n_disk_band = int(enk_full.shape[-1])
        band_tag = (band_receipt if band_receipt is not None else
                    _loaded_band_axis(n_disk_band, mesh_xy))
        if n_band_carrier is not None:
            band_tag = authenticate_padded_axis(
                band_tag.logical, int(n_band_carrier), band_tag.divisor,
                name=band_tag.name)
        if band_tag.pad:
            if enk_full.size == 0:
                raise ValueError(
                    "Restart enk_full is empty and cannot define the finite "
                    "energy sentinel needed for band-carrier padding.")
            sentinel = float(np.max(enk_full)) + 1.0
            enk_full = np.asarray(pad_to_axis(
                enk_full, band_tag, axis=-1, fill=sentinel))
        enk_full = device_put_process_local(
            np.ascontiguousarray(enk_full),
            NamedSharding(mesh_xy, P(None, None)))

    del nspinor  # gated above; the extent itself rides on the arrays
    return SimpleNamespace(
        V_qmunu=V_qmunu, S_qmunu=S_qmunu, enk_full=enk_full,
        V0_noG0_munu=V0_noG0_munu, G0_mu_nu=G0_mu_nu,
        n_rmu_transverse_disk=n_rmu_T_disk,
        charge_zeta_identity=charge_zeta_identity,
        psi_nmu_parent=psi_nmu_parent, psi_mun_parent=psi_mun_parent,
        parent_k_rows=parent_k_rows,
        psi_nmu_parent_transverse=psi_nmu_parent_T,
        psi_mun_parent_transverse=psi_mun_parent_T,
        layout="face",
        format_version=format_version,
        coulomb_policy=coulomb_policy,
        centroid_hashes=centroid_hashes,
        charge_representation=charge_representation,
    )


def read_munu_tensor_from_h5(filename, name, mesh_xy, *, n_rmu_logical=None):
    """Read ONE ``(…, μ, ν)`` restart tensor, sharded, wedge unfolded.

    All callers use the same slab planning, padding and q-star restoration.

    Returns ``None`` when the dataset is absent — which is the normal case
    for ``V_qmunu_nohead`` / ``W0_qmunu_nohead``, an opt-in pair nothing
    in-tree writes.  Callers that REQUIRE the tensor say so themselves; a
    reader that raised here could not serve the optional ones.

    Padding, sharding and the wedge follow the canonical reader exactly:
    disk holds the LOGICAL μ extent, memory holds
    ``padded_mu_extent(μ, device_count)`` with zero pad rows, output is
    ``P(None,'x','y')``, and an IBZ-wedge dataset comes back on the FULL BZ
    with the caller none the wiser.

    ``n_rmu_logical`` overrides the μ extent read off the dataset — pass it
    only when the dataset itself is the thing under suspicion.
    """
    from .slab_io import SlabIO

    def _read_meta():
        with open_h5_settled(filename, "r") as f:
            if name not in f:
                return None
            from symmetry_maps import dataset_q_storage, read_tables
            tbl = (read_tables(f, name)
                   if dataset_q_storage(f[name]) == "ibz" else None)
            return (tuple(int(s) for s in f[name].shape),
                    f[name].dtype, _pack_qirr_tables(tbl))

    meta = rank0_read_payload(
        filename, stage=f"restart.read_munu/{name}", read=_read_meta, mesh=mesh_xy)
    if meta is None:
        return None
    ds_shape, ds_dtype, packed_tables = meta
    tables = _unpack_qirr_tables(packed_tables)

    n_rmu_disk = int(ds_shape[-1] if n_rmu_logical is None else n_rmu_logical)
    mu_tag = padded_mu_axis(n_rmu_disk, mesh_xy)
    n_rmu_pad = mu_tag.carrier
    off, shape, spec = _munu_slab_request(ds_shape, n_rmu_pad)
    with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
        arr = io.read_slab(name, shape=shape, dtype=ds_dtype, offset=off,
                           mesh=mesh_xy, partition_spec=spec)
    authenticate_axis(
        arr, mu_tag, axis=-2,
        where=f"read_munu_tensor_from_h5 dataset {name!r}")
    authenticate_axis(
        arr, mu_tag, axis=-1,
        where=f"read_munu_tensor_from_h5 dataset {name!r}")
    return _unfold_wedge(arr, tables, n_rmu_pad, mesh_xy)


def load_restart_state_from_h5(filename, mesh_xy, band_slices=None,
                              n_rmu_logical=None, *, retain_v_wedge=False):
    """Return the canonical parent state namespace at the requested band layout. All μ axes are canonical and padded; GW packs them in its authenticated basis.

    Window authentication, geometry, Coulomb policy, and centroid/charge
    stamps are read in ONE rank-0 serial open + ONE cross-rank broadcast
    inside :func:`read_restart_state_from_h5` (no separate pre-open).
    """
    band_axis = None
    if band_slices is not None:
        n_band_logical = (
            int(getattr(band_slices, "b4_logical", 0) or band_slices.b4)
            - int(band_slices.b0))
        band_axis = _loaded_band_axis(n_band_logical, mesh_xy)
        authenticate_padded_axis(
            band_axis.logical,
            int(band_slices.b4) - int(band_slices.b0),
            band_axis.divisor, name=band_axis.name)

    return read_restart_state_from_h5(
        filename, mesh_xy, band_receipt=band_axis,
        retain_v_wedge=retain_v_wedge,
        validate_window=True,
        band_slices=band_slices,
        n_rmu_logical=n_rmu_logical)


class _AsyncRestartWriteSession:
    """Single-open async SlabIO session for a schema-v3 restart bundle.

    Holds one collective ``SlabIO(mode='w')`` handle whose dataset creates were
    batched ahead of all ``write_slab`` enqueues, so the phdf5 writer thread
    overlaps Lustre I/O with downstream device work until :meth:`close` joins,
    commits metadata, and (for q-IBZ bundles) stamps the q-unfold tables.
    """

    def __init__(self, *, filename: str, io, qirr, n_rmu_logical: int,
                 v_touched: bool, w0_touched: bool, w0_ready: bool) -> None:
        self.filename = str(filename)
        self._io = io
        self._qirr = qirr
        self._n_rmu_logical = int(n_rmu_logical)
        self._v_touched = bool(v_touched)
        self._w0_touched = bool(w0_touched)
        self._w0_ready = bool(w0_ready)
        self._closed = False

    def __enter__(self) -> "_AsyncRestartWriteSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(error=exc)

    def close(self, *, error: BaseException | None = None) -> None:
        """Drain pending async writes, close SlabIO, and finish q-IBZ stamps."""
        if self._closed:
            return
        self._closed = True
        io = self._io
        self._io = None
        if error is not None and io is not None:
            io._backend._context_error = error
        if io is not None:
            io.close()
        if error is not None:
            return
        if (self._qirr is not None and self._qirr.store_wedge
                and (self._v_touched or self._w0_touched)):
            from common.collectives import rank0_transaction

            def _publish_qirr():
                with open_h5_settled(self.filename, "a") as f:
                    set_commit_state(f, False)
                    _stamp_qirr(
                        f, self._qirr, self._n_rmu_logical,
                        v_touched=self._v_touched,
                        w0_placeholder=(self._w0_touched and not self._w0_ready),
                        w0_data=(self._w0_touched and self._w0_ready))
                    set_commit_state(f, True)

            rank0_transaction(
                self.filename, stage="restart.qirr_stamp", write=_publish_qirr)


def open_restart_bundle_v3_session(
    filename,
    *,
    n_rmu_logical: int,
    V_qmunu=None,
    psi_parent_y=None,
    psi_parent_y_transverse=None,
    parent_k_rows=None,
    psi_layout: str = "face",
    n_rmu_transverse_logical: int | None = None,
    enk_full=None,
    S_qmunu=None,
    V0_noG0_munu=None,
    G0_mu_nu=None,
    W0_qmunu=None,
    init_W0: bool = False,
    mesh=None,
    kgrid: tuple[int, int, int] | None = None,
    band_slices=None,
    qirr=None,
    coulomb_policy=None,
    qp_state_source_record: dict | None = None,
    charge_zeta_identity: dict | None = None,
    zeta_fit_windows=None,
    bispinor_v_receipt: str | None = None,
    file_attrs: dict | None = None,
) -> _AsyncRestartWriteSession:
    """Open ONE async schema-v3 ``SlabIO(mode='w')`` session for a fresh restart bundle.

    Schema v3 omits the duplicate transposed ``psi_parent_y_mun`` (and
    ``psi_parent_y_transverse_mun``) datasets — cutting restart wavefunction
    write traffic and disk footprint by 50% — and batches every dataset
    creation before any ``write_slab`` call so all slabs stream asynchronously
    in one session without inter-dataset drains.  All small datasets, readiness
    attributes (``V_ready``/``W0_ready``), and root ``file_attrs`` ride in
    ``SlabIO.close()``'s single deferred rank-0 publication.  The caller MUST
    call :meth:`_AsyncRestartWriteSession.close` before any downstream reader
    opens ``filename``.
    """
    import time as _time
    from .slab_io import SlabIO

    encoded_charge_zeta_identity = _encode_charge_zeta_identity(
        charge_zeta_identity)

    V_on_disk = V_qmunu
    if qirr is not None and qirr.store_wedge and V_qmunu is not None:
        if qirr.capture is None:
            raise ValueError(
                "open_restart_bundle_v3_session: restart_q_storage resolved to "
                "'ibz' but no pre-unfold capture reached the writer.")
        V_on_disk = qirr.capture.X_ibz

    carrier_divisor = mesh_divisor(
        mesh if mesh is not None else int(jax.device_count()))
    band_receipts = None
    n_band_logical = None
    loaded_band_tag = None
    if band_slices is not None:
        band_receipts = _band_window_receipts(band_slices)
        n_band_logical = int(band_receipts[0][4] - band_receipts[0][0])
        loaded_band_tag = _loaded_band_axis(
            n_band_logical,
            mesh if mesh is not None else carrier_divisor)
        authenticate_padded_axis(
            n_band_logical,
            int(band_receipts[1][4] - band_receipts[1][0]),
            loaded_band_tag.divisor, name=loaded_band_tag.name)

    if psi_parent_y_transverse is not None and n_rmu_transverse_logical is None:
        raise ValueError(
            "open_restart_bundle_v3_session: transverse psi requires "
            "n_rmu_transverse_logical (the transverse centroid count).")
    if (psi_parent_y is not None) != (parent_k_rows is not None):
        raise ValueError(
            "open_restart_bundle_v3_session: psi_parent_y and parent_k_rows "
            "travel together (both or neither).")
    if psi_parent_y_transverse is not None and (
            psi_parent_y is None
            or psi_parent_y_transverse.shape[0] != psi_parent_y.shape[0]):
        raise ValueError(
            "open_restart_bundle_v3_session: both families must share raw-parent rows.")
    n_T = (int(n_rmu_transverse_logical)
           if n_rmu_transverse_logical is not None else None)

    if psi_parent_y is not None or psi_parent_y_transverse is not None:
        from common.wfn_layout import psi_specs
        psi_specs(psi_layout)

    write_plan = {}

    def _plan(name, arr, *, mu_axes=(), n_logical=None, band_axes=(), extra_attrs=None):
        if arr is None:
            return
        n_log = n_rmu_logical if n_logical is None else n_logical
        ndim = len(tuple(arr.shape))
        axis_receipts = []
        mu_tag = padded_mu_axis(int(n_log), carrier_divisor)
        shape = _mu_logical_shape(
            arr.shape, mu_axes, n_log,
            where=f"open_restart_bundle_v3_session dataset {name!r}")
        for raw_axis in mu_axes:
            axis = int(raw_axis) % ndim
            authenticate_axis(
                arr, mu_tag, axis=axis,
                where=f"open_restart_bundle_v3_session dataset {name!r}")
            axis_receipts.append((axis, mu_tag))
        if band_axes and n_band_logical is not None:
            band_tag = loaded_band_tag
            if band_tag is None:
                raise RuntimeError(
                    f"restart dataset {name!r}: missing loaded-band receipt")
            shape = _logical_storage_shape(
                shape, band_axes, n_band_logical,
                where=f"open_restart_bundle_v3_session dataset {name!r} band axis")
            for raw_axis in band_axes:
                axis = int(raw_axis) % ndim
                authenticate_axis(
                    arr, band_tag, axis=axis,
                    where=f"open_restart_bundle_v3_session dataset {name!r}")
                axis_receipts.append((axis, band_tag))
        attrs = _shape_receipt_attrs(arr.shape, shape, axis_receipts=axis_receipts)
        if extra_attrs:
            attrs = dict(attrs, **extra_attrs)
        write_plan[name] = (shape, attrs, arr)

    _plan("V_qmunu", V_on_disk, mu_axes=(-2, -1), extra_attrs={"V_ready": True})
    _plan("S_qmunu", S_qmunu, mu_axes=(-2, -1))
    _plan("V0_noG0_munu", V0_noG0_munu, mu_axes=(-2, -1))
    _plan("G0_mu_nu", G0_mu_nu, mu_axes=(-1,))
    _plan("psi_parent_y", psi_parent_y, mu_axes=(-1,), band_axes=(1,),
          extra_attrs={"psi_layout": psi_layout})
    _plan("psi_parent_y_transverse", psi_parent_y_transverse,
          mu_axes=(-1,), n_logical=n_T, band_axes=(1,),
          extra_attrs={"psi_layout": psi_layout})
    _plan("enk_full", enk_full, band_axes=(-1,))
    _plan("W0_qmunu", W0_qmunu, mu_axes=(-2, -1), extra_attrs={"W0_ready": True})

    w0_placeholder_spec = None
    if init_W0 and W0_qmunu is None:
        if V_qmunu is None:
            raise ValueError("init_W0=True requires V_qmunu to size the placeholder")
        v_shape, v_attrs, _ = write_plan["V_qmunu"]
        w0_attrs = {k: v for k, v in v_attrs.items() if k != "V_ready"}
        w0_attrs["W0_ready"] = False
        w0_placeholder_spec = (v_shape, V_on_disk.dtype, w0_attrs)

    io = SlabIO(filename, mode="w", mesh=mesh)
    try:
        io.write_attr("restart_format_version", np.int64(RESTART_FORMAT_VERSION))
        if parent_k_rows is not None:
            io.write_attr("psi_parent_k_rows",
                          np.asarray(parent_k_rows, dtype=np.int64))
        if qp_state_source_record is not None:
            from .qp_wfn import (
                QP_STATE_SOURCE_DATASET,
                encode_qp_state_source_provenance,
            )
            io.write_attr(
                QP_STATE_SOURCE_DATASET,
                encode_qp_state_source_provenance(qp_state_source_record))
        if encoded_charge_zeta_identity is not None:
            io.write_attr(
                CHARGE_ZETA_IDENTITY_DATASET,
                encoded_charge_zeta_identity)
        if bispinor_v_receipt is not None:
            io.write_attr(
                BISPINOR_V_RECEIPT_DATASET,
                np.asarray([bispinor_v_receipt], dtype="S"))
        if kgrid is not None:
            io.write_attr("kgrid", np.asarray(kgrid, dtype=np.int64))
        if band_receipts is not None:
            logical_window, carrier_window, logical_split = band_receipts
            if enk_full is not None:
                actual_top = logical_window[0] + int(enk_full.shape[-1])
                carrier_window = carrier_window[:4] + (actual_top,)
            io.write_attr(BAND_WINDOW_SCHEMA_DATASET,
                          np.int64(BAND_WINDOW_SCHEMA_VERSION))
            io.write_attr("band_window", np.asarray(logical_window, dtype=np.int64))
            io.write_attr(BAND_WINDOW_CARRIER_DATASET,
                          np.asarray(carrier_window, dtype=np.int64))
            io.write_attr("band_window_split", np.asarray(logical_split, dtype=np.int64))
        if zeta_fit_windows is not None:
            io.write_attr(ZETA_FIT_WINDOWS_DATASET, np.asarray(
                [int(v) for leg in zeta_fit_windows for v in leg],
                dtype=np.int64))
        io.write_attr("n_rmu_logical", np.int64(int(n_rmu_logical)))
        io.write_attr(
            COULOMB_POLICY_DATASET,
            np.asarray(format_coulomb_policy(coulomb_policy or {})
                       .encode("utf-8"), dtype="S"))
        if psi_parent_y_transverse is not None:
            io.write_attr("n_rmu_transverse_logical", np.int64(n_T))
        if file_attrs:
            clean_attrs = {k: v for k, v in file_attrs.items() if v is not None}
            if clean_attrs:
                io.stamp_dataset_attrs("/", clean_attrs)

        # Phase 1: pre-create EVERY dataset before any write_slab so SlabIO
        # never stalls draining a prior write during dataset creation.
        ordered_names = (
            "V_qmunu", "S_qmunu", "V0_noG0_munu", "G0_mu_nu",
            "psi_parent_y", "enk_full", "psi_parent_y_transverse", "W0_qmunu",
        )
        for name in ordered_names:
            if name not in write_plan:
                continue
            shape, attrs, arr = write_plan[name]
            io.create_dataset(name, shape=shape, dtype=arr.dtype, attrs=attrs)
        if w0_placeholder_spec is not None:
            v_shape, v_dtype, w0_attrs = w0_placeholder_spec
            _t0 = _time.time()
            io.create_dataset("W0_qmunu", shape=v_shape, dtype=v_dtype,
                              attrs=w0_attrs)
            if _restart_write_log_on():
                _nb = int(np.prod(v_shape)) * int(np.dtype(v_dtype).itemsize)
                log.debug(
                    f"  [restart_write] W0_qmunu placeholder ALLOCATED "
                    f"{tuple(int(v) for v in v_shape)} {_nb / 1e9:.2f} GB "
                    f"in {_time.time() - _t0:.1f} s (no data written)")

        # Phase 2: enqueue EVERY slab write back-to-back onto SlabIO's async
        # writer lane without closing yet.
        for name in ordered_names:
            if name not in write_plan:
                continue
            shape, _, arr = write_plan[name]
            _t0 = _time.time()
            io.write_slab(name, arr)
            _log_restart_write(name, shape, arr.dtype, _time.time() - _t0)
    except BaseException as exc:
        io._backend._context_error = exc
        io.close()
        raise

    return _AsyncRestartWriteSession(
        filename=filename,
        io=io,
        qirr=qirr,
        n_rmu_logical=int(n_rmu_logical),
        v_touched=V_qmunu is not None,
        w0_touched=(W0_qmunu is not None or init_W0),
        w0_ready=W0_qmunu is not None,
    )


def write_restart_bundle_v3(filename, **kwargs) -> None:
    """Synchronous single-open schema-v3 restart bundle writer."""
    with open_restart_bundle_v3_session(filename, **kwargs):
        pass


@functools.lru_cache(maxsize=32)
def _unfold_face_program(mesh_xy, shape, dtype_str, n_sym_spatial: int):
    """Cached ``shard_map``+``jit`` wavefunction unfold keyed by ``(mesh, shape, dtype, n_sym_spatial)``."""
    del shape, dtype_str
    from jax import shard_map
    from symmetry_maps import unfold_wavefunction_local

    spec = P(None, None, None, "x")
    rep = P()

    def _unfold_face(a, irr_idx, sym_idx, k_irr_frac, local_perm, L_table, spin_action_full):
        return unfold_wavefunction_local(
            a, irr_idx=irr_idx, sym_idx=sym_idx, k_irr_frac=k_irr_frac,
            local_perm=local_perm, L_table=L_table,
            spin_action_full=spin_action_full, n_sym_spatial=n_sym_spatial,
            spin_axis=2, mu_axis=3, mesh_axis="x")

    return jax.jit(
        shard_map(
            _unfold_face,
            mesh=mesh_xy,
            in_specs=(spec, rep, rep, rep, rep, rep, rep),
            out_specs=spec,
            check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def unfold_parent_faces(faces, restart_file, input_file, mesh_xy, *,
                        family="charge", sym=None, header=None):
    """Authenticate canonical parent faces and unfold only the selected BSE bands."""
    from common.centroid_basis import PackedCentroidBasis
    from file_io.centroids import load_centroid_basis
    from file_io.qp_wfn import authenticate_restart_qp_state_source_for_wfn
    from file_io.wfn_basis import centroid_table_md5
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from wfn_loader import WfnLoader

    if (header is not None
            and header.get("parent_k_rows") is not None
            and family in header.get("centroid_hashes", {})):
        rows = np.asarray(header["parent_k_rows"])
        digest = header["centroid_hashes"][family]
    else:
        def _read_parent_meta():
            with open_h5_settled(restart_file, "r") as f:
                _require_current(f)
                r = np.asarray(f["psi_parent_k_rows"])
                d = f.attrs.get({"charge": "centroids_charge_md5",
                                 "current": "centroids_transverse_md5"}[family])
                if isinstance(d, bytes):
                    d = d.decode("utf-8")
                return r, d

        rows, digest = rank0_read_payload(
            restart_file, stage="restart.unfold_parent/meta",
            read=_read_parent_meta, mesh=mesh_xy)
    if any(face.shape[0] != len(rows) for face in faces):
        raise ValueError("BSE parent face extent does not match its saved parent rows")
    if input_file is None:
        raise ValueError("BSE parent restart requires input_file for its typed symmetry action")
    from gw.gw_config import LorraxConfig
    cfg = LorraxConfig.from_input_file(input_file)
    wfn = WfnLoader(cfg.paths.wfn_file)
    try:
        # The band request resolves against the WFN as gw resolves it
        # (number_bands_protected -> nval/ncond), before any band window is built.
        cfg = cfg.with_band_request(wfn, lambda *args: None)
        authenticate_restart_qp_state_source_for_wfn(
            wfn=wfn, state_artifact_path=restart_file, where="BSE parent reader")
        sym_use = wfn.symmetry() if sym is None else sym
        path = {"charge": cfg.paths.centroids_file,
                "current": cfg.paths.centroids_file_current}[family]
        centroids = load_centroid_basis(path, wfn.fft_grid, sym=sym_use)
        idx = centroids.centroid_indices
        if digest != centroid_table_md5(idx, centroids.lattice, wfn.fft_grid):
            raise ValueError("BSE parent restart centroid content does not match its deck")
        if not centroids.orbit_closed or (
                np.array_equal(rows, np.arange(sym_use.nk_tot))
                and sym_use.nk_red != sym_use.nk_tot):
            sym_use = sym_use.trivial_view()
        from gw.gw_init import prepare_band_metadata
        _, bands, _ = prepare_band_metadata(
            idx, cfg, mesh_xy, centroids.n_rmu, lambda *args: None, sym_use, wfn,
            lattice=centroids.lattice)
        if header is not None and header.get("window_receipt") is not None:
            _validate_window_receipt(
                header["window_receipt"], restart_file,
                band_slices=bands, n_rmu_logical=centroids.n_rmu)
        else:
            rank0_read_payload(
                restart_file, stage="restart.unfold_parent/window_check",
                read=lambda: assert_restart_window_matches(
                    restart_file, band_slices=bands, n_rmu_logical=centroids.n_rmu),
                mesh=mesh_xy)
        basis = PackedCentroidBasis.build(idx, sym_use, centroids.lattice, mesh_xy)
        plan = build_centroid_k_unfold_plan(
            sym_use, idx, centroids.lattice, mesh_xy, nspinor=faces[0].shape[2],
            parent_k_frac=wfn.kvecs(k=sym_use.parent_k_domain), layout=basis.layout)
    finally:
        if hasattr(wfn, "close"):
            wfn.close()
    if not np.array_equal(rows, plan.parent_full_rows):
        raise ValueError("BSE parent restart rows do not match the authenticated file wedge")
    spec = P(None, None, None, "x")
    rep_sh = NamedSharding(mesh_xy, P())
    tables = plan.wavefunction_unfold_tables()
    n_sym_spatial = int(tables["n_sym_spatial"])
    table_args = tuple(
        device_put_process_local(np.asarray(tables[k]), rep_sh)
        for k in ("irr_idx", "sym_idx", "k_irr_frac", "local_perm",
                  "L_table", "spin_action_full")
    )
    out = []
    for a in faces:
        packed = basis.pack_axis(a, 3, spec=spec)
        unfold = _unfold_face_program(
            mesh_xy, tuple(int(s) for s in packed.shape),
            str(packed.dtype), n_sym_spatial)
        out.append(basis.unpack_axis(unfold(packed, *table_args), 3, spec=spec))
    return tuple(out)


def read_head_metadata(filename):
    """Read only the small Coulomb-head scalars, vector and k grid.

    The static screened body is stored separately. No wavefunction or dense
    interaction is read to authenticate the internal direct-head operator.
    """
    with open_h5_settled(filename, "r") as f:
        _require_current(f)
        def value(name):
            return np.asarray(f[name][()]) if name in f else None
        return dict(grid=value("kgrid"), head_vector=value("G0_mu_nu"),
                    bare_head=value("vhead"), screened_head=value("whead"))


def _metadata_band_count(f):
    """Logical band count without materializing a parent wavefunction face.

    Paired schema-2 windows are authoritative, including empty or all-zero
    physical bands. Older accepted files without a carrier receipt retain
    their parent-zero amplitude convention, read backwards in <=1 MiB slabs.
    This is serial metadata I/O; it introduces no collective.
    """
    if BAND_WINDOW_CARRIER_DATASET in f:
        logical, carrier = _validate_band_window_receipts(
            f["band_window"][()], f[BAND_WINDOW_CARRIER_DATASET][()], f.filename)
        count, carried = logical[4] - logical[0], carrier[4] - carrier[0]
        axes = (("psi_parent_y", 1), ("psi_parent_y_mun", 3), ("enk_full", 1),
                ("psi_parent_y_transverse", 1), ("psi_parent_y_transverse_mun", 3))
        for name, axis in axes:
            if name not in f:
                continue
            ds = f[name]
            _validate_shape_receipt(name, ds)
            expected_ndim = 2 if name == "enk_full" else 4
            if len(ds.shape) != expected_ndim:
                raise ValueError(f"Restart dataset {name!r}: expected {expected_ndim} axes, got {ds.shape}.")
            band_carrier = carried
            if RESTART_LOGICAL_SHAPE_ATTR in ds.attrs:
                band_carrier = int(np.asarray(ds.attrs[RESTART_CARRIER_SHAPE_ATTR])[axis])
            if ds.shape[axis] < count or ds.shape[axis] not in (count, band_carrier):
                raise ValueError(
                    f"Restart dataset {name!r}: band extent {ds.shape} disagrees "
                    f"with logical/carrier band counts {count}/{band_carrier}.")
            # Current writers trim the disk band axis; earlier schema-2
            # writers may retain its carrier. An explicit axis receipt must
            # agree with the physical window. Appending on another mesh may
            # change a dataset's producer carrier; its own receipt validates
            # that padding independently of the original window's carrier.
            if RESTART_PADDED_AXES_ATTR in ds.attrs:
                if RESTART_LOGICAL_SHAPE_ATTR not in ds.attrs:
                    raise ValueError(
                        f"Restart dataset {name!r}: padded band-axis receipt "
                        "has no authenticated logical storage shape.")
                for row in np.asarray(ds.attrs[RESTART_PADDED_AXES_ATTR]):
                    if int(row[0]) == axis and int(row[1]) != count:
                        raise ValueError(
                            f"Restart dataset {name!r}: padded band-axis receipt "
                            f"disagrees with logical band count {count}.")
        return count

    psi = f["psi_parent_y"]
    if len(psi.shape) != 4 or not psi.shape[0] or len(f["enk_full"].shape) != 2:
        raise ValueError("Legacy restart band metadata requires a parent wavefunction row "
                         "and a (k, band) energy table")
    width = max(1, (1 << 20) // psi.dtype.itemsize)
    for band in range(psi.shape[1] - 1, -1, -1):
        for spin in range(psi.shape[2]):
            for mu in range(0, psi.shape[3], width):
                if np.any(psi[0, band, spin, mu:mu + width] != 0):
                    return band + 1
    return int(f["enk_full"].shape[1])


def _read_metadata_from_open_h5(f, *, w_series="w_rpa"):
    """Read replicated bundle facts from an already-open HDF5 handle."""
    w0_name, whead_name, s_cart_name = W_SERIES_DATASETS[w_series]
    _require_current(f)
    def value(name):
        return np.asarray(f[name][()]) if name in f else None
    centroid_hashes, charge_rep = _read_centroid_and_charge_stamps_from_open_h5(f)
    return dict(
        logical_band_count=_metadata_band_count(f),
        energies=value("enk_full"), grid=value("kgrid"),
        parent_k_rows=value("psi_parent_k_rows"),
        band_window=value("band_window"), band_split=value("band_window_split"),
        zeta_fit_windows=value("zeta_fit_windows"),
        centroid_count=int(f["n_rmu_logical"][()]),
        head_vector=value("G0_mu_nu"), bare_head=value("vhead"),
        screened_head=value(whead_name), head_cartesian=value(s_cart_name),
        screened_ready=(w0_name in f and bool(f[w0_name].attrs.get("W0_ready", False))),
        family_shapes={family: tuple(f[name].shape) for family, name in
            (("charge", "psi_parent_y"), ("current", "psi_parent_y_transverse")) if name in f},
        family_dtypes={family: f[name].dtype for family, name in
            (("charge", "psi_parent_y"), ("current", "psi_parent_y_transverse")) if name in f},
        centroid_hashes=centroid_hashes,
        charge_representation=charge_rep,
        format_version=_restart_format_version(f),
        gw_compute_mode=str(np.asarray(f.attrs.get("gw_compute_mode", "")).astype(str)).lower(),
        w0_provenance=_read_w0_provenance_from_open_h5(f),
        window_receipt=_extract_window_receipt(f),
    )


def read_metadata(filename, *, w_series="w_rpa"):
    """Return small, replicated bundle facts in canonical file order.

    Energies are (full_k, band) in Ry; the head vector is (centroid,).
    Family shapes describe raw (parent_k, band, spin, centroid) faces;
    ``parent_k_rows`` are the full-BZ rows those faces hold.
    ``w_series`` selects whose screened body and head the ``screened_*`` and
    ``head_cartesian`` entries describe (:data:`W_SERIES_DATASETS`).
    """
    with open_h5_settled(filename, "r") as f:
        return _read_metadata_from_open_h5(f, w_series=w_series)


def _interaction_dataset(filename, kind, nohead):
    """The dataset name of a persisted interaction (``bare`` V or ``screened`` W0)."""
    names = {"bare": "V_qmunu", "screened": "W0_qmunu", "screened_ladder": LADDER_W0}
    name = names[kind]
    with open_h5_settled(filename, "r") as f:
        _require_current(f)
        if name not in f or not bool(f[name].attrs.get(
                "V_ready" if kind == "bare" else "W0_ready", kind == "bare")):
            raise ValueError(f"{filename}: {kind} interaction was not persisted")
        if nohead and name + "_nohead" in f:
            name += "_nohead"
    return name


def refuse_mpa_static_w(filename) -> None:
    """``GATE bse_mpa_w0``: a BSE needs a static W(0), and the multipole-W GW
    route (``compute_mode = mpa``) leaves none.

    The route is the restart's ``gw_compute_mode`` file stamp
    (``gw.gw_output.stamp_w0_route``); ``compute_mode = tangential`` and a
    restart written before the stamp pass.  Called by the BSE drivers when
    they read W, not by the GW restart path.
    """
    with open_h5_settled(filename, "r") as f:
        mode = str(np.asarray(f.attrs.get("gw_compute_mode", "")).astype(str)).lower()
    if mode == "mpa":
        raise ValueError(
            f"GATE bse_mpa_w0: {filename} was written by compute_mode = mpa, whose W comes "
            "from the pole fit; the BSE needs the static W(0) of a static GW run; fix: rerun "
            "GW on this deck with compute_mode = cohsex (or gn_ppm, hl_ppm) and "
            "write_restart_tensors = true, and point the BSE at that restart.")


#: Which series a stored screened interaction sums (``screening_diagrams``):
#: the attribute on ``W0_qmunu``, ``whead`` and ``W0_lr`` names the series of
#: THAT object; the file attribute ``gw_screening_diagrams`` names the series
#: of the W the producing run's Sigma used (``gw.gw_output.stamp_w0_route``).
#: Under ``w_bse`` the two differ by design: the stored W(0) is the RPA rung
#: the ladder was built from, and the ladder W itself is not stored.
W_SERIES_LABELS = {
    "w_rpa": "RPA W(0) (Dyson series in chi0)",
    "w_bse": "ladder-corrected W (BSE electron-hole ladder in chi)",
    "w_rpa_resolvent": "RPA W from the resolvent route",
}

#: The stamped members of the screened interaction, in report order.
W_SERIES_MEMBERS = ("W0_qmunu", "whead", "W0_lr")

#: The ladder W(0) a ``screening_diagrams = w_bse`` GW run stores BESIDE its
#: RPA rung (``gw.gw_output.persist_ladder_w0``): the static W its Sigma
#: used, with its own q -> 0 head scalar.  Same layout, q storage and unfold
#: tables as ``W0_qmunu``.  A BSE reads it only when its deck says
#: ``bse_screening_diagrams = w_bse``.
LADDER_W0 = "W0_ladder_qmunu"
LADDER_WHEAD = "whead_ladder"
LADDER_S_CART = "S_cart_head_ladder"

#: Per series: (body dataset, head scalar, head Cartesian tensor).
W_SERIES_DATASETS = {
    "w_rpa": ("W0_qmunu", "whead", "S_cart_head"),
    "w_bse": (LADDER_W0, LADDER_WHEAD, LADDER_S_CART),
}


def resolve_bse_w_series(params) -> str:
    """The deck's ``bse_screening_diagrams``: which stored W(0) the BSE direct term reads.

    ``w_rpa`` (the default): ``W0_qmunu``.  ``w_bse``: the ladder W(0) of a
    ``screening_diagrams = w_bse`` GW run (:data:`LADDER_W0`); the reader
    refuses a file without it (``GATE bse_ladder_w0``).  ``params`` is the
    parsed deck (or ``None``: the default).
    """
    value = "w_rpa" if params is None else params.get("bse_screening_diagrams", "w_rpa")
    value = str(value or "w_rpa").strip().lower()
    if value not in W_SERIES_DATASETS:
        raise ValueError(
            f"bse_screening_diagrams = {value!r} is not a stored screened interaction; "
            f"want one of: {', '.join(W_SERIES_DATASETS)}.")
    return value


def _require_ladder_w0_from_open_h5(f, filename) -> None:
    """``GATE bse_ladder_w0`` on an already-open HDF5 handle."""
    ready = LADDER_W0 in f and bool(f[LADDER_W0].attrs.get("W0_ready", False))
    series = _series_attr(f[LADDER_W0]) if LADDER_W0 in f else None
    head = LADDER_WHEAD in f
    gw = _series_attr(f, "gw_screening_diagrams")
    if not ready or not head or series != "w_bse":
        raise ValueError(
            f"GATE bse_ladder_w0: bse_screening_diagrams = w_bse needs the ladder W(0), and "
            f"{filename} does not store it (W0_ladder_qmunu ready: {ready}, stamped "
            f"{series!r}; whead_ladder: {head}; the GW run's screening_diagrams: {gw!r}); "
            f"why: the file's W0_qmunu is the RPA W(0), and using it here would run an RPA "
            f"kernel under the ladder's name; fix: run GW with screening_diagrams = w_bse "
            f"under compute_mode = cohsex or gn_ppm and write_restart_tensors = true (the "
            f"tangential route does not store a ladder W(0)), or set "
            f"bse_screening_diagrams = w_rpa.")


def require_ladder_w0(filename) -> None:
    """``GATE bse_ladder_w0``: ``bse_screening_diagrams = w_bse`` needs a stored ladder W(0)."""
    with open_h5_settled(filename, "r") as f:
        _require_ladder_w0_from_open_h5(f, filename)


def _series_attr(obj, key="screening_diagrams"):
    """A stamped series label, or ``None`` on a file written before the stamp."""
    value = obj.attrs.get(key)
    if value is None:
        return None
    return str(np.asarray(value).astype(str)).strip().lower() or None


def _read_w0_provenance_from_open_h5(f) -> dict:
    """Read screened-interaction series labels from an already-open HDF5 handle."""
    out = {name: (_series_attr(f[name]) if name in f else None)
           for name in W_SERIES_MEMBERS}
    out["present"] = tuple(name for name in W_SERIES_MEMBERS if name in f)
    out["gw"] = _series_attr(f, "gw_screening_diagrams")
    out["gw_compute_mode"] = _series_attr(f, "gw_compute_mode")
    out["ladder_stored"] = bool(
        LADDER_W0 in f and f[LADDER_W0].attrs.get("W0_ready", False)
        and LADDER_WHEAD in f)
    return out


def read_w0_provenance(filename) -> dict:
    """The stored screened interaction's series labels, without reading W.

    Returns ``{"W0_qmunu", "whead", "W0_lr"}`` (each the member's own
    ``screening_diagrams`` stamp, ``None`` if absent or unstamped), ``"gw"``
    (the producing run's Sigma series, file attribute
    ``gw_screening_diagrams``) and ``"gw_compute_mode"``.  ``None`` means the
    file predates the stamp; every LORRAX producer up to the stamp stored an
    RPA-series W(0) (the Dyson route, the tangential model at omega = 0, the
    ladder's RPA rung, or BerkeleyGW's projected epsilon).
    """
    with open_h5_settled(filename, "r") as f:
        return _read_w0_provenance_from_open_h5(f)


def describe_w0_provenance(prov, *, consumer) -> str:
    """One line for a consumer's log: which W it reads, and which W Sigma used."""
    w0 = prov.get("W0_qmunu")
    text = (f"{consumer}: stored W0_qmunu is the "
            + (W_SERIES_LABELS.get(w0, w0) + f" (screening_diagrams = {w0})"
               if w0 is not None else
               "RPA W(0) (unstamped: written before the series stamp; every "
               "producer of that era stored an RPA-series W(0))"))
    gw = prov.get("gw")
    if gw is not None and gw != (w0 or "w_rpa"):
        text += (f"; the producing GW run's Sigma used screening_diagrams = {gw} "
                 f"({W_SERIES_LABELS.get(gw, gw)}), which is "
                 + (f"stored beside it as {LADDER_W0} (a BSE reads it under "
                    f"bse_screening_diagrams = w_bse)" if prov.get("ladder_stored")
                    else "NOT stored")
                 + f": this consumer reads the {W_SERIES_LABELS.get(w0 or 'w_rpa', w0)}")
    return text


def require_w0_series(filename, want="w_rpa", *, consumer, print_fn=None) -> dict:
    """``GATE w0_series``: refuse a stored W whose series is not ``want``.

    For a consumer that needs one specific series and would otherwise use
    whatever ``W0_qmunu`` holds: the ladder's rung (``W_R`` is the RPA W(0) by
    construction, so a ladder-stamped W0 would count the ladder twice), the
    BerkeleyGW epsilon export (``epsmat.h5`` is an RPA epsilon), the downfold
    (cRPA) and the resolvent cross-check CLI.  An unstamped file is read as
    RPA (see :func:`read_w0_provenance`) and says so.  The members of one
    file must agree with each other: a W0 body and a head of different series
    are a torn file, refused for every ``want``.  Returns the provenance.
    """
    prov = read_w0_provenance(filename)
    stamped = {name: prov[name] for name in prov["present"] if prov[name] is not None}
    if len(set(stamped.values())) > 1:
        raise ValueError(
            f"GATE w0_series_torn: {filename} stores screened-interaction members "
            f"of different series {stamped}; want one series for W0_qmunu, whead "
            f"and W0_lr; why: the body and its q->0 head or long-range channels "
            f"would describe two different W; fix: regenerate the ISDF tensor "
            f"file with one GW run.")
    got = prov["W0_qmunu"] or "w_rpa"
    want = str(want).strip().lower()
    if got != want:
        raise ValueError(
            f"GATE w0_series: {consumer} needs the {W_SERIES_LABELS.get(want, want)} "
            f"(screening_diagrams = {want}), and {filename} stores the "
            f"{W_SERIES_LABELS.get(got, got)} (W0_qmunu screening_diagrams = {got}); "
            f"why: using it would compute with a different screened interaction "
            f"under this consumer's name; fix: point {consumer} at an ISDF tensor "
            f"file whose W0_qmunu is {want}.")
    line = describe_w0_provenance(prov, consumer=consumer)
    (print_fn or log.info)(f"  W0 provenance: {line}")
    return prov


#: The datasets ``gw.epsmat_cli mode = project`` writes, by screening role.
PROJECTED_W_DATASETS = {"static": "W0_qmunu", "probe": "Wp_qmunu"}


def read_projected_screening(filename, roles, mesh_xy, *, wedge, with_bare=False):
    """BerkeleyGW's projected W rows in the file's canonical order, their heads and provenance.

    ``roles`` maps a screening role (``"static"``, ``"probe"``) to the run's
    frequency (Ry).  Each role's dataset (:data:`PROJECTED_W_DATASETS`) must
    carry ``W0_source = bgw_epsmat`` and the run's frequency (GATE
    ``screening_source_provenance`` / ``screening_source_frequency``); on a
    q wedge its unfold tables must be V's (GATE ``screening_source_q_rows``).
    The rows are the file's: the stored wedge rows with ``wedge = True`` (the
    rows V_qmunu holds), else the full zone (unfolded), at ``P(None, 'x', 'y')``
    in canonical centroid order on the canonical μ carrier, exactly as the
    restart reads V before the run packs it (``meta.mu_basis``).  ``with_bare``
    adds the file's own ``V_qmunu`` rows under ``"bare"``, read the same way, so
    the caller can certify its layout step on V.  Returns
    ``({role: rows}, {role: eps^-1_00(q0)}, provenance)``.
    """
    from symmetry_maps import dataset_q_storage, read_tables
    from .slab_io import SlabIO

    def refuse(gate, got, want, why, fix):
        raise ValueError(f"GATE {gate}: got {got}; want {want}; why: {why}; fix: {fix}")

    def attr(ds, key, default=""):
        v = ds.attrs.get(key, default)
        return v.decode() if isinstance(v, bytes) else (str(v) if isinstance(v, str) else v)

    fix = ("run gw.epsmat_cli mode = project on BerkeleyGW's eps0mat.h5/epsmat.h5 and "
           "restart from its output_dir")

    def _read_proj_meta():
        with open_h5_settled(filename, "r") as f:
            _require_current(f)
            v_st, v_h = dataset_q_storage(f["V_qmunu"]), attr(f["V_qmunu"], "qirr_table_hash")
            sh, h_file, om_file, prov, tbls = {}, None, None, {}, {}
            for role, omega in roles.items():
                name = PROJECTED_W_DATASETS[role]
                if name not in f:
                    refuse("screening_source_dataset", f"no {name} in {filename}",
                           f"{name} ({role} W)", f"the {role} role reads it", fix
                           + (" from a frequency_dependence 3 epsilon" if role == "probe" else ""))
                ds = f[name]
                if attr(ds, "W0_source") != "bgw_epsmat":
                    refuse("screening_source_provenance",
                           f"{name} W0_source = {attr(ds, 'W0_source')!r}", "'bgw_epsmat'",
                           "screening_source = bgw_epsmat reads BerkeleyGW's projected epsilon "
                           "and nothing else under its name", fix)
                om = complex(float(ds.attrs.get("omega_ry_re", np.nan)),
                             float(ds.attrs.get("omega_ry_im", np.nan)))
                if not abs(om - complex(omega)) <= 1e-5 * max(1.0, abs(complex(omega))):
                    refuse("screening_source_frequency",
                           f"{name} at omega = {om} Ry, the run's {role} omega = {complex(omega)} Ry",
                           "the same frequency", "the pole fit places W at the run's frequency",
                           "set ppm_omega_p to the epsilon file's imaginary frequency (Ry)")
                ds_storage = dataset_q_storage(ds)
                if ds_storage != v_st or (
                        v_st == "ibz" and attr(ds, "qirr_table_hash") != v_h):
                    refuse("screening_source_q_rows",
                           f"{name} q storage {ds_storage} / tables "
                           f"{attr(ds, 'qirr_table_hash')}, V {v_st} / {v_h}",
                           "V's stored q rows", "W and V are read row by row together", fix)
                sh[role] = (name, tuple(int(s) for s in ds.shape), ds.dtype)
                prov[role] = {"dataset": name, "omega_ry": om,
                              "bgw_files": attr(ds, "bgw_files"),
                              "bgw_reference": attr(ds, "bgw_reference")}
                if not (wedge and v_st == "ibz") and ds_storage == "ibz":
                    tbls[role] = _pack_qirr_tables(read_tables(f, name))
            if "bgw_epsinv_head" in f:
                d = f["bgw_epsinv_head"]
                h_file = np.asarray(d[()], dtype=np.complex128).reshape(-1)
                om_file = (np.asarray(d.attrs["omega_ry_re"], dtype=np.float64)
                           + 1j * np.asarray(d.attrs["omega_ry_im"], dtype=np.float64))
            if with_bare:
                sh["bare"] = ("V_qmunu", tuple(int(n) for n in f["V_qmunu"].shape),
                              f["V_qmunu"].dtype)
                if not (wedge and v_st == "ibz") and v_st == "ibz":
                    tbls["bare"] = _pack_qirr_tables(read_tables(f, "V_qmunu"))
            return v_st, sh, h_file, om_file, prov, tbls

    v_storage, shapes, heads_file, omegas_file, provenance, packed_tbls = (
        rank0_read_payload(
            filename, stage="restart.read_projected_screening/meta",
            read=_read_proj_meta, mesh=mesh_xy))
    heads = {}
    for role, omega in roles.items():
        hit = (np.flatnonzero(np.abs(omegas_file - complex(omega))
                              <= 1e-5 * max(1.0, abs(complex(omega))))
               if heads_file is not None else np.zeros(0, int))
        if hit.size != 1:
            refuse("screening_source_head", f"no BerkeleyGW head at omega = {complex(omega)} Ry "
                   f"in {filename}", "bgw_epsinv_head at every role's frequency",
                   "the q->0 head of the projected W is BerkeleyGW's eps^-1_00(q0)", fix)
        heads[role] = complex(heads_file[int(hit[0])])

    out = {}
    with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
        for role, (name, shape, dtype) in shapes.items():
            mu_tag = padded_mu_axis(int(shape[-1]), mesh_xy)
            off, req, spec = _munu_slab_request(shape, mu_tag.carrier)
            arr = io.read_slab(name, shape=req, dtype=dtype, offset=off,
                               mesh=mesh_xy, partition_spec=spec)
            for axis in (-2, -1):
                authenticate_axis(arr, mu_tag, axis=axis,
                                  where=f"read_projected_screening dataset {name!r}")
            if not (wedge and v_storage == "ibz"):
                arr = _unfold_wedge(
                    arr, _unpack_qirr_tables(packed_tbls.get(role)),
                    mu_tag.carrier, mesh_xy)
            out[role] = arr
    return out, heads, provenance


def read_interaction(filename, kind, mesh_xy, *, nohead=False):
    """Return a padded, full-q interaction with P(None, x, y) sharding."""
    ds_name = rank0_read_payload(
        filename, stage=f"restart.interaction_dataset/{kind}",
        read=lambda: _interaction_dataset(filename, kind, nohead),
        mesh=mesh_xy)
    return read_munu_tensor_from_h5(filename, ds_name, mesh_xy)


@functools.lru_cache(maxsize=None)
def _squeeze_leading_axis(mesh_xy):
    def _squeeze(a):
        return a[0]

    return jax.jit(_squeeze, out_shardings=NamedSharding(mesh_xy, P("x", "y")))


@functools.lru_cache(maxsize=None)
def _qgrid_zeros_fn(mesh_xy, n_pad: int, grid: tuple[int, ...], dtype):
    target_dtype = jnp.dtype(dtype)

    def _zeros():
        return jnp.zeros((n_pad, n_pad) + grid, target_dtype)

    return jax.jit(
        _zeros,
        out_shardings=NamedSharding(mesh_xy, P("x", "y", None, None, None)))


@functools.lru_cache(maxsize=None)
def _reshape_qgrid_w(mesh_xy, grid: tuple[int, ...]):
    def _relayout(x):
        return x.reshape(grid + x.shape[-2:]).transpose(3, 4, 0, 1, 2)

    return jax.jit(
        _relayout,
        out_shardings=NamedSharding(mesh_xy, P("x", "y", None, None, None)))


@functools.lru_cache(maxsize=None)
def _canonical_coarse_psi(mesh_xy, width: int, carrier: int):
    out = NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))

    def _canonical(a):
        masked = jnp.where(jnp.arange(a.shape[-1]) < width, a, 0)
        return jnp.pad(
            masked[..., :min(carrier, a.shape[-1])],
            ((0, 0), (0, 0), (0, 0), (0, max(0, carrier - a.shape[-1]))))

    return jax.jit(_canonical, out_shardings=out)


@contextlib.contextmanager
def _interaction_rows(filename, kind, mesh_xy, *, nohead=False, gamma_only=False):
    """Context manager yielding ``(read_rows, n_q, n_rmu_pad, dtype)`` for ``(q, μ, ν)``.

    Rank 0 resolves the dataset name, shape, dtype, and optional q-IBZ tables
    in one serial open before opening ONE collective ``SlabIO`` handle (zero
    cross-stack overlap; no per-block open/close churn).  For a wedge dataset,
    the wedge is read once and ``SlabIO`` is closed immediately before yielding.
    """
    from .slab_io import SlabIO
    from symmetry_maps import dataset_q_storage, read_tables, unfold_isdf_operator

    def _read_meta():
        names = {"bare": "V_qmunu", "screened": "W0_qmunu", "screened_ladder": LADDER_W0}
        name = names[kind]
        with open_h5_settled(filename, "r") as f:
            _require_current(f)
            if name not in f or not bool(f[name].attrs.get(
                    "V_ready" if kind == "bare" else "W0_ready", kind == "bare")):
                raise ValueError(f"{filename}: {kind} interaction was not persisted")
            if nohead and name + "_nohead" in f:
                name += "_nohead"
            tbl = (read_tables(f, name)
                   if dataset_q_storage(f[name]) == "ibz" else None)
            return (name, tuple(int(s) for s in f[name].shape),
                    f[name].dtype, _pack_qirr_tables(tbl))

    name, ds_shape, ds_dtype, packed_tbl = rank0_read_payload(
        filename, stage=f"restart.interaction_rows/{kind}",
        read=_read_meta, mesh=mesh_xy)
    tables = _unpack_qirr_tables(packed_tbl)
    if len(ds_shape) != 3:
        raise ValueError(_REGENERATE)
    mu_tag = padded_mu_axis(int(ds_shape[-1]), mesh_xy)
    n_pad = mu_tag.carrier
    spec = P(None, "x", "y")

    def _read_slab(io, q0, n):
        arr = io.read_slab(name, shape=(int(n), n_pad, n_pad), dtype=ds_dtype,
                           offset=(int(q0), 0, 0), mesh=mesh_xy, partition_spec=spec)
        for axis in (-2, -1):
            authenticate_axis(arr, mu_tag, axis=axis,
                              where=f"_interaction_rows dataset {name!r}")
        return arr

    if tables is None:
        with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
            yield (lambda q0, n: _read_slab(io, q0, n)), int(ds_shape[0]), n_pad, ds_dtype
        return

    t = tables.padded(int(n_pad))
    irr, sym = np.asarray(t.irr_idx_q), np.asarray(t.sym_idx_q)
    q_irr = np.asarray(t.q_irr_frac)
    with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
        if gamma_only:
            p = int(irr[0])
            wedge, irr, q_irr = _read_slab(io, p, 1), np.zeros_like(irr), q_irr[p:p + 1]
        else:
            wedge = _read_slab(io, 0, ds_shape[0])

    def _unfold(q0, n):
        rows = slice(int(q0), int(q0) + int(n))
        if gamma_only and (int(q0), int(n)) != (0, 1):
            raise ValueError("_interaction_rows: a gamma_only reader serves row 0 alone")
        return unfold_isdf_operator(
            wedge, irr_idx=irr[rows], sym_idx=sym[rows], sym_perm=t.sym_perm,
            L_table=t.L_table, q_irr_frac=q_irr, mesh_xy=mesh_xy,
            n_sym_spatial=int(t.n_sym_spatial))
    yield _unfold, int(irr.size), n_pad, ds_dtype


def read_interaction_gamma(filename, kind, mesh_xy, *, nohead=False):
    """The q = 0 tile of a persisted interaction, ``(μ_pad, ν_pad)`` at ``P('x', 'y')``.

    One stored row is read (a wedge's Γ parent, unfolded through Γ's own
    action): the BSE exchange needs this tile alone, and reading the full zone
    to keep it held N_k tiles at the load's peak.
    """
    with _interaction_rows(
            filename, kind, mesh_xy, nohead=nohead, gamma_only=True) as (
            read_rows, _, _, _):
        row = read_rows(0, 1)
    return _squeeze_leading_axis(mesh_xy)(row)


@functools.lru_cache(maxsize=None)
def _qgrid_block_writer(mesh_xy, grid):
    """``write(out, block, q0) -> out``: rows ``[q0, q0 + b)`` of a ``(b, μ, ν)`` block into the
    ``(μ, ν, kx, ky, kz)`` tile, ``out`` DONATED so the tile is the one buffer that grows."""
    nq = int(np.prod(grid))
    out_sh = NamedSharding(mesh_xy, P("x", "y", None, None, None))

    def write(out, block, q0):
        flat = out.reshape(out.shape[:2] + (nq,))
        flat = jax.lax.dynamic_update_slice_in_dim(
            flat, jnp.moveaxis(block, 0, -1), q0, axis=2)
        return flat.reshape(out.shape)
    return jax.jit(write, donate_argnums=(0,), out_shardings=out_sh)


def read_interaction_qgrid(filename, kind, mesh_xy, grid, *, nohead=False):
    """A persisted interaction on the full q grid in the BSE layout,
    ``(μ_pad, ν_pad, kx, ky, kz)`` at ``P('x', 'y', None, None, None)``.

    Built in q blocks, each written into the donated output: the ``(q, μ, ν)``
    read layout and the ``(μ, ν, q)`` BSE layout are never both whole.  A
    block is one fixed tile (``runtime.tiles.TILE_BYTES``) per rank, or an
    eighth of the zone when that is larger: a wedge's unfold bakes each
    block's rows into its program, so at most eight programs compile.  The
    last block is clamped onto its neighbour (rewriting identical rows), so
    one write program serves every block.
    """
    from runtime import tiles
    grid = tuple(int(n) for n in grid)
    with _interaction_rows(filename, kind, mesh_xy, nohead=nohead) as (
            read_rows, nq, n_pad, dtype):
        if nq != int(np.prod(grid)):
            raise ValueError(f"{filename}: {kind} interaction holds {nq} q rows; "
                             f"the k grid {grid} has {int(np.prod(grid))}")
        tile_row = 16 * n_pad * n_pad // int(mesh_xy.devices.size)
        b = min(nq, max(1, int(tiles.TILE_BYTES) // max(1, tile_row), -(-nq // 8)))
        out = _qgrid_zeros_fn(mesh_xy, n_pad, grid, dtype)()
        write = _qgrid_block_writer(mesh_xy, grid)
        for q0 in range(0, nq, b):
            q0 = min(q0, nq - b)
            out = write(out, read_rows(q0, b), jnp.int32(q0))
    return out


def read_wavefunctions(filename, input_file, mesh_xy, *, bands=None,
                       family="charge", sym=None, header=None):
    """Return full-k ψ(k, band, spin, μ_X) in canonical centroid order.

    ``bands`` is a contiguous sequence of indices in the stored band window.
    Spin is the selected family's true extent, without padding or projection.
    """
    from .slab_io import SlabIO
    names = {"charge": "psi_parent_y", "current": "psi_parent_y_transverse"}
    name = names[family]

    if (header is not None
            and family in header.get("family_shapes", {})
            and family in header.get("family_dtypes", {})):
        shape = tuple(int(s) for s in header["family_shapes"][family])
        dtype = header["family_dtypes"][family]
    else:
        def _read_wfn_meta():
            with open_h5_settled(filename, "r") as f:
                _require_current(f)
                return tuple(int(s) for s in f[name].shape), f[name].dtype

        shape, dtype = rank0_read_payload(
            filename, stage=f"restart.read_wavefunctions/{name}",
            read=_read_wfn_meta, mesh=mesh_xy)
    if bands is None:
        bands = np.arange(shape[1])
    bands = np.asarray(bands, dtype=np.int64)
    if (bands.size == 0 or bands[0] < 0 or bands[-1] >= shape[1]
            or not np.array_equal(bands, np.arange(bands[0], bands[0]+bands.size))):
        raise ValueError("Bundle wavefunction bands must be a nonempty contiguous stored window")
    width = padded_mu_extent(shape[-1], mesh_xy)
    spec = P(None, None, None, "x")
    with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
        face = io.read_slab(name, shape=(shape[0], bands.size, shape[2], width),
            dtype=dtype, offset=(0, int(bands[0]), 0, 0), mesh=mesh_xy,
            partition_spec=spec)
    return unfold_parent_faces((face,), filename, input_file, mesh_xy,
                               family=family, sym=sym, header=header)[0]


def read_lr_channels(filename, *, mesh):
    """W0's dressed long-range channels (group ``W0_lr``, ``gw.lr_channels``), or ``None``.

    Device Ft on all-rank centroid shards, one row per W0 wedge q;
    small P/channel metadata stay on hosts. ``Ft`` (n_q, n_L, mu_carrier) canonical
    order, ``P`` (n_q, n_L, n_L), ``gvec`` (n_q, n_L, 3), ``v`` (n_q, n_L),
    ``q_frac`` (n_q, 3), ``n_z``, ``sys_dim``, ``head_kernel`` and ``tables``: W0's own unfold
    tables (``None`` when W0 is stored on the full zone).
    """
    from .tagged_arrays import LR_CHANNELS_GROUP

    def _read_lr_meta():
        with open_h5_settled(filename, "r") as f:
            if LR_CHANNELS_GROUP not in f:
                return None
            g = f[LR_CHANNELS_GROUP]
            meta = {k: g[k][()] for k in ("P", "gvec", "v", "q_frac")}
            sh, dt = tuple(int(s) for s in g["Ft"].shape), g["Ft"].dtype
            meta["n_mu_logical"] = int(sh[-1])
            meta.update(n_z=int(g.attrs["n_z"]), sys_dim=int(g.attrs["sys_dim"]),
                        head_kernel=str(g.attrs["head_kernel"]))
            from symmetry_maps import dataset_q_storage, read_tables
            tbl = (read_tables(f, "W0_qmunu")
                   if dataset_q_storage(f["W0_qmunu"]) == "ibz" else None)
            return meta, sh, dt, _pack_qirr_tables(tbl)

    loaded = rank0_read_payload(
        filename, stage="restart.read_lr_channels/meta",
        read=_read_lr_meta, mesh=mesh)
    if loaded is None:
        return None
    out, shape, dtype, packed_tbl = loaded
    out["tables"] = _unpack_qirr_tables(packed_tbl)
    from runtime.padding import padded_mu_extent
    from .slab_io import SlabIO
    with SlabIO(filename, mode="r", mesh=mesh) as io:
        out["Ft"] = io.read_slab(f"{LR_CHANNELS_GROUP}/Ft",
            shape=shape[:-1]+(padded_mu_extent(shape[-1], mesh),), dtype=dtype,
            partition_spec=P(None, None, ("x", "y")))
    return out


@functools.lru_cache(maxsize=32)
def _slice_band_window_kernel(sharding, start: int, stop: int):
    """Zero-comm on-device slice along the replicated band axis."""
    return jax.jit(lambda x: x[:, start:stop], out_shardings=sharding)


def _read_bse_psi_pair(filename, input_file, mesh_xy, val_indices, cond_indices,
                       *, sym=None, header=None):
    """Read (psi_v, psi_c) in ONE SlabIO + unfold pass whenever their union is compact."""
    vi = np.asarray(val_indices, dtype=np.int64)
    ci = np.asarray(cond_indices, dtype=np.int64)
    vi_contig = (vi.size > 0
                 and np.array_equal(vi, np.arange(vi[0], vi[0] + vi.size)))
    ci_contig = (ci.size > 0
                 and np.array_equal(ci, np.arange(ci[0], ci[0] + ci.size)))
    extra = {}
    if sym is not None:
        extra["sym"] = sym
    if header is not None:
        extra["header"] = header
    if vi_contig and ci_contig:
        lo = int(min(vi[0], ci[0]))
        hi = int(max(vi[-1], ci[-1])) + 1
        # Single-pass union read whenever the gap is small (BSE val+cond are adjacent).
        if (hi - lo) <= 2 * int(vi.size + ci.size):
            union_psi = read_wavefunctions(
                filename, input_file, mesh_xy,
                bands=np.arange(lo, hi, dtype=np.int64), **extra)
            sh = union_psi.sharding
            v = _slice_band_window_kernel(
                sh, int(vi[0]) - lo, int(vi[0]) - lo + int(vi.size))(union_psi)
            c = _slice_band_window_kernel(
                sh, int(ci[0]) - lo, int(ci[0]) - lo + int(ci.size))(union_psi)
            return v, c
    v = read_wavefunctions(filename, input_file, mesh_xy, bands=val_indices, **extra)
    c = read_wavefunctions(filename, input_file, mesh_xy, bands=cond_indices, **extra)
    return v, c


def read_bse_payload(filename, input_file, mesh_xy, val_indices, cond_indices,
                     *, nohead=False, full_exchange=False, screened_w=None,
                     screened=True, read_psi=True, w_series="w_rpa",
                     sym=None, header=None):
    """Return canonical BSE ψ faces, Γ exchange and the screened q grid.

    A missing stored W is accepted only with an explicit screened body
    from the response owner. Bare V is never used as the direct term.
    ``screened=False`` (a kernel without the direct term) reads no W and
    returns ``None`` in its place; ``read_psi=False`` (a bundle about to be
    densified, whose ψ the fine htransform replaces) returns ``None`` for both
    ψ faces.
    """
    if screened and w_series == "w_bse" and screened_w is not None:
        raise ValueError(
            "GATE bse_ladder_w0: bse_screening_diagrams = w_bse reads the stored "
            "ladder W(0); a rebuilt static W is the RPA one")

    need_prov = bool(screened and screened_w is None and w_series != "w_bse")
    need_ladder = bool(screened and w_series == "w_bse")
    if (header is not None
            and (not need_prov or "w0_provenance" in header)
            and (not need_ladder or header.get("ladder_w0_checked"))):
        m = header
        w0_prov = header.get("w0_provenance") if need_prov else None
    elif getattr(read_metadata, "__module__", "") != __name__:
        if need_ladder:
            require_ladder_w0(filename)
        m = read_metadata(filename, w_series=w_series if screened else "w_rpa")
        w0_prov = (m.get("w0_provenance") or read_w0_provenance(filename)) if need_prov else None
    else:
        # ONE rank-0 serial open + ONE broadcast for ladder gate, metadata, and W0 provenance.
        def _read_bse_meta():
            with open_h5_settled(filename, "r") as f:
                if need_ladder:
                    _require_ladder_w0_from_open_h5(f, filename)
                meta = _read_metadata_from_open_h5(
                    f, w_series=w_series if screened else "w_rpa")
                prov = meta["w0_provenance"] if need_prov else None
                return meta, prov

        m, w0_prov = rank0_read_payload(
            filename, stage="restart.read_bse_payload/meta",
            read=_read_bse_meta, mesh=mesh_xy)
    if screened and not m["screened_ready"] and screened_w is None:
        raise ValueError(
            "GATE bse_requires_screened_w0: missing stored W0 and no "
            "screened body supplied by the static response owner")
    v = c = None
    if read_psi:
        v, c = _read_bse_psi_pair(
            filename, input_file, mesh_xy, val_indices, cond_indices,
            sym=sym, header=m)
    grid = tuple(int(n) for n in m["grid"])
    # Γ's exchange tile alone; the full-zone V only when a caller asks for it.
    V0 = read_interaction_gamma(filename, "bare", mesh_xy, nohead=nohead)
    V_full = (read_interaction_qgrid(filename, "bare", mesh_xy, grid, nohead=nohead)
              if full_exchange else None)
    if not screened:
        W = None
    elif screened_w is None:
        # Say which W the direct term reads: after a w_bse GW run the stored
        # W0 is the RPA rung, not the ladder W that run's Sigma used.
        if w_series == "w_bse":
            log.info(f"  W0 provenance: the BSE direct term reads the ladder-corrected "
                     f"W(0) ({LADDER_W0}, screening_diagrams = w_bse; "
                     f"bse_screening_diagrams = w_bse), not the RPA W0_qmunu")
            W = read_interaction_qgrid(filename, "screened_ladder", mesh_xy, grid,
                                       nohead=False)
        else:
            log.info("  W0 provenance: " + describe_w0_provenance(
                w0_prov,
                consumer="the BSE loader's W(0) (BSE direct term, ladder rung, TD-aGW)"))
            W = read_interaction_qgrid(filename, "screened", mesh_xy, grid, nohead=nohead)
    else:
        # A rebuilt (q, μ, ν) body: one relayout; the caller drops its copy.
        W = _reshape_qgrid_w(mesh_xy, grid)(screened_w)
    return v, c, V0, W, V_full


def read_coarse_interactions(filename, input_file, mesh_xy, *, include_interactions=True):
    """Return canonical coarse ψ and optional full-q V/W on the mesh.

    ψ is ``(full_k, physical_band, spin, mu_carrier)`` at
    ``P(None,None,None,('x','y'))``. The logical centroid count is explicit;
    carrier columns are exact zeros. V/W retain ``P(None,'x','y')``.
    ``include_interactions=False`` serves a pure refit, whose caller already
    owns the stored exchange used by its certificate and does not consume W.
    """
    from common.collectives import resolve_mesh
    if mesh_xy is None:
        mesh_xy = resolve_mesh()
    m = rank0_read_payload(
        filename, stage="restart.read_coarse_interactions/meta",
        read=lambda: read_metadata(filename), mesh=mesh_xy)
    nb = int(m["logical_band_count"])
    full = read_wavefunctions(filename, input_file, mesh_xy, bands=np.arange(nb))
    width = int(m["centroid_count"])
    carrier = int(padded_mu_extent(width, mesh_xy))
    canonical = _canonical_coarse_psi(mesh_xy, width, carrier)

    payload = {"psi": canonical(full), "kgrid": m["grid"],
               "enk": m["energies"][:, :nb], "band_window": m["band_window"],
               "n_mu_logical": width}
    if include_interactions:
        payload["Vqmunu"] = read_interaction(filename, "bare", mesh_xy)
        payload["W0"] = (read_interaction(filename, "screened", mesh_xy)
                         if m["screened_ready"] else None)
    return payload


def read_downfold_geometry(filename: str) -> dict:
    """The small, replicated facts, read in ONE serial open before any tensor moves."""
    with open_h5_settled(filename, "r") as f:
        _require_current(f)
        psi_key = "psi_parent_y"
        if psi_key not in f:
            raise ValueError(f"downfold: {filename} has no centroid wavefunctions.")
        if "V_qmunu" not in f:
            raise ValueError(
                f"downfold: {filename} has no V_qmunu.")
        if "W0_qmunu" not in f:
            raise ValueError(
                f"downfold: {filename} has no W0_qmunu — the parent GW run "
                f"wrote its V and psi but never got as far as persisting the "
                f"screened interaction.  A downfold of V alone is a "
                f"legitimate thing to want and is not what this driver does; "
                f"finish the parent run first.")
        if not bool(f["W0_qmunu"].attrs.get("W0_ready", False)):
            raise ValueError(
                f"downfold: {filename} carries W0_qmunu but its W0_ready "
                f"flag is FALSE — the dataset is the all-zeros PLACEHOLDER "
                f"the writer pre-allocates, not screening.  Downfolding it "
                f"would produce a small bundle full of zeros that every "
                f"shape check passes; the flag exists because that happened "
                f"once already.  Re-run the parent GW to completion.")
        if not bool(f["V_qmunu"].attrs.get("V_ready", True)):
            raise ValueError(
                f"downfold: {filename} says V_ready = False.")
        w0_prov = _read_w0_provenance_from_open_h5(f)
        geom = {
            "n_rmu_logical": (int(np.asarray(f["n_rmu_logical"])[()])
                              if "n_rmu_logical" in f
                              else int(f["V_qmunu"].shape[-1])),
            "kgrid": (tuple(int(v) for v in np.asarray(f["kgrid"])[:])
                      if "kgrid" in f else None),
            "band_window": (np.asarray(f["band_window"])[:].astype(np.int64)
                            if "band_window" in f else None),
            "band_window_split": (
                np.asarray(f["band_window_split"])[:].astype(np.int64)
                if "band_window_split" in f else None),
            "nb": int(f[psi_key].shape[1]),
            "nk": int(f["enk_full"].shape[0]),
            "nspinor": int(f[psi_key].shape[2]),
            "vhead": (np.asarray(f["vhead"])[()] if "vhead" in f else None),
            "whead": (np.asarray(f["whead"][:]) if "whead" in f else None),
            "omega_grid": (np.asarray(f["whead"].attrs["omega_grid"])
                           if "whead" in f and "omega_grid" in f["whead"].attrs
                           else None),
            # The head INTEGRAND's S tensor.  It rides through a downfold
            # untouched for the same reason vhead/whead do: the head channel
            # is a property of the cell and the screening, not of the ISDF
            # basis the tensors were compressed into.  Dropping it would make
            # a downfolded bundle silently unable to densify W (the child
            # would have to rebuild S from dipole.h5, which a bundle-only
            # consumer has no path to).
            "S_cart": (np.asarray(f["S_cart_head"][:])
                       if "S_cart_head" in f else None),
            "centroids_charge_md5": f.attrs.get("centroids_charge_md5"),
            "present": tuple(n for n in ("V_qmunu", "W0_qmunu", "V_qmunu_nohead", "W0_qmunu_nohead") if n in f),
        }
    # The downfolded U is the stored W0's series; after a w_bse GW run that
    # is the RPA rung, not the ladder W of the run's Sigma.  Said, not refused.
    log.info("  W0 provenance: " + describe_w0_provenance(
        w0_prov, consumer="downfold (U from W0_qmunu)"))
    if geom["kgrid"] is None:
        raise ValueError(
            f"downfold: {filename} carries no kgrid, so the q axis of "
            f"V/W cannot be split into (nkx, nky, nkz).  The Gram build is a "
            f"convolution over k and needs that split; there is no way to "
            f"guess it from the flat q extent.  The bundle predates the "
            f"kgrid stamp — regenerate it with a current gw_jax, or read the "
            f"grid off the WFN the parent run used and note that this "
            f"driver deliberately does not take a WFN (its whole premise is "
            f"that a finished restart is self-describing).")
    return geom


def read_interaction_orbits(src: str, mu_L: int, print_fn):
    """The parent's ``QirrTables``, or ``None`` when it stores the full BZ.

    THE TABLE IS READ, NOT RE-DERIVED, and that is the whole point.  Building
    ``(α, L)`` from geometry needs the parent's symmetry ops, which live on a
    WFN this driver deliberately does not open — and even if it did, a
    second derivation of the permutation would be a second answer to a
    question the parent's own file already answers.  ``qirr_store`` persists
    the tables beside the tensor they deconstructed, so the selection is
    closed under exactly the permutation the parent's wedge storage rests on.

    Returns ``None`` — an ABSENCE, announced as one — when the parent's
    ``V_qmunu`` is stored on the full BZ.  Nothing is wrong in that case; the
    selection is point-granular, closure is unmeasured, and the child cannot
    be wedge-stored because there is no wedge in its lineage to store it on.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import dataset_q_storage, read_tables

    try:
        with open_h5_settled(src, "r", settle_s=GUARD_SETTLE_S) as f:
            storage = dataset_q_storage(f["V_qmunu"])
        if storage != "ibz":
            print_fn(
                "  [downfold/star] the parent stores V_qmunu on the FULL BZ, "
                "so it carries no centroid source map and this run's "
                "selection is POINT-GRANULAR: orbit closure is UNMEASURED, "
                "which is an absence and not a pass, and the child cannot be "
                "wedge-stored (there is no wedge in its lineage).  Set the "
                "PARENT run's restart_q_storage = auto to get both.")
            return None
        tables = read_tables(src, "V_qmunu")
    except (KeyError, ValueError, OSError) as exc:
        print_fn(
            f"  [downfold/star] the parent's q_irr tables could not be read "
            f"({type(exc).__name__}: {exc}).  Falling back to a "
            f"POINT-GRANULAR selection with closure UNMEASURED — an absence, "
            f"not a pass.")
        return None

    perm = np.asarray(tables.sym_perm)
    if int(perm.shape[1]) < int(mu_L):
        raise ValueError(
            f"downfold: the parent's stored sym_perm describes "
            f"{int(perm.shape[1])} centroids but the bundle declares "
            f"mu_L={mu_L}.  The table and the tensor are not about the same "
            f"centroid set, and selecting orbits against the wrong table "
            f"would produce a child whose 'orbits' are arbitrary index "
            f"classes.")
    print_fn(
        f"  [downfold/star] parent centroid source map read from its own "
        f"q_irr tables: {int(perm.shape[0])} op rows "
        f"({int(tables.n_sym_spatial)} spatial + TRS) over "
        f"{int(perm.shape[1])} centroids, {int(np.asarray(tables.q_irr_frac).shape[0])} "
        f"of {int(np.asarray(tables.irr_idx_q).shape[0])} q on the wedge.")
    return tables


def read_downfold_inputs(filename, input_file, mesh_xy):
    """Return authenticated geometry, full-k faces and linear interactions."""
    if not input_file:
        raise ValueError("parent_input_file is required")
    geom = read_downfold_geometry(filename)
    state = load_restart_state_from_h5(filename, mesh_xy)
    psi, = unfold_parent_faces((state.psi_nmu_parent,), filename, input_file, mesh_xy)
    state.psi_rmu_Y = jax.lax.with_sharding_constraint(
        psi, NamedSharding(mesh_xy, P(None, None, None, "y")))
    state.psi_rmuT_X = jax.lax.with_sharding_constraint(
        jnp.conj(psi).transpose(0, 3, 1, 2),
        NamedSharding(mesh_xy, P(None, "x", None, None)))
    state.psi_nmu_parent = state.psi_mun_parent = None
    tensors = {name: state.V_qmunu if name == "V_qmunu" else
               read_munu_tensor_from_h5(filename, name, mesh_xy)
               for name in geom["present"]}
    return geom, state, tensors


@functools.lru_cache(maxsize=16)
def _dipole_delta_program(mesh_xy, nr, nc, from_energies):
    """Selected E_row-E_col with inert carrier slots; no field is cached."""
    def delta(a, b):
        d = a[:, :, None] - b[:, None, :] if from_energies else a
        live = ((jnp.arange(d.shape[1])[None, :, None] < nr)
                & (jnp.arange(d.shape[2])[None, None, :] < nc))
        return jnp.where(live, d, jnp.inf)
    return jax.jit(delta, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))


def _dipole_band_pair(value):
    """Band selections and carriers are exact integer pairs, never rounded."""
    a = np.asarray(value)
    if a.shape != (2,) or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("dipole band ranges and carriers must be pairs of integers")
    return tuple(map(int, a))


def load_dipole_h5(path: str | Path, *, wfn_path, mesh_xy,
                   band_rows=None, band_cols=None, band_shape=None):
    """Read a selected velocity window through the canonical SlabIO owner.

    ``band_rows`` and ``band_cols`` are absolute half-open band ranges.  The
    default is the complete stored axis; QP rotations request their complete
    active square, whereas an optical source requests only its c/v rectangle.
    ``band_shape`` may name the consumer's legal padded extents.  Both matrix
    axes stay distributed, at ``P(None, None, 'x', 'y')``; returned energy
    differences have ``P(None, 'x', 'y')``.  Padding contains zero velocity and
    infinite Delta, so it contributes no transitions.  Attributes retain the
    file's provenance and include the selected logical band ranges.

    Basis, format and band-coverage admission precede every field read.
    Energies are read as two selected vectors, never as a host band square.
    """
    from .dipole import (BAND_ENERGIES_DATASET, LEGACY_DELTA_E_DATASET,
                         require_dipole_bands, require_dipole_basis,
                         require_dipole_format)
    from .slab_io import SlabIO

    def _read_dipole_meta():
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"dipole file {path!s} not found; build it from the deck's WFN "
                "with python -m psp.get_dipole_mtxels -i <deck>.in")
        with open_h5_settled(str(path), "r") as f:
            at = dict(f.attrs)
            require_dipole_format(at, dipole_path=path)
            require_dipole_basis(at, dipole_path=path, wfn_path=wfn_path)
            sh = tuple(int(s) for s in f["dipole_cart"].shape)
            if len(sh) != 4 or sh[0] != 3 or sh[2] != sh[3]:
                raise ValueError(f"{path}: dipole_cart must be (3, nk, nb, nb), got {sh}")
            _, nk_l, nb_l, _ = sh
            r_pair = _dipole_band_pair((0, nb_l) if band_rows is None else band_rows)
            c_pair = _dipole_band_pair((0, nb_l) if band_cols is None else band_cols)
            for window in (r_pair, c_pair):
                require_dipole_bands(at, nb_l, *window, dipole_path=path,
                                     where="selected dipole window")
            has_e = BAND_ENERGIES_DATASET in f
            e_name = BAND_ENERGIES_DATASET if has_e else LEGACY_DELTA_E_DATASET
            expected = (nk_l, nb_l) if has_e else (nk_l, nb_l, nb_l)
            if e_name not in f or tuple(f[e_name].shape) != expected:
                raise ValueError(f"{path}: {e_name} must have shape {expected}")
            return at, nk_l, nb_l, r_pair, c_pair, has_e, e_name

    attrs, nk, nb, rows, cols, has_energies, energy_name = rank0_read_payload(
        str(path), stage="restart.load_dipole/meta",
        read=_read_dipole_meta, mesh=mesh_xy)
    nr, nc = rows[1] - rows[0], cols[1] - cols[0]
    spec = P(None, None, "x", "y")
    carriers = tuple(int(padded_axis(n, mesh_xy, name="dipole band window",
                        spec=spec, axis=i + 2).carrier) for i, n in enumerate((nr, nc)))
    rp, cp = carriers if band_shape is None else _dipole_band_pair(band_shape)
    if rp < nr or cp < nc or rp % int(mesh_xy.shape["x"]) or cp % int(mesh_xy.shape["y"]):
        raise ValueError("dipole band_shape must cover the selected window and tile its X/Y axes")
    with SlabIO(path, mode="r", mesh=mesh_xy) as io:
        velocity = io.read_slab("dipole_cart", shape=(3, nk, rp, cp),
            offset=(0, 0, rows[0], cols[0]), valid_shape=(3, nk, nr, nc),
            dtype=np.complex128, partition_spec=spec)
        if has_energies:
            er = io.read_slab(energy_name, shape=(nk, rp), offset=(0, rows[0]),
                valid_shape=(nk, nr), dtype=np.float64, partition_spec=P(None, "x"))
            ec = io.read_slab(energy_name, shape=(nk, cp), offset=(0, cols[0]),
                valid_shape=(nk, nc), dtype=np.float64, partition_spec=P(None, "y"))
            delta = _dipole_delta_program(mesh_xy, nr, nc, True)(er, ec)
        else:
            delta = io.read_slab(energy_name, shape=(nk, rp, cp),
                offset=(0, rows[0], cols[0]), valid_shape=(nk, nr, nc),
                dtype=np.float64, partition_spec=P(None, "x", "y"))
            delta = _dipole_delta_program(mesh_xy, nr, nc, False)(delta, None)
    attrs.update(nbands=int(attrs["nbands"]), nk=int(nk),
                 band_rows=rows, band_cols=cols, stored_bands=int(nb))
    return velocity, delta, attrs


def require_screened_bundle(filename, *, include_w=True, print_fn=print):
    """Authenticate the GW→BSE handoff, including both persistence receipts."""
    with open_h5_settled(filename, "r") as f:
        _require_current(f)
        for name, ready in (("V_qmunu", "V_ready"), ("W0_qmunu", "W0_ready")):
            if name not in f or not bool(f[name].attrs.get(ready, name == "V_qmunu")):
                raise RuntimeError(f"{filename}: {name} {ready} is false or absent")
    print_fn(f"  BSE restart handoff verified: {os.path.basename(filename)}")


def read_qp_wfn_stamp(path) -> dict | None:
    """Is ``path`` a LORRAX QP WFN?  ``None`` when the file does not say.

    Returns the stamp written by :func:`write_qp_wfn_h5` — ``scheme``,
    ``band_start``, ``band_stop``, ``source`` and optional method provenance
    — or ``None``.

    THREE OUTCOMES, AND ONLY ONE OF THEM IS "NO".  A missing file, an
    unreadable one, and one with no stamp all return ``None``, which means
    **unverifiable**: BerkeleyGW's ``pw2bgw`` output, every WFN.h5 written
    before this stamp, and a QP WFN produced by some other tool are
    indistinguishable here, and a consumer must not read ``None`` as proof
    that the file is mean-field.  A consumer may only use a POSITIVE answer
    to refuse; the absence licenses nothing (``TASTE.md``: an absence is a
    claim about what was searched).

    An unrecognised scheme string is returned as-is rather than mapped onto
    the current one — a caller comparing it against
    :data:`QP_WFN_SCHEME` can then say "this file was written by a different
    version" instead of silently accepting it.
    """
    from .qp_wfn import (
        QP_ENERGY_DEFINITION_ATTR,
        QP_SOLVER_ATTR,
        QP_WFN_ATTR,
        SIGMA_EVAL_PROVENANCE_ATTR,
    )
    try:
        with open_h5_settled(str(path), "r", settle_s=GUARD_SETTLE_S) as h5:
            raw = h5.attrs.get(QP_WFN_ATTR)
            if raw is None:
                return None
            scheme = raw.decode() if isinstance(raw, bytes) else str(raw)
            def _get(name, default=None):
                v = h5.attrs.get(name, default)
                if isinstance(v, bytes):
                    return v.decode()
                return v
            return {
                "scheme": scheme,
                "band_start": (None if _get("qp_wfn_band_start") is None
                               else int(_get("qp_wfn_band_start"))),
                "band_stop": (None if _get("qp_wfn_band_stop") is None
                              else int(_get("qp_wfn_band_stop"))),
                "source": _get("qp_wfn_source", "") or "",
                "qp_solver": _get(QP_SOLVER_ATTR),
                "qp_energy_definition": _get(QP_ENERGY_DEFINITION_ATTR),
                "sigma_eval_provenance": _get(
                    SIGMA_EVAL_PROVENANCE_ATTR),
            }
    except (OSError, KeyError):
        return None


def read_qp_state_source_provenance(path) -> dict | None:
    """Read a restart source-state record; ``None`` means legacy/unproven."""
    from .qp_wfn import (QP_STATE_SOURCE_DATASET, _validate_qp_state_source)
    try:
        with open_h5_settled(str(path), "r", settle_s=GUARD_SETTLE_S) as h5:
            if QP_STATE_SOURCE_DATASET not in h5:
                return None
            raw = h5[QP_STATE_SOURCE_DATASET][()]
        payload = raw if isinstance(raw, bytes) else np.asarray(raw).tobytes()
        record = json.loads(payload.decode("utf-8", "strict").rstrip("\x00"))
    except (OSError, KeyError):
        return None
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError(
            f"{path}: {QP_STATE_SOURCE_DATASET} is not valid UTF-8 JSON") \
            from exc
    return _validate_qp_state_source(record, path=str(path))


def read_qp_rotations_metadata(h5_path: str) -> dict:
    """Read ONLY the small metadata datasets of ``qp_wfn_rotations.h5``.

    Validates that the file carries ``U_mnk``, ``E_qp_nk_rydberg`` and the
    metadata tables without loading or unfolding the ``O(nk * nb^2)``
    ``U_mnk`` tensor (307 GB at 10k bands).
    """
    from .qp_wfn import QP_ROT_METADATA_DATASETS

    path = os.fspath(h5_path)
    with open_h5_settled(path, "r") as h5:
        required = ("U_mnk", "E_qp_nk_rydberg") + tuple(QP_ROT_METADATA_DATASETS)
        missing = [name for name in required if name not in h5]
        if missing:
            raise ValueError(
                f"{os.path.basename(path)} is not a complete QP rotation "
                f"artifact; missing {sorted(set(missing))}.")
        if "kirr_to_kfull" not in h5:
            raise ValueError(_REGENERATE)
        return {
            "band_range": np.asarray(h5["band_range"][()], dtype=np.int64),
            "kpoints_crys": np.asarray(h5["kpoints_crys"][()], dtype=np.float64),
            "kgrid": np.asarray(h5["kgrid"][()], dtype=np.int64),
            "kirr_to_kfull": np.asarray(h5["kirr_to_kfull"][()], dtype=np.int64),
            "U_shape": tuple(int(s) for s in h5["U_mnk"].shape),
        }


def read_qp_rotations_artifact(h5_path: str) -> dict:
    """Read one complete ``qp_wfn_rotations.h5`` Hamiltonian artifact.

    The physics arrays are unfolded through
    :func:`read_qp_rotations_full_bz`, so wedge and full-BZ storage retain
    one meaning.  The small identity datasets are read here as part of the
    same public format contract rather than independently in every physics
    driver.

    Returns ``U_mnk`` and ``E_qp_nk_rydberg`` on the full BZ together with
    ``band_range``, ``kpoints_crys``, ``kgrid`` and the optional legacy/source
    WFN fingerprint pair. SC artifacts may also carry the complete final
    energy ladder and fixed-N occupation state on that same full-BZ axis. A
    partial artifact is refused: a rotation without its matched eigenvalues,
    band labels or k-set cannot define ``H_QP = U diag(E_QP) U^H``; one
    fingerprint attribute without the other cannot define which identity
    scheme was used.
    """
    from .qp_wfn import (
        QP_ROT_FULL_ENERGIES_DATASET,
        QP_ROT_OCCUPATIONS_DATASET,
        QP_ROT_SC_POLICY_GROUP,
        QP_ROT_SC_POLICY_SCHEMA,
        QP_ROT_SC_PROTECTED_DATASET,
        QP_ROT_SC_IN_RANGE_DATASET,
        QP_ROT_SCISSOR_FIELDS,
        QP_ROT_METADATA_DATASETS,
        QP_ROT_WFN_FINGERPRINT_ATTR,
        QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR,
        QP_WFN_OCC_FAMILY_ATTR,
        QP_WFN_OCC_HASH_ATTR,
        QP_WFN_OCC_MU_RY_ATTR,
        QP_WFN_OCC_NELEC_ATTR,
        QP_WFN_OCC_WIDTH_RY_ATTR,
        _require_wfn_fingerprint,
        normalize_qp_sc_seed_policy,
    )
    path = os.fspath(h5_path)
    with open_h5_settled(path, "r") as h5:
        has_full_energies = QP_ROT_FULL_ENERGIES_DATASET in h5
        has_occupations = QP_ROT_OCCUPATIONS_DATASET in h5
    arrays = read_qp_rotations_full_bz(
        path, datasets=("U_mnk", "E_qp_nk_rydberg"))
    if has_occupations:
        arrays.update(read_qp_rotations_full_bz(
            path, datasets=(QP_ROT_OCCUPATIONS_DATASET,)))
    if has_full_energies:
        arrays.update(read_qp_rotations_full_bz(
            path, datasets=(QP_ROT_FULL_ENERGIES_DATASET,)))
    missing = [name for name in ("U_mnk", "E_qp_nk_rydberg")
               if name not in arrays]
    with open_h5_settled(path, "r") as h5:
        missing.extend(name for name in QP_ROT_METADATA_DATASETS
                       if name not in h5)
        if missing:
            raise ValueError(
                f"{os.path.basename(path)} is not a complete QP rotation "
                f"artifact; missing {sorted(set(missing))}.")
        arrays.update({
            "band_range": np.asarray(h5["band_range"][()], dtype=np.int64),
            "kpoints_crys": np.asarray(
                h5["kpoints_crys"][()], dtype=np.float64),
            "kgrid": np.asarray(h5["kgrid"][()], dtype=np.int64),
        })
        if has_full_energies:
            full_energies = np.asarray(
                arrays[QP_ROT_FULL_ENERGIES_DATASET], dtype=np.float64)
            band_start, band_stop = (
                int(x) for x in arrays["band_range"].tolist())
            if (full_energies.ndim != 2
                    or full_energies.shape[0] != arrays["U_mnk"].shape[0]
                    or full_energies.shape[1] < band_stop
                    or not np.all(np.isfinite(full_energies))):
                raise ValueError(
                    f"{os.path.basename(path)} has invalid complete final "
                    f"energy ladder shape {full_energies.shape} for U shape "
                    f"{arrays['U_mnk'].shape} and band_stop={band_stop}.")
            if not np.array_equal(
                    full_energies[:, band_start:band_stop],
                    np.asarray(arrays["E_qp_nk_rydberg"], dtype=np.float64)):
                raise ValueError(
                    f"{os.path.basename(path)} has a complete final energy "
                    "ladder whose active slice differs from E_qp_nk_rydberg.")
        if "kirr_to_kfull" not in h5:
            raise ValueError(_REGENERATE)
        arrays["kirr_to_kfull"] = np.asarray(h5["kirr_to_kfull"][()], dtype=np.int64)
        def _text(value):
            return value.decode("ascii") if isinstance(value, bytes) \
                else str(value)

        occupation_attrs = {
            "occ_hash": QP_WFN_OCC_HASH_ATTR,
            "mu_ry": QP_WFN_OCC_MU_RY_ATTR,
            "smearing_family": QP_WFN_OCC_FAMILY_ATTR,
            "smearing_width_ry": QP_WFN_OCC_WIDTH_RY_ATTR,
            "n_electrons": QP_WFN_OCC_NELEC_ATTR,
        }
        occupation_present = {
            key: name in h5.attrs for key, name in occupation_attrs.items()}
        if has_occupations != all(occupation_present.values()) \
                or (any(occupation_present.values())
                    and not all(occupation_present.values())):
            present = sorted(k for k, yes in occupation_present.items() if yes)
            missing_occ = sorted(k for k, yes in occupation_present.items()
                                 if not yes)
            raise ValueError(
                f"{os.path.basename(path)} has incomplete final occupation "
                f"provenance: table={has_occupations}, attrs={present}, "
                f"missing attrs={missing_occ}.")
        if has_occupations:
            occupations = np.asarray(
                arrays[QP_ROT_OCCUPATIONS_DATASET], dtype=np.float64)
            band_stop = int(np.asarray(h5["band_range"])[1])
            if (occupations.ndim != 2
                    or occupations.shape[0] != arrays["U_mnk"].shape[0]
                    or occupations.shape[1] < band_stop
                    or not np.all(np.isfinite(occupations))):
                raise ValueError(
                    f"{os.path.basename(path)} has invalid final occupation "
                    f"table shape {occupations.shape} for U shape "
                    f"{arrays['U_mnk'].shape} and band_stop={band_stop}.")
            provenance = {
                "occ_hash": _text(h5.attrs[QP_WFN_OCC_HASH_ATTR]),
                "mu_ry": float(h5.attrs[QP_WFN_OCC_MU_RY_ATTR]),
                "smearing_family": _text(
                    h5.attrs[QP_WFN_OCC_FAMILY_ATTR]),
                "smearing_width_ry": float(
                    h5.attrs[QP_WFN_OCC_WIDTH_RY_ATTR]),
                "n_electrons": float(h5.attrs[QP_WFN_OCC_NELEC_ATTR]),
            }
            if (not provenance["occ_hash"]
                    or provenance["smearing_family"] not in
                    ("mp1", "fd", "fixed")
                    or not all(np.isfinite(provenance[key]) for key in
                               ("mu_ry", "smearing_width_ry", "n_electrons"))):
                raise ValueError(
                    f"{os.path.basename(path)} has invalid final occupation "
                    "provenance values.")
            arrays["occupation_provenance"] = provenance
        else:
            arrays["occupation_provenance"] = None

        if QP_ROT_SC_POLICY_GROUP in h5:
            group = h5[QP_ROT_SC_POLICY_GROUP]
            schema = group.attrs.get("schema", None)
            if isinstance(schema, bytes):
                schema = schema.decode("ascii")
            required_policy = {
                QP_ROT_SC_PROTECTED_DATASET, QP_ROT_SC_IN_RANGE_DATASET}
            missing_policy = sorted(required_policy.difference(group.keys()))
            if str(schema) != QP_ROT_SC_POLICY_SCHEMA or missing_policy:
                raise ValueError(
                    f"{os.path.basename(path)} has an invalid SC seed policy: "
                    f"schema={schema!r}, missing={missing_policy}.")
            if "has_active_scissor" not in group.attrs:
                raise ValueError(
                    f"{os.path.basename(path)} SC seed policy does not say "
                    "whether an active scissor is present.")
            raw_has_fit = group.attrs["has_active_scissor"]
            if raw_has_fit not in (False, True, 0, 1):
                raise ValueError(
                    f"{os.path.basename(path)} SC seed policy has invalid "
                    f"has_active_scissor={raw_has_fit!r}.")
            has_fit = bool(raw_has_fit)
            present_fit = {name for name in QP_ROT_SCISSOR_FIELDS
                           if name in group.attrs}
            if present_fit != (set(QP_ROT_SCISSOR_FIELDS) if has_fit else set()):
                raise ValueError(
                    f"{os.path.basename(path)} has incomplete SC active "
                    f"scissor fields: has_active_scissor={has_fit}, "
                    f"present={sorted(present_fit)}.")
            fit = ({name: group.attrs[name]
                    for name in QP_ROT_SCISSOR_FIELDS} if has_fit else None)
            band_start, band_stop = (
                int(x) for x in arrays["band_range"].tolist())
            arrays["sc_seed_policy"] = normalize_qp_sc_seed_policy(
                {
                    "protected_mask": np.asarray(
                        group[QP_ROT_SC_PROTECTED_DATASET][()]),
                    "in_range_mask": np.asarray(
                        group[QP_ROT_SC_IN_RANGE_DATASET][()]),
                    "active_scissor": fit,
                },
                nk=int(arrays["U_mnk"].shape[0]),
                nb=band_stop - band_start,
            )
        else:
            arrays["sc_seed_policy"] = None

        has_scheme = QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR in h5.attrs
        has_fingerprint = QP_ROT_WFN_FINGERPRINT_ATTR in h5.attrs
        if has_scheme != has_fingerprint:
            raise ValueError(
                f"{os.path.basename(path)} has an incomplete source-WFN "
                "identity: fingerprint and scheme attributes must appear "
                "together.")
        if has_fingerprint:
            scheme = _text(h5.attrs[QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR])
            fingerprint = _text(h5.attrs[QP_ROT_WFN_FINGERPRINT_ATTR])
            fingerprint = _require_wfn_fingerprint(
                fingerprint,
                where=(f"{os.path.basename(path)} source-WFN fingerprint"))
        else:
            scheme = fingerprint = None
        arrays["source_wfn_fingerprint_scheme"] = scheme
        arrays["source_wfn_fingerprint"] = fingerprint
    return arrays


def validate_qp_rotations_frame(
        artifact: dict, *, kgrid, kpoints_crys, artifact_path) -> tuple[
            np.ndarray, np.ndarray, tuple[int, int]]:
    """Validate a compact QP eigensystem in one mean-field k frame.

    Source-WFN fingerprint authentication is a separate, stronger identity
    check owned by :func:`file_io.qp_wfn.authenticate_qp_rotations_source_wfn`.
    This service owns the remaining numerical and coordinate contract shared
    by compact-state and Hamiltonian consumers.  A caller still decides
    whether the artifact's complete band range must equal or be contained in
    its own active range.
    """
    name = os.path.basename(os.fspath(artifact_path))
    band_range = np.asarray(artifact["band_range"], dtype=np.int64)
    if band_range.shape != (2,):
        raise ValueError(
            f"{name} band_range has shape {band_range.shape}, expected (2,).")
    q0, q1 = (int(value) for value in band_range)
    if q1 <= q0:
        raise ValueError(
            f"{name} has empty/reversed QP band range [{q0},{q1}).")

    expected_kpts = np.asarray(kpoints_crys, dtype=np.float64)
    rot_kpts = np.asarray(artifact["kpoints_crys"], dtype=np.float64)
    if rot_kpts.shape != expected_kpts.shape:
        raise ValueError(
            f"{name} kpoints_crys has shape {rot_kpts.shape}, expected "
            f"{expected_kpts.shape} from the WFN symmetry service.")
    if not np.all(np.isfinite(rot_kpts)) or not np.all(
            np.isfinite(expected_kpts)):
        raise ValueError(f"{name} kpoints_crys contains non-finite values.")

    expected_grid = np.asarray(kgrid, dtype=np.int64)
    rot_grid = np.asarray(artifact["kgrid"], dtype=np.int64)
    if (rot_grid.shape != (3,) or expected_grid.shape != (3,)
            or not np.array_equal(rot_grid, expected_grid)):
        raise ValueError(
            f"{name} kgrid {rot_grid.tolist()} does not match the "
            f"WFN/symmetry kgrid {expected_grid.tolist()}.")

    dk = rot_kpts - expected_kpts
    dk -= np.rint(dk)
    worst_k = float(np.max(np.abs(dk))) if dk.size else 0.0
    if worst_k > 1.0e-6:
        bad = int(np.argmax(np.max(np.abs(dk), axis=1)))
        raise ValueError(
            f"{name} full-BZ k-point {bad} is {rot_kpts[bad].tolist()}, "
            f"but the WFN symmetry service has {expected_kpts[bad].tolist()} "
            f"(periodic max|Delta k|={worst_k:.3e}).")

    U = np.asarray(artifact["U_mnk"], dtype=np.complex128)
    E = np.asarray(artifact["E_qp_nk_rydberg"], dtype=np.float64)
    nk = int(expected_kpts.shape[0])
    nb = q1 - q0
    if U.shape != (nk, nb, nb):
        raise ValueError(
            f"{name} U_mnk has shape {U.shape}, expected ({nk},{nb},{nb}) "
            "from the full k-set and band_range.")
    if E.shape != (nk, nb):
        raise ValueError(
            f"{name} E_qp_nk_rydberg has shape {E.shape}, expected "
            f"({nk},{nb}).")
    if not np.all(np.isfinite(U)) or not np.all(np.isfinite(E)):
        raise ValueError(
            f"{name} U_mnk/E_qp_nk_rydberg contains non-finite values.")
    identity = np.eye(nb, dtype=np.complex128)[None, :, :]
    residual = float(np.max(np.abs(
        np.swapaxes(np.conj(U), -1, -2) @ U - identity)))
    if residual > 1.0e-10:
        raise ValueError(
            f"{name} U_mnk is not unitary: "
            f"max|U^H U-I|={residual:.3e} > 1e-10.")
    return U, E, (q0, q1)


def validate_qp_rotations_artifact(
        path, *, U_mnk, E_qp_nk_rydberg, band_range, kpoints_crys, kgrid,
        enk_full_nk_ry=None, occupations_kn=None,
        occupation_state=None, sc_seed_policy=None) -> None:
    """Require a closed companion file to equal its publication inputs."""
    if (occupations_kn is None) != (occupation_state is None):
        raise ValueError(
            "QP rotations validation needs occupations_kn and "
            "occupation_state together.")
    artifact = read_qp_rotations_artifact(path)
    required = {
        "U_mnk": np.asarray(U_mnk),
        "E_qp_nk_rydberg": np.asarray(E_qp_nk_rydberg, dtype=np.float64),
        "band_range": np.asarray(band_range, dtype=np.int64),
        "kpoints_crys": np.asarray(kpoints_crys, dtype=np.float64),
        "kgrid": np.asarray(kgrid, dtype=np.int64),
    }
    optional = {
        "E_full_nk_rydberg": enk_full_nk_ry,
        "occupations_kn": occupations_kn,
    }
    for name, expected in required.items():
        if not np.array_equal(np.asarray(artifact[name]), expected):
            raise ValueError(
                "QP rotations staging validation: closed dataset "
                f"{name!r} differs from the state handed to the writer.")
    for name, expected in optional.items():
        present = name in artifact
        if present != (expected is not None):
            raise ValueError(
                "QP rotations staging validation: optional dataset "
                f"{name!r} presence differs from the writer request.")
        if present and not np.array_equal(
                np.asarray(artifact[name]), np.asarray(expected)):
            raise ValueError(
                "QP rotations staging validation: closed dataset "
                f"{name!r} differs from the state handed to the writer.")
    if artifact["source_wfn_fingerprint"] is None:
        raise ValueError(
            "QP rotations staging validation: closed artifact has no "
            "source-WFN fingerprint.")
    expected_provenance = (
        None if occupation_state is None else {
            "occ_hash": occupation_state.occ_hash,
            "mu_ry": float(occupation_state.mu_ry),
            "smearing_family": str(occupation_state.smearing_family),
            "smearing_width_ry": float(
                occupation_state.smearing_width_ry),
            "n_electrons": float(occupation_state.n_electrons),
        })
    if artifact["occupation_provenance"] != expected_provenance:
        raise ValueError(
            "QP rotations staging validation: closed occupation provenance "
            "differs from the state handed to the writer.")
    from .qp_wfn import normalize_qp_sc_seed_policy
    expected_policy = normalize_qp_sc_seed_policy(
        sc_seed_policy, nk=int(np.shape(U_mnk)[0]),
        nb=int(band_range[1]) - int(band_range[0]))
    got_policy = artifact["sc_seed_policy"]
    if (got_policy is None) != (expected_policy is None):
        raise ValueError(
            "QP rotations staging validation: SC seed policy presence "
            "differs from the writer request.")
    if got_policy is not None:
        for name in ("protected_mask", "in_range_mask"):
            if not np.array_equal(got_policy[name], expected_policy[name]):
                raise ValueError(
                    "QP rotations staging validation: SC seed policy "
                    f"{name} differs from the state handed to the writer.")
        if got_policy["active_scissor"] != expected_policy["active_scissor"]:
            raise ValueError(
                "QP rotations staging validation: SC seed active scissor "
                "differs from the state handed to the writer.")


def read_qp_rotations_full_bz(h5_path: str, datasets=None) -> dict:
    """``qp_wfn_rotations.h5``'s k-indexed arrays, ON THE FULL BZ.

    THE unfolding option the wedge form owes its consumers, and the reason
    the wedge form is safe to write at all: anything that wants the array
    the old writer produced calls this and gets it, wedge-stored file or
    not.  A full-BZ file is read verbatim — the unfold is not attempted,
    because the tables are not there and the rows are not stars.

    Reuses ``kin_ion.read_star_map`` for the stamp contract rather than
    re-implementing it, so the version number, the table names and every
    refusal have ONE definition across ``kin_ion.h5``, ``sigma_mnk.h5`` and
    this file.
    """
    from .qp_wfn import (QP_ROT_K_DATASETS, broadcast_ibz_to_full_bz)
    names = tuple(datasets) if datasets is not None else QP_ROT_K_DATASETS
    star = read_star_map(h5_path, names[0])
    out = {}
    with open_h5_settled(h5_path, "r") as f:
        for name in names:
            if name not in f:
                continue
            arr = np.asarray(f[name][()])
            out[name] = (arr if star is None
                         else np.asarray(broadcast_ibz_to_full_bz(arr, *star)))
    return out


def read_kirr_to_kfull(rot_file, wfn_kpoints, rot_kpoints, *, artifact=None):
    """The wedge→full-BZ map, READ from the rotation file, never re-derived.

    ``qp_wfn_rotations.h5`` already carries ``kirr_to_kfull``, written
    straight from ``sym.kirr_fullids`` by both producers
    (``gw.gw_jax``/``gw_output.write_results`` and
    ``gw.sc_iteration``).  The symmetry service builds that table by
    EXACT periodic match and RAISES on a miss (``maps.py:1340-1359``),
    and its contract is ``unfolded_kpts[kirr_fullids] == wfn.kpoints``.

    WHAT THIS REPLACED.  This module used to rebuild the same table with
    a ``np.argmin`` over summed coordinate distances at ``tol=1e-6``
    (``find_kpoint_mapping``), taking the nearest full-BZ k to each
    reduced one with no uniqueness check — so two k within tolerance of
    one another resolved silently to whichever came first, and the
    rebuilt table then selected the QP rotation ``U_mnk[ik_full]`` and
    the QP energy for that reduced k.  Those energies reach
    ``eqp{0,1}.dat`` through ``gw.eqp_bgw``, which reads
    ``kirr_to_kfull`` from this very file — so the two disagreeing about
    a k meant the eqp columns and the rotated WFN disagreed too.  There
    is now one table, produced by the service, and this module reads it.

    The coordinates are CHECKED against it rather than searched: the map
    must reproduce ``wfn.kpoints`` from ``kpoints_crys``, which is the
    service's own contract restated at the point of use.
    """
    if artifact is None:
        artifact = read_qp_rotations_artifact(rot_file)
    kirr_to_kfull = np.asarray(artifact["kirr_to_kfull"], dtype=np.int32)

    nk_red = len(wfn_kpoints)
    if kirr_to_kfull.shape != (nk_red,):
        raise ValueError(
            f"kirr_to_kfull has shape {kirr_to_kfull.shape}, expected "
            f"({nk_red},) — the rotation file and {nk_red}-point WFN are "
            f"not the same calculation.")
    if kirr_to_kfull.max(initial=-1) >= len(rot_kpoints):
        raise ValueError(
            f"kirr_to_kfull reaches full-BZ row {int(kirr_to_kfull.max())} "
            f"but kpoints_crys has only {len(rot_kpoints)} rows.")

    # The service's contract, checked here: unfolded_kpts[kirr_fullids]
    # IS wfn.kpoints.  Comparison is modulo a lattice vector because the
    # two files may hold a k in different periodic images.
    d = np.asarray(rot_kpoints)[kirr_to_kfull] - np.asarray(wfn_kpoints)
    d -= np.rint(d)
    worst = float(np.max(np.abs(d))) if d.size else 0.0
    if worst > 1e-6:
        bad = int(np.argmax(np.max(np.abs(d), axis=1)))
        raise ValueError(
            f"kirr_to_kfull[{bad}] = {int(kirr_to_kfull[bad])} points at "
            f"{np.asarray(rot_kpoints)[kirr_to_kfull[bad]].tolist()} but "
            f"WFN reduced k-point {bad} is {np.asarray(wfn_kpoints)[bad].tolist()} "
            f"(worst |Δk| = {worst:.2e}).  The rotation file and the WFN "
            f"disagree about the k-set.")
    return kirr_to_kfull


def _read_eval_energies_ev(
	path: str, *, kirr_to_kfull: np.ndarray, band_start: int, band_stop: int,
) -> np.ndarray:
	"""The IBZ × sigma-window energies (eV) a QP artifact carries.

	Reads either of the two files a run writes its converged spectrum to,
	because both are legitimate answers to "what did Σ get evaluated at"
	and which one is on disk depends on the deck:

	``qp_wfn_rotations.h5`` — ``E_qp_nk_rydberg``, ALREADY on the sigma
	    window (its band axis is ``band_range``), so it is indexed by
	    ``kirr_to_kfull`` and not sliced in bands.  It is read through
	    ``file_io.qp_wfn.read_qp_rotations_full_bz`` because that array may
	    be stored on the file wedge; ``kirr_to_kfull`` is always a full-BZ
	    index, so the indexing below is unchanged either way.  A file with
	    no ``k_storage`` attr comes back verbatim.
	``WFN_qp.h5``           — ``mf_header/kpoints/el``, the WFN file's own
	    k-set (the IBZ) and ALL bands, so it is sliced in bands and not
	    in k.
	"""
	with open_h5_settled(path, "r") as f:
		has_rot = "E_qp_nk_rydberg" in f
	if has_rot:
		e = np.asarray(read_qp_rotations_full_bz(
			path, datasets=("E_qp_nk_rydberg",))["E_qp_nk_rydberg"],
			dtype=np.float64)
		return e[np.asarray(kirr_to_kfull, dtype=np.int64)] * RYD_TO_EV
	with open_h5_settled(path, "r") as f:
		if "mf_header/kpoints/el" in f:
			e = np.asarray(f["mf_header/kpoints/el"], dtype=np.float64)
			return e[0][:, int(band_start):int(band_stop)] * RYD_TO_EV
	raise ValueError(
		f"{os.path.basename(path)} carries neither 'E_qp_nk_rydberg' "
		f"(qp_wfn_rotations.h5) nor 'mf_header/kpoints/el' (WFN_qp.h5); it "
		f"cannot say what energies Sigma was evaluated at.")


class BispinorVqReader:
    """Open a bispinor V_q HDF5 written by :func:`compute_V_q_bispinor_g_flat_to_h5`.

    Provides a uniform interface over the 16 (μ_L, ν_L) blocks:

    * ``get_tile(μ_L, ν_L)``        — JAX array on the (None, 'x', 'y')
                                       sharding, materialised on demand.
                                       For zero-by-gauge tiles returns
                                       a zeros array sized appropriately.
                                       For Hermitian-redundant tiles
                                       reads the companion + applies
                                       ``conj(swapaxes(.., -1, -2))``.
    Caller manages the lifecycle (use as a context manager).
    """

    def __init__(self, filename: Path | str, mesh_xy: Mesh, *, mu_bases=None,
                 family_plans=None):
        from gw.v_q_bispinor import (
            UNIQUE_TILES,
            V_QMUNU_DATA_READY_DATASET,
            V_QMUNU_FORMAT,
            V_QMUNU_INVENTORY_DATASET,
            _expected_unique_tile_inventory,
            _validate_unique_tile_datasets,
            tile_dataset_name,
        )
        from file_io.slab_io import SlabIO
        from gw.v_q_bispinor import ResidentBispinorV
        import h5py
        self._mesh = mesh_xy
        self._mu_bases = mu_bases
        self.q_tables = {}
        self.q_headers = {}
        self._resident = filename if isinstance(filename, ResidentBispinorV) else None
        self._io = None
        if self._resident is not None:
            self._from_resident(self._resident, family_plans)
            return
        self._filename = Path(filename)

        # Small metadata scalars & q-IBZ symmetry tables: rank 0 validates and
        # broadcasts once before opening collective SlabIO (no P-way MDS storm).
        def _read_bispinor_meta():
            with open_h5_settled(self._filename, "r") as f:
                def _read_scalar(name):
                    if name not in f:
                        raise ValueError(
                            f"{self._filename}: required bispinor-V metadata "
                            f"dataset '{name}' is absent.")
                    d = f[name]
                    if d.shape != () and name != "kgrid":
                        raise ValueError(
                            f"{self._filename}: metadata dataset '{name}' "
                            f"must be scalar, got shape {d.shape}.")
                    return d[()] if d.shape == () else d[:]
                fmt = _read_scalar("v_qmunu_format")
                if isinstance(fmt, bytes):
                    fmt = fmt.decode("utf-8")
                if str(fmt) != V_QMUNU_FORMAT:
                    raise ValueError(
                        f"{self._filename}: v_qmunu_format='{fmt}', "
                        f"expected '{V_QMUNU_FORMAT}'.  Wrong file or stale "
                        f"format from a different LORRAX revision."
                    )
                kg = tuple(int(x) for x in _read_scalar("kgrid"))
                nc = int(_read_scalar("n_rmu_C"))
                nt = int(_read_scalar("n_rmu_T"))
                nqt = int(_read_scalar("n_q_total"))
                ready_dataset = f.get(V_QMUNU_DATA_READY_DATASET)
                if (ready_dataset is None or ready_dataset.shape != ()
                        or np.dtype(ready_dataset.dtype) != np.dtype(np.bool_)
                        or not bool(ready_dataset[()])):
                    raise ValueError(
                        f"{self._filename}: bispinor-V data_ready receipt is "
                        "absent, malformed, or false; the tile file is not "
                        "certified complete.")
                raw_inventory = _read_scalar(V_QMUNU_INVENTORY_DATASET)
                if isinstance(raw_inventory, bytes):
                    raw_inventory = raw_inventory.decode("utf-8")
                try:
                    inventory = json.loads(str(raw_inventory))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{self._filename}: malformed bispinor-V unique-tile "
                        "inventory.") from exc
                expected_inventory = _expected_unique_tile_inventory(
                    n_q_total=nqt, n_rmu_C=nc, n_rmu_T=nt)
                if inventory != expected_inventory:
                    raise ValueError(
                        f"{self._filename}: published bispinor-V unique-tile "
                        "inventory does not match the canonical inventory "
                        "derived from the file's logical geometry.")
                _validate_unique_tile_datasets(
                    f, filename=self._filename,
                    n_q_total=nqt, n_rmu_C=nc, n_rmu_T=nt)
                from symmetry_maps import read_tensor, read_tables, QIRR_VERSION_ATTR
                qt_local, qh_local = {}, {}
                for pair in UNIQUE_TILES:
                    name = tile_dataset_name(*pair)
                    try:
                        if QIRR_VERSION_ATTR not in f[name].attrs:
                            raise ValueError("Missing q-IBZ format stamp.")
                        _, header = read_tensor(f, name, metadata_only=True)
                        tables = read_tables(f, name)
                        family = int(pair[0] != 0)
                        if (family in qt_local and
                                (qt_local[family].digest() != tables.digest()
                                 or qh_local[family].centroid_hash != header.centroid_hash)):
                            raise ValueError("V tiles disagree on their family symmetry tables.")
                        qt_local[family] = tables
                        qh_local[family] = header
                    except (KeyError, ValueError) as exc:
                        raise ValueError(
                            f"{self._filename}: unstamped or torn V tiles; "
                            "legacy full-q files require rerun with restart=false.") from exc
                    if (tables.n_q_ibz != nqt or
                            tables.n_q_full != int(np.prod(kg))):
                        raise ValueError("Bispinor V q-IBZ tables disagree with its geometry.")
                return (
                    kg, nc, nt, nqt,
                    {k: _pack_qirr_tables(v) for k, v in qt_local.items()},
                    {k: _pack_qirr_header(v) for k, v in qh_local.items()},
                )

        (self.kgrid, self.n_rmu_C, self.n_rmu_T, self.n_q_total,
         packed_qt, packed_qh) = rank0_read_payload(
            str(self._filename), stage="restart.bispinor_vq/meta",
            read=_read_bispinor_meta, mesh=mesh_xy)
        self.q_tables = {int(k): _unpack_qirr_tables(v) for k, v in packed_qt.items()}
        self.q_headers = {int(k): _unpack_qirr_header(v) for k, v in packed_qh.items()}

        self._authenticate(family_plans)
        self._io = SlabIO(self._filename, mode="r", mesh=mesh_xy)
        self._io.__enter__()

    def _from_resident(self, resident, family_plans):
        """The V a ``write_restart_tensors = false`` run holds in process
        (:class:`gw.v_q_bispinor.ResidentBispinorV`): its producer checked the
        geometry, tiles and tables the file validation checks here."""
        self._filename = Path(resident.label)
        self.kgrid = resident.kgrid
        self.n_rmu_C, self.n_rmu_T = resident.n_rmu_C, resident.n_rmu_T
        self.n_q_total = resident.n_q_total
        self.q_tables, self.q_headers = dict(resident.q_tables), dict(resident.q_headers)
        self._authenticate(family_plans)

    def _authenticate(self, family_plans):
        """Bind the V tables to the run's centroid bases and q plans."""
        mu_bases = self._mu_bases
        if family_plans is not None:
            from symmetry_maps import (bgw_integer_q_to_fractional,
                                       verify_centroid_orbit_closure)
            from gw.qgrid_symmetry import qgrid_trs_policy_for
            if mu_bases is None:
                raise ValueError("V family authentication requires the run centroid bases.")
            for family, plan in enumerate(family_plans):
                if plan is None:
                    continue
                basis, sym = mu_bases[family], plan.sym
                policy = qgrid_trs_policy_for(sym=sym, irr_idx_q=sym.irr_idx_q,
                    sym_idx_q=sym.sym_idx_q, kgrid=self.kgrid,
                    n_sym_spatial=plan.n_sym_spatial, context="photon V reader")
                from file_io.centroids import rows_to_frac
                closure = verify_centroid_orbit_closure(
                    rows_to_frac(basis.canonical_indices, basis.lattice),
                    plan.spatial_ops, tnp=plan.translations)
                if self.q_headers[family].centroid_hash != closure.centroid_hash:
                    raise ValueError("Photon V centroid set differs from the run; rerun restart=false.")
                table = self.q_tables[family]
                perm, wraps = basis.pack_tables(table.sym_perm, table.L_table)
                qfrac = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, self.kgrid)
                if not (np.array_equal(table.q_irr_frac, qfrac)
                        and np.array_equal(table.irr_idx_q, sym.irr_idx_q)
                        and np.array_equal(table.sym_idx_q, policy.unfold_sym_idx)
                        and np.array_equal(perm, plan.sym_perm)
                        and np.array_equal(wraps, plan.L_table)):
                    raise ValueError("Photon V tables differ from the authenticated run; rerun restart=false.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._io is not None:
            self._io.__exit__(*exc)

    def _zero_tile(self, mu_L: int, nu_L: int) -> jax.Array:
        n_L = self.n_rmu_C if mu_L == 0 else self.n_rmu_T
        n_R = self.n_rmu_C if nu_L == 0 else self.n_rmu_T
        sharding = NamedSharding(self._mesh, P(None, 'x', 'y'))
        n_L_p, n_R_p = self._padded_shape_LR(n_L, n_R)
        return jax.lax.with_sharding_constraint(
            jnp.zeros((self.n_q_total, n_L_p, n_R_p), dtype=jnp.complex128),
            sharding,
        )

    def _tile_shape(self, mu_L: int, nu_L: int) -> tuple[int, int, int]:
        n_L = self.n_rmu_C if mu_L == 0 else self.n_rmu_T
        n_R = self.n_rmu_C if nu_L == 0 else self.n_rmu_T
        return (self.n_q_total, n_L, n_R)

    def _padded_shape_LR(self, n_L: int, n_R: int) -> tuple[int, int]:
        """Round n_L, n_R up to the total mesh-product (``gx*gy``).  This
        mirrors the write-side μ padding in
        ``gw.v_q_g_flat._compute_V_q_g_flat_one_tile`` (its ``_pad``
        helper, which also pads to ``p_x*p_y``) and matches the
        ψ-side μ extent built by ``load_centroids_band_chunked`` — so a
        single pad here makes Σ^B's V tile broadcast against ψ with no
        further padding step in sigma_x_bispinor.

        Padding to ``gx*gy`` (rather than per-axis ``gx``/``gy``) is also
        what makes sharded reads with spec P(None,'x','y') divide
        cleanly under any 2D mesh factorisation.

        Routed through ``runtime.padding.padded_mu_axis``, the one μ
        round-up the ψ-side / write-side extents use."""
        from runtime.padding import padded_mu_axis
        return (padded_mu_axis(int(n_L), self._mesh).carrier,
                padded_mu_axis(int(n_R), self._mesh).carrier)

    def get_tile(self, mu_L: int, nu_L: int) -> jax.Array:
        """Read one q-IBZ tile and pack its two centroid families at the file boundary."""
        from gw.v_q_bispinor import (HERMITIAN_PAIRS, ZERO_TILES, tile_dataset_name)
        if not (0 <= mu_L <= 3 and 0 <= nu_L <= 3):
            raise ValueError(f"Lorentz indices must be in 0..3; got {(mu_L, nu_L)}.")
        if (mu_L, nu_L) in ZERO_TILES:
            tile = self._zero_tile(mu_L, nu_L)
        else:
            transpose = (mu_L, nu_L) in HERMITIAN_PAIRS
            source = HERMITIAN_PAIRS.get((mu_L, nu_L), (mu_L, nu_L))
            n_L, n_R = self._tile_shape(*source)[1:]
            n_L_p, n_R_p = self._padded_shape_LR(n_L, n_R)
            spec = P(None, 'y', 'x') if transpose else P(None, 'x', 'y')
            if self._resident is not None:
                tile = self._resident.tile(tile_dataset_name(*source), self._mesh, spec)
                if tuple(tile.shape) != (self.n_q_total, n_L_p, n_R_p):
                    raise ValueError(f"resident V tile {tile.shape} is not the reader's carrier "
                                     f"{(self.n_q_total, n_L_p, n_R_p)} (another process mesh?)")
            else:
                tile = self._io.read_slab(
                    tile_dataset_name(*source),
                    shape=(self.n_q_total, n_L_p, n_R_p), mesh=self._mesh,
                    partition_spec=spec, dtype=jnp.complex128)
            if transpose:
                tile = jnp.conj(jnp.swapaxes(tile, -1, -2))
        if self._mu_bases is not None:
            left = self._mu_bases[int(mu_L != 0)]
            right = self._mu_bases[int(nu_L != 0)]
            if left is right:
                return left.pack_operator(tile)
            tile = left.pack_axis(tile, -2)
            tile = right.pack_axis(tile, -1)
        return tile

    @property
    def filename(self) -> Path:
        return self._filename


def read_photon_charge(filename, mesh_xy, *, retain_wedge=False):
    """Return the full-q charge block of an authenticated photon artifact."""
    with BispinorVqReader(filename, mesh_xy) as reader:
        tile = reader.get_tile(0, 0)
        return _unfold_wedge(tile, reader.q_tables[0], tile.shape[-1], mesh_xy,
                             retain_wedge=retain_wedge)


def read_photon_gamma(directory, mesh_xy, bases):
    """Return canonical Gamma one-leg factors, each sharded on μ_X."""
    from .slab_io import SlabIO
    path = os.path.join(directory, "v_q_bispinor.h5")
    names = tuple(f"photon_g0_vectors_{channel}" for channel in range(len(bases)))

    def _validate_photon():
        with open_h5_settled(path, "r") as f:
            if any(name not in f or f[name].shape != (1, basis.n_logical)
                   for name, basis in zip(names, bases)):
                raise ValueError(_REGENERATE)

    rank0_read_payload(
        path, stage="restart.read_photon_gamma/meta",
        read=_validate_photon, mesh=mesh_xy)
    with SlabIO(path, mode="r", mesh=mesh_xy) as io:
        return tuple(io.read_slab(name, shape=(1,basis.n_canonical),
            partition_spec=P(None,"x"), dtype=jnp.complex128)
            for name,basis in zip(names,bases))


def read_bispinor_v_receipt(path):
    """The generation receipt a bispinor V file carries (JSON str), or None."""
    from gw.v_q_bispinor import V_QMUNU_RECEIPT_DATASET
    with open_h5_settled(path, "r") as f:
        if V_QMUNU_RECEIPT_DATASET not in f:
            return None
        raw = f[V_QMUNU_RECEIPT_DATASET][()]
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def require_bispinor_v_pairing(tensors_filename, v_path, running_policy):
    """Refuse a v_q_bispinor.h5 that is not the one this restart was written with.

    The restart tensor copies the V file's generation receipt when both are
    written (``write_restart_state_to_h5(bispinor_v_receipt=)``).  A restart
    reuses both verbatim, so a same-shape V from another run (stale TT
    tiles), an unstamped pair, or a receipt whose Coulomb policy or TT head
    flag differs from the running deck is refused by name.
    """
    from .tagged_arrays import BISPINOR_V_RECEIPT_DATASET
    v_receipt = read_bispinor_v_receipt(v_path)
    with open_h5_settled(tensors_filename, "r") as f:
        raw = (np.asarray(f[BISPINOR_V_RECEIPT_DATASET]).tolist()
               if BISPINOR_V_RECEIPT_DATASET in f else None)
    t_receipt = (None if raw is None else
                 (raw[0].decode("utf-8") if isinstance(raw[0], bytes)
                  else str(raw[0])))
    fix = ("  Rerun with restart = false to regenerate both, or restore the "
           "v_q_bispinor.h5 written with this restart tensor.")
    if v_receipt is None or t_receipt is None:
        raise ValueError(
            f"GATE bispinor_v_pairing: {v_path if v_receipt is None else tensors_filename} "
            "carries no bispinor-V generation receipt, so this restart cannot "
            "show that the four-current V tiles belong to its tensors." + fix)
    if v_receipt != t_receipt:
        raise ValueError(
            f"GATE bispinor_v_pairing: {v_path} (receipt {v_receipt}) was not "
            f"written with {tensors_filename} (receipt {t_receipt}); a stale "
            "same-shape V would pair another run's tiles with these tensors." + fix)
    stored = json.loads(v_receipt)
    diffs = [f"{key}: file={stored.get(key)!r} run={value!r}"
             for key, value in sorted(running_policy.items())
             if stored.get(key) != value]
    if diffs:
        raise ValueError(
            f"GATE bispinor_v_pairing: {v_path} was built under another "
            f"Coulomb policy than this deck: {'; '.join(diffs)}." + fix)


def read_eqp_assembly_receipt(filepath):
	"""Read and validate a v5 charge-only or v6 component-aware receipt.

	No canonical/candidate dataset means a legacy artifact.  A candidate or
	unknown/partial canonical schema refuses rather than falling back to raw.
	v6 additionally authenticates aggregate ``Hdir`` against persisted scalar
	``V_H`` and transverse ``H_T``; v5 refuses those companions entirely.
	"""
	from file_io.sigma_output import (
		EQP_ASSEMBLY_BAND_START_ATTR,
		EQP_ASSEMBLY_BAND_STOP_ATTR,
		EQP_ASSEMBLY_CANDIDATE_DATASET,
		EQP_ASSEMBLY_COMPONENT_SCHEMA_VERSION,
		EQP_ASSEMBLY_C_BASIS_ATTR,
		EQP_ASSEMBLY_C_OMEGA_CANDIDATE_DATASET,
		EQP_ASSEMBLY_C_OMEGA_DATASET,
		EQP_ASSEMBLY_C_ONSHELL_CANDIDATE_DATASET,
		EQP_ASSEMBLY_C_ONSHELL_DATASET,
		EQP_ASSEMBLY_DATASET,
		EQP_ASSEMBLY_DEGENERACY_POLICIES,
		EQP_ASSEMBLY_DEGENERACY_POLICY_ATTR,
		EQP_ASSEMBLY_DEGENERACY_TOL_ATTR,
		EQP_ASSEMBLY_DFT_BAND_BASIS,
		EQP_ASSEMBLY_EXPECTED_DATASET,
		EQP_ASSEMBLY_FILE_ROWS_ATTR,
		EQP_ASSEMBLY_HARTREE_COMPONENTS_CANDIDATE_DATASET,
		EQP_ASSEMBLY_HARTREE_COMPONENTS_DATASET,
		EQP_ASSEMBLY_HARTREE_STATE_ATTR,
		EQP_ASSEMBLY_HARTREE_STATE_LIVE_GSPACE,
		EQP_ASSEMBLY_HX_BASIS_ATTR,
		EQP_ASSEMBLY_K_STORAGE_ATTR,
		EQP_ASSEMBLY_K_STORAGE_WEDGE,
		EQP_ASSEMBLY_SCHEMA_VERSION,
		EQP_ASSEMBLY_SCHEMA_VERSION_ATTR,
		EQP_ASSEMBLY_STATE_ATTR,
		EQP_ASSEMBLY_STATE_READY,
		OMEGA_DATASET,
		SIGMA_DIRECT_COMPONENT_DATASETS,
		SIGMA_EVAL_DATASET,
		SIGMA_OPERATOR_STATE_ATTR,
		SIGMA_OPERATOR_STATE_VERSION_ATTR,
		STACK_H5PY,
		_assert_direct_field_sum,
		_raw_operator_stamp_errors,
		_validate_raw_direct_component_contract,
		open_scope,
	)
	abs_path = os.path.abspath(filepath)

	def _text(value):
		return value.decode("utf-8") if isinstance(value, bytes) else str(value)

	with open_scope(
			abs_path, STACK_H5PY, "r",
			where="read_eqp_assembly_receipt"), \
			open_h5_settled(abs_path, "r") as h5:
		expected = (h5[EQP_ASSEMBLY_EXPECTED_DATASET][()]
			if EQP_ASSEMBLY_EXPECTED_DATASET in h5 else None)
		canonical_present = EQP_ASSEMBLY_DATASET in h5
		on_shell = EQP_ASSEMBLY_C_ONSHELL_DATASET in h5
		curve_name = (EQP_ASSEMBLY_C_ONSHELL_DATASET if on_shell
		              else EQP_ASSEMBLY_C_OMEGA_DATASET)
		if on_shell and EQP_ASSEMBLY_C_OMEGA_DATASET in h5:
			raise ValueError(
				f"{os.path.basename(abs_path)} carries both a C(omega) curve and an "
				"on-shell EQP operand; refusing an ambiguous receipt.")
		curve_present = curve_name in h5
		components_present = EQP_ASSEMBLY_HARTREE_COMPONENTS_DATASET in h5
		raw_component_present = any(
			name in h5 for name in SIGMA_DIRECT_COMPONENT_DATASETS)
		candidate_names = [name for name in (
			EQP_ASSEMBLY_CANDIDATE_DATASET,
			EQP_ASSEMBLY_C_OMEGA_CANDIDATE_DATASET,
			EQP_ASSEMBLY_C_ONSHELL_CANDIDATE_DATASET,
			EQP_ASSEMBLY_HARTREE_COMPONENTS_CANDIDATE_DATASET) if name in h5]
		new_schema = bool(
			expected is not None or canonical_present or curve_present
			or components_present or raw_component_present or candidate_names)
		present, bad = _raw_operator_stamp_errors(h5)
		if new_schema:
			# Every read that claims any new-schema state validates EVERY raw
			# operator cube first.  A complete receipt never blesses a missing,
			# unknown, or partially stamped operator payload.
			if not present or bad:
				raise ValueError(
					f"{os.path.basename(abs_path)} has a new EQP schema but "
					f"partial/unknown raw operator state on {bad or 'no cubes'}.")
		else:
			# New creating writers stamp every raw operator cube.  That state
			# makes the receipt mandatory, so a crash between cube close and the
			# output append refuses instead of masquerading as a legacy file.
			tagged = [name for name in present if (
				SIGMA_OPERATOR_STATE_ATTR in h5[name].attrs
				or SIGMA_OPERATOR_STATE_VERSION_ATTR in h5[name].attrs)]
			if tagged:
				if bad:
					raise ValueError(
						f"{os.path.basename(abs_path)} has partial/unknown raw "
						f"operator-state stamps on {bad}.")
				raise ValueError(
					f"{os.path.basename(abs_path)} is a new raw-operator artifact "
					f"but {EQP_ASSEMBLY_DATASET} is missing; the run stopped "
					"before its live EQP assembly receipt closed.")
			return None
		try:
			expected_version = int(expected)
		except (TypeError, ValueError):
			expected_version = -1
		valid_versions = (
			EQP_ASSEMBLY_SCHEMA_VERSION,
			EQP_ASSEMBLY_COMPONENT_SCHEMA_VERSION,
		)
		if expected is None or expected_version not in valid_versions:
			raise ValueError(
				f"{os.path.basename(abs_path)} has unknown/partial EQP receipt "
				f"expectation {expected!r}; expected "
				f"{valid_versions[0]} or {valid_versions[1]}.")
		component_aware = (
			expected_version == EQP_ASSEMBLY_COMPONENT_SCHEMA_VERSION)
		raw_components = _validate_raw_direct_component_contract(
			h5, required=component_aware)
		if raw_components != component_aware:
			raise ValueError(
				f"schema-v{expected_version} receipt/raw component mismatch: "
				f"raw component-aware={raw_components}.")
		if candidate_names:
			raise ValueError(
				f"{os.path.basename(abs_path)} has an interrupted "
				f"candidate write {candidate_names}; refusing a stale or "
				"partial EQP reconstruction.")
		if (not canonical_present or not curve_present
				or components_present != component_aware):
			missing = [name for name, there in (
				(EQP_ASSEMBLY_DATASET, canonical_present),
				(curve_name, curve_present),
				(EQP_ASSEMBLY_HARTREE_COMPONENTS_DATASET,
				 components_present or not component_aware)) if not there]
			extra = ([] if component_aware or not components_present else
				[EQP_ASSEMBLY_HARTREE_COMPONENTS_DATASET])
			raise ValueError(
				f"{os.path.basename(abs_path)} expects an EQP assembly receipt "
				f"but missing={missing}, unexpected={extra}.")
		ds = h5[EQP_ASSEMBLY_DATASET]
		if not isinstance(ds, h5py.Dataset):
			raise ValueError(f"{EQP_ASSEMBLY_DATASET} is not an HDF5 dataset.")
		required_attrs = (
			EQP_ASSEMBLY_SCHEMA_VERSION_ATTR,
			EQP_ASSEMBLY_STATE_ATTR,
			EQP_ASSEMBLY_HX_BASIS_ATTR,
			EQP_ASSEMBLY_C_BASIS_ATTR,
			EQP_ASSEMBLY_K_STORAGE_ATTR,
			EQP_ASSEMBLY_FILE_ROWS_ATTR,
			EQP_ASSEMBLY_HARTREE_STATE_ATTR,
			EQP_ASSEMBLY_BAND_START_ATTR,
			EQP_ASSEMBLY_BAND_STOP_ATTR,
			EQP_ASSEMBLY_DEGENERACY_POLICY_ATTR,
			EQP_ASSEMBLY_DEGENERACY_TOL_ATTR,
		)
		missing_attrs = [name for name in required_attrs if name not in ds.attrs]
		if missing_attrs:
			raise ValueError(
				f"partial {EQP_ASSEMBLY_DATASET}: missing attrs {missing_attrs}.")
		version = int(ds.attrs[EQP_ASSEMBLY_SCHEMA_VERSION_ATTR])
		state = _text(ds.attrs[EQP_ASSEMBLY_STATE_ATTR])
		hx_basis = _text(ds.attrs[EQP_ASSEMBLY_HX_BASIS_ATTR])
		c_basis = _text(ds.attrs[EQP_ASSEMBLY_C_BASIS_ATTR])
		k_storage = _text(ds.attrs[EQP_ASSEMBLY_K_STORAGE_ATTR])
		hartree_state = _text(ds.attrs[EQP_ASSEMBLY_HARTREE_STATE_ATTR])
		policy = _text(ds.attrs[EQP_ASSEMBLY_DEGENERACY_POLICY_ATTR])
		if version != expected_version:
			raise ValueError(
				f"{EQP_ASSEMBLY_DATASET} schema {version} disagrees with "
				f"expected marker {expected_version}.")
		if (state != EQP_ASSEMBLY_STATE_READY
				or hx_basis != EQP_ASSEMBLY_DFT_BAND_BASIS
				or c_basis != EQP_ASSEMBLY_DFT_BAND_BASIS
				or k_storage != EQP_ASSEMBLY_K_STORAGE_WEDGE
				or hartree_state != EQP_ASSEMBLY_HARTREE_STATE_LIVE_GSPACE
				or policy not in EQP_ASSEMBLY_DEGENERACY_POLICIES):
			raise ValueError(
				f"unsupported {EQP_ASSEMBLY_DATASET} semantics: state={state!r}, "
				f"H/X basis={hx_basis!r}, C basis={c_basis!r}, "
				f"k_storage={k_storage!r}, "
				f"hartree_state={hartree_state!r}, policy={policy!r}.")
		values = np.asarray(ds[()], dtype=np.complex128)
		c_omega = np.asarray(h5[curve_name][()], dtype=np.complex128)
		h_components = (np.asarray(
			h5[EQP_ASSEMBLY_HARTREE_COMPONENTS_DATASET][()],
			dtype=np.complex128) if component_aware else None)
		file_rows = np.asarray(
			ds.attrs[EQP_ASSEMBLY_FILE_ROWS_ATTR], dtype=np.int64)
		b0 = int(ds.attrs[EQP_ASSEMBLY_BAND_START_ATTR])
		b1 = int(ds.attrs[EQP_ASSEMBLY_BAND_STOP_ATTR])
		if (b0 < 0 or b1 <= b0 or values.ndim != 3 or values.shape[0] != 3
				or values.shape[2] != b1 - b0):
			raise ValueError(
				f"malformed {EQP_ASSEMBLY_DATASET} shape {values.shape} "
				f"for band window [{b0},{b1}).")
		if not np.all(np.isfinite(values)):
			raise ValueError(f"{EQP_ASSEMBLY_DATASET} contains non-finite values.")
		if np.any(np.imag(values[:2]) != 0.0):
			raise ValueError(
				f"{EQP_ASSEMBLY_DATASET} H/X rows must be exactly real.")
		if component_aware:
			if (h_components.shape != (2,) + values.shape[1:]
					or not np.all(np.isfinite(h_components))):
				raise ValueError(
					f"malformed {EQP_ASSEMBLY_HARTREE_COMPONENTS_DATASET} "
					f"shape {h_components.shape}; expected "
					f"{(2,) + values.shape[1:]}, or non-finite values.")
			if np.any(np.imag(h_components) != 0.0):
				raise ValueError(
					f"{EQP_ASSEMBLY_HARTREE_COMPONENTS_DATASET} must be "
					"exactly real.")
			_assert_direct_field_sum(
				np.real(values[0]), np.real(h_components[0]),
				np.real(h_components[1]), where="persisted EQP receipt")
		if (c_omega.ndim != 3 or c_omega.shape[1:] != values.shape[1:]
				or (on_shell and c_omega.shape[0] != 4)
				or not np.all(np.isfinite(c_omega))):
			raise ValueError(
				f"malformed {curve_name} shape "
				f"{c_omega.shape} for H/X/C {values.shape}, or non-finite values.")
		omega_rel_ev, omega_reference_ev, omega_reference_provenance = (
			_omega_metadata_from_open_h5(h5))
		if on_shell:
			pass
		elif omega_rel_ev is None or omega_rel_ev.shape != (c_omega.shape[0],):
			raise ValueError(
				f"{EQP_ASSEMBLY_C_OMEGA_DATASET} has {c_omega.shape[0]} omega "
				f"rows but {OMEGA_DATASET!r} is absent or has shape "
				f"{None if omega_rel_ev is None else omega_rel_ev.shape}.")
		if (file_rows.ndim != 1 or file_rows.shape[0] != values.shape[1]
				or (file_rows.size and np.min(file_rows) < 0)
				or np.unique(file_rows).size != file_rows.size):
			raise ValueError(
				f"malformed {EQP_ASSEMBLY_FILE_ROWS_ATTR} {file_rows.tolist()} "
				f"for {values.shape[1]} file-wedge rows.")
		tol_ry = float(ds.attrs[EQP_ASSEMBLY_DEGENERACY_TOL_ATTR])
		if not np.isfinite(tol_ry) or tol_ry < 0.0:
			raise ValueError(
				f"malformed {EQP_ASSEMBLY_DEGENERACY_TOL_ATTR}={tol_ry!r}.")
		eval_rel_ev, eval_provenance, eval_coverage = (
			_eval_metadata_from_open_h5(h5))
		if eval_rel_ev is not None:
			# The stamp follows the raw cube's k storage. Read only the exact
			# physical points used by the assembly, in WFN file order.
			from file_io.sigma_output import k_irr_rows_for
			star = read_star_map(abs_path, SIGMA_EVAL_DATASET)
			compact = (np.arange(eval_rel_ev.shape[0], dtype=np.int64)
			           if star is None else star[0])
			rows = k_irr_rows_for(file_rows, compact, what=SIGMA_EVAL_DATASET)
			eval_rel_ev = eval_rel_ev[rows]
			if eval_rel_ev.shape != values.shape[1:]:
				raise ValueError(
					f"{SIGMA_EVAL_DATASET} has shape {eval_rel_ev.shape} on the "
					f"receipt rows; expected {values.shape[1:]}.")
		return {
			"hartree_diag_ev": np.real(values[0]),
			"hartree_scalar_diag_ev": (
				None if h_components is None else np.real(h_components[0])),
			"hartree_transverse_diag_ev": (
				None if h_components is None else np.real(h_components[1])),
			"sigma_x_diag_ev": np.real(values[1]),
			"sigma_c_at_dft_diag_ev": values[2],
			"sigma_c_omega_diag_ev": None if on_shell else c_omega,
			# On shell: C(E_DFT), C(E_eval), dC/domega, coverage (rows).
			"sigma_c_on_shell": c_omega if on_shell else None,
			"omega_rel_ev": omega_rel_ev,
			"omega_reference_ev": omega_reference_ev,
			"omega_reference_provenance": omega_reference_provenance,
			"eval_energies_rel_ev": eval_rel_ev,
			"eval_energies_provenance": eval_provenance,
			"eval_coverage": eval_coverage,
			"band_start": b0,
			"band_stop": b1,
			"file_wedge_full_bz_rows": file_rows,
			"degeneracy_policy": policy,
			"degeneracy_tol_ry": tol_ry,
			"hartree_exchange_basis": hx_basis,
			"correlation_basis": c_basis,
			"schema_version": expected_version,
		}


def read_eval_energies(filepath):
	"""``(eval_rel_ev, provenance, coverage)`` off a ``sigma_mnk.h5``.

	``(None, None, None)`` means the file predates the stamp — NOT that the
	cube was evaluated at E_DFT.  A consumer must treat the two differently:
	the second is a fact it can act on, the first is an absence, and
	collapsing them is exactly how ``make_eqp_bgw`` came to linearize a
	self-consistent cube at E_DFT without saying so.

	``coverage`` is ``{"n_uncovered", "fraction_uncovered", "policy"}`` when
	the writer stamped it, else ``None``.

	The array comes back on the file's OWN k rows (the star wedge when the
	file carries one), like every other dataset here; the caller remaps
	through the same ``k_irr_rows_for`` it uses for the cubes.
	"""
	from file_io.sigma_output import (
		STACK_H5PY,
		open_scope,
	)
	abs_path = os.path.abspath(filepath)
	with open_scope(
			abs_path, STACK_H5PY, "r", where="read_eval_energies"), \
			open_h5_settled(abs_path, "r") as h5:
		return _eval_metadata_from_open_h5(h5)


def _find_restart_file(input_file: str) -> str:
    """Locate the unique canonical ISDF restart beside the input deck.

    Centroid counts name different ISDF bases. Neither filename ordering nor
    modification time identifies the basis used for the run's Σ/eqp inputs;
    choosing one can silently change the exciton spectrum.
    """
    input_dir = os.path.dirname(os.path.abspath(input_file))
    candidates = []
    candidates.extend(sorted(glob.glob(os.path.join(input_dir, "tmp", "isdf_tensors_*.h5"))))
    candidates.extend(sorted(glob.glob(os.path.join(input_dir, "isdf_tensors_*.h5"))))
    candidates = [p for p in candidates if os.path.exists(p)]
    if not candidates:
        raise FileNotFoundError(f"Could not find canonical restart file isdf_tensors_*.h5 in {input_dir}")
    if len(candidates) > 1:
        raise ValueError(
            f"GATE bse_restart_ambiguous: input_file={input_file!r}; "
            f"got: {len(candidates)} canonical restart bundles: "
            f"{sorted(candidates)}. "
            f"want: exactly one canonical bundle in the run directory "
            f"(including tmp/). why: these bundles can hold different ISDF "
            f"bases; choosing by mtime can silently change the exciton spectrum. "
            f"fix: leave exactly one canonical bundle in {input_dir}, matching "
            f"this run's Σ/eqp inputs; move the other isdf_tensors_*.h5 "
            f"bundles out of the run directory and its tmp/ subdirectory.")
    return candidates[0]


class _ZetaGTiles:
    """The lazy ``(nq, n_mu, ngkmax)`` ζ(G) stack, read through ONE owner.

    ``zeta_q_G`` is 47.8 GB at the converged MoS2 reference and every
    consumer slices it on q, so it is never materialised: this object is
    a HANDLE, not an array.  It replaces the raw ``h5py`` dataset the
    module used to stash in ``zx["ZG"]`` and keeps that dataset's
    indexing surface (``.shape``, ``[q]``, ``[q0:q1]`` → host numpy) so
    no consumer had to change, plus ONE new call that the h5py dataset
    could not express:

    * :meth:`read_q_slab` — the DISTRIBUTED plan.  ``ZetaLoader.load``
      → ``SlabIO.read_slab`` hyperslabs **only this rank's shard** of the
      q-chunk straight into the target sharding.  The call it replaces
      (``device_put_process_local(ds[sl], qb3)``) read the WHOLE chunk
      into host numpy on EVERY rank and then threw away all but its own
      shard: at nq=144 / n_μ=2412 / ngkmax=8603 a 48-q chunk is 15.9 GB,
      per rank.
    * ``__getitem__`` — the LOCAL plan, unchanged in what it returns:
      ``ZetaLoader.read_zeta_G_local(key)`` is the same h5py hyperslab,
      the same host numpy, the same bytes. Header-only loaders retain this
      explicit diagnostic surface; their distributed reads refuse.

    The layout CONTRACT is read once, from the loader
    (``gvec_components``/``ngk``/``ngkmax``, the sentinel Miller pad,
    ``zeta_q_G[q, :, ngk[q]:] == 0``); this module no longer re-derives
    any of it from raw datasets.  BOTH HANDLES BELONG TO THE LOADER now —
    the collective SlabIO one and the local plan's serial h5py one — and
    :meth:`close` ends them by closing it, instead of this object holding
    a second ``h5py.File`` of its own and the convention that nobody
    drops ``zx`` keeping the rest alive.

    WHY ``__getitem__`` IS NOT A SlabIO READ, AND WHERE THAT NOW LIVES.
    A SlabIO read is COLLECTIVE over the mesh and returns a ``jax.Array``
    whose requested shape must be mesh-divisible under its
    ``partition_spec``: a single-q ``(1, n_mu, ngkmax)`` read cannot be
    q-sharded at all, a replicated one materialises the same bytes on
    every rank plus a device round-trip, and putting a collective behind
    ``ds[q]`` would turn any future rank-0-only diagnostic into a hang
    instead of an error.  That argument is no longer this module's to
    make: it is the documented contract of
    :meth:`zeta_loader.ZetaLoader.read_zeta_G_local` — *local by design,
    per-rank independent, do not make this collective* — because the plan
    it describes moved INTO that method, where the one owner of the file can
    hold it to that promise.  What stays here is the consequence: every
    ``__getitem__`` caller in this module is a replicated host diagnostic
    (``recon``, ``run_gates``, ``run_nulls``); those are the mirrors
    ledger row 64 is about, and replacing them with on-device reductions
    is a diagnostics rewrite, not a transport change.
    """

    def __init__(self, loader: ZetaLoader, *, path: str, mu_carrier=None):
        self._loader = loader
        self._mu_disk = int(loader.n_rmu_disk)
        # ``mu_carrier``: the μ axis zero-padded to the payload's centroid carrier.
        self._mu = self._mu_disk if mu_carrier is None else int(mu_carrier)
        if self._mu < int(loader.n_rmu):
            raise ValueError(f"zeta_q_G: centroid carrier {self._mu} below the logical {int(loader.n_rmu)}")
        if loader.zeta_layout != 'G_flat':
            raise ValueError(
                f"vq_interp needs a G-flat ζ ('zeta_q_G'); {path} has "
                f"zeta_layout={loader.zeta_layout!r}.  Refit with the "
                f"G-flat writer (gw.isdf_fitting).  There is no longer a "
                f"read path for r-space ζ at all: ZetaLoader's disk→G FFT "
                f"+ sphere gather was deleted on 2026-08-07 because no "
                f"writer in the tree emits that layout.")
        self.shape = (int(loader.n_q_on_disk), self._mu,
                      int(loader.n_G_sph_disk))
        self.dtype = np.complex128
        # The header-vs-dataset ngkmax agreement check is GONE from here, not
        # dropped: ``ZetaLoader.__init__`` enforces it at OPEN, which is the
        # only place that can, since BOTH plans that could disagree about
        # ngkmax (header-sized collective, dataset-sized local) are its.

    # -- local plan (host numpy, h5py hyperslab; unchanged semantics) ---
    def __getitem__(self, key):
        """One q row or q slice for a bounded, explicit host diagnostic.

        Read only the consumer's centroid extent. Extra processor padding
        from the writer is not part of the physical basis or host staging.
        """
        if not isinstance(key, (int, np.integer, slice)):
            raise TypeError('zeta diagnostic indexing requires one q row or q slice')
        width = min(self._mu, self._mu_disk)
        out = self._loader.read_zeta_G_local((key, slice(0, width), slice(None)))
        if width == self._mu:
            return out
        axis = out.ndim - 2                                  # (.., μ, G)
        return np.pad(out, [(0, self._mu - width) if i == axis else (0, 0)
                            for i in range(out.ndim)])

    # -- distributed plan (per-rank hyperslab straight into `sharding`) -
    def read_q_slab(self, q_offset: int, q_count: int, *, sharding):
        """``(q_count, n_mu, ngkmax)`` on ``sharding``.

        ``ZetaLoader.load`` → ``SlabIO.read_slab`` with a per-rank
        hyperslab. Header-only/local readers serve explicit diagnostics
        through ``__getitem__``; they cannot supply production slabs.
        """
        q_offset, q_count = int(q_offset), int(q_count)
        # SlabIO zero-fills the requested carrier outside the disk extent.
        # Keep the consumer's ownership at the read, including a one-q tail:
        # reading the odd disk extent first cannot shard its centroid axis.
        return self._loader.load(
            q=np.arange(q_offset, q_offset + q_count, dtype=np.int32),
            mu=(0, self._mu), sharding=sharding.spec)

    # -- ownership -----------------------------------------------------
    def close(self) -> None:
        """Release the ζ handles.  Idempotent; post-close reads REFUSE.

        Both handles are the loader's, so closing it is what ends them —
        and the refusal a later ``ZG[q]`` gets is
        ``ZetaLoader.read_zeta_G_local``'s ("…is closed; its local ζ reads
        are no longer serviceable"), not this class's old private message.
        ``close_zeta_coarse`` still calls ``loader.close()`` right after
        this; ``ZetaLoader.close`` is idempotent, so the second call is a
        no-op and the ownership statement stays true from either end.
        """
        self._loader.close()


def open_zeta(path, **kwargs):
    """Open the canonical ζ service for metadata and sharded q slabs."""
    from zeta_loader import ZetaLoader
    return ZetaLoader(path, **kwargs)


def read_dipole_metadata(path):
    """Return small dipole provenance and coverage attributes."""
    from .dipole import require_dipole_format
    with open_h5_settled(path, "r") as f:
        attrs = dict(f.attrs)
        attrs["stored_bands"] = int(f["dipole_cart"].shape[-1])
    require_dipole_format(attrs, dipole_path=path)
    return attrs


def read_dipole_cv_block(path, *, nelec: int, mesh: Mesh, wfn_path):
    """Static-head c/v rectangle on matrix faces, using the same file reader.

    Carrier slots have zero velocity and infinite Delta.  The consuming
    S-tensor contraction reduces only its 3x3 result, never gathers a CV bank.
    The existing basis gate uses the physical operator's WFN reference;
    operator/window provenance stays with the head's admission owner.
    """
    from .dipole import require_dipole_basis, require_dipole_format

    def _read_cv_meta():
        with open_h5_settled(path, "r") as f:
            require_dipole_format(f.attrs, dipole_path=path)
            _, nk_l, nb_l, _ = f["dipole_cart"].shape
            nv_l = max(0, min(int(nelec), int(nb_l)))
            if nv_l == 0 or nv_l == nb_l:
                require_dipole_basis(f.attrs, dipole_path=path, wfn_path=wfn_path)
            return int(nk_l), int(nb_l), nv_l

    nk, nb, nv = rank0_read_payload(
        str(path), stage="restart.read_dipole_cv/meta",
        read=_read_cv_meta, mesh=mesh)
    if nv == 0 or nv == nb:
        return (jnp.zeros((3, nk, nb - nv, nv), jnp.complex128),
                jnp.zeros((nk, nb - nv, nv), jnp.float64))
    v, de, _ = load_dipole_h5(path, wfn_path=wfn_path, mesh_xy=mesh,
                             band_rows=(nv, nb), band_cols=(0, nv))
    return v, de


@functools.lru_cache(maxsize=8)
def _parent_window_gather(nb: int, mesh: Mesh):
    """Compiled crop + all-gather of :func:`read_dipole_parent_window`'s read, per ``(nb, mesh)``."""
    def _crop(a):
        return a[:, :, 0, :nb, :]

    return jax.jit(_crop, out_shardings=NamedSharding(mesh, P()))


@functools.lru_cache(maxsize=8)
def _parent_window_tile_squeeze(mesh: Mesh):
    """Drop the size-1 slab axis of a 2D-sharded parent tile without moving bytes."""
    from jax import shard_map

    def _squeeze(a):
        return a[:, :, 0, :, :]

    return jax.jit(shard_map(
        _squeeze,
        mesh=mesh,
        in_specs=P(None, None, None, "x", "y"),
        out_specs=P(None, None, "x", "y"),
        check_vma=False))


@functools.lru_cache(maxsize=8)
def _parent_window_tile_reorder(mesh: Mesh):
    """Drop the size-1 slab axis and permute parent rows locally on each 2D band tile."""
    from jax import shard_map

    def _reorder(a, inv):
        return jnp.take(a[:, :, 0, :, :], inv, axis=1)

    return jax.jit(shard_map(
        _reorder,
        mesh=mesh,
        in_specs=(P(None, None, None, "x", "y"), P()),
        out_specs=P(None, None, "x", "y"),
        check_vma=False))


def read_dipole_parent_window(path, parent_rows, band_start, band_stop, *,
                              nk_full, mesh: Mesh, carrier: int | None = None):
    """Parent-indexed Cartesian velocity blocks ``(parent, cart, band, band)`` or 2D-sharded tiles.

    Read through SlabIO: one collective read of the parent rows.

    * When ``carrier`` is given (e.g. ``head_storage_extent(mesh, nb)``), each
      rank reads ONLY its own ``(carrier/Px, carrier/Py)`` band tile via
      ``partition_spec=P(None, None, 'x', 'y')`` (zero-padded past ``nb`` by
      SlabIO) and returns a ``jax.Array`` of shape ``(3, n_parent, carrier,
      carrier)`` at ``P(None, None, 'x', 'y')`` in the caller's ``parent_rows``
      order.  Zero all-gather and ``O(1/P)`` memory per rank.
    * When ``carrier`` is ``None`` (replicated host consumers such as
      ``bandstructure.orbital``), reads ``P(None, None, ('x','y'), None)`` and
      gathers the host ``(n_parent, 3, nb, nb)`` array.  COLLECTIVE over ``mesh``.
    """
    from runtime.padding import padded_axis
    from .dipole import DIPOLE_DATASET, require_dipole_format
    from .slab_io import SlabIO
    def _read_parent_window_meta():
        with open_h5_settled(path, "r") as f:
            require_dipole_format(f.attrs, dipole_path=path)
            _, nkf, nbf, _ = f[DIPOLE_DATASET].shape
            return int(nkf), int(nbf)

    nk_file, nb_file = rank0_read_payload(
        str(path), stage="restart.read_dipole_parent_window/meta",
        read=_read_parent_window_meta, mesh=mesh)
    if nk_file != int(nk_full):
        raise ValueError(
            "dipole_cart must retain its full-BZ file indexing; "
            f"got {nk_file} rows, want {nk_full}")
    b0, b1 = int(band_start), int(band_stop)
    if not 0 <= b0 < b1 <= int(nb_file):
        raise ValueError(
            f"dipole band window [{b0},{b1}) outside the file's {nb_file} bands")
    rows = np.asarray(parent_rows, dtype=np.int64).reshape(-1)
    # read_slabs wants disjoint windows in ascending file order.
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    if sorted_rows.size and np.any(np.diff(sorted_rows) == 0):
        raise ValueError("dipole parent rows must be distinct")
    nb = b1 - b0
    if carrier is not None:
        c = int(carrier)
        if c < nb:
            raise ValueError(
                f"dipole carrier {c} smaller than band window width {nb}")
        if sorted_rows.size == 0:
            return jnp.zeros((3, 0, c, c), dtype=np.complex128,
                             device=NamedSharding(mesh, P(None, None, "x", "y")))
        with SlabIO(path, mode="r", mesh=mesh) as io:
            if (sorted_rows.size == int(nk_file)
                    and np.array_equal(sorted_rows, np.arange(nk_file, dtype=np.int64))
                    and np.array_equal(order, np.arange(nk_file, dtype=np.int64))):
                # Contiguous full-BZ read in file order: one single contiguous hyperslab.
                return io.read_slab(
                    DIPOLE_DATASET,
                    shape=(3, int(nk_file), c, c),
                    offset=(0, 0, b0, b0),
                    valid_shape=(3, int(nk_file), nb, nb),
                    partition_spec=P(None, None, "x", "y"),
                    dtype=np.complex128)
            offsets = np.asarray([(0, int(r), b0, b0) for r in sorted_rows], np.int64)
            valid = np.asarray([(3, 1, nb, nb)] * len(sorted_rows), np.int64)
            v = io.read_slabs(DIPOLE_DATASET, shape=(3, 1, c, c),
                              offsets=offsets, valid_shapes=valid,
                              partition_spec=P(None, None, "x", "y"),
                              window_axis=1, dtype=np.complex128)
        if np.array_equal(order, np.arange(len(rows), dtype=np.int64)):
            return _parent_window_tile_squeeze(mesh)(v)
        inv = device_put_process_local(
            np.argsort(order).astype(np.int32), NamedSharding(mesh, P()))
        return _parent_window_tile_reorder(mesh)(v, inv)
    xy = tuple(mesh.axis_names)
    nbp = int(padded_axis(nb, mesh, name="dipole parent band rows").carrier)
    offsets = np.asarray([(0, int(r), b0, b0) for r in sorted_rows], np.int64)
    valid = np.asarray([(3, 1, nb, nb)] * len(sorted_rows), np.int64)
    with SlabIO(path, mode="r", mesh=mesh) as io:
        v = io.read_slabs(DIPOLE_DATASET, shape=(3, 1, nbp, nb),
                          offsets=offsets, valid_shapes=valid,
                          partition_spec=P(None, None, xy, None),
                          window_axis=1, dtype=np.complex128)
    v = _parent_window_gather(nb, mesh)(v)
    window = np.asarray(v.addressable_data(0))          # (3, n_parent, nb, nb)
    out = np.empty((len(rows), 3, nb, nb), dtype=np.complex128)
    out[order] = np.moveaxis(window, 1, 0)
    return out


def dipole_operator_mismatches(path, *, skip_vnl, vnl_mode, hubbard=None,
                               bispinor=None, bispinor_run=False):
    """``[(stamp, file value, run value)]`` for the velocity-operator stamps of
    ``dipole.h5`` that differ from the run's; an absent stamp counts as different
    (the operator that built the file cannot be named).  ``hubbard`` (``'none'``
    or ``psp.hubbard_ops``' JSON) joins them when given; an absent
    ``prov_hubbard`` predates V_U and reads as ``'none'``.  ``bispinor`` (the
    head's ``scalar_head_bispinor``) joins them when given and the file stamps
    ``prov_bispinor``: a four-spinor dipole is not a bispinor run's charge head
    since 2026-11-11.  On a bispinor run (``bispinor_run``) an ABSENT
    ``prov_bispinor`` is a mismatch too: a file that predates the stamp was
    written by the four-spinor dipole of the old carrier, and its shape is
    the two-spinor one's.  Empty when all agree."""
    from .dipole import prov_ne as _prov_ne
    from .dipole import require_dipole_format
    want = {"prov_skip_vnl": skip_vnl, "prov_vnl_mode": vnl_mode}
    with open_h5_settled(str(path), "r") as h5:
        require_dipole_format(h5.attrs, dipole_path=path)
        attrs = {k: h5.attrs[k] for k in (*want, "prov_hubbard", "prov_bispinor")
                 if k in h5.attrs}
    bad = [(k, attrs.get(k, "<absent>"), v) for k, v in want.items()
           if k not in attrs or _prov_ne(attrs[k], v)]
    got_hub = attrs.get("prov_hubbard", "none")
    if hubbard is not None and _prov_ne(got_hub, str(hubbard)):
        bad.append(("prov_hubbard", got_hub, hubbard))
    if bispinor is not None and "prov_bispinor" in attrs:
        if _prov_ne(attrs["prov_bispinor"], bool(bispinor)):
            bad.append(("prov_bispinor", attrs["prov_bispinor"], bool(bispinor)))
    elif bool(bispinor_run):
        bad.append(("prov_bispinor", "<absent>",
                    False if bispinor is None else bool(bispinor)))
    return bad


def load_kin_ion_submatrix(
	h5_path: str,
	band_start: int,
	band_stop: int,
	*,
	mesh: Mesh | None = None,
) -> jax.Array:
	"""Read the [band_start, band_stop) sub-window of ``kin_ion`` replicated.

	Stored dataset is the pristine ``T + V_loc + V_NL`` operator.  Folded
	Hartree files are rejected by :func:`validate_kin_ion_against_run`.

	The kin_ion sub-block ``(nk, nb, nb)`` is loaded **fully replicated** on
	``mesh`` so the post-self-energy plumbing can operate on replicated
	arrays uniformly.  That is a replication bounded by the Sigma window
	(TASTE 1): 16 * nk * nb^2 B per device on the full BZ -- 21 MB at CrI3
	8x8 (nk 64, nb 144), 137 MB at CrI3 16x16 (256, 183), 33 MB at VI3
	12x12 (144, 120), 9.2 GB at the nk 144 / nb 2000 envelope point.
	Goes through :class:`SlabIO` for backend parity with the rest of the
	GW input stack (``zeta_q.h5``, ``sigma_omega.h5``).

	THE STAR BROADCAST HAPPENS HERE.  What is on disk is the ``nrk``-row
	block the generator's sweep produced; the ``(nk, nb, nb)`` this returns
	is its unfold, so every caller sees the k-set it always saw and the
	saving is disk and write time rather than a new contract.  The read is
	the stored extent, so the transport moves ``nrk/nk`` of the bytes it
	used to; the broadcast is one gather on the device the slab landed on.

	Parameters
	----------
	h5_path
		Path to ``kin_ion.h5``.
	band_start, band_stop
		0-based half-open band window; ``band_stop > band_start`` and
		``band_stop ≤ nb_total``.
	mesh
		Device mesh.  Required; every slab read is collective over it.
		allgather backend tolerates ``None`` and returns a host-backed
		replicated JAX array.
	backend
		the allgather backend.

	Returns
	-------
	jax.Array, shape ``(nk, nb, nb)``, dtype ``complex128``, replicated.
	"""
	return _load_matrix_submatrix(
		h5_path, "kin_ion", band_start, band_stop, mesh=mesh)


def validate_kin_ion_against_run(
	h5_path: str,
	*,
	expected_bispinor: bool,
	sys_dim: int | None = None,
	nk: int | None = None,
	band_stop: int | None = None,
	nspinor: int | None = None,
	kpoints_full_crys=None,
	print_fn=print,
) -> dict:
	"""Validate pristine kinetic+ionic provenance before its slab is read.

	kin_ion is an operator on psi_L, so no four-current carrier enters it.
	``kpoints_full_crys`` (the run's ``(nk, 3)`` full-BZ list, the order it
	indexes the unfolded slab with) is checked against the file's own
	(:func:`check_kpoints_against_run`)."""
	attrs = read_kin_ion_provenance(h5_path)
	if kpoints_full_crys is not None:
		check_kpoints_against_run(h5_path, kpoints_full_crys, print_fn=print_fn)
	if bool(attrs.get("has_hartree", False)):
		raise ValueError(
			"kin_ion.h5 has has_hartree=True: this retired format folds V_H "
			"into kin_ion and would double count the mandatory live G-space "
			"Hartree field. Regenerate a pristine kin_ion.h5.")

	stored_bispinor = attrs.get("bispinor")
	if stored_bispinor is None:
		raise ValueError(
			"kin_ion.h5 has no bispinor provenance; regenerate it from the "
			"run's input deck.")
	if bool(stored_bispinor) != bool(expected_bispinor):
		raise ValueError(
			f"kin_ion.h5 has bispinor={bool(stored_bispinor)} but this run "
			f"uses bispinor={bool(expected_bispinor)}; regenerate it.")

	stored_sys_dim = attrs.get("sys_dim")
	if (sys_dim is not None and stored_sys_dim is not None
			and int(stored_sys_dim) != int(sys_dim)):
		raise ValueError(
			f"kin_ion.h5 has sys_dim={int(stored_sys_dim)} but this run "
			f"uses sys_dim={int(sys_dim)}.")
	stored_nspinor = attrs.get("nspinor")
	if (nspinor is not None and stored_nspinor is not None
			and int(stored_nspinor) != int(nspinor)):
		raise ValueError(
			f"kin_ion.h5 has nspinor={int(stored_nspinor)} but this run "
			f"uses nspinor={int(nspinor)}; regenerate it from this WFN.")
	if nk is not None and int(attrs["_nk_logical"]) != int(nk):
		raise ValueError(
			f"kin_ion.h5 has nk={int(attrs['_nk_logical'])} but the run has "
			f"nk={int(nk)}.")
	if band_stop is not None and int(attrs["_shape"][1]) < int(band_stop):
		raise ValueError(
			f"kin_ion.h5 has {int(attrs['_shape'][1])} bands but the run "
			f"needs {int(band_stop)}.")
	print_fn("  kin_ion: pristine T+V_loc+V_NL; Hartree is built live in G-space.")
	return attrs


def _load_matrix_submatrix(
	h5_path: str,
	dataset: str,
	band_start: int,
	band_stop: int,
	*,
	mesh: Mesh | None,
) -> jax.Array:
	"""Format-owned collective slab read plus authenticated star unfold."""
	from file_io.kin_ion import _unfold_if_ibz
	from file_io.slab_io import SlabIO
	if band_stop <= band_start:
		raise ValueError(f"Invalid band slice [{band_start}, {band_stop})")
	# Authenticate the dataset's own k-storage stamp and star tables once on
	# rank 0 before issuing any collective payload read.
	def _read_submatrix_meta():
		if not os.path.exists(h5_path):
			raise FileNotFoundError(f"kin_ion file not found: {h5_path}")
		with open_h5_settled(h5_path, "r") as h5:
			st = _read_star_map_from_handle(h5, dataset, path=h5_path)
			nk_s, nb_t, nb_t2 = (int(x) for x in h5[dataset].shape)
		return st, nk_s, nb_t, nb_t2

	star, nk_stored, nb_total, nb_total2 = rank0_read_payload(
		h5_path, stage=f"restart.load_matrix_submatrix/{dataset}",
		read=_read_submatrix_meta, mesh=mesh)
	if nb_total != nb_total2:
		raise ValueError(
			f"{dataset} must be square in band axes; "
			f"got {(nk_stored, nb_total, nb_total2)}")
	if band_stop > nb_total:
		raise ValueError(
			f"Requested bands require {band_stop} states but {dataset} only "
			f"has {nb_total}. Regenerate kin_ion.h5 with at least -n "
			f"{band_stop}.")
	nb = band_stop - band_start
	can_shard = (
		mesh is not None
		and "x" in getattr(mesh, "axis_names", ())
		and "y" in getattr(mesh, "axis_names", ())
		and nb % int(mesh.shape["x"]) == 0
		and nb % int(mesh.shape["y"]) == 0
	)
	spec = P(None, "x", "y") if can_shard else P(None, None, None)
	with SlabIO(h5_path, mode="r", mesh=mesh) as io:
		arr = io.read_slab(
			dataset,
			shape=(nk_stored, nb, nb),
			offset=(0, band_start, band_start),
			dtype=jnp.complex128,
			mesh=mesh,
			partition_spec=spec,
		)
	return _unfold_if_ibz(arr, star)


def read_kin_ion_provenance(h5_path: str) -> dict:
	"""Return the ``kin_ion`` dataset attributes as a plain dict.

	Missing file or dataset raises; a legacy file simply has fewer keys.
	Values are converted to plain Python/NumPy scalars so callers can
	compare and print them without h5py types leaking out.

	``_shape`` is the STORED shape, so its k extent is ``nrk`` on an
	IBZ-stored file.  ``_nk_logical`` is the k count a consumer will
	actually receive — the two are equal on a full-BZ file and differ by
	the star reduction otherwise, and every check about "does this file
	match my run" wants the logical one.
	"""
	from file_io.kin_ion import (K_STORAGE_FULL, K_STORAGE_IBZ)
	if not os.path.exists(h5_path):
		raise FileNotFoundError(f"kin_ion file not found: {h5_path}")
	with open_h5_settled(h5_path, "r") as h5:
		if "kin_ion" not in h5:
			raise KeyError("Dataset 'kin_ion' missing from kin_ion file")
		star = _read_star_map_from_handle(h5, "kin_ion", path=h5_path)
		ds = h5["kin_ion"]
		out = {k: v for k, v in ds.attrs.items()}
		out["_shape"] = tuple(int(s) for s in ds.shape)
		out["_k_storage"] = (K_STORAGE_FULL if star is None
		                     else K_STORAGE_IBZ)
		out["_nk_logical"] = (int(ds.shape[0]) if star is None
		                      else int(star[0].size))
	return out


def read_full_bz_dataset(h5_path: str, dataset: str = "kin_ion"):
	"""One dataset of ``kin_ion.h5``, on the FULL BZ, as a host array.

	The serial-h5py twin of :func:`load_kin_ion_submatrix`, for the
	host-side consumers that read this file with no device mesh to be
	collective over — ``gw.eqp_bgw`` rebuilds eqp{0,1} straight from files
	and has none.  Whole dataset, no band window: those callers slice it
	themselves.

	It exists so "read kin_ion.h5" has ONE meaning in the tree.  The
	alternative is each host-side reader noticing :data:`K_STORAGE_ATTR`
	for itself, and a reader that did not notice would index an
	``(nrk, nb, nb)`` array with full-BZ k — returning another star's
	matrix on every k past the wedge, or an ``IndexError`` on a deck lucky
	enough to be caught.
	"""
	from file_io.kin_ion import (_unfold_if_ibz)
	with open_h5_settled(h5_path, "r") as h5:
		star = _read_star_map_from_handle(h5, dataset, path=h5_path)
		arr = np.asarray(h5[dataset][()])
	return np.asarray(_unfold_if_ibz(arr, star))


def _read_star_map_from_handle(h5, dataset: str = "kin_ion", *,
                               k_axis: int = 0, path: str = ""):
	"""Validate and read a dataset's star unfold tables from an open handle."""
	from file_io.kin_ion import (
		IRR_IDX_DATASET,
		K_STORAGE_ATTR,
		K_STORAGE_FULL,
		K_STORAGE_IBZ,
		K_STORAGE_VALUES,
		K_STORAGE_VERSION,
		K_STORAGE_VERSION_ATTR,
		N_SYM_SPATIAL_ATTR,
		SYM_IDX_DATASET,
	)
	label = path or getattr(h5, "filename", "<hdf5>")
	base = os.path.basename(label)
	if dataset not in h5:
		raise KeyError(f"Dataset {dataset!r} missing from {label}")
	ds = h5[dataset]
	stored = str(ds.attrs.get(K_STORAGE_ATTR, K_STORAGE_FULL))
	if stored not in K_STORAGE_VALUES:
		raise ValueError(
			f"{base}: {dataset}.{K_STORAGE_ATTR} is "
			f"{stored!r}, which is neither {K_STORAGE_IBZ!r} nor "
			f"{K_STORAGE_FULL!r}.  A reader that guessed here would pick "
			f"between reading nrk rows as nk and the reverse.")
	if stored == K_STORAGE_FULL:
		return None
	version = int(ds.attrs.get(K_STORAGE_VERSION_ATTR, -1))
	if version != K_STORAGE_VERSION:
		raise ValueError(
			f"{base}: {dataset} is stored on the IBZ "
			f"at format version {version}, but this reader implements "
			f"version {K_STORAGE_VERSION}.  Regenerate kin_ion.h5.")
	if N_SYM_SPATIAL_ATTR not in ds.attrs:
		raise ValueError(
			f"{base}: {dataset} claims IBZ storage "
			f"but carries no {N_SYM_SPATIAL_ATTR!r} attr, so the "
			f"conjugation predicate has no threshold to test against.")
	n_sym_spatial = int(ds.attrs[N_SYM_SPATIAL_ATTR])
	missing = [n for n in (IRR_IDX_DATASET, SYM_IDX_DATASET)
			   if n not in h5]
	if missing:
		raise ValueError(
			f"{base}: {dataset} claims IBZ storage "
			f"but the file carries no {missing} — the tensor cannot be "
			f"unfolded at all.  A tensor whose reconstruction tables "
			f"live elsewhere is a tensor that silently decays.")
	irr = np.asarray(h5[IRR_IDX_DATASET][()], dtype=np.int32)
	sidx = np.asarray(h5[SYM_IDX_DATASET][()], dtype=np.int32)
	if not (-ds.ndim <= k_axis < ds.ndim):
		raise ValueError(
			f"{base}: {dataset} has {ds.ndim} axes, "
			f"so k_axis={k_axis} names no axis of it.")
	nk_stored = int(ds.shape[k_axis])
	if irr.shape != sidx.shape or irr.ndim != 1:
		raise ValueError(
			f"{base}: {IRR_IDX_DATASET} {irr.shape} and "
			f"{SYM_IDX_DATASET} {sidx.shape} must both be (nk_full,)")
	n_star = int(np.unique(irr).size)
	if n_star != nk_stored:
		raise ValueError(
			f"{base}: {dataset} stores {nk_stored} k "
			f"rows but {IRR_IDX_DATASET} describes {n_star} stars over "
			f"{irr.size} full-BZ k.  The slab and the tables filed with it "
			f"do not describe the same calculation — refusing rather than "
			f"unfolding {min(n_star, nk_stored)} of them.")
	if int(sidx.max(initial=-1)) >= 2 * n_sym_spatial:
		raise ValueError(
			f"{base}: {SYM_IDX_DATASET} reaches "
			f"{int(sidx.max())} but the table is 2·{N_SYM_SPATIAL_ATTR} = "
			f"{2 * n_sym_spatial} rows long.")
	return irr, sidx, n_sym_spatial


def read_star_map(h5_path: str, dataset: str = "kin_ion", *, k_axis: int = 0):
	"""The unfold tables a stored-on-IBZ ``dataset`` needs, or ``None``.

	``None`` means the dataset is stored on the full BZ and must be read
	verbatim — which is what a missing :data:`K_STORAGE_ATTR` means, so
	every file written before this format keeps its meaning exactly.

	Otherwise returns ``(irr_idx_k, sym_idx_k, n_sym_spatial)``.
	"""
	with open_h5_settled(h5_path, "r") as h5:
		return _read_star_map_from_handle(
			h5, dataset, k_axis=k_axis, path=h5_path)


def _check_kpoints_from_handle(h5, name, kpoints_crys, *, rows=None,
                               print_fn=print, tol=1e-6):
	"""Check ``KPOINTS_FULL_DATASET`` on an already-open HDF5 file handle."""
	from file_io.kin_ion import KPOINTS_FULL_DATASET
	if KPOINTS_FULL_DATASET not in h5:
		print_fn(f"  NOTE: {name} carries no {KPOINTS_FULL_DATASET} (written "
		         f"before 2026-11-16); its k order is not checked.")
		return False
	full = np.asarray(h5[KPOINTS_FULL_DATASET][()], dtype=np.float64)
	want = np.asarray(kpoints_crys, dtype=np.float64)
	got = full if rows is None else full[np.asarray(rows, dtype=np.int64)]
	if got.shape != want.shape:
		raise ValueError(
			f"GATE k_list_mismatch: got: {name} unfolds onto {full.shape[0]} k "
			f"({got.shape} at the rows asked); want: this run's {want.shape} k "
			f"list; why: its rows would be paired with other k. Fix: "
			f"regenerate {name} from this run's WFN.")
	d = got - want
	d -= np.rint(d)
	bad = np.flatnonzero(np.max(np.abs(d), axis=1) > tol)
	if bad.size:
		i = int(bad[0])
		raise ValueError(
			f"GATE k_list_mismatch: got: {name} row {i} at k = "
			f"{got[i].tolist()} ({bad.size} of {got.shape[0]} rows differ); "
			f"want: this run's k = {want[i].tolist()}; why: the file was made "
			f"on another k list, and its rows would be paired with other k. "
			f"Fix: regenerate {name} from this run's WFN.")
	return True


def check_kpoints_against_run(h5_path, kpoints_crys, *, rows=None, print_fn=print,
                              tol=1e-6):
	"""Refuse a star-wedge file whose full-BZ k list is not this run's.

	``kpoints_crys`` is ``(n, 3)`` crystal coordinates of the rows the caller
	will index the UNFOLDED array with: its full-BZ list
	(``wfn.kvecs()``), or with ``rows`` (``(n,)`` full-BZ indices) the subset
	it takes, e.g. the WFN k at ``kirr_to_kfull``.  Coordinates compare
	modulo a reciprocal lattice vector.  A file written before the k lists
	existed (no :data:`file_io.kin_ion.KPOINTS_FULL_DATASET`) is read
	unchecked with one NOTE.  Returns True when the check ran.
	"""
	name = os.path.basename(h5_path)
	with open_h5_settled(h5_path, "r") as h5:
		return _check_kpoints_from_handle(
			h5, name, kpoints_crys, rows=rows, print_fn=print_fn, tol=tol)


def _eval_metadata_from_open_h5(h5):
	"""Return the small evaluation-energy stamp from an already-open file."""
	from file_io.sigma_output import (
		OMEGA_COVERAGE_FRAC_ATTR,
		OMEGA_COVERAGE_N_ATTR,
		OMEGA_COVERAGE_POLICY_ATTR,
		SIGMA_EVAL_DATASET,
		SIGMA_EVAL_PROVENANCE_ATTR,
	)
	if SIGMA_EVAL_DATASET not in h5:
		return None, None, None
	ds = h5[SIGMA_EVAL_DATASET]
	arr = np.asarray(ds[()], dtype=np.float64)
	prov = ds.attrs.get(SIGMA_EVAL_PROVENANCE_ATTR, "unstated")
	cov = None
	if OMEGA_COVERAGE_N_ATTR in ds.attrs:
		pol = ds.attrs.get(OMEGA_COVERAGE_POLICY_ATTR, "unstated")
		cov = {
			"n_uncovered": int(ds.attrs[OMEGA_COVERAGE_N_ATTR]),
			"fraction_uncovered": float(
				ds.attrs.get(OMEGA_COVERAGE_FRAC_ATTR, 0.0)),
			"policy": (pol.decode("utf-8")
			           if isinstance(pol, bytes) else str(pol)),
		}
	if isinstance(prov, bytes):
		prov = prov.decode("utf-8")
	return arr, str(prov), cov


def _omega_metadata_from_open_h5(h5):
	"""Return the small omega axis plus its optional reference stamps."""
	from file_io.sigma_output import (
		OMEGA_DATASET,
		OMEGA_REFERENCE_ATTR,
		OMEGA_REFERENCE_PROVENANCE_ATTR,
	)
	from file_io.sigma_output import ON_SHELL_ENERGIES_DATASET
	on_shell_axis = ON_SHELL_ENERGIES_DATASET.format(table="pair")
	if OMEGA_DATASET not in h5:
		if on_shell_axis not in h5:
			return None, None, None
		# An on-shell file has no omega axis; its reference rides on the
		# evaluation energies.
		ds = h5[on_shell_axis]
		omega = None
	else:
		ds = h5[OMEGA_DATASET]
		omega = np.asarray(ds[()], dtype=np.float64)
	if OMEGA_REFERENCE_ATTR not in ds.attrs:
		return omega, None, None
	ref = float(ds.attrs[OMEGA_REFERENCE_ATTR])
	prov = ds.attrs.get(OMEGA_REFERENCE_PROVENANCE_ATTR, "unstated")
	if isinstance(prov, bytes):
		prov = prov.decode("utf-8")
	return omega, ref, str(prov)


def open_pole_reader(src, *, mesh_xy, allow_partial=False, mode="r"):
    """A :class:`PoleReader` for one iteration's pole walk.

    COLLECTIVE: this opens a ``SlabIO`` handle, so every rank must call it,
    in the same order, and every rank must close it — use ``with``, or a
    ``close()`` in a ``finally``.  ``src`` must be a PATH.  While the
    reader lives, do not open this path with h5py (see :class:`PoleReader`
    for exactly how much of that the registry enforces).
    """
    return PoleReader(src, mesh_xy=mesh_xy, allow_partial=allow_partial,
                      mode=mode)


class PoleReader:
    """ONE collective handle serving every pole batch of one iteration.

    WHY THIS EXISTS (audit A1 fix 2).  The Σ stage walks the pole axis in
    batches so no complete pole tensor ever exists on host or device, and
    it walks it TWICE per iteration — once for the census that plans the
    windows, once for the spatial executor.  Opening per batch would cost
    an h5py handle (ledger), a collective ``SlabIO`` and a third h5py
    handle (unfold tables) each time, alternating h5py → FFI → h5py on one
    file through two independent HDF5 library instances.

    This reader collapses that to: read the ledger and the unfold tables
    with h5py FIRST (two opens, or one when the store is not wedge-packed),
    CLOSE h5py, then hold ONE ``SlabIO`` open for every batch of the
    iteration.  Two properties, and the second is the one that matters more
    than the arithmetic:

    * the churn drops from ``3·n_batches`` opens per walk to ``2 + 1``;
    * **no h5py open happens while the collective handle is live**, so
      the alternation the two libraries cannot survive does not occur at
      all inside a Σ stage.

    HOW MUCH OF THAT IS MACHINE-ENFORCED, precisely — because the sentence
    here used to claim all of it.  This reader opens ``SlabIO`` READ-ONLY,
    and :mod:`file_io.hdf5_owner` refuses a cross-stack overlap only when
    one side can WRITE.  So a stray h5py **write** open on this path while
    the reader is alive refuses by name; a stray h5py **read** open is
    ALLOWED BY DESIGN and merely counted.  The no-h5py-while-live property
    above is upheld by this class's own ordering, and by the registry only
    for writers.

    The handle is released in a ``finally`` — use it as a context manager,
    or call :meth:`close` from one.  A refusal raised mid-walk (an
    uncertified fit, a bad pole range) must still release the collective
    handle on every rank, because the next collective call on this mesh
    would otherwise rendezvous against a file this rank never closed.
    """

    def __init__(self, src, *, mesh_xy, allow_partial=False, mode="r"):
        from file_io.mpa_store import (
            _h5,
            _refuse_unfinalized,
            fit_completion_ledger,
        )
        if mesh_xy is None:
            raise ValueError(
                "PoleReader requires mesh_xy: it exists to hold ONE "
                "collective handle open across an iteration's pole "
                "batches; pole reads are collective only.")
        self.src = src
        self.mesh_xy = mesh_xy
        # h5py FIRST, and completely, and closed — before any collective
        # handle exists.  Both reads are small and neither is repeated.
        with _h5(src, mode) as grp:
            self.ledger = fit_completion_ledger(grp)
            _refuse_unfinalized(grp, self.ledger, allow_partial, "PoleReader")
        self.tables = (read_fit_unfold_tables(src)
                       if self.ledger["q_storage"] == "ibz" else None)
        self.n_poles = int(self.ledger["n_p"])
        from file_io.slab_io import SlabIO
        self._io = SlabIO(src, mode="r", mesh=mesh_xy)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        io, self._io = getattr(self, "_io", None), None
        if io is not None:
            io.close()

    def read(self, pole_slice=None, *, unfold=False, return_sharded=False,
             to_unit=None, include_odd=False):
        """One contiguous pole range, through the handle already open."""
        from file_io.mpa_store import (
            _finish_pole_read,
            _pole_range,
            _pole_read_shape,
        )
        if self._io is None:
            raise ValueError(
                "PoleReader.read after close(): the collective handle this "
                "reader owns is gone.  Open a new reader rather than "
                "reopening this one — a reader whose handle can be revived "
                "is a reader whose lifetime nobody can read off the code.")
        from jax.sharding import PartitionSpec as P

        lo, hi = _pole_range(self.ledger, pole_slice, "PoleReader.read")
        shape = (hi - lo, *_pole_read_shape(self.ledger, self.mesh_xy))
        Omega = self._io.read_slab(
            "Omega_p", shape=shape, offset=(lo, 0, 0, 0),
            partition_spec=P(None, None, "x", "y"))
        Bp = self._io.read_slab(
            "B_p", shape=shape, offset=(lo, 0, 0, 0),
            partition_spec=P(None, None, "x", "y"))
        B_odd = None
        if include_odd and self.ledger["ordered_residues"]:
            B_odd = self._io.read_slab(
                "B_odd_p", shape=shape, offset=(lo, 0, 0, 0),
                partition_spec=P(None, None, "x", "y"))
        return _finish_pole_read(
            Omega, Bp, self.ledger, mesh_xy=self.mesh_xy,
            unfold=unfold, return_sharded=return_sharded, to_unit=to_unit,
            tables=self.tables, B_odd=B_odd, include_odd=include_odd)


def read_fit_unfold_tables(src, *, mode="r"):
    """Return the fit store's q-unfold tables, or ``None`` for full BZ."""
    from file_io.mpa_store import (
        FIT_TABLE_OWNER,
        _h5,
        _qs,
    )
    qs = _qs()
    with _h5(src, mode) as grp:
        if FIT_TABLE_OWNER + qs.QIRR_TABLE_SUFFIX not in grp:
            return None
        return qs.read_tables(grp, FIT_TABLE_OWNER, mode=mode)


def validate_fit_store(src, *, expected_identity=None,
                       expected_screening_diagrams=None, mode="r"):
    """Validate the finalized fit contract before Sigma reads pole bytes.

    ``expected_identity`` may name ``w_grid_hash``, ``w_table_hash`` and
    ``w_centroid_hash`` from the screening object currently in use, plus the
    canonical ``wfn_fingerprint_scheme`` / ``wfn_fingerprint`` copied from
    the W sample.  The fit's own declared ``*_max_allowed`` certification
    thresholds are always enforced against its observed maxima.

    ``expected_screening_diagrams`` is the run's ``screening_diagrams``
    value.  RPA poles and ladder-corrected poles are the same shape, pass
    the same certification and read back equally plausibly, so the only
    thing separating them is the stamp the writer left — which makes this
    the load-time half of QUALITY_PATTERNS #10.  A store with NO stamp is
    refused rather than assumed RPA: "written before the axis existed" and
    "written by the RPA path" are different facts, and silently reading the
    first as the second is how a ladder fit gets consumed as an RPA one.

    Pole bytes are not materialized here.  The finalized datasets themselves
    are nevertheless opened for metadata and must exactly match the ledger's
    logical ``(n_p,n_q,n_mu,n_mu)`` shape and ``complex128`` dtype before a
    collective reader can be opened.  Finiteness is a streamed property: the
    Sigma census reduces each resident pole slab before planning or execution.

    LEGACY POLICY: a caller that supplies no WFN fields may still validate an
    old fit for offline inspection or same-run compatibility.  Explicit reuse
    supplies both canonical fields and therefore refuses every legacy fit that
    predates them; absence is not interpreted as a match.

    Returns the :func:`fit_completion_ledger` dict, which callers use for
    ``n_p``.  Rank-local and serial; ``src`` is a path or an open group.
    """
    from file_io.mpa_store import (
        CERTIFICATION_METRICS,
        FIT_ENERGY_UNITS,
        MPA_IDENTITY_PROVENANCE_KEYS,
        _validate_pole_payload_metadata,
        fit_completion_ledger,
    )
    ledger = fit_completion_ledger(src, mode=mode)
    if expected_screening_diagrams is not None:
        want = str(getattr(expected_screening_diagrams, "value",
                           expected_screening_diagrams))
        got = ledger["provenance"].get("screening_diagrams")
        if got is None:
            raise ValueError(
                f"MPA fit store carries no screening_diagrams stamp, so it "
                f"cannot say whether its poles came from the RPA W or the "
                f"ladder-corrected W; this run is {want!r}.  Regenerate the "
                f"fit with a writer that stamps it (gw.mpa.model."
                f"build_mpa_fit does).")
        if str(got) != want:
            raise ValueError(
                f"MPA fit provenance mismatch: the store was built with "
                f"screening_diagrams = {str(got)!r} and this run is "
                f"{want!r}.  The two produce different W and therefore "
                f"different poles; reusing one for the other is the "
                f"changed-band-window class of silent reuse.")
    if not ledger["complete"]:
        raise ValueError("MPA Sigma requires a finalized pole fit store")
    if ledger["energy_unit"] not in FIT_ENERGY_UNITS:
        raise ValueError("MPA fit store does not declare a supported unit")
    _validate_pole_payload_metadata(src, ledger, mode=mode)
    for key, want in (expected_identity or {}).items():
        if key in MPA_IDENTITY_PROVENANCE_KEYS:
            got = ledger["provenance"].get(key)
        elif key in ("w_grid_hash", "w_table_hash", "w_centroid_hash"):
            got = ledger[key]
        else:
            raise KeyError(f"unknown MPA fit identity field {key!r}")
        if got is None or str(got) != str(want):
            raise ValueError(
                f"MPA fit identity mismatch for {key}: got {got!r}, "
                f"expected {want!r}")
    missing = [key + "_max_allowed" for key in CERTIFICATION_METRICS
               if key + "_max_allowed" not in ledger["certification"]]
    if missing:
        raise ValueError(
            "MPA Sigma requires certified pole fits; the store is missing "
            + ", ".join(missing))
    for metric_key in CERTIFICATION_METRICS:
        key = metric_key + "_max_allowed"
        allowed = ledger["certification"][key]
        if not np.isfinite(float(allowed)) or float(allowed) <= 0.0:
            raise ValueError(
                f"MPA fit has invalid stored certification {key}="
                f"{allowed!r}")
        metric = metric_key + "_max"
        got = ledger[metric]
        if got is None or float(got) > float(allowed):
            raise ValueError(
                f"MPA fit failed its stored certification: {metric}="
                f"{got!r} exceeds {allowed!r}")
    return ledger


def validate_fit_store_for_resume(
        src, *, n_q, n_mu, n_p, energy_unit, grid_hash, table_hash,
        centroid_hash, provenance, ordered_residues, schedule,
        occupation_state=None, mode="r"):
    """Authenticate a partial fit and prove its ledger against the schedule.

    Only whole scheduled ranges can be checkpointed.  The journal, both
    diagnostics vectors and ``blocks_done`` are redundant by design here:
    all three must describe exactly the same non-overlapping union before a
    restart may skip any work.
    """
    from file_io.mpa_store import (
        CERTIFICATION_METRICS,
        MPA_FIT_FORMAT_VERSION,
        PERSISTED_DIAGNOSTICS,
        _occ_stamp_values,
        _validate_pole_payload_metadata,
        _values_equal,
        fit_completion_ledger,
    )
    ledger = fit_completion_ledger(src, mode=mode)
    expected = {
        "format_version": MPA_FIT_FORMAT_VERSION,
        "n_q": int(n_q), "n_mu": int(n_mu), "n_p": int(n_p),
        "energy_unit": str(energy_unit),
        "w_grid_hash": str(grid_hash), "w_table_hash": str(table_hash),
        "w_centroid_hash": str(centroid_hash),
        "ordered_residues": bool(ordered_residues),
        "diagnostic_keys": ",".join(PERSISTED_DIAGNOSTICS),
    }
    faults = [
        f"{key}: stored={ledger.get(key)!r}, expected={want!r}"
        for key, want in expected.items()
        if not _values_equal(ledger.get(key), want)
    ]
    stored_provenance = dict(ledger.get("provenance") or {})
    expected_provenance = dict(provenance or {})
    if (set(stored_provenance) != set(expected_provenance)
            or any(not _values_equal(stored_provenance[key], value)
                   for key, value in expected_provenance.items()
                   if key in stored_provenance)):
        faults.append(
            "provenance differs: stored keys="
            f"{sorted(stored_provenance)}, expected keys="
            f"{sorted(expected_provenance)}")
    stored_occ = read_occupation_stamps(src, mode=mode)
    expected_occ = (
        None if occupation_state is None else _occ_stamp_values(occupation_state))
    if ((stored_occ is None) != (expected_occ is None)
            or (stored_occ is not None and any(
                not _values_equal(stored_occ[key], expected_occ[key])
                for key in expected_occ))):
        faults.append("occupation provenance differs")
    if faults:
        raise ValueError(
            "MPA partial fit store is incompatible:\n  " + "\n  ".join(faults))

    _validate_pole_payload_metadata(src, ledger, mode=mode)
    done = np.asarray(ledger["blocks_done"], dtype=bool)
    if done.shape != (int(n_q), int(n_mu)):
        raise ValueError(
            f"MPA partial fit blocks_done has shape {done.shape}, expected "
            f"{(int(n_q), int(n_mu))}")
    journal = np.asarray(ledger["journal"], dtype=np.int64)
    if journal.ndim != 2 or journal.shape[1:] != (3,):
        raise ValueError(
            f"MPA partial fit journal must have shape (n,3); got {journal.shape}")
    n_records = int(journal.shape[0])
    for key in CERTIFICATION_METRICS:
        values = np.asarray(ledger["block_" + key + "_max"], np.float64)
        if values.shape != (n_records,):
            raise ValueError(
                f"MPA partial fit {key} diagnostics length {values.shape} "
                f"does not equal journal length {n_records}")
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"MPA partial fit {key} diagnostics contain non-finite values")

    schedule = tuple(schedule)
    allowed = {(int(q), int(lo), int(hi)) for q, lo, hi in schedule}
    if len(allowed) != len(schedule):
        raise ValueError("MPA fit schedule itself contains duplicate ranges")
    schedule_union = np.zeros_like(done)
    for q, lo, hi in allowed:
        if not (0 <= q < int(n_q) and 0 <= lo < hi <= int(n_mu)):
            raise ValueError(
                f"MPA fit schedule carries invalid range {(q, lo, hi)}")
        if bool(schedule_union[q, lo:hi].any()):
            raise ValueError(
                f"MPA fit schedule carries overlapping range {(q, lo, hi)}")
        schedule_union[q, lo:hi] = True
    if not bool(schedule_union.all()):
        raise ValueError("MPA fit schedule does not cover every q/column pair")
    union = np.zeros_like(done)
    seen = set()
    for row in journal:
        record = tuple(int(value) for value in row)
        if record not in allowed:
            raise ValueError(
                f"MPA partial fit journal range {record} is outside the "
                "current column schedule")
        if record in seen:
            raise ValueError(
                f"MPA partial fit journal repeats scheduled range {record}")
        seen.add(record)
        q, lo, hi = record
        if bool(union[q, lo:hi].any()):
            raise ValueError(
                f"MPA partial fit journal range {record} overlaps an earlier "
                "committed range")
        union[q, lo:hi] = True
    if not np.array_equal(done, union):
        raise ValueError(
            "MPA partial fit blocks_done does not exactly equal the union of "
            "its validated journal ranges")
    return ledger


def read_head_fit_collective(src, *, mesh_xy, to_unit=None):
    """Collectively read and certify the scalar head fit through SlabIO.

    COLLECTIVE over ``mesh_xy``.  ``src`` must be a PATH.  Every open on
    this path is read-only (h5py ``'r'`` twice, then FFI ``'r'``), which is
    the cross-stack concurrency the one-owner registry allows.

    WHAT IS READ, stated because this is the call that produced failure
    signature S3 (``docs/architecture/slab_io.md#s3``): the four
    ``mpa_head/{sample_z,sample_Wc,Omega_p,B_p}`` vectors, WHOLE, with
    ``partition_spec=P(None)`` and **no offset and no shape** — so the
    extent comes from the dataset and the offset that reaches the FFI is
    zero.  ``sample_z``/``sample_Wc`` are 2·n_p long, ``Omega_p``/``B_p``
    are n_p.  A nonzero ``offset_base`` in a refusal from this call is not
    an arithmetic mistake in this function; it is the marshal.

    RETURNS HOST NUMPY, not sharded arrays, despite taking ``mesh_xy``:
    the four vectors come back ``np.complex128`` via ``as_numpy=True``,
    alongside ``units``, ``diagnostics``, ``provenance``, ``moment_m1``,
    ``model``, ``occupation_stamps`` and ``ready``.

    "CERTIFY" MEANS: :func:`validate_fit_store` on the body, head
    ``format_version == 2``, ``ready``, head-vs-body ``mpa_grid_hash``,
    a known head model, and observed ``condition`` / ``backward_error``
    against the stamped ``*_max_allowed``.  Those two thresholds DEFAULT TO
    INFINITY when absent, so an unstamped head certifies vacuously.
    """
    from file_io.mpa_store import (
        MPA_HEAD_SUFFIX,
        _HEAD_FIT_MODELS,
        _OCC_STAMP_ORDER,
        _h5,
        _open_fit,
        _qs,
        _unit_scale,
    )
    from jax.sharding import PartitionSpec as P

    from file_io.slab_io import SlabIO

    def _read_head_meta():
        led = validate_fit_store(src)
        with _h5(src, "r") as grp:
            _open_fit(grp)
            if MPA_HEAD_SUFFIX not in grp:
                raise ValueError("MPA fit store carries no scalar head")
            head = grp[MPA_HEAD_SUFFIX]
            if int(head.attrs.get("format_version", -1)) != 2:
                raise ValueError("collective scalar-head reader requires format version 2")
            if not bool(head.attrs.get("ready", False)):
                raise ValueError("scalar MPA head is NOT READY")
            src_u = _qs().qirr_attr_str(head, "frequency_unit")
            mod = _qs().qirr_attr_str(head, "model")
            gh = _qs().qirr_attr_str(head, "mpa_grid_hash")
            occ_st = None
            if ("mpa_" + _OCC_STAMP_ORDER[0]) in head.attrs:
                occ_st = {
                    "occ_hash": _qs().qirr_attr_str(head, "mpa_occ_hash"),
                    "mu_ry": float(head.attrs["mpa_mu_ry"]),
                }
            diags = {
                key: float(head.attrs[key])
                for key in (
                    "fit_condition", "fit_backward_error",
                    "fit_max_abs_residual")
            }
            prov = {
                str(key)[len("fit_"):]: head.attrs[key]
                for key in head.attrs if str(key).startswith("fit_")
                and str(key) not in diags
            }
        return str(led["w_grid_hash"]), src_u, mod, gh, occ_st, diags, prov

    (ledger_grid_hash, source_unit, model, grid_hash,
     occupation_stamps, diagnostics, provenance) = rank0_read_payload(
        str(src), stage="restart.read_head_fit/meta",
        read=_read_head_meta, mesh=mesh_xy)
    if str(grid_hash) != ledger_grid_hash:
        raise ValueError("scalar-head/body MPA grid hashes differ")
    if str(model) not in _HEAD_FIT_MODELS:
        raise ValueError(
            f"read_head_fit_collective: stored head model {model!r} is not "
            f"one of {_HEAD_FIT_MODELS}; a consumer must not silently "
            "interpret an unknown fitting protocol")
    condition_limit = float(provenance.get(
        "condition_max_allowed", np.inf))
    backward_limit = float(provenance.get(
        "backward_error_max_allowed", np.inf))
    if diagnostics["fit_condition"] > condition_limit:
        raise ValueError("scalar-head MPA fit exceeds its condition gate")
    if diagnostics["fit_backward_error"] > backward_limit:
        raise ValueError("scalar-head MPA fit exceeds its backward-error gate")

    prefix = MPA_HEAD_SUFFIX + "/"
    with SlabIO(src, mode="r", mesh=mesh_xy) as io:
        z = io.read_small(prefix + "sample_z", dtype=np.complex128)
        wc = io.read_small(prefix + "sample_Wc", dtype=np.complex128)
        poles = io.read_small(prefix + "Omega_p", dtype=np.complex128)
        residues = io.read_small(prefix + "B_p", dtype=np.complex128)
    z = np.asarray(z, dtype=np.complex128)
    wc = np.asarray(wc, dtype=np.complex128)
    poles = np.asarray(poles, dtype=np.complex128)
    residues = np.asarray(residues, dtype=np.complex128)
    if z.shape != wc.shape or poles.shape != residues.shape:
        raise ValueError("collective scalar-head payload has inconsistent shapes")
    if not all(np.all(np.isfinite(x)) for x in (z, wc, poles, residues)):
        raise ValueError("collective scalar-head payload is not finite")
    if to_unit is not None:
        # THE SHARED HELPER, not a second copy of the same policy: it
        # refuses an undeclared unit by NAME and prints both spellings,
        # where the inline version said only that the conversion was
        # "unsupported" (audit §E.3 item 12).
        scale = _unit_scale(source_unit, to_unit, "read_head_fit_collective")
        z, poles, residues = z * scale, poles * scale, residues * scale
        source_unit = str(to_unit)
    return {
        "sample_z": z,
        "sample_Wc": wc,
        "Omega_p": poles,
        "B_p": residues,
        "units": {
            "frequency": source_unit,
            "Wc": "a.u.",
            "residue": f"{source_unit}*a.u.",
        },
        "diagnostics": diagnostics,
        "provenance": provenance,
        # The pinned imaginary-axis moment sum B/Omega^2 (Ry^-1 * a.u.); None
        # on a head with no rule (off, BGW finite-q0, ladder) or a store
        # written before the rule.
        "moment_m1": (None if "moment_m1" not in provenance
                      else complex(provenance["moment_m1"])),
        "model": model,
        "occupation_stamps": occupation_stamps,
        "ready": True,
    }


def open_w_column_reader(src, *, mesh_xy, headers):
    """Open the persistent source reader for one fit checkpoint epoch."""
    return WColumnReader(src, mesh_xy=mesh_xy, headers=headers)


class WColumnReader:
    """ONE collective source handle for one bounded fit epoch.

    A fit block still performs one H5Dread per sample component and retains
    exactly one budgeted all-frequency column tile per component.  What this
    object removes is file/dataset discovery churn: the source is opened once
    for the epoch, not once for every ``(q, column)`` block.  At the scalar Bi
    geometry that changes 1,105 source opens to 35 without changing the 1,105
    H5Dreads, their selections, the fit algebra, or device memory.

    ``headers`` is explicit because production authenticates both positive
    and optional negative components before collective I/O begins.  Keeping
    those already-closed serial reads outside this lifetime also prevents an
    h5py metadata open from appearing while the collective handle is live.
    Multiple names share this ONE handle, so ordered fitting reads W(z) and
    W(-z) without independently reopening their common source.

    COLLECTIVE over ``mesh_xy``.  Every rank must construct, read in the same
    order, and close.  Use the context-manager spelling; :meth:`read` refuses
    after close rather than silently reviving a handle whose lifetime would
    no longer be visible in the driver.
    """

    def __init__(self, src, *, mesh_xy, headers):
        if mesh_xy is None:
            raise ValueError(
                "WColumnReader requires mesh_xy: its source handle is "
                "collective")
        rows = {str(name): dict(header)
                for name, header in dict(headers).items()}
        if not rows:
            raise ValueError(
                "WColumnReader requires at least one authenticated header")
        self.src = os.fspath(src)
        self.mesh_xy = mesh_xy
        self.headers = rows
        self.h5d_reads = 0
        from file_io.slab_io import SlabIO
        self._io = SlabIO(self.src, mode="r", mesh=mesh_xy)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        io, self._io = getattr(self, "_io", None), None
        if io is not None:
            io.close()

    def read(
        self,
        name,
        q,
        mu_cols,
        *,
        n_cols_buffer,
        tile_bytes=None,
    ):
        """Read one contiguous column tile through the live handle."""
        from file_io.mpa_store import (
            _column_span,
            _validate_column_request,
        )
        from jax.sharding import PartitionSpec as P

        from file_io.slab_io import mesh_divisible_shape

        if self._io is None:
            raise ValueError(
                "WColumnReader.read after close(): open a new epoch reader")
        key = str(name)
        if key not in self.headers:
            raise KeyError(
                f"WColumnReader has no authenticated header for {key!r}; "
                f"available={sorted(self.headers)}")
        header = self.headers[key]
        n_mu = int(header["n_mu"])
        n_omega = int(header["n_omega"])
        iq, cols, budget = _validate_column_request(
            header, q, mu_cols, tile_bytes,
            f"WColumnReader.read({key!r})")
        lo, _, sel = _column_span(cols)
        if sel is not None:
            raise ValueError(
                "WColumnReader.read requires one contiguous column range; "
                "the production fit schedule emits contiguous blocks")
        width = int(n_cols_buffer)
        if width < int(cols.size) or width > budget:
            raise ValueError(
                f"WColumnReader.read: n_cols_buffer={width}, actual "
                f"width={int(cols.size)}, budget={budget}; require "
                "actual <= buffer <= budget")

        spec = P(None, None, ("x", "y"), None)
        shape = mesh_divisible_shape(
            (n_omega, 1, n_mu, width), self.mesh_xy, spec)
        block = self._io.read_slab(
            key, shape=shape, offset=(0, iq, 0, lo),
            valid_shape=(n_omega, 1, n_mu, int(cols.size)),
            partition_spec=spec)
        self.h5d_reads += 1
        return block


def read_w_columns_collective(
    src,
    name,
    q,
    mu_cols,
    *,
    mesh_xy,
    n_cols_buffer,
    tile_bytes=None,
    header=None,
):
    """One-shot collective read of an all-frequency column tile.

    The returned array is ``(n_omega, 1, n_mu_padded, n_cols_buffer)``
    with ``P(None, None, ('x', 'y'), None)``.  The singleton is the stored
    q axis; retaining it makes the SlabIO offset and the fit-store write
    geometry identical.  A short final column block is zero-filled to the
    fixed buffer width and ``valid_shape`` prevents those zeros from reading
    bytes belonging to the next block.  This is the surgical single-read
    entry point; a scheduled fit must use :class:`WColumnReader` so its epoch does
    not reopen the same source once per column block.
    """
    hdr = read_w_header(src, name) if header is None else header
    with WColumnReader(
            src, mesh_xy=mesh_xy, headers={name: hdr}) as reader:
        return reader.read(
            name, q, mu_cols, n_cols_buffer=n_cols_buffer,
            tile_bytes=tile_bytes)


def read_w_tables(src, name, *, mode="r"):
    """The stored unfold tables — ``qirr_store.read_tables``, unchanged.

    Re-exported rather than reimplemented, and named here so a caller
    reading a v2 file does not have to know which module owns the table
    group.  They are ω-INDEPENDENT: one set for the whole frequency
    axis, because the symmetry operation acts on (q, μ, ν).

    THROUGH :func:`_h5`, and that is the whole content of this wrapper.
    ``qirr_store.read_tables`` opens h5py itself, so forwarding ``src``
    to it was an h5py open the ownership registry could not see — the one
    blind spot in this module's one-owner invariant, and not a rare one:
    it runs on EVERY RANK in production (``gw/mpa/fit_driver.py``'s
    unfold-table read).  The entry point takes the open and hands the already-open
    group on, so the format layer still owns the reading and the registry
    still owns the counting (audit §E.3 item 2).
    """
    from file_io.mpa_store import (
        _h5,
        _qs,
    )
    with _h5(src, mode) as grp:
        return _qs().read_tables(grp, name)


def read_w_header(src, name, *, mode="r"):
    """Everything the file CLAIMS about ``name``, reading no tensor data.

    Returns a plain dict with these keys, every one of which some reader
    below indexes by name: ``format_version``, ``freq_axis``, ``n_omega``,
    ``omega`` ``(n_omega,)`` complex128, ``omega_line`` ``(n_omega,)``
    int32, ``omega_units``, ``sampling``, ``grid_hash``, ``data_ready``
    ``(n_omega,)`` bool, ``n_ready``, ``q_storage``, ``n_q_on_disk``,
    ``n_q_full``, ``n_mu``, ``n_rmu_logical``, ``centroid_hash``,
    ``table_hash``, ``closure_verdict``, ``provenance``.

    Rank-local and serial, but called on every rank from three collective
    functions — a collective caller must invoke it uniformly.  ``src`` is a
    path (this call's ``_h5`` owns the handle) or an already-open group (the
    caller owns it, and ``mode`` is then IGNORED by ``QirrDest``: the
    parameter looks live and is not).

    Every cross-check the format owns runs here,
    so a caller that got a header back has already been told the file is
    self-consistent, and every reader below calls this first rather than
    repeating the checks — one implementation of "what does this file
    say", because a second one is how a reader ends up disagreeing with
    the format about what it is holding.
    """
    from file_io.mpa_store import (
        QIRR_FORMAT_VERSION_FREQ,
        _FREQ_ATTR,
        _MPA_OWNED_ATTRS,
        _SAMPLING_ORDER,
        _canonical_sampling,
        _h5,
        _open_w,
        _qs,
        _refuse_unless_rank_matches_version,
        omega_grid_digest,
    )
    qs = _qs()
    with _h5(src, mode) as grp:
        ds, mgrp = _open_w(grp, name)
        version = _refuse_unless_rank_matches_version(ds, name)
        if version != QIRR_FORMAT_VERSION_FREQ:
            raise ValueError(
                f"mpa_store: {name!r} is format version {version}; the "
                f"frequency-resolved readers are version "
                f"{QIRR_FORMAT_VERSION_FREQ}.  Use "
                f"qirr_store.read_tensor for a version-1 tensor.")

        # THE PARTIAL-STAMP REFUSAL, version 2's half.  The rank check
        # above settles which format this is; this settles whether the
        # format's own record is whole.  Named rather than left to a
        # KeyError deep in the read, because "which attr is missing" is
        # the question a half-written file raises and a traceback
        # through ``ds.attrs[...]`` answers it one attr at a time.
        absent = [a for a in _MPA_OWNED_ATTRS if a not in ds.attrs]
        if absent:
            raise ValueError(
                f"mpa_store: {name!r} is a version "
                f"{QIRR_FORMAT_VERSION_FREQ} tensor missing {absent}.  "
                f"A half-stamped file is refused rather than read: the "
                f"missing half is the sampling protocol, which is what "
                f"says what the ω values MEAN, and a fit against "
                f"abscissae nobody can characterise is a fit nobody can "
                f"reproduce or extend.")

        n_omega = int(ds.shape[0])
        stamped_n = int(ds.attrs["mpa_n_omega"])
        if stamped_n != n_omega:
            raise ValueError(
                f"mpa_store: {name!r} stamps mpa_n_omega={stamped_n} but "
                f"its leading axis is {n_omega}.  The SHAPE is the "
                f"primary discriminant and the attr is its cross-check, "
                f"so a disagreement is a refusal and not a preference.")

        omega = mgrp["omega"][()]
        line = mgrp["omega_line"][()]
        ready = np.asarray(mgrp["data_ready"][()], dtype=bool)
        for label, arr in (("omega", omega), ("omega_line", line),
                           ("data_ready", ready)):
            if int(np.asarray(arr).shape[0]) != n_omega:
                raise ValueError(
                    f"mpa_store: {name!r} has {n_omega} frequency slabs "
                    f"but its {label} is length "
                    f"{int(np.asarray(arr).shape[0])}.  Each of these is "
                    f"one entry per slab; a short one cannot address "
                    f"every slab and a long one addresses slabs that do "
                    f"not exist.")

        # THE SAMPLING ATTRS, through :data:`_SAMPLING_ORDER` and back
        # through ``_canonical_sampling`` — the same coercions the stamp
        # used, run by the one function that owns them.  (The digest
        # check below already re-canonicalises, so this adds no check
        # that did not run before; it only runs one call earlier.)
        sampling, _ = _canonical_sampling({
            key: (qs.qirr_attr_str(ds, "mpa_" + key) if key == "protocol"
                  else ds.attrs["mpa_" + key])
            for key in _SAMPLING_ORDER})
        recomputed = omega_grid_digest(omega, line, sampling)
        stamped_hash = qs.qirr_attr_str(ds, "mpa_grid_hash")
        if stamped_hash != recomputed:
            raise ValueError(
                f"mpa_store: {name!r} ω-grid hash mismatch.  Stamped "
                f"{stamped_hash}, the grid and protocol on disk hash to "
                f"{recomputed}.  The sampling points are not the ones "
                f"this tensor was evaluated at, so every pole fitted "
                f"from it would be fitted against the wrong abscissae.")

        scalar_ready = ds.attrs.get("qirr_data_ready", None)
        if scalar_ready is not None and bool(scalar_ready) != bool(
                ready.all()):
            raise ValueError(
                f"mpa_store: {name!r} stamps qirr_data_ready="
                f"{bool(scalar_ready)} but its per-frequency ledger has "
                f"{int(ready.sum())} of {n_omega} slabs ready.  The "
                f"scalar is the CONSERVATIVE summary any version-1 "
                f"reader will honour, so it must be all(ledger); a "
                f"disagreement is a file claiming readiness it cannot "
                f"support.")

        # The q_irr half: tables, digest, shape-vs-attr — the landed
        # checks, run against the PER-FREQUENCY extents.
        tables = qs.read_tables(grp, name)
        can = tables.canonical()
        if can.digest() != qs.qirr_attr_str(ds, "qirr_table_hash"):
            raise ValueError(
                f"mpa_store: {name!r} table hash mismatch.  The unfold "
                f"tables are not the ones this tensor was written "
                f"against, so every q it reconstructs — at every ω — "
                f"would be a permutation of the wrong centroids.")
        n_q_on_disk = int(ds.shape[1])
        n_mu = int(ds.shape[3])
        shape_says = qs.validate_qirr_tables(can, n_q_on_disk, n_mu)
        attr_says = qs.qirr_attr_str(ds, "q_storage")
        if attr_says != shape_says:
            raise ValueError(
                f"mpa_store: {name!r} shape says q_storage="
                f"{shape_says!r} ({n_q_on_disk} q rows per frequency "
                f"against {can.n_q_full} full-BZ rows in the tables) but "
                f"the attr says {attr_says!r}.  The SHAPE is the primary "
                f"discriminant and the attr is its cross-check, so a "
                f"disagreement is a refusal.")

        prov = {k[len("prov_"):]: v for k, v in ds.attrs.items()
                if str(k).startswith("prov_")}
        sampling_extra = {
            str(k)[len("mpa_prov_"):]: v for k, v in ds.attrs.items()
            if str(k).startswith("mpa_prov_")}
        for key in ("qirr_generator_commit", "qirr_written_utc",
                    "qirr_writer", "mpa_writer"):
            if key in ds.attrs:
                prov[key] = qs.qirr_attr_str(ds, key)
        return {
            "format_version": version,
            "freq_axis": qs.qirr_attr_str(ds, _FREQ_ATTR),
            "n_omega": n_omega,
            "omega": omega,
            "omega_line": line,
            "omega_units": qs.qirr_attr_str(ds, "mpa_omega_units"),
            "sampling": sampling,
            "grid_hash": recomputed,
            "data_ready": ready,
            "n_ready": int(ready.sum()),
            "q_storage": shape_says,
            "n_q_on_disk": n_q_on_disk,
            "n_q_full": can.n_q_full,
            "n_mu": n_mu,
            "dtype": np.dtype(ds.dtype),
            "n_rmu_logical": int(ds.attrs["qirr_n_rmu_logical"]),
            "centroid_hash": qs.qirr_attr_str(ds, "qirr_centroid_hash"),
            "table_hash": can.digest(),
            "closure_verdict": qs.qirr_attr_str(ds, "qirr_closure_verdict"),
            "provenance": prov,
            "sampling_extra": sampling_extra,
        }


def read_w_slab_collective(
    src,
    name,
    i_omega,
    *,
    mesh_xy,
    require_ready=True,
):
    """Read one frequency slab directly into ``P(None,'x','y')``.

    This is the inverse of :func:`write_w_slab_collective`: the file keeps
    the logical centroid extent, SlabIO pads only the two distributed axes,
    and no rank materializes the complete ``(q,mu,nu)`` slab.  The routine
    is valid for any MPA frequency tensor with this layout (in particular
    both ``chi(z)`` and ``Wc(z)``); the historical ``W`` in its name denotes
    the on-disk format, not an extra transport.

    COLLECTIVE over ``mesh_xy``: every rank calls it, in the same order,
    for the same ``i_omega``.  ``src`` must be a PATH (SlabIO).

    RETURNS ``(slab, header)``.  ``slab`` is
    ``(n_q_on_disk, n_mu_padded, n_mu_padded)`` complex128 — the μ extent
    is the canonical ``runtime.padding.padded_mu_extent`` round-up, NOT
    ``header['n_mu']`` and not the weaker per-axis SlabIO round-up.  The
    4-D read is issued at ``P(None, None, 'x', 'y')`` and the returned 3-D
    array therefore carries ``P(None, 'x', 'y')``; that is inferred from the
    leading index, not asserted on the way out.  ``header`` is
    :func:`read_w_header`'s dict, read with h5py on every rank BEFORE the
    collective handle opens (read-only on both stacks, which the one-owner
    registry allows and counts).
    """
    from jax.sharding import PartitionSpec as P
    from file_io.slab_io import SlabIO
    from runtime.padding import padded_mu_extent

    header = read_w_header(src, name)
    i = int(i_omega)
    if not 0 <= i < header["n_omega"]:
        raise IndexError(
            f"read_w_slab_collective: frequency index {i} is outside "
            f"[0,{header['n_omega']}) for {name!r}")
    if require_ready and not bool(header["data_ready"][i]):
        raise ValueError(
            f"read_w_slab_collective: {name!r} slab {i} is allocated but "
            "not ready")

    logical = (1, header["n_q_on_disk"], header["n_mu"], header["n_mu"])
    spec = P(None, None, "x", "y")
    # Both μ axes belong to one canonical in-memory carrier.  Padding each
    # axis only by its own mesh side is legal for this SlabIO read but is not
    # sufficient for downstream product-face/all-to-all consumers.  In
    # particular, P=36 and n_mu=2070 would otherwise reload χ at 2070 while
    # V is correctly carried at padded_mu_extent(2070, 36) == 2088.
    n_mu_padded = int(padded_mu_extent(header["n_mu"], mesh_xy))
    shape = (1, header["n_q_on_disk"], n_mu_padded, n_mu_padded)
    with SlabIO(src, mode="r", mesh=mesh_xy) as io:
        slab = io.read_slab(
            name, shape=shape, offset=(i, 0, 0, 0),
            valid_shape=logical, partition_spec=spec)
    return slab[0], header


def read_occupation_stamps(src, *, mode="r"):
    """Return the fit store's occupation stamps, or None if unstamped."""
    from file_io.mpa_store import (
        _OCC_STAMP_ORDER,
        _h5,
        _qs,
    )
    qs = _qs()
    with _h5(src, mode) as grp:
        if ("mpa_" + _OCC_STAMP_ORDER[0]) not in grp.attrs:
            return None
        return {
            "occ_hash": qs.qirr_attr_str(grp, "mpa_occ_hash"),
            "mu_ry": float(grp.attrs["mpa_mu_ry"]),
            "smearing_family": qs.qirr_attr_str(grp, "mpa_smearing_family"),
            "smearing_width_ry": float(grp.attrs["mpa_smearing_width_ry"]),
            "occ_nelec": float(grp.attrs["mpa_occ_nelec"]),
        }


def _fix_sphere_wrap(zx):
    """(reference ``_fix_sphere_wrap``) Half-boundary wrap disambiguation:
    per q, among the ±1/2 sign candidates keep the one whose sphere fits
    max|q+G|² ≤ cutoff.  No-op on grids without half components."""
    changed = 0
    for q in range(zx["nq"]):
        base = zx["qfr_raw"][q] - np.round(zx["qfr_raw"][q])
        cands = [[]]
        for c in range(3):
            opts = [0.5, -0.5] if abs(abs(base[c]) - 0.5) < 1e-9 else [base[c]]
            cands = [cc + [o] for cc in cands for o in opts]
        n = int(zx["ngk"][q])
        G = zx["gvec"][q][:, :n].astype(np.float64)
        best, bestm = None, None
        for cc in cands:
            qc = np.asarray(cc)
            K = zx["bvec"].T @ (qc[:, None] + G)
            m = float(np.max(np.sum(K * K, axis=0)))
            if bestm is None or m < bestm:
                best, bestm = qc, m
        assert bestm <= zx["zeta_cutoff"] + 1e-9, \
            f"q={q}: no candidate wrap fits the stored sphere"
        if np.max(np.abs(best - zx["qfr"][q])) > 1e-12:
            changed += 1
        zx["qfr"][q] = best
    if changed:
        log.info(f"  [wrapfix] {changed} of {zx['nq']} q relabeled to the "
                 f"sphere-derived center")


def _zeta_parent_qpoints(restart_file, nq, kgrid):
    """Stored ζ parent labels from its paired interaction's authenticated tables.

    The copied WFN header names stored k rows, which need not be the q-IBZ
    parents the ζ writer selected. Reading their prefix is not a q map.
    """
    from symmetry_maps import read_tensor, read_tables
    _, header = read_tensor(restart_file, "V_qmunu", metadata_only=True)
    if header.table_hash is None:
        raise ValueError("GATE vq_zeta_q_labels: IBZ ζ needs the paired V q-star tables")
    tables = read_tables(restart_file, "V_qmunu")
    q = np.asarray(tables.q_irr_frac, dtype=np.float64)
    if (q.shape != (int(nq), 3)
            or int(tables.n_q_full) != int(np.prod(kgrid))):
        raise ValueError("GATE vq_zeta_q_labels: ζ parent extent/grid disagrees "
                         "with the paired V q-star tables")
    return np.array(q, copy=True)


def read_vq_payload(restart_file: str, zeta_file: str, *,
                     mesh: Mesh | None = None, log_fn=print, input_file=None,
                     require_slab: bool = True,
                     require_full_bz_zeta: bool = True,
                     include_interactions: bool = True) -> dict:
    """Load the coarse-grid ζ/ψ/tile data into a plain-dict bundle ``zx``.

    q-LABELING (the two wrap traps, KNOWN_SANDBOX_ERRORS 2026-07-17):
    ``zeta_q.h5 mf_header/kpoints/rk`` stores the UNWRAPPED QE list, while
    the stored ζ spheres are centred on the BGW-WRAPPED q (worth a measured
    155× on the physical interp ladder).  ``np.round`` is round-half-to-even,
    so components at exactly 1/2 need the sphere itself to pick the sign:
    keep the candidate wrap minimising max|q+G|² over the stored sphere
    (``_fix_sphere_wrap``).  Every downstream phase/kernel uses these
    wrapped labels.

    ``require_full_bz_zeta`` is true for the interpolation model, which reads
    every stored ζ tile.  The pure-refit caller sets it false: that route reads
    ζ metadata and the producer's solve provenance but reconstructs ζ(Q) from
    the canonical full-BZ WFN source, so an IBZ-only ζ file is sufficient.
    Those stored ζ parents are labeled by the paired V tensor's authenticated
    q-star table, not a prefix of the copied WFN k list. The same sphere/cutoff
    check applies after labeling; no ζ or interaction payload is read for it.

    ψ stays on the fully sharded centroid carrier. ``ZG`` remains a lazy
    sphere-tile transport; V/W are sharded full-q arrays for interpolation.
    A pure-refit caller sets ``include_interactions=False``: it consumes
    only ψ and ζ metadata here and already owns the stored certification V.
    Full real-space coordinate grids are not part of this payload.

    The zeta service owns its metadata and bounded tile transport. Static
    interactions and family wavefunctions use this module's canonical
    parent-face and q-star readers. The returned cache owns one zeta handle,
    released by the consuming VQ cache's close operation.

    The canonical ``ZetaLoader`` owns transport: a mesh opens SlabIO or
    refuses; without a mesh, only explicit local diagnostics are available.
    """
    from bse.vq_interp import (
        assert_slab_scope,
    )
    zx = {"restart_file": restart_file, "zeta_file": zeta_file}
    # ψ, ζ and the centroid coordinates on the mesh's centroid carrier: a logical count
    # that does not tile the mesh left every (μ, ν) face of vq_interp replicated. The
    # pad centroids are inert (zero ψ and ζ rows).
    zx.update(read_coarse_interactions(restart_file, input_file, mesh,
                                       include_interactions=include_interactions))
    from file_io.isdf_header import off_box_lattice
    from zeta_loader import probe_zeta_file
    probe_lat = probe_zeta_file(zeta_file).centroid_lattice
    if input_file is not None:
        from file_io.centroids import read_centroid_header
        from file_io.mf_header import read_mf_header
        from gw.gw_config import LorraxConfig
        _cfg_vq = LorraxConfig.from_input_file(input_file)
        _, _deck_lat = read_centroid_header(_cfg_vq.paths.centroids_file)
        zeta_lat = (None if _deck_lat is None
                    else off_box_lattice(_deck_lat, read_mf_header(zeta_file).fft_grid))
    else:
        zeta_lat = probe_lat
    zl = open_zeta(zeta_file, mesh=mesh, centroid_lattice=zeta_lat)
    zx["_zeta_loader"] = zl
    zx["ZG"] = _ZetaGTiles(zl, path=zeta_file,
                           mu_carrier=int(zx["psi"].shape[-1]))
    # ``ngk_per_q`` is ``isdf_header/ngk`` (the per-q ζ SPHERE size).
    # ``zl.ngk`` is a DIFFERENT array — ``mf_header/kpoints/ngk``, the
    # WFN's per-k G count, bound by ``bind_mf_attrs``.  Reading the wrong
    # one truncates every sphere silently.
    zx["gvec"] = np.asarray(zl.gvec_components).astype(np.int64)
    zx["ngk"] = np.asarray(zl.ngk_per_q).astype(int)
    fg = np.asarray(zl.fft_grid).astype(int)
    qraw = np.array(zl.kpoints, copy=True)
    zx["adot"] = np.asarray(zl.adot)
    blat = float(np.real(zl.blat))
    # BGW stores bvec in units of blat = 2π/alat; physical bohr⁻¹
    # (|bvec^T g|² in Ry) needs the blat factor (measured: 10.4%
    # makeVq-vs-disk residual without it).
    zx["bvec"] = np.asarray(zl.bvec) * blat
    zx["celvol"] = float(np.real(zl.cell_volume))
    rmu_idx = np.asarray(zl.r_mu_fft_idx).astype(int)
    if int(rmu_idx.shape[0]) != int(zx["n_mu_logical"]):
        raise ValueError("VQ restart and zeta metadata disagree on logical centroids")
    rmu_idx = np.pad(rmu_idx, ((0, int(zx["psi"].shape[-1]) - rmu_idx.shape[0]), (0, 0)))
    zx["zeta_cutoff"] = float(zl.zeta_cutoff_ry)
    ifmax = np.asarray(zl.ifmax)
    zx["nk"], zx["nb"], zx["ns"], zx["n_mu"] = zx["psi"].shape
    zx["nq"] = zx["ZG"].shape[0]
    zx["ngkmax"] = zx["ZG"].shape[2]
    zx["nx"], zx["ny"], zx["nz"] = [int(x) for x in fg]
    zx["n_rtot"] = zx["nx"] * zx["ny"] * zx["nz"]
    if require_full_bz_zeta and zx["nq"] != zx["nk"]:
        raise ValueError(
            f"vq_interp needs FULL-BZ zeta storage: zeta_q.h5 has nq={zx['nq']} "
            f"but the k-grid has nk={zx['nk']} (IBZ cascade active).  "
            f"Regenerate the fit with full-BZ zeta, or wait for the IBZ-zeta "
            f"unfold (deferred; must route through the one SymMaps sym-action).")
    if not require_full_bz_zeta and zx["nq"] != zx["nk"]:
        qraw = _zeta_parent_qpoints(restart_file, zx["nq"], zx["kgrid"])
        log_fn(
            f"  [vq_interp] pure refit accepts IBZ-only ζ metadata: "
            f"nq={zx['nq']}, full-BZ nk={zx['nk']}. Stored ZG is not read; "
            "the symmetry service supplies the full-BZ WFN source and the "
            "restart loader supplies unfolded V_qmunu for the on-grid gate.")
    # ── q LABELS FOR A FULL-BZ ζ WRITTEN FROM A SYMMETRY-REDUCED WFN ──────
    # ``mf_header`` is copied verbatim from the WFN, so ``kpoints/rk`` holds
    # the WFN's k-list — the IBZ when the mean-field run used symmetry.  The ζ
    # historical full-BZ ζ writer stored:
    # ``_bgw_wrap_q(sym.kvecs_asints) / kgrid`` (gw/isdf_fitting.py, the
    # ``q_irr_frac is None`` branch).  On the MoS2 4x4 deck that is 16 ζ tiles
    # against a 10-row ``rk``, and ``qraw[:nq]`` silently returned 10 rows —
    # surfacing three lines later as the misleading "duplicate k labels in rk
    # list" (job 7882499 cell exb64s).  Reconstruct the writer's own list.
    #
    # THIS IS NOT TAKEN ON TRUST.  ``run_gates`` rebuilds V from ζ at EVERY q
    # and compares it against the stored ``V_qmunu[q]`` at 5e-6
    # (``makeVq_vs_disk_Vqmunu_allq_max``).  A permuted or mis-wrapped q list
    # cannot pass that: each q's ζ would be checked against a different q's
    # stored tile.  That battery is opt-in (``sigma_freq_debug_output``): run
    # it once on a deck that takes this path.
    if qraw.shape[0] < zx["nq"]:
        _kg = np.asarray(zx["kgrid"], dtype=np.float64)
        _idx = np.stack(np.meshgrid(np.arange(_kg[0]), np.arange(_kg[1]),
                                    np.arange(_kg[2]), indexing="ij"),
                        axis=-1).reshape(-1, 3).astype(np.float64)
        _wrapped = np.where(_idx > _kg[None, :] / 2.0, _idx - _kg[None, :], _idx)
        qfull = _wrapped / _kg[None, :]
        # Necessary condition: every k the mean-field header DOES carry must
        # appear in the reconstruction (catches a transposed grid or the wrong
        # wrap convention, both of which would otherwise reach run_gates as a
        # confusing numerical failure).
        _have = {tuple(np.rint(v * _kg).astype(int) % _kg.astype(int))
                 for v in qfull}
        _missing = [tuple(np.rint(v * _kg).astype(int) % _kg.astype(int))
                    for v in qraw if tuple(np.rint(v * _kg).astype(int)
                                           % _kg.astype(int)) not in _have]
        if _missing:
            raise ValueError(
                f"reconstructed full-BZ q list does not contain "
                f"{len(_missing)} of the {qraw.shape[0]} mf_header k-points "
                f"(e.g. {_missing[0]}); the on-disk q ordering is not the "
                f"C-order wrapped {tuple(int(v) for v in zx['kgrid'])} grid "
                f"this reconstruction assumes.")
        log.info(f"  [vq_interp] zeta_q.h5 holds {zx['nq']} full-BZ q but "
                 f"mf_header/kpoints/rk has only {qraw.shape[0]} (the WFN is "
                 f"symmetry-reduced).  q labels reconstructed as the BGW-"
                 f"wrapped C-order {tuple(int(v) for v in zx['kgrid'])} grid; "
                 f"run_gates' per-q makeVq-vs-disk check (sigma_freq_debug_output) "
                 f"verifies it.")
        qraw = qfull
    if qraw.shape != (zx["nq"], 3):
        raise ValueError("GATE vq_zeta_q_labels: no exact stored ζ q-row labeling")
    zx["qfr_raw"] = qraw
    zx["qfr"] = zx["qfr_raw"] - np.round(zx["qfr_raw"])  # BGW-wrapped, pre half-fix
    kg = zx["kgrid"]
    zx["k_int"] = np.rint(zx["qfr_raw"] * kg[None, :]).astype(int) % kg[None, :]
    zx["k_lookup"] = {tuple(v): i for i, v in enumerate(zx["k_int"])}
    assert len(zx["k_lookup"]) == zx["nq"], "duplicate k labels in rk list"
    lat_vq = (np.asarray(zeta_lat, dtype=np.float64)
              if zeta_lat is not None
              else np.array([zx["nx"], zx["ny"], zx["nz"]], dtype=np.float64))
    zx["rmu_frac"] = rmu_idx / lat_vq[None, :]     # centroid frac coords s_μ
    zx["rmu_flat"] = ((rmu_idx[:, 0] * zx["ny"]) + rmu_idx[:, 1]) * zx["nz"] \
        + rmu_idx[:, 2]
    zx["nv"] = int(ifmax.ravel()[0])
    assert np.all(ifmax == zx["nv"]), "ifmax not uniform over k"
    _fix_sphere_wrap(zx)
    # SCOPE, before anything expensive.  The stamp is scalar metadata read
    # with serial h5py (safe on every rank, no SlabIO handle), and it is the
    # deck's own record of which Coulomb kernel built ``V_qmunu`` — the one
    # fact this module cannot derive from geometry.  NOT re-announced here:
    # ``bse_io`` already prints ``describe_coulomb_policy_stamp`` once per
    # driver run, and the row-23 log shows that line sitting one screen above
    # the gate failures it explained.  The stamp was never missing; nothing
    # READ it.  So the fix is a refusal that quotes it, not a second copy.
    from file_io import read_coulomb_policy_from_h5
    zx["policy"] = read_coulomb_policy_from_h5(restart_file)
    # ``require_slab=False`` is the REFIT caller, and it is not a bypass of
    # the scope check — it is the observation that the scope check is about a
    # part of this module the refit never touches.  Both slab-only facts
    # (:func:`slab_scope_violations`) are properties of the b26p long-range
    # MODEL and of ``v_slab_on_set``; the refit fits ζ at the target Q and
    # contracts it with the kernel :func:`make_v_on_set` hands it, which on a
    # bulk deck is the producer's own.  The check therefore moved to
    # ``build_vq_evaluator`` — the model build — rather than being weakened,
    # so an interp/both run on a bulk deck refuses exactly as loudly as
    # before, one call later and before anything expensive still.
    if require_slab:
        assert_slab_scope(zx["bvec"], qfr=zx["qfr"], policy=zx["policy"],
                          source=restart_file)
    return zx


def check_dipole_provenance(
    path, *, wfn, nval, ncond, nband,
    bispinor=None, skip_vnl=None, vnl_mode=None,
    wfn_fingerprint_binding=None,
    print_fn=print,
    hubbard=None,
) -> bool:
    """Does ``path`` match the WFN, window, and requested operator convention?

    Returns True only when a stamp exists AND agrees.  Disagreement goes
    through ``common.sanity.warn`` (the same channel
    ``gw.head_correction`` uses for its coverage check) so a strict run
    turns it into a refusal and a permissive one still prints loudly.
    A MISSING stamp is reported as such and returns False — an
    unstamped file predates this guard and cannot be vouched for.
    """
    from psp.get_dipole_mtxels import (
        WFN_FINGERPRINT_SCHEME,
        _DIPOLE_Q0_OPERATOR_SCHEME,
        _PROV_ATTRS,
        _prov_show,
        wfn_fingerprint,
    )
    from .dipole import prov_ne as _prov_ne
    from common import sanity
    from common.parallel_transport import fingerprint_from_binding

    from .dipole import require_dipole_format
    try:
        with open_h5_settled(str(path), "r", settle_s=GUARD_SETTLE_S) as h5:
            require_dipole_format(h5.attrs, dipole_path=path)
            attrs = {k: h5.attrs[k] for k in _PROV_ATTRS if k in h5.attrs}
            ncond_mismatch = (
                "prov_ncond" not in attrs
                or _prov_ne(attrs["prov_ncond"], int(ncond)))
            q0_ncond_ok, q0_ncond_detail = (False, "prov_ncond is absent")
            if ncond_mismatch and "prov_ncond" in attrs:
                q0_ncond_ok, q0_ncond_detail = _q0_ncond_coverage(
                    h5, wfn=wfn, ncond=ncond, nband=nband)
    except OSError as exc:
        print_fn(f"  [dipole provenance] cannot open {path} "
                 f"({type(exc).__name__}: {exc})")
        return False

    if "prov_wfn_sha256" not in attrs:
        print_fn(f"  [dipole provenance] {path} carries no provenance stamp "
                 f"(written before the guard existed).  Regenerate with "
                 f"`python -m psp.get_dipole_mtxels` to make it checkable.")
        return False

    got_scheme = attrs.get("prov_wfn_fingerprint_scheme")
    if isinstance(got_scheme, bytes):
        got_scheme = got_scheme.decode()
    fingerprint_checkable = got_scheme == WFN_FINGERPRINT_SCHEME
    if got_scheme is None:
        print_fn(
            "  [dipole provenance] the WFN fingerprint predates the "
            f"location-independent {WFN_FINGERPRINT_SCHEME!r} scheme and "
            "cannot be compared across checkouts; regenerate dipole.h5 with "
            "`python -m psp.get_dipole_mtxels` to make the WFN identity "
            "checkable.")
    elif not fingerprint_checkable:
        print_fn(
            "  [dipole provenance] the WFN fingerprint uses unsupported "
            f"scheme {got_scheme!r}, not {WFN_FINGERPRINT_SCHEME!r}; "
            "regenerate dipole.h5 with `python -m psp.get_dipole_mtxels` "
            "to make it checkable.")
    if not fingerprint_checkable:
        # This is an identity refusal, not evidence that any later field
        # differs.  Preserve that distinction: legacy-fingerprint tests and
        # users must not receive a fabricated DFT/window/operator mismatch
        # merely because a newly required field is also absent.
        return False

    # ``prov_nspinor`` rides the present-key filter below: a legacy file
    # that predates the stamp is accepted (same reading as every other
    # prov_* attr), while a STAMPED mismatch refuses — a dipole.h5 built
    # from an nspinor=1 WFN has the right shape for an nspinor=2 run of
    # the same crystal and vice versa (INVARIANTS row 3: representation).
    want = {"prov_nval": int(nval), "prov_ncond": int(ncond),
            "prov_nband": int(nband),
            "prov_q0_operator_scheme": _DIPOLE_Q0_OPERATOR_SCHEME}
    if fingerprint_checkable:
        want["prov_wfn_sha256"] = (
            wfn_fingerprint(wfn)
            if wfn_fingerprint_binding is None
            else fingerprint_from_binding(wfn_fingerprint_binding, wfn))
    optional = {
        "prov_bispinor": bispinor,
        "prov_skip_vnl": skip_vnl,
        "prov_vnl_mode": vnl_mode,
    }
    want.update({key: value for key, value in optional.items()
                 if value is not None})
    # An expected operator field that is absent is not a legacy default: it is
    # uncheckable provenance.  The caller choosing that convention must fail
    # closed instead of silently reading whichever operator made the file.
    bad = [(k, attrs.get(k, "<absent>"), v) for k, v in want.items()
           if (k != "prov_ncond" or not q0_ncond_ok)
           and (k not in attrs or _prov_ne(attrs[k], v))]
    # prov_nspinor: required-IF-PRESENT (the comment above this want dict
    # is the contract) — a legacy file that predates the stamp is accepted,
    # a stamped mismatch refuses.
    if "prov_nspinor" in attrs and _prov_ne(attrs["prov_nspinor"],
                                            int(wfn.nspinor)):
        bad.append(("prov_nspinor", attrs["prov_nspinor"],
                    int(wfn.nspinor)))
    # DFT+U: the expected stamp is 'none' or psp.hubbard_ops' JSON.  A file
    # without the stamp predates V_U and is exactly the 'none' operator.
    if hubbard is not None:
        got_hub = attrs.get("prov_hubbard", "none")
        if isinstance(got_hub, bytes):
            got_hub = got_hub.decode()
        if str(got_hub) != str(hubbard):
            bad.append(("prov_hubbard", got_hub, hubbard))
    if bad:
        detail = "; ".join(f"{k}: file={_prov_show(got)} run={_prov_show(exp)}"
                           for k, got, exp in bad)
        if ncond_mismatch and not q0_ncond_ok:
            detail += f"; q→0 coverage refusal: {q0_ncond_detail}"
        sanity.warn(
            f"{path} was generated from a DIFFERENT DFT solution, spin representation, band "
            f"window, or velocity/representation convention than this run "
            f"({detail}).  dipole.h5 has the right shape either way, so a "
            f"shape-only reader would not notice: the q→0 head S(ω), and "
            f"every Σ_SX/Σ_COH correction built from it, would be assembled "
            f"from incompatible velocity matrix elements.  "
            f"Regenerate it with `python -m psp.get_dipole_mtxels -i <deck>`.",
            print_fn=print_fn)
        return False

    if ncond_mismatch:
        print_fn(
            "  [dipole provenance] producer "
            f"ncond={int(np.asarray(attrs['prov_ncond']))} differs from run "
            f"ncond={int(ncond)}, accepted because {q0_ncond_detail}; the "
            "ordinary payload is the same full-square operator.")
    print_fn(
        f"  dipole.h5 provenance OK (WFN {want['prov_wfn_sha256'][:12]}…, "
        f"window nval={int(nval)} ncond={int(ncond)} nband={int(nband)}"
        + (f", bispinor={bool(bispinor)}" if bispinor is not None else "")
        + ")")
    return True


def _q0_ncond_coverage(h5, *, wfn, ncond, nband) -> tuple[bool, str]:
    """Can an ``ncond``-mismatched file represent the identical q→0 matrix?"""
    from psp.get_dipole_mtxels import (
        _resolve_dipole_nb_written,
    )
    expected = _resolve_dipole_nb_written(
        wfn, ncond=int(ncond), nband=int(nband))
    if "finite_q" in h5:
        return False, (
            "finite_q/ is present and its stored conduction axis is sized by "
            "the producer's ncond")

    problems = []
    if "prov_nb_written" not in h5.attrs:
        problems.append("prov_nb_written is absent")
    else:
        got = int(np.asarray(h5.attrs["prov_nb_written"]))
        producer_expected = _resolve_dipole_nb_written(
            wfn,
            ncond=int(np.asarray(h5.attrs["prov_ncond"])),
            nband=int(np.asarray(h5.attrs.get("prov_nband", nband))),
        )
        if got != producer_expected:
            problems.append(
                f"prov_nb_written: file={got} producer-resolved="
                f"{producer_expected}")
        if got != expected:
            problems.append(
                f"prov_nb_written: file={got} run-resolved={expected}")

    from .dipole import energy_extent
    velocity = None
    if "dipole_cart" not in h5:
        problems.append("dipole_cart is absent")
    else:
        velocity = tuple(int(v) for v in h5["dipole_cart"].shape)
        if len(velocity) != 4 or velocity[-2:] != (expected, expected):
            problems.append(
                f"dipole_cart shape={velocity}, expected square band axes "
                f"({expected},{expected})")
    energies = energy_extent(h5)
    if energies is None:
        problems.append("band_energies (or a legacy deltaE) is absent")
    elif len(energies) != 2 or energies[-1] != expected:
        problems.append(
            f"band energy extent (nk, nb)={energies}, expected nb={expected}")
    elif velocity is not None and len(velocity) >= 2 \
            and velocity[1] != energies[0]:
        problems.append(
            "dipole_cart and the band energies carry different k extents "
            f"({velocity[1]} versus {energies[0]})")

    return not problems, ("; ".join(problems) if problems
                          else f"identical q→0 extent {expected}")


def read_bgw_eqp(eqp_file: str):
	"""Read a BerkeleyGW ``eqp{0,1}.dat`` — the inverse of :func:`write_bgw_eqp`.

	Returns ``(kpts_irr (nk, 3), e_dft (nk, nb), e_qp (nk, nb),
	band_offset)``; the energies are eV and the k-points are the CRYSTAL
	COORDINATES the block headers carry, on the irreducible wedge the
	writer emitted.

	``band_offset`` is the 0-BASED ABSOLUTE index of column 0, recovered
	from the file's own 1-based ``iband`` labels — the inverse of
	:func:`write_bgw_eqp`'s ``band_offset``.  It is returned rather than
	dropped because a consumer slicing an absolute band window
	(``bandstructure.htransform``) cannot place these columns without it,
	and the previous reader discarded it, which is why that consumer grew
	a second eqp parser instead of using this one.

	The canonical parser is shared by every GW/BSE band consumer.

	Ragged band counts are tolerated (short blocks are NaN-padded to the
	widest), because a caller slicing a band window must be able to see
	which states are absent rather than read a zero.
	"""
	kpts: list[list[float]] = []
	e_dft_blocks: list[list[float]] = []
	e_qp_blocks: list[list[float]] = []
	first_band: int | None = None

	with open(eqp_file) as f:
		while True:
			header = f.readline()
			if not header:
				break
			stripped = header.strip()
			if not stripped:
				break
			if stripped.startswith("#"):
				continue
			parts = header.split()
			if len(parts) < 4:
				break
			kpts.append([float(parts[0]), float(parts[1]), float(parts[2])])
			n_bands = int(parts[3])

			e_dft_k, e_qp_k = [], []
			for _ in range(n_bands):
				row = f.readline()
				# (2i8, 2f15.9): ispin, iband (1-based ABSOLUTE), E_DFT, E_QP,
				# read by COLUMN as BerkeleyGW does.  A value such as
				# -1031.650469281 fills its 15 columns and fuses with the
				# field before it; text past column 46 (the root file's Z*,
				# Gamma*, status) is not a BGW field.
				if first_band is None:
					first_band = int(row[8:16])
				e_dft_k.append(float(row[16:31]))
				e_qp_k.append(float(row[31:46]))
			e_dft_blocks.append(e_dft_k)
			e_qp_blocks.append(e_qp_k)

	if not kpts:
		raise ValueError(
			f"no k-point blocks parsed from {os.path.basename(eqp_file)} — "
			f"expected the BerkeleyGW eqp layout this module writes "
			f"(a '(3f13.9,i8)' k header, then that many '(2i8,2f15.9)' rows)")

	max_band = max(len(b) for b in e_dft_blocks)
	n_kpts = len(kpts)
	e_dft = np.full((n_kpts, max_band), np.nan)
	e_qp = np.full((n_kpts, max_band), np.nan)
	for i in range(n_kpts):
		nb = len(e_dft_blocks[i])
		e_dft[i, :nb] = e_dft_blocks[i]
		e_qp[i, :nb] = e_qp_blocks[i]
	return np.array(kpts), e_dft, e_qp, int(first_band) - 1


def read_eqp_energies(eqp_file: str, sym, band_window: tuple[int, int]) -> jax.Array:
    """Full-BZ QP energies from a BerkeleyGW ``eqp{0,1}.dat``.

    Reads the BerkeleyGW-columnar eqp file — the crystal coordinate in each
    block header, energies in eV — and returns ``(nb, nk_full)`` in RYDBERG
    over ``band_window``, which is what this module's DFT path returns.

    TWO FILE FORMS, ONE PLACEMENT.  The wedge LORRAX's GW writes (one block
    per ``wfn.kpoints`` entry: the FILE wedge, which is what BerkeleyGW means
    by the IBZ) is unfolded through ``symmetry_maps``; a full-zone file (a
    block for every full-BZ k) gives every k its own block.  Both go through
    :func:`_eqp_on_full_bz`, the BSE reader's helper, which also refuses
    star-asymmetric QP shifts (``GATE eqp_star_spread``, measured against
    the file's own E_DFT column).  This reader used to unfold every file
    from star representatives, so on a full-zone WFN it kept one block per
    star and discarded the rest.

    WHAT THIS REPLACED, AND WHY.  It used to require a PRE-UNFOLDED
    full-BZ text file (``nk == sym.nk_tot``, refused otherwise) whose
    ``k-point N:`` blocks it paired to full-BZ k BY POSITION, with no
    coordinate ever read.  Nothing in the tree wrote that file: it came
    from an out-of-tree ``make_eqp_htformat.py`` that joined
    ``eqp_g0w0.dat`` against ``eqp1.dat`` to do the unfold by hand.  The
    wedge file is now read directly and the service does the unfold; a
    full-zone file is matched by coordinate, never by position.

    A wedge file's block coordinates are CHECKED against the deck's own
    wedge (``sym.unfolded_kpts[sym.kirr_fullids]``) rather than trusted — a
    file from another deck, or in another order, is refused here instead
    of producing a quasiparticle bandstructure with the energies on the
    wrong k.
    """
    start, end = int(band_window[0]), int(band_window[1])
    nb = int(max(0, end - start))
    if nb == 0:
        raise ValueError("Empty band window requested for EQP override")

    kpts_file, _e_dft_ev, e_qp_ev, band_offset = read_bgw_eqp(eqp_file)
    nk_file, nb_file = e_qp_ev.shape

    # ---- a wedge file must be THIS deck's wedge, in the wedge's order ---
    # (a full-zone file is matched by coordinate in ``_eqp_on_full_bz``)
    if nk_file < int(sym.nk_tot):
        kirr = np.asarray(sym.unfolded_kpts, dtype=np.float64)[
            np.asarray(sym.kirr_fullids, dtype=np.int64)]
        if nk_file != kirr.shape[0]:
            raise ValueError(
                f"{os.path.basename(eqp_file)} holds {nk_file} k-blocks but "
                f"this deck's irreducible wedge has {kirr.shape[0]} (full BZ "
                f"{int(sym.nk_tot)}).  This reader takes the wedge file "
                f"LORRAX's GW writes, or a full-zone file with a block for "
                f"every full-BZ k.")
        # Written by ``%13.9f``, so equality is to that many places; the
        # comparison is modulo a lattice vector because either side may carry
        # a k in a different periodic image.
        dk = np.asarray(kpts_file, dtype=np.float64) - kirr
        dk -= np.rint(dk)
        worst = float(np.max(np.abs(dk))) if dk.size else 0.0
        if worst > 1e-6:
            bad = int(np.argmax(np.max(np.abs(dk), axis=1)))
            raise ValueError(
                f"{os.path.basename(eqp_file)} block {bad} is at "
                f"{np.asarray(kpts_file)[bad].tolist()} but this deck's wedge "
                f"point {bad} is {kirr[bad].tolist()} (worst |Δk| = {worst:.2e} "
                f"over {nk_file} blocks).  The eqp file does not belong to this "
                f"wavefunction, or its k-order differs — either way its energies "
                f"would land on the wrong k.")

    # ---- absolute band window -> the file's columns ---------------------
    lo, hi = start - band_offset, end - band_offset
    if lo < 0 or hi > nb_file:
        raise ValueError(
            f"{os.path.basename(eqp_file)} covers absolute bands "
            f"[{band_offset}, {band_offset + nb_file}) but the requested "
            f"window is [{start}, {end}) — the eqp file does not span the "
            f"htransform sigma window.")
    window_ev = np.asarray(e_qp_ev)[:, lo:hi]
    if np.isnan(window_ev).any():
        n_missing = int(np.isnan(window_ev).sum())
        raise ValueError(
            f"{os.path.basename(eqp_file)} is missing {n_missing} of "
            f"{window_ev.size} (k, band) entries inside the requested window "
            f"[{start}, {end}) — a short block cannot be silently padded.")

    # ---- THE placement on the full BZ, star-gated -----------------------
    full_ev = np.asarray(_eqp_on_full_bz(sym, eqp_file, None))[:, lo:hi]
    if full_ev.shape[0] != int(sym.nk_tot):
        raise ValueError(
            f"placing {os.path.basename(eqp_file)} on the full BZ returned "
            f"{full_ev.shape[0]} k-points, expected {int(sym.nk_tot)}")

    # eV on disk (BGW convention); Ry is this module's internal unit.
    return jnp.asarray(full_ev.T / RYD_TO_EV, dtype=jnp.float64)


#: Largest spread, over every symmetry star and every DFT multiplet an eqp
#: file covers, of the multiplet-mean QP shift E_QP - E_DFT at the star's
#: members (eV).  A constant, not a deck key: a file above it is not a
#: star-symmetric QP spectrum.
EQP_STAR_SPREAD_TOL_EV = 1.0e-3


def _eqp_on_full_bz(sym, eqp_file: str, e_dft_full_ev: np.ndarray | None) -> np.ndarray:
    """A BerkeleyGW eqp file's QP energies on the full BZ, ``(nk_tot, nb)`` eV.

    The file is read in one of two forms, decided by its block count:

    - FULL ZONE, exactly ``nk_tot`` blocks: every full-BZ k
      (``sym.unfolded_kpts``) is matched to exactly one block by crystal
      coordinate modulo a reciprocal-lattice vector to 1e-6, the tolerance
      ``SymMaps`` matches the WFN's own k-points with (the headers are
      ``%13.9f``), so the block map is a bijection.  Every k takes its OWN
      block, as BerkeleyGW reads the file.  Unfolding such a file from its
      star representatives instead discarded the other members' blocks (483
      of 512 on Si 8³).  A file with MORE blocks refuses (``GATE
      eqp_full_zone_count``): BerkeleyGW ignores extra blocks, but here they
      mean a file from another k grid (Si 8³'s 512 blocks matched every k of
      a Si 4³ deck).
    - FILE WEDGE, ``sym.nk_red`` blocks (one per ``wfn.kpoints`` entry):
      unfolded through :func:`symmetry_maps.unfold_file_wedge_to_full_bz`.

    Either way the QP shifts about to be applied, ``E_QP - E_DFT`` with
    ``E_DFT = e_dft_full_ev`` ``(nk_tot, nb')``, must agree across every star
    of ``sym.irr_idx_k`` (``GATE eqp_star_spread``, tolerance
    :data:`EQP_STAR_SPREAD_TOL_EV`).  The gated quantity is the shift's MEAN
    over each DFT multiplet at each k (bands closer than
    ``common.band_degeneracy.DEGENERACY_TOL_RY``): Σ restricted to a
    symmetry multiplet is gauge-invariant only as a whole, so a producer's
    per-band diagonal may differ between star members inside a multiplet
    while its mean may not.  The per-band values are applied as given.  The
    band-by-band star spread and the largest spread inside one multiplet are
    printed (rank 0).  A multiplet that the file's top band cuts (visible
    when ``e_dft_full_ev`` has more bands than the file) is reported, not
    gated.  An entry missing on either side is a zero shift.

    The gate covers the bands both sides carry: ``min(nb, nb')`` for the BSE
    reader, every file band for :func:`read_eqp_energies` (``e_dft_full_ev =
    None``: the file's own E_DFT column, placed on the full BZ the same way),
    whose band window is cut afterwards.  On a wedge file the unfolded QP
    energies are star-constant, so the gate reads the star spread of
    ``e_dft_full_ev`` itself.
    """
    from common.band_degeneracy import DEGENERACY_TOL_RY
    from symmetry_maps import unfold_file_wedge_to_full_bz

    name = os.path.basename(eqp_file)
    kpts_file, _e_dft_file, e_qp_file, band_offset = read_bgw_eqp(eqp_file)
    nk_file = int(e_qp_file.shape[0])
    k_full = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    nk_tot = int(k_full.shape[0])

    if nk_file > nk_tot:
        raise ValueError(
            f"GATE eqp_full_zone_count: {name} holds {nk_file} k-blocks but "
            f"this deck's full BZ has {nk_tot} k, so {nk_file - nk_tot} blocks "
            f"would go unused.  A full-zone eqp file needs exactly one block "
            f"per full-BZ k; more blocks mean a file from another k grid.")
    if nk_file == nk_tot:
        # FULL ZONE: each full-BZ k's own block, found by coordinate.
        own = np.empty(nk_tot, dtype=np.int64)
        for ik, kpt in enumerate(k_full):
            dk = kpts_file - kpt
            dk -= np.rint(dk)
            hits = np.flatnonzero(np.max(np.abs(dk), axis=1) <= 1.0e-6)
            if hits.size != 1:
                raise ValueError(
                    f"{name} holds {nk_file} k-blocks, as many as this deck's "
                    f"full BZ, but full-BZ k {ik} {kpt.tolist()} matches "
                    f"{hits.size} of them (crystal coordinates mod G to "
                    f"1e-6).  A full-zone eqp file needs exactly one block for "
                    f"every k of this wavefunction's grid.")
            own[ik] = hits[0]
        e_qp_full = np.asarray(e_qp_file)[own]
        if e_dft_full_ev is None:
            e_dft_full_ev = np.asarray(_e_dft_file)[own]
    elif nk_file == int(sym.nk_red):
        # FILE WEDGE: the service's unfold.
        e_qp_full = np.asarray(unfold_file_wedge_to_full_bz(sym, e_qp_file))
        if e_dft_full_ev is None:
            e_dft_full_ev = np.asarray(
                unfold_file_wedge_to_full_bz(sym, _e_dft_file))
    else:
        raise ValueError(
            f"{name} holds {nk_file} k-blocks, but this deck's file wedge has "
            f"{int(sym.nk_red)} and its full BZ {nk_tot}.  The reader takes "
            f"either the wedge LORRAX's GW writes or exactly one block for "
            f"every full-BZ k.")

    # ---- the applied shifts must be star-symmetric ---------------------
    n = min(int(e_qp_full.shape[1]), int(np.shape(e_dft_full_ev)[1]))
    if n:
        qp = e_qp_full[:, :n]
        dft_all = np.asarray(e_dft_full_ev, dtype=np.float64)
        dft = dft_all[:, :n]
        shift = np.where(np.isnan(qp) | np.isnan(dft), 0.0, qp - dft)
        nk = shift.shape[0]
        # DFT multiplets at each k: label of each (k, band), and its members'
        # mean shift and spread of shifts.
        tol_deg_ev = DEGENERACY_TOL_RY * RYD_TO_EV
        mult = np.concatenate(
            [np.zeros((nk, 1), dtype=np.int64),
             np.cumsum(np.diff(dft, axis=1) > tol_deg_ev, axis=1)], axis=1)
        key = (np.arange(nk)[:, None] * n + mult).ravel()
        count = np.bincount(key, minlength=nk * n)
        mean = (np.bincount(key, weights=shift.ravel(), minlength=nk * n)
                / np.maximum(count, 1))[key].reshape(nk, n)
        top = np.full(nk * n, -np.inf)
        bot = np.full(nk * n, np.inf)
        np.maximum.at(top, key, shift.ravel())
        np.minimum.at(bot, key, shift.ravel())
        inside = (top - bot)[key].reshape(nk, n)
        # A multiplet the file's top band cuts is reported, not gated.
        cut = (np.abs(dft_all[:, n] - dft_all[:, n - 1]) <= tol_deg_ev
               if dft_all.shape[1] > n else np.zeros(nk, dtype=bool))
        gated = ~(cut[:, None] & (mult == mult[:, -1:]))

        labels = np.asarray(sym.irr_idx_k)
        order = np.argsort(labels, kind="stable")
        first = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0])

        def star_spread(a):
            return (np.maximum.reduceat(a[order], first, axis=0)
                    - np.minimum.reduceat(a[order], first, axis=0))

        spread = star_spread(np.where(gated, mean, 0.0))
        s, b = np.unravel_index(int(np.argmax(spread)), spread.shape)
        worst = float(spread[s, b])
        if worst > EQP_STAR_SPREAD_TOL_EV:
            members = np.split(order, first[1:])[s]
            k_hi = int(members[np.argmax(mean[members, b])])
            k_lo = int(members[np.argmin(mean[members, b])])
            in_mult = np.flatnonzero(mult[k_hi] == mult[k_hi, b])
            raise ValueError(
                f"GATE eqp_star_spread: {eqp_file}: the QP shift E_QP - E_DFT "
                f"of band {band_offset + b + 1} differs by {1e3 * worst:.3f} "
                f"meV across one symmetry star (mean over its DFT multiplet, "
                f"bands {band_offset + in_mult[0] + 1}-"
                f"{band_offset + in_mult[-1] + 1}): {mean[k_hi, b]:+.6f} eV at "
                f"full-BZ k {k_hi} {k_full[k_hi].tolist()}, "
                f"{mean[k_lo, b]:+.6f} eV at k {k_lo} "
                f"{k_full[k_lo].tolist()} (tolerance "
                f"{1e3 * EQP_STAR_SPREAD_TOL_EV:.1f} meV over every star and "
                f"multiplet).  Symmetry-equivalent k must carry the same QP "
                f"energies; regenerate the file star-symmetric.")
        kw, bw = np.unravel_index(int(np.argmax(inside)), inside.shape)
        in_mult = np.flatnonzero(mult[kw] == mult[kw, bw])
        log.debug(f"  [eqp] {name}: star spread of E_QP - E_DFT "
                  f"{1e3 * worst:.4f} meV over DFT-multiplet means (gate "
                  f"{1e3 * EQP_STAR_SPREAD_TOL_EV:.1f} meV), "
                  f"{1e3 * float(star_spread(shift).max()):.4f} meV band by "
                  f"band; largest spread inside one multiplet "
                  f"{1e3 * float(inside[kw, bw]):.4f} meV (k {int(kw)}, bands "
                  f"{band_offset + in_mult[0] + 1}-"
                  f"{band_offset + in_mult[-1] + 1})")
        if cut.any():
            log.warning(
                f"[eqp] {name}: band {band_offset + n} ends "
                f"inside a DFT multiplet at {int(cut.sum())} k; that "
                f"multiplet's star spread, "
                f"{1e3 * float(star_spread(np.where(gated, 0.0, mean)).max()):.4f}"
                f" meV, is reported and not gated.",
                extra=log_message("eqp_band_cuts_multiplet",
                                  found=("k points cutting a multiplet", f"{int(cut.sum())}")))
    return e_qp_full


def apply_eqp_corrections(
    enk_full: np.ndarray,
    eqp_file: str,
    input_file: str,
    ry_to_ev: float = 13.6056980659,
    *,
    state_artifact_path: str | None = None,
) -> np.ndarray:
    """Apply BGW ``eqp{0,1}.dat`` corrections to full-BZ DFT eigenvalues.

    ``eqp_file`` is either the IRREDUCIBLE WEDGE LORRAX's GW writes (one
    block per ``wfn.kpoints``, coordinates in the block header), unfolded to
    the full BZ through the symmetry service, or a FULL-ZONE file with a
    block for every full-BZ k, where every k takes its own block, as
    BerkeleyGW reads it.  :func:`_eqp_on_full_bz` owns both forms and
    refuses (``GATE eqp_star_spread``) QP shifts that differ across a
    symmetry star by more than :data:`EQP_STAR_SPREAD_TOL_EV`.

    ``input_file`` is REQUIRED.  It used to be optional, and passing
    ``None`` selected a second implementation that matched each full-BZ k
    to a wedge block by comparing MEAN-FIELD ENERGIES to 0.01 eV.  That
    was bespoke unfolding: it happened to be right because E_DFT is
    constant over a symmetry star, but two accidentally-degenerate stars
    alias, and the star it picks is then simply the wrong one — silently,
    with QP energies from another k inside what the caller believes is a
    quasiparticle calculation.  The heuristic existed only because the
    call site believed LORRAX wrote ``eqp1.dat`` on the full BZ and that
    the symmetry-map branch would therefore refuse; it does not and it
    does not (``gw_output.py`` subsets through ``kirr_to_kfull``).  Both
    the belief and the second implementation are gone: there is one path,
    and it asks the service.
    """
    from bse.bse_window import _parse_wfn_path
    if not input_file:
        raise ValueError(
            "apply_eqp_corrections requires input_file: placing the eqp "
            "file's k blocks on the full BZ needs this deck's symmetry "
            "tables.  It used to be optional, and omitting "
            "it selected a mean-field-energy nearest-match that silently "
            "took QP shifts from the wrong star whenever two stars were "
            "degenerate; that path is deleted rather than defaulted.")

    # Every public BSE eqp frontend (bse_jax, Haydock, Davidson, the direct
    # restart loader and exciton bands) reaches this one correction owner.
    # Refuse a second DFT-labelled ladder on a positively stamped QP WFN here
    # rather than relying on each CLI to remember the same content contract.
    from file_io.qp_wfn import refuse_conflicting_qp_state_sources
    refuse_conflicting_qp_state_sources(
        wfn_path=_parse_wfn_path(input_file), eqp_file=eqp_file,
        state_artifact_path=state_artifact_path,
        where="BSE diagonal-eqp state")

    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader

    nk_full, nb_full = enk_full.shape
    wfn = WfnLoader(_parse_wfn_path(input_file))
    sym = wfn.symmetry()
    if sym.nk_tot != nk_full:
        raise ValueError(
            f"apply_eqp_corrections: enk_full has {nk_full} k-points but the "
            f"deck's symmetry maps describe {sym.nk_tot} — the eigenvalues "
            f"and the WFN in {os.path.basename(input_file)} are not the same "
            f"k-grid.")

    e_qp_full_ev = _eqp_on_full_bz(sym, eqp_file, enk_full * ry_to_ev)

    # This consumer's band axis is already LOCAL to the deck's ``b0``
    # (``enk_full`` spans [b0, b4) and the eqp window starts at b0), so
    # column 0 lines up by construction and the file's absolute band offset
    # is not needed here.
    enk_qp = enk_full.copy()
    n_take = min(int(e_qp_full_ev.shape[1]), nb_full)
    block = np.asarray(e_qp_full_ev)[:, :n_take]
    have = ~np.isnan(block)
    # A band absent from the eqp file keeps its mean-field value; a band
    # present replaces it.  Ry in, Ry out.
    enk_qp[:, :n_take] = np.where(have, block / ry_to_ev, enk_qp[:, :n_take])
    return enk_qp


def read_kin_ion_full_bz(filename):
    """Return the canonical full-zone kinetic plus ionic Hamiltonian."""
    return read_full_bz_dataset(filename, "kin_ion")


def read_kin_ion_diagonal(
    h5_path: str,
    *,
    band_start: int,
    band_stop: int,
    rows=None,
    dataset: str = "kin_ion",
    tile: int = 256,
) -> np.ndarray:
    """Read ONLY the diagonal ``kin_ion[k, n, n]`` on ``[band_start, band_stop)``.

    Streams diagonal ``(tile, tile)`` HDF5 blocks for only the stored k-rows
    referenced by ``rows`` (or all stored rows when ``rows is None``) and
    unfolds through ``file_io.kin_ion._unfold_if_ibz``, avoiding loading the
    full ``O(nk * nb^2)`` matrix (307 GB at 10k bands).
    """
    from file_io.kin_ion import _unfold_if_ibz

    b0, b1 = int(band_start), int(band_stop)
    if b1 <= b0 or b0 < 0:
        raise ValueError(f"Invalid band slice [{b0}, {b1})")
    nb = b1 - b0
    step = max(1, min(int(tile), nb))
    with open_h5_settled(h5_path, "r") as h5:
        star = _read_star_map_from_handle(h5, dataset, path=h5_path)
        ds = h5[dataset]
        if ds.ndim != 3:
            raise ValueError(f"{dataset} dataset must be (nk, nb, nb); got {ds.shape}")
        nk_stored, nb_total, nb_total2 = (int(s) for s in ds.shape)
        if nb_total != nb_total2 or b1 > nb_total:
            raise ValueError(
                f"{dataset} shape {ds.shape} incompatible with band slice [{b0}, {b1})")
        if rows is None:
            k_need = np.arange(nk_stored, dtype=np.int64)
        else:
            row_idx = np.asarray(rows, dtype=np.int64)
            if star is None:
                k_need = np.unique(row_idx)
            else:
                k_need = np.unique(np.asarray(star[0], dtype=np.int64)[row_idx])
        diag_irr = np.zeros((nk_stored, nb), dtype=ds.dtype)
        for off in range(0, nb, step):
            w = min(step, nb - off)
            s0, s1 = b0 + off, b0 + off + w
            for k_row in k_need:
                blk = np.asarray(ds[int(k_row), s0:s1, s0:s1])
                diag_irr[int(k_row), off:off + w] = np.diagonal(blk)
    full_diag = np.asarray(_unfold_if_ibz(diag_irr, star))
    if rows is None:
        return full_diag
    return full_diag[np.asarray(rows, dtype=np.int64)]


def _read_isdf_group(f: h5py.File, centroid_lattice=None) -> IsdfHeader:
    from file_io.isdf_header import IsdfHeader, _GROUP, refuse_isdf_lattice
    g = f[_GROUP]
    # The lattice the centroid rows index, when it is not the FFT box
    # (file_io.isdf_header.write_centroid_coordinates).  Checked on every
    # read against the lattice the caller reads rows on.
    recorded = g['centroids'].attrs.get('centroid_lattice')
    if recorded is not None:
        recorded = tuple(int(v) for v in np.asarray(recorded).reshape(3))
    refuse_isdf_lattice(recorded, centroid_lattice, f.filename)
    # Legacy files predate the ``zeta_is_done`` field; treat as ``True``
    # (they were always written atomically at end-of-fit).  Legacy files
    # also predate ``zeta_layout``; treat as ``'r_space'``.  New files
    # carry both fields explicitly.
    zeta_done = (bool(g['zeta_is_done'][()]) if 'zeta_is_done' in g
                 else True)
    zeta_layout = (_decode_isdf_str(g['zeta_layout'][()]) if 'zeta_layout' in g
                   else 'r_space')
    # G-flat metadata (only present when zeta_layout == 'G_flat').
    gv = (np.asarray(g['gvec_components'][:], dtype=np.int32)
          if 'gvec_components' in g else None)
    nk = (np.asarray(g['ngk'][:], dtype=np.int32)
          if 'ngk' in g else None)
    cutoff = (float(g['zeta_cutoff_ry'][()])
              if 'zeta_cutoff_ry' in g else None)
    prov = (_decode_isdf_str(g['fit_provenance'][()])
            if 'fit_provenance' in g else None)
    return IsdfHeader(
        density=_decode_isdf_str(g['density'][()]),
        vertex_mu_L=int(g['vertex_mu_L'][()]),
        r_mu_fft_idx=np.asarray(g['centroids/r_mu_fft_idx'][:], dtype=np.int32),
        r_mu_crystal=np.asarray(g['centroids/r_mu_crystal'][:], dtype=np.float64),
        zeta_is_done=zeta_done,
        zeta_layout=zeta_layout,
        gvec_components=gv,
        ngk_per_q=nk,
        zeta_cutoff_ry=cutoff,
        fit_provenance=prov,
        centroid_lattice=recorded,
    )


def _decode_isdf_str(v) -> str:
    if isinstance(v, bytes):
        return v.decode('utf-8')
    return str(v)


def read_isdf_header(path: str | Path, *, centroid_lattice=None) -> IsdfHeader:
    """Open ``path`` and return its ``isdf_header`` group.

    ``centroid_lattice``: the lattice the caller reads the centroid rows on,
    in the :func:`file_io.isdf_header.off_box_lattice` spelling (``None``:
    FFT-box cells).  A file whose rows index another lattice is refused
    (``GATE isdf_centroid_lattice``).
    """
    with open_h5_settled(str(path), 'r') as f:
        return _read_isdf_group(f, centroid_lattice)


def read_isdf_header_from_file(f: h5py.File, *, centroid_lattice=None) -> IsdfHeader:
    """Same as :func:`read_isdf_header` but operates on an open handle."""
    return _read_isdf_group(f, centroid_lattice)


def require_parent_screening_consumer(config):
    """Keep baseline admission for GW diagram consumers not ported to parents.

    Bundle consolidation changes storage ownership, not the set of admitted
    screening algorithms.  The resolvent diagrams (``w_bse``,
    ``w_rpa_resolvent``) are admitted for the independent-request modes
    (cohsex, gn_ppm): their stage persists the RPA W(0) into the bundle and
    the ladder facade reads the parent psi, energies and V back through the
    BSE loader, the same reader the standalone ladder runs on parent bundles.
    Under ``compute_mode = mpa`` the ladder feeds MPA's sample store through
    ``make_ladder_wc_source``, which has not been gated on parents, so it
    stays refused.
    """
    if not bool(config.compute_mode.needs_screening):
        return
    diagrams = str(getattr(config.screening.diagrams, "value",
                           config.screening.diagrams))
    mode = str(getattr(config.compute_mode, "value", config.compute_mode))
    if diagrams == "w_rpa":
        return
    if (diagrams == "w_bse" and mode == "tangential"
            and getattr(getattr(config, "sigma", None), "w_model", None) == "tangential"):
        return
    if diagrams in ("w_bse", "w_rpa_resolvent") and mode not in ("mpa", "tangential"):
        return
    raise ValueError(
        "GATE parent_screening_diagrams: screening_diagrams = "
        f"{diagrams} under compute_mode = {mode} has not been ported to raw "
        "parents; use screening_diagrams = w_rpa, or a resolvent diagram "
        "with compute_mode = cohsex or gn_ppm.")


#: What every refusal and warning of a tmp/ on DVS says to do.
TMP_ON_DVS_FIX = ("put the run directory on striped scratch (Perlmutter: $PSCRATCH), or make "
                  "tmp/ a symlink to a directory there")


def refuse_tmp_on_dvs(tmp_dir, config) -> None:
    """Refuse a run whose tmp/ is on DVS (``file_io.paths.dvs_reason``) when it writes the restart
    tensors there; warn otherwise.

    tmp/ takes the run's large collective MPI-IO writes (``zeta_q.h5``, deferred during the V
    pass, and ``isdf_tensors_{n_rmu}.h5``, both under ``write_restart_tensors``), and DVS serves
    them at stripe width 1: job 61163888 wrote 440 GB of zeta_q.h5 to CFS at about 70 MB/s and
    timed out in stage 1.  Every rank sees the same mounts, so every rank decides the same."""
    from .paths import dvs_reason
    why = dvs_reason(tmp_dir)
    if why is None:
        return
    if bool(getattr(config, "write_restart_tensors", False)):
        raise RuntimeError(
            f"GATE tmp_on_dvs: tmp/ {why}, and write_restart_tensors = true writes the restart "
            f"tensors there by collective MPI-IO, which DVS serves at stripe width 1 (job "
            f"61163888: a 440 GB zeta_q.h5 at about 70 MB/s, timed out); want tmp/ on striped "
            f"scratch; fix: {TMP_ON_DVS_FIX}, or set write_restart_tensors = false")
    log.warning(
        f"tmp/ {why}: every collective write there (and a restart read) runs at DVS stripe "
        f"width 1, and file_io.slab_io refuses one over 1 GB; fix: {TMP_ON_DVS_FIX}",
        extra=log_message("tmp_on_dvs", found=("tmp/", why), fix=TMP_ON_DVS_FIX))
