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
from typing import TYPE_CHECKING

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.units import RYD_TO_EV
from common.log import get_logger, message as log_message
import common.timing as timing
from common.collectives import (
    device_put_process_local,
    device_put_process_local_cached,
    to_transpose_partner,
    warm_mesh_cliques,
)
from runtime.padding import (authenticate_axis, authenticate_padded_axis,
    mesh_divisor, pad_to_axis, padded_axis, padded_mu_axis, padded_mu_extent)
from .tagged_arrays import (ARTIFACT_IDENTITY_DATASET, BAND_WINDOW_SCHEMA_DATASET,
    BAND_WINDOW_SCHEMA_VERSION,
    BAND_WINDOW_CARRIER_DATASET, BISPINOR_V_RECEIPT_DATASET,
    CHARGE_ZETA_IDENTITY_DATASET, COULOMB_POLICY_DATASET,
    DOWNFOLD_PROVENANCE_GROUP, R_MU_FFT_IDX_DATASET,
    RESTART_LOGICAL_SHAPE_ATTR,
    RESTART_CARRIER_SHAPE_ATTR, RESTART_PADDED_AXES_ATTR,
    SYM_MATRICES_DATASET, ZETA_CUTOFF_RY_DATASET,
    ZETA_FIT_PROVENANCE_DATASET, ZETA_FIT_WINDOWS_DATASET,
    ZETA_VQ_LR_GROUP, _band_window_receipts,
    _decode_charge_zeta_identity, _encode_charge_zeta_identity,
    _loaded_band_axis, _log_restart_write, _logical_storage_shape,
    _mu_logical_shape, _restart_write_log_on, _shape_receipt_attrs,
    _stamp_qirr, _validate_shape_receipt, allow_legacy_unstamped,
    coulomb_policy_from_config,
    compare_coulomb_policy, parse_coulomb_policy, format_coulomb_policy,
    read_artifact_identity)
from .commit_state import (GUARD_SETTLE_S, assert_committed, open_h5_settled,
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


def _populated_psi_band_range_rel(f) -> tuple[int, int] | None:
    """Dataset-relative ``(pop_lo, pop_hi)`` populated bands of ``psi_parent_y``, or ``None``.

    Downfolded overlap bundles only write the retained ``[b_lo, b_hi)`` slice
    into ``psi_parent_y`` (allocated with ``H5D_FILL_TIME_NEVER``) and stamp
    absolute WFN band bounds on ``downfold_provenance.attrs['psi_populated_band_range']``.
    Translate by ``-band_window[0]`` (default 0) into dataset-relative indices.
    """
    if DOWNFOLD_PROVENANCE_GROUP not in f:
        return None
    raw = f[DOWNFOLD_PROVENANCE_GROUP].attrs.get("psi_populated_band_range")
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.int64).reshape(-1)
    if arr.size < 2:
        return None
    b0_parent = (int(np.asarray(f["band_window"][()]).reshape(-1)[0])
                 if "band_window" in f else 0)
    return int(arr[0]) - b0_parent, int(arr[1]) - b0_parent


def _check_populated_psi_band_range(
    pop_rel: tuple[int, int] | None,
    b0_rel: int,
    b1_rel: int,
    *,
    src: str,
) -> None:
    """Refuse reads touching unpopulated ``H5D_FILL_TIME_NEVER`` psi bands."""
    if pop_rel is None:
        return
    pop_lo, pop_hi = int(pop_rel[0]), int(pop_rel[1])
    b0_i, b1_i = int(b0_rel), int(b1_rel)
    if b0_i < pop_lo or b1_i > pop_hi:
        raise ValueError(
            f"GATE psi_unpopulated_band_range: {src!s} only populated "
            f"psi_parent_y dataset-relative bands [{pop_lo},{pop_hi}); "
            f"requested [{b0_i},{b1_i}) would read uninitialized "
            "H5D_FILL_TIME_NEVER storage.")


def _require_populated_psi_bands(f, b0_rel: int, b1_rel: int, *, src: str) -> None:
    """Validate that ``[b0_rel, b1_rel)`` lies inside populated ``psi_parent_y`` bands."""
    _check_populated_psi_band_range(
        _populated_psi_band_range_rel(f), b0_rel, b1_rel, src=src)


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
    any rank before the tensors move.  Propagates ``OSError`` if the file is
    unreadable or truncated instead of silently returning ``None``.
    """
    with open_h5_settled(filename, "r", settle_s=GUARD_SETTLE_S) as f:
        return _read_coulomb_policy_from_open_h5(f)


def read_downfold_provenance(filename) -> dict | None:
    """The ``downfold_provenance`` group of a restart bundle; ``None`` if absent.

    ``None`` means "natively fitted, as far as this file says" — a bundle
    written by ``gw.gw_jax`` carries no such group, and so does one written
    by a downfold predating the stamp.  Propagates ``OSError`` if the file is
    unreadable or truncated so a transient I/O failure can never misclassify a
    downfolded bundle as natively fitted.

    Returns the group's attributes as a plain dict (bytes decoded to str),
    plus ``keep_idx`` / ``retained_rank_per_q`` as numpy arrays when present.
    """
    with open_h5_settled(filename, "r", settle_s=GUARD_SETTLE_S) as f:
        assert_committed(f, path=filename)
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
            for name in ("V_qmunu", "V_qmunu_scr", "S_qmunu", "V0_noG0_munu", "W0_qmunu")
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


def _stream_unfold_host_spill_1q(
    v_spill,
    *,
    irr_idx,
    sym_idx,
    sym_perm,
    L_table,
    q_irr_frac,
    n_sym_spatial: int,
    mesh_xy,
    on_row,
    trs_rule: str = "conj",
) -> None:
    """Unfold a host-spilled IBZ wedge 1 q at a time, invoking ``on_row(q_full, row_q)`` safely."""
    from common.collectives import slice_host_spill
    from symmetry_maps import unfold_isdf_operator

    irr_arr = np.asarray(irr_idx, dtype=np.int32)
    sym_arr = np.asarray(sym_idx, dtype=np.int32)
    sym_perm_arr = np.asarray(sym_perm)
    L_tbl_arr = np.asarray(L_table)
    q_frac_arr = np.asarray(q_irr_frac, dtype=np.float64)
    n_full = int(irr_arr.shape[0])
    id_perm = np.arange(int(v_spill.shape[-1]))
    id_sym0 = (
        np.array_equal(sym_perm_arr[0], id_perm)
        and not np.any(L_tbl_arr[0])
    )
    for q_full in range(n_full):
        p_i = int(irr_arr[q_full])
        sym_i = int(sym_arr[q_full])
        v_p = slice_host_spill(v_spill, p_i, p_i + 1)
        row_q = v_p
        try:
            if not (sym_i == 0 and id_sym0):
                row_q = unfold_isdf_operator(
                    v_p,
                    irr_idx=np.asarray([0], dtype=np.int32),
                    sym_idx=np.asarray([sym_i], dtype=np.int32),
                    sym_perm=sym_perm_arr,
                    L_table=L_tbl_arr,
                    q_irr_frac=q_frac_arr[p_i:p_i + 1],
                    mesh_xy=mesh_xy,
                    n_sym_spatial=int(n_sym_spatial),
                    trs_rule=trs_rule,
                )
            on_row(q_full, row_q)
        finally:
            if row_q is not v_p and isinstance(row_q, jax.Array) and not row_q.is_deleted():
                row_q.delete()
            if isinstance(v_p, jax.Array) and not v_p.is_deleted():
                v_p.delete()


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
                               return_v_host_spill: bool = False,
                               lazy_disk_v: bool = False,
                               validate_window: bool = False,
                               band_slices=None, n_rmu_logical=None,
                               derive_psi_mun: bool = True,
                               expected_kgrid=None,
                               expected_nspinor: int | None = None,
                               require_v_scr: bool = False,
                               read_v_scr: bool = False):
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
            p_k_rows = np.asarray(f["psi_parent_k_rows"][()], dtype=np.int64)
            wt = {k: _pack_qirr_tables(v) for k, v in _qirr_wedge_tables(f).items()}
            sh = {k: tuple(int(s) for s in f[k].shape)
                  for k in ("V_qmunu", "V_qmunu_scr", "S_qmunu", "V0_noG0_munu",
                            "psi_parent_y", "psi_parent_y_transverse")
                  if k in f}
            v_scr_ready = (
                bool(f.attrs.get("V_scr_ready", False))
                and "V_qmunu_scr" in f
                and bool(f["V_qmunu_scr"].attrs.get("V_scr_ready", True))
            )
            if require_v_scr and not v_scr_ready:
                raise ValueError(
                    f"GATE restart_missing_v_scr: restart bundle {filename} does not contain "
                    "a committed V_qmunu_scr tensor (V_scr_ready is missing or False), but this "
                    "run uses a split screened_coulomb_cutoff. Re-run with restart = false to "
                    "build V_qmunu_scr (or unset screened_coulomb_cutoff)."
                )
            if parent_T and sh[transverse_name][0] != sh["psi_parent_y"][0]:
                raise ValueError("Restart parent-row count differs between charge and current families.")
            if "psi_parent_y" in sh:
                _require_populated_psi_bands(
                    f, 0, int(sh["psi_parent_y"][1]), src=str(filename))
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
            bare_lr_meta = _read_bare_lr_meta_from_open_h5(f)
            stored_kgrid = (
                tuple(int(x) for x in np.asarray(f["kgrid"][()]).reshape(-1))
                if "kgrid" in f else None)
            artifact_identity = read_artifact_identity(f)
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
                "bare_lr_meta": bare_lr_meta,
                "kgrid": stored_kgrid,
                "artifact_identity": artifact_identity,
                "v_scr_ready": bool(v_scr_ready),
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
    bare_lr_meta = meta["bare_lr_meta"]
    stored_kgrid = meta["kgrid"]
    artifact_identity = meta["artifact_identity"]
    v_scr_ready = bool(meta["v_scr_ready"])

    divisor = mesh_divisor(mesh_xy)
    n_rmu_disk = int(shapes["V_qmunu"][-1])
    mu_axis = padded_mu_axis(n_rmu_disk, divisor)
    n_rmu_pad = mu_axis.carrier
    nspinor = _check_nspinor(
        shapes["psi_parent_y"][2],
        f"read_restart_state_from_h5({filename})")
    if expected_kgrid is not None and stored_kgrid is not None:
        want_kg = tuple(int(x) for x in expected_kgrid)
        if tuple(int(x) for x in stored_kgrid) != want_kg:
            raise ValueError(
                f"GATE restart_kgrid_mismatch: {filename} has "
                f"kgrid={tuple(int(x) for x in stored_kgrid)} but this run has "
                f"kgrid={want_kg}; regenerate with restart = false.")
    if expected_nspinor is not None and int(nspinor) != int(expected_nspinor):
        raise ValueError(
            f"GATE restart_nspinor_mismatch: {filename} stores psi_parent_y with "
            f"nspinor={int(nspinor)} but this run expects nspinor={int(expected_nspinor)}; "
            f"regenerate with restart = false.")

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

    def _read_munu_v_host_spill(io, name: str = "V_qmunu"):
        from common.collectives import (
            allocate_q_host_spill,
            release_host_spill,
            write_q_host_slice,
        )
        ds = shapes[name]
        n_q_disk = int(ds[0])
        mu_disk = int(ds[-1])
        dt = np.dtype(dtypes[name])
        sh_v = NamedSharding(mesh_xy, P(None, "x", "y"))
        v_spill = allocate_q_host_spill(
            (n_q_disk, n_rmu_pad, n_rmu_pad), dt, sh_v, preallocate=False)
        try:
            _host_avail = None
            try:
                from common.gpu_utils import host_bytes_per_process
                _host_avail = float(host_bytes_per_process(0.9))
            except Exception:
                _host_avail = None
            with timing.section(
                    f"gw_jax.restart.read.{name}", announce=True,
                    label=f"restart 1-q host-stream read {name}"):
                pf = (
                    io.open_prefetch(
                        name,
                        partition_spec=P(None, "x", "y"),
                        shard_shape=(1, n_rmu_pad, n_rmu_pad),
                        dtype=dt,
                        host_avail_bytes=_host_avail,
                    )
                    if hasattr(io, "open_prefetch") else None
                )
                if pf is not None and pf.is_contig:
                    with pf:
                        tok = (
                            pf.submit(
                                (0, 0, 0),
                                (1, n_rmu_pad, n_rmu_pad),
                                valid_shape=(1, mu_disk, mu_disk),
                            )
                            if n_q_disk > 0 else None
                        )
                        for q_slot in range(n_q_disk):
                            slab = pf.get(tok)
                            if q_slot + 1 < n_q_disk:
                                tok = pf.submit(
                                    (q_slot + 1, 0, 0),
                                    (1, n_rmu_pad, n_rmu_pad),
                                    valid_shape=(1, mu_disk, mu_disk),
                                )
                            try:
                                if q_slot == 0:
                                    authenticate_axis(
                                        slab, mu_axis, axis=-2,
                                        where=f"read_restart_state_from_h5 dataset {name!r}")
                                    authenticate_axis(
                                        slab, mu_axis, axis=-1,
                                        where=f"read_restart_state_from_h5 dataset {name!r}")
                                write_q_host_slice(v_spill, q_slot, slab, delete=True)
                            except BaseException:
                                if isinstance(slab, jax.Array) and not slab.is_deleted():
                                    slab.delete()
                                raise
                else:
                    if pf is not None:
                        pf.close(suppress_error=True)
                    for q_slot in range(n_q_disk):
                        slab = read_1q_face_sharded(
                            io, name, q_slot, mu_disk, n_rmu_pad, mesh_xy, dtype=dt)
                        try:
                            if q_slot == 0:
                                authenticate_axis(
                                    slab, mu_axis, axis=-2,
                                    where=f"read_restart_state_from_h5 dataset {name!r}")
                                authenticate_axis(
                                    slab, mu_axis, axis=-1,
                                    where=f"read_restart_state_from_h5 dataset {name!r}")
                            write_q_host_slice(v_spill, q_slot, slab, delete=True)
                        except BaseException:
                            if isinstance(slab, jax.Array) and not slab.is_deleted():
                                slab.delete()
                            raise
            tables = wedge_tables.get(name)
            if tables is None:
                return v_spill
            with timing.section(
                    f"gw_jax.restart.wedge_transform.{name}", announce=True,
                    label=f"restart wedge transform {name}"):
                t = tables.padded(int(n_rmu_pad))
                if retain_v_wedge:
                    from symmetry_maps import QirrOperator
                    return QirrOperator.from_tables(v_spill, t)
                # Unfold 1 q at a time directly into a full-zone QHostSpill (0 monolithic QM GPU alloc).
                n_full = int(np.asarray(t.irr_idx_q).shape[0])
                full_spill = allocate_q_host_spill(
                    (n_full, n_rmu_pad, n_rmu_pad), dt, sh_v, preallocate=False)
                try:
                    _stream_unfold_host_spill_1q(
                        v_spill,
                        irr_idx=t.irr_idx_q,
                        sym_idx=t.sym_idx_q,
                        sym_perm=t.sym_perm,
                        L_table=t.L_table,
                        q_irr_frac=t.q_irr_frac,
                        n_sym_spatial=int(t.n_sym_spatial),
                        mesh_xy=mesh_xy,
                        on_row=lambda q_full, row_q: write_q_host_slice(
                            full_spill, q_full, row_q, delete=True),
                    )
                    return full_spill
                except BaseException:
                    release_host_spill(full_spill)
                    raise
                finally:
                    release_host_spill(v_spill)
        except BaseException:
            release_host_spill(v_spill)
            raise

    def _make_lazy_disk_v(name: str = "V_qmunu"):
        ds = shapes[name]
        n_q_disk = int(ds[0])
        mu_disk = int(ds[-1])
        dt = np.dtype(dtypes[name])
        tables = wedge_tables.get(name)
        if tables is not None and not retain_v_wedge:
            return None
        disk_src = DiskVStaticSource(
            path=os.fspath(filename),
            dataset_name=name,
            shape=(n_q_disk, n_rmu_pad, n_rmu_pad),
            dtype=dt,
            mesh_xy=mesh_xy,
            mu_logical=mu_disk,
            n_can=n_rmu_pad,
            disk_rows=tuple(range(n_q_disk)),
            mu_basis=None,
        )
        if tables is None:
            return disk_src
        from symmetry_maps import QirrOperator
        t = tables.padded(int(n_rmu_pad))
        return QirrOperator.from_tables(disk_src, t)

    def _read_munu(io, name):
        if name not in shapes:
            return None
        _is_v_name = name in ("V_qmunu", "V_qmunu_scr")
        if lazy_disk_v and _is_v_name and len(shapes[name]) == 3:
            lazy_v = _make_lazy_disk_v(name)
            if lazy_v is not None:
                return lazy_v
        if return_v_host_spill and _is_v_name and len(shapes[name]) == 3:
            return _read_munu_v_host_spill(io, name)
        off, shape, spec = _munu_slab_request(shapes[name], n_rmu_pad)
        with timing.section(
                f"gw_jax.restart.read.{name}", announce=True,
                label=f"restart SlabIO read {name}"):
            arr = io.read_slab(name, shape=shape, dtype=dtypes[name],
                               offset=off, mesh=mesh_xy,
                               partition_spec=spec)
        with timing.section(
                f"gw_jax.restart.wedge_transform.{name}", announce=True,
                label=f"restart wedge transform {name}"):
            authenticate_axis(
                arr, mu_axis, axis=-2,
                where=f"read_restart_state_from_h5 dataset {name!r}")
            authenticate_axis(
                arr, mu_axis, axis=-1,
                where=f"read_restart_state_from_h5 dataset {name!r}")
            arr = _unfold_wedge(
                arr, wedge_tables.get(name), n_rmu_pad, mesh_xy,
                retain_wedge=retain_v_wedge and _is_v_name)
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
        V_qmunu_scr = (
            _read_munu(io, "V_qmunu_scr")
            if (require_v_scr or (read_v_scr and v_scr_ready)) else None
        )
        S_qmunu = _read_munu(io, "S_qmunu")
        V0_noG0_munu = _read_munu(io, "V0_noG0_munu")
        psi_mun_parent = psi_nmu_parent_T = psi_mun_parent_T = None
        psi_nmu_parent = _read_psi(io, "psi_parent_y", n_rmu_disk,
                                   spec=psi_nmu_spec)
        if psi_nmu_parent is not None and derive_psi_mun:
            with timing.section(
                    "gw_jax.restart.derive.psi_parent_y_mun", announce=True,
                    label="restart on-device transpose psi_parent_y_mun"):
                psi_mun_parent = _psi_nmu_to_mun_program(
                    mesh_xy, psi_mun_spec)(psi_nmu_parent)
        if n_rmu_T_disk is not None:
            psi_nmu_parent_T = _read_psi(io, transverse_name, n_rmu_T_disk,
                                         spec=psi_nmu_spec)
            if psi_nmu_parent_T is not None:
                with timing.section(
                        "gw_jax.restart.derive.psi_parent_y_transverse_mun",
                        announce=True,
                        label="restart on-device transpose psi_parent_y_transverse_mun"):
                    psi_mun_parent_T = _psi_nmu_to_mun_program(
                        mesh_xy, psi_mun_spec)(psi_nmu_parent_T)
        G0_mu_nu = io.read_small("G0_mu_nu") if has_G0 else None
        enk_full = io.read_small("enk_full") if has_enk else None
        bare_lr_channels = (
            _read_bare_lr_on_slab_io(io, bare_lr_meta, mesh_xy)
            if bare_lr_meta is not None else None
        )

    from common.collectives import is_host_spill as _is_host_spill
    _ready_leaves = [
        getattr(x, "values", x)
        for x in (V_qmunu, V_qmunu_scr, S_qmunu, V0_noG0_munu,
                  psi_nmu_parent, psi_mun_parent,
                  psi_nmu_parent_T, psi_mun_parent_T)
        if (x is not None
            and not _is_host_spill(getattr(x, "values", x))
            and not is_disk_v_source(getattr(x, "values", x)))
    ]
    if _ready_leaves:
        jax.block_until_ready(_ready_leaves)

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

    return SimpleNamespace(
        V_qmunu=V_qmunu, V_qmunu_scr=V_qmunu_scr, v_scr_ready=v_scr_ready,
        S_qmunu=S_qmunu, enk_full=enk_full,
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
        bare_lr_channels=bare_lr_channels,
        kgrid=stored_kgrid,
        nspinor=int(nspinor),
        artifact_identity=artifact_identity,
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
                              n_rmu_logical=None, *, retain_v_wedge=False,
                              return_v_host_spill: bool = False,
                              lazy_disk_v: bool = False,
                              derive_psi_mun: bool = True,
                              expected_kgrid=None,
                              expected_nspinor: int | None = None,
                              require_v_scr: bool = False,
                              read_v_scr: bool = False):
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
        return_v_host_spill=bool(return_v_host_spill),
        lazy_disk_v=bool(lazy_disk_v),
        validate_window=True,
        band_slices=band_slices,
        n_rmu_logical=n_rmu_logical,
        derive_psi_mun=bool(derive_psi_mun),
        expected_kgrid=expected_kgrid,
        expected_nspinor=expected_nspinor,
        require_v_scr=bool(require_v_scr),
        read_v_scr=bool(read_v_scr))


class _AsyncRestartWriteSession:
    """Single-open async SlabIO session for a schema-v3 restart bundle.

    Holds one collective ``SlabIO(mode='w')`` handle whose dataset creates were
    batched ahead of all ``write_slab`` enqueues, so the phdf5 writer thread
    overlaps Lustre I/O with downstream device work until :meth:`close` joins,
    commits metadata, and (for q-IBZ bundles) stamps the q-unfold tables.
    """

    def __init__(self, *, filename: str, io, qirr, n_rmu_logical: int,
                 v_touched: bool, w0_touched: bool, w0_ready: bool,
                 v_scr_touched: bool = False,
                 owned_device_arrays: tuple = (),
                 t_started: float | None = None,
                 open_elapsed_s: float = 0.0) -> None:
        import time as _time
        self.filename = str(filename)
        self._io = io
        self._qirr = qirr
        self._n_rmu_logical = int(n_rmu_logical)
        self._v_touched = bool(v_touched)
        self._v_scr_touched = bool(v_scr_touched)
        self._w0_touched = bool(w0_touched)
        self._w0_ready = bool(w0_ready)
        self._owned_device_arrays = tuple(owned_device_arrays)
        self._closed = False
        self.t_started = float(_time.perf_counter() if t_started is None else t_started)
        self.t_open_start = self.t_started
        self.open_elapsed_s = max(0.0, float(open_elapsed_s))
        self.close_elapsed_s: float | None = None

    @property
    def total_elapsed_s(self) -> float:
        import time as _time
        if self.close_elapsed_s is not None:
            return self.open_elapsed_s + self.close_elapsed_s
        return max(self.open_elapsed_s, _time.perf_counter() - self.t_started)

    def __enter__(self) -> "_AsyncRestartWriteSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(error=exc)

    def close(self, *, error: BaseException | None = None) -> None:
        """Drain pending async writes, close SlabIO, and finish q-IBZ stamps."""
        import time as _time
        if self._closed:
            return
        self._closed = True
        _t_close0 = _time.perf_counter()
        io = self._io
        self._io = None
        if error is not None and io is not None:
            # Propagate onto SlabIO itself (SlabIO.close() reads self._context_error
            # and forwards it to both _contig_writer and _backend).
            io._context_error = error
            if getattr(io, "_backend", None) is not None:
                io._backend._context_error = error
        try:
            try:
                if io is not None:
                    try:
                        io.close()
                    except BaseException as close_exc:
                        if error is None:
                            raise
                        # Caller already passed ``error`` (e.g. from __exit__ or a finally:
                        # teardown handler); SlabIO backends re-raise ``_context_error`` to
                        # skip metadata commit. Never mask or double-raise the caller's error.
                        log.debug(
                            "  [restart_bundle] close(error=%s) suppressed teardown raise: %s",
                            type(error).__name__,
                            close_exc,
                        )
            finally:
                owned = self._owned_device_arrays
                self._owned_device_arrays = ()
                for _arr in owned:
                    if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                        _arr.delete()
            if error is not None:
                return
            if (self._qirr is not None and self._qirr.store_wedge
                    and (self._v_touched or self._v_scr_touched or self._w0_touched)):
                from common.collectives import rank0_transaction

                def _publish_qirr():
                    with open_h5_settled(self.filename, "a") as f:
                        set_commit_state(f, False)
                        _stamp_qirr(
                            f, self._qirr, self._n_rmu_logical,
                            v_touched=self._v_touched,
                            v_scr_touched=self._v_scr_touched,
                            w0_placeholder=(self._w0_touched and not self._w0_ready),
                            w0_data=(self._w0_touched and self._w0_ready))
                        set_commit_state(f, True)

                rank0_transaction(
                    self.filename, stage="restart.qirr_stamp", write=_publish_qirr)
        finally:
            self.close_elapsed_s = max(0.0, _time.perf_counter() - _t_close0)


def open_restart_bundle_v3_session(
    filename,
    *,
    n_rmu_logical: int,
    V_qmunu=None,
    V_qmunu_scr=None,
    V_qmunu_scr_ibz=None,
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
    mode: str = "w",
    kgrid: tuple[int, int, int] | None = None,
    band_slices=None,
    qirr=None,
    coulomb_policy=None,
    qp_state_source_record: dict | None = None,
    charge_zeta_identity: dict | None = None,
    zeta_fit_windows=None,
    bispinor_v_receipt: str | None = None,
    file_attrs: dict | None = None,
    bare_lr_channels: dict | None = None,
    zeta_vq_lr: dict | None = None,
    zeta_fit_provenance=None,
    zeta_cutoff_ry: float | None = None,
    r_mu_fft_idx=None,
    r_mu_fft_idx_attrs: dict | None = None,
    sym_matrices=None,
    artifact_identity: dict | None = None,
) -> _AsyncRestartWriteSession:
    """Open ONE async schema-v3 ``SlabIO`` session for a restart bundle (``mode='w'`` or ``'a'``)."""
    import time as _time
    from common.collectives import rank0_read
    from .slab_io import SlabIO

    _t_open_start = _time.perf_counter()

    encoded_charge_zeta_identity = _encode_charge_zeta_identity(
        charge_zeta_identity)
    if encoded_charge_zeta_identity is not None and mode != "w":
        raise ValueError(
            "charge_zeta_identity is immutable restart provenance and may "
            "only be stamped by the mode='w' transaction")

    V_on_disk = V_qmunu
    if qirr is not None and qirr.store_wedge and V_qmunu is not None:
        if qirr.capture is None:
            raise ValueError(
                "open_restart_bundle_v3_session: restart_q_storage resolved to "
                "'ibz' but no pre-unfold capture reached the writer.")
        V_on_disk = qirr.capture.X_ibz

    V_scr_on_disk = V_qmunu_scr
    if V_qmunu_scr_ibz is not None:
        V_scr_on_disk = V_qmunu_scr_ibz
    elif (qirr is not None and qirr.store_wedge and V_qmunu_scr is not None
          and hasattr(V_qmunu_scr, "values") and hasattr(V_qmunu_scr, "n_full")):
        V_scr_on_disk = V_qmunu_scr.values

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
    elif mode != "w" and any(
            arr is not None for arr in (psi_parent_y, psi_parent_y_transverse, enk_full)):
        def _read_band_window():
            with open_h5_settled(filename, "r") as f:
                schema = (int(np.asarray(f[BAND_WINDOW_SCHEMA_DATASET])[()])
                          if BAND_WINDOW_SCHEMA_DATASET in f else None)
                if schema != BAND_WINDOW_SCHEMA_VERSION or "band_window" not in f:
                    return None
                stored = [int(v) for v in np.asarray(f["band_window"]).reshape(-1)]
                if len(stored) != 5:
                    raise ValueError(
                        f"Restart file {filename}: schema-{schema} band_window "
                        f"has {len(stored)} entries, expected 5.")
                return stored

        stored_logical = rank0_read(
            filename, stage="restart.band_receipt/read", read=_read_band_window)
        if stored_logical is not None:
            n_band_logical = int(stored_logical[4]) - int(stored_logical[0])
            loaded_band_tag = _loaded_band_axis(
                n_band_logical, mesh if mesh is not None else carrier_divisor)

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
    from common.collectives import is_host_spill as _is_host_spill

    def _plan(name, arr, *, mu_axes=(), n_logical=None, band_axes=(), extra_attrs=None):
        if arr is None:
            return
        n_log = n_rmu_logical if n_logical is None else n_logical
        is_qirr_spill = (
            hasattr(arr, "values") and hasattr(arr, "n_full")
            and _is_host_spill(arr.values)
        )
        is_spill = _is_host_spill(arr)
        if is_qirr_spill:
            arr_shape = (int(arr.n_full), int(arr.values.shape[1]), int(arr.values.shape[2]))
            arr_dtype = np.dtype(arr.values.dtype)
            arr_meta = jax.ShapeDtypeStruct(arr_shape, arr_dtype, sharding=arr.values.sharding)
        elif is_spill:
            arr_shape = tuple(int(s) for s in arr.shape)
            arr_dtype = np.dtype(arr.dtype)
            arr_meta = jax.ShapeDtypeStruct(arr_shape, arr_dtype, sharding=arr.sharding)
        else:
            arr_shape = tuple(int(s) for s in arr.shape)
            arr_dtype = arr.dtype
            arr_meta = arr
        ndim = len(arr_shape)
        axis_receipts = []
        mu_tag = padded_mu_axis(int(n_log), carrier_divisor)
        shape = _mu_logical_shape(
            arr_shape, mu_axes, n_log,
            where=f"open_restart_bundle_v3_session dataset {name!r}")
        for raw_axis in mu_axes:
            axis = int(raw_axis) % ndim
            authenticate_axis(
                arr_meta, mu_tag, axis=axis,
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
                    arr_meta, band_tag, axis=axis,
                    where=f"open_restart_bundle_v3_session dataset {name!r}")
                axis_receipts.append((axis, band_tag))
        attrs = _shape_receipt_attrs(arr_shape, shape, axis_receipts=axis_receipts)
        if extra_attrs:
            attrs = dict(attrs, **extra_attrs)
        write_plan[name] = (shape, attrs, arr, arr_dtype)

    _plan("V_qmunu", V_on_disk, mu_axes=(-2, -1), extra_attrs={"V_ready": True})
    _plan("V_qmunu_scr", V_scr_on_disk, mu_axes=(-2, -1), extra_attrs={"V_scr_ready": True})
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
        v_shape, v_attrs, _, v_dtype = write_plan["V_qmunu"]
        w0_attrs = {k: v for k, v in v_attrs.items() if k != "V_ready"}
        w0_attrs["W0_ready"] = False
        w0_placeholder_spec = (v_shape, v_dtype, w0_attrs)

    bare_lr_plan = None
    if bare_lr_channels is not None:
        from .tagged_arrays import BARE_LR_CHANNELS_GROUP

        f_src = bare_lr_channels.get("F_spill")
        if f_src is None:
            f_src = bare_lr_channels.get("F")
        if f_src is not None:
            lr_n_rmu = int(bare_lr_channels["n_rmu"])
            lr_sys_dim = int(bare_lr_channels["sys_dim"])
            lr_n_z = int(bare_lr_channels["n_z"])
            lr_vol = float(bare_lr_channels["cell_volume"])
            lr_q_frac = np.ascontiguousarray(bare_lr_channels["q_frac"], dtype=np.float64)
            lr_bvec = np.ascontiguousarray(bare_lr_channels["bvec"], dtype=np.float64)
            lr_gvec = np.ascontiguousarray(bare_lr_channels["gvec"], dtype=np.int32)
            f_shape = tuple(int(s) for s in f_src.shape)
            if len(f_shape) != 3:
                raise ValueError(
                    f"open_restart_bundle_v3_session: bare_lr_channels F has shape "
                    f"{f_shape}; expected 3D (n_q, n_L, mu_carrier)."
                )
            nq_lr, nl_lr, mu_car_lr = f_shape
            if lr_n_rmu != int(n_rmu_logical) or mu_car_lr < int(n_rmu_logical):
                raise ValueError(
                    f"open_restart_bundle_v3_session: bare_lr_channels n_rmu={lr_n_rmu} "
                    f"(carrier {mu_car_lr}) disagrees with n_rmu_logical={int(n_rmu_logical)}."
                )
            if lr_sys_dim not in (2, 3):
                raise ValueError(
                    f"open_restart_bundle_v3_session: bare_lr_channels sys_dim={lr_sys_dim}; "
                    "expected 2 or 3."
                )
            if (lr_q_frac.shape != (nq_lr, 3) or lr_gvec.shape != (nq_lr, nl_lr, 3)
                    or lr_bvec.shape != (3, 3)):
                raise ValueError(
                    "open_restart_bundle_v3_session: bare_lr_channels metadata shapes "
                    f"disagree with F shape {f_shape}."
                )
            bare_lr_plan = (
                BARE_LR_CHANNELS_GROUP, f_src, (nq_lr, nl_lr, int(n_rmu_logical)),
                lr_q_frac, lr_bvec, lr_gvec, lr_sys_dim, lr_n_z, lr_vol,
                bare_lr_channels.get("centroid_md5"),
                bare_lr_channels.get("zeta_cutoff"),
                bare_lr_channels.get("wfn_id"),
            )

    zeta_vq_lr_plan = None
    if zeta_vq_lr is not None:
        z_src = zeta_vq_lr.get("zeta_spill")
        if z_src is None:
            z_src = zeta_vq_lr.get("zeta")
        if z_src is not None:
            z_gvec = np.ascontiguousarray(zeta_vq_lr["gvec"], dtype=np.int32)
            z_q_frac = np.ascontiguousarray(zeta_vq_lr["q_frac"], dtype=np.float64)
            z_bvec = np.ascontiguousarray(zeta_vq_lr["bvec"], dtype=np.float64)
            z_adot = np.ascontiguousarray(zeta_vq_lr["adot"], dtype=np.float64)
            z_shape = tuple(int(s) for s in z_src.shape)
            if len(z_shape) != 3:
                raise ValueError(
                    f"open_restart_bundle_v3_session: zeta_vq_lr zeta has shape "
                    f"{z_shape}; expected 3D (n_q_stored, mu_carrier, nG_lr)."
                )
            nq_z, mu_car_z, ng_z = z_shape
            z_n_rmu = int(zeta_vq_lr.get("n_rmu_logical", n_rmu_logical))
            if z_n_rmu != int(n_rmu_logical) or mu_car_z < int(n_rmu_logical):
                raise ValueError(
                    f"open_restart_bundle_v3_session: zeta_vq_lr n_rmu_logical={z_n_rmu} "
                    f"(carrier {mu_car_z}) disagrees with n_rmu_logical={int(n_rmu_logical)}."
                )
            if z_gvec.shape != (3, ng_z) or z_q_frac.shape != (nq_z, 3) or z_bvec.shape != (3, 3) or z_adot.shape != (3, 3):
                raise ValueError(
                    "open_restart_bundle_v3_session: zeta_vq_lr metadata shapes "
                    f"disagree with zeta shape {z_shape} (gvec={z_gvec.shape}, q_frac={z_q_frac.shape})."
                )
            z_attrs = {
                "alpha": float(zeta_vq_lr["alpha"]),
                "eps_lr": float(zeta_vq_lr["eps_lr"]),
                "e_cut_fit": float(zeta_vq_lr["e_cut_fit"]),
                "n_z": int(zeta_vq_lr["n_z"]),
                "bvec": z_bvec,
                "adot": z_adot,
                "cell_volume": float(zeta_vq_lr["cell_volume"]),
                "zeta_cutoff_ry": float(zeta_vq_lr["zeta_cutoff_ry"]),
                "n_rmu_logical": int(n_rmu_logical),
            }
            if zeta_vq_lr.get("q_storage") is not None:
                z_attrs["q_storage"] = str(zeta_vq_lr["q_storage"])
            zeta_vq_lr_plan = (
                ZETA_VQ_LR_GROUP,
                z_src,
                (nq_z, int(n_rmu_logical), ng_z),
                z_gvec,
                z_q_frac,
                z_attrs,
            )

    total_restart_bytes = 0
    for _sh, _, _, _dt in write_plan.values():
        total_restart_bytes += int(np.prod([int(s) for s in _sh])) * int(np.dtype(_dt).itemsize)
    if w0_placeholder_spec is not None:
        _v_sh, _v_dt, _ = w0_placeholder_spec
        total_restart_bytes += int(np.prod([int(s) for s in _v_sh])) * int(np.dtype(_v_dt).itemsize)
    if bare_lr_plan is not None:
        _lr_sh = bare_lr_plan[2]
        total_restart_bytes += int(np.prod([int(s) for s in _lr_sh])) * 16
    if zeta_vq_lr_plan is not None:
        _z_sh = zeta_vq_lr_plan[2]
        total_restart_bytes += int(np.prod([int(s) for s in _z_sh])) * 16

    io = SlabIO(
        filename,
        mode=mode,
        mesh=mesh,
        expected_bytes=(total_restart_bytes if mode == "w" else None),
    )
    owned_device_arrays: list = []
    try:
        if parent_k_rows is not None:
            io.write_attr("psi_parent_k_rows",
                          np.asarray(parent_k_rows, dtype=np.int64))
        if mode == "w":
            io.write_attr("restart_format_version", np.int64(RESTART_FORMAT_VERSION))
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
            if artifact_identity is not None:
                io.write_attr(
                    ARTIFACT_IDENTITY_DATASET,
                    np.asarray(
                        json.dumps(artifact_identity, sort_keys=True, separators=(",", ":")).encode("utf-8"),
                        dtype="S",
                    ),
                )
        if psi_parent_y_transverse is not None:
            io.write_attr("n_rmu_transverse_logical", np.int64(n_T))
        if zeta_fit_provenance is not None:
            if isinstance(zeta_fit_provenance, dict):
                _zfp_bytes = json.dumps(
                    zeta_fit_provenance, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            elif isinstance(zeta_fit_provenance, str):
                _zfp_bytes = zeta_fit_provenance.encode("utf-8")
            else:
                _zfp_bytes = bytes(zeta_fit_provenance)
            io.write_attr(ZETA_FIT_PROVENANCE_DATASET, np.asarray(_zfp_bytes, dtype="S"))
        if zeta_cutoff_ry is not None:
            io.write_attr(ZETA_CUTOFF_RY_DATASET, np.float64(zeta_cutoff_ry))
        if r_mu_fft_idx is not None:
            _rmu_idx_arr = np.ascontiguousarray(r_mu_fft_idx, dtype=np.int32)
            io.write_attr(R_MU_FFT_IDX_DATASET, _rmu_idx_arr)
            if r_mu_fft_idx_attrs:
                _clean_rmu_attrs = {}
                for k, v in r_mu_fft_idx_attrs.items():
                    if v is None:
                        continue
                    if k in ("fft_grid", "centroid_lattice") and not isinstance(v, (str, bytes)):
                        _clean_rmu_attrs[k] = np.asarray(v, dtype=np.int64)
                    else:
                        _clean_rmu_attrs[k] = v
                if _clean_rmu_attrs:
                    io.stamp_dataset_attrs(R_MU_FFT_IDX_DATASET, _clean_rmu_attrs)
        if sym_matrices is not None:
            io.write_attr(SYM_MATRICES_DATASET, np.ascontiguousarray(sym_matrices, dtype=np.int32))
        _root_attrs = dict(file_attrs or {})
        if V_scr_on_disk is not None:
            _root_attrs["V_scr_ready"] = True
        if _root_attrs:
            clean_attrs = {k: v for k, v in _root_attrs.items() if v is not None}
            if clean_attrs:
                io.stamp_dataset_attrs("/", clean_attrs)

        # Phase 1: pre-create EVERY dataset before any write_slab so SlabIO
        # never stalls draining a prior write during dataset creation.
        # Write tiny PHDF5 datasets (G0_mu_nu, enk_full) BEFORE large contiguous
        # datasets (psi_parent_y*, V_qmunu, W0_qmunu, ...) so SlabIO transitions
        # into pure-POSIX async_contig AT MOST ONCE with zero resume/reopen.
        _face_3d_names = ("V_qmunu", "V_qmunu_scr", "S_qmunu", "V0_noG0_munu", "W0_qmunu")
        _psi_4d_names = ("psi_parent_y", "psi_parent_y_transverse")
        _early_alloc_names = _face_3d_names + _psi_4d_names
        ordered_names = (
            "G0_mu_nu", "enk_full",
            "psi_parent_y", "psi_parent_y_transverse",
            "V_qmunu", "V_qmunu_scr", "S_qmunu", "V0_noG0_munu", "W0_qmunu",
        )
        for name in ordered_names:
            if name not in write_plan:
                continue
            shape, attrs, _, arr_dtype = write_plan[name]
            io.create_dataset(
                name,
                shape=shape,
                dtype=arr_dtype,
                attrs=attrs,
                early_alloc=(name in _early_alloc_names),
            )
        if w0_placeholder_spec is not None:
            v_shape, v_dtype, w0_attrs = w0_placeholder_spec
            _t0 = _time.time()
            io.create_dataset(
                "W0_qmunu",
                shape=v_shape,
                dtype=v_dtype,
                attrs=w0_attrs,
                early_alloc=True,
            )
            if _restart_write_log_on():
                _nb = int(np.prod(v_shape)) * int(np.dtype(v_dtype).itemsize)
                log.debug(
                    f"  [restart_write] W0_qmunu placeholder ALLOCATED "
                    f"{tuple(int(v) for v in v_shape)} {_nb / 1e9:.2f} GB "
                    f"in {_time.time() - _t0:.1f} s (no data written)")
        if bare_lr_plan is not None:
            (lr_grp, _, lr_disk_shape, lr_q_frac, lr_bvec, lr_gvec,
             lr_sys_dim, lr_n_z, lr_vol, lr_cent_md5, lr_zcut, lr_wfn_id) = bare_lr_plan
            io.write_attr(f"{lr_grp}/q_frac", lr_q_frac)
            io.write_attr(f"{lr_grp}/bvec", lr_bvec)
            io.write_attr(f"{lr_grp}/gvec", lr_gvec)
            lr_attrs = {
                "sys_dim": int(lr_sys_dim),
                "n_z": int(lr_n_z),
                "cell_volume": float(lr_vol),
                "n_rmu_logical": int(n_rmu_logical),
                "convention": (
                    "F_a(mu) = zeta_q(mu, G_a)/sqrt(Omega) (gw.lr_channels bare rows)"
                ),
            }
            if lr_cent_md5:
                lr_attrs["centroid_md5"] = str(lr_cent_md5)
            if lr_zcut is not None:
                lr_attrs["zeta_cutoff"] = float(lr_zcut)
            if lr_wfn_id:
                lr_attrs["wfn_id"] = str(lr_wfn_id)
            io.stamp_dataset_attrs(lr_grp, lr_attrs)
            io.create_dataset(
                f"{lr_grp}/F", shape=lr_disk_shape, dtype=np.complex128)
        if zeta_vq_lr_plan is not None:
            z_grp, _, z_disk_shape, z_gvec, z_q_frac, z_attrs = zeta_vq_lr_plan
            io.write_attr(f"{z_grp}/gvec", z_gvec)
            io.write_attr(f"{z_grp}/q_frac", z_q_frac)
            io.stamp_dataset_attrs(z_grp, z_attrs)
            io.create_dataset(
                f"{z_grp}/zeta", shape=z_disk_shape, dtype=np.complex128)

        # Write bare_lr_plan & zeta_vq_lr_plan BEFORE entering async_contig mode
        # for huge 3D faces so SlabIO never has to suspend/resume PHDF5 between datasets.
        if bare_lr_plan is not None:
            from common.collectives import (
                _is_cpu_array as _is_cpu_arr,
                restore_any_host_spill as _restore_any_host_spill,
            )
            lr_grp, f_src, lr_disk_shape, *_ = bare_lr_plan
            _t0 = _time.time()
            if _is_host_spill(f_src):
                f_dev = _restore_any_host_spill(f_src, consume=False)
                if isinstance(f_dev, jax.Array) and not _is_cpu_arr(f_dev):
                    owned_device_arrays.append(f_dev)
            else:
                f_dev = f_src
            io.write_slab(f"{lr_grp}/F", f_dev)
            _log_restart_write(
                f"{lr_grp}/F", lr_disk_shape, np.dtype(np.complex128),
                _time.time() - _t0)
        if zeta_vq_lr_plan is not None:
            from common.collectives import (
                _is_cpu_array as _is_cpu_arr,
                restore_any_host_spill as _restore_any_host_spill,
            )
            z_grp, z_src, z_disk_shape, *_ = zeta_vq_lr_plan
            _t0 = _time.time()
            if _is_host_spill(z_src):
                z_dev = _restore_any_host_spill(z_src, consume=False)
                if isinstance(z_dev, jax.Array) and not _is_cpu_arr(z_dev):
                    owned_device_arrays.append(z_dev)
            elif isinstance(z_src, jax.Array):
                z_dev = z_src
            else:
                z_np = np.ascontiguousarray(z_src, dtype=np.complex128)
                if mesh is not None:
                    z_pad_mu = int(padded_mu_extent(int(n_rmu_logical), mesh))
                    if z_np.shape[1] < z_pad_mu:
                        pad = np.zeros(
                            (z_np.shape[0], z_pad_mu - z_np.shape[1], z_np.shape[2]),
                            dtype=np.complex128,
                        )
                        z_np = np.concatenate([z_np, pad], axis=1)
                    z_dev = device_put_process_local(
                        np.ascontiguousarray(z_np),
                        NamedSharding(mesh, P(None, ("x", "y"), None)),
                    )
                    owned_device_arrays.append(z_dev)
                else:
                    z_dev = z_np
            io.write_slab(f"{z_grp}/zeta", z_dev)
            _log_restart_write(
                f"{z_grp}/zeta", z_disk_shape, np.dtype(np.complex128),
                _time.time() - _t0)

        # Phase 2: enqueue EVERY slab write back-to-back.  Small PHDF5 datasets
        # (G0_mu_nu, enk_full) run first; large psi and 3D face tensors stream
        # via SlabIO async_contig (4-stripe pure POSIX pwrite overlapping next
        # strip staging & async_close) with transparent PHDF5 fallback!
        from common.collectives import slice_host_spill as _slice_host_spill
        _world = max(1, int(mesh.size))
        # Pre-compute contiguous targets so SlabIO suspends PHDF5 at most once
        # across psi_parent_y* and 3D face datasets (zero re-prepare bounce).
        _contig_batch_names: list[str] = []
        for _cn in ordered_names:
            if _cn not in write_plan or _cn not in _early_alloc_names:
                continue
            _csh, _, _carr, _cdt = write_plan[_cn]
            if _cn in _psi_4d_names:
                if (isinstance(_carr, jax.Array) and _carr.ndim == 4
                        and _world > 1
                        and (int(_carr.nbytes) / float(_world)) > float(256 * 1024 * 1024)):
                    _contig_batch_names.append(_cn)
            elif _cn in _face_3d_names and len(_csh) == 3 and _csh[1] == _csh[2]:
                if (_is_host_spill(_carr)
                        or (hasattr(_carr, "values") and hasattr(_carr, "n_full")
                            and _is_host_spill(_carr.values))
                        or (isinstance(_carr, jax.Array) and _carr.ndim == 3
                            and int(_carr.nbytes) // _world > 256 * 1024 * 1024)):
                    _contig_batch_names.append(_cn)
        _contig_prepared = False
        for name in ordered_names:
            if name not in write_plan:
                continue
            shape, _, arr, arr_dtype = write_plan[name]
            _t0 = _time.time()
            _is_3d_face_name = name in _face_3d_names and len(shape) == 3 and shape[1] == shape[2]
            if (not _contig_prepared) and _contig_batch_names and (name in _contig_batch_names):
                _contig_prepared = True
                if hasattr(io, "prepare_contig_write"):
                    io.prepare_contig_write(tuple(_contig_batch_names))

            def _write_1q_maybe_contig(
                slab_1q,
                q_idx: int,
                *,
                delete: bool = True,
                _nm=name,
                _sh=shape,
                _is3d=_is_3d_face_name,
            ):
                mu_p = int(slab_1q.shape[1]) if hasattr(slab_1q, "shape") and len(slab_1q.shape) == 3 else 0
                if _is3d and mu_p > 0 and mu_p == int(slab_1q.shape[2]) and (mu_p % _world == 0):
                    if io.prepare_contig_write((_nm,)):
                        io.write_slab(
                            _nm,
                            slab_1q,
                            offset=(int(q_idx), 0, 0),
                            valid_shape=(1, int(_sh[1]), int(_sh[2])),
                            async_contig=True,
                            overlap=True,
                            delete=bool(delete),
                        )
                        return
                write_1q_face_sharded(io, _nm, slab_1q, mesh, offset_q=int(q_idx))

            if _is_host_spill(arr):
                nq_w = int(arr.shape[0])
                for q0 in range(nq_w):
                    slab = _slice_host_spill(arr, q0, q0 + 1)
                    try:
                        _write_1q_maybe_contig(slab, q0)
                    finally:
                        if isinstance(slab, jax.Array) and not slab.is_deleted():
                            slab.delete()
                        del slab
            elif (hasattr(arr, "values") and hasattr(arr, "n_full")
                  and _is_host_spill(arr.values)):
                _stream_unfold_host_spill_1q(
                    arr.values,
                    irr_idx=arr.irr_idx,
                    sym_idx=arr.sym_idx,
                    sym_perm=arr.sym_perm,
                    L_table=arr.L_table,
                    q_irr_frac=arr.q_irr_frac,
                    n_sym_spatial=int(arr.n_sym_spatial),
                    mesh_xy=mesh,
                    trs_rule=arr.trs_rule,
                    on_row=lambda q_full, row_q: _write_1q_maybe_contig(row_q, q_full),
                )
            elif (name in _psi_4d_names
                  and isinstance(arr, jax.Array) and arr.ndim == 4):
                write_psi_parent_sharded(io, name, arr, mesh)
            elif (_is_3d_face_name
                  and isinstance(arr, jax.Array) and arr.ndim == 3
                  and int(arr.nbytes) // _world > 256 * 1024 * 1024):
                nq_w = int(arr.shape[0])
                for q0 in range(nq_w):
                    slab = arr if nq_w == 1 else arr[q0:q0 + 1]
                    try:
                        _write_1q_maybe_contig(slab, q0, delete=(slab is not arr))
                    finally:
                        if slab is not arr and isinstance(slab, jax.Array) and not slab.is_deleted():
                            slab.delete()
                        del slab
            else:
                io.write_slab(
                    name, arr,
                    async_contig=bool(
                        getattr(io, "d2h_done_on_submit", False) and (name in _early_alloc_names)
                    ),
                )
            _log_restart_write(name, shape, arr_dtype, _time.time() - _t0)
    except BaseException as exc:
        io._context_error = exc
        if getattr(io, "_backend", None) is not None:
            io._backend._context_error = exc
        try:
            try:
                io.close()
            except BaseException as close_exc:
                log.debug(
                    "  [restart_bundle] open_restart_bundle_v3_session error close suppressed: %s",
                    close_exc,
                )
        finally:
            for _arr in owned_device_arrays:
                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                    _arr.delete()
        raise

    return _AsyncRestartWriteSession(
        filename=filename,
        io=io,
        qirr=qirr,
        n_rmu_logical=int(n_rmu_logical),
        v_touched=V_qmunu is not None,
        v_scr_touched=V_scr_on_disk is not None,
        w0_touched=(W0_qmunu is not None or init_W0),
        w0_ready=W0_qmunu is not None,
        owned_device_arrays=tuple(owned_device_arrays),
        t_started=_t_open_start,
        open_elapsed_s=max(0.0, _time.perf_counter() - _t_open_start),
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
    """Authenticate canonical parent faces and unfold only the selected BSE bands.

    The deck's centroid rows may lie on any lattice (``LoadedCentroids.lattice``):
    the digest, the band metadata, the orbit packing and the k-unfold plan all
    take it, and the faces are read from the restart, not sampled here.
    """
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
    wfn = WfnLoader(cfg.paths.wfn_file, mesh=mesh_xy)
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
    pop_rel = _populated_psi_band_range_rel(f)
    if pop_rel is not None:
        return int(f["enk_full"].shape[1])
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
        coulomb_policy=_read_coulomb_policy_from_open_h5(f),
        artifact_identity=read_artifact_identity(f),
        w0_provenance=_read_w0_provenance_from_open_h5(f),
        window_receipt=_extract_window_receipt(f),
        psi_populated_band_range_rel=_populated_psi_band_range_rel(f),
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
    """Read screened-interaction series and ``w_band_tail`` labels from an open HDF5 handle."""
    out = {name: (_series_attr(f[name]) if name in f else None)
           for name in W_SERIES_MEMBERS}
    out["present"] = tuple(name for name in W_SERIES_MEMBERS if name in f)
    out["gw"] = _series_attr(f, "gw_screening_diagrams")
    out["gw_compute_mode"] = _series_attr(f, "gw_compute_mode")
    out["w_band_tail"] = _series_attr(f["W0_qmunu"], "w_band_tail") if "W0_qmunu" in f else None
    out["w0_lr_band_tail"] = _series_attr(f["W0_lr"], "w_band_tail") if "W0_lr" in f else None
    out["ladder_stored"] = bool(
        LADDER_W0 in f and f[LADDER_W0].attrs.get("W0_ready", False)
        and LADDER_WHEAD in f)
    return out


def read_w0_provenance(filename) -> dict:
    """The stored screened interaction's series labels, without reading W.

    Returns ``{"W0_qmunu", "whead", "W0_lr"}`` (each the member's own
    ``screening_diagrams`` stamp, ``None`` if absent or unstamped), ``"gw"``
    (the producing run's Sigma series, file attribute
    ``gw_screening_diagrams``), ``"gw_compute_mode"``, and ``"w_band_tail"`` /
    ``"w0_lr_band_tail"`` (each member's ``w_band_tail`` stamp, ``None`` if
    absent or unstamped).  ``None`` means the file predates the stamp; every
    LORRAX producer up to the stamp stored an RPA-series W(0) (the Dyson route,
    the tangential model at omega = 0, the ladder's RPA rung, or BerkeleyGW's
    projected epsilon).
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
    bt = prov.get("w_band_tail")
    if bt is not None and bt != "off":
        text += f" with w_band_tail ({bt})"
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
    file must agree with each other: a W0 body and a head or long-range
    channel of different series (or differing ``w_band_tail`` stamps between
    ``W0_qmunu`` and ``W0_lr``) are a torn file, refused for every ``want``.
    Returns the provenance.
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
    if "W0_qmunu" in prov["present"] and "W0_lr" in prov["present"]:
        w0_bt = prov.get("w_band_tail") or "off"
        lr_bt = prov.get("w0_lr_band_tail") or "off"
        if w0_bt != lr_bt:
            raise ValueError(
                f"GATE w0_band_tail_torn: got: {filename} has W0_qmunu w_band_tail = {w0_bt!r} "
                f"and W0_lr w_band_tail = {lr_bt!r}; want: matching w_band_tail stamps on "
                f"W0_qmunu and W0_lr (or no W0_lr when w_band_tail is active); why: W0_qmunu "
                f"and W0_lr would describe two different screened interactions; fix: regenerate "
                f"the ISDF tensor file with one GW run.")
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


def read_interaction_qirr(filename, kind, mesh_xy, *, nohead=False):
    """A persisted interaction kept on its stored q-wedge as a ``QirrOperator``.

    Reads ONLY the stored ``(nq_irr, μ_pad, ν_pad)`` wedge at ``P(None, 'x', 'y')``
    (or full zone wrapped as ``QirrOperator.whole_zone`` when stored full-BZ),
    avoiding full-BZ 5-D ``(μ_pad, ν_pad, kx, ky, kz)`` materialization for
    consumers that only unfold single-Q tiles on demand.
    """
    from .slab_io import SlabIO
    from symmetry_maps import QirrOperator, dataset_q_storage, read_tables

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
        filename, stage=f"restart.read_interaction_qirr/{kind}",
        read=_read_meta, mesh=mesh_xy)
    tables = _unpack_qirr_tables(packed_tbl)
    if len(ds_shape) != 3:
        raise ValueError(_REGENERATE)
    mu_tag = padded_mu_axis(int(ds_shape[-1]), mesh_xy)
    n_pad = mu_tag.carrier
    spec = P(None, "x", "y")
    with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
        wedge = io.read_slab(
            name, shape=(int(ds_shape[0]), n_pad, n_pad), dtype=ds_dtype,
            offset=(0, 0, 0), mesh=mesh_xy, partition_spec=spec)
    for axis in (-2, -1):
        authenticate_axis(wedge, mu_tag, axis=axis,
                          where=f"read_interaction_qirr dataset {name!r}")
    if tables is None:
        return QirrOperator.whole_zone(wedge, trs_rule="conj")
    return QirrOperator.from_tables(wedge, tables.padded(int(n_pad)))


def read_wavefunctions(filename, input_file, mesh_xy, *, bands=None,
                       family="charge", sym=None, header=None,
                       unfold: bool = True):
    """Return full-k (or parent-k when ``unfold=False``) ψ(k, band, spin, μ_X).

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
        if "psi_populated_band_range_rel" in header:
            pop_rel = header["psi_populated_band_range_rel"]
        else:
            def _read_pop_only():
                with open_h5_settled(filename, "r") as f:
                    return _populated_psi_band_range_rel(f)
            pop_rel = rank0_read_payload(
                filename, stage=f"restart.read_wavefunctions/{name}/pop",
                read=_read_pop_only, mesh=mesh_xy)
    else:
        def _read_wfn_meta():
            with open_h5_settled(filename, "r") as f:
                _require_current(f)
                return (tuple(int(s) for s in f[name].shape), f[name].dtype,
                        _populated_psi_band_range_rel(f))

        shape, dtype, pop_rel = rank0_read_payload(
            filename, stage=f"restart.read_wavefunctions/{name}",
            read=_read_wfn_meta, mesh=mesh_xy)
    if bands is None:
        bands = np.arange(shape[1])
    bands = np.asarray(bands, dtype=np.int64)
    if (bands.size == 0 or bands[0] < 0 or bands[-1] >= shape[1]
            or not np.array_equal(bands, np.arange(bands[0], bands[0]+bands.size))):
        raise ValueError("Bundle wavefunction bands must be a nonempty contiguous stored window")
    _check_populated_psi_band_range(
        pop_rel, int(bands[0]), int(bands[-1]) + 1, src=str(filename))
    width = padded_mu_extent(shape[-1], mesh_xy)
    spec = P(None, None, None, "x")
    with SlabIO(filename, mode="r", mesh=mesh_xy) as io:
        face = io.read_slab(name, shape=(shape[0], bands.size, shape[2], width),
            dtype=dtype, offset=(0, int(bands[0]), 0, 0), mesh=mesh_xy,
            partition_spec=spec)
    if not unfold:
        return face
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
            has_w0 = "W0_qmunu" in f
            meta.update(n_z=int(g.attrs["n_z"]), sys_dim=int(g.attrs["sys_dim"]),
                        head_kernel=str(g.attrs["head_kernel"]),
                        w_band_tail=_series_attr(g, "w_band_tail"),
                        w0_band_tail=(_series_attr(f["W0_qmunu"], "w_band_tail")
                                      if has_w0 else None))
            from symmetry_maps import dataset_q_storage, read_tables
            tbl = (read_tables(f, "W0_qmunu")
                   if has_w0 and dataset_q_storage(f["W0_qmunu"]) == "ibz" else None)
            return meta, sh, dt, _pack_qirr_tables(tbl), has_w0

    loaded = rank0_read_payload(
        filename, stage="restart.read_lr_channels/meta",
        read=_read_lr_meta, mesh=mesh)
    if loaded is None:
        return None
    out, shape, dtype, packed_tbl, has_w0 = loaded
    if has_w0:
        w0_bt = out.get("w0_band_tail") or "off"
        lr_bt = out.get("w_band_tail") or "off"
        if w0_bt != lr_bt:
            raise ValueError(
                f"GATE w0_band_tail_torn: got: {filename} has W0_qmunu w_band_tail = {w0_bt!r} "
                f"but W0_lr w_band_tail = {lr_bt!r}; want: matching w_band_tail provenance across "
                "W0_qmunu and W0_lr; why: a torn restart file mixes screened interactions from "
                "different band-tail configurations; fix: rerun GW cleanly to regenerate W0_qmunu "
                "and W0_lr together.")
    out["tables"] = _unpack_qirr_tables(packed_tbl)
    from runtime.padding import padded_mu_extent
    from .slab_io import SlabIO
    with SlabIO(filename, mode="r", mesh=mesh) as io:
        out["Ft"] = io.read_slab(f"{LR_CHANNELS_GROUP}/Ft",
            shape=shape[:-1]+(padded_mu_extent(shape[-1], mesh),), dtype=dtype,
            partition_spec=P(None, None, ("x", "y")))
    return out


def _read_bare_lr_meta_from_open_h5(f) -> dict | None:
    """Read ``W0_lr_bare`` metadata from an already-open HDF5 handle, or ``None`` if absent.

    Returns ``None`` ONLY when ``W0_lr_bare`` is absent; raises ``ValueError``
    (``GATE restart_w0_lr_bare_corrupt``) if the group exists but is incomplete
    or malformed.
    """
    from .tagged_arrays import BARE_LR_CHANNELS_GROUP

    if BARE_LR_CHANNELS_GROUP not in f:
        return None
    g = f[BARE_LR_CHANNELS_GROUP]
    missing_ds = [k for k in ("F", "q_frac", "bvec", "gvec") if k not in g]
    missing_at = [k for k in ("sys_dim", "n_z", "cell_volume") if k not in g.attrs]
    if missing_ds or missing_at:
        raise ValueError(
            f"GATE restart_w0_lr_bare_corrupt: {getattr(f, 'filename', '<h5>')}: "
            f"{BARE_LR_CHANNELS_GROUP} group is present but incomplete "
            f"(missing datasets={missing_ds}, missing attrs={missing_at})."
        )
    f_shape = tuple(int(s) for s in g["F"].shape)
    if len(f_shape) != 3:
        raise ValueError(
            f"GATE restart_w0_lr_bare_corrupt: {getattr(f, 'filename', '<h5>')}: "
            f"{BARE_LR_CHANNELS_GROUP}/F has shape {f_shape}; expected 3D (n_q, n_L, n_rmu)."
        )
    n_rmu = int(g.attrs.get("n_rmu_logical", f_shape[-1]))
    if n_rmu != f_shape[-1]:
        raise ValueError(
            f"GATE restart_w0_lr_bare_corrupt: {getattr(f, 'filename', '<h5>')}: "
            f"{BARE_LR_CHANNELS_GROUP} n_rmu_logical={n_rmu} != F.shape[-1]={f_shape[-1]}."
        )
    out = {
        "q_frac": np.ascontiguousarray(g["q_frac"][()], dtype=np.float64),
        "bvec": np.ascontiguousarray(g["bvec"][()], dtype=np.float64),
        "gvec": np.ascontiguousarray(g["gvec"][()], dtype=np.int32),
        "sys_dim": int(g.attrs["sys_dim"]),
        "n_z": int(g.attrs["n_z"]),
        "cell_volume": float(g.attrs["cell_volume"]),
        "n_rmu": n_rmu,
        "F_shape": f_shape,
        "F_dtype": np.dtype(g["F"].dtype),
    }
    for _sk in ("centroid_md5", "wfn_id"):
        if _sk in g.attrs:
            _sv = g.attrs[_sk]
            if isinstance(_sv, bytes):
                _sv = _sv.decode("utf-8", "replace")
            _sv_s = str(_sv).strip()
            if _sv_s:
                out[_sk] = _sv_s
    if "zeta_cutoff" in g.attrs:
        out["zeta_cutoff"] = float(g.attrs["zeta_cutoff"])
    return out


def _read_bare_lr_on_slab_io(io, bare_meta: dict, mesh_xy) -> dict:
    """Read ``W0_lr_bare/F`` from an open ``SlabIO`` handle and spill immediately to host."""
    from common.collectives import spill_to_host
    from runtime.padding import padded_mu_extent
    from .tagged_arrays import BARE_LR_CHANNELS_GROUP

    f_shape = tuple(int(s) for s in bare_meta["F_shape"])
    n_rmu = int(bare_meta["n_rmu"])
    carrier = int(padded_mu_extent(n_rmu, mesh_xy))
    F_dev = io.read_slab(
        f"{BARE_LR_CHANNELS_GROUP}/F",
        shape=(f_shape[0], f_shape[1], carrier),
        dtype=bare_meta["F_dtype"],
        mesh=mesh_xy,
        partition_spec=P(None, None, ("x", "y")),
    )
    jax.block_until_ready(F_dev)
    out = {
        "F_spill": spill_to_host(F_dev),
        "q_frac": bare_meta["q_frac"],
        "bvec": bare_meta["bvec"],
        "cell_volume": float(bare_meta["cell_volume"]),
        "sys_dim": int(bare_meta["sys_dim"]),
        "n_z": int(bare_meta["n_z"]),
        "gvec": bare_meta["gvec"],
        "n_rmu": n_rmu,
        "mesh_shape": (int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])),
        "device_ids": tuple(int(d.id) for d in np.asarray(mesh_xy.devices).flat),
    }
    for _pk in ("centroid_md5", "wfn_id", "zeta_cutoff"):
        if _pk in bare_meta and bare_meta[_pk] is not None:
            out[_pk] = bare_meta[_pk]
    return out


def read_bare_lr_channels(filename, *, mesh):
    """Bare long-range channel rows (group ``W0_lr_bare``) spilled to host, or ``None``.

    Rank-0 existence check runs inside ``rank0_read_payload`` so every rank
    takes the exact same collective branch even if ``filename`` is absent.
    """
    def _read_meta():
        if not os.path.isfile(filename):
            return None
        with open_h5_settled(filename, "r") as f:
            assert_committed(f, path=filename)
            return _read_bare_lr_meta_from_open_h5(f)

    bare_meta = rank0_read_payload(
        filename, stage="restart.read_bare_lr_channels/meta",
        read=_read_meta, mesh=mesh)
    if bare_meta is None:
        return None
    from .slab_io import SlabIO
    with SlabIO(filename, mode="r", mesh=mesh) as io:
        return _read_bare_lr_on_slab_io(io, bare_meta, mesh)


def _decode_utf8_scalar(raw) -> str:
    if isinstance(raw, (bytes, np.bytes_)):
        return bytes(raw).decode("utf-8", "replace")
    if isinstance(raw, np.ndarray):
        if raw.dtype.kind == "S":
            return bytes(raw.tobytes()).decode("utf-8", "replace").rstrip("\x00")
        return str(raw.item())
    return str(raw)


def _read_zeta_vq_lr_meta_from_open_h5(f) -> dict | None:
    """Read ``zeta_vq_lr`` metadata from an open HDF5 handle, or ``None`` if absent."""
    if ZETA_VQ_LR_GROUP not in f:
        return None
    g = f[ZETA_VQ_LR_GROUP]
    missing_ds = [k for k in ("zeta", "gvec", "q_frac") if k not in g]
    req_attrs = (
        "alpha", "eps_lr", "e_cut_fit", "n_z", "bvec", "adot",
        "cell_volume", "zeta_cutoff_ry", "n_rmu_logical",
    )
    missing_at = [k for k in req_attrs if k not in g.attrs]
    if missing_ds or missing_at:
        raise ValueError(
            f"GATE restart_zeta_vq_lr_corrupt: {getattr(f, 'filename', '<h5>')}: "
            f"{ZETA_VQ_LR_GROUP} group is present but incomplete "
            f"(missing datasets={missing_ds}, missing attrs={missing_at})."
        )
    z_shape = tuple(int(s) for s in g["zeta"].shape)
    if len(z_shape) != 3:
        raise ValueError(
            f"GATE restart_zeta_vq_lr_corrupt: {getattr(f, 'filename', '<h5>')}: "
            f"{ZETA_VQ_LR_GROUP}/zeta has shape {z_shape}; expected 3D (n_q, n_rmu, nG_lr)."
        )
    n_rmu = int(g.attrs["n_rmu_logical"])
    if n_rmu != z_shape[1]:
        raise ValueError(
            f"GATE restart_zeta_vq_lr_corrupt: {getattr(f, 'filename', '<h5>')}: "
            f"{ZETA_VQ_LR_GROUP} n_rmu_logical={n_rmu} != zeta.shape[1]={z_shape[1]}."
        )
    gvec = np.ascontiguousarray(g["gvec"][()], dtype=np.int32)
    q_frac = np.ascontiguousarray(g["q_frac"][()], dtype=np.float64)
    bvec = np.ascontiguousarray(g.attrs["bvec"], dtype=np.float64)
    adot = np.ascontiguousarray(g.attrs["adot"], dtype=np.float64)
    if gvec.shape != (3, z_shape[2]) or q_frac.shape != (z_shape[0], 3) or bvec.shape != (3, 3) or adot.shape != (3, 3):
        raise ValueError(
            f"GATE restart_zeta_vq_lr_corrupt: {getattr(f, 'filename', '<h5>')}: "
            f"{ZETA_VQ_LR_GROUP} metadata shapes disagree with zeta shape {z_shape}."
        )
    out = {
        "gvec": gvec,
        "q_frac": q_frac,
        "alpha": float(g.attrs["alpha"]),
        "eps_lr": float(g.attrs["eps_lr"]),
        "e_cut_fit": float(g.attrs["e_cut_fit"]),
        "n_z": int(g.attrs["n_z"]),
        "bvec": bvec,
        "adot": adot,
        "cell_volume": float(g.attrs["cell_volume"]),
        "zeta_cutoff_ry": float(g.attrs["zeta_cutoff_ry"]),
        "n_rmu_logical": n_rmu,
        "n_q": int(z_shape[0]),
        "nG_lr": int(z_shape[2]),
        "zeta_shape": z_shape,
        "zeta_dtype": np.dtype(g["zeta"].dtype),
    }
    if "q_storage" in g.attrs:
        qs = _decode_utf8_scalar(g.attrs["q_storage"]).strip()
        if qs:
            out["q_storage"] = qs
    return out


def read_zeta_vq_lr_meta(filename, *, mesh=None) -> dict | None:
    """Read ``zeta_vq_lr`` metadata without loading the ``zeta`` tensor, or ``None`` if absent."""
    def _read_meta():
        if not os.path.isfile(filename):
            return None
        with open_h5_settled(filename, "r") as f:
            assert_committed(f, path=filename)
            return _read_zeta_vq_lr_meta_from_open_h5(f)

    return rank0_read_payload(
        filename, stage="restart.read_zeta_vq_lr_meta",
        read=_read_meta, mesh=mesh)


def read_zeta_vq_lr(filename, *, mesh, spill_to_host: bool = True) -> dict | None:
    """Read 2D-slab low-G shell ``zeta_vq_lr`` from a restart bundle, or ``None`` if absent."""
    meta = read_zeta_vq_lr_meta(filename, mesh=mesh)
    if meta is None:
        return None
    from common.collectives import spill_to_host as _spill_to_host
    from .slab_io import SlabIO

    z_shape = tuple(int(s) for s in meta["zeta_shape"])
    n_rmu = int(meta["n_rmu_logical"])
    carrier = int(padded_mu_extent(n_rmu, mesh))
    with SlabIO(filename, mode="r", mesh=mesh) as io:
        z_dev = io.read_slab(
            f"{ZETA_VQ_LR_GROUP}/zeta",
            shape=(z_shape[0], carrier, z_shape[2]),
            dtype=meta["zeta_dtype"],
            mesh=mesh,
            partition_spec=P(None, ("x", "y"), None),
        )
        jax.block_until_ready(z_dev)
    out = dict(meta)
    if spill_to_host:
        out["zeta_spill"] = _spill_to_host(z_dev)
    else:
        out["zeta"] = z_dev
    out["mesh_shape"] = (int(mesh.shape["x"]), int(mesh.shape["y"]))
    out["device_ids"] = tuple(int(d.id) for d in np.asarray(mesh.devices).flat)
    return out


def read_zeta_vq_lr_q_slice(
    filename,
    q_index: int,
    *,
    mesh,
    meta: dict | None = None,
    io=None,
):
    """Collectively read one q-slice ``(1, mu_pad, nG_lr)`` of ``zeta_vq_lr/zeta``."""
    if meta is None:
        meta = read_zeta_vq_lr_meta(filename, mesh=mesh)
        if meta is None:
            raise ValueError(
                f"read_zeta_vq_lr_q_slice: {filename} does not contain {ZETA_VQ_LR_GROUP}."
            )
    z_shape = tuple(int(s) for s in meta["zeta_shape"])
    q_i = int(q_index)
    if not (0 <= q_i < z_shape[0]):
        raise IndexError(
            f"read_zeta_vq_lr_q_slice: q_index={q_i} out of bounds for n_q={z_shape[0]}."
        )
    carrier = int(padded_mu_extent(int(meta["n_rmu_logical"]), mesh))

    def _do_read(handle):
        return handle.read_slab(
            f"{ZETA_VQ_LR_GROUP}/zeta",
            shape=(1, carrier, z_shape[2]),
            dtype=meta["zeta_dtype"],
            offset=(q_i, 0, 0),
            mesh=mesh,
            partition_spec=P(None, ("x", "y"), None),
        )

    if io is not None:
        return _do_read(io)
    from .slab_io import SlabIO
    with SlabIO(filename, mode="r", mesh=mesh) as slab_io:
        return _do_read(slab_io)


def _read_zeta_fit_provenance_from_open_h5(f) -> dict | None:
    """Read ``zeta_fit_provenance`` UTF-8 JSON dict from an open HDF5 handle, or ``None``."""
    if ZETA_FIT_PROVENANCE_DATASET not in f:
        return None
    text = _decode_utf8_scalar(f[ZETA_FIT_PROVENANCE_DATASET][()]).strip()
    if not text:
        return None
    return json.loads(text)


def read_zeta_fit_provenance_from_bundle(filename, *, mesh=None) -> dict | None:
    """Read ``zeta_fit_provenance`` from a restart bundle, or ``None`` if absent."""
    def _read():
        if not os.path.isfile(filename):
            return None
        with open_h5_settled(filename, "r") as f:
            assert_committed(f, path=filename)
            return _read_zeta_fit_provenance_from_open_h5(f)

    return rank0_read_payload(
        filename, stage="restart.read_zeta_fit_provenance",
        read=_read, mesh=mesh)


def _read_zeta_fit_metadata_from_open_h5(f) -> dict:
    """Read lightweight zeta-fit provenance & geometry metadata from an open HDF5 handle."""
    rmu_idx = None
    rmu_attrs: dict = {}
    if R_MU_FFT_IDX_DATASET in f:
        ds = f[R_MU_FFT_IDX_DATASET]
        rmu_idx = np.ascontiguousarray(ds[()], dtype=np.int32)
        if "centroid_lattice" in ds.attrs:
            _raw_lat = ds.attrs["centroid_lattice"]
            if isinstance(_raw_lat, (str, bytes, np.str_, np.bytes_)):
                rmu_attrs["centroid_lattice"] = _decode_utf8_scalar(_raw_lat).strip()
            else:
                rmu_attrs["centroid_lattice"] = tuple(int(x) for x in np.asarray(_raw_lat).reshape(-1))
        if "fft_grid" in ds.attrs:
            rmu_attrs["fft_grid"] = tuple(int(x) for x in np.asarray(ds.attrs["fft_grid"]).reshape(-1))
    return {
        "zeta_fit_provenance": _read_zeta_fit_provenance_from_open_h5(f),
        "zeta_cutoff_ry": (
            float(np.asarray(f[ZETA_CUTOFF_RY_DATASET])[()])
            if ZETA_CUTOFF_RY_DATASET in f else None
        ),
        "r_mu_fft_idx": rmu_idx,
        "r_mu_fft_idx_attrs": rmu_attrs,
        "sym_matrices": (
            np.ascontiguousarray(f[SYM_MATRICES_DATASET][()], dtype=np.int32)
            if SYM_MATRICES_DATASET in f else None
        ),
    }


def read_zeta_fit_metadata_from_bundle(filename, *, mesh=None) -> dict:
    """Read lightweight zeta-fit metadata (provenance, cutoff, r_mu_fft_idx, sym_matrices)."""
    def _read():
        if not os.path.isfile(filename):
            return {
                "zeta_fit_provenance": None,
                "zeta_cutoff_ry": None,
                "r_mu_fft_idx": None,
                "r_mu_fft_idx_attrs": {},
                "sym_matrices": None,
            }
        with open_h5_settled(filename, "r") as f:
            assert_committed(f, path=filename)
            return _read_zeta_fit_metadata_from_open_h5(f)

    return rank0_read_payload(
        filename, stage="restart.read_zeta_fit_metadata",
        read=_read, mesh=mesh)


@functools.lru_cache(maxsize=32)
def _slice_band_window_kernel(sharding, start: int, stop: int):
    """Zero-comm on-device slice along the replicated band axis."""
    return jax.jit(lambda x: x[:, start:stop], out_shardings=sharding)


def _read_bse_psi_pair(filename, input_file, mesh_xy, val_indices, cond_indices,
                       *, sym=None, header=None, unfold: bool = True):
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
    if not unfold:
        extra["unfold"] = False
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
                     sym=None, header=None, unfold_psi: bool = True,
                     full_exchange_mode: str = "qgrid"):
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
            sym=sym, header=m, unfold=unfold_psi)
    grid = tuple(int(n) for n in m["grid"])
    # Γ's exchange tile alone; the full-zone V (or compact QirrOperator) only when asked.
    V0 = read_interaction_gamma(filename, "bare", mesh_xy, nohead=nohead)
    if not full_exchange:
        V_full = None
    elif full_exchange_mode == "qirr":
        V_full = read_interaction_qirr(filename, "bare", mesh_xy, nohead=nohead)
    elif full_exchange_mode == "qgrid":
        V_full = read_interaction_qgrid(filename, "bare", mesh_xy, grid, nohead=nohead)
    else:
        raise ValueError(f"read_bse_payload: unknown full_exchange_mode={full_exchange_mode!r}")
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
    pop_rel = m.get("psi_populated_band_range_rel")
    if pop_rel is not None:
        pop_lo, pop_hi = int(pop_rel[0]), int(pop_rel[1])
        band_ids = np.arange(pop_lo, pop_hi, dtype=np.int64)
        enk_out = m["energies"][:, pop_lo:pop_hi]
        bw_raw = m["band_window"]
        if bw_raw is not None:
            bw_arr = np.asarray(bw_raw, dtype=np.int64).copy()
            b0_abs = int(bw_arr[0])
            bw_arr[0] = b0_abs + pop_lo
            bw_arr[1] = max(bw_arr[0], min(bw_arr[1], b0_abs + pop_hi))
            bw_arr[3] = max(bw_arr[2], min(bw_arr[3], b0_abs + pop_hi))
            bw_arr[4] = b0_abs + pop_hi
            bw_out = bw_arr
        else:
            bw_out = bw_raw
    else:
        band_ids = np.arange(nb, dtype=np.int64)
        enk_out = m["energies"][:, :nb]
        bw_out = m["band_window"]
    full = read_wavefunctions(filename, input_file, mesh_xy, bands=band_ids)
    width = int(m["centroid_count"])
    carrier = int(padded_mu_extent(width, mesh_xy))
    canonical = _canonical_coarse_psi(mesh_xy, width, carrier)

    payload = {"psi": canonical(full), "kgrid": m["grid"],
               "enk": enk_out, "band_window": bw_out,
               "n_mu_logical": width}
    if include_interactions:
        payload["Vqmunu"] = read_interaction(filename, "bare", mesh_xy)
        payload["W0"] = (read_interaction(filename, "screened", mesh_xy)
                         if m["screened_ready"] else None)
    return payload


from ._slab_io_contig import _face_zeros_1q_program


@functools.lru_cache(maxsize=32)
def _strip_alltoall_whole_program(mesh_xy):
    """One-strip ``P(None, ('x', 'y'), None) -> P(None, 'x', 'y')`` via ``all_to_all('y')``."""
    import lxkit
    from jax import shard_map

    def _local(strip):
        return lxkit.all_to_all(strip, "y", split_axis=2, concat_axis=1, tiled=True)

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=P(None, ("x", "y"), None),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))


@functools.lru_cache(maxsize=64)
def _strip_scatter_1q_program(mesh_xy, take_rows: int | None = None):
    """Scatter one contiguous row strip into a pre-allocated ``P(None, 'x', 'y')`` 1-q face."""
    import lxkit
    from jax import shard_map

    tr = None if take_rows is None else int(take_rows)

    def _local(dst, strip, target_ix, local_r0):
        # strip: (1, s, mu_pad) at P(None, ('x', 'y'), None) -> y_tile: (1, py * s, mu_pad / py)
        y_tile = lxkit.all_to_all(strip, "y", split_axis=2, concat_axis=1, tiled=True)
        # Gather strip rows along 'x' -> (1, px * py * s, mu_pad / py) bounded by strip_bytes
        x_tile = jax.lax.all_gather(y_tile, "x", axis=1, tiled=True)
        if tr is not None:
            x_tile = jax.lax.dynamic_slice_in_dim(x_tile, 0, tr, axis=1)
        return jax.lax.cond(
            jax.lax.axis_index("x") == target_ix,
            lambda d: jax.lax.dynamic_update_slice_in_dim(d, x_tile, local_r0, axis=1),
            lambda d: d,
            dst,
        )

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(None, ("x", "y"), None), P(), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        sm, donate_argnums=(0,),
        out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")),
    )


def read_1q_face_sharded(
    slab_io,
    dataset_name: str,
    q_slot: int,
    mu_logical: int,
    mu_pad: int,
    mesh_xy,
    *,
    dtype=np.complex128,
    strip_bytes: int = 256 * 1024 * 1024,
):
    """Read ONE ``q`` face ``(1, mu_logical, mu_logical)`` directly into ``P(None, 'x', 'y')``.

    When ``mu_logical * mu_logical * itemsize / P > strip_bytes`` (default 256 MiB,
    strictly ``<= _H2D_CHUNK_BYTES = 512 MiB`` so PJRT pinned-pool bursts stay bounded),
    reads in contiguous ``P``-aligned row strips at ``P(None, ('x', 'y'), None)``
    (keeping per-rank host RAM and device staging ``<= strip_bytes``) and scatters
    each strip via ``all_to_all('y')`` into the pre-allocated ``(1, mu_pad/px, mu_pad/py)``
    GPU tile.  Otherwise reads the 1-q slab directly via ``SlabIO.read_slab``.
    """
    mu_l = int(mu_logical)
    mu_p = int(mu_pad)
    q_idx = int(q_slot)
    dt = np.dtype(dtype)
    px = int(mesh_xy.shape["x"])
    py = int(mesh_xy.shape["y"])
    world = px * py
    if mu_p < mu_l or mu_p % px or mu_p % py:
        raise ValueError(
            f"read_1q_face_sharded({dataset_name!r}): mu_pad={mu_p} must be >= "
            f"mu_logical={mu_l} and divisible by ({px}, {py})")

    face_bytes_per_rank = (mu_l * mu_l * int(dt.itemsize)) / max(world, 1)
    direct_ok = (face_bytes_per_rank <= float(strip_bytes)) or (world == 1)
    if direct_ok:
        return slab_io.read_slab(
            dataset_name,
            shape=(1, mu_p, mu_p),
            valid_shape=(1, mu_l, mu_l),
            offset=(q_idx, 0, 0),
            dtype=dt,
            mesh=mesh_xy,
            partition_spec=P(None, "x", "y"),
        )

    ml = mu_p // px
    # Bound the post-x-gather tile (strip_rows * (mu_p / py) * itemsize =
    # px * s * mu_p * itemsize) by strip_bytes on the PHDF5 fallback path.
    # (Contiguous HDF5 reads bypass this path via SlabIO.open_prefetch POSIX pread.)
    denom = max(1, int(px) * int(mu_p) * int(dt.itemsize))
    s_budget = max(1, int(strip_bytes) // denom)
    if ml < world:
        if mu_p % world != 0:
            return slab_io.read_slab(
                dataset_name,
                shape=(1, mu_p, mu_p),
                valid_shape=(1, mu_l, mu_l),
                offset=(q_idx, 0, 0),
                dtype=dt,
                mesh=mesh_xy,
                partition_spec=P(None, "x", "y"),
            )
        # Tiny matrix (mu_p < px * world): whole face fits in ONE P-aligned strip with zero x-gather.
        strip = slab_io.read_slab(
            dataset_name,
            shape=(1, mu_p, mu_p),
            valid_shape=(1, mu_l, mu_l),
            offset=(q_idx, 0, 0),
            dtype=dt,
            mesh=mesh_xy,
            partition_spec=P(None, ("x", "y"), None),
        )
        out = _strip_alltoall_whole_program(mesh_xy)(strip)
        strip.delete()
        return out

    s_max = max(1, ml // world)
    s = min(s_max, s_budget)
    strip_rows = world * s  # <= ml, multiple of P
    dst = _face_zeros_1q_program(mesh_xy, mu_p, jnp.dtype(dt))()
    scatter_full = _strip_scatter_1q_program(mesh_xy)
    rep_sh = NamedSharding(mesh_xy, P())
    for target_ix in range(px):
        slab_lo = target_ix * ml
        if slab_lo >= mu_l:
            break
        slab_hi = slab_lo + ml
        r0 = slab_lo
        while r0 < min(slab_hi, mu_l):
            take_rows = min(strip_rows, slab_hi - r0)
            valid_r = max(0, min(take_rows, mu_l - r0))
            if valid_r > 0:
                tail_rows = ((take_rows + world - 1) // world) * world
                strip = slab_io.read_slab(
                    dataset_name,
                    shape=(1, tail_rows, mu_p),
                    valid_shape=(1, valid_r, mu_l),
                    offset=(q_idx, r0, 0),
                    dtype=dt,
                    mesh=mesh_xy,
                    partition_spec=P(None, ("x", "y"), None),
                )
                tx_dev = device_put_process_local_cached(np.int32(target_ix), rep_sh)
                lr_dev = device_put_process_local_cached(np.int32(r0 - slab_lo), rep_sh)
                scatter = (
                    scatter_full if take_rows == tail_rows
                    else _strip_scatter_1q_program(mesh_xy, take_rows)
                )
                dst = scatter(dst, strip, tx_dev, lr_dev)
                strip.delete()
            r0 += take_rows
    return dst


def _is_face_xy_spec(spec, ndim: int) -> bool:
    """True when ``spec`` is ``P(None, 'x', 'y')`` (3D) or ``P(None, 'x', None, 'y')`` (4D)."""
    if spec is None:
        return False
    raw = tuple(spec) + (None,) * max(0, ndim - len(spec))
    def _norm(e):
        if e is None:
            return None
        return (e,) if isinstance(e, str) else tuple(e)
    normed = tuple(_norm(raw[i]) for i in range(ndim))
    if ndim == 3:
        return normed == (None, ("x",), ("y",))
    if ndim == 4:
        return normed == (None, ("x",), None, ("y",))
    return False


@functools.lru_cache(maxsize=32)
def _strip_alltoall_whole_write_program(mesh_xy):
    """Re-tile a whole ``P(None, 'x', 'y')`` 1-q face to ``P(None, ('x', 'y'), None)``."""
    import lxkit
    from jax import shard_map

    def _local(face):
        # face: (1, ml, nl) with ml % py == 0 -> (1, ml // py, py * nl)
        return lxkit.all_to_all(face, "y", split_axis=1, concat_axis=2, tiled=True)

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=P(None, "x", "y"),
        out_specs=P(None, ("x", "y"), None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None)))


@functools.lru_cache(maxsize=64)
def _strip_gather_1q_program(mesh_xy, strip_rows: int, pad_rows: int | None = None):
    """Extract one contiguous ``P``-aligned row strip from a ``P(None, 'x', 'y')`` 1-q face."""
    import lxkit
    from jax import shard_map
    from lxkit import ordered_psum_scatter

    sr = int(strip_rows)
    pr = sr if pad_rows is None else int(pad_rows)
    px = int(mesh_xy.shape["x"])

    def _local(src, target_ix, local_r0):
        # src: (1, ml, nl) at P(None, 'x', 'y') -> x_tile: (1, pr, nl)
        x_tile = jax.lax.dynamic_slice_in_dim(src, local_r0, sr, axis=1)
        if pr > sr:
            x_tile = jnp.pad(x_tile, ((0, 0), (0, pr - sr), (0, 0)))
        if px > 1:
            masked = jnp.where(
                jax.lax.axis_index("x") == target_ix,
                x_tile,
                jnp.zeros((), dtype=x_tile.dtype),
            )
            # Scatter target_ix's rows across 'x' -> (1, py * s, nl)
            y_tile = ordered_psum_scatter(masked, "x", scatter_dimension=1, tiled=True)
        else:
            y_tile = x_tile
        # Exchange 'y' -> (1, s, nu_pad) at P(None, ('x', 'y'), None)
        return lxkit.all_to_all(y_tile, "y", split_axis=1, concat_axis=2, tiled=True)

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(), P()),
        out_specs=P(None, ("x", "y"), None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None)))


def write_1q_face_sharded(
    io,
    dset: str,
    slab_1q,
    mesh,
    *,
    offset_q: int,
    strip_bytes: int = 256 * 1024 * 1024,
    valid_mu: int | None = None,
    valid_nu: int | None = None,
    sync: bool = True,
    pending_out: list | None = None,
) -> bool:
    """Write ONE ``q`` face ``(1, mu_pad, nu_pad)`` from ``P(None, 'x', 'y')`` in bounded strips.

    Mirrors :func:`read_1q_face_sharded`: splits ``mu_local`` rows into bounded
    ``<= strip_bytes`` (default 256 MiB) ``P``-aligned row strips, exchanges into
    ``P(None, ('x', 'y'), None)`` (contiguous file-order row ownership across all
    ``P`` ranks), and calls ``io.write_slab(..., offset=(offset_q, r0, 0))`` so
    ``SlabIO`` hits ``_file_order_plan == "as-is"`` independent Lustre writes with
    bounded ``<= strip_bytes`` phdf5 staging RAM.

    When ``io`` supports asynchronous writes (``retained_previous_write_inputs > 0``),
    pipelines up to 2 strips (``<= 512 MiB`` GPU staging) instead of draining after
    every single strip.  When ``sync=False`` and ``pending_out`` is supplied, leaves
    trailing async strips in flight in ``pending_out`` for caller-managed drain and
    returns ``False``; otherwise drains before returning ``True``.
    """
    q_idx = int(offset_q)
    if (not isinstance(slab_1q, jax.Array) or slab_1q.ndim != 3
            or int(slab_1q.shape[0]) != 1 or mesh is None):
        io.write_slab(dset, slab_1q, offset=(q_idx, 0, 0))
        if sync:
            io.sync_writes()
        return bool(sync)

    mu_p = int(slab_1q.shape[1])
    nu_p = int(slab_1q.shape[2])
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    world = px * py
    ds_shape = getattr(getattr(io, "_backend", None), "_known_shape", lambda _n: None)(dset)
    mu_l = (
        int(valid_mu) if valid_mu is not None
        else (int(ds_shape[1]) if (ds_shape is not None and len(ds_shape) == 3) else mu_p)
    )
    nu_l = (
        int(valid_nu) if valid_nu is not None
        else (int(ds_shape[2]) if (ds_shape is not None and len(ds_shape) == 3) else nu_p)
    )
    v_nu = min(nu_p, nu_l)
    sh = getattr(slab_1q, "sharding", None)
    spec = getattr(sh, "spec", None)
    if world <= 1 or not isinstance(sh, NamedSharding) or not _is_face_xy_spec(spec, 3):
        io.write_slab(
            dset, slab_1q, offset=(q_idx, 0, 0),
            valid_shape=(1, min(mu_p, mu_l), v_nu),
        )
        if sync:
            io.sync_writes()
        return bool(sync)

    itemsize = int(np.dtype(slab_1q.dtype).itemsize)
    face_bytes_per_rank = (mu_p * nu_p * itemsize) / max(world, 1)
    async_depth = int(getattr(io, "retained_previous_write_inputs", 0))
    # Small slabs (<= 64 MiB and <= strip_bytes) already hit _file_order_plan cleanly
    # and preserve async overlap when sync=False.
    if face_bytes_per_rank <= float(strip_bytes) and face_bytes_per_rank <= float(64 * 1024 * 1024):
        io.write_slab(
            dset, slab_1q, offset=(q_idx, 0, 0),
            valid_shape=(1, min(mu_p, mu_l), v_nu),
        )
        if sync:
            io.sync_writes()
        return bool(sync)

    def _delete_strips(strips: list) -> None:
        for st in strips:
            if isinstance(st, jax.Array) and not st.is_deleted():
                st.delete()
        strips.clear()

    if face_bytes_per_rank <= float(strip_bytes):
        if mu_p % world == 0:
            strip = _strip_alltoall_whole_write_program(mesh)(slab_1q)
            try:
                io.write_slab(
                    dset, strip, offset=(q_idx, 0, 0),
                    valid_shape=(1, min(mu_p, mu_l), v_nu),
                )
                if (not sync) and async_depth > 0 and pending_out is not None:
                    pending_out.append(strip)
                    return False
                io.sync_writes()
            except BaseException:
                # Do NOT call collective io.sync_writes() or delete a potentially
                # in-flight strip inside except; SlabIO.close() drains cleanly.
                raise
            if isinstance(strip, jax.Array) and not strip.is_deleted():
                strip.delete()
            return True
        io.write_slab(
            dset, slab_1q, offset=(q_idx, 0, 0),
            valid_shape=(1, min(mu_p, mu_l), v_nu),
        )
        if sync:
            io.sync_writes()
        return bool(sync)

    ml = mu_p // px
    denom = max(1, int(px) * int(nu_p) * itemsize)
    s_budget = max(1, int(strip_bytes) // denom)
    if ml < world:
        if mu_p % world != 0:
            io.write_slab(
                dset, slab_1q, offset=(q_idx, 0, 0),
                valid_shape=(1, min(mu_p, mu_l), v_nu),
            )
            if sync:
                io.sync_writes()
            return bool(sync)
        strip = _strip_alltoall_whole_write_program(mesh)(slab_1q)
        try:
            io.write_slab(
                dset, strip, offset=(q_idx, 0, 0),
                valid_shape=(1, min(mu_p, mu_l), v_nu),
            )
            if (not sync) and async_depth > 0 and pending_out is not None:
                pending_out.append(strip)
                return False
            io.sync_writes()
        except BaseException:
            # Do NOT call collective io.sync_writes() or delete a potentially
            # in-flight strip inside except; SlabIO.close() drains cleanly.
            raise
        if isinstance(strip, jax.Array) and not strip.is_deleted():
            strip.delete()
        return True

    s_max = max(1, ml // world)
    s = min(s_max, s_budget)
    strip_rows = world * s  # <= ml, multiple of P
    gather_strip_full = _strip_gather_1q_program(mesh, strip_rows)
    rep_sh = NamedSharding(mesh, P())
    # Pipeline up to 2 strips (<= 512 MiB GPU staging) inside _CollectiveLane.
    max_in_flight = min(2, async_depth) if async_depth > 0 else 0
    pending: list = []
    try:
        for target_ix in range(px):
            slab_lo = target_ix * ml
            if slab_lo >= mu_l:
                break
            slab_hi = slab_lo + ml
            r0 = slab_lo
            while r0 < min(slab_hi, mu_l):
                take_rows = min(strip_rows, slab_hi - r0)
                valid_r = max(0, min(take_rows, mu_l - r0))
                if valid_r > 0:
                    if max_in_flight > 0 and len(pending) >= max_in_flight:
                        io.sync_writes()
                        _delete_strips(pending)
                    pad_rows = ((take_rows + world - 1) // world) * world
                    gather_strip = (
                        gather_strip_full if take_rows == strip_rows and pad_rows == strip_rows
                        else _strip_gather_1q_program(mesh, take_rows, pad_rows)
                    )
                    tx_dev = device_put_process_local_cached(np.int32(target_ix), rep_sh)
                    lr_dev = device_put_process_local_cached(np.int32(r0 - slab_lo), rep_sh)
                    strip = gather_strip(slab_1q, tx_dev, lr_dev)
                    try:
                        io.write_slab(
                            dset, strip, offset=(q_idx, r0, 0),
                            valid_shape=(1, valid_r, v_nu),
                        )
                    except BaseException:
                        if isinstance(strip, jax.Array) and not strip.is_deleted():
                            strip.delete()
                        raise
                    if max_in_flight > 0:
                        pending.append(strip)
                    else:
                        try:
                            io.sync_writes()
                        finally:
                            if isinstance(strip, jax.Array) and not strip.is_deleted():
                                strip.delete()
                r0 += take_rows
        if pending and (not sync) and pending_out is not None:
            pending_out.extend(pending)
            pending.clear()
            return False
        if pending:
            io.sync_writes()
            _delete_strips(pending)
    except BaseException:
        # Leave in-flight strips for SlabIO.close() teardown rather than issuing a
        # potentially 1-rank collective io.sync_writes() inside except.
        pending.clear()
        raise
    return True


# ---------------------------------------------------------------------------
# Wave 28E: Contiguous async POSIX I/O consolidated strictly inside SlabIO
# (thin backward-compatible aliases to file_io._slab_io_contig for unit tests;
# ZERO raw os.pread/os.pwrite/H5Dget_offset/ALLOC_TIME_EARLY live here).
# ---------------------------------------------------------------------------

from ._slab_io_contig import (  # noqa: E402, F401
    AsyncContiguousH5RowPrefetcher,
    _POSIX_IO_CHUNK_BYTES,
    _contig_strip_gather_y_program,
    _contig_strip_scatter_y_program,
    _device_row_blocks,
    _is_native_byteorder,
    _pread_exact,
    _pwrite_exact,
    commit_posix_h5_file,
    create_contiguous_3d_dataset_early_alloc,
    create_contiguous_datasets_early_alloc,
    probe_contiguous_3d_dataset,
    probe_contiguous_nd_offsets as probe_contiguous_nd_datasets,
)

class DiskVStaticSource:
    """Zero-RAM lazy disk-backed ``V_q`` source implementing ``cohsex_sigma``'s static protocol.

    Avoids eagerly loading ``Q * M`` bytes of ``V_qmunu`` into Host RAM at restart load
    on tight-RAM nodes where ``disk_backed_v`` will stream 1-q from disk anyway.
    """

    prefer_1q_stream: bool = True

    def __init__(
        self,
        *,
        path: str,
        dataset_name: str,
        shape: tuple[int, int, int],
        dtype,
        mesh_xy: Mesh,
        mu_logical: int,
        n_can: int,
        disk_rows: tuple[int, ...],
        mu_basis=None,
    ) -> None:
        self.path = os.fspath(path)
        self.dataset_name = str(dataset_name)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.mesh_xy = mesh_xy
        self.sharding = NamedSharding(mesh_xy, P(None, "x", "y"))
        self.mu_logical = int(mu_logical)
        self.n_can = int(n_can)
        self.disk_rows = tuple(int(r) for r in disk_rows)
        self.mu_basis = mu_basis
        self.active_q_indices = None
        self._session_sio = None
        self._session_pf = None
        self._session_tokens: dict[int, object] = {}
        self._session_q_next: dict[int, int] = {}

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nbytes(self) -> int:
        return self.size * int(self.dtype.itemsize)

    def is_deleted(self) -> bool:
        return False

    def delete(self) -> None:
        return None

    def select_rows(self, rows) -> "DiskVStaticSource":
        rows_i = tuple(int(r) for r in np.asarray(rows, dtype=np.int64).reshape(-1))
        sel_disk = tuple(self.disk_rows[r] for r in rows_i)
        return DiskVStaticSource(
            path=self.path,
            dataset_name=self.dataset_name,
            shape=(len(sel_disk), self.shape[1], self.shape[2]),
            dtype=self.dtype,
            mesh_xy=self.mesh_xy,
            mu_logical=self.mu_logical,
            n_can=self.n_can,
            disk_rows=sel_disk,
            mu_basis=self.mu_basis,
        )

    def with_basis(self, basis) -> "DiskVStaticSource":
        if basis is None or getattr(basis, "is_identity", False):
            return self
        n_pk = int(basis.n_packed)
        return DiskVStaticSource(
            path=self.path,
            dataset_name=self.dataset_name,
            shape=(self.shape[0], n_pk, n_pk),
            dtype=self.dtype,
            mesh_xy=self.mesh_xy,
            mu_logical=self.mu_logical,
            n_can=self.n_can,
            disk_rows=self.disk_rows,
            mu_basis=basis,
        )

    @contextlib.contextmanager
    def open_session(self, q_order=None, *, host_avail_bytes: float | None = None):
        """Open a single shared ``SlabIO`` reader (with async contig prefetch when eligible)."""
        from .slab_io import SlabIO

        if host_avail_bytes is None:
            try:
                from common.gpu_utils import host_bytes_per_process
                host_avail_bytes = float(host_bytes_per_process(0.9))
            except Exception:
                host_avail_bytes = None

        q_next: dict[int, int] = {}
        q_seq = [int(q) for q in q_order] if q_order is not None else []
        for idx in range(len(q_seq) - 1):
            q_next[q_seq[idx]] = q_seq[idx + 1]
        sio = SlabIO(self.path, mode="r", mesh=self.mesh_xy)
        try:
            pf = sio.open_prefetch(
                self.dataset_name,
                partition_spec=P(None, "x", "y"),
                shard_shape=(1, self.n_can, self.n_can),
                dtype=self.dtype,
                host_avail_bytes=host_avail_bytes,
            )
            if pf.is_contig:
                # Detach the pure-POSIX prefetcher before closing the idle
                # read-only PHDF5 SlabIO so sio.close() releases the PHDF5
                # handle cleanly without tearing down pf._row3d_pf or forcing
                # fallback onto a closed SlabIO.
                pf.detach_slab_io()
        except BaseException:
            sio.close()
            raise
        if pf.is_contig:
            try:
                sio.close()
            except BaseException:
                pf.close(suppress_error=True)
                raise
            with pf:
                self._session_pf = pf
                self._session_sio = None
                self._session_tokens = {}
                self._session_q_next = q_next
                try:
                    if q_seq:
                        self._session_tokens[q_seq[0]] = pf.submit(
                            (int(self.disk_rows[q_seq[0]]), 0, 0),
                            (1, self.n_can, self.n_can),
                            valid_shape=(1, self.mu_logical, self.mu_logical),
                        )
                    yield self
                finally:
                    self._session_pf = None
                    self._session_tokens = {}
                    self._session_q_next = {}
        else:
            pf.close(suppress_error=True)
            self._session_pf = None
            self._session_sio = sio
            try:
                yield self
            finally:
                self._session_sio = None
                sio.close()

    def read_1q_3d(self, q: int, sharding_3d=None) -> jax.Array:
        del sharding_3d
        q_i = int(q)
        row_idx = int(self.disk_rows[q_i])
        if self._session_pf is not None:
            tok = self._session_tokens.pop(q_i, None)
            if tok is None:
                tok = self._session_pf.submit(
                    (row_idx, 0, 0),
                    (1, self.n_can, self.n_can),
                    valid_shape=(1, self.mu_logical, self.mu_logical),
                )
            v_sl = self._session_pf.get(tok)
            nxt = self._session_q_next.get(q_i)
            if nxt is not None:
                self._session_tokens[nxt] = self._session_pf.submit(
                    (int(self.disk_rows[nxt]), 0, 0),
                    (1, self.n_can, self.n_can),
                    valid_shape=(1, self.mu_logical, self.mu_logical),
                )
        elif self._session_sio is not None:
            v_sl = read_1q_face_sharded(
                self._session_sio,
                self.dataset_name,
                row_idx,
                self.mu_logical,
                self.n_can,
                self.mesh_xy,
                dtype=self.dtype,
            )
        else:
            from .slab_io import SlabIO
            with SlabIO(self.path, mode="r", mesh=self.mesh_xy) as sio:
                v_sl = read_1q_face_sharded(
                    sio,
                    self.dataset_name,
                    row_idx,
                    self.mu_logical,
                    self.n_can,
                    self.mesh_xy,
                    dtype=self.dtype,
                )
        if self.mu_basis is not None and not getattr(self.mu_basis, "is_identity", False):
            v_pk = self.mu_basis.pack_operator(v_sl, spec=P(None, "x", "y"), consume=True)
            if v_pk is not v_sl and isinstance(v_sl, jax.Array) and not v_sl.is_deleted():
                v_sl.delete()
            v_sl = v_pk
        return v_sl

    def read_subtile_3d(self, rs: int, S_mu: int, cs: int, S_nu: int, sharding_3d) -> jax.Array:
        """Fallback 2D sub-tile slice across q when a caller forces 2D sub-tile mode."""
        from common.collectives import HostSpill, _dynamic_slice_subtile_3d, restore_from_host
        from .slab_io import SlabIO

        px = int(self.mesh_xy.shape["x"])
        py = int(self.mesh_xy.shape["y"])
        r0, h_sub = int(rs), int(S_mu)
        c0, w_sub = int(cs), int(S_nu)
        r1, c1 = r0 + h_sub, c0 + w_sub
        nq = int(self.shape[0])

        # Pure-POSIX exact-subtile fast path for canonical (identity-basis) sources:
        # reads ONLY the local (r0:r1, c0:c1) box directly from disk (0 unused rows, 0 GPU bounce).
        is_ident = (self.mu_basis is None) or bool(getattr(self.mu_basis, "is_identity", False))
        if is_ident and self._session_pf is None and self._session_sio is None:
            from common.collectives import agree_io_error

            contig = None
            open_err: BaseException | None = None
            try:
                contig = SlabIO.open_contig_local(
                    self.path,
                    {self.dataset_name: (None, self.dtype)},
                    mode="r",
                    mesh=self.mesh_xy,
                    require_committed=True,
                )
            except BaseException as exc:  # noqa: BLE001
                open_err = exc
            try:
                agree_io_error(
                    open_err,
                    path=self.path,
                    stage=f"restart.read_subtile_3d.open.{self.dataset_name}",
                )
            except BaseException:
                if contig is not None:
                    contig.close(agree=False, suppress_error=True)
                raise
            if contig is not None:
                ml = self.n_can // px
                nl = self.n_can // py
                devs = self.mesh_xy.devices
                coord_map = {
                    devs[ix, iy]: (ix, iy) for ix in range(px) for iy in range(py)
                }
                from concurrent.futures import wait
                from file_io._rank_local_scratch import (
                    acquire_shared_stripe_pool,
                    release_shared_stripe_pool,
                )

                row_spans: list[tuple[int, int, int]] = []
                q_cur = 0
                while q_cur < nq:
                    d0 = int(self.disk_rows[q_cur])
                    q_cnt = 1
                    while (
                        q_cur + q_cnt < nq
                        and int(self.disk_rows[q_cur + q_cnt]) == d0 + q_cnt
                    ):
                        q_cnt += 1
                    row_spans.append((q_cur, d0, q_cnt))
                    q_cur += q_cnt

                shards = []
                read_err: BaseException | None = None
                pool = None
                try:
                    pool = acquire_shared_stripe_pool()
                    itemsize = int(np.dtype(self.dtype).itemsize)
                    max_q_workers = max(1, int(getattr(pool, "_max_workers", 4)))
                    for dev in self.mesh_xy.local_devices:
                        ix, iy = coord_map[dev]
                        g_r0 = ix * ml + r0
                        g_r1 = min(ix * ml + r1, self.mu_logical)
                        g_c0 = iy * nl + c0
                        g_c1 = min(iy * nl + c1, self.mu_logical)
                        vr = max(0, g_r1 - g_r0)
                        vc = max(0, g_c1 - g_c0)
                        buf = np.zeros((nq, h_sub, w_sub), dtype=self.dtype)
                        if vr > 0 and vc > 0:
                            per_q_bytes = vr * vc * itemsize
                            if nq > 1 and per_q_bytes < (8 << 20):
                                # Parallelize coalesced q-row spans across stripe_pool
                                # (passing stripe_pool=None inside workers to avoid nesting).
                                work_spans: list[tuple[int, int, int]] = []
                                q_chunk = max(1, (nq + max_q_workers - 1) // max_q_workers)
                                for qs0, ds0, qcnt in row_spans:
                                    for off in range(0, qcnt, q_chunk):
                                        work_spans.append((qs0 + off, ds0 + off, min(q_chunk, qcnt - off)))

                                def _read_q_span(
                                    qs0_i: int,
                                    ds0_i: int,
                                    qcnt_i: int,
                                    _buf=buf,
                                    _gr0=g_r0,
                                    _gc0=g_c0,
                                    _vr=vr,
                                    _vc=vc,
                                ) -> None:
                                    blk = contig.read_block(
                                        self.dataset_name,
                                        (ds0_i, _gr0, _gc0),
                                        (qcnt_i, _vr, _vc),
                                        stripe_pool=None,
                                    )
                                    _buf[qs0_i : qs0_i + qcnt_i, :_vr, :_vc] = blk

                                if len(work_spans) > 1:
                                    futs = []
                                    try:
                                        for qs0_i, ds0_i, qcnt_i in work_spans:
                                            futs.append(
                                                pool.submit(_read_q_span, qs0_i, ds0_i, qcnt_i)
                                            )
                                        for fut in futs:
                                            fut.result()
                                    finally:
                                        if futs:
                                            wait(futs)
                                else:
                                    qs0_i, ds0_i, qcnt_i = work_spans[0]
                                    _read_q_span(qs0_i, ds0_i, qcnt_i)
                            else:
                                for qs0_i, ds0_i, qcnt_i in row_spans:
                                    blk = contig.read_block(
                                        self.dataset_name,
                                        (ds0_i, g_r0, g_c0),
                                        (qcnt_i, vr, vc),
                                        stripe_pool=pool,
                                    )
                                    buf[qs0_i : qs0_i + qcnt_i, :vr, :vc] = blk
                        shards.append((dev, buf))
                except BaseException as exc:  # noqa: BLE001
                    read_err = exc
                finally:
                    try:
                        if read_err is None and hasattr(contig, "current_io_error"):
                            read_err = contig.current_io_error()
                        contig.close(agree=False, suppress_error=True)
                    finally:
                        if pool is not None:
                            release_shared_stripe_pool()
                agree_io_error(
                    read_err,
                    path=self.path,
                    stage=f"restart.read_subtile_3d.read.{self.dataset_name}",
                )
                return restore_from_host(
                    HostSpill(
                        shape=(nq, px * h_sub, py * w_sub),
                        sharding=sharding_3d,
                        shards=shards,
                    ),
                    consume=True,
                )

        per_dev: dict = {}
        with self.open_session(q_order=range(nq)):
            for q_i in range(nq):
                v_1q = self.read_1q_3d(q_i)
                try:
                    for sh in v_1q.addressable_shards:
                        # Slice (r0:r1, c0:c1) ON DEVICE before D2H so PJRT pinned RAM
                        # never spikes by the full 1-q local face (e.g. 3.6 GB/rank).
                        sub_dev = _dynamic_slice_subtile_3d(
                            sh.data, 0, r0, h_sub, c0, w_sub,
                        )
                        try:
                            sl = np.ascontiguousarray(np.asarray(sub_dev))
                        finally:
                            if (isinstance(sub_dev, jax.Array)
                                    and sub_dev is not sh.data
                                    and not sub_dev.is_deleted()):
                                sub_dev.delete()
                        per_dev.setdefault(sh.device, []).append(sl)
                finally:
                    if isinstance(v_1q, jax.Array) and not v_1q.is_deleted():
                        v_1q.delete()
        shards = [
            (dev, np.concatenate(per_dev[dev], axis=0))
            for dev in self.mesh_xy.local_devices
        ]
        return restore_from_host(
            HostSpill(
                shape=(nq, px * h_sub, py * w_sub),
                sharding=sharding_3d,
                shards=shards,
            ),
            consume=True,
        )

    def materialize_q_host_spill(self):
        """Materialize into a ``QHostSpill`` on demand (fallback for non-disk-V paths)."""
        from common.collectives import (
            allocate_q_host_spill,
            release_host_spill,
            write_q_host_slice,
        )
        nq = int(self.shape[0])
        spill = allocate_q_host_spill(self.shape, self.dtype, self.sharding, preallocate=False)
        try:
            with self.open_session(q_order=range(nq)):
                for q_i in range(nq):
                    v_1q = self.read_1q_3d(q_i)
                    write_q_host_slice(spill, q_i, v_1q, delete=True)
        except BaseException:
            release_host_spill(spill)
            raise
        return spill

    def materialize_device(self) -> jax.Array:
        """Materialize into a resident device ``jax.Array`` (fallback for resident paths)."""
        from common.collectives import restore_any_host_spill
        return restore_any_host_spill(self.materialize_q_host_spill(), consume=True)


def is_disk_v_source(x) -> bool:
    """True when ``x`` is a lazy :class:`DiskVStaticSource`."""
    return isinstance(x, DiskVStaticSource)


@functools.lru_cache(maxsize=32)
def _strip_alltoall_whole_psi_program(mesh_xy):
    """Re-tile a 4D ``P(None, 'x', None, 'y')`` psi slab to ``P(None, ('x', 'y'), None, None)``."""
    import lxkit
    from jax import shard_map

    def _local(psi_k):
        return lxkit.all_to_all(psi_k, "y", split_axis=1, concat_axis=3, tiled=True)

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=P(None, "x", None, "y"),
        out_specs=P(None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))


@functools.lru_cache(maxsize=64)
def _strip_gather_psi_y_program(mesh_xy, take_bands: int, pad_bands: int):
    """Gather one ``'y'``-only band strip from ``P(None, 'x', None, 'y')`` with zero ``'x'`` comm."""
    import lxkit
    from jax import shard_map

    tb = int(take_bands)
    pb = int(pad_bands)
    py = int(mesh_xy.shape["y"])

    def _local(psi_k, local_b0):
        sl = jax.lax.dynamic_slice_in_dim(psi_k, local_b0, tb, axis=1)
        if pb > tb:
            sl = jnp.pad(sl, ((0, 0), (0, pb - tb), (0, 0), (0, 0)))
        if py > 1:
            return lxkit.all_to_all(sl, "y", split_axis=1, concat_axis=3, tiled=True)
        return sl

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", None, "y"), P()),
        out_specs=P(None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))


@functools.lru_cache(maxsize=64)
def _strip_gather_psi_1k_program(mesh_xy, strip_bands: int, pad_bands: int | None = None):
    """Fallback PHDF5 ``P``-aligned band strip gather from a 1-k ``P(None, 'x', None, 'y')`` psi slab."""
    import lxkit
    from jax import shard_map
    from lxkit import ordered_psum_scatter

    sb = int(strip_bands)
    pb = sb if pad_bands is None else int(pad_bands)
    px = int(mesh_xy.shape["x"])

    def _local(psi_k, target_ix, local_b0):
        x_tile = jax.lax.dynamic_slice_in_dim(psi_k, local_b0, sb, axis=1)
        if pb > sb:
            x_tile = jnp.pad(x_tile, ((0, 0), (0, pb - sb), (0, 0), (0, 0)))
        if px > 1:
            masked = jnp.where(
                jax.lax.axis_index("x") == target_ix,
                x_tile,
                jnp.zeros((), dtype=x_tile.dtype),
            )
            y_tile = ordered_psum_scatter(masked, "x", scatter_dimension=1, tiled=True)
        else:
            y_tile = x_tile
        return lxkit.all_to_all(y_tile, "y", split_axis=1, concat_axis=3, tiled=True)

    sm = shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", None, "y"), P(), P()),
        out_specs=P(None, ("x", "y"), None, None),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))


def write_psi_parent_sharded(
    io,
    dset: str,
    psi,
    mesh,
    *,
    strip_bytes: int = 256 * 1024 * 1024,
) -> bool:
    """Write 4D ``psi_parent_y`` ``(nk, nb_pad, ns, mu_pad)`` bounded by ``strip_bytes``/rank.

    Prefers pure-POSIX async contiguous writes (``io.prepare_contig_write`` +
    ``io.write_contig_batch``) driven by a ``'y'``-only ``all_to_all`` gather
    (zero ``'x'`` communication, full ``strip_bytes`` strips, overlapped 4-stripe
    background ``os.pwrite``, zero per-strip ``sync_writes`` and zero tail-row
    overlap).  Falls back cleanly to pipelined overlap-free PHDF5 strips when
    contiguous POSIX mode is unavailable.
    """
    if not isinstance(psi, jax.Array) or psi.ndim != 4 or mesh is None:
        io.write_slab(dset, psi)
        return False
    nk, nb_p, ns, mu_p = (int(d) for d in psi.shape)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    world = px * py
    itemsize = int(np.dtype(psi.dtype).itemsize)
    local_bytes = (nk * nb_p * ns * mu_p * itemsize) / max(world, 1)
    sh = getattr(psi, "sharding", None)
    spec = getattr(sh, "spec", None)
    if (world <= 1 or local_bytes <= float(strip_bytes)
            or not isinstance(sh, NamedSharding) or not _is_face_xy_spec(spec, 4)):
        io.write_slab(
            dset, psi,
            async_contig=bool(getattr(io, "d2h_done_on_submit", False)),
        )
        return False

    ds_shape = getattr(getattr(io, "_backend", None), "_known_shape", lambda _n: None)(dset)
    if ds_shape is None:
        created = getattr(io, "_created_specs", None)
        if isinstance(created, dict) and dset in created:
            ds_shape = created[dset][0]
    nk_l = int(ds_shape[0]) if (ds_shape is not None and len(ds_shape) == 4) else nk
    nb_l = int(ds_shape[1]) if (ds_shape is not None and len(ds_shape) == 4) else nb_p
    ns_l = int(ds_shape[2]) if (ds_shape is not None and len(ds_shape) == 4) else ns
    mu_l = int(ds_shape[3]) if (ds_shape is not None and len(ds_shape) == 4) else mu_p
    v_ns, v_mu = min(ns, ns_l), min(mu_p, mu_l)
    nb_loc = nb_p // px
    per_k_bytes = (nb_p * ns * mu_p * itemsize) / max(world, 1)

    # Fast path: 'y'-only all_to_all + pure-POSIX async contiguous pwrite
    # (zero 'x' comm, full strip_bytes strips, overlapped 4-stripe I/O).
    if (hasattr(io, "prepare_contig_write")
            and hasattr(io, "write_contig_batch")
            and io.prepare_contig_write((dset,))):
        devs = mesh.devices
        coord_map = {
            devs[ix, iy]: (ix, iy) for ix in range(px) for iy in range(py)
        }
        rep_sh = NamedSharding(mesh, P())
        denom_y = max(1, int(ns) * int(mu_p) * itemsize)
        s_budget = max(1, int(strip_bytes) // denom_y)
        s_loc_max = max(1, (nb_loc + py - 1) // py)
        s_loc = min(s_loc_max, s_budget)
        sb = py * s_loc
        # Batch multiple k-slices when 1 whole k fits in strip_bytes.
        if sb >= nb_loc and per_k_bytes <= float(strip_bytes):
            k_chunk = max(1, min(nk_l, int(strip_bytes) // max(1, int(per_k_bytes))))
            pad_b = ((nb_loc + py - 1) // py) * py
            s_this = pad_b // py
            gather_k = (
                _strip_alltoall_whole_psi_program(mesh) if pad_b == nb_loc
                else _strip_gather_psi_y_program(mesh, nb_loc, pad_b)
            )
            b0_zero = (
                None if pad_b == nb_loc
                else device_put_process_local_cached(np.int32(0), rep_sh)
            )
            for k0 in range(0, nk_l, k_chunk):
                k1 = min(nk_l, k0 + k_chunk)
                sub = psi if (k0 == 0 and k1 == nk) else psi[k0:k1]
                strip = None
                try:
                    strip = gather_k(sub) if b0_zero is None else gather_k(sub, b0_zero)
                    blocks = []
                    for shard in strip.addressable_shards:
                        ix, iy = coord_map[shard.device]
                        b_start = ix * nb_loc + iy * s_this
                        b_end = min(ix * nb_loc + nb_loc, nb_l, b_start + s_this)
                        if b_end <= b_start:
                            continue
                        n_valid = b_end - b_start
                        host_blk = np.ascontiguousarray(
                            np.asarray(shard.data)[:, :n_valid, :v_ns, :v_mu]
                        )
                        blocks.append((dset, (k0, b_start, 0, 0), host_blk))
                finally:
                    if isinstance(strip, jax.Array) and not strip.is_deleted():
                        strip.delete()
                    if sub is not psi and isinstance(sub, jax.Array) and not sub.is_deleted():
                        sub.delete()
                io.write_contig_batch(blocks, overlap=True)
            return True

        gather_full = _strip_gather_psi_y_program(mesh, min(sb, nb_loc), ((min(sb, nb_loc) + py - 1) // py) * py)
        for k in range(nk_l):
            psi_k = psi if nk == 1 else psi[k:k + 1]
            try:
                loc_b0 = 0
                while loc_b0 < nb_loc:
                    take_b = min(sb, nb_loc - loc_b0)
                    pad_b = ((take_b + py - 1) // py) * py
                    s_this = pad_b // py
                    gather_y = (
                        gather_full if (take_b == min(sb, nb_loc))
                        else _strip_gather_psi_y_program(mesh, take_b, pad_b)
                    )
                    lb_dev = device_put_process_local_cached(np.int32(loc_b0), rep_sh)
                    strip = gather_y(psi_k, lb_dev)
                    try:
                        blocks = []
                        for shard in strip.addressable_shards:
                            ix, iy = coord_map[shard.device]
                            b_start = ix * nb_loc + loc_b0 + iy * s_this
                            b_end = min(ix * nb_loc + loc_b0 + take_b, nb_l, b_start + s_this)
                            if b_end <= b_start:
                                continue
                            n_valid = b_end - b_start
                            host_blk = np.ascontiguousarray(
                                np.asarray(shard.data)[:, :n_valid, :v_ns, :v_mu]
                            )
                            blocks.append((dset, (k, b_start, 0, 0), host_blk))
                    finally:
                        if isinstance(strip, jax.Array) and not strip.is_deleted():
                            strip.delete()
                        del strip
                    io.write_contig_batch(blocks, overlap=True)
                    loc_b0 += take_b
            finally:
                if psi_k is not psi and isinstance(psi_k, jax.Array) and not psi_k.is_deleted():
                    psi_k.delete()
        return True

    # PHDF5 fallback: 2-strip async pipelining + exact non-overlapping tail strips.
    async_depth = int(getattr(io, "retained_previous_write_inputs", 0))
    max_in_flight = min(2, async_depth) if async_depth > 0 else 0

    def _delete_pending(items: list) -> None:
        for st in items:
            if isinstance(st, jax.Array) and not st.is_deleted():
                st.delete()
        items.clear()

    if per_k_bytes <= float(strip_bytes) and nb_p % world == 0:
        k_chunk = max(1, min(nk_l, int(strip_bytes) // max(1, int(per_k_bytes))))
        to_rows = _strip_alltoall_whole_psi_program(mesh)
        pending: list = []
        try:
            for k0 in range(0, nk_l, k_chunk):
                k1 = min(nk_l, k0 + k_chunk)
                sub = psi if (k0 == 0 and k1 == nk) else psi[k0:k1]
                strip = None
                try:
                    if max_in_flight > 0 and len(pending) >= max_in_flight:
                        io.sync_writes()
                        _delete_pending(pending)
                    strip = to_rows(sub)
                    io.write_slab(
                        dset, strip, offset=(k0, 0, 0, 0),
                        valid_shape=(k1 - k0, min(nb_p, nb_l), v_ns, v_mu),
                    )
                    if max_in_flight > 0:
                        pending.append(strip)
                        strip = None
                    else:
                        io.sync_writes()
                finally:
                    if isinstance(strip, jax.Array) and not strip.is_deleted():
                        strip.delete()
                    if sub is not psi and isinstance(sub, jax.Array) and not sub.is_deleted():
                        sub.delete()
            if pending:
                io.sync_writes()
                _delete_pending(pending)
        except BaseException:
            pending.clear()
            raise
        return True

    if nb_loc >= world:
        denom = max(1, int(ns) * int(mu_p) * itemsize)
        s_budget = max(1, int(strip_bytes) // denom)
        s = min(max(1, nb_loc // world), s_budget)
        strip_b = world * s
        gather_b_full = _strip_gather_psi_1k_program(mesh, strip_b)
        rep_sh = NamedSharding(mesh, P())
        pending = []
        try:
            for k in range(nk_l):
                psi_k = psi if nk == 1 else psi[k:k + 1]
                try:
                    for target_ix in range(px):
                        slab_lo = target_ix * nb_loc
                        if slab_lo >= nb_l:
                            break
                        slab_hi = slab_lo + nb_loc
                        b0 = slab_lo
                        while b0 < min(slab_hi, nb_l):
                            take_b = min(strip_b, slab_hi - b0)
                            valid_b = max(0, min(take_b, nb_l - b0))
                            if valid_b > 0:
                                if max_in_flight > 0 and len(pending) >= max_in_flight:
                                    io.sync_writes()
                                    _delete_pending(pending)
                                pad_b = ((take_b + world - 1) // world) * world
                                gather_b = (
                                    gather_b_full if (take_b == strip_b and pad_b == strip_b)
                                    else _strip_gather_psi_1k_program(mesh, take_b, pad_b)
                                )
                                tx_dev = device_put_process_local_cached(np.int32(target_ix), rep_sh)
                                lb_dev = device_put_process_local_cached(np.int32(b0 - slab_lo), rep_sh)
                                strip = gather_b(psi_k, tx_dev, lb_dev)
                                try:
                                    io.write_slab(
                                        dset, strip, offset=(k, b0, 0, 0),
                                        valid_shape=(1, valid_b, v_ns, v_mu),
                                    )
                                except BaseException:
                                    if isinstance(strip, jax.Array) and not strip.is_deleted():
                                        strip.delete()
                                    raise
                                if max_in_flight > 0:
                                    pending.append(strip)
                                else:
                                    try:
                                        io.sync_writes()
                                    finally:
                                        if isinstance(strip, jax.Array) and not strip.is_deleted():
                                            strip.delete()
                            b0 += take_b
                finally:
                    if psi_k is not psi and isinstance(psi_k, jax.Array) and not psi_k.is_deleted():
                        psi_k.delete()
            if pending:
                io.sync_writes()
                _delete_pending(pending)
        except BaseException:
            pending.clear()
            raise
        return True

    pending = []
    try:
        for k in range(nk_l):
            psi_k = psi if nk == 1 else psi[k:k + 1]
            try:
                if max_in_flight > 0 and len(pending) >= max_in_flight:
                    io.sync_writes()
                    _delete_pending(pending)
                io.write_slab(
                    dset, psi_k, offset=(k, 0, 0, 0),
                    valid_shape=(1, min(nb_p, nb_l), v_ns, v_mu),
                )
                if max_in_flight > 0 and psi_k is not psi:
                    pending.append(psi_k)
                    psi_k = None
                elif max_in_flight == 0:
                    io.sync_writes()
            finally:
                if psi_k is not None and psi_k is not psi and isinstance(psi_k, jax.Array) and not psi_k.is_deleted():
                    psi_k.delete()
        if pending:
            io.sync_writes()
            _delete_pending(pending)
    except BaseException:
        pending.clear()
        raise
    return True


def read_raw_parent_psi_slice(
    src: str,
    mesh_xy,
    band_range: tuple[int, int] | None = None,
    *,
    mu_pad: int | None = None,
    band_divisor: int | None = None,
    return_mun: bool = False,
):
    """Read raw-parent ``psi_parent_y`` slice directly into 2D ``P(None, 'x', None, 'y')``.

    Never unfolds to full BZ and never 1D-reshards.  Pads the band axis to
    ``band_divisor`` when supplied (must be a positive multiple of ``lcm(px, py)``,
    e.g. ``mesh_divisor(mesh_xy) = px * py`` to match ``load_parent_psi_G``) or
    defaults to ``lcm(px, py)`` (matching ``distrib_la.gemm_plan(..., layout='face')``
    and square-mesh ``to_transpose_partner``).  Pads the centroid axis to ``mu_pad``
    (default ``padded_mu_extent(mu_disk, mesh_xy)``) with exact zero-pad tails.
    """
    from .slab_io import SlabIO

    def _read_meta():
        with open_h5_settled(src, "r") as f:
            _require_current(f)
            ds = f["psi_parent_y"]
            return (tuple(int(s) for s in ds.shape), ds.dtype,
                    _populated_psi_band_range_rel(f))

    ds_shape, ds_dtype, pop_rel = rank0_read_payload(
        src, stage="restart.read_raw_parent_psi_slice/meta",
        read=_read_meta, mesh=mesh_xy)
    nk_parent, nb_disk, ns, mu_disk = ds_shape
    _check_nspinor(ns, f"read_raw_parent_psi_slice({src})")
    if band_range is None:
        b0, b1 = 0, nb_disk
    else:
        b0, b1 = int(band_range[0]), int(band_range[1])
    if not (0 <= b0 < b1 <= nb_disk):
        raise ValueError(
            f"read_raw_parent_psi_slice({src}): band_range={(b0, b1)} "
            f"outside stored nb={nb_disk}")
    _check_populated_psi_band_range(pop_rel, b0, b1, src=str(src))
    nb_slice = b1 - b0
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    min_div = int(np.lcm(px, py))
    if band_divisor is None:
        band_div = min_div
    else:
        band_div = int(band_divisor)
        if band_div < 1 or band_div % min_div != 0:
            raise ValueError(
                f"read_raw_parent_psi_slice({src}): band_divisor={band_div} must be a "
                f"positive multiple of lcm(px, py)={min_div} (px={px}, py={py})")
    nb_pad = int(padded_axis(nb_slice, band_div, name="raw parent psi bands").carrier)
    mu_carrier = int(padded_mu_extent(mu_disk, mesh_xy) if mu_pad is None else mu_pad)
    if mu_carrier < mu_disk or mu_carrier % py:
        raise ValueError(
            f"read_raw_parent_psi_slice({src}): mu_pad={mu_carrier} invalid for "
            f"mu_disk={mu_disk}, py={py}")

    with SlabIO(src, mode="r", mesh=mesh_xy) as io:
        psi_nmu = io.read_slab(
            "psi_parent_y",
            shape=(nk_parent, nb_pad, ns, mu_carrier),
            valid_shape=(nk_parent, nb_slice, ns, mu_disk),
            offset=(0, b0, 0, 0),
            dtype=ds_dtype,
            mesh=mesh_xy,
            partition_spec=P(None, "x", None, "y"),
        )
    if return_mun:
        psi_mun = _psi_nmu_to_mun_program(mesh_xy, P(None, None, "x", "y"))(psi_nmu)
        return psi_nmu, psi_mun, nb_slice
    return psi_nmu


def _read_lr_channels_meta_from_open_h5(f):
    """Extract ``(meta, packed_qirr_tables)`` from an open HDF5 handle, or ``None``."""
    from .tagged_arrays import LR_CHANNELS_GROUP

    if LR_CHANNELS_GROUP not in f:
        return None
    g = f[LR_CHANNELS_GROUP]
    sh = tuple(int(s) for s in g["Ft"].shape)
    dt = g["Ft"].dtype
    meta = {k: np.asarray(g[k][()]) for k in ("P", "gvec", "v", "q_frac")}
    meta["n_q"] = int(sh[0])
    meta["n_L"] = int(sh[1])
    meta["n_mu_logical"] = int(sh[2])
    meta["dtype"] = dt
    meta["n_z"] = int(g.attrs["n_z"])
    meta["sys_dim"] = int(g.attrs["sys_dim"])
    hk = g.attrs["head_kernel"]
    meta["head_kernel"] = hk.decode("utf-8") if isinstance(hk, bytes) else str(hk)
    meta["screening_diagrams"] = _series_attr(g)
    meta["w_band_tail"] = _series_attr(g, "w_band_tail")
    if "bvec" in g.attrs:
        meta["bvec"] = np.asarray(g.attrs["bvec"], dtype=np.float64)
    elif "bvec" in g:
        meta["bvec"] = np.asarray(g["bvec"][()], dtype=np.float64)
    if "cell_volume" in g.attrs:
        meta["cell_volume"] = float(g.attrs["cell_volume"])
    for _ak in ("centroid_md5", "wfn_fingerprint"):
        if _ak in g.attrs:
            meta[_ak] = _decode_attr_str(g.attrs[_ak])
    meta["coulomb_policy"] = (
        parse_coulomb_policy(g.attrs.get("coulomb_policy"))
        or _read_coulomb_policy_from_open_h5(f)
    )
    meta["artifact_identity"] = read_artifact_identity(f)
    if "W0_qmunu" in f:
        from symmetry_maps import dataset_q_storage, read_tables
        tbl = (read_tables(f, "W0_qmunu")
               if dataset_q_storage(f["W0_qmunu"]) == "ibz" else None)
    else:
        tbl = None
    return meta, _pack_qirr_tables(tbl)


def read_lr_channels_meta(filename: str, *, mesh=None) -> dict | None:
    """Read ``W0_lr`` metadata in ONE rank-0 open (returns ``None`` if absent)."""

    def _read():
        with open_h5_settled(filename, "r") as f:
            assert_committed(f, path=filename)
            return _read_lr_channels_meta_from_open_h5(f)

    loaded = rank0_read_payload(
        filename, stage="restart.read_lr_channels_meta", read=_read, mesh=mesh)
    if loaded is None:
        return None
    meta, packed_tbl = loaded
    meta["tables"] = _unpack_qirr_tables(packed_tbl)
    return meta


def read_lr_channels_q_slice(
    slab_io,
    q_slot: int,
    n_L: int,
    mu_logical: int,
    mu_pad: int,
    mesh_xy,
    *,
    dtype=np.complex128,
    partition_spec=P(None, None, ("x", "y")),
    n_L_pad: int | None = None,
):
    """Read 1 ``q_slot`` of ``W0_lr/Ft`` directly onto ``P(None, None, ('x','y'))`` / ``P(None, 'x', 'y')``."""
    from .tagged_arrays import LR_CHANNELS_GROUP

    nl_log = int(n_L)
    nl_car = nl_log if n_L_pad is None else int(n_L_pad)
    return slab_io.read_slab(
        f"{LR_CHANNELS_GROUP}/Ft",
        shape=(1, nl_car, int(mu_pad)),
        valid_shape=(1, nl_log, int(mu_logical)),
        offset=(int(q_slot), 0, 0),
        dtype=np.dtype(dtype),
        mesh=mesh_xy,
        partition_spec=partition_spec,
    )


def _decode_attr_str(val):
    if val is None:
        return None
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def read_downfold_geometry(
    filename: str,
    *,
    mesh=None,
    include_orbits: bool = False,
    include_lr_meta: bool = False,
) -> dict:
    """The small, replicated facts, read in ONE rank-0 serial open and broadcast."""
    from .tagged_arrays import LR_CHANNELS_GROUP
    from .qp_wfn import QP_STATE_SOURCE_DATASET, _validate_qp_state_source
    from symmetry_maps import dataset_q_storage, read_tables

    def _read():
        with open_h5_settled(filename, "r") as f:
            _require_current(f)
            psi_key = "psi_parent_y"
            if psi_key not in f:
                raise ValueError(f"downfold: {filename} has no centroid wavefunctions.")
            if "V_qmunu" not in f:
                raise ValueError(f"downfold: {filename} has no V_qmunu.")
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
            qp_rec = None
            if QP_STATE_SOURCE_DATASET in f:
                raw_qp = f[QP_STATE_SOURCE_DATASET][()]
                payload_qp = raw_qp if isinstance(raw_qp, bytes) else np.asarray(raw_qp).tobytes()
                qp_rec = _validate_qp_state_source(
                    json.loads(payload_qp.decode("utf-8", "strict").rstrip("\x00")),
                    path=str(filename))
            whead_attrs = {}
            if "whead" in f:
                for _wk in ("head_correction", "response_kind", "head_source"):
                    if _wk in f["whead"].attrs:
                        whead_attrs[_wk] = _decode_attr_str(f["whead"].attrs[_wk])
            s_cart_attrs = {}
            if "S_cart_head" in f:
                if "convention" in f["S_cart_head"].attrs:
                    s_cart_attrs["convention"] = _decode_attr_str(f["S_cart_head"].attrs["convention"])
                if "omega_ry" in f["S_cart_head"].attrs:
                    s_cart_attrs["omega_ry"] = float(f["S_cart_head"].attrs["omega_ry"])
            pop_range = None
            if DOWNFOLD_PROVENANCE_GROUP in f:
                _pg = f[DOWNFOLD_PROVENANCE_GROUP]
                if "psi_populated_band_range" in _pg.attrs:
                    _pr = np.asarray(_pg.attrs["psi_populated_band_range"], dtype=np.int64).reshape(-1)
                    if _pr.size >= 2:
                        pop_range = (int(_pr[0]), int(_pr[1]))
            orbits_packed = None
            orbits_status = None
            orbits_err = None
            if include_orbits:
                try:
                    _v_st = str(dataset_q_storage(f["V_qmunu"]))
                    if _v_st != "ibz":
                        orbits_status = "full"
                    else:
                        orbits_packed = _pack_qirr_tables(read_tables(f, "V_qmunu"))
                        orbits_status = "ibz"
                except (KeyError, ValueError, OSError) as exc:
                    orbits_status = "error"
                    orbits_err = f"{type(exc).__name__}: {exc}"
            lr_packed = _read_lr_channels_meta_from_open_h5(f) if include_lr_meta else None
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
                "zeta_fit_windows": (
                    np.asarray(f[ZETA_FIT_WINDOWS_DATASET])[:].astype(np.int64)
                    if ZETA_FIT_WINDOWS_DATASET in f else None),
                "psi_populated_band_range": pop_range,
                "nb": int(f[psi_key].shape[1]),
                "nk": int(f["enk_full"].shape[0]),
                "nk_parent": int(f[psi_key].shape[0]),
                "parent_k_rows": np.asarray(f["psi_parent_k_rows"][()], dtype=np.int64),
                "nq_disk": int(f["V_qmunu"].shape[0]),
                "v_q_storage": str(dataset_q_storage(f["V_qmunu"])),
                "w0_q_storage": str(dataset_q_storage(f["W0_qmunu"])),
                "nspinor": int(f[psi_key].shape[2]),
                "vhead": (np.asarray(f["vhead"])[()] if "vhead" in f else None),
                "whead": (np.asarray(f["whead"][:]) if "whead" in f else None),
                "whead_attrs": whead_attrs,
                "omega_grid": (np.asarray(f["whead"].attrs["omega_grid"])
                               if "whead" in f and "omega_grid" in f["whead"].attrs
                               else None),
                "S_cart": (np.asarray(f["S_cart_head"][:])
                           if "S_cart_head" in f else None),
                "S_cart_attrs": s_cart_attrs,
                "S_cart_direct": (np.asarray(f["S_cart_head_direct"][:])
                                  if "S_cart_head_direct" in f else None),
                "head_wing_L": (np.asarray(f["head_wing_L"][:])
                                if "head_wing_L" in f else None),
                "head_wing_R": (np.asarray(f["head_wing_R"][:])
                                if "head_wing_R" in f else None),
                "G0_mu_nu": (np.asarray(f["G0_mu_nu"][:])
                             if "G0_mu_nu" in f else None),
                "enk_full": (np.asarray(f["enk_full"][:])
                             if "enk_full" in f else None),
                "has_w0_lr": bool(LR_CHANNELS_GROUP in f),
                "has_zeta_vq_lr": bool(ZETA_VQ_LR_GROUP in f),
                "zeta_vq_lr_meta": _read_zeta_vq_lr_meta_from_open_h5(f),
                "zeta_fit_metadata": _read_zeta_fit_metadata_from_open_h5(f),
                "coulomb_policy": _read_coulomb_policy_from_open_h5(f),
                "qp_state_source": qp_rec,
                "charge_zeta_identity": (
                    _decode_charge_zeta_identity(
                        f[CHARGE_ZETA_IDENTITY_DATASET][()],
                        where=f"Downfold parent {filename}")
                    if CHARGE_ZETA_IDENTITY_DATASET in f else None
                ),
                "artifact_identity": read_artifact_identity(f),
                "w0_provenance": w0_prov,
                "centroids_charge_md5": _decode_attr_str(f.attrs.get("centroids_charge_md5")),
                "present": tuple(n for n in ("V_qmunu", "W0_qmunu", "V_qmunu_nohead", "W0_qmunu_nohead") if n in f),
            }
            return geom, w0_prov, (orbits_status, orbits_packed, orbits_err), lr_packed

    geom, w0_prov, orbits_rec, lr_packed = rank0_read_payload(
        filename, stage="restart.read_downfold_geometry", read=_read, mesh=mesh)
    if include_orbits:
        o_status, o_packed, o_err = orbits_rec
        geom["interaction_orbits_status"] = o_status
        geom["interaction_orbits_error"] = o_err
        geom["interaction_orbits"] = (
            _unpack_qirr_tables(o_packed) if (o_status == "ibz" and o_packed is not None) else None
        )
    if include_lr_meta:
        if lr_packed is None:
            geom["w0_lr_meta"] = None
        else:
            lr_m, lr_ptbl = lr_packed
            lr_m["tables"] = _unpack_qirr_tables(lr_ptbl)
            geom["w0_lr_meta"] = lr_m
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


def read_interaction_orbits(src: str, mu_L: int, print_fn, *, mesh=None):
    """The parent's ``QirrTables``, or ``None`` when it stores the full BZ (rank-0 open + broadcast)."""
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import dataset_q_storage, read_tables

    def _read():
        try:
            with open_h5_settled(src, "r", settle_s=GUARD_SETTLE_S) as f:
                storage = str(dataset_q_storage(f["V_qmunu"]))
                if storage != "ibz":
                    return ("full", None, None)
                tbl = read_tables(f, "V_qmunu")
            return ("ibz", _pack_qirr_tables(tbl), None)
        except (KeyError, ValueError, OSError) as exc:
            return ("error", None, f"{type(exc).__name__}: {exc}")

    status, packed_tbl, err = rank0_read_payload(
        src, stage="restart.read_interaction_orbits", read=_read, mesh=mesh)
    if status == "full":
        print_fn(
            "  [downfold/star] the parent stores V_qmunu on the FULL BZ, "
            "so it carries no centroid source map and this run's "
            "selection is POINT-GRANULAR: orbit closure is UNMEASURED, "
            "which is an absence and not a pass, and the child cannot be "
            "wedge-stored (there is no wedge in its lineage).  Set the "
            "PARENT run's restart_q_storage = auto to get both.")
        return None
    if status == "error":
        print_fn(
            f"  [downfold/star] the parent's q_irr tables could not be read "
            f"({err}).  Falling back to a "
            f"POINT-GRANULAR selection with closure UNMEASURED — an absence, "
            f"not a pass.")
        return None

    tables = _unpack_qirr_tables(packed_tbl)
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


@functools.lru_cache(maxsize=16)
def _conj_transpose_yx_to_xy_program(mesh_xy):
    """Zero-collective Hermitian transpose ``P(None, None, 'y', 'x') -> P(None, None, 'x', 'y')``."""
    from jax import shard_map

    def _local(v_yx):
        return jnp.conj(jnp.swapaxes(v_yx, -1, -2))

    return jax.jit(shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=P(None, None, "y", "x"),
        out_specs=P(None, None, "x", "y"),
        check_vma=False,
    ))


def load_dipole_h5(path: str | Path, *, wfn_path, mesh_xy,
                   band_rows=None, band_cols=None, band_shape=None, sym=None):
    """Read a selected velocity window through the canonical SlabIO owner.

    ``band_rows`` and ``band_cols`` are absolute half-open band ranges.  The
    default is the complete stored axis; QP rotations request their complete
    active square, whereas an optical source requests only its c/v rectangle.
    Rectangular ``dipole.h5`` files of shape ``(3, nk, nb_rows, nb)`` with
    ``1 <= nb_rows <= nb`` are supported transparently: when ``band_rows``
    reaches past ``nb_rows`` while ``band_cols`` lies inside ``[0, nb_rows)``,
    the Hermitian partner ``(band_cols, band_rows)`` is read at
    ``P(None, None, 'y', 'x')`` and conjugate-transposed locally to
    ``P(None, None, 'x', 'y')`` with zero collectives.
    ``band_shape`` may name the consumer's legal padded extents.  Both matrix
    axes stay distributed, at ``P(None, None, 'x', 'y')``; returned energy
    differences have ``P(None, 'x', 'y')``.  Padding contains zero velocity and
    infinite Delta, so it contributes no transitions.  Attributes retain the
    file's provenance and include the selected logical band ranges.

    Basis, format and band-coverage admission precede every field read.
    Energies are read as two selected vectors, never as a host band square.
    """
    from .dipole import (BAND_ENERGIES_DATASET, DIPOLE_BAND_ROWS_ATTR,
                         DIPOLE_K_STORAGE_FULL, DIPOLE_K_STORAGE_IBZ,
                         LEGACY_DELTA_E_DATASET, read_dipole_star_tables,
                         require_dipole_bands, require_dipole_basis,
                         require_dipole_format, unfold_band_energies_sharded,
                         unfold_dipole_polar_sharded)
    from .onebody import open_onebody_group
    from .slab_io import SlabIO

    del sym

    def _read_dipole_meta():
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"dipole file {path!s} not found; build it from the deck's WFN "
                "with python -m psp.get_dipole_mtxels -i <deck>.in")
        with open_h5_settled(str(path), "r") as f:
            grp, grp_prefix = open_onebody_group(f, "dipole")
            at = dict(grp.attrs)
            require_dipole_format(at, dipole_path=path)
            require_dipole_basis(at, dipole_path=path, wfn_path=wfn_path)
            sh = tuple(int(s) for s in grp["dipole_cart"].shape)
            if len(sh) != 4 or sh[0] != 3 or not (1 <= sh[2] <= sh[3]):
                raise ValueError(
                    f"{path}: dipole_cart must be (3, nk, nb_rows, nb) with "
                    f"1 <= nb_rows <= nb, got {sh}")
            _, nk_stored_l, nb_rows_l, nb_l = sh
            star_l = read_dipole_star_tables(grp, dipole_path=path)
            nk_logical_l = int(star_l.nk_full) if star_l is not None else int(nk_stored_l)
            star_payload_l = (
                None if star_l is None else (
                    star_l.irr_idx_k, star_l.is_anti_k, star_l.rot_cart_k,
                )
            )
            if DIPOLE_BAND_ROWS_ATTR in at:
                attr_rows = int(np.asarray(at[DIPOLE_BAND_ROWS_ATTR]).reshape(-1)[0])
                if attr_rows != nb_rows_l:
                    raise ValueError(
                        f"{path}: {DIPOLE_BAND_ROWS_ATTR} attr ({attr_rows}) disagrees "
                        f"with dipole_cart row axis ({nb_rows_l})")
            r_pair = _dipole_band_pair((0, nb_rows_l) if band_rows is None else band_rows)
            c_pair = _dipole_band_pair((0, nb_l) if band_cols is None else band_cols)
            for window in (r_pair, c_pair):
                require_dipole_bands(at, nb_l, *window, dipole_path=path,
                                     where="selected dipole window")
            herm_transpose = False
            if r_pair[1] > nb_rows_l:
                if c_pair[1] <= nb_rows_l:
                    herm_transpose = True
                else:
                    raise ValueError(
                        f"GATE dipole_band_window: {path!s} stores rectangular "
                        f"rows [0,{nb_rows_l}) x cols [0,{nb_l}); requested "
                        f"window rows={r_pair}, cols={c_pair} is not covered "
                        "directly or by Hermiticity.")
            has_e = BAND_ENERGIES_DATASET in grp
            e_name = BAND_ENERGIES_DATASET if has_e else LEGACY_DELTA_E_DATASET
            expected = (nk_stored_l, nb_l) if has_e else (nk_stored_l, nb_l, nb_l)
            if e_name not in grp or tuple(grp[e_name].shape) != expected:
                raise ValueError(f"{path}: {e_name} must have shape {expected}")
            return (at, nk_stored_l, nk_logical_l, nb_rows_l, nb_l, r_pair, c_pair,
                    has_e, e_name, herm_transpose, grp_prefix, star_payload_l)

    (attrs, nk_stored, nk, nb_rows_file, nb, rows, cols,
     has_energies, energy_name, herm_transpose, grp_prefix, star_payload) = rank0_read_payload(
        str(path), stage="restart.load_dipole/meta",
        read=_read_dipole_meta, mesh=mesh_xy)
    nr, nc = rows[1] - rows[0], cols[1] - cols[0]
    spec = P(None, None, "x", "y")
    carriers = tuple(int(padded_axis(n, mesh_xy, name="dipole band window",
                        spec=spec, axis=i + 2).carrier) for i, n in enumerate((nr, nc)))
    rp, cp = carriers if band_shape is None else _dipole_band_pair(band_shape)
    if rp < nr or cp < nc or rp % int(mesh_xy.shape["x"]) or cp % int(mesh_xy.shape["y"]):
        raise ValueError("dipole band_shape must cover the selected window and tile its X/Y axes")
    _dip_host_avail = None
    try:
        from common.gpu_utils import host_bytes_per_process
        _dip_host_avail = float(host_bytes_per_process(0.9))
    except Exception:
        _dip_host_avail = None
    with SlabIO(path, mode="r", mesh=mesh_xy, group=grp_prefix) as io:
        if herm_transpose:
            dip_shape = (3, nk_stored, cp, rp)
            dip_off = (0, 0, cols[0], rows[0])
            dip_valid = (3, nk_stored, nc, nr)
            dip_spec = P(None, None, "y", "x")
        else:
            dip_shape = (3, nk_stored, rp, cp)
            dip_off = (0, 0, rows[0], cols[0])
            dip_valid = (3, nk_stored, nr, nc)
            dip_spec = spec
        pf_dip = (
            io.open_prefetch(
                "dipole_cart",
                partition_spec=dip_spec,
                shard_shape=dip_shape,
                dtype=np.complex128,
                max_inflight=1,
                host_avail_bytes=_dip_host_avail,
            )
            if hasattr(io, "open_prefetch") else None
        )
        if pf_dip is not None and pf_dip.is_contig:
            with pf_dip:
                tok = pf_dip.submit(dip_off, dip_shape, valid_shape=dip_valid)
                dip_raw = pf_dip.get(tok)
        else:
            if pf_dip is not None:
                pf_dip.close(suppress_error=True)
            dip_raw = io.read_slab(
                "dipole_cart", shape=dip_shape, offset=dip_off,
                valid_shape=dip_valid, dtype=np.complex128,
                partition_spec=dip_spec,
            )
        if herm_transpose:
            vel_stored = _conj_transpose_yx_to_xy_program(mesh_xy)(dip_raw)
            if isinstance(dip_raw, jax.Array) and not dip_raw.is_deleted():
                dip_raw.delete()
            del dip_raw
        else:
            vel_stored = dip_raw
        if star_payload is not None:
            irr_idx, is_anti, rot_cart = star_payload
            velocity = unfold_dipole_polar_sharded(
                vel_stored, irr_idx=irr_idx, is_anti=is_anti,
                rot_cart=rot_cart, mesh=mesh_xy,
            )
            if (velocity is not vel_stored
                    and isinstance(vel_stored, jax.Array)
                    and not vel_stored.is_deleted()):
                vel_stored.delete()
            del vel_stored
        else:
            velocity = vel_stored
        if has_energies:
            er_s = io.read_slab(energy_name, shape=(nk_stored, rp), offset=(0, rows[0]),
                valid_shape=(nk_stored, nr), dtype=np.float64, partition_spec=P(None, "x"))
            ec_s = io.read_slab(energy_name, shape=(nk_stored, cp), offset=(0, cols[0]),
                valid_shape=(nk_stored, nc), dtype=np.float64, partition_spec=P(None, "y"))
            if star_payload is not None:
                irr_idx = star_payload[0]
                er = unfold_band_energies_sharded(
                    er_s, irr_idx=irr_idx, mesh=mesh_xy, axis_name="x")
                ec = unfold_band_energies_sharded(
                    ec_s, irr_idx=irr_idx, mesh=mesh_xy, axis_name="y")
            else:
                er, ec = er_s, ec_s
            delta = _dipole_delta_program(mesh_xy, nr, nc, True)(er, ec)
        else:
            delta = io.read_slab(energy_name, shape=(nk_stored, rp, cp),
                offset=(0, rows[0], cols[0]), valid_shape=(nk_stored, nr, nc),
                dtype=np.float64, partition_spec=P(None, "x", "y"))
            delta = _dipole_delta_program(mesh_xy, nr, nc, False)(delta, None)
    attrs.update(
        nbands=int(attrs["nbands"]), nk=int(nk), nrk=int(nk_stored),
        k_storage=(DIPOLE_K_STORAGE_IBZ if star_payload is not None else DIPOLE_K_STORAGE_FULL),
        band_rows=rows, band_cols=cols, stored_bands=int(nb),
        stored_band_rows=int(nb_rows_file),
    )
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
    with open_h5_settled(str(path), "r", settle_s=GUARD_SETTLE_S) as h5:
        assert_committed(h5, path=str(path))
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


def read_qp_state_source_provenance(path) -> dict | None:
    """Read a restart source-state record; ``None`` means legacy/unproven."""
    from .qp_wfn import (QP_STATE_SOURCE_DATASET, _validate_qp_state_source)
    with open_h5_settled(str(path), "r", settle_s=GUARD_SETTLE_S) as h5:
        assert_committed(h5, path=str(path))
        if QP_STATE_SOURCE_DATASET not in h5:
            return None
        raw = h5[QP_STATE_SOURCE_DATASET][()]
    try:
        payload = raw if isinstance(raw, bytes) else np.asarray(raw).tobytes()
        record = json.loads(payload.decode("utf-8", "strict").rstrip("\x00"))
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError(
            f"{path}: {QP_STATE_SOURCE_DATASET} is not valid UTF-8 JSON") \
            from exc
    return _validate_qp_state_source(record, path=str(path))


def read_qp_rotations_metadata(h5_path: str, *, mesh=None) -> dict:
    """Read ONLY the small metadata datasets of ``sigma_mnk.h5`` (/qp_rotations) or legacy ``qp_wfn_rotations.h5``.

    Validates that the file is committed and carries ``U_mnk``,
    ``E_qp_nk_rydberg`` and the metadata tables without loading or unfolding
    the ``O(nk * nb^2)`` ``U_mnk`` tensor (307 GB at 10k bands).
    When ``mesh`` is supplied, reads on rank 0 alone via
    :func:`rank0_read_payload`.
    """
    from .qp_wfn import QP_ROT_METADATA_DATASETS, resolve_qp_rotations_group

    path = os.fspath(h5_path)

    def _read() -> dict:
        with open_h5_settled(path, "r") as h5:
            assert_committed(h5, path=path)
            try:
                grp, grp_prefix = resolve_qp_rotations_group(h5)
            except KeyError:
                grp, grp_prefix = h5, ""
            required = ("U_mnk", "E_qp_nk_rydberg") + tuple(QP_ROT_METADATA_DATASETS)
            missing = [name for name in required if name not in grp]
            if missing:
                raise ValueError(
                    f"{os.path.basename(path)} is not a complete QP rotation "
                    f"artifact; missing {sorted(set(missing))}.")
            if "kirr_to_kfull" not in grp:
                raise ValueError(_REGENERATE)
            return {
                "band_range": np.asarray(grp["band_range"][()], dtype=np.int64),
                "kpoints_crys": np.asarray(grp["kpoints_crys"][()], dtype=np.float64),
                "kgrid": np.asarray(grp["kgrid"][()], dtype=np.int64),
                "kirr_to_kfull": np.asarray(grp["kirr_to_kfull"][()], dtype=np.int64),
                "U_shape": tuple(int(s) for s in grp["U_mnk"].shape),
                "qp_rotations_group": grp_prefix,
            }

    if mesh is not None:
        return rank0_read_payload(
            path, stage="qp_rotations.read_metadata", read=_read, mesh=mesh,
        )
    return _read()


def _read_qp_rotations_header_from_handle(h5, path: str) -> dict:
    """Parse all non-``U_mnk`` metadata, small tables, and provenance in ONE open."""
    from .qp_wfn import (
        K_STORAGE_FULL,
        K_STORAGE_IBZ,
        QP_ENERGY_DEFINITION_ATTR,
        QP_ROT_FULL_ENERGIES_DATASET,
        QP_ROT_METADATA_DATASETS,
        QP_ROT_OCCUPATIONS_DATASET,
        QP_ROT_SC_IN_RANGE_DATASET,
        QP_ROT_SC_POLICY_GROUP,
        QP_ROT_SC_POLICY_SCHEMA,
        QP_ROT_SC_PROTECTED_DATASET,
        QP_ROT_SCISSOR_FIELDS,
        QP_ROT_WFN_FINGERPRINT_ATTR,
        QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR,
        QP_SOLVER_ATTR,
        QP_WFN_OCC_FAMILY_ATTR,
        QP_WFN_OCC_HASH_ATTR,
        QP_WFN_OCC_MU_RY_ATTR,
        QP_WFN_OCC_NELEC_ATTR,
        QP_WFN_OCC_WIDTH_RY_ATTR,
        SIGMA_EVAL_PROVENANCE_ATTR,
        _qp_provenance_attrs,
        _require_wfn_fingerprint,
        broadcast_ibz_to_full_bz,
        normalize_qp_sc_seed_policy,
        resolve_qp_rotations_group,
    )

    assert_committed(h5, path=path)
    try:
        grp, grp_prefix = resolve_qp_rotations_group(h5)
    except KeyError:
        grp, grp_prefix = h5, ""
    missing = [name for name in ("U_mnk", "E_qp_nk_rydberg") + tuple(QP_ROT_METADATA_DATASETS)
               if name not in grp]
    if missing:
        raise ValueError(
            f"{os.path.basename(path)} is not a complete QP rotation "
            f"artifact; missing {sorted(set(missing))}.")
    if "kirr_to_kfull" not in grp:
        raise ValueError(_REGENERATE)

    def _qual(ds_name: str) -> str:
        return f"{grp_prefix}/{ds_name}" if grp_prefix else ds_name

    star = _read_star_map_from_handle(h5, _qual("U_mnk"), path=path)
    u_shape = tuple(int(s) for s in grp["U_mnk"].shape)
    nk_full = int(star[0].size) if star is not None else int(u_shape[0])

    def _read_small_full_bz(ds_name: str, dtype):
        ds_star = _read_star_map_from_handle(h5, _qual(ds_name), path=path)
        arr = np.asarray(grp[ds_name][()], dtype=dtype)
        return (arr if ds_star is None
                else np.asarray(broadcast_ibz_to_full_bz(arr, *ds_star), dtype=dtype))

    header: dict = {
        "U_shape": u_shape,
        "U_k_storage": K_STORAGE_IBZ if star is not None else K_STORAGE_FULL,
        "star_tables": star,
        "nk_full": nk_full,
        "qp_rotations_group": grp_prefix,
        "E_qp_nk_rydberg": _read_small_full_bz("E_qp_nk_rydberg", np.float64),
        "band_range": np.asarray(grp["band_range"][()], dtype=np.int64),
        "kpoints_crys": np.asarray(grp["kpoints_crys"][()], dtype=np.float64),
        "kgrid": np.asarray(grp["kgrid"][()], dtype=np.int64),
        "kirr_to_kfull": np.asarray(grp["kirr_to_kfull"][()], dtype=np.int64),
    }

    has_full_energies = QP_ROT_FULL_ENERGIES_DATASET in grp
    has_occupations = QP_ROT_OCCUPATIONS_DATASET in grp
    if has_full_energies:
        full_energies = _read_small_full_bz(QP_ROT_FULL_ENERGIES_DATASET, np.float64)
        band_start, band_stop = (int(x) for x in header["band_range"].tolist())
        if (full_energies.ndim != 2
                or full_energies.shape[0] != nk_full
                or full_energies.shape[1] < band_stop
                or not np.all(np.isfinite(full_energies))):
            raise ValueError(
                f"{os.path.basename(path)} has invalid complete final "
                f"energy ladder shape {full_energies.shape} for nk_full="
                f"{nk_full} and band_stop={band_stop}.")
        if not np.array_equal(
                full_energies[:, band_start:band_stop],
                np.asarray(header["E_qp_nk_rydberg"], dtype=np.float64)):
            raise ValueError(
                f"{os.path.basename(path)} has a complete final energy "
                "ladder whose active slice differs from E_qp_nk_rydberg.")
        header[QP_ROT_FULL_ENERGIES_DATASET] = full_energies

    def _text(value):
        return value.decode("ascii") if isinstance(value, bytes) else str(value)

    occupation_attrs = {
        "occ_hash": QP_WFN_OCC_HASH_ATTR,
        "mu_ry": QP_WFN_OCC_MU_RY_ATTR,
        "smearing_family": QP_WFN_OCC_FAMILY_ATTR,
        "smearing_width_ry": QP_WFN_OCC_WIDTH_RY_ATTR,
        "n_electrons": QP_WFN_OCC_NELEC_ATTR,
    }
    occupation_present = {
        key: name in grp.attrs for key, name in occupation_attrs.items()}
    if has_occupations != all(occupation_present.values()) \
            or (any(occupation_present.values())
                and not all(occupation_present.values())):
        present = sorted(k for k, yes in occupation_present.items() if yes)
        missing_occ = sorted(k for k, yes in occupation_present.items() if not yes)
        raise ValueError(
            f"{os.path.basename(path)} has incomplete final occupation "
            f"provenance: table={has_occupations}, attrs={present}, "
            f"missing attrs={missing_occ}.")
    if has_occupations:
        occupations = _read_small_full_bz(QP_ROT_OCCUPATIONS_DATASET, np.float64)
        band_stop = int(header["band_range"][1])
        if (occupations.ndim != 2
                or occupations.shape[0] != nk_full
                or occupations.shape[1] < band_stop
                or not np.all(np.isfinite(occupations))):
            raise ValueError(
                f"{os.path.basename(path)} has invalid final occupation "
                f"table shape {occupations.shape} for nk_full={nk_full} "
                f"and band_stop={band_stop}.")
        provenance = {
            "occ_hash": _text(grp.attrs[QP_WFN_OCC_HASH_ATTR]),
            "mu_ry": float(grp.attrs[QP_WFN_OCC_MU_RY_ATTR]),
            "smearing_family": _text(grp.attrs[QP_WFN_OCC_FAMILY_ATTR]),
            "smearing_width_ry": float(grp.attrs[QP_WFN_OCC_WIDTH_RY_ATTR]),
            "n_electrons": float(grp.attrs[QP_WFN_OCC_NELEC_ATTR]),
        }
        if (not provenance["occ_hash"]
                or provenance["smearing_family"] not in ("mp1", "fd", "fixed")
                or not all(np.isfinite(provenance[key]) for key in
                           ("mu_ry", "smearing_width_ry", "n_electrons"))):
            raise ValueError(
                f"{os.path.basename(path)} has invalid final occupation "
                "provenance values.")
        header[QP_ROT_OCCUPATIONS_DATASET] = occupations
        header["occupation_provenance"] = provenance
    else:
        header["occupation_provenance"] = None

    if QP_ROT_SC_POLICY_GROUP in grp:
        group = grp[QP_ROT_SC_POLICY_GROUP]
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
        band_start, band_stop = (int(x) for x in header["band_range"].tolist())
        header["sc_seed_policy"] = normalize_qp_sc_seed_policy(
            {
                "protected_mask": np.asarray(group[QP_ROT_SC_PROTECTED_DATASET][()]),
                "in_range_mask": np.asarray(group[QP_ROT_SC_IN_RANGE_DATASET][()]),
                "active_scissor": fit,
            },
            nk=nk_full,
            nb=band_stop - band_start,
        )
    else:
        header["sc_seed_policy"] = None

    has_scheme = QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR in grp.attrs
    has_fingerprint = QP_ROT_WFN_FINGERPRINT_ATTR in grp.attrs
    if has_scheme != has_fingerprint:
        raise ValueError(
            f"{os.path.basename(path)} has an incomplete source-WFN "
            "identity: fingerprint and scheme attributes must appear "
            "together.")
    if has_fingerprint:
        scheme = _text(grp.attrs[QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR])
        fingerprint = _require_wfn_fingerprint(
            _text(grp.attrs[QP_ROT_WFN_FINGERPRINT_ATTR]),
            where=f"{os.path.basename(path)} source-WFN fingerprint")
    else:
        scheme = fingerprint = None
    header["source_wfn_fingerprint_scheme"] = scheme
    header["source_wfn_fingerprint"] = fingerprint

    raw_method = {
        "qp_solver": (_text(grp.attrs[QP_SOLVER_ATTR])
                      if QP_SOLVER_ATTR in grp.attrs else None),
        "qp_energy_definition": (_text(grp.attrs[QP_ENERGY_DEFINITION_ATTR])
                                 if QP_ENERGY_DEFINITION_ATTR in grp.attrs else None),
        "sigma_eval_provenance": (_text(grp.attrs[SIGMA_EVAL_PROVENANCE_ATTR])
                                  if SIGMA_EVAL_PROVENANCE_ATTR in grp.attrs else None),
    }
    _qp_provenance_attrs(**raw_method)
    header.update(raw_method)
    return header


def read_qp_rotations_header(h5_path: str, *, mesh=None) -> dict:
    """Read ALL ``sigma_mnk.h5`` (/qp_rotations) or legacy ``qp_wfn_rotations.h5`` metadata, small tables, and provenance without reading ``U_mnk``.

    Performs ONE rank-0 ``open_h5_settled`` + ``assert_committed`` read and
    broadcasts via :func:`rank0_read_payload` so collective consumers such as
    ``postprocess.rotate_wfn_to_qp`` never OOM or storm Lustre MDS.
    """
    path = os.fspath(h5_path)

    def _read() -> dict:
        with open_h5_settled(path, "r") as h5:
            return _read_qp_rotations_header_from_handle(h5, path)

    if mesh is not None:
        return rank0_read_payload(
            path, stage="qp_rotations.read_header", read=_read, mesh=mesh,
        )
    return _read()


def read_qp_rotations_artifact(h5_path: str) -> dict:
    """Read one complete QP rotations Hamiltonian artifact (``sigma_mnk.h5`` ``/qp_rotations`` or legacy ``qp_wfn_rotations.h5``).

    The physics arrays are unfolded through
    :func:`read_qp_rotations_full_bz`, so wedge and full-BZ storage retain
    one meaning.  Reads all metadata, provenance, and small tables in a single
    committed open and streams ``U_mnk`` in bounded ``<= 256 MiB`` k-chunks.
    """
    path = os.fspath(h5_path)
    with open_h5_settled(path, "r") as h5:
        arrays = _read_qp_rotations_header_from_handle(h5, path)
        star = arrays["star_tables"]
        grp_prefix = arrays.get("qp_rotations_group") or ""
        u_ds = h5[f"{grp_prefix}/U_mnk"] if grp_prefix else h5["U_mnk"]
        nk_stored = int(u_ds.shape[0])
        row_bytes = max(1, int(np.prod(u_ds.shape[1:])) * int(np.dtype(u_ds.dtype).itemsize))
        k_chunk = max(1, (256 << 20) // row_bytes)
        u_stored = np.empty(u_ds.shape, dtype=u_ds.dtype)
        for k0 in range(0, nk_stored, k_chunk):
            k1 = min(nk_stored, k0 + k_chunk)
            u_stored[k0:k1] = u_ds[k0:k1]
    if star is not None:
        from .qp_wfn import broadcast_ibz_to_full_bz
        arrays["U_mnk"] = np.asarray(broadcast_ibz_to_full_bz(u_stored, *star))
    else:
        arrays["U_mnk"] = u_stored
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
    """``sigma_mnk.h5`` (/qp_rotations) or legacy ``qp_wfn_rotations.h5`` k-indexed arrays, ON THE FULL BZ.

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
    from .qp_wfn import (
        QP_ROT_K_DATASETS,
        broadcast_ibz_to_full_bz,
        resolve_qp_rotations_group,
    )
    names = tuple(datasets) if datasets is not None else QP_ROT_K_DATASETS
    out = {}
    with open_h5_settled(h5_path, "r") as f:
        assert_committed(f, path=h5_path)
        try:
            grp, grp_prefix = resolve_qp_rotations_group(f)
        except KeyError:
            grp, grp_prefix = f, ""
        star_ds = f"{grp_prefix}/{names[0]}" if grp_prefix else names[0]
        star = _read_star_map_from_handle(f, star_ds, path=h5_path)
        for name in names:
            if name not in grp:
                continue
            ds = grp[name]
            if ds.ndim >= 3 and int(ds.size) * int(np.dtype(ds.dtype).itemsize) > (16 << 20):
                nk_stored = int(ds.shape[0])
                row_bytes = max(1, int(np.prod(ds.shape[1:])) * int(np.dtype(ds.dtype).itemsize))
                k_chunk = max(1, (256 << 20) // row_bytes)
                arr = np.empty(ds.shape, dtype=ds.dtype)
                for k0 in range(0, nk_stored, k_chunk):
                    k1 = min(nk_stored, k0 + k_chunk)
                    arr[k0:k1] = ds[k0:k1]
            else:
                arr = np.asarray(ds[()])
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
	from .qp_wfn import resolve_qp_rotations_group
	with open_h5_settled(path, "r") as f:
		assert_committed(f, path=path)
		try:
			grp, _ = resolve_qp_rotations_group(f)
		except KeyError:
			grp = f
		has_rot = "E_qp_nk_rydberg" in grp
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
            from symmetry_maps import (CLOSURE_TOL_DEFAULT,
                                       bgw_integer_q_to_fractional,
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
                    plan.spatial_ops, tnp=plan.translations,
                    tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(basis.lattice))))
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
    from .paths import resolve_v_bispinor_path
    from .slab_io import SlabIO
    path = resolve_v_bispinor_path(directory, for_write=False)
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

    Prefers canonical LORRAX 1.0 ``tmp/interactions.h5`` (or
    ``interactions.h5``) and falls back transparently to legacy
    ``isdf_tensors_*.h5``.  Multiple competing bundles are refused.
    """
    from .paths import INTERACTIONS_FILENAME, _note_legacy_file
    input_dir = os.path.dirname(os.path.abspath(input_file))
    canon_cands = [
        p for p in (
            os.path.join(input_dir, "tmp", INTERACTIONS_FILENAME),
            os.path.join(input_dir, INTERACTIONS_FILENAME),
        )
        if os.path.isfile(p)
    ]
    if len(canon_cands) == 1:
        return canon_cands[0]
    if len(canon_cands) > 1:
        raise ValueError(
            f"GATE bse_restart_ambiguous: input_file={input_file!r}; "
            f"got: {len(canon_cands)} canonical restart bundles: "
            f"{sorted(canon_cands)}. "
            f"want: exactly one canonical bundle in the run directory "
            f"(including tmp/)."
        )
    candidates = []
    candidates.extend(sorted(glob.glob(os.path.join(input_dir, "tmp", "isdf_tensors_*.h5"))))
    candidates.extend(sorted(glob.glob(os.path.join(input_dir, "isdf_tensors_*.h5"))))
    candidates = [p for p in candidates if os.path.exists(p)]
    if not candidates:
        raise FileNotFoundError(
            f"Could not find canonical restart file tmp/{INTERACTIONS_FILENAME} "
            f"(or legacy isdf_tensors_*.h5) in {input_dir}"
        )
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
    _note_legacy_file(os.path.basename(candidates[0]), INTERACTIONS_FILENAME)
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
            mu=(0, self._mu), sharding=sharding.spec, allow_pad=True)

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


def read_dipole_metadata(path, *, mesh=None):
    """Return small dipole provenance and coverage attributes (rank-0 read when distributed).

    Always exposes ``nk`` as the full-BZ logical k-count alongside ``nrk``
    (stored k-count) and ``k_storage`` (``"ibz"`` or ``"full"``).
    """
    from .dipole import (
        read_dipole_k_storage,
        read_dipole_star_tables,
        require_dipole_format,
    )
    from .onebody import open_onebody_group

    def _read():
        with open_h5_settled(path, "r") as f:
            grp, _ = open_onebody_group(f, "dipole")
            attrs = dict(grp.attrs)
            sh = tuple(int(s) for s in grp["dipole_cart"].shape)
            k_storage = read_dipole_k_storage(grp)
            star = read_dipole_star_tables(grp, dipole_path=path)
            attrs["stored_band_rows"] = int(sh[-2])
            attrs["stored_bands"] = int(sh[-1])
            attrs["k_storage"] = str(k_storage)
            if star is not None:
                attrs["nk"] = int(star.nk_full)
                attrs["nrk"] = int(sh[1])
                attrs["nk_ibz"] = int(sh[1])
            else:
                attrs.setdefault("nk", int(sh[1]))
                attrs.setdefault("nrk", int(sh[1]))
        require_dipole_format(attrs, dipole_path=path)
        return attrs

    return rank0_read_payload(
        str(path), stage="restart.read_dipole_metadata", read=_read, mesh=mesh)


def read_dipole_cv_block(path, *, nelec: int, mesh: Mesh, wfn_path):
    """Static-head c/v rectangle on matrix faces, using the same file reader.

    Carrier slots have zero velocity and infinite Delta.  The consuming
    S-tensor contraction reduces only its 3x3 result, never gathers a CV bank.
    Rectangular ``dipole.h5`` files of shape ``(3, nk, nb_rows, nb)`` with
    ``nelec <= nb_rows < nb`` read ``[0:nv, nv:nb]`` and Hermitian-conjugate
    transpose locally to ``(3, nk, nc, nv)`` via :func:`load_dipole_h5`.
    IBZ-stored dipole files are unfolded transparently to the full BZ.
    The existing basis gate uses the physical operator's WFN reference;
    operator/window provenance stays with the head's admission owner.
    """
    from .dipole import (
        read_dipole_star_tables,
        require_dipole_basis,
        require_dipole_format,
    )
    from .onebody import open_onebody_group

    def _read_cv_meta():
        with open_h5_settled(path, "r") as f:
            grp, _ = open_onebody_group(f, "dipole")
            require_dipole_format(grp.attrs, dipole_path=path)
            sh = tuple(int(s) for s in grp["dipole_cart"].shape)
            if len(sh) != 4 or sh[0] != 3 or not (1 <= sh[2] <= sh[3]):
                raise ValueError(
                    f"{path}: dipole_cart must be (3, nk, nb_rows, nb) with "
                    f"1 <= nb_rows <= nb, got {sh}")
            _, nk_stored_l, nb_rows_l, nb_l = sh
            star_l = read_dipole_star_tables(grp, dipole_path=path)
            nk_l = int(star_l.nk_full) if star_l is not None else int(nk_stored_l)
            nv_l = max(0, min(int(nelec), int(nb_l)))
            if nv_l == 0 or nv_l == nb_l:
                require_dipole_basis(grp.attrs, dipole_path=path, wfn_path=wfn_path)
            elif nb_rows_l < nv_l:
                raise ValueError(
                    f"GATE dipole_band_window: {path!s} stores only {nb_rows_l} "
                    f"dipole rows, fewer than occupied count nelec={nv_l}; "
                    "regenerate dipole.h5 with --dipole-band-rows >= nelec.")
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
                              nk_full, mesh: Mesh, carrier: int | None = None,
                              row_carrier: int | None = None,
                              require_square: bool = False,
                              _dipole_shape: tuple[int, int, int, int] | None = None):
    """Parent-indexed Cartesian velocity blocks ``(parent, cart, band, band)`` or 2D-sharded tiles.

    Read through SlabIO: one collective read of the parent rows.

    * When ``carrier`` is given (e.g. ``head_storage_extent(mesh, nb)``), each
      rank reads ONLY its own ``(row_carrier/Px, carrier/Py)`` band tile via
      ``partition_spec=P(None, None, 'x', 'y')`` (zero-padded past valid extents
      by SlabIO) and returns a ``jax.Array`` of shape ``(3, n_parent,
      row_carrier, carrier)`` at ``P(None, None, 'x', 'y')`` in the caller's
      ``parent_rows`` order.  For square files (or when ``band_stop <= nb_rows``)
      ``row_carrier == carrier``; for rectangular files (``nb_rows < band_stop``),
      ``row_carrier`` is the minimal ``Px``-aligned carrier covering
      ``nb_rows - band_start`` rows.  Zero all-gather and ``O(1/P)`` memory.
    * When ``carrier`` is ``None`` (replicated host consumers such as
      ``bandstructure.orbital``), reads ``P(None, None, ('x','y'), None)`` and
      gathers the host ``(n_parent, 3, nb, nb)`` array.  COLLECTIVE over ``mesh``.
    """
    from runtime.padding import padded_axis
    from .dipole import (
        DIPOLE_DATASET,
        read_dipole_star_tables,
        require_dipole_format,
        unfold_dipole_polar_sharded,
    )
    from .onebody import open_onebody_group
    from .slab_io import SlabIO

    if _dipole_shape is not None:
        sh_hint = tuple(int(s) for s in _dipole_shape)
        if len(sh_hint) != 4 or sh_hint[0] != 3 or not (1 <= sh_hint[2] <= sh_hint[3]):
            raise ValueError(
                f"{path}: dipole_cart must be (3, nk, nb_rows, nb) with "
                f"1 <= nb_rows <= nb, got {sh_hint}")

    def _read_parent_window_meta():
        with open_h5_settled(path, "r") as f:
            grp, g_pfx = open_onebody_group(f, "dipole")
            require_dipole_format(grp.attrs, dipole_path=path)
            sh = tuple(int(s) for s in grp[DIPOLE_DATASET].shape)
            if len(sh) != 4 or sh[0] != 3 or not (1 <= sh[2] <= sh[3]):
                raise ValueError(
                    f"{path}: dipole_cart must be (3, nk, nb_rows, nb) with "
                    f"1 <= nb_rows <= nb, got {sh}")
            star_l = read_dipole_star_tables(grp, dipole_path=path)
            star_payload_l = (
                None if star_l is None else (
                    star_l.irr_idx_k, star_l.is_anti_k, star_l.rot_cart_k,
                )
            )
            return int(sh[1]), int(sh[2]), int(sh[3]), g_pfx, star_payload_l

    nk_stored, nb_rows_file, nb_file, grp_prefix, star_payload = rank0_read_payload(
        str(path), stage="restart.read_dipole_parent_window/meta",
        read=_read_parent_window_meta, mesh=mesh)
    nk_logical = int(star_payload[0].size) if star_payload is not None else int(nk_stored)
    if nk_logical != int(nk_full):
        raise ValueError(
            "dipole_cart must retain its full-BZ file indexing; "
            f"got {nk_logical} rows, want {nk_full}")
    b0, b1 = int(band_start), int(band_stop)
    if not 0 <= b0 < b1 <= int(nb_file):
        raise ValueError(
            f"dipole band window [{b0},{b1}) outside the file's {nb_file} bands")
    if b0 >= int(nb_rows_file):
        raise ValueError(
            f"dipole band window [{b0},{b1}) starts at or past stored rows "
            f"{nb_rows_file}")
    if require_square and b1 > int(nb_rows_file):
        raise ValueError(
            f"GATE dipole_band_window: {path!s} stores rectangular rows "
            f"[0,{nb_rows_file}) x cols [0,{nb_file}), which cannot satisfy "
            f"required square band window [{b0},{b1}); regenerate dipole.h5 "
            f"without --dipole-band-rows (or with --dipole-band-rows >= {b1}).")
    rows = np.asarray(parent_rows, dtype=np.int64).reshape(-1)
    if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= int(nk_logical)):
        raise ValueError(
            f"dipole parent rows out of range [0, {nk_logical}): "
            f"min={int(rows.min())}, max={int(rows.max())}")
    # read_slabs wants disjoint windows in ascending file order.
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    if sorted_rows.size and np.any(np.diff(sorted_rows) == 0):
        raise ValueError("dipole parent rows must be distinct")
    nb = b1 - b0
    nr = min(b1, int(nb_rows_file)) - b0

    if star_payload is not None:
        irr_all, anti_all, rot_all = star_payload
        needed_ibz = np.asarray(irr_all, dtype=np.int64)[rows]
        needed_anti = np.asarray(anti_all, dtype=np.bool_)[rows]
        needed_rot = np.asarray(rot_all, dtype=np.float64)[rows]
        uniq_ibz, inv_pos = np.unique(needed_ibz, return_inverse=True)
        if carrier is not None:
            cc = int(carrier)
            if cc < nb:
                raise ValueError(
                    f"dipole carrier {cc} smaller than band window width {nb}")
            if row_carrier is not None:
                rc = int(row_carrier)
                if rc < nr or rc % int(mesh.shape["x"]):
                    raise ValueError(
                        f"dipole row_carrier {rc} must be >= {nr} and divisible by "
                        f"px={int(mesh.shape['x'])}")
            elif nr == nb:
                rc = cc
            else:
                rc = int(padded_axis(
                    nr, int(mesh.shape["x"]),
                    name="dipole parent band rows").carrier)
            if rows.size == 0:
                return jnp.zeros((3, 0, rc, cc), dtype=np.complex128,
                                 device=NamedSharding(mesh, P(None, None, "x", "y")))
            with SlabIO(path, mode="r", mesh=mesh, group=grp_prefix) as io:
                if (uniq_ibz.size == int(nk_stored)
                        and np.array_equal(uniq_ibz, np.arange(nk_stored, dtype=np.int64))):
                    v_uniq = io.read_slab(
                        DIPOLE_DATASET,
                        shape=(3, int(nk_stored), rc, cc),
                        offset=(0, 0, b0, b0),
                        valid_shape=(3, int(nk_stored), nr, nb),
                        partition_spec=P(None, None, "x", "y"),
                        dtype=np.complex128)
                else:
                    offsets = np.asarray([(0, int(r), b0, b0) for r in uniq_ibz], np.int64)
                    valid = np.asarray([(3, 1, nr, nb)] * len(uniq_ibz), np.int64)
                    v_raw = io.read_slabs(
                        DIPOLE_DATASET, shape=(3, 1, rc, cc),
                        offsets=offsets, valid_shapes=valid,
                        partition_spec=P(None, None, "x", "y"),
                        window_axis=1, dtype=np.complex128)
                    v_uniq = _parent_window_tile_squeeze(mesh)(v_raw)
                    if isinstance(v_raw, jax.Array) and not v_raw.is_deleted():
                        v_raw.delete()
                    del v_raw
            v_out = unfold_dipole_polar_sharded(
                v_uniq,
                irr_idx=inv_pos.astype(np.int32),
                is_anti=needed_anti,
                rot_cart=needed_rot,
                mesh=mesh,
            )
            if (v_out is not v_uniq
                    and isinstance(v_uniq, jax.Array)
                    and not v_uniq.is_deleted()):
                v_uniq.delete()
            return v_out
        if nr < nb:
            raise ValueError(
                f"dipole band window [{b0},{b1}) exceeds rectangular file's "
                f"{nb_rows_file} stored rows for host parent window read")
        if rows.size == 0:
            return np.zeros((0, 3, nb, nb), dtype=np.complex128)
        xy = tuple(mesh.axis_names)
        nbp = int(padded_axis(nb, mesh, name="dipole parent band rows").carrier)
        offsets = np.asarray([(0, int(r), b0, b0) for r in uniq_ibz], np.int64)
        valid = np.asarray([(3, 1, nb, nb)] * len(uniq_ibz), np.int64)
        with SlabIO(path, mode="r", mesh=mesh, group=grp_prefix) as io:
            v = io.read_slabs(DIPOLE_DATASET, shape=(3, 1, nbp, nb),
                              offsets=offsets, valid_shapes=valid,
                              partition_spec=P(None, None, xy, None),
                              window_axis=1, dtype=np.complex128)
        v = _parent_window_gather(nb, mesh)(v)
        window = np.asarray(v.addressable_data(0))          # (3, n_uniq, nb, nb)
        v_sel = window[:, inv_pos, :, :]                    # (3, n_req, nb, nb)
        if np.any(needed_anti):
            v_sel = np.where(needed_anti[None, :, None, None], np.conj(v_sel), v_sel)
        if not np.allclose(needed_rot, np.eye(3, dtype=np.float64)[None], rtol=0.0, atol=1.0e-15):
            v_sel = np.einsum("kab,bkmn->akmn", needed_rot, v_sel)
        return np.ascontiguousarray(np.moveaxis(v_sel, 1, 0))

    nk_file = nk_stored
    if carrier is not None:
        cc = int(carrier)
        if cc < nb:
            raise ValueError(
                f"dipole carrier {cc} smaller than band window width {nb}")
        if row_carrier is not None:
            rc = int(row_carrier)
            if rc < nr or rc % int(mesh.shape["x"]):
                raise ValueError(
                    f"dipole row_carrier {rc} must be >= {nr} and divisible by "
                    f"px={int(mesh.shape['x'])}")
        elif nr == nb:
            rc = cc
        else:
            rc = int(padded_axis(
                nr, int(mesh.shape["x"]),
                name="dipole parent band rows").carrier)
        if sorted_rows.size == 0:
            return jnp.zeros((3, 0, rc, cc), dtype=np.complex128,
                             device=NamedSharding(mesh, P(None, None, "x", "y")))
        with SlabIO(path, mode="r", mesh=mesh, group=grp_prefix) as io:
            if (sorted_rows.size == int(nk_file)
                    and np.array_equal(sorted_rows, np.arange(nk_file, dtype=np.int64))
                    and np.array_equal(order, np.arange(nk_file, dtype=np.int64))):
                # Contiguous full-BZ read in file order: one single contiguous hyperslab.
                return io.read_slab(
                    DIPOLE_DATASET,
                    shape=(3, int(nk_file), rc, cc),
                    offset=(0, 0, b0, b0),
                    valid_shape=(3, int(nk_file), nr, nb),
                    partition_spec=P(None, None, "x", "y"),
                    dtype=np.complex128)
            offsets = np.asarray([(0, int(r), b0, b0) for r in sorted_rows], np.int64)
            valid = np.asarray([(3, 1, nr, nb)] * len(sorted_rows), np.int64)
            v = io.read_slabs(DIPOLE_DATASET, shape=(3, 1, rc, cc),
                              offsets=offsets, valid_shapes=valid,
                              partition_spec=P(None, None, "x", "y"),
                              window_axis=1, dtype=np.complex128)
        if np.array_equal(order, np.arange(len(rows), dtype=np.int64)):
            return _parent_window_tile_squeeze(mesh)(v)
        inv = device_put_process_local(
            np.argsort(order).astype(np.int32), NamedSharding(mesh, P()))
        return _parent_window_tile_reorder(mesh)(v, inv)
    if nr < nb:
        raise ValueError(
            f"dipole band window [{b0},{b1}) exceeds rectangular file's "
            f"{nb_rows_file} stored rows for host parent window read")
    if rows.size == 0:
        return np.zeros((0, 3, nb, nb), dtype=np.complex128)
    xy = tuple(mesh.axis_names)
    nbp = int(padded_axis(nb, mesh, name="dipole parent band rows").carrier)
    offsets = np.asarray([(0, int(r), b0, b0) for r in sorted_rows], np.int64)
    valid = np.asarray([(3, 1, nb, nb)] * len(sorted_rows), np.int64)
    with SlabIO(path, mode="r", mesh=mesh, group=grp_prefix) as io:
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
    from .onebody import open_onebody_group
    want = {"prov_skip_vnl": skip_vnl, "prov_vnl_mode": vnl_mode}
    with open_h5_settled(str(path), "r") as h5:
        grp, _ = open_onebody_group(h5, "dipole")
        require_dipole_format(grp.attrs, dipole_path=path)
        attrs = {k: grp.attrs[k] for k in (*want, "prov_hubbard", "prov_bispinor")
                 if k in grp.attrs}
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


_KIN_ION_META_CACHE: dict[tuple[str, str], tuple[tuple[int, int], tuple]] = {}


def _kin_ion_stat_stamp(h5_path) -> tuple[str, tuple[int, int]]:
	raw_path = os.fspath(h5_path)
	real = os.path.realpath(os.path.abspath(raw_path))
	st = os.stat(raw_path)
	return real, (int(st.st_mtime_ns), int(st.st_size))


def _read_kin_ion_provenance_from_handle(h5, *, h5_path) -> dict:
	from file_io.kin_ion import (K_STORAGE_FULL, K_STORAGE_IBZ)
	from file_io.onebody import open_onebody_group
	raw_path = os.fspath(h5_path)
	assert_committed(h5, path=raw_path)
	grp, grp_prefix = open_onebody_group(h5, "kin_ion")
	if "kin_ion" not in grp or not isinstance(grp["kin_ion"], h5py.Dataset):
		raise KeyError("Dataset 'kin_ion' missing from kin_ion file")
	ds_path = f"{grp_prefix}/kin_ion" if grp_prefix else "kin_ion"
	star = _read_star_map_from_handle(h5, ds_path, path=raw_path)
	ds = grp["kin_ion"]
	shape = tuple(int(s) for s in ds.shape)
	out = {k: v for k, v in ds.attrs.items()}
	out["_shape"] = shape
	out["_k_storage"] = (K_STORAGE_FULL if star is None else K_STORAGE_IBZ)
	out["_nk_logical"] = (int(shape[0]) if star is None else int(star[0].size))
	try:
		real, stamp = _kin_ion_stat_stamp(raw_path)
		if len(shape) == 3:
			_KIN_ION_META_CACHE[(real, "kin_ion")] = (
				stamp, (star, shape[0], shape[1], shape[2], grp_prefix))
	except OSError:
		pass
	return out


def validate_kin_ion_against_run(
	h5_path: str,
	*,
	expected_bispinor: bool,
	sys_dim: int | None = None,
	nk: int | None = None,
	band_stop: int | None = None,
	nspinor: int | None = None,
	kpoints_full_crys=None,
	wfn=None,
	expected_wfn_fingerprint: str | None = None,
	expected_soc: bool | None = None,
	expected_truncation_2d: bool | None = None,
	expected_fft_grid=None,
	expected_ngkmax: int | None = None,
	expected_pseudopotentials=None,
	nlcc: bool | None = None,
	core_charge=lambda: (),
	allow_legacy: bool | None = None,
	print_fn=print,
) -> dict:
	"""Validate pristine kinetic+ionic provenance before its slab is read.

	kin_ion is an operator on psi_L, so no four-current carrier enters it.
	``kpoints_full_crys`` (the run's ``(nk, 3)`` full-BZ list, the order it
	indexes the unfolded slab with) is checked against the file's own
	(:func:`check_kpoints_against_run`). Also enforces WFN fingerprint, SOC,
	2D truncation, FFT grid, ngkmax, and pseudopotential provenance stamps
	written by ``gw.kin_ion_io``, and what the file holds of the xc of the core
	charge against ``nlcc`` (:func:`file_io.kin_ion.core_xc_mismatch`, which
	calls ``core_charge``)."""
	raw_path = os.fspath(h5_path)
	if not os.path.exists(raw_path):
		raise FileNotFoundError(f"kin_ion file not found: {raw_path}")
	with open_h5_settled(raw_path, "r") as h5:
		attrs = _read_kin_ion_provenance_from_handle(h5, h5_path=raw_path)
		if kpoints_full_crys is not None:
			_check_kpoints_from_handle(
				h5, os.path.basename(raw_path), kpoints_full_crys,
				print_fn=print_fn)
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

	def _decode_attr_str(val) -> str:
		if isinstance(val, bytes):
			return val.decode("utf-8", "replace").strip()
		if isinstance(val, np.ndarray) and val.ndim == 0:
			return _decode_attr_str(val.item())
		return str(val).strip()

	_legacy_ok = allow_legacy_unstamped() if allow_legacy is None else bool(allow_legacy)
	want_fp = expected_wfn_fingerprint
	if want_fp is None and wfn is not None:
		from common.parallel_transport import wfn_fingerprint as _wfn_fp
		want_fp = _wfn_fp(wfn)
	if expected_fft_grid is None and wfn is not None and getattr(wfn, "fft_grid", None) is not None:
		expected_fft_grid = wfn.fft_grid
	if expected_ngkmax is None and wfn is not None and getattr(wfn, "ngkmax", None) is not None:
		expected_ngkmax = int(wfn.ngkmax)

	if want_fp is not None:
		stored_fp_raw = attrs.get("wfn_fingerprint")
		stored_fp = "" if stored_fp_raw is None else _decode_attr_str(stored_fp_raw)
		if not stored_fp:
			if not _legacy_ok:
				raise ValueError(
					f"GATE kin_ion_provenance: {raw_path} lacks wfn_fingerprint stamp; "
					"regenerate kin_ion.h5 from this WFN (or opt in via "
					"LORRAX_ALLOW_LEGACY_UNSTAMPED=1).")
		elif stored_fp != str(want_fp):
			raise ValueError(
				f"GATE kin_ion_provenance: {raw_path} wfn_fingerprint={stored_fp!r} "
				f"does not match this run's WFN fingerprint {str(want_fp)!r}; "
				"regenerate kin_ion.h5 from this WFN.")

	stored_soc = attrs.get("soc")
	if expected_soc is not None:
		if stored_soc is None:
			if not _legacy_ok:
				raise ValueError(
					f"GATE kin_ion_provenance: {raw_path} lacks 'soc' stamp "
					f"(expected soc={bool(expected_soc)}).")
		elif bool(stored_soc) != bool(expected_soc):
			raise ValueError(
				f"GATE kin_ion_provenance: {raw_path} has soc={bool(stored_soc)} "
				f"but this run requires soc={bool(expected_soc)}; regenerate kin_ion.h5.")
	elif nspinor is not None and int(nspinor) == 1 and stored_soc is not None and bool(stored_soc):
		raise ValueError(
			f"GATE kin_ion_provenance: {raw_path} has soc=True but this run uses "
			"nspinor=1 (scalar non-SOC WFN); regenerate kin_ion.h5.")

	stored_trunc = attrs.get("truncation_2d")
	want_trunc = (
		bool(expected_truncation_2d)
		if expected_truncation_2d is not None
		else ((int(sys_dim) == 2) if (sys_dim is not None and stored_trunc is not None) else None)
	)
	if want_trunc is not None:
		if stored_trunc is None:
			if expected_truncation_2d is not None and not _legacy_ok:
				raise ValueError(
					f"GATE kin_ion_provenance: {raw_path} lacks 'truncation_2d' stamp "
					f"(expected truncation_2d={bool(want_trunc)}).")
		elif bool(stored_trunc) != bool(want_trunc):
			raise ValueError(
				f"GATE kin_ion_provenance: {raw_path} has truncation_2d={bool(stored_trunc)} "
				f"but this run requires truncation_2d={bool(want_trunc)}; regenerate kin_ion.h5.")

	if expected_fft_grid is not None and "fft_grid" in attrs:
		got_fg = tuple(int(x) for x in np.asarray(attrs["fft_grid"]).reshape(-1))
		want_fg = tuple(int(x) for x in np.asarray(expected_fft_grid).reshape(-1))
		if got_fg != want_fg:
			raise ValueError(
				f"GATE kin_ion_provenance: {raw_path} has fft_grid={got_fg} "
				f"but this run uses fft_grid={want_fg}; regenerate kin_ion.h5.")

	if expected_ngkmax is not None and "ngkmax" in attrs:
		got_ngk = int(attrs["ngkmax"])
		if got_ngk != int(expected_ngkmax):
			raise ValueError(
				f"GATE kin_ion_provenance: {raw_path} has ngkmax={got_ngk} "
				f"but this run uses ngkmax={int(expected_ngkmax)}; regenerate kin_ion.h5.")

	if expected_pseudopotentials is not None and "pseudopotentials" in attrs:
		want_psp = (
			expected_pseudopotentials
			if isinstance(expected_pseudopotentials, str)
			else str(list(expected_pseudopotentials))
		)
		got_psp = _decode_attr_str(attrs["pseudopotentials"])
		if got_psp != want_psp:
			raise ValueError(
				f"GATE kin_ion_provenance: {raw_path} has pseudopotentials={got_psp!r} "
				f"but this run uses {want_psp!r}; regenerate kin_ion.h5.")

	if nlcc is not None:
		from .kin_ion import CORE_XC_ATTR, core_xc_mismatch
		wrong = core_xc_mismatch(attrs.get(CORE_XC_ATTR), bool(nlcc), core_charge)
		if wrong:
			raise ValueError(
				f"GATE kin_ion_nlcc: got: {raw_path}, {wrong}; want: a file that fits nlcc = "
				f"{str(bool(nlcc)).lower()}; why: the xc between the valence electrons and the core charge "
				"is in this file or nowhere; fix: rewrite it from this deck (lorrax onebody), or set nlcc = "
				f"{str(not nlcc).lower()} to keep its energies.")

	print_fn("  kin_ion: pristine T+V_loc+V_NL; Hartree is built live in G-space.")
	return attrs


@functools.lru_cache(maxsize=None)
def _slice_band_submatrix_fn(mesh: Mesh, out_spec: P, nb: int):
	"""Trim padded ``(nk, nb_pad_x, nb_pad_y)`` to ``(nk, nb, nb)`` on ``out_spec``."""
	import lxkit
	out_sh = NamedSharding(mesh, out_spec)
	nb_i = int(nb)
	names = tuple(mesh.axis_names)
	if (
		out_spec == P(("x", "y"), None, None)
		and "x" in names
		and "y" in names
		and names[-1] == "y"
	):
		from jax import shard_map
		px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
		in_spec = P(None, "x", "y")

		def _staged_trim(x):
			if px > 1:
				x = lxkit.all_to_all(x, "x", split_axis=0, concat_axis=1, tiled=True)
			if py > 1:
				x = lxkit.all_to_all(x, "y", split_axis=0, concat_axis=2, tiled=True)
			return x[:, :nb_i, :nb_i]

		return jax.jit(
			shard_map(
				_staged_trim,
				mesh=mesh,
				in_specs=(in_spec,),
				out_specs=out_spec,
				check_vma=False,
			),
			in_shardings=NamedSharding(mesh, in_spec),
			out_shardings=out_sh,
		)

	@functools.partial(jax.jit, out_shardings=out_sh)
	def _trim(x):
		return x[:, :nb_i, :nb_i]

	return _trim


def _best_submatrix_spec(nk: int, nb: int, mesh: Mesh) -> P:
	"""Highest-parallelism valid PartitionSpec for ``(nk, nb, nb)`` on ``('x','y')``."""
	px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
	if nb % px == 0 and nb % py == 0:
		return P(None, "x", "y")
	if nk % (px * py) == 0:
		return P(("x", "y"), None, None)
	if nk % px == 0 and nb % py == 0:
		return P("x", None, "y")
	if nk % py == 0 and nb % px == 0:
		return P("y", "x", None)
	if nk % px == 0:
		return P("x", None, None)
	if nk % py == 0:
		return P("y", None, None)
	if nb % px == 0:
		return P(None, "x", None)
	if nb % py == 0:
		return P(None, None, "y")
	return P(None, None, None)


def _load_matrix_submatrix(
	h5_path: str,
	dataset: str,
	band_start: int,
	band_stop: int,
	*,
	mesh: Mesh | None,
) -> jax.Array:
	"""Format-owned collective slab read plus authenticated star unfold."""
	from file_io.onebody import open_onebody_group
	from file_io.slab_io import prechecked_ro_open
	from file_io.kin_ion import _unfold_if_ibz
	from file_io.slab_io import SlabIO
	if band_stop <= band_start:
		raise ValueError(f"Invalid band slice [{band_start}, {band_stop})")
	raw_path = os.fspath(h5_path)
	# Authenticate the dataset's own k-storage stamp and star tables once on
	# rank 0 before issuing any collective payload read (reusing the validated
	# provenance cache when stat stamp matches to avoid redundant opens).
	def _read_submatrix_meta():
		if not os.path.exists(raw_path):
			raise FileNotFoundError(f"kin_ion file not found: {raw_path}")
		real, stamp = _kin_ion_stat_stamp(raw_path)
		cached = _KIN_ION_META_CACHE.get((real, dataset))
		if cached is not None and cached[0] == stamp:
			return cached[1]
		with open_h5_settled(raw_path, "r") as h5:
			assert_committed(h5, path=raw_path)
			grp_prefix = ""
			if dataset == "kin_ion":
				grp, grp_prefix = open_onebody_group(h5, "kin_ion")
				ds_path = f"{grp_prefix}/kin_ion" if grp_prefix else "kin_ion"
				ds_obj = grp["kin_ion"]
			else:
				ds_path = dataset
				ds_obj = h5[dataset]
			st = _read_star_map_from_handle(h5, ds_path, path=raw_path)
			nk_s, nb_t, nb_t2 = (int(x) for x in ds_obj.shape)
		meta = (st, nk_s, nb_t, nb_t2, grp_prefix)
		_KIN_ION_META_CACHE[(real, dataset)] = (stamp, meta)
		return meta

	star, nk_stored, nb_total, nb_total2, grp_prefix = rank0_read_payload(
		raw_path, stage=f"restart.load_matrix_submatrix/{dataset}",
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
	has_xy = (
		mesh is not None
		and "x" in getattr(mesh, "axis_names", ())
		and "y" in getattr(mesh, "axis_names", ())
	)
	if has_xy:
		px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
		nb_pad_x = ((nb + px - 1) // px) * px
		nb_pad_y = ((nb + py - 1) // py) * py
		read_spec = P(None, "x", "y")
	else:
		nb_pad_x = nb_pad_y = nb
		read_spec = P(None, None, None)
	with prechecked_ro_open(raw_path), SlabIO(raw_path, mode="r", mesh=mesh, group=grp_prefix) as io:
		arr = io.read_slab(
			dataset,
			shape=(nk_stored, nb_pad_x, nb_pad_y),
			valid_shape=(nk_stored, nb, nb),
			offset=(0, band_start, band_start),
			dtype=jnp.complex128,
			mesh=mesh,
			partition_spec=read_spec,
		)
	arr = _unfold_if_ibz(arr, star)
	if has_xy and (nb_pad_x != nb or nb_pad_y != nb):
		out_spec = _best_submatrix_spec(int(arr.shape[0]), nb, mesh)
		if out_spec == P(("x", "y"), None, None):
			warm_mesh_cliques(mesh)
		arr = _slice_band_submatrix_fn(mesh, out_spec, nb)(arr)
	return arr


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
	raw_path = os.fspath(h5_path)
	if not os.path.exists(raw_path):
		raise FileNotFoundError(f"kin_ion file not found: {raw_path}")
	with open_h5_settled(raw_path, "r") as h5:
		return _read_kin_ion_provenance_from_handle(h5, h5_path=raw_path)


def read_full_bz_dataset(h5_path: str, dataset: str = "kin_ion"):
	"""One dataset of ``onebody.h5`` (/kin_ion) or legacy ``kin_ion.h5``, on the FULL BZ, as a host array.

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
	from file_io.onebody import open_onebody_group
	with open_h5_settled(h5_path, "r") as h5:
		assert_committed(h5, path=h5_path)
		if dataset == "kin_ion":
			grp, grp_prefix = open_onebody_group(h5, "kin_ion")
			ds_path = f"{grp_prefix}/kin_ion" if grp_prefix else "kin_ion"
			ds = grp["kin_ion"]
		else:
			ds_path = dataset
			ds = h5[dataset]
		star = _read_star_map_from_handle(h5, ds_path, path=h5_path)
		arr = np.asarray(ds[()])
	return np.asarray(_unfold_if_ibz(arr, star))


def _read_star_map_from_handle(h5, dataset: str = "kin_ion", *,
                               k_axis: int = 0, path: str = ""):
	"""Validate and read a dataset's star unfold tables from an open handle.

	When ``dataset`` lives inside an HDF5 subgroup (e.g. ``"qp_rotations/U_mnk"``
	or ``"kin_ion/kin_ion"``), reads ``irr_idx_k`` / ``sym_idx_k`` from the
	parent group FIRST (falling back to ``h5`` root only when absent in the
	parent group) so distinct wedges inside one container (such as STAR wedge
	at ``sigma_mnk.h5`` root vs FILE wedge under ``/qp_rotations``) never
	cross-contaminate.
	"""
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
	norm_ds = str(dataset).lstrip("/")
	if ("/" not in norm_ds
			and norm_ds in h5
			and isinstance(h5[norm_ds], h5py.Group)
			and norm_ds in h5[norm_ds]):
		norm_ds = f"{norm_ds}/{norm_ds}"
	if norm_ds not in h5:
		raise KeyError(f"Dataset {dataset!r} missing from {label}")
	ds = h5[norm_ds]
	parent_grp = None
	if "/" in norm_ds:
		parent_path = norm_ds.rsplit("/", 1)[0]
		if parent_path in h5 and isinstance(h5[parent_path], h5py.Group):
			parent_grp = h5[parent_path]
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

	def _table_owner(tbl_name: str):
		if parent_grp is not None and tbl_name in parent_grp:
			return parent_grp
		if tbl_name in h5:
			return h5
		return None

	irr_owner = _table_owner(IRR_IDX_DATASET)
	sym_owner = _table_owner(SYM_IDX_DATASET)
	missing = [n for n, own in ((IRR_IDX_DATASET, irr_owner),
	                            (SYM_IDX_DATASET, sym_owner))
	           if own is None]
	if missing:
		raise ValueError(
			f"{base}: {dataset} claims IBZ storage "
			f"but the file carries no {missing} — the tensor cannot be "
			f"unfolded at all.  A tensor whose reconstruction tables "
			f"live elsewhere is a tensor that silently decays.")
	irr = np.asarray(irr_owner[IRR_IDX_DATASET][()], dtype=np.int32)
	sidx = np.asarray(sym_owner[SYM_IDX_DATASET][()], dtype=np.int32)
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
		assert_committed(h5, path=h5_path)
		return _read_star_map_from_handle(
			h5, dataset, k_axis=k_axis, path=h5_path)


def _check_kpoints_from_handle(h5, name, kpoints_crys, *, rows=None,
                               print_fn=print, tol=1e-6):
	"""Check ``KPOINTS_FULL_DATASET`` on an already-open HDF5 file handle."""
	from file_io.kin_ion import KPOINTS_FULL_DATASET
	from file_io.onebody import open_onebody_group
	grp = h5
	if KPOINTS_FULL_DATASET not in grp:
		cand, pfx = open_onebody_group(h5, "kin_ion")
		if pfx and KPOINTS_FULL_DATASET in cand:
			grp = cand
	if KPOINTS_FULL_DATASET not in grp:
		print_fn(f"  NOTE: {name} carries no {KPOINTS_FULL_DATASET} (written "
		         f"before 2026-11-16); its k order is not checked.")
		return False
	full = np.asarray(grp[KPOINTS_FULL_DATASET][()], dtype=np.float64)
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


def _zeta_parent_tables(restart_file, nq, kgrid, *, mesh=None):
    """Stored ζ parent labels and authenticated ``QirrTables`` from paired V.

    The copied WFN header names stored k rows, which need not be the q-IBZ
    parents the ζ writer selected. Reading their prefix is not a q map.
    """
    def _read():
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
        return np.array(q, copy=True), _pack_qirr_tables(tables)

    q, packed = rank0_read_payload(
        restart_file,
        stage="restart.zeta_parent_tables",
        read=_read,
        mesh=mesh,
    )
    return q, _unpack_qirr_tables(packed)


def _zeta_parent_qpoints(restart_file, nq, kgrid):
    """Stored ζ parent labels from its paired interaction's authenticated tables."""
    q, _ = _zeta_parent_tables(restart_file, nq, kgrid)
    return q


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
    # The deck's centroid rows (the table the parent reader authenticated)
    # lie on their own lattice; the ζ header must record the same one, and
    # the centroid positions are rows / lattice.
    from file_io.centroids import rows_to_frac
    from file_io.commit_state import agreed_path_exists
    from file_io.isdf_header import table_lattice
    from file_io.mf_header import read_mf_header
    zeta_lattice = None
    box = None
    if agreed_path_exists(zeta_file, is_file=True, mesh=mesh):
        box = tuple(int(v) for v in read_mf_header(zeta_file).fft_grid)
        if input_file is not None:
            from gw.gw_config import LorraxConfig
            zeta_lattice = table_lattice(
                LorraxConfig.from_input_file(input_file).paths.centroids_file, box)
        else:
            from zeta_loader import probe_zeta_file
            zeta_lattice = probe_zeta_file(zeta_file).centroid_lattice
    zl = open_zeta(zeta_file, mesh=mesh, centroid_lattice=zeta_lattice)
    try:
        if box is None:
            box = tuple(int(v) for v in np.asarray(zl.fft_grid).astype(int))
        lattice = zeta_lattice or box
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
        if agreed_path_exists(restart_file, is_file=True, mesh=mesh):
            from file_io.wfn_basis import centroid_table_md5 as _cent_md5
            def _read_vq_restart_stamps():
                with open_h5_settled(restart_file, "r") as _rf:
                    _cm = _decode_attr_str(_rf.attrs.get("centroids_charge_md5"))
                    _rfp = None
                    from file_io.qp_wfn import QP_STATE_SOURCE_DATASET as _QP_DS
                    if _QP_DS in _rf:
                        try:
                            _raw = _rf[_QP_DS][()]
                            _b = _raw if isinstance(_raw, bytes) else np.asarray(_raw).tobytes()
                            _obj = json.loads(_b.decode("utf-8", "strict").rstrip("\x00"))
                            if isinstance(_obj, dict):
                                _rfp = _obj.get("wfn_fingerprint")
                        except Exception:
                            _rfp = None
                    return _cm, _rfp
            _stamped_c_md5, _r_fp = rank0_read_payload(
                restart_file, stage="restart.read_vq_payload.stamps",
                read=_read_vq_restart_stamps, mesh=mesh,
            )
            if _stamped_c_md5:
                _zeta_c_md5 = _cent_md5(rmu_idx, lattice, box)
                if str(_zeta_c_md5) != str(_stamped_c_md5):
                    raise ValueError(
                        f"GATE vq_zeta_centroids_mismatch: {zeta_file} centroid table md5="
                        f"{_zeta_c_md5!r} disagrees with {restart_file} centroids_charge_md5="
                        f"{_stamped_c_md5!r}; regenerate matching zeta_q.h5 and restart bundle."
                    )
            _z_prov_raw = getattr(zl, "fit_provenance", None)
            _z_fp = None
            if _z_prov_raw:
                try:
                    _z_prov = json.loads(str(_z_prov_raw))
                    if isinstance(_z_prov, dict):
                        _z_fp = _z_prov.get("wfn_fingerprint")
                except Exception:
                    _z_fp = None
            if _r_fp and _z_fp and str(_r_fp) != str(_z_fp):
                raise ValueError(
                    f"GATE vq_zeta_wfn_mismatch: {zeta_file} wfn_fingerprint={_z_fp!r} "
                    f"disagrees with {restart_file} wfn_fingerprint={_r_fp!r}; "
                    "regenerate matching zeta_q.h5 and restart bundle."
                )
        rmu_idx = np.pad(rmu_idx, ((0, int(zx["psi"].shape[-1]) - rmu_idx.shape[0]), (0, 0)))
        zx["zeta_cutoff"] = float(zl.zeta_cutoff_ry)
        ifmax = np.asarray(zl.ifmax)
        zx["nk"], zx["nb"], zx["ns"], zx["n_mu"] = zx["psi"].shape
        zx["nq"] = zx["ZG"].shape[0]
        zx["ngkmax"] = zx["ZG"].shape[2]
        zx["nx"], zx["ny"], zx["nz"] = [int(x) for x in fg]
        zx["n_rtot"] = zx["nx"] * zx["ny"] * zx["nz"]
        _sym_mats = getattr(zl, "sym_matrices", None)
        if _sym_mats is not None:
            zx["sym_matrices"] = np.asarray(_sym_mats, dtype=np.int64)
        _ntran = getattr(zl, "ntran", None)
        if _ntran is not None:
            zx["ntran"] = int(_ntran)
        zx["qirr_tables"] = None
        zx["q_storage"] = "ibz" if zx["nq"] != zx["nk"] else "full_bz"
        if require_full_bz_zeta and zx["nq"] != zx["nk"]:
            raise ValueError(
                f"vq_interp needs FULL-BZ zeta storage: zeta_q.h5 has nq={zx['nq']} "
                f"but the k-grid has nk={zx['nk']} (IBZ cascade active).  "
                f"Regenerate the fit with full-BZ zeta, or wait for the IBZ-zeta "
                f"unfold (deferred; must route through the one SymMaps sym-action).")
        if not require_full_bz_zeta and zx["nq"] != zx["nk"]:
            qraw, _qirr_tables = _zeta_parent_tables(restart_file, zx["nq"], zx["kgrid"], mesh=mesh)
            zx["qirr_tables"] = _qirr_tables
            log_fn(
                f"  [vq_interp] IBZ ζ accepted: nq={zx['nq']}, full-BZ nk={zx['nk']} "
                f"(authenticated paired V q-star tables; n_sym_spatial="
                f"{int(_qirr_tables.n_sym_spatial)}).")
        elif zx["nq"] == zx["nk"] and agreed_path_exists(restart_file, is_file=True, mesh=mesh):
            # Even when zeta_q.h5 stores all full-BZ q, attach paired V q-star
            # metadata once via rank0_read_payload (avoiding P-way serial HDF5 opens).
            def _read_vq_qirr_meta():
                from symmetry_maps import dataset_q_storage, read_tables
                with open_h5_settled(restart_file, "r") as _rf:
                    if "V_qmunu" not in _rf or dataset_q_storage(_rf["V_qmunu"]) != "ibz":
                        return None
                    try:
                        _vtbl = read_tables(_rf, "V_qmunu")
                    except (KeyError, ValueError):
                        return None
                    if (int(_vtbl.n_q_full) == int(zx["nk"])
                            and int(_vtbl.n_q_irr) < int(zx["nk"])):
                        return _pack_qirr_tables(_vtbl)
                return None

            _packed_vtbl = rank0_read_payload(
                restart_file, stage="restart.read_vq_payload.qirr_tables",
                read=_read_vq_qirr_meta, mesh=mesh,
            )
            if _packed_vtbl is not None:
                zx["qirr_tables"] = _unpack_qirr_tables(_packed_vtbl)
        # ── q LABELS FOR A FULL-BZ ζ WRITTEN FROM A SYMMETRY-REDUCED WFN ──────
        if qraw.shape[0] < zx["nq"]:
            _kg = np.asarray(zx["kgrid"], dtype=np.float64)
            _idx = np.stack(np.meshgrid(np.arange(_kg[0]), np.arange(_kg[1]),
                                        np.arange(_kg[2]), indexing="ij"),
                            axis=-1).reshape(-1, 3).astype(np.float64)
            _wrapped = np.where(_idx > _kg[None, :] / 2.0, _idx - _kg[None, :], _idx)
            qfull = _wrapped / _kg[None, :]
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
        zx["rmu_frac"] = rows_to_frac(rmu_idx, lattice)   # centroid frac coords s_μ
        zx["nv"] = int(ifmax.ravel()[0])
        assert np.all(ifmax == zx["nv"]), "ifmax not uniform over k"
        _fix_sphere_wrap(zx)
        if zx["nq"] != zx["nk"]:
            _kg_i = tuple(int(v) for v in zx["kgrid"])
            _kg_f = np.asarray(_kg_i, dtype=np.float64)
            _idx_f = np.stack(
                np.unravel_index(np.arange(int(zx["nk"])), _kg_i), axis=-1
            ).astype(np.float64)
            _qfull = np.where(_idx_f > _kg_f[None, :] / 2.0,
                              _idx_f - _kg_f[None, :], _idx_f) / _kg_f[None, :]
            # Keep the exact sphere-wrapped parent sign on identity representatives.
            if zx.get("qirr_tables") is not None:
                _irr = np.asarray(zx["qirr_tables"].irr_idx_q, dtype=np.int64)
                _sym = np.asarray(zx["qirr_tables"].sym_idx_q, dtype=np.int64)
                for _p in range(int(zx["nq"])):
                    _hits = np.flatnonzero((_irr == _p) & (_sym == 0))
                    if _hits.size == 1:
                        _qfull[int(_hits[0])] = zx["qfr"][_p]
            zx["qfr_full"] = _qfull
        else:
            zx["qfr_full"] = zx["qfr"]
        from file_io import read_coulomb_policy_from_h5
        zx["policy"] = rank0_read_payload(
            restart_file, stage="restart.read_vq_payload.coulomb_policy",
            read=lambda: read_coulomb_policy_from_h5(restart_file), mesh=mesh,
        )
        if require_slab:
            assert_slab_scope(zx["bvec"], qfr=zx["qfr"], policy=zx["policy"],
                              source=restart_file)
        return zx
    except BaseException:
        try:
            zl.close()
        except BaseException:
            pass
        raise


def check_dipole_provenance(
    path, *, wfn, nval, ncond, nband,
    bispinor=None, skip_vnl=None, vnl_mode=None,
    wfn_fingerprint_binding=None,
    print_fn=print,
    hubbard=None,
    mesh=None,
    meta_out: dict | None = None,
) -> bool:
    """Does ``path`` match the WFN, window, and requested operator convention?

    Returns True only when a stamp exists AND agrees.  Disagreement goes
    through ``common.sanity.warn`` (the same channel
    ``gw.head_correction`` uses for its coverage check) so a strict run
    turns it into a refusal and a permissive one still prints loudly.
    A MISSING stamp is reported as such and returns False — an
    unstamped file predates this guard and cannot be vouched for.

    When distributed, reads HDF5 metadata ONCE on rank 0 via
    :func:`rank0_read_payload` and broadcasts to all ranks.  If ``meta_out``
    is provided, stores ``dipole_shape``, ``stored_band_rows`` and
    ``stored_bands`` so callers avoid a second metadata open.
    """
    from psp.get_dipole_mtxels import (
        WFN_FINGERPRINT_SCHEME,
        _DIPOLE_Q0_OPERATOR_SCHEME,
        _PROV_ATTRS,
        _prov_show,
        wfn_fingerprint,
    )
    from .dipole import (
        DIPOLE_DATASET,
        prov_ne as _prov_ne,
        read_dipole_k_storage,
        read_dipole_star_tables,
        require_dipole_format,
    )
    from .onebody import open_onebody_group
    from common import sanity
    from common.parallel_transport import fingerprint_from_binding

    def _read_dipole_prov():
        try:
            with open_h5_settled(str(path), "r", settle_s=GUARD_SETTLE_S) as h5:
                grp, _ = open_onebody_group(h5, "dipole")
                require_dipole_format(grp.attrs, dipole_path=path)
                attrs_l = {k: grp.attrs[k] for k in _PROV_ATTRS if k in grp.attrs}
                ncond_mis = (
                    "prov_ncond" not in attrs_l
                    or _prov_ne(attrs_l["prov_ncond"], int(ncond)))
                q0_ok, q0_detail = (False, "prov_ncond is absent")
                if ncond_mis and "prov_ncond" in attrs_l:
                    q0_ok, q0_detail = _q0_ncond_coverage(
                        grp, wfn=wfn, ncond=ncond, nband=nband)
                dip_sh = (tuple(int(s) for s in grp[DIPOLE_DATASET].shape)
                          if DIPOLE_DATASET in grp else None)
                k_storage_l = read_dipole_k_storage(grp)
                star_l = read_dipole_star_tables(grp, dipole_path=path)
                nk_logical_l = (
                    int(star_l.nk_full) if star_l is not None
                    else (int(dip_sh[1]) if dip_sh and len(dip_sh) == 4 else None)
                )
                return (
                    "ok", attrs_l, bool(ncond_mis), bool(q0_ok),
                    str(q0_detail), dip_sh, k_storage_l, nk_logical_l,
                )
        except OSError as exc:
            return ("oserror", type(exc).__name__, str(exc))

    payload = rank0_read_payload(
        str(path), stage="restart.check_dipole_provenance",
        read=_read_dipole_prov, mesh=mesh)
    if payload[0] == "oserror":
        print_fn(f"  [dipole provenance] cannot open {path} "
                 f"({payload[1]}: {payload[2]})")
        return False
    (
        _, attrs, ncond_mismatch, q0_ncond_ok, q0_ncond_detail,
        dipole_shape, k_storage, nk_logical,
    ) = payload
    if meta_out is not None and dipole_shape is not None and len(dipole_shape) == 4:
        meta_out["dipole_shape"] = dipole_shape
        meta_out["stored_band_rows"] = int(dipole_shape[2])
        meta_out["stored_bands"] = int(dipole_shape[3])
        meta_out["k_storage"] = str(k_storage)
        meta_out["nrk"] = int(dipole_shape[1])
        if nk_logical is not None:
            meta_out["nk"] = int(nk_logical)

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
    from .onebody import open_onebody_group
    from psp.get_dipole_mtxels import (
        _resolve_dipole_nb_written,
    )
    h5, _ = open_onebody_group(h5, "dipole")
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

    from .dipole import (
        DIPOLE_BAND_ROWS_ATTR,
        energy_extent,
        read_dipole_star_tables,
    )
    velocity = None
    if "dipole_cart" not in h5:
        problems.append("dipole_cart is absent")
    else:
        velocity = tuple(int(v) for v in h5["dipole_cart"].shape)
        if (len(velocity) != 4 or velocity[0] != 3
                or velocity[-1] != expected
                or not (1 <= velocity[-2] <= expected)):
            problems.append(
                f"dipole_cart shape={velocity}, expected (3, nk, nb_rows, {expected}) "
                f"with 1 <= nb_rows <= {expected}")
        elif velocity[-2] < expected:
            min_rows = max(int(getattr(wfn, "nelec", 0)), 1)
            if velocity[-2] < min_rows:
                problems.append(
                    f"dipole_cart rectangular rows={velocity[-2]} < occupied bands {min_rows}")
            if DIPOLE_BAND_ROWS_ATTR in h5.attrs:
                attr_rows = int(np.asarray(h5.attrs[DIPOLE_BAND_ROWS_ATTR]).reshape(-1)[0])
                if attr_rows != velocity[-2]:
                    problems.append(
                        f"{DIPOLE_BAND_ROWS_ATTR}={attr_rows} != dipole_cart rows={velocity[-2]}")
        try:
            read_dipole_star_tables(h5, dipole_path=getattr(h5, "filename", "dipole.h5"))
        except ValueError as exc:
            problems.append(str(exc))
    energies = energy_extent(h5)
    if energies is None:
        problems.append("band_energies (or a legacy deltaE) is absent")
    elif len(energies) != 2 or energies[-1] != expected:
        problems.append(
            f"band energy extent (nk, nb)={energies}, expected nb={expected}")
    elif velocity is not None and len(velocity) >= 2 and velocity[1] != energies[0]:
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
			if not stripped or stripped.startswith("#"):
				continue
			parts = header.split()
			if len(parts) < 4:
				break
			kpts.append([float(parts[0]), float(parts[1]), float(parts[2])])
			n_bands = int(parts[3])

			e_dft_k, e_qp_k = [], []
			expected_band: int | None = None
			for row_i in range(n_bands):
				row = f.readline()
				if not row or len(row.rstrip("\r\n")) < 46:
					raise ValueError(
						f"GATE eqp_row_truncated: {os.path.basename(eqp_file)} ended or "
						f"truncated at k-block {len(kpts)}, row {row_i + 1}/{n_bands}: {row!r}"
					)
				# (2i8, 2f15.9): ispin, iband (1-based ABSOLUTE), E_DFT, E_QP,
				# read by COLUMN as BerkeleyGW does.  A value such as
				# -1031.650469281 fills its 15 columns and fuses with the
				# field before it; text past column 46 (the root file's Z*,
				# Gamma*, status) is not a BGW field.
				ispin = int(row[0:8])
				iband = int(row[8:16])
				if ispin != 1:
					raise ValueError(
						f"GATE eqp_ispin_unsupported: {os.path.basename(eqp_file)} has "
						f"ispin={ispin} at k-block {len(kpts)}, band {iband}; "
						"read_bgw_eqp supports single-spin (ispin=1) tables only"
					)
				if first_band is None:
					first_band = iband
				if expected_band is None:
					if iband != first_band:
						raise ValueError(
							f"GATE eqp_band_offset_mismatch: {os.path.basename(eqp_file)} "
							f"k-block {len(kpts)} starts at band {iband}, expected {first_band}"
						)
					expected_band = iband
				elif iband != expected_band:
					raise ValueError(
						f"GATE eqp_bands_noncontiguous: {os.path.basename(eqp_file)} "
						f"k-block {len(kpts)} has band {iband}, expected contiguous band "
						f"{expected_band}"
					)
				expected_band += 1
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
EQP_DFT_MATCH_TOL_EV = 1.0e-3 * RYD_TO_EV


def _read_eqp_wfn_fingerprint_comment(eqp_file: str) -> str | None:
    """Return optional ``# lorrax_wfn_fingerprint=<fp>`` header stamp from an eqp text file."""
    if not eqp_file or not os.path.isfile(eqp_file):
        return None
    with open(eqp_file, encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            if idx > 32:
                break
            s = line.strip()
            if s.startswith("#") and "lorrax_wfn_fingerprint=" in s:
                _, _, rhs = s.partition("lorrax_wfn_fingerprint=")
                fp = rhs.strip().split()[0] if rhs.strip() else ""
                return fp or None
    return None


def _eqp_on_full_bz(
    sym,
    eqp_file: str,
    e_dft_full_ev: np.ndarray | None,
    *,
    wfn_fingerprint: str | None = None,
    dft_match_tol_ev: float | None = None,
    band_base: int = 0,
    return_band_offset: bool = False,
):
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
    if wfn_fingerprint:
        stamped_eqp_fp = _read_eqp_wfn_fingerprint_comment(eqp_file)
        if stamped_eqp_fp and str(stamped_eqp_fp) != str(wfn_fingerprint):
            raise ValueError(
                f"GATE eqp_wfn_fingerprint_mismatch: {name} carries "
                f"lorrax_wfn_fingerprint={stamped_eqp_fp!r} but this run's WFN has "
                f"{str(wfn_fingerprint)!r}; regenerate eqp from this WFN.")
    kpts_file, _e_dft_file, e_qp_file, band_offset = read_bgw_eqp(eqp_file)
    nk_file = int(e_qp_file.shape[0])
    k_full = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    nk_tot = int(k_full.shape[0])
    caller_supplied_e_dft = e_dft_full_ev is not None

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
        e_dft_from_file_full = np.asarray(_e_dft_file, dtype=np.float64)[own]
        if e_dft_full_ev is None:
            e_dft_full_ev = e_dft_from_file_full
    elif nk_file == int(sym.nk_red):
        # FILE WEDGE: the service's unfold.
        e_qp_full = np.asarray(unfold_file_wedge_to_full_bz(sym, e_qp_file))
        e_dft_from_file_full = np.asarray(
            unfold_file_wedge_to_full_bz(sym, _e_dft_file), dtype=np.float64)
        if e_dft_full_ev is None:
            e_dft_full_ev = e_dft_from_file_full
    else:
        raise ValueError(
            f"{name} holds {nk_file} k-blocks, but this deck's file wedge has "
            f"{int(sym.nk_red)} and its full BZ {nk_tot}.  The reader takes "
            f"either the wedge LORRAX's GW writes or exactly one block for "
            f"every full-BZ k.")

    # Align file bands [band_offset, band_offset + nb_file) against caller's
    # e_dft_full_ev [band_base, band_base + nb_run) (e.g. BGW eqp1.dat starting
    # at band_index_min = 13 -> band_offset = 12 against full WFN band_base = 0).
    rel_offset = (int(band_offset) - int(band_base)) if caller_supplied_e_dft else 0
    file_lo = max(0, -rel_offset)
    run_lo = max(0, rel_offset)

    # ---- GATE eqp_dft_energy_match: verify E_DFT column against deck WFN ----
    if caller_supplied_e_dft:
        n_cmp = max(
            0,
            min(
                int(e_dft_from_file_full.shape[1]) - file_lo,
                int(np.shape(e_dft_full_ev)[1]) - run_lo,
            ),
        )
        if n_cmp > 0:
            tol_dft_ev = (
                EQP_DFT_MATCH_TOL_EV if dft_match_tol_ev is None else float(dft_match_tol_ev)
            )
            e_file_cmp = e_dft_from_file_full[:, file_lo : file_lo + n_cmp]
            e_run_cmp = np.asarray(e_dft_full_ev, dtype=np.float64)[:, run_lo : run_lo + n_cmp]
            valid = ~np.isnan(e_file_cmp) & ~np.isnan(e_run_cmp)
            if np.any(valid):
                diffs = np.where(valid, np.abs(e_file_cmp - e_run_cmp), 0.0)
                flat_idx = int(np.argmax(diffs))
                k_bad, b_bad = np.unravel_index(flat_idx, diffs.shape)
                max_diff = float(diffs[k_bad, b_bad])
                if max_diff > tol_dft_ev:
                    raise ValueError(
                        f"GATE eqp_dft_energy_match: {eqp_file}: E_DFT column "
                        f"disagrees with the running WFN's eigenvalues by "
                        f"{max_diff:.6f} eV (> tolerance {tol_dft_ev:.6f} eV) at "
                        f"full-BZ k {int(k_bad)} {k_full[int(k_bad)].tolist()}, "
                        f"band {band_offset + file_lo + int(b_bad) + 1}: "
                        f"eqp E_DFT={float(e_file_cmp[k_bad, b_bad]):+.6f} eV vs "
                        f"WFN E_DFT={float(e_run_cmp[k_bad, b_bad]):+.6f} eV.  "
                        f"This eqp file was generated from a different WFN / XC / "
                        f"pseudopotential; regenerate eqp from this WFN.")

    # ---- the applied shifts must be star-symmetric ---------------------
    n = max(
        0,
        min(
            int(e_qp_full.shape[1]) - file_lo,
            int(np.shape(e_dft_full_ev)[1]) - run_lo,
        ),
    )
    if n:
        qp = e_qp_full[:, file_lo : file_lo + n]
        dft_all = np.asarray(e_dft_full_ev, dtype=np.float64)[:, run_lo:]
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
    if return_band_offset:
        return e_qp_full, int(band_offset)
    return e_qp_full


def apply_eqp_corrections(
    enk_full: np.ndarray,
    eqp_file: str,
    input_file: str,
    ry_to_ev: float = 13.6056980659,
    *,
    state_artifact_path: str | None = None,
    mesh=None,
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
    with WfnLoader(_parse_wfn_path(input_file), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        if sym.nk_tot != nk_full:
            raise ValueError(
                f"apply_eqp_corrections: enk_full has {nk_full} k-points but the "
                f"deck's symmetry maps describe {sym.nk_tot} — the eigenvalues "
                f"and the WFN in {os.path.basename(input_file)} are not the same "
                f"k-grid.")

        try:
            from common.parallel_transport import wfn_fingerprint as _wfn_fp
            _eqp_wfn_fp = _wfn_fp(wfn)
        except Exception:
            _eqp_wfn_fp = None
    band_base = 0
    if state_artifact_path and os.path.isfile(state_artifact_path):
        try:
            band_base = int(read_metadata(state_artifact_path).get("b_id_0", 0) or 0)
        except Exception:
            band_base = 0
    e_qp_full_ev, band_offset = _eqp_on_full_bz(
        sym, eqp_file, enk_full * ry_to_ev,
        wfn_fingerprint=_eqp_wfn_fp, band_base=band_base, return_band_offset=True,
    )

    # Align file bands [band_offset, band_offset + nb_file) against enk_full
    # [band_base, band_base + nb_full): supports both LORRAX eqp1.dat (band 1)
    # and BerkeleyGW eqp1.dat with band_index_min > 1 (e.g. excluding semicore).
    enk_qp = enk_full.copy()
    rel_offset = int(band_offset) - int(band_base)
    file_lo = max(0, -rel_offset)
    run_lo = max(0, rel_offset)
    n_take = max(0, min(int(e_qp_full_ev.shape[1]) - file_lo, nb_full - run_lo))
    if n_take > 0:
        block = np.asarray(e_qp_full_ev)[:, file_lo : file_lo + n_take]
        have = ~np.isnan(block)
        # A band absent from the eqp file keeps its mean-field value; a band
        # present replaces it.  Ry in, Ry out.
        enk_qp[:, run_lo : run_lo + n_take] = np.where(
            have, block / ry_to_ev, enk_qp[:, run_lo : run_lo + n_take]
        )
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
    from file_io.onebody import open_onebody_group

    b0, b1 = int(band_start), int(band_stop)
    if b1 <= b0 or b0 < 0:
        raise ValueError(f"Invalid band slice [{b0}, {b1})")
    nb = b1 - b0
    step = max(1, min(int(tile), nb))
    with open_h5_settled(h5_path, "r") as h5:
        assert_committed(h5, path=h5_path)
        if dataset == "kin_ion":
            grp, grp_prefix = open_onebody_group(h5, "kin_ion")
            ds_path = f"{grp_prefix}/kin_ion" if grp_prefix else "kin_ion"
            ds = grp["kin_ion"]
        else:
            ds_path = dataset
            ds = h5[dataset]
        star = _read_star_map_from_handle(h5, ds_path, path=h5_path)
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


#: ``_read_isdf_group``'s ``centroid_lattice`` for :func:`read_recorded_isdf_header`.
_RECORDED_LATTICE = object()


def _read_isdf_group(f: h5py.File, centroid_lattice=None) -> IsdfHeader:
    from file_io.isdf_header import IsdfHeader, _GROUP, refuse_isdf_lattice
    g = f[_GROUP]
    # The lattice the centroid rows index, when it is not the FFT box
    # (file_io.isdf_header.write_centroid_coordinates).  Checked on every
    # read against the lattice the caller reads rows on.
    recorded = g['centroids'].attrs.get('centroid_lattice')
    if recorded is not None:
        recorded = tuple(int(v) for v in np.asarray(recorded).reshape(3))
    if centroid_lattice is not _RECORDED_LATTICE:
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


def read_recorded_isdf_header(path: str | Path) -> IsdfHeader:
    """The ``isdf_header`` of ``path`` on the lattice the file itself records.

    For a reader that does not turn the rows into positions: a transport
    that carries them unchanged onto another file (the downfold's child ζ and
    centroid table) and authenticates them against a bundle's
    ``centroids_charge_md5``, which digests the lattice with the rows, or a
    read of scalar metadata (the ζ fit stamp).  ``header.centroid_lattice``
    is that lattice (``None``: FFT-box cells).  A reader that turns rows into
    positions uses :func:`read_isdf_header` with its own lattice instead.
    """
    with open_h5_settled(str(path), 'r') as f:
        return _read_isdf_group(f, _RECORDED_LATTICE)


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
    if diagrams in ("w_bse", "w_rpa_resolvent") and mode not in ("cd", "tangential"):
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
