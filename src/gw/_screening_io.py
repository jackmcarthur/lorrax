"""1-q host/disk screening I/O, SlabIO/SlabPrefetcher pooling, and operator staging helpers.

Extracted from :mod:`gw.screening` (strangler consolidation) to collapse duplicated
1-q ``SlabIO``/``SlabPrefetcher``/pack/unfold readers and ``ExitStack`` setup into one
canonical owner.  Every public and tested symbol is re-exported from :mod:`gw.screening`.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import time
import types
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from common import collectives, q_store
from common.log import get_logger
import common.timing as timing
from ._screening_plan import ScreeningHostStagingPlan, _scr_hook

log = get_logger(__name__)

_POSIX_DIRECT_W0_MIN_FACE_BYTES = 4 * 1024 * 1024
_POSIX_PREFETCH_MIN_FACE_BYTES = 4 * 1024 * 1024


def _delete_if_live(*arrs) -> None:
    """Safely delete live ``jax.Array`` buffers without aliasing hazards."""
    for arr in arrs:
        if isinstance(arr, jax.Array) and not arr.is_deleted():
            arr.delete()


def _release_spills(*objs) -> None:
    """Idempotently release any non-None host/disk spills."""
    for obj in objs:
        if obj is not None:
            collectives.release_host_spill(obj)


def _pack_1q_operator(basis, arr):
    """Pack one canonical 1-q face slice via ``basis``, deleting ``arr`` if distinct."""
    if basis is None:
        return arr
    packed = basis.pack_operator(arr, spec=P(None, "x", "y"), consume=True)
    if packed is not arr and isinstance(arr, jax.Array) and not arr.is_deleted():
        arr.delete()
    return packed


def release_screening_spills(W_by_role, *, keep_static: bool = False) -> None:
    """Idempotently release host/disk spills and owned ``DiskPoleStore`` inside ``W_by_role``."""
    if not isinstance(W_by_role, dict):
        return
    ppm = W_by_role.get("ppm_prefitted")
    if ppm is not None:
        store = getattr(ppm, "disk_pole_store", None)
        if store is not None and hasattr(store, "release"):
            store.release()
        for attr in ("Omega_q", "B_q", "valid_mask_q", "B_odd_q"):
            q_store.release_non_resident(getattr(ppm, attr, None))
    for role in (("probe",) if keep_static else ("static", "probe")):
        if role in W_by_role:
            q_store.release_non_resident(getattr(W_by_role[role], "values", W_by_role[role]))
    gamma_rows = W_by_role.get("_gamma_rows")
    if isinstance(gamma_rows, dict):
        for g_val in gamma_rows.values():
            q_store.release_non_resident(g_val)
        gamma_rows.clear()
    band_tail = W_by_role.get("_band_tail")
    if band_tail is not None:
        if hasattr(band_tail, "release_all"):
            band_tail.release_all()
        elif hasattr(band_tail, "release_work"):
            band_tail.release_work()
    W_by_role.pop("_folded_head_terms", None)


def _unfold_1q_packed_row(op_meta, row_1q, q_full: int, parent_idx: int, *, mesh_xy):
    """Unfold one packed parent 1-q operator slice onto full-BZ row ``q_full``."""
    sym_i = int(op_meta.sym_idx[int(q_full)])
    if (sym_i == 0
            and np.array_equal(np.asarray(op_meta.sym_perm)[0], np.arange(int(row_1q.shape[-1])))
            and not np.any(np.asarray(op_meta.L_table)[0])):
        return row_1q
    from symmetry_maps import unfold_isdf_operator

    out = unfold_isdf_operator(
        row_1q,
        irr_idx=np.asarray([0], dtype=np.int32),
        sym_idx=np.asarray([sym_i], dtype=np.int32),
        sym_perm=op_meta.sym_perm,
        L_table=op_meta.L_table,
        q_irr_frac=np.asarray(op_meta.q_irr_frac, dtype=np.float64)[int(parent_idx):int(parent_idx) + 1],
        mesh_xy=mesh_xy,
        n_sym_spatial=int(op_meta.n_sym_spatial),
        trs_rule=op_meta.trs_rule,
    )
    if out is not row_1q and isinstance(row_1q, jax.Array) and not row_1q.is_deleted():
        row_1q.delete()
    return out


def _slice_or_unfold_q_host(op_host, q: int, *, on_wedge: bool, mesh_xy):
    """Stage row ``q`` from a host/disk-staged ``QirrOperator`` (1-q direct slice or 1-q unfold)."""
    from .v_source import VSource

    v_src = VSource.of(op_host.values, mesh_xy=mesh_xy)
    q_i = int(q)
    if on_wedge or op_host.is_whole_zone():
        return v_src.read_1q(q_i, mesh_xy)
    parent = int(op_host.irr_idx[q_i])
    return _unfold_1q_packed_row(op_host, v_src.read_1q(parent, mesh_xy), q_i, parent, mesh_xy=mesh_xy)


@jax.jit
def _q_conj_pair_stats_1q(w_q, w_mq):
    """Fused 1-q ``[max|W_q - conj(W_{-q})|, max|W_q|]`` in one XLA module."""
    return jnp.stack([
        jnp.max(jnp.abs(w_q - jnp.conj(w_mq))).astype(jnp.float64),
        jnp.max(jnp.abs(w_q)).astype(jnp.float64),
    ])


def _q_conjugate_pair_stats_host_staged(
    W_host, W_template, kgrid, mesh_xy, *, q_indices=None, fetch_row_fn=None
) -> tuple[float, float]:
    """1-q host-staged (or disk-backed) ``(max|W_q - conj(W_{-q})|, max|W_q|)`` peaking at ``<= 2 * M`` GPU."""
    from symmetry_maps import q_negation_index, unfold_isdf_operator

    nq = int(W_host.shape[0])
    if nq == 0:
        return 0.0, 0.0
    qs = list(range(nq)) if q_indices is None else [int(q) for q in q_indices]
    if not qs:
        return 0.0, 0.0
    fetch = (
        (lambda idx: collectives.slice_host_spill(W_host, int(idx), int(idx) + 1))
        if fetch_row_fn is None else fetch_row_fn
    )
    q_neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), dtype=np.int64)
    qn = q_neg[np.asarray(W_template.full_rows, dtype=np.int64)]
    whole = W_template.is_whole_zone()
    stats_dev = []
    for q in qs:
        w_q = fetch(q)
        if whole:
            mq = int(qn[q])
            w_mq = w_q if mq == q else fetch(mq)
            stats_dev.append(_q_conj_pair_stats_1q(w_q, w_mq))
            if w_mq is not w_q:
                _delete_if_live(w_mq)
        else:
            parent_mq = int(W_template.irr_idx[int(qn[q])])
            sym_mq = int(W_template.sym_idx[int(qn[q])])
            w_par = w_q if parent_mq == q else fetch(parent_mq)
            w_mq = unfold_isdf_operator(
                w_par,
                irr_idx=np.asarray([0], dtype=np.int32),
                sym_idx=np.asarray([sym_mq], dtype=np.int32),
                sym_perm=W_template.sym_perm,
                L_table=W_template.L_table,
                q_irr_frac=np.asarray(W_template.q_irr_frac, dtype=np.float64)[parent_mq:parent_mq + 1],
                mesh_xy=mesh_xy,
                n_sym_spatial=int(W_template.n_sym_spatial),
                trs_rule=W_template.trs_rule,
            )
            stats_dev.append(_q_conj_pair_stats_1q(w_q, w_mq))
            _delete_if_live(w_mq)
            if w_mq is not w_par and w_par is not w_q:
                _delete_if_live(w_par)
        _delete_if_live(w_q)
    dev, scale = 0.0, 0.0
    for st in jax.device_get(stats_dev):
        st_arr = np.asarray(st, dtype=np.float64)
        dev = float(np.maximum(dev, float(st_arr[0])))
        scale = float(np.maximum(scale, float(st_arr[1])))
    return dev, scale


@jax.jit
def _probe_antihermitian_1q_stats(W_q_slice):
    """Per-q ``(max|(W - W^H)z|, max|Wz|)`` matching ``ppm_sigma._probe_antihermitian_residual``."""
    n = W_q_slice.shape[-1]
    phase = jnp.mod(jnp.arange(n, dtype=jnp.float64) * 0.6180339887498949, 1.0)
    z = jnp.exp(2j * jnp.pi * phase).astype(W_q_slice.dtype)
    w_z = jnp.einsum("qij,j->qi", W_q_slice, z)
    wh_z = jnp.conj(jnp.einsum("j,qji->qi", jnp.conj(z), W_q_slice))
    return jnp.max(jnp.abs(w_z - wh_z)), jnp.max(jnp.abs(w_z))


def _merge_covariance_reports(reports: list[dict]) -> dict | None:
    """Merge per-q ``policy.measure_covariance`` dicts into one parent-level summary."""
    valid = [r for r in reports if r is not None]
    if not valid:
        return None
    max_abs = scale = 0.0
    worst_rel = float("nan")
    worst_parent = worst_sym = n_sampled = n_avail = n_parents = 0
    for q_idx, r in enumerate(reports):
        if r is None:
            continue
        n_sampled += int(r.get("n_ops_sampled", 0))
        n_avail += int(r.get("n_ops_available", 0))
        n_parents += int(r.get("n_parents", 0))
        scale = max(scale, float(r.get("scale", 0.0)))
        r_rel = float(r.get("max_rel", float("nan")))
        if np.isfinite(r_rel) and (not np.isfinite(worst_rel) or r_rel > worst_rel):
            worst_rel = r_rel
            max_abs = float(r.get("max_abs", 0.0))
            worst_parent = q_idx
            worst_sym = int(r.get("worst_sym", 0))
    return dict(
        max_rel=worst_rel, max_abs=max_abs, scale=scale,
        worst_parent=worst_parent, worst_sym=worst_sym,
        n_ops_sampled=n_sampled, n_ops_available=n_avail, n_parents=n_parents,
    )


def _disk_v_restart_allowed(config, tensors_filename: str | None) -> bool:
    """Return True only when ``tensors_filename`` holds this run's authenticated ``V_qmunu``."""
    if bool(getattr(config, "restart", False)):
        return True
    if tensors_filename is None:
        return bool(getattr(config, "write_restart_tensors", True))
    from .gw_output import restart_tensor_writes_enabled
    return bool(restart_tensor_writes_enabled(config, tensors_filename))


@dataclass(frozen=True)
class _DiskVSpec:
    """Validated descriptor for 1-q streaming reads of ``V_qmunu`` / ``V_qmunu_scr``."""

    path: str
    mu_logical: int
    n_can: int
    dtype: np.dtype
    basis: object | None
    parent_disk_rows: np.ndarray
    full_bz_on_disk: bool
    dataset_name: str = "V_qmunu"


def _probe_disk_v(
    tensors_filename: str | None,
    V_op_in,
    meta,
    mesh_xy,
    *,
    dataset_name: str = "V_qmunu",
) -> _DiskVSpec | None:
    """Validate that ``tensors_filename`` holds a readable ``dataset_name`` matching ``V_op_in``."""
    if not tensors_filename:
        return None
    v_vals = getattr(V_op_in, "values", None)
    if v_vals is None or not hasattr(v_vals, "shape") or len(v_vals.shape) != 3:
        return None
    path_s = os.fspath(tensors_filename)
    ds_name = str(dataset_name)
    ready_attr = "V_scr_ready" if ds_name == "V_qmunu_scr" else "V_ready"

    def _read_meta():
        if not os.path.exists(path_s):
            return None
        from file_io.restart_bundle import open_h5_settled
        from ffi import _services
        _services.ensure_on_path()
        from symmetry_maps import dataset_q_storage, read_tables
        with open_h5_settled(path_s, "r") as f:
            if ds_name not in f:
                return None
            if ds_name == "V_qmunu_scr" and not bool(f.attrs.get("V_scr_ready", False)):
                return None
            ds = f[ds_name]
            if not bool(ds.attrs.get(ready_attr, True)) or ds.ndim != 3:
                return None
            v_shape = tuple(int(s) for s in ds.shape)
            v_dtype = str(ds.dtype)
            try:
                q_storage = dataset_q_storage(ds)
            except (KeyError, ValueError, TypeError):
                return None
            irr_idx_q = q_irr_frac = None
            if q_storage == "ibz":
                try:
                    tbl = read_tables(f, ds_name)
                    irr_idx_q = np.asarray(tbl.irr_idx_q, dtype=np.int64)
                    q_irr_frac = np.asarray(tbl.q_irr_frac, dtype=np.float64)
                except (KeyError, ValueError, TypeError, OSError):
                    return None
            return {
                "shape": v_shape, "dtype": v_dtype, "q_storage": q_storage,
                "irr_idx_q": irr_idx_q, "q_irr_frac": q_irr_frac,
            }

    from file_io.commit_state import rank0_read_payload
    info = rank0_read_payload(path_s, stage="screening.disk_v_probe", read=_read_meta, mesh=mesh_xy)
    if info is None:
        return None
    nq_disk, mu_d0, mu_d1 = (int(v) for v in info["shape"])
    mu_logical = int(meta.n_rmu)
    if mu_d0 != mu_logical or mu_d1 != mu_logical or np.dtype(info["dtype"]) != np.dtype(v_vals.dtype):
        return None
    v_basis = getattr(meta, "mu_basis", None)
    if v_basis is not None and getattr(v_basis, "is_identity", False):
        v_basis = None
    v_shape_mem = tuple(int(s) for s in v_vals.shape)
    n_can = int(v_basis.n_canonical) if v_basis is not None else int(v_shape_mem[1])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if n_can < mu_logical or (n_can % px) != 0 or (n_can % py) != 0:
        return None
    nq_mem, nk_tot = int(v_shape_mem[0]), int(meta.nk_tot)
    if info["q_storage"] == "ibz":
        if (V_op_in.is_whole_zone() or nq_disk != nq_mem
                or info["irr_idx_q"] is None
                or not np.array_equal(info["irr_idx_q"], np.asarray(V_op_in.irr_idx, dtype=np.int64))
                or info["q_irr_frac"] is None
                or not np.allclose(info["q_irr_frac"], np.asarray(V_op_in.q_irr_frac, dtype=np.float64), atol=1e-12)):
            return None
        parent_disk_rows = np.arange(nq_mem, dtype=np.int64)
        full_bz_on_disk = False
    elif nq_disk == nk_tot:
        full_rows = np.asarray(V_op_in.full_rows, dtype=np.int64)
        if full_rows.shape != (nq_mem,) or bool(np.any((full_rows < 0) | (full_rows >= nq_disk))):
            return None
        parent_disk_rows = full_rows
        full_bz_on_disk = True
    elif nq_disk == nq_mem and V_op_in.is_whole_zone():
        parent_disk_rows = np.arange(nq_mem, dtype=np.int64)
        full_bz_on_disk = True
    else:
        return None
    return _DiskVSpec(
        path=path_s, mu_logical=mu_logical, n_can=n_can, dtype=np.dtype(info["dtype"]),
        basis=v_basis, parent_disk_rows=parent_disk_rows,
        full_bz_on_disk=full_bz_on_disk, dataset_name=ds_name,
    )


@dataclass(frozen=True)
class _DirectW0Spec:
    """Validated descriptor for direct 1-q GPU -> ``SlabIO``/POSIX streaming of ``W0_qmunu``."""

    path: str
    basis: object | None
    n_can: int
    overlap_dyson: bool
    use_posix_pwrite: bool = False


def _resolve_direct_w0_spec(
    direct_w0_path: str | None,
    *,
    chi0_shape: tuple[int, ...],
    use_ibz_w: bool,
    tables: dict | None,
    config,
    sym,
    centroid_indices,
    meta,
    mesh_xy,
    disk_v: _DiskVSpec | None,
    host_plan: ScreeningHostStagingPlan | None,
    host_avail_bytes: float | None = None,
    _force_posix_io: bool | None = None,
    print_fn: Callable = print,
) -> _DirectW0Spec | None:
    """Return a validated :class:`_DirectW0Spec` when direct 1-q W0 streaming applies, else ``None``."""
    from file_io.commit_state import agreed_path_exists
    from runtime.padding import padded_mu_axis
    from .gw_output import restart_tensor_writes_enabled
    from .restart_q_storage import resolve_restart_q_storage_for_run

    if not direct_w0_path or not agreed_path_exists(direct_w0_path, mesh=mesh_xy) or len(chi0_shape) != 3:
        return None
    if not restart_tensor_writes_enabled(config, direct_w0_path):
        return None
    mu_basis_raw = getattr(meta, "mu_basis", None)
    lattice = None if (centroid_indices is None or mu_basis_raw is None) else getattr(mu_basis_raw, "lattice", None)
    qirr_res = resolve_restart_q_storage_for_run(
        config, sym=sym, centroid_indices=centroid_indices,
        lattice=lattice, print_fn=print_fn, context="W0 early disk-backed flush",
    )
    if use_ibz_w and tables is not None:
        irr, sidx = np.asarray(tables["irr_idx"]), np.asarray(tables["sym_idx"])
        is_whole_zone_w = (
            int(chi0_shape[0]) == int(irr.shape[0])
            and np.array_equal(irr, np.arange(int(irr.shape[0])))
            and not np.any(sidx)
        )
    else:
        is_whole_zone_w = True
    if not (qirr_res.store_wedge or is_whole_zone_w):
        return None

    w0_basis = None if (mu_basis_raw is None or getattr(mu_basis_raw, "is_identity", False)) else mu_basis_raw
    if w0_basis is not None:
        if not all(hasattr(w0_basis, a) for a in ("unpack_operator", "n_packed", "n_canonical")):
            return None
        if int(chi0_shape[1]) != int(w0_basis.n_packed) or int(chi0_shape[2]) != int(w0_basis.n_packed):
            return None
        n_can = int(w0_basis.n_canonical)
    else:
        n_can = int(chi0_shape[1])
        if int(chi0_shape[2]) != n_can:
            return None
    if n_can != int(padded_mu_axis(int(meta.n_rmu), mesh_xy).carrier):
        return None

    ranks_i = max(1, int(mesh_xy.size))
    m_bytes = 16.0 * float(max(int(chi0_shape[1]) * int(chi0_shape[2]), n_can * n_can)) / float(ranks_i)
    m_can_bytes = 16.0 * float(n_can * n_can) / float(ranks_i)
    has_overlap_room = (
        host_plan is None
        or float(host_plan.budget_bytes) <= 0.0
        or (float(host_plan.dyson_t2_bytes) + m_bytes) <= float(host_plan.budget_bytes)
    )
    from file_io.slab_io import SlabIO

    has_host_stage_room = True if host_avail_bytes is None else (float(host_avail_bytes) >= 1.5 * m_can_bytes)
    can_posix_fs = SlabIO.direct_posix_contig_write_allowed(direct_w0_path, mesh=mesh_xy)
    can_posix_geom = (n_can % ranks_i == 0) and ((n_can // ranks_i) >= 1) and can_posix_fs
    if _force_posix_io is False:
        use_posix_pwrite = False
    elif _force_posix_io is True:
        use_posix_pwrite = bool(can_posix_geom and has_host_stage_room)
    else:
        use_posix_pwrite = bool(
            can_posix_geom and m_can_bytes > float(_POSIX_DIRECT_W0_MIN_FACE_BYTES) and has_host_stage_room
        )
    overlap_dyson = True if use_posix_pwrite else bool(disk_v is None and has_overlap_room)
    return _DirectW0Spec(
        path=os.fspath(direct_w0_path), basis=w0_basis, n_can=n_can,
        overlap_dyson=overlap_dyson, use_posix_pwrite=use_posix_pwrite,
    )


def _probe_1q_d2h_overlap_allowed(*arrays, limit_bytes: int | None = None, writer=None) -> bool:
    """Allow async D2H overlap when tensors fit the pinned burst cap or ``writer`` enforces bounded strips."""
    if bool(getattr(writer, "supports_strip_overlap", False)):
        return True
    cap = int(collectives.PINNED_BURST_FLUSH_BYTES if limit_bytes is None else limit_bytes)
    total_bytes = sum(
        int(shards[0].data.nbytes) if (shards := getattr(arr, "addressable_shards", None))
        else int(getattr(arr, "nbytes", 0))
        for arr in arrays if arr is not None
    )
    return total_bytes < cap


def _submit_probe_1q_pole_writes(
    writer,
    q: int,
    *,
    Omega_host,
    B_host,
    valid_host,
    a_odd_host,
    o_q,
    b_q,
    g_q,
    anti_q,
    ordered: bool,
) -> None:
    """Submit 1-q GN/HL-PPM pole D2H writes via ``QStore`` while capping concurrent PJRT pinned bursts."""
    omega_st, b_st, valid_st = (
        q_store.wrap_q_store(Omega_host),
        q_store.wrap_q_store(B_host),
        q_store.wrap_q_store(valid_host),
    )
    odd_st = q_store.wrap_q_store(a_odd_host) if (ordered and anti_q is not None and a_odd_host is not None) else None
    if writer is None:
        for st, arr in ((omega_st, o_q), (b_st, b_q), (valid_st, g_q)):
            st.put_device(q, arr, delete=True)
        if odd_st is not None:
            odd_st.put_device(q, anti_q, delete=True)
        return
    is_store_writer = isinstance(writer, q_store.AsyncQStoreWriter)
    strip_overlap = bool(getattr(writer, "supports_strip_overlap", False))
    allow_overlap = _probe_1q_d2h_overlap_allowed(o_q, b_q, g_q, anti_q if ordered else None, writer=writer)
    tgt = lambda st, orig: st if is_store_writer else orig
    if odd_st is not None:
        writer.submit(
            tgt(odd_st, a_odd_host), q, anti_q, delete=True,
            overlap=bool(strip_overlap and allow_overlap), flush_prior=not allow_overlap,
        )
    for st, orig, arr in ((omega_st, Omega_host, o_q), (b_st, B_host, b_q), (valid_st, valid_host, g_q)):
        writer.submit(
            tgt(st, orig), q, arr, delete=True,
            overlap=bool(allow_overlap), flush_prior=not allow_overlap,
        )


def _dyson_la_route_label(
    dyson_solver,
    meta,
    nq: int,
    mesh_xy,
    *,
    host_staged_tier: int = 0,
    batched_route: str | None = None,
) -> str:
    """Return terse Dyson LA route tag (``'local-batch'`` or ``'dist-face'``) without raising."""
    try:
        from distrib_la import routing_decisions
        for dec in reversed(routing_decisions()):
            if getattr(dec, "op", None) in ("solve_lu", "sample_dyson", "dyson"):
                rt = str(getattr(dec, "route", "") or "").strip().lower()
                if rt:
                    return (
                        "local-batch"
                        if ("local" in rt or "batch_reshard" in rt or "one_device" in rt)
                        else "dist-face"
                    )
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        log.debug("  [screening] routing_decisions lookup fallback: %s", exc)
    try:
        from .w_dyson import _dyson_route_plan, _normalize_dyson_mode
        n_rmu = int(getattr(meta, "n_rmu_padded", getattr(meta, "n_rmu", 1)))
        dyson_norm = _normalize_dyson_mode(dyson_solver)
        route, room, _ = _dyson_route_plan(
            dyson_norm, n_rmu, max(1, int(nq)), mesh_xy, host_staged_tier=int(host_staged_tier),
        )
        if route == "local":
            return "local-batch"
        eff_br = "auto" if (route != dyson_norm) else str(batched_route or "auto").strip().lower()
        if eff_br == "batch_reshard":
            return "local-batch"
        try:
            from distrib_la import resolve_backend
            if str(resolve_backend("solve_lu", "distributed", mesh_xy, n=n_rmu, room=room)).strip().lower() == "one_device":
                return "local-batch"
        except (ImportError, AttributeError, KeyError, RuntimeError, ValueError, TypeError) as exc:
            log.debug("  [screening] resolve_backend lookup fallback: %s", exc)
        return "dist-face"
    except (ImportError, AttributeError, KeyError, RuntimeError, ValueError, TypeError):
        if str(batched_route or "").strip().lower() == "batch_reshard":
            return "local-batch"
        return "dist-face" if str(dyson_solver or "").strip().lower() == "distributed" else "local-batch"


def _spill_chi0_to_host(chi0_arr, chi0_disk_spill, nat):
    """Ensure ``chi0_arr`` is a ``QHostSpill`` / ``QDiskSpill``, deleting the GPU buffer."""
    if collectives.is_host_spill(chi0_arr):
        return chi0_arr
    with timing.section("chi.spill_to_host"):
        if chi0_disk_spill is not None:
            chi0_disk_spill.reset_for_reuse(
                tuple(int(s) for s in chi0_arr.shape), np.dtype(chi0_arr.dtype), nat,
            )
            collectives.write_q_host_slice(chi0_disk_spill, 0, chi0_arr, delete=True)
            chi0_disk_spill.flush(agree=True)
            return chi0_disk_spill
        return collectives.spill_to_q_host(chi0_arr, delete=True)


def _stage_v_host_operator(
    v_op_arg,
    *,
    ds_name: str,
    can_release: bool,
    host_plan: ScreeningHostStagingPlan,
    config,
    meta,
    mesh_xy,
    tensors_filename: str | None,
):
    """Stage ``v_op_arg`` onto disk-backed shell, lazy ``DiskVStaticSource``, or ``QHostSpill``."""
    from file_io.restart_bundle import is_disk_v_source

    _is_lazy = is_disk_v_source(v_op_arg.values)
    _dv_path = v_op_arg.values.path if _is_lazy else tensors_filename
    dv_allowed_fn = _scr_hook("_disk_v_restart_allowed", _disk_v_restart_allowed)
    probe_dv_fn = _scr_hook("_probe_disk_v", _probe_disk_v)
    _dv = (
        probe_dv_fn(_dv_path, v_op_arg, meta, mesh_xy, dataset_name=ds_name)
        if (_dv_path is not None
            and (_is_lazy
                 or (bool(getattr(host_plan, "disk_backed_v", False))
                     and can_release
                     and dv_allowed_fn(config, _dv_path))))
        else None
    )
    if _dv is not None:
        _vsh = tuple(int(s) for s in v_op_arg.values.shape)
        _vdt, _vshd = np.dtype(v_op_arg.values.dtype), v_op_arg.values.sharding
        _v_is_q_host = (
            (not _is_lazy)
            and collectives.is_q_spill(v_op_arg.values)
            and q_store.wrap_q_store(v_op_arg.values, mesh_xy=mesh_xy).tier == "host"
        )
        if not _is_lazy:
            q_store.wrap_q_store(v_op_arg.values, mesh_xy=mesh_xy).release()
        _v_host = (
            v_op_arg if _v_is_q_host
            else dataclasses.replace(
                v_op_arg,
                values=collectives.QHostSpill(
                    shape=_vsh, dtype=_vdt, sharding=_vshd, q_shards=[None] * int(_vsh[0]),
                ),
            )
        )
        log.info(
            f"  [screening disk_backed_v] "
            f"{'lazy disk-backed' if _is_lazy else 'released host spill'} {ds_name} (0 B live); "
            f"streaming 1-q {ds_name} from {os.path.basename(_dv.path)}"
        )
    elif _is_lazy:
        _v_host = v_op_arg
    else:
        _v_hvals = collectives.ensure_q_host_spill(v_op_arg.values, consume=bool(can_release))
        _v_host = v_op_arg if _v_hvals is v_op_arg.values else dataclasses.replace(v_op_arg, values=_v_hvals)
    _owns = bool(
        (_v_host.values is not v_op_arg.values)
        and not is_disk_v_source(_v_host.values)
        and _dv is None
    )
    return _v_host, _dv, _owns


@dataclass(frozen=True)
class _BoundVRows:
    """Unified binding of a ``V`` operator (disk / lazy ``VSource`` / ``QHostSpill``) to a q-domain."""

    spill: object | None
    v_src: object | None
    disk_rows: np.ndarray | None
    is_lazy: bool


def _bind_v_rows_to_domain(
    v_op_arg,
    disk_v_arg: _DiskVSpec | None,
    *,
    use_ibz: bool,
    wedge_full_rows: np.ndarray | None,
    nq_target: int,
    allow_unfold: bool,
    label_v: str,
    context: str,
) -> _BoundVRows:
    """Bind ``v_op_arg`` (disk, lazy ``DiskVStaticSource``, or host spill) to IBZ or full-BZ rows."""
    from file_io.restart_bundle import is_disk_v_source
    from .v_source import VSource

    is_lazy = (disk_v_arg is None) and is_disk_v_source(v_op_arg.values)
    spill_out = v_src_out = disk_rows_out = None
    if use_ibz or v_op_arg.is_whole_zone():
        need_sub = bool(
            use_ibz
            and wedge_full_rows is not None
            and not np.array_equal(np.asarray(v_op_arg.full_rows), np.asarray(wedge_full_rows))
        )
        if need_sub and not v_op_arg.is_whole_zone():
            raise ValueError(f"{context}: {label_v} wedge disagrees with W wedge")
        sub_rows = np.asarray(wedge_full_rows, dtype=np.int64) if need_sub else None
        if disk_v_arg is not None:
            disk_rows_out = disk_v_arg.parent_disk_rows[sub_rows] if sub_rows is not None else disk_v_arg.parent_disk_rows
        elif is_lazy:
            base = VSource.of(v_op_arg.values)
            v_src_out = base.select_rows(sub_rows) if sub_rows is not None else base
        else:
            spill_out = collectives.view_q_spill_rows(v_op_arg.values, sub_rows) if sub_rows is not None else v_op_arg.values
    elif not allow_unfold:
        raise ValueError(f"{context} on full BZ requires whole-zone {label_v}")
    elif disk_v_arg is not None and disk_v_arg.full_bz_on_disk:
        disk_rows_out = np.arange(int(nq_target), dtype=np.int64)
    return _BoundVRows(spill=spill_out, v_src=v_src_out, disk_rows=disk_rows_out, is_lazy=is_lazy)


class Prefetched1QSlabReader:
    """Unified 1-q ``SlabPrefetcher`` reader with optional lookahead, basis packing, and IBZ unfold.

    Replaces all six copy-pasted 1-q ``SlabPrefetcher`` readers across static and probe
    host-staged screening (``V_qmunu``, ``V_qmunu_scr``, and ``W0_qmunu``).
    """

    def __init__(
        self,
        pf,
        *,
        n_can: int,
        mu_logical: int,
        row_fn: Callable[[int], int],
        nq: int = 0,
        prefetch_next: bool = False,
        basis=None,
        unfold_op=None,
        unfold_parent_fn: Callable[[int], int] | None = None,
        mesh_xy=None,
    ) -> None:
        self._pf = pf
        self._n_can = int(n_can)
        self._mu_logical = int(mu_logical)
        self._row_fn = row_fn
        self._nq = int(nq)
        self._prefetch_next = bool(prefetch_next)
        self._basis = basis
        self._unfold_op = unfold_op
        self._unfold_parent_fn = unfold_parent_fn
        self._mesh_xy = mesh_xy
        self._toks: dict[int, object] = {}
        if self._prefetch_next and self._nq > 0:
            self._toks[0] = self._submit(0)

    def _submit(self, q_i: int):
        return self._pf.submit(
            (int(self._row_fn(q_i)), 0, 0),
            (1, self._n_can, self._n_can),
            valid_shape=(1, self._mu_logical, self._mu_logical),
        )

    def __call__(self, q: int):
        q_i = int(q)
        tok = self._toks.pop(q_i, None)
        if tok is None:
            tok = self._submit(q_i)
        sl = self._pf.get(tok)
        if self._prefetch_next and q_i + 1 < self._nq:
            self._toks[q_i + 1] = self._submit(q_i + 1)
        sl = _pack_1q_operator(self._basis, sl)
        if self._unfold_op is not None:
            parent_i = (
                int(self._unfold_parent_fn(q_i))
                if self._unfold_parent_fn is not None
                else int(self._unfold_op.irr_idx[q_i])
            )
            sl = _unfold_1q_packed_row(
                self._unfold_op, sl, q_i, parent_i, mesh_xy=self._mesh_xy,
            )
        return sl


class ScreeningSlabSession:
    """Pooled ``ExitStack`` owner for ``SlabIO``, ``SlabPrefetcher``, and ``DirectW0SlabWriter``."""

    def __init__(self, mesh_xy, *, force_posix_io: bool | None = None) -> None:
        self.mesh_xy = mesh_xy
        self.force_posix_io = force_posix_io
        self.pf_min_bytes = (
            0 if force_posix_io is True
            else (1 << 62) if force_posix_io is False
            else _POSIX_PREFETCH_MIN_FACE_BYTES
        )
        self.stack = contextlib.ExitStack()
        self._sio_by_path: dict[str, object] = {}
        self.w0_writer = None
        self.w0_sio = None
        self.w0_posix_path: str | None = None
        self._w0_close_extra_s = [0.0]
        self._w0_close_t0 = [None]

    def __enter__(self) -> ScreeningSlabSession:
        self.stack.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self.stack.__exit__(exc_type, exc, tb)

    @property
    def w0_close_extra_s(self) -> float:
        return float(self._w0_close_extra_s[0])

    def open_ro_sio(self, path: str):
        from file_io.slab_io import SlabIO
        ap = os.path.abspath(path)
        sio = self._sio_by_path.get(ap)
        if sio is None:
            sio = self.stack.enter_context(SlabIO(path, mode="r", mesh=self.mesh_xy))
            self._sio_by_path[ap] = sio
        return sio

    def _open_w0_append_sio(self, path: str):
        from file_io.slab_io import SlabIO

        def _finish_close():
            if self._w0_close_t0[0] is not None:
                self._w0_close_extra_s[0] += max(0.0, time.perf_counter() - self._w0_close_t0[0])

        self.stack.callback(_finish_close)
        t0 = time.perf_counter()
        sio = self.stack.enter_context(SlabIO(path, mode="a", mesh=self.mesh_xy))
        self._w0_close_extra_s[0] += max(0.0, time.perf_counter() - t0)
        self._sio_by_path[os.path.abspath(path)] = sio
        self.w0_sio = sio
        return sio

    def open_prefetch(
        self,
        path: str,
        dataset_name: str,
        *,
        n_can: int,
        dtype,
        host_avail_bytes: float | None,
        allow_contig: bool | None = None,
        standalone_contig: bool = False,
    ):
        from file_io.slab_io import SlabPrefetcher

        eff_contig = (self.force_posix_io is not False) if allow_contig is None else bool(allow_contig)
        if standalone_contig:
            return self.stack.enter_context(
                SlabPrefetcher(
                    types.SimpleNamespace(path=path, mesh=self.mesh_xy),
                    dataset_name,
                    partition_spec=P(None, "x", "y"),
                    shard_shape=(1, int(n_can), int(n_can)),
                    dtype=dtype,
                    host_avail_bytes=host_avail_bytes,
                    min_face_bytes=self.pf_min_bytes,
                    allow_contig=True,
                    require_committed=True,
                )
            )
        sio = self.open_ro_sio(path)
        if sio is self.w0_sio:
            eff_contig = False
        return self.stack.enter_context(
            sio.open_prefetch(
                dataset_name,
                partition_spec=P(None, "x", "y"),
                shard_shape=(1, int(n_can), int(n_can)),
                dtype=dtype,
                host_avail_bytes=host_avail_bytes,
                min_face_bytes=self.pf_min_bytes,
                allow_contig=eff_contig,
            )
        )

    def open_static_direct_w0_and_v(
        self,
        direct_w0: _DirectW0Spec | None,
        disk_v_dyson: _DiskVSpec | None,
        *,
        chi0_shape: tuple[int, ...],
        mu_logical: int,
        host_avail_bytes: float | None,
    ):
        """Open ``DirectW0SlabWriter`` and primary ``disk_v_dyson`` prefetcher cleanly."""
        from file_io.slab_io import SlabPrefetcher

        v_pf_avail = host_avail_bytes
        use_posix_w0 = bool(direct_w0 is not None and direct_w0.use_posix_pwrite)
        if use_posix_w0 and v_pf_avail is not None:
            m_w0_can = 16.0 * float(direct_w0.n_can * direct_w0.n_can) / float(max(1, int(self.mesh_xy.size)))
            v_pf_avail = max(0.0, v_pf_avail - m_w0_can)

        v_pf = None
        if direct_w0 is not None:
            from .gw_output import DirectW0SlabWriter

            same_file = (
                disk_v_dyson is not None
                and os.path.abspath(disk_v_dyson.path) == os.path.abspath(direct_w0.path)
            )
            w0_kw = dict(
                src_shape=tuple(int(s) for s in chi0_shape),
                dtype=np.complex128,
                n_rmu_logical=int(mu_logical),
                mesh=self.mesh_xy,
                mu_basis=direct_w0.basis,
                name="W0_qmunu",
            )
            if same_file:
                v_probe = None
                if use_posix_w0 and self.force_posix_io is not False:
                    v_probe = SlabPrefetcher(
                        types.SimpleNamespace(path=disk_v_dyson.path, mesh=self.mesh_xy),
                        disk_v_dyson.dataset_name,
                        partition_spec=P(None, "x", "y"),
                        shard_shape=(1, disk_v_dyson.n_can, disk_v_dyson.n_can),
                        dtype=disk_v_dyson.dtype,
                        host_avail_bytes=v_pf_avail,
                        min_face_bytes=self.pf_min_bytes,
                        allow_contig=True,
                        require_committed=True,
                    )
                if v_probe is not None and v_probe.is_contig:
                    self.w0_writer = self.stack.enter_context(
                        DirectW0SlabWriter(
                            direct_w0.path, slab_io=None,
                            overlap_dyson=bool(direct_w0.overlap_dyson), use_posix_pwrite=True, **w0_kw,
                        )
                    )
                    self.w0_posix_path = os.path.abspath(direct_w0.path)
                    v_pf = self.stack.enter_context(v_probe)
                else:
                    if v_probe is not None:
                        v_probe.close(suppress_error=True)
                    use_posix_w0 = False
                    sio = self._open_w0_append_sio(direct_w0.path)
                    v_pf = self.open_prefetch(
                        disk_v_dyson.path, disk_v_dyson.dataset_name,
                        n_can=disk_v_dyson.n_can, dtype=disk_v_dyson.dtype,
                        host_avail_bytes=v_pf_avail, allow_contig=False,
                    )
                    self.stack.callback(lambda: self._w0_close_t0.__setitem__(0, time.perf_counter()))
                    self.w0_writer = self.stack.enter_context(
                        DirectW0SlabWriter(
                            direct_w0.path, slab_io=sio, overlap_dyson=False,
                            use_posix_pwrite=False, **w0_kw,
                        )
                    )
            else:
                if use_posix_w0:
                    self.w0_writer = self.stack.enter_context(
                        DirectW0SlabWriter(
                            direct_w0.path, slab_io=None,
                            overlap_dyson=bool(direct_w0.overlap_dyson), use_posix_pwrite=True, **w0_kw,
                        )
                    )
                    self.w0_posix_path = os.path.abspath(direct_w0.path)
                else:
                    sio = self._open_w0_append_sio(direct_w0.path)
                    self.stack.callback(lambda: self._w0_close_t0.__setitem__(0, time.perf_counter()))
                    self.w0_writer = self.stack.enter_context(
                        DirectW0SlabWriter(
                            direct_w0.path, slab_io=sio,
                            overlap_dyson=bool(direct_w0.overlap_dyson and (disk_v_dyson is None)),
                            use_posix_pwrite=False, **w0_kw,
                        )
                    )
                if disk_v_dyson is not None:
                    v_pf = self.open_prefetch(
                        disk_v_dyson.path, disk_v_dyson.dataset_name,
                        n_can=disk_v_dyson.n_can, dtype=disk_v_dyson.dtype,
                        host_avail_bytes=v_pf_avail,
                    )
        elif disk_v_dyson is not None:
            v_pf = self.open_prefetch(
                disk_v_dyson.path, disk_v_dyson.dataset_name,
                n_can=disk_v_dyson.n_can, dtype=disk_v_dyson.dtype,
                host_avail_bytes=v_pf_avail,
            )
        return self.w0_writer, v_pf, v_pf_avail

    def open_disk_v_reader(
        self,
        disk_v: _DiskVSpec,
        *,
        v_op,
        disk_rows: np.ndarray | None,
        nq: int,
        host_avail_bytes: float | None,
        prefetch_next: bool = False,
        existing_pf=None,
    ) -> tuple[object, Prefetched1QSlabReader]:
        """Open a :class:`Prefetched1QSlabReader` for ``disk_v`` (reusing ``SlabIO`` handles)."""
        if existing_pf is not None:
            pf = existing_pf
        else:
            same_posix_w0 = (
                self.w0_posix_path is not None
                and os.path.abspath(disk_v.path) == self.w0_posix_path
            )
            pf = self.open_prefetch(
                disk_v.path, disk_v.dataset_name,
                n_can=disk_v.n_can, dtype=disk_v.dtype,
                host_avail_bytes=host_avail_bytes,
                standalone_contig=same_posix_w0,
            )

        def _row_fn(q_i: int) -> int:
            if disk_rows is not None:
                return int(disk_rows[q_i])
            return int(disk_v.parent_disk_rows[int(v_op.irr_idx[q_i])])

        reader = Prefetched1QSlabReader(
            pf, n_can=disk_v.n_can, mu_logical=disk_v.mu_logical,
            row_fn=_row_fn, nq=nq, prefetch_next=prefetch_next,
            basis=disk_v.basis,
            unfold_op=(v_op if disk_rows is None else None),
            mesh_xy=self.mesh_xy,
        )
        return pf, reader

    def open_v_reader_for_bound(
        self,
        bound: _BoundVRows,
        v_op,
        disk_v: _DiskVSpec | None,
        *,
        nq: int,
        on_wedge: bool,
        host_avail_bytes: float | None,
        prefetch_next: bool = False,
        existing_pf=None,
        always_return_fn: bool = True,
        force_q_store_fn: bool = False,
    ):
        """Wire a 1-q reader callable for any bound V source (disk, lazy ``VSource``, or host spill)."""
        from .v_source import VSource

        if disk_v is not None:
            _, reader = self.open_disk_v_reader(
                disk_v, v_op=v_op, disk_rows=bound.disk_rows, nq=nq,
                host_avail_bytes=host_avail_bytes, prefetch_next=prefetch_next,
                existing_pf=existing_pf,
            )
            return reader
        if bound.is_lazy:
            if bound.v_src is not None:
                self.stack.enter_context(bound.v_src.open_session(q_order=range(nq)))
                return lambda q_i, _vs=bound.v_src: _vs.read_1q(int(q_i), self.mesh_xy)
            vs_base = VSource.of(v_op.values)
            self.stack.enter_context(vs_base.open_session())
            if on_wedge or v_op.is_whole_zone():
                return lambda q_i, _vs=vs_base: _vs.read_1q(int(q_i), self.mesh_xy)

            def _read_lazy_unfold(q_i: int, _vs=vs_base):
                p_i = int(v_op.irr_idx[int(q_i)])
                return _unfold_1q_packed_row(v_op, _vs.read_1q(p_i, self.mesh_xy), int(q_i), p_i, mesh_xy=self.mesh_xy)

            return _read_lazy_unfold
        if bound.spill is not None:
            if force_q_store_fn:
                st = q_store.wrap_q_store(bound.spill, mesh_xy=self.mesh_xy)
                return lambda q_i, _st=st: _st.get_device(int(q_i), int(q_i) + 1, mesh_xy=self.mesh_xy)
            if always_return_fn:
                return lambda q_i, _sp=bound.spill: collectives.slice_host_spill(_sp, int(q_i), int(q_i) + 1)
            return None
        return lambda q_i: _slice_or_unfold_q_host(v_op, int(q_i), on_wedge=on_wedge, mesh_xy=self.mesh_xy)


def fetch_w0_disk_conj_stats(
    direct_w0: _DirectW0Spec,
    W0_host,
    W0_op_host,
    *,
    meta,
    mesh_xy,
    deferred_conj_qs: list[int],
) -> tuple[float, float]:
    """Compute deferred ``q/-q`` conjugate pair stats reading rows 1-by-1 from ``W0_qmunu``."""
    from file_io.restart_bundle import read_1q_face_sharded
    from file_io.slab_io import SlabIO

    with SlabIO(direct_w0.path, mode="r", mesh=mesh_xy) as sio:
        def _fetch_row(row_idx: int):
            w0_sl = read_1q_face_sharded(
                sio, "W0_qmunu", int(row_idx),
                mu_logical=int(meta.n_rmu), mu_pad=direct_w0.n_can,
                mesh_xy=mesh_xy, dtype=np.complex128,
            )
            return _pack_1q_operator(direct_w0.basis, w0_sl)

        conj_fn = _scr_hook("_q_conjugate_pair_stats_host_staged", _q_conjugate_pair_stats_host_staged)
        return conj_fn(
            W0_host, W0_op_host, tuple(meta.kgrid), mesh_xy,
            q_indices=deferred_conj_qs, fetch_row_fn=_fetch_row,
        )
