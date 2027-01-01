"""Unified 3-tier ``QStore`` abstraction (L3) for leading-q sharded tensors.

Provides one backend-agnostic contract across all four storage tiers:
* :class:`DeviceQStore` (``tier="device"``) — resident sharded ``jax.Array``
* :class:`HostQStore` (``tier="host"``) — RAM-backed :class:`QHostSpill` / :class:`HostSpill`
* :class:`DiskQStore` (``tier="disk"``) — POSIX scratch-backed :class:`QDiskSpill`
* :class:`Hdf5ReadOnlyQStore` (``tier="disk"``, ``writable=False``) — duck-typed
  read-only HDF5 source (e.g. ``DiskVStaticSource``) with zero L1 imports

All D2H/H2D transfers and POSIX I/O delegate strictly to :mod:`common.collectives`.
Also owns cached L3 zero-collective sharded array primitives for ``q_sweep`` & ``v_source``.
"""
from __future__ import annotations

import abc
import contextlib
from functools import lru_cache
import math
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives, host_spill as _hs

Tier = Literal["device", "host", "disk"]
_VALID_TIERS = frozenset({"device", "host", "disk"})
_FACE_SPEC_3D, _FACE_SPEC_4D = P(None, "x", "y"), P(None, None, "x", "y")


# ---------------------------------------------------------------------------
# L3 cached zero-collective sharded array primitives (3D, 4D, replicated)
# ---------------------------------------------------------------------------

def _resolve_mesh(sharding, mesh_xy=None): return mesh_xy if mesh_xy is not None else getattr(sharding, "mesh", None)
def _spec_axis_factor(mesh, spec: P | None, axis: int) -> int: return 1 if mesh is None else _hs._spec_axis_factor(mesh, spec, axis)
def _local_shard_shape(shape: tuple[int, ...], sharding) -> tuple[int, ...]: return tuple(int(s) for s in shape) if sharding is None else _hs._local_shape_for_sharding(shape, sharding)
def _rep_dev(mesh, val): return collectives.device_put_process_local_cached(val, NamedSharding(mesh, P()))

def _spec_from_sharding(sharding, default: P | None = P()) -> P | None:
    if sharding is None:
        return default
    if isinstance(sharding, P):
        return sharding
    if getattr(sharding, "is_fully_replicated", False):
        return P()
    return P(*raw) if (raw := getattr(sharding, "spec", None)) is not None else default

def _is_replicated_ragged(arr, mesh_xy) -> bool:
    sh = getattr(arr, "sharding", None)
    return bool(getattr(sh, "is_fully_replicated", False)) and int(getattr(arr, "ndim", 0)) >= 3 and bool((int(arr.shape[-2]) % int(mesh_xy.shape["x"])) or (int(arr.shape[-1]) % int(mesh_xy.shape["y"])))

def _spec_for_array(arr, mesh_xy=None) -> P:
    if (spec := _spec_from_sharding(getattr(arr, "sharding", None), default=None)) is not None:
        return spec
    if mesh_xy is not None and _is_replicated_ragged(arr, mesh_xy):
        return P()
    return _FACE_SPEC_3D if (nd := int(getattr(arr, "ndim", 3))) == 3 else (_FACE_SPEC_4D if nd == 4 else P())

def _local_devices_for(sharding, mesh_xy=None) -> list[Any]:
    mesh = _resolve_mesh(sharding, mesh_xy)
    return _hs._ordered_local_devices(sharding, list(mesh.local_devices) if (mesh is not None and hasattr(mesh, "local_devices")) else list(jax.local_devices()))

def _sharded_jit(fn, mesh, in_specs, out_spec: P, *, donate: tuple[int, ...] = ()):
    kw = {"donate_argnums": donate} if donate else {}
    return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_spec, check_vma=False), out_shardings=NamedSharding(mesh, out_spec), **kw)

@lru_cache(maxsize=64)
def _slice_q_program(mesh, spec: P, width: int):
    w_i = int(width)

    def _slice_q(a, q0):
        return jax.lax.dynamic_slice_in_dim(a, q0, w_i, axis=0)

    return _sharded_jit(_slice_q, mesh, (spec, P()), spec)

def slice_q_span(arr, q0: int, width: int, mesh_xy=None):
    """Cached zero-comm axis-0 slice ``arr[q0:q0 + width]`` on 3D/4D/replicated arrays."""
    q0_i, w_i, mesh = int(q0), int(width), _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    return jax.lax.dynamic_slice_in_dim(arr, q0_i, w_i, axis=0) if mesh is None else _slice_q_program(mesh, _spec_for_array(arr, mesh), w_i)(arr, _rep_dev(mesh, np.int32(q0_i)))

@lru_cache(maxsize=32)
def _update_q_program(mesh, spec: P):
    def _update_q(a, sl, q0):
        return jax.lax.dynamic_update_slice_in_dim(a, sl, q0, axis=0)

    return _sharded_jit(_update_q, mesh, (spec, spec, P()), spec, donate=(0,))

def update_q_span(arr, slice_q, q0: int, mesh_xy=None):
    """Cached donated in-place axis-0 update ``arr[q0:q0 + w] = slice_q``."""
    q0_i, mesh = int(q0), _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    return jax.lax.dynamic_update_slice_in_dim(arr, slice_q, q0_i, axis=0) if mesh is None else _update_q_program(mesh, _spec_for_array(arr, mesh))(arr, slice_q, _rep_dev(mesh, np.int32(q0_i)))

def copy_q_array(arr, mesh_xy=None):
    """Zero-compile sharded copy of an array along its current sharding."""
    del mesh_xy
    if isinstance(arr, jax.core.Tracer) or not isinstance(arr, jax.Array):
        return jnp.copy(arr)
    from lxkit import device_copy
    return device_copy(arr)

@lru_cache(maxsize=64)
def _pad_q_program(mesh, spec: P, pad_n: int, mode: str):
    if mode not in ("zero", "edge"):
        raise ValueError(f"pad_q_array: unsupported mode {mode!r}; expected 'zero' or 'edge'")
    p_i, pad_mode = int(pad_n), ("constant" if mode == "zero" else "edge")

    def _pad_q(a):
        return jnp.pad(a, ((0, p_i),) + ((0, 0),) * (a.ndim - 1), mode=pad_mode)

    return _sharded_jit(_pad_q, mesh, spec, spec)

def pad_q_array(arr, target_b: int, mesh_xy=None, *, mode: str = "zero"):
    """Cached zero-comm axis-0 padding of ``arr`` to ``target_b`` (``'zero'`` or ``'edge'``)."""
    if (pad_n := int(target_b) - int(arr.shape[0])) <= 0:
        return arr
    mesh = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    if mesh is None:
        return jnp.pad(arr, ((0, pad_n),) + ((0, 0),) * (arr.ndim - 1), mode=("constant" if mode == "zero" else "edge"))
    return _pad_q_program(mesh, _spec_for_array(arr, mesh), pad_n, str(mode))(arr)

@lru_cache(maxsize=64)
def _concat_q_program(mesh, spec: P, n_parts: int):
    del n_parts

    def _concat_q(*parts):
        return jnp.concatenate(parts, axis=0)

    return _sharded_jit(_concat_q, mesh, spec, spec)

def concat_q_arrays(parts, mesh_xy=None, *, release_parts: bool = False):
    """Cached sharded axis-0 concatenation (fan-in bounded to <= 16 args)."""
    if not (cur := list(parts)):
        raise ValueError("concat_q_arrays requires at least one array")
    mesh = _resolve_mesh(getattr(cur[0], "sharding", None), mesh_xy)
    if len(cur) == 1:
        return cur[0] if release_parts else copy_q_array(cur[0], mesh)
    spec, owns_cur = (None if mesh is None else _spec_for_array(cur[0], mesh)), bool(release_parts)
    while len(cur) > 1:
        nxt: list[Any] = []
        try:
            for i in range(0, len(cur), 16):
                grp = cur[i : i + 16]
                merged = grp[0] if len(grp) == 1 else (jnp.concatenate(grp, axis=0) if mesh is None else _concat_q_program(mesh, spec, len(grp))(*grp))
                if owns_cur and len(grp) > 1:
                    for el in grp:
                        if el is not merged:
                            collectives.release_host_spill(el)
                nxt.append(merged)
        except BaseException:
            for el in (*nxt, *(cur if owns_cur else ())):
                collectives.release_host_spill(el)
            raise
        cur, owns_cur = nxt, True
    return cur[0]

@lru_cache(maxsize=64)
def _take_q_rows_program(mesh, spec: P):
    def _take_q_rows(a, idx):
        return jnp.take(a, idx, axis=0)

    return _sharded_jit(_take_q_rows, mesh, (spec, P()), spec)

def take_q_rows(arr, rows: Sequence[int], mesh_xy=None):
    """Cached zero-comm axis-0 row selection ``arr[rows]``."""
    if not (row_list := list(_normalize_row_indices(int(arr.shape[0]), rows))):
        return slice_q_span(arr, 0, 0, mesh_xy)
    if row_list == list(range(row_list[0], row_list[0] + len(row_list))):
        return slice_q_span(arr, row_list[0], len(row_list), mesh_xy)
    mesh, idx_np = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy), np.asarray(row_list, dtype=np.int32)
    return jnp.take(arr, idx_np, axis=0) if mesh is None else _take_q_rows_program(mesh, _spec_for_array(arr, mesh))(arr, _rep_dev(mesh, idx_np))

@lru_cache(maxsize=64)
def _slice_subtile_program(mesh, in_spec: P, out_spec: P, s_mu: int, s_nu: int, expand_lead: bool, has_rows: bool):
    sm_i, sn_i = int(s_mu), int(s_nu)
    def _crop(a, r0, c0):
        a = jax.lax.dynamic_slice_in_dim(jax.lax.dynamic_slice_in_dim(a, r0, sm_i, axis=a.ndim - 2), c0, sn_i, axis=a.ndim - 1)
        return a[None, ...] if expand_lead else a
    if has_rows:
        def _crop_with_rows(a, r0, c0, idx):
            return _crop(jnp.take(a, idx, axis=0), r0, c0)
        return _sharded_jit(_crop_with_rows, mesh, (in_spec, P(), P(), P()), out_spec)
    return _sharded_jit(_crop, mesh, (in_spec, P(), P()), out_spec)

def _check_intervals(checks: Sequence[tuple[int, int, int, str]], label: str) -> None:
    for lo, hi, lim, nm in checks:
        if not (0 <= lo <= hi <= lim):
            raise IndexError(f"{label} {nm} [{lo}:{hi}) out of bounds for limit={lim}")

def _validate_subtile_window(shape: tuple[int, ...], sharding, r0: int, s_mu: int, c0: int, s_nu: int, label: str):
    r0_i, sm_i, c0_i, sn_i, loc = int(r0), int(s_mu), int(c0), int(s_nu), _local_shard_shape(shape, sharding)
    _check_intervals(((r0_i, r0_i + sm_i, int(loc[-2]), "rows"), (c0_i, c0_i + sn_i, int(loc[-1]), "cols")), label)
    return r0_i, sm_i, c0_i, sn_i, loc

def slice_subtile(arr, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out=None, *, q_rows: Sequence[int] | None = None):
    """Cached zero-comm local-shard 2D sub-tile slice for 3D ``(nq, mu, nu)`` & 4D ``(nq, p, mu, nu)``."""
    sh_in = getattr(arr, "sharding", None)
    r0_i, sm_i, c0_i, sn_i, _ = _validate_subtile_window(tuple(int(s) for s in arr.shape), sh_in, r0, s_mu, c0, s_nu, "slice_subtile")
    row_list = None if q_rows is None else list(_normalize_row_indices(int(arr.shape[0]), q_rows))
    mesh, out_spec_raw = _resolve_mesh(sharding_out, _resolve_mesh(sh_in)), (getattr(sharding_out, "spec", None) if sharding_out is not None else None)
    in_spec, expand_lead = _spec_for_array(arr, mesh), bool(int(arr.ndim) == 3 and out_spec_raw is not None and len(out_spec_raw) == 4)
    out_spec = _spec_from_sharding(sharding_out, default=in_spec) if out_spec_raw is not None else in_spec
    if mesh is None:
        a = arr if row_list is None else jnp.take(arr, np.asarray(row_list, dtype=np.int32), axis=0)
        a = jax.lax.dynamic_slice_in_dim(jax.lax.dynamic_slice_in_dim(a, r0_i, sm_i, axis=a.ndim - 2), c0_i, sn_i, axis=a.ndim - 1)
        return a[None, ...] if expand_lead else a
    args = (arr, _rep_dev(mesh, np.int32(r0_i)), _rep_dev(mesh, np.int32(c0_i))) + (() if row_list is None else (_rep_dev(mesh, np.asarray(row_list, dtype=np.int32)),))
    return _slice_subtile_program(mesh, in_spec, out_spec, sm_i, sn_i, expand_lead, row_list is not None)(*args)

@lru_cache(maxsize=64)
def _update_subtile_program(mesh, spec: P, ndim: int, rlo: int, rhi: int, clo: int, chi: int):
    rlo_i, rhi_i, clo_i, chi_i = int(rlo), int(rhi), int(clo), int(chi)

    def _update_subtile(arr, sub, q0, dr0, dc0):
        starts = (q0, dr0, dc0) if ndim == 3 else (q0,) + (jnp.int32(0),) * (ndim - 3) + (dr0, dc0)
        return jax.lax.dynamic_update_slice(arr, sub[..., rlo_i:rhi_i, clo_i:chi_i], starts)

    return _sharded_jit(_update_subtile, mesh, (spec, spec, P(), P(), P()), spec, donate=(0,))

def _validate_put_subtile(dst_shape: tuple[int, ...], dst_sh, sub_arr, q0: int, r0: int, c0: int, rlo: int, rhi, clo: int, chi, label: str):
    q0_i, r0_i, c0_i, ndim, nq_sub = int(q0), int(r0), int(c0), len(dst_shape), int(sub_arr.shape[0])
    if int(sub_arr.ndim) != ndim:
        raise ValueError(f"{label} ndim mismatch: target={ndim}, sub_arr={sub_arr.ndim}")
    if not (0 <= q0_i and q0_i + nq_sub <= int(dst_shape[0])):
        raise IndexError(f"{label} q=[{q0_i}:{q0_i + nq_sub}) out of bounds for n_q={dst_shape[0]}")
    if ndim == 4 and int(sub_arr.shape[1]) != int(dst_shape[1]):
        raise ValueError(f"{label} axis-1 mismatch: target={dst_shape[1]}, sub_arr={sub_arr.shape[1]}")
    loc_dst, loc_sub = _local_shard_shape(dst_shape, dst_sh), _local_shard_shape(tuple(int(s) for s in sub_arr.shape), getattr(sub_arr, "sharding", None))
    rlo_i, rhi_i, clo_i, chi_i = int(rlo), (int(loc_sub[-2]) if rhi is None else int(rhi)), int(clo), (int(loc_sub[-1]) if chi is None else int(chi))
    dr0, dr1, dc0, dc1 = r0_i + rlo_i, r0_i + rhi_i, c0_i + clo_i, c0_i + chi_i
    _check_intervals(((rlo_i, rhi_i, int(loc_sub[-2]), "row live"), (clo_i, chi_i, int(loc_sub[-1]), "col live"),
                      (dr0, dr1, int(loc_dst[-2]), "dest rows"), (dc0, dc1, int(loc_dst[-1]), "dest cols")), label)
    return q0_i, nq_sub, rlo_i, rhi_i, clo_i, chi_i, dr0, dr1, dc0, dc1, loc_dst

def update_subtile(arr, sub_arr, q0: int, r0: int, c0: int, *, rlo: int = 0, rhi: int | None = None, clo: int = 0, chi: int | None = None):
    """Cached donated in-place local-shard 2D sub-tile update for 3D & 4D sharded arrays."""
    dst_shape = tuple(int(s) for s in arr.shape)
    q0_i, nq_sub, rlo_i, rhi_i, clo_i, chi_i, dr0, _, dc0, _, _ = _validate_put_subtile(dst_shape, getattr(arr, "sharding", None), sub_arr, q0, r0, c0, rlo, rhi, clo, chi, "update_subtile")
    if nq_sub == 0 or rhi_i == rlo_i or chi_i == clo_i:
        return arr
    ndim, mesh = len(dst_shape), _resolve_mesh(getattr(arr, "sharding", None))
    if mesh is None:
        return jax.lax.dynamic_update_slice(arr, sub_arr[..., rlo_i:rhi_i, clo_i:chi_i], (q0_i,) + (0,) * (ndim - 3) + (dr0, dc0))
    return _update_subtile_program(mesh, _spec_for_array(arr, mesh), ndim, rlo_i, rhi_i, clo_i, chi_i)(
        arr, sub_arr, _rep_dev(mesh, np.int32(q0_i)), _rep_dev(mesh, np.int32(dr0)), _rep_dev(mesh, np.int32(dc0)),
    )

@lru_cache(maxsize=64)
def _axis0_reshape_program(mesh, in_spec: P, out_spec: P, expand: bool):
    if expand:
        def _expand_axis0(a):
            return a[None, ...]
        return _sharded_jit(_expand_axis0, mesh, in_spec, out_spec, donate=(0,))

    def _squeeze_axis0(a):
        return a[0]

    return _sharded_jit(_squeeze_axis0, mesh, in_spec, out_spec, donate=(0,))

def reshape_lead_axis0(arr, sharding_out, *, expand: bool):
    """Donated zero-copy expand ``(1, *shape)`` or squeeze ``shape`` along leading unsharded axis 0."""
    mesh = _resolve_mesh(sharding_out, _resolve_mesh(getattr(arr, "sharding", None)))
    return (arr[None, ...] if expand else arr[0]) if mesh is None else _axis0_reshape_program(mesh, _spec_for_array(arr, mesh), _spec_from_sharding(sharding_out), bool(expand))(arr)

_reshape_lead_axis0 = reshape_lead_axis0

def zeros_sharded(shape: tuple[int, ...], dtype, sharding):
    """Allocate a zero-initialized array with the requested global shape, dtype, and sharding."""
    shape_t, j_dt, mesh = tuple(int(s) for s in shape), jnp.dtype(dtype), _resolve_mesh(sharding)
    if mesh is None:
        return jnp.zeros(shape_t, dtype=j_dt)
    return _hs._get_stream_restore_zeros_fn(mesh, shape_t, j_dt, sharding if isinstance(sharding, NamedSharding) else NamedSharding(mesh, _spec_from_sharding(sharding)))()

_zeros_sharded = zeros_sharded


@lru_cache(maxsize=64)
def _slice_q_axis1_program(mesh, spec: P, q_width: int, row_width: int):
    qw_i, rw_i = int(q_width), int(row_width)

    def _slice_q_axis1(a, q0, r0):
        return jax.lax.dynamic_slice_in_dim(jax.lax.dynamic_slice_in_dim(a, q0, qw_i, axis=0), r0, rw_i, axis=1)

    return _sharded_jit(_slice_q_axis1, mesh, (spec, P(), P()), spec)


def _slice_q_axis1(arr, q0: int, q_width: int, r0: int, row_width: int, mesh_xy=None):
    q0_i, qw_i, r0_i, rw_i = int(q0), int(q_width), int(r0), int(row_width)
    mesh = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    if mesh is None:
        return jax.lax.dynamic_slice_in_dim(jax.lax.dynamic_slice_in_dim(arr, q0_i, qw_i, axis=0), r0_i, rw_i, axis=1)
    return _slice_q_axis1_program(mesh, _spec_for_array(arr, mesh), qw_i, rw_i)(
        arr, _rep_dev(mesh, np.int32(q0_i)), _rep_dev(mesh, np.int32(r0_i)),
    )


def _validate_row_strip(shape: tuple[int, ...], sharding, q0: int, q1: int | None, r0: int, r1: int, label: str):
    if len(shape) < 2:
        raise ValueError(f"{label} requires ndim >= 2, got shape={shape}")
    q0_i, q1_i = _normalize_q_span(int(shape[0]), q0, q1)
    loc = _local_shard_shape(shape, sharding)
    r0_i, r1_i = int(r0), int(r1)
    _check_intervals(((r0_i, r1_i, int(loc[1]), "axis-1 rows"),), label)
    mesh = _resolve_mesh(sharding)
    raw_spec = getattr(sharding, "spec", None)
    spec_eff = P(*raw_spec) if raw_spec is not None else _spec_from_sharding(sharding)
    ax1_fac = _spec_axis_factor(mesh, spec_eff, 1)
    out_shape = (q1_i - q0_i, ax1_fac * (r1_i - r0_i), *shape[2:])
    return q0_i, q1_i, r0_i, r1_i, loc, out_shape


def _resolve_hermitian_pack_shape(shape_t: tuple[int, ...], sharding) -> tuple[int, int] | None:
    """Return packed 2D face shape if ``(shape_t, sharding)`` is a packable 3D square 2D face, else None."""
    if len(shape_t) != 3 or int(shape_t[1]) != int(shape_t[2]):
        return None
    mesh = _resolve_mesh(sharding)
    if mesh is None or "x" not in mesh.shape or "y" not in mesh.shape:
        return None
    raw_spec = getattr(sharding, "spec", None)
    if raw_spec is None or tuple(raw_spec) != (None, "x", "y"):
        return None
    from common.hermitian_pack import hermitian_pack_shape
    return hermitian_pack_shape(int(shape_t[1]), mesh)

def _stream_rows_into_buffer(rows, fetch_row, out_shape: tuple[int, ...], dtype, sharding, mesh_xy=None, *, owned_check=None) -> jax.Array:
    """Stream 1-q rows lazily into a preallocated sharded buffer (1x HBM peak; zero concat list)."""
    out = mesh = None
    try:
        for out_i, r in enumerate(rows):
            sl = fetch_row(r)
            try:
                if out is None:
                    out_sh = sharding if sharding is not None else getattr(sl, "sharding", None)
                    mesh, out = _resolve_mesh(out_sh, mesh_xy), _zeros_sharded(out_shape, dtype, out_sh)
                out = update_q_span(out, sl, out_i, mesh)
            finally:
                if sl is not out and (owned_check is None or sl is not owned_check):
                    collectives.release_host_spill(sl)
        return _zeros_sharded(out_shape, dtype, sharding) if out is None else out
    except BaseException:
        if out is not None:
            collectives.release_host_spill(out)
        raise

def _sharding_shift_4d(sharding, mesh_xy=None, *, to_4d: bool):
    if (mesh := _resolve_mesh(sharding, mesh_xy)) is None:
        return sharding
    if getattr(sharding, "is_fully_replicated", False):
        return NamedSharding(mesh, P())
    if (spec := getattr(sharding, "spec", None)) is None:
        return NamedSharding(mesh, _FACE_SPEC_4D if to_4d else _FACE_SPEC_3D)
    if to_4d:
        return sharding if len(spec) == 4 else NamedSharding(mesh, P(None, *(tuple(spec) + (None,) * max(0, 3 - len(spec)))))
    return sharding if len(spec) <= 3 else NamedSharding(mesh, P(*spec[1:4]))

def _subtile_tail_shape(shape: tuple[int, ...], sh_out, mesh_xy, s_mu: int, s_nu: int) -> tuple[bool, tuple[int, int]]:
    mesh, spec_out, ndim = _resolve_mesh(sh_out, mesh_xy), getattr(sh_out, "spec", None), len(shape)
    want_4d = bool(ndim == 3 and spec_out is not None and len(spec_out) == 4)
    ax_r = 2 if (want_4d or ndim == 4) else 1
    return want_4d, (_spec_axis_factor(mesh, spec_out, ax_r) * int(s_mu), _spec_axis_factor(mesh, spec_out, ax_r + 1) * int(s_nu))

def _empty_subtile(shape: tuple[int, ...], dtype, sharding_out, fallback_sh, mesh_xy, s_mu: int, s_nu: int):
    sh_out = sharding_out if sharding_out is not None else fallback_sh
    want_4d, tail = _subtile_tail_shape(shape, sh_out, mesh_xy, s_mu, s_nu)
    return _zeros_sharded((0, int(shape[1]), *tail) if len(shape) == 4 else ((1, 0, *tail) if want_4d else (0, *tail)), dtype, sh_out)

def _normalize_q_span(n_q: int, q0: int, q1: int | None) -> tuple[int, int]:
    q0_i, q1_i = int(q0), (int(q0) + 1 if q1 is None else int(q1))
    if not (0 <= q0_i < q1_i <= int(n_q)):
        raise IndexError(f"q span [{q0_i}:{q1_i}) out of bounds for n_q={n_q}")
    return q0_i, q1_i

def _normalize_row_indices(n_q: int, rows: Sequence[int]) -> tuple[int, ...]:
    out = tuple(int(r) for r in np.asarray(rows).reshape(-1))
    for r in out:
        if not (0 <= r < int(n_q)):
            raise IndexError(f"row index {r} out of bounds for n_q={n_q}")
    return out


# ---------------------------------------------------------------------------
# QStore Protocol & abstract base
# ---------------------------------------------------------------------------

@runtime_checkable
class QStore(Protocol):
    """Uniform 3-tier protocol over ``device``, ``host``, and ``disk`` q-tensors."""

    tier: Tier; shape: tuple[int, ...]; dtype: np.dtype; sharding: Any
    is_resident: bool; is_packed: bool; writable: bool; raw: Any; scratch_dir: str | None

    def open_session(self, q_order: Sequence[int] | None = None) -> contextlib.AbstractContextManager: ...
    def prefetch(self, q: int | Sequence[int]) -> None: ...
    def flush(self, *, agree: bool = False) -> None: ...
    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None: ...
    def release_slot(self, q0: int, q1: int | None = None) -> None: ...
    def release(self) -> None: ...
    def get_device(self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False, copy_if_resident: bool = False, agree: bool | None = None) -> jax.Array: ...
    def get_row_strip_device(self, q0: int, r0: int, r1: int, *, q1: int | None = None, mesh_xy=None, agree: bool | None = None) -> jax.Array: ...
    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None: ...
    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array: ...
    def put_subtile(self, q0: int, r0: int, c0: int, arr: jax.Array, *, delete: bool = True, rlo: int = 0, rhi: int | None = None, clo: int = 0, chi: int | None = None) -> None: ...
    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]: ...
    def put_host(self, q: int, slot_map) -> None: ...
    def select_rows(self, rows: Sequence[int]) -> "QStore": ...
    def materialize_device(self, *, consume: bool = False) -> jax.Array: ...
    def host_resident_bytes(self) -> int: ...
    def nbytes_total(self) -> int: ...


class QStoreBase(abc.ABC):
    """Abstract base implementing shared metadata, lifecycle, indexing, read-only guards, and row views."""

    tier: Tier
    writable: bool = True
    is_packed: bool = False

    def _init_meta(self, shape: Sequence[int], dtype, sharding, mesh_xy=None) -> None:
        self._shape, self._dtype, self._sharding, self._mesh_xy = tuple(int(s) for s in shape), np.dtype(dtype), sharding, _resolve_mesh(sharding, mesh_xy)

    shape, dtype, sharding, mesh_xy = property(lambda s: s._shape), property(lambda s: s._dtype), property(lambda s: s._sharding), property(lambda s: s._mesh_xy)
    is_resident, scratch_dir = property(lambda s: s.tier == "device"), property(lambda s: None)
    ndim, size, n_q = property(lambda s: len(s.shape)), property(lambda s: int(math.prod(int(x) for x in s.shape))), property(lambda s: int(s.shape[0]) if s.shape else 0)

    @property
    @abc.abstractmethod
    def raw(self) -> Any: ...

    def open_session(self, q_order: Sequence[int] | None = None): del q_order; return contextlib.nullcontext(self)
    def prefetch(self, q: int | Sequence[int]) -> None: del q
    def flush(self, *, agree: bool = False) -> None: del agree
    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None: del agree, stage
    def release_slot(self, q0: int, q1: int | None = None) -> None: del q0, q1
    def delete(self) -> None: self.release()
    def host_resident_bytes(self) -> int: return 0
    def select_rows(self, rows: Sequence[int]) -> "QStoreRowView": return QStoreRowView(self, rows)
    def nbytes_total(self) -> int: return self.size * int(np.dtype(self.dtype).itemsize)

    def __getitem__(self, key):
        """Index along leading q axis (``int``, ``slice``, ``Ellipsis``, or tuple), delegating to ``get_device``."""
        if key is Ellipsis:
            return self[:]
        if isinstance(key, slice):
            start, stop, step = key.indices(self.n_q)
            if step != 1:
                raise IndexError(f"{type(self).__name__} slicing requires step=1, got {step}")
            if stop <= start:
                return _zeros_sharded((0, *self.shape[1:]), self.dtype, self.sharding)
            return self.get_device(start, stop, copy_if_resident=False)
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            idx = int(key)
            if idx < 0:
                idx += self.n_q
            if not (0 <= idx < self.n_q):
                raise IndexError(f"{type(self).__name__} index {key} out of bounds for n_q={self.n_q}")
            sl = self.get_device(idx, idx + 1, copy_if_resident=False)
            sh_in = getattr(sl, "sharding", None)
            mesh = self._mesh_xy if self._mesh_xy is not None else getattr(sh_in, "mesh", None)
            if sl is not self.raw and mesh is not None and isinstance(sh_in, NamedSharding):
                raw_spec = getattr(sh_in, "spec", None)
                out_spec = P() if (getattr(sh_in, "is_fully_replicated", False) or raw_spec is None) else P(*tuple(raw_spec)[1:])
                return reshape_lead_axis0(sl, NamedSharding(mesh, out_spec), expand=False)
            return sl[0]
        if isinstance(key, tuple):
            if not key:
                return self[:]
            if sum(1 for k in key if k is Ellipsis) > 1:
                raise IndexError("an index can only have a single ellipsis ('...')")
            non_ell = sum(1 for k in key if k is not Ellipsis and k is not None)
            if non_ell > self.ndim:
                raise IndexError(
                    f"too many indices for {type(self).__name__}: store is {self.ndim}-dimensional, "
                    f"but {non_ell} were indexed"
                )
            first, rest = key[0], key[1:]
            if first is Ellipsis:
                if not rest:
                    return self[:]
                full = self[:]
                out = None
                try:
                    out = full[key]
                    return out
                finally:
                    if full is not self.raw and out is not full:
                        collectives.release_host_spill(full)
            is_first_int = isinstance(first, (int, np.integer)) and not isinstance(first, bool)
            if isinstance(first, slice) or is_first_int:
                rest_non_ell = sum(1 for r in rest if r is not Ellipsis and r is not None)
                if rest_non_ell > (self.ndim - 1):
                    raise IndexError(
                        f"too many indices for {type(self).__name__}: store is {self.ndim}-dimensional, "
                        f"but {1 + rest_non_ell} were indexed"
                    )
                base = self[first]
                if not rest or all((isinstance(r, slice) and r == slice(None)) or r is Ellipsis for r in rest):
                    return base
                sub_key = tuple(rest) if is_first_int else (slice(None), *rest)
                out = None
                try:
                    out = base[sub_key]
                    return out
                finally:
                    if base is not self.raw and out is not base:
                        collectives.release_host_spill(base)
            raise TypeError(f"Unsupported {type(self).__name__} index type: {type(first).__name__}")
        raise TypeError(f"Unsupported {type(self).__name__} index type: {type(key).__name__}")

    def get_row_strip_device(
        self,
        q0: int,
        r0: int,
        r1: int,
        *,
        q1: int | None = None,
        mesh_xy=None,
        agree: bool | None = None,
    ) -> jax.Array:
        """Read local axis-1 rows ``[r0:r1)`` for slots ``[q0:q1)`` onto device."""
        q0_i, q1_i, r0_i, r1_i, _, out_shape = _validate_row_strip(
            self.shape, self.sharding, q0, q1, r0, r1, f"{type(self).__name__}.get_row_strip_device",
        )
        if r1_i == r0_i:
            return _zeros_sharded(out_shape, self.dtype, self.sharding)
        mesh = self._mesh_xy if mesh_xy is None else mesh_xy
        full = self.get_device(q0_i, q1_i, mesh_xy=mesh, copy_if_resident=False, agree=agree)
        try:
            out = _slice_q_axis1(full, 0, q1_i - q0_i, r0_i, r1_i - r0_i, mesh)
            return out
        finally:
            if full is not self.raw:
                collectives.release_host_spill(full)

    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]:
        q_i, q1_i = _normalize_q_span(self.n_q, q, int(q) + 1)
        sl = self.get_device(q_i, q1_i, agree=agree)
        tmp = collectives.spill_to_q_host(sl, delete=(sl is not self.raw))
        try:
            return {dev: np.array(buf, copy=True, order="C") for dev, buf in tmp.get_slot_host(0, agree=False).items()}
        finally:
            collectives.release_host_spill(tmp)

    def _refuse_ro(self, *a, **kw) -> None: del a, kw; raise TypeError(f"{type(self).__name__} is read-only")
    put_device = put_subtile = put_host = _refuse_ro
    def materialize_device(self, *, consume: bool = False) -> jax.Array: del consume; return _zeros_sharded(self.shape, self.dtype, self.sharding) if self.n_q == 0 else self.get_device(0, self.n_q)

    @abc.abstractmethod
    def release(self) -> None: ...
    @abc.abstractmethod
    def is_deleted(self) -> bool: ...
    @abc.abstractmethod
    def get_device(self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False, copy_if_resident: bool = False, agree: bool | None = None) -> jax.Array: ...
    @abc.abstractmethod
    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array: ...


# ---------------------------------------------------------------------------
# Concrete backend 1: DeviceQStore (tier="device")
# ---------------------------------------------------------------------------

class DeviceQStore(QStoreBase):
    """Device-resident sharded ``jax.Array`` store (zero-copy full reads, donated writes)."""

    tier: Tier = "device"
    writable: bool = True

    def __init__(self, arr: jax.Array, *, mesh_xy=None) -> None:
        if not isinstance(arr, jax.Array):
            raise TypeError(f"DeviceQStore requires a jax.Array, got {type(arr).__name__}")
        self._arr: jax.Array | None = arr
        self._init_meta(arr.shape, arr.dtype, getattr(arr, "sharding", None), mesh_xy)

    @classmethod
    def later(cls, shape: Sequence[int], dtype, sharding, *, mesh_xy=None) -> "DeviceQStore":
        """A store without an array (``raw`` is None): the first write of all q brings it, any other use makes zeros."""
        self = cls.__new__(cls)
        self._arr, self._unmade = None, True
        self._init_meta(shape, dtype, sharding, mesh_xy)
        return self

    _unmade: bool = False
    raw = property(lambda self: self._arr)
    def is_deleted(self) -> bool: return not self._unmade and (self._arr is None or bool(self._arr.is_deleted()))

    def release(self) -> None:
        self._unmade = False
        if (arr := self._arr) is not None:
            self._arr = None
            collectives.release_host_spill(arr)

    def _require_live(self) -> jax.Array:
        if self._unmade:
            self._arr, self._unmade = _zeros_sharded(self._shape, self._dtype, self._sharding), False
        if self._arr is None or self._arr.is_deleted():
            raise RuntimeError("DeviceQStore has already been released")
        return self._arr

    def get_device(self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False, copy_if_resident: bool = False, agree: bool | None = None) -> jax.Array:
        del consume, agree
        arr, (q0_i, q1_i), mesh = self._require_live(), _normalize_q_span(self.n_q, q0, q1), (mesh_xy if mesh_xy is not None else self._mesh_xy)
        return (copy_q_array(arr, mesh) if copy_if_resident else arr) if (q0_i == 0 and q1_i == self.n_q) else slice_q_span(arr, q0_i, q1_i - q0_i, mesh)

    def get_row_strip_device(
        self, q0: int, r0: int, r1: int, *, q1: int | None = None, mesh_xy=None, agree: bool | None = None,
    ) -> jax.Array:
        del agree
        arr = self._require_live()
        q0_i, q1_i, r0_i, r1_i, _, out_shape = _validate_row_strip(
            self._shape, self._sharding, q0, q1, r0, r1, "DeviceQStore.get_row_strip_device",
        )
        if r1_i == r0_i:
            return _zeros_sharded(out_shape, self._dtype, self._sharding)
        mesh = self._mesh_xy if mesh_xy is None else mesh_xy
        return _slice_q_axis1(arr, q0_i, q1_i - q0_i, r0_i, r1_i - r0_i, mesh)

    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None:
        del writer, overlap
        q0_i, w = int(q0), int(arr.shape[0])
        whole = q0_i == 0 and w == self.n_q and delete and getattr(arr, "sharding", None) == self._sharding
        cur = None if self._unmade and whole else self._require_live()
        if not (0 <= q0_i and q0_i + w <= self.n_q):
            raise IndexError(f"DeviceQStore.put_device [{q0_i}:{q0_i + w}) out of bounds for n_q={self.n_q}")
        if tuple(int(s) for s in arr.shape[1:]) != self._shape[1:]:
            raise ValueError(f"DeviceQStore.put_device tail shape {arr.shape[1:]} != {self._shape[1:]}")
        if np.dtype(arr.dtype) != self._dtype:
            raise ValueError(f"DeviceQStore.put_device dtype {np.dtype(arr.dtype)} != {self._dtype}")
        if arr is cur:
            return
        if whole:
            self._arr, self._unmade = arr, False
            if cur is not None:
                collectives.release_host_spill(cur)
            return
        self._arr = update_q_span(cur, arr, q0_i, self._mesh_xy)
        if delete and arr is not self._arr:
            collectives.release_host_spill(arr)

    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array:
        del consume
        return slice_subtile(self._require_live(), r0, s_mu, c0, s_nu, sharding_out, q_rows=q_rows)

    def put_subtile(self, q0: int, r0: int, c0: int, arr: jax.Array, *, delete: bool = True, rlo: int = 0, rhi: int | None = None, clo: int = 0, chi: int | None = None) -> None:
        self._arr = update_subtile(self._require_live(), arr, q0, r0, c0, rlo=rlo, rhi=rhi, clo=clo, chi=chi)
        if delete and arr is not self._arr:
            collectives.release_host_spill(arr)

    def put_host(self, q: int, slot_map) -> None:
        self._require_live()
        q_i, _ = _normalize_q_span(self.n_q, q, int(q) + 1)
        by_dev = {dev: np.ascontiguousarray(buf, dtype=self._dtype) for dev, buf in (slot_map.items() if isinstance(slot_map, dict) else list(slot_map))}
        ordered = [(dev, by_dev[dev]) for dev in _local_devices_for(self._sharding, self._mesh_xy) if dev in by_dev] or list(by_dev.items())
        self.put_device(q_i, collectives.restore_from_host(collectives.HostSpill((1, *self._shape[1:]), self._sharding, ordered), consume=True), delete=True)

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        arr = self._require_live()
        if consume:
            self._arr = None
        return arr


# ---------------------------------------------------------------------------
# Concrete backends 2 & 3: _SpillQStoreBase, HostQStore, DiskQStore
# ---------------------------------------------------------------------------

class _SpillQStoreBase(QStoreBase):
    """Common implementation for :class:`HostQStore` and :class:`DiskQStore`."""

    writable: bool = True

    def __init__(self, spill, *, mesh_xy=None) -> None:
        self._spill = spill
        self._init_meta(spill.shape, spill.dtype, spill.sharding, mesh_xy)

    raw = property(lambda self: self._spill)
    def _read_target(self): return self._spill
    def is_deleted(self) -> bool: return bool(self._spill.is_deleted())
    def flush(self, *, agree: bool = False) -> None: self._spill.flush(agree=agree)
    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None: self._spill.check_errors(agree=agree, stage=stage)
    def release(self) -> None: collectives.release_host_spill(self._read_target())
    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]: return self._spill.get_slot_host(int(q), agree=agree)
    def put_host(self, q: int, slot_map) -> None: self._spill.put_slot_host(int(q), slot_map)
    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        if self.n_q == 0:
            if self.tier == "disk":
                if consume:
                    _hs._close_disk_spill(self._read_target(), suppress_error=False, agree=True)
                else:
                    self.check_errors(agree=True, stage="q_disk_spill.restore")
            elif consume:
                self.release()
            return _zeros_sharded(self.shape, self.dtype, self.sharding)
        return collectives.restore_any_host_spill(self._read_target(), consume=consume)

    def release_slot(self, q0: int, q1: int | None = None) -> None:
        q0_i = max(0, int(q0))
        if (q1_i := min(self.n_q, (q0_i + 1) if q1 is None else int(q1))) > q0_i:
            collectives.release_q_slice(self._spill, q0_i, q1_i)

    def _consume_rows(self, out, rows: Sequence[int]) -> None:
        jax.block_until_ready(out)
        if getattr(self, "_legacy_host_spill", None) is not None:
            self.release()
        else:
            for q_idx in dict.fromkeys(rows):
                self.release_slot(q_idx, q_idx + 1)

    def get_device(self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False, copy_if_resident: bool = False, agree: bool | None = None) -> jax.Array:
        del mesh_xy, copy_if_resident
        q0_i, q1_i = _normalize_q_span(self.n_q, q0, q1)
        eff_agree = (self.tier == "disk") if agree is None else bool(agree)
        out = collectives.slice_host_spill(self._read_target(), q0_i, q1_i, agree=True) if eff_agree else collectives.slice_host_spill(self._read_target(), q0_i, q1_i)
        if consume:
            try:
                jax.block_until_ready(out)
                self.release_slot(q0_i, q1_i)
            except BaseException:
                collectives.release_host_spill(out)
                raise
        return out

    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None:
        if writer is not None:
            writer.submit(self if isinstance(writer, AsyncQStoreWriter) else self._spill, q0, arr, delete=delete, overlap=overlap)
        else:
            collectives.write_q_host_slice(self._spill, q0, arr, delete=delete)

    def _get_subtile_3d(self, spill_3d, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, consume: bool = False) -> jax.Array:
        out_spec = getattr(sharding_out, "spec", None) if sharding_out is not None else None
        want_4d = bool(out_spec is not None and len(out_spec) == 4)
        sh_4d = sharding_out if want_4d else _sharding_shift_4d(sharding_out or self._sharding, self._mesh_xy, to_4d=True)
        arr_4d = collectives.stream_q_host_subtile_4d(spill_3d, r0, s_mu, c0, s_nu, sh_4d, consume=consume)
        return arr_4d if want_4d else _reshape_lead_axis0(arr_4d, sharding_out or self._sharding, expand=False)

    def _get_subtile_4d(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array:
        r0_i, sm_i, c0_i, sn_i, _ = _validate_subtile_window(self._shape, self._sharding, r0, s_mu, c0, s_nu, "get_subtile")
        rows = list(range(self.n_q)) if q_rows is None else list(_normalize_row_indices(self.n_q, q_rows))
        sh_out = sharding_out if sharding_out is not None else self._sharding
        mesh, (_, tail) = _resolve_mesh(sh_out, self._mesh_xy), _subtile_tail_shape(self._shape, sh_out, self._mesh_xy, sm_i, sn_i)
        out_shape = (len(rows), int(self._shape[1]), *tail)
        if not rows or sm_i == 0 or sn_i == 0:
            out = _zeros_sharded(out_shape, self._dtype, sh_out)
            if consume and rows:
                self._consume_rows(out, rows)
            return out
        loc_devices, row_shape = _local_devices_for(sh_out, mesh), (1, int(self._shape[1]), *tail)
        slot_gen = (sm for _, (sm,) in collectives.iter_q_spill_slots(self._spill, q_indices=rows, flush_in=True, agree=True))
        out = _stream_rows_into_buffer(
            slot_gen,
            lambda sm: collectives.restore_from_host(collectives.HostSpill(row_shape, sh_out, [(d, np.ascontiguousarray(sm[d][:, :, r0_i : r0_i + sm_i, c0_i : c0_i + sn_i])) for d in loc_devices]), consume=True),
            out_shape, self._dtype, sh_out, mesh,
        )
        if consume:
            self._consume_rows(out, rows)
        return out

    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array:
        if self.ndim == 3:
            if q_rows is not None:
                if not (rows := _normalize_row_indices(self.n_q, q_rows)):
                    return _empty_subtile(self._shape, self._dtype, sharding_out, self._sharding, self._mesh_xy, s_mu, s_nu)
                out = self._get_subtile_3d(collectives.view_q_spill_rows(self._read_target(), list(rows)), r0, s_mu, c0, s_nu, sharding_out, consume=False)
                if consume:
                    self._consume_rows(out, rows)
                return out
            out = self._get_subtile_3d(self._spill, r0, s_mu, c0, s_nu, sharding_out, consume=consume)
            if consume and getattr(self, "_legacy_host_spill", None) is not None:
                jax.block_until_ready(out)
                self.release()
            return out
        if self.ndim == 4:
            return self._get_subtile_4d(r0, s_mu, c0, s_nu, sharding_out, q_rows=q_rows, consume=consume)
        raise ValueError(f"get_subtile supports 3D and 4D stores; got shape={self._shape}")

    def _put_subtile_host_slots(self, q0: int, r0: int, c0: int, arr: jax.Array, *, delete: bool, rlo: int, rhi, clo: int, chi, agree: bool = True) -> None:
        q0_i, nq_sub, rlo_i, rhi_i, clo_i, chi_i, dr0, dr1, dc0, dc1, loc_dst = _validate_put_subtile(self._shape, self._sharding, arr, q0, r0, c0, rlo, rhi, clo, chi, "put_subtile")
        if nq_sub == 0 or rhi_i == rlo_i or chi_i == clo_i:
            if delete:
                collectives.release_host_spill(arr)
            return
        slot_shape, has_valid, tmp = (1, *loc_dst[1:]), getattr(self._spill, "slot_valid", None), collectives.spill_to_q_host(arr, delete=delete)
        try:
            for iq in range(nq_sub):
                q_idx, src_slot = q0_i + iq, tmp.get_slot_host(iq, agree=False)
                if (not callable(has_valid)) or has_valid(q_idx):
                    dst_slot = self.get_host(q_idx, agree=agree)
                else:
                    self.check_errors(agree=agree, stage="q_disk_spill.read")
                    dst_slot = {}
                out_slot: dict[Any, np.ndarray] = {}
                for dev, src_buf in src_slot.items():
                    buf = dst_slot.get(dev)
                    buf = np.zeros(slot_shape, dtype=self._dtype, order="C") if buf is None else (buf if buf.flags.writeable else np.array(buf, copy=True, order="C"))
                    buf[..., dr0:dr1, dc0:dc1] = src_buf[..., rlo_i:rhi_i, clo_i:chi_i]
                    out_slot[dev] = buf
                self.put_host(q_idx, out_slot)
        finally:
            collectives.release_host_spill(tmp)

    def put_subtile(self, q0: int, r0: int, c0: int, arr: jax.Array, *, delete: bool = True, rlo: int = 0, rhi: int | None = None, clo: int = 0, chi: int | None = None) -> None:
        if self.ndim == 4 or getattr(self, "_legacy_host_spill", None) is not None:
            self._put_subtile_host_slots(q0, r0, c0, arr, delete=delete, rlo=rlo, rhi=rhi, clo=clo, chi=chi)
        elif self.ndim == 3:
            loc_sub = _local_shard_shape(tuple(int(s) for s in arr.shape), getattr(arr, "sharding", None))
            collectives.write_q_host_subtile(self._spill, arr, int(r0), int(rlo), (int(loc_sub[1]) if rhi is None else int(rhi)),
                                             int(c0), int(clo), (int(loc_sub[2]) if chi is None else int(chi)), q0=int(q0), delete=bool(delete))
        else:
            raise ValueError(f"put_subtile supports 3D and 4D stores; got shape={self._shape}")


class HostQStore(_SpillQStoreBase):
    """RAM-backed store wrapping :class:`QHostSpill`, :class:`HostSpill`, or ``_HostSpillQView``."""

    tier: Tier = "host"

    def __init__(self, spill, *, mesh_xy=None, readonly_ok: bool = False) -> None:
        self._legacy_host_spill: collectives.HostSpill | None = None
        if isinstance(spill, collectives.HostSpill):
            self._legacy_host_spill, spill = spill, collectives._HostSpillQView(spill)
        elif isinstance(spill, collectives._HostSpillQView):
            self._legacy_host_spill = spill._host_spill
        elif not isinstance(spill, collectives.QHostSpill):
            raise TypeError(f"HostQStore requires QHostSpill, HostSpill, or _HostSpillQView; got {type(spill).__name__}")
        elif readonly_ok:
            spill.readonly_ok = True
        super().__init__(spill, mesh_xy=mesh_xy)

    q_shards = property(lambda self: getattr(self._spill, "q_shards", None))
    def _read_target(self): return self._legacy_host_spill if self._legacy_host_spill is not None else self._spill

    @property
    def readonly_ok(self) -> bool:
        return bool(getattr(self._spill, "readonly_ok", False))

    @readonly_ok.setter
    def readonly_ok(self, value: bool) -> None:
        if hasattr(self._spill, "readonly_ok"):
            self._spill.readonly_ok = bool(value)

    @staticmethod
    def combine_slots_to_device(
        slot_maps_by_q: Sequence[Sequence[dict[Any, np.ndarray] | None]],
        weights_matrix,
        *,
        global_shape: tuple[int, ...],
        out_dtype,
        sharding,
        max_workers: int | None = None,
    ) -> list[jax.Array]:
        """Compute host-RAM linear combinations across threads and restore each result once."""
        return _hs.combine_q_host_slots_to_device(
            slot_maps_by_q, weights_matrix, global_shape=global_shape,
            out_dtype=out_dtype, sharding=sharding, max_workers=max_workers,
        )

    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None:
        if self._legacy_host_spill is None:
            return super().put_device(q0, arr, delete=delete, writer=writer, overlap=overlap)
        tmp = collectives.spill_to_q_host(arr, delete=delete)
        try:
            for iq in range(int(arr.shape[0])):
                self._spill.put_slot_host(int(q0) + iq, tmp.get_slot_host(iq, agree=False))
        finally:
            collectives.release_host_spill(tmp)

    def host_resident_bytes(self) -> int:
        if self.is_deleted():
            return 0
        if self._legacy_host_spill is not None:
            return sum(int(getattr(buf, "nbytes", 0)) for _, buf in self._legacy_host_spill.shards if buf is not None)
        return int(collectives.q_host_spill_nbytes(self._spill))

    def get_row_strip_device(
        self, q0: int, r0: int, r1: int, *, q1: int | None = None, mesh_xy=None, agree: bool | None = None,
    ) -> jax.Array:
        del agree
        q0_i, q1_i, r0_i, r1_i, loc, out_shape = _validate_row_strip(
            self._shape, self._sharding, q0, q1, r0, r1, "HostQStore.get_row_strip_device",
        )
        if r1_i == r0_i:
            return _zeros_sharded(out_shape, self._dtype, self._sharding)
        nq_out, h = q1_i - q0_i, r1_i - r0_i
        mesh = self._mesh_xy if mesh_xy is None else mesh_xy
        loc_devs = _local_devices_for(self._sharding, mesh)
        itemsize = int(self._dtype.itemsize)
        row_stride_b = int(math.prod(int(s) for s in loc[2:])) * itemsize
        total_per_dev = nq_out * h * row_stride_b
        cap = _hs._live_pinned_burst_cap()
        if mesh is None or _hs._coll_attr("_is_cpu_devices", _hs._is_cpu_devices)(loc_devs) or total_per_dev <= cap:
            if nq_out == 1:
                slot = self._spill.get_slot_host(q0_i, agree=False)
                pairs = [(d, np.ascontiguousarray(slot[d][:, r0_i:r1_i])) for d in loc_devs]
            else:
                cats = {d: np.empty((nq_out, h, *loc[2:]), dtype=self._dtype, order="C") for d in loc_devs}
                for out_i, q_i in enumerate(range(q0_i, q1_i)):
                    slot = self._spill.get_slot_host(q_i, agree=False)
                    for d in loc_devs:
                        collectives._parallel_copy_2d(cats[d][out_i : out_i + 1], slot[d][:, r0_i:r1_i])
                pairs = [(d, cats[d]) for d in loc_devs]
            return collectives.put_local_device_shards(out_shape, self._sharding, pairs)
        out0 = _zeros_sharded(out_shape, self._dtype, self._sharding)
        upd_fn = _hs._get_stream_restore_strip_fn(mesh, self._sharding, ndim=self.ndim, q_axis=0, row_axis=1)
        strip_cap = _hs._double_buf_strip_cap(cap)
        sr = max(1, min(h, strip_cap // max(1, row_stride_b)))
        raw_spec = getattr(self._sharding, "spec", None)
        ax1_fac = _spec_axis_factor(mesh, P(*raw_spec) if raw_spec is not None else _spec_from_sharding(self._sharding), 1)
        with _hs._DoubleBufferedH2DPipeline(out0, pipeline=True) as pipe:
            for out_i, q_i in enumerate(range(q0_i, q1_i)):
                slot = self._spill.get_slot_host(q_i, agree=False)
                q_dev = _rep_dev(mesh, np.int32(out_i))
                for rr in range(0, h, sr):
                    bh = min(sr, h - rr)
                    r_dev = _rep_dev(mesh, np.int32(rr))
                    pipe.stage_and_submit(
                        loc_devs, lambda d, _s=slot, _a=r0_i + rr, _b=r0_i + rr + bh: _s[d][:, _a:_b],
                        self._dtype, (1, ax1_fac * bh, *self._shape[2:]), self._sharding,
                        lambda dst, st, _q=q_dev, _r=r_dev: upd_fn(dst, st, _q, _r),
                    )
            return pipe.out


class DiskQStore(_SpillQStoreBase):
    """POSIX scratch-backed store wrapping :class:`file_io.slab_io.QDiskSpill` (``host_resident_bytes() -> 0``)."""

    tier: Tier = "disk"

    def __init__(self, spill, *, mesh_xy=None) -> None:
        if not collectives.is_disk_spill(spill):
            raise TypeError(f"DiskQStore requires a QDiskSpill, got {type(spill).__name__}")
        if isinstance(spill, collectives.QDiskSpillRowView):
            raise TypeError("Pass backing QDiskSpill and use .select_rows(...) or wrap_q_store(...)")
        super().__init__(spill, mesh_xy=mesh_xy)

    scratch_dir = property(lambda self: getattr(self._spill, "scratch_dir", None))

    def get_row_strip_device(
        self, q0: int, r0: int, r1: int, *, q1: int | None = None, mesh_xy=None, agree: bool | None = None,
    ) -> jax.Array:
        """Read ONLY axis-1 rows ``[r0:r1)`` of slots ``[q0:q1)`` via rank-local POSIX row-strip I/O."""
        q0_i, q1_i, r0_i, r1_i, loc, out_shape = _validate_row_strip(
            self._shape, self._sharding, q0, q1, r0, r1, "DiskQStore.get_row_strip_device",
        )
        eff_agree = True if agree is None else bool(agree)
        if r1_i == r0_i:
            if eff_agree:
                self.check_errors(agree=True, stage="q_disk_spill.read_row_strip")
            return _zeros_sharded(out_shape, self._dtype, self._sharding)
        nq_out, h = q1_i - q0_i, r1_i - r0_i
        mesh = self._mesh_xy if mesh_xy is None else mesh_xy
        loc_devs = list(self._spill.local_devices)
        n_loc = max(1, len(loc_devs))
        itemsize = int(self._dtype.itemsize)
        row_stride_b = int(math.prod(int(s) for s in loc[2:])) * itemsize
        eff_cap = min(_hs._live_pinned_burst_cap(), int(self._spill.max_stage_bytes))
        total_bytes = nq_out * h * row_stride_b * n_loc

        def _body():
            if mesh is None or total_bytes <= eff_cap:
                if nq_out == 1:
                    smap = self._spill.get_row_strip_sync(q0_i, r0_i, r1_i, dontneed=True, agree=False)
                    pairs = [(d, smap[d]) for d in loc_devs]
                else:
                    cats = {d: np.empty((nq_out, h, *loc[2:]), dtype=self._dtype, order="C") for d in loc_devs}
                    for out_i, q_i in enumerate(range(q0_i, q1_i)):
                        smap = self._spill.get_row_strip_sync(q_i, r0_i, r1_i, dontneed=True, agree=False)
                        for d in loc_devs:
                            collectives._parallel_copy_2d(cats[d][out_i : out_i + 1], smap[d])
                    pairs = [(d, cats[d]) for d in loc_devs]
                return collectives.put_local_device_shards(out_shape, self._sharding, pairs)
            out0 = _zeros_sharded(out_shape, self._dtype, self._sharding)
            upd_fn = _hs._get_stream_restore_strip_fn(mesh, self._sharding, ndim=self.ndim, q_axis=0, row_axis=1)
            dev_strip_cap = max(row_stride_b, _hs._double_buf_strip_cap(eff_cap) // n_loc)
            sr = max(1, min(h, dev_strip_cap // max(1, row_stride_b)))
            raw_spec = getattr(self._sharding, "spec", None)
            ax1_fac = _spec_axis_factor(mesh, P(*raw_spec) if raw_spec is not None else _spec_from_sharding(self._sharding), 1)
            with _hs._DoubleBufferedH2DPipeline(out0, pipeline=True) as pipe:
                for out_i, q_i in enumerate(range(q0_i, q1_i)):
                    q_dev = _rep_dev(mesh, np.int32(out_i))
                    for rr in range(0, h, sr):
                        bh = min(sr, h - rr)
                        smap = self._spill.get_row_strip_sync(q_i, r0_i + rr, r0_i + rr + bh, dontneed=True, agree=False)
                        r_dev = _rep_dev(mesh, np.int32(rr))
                        s_dev = collectives.put_local_device_shards(
                            (1, ax1_fac * bh, *self._shape[2:]), self._sharding, [(d, smap[d]) for d in loc_devs],
                        )
                        pipe.submit(s_dev, lambda dst, _s=s_dev, _q=q_dev, _r=r_dev: upd_fn(dst, _s, _q, _r))
                return pipe.out

        return _hs._run_agreed_disk_read(self._spill, "read_row_strip", "q_disk_spill.read_row_strip", _body) if eff_agree else _body()

    def _get_subtile_4d(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array:
        """Bounded row-strip 4D subtile read from ``QDiskSpill`` (never loads full 4D slots into host RAM)."""
        r0_i, sm_i, c0_i, sn_i, loc = _validate_subtile_window(self._shape, self._sharding, r0, s_mu, c0, s_nu, "get_subtile")
        rows = list(range(self.n_q)) if q_rows is None else list(_normalize_row_indices(self.n_q, q_rows))
        sh_out = sharding_out if sharding_out is not None else self._sharding
        mesh, (_, tail) = _resolve_mesh(sh_out, self._mesh_xy), _subtile_tail_shape(self._shape, sh_out, self._mesh_xy, sm_i, sn_i)
        raw_in_spec = getattr(self._sharding, "spec", None)
        spec_in = P(*raw_in_spec) if raw_in_spec is not None else _spec_from_sharding(self._sharding)
        if _spec_axis_factor(self._mesh_xy, spec_in, 1) != 1:
            raise ValueError(
                f"DiskQStore._get_subtile_4d requires unsharded axis 1, got sharding={self._sharding!r}"
            )
        n_p, mu_loc, nu_loc = int(self._shape[1]), int(loc[2]), int(loc[3])
        out_shape = (len(rows), n_p, *tail)
        if not rows or sm_i == 0 or sn_i == 0:
            out = _zeros_sharded(out_shape, self._dtype, sh_out)
            if consume and rows:
                self._consume_rows(out, rows)
            return out
        self._spill.flush(agree=True)
        loc_devices = _local_devices_for(sh_out, mesh)
        n_loc = max(1, len(loc_devices))
        itemsize = int(self._dtype.itemsize)
        row_bytes = nu_loc * itemsize
        p_stride = mu_loc * row_bytes
        eff_cap = min(_hs._live_pinned_burst_cap(), int(self._spill.max_stage_bytes))
        dev_strip_cap = max(row_bytes, _hs._double_buf_strip_cap(eff_cap) // n_loc)
        read_rows = max(1, min(sm_i, dev_strip_cap // max(1, row_bytes)))
        strip_dontneed = bool(c0_i == 0 and c0_i + sn_i == nu_loc)
        disk_tasks = [
            ((out_i, p_i, rr, min(read_rows, sm_i - rr)), src_q, p_i * p_stride + (r0_i + rr) * row_bytes, (1, 1, min(read_rows, sm_i - rr), nu_loc))
            for out_i, src_q in enumerate(rows)
            for p_i in range(n_p)
            for rr in range(0, sm_i, read_rows)
        ]
        use_cpu_fast = (
            (mesh is None or _hs._coll_attr("_is_cpu_devices", _hs._is_cpu_devices)(loc_devices))
            and (len(rows) * n_p * sm_i * sn_i * itemsize * n_loc <= eff_cap)
        )

        def _body():
            if use_cpu_fast:
                cats = {d: np.empty((len(rows), n_p, sm_i, sn_i), dtype=self._dtype, order="C") for d in loc_devices}
                with _hs._open_disk_strip_reader(self._spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed, agree=False) as strips:
                    for (out_i, p_i, rr, h), buf_map in strips:
                        for d in loc_devices:
                            collectives._parallel_copy_2d(
                                cats[d][out_i, p_i, rr : rr + h, :],
                                buf_map[d][0, 0, :, c0_i : c0_i + sn_i],
                            )
                return collectives.put_local_device_shards(out_shape, sh_out, [(d, cats[d]) for d in loc_devices])

            out0 = _zeros_sharded(out_shape, self._dtype, sh_out)
            raw_spec = getattr(sh_out, "spec", None)
            spec_eff = P(*raw_spec) if raw_spec is not None else _spec_from_sharding(sh_out)
            px_out = _spec_axis_factor(mesh, spec_eff, 2)
            py_out = _spec_axis_factor(mesh, spec_eff, 3)
            if mesh is not None:
                upd_4d_fn = _hs._get_stream_restore_axes_fn(mesh, sh_out, ndim=4, axes=(0, 1, 2, 3))
                _put_idx = lambda v: _rep_dev(mesh, np.int32(v))
            else:
                def _upd_plain(dst, st, qi, pi, ri, ci):
                    return jax.lax.dynamic_update_slice(dst, st, (qi, pi, ri, ci))
                upd_4d_fn = _upd_plain
                _put_idx = lambda v: np.int32(v)
            col_chunk = max(1, min(sn_i, dev_strip_cap // max(1, itemsize)))
            with _hs._DoubleBufferedH2DPipeline(out0, pipeline=True) as pipe:
                with _hs._open_disk_strip_reader(self._spill, disk_tasks, stage="q_disk_spill.subtile_4d", dontneed=strip_dontneed, agree=False) as strips:
                    for (out_i, p_i, rr, h), buf_map in strips:
                        q_dev, p_dev, r_dev = _put_idx(out_i), _put_idx(p_i), _put_idx(rr)
                        sc = sn_i if (h * sn_i * itemsize <= dev_strip_cap) else col_chunk
                        for cr in range(0, sn_i, sc):
                            w = min(sc, sn_i - cr)
                            c_dev = _put_idx(cr)
                            pipe.stage_and_submit(
                                loc_devices,
                                lambda d, _bm=buf_map, _a=c0_i + cr, _b=c0_i + cr + w: _bm[d][:, :, :, _a:_b],
                                self._dtype, (1, 1, px_out * h, py_out * w), sh_out,
                                lambda dst, st, _q=q_dev, _p=p_dev, _r=r_dev, _c=c_dev: upd_4d_fn(dst, st, _q, _p, _r, _c),
                            )
                return pipe.out

        out = _hs._run_agreed_disk_read(self._spill, "subtile_4d", "q_disk_spill.subtile_4d", _body)
        if consume:
            self._consume_rows(out, rows)
        return out

    def prefetch(self, q: int | Sequence[int]) -> None:
        if self.is_deleted():
            return
        if isinstance(q, (int, np.integer)):
            self._spill.prefetch(int(q))
            return
        if not (qs := [int(x) for x in q]):
            return
        if len(qs) > 1:
            scratch, stride = getattr(self._spill, "_scratch", None), int(getattr(self._spill, "slot_stride_bytes", 0) or 0)
            if scratch is not None and stride > 0 and hasattr(scratch, "advise_willneed") and not getattr(scratch, "closed", False) and getattr(scratch, "fd", None) is not None:
                sv_fn, sv_arr = getattr(self._spill, "slot_valid", None), getattr(self._spill, "_slot_valid", None)
                ranges = tuple((q_i * stride, stride) for q_i in qs[1:] if 0 <= q_i < self.n_q and (sv_fn(q_i) if callable(sv_fn) else (bool(sv_arr[q_i]) if sv_arr is not None else True)))
                if ranges:
                    scratch.advise_willneed(ranges, max_bytes=int(collectives.PINNED_BURST_FLUSH_BYTES))
        self._spill.prefetch(qs[0])


# ---------------------------------------------------------------------------
# Concrete backend 4: Hdf5ReadOnlyQStore (tier="disk", writable=False)
# ---------------------------------------------------------------------------

class Hdf5ReadOnlyQStore(QStoreBase):
    """Read-only HDF5-backed store duck-typed on ``DiskVStaticSource``-like sources (zero L1 imports)."""

    tier: Tier = "disk"
    writable: bool = False

    def __init__(self, source, *, mesh_xy=None) -> None:
        self._source, sh = source, getattr(source, "sharding", None)
        mesh, shape_t = _resolve_mesh(sh, mesh_xy if mesh_xy is not None else getattr(source, "mesh_xy", None)), tuple(int(s) for s in source.shape)
        if sh is None and mesh is not None:
            sh = NamedSharding(mesh, _FACE_SPEC_3D if len(shape_t) == 3 else (_FACE_SPEC_4D if len(shape_t) == 4 else P()))
        self._init_meta(shape_t, source.dtype, sh, mesh)

    raw, scratch_dir = property(lambda self: self._source), property(lambda self: getattr(self._source, "scratch_dir", None))
    def is_deleted(self) -> bool: return bool(fn()) if callable(fn := getattr(self._source, "is_deleted", None)) else False
    def open_session(self, q_order: Sequence[int] | None = None): return fn(q_order=q_order) if callable(fn := getattr(self._source, "open_session", None)) else contextlib.nullcontext(self)
    def release(self) -> None:
        if callable(fn := (getattr(self._source, "release", None) or getattr(self._source, "delete", None))):
            fn()
    def prefetch(self, q: int | Sequence[int]) -> None:
        if callable(fn := getattr(self._source, "prefetch", None)) and (qs := ([int(q)] if isinstance(q, (int, np.integer)) else [int(x) for x in q])):
            fn(qs[0])

    def _read_one_q(self, q_idx: int, mesh_xy=None) -> jax.Array:
        src, q_i, mesh = self._source, int(q_idx), (mesh_xy if mesh_xy is not None else self._mesh_xy)
        for name, args in (("read_1q_3d", (q_i, self._sharding)), ("read_q", (q_i,)), ("read_1q", (q_i, mesh)), ("read_q_span", (q_i, q_i + 1, mesh))):
            if hasattr(src, name):
                arr = getattr(src, name)(*args)
                return _reshape_lead_axis0(arr, self._sharding, expand=True) if int(arr.ndim) == self.ndim - 1 else arr
        raise TypeError(f"Hdf5ReadOnlyQStore source {type(src).__name__} lacks a q-read method")

    def get_device(self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False, copy_if_resident: bool = False, agree: bool | None = None) -> jax.Array:
        del consume, copy_if_resident, agree
        (q0_i, q1_i), mesh = _normalize_q_span(self.n_q, q0, q1), (mesh_xy if mesh_xy is not None else self._mesh_xy)
        if hasattr(self._source, "read_q_span"):
            return self._source.read_q_span(q0_i, q1_i, mesh)
        if q1_i - q0_i == 1:
            return self._read_one_q(q0_i, mesh)
        return _stream_rows_into_buffer(range(q0_i, q1_i), lambda q_i: self._read_one_q(q_i, mesh), (q1_i - q0_i, *self._shape[1:]), self._dtype, self._sharding, mesh)

    def _read_subtile_from_source(self, src, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out) -> jax.Array:
        out_spec = getattr(sharding_out, "spec", None) if sharding_out is not None else None
        want_4d = bool(self.ndim == 3 and out_spec is not None and len(out_spec) == 4)
        sh_3d = _sharding_shift_4d(sharding_out, self._mesh_xy, to_4d=False) if want_4d else (sharding_out or self._sharding)
        if hasattr(src, "read_subtile_3d") or hasattr(src, "read_subtile_2d"):
            arr = (src.read_subtile_3d(int(r0), int(s_mu), int(c0), int(s_nu), sh_3d) if hasattr(src, "read_subtile_3d")
                   else src.read_subtile_2d(int(r0), int(s_mu), int(c0), int(s_nu), sharding_out or self._sharding))
            if want_4d and int(arr.ndim) == 3:
                return _reshape_lead_axis0(arr, sharding_out, expand=True)
            if (not want_4d) and self.ndim == 3 and int(arr.ndim) == 4 and int(arr.shape[0]) == 1:
                return _reshape_lead_axis0(arr, sh_3d, expand=False)
            return arr
        full = Hdf5ReadOnlyQStore(src, mesh_xy=self._mesh_xy).materialize_device()
        try:
            return slice_subtile(full, r0, s_mu, c0, s_nu, sharding_out)
        finally:
            collectives.release_host_spill(full)

    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array:
        del consume
        if q_rows is None:
            return self._read_subtile_from_source(self._source, r0, s_mu, c0, s_nu, sharding_out)
        if not (rows := _normalize_row_indices(self.n_q, q_rows)):
            return _empty_subtile(self._shape, self._dtype, sharding_out, self._sharding, self._mesh_xy, s_mu, s_nu)
        if hasattr(self._source, "select_rows"):
            return self._read_subtile_from_source(self._source.select_rows(list(rows)), r0, s_mu, c0, s_nu, sharding_out)
        sh_part = (_sharding_shift_4d(sharding_out, self._mesh_xy, to_4d=False) if self.ndim == 3 else sharding_out) or self._sharding
        _, tail = _subtile_tail_shape(self._shape, sh_part, self._mesh_xy, s_mu, s_nu)
        sub_shape = (len(rows), int(self._shape[1]), *tail) if self.ndim == 4 else (len(rows), *tail)

        def _fetch_sub(r: int):
            one, sub = self._read_one_q(r), None
            try:
                sub = slice_subtile(one, r0, s_mu, c0, s_nu, sh_part)
                return sub
            finally:
                if sub is not one:
                    collectives.release_host_spill(one)

        merged = _stream_rows_into_buffer(rows, _fetch_sub, sub_shape, self._dtype, sh_part, self._mesh_xy)
        out_spec = getattr(sharding_out, "spec", None) if sharding_out is not None else None
        return _reshape_lead_axis0(merged, sharding_out, expand=True) if (self.ndim == 3 and out_spec is not None and len(out_spec) == 4) else merged

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        del consume
        return fn() if callable(fn := getattr(self._source, "materialize_device", None)) else super().materialize_device()


# ---------------------------------------------------------------------------
# Unified zero-copy QStoreRowView across all 4 backends
# ---------------------------------------------------------------------------

def _base_prop(attr: str): return property(lambda self: getattr(self._base, attr))


class QStoreRowView(QStoreBase):
    """Zero-copy read-only row-subset view over any :class:`QStoreBase` (flattens nested views)."""

    writable: bool = False

    def __init__(self, base: QStoreBase, rows: Sequence[int]) -> None:
        norm = _normalize_row_indices(base.n_q, rows)
        self._base, self._rows = (base._base, tuple(base._rows[r] for r in norm)) if isinstance(base, QStoreRowView) else (base, norm)
        self._shape = (len(self._rows), *self._base.shape[1:])

    tier, dtype, sharding, mesh_xy, raw, scratch_dir = (_base_prop(k) for k in ("tier", "dtype", "sharding", "mesh_xy", "raw", "scratch_dir"))
    rows, backing = property(lambda self: self._rows), property(lambda self: self._base)

    def is_deleted(self) -> bool: return self._base.is_deleted()
    def flush(self, *, agree: bool = False) -> None: self._base.flush(agree=agree)
    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None: self._base.check_errors(agree=agree, stage=stage)
    def release(self) -> None: return  # non-owning view
    def open_session(self, q_order: Sequence[int] | None = None): return self._base.open_session(q_order=self._rows if q_order is None else [self._rows[int(q)] for q in q_order])

    def prefetch(self, q: int | Sequence[int]) -> None:
        if isinstance(q, (int, np.integer)):
            if 0 <= int(q) < len(self._rows):
                self._base.prefetch(self._rows[int(q)])
        elif (mapped := [self._rows[int(i)] for i in q if 0 <= int(i) < len(self._rows)]):
            self._base.prefetch(mapped)

    def get_device(self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False, copy_if_resident: bool = False, agree: bool | None = None) -> jax.Array:
        del consume
        q0_i, q1_i = _normalize_q_span(self.n_q, q0, q1)
        sub_rows, mesh = self._rows[q0_i:q1_i], (mesh_xy if mesh_xy is not None else self._base.mesh_xy)
        eff_agree = (self.tier == "disk") if agree is None else bool(agree)
        if isinstance(self._base, DeviceQStore):
            arr = self._base._require_live()
            return arr if ((not copy_if_resident) and sub_rows == tuple(range(self._base.n_q))) else take_q_rows(arr, sub_rows, mesh)
        if len(sub_rows) == 1 or sub_rows == tuple(range(sub_rows[0], sub_rows[0] + len(sub_rows))):
            return self._base.get_device(sub_rows[0], sub_rows[-1] + 1, mesh_xy=mesh, copy_if_resident=copy_if_resident, agree=eff_agree)
        if isinstance(self._base, PackedHermitianQStore):
            # Stream PACKED rows inside the agreed disk boundary (zero NCCL collectives during
            # disk I/O), then run unpack_hermitian_face_program ONCE after all ranks agree!
            from common.hermitian_pack import unpack_hermitian_face_program

            packed_base = self._base._base
            p = int(mesh.shape["x"]) if (mesh is not None and "x" in mesh.shape) else 1
            packed_agree = True if (self.tier == "disk" and p >= 2) else eff_agree
            disk_agree = bool(packed_agree and collectives.is_disk_spill(packed_base.raw))
            packed_shape = (len(sub_rows), *self._base.pack_shape)

            def _stream_packed():
                return _stream_rows_into_buffer(
                    sub_rows,
                    lambda r: packed_base.get_device(r, r + 1, mesh_xy=mesh, agree=(False if disk_agree else packed_agree)),
                    packed_shape, self.dtype, packed_base.sharding, mesh, owned_check=packed_base.raw,
                )

            packed_arr = (
                _hs._run_agreed_disk_read(packed_base.raw, "slice", "q_disk_spill.slice", _stream_packed)
                if disk_agree else _stream_packed()
            )
            try:
                return unpack_hermitian_face_program(mesh)(packed_arr)
            finally:
                if packed_arr is not packed_base.raw:
                    collectives.release_host_spill(packed_arr)
        out_shape, disk_agree = (len(sub_rows), *self._shape[1:]), bool(eff_agree and collectives.is_disk_spill(self._base.raw))

        def _stream():
            return _stream_rows_into_buffer(
                sub_rows, lambda r: self._base.get_device(r, r + 1, mesh_xy=mesh, agree=(False if disk_agree else eff_agree)),
                out_shape, self.dtype, self.sharding, mesh, owned_check=self._base.raw,
            )

        return _hs._run_agreed_disk_read(self._base.raw, "slice", "q_disk_spill.slice", _stream) if disk_agree else _stream()

    def get_row_strip_device(
        self, q0: int, r0: int, r1: int, *, q1: int | None = None, mesh_xy=None, agree: bool | None = None,
    ) -> jax.Array:
        q0_i, q1_i, r0_i, r1_i, _, out_shape = _validate_row_strip(
            self._shape, self.sharding, q0, q1, r0, r1, "QStoreRowView.get_row_strip_device",
        )
        sub_rows = self._rows[q0_i:q1_i]
        mesh = self._base.mesh_xy if mesh_xy is None else mesh_xy
        eff_agree = (self.tier == "disk") if agree is None else bool(agree)
        if r1_i == r0_i:
            if eff_agree and collectives.is_disk_spill(self._base.raw):
                self._base.check_errors(agree=True, stage="q_disk_spill.read_row_strip")
            return _zeros_sharded(out_shape, self.dtype, self.sharding)
        if isinstance(self._base, PackedHermitianQStore):
            # Read packed rows under agreed disk boundary + unpack once via get_device, then slice axis 1.
            full = self.get_device(q0_i, q1_i, mesh_xy=mesh, copy_if_resident=False, agree=eff_agree)
            try:
                return _slice_q_axis1(full, 0, q1_i - q0_i, r0_i, r1_i - r0_i, mesh)
            finally:
                if full is not self._base.raw:
                    collectives.release_host_spill(full)
        if len(sub_rows) == 1 or sub_rows == tuple(range(sub_rows[0], sub_rows[0] + len(sub_rows))):
            return self._base.get_row_strip_device(
                sub_rows[0], r0_i, r1_i, q1=sub_rows[-1] + 1, mesh_xy=mesh, agree=eff_agree,
            )
        disk_agree = bool(eff_agree and collectives.is_disk_spill(self._base.raw))

        def _stream():
            return _stream_rows_into_buffer(
                sub_rows,
                lambda r: self._base.get_row_strip_device(r, r0_i, r1_i, mesh_xy=mesh, agree=(False if disk_agree else eff_agree)),
                out_shape, self.dtype, self.sharding, mesh, owned_check=self._base.raw,
            )

        return _hs._run_agreed_disk_read(self._base.raw, "read_row_strip", "q_disk_spill.read_row_strip", _stream) if disk_agree else _stream()

    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array:
        del consume
        return self._base.get_subtile(r0, s_mu, c0, s_nu, sharding_out, q_rows=(self._rows if q_rows is None else tuple(self._rows[r] for r in _normalize_row_indices(self.n_q, q_rows))), consume=False)

    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]:
        return self._base.get_host(self._rows[_normalize_q_span(self.n_q, q, int(q) + 1)[0]], agree=agree)

    def host_resident_bytes(self) -> int:
        if self._base.tier != "host" or self._base.is_deleted():
            return 0
        if isinstance(self._base, HostQStore) and self._base._legacy_host_spill is None:
            q_shards = self._base._spill.q_shards
            return sum(int(getattr(b, "nbytes", 0)) for b_q in dict.fromkeys(self._rows) if q_shards[b_q] is not None for b in q_shards[b_q].values())
        return self._base.host_resident_bytes()


# ---------------------------------------------------------------------------
# PackedHermitianQStore: writable L3 Hermitian mirror-half wrapper over any QStoreBase
# ---------------------------------------------------------------------------

def _infer_hermitian_n_mu(pack_shape: tuple[int, int], mesh) -> int:
    from common.hermitian_pack import hermitian_pack_shape

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py or px <= 0:
        raise ValueError(f"PackedHermitianQStore requires square mesh, got {mesh.shape}")
    ph, pw = int(pack_shape[0]), int(pack_shape[1])
    if (ph % px) != 0 or (pw % px) != 0:
        raise ValueError(f"PackedHermitianQStore packed shape {pack_shape} not divisible by px={px}")
    h_loc, w_loc = ph // px, pw // px
    b = (w_loc - 1) if (w_loc == 2 * h_loc + 1) else w_loc
    n_mu = px * b
    if hermitian_pack_shape(n_mu, mesh) != (ph, pw):
        raise ValueError(
            f"PackedHermitianQStore packed shape {pack_shape} is not a valid hermitian_pack_shape on mesh {mesh.shape}"
        )
    return n_mu


class PackedHermitianQStore(QStoreBase):
    """Writable ``QStore`` wrapping any :class:`QStoreBase` (device/host/disk) with Hermitian packing.

    Automatically packs square-mesh Hermitian faces ``(nq, N, N) -> (nq, ph, pw)`` on
    :meth:`put_device` and unpacks on :meth:`get_device`, while exposing direct
    :meth:`get_packed_device` / :meth:`put_packed_device` for zero-unpack linear combinations.
    """

    is_packed: bool = True

    def __init__(self, base: QStoreBase, *, n_mu: int | None = None, mesh_xy=None) -> None:
        from common.hermitian_pack import hermitian_pack_shape

        if not isinstance(base, QStoreBase):
            raise TypeError(f"PackedHermitianQStore requires a QStoreBase, got {type(base).__name__}")
        if base.ndim != 3:
            raise ValueError(f"PackedHermitianQStore requires 3D base store, got shape={base.shape}")
        mesh = _resolve_mesh(base.sharding, mesh_xy if mesh_xy is not None else base.mesh_xy)
        if mesh is None or "x" not in mesh.shape or "y" not in mesh.shape:
            raise ValueError("PackedHermitianQStore requires a 2D square ('x', 'y') mesh")
        expected_sh = NamedSharding(mesh, _FACE_SPEC_3D)
        base_sh = base.sharding
        if base_sh is None or not (
            base_sh == expected_sh
            or (hasattr(base_sh, "is_equivalent_to") and base_sh.is_equivalent_to(expected_sh, 3))
        ):
            raise ValueError(
                f"PackedHermitianQStore requires base sharding equivalent to {expected_sh!r}, got {base_sh!r}"
            )
        base_pack = (int(base.shape[1]), int(base.shape[2]))
        resolved_n = _infer_hermitian_n_mu(base_pack, mesh) if n_mu is None else int(n_mu)
        expected_pack = hermitian_pack_shape(resolved_n, mesh)
        if expected_pack != base_pack:
            raise ValueError(
                f"PackedHermitianQStore base pack shape {base_pack} != expected {expected_pack} for n_mu={resolved_n}"
            )
        self._base = base
        self.tier = base.tier
        self.writable = bool(base.writable)
        self._init_meta((int(base.n_q), resolved_n, resolved_n), base.dtype, expected_sh, mesh)

    base = property(lambda self: self._base)
    pack_shape = property(lambda self: (int(self._base.shape[1]), int(self._base.shape[2])))
    raw = property(lambda self: self._base.raw)
    scratch_dir = property(lambda self: self._base.scratch_dir)

    @property
    def readonly_ok(self) -> bool:
        return bool(getattr(self._base, "readonly_ok", False))

    @readonly_ok.setter
    def readonly_ok(self, value: bool) -> None:
        if hasattr(self._base, "readonly_ok"):
            self._base.readonly_ok = bool(value)

    def is_deleted(self) -> bool: return bool(self._base.is_deleted())
    def open_session(self, q_order: Sequence[int] | None = None): return self._base.open_session(q_order=q_order)
    def prefetch(self, q: int | Sequence[int]) -> None: self._base.prefetch(q)
    def flush(self, *, agree: bool = False) -> None: self._base.flush(agree=agree)
    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None: self._base.check_errors(agree=agree, stage=stage)
    def release_slot(self, q0: int, q1: int | None = None) -> None: self._base.release_slot(q0, q1)
    def release(self) -> None: self._base.release()
    def host_resident_bytes(self) -> int: return int(self._base.host_resident_bytes())

    def get_packed_device(
        self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False,
        copy_if_resident: bool = False, agree: bool | None = None,
    ) -> jax.Array:
        """Read packed mirror-half faces ``(q1 - q0, ph, pw)`` directly without unpacking."""
        mesh = self._mesh_xy if mesh_xy is None else mesh_xy
        return self._base.get_device(
            q0, q1, mesh_xy=mesh, consume=consume, copy_if_resident=copy_if_resident, agree=agree,
        )

    def put_packed_device(
        self, q0: int, q1_or_arr, arr: jax.Array | None = None, *,
        delete: bool = True, writer=None, overlap: bool = True,
    ) -> None:
        """Write already-packed faces ``(w, ph, pw)`` directly (accepts ``(q0, arr)`` or ``(q0, q1, arr)``)."""
        if not self.writable:
            self._refuse_ro()
        if arr is None:
            q0_i, val = int(q0), q1_or_arr
        else:
            q0_i, q1_i = _normalize_q_span(self.n_q, q0, int(q1_or_arr))
            val = arr
            if int(val.shape[0]) != (q1_i - q0_i):
                raise ValueError(
                    f"PackedHermitianQStore.put_packed_device span [{q0_i}:{q1_i}) != arr.shape[0]={val.shape[0]}"
                )
        self._base.put_device(q0_i, val, delete=delete, writer=writer, overlap=overlap)

    def get_packed_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]:
        return self._base.get_host(int(q), agree=agree)

    def put_packed_host(self, q: int, slot_map) -> None:
        if not self.writable:
            self._refuse_ro()
        self._base.put_host(int(q), slot_map)

    def get_device(
        self, q0: int, q1: int | None = None, *, mesh_xy=None, consume: bool = False,
        copy_if_resident: bool = False, agree: bool | None = None,
    ) -> jax.Array:
        del copy_if_resident
        from common.hermitian_pack import unpack_hermitian_face_program

        mesh = self._mesh_xy if mesh_xy is None else mesh_xy
        # At p >= 2 unpack_hermitian_face_program runs to_transpose_partner (NCCL collective):
        # NEVER allow an unagreed disk read before entering that collective!
        p = int(mesh.shape["x"]) if (mesh is not None and "x" in mesh.shape) else 1
        eff_agree = True if (self.tier == "disk" and p >= 2) else agree
        packed = self._base.get_device(q0, q1, mesh_xy=mesh, consume=consume, copy_if_resident=False, agree=eff_agree)
        try:
            out = unpack_hermitian_face_program(mesh)(packed)
        finally:
            if packed is not self._base.raw:
                collectives.release_host_spill(packed)
        return out

    def _pack_for_write(self, arr: jax.Array, *, delete: bool) -> jax.Array:
        from common.hermitian_pack import pack_hermitian_face_program

        if not self.writable:
            self._refuse_ro()
        if int(arr.ndim) != 3 or tuple(int(s) for s in arr.shape[1:]) != self._shape[1:]:
            raise ValueError(f"PackedHermitianQStore.put_device shape {tuple(arr.shape)} != (*, {self._shape[1]}, {self._shape[2]})")
        if np.dtype(arr.dtype) != self._dtype:
            raise ValueError(f"PackedHermitianQStore.put_device dtype {np.dtype(arr.dtype)} != {self._dtype}")
        packed = pack_hermitian_face_program(self._mesh_xy)(arr)
        if delete and arr is not packed:
            collectives.release_host_spill(arr)
        return packed

    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None:
        packed = self._pack_for_write(arr, delete=delete)
        try:
            self._base.put_device(int(q0), packed, delete=True, writer=writer, overlap=overlap)
        except BaseException:
            collectives.release_host_spill(packed)
            raise

    def put_host(self, q: int, slot_map) -> None:
        if not self.writable:
            self._refuse_ro()
        q_i, _ = _normalize_q_span(self.n_q, q, int(q) + 1)
        by_dev = {dev: np.ascontiguousarray(buf, dtype=self._dtype) for dev, buf in (slot_map.items() if isinstance(slot_map, dict) else list(slot_map))}
        ordered = [(dev, by_dev[dev]) for dev in _local_devices_for(self._sharding, self._mesh_xy) if dev in by_dev] or list(by_dev.items())
        arr = collectives.restore_from_host(collectives.HostSpill((1, *self._shape[1:]), self._sharding, ordered), consume=True)
        try:
            self.put_device(q_i, arr, delete=True)
        except BaseException:
            collectives.release_host_spill(arr)
            raise

    def get_subtile(self, r0: int, s_mu: int, c0: int, s_nu: int, sharding_out, *, q_rows: Sequence[int] | None = None, consume: bool = False) -> jax.Array:
        if q_rows is None:
            full = self.materialize_device(consume=consume)
            try:
                return slice_subtile(full, r0, s_mu, c0, s_nu, sharding_out)
            finally:
                collectives.release_host_spill(full)
        if not (rows := _normalize_row_indices(self.n_q, q_rows)):
            return _empty_subtile(self._shape, self._dtype, sharding_out, self._sharding, self._mesh_xy, s_mu, s_nu)
        full = self.select_rows(rows).materialize_device()
        try:
            out = slice_subtile(full, r0, s_mu, c0, s_nu, sharding_out)
            if consume:
                jax.block_until_ready(out)
                for q_i in dict.fromkeys(rows):
                    self.release_slot(q_i, q_i + 1)
            return out
        finally:
            collectives.release_host_spill(full)

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        if self.n_q == 0:
            if self.tier == "disk":
                if consume:
                    _hs._close_disk_spill(self._base.raw, suppress_error=False, agree=True)
                else:
                    self._base.check_errors(agree=True, stage="q_disk_spill.restore")
            elif consume:
                self._base.release()
            return _zeros_sharded(self._shape, self._dtype, self._sharding)
        out = self.get_device(0, self.n_q, consume=consume)
        if consume and self.tier == "device":
            self._base.release()
        return out


# ---------------------------------------------------------------------------
# AsyncQStoreWriter: zero-overhead pass-through on device, AsyncQHostWriter on host/disk
# ---------------------------------------------------------------------------

class AsyncQStoreWriter:
    """Uniform async writer context manager across ``device``, ``host``, and ``disk`` stores."""

    def __init__(self, stores: QStoreBase | Sequence[QStoreBase | None] | None = None, *, disk_spills: Sequence[Any] | None = None) -> None:
        self._inner: collectives.AsyncQHostWriter | None = None
        self._entered, self._disk_spills, self._needs_async = False, [], False
        if stores is not None:
            for st in ((stores,) if (isinstance(stores, QStoreBase) or collectives.is_q_spill(stores)) else tuple(stores)):
                self.register_store(st)
        for sp in (disk_spills or ()):
            self.register_disk_spill(sp)

    def _ensure_inner(self) -> collectives.AsyncQHostWriter:
        if self._inner is None:
            self._inner = collectives.AsyncQHostWriter(disk_spills=self._disk_spills)
            if self._entered:
                self._inner.__enter__()
        return self._inner

    def register_store(self, store) -> None:
        if isinstance(store, QStoreBase):
            if store.tier != "device":
                self._needs_async = True
                if store.tier == "disk" and store.writable:
                    self.register_disk_spill(store.raw)
        elif store is not None and collectives.is_q_spill(store):
            self._needs_async = True
            if collectives.is_disk_spill(store):
                self.register_disk_spill(store)

    def register_disk_spill(self, spill: Any) -> None:
        raw = spill.raw if isinstance(spill, QStoreBase) else spill
        if raw is None or not collectives.is_disk_spill(raw):
            return
        self._needs_async = True
        if not any(existing is raw for existing in self._disk_spills):
            self._disk_spills.append(raw)
        # Eagerly initialize inner AsyncQHostWriter so __exit__ always agrees even before first submit().
        self._ensure_inner().register_disk_spill(raw)

    d2h_done_on_submit = property(lambda s: True if s._inner is None else bool(s._inner.d2h_done_on_submit))
    has_pending = property(lambda s: False if s._inner is None else bool(s._inner.has_pending))
    supports_strip_overlap = property(lambda s: False if s._inner is None else bool(getattr(s._inner, "supports_strip_overlap", False)))

    def __enter__(self) -> "AsyncQStoreWriter":
        self._entered = True
        if self._inner is not None:
            self._inner.__enter__()
        elif self._needs_async or self._disk_spills:
            self._ensure_inner()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._entered = False
        if self._inner is None and self._disk_spills:
            self._ensure_inner()
        return bool(self._inner.__exit__(exc_type, exc, tb)) if self._inner is not None else False

    def submit(self, store, q0: int, arr: jax.Array, *, delete: bool = True, overlap: bool = True, flush_prior: bool = True) -> None:
        if isinstance(store, PackedHermitianQStore):
            packed = store._pack_for_write(arr, delete=delete)
            try:
                self.submit(store._base, q0, packed, delete=True, overlap=overlap, flush_prior=flush_prior)
            except BaseException:
                collectives.release_host_spill(packed)
                raise
            return
        if isinstance(store, QStoreBase):
            if not store.writable:
                raise TypeError(f"{type(store).__name__} is read-only")
            if store.tier == "device" or (isinstance(store, HostQStore) and store._legacy_host_spill is not None):
                store.put_device(q0, arr, delete=delete)
                return
            store = store.raw
        if collectives.is_disk_spill(store):
            self.register_disk_spill(store)
        self._ensure_inner().submit(store, q0, arr, delete=delete, overlap=overlap, flush_prior=flush_prior)

    def flush(self) -> None:
        if self._inner is not None:
            self._inner.flush()

    def discard(self) -> None:
        if self._inner is not None:
            self._inner.discard()


# ---------------------------------------------------------------------------
# Factories, predicates & shared slot helpers
# ---------------------------------------------------------------------------

def is_q_store(obj: Any) -> bool: return isinstance(obj, QStoreBase)

def allocate_q_store(
    shape: Sequence[int], dtype, sharding, *, tier: Tier,
    scratch_dir: str | None = None, tag: str = "qstore", preallocate: bool = False,
    expected_bytes: int | None = None, readonly_ok: bool = False,
    hermitian_pack: bool = False,
) -> QStoreBase:
    """Allocate a writable :class:`QStore` on ``'device'``, ``'host'``, or ``'disk'``."""
    del expected_bytes
    if (tier_s := str(tier).strip().lower()) not in _VALID_TIERS:
        raise ValueError(f"allocate_q_store: invalid tier {tier!r}; expected one of {sorted(_VALID_TIERS)}")
    shape_t, dt = tuple(int(s) for s in shape), np.dtype(dtype)
    pack_shape = _resolve_hermitian_pack_shape(shape_t, sharding) if hermitian_pack else None
    alloc_shape = (shape_t[0], pack_shape[0], pack_shape[1]) if pack_shape is not None else shape_t
    if tier_s == "device":
        base: QStoreBase = DeviceQStore(_zeros_sharded(alloc_shape, dt, sharding))
    elif tier_s == "host":
        base = HostQStore(
            collectives.allocate_q_host_spill(alloc_shape, dt, sharding, preallocate=bool(preallocate), readonly_ok=bool(readonly_ok)),
            readonly_ok=bool(readonly_ok),
        )
    else:
        base = DiskQStore(collectives.allocate_q_disk_spill(alloc_shape, dt, sharding, scratch_dir=collectives.resolve_scratch_dir(scratch_dir), tag=str(tag)))
    return PackedHermitianQStore(base, n_mu=shape_t[1]) if pack_shape is not None else base

def wrap_q_store(obj: Any, *, mesh_xy=None) -> QStoreBase:
    """Idempotently wrap any array, spill, or duck-typed HDF5 source into a :class:`QStore`."""
    if isinstance(obj, QStoreBase):
        return obj
    if isinstance(obj, jax.Array):
        return DeviceQStore(obj, mesh_xy=mesh_xy)
    if isinstance(obj, collectives.QDiskSpillRowView):
        return DiskQStore(obj._backing, mesh_xy=mesh_xy).select_rows(obj._rows)
    if collectives.is_disk_spill(obj):
        return DiskQStore(obj, mesh_xy=mesh_xy)
    if isinstance(obj, (collectives.QHostSpill, collectives.HostSpill, collectives._HostSpillQView)):
        return HostQStore(obj, mesh_xy=mesh_xy)
    if hasattr(obj, "open_session") and any(hasattr(obj, m) for m in ("read_1q_3d", "read_q", "read_q_span", "read_1q")):
        return Hdf5ReadOnlyQStore(obj, mesh_xy=mesh_xy)
    raise TypeError(f"wrap_q_store: unsupported object type {type(obj).__name__}")

def try_wrap_q_store(obj: Any, *, mesh_xy=None) -> QStoreBase | None:
    if obj is None:
        return None
    try:
        return wrap_q_store(obj, mesh_xy=mesh_xy)
    except TypeError:
        return None

def release_non_resident(obj: Any, *, mesh_xy=None) -> bool:
    """Release a non-resident writable :class:`QStore` / spill or non-resident source; return True if released."""
    if obj is None:
        return False
    if not isinstance(obj, QStoreBase) and hasattr(obj, "is_resident") and callable(getattr(obj, "release", None)):
        if not obj.is_resident:
            obj.release()
            return True
        return False
    if (st := try_wrap_q_store(obj, mesh_xy=mesh_xy)) is not None and (not st.is_resident) and st.writable:
        st.release()
        return True
    return False

def iter_q_store_slots(
    *stores: QStoreBase | None, q_indices: Sequence[int] | None = None,
    flush_in: bool = True, agree: bool = True, names: tuple[str, ...] | None = None,
):
    """Yield ``(q, (slot_0, ...))`` across any mix of :class:`QStore` / ``None`` with 1-slot prefetch."""
    return _hs._iter_prefetched_slots(stores, q_indices=q_indices, flush_in=flush_in, agree=agree, get_fn=lambda st, q, ag: st.get_host(q, agree=ag), names=names)

__all__ = [
    "AsyncQStoreWriter", "DeviceQStore", "DiskQStore", "Hdf5ReadOnlyQStore", "HostQStore",
    "PackedHermitianQStore", "QStore", "QStoreBase", "QStoreRowView", "Tier",
    "allocate_q_store", "concat_q_arrays", "copy_q_array", "is_q_store", "iter_q_store_slots",
    "pad_q_array", "release_non_resident", "reshape_lead_axis0", "slice_q_span",
    "slice_subtile", "take_q_rows", "try_wrap_q_store", "update_q_span", "update_subtile",
    "wrap_q_store", "zeros_sharded",
]
