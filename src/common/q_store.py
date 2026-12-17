"""Unified 3-tier ``QStore`` abstraction (L3) for leading-q sharded tensors.

Provides a single backend-agnostic contract across all four storage tiers:

* :class:`DeviceQStore` (``tier="device"``) — resident sharded ``jax.Array``
* :class:`HostQStore` (``tier="host"``) — RAM-backed :class:`QHostSpill` / :class:`HostSpill`
* :class:`DiskQStore` (``tier="disk"``) — POSIX scratch-backed :class:`QDiskSpill`
* :class:`Hdf5ReadOnlyQStore` (``tier="disk"``, ``writable=False``) — duck-typed
  read-only HDF5 source (e.g. ``DiskVStaticSource``) with zero L1 imports

All D2H/H2D transfers and POSIX I/O delegate strictly to :mod:`common.collectives`
and its sanctioned spill owners. Also owns the L3 zero-collective sharded array
primitives (:func:`slice_q_span`, :func:`update_q_span`, :func:`copy_q_array`,
:func:`pad_q_array`, :func:`concat_q_arrays`, :func:`take_q_rows`,
:func:`slice_subtile`, :func:`update_subtile`) shared downhill by
:mod:`common.q_sweep`.
"""
from __future__ import annotations

import abc
import contextlib
from functools import lru_cache
import math
from typing import Any, Iterator, Literal, Protocol, Sequence, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives

Tier = Literal["device", "host", "disk"]
_VALID_TIERS = frozenset({"device", "host", "disk"})
_FACE_SPEC_3D = P(None, "x", "y")
_FACE_SPEC_4D = P(None, None, "x", "y")


# ---------------------------------------------------------------------------
# L3 cached zero-collective sharded array primitives (3D, 4D, replicated)
# ---------------------------------------------------------------------------

def _resolve_mesh(sharding, mesh_xy=None):
    if mesh_xy is not None:
        return mesh_xy
    return getattr(sharding, "mesh", None)


def _is_replicated_ragged(arr, mesh_xy) -> bool:
    sh = getattr(arr, "sharding", None)
    if not getattr(sh, "is_fully_replicated", False) or int(getattr(arr, "ndim", 0)) < 3:
        return False
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    return bool((int(arr.shape[-2]) % px) or (int(arr.shape[-1]) % py))


def _spec_for_array(arr, mesh_xy=None) -> P:
    sh = getattr(arr, "sharding", None)
    if sh is not None:
        if getattr(sh, "is_fully_replicated", False):
            return P()
        spec = getattr(sh, "spec", None)
        if spec is not None:
            return P(*spec)
    ndim = int(getattr(arr, "ndim", 3))
    if mesh_xy is not None and _is_replicated_ragged(arr, mesh_xy):
        return P()
    if ndim == 3:
        return _FACE_SPEC_3D
    if ndim == 4:
        return _FACE_SPEC_4D
    return P()


def _spec_axis_factor(mesh, spec: P | None, axis: int) -> int:
    if mesh is None or spec is None or axis < 0 or axis >= len(spec):
        return 1
    entry = spec[axis]
    if entry is None:
        return 1
    if isinstance(entry, str):
        return int(mesh.shape[entry])
    prod = 1
    for name in entry:
        prod *= int(mesh.shape[name])
    return prod


def _local_shard_shape(shape: tuple[int, ...], sharding) -> tuple[int, ...]:
    if sharding is not None and hasattr(sharding, "shard_shape"):
        return tuple(int(s) for s in sharding.shard_shape(shape))
    mesh = getattr(sharding, "mesh", None)
    spec = getattr(sharding, "spec", None)
    return tuple(
        int(shape[ax]) // _spec_axis_factor(mesh, spec, ax)
        for ax in range(len(shape))
    )


def _local_devices_for(sharding, mesh_xy=None) -> list[Any]:
    assign = getattr(sharding, "_addressable_device_assignment", None)
    if assign is not None:
        return list(assign)
    mesh = _resolve_mesh(sharding, mesh_xy)
    if mesh is not None and hasattr(mesh, "local_devices"):
        return list(mesh.local_devices)
    return list(jax.local_devices())


@lru_cache(maxsize=64)
def _slice_q_program(mesh, spec: P, width: int):
    w_i = int(width)

    def _local(arr, q0):
        return jax.lax.dynamic_slice_in_dim(arr, q0, w_i, axis=0)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=(spec, P()), out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh, spec),
    )


def slice_q_span(arr, q0: int, width: int, mesh_xy=None):
    """Cached zero-comm axis-0 slice ``arr[q0:q0 + width]`` on 3D/4D/replicated arrays."""
    q0_i, w_i = int(q0), int(width)
    mesh = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    if mesh is None:
        return jax.lax.dynamic_slice_in_dim(arr, q0_i, w_i, axis=0)
    spec = _spec_for_array(arr, mesh)
    q0_dev = collectives.device_put_process_local_cached(np.int32(q0_i), NamedSharding(mesh, P()))
    return _slice_q_program(mesh, spec, w_i)(arr, q0_dev)


@lru_cache(maxsize=32)
def _update_q_program(mesh, spec: P):
    def _local(arr, sl, q0):
        return jax.lax.dynamic_update_slice_in_dim(arr, sl, q0, axis=0)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=(spec, spec, P()), out_specs=spec, check_vma=False),
        donate_argnums=(0,),
        out_shardings=NamedSharding(mesh, spec),
    )


def update_q_span(arr, slice_q, q0: int, mesh_xy=None):
    """Cached donated in-place axis-0 update ``arr[q0:q0 + w] = slice_q``."""
    q0_i = int(q0)
    mesh = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    if mesh is None:
        return jax.lax.dynamic_update_slice_in_dim(arr, slice_q, q0_i, axis=0)
    spec = _spec_for_array(arr, mesh)
    q0_dev = collectives.device_put_process_local_cached(np.int32(q0_i), NamedSharding(mesh, P()))
    return _update_q_program(mesh, spec)(arr, slice_q, q0_dev)


@lru_cache(maxsize=32)
def _copy_q_program(mesh, spec: P):
    return jax.jit(
        jax.shard_map(lambda a: jnp.copy(a), mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh, spec),
    )


def copy_q_array(arr, mesh_xy=None):
    """Cached zero-comm sharded copy of an array along its current sharding."""
    mesh = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    if mesh is None:
        return jnp.copy(arr)
    spec = _spec_for_array(arr, mesh)
    return _copy_q_program(mesh, spec)(arr)


@lru_cache(maxsize=64)
def _pad_q_program(mesh, spec: P, pad_n: int, mode: str):
    p_i = int(pad_n)
    if mode not in ("zero", "edge"):
        raise ValueError(f"pad_q_array: unsupported mode {mode!r}; expected 'zero' or 'edge'")

    def _local(arr):
        pad_w = ((0, p_i),) + ((0, 0),) * (arr.ndim - 1)
        return jnp.pad(arr, pad_w, mode=("constant" if mode == "zero" else "edge"))

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh, spec),
    )


def pad_q_array(arr, target_b: int, mesh_xy=None, *, mode: str = "zero"):
    """Cached zero-comm axis-0 padding of ``arr`` to ``target_b`` (``'zero'`` or ``'edge'``)."""
    pad_n = int(target_b) - int(arr.shape[0])
    if pad_n <= 0:
        return arr
    mesh = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    if mesh is None:
        pad_w = ((0, pad_n),) + ((0, 0),) * (arr.ndim - 1)
        return jnp.pad(arr, pad_w, mode=("constant" if mode == "zero" else "edge"))
    spec = _spec_for_array(arr, mesh)
    return _pad_q_program(mesh, spec, pad_n, str(mode))(arr)


@lru_cache(maxsize=64)
def _concat_q_program(mesh, spec: P, n_parts: int):
    del n_parts

    def _local(*parts):
        return jnp.concatenate(parts, axis=0)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh, spec),
    )


def concat_q_arrays(parts, mesh_xy=None, *, release_parts: bool = False):
    """Cached sharded axis-0 concatenation (fan-in bounded to <= 16 args)."""
    cur = list(parts)
    if not cur:
        raise ValueError("concat_q_arrays requires at least one array")
    mesh = _resolve_mesh(getattr(cur[0], "sharding", None), mesh_xy)
    if mesh is None:
        out = jnp.concatenate(cur, axis=0) if len(cur) > 1 else (cur[0] if release_parts else jnp.copy(cur[0]))
        if release_parts and len(cur) > 1:
            for el in cur:
                if el is not out:
                    collectives.release_host_spill(el)
        return out
    spec = _spec_for_array(cur[0], mesh)
    if len(cur) == 1:
        return cur[0] if release_parts else _copy_q_program(mesh, spec)(cur[0])
    owns_cur = bool(release_parts)
    while len(cur) > 1:
        nxt: list[Any] = []
        try:
            for i in range(0, len(cur), 16):
                grp = cur[i : i + 16]
                if len(grp) == 1:
                    nxt.append(grp[0])
                    continue
                merged = _concat_q_program(mesh, spec, len(grp))(*grp)
                if owns_cur:
                    for el in grp:
                        if el is not merged:
                            collectives.release_host_spill(el)
                nxt.append(merged)
        except BaseException:
            for el in nxt:
                collectives.release_host_spill(el)
            if owns_cur:
                for el in cur:
                    collectives.release_host_spill(el)
            raise
        cur = nxt
        owns_cur = True
    return cur[0]


@lru_cache(maxsize=64)
def _take_q_rows_program(mesh, spec: P):
    def _local(arr, idx):
        return jnp.take(arr, idx, axis=0)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=(spec, P()), out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh, spec),
    )


def take_q_rows(arr, rows: Sequence[int], mesh_xy=None):
    """Cached zero-comm axis-0 row selection ``arr[rows]``."""
    row_list = [int(r) for r in rows]
    nq = int(arr.shape[0])
    for r in row_list:
        if r < 0 or r >= nq:
            raise IndexError(f"take_q_rows row index {r} out of bounds for n_q={nq}")
    if not row_list:
        return slice_q_span(arr, 0, 0, mesh_xy)
    if row_list == list(range(row_list[0], row_list[0] + len(row_list))):
        return slice_q_span(arr, row_list[0], len(row_list), mesh_xy)
    mesh = _resolve_mesh(getattr(arr, "sharding", None), mesh_xy)
    idx_np = np.asarray(row_list, dtype=np.int32)
    if mesh is None:
        return jnp.take(arr, idx_np, axis=0)
    spec = _spec_for_array(arr, mesh)
    idx_dev = collectives.device_put_process_local_cached(idx_np, NamedSharding(mesh, P()))
    return _take_q_rows_program(mesh, spec)(arr, idx_dev)


@lru_cache(maxsize=64)
def _slice_subtile_program(
    mesh,
    in_spec: P,
    out_spec: P,
    s_mu: int,
    s_nu: int,
    expand_lead: bool,
    has_rows: bool,
):
    sm_i, sn_i = int(s_mu), int(s_nu)

    if has_rows:
        def _local(arr, r0, c0, idx):
            a = jnp.take(arr, idx, axis=0)
            a = jax.lax.dynamic_slice_in_dim(a, r0, sm_i, axis=a.ndim - 2)
            a = jax.lax.dynamic_slice_in_dim(a, c0, sn_i, axis=a.ndim - 1)
            return a[None, ...] if expand_lead else a

        in_specs = (in_spec, P(), P(), P())
    else:
        def _local(arr, r0, c0):
            a = jax.lax.dynamic_slice_in_dim(arr, r0, sm_i, axis=arr.ndim - 2)
            a = jax.lax.dynamic_slice_in_dim(a, c0, sn_i, axis=a.ndim - 1)
            return a[None, ...] if expand_lead else a

        in_specs = (in_spec, P(), P())

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=in_specs, out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


def slice_subtile(
    arr,
    r0: int,
    s_mu: int,
    c0: int,
    s_nu: int,
    sharding_out=None,
    *,
    q_rows: Sequence[int] | None = None,
):
    """Cached zero-comm local-shard 2D sub-tile slice for 3D ``(nq, mu, nu)`` & 4D ``(nq, p, mu, nu)``."""
    r0_i, sm_i, c0_i, sn_i = int(r0), int(s_mu), int(c0), int(s_nu)
    sh_in = getattr(arr, "sharding", None)
    loc_shape = _local_shard_shape(tuple(int(s) for s in arr.shape), sh_in)
    mu_loc, nu_loc = int(loc_shape[-2]), int(loc_shape[-1])
    if r0_i < 0 or sm_i < 0 or r0_i + sm_i > mu_loc:
        raise IndexError(
            f"slice_subtile rows [{r0_i}:{r0_i + sm_i}) out of bounds for local_rows={mu_loc}"
        )
    if c0_i < 0 or sn_i < 0 or c0_i + sn_i > nu_loc:
        raise IndexError(
            f"slice_subtile cols [{c0_i}:{c0_i + sn_i}) out of bounds for local_cols={nu_loc}"
        )
    row_list: list[int] | None = None
    if q_rows is not None:
        nq = int(arr.shape[0])
        row_list = [int(r) for r in q_rows]
        for r in row_list:
            if r < 0 or r >= nq:
                raise IndexError(f"slice_subtile q_row {r} out of bounds for n_q={nq}")

    mesh = _resolve_mesh(sharding_out, _resolve_mesh(sh_in))
    in_spec = _spec_for_array(arr, mesh)
    out_spec_raw = getattr(sharding_out, "spec", None) if sharding_out is not None else None
    expand_lead = bool(int(arr.ndim) == 3 and out_spec_raw is not None and len(out_spec_raw) == 4)
    if out_spec_raw is not None:
        out_spec = P() if getattr(sharding_out, "is_fully_replicated", False) else P(*out_spec_raw)
    else:
        out_spec = in_spec

    if mesh is None:
        a = arr if row_list is None else jnp.take(arr, np.asarray(row_list, dtype=np.int32), axis=0)
        a = jax.lax.dynamic_slice_in_dim(a, r0_i, sm_i, axis=a.ndim - 2)
        a = jax.lax.dynamic_slice_in_dim(a, c0_i, sn_i, axis=a.ndim - 1)
        return a[None, ...] if expand_lead else a

    rep_sh = NamedSharding(mesh, P())
    r0_dev = collectives.device_put_process_local_cached(np.int32(r0_i), rep_sh)
    c0_dev = collectives.device_put_process_local_cached(np.int32(c0_i), rep_sh)
    prog = _slice_subtile_program(mesh, in_spec, out_spec, sm_i, sn_i, expand_lead, row_list is not None)
    if row_list is not None:
        idx_dev = collectives.device_put_process_local_cached(np.asarray(row_list, dtype=np.int32), rep_sh)
        return prog(arr, r0_dev, c0_dev, idx_dev)
    return prog(arr, r0_dev, c0_dev)


@lru_cache(maxsize=64)
def _update_subtile_program(mesh, spec: P, ndim: int, rlo: int, rhi: int, clo: int, chi: int):
    rlo_i, rhi_i, clo_i, chi_i = int(rlo), int(rhi), int(clo), int(chi)

    def _local(arr, sub, q0, dr0, dc0):
        crop = sub[..., rlo_i:rhi_i, clo_i:chi_i]
        if ndim == 3:
            return jax.lax.dynamic_update_slice(arr, crop, (q0, dr0, dc0))
        starts = (q0,) + (jnp.int32(0),) * (ndim - 3) + (dr0, dc0)
        return jax.lax.dynamic_update_slice(arr, crop, starts)

    return jax.jit(
        jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=(spec, spec, P(), P(), P()),
            out_specs=spec,
            check_vma=False,
        ),
        donate_argnums=(0,),
        out_shardings=NamedSharding(mesh, spec),
    )


def update_subtile(
    arr,
    sub_arr,
    q0: int,
    r0: int,
    c0: int,
    *,
    rlo: int = 0,
    rhi: int | None = None,
    clo: int = 0,
    chi: int | None = None,
):
    """Cached donated in-place local-shard 2D sub-tile update for 3D & 4D sharded arrays."""
    q0_i, r0_i, c0_i = int(q0), int(r0), int(c0)
    ndim = int(arr.ndim)
    if int(sub_arr.ndim) != ndim:
        raise ValueError(f"update_subtile ndim mismatch: target={ndim}, sub_arr={sub_arr.ndim}")
    nq_sub = int(sub_arr.shape[0])
    if q0_i < 0 or q0_i + nq_sub > int(arr.shape[0]):
        raise IndexError(
            f"update_subtile q=[{q0_i}:{q0_i + nq_sub}) out of bounds for n_q={arr.shape[0]}"
        )
    if ndim == 4 and int(sub_arr.shape[1]) != int(arr.shape[1]):
        raise ValueError(
            f"update_subtile axis-1 mismatch: target={arr.shape[1]}, sub_arr={sub_arr.shape[1]}"
        )
    loc_dst = _local_shard_shape(tuple(int(s) for s in arr.shape), getattr(arr, "sharding", None))
    loc_sub = _local_shard_shape(tuple(int(s) for s in sub_arr.shape), getattr(sub_arr, "sharding", None))
    mu_loc, nu_loc = int(loc_dst[-2]), int(loc_dst[-1])
    s_mu, s_nu = int(loc_sub[-2]), int(loc_sub[-1])

    rlo_i = int(rlo)
    rhi_i = s_mu if rhi is None else int(rhi)
    clo_i = int(clo)
    chi_i = s_nu if chi is None else int(chi)
    if not (0 <= rlo_i <= rhi_i <= s_mu):
        raise IndexError(f"update_subtile row live [{rlo_i}:{rhi_i}) out of bounds for S_mu={s_mu}")
    if not (0 <= clo_i <= chi_i <= s_nu):
        raise IndexError(f"update_subtile col live [{clo_i}:{chi_i}) out of bounds for S_nu={s_nu}")
    dst_r0, dst_r1 = r0_i + rlo_i, r0_i + rhi_i
    dst_c0, dst_c1 = c0_i + clo_i, c0_i + chi_i
    if not (0 <= dst_r0 <= dst_r1 <= mu_loc):
        raise IndexError(f"update_subtile dest rows [{dst_r0}:{dst_r1}) out of bounds for mu_loc={mu_loc}")
    if not (0 <= dst_c0 <= dst_c1 <= nu_loc):
        raise IndexError(f"update_subtile dest cols [{dst_c0}:{dst_c1}) out of bounds for nu_loc={nu_loc}")
    if nq_sub == 0 or rhi_i == rlo_i or chi_i == clo_i:
        return arr

    mesh = _resolve_mesh(getattr(arr, "sharding", None))
    if mesh is None:
        crop = sub_arr[..., rlo_i:rhi_i, clo_i:chi_i]
        starts = (q0_i,) + (0,) * (ndim - 3) + (dst_r0, dst_c0)
        return jax.lax.dynamic_update_slice(arr, crop, starts)

    spec = _spec_for_array(arr, mesh)
    rep_sh = NamedSharding(mesh, P())
    q0_dev = collectives.device_put_process_local_cached(np.int32(q0_i), rep_sh)
    dr0_dev = collectives.device_put_process_local_cached(np.int32(dst_r0), rep_sh)
    dc0_dev = collectives.device_put_process_local_cached(np.int32(dst_c0), rep_sh)
    return _update_subtile_program(mesh, spec, ndim, rlo_i, rhi_i, clo_i, chi_i)(
        arr, sub_arr, q0_dev, dr0_dev, dc0_dev
    )


@lru_cache(maxsize=32)
def _squeeze_axis0_program(mesh, in_spec: P, out_spec: P):
    return jax.jit(
        jax.shard_map(lambda a: a[0], mesh=mesh, in_specs=in_spec, out_specs=out_spec, check_vma=False),
        donate_argnums=(0,),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=32)
def _expand_axis0_program(mesh, in_spec: P, out_spec: P):
    return jax.jit(
        jax.shard_map(lambda a: a[None, ...], mesh=mesh, in_specs=in_spec, out_specs=out_spec, check_vma=False),
        donate_argnums=(0,),
        out_shardings=NamedSharding(mesh, out_spec),
    )


def _squeeze_lead_axis0(arr, sharding_out):
    mesh = _resolve_mesh(sharding_out, _resolve_mesh(getattr(arr, "sharding", None)))
    if mesh is None:
        return arr[0]
    in_spec = _spec_for_array(arr, mesh)
    out_spec_raw = getattr(sharding_out, "spec", None)
    out_spec = P() if getattr(sharding_out, "is_fully_replicated", False) else P(*out_spec_raw)
    return _squeeze_axis0_program(mesh, in_spec, out_spec)(arr)


def _expand_lead_axis0(arr, sharding_out):
    mesh = _resolve_mesh(sharding_out, _resolve_mesh(getattr(arr, "sharding", None)))
    if mesh is None:
        return arr[None, ...]
    in_spec = _spec_for_array(arr, mesh)
    out_spec_raw = getattr(sharding_out, "spec", None)
    out_spec = P() if getattr(sharding_out, "is_fully_replicated", False) else P(*out_spec_raw)
    return _expand_axis0_program(mesh, in_spec, out_spec)(arr)


@lru_cache(maxsize=32)
def _zeros_sharded_program(mesh, shape: tuple[int, ...], dtype_str: str, spec: P):
    dt = jnp.dtype(dtype_str)
    sh = NamedSharding(mesh, spec)
    return jax.jit(lambda: jnp.zeros(shape, dtype=dt), out_shardings=sh)


def _zeros_sharded(shape: tuple[int, ...], dtype, sharding):
    shape_t = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    mesh = _resolve_mesh(sharding)
    if mesh is None:
        return jnp.zeros(shape_t, dtype=jnp.dtype(dt))
    spec_raw = getattr(sharding, "spec", None)
    spec = P() if getattr(sharding, "is_fully_replicated", False) else (P(*spec_raw) if spec_raw is not None else P())
    return _zeros_sharded_program(mesh, shape_t, str(dt), spec)()


def _sharding_4d_from_3d(sharding_3d, mesh_xy=None):
    mesh = _resolve_mesh(sharding_3d, mesh_xy)
    if mesh is None:
        return sharding_3d
    if getattr(sharding_3d, "is_fully_replicated", False):
        return NamedSharding(mesh, P())
    spec = getattr(sharding_3d, "spec", None)
    if spec is None:
        return NamedSharding(mesh, _FACE_SPEC_4D)
    if len(spec) == 4:
        return sharding_3d
    padded = tuple(spec) + (None,) * max(0, 3 - len(spec))
    return NamedSharding(mesh, P(None, *padded))


def _sharding_3d_from_4d(sharding_4d, mesh_xy=None):
    mesh = _resolve_mesh(sharding_4d, mesh_xy)
    if mesh is None:
        return sharding_4d
    if getattr(sharding_4d, "is_fully_replicated", False):
        return NamedSharding(mesh, P())
    spec = getattr(sharding_4d, "spec", None)
    if spec is None:
        return NamedSharding(mesh, _FACE_SPEC_3D)
    if len(spec) <= 3:
        return sharding_4d
    return NamedSharding(mesh, P(*spec[1:4]))


def _normalize_q_span(n_q: int, q0: int, q1: int | None) -> tuple[int, int]:
    q0_i = int(q0)
    q1_i = (q0_i + 1) if q1 is None else int(q1)
    if q0_i < 0 or q1_i <= q0_i or q1_i > int(n_q):
        raise IndexError(f"q span [{q0_i}:{q1_i}) out of bounds for n_q={n_q}")
    return q0_i, q1_i


def _normalize_row_indices(n_q: int, rows: Sequence[int]) -> tuple[int, ...]:
    out = tuple(int(r) for r in np.asarray(rows).reshape(-1))
    for r in out:
        if r < 0 or r >= int(n_q):
            raise IndexError(f"row index {r} out of bounds for n_q={n_q}")
    return out


# ---------------------------------------------------------------------------
# QStore Protocol & abstract base
# ---------------------------------------------------------------------------

@runtime_checkable
class QStore(Protocol):
    """Uniform 3-tier protocol over ``device``, ``host``, and ``disk`` q-tensors."""

    @property
    def tier(self) -> Tier: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype: ...
    @property
    def sharding(self) -> Any: ...
    @property
    def is_resident(self) -> bool: ...
    @property
    def writable(self) -> bool: ...
    @property
    def raw(self) -> Any: ...
    @property
    def scratch_dir(self) -> str | None: ...

    def open_session(self, q_order: Sequence[int] | None = None) -> contextlib.AbstractContextManager: ...
    def prefetch(self, q: int | Sequence[int]) -> None: ...
    def flush(self, *, agree: bool = False) -> None: ...
    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None: ...
    def release_slot(self, q0: int, q1: int | None = None) -> None: ...
    def release(self) -> None: ...
    def get_device(
        self,
        q0: int,
        q1: int | None = None,
        *,
        mesh_xy=None,
        consume: bool = False,
        copy_if_resident: bool = False,
    ) -> jax.Array: ...
    def put_device(
        self,
        q0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        writer=None,
        overlap: bool = True,
    ) -> None: ...
    def get_subtile(
        self,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        q_rows: Sequence[int] | None = None,
        consume: bool = False,
    ) -> jax.Array: ...
    def put_subtile(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None: ...
    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]: ...
    def put_host(self, q: int, slot_map) -> None: ...
    def select_rows(self, rows: Sequence[int]) -> "QStore": ...
    def materialize_device(self, *, consume: bool = False) -> jax.Array: ...
    def host_resident_bytes(self) -> int: ...
    def nbytes_total(self) -> int: ...


class QStoreBase(abc.ABC):
    """Abstract base implementing shared metadata, lifecycle, and row-view wiring."""

    tier: Tier
    writable: bool = True

    @property
    @abc.abstractmethod
    def shape(self) -> tuple[int, ...]: ...

    @property
    @abc.abstractmethod
    def dtype(self) -> np.dtype: ...

    @property
    @abc.abstractmethod
    def sharding(self) -> Any: ...

    @property
    def is_resident(self) -> bool:
        return self.tier == "device"

    @property
    @abc.abstractmethod
    def raw(self) -> Any: ...

    @property
    def scratch_dir(self) -> str | None:
        return None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(math.prod(int(s) for s in self.shape))

    @property
    def n_q(self) -> int:
        return int(self.shape[0]) if self.shape else 0

    @property
    def mesh_xy(self):
        return getattr(self.sharding, "mesh", None)

    def open_session(self, q_order: Sequence[int] | None = None):
        del q_order
        return contextlib.nullcontext(self)

    def prefetch(self, q: int | Sequence[int]) -> None:
        del q

    def flush(self, *, agree: bool = False) -> None:
        del agree

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        del agree, stage

    def release_slot(self, q0: int, q1: int | None = None) -> None:
        del q0, q1

    @abc.abstractmethod
    def release(self) -> None: ...

    def delete(self) -> None:
        self.release()

    @abc.abstractmethod
    def is_deleted(self) -> bool: ...

    @abc.abstractmethod
    def get_device(
        self,
        q0: int,
        q1: int | None = None,
        *,
        mesh_xy=None,
        consume: bool = False,
        copy_if_resident: bool = False,
    ) -> jax.Array: ...

    @abc.abstractmethod
    def put_device(
        self,
        q0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        writer=None,
        overlap: bool = True,
    ) -> None: ...

    @abc.abstractmethod
    def get_subtile(
        self,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        q_rows: Sequence[int] | None = None,
        consume: bool = False,
    ) -> jax.Array: ...

    @abc.abstractmethod
    def put_subtile(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None: ...

    @abc.abstractmethod
    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]: ...

    @abc.abstractmethod
    def put_host(self, q: int, slot_map) -> None: ...

    def select_rows(self, rows: Sequence[int]) -> "QStoreRowView":
        return QStoreRowView(self, rows)

    @abc.abstractmethod
    def materialize_device(self, *, consume: bool = False) -> jax.Array: ...

    @abc.abstractmethod
    def host_resident_bytes(self) -> int: ...

    def nbytes_total(self) -> int:
        return int(math.prod(int(s) for s in self.shape)) * int(np.dtype(self.dtype).itemsize)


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
        self._shape = tuple(int(s) for s in arr.shape)
        self._dtype = np.dtype(arr.dtype)
        self._sharding = getattr(arr, "sharding", None)
        self._mesh_xy = _resolve_mesh(self._sharding, mesh_xy)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def sharding(self) -> Any:
        return self._sharding

    @property
    def mesh_xy(self):
        return self._mesh_xy

    @property
    def raw(self) -> jax.Array | None:
        return self._arr

    def is_deleted(self) -> bool:
        return self._arr is None or bool(self._arr.is_deleted())

    def release(self) -> None:
        arr = self._arr
        self._arr = None
        if arr is not None:
            collectives.release_host_spill(arr)

    def _require_live(self) -> jax.Array:
        if self._arr is None or self._arr.is_deleted():
            raise RuntimeError("DeviceQStore has already been released")
        return self._arr

    def get_device(
        self,
        q0: int,
        q1: int | None = None,
        *,
        mesh_xy=None,
        consume: bool = False,
        copy_if_resident: bool = False,
    ) -> jax.Array:
        del consume
        arr = self._require_live()
        q0_i, q1_i = _normalize_q_span(self.n_q, q0, q1)
        mesh = mesh_xy if mesh_xy is not None else self._mesh_xy
        if q0_i == 0 and q1_i == self.n_q:
            return copy_q_array(arr, mesh) if copy_if_resident else arr
        return slice_q_span(arr, q0_i, q1_i - q0_i, mesh)

    def put_device(
        self,
        q0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        writer=None,
        overlap: bool = True,
    ) -> None:
        del writer, overlap
        cur = self._require_live()
        q0_i = int(q0)
        w = int(arr.shape[0])
        if q0_i < 0 or q0_i + w > self.n_q:
            raise IndexError(f"DeviceQStore.put_device [{q0_i}:{q0_i + w}) out of bounds for n_q={self.n_q}")
        if tuple(int(s) for s in arr.shape[1:]) != self._shape[1:]:
            raise ValueError(f"DeviceQStore.put_device tail shape {arr.shape[1:]} != {self._shape[1:]}")
        if np.dtype(arr.dtype) != self._dtype:
            raise ValueError(f"DeviceQStore.put_device dtype {np.dtype(arr.dtype)} != {self._dtype}")
        if arr is cur:
            return
        if q0_i == 0 and w == self.n_q and delete and getattr(arr, "sharding", None) == self._sharding:
            self._arr = arr
            collectives.release_host_spill(cur)
            return
        self._arr = update_q_span(cur, arr, q0_i, self._mesh_xy)
        if delete and arr is not self._arr:
            collectives.release_host_spill(arr)

    def get_subtile(
        self,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        q_rows: Sequence[int] | None = None,
        consume: bool = False,
    ) -> jax.Array:
        del consume
        arr = self._require_live()
        return slice_subtile(arr, r0, s_mu, c0, s_nu, sharding_out, q_rows=q_rows)

    def put_subtile(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None:
        cur = self._require_live()
        self._arr = update_subtile(
            cur, arr, q0, r0, c0, rlo=rlo, rhi=rhi, clo=clo, chi=chi,
        )
        if delete and arr is not self._arr:
            collectives.release_host_spill(arr)

    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]:
        del agree
        cur = self._require_live()
        q_i, q1_i = _normalize_q_span(self.n_q, q, int(q) + 1)
        sl = self.get_device(q_i, q1_i)
        tmp = collectives.spill_to_q_host(sl, delete=(sl is not cur))
        try:
            slot = tmp.get_slot_host(0, agree=False)
            return {dev: np.array(buf, copy=True, order="C") for dev, buf in slot.items()}
        finally:
            collectives.release_host_spill(tmp)

    def put_host(self, q: int, slot_map) -> None:
        self._require_live()
        q_i, _ = _normalize_q_span(self.n_q, q, int(q) + 1)
        items = slot_map.items() if isinstance(slot_map, dict) else list(slot_map)
        loc_devices = _local_devices_for(self._sharding, self._mesh_xy)
        by_dev = {dev: np.ascontiguousarray(buf, dtype=self._dtype) for dev, buf in items}
        ordered = [(dev, by_dev[dev]) for dev in loc_devices if dev in by_dev]
        if not ordered:
            ordered = list(by_dev.items())
        arr_1q = collectives.restore_from_host(
            collectives.HostSpill(shape=(1, *self._shape[1:]), sharding=self._sharding, shards=ordered),
            consume=True,
        )
        self.put_device(q_i, arr_1q, delete=True)

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        arr = self._require_live()
        if consume:
            self._arr = None
        return arr

    def host_resident_bytes(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# Shared spill-backed base for HostQStore and DiskQStore
# ---------------------------------------------------------------------------

class _SpillQStoreBase(QStoreBase):
    """Common implementation for :class:`HostQStore` and :class:`DiskQStore`."""

    writable: bool = True

    def __init__(self, spill, *, mesh_xy=None) -> None:
        self._spill = spill
        self._shape = tuple(int(s) for s in spill.shape)
        self._dtype = np.dtype(spill.dtype)
        self._sharding = spill.sharding
        self._mesh_xy = _resolve_mesh(self._sharding, mesh_xy)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def sharding(self) -> Any:
        return self._sharding

    @property
    def mesh_xy(self):
        return self._mesh_xy

    @property
    def raw(self) -> Any:
        return self._spill

    def _read_target(self):
        return self._spill

    def _iter_target(self):
        return self._spill

    def is_deleted(self) -> bool:
        return bool(self._spill.is_deleted())

    def flush(self, *, agree: bool = False) -> None:
        self._spill.flush(agree=agree)

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        self._spill.check_errors(agree=agree, stage=stage)

    def release_slot(self, q0: int, q1: int | None = None) -> None:
        q0_i = max(0, int(q0))
        q1_i = min(self.n_q, (q0_i + 1) if q1 is None else int(q1))
        if q1_i > q0_i:
            collectives.release_q_slice(self._spill, q0_i, q1_i)

    def release(self) -> None:
        collectives.release_host_spill(self._read_target())

    def get_device(
        self,
        q0: int,
        q1: int | None = None,
        *,
        mesh_xy=None,
        consume: bool = False,
        copy_if_resident: bool = False,
    ) -> jax.Array:
        del mesh_xy, copy_if_resident
        q0_i, q1_i = _normalize_q_span(self.n_q, q0, q1)
        out = collectives.slice_host_spill(self._read_target(), q0_i, q1_i)
        if consume:
            jax.block_until_ready(out)
            self.release_slot(q0_i, q1_i)
        return out

    def put_device(
        self,
        q0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        writer=None,
        overlap: bool = True,
    ) -> None:
        if writer is not None:
            if isinstance(writer, AsyncQStoreWriter):
                writer.submit(self, q0, arr, delete=delete, overlap=overlap)
            else:
                writer.submit(self._spill, q0, arr, delete=delete, overlap=overlap)
            return
        collectives.write_q_host_slice(self._spill, q0, arr, delete=delete)

    def _get_subtile_3d(
        self,
        spill_3d,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        consume: bool = False,
    ) -> jax.Array:
        out_spec = getattr(sharding_out, "spec", None) if sharding_out is not None else None
        want_4d = bool(out_spec is not None and len(out_spec) == 4)
        sh_4d = sharding_out if want_4d else _sharding_4d_from_3d(sharding_out or self._sharding, self._mesh_xy)
        arr_4d = collectives.stream_q_host_subtile_4d(
            spill_3d, r0, s_mu, c0, s_nu, sh_4d, consume=consume,
        )
        if want_4d:
            return arr_4d
        sh_3d = sharding_out if sharding_out is not None else self._sharding
        return _squeeze_lead_axis0(arr_4d, sh_3d)

    def _get_subtile_4d(
        self,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        q_rows: Sequence[int] | None = None,
        consume: bool = False,
    ) -> jax.Array:
        r0_i, sm_i, c0_i, sn_i = int(r0), int(s_mu), int(c0), int(s_nu)
        loc_shape = _local_shard_shape(self._shape, self._sharding)
        mu_loc, nu_loc = int(loc_shape[2]), int(loc_shape[3])
        if r0_i < 0 or sm_i < 0 or r0_i + sm_i > mu_loc:
            raise IndexError(
                f"get_subtile rows [{r0_i}:{r0_i + sm_i}) out of bounds for local_rows={mu_loc}"
            )
        if c0_i < 0 or sn_i < 0 or c0_i + sn_i > nu_loc:
            raise IndexError(
                f"get_subtile cols [{c0_i}:{c0_i + sn_i}) out of bounds for local_cols={nu_loc}"
            )
        rows = list(range(self.n_q)) if q_rows is None else list(_normalize_row_indices(self.n_q, q_rows))
        sh_out = sharding_out if sharding_out is not None else self._sharding
        mesh = _resolve_mesh(sh_out, self._mesh_xy)
        spec_out = getattr(sh_out, "spec", None)
        px = _spec_axis_factor(mesh, spec_out, 2)
        py = _spec_axis_factor(mesh, spec_out, 3)
        out_shape = (len(rows), int(self._shape[1]), px * sm_i, py * sn_i)
        out = _zeros_sharded(out_shape, self._dtype, sh_out)
        if len(rows) == 0 or sm_i == 0 or sn_i == 0:
            return out
        loc_devices = _local_devices_for(sh_out, mesh)
        iter_target = self._iter_target()
        for out_i, (q_idx, (slot_map,)) in enumerate(
            collectives.iter_q_spill_slots(iter_target, q_indices=rows, flush_in=True, agree=True)
        ):
            local_shards = [
                (dev, np.ascontiguousarray(slot_map[dev][:, :, r0_i : r0_i + sm_i, c0_i : c0_i + sn_i]))
                for dev in loc_devices
            ]
            sl_dev = collectives.restore_from_host(
                collectives.HostSpill(shape=(1, int(self._shape[1]), px * sm_i, py * sn_i), sharding=sh_out, shards=local_shards),
                consume=True,
            )
            try:
                out = update_q_span(out, sl_dev, out_i, mesh)
            finally:
                if sl_dev is not out:
                    collectives.release_host_spill(sl_dev)
        if consume:
            jax.block_until_ready(out)
            for q_idx in dict.fromkeys(rows):
                self.release_slot(q_idx, q_idx + 1)
        return out

    def get_subtile(
        self,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        q_rows: Sequence[int] | None = None,
        consume: bool = False,
    ) -> jax.Array:
        if self.ndim == 3:
            if q_rows is not None:
                rows = _normalize_row_indices(self.n_q, q_rows)
                if not rows:
                    sh_out = sharding_out if sharding_out is not None else self._sharding
                    mesh = _resolve_mesh(sh_out, self._mesh_xy)
                    spec_out = getattr(sh_out, "spec", None)
                    want_4d = bool(spec_out is not None and len(spec_out) == 4)
                    px = _spec_axis_factor(mesh, spec_out, 2 if want_4d else 1)
                    py = _spec_axis_factor(mesh, spec_out, 3 if want_4d else 2)
                    empty_shape = (1, 0, px * int(s_mu), py * int(s_nu)) if want_4d else (0, px * int(s_mu), py * int(s_nu))
                    return _zeros_sharded(empty_shape, self._dtype, sh_out)
                view_spill = collectives.view_q_spill_rows(self._read_target(), list(rows))
                out = self._get_subtile_3d(view_spill, r0, s_mu, c0, s_nu, sharding_out, consume=False)
                if consume:
                    jax.block_until_ready(out)
                    for r in dict.fromkeys(rows):
                        self.release_slot(r, r + 1)
                return out
            out = self._get_subtile_3d(self._iter_target(), r0, s_mu, c0, s_nu, sharding_out, consume=consume)
            if consume and getattr(self, "_legacy_host_spill", None) is not None:
                jax.block_until_ready(out)
                self.release()
            return out
        if self.ndim == 4:
            return self._get_subtile_4d(r0, s_mu, c0, s_nu, sharding_out, q_rows=q_rows, consume=consume)
        raise ValueError(f"get_subtile supports 3D and 4D stores; got shape={self._shape}")

    def _put_subtile_4d(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None:
        q0_i, r0_i, c0_i = int(q0), int(r0), int(c0)
        if int(arr.ndim) != 4:
            raise ValueError(f"4D put_subtile requires 4D arr, got shape={arr.shape}")
        nq_sub = int(arr.shape[0])
        if q0_i < 0 or q0_i + nq_sub > self.n_q:
            raise IndexError(f"put_subtile q=[{q0_i}:{q0_i + nq_sub}) out of bounds for n_q={self.n_q}")
        if int(arr.shape[1]) != int(self._shape[1]):
            raise ValueError(f"put_subtile axis-1 {arr.shape[1]} != {self._shape[1]}")
        loc_dst = _local_shard_shape(self._shape, self._sharding)
        loc_sub = _local_shard_shape(tuple(int(s) for s in arr.shape), getattr(arr, "sharding", None))
        p_loc, mu_loc, nu_loc = int(loc_dst[1]), int(loc_dst[2]), int(loc_dst[3])
        s_mu, s_nu = int(loc_sub[2]), int(loc_sub[3])
        rlo_i = int(rlo)
        rhi_i = s_mu if rhi is None else int(rhi)
        clo_i = int(clo)
        chi_i = s_nu if chi is None else int(chi)
        if not (0 <= rlo_i <= rhi_i <= s_mu):
            raise IndexError(f"put_subtile row live [{rlo_i}:{rhi_i}) out of bounds for S_mu={s_mu}")
        if not (0 <= clo_i <= chi_i <= s_nu):
            raise IndexError(f"put_subtile col live [{clo_i}:{chi_i}) out of bounds for S_nu={s_nu}")
        dst_r0, dst_r1 = r0_i + rlo_i, r0_i + rhi_i
        dst_c0, dst_c1 = c0_i + clo_i, c0_i + chi_i
        if not (0 <= dst_r0 <= dst_r1 <= mu_loc):
            raise IndexError(f"put_subtile dest rows [{dst_r0}:{dst_r1}) out of bounds for mu_loc={mu_loc}")
        if not (0 <= dst_c0 <= dst_c1 <= nu_loc):
            raise IndexError(f"put_subtile dest cols [{dst_c0}:{dst_c1}) out of bounds for nu_loc={nu_loc}")
        if nq_sub == 0 or rhi_i == rlo_i or chi_i == clo_i:
            if delete:
                collectives.release_host_spill(arr)
            return

        tmp = collectives.spill_to_q_host(arr, delete=delete)
        try:
            for iq in range(nq_sub):
                q_idx = q0_i + iq
                src_slot = tmp.get_slot_host(iq, agree=False)
                if self._spill.slot_valid(q_idx):
                    dst_slot = self.get_host(q_idx, agree=False)
                else:
                    dst_slot = {
                        dev: np.zeros((1, p_loc, mu_loc, nu_loc), dtype=self._dtype, order="C")
                        for dev in src_slot
                    }
                out_slot: dict[Any, np.ndarray] = {}
                for dev, src_buf in src_slot.items():
                    dst_buf = dst_slot.get(dev)
                    if dst_buf is None:
                        dst_buf = np.zeros((1, p_loc, mu_loc, nu_loc), dtype=self._dtype, order="C")
                    elif not dst_buf.flags.writeable:
                        dst_buf = np.array(dst_buf, copy=True, order="C")
                    dst_buf[:, :, dst_r0:dst_r1, dst_c0:dst_c1] = src_buf[:, :, rlo_i:rhi_i, clo_i:chi_i]
                    out_slot[dev] = dst_buf
                self.put_host(q_idx, out_slot)
        finally:
            collectives.release_host_spill(tmp)

    def put_subtile(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None:
        if self.ndim == 3:
            loc_sub = _local_shard_shape(tuple(int(s) for s in arr.shape), getattr(arr, "sharding", None))
            s_mu, s_nu = int(loc_sub[1]), int(loc_sub[2])
            rlo_i = int(rlo)
            rhi_i = s_mu if rhi is None else int(rhi)
            clo_i = int(clo)
            chi_i = s_nu if chi is None else int(chi)
            self._prepare_subtile_slots_3d(int(q0), int(arr.shape[0]), rhi_i - rlo_i, chi_i - clo_i)
            collectives.write_q_host_subtile(
                self._spill, arr, int(r0), rlo_i, rhi_i, int(c0), clo_i, chi_i,
                q0=int(q0), delete=bool(delete),
            )
            return
        if self.ndim == 4:
            self._put_subtile_4d(
                q0, r0, c0, arr, delete=delete, rlo=rlo, rhi=rhi, clo=clo, chi=chi,
            )
            return
        raise ValueError(f"put_subtile supports 3D and 4D stores; got shape={self._shape}")

    def _prepare_subtile_slots_3d(self, q0: int, nq_sub: int, nr: int, nc: int) -> None:
        del q0, nq_sub, nr, nc

    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]:
        return self._spill.get_slot_host(int(q), agree=agree)

    def put_host(self, q: int, slot_map) -> None:
        self._spill.put_slot_host(int(q), slot_map)

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        return collectives.restore_any_host_spill(self._read_target(), consume=consume)


# ---------------------------------------------------------------------------
# Concrete backend 2: HostQStore (tier="host")
# ---------------------------------------------------------------------------

class HostQStore(_SpillQStoreBase):
    """RAM-backed store wrapping :class:`QHostSpill`, :class:`HostSpill`, or ``_HostSpillQView``."""

    tier: Tier = "host"

    def __init__(self, spill, *, mesh_xy=None) -> None:
        self._legacy_host_spill: collectives.HostSpill | None = None
        if isinstance(spill, collectives.HostSpill):
            self._legacy_host_spill = spill
            qview = collectives._HostSpillQView(spill)
            super().__init__(qview, mesh_xy=mesh_xy)
        elif isinstance(spill, collectives._HostSpillQView):
            self._legacy_host_spill = spill._host_spill
            super().__init__(spill, mesh_xy=mesh_xy)
        elif isinstance(spill, collectives.QHostSpill):
            super().__init__(spill, mesh_xy=mesh_xy)
        else:
            raise TypeError(
                f"HostQStore requires QHostSpill, HostSpill, or _HostSpillQView; got {type(spill).__name__}"
            )

    def _read_target(self):
        return self._legacy_host_spill if self._legacy_host_spill is not None else self._spill

    @property
    def q_shards(self):
        """Compatibility view of per-q host slots on the backing ``QHostSpill``."""
        return getattr(self._spill, "q_shards", None)

    def _iter_target(self):
        if self._legacy_host_spill is None:
            return self._spill
        # Build a zero-copy QHostSpill sharing the exact slot views of _HostSpillQView.
        return collectives.QHostSpill(
            shape=self._shape,
            dtype=self._dtype,
            sharding=self._sharding,
            q_shards=[self._spill.get_slot_host(q, agree=False) for q in range(self.n_q)],
        )

    def _prepare_subtile_slots_3d(self, q0: int, nq_sub: int, nr: int, nc: int) -> None:
        if self._legacy_host_spill is not None or not isinstance(self._spill, collectives.QHostSpill):
            return
        loc_shape = _local_shard_shape(self._shape, self._sharding)
        mu_loc, nu_loc = int(loc_shape[1]), int(loc_shape[2])
        if nr >= mu_loc and nc >= nu_loc:
            return
        loc_devices = _local_devices_for(self._sharding, self._mesh_xy)
        for iq in range(nq_sub):
            q_idx = q0 + iq
            if 0 <= q_idx < self.n_q and self._spill.q_shards[q_idx] is None:
                self._spill.q_shards[q_idx] = {
                    dev: np.zeros((1, mu_loc, nu_loc), dtype=self._dtype, order="C")
                    for dev in loc_devices
                }

    def put_device(
        self,
        q0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        writer=None,
        overlap: bool = True,
    ) -> None:
        if self._legacy_host_spill is not None:
            tmp = collectives.spill_to_q_host(arr, delete=delete)
            try:
                for iq in range(int(arr.shape[0])):
                    self._spill.put_slot_host(int(q0) + iq, tmp.get_slot_host(iq, agree=False))
            finally:
                collectives.release_host_spill(tmp)
            return
        super().put_device(q0, arr, delete=delete, writer=writer, overlap=overlap)

    def put_subtile(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None:
        if self._legacy_host_spill is not None:
            tmp = collectives.spill_to_q_host(arr, delete=delete)
            loc_sub = _local_shard_shape(tuple(int(s) for s in arr.shape), getattr(arr, "sharding", None))
            s_mu, s_nu = int(loc_sub[-2]), int(loc_sub[-1])
            rlo_i, rhi_i = int(rlo), (s_mu if rhi is None else int(rhi))
            clo_i, chi_i = int(clo), (s_nu if chi is None else int(chi))
            dst_r0, dst_r1 = int(r0) + rlo_i, int(r0) + rhi_i
            dst_c0, dst_c1 = int(c0) + clo_i, int(c0) + chi_i
            try:
                for iq in range(int(arr.shape[0])):
                    q_idx = int(q0) + iq
                    src_slot = tmp.get_slot_host(iq, agree=False)
                    dst_slot = self._spill.get_slot_host(q_idx, agree=False)
                    out_slot = {}
                    for dev, src_buf in src_slot.items():
                        buf = np.array(dst_slot[dev], copy=True, order="C")
                        buf[..., dst_r0:dst_r1, dst_c0:dst_c1] = src_buf[..., rlo_i:rhi_i, clo_i:chi_i]
                        out_slot[dev] = buf
                    self._spill.put_slot_host(q_idx, out_slot)
            finally:
                collectives.release_host_spill(tmp)
            return
        super().put_subtile(
            q0, r0, c0, arr, delete=delete, rlo=rlo, rhi=rhi, clo=clo, chi=chi,
        )

    def host_resident_bytes(self) -> int:
        if self.is_deleted():
            return 0
        if self._legacy_host_spill is not None:
            return sum(
                int(getattr(buf, "nbytes", 0))
                for _, buf in self._legacy_host_spill.shards
                if buf is not None
            )
        return int(collectives.q_host_spill_nbytes(self._spill))


# ---------------------------------------------------------------------------
# Concrete backend 3: DiskQStore (tier="disk")
# ---------------------------------------------------------------------------

class DiskQStore(_SpillQStoreBase):
    """POSIX scratch-backed store wrapping :class:`file_io.slab_io.QDiskSpill`."""

    tier: Tier = "disk"

    def __init__(self, spill, *, mesh_xy=None) -> None:
        if not collectives.is_disk_spill(spill):
            raise TypeError(f"DiskQStore requires a QDiskSpill, got {type(spill).__name__}")
        if isinstance(spill, collectives.QDiskSpillRowView):
            raise TypeError("Pass backing QDiskSpill and use .select_rows(...) or wrap_q_store(...)")
        super().__init__(spill, mesh_xy=mesh_xy)

    @property
    def scratch_dir(self) -> str | None:
        return getattr(self._spill, "scratch_dir", None)

    def prefetch(self, q: int | Sequence[int]) -> None:
        if self.is_deleted():
            return
        if isinstance(q, (int, np.integer)):
            self._spill.prefetch(int(q))
            return
        qs = [int(x) for x in q]
        if not qs:
            return
        if len(qs) > 1:
            scratch = getattr(self._spill, "_scratch", None)
            stride = int(getattr(self._spill, "slot_stride_bytes", 0) or 0)
            if scratch is not None and stride > 0 and hasattr(scratch, "advise_willneed"):
                if not getattr(scratch, "closed", False) and getattr(scratch, "fd", None) is not None:
                    ranges = tuple((int(q_i) * stride, stride) for q_i in qs[1:])
                    scratch.advise_willneed(ranges, max_bytes=int(collectives.PINNED_BURST_FLUSH_BYTES))
        self._spill.prefetch(qs[0])

    def host_resident_bytes(self) -> int:
        # Deterministic: QDiskSpill payloads live on disk; transient prefetch /
        # async write buffers vary across ranks and MUST NEVER be reported here.
        return 0


# ---------------------------------------------------------------------------
# Concrete backend 4: Hdf5ReadOnlyQStore (tier="disk", writable=False)
# ---------------------------------------------------------------------------

class Hdf5ReadOnlyQStore(QStoreBase):
    """Read-only HDF5-backed store duck-typed on ``DiskVStaticSource``-like sources.

    Never imports L1 ``file_io.restart_bundle`` — relies strictly on duck-typed
    ``open_session``, ``read_1q_3d`` / ``read_q`` / ``read_1q`` / ``read_q_span``,
    ``read_subtile_3d`` / ``read_subtile_2d``, and ``select_rows``.
    """

    tier: Tier = "disk"
    writable: bool = False

    def __init__(self, source, *, mesh_xy=None) -> None:
        self._source = source
        self._shape = tuple(int(s) for s in source.shape)
        self._dtype = np.dtype(source.dtype)
        self._sharding = getattr(source, "sharding", None)
        self._mesh_xy = _resolve_mesh(
            self._sharding,
            mesh_xy if mesh_xy is not None else getattr(source, "mesh_xy", None),
        )
        if self._sharding is None and self._mesh_xy is not None:
            spec = _FACE_SPEC_3D if len(self._shape) == 3 else (_FACE_SPEC_4D if len(self._shape) == 4 else P())
            self._sharding = NamedSharding(self._mesh_xy, spec)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def sharding(self) -> Any:
        return self._sharding

    @property
    def mesh_xy(self):
        return self._mesh_xy

    @property
    def raw(self) -> Any:
        return self._source

    @property
    def scratch_dir(self) -> str | None:
        return getattr(self._source, "scratch_dir", None)

    def is_deleted(self) -> bool:
        fn = getattr(self._source, "is_deleted", None)
        return bool(fn()) if callable(fn) else False

    def open_session(self, q_order: Sequence[int] | None = None):
        fn = getattr(self._source, "open_session", None)
        if callable(fn):
            return fn(q_order=q_order)
        return contextlib.nullcontext(self)

    def prefetch(self, q: int | Sequence[int]) -> None:
        fn = getattr(self._source, "prefetch", None)
        if not callable(fn):
            return
        if isinstance(q, (int, np.integer)):
            fn(int(q))
            return
        qs = [int(x) for x in q]
        if qs:
            fn(qs[0])

    def release(self) -> None:
        rel = getattr(self._source, "release", None)
        if callable(rel):
            rel()
            return
        dele = getattr(self._source, "delete", None)
        if callable(dele):
            dele()

    def _read_one_q(self, q_idx: int, mesh_xy=None) -> jax.Array:
        src = self._source
        mesh = mesh_xy if mesh_xy is not None else self._mesh_xy
        if hasattr(src, "read_1q_3d"):
            arr = src.read_1q_3d(int(q_idx), self._sharding)
        elif hasattr(src, "read_q"):
            arr = src.read_q(int(q_idx))
        elif hasattr(src, "read_1q"):
            arr = src.read_1q(int(q_idx), mesh)
        elif hasattr(src, "read_q_span"):
            arr = src.read_q_span(int(q_idx), int(q_idx) + 1, mesh)
        else:
            raise TypeError(f"Hdf5ReadOnlyQStore source {type(src).__name__} lacks a q-read method")
        if int(arr.ndim) == self.ndim - 1:
            arr = _expand_lead_axis0(arr, self._sharding)
        return arr

    def get_device(
        self,
        q0: int,
        q1: int | None = None,
        *,
        mesh_xy=None,
        consume: bool = False,
        copy_if_resident: bool = False,
    ) -> jax.Array:
        del consume, copy_if_resident
        q0_i, q1_i = _normalize_q_span(self.n_q, q0, q1)
        mesh = mesh_xy if mesh_xy is not None else self._mesh_xy
        if hasattr(self._source, "read_q_span"):
            return self._source.read_q_span(q0_i, q1_i, mesh)
        if q1_i - q0_i == 1:
            return self._read_one_q(q0_i, mesh)
        parts = [self._read_one_q(q_i, mesh) for q_i in range(q0_i, q1_i)]
        return concat_q_arrays(parts, mesh, release_parts=True)

    def _read_subtile_from_source(
        self,
        src,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
    ) -> jax.Array:
        out_spec = getattr(sharding_out, "spec", None) if sharding_out is not None else None
        want_4d = bool(self.ndim == 3 and out_spec is not None and len(out_spec) == 4)
        sh_3d = _sharding_3d_from_4d(sharding_out, self._mesh_xy) if want_4d else (sharding_out or self._sharding)
        if hasattr(src, "read_subtile_3d"):
            arr = src.read_subtile_3d(int(r0), int(s_mu), int(c0), int(s_nu), sh_3d)
            if want_4d and int(arr.ndim) == 3:
                return _expand_lead_axis0(arr, sharding_out)
            return arr
        if hasattr(src, "read_subtile_2d"):
            arr = src.read_subtile_2d(int(r0), int(s_mu), int(c0), int(s_nu), sharding_out or self._sharding)
            if want_4d and int(arr.ndim) == 3:
                return _expand_lead_axis0(arr, sharding_out)
            if (not want_4d) and self.ndim == 3 and int(arr.ndim) == 4 and int(arr.shape[0]) == 1:
                return _squeeze_lead_axis0(arr, sh_3d)
            return arr
        # Fallback for 4D or minimal sources: stream via get_device and slice subtile.
        full = Hdf5ReadOnlyQStore(src, mesh_xy=self._mesh_xy).materialize_device()
        try:
            return slice_subtile(full, r0, s_mu, c0, s_nu, sharding_out)
        finally:
            collectives.release_host_spill(full)

    def get_subtile(
        self,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        q_rows: Sequence[int] | None = None,
        consume: bool = False,
    ) -> jax.Array:
        del consume
        if q_rows is not None:
            rows = _normalize_row_indices(self.n_q, q_rows)
            if not rows:
                sh_out = sharding_out if sharding_out is not None else self._sharding
                mesh = _resolve_mesh(sh_out, self._mesh_xy)
                spec_out = getattr(sh_out, "spec", None)
                want_4d = bool(self.ndim == 3 and spec_out is not None and len(spec_out) == 4)
                px = _spec_axis_factor(mesh, spec_out, 2 if (want_4d or self.ndim == 4) else 1)
                py = _spec_axis_factor(mesh, spec_out, 3 if (want_4d or self.ndim == 4) else 2)
                if self.ndim == 4:
                    empty_shape = (0, int(self._shape[1]), px * int(s_mu), py * int(s_nu))
                elif want_4d:
                    empty_shape = (1, 0, px * int(s_mu), py * int(s_nu))
                else:
                    empty_shape = (0, px * int(s_mu), py * int(s_nu))
                return _zeros_sharded(empty_shape, self._dtype, sh_out)
            if hasattr(self._source, "select_rows"):
                sub_src = self._source.select_rows(list(rows))
                return self._read_subtile_from_source(sub_src, r0, s_mu, c0, s_nu, sharding_out)
            parts = [
                slice_subtile(self._read_one_q(r), r0, s_mu, c0, s_nu, _sharding_3d_from_4d(sharding_out, self._mesh_xy) if self.ndim == 3 else sharding_out)
                for r in rows
            ]
            merged = concat_q_arrays(parts, self._mesh_xy, release_parts=True)
            out_spec = getattr(sharding_out, "spec", None) if sharding_out is not None else None
            if self.ndim == 3 and out_spec is not None and len(out_spec) == 4:
                return _expand_lead_axis0(merged, sharding_out)
            return merged
        return self._read_subtile_from_source(self._source, r0, s_mu, c0, s_nu, sharding_out)

    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]:
        del agree
        q_i, q1_i = _normalize_q_span(self.n_q, q, int(q) + 1)
        arr = self.get_device(q_i, q1_i)
        tmp = collectives.spill_to_q_host(arr, delete=True)
        try:
            slot = tmp.get_slot_host(0, agree=False)
            return {dev: np.array(buf, copy=True, order="C") for dev, buf in slot.items()}
        finally:
            collectives.release_host_spill(tmp)

    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None:
        del q0, arr, delete, writer, overlap
        raise TypeError("Hdf5ReadOnlyQStore is read-only")

    def put_subtile(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None:
        del q0, r0, c0, arr, delete, rlo, rhi, clo, chi
        raise TypeError("Hdf5ReadOnlyQStore is read-only")

    def put_host(self, q: int, slot_map) -> None:
        del q, slot_map
        raise TypeError("Hdf5ReadOnlyQStore is read-only")

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        del consume
        fn = getattr(self._source, "materialize_device", None)
        if callable(fn):
            return fn()
        return self.get_device(0, self.n_q)

    def host_resident_bytes(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# Unified zero-copy QStoreRowView across all 4 backends
# ---------------------------------------------------------------------------

class QStoreRowView(QStoreBase):
    """Zero-copy read-only row-subset view over any :class:`QStoreBase`.

    Nested ``select_rows(...)`` calls flatten directly onto the original backing
    store. ``release()`` and ``release_slot(...)`` are non-owning no-ops so the
    backing store cannot be corrupted by a view's teardown.
    """

    writable: bool = False

    def __init__(self, base: QStoreBase, rows: Sequence[int]) -> None:
        if isinstance(base, QStoreRowView):
            norm = _normalize_row_indices(base.n_q, rows)
            self._base: QStoreBase = base._base
            self._rows: tuple[int, ...] = tuple(base._rows[r] for r in norm)
        else:
            self._base = base
            self._rows = _normalize_row_indices(base.n_q, rows)
        self._shape = (len(self._rows), *self._base.shape[1:])

    @property
    def tier(self) -> Tier:
        return self._base.tier

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._base.dtype

    @property
    def sharding(self) -> Any:
        return self._base.sharding

    @property
    def mesh_xy(self):
        return self._base.mesh_xy

    @property
    def raw(self) -> Any:
        return self._base.raw

    @property
    def scratch_dir(self) -> str | None:
        return self._base.scratch_dir

    @property
    def rows(self) -> tuple[int, ...]:
        return self._rows

    @property
    def backing(self) -> QStoreBase:
        return self._base

    def is_deleted(self) -> bool:
        return self._base.is_deleted()

    def open_session(self, q_order: Sequence[int] | None = None):
        if q_order is None:
            mapped: Sequence[int] = self._rows
        else:
            mapped = [self._rows[int(q)] for q in q_order]
        return self._base.open_session(q_order=mapped)

    def prefetch(self, q: int | Sequence[int]) -> None:
        if isinstance(q, (int, np.integer)):
            idx = int(q)
            if 0 <= idx < len(self._rows):
                self._base.prefetch(self._rows[idx])
            return
        mapped = [self._rows[int(i)] for i in q if 0 <= int(i) < len(self._rows)]
        if mapped:
            self._base.prefetch(mapped)

    def flush(self, *, agree: bool = False) -> None:
        self._base.flush(agree=agree)

    def check_errors(self, *, agree: bool = True, stage: str | None = None) -> None:
        self._base.check_errors(agree=agree, stage=stage)

    def release_slot(self, q0: int, q1: int | None = None) -> None:
        # Non-owning view: never free backing slots.
        del q0, q1

    def release(self) -> None:
        # Non-owning view: never free the backing store.
        return

    def get_device(
        self,
        q0: int,
        q1: int | None = None,
        *,
        mesh_xy=None,
        consume: bool = False,
        copy_if_resident: bool = False,
    ) -> jax.Array:
        del consume
        q0_i, q1_i = _normalize_q_span(self.n_q, q0, q1)
        sub_rows = self._rows[q0_i:q1_i]
        mesh = mesh_xy if mesh_xy is not None else self._base.mesh_xy
        if isinstance(self._base, DeviceQStore):
            arr = self._base._require_live()
            if (not copy_if_resident) and sub_rows == tuple(range(self._base.n_q)):
                return arr
            return take_q_rows(arr, sub_rows, mesh)
        if len(sub_rows) == 1:
            return self._base.get_device(sub_rows[0], sub_rows[0] + 1, mesh_xy=mesh, copy_if_resident=copy_if_resident)
        if sub_rows == tuple(range(sub_rows[0], sub_rows[0] + len(sub_rows))):
            return self._base.get_device(
                sub_rows[0], sub_rows[-1] + 1, mesh_xy=mesh, copy_if_resident=copy_if_resident,
            )
        parts = [self._base.get_device(r, r + 1, mesh_xy=mesh) for r in sub_rows]
        return concat_q_arrays(parts, mesh, release_parts=True)

    def get_subtile(
        self,
        r0: int,
        s_mu: int,
        c0: int,
        s_nu: int,
        sharding_out,
        *,
        q_rows: Sequence[int] | None = None,
        consume: bool = False,
    ) -> jax.Array:
        del consume
        if q_rows is not None:
            norm = _normalize_row_indices(self.n_q, q_rows)
            mapped = tuple(self._rows[r] for r in norm)
        else:
            mapped = self._rows
        return self._base.get_subtile(r0, s_mu, c0, s_nu, sharding_out, q_rows=mapped, consume=False)

    def get_host(self, q: int, *, agree: bool = True) -> dict[Any, np.ndarray]:
        q_i, _ = _normalize_q_span(self.n_q, q, int(q) + 1)
        return self._base.get_host(self._rows[q_i], agree=agree)

    def put_device(self, q0: int, arr: jax.Array, *, delete: bool = True, writer=None, overlap: bool = True) -> None:
        del q0, arr, delete, writer, overlap
        raise TypeError("QStoreRowView is read-only")

    def put_subtile(
        self,
        q0: int,
        r0: int,
        c0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        rlo: int = 0,
        rhi: int | None = None,
        clo: int = 0,
        chi: int | None = None,
    ) -> None:
        del q0, r0, c0, arr, delete, rlo, rhi, clo, chi
        raise TypeError("QStoreRowView is read-only")

    def put_host(self, q: int, slot_map) -> None:
        del q, slot_map
        raise TypeError("QStoreRowView is read-only")

    def materialize_device(self, *, consume: bool = False) -> jax.Array:
        del consume
        if self.n_q == 0:
            return _zeros_sharded(self._shape, self.dtype, self.sharding)
        return self.get_device(0, self.n_q)

    def host_resident_bytes(self) -> int:
        if self._base.tier != "host" or self._base.is_deleted():
            return 0
        if isinstance(self._base, HostQStore):
            if self._base._legacy_host_spill is not None:
                return self._base.host_resident_bytes()
            total = 0
            q_shards = self._base._spill.q_shards
            for b_q in dict.fromkeys(self._rows):
                slot = q_shards[b_q]
                if slot is not None:
                    for buf in slot.values():
                        total += int(getattr(buf, "nbytes", 0))
            return total
        return self._base.host_resident_bytes()


# ---------------------------------------------------------------------------
# AsyncQStoreWriter: zero-overhead pass-through on device, AsyncQHostWriter on host/disk
# ---------------------------------------------------------------------------

class AsyncQStoreWriter:
    """Uniform async writer context manager across ``device``, ``host``, and ``disk`` stores.

    * On ``device`` stores: zero-overhead synchronous pass-through (never creates
      an :class:`AsyncQHostWriter` or background thread).
    * On ``host`` / ``disk`` stores: wraps :class:`common.collectives.AsyncQHostWriter`
      and delegates lifecycle & agreed error surfacing directly to it.
    """

    def __init__(self, stores: QStoreBase | Sequence[QStoreBase | None] | None = None) -> None:
        self._inner: collectives.AsyncQHostWriter | None = None
        self._entered = False
        self._disk_spills: list[Any] = []
        self._needs_async = False

        if stores is not None:
            items = (stores,) if isinstance(stores, QStoreBase) else tuple(stores)
            for st in items:
                if st is not None:
                    self.register_store(st)

    def _ensure_inner(self) -> collectives.AsyncQHostWriter:
        if self._inner is None:
            self._inner = collectives.AsyncQHostWriter(disk_spills=self._disk_spills)
            if self._entered:
                self._inner.__enter__()
        return self._inner

    def register_store(self, store) -> None:
        if store is None:
            return
        if isinstance(store, QStoreBase):
            if store.tier == "device":
                return
            self._needs_async = True
            if store.tier == "disk" and store.writable:
                self.register_disk_spill(store.raw)
            return
        if collectives.is_q_spill(store):
            self._needs_async = True
            if collectives.is_disk_spill(store):
                self.register_disk_spill(store)

    def register_disk_spill(self, spill: Any) -> None:
        if spill is None:
            return
        raw = spill.raw if isinstance(spill, QStoreBase) else spill
        if raw is None:
            return
        self._needs_async = True
        if not any(existing is raw for existing in self._disk_spills):
            self._disk_spills.append(raw)
        if self._inner is not None:
            self._inner.register_disk_spill(raw)

    @property
    def d2h_done_on_submit(self) -> bool:
        if self._inner is None:
            return True
        return bool(self._inner.d2h_done_on_submit)

    @property
    def has_pending(self) -> bool:
        if self._inner is None:
            return False
        return bool(self._inner.has_pending)

    def __enter__(self) -> "AsyncQStoreWriter":
        self._entered = True
        if self._needs_async:
            self._ensure_inner()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._entered = False
        if self._inner is not None:
            return bool(self._inner.__exit__(exc_type, exc, tb))
        return False

    def submit(
        self,
        store,
        q0: int,
        arr: jax.Array,
        *,
        delete: bool = True,
        overlap: bool = True,
        flush_prior: bool = True,
    ) -> None:
        if isinstance(store, QStoreBase):
            if not store.writable:
                raise TypeError(f"{type(store).__name__} is read-only")
            if store.tier == "device":
                store.put_device(q0, arr, delete=delete)
                return
            if isinstance(store, HostQStore) and store._legacy_host_spill is not None:
                store.put_device(q0, arr, delete=delete)
                return
            if store.tier == "disk":
                self.register_disk_spill(store.raw)
            inner = self._ensure_inner()
            inner.submit(store.raw, q0, arr, delete=delete, overlap=overlap, flush_prior=flush_prior)
            return
        if collectives.is_disk_spill(store):
            self.register_disk_spill(store)
        inner = self._ensure_inner()
        inner.submit(store, q0, arr, delete=delete, overlap=overlap, flush_prior=flush_prior)

    def flush(self) -> None:
        if self._inner is not None:
            self._inner.flush()

    def discard(self) -> None:
        if self._inner is not None:
            self._inner.discard()


# ---------------------------------------------------------------------------
# Factories & predicates
# ---------------------------------------------------------------------------

def is_q_store(obj: Any) -> bool:
    """True when ``obj`` is a :class:`QStoreBase` instance."""
    return isinstance(obj, QStoreBase)


def allocate_q_store(
    shape: Sequence[int],
    dtype,
    sharding,
    *,
    tier: Tier,
    scratch_dir: str | None = None,
    tag: str = "qstore",
    preallocate: bool = False,
    expected_bytes: int | None = None,
) -> QStoreBase:
    """Allocate a writable :class:`QStore` on ``'device'``, ``'host'``, or ``'disk'``."""
    del expected_bytes
    tier_s = str(tier).strip().lower()
    if tier_s not in _VALID_TIERS:
        raise ValueError(f"allocate_q_store: invalid tier {tier!r}; expected one of {sorted(_VALID_TIERS)}")
    shape_t = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    if tier_s == "device":
        arr = _zeros_sharded(shape_t, dt, sharding)
        return DeviceQStore(arr)
    if tier_s == "host":
        spill = collectives.allocate_q_host_spill(shape_t, dt, sharding, preallocate=bool(preallocate))
        return HostQStore(spill)
    sdir = collectives.resolve_scratch_dir(scratch_dir)
    spill = collectives.allocate_q_disk_spill(shape_t, dt, sharding, scratch_dir=sdir, tag=str(tag))
    return DiskQStore(spill)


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
    if hasattr(obj, "open_session") and (
        hasattr(obj, "read_1q_3d")
        or hasattr(obj, "read_q")
        or hasattr(obj, "read_q_span")
        or hasattr(obj, "read_1q")
    ):
        return Hdf5ReadOnlyQStore(obj, mesh_xy=mesh_xy)
    raise TypeError(f"wrap_q_store: unsupported object type {type(obj).__name__}")


__all__ = [
    "AsyncQStoreWriter",
    "DeviceQStore",
    "DiskQStore",
    "Hdf5ReadOnlyQStore",
    "HostQStore",
    "QStore",
    "QStoreBase",
    "QStoreRowView",
    "Tier",
    "allocate_q_store",
    "concat_q_arrays",
    "copy_q_array",
    "is_q_store",
    "pad_q_array",
    "slice_q_span",
    "slice_subtile",
    "take_q_rows",
    "update_q_span",
    "update_subtile",
    "wrap_q_store",
]
