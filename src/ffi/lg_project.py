"""Native fused shard-local little-group Reynolds projector FFI (``lorrax_lg_project``).

One XLA FFI custom call per tau node over ``src/ffi/cpp/lg_project/``:
  - CUDA / ROCM: leg-neutral run-time-compiled kernel (NVRTC / hipRTC), zero
    D2H copy, zero stream sync, zero intermediate buffers.
  - CPU host: OpenMP C++ handler with identical operand/attribute contract.

No environment dial selects this kernel; :func:`xla_reference` provides an
explicit scoped context for gating against the exact XLA route on the same
device (analogous to :func:`ffi.fft.xla_reference`).
"""
from __future__ import annotations

from contextlib import contextmanager
import threading

import jax
import jax.numpy as jnp

from ffi.common import ffi_loader
from lxkit import FFI_PLATFORM_MAP, device_vendor

LG_PROJECT_TARGET = "lorrax_lg_project"


class _ThreadLocalFlag(threading.local):
    """Per-thread flag supporting ``bool(lg_project._XLA_REFERENCE)``."""

    def __bool__(self) -> bool:
        return bool(getattr(self, "depth", 0) > 0)


#: Explicit scoped XLA-reference toggle for gating tests (thread-local, no environment dial).
_XLA_REFERENCE = _ThreadLocalFlag()
#: platform -> usability cache (checked after _XLA_REFERENCE).
_PROBE_CACHE: dict[str, bool] = {}


@contextmanager
def xla_reference():
    """Force the exact XLA fallback for little-group projection inside this block."""
    prev = getattr(_XLA_REFERENCE, "depth", 0)
    _XLA_REFERENCE.depth = prev + 1
    try:
        yield
    finally:
        _XLA_REFERENCE.depth = prev


def _cache_dir() -> str:
    from lxkit import user_cache_dir
    return str(user_cache_dir("lg_project"))


def _mesh_platform(mesh) -> str | None:
    if mesh is None:
        return None
    devs = mesh.devices.flat
    if not len(devs):
        return None
    return FFI_PLATFORM_MAP.get(device_vendor(devs[0]))


def is_lg_project_available(mesh) -> bool:
    """Return True iff ``lorrax_lg_project`` is usable on ``mesh``'s platform."""
    if _XLA_REFERENCE:
        return False
    platform = _mesh_platform(mesh)
    if platform is None:
        return False
    cached = _PROBE_CACHE.get(platform)
    if cached is not None:
        return cached
    usable, _reason = ffi_loader.probe_target(LG_PROJECT_TARGET, platform)
    ok = bool(usable)
    _PROBE_CACHE[platform] = ok
    return ok


def lg_project_local(
    plus,
    partner,
    x_idx,
    y_idx,
    local_x,
    local_y,
    wraps,
    op_offsets,
    op_ids,
    op_anti,
    parent_mode,
    parent_scale,
    q_frac,
    q2_int,
    *,
    partner_transposed: bool = False,
):
    """Invoke ``lorrax_lg_project`` on local shard tiles ``(B, ml, nl)``.

    Must be called inside a ``shard_map`` body (or on single-device local shards)
    where ``plus`` and ``partner`` have identical 3D complex shape ``(B, ml, nl)``.
    Returns ``(w_out, wt_out)`` of the same shape and complex dtype.
    """
    out_spec = jax.ShapeDtypeStruct(plus.shape, plus.dtype)
    call = jax.ffi.ffi_call(
        LG_PROJECT_TARGET,
        (out_spec, out_spec),
        vmap_method="sequential",
    )
    return call(
        plus,
        partner,
        jnp.asarray(x_idx, dtype=jnp.int32),
        jnp.asarray(y_idx, dtype=jnp.int32),
        jnp.asarray(local_x, dtype=jnp.int32),
        jnp.asarray(local_y, dtype=jnp.int32),
        jnp.asarray(wraps, dtype=jnp.int32),
        jnp.asarray(op_offsets, dtype=jnp.int32),
        jnp.asarray(op_ids, dtype=jnp.int32),
        jnp.asarray(op_anti, dtype=jnp.int32),
        jnp.asarray(parent_mode, dtype=jnp.int32),
        jnp.asarray(parent_scale, dtype=jnp.float64),
        jnp.asarray(q_frac, dtype=jnp.float64),
        jnp.asarray(q2_int, dtype=jnp.int32),
        partner_transposed=int(bool(partner_transposed)),
        cubin_dir=_cache_dir(),
    )


__all__ = [
    "LG_PROJECT_TARGET",
    "is_lg_project_available",
    "lg_project_local",
    "xla_reference",
]
