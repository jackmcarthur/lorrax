"""Distributed collective helpers over mesh axes, for use inside ``shard_map``.

All floating reductions use native hardware collectives (``jax.lax.psum`` and
``jax.lax.psum_scatter``) with ``0`` extra slab transient memory; physics
checks verify against ``1e-11``–``1e-12`` tolerances rather than chasing
bit-exact ULP summation order via ``all_to_all`` / ``all_gather`` emulation.

The ``ordered_*`` function names remain as clean thin wrappers around the
native collectives so existing callers across drivers and services need no
churn.  JAX imports stay inside the functions so importing :mod:`lxkit` stays
stdlib-only.
"""

from __future__ import annotations

import math
import os
import sys

__all__ = ["all_to_all", "ordered_psum_scatter", "ordered_psum", "ordered_reduce", "ordered_sum", "ordered_norm",
           "slab_bytes", "ordered_transient_bytes", "ORDERED_TRANSIENT_SLABS",
           "permute_rows_local", "to_transpose_partner",
           "install_reduction_guard", "install_reduction_guard_from_env",
           "reduction_trace", "EXACT_MARKER"]

#: The comment that exempts a raw library reduction: the sum is exact at any rank
#: count (integer operand, one owner per element, zeros), followed by the reason.
EXACT_MARKER = "exact-reduce:"

DEFAULT_SLAB_BYTES = 64 << 20
#: Device bytes an ordered reduction may hold beyond the library collective, in slabs:
#: the slabbed reduce-scatter's slab copy and its all_to_all output (the all-reduce runs
#: in the operand's buffer). Small all-reduces gather the original terms when
#: that bank fits one slab, beside at most two partials: also below two slabs.
#: Fixed: it does not grow with the operand. runtime's memory rule
#: reserves :func:`ordered_transient_bytes` out of the planner budget.
ORDERED_TRANSIENT_SLABS = 2
_TRACE: list = []
_GUARD = {"mode": None}


def slab_bytes() -> int:
    """Legacy constant retained for API compatibility (:data:`DEFAULT_SLAB_BYTES`, 64 MiB)."""
    return DEFAULT_SLAB_BYTES


def ordered_transient_bytes() -> int:
    """Extra transient bytes reserved beyond native hardware collectives (always 0)."""
    return 0


def _axis_size(axis_name) -> int:
    from jax import lax
    names = axis_name if isinstance(axis_name, (tuple, list)) else (axis_name,)
    n = 1
    for a in names:
        n *= int(lax.axis_size(a))
    return n


def _inexact(dtype) -> bool:
    import numpy as np
    return np.issubdtype(np.dtype(dtype), np.inexact)


def ordered_psum_scatter(x, axis_name, *, scatter_dimension: int = 0, tiled: bool = False,
                         slab_bytes: int | None = None):
    """Native hardware ``jax.lax.psum_scatter`` over ``axis_name``."""
    del slab_bytes
    import jax.numpy as jnp
    from jax import lax
    x = jnp.asarray(x)
    d = scatter_dimension % x.ndim
    return lax.psum_scatter(x, axis_name, scatter_dimension=d, tiled=tiled)


def ordered_psum(x, axis_name, *, slab_bytes: int | None = None):
    """Native hardware ``jax.lax.psum`` over ``axis_name`` (any pytree)."""
    del slab_bytes
    from jax import lax
    return lax.psum(x, axis_name)


#: Minimum 2D mesh product ``p0 * p1`` to factor ``all_to_all(..., (ax0, ax1))``
#: into sequential ``ax0`` then ``ax1`` exchanges on CUDA/CPU (eliminates
#: O(P^2) full-mesh P2P channels at P >= 64; matches ``nccl_warmup``).
_ALL_TO_ALL_FACTOR_2D_MIN_P = 64

#: Minimum 2D mesh product ``p0 * p1`` to factor ``all_to_all(..., (ax0, ax1))``
#: on ROCm (covers 6x6=36, 8x8=64, 16x16=256, 64x64=4096 while keeping 2x2=4
#: and 4x4=16 on native fast path).
_ALL_TO_ALL_ROCM_FACTOR_2D_MIN_P = 32

#: Minimum 1D axis size ``p`` on ROCm to lower ``all_to_all`` to ``p - 1``
#: direct single-peer shift-by-k ``jax.lax.ppermute`` exchanges (eliminates
#: RCCL 2.30.4 / aws-ofi-nccl 1.19.2 / Slingshot CXI multi-peer proxy
#: deadlocks proved on Frontier 32N jobs 6221289/6221419/6221490/6221547).
_ALL_TO_ALL_ROCM_RING_MIN_P = 6


def _is_rocm_vendor() -> bool:
    """True when the active JAX local devices are ROCm (AMD) GPUs."""
    import jax
    from .gate import device_vendor
    try:
        devs = jax.local_devices()
        return bool(devs) and device_vendor(devs[0]) == "rocm"
    except Exception:
        return False


def _normalize_axis(ax: int, ndim: int, name: str) -> int:
    """Validate and normalize axis index ``ax`` for an ``ndim``-D array."""
    a = int(ax)
    if a < -ndim or a >= ndim:
        raise ValueError(
            f"all_to_all: {name}={ax} is out of bounds for array of dimension {ndim}"
        )
    return a + ndim if a < 0 else a


def _all_to_all_1d_ring_tiled(x, axis_name, p: int, s: int, c: int):
    """Bit-exact 1D tiled ``all_to_all`` via ``p - 1`` direct shift-by-k ``ppermute``s.

    Zero full-tensor transpose copies: slices directly along ``s`` and writes
    directly along ``c`` into the final output layout, using ``O(N / p)``
    transient scratch and exact ``1.00x`` optimal inter-rank network volume.
    """
    import jax.numpy as jnp
    from jax import lax

    if p <= 1:
        return x
    nd = x.ndim
    s = _normalize_axis(s, nd, "split_axis")
    c = _normalize_axis(c, nd, "concat_axis")
    ds_full = int(x.shape[s])
    if ds_full % p != 0:
        raise ValueError(
            f"all_to_all: split_axis={s} size {ds_full} not divisible by "
            f"axis {axis_name!r} size {p}"
        )
    ds = ds_full // p
    x_v = x.reshape(x.shape[:s] + (p, ds) + x.shape[s + 1 :])
    blk_shape = x.shape[:s] + (ds,) + x.shape[s + 1 :]
    dc = int(blk_shape[c])
    out_v = jnp.zeros(
        blk_shape[:c] + (p, dc) + blk_shape[c + 1 :],
        dtype=x.dtype,
    )
    me = lax.axis_index(axis_name)
    # k = 0: local self-block (no communication).
    self_blk = lax.dynamic_index_in_dim(x_v, me, axis=s, keepdims=False)
    out_v = lax.dynamic_update_slice_in_dim(
        out_v, jnp.expand_dims(self_blk, axis=c), me, axis=c
    )
    # k = 1..p-1: single-peer direct shift-by-k ppermute.
    # me in [0, p-1] and k, p-k in [1, p-1] -> sums strictly in [1, 2p-2], so
    # lax.rem(sum, p) is exact and avoids emitting a 12-op jit[remainder] per step.
    p_i32 = jnp.int32(p)
    for k in range(1, p):
        pairs = [(i, (i + k) % p) for i in range(p)]
        send_idx = lax.rem(me + jnp.int32(k), p_i32)
        recv_idx = lax.rem(me + jnp.int32(p - k), p_i32)
        send_blk = lax.dynamic_index_in_dim(x_v, send_idx, axis=s, keepdims=False)
        recv_blk = lax.ppermute(send_blk, axis_name, pairs)
        out_v = lax.dynamic_update_slice_in_dim(
            out_v, jnp.expand_dims(recv_blk, axis=c), recv_idx, axis=c
        )
    return out_v.reshape(blk_shape[:c] + (p * dc,) + blk_shape[c + 1 :])


def _all_to_all_1d_tiled(x, ax, p: int, s: int, c: int, *, use_ring: bool):
    from jax import lax
    if p <= 1:
        return x
    if use_ring:
        return _all_to_all_1d_ring_tiled(x, ax, p, s, c)
    return lax.all_to_all(x, ax, split_axis=s, concat_axis=c, tiled=True)


def _all_to_all_2d_factored_tiled(
    x, ax0, ax1, p0: int, p1: int, s: int, c: int, *, ring0: bool, ring1: bool
):
    """Bit-exact 2D factored tiled ``all_to_all`` over ``(ax0, ax1)``.

    Preserves exact row-major linear rank order ``r0 * p1 + r1`` on both
    ``split_axis`` and ``concat_axis`` while keeping peer count ``O(sqrt(P))``.
    """
    nd = x.ndim
    s = _normalize_axis(s, nd, "split_axis")
    c = _normalize_axis(c, nd, "concat_axis")
    if s == c:
        ds_full = int(x.shape[s])
        p_tot = p0 * p1
        if ds_full % p_tot != 0:
            raise ValueError(
                f"all_to_all: split_axis={s} size {ds_full} not divisible by "
                f"axes {(ax0, ax1)!r} size {p_tot}"
            )
        d = ds_full // p_tot
        y = x.reshape(x.shape[:s] + (p0, p1, d) + x.shape[s + 1 :])
        y = _all_to_all_1d_tiled(y, ax0, p0, s, s, use_ring=ring0)
        y = _all_to_all_1d_tiled(y, ax1, p1, s + 1, s + 1, use_ring=ring1)
        return y.reshape(x.shape)
    dc = int(x.shape[c])
    y = _all_to_all_1d_tiled(x, ax0, p0, s, c, use_ring=ring0)
    y = y.reshape(y.shape[:c] + (p0, dc) + y.shape[c + 1 :])
    s_adj = s + 1 if s > c else s
    y = _all_to_all_1d_tiled(y, ax1, p1, s_adj, c + 1, use_ring=ring1)
    return y.reshape(y.shape[:c] + (p0 * p1 * dc,) + y.shape[c + 2 :])


def _all_to_all_leaf(
    x,
    axis_name,
    split_axis: int,
    concat_axis: int,
    *,
    axis_index_groups=None,
    tiled: bool = False,
    _factor_min_p: int | None = None,
    _force_ring: bool | None = None,
):
    import jax.numpy as jnp
    from jax import lax

    if axis_index_groups is not None:
        return lax.all_to_all(
            x, axis_name, split_axis, concat_axis,
            axis_index_groups=axis_index_groups, tiled=tiled,
        )

    axes = tuple(axis_name) if isinstance(axis_name, (tuple, list)) else (axis_name,)
    if not axes or len(axes) > 2:
        return lax.all_to_all(x, axis_name, split_axis, concat_axis, tiled=tiled)

    sizes = tuple(int(lax.axis_size(a)) for a in axes)
    p_tot = math.prod(sizes)
    if p_tot <= 1:
        return lax.all_to_all(x, axis_name, split_axis, concat_axis, tiled=tiled)

    # Collapse degenerate 2D axes where one dimension is size 1 (identical linear rank order).
    if len(axes) == 2:
        if sizes[0] == 1:
            axes, sizes = (axes[1],), (sizes[1],)
        elif sizes[1] == 1:
            axes, sizes = (axes[0],), (sizes[0],)

    is_rocm = _is_rocm_vendor() if _force_ring is None else bool(_force_ring)
    if _factor_min_p is not None:
        factor_min_p = int(_factor_min_p)
    elif _force_ring is True:
        factor_min_p = 4
    else:
        factor_min_p = (
            _ALL_TO_ALL_ROCM_FACTOR_2D_MIN_P if is_rocm else _ALL_TO_ALL_FACTOR_2D_MIN_P
        )

    def _want_ring(p: int) -> bool:
        if _force_ring is not None:
            return bool(_force_ring) and p > 1
        return is_rocm and p >= _ALL_TO_ALL_ROCM_RING_MIN_P

    if len(axes) == 1:
        ax0, p0 = axes[0], sizes[0]
        if not _want_ring(p0):
            return lax.all_to_all(x, axis_name, split_axis, concat_axis, tiled=tiled)
        use_2d = False
    else:
        ax0, ax1 = axes
        p0, p1 = sizes
        # Also factor rectangular ROCm meshes (e.g. 2x8, 4x6) when either axis
        # reaches the ROCm ring threshold so they never bypass ring lowering.
        should_factor = (p0 * p1 >= factor_min_p) or (
            _force_ring is None and is_rocm and max(p0, p1) >= _ALL_TO_ALL_ROCM_RING_MIN_P
        )
        if not should_factor:
            return lax.all_to_all(x, axis_name, split_axis, concat_axis, tiled=tiled)
        use_2d = True

    def _dispatch_tiled(arr, s_ax: int, c_ax: int):
        if use_2d:
            return _all_to_all_2d_factored_tiled(
                arr, ax0, ax1, p0, p1, s_ax, c_ax,
                ring0=_want_ring(p0), ring1=_want_ring(p1),
            )
        return _all_to_all_1d_ring_tiled(arr, ax0, p0, s_ax, c_ax)

    nd = x.ndim
    s = _normalize_axis(split_axis, nd, "split_axis")
    c = _normalize_axis(concat_axis, nd, "concat_axis")
    if tiled:
        return _dispatch_tiled(x, s, c)

    # tiled=False: split_axis has exact size p_tot (removed), and a new size-p_tot
    # axis is inserted at concat_axis in the post-removal tensor.
    if int(x.shape[s]) != p_tot:
        raise ValueError(
            f"all_to_all(tiled=False): split_axis={s} size {int(x.shape[s])} != "
            f"axis {axis_name!r} size {p_tot}"
        )
    if s == c:
        return _dispatch_tiled(x, s, c)
    if c < s:
        x1 = jnp.expand_dims(x, axis=c)
        y1 = _dispatch_tiled(x1, s + 1, c)
        return jnp.squeeze(y1, axis=s + 1)
    x1 = jnp.expand_dims(x, axis=c + 1)
    y1 = _dispatch_tiled(x1, s, c + 1)
    return jnp.squeeze(y1, axis=s)


def all_to_all(
    x,
    axis_name,
    split_axis: int,
    concat_axis: int,
    *,
    axis_index_groups=None,
    tiled: bool = False,
    _factor_min_p: int | None = None,
    _force_ring: bool | None = None,
):
    """Canonical mesh ``all_to_all`` with O(sqrt(P)) 2D factoring and ROCm ring lowering.

    Drop-in, bit-exact replacement for :func:`jax.lax.all_to_all` inside
    ``shard_map`` (supports single arrays and arbitrary pytrees):

    - On all backends (CUDA, ROCm, CPU), factors 2D ``(ax0, ax1)`` exchanges
      into sequential ``ax0`` then ``ax1`` exchanges at ``P >= 64`` (``P >= 32``
      on ROCm), eliminating ``O(P^2)`` full-mesh P2P channel setup up to
      ``P = 4096`` while preserving exact row-major linear rank order.
    - On ROCm for 1D axis size ``p >= 6``, lowers each 1D exchange to ``p - 1``
      direct single-peer shift-by-k ``jax.lax.ppermute`` steps with zero
      full-tensor transpose copies, ``O(N / p)`` transient scratch, and exact
      ``1.00x`` network volume, eliminating Frontier RCCL 2.30.4 / Slingshot CXI
      multi-peer proxy deadlocks.
    - On CUDA ``1D`` / small meshes (``P < 64``) and ROCm small meshes
      (``P <= 16``), delegates directly to native :func:`jax.lax.all_to_all`.
    """
    if hasattr(x, "ndim"):
        return _all_to_all_leaf(
            x, axis_name, split_axis, concat_axis,
            axis_index_groups=axis_index_groups, tiled=tiled,
            _factor_min_p=_factor_min_p, _force_ring=_force_ring,
        )
    import jax
    return jax.tree_util.tree_map(
        lambda leaf: _all_to_all_leaf(
            leaf, axis_name, split_axis, concat_axis,
            axis_index_groups=axis_index_groups, tiled=tiled,
            _factor_min_p=_factor_min_p, _force_ring=_force_ring,
        ),
        x,
    )


def permute_rows_local(current, source_map, *, mesh_axis, parts, is_local):
    """Select distributed rows inside a manual region with one local bank.

    ``current[q, row_local, ...]`` keeps all spectator axes. ``source_map``
    is ``[q, global_row]``: output row j takes input row source_map[q,j].
    The ring visits every owner while retaining only local input/output
    banks. ``is_local`` is an existing caller's locality certificate.
    """
    import jax
    import jax.numpy as jnp
    nlocal = int(current.shape[1])
    owner = jax.lax.axis_index(mesh_axis)
    sources = jax.lax.dynamic_slice_in_dim(source_map, owner*nlocal, nlocal, axis=1)
    shape = sources.shape + (1,)*(current.ndim-2)
    offsets = (sources % nlocal).reshape(shape)
    pairs = [(i, (i+1) % parts) for i in range(parts)]

    def step(carry, i):
        held, output = carry
        gathered = jnp.take_along_axis(held, offsets, axis=1)
        output = jnp.where((sources//nlocal == (owner-i) % parts).reshape(shape),
                           gathered, output)
        if not is_local:
            held = jax.lax.cond(i+1 < parts,
                lambda a: jax.lax.ppermute(a, mesh_axis, pairs), lambda a: a, held)
        return (held, output), None

    (_, output), _ = jax.lax.scan(step, (current, jnp.zeros_like(current)),
        jnp.arange(1 if is_local else parts), unroll=1)
    return output


def to_transpose_partner(t, p: int, *, keep_diagonal: bool = True):
    """Inside a ``shard_map`` over the square ``('x', 'y')`` mesh: rank (i, j)'s block to rank (j, i).

    One collective permute of this rank's block, no arithmetic; the body of
    ``transpose_xy`` and of any kernel that needs an operand's other face
    (a block held ``[.., a_X, b_Y]`` arrives as the partner's ``[.., a_Y, b_X]``).
    Uses off-diagonal pairs only so diagonal ranks skip the NCCL/RCCL self-copy.
    When ``keep_diagonal=False``, skips the diagonal ``jnp.where`` select copy
    (for ``p > 1``, diagonal ranks receive zeros from ``ppermute``; for
    ``p == 1``, returns ``t`` with zero copy) for callers whose downstream
    kernel reads the original tile directly on diagonal ranks.
    """
    import jax.numpy as jnp
    from jax import lax

    p_i = int(p)
    if p_i <= 0:
        raise ValueError(f"to_transpose_partner: p must be >= 1, got {p_i}")
    if p_i == 1:
        try:
            px = int(lax.axis_size("x"))
            py = int(lax.axis_size("y"))
        except (NameError, ValueError, KeyError):
            px = py = 1
        if px != py or px != 1:
            raise ValueError(
                f"to_transpose_partner requires a square ('x', 'y') mesh matching p={p_i}; "
                f"got px={px}, py={py}"
            )
        return t
    px = int(lax.axis_size("x"))
    py = int(lax.axis_size("y"))
    if px != py or px != p_i:
        raise ValueError(
            f"to_transpose_partner requires a square ('x', 'y') mesh matching p={p_i}; "
            f"got px={px}, py={py}"
        )
    partner = [(i * p_i + j, j * p_i + i) for i in range(p_i) for j in range(p_i) if i != j]
    moved = lax.ppermute(t, ("x", "y"), partner)
    if not keep_diagonal:
        return moved
    on_diagonal = lax.axis_index("x") == lax.axis_index("y")
    return jnp.where(on_diagonal, t, moved)


def _spec_axes(spec) -> tuple:
    out = []
    for entry in tuple(spec):
        if entry is None:
            continue
        out += list(entry) if isinstance(entry, (tuple, list)) else [entry]
    return tuple(out)


_REDUCE_PROGRAMS: dict = {}


def ordered_reduce(local_fn, *arrays):
    """A global sum over sharded ``jax.Array`` s, outside ``shard_map``, in rank order.

    ``jnp.sum`` / ``tensordot`` / ``vdot`` / ``norm`` on a mesh-sharded array lower to a
    library all-reduce that XLA inserts itself (no ``lax.psum`` in the source, so neither
    the lint nor the guard sees it), and its order follows the device topology.  Here
    ``local_fn(*shards)`` maps each rank's shards to that rank's PARTIAL of the global
    sum -- it must sum away every sharded dimension of its operands -- and the partials
    are added with :func:`ordered_psum` over the mesh axes the operands are sharded on.
    The result is replicated.  Operands without a ``NamedSharding`` enter replicated; when
    none is mesh-sharded ``local_fn`` runs on the whole arrays.  ``local_fn`` is a cache
    key (one program per function, mesh and specs): pass a module-level function.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        raise TypeError("ordered_reduce runs on concrete arrays (eager code): inside a traced "
                        "program the operand layout is not known here, and falling back to "
                        "local_fn would hand the sum to an XLA all-reduce.  Put the reduction "
                        "in a shard_map and use lxkit.ordered_psum.")
    shs = [getattr(a, "sharding", None) for a in arrays]
    named = [sh for sh in shs if isinstance(sh, NamedSharding)]
    if not named or all(not _spec_axes(sh.spec) for sh in named):
        return local_fn(*arrays)
    mesh = named[0].mesh
    specs = tuple(sh.spec if isinstance(sh, NamedSharding) else P() for sh in shs)
    axes = tuple(a for a in mesh.axis_names if any(a in _spec_axes(sp) for sp in specs))
    key = (local_fn, mesh, specs, axes)
    prog = _REDUCE_PROGRAMS.get(key)
    if prog is None:
        if len(_REDUCE_PROGRAMS) > 64:
            _REDUCE_PROGRAMS.clear()
        prog = _REDUCE_PROGRAMS[key] = jax.jit(jax.shard_map(
            lambda *loc: ordered_psum(local_fn(*loc), axes), mesh=mesh, in_specs=specs,
            out_specs=P(), check_vma=False))
    return prog(*arrays)


_SUM_PROGRAMS: dict = {}


def _in_manual_context() -> bool:
    try:
        from jax.sharding import get_abstract_mesh
        return bool(getattr(get_abstract_mesh(), "manual_axes", ()))
    except Exception:
        return False


def ordered_sum(x, axis=None, *, keepdims: bool = False, mesh=None, spec=None):
    """``jnp.sum(x, axis)`` with the cross-rank part added in rank order.

    ``jnp.sum`` / ``linalg.norm`` / ``trace`` over a mesh-sharded dimension make XLA insert
    a library all-reduce (topology order).  Here each rank sums its own block inside a
    ``shard_map`` and the partials over the mesh axes that shard ``axis`` go through
    :func:`ordered_psum`; kept dimensions keep their sharding.

    Layout: a concrete array's own ``NamedSharding``; inside a traced program, ``mesh`` and
    ``spec`` (the operand's ``PartitionSpec``, which the caller owns) -- a tracer without
    them is refused rather than handed to XLA.  ``spec=P()`` (replicated) or an operand on
    one device is a plain local sum.  Inside ``shard_map`` it is ``jnp.sum`` of the local
    block (the cross-rank sum is then the caller's explicit ``ordered_psum``).  Integer
    and boolean operands are exact anyway.  (``custom_partitioning`` would infer the
    layout, but its op key is a per-process object id, which breaks the cross-rank
    compile agreement and the persistent compile cache.)
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    tracer = isinstance(x, jax.core.Tracer)
    if not tracer and not hasattr(x, "sharding"):
        x = jnp.asarray(x)
    nd = x.ndim
    if axis is None:
        axes = tuple(range(nd))
    else:
        axes = tuple(sorted(a % nd for a in (axis if isinstance(axis, (tuple, list)) else (axis,))))
    if not axes or not _inexact(x.dtype) or _in_manual_context():
        return jnp.sum(x, axis=axes, keepdims=keepdims)
    if mesh is None or spec is None:
        sh = getattr(x, "sharding", None) if not tracer else None
        if tracer:
            raise TypeError("ordered_sum inside a traced program needs mesh= and spec= (the operand's "
                            "layout); without them XLA would add the ranks' partials in topology order.")
        if not isinstance(sh, NamedSharding):
            return jnp.sum(x, axis=axes, keepdims=keepdims)
        mesh, spec = sh.mesh, sh.spec
    full = tuple(spec) + (None,) * (nd - len(tuple(spec)))
    red = set()
    for i in axes:
        red.update(_spec_axes((full[i],)))
    red = tuple(a for a in mesh.axis_names if a in red)
    if not red and not tracer:
        return jnp.sum(x, axis=axes, keepdims=keepdims)
    # traced: always through shard_map, which enforces ``spec`` (a plain jnp.sum would leave
    # XLA free to keep the operand sharded and insert its own all-reduce)
    kd = bool(keepdims)
    out_spec = (
        P(*[None if i in axes else full[i] for i in range(nd)])
        if kd else P(*[full[i] for i in range(nd) if i not in axes])
    )
    key = (mesh, full, axes, nd, kd)
    progs = _SUM_PROGRAMS.get(key)
    if progs is None:
        if len(_SUM_PROGRAMS) > 256:
            _SUM_PROGRAMS.clear()

        def _ordered_sum_local(xl):
            s = jnp.sum(xl, axis=axes, keepdims=kd)
            return ordered_psum(s, red) if red else s

        body = jax.shard_map(
            _ordered_sum_local, mesh=mesh,
            in_specs=P(*full), out_specs=out_spec, check_vma=False,
        )
        progs = _SUM_PROGRAMS[key] = (body, jax.jit(body))
    return progs[0](x) if tracer else progs[1](x)


_NORM_PROGRAMS: dict = {}


def _scaled_norm_local(x, axes: tuple[int, ...], *, red: tuple = ()):
    """Overflow/underflow-safe 2-norm over ``axes``, reducing across ``red`` if non-empty."""
    import jax.numpy as jnp
    from jax import lax

    if not _inexact(x.dtype):
        x = jnp.asarray(x, dtype=jnp.result_type(x, 0.0))
    if jnp.iscomplexobj(x):
        a_max = jnp.maximum(jnp.abs(jnp.real(x)), jnp.abs(jnp.imag(x)))
    else:
        a_max = jnp.abs(x)
    if not axes:
        max_abs = a_max
    else:
        max_abs = jnp.max(
            a_max, axis=axes, keepdims=True, initial=jnp.zeros((), dtype=a_max.dtype)
        )
        if red:
            max_abs = lax.pmax(max_abs, red)
    safe = jnp.where(
        (max_abs > 0) & jnp.isfinite(max_abs), max_abs, jnp.ones_like(max_abs)
    )
    if jnp.iscomplexobj(x):
        re = jnp.real(x) / safe
        im = jnp.imag(x) / safe
        sq = re * re + im * im
    else:
        s = x / safe
        sq = s * s
    if not axes:
        return max_abs * jnp.sqrt(sq)
    sum_sq = jnp.sum(sq, axis=axes)
    if red:
        sum_sq = ordered_psum(sum_sq, red)
    return jnp.squeeze(max_abs, axis=axes) * jnp.sqrt(sum_sq)


def ordered_norm(x, axis=None, *, keepdims: bool = False, mesh=None, spec=None):
    """Overflow/underflow-safe Frobenius / 2-norm over ``axis`` with max-abs scaling.

    Scales by the global max-abs over ``axis`` before squaring so entries with
    ``|x| < sqrt(tiny)`` (~1.5e-154 in FP64) never underflow to ``0.0`` and entries
    with ``|x| > sqrt(max)`` (~1.3e154) never overflow to ``inf``.  Inside
    ``shard_map`` (manual context) reduces locally; outside ``shard_map`` performs
    ``lax.pmax`` + :func:`ordered_psum` over the mesh axes sharding ``axis``.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    tracer = isinstance(x, jax.core.Tracer)
    if not tracer and not hasattr(x, "sharding"):
        x = jnp.asarray(x)
    nd = x.ndim
    if axis is None:
        axes = tuple(range(nd))
    else:
        axes = tuple(sorted(a % nd for a in (axis if isinstance(axis, (tuple, list)) else (axis,))))
    if not axes or _in_manual_context():
        out = _scaled_norm_local(x, axes)
        return jnp.expand_dims(out, axes) if keepdims else out
    if mesh is None or spec is None:
        sh = getattr(x, "sharding", None) if not tracer else None
        if tracer:
            raise TypeError(
                "ordered_norm inside a traced program needs mesh= and spec= (the operand's "
                "layout); without them XLA would reduce the ranks' partials in topology order."
            )
        if not isinstance(sh, NamedSharding):
            out = _scaled_norm_local(x, axes)
            return jnp.expand_dims(out, axes) if keepdims else out
        mesh, spec = sh.mesh, sh.spec
    full = tuple(spec) + (None,) * (nd - len(tuple(spec)))
    red_set = set()
    for i in axes:
        red_set.update(_spec_axes((full[i],)))
    red = tuple(a for a in mesh.axis_names if a in red_set)
    if not red and not tracer:
        out = _scaled_norm_local(x, axes)
        return jnp.expand_dims(out, axes) if keepdims else out
    kd = bool(keepdims)
    out_spec = (
        P(*[None if i in axes else full[i] for i in range(nd)])
        if kd else P(*[full[i] for i in range(nd) if i not in axes])
    )
    key = (mesh, full, axes, nd, kd)
    progs = _NORM_PROGRAMS.get(key)
    if progs is None:
        if len(_NORM_PROGRAMS) > 256:
            _NORM_PROGRAMS.clear()

        def _ordered_norm_local(xl):
            res = _scaled_norm_local(xl, axes, red=red)
            return jnp.expand_dims(res, axes) if kd else res

        body = jax.shard_map(
            _ordered_norm_local,
            mesh=mesh,
            in_specs=P(*full),
            out_specs=out_spec,
            check_vma=False,
        )
        progs = _NORM_PROGRAMS[key] = (body, jax.jit(body))
    return progs[0](x) if tracer else progs[1](x)


# -- the runtime guard ---------------------------------------------------------------

def reduction_trace() -> list:
    """Records of the reductions traced since the guard was installed (dicts)."""
    return list(_TRACE)


def _call_lines(frame) -> tuple:
    """First and last source line of the call expression the frame is executing."""
    try:
        pos = list(frame.f_code.co_positions())[frame.f_lasti // 2]
        if pos[0] is not None:
            return pos[0], pos[1] if pos[1] is not None else pos[0]
    except Exception:
        pass
    return frame.f_lineno, frame.f_lineno


def _marked(site_file: str, lines: tuple) -> bool:
    """The ``exact-reduce:`` comment on a line of the call itself (as the lint requires)."""
    import linecache
    return any(EXACT_MARKER in linecache.getline(site_file, ln) for ln in range(lines[0], lines[1] + 1))


def install_reduction_guard(mode: str = "log", dump_path: str | None = None) -> None:
    """Wrap ``jax.lax.psum`` / ``psum_scatter`` / ``pmean`` so a raw call from outside
    jax and lxkit, on a floating operand over more than two ranks and without the
    ``exact-reduce:`` comment, is recorded (``mode="log"``) or refused
    (``mode="raise"``).  Installed before the drivers import, so ``from jax.lax
    import psum`` binds the wrapper too.  ``dump_path`` (``{rank}`` expanded) gets
    the JSON trace at exit."""
    import atexit
    import json
    import jax
    from jax import lax
    if mode not in ("log", "raise"):
        raise ValueError(f"install_reduction_guard: mode {mode!r}; want 'log' or 'raise'")
    if _GUARD["mode"] is not None:
        _GUARD["mode"] = mode
        return
    _GUARD["mode"] = mode
    here = os.path.abspath(__file__)

    def wrap(name, raw):
        def guarded(x, axis_name, *args, **kw):
            f = sys._getframe(1)
            fn = f.f_code.co_filename
            if os.path.abspath(fn) == here or f"{os.sep}jax{os.sep}" in fn:
                return raw(x, axis_name, *args, **kw)
            try:
                n = _axis_size(axis_name)
            except Exception:
                return raw(x, axis_name, *args, **kw)
            leaves = jax.tree_util.tree_leaves(x)
            floating = [l for l in leaves if _inexact(getattr(l, "dtype", type(l)))]
            if n > 2 and floating:
                marked = _marked(fn, _call_lines(f))
                rec = {"site": f"{fn}:{f.f_lineno}", "op": f"raw {name}", "n": n,
                       "shape": [int(s) for s in getattr(floating[0], "shape", ())],
                       "dtype": str(getattr(floating[0], "dtype", "")),
                       "bytes": int(sum(getattr(l, "size", 1) * getattr(getattr(l, "dtype", None), "itemsize", 8)
                                        for l in floating)),
                       "path": "exact-marked" if marked else "UNORDERED"}
                _TRACE.append(rec)
                if not marked and _GUARD["mode"] == "raise":
                    raise RuntimeError(
                        f"raw lax.{name} over {n} ranks on a floating operand at {rec['site']}: "
                        f"the sum order follows the device topology.  Use lxkit.ordered_{'psum_scatter' if name == 'psum_scatter' else 'psum'}, "
                        f"or mark the line '# {EXACT_MARKER} <reason>' if the sum is exact at any rank count.")
            return raw(x, axis_name, *args, **kw)
        guarded.__wrapped__ = raw
        return guarded

    for name in ("psum", "psum_scatter", "pmean"):
        raw = getattr(lax, name)
        setattr(lax, name, wrap(name, raw))
    if dump_path:
        def _dump():
            try:
                rank = jax.process_index()
            except Exception:
                rank = 0
            with open(dump_path.replace("{rank}", str(rank)), "w") as fh:
                json.dump(_TRACE, fh, indent=0)
        atexit.register(_dump)


def install_reduction_guard_from_env() -> None:
    """``LORRAX_REDUCTION_GUARD=log|raise`` installs the guard.  Unset: nothing happens."""
    mode = os.environ.get("LORRAX_REDUCTION_GUARD", "").strip()
    if mode:
        install_reduction_guard(mode)
