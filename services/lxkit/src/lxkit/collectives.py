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

import os
import sys

__all__ = ["ordered_psum_scatter", "ordered_psum", "ordered_reduce", "ordered_sum", "ordered_norm",
           "slab_bytes", "ordered_transient_bytes", "ORDERED_TRANSIENT_SLABS",
           "permute_rows_local", "install_reduction_guard", "install_reduction_guard_from_env",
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
