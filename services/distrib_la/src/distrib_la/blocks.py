"""Face-pinned block glue for stacked operators on the ``('x','y')`` mesh.

Eager slicing, concatenation and ``a + a^H`` of face-sharded operands return
replicated arrays: a ``[b, R, R]`` block then occupies ``16 R^2`` bytes on
every rank instead of ``16 R^2/(Px Py)`` (measured on a 2x2 host mesh,
``runs/frequency_integration_sandbox/425_trint_20260915/logs/eager_sharding_probe.log``;
on CrI3 q=1 the ordered pencil reduction peak fell 21.3 -> 2.907 GiB/rank once
the same arithmetic was compiled with face output shardings, claim 2359).

Each helper here runs one elementwise program with the operand's own face as
its output sharding and keeps one executable per (function, layout, statics).
The arithmetic is unchanged, so results are bitwise equal to the eager form.
Traced operands (inside ``jit``/``shard_map``) and unsharded host arrays take
the plain function; the helpers are therefore safe at every call site.

Shapes: operators are ``[b, R, R]`` complex128 at ``P(None,'x','y')``;
column panels are ``[b, n, R]`` in the same layout. No helper gathers, pads or
reshards; a caller that needs a different layout converts before calling.
"""
from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P
from lxkit import device_put_process_local, to_transpose_partner

__all__ = ["face_sharding", "face_diagonal_mask", "on_face", "hermitian_part",
           "hermitian_part_checked", "adjoint_face", "col_scale_face",
           "add_face_diagonal", "all_finite_face", "hermitian_block",
           "join_columns", "diagonal_like"]


def face_diagonal_mask(rows: int, cols: int):
    """Local boolean ``(rows, cols)`` diagonal mask inside an ``('x', 'y')`` ``shard_map``."""
    r_idx = jax.lax.axis_index("x") * int(rows) + jnp.arange(int(rows), dtype=jnp.int32)
    c_idx = jax.lax.axis_index("y") * int(cols) + jnp.arange(int(cols), dtype=jnp.int32)
    return r_idx[:, None] == c_idx[None, :]


def face_sharding(array):
    """Return the NamedSharding of a concrete array sharded on every axis, else None."""
    if isinstance(array, jax.core.Tracer):
        return None
    sharding = getattr(array, "sharding", None)
    if isinstance(sharding, NamedSharding) and len(sharding.spec) == array.ndim:
        return sharding
    return None


@lru_cache(maxsize=None)
def _pinned(fn, out, static):
    target = partial(fn, **dict(static)) if static else fn
    return jax.jit(target, out_shardings=out)


def on_face(fn, out, *operands, **static):
    """Evaluate ``fn(*operands, **static)`` with its outputs placed on ``out``.

    ``out`` is a NamedSharding, or a tuple of them matching ``fn``'s outputs.
    ``None``, or any traced operand, calls ``fn`` directly. ``fn`` must be a
    module-level function and ``static`` hashable Python values, so repeated
    calls with the same layout reuse one compiled program.
    """
    if out is None or any(isinstance(leaf, jax.core.Tracer)
                          for leaf in jax.tree.leaves(operands)):
        return fn(*operands, **static)
    return _pinned(fn, out, tuple(sorted(static.items())))(*operands)


def _adjoint(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _hermitian(a):
    return (a + _adjoint(a)) * 0.5


def _hermitian_checked(a):
    adj = _adjoint(a)
    h = 0.5 * a + 0.5 * adj
    fin = jnp.all(jnp.isfinite(a)) & jnp.all(jnp.isfinite(adj)) & jnp.all(jnp.isfinite(h))
    asym = jnp.zeros((), dtype=a.real.dtype) if a.size == 0 else jnp.max(jnp.abs(a - adj))
    return h, fin, asym


def _match_scalar_dtype(val, ref):
    """Match scalar/vector ``val`` dtype to ``ref`` without promoting real->complex."""
    if not jnp.iscomplexobj(val):
        return val.astype(ref.real.dtype if jnp.iscomplexobj(ref) else ref.dtype)
    if jnp.iscomplexobj(ref):
        return val.astype(ref.dtype)
    return val.astype(jnp.result_type(ref.dtype, val.dtype))


def _col_scale_plain(a, vec):
    return a * _match_scalar_dtype(jnp.expand_dims(vec, axis=-2), a)


def _add_diag_plain(a, diag, *, nb_logical):
    m, n = int(a.shape[-2]), int(a.shape[-1])
    r_idx = jnp.arange(m, dtype=jnp.int32)
    c_idx = jnp.arange(n, dtype=jnp.int32)
    is_diag = r_idx[:, None] == c_idx[None, :]
    if nb_logical is not None:
        nb_l = int(nb_logical)
        in_log = (r_idx[:, None] < nb_l) & (c_idx[None, :] < nb_l)
        is_diag = is_diag & (r_idx[:, None] < nb_l)
        a = jnp.where(in_log, a, jnp.zeros((), dtype=a.dtype))
    d_b = _match_scalar_dtype(jnp.expand_dims(diag, axis=-1), a)
    return jnp.where(is_diag, a + d_b, a)


def _all_finite_plain(a):
    return jnp.all(jnp.isfinite(a))


def _hermitian_block(block, off, corner):
    return jnp.concatenate((jnp.concatenate((block, _adjoint(off)), axis=-1),
                            jnp.concatenate((off, corner), axis=-1)), axis=-2)


def _join(a, b):
    return jnp.concatenate((a, b), axis=-1)


def _diagonal(values, *, n, dtype):
    return jnp.eye(n, dtype=dtype)[None] * values[:, None, :]


def _xy_face_sharding(array, mesh=None):
    """Return ``(mesh, spec)`` if ``array`` is tiled on ``('x', 'y')`` over its last 2 axes."""
    if int(getattr(array, "ndim", 0)) < 2:
        return None
    if mesh is not None:
        if "x" not in mesh.axis_names or "y" not in mesh.axis_names:
            return None
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        if int(array.shape[-2]) % px or int(array.shape[-1]) % py:
            return None
        return mesh, P(*((None,) * (int(array.ndim) - 2)), "x", "y")
    if isinstance(array, jax.core.Tracer):
        return None
    sh = getattr(array, "sharding", None)
    if not isinstance(sh, NamedSharding):
        return None
    m = sh.mesh
    if "x" not in m.axis_names or "y" not in m.axis_names:
        return None
    px, py = int(m.shape["x"]), int(m.shape["y"])
    spec = tuple(sh.spec) + (None,) * (array.ndim - len(sh.spec))
    if spec[-2:] != ("x", "y"):
        return None
    if any(ax in ("x", "y") for s in spec[:-2] for ax in (s if isinstance(s, tuple) else (s,))):
        return None
    if int(array.shape[-2]) % px or int(array.shape[-1]) % py:
        return None
    return m, P(*spec)


def _place_replicated(arr, mesh, ndim: int):
    """Return ``arr`` placed replicated on ``mesh`` (never D2H-copies a concrete jax.Array)."""
    if isinstance(arr, jax.core.Tracer):
        return arr
    if isinstance(arr, jax.Array):
        sh = getattr(arr, "sharding", None)
        if isinstance(sh, NamedSharding) and sh.mesh == mesh and sh.is_fully_replicated:
            return arr
        raise ValueError(
            "distrib_la face op requires a replicated jax.Array on the target mesh "
            f"(or a host NumPy array); got concrete jax.Array with sharding={sh!r}"
        )
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, P(*((None,) * ndim))))


def _square_face_sharding(array):
    """Return ``(mesh, spec)`` if ``array`` is a concrete square-mesh ``(..., 'x', 'y')`` face."""
    face = _xy_face_sharding(array, None)
    if face is None:
        return None
    mesh, spec = face
    if int(mesh.shape["x"]) != int(mesh.shape["y"]):
        return None
    return mesh, spec


def _explicit_square_face(array, mesh):
    """Return ``(mesh, P(..., 'x', 'y'))`` when an explicit square ``('x', 'y')`` mesh tiles ``array``."""
    face = _xy_face_sharding(array, mesh)
    if face is None:
        return None
    m, spec = face
    if int(m.shape["x"]) != int(m.shape["y"]):
        return None
    return m, spec


@lru_cache(maxsize=16)
def _face_transpose_program(mesh, spec: P, hermitian: bool):
    p = int(mesh.shape["x"])

    def local(a):
        adj = to_transpose_partner(_adjoint(a), p)
        return 0.5 * (a + adj) if hermitian else adj

    return jax.jit(
        shard_map(local, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh, spec),
    )


@lru_cache(maxsize=16)
def _hermitian_part_checked_program(mesh, spec: P):
    p = int(mesh.shape["x"])
    rep = NamedSharding(mesh, P())

    def local(a_loc):
        adj = to_transpose_partner(_adjoint(a_loc), p)
        h_loc = 0.5 * a_loc + 0.5 * adj
        ok = (
            jnp.all(jnp.isfinite(a_loc))
            & jnp.all(jnp.isfinite(adj))
            & jnp.all(jnp.isfinite(h_loc))
        ).astype(jnp.int32)
        diff = (
            jnp.zeros((), dtype=a_loc.real.dtype)
            if a_loc.size == 0
            else jnp.max(jnp.abs(a_loc - adj))
        )
        if p == 1:
            return h_loc, ok != 0, diff
        return (
            h_loc,
            jax.lax.pmin(ok, ("x", "y")) != 0,
            jax.lax.pmax(diff, ("x", "y")),
        )

    return jax.jit(
        shard_map(local, mesh=mesh, in_specs=spec, out_specs=(spec, P(), P()), check_vma=False),
        out_shardings=(NamedSharding(mesh, spec), rep, rep),
    )


@lru_cache(maxsize=32)
def _col_scale_face_program(mesh, a_spec: P, v_spec: P):
    py = int(mesh.shape["y"])

    def local(a_loc, v_loc):
        nl = int(a_loc.shape[-1])
        v_sl = (
            v_loc if py == 1
            else jax.lax.dynamic_slice_in_dim(v_loc, jax.lax.axis_index("y") * nl, nl, axis=-1)
        )
        return a_loc * _match_scalar_dtype(jnp.expand_dims(v_sl, axis=-2), a_loc)

    return jax.jit(
        shard_map(local, mesh=mesh, in_specs=(a_spec, v_spec), out_specs=a_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, a_spec),
    )


@lru_cache(maxsize=64)
def _add_face_diagonal_program(mesh, a_spec: P, d_spec: P, nb_logical: int | None):
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    nb_l = None if nb_logical is None else int(nb_logical)

    def local(a_loc, d_loc):
        ml, nl = int(a_loc.shape[-2]), int(a_loc.shape[-1])
        d_sl = (
            d_loc if px == 1
            else jax.lax.dynamic_slice_in_dim(d_loc, jax.lax.axis_index("x") * ml, ml, axis=-1)
        )
        is_diag = face_diagonal_mask(ml, nl)
        if nb_l is not None:
            r_idx = (
                jnp.arange(ml, dtype=jnp.int32)
                if px == 1
                else jax.lax.axis_index("x") * ml + jnp.arange(ml, dtype=jnp.int32)
            )
            c_idx = (
                jnp.arange(nl, dtype=jnp.int32)
                if py == 1
                else jax.lax.axis_index("y") * nl + jnp.arange(nl, dtype=jnp.int32)
            )
            in_log = (r_idx[:, None] < nb_l) & (c_idx[None, :] < nb_l)
            is_diag = is_diag & (r_idx[:, None] < nb_l)
            a_loc = jnp.where(in_log, a_loc, jnp.zeros((), dtype=a_loc.dtype))
        d_b = _match_scalar_dtype(jnp.expand_dims(d_sl, axis=-1), a_loc)
        return jnp.where(is_diag, a_loc + d_b, a_loc)

    return jax.jit(
        shard_map(local, mesh=mesh, in_specs=(a_spec, d_spec), out_specs=a_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, a_spec),
    )


@lru_cache(maxsize=32)
def _all_finite_face_program(mesh, spec: P):
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    rep = NamedSharding(mesh, P())

    def local(a_loc):
        ok = jnp.all(jnp.isfinite(a_loc)).astype(jnp.int32)
        if px == 1 and py == 1:
            return ok != 0
        return jax.lax.pmin(ok, ("x", "y")) != 0

    return jax.jit(
        shard_map(local, mesh=mesh, in_specs=spec, out_specs=P(), check_vma=False),
        out_shardings=rep,
    )


def hermitian_part(a, *, mesh=None):
    """``(a + a^H)/2`` on ``a``'s face via ``to_transpose_partner`` (2D or stacked)."""
    face = _explicit_square_face(a, mesh) if mesh is not None else _square_face_sharding(a)
    if face is not None:
        return _face_transpose_program(face[0], face[1], True)(a)
    return on_face(_hermitian, face_sharding(a), a)


def hermitian_part_checked(a, *, mesh=None):
    """Return ``((a + a^H)/2, all_finite, max|a - a^H|)`` using one ``to_transpose_partner``."""
    a_ndim = int(a.ndim) if hasattr(a, "ndim") else int(np.ndim(a))
    a_shape = tuple(a.shape) if hasattr(a, "shape") else tuple(np.shape(a))
    if a_ndim < 2 or int(a_shape[-2]) != int(a_shape[-1]):
        raise ValueError(
            f"hermitian_part_checked requires a square trailing matrix shape (..., n, n), got {a_shape}"
        )
    face = _explicit_square_face(a, mesh) if mesh is not None else _square_face_sharding(a)
    if face is not None:
        return _hermitian_part_checked_program(face[0], face[1])(a)
    sh = face_sharding(a)
    if sh is not None:
        rep = NamedSharding(sh.mesh, P())
        return on_face(_hermitian_checked, (sh, rep, rep), a)
    return _hermitian_checked(a)


def adjoint_face(a, *, mesh=None):
    """``a^H`` on ``a``'s face via ``to_transpose_partner`` (2D or stacked)."""
    face = _explicit_square_face(a, mesh) if mesh is not None else _square_face_sharding(a)
    if face is not None:
        return _face_transpose_program(face[0], face[1], False)(a)
    return on_face(_adjoint, face_sharding(a), a)


def col_scale_face(a, vec, *, mesh=None):
    """Scale columns of 2D/stacked face ``(..., m, n)`` by ``vec`` ``(..., n)`` with zero all-gather."""
    v_ndim = int(vec.ndim) if hasattr(vec, "ndim") else int(np.ndim(vec))
    v_shape = tuple(vec.shape) if hasattr(vec, "shape") else tuple(np.shape(vec))
    if int(a.ndim) < 2 or v_ndim < 1 or v_ndim > int(a.ndim) - 1:
        raise ValueError(
            f"col_scale_face: incompatible shapes a={tuple(a.shape)}, vec={v_shape}"
        )
    if int(v_shape[-1]) != int(a.shape[-1]):
        raise ValueError(
            f"col_scale_face: column mismatch a.shape[-1]={a.shape[-1]} vs vec.shape[-1]={v_shape[-1]}"
        )
    face = _xy_face_sharding(a, mesh)
    if face is not None:
        m, a_spec = face
        v_spec = P(*((None,) * v_ndim))
        v_dev = _place_replicated(vec, m, v_ndim)
        return _col_scale_face_program(m, a_spec, v_spec)(a, v_dev)
    return on_face(_col_scale_plain, face_sharding(a), a, vec)


def add_face_diagonal(a, diag, *, nb_logical=None, mesh=None):
    """Add ``diag`` ``(..., m)`` onto the diagonal of face ``(..., m, n)``, optionally zeroing pad >= ``nb_logical``."""
    d_ndim = int(diag.ndim) if hasattr(diag, "ndim") else int(np.ndim(diag))
    d_shape = tuple(diag.shape) if hasattr(diag, "shape") else tuple(np.shape(diag))
    if int(a.ndim) < 2 or d_ndim < 1 or d_ndim > int(a.ndim) - 1:
        raise ValueError(
            f"add_face_diagonal: incompatible shapes a={tuple(a.shape)}, diag={d_shape}"
        )
    if int(d_shape[-1]) != int(a.shape[-2]):
        raise ValueError(
            f"add_face_diagonal: row mismatch a.shape[-2]={a.shape[-2]} vs diag.shape[-1]={d_shape[-1]}"
        )
    nb_l = None if nb_logical is None else int(nb_logical)
    face = _xy_face_sharding(a, mesh)
    if face is not None:
        m, a_spec = face
        d_spec = P(*((None,) * d_ndim))
        d_dev = _place_replicated(diag, m, d_ndim)
        return _add_face_diagonal_program(m, a_spec, d_spec, nb_l)(a, d_dev)
    return on_face(_add_diag_plain, face_sharding(a), a, diag, nb_logical=nb_l)


def all_finite_face(a, *, mesh=None):
    """Return scalar boolean ``jnp.all(jnp.isfinite(a))`` over a sharded face (zero all-gather)."""
    face = _xy_face_sharding(a, mesh)
    if face is not None:
        return _all_finite_face_program(face[0], face[1])(a)
    sh = face_sharding(a)
    if sh is not None:
        return on_face(_all_finite_plain, NamedSharding(sh.mesh, P()), a)
    return _all_finite_plain(a)


def hermitian_block(block, off, corner):
    """``[[block, off^H], [off, corner]]`` on ``block``'s face.

    ``block`` is ``[b, R, R]``, ``off`` is ``[b, r, R]`` and ``corner`` is
    ``[b, r, r]``; the result is ``[b, R + r, R + r]``.
    """
    return on_face(_hermitian_block, face_sharding(block), block, off, corner)


def join_columns(a, b):
    """Concatenate column panels ``[b, n, R]`` and ``[b, n, r]`` on ``a``'s face."""
    return on_face(_join, face_sharding(a), a, b)


def diagonal_like(values, like):
    """``diag(values)`` as ``[b, R, R]`` in ``like``'s dtype and face; ``values`` is ``[b, R]``."""
    return on_face(_diagonal, face_sharding(like), values,
                   n=int(like.shape[-1]), dtype=jnp.dtype(like.dtype))
