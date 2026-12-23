"""Face ↔ batch movement for :class:`distrib_la.plan.Plan`.

This is the independently-installable service sibling of LORRAX's
``common.staged_reshard.face_to_batch_reshard``.  ``distrib_la`` cannot
import ``common``: the service is installable with only JAX and ``lxkit``.
The movement is explicit rather than a pair of sharding constraints, for the
same reason::

    (B, M, N) P(None, 'x', 'y')
      -- one all_to_all over ('x', 'y'): split B, join the (M, N) tiles
    (B, M, N) P(('x','y'), None, None)

Every byte crosses the network once.  The staged form (``x`` then ``y``)
moved each tile twice, and at Ni 20^3 P64 the W(τ) exchange of the
whole-parent synthesis paid for it at every τ node.  The reverse is the
literal inverse.  Both directions and the local dense operation live inside
ONE ``shard_map``.
Consequently GSPMD never sees a direct face→batch or batch→face reshard it
could lower as replicate-then-partition, and no full matrix crosses the host.

The leading batch need not divide the mesh.  It is padded locally before
the first exchange and dropped after the inverse exchange.  Synthetic local
rows never enter a factorization or a solve: a scalar ``lax.cond`` around each
local slot runs the operation only when its global q index is real. An eigh
solves the whole local stack in one batched call instead
(:func:`_local_stack_eigh`): the synthetic rows enter as exact zeros and leave
as exact zeros.  Matrix dimensions
still have to tile the incoming
``P(None,'x','y')`` face exactly.  Padding those dimensions would change the
linear-algebra problem, so a consumer that needs it must pad before calling
the plan and slice the result afterward; this route pads only the leading
batch.
"""
from __future__ import annotations
import lxkit

from typing import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la._result_check import checked_local_eigh, native_eigh
from jax import shard_map
from distrib_la.local_lu import solve_local
from distrib_la.resolve import mesh_key

__all__ = ["batch_layout", "batch_layout_eigh_call", "batch_reshard_call",
           "batch_reshard_underfilled", "is_batch_layout", "local_batch",
           "reshard_program", "reshard_rounds_call",
           "validate_batch_reshard_operands"]


def batch_reshard_underfilled(nb: int, ranks: int) -> bool:
    """True when padding ``nb`` batches to ``ranks`` devices causes catastrophic blowup.

    At large meshes (``P >= 64``), batch-resharding a tiny stack (``nb < P // 4``, e.g.
    ``nb = 8..64`` on ``P = 4096``) pads the leading batch by 4x-512x and triggers
    multi-TB dummy ``all_to_all`` exchanges. Preserves small-mesh (``P < 64``) behavior
    where ``nb = 8, P = 16`` is efficient.
    """
    ranks_i = int(ranks)
    return ranks_i >= 64 and int(nb) < max(1, ranks_i // 4)


_JIT_CACHE: dict = {}


def _inside_trace(*vals) -> bool:
    """True when any operand is a JAX tracer or an outer JAX trace is active."""
    if any(isinstance(v, jax.core.Tracer) for v in vals):
        return True
    try:
        from jax._src import core as _jcore
        tc = getattr(_jcore, "trace_ctx", None)
        if tc is None:
            return False
        is_top = getattr(tc, "is_top_level", None)
        if callable(is_top):
            return not bool(is_top())
        ev = getattr(_jcore, "eval_trace", None)
        if ev is not None:
            return getattr(tc, "trace", ev) is not ev
        return False
    except (ImportError, AttributeError):
        return False


def validate_batch_reshard_operands(
    op: str, mesh: Mesh, ops: Sequence,
) -> tuple[int, int]:
    """Validate route-(c) operands and return ``(nbatch, batch_pad)``.

    This is eager shape algebra only: every refusal happens before a
    collective is entered.  The route accepts a ragged leading batch and
    pads it itself, but the matrix face must already tile the mesh.
    """
    if op not in (
        "eigh", "checked_eigh", "normal_eigh",
        "polar", "polar_gram", "polar_dilation",
        "cholesky", "solve_lu",
    ):
        raise ValueError(
            f"batch_reshard: unsupported op {op!r}; expected "
            "eigh|checked_eigh|normal_eigh|polar|polar_gram|polar_dilation|cholesky|solve_lu")
    expected = 2 if op == "solve_lu" else 1
    if len(ops) != expected:
        raise ValueError(
            f"batch_reshard {op}: expected {expected} operand(s), got "
            f"{len(ops)}")

    axes = tuple(mesh.axis_names)
    if "x" not in axes or "y" not in axes or axes[-1] != "y":
        raise ValueError(
            f"batch_reshard: expected a mesh containing ('x','y') with "
            f"'y' minor, got axes={axes!r}")
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py

    A = ops[0]
    if A.ndim != 3 or int(A.shape[1]) != int(A.shape[2]):
        raise ValueError(
            f"batch_reshard {op}: expected A of shape (B,N,N), got "
            f"{tuple(A.shape)}")
    nb, n = int(A.shape[0]), int(A.shape[1])
    if nb < 1:
        raise ValueError(
            f"batch_reshard {op}: the batch must be nonempty, got B={nb}")
    if n % px or n % py:
        raise ValueError(
            f"batch_reshard {op}: the matrix face must tile the {px}x{py} "
            f"mesh exactly, but N={n} has remainders ({n % px},{n % py}). "
            f"Pad the matrix extent before calling and slice the result "
            f"afterward; only the leading batch is padded by this route.")

    if op == "solve_lu":
        B = ops[1]
        if (B.ndim != 3 or int(B.shape[0]) != nb
                or int(B.shape[1]) != n):
            raise ValueError(
                f"batch_reshard solve_lu: B must be (B,N,NRHS) with B,N "
                f"matching A; got A={tuple(A.shape)}, B={tuple(B.shape)}")
        if A.dtype != B.dtype:
            raise ValueError(
                f"batch_reshard solve_lu: A.dtype {A.dtype} != "
                f"B.dtype {B.dtype}")
        nrhs = int(B.shape[2])
        if nrhs % py:
            raise ValueError(
                f"batch_reshard solve_lu: the RHS face is sharded over "
                f"'y', but NRHS={nrhs} is not divisible by Py={py}.  Pad "
                f"the RHS columns before calling and slice the result "
                f"afterward.")

    nb_pad = -(-nb // ndev) * ndev
    return nb, nb_pad - nb


def _face_to_batch(a, *, px: int, py: int):
    """One volume-preserving exchange over both axes: face tile -> whole matrices.

    Rank ``r = x*py + y`` receives batch rows ``[r*B/P, (r+1)*B/P)`` of every
    rank's ``(B, M/px, N/py)`` tile and places tile ``(x', y')`` at rows
    ``x'*M/px`` and columns ``y'*N/py``.
    """
    p = px * py
    if p == 1:
        return a
    b, m, n = a.shape
    a = lxkit.all_to_all(a, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)
    a = a.reshape(px, py, b // p, m, n)
    return jnp.transpose(a, (2, 0, 3, 1, 4)).reshape(b // p, px * m, py * n)


def _face_to_batch_pair(a, b, *, px: int, py: int):
    """Fused volume-preserving exchange for ``solve_lu`` operands ``(A, B)`` sharing axes (0, 1).

    Concatenates along column axis 2 so both operands move in ONE ``all_to_all``
    over ``('x', 'y')`` instead of two, then splits rank-locally.
    """
    p = px * py
    if p == 1:
        return a, b
    b_pad, m, na = a.shape
    nb_c = b.shape[2]
    ab = lxkit.all_to_all(
        jnp.concatenate([a, b], axis=2),
        ("x", "y"), split_axis=0, concat_axis=0, tiled=True,
    ).reshape(px, py, b_pad // p, m, na + nb_c)
    return (
        jnp.transpose(ab[..., :na], (2, 0, 3, 1, 4)).reshape(b_pad // p, px * m, py * na),
        jnp.transpose(ab[..., na:], (2, 0, 3, 1, 4)).reshape(b_pad // p, px * m, py * nb_c),
    )


def _local_solve_lu(A, B, *, nbatch: int, py: int, batch_pad: int):
    if not batch_pad:
        return solve_local(A, B)
    real = _real_mask(int(A.shape[0]), nbatch, py)
    eye = jnp.eye(A.shape[-1], dtype=A.dtype)
    zero_b = jnp.zeros((), B.dtype)
    return jnp.where(
        real[:, None, None],
        solve_local(jnp.where(real[:, None, None], A, eye),
                    jnp.where(real[:, None, None], B, zero_b)),
        zero_b,
    )


def _batch_to_face(a, *, px: int, py: int):
    """Literal inverse of :func:`_face_to_batch`: whole matrices -> face tile, one exchange."""
    p = px * py
    if p == 1:
        return a
    b, m, n = a.shape
    a = a.reshape(b, px, m // px, py, n // py)
    a = jnp.transpose(a, (1, 3, 0, 2, 4)).reshape(p * b, m // px, n // py)
    return lxkit.all_to_all(a, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)


def _pad_leading(a, amount: int):
    if amount == 0:
        return a
    return jnp.pad(a, ((0, amount), (0, 0), (0, 0)))


def _real_mask(local_nb: int, nbatch: int, py: int):
    first = (jax.lax.axis_index("x") * py + jax.lax.axis_index("y")) * local_nb
    return first + jnp.arange(local_nb) < nbatch
def _local_stack_eigh(op: str, A, *, nbatch: int, py: int):
    """Eigh of a rank's whole local stack in ONE batched call.

    ``op`` is ``eigh``, ``checked_eigh`` or ``normal_eigh`` (ascending
    singular values and right singular vectors from the eigh of A.H A).
    A row whose global index is ``>= nbatch`` is synthetic: it enters the
    solver as an exact zero matrix and its outputs are exact zeros, and the
    Hermiticity check passes them. The batched solver amortizes its launches
    over the stack: against one call per row it is 1.36x faster at 8 rows and
    2.2x at 32 rows of complex n = 912 (one A100, 2026-09-30). A synthetic row
    costs no wall time, because rank 0 always holds a full stack of real rows.
    """
    from distrib_la.polar import _normal_svd
    real = _real_mask(int(A.shape[0]), nbatch, py)
    A = jnp.where(real[:, None, None], A, jnp.zeros((), A.dtype))
    if op == "normal_eigh":
        w, z = _normal_svd(A, checked_local_eigh)
    elif op == "checked_eigh":
        w, z = checked_local_eigh(A)
    elif op == "eigh":
        w, z = native_eigh(A)
    else:
        raise ValueError(
            f"_local_stack_eigh: unsupported op {op!r}; expected "
            "eigh|checked_eigh|normal_eigh")
    vec_fin = jnp.all(jnp.isfinite(z), axis=(-2, -1))
    w = jnp.where(vec_fin[..., None], w, jnp.nan)
    return (jnp.where(real[:, None], w, jnp.zeros((), w.dtype)),
            jnp.where(real[:, None, None], z, jnp.zeros((), z.dtype)))


def _real_rows(kernel, operands, *, nbatch: int, py: int):
    """Apply ``kernel`` to real local batch rows in one batched call on every full rank.

    ``operands`` are whole local matrices ``(local_nb, ., .)`` (``None``
    entries pass through); ``kernel`` maps batched slices ``(k, ...)`` to
    ``(k, ...)`` outputs.  Full ranks (``first_q + local_nb <= nbatch``,
    always including rank 0) execute ``kernel(*operands)`` in a single
    vectorized batched call; empty ranks skip ``kernel`` and emit exact zeros;
    at most one partial boundary rank (only when ``nbatch`` does not divide
    ``P`` and ``local_nb > 1``) evaluates only its real prefix so synthetic
    rows never enter ``kernel``.
    """
    live = [x for x in operands if x is not None]
    local_nb = int(live[0].shape[0])
    first_q = (jax.lax.axis_index("x") * py + jax.lax.axis_index("y")) * local_nb
    template = jax.eval_shape(kernel, *operands)
    zeros_all = lambda _ops: jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), template)
    if local_nb == 1:
        return jax.lax.cond(first_q < nbatch, lambda ops: kernel(*ops), zeros_all, operands)

    def _partial(ops):
        n_real = jnp.maximum(0, nbatch - first_q)
        row = lambda i: tuple(None if x is None else jax.lax.dynamic_slice_in_dim(x, i, 1, axis=0)
                              for x in ops)
        out0 = zeros_all(ops)

        def _one(i, out):
            value = kernel(*row(i))
            return jax.tree.map(
                lambda a, v: jax.lax.dynamic_update_slice_in_dim(a, v, i, axis=0),
                out, value)

        return jax.lax.fori_loop(0, n_real, _one, out0)

    branch = jnp.where(first_q + local_nb <= nbatch, 0, jnp.where(first_q >= nbatch, 1, 2))
    return jax.lax.switch(branch, (lambda ops: kernel(*ops), zeros_all, _partial), operands)


def _batch_spec(ndim: int):
    """The batch layout of a rank-``ndim`` stack: rows over ``('x','y')``."""
    return P(("x", "y"), *([None] * (ndim - 1)))


def is_batch_layout(a, mesh) -> bool:
    """True when ``a`` is a concrete stack already in the batch layout on ``mesh``.

    That is ``(Bp, ...)`` at ``P(('x','y'), None, ...)`` with ``Bp`` a
    multiple of ``Px*Py``: rank ``x*Py + y`` owns rows
    ``[rank*Bp/P, (rank+1)*Bp/P)`` as whole trailing blocks. A tracer, a host
    array or any other sharding answers ``False``.
    """
    sharding = getattr(a, "sharding", None)
    if not isinstance(sharding, NamedSharding) or sharding.mesh != mesh:
        return False
    ndev = int(mesh.shape["x"]) * int(mesh.shape["y"])
    return (a.ndim >= 1 and int(a.shape[0]) % ndev == 0
            and tuple(sharding.spec) + (None,) * (a.ndim - len(sharding.spec))
            == tuple(_batch_spec(a.ndim)))


def batch_layout(a, mesh):
    """Place a batch in the batch layout ONCE, to stay resident across calls.

    ``a`` is either a face stack ``(B, M, N)`` at ``P(None,'x','y')``, which
    moves by the same two exchanges as every route-(c) call, or a fully
    replicated ``(B, ...)`` array (a pivot table, say), which each rank slices
    locally. The result is ``(Bp, ...)`` at ``P(('x','y'), None, ...)`` with
    ``Bp = ceil(B/(Px*Py))*Px*Py``; the ``Bp - B`` padded rows are zeros and
    never reach a :func:`local_batch` kernel. Per rank this holds
    ``ceil(B/P)`` whole blocks, the same bytes the route-(c) exchange puts
    there transiently on every call. Any other input layout refuses: an
    implicit reshard of a sharded stack is where GSPMD replicates.
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py
    nb = int(a.shape[0])
    pad = (-nb) % ndev
    sharding = getattr(a, "sharding", None)
    face_in = (a.ndim == 3 and isinstance(sharding, NamedSharding)
               and tuple(sharding.spec) == (None, "x", "y"))
    if not face_in and not getattr(sharding, "is_fully_replicated", False):
        raise ValueError(
            f"batch_layout: expected a (B,M,N) face stack at P(None,'x','y') or a "
            f"fully replicated array; got shape {tuple(a.shape)} with sharding "
            f"{sharding!r}. Place the operand in one of those layouts first.")
    if face_in and (int(a.shape[1]) % px or int(a.shape[2]) % py):
        raise ValueError(
            f"batch_layout: the face {tuple(a.shape[1:])} must tile the {px}x{py} "
            f"mesh exactly; pad the matrix extent before calling.")
    key = ("batch_layout", mesh_key(mesh), tuple(int(s) for s in a.shape),
           str(a.dtype), face_in)
    fn = _JIT_CACHE.get(key)
    if fn is None:
        if face_in:
            fn = jax.jit(shard_map(
                lambda t: _face_to_batch(_pad_leading(t, pad), px=px, py=py),
                mesh=mesh, in_specs=(P(None, "x", "y"),),
                out_specs=_batch_spec(3), check_vma=False))
        else:
            widths = ((0, pad),) + ((0, 0),) * (a.ndim - 1)
            fn = jax.jit(lambda t: jnp.pad(t, widths),
                         out_shardings=NamedSharding(mesh, _batch_spec(a.ndim)))
        _JIT_CACHE[key] = fn
    return fn(a)


def local_batch(kernel, mesh, *, resident=(), out_layout="face", nbatch=None):
    """Run a composition of dense equations q-locally with one exchange each way.

    Inputs/outputs are face-sharded matrix batches (outputs may be a pytree).
    A singleton input batch is broadcast; padded q rows never enter the kernel.
    Reuses the same movement and real-row schedule as the individual plans.
    ``out_layout="batch"`` returns the outputs in the batch layout instead
    (``Bp`` rows, the padded rows exact zeros), for a consumer that works on
    whole matrices per rank: no exchange back to the face.

    ``resident`` names operand positions that are already in the batch layout
    (:func:`batch_layout`, padded to ``Bp`` rows): those are not exchanged.
    A factor laid out once therefore serves every later right-hand side while
    only the right-hand side moves (face -> batch -> face), i.e. per rank
    ``2*ceil(B/P)`` RHS blocks cross the network per call instead of whole
    matrices. A concrete operand declared resident that is not in that
    layout refuses before tracing, because the implicit reshard it would
    otherwise get is exactly the per-call matrix movement this exists to
    remove.  When every operand is resident, ``nbatch`` names the real rows
    (the batch the face output carries); only the output moves.
    """
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    face = P(None, 'x', 'y')
    resident = frozenset(int(i) for i in resident)
    if out_layout not in ("face", "batch"):
        raise ValueError(f"local_batch: out_layout {out_layout!r}; expected 'face' or 'batch'")
    on_face = out_layout == "face"

    @jax.jit
    def _run(*operands):
        moving = [a for i, a in enumerate(operands) if i not in resident]
        if not moving and nbatch is None:
            raise ValueError('local_batch needs a face operand or nbatch to set the batch')
        nb = int(nbatch) if not moving else max(a.shape[0] for a in moving)
        if any(a.ndim != 3 or a.shape[0] not in (1, nb)
               or a.shape[1] % px or a.shape[2] % py for a in moving):
            raise ValueError('local_batch requires matching matrix batches tiling the mesh')
        pad = (-nb) % (px * py)
        for i in resident:
            if int(operands[i].shape[0]) != nb + pad:
                raise ValueError(
                    f'local_batch: resident operand {i} has {operands[i].shape[0]} rows; '
                    f'the batch layout of a {nb}-row batch carries {nb + pad}')
        inputs = tuple(
            a if i in resident
            else _pad_leading(jnp.broadcast_to(a, (nb, *a.shape[1:])), pad)
            for i, a in enumerate(operands))
        in_specs = tuple(_batch_spec(a.ndim) if i in resident else face
                         for i, a in enumerate(inputs))
        local_avals = tuple(
            jax.ShapeDtypeStruct(
                (int(a.shape[0]) // (px * py), *a.shape[1:]), a.dtype)
            for a in inputs)
        out_template = jax.eval_shape(kernel, *local_avals)
        out_specs = (
            jax.tree_util.tree_map(lambda _: face, out_template)
            if on_face else
            jax.tree_util.tree_map(lambda x: _batch_spec(x.ndim), out_template)
        )

        @partial(shard_map, mesh=mesh, in_specs=in_specs,
                   out_specs=out_specs, check_vma=False)
        def work(*tiles):
            local = tuple(t if i in resident else _face_to_batch(t, px=px, py=py)
                          for i, t in enumerate(tiles))
            # Exact-divisible batch: every local slot on every rank is real —
            # call kernel directly in one vectorized batched invocation (no cond/loop).
            result = kernel(*local) if pad == 0 else _real_rows(kernel, local, nbatch=nb, py=py)
            if not on_face:
                return result
            return jax.tree.map(lambda a: _batch_to_face(a, px=px, py=py), result)

        return jax.tree.map(lambda a: a[:nb], work(*inputs)) if on_face else work(*inputs)

    def run(*operands):
        for i in resident:
            # A traced operand (a caller's own program) gets the batch spec at
            # the shard_map boundary; a concrete one must already carry it.
            if not isinstance(operands[i], jax.core.Tracer) and not is_batch_layout(
                    operands[i], mesh):
                raise ValueError(
                    f'local_batch: operand {i} was declared resident but is not in the '
                    f'batch layout P((x,y),None,...) on this mesh; place it once with '
                    f'distrib_la.batch_layout')
        return _run(*operands)
    run.lower = _run.lower          # HLO/collective census of the same executable
    return run


def _replicate_batch_vector(v, *, px: int, py: int):
    """Restore the service's replicated eigenvalue-vector contract."""
    if px * py == 1:
        return v
    return jax.lax.all_gather(
        v, ("x", "y"), axis=0, tiled=True)


def _batch_layout_eigh_kernel(op: str, mesh: Mesh, n: int, dtype_name: str):
    """Canonical ``(P, n, n)`` (one matrix per rank) batch-layout eigh executable.

    Keyed without the outer batch size ``B`` so ``B = P``, ``2*P``, ``3*P``, ...
    all share ONE compiled eigh executable across the run.
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    key = ("batch_layout", op, mesh_key(mesh), int(n), str(dtype_name))
    fn = _JIT_CACHE.get(key)
    if fn is None:
        spec = P(("x", "y"), None, None)

        def _body(local, nbatch):
            W, Z = _local_stack_eigh(op, local, nbatch=nbatch, py=py)
            return _replicate_batch_vector(W, px=px, py=py), Z

        fn = jax.jit(shard_map(_body, mesh=mesh, in_specs=(spec, P()),
                               out_specs=(P(), spec), check_vma=False))
        _JIT_CACHE[key] = fn
    return fn


def _batch_slab_slice(mesh: Mesh):
    """Extract local slab ``s`` ``(P, n, n)`` from ``(k*P, n, n)`` with zero comms."""
    key = ("batch_slab_slice", mesh_key(mesh))
    fn = _JIT_CACHE.get(key)
    if fn is None:
        spec = P(("x", "y"), None, None)
        fn = jax.jit(
            shard_map(
                lambda local, s: jax.lax.dynamic_slice_in_dim(local, s, 1, axis=0),
                mesh=mesh, in_specs=(spec, P()), out_specs=spec, check_vma=False,
            ),
            out_shardings=NamedSharding(mesh, spec),
        )
        _JIT_CACHE[key] = fn
    return fn


def _batch_slab_join(mesh: Mesh, k: int):
    """Join ``k`` solved ``(P, n)`` / ``(P, n, n)`` slabs into ``(k*P, ...)`` locally."""
    k = int(k)
    key = ("batch_slab_join", mesh_key(mesh), k)
    fn = _JIT_CACHE.get(key)
    if fn is None:
        spec = P(("x", "y"), None, None)

        def _join(*args):
            ws = args[:k]
            zs = args[k:]
            w_all = jnp.stack(ws, axis=1).reshape((-1, ws[0].shape[-1]))
            z_all = jnp.concatenate(zs, axis=0)
            return w_all, z_all

        fn = jax.jit(
            shard_map(
                _join, mesh=mesh,
                in_specs=(P(),) * k + (spec,) * k,
                out_specs=(P(), spec), check_vma=False,
            ),
            out_shardings=(NamedSharding(mesh, P()), NamedSharding(mesh, spec)),
        )
        _JIT_CACHE[key] = fn
    return fn


def batch_layout_eigh_call(op: str, mesh: Mesh, A, *, real_rows: int | None = None):
    """Route (c) without movement, for an operand already in batch layout.

    ``A`` is ``(B, N, N)`` at ``P(('x','y'), None, None)`` with ``B`` a
    multiple of ``Px*Py``: rank ``x*Py + y`` owns rows
    ``[rank*B/P, (rank+1)*B/P)`` as whole matrices. Solves in ``B / P`` slabs
    through ONE canonical ``(P, N, N)`` compiled executable (zero extra
    compiles when ``B`` varies across ``P, 2*P, ...``; zero slice/join
    overhead when ``B == P``); rows whose global index is ``>= real_rows``
    enter as zeros and their outputs are exact zeros. Eigenvalues return
    replicated through ``all_gather``; vectors stay in batch layout. ``op`` is
    ``eigh``, ``checked_eigh`` or ``normal_eigh`` (the right singular
    vectors of ``A`` from the N x N eigh of ``A.H @ A``; the spectrum is the
    N singular values, ascending), the same equations as
    :func:`batch_reshard_call`, and both routes run the same local solve.
    """
    if op not in ("eigh", "checked_eigh", "normal_eigh"):
        raise ValueError(
            f"batch layout: unsupported op {op!r}; expected eigh|checked_eigh|normal_eigh")
    axes = tuple(mesh.axis_names)
    if "x" not in axes or "y" not in axes:
        raise ValueError(f"batch layout: expected a mesh with ('x','y'), got {axes!r}")
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py
    if A.ndim != 3 or int(A.shape[1]) != int(A.shape[2]):
        raise ValueError(f"batch layout {op}: expected A of shape (B,N,N), got {tuple(A.shape)}")
    nb, n = int(A.shape[0]), int(A.shape[1])
    if nb < 1 or nb % ndev:
        raise ValueError(
            f"batch layout {op}: the leading batch B={nb} must be a positive multiple of "
            f"Px*Py={ndev}; synthetic slots are the caller's (pass real_rows)")
    nreal = nb if real_rows is None else int(real_rows)
    if not 1 <= nreal <= nb:
        raise ValueError(f"batch layout {op}: real_rows={real_rows} outside [1, {nb}]")
    fn = _batch_layout_eigh_kernel(op, mesh, n, str(A.dtype))
    from distrib_la._collectives import device_put_process_local_cached
    rep = NamedSharding(mesh, P())
    k = nb // ndev
    if k == 1:
        return fn(A, device_put_process_local_cached(np.int32(nreal), rep))
    slicer = _batch_slab_slice(mesh)
    joiner = _batch_slab_join(mesh, k)
    w_slabs, z_slabs = [], []
    for s in range(k):
        slab_real = 0 if nreal <= s else min(ndev, (nreal - 1 - s) // k + 1)
        a_s = slicer(A, device_put_process_local_cached(np.int32(s), rep))
        w_s, z_s = fn(a_s, device_put_process_local_cached(np.int32(slab_real), rep))
        w_slabs.append(w_s)
        z_slabs.append(z_s)
    return joiner(*w_slabs, *z_slabs)


def batch_reshard_call(
    op: str,
    mesh: Mesh,
    ops: Sequence,
    *, rcond=None,
):
    """Run route (c): face→batch, local dense op, inverse exchange.

    The returned arrays obey the ordinary :meth:`Plan.batched` layout:
    matrix outputs at ``P(None,'x','y')`` and eigh eigenvalues replicated.
    The service-internal ``normal_eigh`` operation transports the original
    square response and returns its right singular vectors and singular
    values from the local eigh of ``A.H @ A`` (the polar owner's
    ``_normal_svd``); the length-n spectrum keeps the ordinary vector gather.
    """
    ops = tuple(ops)
    validate_batch_reshard_operands(op, mesh, ops)
    sig = tuple((tuple(int(s) for s in x.shape), str(x.dtype)) for x in ops)
    if op == "polar" and not _inside_trace(*ops):
        s_g, link_g, ok_i32 = reshard_program("polar_gram", mesh, sig, rcond)(*ops)
        if bool(np.all(jax.device_get(ok_i32))):
            return s_g, link_g
        for _buf in (s_g, link_g, ok_i32):
            if isinstance(_buf, jax.Array) and not _buf.is_deleted():
                _buf.delete()
        return reshard_program("polar_dilation", mesh, sig, rcond)(*ops)
    return reshard_program(op, mesh, sig, rcond)(*ops)


def reshard_program(op: str, mesh: Mesh, signature, rcond=None):
    """The jitted route-(c) program of :func:`batch_reshard_call` for operand
    ``signature`` (``((shape, dtype), ...)``), built once. Its compiled size
    is what :meth:`distrib_la.plan.Plan.stack_route` admits."""
    nbatch = int(signature[0][0][0])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    batch_pad = -(-nbatch // (px * py)) * px * py - nbatch
    key = (op, mesh_key(mesh), tuple(signature), rcond)
    fn = _JIT_CACHE.get(key)
    if fn is None:
        in_specs = tuple(P(None, "x", "y") for _ in signature)
        if op == "polar_gram":
            out_specs = (P(), P(None, "x", "y"), P())
        elif op in ("eigh", "checked_eigh", "normal_eigh", "polar", "polar_dilation"):
            out_specs = (P(), P(None, "x", "y"))
        else:
            out_specs = P(None, "x", "y")

        def _body(*local_faces):
            if op == "solve_lu":
                A, B = _face_to_batch_pair(
                    _pad_leading(local_faces[0], batch_pad),
                    _pad_leading(local_faces[1], batch_pad),
                    px=px, py=py,
                )
                X = _local_solve_lu(A, B, nbatch=nbatch, py=py, batch_pad=batch_pad)
                return _batch_to_face(X, px=px, py=py)[:nbatch]

            A = _face_to_batch(_pad_leading(local_faces[0], batch_pad), px=px, py=py)

            real = _real_mask(int(A.shape[0]), nbatch, py) if batch_pad else None

            def _mask(x, fill=None):
                if real is None:
                    return x
                f = jnp.zeros((), x.dtype) if fill is None else fill
                return jnp.where(real[(...,) + (None,) * (x.ndim - 1)], x, f)

            if op == "polar_gram":
                from distrib_la.polar import _polar_gram_attempt
                Z, W, ok = _polar_gram_attempt(_mask(A), native_eigh, rcond)
                row_ok = ok if real is None else (ok | (~real))
                all_ok = jax.lax.pmin(jnp.all(row_ok).astype(jnp.int32), ("x", "y"))
                return (_replicate_batch_vector(_mask(W), px=px, py=py)[:nbatch],
                        _batch_to_face(_mask(Z), px=px, py=py)[:nbatch],
                        all_ok)

            if op == "polar_dilation":
                from distrib_la.polar import _polar_from_dilation
                Z, W = _polar_from_dilation(_mask(A), native_eigh, rcond)
                return (_replicate_batch_vector(_mask(W), px=px, py=py)[:nbatch],
                        _batch_to_face(_mask(Z), px=px, py=py)[:nbatch])

            if op == "polar":
                from distrib_la.polar import _polar_from_matrix
                Z, W = _polar_from_matrix(_mask(A), native_eigh, rcond)
                return (_replicate_batch_vector(_mask(W), px=px, py=py)[:nbatch],
                        _batch_to_face(_mask(Z), px=px, py=py)[:nbatch])

            if op in ("eigh", "checked_eigh", "normal_eigh"):
                W, Z = _local_stack_eigh(op, A, nbatch=nbatch, py=py)
                return (_replicate_batch_vector(W, px=px, py=py)[:nbatch],
                        _batch_to_face(Z, px=px, py=py)[:nbatch])

            eye = jnp.eye(A.shape[-1], dtype=A.dtype) if real is not None else None
            L = _mask(jnp.linalg.cholesky(_mask(A, eye)))
            return _batch_to_face(L, px=px, py=py)[:nbatch]

        mapped = shard_map(
            _body, mesh=mesh, in_specs=in_specs, out_specs=out_specs,
            check_vma=False)
        # Do not request donation here.  The two explicit exchanges on each
        # side prevent XLA from aliasing a face input to the final face
        # output; asking anyway emits "donated buffers were not usable" on
        # every call.  Plan.donates remains the conservative caller contract
        # (a caller never relies on survival), while this route stays quiet.
        fn = jax.jit(mapped)
        _JIT_CACHE[key] = fn
    return fn


_ROUNDS_OPS = frozenset({"eigh", "checked_eigh", "normal_eigh", "solve_lu"})


def reshard_rounds_call(op: str, mesh: Mesh, *ops, rounds: int, shifted: bool = False):
    """Route (c) on a face stack in ``rounds`` slices of ``m = ceil(B/rounds)`` matrices.

    Supports single-operand eigh ops (``eigh``, ``checked_eigh``, ``normal_eigh``)
    and two-operand ``solve_lu`` (``A, B``).  When ``rounds >= 2`` and ``shifted=False``,
    inlines ``_face_to_batch`` (fused pair for ``solve_lu``), local compute, and
    ``_batch_to_face`` into ONE outer ``shard_map``: when ``local_share >= 2``, halves
    micro-slice ``m`` and runs a 1-stage software-pipelined ``lax.scan`` (prefetching
    ``A_next`` and deferring ``Z_prev`` writeback overlapped with ``local_op(A_cur)``);
    when ``local_share < 2``, runs a sequential ``lax.scan`` inside the same single
    ``shard_map`` so peak whole-matrix HBM stays at 1 matrix per rank (matching
    ``analytic_op_bytes``).  ``shifted=True`` stays on the non-pipelined path.
    """
    if op not in _ROUNDS_OPS:
        raise ValueError(
            f"reshard_rounds_call: unsupported op {op!r}; expected one of "
            f"{sorted(_ROUNDS_OPS)} (use batch_reshard_call for cholesky/polar)")
    if shifted and op == "solve_lu":
        raise ValueError("reshard_rounds_call: shifted=True is supported only for eigh ops")
    if not ops:
        raise ValueError(f"reshard_rounds_call {op}: expected at least one operand")
    nb = int(ops[0].shape[0])
    rounds = max(1, min(int(rounds), nb))
    m0 = -(-nb // rounds)
    slice_structs = tuple(jax.ShapeDtypeStruct((m0, *x.shape[1:]), x.dtype) for x in ops)
    validate_batch_reshard_operands(op, mesh, slice_structs)
    sig = tuple((tuple(int(s) for s in x.shape), str(x.dtype)) for x in slice_structs)

    def slice_program():
        program = reshard_program(op, mesh, sig)
        if not shifted:
            return program
        from distrib_la._result_check import shifted as shift
        from distrib_la.matmul import matmul
        return shift(program, matmul=partial(matmul, mesh=mesh, backend="off"))

    if rounds == 1:
        return slice_program()(*ops)
    full_sig = tuple((tuple(int(s) for s in x.shape), str(x.dtype)) for x in ops)
    key = ("rounds", op, mesh_key(mesh), full_sig, rounds, bool(shifted))
    fn = _JIT_CACHE.get(key)
    if fn is None:
        face, replicated = NamedSharding(mesh, P(None, "x", "y")), NamedSharding(mesh, P())
        if shifted:
            program = slice_program()
            starts = np.asarray([min(r * m0, nb - m0) for r in range(rounds)], np.int32)
            n = int(ops[0].shape[-1])
            real = np.empty((), ops[0].dtype).real.dtype

            @partial(jax.jit, out_shardings=(replicated, face))
            def fn(a):
                def body(carry, start):
                    w_all, z_all = carry
                    x = jax.lax.with_sharding_constraint(
                        jax.lax.dynamic_slice_in_dim(a, start, m0, axis=0), face)
                    w, z = program(x)
                    return (jax.lax.dynamic_update_slice_in_dim(w_all, w.astype(w_all.dtype), start, axis=0),
                            jax.lax.with_sharding_constraint(
                                jax.lax.dynamic_update_slice_in_dim(z_all, z, start, axis=0), face)), None
                init = (jnp.zeros((nb, n), real),
                        jax.lax.with_sharding_constraint(jnp.zeros_like(a), face))
                (w, z), _ = jax.lax.scan(body, init, starts, unroll=1)
                return w, z
        else:
            px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
            p = px * py
            local_share0 = -(-m0 // p)
            m = (local_share0 // 2) * p if local_share0 >= 2 else m0
            n_rounds = -(-nb // m)
            batch_pad = (-m) % p
            starts = [min(r * m, nb - m) for r in range(n_rounds)]
            scan_cur = np.asarray(starts[1:-1], np.int32)
            scan_next = np.asarray(starts[2:], np.int32)
            n = int(ops[0].shape[-1])
            real_dt = np.empty((), ops[0].dtype).real.dtype
            in_specs = tuple(P(None, "x", "y") for _ in ops)
            out_specs = P(None, "x", "y") if op == "solve_lu" else (P(), P(None, "x", "y"))
            out_shardings = face if op == "solve_lu" else (replicated, face)

            def _pipe(*local_ops):
                if op == "solve_lu":
                    a_loc, b_loc = local_ops

                    def _fetch(start):
                        return _face_to_batch_pair(
                            _pad_leading(jax.lax.dynamic_slice_in_dim(a_loc, start, m, axis=0), batch_pad),
                            _pad_leading(jax.lax.dynamic_slice_in_dim(b_loc, start, m, axis=0), batch_pad),
                            px=px, py=py,
                        )

                    def _compute(pair):
                        return _local_solve_lu(pair[0], pair[1], nbatch=m, py=py, batch_pad=batch_pad)

                    def _writeback(out_all, start, x_loc):
                        x_sl = _batch_to_face(x_loc, px=px, py=py)[:m]
                        return jax.lax.dynamic_update_slice_in_dim(out_all, x_sl, start, axis=0)

                    out_all = jnp.zeros_like(b_loc)
                elif op in ("eigh", "checked_eigh", "normal_eigh"):
                    (a_loc,) = local_ops

                    def _fetch(start):
                        a_sl = jax.lax.dynamic_slice_in_dim(a_loc, start, m, axis=0)
                        return _face_to_batch(_pad_leading(a_sl, batch_pad), px=px, py=py)

                    def _compute(a_cur):
                        return _local_stack_eigh(op, a_cur, nbatch=m, py=py)

                    def _writeback(out_all, start, wz_loc):
                        w_all, z_all = out_all
                        w_loc, z_loc = wz_loc
                        w_sl = _replicate_batch_vector(w_loc, px=px, py=py)[:m].astype(w_all.dtype)
                        z_sl = _batch_to_face(z_loc, px=px, py=py)[:m]
                        return (
                            jax.lax.dynamic_update_slice_in_dim(w_all, w_sl, start, axis=0),
                            jax.lax.dynamic_update_slice_in_dim(z_all, z_sl, start, axis=0),
                        )

                    out_all = (jnp.zeros((nb, n), real_dt), jnp.zeros_like(a_loc))
                else:
                    raise ValueError(
                        f"reshard_rounds_call: unsupported op {op!r}; expected one of "
                        f"{sorted(_ROUNDS_OPS)}")

                if local_share0 < 2 or n_rounds < 2:
                    scan_starts = np.asarray(starts, np.int32)

                    def _seq_step(out_all_c, start):
                        return _writeback(out_all_c, start, _compute(_fetch(start))), None

                    out_all, _ = jax.lax.scan(_seq_step, out_all, scan_starts, unroll=1)
                    return out_all

                in_0 = _fetch(starts[0])
                in_cur = _fetch(starts[1])
                out_prev = _compute(in_0)
                prev_start = jnp.int32(starts[0])

                if n_rounds > 2:
                    def _step(carry, pair):
                        out_all_c, in_c, out_p, p_start = carry
                        cur_start, next_start = pair
                        out_all_n = _writeback(out_all_c, p_start, out_p)
                        in_n = _fetch(next_start)
                        out_c = _compute(in_c)
                        return (out_all_n, in_n, out_c, cur_start), None

                    (out_all, in_cur, out_prev, prev_start), _ = jax.lax.scan(
                        _step, (out_all, in_cur, out_prev, prev_start),
                        (scan_cur, scan_next), unroll=1,
                    )

                out_all = _writeback(out_all, prev_start, out_prev)
                out_last = _compute(in_cur)
                return _writeback(out_all, starts[-1], out_last)

            fn = jax.jit(
                shard_map(_pipe, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
                out_shardings=out_shardings,
            )
        _JIT_CACHE[key] = fn
    return fn(*ops)
