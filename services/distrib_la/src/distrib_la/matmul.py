"""Top-level distributed GEMM.

The explicit ``batched_route='auto'`` route runs the face GEMM,
:func:`distrib_la.panel_matmul`'s batched SUMMA, on every platform
for every backend name except ``'off'`` (the retired provider names
``'cublasmp'``, ``'cusolvermp'`` and ``'scalapack'`` included:
no native batched GEMM is called).

The default ``batched_route='batch_reshard'`` route moves A, B and C from
faces to whole matrices in one all_to_all over (x, y) each, runs local
``jnp.matmul``, then applies the literal inverse exchange to D.  Use ``backend='off'``
with that route for a provider-free call; any other name still needs the
square mesh the face GEMM needs.
"""
from __future__ import annotations

from functools import lru_cache, partial
from typing import Union

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from jax import shard_map
from distrib_la.plan import (BATCHED_ROUTE_CHOICES, BATCHED_ROUTE_DEFAULT,
                             ROUTE_BATCH_RESHARD, ensure_sharding)

__all__ = ["MATMUL_BACKEND_CHOICES", "matmul", "resolve_matmul_backend", "summa_panel_bytes"]

MATMUL_BACKEND_CHOICES = (
    "auto", "off", "distributed", "cusolvermp", "cublasmp",
    "scalapack",
)
"""Public provider vocabulary accepted by :func:`matmul` and its resolver."""

_OP_CODE = {"N": 0, "T": 1, "C": 2}
#: The face GEMM every platform resolves to: :func:`distrib_la.panel_matmul`.
PANEL = "panel_matmul"


def _mesh_shape(mesh: Mesh) -> tuple[int, int]:
    if tuple(mesh.axis_names) != ("x", "y") or len(mesh.devices.shape) != 2:
        raise ValueError(
            "matmul mesh must be exactly 2-D with y-minor axes "
            f"('x','y'); got axes={mesh.axis_names}, "
            f"shape={mesh.devices.shape}")
    return int(mesh.shape["x"]), int(mesh.shape["y"])


def resolve_matmul_backend(requested: str, mesh: Mesh, *,
                           batched_route: str = BATCHED_ROUTE_DEFAULT) -> str:
    """Resolve a public request to an actual GEMM provider.

    Every name except ``off`` selects the face GEMM,
    :func:`distrib_la.panel_matmul` (:data:`PANEL`), on every platform; it
    needs a square mesh.  ``off`` is legal only with the local
    ``batch_reshard`` route, where no provider call is made.
    """
    requested = str(requested).strip().lower()
    route = str(batched_route).strip().lower()
    if requested not in MATMUL_BACKEND_CHOICES:
        from distrib_la.resolve import REMOVED_BACKENDS
        if requested in REMOVED_BACKENDS:
            raise ValueError(f"`{requested}` was removed: {REMOVED_BACKENDS[requested]}")
        raise ValueError(
            f"matmul backend must be one of "
            f"{'|'.join(MATMUL_BACKEND_CHOICES)}, got {requested!r}")
    if route not in BATCHED_ROUTE_CHOICES:
        raise ValueError(
            f"matmul batched_route must be one of "
            f"{'|'.join(BATCHED_ROUTE_CHOICES)}, got {route!r}")
    if requested == "off":
        if route != ROUTE_BATCH_RESHARD:
            raise RuntimeError(
                "matmul backend 'off' has no distributed provider; select "
                "batched_route='batch_reshard' for all-to-all/local GEMM")
        return "off"
    px, py = _mesh_shape(mesh)
    if px != py:
        raise ValueError(
            f"matmul: the face GEMM (distrib_la.panel_matmul) needs a square mesh; "
            f"got {px}x{py}")
    return PANEL


def _op_shape(shape: tuple[int, int], op: str) -> tuple[int, int]:
    return shape if op == "N" else (shape[1], shape[0])


def _validate_operands(A, B, C, transa: str, transb: str):
    if A.ndim not in (2, 3) or B.ndim != A.ndim:
        raise ValueError(
            "distrib_la.matmul expects A and B to be both rank 2 or both "
            f"rank 3; got A={A.shape}, B={B.shape}")
    if C is not None and C.ndim != A.ndim:
        raise ValueError(f"C rank {C.ndim} does not match A/B rank {A.ndim}")
    real_partner = C is None and {str(A.dtype), str(B.dtype)} == {"float64", "complex128"}
    if not real_partner and (A.dtype != B.dtype or (C is not None and A.dtype != C.dtype)):
        raise ValueError(
            f"matmul dtypes disagree: A={A.dtype}, B={B.dtype}, "
            f"C={None if C is None else C.dtype}")
    if A.ndim == 3 and int(A.shape[0]) != int(B.shape[0]):
        raise ValueError(
            f"matmul batch dims disagree: A={A.shape[0]}, B={B.shape[0]}")
    if A.ndim == 3 and int(A.shape[0]) < 1:
        raise ValueError("matmul batch must be nonempty")
    a_shape = _op_shape((int(A.shape[-2]), int(A.shape[-1])), transa)
    b_shape = _op_shape((int(B.shape[-2]), int(B.shape[-1])), transb)
    if a_shape[1] != b_shape[0]:
        raise ValueError(
            f"matmul contraction mismatch: op(A)={a_shape}, op(B)={b_shape}")
    out = ((int(A.shape[0]), a_shape[0], b_shape[1])
           if A.ndim == 3 else (a_shape[0], b_shape[1]))
    if C is not None and tuple(C.shape) != out:
        raise ValueError(f"C shape {tuple(C.shape)} != output shape {out}")
    return out


@partial(jax.jit, static_argnums=(0, 1, 2))
def _zeros(shape, dtype, sharding):
    """Allocate a sharded zero tile with one executable per shape and dtype."""
    return jax.lax.with_sharding_constraint(
        jnp.zeros(shape, dtype=dtype), sharding)


_PANEL_FLOOR_CAP_BYTES = 16 * 1024 * 1024  # 16 MiB minimum skinny-output panel floor
_PANEL_K_TARGET = 512                       # target contraction columns per SUMMA panel
_PANEL_ROOM_CAP_MAX = 2 << 30               # 2 GiB hard panel ceiling
_PANEL_ROOM_CAP_MIN = 64 << 20              # 64 MiB minimum room-scaled cap


def summa_panel_bytes(
    item: int, nb: int, a_shape: tuple[int, ...], b_shape: tuple[int, ...],
    m: int, n: int, px: int, py: int, *, room: int | float | None = None,
    floor: int = _PANEL_ROOM_CAP_MIN, ceil: int = _PANEL_ROOM_CAP_MAX,
) -> int:
    """Geometry-aware per-rank SUMMA panel budget for :func:`distrib_la.panel_matmul`.

    Equals one output face tile for square/large outputs, and scales skinny
    outputs by a ``K_TARGET = 512`` panel budget bounded by ``a_tile + b_tile``
    and the power-of-2 bucketed cap from :func:`lxkit.memory.panel_budget_bytes`
    in ``[floor, ceil]``.  Exhausted ``room <= 0`` or ``RoomExhausted`` clamps
    to ``floor`` rather than falling back to ``ceil``.
    """
    from lxkit import memory

    out_tile = item * nb * (-(-m // px)) * (-(-n // py))
    a_tile = item * nb * (-(-int(a_shape[-2]) // px)) * (-(-int(a_shape[-1]) // py))
    b_tile = item * nb * (-(-int(b_shape[-2]) // px)) * (-(-int(b_shape[-1]) // py))
    per_col = item * nb * ((-(-m // px)) + (-(-n // py)))
    k_floor = 2 * _PANEL_K_TARGET * per_col
    hi = max(1, int(ceil))
    lo = max(1, min(int(floor), hi))
    room_cap = memory.panel_budget_bytes(0.10, floor=lo, ceil=hi, room_bytes=room)
    return max(
        1,
        min(
            room_cap,
            max(out_tile, min(a_tile + b_tile, max(_PANEL_FLOOR_CAP_BYTES, k_floor))),
        ),
    )


_panel_budget_bytes = summa_panel_bytes


def _panel(mesh, A, B, C, *, alpha, beta, transa, transb, out_shape=None, room=None):
    """The face GEMM: :func:`distrib_la.panel_matmul`, ``alpha·op(A)·op(B) + beta·C``.
    Transposed operands ride the square-mesh panel route (one ``ppermute`` per
    operand); the panel budget is one output tile per rank (floored for skinny
    outputs by :func:`summa_panel_bytes`).  With ``beta != 0``
    the panels accumulate into ``C`` (applying ``beta`` on panel 0 and ``alpha``
    in each local product; ``C`` is donated), so no output-sized product is
    held beside ``C``.  ``C`` may be ``None`` when ``beta == 0``; ``out_shape``
    then gives the output shape."""
    from distrib_la._panel_matmul import panel_matmul
    px, py = _mesh_shape(mesh)
    nq, m, n = (int(v) for v in (C.shape if C is not None else out_shape))
    panel_cap = summa_panel_bytes(
        int(A.dtype.itemsize), nq, tuple(int(v) for v in A.shape),
        tuple(int(v) for v in B.shape), m, n, px, py, room=room)
    return panel_matmul(
        A, B, mesh=mesh, panel_bytes=panel_cap, transa=transa, transb=transb,
        c=C if beta != 0 else None, alpha=alpha, beta=beta)


@lru_cache(maxsize=None)
def _tile_program(mesh, fn):
    """``fn`` on every tile of a face stack."""
    face = P(None, "x", "y")
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=face, out_specs=face, check_vma=False),
                   out_shardings=NamedSharding(mesh, face))


@lru_cache(maxsize=None)
def _parts_of(axis: int, conj: bool):
    return lambda t: jnp.concatenate([t.real, -t.imag if conj else t.imag], axis)


@lru_cache(maxsize=None)
def _whole_of(axis: int):
    return lambda t: jax.lax.complex(*jnp.split(t, 2, axis))


def _as_complex128(t):
    return t.astype(jnp.complex128)


def _real_partner(A, B, *, mesh, transa, transb, **how):
    """``op(A) @ op(B)`` with one real operand, half the flops of the complex product.

    The real and the imaginary part of the complex operand lie side by side in each tile: twice the
    columns of ``op(B)``, or twice the rows of ``op(A)``, of one real product.  When the complex
    operand is transposed (``trans != 'N'``), its stored free axis swaps mesh axes (``x <-> y``),
    so the local ``[real, imag]`` split stays aligned with the output face tiles only on square
    meshes (``px == py``) or when ``trans == 'N'``.
    """
    left = A.dtype.kind == "c"
    trans = transa if left else transb
    px, py = _mesh_shape(mesh)
    if px != py and trans != "N":
        raise ValueError(
            f"_real_partner requires a square mesh or non-transposed complex operand; "
            f"got mesh={px}x{py}, trans={trans!r}")
    free = -2 if left == (trans == "N") else -1          # the axis of the stored operand that is not contracted
    parts = _tile_program(mesh, _parts_of(free, trans == "C"))(A if left else B)
    real = "N" if trans == "N" else "T"
    out = (matmul(parts, B, mesh=mesh, transa=real, transb=transb, **how) if left
           else matmul(A, parts, mesh=mesh, transa=transa, transb=real, **how))
    return _tile_program(mesh, _whole_of(-2 if left else -1))(out)


def _batch_reshard(mesh, A, B, C, *, alpha, beta, transa, transb):
    fn = _batch_reshard_program(mesh, int(A.shape[0]), A.dtype,
                               alpha, beta, transa, transb, C is not None)
    return fn(A, B, C) if C is not None else fn(A, B)


@lru_cache(maxsize=64)
def _batch_reshard_program(mesh, nb, dtype, alpha, beta, transa, transb, has_c):
    """Cache only static geometry and scalars, never a caller's matrix."""
    from distrib_la._batch_reshard import (_batch_to_face, _face_to_batch,
                                           _real_mask)

    px, py = _mesh_shape(mesh)
    ptotal = px * py
    nb_pad = ((nb + ptotal - 1) // ptotal) * ptotal
    pad = nb_pad - nb
    def _gemm(a, b, c):
        if transa != "N":
            a = jnp.swapaxes(a, -1, -2)
            if transa == "C":
                a = jnp.conj(a)
        if transb != "N":
            b = jnp.swapaxes(b, -1, -2)
            if transb == "C":
                b = jnp.conj(b)
        d = jnp.asarray(alpha, dtype) * jnp.matmul(a, b)
        if c is not None:
            d = d + jnp.asarray(beta, dtype) * c
        return d

    def _body(a, b, c):
        if pad:
            a = jnp.pad(a, ((0, pad), (0, 0), (0, 0)))
            b = jnp.pad(b, ((0, pad), (0, 0), (0, 0)))
            if c is not None:
                c = jnp.pad(c, ((0, pad), (0, 0), (0, 0)))
        a = _face_to_batch(a, px=px, py=py)
        b = _face_to_batch(b, px=px, py=py)
        if c is not None:
            c = _face_to_batch(c, px=px, py=py)
        # Single vectorized batched GEMM; synthetic rows are exact zeros from
        # padding and masked cleanly after the multiply (rank 0 sets wall time).
        d = _gemm(a, b, c)
        if pad:
            real = _real_mask(int(d.shape[0]), nb, py)
            d = jnp.where(real[:, None, None], d, jnp.zeros((), d.dtype))
        d = _batch_to_face(d, px=px, py=py)
        return d[:nb]

    if has_c:
        @partial(shard_map, mesh=mesh,
                 in_specs=(P(None, "x", "y"),) * 3,
                 out_specs=P(None, "x", "y"), check_vma=False)
        def _local(a, b, c):
            return _body(a, b, c)
    else:
        @partial(shard_map, mesh=mesh,
                 in_specs=(P(None, "x", "y"),) * 2,
                 out_specs=P(None, "x", "y"), check_vma=False)
        def _local(a, b):
            return _body(a, b, None)

    # Exchanges prevent reliable face-input/output aliasing.
    return jax.jit(_local)


def staged_fits(mesh, a_shape, b_shape, dtype, transa, transb, budget_bytes,
                *, has_c: bool = False) -> bool:
    """Whether the staged route wins on HBM + 2D comm/utilization via :func:`distrib_la.plan.decide_route`."""
    from distrib_la.plan import decide_route
    ta, tb = str(transa).upper(), str(transb).upper()
    dt_name = jnp.dtype(dtype).name
    price = int(route_bytes(mesh, tuple(a_shape), tuple(b_shape), dt_name, ta, tb,
                            has_c=bool(has_c)))
    nb = int(a_shape[0]) if len(a_shape) == 3 else 1
    m, k = _op_shape((int(a_shape[-2]), int(a_shape[-1])), ta)
    _, n = _op_shape((int(b_shape[-2]), int(b_shape[-1])), tb)
    px, py = _mesh_shape(mesh)
    n_geom = max(1, int(round((m * k * n) ** (1.0 / 3.0))))
    if m % px == 0 and k % px == 0 and k % py == 0 and n % py == 0:
        import math
        tile = math.lcm(px, py)
        n_geom = max(tile, ((n_geom + tile // 2) // tile) * tile)
    return decide_route(
        "matmul",
        nb=nb,
        n=n_geom,
        dtype=dtype,
        mesh=mesh,
        room=budget_bytes,
        workspace_bytes=price,
        whole_mesh_available=(px == py),
    ).local_batch


@lru_cache(maxsize=None)
def route_bytes(mesh, a_shape, b_shape, dtype, transa="N", transb="N",
                route=ROUTE_BATCH_RESHARD, backend="off", has_c: bool = False,
                room: int | None = None) -> float:
    """Analytic per-rank bytes :func:`matmul` allocates beside its face operands on ``route``.

    Closed-form byte accounting (zero throwaway XLA compiles, exact ``panel_matmul``
    ``<= K/p`` panel bounds).
    """
    from distrib_la._panel_matmul import _interleaved_width
    dt = jnp.dtype(dtype)
    ta, tb = str(transa).upper(), str(transb).upper()
    route_norm = str(route).strip().lower()
    resolve_matmul_backend(backend, mesh, batched_route=route_norm)
    a_s, b_s = tuple(int(v) for v in a_shape), tuple(int(v) for v in b_shape)
    _validate_operands(jax.ShapeDtypeStruct(a_s, dt), jax.ShapeDtypeStruct(b_s, dt), None, ta, tb)
    px, py = _mesh_shape(mesh)
    ranks = px * py
    item = int(dt.itemsize)
    nb = a_s[0] if len(a_s) == 3 else 1
    m, k = _op_shape((a_s[-2], a_s[-1]), ta)
    _, n = _op_shape((b_s[-2], b_s[-1]), tb)
    face_out = -(-(nb * m * n * item) // ranks)
    if route_norm == ROUTE_BATCH_RESHARD:
        share = -(-nb // ranks)
        whole = share * (m * k + k * n + m * n) * item
        c_whole = share * m * n * item if has_c else 0
        trans = share * ((m * k if ta != "N" else 0) + (k * n if tb != "N" else 0)) * item
        stage = share * max(m * k, k * n, m * n) * item
        return float(whole + c_whole + trans + stage + face_out)
    m_loc, n_loc = -(-m // px), -(-n // py)
    per_col = item * nb * (m_loc + n_loc)
    panel_cap = summa_panel_bytes(item, nb, a_s, b_s, m, n, px, py, room=room)
    limit = max(1, panel_cap // max(1, per_col))
    width = _interleaved_width(max(px, k), px, limit)
    two_panels = 2 * px * width * per_col
    trans_face = ((nb * m_loc * (-(-k // py)) if ta != "N" else 0)
                  + (nb * (-(-k // px)) * n_loc if tb != "N" else 0)) * item
    return float(face_out + two_panels + trans_face)


def matmul(
    A: jax.Array,
    B: jax.Array,
    C: jax.Array | None = None,
    *,
    mesh: Mesh,
    alpha: Union[float, complex] = 1.0,
    beta: Union[float, complex] = 0.0,
    transa: str = "N",
    transb: str = "N",
    backend: str = "auto",
    batched_route: str = BATCHED_ROUTE_DEFAULT,
    budget_bytes: int | None = None,
) -> jax.Array:
    """Compute ``alpha * op(A) @ op(B) + beta * C`` over ``mesh``.

    Parameters
    ----------
    A, B
        Both rank 2 or both rank 3, with matching dtype, or (without ``C``) one
        float64 and one complex128: half the flops of the complex product.
        Rank-2 matrices use ``P('x','y')``; rank-3 stacks use
        ``P(None,'x','y')`` and must have the same leading batch. ``op(A)`` and
        ``op(B)`` must contract.
    C
        Optional output-shaped addend in the same rank and face layout.  It
        is replaced by zero only when ``beta == 0``; otherwise it is required.
        Provider routes may donate/consume this buffer as GEMM's output;
        callers should not reuse it after the call. The staged route does not
        request donation and skips C entirely when ``beta == 0``.
    mesh
        Exact 2-D JAX mesh with y-minor axes ``('x','y')``. Provider routes
        additionally require cell ``(ix,iy)`` to own process ``ix*Py+iy``.
    alpha, beta
        GEMM scalars.
    transa, transb
        ``'N'`` (unchanged), ``'T'`` (transpose), or ``'C'`` (conjugate
        transpose).
    backend
        A name in :data:`MATMUL_BACKEND_CHOICES`. Every name but ``'off'``
        runs the face GEMM (:func:`distrib_la.panel_matmul`) on every platform.
        ``'off'`` is provider-free and requires the staged route.
    batched_route
        ``'batch_reshard'`` (the default) pads a ragged leading batch with
        zero matrices, exchanges each face into whole per-device matrices in
        one all_to_all over (x, y), runs local JAX GEMM, and returns D
        through the inverse exchange. Explicit ``'auto'`` calls the resolved distributed
        provider.
    budget_bytes
        Optional per-rank device budget. With ``batched_route='auto'`` the
        route becomes a capacity decision: the staged route where its own
        program, compiled at these operands, fits (:func:`staged_fits`);
        otherwise the provider. Pass a value every rank shares.

    Returns
    -------
    jax.Array
        Rank 2 at ``P('x','y')`` or rank 3 at ``P(None,'x','y')``, matching
        the input rank and the shape of ``op(A) @ op(B)``.

    Notes
    -----
    The face GEMM requires a square mesh, one JAX process per mesh cell in
    y-minor order and exact face tiling; a transposed operand moves its tile
    to the transposed grid position by one ``ppermute``.

    The staged route does not require a provider or square mesh when selected
    with ``backend='off'``, but every physical input face and the output face
    must tile the mesh.  Each device holds complete local A, B, C, and D
    matrices for ``ceil(batch/(Px*Py))`` batch elements plus original face,
    exchange-buffer, and native-GEMM storage; it is therefore only a
    below-single-device-capacity route. Each local batch element has complete
    A, B, and D matrices (plus C only when ``beta != 0``); C is not allocated
    or exchanged when ``beta=0``.
    """
    transa, transb = str(transa).upper(), str(transb).upper()
    if transa not in _OP_CODE or transb not in _OP_CODE:
        raise ValueError(
            f"transa/transb must be N/T/C; got {transa!r}/{transb!r}")
    beta_c = complex(beta)
    if C is None and beta_c != 0:
        raise ValueError("C is required when beta is nonzero")
    out_shape = _validate_operands(A, B, C, transa, transb)
    px, py = _mesh_shape(mesh)
    m_out, n_out = int(out_shape[-2]), int(out_shape[-1])
    if m_out % px or n_out % py:
        raise ValueError(
            f"matmul output face must tile {px}x{py}; got ({m_out}, "
            f"{n_out}) with remainders ({m_out % px},{n_out % py})")
    single = A.ndim == 2
    if single:
        A, B = A[None], B[None]
        C = None if C is None else C[None]
        out_shape = (1,) + tuple(out_shape)
    for name, x in (("A", A), ("B", B), ("C", C)):
        if x is None:
            continue
        if int(x.shape[-2]) % px or int(x.shape[-1]) % py:
            raise ValueError(
                f"matmul {name} face must tile {px}x{py}; got {x.shape[-2:]}")
    sharding = NamedSharding(mesh, P(None, "x", "y"))
    A, B = ensure_sharding(A, sharding), ensure_sharding(B, sharding)
    C = None if C is None else ensure_sharding(C, sharding)
    if A.dtype != B.dtype:
        left = A.dtype.kind == "c"
        trans_c = transa if left else transb
        if px == py or trans_c == "N":
            out = _real_partner(A, B, mesh=mesh, transa=transa, transb=transb, backend=backend,
                                batched_route=batched_route, budget_bytes=budget_bytes)
            out = out if complex(alpha) == 1 else alpha * out
            return out[0] if single else out
        # On rectangular meshes (px != py) with a transposed complex operand,
        # local tile [real, imag] splits cross x<->y shard boundaries; promote
        # the real partner to complex128 instead of corrupting the product.
        if left:
            B = _tile_program(mesh, _as_complex128)(B)
        else:
            A = _tile_program(mesh, _as_complex128)(A)
    route = str(batched_route).strip().lower()
    if route == "auto" and budget_bytes is not None:
        if staged_fits(mesh, tuple(int(v) for v in A.shape), tuple(int(v) for v in B.shape),
                       A.dtype, transa, transb, budget_bytes, has_c=(beta_c != 0)):
            route = ROUTE_BATCH_RESHARD
    provider = resolve_matmul_backend(backend, mesh, batched_route=route)
    if route == ROUTE_BATCH_RESHARD or provider == PANEL:
        # CPU/MPI may only create first-use collective communicators from
        # MPI's main thread, never from the XLA worker that runs shard_map.
        from distrib_la._collectives import warm_mesh_cliques
        warm_mesh_cliques(mesh)
    alpha_c = complex(alpha)
    if A.dtype.kind != "c" and (alpha_c.imag or beta_c.imag):
        raise ValueError(
            "matmul alpha/beta must be real for a real operand dtype")
    alpha_arg = alpha_c if A.dtype.kind == "c" else alpha_c.real
    beta_arg = beta_c if A.dtype.kind == "c" else beta_c.real
    if route == ROUTE_BATCH_RESHARD:
        out = _batch_reshard(
            mesh, A, B, C if beta_c != 0 else None,
            alpha=alpha_arg, beta=beta_arg,
            transa=transa, transb=transb)
    else:
        # No zero C for beta == 0: _panel takes the output shape instead (an
        # eager call would otherwise allocate an output-sized zero tile).
        out = _panel(mesh, A, B, C if beta_c != 0 else None, alpha=alpha_arg,
                     beta=beta_arg, transa=transa, transb=transb,
                     out_shape=out_shape, room=budget_bytes)
    return out[0] if single else out
