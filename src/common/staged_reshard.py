"""Explicit volume-preserving staged reshard services.

``face_to_batch_reshard`` — the STAGED face→batch reshard.

The movement-only sibling of :mod:`common.contract_bands`.  Where that
module stages a *contraction* so no ``(μ, μ)``-class tile ever lands on
one rank, this one stages a pure **layout change** that the SPMD
partitioner cannot perform in one step and silently degrades to
replicate-then-repartition::

    (B, M, N)   P(None, 'x', 'y')      →     P(('x','y'), None, None)
    "face":  every rank owns the whole  "batch": every rank owns WHOLE
    batch on its own (M/px, N/py) tile   (M, N) matrices for its own B-rows

Both layouts hold exactly ``B·M·N / (px·py)`` elements per rank, so this
is volume-preserving in both directions.  XLA still refuses it: the tile
multisets are ``{1, px, py}`` and ``{px·py, 1, 1}``, which are not a
permutation of one another, so ``GetReshardAllToAllSourceTargetDims``
does not match and GSPMD takes its documented last resort — replicate
the tensor on every device, then slice.  Its own diagnostic, from the
91-Q MoS2 4x4 exciton path (job 7882974, ``rank`` 672, ``bs`` 64)::

    [SPMD] Involuntary full rematerialization.  The compiler cannot go
    from sharding {devices=[1,8,8]<=[64]} to {devices=[64,1,1]<=[64]}
    efficiently for ... c128[64,84,84] ... jit(_q_batch)/
    sharding_constraint ...  As the last resort, SPMD will replicate the
    tensor and then partition it, which is inefficient.  (b/433785288)

One warning per rank per site; the replicated intermediate is
``B·M·N·16`` bytes per device (462 MB at P=64 on that deck, 231 MB at
P=16) against a 7.2 MB true shard — a 64× per-rank residency blow-up
that is exactly the failure mode the LORRAX scaling target forbids.

WHY STAGING WORKS
-----------------
Split the move into the two single-mesh-axis exchanges it really is, and
each one IS a tile permutation::

    stage 1   P(None, 'x', 'y')  →  P('x', None, 'y')     all_to_all over 'x'
              tiles [1, px, py]  →  [px, 1, py]           split B, concat M
    stage 2   P('x', None, 'y')  →  P(('x','y'), None, None)
              tiles [px, 1, py]  →  [px·py, 1, 1]         split B, concat N

Stage 2's tile multiset still is not a permutation *of the whole mesh* —
but it is one **within each 'x' group**, which is precisely what
``lax.all_to_all(..., 'y', ...)`` expresses and what the partitioner
could not infer.  Issuing both exchanges by hand inside ONE ``shard_map``
(``check_vma=False``) is therefore not an optimisation hint but a
structural guarantee: the partitioner cannot hoist, merge or re-plan
collectives written inside a manual-axis region (the per_q lesson,
QUALITY_PATTERNS §4; the same reason
``contract_bands_block_reshard`` puts its psum_scatters there).

PER-RANK RESIDENCY (the owner's hard constraint)
------------------------------------------------
Every intermediate in the chain is exactly one shard::

    in       (B,        M/px, N/py)   =  B·M·N/(px·py)
    stage 1  (B/px,     M,    N/py)   =  B·M·N/(px·py)
    stage 2  (B/(px·py), M,   N)      =  B·M·N/(px·py)

so the count of live shard-class intermediates is 2 at each collective
(source + destination) and never more — the same count the unstaged form
already had, with the *replicated* member of that pair removed.  Peak
per-rank residency for this array therefore FALLS by ``px·py``; it
cannot rise.  No staging buffer is introduced.

THE SCHEDULE
------------
::

  (B, M_x, N_y)  →  (B_x, M, N_y)  →  (B_xy, M, N)
  all_to_all ax_x  (split B, concat M)      1 exchange, p_x peers
  all_to_all ax_y  (split B, concat N)      1 exchange, p_y peers

It needs ``M % p_x`` and ``N % p_y`` (the input layout's own requirement)
plus ``B % (p_x·p_y)``, moves ``(1 − 1/p)`` of a shard per exchange, and
its largest replica group is ``max(p_x, p_y)``.

ORDER OF THE TWO STAGES (§3.2 of the staged-reshard doctrine)
--------------------------------------------------------------
The two payloads are equal — ``(1 − 1/p)`` of
one shard each — so the axis order is not a payload decision as it is in
``contract_bands_block_reshard``.  It is fixed by the OUTPUT layout
instead: ``P((ax, ay), None, None)`` numbers its B-blocks ``ax``-major,
so B must be cut by ``ax`` first and by ``ay`` second, and rank
``(x, y)`` then holds block ``x·py + y`` exactly as the spec says.  The
happy consequence is that the FINAL exchange rides ``ay`` — the mesh's
minor axis, whose replica groups are consecutive ranks (node-local pairs
at 2 ranks/node on the production layout).  The module still REFUSES a
mesh whose minor axis is not ``ay``, because on such a mesh the block
numbering the caller asked for and the groups the collectives use stop
agreeing.

Evidence pointer for the pattern itself: ``symmetry_maps``'s
``unfold_isdf_operator`` has shipped the same ``shard_map`` +
``lax.all_to_all``
volume-preserving redistribution (with the same explicit divisibility
refusal) since the TRS/umklapp work.  This module is that idiom lifted
out of one call site and given a contract.

MEASURED, first adopter (``bandstructure.bse_setup``'s ``_q_batch``;
job 7883154 against 7882974, same deck, same args, same harness,
cache-cold, coll=mpi).  ``htransform_psi_cQ`` on the 91-Q MoS2 4x4 path::

    P=64   231.39 -> 145.53 s   1.59x    involuntary-remat lines 64 -> 0
    P=16   175.96 -> 186.13 s   0.95x    involuntary-remat lines 16 -> 0

so the P=64/P=16 ratio goes 1.32 -> 0.78.  The P=16 row is stated as
measured: at 16 devices the replicated batch this removes is only
231 MB and the two exchanges run over 4-device groups, so the trade is
close to even and came out ~6% the wrong way.  The primitive's value is
therefore claim-scoped to the regime it was built for — device counts
where ``B·M·N`` replicated per rank is the binding cost — and the
measured domain is CPU/``impl=mpi``/2 ranks per node; no GPU walltime of
this module exists.  Values: byte-identical .dat at both P.

Those two ``involuntary-remat lines N -> 0`` counts are HISTORY, not a
check that can be re-run.  They were read off Frontera's XLA in
2026-07-31, where the partitioner still printed the line quoted above.
The shipped stack no longer prints it at all — see below — so an A/B that
greps for it today reads zero on both arms.

Gate: ``tests/test_staged_reshard.py`` — value parity against the
unstaged chain, and a pin on the compiled module: exactly two
``all-to-all`` ISSUE SITES and no other collective, no per-device buffer
larger than one shard, and a temp allocation below the size of the whole
array.  Its RED TWIN puts the unstaged chain through the same assertion
helper and requires it to raise, in-process and again as a cold compile at
this docstring's own deck geometry.  An instrument that has not been shown
failing is not an instrument (wk_REL README §5.1).

That pin used to be written as a count of the string ``all-to-all(`` plus
a grep of the compiler's ``Involuntary full rematerialization`` warning,
and BOTH were vacuous on CUDA — the count because XLA:GPU spells its
collectives ``all-to-all-start``/``-done`` and read 0 of 2, the grep
because the warning is absent on this XLA on every platform and under both
partitioners even while the replication it announced is still there.  Both
were repaired GPU-first on 2026-08-10; the measurement is
``/pscratch/sd/j/jackm/reshard_instr_0810/`` and the reasoning is at the
head of each section of the gate file.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import warm_mesh_cliques
from runtime.padding import spec_divisor

__all__ = [
    "permute_sharded_axis",
    "band_to_product_r_reshard",
    "face_to_batch_reshard",
    "batch_to_face_reshard",
    "face_to_batch_reshard_supported",
    "shard_local_slice_pad",
    "shard_local_update",
]


# ``band_to_product_r_reshard``'s one mover per ``(mesh, axes)``.
_PRODUCT_R_RESHARD: dict[tuple, tuple[Mesh, Callable]] = {}


def _band_to_product_r_body(a, axes, sizes):
    """Manual-region band-product → reversed r-product move, one local tile."""
    ax_x, ax_y = axes
    p_x, p_y = sizes
    if p_y > 1:
        a = jax.lax.all_to_all(a, ax_y, split_axis=3, concat_axis=1, tiled=True)
    if p_x > 1:
        a = jax.lax.all_to_all(a, ax_x, split_axis=3, concat_axis=1, tiled=True)
    return a


def band_to_product_r_reshard(
    mesh: Mesh, *, axes: tuple[str, str] = ("x", "y")
) -> Callable:
    """Factory for the exact band-product → r-product wavefunction move.

    The input and output contracts are::

        (k, b, s, r)  P(None, (x,y), None, None)
                  ->  P(None, None, None, (y,x))

    This is the two-axis extension of the established ISDF band→r exchange.
    Both stages are inside one manual-axis region, so GSPMD cannot replace
    them with its replicate-then-slice fallback::

        y: split r, concat b  ->  P(None, x, None, y)
        x: split r, concat b  ->  P(None, None, None, (y,x))

    If the incoming flat band-block number is ``x*p_y + y``, the first
    exchange concatenates the ``y`` blocks for each fixed ``x`` and the
    second concatenates those groups in ``x`` order.  The final band order
    is therefore exactly the original global order.  The real-space block
    is first selected by ``y`` and then by ``x``, hence the deliberately
    reversed output tuple ``(y,x)``.  Every intermediate contains exactly
    ``k*b*s*r/(p_x*p_y)`` elements per rank: no axis is ever replicated.

    Callers must zero-pad the free r extent through :mod:`runtime.padding`
    before this service.  This routine owns movement only; it neither pads
    nor changes values.

    One program per ``(mesh, axes)``: the returned mover is memoised, and
    jax's own dispatch cache serves every chunk shape through it.  A fresh
    ``jax.jit`` per call made each r chunk of the Galerkin fit retrace and
    recompile (or re-fetch) the same exchange, ~0.12 s cold and ~0.06 s
    warm with the device idle, on every one of its ~37 chunks.
    """
    # Keyed by value, served only to the same Mesh object: the mover's
    # source-layout guard below requires ``a.sharding.mesh is mesh``.
    hit = _PRODUCT_R_RESHARD.get((mesh, tuple(axes)))
    if hit is not None and hit[0] is mesh:
        return hit[1]
    from jax import shard_map

    ax_x, ax_y = axes
    names = tuple(mesh.axis_names)
    if ax_x not in names or ax_y not in names:
        raise ValueError(
            "band_to_product_r_reshard: mesh axes "
            f"{names} do not contain axes={axes!r}")
    p_x = int(mesh.shape[ax_x])
    p_y = int(mesh.shape[ax_y])
    in_spec = P(None, (ax_x, ax_y), None, None)
    out_spec = P(None, None, None, (ax_y, ax_x))
    band_divisor = spec_divisor(mesh, in_spec, axis=1)
    r_divisor = spec_divisor(mesh, out_spec, axis=3)

    def _body(a):
        return _band_to_product_r_body(a, axes, (p_x, p_y))

    sm = shard_map(
        _body, mesh=mesh, in_specs=(in_spec,), out_specs=out_spec,
        check_vma=False)
    compiled = jax.jit(
        sm,
        in_shardings=NamedSharding(mesh, in_spec),
        out_shardings=NamedSharding(mesh, out_spec),
    )

    def _reshard(a):
        shape = tuple(int(s) for s in a.shape)
        if len(shape) != 4:
            raise ValueError(
                "band_to_product_r_reshard expects rank-4 (k,b,s,r), "
                f"got shape {shape}")
        # Fail BEFORE the shard_map boundary: accepting a replicated or
        # r-sharded array here would let that boundary synthesize the exact
        # implicit generic reshard this service exists to forbid.  Normalize
        # PartitionSpec's elided trailing Nones by the established
        # wfn_transforms convention, then require the run's one Mesh object.
        sharding = getattr(a, "sharding", None)
        if isinstance(sharding, NamedSharding):
            actual_spec = tuple(sharding.spec)
            actual_spec += (None,) * (len(shape) - len(actual_spec))
        else:
            actual_spec = (None,) * len(shape)
        expected_spec = tuple(in_spec)
        expected_spec += (None,) * (len(shape) - len(expected_spec))
        same_mesh = (isinstance(sharding, NamedSharding)
                     and sharding.mesh is mesh)
        if actual_spec != expected_spec or not same_mesh:
            raise ValueError(
                "band_to_product_r_reshard requires an array already "
                f"committed to {in_spec} on the supplied Mesh; got "
                f"spec={P(*actual_spec)} on {type(sharding).__name__}. "
                "Refusing an implicit pre-reshard at the shard_map boundary.")
        from runtime.padding import authenticate_padded_axis
        authenticate_padded_axis(
            shape[1], shape[1], band_divisor,
            name="band-to-r band carrier")
        authenticate_padded_axis(
            shape[3], shape[3], r_divisor,
            name="band-to-r real-space carrier")
        return compiled(a)

    # Production calls enter through ``_reshard`` so the concrete array's
    # committed source layout is checked before any staged/JIT boundary.
    # HLO instrumentation must lower the already-pinned executable directly:
    # wrapping ``_reshard`` in another jit would replace ``a`` by a tracer and
    # erase the concrete ``a.sharding`` fact the guard deliberately requires.
    _reshard.lower = compiled.lower

    warm_mesh_cliques(mesh)
    _PRODUCT_R_RESHARD[(mesh, tuple(axes))] = (mesh, _reshard)
    return _reshard


_SHARD_LOCAL_SLICE_PAD: dict = {}
_SHARD_LOCAL_UPDATE: dict = {}


def shard_local_slice_pad(
    mesh: Mesh,
    *,
    spec: P,
    axis: int,
    mesh_axis: str,
    local_size: int,
) -> Callable:
    """Factory for a device-local slice with an exact-zero tail.

    A normal global slice of a ``P(mesh_axis)`` axis changes the global
    extent and therefore repartitions ownership.  XLA may implement that as
    full replication followed by slicing.  This primitive instead enters a
    manual ``shard_map`` first and indexes *within each already-owned shard*.
    The output keeps ``spec`` and has ``local_size`` entries per shard on
    ``axis``.  Out-of-range tail entries are exact zeros.

    ``start`` is a replicated scalar measured in LOCAL-shard coordinates.
    The same compiled executable therefore serves every tile offset, including
    the padded tail, without a global reshard or a second padding convention.
    """
    from jax import shard_map

    size = int(local_size)
    if size <= 0:
        raise ValueError(f"shard_local_slice_pad local_size must be >0; got {size}")
    spec_t = tuple(spec)
    rank = len(spec_t)
    ax = int(axis) % rank
    spec_full = spec_t + (None,) * (rank - len(spec_t))
    if mesh_axis not in tuple(mesh.axis_names):
        raise ValueError(
            f"shard_local_slice_pad mesh has no axis {mesh_axis!r}: "
            f"{tuple(mesh.axis_names)!r}")
    if spec_full[ax] != mesh_axis:
        raise ValueError(
            "shard_local_slice_pad requires the sliced axis to be sharded "
            f"only by {mesh_axis!r}; got spec={spec}, axis={ax}")

    key = (mesh, spec_t, ax, mesh_axis, size)
    hit = _SHARD_LOCAL_SLICE_PAD.get(key)
    if hit is not None and hit[0] is mesh:
        return hit[1]

    sh = NamedSharding(mesh, spec)
    rep = NamedSharding(mesh, P())

    def _body(a, start):
        n_local = int(a.shape[ax])
        ids = jnp.asarray(start, dtype=jnp.int32) + jnp.arange(
            size, dtype=jnp.int32)
        safe = jnp.minimum(ids, jnp.int32(n_local - 1))
        out = jnp.take(a, safe, axis=ax)
        mask_shape = [1] * a.ndim
        mask_shape[ax] = size
        valid = (ids < jnp.int32(n_local)).reshape(mask_shape)
        return jnp.where(valid, out, jnp.zeros((), dtype=a.dtype))

    sm = shard_map(
        _body, mesh=mesh, in_specs=(spec, P()), out_specs=spec,
        check_vma=False)
    compiled = jax.jit(
        sm, in_shardings=(sh, rep), out_shardings=sh)

    def _slice(a, start):
        sharding = getattr(a, "sharding", None)
        actual = tuple(sharding.spec) if isinstance(sharding, NamedSharding) else ()
        actual += (None,) * (a.ndim - len(actual))
        expected = tuple(spec) + (None,) * (a.ndim - len(tuple(spec)))
        if not isinstance(sharding, NamedSharding) \
                or sharding.mesh is not mesh or actual != expected:
            raise ValueError(
                "shard_local_slice_pad requires its input already committed "
                f"to {spec} on the supplied Mesh; got {sharding!r}")
        return compiled(a, start)

    _slice.lower = compiled.lower
    _SHARD_LOCAL_SLICE_PAD[key] = (mesh, _slice)
    return _slice


def shard_local_update(mesh: Mesh, *, spec: P) -> Callable:
    """Factory for donated, device-local tile insertion into a sharded face.

    ``dst`` and ``tile`` share ``spec``.  ``starts`` contains one LOCAL-shard
    offset per array axis.  Out-of-range tail indices are dropped, so a
    zero-padded final tile can update a logical-sized destination without
    backward clamping.  The body is inside ``shard_map`` and donates ``dst``;
    it cannot communicate or allocate a second global face.
    """
    from jax import shard_map

    key = (mesh, tuple(spec))
    hit = _SHARD_LOCAL_UPDATE.get(key)
    if hit is not None and hit[0] is mesh:
        return hit[1]

    sh = NamedSharding(mesh, spec)
    rep = NamedSharding(mesh, P())

    def _body(dst, tile, starts):
        grids = jnp.ix_(*(
            jnp.asarray(starts[d], dtype=jnp.int32)
            + jnp.arange(tile.shape[d], dtype=jnp.int32)
            for d in range(dst.ndim)
        ))
        return dst.at[grids].set(tile, mode="drop")

    sm = shard_map(
        _body, mesh=mesh, in_specs=(spec, spec, P()), out_specs=spec,
        check_vma=False)
    compiled = jax.jit(
        sm, in_shardings=(sh, sh, rep), out_shardings=sh,
        donate_argnums=(0,))

    def _update(dst, tile, starts):
        for name, value in (("dst", dst), ("tile", tile)):
            sharding = getattr(value, "sharding", None)
            actual = (tuple(sharding.spec)
                      if isinstance(sharding, NamedSharding) else ())
            actual += (None,) * (value.ndim - len(actual))
            expected = tuple(spec) + (None,) * (value.ndim - len(tuple(spec)))
            if not isinstance(sharding, NamedSharding) \
                    or sharding.mesh is not mesh or actual != expected:
                raise ValueError(
                    f"shard_local_update {name} must already be committed "
                    f"to {spec} on the supplied Mesh; got {sharding!r}")
        if dst.ndim != tile.ndim or tuple(starts.shape) != (dst.ndim,):
            raise ValueError(
                "shard_local_update requires dst/tile of equal rank and "
                f"starts.shape=({dst.ndim},); got {dst.shape}, {tile.shape}, "
                f"{tuple(starts.shape)}")
        return compiled(dst, tile, starts)

    _update.lower = compiled.lower
    _SHARD_LOCAL_UPDATE[key] = (mesh, _update)
    return _update


def face_to_batch_reshard_supported(mesh: Mesh, shape, *,
                                    axes: tuple[str, str] = ("x", "y")) -> bool:
    """True when :func:`face_to_batch_reshard` can serve ``shape`` on ``mesh``.

    Pure arithmetic — no JAX call, no collective — so a caller can branch
    on it identically on every rank before building anything.  Callers use
    it to keep their historical (degraded) path alive for a shape this
    primitive must refuse, instead of turning a working-but-slow run into
    a crash.
    """
    ax_x, ax_y = axes
    names = tuple(mesh.axis_names)
    if ax_x not in names or ax_y not in names or names[-1] != ax_y:
        return False
    if len(shape) != 3:
        return False
    b, m, n = (int(s) for s in shape)
    from runtime.padding import padded_axis
    return (
        padded_axis(
            b, mesh, name="face batch carrier",
            spec=P(('x', 'y'), None, None), axis=0).carrier == b
        and padded_axis(
            m, mesh, name="face row carrier",
            spec=P(None, 'x', None), axis=1).carrier == m
        and padded_axis(
            n, mesh, name="face column carrier",
            spec=P(None, None, 'y'), axis=2).carrier == n)


def _staged_mesh_axes(mesh: Mesh, axes, who: str):
    """(ax_x, ax_y, p_x, p_y) after the minor-axis rule both staged movers share."""
    ax_x, ax_y = axes
    names = tuple(mesh.axis_names)
    if ax_x not in names or ax_y not in names:
        raise ValueError(
            f"{who}: mesh axes {names} do not contain axes={axes!r}")
    if names[-1] != ax_y:
        raise ValueError(
            f"{who}: the mesh's minor axis is {names[-1]!r} "
            f"but the batch axis is numbered {ax_x!r}-major by "
            f"P(({ax_x!r}, {ax_y!r}), ...), so the exchange over the batch's "
            f"minor blocks must run over {ax_y!r}.  On the standard "
            f"process-ordered device layout only the LAST mesh axis has "
            f"consecutive-rank (node-local) replica groups; on an inverted mesh "
            f"the block numbering the caller asked for and the groups these "
            f"collectives use stop agreeing.  Build the mesh with {ax_y!r} "
            f"minor, or pass axes=(major, minor) matching your mesh.")
    return ax_x, ax_y, int(mesh.shape[ax_x]), int(mesh.shape[ax_y])


def _staged_mover(mesh: Mesh, body, in_spec, out_spec, lead: int, p_x: int,
                  p_y: int, who: str) -> Callable:
    """jit(shard_map(body)) plus the carrier check of a (lead..., B, M, N) operand."""
    from jax import shard_map
    from runtime.padding import mesh_divisor
    ndev = mesh_divisor(mesh)
    # jit: an eager call (the tangential constructor's) compiles once per
    # shape instead of dispatching the body op by op on every call; under a
    # caller's jit it inlines as before.
    sm = jax.jit(shard_map(body, mesh=mesh, in_specs=(in_spec,),
                           out_specs=out_spec, check_vma=False))

    def _reshard(a):
        shape = tuple(int(s) for s in a.shape)
        if len(shape) != 3 + lead:
            raise ValueError(
                f"{who} expects a rank-{3 + lead} (lead x {lead}, B, M, N) "
                f"array, got shape {shape}")
        b, m, n = shape[lead:]
        from runtime.padding import authenticate_padded_axis
        authenticate_padded_axis(b, b, ndev, name=f"{who} batch carrier")
        authenticate_padded_axis(m, m, p_x, name=f"{who} row carrier")
        authenticate_padded_axis(n, n, p_y, name=f"{who} column carrier")
        return sm(a)

    # Same policy, same reason, as contract_bands_block_reshard's factory:
    # create this mesh's cliques on the MAIN thread now so the all_to_alls
    # inside the returned kernel hit XLA's clique cache rather than its
    # MPI_Is_thread_main guard.  No-op off impl=mpi / already-warm mesh.
    warm_mesh_cliques(mesh)
    return _reshard


@lru_cache(maxsize=None)
def face_to_batch_reshard(mesh: Mesh, *,
                          axes: tuple[str, str] = ("x", "y"),
                          lead: int = 0) -> Callable:
    """Factory: a ``shard_map``'d ``(B, M, N)`` face→batch reshard.

    Memoized per (mesh, axes, lead): the returned kernel keeps its
    per-shape programs, so a caller that asks again every SC map (the
    tangential constructor) reuses them instead of recompiling.

    Parameters
    ----------
    mesh
        2-D device mesh.  ``axes[1]`` MUST be the mesh's minor axis.
    axes
        ``(major, minor)`` mesh axis names.  ``axes[0]`` carries the M
        (row) face and cuts B first; ``axes[1]`` carries the N (column)
        face and cuts B second.
    lead
        Unsharded axes before B (a TD trial axis): the operand is
        ``(lead..., B, M, N)`` and they ride along untouched.

    Returns
    -------
    ``reshard(a)`` — takes ``(lead..., B, M, N)`` laid out
    ``P(lead..., None, ax_x, ax_y)`` and returns the same values laid out
    ``P(lead..., (ax_x, ax_y), None, None)``.  Values are UNCHANGED: the
    body issues two ``lax.all_to_all``s and no arithmetic whatsoever, so
    this is the bit-exact parity class (staged-reshard doctrine §4.1(a)).
    :func:`batch_to_face_reshard` is its inverse.

    The factory must be invoked synchronously on every rank — it warms
    this mesh's MPI cliques (``common.collectives.warm_mesh_cliques``,
    a no-op off ``impl=mpi`` and on an already-warm mesh), for the same
    reason ``contract_bands_block_reshard`` does: ``all_to_all`` acquires
    a per-mesh-axis communicator, and under ``impl=mpi`` a clique first
    created from an intra-op pool worker dies on jaxlib's
    ``MPI_Is_thread_main`` guard.
    """
    who = "face_to_batch_reshard"
    ax_x, ax_y, p_x, p_y = _staged_mesh_axes(mesh, axes, who)
    b_ax = int(lead)

    def _body_split_b_first(a):
        # a: (lead..., B, M/p_x, N/p_y) — this rank's face tile of the WHOLE batch.
        #
        # Stage 1, over ax_x: hand out B in p_x pieces, collect the M axis.
        # lax.all_to_all(x, axis, split_axis, concat_axis, tiled=True) gives
        # the rank at index r along ``axis`` every peer's split-chunk r,
        # laid down along ``concat_axis`` in peer order — so afterwards rank
        # (x, y) holds B-chunk x, all of M, and its own N tile.
        if p_x > 1:
            a = jax.lax.all_to_all(a, ax_x, split_axis=b_ax, concat_axis=b_ax + 1,
                                   tiled=True)                # (B/px, M, N/py)
        # Stage 2, over ax_y: cut that B-chunk again in p_y pieces and
        # collect N.  Rank (x, y) ends holding B-block x·py + y whole —
        # which is what P((ax_x, ax_y), None, None) means.
        if p_y > 1:
            a = jax.lax.all_to_all(a, ax_y, split_axis=b_ax, concat_axis=b_ax + 2,
                                   tiled=True)             # (B/(px·py), M, N)
        return a

    head = (None,) * b_ax
    return _staged_mover(mesh, _body_split_b_first, P(*head, None, ax_x, ax_y),
                         P(*head, (ax_x, ax_y), None, None), b_ax, p_x, p_y, who)


@lru_cache(maxsize=None)
def batch_to_face_reshard(mesh: Mesh, *,
                          axes: tuple[str, str] = ("x", "y"),
                          lead: int = 0) -> Callable:
    """Factory: the inverse of :func:`face_to_batch_reshard`, batch→face.

    ``reshard(a)`` takes ``(lead..., B, M, N)`` laid out
    ``P(lead..., (ax_x, ax_y), None, None)`` (rank (x, y) holds B-block
    x·py + y whole) and returns it laid out ``P(lead..., None, ax_x,
    ax_y)`` (every rank all of B, its own (M, N) tile), by the two
    exchanges of the forward move in reverse order::

        stage 1   over ax_y: split N, concat B   ->  (B/px, M, N/py)
        stage 2   over ax_x: split M, concat B   ->  (B,    M/px, N/py)

    Stage 1 gathers, for fixed x, the B-blocks x·py + y' in y' order (the
    contiguous B-chunk x); stage 2 joins the chunks in x order, so B comes
    back in its global order.  Every intermediate holds exactly one shard
    (no replication); values are moved, never recomputed (bit-exact).
    The GSPMD alternative, a sharding constraint from the batch to the
    face layout, replicates the whole array on every device ("Involuntary
    full rematerialization", tile multisets {px·py, 1, 1} vs {1, px, py}).
    Memoized per (mesh, axes, lead); same warm-up contract as the forward.
    """
    who = "batch_to_face_reshard"
    ax_x, ax_y, p_x, p_y = _staged_mesh_axes(mesh, axes, who)
    b_ax = int(lead)

    def _body_concat_b(a):
        # a: (lead..., B/(px·py), M, N) — this rank's whole B-block.
        if p_y > 1:
            a = jax.lax.all_to_all(a, ax_y, split_axis=b_ax + 2, concat_axis=b_ax,
                                   tiled=True)             # (B/px, M, N/py)
        if p_x > 1:
            a = jax.lax.all_to_all(a, ax_x, split_axis=b_ax + 1, concat_axis=b_ax,
                                   tiled=True)             # (B, M/px, N/py)
        return a

    head = (None,) * b_ax
    return _staged_mover(mesh, _body_concat_b, P(*head, (ax_x, ax_y), None, None),
                         P(*head, None, ax_x, ax_y), b_ax, p_x, p_y, who)


def permute_sharded_axis(arr, axis, source_map, mesh, spec, *, pad_to=None,
                         crop_to=None):
    """Permute a global axis without replication; maps are [k] or [b,k].

    ``pad_to``/``crop_to`` are LOCAL extents before/after permutation.
    """
    return _reindex_sharded_axis((arr,), axis, source_map, mesh, spec,
                                pad_to=pad_to, crop_to=crop_to)


def concatenate_sharded_axis(arrays, axis, mesh, spec):
    """Join unequal blocks while keeping every matrix split over all ranks."""
    return _reindex_sharded_axis(tuple(arrays), axis, None, mesh, spec)


def _permute_axis_local(x, axis, indices, axis_name, n_shards, *,
                        pad_to=None, crop_to=None):
    """The vector-index two-all-to-all arm on an already manual shard."""
    ndim = x.ndim
    split = max((i for i in range(ndim) if i != axis),
                key=lambda i: x.shape[i])
    n_split = int(x.shape[split])
    n_split_pad = -(-n_split // n_shards) * n_shards
    widths = [(0, 0)] * ndim
    if pad_to is not None:
        widths[axis] = (0, int(pad_to) - int(x.shape[axis]))
    widths[split] = (0, n_split_pad - n_split)
    x = jnp.pad(x, widths)
    from jax.experimental.layout import Layout, with_layout_constraint
    x = with_layout_constraint(x, Layout(major_to_minor=tuple(range(ndim))))
    x = jax.lax.all_to_all(x, axis_name, split_axis=split,
                          concat_axis=axis, tiled=True)
    x = jnp.take(x, indices, axis=axis)
    x = with_layout_constraint(x, Layout(major_to_minor=tuple(range(ndim))))
    x = jax.lax.all_to_all(x, axis_name, split_axis=axis,
                          concat_axis=split, tiled=True)
    if n_split_pad != n_split:
        x = jax.lax.slice_in_dim(x, 0, n_split, axis=split)
    if crop_to is not None:
        x = jax.lax.slice_in_dim(x, 0, int(crop_to), axis=axis)
    return x


def permute_sharded_operator(arr, conversions, mesh, spec, *,
                             q_tile_bytes=256 << 20):
    """Two centroid conversions with only bounded replicated-q scratch.

    Each conversion is (axis, source_map, local_pad, local_crop).
    All collectives and the loop remain in one manual-axis region.
    """
    from jax import shard_map
    from jax.experimental.layout import Layout, with_layout_constraint
    local = tuple(int(n) // int(spec_divisor(mesh, spec, i))
                  for i, n in enumerate(arr.shape))
    rows = min(local[0], max(1, int(q_tile_bytes) //
               (int(arr.dtype.itemsize) * int(np.prod(local[1:])))))
    recipes = []
    for axis, source, pad, crop in conversions:
        names = spec[axis]
        names = (names,) if isinstance(names, str) else tuple(names)
        count = int(np.prod([mesh.shape[n] for n in names]))
        recipes.append((axis, jnp.asarray(source, jnp.int32),
                        names[0] if len(names) == 1 else names,
                        count, pad, crop))
    def body(x):
        # Prevent layout assignment from hoisting an all-to-all's preferred
        # split-axis-major layout onto the complete resident loop operand.
        x = with_layout_constraint(x, Layout(major_to_minor=tuple(range(x.ndim))))
        def convert(tile):
            for axis, source, name, count, pad, crop in recipes:
                tile = _permute_axis_local(tile, axis, source, name, count,
                                           pad_to=pad, crop_to=crop)
            return tile
        if rows == local[0]:
            return convert(x)
        shape = list(x.shape)
        for axis, _, _, _, _, crop in recipes:
            shape[axis] = crop
        def chunk(out, i):
            start = jax.lax.optimization_barrier(jnp.minimum(i*rows,local[0]-rows))
            tile = jax.lax.optimization_barrier(jax.lax.dynamic_slice_in_dim(
                x,start,rows,axis=0))
            value = convert(tile)
            return jax.lax.dynamic_update_slice(out,value,
                (start,) + (jnp.int32(0),)*(x.ndim-1)),None
        out,_ = jax.lax.scan(chunk,jnp.zeros(tuple(shape),x.dtype),
            jnp.arange((local[0]+rows-1)//rows,dtype=jnp.int32),unroll=1)
        return out
    return shard_map(body,mesh=mesh,in_specs=spec,out_specs=spec,
                     check_vma=False)(arr)


def _reindex_sharded_axis(arrays, axis, source_map, mesh, spec, *,
                          pad_to=None, crop_to=None):
    """Exchange to all-P slabs, join/select locally, and restore the face.

    This is the centroid permutation's two-all-to-all algorithm. Joining
    blocks in its temporary slab layout also avoids GSPMD's one-axis
    gathers when unequal face blocks are concatenated. The blocks' local
    tiles are joined before the first exchange, so a call makes two
    ``all_to_all``s whatever its block count.
    """
    from jax import shard_map
    arrays = tuple(jnp.asarray(a) for a in arrays)
    arr = arrays[0]
    ndim = int(arr.ndim)
    axis = int(axis) % ndim
    source = jnp.asarray(() if source_map is None else source_map, dtype=jnp.int32)
    per_parent = source.ndim == 2
    if source.ndim not in (1, 2) or (per_parent and (ndim != 3 or axis not in (1, 2))):
        raise ValueError("sharded permutation needs a vector or per-parent matrix indices")
    if any(a.ndim != ndim or any(a.shape[i] != arr.shape[i]
           for i in range(ndim) if i != axis) for a in arrays):
        raise ValueError("sharded join requires matching non-joined dimensions")

    def reindex(x, indices, order=None):
        """Select ``indices`` of the joined axis; ``order`` (static) first maps joined
        positions to where the exchange put them."""
        if source_map is None:
            return x if order is None else jnp.take(x, order, axis=axis, unique_indices=True)
        if order is not None:
            indices = jnp.asarray(order)[indices]
        if not per_parent:
            return jnp.take(x, indices, axis=axis)
        indices = indices[:, None, :] if axis == 2 else indices[:, :, None]
        return jnp.take_along_axis(x, indices, axis=axis)

    def _pad(x, ax, target):
        widths = [(0, 0)] * ndim
        widths[ax] = (0, int(target) - int(x.shape[ax]))
        return jnp.pad(x, widths)

    names = spec[axis] if axis < len(spec) else None
    if names is None:
        xs = tuple(_pad(a, axis, pad_to) for a in arrays) if pad_to is not None else arrays
        x = reindex(xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=axis), source)
        return x if crop_to is None else jax.lax.slice_in_dim(
            x, 0, int(crop_to), axis=axis)
    names = (names,) if isinstance(names, str) else tuple(names)
    n_shards = int(np.prod([int(mesh.shape[n]) for n in names]))
    axis_name = names[0] if len(names) == 1 else names
    local = [int(arr.shape[i]) // int(spec_divisor(mesh, spec, i))
             for i in range(ndim)]
    if ndim < 2:
        raise ValueError("sharded conversion needs a second axis")
    split = (3 - axis) if per_parent else max(
        (i for i in range(ndim) if i != axis), key=lambda i: local[i])

    def body(xs, indices):
        if len(xs) == 1 and source_map is not None and not per_parent:
            return _permute_axis_local(xs[0], axis, indices, axis_name,
                n_shards, pad_to=pad_to, crop_to=crop_to)
        n_split = int(xs[0].shape[split])
        n_split_pad = -(-n_split // n_shards) * n_shards
        if pad_to is not None:
            xs = tuple(_pad(x, axis, pad_to) for x in xs)
        # One exchange for every block: XLA lowers each all_to_all as n_shards
        # per-peer slices, so one exchange per block would grow the program by
        # blocks x n_shards.  The local tiles are joined first (one buffer, the
        # joined tile's size); peer s then delivers its columns of block 0,
        # block 1, ... in turn, and `order` reads the joined axis block-major.
        x = xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=axis)
        if n_split_pad != n_split:
            x = _pad(x, split, n_split_pad)
        x = jax.lax.all_to_all(x, axis_name, split_axis=split,
                               concat_axis=axis, tiled=True)
        x = reindex(x, indices, _block_major_order(
            [int(a.shape[axis]) for a in xs], n_shards))
        x = jax.lax.all_to_all(x, axis_name, split_axis=axis,
                               concat_axis=split, tiled=True)
        if n_split_pad != n_split:
            x = jax.lax.slice_in_dim(x, 0, n_split, axis=split)
        if crop_to is not None:
            x = jax.lax.slice_in_dim(x, 0, int(crop_to), axis=axis)
        return x

    return shard_map(body, mesh=mesh, in_specs=((spec,) * len(arrays), P()),
                     out_specs=spec, check_vma=False)(arrays, source)


def _block_major_order(widths, n_shards):
    """Joined-axis positions after one exchange of side-by-side local tiles, or None.

    Each of the ``n_shards`` peers holds ``widths[b]`` local columns of block
    ``b``, joined block after block; the exchange stacks the peers' joined
    tiles. Block ``b``'s global column ``s*widths[b] + t`` therefore sits at
    ``s*sum(widths) + sum(widths[:b]) + t``. One block needs no reordering.
    """
    if len(widths) == 1:
        return None
    total = sum(widths)
    starts = np.cumsum([0] + list(widths[:-1]))
    return np.concatenate([s * total + start + np.arange(w, dtype=np.int32)
                           for start, w in zip(starts, widths)
                           for s in range(n_shards)]).astype(np.int32)
