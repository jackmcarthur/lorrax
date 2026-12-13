"""A node rule evaluated sub-tile by sub-tile: the one loop of the direct χ₀ stream.

The stream integrates ``A[o, q, μ, ν] += Σ_n Σ_s w[s, o, n] P_n^s(q)[μ, ν]``:
``P_n`` is one rule node's correlation (two parent operands met by a
kconv call, its q rows kept), ``s`` its forward and reverse
orientation, ``o`` the outputs (value and slope of every sample).  The
loop is inverted against the tile: for each row pass of the rank's
``(μ_X, ν_Y)`` tile, every node is evaluated on that pass only, and its
rows go straight into the carry.  So

- the operands are built from band-complete factor rows (the ``axis``
  carrier: ψ rows for this rank's μ block and ν block), with one local GEMM
  per node and no exchange inside the node loop;
- an operand and a correlation exist only as one pass's sub-tile;
- a pass is a union of whole centroid orbits on every X shard
  (:func:`orbit_cuts`), so the kconv call's typed unfold reads only the pass's
  own rows;
- the node-to-output weights act in chunks of nodes through the in-place
  block accumulator (``gw.contour_accumulator.contour_block_accumulate_local``): one
  read-modify-write per node (its sets together) of the live outputs only (the
  prefix before the last nonzero weight row) and of the chunk's live nodes only;
  its terms add in order, so a chunk gives the bytes of one accumulate per node;
- a node may return several planes, each landing in its own block of the
  carry (:class:`Block`): the four-current stream's channel planes of one
  family pair go to their blocks of the packed photon layout.

Sizes come from :data:`runtime.tiles.TILE_BYTES` and the shapes alone
(:func:`plan_windows`, :func:`plan_passes`); the budget never enters, so no
result depends on it.  The χ₀ operands and kconv calls are ``gw.w_isdf``'s (the
response owner), for the charge stream and for the four-current stream
(Dirac-half quadrant Greens and the mode-11 vertex kconv call per family pair):
nodes in chunks into a carry (:func:`stream_passes`).  The Σ G⋆W convolution
(``gw.ppm_tau_kernel``, the Σ owner) runs the same passes inside each τ
node: G(τ) on the pass's ψ rows, W(τ) on the pass's rows of its q parents
through the mode-9 load and mode 7, and the band projection, which is
linear in the rows, summed over the passes.  Those passes are equal
orbit-aligned windows (:func:`plan_windows`) run as one ``lax.scan``
(:func:`scan_passes`): each pass slices its window by a traced offset
(:func:`window_rows`), and its tables are cut from the placed ones on the
device (:func:`window_load`), so the program does not grow with the pass count.  The static Σ (exchange G(0⁻)⋆V, static SX and COH)
is the same node at τ = 0 with the static interaction in place of W(τ).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


# The bank's programs, layout metadata and compiled futures share the placed
# response tables' lifetime. The table owner in w_isdf retires their entries;
# this lightweight loop owner lets both callers share the dictionaries without
# making response_bank import the numerical kernels before its first factory.
_STREAM_KERNELS: dict = {}
_STREAM_PROGRAMS: dict = {}
_COMPILED: dict = {}


def orbit_cuts(lsrc, side, ns):
    """The local centroid rows a row pass may start at: no row on one side reads the other.

    ``lsrc`` ``(nk, side * rows * ns)`` are a plan's X-shard-local merged sources
    (``symmetry_maps.unfold_load_tables``).  A cut ``b`` is admissible when, on
    every k and every X shard, rows below ``b`` read only rows below ``b`` and
    rows at or above it only rows at or above it: a union of whole centroid
    orbits.  Returns the sorted admissible cuts in ``(0, rows)``.
    """
    src = np.asarray(lsrc).reshape(np.asarray(lsrc).shape[0], int(side), -1, int(ns))
    rows = src.shape[2]
    row = np.where(src >= 0, src // int(ns), -1)
    hi = row.max(axis=(0, 1, 3))                                  # per local row
    lo = np.where(row >= 0, row, rows).min(axis=(0, 1, 3))
    below = np.maximum.accumulate(hi)                             # max source of rows < b+1
    above = np.minimum.accumulate(lo[::-1])[::-1]                 # min source of rows >= b
    return tuple(int(b) for b in range(1, rows) if below[b - 1] < b and above[b] >= b)


@dataclass(frozen=True)
class Block:
    """Where one plane of a node's pass rows lands in each rank's carry tile.

    ``m0``/``n0`` are the plane's local row and column offsets (a pass adds
    its ``x0`` to ``m0``).  ``extents`` ``(la, wa, lb, wb)`` are the block's
    logical row/column extents and per-shard widths, so its pad rows and
    columns are not touched; ``None``: every row of the pass and every column
    of the carry tile is live.
    """
    m0: int = 0
    n0: int = 0
    extents: tuple | None = None


@dataclass(frozen=True)
class PassPlan:
    """Row passes ``((x0, xr), ...)`` of every X shard's local rows, nodes per accumulate,
    the window rows, the windows and the carry blocks of a node's planes.

    Every pass is one window of ``rows`` rows (:func:`plan_windows`):
    ``windows`` ``((s, lo, hi), ...)``, ``passes`` their live spans, so one
    program serves every pass (:func:`stream_passes`).
    """
    passes: tuple
    chunk: int
    rows: int
    windows: tuple
    blocks: tuple = (Block(),)


def plan_passes(tables, mesh, *, ns, row_bytes, chunk_bytes, n_nodes, blocks=(Block(),)):
    """Row-pass windows and the node chunk from :data:`runtime.tiles.TILE_BYTES` and shapes.

    ``chunk_bytes`` are one node's kept rows on the whole local tile, so a
    chunk of nodes fits one tile; ``row_bytes(chunk)`` is one local row's
    live set at that chunk (the two operands, the kconv call's R-space output and
    its transform, the chunk's kept rows), so a window fits one tile.  The
    passes are equal orbit-aligned windows (:func:`plan_windows`); a rank
    whose rows are one orbit keeps one pass.  ``blocks`` (:class:`Block`)
    place a node's planes in the carry.
    """
    from runtime.tiles import tile_units
    side = int(mesh.shape["x"])
    local_rows = int(np.asarray(tables.lsrc).shape[1]) // (side * int(ns))
    chunk = tile_units(chunk_bytes, n_nodes)
    cuts = lambda: orbit_cuts(tables.lsrc, side, ns)
    R, win = plan_windows(local_rows, row_bytes(chunk), cuts)
    return PassPlan(passes=tuple((s + lo, hi - lo) for s, lo, hi in win), chunk=int(chunk),
                    rows=int(R), windows=win, blocks=tuple(blocks))


def plan_windows(local_rows, row_bytes, cuts, *, tile_bytes=None):
    """Equal orbit-aligned windows of a scanned pass loop: ``(R, windows)``.

    ``g`` is the orbit block, the most common spacing of the admissible cuts
    (``cuts()``, :func:`orbit_cuts`; called only when one tile does not hold
    every row), and ``g·max(1, round(tile_rows / g))`` the orbit-aligned size
    nearest the tile (``tile_bytes`` or :data:`runtime.tiles.TILE_BYTES` over
    ``row_bytes``).
    Spans of at most that size ending on cuts (a longer one where no cut
    allows less) fix the pass count; the window ``R`` is then the shortest
    longest span that keeps it, so every window is as full as the cuts allow
    (a stored segment carries ``R`` rows, its dead rows ``passes·R − L``).
    Pass ``p`` reads the window ``[s, s + R)`` of every X
    shard's local rows, ``s = min(x0, local_rows - R)``, and its live rows are
    ``[lo, hi)`` of the window: ``windows`` is ``((s, lo, hi), ...)``.  One
    window holding every row: ``(local_rows, ((0, 0, local_rows),))``.
    """
    from runtime.tiles import tile_units
    L = int(local_rows)
    if tile_bytes is None:
        rows = tile_units(row_bytes, L)
    else:
        fit = int(float(tile_bytes) // max(float(row_bytes), 1.0))
        rows = max(min(1, L), min(L, fit))
    whole = (L, ((0, 0, L),))
    if rows >= L:
        return whole
    ends = sorted(set(int(c) for c in cuts()) | {L})
    if len(ends) == 1:
        return whole
    g = int(np.bincount(np.diff([0, *ends])).argmax())

    def spans_within(target):
        spans, start = [], 0
        while start < L:
            fit = [c for c in ends if start < c <= start + target]
            end = max(fit) if fit else min(c for c in ends if c > start)
            spans.append((start, end - start))
            start = end
        return spans
    spans = spans_within(g * max(1, int(round(rows / g))))
    if len(spans) == 1:
        return whole
    # The shortest span bound that keeps the pass count (bisection: the count
    # only falls as the bound grows).
    lo, hi = -(-L // len(spans)), max(xr for _, xr in spans)
    while lo < hi:
        mid = (lo + hi) // 2
        trial = spans_within(mid)
        if len(trial) <= len(spans) and max(xr for _, xr in trial) <= mid:
            hi = mid
        else:
            lo = mid + 1
    spans = spans_within(hi)
    R = max(xr for _, xr in spans)
    return R, tuple((min(x0, L - R), x0 - min(x0, L - R), x0 - min(x0, L - R) + xr)
                    for x0, xr in spans)


def window_tables(tables, R, side, ns):
    """Host load tables of an ``R``-row window: the shapes a kernel factory reads.

    Every left source is -1 and the left phases are the first window's; the
    content each pass reads comes from the placed tables cut by
    :func:`window_load`.
    """
    lsrc = np.asarray(tables.lsrc)
    width = lsrc.shape[1] // int(side)
    cols = np.concatenate([s * width + np.arange(int(R) * int(ns)) for s in range(int(side))])
    return tables._replace(lsrc=np.full((lsrc.shape[0], cols.size), -1, np.int32),
                           mph=np.asarray(tables.mph)[:, cols])


def window_tables_2d(tables, R, S_nu, px, py, ns, nr=None):
    """Host load tables of an ``(R, S_nu)`` 2D sub-tile window: the shapes a kernel factory reads.

    Cuts both left (``lsrc``/``mph`` to ``(nk, px*R*ns)``) and right
    (``rsrc``/``nph`` to ``(nk, py*S_nu*nr)``) so k-convolution factories
    validate rectangular sub-tile Green and interaction shapes cleanly.
    The content each pass reads comes from the placed tables cut by
    :func:`window_load_2d`.
    """
    ns_i = int(ns)
    nr_i = ns_i if nr is None else int(nr)
    lsrc = np.asarray(tables.lsrc)
    rsrc = np.asarray(tables.rsrc)
    lwidth = lsrc.shape[1] // int(px)
    rwidth = rsrc.shape[1] // int(py)
    lcols = np.concatenate([s * lwidth + np.arange(int(R) * ns_i) for s in range(int(px))])
    rcols = np.concatenate([s * rwidth + np.arange(int(S_nu) * nr_i) for s in range(int(py))])
    return tables._replace(
        lsrc=np.full((lsrc.shape[0], lcols.size), -1, np.int32),
        mph=np.asarray(tables.mph)[:, lcols],
        rsrc=np.full((rsrc.shape[0], rcols.size), -1, np.int32),
        nph=np.asarray(tables.nph)[:, rcols],
    )


def window_load(load, mesh, s, lo, hi, R, ns=1):
    """Placed load tables (``symmetry_maps.DeviceLoadTables``) cut to every X shard's window ``[s, s + R)``.

    ``s``, ``lo`` and ``hi`` are traced.  The left sources move to the window
    and are -1 outside its live rows ``[lo, hi)`` (read as exact zeros; the
    k-convolution also takes ``live = [lo, hi)`` and skips those rows); a pass
    is a union of whole orbits, so no live source leaves the window.
    """
    width = int(R) * int(ns)

    def cut(lsrc, mph, s, lo, hi):
        rows = jax.lax.dynamic_slice_in_dim(lsrc, s * ns, width, axis=1)
        live = (jnp.arange(width) // ns >= lo) & (jnp.arange(width) // ns < hi)
        rows = jnp.where((rows >= 0) & live[None, :], rows - s * ns, -1).astype(lsrc.dtype)
        return rows, jax.lax.dynamic_slice_in_dim(mph, s * ns, width, axis=1)
    spec = P(None, "x")
    lsrc, mph = jax.shard_map(cut, mesh=mesh, in_specs=(spec, spec, P(), P(), P()),
                              out_specs=(spec, spec), check_vma=False)(load.lsrc, load.mph, s, lo, hi)
    return load._replace(lsrc=lsrc, mph=mph)


def window_load_2d(load, mesh, rs, rlo, rhi, R, cs, clo, chi, S_nu, ns=1, nr=None):
    """Placed load tables cut to every X shard's row window ``[rs, rs + R)``
    and every Y shard's column window ``[cs, cs + S_nu)``.

    ``rs, rlo, rhi, cs, clo, chi`` are traced. Left sources outside ``[rlo, rhi)``
    and right sources outside ``[clo, chi)`` are masked to ``-1`` (read as exact
    zeros across CUDA MathDx, ROCm kdft, and XLA unfold kernels); both windows
    are unions of whole centroid orbits so no live source leaves its window.
    """
    ns_i = int(ns)
    nr_i = ns_i if nr is None else int(nr)
    lwidth = int(R) * ns_i
    rwidth = int(S_nu) * nr_i

    def cut(lsrc, mph, rsrc, nph, rs_, rlo_, rhi_, cs_, clo_, chi_):
        rows = jax.lax.dynamic_slice_in_dim(lsrc, rs_ * ns_i, lwidth, axis=1)
        rlive = (jnp.arange(lwidth) // ns_i >= rlo_) & (jnp.arange(lwidth) // ns_i < rhi_)
        rows = jnp.where((rows >= 0) & rlive[None, :], rows - rs_ * ns_i, -1).astype(lsrc.dtype)
        mph_out = jax.lax.dynamic_slice_in_dim(mph, rs_ * ns_i, lwidth, axis=1)

        cols = jax.lax.dynamic_slice_in_dim(rsrc, cs_ * nr_i, rwidth, axis=1)
        clive = (jnp.arange(rwidth) // nr_i >= clo_) & (jnp.arange(rwidth) // nr_i < chi_)
        cols = jnp.where((cols >= 0) & clive[None, :], cols - cs_ * nr_i, -1).astype(rsrc.dtype)
        nph_out = jax.lax.dynamic_slice_in_dim(nph, cs_ * nr_i, rwidth, axis=1)
        return rows, mph_out, cols, nph_out

    lspec = P(None, "x")
    rspec = P(None, "y")
    lsrc, mph, rsrc, nph = jax.shard_map(
        cut, mesh=mesh,
        in_specs=(lspec, lspec, rspec, rspec, P(), P(), P(), P(), P(), P()),
        out_specs=(lspec, lspec, rspec, rspec),
        check_vma=False,
    )(load.lsrc, load.mph, load.rsrc, load.nph, rs, rlo, rhi, cs, clo, chi)
    return load._replace(lsrc=lsrc, mph=mph, rsrc=rsrc, nph=nph)


def window_rows(a, mesh, s, R, axis, spec=None, live=None):
    """Every X shard's local rows ``[s, s + R)`` of ``a`` on ``axis`` (its X-sharded axis), ``s`` traced.

    ``spec`` is ``a``'s placement (default: ``axis`` on X, the rest whole).
    ``live`` ``(lo, hi)``: rows of the window outside it are zeroed.
    """
    if spec is None:
        spec = [None] * a.ndim
        spec[axis] = "x"
        spec = P(*spec)

    def cut(t, s, lo, hi):
        # Pin the rank-local shard row-major INSIDE shard_map (never outside, where
        # bare Layout constraints drop sharding on JAX 0.9.1) so XLA slices R rows
        # directly instead of hoisting a full-operand transpose out of scan_passes.
        from jax.experimental.layout import Layout, with_layout_constraint
        t = with_layout_constraint(t, Layout(major_to_minor=tuple(range(t.ndim))))
        t = jax.lax.dynamic_slice_in_dim(t, s, int(R), axis=axis)
        if live is None:
            return t
        keep = (jnp.arange(int(R)) >= lo) & (jnp.arange(int(R)) < hi)
        shape = [1] * t.ndim
        shape[axis] = int(R)
        return jnp.where(keep.reshape(shape), t, jnp.zeros((), t.dtype))
    lo, hi = (jnp.int32(0), jnp.int32(R)) if live is None else live
    return jax.shard_map(cut, mesh=mesh, in_specs=(spec, P(), P(), P()), out_specs=spec,
                         check_vma=False)(a, s, lo, hi)


#: The placement of :func:`green_rows`: μ on X, every spin and band local.
GREEN_ROWS_SPEC = P(None, "x", None, None)


def green_rows(psi_mun, mesh):
    """A row-pass Green's band-complete ψ rows, μ-major ``(nk, μ, s, n)`` (placed once per call).

    A window of μ rows is then one contiguous block, sliced in place by a
    scanned pass (:func:`window_green_rows`).  Spin-major rows ``(nk, s, μ, n)``
    make XLA lay the scan's loop state out μ-major, a transpose of the whole
    operand per call (1.38 GB per rank at the Fe/Ni 20³ P64-local Σ tile).
    """
    return jax.lax.with_sharding_constraint(jnp.transpose(psi_mun, (0, 2, 1, 3)),
                                            NamedSharding(mesh, GREEN_ROWS_SPEC))


def window_green_rows(rows, mesh, s=None, R=None):
    """:func:`green_rows`' window ``[s, s + R)`` (every row when ``s`` is None) in the Green
    build's order ``(nk, s, μ, n)``: the transpose cancels against the build's
    centroid-major merge (``common.contract_bands.merge_spin_centroid``)."""
    if s is not None:
        rows = window_rows(rows, mesh, s, R, axis=1, spec=GREEN_ROWS_SPEC)
    return jnp.transpose(rows, (0, 2, 1, 3))


def _window_table(windows):
    """Keep the tiny pass schedule opaque before any counter-indexed read.

    XLA's GPU small-loop transform otherwise tries to evaluate the inner
    scalar barrier while specializing a constant schedule (JAX 0.12), which
    its HloEvaluator refuses. The outer barrier keeps that table a runtime
    value; the inner read barrier still protects the R82 read ordering.
    The table has only three int32 entries per row pass, never matrix data.
    """
    return jax.lax.optimization_barrier(jnp.asarray(np.asarray(windows, np.int32)))


def scan_passes(windows, step, carry):
    """``carry = step(s, lo, hi, carry)`` over every window (:func:`plan_windows`) in one ``lax.scan``.

    The windows' ``(s, lo, hi)`` rows are the scanned operand, so the program
    is one body whatever the pass count, and one window's temporaries are live
    at a time.
    """
    table = _window_table(windows)

    def body(c, w):
        # Read behind a barrier: a counter-indexed slice must not be
        # rematerialized after the counter's in-place increment (R82).
        s, lo, hi = jax.lax.optimization_barrier((w[0], w[1], w[2]))
        return step(s, lo, hi, c), None
    carry, _ = jax.lax.scan(body, carry, table, unroll=1)
    return carry


def band_complete(psi_mun, psi_nmu, mesh):
    """The ``axis`` carrier: ψ rows with every band for this rank's μ block and ν block.

    Face operands are gathered over their band axis once per dispatch, outside
    any node loop; axis operands pass through.
    """
    rows = jax.lax.with_sharding_constraint(psi_mun, NamedSharding(mesh, P(None, None, "x", None)))
    cols = jax.lax.with_sharding_constraint(psi_nmu, NamedSharding(mesh, P(None, None, None, "y")))
    return rows, cols


def projection_complete(psi_left, psi_right, mesh):
    """The band projection's ``axis`` operands (``common.contract_bands``'s axis projector).

    ``psi_left`` ``(nk, m, s, μ)`` with every band and μ on X, ``psi_right``
    ``(nk, s', ν, n)`` with every band and ν on Y: a pass projects its own μ
    rows with no exchange, and one band-block reduce-scatter ends the sum.
    """
    left = jax.lax.with_sharding_constraint(psi_left, NamedSharding(mesh, P(None, None, None, "x")))
    right = jax.lax.with_sharding_constraint(psi_right, NamedSharding(mesh, P(None, None, "y", None)))
    return left, right


@lru_cache(maxsize=None)
def green_operand_program(mesh, sum_layout, *, conj_on_load: bool | None = None):
    """Place the newly owned Green/projection operands once per dispatch.

    Input Green faces are ``(parent, spin, μ, band)`` and
    ``(parent, band, spin, ν)``. Axis outputs have every band local: left
    μ-major (:func:`green_rows`), right centroid-merged ``(parent, band, ν·s)``
    (unconjugated on CUDA/ROCm where ``lorrax_active_gemm_device(..., conj_b=True)``
    conjugates on load in registers; pre-conjugated on CPU). Local transpose
    and spin-centroid merge run on the ``1/p`` face shard BEFORE the band
    all-gather so GPU placement peak == retained size (1.00x, zero ``+psi_1``
    copy spike for all ``ns in {1, 2, 4}``). Face consumers borrow both
    canonical Green faces; they form the right contraction's conjugation/layout
    inside their own program, so its workspace is neither copied nor retained
    by placement. Optional projection faces use :func:`projection_complete` in
    either layout. The cache holds programs and geometry, never ψ values.
    """
    from common.contract_bands import merge_spin_centroid
    from .greens_function_kernel import uses_device_conj_b
    if sum_layout not in ("axis", "face"):
        raise ValueError(f"Green sum-band layout must be face or axis, got {sum_layout!r}")
    conj_flag = uses_device_conj_b(mesh) if conj_on_load is None else bool(conj_on_load)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])

    @jax.jit
    def place(left, right, *projection):
        if len(projection) not in (0, 2):
            raise ValueError("Green placement needs zero or two projection faces")
        tail = projection_complete(*projection, mesh) if projection else ()
        if sum_layout == "face":
            return tail
        # Transpose left (ns, mu) -> (mu, ns) and merge/(optional conj) right
        # (ns, nu) -> (nu*ns) on the 1/p local face slice BEFORE all-gathering
        # bands over 'y' / 'x'.
        if int(left.shape[3]) % py == 0:
            def _gather_left(x):
                return jax.lax.all_gather(jnp.transpose(x, (0, 2, 1, 3)), "y", axis=3, tiled=True)
            left_out = jax.shard_map(
                _gather_left, mesh=mesh,
                in_specs=P(None, None, "x", "y"), out_specs=GREEN_ROWS_SPEC,
                check_vma=False,
            )(left)
        else:
            left_out = green_rows(
                jax.lax.with_sharding_constraint(left, NamedSharding(mesh, P(None, None, "x", None))),
                mesh,
            )

        if int(right.shape[1]) % px == 0:
            def _gather_right(x):
                xr = x if (conj_flag or not jnp.issubdtype(x.dtype, jnp.complexfloating)) else jnp.conj(x)
                xm = jnp.swapaxes(xr, 2, 3).reshape(xr.shape[0], xr.shape[1], xr.shape[2] * xr.shape[3])
                return jax.lax.all_gather(xm, "x", axis=1, tiled=True)
            right_out = jax.shard_map(
                _gather_right, mesh=mesh,
                in_specs=P(None, "x", None, "y"), out_specs=P(None, None, "y"),
                check_vma=False,
            )(right)
        else:
            xr = right if (conj_flag or not jnp.issubdtype(right.dtype, jnp.complexfloating)) else jnp.conj(right)
            right_out = jax.lax.with_sharding_constraint(
                merge_spin_centroid(xr, 2, 3), NamedSharding(mesh, P(None, None, "y")),
            )
        return left_out, right_out, *tail
    return place


@lru_cache(maxsize=None)
def gather_col_slab_program(mesh, S_nu: int, ns: int, has_proj: bool = True,
                            conj_on_load: bool | None = None, *,
                            proj_nb: int | None = None,
                            proj_logical: int | None = None,
                            input_layout: str = "face",
                            proj_sharding_kind: str = "yn"):
    """Cached ``@jax.jit`` column-slab gather for 2D ``(μ_b, ν_c)`` sub-tile ``"axis"``.

    Slices ``[cs : cs + S_nu]`` locally along every Y shard's ``ν`` axis from
    ``psi_nmu`` ``(n_par, nb, ns, py*nu_loc)``, merges ``(ns, S_nu) -> (S_nu*ns)``
    (conjugating only when ``not conj_on_load``) on the ``1/px`` local shard
    BEFORE ``all_gather`` over ``'x'``.

    When ``has_proj=True``:
      - If ``proj_nb`` is provided: derives ``proj_right_c`` ``(n_par, ns, py*S_nu, proj_nb)``
        at ``P(None, None, 'y', None)`` directly from the gathered column slab
        (zero second ``'x'`` all-gather) and masks columns outside ``[clo, chi)`` to ``0.0``.
      - If ``proj_nb is None``: accepts an explicit ``psi_proj_yn`` as the second
        argument, slices ``[cs : cs + S_nu]``, gathers bands over ``'x'``, and
        masks columns outside ``[clo, chi)`` to ``0.0``.

    Fixed padded ``S_nu`` with traced ``(cs, clo, chi)`` yields compile count == 1
    across all column slabs ``c``.
    """
    from .greens_function_kernel import uses_device_conj_b
    S_nu_i = int(S_nu)
    ns_i = int(ns)
    has_proj_b = bool(has_proj)
    conj_flag = uses_device_conj_b(mesh) if conj_on_load is None else bool(conj_on_load)
    proj_nb_i = None if proj_nb is None else int(proj_nb)
    proj_log_i = proj_nb_i if proj_logical is None else int(proj_logical)
    if proj_nb_i is not None and proj_log_i is not None and (proj_log_i < 0 or proj_log_i > proj_nb_i):
        raise ValueError(
            f"gather_col_slab_program: require 0 <= proj_logical <= proj_nb, "
            f"got proj_logical={proj_log_i}, proj_nb={proj_nb_i}"
        )
    if input_layout not in ("face", "axis"):
        raise ValueError(f"gather_col_slab_program: input_layout must be 'face' or 'axis', got {input_layout!r}")
    if proj_sharding_kind not in ("yn", "face_mun", "axis"):
        raise ValueError(f"gather_col_slab_program: unknown proj_sharding_kind={proj_sharding_kind!r}")
    if proj_sharding_kind == "face_mun" and int(mesh.shape["x"]) != int(mesh.shape["y"]):
        raise ValueError(
            f"gather_col_slab_program: proj_sharding_kind='face_mun' requires a square mesh, "
            f"got {dict(mesh.shape)!r}"
        )

    def _gather_right_only(psi_nmu, cs):
        in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")

        def _local(x, c0):
            sl = jax.lax.dynamic_slice_in_dim(x, c0, S_nu_i, axis=3)
            if not conj_flag and jnp.issubdtype(sl.dtype, jnp.complexfloating):
                sl = jnp.conj(sl)
            xm = jnp.swapaxes(sl, 2, 3).reshape(sl.shape[0], sl.shape[1], S_nu_i * ns_i)
            if input_layout == "face":
                return jax.lax.all_gather(xm, "x", axis=1, tiled=True)
            return xm

        return jax.shard_map(
            _local, mesh=mesh, in_specs=(in_spec, P()), out_specs=P(None, None, "y"),
            check_vma=False,
        )(psi_nmu, cs)

    def _mask_proj_cols(proj_r, clo, chi):
        def _mask_local(p, lo_, hi_):
            live = (jnp.arange(S_nu_i, dtype=jnp.int32) >= lo_) & (jnp.arange(S_nu_i, dtype=jnp.int32) < hi_)
            return jnp.where(live[None, None, :, None], p, jnp.zeros((), p.dtype))

        return jax.shard_map(
            _mask_local, mesh=mesh,
            in_specs=(P(None, None, "y", None), P(), P()),
            out_specs=P(None, None, "y", None),
            check_vma=False,
        )(proj_r, clo, chi)

    if not has_proj_b:
        @jax.jit
        def _run_no_proj(psi_nmu, cs, clo=0, chi=S_nu_i):
            del clo, chi
            return _gather_right_only(psi_nmu, cs)
        return _run_no_proj

    if proj_nb_i is not None:
        @jax.jit
        def _run_derived_proj(psi_nmu, cs, clo, chi):
            in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")

            def _local(x, c0, lo_, hi_):
                sl = jax.lax.dynamic_slice_in_dim(x, c0, S_nu_i, axis=3)
                is_cplx = jnp.issubdtype(sl.dtype, jnp.complexfloating)
                sl_g = sl if (conj_flag or not is_cplx) else jnp.conj(sl)
                xm = jnp.swapaxes(sl_g, 2, 3).reshape(sl_g.shape[0], sl_g.shape[1], S_nu_i * ns_i)
                psi_r = jax.lax.all_gather(xm, "x", axis=1, tiled=True) if input_layout == "face" else xm
                nb_tot = int(psi_r.shape[1])
                take = min(nb_tot, proj_log_i)
                pr = psi_r[:, :take, :]
                if (not conj_flag) and is_cplx:
                    pr = jnp.conj(pr)
                if proj_nb_i > take:
                    pr = jnp.pad(pr, ((0, 0), (0, proj_nb_i - take), (0, 0)))
                pr = pr.reshape(pr.shape[0], proj_nb_i, S_nu_i, ns_i)
                pr = jnp.transpose(pr, (0, 3, 2, 1))
                live = (jnp.arange(S_nu_i, dtype=jnp.int32) >= lo_) & (jnp.arange(S_nu_i, dtype=jnp.int32) < hi_)
                pr = jnp.where(live[None, None, :, None], pr, jnp.zeros((), pr.dtype))
                return psi_r, pr

            return jax.shard_map(
                _local, mesh=mesh,
                in_specs=(in_spec, P(), P(), P()),
                out_specs=(P(None, None, "y"), P(None, None, "y", None)),
                check_vma=False,
            )(psi_nmu, cs, clo, chi)
        return _run_derived_proj

    @jax.jit
    def _run_explicit_proj(psi_nmu, psi_proj_yn, cs, clo, chi):
        psi_r = _gather_right_only(psi_nmu, cs)
        if proj_sharding_kind == "yn":
            def _proj_local(p, c0):
                sl = jax.lax.dynamic_slice_in_dim(p, c0, S_nu_i, axis=2)
                return jax.lax.all_gather(sl, "x", axis=3, tiled=True)
            proj_r = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, "y", "x"), P()),
                out_specs=P(None, None, "y", None),
                check_vma=False,
            )(psi_proj_yn, cs)
        elif proj_sharding_kind == "axis":
            def _proj_local(p, c0):
                return jax.lax.dynamic_slice_in_dim(p, c0, S_nu_i, axis=2)
            proj_r = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, "y", None), P()),
                out_specs=P(None, None, "y", None),
                check_vma=False,
            )(psi_proj_yn, cs)
        else:  # "face_mun": P(None, None, 'x', 'y') on square mesh
            def _proj_local(p, c0):
                return jax.lax.dynamic_slice_in_dim(p, c0, S_nu_i, axis=2)
            proj_sl = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, "x", "y"), P()),
                out_specs=P(None, None, "x", "y"),
                check_vma=False,
            )(psi_proj_yn, cs)
            proj_r = jax.lax.with_sharding_constraint(
                proj_sl, NamedSharding(mesh, P(None, None, "y", None)),
            )
        proj_r = _mask_proj_cols(proj_r, clo, chi)
        return psi_r, proj_r
    return _run_explicit_proj


@lru_cache(maxsize=None)
def gather_row_slab_program(mesh, S_mu: int, ns: int, has_proj: bool = True, *,
                            proj_nb: int | None = None,
                            proj_logical: int | None = None,
                            input_layout: str = "face",
                            proj_sharding_kind: str = "xr"):
    """Cached ``@jax.jit`` row-slab gather for 2D ``(μ_b, ν_c)`` sub-tile ``"axis"``.

    Slices ``[rs : rs + S_mu]`` locally along every X shard's ``μ`` axis from
    ``psi_mun`` ``(n_par, ns, px*mu_loc, nb)``, transposes ``(ns, S_mu) -> (S_mu, ns)``
    on the ``1/py`` local shard BEFORE ``all_gather`` over ``'y'``, returning
    ``psi_left_b`` ``(n_par, px*S_mu, ns, nb)`` at :data:`GREEN_ROWS_SPEC`.

    When ``has_proj=True``:
      - If ``proj_nb`` is provided: derives ``proj_left_b`` ``(n_par, proj_nb, ns, px*S_mu)``
        at ``P(None, None, None, 'x')`` directly from ``psi_left_b`` (zero second
        ``'y'`` all-gather).
      - If ``proj_nb is None``: accepts an explicit ``psi_proj_xr`` as the second
        argument, slices ``[rs : rs + S_mu]``, and gathers bands onto
        ``P(None, None, None, 'x')``.

    Fixed padded ``S_mu`` with traced ``rs`` yields compile count == 1 across
    all row slabs ``b``.
    """
    S_mu_i = int(S_mu)
    del ns
    has_proj_b = bool(has_proj)
    proj_nb_i = None if proj_nb is None else int(proj_nb)
    proj_log_i = proj_nb_i if proj_logical is None else int(proj_logical)
    if proj_nb_i is not None and proj_log_i is not None and (proj_log_i < 0 or proj_log_i > proj_nb_i):
        raise ValueError(
            f"gather_row_slab_program: require 0 <= proj_logical <= proj_nb, "
            f"got proj_logical={proj_log_i}, proj_nb={proj_nb_i}"
        )
    if input_layout not in ("face", "axis"):
        raise ValueError(f"gather_row_slab_program: input_layout must be 'face' or 'axis', got {input_layout!r}")
    if proj_sharding_kind not in ("xr", "face_nmu", "axis"):
        raise ValueError(f"gather_row_slab_program: unknown proj_sharding_kind={proj_sharding_kind!r}")
    if proj_sharding_kind == "face_nmu" and int(mesh.shape["x"]) != int(mesh.shape["y"]):
        raise ValueError(
            f"gather_row_slab_program: proj_sharding_kind='face_nmu' requires a square mesh, "
            f"got {dict(mesh.shape)!r}"
        )

    def _gather_left_only(psi_mun, rs):
        in_spec = P(None, None, "x", "y") if input_layout == "face" else P(None, None, "x", None)

        def _local(x, r0):
            sl = jax.lax.dynamic_slice_in_dim(x, r0, S_mu_i, axis=2)
            xt = jnp.transpose(sl, (0, 2, 1, 3))
            if input_layout == "face":
                return jax.lax.all_gather(xt, "y", axis=3, tiled=True)
            return xt

        return jax.shard_map(
            _local, mesh=mesh, in_specs=(in_spec, P()), out_specs=GREEN_ROWS_SPEC,
            check_vma=False,
        )(psi_mun, rs)

    if not has_proj_b:
        @jax.jit
        def _run_no_proj(psi_mun, rs):
            return _gather_left_only(psi_mun, rs)
        return _run_no_proj

    if proj_nb_i is not None:
        @jax.jit
        def _run_derived_proj(psi_mun, rs):
            in_spec = P(None, None, "x", "y") if input_layout == "face" else P(None, None, "x", None)

            def _local(x, r0):
                sl = jax.lax.dynamic_slice_in_dim(x, r0, S_mu_i, axis=2)
                xt = jnp.transpose(sl, (0, 2, 1, 3))
                psi_l = jax.lax.all_gather(xt, "y", axis=3, tiled=True) if input_layout == "face" else xt
                nb_tot = int(psi_l.shape[3])
                take = min(nb_tot, proj_log_i)
                pl = psi_l[:, :, :, :take]
                if proj_nb_i > take:
                    pl = jnp.pad(pl, ((0, 0), (0, 0), (0, 0), (0, proj_nb_i - take)))
                pl = jnp.transpose(pl, (0, 3, 2, 1))
                return psi_l, pl

            return jax.shard_map(
                _local, mesh=mesh, in_specs=(in_spec, P()),
                out_specs=(GREEN_ROWS_SPEC, P(None, None, None, "x")),
                check_vma=False,
            )(psi_mun, rs)
        return _run_derived_proj

    @jax.jit
    def _run_explicit_proj(psi_mun, psi_proj_xr, rs):
        psi_l = _gather_left_only(psi_mun, rs)
        if proj_sharding_kind == "xr":
            def _proj_local(p, r0):
                sl = jax.lax.dynamic_slice_in_dim(p, r0, S_mu_i, axis=3)
                return jax.lax.all_gather(sl, "y", axis=1, tiled=True)
            proj_l = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, "y", None, "x"), P()),
                out_specs=P(None, None, None, "x"),
                check_vma=False,
            )(psi_proj_xr, rs)
        elif proj_sharding_kind == "axis":
            def _proj_local(p, r0):
                return jax.lax.dynamic_slice_in_dim(p, r0, S_mu_i, axis=3)
            proj_l = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, None, "x"), P()),
                out_specs=P(None, None, None, "x"),
                check_vma=False,
            )(psi_proj_xr, rs)
        else:  # "face_nmu": P(None, 'x', None, 'y') on square mesh
            def _proj_local(p, r0):
                return jax.lax.dynamic_slice_in_dim(p, r0, S_mu_i, axis=3)
            proj_sl = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, "x", None, "y"), P()),
                out_specs=P(None, "x", None, "y"),
                check_vma=False,
            )(psi_proj_xr, rs)
            proj_l = jax.lax.with_sharding_constraint(
                proj_sl, NamedSharding(mesh, P(None, None, None, "x")),
            )
        return psi_l, proj_l
    return _run_explicit_proj


def _with_borrowed_green_faces(layout, operands, placed):
    """Complete the consumer bundle without dispatching/copying borrowed faces."""
    return (*operands[:2], *placed) if layout == "face" else placed


_GREEN_PLACEMENT_COMPILED: dict = {}
_GREEN_PLACEMENT_FUTURES: dict = {}


def _compiled_green_placement(mesh, layout, operands, *, ahead=False):
    """Compile and cache ``green_operand_program(mesh, layout)`` for ``operands``.

    With ``ahead=True``, lowers on the calling thread in deterministic rank order
    and launches XLA compilation on a helper thread (``compile_ahead``), returning
    the future so upstream setup overlaps compilation.
    """
    from common.jax_compile_cache import compile_ahead
    program = green_operand_program(mesh, layout)
    key = (program, jax.tree.structure(operands),
           tuple((tuple(a.shape), str(a.dtype), getattr(a, "format", a.sharding))
                 for a in jax.tree.leaves(operands)))
    compiled = _GREEN_PLACEMENT_COMPILED.get(key)
    if compiled is not None:
        return compiled
    future = _GREEN_PLACEMENT_FUTURES.get(key)
    if future is None:
        future = _GREEN_PLACEMENT_FUTURES[key] = compile_ahead(program, *operands)
    if ahead:
        return future
    compiled = _GREEN_PLACEMENT_COMPILED[key] = future.result()
    _GREEN_PLACEMENT_FUTURES.pop(key, None)
    return compiled


def prepare_green_operands(operands, mesh, build, *, label, compile_only=False,
                           receipt_stage=None, _force_layout=None):
    """Choose and admit a shared Green layout from placement and consumer AOT.

    ``operands`` are two canonical Green faces, optionally followed by two
    projection faces. ``build(layout, abstract)`` returns the consumer context,
    compiled consumer programs and their native scratch bytes. Only the chosen
    placement executes; ``compile_only`` compiles/admit-checks without making ψ
    banks. The context must contain programs/geometry, never operand values.
    ``receipt_stage`` names an already-open timing section: book the selected
    admitted price there before placement adds its retained outputs to the floor.
    """
    from common.gpu_utils import device_budget_bytes
    from common.log import get_logger
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes

    device_budget_bytes()
    # The programs do not key on room; no rounding is needed for this choice.
    # No device allocations occur between abstract compiles, and room() already
    # agrees the minimum across ranks.
    room = memory.room(bucketed=False)
    layouts = ("axis", "face") if _force_layout is None else (_force_layout,)
    candidates = []
    for layout in layouts:
        placement = _compiled_green_placement(mesh, layout, operands)
        place_new = -agreed_chunk(-compiled_new_bytes(placement))
        if layout == "axis" and place_new > room and _force_layout is None:
            continue
        out_formats = getattr(placement, "output_formats", None)
        placed_abstract = (
            jax.tree.map(
                lambda a, f: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=f),
                placement.out_info, out_formats)
            if out_formats is not None else
            jax.tree.map(
                lambda a: jax.ShapeDtypeStruct(
                    a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                placement.out_info))
        source_abstract = jax.tree.map(
            lambda a: jax.ShapeDtypeStruct(
                a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
            operands)
        abstract = _with_borrowed_green_faces(layout, source_abstract, placed_abstract)
        context, programs, native = build(layout, abstract)
        consumer_new = max(compiled_new_bytes(p, extra=native) for p in programs)
        stats = placement.memory_analysis()
        retained = max(0, int(stats.output_size_in_bytes) - int(stats.alias_size_in_bytes))
        needed = -agreed_chunk(-max(place_new, retained + consumer_new))
        price = memory.priced(0, f"{label} {layout} sum-band placement + compiled window",
                              spread=needed * mesh.size, ranks=mesh.size)
        candidates.append((layout, price, placement, context))
        if needed <= room:
            break
    chosen = memory.admit(f"{label} sum-band operands", [(c[0], c[1]) for c in candidates],
                          room)
    layout, price, placement, context = next(c for c in candidates if c[0] == chosen)
    if compile_only:
        return layout, None, context
    if receipt_stage is not None:
        from dataclasses import replace
        memory.book(replace(price, increment=True), stage=receipt_stage)
    get_logger(__name__).debug(f"{label} summed bands: {layout} layout")
    prepared = _with_borrowed_green_faces(layout, operands, placement(*operands))
    # Placement scratch must be gone before the consumer's scratch is needed.
    jax.block_until_ready(prepared)
    return layout, prepared, context


def segment_blocks(plan, p, cols):
    """Pass ``p`` of ``plan`` as one compact segment of the carry tile (the streamed bank).

    The pass's planes keep their order: each distinct block row offset gets a
    band of the pass's ``xr`` rows, each distinct column offset a band of its
    block's width (``cols``, the tile's local columns, for a whole-tile block).
    Returns ``(blocks, rows, width, rects)``: the planes' :class:`Block`
    placements in the ``[rows, width]`` local segment, and the rectangles
    ``(r0, c0, R0, C0, nr, nc)`` that put segment ``[r0:r0+nr, c0:c0+nc]`` back
    at ``[R0:R0+nr, C0:C0+nc]`` of the local tile.
    """
    x0, xr = plan.passes[p]
    # Every segment has one shape: the window's R rows, its live rows
    # [lo, hi) the ones that go back to the tile.
    R, lo = int(plan.rows), int(plan.windows[p][1])
    width = {b.n0: int(cols) if b.extents is None else int(b.extents[3]) for b in plan.blocks}
    row = {m: i * R for i, m in enumerate(sorted({b.m0 for b in plan.blocks}))}
    col, c = {}, 0
    for n0 in sorted(width):
        col[n0], c = c, c + width[n0]
    blocks = tuple(Block(m0=row[b.m0], n0=col[b.n0], extents=b.extents) for b in plan.blocks)
    rects = tuple((row[b.m0] + lo, col[b.n0], b.m0 + x0, b.n0, xr, width[b.n0])
                  for b in plan.blocks)
    return blocks, len(row) * R, c, rects


def stream_passes(carry, *, mesh, plan, weights, count, node_rows, prepare, only=None):
    """``carry[o, q, μ, ν] += Σ_n Σ_s weights[s, o, n] P_p(n)[s]`` over every pass ``p``.

    ``carry`` ``[n_out, q, μ, ν]`` at ``P(None, None, 'x', 'y')`` is updated in
    place; ``weights`` ``[n_sets, n_out, n_cap]`` (the direct stream's two
    orientations, or any fixed set of rows per node); ``count`` the live node
    prefix (traced).  Every pass runs through one body: ``prepare(window)``
    forms a window's operands once, outside the node loop (``window`` is
    ``(s, lo, hi)`` traced, or ``None`` for the one whole-tile window), and
    ``node_rows(operands, n)`` returns node ``n``'s ``[n_blocks, n_sets, q,
    px·R, ν_b]`` window rows at ``P(None, None, None, 'x', 'y')``, plane ``b``
    landing in ``plan.blocks[b]``.  Nodes run in chunks of ``plan.chunk``; a
    chunk's nodes past ``count`` are not evaluated and add exact zeros.

    ``only`` (a traced pass index): ``carry`` is that pass's segment
    (:func:`segment_blocks`) and the body runs once on its window; every
    element gets the same terms in the same order, so its bytes are the whole
    tile's (the streamed bank, ``file_io.slab_io.StreamedBank``).  Otherwise
    the carry is the whole tile: one window holding every row runs as is,
    more run as one ``lax.scan`` over the windows, each window's planes added
    at its traced row offset (the contour accumulate's runtime origin).  A
    window's rows outside its live rows carry exact zeros (their sources are
    -1; the k-convolution also skips them), so adding a whole window adds the
    pass.
    """
    from gw.contour_accumulator import contour_block_accumulate_local
    chunk, R = int(plan.chunk), int(plan.rows)
    n_sets, n_cap = int(weights.shape[0]), int(weights.shape[-1])
    n_chunks_cap = -(-n_cap // chunk)
    weights = jnp.pad(weights, ((0, 0), (0, 0), (0, n_chunks_cap * chunk - n_cap)))
    n_chunks = ((count + chunk - 1) // chunk).astype(jnp.int32)
    # The live output prefix: a bank group's padded member slots carry zero
    # weights on every node, so the accumulate touches only the outputs before
    # the last one with a weight (``contour_block_accumulate_local``'s ``outputs``).
    n_out = int(weights.shape[1])
    live_outputs = jnp.max(jnp.where(jnp.any(weights != 0, axis=(0, 2)),
                                     jnp.arange(1, n_out + 1, dtype=jnp.int32), 0)).astype(jnp.int32)
    spec_c = P(None, None, "x", "y")
    table = _window_table(plan.windows)

    def window_body(acc, window, segment):
        blocks = segment_blocks(plan, 0, 0)[0] if segment else plan.blocks
        ops = prepare(window)
        s = 0 if window is None or segment else window[0]
        shape = jax.eval_shape(lambda n: node_rows(ops, n), jnp.zeros((), jnp.int32))

        def skipped():
            return jax.lax.with_sharding_constraint(jnp.zeros(shape.shape, shape.dtype),
                                                    NamedSharding(mesh, P(None, None, None, "x", "y")))

        def block_add(acc, rows, projection, block, live_terms):
            def local(a, r, w, t, o):
                if block.extents is None:
                    valid = jnp.asarray([R, a.shape[3]], jnp.int32)
                else:
                    la, wa, lb, wb = block.extents
                    row0 = 0 if window is None else window[0]
                    valid = jnp.stack((
                        jnp.clip(la - jax.lax.axis_index("x") * wa - row0, 0, R),
                        jnp.clip(lb - jax.lax.axis_index("y") * wb, 0, wb))).astype(jnp.int32)
                return contour_block_accumulate_local(a, r, w, valid, m0=block.m0 + s,
                                                      n0=block.n0, sets=n_sets, terms=t,
                                                      outputs=o)
            return jax.shard_map(local, mesh=mesh, in_specs=(spec_c, spec_c, P(), P(), P()),
                                 out_specs=spec_c, check_vma=False)(
                acc, rows, projection, live_terms, live_outputs)

        def chunk_body(state):
            c, acc = state

            def one(_, j):
                n = c * chunk + j
                return None, jax.lax.cond(n < count, lambda: node_rows(ops, n), skipped)
            _, rows = jax.lax.scan(one, None, jnp.arange(chunk, dtype=jnp.int32), unroll=1)
            # Read behind a barrier: a counter-indexed slice must not be
            # rematerialized after the counter's in-place increment.
            w = jax.lax.optimization_barrier(
                jax.lax.dynamic_slice_in_dim(weights, c * chunk, chunk, axis=2))
            projection = jnp.transpose(w, (2, 0, 1)).reshape(n_sets * chunk, -1)
            # A node's sets in one read-modify-write; the chunk's nodes past
            # ``count`` add nothing (their rows are the skipped zeros).
            live_terms = (n_sets * jnp.clip(count - c * chunk, 0, chunk)).astype(jnp.int32)
            for b, block in enumerate(blocks):
                plane = rows[:, b].reshape((n_sets * chunk,) + rows.shape[3:])
                acc = block_add(acc, plane, projection, block, live_terms)
            return c + 1, acc

        _, acc = jax.lax.while_loop(lambda st: st[0] < n_chunks, chunk_body,
                                    (jnp.zeros((), jnp.int32), acc))
        return acc

    if only is not None:
        if len(plan.windows) == 1:
            return window_body(carry, None, True)
        w = jax.lax.optimization_barrier(jax.lax.dynamic_index_in_dim(table, only, keepdims=False))
        return window_body(carry, (w[0], w[1], w[2]), True)
    if len(plan.windows) == 1:
        return window_body(carry, None, False)

    def scan_body(acc, w):
        s, lo, hi = jax.lax.optimization_barrier((w[0], w[1], w[2]))
        return window_body(acc, (s, lo, hi), False), None
    carry, _ = jax.lax.scan(scan_body, carry, table, unroll=1)
    return carry


@dataclass(frozen=True)
class SubTile2DGrid:
    """Shared orbit-closed 2D ``(μ_b, ν_c)`` sub-tile grid across χ₀ and Σ.

    Every column slab ``c`` holds ``S_cols`` contiguous local ``ν`` columns
    with live span ``col_spans[c] = (clo, chi)`` inside ``[0, S_cols)``;
    every row slab ``b`` holds ``S_rows`` contiguous local ``μ`` rows
    (``R <= S_rows <= local_rows``) with live span ``row_spans[b] = (rlo, rhi)``
    and runs ``<= W_max`` passes of uniform height ``R(S_cols)`` via ONE
    shared XLA executable.  Each ``row_windows[b]`` has shape ``(W_max, 4)``
    int32 with columns ``(s_full, s_rel, lo, hi)``; padded trailing rows have
    ``lo == hi == 0``.
    """

    n_row_slabs: int
    n_col_slabs: int
    R: int
    S_rows: int
    S_cols: int
    W_max: int
    row_starts: tuple[int, ...]
    row_spans: tuple[tuple[int, int], ...]
    row_windows: tuple[np.ndarray, ...]
    col_starts: tuple[int, ...]
    col_spans: tuple[tuple[int, int], ...]

    @property
    def n_slabs(self) -> int:
        return int(self.n_row_slabs) * int(self.n_col_slabs)


def partition_spans_balanced(
    spans: list[tuple[int, int]], k: int,
) -> list[list[tuple[int, int]]]:
    """Partition contiguous ``spans`` into ``k`` non-empty balanced groups minimizing max span."""
    m = len(spans)
    k = max(1, min(int(k), m))
    if k == 1:
        return [list(spans)]
    if k == m:
        return [[s] for s in spans]
    prefix = [spans[0][0]] + [x1 for _, x1 in spans]
    if m <= 256:
        inf = 1 << 60
        dp = [[inf] * (m + 1) for _ in range(k + 1)]
        split = [[0] * (m + 1) for _ in range(k + 1)]
        for j in range(1, m + 1):
            dp[1][j] = prefix[j] - prefix[0]
            split[1][j] = 0
        for g in range(2, k + 1):
            for j in range(g, m + 1):
                best_val = inf
                best_i = g - 1
                for i in range(g - 1, j):
                    val = max(dp[g - 1][i], prefix[j] - prefix[i])
                    if val < best_val:
                        best_val = val
                        best_i = i
                dp[g][j] = best_val
                split[g][j] = best_i
        bounds = []
        j = m
        for g in range(k, 0, -1):
            i = split[g][j]
            bounds.append((i, j))
            j = i
        bounds.reverse()
        return [spans[i:j] for i, j in bounds]
    lo_h = max(x1 - x0 for x0, x1 in spans)
    hi_h = prefix[-1] - prefix[0]

    def _greedy(limit):
        groups, cur = [], [spans[0]]
        g0 = spans[0][0]
        for s in spans[1:]:
            if s[1] - g0 <= limit:
                cur.append(s)
            else:
                groups.append(cur)
                cur = [s]
                g0 = s[0]
        groups.append(cur)
        return groups

    while lo_h < hi_h:
        mid = (lo_h + hi_h) // 2
        if len(_greedy(mid)) <= k:
            hi_h = mid
        else:
            lo_h = mid + 1
    groups = _greedy(hi_h)
    while len(groups) < k:
        idx = max(
            range(len(groups)),
            key=lambda i: (len(groups[i]) > 1, groups[i][-1][1] - groups[i][0][0]),
        )
        if len(groups[idx]) <= 1:
            break
        g = groups[idx]
        half = len(g) // 2
        groups[idx:idx + 1] = [g[:half], g[half:]]
    return groups


def build_subtile_2d_grid(
    local_rows: int,
    local_cols: int,
    *,
    target_row_slabs: int,
    target_col_slabs: int = 1,
    row_cuts,
    col_cuts,
    row_plan_fn,
) -> SubTile2DGrid | None:
    """Build an orbit-closed 2D ``(μ_b, ν_c)`` :class:`SubTile2DGrid`.

    ``row_cuts`` / ``col_cuts`` may be iterables of admissible interior cuts or
    zero-arg callables returning them.  ``row_plan_fn(S_cols, cuts_fn)`` returns
    ``(R, windows)`` (e.g. :func:`plan_windows` or ``sigma_row_plan``) at the
    narrowed column width ``S_cols``.  Returns ``None`` when
    ``(target_row_slabs, target_col_slabs) <= (1, 1)`` or the requested axis
    cannot be split along orbit cuts.
    """
    req_r = int(target_row_slabs)
    req_c = int(target_col_slabs)
    if req_r <= 1 and req_c <= 1:
        return None
    L_r = int(local_rows)
    L_c = int(local_cols)
    if L_r < 1 or L_c < 1:
        raise ValueError(f"build_subtile_2d_grid requires positive extents, got ({L_r}, {L_c})")

    if req_c <= 1:
        c_eff = 1
        S_cols = L_c
        col_starts: tuple[int, ...] = (0,)
        col_spans: tuple[tuple[int, int], ...] = ((0, L_c),)
    else:
        raw_ccuts = col_cuts() if callable(col_cuts) else col_cuts
        if raw_ccuts is None:
            return None
        all_ccuts = sorted(set(int(c) for c in raw_ccuts if 0 < int(c) < L_c))
        c_blocks = list(zip([0, *all_ccuts], [*all_ccuts, L_c]))
        if len(c_blocks) < 2:
            return None
        c_eff = min(req_c, len(c_blocks))
        c_groups = partition_spans_balanced(c_blocks, c_eff)
        c_raw = [(grp[0][0], grp[-1][1]) for grp in c_groups]
        S_cols = max(c1 - c0 for c0, c1 in c_raw)
        if S_cols >= L_c:
            return None
        c_starts_l: list[int] = []
        c_spans_l: list[tuple[int, int]] = []
        for c0, c1 in c_raw:
            cs = min(int(c0), L_c - S_cols)
            clo = int(c0) - cs
            chi = int(c1) - cs
            assert 0 <= cs <= L_c - S_cols
            assert 0 <= clo < chi <= S_cols
            c_starts_l.append(cs)
            c_spans_l.append((clo, chi))
        col_starts = tuple(c_starts_l)
        col_spans = tuple(c_spans_l)

    _rc_cache: list[tuple[int, ...] | None] = [None]

    def cuts_fn() -> tuple[int, ...]:
        if _rc_cache[0] is None:
            raw_rcuts = row_cuts() if callable(row_cuts) else row_cuts
            _rc_cache[0] = (
                () if raw_rcuts is None
                else tuple(sorted(set(int(c) for c in raw_rcuts if 0 < int(c) < L_r)))
            )
        return _rc_cache[0]

    R, windows = row_plan_fn(S_cols, cuts_fn)
    win_spans = [(int(s + lo), int(s + hi)) for s, lo, hi in windows]

    if req_r <= 1:
        R_eff = int(R)
        slab_pass_lists = [win_spans]
    elif len(win_spans) >= req_r:
        slab_pass_lists = partition_spans_balanced(win_spans, req_r)
        R_eff = int(R)
    else:
        all_rcuts = list(cuts_fn())
        r_blocks = list(zip([0, *all_rcuts], [*all_rcuts, L_r]))
        if len(r_blocks) < 2:
            if c_eff < 2:
                return None
            R_eff = int(R)
            slab_pass_lists = [win_spans]
        else:
            r_eff = min(req_r, len(r_blocks))
            r_groups = partition_spans_balanced(r_blocks, r_eff)
            h_max = max(grp[-1][1] - grp[0][0] for grp in r_groups)
            if h_max <= int(R):
                R_eff = int(h_max)
                slab_pass_lists = [[(grp[0][0], grp[-1][1])] for grp in r_groups]
            else:
                R_eff = int(R)
                slab_pass_lists = []
                for grp in r_groups:
                    passes = []
                    cur_lo, cur_hi = grp[0]
                    for b0, b1 in grp[1:]:
                        if b1 - cur_lo <= R_eff:
                            cur_hi = b1
                        else:
                            passes.append((cur_lo, cur_hi))
                            cur_lo, cur_hi = b0, b1
                    passes.append((cur_lo, cur_hi))
                    slab_pass_lists.append(passes)

    r_eff = len(slab_pass_lists)
    if r_eff < 2 and c_eff < 2:
        return None
    slab_row_spans = [(ps[0][0], ps[-1][1]) for ps in slab_pass_lists]
    S_rows = max(R_eff, max(r1 - r0 for r0, r1 in slab_row_spans))
    if r_eff >= 2 and S_rows >= L_r and c_eff < 2:
        return None
    W_max = max(len(ps) for ps in slab_pass_lists)
    row_starts_l: list[int] = []
    row_spans_l: list[tuple[int, int]] = []
    row_windows_l: list[np.ndarray] = []
    for (row_lo, row_hi), passes in zip(slab_row_spans, slab_pass_lists):
        rs = min(int(row_lo), L_r - S_rows)
        rlo = int(row_lo) - rs
        rhi = int(row_hi) - rs
        assert 0 <= rs <= L_r - S_rows
        assert 0 <= rlo < rhi <= S_rows
        tbl = np.zeros((W_max, 4), dtype=np.int32)
        for idx, (x0, x1) in enumerate(passes):
            xr = int(x1 - x0)
            rel_x0 = int(x0 - rs)
            s_rel = min(rel_x0, S_rows - R_eff)
            lo = rel_x0 - s_rel
            hi = lo + xr
            s_full = rs + s_rel
            assert 0 <= s_rel <= S_rows - R_eff
            assert 0 <= s_full <= L_r - R_eff
            assert 0 <= lo < hi <= R_eff
            tbl[idx] = (s_full, s_rel, lo, hi)
        row_starts_l.append(rs)
        row_spans_l.append((rlo, rhi))
        row_windows_l.append(tbl)
    return SubTile2DGrid(
        n_row_slabs=r_eff,
        n_col_slabs=c_eff,
        R=R_eff,
        S_rows=S_rows,
        S_cols=S_cols,
        W_max=W_max,
        row_starts=tuple(row_starts_l),
        row_spans=tuple(row_spans_l),
        row_windows=tuple(row_windows_l),
        col_starts=col_starts,
        col_spans=col_spans,
    )


def select_subtile_2d_grid(
    local_rows: int,
    local_cols: int,
    *,
    need_bytes_fn,
    room_bytes: float,
    safety: float = 0.90,
    max_slabs: int = 32,
    max_row_slabs: int | None = None,
    max_col_slabs: int | None = None,
    build_fn=None,
    verify_need_fn=None,
):
    """Select the smallest-area 2D ``(n_row, n_col)`` sub-tile grid fitting ``room_bytes``.

    Candidates satisfy ``1 <= n_col <= n_row`` (excluding ``(1, 1)``) and are
    sorted by ``(n_row * n_col, n_col, n_row)`` so total sub-tile count and
    outer column gathers are minimized first.

    For each candidate with uniform ceiling estimates
    ``(s_mu, s_nu) = (ceil(local_rows / n_row), ceil(local_cols / n_col))``:
      1. Require ``need_bytes_fn(s_mu, s_nu) <= safety * room_bytes``.
      2. If ``build_fn`` is provided, build the orbit-aligned grid
         ``cand = build_fn(n_row, n_col)`` (skipping ``None``) and verify
         ``verify_need_fn(cand) <= room_bytes`` (if provided) before returning ``cand``.
      3. If ``build_fn`` is ``None`` (analytical route), return
         ``(n_row, n_col, s_mu, s_nu)``.

    Returns ``None`` if ``room_bytes <= 0`` or no candidate fits.
    """
    room = float(room_bytes)
    if room <= 0.0:
        return None
    L_r = max(1, int(local_rows))
    L_c = max(1, int(local_cols))
    cap = max(1, int(max_slabs))
    max_r = min(cap, L_r if max_row_slabs is None else min(L_r, max(1, int(max_row_slabs))))
    max_c = min(cap, L_c if max_col_slabs is None else min(L_c, max(1, int(max_col_slabs))))
    target = float(safety) * room
    candidates = sorted(
        (n_row * n_col, n_col, n_row)
        for n_col in range(1, max_c + 1)
        for n_row in range(n_col, max_r + 1)
        if not (n_row == 1 and n_col == 1)
    )
    for _area, n_col, n_row in candidates:
        s_mu = max(1, int(math.ceil(L_r / n_row)))
        s_nu = max(1, int(math.ceil(L_c / n_col)))
        if float(need_bytes_fn(s_mu, s_nu)) > target:
            continue
        if build_fn is None:
            return (n_row, n_col, s_mu, s_nu)
        cand = build_fn(n_row, n_col)
        if cand is None:
            continue
        if verify_need_fn is not None and float(verify_need_fn(cand)) > room:
            continue
        return cand
    return None
