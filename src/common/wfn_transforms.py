"""Transforms from G-flat ψ to FFT-box / r-space / centroid / r-chunk; see docs/architecture/zeta_fit_face_psi_cct.md."""
from __future__ import annotations

import gc
import logging
from dataclasses import replace
from functools import partial
from typing import Sequence, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from runtime.padding import pad_axis, spec_divisor
from jax import shard_map
from common.staged_reshard import band_to_product_r_reshard
from common.wfn_layout import band_sphere_spec
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from common.fft_helpers import local_fftn3
from common.sphere_fft import (
    SphereBoxPlan,
    SphereBoxPlan as CompactSphereTransform,
    _box_kernel,
    _flat_box_indices,
    _gather_box,
    _sphere_inverse,
    active_sphere_plan,
    active_sphere_plan as active_sphere_transform,
    make_plane_fft_plan,
    sphere_plan_context,
    sphere_plan_context as compact_sphere_context,
)

_LOG = logging.getLogger("lorrax.wfn_transforms")

if TYPE_CHECKING:
    from common.meta import Meta


__all__ = [
    "FULL_BLOCH_TRANSFORM_SCHEME",
    "SphereBoxPlan", "sphere_plan_context", "active_sphere_plan",
    "CompactSphereTransform", "compact_sphere_context", "active_sphere_transform",
    "to_box", "to_rbox",
    "to_rmu_inner", "to_rchunk_inner",
    "take_rchunk_padded",
    "apply_bloch_phase", "apply_bloch_phase_on_slice", "apply_bloch_phase_at",
    "gflat_to_rmu",
    "accumulate_rchunk_to_gflat",
    # ψ(G)-loading helpers relocated from the former common/load_wfns.py.
    # These compose WfnLoader.load with the transforms above; they take a
    # WfnLoader as their first ``wfn`` argument.
    "get_enk_bandrange",
    "load_kpoint_fftbox",
    "load_kpoint_fftbox_local",
    "process_local_mesh",
    "prepare_rchunk_carrier",
    "load_centroids_band_chunked",
    "load_psi_gflat_padded",
    "clear_gindex_dev_cache",
]


#: Versioned physics convention for the full-Bloch real-space rows produced
#: by this owner and :class:`common.psi_G_store.PsiGStore`.  Persisted
#: consumers must stamp this word: a WFN content fingerprint alone cannot
#: distinguish coefficients transformed with the old independently rebuilt
#: modular k table from coefficients transformed with loader-paired k/G
#: representatives.
FULL_BLOCH_TRANSFORM_SCHEME = (
    "lorrax-full-bloch-v1:loader-paired-k-g:ifftn-ortho:phase-plus")


# ---------------------------------------------------------------------------
# Kernel cache — one signature-keyed cache for every jit factory in this
# module.  Keys are ``(kernel_name, *signature_tuple)`` so different
# factories never collide.  Replaces the per-factory ``_X_CACHE`` dicts
# (and inline ``if fn is None: ... cache[key] = fn`` blocks) with one
# central ``_cached_jit`` helper.
# ---------------------------------------------------------------------------

_KERNEL_CACHE: dict = {}
_EXECUTABLES: dict = {}


def _cached_jit(name: str, key: tuple, build):
    """Return ``_KERNEL_CACHE[(name, *key)]`` or build + cache it."""
    full_key = (name, *key)
    fn = _KERNEL_CACHE.get(full_key)
    if fn is None:
        fn = build()
        _KERNEL_CACHE[full_key] = fn
    return fn


def _priced_executable(kernel, args, stage, *, extra=0):
    """Reuse geometry-only WFN programs; admit new bytes on every load."""
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import compiled_price
    key = (kernel, tuple((tuple(a.shape), str(a.dtype), getattr(a, "sharding", None))
                         for a in jax.tree.leaves(args)))
    if key not in _EXECUTABLES:
        abs_args = jax.tree.map(
            lambda a: (
                jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=getattr(a, "sharding", None))
                if isinstance(a, jax.Array) else a
            ),
            args,
        )
        _EXECUTABLES[key] = kernel.lower(*abs_args).compile()
    compiled = _EXECUTABLES[key]
    device_budget_bytes()
    ranks = len(jax.tree.leaves(compiled.output_shardings)[0].device_set)
    face = all(isinstance(s, NamedSharding) and set(jax.tree.leaves(tuple(s.spec)))
               == set(s.mesh.axis_names) for s in jax.tree.leaves(compiled.output_shardings))
    price = replace(compiled_price(compiled=compiled, ranks=ranks, face=face,
                    source=stage, extra=int(extra)), increment=True)
    memory.admit(stage, price, memory.room(bucketed=False))
    memory.book(price)
    return compiled


def _finish_centroid_faces(finish, values, nk, *, convert=None, donate: bool | None = None):
    """Admit the exact terminal exchange, crop and logical-band zeroing together.

    ``donate`` defaults to ``True`` when ``convert`` is supplied (the G-slot
    accumulator → face path) and ``False`` otherwise (preserving caller buffers
    on direct calls unless the caller opts in with ``donate=True``).
    """
    eff_donate = bool(convert is not None) if donate is None else bool(donate)
    if len(values) == 1:
        def body_1x(y):
            return finish(convert(y) if convert is not None else y, None, nk)[0]
        kernel = _cached_jit(
            'centroid_finish_1x', (finish, int(nk), convert, eff_donate),
            lambda: jax.jit(body_1x, donate_argnums=(0,) if eff_donate else ()))
        return jax.block_until_ready(
            _priced_executable(kernel, values, 'load_centroids.finish_faces')(*values)
        ), None

    has_x = values[1] is not None
    don_args = ((0, 1) if has_x else (0,)) if eff_donate else ()

    def body(y, x):
        return finish(*(convert(y, x) if convert is not None else (y, x)), nk)
    kernel = _cached_jit(
        'centroid_finish', (finish, int(nk), convert, don_args),
        lambda: jax.jit(body, donate_argnums=don_args))
    return jax.block_until_ready(
        _priced_executable(kernel, values, 'load_centroids.finish_faces')(*values)
    )


# Module-level dedup for the device-resident ``(nk, nx, ny, nz) int32``
# g_index buffer captured by ``build()`` closures.  Without this cache,
# every distinct ``_cached_jit`` key would otherwise build a NEW compiled fn
# with a NEW captured ``jnp.asarray(g_arr, dtype=jnp.int32)`` REPLICATED buffer
# — leaking +1 buffer per channel from the centroid-load path on top of
# the (now-fixed) ``psi_G_store._g_index_dev`` leak (agent_h §3 Finding
# 3).  Keyed by content-hash of the numpy g_index so different k-sets
# (full_bz vs ibz) get distinct buffers but identical numpy bytes share.
_GINDEX_DEV_CACHE: dict = {}

# Identity fast path in FRONT of the content hash.  ``hash(a.tobytes())``
# copies and digests the whole table: MEASURED 152 ms for the 0.16 GB
# int32 g_index of a production full-BZ load (0.062 GB / 54 ms at MoS2
# 3x3 scale), paid on EVERY call.  In practice the caller hands back the
# very same object each time — ``WfnLoader.box_index`` memoises it — so
# an ``id()`` probe answers first.  ``id()`` alone is unsafe (a freed
# array's address gets recycled), hence the weakref: if the array we
# recorded has died, the entry is stale and we fall through to the hash.
# Values are (weakref-to-numpy, device buffer); we deliberately do NOT
# hold a strong reference to the numpy array — that would keep a
# 0.16 GB host table alive past its loader.
_GINDEX_DEV_BY_ID: dict = {}


def clear_gindex_dev_cache() -> int:
    """Release all cached device-resident ``g_index`` buffers to free GPU HBM."""
    n = len(_GINDEX_DEV_CACHE)
    if n or _GINDEX_DEV_BY_ID:
        seen: set[int] = set()
        for entry in (*_GINDEX_DEV_CACHE.values(), *_GINDEX_DEV_BY_ID.values()):
            for leaf in jax.tree.leaves(entry):
                if isinstance(leaf, jax.Array) and id(leaf) not in seen:
                    seen.add(id(leaf))
                    if not leaf.is_deleted():
                        leaf.delete()
    _GINDEX_DEV_CACHE.clear()
    _GINDEX_DEV_BY_ID.clear()
    return n


def _cached_gindex_dev(g_arr) -> "jax.Array":
    """Cache the ``jnp.asarray(g_arr, dtype=jnp.int32)`` REPLICATED device buffer by content hash; see docs/architecture/zeta_fit_face_psi_cct.md."""
    if isinstance(g_arr, jax.Array):
        # Already a device buffer.  ``jnp.asarray`` is identity when
        # dtype already matches; explicit short-circuit makes the
        # canonical-buffer path obvious to readers.
        if g_arr.dtype == jnp.int32:
            return g_arr
        return jnp.asarray(g_arr, dtype=jnp.int32)
    # Identity probe first — see ``_GINDEX_DEV_BY_ID``.  A hit means this
    # is literally the object we hashed before, so the content cannot
    # have changed identity underneath us; a miss (or a dead weakref)
    # costs one dict lookup and falls through to the content hash, which
    # still deduplicates distinct objects with identical bytes.
    import weakref
    ident = id(g_arr)
    seen = _GINDEX_DEV_BY_ID.get(ident)
    if seen is not None:
        ref, dev = seen
        if ref() is g_arr:
            return dev
        del _GINDEX_DEV_BY_ID[ident]          # address recycled — stale

    key = ('g_index_dev', hash(g_arr.tobytes()),
           tuple(int(s) for s in g_arr.shape))
    hit = _GINDEX_DEV_CACHE.get(key)
    if hit is not None:
        dev = hit
    else:
        dev = jnp.asarray(g_arr, dtype=jnp.int32)
        _GINDEX_DEV_CACHE[key] = dev
    try:
        _GINDEX_DEV_BY_ID[ident] = (weakref.ref(g_arr), dev)
    except TypeError:                          # not weak-referenceable
        pass
    return dev


def _resolve_gindex_dev(g_index):
    """Return ``(g_index_dev_jax, cache_id)`` for either a numpy array or a ``jax.Array`` g_index — without a device→host roundtrip when the caller has the canonical buffer in hand; see docs/architecture/zeta_fit_face_psi_cct.md."""
    if isinstance(g_index, jax.Array):
        if g_index.dtype != jnp.int32:
            # Edge case: caller's canonical buffer is non-int32.  Cast
            # is cheap if dtype already matches (jnp.asarray returns
            # identity), only fires when caller built a non-canonical
            # buffer manually.  cache_id still keys on the source
            # jax.Array's id to keep the canonical-buffer fast path.
            g_index_dev = jnp.asarray(g_index, dtype=jnp.int32)
        else:
            g_index_dev = g_index
        shape = tuple(int(s) for s in g_index.shape)
        return g_index_dev, ('jax_id', id(g_index), shape)
    g_arr = np.asarray(g_index, dtype=np.int32)
    g_index_dev = _cached_gindex_dev(g_arr)
    shape = tuple(int(s) for s in g_arr.shape)
    return g_index_dev, ('np_hash', hash(g_arr.tobytes()), shape)


# ---------------------------------------------------------------------------
# Sharding helpers — every public transform requires a ``mesh`` argument.
# A 1×1 trivial mesh is the right thing to pass for single-device runs;
# there is no ``mesh is None`` branch anywhere downstream.
# (Zero-sentinel sphere gather primitives and SphereBoxPlan live in
# common.sphere_fft and are re-exported at top of module.)
# ---------------------------------------------------------------------------

def _spec_of(psi: jax.Array) -> tuple:
    """Partition spec for ``psi``, always of length ``psi.ndim``; see docs/architecture/zeta_fit_face_psi_cct.md."""
    sh = getattr(psi, "sharding", None)
    if isinstance(sh, NamedSharding):
        spec = tuple(sh.spec)
        if len(spec) < psi.ndim:
            spec = spec + (None,) * (psi.ndim - len(spec))
        return spec
    return (None,) * psi.ndim


def _output_sharding(psi: jax.Array, mesh: Mesh, n_extra_axes: int) -> NamedSharding:
    """``NamedSharding`` for an output that mirrors psi's ``(n_k, nb, ns)``
    prefix and inserts ``n_extra_axes`` replicated axes after it.  The
    band axis is preserved; the leading and spinor axes are replicated."""
    spec = _spec_of(psi)
    band_spec = spec[1] if len(spec) >= 2 else None
    return NamedSharding(
        mesh, P(None, band_spec, None, *([None] * n_extra_axes)))


def _maybe_constrain(arr: jax.Array, sharding: NamedSharding) -> jax.Array:
    return jax.lax.with_sharding_constraint(arr, sharding)


# ---------------------------------------------------------------------------
# Sharding signature key — used to keep the jit caches small and stable.
# ---------------------------------------------------------------------------

def _sharding_key(psi: jax.Array) -> tuple:
    """Hashable signature of psi's sharding (mesh identity + spec); see docs/architecture/zeta_fit_face_psi_cct.md."""
    return (id(getattr(getattr(psi, "sharding", None), "mesh", None)),
            _spec_of(psi))


# ---------------------------------------------------------------------------
# Public transforms — shape-keyed jit caches.  Each public ``to_X`` looks
# up a compiled closure that fuses (gather → optional IFFT → optional
# Bloch-phase → optional slice/gather → sharding constraint) into ONE XLA
# module per (input shape, fft_grid, extra-arg shape, sharding) key.
#
# Mirrors the cache pattern that the old ``get_sharded_wfns_rchunk_slice``
# / ``get_sharded_wfns_centroids`` used (``_rchunk_slice_cache`` /
# ``_centroid_extract_cache`` in ``load_wfns.py``).
# ---------------------------------------------------------------------------

def to_box(
    psi: jax.Array,
    g_index: np.ndarray | jax.Array,
    fft_grid: Sequence[int],
    *,
    mesh: Mesh,
) -> jax.Array:
    """Scatter G-flat ψ into the FFT box; see docs/architecture/zeta_fit_face_psi_cct.md."""
    ngkmax = int(psi.shape[-1])
    fft_grid_t = tuple(int(s) for s in fft_grid)
    out_sharding = _output_sharding(psi, mesh, n_extra_axes=3)
    key = (psi.shape, tuple(g_index.shape), ngkmax, fft_grid_t,
           _sharding_key(psi), out_sharding)

    def build():
        @jax.jit
        def fn(psi_, g_index_):
            out = _box_kernel(psi_, g_index_, fft_grid=fft_grid_t)
            return _maybe_constrain(out, out_sharding)
        return fn

    fn = _cached_jit('to_box', key, build)
    g_index_j = _cached_gindex_dev(g_index)
    return fn(psi, g_index_j)


def to_rbox(
    psi: jax.Array,
    g_index: np.ndarray | jax.Array,
    fft_grid: Sequence[int],
    *,
    mesh: Mesh,
    norm: str = "backward",
    kvecs_frac: np.ndarray | jax.Array | None = None,
    sphere_tx: SphereBoxPlan | None = None,
) -> jax.Array:
    """Scatter ψ → compact G-bbox → pruned IFFT to r-space (+ optional Bloch phase); see docs/architecture/zeta_fit_face_psi_cct.md."""
    fft_grid_t = tuple(int(s) for s in fft_grid)
    plan = (sphere_tx if sphere_tx is not None else active_sphere_plan(fft_grid_t))
    if plan is None:
        plan = SphereBoxPlan.from_box_index(g_index, fft_grid_t) or SphereBoxPlan.full(fft_grid_t)
    psi_spec = P(*_spec_of(psi))
    out_sharding = _output_sharding(psi, mesh, n_extra_axes=3)
    out_spec = P(*out_sharding.spec)
    kvecs_shape = (None if kvecs_frac is None
                   else tuple(int(s) for s in np.shape(kvecs_frac)))
    key = (psi.shape, str(psi.dtype), tuple(np.shape(g_index)), fft_grid_t, norm,
           kvecs_shape, _sharding_key(psi), out_sharding, plan.cache_key)

    def build():
        if kvecs_frac is None:
            @partial(shard_map, mesh=mesh, in_specs=(psi_spec, P(None, None)),
                     out_specs=out_spec, check_vma=False)
            def _local(psi_, g_index_):
                return plan.to_rbox(psi_, g_index_, norm=norm, mesh=mesh)
            return jax.jit(_local)

        @partial(shard_map, mesh=mesh, in_specs=(psi_spec, P(None, None), P(None, None)),
                 out_specs=out_spec, check_vma=False)
        def _local(psi_, g_index_, kvecs_):
            return plan.to_rbox(psi_, g_index_, norm=norm, mesh=mesh, kvecs_frac=kvecs_)
        return jax.jit(_local)

    fn = _cached_jit('to_rbox', key, build)
    g_index_j = _cached_gindex_dev(g_index)
    if kvecs_frac is None:
        return fn(psi, g_index_j)
    return fn(psi, g_index_j, jnp.asarray(kvecs_frac, dtype=jnp.float64))


# ---------------------------------------------------------------------------
# Plane-restricted transforms: a real-grid TILE that lies on a few planes of
# one box axis.  ONE implementation for both directions of the ζ fit's
# r-chunk transforms (ψ(G) → ψ(tile) and ζ(tile) → ζ(G)); the full-box forms
# below remain the transform of a whole grid or a contiguous slab.
#
# For planes {a_p} of axis ``a`` (in-plane axes b < c, plane size n_b·n_c)
#
#   f(r) on the tile  ──2D FFT over (b,c) of each touched plane──▶  F_p(g_b, g_c)
#   ζ(G) = Σ_p exp(-2πi g_a a_p / n_a) · F_p(g_b, g_c)               (forward)
#
# and the adjoint for ψ, whose sphere is first gathered into the
# "cylinder" of (b,c) columns × axis coordinates it occupies:
#
#   F_p(col) = Σ_s exp(+2πi s a_p / n_a) · ψ(col, s)  ──2D IFFT──▶  ψ(tile).
#
# Cost per row: n_planes·n_b·n_c·log(n_b·n_c) + n_planes·n_sphere, against
# n_rtot·log(n_rtot) for the full box: proportional to the tile's planes,
# not to the box.  Both FFTs are the module's ``local_fftn3`` /
# ``local_ifftn3`` kernels over two axes.  Exact up to roundoff: every
# tile point lies on a listed plane, and the omitted planes carry zeros.
# ---------------------------------------------------------------------------

def _plane_geometry(fft_grid, axis: int):
    """``(n_a, (n_b, n_c), (b, c))`` for planes normal to ``axis``."""
    n = tuple(int(s) for s in fft_grid)
    others = tuple(i for i in range(3) if i != int(axis))
    return n[int(axis)], (n[others[0]], n[others[1]]), others


def plane_split(flat, fft_grid, axis: int):
    """Flat C-order grid index → ``(coordinate along axis, in-plane flat index)``.

    Works on NumPy or JAX integer arrays.  The in-plane index is C order
    over the two remaining axes, the layout the plane FFT stack uses.
    """
    nx, ny, nz = (int(s) for s in fft_grid)
    coords = (flat // (ny * nz), (flat // nz) % ny, flat % nz)
    _, (_, n_c), (b, c) = _plane_geometry(fft_grid, axis)
    return coords[int(axis)], coords[b] * n_c + coords[c]


def _norm_split(norm, n_a: int, n_plane: int, *, inverse: bool):
    """(2D FFT norm, scale of the axis-a partial DFT) composing ``norm`` in 3D."""
    norm = "backward" if norm is None else str(norm)
    if norm == "ortho":
        return "ortho", 1.0 / np.sqrt(n_a)
    if norm == "backward":
        return "backward", (1.0 / n_a) if inverse else 1.0
    if norm == "forward":
        return "forward", 1.0 if inverse else (1.0 / n_a)
    raise ValueError(f"plane transform: unknown norm {norm!r}")


def _tile_plane_slots(r_idx, planes, fft_grid, axis: int):
    """Per tile slot: its flat index in the ``(n_p, n_b·n_c)`` plane stack.

    ``r_idx`` holds grid indices with out-of-grid pad sentinels; ``planes``
    the tile's plane coordinates, ``-1`` padded.  A slot whose point is not
    on a listed plane — a pad, or a table/tile mismatch — gets a DISTINCT
    out-of-stack index (``n_p·plane + slot``) so ``mode='drop'`` scatters
    and zero-masked gathers ignore it without breaking uniqueness.
    Returns ``(stack_idx, on_plane)``.
    """
    n_a, (n_b, n_c), _ = _plane_geometry(fft_grid, axis)
    n_rtot = int(np.prod(fft_grid))
    n_p = int(planes.shape[0])
    ps = n_b * n_c
    r_idx = jnp.asarray(r_idx, dtype=jnp.int32)
    valid = (r_idx >= 0) & (r_idx < n_rtot)
    a, inp = plane_split(jnp.clip(r_idx, 0, n_rtot - 1), fft_grid, axis)
    match = a[:, None] == jnp.asarray(planes, dtype=jnp.int32)[None, :]
    on_plane = valid & jnp.any(match, axis=1)
    pos = jnp.argmax(match, axis=1).astype(jnp.int32)
    sentinel = n_p * ps + jnp.arange(r_idx.shape[0], dtype=jnp.int32)
    return jnp.where(on_plane, pos * ps + inp, sentinel), on_plane


def psi_cylinder_tables(g_index, fft_grid, axis: int, *, ngkmax: int):
    """The ψ sphere's cylinder: the (b,c) columns and axis coordinates it occupies.

    ``g_index`` is the ``(nk, ngkmax)`` per-k sphere index
    (:func:`common.gvec_fft_box.build_sphere_box_index`; ``≥ n_rtot`` =
    pad).  Returns host ``(cyl_index (nk, n_col, n_s) int32, cyl_axis (n_s,)
    int32, plane_from_col (n_b·n_c,) int32)``: sphere slot of column
    ``col``, axis coordinate ``cyl_axis[s]`` (``ngkmax`` where the sphere of
    that k has no point), and the column of each in-plane cell (``n_col`` =
    none).  Columns and coordinates are the union over k, so one static
    shape serves every k row.  Built once per fit, on the host from the host
    sphere list: the only box-plane-sized tables are the ``(n_b·n_c,)`` and
    ``(n_a,)`` occupancy masks.
    """
    n_a, (n_b, n_c), _ = _plane_geometry(fft_grid, axis)
    n_rtot = int(np.prod(fft_grid))
    idx = np.asarray(g_index, dtype=np.int32)                 # (nk, ngk)
    nk, ngk = (int(v) for v in idx.shape)
    if ngk != int(ngkmax):
        raise ValueError(
            f"psi_cylinder_tables: sphere index width {ngk} != ngkmax "
            f"{int(ngkmax)}")
    valid = idx < n_rtot
    a, inp = plane_split(np.where(valid, idx, 0), fft_grid, axis)
    col_mask = np.zeros(n_b * n_c, bool)
    col_mask[inp[valid]] = True
    s_mask = np.zeros(n_a, bool)
    s_mask[a[valid]] = True
    cols = np.flatnonzero(col_mask).astype(np.int32)              # (n_col,)
    cyl_axis = np.flatnonzero(s_mask).astype(np.int32)            # (n_s,)
    n_col, n_s = int(cols.size), int(cyl_axis.size)
    plane_from_col = np.full((n_b * n_c,), n_col, dtype=np.int32)
    plane_from_col[cols] = np.arange(n_col, dtype=np.int32)
    s_from_axis = np.full((n_a,), n_s, dtype=np.int32)
    s_from_axis[cyl_axis] = np.arange(n_s, dtype=np.int32)
    # Each valid sphere slot lands in its own (col, s) cell of its k row.
    k, slot = np.nonzero(valid)
    cyl_index = np.full((nk, n_col * n_s), int(ngkmax), np.int32)
    cyl_index[k, plane_from_col[inp[k, slot]] * n_s + s_from_axis[a[k, slot]]] = slot
    return cyl_index.reshape(nk, n_col, n_s), cyl_axis, plane_from_col


def to_rchunk_inner(
    psi: jax.Array,
    g_index: jax.Array,
    fft_grid: Sequence[int],
    r0,
    r_len: int,
    *,
    norm: str = "backward",
    kvecs_frac: jax.Array | None = None,
    sphere_tx: SphereBoxPlan | None = None,
    mesh: Mesh | None = None,
    allow_unpruned_fallback: bool = False,
) -> jax.Array:
    """Per-rank-local body: G-flat → compact G-bbox → pruned IFFT → r-slice → optional Bloch phase; see docs/architecture/zeta_fit_face_psi_cct.md."""
    fft_grid_t = tuple(int(s) for s in fft_grid)
    nx, ny, nz = fft_grid_t
    n_rtot = nx * ny * nz
    r_len_i = int(r_len)
    plan = (sphere_tx if sphere_tx is not None else active_sphere_plan(fft_grid_t))
    if plan is None:
        plan = SphereBoxPlan.from_box_index(g_index, fft_grid_t)
    if plan is None:
        if (isinstance(g_index, jax.core.Tracer)
                and not allow_unpruned_fallback
                and int(np.prod(fft_grid_t)) >= 32**3):
            raise RuntimeError(
                f"GATE wfn_unpruned_traced_fft: to_rchunk_inner received traced g_index "
                f"with no SphereBoxPlan on production fft_grid={fft_grid_t} (N_r={n_rtot} >= 32^3); "
                "why: SphereBoxPlan.from_box_index returns None on JAX tracers, silently falling "
                "back to an unpruned full-box 3D IFFT; "
                "fix: precompute SphereBoxPlan outside jit and pass sphere_tx=... "
                "(or allow_unpruned_fallback=True for explicit diagnostics)."
            )
        plan = SphereBoxPlan.full(fft_grid_t)
    rb = plan.to_rbox(psi, g_index, norm=norm, mesh=mesh)
    rb_flat = rb.reshape(*rb.shape[:3], n_rtot)
    slab = take_rchunk_padded(rb_flat, r0, r_len_i)
    if kvecs_frac is not None:
        slab = apply_bloch_phase_on_slice(
            slab, kvecs_frac, fft_grid_t, r0, r_len_i)
    return slab


def take_rchunk_padded(values: jax.Array, r0, r_len: int) -> jax.Array:
    """Take a fixed-width flat-r slab, zero-filling beyond physical r; see docs/architecture/zeta_fit_face_psi_cct.md."""
    n_rtot = int(values.shape[-1])
    r_len_i = int(r_len)
    r0_arr = jnp.asarray(r0, dtype=jnp.int32)

    def _direct(_):
        # Preserve the incumbent contiguous-slice executable for every main
        # chunk.  Only the ragged final carrier takes the masked gather arm.
        return jax.lax.dynamic_slice_in_dim(
            values, r0_arr, r_len_i, axis=-1)

    def _padded(_):
        r_idx = r0_arr + jnp.arange(r_len_i, dtype=jnp.int32)
        valid = (r_idx >= 0) & (r_idx < n_rtot)
        safe_idx = jnp.clip(r_idx, 0, n_rtot - 1)
        slab = jnp.take(values, safe_idx, axis=-1)
        valid_shape = (1,) * (slab.ndim - 1) + (r_len_i,)
        return jnp.where(valid.reshape(valid_shape), slab, 0)

    # ``lax.cond`` traces both arms.  A slice wider than the entire operand
    # is statically invalid even when the runtime predicate selects the
    # padded arm, so omit that arm altogether for this tiny-grid case.
    if r_len_i > n_rtot:
        return _padded(None)

    in_bounds = (r0_arr >= 0) & (r0_arr + r_len_i <= n_rtot)
    return jax.lax.cond(in_bounds, _direct, _padded, operand=None)


# ---------------------------------------------------------------------------
# G-flat → r-centroid helpers.
# ---------------------------------------------------------------------------

def to_rmu_inner(
    psi: jax.Array,
    g_index: jax.Array,
    fft_grid: Sequence[int],
    r_mu: jax.Array,
    *,
    norm: str = "backward",
    kvecs_frac: jax.Array | None = None,
    sphere_tx: SphereBoxPlan | None = None,
    mesh: Mesh | None = None,
    allow_unpruned_fallback: bool = False,
) -> jax.Array:
    """Per-rank-local G-flat → compact G-bbox → pruned IFFT → centroid sample → optional Bloch phase; see docs/architecture/zeta_fit_face_psi_cct.md."""
    fft_grid_t = tuple(int(s) for s in fft_grid)
    plan = (sphere_tx if sphere_tx is not None else active_sphere_plan(fft_grid_t))
    if plan is None:
        plan = SphereBoxPlan.from_box_index(g_index, fft_grid_t)
    if plan is None:
        n_rtot = int(np.prod(fft_grid_t))
        if (isinstance(g_index, jax.core.Tracer)
                and not allow_unpruned_fallback
                and n_rtot >= 32**3):
            raise RuntimeError(
                f"GATE wfn_unpruned_traced_fft: to_rmu_inner received traced g_index "
                f"with no SphereBoxPlan on production fft_grid={fft_grid_t} (N_r={n_rtot} >= 32^3); "
                "why: SphereBoxPlan.from_box_index returns None on JAX tracers, silently falling "
                "back to an unpruned full-box 3D IFFT; "
                "fix: precompute SphereBoxPlan outside jit and pass sphere_tx=... "
                "(or allow_unpruned_fallback=True for explicit diagnostics)."
            )
        plan = SphereBoxPlan.full(fft_grid_t)
    return plan.to_points(
        psi, g_index, r_mu=r_mu, norm=norm, mesh=mesh, kvecs_frac=kvecs_frac)


# ---------------------------------------------------------------------------
# Structural fix: shard_map + scan over chunks of the flat (nk · nb_local)
# axis, mirroring :func:`gflat_to_rchunk` but with the centroid-sample
# gather in place of the r-slab slice.  Inside the scan body XLA's
# allocator aliases the per-iter FFT box across iters, so the slot count
# for that buffer-class collapses to 1 — and inside the shard_map the
# FFT box is per-rank-local (NOT replicated on every rank) so the
# unsharded-FFT-box violation in the legacy ``to_rmu`` path is closed.


def gflat_to_rmu(
    psi_G: jax.Array,
    g_index: np.ndarray | jax.Array,
    r_mu: np.ndarray | jax.Array,
    *,
    mesh: Mesh,
    fft_grid: Sequence[int],
    kvecs_frac: np.ndarray | jax.Array | None = None,
    k_row_map: np.ndarray | jax.Array | None = None,
    norm: str = "backward",
    chunk_size: int | None = None,
    sphere_tx: CompactSphereTransform | None = None,
) -> jax.Array:
    """ψ(G-flat) → ψ at centroid grid points, fused over all (k, n); see docs/architecture/zeta_fit_face_psi_cct.md."""
    fft_grid_t = tuple(int(s) for s in fft_grid)
    nx, ny, nz = fft_grid_t
    n_rtot = nx * ny * nz
    nk        = int(psi_G.shape[0])
    nb_total  = int(psi_G.shape[1])
    ns        = int(psi_G.shape[2])
    ngkmax    = int(psi_G.shape[3])
    r_mu_shape = tuple(int(s) for s in np.shape(r_mu))
    if len(r_mu_shape) != 2 or r_mu_shape[1] != 3:
        raise ValueError(
            f"gflat_to_rmu: r_mu must be (n_rmu, 3); got shape "
            f"{r_mu_shape}.")
    n_rmu     = r_mu_shape[0]
    p_prod    = spec_divisor(mesh, band_sphere_spec(), axis=1)
    # Band-flat sharding needs the band axis divisible by the mesh.  Pad it
    # up with ZERO bands onto ``band_sphere_spec()`` BEFORE entering
    # ``shard_map`` so ANY device count works and the output NEVER degrades
    # to ``P()`` replication (10–100+ GB/rank OOM).  Pad bands carry ψ = 0
    # ⇒ exact zero centroid samples; callers slice logical bands only after
    # bands leave the mesh.  No-op when nb_total already divides p_prod.
    if nb_total % p_prod != 0:
        band_sharding = NamedSharding(mesh, band_sphere_spec())

        def _build_band_pad():
            @partial(jax.jit, out_shardings=band_sharding)
            def _pad_bands(a):
                return pad_axis(a, p_prod, axis=1).array
            return _pad_bands

        psi_G = _cached_jit(
            'gflat_to_rmu_pad', (nb_total, p_prod, band_sharding),
            _build_band_pad)(psi_G)
    nb_pad_total = int(psi_G.shape[1])
    nb_local = nb_pad_total // p_prod
    N        = nk * nb_local

    # Round-6 canonical-accessor path: accept either a numpy g_index
    # OR the loader's cached ``WfnLoader.box_index_dev(...)`` jax.Array
    # without a device→host roundtrip.  Validation uses ``.shape`` /
    # ``.ndim`` (both supported by numpy and jax.Array natively).
    g_shape = tuple(int(s) for s in np.shape(g_index))
    if g_shape != (nk, int(psi_G.shape[-1])):
        raise ValueError(
            f"gflat_to_rmu: the sphere index must be (nk, ngkmax) = "
            f"{(nk, int(psi_G.shape[-1]))}; got {g_shape}.")

    # Retain the eager caller guard without forcing a device→host roundtrip
    # when the canonical producer already supplies a jax.Array.  Device
    # values remain runtime operands below, exactly as in ``to_rmu``.
    if not isinstance(r_mu, jax.Array):
        r_mu_host = np.asarray(r_mu, dtype=np.int32)
        if (np.any(r_mu_host[:, 0] < 0) or np.any(r_mu_host[:, 0] >= nx)
                or np.any(r_mu_host[:, 1] < 0)
                or np.any(r_mu_host[:, 1] >= ny)
                or np.any(r_mu_host[:, 2] < 0)
                or np.any(r_mu_host[:, 2] >= nz)):
            raise ValueError(
                f"gflat_to_rmu: r_mu has out-of-range coords for "
                f"fft_grid {fft_grid_t}.")

    # Clamp the chunk to the actual row count: a chunk larger than the
    # data only inflates the flat-axis zero-pad — and with it the
    # per-iteration FFT box, which is sized cs·ns·n_rtot·16 B REGARDLESS
    # of N (measured: the 3×3 nb=80 refit galerkin has N = 720 rows but
    # an HBM-budget cs of 6103 → an 8.5× padded box, a 16.76 GiB fused
    # alloc for ~1 GB of data).  No-op whenever cs ≤ N (production
    # scale); pad rows are zeros truncated at out[:N] either way.
    cs       = max(1, min(int(chunk_size if chunk_size else N), N))
    n_chunks = (N + cs - 1) // cs
    pad_N    = n_chunks * cs - N
    # A flat scan chunk visits a bounded run of k rows. Its start residues
    # modulo nb_local are multiples of gcd(cs, nb_local), so this is the
    # largest number of distinct logical k rows any chunk can touch.
    from math import gcd
    k_span = min(nk, -(-(cs + nb_local - gcd(cs, nb_local)) // nb_local))
    phase_at_mu = 3 * n_rmu <= nx + ny + nz

    if kvecs_frac is None:
        kvecs_shape = None
        kvecs_dev = None
    else:
        # Shape validation is host-only, but the values remain on device.
        # A streamed tile is already a jax.Array; np.asarray here would add a
        # device-to-host-to-device copy at every k tile boundary.
        kvecs_shape = tuple(int(s) for s in np.shape(kvecs_frac))
        if kvecs_shape != (nk, 3):
            raise ValueError(
                f"gflat_to_rmu: kvecs_frac must be ({nk}, 3); got "
                f"{kvecs_shape}.")
        kvecs_dev = jnp.asarray(kvecs_frac, dtype=jnp.float64)
    if k_row_map is None:
        k_row_map_shape = None
        k_row_map_dev = None
    else:
        k_row_map_shape = tuple(int(s) for s in np.shape(k_row_map))
        if k_row_map_shape != (nk,):
            raise ValueError(
                f"gflat_to_rmu: k_row_map must be ({nk},); got "
                f"{k_row_map_shape}.")
        k_row_map_host = np.asarray(k_row_map, dtype=np.int64)
        if np.any(k_row_map_host < 0) or np.any(k_row_map_host >= nk):
            raise ValueError(
                f"gflat_to_rmu: k_row_map contains a row outside [0,{nk}).")
        k_row_map_dev = jnp.asarray(k_row_map, dtype=jnp.int32)
    # Resolve the canonical device buffer without a numpy roundtrip for
    # jax.Array inputs.  See _resolve_gindex_dev.
    g_index_dev_canonical, _ = _resolve_gindex_dev(g_index)
    r_mu_dev = jnp.asarray(r_mu, dtype=jnp.int32)

    tx = (sphere_tx if sphere_tx is not None else active_sphere_plan(fft_grid_t))
    if tx is None and psi_G.dtype == jnp.complex128:
        tx = SphereBoxPlan.from_box_index(g_index, fft_grid_t)
    plan_use = (tx if (tx is not None and not tx.is_full and psi_G.dtype == jnp.complex128)
                else SphereBoxPlan.full(fft_grid_t))
    use_compact = not plan_use.is_full

    key = (
        tuple(int(s) for s in psi_G.shape), str(psi_G.dtype), tuple(g_shape),
        fft_grid_t, r_mu_shape, ngkmax,
        norm, kvecs_shape, k_row_map_shape, cs, n_chunks, pad_N,
        (plan_use.cache_key if use_compact else None),
        # The shard_map below owns the input layout: every operand enters as
        # ``band_sphere_spec()`` on this explicit mesh.  Key that contract,
        # not the incidental sharding wrapper returned by each streamed
        # loader call; recent JAX can represent equal placements with
        # distinct wrappers/spec spellings and would otherwise grow one
        # compiled family per tile.
        (id(mesh), tuple(band_sphere_spec())),
    )

    def build():
        box_grid = plan_use.bbox_shape if use_compact else fft_grid_t
        box_size = plan_use.bbox_size if use_compact else n_rtot

        in_spec  = band_sphere_spec()
        gidx_spec = P(None, None)
        rmu_spec = P(None, None)
        kvec_spec = P(None, None)
        out_spec = band_sphere_spec()

        def _body(psi_, g_index_, r_mu_, kvecs_, k_row_map_):
            # Per-rank: (nk, nb_local, ns, ngkmax). Build inverse/phase rows
            # only for the k span touched by the current FFT scan chunk.
            # Their resident extent then stays bounded by the FFT tile,
            # rather than nk*N_grid and nk*N_mu on every process.
            g_index_box = plan_use.compact_box_index(g_index_) if use_compact else g_index_
            psi_flat = psi_.reshape(N, ns, ngkmax)
            if pad_N:
                psi_flat = jnp.pad(
                    psi_flat, ((0, pad_N), (0, 0), (0, 0)))
            out_flat = jnp.zeros(
                (N + pad_N, ns, n_rmu), dtype=psi_.dtype)
            def at_mu(phases):
                return (phases[0][:, r_mu_[:, 0]],
                        phases[1][:, r_mu_[:, 1]],
                        phases[2][:, r_mu_[:, 2]])

            def tables(span_rows):
                mapped_span = (span_rows if k_row_map_ is None
                               else k_row_map_[span_rows])
                inverse = _sphere_inverse(g_index_box[mapped_span], box_size)
                if kvecs_ is None:
                    return inverse, None
                # Keep the original separable exponent and multiply order,
                # including loader-paired k representatives.
                kv = kvecs_[mapped_span]
                _ph = lambda k_axis, n: jnp.exp(
                    +2j * jnp.pi * k_axis[:, None]
                    * (jnp.arange(n) / n)[None, :])
                phases = (
                    _ph(kv[:, 0], nx),
                    _ph(kv[:, 1], ny),
                    _ph(kv[:, 2], nz))
                # Retain the smaller representation across a band scan.
                # Shape alone chooses; centroid values remain runtime data.
                return inverse, at_mu(phases) if phase_at_mu else phases

            def sample_chunk(out, i0, inverse, phases, within_span):
                sub = jax.lax.dynamic_slice_in_dim(
                    psi_flat, i0, cs, axis=0)            # (cs, ns, ngkmax)
                # Singleton-nb reshape so _box_kernel's (n_k, nb, ns,
                # ngkmax) contract takes (cs, 1, ns, ngkmax) per row.
                sub4 = sub.reshape(cs, 1, ns, ngkmax)
                g_per_row = inverse[within_span]      # (cs, box_size)
                box = _gather_box(
                    sub4, g_per_row, fft_grid=box_grid)  # (cs, 1, ns, *box_grid)
                box = box.reshape(cs, ns, *box_grid)
                rb = plan_use.compact_to_rbox(box, norm=norm, mesh=mesh)
                # Centroid gather — (cs, ns, n_rmu).
                samples = rb[:, :, r_mu_[:, 0], r_mu_[:, 1], r_mu_[:, 2]]
                if phases is not None:
                    # Per-row Bloch phase at the gathered centroid
                    # cells — apply_bloch_phase is multiplicative on the
                    # spatial axes, so applying it post-gather is
                    # algebraically identical to applying it on the
                    # full FFT box before gather (cf. gflat_to_rchunk's
                    # phase-on-slice pattern).
                    phx, phy, phz = phases if phase_at_mu else at_mu(phases)
                    phx_q = phx[within_span]
                    phy_q = phy[within_span]
                    phz_q = phz[within_span]
                    samples = samples * (phx_q * phy_q * phz_q)[:, None, :]
                return jax.lax.dynamic_update_slice_in_dim(
                    out, samples, i0, axis=0)

            if k_span == 1 and cs < nb_local and nb_local % cs == 0:
                # Chunks lie wholly within one k row. Retain only that row's
                # inverse/phases while sampling all its local band chunks,
                # rather than rebuilding the same bounded tables per chunk.
                def sample_k(out, k):
                    inverse, phases = tables(jnp.reshape(k, (1,)))

                    def sample_bands(out, b):
                        i0 = k * nb_local + b * cs
                        return sample_chunk(
                            out, i0, inverse, phases,
                            jnp.zeros((cs,), dtype=jnp.int32)), None

                    out, _ = jax.lax.scan(
                        sample_bands, out,
                        jnp.arange(nb_local // cs, dtype=jnp.int32), unroll=1)
                    return out, None

                out_flat, _ = jax.lax.scan(
                    sample_k, out_flat, jnp.arange(nk, dtype=jnp.int32), unroll=1)
            else:
                def sample_flat(out, i):
                    i0 = i * cs
                    k_row = jnp.clip(
                        (i0 + jnp.arange(cs)) // nb_local, 0, nk - 1)
                    k_first = i0 // nb_local
                    inverse, phases = tables(jnp.minimum(
                        k_first + jnp.arange(k_span), nk - 1))
                    return sample_chunk(
                        out, i0, inverse, phases, k_row - k_first), None

                out_flat, _ = jax.lax.scan(
                    sample_flat, out_flat,
                    jnp.arange(n_chunks, dtype=jnp.int32), unroll=1)
            if pad_N:
                out_flat = out_flat[:N]
            return out_flat.reshape(nk, nb_local, ns, n_rmu)

        if kvecs_frac is None and k_row_map is None:
            @partial(shard_map, mesh=mesh,
                     in_specs=(in_spec, gidx_spec, rmu_spec),
                     out_specs=out_spec,
                     check_vma=False)
            def _kernel(psi_, g_index_, r_mu_):
                return _body(psi_, g_index_, r_mu_, None, None)
        elif k_row_map is None:
            @partial(shard_map, mesh=mesh,
                     in_specs=(in_spec, gidx_spec, rmu_spec, kvec_spec),
                     out_specs=out_spec,
                     check_vma=False)
            def _kernel(psi_, g_index_, r_mu_, kvecs_):
                return _body(psi_, g_index_, r_mu_, kvecs_, None)
        elif kvecs_frac is None:
            @partial(shard_map, mesh=mesh,
                     in_specs=(in_spec, gidx_spec, rmu_spec, P(None)),
                     out_specs=out_spec,
                     check_vma=False)
            def _kernel(psi_, g_index_, r_mu_, k_row_map_):
                return _body(psi_, g_index_, r_mu_, None, k_row_map_)
        else:
            @partial(shard_map, mesh=mesh,
                     in_specs=(in_spec, gidx_spec, rmu_spec, kvec_spec,
                               P(None)),
                     out_specs=out_spec,
                     check_vma=False)
            def _kernel(psi_, g_index_, r_mu_, kvecs_, k_row_map_):
                return _body(
                    psi_, g_index_, r_mu_, kvecs_, k_row_map_)

        return jax.jit(_kernel)

    fn = _cached_jit('gflat_to_rmu', key, build)
    if kvecs_frac is None and k_row_map is None:
        out = fn(psi_G, g_index_dev_canonical, r_mu_dev)
    elif k_row_map is None:
        out = fn(psi_G, g_index_dev_canonical, r_mu_dev, kvecs_dev)
    elif kvecs_frac is None:
        out = fn(psi_G, g_index_dev_canonical, r_mu_dev, k_row_map_dev)
    else:
        out = fn(
            psi_G, g_index_dev_canonical, r_mu_dev, kvecs_dev,
            k_row_map_dev)
    return out


# ---------------------------------------------------------------------------
# rchunk → G-flat partial-sum accumulator
# ---------------------------------------------------------------------------
#
# Mirror of :func:`to_rchunk` in the opposite direction.  Used by the
# G-flat zeta writers (``gw.isdf_fitting`` r-tile fits, ``bse.vq_interp``):
# for each r-chunk produced by the ζ solve, the caller feeds the
# slab back through this function which adds its FFT-G-sphere
# contribution into a persistent ``gflat_acc`` buffer.  After the loop
# over r-chunks completes, ``gflat_acc`` holds the full G-flat ζ_q.
#
# Two design choices worth preserving:
#
# 1. **Phase-on-slice** (mirrors :func:`apply_bloch_phase_on_slice` for
#    the inverse direction with ``sign=-1``).  The full FFT box is
#    NEVER materialised on the rchunk side — only ``r_len`` cells get
#    a phase multiply.  The box DOES temporarily exist around the
#    forward FFT itself (cuFFT needs a dense box); that's the only
#    big transient and it's scoped to one chunked call.
#
# 2. **Donated accumulator**.  ``gflat_acc`` is the only persistent
#    buffer; donation makes the ``acc + contribution`` an in-place
#    add under jit.
#
# Math: for each (q, μ_local) row of ``rchunk`` of size ``r_len``,
#
#     ζ_G[q, μ, G_sph] = Σ_r  exp(-2πi q·r) ζ_r[q, μ, r]  e^{-2πi G·r}
#                     = FFT_{r→G}( exp(-2πi q·r) ζ_r[q, μ, r] )[G_sph]
#
# Linearity over r means each r-chunk is an additive contribution:
#     ζ_G += FFT_{r→G}( phase · pad_to_full(rchunk_slab) )[G_sph]
# which is what this function accumulates.

def accumulate_rchunk_to_gflat(
    rchunk: jax.Array,
    gflat_acc: jax.Array,
    *,
    mesh: Mesh,
    fft_grid: Sequence[int],
    r0=None,
    sphere_idx: np.ndarray | jax.Array,
    qvec_frac: np.ndarray | jax.Array | None = None,
    norm: str = "backward",
    chunk_size: int | None = None,
    r_indices: jax.Array | None = None,
    planes: jax.Array | None = None,
    plane_axis: int | None = None,
) -> jax.Array:
    """Add ``FFT(pad(phase(rchunk)))[sphere_idx]`` into ``gflat_acc``; see docs/architecture/zeta_fit_face_psi_cct.md.

    With ``planes`` (the tile's ``(n_p,)`` plane coordinates along
    ``plane_axis``, ``-1`` padded; requires ``r_indices``) the transform
    runs on those planes only: 2D FFTs of the touched planes and a partial
    DFT along the axis evaluated directly on the sphere (see "Plane-
    restricted transforms" above).  Same result up to roundoff; cost set by
    the tile, not the box.
    """
    indexed = r_indices is not None
    if indexed == (r0 is not None):
        raise ValueError(
            "accumulate_rchunk_to_gflat: pass exactly one of r0 / r_indices "
            f"(got r0={r0!r}, r_indices="
            f"{'an array' if indexed else None}).")
    planar = planes is not None
    if planar and (not indexed or plane_axis is None):
        raise ValueError(
            "accumulate_rchunk_to_gflat: planes= needs r_indices= and "
            "plane_axis= (the tile's point list and its plane axis).")

    fft_grid_t = tuple(int(s) for s in fft_grid)
    nx, ny, nz = fft_grid_t
    n_rtot = nx * ny * nz
    n_q       = int(rchunk.shape[0])
    n_rmu_pad = int(rchunk.shape[1])
    r_len_i   = int(rchunk.shape[-1])
    mu_gflat_spec = P(None, ('x', 'y'), None)
    p_prod    = spec_divisor(mesh, mu_gflat_spec, axis=1)
    from runtime.padding import authenticate_padded_axis
    authenticate_padded_axis(
        n_rmu_pad, n_rmu_pad, mesh,
        name="gflat centroid carrier", spec=mu_gflat_spec, axis=1)
    n_mu_local = n_rmu_pad // p_prod
    N          = n_q * n_mu_local

    sphere_arr = np.asarray(sphere_idx, dtype=np.int32)
    if sphere_arr.ndim != 2 or int(sphere_arr.shape[0]) != n_q:
        raise ValueError(
            f"accumulate_rchunk_to_gflat: sphere_idx must be (n_q, ngkmax); "
            f"got shape {sphere_arr.shape}, expected n_q={n_q}.")
    ngkmax  = int(sphere_arr.shape[-1])

    if isinstance(r0, (int, np.integer)) and (int(r0) < 0 or int(r0) + r_len_i > n_rtot):
        raise ValueError(
            f"accumulate_rchunk_to_gflat: r-slab "
            f"[{int(r0)}, {int(r0) + r_len_i}) out of [0, {n_rtot}).")

    # Clamp the chunk to the actual row count: a chunk larger than the
    # data only inflates the flat-axis zero-pad — and with it the
    # per-iteration FFT box, which is sized cs·ns·n_rtot·16 B REGARDLESS
    # of N (measured: the 3×3 nb=80 refit galerkin has N = 720 rows but
    # an HBM-budget cs of 6103 → an 8.5× padded box, a 16.76 GiB fused
    # alloc for ~1 GB of data).  No-op whenever cs ≤ N (production
    # scale); pad rows are zeros truncated at out[:N] either way.
    cs       = max(1, min(int(chunk_size if chunk_size else N), N))
    n_chunks = (N + cs - 1) // cs
    pad_N    = n_chunks * cs - N

    qvec_shape = (None if qvec_frac is None
                  else tuple(int(s) for s in np.shape(qvec_frac)))
    # Content-hash qvec_frac so two callers with the same shape but
    # different q-grids don't silently collide on a cached fn whose
    # closure holds stale phx/phy/phz tables.  Mirrors the sphere_id
    # pattern below and gflat_to_rchunk's kvecs_id.  Masked in
    # production because q-grid is constant per run, but a latent
    # correctness hazard for any caller that varies qvec_frac
    # at fixed shape.
    qvec_id = (0 if qvec_frac is None
               else hash(np.asarray(qvec_frac, dtype=np.float64).tobytes()))
    sphere_id  = hash(sphere_arr.tobytes())

    key = (
        tuple(int(s) for s in rchunk.shape),
        str(rchunk.dtype),
        tuple(int(s) for s in gflat_acc.shape),
        fft_grid_t, r_len_i, ngkmax, sphere_id,
        norm, qvec_shape, qvec_id, cs, n_chunks, pad_N, indexed,
        _sharding_key(rchunk), _sharding_key(gflat_acc),
        (None if not planar else (int(plane_axis), int(np.shape(planes)[0]))),
    )

    def build():
        if qvec_frac is not None:
            qv = jnp.asarray(np.asarray(qvec_frac), dtype=jnp.float64)
            _ph = lambda q_axis, n: jnp.exp(
                -2j * jnp.pi * q_axis[:, None] * (jnp.arange(n) / n)[None, :])
            phx, phy, phz = _ph(qv[:, 0], nx), _ph(qv[:, 1], ny), _ph(qv[:, 2], nz)
        else:
            phx = phy = phz = None

        in_spec = out_spec = mu_gflat_spec
        is_c128 = (rchunk.dtype == jnp.complex128)
        fft2_plan = None
        plan_3d = None
        sphere_valid_c = None
        if planar:
            n_a, (n_b, n_c), _ = _plane_geometry(fft_grid_t, plane_axis)
            ps = n_b * n_c
            n_p = int(np.shape(planes)[0])
            norm2, a_scale = _norm_split(norm, n_a, ps, inverse=False)
            sph_a_np, sph_inp_np = plane_split(
                sphere_arr.astype(np.int64), fft_grid_t, plane_axis)
            sph_a = jnp.asarray(sph_a_np.astype(np.int32))
            if is_c128:
                valid_sph = (sphere_arr >= 0) & (sphere_arr < n_rtot)
                inp_v = sph_inp_np[valid_sph]
                if inp_v.size > 0:
                    mb = np.zeros(n_b, dtype=bool); mb[inp_v // n_c] = True
                    mc = np.zeros(n_c, dtype=bool); mc[inp_v % n_c] = True
                    sup_b = np.flatnonzero(mb).astype(np.int32)
                    sup_c = np.flatnonzero(mc).astype(np.int32)
                else:
                    sup_b = np.array([0], dtype=np.int32)
                    sup_c = np.array([0], dtype=np.int32)
                kb, kc = int(sup_b.size), int(sup_c.size)
                out_sup_2d = {}
                if kb < n_b:
                    out_sup_2d[-2] = sup_b
                if kc < n_c:
                    out_sup_2d[-1] = sup_c
                fft2_plan = make_plane_fft_plan(
                    (n_b, n_c), sign=-1, norm=norm2,
                    out_support=out_sup_2d or None, mesh=mesh)
                pm_b = np.full((n_b,), -1, dtype=np.int32); pm_b[sup_b] = np.arange(kb, dtype=np.int32)
                pm_c = np.full((n_c,), -1, dtype=np.int32); pm_c[sup_c] = np.arange(kc, dtype=np.int32)
                safe_inp = np.where(valid_sph, sph_inp_np, 0)
                cb = pm_b[safe_inp // n_c]
                cc = pm_c[safe_inp % n_c]
                in_2d = valid_sph & (cb >= 0) & (cc >= 0)
                c_inp_np = np.where(in_2d, cb * kc + cc, 0).astype(np.int32)
                sph_inp = jnp.asarray(c_inp_np)
                ps_out = kb * kc
                if not bool(np.all(in_2d)):
                    sphere_valid_c = jnp.asarray(in_2d)
            else:
                sph_inp = jnp.asarray(sph_inp_np.astype(np.int32))
                ps_out = ps
        else:
            plan_3d = (SphereBoxPlan.from_box_index(sphere_arr, fft_grid_t)
                       if is_c128 else SphereBoxPlan.full(fft_grid_t))
            if plan_3d is None:
                plan_3d = SphereBoxPlan.full(fft_grid_t)
            c_valid_np = (sphere_arr >= 0) & (sphere_arr < n_rtot)
            c_sph_np = (plan_3d.compact_box_index_np(sphere_arr)
                        if not plan_3d.is_full else sphere_arr)
            if not bool(np.all(c_valid_np)):
                c_sph_np = np.where(c_valid_np, c_sph_np, 0)
                sphere_valid_c = jnp.asarray(c_valid_np)
            sphere_c = _cached_gindex_dev(c_sph_np)
            out_vol_3d = plan_3d.bbox_size if not plan_3d.is_full else n_rtot

        @partial(shard_map, mesh=mesh,
                 in_specs=((in_spec, in_spec, P(), P()) if planar
                           else (in_spec, in_spec, P())),
                 out_specs=out_spec,
                 check_vma=False)
        def _kernel(rch_, acc_, r_, *plane_args):
            # Per-rank: (n_q, n_mu_local, r_len) / (n_q, n_mu_local, ngkmax).
            # ``r_`` is the flat-r start scalar (r0 path) or the (r_len,)
            # index table (r_indices path); both arrive replicated, as do
            # the tile's plane coordinates on the plane path.
            rch_flat = rch_.reshape(N, r_len_i)
            acc_flat = acc_.reshape(N, ngkmax)
            if pad_N:
                rch_flat = jnp.pad(rch_flat, ((0, pad_N), (0, 0)))
                acc_flat = jnp.pad(acc_flat, ((0, pad_N), (0, 0)))

            # ----- Phase-on-slice setup (loop-invariant across the scan) -----
            # The per-q Bloch phase ``exp(-2πi q·r)`` is applied only to the
            # ``r_len`` slab cells (not to the zero-padded box) — saves
            # ``(n_rtot - r_len) / n_rtot`` of the phase-multiply traffic.
            # Decode r0_ + j into (rx, ry, rz) once outside ``body`` since
            # r0_ is loop-invariant within the scan (the scan iterates over
            # rows of the flat (q · μ_local) axis, not r-chunks).
            if phx is not None:
                r_idx_slab = (jnp.clip(r_, 0, n_rtot - 1) if indexed
                              else r_ + jnp.arange(r_len_i, dtype=jnp.int32))
                ny_nz = jnp.int32(ny * nz)
                rx_slab = r_idx_slab // ny_nz
                ry_slab = (r_idx_slab // jnp.int32(nz)) % jnp.int32(ny)
                rz_slab = r_idx_slab %  jnp.int32(nz)
            if indexed:
                # The slab-to-box placement as a GATHER, not a scatter: the
                # inverse table ``box_from_slab[r]`` names the slab column
                # holding grid cell ``r`` (or the appended zero column).  It
                # is built once per call from the (r_len,) index table —
                # every real index is distinct, and pad sentinels lie outside
                # the box so the drop leaves their cells pointing at the
                # zero column.  A scatter into the (cs, n_rtot) box was
                # measured at 1.27 s per tile against 5 ms for the slab
                # path (Si P4, 2026-09-05); this gather restores that class.
                if planar:
                    # The same gather, into the tile's plane stack only.
                    planes_ = plane_args[0]
                    stack_idx, _ = _tile_plane_slots(
                        r_, planes_, fft_grid_t, plane_axis)
                    box_from_slab = jnp.full(
                        (n_p * ps,), r_len_i, dtype=jnp.int32)
                    box_from_slab = box_from_slab.at[stack_idx].set(
                        jnp.arange(r_len_i, dtype=jnp.int32), mode='drop',
                        unique_indices=True)
                    # exp(-2πi g_a a_p / n_a) for every axis index g_a.
                    ph_axis = jnp.exp(
                        (-2j * jnp.pi / n_a)
                        * planes_.astype(jnp.float64)[:, None]
                        * jnp.arange(n_a, dtype=jnp.float64)[None, :]
                    ) * a_scale                                  # (n_p, n_a)
                else:
                    box_from_slab = jnp.full((n_rtot,), r_len_i, dtype=jnp.int32)
                    box_from_slab = box_from_slab.at[r_].set(
                        jnp.arange(r_len_i, dtype=jnp.int32), mode='drop',
                        unique_indices=True)

            def body(acc, i):
                i0    = i * cs
                sub   = jax.lax.dynamic_slice_in_dim(rch_flat, i0, cs, axis=0)
                q_row = jnp.clip(
                    (i0 + jnp.arange(cs)) // n_mu_local, 0, n_q - 1)
                if phx is not None:
                    # Per-q Bloch phase on the slab only: gather (cs, r_len)
                    # from each axis's (n_q, n_*) table via the (cs,) q_row
                    # and the (r_len,) slab-cell indices.  XLA fuses these
                    # three gather+multiply ops into one pointwise pass.
                    phx_q = phx[q_row][:, rx_slab]     # (cs, r_len)
                    phy_q = phy[q_row][:, ry_slab]
                    phz_q = phz[q_row][:, rz_slab]
                    sub = sub * phx_q * phy_q * phz_q
                if indexed:
                    sub_pad = jnp.concatenate(
                        [sub, jnp.zeros((cs, 1), dtype=sub.dtype)], axis=-1)
                    # Every table entry lies in [0, r_len]: real cells name
                    # their slab column, pads name the zero column.
                    buf = jnp.take(sub_pad, box_from_slab, axis=-1)
                else:
                    buf = jnp.zeros((cs, n_rtot), dtype=sub.dtype)
                    buf = jax.lax.dynamic_update_slice_in_dim(
                        buf, sub, r_, axis=-1)
                if planar:
                    planes_in = buf.reshape(cs, n_p, n_b, n_c)
                    F = (fft2_plan(planes_in) if fft2_plan is not None
                         else local_fftn3(planes_in, axes=(-2, -1), norm=norm2)
                         ).reshape(cs, n_p, ps_out)
                    Fg = jnp.take_along_axis(
                        F, sph_inp[q_row][:, None, :], axis=-1,
                        mode='promise_in_bounds')           # (cs, n_p, ngk)
                    w = jnp.take(ph_axis, sph_a[q_row], axis=1)  # (n_p, cs, ngk)
                    contrib = jnp.einsum('cpg,pcg->cg', Fg, w)
                    if sphere_valid_c is not None:
                        contrib = jnp.where(sphere_valid_c[q_row], contrib, 0)
                else:
                    box = buf.reshape(cs, nx, ny, nz)
                    G = plan_3d.rbox_to_compact(
                        box, norm=norm, mesh=mesh).reshape(cs, out_vol_3d)
                    contrib = jnp.take_along_axis(
                        G, sphere_c[q_row], axis=-1, mode='promise_in_bounds')
                    if sphere_valid_c is not None:
                        contrib = jnp.where(sphere_valid_c[q_row], contrib, 0)
                acc_sub = jax.lax.dynamic_slice_in_dim(acc, i0, cs, axis=0)
                return jax.lax.dynamic_update_slice_in_dim(
                    acc, acc_sub + contrib, i0, axis=0), None

            acc_flat, _ = jax.lax.scan(
                body, acc_flat, jnp.arange(n_chunks, dtype=jnp.int32), unroll=1)
            if pad_N:
                acc_flat = acc_flat[:N]
            return acc_flat.reshape(n_q, n_mu_local, ngkmax)

        return jax.jit(_kernel, donate_argnums=(1,))

    fn = _cached_jit('accumulate_rchunk_to_gflat', key, build)
    if indexed:
        r_arg = jnp.asarray(r_indices, dtype=jnp.int32)
    else:
        r_arg = (jnp.int32(int(r0)) if isinstance(r0, (int, np.integer)) else r0)
    if planar:
        return fn(rchunk, gflat_acc, r_arg, jnp.asarray(planes, dtype=jnp.int32))
    return fn(rchunk, gflat_acc, r_arg)


# ---------------------------------------------------------------------------
# Bloch phase ``exp(σ · 2πi k·r)`` applied separably in x / y / z.
# ---------------------------------------------------------------------------
#
# ``exp(σ · 2πi k·r) = exp(σ·2πi kx fx) · exp(σ·2πi ky fy) · exp(σ·2πi kz fz)``.
# The three 1D factors are kept apart and broadcast-multiplied in
# sequence against the input box.  XLA fuses the three pointwise
# multiplies into a single pass.  Scratch memory: ``n_k · (nx + ny + nz)``
# complex128 per axis — three orders of magnitude smaller than the
# full ``n_k · nx · ny · nz`` 4D phase that an explicit-product
# implementation would materialise.
#
# Single source of truth: this is the ONLY place in LORRAX where the
# Bloch-phase formula lives.  Used by:
#   * ψ-r box pipeline (post-IFFT, sign='+'):    to_rbox / to_rmu / to_rchunk
#     for ``ψ_nk(r) = exp(+2πi k·r) · u_nk(r)``
#   * ζ-r → G FFT (pre-FFT, sign='-'):           gw.isdf_fitting, the ζ WRITER
#     for ``z_q,μ(r) = exp(-2πi q·r) ζ_q,μ(r)``
#     before scattering onto the (q + G) sphere.  It was also the READER's
#     ``zeta_loader._do_disk_to_G`` until 2026-08-07, when that path was
#     deleted: the writer emits G-flat only, so nothing reads r-space ζ.

def apply_bloch_phase(
    box: jax.Array,
    kvecs_frac: jax.Array,
    fft_grid: tuple[int, int, int],
    *,
    sign: int = 1,
) -> jax.Array:
    """box × exp(sign · 2πi k·r) applied as three separable 1D multiplies; see docs/architecture/zeta_fit_face_psi_cct.md."""
    nx, ny, nz = (int(s) for s in fft_grid)
    fx = jnp.arange(nx, dtype=jnp.float64) / nx
    fy = jnp.arange(ny, dtype=jnp.float64) / ny
    fz = jnp.arange(nz, dtype=jnp.float64) / nz

    scale = jnp.complex128(int(sign) * 2j * jnp.pi)
    # 1D per-axis per-k factors.
    px = jnp.exp(scale * kvecs_frac[:, 0:1] * fx[None, :])    # (n_k, nx)
    py = jnp.exp(scale * kvecs_frac[:, 1:2] * fy[None, :])
    pz = jnp.exp(scale * kvecs_frac[:, 2:3] * fz[None, :])

    # Broadcast helpers: pad the k-axis with however many intermediate
    # axes ``box`` has between k and the spatial axes.
    n_mid = box.ndim - 4          # k + (mid axes) + (x, y, z) = ndim
    mid_shape = (1,) * n_mid
    px = px.reshape(px.shape[0], *mid_shape, nx, 1, 1)
    py = py.reshape(py.shape[0], *mid_shape, 1, ny, 1)
    pz = pz.reshape(pz.shape[0], *mid_shape, 1, 1, nz)

    return box * px * py * pz


def apply_bloch_phase_at(
    slab: jax.Array,
    kvecs_frac: jax.Array,
    fft_grid: tuple[int, int, int],
    flat_idx: jax.Array,
    *,
    sign: int = 1,
) -> jax.Array:
    """``slab × exp(sign·2πi k·r)`` at arbitrary flat-r grid points; see docs/architecture/zeta_fit_face_psi_cct.md."""
    nx, ny, nz = (int(s) for s in fft_grid)
    r_len_i = int(flat_idx.shape[-1])

    fx = jnp.arange(nx, dtype=jnp.float64) / nx
    fy = jnp.arange(ny, dtype=jnp.float64) / ny
    fz = jnp.arange(nz, dtype=jnp.float64) / nz
    scale = jnp.complex128(int(sign) * 2j * jnp.pi)
    px = jnp.exp(scale * kvecs_frac[:, 0:1] * fx[None, :])    # (n_k, nx)
    py = jnp.exp(scale * kvecs_frac[:, 1:2] * fy[None, :])
    pz = jnp.exp(scale * kvecs_frac[:, 2:3] * fz[None, :])

    # Decode r_flat → (rx, ry, rz) on the slab.  ``ny``/``nz`` are static
    # so the divmod constants fold cleanly whether ``flat_idx`` is a
    # constant table or a traced one.
    flat = jnp.clip(flat_idx, 0, nx * ny * nz - 1)           # (r_len,)
    rx = flat // (ny * nz)
    ry = (flat // nz) % ny
    rz = flat % nz

    # Per-slab-cell phase factor (n_k, r_len).
    p_x_slab = jnp.take(px, rx, axis=1)                      # (n_k, r_len)
    p_y_slab = jnp.take(py, ry, axis=1)
    p_z_slab = jnp.take(pz, rz, axis=1)
    phase_slab = p_x_slab * p_y_slab * p_z_slab              # (n_k, r_len)

    # Broadcast against slab's trailing r-axis; pad k with intermediate
    # broadcast axes (band, spinor, μ, ...) just like apply_bloch_phase.
    n_mid = slab.ndim - 2                                    # k + mid + r
    mid_shape = (1,) * n_mid
    phase_slab = phase_slab.reshape(phase_slab.shape[0], *mid_shape, r_len_i)
    return slab * phase_slab


def apply_bloch_phase_on_slice(
    slab: jax.Array,
    kvecs_frac: jax.Array,
    fft_grid: tuple[int, int, int],
    r0,
    r_len: int,
    *,
    sign: int = 1,
) -> jax.Array:
    """``slab × exp(sign·2πi k·r)`` over a contiguous flat-r slab; see docs/architecture/zeta_fit_face_psi_cct.md."""
    r_len_i = int(r_len)
    return apply_bloch_phase_at(
        slab, kvecs_frac, fft_grid,
        r0 + jnp.arange(r_len_i, dtype=jnp.int32), sign=sign)


# ===========================================================================
# ψ(G)-loading helpers (relocated from the former common/load_wfns.py).
#
# Each takes a :class:`wfn_loader.WfnLoader` as ``wfn`` and composes
# ``wfn.load(...)`` with the transforms above.  The legacy ``sym`` argument
# is unused (WfnLoader builds its own SymMaps) but kept for caller-API
# back-compat.  Bodies are byte-for-byte the load_wfns originals; only the
# module-self imports were dropped (to_box / to_rchunk / gflat_to_rmu now
# live here) and ``timing`` is imported locally.
# ===========================================================================


# THE 1×1 ('x','y') mesh over this process's own device — an ALIAS, not a
# definition.  This module used to own it, and ``common.collectives`` (the
# cross-process service) imported it from here, which is a device-layer
# module reaching up into a ψ-transform kernel for its own topology.  The
# owner moved on 2026-07-31; the function object is unchanged, so the
# identity contract that makes this work is unchanged too.
#
# THAT IDENTITY IS LOAD-BEARING.  The shape-keyed jit caches in this module
# (``to_box`` and friends) key on the output ``NamedSharding``, which embeds
# the mesh OBJECT.  Two equal-but-distinct 1×1 ``Mesh``es double every one of
# them.  So this MUST stay an alias — re-implementing it here, however
# faithfully, is the bug.  ``tools/lint/test_layering.py`` pins the direction and
# ``tests/test_collectives_distribution.py`` pins the identity.
#
# It is the mesh half of the ``WfnLoader.load_process_local`` contract; see
# ``common.collectives.single_device_mesh`` for the ``jax.devices()[:1]``
# hazard it replaces.
from common.collectives import single_device_mesh as process_local_mesh


def _refuse_spinor_zero_fill(ns_want: int, ns_have: int, *, origin: str):
    """Refuse a ψ spinor-extent mismatch instead of zero-filling it; see docs/architecture/zeta_fit_face_psi_cct.md."""
    raise ValueError(
        f"{origin}: refusing to zero-fill the spinor axis from {ns_have} to "
        f"{ns_want} components. meta.nspinor={ns_want} means this is a "
        f"bispinor deck, but the loader was asked for {ns_have} components, "
        f"so the small components psi_S = (alpha/2)(sigma.(k+G)) psi_L would "
        f"be silently replaced by zeros (~4e-4 relative in rho and V_H, below "
        f"every tolerance that would catch it). Pass bispinor=True to this "
        f"loader call so the small components are LIFTED, not invented. See "
        f"common.bispinor_init.lift_to_4spinor.")


def load_kpoint_fftbox_local(wfn, meta, k_idx, nb, *, b_lo: int = 0,
                             bispinor: bool = False,
                             bispinor_lift: str | None = None):
    """One k-point's ψ in the FFT box, **process-local**; see docs/architecture/zeta_fit_face_psi_cct.md."""
    loader = wfn  # reuse top-level WfnLoader; do NOT re-open (would re-slurp coeffs)
    psi = loader.load_process_local(
        bands=(int(b_lo), int(nb)), k=[int(k_idx)], bispinor=bool(bispinor),
        bispinor_lift=bispinor_lift)
    ns_have = int(psi.shape[2])
    if int(meta.nspinor) > ns_have:
        _refuse_spinor_zero_fill(int(meta.nspinor), ns_have,
                                 origin="wfn_transforms.load_kpoint_fftbox_local")
    psi_box = to_box(psi, loader.box_index(k=[int(k_idx)]),
                     tuple(int(s) for s in meta.fft_grid),
                     mesh=process_local_mesh())
    return psi_box[0]                                # strip the singleton k-axis


def load_kpoint_fftbox(wfn, sym, meta, k_idx, nb):
    """Load a single k-point's wavefunction into the FFT box on GPU; see docs/architecture/zeta_fit_face_psi_cct.md."""
    del sym
    return load_kpoint_fftbox_local(wfn, meta, k_idx, nb)


def get_enk_bandrange(wfn, sym, bandrange, sigma_bandrange, nspinor=None):
    """Return band energies and per-band weights for a given band window; see docs/architecture/zeta_fit_face_psi_cct.md."""
    nspinor = int(wfn.nspinor) if nspinor is None else int(nspinor)
    # Energies are stored on irreducible k; expand to full k using mapping.
    band_lo = int(bandrange[0])
    band_hi = int(bandrange[1])
    nb = band_hi - band_lo
    irk_to_k = np.asarray(wfn.symmetry().irr_idx_k)
    # Handle file-short case (band_hi > nbnd in WFN.h5): read what's
    # available, sentinel-fill the rest so f_n=step(E_F-e)=0 for padded
    # bands.  Using a finite "max(real e) + 1 Ry" instead of ∞ keeps
    # PPM resolvent arithmetic 1/(ω - e + iη) safe under fp warnings.
    nb_in_file = int(wfn.energies.shape[2])
    band_hi_eff = min(band_hi, nb_in_file)
    en_irk = np.asarray(
        wfn.energies[0, :, band_lo:band_hi_eff], dtype=np.float64)
    if band_hi_eff < band_hi:
        sentinel = float(np.asarray(wfn.energies[0, :, :]).max()) + 1.0
        pad = np.full((en_irk.shape[0], band_hi - band_hi_eff), sentinel,
                      dtype=np.float64)
        en_irk = np.concatenate([en_irk, pad], axis=1)
    enk = en_irk[irk_to_k, :]                                   # (nk_full, nb)

    # Weighting heuristic: 1/sqrt(Ec - E) for conduction, 1/sqrt(E - Ev) for
    # valence, capped and normalized; sigma band window set to exactly 1.
    sigma_lo = int(sigma_bandrange[0])
    sigma_hi = int(sigma_bandrange[1])
    enk_sigma_lo = max(sigma_lo - band_lo, 0)
    enk_sigma_hi = min(sigma_hi - band_lo, nb)
    energies_full = np.asarray(wfn.energies[0, :, :], dtype=np.float64)[irk_to_k, :]
    energies_sigma = energies_full[:, sigma_lo:sigma_hi]
    E_min = float(energies_sigma.min())
    E_max = float(energies_sigma.max())
    efermi = float(wfn.efermi)

    val_weights = 1.0 / np.sqrt(np.maximum(E_max - enk, 1e-12))
    cond_weights = 1.0 / np.sqrt(np.maximum(enk - E_min, 1e-12))
    weights = np.where(enk <= efermi, val_weights, cond_weights)
    wmax = weights.max()
    if wmax > 0:
        weights = weights / wmax
    weights[:, enk_sigma_lo:enk_sigma_hi] = 1.0
    weights = np.repeat(weights, repeats=nspinor, axis=1)

    return jnp.asarray(enk), jnp.asarray(weights)


def load_psi_gflat_padded(
    loader,
    bands: tuple[int, int],
    *,
    mesh_xy: Mesh,
    bispinor: bool,
    pad_to: int | None = None,
    k="full_bz",
    sharding: P = band_sphere_spec(),
    bispinor_lift: str | None = None,
) -> "jax.Array | None":
    """One capped + zero-padded ψ(G-flat) load — THE shared load dance; see docs/architecture/zeta_fit_face_psi_cct.md."""
    b_lo, b_hi = int(bands[0]), int(bands[1])
    nb_total = b_hi - b_lo
    divisor = spec_divisor(mesh_xy, sharding, axis=1)
    raw_target = max(nb_total, int(pad_to)) if pad_to is not None else nb_total
    target = -(-raw_target // divisor) * divisor if divisor > 1 else raw_target
    file_nbands = int(loader.nbands)
    b_hi_in_file = min(b_hi, file_nbands)
    if b_lo >= b_hi_in_file:
        return None
    psi = loader.load(
        bands=(b_lo, b_hi_in_file), k=k, sharding=sharding,
        bispinor=bool(bispinor), bispinor_lift=bispinor_lift)
    nb_loaded = int(psi.shape[1])
    if nb_loaded < target:
        psi = jnp.concatenate(
            [psi,
             jnp.zeros((psi.shape[0], target - nb_loaded,
                        psi.shape[2], psi.shape[3]), dtype=psi.dtype)],
            axis=1)
        psi = jax.lax.with_sharding_constraint(
            psi, NamedSharding(mesh_xy, sharding))
    return psi


# ============================================================================
# R-CHUNK EXTRACTION: Contiguous r-space chunking via flattened r-index
# ============================================================================
# R-chunking advantage: r in [r_start, r_end) is contiguous in r-space and can
# be written to HDF5 in a single sequential operation. This allows arbitrary
# chunk sizes by slicing along the flattened xyz index.
# ============================================================================


def prepare_rchunk_carrier(
    mesh_xy: Mesh,
    *,
    r_start: int,
    r_end: int,
    n_rtot: int,
    product_r_spec: P | None,
):
    """Plan and finish the canonical band-sharded r-chunk carrier; see docs/architecture/zeta_fit_face_psi_cct.md."""
    r_start = int(r_start)
    r_end = int(r_end)
    n_rtot = int(n_rtot)
    if not 0 <= r_start < r_end <= n_rtot:
        raise ValueError(
            "prepare_rchunk_carrier: expected "
            f"0 <= r_start < r_end <= {n_rtot}, got "
            f"[{r_start}, {r_end})")

    out_y = NamedSharding(mesh_xy, P(None, None, None, 'y'))
    product_reshard = None
    if product_r_spec is not None:
        expected = P(None, None, None, ('y', 'x'))
        if product_r_spec != expected:
            raise ValueError(
                "prepare_rchunk_carrier: the canonical product-r route "
                f"has spec {expected}, got {product_r_spec}")
        r_pad_divisor = spec_divisor(mesh_xy, product_r_spec, axis=3)
        product_reshard = band_to_product_r_reshard(mesh_xy)
        out_r = NamedSharding(mesh_xy, product_r_spec)
    else:
        r_pad_divisor = spec_divisor(mesh_xy, P(None, None, None, 'y'), axis=3)
        out_r = out_y

    logical_extent = r_end - r_start
    from runtime.padding import padded_axis
    r_axis = padded_axis(
        logical_extent, r_pad_divisor, name="WFN real-space chunk carrier")
    carrier_extent = r_axis.carrier
    if (product_reshard is not None and carrier_extent != logical_extent
            and r_end != n_rtot):
        raise ValueError(
            "prepare_rchunk_carrier: product-r padding is only inert on "
            "a terminal slab ending at the physical FFT-grid extent; got "
            f"[{r_start}, {r_end}) of [0, {n_rtot})")

    def _finish(a):
        if int(a.shape[-1]) != carrier_extent:
            raise AssertionError(
                "prepare_rchunk_carrier: canonical padded-r slice returned "
                f"extent {int(a.shape[-1])}, expected runtime.padding "
                f"carrier {carrier_extent}")
        if product_reshard is None:
            return jax.lax.with_sharding_constraint(a, out_y)
        return product_reshard(a)

    return r_axis, out_r, _finish


# ============================================================================
# Unified band-chunked FFT backend for centroid and z-chunk extraction
# ============================================================================


def _centroid_sampling_geometry(
        band_range, centroid_indices, k_domain, meta, psi_G_flat, return_ibz_parents, sym,
        wfn):
    """Produce the validated band domain and packed centroid sampling geometry."""
    del sym        # WfnLoader builds its own SymMaps lazily
    from common import timing
    from runtime.padding import padded_mu_extent

    b_start, b_end = band_range
    nb_total = b_end - b_start
    domain = str(k_domain).strip().lower()
    if domain not in ("full_bz", "ibz"):
        raise ValueError(
            "load_centroids_band_chunked: k_domain must be 'full_bz' or "
            f"'ibz'; got {k_domain!r}.")
    if domain == "ibz" and psi_G_flat is not None:
        raise ValueError(
            "load_centroids_band_chunked: psi_G_flat is a full-BZ reuse "
            "carrier and cannot be paired with k_domain='ibz'.")
    return_parents = bool(return_ibz_parents)
    if return_parents and domain != "full_bz":
        raise ValueError(
            "load_centroids_band_chunked: return_ibz_parents requires "
            "k_domain='full_bz'.")
    if return_parents and psi_G_flat is not None:
        raise ValueError(
            "load_centroids_band_chunked: return_ibz_parents needs the "
            "parent-major loader stream, not a pre-unfolded psi_G_flat.")
    nk_tot = (int(meta.nk_tot) if domain == "full_bz"
              else int(wfn.nkpts))
    nspinor = int(meta.nspinor)
    # The run's in-memory centroid order (``meta.mu_basis``): sample ψ at the
    # PACKED table and zero its pad slots, so every face leaves here in the
    # order the whole run computes in.  Without a basis the canonical table
    # is sampled and suffix-padded as before.
    mu_basis = getattr(meta, 'mu_basis', None)
    mu_active_mask = None
    if mu_basis is not None:
        centroid_indices = mu_basis.packed_indices
        mu_active_mask = np.asarray(mu_basis.active_mask, dtype=bool)
    n_rmu = int(centroid_indices.shape[0])
    centroid_idx_np = np.asarray(centroid_indices, dtype=np.int32)
    n_rtot = int(meta.fft_grid[0]) * int(meta.fft_grid[1]) * int(meta.fft_grid[2])
    return b_start, b_end, nb_total, domain, return_parents, nk_tot, nspinor, mu_basis, mu_active_mask, n_rmu, centroid_idx_np, n_rtot


def _centroid_sampling_shardings(
        mesh_xy, meta, mu_basis, n_rmu, wfn):
    """Produce the loader, face shardings and device memory allowance."""
    from runtime.padding import padded_mu_extent
    # Defect 3 (zeta_rchunk_memory_model_2026-05-13/defect_catalog.md):
    # the legacy bc-loop here, paired with the unsharded FFT box inside
    # ``to_rmu``, materialised an unsharded ``c128[nk, band_chunk, ns,
    # nx, ny, nz]`` transient on every rank — Peak A in
    # ``gw/gflat_memory_model.py``.  Single slot, but the §0
    # zero-replicated-intermediates principle still bites.  ``gflat_to_rmu``
    # fuses each fixed-shape band/k tile into one shard_map + lax.scan whose
    # per-iter FFT box is sharded along the band axis on ``('x','y')`` and
    # aliased across scan iters.  The two outer tile sizes bound the WFN and
    # transform operands; ``chunk_size`` below independently bounds FFT rows
    # within one tile.

    # Per-iter FFT box bound for ``gflat_to_rmu``: each scan iter holds
    # one ``c128[cs, ns, nx, ny, nz]`` box per rank.  ``peak_copies``
    # is the same conservative XLA scratch multiplier used historically
    # by the old k_chunk_size autodetect (4 on single-rank, 9 on
    # multi-rank — covers the IFFT scratch + IFFT output).
    sharding_load = band_sphere_spec()
    p_band = spec_divisor(mesh_xy, sharding_load, axis=1)
    mesh_devices = int(mesh_xy.size)
    peak_copies = 4 if mesh_devices == 1 else 9
    # One budget owner: the caller's certified budget, else the run's
    # (``common.gpu_utils.device_budget_bytes``, the deck's memory_per_device_gb).
    if getattr(meta, 'memory_per_device_gb', 0) > 0:
        gpu_mem_bytes = meta.memory_per_device_gb * 1e9
    else:
        from common.gpu_utils import device_budget_bytes
        gpu_mem_bytes = device_budget_bytes()

    # Output shardings + accumulators.  Same final layout as before:
    # psi_rmu_Y has the centroid axis on 'y'; psi_rmuT_X has it on 'x'.
    out_Y = NamedSharding(mesh_xy, P(None, None, None, 'y'))
    out_X = NamedSharding(mesh_xy, P(None, 'x', None, None))
    stage_Y_4d = NamedSharding(mesh_xy, P(None, 'y', None, None))
    stage_X_4d = NamedSharding(mesh_xy, P(None, 'x', None, None))

    # A packed basis already owns its runtime extent. The extra-padding
    # knob applies only to canonical staging, never a second time here.
    n_rmu_padded = (mu_basis.n_packed if mu_basis is not None
                    else padded_mu_extent(n_rmu, mesh_xy))
    loader = wfn  # reuse top-level WfnLoader
    return sharding_load, p_band, peak_copies, gpu_mem_bytes, out_Y, out_X, stage_Y_4d, stage_X_4d, n_rmu_padded, loader


def _centroid_stream_geometry(
        band_chunk_size, domain, k_chunk_size, loader, nb_total, nk_tot, p_band, psi_G_flat,
        return_parents, full_k_rows=None):
    """Produce fixed band and k tiles and the existing parent-star schedule."""
    # The shared GW memory plan already owns a positive Stage-A band chunk;
    # honor it here instead of bulk-loading the very tensor it prices.  Prune
    # additionally supplies a positive k chunk.  A preloaded htransform
    # window deliberately stays bulk because its next Galerkin sweep reuses
    # that allocation.  Keep one fixed band/k tile shape (runtime-padding
    # both remainders) so the transform compiles once per physical window.
    k_stream_requested = (
        k_chunk_size is not None and int(k_chunk_size) > 0
    )
    requested_k_tile = (
        1 if return_parents else
        (int(k_chunk_size) if k_stream_requested else nk_tot)
    )
    requested_band_tile = min(
        nb_total, max(1, int(band_chunk_size)))
    stream_tiles = (
        psi_G_flat is None
        and (return_parents or k_stream_requested
             or requested_band_tile < nb_total)
    )
    k_tile = min(nk_tot, requested_k_tile) if stream_tiles else nk_tot
    band_tile = nb_total
    if stream_tiles:
        from runtime.padding import padded_axis
        band_tile = padded_axis(
            requested_band_tile, p_band,
            name="centroid stream band tile").carrier
    from runtime.padding import padded_axis
    # The output faces shard centroids, not k or bands. Only the transfer
    # tile needs mesh-aligned bands and a fixed k extent. Keeping that pad
    # in the persistent output wastes O(nk * (P - nb) * mu / sqrt(P)) at
    # nb < P, and its final crop overlaps both padded and logical faces.
    # Trim the terminal transfer tile at insertion instead.
    nk_accum = int(nk_tot)
    nb_accum = int(nb_total)
    parent_groups = None
    parent_stream_active = False
    from wfn_loader import IBZRows
    if (domain == "full_bz" and stream_tiles and k_tile == 1
            and full_k_rows is None):
        # The loader owns canonical parent/star membership and child order;
        # this consumer never reads or re-groups raw SymMaps tables.
        parent_groups = loader.full_k_parent_groups()
        parent_stream_active = True
    max_parent_star = (
        max(len(children) for _, children in parent_groups)
        if parent_groups else 0)

    # Persistent term for the transfer. Bulk retains the complete sharded
    return stream_tiles, k_tile, band_tile, nk_accum, nb_accum, parent_groups, parent_stream_active, max_parent_star


def _centroid_resident_bytes(
        band_tile, bispinor, k_tile, loader, max_parent_star, mesh_xy, n_rmu, n_rmu_padded,
        n_rtot, nb_accum, nb_total, nk_accum, nk_tot, nspinor, p_band, parent_stream_active,
        psi_G_flat, return_parents, stream_tiles, *, cand_faces: bool = False):
    """Produce the existing resident-memory estimate and padded band extent.

    ``cand_faces`` prices the single ``faces='cand'`` output, whose centroid
    axis is split over every rank, instead of the ``'y'`` and ``'x'`` faces.
    """
    from runtime.padding import padded_axis
    # G-flat input. Streaming retains one fixed child tile, one raw parent,
    # and at most one physical symmetry star of int32 FFT indices beside the
    # donated final X/Y accumulators. Tile sample/reshard faces are priced too
    # because they coexist at the insert boundary.
    nb_per_band_shard = (
        band_tile // p_band if stream_tiles
        else (
            padded_axis(
                nb_total, p_band,
                name="centroid bulk band carrier").carrier
            // p_band)
    )
    nb_padded_global = (
        band_tile if stream_tiles else nb_per_band_shard * p_band
    )
    if not stream_tiles:
        nb_accum = nb_padded_global
    n_x = int(mesh_xy.shape['x']) if 'x' in mesh_xy.axis_names else 1
    n_y = int(mesh_xy.shape['y']) if 'y' in mesh_xy.axis_names else 1
    gflat_local_bytes = (
        k_tile * nb_per_band_shard * nspinor * int(loader.ngkmax) * 16
    )
    # A k=1 parent/star schedule retains one raw file-spinor parent, its
    # integer G row, and the current physical star's FFT gather indices.
    # It is bounded by the symmetry-group order, not nk; these carriers coexist
    # at the FFT boundary
    # and therefore belong in the refusal model.  In 4c mode the unfolded 2c
    # child also coexists during the post-unfold lift, so price that
    # short-lived carrier as well.
    parent_stream_extra_bytes = 0
    if parent_stream_active:
        one_raw_2c_local_bytes = (
            nb_per_band_shard * int(loader.nspinor)
            * int(loader.ngkmax) * 16
        )
        parent_stream_extra_bytes = one_raw_2c_local_bytes * (
            2 if bispinor else 1)
        parent_stream_extra_bytes += int(loader.ngkmax) * 3 * 4
        # One-child FFT-index construction is a functional scatter. Price one
        # star of outputs plus a deliberately conservative live temporary set:
        # rotated
        # G/components/cells/mask/update indices and a scatter output copy.
        # All terms remain bounded by one symmetry star, never O(nk).
        parent_stream_extra_bytes += (
            int(loader.ngkmax) * 40
            + max_parent_star * int(loader.ngkmax) * 4
            + int(loader.ngkmax) * 4)
        if bispinor:
            # The fused child-G transform/kinetic-balance lift needs one
            # float64 Cartesian momentum row. It is device-local and never
            # enters the loader's host full-k G cache.
            parent_stream_extra_bytes += int(loader.ngkmax) * 3 * 8
    from runtime.padding import padded_axis
    mu_x_local = padded_axis(
        n_rmu_padded, n_x,
        name="centroid X-shard memory carrier").carrier // n_x
    mu_y_local = padded_axis(
        n_rmu_padded, n_y,
        name="centroid Y-shard memory carrier").carrier // n_y
    face_mu_local = (
        padded_axis(n_rmu_padded, n_x * n_y,
                    name="centroid flat-mesh memory carrier").carrier // (n_x * n_y)
        if cand_faces else mu_x_local + mu_y_local)
    output_local_bytes = (
        nk_accum * nb_accum * nspinor * 16 * face_mu_local
    )
    if return_parents:
        output_local_bytes += (
            int(loader.nkpts) * nb_accum * nspinor * 16 * face_mu_local
        )
    tile_band_output_local_bytes = 0
    tile_face_local_bytes = 0
    if stream_tiles:
        tile_band_output_local_bytes = (
            k_tile * nb_per_band_shard * nspinor * n_rmu * 16
        )
        tile_face_local_bytes = (
            k_tile * band_tile * nspinor * 16 * face_mu_local
        )
    # A caller-provided G-flat tensor is already allocated; only price it
    # here when this call will allocate it.
    # Every loader unfold has a request-local c128 nonsymmorphic phase
    # temporary.  Parent streaming generates it inside the device action from
    # the one cached integer G row above; other routes stage the same logical
    # rows.  Charge the maximum simultaneous rows alongside G-flat data.
    phase_rows = k_tile if stream_tiles else nk_tot
    request_phase_bytes = phase_rows * int(loader.ngkmax) * 16
    new_gflat_bytes = (
        gflat_local_bytes + parent_stream_extra_bytes + request_phase_bytes
        if psi_G_flat is None else 0
    )
    persistent_bytes = (
        new_gflat_bytes + output_local_bytes
        + tile_band_output_local_bytes + tile_face_local_bytes
    )
    return nb_per_band_shard, nb_accum, persistent_bytes


def _centroid_fft_scan_chunk(
        band_tile, domain, gpu_mem_bytes, k_tile, n_rtot, nb_per_band_shard, nspinor,
        peak_copies, persistent_bytes, return_parents, stream_tiles):
    """Size the FFT scan chunk from the fixed tile and the shapes.

    The fixed tile bounds scan workspace; the current agreed room beside
    resident fields can reduce it further. At least one row runs with the
    existing soft warning when the new persistent fields and that row do not fit.
    """
    from runtime.tiles import tile_units
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    device_budget_bytes()
    room = min(int(gpu_mem_bytes), memory.room(bucketed=False))
    min_scan_bytes = nspinor * n_rtot * 16 * peak_copies
    if room - persistent_bytes < min_scan_bytes:
        # G-flat tile or input + X/Y centroid outputs + one FFT scan row: a
        # smaller scan chunk cannot reduce this floor.
        memory.admit("centroid load (one FFT scan row)",
                     memory.priced(persistent_bytes + min_scan_bytes, "closed form"),
                     room, device=False)

    # Translate legacy hints (band_chunk_size, k_chunk_size) into the new
    # flat-row count.  In either arm the tile bound applies last.
    cs_budget = max(1, min(tile_units(min_scan_bytes, 1 << 62),
                           int((room - persistent_bytes) // min_scan_bytes)))
    if stream_tiles:
        cs_hint = k_tile * nb_per_band_shard
        cs = max(1, min(cs_hint, cs_budget))
    else:
        cs = cs_budget
    _LOG.debug(
        "[load_centroids planner] "
        f"persistent={persistent_bytes / 2**30:.2f}, "
        f"scan_tile_rows={cs_budget}, "
        f"peak_copies={peak_copies}, cs={cs}, "
        f"stream={'on' if stream_tiles else 'off'}, "
        f"k_domain={domain}, retain_parents={'yes' if return_parents else 'no'}, "
        f"k_tile={k_tile}, band_tile={band_tile}"
    )
    return cs


def _centroid_sampling_indices(
        domain, loader, mesh_xy, parent_groups, full_k_rows=None):
    """Produce the loader-owned FFT indices and matched k representatives."""
    # The one-k parent schedule builds each current-star child index from the
    # resident parent G row. Other streaming/bulk schedules retain the
    # established complete cached table.
    g_index_full = None
    request = domain if full_k_rows is None else full_k_rows
    if parent_groups is None:
        # This table belongs to one bounded k batch. Retaining every request
        # key would reconstruct O(nk_full * ngkmax) host/device state across
        # an otherwise streamed large-k calculation.
        g_index_full = loader.box_index_dev(
            k=request, mesh=mesh_xy, cache=False)
    # Use the k representatives paired with this loader's typed full-BZ map.
    kvecs_frac_full = loader.kvecs(k=request)
    return g_index_full, kvecs_frac_full


def _centroid_face_kernels(
        b_start, meta, mu_active_mask, n_rmu, n_rmu_padded, nb_total, out_X, out_Y,
        stage_X_4d, stage_Y_4d):
    """Produce the existing face reshards and logical-extent finalizer.

    ``out_X = None`` is the ``faces='cand'`` layout: ``out_Y`` is then
    ``P(None, None, None, ('y','x'))`` and the reshard returns the
    band-to-product move alone, ``(face, None)``: every rank keeps its own
    centroid block with every band, and neither the ``'y'`` gather nor the
    conjugate ``X`` face is formed.
    """
    from jax import shard_map
    from common.staged_reshard import _band_to_product_r_body
    mesh = out_Y.mesh
    p_x, p_y = int(mesh.shape['x']), int(mesh.shape['y'])
    band_owner = NamedSharding(mesh, band_sphere_spec())
    perm = [(x*p_y+y, y*p_x+x) for x in range(p_x) for y in range(p_y)
            if x*p_y+y != y*p_x+x]
    cand_only = out_X is None

    def _faces(a):
        product = _band_to_product_r_body(a, ('x', 'y'), (p_x, p_y))
        if cand_only:
            # P(None, None, None, ('y','x')): the move's own output layout.
            return product
        local_mu = int(product.shape[3])
        y = (jax.lax.all_gather(product, 'x', axis=3, tiled=True)
             if p_x > 1 else product)
        # Preserve a data dependency on the completed Y gather. Without the
        # barrier the optimizer can cancel slice(gather) and fork the chains.
        product = jax.lax.dynamic_slice_in_dim(
            jax.lax.optimization_barrier(y),
            jax.lax.axis_index('x') * local_mu, local_mu, axis=3)
        if perm:
            moved = jax.lax.ppermute(product, ('x', 'y'), perm)
            x, yy = jax.lax.axis_index('x'), jax.lax.axis_index('y')
            product = jnp.where(x*p_y+yy == yy*p_x+x, product, moved)
        x = (jax.lax.all_gather(product, 'y', axis=3, tiled=True)
             if p_y > 1 else product)
        return y, jnp.conj(x.transpose(0, 3, 1, 2))

    faces = shard_map(_faces, mesh=mesh, in_specs=(band_sphere_spec(),),
                      out_specs=(out_Y.spec if cand_only
                                 else (out_Y.spec, out_X.spec)),
                      check_vma=False)

    @partial(jax.jit, out_shardings=(out_Y if cand_only else (out_Y, out_X)))
    def _reshard_centroid_tile(psi_rmu_band):
        pad_cfg = ((0, 0), (0, 0), (0, 0), (0, n_rmu_padded - n_rmu))
        if mu_active_mask is not None:
            psi_rmu_band = jnp.where(
                jnp.asarray(mu_active_mask)[None, None, None, :],
                psi_rmu_band, jnp.zeros((), dtype=psi_rmu_band.dtype))
        psi_rmu_band = jax.lax.with_sharding_constraint(psi_rmu_band, band_owner)
        if n_rmu_padded > n_rmu:
            psi_rmu_band = jnp.pad(psi_rmu_band, pad_cfg)
        psi_rmu_band = jax.lax.with_sharding_constraint(psi_rmu_band, band_owner)
        return faces(psi_rmu_band)

    if cand_only:
        # The callers take a (Y, X) pair; the cand layout has no X face.
        _reshard_cand = _reshard_centroid_tile

        def _reshard_centroid_tile(psi_rmu_band):
            return _reshard_cand(psi_rmu_band), None

    if mu_active_mask is None:
        # These programs depend only on geometry. Recreating the jit wrapper
        # would repeat tracing, lowering and persistent-cache reads per call.
        # Packed masks stay request-local rather than entering a global cache.
        _reshard_centroid_tile = _cached_jit(
            'centroid_tile_reshard',
            (n_rmu, n_rmu_padded, stage_Y_4d, stage_X_4d, out_Y, out_X),
            lambda: _reshard_centroid_tile)

    nb_user_in_range = max(0, int(meta.b_id_4_user) - int(b_start))
    div_y_band = spec_divisor(mesh, out_Y.spec, axis=1)
    div_x_band = spec_divisor(mesh, out_X.spec, axis=2) if not cand_only else 1
    nb_slice_y = (
        nb_total if (div_y_band <= 1 or nb_total % div_y_band == 0)
        else -(-nb_total // div_y_band) * div_y_band
    )
    nb_slice_x = (
        nb_total if (div_x_band <= 1 or nb_total % div_x_band == 0)
        else -(-nb_total // div_x_band) * div_x_band
    )
    if nb_slice_y != nb_total or nb_slice_x != nb_total:
        from common.log import message as _log_msg
        _LOG.warning(
            "_finish_faces: logical nb_total=%d is not divisible by face band "
            "sharding divisor (Y=%d, X=%d); keeping mesh-padded band carrier "
            "(Y=%d, X=%d) with zeroed pad rows to avoid IndivisibleError.",
            nb_total, div_y_band, div_x_band, nb_slice_y, nb_slice_x,
            extra=_log_msg(
                "band_carrier_mesh_padded",
                kind="NOTE",
                found=("band carrier", f"nb_total={nb_total}, padded Y={nb_slice_y}, X={nb_slice_x}"),
            ),
        )

    def _shape_divisible_for(shape, sharding) -> bool:
        for ax in range(len(shape)):
            d = spec_divisor(sharding.mesh, sharding.spec, axis=ax)
            if d > 1 and int(shape[ax]) % d != 0:
                return False
        return True

    def _finish_faces(psi_rmu_all, psi_rmuT_all, nk_result):
        # Remove fixed-shape stream/loader pad rows before returning the
        # public logical k and band extents (preserving mesh divisibility
        # whenever a face shards the band axis).
        nk_result = int(nk_result)
        if int(psi_rmu_all.shape[0]) > nk_result:
            psi_rmu_all = psi_rmu_all[:nk_result]
            if not cand_only:
                psi_rmuT_all = psi_rmuT_all[:nk_result]
        if int(psi_rmu_all.shape[1]) > nb_slice_y:
            psi_rmu_all = psi_rmu_all[:, :nb_slice_y, :, :]
        if not cand_only and int(psi_rmuT_all.shape[2]) > nb_slice_x:
            psi_rmuT_all = psi_rmuT_all[:, :, :nb_slice_x, :]
        # A matching concrete face needs no copy; slices still reshard when needed.
        from distrib_la import ensure_sharding
        if _shape_divisible_for(psi_rmu_all.shape, out_Y):
            psi_rmu_all = ensure_sharding(psi_rmu_all, out_Y)
        if not cand_only and _shape_divisible_for(psi_rmuT_all.shape, out_X):
            psi_rmuT_all = ensure_sharding(psi_rmuT_all, out_X)

        # Zero user-band-pad rows and any retained mesh-pad rows past nb_total.
        zero_lo = min(nb_user_in_range, nb_total)
        nb_cur_y = int(psi_rmu_all.shape[1])
        if zero_lo < nb_cur_y:
            zero_y = jnp.zeros_like(
                psi_rmu_all[:, zero_lo:nb_cur_y, :, :])
            psi_rmu_all = psi_rmu_all.at[
                :, zero_lo:nb_cur_y, :, :].set(zero_y)
        if not cand_only:
            nb_cur_x = int(psi_rmuT_all.shape[2])
            if zero_lo < nb_cur_x:
                zero_x = jnp.zeros_like(
                    psi_rmuT_all[:, :, zero_lo:nb_cur_x, :])
                psi_rmuT_all = psi_rmuT_all.at[
                    :, :, zero_lo:nb_cur_x, :].set(zero_x)
        return psi_rmu_all, psi_rmuT_all
    _finish_faces = _cached_jit('centroid_finish_body',
        (nb_total, nb_slice_y, nb_slice_x, nb_user_in_range, out_Y, out_X),
        lambda: _finish_faces)
    return _reshard_centroid_tile, _finish_faces


def _centroid_stream_kernels(
        _reshard_centroid_tile, centroid_idx_np, cs, loader, mesh_xy, meta, n_rmu_padded,
        nb_accum, nk_accum, nspinor, out_X, out_Y):
    """Produce the existing donated tile-insertion and sampling kernels.

    ``out_X = None`` (``faces='cand'``) keeps one accumulator; the pair
    contract stays, with ``None`` in the ``X`` slot.
    """
    from common import timing
    nk_parent = int(loader.nkpts)
    if out_X is None:
        _zero_faces, _zero_parent_faces, _insert_tile = _centroid_cand_kernels(
            _reshard_centroid_tile, meta, n_rmu_padded, nb_accum, nk_accum,
            nk_parent, nspinor, out_Y)
    else:
        _zero_faces, _zero_parent_faces, _insert_tile = _centroid_xy_kernels(
            _reshard_centroid_tile, meta, n_rmu_padded, nb_accum, nk_accum,
            nk_parent, nspinor, out_X, out_Y)

    def _sample_and_insert_one(
            acc_y, acc_x, psi_G_one, g_index_one, output_row, b_rel,
            kvecs_one, *, sphere_tx=None):
        kvecs_one = jnp.asarray(kvecs_one).reshape(1, 3)
        with timing.section("load_centroids.gflat_to_rmu"):
            psi_rmu_band = gflat_to_rmu(
                psi_G_one, g_index_one, centroid_idx_np,
                mesh=mesh_xy, fft_grid=meta.fft_grid,
                kvecs_frac=kvecs_one, norm="ortho", chunk_size=cs,
                sphere_tx=sphere_tx)
        del kvecs_one

        with timing.section("load_centroids.reshard_insert"):
            acc_y, acc_x = _insert_tile(
                acc_y, acc_x, psi_rmu_band,
                jnp.int32(output_row), jnp.int32(b_rel),
                valid_k=1,
                valid_b=min(int(psi_G_one.shape[1]), nb_accum - b_rel))
        del psi_rmu_band
        return acc_y, acc_x
    return _zero_faces, _zero_parent_faces, _insert_tile, _sample_and_insert_one


def _masked_insert_kb(acc, tile, k0, b0, valid_k, valid_b, *, b_axis: int):
    """Insert ``tile[:valid_k, :valid_b]`` at ``(k0, b0)`` with traced int32 extents.

    Clamps the ``dynamic_update_slice`` start inside ``acc`` and merges against
    existing rows via a traced mask, so terminal k/band tiles share ONE compiled
    executable with full tiles without overwriting already-written rows.
    """
    nk_a, nb_a = int(acc.shape[0]), int(acc.shape[b_axis])
    tk = min(int(tile.shape[0]), nk_a)
    tb = min(int(tile.shape[b_axis]), nb_a)
    if tk < int(tile.shape[0]):
        tile = jax.lax.slice_in_dim(tile, 0, tk, axis=0)
    if tb < int(tile.shape[b_axis]):
        tile = jax.lax.slice_in_dim(tile, 0, tb, axis=b_axis)
    zero = jnp.int32(0)
    k_c = jnp.minimum(k0, jnp.int32(nk_a - tk))
    b_c = jnp.minimum(b0, jnp.int32(nb_a - tb))
    dk, db = k0 - k_c, b0 - b_c
    starts = (k_c, b_c, zero, zero) if b_axis == 1 else (k_c, zero, b_c, zero)
    old = jax.lax.dynamic_slice(acc, starts, tile.shape)
    ik = jnp.arange(tk, dtype=jnp.int32)
    ib = jnp.arange(tb, dtype=jnp.int32)
    shifted = jnp.take(
        jnp.take(tile, jnp.clip(ik - dk, 0, tk - 1), axis=0),
        jnp.clip(ib - db, 0, tb - 1), axis=b_axis)
    mk = (ik >= dk) & (ik < dk + valid_k)
    mb = (ib >= db) & (ib < db + valid_b)
    mask = (mk[:, None, None, None] & mb[None, :, None, None]
            if b_axis == 1 else mk[:, None, None, None] & mb[None, None, :, None])
    return jax.lax.dynamic_update_slice(acc, jnp.where(mask, shifted, old), starts)


def _centroid_cand_kernels(
        _reshard_centroid_tile, meta, n_rmu_padded, nb_accum, nk_accum, nk_parent,
        nspinor, out_Y):
    """The ``faces='cand'`` zero and donated insertion kernels (one accumulator).

    Same contract as :func:`_centroid_xy_kernels` with ``None`` in every
    ``X`` slot: ``_zero_faces() -> (acc, None)`` and
    ``_insert_tile(acc, None, tile, k0, b0, *, valid_k, valid_b) -> (acc, None)``.
    """
    @partial(jax.jit, out_shardings=out_Y)
    def _zero_face():
        return jnp.zeros((nk_accum, nb_accum, nspinor, n_rmu_padded),
                         dtype=jnp.complex128)

    @partial(jax.jit, out_shardings=out_Y)
    def _zero_parent_face():
        return jnp.zeros((nk_parent, nb_accum, nspinor, n_rmu_padded),
                         dtype=jnp.complex128)

    @partial(jax.jit, donate_argnums=(0,), out_shardings=(out_Y, None))
    def _insert_one(acc_y, acc_x, psi_rmu_band, k0, b0, *, valid_k, valid_b):
        del acc_x
        vk = jnp.asarray(valid_k, dtype=jnp.int32)
        vb = jnp.asarray(valid_b, dtype=jnp.int32)
        tile_y, _ = _reshard_centroid_tile(psi_rmu_band)
        return _masked_insert_kb(acc_y, tile_y, k0, b0, vk, vb, b_axis=1), None

    zero_key = (nb_accum, nspinor, n_rmu_padded, out_Y, None)
    _zero_face = _cached_jit(
        'centroid_zero_faces', (nk_accum, *zero_key), lambda: _zero_face)
    _zero_parent_face = _cached_jit(
        'centroid_zero_parent_faces', (nk_parent, *zero_key), lambda: _zero_parent_face)
    if getattr(meta, 'mu_basis', None) is None:
        _insert_one = _cached_jit(
            'centroid_insert_tile', (_reshard_centroid_tile, out_Y, None),
            lambda: _insert_one)

    return (lambda: (_zero_face(), None), lambda: (_zero_parent_face(), None),
            _insert_one)


def _centroid_xy_kernels(
        _reshard_centroid_tile, meta, n_rmu_padded, nb_accum, nk_accum, nk_parent,
        nspinor, out_X, out_Y):
    """The ``Y``/``X`` face zero and donated insertion kernels."""
    @partial(jax.jit, out_shardings=(out_Y, out_X))
    def _zero_faces():
        return (
            jnp.zeros(
                (nk_accum, nb_accum, nspinor, n_rmu_padded),
                dtype=jnp.complex128),
            jnp.zeros(
                (nk_accum, n_rmu_padded, nb_accum, nspinor),
                dtype=jnp.complex128),
        )

    @partial(jax.jit, out_shardings=(out_Y, out_X))
    def _zero_parent_faces():
        return (
            jnp.zeros(
                (nk_parent, nb_accum, nspinor, n_rmu_padded),
                dtype=jnp.complex128),
            jnp.zeros(
                (nk_parent, n_rmu_padded, nb_accum, nspinor),
                dtype=jnp.complex128),
        )

    @partial(jax.jit, donate_argnums=(0, 1), out_shardings=(out_Y, out_X))
    def _insert_pair(acc_y, acc_x, psi_rmu_band, k0, b0, *, valid_k, valid_b):
        vk = jnp.asarray(valid_k, dtype=jnp.int32)
        vb = jnp.asarray(valid_b, dtype=jnp.int32)
        tile_y, tile_x = _reshard_centroid_tile(psi_rmu_band)
        acc_y = _masked_insert_kb(acc_y, tile_y, k0, b0, vk, vb, b_axis=1)
        acc_x = _masked_insert_kb(acc_x, tile_x, k0, b0, vk, vb, b_axis=2)
        return acc_y, acc_x

    # Zero programs capture only integer extents and output shardings, never
    # a loader, Meta, centroid coordinates or a packed active mask.
    zero_key = (nb_accum, nspinor, n_rmu_padded, out_Y, out_X)
    _zero_faces = _cached_jit(
        'centroid_zero_faces', (nk_accum, *zero_key), lambda: _zero_faces)
    _zero_parent_faces = _cached_jit(
        'centroid_zero_parent_faces', (nk_parent, *zero_key), lambda: _zero_parent_faces)
    if getattr(meta, 'mu_basis', None) is None:
        _insert_pair = _cached_jit(
            'centroid_insert_tile', (_reshard_centroid_tile, out_Y, out_X),
            lambda: _insert_pair)

    return _zero_faces, _zero_parent_faces, _insert_pair


def _sample_centroid_parent_groups(
        _sample_and_insert_one, b_start, band_tile, bispinor, bispinor_lift,
        kvecs_frac_full, kvecs_parent, loader, mesh_xy, nb_total, parent_groups,
        psi_parent_x, psi_parent_y, psi_rmuT_all, psi_rmu_all, return_parents, sharding_load,
        fft_grid=None):
    """Produce centroid faces by streaming each raw parent and its children."""
    from common import timing
    from wfn_loader import IBZRows
    # Keep each parent's integer G row resident across all of its
    # band tiles and children.  This avoids rebuilding or transferring
    # an ngk-sized phase row per child while retaining the established
    # one-full-k transform/IFFT workspace. Every group, including a
    # singleton, uses the same raw-parent path. Its star of child
    # indices is reused across band tiles, then released before the
    # next parent, so neither G vectors nor indices accumulate with nk.
    running_tx = None
    for parent, full_children in parent_groups:
        with timing.section("load_centroids.parent_box_indices"):
            parent_index = (
                loader.ibz_box_index_one_dev(int(parent))
                if return_parents else None)
            child_indices = [
                (int(child), loader.full_k_box_index_one_dev(
                    int(child)))
                for child in full_children
            ]
            ready_indices = tuple(
                index for _, index in child_indices)
            if parent_index is not None:
                ready_indices += (parent_index,)
            jax.block_until_ready(ready_indices)
            if fft_grid is not None:
                star_txs = [CompactSphereTransform.from_box_index(idx, fft_grid)
                            for idx in ready_indices]
                running_tx = CompactSphereTransform.union(running_tx, *star_txs)
        for b_rel in range(0, nb_total, band_tile):
            b_hi_rel = min(b_rel + band_tile, nb_total)
            band_window = (b_start + b_rel, b_start + b_hi_rel)
            with timing.section("load_centroids.loader_load"):
                parent_psi = load_psi_gflat_padded(
                    loader, band_window, mesh_xy=mesh_xy,
                    bispinor=False, pad_to=band_tile,
                    k=IBZRows((int(parent),)),
                    sharding=sharding_load,
                    bispinor_lift=None)
                # A terminal band tile can lie wholly beyond mnband.
                if parent_psi is None:
                    continue
                jax.block_until_ready(parent_psi)

            if return_parents:
                retained_parent = parent_psi
                if bispinor:
                    retained_parent = load_psi_gflat_padded(
                        loader, band_window, mesh_xy=mesh_xy,
                        bispinor=True, pad_to=band_tile,
                        k=IBZRows((int(parent),)),
                        sharding=sharding_load,
                        bispinor_lift=bispinor_lift)
                psi_parent_y, psi_parent_x = _sample_and_insert_one(
                    psi_parent_y, psi_parent_x, retained_parent,
                    parent_index, int(parent), b_rel,
                    kvecs_parent[int(parent)], sphere_tx=running_tx)
                del retained_parent

            pending = None
            for child, g_index_one in child_indices:
                with timing.section("load_centroids.parent_unfold"):
                    psi_G_tile = loader.unfold_parent_to_full_k(
                        parent_psi, parent=int(parent), full_k=child,
                        bispinor=bispinor,
                        bispinor_lift=bispinor_lift)
                if pending is not None:
                    jax.block_until_ready(pending)
                psi_rmu_all, psi_rmuT_all = _sample_and_insert_one(
                    psi_rmu_all, psi_rmuT_all, psi_G_tile, g_index_one,
                    child, b_rel, kvecs_frac_full[child], sphere_tx=running_tx)
                pending = (psi_rmu_all, psi_rmuT_all)
                del psi_G_tile
            if pending is not None:
                jax.block_until_ready(pending)
            if return_parents:
                jax.block_until_ready((psi_parent_y, psi_parent_x))
            del parent_psi
        del child_indices
    return psi_rmu_all, psi_rmuT_all, psi_parent_y, psi_parent_x


def _sample_centroid_domain_tiles(
        _insert_tile, b_start, band_tile, bispinor, bispinor_lift, centroid_idx_np, cs,
        domain, g_index_full, k_tile, kvecs_frac_full, loader, mesh_xy, meta, nb_total,
        nk_tot, psi_rmuT_all, psi_rmu_all, sharding_load, full_k_rows=None):
    """Produce centroid faces by streaming the existing band and k tiles."""
    from common import timing
    from wfn_loader import IBZRows
    union_tx = CompactSphereTransform.from_box_index(g_index_full, meta.fft_grid)
    pending = None
    for b_rel in range(0, nb_total, band_tile):
        b_hi_rel = min(b_rel + band_tile, nb_total)
        band_window = (b_start + b_rel, b_start + b_hi_rel)

        for k0 in range(0, nk_tot, k_tile):
            k1 = min(k0 + k_tile, nk_tot)
            k_ids = (list(range(k0, k1)) if full_k_rows is None
                     else list(full_k_rows[k0:k1]))
            with timing.section("load_centroids.loader_load"):
                psi_G_tile = load_psi_gflat_padded(
                    loader, band_window, mesh_xy=mesh_xy,
                    bispinor=bispinor, pad_to=band_tile,
                    k=(k_ids if domain == "full_bz"
                       else IBZRows(tuple(k_ids))),
                    sharding=sharding_load,
                    bispinor_lift=bispinor_lift)
                # A terminal band tile can lie wholly beyond mnband
                # when Meta rounded the user's logical edge to the
                # mesh.  The accumulator is already exact zero there.
                if psi_G_tile is None:
                    continue
                psi_G_tile = pad_axis(
                    psi_G_tile, k_tile, axis=0).array

            g_index_tile = pad_axis(
                g_index_full[k0:k1], k_tile, axis=0).array
            kvecs_tile = pad_axis(
                jnp.asarray(kvecs_frac_full[k0:k1]),
                k_tile, axis=0).array
            with timing.section("load_centroids.gflat_to_rmu"):
                psi_rmu_band = gflat_to_rmu(
                    psi_G_tile, g_index_tile, centroid_idx_np,
                    mesh=mesh_xy, fft_grid=meta.fft_grid,
                    kvecs_frac=kvecs_tile, norm="ortho",
                    chunk_size=cs, sphere_tx=union_tx)
            del psi_G_tile, g_index_tile, kvecs_tile

            if pending is not None:
                jax.block_until_ready(pending)
            with timing.section("load_centroids.reshard_insert"):
                psi_rmu_all, psi_rmuT_all = _insert_tile(
                    psi_rmu_all, psi_rmuT_all, psi_rmu_band,
                    jnp.int32(k0), jnp.int32(b_rel),
                    valid_k=k1-k0, valid_b=b_hi_rel-b_rel)
                pending = (psi_rmu_all, psi_rmuT_all)
            del psi_rmu_band
    if pending is not None:
        jax.block_until_ready(pending)
    return psi_rmu_all, psi_rmuT_all


def _load_streamed_centroid_faces(
        _finish_faces, _reshard_centroid_tile, b_start, band_tile, bispinor, bispinor_lift,
        centroid_idx_np, cs, domain, g_index_full, k_tile, kvecs_frac_full, loader, mesh_xy,
        meta, n_rmu_padded, nb_accum, nb_total, nk_accum, nk_tot, nspinor, out_X, out_Y,
        parent_groups, return_parents, sharding_load, full_k_rows=None):
    """Produce logical centroid faces through the existing streamed loader."""
    (_zero_faces, _zero_parent_faces, _insert_tile, _sample_and_insert_one) = _centroid_stream_kernels(
        _reshard_centroid_tile, centroid_idx_np, cs, loader, mesh_xy, meta, n_rmu_padded,
        nb_accum, nk_accum, nspinor, out_X, out_Y)
    kvecs_parent = None
    psi_rmu_all, psi_rmuT_all = _zero_faces()
    psi_parent_y = psi_parent_x = None
    if return_parents:
        psi_parent_y, psi_parent_x = _zero_parent_faces()
        kvecs_parent = loader.kvecs(k="ibz")
    if parent_groups is not None:
        (psi_rmu_all, psi_rmuT_all, psi_parent_y, psi_parent_x) = _sample_centroid_parent_groups(
            _sample_and_insert_one, b_start, band_tile, bispinor, bispinor_lift, kvecs_frac_full,
            kvecs_parent, loader, mesh_xy, nb_total, parent_groups, psi_parent_x, psi_parent_y,
            psi_rmuT_all, psi_rmu_all, return_parents, sharding_load, fft_grid=meta.fft_grid)
    else:
        (psi_rmu_all, psi_rmuT_all) = _sample_centroid_domain_tiles(
            _insert_tile, b_start, band_tile, bispinor, bispinor_lift, centroid_idx_np, cs, domain,
            g_index_full, k_tile, kvecs_frac_full, loader, mesh_xy, meta, nb_total, nk_tot,
            psi_rmuT_all, psi_rmu_all, sharding_load, full_k_rows)
    gc.collect()
    full_faces = _finish_centroid_faces(
        _finish_faces, (psi_rmu_all, psi_rmuT_all), nk_tot, donate=True)
    del psi_rmu_all, psi_rmuT_all
    if not return_parents:
        return full_faces
    parent_faces = _finish_centroid_faces(
        _finish_faces, (psi_parent_y, psi_parent_x), int(loader.nkpts), donate=True)
    del psi_parent_y, psi_parent_x
    return (*full_faces, *parent_faces)


def _load_bulk_centroid_faces(
        _finish_faces, _reshard_centroid_tile, b_end, b_start, bispinor, bispinor_lift,
        centroid_idx_np, cs, domain, g_index_full, kvecs_frac_full, loader, mesh_xy, meta,
        nk_tot, psi_G_flat, sharding_load):
    """Produce logical centroid faces from the existing bulk G-flat carrier."""
    from common import timing
    # Pull all (nk_tot, nb_padded, ns, ngkmax) ψ(G-flat) onto device in
    # one collective load.  The G-flat tensor is small relative to the
    # FFT box (n_rmu << n_rtot, ngkmax << n_rtot too once the G-sphere
    # cutoff is applied) so a single-shot load fits comfortably even at
    # CrI3 6×6 80 Ry scale (~50 GB total / mesh.size).  The band-pad
    # padding happens inside ``loader.load`` so ``nb_padded`` is the
    # mesh-aligned extent expected by ``gflat_to_rmu``.
    #
    # Past-mnband zero-pad (the contract promised by Meta docstring at
    # ``common/meta.py:100-117``): ``b_id_4 = _round_up(b_id_4_user,
    # world_size)`` may exceed the file's ``mnband`` whenever
    # ``world_size`` rounds the user's band count past the file extent
    # (CrI3 6×6 30Ry SOC: mnband=86, world_size=16 ⇒ b_id_4=96).
    # ``WfnLoader.load`` validates ``b_hi <= self.nbands`` at
    # ``file_io/wfn_loader.py:678``; without the cap below every rank
    # raises at module init.  Cap the loader call at ``loader.nbands``
    # and zero-pad the band axis up to ``nb_total = b_end - b_start``,
    # preserving the (None, ('x','y'), None, None) sharding.  The pad
    # rows are physically zero — same contract the user-band-pad zero
    # block below applies to the (b_id_4_user, b_id_4) slots.
    # ``psi_G_flat`` may arrive pre-loaded from the caller (htransform
    # loads ONE window that serves both this centroid sample and the
    # r-streaming sweep); otherwise pull it via the shared helper.
    if psi_G_flat is None:
        with timing.section("load_centroids.loader_load"):
            psi_G_flat = load_psi_gflat_padded(
                loader, (b_start, b_end), mesh_xy=mesh_xy,
                bispinor=bispinor, k=domain, sharding=sharding_load,
                bispinor_lift=bispinor_lift)
            if psi_G_flat is None:
                raise ValueError(
                    f"load_centroids_band_chunked: band window "
                    f"({b_start}, {b_end}) lies entirely past the file's "
                    f"band extent ({int(loader.nbands)})")
            jax.block_until_ready(psi_G_flat)
    # One shard_map + scan: full (nk, nb_padded) extent, centroid
    # samples emitted band-sharded.  FFT box exists once at scan-body
    # scope and is per-rank-local (mesh.size× smaller than the legacy
    # unsharded transient).
    with timing.section("load_centroids.gflat_to_rmu"):
        union_tx = CompactSphereTransform.from_box_index(g_index_full, meta.fft_grid)
        psi_rmu_band = gflat_to_rmu(
            psi_G_flat, g_index_full, centroid_idx_np,
            mesh=mesh_xy, fft_grid=meta.fft_grid,
            kvecs_frac=jnp.asarray(kvecs_frac_full),
            norm="ortho", chunk_size=cs, sphere_tx=union_tx)
        jax.block_until_ready(psi_rmu_band)
    del psi_G_flat

    # One shared, data-dependent band→product-μ→Y-face→X-face chain.
    # The explicit product-order permutation keeps rectangular meshes local;
    # GSPMD no longer chooses independent face chains or a full ψ replica.
    # Attribution barrier: the process-local WfnLoader work above this line
    # does not synchronize processes, so the first collective inside
    # ``_reshard_centroid_tile`` absorbs ALL process skew accumulated since
    # launch
    # (cold-start import/startup skew).  Measured: the identical
    # 606c/P=80 cell pair in job 7876541 recorded reshard = 92.6 s on
    # the allocation's first (cold) srun vs 0.55 s on the third run on
    # the SAME nodes with the same 433 compiles — the 92 s was never
    # data movement.  This named barrier charges the skew to its own
    # row so ``load_centroids.reshard`` reports the collective itself.
    with timing.section("load_centroids.pre_reshard_sync"):
        from common.collectives import barrier as _sync_barrier
        _sync_barrier("load_centroids_pre_reshard")

    with timing.section("load_centroids.reshard"):
        psi_rmu_all, psi_rmuT_all = _reshard_centroid_tile(psi_rmu_band)
        jax.block_until_ready(psi_rmuT_all)
    del psi_rmu_band
    gc.collect()
    return _finish_centroid_faces(
        _finish_faces, (psi_rmu_all, psi_rmuT_all), nk_tot, donate=True)


def load_centroids_band_chunked(
    wfn,
    sym,
    meta: "Meta",
    centroid_indices: jax.Array,
    bispinor: bool,
    mesh_xy: Mesh,
    band_range: tuple[int, int],
    band_chunk_size: int = 64,
    k_chunk_size: int | None = None,
    *,
    psi_G_flat: jax.Array | None = None,
    bispinor_lift: str | None = None,
    k_domain: str = "full_bz",
    return_ibz_parents: bool = False,
    full_k_rows=None,
    faces: str = "xy",
) -> tuple[jax.Array, ...]:
    """Produce centroid faces from bounded WFN tiles; see docs/architecture/zeta_fit_face_psi_cct.md.

    ``faces='xy'`` (default) returns the ``(Y, X)`` pair: ``Y (nk, nb, ns,
    mu)`` at ``P(None, None, None, 'y')`` and the conjugate ``X (nk, mu, nb,
    ns)`` at ``P(None, 'x', None, None)``.  ``faces='cand'`` returns one
    array ``(nk, nb, ns, mu)`` at ``P(None, None, None, ('y','x'))``: the
    band-to-product move alone, every rank holding its own centroid block
    with every band, ``2 sqrt(P)`` times smaller per rank than the pair
    (the candidate sketch of ``centroid.sketch_select``).
    """
    faces = str(faces).strip().lower()
    if faces not in ("xy", "cand"):
        raise ValueError(f"load_centroids_band_chunked: faces must be 'xy' or 'cand'; got {faces!r}")
    if getattr(meta, 'mu_basis', None) is not None:
        # The box gather samples FFT-box cells; rows of another lattice go
        # through the face kernel (common.psi_G_store.load_parent_psi_G).
        from file_io.centroids import refuse_lattice_rows
        refuse_lattice_rows(meta.mu_basis.lattice, meta.fft_grid,
                            "the FFT-box centroid gather (load_centroids_band_chunked)")
    if faces == "cand" and return_ibz_parents:
        raise ValueError("load_centroids_band_chunked: faces='cand' returns no IBZ parent faces")
    (b_start, b_end, nb_total, domain, return_parents, nk_tot, nspinor, mu_basis, mu_active_mask, n_rmu, centroid_idx_np, n_rtot) = _centroid_sampling_geometry(
        band_range, centroid_indices, k_domain, meta, psi_G_flat, return_ibz_parents, sym, wfn)
    if full_k_rows is not None:
        if domain != "full_bz" or return_parents or psi_G_flat is not None:
            raise ValueError(
                "full_k_rows requires the full-BZ loader stream without "
                "a reused G carrier or retained IBZ parents")
        # The loader owns row validity and duplicate detection. This is a
        # selection of physical rows, never a changed lattice/k-grid proxy.
        wfn.full_k_parent_groups(full_k_rows)
        full_k_rows = tuple(int(k) for k in full_k_rows)
        if not full_k_rows:
            raise ValueError("full_k_rows cannot be empty")
        nk_tot = len(full_k_rows)
        k_chunk_size = min(nk_tot, max(1, int(k_chunk_size or nk_tot)))
    (sharding_load, p_band, peak_copies, gpu_mem_bytes, out_Y, out_X, stage_Y_4d, stage_X_4d, n_rmu_padded, loader) = _centroid_sampling_shardings(
        mesh_xy, meta, mu_basis, n_rmu, wfn)
    if faces == "cand":
        out_Y = NamedSharding(mesh_xy, P(None, None, None, ('y', 'x')))
        out_X = None
    (stream_tiles, k_tile, band_tile, nk_accum, nb_accum, parent_groups, parent_stream_active, max_parent_star) = _centroid_stream_geometry(
        band_chunk_size, domain, k_chunk_size, loader, nb_total, nk_tot, p_band, psi_G_flat,
        return_parents, full_k_rows)
    (nb_per_band_shard, nb_accum, persistent_bytes) = _centroid_resident_bytes(
        band_tile, bispinor, k_tile, loader, max_parent_star, mesh_xy, n_rmu, n_rmu_padded,
        n_rtot, nb_accum, nb_total, nk_accum, nk_tot, nspinor, p_band, parent_stream_active,
        psi_G_flat, return_parents, stream_tiles, cand_faces=(faces == "cand"))
    (cs) = _centroid_fft_scan_chunk(
        band_tile, domain, gpu_mem_bytes, k_tile, n_rtot, nb_per_band_shard, nspinor,
        peak_copies, persistent_bytes, return_parents, stream_tiles)
    (g_index_full, kvecs_frac_full) = _centroid_sampling_indices(
        domain, loader, mesh_xy, parent_groups, full_k_rows)
    (_reshard_centroid_tile, _finish_faces) = _centroid_face_kernels(
        b_start, meta, mu_active_mask, n_rmu, n_rmu_padded, nb_total, out_X, out_Y, stage_X_4d,
        stage_Y_4d)
    if b_start >= int(loader.nbands):
        raise ValueError(
            "load_centroids_band_chunked: band window "
            f"({b_start}, {b_end}) lies entirely past the file's "
            f"band extent ({int(loader.nbands)})")
    if stream_tiles:
        result = _load_streamed_centroid_faces(
            _finish_faces, _reshard_centroid_tile, b_start, band_tile, bispinor, bispinor_lift,
            centroid_idx_np, cs, domain, g_index_full, k_tile, kvecs_frac_full, loader, mesh_xy,
            meta, n_rmu_padded, nb_accum, nb_total, nk_accum, nk_tot, nspinor, out_X, out_Y,
            parent_groups, return_parents, sharding_load, full_k_rows)
    else:
        result = _load_bulk_centroid_faces(
            _finish_faces, _reshard_centroid_tile, b_end, b_start, bispinor, bispinor_lift,
            centroid_idx_np, cs, domain, g_index_full, kvecs_frac_full, loader, mesh_xy, meta,
            nk_tot, psi_G_flat, sharding_load)
    return result[0] if faces == "cand" else result
