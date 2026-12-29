"""Canonical owner of 3D wavefunction G-sphere <-> FFT-box & off-grid transforms.

``SphereBoxPlan`` centralizes the entire plane-wave sphere transform stack in one
L3 module (re-exported from :mod:`common.fft_helpers`):

* Tight per-axis G-sphere bounding-box supports (``from_box_index``, ``from_gvecs``,
  ``from_gvecs_3d``, ``from_supports``, ``union``, ``full``).
* Zero-sentinel gather scatter (``scatter_to_compact``, ``scatter_gvecs``) and
  masked gather (``gather_from_compact``, ``gather_gvecs``) — NEVER complex
  ``.at[...].add`` (measured 14,600x slower on XLA/GPU).
* Pruned ``LocalFourierPlan`` CUDA/ROCm FFI on ``complex128`` with automatic
  XLA ``local_(i)fftn3`` fallback on ``complex64`` / CPU / explicit ``force_xla``.
* Canonical round-trip real-space operator ``apply_realspace_op`` (used by
  ``mtxel_sweep``, ``gw.hartree``, ``psp.dft_operators``, ``psp.h_dft``).
* Unified point evaluation ``to_points``: on-grid (``lattice == fft_grid``) via
  pruned 3D IFFT + centroid gather + separable Bloch phase; off-grid
  (``lattice != fft_grid`` or fractional ``u_frac``) via oversampled pruned
  3D IFFT + Barnett ES Type-2 NUFFT (:mod:`centroid.es_nufft`).
"""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
import math
from typing import Callable, Sequence
import weakref

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np


__all__ = [
    "SphereBoxPlan",
    "sphere_plan_context",
    "active_sphere_plan",
    "make_plane_fft_plan",
    "_sphere_inverse",
    "_flat_box_indices",
    "_gather_box",
    "_box_kernel",
]


# Module-level caches hold ONLY pure Python/NumPy descriptors or compiled JIT
# callables (never device arrays).
_SPHERE_PLAN_BY_ID: dict = {}
_FULL_PLAN_CACHE: dict[tuple[int, int, int], "SphereBoxPlan"] = {}
_MASK_JIT_CACHE: dict = {}
_ACTIVE_SPHERE_PLAN: ContextVar["SphereBoxPlan | None"] = ContextVar(
    "lorrax_active_sphere_plan", default=None)


# Off-grid from_points direct tiled separable-phase GEMM crossover bounds.
# Below these thresholds, tiled exact DFT GEMM (<= 64 MiB scratch, zero atomics,
# zero oversampled 3D FFTs) beats Barnett ES Type-1 NUFFT (16^3 FP64 atomicAdds/pt).
# 256 covers Hackmanite/MoS2 local band tiles (n_b / n_pairs up to ~150-200).
_OFFGRID_FROM_POINTS_DIRECT_MAX_VECS = 256
_OFFGRID_FROM_POINTS_DIRECT_MAX_G_MU = 4_000_000_000
_OFFGRID_FROM_POINTS_TILE_BYTES = 64 << 20
_OFFGRID_FROM_POINTS_TILE_MAX_G = 512


def _is_traced(arr) -> bool:
    return isinstance(arr, jax.core.Tracer)


# ---------------------------------------------------------------------------
# Zero-sentinel gather primitives (NEVER complex .at[...].add)
# ---------------------------------------------------------------------------

def _sphere_inverse(sphere_index: jax.Array, n_rtot: int) -> jax.Array:
    """Per-call box -> sphere-slot inverse ``(n_k, n_rtot)`` int32 (``ngk`` = empty)."""
    ngk = int(sphere_index.shape[-1])
    slots = jnp.arange(ngk, dtype=jnp.int32)
    return jax.vmap(lambda i: jnp.full((int(n_rtot),), ngk, jnp.int32).at[i].set(
        slots, mode="drop", unique_indices=True))(sphere_index)


def _flat_box_indices(inverse: jax.Array, ngk: int) -> jax.Array:
    """Flatten row/sphere indices, retaining wide row offsets when necessary."""
    n_k, stride = int(inverse.shape[0]), int(ngk) + 1
    dtype = jnp.int64 if n_k * stride - 1 > np.iinfo(np.int32).max else jnp.int32
    return jnp.arange(n_k, dtype=dtype)[:, None] * stride + inverse.astype(dtype)


def _gather_box(psi: jax.Array, inverse: jax.Array, *,
                fft_grid: Sequence[int]) -> jax.Array:
    """ψ(G) ``(n_k, nb, ns, ngk)`` + inverse ``(n_k, n_rtot)`` -> box."""
    n_k, nb, ns, ngk = (int(v) for v in psi.shape)
    grid = tuple(int(v) for v in fft_grid)
    k_stride = ngk + 1
    zero = jnp.zeros((n_k, nb, ns, 1), dtype=psi.dtype)
    psi_t = jnp.transpose(jnp.concatenate([psi, zero], axis=-1), (1, 2, 0, 3))
    psi_flat = psi_t.reshape(nb, ns, n_k * k_stride)
    flat_index = _flat_box_indices(inverse, ngk)
    gathered = jnp.take(psi_flat, flat_index, axis=2, mode="clip")
    return jnp.transpose(gathered, (2, 0, 1, 3)).reshape(n_k, nb, ns, *grid)


def _box_kernel(psi: jax.Array, sphere_index: jax.Array, *,
                fft_grid: Sequence[int]) -> jax.Array:
    """ψ(G) ``(n_k, nb, ns, ngk)`` -> box ``(n_k, nb, ns, nx, ny, nz)``."""
    n_k, _, _, ngk = (int(v) for v in psi.shape)
    if tuple(int(v) for v in sphere_index.shape) != (n_k, ngk):
        raise ValueError(
            f"_box_kernel: sphere_index {tuple(sphere_index.shape)} does not "
            f"index ψ {tuple(psi.shape)}; want ({n_k}, {ngk}).")
    n_rtot = int(np.prod([int(v) for v in fft_grid]))
    return _gather_box(psi, _sphere_inverse(sphere_index, n_rtot),
                       fft_grid=fft_grid)


def _scatter_1d_gather(
    coeff: jax.Array,
    flat_idx: jax.Array,
    box_shape: tuple[int, int, int],
) -> jax.Array:
    """Zero-sentinel gather scatter: ``(*lead, ng)`` + 1D ``flat_idx (ng,)`` -> ``(*lead, *box_shape)``.

    Out-of-box slots (``flat_idx >= box_size``) are dropped when building the tiny
    1D int32 inverse table and map to the out-of-bounds zero-filled index ``ng``.
    """
    ng = int(coeff.shape[-1])
    lead = coeff.shape[:-1]
    bx, by, bz = (int(v) for v in box_shape)
    box_size = bx * by * bz
    slots = jnp.arange(ng, dtype=jnp.int32)
    inv = jnp.full((box_size,), ng, dtype=jnp.int32).at[flat_idx].set(
        slots, mode="drop", unique_indices=True)
    gathered = jnp.take(coeff, inv, axis=-1, mode="fill", fill_value=0)
    return gathered.reshape(lead + (bx, by, bz))


# ---------------------------------------------------------------------------
# Device-side 1D occupancy mask reductions (nx + ny + nz bytes D2H)
# ---------------------------------------------------------------------------

def _device_box_index_masks(g_index: jax.Array, fft_grid: tuple[int, int, int]):
    """Device-side 1D occupancy reduction returning three sorted index arrays."""
    nx, ny, nz = fft_grid
    n_rtot = nx * ny * nz
    key = ("sphere_box_masks", fft_grid)
    fn = _MASK_JIT_CACHE.get(key)
    if fn is None:
        @jax.jit
        def _fn(idx):
            flat = idx.reshape(-1)
            valid = (flat >= 0) & (flat < n_rtot)
            safe = jnp.where(valid, flat, jnp.int32(0))
            gx = jnp.where(valid, safe // (ny * nz), jnp.int32(nx))
            gy = jnp.where(valid, (safe // nz) % ny, jnp.int32(ny))
            gz = jnp.where(valid, safe % nz, jnp.int32(nz))
            mx = jnp.zeros((nx,), dtype=bool).at[gx].set(True, mode="drop")
            my = jnp.zeros((ny,), dtype=bool).at[gy].set(True, mode="drop")
            mz = jnp.zeros((nz,), dtype=bool).at[gz].set(True, mode="drop")
            return mx, my, mz
        _MASK_JIT_CACHE[key] = fn = _fn
    mx, my, mz = fn(g_index)
    return (np.flatnonzero(np.asarray(mx)),
            np.flatnonzero(np.asarray(my)),
            np.flatnonzero(np.asarray(mz)))


def _device_gvec_masks(Gx: jax.Array, Gy: jax.Array, Gz: jax.Array,
                       fft_grid: tuple[int, int, int], mask=None):
    """Device-side 1D occupancy reduction for integer G-vector triples."""
    nx, ny, nz = fft_grid
    has_mask = mask is not None
    key = ("sphere_gvec_masks", fft_grid, has_mask)
    fn = _MASK_JIT_CACHE.get(key)
    if fn is None:
        @jax.jit
        def _fn(gx_in, gy_in, gz_in, m_in):
            gx = gx_in.reshape(-1).astype(jnp.int32) % nx
            gy = gy_in.reshape(-1).astype(jnp.int32) % ny
            gz = gz_in.reshape(-1).astype(jnp.int32) % nz
            if m_in is not None:
                v = m_in.reshape(-1).astype(bool)
                gx = jnp.where(v, gx, jnp.int32(nx))
                gy = jnp.where(v, gy, jnp.int32(ny))
                gz = jnp.where(v, gz, jnp.int32(nz))
            mx = jnp.zeros((nx,), dtype=bool).at[gx].set(True, mode="drop")
            my = jnp.zeros((ny,), dtype=bool).at[gy].set(True, mode="drop")
            mz = jnp.zeros((nz,), dtype=bool).at[gz].set(True, mode="drop")
            return mx, my, mz
        _MASK_JIT_CACHE[key] = fn = _fn
    mx, my, mz = fn(Gx, Gy, Gz, mask)
    return (np.flatnonzero(np.asarray(mx)),
            np.flatnonzero(np.asarray(my)),
            np.flatnonzero(np.asarray(mz)))


# ---------------------------------------------------------------------------
# Separable Bloch phase helpers
# ---------------------------------------------------------------------------

def _apply_bloch_phase_box(
    box: jax.Array,
    kvecs_frac: jax.Array,
    fft_grid: tuple[int, int, int],
    *,
    sign: int = 1,
) -> jax.Array:
    """Multiply ``(*lead, nx, ny, nz)`` by ``exp(sign * 2pi i k.r)`` separably."""
    nx, ny, nz = fft_grid
    kv = jnp.asarray(kvecs_frac, dtype=jnp.float64)
    single_k = (kv.ndim == 1)
    if single_k:
        kv = kv[None, :]
    fx = jnp.arange(nx, dtype=jnp.float64) / float(nx)
    fy = jnp.arange(ny, dtype=jnp.float64) / float(ny)
    fz = jnp.arange(nz, dtype=jnp.float64) / float(nz)
    scale = jnp.complex128(int(sign) * 2j * np.pi)
    px = jnp.exp(scale * kv[:, 0:1] * fx[None, :]).astype(box.dtype)
    py = jnp.exp(scale * kv[:, 1:2] * fy[None, :]).astype(box.dtype)
    pz = jnp.exp(scale * kv[:, 2:3] * fz[None, :]).astype(box.dtype)
    if single_k:
        lead = (1,) * (box.ndim - 3)
        px = px[0].reshape(*lead, nx, 1, 1)
        py = py[0].reshape(*lead, 1, ny, 1)
        pz = pz[0].reshape(*lead, 1, 1, nz)
    else:
        n_mid = box.ndim - 4
        mid = (1,) * n_mid
        px = px.reshape(kv.shape[0], *mid, nx, 1, 1)
        py = py.reshape(kv.shape[0], *mid, 1, ny, 1)
        pz = pz.reshape(kv.shape[0], *mid, 1, 1, nz)
    return box * px * py * pz


def _apply_bloch_phase_grid_points(
    vals: jax.Array,
    kvecs_frac: jax.Array,
    fft_grid: tuple[int, int, int],
    r_mu: jax.Array,
    *,
    sign: int = 1,
) -> jax.Array:
    """Multiply ``(*lead, n_mu)`` by separable ``exp(sign * 2pi i k.r_mu / N)``."""
    nx, ny, nz = fft_grid
    kv = jnp.asarray(kvecs_frac, dtype=jnp.float64)
    single_k = (kv.ndim == 1)
    if single_k:
        kv = kv[None, :]
    fx = jnp.arange(nx, dtype=jnp.float64) / float(nx)
    fy = jnp.arange(ny, dtype=jnp.float64) / float(ny)
    fz = jnp.arange(nz, dtype=jnp.float64) / float(nz)
    scale = jnp.complex128(int(sign) * 2j * np.pi)
    px = jnp.exp(scale * kv[:, 0:1] * fx[None, :])
    py = jnp.exp(scale * kv[:, 1:2] * fy[None, :])
    pz = jnp.exp(scale * kv[:, 2:3] * fz[None, :])
    ph = (jnp.take(px, r_mu[:, 0], axis=1)
          * jnp.take(py, r_mu[:, 1], axis=1)
          * jnp.take(pz, r_mu[:, 2], axis=1)).astype(vals.dtype)
    n_mu = int(r_mu.shape[0])
    if single_k:
        return vals * ph[0].reshape((1,) * (vals.ndim - 1) + (n_mu,))
    n_mid = vals.ndim - 2
    return vals * ph.reshape((kv.shape[0],) + (1,) * n_mid + (n_mu,))


def _apply_bloch_phase_frac_points(
    vals: jax.Array,
    kvecs_frac: jax.Array,
    pts_frac: jax.Array,
    *,
    sign: int = 1,
) -> jax.Array:
    """Multiply ``(*lead, n_mu)`` by ``exp(sign * 2pi i k . u_mu)``."""
    kv = jnp.asarray(kvecs_frac, dtype=jnp.float64)
    pts = jnp.asarray(pts_frac, dtype=jnp.float64)
    scale = jnp.complex128(int(sign) * 2j * np.pi)
    n_mu = int(pts.shape[0])
    if kv.ndim == 1:
        ph = jnp.exp(scale * (pts @ kv)).astype(vals.dtype)
        return vals * ph.reshape((1,) * (vals.ndim - 1) + (n_mu,))
    ph = jnp.exp(scale * (kv @ pts.T)).astype(vals.dtype)
    n_mid = vals.ndim - 2
    return vals * ph.reshape((kv.shape[0],) + (1,) * n_mid + (n_mu,))


def _ifft_norm_scale(norm: str | None, n_rtot: int) -> float:
    norm_s = "backward" if norm is None else str(norm)
    if norm_s == "forward":
        return 1.0
    if norm_s == "ortho":
        return 1.0 / math.sqrt(float(n_rtot))
    if norm_s == "backward":
        return 1.0 / float(n_rtot)
    raise ValueError(f"SphereBoxPlan: unknown norm {norm!r}")


# ---------------------------------------------------------------------------
# Plane 2D FFT factory (keeps direct LocalFourierPlan ownership inside L3)
# ---------------------------------------------------------------------------

def make_plane_fft_plan(
    plane_shape: tuple[int, int],
    *,
    sign: int = -1,
    norm: str = "backward",
    in_support: dict[int, np.ndarray] | None = None,
    out_support: dict[int, np.ndarray] | None = None,
    mesh: Mesh | None = None,
    dtype=jnp.complex128,
):
    """Build a 2D trailing-axes ``LocalFourierPlan`` on ``(-2, -1)``."""
    from common.fourier_plan import LocalFourierPlan
    return LocalFourierPlan(
        tuple(int(v) for v in plane_shape), (-2, -1),
        sign=int(sign), norm=norm,
        in_support=in_support, out_support=out_support,
        mesh=mesh, dtype=dtype,
    )


# ---------------------------------------------------------------------------
# SphereBoxPlan — the single canonical sphere <-> box 3D wavefunction owner
# ---------------------------------------------------------------------------

class SphereBoxPlan:
    """Canonical 3D G-sphere <-> FFT-box & point-evaluation transform plan."""

    __slots__ = (
        "fft_grid", "supports", "bbox_shape", "bbox_size", "full_size",
        "is_full", "pos_map", "signed_supports", "mode_bounds", "cache_key",
        "_plans", "_nufft_plans",
    )

    def __init__(
        self,
        fft_grid: Sequence[int],
        supports: tuple[np.ndarray, np.ndarray, np.ndarray],
        *,
        preserve_order: bool = False,
    ):
        grid = tuple(int(v) for v in fft_grid)
        if len(grid) != 3 or any(n <= 0 for n in grid):
            raise ValueError(f"SphereBoxPlan: fft_grid must be 3 positive ints, got {grid}")
        sups = []
        pmaps = []
        signed = []
        for n, s in zip(grid, supports):
            raw = (np.asarray(s, dtype=np.int64).ravel() % n).astype(np.int32)
            if preserve_order:
                if raw.size == 0:
                    arr = np.array([0], dtype=np.int32)
                else:
                    if np.unique(raw).size != raw.size:
                        raise ValueError("SphereBoxPlan: preserve_order support contains duplicate indices")
                    arr = raw
            else:
                arr = np.unique(raw).astype(np.int32)
                if arr.size == 0:
                    arr = np.array([0], dtype=np.int32)
            pm = np.full((n,), -1, dtype=np.int32)
            pm[arr] = np.arange(arr.size, dtype=np.int32)
            sg = np.where(2 * arr >= n, arr - n, arr).astype(np.int32)
            sups.append(arr)
            pmaps.append(pm)
            signed.append(sg)
        self.fft_grid = grid
        self.supports = (sups[0], sups[1], sups[2])
        self.pos_map = (pmaps[0], pmaps[1], pmaps[2])
        self.signed_supports = (signed[0], signed[1], signed[2])
        self.mode_bounds = tuple(int(np.max(np.abs(sg))) for sg in self.signed_supports)
        self.bbox_shape = (int(sups[0].size), int(sups[1].size), int(sups[2].size))
        self.bbox_size = self.bbox_shape[0] * self.bbox_shape[1] * self.bbox_shape[2]
        self.full_size = grid[0] * grid[1] * grid[2]
        self.is_full = all(
            np.array_equal(arr, np.arange(n, dtype=np.int32))
            for arr, n in zip(self.supports, grid)
        )
        self.cache_key = (grid, tuple(sups[0].tolist()), tuple(sups[1].tolist()), tuple(sups[2].tolist()))
        self._plans: dict = {}
        self._nufft_plans: dict = {}

    def __hash__(self) -> int:
        return hash(self.cache_key)

    def __eq__(self, other) -> bool:
        return isinstance(other, SphereBoxPlan) and self.cache_key == other.cache_key

    # ---- Class constructors ------------------------------------------------

    @classmethod
    def full(cls, fft_grid: Sequence[int]) -> "SphereBoxPlan":
        """Cached full-box (unpruned) plan for ``fft_grid``."""
        grid = tuple(int(v) for v in fft_grid)
        hit = _FULL_PLAN_CACHE.get(grid)
        if hit is None:
            hit = cls(grid, tuple(np.arange(n, dtype=np.int32) for n in grid))
            _FULL_PLAN_CACHE[grid] = hit
        return hit

    @classmethod
    def from_supports(
        cls,
        fft_grid: Sequence[int],
        sup_x,
        sup_y,
        sup_z,
        *,
        preserve_order: bool = False,
    ) -> "SphereBoxPlan":
        return cls(fft_grid, (sup_x, sup_y, sup_z), preserve_order=preserve_order)

    @classmethod
    def union(cls, *plans: "SphereBoxPlan | None") -> "SphereBoxPlan | None":
        valid = [p for p in plans if p is not None]
        if not valid:
            return None
        first = valid[0]
        if len(valid) == 1:
            return first
        grid = first.fft_grid
        for p in valid[1:]:
            if p.fft_grid != grid:
                raise ValueError(f"SphereBoxPlan.union: grid mismatch {p.fft_grid} != {grid}")
        if all(p == first for p in valid[1:]):
            return first
        sups = tuple(
            np.unique(np.concatenate([p.supports[a] for p in valid]))
            for a in range(3)
        )
        return cls(grid, sups)

    @classmethod
    def from_box_index(cls, g_index, fft_grid: Sequence[int]) -> "SphereBoxPlan | None":
        """Build tight union bbox from flat box indices ``(..., ngk)`` (``>= n_rtot`` = pad).

        Returns ``None`` if ``g_index`` is a JAX tracer. For concrete ``jax.Array``
        inputs, computes three 1D occupancy masks on device (``nx + ny + nz`` bytes D2H).
        """
        if _is_traced(g_index):
            return None
        grid = tuple(int(v) for v in fft_grid)
        cache_id = (id(g_index), grid)
        seen = _SPHERE_PLAN_BY_ID.get(cache_id)
        if seen is not None:
            ref, plan = seen
            if ref() is g_index:
                return plan
            del _SPHERE_PLAN_BY_ID[cache_id]
        if isinstance(g_index, jax.Array):
            sx, sy, sz = _device_box_index_masks(g_index, grid)
        else:
            nx, ny, nz = grid
            n_rtot = nx * ny * nz
            idx = np.asarray(g_index, dtype=np.int64).ravel()
            v = idx[(idx >= 0) & (idx < n_rtot)]
            if v.size == 0:
                sx = sy = sz = np.array([0], dtype=np.int32)
            else:
                mx = np.zeros(nx, dtype=bool); mx[v // (ny * nz)] = True
                my = np.zeros(ny, dtype=bool); my[(v // nz) % ny] = True
                mz = np.zeros(nz, dtype=bool); mz[v % nz] = True
                sx, sy, sz = np.flatnonzero(mx), np.flatnonzero(my), np.flatnonzero(mz)
        plan = cls(grid, (sx, sy, sz))
        try:
            _SPHERE_PLAN_BY_ID[cache_id] = (weakref.ref(g_index), plan)
        except TypeError:
            pass
        return plan

    @classmethod
    def from_gvecs(cls, Gx, Gy, Gz, fft_grid: Sequence[int], *, mask=None) -> "SphereBoxPlan | None":
        """Build tight union bbox from integer G coordinates ``(Gx, Gy, Gz)`` mod ``fft_grid``."""
        if _is_traced(Gx) or _is_traced(Gy) or _is_traced(Gz) or (mask is not None and _is_traced(mask)):
            return None
        grid = tuple(int(v) for v in fft_grid)
        if (isinstance(Gx, jax.Array) or isinstance(Gy, jax.Array)
                or isinstance(Gz, jax.Array) or isinstance(mask, jax.Array)):
            sx, sy, sz = _device_gvec_masks(
                jnp.asarray(Gx, dtype=jnp.int32),
                jnp.asarray(Gy, dtype=jnp.int32),
                jnp.asarray(Gz, dtype=jnp.int32),
                grid, mask=mask,
            )
            return cls(grid, (sx, sy, sz))
        nx, ny, nz = grid
        gx = np.asarray(Gx, dtype=np.int64).ravel() % nx
        gy = np.asarray(Gy, dtype=np.int64).ravel() % ny
        gz = np.asarray(Gz, dtype=np.int64).ravel() % nz
        if mask is not None:
            v = np.asarray(mask, dtype=bool).ravel()
            gx, gy, gz = gx[v], gy[v], gz[v]
        if gx.size == 0:
            return cls(grid, (np.array([0]), np.array([0]), np.array([0])))
        mx = np.zeros(nx, dtype=bool); mx[gx] = True
        my = np.zeros(ny, dtype=bool); my[gy] = True
        mz = np.zeros(nz, dtype=bool); mz[gz] = True
        return cls(grid, (np.flatnonzero(mx), np.flatnonzero(my), np.flatnonzero(mz)))

    @classmethod
    def from_gvecs_3d(cls, gvecs, fft_grid: Sequence[int], *, mask=None) -> "SphereBoxPlan | None":
        """Build tight union bbox from ``(..., 3)`` integer G-vector array."""
        if _is_traced(gvecs) or (mask is not None and _is_traced(mask)):
            return None
        return cls.from_gvecs(gvecs[..., 0], gvecs[..., 1], gvecs[..., 2], fft_grid, mask=mask)

    @classmethod
    def from_gvecs_with_index(
        cls, gvecs, fft_grid: Sequence[int], live=None,
    ) -> tuple["SphereBoxPlan", np.ndarray]:
        """Build tight union bbox plan and compact int32 box indices ``(..., ng)`` from ``(..., 3)`` integer G-vectors."""
        grid = tuple(int(v) for v in fft_grid)
        g_np = np.asarray(gvecs, dtype=np.int64)
        plan = cls.from_gvecs_3d(g_np, grid, mask=live)
        if plan is None:
            raise ValueError("SphereBoxPlan.from_gvecs_with_index requires concrete host arrays")
        flat = np.ravel_multi_index(tuple(np.moveaxis(g_np % np.asarray(grid, dtype=np.int64), -1, 0)), grid)
        if live is not None:
            live_np = np.asarray(live, dtype=bool)
            sentinel = plan.full_size + np.arange(flat.shape[-1], dtype=np.int64)
            flat = np.where(live_np, flat, sentinel)
        return plan, plan.compact_box_index_np(flat)

    # ---- Compact index / coordinate mapping --------------------------------

    def compact_box_index(self, sphere_index: jax.Array) -> jax.Array:
        """Map flat full-box indices ``(..., ngk)`` -> compact flat bbox indices ``[0, bbox_size)``."""
        if self.is_full:
            return sphere_index
        _, ny, nz = self.fft_grid
        _, ky, kz = self.bbox_shape
        ngk = int(sphere_index.shape[-1])
        valid = (sphere_index >= 0) & (sphere_index < self.full_size)
        safe = jnp.where(valid, sphere_index, jnp.int32(0))
        gx = safe // (ny * nz)
        gy = (safe // nz) % ny
        gz = safe % nz
        cx = jnp.asarray(self.pos_map[0], dtype=jnp.int32)[gx]
        cy = jnp.asarray(self.pos_map[1], dtype=jnp.int32)[gy]
        cz = jnp.asarray(self.pos_map[2], dtype=jnp.int32)[gz]
        in_box = valid & (cx >= 0) & (cy >= 0) & (cz >= 0)
        cflat = (cx * ky + cy) * kz + cz
        sentinel = (jnp.int32(self.bbox_size) + jnp.arange(ngk, dtype=jnp.int32)).reshape(
            (1,) * (sphere_index.ndim - 1) + (ngk,))
        return jnp.where(in_box, cflat, sentinel)

    def compact_box_index_np(self, sphere_index: np.ndarray) -> np.ndarray:
        """Host NumPy twin of :meth:`compact_box_index`."""
        arr = np.asarray(sphere_index, dtype=np.int32)
        if self.is_full:
            return arr
        _, ny, nz = self.fft_grid
        _, ky, kz = self.bbox_shape
        ngk = int(arr.shape[-1])
        valid = (arr >= 0) & (arr < self.full_size)
        safe = np.where(valid, arr, 0)
        cx = self.pos_map[0][safe // (ny * nz)]
        cy = self.pos_map[1][(safe // nz) % ny]
        cz = self.pos_map[2][safe % nz]
        in_box = valid & (cx >= 0) & (cy >= 0) & (cz >= 0)
        cflat = ((cx * ky + cy) * kz + cz).astype(np.int32)
        sentinel = (self.bbox_size + np.arange(ngk, dtype=np.int32)).reshape(
            (1,) * (arr.ndim - 1) + (ngk,))
        return np.where(in_box, cflat, sentinel)

    def compact_gcoords(self, Gx, Gy, Gz, *, mask=None):
        """Map integer G coords (mod ``fft_grid``) -> ``(cx, cy, cz, valid)`` in compact bbox."""
        nx, ny, nz = self.fft_grid
        gx = jnp.asarray(Gx, dtype=jnp.int32) % nx
        gy = jnp.asarray(Gy, dtype=jnp.int32) % ny
        gz = jnp.asarray(Gz, dtype=jnp.int32) % nz
        if self.is_full:
            valid = jnp.ones(gx.shape, dtype=bool) if mask is None else jnp.asarray(mask, dtype=bool)
            return gx, gy, gz, valid
        cx = jnp.asarray(self.pos_map[0], dtype=jnp.int32)[gx]
        cy = jnp.asarray(self.pos_map[1], dtype=jnp.int32)[gy]
        cz = jnp.asarray(self.pos_map[2], dtype=jnp.int32)[gz]
        valid = (cx >= 0) & (cy >= 0) & (cz >= 0)
        if mask is not None:
            valid = valid & jnp.asarray(mask, dtype=bool)
        z = jnp.int32(0)
        return jnp.where(valid, cx, z), jnp.where(valid, cy, z), jnp.where(valid, cz, z), valid

    # ---- Zero-sentinel gather scatter & masked gather ----------------------

    def scatter_to_compact(
        self,
        psi: jax.Array,
        sphere_index: jax.Array,
        *,
        compact_index: bool = False,
    ) -> jax.Array:
        """Scatter G-flat ``(*lead, ngk)`` -> compact bbox ``(*lead, kx, ky, kz)`` via zero-sentinel gather."""
        cidx = sphere_index if (compact_index or self.is_full) else self.compact_box_index(sphere_index)
        box_grid = self.fft_grid if self.is_full else self.bbox_shape
        if cidx.ndim == 1:
            return _scatter_1d_gather(psi, cidx, box_grid)
        if psi.ndim == 4:
            return _box_kernel(psi, cidx, fft_grid=box_grid)
        n_k = int(psi.shape[0])
        mid = psi.shape[1:-1]
        ngk = int(psi.shape[-1])
        m_prod = int(np.prod(mid)) if mid else 1
        out = _box_kernel(psi.reshape(n_k, m_prod, 1, ngk), cidx, fft_grid=box_grid)
        return out.reshape((n_k,) + mid + box_grid)

    def gather_from_compact(
        self,
        compact_box: jax.Array,
        sphere_index: jax.Array,
        *,
        compact_index: bool = False,
    ) -> jax.Array:
        """Gather G-flat ``(*lead, ngk)`` from compact bbox ``(*lead, kx, ky, kz)`` (pads -> 0)."""
        cidx = sphere_index if (compact_index or self.is_full) else self.compact_box_index(sphere_index)
        vol = self.full_size if self.is_full else self.bbox_size
        flat_box = compact_box.reshape(*compact_box.shape[:-3], vol)
        if cidx.ndim == 1:
            idx_pos = jnp.where(cidx >= 0, cidx, jnp.int32(vol))
            return jnp.take(flat_box, idx_pos, axis=-1, mode="fill", fill_value=0)
        valid = (cidx >= 0) & (cidx < vol)
        safe = jnp.where(valid, cidx, jnp.int32(0))
        n_k, ngk = int(cidx.shape[0]), int(cidx.shape[1])
        bshape = (n_k,) + (1,) * (flat_box.ndim - 2) + (ngk,)
        idx_b = jnp.broadcast_to(safe.reshape(bshape), flat_box.shape[:-1] + (ngk,))
        out = jnp.take_along_axis(flat_box, idx_b, axis=-1)
        return jnp.where(valid.reshape(bshape), out, jnp.zeros((), dtype=out.dtype))

    def scatter_gvecs(self, coeff: jax.Array, Gx, Gy, Gz, *, mask=None) -> jax.Array:
        """Scatter ``(*lead, ng)`` with 1D ``(Gx, Gy, Gz)`` -> compact bbox ``(*lead, kx, ky, kz)``.

        Uses zero-sentinel gather (NEVER complex ``.at[...].add``).
        """
        cx, cy, cz, valid = self.compact_gcoords(Gx, Gy, Gz, mask=mask)
        kx, ky, kz = self.bbox_shape
        ng = int(coeff.shape[-1])
        cflat = (cx * ky + cy) * kz + cz
        sentinel = jnp.int32(self.bbox_size) + jnp.arange(ng, dtype=jnp.int32)
        flat_idx = jnp.where(valid, cflat, sentinel)
        return _scatter_1d_gather(coeff, flat_idx, (kx, ky, kz))

    def gather_gvecs(self, compact_box: jax.Array, Gx, Gy, Gz, *, mask=None) -> jax.Array:
        """Gather ``(*lead, *G_shape)`` from compact bbox ``(*lead, kx, ky, kz)``."""
        cx, cy, cz, valid = self.compact_gcoords(Gx, Gy, Gz, mask=mask)
        out = compact_box[..., cx, cy, cz]
        if mask is not None or not self.is_full:
            bshape = (1,) * (compact_box.ndim - 3) + valid.shape
            out = jnp.where(valid.reshape(bshape), out, jnp.zeros((), dtype=out.dtype))
        return out

    def extract_compact_from_box(self, full_box: jax.Array) -> jax.Array:
        """Restrict full box ``(..., nx, ny, nz)`` -> compact ``(..., kx, ky, kz)``."""
        if self.is_full:
            return full_box
        x = full_box
        for ax, sup, n in zip((-3, -2, -1), self.supports, self.fft_grid):
            if not np.array_equal(sup, np.arange(n, dtype=np.int32)):
                x = jnp.take(x, jnp.asarray(sup, dtype=jnp.int32), axis=ax)
        return x

    def embed_compact_to_box(self, compact_box: jax.Array) -> jax.Array:
        """Zero-fill embed compact ``(..., kx, ky, kz)`` -> full ``(..., nx, ny, nz)`` via 1D gathers."""
        if self.is_full:
            return compact_box
        x = compact_box
        for ax, sup, n in zip((-3, -2, -1), self.supports, self.fft_grid):
            if not np.array_equal(sup, np.arange(n, dtype=np.int32)):
                pos = np.full((n,), sup.size, dtype=np.int32)
                pos[sup] = np.arange(sup.size, dtype=np.int32)
                x = jnp.take(x, jnp.asarray(pos, dtype=jnp.int32), axis=ax,
                             mode="fill", fill_value=0)
        return x

    # ---- Underlying LocalFourierPlan & XLA transform builders --------------

    def _plan(
        self,
        sign: int,
        *,
        axes=(-3, -2, -1),
        norm: str | None = "backward",
        compact_input: bool = False,
        compact_output: bool = False,
        mesh: Mesh | None = None,
        dtype=jnp.complex128,
    ):
        axes_t = tuple(int(a) for a in axes)
        dev_kind = (str(mesh.devices.flat[0].device_kind) if mesh is not None
                    else str(jax.devices()[0].device_kind))
        key = (int(sign), axes_t, str(norm), bool(compact_input), bool(compact_output),
               dev_kind, jnp.dtype(dtype).str)
        hit = self._plans.get(key)
        if hit is not None:
            return hit
        from common.fourier_plan import LocalFourierPlan
        sup_map = None if self.is_full else {
            ax: sup for ax, sup, n in zip(axes_t, self.supports, self.fft_grid)
            if not np.array_equal(sup, np.arange(n, dtype=np.int32))
        }
        plan = LocalFourierPlan(
            self.fft_grid, axes_t, sign=int(sign), norm=norm, mesh=mesh, dtype=dtype,
            in_support=(sup_map if compact_input else None),
            out_support=(sup_map if compact_output else None),
        )
        self._plans[key] = plan
        return plan

    def plan_to_rbox(self, *, axes=(-3, -2, -1), norm: str | None = "backward",
                     mesh: Mesh | None = None, dtype=jnp.complex128):
        """Pruned inverse ``LocalFourierPlan`` mapping compact G-bbox -> full real-space box."""
        return self._plan(+1, axes=axes, norm=norm, compact_input=True,
                          compact_output=False, mesh=mesh, dtype=dtype)

    def plan_to_gsphere(self, *, axes=(-3, -2, -1), norm: str | None = "backward",
                        mesh: Mesh | None = None, dtype=jnp.complex128):
        """Pruned forward ``LocalFourierPlan`` mapping full real-space box -> compact G-bbox."""
        return self._plan(-1, axes=axes, norm=norm, compact_input=False,
                          compact_output=True, mesh=mesh, dtype=dtype)

    def box_transform(
        self,
        *,
        sign: int,
        norm: str | None = "backward",
        compact_input: bool = False,
        compact_output: bool = False,
        mesh: Mesh | None = None,
        dtype=jnp.complex128,
        force_xla: bool = False,
    ) -> Callable:
        """Return a trailing-3-axis transform callable (pruned FFI on c128, pure XLA fallback)."""
        sgn = int(sign)
        if not force_xla and jnp.dtype(dtype) == jnp.complex128:
            return self._plan(
                sgn, axes=(-3, -2, -1), norm=norm,
                compact_input=compact_input, compact_output=compact_output,
                mesh=mesh, dtype=dtype,
            )

        def _xla_fn(x, *, pre_kvecs=None, post_kvecs=None,
                    pre_phase_sign: int = 1, post_phase_sign: int = 1):
            from common.fft_helpers import local_fftn3, local_ifftn3
            if compact_input:
                x = self.embed_compact_to_box(x)
            if pre_kvecs is not None:
                x = _apply_bloch_phase_box(x, pre_kvecs, self.fft_grid, sign=pre_phase_sign)
            fft_fn = local_fftn3 if sgn < 0 else local_ifftn3
            x = fft_fn(x, axes=(-3, -2, -1), norm=norm)
            if post_kvecs is not None:
                x = _apply_bloch_phase_box(x, post_kvecs, self.fft_grid, sign=post_phase_sign)
            if compact_output:
                x = self.extract_compact_from_box(x)
            return x

        return _xla_fn

    # ---- High-level G <-> r-box & real-space operator ----------------------

    def compact_to_rbox(
        self,
        compact_box: jax.Array,
        *,
        norm: str | None = "backward",
        mesh: Mesh | None = None,
        kvecs_frac: jax.Array | np.ndarray | None = None,
        phase_sign: int = 1,
    ) -> jax.Array:
        """Compact G-bbox ``(*lead, kx, ky, kz)`` -> full r-box ``(*lead, nx, ny, nz)``."""
        if compact_box.dtype == jnp.complex128:
            plan = self.plan_to_rbox(norm=norm, mesh=mesh)
            if kvecs_frac is None:
                return plan(compact_box)
            kv = jnp.asarray(kvecs_frac, dtype=jnp.float64)
            if kv.ndim == 1:
                kv = kv[None, :]
            return plan(compact_box, post_kvecs=kv, post_phase_sign=int(phase_sign))
        from common.fft_helpers import local_ifftn3
        full = self.embed_compact_to_box(compact_box)
        rb = local_ifftn3(full, axes=(-3, -2, -1), norm=norm)
        if kvecs_frac is not None:
            rb = _apply_bloch_phase_box(rb, kvecs_frac, self.fft_grid, sign=int(phase_sign))
        return rb

    def rbox_to_compact(
        self,
        rbox: jax.Array,
        *,
        norm: str | None = "backward",
        mesh: Mesh | None = None,
        kvecs_frac: jax.Array | np.ndarray | None = None,
        phase_sign: int = -1,
    ) -> jax.Array:
        """Full r-box ``(*lead, nx, ny, nz)`` -> compact G-bbox ``(*lead, kx, ky, kz)``."""
        if rbox.dtype == jnp.complex128:
            plan = self.plan_to_gsphere(norm=norm, mesh=mesh)
            if kvecs_frac is None:
                return plan(rbox)
            kv = jnp.asarray(kvecs_frac, dtype=jnp.float64)
            if kv.ndim == 1:
                kv = kv[None, :]
            return plan(rbox, pre_kvecs=kv, pre_phase_sign=int(phase_sign))
        from common.fft_helpers import local_fftn3
        x = (_apply_bloch_phase_box(rbox, kvecs_frac, self.fft_grid, sign=int(phase_sign))
             if kvecs_frac is not None else rbox)
        gb = local_fftn3(x, axes=(-3, -2, -1), norm=norm)
        return self.extract_compact_from_box(gb)

    def to_rbox(
        self,
        psi_G: jax.Array,
        sphere_index: jax.Array | None = None,
        *,
        Gx=None,
        Gy=None,
        Gz=None,
        mask=None,
        norm: str | None = "backward",
        mesh: Mesh | None = None,
        kvecs_frac: jax.Array | np.ndarray | None = None,
        phase_sign: int = 1,
        is_box: bool = False,
        compact_index: bool = False,
    ) -> jax.Array:
        """Scatter G-sphere (or extract full box) -> pruned 3D IFFT -> real-space box."""
        if sphere_index is not None:
            cbox = self.scatter_to_compact(psi_G, sphere_index, compact_index=compact_index)
        elif Gx is not None:
            cbox = self.scatter_gvecs(psi_G, Gx, Gy, Gz, mask=mask)
        elif is_box or tuple(int(s) for s in psi_G.shape[-3:]) in (self.bbox_shape, self.fft_grid):
            trail = tuple(int(s) for s in psi_G.shape[-3:])
            cbox = psi_G if trail == self.bbox_shape else self.extract_compact_from_box(psi_G)
        else:
            raise ValueError(
                "SphereBoxPlan.to_rbox: pass sphere_index, (Gx, Gy, Gz), or a box array")
        return self.compact_to_rbox(
            cbox, norm=norm, mesh=mesh, kvecs_frac=kvecs_frac, phase_sign=phase_sign)

    def from_rbox(
        self,
        rbox: jax.Array,
        sphere_index: jax.Array | None = None,
        *,
        Gx=None,
        Gy=None,
        Gz=None,
        mask=None,
        norm: str | None = "backward",
        mesh: Mesh | None = None,
        kvecs_frac: jax.Array | np.ndarray | None = None,
        phase_sign: int = -1,
        compact_index: bool = False,
    ) -> jax.Array:
        """Pruned 3D forward FFT from real-space box -> compact bbox or gathered G-sphere."""
        cbox = self.rbox_to_compact(
            rbox, norm=norm, mesh=mesh, kvecs_frac=kvecs_frac, phase_sign=phase_sign)
        if sphere_index is not None:
            return self.gather_from_compact(cbox, sphere_index, compact_index=compact_index)
        if Gx is not None:
            return self.gather_gvecs(cbox, Gx, Gy, Gz, mask=mask)
        return cbox

    def apply_realspace_op(
        self,
        psi: jax.Array,
        op_fn: Callable[[jax.Array], jax.Array],
        *,
        sphere_index: jax.Array | None = None,
        Gx=None,
        Gy=None,
        Gz=None,
        mask=None,
        norm: str = "ortho",
        mesh: Mesh | None = None,
        in_scale: float = 1.0,
        out_scale: float = 1.0,
        is_box: bool = False,
        prune_input: bool = True,
        return_box: bool = False,
        compact_index: bool = False,
    ) -> jax.Array:
        """Canonical round-trip real-space operator ``F[ op_fn(F^-1(psi) * in_scale) ] * out_scale``."""
        if is_box and not prune_input:
            psi_r = SphereBoxPlan.full(self.fft_grid).compact_to_rbox(
                psi, norm=norm, mesh=mesh)
        else:
            psi_r = self.to_rbox(
                psi, sphere_index, Gx=Gx, Gy=Gy, Gz=Gz, mask=mask,
                norm=norm, mesh=mesh, is_box=is_box, compact_index=compact_index,
            )
        if in_scale != 1.0:
            psi_r = psi_r * in_scale
        phi_r = op_fn(psi_r)
        if return_box:
            cbox = self.rbox_to_compact(phi_r, norm=norm, mesh=mesh)
            return cbox * out_scale if out_scale != 1.0 else cbox
        if Gx is not None:
            out = self.from_rbox(phi_r, Gx=Gx, Gy=Gy, Gz=Gz, mask=mask, norm=norm, mesh=mesh)
        elif sphere_index is not None:
            out = self.from_rbox(phi_r, sphere_index, norm=norm, mesh=mesh, compact_index=compact_index)
        else:
            out = self.rbox_to_compact(phi_r, norm=norm, mesh=mesh)
        return out * out_scale if out_scale != 1.0 else out

    # ---- Point evaluation (on-grid pruned IFFT + gather | off-grid ES-NUFFT) -

    def _nufft_oversampled_plan(
        self,
        ov_grid: tuple[int, int, int],
        *,
        mesh: Mesh | None = None,
        dtype=jnp.complex128,
    ):
        """Cached pruned ``LocalFourierPlan`` embedding compact signed G-modes onto ``ov_grid``."""
        dev_kind = (str(mesh.devices.flat[0].device_kind) if mesh is not None
                    else str(jax.devices()[0].device_kind))
        key = (ov_grid, dev_kind, jnp.dtype(dtype).str)
        hit = self._nufft_plans.get(key)
        if hit is not None:
            return hit
        from common.fourier_plan import LocalFourierPlan
        in_sup = {
            ax: (sg.astype(np.int64) % int(n_ov)).astype(np.int32)
            for ax, sg, n_ov in zip((-3, -2, -1), self.signed_supports, ov_grid)
        }
        plan = LocalFourierPlan(
            ov_grid, (-3, -2, -1), sign=+1, norm="forward",
            in_support=in_sup, mesh=mesh, dtype=dtype,
        )
        self._nufft_plans[key] = plan
        return plan

    def _nufft_oversampled_adj_plan(
        self,
        ov_grid: tuple[int, int, int],
        *,
        mesh: Mesh | None = None,
        dtype=jnp.complex128,
    ):
        """Cached pruned ``LocalFourierPlan`` extracting compact signed G-modes from ``ov_grid``."""
        dev_kind = (str(mesh.devices.flat[0].device_kind) if mesh is not None
                    else str(jax.devices()[0].device_kind))
        key = ("adj", ov_grid, dev_kind, jnp.dtype(dtype).str)
        hit = self._nufft_plans.get(key)
        if hit is not None:
            return hit
        from common.fourier_plan import LocalFourierPlan
        out_sup = {
            ax: (sg.astype(np.int64) % int(n_ov)).astype(np.int32)
            for ax, sg, n_ov in zip((-3, -2, -1), self.signed_supports, ov_grid)
        }
        plan = LocalFourierPlan(
            ov_grid, (-3, -2, -1), sign=-1, norm="backward",
            out_support=out_sup, mesh=mesh, dtype=dtype,
        )
        self._nufft_plans[key] = plan
        return plan

    def to_points(
        self,
        psi_G: jax.Array,
        sphere_index: jax.Array | None = None,
        *,
        r_mu: jax.Array | np.ndarray | None = None,
        u_frac: jax.Array | np.ndarray | None = None,
        lattice: Sequence[int] | None = None,
        Gx=None,
        Gy=None,
        Gz=None,
        mask=None,
        norm: str = "ortho",
        mesh: Mesh | None = None,
        kvecs_frac: jax.Array | np.ndarray | None = None,
        phase_sign: int = 1,
        compact_index: bool = False,
        w: int = 8,
        sigma: float = 2.0,
    ) -> jax.Array:
        """Evaluate G-sphere ``psi_G`` at on-grid ``r_mu`` or arbitrary off-grid points.

        * When ``u_frac is None`` and ``lattice is None or tuple(lattice) == self.fft_grid``:
          runs pruned 3D IFFT + centroid gather + separable Bloch phase on gathered points.
        * Otherwise (``u_frac`` provided or ``lattice != self.fft_grid``):
          scatters via zero-sentinel gather -> 1D separable ES deconvolution ->
          pruned oversampled 3D IFFT -> Barnett ES Type-2 NUFFT (:mod:`centroid.es_nufft`).
        """
        if r_mu is None and u_frac is None:
            raise ValueError("SphereBoxPlan.to_points: pass either r_mu=... or u_frac=...")
        lat_t = None if lattice is None else tuple(int(v) for v in lattice)
        on_grid = (u_frac is None and (lat_t is None or lat_t == self.fft_grid))
        if on_grid:
            rb = self.to_rbox(
                psi_G, sphere_index, Gx=Gx, Gy=Gy, Gz=Gz, mask=mask,
                norm=norm, mesh=mesh, compact_index=compact_index,
            )
            r_idx = jnp.asarray(r_mu, dtype=jnp.int32)
            out = rb[..., r_idx[:, 0], r_idx[:, 1], r_idx[:, 2]]
            if kvecs_frac is not None:
                out = _apply_bloch_phase_grid_points(
                    out, kvecs_frac, self.fft_grid, r_idx, sign=int(phase_sign))
            return out

        from centroid import es_nufft
        if u_frac is not None:
            pts = jnp.asarray(u_frac, dtype=jnp.float64)
        else:
            lat_f = jnp.asarray(lat_t, dtype=jnp.float64)
            pts = jnp.asarray(r_mu, dtype=jnp.float64) / lat_f[None, :]

        if sphere_index is not None:
            cbox = self.scatter_to_compact(psi_G, sphere_index, compact_index=compact_index)
        elif Gx is not None:
            cbox = self.scatter_gvecs(psi_G, Gx, Gy, Gz, mask=mask)
        else:
            trail = tuple(int(s) for s in psi_G.shape[-3:])
            cbox = psi_G if trail == self.bbox_shape else self.extract_compact_from_box(psi_G)

        w_i = int(w)
        beta = es_nufft.default_beta(w_i, sigma)
        ov_grid = es_nufft.oversampled_grid(self.mode_bounds, w=w_i, sigma=sigma)
        m1, m2, m3 = ov_grid
        lead = cbox.shape[:-3]
        n_chan = int(np.prod(lead)) if lead else 1
        cbox_4d = cbox.reshape((n_chan,) + self.bbox_shape)

        # Separable 1D ES kernel deconvolution directly on the compact G-bbox.
        inv0 = jnp.asarray(1.0 / es_nufft.es_hat_1d(self.signed_supports[0], m1, w=w_i, beta=beta),
                           dtype=cbox.real.dtype)
        inv1 = jnp.asarray(1.0 / es_nufft.es_hat_1d(self.signed_supports[1], m2, w=w_i, beta=beta),
                           dtype=cbox.real.dtype)
        inv2 = jnp.asarray(1.0 / es_nufft.es_hat_1d(self.signed_supports[2], m3, w=w_i, beta=beta),
                           dtype=cbox.real.dtype)
        cdec = cbox_4d * inv0[None, :, None, None] * inv1[None, None, :, None] * inv2[None, None, None, :]

        if cbox.dtype == jnp.complex128:
            u_cm = self._nufft_oversampled_plan(ov_grid, mesh=mesh)(cdec)
        else:
            from common.fft_helpers import local_ifftn3
            x = cdec
            for ax, sg, n_ov in zip((-3, -2, -1), self.signed_supports, ov_grid):
                ov_idx = (sg.astype(np.int64) % int(n_ov)).astype(np.int32)
                pos = np.full((int(n_ov),), ov_idx.size, dtype=np.int32)
                pos[ov_idx] = np.arange(ov_idx.size, dtype=np.int32)
                x = jnp.take(x, jnp.asarray(pos, dtype=jnp.int32), axis=ax,
                             mode="fill", fill_value=0)
            u_cm = local_ifftn3(x, axes=(-3, -2, -1), norm="forward")

        u_grid = jnp.transpose(u_cm, (1, 2, 3, 0))  # (M1, M2, M3, C)
        pts_eval = pts.astype(cbox.real.dtype)
        vals = es_nufft.eval_nufft(u_grid, pts_eval, w=w_i, beta=beta, sigma=sigma)
        scale = _ifft_norm_scale(norm, self.full_size)
        out = (vals * scale).reshape(lead + (int(pts.shape[0]),)).astype(psi_G.dtype)
        if kvecs_frac is not None:
            out = _apply_bloch_phase_frac_points(out, kvecs_frac, pts, sign=int(phase_sign))
        return out

    def _from_points_offgrid_direct_gemm(
        self,
        vals: jax.Array,
        pts: jax.Array,
        *,
        sphere_index: jax.Array | None = None,
        Gx=None,
        Gy=None,
        Gz=None,
        mask=None,
        norm: str = "ortho",
        compact_index: bool = False,
    ) -> jax.Array:
        """Exact off-grid adjoint via tiled separable-phase GEMM (zero atomics, <= 64 MiB scratch)."""
        lead = vals.shape[:-1]
        n_pts = int(pts.shape[0])
        cplx_dtype = jnp.result_type(vals.dtype, jnp.complex64)
        scale = _ifft_norm_scale(norm, self.full_size)

        # Precompute compact 1D separable phase tables ONCE: (kd, n_pts).
        sg0 = jnp.asarray(self.signed_supports[0], dtype=jnp.float64)
        sg1 = jnp.asarray(self.signed_supports[1], dtype=jnp.float64)
        sg2 = jnp.asarray(self.signed_supports[2], dtype=jnp.float64)
        ang = jnp.complex128(-2j * np.pi)
        ex = jnp.exp(ang * sg0[:, None] * pts[:, 0][None, :]).astype(cplx_dtype)
        ey = jnp.exp(ang * sg1[:, None] * pts[:, 1][None, :]).astype(cplx_dtype)
        ez = jnp.exp(ang * sg2[:, None] * pts[:, 2][None, :]).astype(cplx_dtype)
        itemsize = int(jnp.dtype(cplx_dtype).itemsize)
        raw_g = max(1, _OFFGRID_FROM_POINTS_TILE_BYTES // max(itemsize * n_pts, 1))
        if raw_g >= 32:
            raw_g = (raw_g // 32) * 32

        def _run_1d(vals_2d: jax.Array, ix: jax.Array, iy: jax.Array, iz: jax.Array, valid: jax.Array) -> jax.Array:
            n_vecs = int(vals_2d.shape[0])
            n_g = int(ix.shape[0])
            if n_g == 0 or n_pts == 0:
                return jnp.zeros((n_vecs, n_g), dtype=cplx_dtype)
            g_tile = min(n_g, min(_OFFGRID_FROM_POINTS_TILE_MAX_G, raw_g))
            n_tiles = (n_g + g_tile - 1) // g_tile
            z0 = jnp.zeros((), dtype=cplx_dtype)
            if n_tiles == 1:
                e_blk = (ex[ix] * ey[iy]) * ez[iz]
                out_2d = jax.lax.dot_general(vals_2d, e_blk, (((1,), (1,)), ((), ())))
                return jnp.where(valid[None, :], out_2d, z0)
            pad_g = n_tiles * g_tile - n_g
            if pad_g:
                ix_p = jnp.pad(ix, (0, pad_g))
                iy_p = jnp.pad(iy, (0, pad_g))
                iz_p = jnp.pad(iz, (0, pad_g))
                val_p = jnp.pad(valid, (0, pad_g), constant_values=False)
            else:
                ix_p, iy_p, iz_p, val_p = ix, iy, iz, valid
            ix_t = ix_p.reshape(n_tiles, g_tile)
            iy_t = iy_p.reshape(n_tiles, g_tile)
            iz_t = iz_p.reshape(n_tiles, g_tile)
            val_t = val_p.reshape(n_tiles, g_tile)

            def _tile_step(_, xs):
                tx, ty, tz, tv = xs
                e_blk = (ex[tx] * ey[ty]) * ez[tz]
                out_t = jax.lax.dot_general(vals_2d, e_blk, (((1,), (1,)), ((), ())))
                return None, jnp.where(tv[None, :], out_t, z0)

            _, chunks = jax.lax.scan(_tile_step, None, (ix_t, iy_t, iz_t, val_t), unroll=1)
            return jnp.swapaxes(chunks, 0, 1).reshape(n_vecs, n_tiles * g_tile)[:, :n_g]

        scale_arr = jnp.asarray(scale, dtype=vals.real.dtype)
        if sphere_index is not None:
            cidx = sphere_index if (compact_index or self.is_full) else self.compact_box_index(sphere_index)
            bx, by, bz = self.fft_grid if self.is_full else self.bbox_shape
            vol = bx * by * bz
            valid = (cidx >= 0) & (cidx < vol)
            safe = jnp.where(valid, cidx, jnp.int32(0))
            ix = safe // (by * bz)
            iy = (safe // bz) % by
            iz = safe % bz
            if cidx.ndim == 1:
                n_vecs = int(np.prod(lead)) if lead else 1
                v_sc = vals.reshape(n_vecs, n_pts).astype(cplx_dtype) * scale_arr
                return _run_1d(v_sc, ix, iy, iz, valid).reshape(lead + (int(cidx.shape[0]),))
            n_k, ngk = int(cidx.shape[0]), int(cidx.shape[1])
            n_mid = int(np.prod(lead[1:])) if len(lead) > 1 else 1
            v_sc = vals.reshape(n_k, n_mid, n_pts).astype(cplx_dtype) * scale_arr
            return jax.lax.map(lambda xs: _run_1d(*xs), (v_sc, ix, iy, iz, valid)).reshape(lead + (ngk,))

        cx, cy, cz, valid = self.compact_gcoords(Gx, Gy, Gz, mask=mask)
        g_shape = cx.shape
        n_vecs = int(np.prod(lead)) if lead else 1
        v_sc = vals.reshape(n_vecs, n_pts).astype(cplx_dtype) * scale_arr
        return _run_1d(
            v_sc, cx.reshape(-1), cy.reshape(-1), cz.reshape(-1), valid.reshape(-1),
        ).reshape(lead + g_shape)

    def _from_points_offgrid_nufft(
        self,
        vals: jax.Array,
        pts: jax.Array,
        *,
        norm: str = "ortho",
        mesh: Mesh | None = None,
        w: int = 8,
        sigma: float = 2.0,
        out_dtype=None,
    ) -> jax.Array:
        """Off-grid adjoint via Barnett ES Type-1 NUFFT returning compact bbox ``(*lead, kx, ky, kz)``."""
        from centroid import es_nufft
        lead = vals.shape[:-1]
        n_chan = int(np.prod(lead)) if lead else 1
        n_pts = int(pts.shape[0])
        vals_2d = vals.reshape((n_chan, n_pts))
        w_i = int(w)
        beta = es_nufft.default_beta(w_i, sigma)
        ov_grid = es_nufft.oversampled_grid(self.mode_bounds, w=w_i, sigma=sigma)
        m1, m2, m3 = ov_grid
        l2_def = es_nufft._l2_chunk_cap_bytes()
        max_cap = es_nufft._ROCM_CHUNK_BYTES if l2_def == es_nufft._ROCM_CHUNK_BYTES else es_nufft._MAX_CHUNK_BYTES
        eff_bytes = min(max(1, int(es_nufft._DEFAULT_CHUNK_BYTES)), max_cap)
        pts_eval = pts.astype(vals.real.dtype)
        if jnp.iscomplexobj(vals_2d):
            # _eval_nufft_raw is real-linear: split real/imag into float64 so linear_transpose
            # lowers to hardware RED.ADD.F64 instead of serialized complex128 64-bit CAS!
            vals_ri = jnp.concatenate([vals_2d.real, vals_2d.imag], axis=0)
            u_ri = jax.linear_transpose(
                lambda u: es_nufft._eval_nufft_raw(u, pts_eval, w_i, beta, eff_bytes),
                jax.ShapeDtypeStruct(ov_grid + (2 * n_chan,), vals_ri.dtype),
            )(vals_ri)[0]
            u_grid = jax.lax.complex(u_ri[..., :n_chan], u_ri[..., n_chan:])
        else:
            u_grid = jax.linear_transpose(
                lambda u: es_nufft._eval_nufft_raw(u, pts_eval, w_i, beta, eff_bytes),
                jax.ShapeDtypeStruct(ov_grid + (n_chan,), vals_2d.dtype),
            )(vals_2d)[0]
        u_cm = jnp.transpose(u_grid, (3, 0, 1, 2))  # (C, M1, M2, M3)
        if vals.dtype == jnp.complex128:
            cdec = self._nufft_oversampled_adj_plan(ov_grid, mesh=mesh)(u_cm)
        else:
            from common.fft_helpers import local_fftn3
            cdec = local_fftn3(u_cm, axes=(-3, -2, -1), norm="backward")
            for ax, sg, n_ov in zip((-3, -2, -1), self.signed_supports, ov_grid):
                ov_idx = (sg.astype(np.int64) % int(n_ov)).astype(np.int32)
                cdec = jnp.take(cdec, jnp.asarray(ov_idx, dtype=jnp.int32), axis=ax)
        inv0 = jnp.asarray(1.0 / es_nufft.es_hat_1d(self.signed_supports[0], m1, w=w_i, beta=beta),
                           dtype=vals.real.dtype)
        inv1 = jnp.asarray(1.0 / es_nufft.es_hat_1d(self.signed_supports[1], m2, w=w_i, beta=beta),
                           dtype=vals.real.dtype)
        inv2 = jnp.asarray(1.0 / es_nufft.es_hat_1d(self.signed_supports[2], m3, w=w_i, beta=beta),
                           dtype=vals.real.dtype)
        scale = _ifft_norm_scale(norm, self.full_size)
        cbox_4d = cdec * (inv0[None, :, None, None] * inv1[None, None, :, None] * inv2[None, None, None, :] * scale)
        tgt_dtype = vals.dtype if out_dtype is None else out_dtype
        return cbox_4d.reshape(lead + self.bbox_shape).astype(tgt_dtype)

    def from_points(
        self,
        values: jax.Array,
        sphere_index: jax.Array | None = None,
        *,
        r_mu: jax.Array | np.ndarray | None = None,
        u_frac: jax.Array | np.ndarray | None = None,
        lattice: Sequence[int] | None = None,
        Gx=None,
        Gy=None,
        Gz=None,
        mask=None,
        norm: str = "ortho",
        mesh: Mesh | None = None,
        kvecs_frac: jax.Array | np.ndarray | None = None,
        phase_sign: int = 1,
        compact_index: bool = False,
        unique_points: bool = False,
        w: int = 8,
        sigma: float = 2.0,
    ) -> jax.Array:
        """Exact Hermitian adjoint of :meth:`to_points` (points -> G-sphere or compact bbox).

        Computes ``scale * sum_mu values[..., mu] * exp(-2pi i (phase_sign*k + G) . u_mu)``
        using pruned forward FFT on-grid and tiled separable-phase GEMM (below crossover)
        or Barnett ES Type-1 NUFFT off-grid.
        """
        if r_mu is None and u_frac is None:
            raise ValueError("SphereBoxPlan.from_points: pass either r_mu=... or u_frac=...")
        lat_t = None if lattice is None else tuple(int(v) for v in lattice)
        on_grid = (u_frac is None and (lat_t is None or lat_t == self.fft_grid))
        if on_grid:
            use_gather = bool(unique_points)
            if not use_gather and not isinstance(r_mu, jax.core.Tracer):
                r_np = np.asarray(r_mu, dtype=np.int64)
                nx, ny, nz = self.fft_grid
                flat_np = ((r_np[:, 0] % nx) * ny + (r_np[:, 1] % ny)) * nz + (r_np[:, 2] % nz)
                use_gather = (np.unique(flat_np).size == flat_np.size)
            r_idx = jnp.asarray(r_mu, dtype=jnp.int32)
            vals = (_apply_bloch_phase_grid_points(
                values, kvecs_frac, self.fft_grid, r_idx, sign=-int(phase_sign))
                if kvecs_frac is not None else values)
            lead = vals.shape[:-1]
            if use_gather:
                nx, ny, nz = self.fft_grid
                flat_idx = ((r_idx[:, 0] % nx) * ny + (r_idx[:, 1] % ny)) * nz + (r_idx[:, 2] % nz)
                rb = _scatter_1d_gather(vals, flat_idx.astype(jnp.int32), self.fft_grid)
            elif jnp.iscomplexobj(vals):
                # Never lower complex128 .at[...].add (serialized 64-bit CAS); split real/imag float64 adds.
                r0, r1, r2 = r_idx[:, 0], r_idx[:, 1], r_idx[:, 2]
                z0 = jnp.zeros(lead + self.fft_grid, dtype=vals.real.dtype)
                rb = jax.lax.complex(
                    z0.at[..., r0, r1, r2].add(vals.real),
                    z0.at[..., r0, r1, r2].add(vals.imag),
                )
            else:
                rb = jnp.zeros(lead + self.fft_grid, dtype=vals.dtype).at[
                    ..., r_idx[:, 0], r_idx[:, 1], r_idx[:, 2]
                ].add(vals)
            adj_norm = {"ortho": "ortho", "forward": "backward", "backward": "forward", None: "forward"}[norm]
            cbox = self.rbox_to_compact(rb, norm=adj_norm, mesh=mesh)
        else:
            if u_frac is not None:
                pts = jnp.asarray(u_frac, dtype=jnp.float64)
            else:
                lat_f = jnp.asarray(lat_t, dtype=jnp.float64)
                pts = jnp.asarray(r_mu, dtype=jnp.float64) / lat_f[None, :]
            vals = (_apply_bloch_phase_frac_points(
                values, kvecs_frac, pts, sign=-int(phase_sign))
                if kvecs_frac is not None else values)
            lead = vals.shape[:-1]
            n_chan = int(np.prod(lead)) if lead else 1
            n_pts = int(pts.shape[0])
            if sphere_index is not None:
                n_g_tgt = int(sphere_index.shape[-1])
                n_vecs_per_k = (
                    (int(np.prod(lead[1:])) if len(lead) > 1 else 1)
                    if sphere_index.ndim == 2
                    else n_chan
                )
            elif Gx is not None:
                n_g_tgt = int(np.prod(jnp.shape(Gx)))
                n_vecs_per_k = n_chan
            else:
                n_g_tgt = 0
                n_vecs_per_k = n_chan
            use_direct = (
                (sphere_index is not None or Gx is not None)
                and n_g_tgt > 0
                and n_pts > 0
                and n_vecs_per_k <= _OFFGRID_FROM_POINTS_DIRECT_MAX_VECS
                and (n_g_tgt * n_pts) <= _OFFGRID_FROM_POINTS_DIRECT_MAX_G_MU
            )
            if use_direct:
                return self._from_points_offgrid_direct_gemm(
                    vals, pts,
                    sphere_index=sphere_index, Gx=Gx, Gy=Gy, Gz=Gz, mask=mask,
                    norm=norm, compact_index=compact_index,
                )
            cbox = self._from_points_offgrid_nufft(
                vals, pts, norm=norm, mesh=mesh, w=w, sigma=sigma,
                out_dtype=jnp.result_type(values.dtype, jnp.complex64),
            )
        if sphere_index is not None:
            return self.gather_from_compact(cbox, sphere_index, compact_index=compact_index)
        if Gx is not None:
            return self.gather_gvecs(cbox, Gx, Gy, Gz, mask=mask)
        return cbox


# ---------------------------------------------------------------------------
# Scoped plan context (interoperable with compact_sphere_context)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def sphere_plan_context(plan: SphereBoxPlan | None):
    """Scope a union ``SphereBoxPlan`` for inner FFT kernels (e.g. mtxel_sweep, Sternheimer CG)."""
    token = _ACTIVE_SPHERE_PLAN.set(plan)
    try:
        yield plan
    finally:
        _ACTIVE_SPHERE_PLAN.reset(token)


def active_sphere_plan(fft_grid: Sequence[int]) -> SphereBoxPlan | None:
    """Return the active scoped ``SphereBoxPlan`` when its grid matches ``fft_grid``."""
    plan = _ACTIVE_SPHERE_PLAN.get()
    if plan is None:
        return None
    return plan if plan.fft_grid == tuple(int(v) for v in fft_grid) else None
