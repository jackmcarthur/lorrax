"""Public face-Cholesky factor + repeated-solve surface (``potrf`` + ``potrs``).

Re-exported at the top level of :mod:`distrib_la` so callers in L1 drivers
(such as ``centroid.refine_face``) never import ``distrib_la._cusolvermp``
or ``distrib_la._native2d`` directly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import Mesh, PartitionSpec as P

from lxkit import memory

from distrib_la._cusolvermp import (
    CusolverMpBatchedLowerL,
    _POTRF_TARGET,
    _POTRS_TARGET,
    batched_distributed_cholesky,
    batched_distributed_potrs,
    potrf_effective_block,
    potrf_padded_tile,
    potrf_relabel_block,
)
from distrib_la._native2d import (
    batched_distributed_potrs as native2d_potrs,
    cholesky as native2d_cholesky,
)
from distrib_la.block_inverse import block_cholesky_factor, block_potrs
from distrib_la import loader as _loader
has_target = _loader.has_target
from distrib_la.plan import ANALYTIC_TILE_BYTES
from distrib_la.resolve import mesh_key, mesh_platform

_REAL_COMPLEX_BRIDGE: dict = {}


def potrf_padded_extent(n: int, mesh: Mesh, *, for_mesh: bool = True) -> int:
    """Pad ``n`` for 2D face Cholesky + point-sharded contractions.

    * Always divisible by ``lcm(Px, Py)`` (and by ``P = Px * Py`` when ``for_mesh``
      is True so ``N_pad / P`` point sharding is exact).
    * On square meshes ``Px == Py > 1`` with ``local = N_pad / Px > 256``, pads
      ``local`` via :func:`potrf_padded_tile` so ``batched_potrf_ffi.cc`` never
      collapses to prime/rough block sizes ``mb = 1..7``.
    """
    n_i = max(1, int(n))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if not for_mesh:
        m = px * py // math.gcd(px, py)
        return -(-n_i // m) * m
    p_tot = px * py
    n_pad = -(-n_i // p_tot) * p_tot
    if px == py and px > 1:
        local = n_pad // px
        if local > 256:
            local = potrf_padded_tile(local, multiple=py, min_block=128)
            n_pad = local * px
    return int(n_pad)


_ORIG_MESH_PLATFORM = mesh_platform


def _mesh_plat(mesh) -> str:
    """Read ``mesh_platform(mesh)``, honoring monkeypatches on either ``_cholesky_face`` or ``distrib_la``."""
    if mesh_platform is not _ORIG_MESH_PLATFORM:
        return mesh_platform(mesh)
    import sys
    mod = sys.modules.get("distrib_la")
    fn = getattr(mod, "mesh_platform", mesh_platform) if mod is not None else mesh_platform
    return fn(mesh)


def _platform_leg(platform: str):
    """Resolve the :class:`lxkit.PlatformLeg` for a platform key (case-insensitive)."""
    from lxkit import leg_for_platform
    return leg_for_platform(platform)


@dataclass(frozen=True)
class CholeskyFacePlan:
    """Resolved distributed face Cholesky plan and provider capabilities."""

    backend: str
    supports_transposed: bool
    has_effective_block: bool
    context_layouts: int = 1

    def describe_block(self, n_pad: int, px: int, py: int) -> str:
        """Optional block-size suffix for reporting (e.g. ``', mb=...'`` on cuSOLVERMp)."""
        if not self.has_effective_block:
            return ""
        mb = potrf_effective_block(
            int(n_pad), int(n_pad) // int(px), int(n_pad) // int(py), int(px), int(py),
        )
        return f", mb={mb}"


def _cholesky_face_plan_for(backend: str) -> CholeskyFacePlan:
    is_csmp = str(backend) == "cusolvermp"
    return CholeskyFacePlan(
        backend=str(backend),
        supports_transposed=is_csmp,
        has_effective_block=is_csmp,
        context_layouts=1,
    )


def plan_cholesky_face(
    mesh,
    *,
    requested: str = "auto",
    solver_mode: str = "auto",
    mesh_solver: str = "distributed",
    provider_name: str | None = None,
) -> CholeskyFacePlan | None:
    """Resolve the distributed face Cholesky plan for ``mesh``, or ``None`` when LU should run."""
    mode = str(solver_mode or "auto").strip().lower()
    ms = str(mesh_solver or "distributed").strip().lower()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if mode == "lu":
        return None
    if ms == "native2d_chol":
        return _cholesky_face_plan_for("native2d")
    if mode == "cholesky":
        if not (px == py or provider_name == "native2d"):
            return None
        if not hasattr(mesh, "devices"):
            try:
                plat = _mesh_plat(mesh)
            except Exception:  # noqa: BLE001
                plat = ""
            is_csmp = (provider_name == "cusolvermp") or (
                provider_name == "distributed" and _has_distributed_cholesky(plat)
            )
            return _cholesky_face_plan_for("cusolvermp" if is_csmp else "native2d")
        req = requested if requested != "auto" else (
            "cusolvermp" if (provider_name == "cusolvermp" and px == py) else "auto"
        )
        return _cholesky_face_plan_for(resolve_cholesky_face_backend(mesh, req))
    if ms == "native2d" or provider_name is None or px != py:
        return None
    if not hasattr(mesh, "devices"):
        try:
            plat = _mesh_plat(mesh)
        except Exception:  # noqa: BLE001
            plat = ""
        is_csmp = (provider_name == "cusolvermp") or (
            provider_name == "distributed" and _has_distributed_cholesky(plat)
        )
        return _cholesky_face_plan_for("cusolvermp") if is_csmp else None
    from distrib_la.resolve import list_backends
    bk = str(resolve_cholesky_face_backend(mesh, requested))
    if bk == "cusolvermp":
        return _cholesky_face_plan_for("cusolvermp")
    if bk in ("cusolvermp", "native2d") and str(list_backends("cholesky", mesh).get(bk, "")).startswith("available"):
        return _cholesky_face_plan_for(bk)
    return None


def _has_distributed_cholesky(platform: str) -> bool:
    """True when ``platform``'s leg provides a native distributed Cholesky provider."""
    leg = _platform_leg(platform)
    return bool(getattr(leg, "has_distributed_cholesky", leg.key == "CUDA"))


def resolve_cholesky_face_backend(mesh: Mesh, requested: str = "auto") -> str:
    """Resolve the face Cholesky + ``potrs`` backend for ``mesh``."""
    req = str(requested or "auto").lower()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    plat = _mesh_plat(mesh)
    has_dist_chol = _has_distributed_cholesky(plat)
    if req in ("auto", "distributed"):
        if has_dist_chol and px == py and px >= 2 and px * py == jax.process_count():
            from distrib_la.loader import probe_target
            for target in (_POTRF_TARGET, _POTRS_TARGET):
                usable, why = probe_target(target, plat)
                if not usable:
                    raise RuntimeError(
                        f"GATE cholesky_face_cusolvermp_unavailable: cuSOLVERMp FFI handler "
                        f"{target!r} is not usable on {px}x{py} {plat} mesh ({why}); "
                        "production never silently falls back to native2d "
                        "(pass backend='native2d' explicitly for diagnostics/tests)."
                    )
            return "cusolvermp"
        return "native2d"
    if req in ("cusolvermp", "native2d"):
        if req == "cusolvermp":
            if not has_dist_chol:
                raise ValueError(
                    f"cholesky_factor(backend='cusolvermp') requires a CUDA mesh with "
                    f"distributed Cholesky support; got {plat!r}")
            if px != py or px < 2:
                raise ValueError(
                    f"cholesky_factor(backend='cusolvermp') requires a square true-2D mesh "
                    f"(px == py >= 2); got {px}x{py}")
            from distrib_la.loader import probe_target
            for target in (_POTRF_TARGET, _POTRS_TARGET):
                usable, why = probe_target(target, plat)
                if not usable:
                    raise RuntimeError(
                        f"cholesky_factor(backend='cusolvermp') requested but FFI handler "
                        f"{target!r} is not usable: {why}")
            ndev = int(mesh.devices.size)
            nproc = int(jax.process_count())
            if px * py != nproc or ndev != nproc:
                raise ValueError(
                    f"cholesky_factor(backend='cusolvermp') requires one JAX process per mesh "
                    f"device ({px}x{py} = {ndev} devices, got {nproc} process(es))")
        return req
    raise ValueError(f"unknown cholesky face backend {requested!r}; expected auto, cusolvermp, or native2d")


def cholesky_workspace_bytes(mesh: Mesh, n_pad: int, backend: str = "auto", *, itemsize: int = 16) -> float:
    """Conservative per-rank device workspace estimate for distributed ``potrf`` + ``potrs``."""
    plat = _mesh_plat(mesh)
    leg = _platform_leg(plat)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    elem_b = max(1, int(itemsize))
    if _has_distributed_cholesky(plat):
        bk = resolve_cholesky_face_backend(mesh, backend)
        if bk == "cusolvermp":
            if px != py:
                return 0.0
            local = max(1, int(n_pad) // max(1, px))
            mb = potrf_effective_block(int(n_pad), local, local, px, py)
            # Relabeled cuSOLVERMp potrf workspace scales O((local + mb) * mb); floor at 512 MiB
            # to cover cuSOLVERMp internal descriptors/scratch buffers on A100-80GB.
            return float(max(512 << 20, int(10 * (local + mb) * mb * elem_b)))
    if getattr(leg, "accelerator", False):
        tile = float(elem_b) * (int(n_pad) // max(1, px)) * (int(n_pad) // max(1, py))
        if px == py:
            # Square non-cuSOLVERMp accelerators (e.g. ROCm Frontier) run
            # block_cholesky_factor + block_potrs: 1 face tile for Hermitianization/split
            # working set + SUMMA panel workspace bounded by panel_budget_bytes.
            panel_cap = float(memory.panel_budget_bytes(
                0.10, floor=64 << 20, ceil=ANALYTIC_TILE_BYTES,
            ))
            return float(tile) + min(float(tile), panel_cap)
        # Rectangular native2d fallback: dense_to_tiles + L_tiles holds ~2 extra face tiles.
        return float(2.0 * tile)
    return 0.0


def cholesky_factor(
    A: jax.Array,
    *,
    mesh: Mesh,
    backend: str = "auto",
    transposed: bool = False,
    donate: bool = False,
):
    """Factor Hermitian positive-definite stack ``A (nq, N, N)`` on the 2D face.

    Returns ``(L_handle, backend_name)``.  Pass ``L_handle`` directly into
    :func:`cholesky_solve` for repeated triangular solves with zero extra
    factorizations and zero permutation mismatch.  ``A`` is preserved by default
    (``donate=False``); pass ``donate=True`` to donate ``A`` in place on
    ``backend='cusolvermp'`` (safely ignored on ``native2d``).
    """
    bk = resolve_cholesky_face_backend(mesh, backend)
    if bk == "cusolvermp":
        return (
            batched_distributed_cholesky(
                A, mesh=mesh, transposed=bool(transposed), donate=bool(donate),
            ),
            "cusolvermp",
        )
    if transposed:
        raise ValueError("cholesky_factor(transposed=True) is only supported on backend='cusolvermp'")
    if int(mesh.shape["x"]) == int(mesh.shape["y"]):
        return block_cholesky_factor(A, mesh=mesh), "native2d"
    return native2d_cholesky(A, mesh=mesh), "native2d"


def _real_complex_rhs_bridge(mesh: Mesh):
    """Rank-local ``[Re(B), Im(B)]`` split/join on ``P(None, 'x', 'y')`` for real ``L`` + complex ``B``."""
    key = mesh_key(mesh)
    hit = _REAL_COMPLEX_BRIDGE.get(key)
    if hit is None:
        face = P(None, "x", "y")

        def _split_local(b_loc):
            return jnp.concatenate((jnp.real(b_loc), jnp.imag(b_loc)), axis=2)

        def _join_local(x_re_im):
            half = x_re_im.shape[2] // 2
            return lax.complex(x_re_im[:, :, :half], x_re_im[:, :, half:])

        hit = (
            jax.jit(shard_map(_split_local, mesh=mesh, in_specs=face, out_specs=face, check_vma=False)),
            jax.jit(shard_map(_join_local, mesh=mesh, in_specs=face, out_specs=face, check_vma=False)),
        )
        _REAL_COMPLEX_BRIDGE[key] = hit
    return hit


def cholesky_solve(
    L,
    B: jax.Array,
    *,
    mesh: Mesh,
    backend: str = "auto",
    donate: bool = False,
) -> jax.Array:
    """Solve ``A[q] X[q] = B[q]`` on ``P(None, 'x', 'y')`` reusing ``L`` from :func:`cholesky_factor`.

    When ``L`` is real ``float64`` (e.g. a real-symmetric TRIM ``q`` factor) and ``B`` is complex
    ``complex128``, solves ``[Re(B), Im(B)]`` in one real ``dpotrs`` call with zero extra
    communication and recombines ``Re(X) + i Im(X)``.  ``B`` is preserved by default
    (``donate=False``); pass ``donate=True`` to donate ``B`` in place on ``cusolvermp``.
    """
    l_raw = L.raw if isinstance(L, CusolverMpBatchedLowerL) else L
    use_block = (
        not isinstance(L, CusolverMpBatchedLowerL)
        and int(mesh.shape["x"]) == int(mesh.shape["y"])
    )
    if (jnp.issubdtype(l_raw.dtype, jnp.floating)
            and jnp.issubdtype(B.dtype, jnp.complexfloating)):
        split_fn, join_fn = _real_complex_rhs_bridge(mesh)
        b_real = split_fn(B).astype(l_raw.dtype)
        try:
            x_real = (
                batched_distributed_potrs(L, b_real, mesh=mesh, donate=True)
                if isinstance(L, CusolverMpBatchedLowerL)
                else (block_potrs(L, b_real, mesh=mesh) if use_block
                      else native2d_potrs(L, b_real, mesh=mesh))
            )
        finally:
            if (not isinstance(b_real, jax.core.Tracer)
                    and isinstance(b_real, jax.Array)
                    and not b_real.is_deleted()):
                b_real.delete()
        try:
            return join_fn(x_real)
        finally:
            if (not isinstance(x_real, jax.core.Tracer)
                    and isinstance(x_real, jax.Array)
                    and not x_real.is_deleted()):
                x_real.delete()
    if isinstance(L, CusolverMpBatchedLowerL):
        return batched_distributed_potrs(L, B, mesh=mesh, donate=bool(donate))
    if use_block:
        return block_potrs(L, B, mesh=mesh)
    return native2d_potrs(L, B, mesh=mesh)


def cholesky_handle_raw(L) -> tuple[jax.Array, bool]:
    """Return ``(raw_device_array, is_cusolvermp_handle)`` for host-staging / recycling."""
    if isinstance(L, CusolverMpBatchedLowerL):
        return L.raw, True
    return L, False


def wrap_cholesky_handle(
    raw: jax.Array,
    *,
    mesh: Mesh,
    n: int,
    nbatch: int,
    is_cusolvermp: bool | None = None,
    transposed_handle: bool | None = None,
):
    """Re-wrap a host-restored device array back into a handle accepted by :func:`cholesky_solve`."""
    use_csmp = bool(transposed_handle) if transposed_handle is not None else bool(is_cusolvermp)
    if not use_csmp:
        return raw
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    return CusolverMpBatchedLowerL(
        raw=raw, mesh=mesh, n=int(n), mb=int(n) // px, nb=int(n) // py, nbatch=int(nbatch))


__all__ = [
    "CholeskyFacePlan",
    "plan_cholesky_face",
    "cholesky_factor",
    "cholesky_solve",
    "cholesky_workspace_bytes",
    "cholesky_handle_raw",
    "wrap_cholesky_handle",
    "resolve_cholesky_face_backend",
    "potrf_padded_extent",
    "potrf_padded_tile",
    "potrf_relabel_block",
    "potrf_effective_block",
]
