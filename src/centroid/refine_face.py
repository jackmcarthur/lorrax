"""The face step: the Coulomb objective and its gradient with every mu x mu object sharded over the device mesh.

The objective is the one of :mod:`centroid.refine_objective` (``J = (J_v + J_x) / 2``, Eqs. 3-5 there), to
round-off.  Zero ``N x pairs`` intermediate tensors and zero persistent ``dX/du`` arrays are ever materialized:

* **Orbitals**: ``u_grid`` (or direct plane-wave coefficients) is sharded over ``(k, channel_block)`` across all
  ``P`` devices so no GPU idles even when ``n_k < P``; when TRS k-partners are provided on ``read_psi_G``, only
  the TRS-irreducible k-points are stored on grids and ``-k`` is derived pointwise via ``T`` (exact ``1e-16``).
  Forward evaluation uses ``es_nufft.eval_bloch_nufft`` (or point-chunked ``<= 512 MiB`` direct plane-wave sum),
  and backward pullback uses ``es_nufft.pull_bloch_nufft`` (zero ``dX/du`` storage).  On the whole-mesh route,
  ``X_loc (n_k, n_b, n_s, N_pad)`` stays point-sharded ``P(None, None, None, ('x', 'y'))`` (``O(1/P)`` per GPU).
* **Zero-pairs contractions & analytic Wirtinger gradient**: ``_forms`` and ``_rhs`` contract ``k`` by ``k``
  (tiled in ``<= 128 MiB`` GEMMs), never forming ``(n_k, K_L, K_R, N)``; the cotangent ``dS/dX`` is computed by
  the exact closed-form Wirtinger formula (zero reverse-mode AD tape).  ``J_v`` and ``J_x`` are computed from the
  guaranteed-nonnegative variational residual norms ``||c - conj(T^a)||^2 + lam ||a||^2`` and ``||D(c - conj(T^a))||^2``
  (zero catastrophic ``1 - 2*caps`` cancellation, 2nd-order consistent with ``dS/dX``).
* **Subtiled 1-q pair Gram & distributed Cholesky + Recycled Block-PCG**:
  - ``owners`` route: whole ``G_q`` on their q owners when ``4 * 16 * N_pad^2 <= 0.5 * card``.
  - ``mesh`` route: ``G_q + lam`` is built 1-q at a time on the 2D face in ``<= 128 MiB`` subtiles (``~1.15 x tile``
    peak regardless of ``n_s``).  On square meshes with distributed Cholesky (``cuSOLVERMp potrf + potrs`` on CUDA,
    or ``native2d`` Cholesky/potrs), ``G_q + lam`` is factored **once** in-place (with prime-tile padding ensuring
    ``mb_eff >= 128`` and transposed-Gram handoff skipping the extra tile copy) and reused for both ``a`` and ``z``.
    Rank-local ``L_q`` shards are optionally cached in host RAM (streamed in ``<= 256 MiB`` slices) to precondition
    matrix-free batched PCG on subsequent L-BFGS evaluations (exact to ``rtol <= 1e-10``), automatically refreshing
    with a fresh subtiled Gram + ``potrf`` whenever displacement is large or PCG exceeds ``max_iters``.
    Non-square meshes (or explicit ``solve_lu`` stand-ins) cleanly use ``distrib_la.plan("solve_lu", ...)``.
* **Streamed exact-band validation**: :func:`exchange_sums_face` solves for the validation fit coefficients (reusing
  cached ``L_q`` when at the same points) and streams exact bands in bounded band & point chunks, keeping nothing of
  the exact bands on devices between calls.
"""
from __future__ import annotations

import math
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding

from common.collectives import device_put_process_local, ordered_psum
from . import es_nufft as _en
from .refine_objective import RefineProblem, RefineValue, _g_bounds_from_miller, _rank_hbm_budget_bytes

_PROGRAMS: dict = {}
_STATE: dict = {}          # device tables & host PCG preconditioner cache (:func:`release` empties it)
_PROVIDERS: dict = {}      # per (mesh, extent, name asked): what distrib_la's distributed solver resolves to
MESH_SOLVER = "distributed"    # distributed backend: cuSOLVERMp (CUDA), ScaLAPACK (CPU), native2d (ROCm)
MESH_FACE_FRACTION = 0.5       # share of a card the Gram faces of one q group may fill during a solve
MESH_FACE_COPIES = 3           # LU solve copies (stack, copy, solver work); Cholesky 1-q uses MESH_CHOL_COPIES
MESH_CHOL_COPIES = 2           # Cholesky 1-q copies (1 face tile + subtiles/workspace headroom)
_MAX_SOURCES = 2               # orbital sources kept (one reader per descent)
_MAX_Q_TABLES = 2              # q tables kept: descent and validation probes
_GRID_BUILD_BYTES = 2 << 30    # channel chunk during grid build (keeps transients bounded)
_CAPS_TILE_BYTES = 256 << 20   # (left bands x probes, n_s N_loc) tile of the exchange sums
_EXACT_PHASE_BYTES = 512 << 20 # phase matrix cap (<= 512 MiB PJRT safe) for exact bands & direct eval/pull
_CONTRACTION_TILE_BYTES = 128 << 20  # max GEMM working buffer inside _forms / _rhs / _analytic_grad
_SUBTILE_BYTES = 128 << 20     # max (sub_i x sub_j) subtile inside _gram_subtiled_program
_HOST_STAGE_BYTES = 256 << 20  # max chunk for D2H / H2D staging of recycled L_q (<= 512 MiB PJRT rule)
_PCG_RTOL = 1e-11
_PCG_XTOL = 1e-10
_PCG_RTOL_FLOOR = 1e-13
_PCG_FREEZE_TOL = 1e-14
_PCG_MAX_RESTARTS = 2
_PCG_MAX_ITERS = 40
_PCG_MAX_DISP = 0.015          # fractional coordinate shift above which PCG skips straight to fresh potrf
_PCG_HOST_FRACTION = 0.45      # max fraction of per-rank available host RAM for cached L_q preconditioners
_VALUE_SLACK = 1e-6            # round-off allowed on the bounds of check_values
FACE_MESH_SOLVER = "auto"      # "auto" (Cholesky on CUDA square mesh), "cholesky", or "lu"
FACE_PCG_RECYCLE: bool | None = None  # None: auto-enable when N_pad >= 1024; bool forces on/off


def _safe_delete_arr(arr) -> None:
    """Idempotently delete a device array, Cholesky handle, or ``lu_fallback`` tuple."""
    if arr is None:
        return
    if isinstance(arr, tuple) and arr and arr[0] == "lu_fallback":
        if len(arr) > 2:
            _safe_delete_arr(arr[2])
        return
    raw = arr.raw if hasattr(arr, "raw") else arr
    if isinstance(raw, jax.Array) and not raw.is_deleted():
        raw.delete()


def release() -> None:
    """Drop the device tables (orbital sources, couplings, mesh setup, PCG cache); compiled programs stay."""
    pcg = _STATE.get("pcg_cache")
    if isinstance(pcg, dict):
        for store_k in ("a_prev", "z_prev"):
            store = pcg.get(store_k)
            if isinstance(store, dict):
                for _v in store.values():
                    _safe_delete_arr(_v)
                store.clear()
        for host_k in ("L_host", "u_ref", "coup_refs"):
            if isinstance(pcg.get(host_k), dict):
                pcg[host_k].clear()
    sources = _STATE.get("sources")
    if isinstance(sources, dict):
        for src in sources.values():
            if isinstance(src, dict):
                for _v in src.values():
                    _safe_delete_arr(_v)
    q_tables = _STATE.get("q_tables")
    if isinstance(q_tables, dict):
        for entry in q_tables.values():
            # entry is (caller_couplings, n_log, owned_dict); never delete caller_couplings
            tbl = entry[2] if isinstance(entry, tuple) and len(entry) >= 3 else None
            if isinstance(tbl, dict):
                for k_t, v_t in tbl.items():
                    if k_t == "groups" and isinstance(v_t, dict):
                        for grp_list in v_t.values():
                            for grp in grp_list:
                                if isinstance(grp, dict):
                                    for _gv in grp.values():
                                        _safe_delete_arr(_gv)
                    else:
                        _safe_delete_arr(v_t)
    _STATE.clear()


def clear_refine_face_caches() -> None:
    """Release all module-level refine_face device caches, compiled programs, and cached plans (runtime hook)."""
    release()
    _PROGRAMS.clear()
    _PROVIDERS.clear()
    _CARD.clear()


_CARD: dict = {}           # per mesh: the bytes of one card that every process agreed on (card_bytes)


def card_bytes(mesh, limit: float | None = None) -> float:
    """Bytes of one card as EVERY process takes them, for all device-program & memory decisions."""
    if limit:
        return float(limit)
    if mesh not in _CARD:
        from common.collectives import all_gather_processes
        mine = np.array([float(_rank_hbm_budget_bytes(mesh))], dtype=np.float64)
        _CARD[mesh] = float(np.min(np.asarray(all_gather_processes(mine), dtype=np.float64)))
    return _CARD[mesh]


def _agreed_sum_small(a, axes, n_dev: int):
    """Bitwise-identical rank-ordered sum via ``all_gather`` for tiny scalars/vectors driving control flow."""
    if n_dev <= 1:
        return a
    return jnp.sum(lax.all_gather(a, axes, axis=0, tiled=False), axis=0)


def _agreed_sum_2d(a, mesh):
    """Bitwise-identical 2-stage rank-ordered sum (``O(sqrt(P))`` gather scratch) for ``(N, 3)`` gradients."""
    out = a
    for ax in mesh.axis_names:
        if int(mesh.shape[ax]) > 1:
            out = jnp.sum(lax.all_gather(out, ax, axis=0, tiled=False), axis=0)
    return out


def _cgroup_avail_bytes() -> float | None:
    """Available bytes under Linux cgroup v2/v1 memory cap, or ``None`` when uncapped/unreadable."""
    for max_p, cur_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            with open(max_p, encoding="utf-8") as fh:
                raw = fh.read().strip()
            if not raw or raw == "max":
                continue
            limit = int(raw)
            if limit <= 0 or limit >= (1 << 60):
                continue
            used = 0
            try:
                with open(cur_p, encoding="utf-8") as fh:
                    used = int(fh.read().strip())
            except (OSError, ValueError):
                used = 0
            return float(max(0, limit - max(0, used)))
        except (OSError, ValueError):
            continue
    return None


def _default_ranks_per_node(mesh) -> int:
    """Platform-aware fallback MPI ranks-per-node when scheduler env vars are unavailable.

    Uses ``jax.local_device_count()`` when multiple local devices are visible to the process, and
    defaults to ``8`` on ROCm (Frontier MI250X: 8 GCDs/node) or ``4`` on CUDA/other platforms when
    per-rank device masking hides sibling devices (``local_device_count() <= 1``).
    """
    from distrib_la import mesh_platform
    try:
        plat = str(mesh_platform(mesh) or "").upper()
    except Exception:
        plat = ""
    plat_default = 8 if plat == "ROCM" else 4
    try:
        local_cnt = int(jax.local_device_count())
    except Exception:
        local_cnt = 0
    if plat == "ROCM":
        est = max(local_cnt, 8) if local_cnt > 1 else 8
    elif plat == "CUDA":
        est = max(local_cnt, 4) if local_cnt > 1 else 4
    else:
        est = local_cnt if local_cnt > 1 else plat_default
    return max(1, min(int(est), max(1, int(jax.process_count()))))


def _host_ram_per_rank_bytes(mesh) -> float:
    """Agreed conservative host RAM per rank (bytes), capped by cgroup memory limits when finite."""
    from common.collectives import all_gather_processes
    n_local = max(1, sum(1 for d in mesh.devices.flat if d.process_index == jax.process_index()))
    # When multiple ranks share a node (e.g., 4 MPI ranks on Perlmutter or 8 GCD ranks on Frontier),
    # read scheduler ranks/node env vars first, else fall back to a platform-aware device count.
    ranks_per_node = 1
    if jax.process_count() > 1:
        env_rpn = (
            os.environ.get("SLURM_NTASKS_PER_NODE")
            or os.environ.get("SLURM_TASKS_PER_NODE")
            or os.environ.get("PALS_LOCAL_SIZE")
            or os.environ.get("PMI_LOCAL_SIZE")
            or os.environ.get("OMPI_COMM_WORLD_LOCAL_SIZE")
            or os.environ.get("MPI_LOCALNRANKS")
        )
        if env_rpn:
            try:
                ranks_per_node = max(1, int(str(env_rpn).split("(")[0].split(",")[0]))
            except ValueError:
                ranks_per_node = _default_ranks_per_node(mesh)
        else:
            ranks_per_node = _default_ranks_per_node(mesh)
    avail_kb = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            info = {}
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1])
            avail_kb = info.get("MemAvailable", info.get("MemTotal", 0))
    except OSError:
        avail_kb = 0
    cg_avail = _cgroup_avail_bytes()
    has_avail = (avail_kb > 0) or (cg_avail is not None)
    avail_bytes = float(avail_kb) * 1024.0 if avail_kb > 0 else 0.0
    if cg_avail is not None:
        avail_bytes = min(avail_bytes, cg_avail) if avail_kb > 0 else cg_avail
    per_rank = avail_bytes / max(1, ranks_per_node * n_local) if has_avail else 16e9
    if jax.process_count() > 1:
        arr = np.array([per_rank], dtype=np.float64)
        per_rank = float(np.min(np.asarray(all_gather_processes(arr), dtype=np.float64)))
    return per_rank


def _padded_extent(n: int, mesh, *, for_mesh: bool = False) -> int:
    """Pad point/probe extent to the mesh.

    When ``for_mesh=True``, uses :func:`distrib_la.potrf_padded_extent` so ``N_pad`` is divisible by
    ``P = Px * Py`` (exact point sharding) AND ``local = N_pad / Px`` has a ``>= 128`` relabel block on
    square meshes (preventing prime-tile ``mb = 1..7`` collapse in ``batched_potrf_ffi.cc``).
    """
    if for_mesh:
        from distrib_la import potrf_padded_extent
        return int(potrf_padded_extent(int(n), mesh, for_mesh=True))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = px * py // math.gcd(px, py)
    return -(-int(n) // m) * m


def _resolve_mesh_cholesky_backend(mesh, provider_name: str | None) -> str | None:
    """Return the 2D distributed Cholesky (``potrf`` + ``potrs``) backend for ``mesh``, or ``None`` for LU.

    Honors explicit overrides:
    - ``FACE_MESH_SOLVER == "lu"`` -> ``None`` (forces ``solve_lu``);
    - ``MESH_SOLVER == "native2d_chol"`` -> ``"native2d"``;
    - ``FACE_MESH_SOLVER == "cholesky"`` -> distributed Cholesky on square meshes or ``native2d``;
    - explicit ``MESH_SOLVER == "native2d"`` -> ``None`` (preserves the ``solve_lu`` stand-in path for LU tests).

    Under the default ``MESH_SOLVER == "distributed"`` and ``FACE_MESH_SOLVER == "auto"``, queries
    :func:`distrib_la.resolve_cholesky_face_backend` and :func:`distrib_la.list_backends` on any square mesh
    with a valid distributed provider (CUDA ``cusolvermp``, ROCm ``native2d``/ELPA, CPU ``scalapack``).
    """
    mode = str(FACE_MESH_SOLVER or "auto").strip().lower()
    if mode == "lu":
        return None
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if MESH_SOLVER == "native2d_chol":
        return "native2d"
    if mode == "cholesky":
        if not (px == py or provider_name == "native2d"):
            return None
        if not hasattr(mesh, "devices"):
            return "cusolvermp" if provider_name == "cusolvermp" else "native2d"
        from distrib_la import resolve_cholesky_face_backend
        req = "cusolvermp" if (provider_name == "cusolvermp" and px == py) else "auto"
        return str(resolve_cholesky_face_backend(mesh, req))
    if MESH_SOLVER == "native2d":
        return None
    if provider_name is None or px != py:
        return None
    if not hasattr(mesh, "devices"):
        return "cusolvermp" if provider_name == "cusolvermp" else None
    from distrib_la import list_backends, resolve_cholesky_face_backend
    bk = str(resolve_cholesky_face_backend(mesh, "auto"))
    if bk == "cusolvermp":
        return "cusolvermp"
    avail = list_backends("cholesky", mesh)
    if bk in ("cusolvermp", "native2d") and str(avail.get(bk, "")).startswith("available"):
        return bk
    return None


def _use_mesh_cholesky(mesh, provider_name: str | None) -> bool:
    """Whether the whole-mesh route uses single-factorization distributed Cholesky (``potrf + 2*potrs``)."""
    return _resolve_mesh_cholesky_backend(mesh, provider_name) is not None


def _pcg_recycle_enabled(n_pad: int, use_chol: bool) -> bool:
    """Whether host-staged ``L_q`` recycling with matrix-free PCG is enabled on the mesh route."""
    if not use_chol:
        return False
    if FACE_PCG_RECYCLE is not None:
        return bool(FACE_PCG_RECYCLE)
    return int(n_pad) >= 1024


# ── (k, channel_block) grid layout & TRS partner helpers ──────────────────────────────────────────────────────────────
def _kb_grid_layout(nk_stored: int, n_ch: int, n_dev: int) -> tuple[int, int, int, int]:
    """``(n_blk, ch_loc, n_ch_pad, n_slots)`` for balanced ``(k, channel_block)`` sharding over ``n_dev`` devices.

    Every device owns ``slots_per_dev = n_slots // n_dev`` grids of ``ch_loc`` channels with ZERO idle GPUs
    even when ``nk_stored < n_dev`` (e.g. ``nk=1`` or ``nk=5`` on ``P=16``).
    """
    nk_i = max(1, int(nk_stored))
    nd = max(1, int(n_dev))
    nc = max(1, int(n_ch))
    n_blk = nd // math.gcd(nk_i, nd)
    ch_loc = -(-nc // n_blk)
    n_ch_pad = ch_loc * n_blk
    n_slots = nk_i * n_blk
    return n_blk, ch_loc, n_ch_pad, n_slots


def grid_bytes_per_device(n_k: int, n_channels: int, g_bounds, n_dev: int, w: int, sigma: float) -> int:
    """Bytes of the interpolation grids one device holds under balanced ``(k, channel_block)`` sharding."""
    n_blk, ch_loc, _, n_slots = _kb_grid_layout(int(n_k), int(n_channels), max(1, int(n_dev)))
    slots_per_dev = n_slots // max(1, int(n_dev))
    return slots_per_dev * _en.nufft_grid_bytes(ch_loc, g_bounds, w=int(w), sigma=float(sigma))


def _trs_expand_x(x_ibz, trs_parent, trs_is_conj):
    """Expand ``X_ibz (nk_ibz, nb, ns, N_loc)`` to full-BZ ``X (nk, nb, ns, N_loc)`` via exact pointwise ``T``."""
    x_raw = x_ibz[trs_parent]                                               # (nk, nb, ns, N_loc)
    ns = int(x_ibz.shape[2])
    if ns == 1:
        x_t = jnp.conj(x_raw)
    elif ns == 2:
        x_t = jnp.stack([jnp.conj(x_raw[:, :, 1, :]), -jnp.conj(x_raw[:, :, 0, :])], axis=2)
    else:
        raise ValueError(f"_trs_expand_x supports nspinor 1 or 2; got {ns}")
    return jnp.where(trs_is_conj[:, None, None, None], x_t, x_raw)


def _trs_fold_gx(gx_full, trs_parent, trs_is_conj, nk_ibz: int):
    """Exact Wirtinger adjoint of :func:`_trs_expand_x`: fold ``gX (nk, nb, ns, N_loc)`` onto ``nk_ibz`` parents."""
    ns = int(gx_full.shape[2])
    if ns == 1:
        g_t = jnp.conj(gx_full)
    elif ns == 2:
        g_t = jnp.stack([-jnp.conj(gx_full[:, :, 1, :]), jnp.conj(gx_full[:, :, 0, :])], axis=2)
    else:
        raise ValueError(f"_trs_fold_gx supports nspinor 1 or 2; got {ns}")
    g_mapped = jnp.where(trs_is_conj[:, None, None, None], g_t, gx_full)
    out = jnp.zeros((int(nk_ibz),) + gx_full.shape[1:], dtype=gx_full.dtype)
    return out.at[trs_parent].add(g_mapped)


# ── orbitals at the points (zero dX/du storage, <= 512 MiB direct chunks) ────────────────────────────────────────────
def _x_direct_eval_program(mesh, point_chunk: int, n_pad: int, point_sharded: bool):
    """Values-only plane-wave sum ``X`` in ``<= _EXACT_PHASE_BYTES`` point chunks (never stores ``dX/du``)."""
    key = ("x_direct_eval", mesh, int(point_chunk), int(n_pad), bool(point_sharded))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)

        def local(psi, miller, live, kpts, u):
            n = u.shape[0]
            pc = max(1, min(int(point_chunk), n))
            nt = -(-n // pc)
            u_pad = jnp.pad(u, ((0, nt * pc - n), (0, 0))) if nt * pc > n else u

            def one_k(a):
                c, g, lv, kv = a
                gk = g.astype(jnp.float64) + kv[None, :]
                nb, ns, ng = c.shape
                c2 = c.reshape(nb * ns, ng)

                def one_chunk(u_c):
                    return c2 @ jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u_c.T)), 0.0)
                if nt == 1:
                    val = one_chunk(u_pad)
                else:
                    val = jnp.moveaxis(lax.map(one_chunk, u_pad.reshape(nt, pc, 3)), 0, 1).reshape(nb * ns, nt * pc)
                return val[:, :n].reshape(nb, ns, n)

            x_k = lax.map(one_k, (psi, miller, live, kpts))                 # (nk_loc, nb, ns, n)
            if not point_sharded:
                return x_k
            if int(n_pad) > n:
                x_k = jnp.pad(x_k, ((0, 0), (0, 0), (0, 0), (0, int(n_pad) - n)))
            return lax.all_to_all(x_k, axes, split_axis=3, concat_axis=0, tiled=True) if n_dev > 1 else x_k

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(),),
            out_specs=P(None, None, None, axes) if point_sharded else P(axes), check_vma=False))
    return _PROGRAMS[key]


def _x_direct_pull_program(mesh, point_chunk: int, nk_stored: int, nk_pad: int, point_sharded: bool):
    """Exact direct plane-wave pullback ``dJ/du (N, 3)`` in ``<= _EXACT_PHASE_BYTES`` point chunks (zero ``dX/du``)."""
    key = ("x_direct_pull", mesh, int(point_chunk), int(nk_stored), int(nk_pad), bool(point_sharded))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)

        def local(psi, miller, live, kpts, u, gx):
            n = u.shape[0]
            if point_sharded:
                # gx arrives as (nk_stored, nb, ns, n_loc) at P(None, None, None, axes)
                if int(nk_pad) > int(nk_stored):
                    gx = jnp.pad(gx, ((0, int(nk_pad) - int(nk_stored)), (0, 0), (0, 0), (0, 0)))
                gx_k = (lax.all_to_all(gx, axes, split_axis=0, concat_axis=3, tiled=True)
                        if n_dev > 1 else gx)[..., :n]
            else:
                gx_k = gx
            pc = max(1, min(int(point_chunk), n))
            nt = -(-n // pc)
            u_pad = jnp.pad(u, ((0, nt * pc - n), (0, 0))) if nt * pc > n else u
            gx_pad = jnp.pad(gx_k, ((0, 0), (0, 0), (0, 0), (0, nt * pc - n))) if nt * pc > n else gx_k

            def one_k(acc, a):
                c, g, lv, kv, gk_x = a
                gk = g.astype(jnp.float64) + kv[None, :]                     # (ng, 3)
                nb, ns, ng = c.shape
                c2 = c.reshape(nb * ns, ng)
                g2 = gk_x.reshape(nb * ns, nt * pc)

                def one_chunk(uc_gc):
                    u_c, g_c = uc_gc                                         # (pc, 3), (nb*ns, pc)
                    ph = jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u_c.T)), 0.0)
                    # Sum over bands first: w_g = sum_b g_c[b, u] * c2[b, g] -> (ng, pc)
                    w_g = (c2.T @ g_c) * ph                                  # (ng, pc)
                    # d(exp(2pi i gk.u))/du_d = (2pi i gk_d) * exp(...)
                    return jnp.real((2j * jnp.pi) * (w_g.T @ gk))            # (pc, 3)

                if nt == 1:
                    grad_k = one_chunk((u_pad, g2))
                else:
                    grad_k = lax.map(
                        one_chunk,
                        (u_pad.reshape(nt, pc, 3), jnp.moveaxis(g2.reshape(nb * ns, nt, pc), 1, 0)),
                    ).reshape(nt * pc, 3)
                return acc + grad_k[:n], None

            grad_loc, _ = lax.scan(one_k, jnp.zeros((n, 3), dtype=jnp.float64),
                                   (psi, miller, live, kpts, gx_pad))
            return _agreed_sum_2d(grad_loc, mesh)

        gx_spec = P(None, None, None, axes) if point_sharded else P(axes)
        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(), gx_spec),
            out_specs=P(), check_vma=False))
    return _PROGRAMS[key]


def _x_direct_program(mesh):
    """Legacy wrapper kept for direct callers: returns ``(X, dX)`` in bounded point chunks."""
    key = ("x_direct_legacy", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)

        def local(psi, miller, live, kpts, u):
            n = u.shape[0]
            ng = miller.shape[2]
            pc = max(1, min(n, int(_EXACT_PHASE_BYTES // (48 * max(1, ng)))))
            nt = -(-n // pc)
            u_pad = jnp.pad(u, ((0, nt * pc - n), (0, 0))) if nt * pc > n else u

            def one_k(a):
                c, g, lv, kv = a
                gk = g.astype(jnp.float64) + kv[None, :]
                nb, ns, _ = c.shape
                c2 = c.reshape(nb * ns, ng)

                def one_chunk(u_c):
                    ph = jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u_c.T)), 0.0)
                    val = (c2 @ ph).reshape(nb, ns, pc)
                    dval = jnp.stack([((c2 * ((2j * jnp.pi) * gk[:, d])[None, :]) @ ph).reshape(nb, ns, pc)
                                      for d in range(3)], axis=0)
                    return val, dval

                if nt == 1:
                    v, dv = one_chunk(u_pad)
                else:
                    v_t, dv_t = lax.map(one_chunk, u_pad.reshape(nt, pc, 3))
                    v = jnp.moveaxis(v_t, 0, 2).reshape(nb, ns, nt * pc)
                    dv = jnp.moveaxis(dv_t, 0, 3).reshape(3, nb, ns, nt * pc)
                return v[..., :n], dv[..., :n]
            return lax.map(one_k, (psi, miller, live, kpts))

        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(),),
                                           out_specs=(P(axes), P(axes)), check_vma=False))
    return _PROGRAMS[key]


def _x_values_program(mesh, point_chunk: int):
    """``X (nk_pad, n_b, n_s, N)`` alone by the plane-wave sum, k-sharded, points in chunks of ``point_chunk``."""
    key = ("x_values", mesh, int(point_chunk))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)

        def local(psi, miller, live, kpts, u):
            n = u.shape[0]
            pc = max(1, min(int(point_chunk), n))
            nt = -(-n // pc)
            u_pad = jnp.pad(u, ((0, nt * pc - n), (0, 0))) if nt * pc > n else u

            def one_k(a):
                c, g, lv, kv = a
                gk = g.astype(jnp.float64) + kv[None, :]
                nb, ns, ng = c.shape
                c2 = c.reshape(nb * ns, ng)

                def one_chunk(u_c):
                    return c2 @ jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u_c.T)), 0.0)
                if nt == 1:
                    val = one_chunk(u_pad)
                else:
                    val = jnp.moveaxis(lax.map(one_chunk, u_pad.reshape(nt, pc, 3)), 0, 1).reshape(nb * ns, nt * pc)
                return val[:, :n].reshape(nb, ns, n)
            return lax.map(one_k, (psi, miller, live, kpts))
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(),),
                                           out_specs=P(axes), check_vma=False))
    return _PROGRAMS[key]


def _x_grid_eval_program(mesh, w: int, sigma: float, chunk_bytes: int, nk_stored: int, nb: int, ns: int,
                         n_pad: int, point_sharded: bool):
    """Values-only NUFFT evaluation from ``(k, channel_block)``-sharded ``u_grid`` (never computes ``dX/du``).

    When ``point_sharded=True``, a single ``lax.all_to_all`` transposes directly into
    ``X_loc (nk_stored, nb, ns, N_pad)`` at ``P(None, None, None, axes)`` without ever replicating ``X``.
    """
    key = ("x_grid_eval", mesh, int(w), float(sigma), int(chunk_bytes), int(nk_stored), int(nb), int(ns),
           int(n_pad), bool(point_sharded))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        beta = _en.default_beta(int(w), float(sigma))
        n_ch = int(nb) * int(ns)
        n_blk, ch_loc, n_ch_pad, n_slots = _kb_grid_layout(nk_stored, n_ch, n_dev)

        def local(u_grid, slot_kpts, u):
            n = u.shape[0]
            weights = _en.prepare_eval_weights(u, u_grid.shape[1:4], w=int(w), beta=beta, need_grad=False)

            def one_slot(a):
                u_s, kv = a
                return _en.eval_bloch_nufft(u_s, kv, u, w=int(w), beta=beta,
                                            chunk_bytes=int(chunk_bytes), weights=weights)  # (ch_loc, n)

            vals = lax.map(one_slot, (u_grid, slot_kpts))                   # (slots_per_dev, ch_loc, n)
            if not point_sharded:
                return vals
            if int(n_pad) > n:
                vals = jnp.pad(vals, ((0, 0), (0, 0), (0, int(n_pad) - n)))
            all_slots = lax.all_to_all(vals, axes, split_axis=2, concat_axis=0, tiled=True) if n_dev > 1 else vals
            # all_slots: (n_slots, ch_loc, n_loc) -> (nk_stored, n_ch_pad, n_loc) -> (nk_stored, nb, ns, n_loc)
            n_loc = all_slots.shape[2]
            return all_slots.reshape(int(nk_stored), n_ch_pad, n_loc)[:, :n_ch, :].reshape(
                int(nk_stored), int(nb), int(ns), n_loc)

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(axes), P(axes), P()),
            out_specs=P(None, None, None, axes) if point_sharded else P(axes), check_vma=False))
    return _PROGRAMS[key]


def _x_grid_pull_program(mesh, w: int, sigma: float, chunk_bytes: int, nk_stored: int, nb: int, ns: int,
                         point_sharded: bool):
    """Exact NUFFT adjoint pullback via ``es_nufft.pull_bloch_nufft`` (zero ``dX/du`` storage!)."""
    key = ("x_grid_pull", mesh, int(w), float(sigma), int(chunk_bytes), int(nk_stored), int(nb), int(ns),
           bool(point_sharded))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        beta = _en.default_beta(int(w), float(sigma))
        n_ch = int(nb) * int(ns)
        n_blk, ch_loc, n_ch_pad, n_slots = _kb_grid_layout(nk_stored, n_ch, n_dev)

        def local(u_grid, slot_kpts, u, gx, x_val):
            n = u.shape[0]
            if point_sharded:
                n_loc = gx.shape[3]
                g_flat = gx.reshape(int(nk_stored), n_ch, n_loc)
                x_flat = x_val.reshape(int(nk_stored), n_ch, n_loc)
                if n_ch_pad > n_ch:
                    g_flat = jnp.pad(g_flat, ((0, 0), (0, n_ch_pad - n_ch), (0, 0)))
                    x_flat = jnp.pad(x_flat, ((0, 0), (0, n_ch_pad - n_ch), (0, 0)))
                g_sl = g_flat.reshape(n_slots, ch_loc, n_loc)
                x_sl = x_flat.reshape(n_slots, ch_loc, n_loc)
                g_loc = (lax.all_to_all(g_sl, axes, split_axis=0, concat_axis=2, tiled=True)
                         if n_dev > 1 else g_sl)[..., :n]
                x_loc = (lax.all_to_all(x_sl, axes, split_axis=0, concat_axis=2, tiled=True)
                         if n_dev > 1 else x_sl)[..., :n]
            else:
                g_loc, x_loc = gx, x_val
            weights = _en.prepare_eval_weights(u, u_grid.shape[1:4], w=int(w), beta=beta, need_grad=True)

            def one_slot(acc, a):
                u_s, kv, g_s, x_s = a
                # pull_bloch_nufft computes Re(conj(bar) * dX/du); pass bar = conj(g_s) for Re(g_s * dX/du)
                part = _en.pull_bloch_nufft(
                    u_s, kv, u, jnp.conj(g_s), x_val=x_s, w=int(w), beta=beta,
                    chunk_bytes=int(chunk_bytes), weights=weights)
                return acc + part, None

            grad_loc, _ = lax.scan(one_slot, jnp.zeros((n, 3), dtype=jnp.float64),
                                   (u_grid, slot_kpts, g_loc, x_loc))
            return _agreed_sum_2d(grad_loc, mesh)

        gx_spec = P(None, None, None, axes) if point_sharded else P(axes)
        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(axes), P(axes), P(), gx_spec, gx_spec),
            out_specs=P(), check_vma=False))
    return _PROGRAMS[key]


def _everywhere(mesh):
    key = ("everywhere", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a: a, out_shardings=NamedSharding(mesh, P()))
    return _PROGRAMS[key]


def _as_face(mesh):
    """Declare ``P(None, 'x', 'y')`` on a 1-D mesh where an extent-1 axis was dropped from the spec."""
    key = ("as_face", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a: a, out_shardings=NamedSharding(mesh, P(None, "x", "y")))
    return _PROGRAMS[key]


def _grid_slot_update_dev(dev):
    """In-place donated ``dynamic_update_slice`` for building ``(n_slots_dev, N1, N2, N3, ch_loc)`` (1x HBM)."""
    key = ("grid_slot_upd_dev", id(dev))
    if key not in _PROGRAMS:
        def _refine_update_grid_slot(dst, src, si, ci):
            return lax.dynamic_update_slice(dst, src[None], (si, 0, 0, 0, ci))
        _PROGRAMS[key] = jax.jit(_refine_update_grid_slot, donate_argnums=(0,))
    return _PROGRAMS[key]


def _l_shard_update_dev(dev):
    """In-place donated ``dynamic_update_slice`` for staging ``L_q`` shards H2D (1x HBM, constant compile)."""
    key = ("l_shard_upd_dev", id(dev))
    if key not in _PROGRAMS:
        def _refine_update_l_shard(dst, src, r0):
            return lax.dynamic_update_slice(dst, src, (0, r0, 0))
        _PROGRAMS[key] = jax.jit(_refine_update_l_shard, donate_argnums=(0,))
    return _PROGRAMS[key]


def _l_shard_slice_dev(dev, slice_rows: int):
    """Fixed-shape ``lax.dynamic_slice`` for D2H staging of ``L_q`` shards (1 compile across all strips)."""
    sr = int(slice_rows)
    key = ("l_shard_slice_dev", id(dev), sr)
    if key not in _PROGRAMS:
        def _refine_slice_l_shard(src, r0):
            return lax.dynamic_slice(src, (0, r0, 0), (src.shape[0], sr, src.shape[2]))
        _PROGRAMS[key] = jax.jit(_refine_slice_l_shard)
    return _PROGRAMS[key]


def _band_slice_update_dev(dev):
    """In-place donated ``dynamic_update_slice`` for staging ``(nb, n_s, n_g)`` H2D (1x HBM)."""
    key = ("band_slice_upd_dev", id(dev))
    if key not in _PROGRAMS:
        def _refine_update_band_slice(dst, src, b0):
            return lax.dynamic_update_slice(dst, src, (b0, 0, 0))
        _PROGRAMS[key] = jax.jit(_refine_update_band_slice, donate_argnums=(0,))
    return _PROGRAMS[key]


def _grids_kb_sharded(read_psi_G, miller, live, kpts, shape, k_indices, g_bounds, mesh, w: int, sigma: float,
                      card: float | None = None):
    """Interpolation grids ``U (n_slots, N1, N2, N3, ch_loc)`` sharded over ``(k, channel_block)`` on all axes.

    Every device owns ``slots_per_dev = n_slots // P`` grids of ``ch_loc`` channels (zero idle GPUs even when
    ``len(k_indices) < P``).  Uses lockstep :meth:`ShardedCarriedBands.build_kb_grids` when ``read_psi_G`` is
    backed by ``ShardedCarriedBands`` (zero collective deadlocks) and in-place donated slice updates (1x HBM).
    """
    nb, ns = (int(v) for v in shape)
    nk_stored = len(k_indices)
    axes = tuple(mesh.axis_names)
    by_slot = NamedSharding(mesh, P(axes))
    n_dev = int(mesh.devices.size)
    n_ch = nb * ns
    per_dev = grid_bytes_per_device(nk_stored, n_ch, g_bounds, n_dev, w, sigma)
    card_v = int(card_bytes(mesh, card))
    if per_dev > card_v:
        raise ValueError(
            f"GATE refine_face_grids: got orbital grids of {per_dev / 2.0 ** 30:.1f} GiB per device against "
            f"{card_v / 2.0 ** 30:.1f} GiB on a card; want grids that fit; why: this step interpolates the "
            "orbitals from them; fix: orbitals='direct' (the plane-wave sum), a lower oversampling, or fewer bands")
    n_blk, ch_loc, n_ch_pad, n_slots = _kb_grid_layout(nk_stored, n_ch, n_dev)
    grid = tuple(int(v) for v in _en.oversampled_grid(g_bounds, w=w, sigma=sigma))
    carrier = getattr(read_psi_G, "sharded_carrier", None)
    if carrier is not None:
        carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
        k_slots = [int(slot_of_k[int(k)]) for k in k_indices]
        k_is_conj = [bool(is_conj_of_k[int(k)]) for k in k_indices]
        k_src_full = [int(k_par_of_k[int(k)]) for k in k_indices]
        k_dst_full = [int(k) for k in k_indices]
        return carried.build_kb_grids(
            k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts,
            row_off, row_off + nb, g_bounds, mesh, int(w), float(sigma),
            n_blk=n_blk, ch_loc=ch_loc, n_slots=n_slots, grid=grid,
            grid_build_bytes=_GRID_BUILD_BYTES,
        )

    beta = _en.default_beta(w, sigma)
    n_g = int(miller.shape[1])
    shape_u = (n_slots,) + grid + (ch_loc,)
    per_ch = int(np.prod(grid)) * 16
    raw_ch_step = ch_loc if ch_loc * per_ch <= _GRID_BUILD_BYTES else max(1, int(_GRID_BUILD_BYTES // per_ch))
    ch_step = raw_ch_step
    if ch_step < ch_loc:
        cdiv = max(d for d in range(1, ch_step + 1) if ch_loc % d == 0)
        if cdiv > 1 and cdiv >= max(1, ch_step // 2):
            ch_step = cdiv
    read_ch_slice = getattr(read_psi_G, "read_channel_slice", None)

    shards = []
    k_cache: dict[int, np.ndarray] = {}
    for dev, idx in by_slot.addressable_devices_indices_map(shape_u).items():
        s_sl = idx[0]
        s0 = 0 if s_sl.start is None else int(s_sl.start)
        s1 = int(n_slots) if s_sl.stop is None else int(s_sl.stop)
        upd = _grid_slot_update_dev(dev)
        with jax.default_device(dev):
            piece = jnp.zeros((s1 - s0,) + grid + (ch_loc,), dtype=jnp.complex128)
            for slot in range(s0, s1):
                k_pos, blk = divmod(slot, n_blk)
                k_real = int(k_indices[k_pos])
                c0 = blk * ch_loc
                c1 = min(n_ch, c0 + ch_loc)
                g_k = np.where(live[k_real][:, None], miller[k_real], 0).astype(np.int32)
                raw = np.zeros((ch_loc, n_g), dtype=np.complex128)
                if c0 < c1:
                    if read_ch_slice is not None:
                        got = np.asarray(read_ch_slice(k_real, c0, c1), dtype=np.complex128)
                        raw[:c1 - c0] = np.where(live[k_real][None, :], got, 0.0)
                    else:
                        if k_real not in k_cache:
                            k_cache.clear()
                            arr = np.asarray(read_psi_G(k_real), dtype=np.complex128)
                            k_cache[k_real] = np.where(live[k_real][None, None, :], arr, 0.0).reshape(n_ch, n_g)
                        raw[:c1 - c0] = k_cache[k_real][c0:c1]
                # Uniform ch_loc loop across all ranks (zero-padded tail -> identical compile shapes on every rank!)
                for cs0 in range(0, ch_loc, ch_step):
                    cs1 = min(ch_loc, cs0 + ch_step)
                    part = _en.prepare_sparse(np.ascontiguousarray(raw[cs0:cs1]), g_k, g_bounds,
                                              w=w, sigma=sigma, beta=beta)
                    piece = upd(piece, part, slot - s0, cs0)
                    jax.block_until_ready(piece)
                    part.delete()
            shards.append(piece)
    k_cache.clear()
    out = jax.make_array_from_single_device_arrays(shape_u, by_slot, shards)
    del shards
    return out


def _orbital_source(problem: RefineProblem, mesh, orbitals, card: float | None = None) -> dict:
    """The sharded source of the orbitals of ``problem.read_psi_G``, built once per reader, mesh and route.

    When ``problem.read_psi_G`` carries TRS k-reduction metadata (``trs_k_parents`` and ``trs_k_is_conj``),
    only the ``nk_stored < nk`` TRS-irreducible k-points are placed on devices and the ``-k`` partners are
    generated pointwise via exact ``T`` in ``_orbitals_at`` (saving ``~1.8x`` grid HBM and NUFFT work).
    """
    sources = _STATE.setdefault("sources", {})
    reader = problem.read_psi_G
    key = (id(reader), mesh, orbitals)
    hit = sources.get(key)
    if hit is not None and hit["reader"] is reader:
        return hit
    sources.pop(key, None)
    while len(sources) >= _MAX_SOURCES:
        sources.pop(next(iter(sources)))
    n_dev = int(mesh.devices.size)
    by_k = NamedSharding(mesh, P(tuple(mesh.axis_names)))
    rep = NamedSharding(mesh, P())
    live = np.asarray(problem.live, dtype=bool)
    miller = np.where(live[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    nk = len(kpts)
    psi_shape = getattr(reader, "psi_shape", None)
    if psi_shape is not None:
        nb, ns = int(psi_shape[0]), int(psi_shape[1])
    else:
        nb, ns, _ = (int(v) for v in np.shape(reader(0)))

    # Optional TRS k-reduction (exact pointwise conj / i*sigma_y*conj on X_loc)
    trs_k_idx = getattr(reader, "trs_k_indices", None)
    trs_parent = getattr(reader, "trs_k_parent_pos", None)
    trs_is_conj = getattr(reader, "trs_k_is_conj", None)
    if trs_k_idx is not None and trs_parent is not None and trs_is_conj is not None:
        k_indices = [int(v) for v in trs_k_idx]
        trs_parent_d = device_put_process_local(np.asarray(trs_parent, dtype=np.int32), rep)
        trs_conj_d = device_put_process_local(np.asarray(trs_is_conj, dtype=bool), rep)
    else:
        k_indices = list(range(nk))
        trs_parent_d = trs_conj_d = None
    nk_stored = len(k_indices)
    nk_pad = -(-nk_stored // n_dev) * n_dev
    kpad = nk_pad - nk_stored
    put_k = lambda a: device_put_process_local(
        np.ascontiguousarray(np.pad(a, ((0, kpad),) + ((0, 0),) * (a.ndim - 1))), by_k)

    out = dict(reader=reader, nk=nk, nk_stored=nk_stored, nk_pad=nk_pad, nb=nb, ns=ns,
               k_indices=k_indices, trs_parent=trs_parent_d, trs_is_conj=trs_conj_d,
               ng=int(miller.shape[1]))
    if orbitals == "direct":
        kpts_s = kpts[k_indices]
        miller_s = miller[k_indices]
        live_s = live[k_indices]
        n_g = int(miller.shape[1])
        carrier = getattr(reader, "sharded_carrier", None)
        if carrier is not None:
            carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
            k_slots = [int(slot_of_k[int(k)]) for k in k_indices]
            k_is_conj = [bool(is_conj_of_k[int(k)]) for k in k_indices]
            k_src_full = [int(k_par_of_k[int(k)]) for k in k_indices]
            k_dst_full = [int(k) for k in k_indices]
            psi_d = carried.to_k_sharded_device(
                k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts,
                row_off, row_off + nb, mesh)
        else:
            # Place each process's own k directly to avoid full host stack & > 512 MiB PJRT bursts
            shape_psi = (nk_pad, nb, ns, n_g)
            shards = []
            for dev, idx in by_k.addressable_devices_indices_map(shape_psi).items():
                k0 = 0 if idx[0].start is None else int(idx[0].start)
                k1 = nk_pad if idx[0].stop is None else int(idx[0].stop)
                with jax.default_device(dev):
                    parts = []
                    for pos in range(k0, k1):
                        if pos < nk_stored:
                            arr_k = np.ascontiguousarray(reader(k_indices[pos]), dtype=np.complex128)
                        else:
                            arr_k = np.zeros((nb, ns, n_g), dtype=np.complex128)
                        # Stage in <= 256 MiB band chunks if large (drain per strip to bound PJRT pinned RAM)
                        if arr_k.nbytes <= _HOST_STAGE_BYTES:
                            p_d = device_put_process_local(arr_k, SingleDeviceSharding(dev))
                            jax.block_until_ready(p_d)
                            parts.append(p_d)
                        else:
                            b_step = max(1, min(nb, int(_HOST_STAGE_BYTES // max(1, ns * n_g * 16))))
                            sd = SingleDeviceSharding(dev)
                            upd_b = _band_slice_update_dev(dev)
                            dst_b = jnp.zeros((nb, ns, n_g), dtype=jnp.complex128, device=sd)
                            for b0 in range(0, nb, b_step):
                                start = min(b0, nb - b_step)
                                sl_d = device_put_process_local(
                                    np.ascontiguousarray(arr_k[start:start + b_step]), sd)
                                dst_b = upd_b(dst_b, sl_d, int(start))
                                jax.block_until_ready(dst_b)
                                sl_d.delete()
                            parts.append(dst_b)
                    piece = parts[0][None] if len(parts) == 1 else jnp.stack(parts)
                    del parts
                    shards.append(piece)
            psi_d = jax.make_array_from_single_device_arrays(shape_psi, by_k, shards)
            del shards
        out.update(psi=psi_d, miller=put_k(miller_s), live=put_k(live_s), kpts=put_k(kpts_s))
    else:
        w_k, sigma = orbitals
        g_bounds = _g_bounds_from_miller(miller, live)
        n_blk, ch_loc, _, n_slots = _kb_grid_layout(nk_stored, nb * ns, n_dev)
        slot_kpts_h = np.ascontiguousarray(kpts[k_indices][np.repeat(np.arange(nk_stored), n_blk)])
        out.update(
            u_grid=_grids_kb_sharded(reader, miller, live, kpts, (nb, ns), k_indices, g_bounds, mesh,
                                     int(w_k), float(sigma), card),
            slot_kpts=device_put_process_local(slot_kpts_h, by_k),
            n_blk=n_blk, ch_loc=ch_loc,
        )
    sources[key] = out
    return out


def _orbitals_eval(src: dict, u, n_log: int, n_pad: int, mesh, orbitals, chunk_bytes: int,
                   *, point_sharded: bool):
    """Evaluate orbitals ``X`` at ``u (N, 3)`` (values only — zero ``dX/du``!).

    Returns ``(x_full, x_stored)``:
    - ``x_full`` has shape ``(nk, nb, ns, N_pad)`` at ``P(None, None, None, axes)`` when ``point_sharded=True``,
      or ``(nk, nb, ns, N)`` replicated when ``point_sharded=False``.
    - ``x_stored`` is the raw pre-TRS array retained for ``pull_bloch_nufft`` (reuses forward values at zero cost).
    """
    nk, nk_s, nb, ns = src["nk"], src["nk_stored"], src["nb"], src["ns"]
    if orbitals == "direct":
        pc = max(1, min(int(n_log), int(_EXACT_PHASE_BYTES // (48 * max(1, src["ng"])))))
        x_raw = _x_direct_eval_program(mesh, pc, int(n_pad), point_sharded)(
            src["psi"], src["miller"], src["live"], src["kpts"], u)
        if point_sharded:
            x_s = x_raw[:nk_s]
        else:
            x_s = _everywhere(mesh)(x_raw)[:nk_s]
    else:
        w_k, sigma = orbitals
        x_raw = _x_grid_eval_program(
            mesh, int(w_k), float(sigma), int(chunk_bytes), nk_s, nb, ns, int(n_pad), point_sharded)(
            src["u_grid"], src["slot_kpts"], u)
        if point_sharded:
            x_s = x_raw
        else:
            x_rep = _everywhere(mesh)(x_raw)
            n_ch = nb * ns
            x_s = x_rep.reshape(nk_s, -1, n_log)[:, :n_ch, :].reshape(nk_s, nb, ns, n_log)
    if src["trs_parent"] is not None:
        key = ("trs_expand", mesh, point_sharded)
        if key not in _PROGRAMS:
            axes = tuple(mesh.axis_names)
            sp = P(None, None, None, axes) if point_sharded else P()
            _PROGRAMS[key] = jax.jit(shard_map(
                _trs_expand_x, mesh=mesh, in_specs=(sp, P(), P()), out_specs=sp, check_vma=False))
        x_full = _PROGRAMS[key](x_s, src["trs_parent"], src["trs_is_conj"])
    else:
        x_full = x_s
    return x_full, x_raw if (not point_sharded and orbitals != "direct") else x_s


def _orbitals_pull(src: dict, u, gx_full, x_stored, n_log: int, mesh, orbitals, chunk_bytes: int,
                   *, point_sharded: bool) -> np.ndarray:
    """Exact pullback ``dJ/du (N, 3)`` on host from cotangent ``gx_full`` without ever storing ``dX/du``."""
    nk_s, nb, ns = src["nk_stored"], src["nb"], src["ns"]
    if src["trs_parent"] is not None:
        key = ("trs_fold", mesh, nk_s, point_sharded)
        if key not in _PROGRAMS:
            axes = tuple(mesh.axis_names)
            sp = P(None, None, None, axes) if point_sharded else P()
            _PROGRAMS[key] = jax.jit(shard_map(
                lambda g, p, c: _trs_fold_gx(g, p, c, nk_s),
                mesh=mesh, in_specs=(sp, P(), P()), out_specs=sp, check_vma=False))
        gx_s = _PROGRAMS[key](gx_full, src["trs_parent"], src["trs_is_conj"])
    else:
        gx_s = gx_full

    if orbitals == "direct":
        pc = max(1, min(int(n_log), int(_EXACT_PHASE_BYTES // (48 * max(1, src["ng"])))))
        if not point_sharded:
            # Pad & shard gx_s along k to match psi
            kpad = src["nk_pad"] - nk_s
            axes = tuple(mesh.axis_names)
            key_sh = ("shard_k_gx", mesh, kpad)
            if key_sh not in _PROGRAMS:
                _PROGRAMS[key_sh] = jax.jit(
                    lambda a: jnp.pad(a, ((0, kpad), (0, 0), (0, 0), (0, 0))) if kpad else a,
                    out_shardings=NamedSharding(mesh, P(axes)))
            gx_in = _PROGRAMS[key_sh](gx_s)
        else:
            gx_in = gx_s
        grad_d = _x_direct_pull_program(mesh, pc, nk_s, src["nk_pad"], point_sharded)(
            src["psi"], src["miller"], src["live"], src["kpts"], u, gx_in)
    else:
        w_k, sigma = orbitals
        if not point_sharded:
            n_ch = nb * ns
            n_blk, ch_loc, n_ch_pad, n_slots = _kb_grid_layout(nk_s, n_ch, int(mesh.devices.size))
            axes = tuple(mesh.axis_names)
            key_sh = ("shard_slot_gx", mesh, nk_s, n_ch, n_ch_pad, n_slots, ch_loc)
            if key_sh not in _PROGRAMS:
                def _to_slots(g):
                    gf = g.reshape(nk_s, n_ch, -1)
                    if n_ch_pad > n_ch:
                        gf = jnp.pad(gf, ((0, 0), (0, n_ch_pad - n_ch), (0, 0)))
                    return gf.reshape(n_slots, ch_loc, -1)
                _PROGRAMS[key_sh] = jax.jit(_to_slots, out_shardings=NamedSharding(mesh, P(axes)))
            gx_in = _PROGRAMS[key_sh](gx_s)
            x_in = x_stored
        else:
            gx_in = gx_s
            x_in = x_stored
        grad_d = _x_grid_pull_program(mesh, int(w_k), float(sigma), int(chunk_bytes), nk_s, nb, ns, point_sharded)(
            src["u_grid"], src["slot_kpts"], u, gx_in, x_in)
    return np.asarray(grad_d.addressable_data(0), dtype=np.float64)


def _orbitals_at(src: dict, u, n_log: int, mesh, orbitals, chunk_bytes: int):
    """Compatibility helper returning replicated ``(X, None)`` (``dX`` eliminated via pullback)."""
    x, _ = _orbitals_eval(src, u, n_log, n_log, mesh, orbitals, chunk_bytes, point_sharded=False)
    return x, None


def _exact_values(exact: RefineProblem, u, n_log: int, mesh, *, band_slice: tuple[int, int] | None = None,
                  point_sharded: bool = False, n_pad: int | None = None):
    """Evaluate exact bands (or a band slice ``[b0, b1)``) at ``u`` by the k-sharded plane-wave sum.

    Coefficients are streamed onto devices in ``<= 256 MiB`` slices and released immediately before returning.
    """
    reader = exact.read_psi_G
    n_dev = int(mesh.devices.size)
    axes = tuple(mesh.axis_names)
    by_k = NamedSharding(mesh, P(axes))
    live = np.asarray(exact.live, dtype=bool)
    miller = np.where(live[..., None], np.asarray(exact.miller, dtype=np.int32), np.int32(0))
    kpts = np.asarray(exact.kpts, dtype=np.float64)
    nk, n_g = live.shape
    nk_pad = -(-nk // n_dev) * n_dev
    kpad = nk_pad - nk
    put_k = lambda a: device_put_process_local(
        np.ascontiguousarray(np.pad(a, ((0, kpad),) + ((0, 0),) * (a.ndim - 1))), by_k)
    psi_shape = getattr(reader, "psi_shape", None)
    cached_k0 = None
    if psi_shape is not None:
        nb_all, ns = int(psi_shape[0]), int(psi_shape[1])
    else:
        cached_k0 = np.asarray(reader(0), dtype=np.complex128)
        nb_all, ns = int(cached_k0.shape[0]), int(cached_k0.shape[1])
    b0, b1 = (0, nb_all) if band_slice is None else (int(band_slice[0]), int(band_slice[1]))
    nb = b1 - b0
    carrier = getattr(reader, "sharded_carrier", None)
    if carrier is not None:
        carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
        psi_d = carried.to_k_sharded_device(
            [int(slot_of_k[k]) for k in range(nk)],
            [bool(is_conj_of_k[k]) for k in range(nk)],
            [int(k_par_of_k[k]) for k in range(nk)],
            list(range(nk)),
            miller, live, kpts, row_off + b0, row_off + b1, mesh,
        )
    else:
        read_row_slice = getattr(reader, "read_row_slice", None)
        shape_psi = (nk_pad, nb, ns, n_g)
        shards = []
        for dev, idx in by_k.addressable_devices_indices_map(shape_psi).items():
            k0 = 0 if idx[0].start is None else int(idx[0].start)
            k1 = nk_pad if idx[0].stop is None else int(idx[0].stop)
            with jax.default_device(dev):
                parts = []
                for k in range(k0, k1):
                    if k < nk:
                        if read_row_slice is not None:
                            arr_k = np.ascontiguousarray(read_row_slice(k, b0, b1), dtype=np.complex128)
                        elif k == 0 and cached_k0 is not None:
                            arr_k = np.ascontiguousarray(cached_k0[b0:b1])
                            cached_k0 = None
                        else:
                            arr_k = np.ascontiguousarray(np.asarray(reader(k), dtype=np.complex128)[b0:b1])
                    else:
                        arr_k = np.zeros((nb, ns, n_g), dtype=np.complex128)
                    if arr_k.nbytes <= _HOST_STAGE_BYTES:
                        p_d = device_put_process_local(arr_k, SingleDeviceSharding(dev))
                        jax.block_until_ready(p_d)
                        parts.append(p_d)
                    else:
                        bs = max(1, min(nb, int(_HOST_STAGE_BYTES // max(1, ns * n_g * 16))))
                        sd = SingleDeviceSharding(dev)
                        upd_b = _band_slice_update_dev(dev)
                        dst_b = jnp.zeros((nb, ns, n_g), dtype=jnp.complex128, device=sd)
                        for i0 in range(0, nb, bs):
                            start = min(i0, nb - bs)
                            sl_d = device_put_process_local(
                                np.ascontiguousarray(arr_k[start:start + bs]), sd)
                            dst_b = upd_b(dst_b, sl_d, int(start))
                            jax.block_until_ready(dst_b)
                            sl_d.delete()
                        parts.append(dst_b)
                piece = parts[0][None] if len(parts) == 1 else jnp.stack(parts)
                del parts
                shards.append(piece)
        psi_d = jax.make_array_from_single_device_arrays(shape_psi, by_k, shards)
        del shards
    held = [psi_d, put_k(miller), put_k(live), put_k(kpts)]
    point_chunk = max(1, min(int(n_log), int(_EXACT_PHASE_BYTES // (48 * max(1, n_g)))))
    if point_sharded:
        npad = int(n_pad if n_pad is not None else _padded_extent(n_log, mesh, for_mesh=True))
        x_out = _x_direct_eval_program(mesh, point_chunk, npad, True)(*held, u)[:nk]
        del held
        return x_out
    x_k = _x_values_program(mesh, point_chunk)(*held, u)
    del held
    return _everywhere(mesh)(x_k)[:nk]


# ── the pair Gram, subtiled O(1 x tile) ──────────────────────────────────────────────────────────────────────────────
def _trace_g(x, kq, left, right):
    """``Re tr G_q (n_q,)`` from ``X`` (replicated)."""
    (l0, l1), (r0, r1) = left, right
    dl = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x[:, l0:l1]), x[:, l0:l1])
    dr = jnp.einsum("knsu,kntu->kstu", jnp.conj(x[:, r0:r1]), x[:, r0:r1])
    return jnp.real(jnp.einsum("kstu,qkstu->q", dl, jnp.conj(dr[kq])))


def _trace_g_sharded(x_loc, kq_q, left, right, axes, n_dev: int):
    """Exact scalar ``Re tr G_q`` from point-sharded ``x_loc (nk, nb, ns, n_loc)`` (1-scalar psum)."""
    (l0, l1), (r0, r1) = left, right
    dl = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x_loc[:, l0:l1]), x_loc[:, l0:l1])
    dr = jnp.einsum("knsu,kntu->kstu", jnp.conj(x_loc[:, r0:r1]), x_loc[:, r0:r1])
    tr_loc = jnp.real(jnp.einsum("kstu,kstu->", dl, jnp.conj(dr[kq_q])))
    return _agreed_sum_small(tr_loc, axes, n_dev)


def _subtile_count(local_dim: int, ns: int) -> int:
    """Divisor ``n_sub`` of ``local_dim`` so ``(local_dim / n_sub)^2 * ns^2 * 16 <= _SUBTILE_BYTES``."""
    target = max(1, int(math.isqrt(max(1, _SUBTILE_BYTES // max(1, 16 * int(ns) * int(ns))))))
    if local_dim <= target:
        return 1
    min_sub = -(-local_dim // target)
    for d in range(min_sub, local_dim + 1):
        if local_dim % d == 0:
            return d
    return 1


def _gram_program(mesh, left, right, n_log: int, ridge_rel: float, stream: bool = False):
    """``G + lam (n_q, N_pad, N_pad)`` at ``P(None, 'x', 'y')`` from replicated ``X`` (owners route / tests)."""
    key = ("gram", mesh, tuple(left), tuple(right), int(n_log), float(ridge_rel), bool(stream))
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right

        def local(x, kq, idx_x, idx_y):
            lam = (ridge_rel / n_log) * _trace_g(x, kq, left, right)
            vi, vj = idx_x < n_log, idx_y < n_log
            xi = jnp.where(vi[None, None, None, :], x[..., jnp.minimum(idx_x, n_log - 1)], 0.0)
            xj = jnp.where(vj[None, None, None, :], x[..., jnp.minimum(idx_y, n_log - 1)], 0.0)
            eye = idx_x[:, None] == idx_y[None, :]
            diag = lambda lam_q: jnp.where(eye, jnp.where(vi, lam_q, 1.0)[:, None], 0.0).astype(x.dtype)
            if stream:
                def one_k(g_acc, a):
                    xi_l, xj_l, kp = a
                    al_k = jnp.einsum("msi,mtj->sitj", jnp.conj(xi_l), xj_l)

                    def one_q(kp_q):
                        ar = jnp.einsum("nsi,ntj->sitj", jnp.conj(xi[kp_q, r0:r1]), xj[kp_q, r0:r1])
                        return jnp.einsum("sitj,sitj->ij", al_k, jnp.conj(ar))
                    return g_acc + lax.map(one_q, kp), None
                g, _ = lax.scan(one_k, lax.map(diag, lam), (xi[:, l0:l1], xj[:, l0:l1], kq.T))
                return g
            ar = lax.map(lambda a: jnp.einsum("nsi,ntj->sitj", jnp.conj(a[0]), a[1]),
                         (xi[:, r0:r1], xj[:, r0:r1]))

            def one_k_kept(g_acc, a):
                xi_l, xj_l, kp = a
                al_k = jnp.einsum("msi,mtj->sitj", jnp.conj(xi_l), xj_l)
                return g_acc + lax.map(lambda kp_q: jnp.einsum("sitj,sitj->ij", al_k, jnp.conj(ar[kp_q])), kp), None
            g, _ = lax.scan(one_k_kept, lax.map(diag, lam), (xi[:, l0:l1], xj[:, l0:l1], kq.T))
            return g
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(), P(), P("x"), P("y")),
                                           out_specs=P(None, "x", "y"), check_vma=False))
    return _PROGRAMS[key]


def _gram_subtiled_program(mesh, left, right, n_log: int, n_pad: int, ns: int, ridge_rel: float,
                           *, transposed: bool = False):
    """Subtiled 1-q pair Gram ``G_q + lam_q I (1, N_pad, N_pad)`` from point-sharded ``x_loc``.

    Peak HBM is strictly ``1 x tile + O(128 MiB subtiles)`` regardless of ``n_s`` (eliminates the
    ``(2 n_s^2 + 2) x tile`` spike).  When ``transposed=True``, writes directly in ``P(None, 'y', 'x')``
    col-major layout so ``cholesky_factor(..., transposed=True)`` factors in place with zero transpose copy.
    """
    key = ("gram_subtiled", mesh, tuple(left), tuple(right), int(n_log), int(n_pad), int(ns),
           float(ridge_rel), bool(transposed))
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        n_dev = px * py
        axes = tuple(mesh.axis_names)
        li, lj = int(n_pad) // px, int(n_pad) // py
        nsi = _subtile_count(li, ns)
        nsj = _subtile_count(lj, ns)
        si, sj = li // nsi, lj // nsj

        def local(x_loc, kq_q):
            # x_loc: (nk, nb, ns, n_loc) with padded rows [n_log:n_pad] already zeroed
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            lam_q = (ridge_rel / float(n_log)) * _trace_g_sharded(x_loc, kq_q, left, right, axes, n_dev)
            idx_x = rx * li + jnp.arange(li, dtype=jnp.int32)
            idx_y = ry * lj + jnp.arange(lj, dtype=jnp.int32)
            vi = idx_x < int(n_log)
            eye = idx_x[:, None] == idx_y[None, :]
            g0 = jnp.where(eye, jnp.where(vi, lam_q, 1.0)[:, None], 0.0).astype(x_loc.dtype)
            if transposed:
                g0 = g0.T

            def gather_row_col(x_k_loc):
                # x_k_loc: (b_w, ns, n_loc) -> row panel (b_w, ns, li), col panel (b_w, ns, lj)
                x_row = lax.all_gather(x_k_loc, "y", axis=2, tiled=True) if py > 1 else x_k_loc
                if px == py:
                    if px == 1:
                        x_col = x_row
                    else:
                        x_col = lax.psum(jnp.where(rx == ry, x_row, jnp.zeros_like(x_row)), "x")  # exact-reduce: diagonal rank rx == ry only, zeros elsewhere
                else:
                    x_all = lax.all_gather(x_row, "x", axis=2, tiled=True) if px > 1 else x_row
                    x_col = lax.dynamic_slice_in_dim(x_all, ry * lj, lj, axis=2)
                return x_row, x_col

            def one_k(g_acc, args):
                k_i, kp_i = args
                xli_all, xlj_all = gather_row_col(x_loc[k_i, l0:l1])
                xri_all, xrj_all = gather_row_col(x_loc[kp_i, r0:r1])

                def do_bi(bi, g_cur):
                    r_off = bi * si
                    xli = lax.dynamic_slice_in_dim(xli_all, r_off, si, axis=2)
                    xri = lax.dynamic_slice_in_dim(xri_all, r_off, si, axis=2)

                    def do_bj(bj, g_in):
                        c_off = bj * sj
                        xlj = lax.dynamic_slice_in_dim(xlj_all, c_off, sj, axis=2)
                        xrj = lax.dynamic_slice_in_dim(xrj_all, c_off, sj, axis=2)
                        al = jnp.einsum("msi,mtj->sitj", jnp.conj(xli), xlj)
                        ar = jnp.einsum("nsi,ntj->sitj", jnp.conj(xri), xrj)
                        delta = jnp.einsum("sitj,sitj->ij", al, jnp.conj(ar))
                        if transposed:
                            cur = lax.dynamic_slice(g_in, (c_off, r_off), (sj, si))
                            return lax.dynamic_update_slice(g_in, cur + delta.T, (c_off, r_off))
                        cur = lax.dynamic_slice(g_in, (r_off, c_off), (si, sj))
                        return lax.dynamic_update_slice(g_in, cur + delta, (r_off, c_off))

                    return lax.fori_loop(0, nsj, do_bj, g_cur)

                return lax.fori_loop(0, nsi, do_bi, g_acc), None

            nk = x_loc.shape[0]
            g_out, _ = lax.scan(one_k, g0, (jnp.arange(nk, dtype=jnp.int32), kq_q))
            return g_out[None], lam_q

        out_sp = (P(None, "y", "x") if transposed else P(None, "x", "y"), P())
        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(None, None, None, axes), P()),
            out_specs=out_sp, check_vma=False))
    return _PROGRAMS[key]


# ── zero-N*pairs factored contractions & exact analytic Wirtinger gradient ───────────────────────────────────────────
def _m_tile_size(nl: int, n_p: int, ns: int, n_loc: int) -> int:
    """Left-band tile ``lb`` so ``(lb * n_p, ns * n_loc)`` complex128 scratch stays ``<= _CONTRACTION_TILE_BYTES``."""
    per_m = max(1, int(n_p) * int(ns) * int(n_loc) * 16)
    return max(1, min(int(nl), int(_CONTRACTION_TILE_BYTES // per_m)))


def _forms(xl, xr, v):
    """``T^v (P, n_k, L, R)`` for ``v (N_loc, P)`` using k-streamed factored GEMMs (ZERO ``N x pairs`` array!)."""
    nk, nl, ns, n_loc = xl.shape
    nr = xr.shape[1]
    n_p = v.shape[1]
    v_c = jnp.conj(v)                                                        # (N_loc, P)
    lb = _m_tile_size(nl, n_p, ns, n_loc)
    nt = -(-nl // lb)

    def one_k(_, args):
        xl_k, xr_k = args                                                    # (L, ns, N_loc), (R, ns, N_loc)
        xr2 = xr_k.reshape(nr, ns * n_loc)
        if nt == 1:
            y = (jnp.conj(xl_k)[:, None, :, :] * v_c.T[None, :, None, :]).reshape(nl * n_p, ns * n_loc)
            t_k = jnp.transpose((y @ xr2.T).reshape(nl, n_p, nr), (1, 0, 2))
            return None, t_k
        xl_pad = jnp.pad(xl_k, ((0, nt * lb - nl), (0, 0), (0, 0))) if nt * lb > nl else xl_k

        def one_tile(_, xl_t):
            y = (jnp.conj(xl_t)[:, None, :, :] * v_c.T[None, :, None, :]).reshape(lb * n_p, ns * n_loc)
            return None, jnp.transpose((y @ xr2.T).reshape(lb, n_p, nr), (1, 0, 2))

        _, tiles = lax.scan(one_tile, None, xl_pad.reshape(nt, lb, ns, n_loc))  # (nt, P, lb, R)
        return None, jnp.transpose(tiles, (1, 0, 2, 3)).reshape(n_p, nt * lb, nr)[:, :nl, :]

    _, t_all = lax.scan(one_k, None, (xl, xr))                               # (nk, P, L, R)
    return jnp.transpose(t_all, (1, 0, 2, 3))


def _rhs(xl, xr, coef):
    """``sum_kmn C_mu;kmn coef[p, k, m, n]``: ``(N_loc, P)`` via k-streamed factored GEMMs (ZERO ``N x pairs``!)."""
    nk, nl, ns, n_loc = xl.shape
    nr = xr.shape[1]
    n_p = coef.shape[0]
    lb = _m_tile_size(nl, n_p, ns, n_loc)
    nt = -(-nl // lb)
    coef_k = jnp.transpose(coef, (1, 0, 2, 3))                               # (nk, P, L, R)

    def one_k(acc, args):
        xl_k, xr_k, c_k = args                                               # (L, ns, N_loc), (R, ns, N_loc), (P, L, R)
        xr2 = xr_k.reshape(nr, ns * n_loc)
        if nt == 1:
            z = (c_k.reshape(n_p * nl, nr) @ xr2).reshape(n_p, nl, ns, n_loc)
            part = jnp.einsum("msu,pmsu->up", jnp.conj(xl_k), z)
            return acc + part, None
        pad = nt * lb - nl
        xl_pad = jnp.pad(xl_k, ((0, pad), (0, 0), (0, 0))) if pad else xl_k
        c_pad = jnp.pad(c_k, ((0, 0), (0, pad), (0, 0))) if pad else c_k

        def one_tile(b_in, targs):
            xl_t, c_t = targs                                                # (lb, ns, N_loc), (P, lb, R)
            z = (c_t.reshape(n_p * lb, nr) @ xr2).reshape(n_p, lb, ns, n_loc)
            return b_in + jnp.einsum("msu,pmsu->up", jnp.conj(xl_t), z), None

        b_new, _ = lax.scan(
            one_tile, acc,
            (xl_pad.reshape(nt, lb, ns, n_loc), jnp.transpose(c_pad.reshape(n_p, nt, lb, nr), (1, 0, 2, 3))),
        )
        return b_new, None

    b_out, _ = lax.scan(one_k, jnp.zeros((n_loc, n_p), dtype=xl.dtype), (xl, xr, coef_k))
    return b_out


def _analytic_grad_one_q(x_loc, kq_row, c_q, ta, tz, a_loc, z_loc, wv, wx, aa_sum, za_re, *,
                         left, right, occ_j, n_log: int, ridge_rel: float):
    """Exact closed-form Wirtinger cotangent ``dS_q / dX`` (zero ``jax.grad`` AD tape, zero ``N x pairs``!).

    Satisfies ``delta S_q = Re sum gX * delta X`` to machine precision for both ``n_s = 1`` and ``n_s = 2``.
    Works identically on replicated ``x_loc`` (owners route) and point-sharded ``x_loc`` (mesh route).
    """
    (l0, l1), (r0, r1) = left, right
    nk, nb, ns, n_loc = x_loc.shape
    nl, nr = l1 - l0, r1 - r0
    n_p = a_loc.shape[1]

    r_v = c_q - jnp.conj(ta)                                                 # (P, nk, L, R)
    ea = -wv * r_v - wx * (r_v * occ_j - jnp.conj(tz))                       # (P, nk, L, R)
    ez = -wx * r_v                                                           # (P, nk, L, R)
    alpha = (ridge_rel / float(n_log)) * (wv * aa_sum + 2.0 * wx * za_re)

    # Local spin-density matrices for the ridge term (small: (nk, ns, ns, n_loc))
    dl_all = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x_loc[:, l0:l1]), x_loc[:, l0:l1])
    dr_all = jnp.einsum("knsu,kntu->kstu", jnp.conj(x_loc[:, r0:r1]), x_loc[:, r0:r1])

    lb = _m_tile_size(nl, n_p, ns, n_loc)
    nt_l = -(-nl // lb)
    rb = _m_tile_size(nr, n_p, ns, n_loc)
    nt_r = -(-nr // rb)

    ea_k = jnp.transpose(ea, (1, 0, 2, 3))                                   # (nk, P, L, R)
    ez_k = jnp.transpose(ez, (1, 0, 2, 3))
    a_t, z_t = a_loc.T, z_loc.T                                              # (P, n_loc)
    ac_t, zc_t = jnp.conj(a_t), jnp.conj(z_t)

    def one_k(gx_acc, args):
        k_i, kp_i, ea_i, ez_i = args
        xl_k = x_loc[k_i, l0:l1]                                             # (L, ns, n_loc)
        xr_k = x_loc[kp_i, r0:r1]                                            # (R, ns, n_loc)
        xr2 = xr_k.reshape(nr, ns * n_loc)
        xlc2 = jnp.conj(xl_k).reshape(nl, ns * n_loc)

        # 1. g_xl_k: 2 * sum_p (a_p * conj(ea_i[p] @ xr_k) + z_p * conj(ez_i[p] @ xr_k))
        if nt_l == 1:
            qa = (ea_i.reshape(n_p * nl, nr) @ xr2).reshape(n_p, nl, ns, n_loc)
            qz = (ez_i.reshape(n_p * nl, nr) @ xr2).reshape(n_p, nl, ns, n_loc)
            g_xl = 2.0 * jnp.sum(
                a_t[:, None, None, :] * jnp.conj(qa) + z_t[:, None, None, :] * jnp.conj(qz), axis=0)
        else:
            pad_l = nt_l * lb - nl
            ea_p = jnp.pad(ea_i, ((0, 0), (0, pad_l), (0, 0))) if pad_l else ea_i
            ez_p = jnp.pad(ez_i, ((0, 0), (0, pad_l), (0, 0))) if pad_l else ez_i

            def _ltile(_, targs):
                e_a, e_z = targs
                qa = (e_a.reshape(n_p * lb, nr) @ xr2).reshape(n_p, lb, ns, n_loc)
                qz = (e_z.reshape(n_p * lb, nr) @ xr2).reshape(n_p, lb, ns, n_loc)
                return None, 2.0 * jnp.sum(
                    a_t[:, None, None, :] * jnp.conj(qa) + z_t[:, None, None, :] * jnp.conj(qz), axis=0)

            _, parts_l = lax.scan(
                _ltile, None,
                (jnp.transpose(ea_p.reshape(n_p, nt_l, lb, nr), (1, 0, 2, 3)),
                 jnp.transpose(ez_p.reshape(n_p, nt_l, lb, nr), (1, 0, 2, 3))),
            )
            g_xl = parts_l.reshape(nt_l * lb, ns, n_loc)[:nl]

        # 2. g_xr_k: 2 * sum_p (conj(a_p) * (ea_i[p]^T @ conj(xl_k)) + conj(z_p) * (ez_i[p]^T @ conj(xl_k)))
        ea_t = jnp.transpose(ea_i, (0, 2, 1))                                # (P, R, L)
        ez_t = jnp.transpose(ez_i, (0, 2, 1))
        if nt_r == 1:
            pa = (ea_t.reshape(n_p * nr, nl) @ xlc2).reshape(n_p, nr, ns, n_loc)
            pz = (ez_t.reshape(n_p * nr, nl) @ xlc2).reshape(n_p, nr, ns, n_loc)
            g_xr = 2.0 * jnp.sum(ac_t[:, None, None, :] * pa + zc_t[:, None, None, :] * pz, axis=0)
        else:
            pad_r = nt_r * rb - nr
            eat_p = jnp.pad(ea_t, ((0, 0), (0, pad_r), (0, 0))) if pad_r else ea_t
            ezt_p = jnp.pad(ez_t, ((0, 0), (0, pad_r), (0, 0))) if pad_r else ez_t

            def _rtile(_, targs):
                e_a, e_z = targs
                pa = (e_a.reshape(n_p * rb, nl) @ xlc2).reshape(n_p, rb, ns, n_loc)
                pz = (e_z.reshape(n_p * rb, nl) @ xlc2).reshape(n_p, rb, ns, n_loc)
                return None, 2.0 * jnp.sum(ac_t[:, None, None, :] * pa + zc_t[:, None, None, :] * pz, axis=0)

            _, parts_r = lax.scan(
                _rtile, None,
                (jnp.transpose(eat_p.reshape(n_p, nt_r, rb, nl), (1, 0, 2, 3)),
                 jnp.transpose(ezt_p.reshape(n_p, nt_r, rb, nl), (1, 0, 2, 3))),
            )
            g_xr = parts_r.reshape(nt_r * rb, ns, n_loc)[:nr]

        # 3. Ridge trace derivative (exact for scalar and spinor n_s=2)
        g_xl = g_xl + (2.0 * alpha) * jnp.einsum("msu,stu->mtu", jnp.conj(xl_k), jnp.conj(dr_all[kp_i]))
        g_xr = g_xr + (2.0 * alpha) * jnp.einsum("nsu,stu->ntu", jnp.conj(xr_k), jnp.conj(dl_all[k_i]))

        gx_acc = gx_acc.at[k_i, l0:l1].add(g_xl)
        gx_acc = gx_acc.at[kp_i, r0:r1].add(g_xr)
        return gx_acc, None

    gx_out, _ = lax.scan(
        one_k, jnp.zeros_like(x_loc),
        (jnp.arange(nk, dtype=jnp.int32), kq_row, ea_k, ez_k),
    )
    return gx_out


def _occupied_mask(right, n_occ: int) -> np.ndarray:
    r0, r1 = right
    return (np.arange(r1 - r0) < max(0, min(int(n_occ), r1) - r0)).astype(np.float64)


# ── the q owners route (small/medium N where 4*N^2 fits half a card) ─────────────────────────────────────────────────
def _q_program(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float, grad: bool = True):
    """The owners' route: one Cholesky and two solves per q, zero ``N x pairs``, variational residuals, analytic grad."""
    key = ("q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), float(ridge_rel), bool(grad))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    occ = _occupied_mask(right, n_occ)

    def local(x, g_b, kq_b, c_b, wv_b, wx_b, real_b):
        xl = x[:, l0:l1]
        occ_j = jnp.asarray(occ)
        n_pad = g_b.shape[-1]
        eye = jnp.eye(n_pad, dtype=g_b.dtype)
        tr_all = _trace_g(x, kq_b, left, right)

        def solve_q(args):
            g, kq_row, c_q, real, tr_q = args
            xr = x[kq_row][:, r0:r1]
            b = _rhs(xl, xr, c_q)
            chol = jnp.linalg.cholesky(g + (1.0 - real) * eye)

            def cs(r):
                r_pad = jnp.pad(r, ((0, n_pad - n_log), (0, 0)))
                y = jax.scipy.linalg.solve_triangular(chol, r_pad, lower=True)
                return jax.scipy.linalg.solve_triangular(chol, y, lower=True, trans="C")[:n_log]

            a = cs(b)
            ta = _forms(xl, xr, a)
            lam_q = (ridge_rel / float(n_log)) * tr_q
            r_v = c_q - jnp.conj(ta)
            aa_sum = jnp.sum(jnp.abs(a) ** 2)
            res_v = jnp.sum(jnp.abs(r_v) ** 2) + lam_q * aa_sum
            res_x = jnp.sum(jnp.abs(r_v) ** 2 * occ_j)
            if not grad:
                return a, res_v, res_x
            r2 = _rhs(xl, xr, r_v * occ_j)
            z = cs(r2)
            tz = _forms(xl, xr, z)
            za_re = jnp.real(jnp.sum(jnp.conj(z) * a))
            return a, z, ta, tz, res_v, res_x, aa_sum, za_re

        if not grad:
            a_b, res_v, res_x = lax.map(solve_q, (g_b, kq_b, c_b, real_b, tr_all))
            # wv_b = 0.5 * w / norm_v => 2 * wv_b * res_v = w * res_v / norm_v = J_v contribution
            j_parts = jnp.stack([2.0 * jnp.sum(wv_b * res_v), 2.0 * jnp.sum(wx_b * res_x)])
            return _agreed_sum_small(j_parts, axes, n_dev), a_b

        a_b, z_b, ta_b, tz_b, res_v, res_x, aa_b, za_b = lax.map(solve_q, (g_b, kq_b, c_b, real_b, tr_all))

        def grad_step(gx_acc, args):
            kq_row, c_q, ta, tz, a, z, wv, wx, aa_s, za_r = args
            return gx_acc + _analytic_grad_one_q(
                x, kq_row, c_q, ta, tz, a, z, wv, wx, aa_s, za_r,
                left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel), None

        gx, _ = lax.scan(grad_step, jnp.zeros_like(x), (kq_b, c_b, ta_b, tz_b, a_b, z_b, wv_b, wx_b, aa_b, za_b))
        j_parts = jnp.stack([2.0 * jnp.sum(wv_b * res_v), 2.0 * jnp.sum(wx_b * res_x)])
        if n_dev > 1:
            gx = ordered_psum(gx, axes)
            j_parts = _agreed_sum_small(j_parts, axes, n_dev)
        return j_parts, gx

    by_q = P(axes)
    fn = jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None), by_q, by_q, by_q),
        out_specs=(P(), P()) if grad else (P(), P(axes, None, None)), check_vma=False))
    _PROGRAMS[key] = fn
    return fn


# ── point-sharded 1-q mesh programs (ALL P GPUs 100% active at width=1!) ─────────────────────────────────────────────
def _point_face_bridge(mesh, n_log: int, n_pad: int, n_rhs: int):
    """Exact intra-row ``all_to_all('y')`` bridging point-sharded ``(N_pad, n_rhs)`` <-> face ``(1, N_pad, P_pad)``.

    On a ``Px x Py`` mesh, flattened row-major ``('x', 'y')`` places row block ``rx`` across ranks ``(rx, 0..Py-1)``.
    One intra-row ``all_to_all`` along ``'y'`` converts ``P(('x', 'y'), None)`` <-> ``P(None, 'x', 'y')`` with
    ZERO cross-row communication and ZERO full-vector replication!
    """
    key = ("pt_face_bridge", mesh, int(n_log), int(n_pad), int(n_rhs))
    if key not in _PROGRAMS:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        axes = tuple(mesh.axis_names)
        p_pad = -(-int(n_rhs) // py) * py
        p_pad = max(p_pad, py)
        n_loc = int(n_pad) // (px * py)

        def to_face_local(v_loc):
            # v_loc: (n_loc, n_rhs) -> pad cols to p_pad -> all_to_all('y', split_axis=1, concat_axis=0)
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            u_idx = (rx * py + ry) * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
            v_clean = jnp.where((u_idx < int(n_log))[:, None], v_loc, 0.0)
            if p_pad > int(n_rhs):
                v_clean = jnp.pad(v_clean, ((0, 0), (0, p_pad - int(n_rhs))))
            slab = lax.all_to_all(v_clean, "y", split_axis=1, concat_axis=0, tiled=True) if py > 1 else v_clean
            return slab[None]                                                # (1, N_pad/Px, P_pad/Py)

        def from_face_local(f_slab):
            # f_slab: (1, N_pad/Px, P_pad/Py) -> all_to_all('y', split_axis=0, concat_axis=1) -> (n_loc, n_rhs)
            s2 = f_slab[0]
            v_loc = lax.all_to_all(s2, "y", split_axis=0, concat_axis=1, tiled=True) if py > 1 else s2
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            u_idx = (rx * py + ry) * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
            return jnp.where((u_idx < int(n_log))[:, None], v_loc[:, :int(n_rhs)], 0.0)

        _PROGRAMS[key] = (
            jax.jit(shard_map(to_face_local, mesh=mesh, in_specs=P(axes, None),
                              out_specs=P(None, "x", "y"), check_vma=False)),
            jax.jit(shard_map(from_face_local, mesh=mesh, in_specs=P(None, "x", "y"),
                              out_specs=P(axes, None), check_vma=False)),
        )
    return _PROGRAMS[key]


def _sharded_1q_programs(mesh, left, right, n_occ: int, n_log: int, n_pad: int, ridge_rel: float) -> dict:
    """Point-sharded 1-q kernels where EVERY GPU works in parallel on its ``N_pad / P`` points (zero idle GPUs!).

    Programs:
    * ``rhs(x_loc, kq_q, c_q) -> (b_loc, lam_q)``
    * ``after_a(x_loc, a_loc, b_loc, kq_q, c_q, lam_q) -> (ta, res_v, res_x, aa_sum, r2_loc, rel_res)``
    * ``matvec(x_loc, v_loc, kq_q, lam_q) -> w_loc = (G_q + lam_q I) v_loc`` (matrix-free PCG!)
    * ``grad_q(x_loc, a_loc, z_loc, ta, kq_q, c_q, wv, wx, aa_sum) -> gx_loc``
    """
    key = ("sharded_1q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), int(n_pad), float(ridge_rel))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    occ = _occupied_mask(right, n_occ)
    x_sp = P(None, None, None, axes)
    v_sp = P(axes, None)

    def _sum_all(a):
        return ordered_psum(a, axes) if n_dev > 1 else a

    def rhs_local(x_loc, kq_q, c_q):
        xl = x_loc[:, l0:l1]
        xr = x_loc[kq_q][:, r0:r1]
        b_loc = _rhs(xl, xr, c_q)
        lam_q = (ridge_rel / float(n_log)) * _trace_g_sharded(x_loc, kq_q, left, right, axes, n_dev)
        return b_loc, lam_q

    def after_a_local(x_loc, a_loc, b_loc, kq_q, c_q, lam_q):
        occ_j = jnp.asarray(occ)
        xl = x_loc[:, l0:l1]
        xr = x_loc[kq_q][:, r0:r1]
        ta = _sum_all(_forms(xl, xr, a_loc))
        # Cheap exact matrix-free solve residual check || (G_q + lam_q) a - b || / ||b|| (defeats T3!)
        ga_loc = _rhs(xl, xr, jnp.conj(ta)) + lam_q * a_loc
        stats = _agreed_sum_small(
            jnp.stack([
                jnp.sum(jnp.abs(a_loc) ** 2),
                jnp.sum(jnp.abs(ga_loc - b_loc) ** 2),
                jnp.sum(jnp.abs(b_loc) ** 2),
            ]),
            axes, n_dev,
        )
        aa_sum, num, den = stats[0], stats[1], stats[2]
        r_v = c_q - jnp.conj(ta)
        res_v_loc = jnp.sum(jnp.abs(r_v) ** 2) + lam_q * aa_sum
        res_x_loc = jnp.sum(jnp.abs(r_v) ** 2 * occ_j)
        # Rank-ordered average over tiny scalar residuals guarantees bitwise-identical J_v/J_x across all ranks
        res_vx = _agreed_sum_small(jnp.stack([res_v_loc, res_x_loc]), axes, n_dev) / float(n_dev)
        res_v, res_x = res_vx[0], res_vx[1]
        r2_loc = _rhs(xl, xr, r_v * occ_j)
        rel_res = jnp.sqrt(num / jnp.maximum(den, 1e-30))
        return ta, res_v, res_x, aa_sum, r2_loc, rel_res

    def after_z_local(x_loc, z_loc, r2_loc, kq_q, lam_q):
        xl = x_loc[:, l0:l1]
        xr = x_loc[kq_q][:, r0:r1]
        tz = _sum_all(_forms(xl, xr, z_loc))
        gz_loc = _rhs(xl, xr, jnp.conj(tz)) + lam_q * z_loc
        nd = _agreed_sum_small(
            jnp.stack([
                jnp.sum(jnp.abs(gz_loc - r2_loc) ** 2),
                jnp.sum(jnp.abs(r2_loc) ** 2),
            ]),
            axes, n_dev,
        )
        rel_z = jnp.sqrt(nd[0] / jnp.maximum(nd[1], 1e-30))
        return tz, rel_z

    def matvec_local(x_loc, v_loc, kq_q, lam_q):
        xl = x_loc[:, l0:l1]
        xr = x_loc[kq_q][:, r0:r1]
        tv = _sum_all(_forms(xl, xr, v_loc))
        return _rhs(xl, xr, jnp.conj(tv)) + lam_q * v_loc

    def grad_q_local(x_loc, a_loc, z_loc, ta, tz, kq_q, c_q, wv, wx, aa_sum):
        occ_j = jnp.asarray(occ)
        za_re = _agreed_sum_small(jnp.real(jnp.sum(jnp.conj(z_loc) * a_loc)), axes, n_dev)
        return _analytic_grad_one_q(
            x_loc, kq_q, c_q, ta, tz, a_loc, z_loc, wv, wx, aa_sum, za_re,
            left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel)

    out = dict(
        rhs=jax.jit(shard_map(rhs_local, mesh=mesh, in_specs=(x_sp, P(), P()), out_specs=(v_sp, P()), check_vma=False)),
        after_a=jax.jit(shard_map(
            after_a_local, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P()),
            out_specs=(P(), P(), P(), P(), v_sp, P()), check_vma=False)),
        after_z=jax.jit(shard_map(
            after_z_local, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P()),
            out_specs=(P(), P()), check_vma=False)),
        matvec=jax.jit(shard_map(
            matvec_local, mesh=mesh, in_specs=(x_sp, v_sp, P(), P()), out_specs=v_sp, check_vma=False)),
        grad_q=jax.jit(shard_map(
            grad_q_local, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P(), P(), P(), P(), P()),
            out_specs=x_sp, check_vma=False)),
    )
    _PROGRAMS[key] = out
    return out


def _col_inner_programs(mesh):
    """Per-column batched inner products & updates for matrix-free batched PCG on ``P(('x','y'), None)``.

    Uses ``_agreed_sum_small`` (``all_gather`` + local sum) so every rank observes bitwise-identical
    host scalars for PCG loop termination, active-column masks, and restarts (zero cross-rank deadlock).
    """
    key = ("pcg_ops", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        v_sp = P(axes, None)

        def col_norm2(v):
            return _agreed_sum_small(jnp.sum(jnp.abs(v) ** 2, axis=0), axes, n_dev)

        def col_dot_re(a, b):
            return _agreed_sum_small(jnp.real(jnp.sum(jnp.conj(a) * b, axis=0)), axes, n_dev)

        def axpy(x, p, alpha):
            return x + p * alpha[None, :]

        def xpay(z, p, beta):
            return z + p * beta[None, :]

        _PROGRAMS[key] = dict(
            norm2=jax.jit(shard_map(col_norm2, mesh=mesh, in_specs=v_sp, out_specs=P(), check_vma=False)),
            dot_re=jax.jit(shard_map(col_dot_re, mesh=mesh, in_specs=(v_sp, v_sp), out_specs=P(), check_vma=False)),
            axpy=jax.jit(shard_map(axpy, mesh=mesh, in_specs=(v_sp, v_sp, P()), out_specs=v_sp, check_vma=False)),
            xpay=jax.jit(shard_map(xpay, mesh=mesh, in_specs=(v_sp, v_sp, P()), out_specs=v_sp, check_vma=False)),
            sub=jax.jit(shard_map(lambda a, b: a - b, mesh=mesh, in_specs=(v_sp, v_sp), out_specs=v_sp, check_vma=False)),
            copy=jax.jit(shard_map(jnp.copy, mesh=mesh, in_specs=v_sp, out_specs=v_sp, check_vma=False)),
        )
    return _PROGRAMS[key]


def _finite_agreed_programs(mesh):
    """Grid-agreed finiteness checks via ``all_gather`` so Cholesky fallback decisions match across all ranks."""
    key = ("finite_agreed", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)

        def _fin(arr):
            ok = jnp.all(jnp.isfinite(arr))
            return jnp.all(lax.all_gather(ok, axes, axis=0, tiled=False)) if n_dev > 1 else ok

        _PROGRAMS[key] = dict(
            v=jax.jit(shard_map(_fin, mesh=mesh, in_specs=P(axes, None), out_specs=P(), check_vma=False)),
            face_xy=jax.jit(shard_map(_fin, mesh=mesh, in_specs=P(None, "x", "y"), out_specs=P(), check_vma=False)),
            face_yx=jax.jit(shard_map(_fin, mesh=mesh, in_specs=P(None, "y", "x"), out_specs=P(), check_vma=False)),
        )
    return _PROGRAMS[key]


def _stage_L_to_host(L_handle, mesh) -> tuple[dict, bool]:
    """Stream rank-local shards of ``L_handle`` D2H in ``<= _HOST_STAGE_BYTES`` fixed-shape slices (1 compile)."""
    from distrib_la import cholesky_handle_raw
    raw, is_csmp = cholesky_handle_raw(L_handle)
    host_shards: dict = {}
    for sh in raw.addressable_shards:
        arr_d = sh.data                                                      # (1, m1, m2)
        m1, m2 = int(arr_d.shape[1]), int(arr_d.shape[2])
        r_step = max(1, int(_HOST_STAGE_BYTES // max(1, m2 * 16)))
        if r_step >= m1:
            jax.block_until_ready(arr_d)
            host_shards[sh.device] = np.array(arr_d, dtype=np.complex128, copy=True)
            continue
        buf = np.empty(arr_d.shape, dtype=np.complex128)
        with jax.default_device(sh.device):
            slicer = _l_shard_slice_dev(sh.device, r_step)
            for r0 in range(0, m1, r_step):
                r1 = min(m1, r0 + r_step)
                start = min(r0, m1 - r_step)
                off = r0 - start
                sl_d = slicer(arr_d, int(start))
                jax.block_until_ready(sl_d)
                host_sl = np.asarray(sl_d)
                sl_d.delete()
                buf[:, r0:r1, :] = host_sl[:, off:off + (r1 - r0), :]
        host_shards[sh.device] = buf
    return host_shards, is_csmp


def _stage_L_from_host(host_shards: dict, is_csmp: bool, *, mesh, n_pad: int):
    """Stream rank-local host shards of ``L_q`` H2D in ``<= _HOST_STAGE_BYTES`` fixed-shape slices (1x HBM)."""
    from distrib_la import wrap_cholesky_handle
    spec = P(None, "y", "x") if is_csmp else P(None, "x", "y")
    sharding = NamedSharding(mesh, spec)
    global_shape = (1, int(n_pad), int(n_pad))
    dev_shards = []
    for dev in sharding.addressable_devices_indices_map(global_shape).keys():
        buf = host_shards[dev]
        m1, m2 = int(buf.shape[1]), int(buf.shape[2])
        r_step = max(1, int(_HOST_STAGE_BYTES // max(1, m2 * 16)))
        sd = SingleDeviceSharding(dev)
        with jax.default_device(dev):
            if r_step >= m1:
                d_sh = device_put_process_local(np.ascontiguousarray(buf), sd)
                jax.block_until_ready(d_sh)
                dev_shards.append(d_sh)
            else:
                upd = _l_shard_update_dev(dev)
                dst = jnp.zeros(buf.shape, dtype=jnp.complex128, device=sd)
                for r0 in range(0, m1, r_step):
                    start = min(r0, m1 - r_step)
                    sl_d = device_put_process_local(
                        np.ascontiguousarray(buf[:, start:start + r_step, :]), sd)
                    dst = upd(dst, sl_d, int(start))
                    jax.block_until_ready(dst)
                    sl_d.delete()
                dev_shards.append(dst)
    raw = jax.make_array_from_single_device_arrays(global_shape, sharding, dev_shards)
    del dev_shards
    return wrap_cholesky_handle(raw, mesh=mesh, n=n_pad, nbatch=1, is_cusolvermp=is_csmp)


def _batched_pcg_solve(matvec_fn, precond_fn, b_loc, x0_loc, mesh, *,
                       rtol: float = _PCG_RTOL, xtol: float = _PCG_XTOL,
                       rtol_floor: float = _PCG_RTOL_FLOOR,
                       max_iters: int = _PCG_MAX_ITERS):
    """Matrix-free batched independent-column Preconditioned CG for ``(G_q + lam_q I) X = B``.

    Each probe column ``p`` maintains its own scalar ``(alpha_p, beta_p)`` with dimensionally
    consistent ``rz_scale`` guard (units ``[b]^2 / [S]``) and ``_PCG_FREEZE_TOL = 1e-14`` active mask
    (no premature per-column freezing).  Convergence uses the dual adaptive rule
    ``(rel <= rtol_floor) or (rel <= rtol and xrel <= xtol)`` where ``xrel = max_col ||M^-1 r||_2 / ||x||_2``,
    followed by true-residual verification and up to ``_PCG_MAX_RESTARTS`` residual-replacement restarts.
    Never returns ``x0_loc`` uncopied when ``converged=True`` (prevents caller ``.delete()`` from
    corrupting ``pcg['a_prev']``).  Returns ``(x_loc, converged, n_iters, max_rel_res)``.
    """
    ops = _col_inner_programs(mesh)
    rep = NamedSharding(mesh, P())
    b_norm2 = np.maximum(np.asarray(ops["norm2"](b_loc).addressable_data(0), dtype=np.float64), 0.0)
    b_norm = np.sqrt(b_norm2)
    b_frob = float(np.sqrt(max(float(np.sum(b_norm2)), 1e-30)))
    col_scale = np.maximum(b_norm, max(1e-12 * float(np.max(b_norm)), 1e-30))

    def _rel_from_r(r_arr):
        rn2 = np.maximum(np.asarray(ops["norm2"](r_arr).addressable_data(0), dtype=np.float64), 0.0)
        rn = np.sqrt(rn2)
        rel_v = max(float(np.max(rn / col_scale)), float(np.sqrt(float(np.sum(rn2))) / b_frob))
        return rn, rel_v

    def _xrel(z_arr, x_arr):
        zn = np.sqrt(np.maximum(np.asarray(ops["norm2"](z_arr).addressable_data(0), dtype=np.float64), 0.0))
        xn = np.sqrt(np.maximum(np.asarray(ops["norm2"](x_arr).addressable_data(0), dtype=np.float64), 0.0))
        x_scale = np.maximum(xn, max(1e-12 * float(np.max(xn)), 1e-30))
        return float(np.max(zn / x_scale))

    def _finish(x_arr, ok: bool, n_it: int, rel_v: float, r_arr, z_arr, p_arr):
        if p_arr is not None and p_arr is not z_arr and not p_arr.is_deleted():
            p_arr.delete()
        if z_arr is not None and not z_arr.is_deleted():
            z_arr.delete()
        if r_arr is not None and r_arr is not b_loc and not r_arr.is_deleted():
            r_arr.delete()
        if ok and x_arr is x0_loc:
            x_arr = ops["copy"](x_arr)
        return x_arr, ok, int(n_it), float(rel_v)

    if x0_loc is not None:
        x = x0_loc
        r = ops["sub"](b_loc, matvec_fn(x))
    else:
        x = ops["sub"](b_loc, b_loc)                                         # zero with identical sharding
        r = b_loc
    r_norm, rel = _rel_from_r(r)
    if rel <= rtol_floor:
        return _finish(x, True, 0, rel, r, None, None)

    z = precond_fn(r)
    if x0_loc is not None and rel <= rtol and _xrel(z, x) <= xtol:
        return _finish(x, True, 0, rel, r, z, None)

    p = z
    rz_old = np.asarray(ops["dot_re"](r, z).addressable_data(0), dtype=np.float64)
    # Dimensionally consistent tiny matching [rz] = [pw] = [b]^2 / [S]
    rz_0 = np.maximum(rz_old, 0.0)
    rz_scale = np.maximum(rz_0 / np.maximum((r_norm / col_scale) ** 2, 1e-24), 1e-30)
    tiny = 1e-30 * np.maximum(rz_scale, 1e-24 * float(np.max(rz_scale)))

    restarts = 0
    it_done = 0
    max_it = int(max_iters)
    while it_done < max_it:
        it_done += 1
        w = matvec_fn(p)
        pw = np.asarray(ops["dot_re"](p, w).addressable_data(0), dtype=np.float64)
        active = (r_norm > _PCG_FREEZE_TOL * col_scale) & (pw > tiny) & (rz_old > tiny)
        if not np.any(active):
            w.delete()
            r_true = ops["sub"](b_loc, matvec_fn(x))
            rn_t, rel_t = _rel_from_r(r_true)
            if rel_t <= rtol_floor:
                r_true.delete()
                return _finish(x, True, it_done - 1, rel_t, r, z, p)
            z_t = precond_fn(r_true)
            if rel_t <= rtol and _xrel(z_t, x) <= xtol:
                z_t.delete()
                r_true.delete()
                return _finish(x, True, it_done - 1, rel_t, r, z, p)
            rz_t = np.asarray(ops["dot_re"](r_true, z_t).addressable_data(0), dtype=np.float64)
            if (restarts < _PCG_MAX_RESTARTS and (it_done - 1) < max_it
                    and bool(np.any((rn_t > _PCG_FREEZE_TOL * col_scale) & (rz_t > tiny)))):
                if p is not z:
                    p.delete()
                z.delete()
                if r is not b_loc:
                    r.delete()
                r, r_norm, rel, z, p, rz_old = r_true, rn_t, rel_t, z_t, z_t, rz_t
                restarts += 1
                it_done -= 1
                continue
            z_t.delete()
            r_true.delete()
            return _finish(x, False, it_done - 1, rel_t, r, z, p)

        alpha = np.where(active, rz_old / np.where(active, pw, 1.0), 0.0)
        alpha_d = device_put_process_local(alpha.astype(np.float64), rep)
        neg_alpha_d = device_put_process_local((-alpha).astype(np.float64), rep)
        x_new = ops["axpy"](x, p, alpha_d)
        r_new = ops["axpy"](r, w, neg_alpha_d)
        alpha_d.delete()
        neg_alpha_d.delete()
        if x is not x0_loc:
            x.delete()
        if r is not b_loc:
            r.delete()
        w.delete()
        x, r = x_new, r_new
        r_norm, rel = _rel_from_r(r)

        if restarts == 0 and it_done == 12 and rel > 1e-2:
            # Early stagnation bail: refresh potrf immediately rather than spending all max_iters
            return _finish(x, False, it_done, rel, r, z, p)

        cand_conv = (rel <= rtol_floor)
        z_new = None
        if not cand_conv:
            z_new = precond_fn(r)
            if rel <= rtol and _xrel(z_new, x) <= xtol:
                cand_conv = True

        if cand_conv:
            # True-residual verification (catches recursive residual drift at high kappa)
            r_true = ops["sub"](b_loc, matvec_fn(x))
            rn_t, rel_t = _rel_from_r(r_true)
            if rel_t <= rtol_floor:
                if z_new is not None:
                    z_new.delete()
                r_true.delete()
                return _finish(x, True, it_done, rel_t, r, z, p)
            z_t = precond_fn(r_true)
            if rel_t <= rtol and _xrel(z_t, x) <= xtol:
                if z_new is not None:
                    z_new.delete()
                z_t.delete()
                r_true.delete()
                return _finish(x, True, it_done, rel_t, r, z, p)
            if z_new is not None:
                z_new.delete()
            rz_t = np.asarray(ops["dot_re"](r_true, z_t).addressable_data(0), dtype=np.float64)
            if (restarts < _PCG_MAX_RESTARTS and it_done < max_it
                    and bool(np.any((rn_t > _PCG_FREEZE_TOL * col_scale) & (rz_t > tiny)))):
                if p is not z:
                    p.delete()
                z.delete()
                if r is not b_loc:
                    r.delete()
                r, r_norm, rel, z, p, rz_old = r_true, rn_t, rel_t, z_t, z_t, rz_t
                restarts += 1
                continue
            z_t.delete()
            r_true.delete()
            return _finish(x, False, it_done, rel_t, r, z, p)

        if it_done == max_it:
            z_new.delete()
            break

        rz_new = np.asarray(ops["dot_re"](r, z_new).addressable_data(0), dtype=np.float64)
        beta_mask = active & (rz_old > tiny)
        beta = np.where(beta_mask, rz_new / np.where(beta_mask, rz_old, 1.0), 0.0)
        beta_d = device_put_process_local(beta.astype(np.float64), rep)
        p_new = ops["xpay"](z_new, p, beta_d)
        beta_d.delete()
        if p is not z:
            p.delete()
        z.delete()
        z, p, rz_old = z_new, p_new, rz_new

    return _finish(x, False, it_done, rel, r, z, p)


# ── legacy LU mesh programs (used only on non-square meshes or explicit solve_lu stand-in) ───────────────────────────
def _mesh_programs(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float) -> dict:
    """Owners' contractions for the ``solve_lu`` fallback route (zero ``N x pairs``, variational residuals)."""
    key = ("mesh_q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), float(ridge_rel))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    occ = _occupied_mask(right, n_occ)
    by_q, mats, coup = P(axes), P(axes, None, None), P(axes, None, None, None, None)

    def summed(v):
        return ordered_psum(v, axes) if n_dev > 1 else v

    def rhs_local(x, kq_b, c_b):
        xl = x[:, l0:l1]
        return lax.map(lambda a: _rhs(xl, x[a[0]][:, r0:r1], a[1]), (kq_b, c_b))

    def after(second):
        def local(x, a_b, kq_b, c_b, wv_b, wx_b):
            xl = x[:, l0:l1]
            occ_j = jnp.asarray(occ)
            tr_all = _trace_g(x, kq_b, left, right)

            def one_q(args):
                a, kq_row, c_q, tr_q = args
                xr = x[kq_row][:, r0:r1]
                ta = _forms(xl, xr, a)
                lam_q = (ridge_rel / float(n_log)) * tr_q
                r_v = c_q - jnp.conj(ta)
                res_v = jnp.sum(jnp.abs(r_v) ** 2) + lam_q * jnp.sum(jnp.abs(a) ** 2)
                res_x = jnp.sum(jnp.abs(r_v) ** 2 * occ_j)
                if not second:
                    return res_v, res_x
                r2 = _rhs(xl, xr, r_v * occ_j)
                return res_v, res_x, r2

            out = lax.map(one_q, (a_b, kq_b, c_b, tr_all))
            j_parts = _agreed_sum_small(jnp.stack([2.0 * jnp.sum(wv_b * out[0]), 2.0 * jnp.sum(wx_b * out[1])]),
                                        axes, n_dev)
            return (j_parts, out[2]) if second else j_parts
        return local

    def grad_local(x, a_b, z_b, kq_b, c_b, wv_b, wx_b):
        xl = x[:, l0:l1]
        occ_j = jnp.asarray(occ)

        def step(gx_acc, args):
            kq_row, c_q, a, z, wv, wx = args
            xr = x[kq_row][:, r0:r1]
            ta = _forms(xl, xr, a)
            tz = _forms(xl, xr, z)
            aa_s = jnp.sum(jnp.abs(a) ** 2)
            za_r = jnp.real(jnp.sum(jnp.conj(z) * a))
            return gx_acc + _analytic_grad_one_q(
                x, kq_row, c_q, ta, tz, a, z, wv, wx, aa_s, za_r,
                left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel), None

        gx, _ = lax.scan(step, jnp.zeros_like(x), (kq_b, c_b, a_b, z_b, wv_b, wx_b))
        return summed(gx)

    q_in = (P(), mats, P(axes, None), coup, by_q, by_q)
    out = dict(
        rhs=jax.jit(shard_map(rhs_local, mesh=mesh, in_specs=(P(), P(axes, None), coup), out_specs=mats,
                              check_vma=False)),
        mid=jax.jit(shard_map(after(True), mesh=mesh, in_specs=q_in, out_specs=(P(), mats), check_vma=False)),
        caps=jax.jit(shard_map(after(False), mesh=mesh, in_specs=q_in, out_specs=P(), check_vma=False)),
        grad=jax.jit(shard_map(grad_local, mesh=mesh, in_specs=(P(), mats, mats, P(axes, None), coup, by_q, by_q),
                               out_specs=P(), check_vma=False)),
    )
    _PROGRAMS[key] = out
    return out


def _face_exchange_programs(mesh, n_log: int, n_pad: int, n_rhs: int, width: int):
    """``(to_face, back)`` for the ``solve_lu`` fallback route."""
    key = ("face_exchange", mesh, int(n_log), int(n_pad), int(n_rhs), int(width))
    if key not in _PROGRAMS:
        p_pad = _padded_extent(n_rhs, mesh)
        face, rep = NamedSharding(mesh, P(None, "x", "y")), NamedSharding(mesh, P())
        _PROGRAMS[key] = (
            jax.jit(lambda t: jnp.pad(t[:width], ((0, 0), (0, n_pad - n_log), (0, p_pad - n_rhs))),
                    out_shardings=face),
            jax.jit(lambda t: t[:, :n_log, :n_rhs], out_shardings=rep))
    return _PROGRAMS[key]


def _copy_face(mesh):
    """A second buffer of a face stack for the ``solve_lu`` fallback route."""
    key = ("copy_face", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a: jnp.copy(a), out_shardings=NamedSharding(mesh, P(None, "x", "y")))
    return _PROGRAMS[key]


def _join_q(mesh):
    """Replicated per-group arrays joined along q."""
    key = ("join_q", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda *parts: jnp.concatenate(parts, axis=0),
                                 out_shardings=NamedSharding(mesh, P()))
    return _PROGRAMS[key]


def _caps_program(mesh, left, occ):
    """Per-band exchange sums ``(n_k, L, 3) float64`` on the owners route."""
    key = ("caps", mesh, tuple(left), tuple(occ))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (o0, o1) = left, occ
    nl, no = l1 - l0, o1 - o0

    def local(x_e, a_b, kq_b, c_b, w_b):
        ns, n = x_e.shape[2], x_e.shape[3]
        npr = a_b.shape[2]
        lb = max(1, min(nl, _CAPS_TILE_BYTES // max(1, npr * ns * n * 16)))
        nt = -(-nl // lb)
        xl = x_e[:, l0:l1]
        if nt * lb > nl:
            xl = jnp.pad(xl, ((0, 0), (0, nt * lb - nl), (0, 0), (0, 0)))

        def one_q(args):
            a, kq_row, c_q, w = args
            a_t = a.T

            def one_k(kargs):
                xl_k, kp, c_k = kargs
                xo_t = jnp.conj(x_e[kp, o0:o1]).reshape(no, ns * n).T

                def one_tile(xl_t):
                    y = (xl_t[:, None, :, :] * a_t[None, :, None, :]).reshape(lb * npr, ns * n)
                    return (y @ xo_t).reshape(lb, npr, no)
                c_hat = (one_tile(xl_k) if nt == 1 else
                         lax.map(one_tile, xl_k.reshape(nt, lb, ns, n)).reshape(nt * lb, npr, no)[:nl])
                t0 = jnp.sum(jnp.abs(c_k) ** 2, axis=(1, 2))
                t1 = jnp.sum(jnp.abs(c_hat) ** 2, axis=(1, 2))
                t2 = jnp.sum(jnp.real(jnp.conj(c_k) * c_hat), axis=(1, 2))
                return jnp.stack([t0, t1, t2], axis=1)
            return w * lax.map(one_k, (xl, kq_row, jnp.transpose(c_q, (1, 2, 0, 3))))

        caps = jnp.sum(lax.map(one_q, (a_b, kq_b, c_b, w_b)), axis=0)
        return _agreed_sum_2d(caps, mesh)

    by_q = P(axes)
    fn = jax.jit(shard_map(local, mesh=mesh,
                           in_specs=(P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None), by_q),
                           out_specs=P(), check_vma=False))
    _PROGRAMS[key] = fn
    return fn


def _caps_1q_sharded_program(mesh):
    """Point-sharded 1-q exact exchange sums for a band tile ``xl_loc (nk, lb, ns, n_loc)``, ``xo_loc (nk, no, ns, n_loc)``."""
    key = ("caps_1q_sharded", mesh)
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    x_sp = P(None, None, None, axes)
    v_sp = P(axes, None)

    def _sum_all(a):
        return ordered_psum(a, axes) if n_dev > 1 else a

    def local(xl_loc, xo_loc, a_loc, kq_q, c_q_tile, w_q):
        # xl_loc: (nk, lb, ns, n_loc), xo_loc: (nk, no, ns, n_loc), a_loc: (n_loc, P), c_q_tile: (P, nk, lb, no)
        nk, lb, ns, n_loc = xl_loc.shape
        no = xo_loc.shape[1]
        npr = a_loc.shape[1]
        a_t = a_loc.T

        def one_k(_, args):
            xl_k, kp, c_k = args                                             # (lb, ns, n_loc), (), (lb, P, no)
            xo_t = jnp.conj(xo_loc[kp]).reshape(no, ns * n_loc).T            # (ns*n_loc, no)
            y = (xl_k[:, None, :, :] * a_t[None, :, None, :]).reshape(lb * npr, ns * n_loc)
            c_hat_loc = (y @ xo_t).reshape(lb, npr, no)
            c_hat = _sum_all(c_hat_loc)
            t0 = jnp.sum(jnp.abs(c_k) ** 2, axis=(1, 2))
            t1 = jnp.sum(jnp.abs(c_hat) ** 2, axis=(1, 2))
            t2 = jnp.sum(jnp.real(jnp.conj(c_k) * c_hat), axis=(1, 2))
            return None, w_q * jnp.stack([t0, t1, t2], axis=1)               # (lb, 3)

        _, out = lax.scan(one_k, None, (xl_loc, kq_q, jnp.transpose(c_q_tile, (1, 2, 0, 3))))
        # Rank-ordered average eliminates 1-ULP lax.psum skew so --refine-stop-at agrees across all ranks
        return _agreed_sum_2d(out, mesh) / float(n_dev) if n_dev > 1 else out

    _PROGRAMS[key] = jax.jit(shard_map(
        local, mesh=mesh, in_specs=(x_sp, x_sp, v_sp, P(), P(), P()), out_specs=P(), check_vma=False))
    return _PROGRAMS[key]


# ── tables of one problem on one mesh ────────────────────────────────────────────────────────────────────────────────
def _on_this_process(a, mesh) -> np.ndarray:
    """A host copy of ``a`` on every process (gathering in ``<= 256 MiB`` q-slices when huge)."""
    if not isinstance(a, jax.Array):
        return np.asarray(a)
    if getattr(a, "is_fully_addressable", True):
        return np.asarray(a)
    if not getattr(a.sharding, "is_fully_replicated", False):
        a = _everywhere(mesh)(a)
    return np.asarray(a.addressable_data(0))


def _q_band_tile_on_device(couplings, q: int, m0: int, m1: int, no: int, mesh) -> jax.Array:
    """Slice ``couplings[q, :, :, m0:m1, :no]`` directly on device replicated ``P()`` (zero 1+ GB D2H, closes P1-1)."""
    rep = NamedSharding(mesh, P())
    if not isinstance(couplings, jax.Array):
        return device_put_process_local(
            np.ascontiguousarray(np.asarray(couplings[int(q), :, :, int(m0):int(m1), :int(no)], dtype=np.complex128)),
            rep)
    key = ("slice_q_band_tile", mesh, int(m1 - m0), int(no))
    if key not in _PROGRAMS:
        mlen, nolen = int(m1 - m0), int(no)
        _PROGRAMS[key] = jax.jit(
            lambda a, qi, mi: lax.dynamic_index_in_dim(
                lax.dynamic_slice_in_dim(a[..., :nolen], mi, mlen, axis=3),
                qi, axis=0, keepdims=False),
            out_shardings=rep,
        )
    return _PROGRAMS[key](couplings, jnp.int32(q), jnp.int32(m0))


def _q_slice_on_device(couplings, q: int, mesh) -> jax.Array:
    """Extract a single q-slice ``(P, n_k, L, R)`` directly on device replicated ``P()`` (zero host bounce)."""
    rep = NamedSharding(mesh, P())
    if not isinstance(couplings, jax.Array):
        return _put_q_array_chunked(np.ascontiguousarray(np.asarray(couplings[int(q)], dtype=np.complex128)), rep)
    key = ("slice_one_q", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a, qi: lax.dynamic_index_in_dim(a, qi, axis=0, keepdims=False),
                                 out_shardings=rep)
    return _PROGRAMS[key](couplings, jnp.int32(q))


def _q_slice_host(couplings, q: int, mesh) -> np.ndarray:
    """Extract a single q-slice ``(P, n_k, L, R)`` onto host without replicating all q at once."""
    if not isinstance(couplings, jax.Array):
        return np.ascontiguousarray(np.asarray(couplings[int(q)], dtype=np.complex128))
    if getattr(couplings, "is_fully_addressable", True) or getattr(couplings.sharding, "is_fully_replicated", False):
        return np.ascontiguousarray(np.asarray(couplings[int(q)].addressable_data(0), dtype=np.complex128))
    sl = _q_slice_on_device(couplings, q, mesh)
    out = np.ascontiguousarray(np.asarray(sl.addressable_data(0), dtype=np.complex128))
    sl.delete()
    return out


def _put_q_array_chunked(arr_h: np.ndarray, sharding) -> jax.Array:
    """Stage ``arr_h`` to device in ``<= _HOST_STAGE_BYTES`` q-slices if large (PJRT 512 MiB rule)."""
    arr_c = np.ascontiguousarray(arr_h)
    if arr_c.nbytes <= _HOST_STAGE_BYTES or arr_c.ndim < 1 or arr_c.shape[0] <= 1:
        return device_put_process_local(arr_c, sharding)
    nq = int(arr_c.shape[0])
    per_q = max(1, arr_c.nbytes // nq)
    q_step = max(1, int(_HOST_STAGE_BYTES // per_q))
    parts = []
    for q0 in range(0, nq, q_step):
        p_d = device_put_process_local(np.ascontiguousarray(arr_c[q0:min(nq, q0 + q_step)]), sharding)
        jax.block_until_ready(p_d)
        parts.append(p_d)
    out = jnp.concatenate(parts, axis=0)
    for _p in parts:
        _p.delete()
    return out


def _q_tables(problem: RefineProblem, mesh, n_log: int, *, for_mesh: bool = False) -> dict:
    """The q side of ``problem`` for ``n_log`` points (only puts full ``c_b`` on devices for owners/LU route)."""
    from distrib_la import batch_layout

    slots = _STATE.setdefault("q_tables", {})
    key = (id(problem.couplings), id(problem.kq), mesh, bool(for_mesh))
    hit = slots.get(key)
    if hit is not None and hit[0] is problem.couplings and hit[1] == int(n_log):
        return hit[2]
    slots.pop(key, None)
    while len(slots) >= _MAX_Q_TABLES:
        slots.pop(next(iter(slots)))
    rep = NamedSharding(mesh, P())
    put = lambda a: _put_q_array_chunked(np.ascontiguousarray(a), rep)
    r0, r1 = (int(v) for v in problem.right)
    no = max(0, min(int(problem.n_occ), r1) - r0)
    kq = np.asarray(problem.kq, dtype=np.int32)
    w = np.asarray(problem.q_weight, dtype=np.float64)
    n_q = len(w)

    # Compute norm_v / norm_x without forcing full host replication if couplings is q-sharded on device
    c_raw = problem.couplings
    if isinstance(c_raw, jax.Array) and not getattr(c_raw, "is_fully_addressable", True):
        norm_v = 0.0
        norm_x = 0.0
        for q in range(n_q):
            cq = _q_slice_on_device(c_raw, q, mesh)
            norm_v += float(w[q]) * float(jnp.sum(jnp.abs(cq) ** 2).addressable_data(0))
            if no > 0:
                norm_x += float(w[q]) * float(jnp.sum(jnp.abs(cq[..., :no]) ** 2).addressable_data(0))
            cq.delete()
        c_host = None
    else:
        c_host = np.asarray(_on_this_process(c_raw, mesh), dtype=np.complex128)[:n_q]
        norm_v = float(np.sum(w * np.sum(np.abs(c_host) ** 2, axis=(1, 2, 3, 4))))
        norm_x = float(np.sum(w * np.sum(np.abs(c_host[..., :no]) ** 2, axis=(1, 2, 3, 4)))) if no > 0 else 0.0

    wv = 0.5 * w / norm_v
    wx = 0.5 * w / norm_x if no > 0 else np.zeros_like(w)
    n_pad = _padded_extent(n_log, mesh, for_mesh=for_mesh)
    idx = np.arange(n_pad, dtype=np.int32)
    out = dict(
        kq=put(kq), n_pad=n_pad, no=no, norm_v=norm_v, norm_x=norm_x, n_q=n_q,
        kq_h=kq, wv_h=wv, wx_h=wx, w_h=w,
        idx_x=device_put_process_local(idx, NamedSharding(mesh, P("x"))),
        idx_y=device_put_process_local(idx, NamedSharding(mesh, P("y"))),
    )
    if not for_mesh:
        c_full = c_host if c_host is not None else np.stack([_q_slice_host(c_raw, q, mesh) for q in range(n_q)])
        out.update(
            kq_b=batch_layout(put(kq), mesh), c_b=batch_layout(put(c_full), mesh),
            wv_b=batch_layout(put(wv), mesh), wx_b=batch_layout(put(wx), mesh),
            real_b=batch_layout(put(np.ones(n_q)), mesh),
        )
    slots[key] = (problem.couplings, int(n_log), out)
    return out


def _group_tables(t: dict, problem: RefineProblem, mesh, width: int) -> list:
    """Grouped q tables for the ``solve_lu`` fallback route."""
    from distrib_la import batch_layout

    n_q = int(t["n_q"])
    width = max(1, min(int(width), n_q))
    if width >= n_q and "c_b" in t:
        return [t]
    groups = t.setdefault("groups", {})
    if width not in groups:
        rep = NamedSharding(mesh, P())
        put = lambda a: _put_q_array_chunked(np.ascontiguousarray(a), rep)
        c = np.asarray(_on_this_process(problem.couplings, mesh), dtype=np.complex128)
        made = []
        for q0 in range(0, n_q, width):
            sl = slice(q0, min(q0 + width, n_q))
            made.append(dict(
                n_q=sl.stop - sl.start, kq=put(t["kq_h"][sl]),
                kq_b=batch_layout(put(t["kq_h"][sl]), mesh), c_b=batch_layout(put(c[sl]), mesh),
                wv_b=batch_layout(put(t["wv_h"][sl]), mesh), wx_b=batch_layout(put(t["wx_h"][sl]), mesh)))
        groups.clear()
        groups[width] = made
    return groups[width]


def _occupied_window(problem: RefineProblem) -> tuple[int, int]:
    """The occupied right bands of ``problem`` on its band axis, half-open (empty when there is none)."""
    r0, r1 = (int(v) for v in problem.right)
    return r0, min(max(int(problem.n_occ), r0), r1)


def _band_caps(exact: RefineProblem, a_b, u, n_log: int, mesh, *, sharded_a: list | None = None,
               n_pad: int | None = None) -> np.ndarray:
    """``RefineValue.band_caps (n_k, L, 3)`` of the exact pairs of ``exact``.

    When ``sharded_a`` (list of per-q point-sharded ``a_loc (n_loc, P)`` arrays from the 1-q mesh route) is
    given, streams exact bands in ``<= 64``-band tiles and computes per-band exchange sums across all ``P`` ranks
    with ``O(1 / P)`` HBM and zero full replication of ``exact.couplings`` or ``X_e``.
    """
    l0, l1 = (int(v) for v in exact.left)
    o0, o1 = _occupied_window(exact)
    nk = len(np.asarray(exact.kpts))
    nl, no = l1 - l0, o1 - o0
    if o1 <= o0:
        return np.zeros((nk, nl, 3), dtype=np.float64)

    if sharded_a is not None:
        npad = int(n_pad if n_pad is not None else _padded_extent(n_log, mesh, for_mesh=True))
        rep = NamedSharding(mesh, P())
        # Evaluate occupied right bands point-sharded in <= 64-band tiles (closes P1-1 19.3 GB spike!)
        ob_step = max(1, min(no, 64))
        xo_tiles = [_exact_values(exact, u, n_log, mesh, band_slice=(o0 + j0, min(o1, o0 + j0 + ob_step)),
                                  point_sharded=True, n_pad=npad)
                    for j0 in range(0, no, ob_step)]
        if len(xo_tiles) == 1:
            xo_loc = xo_tiles[0]
        else:
            xo_loc = jnp.concatenate(xo_tiles, axis=1)
            for _xt in xo_tiles:
                _xt.delete()
        del xo_tiles
        caps_acc = np.zeros((nk, nl, 3), dtype=np.float64)
        n_q = len(sharded_a)
        kq_h = np.asarray(exact.kq, dtype=np.int32)
        w_h = np.asarray(exact.q_weight, dtype=np.float64)
        lb_step = max(1, min(nl, 64))
        prog = _caps_1q_sharded_program(mesh)
        for m0 in range(0, nl, lb_step):
            m1 = min(nl, m0 + lb_step)
            xl_loc = _exact_values(exact, u, n_log, mesh, band_slice=(l0 + m0, l0 + m1),
                                   point_sharded=True, n_pad=npad)
            for q in range(n_q):
                cq_tile_d = _q_band_tile_on_device(exact.couplings, q, m0, m1, no, mesh)
                part = prog(
                    xl_loc, xo_loc, sharded_a[q],
                    device_put_process_local(kq_h[q], rep),
                    cq_tile_d,
                    device_put_process_local(np.asarray(w_h[q], dtype=np.float64), rep),
                )
                cq_tile_d.delete()
                caps_acc[:, m0:m1, :] += np.asarray(part.addressable_data(0), dtype=np.float64)
                part.delete()
            xl_loc.delete()
        xo_loc.delete()
        return caps_acc

    from distrib_la import batch_layout
    rep = NamedSharding(mesh, P())
    put = lambda a: _put_q_array_chunked(np.ascontiguousarray(a), rep)
    n_q_ex = len(np.asarray(exact.q_weight))
    c = np.asarray(_on_this_process(exact.couplings, mesh), dtype=np.complex128)[:n_q_ex, ..., :no]
    kq_b = batch_layout(put(np.asarray(exact.kq, dtype=np.int32)), mesh)
    c_b = batch_layout(put(c), mesh)
    w_b = batch_layout(put(np.asarray(exact.q_weight, dtype=np.float64)), mesh)
    x_e = _exact_values(exact, u, n_log, mesh)
    caps = _caps_program(mesh, (l0, l1), (o0, o1))(x_e, a_b, kq_b, c_b, w_b)
    out = np.asarray(caps.addressable_data(0), dtype=np.float64)
    del x_e, kq_b, c_b, w_b, caps
    return out


# ── route verdict & workspace accounting ─────────────────────────────────────────────────────────────────────────────
def device_matrix_fits(n_pad: int, card: float, fraction: float = 0.5, copies: int = 4) -> bool:
    """Whether a q owner can hold ``copies`` matrices of extent ``n_pad`` in ``fraction`` of ``card`` bytes."""
    return copies * 16 * int(n_pad) ** 2 <= fraction * float(card)


def mesh_group_width(n_pad: int, n_q: int, ranks: int, card: float, *, cholesky: bool = False) -> int:
    """q per group on the whole-mesh route (always 1 on Cholesky 1-q streaming; grouped by ``MESH_FACE_COPIES`` on LU)."""
    tile = 16.0 * int(n_pad) ** 2 / max(1, int(ranks))
    copies = MESH_CHOL_COPIES if cholesky else MESH_FACE_COPIES
    fit = int(max(0, min(int(n_q), (MESH_FACE_FRACTION * float(card)) // (copies * tile))))
    if cholesky:
        return min(1, fit)
    return fit


def mesh_provider(mesh, n_pad: int):
    """The library the whole-mesh route runs on ``mesh`` for matrices of extent ``n_pad``: ``(name, None)`` or ``(None, why)``."""
    from distrib_la import resolve_backend

    key = (mesh, int(n_pad), MESH_SOLVER)
    if key not in _PROVIDERS:
        if MESH_SOLVER == "native2d_chol":
            _PROVIDERS[key] = ("native2d", None)
        else:
            try:
                name = str(resolve_backend("solve_lu", MESH_SOLVER, mesh, n=int(n_pad), size_route=False))
                _PROVIDERS[key] = ((name, None) if name != "native" else
                                   (None, "it resolves to the per-device solve, which is the owners' route"))
            except (ValueError, RuntimeError) as err:
                _PROVIDERS[key] = (None, " ".join(str(err).split())[:170])
    return _PROVIDERS[key]


def _provider_contexts(mesh) -> float:
    """Bytes of the providers' contexts opened outside the allocator (1 grid for Cholesky, 2 for LU on CUDA)."""
    from distrib_la import mesh_platform
    from lxkit import memory
    if mesh_platform(mesh) != "CUDA":
        return float(memory.contexts(layouts=1).fixed)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    name = (mesh_provider(mesh, px * py)[0] if hasattr(mesh, "devices")
            else ("cusolvermp" if MESH_SOLVER == "distributed" else MESH_SOLVER))
    layouts = 1 if (px == py and _use_mesh_cholesky(mesh, name)) else 2
    return float(memory.contexts(layouts=layouts).fixed)


def mesh_workspace_bytes(mesh, n_pad: int, room=None, *, cholesky: bool | None = None) -> float:
    """Bytes per rank the provider allocates beside its operands outside the allocator."""
    from distrib_la import cholesky_workspace_bytes, lu_workspace_model, mesh_platform

    plat = mesh_platform(mesh)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if cholesky is None:
        if hasattr(mesh, "devices"):
            name, _ = mesh_provider(mesh, n_pad)
            use_chol = _use_mesh_cholesky(mesh, name)
        else:
            use_chol = False
    else:
        use_chol = bool(cholesky)
    if use_chol and (px == py or plat == "ROCM"):
        if plat in ("CUDA", "ROCM"):
            return float(cholesky_workspace_bytes(mesh, int(n_pad)))
        return 0.0
    if plat != "CUDA":
        return 0.0
    if room is not None:
        return float(lu_workspace_model(int(n_pad), px, py, 16, int(room)).fixed)
    try:
        return float(lu_workspace_model(int(n_pad), px, py, 16, 0).fixed)
    except ValueError:
        return float(lu_workspace_model(int(n_pad), px, py, 16, 1 << 62).fixed)


def route_verdict(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None):
    """How the step solves for the ``n_q`` pair Grams of ``n_points`` points: ``(how, width, refusal)``."""
    if route not in ("auto", "owners", "mesh"):
        raise ValueError(f"face route must be auto, owners or mesh; got {route!r}")
    card_v = card_bytes(mesh, card)
    n_pad_own = _padded_extent(n_points, mesh, for_mesh=False)
    fits = device_matrix_fits(n_pad_own, card_v, copies=4)
    small = (f"a pair Gram of {int(n_pad_own)} points with its factor and working copies "
             f"({4 * 16 * int(n_pad_own) ** 2 / 1e9:.1f} GB) does not fit half of a q owner's card "
             f"({card_v / 1e9:.1f} GB)")
    if route == "owners" or (route == "auto" and fits):
        return "owners", 0, (None if fits else small)
    n_pad_mesh = _padded_extent(n_points, mesh, for_mesh=True)
    name, why = mesh_provider(mesh, n_pad_mesh)
    if name is None:
        only = (f"distrib_la's distributed solve_lu does not resolve on this mesh ({why}): the q owners are the "
                "only route here")
        return ("owners", 0, f"{small}, and {only}") if route == "auto" else ("mesh", 0, only)
    ranks = int(mesh.devices.size)
    use_chol = _use_mesh_cholesky(mesh, name)
    n_pad = n_pad_mesh if use_chol else n_pad_own
    width = mesh_group_width(n_pad, n_q, ranks, card_v, cholesky=use_chol)
    copies = MESH_CHOL_COPIES if use_chol else MESH_FACE_COPIES
    if width < 1:
        return "mesh", 0, (f"one pair Gram of {int(n_pad)} points on the face of {ranks} devices, with the "
                           f"working copies of a solve ({copies * 16 * int(n_pad) ** 2 / ranks / 1e9:.1f} "
                           f"GB per device), does not fit {MESH_FACE_FRACTION:.0%} of a card ({card_v / 1e9:.1f} GB)")
    try:
        tile = 16.0 * int(n_pad) ** 2 / ranks
        room_v = max(0, int(card_v - _provider_contexts(mesh) - max(0, copies * width - 2) * tile))
        ws = mesh_workspace_bytes(mesh, n_pad, room_v)
        if ws > room_v and not use_chol:
            return "mesh", 0, f"solver workspace ({ws / 1e9:.1f} GB) exceeds remaining card room ({room_v / 1e9:.1f} GB)"
    except ValueError as err:
        return "mesh", 0, " ".join(str(err).split())[:400]
    return "mesh", width, None


def factor_route(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None) -> str:
    """``"owners"`` or ``"mesh"``: :func:`route_verdict` without its width and refusal."""
    return route_verdict(n_points, n_q, mesh, route, card)[0]


def route_text(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None) -> str:
    """The ``[refine] factorization`` line of the log: the route of :func:`route_verdict` and why."""
    how, width, refusal = route_verdict(n_points, n_q, mesh, route, card)
    head = "  [refine] factorization: "
    if refusal is not None:
        return head + f"NOT possible on the {'q owners' if how == 'owners' else 'whole mesh'}: {refusal}"
    asked = "" if route == "auto" else f" (--refine-face-route {route})"
    if how == "owners":
        return head + ("by the q owners, one Cholesky and two solves per q" + asked
                       + ("" if route != "auto" else ": a pair Gram with its factor and working copies fits an "
                          "owner"))
    n_pad_mesh = _padded_extent(n_points, mesh, for_mesh=True)
    name, _ = mesh_provider(mesh, n_pad_mesh)
    chol_bk = _resolve_mesh_cholesky_backend(mesh, name)
    use_chol = chol_bk is not None
    n_pad = _padded_extent(n_points, mesh, for_mesh=(how == "mesh" and use_chol))
    if use_chol:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        if chol_bk == "cusolvermp":
            from distrib_la import potrf_effective_block
            mb = potrf_effective_block(n_pad, n_pad // px, n_pad // py, px, py)
            blk_note = f", mb={mb}"
        else:
            blk_note = ""
        pcg_note = " + recycled-L PCG" if _pcg_recycle_enabled(n_pad, True) else ""
        return head + (f"by the whole mesh, 1-q distributed Cholesky + 2x potrs (distrib_la {chol_bk}, "
                       f"N_pad={n_pad}{blk_note}{pcg_note}){asked}"
                       + ("" if route != "auto" else ": a pair Gram with its working copies does not fit a q owner")
                       + f"; {int(n_q)} q streamed 1 at a time")
    groups = -(-int(n_q) // width)
    return head + (f"by the whole mesh, two LU solves per q (distrib_la solve_lu: {name}){asked}"
                   + ("" if route != "auto" else ": a pair Gram with its working copies does not fit a q owner")
                   + f"; {int(n_q)} q in {groups} group{'s' if groups != 1 else ''} of at most {width}")


def _allocator_room():
    """The allocator's present room per device, agreed over the processes, or ``None`` when no budget is on record."""
    from lxkit import memory
    if "budget" not in memory.run():
        return None
    return int(memory.room())


def _mesh_setup(mesh, n_pad: int, n_q: int, card: float, held: float) -> dict:
    """The solve plan of the whole-mesh route (1-q Cholesky on square meshes, or ``plan("solve_lu")`` fallback)."""
    from distrib_la import plan as linalg_plan

    key = (mesh, int(n_pad), int(n_q), float(card), MESH_SOLVER)
    hit = _STATE.get("mesh_setup")
    if hit is not None and hit["key"] == key:
        return hit
    how, width, refusal = route_verdict(n_pad, n_q, mesh, "mesh", card)
    name, _ = mesh_provider(mesh, n_pad)
    chol_bk = _resolve_mesh_cholesky_backend(mesh, name)
    use_chol = chol_bk is not None
    ranks = int(mesh.devices.size)
    room = 0
    plan = None
    workspace = 0.0
    if refusal is None:
        tile = 16.0 * int(n_pad) ** 2 / ranks
        copies = MESH_CHOL_COPIES if use_chol else MESH_FACE_COPIES
        room = max(0, int(float(card) - float(held) - _provider_contexts(mesh)
                          - max(0, copies * width - 2) * tile))
        alloc = _allocator_room()
        room = room if alloc is None else min(room, alloc)
        room = room if room < (1 << 28) else (room >> 28) << 28
        try:
            workspace = mesh_workspace_bytes(mesh, n_pad, room)
            if not use_chol:
                plan = linalg_plan("solve_lu", mesh, backend=name, n=int(n_pad), batched_route="auto",
                                   budget_bytes=room)
        except (ValueError, RuntimeError) as err:
            refusal = " ".join(str(err).split())[:400]
    if refusal is not None:
        raise ValueError(
            f"GATE refine_face_route: got the whole-mesh route refused for {int(n_pad)} points and {int(n_q)} q: "
            f"{refusal}; want distrib_la's distributed solver on this mesh with room for one q; why: on this "
            "route the pair Grams stay on the face and the library solves there; fix: --refine-face-route "
            "owners where a matrix fits a card (auto takes it), a square mesh, fewer points, or more devices")
    out = dict(key=key, plan=plan, width=int(width), provider=name, use_chol=bool(use_chol),
               chol_backend=chol_bk, room=int(room), workspace=float(workspace))
    _STATE["mesh_setup"] = out
    return out


# ── whole-mesh evaluation: 1-q point-sharded Cholesky + Recycled Block-PCG (or LU fallback) ──────────────────────────
def _evaluate_on_mesh_cholesky(problem: RefineProblem, t: dict, x_loc, src: dict, u, mesh, n_log: int,
                               card: float, grad: bool, orbitals, chunk_bytes: int):
    """1-q point-sharded distributed Cholesky (``1 x potrf + 2 x potrs``) with optional Recycled-L Block-PCG."""
    from distrib_la import cholesky_factor, cholesky_solve, plan as linalg_plan

    left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
    ridge = float(problem.ridge_rel)
    n_pad, n_q = int(t["n_pad"]), int(t["n_q"])
    nk, nb, ns = int(x_loc.shape[0]), int(x_loc.shape[1]), int(x_loc.shape[2])
    n_dev = int(mesh.devices.size)
    n_rhs = int(np.shape(problem.couplings)[1])
    held = 16.0 * 2.0 * nk * nb * ns * n_pad / n_dev + float(_STATE.get("source_bytes", 0.0))
    setup = _mesh_setup(mesh, n_pad, n_q, card, held)
    chol_bk = setup.get("chol_backend") or _resolve_mesh_cholesky_backend(mesh, setup["provider"]) or "native2d"
    use_trans = (chol_bk == "cusolvermp")

    progs = _sharded_1q_programs(mesh, left, right, int(problem.n_occ), n_log, n_pad, ridge)
    to_face, from_face = _point_face_bridge(mesh, n_log, n_pad, n_rhs)
    gram_1q = _gram_subtiled_program(mesh, left, right, n_log, n_pad, ns, ridge, transposed=use_trans)
    rep = NamedSharding(mesh, P())

    # PCG preconditioner cache (keyed by mesh, n_pad, reader identity, orbitals, windows, ridge, kq; cleared by release())
    pcg_on = _pcg_recycle_enabled(n_pad, True)
    pcg_key = (mesh, n_pad, id(problem.read_psi_G), orbitals, left, right, ridge, t["kq_h"].tobytes())
    pcg = _STATE.get("pcg_cache")
    tile_bytes = 16.0 * n_pad * n_pad / n_dev
    if pcg is None or pcg["key"] != pcg_key or pcg.get("reader") is not problem.read_psi_G:
        if pcg is not None:
            for _v in pcg.get("a_prev", {}).values():
                if not _v.is_deleted():
                    _v.delete()
            for _v in pcg.get("z_prev", {}).values():
                if not _v.is_deleted():
                    _v.delete()
            pcg.get("L_host", {}).clear()
            pcg.get("coup_refs", {}).clear()
        host_cap = _PCG_HOST_FRACTION * _host_ram_per_rank_bytes(mesh) if pcg_on else 0.0
        max_cached_q = int(host_cap // max(1.0, tile_bytes)) if pcg_on else 0
        pcg = dict(key=pcg_key, reader=problem.read_psi_G, L_host={}, u_ref={},
                   a_prev={}, z_prev={}, coup_refs={},
                   max_cached_q=max_cached_q,
                   hits=0, refreshes=0, pcg_iters=0, max_rel_res=0.0)
        _STATE["pcg_cache"] = pcg
    max_cached_q = int(pcg["max_cached_q"])
    u_host = np.asarray(u.addressable_data(0), dtype=np.float64)
    coup_id = id(problem.couplings)
    coup_refs = pcg["coup_refs"]
    if coup_refs.get(coup_id) is not problem.couplings:
        for store in (pcg["a_prev"], pcg["z_prev"]):
            for k_st in [k_st for k_st in store if k_st[0] == coup_id]:
                _v = store.pop(k_st)
                if not _v.is_deleted():
                    _v.delete()
        coup_refs.pop(coup_id, None)
        while len(coup_refs) >= _MAX_Q_TABLES:
            old_cid = next(iter(coup_refs))
            coup_refs.pop(old_cid, None)
            for store in (pcg["a_prev"], pcg["z_prev"]):
                for k_st in [k_st for k_st in store if k_st[0] == old_cid]:
                    _v = store.pop(k_st)
                    if not _v.is_deleted():
                        _v.delete()
        coup_refs[coup_id] = problem.couplings
    fin_ops = _finite_agreed_programs(mesh)
    col_ops = _col_inner_programs(mesh)

    def _is_finite_L(L_handle) -> bool:
        L_raw = L_handle.raw if hasattr(L_handle, "raw") else L_handle
        fn = fin_ops["face_yx"] if use_trans else fin_ops["face_xy"]
        return bool(fn(L_raw).addressable_data(0))

    def _is_finite_v(v_arr) -> bool:
        return bool(fin_ops["v"](v_arr).addressable_data(0))

    j_v_acc = 0.0
    j_x_acc = 0.0
    gx_loc = jnp.zeros_like(x_loc) if grad else None
    a_sharded_list = [] if not grad else None

    try:
        for q in range(n_q):
            kq_q = coup_q = b_loc = lam_q = None
            L_q = a_loc = a_face = g_face = g_face_lu = None
            ta = res_v = res_x = aa_sum = r2_loc = rel_res = None
            z_loc = z_face = tz = rel_z = wv_d = wx_d = gx_part = None
            a_retained = False
            z_retained = False
            try:
                kq_q = device_put_process_local(np.ascontiguousarray(t["kq_h"][q], dtype=np.int32), rep)
                coup_q = _q_slice_on_device(problem.couplings, q, mesh)
                b_loc, lam_q = progs["rhs"](x_loc, kq_q, coup_q)

                # Check if we can reuse host-cached L_q via matrix-free batched PCG
                used_pcg = False
                disp = 1.0
                if pcg_on and q in pcg["L_host"]:
                    u_prev = pcg["u_ref"].get(q)
                    if u_prev is not None and u_prev.shape == u_host.shape:
                        du = np.abs((u_host - u_prev + 0.5) % 1.0 - 0.5)
                        disp = float(np.max(du))
                    if disp <= _PCG_MAX_DISP:
                        L_q = _stage_L_from_host(*pcg["L_host"][q], mesh=mesh, n_pad=n_pad)

                        def _mv(v):
                            return progs["matvec"](x_loc, v, kq_q, lam_q)

                        def _pre(r):
                            return from_face(cholesky_solve(L_q, to_face(r), mesh=mesh, backend=chol_bk))

                        if disp == 0.0:
                            # Exact same points (e.g., post-descent validation on same rows!): direct potrs, 0 PCG iters!
                            a_loc = _pre(b_loc)
                            used_pcg = True
                            pcg["hits"] += 1
                        else:
                            a0 = pcg["a_prev"].get((coup_id, q))
                            a_try, ok_a, it_a, rel_a = _batched_pcg_solve(_mv, _pre, b_loc, a0, mesh)
                            pcg["pcg_iters"] += it_a
                            if ok_a:
                                a_loc = a_try
                                used_pcg = True
                                pcg["hits"] += 1
                            else:
                                if a_try is not a0:
                                    _safe_delete_arr(a_try)
                                _safe_delete_arr(L_q)
                                L_q = None

                if not used_pcg:
                    g_face, lam_q2 = gram_1q(x_loc, kq_q)
                    _safe_delete_arr(lam_q)
                    lam_q = lam_q2
                    try:
                        L_q, _ = cholesky_factor(g_face, mesh=mesh, backend=chol_bk, transposed=use_trans)
                        a_face = cholesky_solve(L_q, to_face(b_loc), mesh=mesh, backend=chol_bk)
                        a_loc = from_face(a_face)
                        _safe_delete_arr(a_face)
                        a_face = None
                        if not (_is_finite_L(L_q) and _is_finite_v(a_loc)):
                            raise ValueError("Cholesky factor/solve output is not positive definite (non-finite)")
                        if not use_trans:
                            _safe_delete_arr(g_face)
                            g_face = None
                        if pcg_on and max_cached_q > 0 and (q in pcg["L_host"] or len(pcg["L_host"]) < max_cached_q):
                            pcg["L_host"].pop(q, None)
                            pcg["L_host"][q] = _stage_L_to_host(L_q, mesh)
                            pcg["u_ref"][q] = u_host.copy()
                        pcg["refreshes"] += 1
                    except (ValueError, RuntimeError) as err:
                        if "not positive definite" not in str(err).lower():
                            raise
                        # Automatic pivoted-LU fallback on grid-agreed non-PD trial step (closes T4 & P1-6!)
                        _safe_delete_arr(a_face)
                        a_face = None
                        _safe_delete_arr(a_loc)
                        a_loc = None
                        _safe_delete_arr(L_q)
                        L_q = None
                        pcg["L_host"].pop(q, None)
                        pcg["u_ref"].pop(q, None)
                        if use_trans:
                            g_face_lu, _ = _gram_subtiled_program(
                                mesh, left, right, n_log, n_pad, ns, ridge, transposed=False)(x_loc, kq_q)
                        else:
                            g_face_lu = g_face
                            g_face = None
                        lu_plan = linalg_plan("solve_lu", mesh, backend=setup["provider"], n=n_pad,
                                              batched_route="auto", budget_bytes=setup["room"])
                        a_face = lu_plan.batched(_copy_face(mesh)(g_face_lu) if grad else g_face_lu, to_face(b_loc))
                        a_loc = from_face(a_face)
                        _safe_delete_arr(a_face)
                        a_face = None
                        if not grad:
                            _safe_delete_arr(g_face_lu)
                            g_face_lu = None
                        L_q = ("lu_fallback", lu_plan, g_face_lu if grad else None)

                ta, res_v, res_x, aa_sum, r2_loc, rel_res = progs["after_a"](x_loc, a_loc, b_loc, kq_q, coup_q, lam_q)
                rel_f = float(rel_res.addressable_data(0))
                pcg["max_rel_res"] = max(pcg["max_rel_res"], rel_f)
                if not np.isfinite(rel_f) or rel_f > 1e-4:
                    # Residual guard (T3): refuse corrupted potrs output rather than silently returning bad J
                    raise ValueError(
                        f"GATE refine_face_value: got solve residual {rel_f:.3e} for q={q} on the 'mesh' Cholesky route; "
                        "want <= 1e-4; why: distributed potrs residual exceeded guard; fix: inspect conditioning or use LU")

                j_v_acc += 2.0 * float(t["wv_h"][q]) * float(res_v.addressable_data(0))
                j_x_acc += 2.0 * float(t["wx_h"][q]) * float(res_x.addressable_data(0))
                _safe_delete_arr(b_loc)
                b_loc = None

                if grad:
                    if isinstance(L_q, tuple) and L_q[0] == "lu_fallback":
                        z_face = L_q[1].batched(L_q[2], to_face(r2_loc))
                        z_loc = from_face(z_face)
                        _safe_delete_arr(z_face)
                        z_face = None
                    elif used_pcg and disp > 0.0:
                        def _mv_z(v):
                            return progs["matvec"](x_loc, v, kq_q, lam_q)

                        def _pre_z(r):
                            return from_face(cholesky_solve(L_q, to_face(r), mesh=mesh, backend=chol_bk))

                        z0 = pcg["z_prev"].get((coup_id, q))
                        z_try, ok_z, it_z, _ = _batched_pcg_solve(_mv_z, _pre_z, r2_loc, z0, mesh)
                        pcg["pcg_iters"] += it_z
                        if ok_z:
                            z_loc = z_try
                        else:
                            # Refresh L_q on the fly for z if PCG stalled (with LU fallback safety)
                            if z_try is not z0:
                                _safe_delete_arr(z_try)
                            _safe_delete_arr(L_q)
                            L_q = None
                            g_face, _ = gram_1q(x_loc, kq_q)
                            try:
                                L_q, _ = cholesky_factor(g_face, mesh=mesh, backend=chol_bk, transposed=use_trans)
                                z_face = cholesky_solve(L_q, to_face(r2_loc), mesh=mesh, backend=chol_bk)
                                z_loc = from_face(z_face)
                                _safe_delete_arr(z_face)
                                z_face = None
                                if not (_is_finite_L(L_q) and _is_finite_v(z_loc)):
                                    raise ValueError("Cholesky factor/solve output is not positive definite (non-finite)")
                                if not use_trans:
                                    _safe_delete_arr(g_face)
                                    g_face = None
                                if pcg_on and max_cached_q > 0 and (q in pcg["L_host"] or len(pcg["L_host"]) < max_cached_q):
                                    pcg["L_host"].pop(q, None)
                                    pcg["L_host"][q] = _stage_L_to_host(L_q, mesh)
                                    pcg["u_ref"][q] = u_host.copy()
                                pcg["refreshes"] += 1
                            except (ValueError, RuntimeError) as err:
                                if "not positive definite" not in str(err).lower():
                                    raise
                                _safe_delete_arr(z_face)
                                z_face = None
                                _safe_delete_arr(z_loc)
                                z_loc = None
                                _safe_delete_arr(L_q)
                                L_q = None
                                pcg["L_host"].pop(q, None)
                                pcg["u_ref"].pop(q, None)
                                if use_trans:
                                    g_face_lu, _ = _gram_subtiled_program(
                                        mesh, left, right, n_log, n_pad, ns, ridge, transposed=False)(x_loc, kq_q)
                                else:
                                    g_face_lu = g_face
                                    g_face = None
                                lu_plan = linalg_plan("solve_lu", mesh, backend=setup["provider"], n=n_pad,
                                                      batched_route="auto", budget_bytes=setup["room"])
                                z_face = lu_plan.batched(g_face_lu, to_face(r2_loc))
                                z_loc = from_face(z_face)
                                _safe_delete_arr(z_face)
                                z_face = None
                                _safe_delete_arr(g_face_lu)
                                g_face_lu = None
                    else:
                        z_face = cholesky_solve(L_q, to_face(r2_loc), mesh=mesh, backend=chol_bk)
                        z_loc = from_face(z_face)
                        _safe_delete_arr(z_face)
                        z_face = None

                    tz, rel_z = progs["after_z"](x_loc, z_loc, r2_loc, kq_q, lam_q)
                    rel_zf = float(rel_z.addressable_data(0))
                    pcg["max_rel_res"] = max(pcg["max_rel_res"], rel_zf)
                    if not np.isfinite(rel_zf) or rel_zf > 1e-4:
                        raise ValueError(
                            f"GATE refine_face_value: got adjoint solve residual {rel_zf:.3e} for q={q} on the 'mesh' Cholesky route; "
                            "want <= 1e-4; why: distributed adjoint solve residual exceeded guard; fix: inspect conditioning or use LU")

                    if pcg_on:
                        old_a = pcg["a_prev"].get((coup_id, q))
                        if old_a is not None and old_a is not a_loc:
                            _safe_delete_arr(old_a)
                        old_z = pcg["z_prev"].get((coup_id, q))
                        if old_z is not None and old_z is not z_loc:
                            _safe_delete_arr(old_z)
                        pcg["a_prev"][(coup_id, q)] = a_loc
                        pcg["z_prev"][(coup_id, q)] = z_loc
                        a_retained = True
                        z_retained = True

                    wv_d = device_put_process_local(np.asarray(t["wv_h"][q], dtype=np.float64), rep)
                    wx_d = device_put_process_local(np.asarray(t["wx_h"][q], dtype=np.float64), rep)
                    gx_part = progs["grad_q"](x_loc, a_loc, z_loc, ta, tz, kq_q, coup_q, wv_d, wx_d, aa_sum)
                    _safe_delete_arr(tz)
                    tz = None
                    gx_new = gx_loc + gx_part
                    _safe_delete_arr(gx_loc)
                    _safe_delete_arr(gx_part)
                    gx_part = None
                    gx_loc = gx_new
                else:
                    if a_loc is pcg["a_prev"].get((coup_id, q)):
                        a_loc = col_ops["copy"](a_loc)
                    a_sharded_list.append(a_loc)
                    a_retained = True
            finally:
                for _buf in (
                    a_face, z_face, g_face, g_face_lu,
                    b_loc, r2_loc, ta, tz,
                    res_v, res_x, aa_sum, rel_res, rel_z,
                    wv_d, wx_d, gx_part,
                    coup_q, kq_q, lam_q, L_q,
                ):
                    _safe_delete_arr(_buf)
                if not a_retained and a_loc is not None and a_loc is not pcg["a_prev"].get((coup_id, q)):
                    _safe_delete_arr(a_loc)
                if not z_retained and z_loc is not None and z_loc is not pcg["z_prev"].get((coup_id, q)):
                    _safe_delete_arr(z_loc)
    except Exception:
        _safe_delete_arr(gx_loc)
        if a_sharded_list is not None:
            cached_a = tuple(pcg["a_prev"].values())
            for _a in a_sharded_list:
                if _a is not None and all(_a is not _ca for _ca in cached_a):
                    _safe_delete_arr(_a)
        raise

    _STATE["last_route"] = ("mesh", True)
    _STATE["last_mesh"] = dict(
        provider=chol_bk, algo="cholesky", width=1, groups=n_q,
        room=setup["room"], workspace=setup["workspace"],
        pcg_hits=pcg["hits"], pcg_refreshes=pcg["refreshes"],
        pcg_iters=pcg["pcg_iters"], max_rel_res=pcg["max_rel_res"],
    )
    return j_v_acc, j_x_acc, gx_loc, a_sharded_list


def _evaluate_on_mesh_lu(problem: RefineProblem, t: dict, x, mesh, n_log: int, card: float, grad: bool):
    """Fallback whole-mesh route using ``distrib_la.plan("solve_lu")`` (non-square meshes & LU stand-in tests)."""
    from distrib_la import batch_layout

    left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
    ridge = float(problem.ridge_rel)
    n_pad, n_q = int(t["n_pad"]), int(t["n_q"])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nk, nb, ns = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    held = 16.0 * 2 * nk * nb * ns * n_log + float(_STATE.get("source_bytes", 0.0))
    setup = _mesh_setup(mesh, n_pad, n_q, card, held)
    plan, width = setup["plan"], setup["width"]
    n_rhs = int(np.shape(problem.couplings)[1])
    progs = _mesh_programs(mesh, left, right, int(problem.n_occ), n_log, ridge)
    tile = (n_pad // px) * (n_pad // py)
    gram_bytes = (nk + 2) * ns * ns * tile * 16
    stream = gram_bytes + 2 * min(width, n_q) * tile * 16 > 0.6 * card
    gram = _gram_program(mesh, left, right, n_log, ridge, stream)
    everywhere = _everywhere(mesh)
    j_parts_h = np.zeros(2, dtype=np.float64)
    gx_total = jnp.zeros_like(x) if grad else None
    parts = []
    for tg in _group_tables(t, problem, mesh, width):
        to_face, back = _face_exchange_programs(mesh, n_log, n_pad, n_rhs, int(tg["n_q"]))

        def solve(stack, rhs_b):
            return back(plan.batched(stack, to_face(everywhere(rhs_b))))

        g_face = gram(x, tg["kq"], t["idx_x"], t["idx_y"])
        if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"):
            g_face = _as_face(mesh)(g_face)
        q_args = (tg["kq_b"], tg["c_b"], tg["wv_b"], tg["wx_b"])
        b_b = progs["rhs"](x, tg["kq_b"], tg["c_b"])
        if grad:
            a_b = batch_layout(solve(_copy_face(mesh)(g_face), b_b), mesh)
            j_parts, r2_b = progs["mid"](x, a_b, *q_args)
            z_b = batch_layout(solve(g_face, r2_b), mesh)
            gx = progs["grad"](x, a_b, z_b, *q_args)
            gx_total = gx_total + gx
            del r2_b, z_b, gx
        else:
            a_rep = solve(g_face, b_b)
            a_b = batch_layout(a_rep, mesh)
            j_parts = progs["caps"](x, a_b, *q_args)
            parts.append(a_rep)
        j_parts_h += np.asarray(j_parts.addressable_data(0), dtype=np.float64)
        del g_face, b_b, a_b
    a_all = None
    if not grad:
        a_all = batch_layout(parts[0] if len(parts) == 1 else _join_q(mesh)(*parts), mesh)
    _STATE["last_route"] = ("mesh", bool(stream))
    _STATE["last_mesh"] = dict(provider=setup["provider"], algo="solve_lu", width=int(width),
                               groups=-(-n_q // int(width)), room=setup["room"], workspace=setup["workspace"])
    return float(j_parts_h[0]), float(j_parts_h[1]), gx_total, a_all


def _evaluate(problem: RefineProblem, rows, lattice, mesh, orbitals, chunk_bytes: int, route: str, grad: bool,
              budget: float | None = None):
    """Evaluate ``(j_v, j_x, dJ/du or None, a_out or None, u, n_log, is_sharded_a, n_pad)`` at ``u = rows / lattice``."""
    from distrib_la import batch_layout

    rows = np.asarray(rows, dtype=np.int64)
    n_log = int(rows.shape[0])
    n_q = int(np.shape(problem.kq)[0])
    card = card_bytes(mesh, budget)
    how, _, refusal = route_verdict(n_log, n_q, mesh, route, card)
    if refusal is not None:
        raise ValueError(
            f"GATE refine_face_route: got {n_log} points on the {how!r} route (--refine-face-route {route}): "
            f"{refusal}; want the pair Grams of every q solved on their q owners (a matrix with its factor and "
            "working copies inside half a card) or on the whole mesh (distrib_la's distributed solver, the "
            "Gram faces of one q inside half a card); why: the step needs two solves with every pair Gram; fix: "
            "fewer points, more memory per card, more devices, or the other route where it exists")
    name_m = mesh_provider(mesh, _padded_extent(n_log, mesh, for_mesh=True))[0] if how == "mesh" else None
    use_chol_mesh = (how == "mesh") and _use_mesh_cholesky(mesh, name_m)
    t = _q_tables(problem, mesh, n_log, for_mesh=use_chol_mesh)
    src = _orbital_source(problem, mesh, orbitals, card)
    rep = NamedSharding(mesh, P())
    u = device_put_process_local(rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :], rep)
    x, x_stored = _orbitals_eval(src, u, n_log, int(t["n_pad"]), mesh, orbitals, int(chunk_bytes),
                                 point_sharded=use_chol_mesh)
    grad_host = a_out = None
    is_sharded_a = False
    if how == "mesh":
        _STATE["source_bytes"] = sum(float(v.nbytes) for v in src.values()
                                     if isinstance(v, jax.Array)) / int(mesh.devices.size)
        if use_chol_mesh:
            j_v, j_x_raw, gx_loc, a_out = _evaluate_on_mesh_cholesky(
                problem, t, x, src, u, mesh, n_log, card, grad, orbitals, int(chunk_bytes))
            is_sharded_a = True
            if grad:
                grad_host = _orbitals_pull(src, u, gx_loc, x_stored, n_log, mesh, orbitals, int(chunk_bytes),
                                           point_sharded=True)
                gx_loc.delete()
        else:
            j_v, j_x_raw, gx_rep, a_out = _evaluate_on_mesh_lu(problem, t, x, mesh, n_log, card, grad)
            if grad:
                grad_host = _orbitals_pull(src, u, gx_rep, x_stored, n_log, mesh, orbitals, int(chunk_bytes),
                                           point_sharded=False)
                gx_rep.delete()
    else:
        left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
        ridge = float(problem.ridge_rel)
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        nk, ns = int(x.shape[0]), int(x.shape[2])
        tile = (t["n_pad"] // px) * (t["n_pad"] // py)
        gram_bytes = (nk + 2) * ns * ns * tile * 16
        stream = gram_bytes + 2 * n_q * tile * 16 > 0.6 * card
        g_face = _gram_program(mesh, left, right, n_log, ridge, stream)(x, t["kq"], t["idx_x"], t["idx_y"])
        if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"):
            g_face = _as_face(mesh)(g_face)
        g_b = batch_layout(g_face, mesh)
        g_face.delete()
        _STATE["last_route"] = (how, bool(stream))
        q_args = (x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"])
        q_key = (mesh, left, right, int(problem.n_occ), n_log, ridge)
        if grad:
            j_parts, gx = _q_program(*q_key)(*q_args)
            g_b.delete()
            grad_host = _orbitals_pull(src, u, gx, x_stored, n_log, mesh, orbitals, int(chunk_bytes),
                                       point_sharded=False)
            gx.delete()
        else:
            j_parts, a_out = _q_program(*q_key, grad=False)(*q_args)
            g_b.delete()
        del q_args
        jp_h = np.asarray(j_parts.addressable_data(0), dtype=np.float64)
        j_v, j_x_raw = float(jp_h[0]), float(jp_h[1])

    j_x = j_x_raw if t["no"] > 0 else 0.0
    check_values(j_v, j_x, t["norm_v"], t["norm_x"], how)
    return j_v, j_x, grad_host, a_out, u, n_log, is_sharded_a, int(t["n_pad"])


def check_values(j_v: float, j_x: float, norm_v: float, norm_x: float, how: str) -> None:
    """Refuse ``J_v``, ``J_x`` that no correct factorization and solve return (``GATE refine_face_value``)."""
    eps = _VALUE_SLACK
    ok = np.isfinite(j_v) and np.isfinite(j_x) and -eps <= j_v <= 1.0 + eps and j_x >= -eps
    top = None
    if ok and norm_x > 0.0:
        top = (j_v + eps) * (float(norm_v) / float(norm_x)) + eps
        ok = j_x <= top
    if not ok:
        bound = "" if top is None else f" (here {top:.6g})"
        raise ValueError(
            f"GATE refine_face_value: got J_v = {j_v!r}, J_x = {j_x!r} on the {how!r} route; want J_v between 0 "
            f"and 1 and J_x between 0 and J_v x (all pairs' weight / occupied pairs' weight){bound}: relative "
            "residuals, the occupied pairs' a part of the whole; why: the factorization or a solve returned "
            "wrong numbers; fix: the other route (--refine-face-route owners or mesh), and report it")


def value_and_grad_face(problem: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                        chunk_bytes: int = 64 << 20, route: str = "auto",
                        budget: float | None = None) -> RefineValue:
    """``J``, ``J_v``, ``J_x`` and ``dJ/du (N, 3)`` at ``u = rows / lattice``; the same numbers on every rank."""
    j_v, j_x, grad, _, _, _, _, _ = _evaluate(problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, True,
                                              budget)
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, grad)


def exchange_sums_face(problem: RefineProblem, exact: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                       chunk_bytes: int = 64 << 20, route: str = "auto",
                       budget: float | None = None) -> RefineValue:
    """Per-band exchange sums ``RefineValue.band_caps (n_k, L_exact, 3)`` under the fit of ``problem``."""
    if np.shape(exact.kq) != np.shape(problem.kq):
        raise ValueError(f"the exact pairs must use the q and k of the problem: kq {np.shape(exact.kq)} against "
                         f"{np.shape(problem.kq)}")
    if int(np.shape(exact.couplings)[1]) != int(np.shape(problem.couplings)[1]):
        raise ValueError(f"the exact pairs must carry the probes of the problem: {np.shape(exact.couplings)[1]} "
                         f"probes against {np.shape(problem.couplings)[1]}")
    j_v, j_x, _, a_out, u, n_log, is_sharded_a, n_pad = _evaluate(
        problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, False, budget)
    if is_sharded_a:
        band_caps = _band_caps(exact, None, u, n_log, mesh, sharded_a=a_out, n_pad=n_pad)
        for _a in a_out:
            _a.delete()
    else:
        band_caps = _band_caps(exact, a_out, u, n_log, mesh)
        del a_out
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, None, band_caps)
