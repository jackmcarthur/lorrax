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
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding

from common.collectives import (
    QHostSpill,
    _parallel_copy_2d,
    agree_io_error,
    allocate_q_host_spill,
    device_put_process_local,
    device_put_process_local_cached,
    gather_to_host,
    is_host_spill,
    is_q_spill,
    ordered_psum,
    q_host_spill_nbytes,
    release_host_spill,
    restore_q_host_spill_streaming,
    slice_host_spill,
    to_transpose_partner,
    write_q_host_slice,
    write_q_host_subtile,
)
from common.log import get_logger
from . import es_nufft as _en
from .refine_descent import TrialStepRejected
from .refine_objective import RefineProblem, RefineValue, _g_bounds_from_miller, _rank_hbm_budget_bytes
from .refine_sketch import _grid_slot_update_program

log = get_logger(__name__)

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
_EXACT_GRID_TILE_BYTES = 3 << 30  # transient u_grid cap per exact validation band tile (<= 3 GiB/GPU)
_EXACT_NUFFT_MIN_PW = 512      # plane-wave threshold above which exact validation auto-streams FACE_NUFFT
_EXACT_DEFAULT_NUFFT = (6, 1.5)  # default ES-NUFFT (w, sigma) for streamed exact validation (<= 1e-10 parity)
_CAPS_TILE_BYTES = 256 << 20   # (left bands x probes, n_s N_loc) tile of the exchange sums
_DEFAULT_EXACT_PHASE_BYTES = 512 << 20
_EXACT_PHASE_BYTES = _DEFAULT_EXACT_PHASE_BYTES  # default/override phase cap (scales to min(2 GiB, 10% card))
_CONTRACTION_TILE_BYTES = 256 << 20  # default GEMM working buffer inside _forms / _rhs / _analytic_grad (scales with card)
_SUBTILE_BYTES = 128 << 20     # max (sub_i x sub_j) subtile inside _gram_subtiled_program
_HOST_STAGE_BYTES = 256 << 20  # max chunk for D2H / H2D staging of recycled L_q (<= 512 MiB PJRT rule)
_PCG_RTOL = 1e-11
_PCG_XTOL = 1e-10
_PCG_RTOL_FLOOR = 1e-13
_PCG_FREEZE_TOL = 1e-14
_PCG_MAX_RESTARTS = 2
_PCG_MAX_ITERS = 40
_PCG_MAX_DISP = 1e-3           # hard fractional cap (bulk moves use tighter physics gate 3*sqrt(ridge)/k_max)
_PCG_HOST_FRACTION = 0.45      # legacy alias; unified per-process cap is _UNIFIED_HOST_FRACTION
_GRAM_HOST_FRACTION = 0.35     # legacy alias; unified per-process cap is _UNIFIED_HOST_FRACTION
_UNIFIED_HOST_FRACTION = 0.55  # unified per-process host RAM cap: u_grid_spill + L_host + g_spills <= 0.55 * host_ram_proc
_U_GRID_RESIDENT_FRACTION = 0.25  # auto-stream excess u_grid slots when all slots exceed this fraction of GPU card
_VALUE_SLACK = 1e-6            # round-off allowed on the bounds of check_values
FACE_MESH_SOLVER = "auto"      # "auto" (Cholesky on CUDA square mesh), "cholesky", or "lu"
FACE_PCG_RECYCLE: bool | None = None  # None: auto-enable when N_pad >= 1024; bool forces on/off
FACE_EXACT_ORBITALS: str | tuple[int, float] = "auto"  # "auto", "direct", or (w, sigma) for exact validation
FACE_L_HOST_FP32: bool = True  # store host-cached L_q in c64/f32 (upcast to c128/f64 on-GPU; 2-4x less host RAM)
FACE_REAL_TRIM_Q: bool = True  # exact float64 dpotrf/dpotrs for real-symmetric TRIM q (2q in Z^3) under TRS
FACE_GRAM_ALL_Q: bool = True   # subtile-outer single-pass all-q TRS Gram (GPU-resident when room allows, else QHostSpill)
FACE_GRAM_GPU_RESIDENT: bool = True  # keep assembled q-Grams GPU-resident when they fit in GPU HBM headroom
FACE_U_GRID_STREAM: bool | None = None  # None: budget-gated multi-slot u_grid residency; True forces 1-slot; False forces all-resident
FACE_TWO_PHASE: bool = True    # deterministic 2-phase continuation ([Gamma, diag-edge]@1e-9 -> all-q@1e-9) for n_q >= 4
FACE_PHASE_A_RIDGE: float = 1e-9  # Phase A regularization for 2-phase continuation (matches exact ridge_rel)


def _release_L_host_entry(entry) -> None:
    """Release a host-cached ``L_q`` entry (host/disk spill or plain shard dict)."""
    if entry is None:
        return
    if is_host_spill(entry):
        release_host_spill(entry)
        return
    if isinstance(entry, tuple) and entry and is_host_spill(entry[0]):
        release_host_spill(entry[0])


def _safe_delete_arr(arr) -> None:
    """Idempotently delete a device array, Cholesky handle, host/disk spill, or ``lu_fallback`` tuple."""
    if arr is None:
        return
    if is_host_spill(arr):
        release_host_spill(arr)
        return
    if isinstance(arr, tuple) and arr and arr[0] == "lu_fallback":
        if len(arr) > 2:
            _safe_delete_arr(arr[2])
        return
    raw = arr.raw if hasattr(arr, "raw") else arr
    if isinstance(raw, jax.Array) and not raw.is_deleted():
        raw.delete()


def _release_orbital_source_entry(src) -> None:
    """Release all device arrays and host spills held by one ``_STATE['sources']`` entry."""
    if not isinstance(src, dict):
        return
    cur = src.get("u_grid_cur")
    if isinstance(cur, tuple) and len(cur) >= 2:
        _safe_delete_arr(cur[1])
    src["u_grid_cur"] = None
    pinned = src.get("u_grid_pinned")
    if isinstance(pinned, dict):
        for _pv in pinned.values():
            _safe_delete_arr(_pv)
        pinned.clear()
    sk_list = src.get("slot_kpts_list")
    if isinstance(sk_list, list):
        for _sv in sk_list:
            _safe_delete_arr(_sv)
        sk_list.clear()
    for _v in src.values():
        _safe_delete_arr(_v)


def _release_q_table_groups(groups) -> None:
    """Release all device arrays inside a ``q_tables['groups']`` mapping and clear it."""
    if not isinstance(groups, dict):
        return
    for grp_list in groups.values():
        if isinstance(grp_list, (list, tuple)):
            for grp in grp_list:
                if isinstance(grp, dict):
                    for _gv in grp.values():
                        _safe_delete_arr(_gv)
    groups.clear()


def _release_q_table_entry(entry) -> None:
    """Release all owned device arrays inside one ``_STATE['q_tables']`` entry."""
    # entry is (caller_couplings, n_log, owned_dict); never delete caller_couplings
    tbl = entry[2] if isinstance(entry, tuple) and len(entry) >= 3 else None
    if isinstance(tbl, dict):
        for k_t, v_t in tbl.items():
            if k_t == "groups":
                _release_q_table_groups(v_t)
            elif v_t is not entry[0]:
                _safe_delete_arr(v_t)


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
        l_host = pcg.get("L_host")
        if isinstance(l_host, dict):
            for _v in l_host.values():
                _release_L_host_entry(_v)
            l_host.clear()
        for host_k in ("u_ref", "coup_refs"):
            if isinstance(pcg.get(host_k), dict):
                pcg[host_k].clear()
    sources = _STATE.get("sources")
    if isinstance(sources, dict):
        for src in sources.values():
            _release_orbital_source_entry(src)
    q_tables = _STATE.get("q_tables")
    if isinstance(q_tables, dict):
        for entry in q_tables.values():
            _release_q_table_entry(entry)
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
    """Agreed available host RAM per local mesh device (bytes), delegated to ``common.gpu_utils``."""
    from common.gpu_utils import host_bytes_per_process

    n_local = max(1, sum(1 for d in mesh.devices.flat if d.process_index == jax.process_index()))
    per_proc = float(host_bytes_per_process(1.0))
    if not math.isfinite(per_proc) or per_proc >= 1e20:
        return 16e9 / float(n_local)
    return max(0.0, per_proc) / float(n_local)


def _host_ram_per_process_bytes(mesh) -> float:
    """Live agreed available host RAM for THIS process (bytes), refreshed on every call."""
    n_local = max(1, sum(1 for d in mesh.devices.flat if d.process_index == jax.process_index()))
    return max(0.0, float(_host_ram_per_rank_bytes(mesh)) * float(n_local))


def _u_grid_spill_process_bytes(src: dict) -> float:
    """Actual host RAM bytes held in THIS process by ``src['u_grid_spill']``."""
    sp = src.get("u_grid_spill")
    if is_q_spill(sp):
        return float(q_host_spill_nbytes(sp))
    return 0.0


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


def _extract_trs_k_meta(reader, nk: int) -> tuple[list[int], np.ndarray | None, np.ndarray | None]:
    """Return ``(k_indices, trs_parent_pos, trs_is_conj)`` when ``reader`` certifies exact TRS k-partners.

    Checks explicit ``trs_k_*`` attributes first, then falls back to ``sharded_carrier``'s lockstep
    ``(slot_of_k, is_conj_of_k, k_par_of_k)`` metadata (which constructs ``-k`` by exact ``apply_trs_G``).
    Returns ``(list(range(nk)), None, None)`` when TRS k-reduction does not apply.
    """
    trs_k_idx = getattr(reader, "trs_k_indices", None)
    trs_parent = getattr(reader, "trs_k_parent_pos", None)
    trs_is_conj = getattr(reader, "trs_k_is_conj", None)
    if trs_k_idx is not None and trs_parent is not None and trs_is_conj is not None:
        return (
            [int(v) for v in trs_k_idx],
            np.asarray(trs_parent, dtype=np.int32),
            np.asarray(trs_is_conj, dtype=bool),
        )
    carrier = getattr(reader, "sharded_carrier", None)
    if carrier is not None and len(carrier) >= 6:
        _, _, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier[:6]
        ic = np.asarray(is_conj_of_k, dtype=bool)
        kp = np.asarray(k_par_of_k, dtype=np.int64)
        sl = np.asarray(slot_of_k, dtype=np.int64)
        if len(ic) == int(nk) and bool(np.any(ic)):
            parents = [int(k) for k in range(int(nk)) if not ic[k]]
            par_pos = {k: i for i, k in enumerate(parents)}
            if (len(parents) < int(nk)
                    and all(int(kp[k]) in par_pos and int(sl[k]) == int(sl[int(kp[k])]) for k in range(int(nk)))):
                p_pos = np.asarray([par_pos[int(kp[k])] for k in range(int(nk))], dtype=np.int32)
                return parents, p_pos, ic
    return list(range(int(nk))), None, None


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
    key = (
        ("x_values", mesh, int(point_chunk))
        if (int(n_pad) == 0 and not point_sharded)
        else ("x_direct_eval", mesh, int(point_chunk), int(n_pad), bool(point_sharded))
    )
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


def _direct_phase_budget_bytes(card: float | None = None) -> int:
    """Phase-matrix byte budget for direct PW eval/pull: scales up to ``min(2 GiB, 10% card)``."""
    if int(_EXACT_PHASE_BYTES) != _DEFAULT_EXACT_PHASE_BYTES:
        return int(_EXACT_PHASE_BYTES)
    from runtime.tiles import static_cap_bytes
    return static_cap_bytes(
        0.10, floor=int(_EXACT_PHASE_BYTES), ceil=2 << 30,
        budget_bytes=0 if card is None else card, snap=False,
    )


def _direct_point_chunk(
    n_points: int, ng: int, *, bytes_per_g: int = 16, card: float | None = None,
) -> int:
    """Bounded point chunk ``pc`` using true per-G bytes (16 values-only, 32 pullback)."""
    from runtime.tiles import tile_units
    return tile_units(
        max(1, int(bytes_per_g)) * max(1, int(ng)), max(1, int(n_points)),
        cap_bytes=_direct_phase_budget_bytes(card),
    )


def _x_grid_eval_program(mesh, w: int, sigma: float, chunk_bytes: int, nk_stored: int, nb: int, ns: int,
                         n_pad: int, point_sharded: bool):
    """Values-only NUFFT evaluation from ``(k, channel_block)``-sharded ``u_grid`` (never computes ``dX/du``).

    When ``point_sharded=True``, a single ``lax.all_to_all`` transposes directly into
    ``X_loc (nk_stored, nb, ns, N_pad)`` at ``P(None, None, None, axes)`` without ever replicating ``X``.
    """
    eff_cb = min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES)
    key = ("x_grid_eval", mesh, int(w), float(sigma), eff_cb, int(nk_stored), int(nb), int(ns),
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
                                            chunk_bytes=eff_cb, weights=weights)  # (ch_loc, n)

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
    eff_cb = min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES)
    key = ("x_grid_pull", mesh, int(w), float(sigma), eff_cb, int(nk_stored), int(nb), int(ns),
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
                    chunk_bytes=eff_cb, weights=weights)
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


class _BoundScalarJit:
    """Thin callable binding default trailing replicated scalar(s) onto a cached JIT executable.

    ZERO extra JIT compilation: calling or lowering invokes the exact same cached executable in
    ``_PROGRAMS`` (accessible via ``._jit``) with trailing ``jnp.float64`` / ``jnp.bool_`` operand(s).
    """

    def __init__(self, fn, mesh, defaults: tuple[tuple[object, object], ...], *, n_base_args: int):
        self._jit = fn
        self._mesh = mesh
        self._defaults = defaults
        self._n_base = int(n_base_args)

    def _extra_vals(self, n_given: int):
        rep = NamedSharding(self._mesh, P())
        missing = self._defaults[max(0, int(n_given) - self._n_base):]
        return tuple(
            device_put_process_local_cached(np.asarray(val, dtype=dt), rep)
            for dt, val in missing
        )

    def _extra_avals(self, n_given: int):
        rep = NamedSharding(self._mesh, P())
        missing = self._defaults[max(0, int(n_given) - self._n_base):]
        return tuple(
            jax.ShapeDtypeStruct((), jnp.dtype(dt), sharding=rep)
            for dt, _ in missing
        )

    def __call__(self, *args):
        return self._jit(*args, *self._extra_vals(len(args)))

    def lower(self, *args, **kwargs):
        return self._jit.lower(*args, *self._extra_avals(len(args)), **kwargs)

    def _cache_size(self) -> int:
        return self._jit._cache_size()


def _dev_cache_key(dev) -> tuple[str, int]:
    """Stable logical device identity ``(platform, device_id)`` (no raw ``id(dev)`` pointer)."""
    if dev is None:
        return ("default", 0)
    return (str(getattr(dev, "platform", "dev")), int(getattr(dev, "id", 0)))


def _l_shard_update_dev(dev=None):
    """In-place donated ``dynamic_update_slice`` for staging ``L_q`` shards H2D (upcasts c64/f32 -> c128/f64 on-GPU)."""
    key = ("l_shard_upd_dev", _dev_cache_key(dev))
    if key not in _PROGRAMS:
        def _refine_update_l_shard(dst, src, r0):
            src_c = src.astype(dst.dtype) if src.dtype != dst.dtype else src
            return lax.dynamic_update_slice(dst, src_c, (0, r0, 0))
        _PROGRAMS[key] = jax.jit(_refine_update_l_shard, donate_argnums=(0,))
    return _PROGRAMS[key]


def _l_shard_slice_dev(dev, slice_rows: int, out_dtype=None):
    """Fixed-shape ``lax.dynamic_slice`` (plus optional on-GPU FP32 cast) for D2H staging of ``L_q`` shards."""
    sr = int(slice_rows)
    dt_tag = None if out_dtype is None else str(np.dtype(out_dtype))
    key = ("l_shard_slice_dev", _dev_cache_key(dev), sr, dt_tag)
    if key not in _PROGRAMS:
        j_dt = None if out_dtype is None else jnp.dtype(out_dtype)
        def _refine_slice_l_shard(src, r0):
            sl = lax.dynamic_slice(src, (0, r0, 0), (src.shape[0], sr, src.shape[2]))
            return sl.astype(j_dt) if (j_dt is not None and sl.dtype != j_dt) else sl
        _PROGRAMS[key] = jax.jit(_refine_slice_l_shard)
    return _PROGRAMS[key]


def _l_shard_cast_dev(dev, out_dtype):
    """Single-compile device cast for whole-shard FP32 <-> FP64 conversion."""
    j_dt = jnp.dtype(out_dtype)
    key = ("l_shard_cast_dev", _dev_cache_key(dev), str(np.dtype(out_dtype)))
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda x: x.astype(j_dt))
    return _PROGRAMS[key]


def _band_slice_update_dev(dev=None):
    """In-place donated ``dynamic_update_slice`` for staging ``(nb, n_s, n_g)`` H2D (1x HBM)."""
    key = ("band_slice_upd_dev", _dev_cache_key(dev))
    if key not in _PROGRAMS:
        def _refine_update_band_slice(dst, src, b0):
            return lax.dynamic_update_slice(dst, src, (b0, 0, 0))
        _PROGRAMS[key] = jax.jit(_refine_update_band_slice, donate_argnums=(0,))
    return _PROGRAMS[key]


def _grids_kb_sharded(read_psi_G, miller, live, kpts, shape, k_indices, g_bounds, mesh, w: int, sigma: float,
                      card: float | None = None, *, band_slice: tuple[int, int] | None = None,
                      allow_over_card: bool = False):
    """Interpolation grids ``U (n_slots, N1, N2, N3, ch_loc)`` sharded over ``(k, channel_block)`` on all axes.

    Every device owns ``slots_per_dev = n_slots // P`` grids of ``ch_loc`` channels (zero idle GPUs even when
    ``len(k_indices) < P``).  Uses lockstep :meth:`ShardedCarriedBands.build_kb_grids` when ``read_psi_G`` is
    backed by ``ShardedCarriedBands`` (zero collective deadlocks) and in-place donated slice updates (1x HBM).
    """
    nb_all, ns = (int(v) for v in shape)
    b0, b1 = (0, nb_all) if band_slice is None else (int(band_slice[0]), int(band_slice[1]))
    nb = b1 - b0
    nk_stored = len(k_indices)
    axes = tuple(mesh.axis_names)
    by_slot = NamedSharding(mesh, P(axes))
    n_dev = int(mesh.devices.size)
    n_ch = nb * ns
    per_dev = grid_bytes_per_device(nk_stored, n_ch, g_bounds, n_dev, w, sigma)
    card_v = int(card_bytes(mesh, card))
    if (not allow_over_card) and per_dev > card_v:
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
            row_off + b0, row_off + b1, g_bounds, mesh, int(w), float(sigma),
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
    read_row_slice = getattr(read_psi_G, "read_row_slice", None)
    cache_all_k = (nk_stored * n_ch * n_g * 16 <= _HOST_STAGE_BYTES)

    shards = []
    k_cache: dict[int, np.ndarray] = {}
    for dev, idx in by_slot.addressable_devices_indices_map(shape_u).items():
        s_sl = idx[0]
        s0 = 0 if s_sl.start is None else int(s_sl.start)
        s1 = int(n_slots) if s_sl.stop is None else int(s_sl.stop)
        upd = _grid_slot_update_program(dev)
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
                        got = np.asarray(read_ch_slice(k_real, b0 * ns + c0, b0 * ns + c1), dtype=np.complex128)
                        raw[:c1 - c0] = np.where(live[k_real][None, :], got, 0.0)
                    else:
                        if k_real not in k_cache:
                            if not cache_all_k:
                                k_cache.clear()
                            if read_row_slice is not None:
                                arr = np.asarray(read_row_slice(k_real, b0, b1), dtype=np.complex128)
                            else:
                                arr = np.asarray(read_psi_G(k_real), dtype=np.complex128)[b0:b1]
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


def _u_grid_stream_plan(nk_stored: int, n_ch: int, g_bounds, n_dev: int, w: int, sigma: float,
                        card_v: float, mesh) -> tuple[bool, int]:
    """Budget-gated multi-slot residency plan ``(stream, k_pinned)`` for exact FP64 ``u_grid``.

    When all ``slots_per_dev`` exceed ``_U_GRID_RESIDENT_FRACTION * card_v``, pins ``k_pinned = max(0, k_res - 1)``
    slots permanently in GPU HBM (leaving 1 dynamic swap slot for the remaining ``slots_per_dev - k_pinned``
    host-spilled slots so total GPU HBM stays ``<= k_res * slot_bytes <= _U_GRID_RESIDENT_FRACTION * card_v``)
    instead of dropping to a 1-slot binary cliff.  Explicit ``FACE_U_GRID_STREAM=True`` forces 1-slot streaming
    (``k_pinned = 0``).
    """
    n_blk, _, _, n_slots = _kb_grid_layout(nk_stored, n_ch, n_dev)
    slots_per_dev = n_slots // max(1, int(n_dev))
    if slots_per_dev <= 1:
        return False, 0
    if FACE_U_GRID_STREAM is True:
        return True, 0
    if FACE_U_GRID_STREAM is False:
        return False, 0
    per_dev = float(grid_bytes_per_device(nk_stored, n_ch, g_bounds, n_dev, w, sigma))
    u_budget = _U_GRID_RESIDENT_FRACTION * float(card_v)
    if per_dev <= u_budget:
        return False, 0
    slot_bytes = per_dev / float(slots_per_dev)
    if slot_bytes > float(card_v):
        return False, 0
    k_res = max(1, min(slots_per_dev - 1, int(u_budget // max(1.0, slot_bytes))))
    k_pinned = max(0, k_res - 1)
    spill_slots = slots_per_dev - k_pinned
    n_local = max(1, sum(1 for d in mesh.devices.flat if d.process_index == jax.process_index()))
    spill_proc_bytes = float(n_local) * float(spill_slots) * slot_bytes
    host_proc = _host_ram_per_process_bytes(mesh)
    if spill_proc_bytes <= 0.35 * host_proc:
        return True, int(k_pinned)
    return False, 0


def _nufft_prepare_weights_program(mesh, grid_shape: tuple[int, int, int], w: int, sigma: float, need_grad: bool):
    """Hoisted ES-NUFFT 1D stencil index/weight builder (compiled once, reused across all slots & eval+pull)."""
    gs = tuple(int(v) for v in grid_shape[:3])
    key = ("nufft_prep_weights", mesh, gs, int(w), float(sigma), bool(need_grad))
    if key not in _PROGRAMS:
        beta = _en.default_beta(int(w), float(sigma))
        rep = NamedSharding(mesh, P())

        def _prep(u):
            wt = _en.prepare_eval_weights(u, gs, w=int(w), beta=beta, need_grad=bool(need_grad))
            return wt if need_grad else wt[:6]

        _PROGRAMS[key] = jax.jit(_prep, out_shardings=rep)
    return _PROGRAMS[key]


def _x_grid_eval_1slot_program(mesh, w: int, sigma: float, chunk_bytes: int):
    """Evaluate ONE resident ``u_slot (1, n_dev, N1, N2, N3, ch_loc)`` -> ``(n_dev, ch_loc, n)`` using hoisted weights."""
    eff_cb = min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES)
    key = ("x_grid_eval_1slot", mesh, int(w), float(sigma), eff_cb)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        beta = _en.default_beta(int(w), float(sigma))
        slot_sp = P(None, axes, None, None, None, None)

        def local(u_slot, kv_slot, u, ix, iy, iz, wx, wy, wz):
            u_s = u_slot[0, 0]
            kv = kv_slot[0]
            weights = (ix, iy, iz, wx, wy, wz, None, None, None)
            val = _en.eval_bloch_nufft(u_s, kv, u, w=int(w), beta=beta, chunk_bytes=eff_cb, weights=weights)
            return val[None]

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(slot_sp, P(axes, None), P()) + (P(),) * 6,
            out_specs=P(axes), check_vma=False))
    return _PROGRAMS[key]


def _x_grid_pull_1slot_program(mesh, w: int, sigma: float, chunk_bytes: int):
    """Exact pullback for ONE resident ``u_slot`` accumulating into device-local ``grad_acc (n_dev, n, 3)``."""
    eff_cb = min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES)
    key = ("x_grid_pull_1slot", mesh, int(w), float(sigma), eff_cb)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        beta = _en.default_beta(int(w), float(sigma))
        slot_sp = P(None, axes, None, None, None, None)

        def local(grad_acc, u_slot, kv_slot, u, g_slot, x_slot, ix, iy, iz, wx, wy, wz, dwx, dwy, dwz):
            u_s = u_slot[0, 0]
            kv = kv_slot[0]
            weights = (ix, iy, iz, wx, wy, wz, dwx, dwy, dwz)
            part = _en.pull_bloch_nufft(
                u_s, kv, u, jnp.conj(g_slot[0]), x_val=x_slot[0], w=int(w), beta=beta,
                chunk_bytes=eff_cb, weights=weights)
            return grad_acc + part[None]

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh,
            in_specs=(P(axes), slot_sp, P(axes, None), P(), P(axes), P(axes)) + (P(),) * 9,
            out_specs=P(axes), check_vma=False), donate_argnums=(0,))
    return _PROGRAMS[key]


def _stream_eval_pack_program(mesh, nk_stored: int, nb: int, ns: int, n_pad: int,
                              slots_per_dev: int, point_sharded: bool, layout: str):
    """Pack ``slots_per_dev`` streamed eval slices into ``X_loc`` or ``(n_slots, ch_loc, n)``."""
    key = ("stream_eval_pack", mesh, int(nk_stored), int(nb), int(ns), int(n_pad),
           int(slots_per_dev), bool(point_sharded), str(layout))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        n_ch = int(nb) * int(ns)
        _, ch_loc, n_ch_pad, _ = _kb_grid_layout(nk_stored, n_ch, n_dev)

        def local(*val_parts):
            vals = jnp.concatenate(val_parts, axis=0)                        # (slots_per_dev, ch_loc, n)
            n = vals.shape[2]
            if not point_sharded:
                return vals
            if int(n_pad) > n:
                vals = jnp.pad(vals, ((0, 0), (0, 0), (0, int(n_pad) - n)))
            all_slots = lax.all_to_all(vals, axes, split_axis=2, concat_axis=0, tiled=True) if n_dev > 1 else vals
            n_loc = all_slots.shape[2]
            if layout == "by_k":
                all_k = jnp.transpose(
                    all_slots.reshape(n_dev, int(nk_stored), ch_loc, n_loc), (1, 0, 2, 3))
                return all_k.reshape(int(nk_stored), n_ch_pad, n_loc)[:, :n_ch, :].reshape(
                    int(nk_stored), int(nb), int(ns), n_loc)
            return all_slots.reshape(int(nk_stored), n_ch_pad, n_loc)[:, :n_ch, :].reshape(
                int(nk_stored), int(nb), int(ns), n_loc)

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(axes),) * int(slots_per_dev),
            out_specs=P(None, None, None, axes) if point_sharded else P(axes), check_vma=False))
    return _PROGRAMS[key]


def _stream_pull_unpack_program(mesh, nk_stored: int, nb: int, ns: int, point_sharded: bool, layout: str):
    """Convert ``(gx_s, x_val)`` into per-device ``(slots_per_dev, ch_loc, n)`` for 1-slot streaming pullback."""
    key = ("stream_pull_unpack", mesh, int(nk_stored), int(nb), int(ns), bool(point_sharded), str(layout))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        n_ch = int(nb) * int(ns)
        _, ch_loc, n_ch_pad, n_slots = _kb_grid_layout(nk_stored, n_ch, n_dev)

        def local(gx, x_val, u):
            n = u.shape[0]
            if not point_sharded:
                return gx, x_val
            n_loc = gx.shape[3]
            g_flat = gx.reshape(int(nk_stored), n_ch, n_loc)
            x_flat = x_val.reshape(int(nk_stored), n_ch, n_loc)
            if n_ch_pad > n_ch:
                g_flat = jnp.pad(g_flat, ((0, 0), (0, n_ch_pad - n_ch), (0, 0)))
                x_flat = jnp.pad(x_flat, ((0, 0), (0, n_ch_pad - n_ch), (0, 0)))
            if layout == "by_k":
                g_sl = jnp.transpose(
                    g_flat.reshape(int(nk_stored), n_dev, ch_loc, n_loc), (1, 0, 2, 3)).reshape(n_slots, ch_loc, n_loc)
                x_sl = jnp.transpose(
                    x_flat.reshape(int(nk_stored), n_dev, ch_loc, n_loc), (1, 0, 2, 3)).reshape(n_slots, ch_loc, n_loc)
            else:
                g_sl = g_flat.reshape(n_slots, ch_loc, n_loc)
                x_sl = x_flat.reshape(n_slots, ch_loc, n_loc)
            g_loc = (lax.all_to_all(g_sl, axes, split_axis=0, concat_axis=2, tiled=True)
                     if n_dev > 1 else g_sl)[..., :n]
            x_loc = (lax.all_to_all(x_sl, axes, split_axis=0, concat_axis=2, tiled=True)
                     if n_dev > 1 else x_sl)[..., :n]
            return g_loc, x_loc

        gx_spec = P(None, None, None, axes) if point_sharded else P(axes)
        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(gx_spec, gx_spec, P()),
            out_specs=(P(axes), P(axes)), check_vma=False))
    return _PROGRAMS[key]


def _stream_pull_reduce_program(mesh):
    """Reduce device-local pullback ``(n_dev, n, 3)`` via exact 2D rank-ordered sum."""
    key = ("stream_pull_reduce", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        _PROGRAMS[key] = jax.jit(shard_map(
            lambda g: _agreed_sum_2d(g[0], mesh), mesh=mesh,
            in_specs=P(axes), out_specs=P(), check_vma=False))
    return _PROGRAMS[key]


def _stream_slot_slice_program(mesh, slots_per_dev: int | None = None):
    """Extract local slot ``si`` from ``(n_slots, ch_loc, n)`` -> ``(n_dev, ch_loc, n)``."""
    del slots_per_dev
    key = ("stream_slot_slice", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        _PROGRAMS[key] = jax.jit(shard_map(
            lambda arr, si: lax.dynamic_slice_in_dim(arr, si, 1, axis=0),
            mesh=mesh, in_specs=(P(axes), P()), out_specs=P(axes), check_vma=False))
    return _PROGRAMS[key]


def _expand_slot0_mesh(mesh):
    """Donate ``(n_dev, N1, N2, N3, ch_loc)`` at ``P(axes)`` -> ``(1, n_dev, N1, N2, N3, ch_loc)`` (1x HBM)."""
    key = ("expand_slot0_mesh", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        sh_out = NamedSharding(mesh, P(None, axes, None, None, None, None))
        _PROGRAMS[key] = jax.jit(lambda x: x[None], out_shardings=sh_out, donate_argnums=(0,))
    return _PROGRAMS[key]


def _expand_slot0_dev(dev=None):
    """Donate per-device ``(1, N1, N2, N3, ch_loc)`` -> ``(1, 1, N1, N2, N3, ch_loc)`` (1x HBM)."""
    key = ("expand_slot0_dev", _dev_cache_key(dev))
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda x: x[None], donate_argnums=(0,))
    return _PROGRAMS[key]


def _grids_kb_streamed_spill(read_psi_G, miller, live, kpts, shape, k_indices, g_bounds, mesh, w: int, sigma: float,
                             card: float | None = None, *, k_pinned: int = 0):
    """Build multi-slot resident + host-spilled ``u_grid`` (``k_pinned`` pinned on GPU + 1 swap slot).

    Slots ``0 .. k_pinned - 1`` remain permanently GPU-resident (zero H2D, zero host RAM); slots
    ``k_pinned .. slots_per_dev - 1`` are stored in ``QHostSpill`` with slot ``k_pinned`` initially resident
    in ``u_grid_cur``.  When ``k_pinned == 0``, behaves identically to 1-slot streaming.
    """
    nb, ns = (int(v) for v in shape)
    nk_stored = len(k_indices)
    n_dev = int(mesh.devices.size)
    axes = tuple(mesh.axis_names)
    n_ch = nb * ns
    n_blk, ch_loc, _, n_slots = _kb_grid_layout(nk_stored, n_ch, n_dev)
    slots_per_dev = n_slots // n_dev
    kp_n = max(0, min(slots_per_dev - 1, int(k_pinned)))
    spill_slots = slots_per_dev - kp_n
    grid = tuple(int(v) for v in _en.oversampled_grid(g_bounds, w=w, sigma=sigma))
    slot_bytes = int(np.prod(grid)) * ch_loc * 16
    card_v = int(card_bytes(mesh, card))
    if slot_bytes > card_v:
        raise ValueError(
            f"GATE refine_face_grids: got 1-slot orbital grid of {slot_bytes / 2.0 ** 30:.1f} GiB per device "
            f"against {card_v / 2.0 ** 30:.1f} GiB on a card; want a slot that fits; fix: orbitals='direct' or lower sigma")

    sh_slot = NamedSharding(mesh, P(None, axes, None, None, None, None))
    sh_kv = NamedSharding(mesh, P(axes, None))
    u_spill = allocate_q_host_spill((spill_slots, n_dev) + grid + (ch_loc,), np.complex128, sh_slot, preallocate=False)
    u_pinned: dict[int, jax.Array] = {}

    def _store_built_slot(si_idx: int, u_s6):
        if si_idx < kp_n:
            u_pinned[si_idx] = u_s6
            return None
        keep_cur = (si_idx == kp_n)
        write_q_host_slice(u_spill, si_idx - kp_n, u_s6, delete=not keep_cur)
        return u_s6 if keep_cur else None

    carrier = getattr(read_psi_G, "sharded_carrier", None)
    if carrier is not None and n_blk == n_dev:
        # Build strictly 1 k_pos (= 1 slot/GPU) at a time via lockstep ShardedCarriedBands.build_kb_grids
        carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
        layout = "by_k"
        slot_kpts_list = []
        u_cur = None
        expand0 = _expand_slot0_mesh(mesh)
        for k_pos in range(nk_stored):
            k_real = int(k_indices[k_pos])
            u_k = carried.build_kb_grids(
                [int(slot_of_k[k_real])], [bool(is_conj_of_k[k_real])],
                [int(k_par_of_k[k_real])], [k_real], miller, live, kpts,
                row_off, row_off + nb, g_bounds, mesh, int(w), float(sigma),
                n_blk=n_blk, ch_loc=ch_loc, n_slots=n_dev, grid=grid,
                grid_build_bytes=_GRID_BUILD_BYTES,
            )
            # Donate u_k in-place (n_dev, ...) -> (1, n_dev, ...) keeping strictly 1x slot_bytes HBM
            u_k6 = expand0(u_k)
            maybe_cur = _store_built_slot(k_pos, u_k6)
            if maybe_cur is not None:
                u_cur = maybe_cur
            slot_kpts_list.append(device_put_process_local(
                np.ascontiguousarray(np.repeat(kpts[k_real][None, :], n_dev, axis=0)), sh_kv))
        return u_spill, slot_kpts_list, slots_per_dev, layout, (kp_n, u_cur), u_pinned, grid

    if carrier is not None:
        # General n_blk != n_dev (gcd(nk_stored, P) > 1) with ShardedCarriedBands:
        # build strictly 1 local slot si at a time via lockstep gather_rows_lockstep (1x slot HBM even during setup!)
        carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
        layout = "contiguous"
        beta = _en.default_beta(w, sigma)
        n_g = int(miller.shape[1])
        per_ch = int(np.prod(grid)) * 16
        raw_ch_step = ch_loc if ch_loc * per_ch <= _GRID_BUILD_BYTES else max(1, int(_GRID_BUILD_BYTES // per_ch))
        ch_step = raw_ch_step
        if ch_step < ch_loc:
            cdiv = max(d for d in range(1, ch_step + 1) if ch_loc % d == 0)
            if cdiv > 1 and cdiv >= max(1, ch_step // 2):
                ch_step = cdiv
        by_slot = NamedSharding(mesh, P(axes))
        dev_s0 = []
        for dev, idx in by_slot.addressable_devices_indices_map((n_slots,) + grid + (ch_loc,)).items():
            s0 = 0 if idx[0].start is None else int(idx[0].start)
            dev_s0.append((dev, s0))
        slot_kpts_h = np.ascontiguousarray(kpts[k_indices][np.repeat(np.arange(nk_stored), n_blk)])
        b_step = max(1, min(nb, int(_HOST_STAGE_BYTES // max(1, ns * n_g * 16))))
        slot_kpts_list = []
        u_cur = None
        for si in range(slots_per_dev):
            local_plan = []
            raw_by_dev: dict = {}
            for dev, s0 in dev_s0:
                k_pos_d, blk_d = divmod(s0 + si, n_blk)
                c0_d = blk_d * ch_loc
                c1_d = min(n_ch, c0_d + ch_loc)
                local_plan.append((dev, k_pos_d, c0_d, c1_d))
                raw_by_dev[dev] = np.zeros((ch_loc, n_g), dtype=np.complex128)

            # Lockstep gather across ALL ranks for every k_pos needed by ANY device at local slot si
            needed_kpos = sorted({(d * slots_per_dev + si) // n_blk for d in range(n_dev)})
            for k_pos in needed_kpos:
                blks_k = [((d * slots_per_dev + si) % n_blk) for d in range(n_dev)
                          if (d * slots_per_dev + si) // n_blk == k_pos]
                b_lo_k = (min(blks_k) * ch_loc) // ns
                b_hi_k = min(nb, -(-min(n_ch, (max(blks_k) + 1) * ch_loc) // ns))
                k_real = int(k_indices[k_pos])
                sl_k = int(slot_of_k[k_real])
                is_c = bool(is_conj_of_k[k_real])
                k_par = int(k_par_of_k[k_real])
                devs_here = [(dev, c0_d, c1_d) for dev, kp_d, c0_d, c1_d in local_plan if kp_d == k_pos and c0_d < c1_d]
                for b0 in range(b_lo_k, b_hi_k, b_step):
                    b1 = min(b_hi_k, b0 + b_step)
                    chunk = carried.gather_rows_lockstep(sl_k, row_off + b0, row_off + b1)
                    if devs_here:
                        if is_c:
                            from .refine_sketch import apply_trs_G
                            chunk = apply_trs_G(
                                chunk, miller[k_par], live[k_par], kpts[k_par],
                                miller[k_real], live[k_real], kpts[k_real],
                            )
                        chunk_ch = np.where(live[k_real][None, None, :], chunk, 0.0).reshape((b1 - b0) * ns, n_g)
                        gc0, gc1 = b0 * ns, b1 * ns
                        for dev, c0_d, c1_d in devs_here:
                            ov0, ov1 = max(c0_d, gc0), min(c1_d, gc1)
                            if ov0 < ov1:
                                raw_by_dev[dev][ov0 - c0_d:ov1 - c0_d] = chunk_ch[ov0 - gc0:ov1 - gc0]
                    del chunk

            shards_si = []
            for dev, k_pos_d, _, _ in local_plan:
                k_real = int(k_indices[k_pos_d])
                g_k = np.where(live[k_real][:, None], miller[k_real], 0).astype(np.int32)
                raw = raw_by_dev.pop(dev)
                upd = _grid_slot_update_program(dev)
                exp_dev = _expand_slot0_dev(dev)
                with jax.default_device(dev):
                    piece = jnp.zeros((1,) + grid + (ch_loc,), dtype=jnp.complex128)
                    for cs0 in range(0, ch_loc, ch_step):
                        cs1 = min(ch_loc, cs0 + ch_step)
                        part = _en.prepare_sparse(np.ascontiguousarray(raw[cs0:cs1]), g_k, g_bounds,
                                                  w=w, sigma=sigma, beta=beta)
                        piece = upd(piece, part, 0, cs0)
                        jax.block_until_ready(piece)
                        part.delete()
                    shards_si.append(exp_dev(piece))
            u_s6 = jax.make_array_from_single_device_arrays((1, n_dev) + grid + (ch_loc,), sh_slot, shards_si)
            del shards_si
            maybe_cur = _store_built_slot(si, u_s6)
            if maybe_cur is not None:
                u_cur = maybe_cur
            kv_si = np.ascontiguousarray([slot_kpts_h[d * slots_per_dev + si] for d in range(n_dev)])
            slot_kpts_list.append(device_put_process_local(kv_si, sh_kv))
        return u_spill, slot_kpts_list, slots_per_dev, layout, (kp_n, u_cur), u_pinned, grid

    # Non-carrier reader: build strictly 1 local slot si at a time (1x slot HBM even during setup!)
    layout = "contiguous"
    beta = _en.default_beta(w, sigma)
    n_g = int(miller.shape[1])
    per_ch = int(np.prod(grid)) * 16
    raw_ch_step = ch_loc if ch_loc * per_ch <= _GRID_BUILD_BYTES else max(1, int(_GRID_BUILD_BYTES // per_ch))
    ch_step = raw_ch_step
    if ch_step < ch_loc:
        cdiv = max(d for d in range(1, ch_step + 1) if ch_loc % d == 0)
        if cdiv > 1 and cdiv >= max(1, ch_step // 2):
            ch_step = cdiv
    read_ch_slice = getattr(read_psi_G, "read_channel_slice", None)
    by_slot = NamedSharding(mesh, P(axes))
    dev_s0 = []
    for dev, idx in by_slot.addressable_devices_indices_map((n_slots,) + grid + (ch_loc,)).items():
        s0 = 0 if idx[0].start is None else int(idx[0].start)
        dev_s0.append((dev, s0))
    slot_kpts_h = np.ascontiguousarray(kpts[k_indices][np.repeat(np.arange(nk_stored), n_blk)])
    slot_kpts_list = []
    k_cache: dict[int, np.ndarray] = {}
    cache_all_k = (nk_stored * n_ch * n_g * 16 <= _HOST_STAGE_BYTES)
    u_cur = None
    for si in range(slots_per_dev):
        shards_si = []
        for dev, s0 in dev_s0:
            slot = s0 + si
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
                        if not cache_all_k:
                            k_cache.clear()
                        arr = np.asarray(read_psi_G(k_real), dtype=np.complex128)
                        k_cache[k_real] = np.where(live[k_real][None, None, :], arr, 0.0).reshape(n_ch, n_g)
                    raw[:c1 - c0] = k_cache[k_real][c0:c1]
            upd = _grid_slot_update_program(dev)
            exp_dev = _expand_slot0_dev(dev)
            with jax.default_device(dev):
                piece = jnp.zeros((1,) + grid + (ch_loc,), dtype=jnp.complex128)
                for cs0 in range(0, ch_loc, ch_step):
                    cs1 = min(ch_loc, cs0 + ch_step)
                    part = _en.prepare_sparse(np.ascontiguousarray(raw[cs0:cs1]), g_k, g_bounds,
                                              w=w, sigma=sigma, beta=beta)
                    piece = upd(piece, part, 0, cs0)
                    jax.block_until_ready(piece)
                    part.delete()
                shards_si.append(exp_dev(piece))
        u_s6 = jax.make_array_from_single_device_arrays((1, n_dev) + grid + (ch_loc,), sh_slot, shards_si)
        del shards_si
        maybe_cur = _store_built_slot(si, u_s6)
        if maybe_cur is not None:
            u_cur = maybe_cur
        kv_si = np.ascontiguousarray([slot_kpts_h[d * slots_per_dev + si] for d in range(n_dev)])
        slot_kpts_list.append(device_put_process_local(kv_si, sh_kv))
    k_cache.clear()
    return u_spill, slot_kpts_list, slots_per_dev, layout, (kp_n, u_cur), u_pinned, grid


def _ensure_u_slot_resident(src: dict, si: int):
    """Return the device array for local ``u_grid`` slot ``si`` (pinned hit or host-spill swap)."""
    si_i = int(si)
    pinned = src.get("u_grid_pinned")
    if isinstance(pinned, dict) and si_i in pinned:
        p_arr = pinned[si_i]
        if p_arr is not None and not p_arr.is_deleted():
            return p_arr
    cur_si, cur_arr = src["u_grid_cur"]
    if cur_si == si_i and cur_arr is not None and not cur_arr.is_deleted():
        return cur_arr
    _safe_delete_arr(cur_arr)
    kp_n = int(src.get("u_grid_k_pinned", 0))
    sp_idx = si_i - kp_n
    new_arr = slice_host_spill(src["u_grid_spill"], sp_idx, sp_idx + 1)
    src["u_grid_cur"] = (si_i, new_arr)
    return new_arr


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
    _release_orbital_source_entry(sources.pop(key, None))
    while len(sources) >= _MAX_SOURCES:
        _release_orbital_source_entry(sources.pop(next(iter(sources))))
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
    k_indices, trs_parent_h, trs_is_conj_h = _extract_trs_k_meta(reader, nk)
    if trs_parent_h is not None and trs_is_conj_h is not None:
        trs_parent_d = device_put_process_local(trs_parent_h, rep)
        trs_conj_d = device_put_process_local(trs_is_conj_h, rep)
    else:
        trs_parent_d = trs_conj_d = None
    nk_stored = len(k_indices)
    nk_pad = -(-nk_stored // n_dev) * n_dev
    kpad = nk_pad - nk_stored
    put_k = lambda a: device_put_process_local(
        np.ascontiguousarray(np.pad(a, ((0, kpad),) + ((0, 0),) * (a.ndim - 1))), by_k)

    g_bounds_src = _g_bounds_from_miller(miller, live)
    g_max_src = int(max(g_bounds_src)) if len(g_bounds_src) else 1
    out = dict(reader=reader, nk=nk, nk_stored=nk_stored, nk_pad=nk_pad, nb=nb, ns=ns,
               k_indices=k_indices, trs_parent=trs_parent_d, trs_is_conj=trs_conj_d,
               trs_parent_h=trs_parent_h, trs_is_conj_h=trs_is_conj_h,
               ng=int(miller.shape[1]), g_max=g_max_src,
               card=(float(card) if card is not None else _CARD.get(mesh)))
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
        card_v = float(card_bytes(mesh, card))
        do_stream, k_pinned = _u_grid_stream_plan(
            nk_stored, nb * ns, g_bounds, n_dev, int(w_k), float(sigma), card_v, mesh)
        if do_stream:
            u_spill, slot_kpts_list, slots_per_dev, layout, cur_slot, u_pinned, u_grid_shape = _grids_kb_streamed_spill(
                reader, miller, live, kpts, (nb, ns), k_indices, g_bounds, mesh, int(w_k), float(sigma), card,
                k_pinned=k_pinned)
            per_dev_b = float(grid_bytes_per_device(nk_stored, nb * ns, g_bounds, n_dev, int(w_k), float(sigma)))
            spill_frac = float(slots_per_dev - k_pinned) / float(max(1, slots_per_dev))
            out.update(
                u_grid_spill=u_spill,
                u_grid_cur=cur_slot,
                u_grid_pinned=u_pinned,
                u_grid_k_pinned=int(k_pinned),
                u_grid_shape=u_grid_shape,
                slot_kpts_list=slot_kpts_list,
                slots_per_dev=slots_per_dev,
                stream_layout=layout,
                u_grid_host_bytes=per_dev_b * spill_frac,
                n_blk=n_blk, ch_loc=ch_loc,
            )
        else:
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
                   *, point_sharded: bool, nufft_weights=None):
    """Evaluate orbitals ``X`` at ``u (N, 3)`` (values only — zero ``dX/du``!).

    Returns ``(x_full, x_stored)``:
    - ``x_full`` has shape ``(nk, nb, ns, N_pad)`` at ``P(None, None, None, axes)`` when ``point_sharded=True``,
      or ``(nk, nb, ns, N)`` replicated when ``point_sharded=False``.
    - ``x_stored`` is the raw pre-TRS array retained for ``pull_bloch_nufft`` (reuses forward values at zero cost).
    """
    nk_s, nb, ns = src["nk_stored"], src["nb"], src["ns"]
    if orbitals == "direct":
        pc = _direct_point_chunk(int(n_log), int(src["ng"]), bytes_per_g=16, card=src.get("card"))
        x_raw = _x_direct_eval_program(mesh, pc, int(n_pad), point_sharded)(
            src["psi"], src["miller"], src["live"], src["kpts"], u)
        if point_sharded:
            x_s = x_raw[:nk_s]
        else:
            x_s = _everywhere(mesh)(x_raw)[:nk_s]
    elif "u_grid_spill" in src:
        w_k, sigma = orbitals
        slots_per_dev = int(src["slots_per_dev"])
        layout = str(src["stream_layout"])
        ev1 = _x_grid_eval_1slot_program(mesh, int(w_k), float(sigma), int(chunk_bytes))
        owned_wt = False
        if nufft_weights is None:
            gshape = src.get("u_grid_shape") or tuple(int(v) for v in src["u_grid_cur"][1].shape[2:5])
            wt_use = _nufft_prepare_weights_program(mesh, gshape, int(w_k), float(sigma), need_grad=False)(u)
            owned_wt = True
        else:
            wt_use = nufft_weights[:6]
        val_parts = []
        try:
            for si in range(slots_per_dev):
                u_slot = _ensure_u_slot_resident(src, si)
                val_parts.append(ev1(u_slot, src["slot_kpts_list"][si], u, *wt_use))
            pack = _stream_eval_pack_program(mesh, nk_s, nb, ns, int(n_pad), slots_per_dev, point_sharded, layout)
            x_raw = pack(*val_parts)
        finally:
            for _vp in val_parts:
                _safe_delete_arr(_vp)
            if owned_wt:
                for _wt in wt_use:
                    _safe_delete_arr(_wt)
        if point_sharded:
            x_s = x_raw
        else:
            x_rep = _everywhere(mesh)(x_raw)
            n_ch = nb * ns
            if layout == "by_k":
                n_dev = int(mesh.devices.size)
                x_s = jnp.transpose(
                    x_rep.reshape(n_dev, nk_s, src["ch_loc"], n_log), (1, 0, 2, 3)
                ).reshape(nk_s, -1, n_log)[:, :n_ch, :].reshape(nk_s, nb, ns, n_log)
            else:
                x_s = x_rep.reshape(nk_s, -1, n_log)[:, :n_ch, :].reshape(nk_s, nb, ns, n_log)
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
                   *, point_sharded: bool, nufft_weights=None) -> np.ndarray:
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
        pc = _direct_point_chunk(int(n_log), int(src["ng"]), bytes_per_g=32, card=src.get("card"))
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
    elif "u_grid_spill" in src:
        w_k, sigma = orbitals
        slots_per_dev = int(src["slots_per_dev"])
        layout = str(src["stream_layout"])
        n_dev = int(mesh.devices.size)
        axes = tuple(mesh.axis_names)
        if not point_sharded:
            n_ch = nb * ns
            n_blk, ch_loc, n_ch_pad, n_slots = _kb_grid_layout(nk_s, n_ch, n_dev)
            key_sh = ("shard_slot_gx", mesh, nk_s, n_ch, n_ch_pad, n_slots, ch_loc, layout)
            if key_sh not in _PROGRAMS:
                def _to_slots(g):
                    gf = g.reshape(nk_s, n_ch, -1)
                    if n_ch_pad > n_ch:
                        gf = jnp.pad(gf, ((0, 0), (0, n_ch_pad - n_ch), (0, 0)))
                    if layout == "by_k":
                        return jnp.transpose(
                            gf.reshape(nk_s, n_dev, ch_loc, -1), (1, 0, 2, 3)).reshape(n_slots, ch_loc, -1)
                    return gf.reshape(n_slots, ch_loc, -1)
                _PROGRAMS[key_sh] = jax.jit(_to_slots, out_shardings=NamedSharding(mesh, P(axes)))
            gx_in = _PROGRAMS[key_sh](gx_s)
            x_in = x_stored
        else:
            gx_in = gx_s
            x_in = x_stored
        g_loc, x_loc = _stream_pull_unpack_program(mesh, nk_s, nb, ns, point_sharded, layout)(gx_in, x_in, u)
        slicer = _stream_slot_slice_program(mesh, slots_per_dev)
        pull1 = _x_grid_pull_1slot_program(mesh, int(w_k), float(sigma), int(chunk_bytes))
        rep = NamedSharding(mesh, P())
        by_dev = NamedSharding(mesh, P(axes))
        z_key = ("stream_grad_zeros", mesh, int(n_log))
        if z_key not in _PROGRAMS:
            _PROGRAMS[z_key] = jax.jit(
                lambda: jnp.zeros((n_dev, int(n_log), 3), dtype=jnp.float64), out_shardings=by_dev)
        grad_acc = _PROGRAMS[z_key]()
        owned_wt = False
        if nufft_weights is None or len(nufft_weights) < 9:
            gshape = src.get("u_grid_shape") or tuple(int(v) for v in src["u_grid_cur"][1].shape[2:5])
            wt_use = _nufft_prepare_weights_program(mesh, gshape, int(w_k), float(sigma), need_grad=True)(u)
            owned_wt = True
        else:
            wt_use = nufft_weights
        try:
            # Visit in REVERSE order so the last slot left resident by forward eval is reused with 0 H2D,
            # and slot k_pinned stays resident for the next evaluation's forward pass!
            for si in range(slots_per_dev - 1, -1, -1):
                u_slot = _ensure_u_slot_resident(src, si)
                si_d = device_put_process_local_cached(np.int32(si), rep)
                g_si = slicer(g_loc, si_d)
                x_si = slicer(x_loc, si_d)
                try:
                    grad_acc = pull1(grad_acc, u_slot, src["slot_kpts_list"][si], u, g_si, x_si, *wt_use)
                finally:
                    g_si.delete()
                    x_si.delete()
            grad_d = _stream_pull_reduce_program(mesh)(grad_acc)
        finally:
            _safe_delete_arr(grad_acc)
            if owned_wt:
                for _wt in wt_use:
                    _safe_delete_arr(_wt)
            if g_loc is not gx_in:
                _safe_delete_arr(g_loc)
            if x_loc is not x_in:
                _safe_delete_arr(x_loc)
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


def _resolve_exact_orbitals(orbitals, n_g: int, *, point_sharded: bool):
    """Select streamed ``(w, sigma)`` ES-NUFFT or ``"direct"`` PW sum for :func:`_exact_values`."""
    if FACE_EXACT_ORBITALS != "auto":
        if FACE_EXACT_ORBITALS == "direct":
            return "direct"
        return (int(FACE_EXACT_ORBITALS[0]), float(FACE_EXACT_ORBITALS[1]))
    if orbitals != "direct" and (point_sharded or int(n_g) >= _EXACT_NUFFT_MIN_PW):
        return (int(orbitals[0]), float(orbitals[1]))
    if orbitals == "direct" and int(n_g) >= _EXACT_NUFFT_MIN_PW:
        return _EXACT_DEFAULT_NUFFT
    return "direct"


def _exact_nufft_band_step(nk_stored: int, nb_max: int, ns: int, g_bounds, n_dev: int,
                           w: int, sigma: float, card_v: float) -> int:
    """Largest clean band tile ``<= min(nb_max, 64)`` whose transient ``u_grid`` stays ``<= 3 GiB`` / ``0.25*card``."""
    cap = min(float(_EXACT_GRID_TILE_BYTES), 0.25 * float(card_v))
    upper = max(1, min(int(nb_max), 64))
    n_blk = max(1, int(n_dev) // math.gcd(max(1, int(nk_stored)), max(1, int(n_dev))))
    best = 0
    for cand in range(upper, 0, -1):
        if grid_bytes_per_device(nk_stored, cand * int(ns), g_bounds, n_dev, w, sigma) <= cap:
            best = cand
            break
    if best <= 0:
        return 0
    # Align down to a clean multiple of n_blk // gcd(n_blk, ns) when it preserves >= 50% of best
    step_align = max(1, n_blk // math.gcd(n_blk, max(1, int(ns))))
    aligned = (best // step_align) * step_align
    if aligned >= max(1, best // 2):
        return int(aligned)
    return int(best)


def _exact_values(exact: RefineProblem, u, n_log: int, mesh, *, band_slice: tuple[int, int] | None = None,
                  point_sharded: bool = False, n_pad: int | None = None,
                  orbitals="direct", chunk_bytes: int = 24 << 20, card: float | None = None):
    """Evaluate exact bands (or a band slice ``[b0, b1)``) at ``u`` via streamed ``(k, blk)``-sharded ES-NUFFT + TRS.

    Automatically uses transient ``(k, blk)``-sharded ``FACE_NUFFT`` (deleted immediately per tile; 100% GPU
    utilization and TRS ``k``-reduction) on the whole-mesh route or large plane-wave spheres (``n_g >= 512``),
    falling back cleanly to bounded direct PW sums on small tests or when explicitly requested.
    """
    reader = exact.read_psi_G
    n_dev = int(mesh.devices.size)
    axes = tuple(mesh.axis_names)
    by_k = NamedSharding(mesh, P(axes))
    rep = NamedSharding(mesh, P())
    live = np.asarray(exact.live, dtype=bool)
    miller = np.where(live[..., None], np.asarray(exact.miller, dtype=np.int32), np.int32(0))
    kpts = np.asarray(exact.kpts, dtype=np.float64)
    nk, n_g = live.shape
    psi_shape = getattr(reader, "psi_shape", None)
    cached_k0 = None
    if psi_shape is not None:
        nb_all, ns = int(psi_shape[0]), int(psi_shape[1])
    else:
        cached_k0 = np.asarray(reader(0), dtype=np.complex128)
        nb_all, ns = int(cached_k0.shape[0]), int(cached_k0.shape[1])
    b0, b1 = (0, nb_all) if band_slice is None else (int(band_slice[0]), int(band_slice[1]))
    nb = b1 - b0

    if band_slice is None:
        l0_e, l1_e = (int(v) for v in exact.left)
        o0_e, o1_e = _occupied_window(exact)
        if l0_e == 0 and o0_e == l1_e and o1_e == nb_all:
            dedup_plan = _exact_dedup_plan(exact, l0_e, l1_e, o0_e, o1_e)
            if dedup_plan is not None and dedup_plan["n_unique"] < nb_all:
                exact_u = _unique_exact_problem(exact, dedup_plan)
                x_u = _exact_values(
                    exact_u, u, n_log, mesh, band_slice=(0, dedup_plan["n_unique"]),
                    point_sharded=point_sharded, n_pad=n_pad, orbitals=orbitals,
                    chunk_bytes=int(chunk_bytes), card=card,
                )
                idx_all = np.concatenate([dedup_plan["judged_in_unique"], dedup_plan["occ_in_unique"]])
                try:
                    return _take_band_axis(x_u, idx_all, mesh, point_sharded=point_sharded)
                finally:
                    _safe_delete_arr(x_u)

    k_indices, trs_parent_h, trs_is_conj_h = _extract_trs_k_meta(reader, nk)
    nk_stored = len(k_indices)
    npad = int(n_pad if n_pad is not None else (_padded_extent(n_log, mesh, for_mesh=True) if point_sharded else n_log))

    def _expand_trs_if_needed(x_s):
        if trs_parent_h is None or trs_is_conj_h is None:
            return x_s
        key = ("trs_expand", mesh, bool(point_sharded))
        if key not in _PROGRAMS:
            sp = P(None, None, None, axes) if point_sharded else P()
            _PROGRAMS[key] = jax.jit(shard_map(
                _trs_expand_x, mesh=mesh, in_specs=(sp, P(), P()), out_specs=sp, check_vma=False))
        tp_d = device_put_process_local(trs_parent_h, rep)
        tc_d = device_put_process_local(trs_is_conj_h, rep)
        try:
            x_full = _PROGRAMS[key](x_s, tp_d, tc_d)
        finally:
            tp_d.delete()
            tc_d.delete()
            _safe_delete_arr(x_s)
        return x_full

    ex_orb = _resolve_exact_orbitals(orbitals, n_g, point_sharded=point_sharded)
    if ex_orb != "direct":
        w_k, sigma = int(ex_orb[0]), float(ex_orb[1])
        g_bounds = _g_bounds_from_miller(miller, live)
        card_v = float(card_bytes(mesh, card))
        one_band_bytes = grid_bytes_per_device(nk_stored, ns, g_bounds, n_dev, w_k, sigma)
        if one_band_bytes <= 0.5 * card_v:
            b_step = _exact_nufft_band_step(nk_stored, nb, ns, g_bounds, n_dev, w_k, sigma, card_v)
            if b_step < 1:
                b_step = 1
            eff_chunk = min(int(chunk_bytes), _en._MAX_CHUNK_BYTES)
            tile_outs = []
            try:
                for tb0 in range(b0, b1, b_step):
                    tb1 = min(b1, tb0 + b_step)
                    t_nb = tb1 - tb0
                    n_blk, _, _, _ = _kb_grid_layout(nk_stored, t_nb * ns, n_dev)
                    slot_kpts_h = np.ascontiguousarray(kpts[k_indices][np.repeat(np.arange(nk_stored), n_blk)])
                    u_grid = slot_kpts_d = None
                    try:
                        u_grid = _grids_kb_sharded(
                            reader, miller, live, kpts, (nb_all, ns), k_indices, g_bounds, mesh,
                            w_k, sigma, card, band_slice=(tb0, tb1),
                        )
                        slot_kpts_d = device_put_process_local(slot_kpts_h, by_k)
                        x_raw = _x_grid_eval_program(
                            mesh, w_k, sigma, eff_chunk, nk_stored, t_nb, ns, npad, point_sharded
                        )(u_grid, slot_kpts_d, u)
                        if point_sharded:
                            x_s = x_raw
                        else:
                            x_rep = _everywhere(mesh)(x_raw)
                            _safe_delete_arr(x_raw)
                            x_s = x_rep.reshape(nk_stored, -1, int(n_log))[:, :t_nb * ns, :].reshape(
                                nk_stored, t_nb, ns, int(n_log))
                            if x_s is not x_rep:
                                _safe_delete_arr(x_rep)
                        tile_outs.append(_expand_trs_if_needed(x_s))
                    finally:
                        _safe_delete_arr(u_grid)
                        _safe_delete_arr(slot_kpts_d)
            except Exception:
                for _t in tile_outs:
                    _safe_delete_arr(_t)
                raise
            if len(tile_outs) == 1:
                return tile_outs[0]
            out = jnp.concatenate(tile_outs, axis=1)
            for _t in tile_outs:
                _safe_delete_arr(_t)
            return out

    # Direct plane-wave sum fallback (also TRS-reduced when metadata is present)
    nk_pad = -(-nk_stored // n_dev) * n_dev
    kpad = nk_pad - nk_stored
    kpts_s = kpts[k_indices]
    miller_s = miller[k_indices]
    live_s = live[k_indices]
    put_k = lambda a: device_put_process_local(
        np.ascontiguousarray(np.pad(a, ((0, kpad),) + ((0, 0),) * (a.ndim - 1))), by_k)
    carrier = getattr(reader, "sharded_carrier", None)
    if carrier is not None:
        carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
        psi_d = carried.to_k_sharded_device(
            [int(slot_of_k[int(k)]) for k in k_indices],
            [bool(is_conj_of_k[int(k)]) for k in k_indices],
            [int(k_par_of_k[int(k)]) for k in k_indices],
            [int(k) for k in k_indices],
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
                for pos in range(k0, k1):
                    if pos < nk_stored:
                        k_real = int(k_indices[pos])
                        if read_row_slice is not None:
                            arr_k = np.ascontiguousarray(read_row_slice(k_real, b0, b1), dtype=np.complex128)
                        elif k_real == 0 and cached_k0 is not None:
                            arr_k = np.ascontiguousarray(cached_k0[b0:b1])
                            cached_k0 = None
                        else:
                            arr_k = np.ascontiguousarray(np.asarray(reader(k_real), dtype=np.complex128)[b0:b1])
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
    held = [psi_d, put_k(miller_s), put_k(live_s), put_k(kpts_s)]
    # Values-only exact evaluation needs 16 B/G (only ph, not dph) on both routes.
    point_chunk = _direct_point_chunk(int(n_log), int(n_g), bytes_per_g=16, card=card)
    try:
        if point_sharded:
            x_s = _x_direct_eval_program(mesh, point_chunk, npad, True)(*held, u)[:nk_stored]
        else:
            x_k = _x_direct_eval_program(mesh, point_chunk, 0, False)(*held, u)
            x_s = _everywhere(mesh)(x_k)[:nk_stored]
            _safe_delete_arr(x_k)
    finally:
        for _h in held:
            _safe_delete_arr(_h)
    return _expand_trs_if_needed(x_s)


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
    """Balanced subtile count ``n_sub`` so ``ceil(local_dim / n_sub)^2 * ns^2 * 16 <= _SUBTILE_BYTES``."""
    ld = max(1, int(local_dim))
    target = max(1, int(math.isqrt(max(1, _SUBTILE_BYTES // max(1, 16 * int(ns) * int(ns))))))
    if ld <= target:
        return 1
    return -(-ld // target)


def _gram_program(mesh, left, right, n_log: int, ridge_rel: float | None = None, stream: bool = False):
    """``G + lam (n_q, N_pad, N_pad)`` at ``P(None, 'x', 'y')`` from replicated ``X`` (owners route / tests).

    ``ridge_rel`` is traced as a ``jnp.float64`` scalar operand (never in the cache key).  Passing a float
    binds it via :class:`_BoundScalarJit` onto the exact same cached executable for legacy callers.
    """
    key = ("gram", mesh, tuple(left), tuple(right), int(n_log), bool(stream))
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right

        def local(x, kq, idx_x, idx_y, ridge_rel_d):
            lam = (ridge_rel_d / float(n_log)) * _trace_g(x, kq, left, right)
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
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(), P(), P("x"), P("y"), P()),
                                           out_specs=P(None, "x", "y"), check_vma=False))
    fn = _PROGRAMS[key]
    if ridge_rel is None:
        return fn
    return _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=4)


def _gram_subtiled_program(mesh, left, right, n_log: int, n_pad: int, ns: int, ridge_rel: float | None = None,
                           *, transposed: bool = False, real_sym: bool = False):
    """Subtiled 1-q pair Gram ``G_q + lam_q I (1, N_pad, N_pad)`` from point-sharded ``x_loc``.

    Peak HBM is strictly ``1 x tile + O(128 MiB subtiles)`` regardless of ``n_s``.  When ``transposed=True``,
    writes directly in ``P(None, 'y', 'x')`` col-major layout so ``cholesky_factor(..., transposed=True)``
    factors in place with zero transpose copy.  When ``real_sym=True`` (certified real-symmetric TRIM ``q``),
    accumulates directly in ``float64`` (``2x`` less HBM, ``4x`` fewer ``dpotrf`` FLOPs).
    ``ridge_rel`` is traced as a ``jnp.float64`` scalar operand (never in the cache key).
    """
    key = ("gram_subtiled", mesh, tuple(left), tuple(right), int(n_log), int(n_pad), int(ns),
           bool(transposed), bool(real_sym))
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        n_dev = px * py
        axes = tuple(mesh.axis_names)
        li, lj = int(n_pad) // px, int(n_pad) // py
        nsi = _subtile_count(li, ns)
        nsj = _subtile_count(lj, ns)
        si, sj = -(-li // nsi), -(-lj // nsj)
        li_pad, lj_pad = nsi * si, nsj * sj
        pad_i, pad_j = li_pad - li, lj_pad - lj

        def local(x_loc, kq_q, ridge_rel_d):
            # x_loc: (nk, nb, ns, n_loc) with padded rows [n_log:n_pad] already zeroed
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            lam_q = (ridge_rel_d / float(n_log)) * _trace_g_sharded(x_loc, kq_q, left, right, axes, n_dev)
            idx_x = rx * li + jnp.arange(li, dtype=jnp.int32)
            idx_y = ry * lj + jnp.arange(lj, dtype=jnp.int32)
            vi = idx_x < int(n_log)
            eye = idx_x[:, None] == idx_y[None, :]
            out_dt = jnp.float64 if real_sym else x_loc.dtype
            g0 = jnp.where(eye, jnp.where(vi, lam_q, 1.0)[:, None], 0.0).astype(out_dt)
            if transposed:
                g0 = g0.T
                if pad_i or pad_j:
                    g0 = jnp.pad(g0, ((0, pad_j), (0, pad_i)))
            elif pad_i or pad_j:
                g0 = jnp.pad(g0, ((0, pad_i), (0, pad_j)))

            def gather_row_col(x_k_loc):
                # x_k_loc: (b_w, ns, n_loc) -> row panel (b_w, ns, li_pad), col panel (b_w, ns, lj_pad)
                x_row = lax.all_gather(x_k_loc, "y", axis=2, tiled=True) if py > 1 else x_k_loc
                if px == py:
                    x_col = to_transpose_partner(x_row, px)
                else:
                    x_all = lax.all_gather(x_row, "x", axis=2, tiled=True) if px > 1 else x_row
                    x_col = lax.dynamic_slice_in_dim(x_all, ry * lj, lj, axis=2)
                if pad_i:
                    x_row = jnp.pad(x_row, ((0, 0), (0, 0), (0, pad_i)))
                if pad_j:
                    x_col = jnp.pad(x_col, ((0, 0), (0, 0), (0, pad_j)))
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
                        if int(ns) == 1:
                            al = jnp.conj(xli[:, 0, :]).T @ xlj[:, 0, :]
                            ar = jnp.conj(xri[:, 0, :]).T @ xrj[:, 0, :]
                            delta = al * jnp.conj(ar)
                        else:
                            al = jnp.einsum("msi,mtj->sitj", jnp.conj(xli), xlj)
                            ar = jnp.einsum("nsi,ntj->sitj", jnp.conj(xri), xrj)
                            delta = jnp.einsum("sitj,sitj->ij", al, jnp.conj(ar))
                        if real_sym:
                            delta = jnp.real(delta)
                        if transposed:
                            cur = lax.dynamic_slice(g_in, (c_off, r_off), (sj, si))
                            return lax.dynamic_update_slice(g_in, cur + delta.T, (c_off, r_off))
                        cur = lax.dynamic_slice(g_in, (r_off, c_off), (si, sj))
                        return lax.dynamic_update_slice(g_in, cur + delta, (r_off, c_off))

                    return lax.fori_loop(0, nsj, do_bj, g_cur)

                return lax.fori_loop(0, nsi, do_bi, g_acc), None

            nk = x_loc.shape[0]
            g_out, _ = lax.scan(one_k, g0, (jnp.arange(nk, dtype=jnp.int32), kq_q))
            if pad_i or pad_j:
                g_out = g_out[:lj, :li] if transposed else g_out[:li, :lj]
            return g_out[None], lam_q

        out_sp = (P(None, "y", "x") if transposed else P(None, "x", "y"), P())
        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(None, None, None, axes), P(), P()),
            out_specs=out_sp, check_vma=False))
    fn = _PROGRAMS[key]
    if ridge_rel is None:
        return fn
    return _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=2)


# ── Exact TRIM-q real-symmetry certification & subtile-outer single-pass all-q TRS Gram (QHostSpill) ────────────────
_GRAM_PANEL_CAP_BYTES = 2 << 30  # floor for hoisting x_row_trs/x_col_trs (scales with live card/room)


def _gram_panel_cap_bytes(card: float, room: float | None = None) -> float:
    """Dynamic panel-hoisting cap for all-q TRS Gram: ``max(2 GiB, min(0.15 * card, 0.25 * room))``."""
    from lxkit import memory
    from runtime.tiles import static_cap_bytes
    floor_b = int(_GRAM_PANEL_CAP_BYTES)
    cap = static_cap_bytes(0.15, floor=floor_b, ceil=1 << 50, budget_bytes=card, snap=False)
    if room is not None and float(room) > 0.0:
        cap = min(cap, memory.room_cap_bytes(0.25, floor=floor_b, ceil=1 << 50, room_bytes=room, snap=False))
    return float(cap)


def _trim_q_mask(kq_h: np.ndarray, kpts_h: np.ndarray) -> np.ndarray:
    """Boolean mask ``(n_q,)`` marking TRIM momenta ``2 q in Z^3`` (always includes ``q = Gamma``)."""
    kq_arr = np.asarray(kq_h, dtype=np.int64)
    kp = np.asarray(kpts_h, dtype=np.float64)
    n_q, nk = kq_arr.shape
    arange_k = np.arange(nk, dtype=np.int64)
    out = np.zeros(n_q, dtype=bool)
    for q in range(n_q):
        row = kq_arr[q]
        if not np.array_equal(row[row], arange_k):
            continue
        dq2 = 2.0 * (kp[row] - kp)
        if np.all(np.abs(dq2 - np.rint(dq2)) < 1e-9):
            out[q] = True
    return out


def _k_minus_map(kpts_h: np.ndarray) -> np.ndarray | None:
    """Involution ``k_minus[k]`` with ``kpts[k] + kpts[k_minus[k]] in Z^3``, or ``None`` if not TRS-closed."""
    kp = np.asarray(kpts_h, dtype=np.float64)
    nk = len(kp)
    km = np.full(nk, -1, dtype=np.int32)
    for k in range(nk):
        s = kp + kp[k][None, :]
        dist = np.max(np.abs(s - np.rint(s)), axis=1)
        j = int(np.argmin(dist))
        if dist[j] < 1e-9:
            km[k] = j
        else:
            return None
    if not np.array_equal(km[km], np.arange(nk, dtype=np.int32)):
        return None
    return km


def _trs_projector_check_program(mesh, left, right, ns: int):
    """Cancellation-free ``O(W * ns * N_loc)`` certification that ``P_a == eps conj(P_b) eps^T`` on ``x_loc``."""
    key = ("trs_proj_check", mesh, tuple(left), tuple(right), int(ns))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        py = int(mesh.shape["y"])
        (l0, l1), (r0, r1) = left, right
        ns_i = int(ns)

        def _sum_all(a):
            return ordered_psum(a, axes) if n_dev > 1 else a

        def _window_err(x_w, ka_arr, kb_arr, v):
            def one_pair(args):
                ka, kb = args
                xa = x_w[ka]                                                 # (W, ns, n_loc)
                xb = x_w[kb]
                if ns_i == 1:
                    xbt = jnp.conj(xb)
                else:
                    xbt = jnp.stack([-jnp.conj(xb[:, 1, :]), jnp.conj(xb[:, 0, :])], axis=1)
                ca = _sum_all(jnp.einsum("wsi,sir->wr", xa, v))
                cb = _sum_all(jnp.einsum("wsi,sir->wr", xbt, v))
                ua = jnp.einsum("wsi,wr->sir", jnp.conj(xa), ca)
                ub = jnp.einsum("wsi,wr->sir", jnp.conj(xbt), cb)
                d2 = _sum_all(jnp.real(jnp.sum(jnp.abs(ua - ub) ** 2)))
                n2 = _sum_all(jnp.real(jnp.sum(jnp.abs(ua) ** 2) + jnp.sum(jnp.abs(ub) ** 2)))
                return jnp.sqrt(d2 / jnp.maximum(0.5 * n2, 1e-30))

            errs = lax.map(one_pair, (ka_arr, kb_arr))
            return jnp.max(errs)

        def local(x_loc, ka_arr, kb_arr):
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            n_loc = x_loc.shape[3]
            idx = ((rx * py + ry) * n_loc + jnp.arange(n_loc, dtype=jnp.int32)).astype(jnp.float64)
            s_idx = jnp.arange(ns_i, dtype=jnp.float64)[:, None, None]
            r_idx = jnp.arange(4, dtype=jnp.float64)[None, None, :]
            p_idx = idx[None, :, None]
            theta = (1.0 + 0.6180339887498949 * r_idx + 0.4142135623730951 * s_idx) * (p_idx + 1.0)
            phi = (0.7320508075688772 * (r_idx + 1.0) + 0.3027756377319946 * s_idx) * (p_idx + 0.5)
            v = (jnp.cos(theta) + 1j * jnp.sin(phi)).astype(x_loc.dtype)
            err_l = _window_err(x_loc[:, l0:l1], ka_arr, kb_arr, v)
            if (l0, l1) == (r0, r1):
                err = err_l
            else:
                err = jnp.maximum(err_l, _window_err(x_loc[:, r0:r1], ka_arr, kb_arr, v))
            return _agreed_sum_small(err, axes, n_dev) / float(n_dev) if n_dev > 1 else err

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(None, None, None, axes), P(), P()),
            out_specs=P(), check_vma=False))
    return _PROGRAMS[key]


def _x_trs_projector_closed(x_loc, kpts_h: np.ndarray, left, right, mesh,
                            *, trs_parent_h=None, trs_is_conj_h=None) -> bool:
    """Cancellation-free ``O(W * ns * N_loc)`` certification that ``G_q`` is strictly real symmetric on TRIM ``q``."""
    ns = int(x_loc.shape[2])
    if ns not in (1, 2):
        return False
    km = _k_minus_map(kpts_h)
    if km is None:
        return False
    nk = len(km)
    # Collect pairs (k, -k) that must be verified on x_loc:
    # - Always verify every TRIM k (k == -k) because odd sketches or complex DFT gauges break TRIM pairing!
    # - Verify non-TRIM (k, -k) pairs unless already exact by _trs_expand_x construction.
    pairs_a, pairs_b = [], []
    for k in range(nk):
        k_m = int(km[k])
        if k == k_m:
            pairs_a.append(k)
            pairs_b.append(k)
        elif k < k_m:
            exact_by_expand = (
                trs_parent_h is not None and trs_is_conj_h is not None
                and int(trs_parent_h[k]) == int(trs_parent_h[k_m])
                and bool(trs_is_conj_h[k]) != bool(trs_is_conj_h[k_m])
            )
            if not exact_by_expand:
                pairs_a.append(k)
                pairs_b.append(k_m)
    if not pairs_a:
        return True
    rep = NamedSharding(mesh, P())
    ka_d = device_put_process_local_cached(np.asarray(pairs_a, dtype=np.int32), rep)
    kb_d = device_put_process_local_cached(np.asarray(pairs_b, dtype=np.int32), rep)
    err_d = _trs_projector_check_program(mesh, left, right, ns)(x_loc, ka_d, kb_d)
    err_val = float(err_d.addressable_data(0))
    err_d.delete()
    return bool(np.isfinite(err_val) and err_val <= 1e-12)


def _trs_gram_schedule(nk: int, k_indices: list[int], trs_parent_h, trs_is_conj_h):
    """Build exact ``(k_indices, trs_parent, trs_is_conj, k_fwd, k_bwd, has_bwd)`` for TRS single-pass Gram."""
    if trs_parent_h is not None and trs_is_conj_h is not None and len(k_indices) < int(nk):
        nk_trs = len(k_indices)
        tp = np.asarray(trs_parent_h, dtype=np.int32)
        tc = np.asarray(trs_is_conj_h, dtype=bool)
        k_fwd = np.full(nk_trs, -1, dtype=np.int32)
        k_bwd = np.full(nk_trs, -1, dtype=np.int32)
        has_bwd = np.zeros(nk_trs, dtype=bool)
        ok = True
        for k in range(int(nk)):
            p = int(tp[k])
            if p < 0 or p >= nk_trs:
                ok = False
                break
            if not tc[k]:
                if k_fwd[p] >= 0:
                    ok = False
                    break
                k_fwd[p] = k
            else:
                if k_bwd[p] >= 0:
                    ok = False
                    break
                k_bwd[p] = k
                has_bwd[p] = True
        if ok and bool(np.all(k_fwd >= 0)):
            k_bwd = np.where(has_bwd, k_bwd, k_fwd)
            return list(k_indices), tp, tc, k_fwd, k_bwd, has_bwd
    ar = np.arange(int(nk), dtype=np.int32)
    return list(range(int(nk))), ar, np.zeros(int(nk), dtype=bool), ar, ar, np.zeros(int(nk), dtype=bool)


def _quantize_allq_scratch_cap(room_bytes: float | int | None) -> int:
    """Quantize ``0.10 * room_bytes`` down to ``{512 MiB, 1 GiB, 2 GiB, 4 GiB}`` (zero drift recompiles)."""
    from lxkit import memory
    return memory.room_cap_bytes(
        0.10, floor=512 << 20, ceil=4 << 30,
        room_bytes=0 if room_bytes is None else room_bytes,
    )


def _bucket_q_group_size(n_q_grp: int, max_q_bucket: int | None = None) -> int:
    """Power-of-two bucket size ``1 << (n_q_grp - 1).bit_length()`` (capped at ``max_q_bucket`` if ``>= n_q_grp``)."""
    nq_i = max(1, int(n_q_grp))
    bucket = 1 << (nq_i - 1).bit_length()
    if max_q_bucket is not None and int(max_q_bucket) >= nq_i:
        bucket = min(bucket, int(max_q_bucket))
    return bucket


def _subtile_count_allq(
    local_dim: int, ns: int, nk_trs: int, n_q_grp: int,
    *, room_bytes: float | int | None = None,
) -> int:
    """Balanced subtile count ``n_sub`` keeping per-q subtile ``<= 128 MiB`` and all-q scratch bounded.

    When ``room_bytes`` is supplied and positive, quantizes ``0.10 * room_bytes`` to
    ``{512 MiB, 1 GiB, 2 GiB, 4 GiB}`` so dense k-grids (e.g. ``Fe 20^3``) avoid ``44x44``
    GEMM starvation without mid-refinement XLA recompiles; defaults to ``512 MiB``.
    """
    ld = max(1, int(local_dim))
    per_q_target = max(1, int(math.isqrt(max(1, _SUBTILE_BYTES // max(1, 16 * int(ns) * int(ns))))))
    scratch_cap = _quantize_allq_scratch_cap(room_bytes)
    scratch_mult = max(1, (int(nk_trs) + 1) * int(ns) * int(ns) + int(n_q_grp))
    scratch_target = max(1, int(math.isqrt(max(1, scratch_cap // max(1, 16 * scratch_mult)))))
    target = min(per_q_target, scratch_target)
    if ld <= target:
        return 1
    return -(-ld // target)


def _subtile_plan_allq(
    local_dim: int, ns: int, nk_trs: int, n_q_grp: int,
    *, room_bytes: float | int | None = None,
) -> tuple[int, int]:
    """Return ``(n_sub, k_blk)`` keeping BLAS-3 subtile edge ``>= 128`` on dense-k metals.

    When unblocked ``ar_trs`` scratch would starve ``scratch_target < 128`` (e.g. dense-k
    metals with ``nk_trs = 32k, ns = 2``), blocks ``ar_trs`` across ``k_blk < nk_trs`` so
    the scratch stays strictly within ``scratch_cap`` while keeping subtile width ``>= 128``.
    """
    ld = max(1, int(local_dim))
    ns_i = max(1, int(ns))
    nk_i = max(1, int(nk_trs))
    nq_i = max(1, int(n_q_grp))
    per_q_target = max(1, int(math.isqrt(max(1, _SUBTILE_BYTES // max(1, 16 * ns_i * ns_i)))))
    scratch_cap = _quantize_allq_scratch_cap(room_bytes)
    scratch_mult = max(1, (nk_i + 1) * ns_i * ns_i + nq_i)
    scratch_target = max(1, int(math.isqrt(max(1, scratch_cap // max(1, 16 * scratch_mult)))))
    if scratch_target >= 128 or ld <= scratch_target or nk_i <= 1:
        return _subtile_count_allq(ld, ns_i, nk_i, nq_i, room_bytes=room_bytes), nk_i
    # Target edge in [128, 256] (256 guarantees ceil(ld / ceil(ld / target)) >= 128 for all ld >= 128)
    # bounded by half of scratch_cap for g_acc so ar_blk gets a healthy k_blk width.
    q_edge = int(math.isqrt(max(1, (scratch_cap // 2) // max(1, 16 * nq_i))))
    desired_edge = min(ld, per_q_target, max(128, min(256, q_edge)))
    per_k_bytes = max(1, 16 * ns_i * ns_i * desired_edge * desired_edge)
    g_acc_bytes = 16 * nq_i * desired_edge * desired_edge
    rem_bytes = scratch_cap - g_acc_bytes - per_k_bytes
    k_raw = max(1, min(nk_i, int(rem_bytes // per_k_bytes))) if rem_bytes >= per_k_bytes else 1
    n_kb = -(-nk_i // k_raw)
    k_blk = -(-nk_i // n_kb)
    n_sub = _subtile_count_allq(ld, ns_i, k_blk, nq_i, room_bytes=room_bytes)
    return n_sub, k_blk


def _gram_gather_panels_program(mesh, n_pad: int, nk_trs: int | None = None):
    """Gather ``x_loc[k_indices]`` ONCE into row ``P(None,None,None,'x')`` and col ``P(None,None,None,'y')`` panels."""
    del nk_trs
    key = ("gram_gather_panels", mesh, int(n_pad))
    if key not in _PROGRAMS:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        lj = int(n_pad) // py
        axes = tuple(mesh.axis_names)

        def local(x_loc, k_idx):
            ry = lax.axis_index("y")
            x_sub = x_loc[k_idx]                                             # (nk_trs, nb, ns, n_loc)
            x_row = lax.all_gather(x_sub, "y", axis=3, tiled=True) if py > 1 else x_sub
            if px == py:
                x_col = to_transpose_partner(x_row, px)
            else:
                x_all = lax.all_gather(x_row, "x", axis=3, tiled=True) if px > 1 else x_row
                x_col = lax.dynamic_slice_in_dim(x_all, ry * lj, lj, axis=3)
            return x_row, x_col

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(None, None, None, axes), P()),
            out_specs=(P(None, None, None, "x"), P(None, None, None, "y")), check_vma=False))
    return _PROGRAMS[key]


def _apply_trs_pair_mat(p_mat, is_c, ns: int):
    """Pointwise TRS image ``P_{-k}`` from ``P_k``: ``conj(P)`` for ``ns=1``, ``eps conj(P) eps^T`` for ``ns=2``."""
    pc = jnp.conj(p_mat)
    if int(ns) == 1:
        return jnp.where(is_c, pc, p_mat)
    # p_mat: (2, si, 2, sj) -> eps @ conj(p_mat) @ eps^T
    p_t = jnp.stack((
        jnp.stack((pc[1, :, 1, :], -pc[1, :, 0, :]), axis=1),
        jnp.stack((-pc[0, :, 1, :], pc[0, :, 0, :]), axis=1),
    ), axis=0)
    return jnp.where(is_c, p_t, p_mat)


def _gram_subtile_allq_program(mesh, left, right, n_log: int, n_pad: int, ns: int,
                               nk_trs: int | None, n_q_grp: int | None, si: int, sj: int, *, transposed: bool,
                               k_blk: int | None = None):
    """Single-pass subtile ``(bi, bj)`` across ALL ``n_q_grp`` momenta, computing ``P^L, P^R`` per TRS ``k``."""
    del nk_trs, n_q_grp
    k_blk_i = None if k_blk is None else max(1, int(k_blk))
    key = ("gram_subtile_allq", mesh, tuple(left), tuple(right), int(n_log), int(n_pad), int(ns),
           int(si), int(sj), bool(transposed), k_blk_i)
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        li, lj = int(n_pad) // px, int(n_pad) // py
        same_lr = (left == right)
        ns_i = int(ns)
        si_i, sj_i = int(si), int(sj)

        def _pair_gemm(xi, xj):
            if ns_i == 1:
                return jnp.conj(xi[:, 0, :]).T @ xj[:, 0, :]
            return jnp.einsum("msi,mtj->sitj", jnp.conj(xi), xj)

        def local(x_row_trs, x_col_trs, trs_parent, trs_is_conj, k_fwd, k_bwd, has_bwd, kq_grp, lam_grp, bi, bj):
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            r_off = jnp.minimum(bi * si_i, li - si_i)
            c_off = jnp.minimum(bj * sj_i, lj - sj_i)
            xri_trs = lax.dynamic_slice_in_dim(x_row_trs[:, r0:r1], r_off, si_i, axis=3)
            xrj_trs = lax.dynamic_slice_in_dim(x_col_trs[:, r0:r1], c_off, sj_i, axis=3)
            if not same_lr:
                xli_trs = lax.dynamic_slice_in_dim(x_row_trs[:, l0:l1], r_off, si_i, axis=3)
                xlj_trs = lax.dynamic_slice_in_dim(x_col_trs[:, l0:l1], c_off, sj_i, axis=3)

            idx_x = rx * li + r_off + jnp.arange(si_i, dtype=jnp.int32)
            idx_y = ry * lj + c_off + jnp.arange(sj_i, dtype=jnp.int32)
            vi = idx_x < int(n_log)
            eye = idx_x[:, None] == idx_y[None, :]
            diag_vals = jnp.where(vi[None, :], lam_grp[:, None], 1.0)
            g_acc = jnp.where(eye[None, :, :], diag_vals[:, :, None], 0.0).astype(x_row_trs.dtype)

            nk_t = int(x_row_trs.shape[0])
            if k_blk_i is not None and k_blk_i < nk_t:
                n_kb = -(-nk_t // k_blk_i)

                def one_k_block(g_cur, kb_i):
                    lo_live = kb_i * k_blk_i
                    hi_live = jnp.minimum(lo_live + k_blk_i, nk_t)
                    p0 = jnp.minimum(lo_live, nk_t - k_blk_i)
                    xri_blk = lax.dynamic_slice_in_dim(xri_trs, p0, k_blk_i, axis=0)
                    xrj_blk = lax.dynamic_slice_in_dim(xrj_trs, p0, k_blk_i, axis=0)
                    ar_blk = lax.map(lambda a: _pair_gemm(a[0], a[1]), (xri_blk, xrj_blk))

                    def _accum_blk(al_k, k_full):
                        def one_q(kq_row):
                            kp = kq_row[k_full]
                            pr = trs_parent[kp]
                            in_blk = (pr >= lo_live) & (pr < hi_live)
                            ar_raw = ar_blk[jnp.clip(pr - p0, 0, k_blk_i - 1)]
                            ar_kp = _apply_trs_pair_mat(ar_raw, trs_is_conj[kp], ns_i)
                            if ns_i == 1:
                                term = al_k * jnp.conj(ar_kp)
                            else:
                                term = jnp.einsum("sitj,sitj->ij", al_k, jnp.conj(ar_kp))
                            return jnp.where(in_blk, term, jnp.zeros_like(term))
                        return lax.map(one_q, kq_grp)

                    def one_trs_p_blk(gc, args):
                        p_idx, kf, kb, hb = args
                        if same_lr:
                            al_p = _pair_gemm(xri_trs[p_idx], xrj_trs[p_idx])
                        else:
                            al_p = _pair_gemm(xli_trs[p_idx], xlj_trs[p_idx])
                        gc = gc + _accum_blk(al_p, kf)

                        def _add_bwd(gc2):
                            al_neg = _apply_trs_pair_mat(al_p, jnp.bool_(True), ns_i)
                            return gc2 + _accum_blk(al_neg, kb)

                        gc = lax.cond(hb, _add_bwd, lambda gc2: gc2, gc)
                        return gc, None

                    gc_out, _ = lax.scan(
                        one_trs_p_blk, g_cur,
                        (jnp.arange(nk_t, dtype=jnp.int32), k_fwd, k_bwd, has_bwd),
                    )
                    return gc_out, None

                g_out, _ = lax.scan(one_k_block, g_acc, jnp.arange(n_kb, dtype=jnp.int32))
            else:
                ar_trs = lax.map(lambda a: _pair_gemm(a[0], a[1]), (xri_trs, xrj_trs))

                def _accum_for_k(al_k, k_full):
                    def one_q(kq_row):
                        kp = kq_row[k_full]
                        ar_kp = _apply_trs_pair_mat(ar_trs[trs_parent[kp]], trs_is_conj[kp], ns_i)
                        if ns_i == 1:
                            return al_k * jnp.conj(ar_kp)
                        return jnp.einsum("sitj,sitj->ij", al_k, jnp.conj(ar_kp))
                    return lax.map(one_q, kq_grp)

                def one_trs_p(g_cur, args):
                    p_idx, kf, kb, hb = args
                    al_p = ar_trs[p_idx] if same_lr else _pair_gemm(xli_trs[p_idx], xlj_trs[p_idx])
                    g_cur = g_cur + _accum_for_k(al_p, kf)

                    def _add_bwd(gc):
                        al_neg = _apply_trs_pair_mat(al_p, jnp.bool_(True), ns_i)
                        return gc + _accum_for_k(al_neg, kb)

                    g_cur = lax.cond(hb, _add_bwd, lambda gc: gc, g_cur)
                    return g_cur, None

                g_out, _ = lax.scan(
                    one_trs_p, g_acc,
                    (jnp.arange(k_fwd.shape[0], dtype=jnp.int32), k_fwd, k_bwd, has_bwd),
                )
            if transposed:
                return jnp.transpose(g_out, (0, 2, 1))
            return g_out

        out_sp = P(None, "y", "x") if transposed else P(None, "x", "y")
        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh,
            in_specs=(P(None, None, None, "x"), P(None, None, None, "y")) + (P(),) * 9,
            out_specs=out_sp, check_vma=False))
    return _PROGRAMS[key]


def _gram_subtile_update_res_program(mesh, *, transposed: bool, real_out: bool):
    """In-place donated update of GPU-resident ``g_res (1, N_pad, N_pad)`` from ``g_sub[iq:iq+1]``."""
    key = ("gram_sub_upd_res", mesh, bool(transposed), bool(real_out))
    if key not in _PROGRAMS:
        sp = P(None, "y", "x") if transposed else P(None, "x", "y")

        def local(g_res, g_sub, iq, r0, c0):
            sl = lax.dynamic_slice_in_dim(g_sub, iq, 1, axis=0)
            if real_out:
                sl = jnp.real(sl)
            return lax.dynamic_update_slice(g_res, sl, (jnp.int32(0), r0, c0))

        _PROGRAMS[key] = jax.jit(
            shard_map(local, mesh=mesh, in_specs=(sp, sp, P(), P(), P()), out_specs=sp, check_vma=False),
            donate_argnums=(0,),
        )
    return _PROGRAMS[key]


def _gram_mirror_upper_program(mesh, *, transposed: bool):
    """Mirror lower subtile ``(bi, bj)`` (``bi > bj``) into Hermitian partner ``(bj, bi)`` via 1 P2P ``ppermute``.

    On a square mesh ``Px == Py``, rank ``(rx, ry)`` owns ``T_{rx, ry}[r, c] = G[rx*li + r, ry*li + c]``.
    By Hermiticity ``T_{rx, ry}[c_j + v, r_i + u] = conj(T_{ry, rx}[r_i + u, c_j + v])``, so exchanging
    ``g_sub`` between ``(rx, ry) <-> (ry, rx)`` and taking ``conj(transpose)`` populates ``(bj, bi)``
    with ZERO GEMMs for both ``transposed=False`` and ``transposed=True``.
    """
    key = ("gram_mirror_upper", mesh, bool(transposed))
    if key not in _PROGRAMS:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        assert px == py
        sp = P(None, "y", "x") if transposed else P(None, "x", "y")

        def local(g_sub):
            peer = to_transpose_partner(g_sub, px)
            return jnp.conj(jnp.transpose(peer, (0, 2, 1)))

        _PROGRAMS[key] = jax.jit(
            shard_map(local, mesh=mesh, in_specs=sp, out_specs=sp, check_vma=False))
    return _PROGRAMS[key]


def _symmetrize_lower_to_full_face(g_face, mesh, *, transposed: bool = False,
                                   mb_eff: int | None = None, out_transposed: bool | None = None,
                                   out_complex: bool = False):
    """Reconstruct exact full Hermitian ``G = tril(G) + tril(G, -1)^H`` on a square 2D face (natural or relabeled)."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py:
        raise ValueError(f"_symmetrize_lower_to_full_face requires a square mesh; got {px}x{py}")
    li = int(g_face.shape[1]) // px
    mb_i = int(mb_eff) if (mb_eff is not None and int(mb_eff) < li) else 0
    out_tr = bool(transposed if out_transposed is None else out_transposed)
    key = ("gram_sym_lower_full", mesh, int(li), mb_i, bool(transposed), out_tr, bool(out_complex))
    if key not in _PROGRAMS:
        in_sp = P(None, "y", "x") if transposed else P(None, "x", "y")
        out_sp = P(None, "y", "x") if out_tr else P(None, "x", "y")

        def local(g_in):
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            g_mat = jnp.transpose(g_in, (0, 2, 1)) if transposed else g_in
            peer = to_transpose_partner(g_mat, px)
            g_up = jnp.conj(jnp.transpose(peer, (0, 2, 1)))
            idx = jnp.arange(li, dtype=jnp.int32)
            if mb_i > 0:
                rows = ((idx // mb_i) * px + rx) * mb_i + (idx % mb_i)
                cols = ((idx // mb_i) * py + ry) * mb_i + (idx % mb_i)
            else:
                rows = rx * li + idx
                cols = ry * li + idx
            is_lower = rows[:, None] >= cols[None, :]
            g_full = jnp.where(is_lower[None, :, :], g_mat, g_up)
            if out_complex and not jnp.issubdtype(g_full.dtype, jnp.complexfloating):
                g_full = g_full.astype(jnp.complex128)
            return jnp.transpose(g_full, (0, 2, 1)) if out_tr else g_full

        _PROGRAMS[key] = jax.jit(
            shard_map(local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False))
    return _PROGRAMS[key](g_face)


def _gram_subtile_extract_q_program(mesh, *, transposed: bool, real_out: bool):
    """Extract ``g_sub[iq:iq+1]`` (casting to ``float64`` for real TRIM ``q``) for ``write_q_host_subtile``."""
    key = ("gram_sub_ext_q", mesh, bool(transposed), bool(real_out))
    if key not in _PROGRAMS:
        sp = P(None, "y", "x") if transposed else P(None, "x", "y")

        def local(g_sub, iq):
            sl = lax.dynamic_slice_in_dim(g_sub, iq, 1, axis=0)
            return jnp.real(sl) if real_out else sl

        _PROGRAMS[key] = jax.jit(
            shard_map(local, mesh=mesh, in_specs=(sp, P()), out_specs=sp, check_vma=False),
        )
    return _PROGRAMS[key]


def _gram_zeros_face_program(mesh, n_pad: int, *, transposed: bool, real_out: bool):
    """Allocate 1-q zero face ``(1, N_pad, N_pad)`` in ``float64`` or ``complex128``."""
    key = ("gram_zeros_face", mesh, int(n_pad), bool(transposed), bool(real_out))
    if key not in _PROGRAMS:
        sp = NamedSharding(mesh, P(None, "y", "x") if transposed else P(None, "x", "y"))
        dt = jnp.float64 if real_out else jnp.complex128
        _PROGRAMS[key] = jax.jit(lambda: jnp.zeros((1, int(n_pad), int(n_pad)), dtype=dt), out_shardings=sp)
    return _PROGRAMS[key]


def _assemble_gram_group_allq(x_loc, kq_grp_h: np.ndarray, lam_grp_h: np.ndarray, q_is_real_grp: list[bool],
                              *, mesh, left, right, n_log: int, n_pad: int, ns: int,
                              k_indices: list[int], trs_parent_h, trs_is_conj_h,
                              transposed: bool, n_gpu_res: int = 1, lower_only: bool = False,
                              mb_eff: int | None = None, return_list: bool = False,
                              room_bytes: float | int | None = None,
                              max_q_bucket: int | None = None):
    """Build ``G_q + lam_q I`` for ``q_grp`` in ONE subtile-outer TRS pass using Hermitian lower-triangle symmetry.

    * Computes ``P^L(k_trs), P^R(k_trs)`` ONCE per TRS ``k`` and ONLY evaluates ``bi >= bj`` subtiles on
      square meshes (cutting GEMMs nearly in half with 100% rank balance!).
    * Power-of-two bucket-pads ``kq_grp_h`` / ``lam_grp_h`` along axis 0 (capped at ``max_q_bucket``) so
      shrinking ``refresh_qs`` batches reuse ``<= ceil(log2(max_q)) + 1`` compiled XLA shapes while
      ignoring padded slots ``iq >= n_q_grp`` in ``_write_subtile``.
    * Keeps ``n_gpu_res`` Grams (up to all ``n_q_grp`` when GPU HBM headroom allows) GPU-resident with zero
      D2H/H2D syncs, spilling only ``q_grp[n_gpu_res:]`` into ``QHostSpill``.
    * When ``lower_only=True`` and ``mb_eff < li`` (relabeled ``cusolverMpPotrf(CUBLAS_FILL_MODE_LOWER)``) or
      ``Px == 1``, skips mirroring strictly upper-triangular blocks altogether (saving both ``ppermute`` and
      host-spill writes).  Otherwise mirrors ``bi > bj`` via 1 P2P ``ppermute`` + ``conj(transpose)`` so the
      assembled face is 100% full Hermitian.
    """
    n_q_grp = int(kq_grp_h.shape[0])
    n_q_bucket = _bucket_q_group_size(n_q_grp, max_q_bucket)
    if n_q_bucket > n_q_grp:
        kq_pad_h = np.empty((n_q_bucket, int(kq_grp_h.shape[1])), dtype=np.int32)
        kq_pad_h[:n_q_grp] = kq_grp_h
        kq_pad_h[n_q_grp:] = kq_grp_h[-1:]
        lam_pad_h = np.empty((n_q_bucket,), dtype=np.float64)
        lam_pad_h[:n_q_grp] = lam_grp_h
        lam_pad_h[n_q_grp:] = 1.0
    else:
        kq_pad_h = np.ascontiguousarray(kq_grp_h, dtype=np.int32)
        lam_pad_h = np.ascontiguousarray(lam_grp_h, dtype=np.float64)
    n_res = max(1, min(n_q_grp, int(n_gpu_res)))
    nk = int(x_loc.shape[0])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    li, lj = int(n_pad) // px, int(n_pad) // py
    k_idx_s, tp_h, tc_h, k_fwd_h, k_bwd_h, has_bwd_h = _trs_gram_schedule(nk, k_indices, trs_parent_h, trs_is_conj_h)
    nk_trs = len(k_idx_s)
    nsi, k_blk_i = _subtile_plan_allq(li, ns, nk_trs, n_q_bucket, room_bytes=room_bytes)
    nsj, k_blk_j = _subtile_plan_allq(lj, ns, nk_trs, n_q_bucket, room_bytes=room_bytes)
    k_blk = min(k_blk_i, k_blk_j)
    si, sj = -(-li // nsi), -(-lj // nsj)
    # Align square subtile edge to relabeled potrf block mb_eff so bi > bj boundaries never straddle blocks
    mb_i = int(mb_eff) if (px == py and mb_eff is not None and int(mb_eff) < li) else 0
    if px == py and mb_i > 0 and (li % mb_i == 0) and si > mb_i and (si % mb_i != 0):
        si = max(mb_i, (si // mb_i) * mb_i)
        sj = si
        nsi = -(-li // si)
        nsj = nsi

    rep = NamedSharding(mesh, P())
    face_sh = NamedSharding(mesh, P(None, "y", "x") if transposed else P(None, "x", "y"))
    k_idx_d = device_put_process_local_cached(np.asarray(k_idx_s, dtype=np.int32), rep)
    tp_d = device_put_process_local_cached(tp_h, rep)
    tc_d = device_put_process_local_cached(tc_h, rep)
    kf_d = device_put_process_local_cached(k_fwd_h, rep)
    kb_d = device_put_process_local_cached(k_bwd_h, rep)
    hb_d = device_put_process_local_cached(has_bwd_h, rep)
    kq_d = device_put_process_local_cached(kq_pad_h, rep)
    lam_d = device_put_process_local(lam_pad_h, rep)

    x_row_trs = x_col_trs = None
    g_res_list: list = []
    spills: list[QHostSpill] = []
    square_herm = (px == py and nsi == nsj and si == sj)
    try:
        x_row_trs, x_col_trs = _gram_gather_panels_program(mesh, n_pad, nk_trs)(x_loc, k_idx_d)
        sub_fn = _gram_subtile_allq_program(
            mesh, left, right, n_log, n_pad, ns, nk_trs, n_q_bucket, si, sj,
            transposed=transposed, k_blk=(k_blk if k_blk < nk_trs else None))
        mirror_fn = _gram_mirror_upper_program(mesh, transposed=transposed) if square_herm else None
        for iq in range(n_res):
            g_res_list.append(
                _gram_zeros_face_program(mesh, n_pad, transposed=transposed, real_out=bool(q_is_real_grp[iq]))()
            )
        for iq in range(n_res, n_q_grp):
            dt_q = np.float64 if q_is_real_grp[iq] else np.complex128
            spills.append(allocate_q_host_spill((1, int(n_pad), int(n_pad)), dt_q, face_sh, preallocate=True))

        def _write_subtile(sub_arr, r_i: int, c_j: int, r_len: int, c_len: int) -> None:
            r_off = c_j if transposed else r_i
            c_off = r_i if transposed else c_j
            r_d = device_put_process_local_cached(np.int32(r_off), rep)
            c_d = device_put_process_local_cached(np.int32(c_off), rep)
            for iq in range(n_res):
                upd_fn = _gram_subtile_update_res_program(
                    mesh, transposed=transposed, real_out=bool(q_is_real_grp[iq]))
                iq_d = device_put_process_local_cached(np.int32(iq), rep)
                g_res_list[iq] = upd_fn(g_res_list[iq], sub_arr, iq_d, r_d, c_d)
            for iq in range(n_res, n_q_grp):
                ext_fn = _gram_subtile_extract_q_program(
                    mesh, transposed=transposed, real_out=bool(q_is_real_grp[iq]))
                iq_d = device_put_process_local_cached(np.int32(iq), rep)
                sub_q = ext_fn(sub_arr, iq_d)
                rs_q, rhi_q = (c_j, c_len) if transposed else (r_i, r_len)
                cs_q, chi_q = (r_i, r_len) if transposed else (c_j, c_len)
                write_q_host_subtile(
                    spills[iq - n_res], sub_q,
                    rs=rs_q, rlo=0, rhi=rhi_q, cs=cs_q, clo=0, chi=chi_q,
                    q0=0, delete=True,
                )

        for bi in range(nsi):
            bi_d = device_put_process_local_cached(np.int32(bi), rep)
            bj_hi = (bi + 1) if square_herm else nsj
            for bj in range(bj_hi):
                bj_d = device_put_process_local_cached(np.int32(bj), rep)
                g_sub = g_up = None
                try:
                    g_sub = sub_fn(x_row_trs, x_col_trs, tp_d, tc_d, kf_d, kb_d, hb_d, kq_d, lam_d, bi_d, bj_d)
                    r_i = min(bi * si, li - si)
                    c_j = min(bj * sj, lj - sj)
                    _write_subtile(g_sub, r_i, c_j, si, sj)
                    if square_herm and bi > bj:
                        # Mirrored upper partner covers local rows [c_j, c_j+si) and local cols [r_i, r_i+si).
                        # Skip when strictly above global lower triangle on ALL ranks under CUBLAS_FILL_MODE_LOWER!
                        if lower_only and mb_i > 0:
                            skip_upper = ((c_j + si - 1) // mb_i) < (r_i // mb_i)
                        elif lower_only and px == 1:
                            skip_upper = (c_j + si) <= r_i
                        else:
                            skip_upper = False
                        if not skip_upper:
                            g_up = mirror_fn(g_sub)
                            _write_subtile(g_up, c_j, r_i, si, si)
                finally:
                    _safe_delete_arr(g_up)
                    _safe_delete_arr(g_sub)
        return (g_res_list, spills) if return_list else (g_res_list[0], spills)
    except Exception:
        for _g in g_res_list:
            _safe_delete_arr(_g)
        for sp in spills:
            _safe_delete_arr(sp)
        raise
    finally:
        for _buf in (x_row_trs, x_col_trs, lam_d):
            _safe_delete_arr(_buf)


# ── zero-N*pairs factored contractions & exact analytic Wirtinger gradient ───────────────────────────────────────────
def _contraction_tile_bytes(card: float | None = None) -> int:
    """Dynamic GEMM tile byte cap: ``min(1 GiB, max(256 MiB, int(0.05 * card)))``."""
    if card is None or float(card) <= 0.0:
        return int(_CONTRACTION_TILE_BYTES)
    return min(1 << 30, max(int(_CONTRACTION_TILE_BYTES), int(0.05 * float(card))))


def _m_tile_size(nl: int, n_p: int, ns: int, n_loc: int, *, card_bytes: float | None = None) -> int:
    """Left-band tile ``lb`` so ``(lb * n_p, ns * n_loc)`` complex128 scratch stays within contraction tile cap."""
    per_m = max(1, int(n_p) * int(ns) * int(n_loc) * 16)
    return max(1, min(int(nl), int(_contraction_tile_bytes(card_bytes) // per_m)))


def _forms(xl, xr, v, *, card_bytes: float | None = None):
    """``T^v (P, n_k, L, R)`` for ``v (N_loc, P)`` using k-streamed factored GEMMs (ZERO ``N x pairs`` array!)."""
    nk, nl, ns, n_loc = xl.shape
    nr = xr.shape[1]
    n_p = v.shape[1]
    v_c = jnp.conj(v)                                                        # (N_loc, P)
    lb = _m_tile_size(nl, n_p, ns, n_loc, card_bytes=card_bytes)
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


def _rhs(xl, xr, coef, *, card_bytes: float | None = None):
    """``sum_kmn C_mu;kmn coef[p, k, m, n]``: ``(N_loc, P)`` via k-streamed factored GEMMs (ZERO ``N x pairs``!)."""
    nk, nl, ns, n_loc = xl.shape
    nr = xr.shape[1]
    n_p = coef.shape[0]
    lb = _m_tile_size(nl, n_p, ns, n_loc, card_bytes=card_bytes)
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
                         left, right, occ_j, n_log: int, ridge_rel: float, card_bytes: float | None = None):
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

    lb = _m_tile_size(nl, n_p, ns, n_loc, card_bytes=card_bytes)
    nt_l = -(-nl // lb)
    rb = _m_tile_size(nr, n_p, ns, n_loc, card_bytes=card_bytes)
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
def _pack_directions(db):
    """(D, Nloc, P) to a single block of D * P right hand sides."""
    return jnp.swapaxes(db, 0, 1).reshape(db.shape[1], -1)


def _unpack_directions(da, n_dir):
    return jnp.swapaxes(da.reshape(da.shape[0], n_dir, -1), 0, 1)


def _solve_owner_q(g, x, q_data, occ_j, *, left, right, n_log, ridge_rel_d, grad=True, curvature=None, dx=None):
    """One q owner's ridge fit and occupied adjoint (Eq. 7), optionally with curvature.

    A real Gamma Gram accepts complex probes by solving real and imaginary
    columns with one shared factor. The ordinary path keeps a complex Gram.
    Both use distrib_la's local triangular route, including its ROCm span guard.
    """
    from distrib_la import tri_solve_local

    kq_row, c_q, tr_q, wv, wx = q_data
    (l0, l1), (r0, r1) = left, right
    xl = x[:, l0:l1]
    xr = x[kq_row][:, r0:r1]
    chol = jnp.linalg.cholesky(g)
    real_factor = not jnp.iscomplexobj(g)

    def cs(r):
        if real_factor:
            r = jnp.concatenate((r.real, r.imag), axis=1)
        r_pad = jnp.pad(r, ((0, g.shape[-1] - n_log), (0, 0)))
        y = tri_solve_local(chol, r_pad)
        out = tri_solve_local(chol, y, transpose=True, conjugate=not real_factor)[:n_log]
        if real_factor:
            return lax.complex(*jnp.split(out, 2, axis=1))
        return out

    a = cs(_rhs(xl, xr, c_q))
    ta = _forms(xl, xr, a)
    lam_q = (ridge_rel_d / float(n_log)) * tr_q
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
    result = a, z, ta, tz, res_v, res_x, aa_sum, za_re
    if curvature == "block":
        from .refine_curvature import local_metric

        return result + (local_metric(xl, xr, dx[:, :, l0:l1], dx[:, kq_row, r0:r1],
                                      a, lam_q, occ_j, wv, wx),)
    if curvature:
        from .refine_curvature import linear_rhs, normal_matrix

        def identity(v):
            return v

        db, dl, ua = linear_rhs(
            xl, xr, dx[:, :, l0:l1], dx[:, kq_row, r0:r1], a, r_v, lam_q, ridge_rel_d, n_log,
            reduce_sum=identity, forms=_forms, rhs=_rhs)
        da = _unpack_directions(cs(_pack_directions(db)), dx.shape[0])
        normal = normal_matrix(xl, xr, a, da, ua, dl, lam_q, occ_j, wv, wx,
                               reduce_sum=identity, forms=_forms)
        result += (normal,)
    return result


def _q_program(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float | None = None, grad: bool = True,
               *, curvature: str | None = None):
    """The owners' route: one Cholesky and two solves per q, zero ``N x pairs``, variational residuals, analytic grad.

    ``ridge_rel`` is traced as a ``jnp.float64`` scalar operand (never in the cache key).
    """
    if curvature and (not grad or ridge_rel is not None):
        raise ValueError("FACE curvature requires the gradient and a dynamic ridge")
    key = ("q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), bool(grad), curvature)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        occ = _occupied_mask(right, n_occ)

        def local(x, g_b, kq_b, c_b, wv_b, wx_b, real_b, ridge_rel_d, dx=None):
            occ_j = jnp.asarray(occ)
            n_pad = g_b.shape[-1]
            eye = jnp.eye(n_pad, dtype=g_b.dtype)
            tr_all = _trace_g(x, kq_b, left, right)

            def solve_q(args):
                g, kq_row, c_q, live, tr_q, wv, wx = args
                # A padded slot carries zero weight and needs a nonsingular dummy matrix.
                return _solve_owner_q(
                    g + (1.0 - live) * eye, x, (kq_row, c_q, tr_q, wv, wx), occ_j,
                    left=left, right=right, n_log=n_log, ridge_rel_d=ridge_rel_d,
                    grad=grad, curvature=curvature, dx=dx)

            if not grad:
                a_b, res_v, res_x = lax.map(solve_q, (g_b, kq_b, c_b, real_b, tr_all, wv_b, wx_b))
                # wv_b = 0.5 * w / norm_v => 2 * wv_b * res_v = w * res_v / norm_v = J_v contribution
                j_parts = jnp.stack([2.0 * jnp.sum(wv_b * res_v), 2.0 * jnp.sum(wx_b * res_x)])
                return _agreed_sum_small(j_parts, axes, n_dev), a_b

            solved = lax.map(solve_q, (g_b, kq_b, c_b, real_b, tr_all, wv_b, wx_b))
            a_b, z_b, ta_b, tz_b, res_v, res_x, aa_b, za_b = solved[:8]

            def grad_step(gx_acc, args):
                kq_row, c_q, ta, tz, a, z, wv, wx, aa_s, za_r = args
                return gx_acc + _analytic_grad_one_q(
                    x, kq_row, c_q, ta, tz, a, z, wv, wx, aa_s, za_r,
                    left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel_d), None

            gx, _ = lax.scan(grad_step, jnp.zeros_like(x), (kq_b, c_b, ta_b, tz_b, a_b, z_b, wv_b, wx_b, aa_b, za_b))
            j_parts = jnp.stack([2.0 * jnp.sum(wv_b * res_v), 2.0 * jnp.sum(wx_b * res_x)])
            if n_dev > 1:
                gx = ordered_psum(gx, axes)
                j_parts = _agreed_sum_small(j_parts, axes, n_dev)
            if curvature == "block":
                return j_parts, gx, _agreed_sum_2d(jnp.sum(solved[8], axis=0), mesh)
            if curvature:
                return j_parts, gx, _agreed_sum_small(jnp.sum(solved[8], axis=0), axes, n_dev)
            return j_parts, gx

        by_q = P(axes)
        extra = (P(),) if curvature else ()
        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh,
            in_specs=(P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None),
                      by_q, by_q, by_q, P()) + extra,
            out_specs=(P(), P()) + extra if grad else (P(), P(axes, None, None)), check_vma=False))
    fn = _PROGRAMS[key]
    if ridge_rel is None:
        return fn
    return _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=7)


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


def _sharded_1q_programs(mesh, left, right, n_occ: int, n_log: int, n_pad: int, ridge_rel: float | None = None,
                         *, card_bytes: float | None = None) -> dict:
    """Point-sharded 1-q kernels where EVERY GPU works in parallel on its ``N_pad / P`` points (zero idle GPUs!).

    Unified 5-program set (collapsing the former 6 -> 3 ``rhs/rhs_only``, ``after_a/after_a_fast``,
    ``after_z/after_z_fast`` pairs and tracing ``ridge_rel`` as a ``jnp.float64`` operand):
    * ``rhs(x_loc, kq_q, c_q) -> b_loc``
    * ``after_a(x_loc, a_loc, b_loc, kq_q, c_q, lam_q[, check_res]) -> (ta, res_v, res_x, aa_sum, r2_loc, rel_res)``
    * ``after_z(x_loc, z_loc, r2_loc, kq_q, lam_q[, check_res]) -> (tz, rel_z)``
    * ``matvec(x_loc, v_loc, kq_q, lam_q) -> w_loc = (G_q + lam_q I) v_loc``
    * ``grad_q(x_loc, a_loc, z_loc, ta, tz, kq_q, c_q, wv, wx, aa_sum[, ridge_rel]) -> gx_loc``
    """
    tile_b = _contraction_tile_bytes(card_bytes)
    key = ("sharded_1q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), int(n_pad), int(tile_b))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        (l0, l1), (r0, r1) = left, right
        occ = _occupied_mask(right, n_occ)
        x_sp = P(None, None, None, axes)
        v_sp = P(axes, None)

        def _sum_all(a):
            return ordered_psum(a, axes) if n_dev > 1 else a

        def block_metric(x_loc, dx, a, lam, kq, wv, wx):
            from .refine_curvature import local_metric

            blocks = local_metric(x_loc[:, l0:l1], x_loc[kq, r0:r1], dx[:, :, l0:l1], dx[:, kq, r0:r1],
                                  a, lam, jnp.asarray(occ), wv, wx)
            return lax.all_gather(blocks, axes, axis=0, tiled=True) if n_dev > 1 else blocks

        def derivative_rhs(x_loc, dx, a, ta, kq, c, lam, ridge):
            from functools import partial
            from .refine_curvature import linear_rhs

            db, dl, ua = linear_rhs(
                x_loc[:, l0:l1], x_loc[kq, r0:r1], dx[:, :, l0:l1], dx[:, kq, r0:r1],
                a, c - jnp.conj(ta), lam, ridge, n_log, reduce_sum=_sum_all,
                forms=partial(_forms, card_bytes=card_bytes), rhs=partial(_rhs, card_bytes=card_bytes),
                card_bytes=card_bytes)
            return _pack_directions(db), dl, ua

        def derivative_normal(x_loc, a, flat_da, ua, dl, lam, kq, wv, wx):
            from functools import partial
            from .refine_curvature import normal_matrix

            da = _unpack_directions(flat_da, dl.shape[0])
            norm = normal_matrix(
                x_loc[:, l0:l1], x_loc[kq, r0:r1], a, da, ua, dl, lam, jnp.asarray(occ), wv, wx,
                reduce_sum=_sum_all, forms=partial(_forms, card_bytes=card_bytes))
            # Pair terms are already replicated. Agree before the host line search.
            return _agreed_sum_small(norm, axes, n_dev) / n_dev

        def rhs_local(x_loc, kq_q, c_q):
            xl = x_loc[:, l0:l1]
            xr = x_loc[kq_q][:, r0:r1]
            return _rhs(xl, xr, c_q, card_bytes=card_bytes)

        def after_a_local(x_loc, a_loc, b_loc, kq_q, c_q, lam_q, check_res):
            occ_j = jnp.asarray(occ)
            xl = x_loc[:, l0:l1]
            xr = x_loc[kq_q][:, r0:r1]
            ta = _sum_all(_forms(xl, xr, a_loc, card_bytes=card_bytes))

            def _with_res(_):
                ga_loc = _rhs(xl, xr, jnp.conj(ta), card_bytes=card_bytes) + lam_q * a_loc
                stats = _agreed_sum_small(
                    jnp.stack([
                        jnp.sum(jnp.abs(a_loc) ** 2),
                        jnp.sum(jnp.abs(ga_loc - b_loc) ** 2),
                        jnp.sum(jnp.abs(b_loc) ** 2),
                    ]),
                    axes, n_dev,
                )
                return stats[0], jnp.sqrt(stats[1] / jnp.maximum(stats[2], 1e-30))

            def _fast(_):
                aa = _agreed_sum_small(jnp.sum(jnp.abs(a_loc) ** 2), axes, n_dev)
                return aa, jnp.float64(0.0)

            aa_sum, rel_res = lax.cond(check_res, _with_res, _fast, operand=None)
            r_v = c_q - jnp.conj(ta)
            res_v_loc = jnp.sum(jnp.abs(r_v) ** 2) + lam_q * aa_sum
            res_x_loc = jnp.sum(jnp.abs(r_v) ** 2 * occ_j)
            # Rank-ordered average over tiny scalar residuals guarantees bitwise-identical J_v/J_x across all ranks
            res_vx = _agreed_sum_small(jnp.stack([res_v_loc, res_x_loc]), axes, n_dev) / float(n_dev)
            res_v, res_x = res_vx[0], res_vx[1]
            r2_loc = _rhs(xl, xr, r_v * occ_j, card_bytes=card_bytes)
            return ta, res_v, res_x, aa_sum, r2_loc, rel_res

        def after_z_local(x_loc, z_loc, r2_loc, kq_q, lam_q, check_res):
            xl = x_loc[:, l0:l1]
            xr = x_loc[kq_q][:, r0:r1]
            tz = _sum_all(_forms(xl, xr, z_loc, card_bytes=card_bytes))

            def _with_res(_):
                gz_loc = _rhs(xl, xr, jnp.conj(tz), card_bytes=card_bytes) + lam_q * z_loc
                nd = _agreed_sum_small(
                    jnp.stack([
                        jnp.sum(jnp.abs(gz_loc - r2_loc) ** 2),
                        jnp.sum(jnp.abs(r2_loc) ** 2),
                    ]),
                    axes, n_dev,
                )
                return jnp.sqrt(nd[0] / jnp.maximum(nd[1], 1e-30))

            rel_z = lax.cond(check_res, _with_res, lambda _: jnp.float64(0.0), operand=None)
            return tz, rel_z

        def matvec_local(x_loc, v_loc, kq_q, lam_q):
            xl = x_loc[:, l0:l1]
            xr = x_loc[kq_q][:, r0:r1]
            tv = _sum_all(_forms(xl, xr, v_loc, card_bytes=card_bytes))
            return _rhs(xl, xr, jnp.conj(tv), card_bytes=card_bytes) + lam_q * v_loc

        def grad_q_local(x_loc, a_loc, z_loc, ta, tz, kq_q, c_q, wv, wx, aa_sum, ridge_rel_d):
            occ_j = jnp.asarray(occ)
            za_re = _agreed_sum_small(jnp.real(jnp.sum(jnp.conj(z_loc) * a_loc)), axes, n_dev)
            return _analytic_grad_one_q(
                x_loc, kq_q, c_q, ta, tz, a_loc, z_loc, wv, wx, aa_sum, za_re,
                left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel_d,
                card_bytes=card_bytes)

        _PROGRAMS[key] = dict(
            rhs=jax.jit(shard_map(
                rhs_local, mesh=mesh, in_specs=(x_sp, P(), P()), out_specs=v_sp, check_vma=False)),
            after_a=jax.jit(shard_map(
                after_a_local, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P(), P()),
                out_specs=(P(), P(), P(), P(), v_sp, P()), check_vma=False)),
            after_z=jax.jit(shard_map(
                after_z_local, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P()),
                out_specs=(P(), P()), check_vma=False)),
            matvec=jax.jit(shard_map(
                matvec_local, mesh=mesh, in_specs=(x_sp, v_sp, P(), P()), out_specs=v_sp, check_vma=False)),
            block_metric=jax.jit(shard_map(
                block_metric, mesh=mesh, in_specs=(x_sp, P(None, None, None, None, axes), v_sp, P(), P(), P(), P()),
                out_specs=P(), check_vma=False)),
            derivative_rhs=jax.jit(shard_map(
                derivative_rhs, mesh=mesh, in_specs=(x_sp, P(None, None, None, None, axes), v_sp,
                                                     P(), P(), P(), P(), P()),
                out_specs=(v_sp, P(), P()), check_vma=False)),
            derivative_normal=jax.jit(shard_map(
                derivative_normal, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P(), P(), P(), P()),
                out_specs=P(), check_vma=False)),
            grad_q=jax.jit(shard_map(
                grad_q_local, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P(), P(), P(), P(), P(), P()),
                out_specs=x_sp, check_vma=False)),
        )
    raw = _PROGRAMS[key]
    if ridge_rel is None:
        return raw
    return dict(
        rhs=raw["rhs"],
        after_a=_BoundScalarJit(raw["after_a"], mesh, ((np.bool_, True),), n_base_args=6),
        after_z=_BoundScalarJit(raw["after_z"], mesh, ((np.bool_, True),), n_base_args=5),
        matvec=raw["matvec"],
        grad_q=_BoundScalarJit(raw["grad_q"], mesh, ((np.float64, float(ridge_rel)),), n_base_args=10),
    )


def _gx_accum_programs(mesh):
    """Cached JIT zero-init and donated in-place accumulation for point-sharded ``gx_loc`` (zero eager compiles)."""
    key = ("gx_accum_ops", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        x_sp = P(None, None, None, axes)
        _PROGRAMS[key] = (
            jax.jit(shard_map(jnp.zeros_like, mesh=mesh, in_specs=x_sp, out_specs=x_sp, check_vma=False)),
            jax.jit(
                shard_map(lambda acc, part: acc + part, mesh=mesh, in_specs=(x_sp, x_sp), out_specs=x_sp,
                          check_vma=False),
                donate_argnums=(0,),
            ),
        )
    return _PROGRAMS[key]


def _col_inner_programs(mesh):
    """Per-column batched inner products & updates for matrix-free batched PCG on ``P(('x','y'), None)``.

    Fuses the 6 tiny PCG kernels into 2 compiled XLA programs (``lincomb_norm2`` + ``dot_norms``) while
    preserving the ``norm2``, ``dot_re``, ``axpy``, ``xpay``, ``sub``, ``copy`` call surface and using
    ``_agreed_sum_small`` so every rank observes bitwise-identical host scalars (zero cross-rank deadlock).
    """
    key = ("pcg_ops", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)
        v_sp = P(axes, None)
        rep = NamedSharding(mesh, P())

        def _lincomb_norm2_local(a, b, s1, s2):
            out = a * s1[None, :] + b * s2[None, :]
            n2 = _agreed_sum_small(jnp.sum(jnp.abs(out) ** 2, axis=0), axes, n_dev)
            return out, n2

        def _dot_norms_local(a, b):
            stats = jnp.stack([
                jnp.sum(jnp.abs(a) ** 2, axis=0),
                jnp.sum(jnp.abs(b) ** 2, axis=0),
                jnp.real(jnp.sum(jnp.conj(a) * b, axis=0)),
            ], axis=0)
            return _agreed_sum_small(stats, axes, n_dev)

        lincomb_norm2 = jax.jit(shard_map(
            _lincomb_norm2_local, mesh=mesh, in_specs=(v_sp, v_sp, P(), P()),
            out_specs=(v_sp, P()), check_vma=False))
        dot_norms = jax.jit(shard_map(
            _dot_norms_local, mesh=mesh, in_specs=(v_sp, v_sp),
            out_specs=P(), check_vma=False))

        def _const_vec(n_cols: int, val: float):
            arr = np.full(int(n_cols), float(val), dtype=np.float64)
            if arr.nbytes <= 65536:
                return device_put_process_local_cached(arr, rep), False
            return device_put_process_local(arr, rep), True

        def _norm2(v):
            dn = dot_norms(v, v)
            out = dn[0]
            dn.delete()
            return out

        def _dot_re(a, b):
            dn = dot_norms(a, b)
            out = dn[2]
            dn.delete()
            return out

        def _axpy(x, p, alpha):
            ones, own = _const_vec(int(x.shape[1]), 1.0)
            try:
                out, n2 = lincomb_norm2(x, p, ones, alpha)
                n2.delete()
                return out
            finally:
                if own:
                    ones.delete()

        def _sub(a, b):
            ones, own1 = _const_vec(int(a.shape[1]), 1.0)
            neg1, own2 = _const_vec(int(a.shape[1]), -1.0)
            try:
                out, n2 = lincomb_norm2(a, b, ones, neg1)
                n2.delete()
                return out
            finally:
                if own1:
                    ones.delete()
                if own2:
                    neg1.delete()

        def _copy(v):
            ones, own1 = _const_vec(int(v.shape[1]), 1.0)
            zeros, own2 = _const_vec(int(v.shape[1]), 0.0)
            try:
                out, n2 = lincomb_norm2(v, v, ones, zeros)
                n2.delete()
                return out
            finally:
                if own1:
                    ones.delete()
                if own2:
                    zeros.delete()

        _PROGRAMS[key] = dict(
            lincomb_norm2=lincomb_norm2,
            dot_norms=dot_norms,
            norm2=_norm2,
            dot_re=_dot_re,
            axpy=_axpy,
            xpay=_axpy,
            sub=_sub,
            copy=_copy,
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


def _stage_L_to_host(L_handle, mesh, *, host_dtype=None, as_spill: bool = False):
    """Stream rank-local shards of ``L_handle`` D2H in ``<= _HOST_STAGE_BYTES`` fixed-shape slices.

    When ``host_dtype`` is FP32 (``np.complex64`` or ``np.float32``), casts each strip ON-GPU prior to D2H,
    halving host RAM and PCIe traffic while keeping ``potrf``/``potrs`` 100% FP64.  When ``as_spill=True``,
    returns ``(QHostSpill, is_csmp)``.
    """
    from distrib_la import cholesky_handle_raw
    raw, is_csmp = cholesky_handle_raw(L_handle)
    src_dtype = np.dtype(raw.dtype)
    dst_dtype = src_dtype if host_dtype is None else np.dtype(host_dtype)
    cast_on_dev = (dst_dtype != src_dtype)
    host_shards: dict = {}
    for sh in raw.addressable_shards:
        arr_d = sh.data                                                      # (1, m1, m2)
        m1, m2 = int(arr_d.shape[1]), int(arr_d.shape[2])
        r_step = max(1, int(_HOST_STAGE_BYTES // max(1, m2 * dst_dtype.itemsize)))
        if r_step >= m1:
            buf = np.empty(arr_d.shape, dtype=dst_dtype)
            if cast_on_dev:
                with jax.default_device(sh.device):
                    cast_d = _l_shard_cast_dev(sh.device, dst_dtype)(arr_d)
                    jax.block_until_ready(cast_d)
                    _parallel_copy_2d(buf[0], np.asarray(cast_d)[0])
                    cast_d.delete()
            else:
                jax.block_until_ready(arr_d)
                _parallel_copy_2d(buf[0], np.asarray(arr_d)[0])
            host_shards[sh.device] = buf
            continue
        buf = np.empty(arr_d.shape, dtype=dst_dtype)
        with jax.default_device(sh.device):
            slicer = _l_shard_slice_dev(sh.device, r_step, out_dtype=dst_dtype if cast_on_dev else None)
            for r0 in range(0, m1, r_step):
                r1 = min(m1, r0 + r_step)
                start = min(r0, m1 - r_step)
                off = r0 - start
                sl = slicer(arr_d, int(start))
                try:
                    jax.block_until_ready(sl)
                    host_sl = np.asarray(sl)
                    _parallel_copy_2d(buf[0, r0:r1, :], host_sl[0, off:off + (r1 - r0), :])
                finally:
                    sl.delete()
        host_shards[sh.device] = buf
    if as_spill:
        spill = QHostSpill(
            shape=tuple(int(s) for s in raw.shape),
            dtype=dst_dtype,
            sharding=raw.sharding,
            q_shards=[host_shards],
        )
        return spill, is_csmp
    return host_shards, is_csmp


def _stage_L_from_host(host_shards, is_csmp: bool, *, mesh, n_pad: int, target_dtype=None):
    """Stream rank-local host shards (or ``QHostSpill``) of ``L_q`` H2D in ``<= _HOST_STAGE_BYTES`` slices.

    Automatically upcasts ``complex64 -> complex128`` and ``float32 -> float64`` ON-GPU inside
    ``_l_shard_update_dev`` so PCIe H2D runs at FP32 bandwidth while ``potrs`` stays 100% FP64.
    """
    from distrib_la import wrap_cholesky_handle
    shards_map = host_shards.q_shards[0] if isinstance(host_shards, QHostSpill) else host_shards
    spec = P(None, "y", "x") if is_csmp else P(None, "x", "y")
    sharding = NamedSharding(mesh, spec)
    global_shape = (1, int(n_pad), int(n_pad))
    dev_shards = []
    for dev in sharding.addressable_devices_indices_map(global_shape).keys():
        buf = shards_map[dev]
        buf_dt = np.dtype(buf.dtype)
        if target_dtype is not None:
            out_dt = np.dtype(target_dtype)
        elif np.issubdtype(buf_dt, np.complexfloating):
            out_dt = np.dtype(np.complex128)
        else:
            out_dt = np.dtype(np.float64)
        j_out_dt = jnp.dtype(out_dt)
        m1, m2 = int(buf.shape[1]), int(buf.shape[2])
        r_step = max(1, int(_HOST_STAGE_BYTES // max(1, m2 * buf_dt.itemsize)))
        sd = SingleDeviceSharding(dev)
        with jax.default_device(dev):
            if r_step >= m1:
                buf_view = buf if buf.flags.c_contiguous else np.ascontiguousarray(buf)
                d_sh = device_put_process_local(buf_view, sd)
                jax.block_until_ready(d_sh)
                if buf_dt != out_dt:
                    d_up = _l_shard_cast_dev(dev, out_dt)(d_sh)
                    jax.block_until_ready(d_up)
                    d_sh.delete()
                    d_sh = d_up
                dev_shards.append(d_sh)
            else:
                upd = _l_shard_update_dev(dev)
                dst = jnp.zeros(buf.shape, dtype=j_out_dt, device=sd)
                for r0 in range(0, m1, r_step):
                    start = min(r0, m1 - r_step)
                    sl_view = buf[:, start:start + r_step, :]
                    if not sl_view.flags.c_contiguous:
                        sl_view = np.ascontiguousarray(sl_view)
                    sl_d = device_put_process_local(sl_view, sd)
                    dst = upd(dst, sl_d, int(start))
                    jax.block_until_ready(dst)
                    sl_d.delete()
                dev_shards.append(dst)
    raw = jax.make_array_from_single_device_arrays(global_shape, sharding, dev_shards)
    del dev_shards
    return wrap_cholesky_handle(raw, mesh=mesh, n=n_pad, nbatch=1, is_cusolvermp=is_csmp)


def _pcg_disp_gate(ridge_rel: float, g_max: float, n_moved: int) -> float:
    """Physics-derived conditioning gate ``~ 3 * sqrt(ridge_rel) / k_max`` for bulk centroid moves.

    Sparse low-rank updates (``n_moved <= 4``, Krylov rank ``<= 8``) are bounded by ``_PCG_MAX_DISP``;
    bulk L-BFGS moves moving all/many points enforce ``3 * sqrt(ridge_rel) / (2 * pi * g_max)`` so doomed
    high-kappa PCG attempts skip straight to fresh ``potrf``.
    """
    if int(n_moved) <= 4:
        return float(_PCG_MAX_DISP)
    k_max = max(1.0, 2.0 * math.pi * max(1.0, float(g_max)))
    return min(float(_PCG_MAX_DISP), 3.0 * math.sqrt(max(float(ridge_rel), 1e-16)) / k_max)


def _ir_refine_solve(matvec_fn, precond_fn, b_loc, mesh, *,
                     rtol: float = 1e-12, xtol: float = 1e-6,
                     rtol_floor: float = _PCG_RTOL_FLOOR, max_steps: int = 6):
    """FP64 PCG/IR polish preconditioned by FP32-stored (GPU-upcast) ``L_q`` at ``disp == 0``.

    Starts from ``x0 = M^-1 b`` (zero extra steps when ``L_host`` is FP64) and runs up to ``max_steps``
    FP64 preconditioned CG iterations.  Since ``kappa(L_32^-1 S L_32^-H) <= 1.014`` even at ``kappa = 1e11``,
    FP64 PCG is unconditionally convergent: drives recursive residual to ``rtol = 1e-12`` (reaching ``< 1e-12``
    on well-conditioned systems and the irreducible ``~ ||S|| ||x|| u_64 / ||b||`` LAPACK FP64 floor
    ``<= 1e-10`` on ``kappa = 1e10..1e11`` ISDF RHS without false restarts).  Returns ``(x_loc, ok, steps, rel)``.
    """
    x0 = precond_fn(b_loc)
    x_sol = None
    try:
        x_sol, ok, steps, rel = _batched_pcg_solve(
            matvec_fn, precond_fn, b_loc, x0, mesh,
            rtol=rtol, xtol=xtol, rtol_floor=rtol_floor, max_iters=int(max_steps),
            floor_rtol=max(float(rtol), 1e-10),
        )
        return x_sol, ok, steps, rel
    finally:
        if x_sol is not x0 and not x0.is_deleted():
            x0.delete()


def _batched_pcg_solve(matvec_fn, precond_fn, b_loc, x0_loc, mesh, *,
                       rtol: float = _PCG_RTOL, xtol: float = _PCG_XTOL,
                       rtol_floor: float = _PCG_RTOL_FLOOR,
                       max_iters: int = _PCG_MAX_ITERS,
                       floor_rtol: float = 0.0):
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
    n_cols = int(b_loc.shape[1])
    ones_h = np.ones(n_cols, dtype=np.float64)
    neg_ones_h = -ones_h
    zeros_h = np.zeros(n_cols, dtype=np.float64)
    _put_small = device_put_process_local_cached if ones_h.nbytes <= 65536 else device_put_process_local
    ones_d = _put_small(ones_h, rep)
    neg_ones_d = _put_small(neg_ones_h, rep)
    zeros_d = _put_small(zeros_h, rep)
    own_consts = (ones_h.nbytes > 65536)

    dn_b = ops["dot_norms"](b_loc, b_loc)
    b_norm2 = np.maximum(np.asarray(dn_b.addressable_data(0)[0], dtype=np.float64), 0.0)
    dn_b.delete()
    b_norm = np.sqrt(b_norm2)
    b_frob = float(np.sqrt(max(float(np.sum(b_norm2)), 1e-30)))
    col_scale = np.maximum(b_norm, max(1e-12 * float(np.max(b_norm)), 1e-30))

    def _rel_from_rn2(rn2_arr):
        rn2 = np.maximum(np.asarray(rn2_arr, dtype=np.float64), 0.0)
        rn = np.sqrt(rn2)
        rel_v = max(float(np.max(rn / col_scale)), float(np.sqrt(float(np.sum(rn2))) / b_frob))
        return rn, rel_v

    def _xrel(z_arr, x_arr):
        dn = ops["dot_norms"](z_arr, x_arr)
        dn_h = np.asarray(dn.addressable_data(0), dtype=np.float64)
        dn.delete()
        zn = np.sqrt(np.maximum(dn_h[0], 0.0))
        xn = np.sqrt(np.maximum(dn_h[1], 0.0))
        x_scale = np.maximum(xn, max(1e-12 * float(np.max(xn)), 1e-30))
        return float(np.max(zn / x_scale))

    def _dot_re_host(a_arr, b_arr):
        dn = ops["dot_norms"](a_arr, b_arr)
        out_h = np.asarray(dn.addressable_data(0)[2], dtype=np.float64)
        dn.delete()
        return out_h

    def _finish(x_arr, ok: bool, n_it: int, rel_v: float, r_arr, z_arr, p_arr):
        if p_arr is not None and p_arr is not z_arr and not p_arr.is_deleted():
            p_arr.delete()
        if z_arr is not None and not z_arr.is_deleted():
            z_arr.delete()
        if r_arr is not None and r_arr is not b_loc and not r_arr.is_deleted():
            r_arr.delete()
        if ok and x_arr is x0_loc:
            x_arr, n2_c = ops["lincomb_norm2"](x_arr, x_arr, ones_d, zeros_d)
            n2_c.delete()
        if own_consts:
            ones_d.delete()
            neg_ones_d.delete()
            zeros_d.delete()
        return x_arr, ok, int(n_it), float(rel_v)

    if x0_loc is not None:
        x = x0_loc
        mv0 = matvec_fn(x)
        r, rn2_d = ops["lincomb_norm2"](b_loc, mv0, ones_d, neg_ones_d)
        mv0.delete()
        r_norm, rel = _rel_from_rn2(rn2_d.addressable_data(0))
        rn2_d.delete()
    else:
        x, n2_z = ops["lincomb_norm2"](b_loc, b_loc, zeros_d, zeros_d)       # zero with identical sharding
        n2_z.delete()
        r = b_loc
        r_norm, rel = _rel_from_rn2(b_norm2)
    if rel <= rtol_floor:
        return _finish(x, True, 0, rel, r, None, None)

    z = precond_fn(r)
    if x0_loc is not None and rel <= rtol and _xrel(z, x) <= xtol:
        return _finish(x, True, 0, rel, r, z, None)

    p = z
    rz_old = _dot_re_host(r, z)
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
        pw = _dot_re_host(p, w)
        active = (r_norm > _PCG_FREEZE_TOL * col_scale) & (pw > tiny) & (rz_old > tiny)
        if not np.any(active):
            w.delete()
            mv_t = matvec_fn(x)
            r_true, rn2_td = ops["lincomb_norm2"](b_loc, mv_t, ones_d, neg_ones_d)
            mv_t.delete()
            rn_t, rel_t = _rel_from_rn2(rn2_td.addressable_data(0))
            rn2_td.delete()
            if rel_t <= rtol_floor:
                r_true.delete()
                return _finish(x, True, it_done - 1, rel_t, r, z, p)
            z_t = precond_fn(r_true)
            if rel_t <= max(rtol, floor_rtol) and _xrel(z_t, x) <= xtol:
                z_t.delete()
                r_true.delete()
                return _finish(x, True, it_done - 1, rel_t, r, z, p)
            rz_t = _dot_re_host(r_true, z_t)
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
        x_new, xn2_d = ops["lincomb_norm2"](x, p, ones_d, alpha_d)
        xn2_d.delete()
        r_new, rn2_d = ops["lincomb_norm2"](r, w, ones_d, neg_alpha_d)
        alpha_d.delete()
        neg_alpha_d.delete()
        if x is not x0_loc:
            x.delete()
        if r is not b_loc:
            r.delete()
        w.delete()
        x, r = x_new, r_new
        r_norm, rel = _rel_from_rn2(rn2_d.addressable_data(0))
        rn2_d.delete()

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
            mv_t = matvec_fn(x)
            r_true, rn2_td = ops["lincomb_norm2"](b_loc, mv_t, ones_d, neg_ones_d)
            mv_t.delete()
            rn_t, rel_t = _rel_from_rn2(rn2_td.addressable_data(0))
            rn2_td.delete()
            if rel_t <= rtol_floor:
                if z_new is not None:
                    z_new.delete()
                r_true.delete()
                return _finish(x, True, it_done, rel_t, r, z, p)
            z_t = precond_fn(r_true)
            if rel_t <= max(rtol, floor_rtol) and _xrel(z_t, x) <= xtol:
                if z_new is not None:
                    z_new.delete()
                z_t.delete()
                r_true.delete()
                return _finish(x, True, it_done, rel_t, r, z, p)
            if z_new is not None:
                z_new.delete()
            rz_t = _dot_re_host(r_true, z_t)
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

        rz_new = _dot_re_host(r, z_new)
        beta_mask = active & (rz_old > tiny)
        beta = np.where(beta_mask, rz_new / np.where(beta_mask, rz_old, 1.0), 0.0)
        beta_d = device_put_process_local(beta.astype(np.float64), rep)
        p_new, pn2_d = ops["lincomb_norm2"](z_new, p, ones_d, beta_d)
        pn2_d.delete()
        beta_d.delete()
        if p is not z:
            p.delete()
        z.delete()
        z, p, rz_old = z_new, p_new, rz_new

    return _finish(x, False, it_done, rel, r, z, p)


# ── legacy LU mesh programs (used only on non-square meshes or explicit solve_lu stand-in) ───────────────────────────
def _mesh_programs(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float | None = None) -> dict:
    """Owners' contractions for the ``solve_lu`` fallback route (zero ``N x pairs``, variational residuals).

    ``ridge_rel`` is traced as a ``jnp.float64`` scalar operand (never in the cache key).
    """
    key = ("mesh_q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log))
    if key not in _PROGRAMS:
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
            def local(x, a_b, kq_b, c_b, wv_b, wx_b, ridge_rel_d):
                xl = x[:, l0:l1]
                occ_j = jnp.asarray(occ)
                tr_all = _trace_g(x, kq_b, left, right)

                def one_q(args):
                    a, kq_row, c_q, tr_q = args
                    xr = x[kq_row][:, r0:r1]
                    ta = _forms(xl, xr, a)
                    lam_q = (ridge_rel_d / float(n_log)) * tr_q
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

        def grad_local(x, a_b, z_b, kq_b, c_b, wv_b, wx_b, ridge_rel_d):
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
                    left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel_d), None

            gx, _ = lax.scan(step, jnp.zeros_like(x), (kq_b, c_b, a_b, z_b, wv_b, wx_b))
            return summed(gx)

        q_in = (P(), mats, P(axes, None), coup, by_q, by_q, P())
        _PROGRAMS[key] = dict(
            rhs=jax.jit(shard_map(rhs_local, mesh=mesh, in_specs=(P(), P(axes, None), coup), out_specs=mats,
                                  check_vma=False)),
            mid=jax.jit(shard_map(after(True), mesh=mesh, in_specs=q_in, out_specs=(P(), mats), check_vma=False)),
            caps=jax.jit(shard_map(after(False), mesh=mesh, in_specs=q_in, out_specs=P(), check_vma=False)),
            grad=jax.jit(shard_map(grad_local, mesh=mesh,
                                   in_specs=(P(), mats, mats, P(axes, None), coup, by_q, by_q, P()),
                                   out_specs=P(), check_vma=False)),
        )
    raw = _PROGRAMS[key]
    if ridge_rel is None:
        return raw
    r_def = ((np.float64, float(ridge_rel)),)
    return dict(
        rhs=raw["rhs"],
        mid=_BoundScalarJit(raw["mid"], mesh, r_def, n_base_args=6),
        caps=_BoundScalarJit(raw["caps"], mesh, r_def, n_base_args=6),
        grad=_BoundScalarJit(raw["grad"], mesh, r_def, n_base_args=7),
    )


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
def _coupling_strip_program(sharding, shape):
    """Extract a rectangle of the same local shape from each coupling shard before any gather."""
    key = ("coupling_strip", sharding, shape)
    if key not in _PROGRAMS:
        def take(x, start):
            return lax.dynamic_slice(x, start, shape)

        if not sharding.is_fully_replicated:
            spec = sharding.spec
            take = shard_map(take, mesh=sharding.mesh, in_specs=(spec, P()), out_specs=spec, check_vma=False)
        _PROGRAMS[key] = jax.jit(take)
    return _PROGRAMS[key]


def _on_this_process(a, mesh) -> np.ndarray:
    """Copy (q, probe, k, left, right) couplings to each host, gathering at most one strip at a time."""
    if not isinstance(a, jax.Array):
        return np.asarray(a)
    if a.nbytes <= _HOST_STAGE_BYTES:
        return gather_to_host(a if a.is_fully_addressable or a.sharding.is_fully_replicated else _everywhere(mesh)(a))

    # Slicing a flattened global array can all-gather the entire table before
    # the slice. Tile the local shape, with the cap applying to all shards
    # together. Fill trailing dimensions first to favor contiguous copies.
    sh = a.sharding
    local = sh.shard_shape(a.shape)
    parts = tuple(n // m for n, m in zip(a.shape, local))
    room = _HOST_STAGE_BYTES // (math.prod(parts) * a.dtype.itemsize)
    if room < 1:
        raise ValueError(f"GATE refine_coupling_strip: got {_HOST_STAGE_BYTES} bytes, want at least "
                         f"{math.prod(parts) * a.dtype.itemsize} to transfer one value per shard. "
                         "Use fewer ranks or increase the strip budget.")
    tile = list(local)
    for axis in reversed(range(a.ndim)):
        tile[axis] = min(local[axis], room)
        room //= tile[axis]
    take = _coupling_strip_program(sh, tuple(tile))
    rep = NamedSharding(sh.mesh, P()) if isinstance(sh, NamedSharding) else sh
    # Split each axis into (partition, local coordinate) on both host views.
    # This also handles probe or k sharding and more than one partitioned axis.

    def layout(sizes):
        return tuple(x for pair in zip(parts, sizes) for x in pair)

    error = None
    try:
        out = np.empty(layout(local), dtype=a.dtype)
    except MemoryError as exc:
        error = exc
    agree_io_error(error, path="FACE couplings", stage="allocate host table")
    counts = tuple(-(-n // t) for n, t in zip(local, tile))
    for index in np.ndindex(counts):
        # Overlap only the final strip so every dispatch has one compiled shape.
        start = tuple(min(i * t, n - t) for i, t, n in zip(index, tile, local))
        dst = tuple(s for b, t in zip(start, tile) for s in (slice(None), slice(b, b + t)))
        block = take(a, device_put_process_local_cached(np.asarray(start, dtype=np.int64), rep))
        try:
            src = gather_to_host(block).reshape(layout(tile))
            _parallel_copy_2d(out[dst].squeeze(), src.squeeze())
            del src
        except Exception as exc:
            error = exc
        finally:
            if block is not a:
                _safe_delete_arr(block)
        agree_io_error(error, path="FACE couplings", stage="stage host strip")
    return out.reshape(a.shape)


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
    q_d = device_put_process_local_cached(np.int32(q), rep)
    m0_d = device_put_process_local_cached(np.int32(m0), rep)
    return _PROGRAMS[key](couplings, q_d, m0_d)


def _q_slice_on_device(couplings, q: int, mesh) -> jax.Array:
    """Extract a single q-slice ``(P, n_k, L, R)`` directly on device replicated ``P()`` (zero host bounce)."""
    rep = NamedSharding(mesh, P())
    if not isinstance(couplings, jax.Array):
        return _put_q_array_chunked(np.ascontiguousarray(np.asarray(couplings[int(q)], dtype=np.complex128)), rep)
    key = ("slice_one_q", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a, qi: lax.dynamic_index_in_dim(a, qi, axis=0, keepdims=False),
                                 out_shardings=rep)
    q_d = device_put_process_local_cached(np.int32(q), rep)
    return _PROGRAMS[key](couplings, q_d)


def _owner_probe_batch(c, mesh, nq: int, nr: int):
    """Place (q, probe, k, left, right) couplings on q owners, zeroing every padded q."""
    from distrib_la import batch_layout

    if not isinstance(c, jax.Array):
        host = np.ascontiguousarray(c[:nq, ..., :nr], dtype=np.complex128)
        return batch_layout(_put_q_array_chunked(host, NamedSharding(mesh, P())), mesh)
    pad = (-nq) % int(mesh.devices.size)
    by_q = NamedSharding(mesh, P(tuple(mesh.axis_names)))
    if c.shape[0] == nq and c.shape[-1] == nr and c.dtype == jnp.complex128:
        if not pad and c.sharding.is_equivalent_to(by_q, c.ndim):
            return c
        if c.sharding.is_fully_replicated:
            return batch_layout(c, mesh)
    key = ("owner_probe_batch", mesh, nq, nr)
    if key not in _PROGRAMS:
        def place(x):
            live = x[:nq, ..., :nr].astype(jnp.complex128)
            return jnp.pad(live, ((0, pad),) + ((0, 0),) * 4)

        _PROGRAMS[key] = jax.jit(place, out_shardings=by_q)
    return _PROGRAMS[key](c)


def _put_q_array_chunked(arr_h: np.ndarray, sharding) -> jax.Array:
    """Stage ``arr_h`` to device in ``<= _HOST_STAGE_BYTES`` q-slices if large (PJRT 512 MiB rule)."""
    arr_c = np.ascontiguousarray(arr_h)
    if arr_c.nbytes <= _HOST_STAGE_BYTES or arr_c.ndim < 1:
        return device_put_process_local(arr_c, sharding)
    if arr_c[0].nbytes > _HOST_STAGE_BYTES and sharding.is_fully_replicated:
        return _put_q_array_chunked(arr_c.reshape(-1), sharding).reshape(arr_c.shape)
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


def _q_slice_norms_program(mesh, no: int):
    """Cached JIT norm reduction ``[||c_q||^2, ||c_q[..., :no]||^2]`` (zero eager compiles)."""
    key = ("q_slice_norms", mesh, int(no))
    if key not in _PROGRAMS:
        n_o = int(no)

        def _fn(cq):
            nv = jnp.sum(jnp.abs(cq) ** 2)
            nx = jnp.sum(jnp.abs(cq[..., :n_o]) ** 2) if n_o > 0 else jnp.float64(0.0)
            return jnp.stack([nv, nx])

        _PROGRAMS[key] = jax.jit(_fn, out_shardings=NamedSharding(mesh, P()))
    return _PROGRAMS[key]


def _q_tables(problem: RefineProblem, mesh, n_log: int, *, for_mesh: bool = False) -> dict:
    """The q side of ``problem`` for ``n_log`` points (only puts full ``c_b`` on devices for owners/LU route)."""
    from distrib_la import batch_layout

    slots = _STATE.setdefault("q_tables", {})
    key = (id(problem.couplings), id(problem.kq), mesh, bool(for_mesh))
    hit = slots.get(key)
    if hit is not None and hit[0] is problem.couplings and hit[1] == int(n_log):
        return hit[2]
    _release_q_table_entry(slots.pop(key, None))
    while len(slots) >= _MAX_Q_TABLES:
        _release_q_table_entry(slots.pop(next(iter(slots))))
    rep = NamedSharding(mesh, P())
    put = lambda a: _put_q_array_chunked(np.ascontiguousarray(a), rep)
    r0, r1 = (int(v) for v in problem.right)
    no = max(0, min(int(problem.n_occ), r1) - r0)
    kq = np.asarray(problem.kq, dtype=np.int32)
    w = np.asarray(problem.q_weight, dtype=np.float64)
    n_q = len(w)

    # Compute norm_v / norm_x without forcing full host replication if couplings is q-sharded on device
    c_raw = problem.couplings
    if isinstance(c_raw, jax.Array) and (not c_raw.is_fully_addressable or c_raw.nbytes > _HOST_STAGE_BYTES):
        norm_fn = _q_slice_norms_program(mesh, no)
        norm_v = 0.0
        norm_x = 0.0
        for q in range(n_q):
            cq = _q_slice_on_device(c_raw, q, mesh)
            nvx = norm_fn(cq)
            nvx_h = np.asarray(nvx.addressable_data(0), dtype=np.float64)
            nvx.delete()
            cq.delete()
            norm_v += float(w[q]) * float(nvx_h[0])
            norm_x += float(w[q]) * float(nvx_h[1])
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
        out.update(
            kq_b=batch_layout(put(kq), mesh), c_b=_owner_probe_batch(c_raw, mesh, n_q, c_raw.shape[-1]),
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
        _release_q_table_groups(groups)
        groups[width] = made
    return groups[width]


def _occupied_window(problem: RefineProblem) -> tuple[int, int]:
    """The occupied right bands of ``problem`` on its band axis, half-open (empty when there is none)."""
    r0, r1 = (int(v) for v in problem.right)
    return r0, min(max(int(problem.n_occ), r0), r1)


def _take_band_axis(x, idx_np: np.ndarray, mesh, *, point_sharded: bool):
    """Gather bands along axis 1 while preserving ``P(None, None, None, axes)`` or ``P()`` sharding."""
    idx_arr = np.asarray(idx_np, dtype=np.int32).reshape(-1)
    if len(idx_arr) == int(x.shape[1]) and np.array_equal(idx_arr, np.arange(len(idx_arr), dtype=np.int32)):
        return x
    key = ("take_band_axis", mesh, bool(point_sharded))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        sp = P(None, None, None, axes) if point_sharded else P()
        _PROGRAMS[key] = jax.jit(shard_map(
            lambda a, idx: jnp.take(a, idx, axis=1),
            mesh=mesh, in_specs=(sp, P()), out_specs=sp, check_vma=False))
    rep = NamedSharding(mesh, P())
    use_cached = idx_arr.nbytes <= 65536
    idx_d = device_put_process_local_cached(idx_arr, rep) if use_cached else device_put_process_local(idx_arr, rep)
    try:
        return _PROGRAMS[key](x, idx_d)
    finally:
        if not use_cached:
            idx_d.delete()


def _exact_dedup_plan(exact: RefineProblem, l0: int, l1: int, o0: int, o1: int) -> dict | None:
    """Resolve physical-unique exact-band deduplication metadata for ``exact``.

    Checks (in priority order):
    1. ``ShardedCarriedBands`` deduplication metadata (``unique_exact_bands``, ``judged_in_unique``,
       ``occ_in_unique``, ``occ_in_judged``, ``exact_unique_offset``) enabling zero-copy ``unique_exact_view()``;
    2. ``read_exact.exact_dedup`` (attached by ``refine_stage.face_bands`` on both sharded and replicated paths);
    3. explicit ``band_indices`` / ``exact_band_ids`` on ``exact.read_psi_G``.
    Returns ``None`` when non-unit ``row_scale`` prevents aliasing or no dedup metadata applies.
    """
    nl, no = int(l1) - int(l0), int(o1) - int(o0)
    if nl <= 0 or no <= 0:
        return None
    reader = exact.read_psi_G
    carrier = getattr(reader, "sharded_carrier", None)
    carried = carrier[0] if (carrier is not None and len(carrier) >= 2) else None
    row_off = int(carrier[1]) if (carrier is not None and len(carrier) >= 2) else 0

    def _scales_unit() -> bool:
        if carried is None or carried.row_scale is None:
            return True
        hi = row_off + max(int(l1), int(o1))
        if len(carried.row_scale) < hi:
            return False
        return bool(np.all(carried.row_scale[row_off + min(int(l0), int(o0)):hi] == 1.0))

    def _build_plan(jm_arr, om_arr, *, n_u: int, oij_arr=None, src_rows=None, use_unique_view: bool = False):
        jm = np.asarray(jm_arr, dtype=np.int32).reshape(-1)
        om = np.asarray(om_arr, dtype=np.int32).reshape(-1)
        occ_lookup = {int(u): j for j, u in enumerate(om)}
        l2o = np.array([occ_lookup.get(int(u), -1) for u in jm], dtype=np.int32)
        if src_rows is None and not use_unique_view:
            src = np.full(int(n_u), -1, dtype=np.int64)
            for m, u in enumerate(jm):
                if src[int(u)] < 0:
                    src[int(u)] = int(l0) + m
            for j, u in enumerate(om):
                if src[int(u)] < 0:
                    src[int(u)] = int(o0) + j
            if np.any(src < 0):
                return None
            src_rows = src
        return dict(
            n_unique=int(n_u),
            judged_in_unique=jm,
            occ_in_unique=om,
            occ_in_judged=None if oij_arr is None else np.asarray(oij_arr, dtype=np.int32).reshape(-1),
            left_to_occ=l2o,
            src_rows=None if src_rows is None else np.asarray(src_rows, dtype=np.int64),
            use_unique_view=bool(use_unique_view),
        )

    # 1. ShardedCarriedBands physical dedup -> zero-copy unique_exact_view()
    if (carried is not None
            and getattr(carried, "unique_exact_bands", None) is not None
            and getattr(carried, "judged_in_unique", None) is not None
            and getattr(carried, "occ_in_unique", None) is not None
            and getattr(carried, "exact_unique_offset", None) is not None
            and int(l0) == 0 and int(l1) == len(carried.judged_in_unique)
            and int(o0) == int(l1) and int(o1) == int(l1) + len(carried.occ_in_unique)
            and _scales_unit()):
        return _build_plan(
            carried.judged_in_unique, carried.occ_in_unique,
            n_u=len(carried.unique_exact_bands),
            oij_arr=getattr(carried, "occ_in_judged", None),
            use_unique_view=True,
        )

    # 2. read_exact.exact_dedup = (unique_bands, judged_in_unique, occ_in_unique, occ_in_judged)
    dedup = getattr(reader, "exact_dedup", None)
    if dedup is not None and len(dedup) >= 3 and _scales_unit():
        ub, jm, om = dedup[0], dedup[1], dedup[2]
        oij = dedup[3] if len(dedup) >= 4 else None
        if int(l0) == 0 and int(l1) == len(jm) and int(o0) == int(l1) and int(o1) == int(l1) + len(om):
            return _build_plan(jm, om, n_u=len(ub), oij_arr=oij, use_unique_view=False)

    # 3. Explicit band_indices / exact_band_ids on reader
    b_ids = getattr(reader, "band_indices", None)
    if b_ids is None:
        b_ids = getattr(reader, "exact_band_ids", None)
    if b_ids is not None and _scales_unit():
        ids = np.asarray(b_ids, dtype=np.int64).reshape(-1)
        if len(ids) >= max(int(l1), int(o1)):
            pos_of: dict[int, int] = {}
            src_list: list[int] = []
            jm = np.empty(nl, dtype=np.int32)
            for m in range(nl):
                bi = int(ids[int(l0) + m])
                p = pos_of.get(bi)
                if p is None:
                    p = len(src_list)
                    pos_of[bi] = p
                    src_list.append(int(l0) + m)
                jm[m] = p
            om = np.empty(no, dtype=np.int32)
            for j in range(no):
                bi = int(ids[int(o0) + j])
                p = pos_of.get(bi)
                if p is None:
                    p = len(src_list)
                    pos_of[bi] = p
                    src_list.append(int(o0) + j)
                om[j] = p
            return _build_plan(jm, om, n_u=len(src_list), src_rows=src_list, use_unique_view=False)

    return None


def _unique_exact_problem(exact: RefineProblem, plan: dict) -> RefineProblem:
    """Build a zero-copy :class:`RefineProblem` exposing ONLY the ``n_unique`` deduplicated exact bands."""
    reader = exact.read_psi_G
    n_u = int(plan["n_unique"])
    carrier = getattr(reader, "sharded_carrier", None)
    if carrier is not None:
        carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
        if plan["use_unique_view"]:
            u_view = carried.unique_exact_view()
        else:
            from .refine_sketch import ShardedCarriedBands
            src_log = int(row_off) + np.asarray(plan["src_rows"], dtype=np.int64)
            rm_u = src_log if carried.row_map is None else carried.row_map[src_log]
            rs_u = (np.ones(n_u, dtype=np.float64) if carried.row_scale is None
                    else carried.row_scale[src_log])
            u_view = ShardedCarriedBands(
                carried.local_data, n_rows=n_u, rows_per_dev=carried.rows_per_dev,
                mesh=carried.mesh, local_ords=carried.local_ords,
                row_map=rm_u, row_scale=rs_u, raw_n_rows=carried.raw_n_rows,
            )

        def read_u(k):
            ki = int(k)
            arr = u_view.gather_rows_lockstep(int(slot_of_k[ki]), 0, n_u)
            if bool(is_conj_of_k[ki]):
                from .refine_sketch import apply_trs_G
                kp = int(k_par_of_k[ki])
                arr = apply_trs_G(
                    arr, exact.miller[kp], exact.live[kp], exact.kpts[kp],
                    exact.miller[ki], exact.live[ki], exact.kpts[ki],
                )
            return arr

        read_u.psi_shape = (n_u, int(u_view.n_s), int(u_view.n_g))
        read_u.sharded_carrier = (u_view, 0, n_u, slot_of_k, is_conj_of_k, k_par_of_k)
    else:
        src_rows = np.asarray(plan["src_rows"], dtype=np.int64)
        inner = reader

        def read_u(k):
            return np.asarray(inner(int(k)), dtype=np.complex128)[src_rows]

        psi_shape = getattr(inner, "psi_shape", None)
        if psi_shape is not None:
            read_u.psi_shape = (n_u, int(psi_shape[1]), int(psi_shape[2]))
    for attr in ("trs_k_indices", "trs_k_parent_pos", "trs_k_is_conj", "trs_k_minus"):
        val = getattr(reader, attr, None)
        if val is not None:
            setattr(read_u, attr, val)
    return exact._replace(read_psi_G=read_u, left=(0, n_u), right=(0, n_u), n_occ=n_u)


def _exact_left_to_occ_map(exact: RefineProblem, l0: int, l1: int, o0: int, o1: int) -> np.ndarray:
    """Map each judged left band ``m in [0, l1 - l0)`` to its matching occupied index ``j in [0, o1 - o0)``, or ``-1``.

    Deduplicates overlapping ``left``/``right`` windows, ``ShardedCarriedBands`` exact dedup,
    ``read_exact.exact_dedup``, explicit ``band_indices``/``exact_band_ids``, and ``row_map`` aliases so
    shared exact bands are evaluated AT MOST ONCE.
    """
    nl, no = l1 - l0, o1 - o0
    out = np.full(nl, -1, dtype=np.int32)
    if nl <= 0 or no <= 0:
        return out
    # 1. Direct index overlap on exact's own band axis
    ov0, ov1 = max(l0, o0), min(l1, o1)
    if ov0 < ov1:
        out[ov0 - l0:ov1 - l0] = np.arange(ov0 - o0, ov1 - o0, dtype=np.int32)
    if np.all(out >= 0):
        return out
    # 2. ShardedCarriedBands dedup / read_exact.exact_dedup / band_indices / exact_band_ids
    plan = _exact_dedup_plan(exact, l0, l1, o0, o1)
    if plan is not None:
        return np.where(out >= 0, out, plan["left_to_occ"])
    # 3. ShardedCarriedBands row_map aliasing (same underlying raw row & scale)
    reader = exact.read_psi_G
    carrier = getattr(reader, "sharded_carrier", None)
    if carrier is not None and len(carrier) >= 2:
        carried, row_off = carrier[0], int(carrier[1])
        rm = getattr(carried, "row_map", None)
        sc = getattr(carried, "row_scale", None)
        if rm is not None and len(rm) >= row_off + max(l1, o1):
            occ_lookup = {}
            for j in range(no):
                r_key = (int(rm[row_off + o0 + j]), float(1.0 if sc is None else sc[row_off + o0 + j]))
                occ_lookup[r_key] = j
            for m in range(nl):
                if out[m] < 0:
                    r_key = (int(rm[row_off + l0 + m]), float(1.0 if sc is None else sc[row_off + l0 + m]))
                    hit = occ_lookup.get(r_key, -1)
                    if hit >= 0:
                        out[m] = hit
    return out


def _band_caps(exact: RefineProblem, a_b, u, n_log: int, mesh, *, sharded_a: list | None = None,
               n_pad: int | None = None, orbitals="direct", chunk_bytes: int = 24 << 20,
               card: float | None = None) -> np.ndarray:
    """``RefineValue.band_caps (n_k, L, 3)`` of the exact pairs of ``exact``.

    When ``sharded_a`` (list of per-q point-sharded ``a_loc (n_loc, P)`` arrays from the 1-q mesh route) is
    given, streams exact bands in budget-bounded ``(k, blk)``-sharded ES-NUFFT tiles with TRS k-reduction and
    deduplicates any judged bands already present in the occupied window.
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
        live = np.asarray(exact.live, dtype=bool)
        miller = np.where(live[..., None], np.asarray(exact.miller, dtype=np.int32), np.int32(0))
        n_g = int(live.shape[1])
        ex_orb = _resolve_exact_orbitals(orbitals, n_g, point_sharded=True)
        psi_shape = getattr(exact.read_psi_G, "psi_shape", None)
        ns = int(psi_shape[1]) if psi_shape is not None else int(np.shape(exact.read_psi_G(0))[1])
        k_idx_ex, _, _ = _extract_trs_k_meta(exact.read_psi_G, nk)
        if ex_orb != "direct":
            g_bounds = _g_bounds_from_miller(miller, live)
            tile_cap = _exact_nufft_band_step(
                len(k_idx_ex), max(no, nl), ns, g_bounds, int(mesh.devices.size),
                int(ex_orb[0]), float(ex_orb[1]), float(card_bytes(mesh, card)),
            )
            tile_cap = max(1, tile_cap) if tile_cap > 0 else 64
        else:
            tile_cap = 64

        # Evaluate occupied right bands point-sharded in <= tile_cap band tiles
        ob_step = max(1, min(no, tile_cap))
        xo_tiles = [_exact_values(exact, u, n_log, mesh, band_slice=(o0 + j0, min(o1, o0 + j0 + ob_step)),
                                  point_sharded=True, n_pad=npad, orbitals=orbitals,
                                  chunk_bytes=int(chunk_bytes), card=card)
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
        lb_step = max(1, min(nl, tile_cap))
        prog = _caps_1q_sharded_program(mesh)
        left_to_occ = _exact_left_to_occ_map(exact, l0, l1, o0, o1)

        # Partition [0, nl) into contiguous runs of (reusable from xo_loc) vs (needs evaluation)
        runs: list[tuple[int, int, bool]] = []
        pos = 0
        while pos < nl:
            is_reuse = bool(left_to_occ[pos] >= 0)
            end = pos + 1
            while end < nl and (left_to_occ[end] >= 0) == is_reuse:
                end += 1
            runs.append((pos, end, is_reuse))
            pos = end

        try:
            for r_lo, r_hi, is_reuse in runs:
                for m0 in range(r_lo, r_hi, lb_step):
                    m1 = min(r_hi, m0 + lb_step)
                    if is_reuse:
                        occ_idx = left_to_occ[m0:m1]
                        if np.array_equal(occ_idx, np.arange(occ_idx[0], occ_idx[0] + len(occ_idx), dtype=np.int32)):
                            xl_loc = xo_loc[:, int(occ_idx[0]):int(occ_idx[-1]) + 1]
                        else:
                            xl_loc = _take_band_axis(xo_loc, occ_idx, mesh, point_sharded=True)
                    else:
                        xl_loc = _exact_values(
                            exact, u, n_log, mesh, band_slice=(l0 + m0, l0 + m1),
                            point_sharded=True, n_pad=npad, orbitals=orbitals,
                            chunk_bytes=int(chunk_bytes), card=card,
                        )
                    try:
                        for q in range(n_q):
                            cq_tile_d = _q_band_tile_on_device(exact.couplings, q, m0, m1, no, mesh)
                            kq_d = device_put_process_local_cached(np.ascontiguousarray(kq_h[q], dtype=np.int32), rep)
                            w_d = device_put_process_local_cached(np.asarray(w_h[q], dtype=np.float64), rep)
                            try:
                                part = prog(xl_loc, xo_loc, sharded_a[q], kq_d, cq_tile_d, w_d)
                            finally:
                                cq_tile_d.delete()
                            caps_acc[:, m0:m1, :] += np.asarray(part.addressable_data(0), dtype=np.float64)
                            part.delete()
                    finally:
                        if xl_loc is not xo_loc:
                            _safe_delete_arr(xl_loc)
        finally:
            _safe_delete_arr(xo_loc)
        return caps_acc

    from distrib_la import batch_layout
    rep = NamedSharding(mesh, P())
    put = lambda a: _put_q_array_chunked(np.ascontiguousarray(a), rep)
    n_q_ex = len(np.asarray(exact.q_weight))
    kq_b = batch_layout(put(np.asarray(exact.kq, dtype=np.int32)), mesh)
    c_b = _owner_probe_batch(exact.couplings, mesh, n_q_ex, no)
    w_b = batch_layout(put(np.asarray(exact.q_weight, dtype=np.float64)), mesh)
    dedup_plan = _exact_dedup_plan(exact, l0, l1, o0, o1)
    if dedup_plan is not None and dedup_plan["n_unique"] < nl + no:
        exact_u = _unique_exact_problem(exact, dedup_plan)
        x_u = _exact_values(
            exact_u, u, n_log, mesh, band_slice=(0, dedup_plan["n_unique"]),
            orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=card,
        )
        jm, om = dedup_plan["judged_in_unique"], dedup_plan["occ_in_unique"]
        j_contig = len(jm) > 0 and np.array_equal(jm, np.arange(int(jm[0]), int(jm[0]) + len(jm), dtype=np.int32))
        o_contig = len(om) > 0 and np.array_equal(om, np.arange(int(om[0]), int(om[0]) + len(om), dtype=np.int32))
        if j_contig and o_contig:
            x_e = x_u
            caps = _caps_program(
                mesh, (int(jm[0]), int(jm[-1]) + 1), (int(om[0]), int(om[-1]) + 1)
            )(x_e, a_b, kq_b, c_b, w_b)
        else:
            x_e = _take_band_axis(x_u, np.concatenate([jm, om]), mesh, point_sharded=False)
            _safe_delete_arr(x_u)
            caps = _caps_program(mesh, (0, nl), (nl, nl + no))(x_e, a_b, kq_b, c_b, w_b)
    else:
        x_e = _exact_values(exact, u, n_log, mesh, orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=card)
        caps = _caps_program(mesh, (l0, l1), (o0, o1))(x_e, a_b, kq_b, c_b, w_b)
    out = np.asarray(caps.addressable_data(0), dtype=np.float64)
    _safe_delete_arr(x_e)
    del x_e, kq_b, c_b, w_b, caps
    return out


# ── route verdict & workspace accounting ─────────────────────────────────────────────────────────────────────────────
def device_matrix_fits(n_pad: int, card: float, fraction: float = 0.5, copies: int = 4,
                       *, n_q: int = 1, ranks: int = 1) -> bool:
    """Whether a q owner can hold ``n_q`` pair Grams (with factors and working copies) in ``fraction`` of ``card``."""
    if int(n_q) > 1:
        return _owners_matrix_bytes(n_pad, n_q, ranks, copies=copies) <= fraction * float(card)
    return copies * 16 * int(n_pad) ** 2 <= fraction * float(card)


def _owners_matrix_bytes(n_pad: int, n_q: int, ranks: int, *, copies: int = 4) -> float:
    """Per-device peak HBM bytes for the ``'owners'`` route across ``n_q`` pair Grams of extent ``n_pad``.

    Accounts for all ``n_q`` distributed face tiles (``n_q * tile``), ``ceil(n_q / P)`` owned full matrices
    in ``g_b``, and Cholesky factor + triangular-solve working copies (at least ``copies * N_pad^2 * 16``).
    """
    p = max(1, int(ranks))
    nq = max(1, int(n_q))
    mat = 16.0 * float(int(n_pad) ** 2)
    tile = mat / float(p)
    nq_loc = int(-(-nq // p))
    gather_peak = (float(nq) * tile if p > 1 else 0.0) + float(nq_loc) * mat
    solve_peak = float(nq_loc + 2) * mat
    return max(float(copies) * mat, gather_peak, solve_peak)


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
    ranks = int(mesh.devices.size)
    n_pad_own = _padded_extent(n_points, mesh, for_mesh=False)
    owners_b = _owners_matrix_bytes(n_pad_own, n_q, ranks)
    fits = device_matrix_fits(n_pad_own, card_v, copies=4, n_q=n_q, ranks=ranks)
    small = (f"a pair Gram of {int(n_pad_own)} points with its factor and working copies "
             f"({owners_b / 1e9:.1f} GB across {int(n_q)} q) does not fit half of a q owner's card "
             f"({card_v / 1e9:.1f} GB)")
    if route == "owners" or (route == "auto" and fits):
        return "owners", 0, (None if fits else small)
    n_pad_mesh = _padded_extent(n_points, mesh, for_mesh=True)
    name, why = mesh_provider(mesh, n_pad_mesh)
    if name is None:
        only = (f"distrib_la's distributed solve_lu does not resolve on this mesh ({why}): the q owners are the "
                "only route here")
        return ("owners", 0, f"{small}, and {only}") if route == "auto" else ("mesh", 0, only)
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
        held_tiles = tile if use_chol else max(0, copies * width - 2) * tile
        room_v = max(0, int(card_v - _provider_contexts(mesh) - held_tiles))
        ws = mesh_workspace_bytes(mesh, n_pad, room_v, cholesky=use_chol)
        if ws > room_v:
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
    return memory.room_or_none(bucketed=True)


def _mesh_setup(mesh, n_pad: int, n_q: int, card: float, held: float) -> dict:
    """The solve plan of the whole-mesh route (1-q Cholesky on square meshes, or ``plan("solve_lu")`` fallback)."""
    from distrib_la import plan as linalg_plan

    key = (mesh, int(n_pad), int(n_q), float(card), MESH_SOLVER, int(held))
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
        held_tiles = tile if use_chol else max(0, copies * width - 2) * tile
        room = max(0, int(float(card) - float(held) - _provider_contexts(mesh) - held_tiles))
        from lxkit import memory as _lx_mem
        alloc = _allocator_room()
        room = room if alloc is None else min(room, alloc)
        room = _lx_mem.bucket(room, step=256 << 20)
        try:
            workspace = mesh_workspace_bytes(mesh, n_pad, room, cholesky=use_chol)
            if workspace > room:
                refusal = (f"solver workspace ({workspace / 1e9:.1f} GB) exceeds remaining card room "
                           f"({room / 1e9:.1f} GB)")
            elif not use_chol:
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
def _trace_g_sharded_batch_program(mesh, left, right, n_log: int, ridge_rel: float | None = None):
    """Compute ``lam_q (n_q_grp,) float64`` for a group of ``q`` from point-sharded ``x_loc`` (1 tiny collective).

    ``ridge_rel`` is traced as a ``jnp.float64`` scalar operand (never in the cache key).
    """
    key = ("trace_g_sharded_batch", mesh, tuple(left), tuple(right), int(n_log))
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right
        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)

        def local(x_loc, kq_grp, ridge_rel_d):
            dl = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x_loc[:, l0:l1]), x_loc[:, l0:l1])
            dr = jnp.einsum("knsu,kntu->kstu", jnp.conj(x_loc[:, r0:r1]), x_loc[:, r0:r1])
            tr_loc = jnp.real(jnp.einsum("kstu,qkstu->q", dl, jnp.conj(dr[kq_grp])))
            return (ridge_rel_d / float(n_log)) * _agreed_sum_small(tr_loc, axes, n_dev)

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(None, None, None, axes), P(), P()), out_specs=P(), check_vma=False))
    fn = _PROGRAMS[key]
    if ridge_rel is None:
        return fn
    return _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=2)


def _evaluate_on_mesh_cholesky(problem: RefineProblem, t: dict, x_loc, src: dict, u, mesh, n_log: int,
                               card: float, grad: bool, orbitals, chunk_bytes: int,
                               *, stage_L: str | bool = "auto", check_residual: bool = True,
                               allow_trial_reject: bool = False, dx_loc=None, curvature_held: float = 0.0,
                               block: bool = False):
    """Point-sharded distributed Cholesky with FP32 ``L_host``, real TRIM ``q``, and single-pass all-q TRS Gram."""
    from distrib_la import cholesky_factor, cholesky_solve, plan as linalg_plan

    left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
    ridge = float(problem.ridge_rel)
    n_pad, n_q = int(t["n_pad"]), int(t["n_q"])
    nk, nb, ns = int(x_loc.shape[0]), int(x_loc.shape[1]), int(x_loc.shape[2])
    n_dev = int(mesh.devices.size)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    li, lj = n_pad // px, n_pad // py
    n_rhs = int(np.shape(problem.couplings)[1])
    held = 16.0 * 2.0 * nk * nb * ns * n_pad / n_dev + float(_STATE.get("source_bytes", 0.0))
    held += curvature_held
    setup = _mesh_setup(mesh, n_pad, n_q, card, held)
    chol_bk = setup.get("chol_backend") or _resolve_mesh_cholesky_backend(mesh, setup["provider"]) or "native2d"
    use_trans = (chol_bk == "cusolvermp")

    progs = _sharded_1q_programs(mesh, left, right, int(problem.n_occ), n_log, n_pad, card_bytes=card)
    to_face, from_face = _point_face_bridge(mesh, n_log, n_pad, n_rhs)
    normal_sum = None
    if block:
        normal_sum = np.zeros((n_log, 3, 3), dtype=np.float64)
    elif dx_loc is not None:
        n_dir = int(dx_loc.shape[0])
        normal_sum = np.zeros((n_dir, n_dir), dtype=np.float64)
        to_dface, from_dface = _point_face_bridge(mesh, n_log, n_pad, n_dir * n_rhs)

    rep = NamedSharding(mesh, P())
    ridge_d = device_put_process_local_cached(np.asarray(ridge, dtype=np.float64), rep)
    check_true_d = device_put_process_local_cached(np.bool_(True), rep)
    check_false_d = device_put_process_local_cached(np.bool_(False), rep)

    # Exact real-symmetric TRIM-q certification hoisted once per static orbital source (zero per-eval sync!)
    kpts_h = np.asarray(problem.kpts, dtype=np.float64)
    trim_mask = _trim_q_mask(t["kq_h"], kpts_h)
    trs_p_h = src.get("trs_parent_h")
    trs_c_h = src.get("trs_is_conj_h")
    if FACE_REAL_TRIM_Q and bool(np.any(trim_mask)):
        trs_cache = src.setdefault("trs_closed_cache", {})
        trs_key = (left, right, kpts_h.tobytes())
        if trs_key in trs_cache:
            trs_closed = bool(trs_cache[trs_key])
        else:
            trs_closed = _x_trs_projector_closed(
                x_loc, kpts_h, left, right, mesh, trs_parent_h=trs_p_h, trs_is_conj_h=trs_c_h)
            trs_cache[trs_key] = bool(trs_closed)
        q_is_real = [bool(trim_mask[q] and trs_closed) for q in range(n_q)]
    else:
        q_is_real = [False] * n_q

    g_max = int(src.get("g_max", 1))
    n_local_dev = max(1, sum(1 for d in mesh.devices.flat if d.process_index == jax.process_index()))
    u_grid_proc = _u_grid_spill_process_bytes(src)
    eval_host_ram: list[float | None] = [None]

    def _refresh_host_ram_proc(*, force: bool = False) -> float:
        if force or eval_host_ram[0] is None:
            eval_host_ram[0] = _host_ram_per_process_bytes(mesh)
        return float(eval_host_ram[0])

    # PCG preconditioner cache (keyed by mesh, n_pad, reader identity, orbitals, windows, ridge, kq; cleared by release())
    pcg_on = _pcg_recycle_enabled(n_pad, True)
    pcg_key = (mesh, n_pad, id(problem.read_psi_G), orbitals, left, right, ridge, t["kq_h"].tobytes())
    pcg = _STATE.get("pcg_cache")
    if pcg is None or pcg["key"] != pcg_key or pcg.get("reader") is not problem.read_psi_G:
        if pcg is not None:
            for _v in pcg.get("a_prev", {}).values():
                _safe_delete_arr(_v)
            for _v in pcg.get("z_prev", {}).values():
                _safe_delete_arr(_v)
            for _v in pcg.get("L_host", {}).values():
                _release_L_host_entry(_v)
            pcg.get("L_host", {}).clear()
            pcg.get("coup_refs", {}).clear()
        host_ram_proc_init = _refresh_host_ram_proc() if (pcg_on or FACE_GRAM_ALL_Q) else 0.0
        host_cap_init = max(0.0, _UNIFIED_HOST_FRACTION * host_ram_proc_init - u_grid_proc) if pcg_on else 0.0
        if pcg_on:
            l_bytes_list = sorted(
                ((4.0 if FACE_L_HOST_FP32 else 8.0) if q_is_real[q] else (8.0 if FACE_L_HOST_FP32 else 16.0))
                * float(n_pad) * float(n_pad) * float(n_local_dev) / float(n_dev)
                for q in range(n_q)
            )
            acc_b = 0.0
            max_cached_q = 0
            for qb in l_bytes_list:
                if acc_b + qb <= host_cap_init:
                    acc_b += qb
                    max_cached_q += 1
                else:
                    break
        else:
            max_cached_q = 0
        pcg = dict(
            key=pcg_key, reader=problem.read_psi_G, L_host={}, u_ref={},
            a_prev={}, z_prev={}, coup_refs={},
            host_ram_per_rank=host_ram_proc_init / float(n_local_dev),
            host_ram_per_process=host_ram_proc_init,
            max_cached_q=max_cached_q,
            disp_fail_min=float("inf"), u_last=None,
            hits=0, refreshes=0, pcg_iters=0, ir_steps=0, pcg_skipped=0,
            l_stage_skipped=0, gram_gpu_res_q=0, trial_rejects=0,
            real_trim_solves=0, allq_gram_passes=0, max_rel_res=0.0,
        )
        _STATE["pcg_cache"] = pcg
    u_host = np.asarray(u.addressable_data(0), dtype=np.float64)
    coup_id = id(problem.couplings)
    coup_refs = pcg["coup_refs"]
    if coup_refs.get(coup_id) is not problem.couplings:
        for store in (pcg["a_prev"], pcg["z_prev"]):
            for k_st in [k_st for k_st in store if k_st[0] == coup_id]:
                _safe_delete_arr(store.pop(k_st))
        coup_refs.pop(coup_id, None)
        while len(coup_refs) >= _MAX_Q_TABLES:
            old_cid = next(iter(coup_refs))
            coup_refs.pop(old_cid, None)
            for store in (pcg["a_prev"], pcg["z_prev"]):
                for k_st in [k_st for k_st in store if k_st[0] == old_cid]:
                    _safe_delete_arr(store.pop(k_st))
        coup_refs[coup_id] = problem.couplings
    fin_ops = _finite_agreed_programs(mesh)
    col_ops = _col_inner_programs(mesh)
    gx_zeros_fn, gx_add_fn = _gx_accum_programs(mesh)

    # Compute lam_q for ALL q in ONE fixed-shape collective (eliminates duplicate per-q _trace_g_sharded!)
    trace_prog = _trace_g_sharded_batch_program(mesh, left, right, n_log)
    lam_all_d = trace_prog(x_loc, t["kq"], ridge_d)
    lam_all_h = np.asarray(lam_all_d.addressable_data(0), dtype=np.float64)
    lam_all_d.delete()

    # Decide whether to stage L_host on this eval (skip dead D2H traffic during bulk L-BFGS moves >> gate)
    if not pcg_on:
        should_stage_L = False
    elif stage_L is True:
        should_stage_L = True
    elif stage_L is False:
        should_stage_L = False
    else:
        u_last = pcg.get("u_last")
        if (not grad) or u_last is None or u_last.shape != u_host.shape:
            should_stage_L = True
        else:
            du_l = np.abs((u_host - u_last + 0.5) % 1.0 - 0.5)
            pt_d = np.max(du_l, axis=1)
            n_mv_l = int(np.count_nonzero(pt_d > 0.0))
            rms_l = float(np.sqrt(np.mean(pt_d * pt_d))) if n_mv_l > 0 else 0.0
            gate_l = _pcg_disp_gate(ridge, g_max, n_mv_l)
            should_stage_L = (n_mv_l <= 4) or (rms_l <= 4.0 * gate_l)

    def _reject_or_gate(msg: str) -> None:
        if allow_trial_reject:
            pcg["trial_rejects"] = int(pcg.get("trial_rejects", 0)) + 1
            raise TrialStepRejected(msg)
        raise ValueError(msg)

    def _lu_fallback_room(need_copy: bool, extra_held: float = 0.0) -> tuple[bool, int, float, float]:
        from distrib_la import mesh_platform as _mplat
        from lxkit import memory as _lx_mem

        tile_b_loc = 16.0 * float(n_pad) * float(n_pad) / float(n_dev)
        ctx_lu = float(_lx_mem.contexts(layouts=2 if _mplat(mesh) == "CUDA" else 1).fixed)
        copies_b = (2.0 if need_copy else 1.0) * tile_b_loc
        avail = float(card) - float(held) - float(extra_held) - ctx_lu - copies_b
        alloc = _allocator_room()
        if alloc is not None:
            avail = min(avail, float(alloc) - copies_b)
        if avail < 0.0:
            return False, 0, copies_b, max(0.0, avail + copies_b)
        lu_room_q = _lx_mem.bucket(int(avail), step=256 << 20)
        try:
            ws_lu = float(mesh_workspace_bytes(mesh, n_pad, lu_room_q, cholesky=False))
        except (ValueError, RuntimeError):
            return False, 0, copies_b, max(0.0, avail + copies_b)
        ok = (ws_lu <= avail) and (copies_b + ws_lu <= float(card) - ctx_lu)
        return bool(ok), int(lu_room_q), float(copies_b + ws_lu), float(avail + copies_b)

    def _is_finite_L(L_handle) -> bool:
        L_raw = L_handle.raw if hasattr(L_handle, "raw") else L_handle
        fn = fin_ops["face_yx"] if use_trans else fin_ops["face_xy"]
        return bool(fn(L_raw).addressable_data(0))

    def _is_finite_v(v_arr) -> bool:
        return bool(fin_ops["v"](v_arr).addressable_data(0))

    def _live_L_host_bytes() -> float:
        total = 0.0
        for ent in pcg["L_host"].values():
            sp_e = ent[0] if isinstance(ent, tuple) and ent else ent
            if is_q_spill(sp_e):
                total += float(q_host_spill_nbytes(sp_e))
            elif isinstance(sp_e, dict):
                total += sum(float(v.nbytes) for v in sp_e.values())
        return total

    live_g_spills_ref: list[list] = [[]]

    def _live_g_spills_bytes() -> float:
        total = 0.0
        for sp in live_g_spills_ref[0]:
            if sp is None:
                continue
            if is_q_spill(sp):
                total += float(q_host_spill_nbytes(sp))
            elif isinstance(sp, dict):
                total += sum(float(v.nbytes) for v in sp.values())
        return total

    def _q_L_host_bytes(q: int) -> float:
        elem_b = (4.0 if FACE_L_HOST_FP32 else 8.0) if q_is_real[q] else (8.0 if FACE_L_HOST_FP32 else 16.0)
        return elem_b * float(n_pad) * float(n_pad) * float(n_local_dev) / float(n_dev)

    def _cache_L_host(q: int, L_handle) -> None:
        if not pcg_on:
            return
        if not should_stage_L:
            pcg["l_stage_skipped"] = int(pcg.get("l_stage_skipped", 0)) + 1
            return
        _release_L_host_entry(pcg["L_host"].pop(q, None))
        pcg["u_ref"].pop(q, None)
        host_ram_proc = _refresh_host_ram_proc()
        pcg["host_ram_per_process"] = host_ram_proc
        pcg["host_ram_per_rank"] = host_ram_proc / float(n_local_dev)
        host_cap = _UNIFIED_HOST_FRACTION * host_ram_proc
        live_g_bytes = _live_g_spills_bytes()
        if (
            host_cap <= 0.0
            or (u_grid_proc + live_g_bytes + _live_L_host_bytes() + _q_L_host_bytes(q)) > host_cap
        ):
            return
        if FACE_L_HOST_FP32:
            h_dt = np.float32 if q_is_real[q] else np.complex64
        else:
            h_dt = None
        pcg["L_host"][q] = _stage_L_to_host(L_handle, mesh, host_dtype=h_dt, as_spill=True)
        pcg["u_ref"][q] = u_host.copy()

    def _entry_is_fp32(entry) -> bool:
        if entry is None:
            return False
        first = entry[0] if isinstance(entry, tuple) and entry else entry
        if is_q_spill(first):
            return np.dtype(first.dtype) in (np.dtype(np.float32), np.dtype(np.complex64))
        if isinstance(first, dict) and first:
            dt = np.dtype(next(iter(first.values())).dtype)
            return dt in (np.dtype(np.float32), np.dtype(np.complex64))
        return False

    def _build_1q_gram(q: int, kq_q):
        return _gram_subtiled_program(
            mesh, left, right, n_log, n_pad, ns,
            transposed=use_trans, real_sym=q_is_real[q],
        )(x_loc, kq_q, ridge_d)

    def _open_lu_plan(need_copy: bool, extra_gpu_held: float, release_extra_fn, q: int, why: str):
        ok_lu, lu_room, need_b, avail_b = _lu_fallback_room(need_copy=need_copy, extra_held=extra_gpu_held)
        if (not ok_lu) and extra_gpu_held > 0.0 and release_extra_fn is not None and not allow_trial_reject:
            release_extra_fn()
            ok_lu, lu_room, need_b, avail_b = _lu_fallback_room(need_copy=need_copy, extra_held=0.0)
        if not ok_lu:
            _reject_or_gate(
                f"GATE refine_face_value: {why} for q={q} and LU fallback needs {need_b / 1e9:.2f} GB > "
                f"available {avail_b / 1e9:.2f} GB on the 'mesh' route"
            )
        try:
            return linalg_plan("solve_lu", mesh, backend=setup["provider"], n=n_pad,
                               batched_route="auto", budget_bytes=lu_room)
        except (ValueError, RuntimeError) as lu_err:
            _reject_or_gate(
                f"GATE refine_face_value: {why} for q={q} and LU fallback plan refused: "
                f"{' '.join(str(lu_err).split())[:200]}"
            )

    j_v_acc = 0.0
    j_x_acc = 0.0
    gx_loc = gx_zeros_fn(x_loc) if grad else None
    a_sharded_list = [None] * n_q if not grad else None

    def _finalize_q_solve(q: int, kq_q, coup_q, b_loc, lam_q, L_q, a_loc, *,
                          used_pcg: bool, disp: float, disp_rms: float, n_moved: int, is_fp32_L: bool,
                          extra_gpu_held: float = 0.0, release_extra_fn=None):
        """Finish ``after_a``, residual guards, optional ``z`` solve & ``grad_q`` for one ``q``."""
        nonlocal j_v_acc, j_x_acc, gx_loc
        ta = res_v = res_x = aa_sum = r2_loc = rel_res = None
        z_loc = z_face = a_face_lu = tz = rel_z = gx_part = None
        g_face_z = g_face_lu = None
        a_retained = False
        z_retained = False
        try:
            is_lu = isinstance(L_q, tuple) and L_q[0] == "lu_fallback"
            need_res_check = bool(check_residual or used_pcg or is_lu)
            if need_res_check:
                ta, res_v, res_x, aa_sum, r2_loc, rel_res = progs["after_a"](
                    x_loc, a_loc, b_loc, kq_q, coup_q, lam_q, check_true_d)
                rel_f = float(rel_res.addressable_data(0))
                if (not np.isfinite(rel_f) or rel_f > 1e-4) and allow_trial_reject and not is_lu:
                    # P0-4 / P0-5: on ill-conditioned descent trial steps, free potrf buffers first,
                    # try LU fallback if room allows, else reject the trial step cleanly for L-BFGS backoff.
                    for _old in (ta, res_v, res_x, aa_sum, r2_loc, rel_res, L_q):
                        _safe_delete_arr(_old)
                    ta = res_v = res_x = aa_sum = r2_loc = rel_res = L_q = None
                    if a_loc is not None and a_loc is not pcg["a_prev"].get((coup_id, q)):
                        _safe_delete_arr(a_loc)
                    a_loc = None
                    _release_L_host_entry(pcg["L_host"].pop(q, None))
                    pcg["u_ref"].pop(q, None)
                    lu_plan = _open_lu_plan(
                        grad, extra_gpu_held, release_extra_fn, q,
                        f"got solve residual {rel_f:.3e}",
                    )
                    g_face_lu, _ = _gram_subtiled_program(
                        mesh, left, right, n_log, n_pad, ns, transposed=False, real_sym=False,
                    )(x_loc, kq_q, ridge_d)
                    a_face_lu = lu_plan.batched(_copy_face(mesh)(g_face_lu) if grad else g_face_lu, to_face(b_loc))
                    a_loc = from_face(a_face_lu)
                    _safe_delete_arr(a_face_lu)
                    a_face_lu = None
                    if not grad:
                        _safe_delete_arr(g_face_lu)
                        g_face_lu = None
                    L_q = ("lu_fallback", lu_plan, g_face_lu if grad else None)
                    g_face_lu = None
                    is_lu = True
                    ta, res_v, res_x, aa_sum, r2_loc, rel_res = progs["after_a"](
                        x_loc, a_loc, b_loc, kq_q, coup_q, lam_q, check_true_d)
                    rel_f = float(rel_res.addressable_data(0))
                pcg["max_rel_res"] = max(pcg["max_rel_res"], rel_f)
                if not np.isfinite(rel_f) or rel_f > 1e-4:
                    _reject_or_gate(
                        f"GATE refine_face_value: got solve residual {rel_f:.3e} for q={q} on the 'mesh' Cholesky route; "
                        "want <= 1e-4; why: distributed potrs residual exceeded guard; fix: inspect conditioning or use LU"
                    )
            else:
                ta, res_v, res_x, aa_sum, r2_loc, rel_res = progs["after_a"](
                    x_loc, a_loc, b_loc, kq_q, coup_q, lam_q, check_false_d)

            res_v_f = float(res_v.addressable_data(0))
            res_x_f = float(res_x.addressable_data(0))
            if not (np.isfinite(res_v_f) and np.isfinite(res_x_f)):
                _reject_or_gate(
                    f"GATE refine_face_value: got non-finite residual ({res_v_f!r}, {res_x_f!r}) for q={q} "
                    "on the 'mesh' Cholesky route"
                )
            j_v_acc += 2.0 * float(t["wv_h"][q]) * res_v_f
            j_x_acc += 2.0 * float(t["wx_h"][q]) * res_x_f
            _safe_delete_arr(b_loc)
            b_loc = None

            if grad:
                if is_lu:
                    z_face = L_q[1].batched(L_q[2], to_face(r2_loc))
                    z_loc = from_face(z_face)
                    _safe_delete_arr(z_face)
                    z_face = None
                elif used_pcg and (disp > 0.0 or is_fp32_L):
                    def _mv_z(v):
                        return progs["matvec"](x_loc, v, kq_q, lam_q)

                    def _pre_z(r):
                        return from_face(cholesky_solve(L_q, to_face(r), mesh=mesh, backend=chol_bk, donate=True))

                    if disp == 0.0:
                        z_try, ok_z, ir_z, _ = _ir_refine_solve(_mv_z, _pre_z, r2_loc, mesh)
                        pcg["ir_steps"] += ir_z
                        if not ok_z:
                            z_try2, ok_z, it_z, _ = _batched_pcg_solve(_mv_z, _pre_z, r2_loc, z_try, mesh)
                            pcg["pcg_iters"] += it_z
                            if z_try2 is not z_try:
                                _safe_delete_arr(z_try)
                            z_try = z_try2
                        z0 = None
                    else:
                        z0 = pcg["z_prev"].get((coup_id, q))
                        z_try, ok_z, it_z, _ = _batched_pcg_solve(_mv_z, _pre_z, r2_loc, z0, mesh)
                        pcg["pcg_iters"] += it_z

                    if ok_z:
                        z_loc = z_try
                    else:
                        if n_moved > 4 and disp > 0.0:
                            pcg["disp_fail_min"] = min(float(pcg["disp_fail_min"]), disp_rms)
                        if z_try is not z0:
                            _safe_delete_arr(z_try)
                        _safe_delete_arr(L_q)
                        L_q = None
                        g_face_z, _ = _build_1q_gram(q, kq_q)
                        try:
                            L_q, _ = cholesky_factor(
                                g_face_z, mesh=mesh, backend=chol_bk, transposed=use_trans, donate=use_trans,
                            )
                            z_face = cholesky_solve(L_q, to_face(r2_loc), mesh=mesh, backend=chol_bk, donate=True)
                            z_loc = from_face(z_face)
                            _safe_delete_arr(z_face)
                            z_face = None
                            if not (_is_finite_L(L_q) and _is_finite_v(z_loc)):
                                raise ValueError("Cholesky factor/solve output is not positive definite (non-finite)")
                            if not use_trans:
                                _safe_delete_arr(g_face_z)
                                g_face_z = None
                            _cache_L_host(q, L_q)
                            pcg["refreshes"] += 1
                            if q_is_real[q]:
                                pcg["real_trim_solves"] += 1
                        except (ValueError, RuntimeError) as err:
                            if "not positive definite" not in str(err).lower():
                                raise
                            _safe_delete_arr(z_face)
                            z_face = None
                            _safe_delete_arr(z_loc)
                            z_loc = None
                            _safe_delete_arr(L_q)
                            L_q = None
                            _release_L_host_entry(pcg["L_host"].pop(q, None))
                            pcg["u_ref"].pop(q, None)
                            if use_trans or q_is_real[q]:
                                _safe_delete_arr(g_face_z)
                                g_face_z = None
                            lu_plan = _open_lu_plan(
                                False, extra_gpu_held, release_extra_fn, q,
                                "adjoint Cholesky factor not positive definite",
                            )
                            if g_face_z is None:
                                g_face_lu, _ = _gram_subtiled_program(
                                    mesh, left, right, n_log, n_pad, ns,
                                    transposed=False, real_sym=False,
                                )(x_loc, kq_q, ridge_d)
                            else:
                                g_face_lu = g_face_z
                                g_face_z = None
                            z_face = lu_plan.batched(g_face_lu, to_face(r2_loc))
                            z_loc = from_face(z_face)
                            _safe_delete_arr(z_face)
                            z_face = None
                            _safe_delete_arr(g_face_lu)
                            g_face_lu = None
                            is_lu = True
                            need_res_check = True
                else:
                    z_face = cholesky_solve(L_q, to_face(r2_loc), mesh=mesh, backend=chol_bk, donate=True)
                    z_loc = from_face(z_face)
                    _safe_delete_arr(z_face)
                    z_face = None
                    if not _is_finite_v(z_loc):
                        _safe_delete_arr(z_loc)
                        z_loc = None
                        _safe_delete_arr(L_q)
                        L_q = None
                        _release_L_host_entry(pcg["L_host"].pop(q, None))
                        pcg["u_ref"].pop(q, None)
                        lu_plan = _open_lu_plan(
                            False, extra_gpu_held, release_extra_fn, q,
                            "adjoint potrs output non-finite",
                        )
                        g_face_lu, _ = _gram_subtiled_program(
                            mesh, left, right, n_log, n_pad, ns, transposed=False, real_sym=False,
                        )(x_loc, kq_q, ridge_d)
                        z_face = lu_plan.batched(g_face_lu, to_face(r2_loc))
                        z_loc = from_face(z_face)
                        _safe_delete_arr(z_face)
                        z_face = None
                        _safe_delete_arr(g_face_lu)
                        g_face_lu = None
                        is_lu = True
                        need_res_check = True

                if need_res_check:
                    tz, rel_z = progs["after_z"](x_loc, z_loc, r2_loc, kq_q, lam_q, check_true_d)
                    rel_zf = float(rel_z.addressable_data(0))
                    if (not np.isfinite(rel_zf) or rel_zf > 1e-4) and allow_trial_reject and not is_lu:
                        _safe_delete_arr(tz)
                        _safe_delete_arr(rel_z)
                        _safe_delete_arr(L_q)
                        tz = rel_z = L_q = None
                        if z_loc is not None and z_loc is not pcg["z_prev"].get((coup_id, q)):
                            _safe_delete_arr(z_loc)
                        z_loc = None
                        _release_L_host_entry(pcg["L_host"].pop(q, None))
                        pcg["u_ref"].pop(q, None)
                        lu_plan = _open_lu_plan(
                            False, extra_gpu_held, release_extra_fn, q,
                            f"got adjoint solve residual {rel_zf:.3e}",
                        )
                        g_face_lu, _ = _gram_subtiled_program(
                            mesh, left, right, n_log, n_pad, ns, transposed=False, real_sym=False,
                        )(x_loc, kq_q, ridge_d)
                        z_face = lu_plan.batched(g_face_lu, to_face(r2_loc))
                        z_loc = from_face(z_face)
                        _safe_delete_arr(z_face)
                        z_face = None
                        _safe_delete_arr(g_face_lu)
                        g_face_lu = None
                        is_lu = True
                        tz, rel_z = progs["after_z"](x_loc, z_loc, r2_loc, kq_q, lam_q, check_true_d)
                        rel_zf = float(rel_z.addressable_data(0))
                    pcg["max_rel_res"] = max(pcg["max_rel_res"], rel_zf)
                    if not np.isfinite(rel_zf) or rel_zf > 1e-4:
                        _reject_or_gate(
                            f"GATE refine_face_value: got adjoint solve residual {rel_zf:.3e} for q={q} on the 'mesh' Cholesky route; "
                            "want <= 1e-4; why: distributed adjoint solve residual exceeded guard; fix: inspect conditioning or use LU"
                        )
                else:
                    tz, rel_z = progs["after_z"](x_loc, z_loc, r2_loc, kq_q, lam_q, check_false_d)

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

                wv_d = device_put_process_local_cached(np.asarray(t["wv_h"][q], dtype=np.float64), rep)
                wx_d = device_put_process_local_cached(np.asarray(t["wx_h"][q], dtype=np.float64), rep)
                if block:
                    norm = progs["block_metric"](x_loc, dx_loc, a_loc, lam_q, kq_q, wv_d, wx_d)
                    normal_sum[:] += np.asarray(norm.addressable_data(0))[:n_log]
                    _safe_delete_arr(norm)
                elif dx_loc is not None:
                    # Only a fresh factor is valid for differentiating the current normal equations.
                    if is_lu or used_pcg:
                        _reject_or_gate(f"GATE refine_curvature: q={q} requires a fresh Cholesky factor")
                    db = dl = ua = da_face = da = norm = None
                    try:
                        db, dl, ua = progs["derivative_rhs"](x_loc, dx_loc, a_loc, ta, kq_q, coup_q, lam_q, ridge_d)
                        da_face = cholesky_solve(L_q, to_dface(db), mesh=mesh, backend=chol_bk, donate=True)
                        da = from_dface(da_face)
                        norm = progs["derivative_normal"](x_loc, a_loc, da, ua, dl, lam_q, kq_q, wv_d, wx_d)
                        normal_sum[:] += np.asarray(norm.addressable_data(0))
                    finally:
                        for buf in (db, dl, ua, da_face, da, norm):
                            _safe_delete_arr(buf)
                gx_part = progs["grad_q"](x_loc, a_loc, z_loc, ta, tz, kq_q, coup_q, wv_d, wx_d, aa_sum, ridge_d)
                _safe_delete_arr(tz)
                tz = None
                gx_loc = gx_add_fn(gx_loc, gx_part)
                _safe_delete_arr(gx_part)
                gx_part = None
            else:
                if a_loc is pcg["a_prev"].get((coup_id, q)):
                    a_loc = col_ops["copy"](a_loc)
                a_sharded_list[q] = a_loc
                a_retained = True
        finally:
            for _buf in (
                z_face, a_face_lu, g_face_z, g_face_lu,
                b_loc, r2_loc, ta, tz,
                res_v, res_x, aa_sum, rel_res, rel_z,
                gx_part, L_q,
            ):
                _safe_delete_arr(_buf)
            if not a_retained and a_loc is not None and a_loc is not pcg["a_prev"].get((coup_id, q)):
                _safe_delete_arr(a_loc)
            if not z_retained and z_loc is not None and z_loc is not pcg["z_prev"].get((coup_id, q)):
                _safe_delete_arr(z_loc)

    def _solve_fresh_q(q: int, g_face_in, *, extra_gpu_held: float = 0.0, release_extra_fn=None) -> None:
        """Factor ``g_face_in`` (or build 1-q Gram when ``None``), solve ``a``/``z``, and cache FP32 ``L_host``."""
        coup_q = b_loc = lam_q = None
        L_q = a_loc = a_face = g_face = g_face_lu = None
        handed_to_fin = False
        try:
            kq_q = device_put_process_local_cached(np.ascontiguousarray(t["kq_h"][q], dtype=np.int32), rep)
            coup_q = _q_slice_on_device(problem.couplings, q, mesh)
            lam_q = device_put_process_local(np.asarray(lam_all_h[q], dtype=np.float64), rep)
            b_loc = progs["rhs"](x_loc, kq_q, coup_q)
            if g_face_in is None:
                g_face, lam_q2 = _build_1q_gram(q, kq_q)
                _safe_delete_arr(lam_q)
                lam_q = lam_q2
            else:
                g_face = g_face_in
                g_face_in = None
            try:
                L_q, _ = cholesky_factor(
                    g_face, mesh=mesh, backend=chol_bk, transposed=use_trans, donate=use_trans,
                )
                a_face = cholesky_solve(L_q, to_face(b_loc), mesh=mesh, backend=chol_bk, donate=True)
                a_loc = from_face(a_face)
                _safe_delete_arr(a_face)
                a_face = None
                if not (_is_finite_L(L_q) and _is_finite_v(a_loc)):
                    raise ValueError("Cholesky factor/solve output is not positive definite (non-finite)")
                if not use_trans:
                    _safe_delete_arr(g_face)
                    g_face = None
                _cache_L_host(q, L_q)
                pcg["refreshes"] += 1
                if q_is_real[q]:
                    pcg["real_trim_solves"] += 1
            except (ValueError, RuntimeError) as err:
                if "not positive definite" not in str(err).lower():
                    raise
                _safe_delete_arr(a_face)
                a_face = None
                _safe_delete_arr(a_loc)
                a_loc = None
                _safe_delete_arr(L_q)
                L_q = None
                _release_L_host_entry(pcg["L_host"].pop(q, None))
                pcg["u_ref"].pop(q, None)
                if use_trans or q_is_real[q]:
                    _safe_delete_arr(g_face)
                    g_face = None
                lu_plan = _open_lu_plan(
                    grad, extra_gpu_held, release_extra_fn, q,
                    "Cholesky factor not positive definite",
                )
                if g_face is None:
                    g_face_lu, _ = _gram_subtiled_program(
                        mesh, left, right, n_log, n_pad, ns, transposed=False, real_sym=False,
                    )(x_loc, kq_q, ridge_d)
                else:
                    g_face_lu = g_face
                    g_face = None
                a_face = lu_plan.batched(_copy_face(mesh)(g_face_lu) if grad else g_face_lu, to_face(b_loc))
                a_loc = from_face(a_face)
                _safe_delete_arr(a_face)
                a_face = None
                if not grad:
                    _safe_delete_arr(g_face_lu)
                    g_face_lu = None
                L_q = ("lu_fallback", lu_plan, g_face_lu if grad else None)
                g_face_lu = None
            handed_to_fin = True
            _finalize_q_solve(
                q, kq_q, coup_q, b_loc, lam_q, L_q, a_loc,
                used_pcg=False, disp=1.0, disp_rms=1.0, n_moved=n_log, is_fp32_L=False,
                extra_gpu_held=extra_gpu_held, release_extra_fn=release_extra_fn,
            )
        finally:
            _safe_delete_arr(g_face_in)
            _safe_delete_arr(a_face)
            _safe_delete_arr(g_face)
            _safe_delete_arr(g_face_lu)
            if not handed_to_fin:
                _safe_delete_arr(b_loc)
                _safe_delete_arr(L_q)
                if a_loc is not None and a_loc is not pcg["a_prev"].get((coup_id, q)):
                    _safe_delete_arr(a_loc)
            _safe_delete_arr(coup_q)
            _safe_delete_arr(lam_q)

    # Partition q into conditioning-gated PCG candidates vs fresh Gram refresh
    pcg_cands: list[tuple[int, float, float, int]] = []
    refresh_qs: list[int] = []
    for q in range(n_q):
        if dx_loc is None and pcg_on and q in pcg["L_host"]:
            u_prev = pcg["u_ref"].get(q)
            if u_prev is not None and u_prev.shape == u_host.shape:
                du = np.abs((u_host - u_prev + 0.5) % 1.0 - 0.5)
                pt_disp = np.max(du, axis=1)
                disp = float(np.max(pt_disp))
                n_moved = int(np.count_nonzero(pt_disp > 0.0))
                disp_rms = float(np.sqrt(np.mean(pt_disp * pt_disp))) if n_moved > 0 else 0.0
            else:
                disp, disp_rms, n_moved = 1.0, 1.0, n_log
            if disp == 0.0:
                pcg_cands.append((q, 0.0, 0.0, 0))
            else:
                gate = _pcg_disp_gate(ridge, g_max, n_moved)
                fail_min = float(pcg.get("disp_fail_min", float("inf")))
                allow = (
                    disp <= float(_PCG_MAX_DISP)
                    and (n_moved <= 4 or (disp_rms <= gate and disp <= 3.0 * gate and disp_rms < 0.5 * fail_min))
                )
                if allow:
                    pcg_cands.append((q, disp, disp_rms, n_moved))
                else:
                    pcg["pcg_skipped"] += 1
                    refresh_qs.append(q)
        else:
            refresh_qs.append(q)

    try:
        # Phase 1: Recycled-L PCG / disp==0 FP64 IR hits
        for q, disp, disp_rms, n_moved in pcg_cands:
            if n_moved > 4 and disp > 0.0 and disp_rms >= 0.5 * float(pcg.get("disp_fail_min", float("inf"))):
                pcg["pcg_skipped"] += 1
                refresh_qs.append(q)
                continue
            coup_q = b_loc = lam_q = L_q = a_loc = None
            handed_to_fin = False
            try:
                l_entry = pcg["L_host"][q]
                is_fp32_L = _entry_is_fp32(l_entry)
                kq_q = device_put_process_local_cached(np.ascontiguousarray(t["kq_h"][q], dtype=np.int32), rep)
                coup_q = _q_slice_on_device(problem.couplings, q, mesh)
                lam_q = device_put_process_local(np.asarray(lam_all_h[q], dtype=np.float64), rep)
                b_loc = progs["rhs"](x_loc, kq_q, coup_q)
                L_q = _stage_L_from_host(*l_entry, mesh=mesh, n_pad=n_pad)

                def _mv(v):
                    return progs["matvec"](x_loc, v, kq_q, lam_q)

                def _pre(r):
                    return from_face(cholesky_solve(L_q, to_face(r), mesh=mesh, backend=chol_bk, donate=True))

                if disp == 0.0:
                    if not is_fp32_L:
                        a_loc = _pre(b_loc)
                        ok_a = True
                    else:
                        a_loc, ok_a, ir_a, _ = _ir_refine_solve(_mv, _pre, b_loc, mesh)
                        pcg["ir_steps"] += ir_a
                        if not ok_a:
                            a_try2, ok_a, it_a, _ = _batched_pcg_solve(_mv, _pre, b_loc, a_loc, mesh)
                            pcg["pcg_iters"] += it_a
                            if a_try2 is not a_loc:
                                _safe_delete_arr(a_loc)
                            a_loc = a_try2
                    if ok_a:
                        pcg["hits"] += 1
                        handed_to_fin = True
                        _finalize_q_solve(
                            q, kq_q, coup_q, b_loc, lam_q, L_q, a_loc,
                            used_pcg=True, disp=0.0, disp_rms=0.0, n_moved=0, is_fp32_L=is_fp32_L,
                        )
                    else:
                        refresh_qs.append(q)
                else:
                    a0 = pcg["a_prev"].get((coup_id, q))
                    a_try, ok_a, it_a, _ = _batched_pcg_solve(_mv, _pre, b_loc, a0, mesh)
                    pcg["pcg_iters"] += it_a
                    if ok_a:
                        a_loc = a_try
                        pcg["hits"] += 1
                        handed_to_fin = True
                        _finalize_q_solve(
                            q, kq_q, coup_q, b_loc, lam_q, L_q, a_loc,
                            used_pcg=True, disp=disp, disp_rms=disp_rms, n_moved=n_moved, is_fp32_L=is_fp32_L,
                        )
                    else:
                        if a_try is not a0:
                            _safe_delete_arr(a_try)
                        if n_moved > 4:
                            pcg["disp_fail_min"] = min(float(pcg["disp_fail_min"]), disp_rms)
                        refresh_qs.append(q)
            finally:
                if not handed_to_fin:
                    _safe_delete_arr(b_loc)
                    _safe_delete_arr(L_q)
                    if a_loc is not None and a_loc is not pcg["a_prev"].get((coup_id, q)):
                        _safe_delete_arr(a_loc)
                _safe_delete_arr(coup_q)
                _safe_delete_arr(lam_q)

        # Phase 2: Fresh Gram + potrf for refresh_qs (Hermitian lower-triangle single-pass all-q TRS Gram;
        # keeps Grams GPU-resident whenever card headroom allows and spills only overflow within unified 0.55 host cap)
        refresh_qs.sort()
        if refresh_qs:
            nk_trs_eff = len(src["k_indices"])
            panels_bytes = 2 * nk_trs_eff * nb * ns * max(li, lj) * 16
            panel_cap = _gram_panel_cap_bytes(card, setup.get("room"))
            want_allq = FACE_GRAM_ALL_Q and (len(refresh_qs) >= 2 or nk_trs_eff < nk)
            can_allq = want_allq and (panels_bytes <= panel_cap)
            if want_allq and not can_allq:
                log.info(
                    "refine_face: all-q TRS Gram panel hoisting disabled (%.2f GiB > cap %.2f GiB); "
                    "falling back to 1-q subtiled Gram",
                    panels_bytes / float(1 << 30),
                    panel_cap / float(1 << 30),
                )
            if can_allq:
                tile_b = 16.0 * float(n_pad) * float(n_pad) / float(n_dev)
                g_tile_proc = tile_b * float(n_local_dev)
                extra_potrf = float(setup["workspace"]) + (0.0 if use_trans else tile_b)
                peak_overhead = max(float(panels_bytes) + float(512 << 20), extra_potrf + float(256 << 20))
                gpu_room = max(0.0, 0.85 * float(card) - float(held) - _provider_contexts(mesh) - peak_overhead)
                alloc_r = _allocator_room()
                if alloc_r is not None:
                    gpu_room = min(gpu_room, max(0.0, 0.85 * float(alloc_r) - peak_overhead))
                mb_eff_allq = None
                if use_trans and px == py and px > 1:
                    from distrib_la import potrf_effective_block
                    mb_eff_allq = potrf_effective_block(n_pad, li, lj, px, py)

                def _gpu_res_count(q_slice: list[int]) -> int:
                    if not FACE_GRAM_GPU_RESIDENT:
                        return 1
                    acc_g = 0.0
                    cnt = 0
                    for q_c in q_slice:
                        qb_dev = (0.5 if q_is_real[q_c] else 1.0) * tile_b
                        if acc_g + qb_dev <= gpu_room:
                            acc_g += qb_dev
                            cnt += 1
                        else:
                            break
                    return max(1, cnt)

                # Only evict existing L_host for refresh_qs when we are replacing L_host or need host RAM for spills
                if should_stage_L or _gpu_res_count(refresh_qs) < len(refresh_qs):
                    for q in refresh_qs:
                        _release_L_host_entry(pcg["L_host"].pop(q, None))
                        pcg["u_ref"].pop(q, None)

                idx = 0
                static_room = setup.get("room")
                allq_room = (
                    static_room
                    if (static_room is not None and float(static_room) > 0.0)
                    else (gpu_room if gpu_room > 0.0 else None)
                )
                while idx < len(refresh_qs):
                    rem_qs = refresh_qs[idx:]
                    n_gpu_res = min(len(rem_qs), _gpu_res_count(rem_qs))
                    host_ram_proc = _refresh_host_ram_proc()
                    pcg["host_ram_per_process"] = host_ram_proc
                    pcg["host_ram_per_rank"] = host_ram_proc / float(n_local_dev)
                    host_room_proc = max(
                        0.0, _UNIFIED_HOST_FRACTION * host_ram_proc - u_grid_proc - _live_L_host_bytes())
                    acc_h = 0.0
                    n_host_spill = 0
                    for q_c in rem_qs[n_gpu_res:]:
                        qb_h = (0.5 if q_is_real[q_c] else 1.0) * g_tile_proc
                        if acc_h + qb_h <= host_room_proc:
                            acc_h += qb_h
                            n_host_spill += 1
                        else:
                            break
                    g_width = max(1, min(len(rem_qs), n_gpu_res + n_host_spill))
                    max_q_bkt = max(g_width, int(pcg.get("allq_max_g_width", g_width)))
                    pcg["allq_max_g_width"] = max_q_bkt
                    grp = refresh_qs[idx:idx + g_width]
                    idx += g_width
                    n_gpu_grp = min(n_gpu_res, len(grp))
                    kq_grp_h = np.ascontiguousarray(t["kq_h"][grp], dtype=np.int32)
                    lam_grp_h = np.ascontiguousarray(lam_all_h[grp], dtype=np.float64)
                    g_res_list, g_spills = _assemble_gram_group_allq(
                        x_loc, kq_grp_h, lam_grp_h, [q_is_real[q] for q in grp],
                        mesh=mesh, left=left, right=right, n_log=n_log, n_pad=n_pad, ns=ns,
                        k_indices=src["k_indices"], trs_parent_h=trs_p_h, trs_is_conj_h=trs_c_h,
                        transposed=use_trans, n_gpu_res=n_gpu_grp, lower_only=use_trans,
                        mb_eff=mb_eff_allq, return_list=True,
                        room_bytes=allq_room,
                        max_q_bucket=max_q_bkt,
                    )
                    pcg["allq_gram_passes"] += 1
                    pcg["gram_gpu_res_q"] = int(pcg.get("gram_gpu_res_q", 0)) + n_gpu_grp

                    def _release_remaining_res(res_arrs=g_res_list):
                        for _j in range(len(res_arrs)):
                            if res_arrs[_j] is not None:
                                _safe_delete_arr(res_arrs[_j])
                                res_arrs[_j] = None

                    live_g_spills_ref[0] = g_spills
                    try:
                        for iq, q in enumerate(grp):
                            if iq < n_gpu_grp:
                                g_in = g_res_list[iq]
                                g_res_list[iq] = None
                            else:
                                sp_idx = iq - n_gpu_grp
                                g_in = restore_q_host_spill_streaming(g_spills[sp_idx], consume=True)
                                g_spills[sp_idx] = None
                            extra_res_b = sum(
                                float(_g.nbytes) / float(n_dev)
                                for _g in g_res_list if _g is not None and not _g.is_deleted()
                            )
                            _solve_fresh_q(
                                q, g_in,
                                extra_gpu_held=extra_res_b,
                                release_extra_fn=_release_remaining_res if extra_res_b > 0.0 else None,
                            )
                    finally:
                        live_g_spills_ref[0] = []
                        for _g in g_res_list:
                            _safe_delete_arr(_g)
                        for sp in g_spills:
                            _safe_delete_arr(sp)
            else:
                for q in refresh_qs:
                    _solve_fresh_q(q, None)
    except Exception:
        _safe_delete_arr(gx_loc)
        if a_sharded_list is not None:
            cached_a = tuple(pcg["a_prev"].values())
            for _a in a_sharded_list:
                if _a is not None and all(_a is not _ca for _ca in cached_a):
                    _safe_delete_arr(_a)
        raise

    pcg["u_last"] = u_host.copy()
    _STATE["last_route"] = ("mesh", True)
    _STATE["last_mesh"] = dict(
        provider=chol_bk, algo="cholesky", width=1, groups=n_q,
        room=setup["room"], workspace=setup["workspace"],
        pcg_hits=pcg["hits"], pcg_refreshes=pcg["refreshes"],
        pcg_iters=pcg["pcg_iters"], ir_steps=pcg["ir_steps"],
        pcg_skipped=pcg["pcg_skipped"], l_stage_skipped=int(pcg.get("l_stage_skipped", 0)),
        gram_gpu_res_q=int(pcg.get("gram_gpu_res_q", 0)),
        trial_rejects=int(pcg.get("trial_rejects", 0)),
        real_trim_q=sum(1 for r in q_is_real if r),
        real_trim_solves=pcg["real_trim_solves"], allq_gram_passes=pcg["allq_gram_passes"],
        max_rel_res=pcg["max_rel_res"],
    )
    if dx_loc is not None:
        return j_v_acc, j_x_acc, gx_loc, a_sharded_list, normal_sum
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
    progs = _mesh_programs(mesh, left, right, int(problem.n_occ), n_log)
    rep = NamedSharding(mesh, P())
    ridge_d = device_put_process_local_cached(np.asarray(ridge, dtype=np.float64), rep)
    tile = (n_pad // px) * (n_pad // py)
    gram_bytes = (nk + 2) * ns * ns * tile * 16
    stream = gram_bytes + 2 * min(width, n_q) * tile * 16 > 0.6 * card
    gram = _gram_program(mesh, left, right, n_log, stream=stream)
    everywhere = _everywhere(mesh)
    j_parts_h = np.zeros(2, dtype=np.float64)
    gx_total = jnp.zeros_like(x) if grad else None
    parts = []
    for tg in _group_tables(t, problem, mesh, width):
        to_face, back = _face_exchange_programs(mesh, n_log, n_pad, n_rhs, int(tg["n_q"]))

        def solve(stack, rhs_b):
            return back(plan.batched(stack, to_face(everywhere(rhs_b))))

        g_face = gram(x, tg["kq"], t["idx_x"], t["idx_y"], ridge_d)
        if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"):
            g_face = _as_face(mesh)(g_face)
        q_args = (tg["kq_b"], tg["c_b"], tg["wv_b"], tg["wx_b"], ridge_d)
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


def curvature_bytes(n_dir, nk, nb, ns, n_log, n_pad, n_dev, point_sharded, n_rhs, n_left, n_right):
    """Extra complex128 working bytes per device for a block of directional solves.

    Include tangent assembly and output, replicated pair derivatives (one q
    at a time), and both sides of the padded distributed solves.
    """
    n_loc = int(n_pad) // int(n_dev) if point_sharded else int(n_log)
    orbital = int(nk) * int(nb) * int(ns) * n_loc
    pairs = int(n_rhs) * int(nk) * int(n_left) * int(n_right)
    # The direct source distributes whole k slots. A grid source can instead
    # pad the band/spin slots, before either layout packs the output points.
    raw_k = -(-int(nk) // int(n_dev)) * int(nb) * int(ns) * int(n_log)
    raw_band = -(-(int(nb) * int(ns)) // int(n_dev)) * int(nk) * int(n_log)
    pack = max(orbital, raw_k, raw_band)
    return 16.0 * int(n_dir) * (orbital + pack + 3 * pairs + 4 * n_loc * int(n_rhs))


def _evaluate(problem: RefineProblem, rows, lattice, mesh, orbitals, chunk_bytes: int, route: str, grad: bool,
              budget: float | None = None, *, stage_L: str | bool = "auto", check_residual: bool = True,
              allow_trial_reject: bool = False, directions=None, block: bool = False, reuse_gram: bool = False):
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
    nufft_weights = None
    x = x_stored = dx = None
    normal = None
    extra = 0.0
    succeeded = False
    try:
        if orbitals != "direct" and "u_grid_spill" in src:
            w_k, sigma = orbitals
            gshape = src.get("u_grid_shape") or tuple(int(v) for v in src["u_grid_cur"][1].shape[2:5])
            nufft_weights = _nufft_prepare_weights_program(
                mesh, gshape, int(w_k), float(sigma), need_grad=bool(grad))(u)
        # In the balanced owner path, share the grid read between value and gradient.
        # The retained derivatives replace x_stored and follow its existing trial cleanup.
        sampled = None
        if grad and reuse_gram and how == "owners" and directions is None:
            from . import face_grid
            sampled = face_grid.sample(src, u, n_q, mesh, orbitals, chunk_bytes, card)
        if sampled is None:
            x, x_stored = _orbitals_eval(
                src, u, n_log, int(t["n_pad"]), mesh, orbitals, int(chunk_bytes),
                point_sharded=use_chol_mesh, nufft_weights=nufft_weights)
        else:
            x, x_stored = sampled
        if directions is not None:
            from .refine_tangent import tangent_orbitals

            if not grad or (how == "mesh" and not use_chol_mesh):
                raise ValueError("GATE refine_curvature: curvature requires owners or mesh Cholesky")
            extra = curvature_bytes(
                len(directions), *x.shape[:3], n_log, t["n_pad"], mesh.devices.size, use_chol_mesh,
                np.shape(problem.couplings)[1], problem.left[1] - problem.left[0], problem.right[1] - problem.right[0])
            if extra >= card or route_verdict(n_log, n_q, mesh, how, card - extra)[2] is not None:
                raise ValueError(f"GATE refine_curvature: {extra / 1e9:.2f} GB extra per card leaves too little "
                                 f"room for {how} solves. Use --refine-descent balanced or more GPU memory.")
            dx = tangent_orbitals(problem, rows, lattice, mesh, orbitals, chunk_bytes, route, budget, directions,
                                  context=(src, u, int(t["n_pad"]), use_chol_mesh), nufft_weights=nufft_weights)
        grad_host = a_out = None
        is_sharded_a = False
        if how == "mesh":
            src_b = sum(float(v.nbytes) for v in src.values() if isinstance(v, jax.Array))
            cur_u = src.get("u_grid_cur")
            if isinstance(cur_u, tuple) and len(cur_u) >= 2 and isinstance(cur_u[1], jax.Array) and not cur_u[1].is_deleted():
                src_b += float(cur_u[1].nbytes)
            for _pv in (src.get("u_grid_pinned") or {}).values():
                if isinstance(_pv, jax.Array) and not _pv.is_deleted():
                    src_b += float(_pv.nbytes)
            _STATE["source_bytes"] = src_b / int(mesh.devices.size)
            if use_chol_mesh:
                result = _evaluate_on_mesh_cholesky(
                    problem, t, x, src, u, mesh, n_log, card, grad, orbitals, int(chunk_bytes),
                    stage_L=stage_L, check_residual=check_residual, allow_trial_reject=allow_trial_reject,
                    dx_loc=dx, curvature_held=extra, block=block)
                j_v, j_x_raw, gx_loc, a_out = result[:4]
                if dx is not None:
                    normal = result[4]
                is_sharded_a = True
                if grad:
                    grad_host = _orbitals_pull(
                        src, u, gx_loc, x_stored, n_log, mesh, orbitals, int(chunk_bytes),
                        point_sharded=True, nufft_weights=nufft_weights)
                    gx_loc.delete()
            else:
                j_v, j_x_raw, gx_rep, a_out = _evaluate_on_mesh_lu(problem, t, x, mesh, n_log, card, grad)
                if grad:
                    grad_host = _orbitals_pull(
                        src, u, gx_rep, x_stored, n_log, mesh, orbitals, int(chunk_bytes),
                        point_sharded=False, nufft_weights=nufft_weights)
                    gx_rep.delete()
        else:
            left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
            ridge = float(problem.ridge_rel)
            ridge_d = device_put_process_local_cached(np.asarray(ridge, dtype=np.float64), rep)
            px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
            nk, ns = int(x.shape[0]), int(x.shape[2])
            tile = (t["n_pad"] // px) * (t["n_pad"] // py)
            gram_bytes = (nk + 2) * ns * ns * tile * 16
            stream = gram_bytes + 2 * n_q * tile * 16 > 0.6 * (card - extra)
            if reuse_gram:
                from .face_gram import gram_owner
                g_face = gram_owner(mesh, left, right, n_log, x, t, src, ridge_d, room=card - extra, stream=stream)
            else:
                g_face = _gram_program(mesh, left, right, n_log, stream=stream)(
                    x, t["kq"], t["idx_x"], t["idx_y"], ridge_d)
            if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"):
                g_face = _as_face(mesh)(g_face)
            split_result = None
            if grad and reuse_gram and dx is None and not stream and n_q == 5:
                from .face_split import try_split

                split_result = try_split(problem, mesh, x, g_face, t, ridge_d, card, n_log)
            g_b = g_face if split_result is not None else batch_layout(g_face, mesh)
            if g_b is not g_face and not g_face.is_deleted():
                g_face.delete()
            _STATE["last_route"] = (how, bool(stream))
            q_args = (x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"], ridge_d)
            q_key = (mesh, left, right, int(problem.n_occ), n_log)
            if grad:
                if split_result is not None:
                    j_parts, gx = split_result
                elif dx is None:
                    j_parts, gx = _q_program(*q_key)(*q_args)
                else:
                    kind = "block" if block else "subspace"
                    j_parts, gx, norm = _q_program(*q_key, curvature=kind)(*q_args, dx)
                    normal = np.asarray(norm.addressable_data(0), dtype=np.float64)
                g_b.delete()
                if sampled is None:
                    grad_host = _orbitals_pull(
                        src, u, gx, x_stored, n_log, mesh, orbitals, int(chunk_bytes),
                        point_sharded=False, nufft_weights=nufft_weights)
                else:
                    grad_host = face_grid.pull(src, gx, x_stored, mesh)
                gx.delete()
            else:
                j_parts, a_out = _q_program(*q_key, grad=False)(*q_args)
                g_b.delete()
            del q_args
            jp_h = np.asarray(j_parts.addressable_data(0), dtype=np.float64)
            j_v, j_x_raw = float(jp_h[0]), float(jp_h[1])

        j_x = j_x_raw if t["no"] > 0 else 0.0
        check_values(j_v, j_x, t["norm_v"], t["norm_x"], how, allow_trial_reject=allow_trial_reject)
        result = j_v, j_x, grad_host, a_out, u, n_log, is_sharded_a, int(t["n_pad"])
        if directions is not None:
            if not np.all(np.isfinite(normal)):
                error = TrialStepRejected if allow_trial_reject else ValueError
                raise error("GATE refine_curvature: nonfinite directional normal matrix")
            result += (normal,)
        succeeded = True
        return result
    finally:
        _safe_delete_arr(dx)
        if nufft_weights is not None:
            for _wt in nufft_weights:
                _safe_delete_arr(_wt)
        if x_stored is not None and x_stored is not x:
            _safe_delete_arr(x_stored)
        _safe_delete_arr(x)
        if grad or not succeeded:
            _safe_delete_arr(u)


def check_values(j_v: float, j_x: float, norm_v: float, norm_x: float, how: str,
                 *, allow_trial_reject: bool = False) -> None:
    """Refuse ``J_v``, ``J_x`` that no correct factorization and solve return (``GATE refine_face_value``)."""
    eps = _VALUE_SLACK
    ok = np.isfinite(j_v) and np.isfinite(j_x) and -eps <= j_v <= 1.0 + eps and j_x >= -eps
    top = None
    if ok and norm_x > 0.0:
        top = (j_v + eps) * (float(norm_v) / float(norm_x)) + eps
        ok = j_x <= top
    if not ok:
        bound = "" if top is None else f" (here {top:.6g})"
        msg = (
            f"GATE refine_face_value: got J_v = {j_v!r}, J_x = {j_x!r} on the {how!r} route; want J_v between 0 "
            f"and 1 and J_x between 0 and J_v x (all pairs' weight / occupied pairs' weight){bound}: relative "
            "residuals, the occupied pairs' a part of the whole; why: the factorization or a solve returned "
            "wrong numbers; fix: the other route (--refine-face-route owners or mesh), and report it"
        )
        if allow_trial_reject:
            raise TrialStepRejected(msg)
        raise ValueError(msg)


def value_and_grad_face(problem: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                        chunk_bytes: int = 24 << 20, route: str = "auto",
                        budget: float | None = None, stage_L: str | bool = "auto",
                        check_residual: bool = True, allow_trial_reject: bool = False,
                        reuse_gram: bool = False) -> RefineValue:
    """``J``, ``J_v``, ``J_x`` and ``dJ/du (N, 3)`` at ``u = rows / lattice``; the same numbers on every rank."""
    j_v, j_x, grad, _, _, _, _, _ = _evaluate(
        problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, True, budget,
        stage_L=stage_L, check_residual=check_residual, allow_trial_reject=allow_trial_reject,
        reuse_gram=reuse_gram)
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, grad)


def value_and_grad_face_with_curvature(problem: RefineProblem, rows, lattice, directions, *, mesh, orbitals="direct",
                                       chunk_bytes: int = 24 << 20, route: str = "auto", budget: float | None = None,
                                       stage_L: str | bool = "auto", check_residual: bool = True,
                                       allow_trial_reject: bool = False):
    """Return the usual FACE value/gradient and the residual Jacobian Gram on D fractional directions.

    Supply finite directions shaped (D, N, 3). The reduced Hessian approximation
    for the scalar objective is twice the returned real D by D matrix.
    """
    directions = np.asarray(directions, dtype=np.float64)
    if directions.ndim != 3 or directions.shape[1:] != (len(rows), 3) or not len(directions):
        raise ValueError(f"GATE refine_curvature: expected (D, {len(rows)}, 3) directions")
    j_v, j_x, grad, _, _, _, _, _, normal = _evaluate(
        problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, True, budget,
        stage_L=stage_L, check_residual=check_residual, allow_trial_reject=allow_trial_reject,
        directions=directions)
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, grad), normal


def value_and_grad_face_with_blocks(problem: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                                    chunk_bytes: int = 24 << 20, route: str = "auto", budget: float | None = None,
                                    stage_L: str | bool = "auto", check_residual: bool = True,
                                    allow_trial_reject: bool = False):
    """Return the usual FACE result and local Gauss–Newton blocks in fractional coordinates."""
    directions = np.broadcast_to(np.eye(3)[:, None, :], (3, len(rows), 3))
    j_v, j_x, grad, _, _, _, _, _, normal = _evaluate(
        problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, True, budget,
        stage_L=stage_L, check_residual=check_residual, allow_trial_reject=allow_trial_reject,
        directions=directions, block=True)
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, grad), normal


def exchange_sums_face(problem: RefineProblem, exact: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                       chunk_bytes: int = 24 << 20, route: str = "auto",
                       budget: float | None = None) -> RefineValue:
    """Per-band exchange sums ``RefineValue.band_caps (n_k, L_exact, 3)`` under the fit of ``problem``."""
    if np.shape(exact.kq) != np.shape(problem.kq):
        raise ValueError(f"the exact pairs must use the q and k of the problem: kq {np.shape(exact.kq)} against "
                         f"{np.shape(problem.kq)}")
    if int(np.shape(exact.couplings)[1]) != int(np.shape(problem.couplings)[1]):
        raise ValueError(f"the exact pairs must carry the probes of the problem: {np.shape(exact.couplings)[1]} "
                         f"probes against {np.shape(problem.couplings)[1]}")
    j_v, j_x, _, a_out, u, n_log, is_sharded_a, n_pad = _evaluate(
        problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, False, budget,
        stage_L="auto", check_residual=True, allow_trial_reject=False)
    try:
        if is_sharded_a:
            band_caps = _band_caps(exact, None, u, n_log, mesh, sharded_a=a_out, n_pad=n_pad,
                                   orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=budget)
        else:
            band_caps = _band_caps(exact, a_out, u, n_log, mesh, orbitals=orbitals,
                                   chunk_bytes=int(chunk_bytes), card=budget)
    finally:
        if is_sharded_a and a_out is not None:
            for _a in a_out:
                _safe_delete_arr(_a)
        elif a_out is not None:
            _safe_delete_arr(a_out)
        _safe_delete_arr(u)
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, None, band_caps)


# ── Deterministic 2-phase continuation ([Gamma, diag-edge] @ ridge=1e-5 -> all-q @ ridge=1e-9) ───────────────────────
def select_continuation_q_subset(kq, kpts, q_weight) -> tuple[np.ndarray, np.ndarray]:
    """Select the deterministic 2-``q`` Phase A subset ``[q_gamma, q_edge]`` with weights ``[w_0, sum(w_{q>0})]``.

    Never returns ``q = Gamma`` alone (which biases head-dominated ``G = 0`` couplings); always pairs ``Gamma``
    with the highest-norm / diagonal zone-edge ``q`` deterministically across all ranks.
    """
    kq_arr = np.asarray(kq, dtype=np.int64)
    kp = np.asarray(kpts, dtype=np.float64)
    w = np.asarray(q_weight, dtype=np.float64).reshape(-1)
    n_q = int(kq_arr.shape[0])
    if n_q < 2:
        return np.arange(n_q, dtype=np.int64), w.copy()
    q_vecs = ((kp[kq_arr[:, 0]] - kp[0][None, :] + 0.5) % 1.0) - 0.5
    norms2 = np.sum(q_vecs * q_vecs, axis=1)
    q_gamma = int(np.argmin(norms2))
    best_edge = None
    best_key = None
    for q in range(n_q):
        if q == q_gamma:
            continue
        qv = q_vecs[q]
        l1 = float(np.sum(np.abs(qv)))
        score = (round(float(norms2[q]), 12), round(l1, 12), -q)
        if best_key is None or score > best_key:
            best_key = score
            best_edge = q
    assert best_edge is not None
    w0 = float(w[q_gamma])
    w_rest = float(np.sum(w) - w0)
    return np.array([q_gamma, best_edge], dtype=np.int64), np.array([w0, w_rest], dtype=np.float64)


def build_phase_a_problem(problem: RefineProblem, *, ridge_rel: float | None = None, mesh=None) -> tuple[RefineProblem, np.ndarray]:
    """Construct the 2-``q`` Phase A continuation :class:`RefineProblem` sharing ``problem.read_psi_G``."""
    idx_a, weights_a = select_continuation_q_subset(problem.kq, problem.kpts, problem.q_weight)
    kq_a = np.ascontiguousarray(np.asarray(problem.kq, dtype=np.int32)[idx_a])
    ridge_a = max(float(problem.ridge_rel), float(FACE_PHASE_A_RIDGE if ridge_rel is None else ridge_rel))
    c_raw = problem.couplings
    if isinstance(c_raw, jax.Array) and mesh is not None:
        slices = [_q_slice_on_device(c_raw, int(q), mesh) for q in idx_a]
        try:
            c_a = jnp.stack(slices, axis=0)
        finally:
            for _s in slices:
                _safe_delete_arr(_s)
    else:
        c_a = np.ascontiguousarray(np.asarray(c_raw)[idx_a])
    return problem._replace(kq=kq_a, couplings=c_a, q_weight=weights_a, ridge_rel=ridge_a), idx_a


def _release_phase_a_state(prob_a: RefineProblem | None) -> None:
    """Release Phase A's temporary ``couplings``, ``q_tables`` entry, and ``pcg_cache`` while keeping ``u_grid`` alive."""
    if prob_a is not None:
        q_tables = _STATE.get("q_tables")
        if isinstance(q_tables, dict):
            for k_qt in [k for k, ent in q_tables.items() if isinstance(ent, tuple) and ent and ent[0] is prob_a.couplings]:
                ent = q_tables.pop(k_qt, None)
                tbl = ent[2] if isinstance(ent, tuple) and len(ent) >= 3 else None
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
        if isinstance(prob_a.couplings, jax.Array):
            _safe_delete_arr(prob_a.couplings)
    pcg = _STATE.pop("pcg_cache", None)
    if isinstance(pcg, dict):
        for store_k in ("a_prev", "z_prev"):
            store = pcg.get(store_k)
            if isinstance(store, dict):
                for _v in store.values():
                    _safe_delete_arr(_v)
                store.clear()
        l_host = pcg.get("L_host")
        if isinstance(l_host, dict):
            for _v in l_host.values():
                _release_L_host_entry(_v)
            l_host.clear()
        for host_k in ("u_ref", "coup_refs"):
            if isinstance(pcg.get(host_k), dict):
                pcg[host_k].clear()


def refine_face_two_phase(
    problem: RefineProblem,
    rows,
    lattice,
    Rinv,
    tau,
    avec,
    *,
    mesh,
    fine_lattice,
    max_iters: int,
    stop: tuple[int, float],
    orbitals="direct",
    chunk_bytes: int = 24 << 20,
    route: str = "auto",
    budget: float | None = None,
    method: str = "balanced",
    multiplicity_precond: bool = True,
    accept_cap: bool = False,
    met=None,
    two_phase: bool | None = None,
    phase_a_ridge: float | None = None,
    phase_a_max_iters: int | None = None,
    phase_a_stop: tuple[int, float] | None = None,
    on_eval=None,
):
    """Run face descent with deterministic 2-phase continuation.

    When ``two_phase is None`` (automatic), activates whenever ``FACE_TWO_PHASE`` and ``n_q >= 4`` and
    ``max_iters >= 8`` (including ``3x3x1`` ``5-q`` grids).  Explicit ``two_phase=True`` enables 2-phase
    whenever ``n_q >= 3`` and ``max_iters >= 8``; explicit ``two_phase=False`` disables it.

    Phase A optimizes on ``[Gamma, diag-edge]`` weighted ``[w_0, sum(w_{q>0})]`` at ``FACE_PHASE_A_RIDGE``
    (``1e-9``), then resets L-BFGS cleanly and polishes on all IBZ ``q`` at exact ``problem.ridge_rel``,
    reusing the already-built ``u_grid`` orbital source across both phases.
    """
    from . import refine_descent as _descent

    n_q = int(np.shape(problem.kq)[0])
    if two_phase is None:
        use_2p = bool(FACE_TWO_PHASE) and n_q >= 4 and int(max_iters) >= 8
    else:
        use_2p = bool(two_phase) and n_q >= 3 and int(max_iters) >= 8
    eval_counts = {"a": 0, "b": 0}
    win_stop, rel_stop = int(stop[0]), float(stop[1])
    phase_b_state = {"near_stop": False}

    def _on_iter_b(it: int, vals, phase_cap: int | None = None) -> None:
        cap_eff = int(max_iters if phase_cap is None else phase_cap)
        recent_drop = None
        if len(vals) > win_stop and float(vals[-1 - win_stop]) > 0.0:
            recent_drop = (float(vals[-1 - win_stop]) - float(vals[-1])) / float(vals[-1 - win_stop])
        if (
            int(it) >= max(1, cap_eff - 2)
            or (recent_drop is not None and rel_stop > 0.0 and recent_drop <= 3.0 * rel_stop)
            or (met is not None and int(it) >= max(1, win_stop - 1))
        ):
            phase_b_state["near_stop"] = True

    method = str(method).lower()
    if method not in ("balanced", "block", "subspace"):
        raise ValueError(f"GATE refine_options: invalid face descent {method!r}")
    balanced = method == "balanced"

    def obj_b(trial, lat, directions=None, *, block=False):
        t_e = time.perf_counter()
        eval_counts["b"] += 1
        n_b = eval_counts["b"]
        stage_l_b = True if (n_b == 1 or phase_b_state["near_stop"]) else "auto"
        kwargs = dict(
            mesh=mesh, orbitals=orbitals,
            chunk_bytes=int(chunk_bytes), route=route, budget=budget,
            stage_L=stage_l_b, check_residual=(n_b == 1), allow_trial_reject=(n_b > 1),
        )
        if block:
            out, normal = value_and_grad_face_with_blocks(problem, trial, lat, **kwargs)
        elif directions is None:
            out = value_and_grad_face(problem, trial, lat, reuse_gram=balanced, **kwargs)
        else:
            out, normal = value_and_grad_face_with_curvature(problem, trial, lat, directions, **kwargs)
        if on_eval is not None:
            on_eval("b", trial, out, time.perf_counter() - t_e)
        if block or directions is not None:
            return out.value, out.grad, normal
        return out.value, out.grad

    descend = _descent.refine_points_face
    descend_kw = {}
    if method == "subspace":
        descend_kw["curvature_objective"] = obj_b
    elif method == "block":
        descend_kw["block_objective"] = lambda trial, lat: obj_b(trial, lat, block=True)

    if not use_2p:
        res = descend(
            obj_b, rows, lattice, Rinv, tau, avec,
            fine_lattice=fine_lattice, max_iters=int(max_iters), stop=stop,
            multiplicity_precond=multiplicity_precond, accept_cap=accept_cap, met=met,
            on_iter=_on_iter_b, **descend_kw,
        )
        _STATE["last_two_phase"] = dict(used=False, n_q=n_q, evals_a=0, evals_b=eval_counts["b"])
        return res

    prob_a, idx_a = build_phase_a_problem(problem, ridge_rel=phase_a_ridge, mesh=mesh)

    def obj_a(trial, lat):
        t_e = time.perf_counter()
        eval_counts["a"] += 1
        n_a = eval_counts["a"]
        out = value_and_grad_face(
            prob_a, trial, lat, mesh=mesh, orbitals=orbitals,
            chunk_bytes=int(chunk_bytes), route=route, budget=budget,
            stage_L=False, check_residual=(n_a == 1), allow_trial_reject=(n_a > 1), reuse_gram=balanced,
        )
        if on_eval is not None:
            on_eval("a", trial, out, time.perf_counter() - t_e)
        return out.value, out.grad

    switched = {"done": False}

    def _on_switch():
        if not switched["done"]:
            switched["done"] = True
            _release_phase_a_state(prob_a)

    try:
        res = descend(
            obj_b, rows, lattice, Rinv, tau, avec,
            fine_lattice=fine_lattice, max_iters=int(max_iters), stop=stop,
            multiplicity_precond=multiplicity_precond, accept_cap=accept_cap, met=met,
            phase_a_objective=obj_a, phase_a_max_iters=phase_a_max_iters,
            phase_a_stop=phase_a_stop, on_phase_switch=_on_switch,
            on_iter=_on_iter_b, **descend_kw,
        )
    finally:
        _on_switch()

    _STATE["last_two_phase"] = dict(
        used=True, n_q=n_q, q_subset=tuple(int(x) for x in idx_a),
        ridge_a=float(prob_a.ridge_rel), ridge_b=float(problem.ridge_rel),
        evals_a=eval_counts["a"], evals_b=eval_counts["b"],
    )
    return res
