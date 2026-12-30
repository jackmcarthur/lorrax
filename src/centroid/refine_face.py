"""The face step: Coulomb objective & analytic Wirtinger gradient on the 2D device mesh.

Clean-room strangler architecture built around:
* Static up-front planning (:class:`FacePlan` / :func:`plan_face`) with at most one stage-entry
  allocator room read and one pre-spill-anchored host RAM snapshot (``min(pre_spill, live + u_grid)``),
  and zero live ``memory.room()`` or ``MemAvailable`` probes inside ``for q`` / ``for slot`` loops.
* Explicit lifecycle ownership (:class:`FaceRuntime`) with :func:`release` and :func:`clear_refine_face_caches`.
* Unified 3-mode orbital engine (``direct``, ``nufft_resident``, ``nufft_streamed``) shared by descent
  and streamed exact-band validation (:func:`exchange_sums_face`).
* Unified subtiled all-q TRS Gram, distributed Cholesky + recycled FP32 ``L_host`` PCG/IR, and lean LU fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding
import numpy as np

from common.collectives import (
    _parallel_copy_2d, agree_io_error, agreed_card_bytes, agreed_host_ram_bytes,
    allocate_q_host_spill, device_put_process_local, device_put_process_local_cached,
    is_host_spill, is_q_spill, ordered_psum, put_local_device_shards, q_host_spill_nbytes,
    release_host_spill, restore_q_host_spill_streaming, slice_host_spill, to_transpose_partner,
    write_q_host_slice, write_q_host_subtile,
)
from common.log import get_logger
from . import es_nufft as _en, face_gram as _face_gram, face_grid as _face_grid, face_split as _face_split
from .face_gram import _BoundScalarJit, _apply_trs_pair_mat, _gram_program, _trace_g, _trs_gram_schedule
from .face_grid import (
    _PROGRAMS, _agreed_sum_2d, _agreed_sum_small, _allocator_room, _apply_vertex_pair_flat,
    _apply_vertex_right, _extract_trs_k_meta, _face_room_bytes, _kb_grid_layout,
    _owners_matrix_bytes, _padded_extent, _q_vertex_host, _safe_delete_arr, _trs_expand_x,
    _trs_fold_gx,
)
from .face_split import (
    _CONTRACTION_TILE_BYTES, _analytic_grad_one_q, _contraction_tile_bytes, _forms, _m_tile_size,
    _occupied_mask, _rhs, _solve_owner_q, _trim_q_mask,
)
from .refine_descent import TrialStepRejected
from .refine_probes import RefineProblem, RefineValue, _g_bounds_from_miller, _rank_hbm_budget_bytes
from .refine_sketch import _grid_slot_update_program

log = get_logger(__name__)

# ── Module knobs & runtime state ──────────────────────────────────────────────────────────────────────────────────────
_STATE, _PROVIDERS, _CARD, _LOCAL_DEV_MAX, _OBJ_TAG = {}, {}, {}, {}, [0]

MESH_SOLVER, MESH_FACE_FRACTION, MESH_FACE_COPIES, MESH_CHOL_COPIES = "distributed", 0.5, 3, 2
_MAX_SOURCES = _MAX_Q_TABLES = 2
_GRID_BUILD_BYTES, _EXACT_GRID_TILE_BYTES, _EXACT_NUFFT_MIN_PW, _EXACT_DEFAULT_NUFFT = 2 << 30, 3 << 30, 512, (6, 1.5)
_CAPS_TILE_BYTES, _DEFAULT_EXACT_PHASE_BYTES, _SUBTILE_BYTES, _HOST_STAGE_BYTES, _GRAM_PANEL_CAP_BYTES = 256 << 20, 512 << 20, 128 << 20, 256 << 20, 2 << 30
_EXACT_PHASE_BYTES = _DEFAULT_EXACT_PHASE_BYTES
_PCG_RTOL, _PCG_XTOL, _PCG_RTOL_FLOOR, _PCG_FREEZE_TOL = 1e-11, 1e-10, 1e-13, 1e-14
_PCG_MAX_RESTARTS, _PCG_MAX_ITERS, _PCG_MAX_DISP = 2, 40, 1e-3
_PCG_HOST_FRACTION, _GRAM_HOST_FRACTION, _UNIFIED_HOST_FRACTION, _U_GRID_RESIDENT_FRACTION, _VALUE_SLACK = 0.45, 0.35, 0.55, 0.25, 1e-6
FACE_MESH_SOLVER, FACE_PCG_RECYCLE, FACE_EXACT_ORBITALS, FACE_U_GRID_STREAM = "auto", None, "auto", None
FACE_L_HOST_FP32 = FACE_REAL_TRIM_Q = FACE_GRAM_ALL_Q = FACE_GRAM_GPU_RESIDENT = FACE_TWO_PHASE = True
FACE_PHASE_A_RIDGE = 1e-9
_DEFAULT_RANK_HBM_BUDGET_BYTES = _rank_hbm_budget_bytes

def _next_tag() -> int:
    _OBJ_TAG[0] += 1; return _OBJ_TAG[0]

def _dev_key(dev) -> tuple[str, int]:
    return ("default", 0) if dev is None else (str(getattr(dev, "platform", "dev")), int(getattr(dev, "id", 0)))

def _cached(key, build):
    if key not in _PROGRAMS:
        _PROGRAMS[key] = build()
    return _PROGRAMS[key]

def _rep_put(mesh, val, dtype=None):
    return device_put_process_local_cached(np.asarray(val, dtype=dtype) if dtype is not None else np.asarray(val), NamedSharding(mesh, P()))

def _del_all(*objs) -> None:
    for o in objs:
        _safe_delete_arr(o)

class _BoundArgsJit:
    """Thin callable wrapping one cached JIT with optional inserted fixed scalars & trailing defaults."""
    def __init__(self, fn, mesh, *, insert_at=(), trailing=(), n_base_args: int = 0):
        self._jit, self._mesh, self._ins, self._trail, self._n_base = fn, mesh, insert_at, trailing, int(n_base_args)
    def _expand(self, args, abstract: bool):
        rep, out = NamedSharding(self._mesh, P()), list(args)
        mk = (lambda dt, v: jax.ShapeDtypeStruct((), jnp.dtype(dt), sharding=rep) if abstract else device_put_process_local_cached(np.asarray(v, dtype=dt), rep))
        for pos, dt, v in self._ins:
            out.insert(int(pos), mk(dt, v))
        for dt, v in self._trail[max(0, len(args) - self._n_base):]:
            out.append(mk(dt, v))
        return tuple(out)
    def __call__(self, *args): return self._jit(*self._expand(args, False))
    def lower(self, *args, **kwargs): return self._jit.lower(*self._expand(args, True), **kwargs)
    def _cache_size(self) -> int: return self._jit._cache_size()

# ── Explicit FaceRuntime lifecycle manager ────────────────────────────────────────────────────────────────────────────
def _drop_tree(obj, *, skip_obj=None) -> None:
    if obj is None or obj is skip_obj:
        return
    if is_host_spill(obj):
        release_host_spill(obj)
    elif isinstance(obj, jax.Array):
        _safe_delete_arr(obj)
    elif isinstance(obj, dict):
        for k, v in list(obj.items()):
            if k != "kq_ref":
                _drop_tree(v, skip_obj=skip_obj)
        obj.clear()
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _drop_tree(v, skip_obj=skip_obj)
        if isinstance(obj, list):
            obj.clear()

class FaceRuntime:
    """Explicit owner of FACE device tables, orbital sources, host ``L_q`` spills, and provider cache."""
    def __init__(self, state: dict, providers: dict, card_cache: dict, local_dev_max: dict) -> None:
        self.state, self.providers, self.card_cache, self.local_dev_max = state, providers, card_cache, local_dev_max
    @staticmethod
    def release_orbital_source_entry(src) -> None:
        if isinstance(src, dict):
            cur = src.get("u_grid_cur")
            if isinstance(cur, tuple) and len(cur) >= 2:
                _safe_delete_arr(cur[1])
            src["u_grid_cur"] = None
            _drop_tree(src.get("u_grid_pinned")); _drop_tree(src.get("slot_kpts_list")); _del_all(*src.values())
    @staticmethod
    def release_q_table_entry(entry) -> None:
        if isinstance(entry, tuple) and len(entry) >= 3 and isinstance(entry[2], dict):
            _drop_tree(entry[2], skip_obj=entry[0])
    @staticmethod
    def release_pcg_cache(pcg) -> None:
        if isinstance(pcg, dict):
            for k in ("a_prev", "z_prev", "L_host", "u_ref"):
                _drop_tree(pcg.get(k))
            if isinstance(pcg.get("coup_refs"), dict):
                pcg["coup_refs"].clear()
    def release(self) -> None:
        self.release_pcg_cache(self.state.get("pcg_cache"))
        for src in (self.state.get("sources") or {}).values():
            self.release_orbital_source_entry(src)
        for ent in (self.state.get("q_tables") or {}).values():
            self.release_q_table_entry(ent)
        self.state.clear()
    def clear_all(self) -> None:
        self.release(); _PROGRAMS.clear(); self.providers.clear(); self.card_cache.clear(); self.local_dev_max.clear()

_RUNTIME = FaceRuntime(_STATE, _PROVIDERS, _CARD, _LOCAL_DEV_MAX)
_release_L_host_entry = _drop_tree
_release_orbital_source_entry = FaceRuntime.release_orbital_source_entry
_release_q_table_entry = FaceRuntime.release_q_table_entry
def release() -> None:
    _RUNTIME.release()

def clear_refine_face_caches() -> None:
    _RUNTIME.clear_all()

# ── Agreed hardware budgets, solver resolution & static FacePlan ─────────────────────────────────────────────────────
def _local_mesh_dev_count(mesh) -> int:
    return max(1, sum(1 for d in mesh.devices.flat if d.process_index == jax.process_index()))

def _agreed_max_local_devices(mesh) -> int:
    if mesh not in _LOCAL_DEV_MAX:
        from common.collectives import all_gather_processes
        mine = _local_mesh_dev_count(mesh)
        _LOCAL_DEV_MAX[mesh] = max(1, int(np.max(all_gather_processes(np.array([mine], dtype=np.int64))))) if int(jax.process_count()) > 1 else mine
    return int(_LOCAL_DEV_MAX[mesh])

def card_bytes(mesh, limit: float | None = None) -> float:
    if limit:
        return float(limit)
    if mesh not in _CARD:
        from common.collectives import all_gather_processes
        from lxkit import memory as _lx_mem
        val = 0.0
        if _rank_hbm_budget_bytes is _DEFAULT_RANK_HBM_BUDGET_BYTES and "budget" in _lx_mem.run():
            try:
                val = float(agreed_card_bytes(mesh))
            except (RuntimeError, ValueError, TypeError) as exc:
                log.debug("card_bytes: agreed_card_bytes fallback (%s)", exc)
        if val <= 0.0:
            val = float(np.min(np.asarray(all_gather_processes(np.array([float(_rank_hbm_budget_bytes(mesh))], dtype=np.float64)), dtype=np.float64)))
        _CARD[mesh] = val
    return _CARD[mesh]

def _default_ranks_per_node(mesh) -> int:
    from distrib_la import mesh_platform
    from lxkit import leg_for_platform
    try: leg = leg_for_platform(mesh_platform(mesh))
    except (RuntimeError, ValueError, AttributeError): leg = leg_for_platform("cpu")
    try: loc = int(jax.local_device_count())
    except (RuntimeError, ValueError): loc = 0
    base = int(leg.node_devices) if leg.accelerator else 4
    est = (max(loc, base) if loc > 1 else base) if leg.accelerator else (loc if loc > 1 else base)
    return max(1, min(int(est), max(1, int(jax.process_count()))))

def _host_ram_per_rank_bytes(mesh) -> float:
    from common.gpu_utils import host_bytes_per_process
    p = float(host_bytes_per_process(1.0))
    return (16e9 if (not math.isfinite(p) or p >= 1e20) else max(0.0, p)) / float(_local_mesh_dev_count(mesh))

def _host_ram_per_process_bytes(mesh) -> float:
    return max(0.0, float(_host_ram_per_rank_bytes(mesh)) * float(_local_mesh_dev_count(mesh)))

def _u_grid_spill_process_bytes(src: dict) -> float:
    sp = src.get("u_grid_spill"); return float(q_host_spill_nbytes(sp)) if is_q_spill(sp) else 0.0

def _plan_mesh_cholesky(mesh, provider_name: str | None):
    from distrib_la import plan_cholesky_face
    return plan_cholesky_face(
        mesh, solver_mode=FACE_MESH_SOLVER, mesh_solver=MESH_SOLVER,
        provider_name=provider_name,
    )

def _resolve_mesh_cholesky_backend(mesh, provider_name: str | None) -> str | None:
    chol_plan = _plan_mesh_cholesky(mesh, provider_name)
    return None if chol_plan is None else chol_plan.backend

def _use_mesh_cholesky(mesh, provider_name: str | None) -> bool:
    return _resolve_mesh_cholesky_backend(mesh, provider_name) is not None

def _pcg_recycle_enabled(n_pad: int, use_chol: bool) -> bool:
    return bool(use_chol) and (bool(FACE_PCG_RECYCLE) if FACE_PCG_RECYCLE is not None else int(n_pad) >= 1024)

def grid_bytes_per_device(n_k: int, n_channels: int, g_bounds, n_dev: int, w: int, sigma: float) -> int:
    _, ch_loc, _, n_slots = _kb_grid_layout(int(n_k), int(n_channels), max(1, int(n_dev)))
    return (n_slots // max(1, int(n_dev))) * _en.nufft_grid_bytes(ch_loc, g_bounds, w=int(w), sigma=float(sigma))

def device_matrix_fits(n_pad: int, card: float, fraction: float = 0.5, copies: int = 4, *, n_q: int = 1, ranks: int = 1) -> bool:
    return (_owners_matrix_bytes(n_pad, n_q, ranks, copies=copies) if int(n_q) > 1 else copies * 16 * int(n_pad) ** 2) <= fraction * float(card)

def mesh_group_width(n_pad: int, n_q: int, ranks: int, card: float, *, cholesky: bool = False) -> int:
    fit = int(max(0, min(int(n_q), (MESH_FACE_FRACTION * float(card)) // ((MESH_CHOL_COPIES if cholesky else MESH_FACE_COPIES) * (16.0 * int(n_pad) ** 2 / max(1, int(ranks)))))))
    return min(1, fit) if cholesky else fit

def mesh_provider(mesh, n_pad: int):
    from distrib_la import resolve_backend
    key = (mesh, int(n_pad), MESH_SOLVER)
    if key not in _PROVIDERS:
        if MESH_SOLVER == "native2d_chol":
            _PROVIDERS[key] = ("native2d", None)
        else:
            try:
                name = str(resolve_backend("solve_lu", MESH_SOLVER, mesh, n=int(n_pad), size_route=False))
                _PROVIDERS[key] = ((name, None) if name != "native" else (None, "it resolves to the per-device solve, which is the owners' route"))
            except (ValueError, RuntimeError) as err:
                _PROVIDERS[key] = (None, " ".join(str(err).split())[:170])
    return _PROVIDERS[key]

def _provider_contexts(mesh) -> float:
    from distrib_la import lu_context_layouts, mesh_platform, supports_donated_distributed_la
    from lxkit import memory
    plat = mesh_platform(mesh)
    if not supports_donated_distributed_la(plat, "cholesky"):
        layouts = lu_context_layouts(plat, cholesky=True)
        return 0.0 if layouts <= 0 else float(memory.contexts(layouts=layouts).fixed)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    name = mesh_provider(mesh, px * py)[0] if hasattr(mesh, "devices") else ("distributed" if MESH_SOLVER == "distributed" else MESH_SOLVER)
    use_chol = bool(px == py and _use_mesh_cholesky(mesh, name))
    layouts = lu_context_layouts(plat, cholesky=use_chol)
    return 0.0 if layouts <= 0 else float(memory.contexts(layouts=layouts).fixed)

def mesh_workspace_bytes(mesh, n_pad: int, room=None, *, cholesky: bool | None = None) -> float:
    from distrib_la import (
        cholesky_workspace_bytes,
        lu_workspace_model,
        mesh_platform,
        supports_donated_distributed_la,
    )
    from lxkit import leg_for_platform
    plat = mesh_platform(mesh)
    leg = leg_for_platform(plat)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    use_chol = bool(cholesky) if cholesky is not None else (_use_mesh_cholesky(mesh, mesh_provider(mesh, n_pad)[0]) if hasattr(mesh, "devices") else False)
    has_dist_chol = supports_donated_distributed_la(plat, "cholesky")
    if use_chol and (px == py or (leg.accelerator and not has_dist_chol)):
        return float(cholesky_workspace_bytes(mesh, int(n_pad))) if leg.accelerator else 0.0
    if not has_dist_chol:
        return 0.0
    if room is not None:
        return float(lu_workspace_model(int(n_pad), px, py, 16, int(room), platform=plat).at(px * py))
    try:
        return float(lu_workspace_model(int(n_pad), px, py, 16, 0, platform=plat).at(px * py))
    except ValueError:
        return float(lu_workspace_model(int(n_pad), px, py, 16, 1 << 62, platform=plat).at(px * py))

def _mesh_ws_room(mesh, n_pad: int, card: float, held: float, width: int, use_chol: bool, *, entry_room: int | None = None, bucket: bool = False):
    from lxkit import memory as _lx_mem
    tile = 16.0 * int(n_pad) ** 2 / int(mesh.devices.size)
    rm = max(0, int(float(card) - float(held) - _provider_contexts(mesh) - (tile if use_chol else max(0, MESH_FACE_COPIES * width - 2) * tile)))
    if bucket:
        alloc = _allocator_room() if entry_room is None else entry_room
        rm = _lx_mem.bucket(rm if alloc is None else min(rm, int(alloc)), step=256 << 20)
    try:
        ws = float(mesh_workspace_bytes(mesh, n_pad, rm, cholesky=use_chol))
        return rm, ws, (f"solver workspace ({ws / 1e9:.1f} GB) exceeds remaining card room ({rm / 1e9:.1f} GB)" if ws > rm else None)
    except (ValueError, RuntimeError) as err:
        return rm, 0.0, " ".join(str(err).split())[:400]

def route_verdict(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None):
    if route not in ("auto", "owners", "mesh"):
        raise ValueError(f"face route must be auto, owners or mesh; got {route!r}")
    card_v, ranks, np_o = card_bytes(mesh, card), int(mesh.devices.size), _padded_extent(n_points, mesh, for_mesh=False)
    fits = device_matrix_fits(np_o, card_v, copies=4, n_q=n_q, ranks=ranks)
    small = f"a pair Gram of {np_o} points with its factor and working copies ({_owners_matrix_bytes(np_o, n_q, ranks) / 1e9:.1f} GB across {int(n_q)} q) does not fit half of a q owner's card ({card_v / 1e9:.1f} GB)"
    if route == "owners" or (route == "auto" and fits):
        return "owners", 0, (None if fits else small)
    np_m = _padded_extent(n_points, mesh, for_mesh=True)
    name, why = mesh_provider(mesh, np_m)
    if name is None:
        only = f"distrib_la's distributed solve_lu does not resolve on this mesh ({why}): the q owners are the only route here"
        return ("owners", 0, f"{small}, and {only}") if route == "auto" else ("mesh", 0, only)
    use_chol = _use_mesh_cholesky(mesh, name)
    n_pad, copies = (np_m if use_chol else np_o), (MESH_CHOL_COPIES if use_chol else MESH_FACE_COPIES)
    width = mesh_group_width(n_pad, n_q, ranks, card_v, cholesky=use_chol)
    if width < 1:
        return "mesh", 0, f"one pair Gram of {n_pad} points on the face of {ranks} devices, with the working copies of a solve ({copies * 16 * n_pad ** 2 / ranks / 1e9:.1f} GB per device), does not fit {MESH_FACE_FRACTION:.0%} of a card ({card_v / 1e9:.1f} GB)"
    _, _, ws_err = _mesh_ws_room(mesh, n_pad, card_v, 0.0, width, use_chol)
    return ("mesh", 0, ws_err) if ws_err is not None else ("mesh", width, None)

def factor_route(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None) -> str:
    return route_verdict(n_points, n_q, mesh, route, card)[0]

def route_text(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None) -> str:
    how, width, refusal = route_verdict(n_points, n_q, mesh, route, card)
    head = "  [refine] factorization: "
    if refusal is not None:
        return head + f"NOT possible on the {'q owners' if how == 'owners' else 'whole mesh'}: {refusal}"
    asked = "" if route == "auto" else f" (--refine-face-route {route})"
    if how == "owners":
        return head + "by the q owners, one Cholesky and two solves per q" + asked + ("" if route != "auto" else ": a pair Gram with its factor and working copies fits an owner")
    np_m = _padded_extent(n_points, mesh, for_mesh=True)
    name, _ = mesh_provider(mesh, np_m)
    chol_plan, auto_w = _plan_mesh_cholesky(mesh, name), ("" if route != "auto" else ": a pair Gram with its working copies does not fit a q owner")
    if chol_plan is not None:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        blk = chol_plan.describe_block(np_m, px, py)
        return head + f"by the whole mesh, 1-q distributed Cholesky + 2x potrs (distrib_la {chol_plan.backend}, N_pad={np_m}{blk}{' + recycled-L PCG' if _pcg_recycle_enabled(np_m, True) else ''}){asked}{auto_w}; {int(n_q)} q streamed 1 at a time"
    g = -(-int(n_q) // width)
    return head + f"by the whole mesh, two LU solves per q (distrib_la solve_lu: {name}){asked}{auto_w}; {int(n_q)} q in {g} group{'s' if g != 1 else ''} of at most {width}"

@dataclass(frozen=True)
class FacePlan:
    """Immutable up-front execution & memory plan for one FACE evaluation."""
    tier: Literal["owners", "mesh_resident", "mesh_streamed", "mesh_lu"]
    route: Literal["owners", "mesh"]
    n_log: int; n_pad: int; n_q: int; n_k: int; n_k_stored: int; n_sketch: int; n_s: int; n_vertices: int; n_rhs: int
    card_bytes: float; entry_room_bytes: int | None; total_host_ram_bytes: float; host_ram_proc_bytes: float
    u_grid_host_bytes_proc: float; n_local_dev: int
    orbital_tier: Literal["direct", "nufft_resident", "nufft_streamed"]; k_pinned_slots: int
    solver_backend: str; use_cholesky: bool; use_transposed: bool; use_real_trim: bool; pcg_enabled: bool
    owners_stream_gram: bool; q_group_width: int; n_gpu_res_grams: int; max_cached_L_q: int
    gram_subtile_n: tuple[int, int]; gram_k_blk: int; exact_orbital_mode: str | tuple[int, float]; exact_band_tile: int
    est_device_bytes: float; est_host_bytes: float; refusal: str | None

def _resolve_exact_orbitals(orbitals, n_g: int, *, point_sharded: bool):
    if FACE_EXACT_ORBITALS != "auto":
        return "direct" if FACE_EXACT_ORBITALS == "direct" else (int(FACE_EXACT_ORBITALS[0]), float(FACE_EXACT_ORBITALS[1]))
    if orbitals != "direct" and (point_sharded or int(n_g) >= _EXACT_NUFFT_MIN_PW):
        return (int(orbitals[0]), float(orbitals[1]))
    return _EXACT_DEFAULT_NUFFT if (orbitals == "direct" and int(n_g) >= _EXACT_NUFFT_MIN_PW) else "direct"

def _exact_nufft_band_step(nk_s: int, nb_max: int, ns: int, g_bounds, n_dev: int, w: int, sigma: float, card_v: float) -> int:
    cap, n_blk = min(float(_EXACT_GRID_TILE_BYTES), 0.25 * float(card_v)), max(1, int(n_dev) // math.gcd(max(1, int(nk_s)), max(1, int(n_dev))))
    best = next((c for c in range(max(1, min(int(nb_max), 64)), 0, -1) if grid_bytes_per_device(nk_s, c * int(ns), g_bounds, n_dev, w, sigma) <= cap), 0)
    if best <= 0:
        return 0
    step = max(1, n_blk // math.gcd(n_blk, max(1, int(ns))))
    return int((best // step) * step if (best // step) * step >= max(1, best // 2) else best)

def _effective_host_ram_proc(mesh, *, pre_spill_ram: float | None = None, u_grid_proc: float = 0.0) -> float:
    live = _host_ram_per_process_bytes(mesh)
    return max(0.0, min(float(pre_spill_ram), live + float(u_grid_proc))) if pre_spill_ram is not None else live

def _reader_nb_ns(reader):
    sh = getattr(reader, "psi_shape", None)
    if sh is not None:
        return int(sh[0]), int(sh[1]), None
    arr = np.asarray(reader(0), dtype=np.complex128); return int(arr.shape[0]), int(arr.shape[1]), arr

def _fit_budget(weights, cap_b: float) -> int:
    acc, cnt = 0.0, 0
    for wb in weights:
        if acc + wb <= cap_b:
            acc += wb; cnt += 1
        else:
            break
    return cnt

def plan_face(problem: RefineProblem, n_log: int, mesh, *, orbitals="direct", route: str = "auto",
              budget: float | None = None, src: dict | None = None, entry_room: int | None = None,
              probe_host_ram: bool = False) -> FacePlan:
    """Compute a frozen :class:`FacePlan` ONCE at evaluation entry (zero mid-loop room/RAM probes)."""
    n_log_i, n_q, n_rhs, kpts_h = int(n_log), int(np.shape(problem.kq)[0]), int(np.shape(problem.couplings)[1]), np.asarray(problem.kpts, dtype=np.float64)
    nk, n_g, px, py = len(kpts_h), int(np.shape(problem.live)[1]), int(mesh.shape["x"]), int(mesh.shape["y"])
    n_dev, card = px * py, card_bytes(mesh, budget)
    how, width_v, refusal = route_verdict(n_log_i, n_q, mesh, route, card)
    nb, ns, nk_s = (int(src["nb"]), int(src["ns"]), int(src["nk_stored"])) if src is not None else (*_reader_nb_ns(problem.read_psi_G)[:2], len(_extract_trs_k_meta(problem.read_psi_G, nk)[0]))
    name_m = mesh_provider(mesh, _padded_extent(n_log_i, mesh, for_mesh=True))[0] if (how == "mesh" and refusal is None) else None
    chol_plan = _plan_mesh_cholesky(mesh, name_m) if how == "mesh" else None
    chol_bk = None if chol_plan is None else chol_plan.backend
    use_chol = (how == "mesh") and (chol_bk is not None)
    n_pad = _padded_extent(n_log_i, mesh, for_mesh=use_chol); pcg_on = _pcg_recycle_enabled(n_pad, use_chol)
    orb_tier: Literal["direct", "nufft_resident", "nufft_streamed"] = (
        "direct" if orbitals == "direct" else (("nufft_streamed" if "u_grid_spill" in src else "nufft_resident") if src is not None else ("nufft_streamed" if FACE_U_GRID_STREAM is True else "nufft_resident")))
    n_loc = _agreed_max_local_devices(mesh)
    u_proc = (float(n_loc) * float(src["u_grid_host_bytes"]) if (src is not None and "u_grid_host_bytes" in src) else (_u_grid_spill_process_bytes(src) if src is not None else 0.0))
    from lxkit import memory as _lx_mem
    room_now, tot_host = (_allocator_room() if entry_room is None else entry_room), 0.0
    if "budget" in _lx_mem.run():
        try: tot_host = float(agreed_host_ram_bytes(mesh))
        except (RuntimeError, ValueError, TypeError): tot_host = 0.0
    h_proc = _effective_host_ram_proc(mesh, pre_spill_ram=(src.get("pre_spill_host_ram_proc") if src else None), u_grid_proc=u_proc) if probe_host_ram else 0.0
    li, lj = n_pad // px, n_pad // py; tile_b = 16.0 * float(li * lj)
    (ns_i, kb_i), (ns_j, kb_j) = _subtile_plan_allq(li, ns, nk_s, max(1, n_q), room_bytes=room_now), _subtile_plan_allq(lj, ns, nk_s, max(1, n_q), room_bytes=room_now)
    n_gpu_res = max(1, min(n_q, int(((0.5 * float(room_now)) if (room_now and room_now > 0) else (0.4 * card)) // max(1.0, tile_b)))) if (use_chol and FACE_GRAM_GPU_RESIDENT) else 1
    l_tp = (8.0 if FACE_L_HOST_FP32 else 16.0) * float(n_pad * n_pad) * float(n_loc) / float(n_dev)
    max_L = min(n_q, int(max(0.0, _UNIFIED_HOST_FRACTION * h_proc - u_proc) // max(1.0, l_tp))) if (use_chol and pcg_on and h_proc > 0.0) else 0
    q_width = max(1, int(width_v)) if (how == "mesh" and not use_chol) else 1
    tier, est_dev, solver_bk = (
        ("owners", _owners_matrix_bytes(n_pad, n_q, n_dev), "owners_chol") if how == "owners" else
        (("mesh_streamed" if (orb_tier == "nufft_streamed" or n_gpu_res < n_q) else "mesh_resident", 2.0 * tile_b + 32.0 * float(nk * nb * ns * n_pad) / float(n_dev), str(chol_bk))
         if use_chol else ("mesh_lu", float(MESH_FACE_COPIES) * float(q_width) * tile_b, str(name_m or "solve_lu"))))
    return FacePlan(
        tier=tier, route=how, n_log=n_log_i, n_pad=n_pad, n_q=n_q, n_k=nk, n_k_stored=nk_s, n_sketch=nb, n_s=ns,
        n_vertices=max(1, len(np.unique(_q_vertex_host(problem)))), n_rhs=n_rhs, card_bytes=float(card),
        entry_room_bytes=None if room_now is None else int(room_now), total_host_ram_bytes=tot_host, host_ram_proc_bytes=float(h_proc),
        u_grid_host_bytes_proc=float(u_proc), n_local_dev=n_loc, orbital_tier=orb_tier, k_pinned_slots=int(src.get("u_grid_k_pinned", 0)) if src else 0,
        solver_backend=solver_bk, use_cholesky=use_chol, use_transposed=bool(chol_plan is not None and chol_plan.supports_transposed),
        use_real_trim=bool(FACE_REAL_TRIM_Q and np.any(_trim_q_mask(np.asarray(problem.kq, dtype=np.int32), kpts_h))),
        pcg_enabled=pcg_on, owners_stream_gram=((nk + 2) * ns * ns * tile_b + 2.0 * n_q * tile_b) > 0.6 * card,
        q_group_width=q_width, n_gpu_res_grams=n_gpu_res, max_cached_L_q=max_L, gram_subtile_n=(int(ns_i), int(ns_j)),
        gram_k_blk=int(min(kb_i, kb_j)), exact_orbital_mode=_resolve_exact_orbitals(orbitals, n_g, point_sharded=use_chol),
        exact_band_tile=64, est_device_bytes=float(est_dev), est_host_bytes=float(u_proc + max_L * l_tp), refusal=refusal)


# ── Zone 1: Unified 3-mode orbital engine (direct PW, resident NUFFT, streamed NUFFT) & exact eval ───────────────────
def _everywhere(mesh):
    return _cached(("everywhere", mesh), lambda: jax.jit(lambda a: a, out_shardings=NamedSharding(mesh, P())))

def _trs_program(mesh, point_sharded: bool, nk_s: int | None = None):
    sp = P(None, None, None, tuple(mesh.axis_names)) if point_sharded else P()
    fn = _trs_expand_x if nk_s is None else (lambda g, p, c: _trs_fold_gx(g, p, c, int(nk_s)))
    return _cached(("trs_expand" if nk_s is None else "trs_fold", mesh, nk_s, bool(point_sharded)),
                   lambda: jax.jit(shard_map(fn, mesh=mesh, in_specs=(sp, P(), P()), out_specs=sp, check_vma=False)))

def _l_shard_update_dev(dev=None):
    return _cached(("l_shard_upd_dev", _dev_key(dev)), lambda: jax.jit(
        lambda d, s, r0: lax.dynamic_update_slice(d, s.astype(d.dtype) if s.dtype != d.dtype else s, (0, r0, 0)), donate_argnums=(0,)))

def _l_shard_slice_dev(dev, slice_rows: int, out_dtype=None):
    sr, j_dt = int(slice_rows), (None if out_dtype is None else jnp.dtype(out_dtype))
    return _cached(("l_shard_slice_dev", _dev_key(dev), sr, None if out_dtype is None else str(np.dtype(out_dtype))), lambda: jax.jit(
        lambda s, r0: (lambda t: t.astype(j_dt) if (j_dt is not None and t.dtype != j_dt) else t)(lax.dynamic_slice(s, (0, r0, 0), (s.shape[0], sr, s.shape[2])))))

def _l_shard_cast_dev(dev, out_dtype):
    j_dt = jnp.dtype(out_dtype)
    return _cached(("l_shard_cast_dev", _dev_key(dev), str(np.dtype(out_dtype))), lambda: jax.jit(lambda x: x.astype(j_dt)))

def _band_slice_update_dev(dev=None):
    return _cached(("band_slice_upd_dev", _dev_key(dev)), lambda: jax.jit(
        lambda d, s, b0: lax.dynamic_update_slice(d, s, (b0, 0, 0)), donate_argnums=(0,)))

def _expand_slot0_dev(dev=None):
    return _cached(("expand_slot0_dev", _dev_key(dev)), lambda: jax.jit(lambda x: x[None], donate_argnums=(0,)))

def _stream_slot_slice_program(mesh, slots_per_dev: int | None = None):
    del slots_per_dev; axes = tuple(mesh.axis_names)
    return _cached(("stream_slot_slice", mesh), lambda: jax.jit(shard_map(
        lambda arr, si: lax.dynamic_slice_in_dim(arr, si, 1, axis=0), mesh=mesh, in_specs=(P(axes), P()), out_specs=P(axes), check_vma=False)))

def _nufft_weights(src: dict, u, mesh, w: int, sigma: float, need_grad: bool, given=None):
    if given is not None and (not need_grad or len(given) >= 9):
        return (given if need_grad else given[:6]), False
    gs = tuple(int(v) for v in (src.get("u_grid_shape") or src["u_grid_cur"][1].shape[2:5])[:3])
    beta = _en.default_beta(int(w), float(sigma))
    fn = _cached(("nufft_prep_weights", mesh, gs, int(w), float(sigma), bool(need_grad)), lambda: jax.jit(
        lambda uu: (lambda wt: wt if need_grad else wt[:6])(_en.prepare_eval_weights(uu, gs, w=int(w), beta=beta, need_grad=bool(need_grad))),
        out_shardings=NamedSharding(mesh, P())))
    return fn(u), True

def _direct_point_chunk(n_points: int, ng: int, *, bytes_per_g: int = 16, card: float | None = None) -> int:
    from runtime.tiles import static_cap_bytes, tile_units
    cap = (int(_EXACT_PHASE_BYTES) if int(_EXACT_PHASE_BYTES) != _DEFAULT_EXACT_PHASE_BYTES
           else static_cap_bytes(0.10, floor=int(_EXACT_PHASE_BYTES), ceil=2 << 30, budget_bytes=0 if card is None else card, snap=False))
    return tile_units(max(1, int(bytes_per_g)) * max(1, int(ng)), max(1, int(n_points)), cap_bytes=cap)

def _put_striped_dev(arr: np.ndarray, dev, *, axis: int, upd_fn, out_dtype=None):
    sd, dt = SingleDeviceSharding(dev), np.dtype(arr.dtype)
    o_dt = dt if out_dtype is None else np.dtype(out_dtype)
    n_ax, row_b = int(arr.shape[axis]), max(1, (arr.size // max(1, int(arr.shape[axis]))) * dt.itemsize)
    step = max(1, int(_HOST_STAGE_BYTES // row_b))
    if step >= n_ax:
        d = device_put_process_local(arr if arr.flags.c_contiguous else np.ascontiguousarray(arr), sd); jax.block_until_ready(d)
        if dt != o_dt:
            d2 = _l_shard_cast_dev(dev, o_dt)(d); jax.block_until_ready(d2); d.delete(); d = d2
        return d
    dst = jnp.zeros(arr.shape, dtype=jnp.dtype(o_dt), device=sd)
    for i0 in range(0, n_ax, step):
        st = min(i0, n_ax - step)
        sv = arr[st:st + step] if axis == 0 else arr[:, st:st + step, :]
        sl_d = device_put_process_local(sv if sv.flags.c_contiguous else np.ascontiguousarray(sv), sd)
        dst = upd_fn(dst, sl_d, int(st)); jax.block_until_ready(dst); sl_d.delete()
    return dst

def _slots_to_points(vals, nk_s: int, nb: int, ns: int, n_pad: int, axes, n_dev: int, layout: str = "contiguous"):
    import lxkit
    n_ch, n = int(nb) * int(ns), vals.shape[2]; _, ch_loc, n_ch_pad, _ = _kb_grid_layout(nk_s, n_ch, n_dev)
    if int(n_pad) > n:
        vals = jnp.pad(vals, ((0, 0), (0, 0), (0, int(n_pad) - n)))
    all_s = lxkit.all_to_all(vals, axes, split_axis=2, concat_axis=0, tiled=True) if n_dev > 1 else vals
    if layout == "by_k":
        all_s = jnp.transpose(all_s.reshape(n_dev, int(nk_s), ch_loc, all_s.shape[2]), (1, 0, 2, 3))
    return all_s.reshape(int(nk_s), n_ch_pad, all_s.shape[2])[:, :n_ch, :].reshape(int(nk_s), int(nb), int(ns), all_s.shape[2])

def _points_to_slots(arr, nk_s: int, nb: int, ns: int, n: int, axes, n_dev: int, layout: str = "contiguous"):
    import lxkit
    n_ch, n_loc = int(nb) * int(ns), arr.shape[3]; _, ch_loc, n_ch_pad, n_slots = _kb_grid_layout(nk_s, n_ch, n_dev)
    flat = jnp.pad(arr.reshape(int(nk_s), n_ch, n_loc), ((0, 0), (0, n_ch_pad - n_ch), (0, 0))) if n_ch_pad > n_ch else arr.reshape(int(nk_s), n_ch, n_loc)
    sl = jnp.transpose(flat.reshape(int(nk_s), n_dev, ch_loc, n_loc), (1, 0, 2, 3)).reshape(n_slots, ch_loc, n_loc) if layout == "by_k" else flat.reshape(n_slots, ch_loc, n_loc)
    return (lxkit.all_to_all(sl, axes, split_axis=0, concat_axis=2, tiled=True) if n_dev > 1 else sl)[..., :n]

def _x_direct_eval_program(mesh, point_chunk: int, n_pad: int, point_sharded: bool):
    """Values-only direct PW sum in ``<= _EXACT_PHASE_BYTES`` point chunks (Rule-3 site 1/2)."""
    import lxkit
    key = ("x_values", mesh, int(point_chunk)) if (int(n_pad) == 0 and not point_sharded) else ("x_direct_eval", mesh, int(point_chunk), int(n_pad), bool(point_sharded))
    def _build():
        axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
        def local(psi, miller, live, kpts, u):
            n, pc = u.shape[0], max(1, min(int(point_chunk), u.shape[0])); nt = -(-n // pc)
            u_pad = jnp.pad(u, ((0, nt * pc - n), (0, 0))) if nt * pc > n else u
            def one_k(a):
                c, g, lv, kv = a; gk, (nb, ns, ng) = g.astype(jnp.float64) + kv[None, :], c.shape; c2 = c.reshape(nb * ns, ng)
                one_c = lambda u_c: c2 @ jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u_c.T)), 0.0)
                val = one_c(u_pad) if nt == 1 else jnp.moveaxis(lax.map(one_c, u_pad.reshape(nt, pc, 3)), 0, 1).reshape(nb * ns, nt * pc)
                return val[:, :n].reshape(nb, ns, n)
            xk = lax.map(one_k, (psi, miller, live, kpts))
            if not point_sharded:
                return xk
            xk = jnp.pad(xk, ((0, 0), (0, 0), (0, 0), (0, int(n_pad) - n))) if int(n_pad) > n else xk
            return lxkit.all_to_all(xk, axes, split_axis=3, concat_axis=0, tiled=True) if n_dev > 1 else xk
        return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(),), out_specs=P(None, None, None, axes) if point_sharded else P(axes), check_vma=False))
    return _cached(key, _build)

def _x_direct_pull_program(mesh, point_chunk: int, nk_stored: int, nk_pad: int, point_sharded: bool):
    """Exact direct PW pullback ``dJ/du (N, 3)`` in ``<= _EXACT_PHASE_BYTES`` point chunks (Rule-3 site 2/2)."""
    import lxkit
    key = ("x_direct_pull", mesh, int(point_chunk), int(nk_stored), int(nk_pad), bool(point_sharded))
    def _build():
        axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
        def local(psi, miller, live, kpts, u, gx):
            n = u.shape[0]
            if point_sharded:
                gx = jnp.pad(gx, ((0, int(nk_pad) - int(nk_stored)), (0, 0), (0, 0), (0, 0))) if int(nk_pad) > int(nk_stored) else gx
                gx_k = (lxkit.all_to_all(gx, axes, split_axis=0, concat_axis=3, tiled=True) if n_dev > 1 else gx)[..., :n]
            else:
                gx_k = gx
            pc = max(1, min(int(point_chunk), n)); nt = -(-n // pc)
            u_pad = jnp.pad(u, ((0, nt * pc - n), (0, 0))) if nt * pc > n else u
            gx_pad = jnp.pad(gx_k, ((0, 0), (0, 0), (0, 0), (0, nt * pc - n))) if nt * pc > n else gx_k
            def one_k(acc, a):
                c, g, lv, kv, gk_x = a; gk, (nb, ns, ng) = g.astype(jnp.float64) + kv[None, :], c.shape
                c2, g2 = c.reshape(nb * ns, ng), gk_x.reshape(nb * ns, nt * pc)
                def one_c(uc_gc):
                    u_c, g_c = uc_gc
                    ph = jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u_c.T)), 0.0)
                    return jnp.real((2j * jnp.pi) * (((c2.T @ g_c) * ph).T @ gk))
                gk_d = one_c((u_pad, g2)) if nt == 1 else lax.map(one_c, (u_pad.reshape(nt, pc, 3), jnp.moveaxis(g2.reshape(nb * ns, nt, pc), 1, 0))).reshape(nt * pc, 3)
                return acc + gk_d[:n], None
            return _agreed_sum_2d(lax.scan(one_k, jnp.zeros((n, 3), dtype=jnp.float64), (psi, miller, live, kpts, gx_pad))[0], mesh)
        gx_sp = P(None, None, None, axes) if point_sharded else P(axes)
        return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(), gx_sp), out_specs=P(), check_vma=False))
    return _cached(key, _build)

def _x_grid_eval_program(mesh, w: int, sigma: float, chunk_bytes: int, nk_s: int, nb: int, ns: int, n_pad: int, point_sharded: bool):
    eff_cb, axes, n_dev, beta = min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES), tuple(mesh.axis_names), int(mesh.devices.size), _en.default_beta(int(w), float(sigma))
    def _local(ug, sk, u):
        wt = _en.prepare_eval_weights(u, ug.shape[1:4], w=int(w), beta=beta, need_grad=False)
        v = lax.map(lambda a: _en.eval_bloch_nufft(a[0], a[1], u, w=int(w), beta=beta, chunk_bytes=eff_cb, weights=wt), (ug, sk))
        return _slots_to_points(v, nk_s, nb, ns, n_pad, axes, n_dev) if point_sharded else v
    return _cached(("x_grid_eval", mesh, int(w), float(sigma), eff_cb, int(nk_s), int(nb), int(ns), int(n_pad), bool(point_sharded)),
                   lambda: jax.jit(shard_map(_local, mesh=mesh, in_specs=(P(axes), P(axes), P()), out_specs=P(None, None, None, axes) if point_sharded else P(axes), check_vma=False)))

def _x_grid_pull_program(mesh, w: int, sigma: float, chunk_bytes: int, nk_s: int, nb: int, ns: int, point_sharded: bool):
    eff_cb, axes, n_dev, beta = min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES), tuple(mesh.axis_names), int(mesh.devices.size), _en.default_beta(int(w), float(sigma))
    gx_sp = P(None, None, None, axes) if point_sharded else P(axes)
    def _local(ug, sk, u, gx, xv):
        n, wt = u.shape[0], _en.prepare_eval_weights(u, ug.shape[1:4], w=int(w), beta=beta, need_grad=True)
        gl, xl = (_points_to_slots(gx, nk_s, nb, ns, n, axes, n_dev), _points_to_slots(xv, nk_s, nb, ns, n, axes, n_dev)) if point_sharded else (gx, xv)
        return _agreed_sum_2d(lax.scan(lambda acc, a: (acc + _en.pull_bloch_nufft(a[0], a[1], u, jnp.conj(a[2]), x_val=a[3], w=int(w), beta=beta, chunk_bytes=eff_cb, weights=wt), None),
                                       jnp.zeros((n, 3), dtype=jnp.float64), (ug, sk, gl, xl))[0], mesh)
    return _cached(("x_grid_pull", mesh, int(w), float(sigma), eff_cb, int(nk_s), int(nb), int(ns), bool(point_sharded)),
                   lambda: jax.jit(shard_map(_local, mesh=mesh, in_specs=(P(axes), P(axes), P(), gx_sp, gx_sp), out_specs=P(), check_vma=False)))

def _fill_slot_channels(piece, raw: np.ndarray, g_k: np.ndarray, g_bounds, slot_off: int, ch_loc: int, ch_step: int, w: int, sigma: float, beta: float, dev):
    upd = _grid_slot_update_program(dev)
    for cs0 in range(0, ch_loc, ch_step):
        part = _en.prepare_sparse(np.ascontiguousarray(raw[cs0:min(ch_loc, cs0 + ch_step)]), g_k, g_bounds, w=w, sigma=sigma, beta=beta)
        piece = upd(piece, part, slot_off, cs0); jax.block_until_ready(piece); part.delete()
    return piece

def _read_k_channel_block(reader, kr: int, c0: int, c1: int, b0: int, b1: int, ns: int, n_ch: int, n_g: int, live_k: np.ndarray, k_cache: dict, cache_all: bool) -> np.ndarray:
    if c0 >= c1:
        return np.zeros((0, n_g), dtype=np.complex128)
    rch = getattr(reader, "read_channel_slice", None)
    if rch is not None:
        return np.where(live_k[None, :], np.asarray(rch(kr, b0 * ns + c0, b0 * ns + c1), dtype=np.complex128), 0.0)
    if kr not in k_cache:
        if not cache_all:
            k_cache.clear()
        rr = getattr(reader, "read_row_slice", None)
        arr = np.asarray(rr(kr, b0, b1), dtype=np.complex128) if rr is not None else np.asarray(reader(kr), dtype=np.complex128)[b0:b1]
        k_cache[kr] = np.where(live_k[None, None, :], arr, 0.0).reshape(n_ch, n_g)
    return k_cache[kr][c0:c1]

def _stage_psi_k_sharded(reader, miller, live, kpts, k_indices, b0: int, b1: int, ns: int, mesh, *, cached_k0=None):
    nb, n_g, nk_s, n_dev = int(b1 - b0), int(miller.shape[1]), len(k_indices), int(mesh.devices.size)
    nk_pad, by_k, car = -(-nk_s // n_dev) * n_dev, NamedSharding(mesh, P(tuple(mesh.axis_names))), getattr(reader, "sharded_carrier", None)
    if car is not None:
        carried, ro, _, sk, ic, kp = car
        return carried.to_k_sharded_device([int(sk[int(k)]) for k in k_indices], [bool(ic[int(k)]) for k in k_indices], [int(kp[int(k)]) for k in k_indices], [int(k) for k in k_indices], miller, live, kpts, ro + b0, ro + b1, mesh)
    rr, shape_psi, local_sh = getattr(reader, "read_row_slice", None), (nk_pad, nb, ns, n_g), []
    for dev, idx in by_k.addressable_devices_indices_map(shape_psi).items():
        k0, k1 = (0 if idx[0].start is None else int(idx[0].start)), (nk_pad if idx[0].stop is None else int(idx[0].stop))
        with jax.default_device(dev):
            parts = []
            for pos in range(k0, k1):
                if pos < nk_s:
                    kr = int(k_indices[pos])
                    arr_k = (np.ascontiguousarray(rr(kr, b0, b1), dtype=np.complex128) if rr is not None else
                             (np.ascontiguousarray(cached_k0[b0:b1]) if (kr == 0 and cached_k0 is not None) else np.ascontiguousarray(np.asarray(reader(kr), dtype=np.complex128)[b0:b1])))
                    if kr == 0 and rr is None:
                        cached_k0 = None
                else:
                    arr_k = np.zeros((nb, ns, n_g), dtype=np.complex128)
                parts.append(_put_striped_dev(arr_k, dev, axis=0, upd_fn=_band_slice_update_dev(dev)))
            local_sh.append((dev, parts[0][None] if len(parts) == 1 else jnp.stack(parts)))
    return put_local_device_shards(shape_psi, by_k, local_sh)

def _kb_ch_step(ch_loc: int, grid: tuple[int, ...]) -> int:
    per = int(np.prod(grid)) * 16
    if ch_loc <= 0 or ch_loc * per <= _GRID_BUILD_BYTES:
        return max(1, ch_loc)
    raw = max(1, int(_GRID_BUILD_BYTES // max(1, per)))
    return ch_loc if raw >= ch_loc else max(1, -(-ch_loc // (-(-ch_loc // raw))))

def _car_k_args(car, ks):
    carried, ro, _, sk, ic, kp = car
    return carried, ro, [int(sk[int(k)]) for k in ks], [bool(ic[int(k)]) for k in ks], [int(kp[int(k)]) for k in ks], [int(k) for k in ks]

def _grids_kb_sharded(read_psi_G, miller, live, kpts, shape, k_indices, g_bounds, mesh, w: int, sigma: float,
                      card: float | None = None, *, band_slice: tuple[int, int] | None = None, allow_over_card: bool = False):
    nb_all, ns = (int(v) for v in shape); b0, b1 = (0, nb_all) if band_slice is None else (int(band_slice[0]), int(band_slice[1]))
    nb, nk_s, n_dev = b1 - b0, len(k_indices), int(mesh.devices.size); n_ch, by_sl = nb * ns, NamedSharding(mesh, P(tuple(mesh.axis_names)))
    per_d, card_v = grid_bytes_per_device(nk_s, n_ch, g_bounds, n_dev, w, sigma), int(card_bytes(mesh, card))
    if (not allow_over_card) and per_d > card_v:
        raise ValueError(f"GATE refine_face_grids: got orbital grids of {per_d / 2.0 ** 30:.1f} GiB per device against {card_v / 2.0 ** 30:.1f} GiB on a card; fix: orbitals='direct', lower sigma, or fewer bands")
    n_blk, ch_loc, _, n_slots = _kb_grid_layout(nk_s, n_ch, n_dev)
    grid, car = tuple(int(v) for v in _en.oversampled_grid(g_bounds, w=w, sigma=sigma)), getattr(read_psi_G, "sharded_carrier", None)
    if car is not None:
        carried, ro, *ka = _car_k_args(car, k_indices)
        return carried.build_kb_grids(*ka, miller, live, kpts, ro + b0, ro + b1, g_bounds, mesh, int(w), float(sigma), n_blk=n_blk, ch_loc=ch_loc, n_slots=n_slots, grid=grid, grid_build_bytes=_GRID_BUILD_BYTES)
    beta, n_g, shape_u, ch_step = _en.default_beta(w, sigma), int(miller.shape[1]), (n_slots,) + grid + (ch_loc,), _kb_ch_step(ch_loc, grid)
    cache_all, local_sh, k_cache = (nk_s * n_ch * n_g * 16 <= _HOST_STAGE_BYTES), [], {}
    for dev, idx in by_sl.addressable_devices_indices_map(shape_u).items():
        s0, s1 = (0 if idx[0].start is None else int(idx[0].start)), (int(n_slots) if idx[0].stop is None else int(idx[0].stop))
        with jax.default_device(dev):
            piece = jnp.zeros((s1 - s0,) + grid + (ch_loc,), dtype=jnp.complex128)
            for slot in range(s0, s1):
                k_pos, blk = divmod(slot, n_blk); kr, c0, c1 = int(k_indices[k_pos]), blk * ch_loc, min(n_ch, (blk + 1) * ch_loc)
                raw = np.zeros((ch_loc, n_g), dtype=np.complex128)
                if c0 < c1: raw[:c1 - c0] = _read_k_channel_block(read_psi_G, kr, c0, c1, b0, b1, ns, n_ch, n_g, live[kr], k_cache, cache_all)
                piece = _fill_slot_channels(piece, raw, np.where(live[kr][:, None], miller[kr], 0).astype(np.int32), g_bounds, slot - s0, ch_loc, ch_step, w, sigma, beta, dev)
            local_sh.append((dev, piece))
    k_cache.clear(); return put_local_device_shards(shape_u, by_sl, local_sh)

def _u_grid_stream_plan(nk_s: int, n_ch: int, g_bounds, n_dev: int, w: int, sigma: float, card_v: float, mesh, *, u_budget_override: float | None = None) -> tuple[bool, int]:
    spd = _kb_grid_layout(nk_s, n_ch, n_dev)[3] // max(1, int(n_dev))
    if spd <= 1 or FACE_U_GRID_STREAM is False: return False, 0
    if FACE_U_GRID_STREAM is True: return True, 0
    per_d, u_bud = float(grid_bytes_per_device(nk_s, n_ch, g_bounds, n_dev, w, sigma)), (max(_U_GRID_RESIDENT_FRACTION * float(card_v), float(u_budget_override)) if u_budget_override is not None else _U_GRID_RESIDENT_FRACTION * float(card_v))
    slot_b = per_d / float(spd)
    if per_d <= u_bud or slot_b > float(card_v): return False, 0
    k_pin = max(0, max(1, min(spd - 1, int(u_bud // max(1.0, slot_b)))) - 1)
    sp_p, h_p = float(_agreed_max_local_devices(mesh)) * float(spd - k_pin) * slot_b, _host_ram_per_process_bytes(mesh)
    return (True, int(k_pin)) if (sp_p <= 0.35 * h_p or (per_d > 0.65 * float(card_v) and sp_p <= 0.50 * h_p)) else (False, 0)

_DEFAULT_U_GRID_STREAM_PLAN = _u_grid_stream_plan

def _grids_kb_streamed_spill(read_psi_G, miller, live, kpts, shape, k_indices, g_bounds, mesh, w: int, sigma: float, card: float | None = None, *, k_pinned: int = 0):
    nb, ns = (int(v) for v in shape); nk_s, n_dev, axes, n_ch = len(k_indices), int(mesh.devices.size), tuple(mesh.axis_names), nb * ns
    n_blk, ch_loc, _, n_slots = _kb_grid_layout(nk_s, n_ch, n_dev); spd, grid = n_slots // n_dev, tuple(int(v) for v in _en.oversampled_grid(g_bounds, w=w, sigma=sigma))
    kp_n, slot_b, card_v = max(0, min(spd - 1, int(k_pinned))), int(np.prod(grid)) * ch_loc * 16, int(card_bytes(mesh, card))
    if slot_b > card_v:
        raise ValueError(f"GATE refine_face_grids: got 1-slot orbital grid of {slot_b / 2.0 ** 30:.1f} GiB per device against {card_v / 2.0 ** 30:.1f} GiB on a card; fix: orbitals='direct' or lower sigma")
    sh_sl, sh_kv = NamedSharding(mesh, P(None, axes, None, None, None, None)), NamedSharding(mesh, P(axes, None))
    u_sp, u_pin, sk_l, u_cur = allocate_q_host_spill((spd - kp_n, n_dev) + grid + (ch_loc,), np.complex128, sh_sl, preallocate=False), {}, [], [None]
    def _store(si_i: int, u_s6):
        if si_i < kp_n: u_pin[si_i] = u_s6
        else:
            keep = (si_i == kp_n); write_q_host_slice(u_sp, si_i - kp_n, u_s6, delete=not keep)
            if keep: u_cur[0] = u_s6
    car = getattr(read_psi_G, "sharded_carrier", None)
    if car is not None and n_blk == n_dev:
        exp0 = _cached(("expand_slot0_mesh", mesh), lambda: jax.jit(lambda x: x[None], out_shardings=sh_sl, donate_argnums=(0,)))
        for k_pos, kr in enumerate(int(k) for k in k_indices):
            carried, ro, *ka = _car_k_args(car, [kr])
            _store(k_pos, exp0(carried.build_kb_grids(*ka, miller, live, kpts, ro, ro + nb, g_bounds, mesh, int(w), float(sigma), n_blk=n_blk, ch_loc=ch_loc, n_slots=n_dev, grid=grid, grid_build_bytes=_GRID_BUILD_BYTES)))
            sk_l.append(device_put_process_local(np.ascontiguousarray(np.repeat(kpts[kr][None, :], n_dev, axis=0)), sh_kv))
        return u_sp, sk_l, spd, "by_k", (kp_n, u_cur[0]), u_pin, grid
    beta, n_g, ch_step = _en.default_beta(w, sigma), int(miller.shape[1]), _kb_ch_step(ch_loc, grid)
    dev_s0 = [(d, 0 if ix[0].start is None else int(ix[0].start)) for d, ix in NamedSharding(mesh, P(axes)).addressable_devices_indices_map((n_slots,) + grid + (ch_loc,)).items()]
    sk_h, k_cache = np.ascontiguousarray(kpts[k_indices][np.repeat(np.arange(nk_s), n_blk)]), {}
    cache_all, b_step = (nk_s * n_ch * n_g * 16 <= _HOST_STAGE_BYTES), max(1, min(nb, int(_HOST_STAGE_BYTES // max(1, ns * n_g * 16))))
    for si in range(spd):
        plan_l = [(d, (s0 + si) // n_blk, ((s0 + si) % n_blk) * ch_loc, min(n_ch, (((s0 + si) % n_blk) + 1) * ch_loc)) for d, s0 in dev_s0]
        raw_d = {d: np.zeros((ch_loc, n_g), dtype=np.complex128) for d, _, _, _ in plan_l}
        if car is not None:
            carried, ro, _, sk, ic, kp_m = car
            for kp_i in sorted({(d * spd + si) // n_blk for d in range(n_dev)}):
                blks = [((d * spd + si) % n_blk) for d in range(n_dev) if (d * spd + si) // n_blk == kp_i]
                kr, b_lo, b_hi = int(k_indices[kp_i]), (min(blks) * ch_loc) // ns, min(nb, -(-min(n_ch, (max(blks) + 1) * ch_loc) // ns))
                dh = [(d, c0, c1) for d, kpd, c0, c1 in plan_l if kpd == kp_i and c0 < c1]
                for b0 in range(b_lo, b_hi, b_step):
                    b1 = min(b_hi, b0 + b_step); ch = carried.gather_rows_lockstep(int(sk[kr]), ro + b0, ro + b1)
                    if dh:
                        if bool(ic[kr]):
                            from .refine_sketch import apply_trs_G
                            kpar = int(kp_m[kr]); ch = apply_trs_G(ch, miller[kpar], live[kpar], kpts[kpar], miller[kr], live[kr], kpts[kr])
                        ch2, gc0, gc1 = np.where(live[kr][None, None, :], ch, 0.0).reshape((b1 - b0) * ns, n_g), b0 * ns, b1 * ns
                        for dev, c0, c1 in dh:
                            ov0, ov1 = max(c0, gc0), min(c1, gc1)
                            if ov0 < ov1: raw_d[dev][ov0 - c0:ov1 - c0] = ch2[ov0 - gc0:ov1 - gc0]
                    del ch
        else:
            for dev, kp_d, c0, c1 in plan_l:
                if c0 < c1: kr = int(k_indices[kp_d]); raw_d[dev][:c1 - c0] = _read_k_channel_block(read_psi_G, kr, c0, c1, 0, nb, ns, n_ch, n_g, live[kr], k_cache, cache_all)
        local_sh = []
        for dev, kp_d, _, _ in plan_l:
            kr = int(k_indices[kp_d])
            with jax.default_device(dev):
                p = _fill_slot_channels(jnp.zeros((1,) + grid + (ch_loc,), dtype=jnp.complex128), raw_d.pop(dev), np.where(live[kr][:, None], miller[kr], 0).astype(np.int32), g_bounds, 0, ch_loc, ch_step, w, sigma, beta, dev)
                local_sh.append((dev, _expand_slot0_dev(dev)(p)))
        _store(si, put_local_device_shards((1, n_dev) + grid + (ch_loc,), sh_sl, local_sh))
        sk_l.append(device_put_process_local(np.ascontiguousarray([sk_h[d * spd + si] for d in range(n_dev)]), sh_kv))
    k_cache.clear(); return u_sp, sk_l, spd, "contiguous", (kp_n, u_cur[0]), u_pin, grid

def _ensure_u_slot_resident(src: dict, si: int):
    si_i = int(si); p = (src.get("u_grid_pinned") or {}).get(si_i)
    if p is not None and not p.is_deleted(): return p
    cur_si, cur_arr = src["u_grid_cur"]
    if cur_si == si_i and cur_arr is not None and not cur_arr.is_deleted(): return cur_arr
    _safe_delete_arr(cur_arr); sp_i = si_i - int(src.get("u_grid_k_pinned", 0))
    arr = slice_host_spill(src["u_grid_spill"], sp_i, sp_i + 1); src["u_grid_cur"] = (si_i, arr); return arr

def _k_meta(problem: RefineProblem):
    live = np.asarray(problem.live, dtype=bool); miller = np.where(live[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    kpts = np.asarray(problem.kpts, dtype=np.float64); k_idx, tp_h, tc_h = _extract_trs_k_meta(problem.read_psi_G, len(kpts))
    return live, miller, kpts, k_idx, tp_h, tc_h

def _put_k_padded(arr: np.ndarray, nk_pad: int, by_k):
    return device_put_process_local(np.ascontiguousarray(np.pad(arr, ((0, int(nk_pad) - len(arr)),) + ((0, 0),) * (arr.ndim - 1))), by_k)

def _orbital_source(problem: RefineProblem, mesh, orbitals, card: float | None = None, *, n_points_hint: int | None = None) -> dict:
    sources, reader = _STATE.setdefault("sources", {}), problem.read_psi_G
    for hit in sources.values():
        if hit["reader"] is reader and hit["mesh"] == mesh and hit["orbitals"] == orbitals:
            return hit
    while len(sources) >= _MAX_SOURCES:
        _release_orbital_source_entry(sources.pop(next(iter(sources))))
    n_dev, by_k, rep = int(mesh.devices.size), NamedSharding(mesh, P(tuple(mesh.axis_names))), NamedSharding(mesh, P())
    live, miller, kpts, k_idx, tp_h, tc_h = _k_meta(problem)
    nk, (nb, ns, _), nk_s, g_bounds = len(kpts), _reader_nb_ns(reader), len(k_idx), _g_bounds_from_miller(miller, live)
    nk_pad = -(-nk_s // n_dev) * n_dev
    out = dict(reader=reader, mesh=mesh, orbitals=orbitals, nk=nk, nk_stored=nk_s, nk_pad=nk_pad, nb=nb, ns=ns, k_indices=k_idx,
               trs_parent=(device_put_process_local(tp_h, rep) if tp_h is not None else None),
               trs_is_conj=(device_put_process_local(tc_h, rep) if tc_h is not None else None),
               trs_parent_h=tp_h, trs_is_conj_h=tc_h, ng=int(miller.shape[1]), g_max=int(max(g_bounds)) if len(g_bounds) else 1,
               card=(float(card) if card is not None else _CARD.get(mesh)))
    if orbitals == "direct":
        out.update(psi=_stage_psi_k_sharded(reader, miller, live, kpts, k_idx, 0, nb, ns, mesh),
                   miller=_put_k_padded(miller[k_idx], nk_pad, by_k), live=_put_k_padded(live[k_idx], nk_pad, by_k), kpts=_put_k_padded(kpts[k_idx], nk_pad, by_k))
    else:
        w_k, sigma, card_v, u_bud = int(orbitals[0]), float(orbitals[1]), float(card_bytes(mesh, card)), None
        n_blk, ch_loc = _kb_grid_layout(nk_s, nb * ns, n_dev)[:2]
        if n_points_hint is not None and int(n_points_hint) > 0:
            np_e = int(n_points_hint)
            u_bud = min(0.45 * card_v, max(_U_GRID_RESIDENT_FRACTION * card_v, 0.80 * card_v - 32.0 * nb * nk * ns * np_e / n_dev - max(56.0 * np_e * np_e / n_dev, 2.5e9) - 2.5e9))
            ar = _allocator_room()
            if ar is not None and float(ar) > 0.0:
                u_bud = min(u_bud, max(_U_GRID_RESIDENT_FRACTION * card_v, 0.55 * float(ar)))
        do_st, k_pin = (_u_grid_stream_plan(nk_s, nb * ns, g_bounds, n_dev, w_k, sigma, card_v, mesh, u_budget_override=u_bud)
                        if (_u_grid_stream_plan is _DEFAULT_U_GRID_STREAM_PLAN and u_bud is not None) else _u_grid_stream_plan(nk_s, nb * ns, g_bounds, n_dev, w_k, sigma, card_v, mesh))
        if do_st:
            pre_ram = _host_ram_per_process_bytes(mesh)
            u_sp, sk_l, spd, lay, cur, u_pin, gsh = _grids_kb_streamed_spill(reader, miller, live, kpts, (nb, ns), k_idx, g_bounds, mesh, w_k, sigma, card, k_pinned=k_pin)
            per_d = float(grid_bytes_per_device(nk_s, nb * ns, g_bounds, n_dev, w_k, sigma))
            out.update(u_grid_spill=u_sp, u_grid_cur=cur, u_grid_pinned=u_pin, u_grid_k_pinned=int(k_pin), u_grid_shape=gsh, slot_kpts_list=sk_l, slots_per_dev=spd,
                       stream_layout=lay, u_grid_host_bytes=per_d * float(spd - k_pin) / float(max(1, spd)), pre_spill_host_ram_proc=float(pre_ram), n_blk=n_blk, ch_loc=ch_loc)
        else:
            out.update(u_grid=_grids_kb_sharded(reader, miller, live, kpts, (nb, ns), k_idx, g_bounds, mesh, w_k, sigma, card),
                       slot_kpts=device_put_process_local(np.ascontiguousarray(kpts[k_idx][np.repeat(np.arange(nk_s), n_blk)]), by_k), n_blk=n_blk, ch_loc=ch_loc)
    sources[(_next_tag(), mesh, orbitals)] = out; return out

def _unpack_rep_nufft(x_raw, nk_s: int, nb: int, ns: int, n_log: int, mesh, *, layout: str = "contiguous", ch_loc: int = 0):
    x_rep = _everywhere(mesh)(x_raw)
    arr = jnp.transpose(x_rep.reshape(int(mesh.devices.size), nk_s, ch_loc, n_log), (1, 0, 2, 3)) if layout == "by_k" else x_rep
    return arr.reshape(nk_s, -1, n_log)[:, :nb * ns, :].reshape(nk_s, nb, ns, n_log), x_rep

def _shard_slot_gx(mesh, gx_s, nk_s: int, nb: int, ns: int, lay: str):
    axes, n_dev, n_ch = tuple(mesh.axis_names), int(mesh.devices.size), nb * ns
    _, ch_loc, n_ch_pad, n_sl = _kb_grid_layout(nk_s, n_ch, n_dev)
    return _cached(("shard_slot_gx", mesh, nk_s, n_ch, n_ch_pad, n_sl, ch_loc, lay), lambda: jax.jit(
        lambda g: (lambda f: jnp.transpose(f.reshape(nk_s, n_dev, ch_loc, -1), (1, 0, 2, 3)).reshape(n_sl, ch_loc, -1) if lay == "by_k" else f.reshape(n_sl, ch_loc, -1))(
            jnp.pad(g.reshape(nk_s, n_ch, -1), ((0, 0), (0, n_ch_pad - n_ch), (0, 0))) if n_ch_pad > n_ch else g.reshape(nk_s, n_ch, -1)),
        out_shardings=NamedSharding(mesh, P(axes))))(gx_s)

def _orbitals_eval(src: dict, u, n_log: int, n_pad: int, mesh, orbitals, chunk_bytes: int, *, point_sharded: bool, nufft_weights=None):
    nk_s, nb, ns, axes, n_dev = src["nk_stored"], src["nb"], src["ns"], tuple(mesh.axis_names), int(mesh.devices.size)
    if orbitals == "direct":
        pc = _direct_point_chunk(int(n_log), int(src["ng"]), bytes_per_g=16, card=src.get("card"))
        x_raw = _x_direct_eval_program(mesh, pc, int(n_pad), point_sharded)(src["psi"], src["miller"], src["live"], src["kpts"], u)
        x_s = x_raw[:nk_s] if point_sharded else _everywhere(mesh)(x_raw)[:nk_s]
    elif "u_grid_spill" in src:
        w_k, sigma, spd, lay, eff_cb = int(orbitals[0]), float(orbitals[1]), int(src["slots_per_dev"]), str(src["stream_layout"]), min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES)
        beta, sl_sp = _en.default_beta(w_k, sigma), P(None, axes, None, None, None, None)
        ev1 = _cached(("x_grid_eval_1slot", mesh, w_k, sigma, eff_cb), lambda: jax.jit(shard_map(
            lambda us, kv, u_, *wt: _en.eval_bloch_nufft(us[0, 0], kv[0], u_, w=w_k, beta=beta, chunk_bytes=eff_cb, weights=wt + (None, None, None))[None],
            mesh=mesh, in_specs=(sl_sp, P(axes, None), P()) + (P(),) * 6, out_specs=P(axes), check_vma=False)))
        pack = _cached(("stream_eval_pack", mesh, nk_s, nb, ns, int(n_pad), spd, bool(point_sharded), lay), lambda: jax.jit(shard_map(
            lambda *vp: (lambda v: _slots_to_points(v, nk_s, nb, ns, int(n_pad), axes, n_dev, lay) if point_sharded else v)(jnp.concatenate(vp, axis=0)),
            mesh=mesh, in_specs=(P(axes),) * spd, out_specs=P(None, None, None, axes) if point_sharded else P(axes), check_vma=False)))
        wt, own_wt = _nufft_weights(src, u, mesh, w_k, sigma, False, nufft_weights); vp = []
        try:
            for si in range(spd):
                vp.append(ev1(_ensure_u_slot_resident(src, si), src["slot_kpts_list"][si], u, *wt))
            x_raw = pack(*vp)
        finally:
            _del_all(*vp, *(wt if own_wt else ()))
        x_s = x_raw if point_sharded else _unpack_rep_nufft(x_raw, nk_s, nb, ns, int(n_log), mesh, layout=lay, ch_loc=int(src["ch_loc"]))[0]
    else:
        x_raw = _x_grid_eval_program(mesh, int(orbitals[0]), float(orbitals[1]), int(chunk_bytes), nk_s, nb, ns, int(n_pad), point_sharded)(src["u_grid"], src["slot_kpts"], u)
        x_s = x_raw if point_sharded else _unpack_rep_nufft(x_raw, nk_s, nb, ns, int(n_log), mesh)[0]
    return (_trs_program(mesh, point_sharded)(x_s, src["trs_parent"], src["trs_is_conj"]) if src["trs_parent"] is not None else x_s), (x_raw if (not point_sharded and orbitals != "direct") else x_s)

def _orbitals_pull(src: dict, u, gx_full, x_stored, n_log: int, mesh, orbitals, chunk_bytes: int, *, point_sharded: bool, nufft_weights=None) -> np.ndarray:
    nk_s, nb, ns, axes, n_dev = src["nk_stored"], src["nb"], src["ns"], tuple(mesh.axis_names), int(mesh.devices.size)
    gx_s = _trs_program(mesh, point_sharded, nk_s)(gx_full, src["trs_parent"], src["trs_is_conj"]) if src["trs_parent"] is not None else gx_full
    if orbitals == "direct":
        pc, kpad = _direct_point_chunk(int(n_log), int(src["ng"]), bytes_per_g=32, card=src.get("card")), src["nk_pad"] - nk_s
        gx_in = gx_s if point_sharded else _cached(("shard_k_gx", mesh, kpad), lambda: jax.jit(lambda a: jnp.pad(a, ((0, kpad), (0, 0), (0, 0), (0, 0))) if kpad else a, out_shardings=NamedSharding(mesh, P(axes))))(gx_s)
        grad_d = _x_direct_pull_program(mesh, pc, nk_s, src["nk_pad"], point_sharded)(src["psi"], src["miller"], src["live"], src["kpts"], u, gx_in)
    elif "u_grid_spill" in src:
        w_k, sigma, spd, lay, eff_cb = int(orbitals[0]), float(orbitals[1]), int(src["slots_per_dev"]), str(src["stream_layout"]), min(max(1, int(chunk_bytes)), _en._MAX_CHUNK_BYTES)
        beta, sl_sp, gx_sp = _en.default_beta(w_k, sigma), P(None, axes, None, None, None, None), (P(None, None, None, axes) if point_sharded else P(axes))
        gx_in = gx_s if point_sharded else _shard_slot_gx(mesh, gx_s, nk_s, nb, ns, lay)
        unpack = _cached(("stream_pull_unpack", mesh, nk_s, nb, ns, bool(point_sharded), lay), lambda: jax.jit(shard_map(
            lambda gx, xv, u_: (_points_to_slots(gx, nk_s, nb, ns, u_.shape[0], axes, n_dev, lay), _points_to_slots(xv, nk_s, nb, ns, u_.shape[0], axes, n_dev, lay)) if point_sharded else (gx, xv),
            mesh=mesh, in_specs=(gx_sp, gx_sp, P()), out_specs=(P(axes), P(axes)), check_vma=False)))
        pull1 = _cached(("x_grid_pull_1slot", mesh, w_k, sigma, eff_cb), lambda: jax.jit(shard_map(
            lambda acc, us, kv, u_, gs, xs, *wt: acc + _en.pull_bloch_nufft(us[0, 0], kv[0], u_, jnp.conj(gs[0]), x_val=xs[0], w=w_k, beta=beta, chunk_bytes=eff_cb, weights=wt)[None],
            mesh=mesh, in_specs=(P(axes), sl_sp, P(axes, None), P(), P(axes), P(axes)) + (P(),) * 9, out_specs=P(axes), check_vma=False), donate_argnums=(0,)))
        red = _cached(("stream_pull_reduce", mesh), lambda: jax.jit(shard_map(lambda g: _agreed_sum_2d(g[0], mesh), mesh=mesh, in_specs=P(axes), out_specs=P(), check_vma=False)))
        g_loc, x_loc = unpack(gx_in, x_stored, u)
        slc, grad_acc = _stream_slot_slice_program(mesh, spd), _cached(("stream_grad_zeros", mesh, int(n_log)), lambda: jax.jit(lambda: jnp.zeros((n_dev, int(n_log), 3), dtype=jnp.float64), out_shardings=NamedSharding(mesh, P(axes))))()
        wt, own_wt = _nufft_weights(src, u, mesh, w_k, sigma, True, nufft_weights)
        try:
            for si in range(spd - 1, -1, -1):
                si_d = _rep_put(mesh, si, np.int32); g_si, x_si = slc(g_loc, si_d), slc(x_loc, si_d)
                try:
                    grad_acc = pull1(grad_acc, _ensure_u_slot_resident(src, si), src["slot_kpts_list"][si], u, g_si, x_si, *wt)
                finally:
                    _del_all(g_si, x_si)
            grad_d = red(grad_acc)
        finally:
            _del_all(grad_acc, *(wt if own_wt else ()), g_loc if g_loc is not gx_in else None, x_loc if x_loc is not x_stored else None)
    else:
        gx_in = gx_s if point_sharded else _shard_slot_gx(mesh, gx_s, nk_s, nb, ns, "contiguous")
        grad_d = _x_grid_pull_program(mesh, int(orbitals[0]), float(orbitals[1]), int(chunk_bytes), nk_s, nb, ns, point_sharded)(src["u_grid"], src["slot_kpts"], u, gx_in, x_stored)
    _del_all(gx_s if gx_s is not gx_full else None, gx_in if (gx_in is not gx_s and gx_in is not gx_full) else None)
    out = np.asarray(grad_d.addressable_data(0), dtype=np.float64); grad_d.delete(); return out

def _orbitals_at(src: dict, u, n_log: int, mesh, orbitals, chunk_bytes: int):
    return _orbitals_eval(src, u, n_log, n_log, mesh, orbitals, chunk_bytes, point_sharded=False)[0], None

def _exact_values(exact: RefineProblem, u, n_log: int, mesh, *, band_slice: tuple[int, int] | None = None,
                  point_sharded: bool = False, n_pad: int | None = None, orbitals="direct", chunk_bytes: int = 24 << 20, card: float | None = None):
    reader, n_dev, axes = exact.read_psi_G, int(mesh.devices.size), tuple(mesh.axis_names)
    by_k, rep = NamedSharding(mesh, P(axes)), NamedSharding(mesh, P())
    live, miller, kpts, k_idx, tp_h, tc_h = _k_meta(exact)
    nb_all, ns, cached_k0 = _reader_nb_ns(reader)
    b0, b1 = (0, nb_all) if band_slice is None else (int(band_slice[0]), int(band_slice[1]))
    nb, nk_s = b1 - b0, len(k_idx)
    if band_slice is None:
        (l0_e, l1_e), (o0_e, o1_e) = (int(v) for v in exact.left), _occupied_window(exact)
        if l0_e == 0 and o0_e == l1_e and o1_e == nb_all and (dedup := _exact_dedup_plan(exact, l0_e, l1_e, o0_e, o1_e)) is not None and dedup["n_unique"] < nb_all:
            xu = _exact_values(_unique_exact_problem(exact, dedup), u, n_log, mesh, band_slice=(0, dedup["n_unique"]), point_sharded=point_sharded, n_pad=n_pad, orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=card)
            try:
                return _take_band_axis(xu, np.concatenate([dedup["judged_in_unique"], dedup["occ_in_unique"]]), mesh, point_sharded=point_sharded)
            finally:
                _safe_delete_arr(xu)
    npad = int(n_pad if n_pad is not None else (_padded_extent(n_log, mesh, for_mesh=True) if point_sharded else n_log))
    def _expand(xs):
        if tp_h is None or tc_h is None:
            return xs
        tp_d, tc_d = device_put_process_local(tp_h, rep), device_put_process_local(tc_h, rep)
        try: return _trs_program(mesh, point_sharded)(xs, tp_d, tc_d)
        finally: _del_all(tp_d, tc_d, xs)
    ex_orb = _resolve_exact_orbitals(orbitals, int(live.shape[1]), point_sharded=point_sharded)
    if ex_orb != "direct":
        w_k, sigma, gb, card_v = int(ex_orb[0]), float(ex_orb[1]), _g_bounds_from_miller(miller, live), float(card_bytes(mesh, card))
        if grid_bytes_per_device(nk_s, ns, gb, n_dev, w_k, sigma) <= 0.5 * card_v:
            bs, eff_cb, outs = max(1, _exact_nufft_band_step(nk_s, nb, ns, gb, n_dev, w_k, sigma, card_v)), min(int(chunk_bytes), _en._MAX_CHUNK_BYTES), []
            try:
                for tb0 in range(b0, b1, bs):
                    tb1 = min(b1, tb0 + bs); n_blk = _kb_grid_layout(nk_s, (tb1 - tb0) * ns, n_dev)[0]; ug = sk = None
                    try:
                        ug = _grids_kb_sharded(reader, miller, live, kpts, (nb_all, ns), k_idx, gb, mesh, w_k, sigma, card, band_slice=(tb0, tb1))
                        sk = device_put_process_local(np.ascontiguousarray(kpts[k_idx][np.repeat(np.arange(nk_s), n_blk)]), by_k)
                        xr = _x_grid_eval_program(mesh, w_k, sigma, eff_cb, nk_s, tb1 - tb0, ns, npad, point_sharded)(ug, sk, u)
                        xs = xr if point_sharded else (lambda a, b: (_del_all(xr, b if b is not a else None), a)[1])(*_unpack_rep_nufft(xr, nk_s, tb1 - tb0, ns, int(n_log), mesh))
                        outs.append(_expand(xs))
                    finally:
                        _del_all(ug, sk)
            except Exception:
                _del_all(*outs); raise
            if len(outs) == 1:
                return outs[0]
            out = jnp.concatenate(outs, axis=1); _del_all(*outs); return out
    nk_pad = -(-nk_s // n_dev) * n_dev
    held = [_stage_psi_k_sharded(reader, miller, live, kpts, k_idx, b0, b1, ns, mesh, cached_k0=cached_k0),
            _put_k_padded(miller[k_idx], nk_pad, by_k), _put_k_padded(live[k_idx], nk_pad, by_k), _put_k_padded(kpts[k_idx], nk_pad, by_k)]
    pc = _direct_point_chunk(int(n_log), int(live.shape[1]), bytes_per_g=16, card=card)
    try:
        xs = _x_direct_eval_program(mesh, pc, npad, True)(*held, u)[:nk_s] if point_sharded else (lambda xk: (_everywhere(mesh)(xk)[:nk_s], xk.delete())[0])(_x_direct_eval_program(mesh, pc, 0, False)(*held, u))
    finally:
        _del_all(*held)
    return _expand(xs)

# ── Zone 2: Unified subtiled TRS Gram, trace, and Hermitian lower-triangle builders ──────────────────────────────────
def _trace_g_sharded_local(x_loc, kq_grp, qv_grp, left, right, axes, n_dev: int):
    (l0, l1), (r0, r1) = left, right
    dl = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x_loc[:, l0:l1]), x_loc[:, l0:l1])
    dr_c = jnp.conj(jnp.einsum("knsu,kntu->kstu", jnp.conj(x_loc[:, r0:r1]), x_loc[:, r0:r1]))
    ns, nk, n_loc = int(x_loc.shape[2]), dl.shape[0], dl.shape[3]
    if kq_grp.ndim == 1:
        dr_q = dr_c[kq_grp]
        if ns == 4 and qv_grp is not None:
            dr_q = _apply_vertex_pair_flat(dr_q.reshape(nk, 16, n_loc), qv_grp, axis=1).reshape(nk, 4, 4, n_loc)
        return _agreed_sum_small(jnp.real(jnp.einsum("kstu,kstu->", dl, dr_q)), axes, n_dev)
    if qv_grp is None or ns != 4:
        return _agreed_sum_small(jnp.real(jnp.einsum("kstu,qkstu->q", dl, dr_c[kq_grp])), axes, n_dev)
    dl16, dr16 = dl.reshape(nk, 16, n_loc), dr_c.reshape(nk, 16, n_loc)
    return _agreed_sum_small(lax.map(lambda a: jnp.real(jnp.einsum("kau,kau->", dl16, _apply_vertex_pair_flat(dr16[a[0]], a[1], axis=1))), (kq_grp, qv_grp)), axes, n_dev)

def _trace_g_sharded_batch_program(mesh, left, right, n_log: int, ridge_rel: float | None = None, *, has_vertex: bool = False):
    axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
    in_sp = (P(None, None, None, axes), P(), P(), P()) if has_vertex else (P(None, None, None, axes), P(), P())
    fn = _cached(("trace_g_sharded_batch", mesh, tuple(left), tuple(right), int(n_log), bool(has_vertex)), lambda: jax.jit(shard_map(
        lambda *a: ((a[3] if has_vertex else a[2]) / float(n_log)) * _trace_g_sharded_local(a[0], a[1], a[2] if has_vertex else None, left, right, axes, n_dev),
        mesh=mesh, in_specs=in_sp, out_specs=P(), check_vma=False)))
    return fn if ridge_rel is None else _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=3 if has_vertex else 2)

def _subtile_count(local_dim: int, ns: int) -> int:
    ld, tgt = max(1, int(local_dim)), max(1, int(math.isqrt(max(1, _SUBTILE_BYTES // max(1, 16 * int(ns) * int(ns))))))
    return 1 if ld <= tgt else -(-ld // tgt)

def _quantize_allq_scratch_cap(room_bytes: float | int | None) -> int:
    from lxkit import memory
    return memory.room_cap_bytes(0.10, floor=512 << 20, ceil=4 << 30, room_bytes=0 if room_bytes is None else room_bytes)

def _bucket_q_group_size(n_q_grp: int, max_q_bucket: int | None = None) -> int:
    nq = max(1, int(n_q_grp)); bkt = 1 << (nq - 1).bit_length()
    return min(bkt, int(max_q_bucket)) if (max_q_bucket is not None and int(max_q_bucket) >= nq) else bkt

def _subtile_count_allq(local_dim: int, ns: int, nk_trs: int, n_q_grp: int, *, room_bytes: float | int | None = None) -> int:
    ld = max(1, int(local_dim))
    tgt = min(max(1, int(math.isqrt(max(1, _SUBTILE_BYTES // max(1, 16 * int(ns) * int(ns)))))),
              max(1, int(math.isqrt(max(1, _quantize_allq_scratch_cap(room_bytes) // max(1, 16 * max(1, (int(nk_trs) + 1) * int(ns) * int(ns) + int(n_q_grp))))))))
    return 1 if ld <= tgt else -(-ld // tgt)

def _subtile_plan_allq(local_dim: int, ns: int, nk_trs: int, n_q_grp: int, *, room_bytes: float | int | None = None) -> tuple[int, int]:
    ld, ns_i, nk_i, nq_i, sc_cap = max(1, int(local_dim)), max(1, int(ns)), max(1, int(nk_trs)), max(1, int(n_q_grp)), _quantize_allq_scratch_cap(room_bytes)
    sc_tgt = max(1, int(math.isqrt(max(1, sc_cap // max(1, 16 * max(1, (nk_i + 1) * ns_i * ns_i + nq_i))))))
    if sc_tgt >= 128 or ld <= sc_tgt or nk_i <= 1:
        return _subtile_count_allq(ld, ns_i, nk_i, nq_i, room_bytes=room_bytes), nk_i
    edge = min(ld, max(1, int(math.isqrt(max(1, _SUBTILE_BYTES // max(1, 16 * ns_i * ns_i))))), max(128, min(256, int(math.isqrt(max(1, (sc_cap // 2) // max(1, 16 * nq_i)))))))
    pk_b = max(1, 16 * ns_i * ns_i * edge * edge); rem = sc_cap - 16 * nq_i * edge * edge - pk_b
    k_raw = max(1, min(nk_i, int(rem // pk_b))) if rem >= pk_b else 1
    k_blk = -(-nk_i // (-(-nk_i // k_raw)))
    return _subtile_count_allq(ld, ns_i, k_blk, nq_i, room_bytes=room_bytes), k_blk

def _gram_panel_cap_bytes(card: float, room: float | None = None) -> float:
    from lxkit import memory
    from runtime.tiles import static_cap_bytes
    fl = int(_GRAM_PANEL_CAP_BYTES); cap = static_cap_bytes(0.15, floor=fl, ceil=1 << 50, budget_bytes=card, snap=False)
    return float(min(cap, memory.room_cap_bytes(0.25, floor=fl, ceil=1 << 50, room_bytes=room, snap=False)) if (room is not None and float(room) > 0.0) else cap)

def _gather_1k_rc(x_k, px: int, py: int, lj: int, ry):
    xr = jnp.moveaxis(lax.all_gather(jnp.moveaxis(x_k, 2, 0), "y", axis=0, tiled=True), 0, 2) if py > 1 else x_k
    return (xr, to_transpose_partner(xr, px)) if px == py else (xr, lax.dynamic_slice_in_dim(jnp.moveaxis(lax.all_gather(jnp.moveaxis(xr, 2, 0), "x", axis=0, tiled=True), 0, 2) if px > 1 else xr, ry * lj, lj, axis=2))

def _pair_gemm_ns(xi, xj, ns_i: int):
    return (jnp.conj(xi[:, 0, :]).T @ xj[:, 0, :]) if ns_i == 1 else jnp.einsum("msi,mtj->sitj", jnp.conj(xi), xj)

def _pair_contract(al, ar_c, ns_i: int, v_q, has_v: bool, si: int, sj: int, al_f=None):
    if ns_i == 1:
        return al * ar_c
    if has_v:
        af = al_f if al_f is not None else jnp.transpose(al, (0, 2, 1, 3)).reshape(16, si, sj)
        return jnp.sum(af * _apply_vertex_pair_flat(jnp.transpose(ar_c, (0, 2, 1, 3)).reshape(16, si, sj), v_q, axis=0), axis=0)
    return jnp.einsum("sitj,sitj->ij", al, ar_c)

def _gram_subtiled_program(mesh, left, right, n_log: int, n_pad: int, ns: int, ridge_rel: float | None = None,
                           *, transposed: bool = False, real_sym: bool = False, has_vertex: bool = False):
    key = ("gram_subtiled", mesh, tuple(left), tuple(right), int(n_log), int(n_pad), int(ns), bool(transposed), bool(real_sym), bool(has_vertex))
    def _build():
        (l0, l1), (r0, r1), px, py, axes, ns_i = left, right, int(mesh.shape["x"]), int(mesh.shape["y"]), tuple(mesh.axis_names), int(ns)
        n_dev, li, lj = px * py, int(n_pad) // px, int(n_pad) // py
        nsi, nsj = _subtile_count(li, ns_i), _subtile_count(lj, ns_i)
        si, sj = -(-li // nsi), -(-lj // nsj); pi, pj = nsi * si - li, nsj * sj - lj
        def local(*args):
            x_loc, kq_q, (v_q, r_d) = args[0], args[1], ((args[2], args[3]) if has_vertex else (None, args[2]))
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            lam = (r_d / float(n_log)) * _trace_g_sharded_local(x_loc, kq_q, v_q, left, right, axes, n_dev)
            ix, iy = rx * li + jnp.arange(li, dtype=jnp.int32), ry * lj + jnp.arange(lj, dtype=jnp.int32)
            g0 = jnp.where(ix[:, None] == iy[None, :], jnp.where(ix < int(n_log), lam, 1.0)[:, None], 0.0).astype(jnp.float64 if real_sym else x_loc.dtype)
            g0 = g0.T if transposed else g0
            g0 = jnp.pad(g0, ((0, pj), (0, pi)) if transposed else ((0, pi), (0, pj))) if (pi or pj) else g0
            _p = lambda a, pad: jnp.pad(a, ((0, 0), (0, 0), (0, pad))) if pad else a
            def one_k(g_acc, ka):
                xli_a, xlj_a = _gather_1k_rc(x_loc[ka[0], l0:l1], px, py, lj, ry); xri_a, xrj_a = _gather_1k_rc(x_loc[ka[1], r0:r1], px, py, lj, ry)
                xli_a, xri_a, xlj_a, xrj_a = _p(xli_a, pi), _p(xri_a, pi), _p(xlj_a, pj), _p(xrj_a, pj)
                def do_bi(bi, gc):
                    ro = bi * si; xli, xri = lax.dynamic_slice_in_dim(xli_a, ro, si, axis=2), lax.dynamic_slice_in_dim(xri_a, ro, si, axis=2)
                    def do_bj(bj, gi):
                        co = bj * sj
                        d = _pair_contract(_pair_gemm_ns(xli, lax.dynamic_slice_in_dim(xlj_a, co, sj, axis=2), ns_i),
                                           jnp.conj(_pair_gemm_ns(xri, lax.dynamic_slice_in_dim(xrj_a, co, sj, axis=2), ns_i)), ns_i, v_q, has_vertex, si, sj)
                        d = jnp.real(d) if real_sym else d
                        return (lax.dynamic_update_slice(gi, lax.dynamic_slice(gi, (co, ro), (sj, si)) + d.T, (co, ro)) if transposed
                                else lax.dynamic_update_slice(gi, lax.dynamic_slice(gi, (ro, co), (si, sj)) + d, (ro, co)))
                    return lax.fori_loop(0, nsj, do_bj, gc)
                return lax.fori_loop(0, nsi, do_bi, g_acc), None
            g_out, _ = lax.scan(one_k, g0, (jnp.arange(x_loc.shape[0], dtype=jnp.int32), kq_q))
            return ((g_out[:lj, :li] if transposed else g_out[:li, :lj]) if (pi or pj) else g_out)[None], lam
        in_sp = (P(None, None, None, axes), P(), P(), P()) if has_vertex else (P(None, None, None, axes), P(), P())
        return jax.jit(shard_map(local, mesh=mesh, in_specs=in_sp, out_specs=(P(None, "y", "x") if transposed else P(None, "x", "y"), P()), check_vma=False))
    fn = _cached(key, _build)
    return fn if ridge_rel is None else _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=3 if has_vertex else 2)

def _x_trs_projector_closed(x_loc, kpts_h: np.ndarray, left, right, mesh, *, trs_parent_h=None, trs_is_conj_h=None) -> bool:
    ns, kp = int(x_loc.shape[2]), np.asarray(kpts_h, dtype=np.float64)
    if ns not in (1, 2, 4):
        return False
    km = np.full(len(kp), -1, dtype=np.int32)
    for k in range(len(kp)):
        s = kp + kp[k][None, :]; dist = np.max(np.abs(s - np.rint(s)), axis=1); j = int(np.argmin(dist))
        if dist[j] >= 1e-9: return False
        km[k] = j
    if not np.array_equal(km[km], np.arange(len(kp), dtype=np.int32)):
        return False
    pairs = [(k, int(km[k])) for k in range(len(kp))
             if k == int(km[k]) or (k < int(km[k]) and not (trs_parent_h is not None and trs_is_conj_h is not None and int(trs_parent_h[k]) == int(trs_parent_h[int(km[k])]) and bool(trs_is_conj_h[k]) != bool(trs_is_conj_h[int(km[k])])))]
    if not pairs:
        return True
    def _build_chk():
        axes, n_dev, py, (l0, l1), (r0, r1) = tuple(mesh.axis_names), int(mesh.devices.size), int(mesh.shape["y"]), left, right
        _s = (lambda a: ordered_psum(a, axes)) if n_dev > 1 else (lambda a: a)
        def _win(xw, ka, kb, v):
            def one(a):
                xa, xb = xw[a[0]], xw[a[1]]
                xbt = jnp.conj(xb) if ns == 1 else jnp.stack([-jnp.conj(xb[:, 1, :]), jnp.conj(xb[:, 0, :])] + ([-jnp.conj(xb[:, 3, :]), jnp.conj(xb[:, 2, :])] if ns == 4 else []), axis=1)
                ua, ub = jnp.einsum("wsi,wr->sir", jnp.conj(xa), _s(jnp.einsum("wsi,sir->wr", xa, v))), jnp.einsum("wsi,wr->sir", jnp.conj(xbt), _s(jnp.einsum("wsi,sir->wr", xbt, v)))
                return jnp.sqrt(_s(jnp.real(jnp.sum(jnp.abs(ua - ub) ** 2))) / jnp.maximum(0.5 * _s(jnp.real(jnp.sum(jnp.abs(ua) ** 2) + jnp.sum(jnp.abs(ub) ** 2))), 1e-30))
            return jnp.max(lax.map(one, (ka, kb)))
        def local(xl, ka, kb):
            rx, ry, nl = lax.axis_index("x"), lax.axis_index("y"), xl.shape[3]
            pi, si, ri = (((rx * py + ry) * nl + jnp.arange(nl, dtype=jnp.int32)).astype(jnp.float64))[None, :, None], jnp.arange(ns, dtype=jnp.float64)[:, None, None], jnp.arange(4, dtype=jnp.float64)[None, None, :]
            v = (jnp.cos((1.0 + 0.6180339887498949 * ri + 0.4142135623730951 * si) * (pi + 1.0)) + 1j * jnp.sin((0.7320508075688772 * (ri + 1.0) + 0.3027756377319946 * si) * (pi + 0.5))).astype(xl.dtype)
            err = _win(xl[:, l0:l1], ka, kb, v) if (l0, l1) == (r0, r1) else jnp.maximum(_win(xl[:, l0:l1], ka, kb, v), _win(xl[:, r0:r1], ka, kb, v))
            return _agreed_sum_small(err, axes, n_dev) / float(n_dev) if n_dev > 1 else err
        return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(None, None, None, axes), P(), P()), out_specs=P(), check_vma=False))
    ed = _cached(("trs_proj_check", mesh, tuple(left), tuple(right), ns), _build_chk)(x_loc, _rep_put(mesh, [a for a, _ in pairs], np.int32), _rep_put(mesh, [b for _, b in pairs], np.int32))
    val = float(ed.addressable_data(0)); ed.delete(); return bool(np.isfinite(val) and val <= 1e-12)

def _gram_gather_panels_program(mesh, n_pad: int, nk_trs: int | None = None):
    del nk_trs; px, py, axes = int(mesh.shape["x"]), int(mesh.shape["y"]), tuple(mesh.axis_names)
    return _cached(("gram_gather_panels", mesh, int(n_pad)), lambda: jax.jit(shard_map(
        lambda xl, ki: lax.map(lambda xk: _gather_1k_rc(xk, px, py, int(n_pad) // py, lax.axis_index("y")), xl[ki]),
        mesh=mesh, in_specs=(P(None, None, None, axes), P()), out_specs=(P(None, None, None, "x"), P(None, None, None, "y")), check_vma=False)))

def _gram_subtile_allq_program(mesh, left, right, n_log: int, n_pad: int, ns: int, nk_trs: int | None, n_q_grp: int | None,
                               si: int, sj: int, *, transposed: bool, k_blk: int | None = None, has_vertex: bool = False):
    del nk_trs, n_q_grp; kb_i = None if k_blk is None else max(1, int(k_blk))
    key = ("gram_subtile_allq", mesh, tuple(left), tuple(right), int(n_log), int(n_pad), int(ns), int(si), int(sj), bool(transposed), kb_i, bool(has_vertex))
    def _build():
        (l0, l1), (r0, r1), same_lr = left, right, (left == right)
        li, lj, ns_i, si_i, sj_i = int(n_pad) // int(mesh.shape["x"]), int(n_pad) // int(mesh.shape["y"]), int(ns), int(si), int(sj)
        def local(*args):
            xr_t, xc_t, tp, tc, kf, kb, hb, kq_g = args[:8]
            qv_g, lam_g, bi, bj = (args[8], args[9], args[10], args[11]) if has_vertex else (None, args[8], args[9], args[10])
            ro, co = jnp.minimum(bi * si_i, li - si_i), jnp.minimum(bj * sj_i, lj - sj_i)
            xri, xrj = lax.dynamic_slice_in_dim(xr_t[:, r0:r1], ro, si_i, axis=3), lax.dynamic_slice_in_dim(xc_t[:, r0:r1], co, sj_i, axis=3)
            xli, xlj = (xri, xrj) if same_lr else (lax.dynamic_slice_in_dim(xr_t[:, l0:l1], ro, si_i, axis=3), lax.dynamic_slice_in_dim(xc_t[:, l0:l1], co, sj_i, axis=3))
            ix, iy = lax.axis_index("x") * li + ro + jnp.arange(si_i, dtype=jnp.int32), lax.axis_index("y") * lj + co + jnp.arange(sj_i, dtype=jnp.int32)
            g_acc = jnp.where((ix[:, None] == iy[None, :])[None, :, :], jnp.where((ix < int(n_log))[None, :], lam_g[:, None], 1.0)[:, :, None], 0.0).astype(xr_t.dtype)
            q_in, nk_t = (kq_g, qv_g if qv_g is not None else jnp.zeros(kq_g.shape[0], dtype=jnp.int32)), int(xr_t.shape[0])
            blocked = (kb_i is not None and kb_i < nk_t)
            def _acc_k(al_k, k_full, ar_src, p0, lo_l, hi_l):
                al_f = jnp.transpose(al_k, (0, 2, 1, 3)).reshape(16, si_i, sj_i) if (ns_i != 1 and qv_g is not None) else None
                def one_q(qa):
                    kp = qa[0][k_full]; pr = tp[kp]
                    ar_c = jnp.conj(_apply_trs_pair_mat(ar_src[jnp.clip(pr - p0, 0, kb_i - 1)] if blocked else ar_src[pr], tc[kp], ns_i))
                    term = _pair_contract(al_k, ar_c, ns_i, qa[1], qv_g is not None, si_i, sj_i, al_f=al_f)
                    return jnp.where((pr >= lo_l) & (pr < hi_l), term, jnp.zeros_like(term)) if blocked else term
                return lax.map(one_q, q_in)
            def _scan(gc0, ar_src, p0, lo_l, hi_l):
                def one_t(gc, ka):
                    al_p = ar_src[ka[0]] if (same_lr and not blocked) else _pair_gemm_ns(xli[ka[0]], xlj[ka[0]], ns_i)
                    gc = gc + _acc_k(al_p, ka[1], ar_src, p0, lo_l, hi_l)
                    return lax.cond(ka[3], lambda g2: g2 + _acc_k(_apply_trs_pair_mat(al_p, jnp.bool_(True), ns_i), ka[2], ar_src, p0, lo_l, hi_l), lambda g2: g2, gc), None
                return lax.scan(one_t, gc0, (jnp.arange(nk_t, dtype=jnp.int32), kf, kb, hb))[0]
            if blocked:
                def one_blk(gc, b_i):
                    lo_l = b_i * kb_i; p0 = jnp.minimum(lo_l, nk_t - kb_i)
                    ar_b = lax.map(lambda a: _pair_gemm_ns(a[0], a[1], ns_i), (lax.dynamic_slice_in_dim(xri, p0, kb_i, axis=0), lax.dynamic_slice_in_dim(xrj, p0, kb_i, axis=0)))
                    return _scan(gc, ar_b, p0, lo_l, jnp.minimum(lo_l + kb_i, nk_t)), None
                g_out, _ = lax.scan(one_blk, g_acc, jnp.arange(-(-nk_t // kb_i), dtype=jnp.int32))
            else:
                g_out = _scan(g_acc, lax.map(lambda a: _pair_gemm_ns(a[0], a[1], ns_i), (xri, xrj)), 0, 0, nk_t)
            return jnp.transpose(g_out, (0, 2, 1)) if transposed else g_out
        out_sp = P(None, "y", "x") if transposed else P(None, "x", "y")
        return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(None, None, None, "x"), P(None, None, None, "y")) + (P(),) * (10 if has_vertex else 9), out_specs=out_sp, check_vma=False))
    return _cached(key, _build)

def _symmetrize_lower_to_full_face(g_face, mesh, *, transposed: bool = False, mb_eff: int | None = None, out_transposed: bool | None = None, out_complex: bool = False):
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py:
        raise ValueError(f"_symmetrize_lower_to_full_face requires a square mesh; got {px}x{py}")
    li, out_tr = int(g_face.shape[1]) // px, bool(transposed if out_transposed is None else out_transposed)
    mb_i = int(mb_eff) if (mb_eff is not None and int(mb_eff) < li) else 0
    def _build():
        in_sp, out_sp = (P(None, "y", "x") if transposed else P(None, "x", "y")), (P(None, "y", "x") if out_tr else P(None, "x", "y"))
        def local(g_in):
            rx, ry, idx = lax.axis_index("x"), lax.axis_index("y"), jnp.arange(li, dtype=jnp.int32)
            gm = jnp.transpose(g_in, (0, 2, 1)) if transposed else g_in
            r_g, c_g = ((((idx // mb_i) * px + rx) * mb_i + (idx % mb_i), ((idx // mb_i) * py + ry) * mb_i + (idx % mb_i)) if mb_i > 0 else (rx * li + idx, ry * li + idx))
            gf = jnp.where((r_g[:, None] >= c_g[None, :])[None, :, :], gm, jnp.conj(jnp.transpose(to_transpose_partner(gm, px), (0, 2, 1))))
            gf = gf.astype(jnp.complex128) if (out_complex and not jnp.issubdtype(gf.dtype, jnp.complexfloating)) else gf
            return jnp.transpose(gf, (0, 2, 1)) if out_tr else gf
        return jax.jit(shard_map(local, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False))
    return _cached(("gram_sym_lower_full", mesh, li, mb_i, bool(transposed), out_tr, bool(out_complex)), _build)(g_face)

def _assemble_gram_group_allq(x_loc, kq_grp_h: np.ndarray, lam_grp_h: np.ndarray, q_is_real_grp: list[bool], *,
                              mesh, left, right, n_log: int, n_pad: int, ns: int, k_indices: list[int],
                              trs_parent_h, trs_is_conj_h, transposed: bool, n_gpu_res: int = 1, lower_only: bool = False,
                              mb_eff: int | None = None, return_list: bool = False, room_bytes=None,
                              max_q_bucket: int | None = None, qv_grp_h: np.ndarray | None = None):
    nq, bkt = int(kq_grp_h.shape[0]), _bucket_q_group_size(int(kq_grp_h.shape[0]), max_q_bucket)
    has_v = (qv_grp_h is not None) and bool(np.any(np.asarray(qv_grp_h, dtype=np.int32) != 0)) and (int(ns) == 4)
    kq_p, lam_p = np.pad(kq_grp_h.astype(np.int32), ((0, bkt - nq), (0, 0)), mode="edge"), np.pad(lam_grp_h.astype(np.float64), (0, bkt - nq), constant_values=1.0)
    qv_p = np.pad(np.asarray(qv_grp_h, dtype=np.int32), (0, bkt - nq), constant_values=0) if has_v else None
    n_res, px, py = max(1, min(nq, int(n_gpu_res))), int(mesh.shape["x"]), int(mesh.shape["y"])
    li, lj = int(n_pad) // px, int(n_pad) // py
    k_idx_s, tp_h, tc_h, kf_h, kb_h, hb_h = _trs_gram_schedule(int(x_loc.shape[0]), k_indices, trs_parent_h, trs_is_conj_h)
    nk_t = len(k_idx_s)
    (nsi, kbi), (nsj, kbj) = _subtile_plan_allq(li, ns, nk_t, bkt, room_bytes=room_bytes), _subtile_plan_allq(lj, ns, nk_t, bkt, room_bytes=room_bytes)
    si, sj, k_blk, mb_i = -(-li // nsi), -(-lj // nsj), min(kbi, kbj), (int(mb_eff) if (px == py and mb_eff is not None and int(mb_eff) < li) else 0)
    if px == py and mb_i > 0 and (li % mb_i == 0) and si > mb_i and (si % mb_i != 0):
        si = sj = max(mb_i, (si // mb_i) * mb_i); nsi = nsj = -(-li // si)
    sp_p = P(None, "y", "x") if transposed else P(None, "x", "y"); face_sh, rep = NamedSharding(mesh, sp_p), NamedSharding(mesh, P())
    put_c = lambda a: device_put_process_local_cached(np.ascontiguousarray(a), rep)
    lam_d = device_put_process_local(np.ascontiguousarray(lam_p), rep)
    args_s = (put_c(tp_h), put_c(tc_h), put_c(kf_h), put_c(kb_h), put_c(hb_h), put_c(kq_p)) + ((put_c(qv_p),) if has_v else ()) + (lam_d,)
    xr_t = xc_t = None; g_res, spills, sq_h = [], [], (px == py and nsi == nsj and si == sj)
    try:
        xr_t, xc_t = _gram_gather_panels_program(mesh, n_pad, nk_t)(x_loc, put_c(np.asarray(k_idx_s, dtype=np.int32)))
        sub_fn = _gram_subtile_allq_program(mesh, left, right, n_log, n_pad, ns, nk_t, bkt, si, sj, transposed=transposed, k_blk=(k_blk if k_blk < nk_t else None), has_vertex=has_v)
        mir_fn = _cached(("gram_mirror_upper", mesh, bool(transposed)), lambda: jax.jit(shard_map(
            lambda g: jnp.conj(jnp.transpose(to_transpose_partner(g, px), (0, 2, 1))), mesh=mesh, in_specs=sp_p, out_specs=sp_p, check_vma=False))) if sq_h else None
        g_res = [_cached(("gram_zeros_face", mesh, int(n_pad), bool(transposed), bool(q_is_real_grp[iq])), lambda ro=bool(q_is_real_grp[iq]): jax.jit(
            lambda: jnp.zeros((1, int(n_pad), int(n_pad)), dtype=jnp.float64 if ro else jnp.complex128), out_shardings=face_sh))() for iq in range(n_res)]
        spills = [allocate_q_host_spill((1, int(n_pad), int(n_pad)), np.float64 if q_is_real_grp[iq] else np.complex128, face_sh, preallocate=True) for iq in range(n_res, nq)]
        def _write(sub_a, ri: int, cj: int, rl: int, cl: int):
            rs_q, rh_q, cs_q, ch_q = (cj, cl, ri, rl) if transposed else (ri, rl, cj, cl)
            rd, cd = _rep_put(mesh, rs_q, np.int32), _rep_put(mesh, cs_q, np.int32)
            for iq in range(nq):
                ro, qi = bool(q_is_real_grp[iq]), _rep_put(mesh, iq, np.int32)
                if iq < n_res:
                    g_res[iq] = _cached(("gram_sub_upd_res", mesh, bool(transposed), ro), lambda r=ro: jax.jit(shard_map(
                        lambda gr, gs, i, r0, c0: lax.dynamic_update_slice(gr, (lambda s: jnp.real(s) if r else s)(lax.dynamic_slice_in_dim(gs, i, 1, axis=0)), (jnp.int32(0), r0, c0)),
                        mesh=mesh, in_specs=(sp_p, sp_p, P(), P(), P()), out_specs=sp_p, check_vma=False), donate_argnums=(0,)))(g_res[iq], sub_a, qi, rd, cd)
                else:
                    sub_q = _cached(("gram_sub_ext_q", mesh, bool(transposed), ro), lambda r=ro: jax.jit(shard_map(
                        lambda gs, i: (lambda s: jnp.real(s) if r else s)(lax.dynamic_slice_in_dim(gs, i, 1, axis=0)), mesh=mesh, in_specs=(sp_p, P()), out_specs=sp_p, check_vma=False)))(sub_a, qi)
                    write_q_host_subtile(spills[iq - n_res], sub_q, rs=rs_q, rlo=0, rhi=rh_q, cs=cs_q, clo=0, chi=ch_q, q0=0, delete=True)
        for bi in range(nsi):
            bi_d = _rep_put(mesh, bi, np.int32)
            for bj in range((bi + 1) if sq_h else nsj):
                g_sub = g_up = None
                try:
                    g_sub = sub_fn(xr_t, xc_t, *args_s, bi_d, _rep_put(mesh, bj, np.int32))
                    ri, cj = min(bi * si, li - si), min(bj * sj, lj - sj); _write(g_sub, ri, cj, si, sj)
                    if sq_h and bi > bj and not ((lower_only and mb_i > 0 and ((cj + si - 1) // mb_i) < (ri // mb_i)) or (lower_only and px == 1 and (cj + si) <= ri)):
                        g_up = mir_fn(g_sub); _write(g_up, cj, ri, si, si)
                finally:
                    _del_all(g_up, g_sub)
        return (g_res, spills) if return_list else (g_res[0], spills)
    except Exception:
        _del_all(*g_res, *spills); raise
    finally:
        _del_all(xr_t, xc_t, lam_d)


# ── Zone 3: Uniform v_q & ridge_rel kernels (owners, sharded 1-q, lean LU adapter & mesh ops) ────────────────────────
def _q_program(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float | None = None, grad: bool = True, *, real_trim: bool = False, has_vertex: bool = False):
    key = ("q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), bool(grad), bool(real_trim), bool(has_vertex))
    def _build():
        axes, n_dev, occ, rtol = tuple(mesh.axis_names), int(mesh.devices.size), _occupied_mask(right, n_occ), float(_face_split._REAL_TOL)
        def local(*args):
            x, g_b, kq_b, c_b, wv_b, wx_b, real_b = args[:7]; p = 7
            trim_b = args[p] if real_trim else jnp.zeros_like(real_b); p += int(real_trim)
            qv_b = args[p] if has_vertex else None; r_d = args[p + int(has_vertex)]
            occ_j, eye = jnp.asarray(occ), jnp.eye(g_b.shape[-1], dtype=g_b.dtype)
            tr_all, qv_s = _trace_g(x, kq_b, left, right, q_vertex=qv_b), (qv_b if qv_b is not None else jnp.zeros(kq_b.shape[0], dtype=jnp.int32))
            def solve_q(qa):
                g, kqr, cq, rl, trq, wv, wx, is_t, vq = qa; va, gu, qd = (vq if qv_b is not None else 0), g + (1.0 - rl) * eye, (kqr, cq, trq, wv, wx)
                _sq = lambda gm: _solve_owner_q(gm, x, qd, occ_j, left=left, right=right, n_log=n_log, ridge_rel_d=r_d, grad=grad, vertex=va)
                if real_trim:
                    gp = gu[:n_log, :n_log]; im_m, re_m = jnp.max(jnp.abs(gp.imag)), jnp.max(jnp.abs(gp.real))
                    return lax.cond((is_t > 0.5) & jnp.isfinite(im_m) & jnp.isfinite(re_m) & (im_m < rtol * re_m), lambda gm: _sq(gm.real), _sq, gu)
                return _sq(gu)
            if not grad:
                a_b, rv, rx = lax.map(solve_q, (g_b, kq_b, c_b, real_b, tr_all, wv_b, wx_b, trim_b, qv_s))
                return _agreed_sum_small(jnp.stack([2.0 * jnp.sum(wv_b * rv), 2.0 * jnp.sum(wx_b * rx)]), axes, n_dev), a_b
            a_b, z_b, ta_b, tz_b, rv, rx, aa_b, za_b = lax.map(solve_q, (g_b, kq_b, c_b, real_b, tr_all, wv_b, wx_b, trim_b, qv_s))
            gx, _ = lax.scan(lambda acc, ga: (acc + _analytic_grad_one_q(x, ga[0], ga[1], ga[2], ga[3], ga[4], ga[5], ga[6], ga[7], ga[8], ga[9], left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=r_d, vertex=(ga[10] if qv_b is not None else 0)), None),
                             jnp.zeros_like(x), (kq_b, c_b, ta_b, tz_b, a_b, z_b, wv_b, wx_b, aa_b, za_b, qv_s))
            jp = jnp.stack([2.0 * jnp.sum(wv_b * rv), 2.0 * jnp.sum(wx_b * rx)])
            return (_agreed_sum_small(jp, axes, n_dev), ordered_psum(gx, axes)) if n_dev > 1 else (jp, gx)
        by_q = P(axes)
        in_sp = (P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None), by_q, by_q, by_q) + ((by_q,) if real_trim else ()) + ((by_q,) if has_vertex else ()) + (P(),)
        return jax.jit(shard_map(local, mesh=mesh, in_specs=in_sp, out_specs=(P(), P() if grad else P(axes, None, None)), check_vma=False))
    fn = _cached(key, _build)
    return fn if ridge_rel is None else _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=7 + int(real_trim) + int(has_vertex))

def _point_face_bridge(mesh, n_log: int, n_pad: int, n_rhs: int):
    def _build():
        px, py, axes = int(mesh.shape["x"]), int(mesh.shape["y"]), tuple(mesh.axis_names)
        p_pad, n_loc, v_sp, f_sp = _padded_extent(n_rhs, mesh), int(n_pad) // (px * py), P(axes, None), P(None, "x", "y")
        p_loc = p_pad // py
        return (jax.jit(shard_map(lambda v: lax.dynamic_slice_in_dim(lax.all_gather(jnp.pad(v, ((0, 0), (0, p_pad - int(n_rhs)))) if p_pad > int(n_rhs) else v, "y", axis=0, tiled=True) if py > 1 else (jnp.pad(v, ((0, 0), (0, p_pad - int(n_rhs)))) if p_pad > int(n_rhs) else v), lax.axis_index("y") * p_loc, p_loc, axis=1)[None], mesh=mesh, in_specs=v_sp, out_specs=f_sp, check_vma=False)),
                jax.jit(shard_map(lambda vf: lax.dynamic_slice_in_dim((lax.all_gather(vf[0].T, "y", axis=0, tiled=True).T if py > 1 else vf[0])[:, :int(n_rhs)], lax.axis_index("y") * n_loc, n_loc, axis=0), mesh=mesh, in_specs=f_sp, out_specs=v_sp, check_vma=False)))
    return _cached(("point_face_bridge", mesh, int(n_log), int(n_pad), int(n_rhs)), _build)

def _sharded_1q_programs(mesh, left, right, n_occ: int, n_log: int, n_pad: int, ridge_rel: float | None = None, *, card_bytes: float | None = None, has_vertex: bool = False) -> dict:
    key = ("sharded_1q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), int(n_pad), _contraction_tile_bytes(card_bytes))
    def _build():
        axes, n_dev, (l0, l1), (r0, r1), occ = tuple(mesh.axis_names), int(mesh.devices.size), left, right, _occupied_mask(right, n_occ)
        x_sp, v_sp, _s, _vf = P(None, None, None, axes), P(axes, None), ((lambda a: ordered_psum(a, axes)) if n_dev > 1 else (lambda a: a)), (lambda xl, vq: vq if int(xl.shape[2]) == 4 else 0)
        def _after_a(xl, al, bl, kq, vq, cq, lam, chk):
            occ_j, va, xlw, xrw = jnp.asarray(occ), _vf(xl, vq), xl[:, l0:l1], xl[kq][:, r0:r1]
            ta = _s(_forms(xlw, xrw, al, card_bytes=card_bytes, vertex=va))
            def _wr(_):
                ga = _rhs(xlw, xrw, jnp.conj(ta), card_bytes=card_bytes, vertex=va) + lam * al
                st = _agreed_sum_small(jnp.stack([jnp.sum(jnp.abs(al) ** 2), jnp.sum(jnp.abs(ga - bl) ** 2), jnp.sum(jnp.abs(bl) ** 2)]), axes, n_dev)
                return st[0], jnp.sqrt(st[1] / jnp.maximum(st[2], 1e-30))
            aa, rel = lax.cond(chk, _wr, lambda _: (_agreed_sum_small(jnp.sum(jnp.abs(al) ** 2), axes, n_dev), jnp.float64(0.0)), None)
            rv = cq - jnp.conj(ta); rvx = _agreed_sum_small(jnp.stack([jnp.sum(jnp.abs(rv) ** 2) + lam * aa, jnp.sum(jnp.abs(rv) ** 2 * occ_j)]), axes, n_dev) / float(n_dev)
            return ta, rvx[0], rvx[1], aa, _rhs(xlw, xrw, rv * occ_j, card_bytes=card_bytes, vertex=va), rel
        def _after_z(xl, zl, r2, kq, vq, lam, chk):
            va, xlw, xrw = _vf(xl, vq), xl[:, l0:l1], xl[kq][:, r0:r1]; tz = _s(_forms(xlw, xrw, zl, card_bytes=card_bytes, vertex=va))
            return tz, lax.cond(chk, lambda _: (lambda nd: jnp.sqrt(nd[0] / jnp.maximum(nd[1], 1e-30)))(_agreed_sum_small(jnp.stack([jnp.sum(jnp.abs(_rhs(xlw, xrw, jnp.conj(tz), card_bytes=card_bytes, vertex=va) + lam * zl - r2) ** 2), jnp.sum(jnp.abs(r2) ** 2)]), axes, n_dev)), lambda _: jnp.float64(0.0), None)
        return dict(
            rhs=jax.jit(shard_map(lambda xl, kq, vq, cq: _rhs(xl[:, l0:l1], xl[kq][:, r0:r1], cq, card_bytes=card_bytes, vertex=_vf(xl, vq)), mesh=mesh, in_specs=(x_sp, P(), P(), P()), out_specs=v_sp, check_vma=False)),
            after_a=jax.jit(shard_map(_after_a, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P(), P(), P()), out_specs=(P(), P(), P(), P(), v_sp, P()), check_vma=False)),
            after_z=jax.jit(shard_map(_after_z, mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P(), P()), out_specs=(P(), P()), check_vma=False)),
            matvec=jax.jit(shard_map(lambda xl, vl, kq, vq, lam: _rhs(xl[:, l0:l1], xl[kq][:, r0:r1], jnp.conj(_s(_forms(xl[:, l0:l1], xl[kq][:, r0:r1], vl, card_bytes=card_bytes, vertex=_vf(xl, vq)))), card_bytes=card_bytes, vertex=_vf(xl, vq)) + lam * vl, mesh=mesh, in_specs=(x_sp, v_sp, P(), P(), P()), out_specs=v_sp, check_vma=False)),
            grad_q=jax.jit(shard_map(lambda xl, al, zl, ta, tz, kq, vq, cq, wv, wx, aa, rd: _analytic_grad_one_q(xl, kq, cq, ta, tz, al, zl, wv, wx, aa, _agreed_sum_small(jnp.real(jnp.sum(jnp.conj(zl) * al)), axes, n_dev), left=left, right=right, occ_j=jnp.asarray(occ), n_log=n_log, ridge_rel=rd, card_bytes=card_bytes, vertex=_vf(xl, vq)), mesh=mesh, in_specs=(x_sp, v_sp, v_sp, P(), P(), P(), P(), P(), P(), P(), P(), P()), out_specs=x_sp, check_vma=False)))
    raw = _cached(key, _build)
    if has_vertex and ridge_rel is None:
        return raw
    ins, ex = ((lambda p: ()) if has_vertex else (lambda p: ((p, np.int32, 0),))), int(bool(has_vertex))
    cd, rd = (((np.bool_, True),) if ridge_rel is not None else ()), (((np.float64, float(ridge_rel)),) if ridge_rel is not None else ())
    return dict(rhs=_BoundArgsJit(raw["rhs"], mesh, insert_at=ins(2), n_base_args=3 + ex), after_a=_BoundArgsJit(raw["after_a"], mesh, insert_at=ins(4), trailing=cd, n_base_args=6 + ex),
                after_z=_BoundArgsJit(raw["after_z"], mesh, insert_at=ins(4), trailing=cd, n_base_args=5 + ex), matvec=_BoundArgsJit(raw["matvec"], mesh, insert_at=ins(3), n_base_args=4 + ex),
                grad_q=_BoundArgsJit(raw["grad_q"], mesh, insert_at=ins(6), trailing=rd, n_base_args=10 + ex))

def _mesh_programs(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float | None = None, *, has_vertex: bool = False) -> dict:
    key = ("mesh_q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), bool(has_vertex))
    def _build():
        axes, n_dev, (l0, l1), (r0, r1), occ = tuple(mesh.axis_names), int(mesh.devices.size), left, right, _occupied_mask(right, n_occ)
        by_q, mats, coup, v_sp = P(axes), P(axes, None, None), P(axes, None, None, None, None), ((P(axes),) if has_vertex else ())
        def _after(second: bool):
            def fn(*a):
                x, ab, kqb = a[:3]; qvb, cb, wvb, wxb, rd = a[3:8] if has_vertex else (None, a[3], a[4], a[5], a[6])
                occ_j, xl, tr, qvs = jnp.asarray(occ), x[:, l0:l1], _trace_g(x, kqb, left, right, q_vertex=qvb), (qvb if qvb is not None else jnp.zeros(kqb.shape[0], dtype=jnp.int32))
                def one_q(qa):
                    va, xr = (qa[2] if qvb is not None else 0), x[qa[1]][:, r0:r1]; r_v = qa[3] - jnp.conj(_forms(xl, xr, qa[0], vertex=va))
                    rv, rx = jnp.sum(jnp.abs(r_v) ** 2) + (rd / float(n_log)) * qa[4] * jnp.sum(jnp.abs(qa[0]) ** 2), jnp.sum(jnp.abs(r_v) ** 2 * occ_j)
                    return (rv, rx, _rhs(xl, xr, r_v * occ_j, vertex=va)) if second else (rv, rx)
                out = lax.map(one_q, (ab, kqb, qvs, cb, tr)); jp = _agreed_sum_small(jnp.stack([2.0 * jnp.sum(wvb * out[0]), 2.0 * jnp.sum(wxb * out[1])]), axes, n_dev)
                return (jp, out[2]) if second else jp
            return fn
        def _grad(*a):
            x, ab, zb, kqb = a[:4]; qvb, cb, wvb, wxb, rd = a[4:9] if has_vertex else (None, a[4], a[5], a[6], a[7])
            occ_j, xl, qvs = jnp.asarray(occ), x[:, l0:l1], (qvb if qvb is not None else jnp.zeros(kqb.shape[0], dtype=jnp.int32))
            gx, _ = lax.scan(lambda acc, ga: (acc + _analytic_grad_one_q(x, ga[0], ga[2], _forms(xl, x[ga[0]][:, r0:r1], ga[3], vertex=(ga[1] if qvb is not None else 0)), _forms(xl, x[ga[0]][:, r0:r1], ga[4], vertex=(ga[1] if qvb is not None else 0)),
                                                                         ga[3], ga[4], ga[5], ga[6], jnp.sum(jnp.abs(ga[3]) ** 2), jnp.real(jnp.sum(jnp.conj(ga[4]) * ga[3])), left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=rd, vertex=(ga[1] if qvb is not None else 0)), None),
                             jnp.zeros_like(x), (kqb, qvs, cb, ab, zb, wvb, wxb))
            return ordered_psum(gx, axes) if n_dev > 1 else gx
        q_in = (P(), mats, P(axes, None), *v_sp, coup, by_q, by_q, P())
        return dict(
            rhs=jax.jit(shard_map(lambda *a: lax.map(lambda q: _rhs(a[0][:, l0:l1], a[0][q[0]][:, r0:r1], q[2], vertex=(q[1] if has_vertex else 0)), (a[1], a[2] if has_vertex else jnp.zeros(a[1].shape[0], dtype=jnp.int32), a[3] if has_vertex else a[2])), mesh=mesh, in_specs=(P(), P(axes, None), *v_sp, coup), out_specs=mats, check_vma=False)),
            mid=jax.jit(shard_map(_after(True), mesh=mesh, in_specs=q_in, out_specs=(P(), mats), check_vma=False)),
            caps=jax.jit(shard_map(_after(False), mesh=mesh, in_specs=q_in, out_specs=P(), check_vma=False)),
            grad=jax.jit(shard_map(_grad, mesh=mesh, in_specs=(P(), mats, mats, P(axes, None), *v_sp, coup, by_q, by_q, P()), out_specs=P(), check_vma=False)))
    raw = _cached(key, _build)
    if ridge_rel is None:
        return raw
    ex, rd = int(bool(has_vertex)), ((np.float64, float(ridge_rel)),)
    return dict(rhs=raw["rhs"], mid=_BoundScalarJit(raw["mid"], mesh, rd, n_base_args=6 + ex), caps=_BoundScalarJit(raw["caps"], mesh, rd, n_base_args=6 + ex), grad=_BoundScalarJit(raw["grad"], mesh, rd, n_base_args=7 + ex))

def _col_inner_programs(mesh):
    def _build():
        axes, n_dev, rep = tuple(mesh.axis_names), int(mesh.devices.size), NamedSharding(mesh, P()); v_sp = P(axes, None)
        lc = jax.jit(shard_map(lambda a, b, s1, s2: (lambda o: (o, _agreed_sum_small(jnp.sum(jnp.abs(o) ** 2, axis=0), axes, n_dev)))(a * s1[None, :] + b * s2[None, :]), mesh=mesh, in_specs=(v_sp, v_sp, P(), P()), out_specs=(v_sp, P()), check_vma=False))
        dn = jax.jit(shard_map(lambda a, b: _agreed_sum_small(jnp.stack([jnp.sum(jnp.abs(a) ** 2, axis=0), jnp.sum(jnp.abs(b) ** 2, axis=0), jnp.real(jnp.sum(jnp.conj(a) * b, axis=0))], axis=0), axes, n_dev), mesh=mesh, in_specs=(v_sp, v_sp), out_specs=P(), check_vma=False))
        def _comb(a, b, s1, s2):
            def _c(v):
                arr = np.full(int(a.shape[1]), float(v), dtype=np.float64)
                return (device_put_process_local_cached(arr, rep), False) if arr.nbytes <= 65536 else (device_put_process_local(arr, rep), True)
            (d1, o1), (d2, o2) = (_c(s1) if isinstance(s1, (int, float)) else (s1, False)), (_c(s2) if isinstance(s2, (int, float)) else (s2, False))
            try: out, n2 = lc(a, b, d1, d2); n2.delete(); return out
            finally: _del_all(d1 if o1 else None, d2 if o2 else None)
        _st = lambda a, b, i: (lambda r: (r[i], r.delete())[0])(dn(a, b))
        return dict(lincomb_norm2=lc, dot_norms=dn, norm2=lambda v: _st(v, v, 0), dot_re=lambda a, b: _st(a, b, 2),
                    axpy=lambda x, p, al: _comb(x, p, 1.0, al), xpay=lambda x, p, al: _comb(x, p, 1.0, al),
                    sub=lambda a, b: _comb(a, b, 1.0, -1.0), copy=lambda v: _comb(v, v, 1.0, 0.0))
    return _cached(("pcg_ops", mesh), _build)

def _mesh_ops(mesh) -> dict:
    def _build():
        axes, n_dev, rep, f_xy = tuple(mesh.axis_names), int(mesh.devices.size), NamedSharding(mesh, P()), NamedSharding(mesh, P(None, "x", "y"))
        x_sp = P(None, None, None, axes)
        _fin = lambda a: jnp.all(lax.all_gather(jnp.all(jnp.isfinite(a)), axes, axis=0, tiled=False)) if n_dev > 1 else jnp.all(jnp.isfinite(a))
        from lxkit import device_copy
        as_face = jax.jit(lambda a: a, out_shardings=f_xy)

        def _copy_face(a):
            if isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer):
                sh = getattr(a, "sharding", None)
                if sh is not None and sh.is_equivalent_to(f_xy, a.ndim):
                    return device_copy(a, sharding=f_xy)
                tmp = as_face(a)
                return tmp if tmp is not a else device_copy(tmp, sharding=f_xy)
            return as_face(jnp.copy(a))

        return dict(
            as_face=as_face, copy_face=_copy_face,
            join_q=jax.jit(lambda *p: jnp.concatenate(p, axis=0), out_shardings=rep),
            gx_zeros=jax.jit(shard_map(jnp.zeros_like, mesh=mesh, in_specs=x_sp, out_specs=x_sp, check_vma=False)),
            gx_add=jax.jit(shard_map(lambda acc, p: acc + p, mesh=mesh, in_specs=(x_sp, x_sp), out_specs=x_sp, check_vma=False), donate_argnums=(0,)),
            fin_v=jax.jit(shard_map(_fin, mesh=mesh, in_specs=P(axes, None), out_specs=P(), check_vma=False)),
            fin_xy=jax.jit(shard_map(_fin, mesh=mesh, in_specs=P(None, "x", "y"), out_specs=P(), check_vma=False)),
            fin_yx=jax.jit(shard_map(_fin, mesh=mesh, in_specs=P(None, "y", "x"), out_specs=P(), check_vma=False)))
    return _cached(("mesh_ops", mesh), _build)

# ── Zone 4: L_q host staging, deduplicated PCG/IR & plan-driven Cholesky/LU evaluators ───────────────────────────────
def _stage_L_to_host(L_handle, mesh, *, host_dtype=None, as_spill: bool = False):
    from distrib_la import cholesky_handle_raw
    raw, is_csmp = cholesky_handle_raw(L_handle)
    src_dt, dst_dt, host_sh = np.dtype(raw.dtype), (np.dtype(raw.dtype) if host_dtype is None else np.dtype(host_dtype)), {}
    cast_d = (dst_dt != src_dt)
    for sh in raw.addressable_shards:
        ad, (m1, m2) = sh.data, (int(sh.data.shape[1]), int(sh.data.shape[2]))
        rs, buf = max(1, int(_HOST_STAGE_BYTES // max(1, m2 * dst_dt.itemsize))), np.empty(ad.shape, dtype=dst_dt)
        with jax.default_device(sh.device):
            if rs >= m1:
                src_a = _l_shard_cast_dev(sh.device, dst_dt)(ad) if cast_d else ad
                jax.block_until_ready(src_a); _parallel_copy_2d(buf[0], np.asarray(src_a)[0])
                if cast_d: src_a.delete()
            else:
                slicer = _l_shard_slice_dev(sh.device, rs, out_dtype=dst_dt if cast_d else None)
                for r0 in range(0, m1, rs):
                    r1, st = min(m1, r0 + rs), min(r0, m1 - rs); sl = slicer(ad, int(st))
                    try: jax.block_until_ready(sl); _parallel_copy_2d(buf[0, r0:r1, :], np.asarray(sl)[0, r0 - st:r0 - st + (r1 - r0), :])
                    finally: sl.delete()
        host_sh[sh.device] = buf
    if as_spill:
        sp = allocate_q_host_spill(tuple(int(s) for s in raw.shape), dst_dt, raw.sharding, preallocate=False); sp.put_slot_host(0, host_sh); return sp, is_csmp
    return host_sh, is_csmp

def _stage_L_from_host(host_shards, is_csmp: bool, *, mesh, n_pad: int, target_dtype=None):
    from distrib_la import wrap_cholesky_handle
    smap = host_shards.get_slot_host(0, agree=False) if is_q_spill(host_shards) else host_shards
    sharding, gshape, dev_sh = NamedSharding(mesh, P(None, "y", "x") if is_csmp else P(None, "x", "y")), (1, int(n_pad), int(n_pad)), []
    for dev in sharding.addressable_devices_indices_map(gshape).keys():
        buf = smap[dev]; o_dt = np.dtype(target_dtype) if target_dtype is not None else np.dtype(np.complex128 if np.issubdtype(np.dtype(buf.dtype), np.complexfloating) else np.float64)
        with jax.default_device(dev):
            dev_sh.append((dev, _put_striped_dev(buf, dev, axis=1, upd_fn=_l_shard_update_dev(dev), out_dtype=o_dt)))
    return wrap_cholesky_handle(put_local_device_shards(gshape, sharding, dev_sh), mesh=mesh, n=n_pad, nbatch=1, transposed_handle=is_csmp)

def _pcg_disp_gate(ridge_rel: float, g_max: float, n_moved: int) -> float:
    return float(_PCG_MAX_DISP) if int(n_moved) <= 4 else min(float(_PCG_MAX_DISP), 3.0 * math.sqrt(max(float(ridge_rel), 1e-16)) / max(1.0, 2.0 * math.pi * max(1.0, float(g_max))))

def _disp_stats(u_host: np.ndarray, u_ref, n_log: int) -> tuple[float, float, int]:
    if u_ref is None or u_ref.shape != u_host.shape:
        return 1.0, 1.0, int(n_log)
    pd = np.max(np.abs((u_host - u_ref + 0.5) % 1.0 - 0.5), axis=1); nmv = int(np.count_nonzero(pd > 0.0))
    return float(np.max(pd)), (float(np.sqrt(np.mean(pd * pd))) if nmv > 0 else 0.0), nmv

def _ir_refine_solve(matvec_fn, precond_fn, b_loc, mesh, *, rtol: float = 1e-12, xtol: float = 1e-6, rtol_floor: float = _PCG_RTOL_FLOOR, max_steps: int = 6):
    x0, x_sol = precond_fn(b_loc), None
    try:
        x_sol, ok, steps, rel = _batched_pcg_solve(matvec_fn, precond_fn, b_loc, x0, mesh, rtol=rtol, xtol=xtol, rtol_floor=rtol_floor, max_iters=int(max_steps), floor_rtol=max(float(rtol), 1e-10))
        return x_sol, ok, steps, rel
    finally:
        if x_sol is not x0: _safe_delete_arr(x0)

def _batched_pcg_solve(matvec_fn, precond_fn, b_loc, x0_loc, mesh, *, rtol: float = _PCG_RTOL, xtol: float = _PCG_XTOL,
                       rtol_floor: float = _PCG_RTOL_FLOOR, max_iters: int = _PCG_MAX_ITERS, floor_rtol: float = 0.0):
    ops, rep, nc = _col_inner_programs(mesh), NamedSharding(mesh, P()), int(b_loc.shape[1])
    ones_h = np.ones(nc, dtype=np.float64); own_c = ones_h.nbytes > 65536
    put_s = device_put_process_local if own_c else device_put_process_local_cached
    ones_d, neg_d, zeros_d = put_s(ones_h, rep), put_s(-ones_h, rep), put_s(np.zeros(nc, dtype=np.float64), rep)
    _dn = lambda a, b: (lambda d: (np.asarray(d.addressable_data(0), dtype=np.float64), d.delete())[0])(ops["dot_norms"](a, b))
    b_n2 = np.maximum(_dn(b_loc, b_loc)[0], 0.0); b_n, b_frob = np.sqrt(b_n2), float(np.sqrt(max(float(np.sum(b_n2)), 1e-30)))
    c_sc = np.maximum(b_n, max(1e-12 * float(np.max(b_n)), 1e-30))
    def _rel(rn2_a):
        rn2 = np.maximum(np.asarray(rn2_a, dtype=np.float64), 0.0); rn = np.sqrt(rn2)
        return rn, max(float(np.max(rn / c_sc)), float(np.sqrt(float(np.sum(rn2))) / b_frob))
    def _xrel(za, xa):
        h = _dn(za, xa); xn = np.sqrt(np.maximum(h[1], 0.0))
        return float(np.max(np.sqrt(np.maximum(h[0], 0.0)) / np.maximum(xn, max(1e-12 * float(np.max(xn)), 1e-30))))
    def _true_res(xa):
        mv = matvec_fn(xa); rt, rn2 = ops["lincomb_norm2"](b_loc, mv, ones_d, neg_d); mv.delete()
        rn, rv = _rel(rn2.addressable_data(0)); rn2.delete(); return rt, rn, rv
    def _fin(xa, ok, nit, rv, ra, za, pa):
        _del_all(pa if pa is not za else None, za, ra if ra is not b_loc else None)
        if ok and xa is x0_loc: xa, n2c = ops["lincomb_norm2"](xa, xa, ones_d, zeros_d); n2c.delete()
        if own_c: _del_all(ones_d, neg_d, zeros_d)
        return xa, ok, int(nit), float(rv)
    if x0_loc is not None:
        x = x0_loc; r, r_norm, rel = _true_res(x)
    else:
        x, n2z = ops["lincomb_norm2"](b_loc, b_loc, zeros_d, zeros_d); n2z.delete(); r, (r_norm, rel) = b_loc, _rel(b_n2)
    if rel <= rtol_floor: return _fin(x, True, 0, rel, r, None, None)
    z = precond_fn(r)
    if x0_loc is not None and rel <= rtol and _xrel(z, x) <= xtol: return _fin(x, True, 0, rel, r, z, None)
    p, rz_old = z, _dn(r, z)[2]
    rz_sc = np.maximum(np.maximum(rz_old, 0.0) / np.maximum((r_norm / c_sc) ** 2, 1e-24), 1e-30)
    tiny, restarts, it_done, max_it = 1e-30 * np.maximum(rz_sc, 1e-24 * float(np.max(rz_sc))), 0, 0, int(max_iters)
    def _verify(cit: int, zd=None):
        _safe_delete_arr(zd); rt, rnt, relt = _true_res(x)
        if relt <= rtol_floor: rt.delete(); return "ok", relt
        zt = precond_fn(rt)
        if relt <= max(rtol, floor_rtol) and _xrel(zt, x) <= xtol: _del_all(zt, rt); return "ok", relt
        rzt = _dn(rt, zt)[2]
        if restarts < _PCG_MAX_RESTARTS and cit < max_it and bool(np.any((rnt > _PCG_FREEZE_TOL * c_sc) & (rzt > tiny))):
            return "restart", (rt, rnt, relt, zt, rzt)
        _del_all(zt, rt); return "fail", relt
    while it_done < max_it:
        it_done += 1; w = matvec_fn(p); pw = _dn(p, w)[2]
        act = (r_norm > _PCG_FREEZE_TOL * c_sc) & (pw > tiny) & (rz_old > tiny)
        if not np.any(act):
            w.delete(); st, pl = _verify(it_done - 1)
            if st != "restart": return _fin(x, st == "ok", it_done - 1, pl, r, z, p)
            _del_all(p if p is not z else None, z, r if r is not b_loc else None)
            r, r_norm, rel, z, rz_old = pl; p, restarts, it_done = z, restarts + 1, it_done - 1; continue
        al = np.where(act, rz_old / np.where(act, pw, 1.0), 0.0)
        al_d, nal_d = device_put_process_local(al, rep), device_put_process_local(-al, rep)
        xn, xn2 = ops["lincomb_norm2"](x, p, ones_d, al_d); xn2.delete(); rn, rn2 = ops["lincomb_norm2"](r, w, ones_d, nal_d)
        _del_all(al_d, nal_d, x if x is not x0_loc else None, r if r is not b_loc else None, w)
        x, r = xn, rn; r_norm, rel = _rel(rn2.addressable_data(0)); rn2.delete()
        if restarts == 0 and it_done == 12 and rel > 1e-2: return _fin(x, False, it_done, rel, r, z, p)
        z_new = None if rel <= rtol_floor else precond_fn(r)
        if rel <= rtol_floor or (rel <= rtol and _xrel(z_new, x) <= xtol):
            st, pl = _verify(it_done, z_new)
            if st != "restart": return _fin(x, st == "ok", it_done, pl, r, z, p)
            _del_all(p if p is not z else None, z, r if r is not b_loc else None)
            r, r_norm, rel, z, rz_old = pl; p, restarts = z, restarts + 1; continue
        if it_done == max_it: z_new.delete(); break
        rz_n = _dn(r, z_new)[2]; bm = act & (rz_old > tiny)
        bd = device_put_process_local(np.where(bm, rz_n / np.where(bm, rz_old, 1.0), 0.0), rep)
        pn, pn2 = ops["lincomb_norm2"](z_new, p, ones_d, bd); _del_all(pn2, bd, p if p is not z else None, z); z, p, rz_old = z_new, pn, rz_n
    return _fin(x, False, it_done, rel, r, z, p)

def _mesh_setup(mesh, n_pad: int, n_q: int, card: float, held: float, *, entry_room: int | None = None) -> dict:
    from distrib_la import plan as linalg_plan
    key = (mesh, int(n_pad), int(n_q), float(card), MESH_SOLVER)
    hit = _STATE.get("mesh_setup")
    if hit is not None and hit["key"] == key:
        return hit
    _, width, refusal = route_verdict(n_pad, n_q, mesh, "mesh", card)
    name, _ = mesh_provider(mesh, n_pad); chol_plan = _plan_mesh_cholesky(mesh, name); chol_bk = None if chol_plan is None else chol_plan.backend
    use_chol, room, plan, ws = chol_bk is not None, 0, None, 0.0
    if refusal is None:
        room, ws, refusal = _mesh_ws_room(mesh, n_pad, card, held, width, use_chol, entry_room=entry_room, bucket=True)
        if refusal is None and not use_chol:
            try: plan = linalg_plan("solve_lu", mesh, backend=name, n=int(n_pad), batched_route="auto", budget_bytes=room)
            except (ValueError, RuntimeError) as err: refusal = " ".join(str(err).split())[:400]
    if refusal is not None:
        raise ValueError(f"GATE refine_face_route: got the whole-mesh route refused for {int(n_pad)} points and {int(n_q)} q: {refusal}; fix: --refine-face-route owners, square mesh, fewer points, or more devices")
    out = dict(key=key, plan=plan, width=int(width), provider=name, use_chol=use_chol, chol_backend=chol_bk, chol_plan=chol_plan, room=int(room), workspace=float(ws))
    _STATE["mesh_setup"] = out; return out

def _lu_fallback_solve(mesh, n_pad: int, card: float, held: float, entry_room, provider: str, q: int, rhs_loc,
                       to_face, from_face, build_gram_fn, reject_fn, pcg: dict, *, need_copy: bool, g_reuse=None,
                       extra_gpu_held: float = 0.0, release_extra_fn=None, allow_trial_reject: bool = False, why: str = ""):
    from distrib_la import lu_context_layouts as _lu_ctx_layouts, mesh_platform as _mplat, plan as linalg_plan
    from lxkit import memory as _lx_mem
    _release_L_host_entry(pcg["L_host"].pop(q, None)); pcg["u_ref"].pop(q, None)
    cp_b, ctx_lu = (2.0 if need_copy else 1.0) * 16.0 * float(n_pad * n_pad) / float(mesh.devices.size), float(_lx_mem.contexts(layouts=max(1, _lu_ctx_layouts(_mplat(mesh), cholesky=False))).fixed)
    def _chk(ex_h: float):
        av = float(card) - float(held) - float(ex_h) - ctx_lu - cp_b
        av = min(av, float(entry_room) - cp_b) if entry_room is not None else av
        if av < 0.0: return False, 0, cp_b, max(0.0, av + cp_b)
        rq = _lx_mem.bucket(int(av), step=256 << 20)
        try: ws = float(mesh_workspace_bytes(mesh, n_pad, rq, cholesky=False))
        except (ValueError, RuntimeError): return False, 0, cp_b, max(0.0, av + cp_b)
        return bool(ws <= av and cp_b + ws <= float(card) - ctx_lu), int(rq), float(cp_b + ws), float(av + cp_b)
    ok, lu_rm, need_b, av_b = _chk(extra_gpu_held)
    if (not ok) and extra_gpu_held > 0.0 and release_extra_fn is not None and not allow_trial_reject:
        release_extra_fn(); ok, lu_rm, need_b, av_b = _chk(0.0)
    if not ok:
        _safe_delete_arr(g_reuse); reject_fn(f"GATE refine_face_value: {why} for q={q} and LU fallback needs {need_b / 1e9:.2f} GB > available {av_b / 1e9:.2f} GB on the 'mesh' route")
    try: lu_plan = linalg_plan("solve_lu", mesh, backend=provider, n=n_pad, batched_route="auto", budget_bytes=lu_rm)
    except (ValueError, RuntimeError) as err:
        _safe_delete_arr(g_reuse); reject_fn(f"GATE refine_face_value: {why} for q={q} and LU fallback plan refused: {' '.join(str(err).split())[:200]}")
    g_lu, sf = (g_reuse if g_reuse is not None else build_gram_fn(q, transposed=False, real_sym=False)[0]), None
    try:
        sf = lu_plan.batched(_mesh_ops(mesh)["copy_face"](g_lu) if need_copy else g_lu, to_face(rhs_loc))
        sl = from_face(sf); _safe_delete_arr(sf); sf = None
        if not need_copy: _safe_delete_arr(g_lu); g_lu = None
        return sl, ("lu_fallback", lu_plan, g_lu if need_copy else None)
    except Exception:
        _del_all(sf, g_lu); raise

def _evaluate_on_mesh_cholesky(problem: RefineProblem, t: dict, x_loc, src: dict, u, mesh, n_log: int,
                               card: float, grad: bool, orbitals, chunk_bytes: int,
                               *, stage_L: str | bool = "auto", check_residual: bool = True,
                               allow_trial_reject: bool = False, plan: FacePlan | None = None):
    """Plan-driven point-sharded distributed Cholesky + recycled FP32 ``L_host`` PCG/IR + all-q TRS Gram."""
    from distrib_la import cholesky_factor, cholesky_solve
    left, right, ridge = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right), float(problem.ridge_rel)
    n_pad, n_q, (nk, nb, ns) = int(t["n_pad"]), int(t["n_q"]), (int(x_loc.shape[0]), int(x_loc.shape[1]), int(x_loc.shape[2]))
    n_dev, px, py = int(mesh.devices.size), int(mesh.shape["x"]), int(mesh.shape["y"])
    li, lj, entry_room = n_pad // px, n_pad // py, (plan.entry_room_bytes if plan is not None else _allocator_room())
    held = 32.0 * nk * nb * ns * n_pad / n_dev + float(_STATE.get("source_bytes", 0.0))
    setup = _mesh_setup(mesh, n_pad, n_q, card, held, entry_room=entry_room)
    chol_plan = setup.get("chol_plan") or _plan_mesh_cholesky(mesh, setup["provider"])
    chol_bk = setup.get("chol_backend") or (None if chol_plan is None else chol_plan.backend) or "native2d"
    use_trans = bool(plan.use_transposed) if plan is not None else bool(chol_plan is not None and chol_plan.supports_transposed)
    has_v = bool(t.get("has_vertex", False)) and ns == 4
    progs, m_ops, col_ops = _sharded_1q_programs(mesh, left, right, int(problem.n_occ), n_log, n_pad, card_bytes=card, has_vertex=True), _mesh_ops(mesh), _col_inner_programs(mesh)
    to_face, from_face = _point_face_bridge(mesh, n_log, n_pad, int(np.shape(problem.couplings)[1]))
    rep, ridge_d, chk_t, chk_f = NamedSharding(mesh, P()), _rep_put(mesh, ridge, np.float64), _rep_put(mesh, True, np.bool_), _rep_put(mesh, False, np.bool_)
    vq_dev = lambda q: _rep_put(mesh, t["qv_h"][q] if has_v else 0, np.int32)
    kpts_h = np.asarray(problem.kpts, dtype=np.float64)
    trim_m, trs_p, trs_c = _trim_q_mask(t["kq_h"], kpts_h), src.get("trs_parent_h"), src.get("trs_is_conj_h")
    if FACE_REAL_TRIM_Q and bool(np.any(trim_m)):
        tc, tk = src.setdefault("trs_closed_cache", {}), (left, right, kpts_h.tobytes())
        if tk not in tc: tc[tk] = bool(_x_trs_projector_closed(x_loc, kpts_h, left, right, mesh, trs_parent_h=trs_p, trs_is_conj_h=trs_c))
        q_is_real = [bool(trim_m[q] and tc[tk]) for q in range(n_q)]
    else:
        q_is_real = [False] * n_q

    g_max, n_loc = int(src.get("g_max", 1)), _agreed_max_local_devices(mesh)
    u_grid_proc = float(n_loc) * float(src["u_grid_host_bytes"]) if "u_grid_host_bytes" in src else _u_grid_spill_process_bytes(src)
    pre_spill, eval_ram = src.get("pre_spill_host_ram_proc"), [None]
    def _snap_ram() -> float:
        if eval_ram[0] is None: eval_ram[0] = _effective_host_ram_proc(mesh, pre_spill_ram=pre_spill, u_grid_proc=u_grid_proc)
        return float(eval_ram[0])
    _q_L_host_bytes = lambda q: ((4.0 if FACE_L_HOST_FP32 else 8.0) if q_is_real[q] else (8.0 if FACE_L_HOST_FP32 else 16.0)) * float(n_pad * n_pad) * float(n_loc) / float(n_dev)

    pcg_on, pcg_key = _pcg_recycle_enabled(n_pad, True), (mesh, n_pad, orbitals, left, right, ridge, t["kq_h"].tobytes(), t["qv_h"].tobytes())
    pcg = _STATE.get("pcg_cache")
    if pcg is None or pcg["key"] != pcg_key or pcg.get("reader") is not problem.read_psi_G:
        _RUNTIME.release_pcg_cache(pcg)
        hr_i = _snap_ram() if (pcg_on or FACE_GRAM_ALL_Q) else 0.0
        max_cq = _fit_budget(sorted(_q_L_host_bytes(q) for q in range(n_q)), max(0.0, _UNIFIED_HOST_FRACTION * hr_i - u_grid_proc)) if pcg_on else 0
        pcg = dict(key=pcg_key, reader=problem.read_psi_G, L_host={}, u_ref={}, a_prev={}, z_prev={}, coup_refs={},
                   host_ram_per_rank=hr_i / float(n_loc), host_ram_per_process=hr_i, max_cached_q=max_cq, disp_fail_min=float("inf"), u_last=None,
                   hits=0, refreshes=0, pcg_iters=0, ir_steps=0, pcg_skipped=0, l_stage_skipped=0, gram_gpu_res_q=0, trial_rejects=0, real_trim_solves=0, allq_gram_passes=0, max_rel_res=0.0)
        _STATE["pcg_cache"] = pcg

    u_host, crefs = np.asarray(u.addressable_data(0), dtype=np.float64), pcg["coup_refs"]
    coup_tag = next((k for k, v in crefs.items() if v is problem.couplings), None)
    if coup_tag is None:
        while len(crefs) >= _MAX_Q_TABLES:
            ot = next(iter(crefs)); crefs.pop(ot, None)
            for st in (pcg["a_prev"], pcg["z_prev"]): _del_all(*(st.pop(k) for k in [k for k in st if k[0] == ot]))
        coup_tag = _next_tag(); crefs[coup_tag] = problem.couplings

    tp_fn = _trace_g_sharded_batch_program(mesh, left, right, n_log, has_vertex=has_v)
    lam_d = tp_fn(x_loc, t["kq"], t["qv"], ridge_d) if has_v else tp_fn(x_loc, t["kq"], ridge_d)
    lam_all_h = np.asarray(lam_d.addressable_data(0), dtype=np.float64); lam_d.delete()
    if not pcg_on or stage_L is False:
        should_stage_L = False
    elif stage_L is True or (not grad) or pcg.get("u_last") is None or pcg["u_last"].shape != u_host.shape:
        should_stage_L = True
    else:
        _, d_rms_l, nmv_l = _disp_stats(u_host, pcg["u_last"], n_log)
        should_stage_L = (nmv_l <= 4) or (d_rms_l <= 4.0 * _pcg_disp_gate(ridge, g_max, nmv_l))

    def _reject(msg: str):
        if allow_trial_reject: pcg["trial_rejects"] = int(pcg.get("trial_rejects", 0)) + 1; raise TrialStepRejected(msg)
        raise ValueError(msg)
    _live_L_host_bytes = lambda: sum(_q_L_host_bytes(int(qk)) for qk in pcg["L_host"])
    live_g_spills_ref: list[list] = [[]]
    live_g_qs_ref: list[list[int]] = [[]]
    def _live_g_spills_bytes() -> float:
        gp, ql, sps = 16.0 * float(n_pad * n_pad) * float(n_loc) / float(n_dev), live_g_qs_ref[0], live_g_spills_ref[0]
        if len(ql) == len(sps):
            return sum((0.5 if q_is_real[qc] else 1.0) * gp for qc, sp in zip(ql, sps) if sp is not None)
        return sum(float(q_host_spill_nbytes(sp)) if is_q_spill(sp) else (sum(float(v.nbytes) for v in sp.values()) if isinstance(sp, dict) else 0.0) for sp in sps if sp is not None)
    def _cache_L(q: int, L_h):
        if not pcg_on: return
        if not should_stage_L: pcg["l_stage_skipped"] = int(pcg.get("l_stage_skipped", 0)) + 1; return
        _release_L_host_entry(pcg["L_host"].pop(q, None)); pcg["u_ref"].pop(q, None)
        hr = _snap_ram(); pcg["host_ram_per_process"], pcg["host_ram_per_rank"] = hr, hr / float(n_loc)
        host_cap, live_g_bytes = _UNIFIED_HOST_FRACTION * hr, _live_g_spills_bytes()
        if host_cap <= 0.0 or (u_grid_proc + live_g_bytes + _live_L_host_bytes() + _q_L_host_bytes(q)) > host_cap:
            return
        pcg["L_host"][q] = _stage_L_to_host(L_h, mesh, host_dtype=((np.float32 if q_is_real[q] else np.complex64) if FACE_L_HOST_FP32 else None), as_spill=True)
        pcg["u_ref"][q] = u_host.copy()
    def _build_1q(q: int, *, transposed=None, real_sym=None):
        kq_q = _rep_put(mesh, np.ascontiguousarray(t["kq_h"][q], dtype=np.int32))
        fn = _gram_subtiled_program(mesh, left, right, n_log, n_pad, ns, transposed=(use_trans if transposed is None else bool(transposed)), real_sym=(q_is_real[q] if real_sym is None else bool(real_sym)), has_vertex=has_v)
        return fn(x_loc, kq_q, vq_dev(q), ridge_d) if has_v else fn(x_loc, kq_q, ridge_d)
    _lu_fb = lambda q, rl, **kw: _lu_fallback_solve(mesh, n_pad, card, held, entry_room, setup["provider"], q, rl, to_face, from_face, _build_1q, _reject, pcg, allow_trial_reject=allow_trial_reject, **kw)

    def _chol_solve(q: int, rhs_l, g_in, *, need_cp: bool, ex_h: float = 0.0, rel_ex=None, why: str = "Cholesky factor not positive definite"):
        gf, Lq, sf, sl = (g_in if g_in is not None else _build_1q(q)[0]), None, None, None
        try:
            Lq, _ = cholesky_factor(gf, mesh=mesh, backend=chol_bk, transposed=use_trans, donate=use_trans)
            sf = cholesky_solve(Lq, to_face(rhs_l), mesh=mesh, backend=chol_bk, donate=True); sl = from_face(sf); _safe_delete_arr(sf); sf = None
            lr = Lq.raw if hasattr(Lq, "raw") else Lq
            if not (bool((m_ops["fin_yx"] if use_trans else m_ops["fin_xy"])(lr).addressable_data(0)) and bool(m_ops["fin_v"](sl).addressable_data(0))):
                raise ValueError("Cholesky factor/solve output is not positive definite (non-finite)")
            if not use_trans: _safe_delete_arr(gf); gf = None
            _cache_L(q, Lq); pcg["refreshes"] += 1
            if q_is_real[q]: pcg["real_trim_solves"] += 1
            return sl, Lq, False
        except (ValueError, RuntimeError) as err:
            _del_all(sf, sl, Lq)
            if "not positive definite" not in str(err).lower():
                if not use_trans: _safe_delete_arr(gf)
                raise
            if use_trans or q_is_real[q]: _safe_delete_arr(gf); gf = None
            sl, L_lu = _lu_fb(q, rhs_l, need_copy=need_cp, g_reuse=gf, extra_gpu_held=ex_h, release_extra_fn=rel_ex, why=why)
            return sl, L_lu, True

    def _pcg_ir(mv_fn, pre_fn, rhs_l, x0, *, disp: float, fp32: bool):
        if disp == 0.0:
            if not fp32: return pre_fn(rhs_l), True
            sol, ok, irn, _ = _ir_refine_solve(mv_fn, pre_fn, rhs_l, mesh); pcg["ir_steps"] += irn
            if not ok:
                s2, ok, itn, _ = _batched_pcg_solve(mv_fn, pre_fn, rhs_l, sol, mesh); pcg["pcg_iters"] += itn
                if s2 is not sol: _safe_delete_arr(sol)
                sol = s2
            return sol, ok
        sol, ok, itn, _ = _batched_pcg_solve(mv_fn, pre_fn, rhs_l, x0, mesh); pcg["pcg_iters"] += itn; return sol, ok

    j_v_acc, j_x_acc, gx_loc, a_list = 0.0, 0.0, (m_ops["gx_zeros"](x_loc) if grad else None), ([None] * n_q if not grad else None)

    def _finalize(q: int, kq_q, coup_q, b_loc, lam_q, L_q, a_loc, *, used_pcg: bool, disp: float, d_rms: float, n_mv: int, fp32: bool, ex_h: float = 0.0, rel_ex=None):
        nonlocal j_v_acc, j_x_acc, gx_loc
        vq_d, a_ret, z_ret = vq_dev(q), False, False
        ta = rv = rx = aa = r2 = rr = z_loc = zf = tz = rz = gxp = None
        def _chk_retry(sol, L_cur, is_lu, chk, rhs, call_fn, prev_k, label, need_cp):
            res_t = call_fn(sol, chk_t if chk else chk_f)
            if not chk: return sol, L_cur, is_lu, res_t
            rf = float(res_t[-1].addressable_data(0))
            if (not np.isfinite(rf) or rf > 1e-4) and allow_trial_reject and not is_lu:
                _del_all(*res_t, L_cur, sol if sol is not pcg[prev_k].get((coup_tag, q)) else None)
                sol, L_cur = _lu_fb(q, rhs, need_copy=need_cp, extra_gpu_held=ex_h, release_extra_fn=rel_ex, why=f"got {label} residual {rf:.3e}")
                is_lu, res_t = True, call_fn(sol, chk_t); rf = float(res_t[-1].addressable_data(0))
            pcg["max_rel_res"] = max(pcg["max_rel_res"], rf)
            if not np.isfinite(rf) or rf > 1e-4:
                _del_all(*res_t); _reject(f"GATE refine_face_value: got {label} residual {rf:.3e} for q={q} on the 'mesh' Cholesky route; want <= 1e-4")
            return sol, L_cur, is_lu, res_t
        try:
            is_lu = isinstance(L_q, tuple) and L_q[0] == "lu_fallback"; chk = bool(check_residual or used_pcg or is_lu)
            a_loc, L_q, is_lu, (ta, rv, rx, aa, r2, rr) = _chk_retry(a_loc, L_q, is_lu, chk, b_loc, lambda al, c: progs["after_a"](x_loc, al, b_loc, kq_q, vq_d, coup_q, lam_q, c), "a_prev", "solve", grad)
            rv_f, rx_f = float(rv.addressable_data(0)), float(rx.addressable_data(0))
            if not (np.isfinite(rv_f) and np.isfinite(rx_f)):
                _reject(f"GATE refine_face_value: got non-finite residual ({rv_f!r}, {rx_f!r}) for q={q} on the 'mesh' Cholesky route")
            j_v_acc += 2.0 * float(t["wv_h"][q]) * rv_f; j_x_acc += 2.0 * float(t["wx_h"][q]) * rx_f; _safe_delete_arr(b_loc); b_loc = None
            if grad:
                if is_lu:
                    zf = L_q[1].batched(L_q[2], to_face(r2)); z_loc = from_face(zf); _safe_delete_arr(zf); zf = None
                elif used_pcg and (disp > 0.0 or fp32):
                    z0 = None if disp == 0.0 else pcg["z_prev"].get((coup_tag, q))
                    zt, okz = _pcg_ir(lambda v: progs["matvec"](x_loc, v, kq_q, vq_d, lam_q), lambda r: from_face(cholesky_solve(L_q, to_face(r), mesh=mesh, backend=chol_bk, donate=True)), r2, z0, disp=disp, fp32=fp32)
                    if okz: z_loc = zt
                    else:
                        if n_mv > 4 and disp > 0.0: pcg["disp_fail_min"] = min(float(pcg["disp_fail_min"]), d_rms)
                        _del_all(zt if zt is not z0 else None, L_q); L_q = None
                        z_loc, L_q, flu = _chol_solve(q, r2, None, need_cp=False, ex_h=ex_h, rel_ex=rel_ex, why="adjoint Cholesky factor not positive definite")
                        if flu: is_lu, chk = True, True
                else:
                    zf = cholesky_solve(L_q, to_face(r2), mesh=mesh, backend=chol_bk, donate=True); z_loc = from_face(zf); _safe_delete_arr(zf); zf = None
                    if not bool(m_ops["fin_v"](z_loc).addressable_data(0)):
                        _del_all(z_loc, L_q); z_loc, L_q = _lu_fb(q, r2, need_copy=False, extra_gpu_held=ex_h, release_extra_fn=rel_ex, why="adjoint potrs output non-finite"); is_lu, chk = True, True
                z_loc, L_q, is_lu, (tz, rz) = _chk_retry(z_loc, L_q, is_lu, chk, r2, lambda zl, c: progs["after_z"](x_loc, zl, r2, kq_q, vq_d, lam_q, c), "z_prev", "adjoint solve", False)
                if pcg_on:
                    for ks, nv in (("a_prev", a_loc), ("z_prev", z_loc)):
                        ov = pcg[ks].get((coup_tag, q))
                        if ov is not None and ov is not nv: _safe_delete_arr(ov)
                        pcg[ks][(coup_tag, q)] = nv
                    a_ret = z_ret = True
                gxp = progs["grad_q"](x_loc, a_loc, z_loc, ta, tz, kq_q, vq_d, coup_q, _rep_put(mesh, t["wv_h"][q], np.float64), _rep_put(mesh, t["wx_h"][q], np.float64), aa, ridge_d)
                _safe_delete_arr(tz); tz = None; gx_loc = m_ops["gx_add"](gx_loc, gxp); _safe_delete_arr(gxp); gxp = None
            else:
                a_list[q] = col_ops["copy"](a_loc) if a_loc is pcg["a_prev"].get((coup_tag, q)) else a_loc; a_ret = True
        finally:
            _del_all(zf, b_loc, r2, ta, tz, rv, rx, aa, rr, rz, gxp, L_q,
                     None if (a_ret or a_loc is pcg["a_prev"].get((coup_tag, q))) else a_loc,
                     None if (z_ret or z_loc is pcg["z_prev"].get((coup_tag, q))) else z_loc)

    def _run_q(q: int, *, g_in=None, pcg_info=None, ex_h: float = 0.0, rel_ex=None) -> bool:
        cq = b_l = lam_q = L_q = a_l = None; handed = False
        try:
            kq_q, cq, lam_q = _rep_put(mesh, np.ascontiguousarray(t["kq_h"][q], dtype=np.int32)), _q_slice_on_device(problem.couplings, q, mesh), device_put_process_local(np.asarray(lam_all_h[q], dtype=np.float64), rep)
            b_l = progs["rhs"](x_loc, kq_q, vq_dev(q), cq)
            if pcg_info is not None:
                disp, d_rms, n_mv = pcg_info; le = pcg["L_host"][q]; f0 = le[0] if (isinstance(le, tuple) and le) else le
                dt0 = np.dtype(f0.dtype) if is_q_spill(f0) else (np.dtype(next(iter(f0.values())).dtype) if isinstance(f0, dict) and f0 else np.dtype(np.complex128))
                fp32 = dt0 in (np.dtype(np.float32), np.dtype(np.complex64))
                L_q, a0 = _stage_L_from_host(*le, mesh=mesh, n_pad=n_pad), (None if disp == 0.0 else pcg["a_prev"].get((coup_tag, q)))
                at, oka = _pcg_ir(lambda v: progs["matvec"](x_loc, v, kq_q, vq_dev(q), lam_q), lambda r: from_face(cholesky_solve(L_q, to_face(r), mesh=mesh, backend=chol_bk, donate=True)), b_l, a0, disp=disp, fp32=fp32)
                if not oka:
                    _del_all(at if at is not a0 else None)
                    if n_mv > 4 and disp > 0.0: pcg["disp_fail_min"] = min(float(pcg["disp_fail_min"]), d_rms)
                    return False
                a_l, handed = at, True; pcg["hits"] += 1
                _finalize(q, kq_q, cq, b_l, lam_q, L_q, a_l, used_pcg=True, disp=disp, d_rms=d_rms, n_mv=n_mv, fp32=fp32)
                return True
            if g_in is None:
                g_in, lam2 = _build_1q(q); _safe_delete_arr(lam_q); lam_q = lam2
            gu, g_in = g_in, None; a_l, L_q, _ = _chol_solve(q, b_l, gu, need_cp=grad, ex_h=ex_h, rel_ex=rel_ex); handed = True
            _finalize(q, kq_q, cq, b_l, lam_q, L_q, a_l, used_pcg=False, disp=1.0, d_rms=1.0, n_mv=n_log, fp32=False, ex_h=ex_h, rel_ex=rel_ex)
            return True
        finally:
            _del_all(g_in, cq, lam_q)
            if not handed: _del_all(b_l, L_q, None if a_l is pcg["a_prev"].get((coup_tag, q)) else a_l)

    pcg_cands, refresh_qs = [], []
    for q in range(n_q):
        if pcg_on and q in pcg["L_host"]:
            disp, d_rms, n_mv = _disp_stats(u_host, pcg["u_ref"].get(q), n_log); gate = _pcg_disp_gate(ridge, g_max, n_mv)
            if disp == 0.0 or (disp <= float(_PCG_MAX_DISP) and (n_mv <= 4 or (d_rms <= gate and disp <= 3.0 * gate and d_rms < 0.5 * float(pcg["disp_fail_min"])))):
                pcg_cands.append((q, disp, d_rms, n_mv))
            else:
                pcg["pcg_skipped"] += 1; refresh_qs.append(q)
        else:
            refresh_qs.append(q)

    try:
        for q, disp, d_rms, n_mv in pcg_cands:
            if n_mv > 4 and disp > 0.0 and d_rms >= 0.5 * float(pcg["disp_fail_min"]):
                pcg["pcg_skipped"] += 1; refresh_qs.append(q)
            elif not _run_q(q, pcg_info=(disp, d_rms, n_mv)):
                refresh_qs.append(q)
        refresh_qs.sort()
        if refresh_qs:
            nk_t = len(src["k_indices"])
            pan_b, pan_cap = 2 * nk_t * nb * ns * max(li, lj) * 16, _gram_panel_cap_bytes(card, setup.get("room"))
            want_aq = FACE_GRAM_ALL_Q and (len(refresh_qs) >= 2 or nk_t < nk)
            if want_aq and pan_b <= pan_cap:
                tile_b, g_tp = 16.0 * float(n_pad * n_pad) / float(n_dev), 16.0 * float(n_pad * n_pad) * float(n_loc) / float(n_dev)
                pk_ov = max(float(pan_b) + float(512 << 20), float(setup["workspace"]) + (0.0 if use_trans else tile_b) + float(256 << 20))
                gpu_r = max(0.0, 0.85 * float(card) - float(held) - _provider_contexts(mesh) - pk_ov)
                gpu_r = min(gpu_r, max(0.0, 0.85 * float(entry_room) - pk_ov)) if entry_room is not None else gpu_r
                mb_eff = None
                if use_trans and px == py and px > 1:
                    from distrib_la import potrf_effective_block
                    mb_eff = potrf_effective_block(n_pad, li, lj, px, py)
                _q_wt = lambda qsl, u_b: ((0.5 if q_is_real[qc] else 1.0) * u_b for qc in qsl)
                _gres_n = lambda qsl: max(1, _fit_budget(_q_wt(qsl, tile_b), gpu_r)) if FACE_GRAM_GPU_RESIDENT else 1
                if should_stage_L or _gres_n(refresh_qs) < len(refresh_qs):
                    for q in refresh_qs: _release_L_host_entry(pcg["L_host"].pop(q, None)); pcg["u_ref"].pop(q, None)
                hr_p = _snap_ram(); pcg["host_ram_per_process"], pcg["host_ram_per_rank"] = hr_p, hr_p / float(n_loc)
                aq_rm, idx = (setup.get("room") if (setup.get("room") and float(setup["room"]) > 0.0) else (gpu_r if gpu_r > 0.0 else None)), 0
                while idx < len(refresh_qs):
                    rem = refresh_qs[idx:]; ng_r = min(len(rem), _gres_n(rem))
                    gw = max(1, min(len(rem), ng_r + _fit_budget(_q_wt(rem[ng_r:], g_tp), max(0.0, _UNIFIED_HOST_FRACTION * hr_p - u_grid_proc - _live_L_host_bytes()))))
                    max_bkt = max(gw, int(pcg.get("allq_max_g_width", gw))); pcg["allq_max_g_width"] = max_bkt
                    grp = refresh_qs[idx:idx + gw]; idx += gw; ngg = min(ng_r, len(grp))
                    g_rl, g_sp = _assemble_gram_group_allq(
                        x_loc, np.ascontiguousarray(t["kq_h"][grp], dtype=np.int32), np.ascontiguousarray(lam_all_h[grp], dtype=np.float64), [q_is_real[q] for q in grp],
                        mesh=mesh, left=left, right=right, n_log=n_log, n_pad=n_pad, ns=ns, k_indices=src["k_indices"], trs_parent_h=trs_p, trs_is_conj_h=trs_c,
                        transposed=use_trans, n_gpu_res=ngg, lower_only=use_trans, mb_eff=mb_eff, return_list=True, room_bytes=aq_rm, max_q_bucket=max_bkt,
                        qv_grp_h=(np.ascontiguousarray(t["qv_h"][grp], dtype=np.int32) if has_v else None))
                    pcg["allq_gram_passes"] += 1; pcg["gram_gpu_res_q"] = int(pcg.get("gram_gpu_res_q", 0)) + ngg
                    def _rel_rem(rl=g_rl):
                        for ji in range(len(rl)): _safe_delete_arr(rl[ji]); rl[ji] = None
                    live_g_spills_ref[0], live_g_qs_ref[0] = g_sp, list(grp[ngg:])
                    try:
                        for iq, q in enumerate(grp):
                            g_in = (g_rl[iq], g_rl.__setitem__(iq, None))[0] if iq < ngg else (restore_q_host_spill_streaming(g_sp[iq - ngg], consume=True), g_sp.__setitem__(iq - ngg, None))[0]
                            ex_r = sum(float(ga.nbytes) / float(n_dev) for ga in g_rl if ga is not None and not ga.is_deleted())
                            _run_q(q, g_in=g_in, ex_h=ex_r, rel_ex=_rel_rem if ex_r > 0.0 else None)
                    finally:
                        live_g_spills_ref[0], live_g_qs_ref[0] = [], []; _del_all(*g_rl, *g_sp)
            else:
                if want_aq: log.info("refine_face: all-q TRS Gram panel hoisting disabled (%.2f GiB > cap %.2f GiB); falling back to 1-q subtiled Gram", pan_b / float(1 << 30), pan_cap / float(1 << 30))
                for q in refresh_qs: _run_q(q)
    except Exception:
        _safe_delete_arr(gx_loc)
        if a_list is not None:
            ca = tuple(pcg["a_prev"].values()); _del_all(*(a for a in a_list if a is not None and all(a is not c for c in ca)))
        raise

    pcg["u_last"] = u_host.copy(); _STATE["last_route"] = ("mesh", True)
    _STATE["last_mesh"] = dict(
        provider=chol_bk, algo="cholesky", width=1, groups=n_q, room=setup["room"], workspace=setup["workspace"],
        pcg_hits=pcg["hits"], pcg_refreshes=pcg["refreshes"], pcg_iters=pcg["pcg_iters"], ir_steps=pcg["ir_steps"],
        pcg_skipped=pcg["pcg_skipped"], l_stage_skipped=int(pcg.get("l_stage_skipped", 0)), gram_gpu_res_q=int(pcg.get("gram_gpu_res_q", 0)),
        trial_rejects=int(pcg.get("trial_rejects", 0)), real_trim_q=sum(1 for r in q_is_real if r),
        real_trim_solves=pcg["real_trim_solves"], allq_gram_passes=pcg["allq_gram_passes"], max_rel_res=pcg["max_rel_res"])
    return j_v_acc, j_x_acc, gx_loc, a_list

def _evaluate_on_mesh_lu(problem: RefineProblem, t: dict, x, mesh, n_log: int, card: float, grad: bool, *, entry_room: int | None = None):
    from distrib_la import batch_layout
    left, right, n_pad, n_q = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right), int(t["n_pad"]), int(t["n_q"])
    nk, nb, ns, n_rhs = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(np.shape(problem.couplings)[1])
    setup = _mesh_setup(mesh, n_pad, n_q, card, 32.0 * nk * nb * ns * n_log + float(_STATE.get("source_bytes", 0.0)), entry_room=entry_room)
    has_v, m_ops = bool(t.get("has_vertex", False)) and (ns == 4), _mesh_ops(mesh)
    progs, gram_fn, p_pad = _mesh_programs(mesh, left, right, int(problem.n_occ), n_log, has_vertex=has_v), _gram_program(mesh, left, right, n_log, has_vertex=has_v), _padded_extent(n_rhs, mesh)
    ridge_d, groups, j_v, j_x, gx_acc, a_parts = _rep_put(mesh, float(problem.ridge_rel), np.float64), _group_tables(t, problem, mesh, setup["width"]), 0.0, 0.0, None, []
    try:
        for grp in groups:
            w_g = int(grp["n_q"])
            to_f, from_f = _cached(("face_exchange", mesh, int(n_log), int(n_pad), int(n_rhs), w_g), lambda wg=w_g: (
                jax.jit(lambda a: jnp.pad(a[:wg], ((0, 0), (0, n_pad - n_log), (0, p_pad - n_rhs))), out_shardings=NamedSharding(mesh, P(None, "x", "y"))),
                jax.jit(lambda a: a[:, :n_log, :n_rhs], out_shardings=NamedSharding(mesh, P()))))
            g_g = a_f = a_r = a_b = z_f = z_r = z_b = b_b = b_r = r2_b = r2_r = jp = None
            try:
                g_g = gram_fn(x, grp["kq"], grp["qv"], t["idx_x"], t["idx_y"], ridge_d) if has_v else gram_fn(x, grp["kq"], t["idx_x"], t["idx_y"], ridge_d)
                b_b = progs["rhs"](x, grp["kq_b"], grp["qv_b"], grp["c_b"]) if has_v else progs["rhs"](x, grp["kq_b"], grp["c_b"])
                b_r = _everywhere(mesh)(b_b)
                if b_r is not b_b:
                    b_b.delete()
                b_b = None
                a_f = setup["plan"].batched(m_ops["copy_face"](g_g) if grad else g_g, to_f(b_r)); b_r.delete(); b_r = None
                if not grad: g_g.delete(); g_g = None
                a_r = from_f(a_f); a_f.delete(); a_f = None; a_b = batch_layout(a_r, mesh)
                qa_t = (x, a_b, grp["kq_b"], *(((grp["qv_b"],) if has_v else ())), grp["c_b"], grp["wv_b"], grp["wx_b"], ridge_d)
                if grad:
                    jp, r2_b = progs["mid"](*qa_t)
                    r2_r = _everywhere(mesh)(r2_b)
                    if r2_r is not r2_b:
                        r2_b.delete()
                    r2_b = None
                    z_f = setup["plan"].batched(g_g, to_f(r2_r)); _del_all(g_g, r2_r); g_g = r2_r = None
                    z_r = from_f(z_f); z_f.delete(); z_f = None; z_b = batch_layout(z_r, mesh)
                    if z_b is not z_r:
                        z_r.delete()
                    z_r = None
                    gxp = progs["grad"](x, a_b, z_b, grp["kq_b"], *(((grp["qv_b"],) if has_v else ())), grp["c_b"], grp["wv_b"], grp["wx_b"], ridge_d)
                    gx_acc = gxp if gx_acc is None else (lambda n: (gxp.delete(), n)[1])(gx_acc + gxp)
                else:
                    jp = progs["caps"](*qa_t); a_parts.append(a_r); a_r = None
                jph = np.asarray(jp.addressable_data(0), dtype=np.float64); j_v += float(jph[0]); j_x += float(jph[1])
            finally:
                _del_all(g_g, a_f, a_r, a_b, z_f, z_r, z_b, b_b, b_r, r2_b, r2_r, jp)
        a_out = None
        if not grad:
            a_all = a_parts[0] if len(a_parts) == 1 else m_ops["join_q"](*a_parts); a_out = batch_layout(a_all, mesh)
            if a_out is not a_all: a_all.delete()
            if len(a_parts) > 1: _del_all(*a_parts)
    except Exception:
        _del_all(gx_acc, *a_parts); raise
    _STATE["last_route"], _STATE["last_mesh"] = ("mesh", False), dict(provider=setup["provider"], width=setup["width"], groups=len(groups), room=setup["room"], workspace=setup["workspace"])
    return j_v, j_x, gx_acc, a_out

# ── Zone 5: Couplings staging, q-tables, unified exact dedup & band caps ─────────────────────────────────────────────
def _to_host_rep(arr, mesh) -> np.ndarray:
    if getattr(arr.sharding, "is_fully_replicated", False): return np.asarray(arr.addressable_data(0))
    if getattr(arr, "is_fully_addressable", True): return np.asarray(arr)
    rep_a = _everywhere(mesh)(arr)
    try: return np.asarray(rep_a.addressable_data(0))
    finally:
        if rep_a is not arr: _safe_delete_arr(rep_a)

def _on_this_process(a, mesh) -> np.ndarray:
    if not isinstance(a, jax.Array): return np.asarray(a)
    if a.nbytes <= _HOST_STAGE_BYTES: return _to_host_rep(a, mesh)
    sh = a.sharding; loc = sh.shard_shape(a.shape); parts = tuple(n // m for n, m in zip(a.shape, loc))
    room = _HOST_STAGE_BYTES // (math.prod(parts) * a.dtype.itemsize)
    if room < 1:
        raise ValueError(f"GATE refine_coupling_strip: got {_HOST_STAGE_BYTES} bytes, want at least {math.prod(parts) * a.dtype.itemsize} to transfer one value per shard.")
    tile = list(loc)
    for ax in reversed(range(a.ndim)):
        tile[ax] = min(loc[ax], room); room //= tile[ax]
    ts = tuple(int(v) for v in tile)
    take = _cached(("coupling_strip", mesh, sh, ts), lambda: jax.jit(
        shard_map(lambda x, st: lax.dynamic_slice(x, st, ts), mesh=sh.mesh, in_specs=(sh.spec, P()), out_specs=sh.spec, check_vma=False)
        if (isinstance(sh, NamedSharding) and not sh.is_fully_replicated) else (lambda x, st: lax.dynamic_slice(x, st, ts))))
    rep, lay, err, out = (NamedSharding(sh.mesh, P()) if isinstance(sh, NamedSharding) else sh), (lambda sz: tuple(x for pr in zip(parts, sz) for x in pr)), None, None
    try: out = np.empty(lay(loc), dtype=a.dtype)
    except MemoryError as exc: err = exc
    agree_io_error(err, path="FACE couplings", stage="allocate host table")
    for idx in np.ndindex(tuple(-(-n // t) for n, t in zip(loc, tile))):
        st = tuple(min(i * t, n - t) for i, t, n in zip(idx, tile, loc))
        dst = tuple(s for b, t in zip(st, tile) for s in (slice(None), slice(b, b + t)))
        blk = take(a, device_put_process_local_cached(np.asarray(st, dtype=np.int64), rep))
        try:
            src_h, dv = _to_host_rep(blk, mesh).reshape(lay(tile)), out[dst]
            if dv.squeeze().ndim == 0: dv[...] = src_h
            else: _parallel_copy_2d(dv.squeeze(), src_h.squeeze())
            del src_h
        except Exception as exc: err = exc
        finally:
            if blk is not a: _safe_delete_arr(blk)
        agree_io_error(err, path="FACE couplings", stage="stage host strip")
    return out.reshape(a.shape)

def _put_q_array_chunked(arr_h: np.ndarray, sharding) -> jax.Array:
    c = np.ascontiguousarray(arr_h)
    if c.nbytes <= _HOST_STAGE_BYTES or c.ndim < 1 or c.shape[0] <= 1:
        return device_put_process_local(c, sharding)
    nq, qs, parts = int(c.shape[0]), max(1, int(_HOST_STAGE_BYTES // max(1, c.nbytes // int(c.shape[0])))), []
    for q0 in range(0, nq, qs):
        p = device_put_process_local(np.ascontiguousarray(c[q0:min(nq, q0 + qs)]), sharding); jax.block_until_ready(p); parts.append(p)
    out = jnp.concatenate(parts, axis=0); _del_all(*parts); return out

def _put_batched(arr_h: np.ndarray, mesh):
    from distrib_la import batch_layout
    tmp = _put_q_array_chunked(np.ascontiguousarray(arr_h), NamedSharding(mesh, P())); b = batch_layout(tmp, mesh)
    if b is not tmp: _safe_delete_arr(tmp)
    return b

def _owner_probe_batch(c, mesh, nq: int, nr: int):
    from distrib_la import batch_layout
    if not isinstance(c, jax.Array):
        return _put_batched(np.ascontiguousarray(c[:nq, ..., :nr], dtype=np.complex128), mesh)
    pad, by_q = (-int(nq)) % int(mesh.devices.size), NamedSharding(mesh, P(tuple(mesh.axis_names)))
    if c.shape[0] == int(nq) and c.shape[-1] == int(nr) and c.dtype == jnp.complex128:
        if not pad and c.sharding.is_equivalent_to(by_q, c.ndim): return c
        if c.sharding.is_fully_replicated: return batch_layout(c, mesh)
    return _cached(("owner_probe_batch", mesh, int(nq), int(nr)), lambda: jax.jit(lambda x: jnp.pad(x[:int(nq), ..., :int(nr)].astype(jnp.complex128), ((0, pad),) + ((0, 0),) * 4), out_shardings=by_q))(c)

def _q_slice_on_device(couplings, q: int, mesh) -> jax.Array:
    rep = NamedSharding(mesh, P())
    if not isinstance(couplings, jax.Array):
        return _put_q_array_chunked(np.ascontiguousarray(np.asarray(couplings[int(q)], dtype=np.complex128)), rep)
    return _cached(("slice_one_q", mesh), lambda: jax.jit(lambda a, qi: lax.dynamic_index_in_dim(a, qi, axis=0, keepdims=False), out_shardings=rep))(couplings, _rep_put(mesh, q, np.int32))

def _q_slice_host(couplings, q: int, mesh) -> np.ndarray:
    if not isinstance(couplings, jax.Array):
        return np.ascontiguousarray(np.asarray(couplings[int(q)], dtype=np.complex128))
    sl = _q_slice_on_device(couplings, q, mesh); out = np.ascontiguousarray(np.asarray(sl.addressable_data(0), dtype=np.complex128)); sl.delete(); return out

def _q_tables(problem: RefineProblem, mesh, n_log: int, *, for_mesh: bool = False) -> dict:
    slots, qv_h = _STATE.setdefault("q_tables", {}), _q_vertex_host(problem); qv_b = qv_h.tobytes()
    for k_qt, hit in list(slots.items()):
        if isinstance(hit, tuple) and len(hit) >= 3 and hit[0] is problem.couplings and hit[2].get("kq_ref") is problem.kq and hit[2].get("qv_bytes") == qv_b and hit[2].get("mesh") == mesh and hit[2].get("for_mesh") == bool(for_mesh):
            if hit[1] == int(n_log): return hit[2]
            _release_q_table_entry(slots.pop(k_qt, None))
    while len(slots) >= _MAX_Q_TABLES:
        _release_q_table_entry(slots.pop(next(iter(slots))))
    rep, (r0, r1) = NamedSharding(mesh, P()), (int(v) for v in problem.right)
    no, kq, w, c_raw = max(0, min(int(problem.n_occ), r1) - r0), np.asarray(problem.kq, dtype=np.int32), np.asarray(problem.q_weight, dtype=np.float64), problem.couplings
    n_q = len(w)
    if isinstance(c_raw, jax.Array) and not getattr(c_raw, "is_fully_addressable", True):
        nfn = _cached(("q_slice_norms", mesh, no), lambda: jax.jit(lambda cq: jnp.stack([jnp.sum(jnp.abs(cq) ** 2), jnp.sum(jnp.abs(cq[..., :no]) ** 2) if no > 0 else jnp.float64(0.0)]), out_shardings=rep))
        norm_v = norm_x = 0.0; c_host = None
        for q in range(n_q):
            cq = _q_slice_on_device(c_raw, q, mesh); nvx = nfn(cq); h = np.asarray(nvx.addressable_data(0), dtype=np.float64); _del_all(nvx, cq)
            norm_v += float(w[q]) * float(h[0]); norm_x += float(w[q]) * float(h[1])
    else:
        c_host = np.asarray(_on_this_process(c_raw, mesh), dtype=np.complex128)[:n_q]
        norm_v, norm_x = float(np.sum(w * np.sum(np.abs(c_host) ** 2, axis=(1, 2, 3, 4)))), (float(np.sum(w * np.sum(np.abs(c_host[..., :no]) ** 2, axis=(1, 2, 3, 4)))) if no > 0 else 0.0)
    wv, wx, trim_h, n_pad = 0.5 * w / norm_v, (0.5 * w / norm_x if no > 0 else np.zeros_like(w)), _trim_q_mask(kq, np.asarray(problem.kpts, dtype=np.float64)), _padded_extent(n_log, mesh, for_mesh=for_mesh)
    idx = np.arange(n_pad, dtype=np.int32)
    out = dict(kq=_put_q_array_chunked(kq, rep), qv=_put_q_array_chunked(qv_h, rep), n_pad=n_pad, no=no, norm_v=norm_v, norm_x=norm_x, n_q=n_q,
               kq_h=kq, qv_h=qv_h, has_vertex=bool(np.any(qv_h != 0)), wv_h=wv, wx_h=wx, w_h=w, trim_h=trim_h, kq_ref=problem.kq, qv_bytes=qv_b, mesh=mesh, for_mesh=bool(for_mesh),
               idx_x=device_put_process_local(idx, NamedSharding(mesh, P("x"))), idx_y=device_put_process_local(idx, NamedSharding(mesh, P("y"))))
    if not for_mesh:
        out.update(kq_b=_put_batched(kq, mesh), qv_b=_put_batched(qv_h, mesh), c_b=_owner_probe_batch(c_raw if isinstance(c_raw, jax.Array) else c_host, mesh, n_q, r1 - r0),
                   wv_b=_put_batched(wv, mesh), wx_b=_put_batched(wx, mesh), real_b=_put_batched(np.ones(n_q, dtype=np.float64), mesh), trim_b=_put_batched(trim_h.astype(np.float64), mesh))
    slots[(_next_tag(), mesh, bool(for_mesh))] = (problem.couplings, int(n_log), out); return out

def _group_tables(t: dict, problem: RefineProblem, mesh, width: int) -> list:
    from distrib_la import batch_layout
    n_q, w = int(t["n_q"]), max(1, min(int(width), int(t["n_q"])))
    if w >= n_q and "c_b" in t: return [t]
    groups = t.setdefault("groups", {})
    if w not in groups:
        rep, c, made = NamedSharding(mesh, P()), np.asarray(_on_this_process(problem.couplings, mesh), dtype=np.complex128), []
        for q0 in range(0, n_q, w):
            sl = slice(q0, min(q0 + w, n_q)); kqd, qvd = _put_q_array_chunked(t["kq_h"][sl], rep), _put_q_array_chunked(t["qv_h"][sl], rep)
            made.append(dict(n_q=sl.stop - sl.start, kq=kqd, qv=qvd, kq_b=batch_layout(kqd, mesh), qv_b=batch_layout(qvd, mesh), c_b=_put_batched(c[sl], mesh), wv_b=_put_batched(t["wv_h"][sl], mesh), wx_b=_put_batched(t["wx_h"][sl], mesh)))
        _drop_tree(groups); groups[w] = made
    return groups[w]

def _occupied_window(problem: RefineProblem) -> tuple[int, int]:
    r0, r1 = (int(v) for v in problem.right); return r0, min(max(int(problem.n_occ), r0), r1)

def _take_band_axis(x, idx_np: np.ndarray, mesh, *, point_sharded: bool):
    idx = np.asarray(idx_np, dtype=np.int32).reshape(-1)
    if len(idx) == int(x.shape[1]) and np.array_equal(idx, np.arange(len(idx), dtype=np.int32)): return x
    sp, rep = (P(None, None, None, tuple(mesh.axis_names)) if point_sharded else P()), NamedSharding(mesh, P())
    fn = _cached(("take_band_axis", mesh, bool(point_sharded)), lambda: jax.jit(shard_map(lambda a, i: jnp.take(a, i, axis=1), mesh=mesh, in_specs=(sp, P()), out_specs=sp, check_vma=False)))
    own = idx.nbytes > 65536; id_d = device_put_process_local(idx, rep) if own else device_put_process_local_cached(idx, rep)
    try: return fn(x, id_d)
    finally:
        if own: id_d.delete()

def _exact_dedup_plan(exact: RefineProblem, l0: int, l1: int, o0: int, o1: int) -> dict | None:
    nl, no = int(l1) - int(l0), int(o1) - int(o0)
    if nl <= 0 or no <= 0: return None
    reader, car = exact.read_psi_G, getattr(exact.read_psi_G, "sharded_carrier", None)
    carried, ro = (car[0], int(car[1])) if (car is not None and len(car) >= 2) else (None, 0)
    if carried is not None and carried.row_scale is not None:
        hi = ro + max(int(l1), int(o1))
        if len(carried.row_scale) < hi or not bool(np.all(carried.row_scale[ro + min(int(l0), int(o0)):hi] == 1.0)): return None
    def _fin(jm_a, om_a, nu: int, oij=None, sr=None, view: bool = False):
        jm, om = np.asarray(jm_a, dtype=np.int32).reshape(-1), np.asarray(om_a, dtype=np.int32).reshape(-1)
        omap = {int(u): j for j, u in enumerate(om)}; l2o = np.array([omap.get(int(u), -1) for u in jm], dtype=np.int32)
        if sr is None and not view:
            sr = np.full(int(nu), -1, dtype=np.int64)
            for base, arr in ((int(l0), jm), (int(o0), om)):
                for i, u in enumerate(arr):
                    if sr[int(u)] < 0: sr[int(u)] = base + i
            if np.any(sr < 0): return None
        return dict(n_unique=int(nu), judged_in_unique=jm, occ_in_unique=om, occ_in_judged=None if oij is None else np.asarray(oij, dtype=np.int32).reshape(-1),
                    left_to_occ=l2o, src_rows=None if sr is None else np.asarray(sr, dtype=np.int64), use_unique_view=bool(view))
    if carried is not None and all(getattr(carried, a, None) is not None for a in ("unique_exact_bands", "judged_in_unique", "occ_in_unique", "exact_unique_offset")) and int(l0) == 0 and int(l1) == len(carried.judged_in_unique) and int(o0) == int(l1) and int(o1) == int(l1) + len(carried.occ_in_unique):
        return _fin(carried.judged_in_unique, carried.occ_in_unique, len(carried.unique_exact_bands), getattr(carried, "occ_in_judged", None), view=True)
    dedup = getattr(reader, "exact_dedup", None)
    if dedup is not None and len(dedup) >= 3 and int(l0) == 0 and int(l1) == len(dedup[1]) and int(o0) == int(l1) and int(o1) == int(l1) + len(dedup[2]):
        return _fin(dedup[1], dedup[2], len(dedup[0]), dedup[3] if len(dedup) >= 4 else None)
    b_ids = getattr(reader, "band_indices", None)
    b_ids = getattr(reader, "exact_band_ids", None) if b_ids is None else b_ids
    if b_ids is not None and len(ids := np.asarray(b_ids, dtype=np.int64).reshape(-1)) >= max(int(l1), int(o1)):
        pos_of, sr_l = {}, []
        def _m(base: int, cnt: int):
            out_i = np.empty(cnt, dtype=np.int32)
            for i in range(cnt):
                bi = int(ids[base + i]); p = pos_of.get(bi)
                if p is None: p = len(sr_l); pos_of[bi] = p; sr_l.append(base + i)
                out_i[i] = p
            return out_i
        return _fin(_m(int(l0), nl), _m(int(o0), no), len(sr_l), sr=sr_l)
    return None

def _unique_exact_problem(exact: RefineProblem, plan: dict) -> RefineProblem:
    reader, nu, car = exact.read_psi_G, int(plan["n_unique"]), getattr(exact.read_psi_G, "sharded_carrier", None)
    if car is not None:
        carried, ro, _, sk, ic, kp_m = car
        if plan["use_unique_view"]: uv = carried.unique_exact_view()
        else:
            from .refine_sketch import ShardedCarriedBands
            sl = int(ro) + np.asarray(plan["src_rows"], dtype=np.int64)
            uv = ShardedCarriedBands(carried.local_data, n_rows=nu, rows_per_dev=carried.rows_per_dev, mesh=carried.mesh, local_ords=carried.local_ords,
                                     row_map=(sl if carried.row_map is None else carried.row_map[sl]), row_scale=(np.ones(nu, dtype=np.float64) if carried.row_scale is None else carried.row_scale[sl]), raw_n_rows=carried.raw_n_rows)
        def read_u(k):
            ki = int(k); arr = uv.gather_rows_lockstep(int(sk[ki]), 0, nu)
            if bool(ic[ki]):
                from .refine_sketch import apply_trs_G
                kp = int(kp_m[ki]); arr = apply_trs_G(arr, exact.miller[kp], exact.live[kp], exact.kpts[kp], exact.miller[ki], exact.live[ki], exact.kpts[ki])
            return arr
        read_u.psi_shape, read_u.sharded_carrier = (nu, int(uv.n_s), int(uv.n_g)), (uv, 0, nu, sk, ic, kp_m)
    else:
        sr = np.asarray(plan["src_rows"], dtype=np.int64); read_u = lambda k: np.asarray(reader(int(k)), dtype=np.complex128)[sr]
        if getattr(reader, "psi_shape", None) is not None: read_u.psi_shape = (nu, int(reader.psi_shape[1]), int(reader.psi_shape[2]))
    for attr in ("trs_k_indices", "trs_k_parent_pos", "trs_k_is_conj", "trs_k_minus"):
        if getattr(reader, attr, None) is not None: setattr(read_u, attr, getattr(reader, attr))
    return exact._replace(read_psi_G=read_u, left=(0, nu), right=(0, nu), n_occ=nu)

def _band_caps(exact: RefineProblem, a_b, u, n_log: int, mesh, *, sharded_a: list | None = None, n_pad: int | None = None,
               orbitals="direct", chunk_bytes: int = 24 << 20, card: float | None = None) -> np.ndarray:
    (l0, l1), (o0, o1) = (int(v) for v in exact.left), _occupied_window(exact)
    nk, nl, no = len(np.asarray(exact.kpts)), l1 - l0, o1 - o0
    if o1 <= o0: return np.zeros((nk, nl, 3), dtype=np.float64)
    qv_h, axes, n_dev = _q_vertex_host(exact), tuple(mesh.axis_names), int(mesh.devices.size)
    _stats = lambda ck, ch: jnp.stack([jnp.sum(jnp.abs(ck) ** 2, axis=(1, 2)), jnp.sum(jnp.abs(ch) ** 2, axis=(1, 2)), jnp.sum(jnp.real(jnp.conj(ck) * ch), axis=(1, 2))], axis=1)
    if sharded_a is not None:
        npad, live = int(n_pad if n_pad is not None else _padded_extent(n_log, mesh, for_mesh=True)), np.asarray(exact.live, dtype=bool)
        miller = np.where(live[..., None], np.asarray(exact.miller, dtype=np.int32), np.int32(0))
        ex_orb = _resolve_exact_orbitals(orbitals, int(live.shape[1]), point_sharded=True)
        ns = _reader_nb_ns(exact.read_psi_G)[1] if getattr(exact.read_psi_G, "psi_shape", None) is not None else (4 if bool(np.any(qv_h != 0)) else _reader_nb_ns(exact.read_psi_G)[1])
        tcap = 64 if ex_orb == "direct" else (max(1, tc) if (tc := _exact_nufft_band_step(len(_extract_trs_k_meta(exact.read_psi_G, nk)[0]), max(no, nl), ns, _g_bounds_from_miller(miller, live), n_dev, int(ex_orb[0]), float(ex_orb[1]), float(card_bytes(mesh, card)))) > 0 else 64)
        xo_t = [_exact_values(exact, u, n_log, mesh, band_slice=(o0 + j0, min(o1, o0 + j0 + min(no, tcap))), point_sharded=True, n_pad=npad, orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=card) for j0 in range(0, no, max(1, min(no, tcap)))]
        xo_loc = xo_t[0] if len(xo_t) == 1 else jnp.concatenate(xo_t, axis=1)
        if len(xo_t) > 1: _del_all(*xo_t)
        caps_acc, kq_h, w_h, has_v = np.zeros((nk, nl, 3), dtype=np.float64), np.asarray(exact.kq, dtype=np.int32), np.asarray(exact.q_weight, dtype=np.float64), (bool(np.any(qv_h != 0)) and int(xo_loc.shape[2]) == 4)
        x_sp, v_sp, _s = P(None, None, None, axes), P(axes, None), ((lambda a: ordered_psum(a, axes)) if n_dev > 1 else (lambda a: a))
        prog = _cached(("caps_1q_sharded", mesh, bool(has_v)), lambda: jax.jit(shard_map(
            lambda *a: (lambda o: _agreed_sum_2d(o, mesh) / float(n_dev) if n_dev > 1 else o)(lax.scan(
                lambda _, ka: (None, (a[6] if has_v else a[5]) * _stats(ka[2], _s(((ka[0][:, None, :, :] * a[2].T[None, :, None, :]).reshape(a[0].shape[1] * a[2].shape[1], a[0].shape[2] * a[0].shape[3]) @
                                                                                   jnp.conj(_apply_vertex_right(a[1][ka[1]], a[4] if has_v else 0, axis=1)).reshape(a[1].shape[1], a[0].shape[2] * a[0].shape[3]).T).reshape(a[0].shape[1], a[2].shape[1], a[1].shape[1])))),
                None, (a[0], a[3], jnp.transpose(a[5] if has_v else a[4], (1, 2, 0, 3))))[1]),
            mesh=mesh, in_specs=(x_sp, x_sp, v_sp, P()) + ((P(),) if has_v else ()) + (P(), P()), out_specs=P(), check_vma=False)))
        l2o = np.full(nl, -1, dtype=np.int32); ov0, ov1 = max(l0, o0), min(l1, o1)
        if ov0 < ov1: l2o[ov0 - l0:ov1 - l0] = np.arange(ov0 - o0, ov1 - o0, dtype=np.int32)
        if not np.all(l2o >= 0):
            if (pl := _exact_dedup_plan(exact, l0, l1, o0, o1)) is not None:
                l2o = np.where(l2o >= 0, l2o, pl["left_to_occ"])
            elif (car := getattr(exact.read_psi_G, "sharded_carrier", None)) is not None and len(car) >= 2 and getattr(car[0], "row_map", None) is not None and len(car[0].row_map) >= int(car[1]) + max(l1, o1):
                rm, sc, ro = car[0].row_map, getattr(car[0], "row_scale", None), int(car[1])
                lu = {(int(rm[ro + o0 + j]), float(1.0 if sc is None else sc[ro + o0 + j])): j for j in range(no)}
                for m in range(nl):
                    if l2o[m] < 0: l2o[m] = lu.get((int(rm[ro + l0 + m]), float(1.0 if sc is None else sc[ro + l0 + m])), -1)
        lb_s, runs, pos, rep = max(1, min(nl, tcap)), [], 0, NamedSharding(mesh, P())
        while pos < nl:
            ir = bool(l2o[pos] >= 0); end = pos + 1
            while end < nl and (l2o[end] >= 0) == ir: end += 1
            runs.append((pos, end, ir)); pos = end
        try:
            for rlo, rhi, ir in runs:
                for m0 in range(rlo, rhi, lb_s):
                    m1 = min(rhi, m0 + lb_s)
                    if ir:
                        oi = l2o[m0:m1]; xll = xo_loc[:, int(oi[0]):int(oi[-1]) + 1] if np.array_equal(oi, np.arange(oi[0], oi[0] + len(oi), dtype=np.int32)) else _take_band_axis(xo_loc, oi, mesh, point_sharded=True)
                    else:
                        xll = _exact_values(exact, u, n_log, mesh, band_slice=(l0 + m0, l0 + m1), point_sharded=True, n_pad=npad, orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=card)
                    try:
                        for q in range(len(sharded_a)):
                            if isinstance(exact.couplings, jax.Array):
                                cqt = _cached(("slice_q_band_tile", mesh, m1 - m0, no), lambda ml=m1 - m0: jax.jit(lambda a, qi, mi: lax.dynamic_index_in_dim(lax.dynamic_slice_in_dim(a[..., :no], mi, ml, axis=3), qi, axis=0, keepdims=False), out_shardings=rep))(exact.couplings, _rep_put(mesh, q, np.int32), _rep_put(mesh, m0, np.int32))
                            else:
                                cqt = device_put_process_local(np.ascontiguousarray(np.asarray(exact.couplings[q, :, :, m0:m1, :no], dtype=np.complex128)), rep)
                            kqd, wd = _rep_put(mesh, np.ascontiguousarray(kq_h[q], dtype=np.int32)), _rep_put(mesh, w_h[q], np.float64)
                            try: part = prog(xll, xo_loc, sharded_a[q], kqd, _rep_put(mesh, qv_h[q], np.int32), cqt, wd) if has_v else prog(xll, xo_loc, sharded_a[q], kqd, cqt, wd)
                            finally: cqt.delete()
                            caps_acc[:, m0:m1, :] += np.asarray(part.addressable_data(0), dtype=np.float64); part.delete()
                    finally:
                        if xll is not xo_loc: _safe_delete_arr(xll)
        finally:
            _safe_delete_arr(xo_loc)
        return caps_acc
    kq_b = qv_b = c_b = w_b = xe = caps = None
    try:
        kq_b, c_b, w_b = _put_batched(np.asarray(exact.kq, dtype=np.int32), mesh), _owner_probe_batch(exact.couplings, mesh, len(np.asarray(exact.q_weight)), no), _put_batched(np.asarray(exact.q_weight, dtype=np.float64), mesh)
        dedup = _exact_dedup_plan(exact, l0, l1, o0, o1)
        if dedup is not None and dedup["n_unique"] < nl + no:
            xu = _exact_values(_unique_exact_problem(exact, dedup), u, n_log, mesh, band_slice=(0, dedup["n_unique"]), orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=card)
            jm, om = dedup["judged_in_unique"], dedup["occ_in_unique"]
            if len(jm) > 0 and len(om) > 0 and np.array_equal(jm, np.arange(int(jm[0]), int(jm[0]) + len(jm), dtype=np.int32)) and np.array_equal(om, np.arange(int(om[0]), int(om[0]) + len(om), dtype=np.int32)):
                xe, wins = xu, ((int(jm[0]), int(jm[-1]) + 1), (int(om[0]), int(om[-1]) + 1))
            else:
                try: xe, wins = _take_band_axis(xu, np.concatenate([jm, om]), mesh, point_sharded=False), ((0, nl), (nl, nl + no))
                finally: _safe_delete_arr(xu)
        else:
            xe, wins = _exact_values(exact, u, n_log, mesh, orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=card), ((l0, l1), (o0, o1))
        has_v = bool(np.any(qv_h != 0)) and (int(xe.shape[2]) == 4); qv_b = _put_batched(qv_h, mesh) if has_v else None
        (wl0, wl1), (wo0, wo1) = wins; wnl, wno = wl1 - wl0, wo1 - wo0
        def _build_caps():
            def local(*a):
                xe_, ab, kqb = a[:3]; qvb, cb, wb = a[3:6] if has_v else (None, a[3], a[4])
                ns_, n_, npr = xe_.shape[2], xe_.shape[3], ab.shape[2]
                lb = max(1, min(wnl, _CAPS_TILE_BYTES // max(1, npr * ns_ * n_ * 16))); nt = -(-wnl // lb)
                xl = jnp.pad(xe_[:, wl0:wl1], ((0, 0), (0, nt * lb - wnl), (0, 0), (0, 0))) if nt * lb > wnl else xe_[:, wl0:wl1]
                qvs = qvb if qvb is not None else jnp.zeros(kqb.shape[0], dtype=jnp.int32)
                def one_q(qa):
                    va, at = (qa[2] if qvb is not None else 0), qa[0].T
                    def one_k(ka):
                        xot = jnp.conj(_apply_vertex_right(xe_[ka[1], wo0:wo1], va, axis=1)).reshape(wno, ns_ * n_).T
                        ot = lambda xt: ((xt[:, None, :, :] * at[None, :, None, :]).reshape(lb * npr, ns_ * n_) @ xot).reshape(lb, npr, wno)
                        return _stats(ka[2], ot(ka[0]) if nt == 1 else lax.map(ot, ka[0].reshape(nt, lb, ns_, n_)).reshape(nt * lb, npr, wno)[:wnl])
                    return qa[4] * lax.map(one_k, (xl, qa[1], jnp.transpose(qa[3], (1, 2, 0, 3))))
                return _agreed_sum_2d(jnp.sum(lax.map(one_q, (ab, kqb, qvs, cb, wb)), axis=0), mesh)
            by_q, v_sp = P(axes), ((P(axes),) if has_v else ())
            return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(), P(axes, None, None), P(axes, None), *v_sp, P(axes, None, None, None, None), by_q), out_specs=P(), check_vma=False))
        cfn = _cached(("caps", mesh, tuple(wins[0]), tuple(wins[1]), bool(has_v)), _build_caps)
        caps = cfn(xe, a_b, kq_b, qv_b, c_b, w_b) if has_v else cfn(xe, a_b, kq_b, c_b, w_b)
        return np.asarray(caps.addressable_data(0), dtype=np.float64)
    finally:
        _del_all(xe, caps, kq_b, qv_b, w_b, c_b if c_b is not exact.couplings else None)

# ── Top-level plan-driven evaluator, value guard, public API & 2-phase continuation ──────────────────────────────────
def _evaluate(problem: RefineProblem, rows, lattice, mesh, orbitals, chunk_bytes: int, route: str, grad: bool,
              budget: float | None = None, *, stage_L: str | bool = "auto", check_residual: bool = True, allow_trial_reject: bool = False):
    from distrib_la import batch_layout
    rows = np.asarray(rows, dtype=np.int64); n_log = int(rows.shape[0])
    plan = plan_face(problem, n_log, mesh, orbitals=orbitals, route=route, budget=budget, probe_host_ram=False)
    if plan.refusal is not None:
        raise ValueError(f"GATE refine_face_route: got {n_log} points on the {plan.route!r} route (--refine-face-route {route}): {plan.refusal}; fix: fewer points, more memory per card, more devices, or the other route")
    card, how, use_chol = plan.card_bytes, plan.route, plan.use_cholesky
    t = _q_tables(problem, mesh, n_log, for_mesh=use_chol)
    src = _orbital_source(problem, mesh, orbitals, card, n_points_hint=int(t["n_pad"]))
    u = device_put_process_local(rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :], NamedSharding(mesh, P()))
    nufft_wt = x = x_st = dx = None; ok = False
    try:
        if orbitals != "direct" and "u_grid_spill" in src:
            nufft_wt = _nufft_weights(src, u, mesh, int(orbitals[0]), float(orbitals[1]), bool(grad))[0]
        sampled = _face_grid.sample(src, u, plan.n_q, mesh, orbitals, int(chunk_bytes), card) if (grad and how == "owners") else None
        if sampled is not None: x, dx = sampled
        else: x, x_st = _orbitals_eval(src, u, n_log, int(t["n_pad"]), mesh, orbitals, int(chunk_bytes), point_sharded=use_chol, nufft_weights=nufft_wt)
        grad_h = a_out = None; is_sh = False
        if how == "mesh":
            cur_u = src.get("u_grid_cur")
            src_b = (sum(float(v.nbytes) for v in src.values() if isinstance(v, jax.Array))
                     + (float(cur_u[1].nbytes) if isinstance(cur_u, tuple) and len(cur_u) >= 2 and isinstance(cur_u[1], jax.Array) and not cur_u[1].is_deleted() else 0.0)
                     + sum(float(pv.nbytes) for pv in (src.get("u_grid_pinned") or {}).values() if isinstance(pv, jax.Array) and not pv.is_deleted()))
            _STATE["source_bytes"] = src_b / int(mesh.devices.size)
            if use_chol:
                j_v, j_x_raw, gx_o, a_out = _evaluate_on_mesh_cholesky(problem, t, x, src, u, mesh, n_log, card, grad, orbitals, int(chunk_bytes), stage_L=stage_L, check_residual=check_residual, allow_trial_reject=allow_trial_reject, plan=plan); is_sh = True
            else:
                j_v, j_x_raw, gx_o, a_out = _evaluate_on_mesh_lu(problem, t, x, mesh, n_log, card, grad, entry_room=plan.entry_room_bytes)
            if grad: grad_h = _orbitals_pull(src, u, gx_o, x_st, n_log, mesh, orbitals, int(chunk_bytes), point_sharded=use_chol, nufft_weights=nufft_wt); gx_o.delete()
        else:
            left, right, ridge_d = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right), _rep_put(mesh, float(problem.ridge_rel), np.float64)
            rm_ev = min(float(plan.entry_room_bytes), card) if (plan.entry_room_bytes is not None and card > 0.0) else (float(plan.entry_room_bytes) if plan.entry_room_bytes is not None else card)
            g_face = _face_gram.gram_owner(mesh, left, right, n_log, x, t, src, ridge_d, room=rm_ev, stream=plan.owners_stream_gram)
            if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"): g_face = _mesh_ops(mesh)["as_face"](g_face)
            _STATE["last_route"] = (how, bool(plan.owners_stream_gram))
            use_rt, has_v = bool(FACE_REAL_TRIM_Q and np.any(t["trim_h"])), (bool(t.get("has_vertex", False)) and int(x.shape[2]) == 4)
            split_res = _face_split.try_split(problem, mesh, x, g_face, t, ridge_d, card, n_log, real_trim_q=FACE_REAL_TRIM_Q) if grad else None
            if split_res is not None:
                jp, gx = split_res; _safe_delete_arr(g_face)
            else:
                gb = batch_layout(g_face, mesh)
                if gb is not g_face: _safe_delete_arr(g_face)
                res_q = _q_program(mesh, left, right, int(problem.n_occ), n_log, grad=grad, real_trim=use_rt, has_vertex=has_v)(
                    x, gb, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"], *(((t["trim_b"],) if use_rt else ()) + ((t["qv_b"],) if has_v else ()) + (ridge_d,)))
                gb.delete(); jp, gx, a_out = (res_q[0], res_q[1], None) if grad else (res_q[0], None, res_q[1])
            if grad:
                grad_h = _face_grid.pull(src, gx, dx, mesh) if dx is not None else _orbitals_pull(src, u, gx, x_st, n_log, mesh, orbitals, int(chunk_bytes), point_sharded=False, nufft_weights=nufft_wt); gx.delete()
            jph = np.asarray(jp.addressable_data(0), dtype=np.float64); _safe_delete_arr(jp); j_v, j_x_raw = float(jph[0]), float(jph[1])
        j_x = j_x_raw if t["no"] > 0 else 0.0; check_values(j_v, j_x, t["norm_v"], t["norm_x"], how, allow_trial_reject=allow_trial_reject); ok = True
        return j_v, j_x, grad_h, a_out, u, n_log, is_sh, int(t["n_pad"])
    finally:
        _del_all(dx, *(nufft_wt if nufft_wt is not None else ()), x_st if x_st is not x else None, x, u if (grad or not ok) else None)

def check_values(j_v: float, j_x: float, norm_v: float, norm_x: float, how: str, *, allow_trial_reject: bool = False) -> None:
    eps = _VALUE_SLACK; ok = np.isfinite(j_v) and np.isfinite(j_x) and -eps <= j_v <= 1.0 + eps and j_x >= -eps
    top = ((j_v + eps) * (float(norm_v) / float(norm_x)) + eps) if (ok and norm_x > 0.0) else None
    if ok and top is not None: ok = j_x <= top
    if not ok:
        msg = f"GATE refine_face_value: got J_v = {j_v!r}, J_x = {j_x!r} on the {how!r} route; want J_v in [0, 1] and J_x <= J_v*(norm_v/norm_x){'' if top is None else f' ({top:.6g})'}; fix: the other route"
        raise TrialStepRejected(msg) if allow_trial_reject else ValueError(msg)

def value_and_grad_face(problem: RefineProblem, rows, lattice, *, mesh, orbitals="direct", chunk_bytes: int = 24 << 20, route: str = "auto",
                        budget: float | None = None, stage_L: str | bool = "auto", check_residual: bool = True, allow_trial_reject: bool = False) -> RefineValue:
    j_v, j_x, g, _, _, _, _, _ = _evaluate(problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, True, budget, stage_L=stage_L, check_residual=check_residual, allow_trial_reject=allow_trial_reject)
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, g)

def exchange_sums_face(problem: RefineProblem, exact: RefineProblem, rows, lattice, *, mesh, orbitals="direct", chunk_bytes: int = 24 << 20, route: str = "auto", budget: float | None = None) -> RefineValue:
    if np.shape(exact.kq) != np.shape(problem.kq):
        raise ValueError(f"the exact pairs must use the q and k of the problem: kq {np.shape(exact.kq)} against {np.shape(problem.kq)}")
    if int(np.shape(exact.couplings)[1]) != int(np.shape(problem.couplings)[1]):
        raise ValueError(f"the exact pairs must carry the probes of the problem: {np.shape(exact.couplings)[1]} probes against {np.shape(problem.couplings)[1]}")
    if not np.array_equal(_q_vertex_host(exact), _q_vertex_host(problem)):
        raise ValueError(f"the exact pairs must use the Lorentz vertices of the problem: q_vertex {_q_vertex_host(exact).tolist()[:8]} against {_q_vertex_host(problem).tolist()[:8]}")
    j_v, j_x, _, a_out, u, n_log, is_sh, n_pad = _evaluate(problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, False, budget, stage_L="auto", check_residual=True)
    try: bc = _band_caps(exact, None if is_sh else a_out, u, n_log, mesh, sharded_a=a_out if is_sh else None, n_pad=n_pad if is_sh else None, orbitals=orbitals, chunk_bytes=int(chunk_bytes), card=budget)
    finally: _del_all(u, *(a_out if is_sh and a_out is not None else (a_out,)))
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, None, band_caps=bc)

def select_continuation_q_subset(kq, kpts, q_weight, q_vertex=None) -> tuple[np.ndarray, np.ndarray]:
    kq_a, kp, w = np.asarray(kq, dtype=np.int32), np.asarray(kpts, dtype=np.float64), np.asarray(q_weight, dtype=np.float64); n_q = int(kq_a.shape[0])
    if q_vertex is not None:
        qv = np.asarray(q_vertex, dtype=np.int32).reshape(-1)
        if len(qv) != n_q: raise ValueError(f"q_vertex length {len(qv)} != n_q={n_q}")
        uv = sorted({int(v) for v in qv})
        if len(uv) > 1:
            ip, wp = [], []
            for v in uv:
                sl = np.nonzero(qv == v)[0]; si, sw = select_continuation_q_subset(kq_a[sl], kp, w[sl], q_vertex=None); ip.append(sl[si]); wp.append(sw)
            return np.concatenate(ip).astype(np.int64), np.concatenate(wp).astype(np.float64)
    if n_q < 2: return np.arange(n_q, dtype=np.int64), w.copy()
    q_vecs = ((kp[kq_a[:, 0]] - kp[0][None, :] + 0.5) % 1.0) - 0.5; n2 = np.sum(q_vecs * q_vecs, axis=1); qg = int(np.argmin(n2))
    qe = max((q for q in range(n_q) if q != qg), key=lambda q: (round(float(n2[q]), 12), round(float(np.sum(np.abs(q_vecs[q]))), 12), -q))
    return np.array([qg, qe], dtype=np.int64), np.array([float(w[qg]), float(np.sum(w) - w[qg])], dtype=np.float64)

def refine_face_two_phase(problem: RefineProblem, rows, lattice, Rinv, tau, avec, *, mesh, fine_lattice, max_iters: int, stop: tuple[int, float],
                          orbitals="direct", chunk_bytes: int = 24 << 20, route: str = "auto", budget: float | None = None, method: str = "balanced",
                          multiplicity_precond: bool = True, accept_cap: bool = False, met=None, two_phase: bool | None = None,
                          phase_a_ridge: float | None = None, phase_a_max_iters: int | None = None, phase_a_stop: tuple[int, float] | None = None, on_eval=None):
    from . import refine_descent as _descent
    qv_h = _q_vertex_host(problem); n_q = int(len(qv_h)); _, vc = np.unique(qv_h, return_counts=True); n_qp = int(np.min(vc)) if vc.size else 0
    use_2p = (bool(FACE_TWO_PHASE) and n_qp >= 4 and int(max_iters) >= 8) if two_phase is None else (bool(two_phase) and n_qp >= 3 and int(max_iters) >= 8)
    ec, (ws, rs), pb, mk = {"a": 0, "b": 0}, (int(stop[0]), float(stop[1])), {"near": False}, str(method).strip().lower()
    if mk in ("balanced", "face"): descend = _descent.refine_points_face
    elif mk == "host": descend = _descent.refine_points
    else: raise ValueError(f"GATE refine_options: got method={method!r}; want 'balanced', 'face', or 'host'")
    def _on_iter_b(it: int, vals, cap: int | None = None):
        ce = int(max_iters if cap is None else cap)
        drop = (float(vals[-1 - ws]) - float(vals[-1])) / float(vals[-1 - ws]) if len(vals) > ws and float(vals[-1 - ws]) > 0.0 else None
        if int(it) >= max(1, ce - 2) or (drop is not None and rs > 0.0 and drop <= 3.0 * rs) or (met is not None and int(it) >= max(1, ws - 1)): pb["near"] = True
    def _mk_obj(prob, phase: str):
        def obj(trial, lat):
            t0 = time.perf_counter(); ec[phase] += 1; n_i = ec[phase]
            out = value_and_grad_face(prob, trial, lat, mesh=mesh, orbitals=orbitals, chunk_bytes=int(chunk_bytes), route=route, budget=budget,
                                      stage_L=(False if phase == "a" else (True if (n_i == 1 or pb["near"]) else "auto")), check_residual=(n_i == 1), allow_trial_reject=(n_i > 1))
            if on_eval is not None: on_eval(phase, trial, out, time.perf_counter() - t0)
            return out.value, out.grad
        return obj
    obj_b = _mk_obj(problem, "b")
    if not use_2p:
        res = descend(obj_b, rows, lattice, Rinv, tau, avec, fine_lattice=fine_lattice, max_iters=int(max_iters), stop=stop, multiplicity_precond=multiplicity_precond, accept_cap=accept_cap, met=met, on_iter=_on_iter_b, mesh=mesh)
        _STATE["last_two_phase"] = dict(used=False, n_q=n_q, evals_a=0, evals_b=ec["b"]); return res
    ia, wa = select_continuation_q_subset(problem.kq, problem.kpts, problem.q_weight, q_vertex=problem.q_vertex)
    if isinstance(problem.couplings, jax.Array) and mesh is not None and len(ia) > 0:
        sls = [_q_slice_on_device(problem.couplings, int(q), mesh) for q in ia]
        try: ca = _cached(("stack_q", mesh, len(sls)), lambda: jax.jit(lambda *p: jnp.stack(p, axis=0), out_shardings=NamedSharding(mesh, P())))(*sls)
        finally: _del_all(*sls)
    else:
        ca = np.ascontiguousarray(np.asarray(problem.couplings)[ia])
    prob_a = problem._replace(kq=np.ascontiguousarray(np.asarray(problem.kq, dtype=np.int32)[ia]), couplings=ca, q_weight=wa,
                              ridge_rel=max(float(problem.ridge_rel), float(FACE_PHASE_A_RIDGE if phase_a_ridge is None else phase_a_ridge)),
                              q_vertex=None if problem.q_vertex is None else np.ascontiguousarray(np.asarray(problem.q_vertex, dtype=np.int32)[ia]))
    sw = [False]
    def _on_sw():
        if not sw[0]:
            sw[0] = True; qt = _STATE.get("q_tables")
            if isinstance(qt, dict):
                for k in [k for k, e in qt.items() if isinstance(e, tuple) and e and e[0] is prob_a.couplings]: _release_q_table_entry(qt.pop(k, None))
            if isinstance(prob_a.couplings, jax.Array): _safe_delete_arr(prob_a.couplings)
            _RUNTIME.release_pcg_cache(_STATE.pop("pcg_cache", None))
    try:
        res = descend(obj_b, rows, lattice, Rinv, tau, avec, fine_lattice=fine_lattice, max_iters=int(max_iters), stop=stop, multiplicity_precond=multiplicity_precond, accept_cap=accept_cap, met=met,
                      phase_a_objective=_mk_obj(prob_a, "a"), phase_a_max_iters=phase_a_max_iters, phase_a_stop=phase_a_stop, on_phase_switch=_on_sw, on_iter=_on_iter_b, mesh=mesh)
    finally:
        _on_sw()
    _STATE["last_two_phase"] = dict(used=True, n_q=n_q, q_subset=tuple(int(x) for x in ia), ridge_a=float(prob_a.ridge_rel), ridge_b=float(problem.ridge_rel), evals_a=ec["a"], evals_b=ec["b"])
    return res
