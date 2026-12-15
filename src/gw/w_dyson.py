"""Symmetric-root Dyson primitives, unified W solve (local/distributed), and host-staged 1-q Dyson."""
from ffi import _services
_services.ensure_on_path()
from distrib_la import mesh_key as _mesh_key
import sys
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import numpy as np

from common import jax_profile, timing
from common.collectives import (
    PINNED_BURST_FLUSH_BYTES,
    device_put_process_local_cached,
)
from common.jax_compile_cache import ensure_jax_compile_cache
from runtime.padding import (
    authenticate_padded_axis,
    padded_mu_axis,
    solve_at_logical,
)

_w_solve_cache: dict = {}


# ============================================================================
# Shared symmetric-H Dyson primitives & unified W solve (local / distributed)
# ============================================================================

def dyson_sym_wc(h, chi_raw, *, n: int, pref, mm, solve, eye=None):
    """Symmetric-root Dyson correlation ``W_c = H (I - X)^-1 X H``, ``X = pref * H chi H``.

    Preserves Hermiticity and low-eigenvalue accuracy on ill-conditioned PSD V
    (``cond(V) >= 1e8``, 2D slab / q=0 near-zero modes).
    """
    x = pref * mm(mm(h, chi_raw), h)
    ident = jnp.broadcast_to(jnp.eye(n, dtype=h.dtype) if eye is None else eye, x.shape)
    return mm(mm(h, solve(ident - x, x)), h)


def dyson_sym_pair(h, chi_raw, dchi_raw, *, n: int, pref, mm, solve, eye=None):
    """``(W_c, dW_c/ds = W (pref dchi) W)`` with ``W = W_c + H H``."""
    wc = dyson_sym_wc(h, chi_raw, n=n, pref=pref, mm=mm, solve=solve, eye=eye)
    w = wc + mm(h, h)
    return wc, mm(mm(w, pref * dchi_raw), w)


def _post_cusolvermp_lu_chunk_room(
    p,
    mesh_xy: Mesh,
    n_ext: int,
    tile_bytes: int,
    eff_qc: int,
    *,
    keep_v: bool = False,
    room_key: int | None = None,
) -> bool:
    """Shared cuSOLVERMp LU chunk-room negotiation for GN-PPM and Tangential 1-q Dyson."""
    if p.backend != "cusolvermp":
        return False
    from distrib_la import ROUTE_BATCH_RESHARD, lu_workspace_query
    from lxkit import memory as _mem
    route_for = getattr(p, "route_for", None)
    if route_for is not None and route_for((eff_qc, n_ext, n_ext), np.complex128) == ROUTE_BATCH_RESHARD:
        return False
    _has_donated_lu = False
    try:
        from distrib_la import has_target as _dla_has_target
        _has_donated_lu = bool(
            _dla_has_target("lorrax_cusolvermp_batched_solve_lu_rm_donated", "CUDA")
        )
    except Exception:
        _has_donated_lu = False
    rm_scratch = 0 if _has_donated_lu else (2 * tile_bytes)
    run_state = _mem.run()
    if run_state:
        live_free = int(_mem.room(bucketed=False))
        ctx_b = int(dyson_contexts("CUDA").fixed)
        if isinstance(run_state, dict):
            lim = run_state.get("limit")
            bud = run_state.get("budget")
        else:
            lim = getattr(run_state, "limit", None)
            bud = getattr(run_state, "budget", None)
        import os as _os
        try:
            _dev_stats = jax.local_devices()[0].memory_stats() or {}
        except Exception:
            _dev_stats = {}
        if _dev_stats:
            _is_bfc = bool(_mem.enforced(_dev_stats))
        else:
            _is_bfc = (
                (_os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default").strip().lower()
                in ("default", "bfc")
            )
        if _is_bfc:
            unres_ctx = ctx_b
        else:
            unres_ctx = (
                max(0, ctx_b - max(0, int(lim) - int(bud)))
                if (lim is not None and bud is not None) else 0
            )
        avail_room = max(
            0,
            live_free - (3 if keep_v else 2) * int(eff_qc) * tile_bytes - rm_scratch - unres_ctx,
        )
    elif room_key is not None:
        avail_room = max(0, int(room_key) - rm_scratch)
    else:
        return False

    def _q64(x: int) -> int:
        return 0 if x < (64 << 20) else (int(x) >> 26) << 26

    from common import collectives as _coll
    from runtime.aot_memory import agreed_chunk as _agreed_chunk
    try:
        avail_room = int(_agreed_chunk(int(avail_room)))
        hi_cap = _q64(avail_room)
        p.chunk_room(n_ext, n_ext, hi_cap)
        q_hi = int(lu_workspace_query(
            mesh_xy, n_ext, n_ext, np.complex128, hi_cap, p.budget_bytes))
        q_hi = int(np.max(_coll.all_gather_processes(np.asarray(q_hi, dtype=np.int64))))
        if q_hi > avail_room and hi_cap > 0:
            p.chunk_room(n_ext, n_ext, 0)
            base = int(lu_workspace_query(
                mesh_xy, n_ext, n_ext, np.complex128, 0, p.budget_bytes))
            base = int(np.max(_coll.all_gather_processes(np.asarray(base, dtype=np.int64))))
            cap = _q64(max(0, avail_room - base))
            if cap != 0:
                p.chunk_room(n_ext, n_ext, cap)
        return True
    except BaseException:
        p.chunk_room(n_ext, n_ext, None)
        raise


def staged_batch_q_width(
    n_q: int,
    n_ext: int,
    ranks: int,
    avail_room: float,
    *,
    matrices_per_q: float = 6.0,
    max_mult: int = 16,
    room_fraction: float = 0.25,
) -> int:
    """Choose room-sized ``B_q = k * P`` for ``ROUTE_BATCH_RESHARD`` staged sweeps.

    Returns a power-of-two multiple ``B_q = k * ranks >= ranks`` whenever
    ``n_q >= ranks`` (or ``n_q >= 2`` on single rank) and at least ``ranks``
    matrices plus rank-local solver workspace fit inside
    ``room_fraction * avail_room``; otherwise falls back to ``1`` (giant
    supercells or short ``n_q < ranks`` spans).
    """
    n_q_i = max(1, int(n_q))
    p = max(1, int(ranks))
    min_b = p if p > 1 else 2
    if n_q_i < min_b or float(avail_room) <= 0.0:
        return 1
    tile = 16.0 * float(n_ext) * float(n_ext) / float(p)
    whole_ws = 2.0 * float(p) * tile
    budget = float(room_fraction) * float(avail_room)
    if float(matrices_per_q) * float(min_b) * tile + whole_ws > budget:
        return 1
    max_b = int((budget - whole_ws) // max(1.0, float(matrices_per_q) * tile))
    if p == 1:
        k = min(int(max_mult), max_b, n_q_i)
        if k < 2:
            return 1
        return 1 << (k.bit_length() - 1)
    k = min(int(max_mult), max_b // p, n_q_i // p)
    if k < 1:
        return 1
    return (1 << (k.bit_length() - 1)) * p


@lru_cache(maxsize=32)
def _pad_zero_q_program(mesh_xy: Mesh, pad_rows: int):
    """Cached zero-comm axis-0 zero padding on ``P(None, 'x', 'y')``."""
    pad_i = int(pad_rows)
    spec = P(None, "x", "y")

    def _local(x):
        return jnp.pad(x, ((0, pad_i), (0, 0), (0, 0)))

    return jax.jit(
        jax.shard_map(_local, mesh=mesh_xy, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


@lru_cache(maxsize=32)
def _sym_dyson_prep_1q_program(
    mesh_xy: Mesh, n_ext: int, donate_chi: bool = True, batch_width: int = 1,
):
    """Build ``(I - X, X)`` with ``X = pref * (H @ chi @ H)`` on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(max(1, int(batch_width)) * int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.shard_map, mesh=mesh_xy, in_specs=P(None, "x", "y"),
             out_specs=P(None, "x", "y"), check_vma=False)
    def _eye_minus(prod):
        i0 = jax.lax.axis_index("x") * (n_ext // px)
        j0 = jax.lax.axis_index("y") * (n_ext // py)
        eye_tile = jnp.equal(
            i0 + jnp.arange(n_ext // px)[:, None],
            j0 + jnp.arange(n_ext // py)[None, :],
        ).astype(prod.dtype)
        return eye_tile[None, :, :] - prod

    @cuda_lhs_jit(
        mesh_xy,
        donate_argnums=(1,) if donate_chi else (),
        out_shardings=(nat, nat),
    )
    def _prep(h_1q, chi_1q, pref_s):
        hc = panel_matmul(h_1q, chi_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        x = pref_s * panel_matmul(hc, h_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        return _eye_minus(x), x

    return _prep


@lru_cache(maxsize=32)
def _sym_dyson_finish_wc_1q_program(mesh_xy: Mesh, n_ext: int, batch_width: int = 1):
    """Compute ``W_c = H @ Y @ H`` on ``P(None, 'x', 'y')``, donating ``Y``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(max(1, int(batch_width)) * int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @cuda_lhs_jit(
        mesh_xy,
        donate_argnums=(1,),
        out_shardings=nat,
    )
    def _finish(h_1q, y_1q):
        hy = panel_matmul(h_1q, y_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        return panel_matmul(hy, h_1q, mesh=mesh_xy, panel_bytes=panel_cap)

    return _finish


@lru_cache(maxsize=32)
def _sym_dyson_add_hh_1q_program(
    mesh_xy: Mesh, n_ext: int, consume_h: bool = False, batch_width: int = 1,
):
    """Compute ``W = W_c + H @ H`` on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(max(1, int(batch_width)) * int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @cuda_lhs_jit(
        mesh_xy,
        donate_argnums=(0,) if consume_h else (),
        out_shardings=nat,
    )
    def _add_hh(h_1q, wc_1q):
        return wc_1q + panel_matmul(h_1q, h_1q, mesh=mesh_xy, panel_bytes=panel_cap)

    return _add_hh


@lru_cache(maxsize=32)
def _sym_dyson_slope_1q_program(
    mesh_xy: Mesh, n_ext: int, donate_w: bool = True, donate_dchi: bool = True,
    batch_width: int = 1,
):
    """Compute ``dW_c/ds = W @ (pref * dchi) @ W`` on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(max(1, int(batch_width)) * int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))
    donate = (0,) if donate_w else ((1,) if donate_dchi else ())

    @cuda_lhs_jit(mesh_xy, donate_argnums=donate, out_shardings=nat)
    def _slope(w_1q, dchi_1q, pref_s):
        wd = panel_matmul(w_1q, pref_s * dchi_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        return panel_matmul(wd, w_1q, mesh=mesh_xy, panel_bytes=panel_cap)

    return _slope


def dyson_sym_slope_1q(
    h_1q,
    wc_1q,
    dchi_1q,
    *,
    n: int,
    pref: float,
    mesh_xy: Mesh,
    donate_dchi: bool = True,
    consume_h: bool = False,
):
    """1-q symmetric slope ``dW_c/ds = (W_c + H H) (pref dchi) (W_c + H H)`` at ``<= 3M``."""
    from common import collectives

    n_ext = int(n)
    rep0 = NamedSharding(mesh_xy, P())
    pref_d = device_put_process_local_cached(np.complex128(pref), rep0)
    w_1q = _sym_dyson_add_hh_1q_program(mesh_xy, n_ext, consume_h=bool(consume_h))(h_1q, wc_1q)
    if consume_h and w_1q is not h_1q:
        collectives.release_host_spill(h_1q)
    try:
        dwc = _sym_dyson_slope_1q_program(
            mesh_xy, n_ext, donate_w=True, donate_dchi=bool(donate_dchi),
        )(w_1q, dchi_1q, pref_d)
    except BaseException:
        collectives.release_host_spill(w_1q)
        if donate_dchi:
            collectives.release_host_spill(dchi_1q)
        raise
    if dwc is not w_1q:
        collectives.release_host_spill(w_1q)
    if donate_dchi and dwc is not dchi_1q:
        collectives.release_host_spill(dchi_1q)
    return dwc


def dyson_sym_1q_donated(
    h_1q,
    chi_1q,
    *,
    n: int,
    pref: float,
    mesh_xy: Mesh,
    dchi_1q=None,
    dchi_1q_fn=None,
    backend: str = "auto",
    batched_route: str = "auto",
    room: int | None = None,
    lu_plan=None,
    donate_chi: bool = True,
    donate_dchi: bool = True,
    consume_h: bool = False,
    post_chunk_room: bool = True,
):
    """Donated 1-q symmetric Dyson ``W_c`` (and optional ``dW_c/ds``) sharing cuSOLVERMp LU.

    Peak HBM during LU is ``3M + lu_ws`` on CUDA (``H`` + donated ``(A, B)``;
    ``dchi_1q_fn`` defers loading ``dchi`` until after ``W_c`` finishes), with
    safe fallback on ROCm/CPU/native/``batch_reshard`` via ``distrib_la.Plan.batched(..., donate=True)``.
    """
    from common import collectives
    from distrib_la import Plan as _DlaPlan, ROUTE_BATCH_RESHARD, plan as linalg_plan

    n_ext = int(n)
    if room is None:
        room_key = None
    else:
        r = int(room)
        room_key = r if r < (1 << 28) else (r >> 28) << 28
    eff_route = ROUTE_BATCH_RESHARD if str(backend) == "off" else str(batched_route)
    p = (
        lu_plan if lu_plan is not None else
        linalg_plan(
            "solve_lu", mesh_xy, backend=str(backend), n=n_ext,
            batched_route=eff_route, budget_bytes=room_key,
        )
    )
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    posted = (
        _post_cusolvermp_lu_chunk_room(
            p, mesh_xy, n_ext, tile_bytes, eff_qc=1, keep_v=True, room_key=room_key,
        )
        if post_chunk_room else False
    )
    rep0 = NamedSharding(mesh_xy, P())
    pref_d = device_put_process_local_cached(np.complex128(pref), rep0)
    need_slope = (dchi_1q is not None) or (dchi_1q_fn is not None)
    _batched_route_override = (
        ROUTE_BATCH_RESHARD if (isinstance(p, _DlaPlan) and p.is_native) else None
    )

    A_c = B_c = Y_c = wc_1q = w_1q = dchi_cur = dwc_1q = None
    try:
        A_c, B_c = _sym_dyson_prep_1q_program(
            mesh_xy, n_ext, donate_chi=bool(donate_chi),
        )(h_1q, chi_1q, pref_d)
        if donate_chi and A_c is not chi_1q and B_c is not chi_1q:
            collectives.release_host_spill(chi_1q)
        if isinstance(p, _DlaPlan):
            Y_c = p.batched(A_c, B_c, _route=_batched_route_override, donate=True)
        else:
            Y_c = p.batched(A_c, B_c)
        if Y_c is not A_c:
            collectives.release_host_spill(A_c)
        if Y_c is not B_c:
            collectives.release_host_spill(B_c)
        A_c = B_c = None

        wc_1q = _sym_dyson_finish_wc_1q_program(mesh_xy, n_ext)(h_1q, Y_c)
        if wc_1q is not Y_c:
            collectives.release_host_spill(Y_c)
        Y_c = None
        if consume_h and not need_slope and wc_1q is not h_1q:
            collectives.release_host_spill(h_1q)
        if not need_slope:
            out = wc_1q
            if posted and isinstance(out, jax.Array) and not out.is_deleted():
                jax.block_until_ready(out)
            return out

        w_1q = _sym_dyson_add_hh_1q_program(
            mesh_xy, n_ext, consume_h=bool(consume_h),
        )(h_1q, wc_1q)
        if consume_h and w_1q is not h_1q:
            collectives.release_host_spill(h_1q)
        dchi_cur = dchi_1q_fn() if dchi_1q_fn is not None else dchi_1q
        dwc_1q = _sym_dyson_slope_1q_program(
            mesh_xy, n_ext, donate_w=True, donate_dchi=bool(donate_dchi),
        )(w_1q, dchi_cur, pref_d)
        if dwc_1q is not w_1q:
            collectives.release_host_spill(w_1q)
        w_1q = None
        if donate_dchi and dwc_1q is not dchi_cur:
            collectives.release_host_spill(dchi_cur)
        dchi_cur = None
        if posted and isinstance(dwc_1q, jax.Array) and not dwc_1q.is_deleted():
            jax.block_until_ready(dwc_1q)
        return wc_1q, dwc_1q
    except BaseException:
        for _buf in (A_c, B_c, Y_c, wc_1q, w_1q, dwc_1q):
            collectives.release_host_spill(_buf)
        if dchi_cur is not None and (dchi_1q_fn is not None or donate_dchi):
            collectives.release_host_spill(dchi_cur)
        raise
    finally:
        if posted:
            p.chunk_room(n_ext, n_ext, None)


def dyson_sym_sweep_1q(
    h_source,
    chi_1q_fn,
    *,
    q_indices,
    n: int,
    pref: float,
    mesh_xy: Mesh,
    dchi_1q_fn=None,
    backend: str = "auto",
    batched_route: str = "auto",
    room: int | None = None,
    wfns=None,
    on_q_solved=None,
    donate_chi: bool = True,
    donate_dchi: bool = True,
    vacate_threshold: float = 0.85,
    _force_vacate: bool | None = None,
):
    """Run a staged donated symmetric Dyson sweep over ``q_indices`` with optional ``F``-vacation.

    Whenever a room-sized ``B_q = k * P >= P`` batch fits in device room,
    executes parallel rank-local ``ROUTE_BATCH_RESHARD`` LU batches (zero
    per-q cuSOLVERMp NCCL overhead); otherwise falls back cleanly to 1-q
    ``dyson_sym_1q_donated`` with single-negotiation cuSOLVERMp chunk room.
    Vacates idle ``psi`` faces via :func:`gw.screening.vacate_psi_faces_for_class2`
    whenever estimated peak exceeds ``vacate_threshold * budget``.  Returns
    stacked face arrays ``(wc_all, dwc_all)`` (or ``wc_all`` if
    ``dchi_1q_fn is None``), or ``None`` when ``on_q_solved(pos, q, wc_1q, dwc_1q)``
    consumes each 1-q slice directly.
    """
    from common import collectives
    from common.gpu_utils import device_budget_bytes
    from distrib_la import (
        Plan as _DlaPlan, ROUTE_BATCH_RESHARD, lu_workspace_bytes, mesh_platform,
        plan as linalg_plan,
    )
    from .screening import psi_face_bytes_per_rank, vacate_psi_faces_for_class2
    from .v_source import VSource, _concat_q_program, _slice_q_span_program

    n_ext = int(n)
    q_list = [int(q) for q in q_indices]
    v_h = VSource.of(h_source)
    if room is None:
        room_key = None
    else:
        r = int(room)
        room_key = r if r < (1 << 28) else (r >> 28) << 28
    eff_route = ROUTE_BATCH_RESHARD if str(backend) == "off" else str(batched_route)
    p = linalg_plan(
        "solve_lu", mesh_xy, backend=str(backend), n=n_ext,
        batched_route=eff_route, budget_bytes=room_key,
    )
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    f_bytes = psi_face_bytes_per_rank(wfns, mesh_xy) if wfns is not None else 0.0
    try:
        avail_room = (
            float(room) if room is not None
            else max(0.0, float(device_budget_bytes()) - float(f_bytes))
        )
    except Exception:
        avail_room = 0.0
    n_q_list = len(q_list)
    b_q = (
        staged_batch_q_width(
            n_q_list, n_ext, ranks, avail_room, matrices_per_q=6.0, max_mult=16,
        )
        if (
            isinstance(p, _DlaPlan)
            and eff_route != "distributed"
            and (n_ext % px == 0)
            and (n_ext % py == 0)
        )
        else 1
    )
    lu_ws_est = (
        int(lu_workspace_bytes(mesh_xy, n_ext, np.complex128, p.budget_bytes))
        if (b_q == 1 and p.backend == "cusolvermp") else 0
    )
    ctx_b = int(dyson_contexts(str(mesh_platform(mesh_xy))).fixed)
    if b_q > 1:
        est_peak_with_f = (
            float(f_bytes) + float(6 * b_q + 2 * ranks) * float(tile_bytes) + float(ctx_b)
        )
    else:
        est_peak_with_f = float(f_bytes) + 3.0 * float(tile_bytes) + float(lu_ws_est) + float(ctx_b)

    wc_parts: list = []
    dwc_parts: list = []
    last_out = None
    with vacate_psi_faces_for_class2(
        wfns, mesh_xy,
        estimated_peak_with_f=est_peak_with_f,
        stage_label=(
            f"tangential {b_q}-q batched symmetric Dyson" if b_q > 1
            else "tangential 1-q symmetric Dyson"
        ),
        threshold=vacate_threshold,
        _force=_force_vacate,
    ):
        posted = (
            _post_cusolvermp_lu_chunk_room(
                p, mesh_xy, n_ext, tile_bytes, eff_qc=1, keep_v=True, room_key=room_key,
            )
            if b_q == 1 else False
        )
        try:
            with v_h.open_session(q_list):
                if b_q > 1:
                    rep0 = NamedSharding(mesh_xy, P())
                    pref_d = device_put_process_local_cached(np.complex128(pref), rep0)
                    zero_i32 = device_put_process_local_cached(np.int32(0), rep0)
                    prep_fn = _sym_dyson_prep_1q_program(
                        mesh_xy, n_ext, donate_chi=True, batch_width=b_q,
                    )
                    fin_fn = _sym_dyson_finish_wc_1q_program(mesh_xy, n_ext, batch_width=b_q)
                    add_hh_own_fn = _sym_dyson_add_hh_1q_program(
                        mesh_xy, n_ext, consume_h=True, batch_width=b_q,
                    )
                    add_hh_keep_fn = _sym_dyson_add_hh_1q_program(
                        mesh_xy, n_ext, consume_h=False, batch_width=b_q,
                    )
                    slope_fn = _sym_dyson_slope_1q_program(
                        mesh_xy, n_ext, donate_w=True, donate_dchi=True, batch_width=b_q,
                    )

                    def _concat_and_release(parts_list, release_parts: bool):
                        if len(parts_list) == 1:
                            arr = parts_list[0]
                            return arr if release_parts else jnp.copy(arr)
                        out = _concat_q_program(mesh_xy, len(parts_list))(*parts_list)
                        if release_parts:
                            for _el in parts_list:
                                if _el is not out:
                                    collectives.release_host_spill(_el)
                        return out

                    for start in range(0, n_q_list, b_q):
                        stop = min(n_q_list, start + b_q)
                        q_chunk = q_list[start:stop]
                        chunk_len = len(q_chunk)
                        pad_rows = b_q - chunk_len
                        h_work = chi_work = A_b = B_b = Y_b = wc_b = w_b = dchi_work = dwc_b = None
                        owns_h_work = False
                        chi_list: list = []
                        dchi_list: list = []
                        try:
                            is_contig = (
                                chunk_len == 1
                                or q_chunk == list(range(q_chunk[0], q_chunk[0] + chunk_len))
                            )
                            if is_contig:
                                h_raw = v_h.read_q_span(q_chunk[0], q_chunk[-1] + 1, mesh_xy)
                                owns_h_raw = (not v_h.is_resident) or (h_raw is not v_h.source)
                            else:
                                h_parts = [v_h.read_1q(q_i, mesh_xy) for q_i in q_chunk]
                                h_raw = _concat_and_release(h_parts, release_parts=True)
                                owns_h_raw = True
                            if pad_rows > 0:
                                h_work = _pad_zero_q_program(mesh_xy, pad_rows)(h_raw)
                                if owns_h_raw and h_work is not h_raw:
                                    collectives.release_host_spill(h_raw)
                                owns_h_work = True
                            else:
                                h_work = h_raw
                                owns_h_work = owns_h_raw
                            h_raw = None

                            for i_c, q_i in enumerate(q_chunk):
                                chi_list.append(chi_1q_fn(start + i_c, q_i))
                            chi_raw = _concat_and_release(chi_list, release_parts=bool(donate_chi))
                            chi_list.clear()
                            if pad_rows > 0:
                                chi_work = _pad_zero_q_program(mesh_xy, pad_rows)(chi_raw)
                                if chi_work is not chi_raw:
                                    collectives.release_host_spill(chi_raw)
                            else:
                                chi_work = chi_raw
                            chi_raw = None

                            A_b, B_b = prep_fn(h_work, chi_work, pref_d)
                            if A_b is not chi_work and B_b is not chi_work:
                                collectives.release_host_spill(chi_work)
                            chi_work = None

                            Y_b = p.batched(A_b, B_b, _route=ROUTE_BATCH_RESHARD)
                            if Y_b is not A_b:
                                collectives.release_host_spill(A_b)
                            if Y_b is not B_b:
                                collectives.release_host_spill(B_b)
                            A_b = B_b = None

                            wc_b = fin_fn(h_work, Y_b)
                            if wc_b is not Y_b:
                                collectives.release_host_spill(Y_b)
                            Y_b = None

                            if dchi_1q_fn is not None:
                                w_b = (add_hh_own_fn if owns_h_work else add_hh_keep_fn)(h_work, wc_b)
                                if owns_h_work and w_b is not h_work:
                                    collectives.release_host_spill(h_work)
                                h_work = None
                                owns_h_work = False

                                for i_c, q_i in enumerate(q_chunk):
                                    dchi_list.append(dchi_1q_fn(start + i_c, q_i))
                                dchi_raw = _concat_and_release(
                                    dchi_list, release_parts=bool(donate_dchi),
                                )
                                dchi_list.clear()
                                if pad_rows > 0:
                                    dchi_work = _pad_zero_q_program(mesh_xy, pad_rows)(dchi_raw)
                                    if dchi_work is not dchi_raw:
                                        collectives.release_host_spill(dchi_raw)
                                else:
                                    dchi_work = dchi_raw
                                dchi_raw = None

                                dwc_b = slope_fn(w_b, dchi_work, pref_d)
                                if dwc_b is not w_b:
                                    collectives.release_host_spill(w_b)
                                w_b = None
                                if dwc_b is not dchi_work:
                                    collectives.release_host_spill(dchi_work)
                                dchi_work = None
                            else:
                                if owns_h_work and h_work is not None:
                                    collectives.release_host_spill(h_work)
                                h_work = None
                                owns_h_work = False

                            if on_q_solved is not None:
                                sl1 = _slice_q_span_program(mesh_xy, 1)
                                for i_c, q_i in enumerate(q_chunk):
                                    qi_dev = device_put_process_local_cached(np.int32(i_c), rep0)
                                    wc_i = sl1(wc_b, qi_dev)
                                    dwc_i = None if dwc_b is None else sl1(dwc_b, qi_dev)
                                    on_q_solved(start + i_c, q_i, wc_i, dwc_i)
                                collectives.release_host_spill(wc_b)
                                if dwc_b is not None:
                                    collectives.release_host_spill(dwc_b)
                                wc_b = dwc_b = None
                            else:
                                if pad_rows > 0:
                                    sl_real = _slice_q_span_program(mesh_xy, chunk_len)
                                    wc_real = sl_real(wc_b, zero_i32)
                                    collectives.release_host_spill(wc_b)
                                    wc_b = None
                                    wc_parts.append(wc_real)
                                    if dwc_b is not None:
                                        dwc_real = sl_real(dwc_b, zero_i32)
                                        collectives.release_host_spill(dwc_b)
                                        dwc_b = None
                                        dwc_parts.append(dwc_real)
                                else:
                                    wc_parts.append(wc_b)
                                    wc_b = None
                                    if dwc_b is not None:
                                        dwc_parts.append(dwc_b)
                                        dwc_b = None
                        except BaseException:
                            for _el in chi_list:
                                if donate_chi:
                                    collectives.release_host_spill(_el)
                            for _el in dchi_list:
                                if donate_dchi:
                                    collectives.release_host_spill(_el)
                            if owns_h_work and h_work is not None:
                                collectives.release_host_spill(h_work)
                            for _buf in (chi_work, A_b, B_b, Y_b, wc_b, w_b, dchi_work, dwc_b):
                                if _buf is not None:
                                    collectives.release_host_spill(_buf)
                            raise
                else:
                    for pos, q in enumerate(q_list):
                        h_1q = v_h.read_1q(q, mesh_xy)
                        owns_h = not v_h.is_resident
                        chi_1q = None
                        try:
                            chi_1q = chi_1q_fn(pos, q)
                            dchi_loader = (
                                None if dchi_1q_fn is None
                                else (lambda _p=pos, _q=q: dchi_1q_fn(_p, _q))
                            )
                            res = dyson_sym_1q_donated(
                                h_1q, chi_1q, n=n_ext, pref=pref, mesh_xy=mesh_xy,
                                dchi_1q_fn=dchi_loader, lu_plan=p,
                                donate_chi=donate_chi, donate_dchi=donate_dchi,
                                consume_h=owns_h, post_chunk_room=False,
                            )
                        except BaseException:
                            if donate_chi and chi_1q is not None:
                                collectives.release_host_spill(chi_1q)
                            raise
                        finally:
                            if owns_h:
                                collectives.release_host_spill(h_1q)
                        last_out = res
                        if on_q_solved is not None:
                            if posted and pos == n_q_list - 1:
                                for _leaf in jax.tree.leaves(res):
                                    if isinstance(_leaf, jax.Array) and not _leaf.is_deleted():
                                        jax.block_until_ready(_leaf)
                            if dchi_1q_fn is None:
                                on_q_solved(pos, q, res, None)
                            else:
                                on_q_solved(pos, q, res[0], res[1])
                        else:
                            if dchi_1q_fn is None:
                                wc_parts.append(res)
                            else:
                                wc_parts.append(res[0])
                                dwc_parts.append(res[1])
        except BaseException:
            for _buf in wc_parts:
                collectives.release_host_spill(_buf)
            for _buf in dwc_parts:
                collectives.release_host_spill(_buf)
            wc_parts.clear()
            dwc_parts.clear()
            raise
        finally:
            if posted:
                _active_exc = sys.exc_info()[1]
                try:
                    for _leaf in jax.tree.leaves(last_out):
                        if isinstance(_leaf, jax.Array) and not _leaf.is_deleted():
                            jax.block_until_ready(_leaf)
                    if wc_parts and isinstance(wc_parts[-1], jax.Array) and not wc_parts[-1].is_deleted():
                        jax.block_until_ready(wc_parts[-1])
                    if dwc_parts and isinstance(dwc_parts[-1], jax.Array) and not dwc_parts[-1].is_deleted():
                        jax.block_until_ready(dwc_parts[-1])
                except BaseException:
                    if _active_exc is None:
                        raise
                finally:
                    p.chunk_room(n_ext, n_ext, None)
    if on_q_solved is not None:
        return None
    if len(wc_parts) == 1:
        wc_all = wc_parts[0]
    else:
        wc_all = jnp.concatenate(wc_parts, axis=0)
        for _buf in wc_parts:
            collectives.release_host_spill(_buf)
    if dchi_1q_fn is None:
        return wc_all
    if len(dwc_parts) == 1:
        dwc_all = dwc_parts[0]
    else:
        dwc_all = jnp.concatenate(dwc_parts, axis=0)
        for _buf in dwc_parts:
            collectives.release_host_spill(_buf)
    return wc_all, dwc_all


def dyson_a_build_q_block(
    qc: int,
    tile_bytes: float,
    room_bytes: float | None = None,
) -> int:
    """Room-aware Dyson A-build q-block width ``qb`` in ``[1, qc]``.

    Scales the q-block cap with available device room
    (``max(128 MiB, 0.15 * room)``) so multi-GB GPU pools batch multiple ``q``
    parents per ``panel_matmul`` instead of collapsing to ``qb = 1`` at
    ``M > 128 MiB``.
    """
    cap = float(128 << 20)
    if room_bytes is not None and float(room_bytes) > 0.0:
        cap = max(cap, 0.15 * float(room_bytes))
    return max(1, min(int(qc), int(cap // max(1.0, float(tile_bytes)))))


def dyson_panel_cap_bytes(
    tile_bytes: float,
    room_bytes: float | None = None,
    *,
    width: int = 1,
) -> int:
    """Room-aware ``panel_matmul`` cap for Dyson A-build: ``min(2 * w * M, max(256 MiB, 0.10 * room))``."""
    w = max(1, int(width))
    cap = float(256 << 20)
    if room_bytes is not None and float(room_bytes) > 0.0:
        cap = max(cap, 0.10 * float(room_bytes))
    return max(1, int(min(2.0 * float(w) * float(tile_bytes), cap)))


def dyson_q_chunk(n: int, stack: int, ranks: int, budget: float | None = None,
                  *, contexts: float = 0.0, allocator_room: float | None = None,
                  donate_lu: bool = False) -> int:
    """Automatic q-chunk width ``c`` in ``[1, stack]`` for distributed-face Dyson.

    Row-major C++ ``lorrax_cusolvermp_batched_solve_lu_rm`` allocates only one
    1-q transpose scratch pair (``2 * M``) serially across ``q`` (or ``0 * M``
    when in-place donated LU is active via ``donate_lu=True``), so chunk width
    ``c`` adds ``(2 * c + rm_tiles) * M`` working tiles beside resident
    ``V + W_acc`` (``2 * stack * M``).  Whenever full-stack working tiles fit
    within the comfort headroom (``0.40`` standard, ``0.55`` with donated LU),
    run the full stack in one pass (``c == stack``).  Otherwise shrink ``c``
    (down to ``1``) within budget and ``allocator_room``.
    """
    stack = max(1, int(stack))
    if stack == 1 or (budget is None and allocator_room is None):
        return stack
    tile = 16.0 * int(n) * int(n) / max(1, int(ranks))
    rm_tiles = 0.0 if bool(donate_lu) else 2.0
    comfort_frac = 0.55 if bool(donate_lu) else 0.40
    c = stack
    if budget is not None:
        comfort = comfort_frac * max(0.0, float(budget) - float(contexts))
        if (4.0 * stack + rm_tiles) * tile > comfort:
            extra = max(0.0, comfort - (2.0 * stack + rm_tiles) * tile)
            c = min(c, max(1, int(extra // max(1.0, 2.0 * tile))))
    if allocator_room is not None:
        comfort_alloc = comfort_frac * max(0.0, float(allocator_room))
        if (2.0 * stack + rm_tiles) * tile > comfort_alloc:
            extra_alloc = max(0.0, comfort_alloc - rm_tiles * tile)
            c = min(c, max(1, int(extra_alloc // max(1.0, 2.0 * tile))))
    return max(1, min(stack, int(c)))


#: When a single 1-q local shard (``1 * M``) meets or exceeds 512 MiB, drain
#: ``q - 1`` async D2H before issuing ``q`` H2D so multi-GB D2H and H2D bursts
#: never overlap inside PJRT's pinned host BFC pool.
_PINNED_BURST_FLUSH_BYTES = PINNED_BURST_FLUSH_BYTES


def _writer_d2h_done_on_submit(writer) -> bool:
    """Return True when ``writer.submit()`` finishes GPU D2H synchronously (host-only async I/O).

    Writers such as :meth:`file_io.slab_io.SlabIO.open_contig_writer`
    (and :class:`gw.gw_output.DirectW0SlabWriter` backed by ``SlabIO(..., async_contig=True)``)
    complete all GPU->host staging and free GPU buffers synchronously inside
    ``submit()``, leaving only pure host ``os.pwrite`` on a background thread.
    Flushing such writers before ``q + 1`` H2D or Dyson solve would serialize
    disk writes with compute for zero GPU/pinned-memory benefit; instead they
    drain only right before the next ``submit()`` and at loop end.
    """
    flag = getattr(writer, "d2h_done_on_submit", None)
    if flag is not None:
        return bool(flag)
    pw = getattr(writer, "_posix_writer", None)
    if pw is not None:
        return bool(getattr(pw, "d2h_done_on_submit", False))
    return False


def _run_1q_host_staged_dyson(
    V_flat,
    chi_flat,
    pref: jax.Array,
    *,
    solve_1q_fn,
    mesh_xy: Mesh,
    n_ext: int,
    v_slice_fn=None,
    on_q_solved=None,
    pass_v_to_callback: bool = False,
    out_host=None,
    release_v_on_consume: bool = False,
    release_chi_on_consume: bool = False,
    write_output: bool = True,
    async_writer=None,
    progress_title: str | None = None,
    donate_v: bool = False,
    sync_last_when_no_output: bool = False,
):
    """Unified 1-q host-staged Dyson executor shared by local and distributed solvers.

    Owns ``LoopProgress``, ``dyson.1q_{h2d,solve,d2h}`` timers, the PJRT
    pinned-burst flush guard (:data:`_PINNED_BURST_FLUSH_BYTES`), pipelined
    :class:`common.collectives.AsyncQHostWriter`, optional ``v_slice_fn(q)``
    1-q Coulomb provider, progressive ``V``/``chi`` host release, and
    exception-safe GPU cleanup.
    """
    import contextlib
    from common import collectives

    if not collectives.is_host_spill(chi_flat):
        raise ValueError(
            "_run_1q_host_staged_dyson requires host-staged chi0 (Tier 2); "
            "enter through solve_w for automatic promotion"
        )
    if (V_flat is None) == (v_slice_fn is None):
        raise ValueError(
            "_run_1q_host_staged_dyson requires exactly one of V_flat or v_slice_fn"
        )
    out_shape = tuple(int(s) for s in chi_flat.shape)
    nb = out_shape[0]
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))
    v_is_spill = (V_flat is not None) and collectives.is_host_spill(V_flat)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    shard_bytes = 16 * (int(n_ext) // px) * (int(n_ext) // py)

    out_spill = (
        out_host if out_host is not None else
        (collectives.allocate_q_host_spill(out_shape, np.complex128, nat)
         if write_output else None)
    )
    if async_writer is not None and out_spill is not None and hasattr(async_writer, "register_disk_spill"):
        async_writer.register_disk_spill(out_spill)
    writer_cm = (
        contextlib.nullcontext(async_writer) if async_writer is not None
        else collectives.AsyncQHostWriter(disk_spills=[out_spill])
    )
    prog = None
    if progress_title and nb >= 1:
        from common.progress import LoopProgress
        prog = LoopProgress(
            nb, title=progress_title, item_name="q-point",
            max_updates=min(nb, 10), quiet_single=True,
        )
        prog.start()
    with writer_cm as writer:
        d2h_done_on_submit = _writer_d2h_done_on_submit(writer)
        # Drain q-1 async D2H BEFORE q H2D when 1*M >= 512 MiB (avoid overlapping
        # multi-GB D2H/H2D bursts in PJRT's pinned BFC pool) or when v_slice_fn
        # may run GPU work (e.g. unfold_isdf_operator) during 1-q V staging.
        # Skip BOTH pre-H2D and pre-solve flushes when the writer already completed
        # GPU D2H inside submit() (pure host os.pwrite overlaps q+1 H2D & Dyson,
        # flushing only right before the next submit() and at loop end).
        flush_before_h2d = (not d2h_done_on_submit) and (
            (shard_bytes >= _PINNED_BURST_FLUSH_BYTES) or (v_slice_fn is not None)
        )
        flush_before_solve = (not d2h_done_on_submit) and (not flush_before_h2d)
        try:
            chi_is_disk = collectives.is_disk_spill(chi_flat)
            if chi_is_disk and nb > 0:
                chi_flat.prefetch(0)
            for q0 in range(nb):
                q1 = q0 + 1
                if flush_before_h2d:
                    with timing.section("dyson.1q_d2h"):
                        writer.flush()
                V_c = None
                chi_c = None
                W_c = None
                owns_v_c = bool(v_slice_fn is not None or v_is_spill or donate_v)
                try:
                    with timing.section("dyson.1q_h2d"):
                        if v_slice_fn is not None:
                            V_c = v_slice_fn(q0)
                        elif v_is_spill:
                            V_c = collectives.slice_host_spill(V_flat, q0, q1)
                            if release_v_on_consume and collectives.is_q_spill(V_flat):
                                collectives.release_q_slice(V_flat, q0, q1)
                        elif donate_v:
                            V_c = jnp.copy(V_flat[q0:q1])
                        else:
                            V_c = V_flat[q0:q1]
                        chi_c = collectives.slice_host_spill(chi_flat, q0, q1)
                        if release_chi_on_consume and collectives.is_q_spill(chi_flat):
                            collectives.release_q_slice(chi_flat, q0, q1)
                        if chi_is_disk and q1 < nb:
                            chi_flat.prefetch(q1)
                    if flush_before_solve:
                        # Drain q0-1 async D2H BEFORE peak solve -> 0 B net peak increase.
                        with timing.section("dyson.1q_d2h"):
                            writer.flush()
                    with timing.section("dyson.1q_solve"):
                        W_c = solve_1q_fn(V_c, chi_c, pref)
                    if W_c is not chi_c:
                        collectives.release_host_spill(chi_c)
                    chi_c = None
                    if not pass_v_to_callback:
                        if owns_v_c and W_c is not V_c:
                            collectives.release_host_spill(V_c)
                        V_c = None
                    if on_q_solved is not None:
                        res = (
                            on_q_solved(q0, W_c, V_c) if pass_v_to_callback
                            else on_q_solved(q0, W_c)
                        )
                        if res is not None:
                            if res is not W_c:
                                collectives.release_host_spill(W_c)
                            W_c = res
                    if pass_v_to_callback:
                        if owns_v_c and W_c is not V_c:
                            collectives.release_host_spill(V_c)
                        V_c = None
                    if write_output and out_spill is not None:
                        with timing.section("dyson.1q_d2h"):
                            writer.submit(out_spill, q0, W_c, delete=True, overlap=True)
                    else:
                        if (sync_last_when_no_output and q0 == nb - 1
                                and not getattr(writer, "has_pending", bool(getattr(writer, "_pending", None)))):
                            if (isinstance(W_c, jax.Array)
                                    and not isinstance(W_c, jax.core.Tracer)
                                    and not W_c.is_deleted()):
                                jax.block_until_ready(W_c)
                            else:
                                # W_c was donated/deleted by on_q_solved; drain device stream cleanly.
                                jax.effects_barrier()
                        collectives.release_host_spill(W_c)
                    W_c = None
                except BaseException:
                    collectives.release_host_spill(W_c)
                    if owns_v_c:
                        collectives.release_host_spill(V_c)
                    collectives.release_host_spill(chi_c)
                    raise
                if prog is not None:
                    prog.step(
                        count=q1 - q0,
                        note=(f"q {q0 + 1}..{q1} / {nb}" if (q1 - q0) > 1 else None),
                    )
            with timing.section("dyson.1q_d2h"):
                writer.flush()
            if prog is not None:
                prog.finish()
        except BaseException:
            writer.discard()
            raise
    return out_spill


def _get_w_solve_fn(mesh_xy: Mesh, nq: int, n_rmu: int, n_rmu_logical: int, *,
                    mode: str, distrib_la_batched_route: str = "auto",
                    room: int | None = None, q_chunk: int | None = None):
    """Unified W = (I - pref·V·χ)⁻¹ V solve on ``P(None,'x','y')`` via ``distrib_la``.

    ``mode='local'`` runs 1-round face↔batch ``all_to_all`` staging (rounds of at
    most ``P`` parents = 1 whole matrix/rank/round when ``Q > P``) via
    :func:`distrib_la.local_batch` + :func:`distrib_la.solve_local`; ``mode='distributed'``
    builds ``A = I - pref·V·χ`` via :func:`distrib_la.panel_matmul` and solves via
    :func:`distrib_la.plan` (``solve_lu``, ``batched_route``), automatically chunking
    the ``q`` axis to ``q_chunk`` parents at a time when stacking all ``Q`` exceeds
    comfortable room.  Donates ``chi_flat``; never mutates ``V_flat``.
    See docs/theory/bispinor-gw.md#dyson.
    """
    del nq
    n_ext = int(n_rmu)
    n_log = int(n_rmu_logical)
    if n_log > n_ext:
        raise ValueError(
            f"_get_w_solve_fn({mode}): n_rmu_logical={n_log} exceeds extent {n_ext}")
    if mode != "distributed" or room is None:
        room_key = None
    else:
        r = int(room)
        room_key = r if r < (1 << 28) else (r >> 28) << 28
    route_key = str(distrib_la_batched_route) if mode == "distributed" else ""
    qc_key = None if (mode != "distributed" or q_chunk is None) else max(1, int(q_chunk))
    cache_key = (mode, _mesh_key(mesh_xy), n_ext, n_log, route_key, room_key, qc_key)
    hit = _w_solve_cache.get(cache_key)
    if hit is not None:
        return hit

    nat = NamedSharding(mesh_xy, P(None, 'x', 'y'))

    if mode == "local":
        from distrib_la import local_batch, solve_local

        def _local_dyson(V_b, chi_b):
            eye = jnp.eye(n_log, dtype=V_b.dtype)
            return solve_at_logical(
                lambda v, c: solve_local(eye - v @ c, v),
                n_log, (V_b, chi_b), pad_axes=(-2, -1))

        _run = local_batch(_local_dyson, mesh_xy, out_layout="face")
        ranks = int(mesh_xy.size)

        @partial(jax.jit, donate_argnums=(1,), out_shardings=nat)
        def _solve(V_flat: jax.Array, chi_flat: jax.Array, pref: jax.Array) -> jax.Array:
            nb = int(V_flat.shape[0])
            if nb <= ranks:
                return _run(V_flat, pref * chi_flat)
            # 1-round staging: at most P parents (1 whole matrix/rank) live per round.
            n_full, rem = divmod(nb, ranks)
            W_acc = chi_flat

            def _round(r, acc):
                s = r * ranks
                V_r = jax.lax.dynamic_slice_in_dim(V_flat, s, ranks, axis=0)
                chi_r = jax.lax.dynamic_slice_in_dim(acc, s, ranks, axis=0)
                W_r = _run(V_r, pref * chi_r)
                return jax.lax.dynamic_update_slice_in_dim(acc, W_r, s, axis=0)

            W_acc = jax.lax.fori_loop(0, n_full, _round, W_acc)
            if rem > 0:
                W_acc, V_flat = jax.lax.optimization_barrier((W_acc, V_flat))
                W_tail = _run(V_flat[n_full * ranks:], pref * W_acc[n_full * ranks:])
                W_acc = W_acc.at[n_full * ranks:].set(W_tail)
            return W_acc

        _w_solve_cache[cache_key] = _solve
        return _solve

    from jax import shard_map
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import panel_matmul, plan as linalg_plan

    p = linalg_plan(
        "solve_lu", mesh_xy, backend="distributed", n=n_ext,
        batched_route=distrib_la_batched_route, budget_bytes=room_key)
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)

    def _logical_tile(A_loc):
        if n_log == n_ext:
            return A_loc
        i0 = jax.lax.axis_index('x') * (n_ext // px)
        j0 = jax.lax.axis_index('y') * (n_ext // py)
        logical = jnp.logical_and(
            i0 + jnp.arange(n_ext // px)[:, None] < n_log,
            j0 + jnp.arange(n_ext // py)[None, :] < n_log)
        return jnp.where(logical[None, :, :], A_loc, jnp.zeros((), dtype=A_loc.dtype))

    @partial(shard_map, mesh=mesh_xy, in_specs=P(None, 'x', 'y'),
             out_specs=P(None, 'x', 'y'), check_vma=False)
    def _mask_face(value):
        return _logical_tile(value)

    @partial(shard_map, mesh=mesh_xy, in_specs=P(None, 'x', 'y'),
             out_specs=P(None, 'x', 'y'), check_vma=False)
    def _identity_minus(prod):
        i0 = jax.lax.axis_index('x') * (n_ext // px)
        j0 = jax.lax.axis_index('y') * (n_ext // py)
        eye_tile = jnp.equal(
            i0 + jnp.arange(n_ext // px)[:, None],
            j0 + jnp.arange(n_ext // py)[None, :]).astype(prod.dtype)
        return eye_tile[None, :, :] - prod

    def _ab_from_slices(V_c, chi_c, pref, width):
        V_m = _mask_face(V_c)
        chi_m = _mask_face(pref * chi_c)
        panel_cap = dyson_panel_cap_bytes(tile_bytes, room_key, width=width)
        prod = panel_matmul(V_m, chi_m, mesh=mesh_xy, panel_bytes=panel_cap)
        # Fresh RHS buffer (never alias caller's V_flat — p.batched donates A & B).
        B = jnp.copy(V_m) if n_log == n_ext else V_m
        return _identity_minus(prod), B

    from distrib_la import cuda_lhs_jit

    @cuda_lhs_jit(mesh_xy, donate_argnums=(1,), out_shardings=(nat, nat))
    def _prepare_ab(V_flat, chi_flat, pref):
        return _ab_from_slices(V_flat, chi_flat, pref, int(V_flat.shape[0]))

    chunk_prep_cache: dict = {}

    def _chunk_prep(width: int):
        fn = chunk_prep_cache.get(width)
        if fn is None:
            @cuda_lhs_jit(mesh_xy, out_shardings=(nat, nat))
            def _prep(V_all, W_all, pref, q0):
                V_c = jax.lax.dynamic_slice_in_dim(V_all, q0, width, axis=0)
                chi_c = jax.lax.dynamic_slice_in_dim(W_all, q0, width, axis=0)
                return _ab_from_slices(V_c, chi_c, pref, width)
            fn = chunk_prep_cache[width] = _prep
        return fn

    @cuda_lhs_jit(mesh_xy, donate_argnums=(0, 1), out_shardings=(nat, nat))
    def _ab_1q_donate(V_c, chi_c, pref):
        V_m = _mask_face(V_c)
        chi_m = _mask_face(pref * chi_c)
        panel_cap = dyson_panel_cap_bytes(tile_bytes, room_key, width=1)
        prod = panel_matmul(V_m, chi_m, mesh=mesh_xy, panel_bytes=panel_cap)
        return _identity_minus(prod), V_m

    @partial(jax.jit, donate_argnums=(0,), out_shardings=nat)
    def _chunk_write(W_all, W_c, q0):
        return jax.lax.dynamic_update_slice_in_dim(W_all, W_c, q0, axis=0)

    def _post_dyson_chunk_room(eff_qc: int, *, keep_v: bool = False) -> bool:
        return _post_cusolvermp_lu_chunk_room(
            p, mesh_xy, n_ext, tile_bytes, eff_qc, keep_v=keep_v, room_key=room_key,
        )

    def _solve_dist(V_flat, chi_flat, pref: jax.Array, *,
                    v_slice_fn=None, on_q_solved=None,
                    pass_v_to_callback: bool = False,
                    out_host=None,
                    release_v: bool = False, release_chi: bool = False,
                    write_output: bool = True, async_writer=None,
                    progress_title: str | None = None):
        from common import collectives
        from distrib_la import Plan as _DlaPlan

        nb = int(chi_flat.shape[0])
        v_spilled = (V_flat is not None) and collectives.is_host_spill(V_flat)
        chi_spilled = collectives.is_host_spill(chi_flat)
        if (v_spilled or v_slice_fn is not None or on_q_solved is not None) and not chi_spilled:
            raise ValueError(
                "_solve_dist: host-staged V, v_slice_fn, or on_q_solved requires host-staged chi0 "
                "(Tier 2); enter through solve_w for automatic promotion"
            )
        host_staged = chi_spilled
        if host_staged:
            eff_qc = 1
        elif qc_key is not None:
            eff_qc = min(nb, qc_key)
        elif room_key is not None:
            donate_active = bool(isinstance(p, _DlaPlan) and p.backend in ("cusolvermp", "scalapack"))
            eff_qc = dyson_q_chunk(
                n_ext, nb, px * py, allocator_room=room_key, donate_lu=donate_active,
            )
        else:
            eff_qc = nb
        posted = _post_dyson_chunk_room(eff_qc, keep_v=bool(pass_v_to_callback and chi_spilled))
        out_arr = None
        try:
            if not host_staged and eff_qc >= nb:
                A, B = _prepare_ab(V_flat, chi_flat, pref)
                try:
                    out_arr = (
                        p.batched(A, B, donate=True)
                        if isinstance(p, _DlaPlan)
                        else p.batched(A, B)
                    )
                except BaseException:
                    collectives.release_host_spill(A)
                    collectives.release_host_spill(B)
                    raise
                if out_arr is not A:
                    collectives.release_host_spill(A)
                if out_arr is not B:
                    collectives.release_host_spill(B)
                return out_arr
            _p_accepts_donate = isinstance(p, _DlaPlan)
            if chi_spilled:
                def _dist_solve_1q(V_c, chi_c, pref_c):
                    # When pass_v_to_callback=True, keep V_c intact (donate only chi_c
                    # via _prepare_ab) so on_q_solved reuses V_c without a 2nd disk read.
                    if pass_v_to_callback:
                        A_c, B_c = _prepare_ab(V_c, chi_c, pref_c)
                    else:
                        A_c, B_c = _ab_1q_donate(V_c, chi_c, pref_c)
                    del V_c, chi_c
                    try:
                        W_c = (
                            p.batched(A_c, B_c, donate=True)
                            if _p_accepts_donate else p.batched(A_c, B_c)
                        )
                    except BaseException:
                        collectives.release_host_spill(A_c)
                        collectives.release_host_spill(B_c)
                        raise
                    if W_c is not A_c:
                        collectives.release_host_spill(A_c)
                    if W_c is not B_c:
                        collectives.release_host_spill(B_c)
                    return W_c

                out_arr = _run_1q_host_staged_dyson(
                    V_flat, chi_flat, pref,
                    solve_1q_fn=_dist_solve_1q,
                    mesh_xy=mesh_xy, n_ext=n_ext,
                    v_slice_fn=v_slice_fn,
                    on_q_solved=on_q_solved,
                    pass_v_to_callback=bool(pass_v_to_callback),
                    out_host=out_host,
                    release_v_on_consume=release_v,
                    release_chi_on_consume=release_chi,
                    write_output=write_output,
                    async_writer=async_writer,
                    progress_title=progress_title,
                    donate_v=not bool(pass_v_to_callback),
                    sync_last_when_no_output=bool(posted),
                )
                return out_arr
            # Resident q-chunked distributed Dyson: materialize only eff_qc parents
            # in (A, B) plus C++ 1-q transpose scratch (d_A_col, d_B_col) and update chi_flat in place.
            W_acc = chi_flat
            rep0 = NamedSharding(mesh_xy, P())
            prog = None
            if progress_title and nb >= 1:
                from common.progress import LoopProgress
                prog = LoopProgress(
                    nb, title=progress_title, item_name="q-point",
                    max_updates=min(nb, 10), quiet_single=True,
                )
                prog.start()
            for q0 in range(0, nb, eff_qc):
                w = min(eff_qc, nb - q0)
                q1 = q0 + w
                q0_i = device_put_process_local_cached(np.int32(q0), rep0)
                A_c, B_c = _chunk_prep(w)(V_flat, W_acc, pref, q0_i)
                W_c = (
                    p.batched(A_c, B_c, donate=True)
                    if _p_accepts_donate else p.batched(A_c, B_c)
                )
                del A_c, B_c
                is_last = (q0 + w >= nb)
                if write_output:
                    W_acc = _chunk_write(W_acc, W_c, q0_i)
                elif (posted and is_last
                      and isinstance(W_c, jax.Array)
                      and not isinstance(W_c, jax.core.Tracer)
                      and not W_c.is_deleted()):
                    jax.block_until_ready(W_c)
                if isinstance(W_c, jax.Array) and not W_c.is_deleted():
                    W_c.delete()
                del W_c
                if prog is not None:
                    prog.step(
                        count=w,
                        note=(f"q {q0 + 1}..{q1} / {nb}" if w > 1 else None),
                    )
            if prog is not None:
                prog.finish()
            if not write_output:
                if isinstance(W_acc, jax.Array) and not W_acc.is_deleted():
                    W_acc.delete()
                out_arr = None
                return None
            out_arr = W_acc
            return out_arr
        finally:
            if posted:
                _active_exc = sys.exc_info()[1]
                try:
                    if (isinstance(out_arr, jax.Array)
                            and not isinstance(out_arr, jax.core.Tracer)
                            and not out_arr.is_deleted()):
                        jax.block_until_ready(out_arr)
                except BaseException:
                    if _active_exc is None:
                        raise
                finally:
                    p.chunk_room(n_ext, n_ext, None)

    _w_solve_cache[cache_key] = _solve_dist
    return _solve_dist


def produce_w_bank(wfns, meta, config, *, mesh_xy, sym, sample_plan, bank_io, print_fn=print):
    """Produce physical Wc/dWc_ds in the current-map scratch transaction.

    ``sample_plan`` is the resolved flat point/role plan. ``bank_io`` names the
    initialized scratch, identity, authenticated Coulomb resource and provider
    workspace bounds. Runtime samples have shape
    ``[q_batch,sample_batch,mu_p,mu_p]`` at ``P(None,None,'x','y')``; units are
    Ry and Ry^-1. See ``gw.response_bank`` for the stage machinery.
    """
    from .response_bank import produce_sample_bank
    return produce_sample_bank(wfns, meta, config, mesh_xy=mesh_xy, sym=sym,
                               sample_plan=sample_plan, bank_io=bank_io, print_fn=print_fn)


def compute_response_moments(wfns, meta, config, *, mesh_xy, sym, bank_io):
    """Write exact physical M1/M3 (Ry^3/Ry^5) from six correlations.

    Runtime moments are ``[q_batch,mu_p,mu_p]`` at ``P(None,'x','y')``.
    The physical expansion coefficients are 2M1 and 2M3; no M5 is produced.
    Resources and current-state identity follow :func:`produce_w_bank`.
    """
    from .response_bank import compute_moment_bank
    return compute_moment_bank(wfns, meta, config, mesh_xy=mesh_xy, sym=sym,
                               bank_io=bank_io)


def response_coulomb_powers(
    meta, config, *, mesh_xy, bank_io, q_span,
    need_sqrt: bool = True, need_inv: bool = True,
):
    """Read one authenticated parent batch and return H, H_pinv, receipt.

    H=V^1/2 and H_pinv=V^-1/2 on the numerical PSD support (zero outside).
    Both outputs are packed complex128 ``[b,mu_p,mu_p]`` face arrays at
    ``P(None,'x','y')`` (or ``None`` for a root explicitly disabled via
    ``need_sqrt=False`` / ``need_inv=False`` on staged roots).
    """
    from .response_bank import (_bank_execution, _coulomb_batch, _receipt,
                                authenticate_coulomb)
    authenticate_coulomb(bank_io, bank_io["coulomb"]["q_irr_full_idx"])
    receipt = _receipt("coulomb", {}, bank_io)
    execute = _bank_execution(meta, mesh_xy, receipt, config)
    h, hi, ranks = _coulomb_batch(
        meta, config, bank_io, mesh_xy, q_span, execute,
        need_sqrt=bool(need_sqrt), need_inv=bool(need_inv),
    )
    receipt.update(support_ranks=ranks, completion=True)
    return h, hi, receipt


def _w_solve_pref_scalar(meta) -> float:
    """The physical-state prefactor in front of χ₀ in the Dyson solve; see docs/theory/bispinor-gw.md#dyson."""
    nq = int(meta.nk_tot)
    nspin = max(1, int(getattr(meta, 'nspin', 1)))
    nspinor_wfnfile = max(1, int(meta.nspinor_wfnfile))
    return 2.0 / (
        float(max(1, nq)) ** 0.5
        * float(nspin)
        * float(nspinor_wfnfile))


def dyson_route_prices(n, stack, ranks, contexts, lu_workspace=None, *,
                       q_chunk=None, host_staged_tier: int = 0,
                       keep_v_live: bool = False,
                       donate_cuda: bool = False,
                       room_bytes: float | None = None):
    """``(local, distributed)`` :class:`lxkit.memory.Price` of the W Dyson solve of
    ``stack`` q parents at side ``n`` on ``ranks`` devices (:func:`_dyson_route`'s
    admission, and ``gw.stage_inventory``'s).  ``contexts``: the providers'
    contexts the distributed route opens (``lxkit.memory.contexts()``);
    ``lu_workspace``: its provider's solve workspace outside XLA
    (:func:`dyson_lu_workspace`); ``q_chunk``: the distributed route's q-chunk
    width (default ``stack``, full batch; ``< stack`` from :func:`dyson_q_chunk`);
    ``host_staged_tier``: ``0`` resident (both V and chi0 on GPU), or ``2``
    (any ``> 0``) host-staged 1-q (both V and chi0 on ``QHostSpill``);
    ``keep_v_live``: for ``tier > 0``, ``True`` when 1-q ``V_c`` stays live
    across the LU solve for probe/callback (``5·M + lu_ws`` vs static ``4·M``);
    ``room_bytes``: optional available device room for room-aware ``qb`` and
    ``panel_cap`` scaling.

    Local stages in rounds of at most ``P`` parents (1 whole matrix/rank/round =
    ``5·16·n²`` beside the face stacks).  Distributed peaks at the larger of its
    two phases: resident faces (``2·stack`` for tier 0, ``0`` for tier 2) plus
    ``A, B`` for ``q_chunk`` parents and one 1-q transpose scratch pair
    ``d_A_col, d_B_col`` (``2·q_chunk + 2`` tiles, plus ``+1`` when ``keep_v_live``)
    beside the vendor workspace, or the A-build phase (room-aware panel cap in
    Tier 2)."""
    from lxkit import memory
    n2 = 16.0 * n * n
    stack = int(stack)
    tier = 2 if int(host_staged_tier) > 0 else 0
    live_stack = 2 * stack if tier == 0 else 0
    local_spread = (3 * stack if tier == 0 else 3) * n2
    local_price = memory.Price(operands=memory.Term(
        spread=local_spread, grid=lambda p: 5 * n2,
        source="V, chi, W faces + 1-round whole parent (3) + one LU pair (2)"), ranks=ranks)
    tile = n2 / int(ranks)
    qc = (1 if tier > 0 else (stack if q_chunk is None else max(1, min(stack, int(q_chunk)))))
    qb = dyson_a_build_q_block(qc, tile, room_bytes)
    ws = lu_workspace or memory.Term()
    extra_v_tile = 1 if (tier > 0 and keep_v_live) else 0
    rm_tiles = 0 if donate_cuda else 2
    lu_tiles = live_stack + 2 * qc + rm_tiles + extra_v_tile
    if tier > 0:
        # Tier 2 1-q Dyson: _ab_1q_donate caps panel_matmul scratch at
        # min(2*M, max(256 MiB, 0.10*room)) while donating V_c -> B.
        panel_cap = float(dyson_panel_cap_bytes(tile, room_bytes, width=1))
        build_base = 3.0 if donate_cuda else 4.0
        build_over = max(
            0.0,
            (build_base * tile + panel_cap) - lu_tiles * tile - ws.at(int(ranks)),
        )
        build_src = "Tier 2 1-q A-build panel cap beyond the LU"
    else:
        build_over = max(0.0, (live_stack + qc + 6 * qb) * tile - lu_tiles * tile - ws.at(int(ranks)))
        build_src = f"A-build q block ({qb} q, 6 tiles a q) beyond the LU"
    mesh_price = memory.Price(operands=memory.Term(
        spread=lu_tiles * n2,
        source=(f"V, chi faces (tier {tier}) + A, B for q_chunk={qc}/{stack} "
                f"+ 1-q transpose scratch ({lu_tiles} tiles)")),
        xla=memory.Term(build_over, source=build_src),
        vendor=ws, outside=contexts, ranks=ranks)
    return local_price, mesh_price


def dyson_lu_workspace(n, px, py, platform="CUDA", room=None):
    """The distributed W Dyson's solve workspace outside XLA per rank (:class:`lxkit.memory.Term`)
    on a ``px x py`` mesh: cuSOLVERMp's on CUDA, ``distrib_la.workspace.lu_workspace_model``
    at the layout its solve plan runs in ``room`` (:func:`dyson_room`; the shapes against the
    leg's measured rows; the source names the row); ROCm ``native2d`` panel buffers on ROCm;
    nothing for CPU/other providers.  Raises ``lu_layout``'s ValueError where cuSOLVERMp
    refuses the mesh (non-square, one tile over the room)."""
    from lxkit import memory
    plat_u = str(platform or "CUDA").strip().upper()
    if plat_u == "ROCM":
        n_i = max(0, int(n))
        px_i, py_i = max(1, int(px)), max(1, int(py))
        if px_i * py_i <= 1 or n_i <= 0:
            return memory.Term(source="ROCM single-rank solve_lu: no distributed panel workspace")
        panel_w = min(128, n_i)
        # native2d panel copies across row/col communicators: 16 * w * n * (2/px + 2/py) per rank.
        spread = 16.0 * float(panel_w) * float(n_i) * float(2 * py_i + 2 * px_i)
        return memory.Term(
            spread=spread,
            source="ROCM native2d solve_lu panel workspace",
        )
    if plat_u != "CUDA":
        return memory.Term(source=f"{plat_u} solve_lu: workspace inside the program")
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import lu_workspace_model
    return lu_workspace_model(int(n), int(px), int(py), 16, room)


def dyson_contexts(platform="CUDA"):
    """The provider contexts the distributed W Dyson prices outside the pool: on CUDA both
    cuSOLVERMp grids a GW process holds (``distrib_la.provider_contexts``), else the leg's."""
    from lxkit import memory
    plat_u = str(platform or "CUDA").strip().upper()
    return memory.contexts(layouts=2 if plat_u == "CUDA" else 1)


def dyson_room(n, stack, ranks, budget, contexts=0.0, allocator_room=None, *,
               q_chunk=None, host_staged_tier: int = 0, donate_lu: bool = False):
    """The distributed W Dyson plan's room per rank beside what its solve holds and its provider
    contexts (``contexts`` bytes), capped by the allocator's current room: what its solve plan
    gets as ``budget_bytes`` (the size route's cap, and the room cuSOLVERMp's one tile per rank
    must fit, ``distrib_la._cusolvermp.lu_one_tile``), so the admission prices the layout it runs.
    The solve holds live faces (``2·stack`` for tier 0, ``0`` for tier 2) and ``(A, B)``
    for ``q_chunk`` parents plus one 1-q transpose pair (:func:`dyson_route_prices`);
    ``lu_one_tile`` prices that 1-q transposed pair itself, so the room leaves out
    ``live_stack + 2·q_chunk`` faces."""
    tier = 2 if int(host_staged_tier) > 0 else 0
    qc = (1 if tier > 0 else
          (dyson_q_chunk(n, stack, ranks, budget, contexts=contexts, allocator_room=allocator_room,
                         donate_lu=bool(donate_lu))
           if q_chunk is None else max(1, min(int(stack), int(q_chunk)))))
    live_stack = 2 * int(stack) if tier == 0 else 0
    faces = 16.0 * n * n * (live_stack + 2 * qc) / int(ranks)
    room = max(0, int(budget - faces - float(contexts)))
    if allocator_room is None:
        return room
    # allocator_room is measured while live faces are already on device, before (A, B)
    # for qc parents are allocated (lu_one_tile prices the 1-q transpose pair itself).
    work_faces = 16.0 * n * n * (2 * qc) / int(ranks)
    return min(room, max(0, int(allocator_room - work_faces)))


def _dyson_route_plan(dyson, n, stack, mesh_xy, *, host_staged_tier: int = 0,
                      keep_v_live: bool = False):
    """``("local" | "distributed", room, q_chunk)``: shared planner for :func:`_dyson_route`
    and :func:`_resolve_w_solve_fn` so admission and execution always use the same
    ``dyson_budget``, ``contexts``, ``memory.room()`` snapshot, and ``q_chunk``."""
    from common.gpu_utils import device_budget_bytes
    from distrib_la import mesh_platform
    from lxkit import memory
    ranks = int(mesh_xy.size)
    tier = 2 if int(host_staged_tier) > 0 else 0
    site = f"W Dyson {int(stack)} x {int(n)}^2" + (f" (host-staged T{tier})" if tier > 0 else "")
    budget = device_budget_bytes()
    if ranks <= 1:
        return ("distributed", None, None) if dyson == "distributed" else ("local", None, None)
    platform = str(mesh_platform(mesh_xy) or "CUDA").strip().upper()
    contexts = dyson_contexts(platform)
    # memory.resolve(..., linalg="distributed") holds second_context outside room(),
    # not inside budget; account for it against budget when contexts(layouts=2) withheld 0.
    sec_ctx = float(memory.run().get("second_context", 0.0)) if (
        platform == "CUDA" and contexts.fixed == 0.0) else 0.0
    dyson_budget = max(0.0, budget - sec_ctx)
    alloc_room = memory.room()
    donate_cuda = platform == "CUDA"
    qc = (1 if tier > 0 else
          dyson_q_chunk(n, stack, ranks, dyson_budget, contexts=contexts.fixed,
                        allocator_room=alloc_room, donate_lu=donate_cuda))
    room = dyson_room(n, stack, ranks, dyson_budget, contexts.fixed, alloc_room,
                      q_chunk=qc, host_staged_tier=tier, donate_lu=donate_cuda)
    try:
        lu_ws, refused = dyson_lu_workspace(n, mesh_xy.shape['x'], mesh_xy.shape['y'],
                                            platform, room), None
    except ValueError as exc:
        lu_ws, refused = None, exc
    if dyson == "distributed":
        if refused is not None:
            raise refused
        return "distributed", room, qc
    local_price, mesh_price = dyson_route_prices(
        n, stack, ranks, contexts, lu_ws, q_chunk=qc, host_staged_tier=tier,
        keep_v_live=bool(keep_v_live), donate_cuda=donate_cuda,
        room_bytes=room)

    def probe():
        from ffi import _services
        _services.ensure_on_path()
        from distrib_la import resolve_backend
        resolve_backend("solve_lu", "distributed", mesh_xy, n=int(n), room=room)
    routes = (("local", local_price),) + (() if refused else (("distributed", mesh_price),))
    route = memory.admit(site, routes, budget, probe=probe)
    if route == "local" and local_price.bytes() > budget:
        raise RuntimeError(f"GATE w_dyson_capacity: {site} has no admitted route; "
                           + (f"the distributed solve is refused ({refused}); " if refused else "")
                           + f"whole-parent algebra needs {int(local_price.bytes())} bytes/rank "
                           f"over budget {int(budget)} and its distributed fallback did not fit")
    return ("local", None, None) if route == "local" else ("distributed", room, qc)


def _dyson_route(dyson, n, stack, mesh_xy):
    """Compat 2-tuple view of :func:`_dyson_route_plan` for unit tests."""
    return _dyson_route_plan(dyson, n, stack, mesh_xy)[:2]


def _resolve_w_solve_fn(meta, mesh_xy, *, n_rmu, n_rmu_logical=None,
                        dyson_solver=None,
                        distrib_la_batched_route: str = "batch_reshard",
                        pref=None, nq=None, stack=None,
                        host_staged_tier: int = 0,
                        keep_v_live: bool = False):
    """Return ``(solve_fn, pref)`` for the requested W plan; see docs/theory/bispinor-gw.md#dyson.

    ``pref``/``nq`` given (a caller with no ISDF ``meta``, e.g. the plane-wave
    response sphere): χ₀'s prefactor and the q count come from the caller.
    ``stack`` is the operands' q extent, which prices the local plan
    (:func:`_dyson_route`)."""
    from .gw_config import normalize_w_dyson_solver
    nq = int(meta.nk_tot) if nq is None else int(nq)
    stack_n = nq if stack is None else int(stack)
    dyson = normalize_w_dyson_solver(dyson_solver)
    routed, room, routed_qc = _dyson_route_plan(
        dyson, int(n_rmu), stack_n, mesh_xy, host_staged_tier=int(host_staged_tier),
        keep_v_live=bool(keep_v_live))
    if routed != dyson:
        # The provider plan, not route (c): staged whole matrices are what did not fit.
        dyson, distrib_la_batched_route = routed, "auto"
    pref_scalar = _w_solve_pref_scalar(meta) if pref is None else complex(pref)

    # Scalar charge solves take their logical prefix from ``meta``.  The
    # packed photon solve is a direct sum of independently padded channel
    # blocks and therefore has no single charge-logical prefix; its caller
    # passes the complete packed carrier extent explicitly.  Never infer the
    # latter from ``n_rmu`` merely because it is the array width -- that was
    # the historical opt-out-by-omission path for scalar padding.
    n_log = (int(getattr(meta, 'mu_solve_extent', meta.n_rmu))
             if n_rmu_logical is None else int(n_rmu_logical))

    q_chunk = routed_qc if (dyson == "distributed" and stack_n > 1) else None

    solve_fn = _get_w_solve_fn(
        mesh_xy, nq, n_rmu, n_log, mode=dyson,
        distrib_la_batched_route=distrib_la_batched_route, room=room, q_chunk=q_chunk)
    return solve_fn, device_put_process_local_cached(
        np.asarray(pref_scalar, dtype=np.complex128), NamedSharding(mesh_xy, P()))


def _require_w_operand_geometry(V_q, chi0_q, meta, mesh_xy, *,
                                n_rmu_logical=None, axis=None):
    """Authenticate the public Dyson carrier without owning its q set; see docs/theory/bispinor-gw.md#dyson.

    ``axis`` (a ``runtime.padding.PaddedAxis``) is the carrier of a caller with
    no ISDF ``meta``; its logical prefix is the solve extent."""
    v_shape = tuple(int(n) for n in V_q.shape)
    chi_shape = tuple(int(n) for n in chi0_q.shape)
    if v_shape != chi_shape:
        raise ValueError(
            "solve_w requires V_q and chi0_q to have the same padded "
            f"(q,mu,nu) extent; got V_q.shape={v_shape} and "
            f"chi0_q.shape={chi_shape}.")
    if len(v_shape) != 3 or v_shape[0] < 1 or v_shape[1] != v_shape[2]:
        raise ValueError(
            "solve_w requires equal rank-3 square (q,mu,nu) operands; "
            f"got V_q.shape=chi0_q.shape={v_shape}.")
    if axis is None and meta is None:
        raise ValueError("solve_w: meta=None needs axis= (the carrier PaddedAxis)")
    if axis is not None:
        if meta is not None or n_rmu_logical is not None:
            raise ValueError("solve_w: axis= replaces meta's carrier and n_rmu_logical; "
                             "pass meta=None and no n_rmu_logical with it")
        n_logical, mu_axis = int(axis.logical), axis
    else:
        n_logical = (int(getattr(meta, 'mu_solve_extent', meta.n_rmu))
                     if n_rmu_logical is None else int(n_rmu_logical))
        basis = getattr(meta, "mu_basis", None)
        mu_axis = (basis.solve_axis if basis is not None and n_rmu_logical is None
                   else padded_mu_axis(n_logical, mesh_xy))
    authenticate_padded_axis(
        mu_axis.logical, v_shape[1], mu_axis,
        name="Dyson row-centroid carrier")
    authenticate_padded_axis(
        mu_axis.logical, v_shape[2], mu_axis,
        name="Dyson column-centroid carrier")
    return n_logical


def solve_w(V_q, chi0_q, meta, mesh_xy, *, dyson_solver=None,
            n_rmu_logical=None,
            distrib_la_batched_route: str = "batch_reshard",
            pref=None, axis=None,
            v_slice_fn=None,
            on_q_solved=None,
            pass_v_to_callback: bool = False,
            out_host=None,
            release_v: bool = False,
            release_chi: bool = False, write_output: bool = True,
            host_staged_tier: int | None = None,
            async_writer=None,
            progress_title: str | None = None):
    """W(q) = (I − pref·V χ₀)⁻¹ V via a Dyson solve; see docs/theory/bispinor-gw.md#dyson.

    ISDF callers pass ``meta`` (the prefactor 2/(√N_k·n_spin·n_spinor) and the
    centroid carrier).  A caller with no ISDF ``meta`` (the plane-wave response
    sphere, ``gw.plane_wave_screening``) passes ``meta=None``, ``pref`` and
    ``axis`` (the carrier ``PaddedAxis``) instead.

    ``V_q`` and ``chi0_q`` may be :class:`common.collectives.HostSpill` /
    :class:`common.collectives.QHostSpill`, or ``V_q=None`` with a per-``q``
    ``v_slice_fn(q)`` provider, in which case the solve runs strictly 1-q at a
    time (Tier 2) with optional per-q ``on_q_solved(q, W_c)`` callback.  Mixed
    ``(V_host, device chi0)`` callers are promoted to Tier 2 automatically and
    restored to device when ``out_host is None``."""
    from common import collectives

    if (V_q is None) == (v_slice_fn is None):
        raise ValueError("solve_w requires exactly one of V_q or v_slice_fn")
    n_logical = _require_w_operand_geometry(
        chi0_q if V_q is None else V_q, chi0_q, meta, mesh_xy,
        n_rmu_logical=n_rmu_logical, axis=axis)
    if meta is None and pref is None:
        raise ValueError("solve_w: meta=None needs pref= (χ₀'s prefactor)")
    v_spilled = (V_q is not None) and collectives.is_host_spill(V_q)
    chi_spilled = collectives.is_host_spill(chi0_q)
    auto_promoted = False
    if (v_spilled or v_slice_fn is not None or on_q_solved is not None) and not chi_spilled:
        chi0_q = collectives.ensure_q_host_spill(chi0_q, consume=True)
        chi_spilled = True
        release_chi = True
        auto_promoted = True
    tier = 2 if (chi_spilled or (host_staged_tier is not None and int(host_staged_tier) > 0)) else 0
    nq_arg = int(chi0_q.shape[0])
    solve_fn, pref = _resolve_w_solve_fn(
        meta, mesh_xy, n_rmu=chi0_q.shape[1],
        n_rmu_logical=n_logical, dyson_solver=dyson_solver,
        distrib_la_batched_route=distrib_la_batched_route,
        pref=pref, nq=None if meta is not None else nq_arg,
        stack=nq_arg, host_staged_tier=tier,
        keep_v_live=bool(pass_v_to_callback))
    with jax_profile.annotation("W_solve"):
        if not chi_spilled:
            if progress_title is not None and not hasattr(solve_fn, "lower"):
                return solve_fn(V_q, chi0_q, pref, progress_title=progress_title)
            return solve_fn(V_q, chi0_q, pref)
        # Local solve_fn is a @jax.jit (has .lower); distributed solve_fn is _solve_dist.
        if hasattr(solve_fn, "lower"):
            solve_1q = _get_w_solve_fn(
                mesh_xy, 1, int(chi0_q.shape[1]), int(n_logical), mode="local")
            res = _run_1q_host_staged_dyson(
                V_q, chi0_q, pref,
                solve_1q_fn=solve_1q,
                mesh_xy=mesh_xy, n_ext=int(chi0_q.shape[1]),
                v_slice_fn=v_slice_fn,
                on_q_solved=on_q_solved,
                pass_v_to_callback=bool(pass_v_to_callback),
                out_host=out_host,
                release_v_on_consume=release_v,
                release_chi_on_consume=release_chi,
                write_output=write_output,
                async_writer=async_writer, progress_title=progress_title,
                donate_v=False, sync_last_when_no_output=False)
        else:
            res = solve_fn(
                V_q, chi0_q, pref,
                v_slice_fn=v_slice_fn,
                on_q_solved=on_q_solved,
                pass_v_to_callback=bool(pass_v_to_callback),
                out_host=out_host,
                release_v=release_v,
                release_chi=release_chi, write_output=write_output,
                async_writer=async_writer, progress_title=progress_title)
    if auto_promoted and write_output and out_host is None and res is not None:
        return collectives.restore_any_host_spill(res, consume=True)
    return res


def precompile_solve_w(V_q, chi0_q, meta, mesh_xy, *, dyson_solver=None,
                       n_rmu_logical=None,
                       distrib_la_batched_route: str = "batch_reshard",
                       pref=None, axis=None,
                       v_slice_fn=None, on_q_solved=None,
                       pass_v_to_callback: bool = False,
                       host_staged_tier: int | None = None):
    """AOT lower+compile of the W-solve jit (``solve_w``'s arguments); see docs/theory/bispinor-gw.md#dyson."""
    ensure_jax_compile_cache()
    n_logical = _require_w_operand_geometry(
        chi0_q if V_q is None else V_q, chi0_q, meta, mesh_xy,
        n_rmu_logical=n_rmu_logical, axis=axis)
    if meta is None and pref is None:
        raise ValueError("precompile_solve_w: meta=None needs pref= (χ₀'s prefactor)")
    from common import collectives
    v_spilled = (V_q is not None) and collectives.is_host_spill(V_q)
    chi_spilled = collectives.is_host_spill(chi0_q)
    will_stage = bool(v_spilled or chi_spilled or v_slice_fn is not None or on_q_solved is not None)
    tier = 2 if (will_stage or (host_staged_tier is not None and int(host_staged_tier) > 0)) else 0
    nq_arg = int(chi0_q.shape[0])
    solve_fn, pref = _resolve_w_solve_fn(
        meta, mesh_xy, n_rmu=chi0_q.shape[1],
        n_rmu_logical=n_logical, dyson_solver=dyson_solver,
        distrib_la_batched_route=distrib_la_batched_route,
        pref=pref, nq=None if meta is not None else nq_arg,
        stack=nq_arg, host_staged_tier=tier,
        keep_v_live=bool(pass_v_to_callback))
    # Host-staged solves run 1-q via Python loops over spills, and the DISTRIBUTED
    # plan is a plain function around chunked jits + one FFI call, not a single jit.
    if will_stage or not hasattr(solve_fn, "lower"):
        return
    solve_fn.lower(V_q, chi0_q, pref).compile()
