"""Symmetric-root Dyson primitives, unified W solve (local/distributed), and host-staged 1-q Dyson."""
from ffi import _services
_services.ensure_on_path()
import lxkit
from distrib_la import mesh_key as _mesh_key, solve_local_hpd_or_lu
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
# ``solve_local_hpd_or_lu`` is owned by ``distrib_la`` and re-exported above for compat.


def dyson_sym_wc(h, chi_raw, *, n: int, pref, mm, solve, eye=None):
    """Symmetric-root Dyson correlation ``W_c = H (I - X)^-1 X H``, ``X = pref * H chi H``.

    Preserves Hermiticity and low-eigenvalue accuracy on ill-conditioned PSD V
    (``cond(V) >= 1e8``, 2D slab / q=0 near-zero modes).

    Under time reversal ``-X`` is a sum over transitions of positive matrices times ``2D / (D^2 - z^2)``, all with
    the sign of ``Im z^2`` in their imaginary part. So 0 lies outside the numerical range of ``I - X`` and of all its
    Schur complements, and ``solve`` needs no pivots (``distrib_la.complement_solve``).
    """
    x = pref * mm(mm(h, chi_raw), h)
    ident = jnp.broadcast_to(jnp.eye(n, dtype=h.dtype) if eye is None else eye, x.shape)
    return mm(mm(h, solve(ident - x, x)), h)


def dyson_sym_pair(h, chi_raw, dchi_raw, *, n: int, pref, mm, solve, eye=None, v=None):
    """``(W_c, dW_c/ds = W (pref dchi) W)`` with ``W = W_c + V`` (``V = H H``).

    Passing precomputed ``v = H @ H`` skips recomputing ``mm(h, h)`` on every
    frequency sample without altering the default signature or HBM footprint.
    """
    wc = dyson_sym_wc(h, chi_raw, n=n, pref=pref, mm=mm, solve=solve, eye=eye)
    w = wc + (mm(h, h) if v is None else v)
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
    room_bytes: int | None = None,
    stage_plan=None,
) -> bool:
    """Shared distributed LU chunk-room negotiation for GN-PPM and Tangential 1-q Dyson."""
    if not getattr(p, "supports_chunk_room", False):
        return False
    from distrib_la import ROUTE_BATCH_RESHARD, lu_workspace_query, mesh_platform
    from lxkit import memory as _mem
    route_for = getattr(p, "route_for", None)
    if route_for is not None and route_for((eff_qc, n_ext, n_ext), np.complex128) == ROUTE_BATCH_RESHARD:
        return False
    _has_donated_lu = bool(getattr(p, "supports_donated_lu", False))
    rm_scratch = 0 if _has_donated_lu else (2 * tile_bytes)
    run_state = _mem.run()
    if run_state:
        from common.stage_plan import resolve_room
        live_free, _ = resolve_room("w_dyson.lu_chunk", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes)
        ctx_b = int(dyson_contexts(mesh_platform(mesh_xy)).fixed)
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

    from common import collectives as _coll
    from runtime.aot_memory import agreed_chunk as _agreed_chunk
    try:
        avail_room = int(_agreed_chunk(int(avail_room)))
        hi_cap = _mem.bucket(avail_room, step=64 << 20, zero_below=True)
        p.chunk_room(n_ext, n_ext, hi_cap)
        q_hi = int(lu_workspace_query(
            mesh_xy, n_ext, n_ext, np.complex128, hi_cap, p.budget_bytes))
        q_hi = int(np.max(_coll.all_gather_processes(np.asarray(q_hi, dtype=np.int64))))
        if q_hi > avail_room and hi_cap > 0:
            p.chunk_room(n_ext, n_ext, 0)
            base = int(lu_workspace_query(
                mesh_xy, n_ext, n_ext, np.complex128, 0, p.budget_bytes))
            base = int(np.max(_coll.all_gather_processes(np.asarray(base, dtype=np.int64))))
            cap = _mem.bucket(max(0, avail_room - base), step=64 << 20, zero_below=True)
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
    """Choose room-sized ``B_q = k * P`` for ``ROUTE_BATCH_RESHARD`` staged sweeps."""
    from common.q_sweep import choose_q_batch_width

    return choose_q_batch_width(
        n_q, n_ext, int(ranks), avail_room,
        matrices_per_q=matrices_per_q, max_mult=max_mult,
        room_fraction=room_fraction,
    )


def _pad_zero_q_program(mesh_xy: Mesh, pad_rows: int):
    """Cached zero-comm axis-0 zero padding on ``P(None, 'x', 'y')``."""
    from common.q_sweep import _pad_face_q_program
    return _pad_face_q_program(mesh_xy, int(pad_rows), "zero")


@lru_cache(maxsize=32)
def _fused_batch_sym_dyson_program(
    mesh_xy: Mesh,
    n_ext: int,
    has_dchi: bool,
    output_layout: str = "face",
    donate_h: bool = False,
    donate_chi: bool = True,
    donate_dchi: bool = True,
):
    """Fused face->batch reshard + 100% rank-local symmetric Dyson (+ optional batch->face).

    Replaces 7 distributed SUMMA ``panel_matmul`` calls + resharded LU solve with
    ONE fused ``all_to_all`` over ``('x', 'y')``, rank-local ``dyson_sym_wc`` /
    ``dyson_sym_pair`` (using ``jnp.matmul`` + :func:`solve_local_hpd_or_lu`), and
    ONE fused return ``all_to_all`` (or zero return collective when
    ``output_layout == 'batch'``).
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    p_size = px * py
    face_spec = P(None, "x", "y")
    batch_spec = P(("x", "y"), None, None)
    on_face = str(output_layout) == "face"
    out_spec = face_spec if on_face else batch_spec
    out_sh = NamedSharding(mesh_xy, out_spec)
    if has_dchi:
        in_specs = (face_spec, face_spec, face_spec, P())
        out_specs = (out_spec, out_spec)
        out_shardings = (out_sh, out_sh)
        donate = tuple(i for i, flg in ((1, donate_chi), (2, donate_dchi)) if flg) if on_face else ()
    else:
        in_specs = (face_spec, face_spec, P())
        out_specs = out_spec
        out_shardings = out_sh
        donate = ((1,) if donate_chi else ((0,) if donate_h else ())) if on_face else ()

    def _to_batch(arrs):
        if p_size == 1:
            return arrs
        b_pad, m_loc, n_loc = arrs[0].shape
        if int(b_pad) < p_size or int(b_pad) % p_size != 0:
            raise ValueError(
                f"_fused_batch_sym_dyson_program._to_batch: padded batch b_pad={b_pad} "
                f"must be a positive multiple of mesh size P={p_size}"
            )
        k_loc = b_pad // p_size
        n_in = len(arrs)
        cat = lxkit.all_to_all(
            jnp.concatenate(arrs, axis=2),
            ("x", "y"), split_axis=0, concat_axis=0, tiled=True,
        ).reshape(px, py, k_loc, m_loc, n_in, n_loc)
        return tuple(
            jnp.transpose(cat[:, :, :, :, idx, :], (2, 0, 3, 1, 4)).reshape(k_loc, px * m_loc, py * n_loc)
            for idx in range(n_in)
        )

    def _to_face(arrs):
        if p_size == 1:
            return arrs
        k_loc, m_full, n_full = arrs[0].shape
        if int(k_loc) < 1 or int(m_full) % px != 0 or int(n_full) % py != 0:
            raise ValueError(
                f"_fused_batch_sym_dyson_program._to_face: local shape {(k_loc, m_full, n_full)} "
                f"is incompatible with {px}x{py} mesh"
            )
        m_loc, n_loc = m_full // px, n_full // py
        packed = [
            jnp.transpose(
                a.reshape(k_loc, px, m_loc, py, n_loc),
                (1, 3, 0, 2, 4),
            ).reshape(p_size * k_loc, m_loc, n_loc)
            for a in arrs
        ]
        cat = lxkit.all_to_all(
            jnp.concatenate(packed, axis=2),
            ("x", "y"), split_axis=0, concat_axis=0, tiled=True,
        )
        return tuple(cat[:, :, idx * n_loc : (idx + 1) * n_loc] for idx in range(len(arrs)))

    def _body(*args):
        pref_s = args[-1]
        mats = _to_batch(args[:-1])
        k_loc = int(mats[0].shape[0])
        if k_loc > 1 and n_ext >= 256:
            # Scan chunked (1 or 2) (n_ext, n_ext) matrices in place with
            # Hermiticity & Cholesky fallback hoisted OUTSIDE the scan loop:
            # keeps temp <= _to_batch floor (640 MiB on gpu_5) while avoiding
            # per-iteration lax.cond GPU->CPU pipeline flushes and batching
            # cublasZgemmStridedBatched / potrf / trsm across chunk=2.
            import math as _math
            from distrib_la import solve_local, tri_solve_local

            pref_1q = jnp.reshape(pref_s, ()) if pref_s.size == 1 else pref_s
            wc_dtype = jnp.result_type(mats[0].dtype, mats[1].dtype, pref_1q.dtype)
            wc_init = mats[1] if mats[1].dtype == wc_dtype else mats[1].astype(wc_dtype)
            real_dt = wc_init.real.dtype
            is_cpx = bool(jnp.iscomplexobj(wc_init))
            diag_idx = jnp.arange(n_ext, dtype=jnp.int32)
            one = jnp.asarray(1.0, dtype=wc_dtype)
            tol_rel = 16.0 * _math.sqrt(float(max(1, n_ext))) * float(jnp.finfo(real_dt).eps)
            eff_min_diag = max(1e-5, 1e2 * _math.sqrt(tol_rel))
            chunk = 2 if (k_loc >= 4 and k_loc % 2 == 0) else 1
            starts = jnp.arange(0, k_loc, chunk, dtype=jnp.int32)

            def _is_herm_batch(arr):
                sc = jnp.max(jnp.abs(arr), axis=(-2, -1))
                err = jnp.max(
                    jnp.abs(arr - jnp.conj(jnp.swapaxes(arr, -1, -2))),
                    axis=(-2, -1),
                )
                return jnp.all(jnp.isfinite(sc) & (err <= tol_rel * jnp.maximum(sc, 1.0)))

            both_herm = _is_herm_batch(mats[0]) & _is_herm_batch(wc_init)
            if jnp.iscomplexobj(pref_1q):
                both_herm = both_herm & (jnp.abs(jnp.imag(pref_1q)) <= tol_rel * jnp.maximum(jnp.abs(pref_1q), 1.0))

            def _slice_chunk(arr, idx):
                return jax.lax.dynamic_slice_in_dim(arr, idx, chunk, axis=0)

            def _form_ai_xi(hi, ci):
                xi = pref_1q * jnp.matmul(jnp.matmul(hi, ci), hi)
                ai = (-xi).at[:, diag_idx, diag_idx].set(
                    one - jnp.diagonal(xi, axis1=-2, axis2=-1), unique_indices=True,
                )
                return ai, xi

            def _hpd_scan(_):
                def _step_hpd(carry, idx):
                    wc_buf, ok_all = carry
                    hi = _slice_chunk(mats[0], idx)
                    ci = _slice_chunk(wc_buf, idx)
                    ai, xi = _form_ai_xi(hi, ci)
                    a_scale = jnp.max(jnp.abs(ai), axis=(-2, -1))
                    herm_err = jnp.max(
                        jnp.abs(ai - jnp.conj(jnp.swapaxes(ai, -1, -2))), axis=(-2, -1),
                    )
                    chol = jax.lax.linalg.cholesky(ai, symmetrize_input=True)
                    diag_l = jnp.real(jnp.diagonal(chol, axis1=-2, axis2=-1))
                    min_d = jnp.asarray(eff_min_diag, dtype=real_dt) * jnp.sqrt(a_scale)[..., None]
                    ok_i = (
                        jnp.all(jnp.isfinite(a_scale) & (a_scale > 0.0) & (herm_err <= tol_rel * a_scale))
                        & jnp.all(jnp.isfinite(chol))
                        & jnp.all(diag_l > min_d)
                    )
                    y = tri_solve_local(chol, xi, transpose=False, conjugate=False)
                    sol = tri_solve_local(chol, y, transpose=True, conjugate=is_cpx)
                    wc_i = jnp.matmul(jnp.matmul(hi, sol), hi)
                    return (
                        jax.lax.dynamic_update_slice_in_dim(wc_buf, wc_i, idx, axis=0),
                        ok_all & ok_i,
                    ), None

                (wc_out, ok_all), _ = jax.lax.scan(
                    _step_hpd, (wc_init, jnp.bool_(True)), starts, unroll=1,
                )
                return jax.lax.cond(ok_all, lambda _: wc_out, _lu_scan, operand=None)

            def _lu_scan(_):
                def _step_lu(wc_buf, idx):
                    hi = _slice_chunk(mats[0], idx)
                    ci = _slice_chunk(wc_buf, idx)
                    ai, xi = _form_ai_xi(hi, ci)
                    sol = solve_local(ai, xi)
                    wc_i = jnp.matmul(jnp.matmul(hi, sol), hi)
                    return jax.lax.dynamic_update_slice_in_dim(wc_buf, wc_i, idx, axis=0), None

                wc_out, _ = jax.lax.scan(_step_lu, wc_init, starts, unroll=1)
                return wc_out

            wc_loc = jax.lax.cond(both_herm, _hpd_scan, _lu_scan, operand=None)
            if has_dchi:
                dwc_dtype = jnp.result_type(wc_dtype, mats[2].dtype)
                dwc_init = mats[2] if mats[2].dtype == dwc_dtype else mats[2].astype(dwc_dtype)

                def _step_dwc(dwc_buf, idx):
                    hi = _slice_chunk(mats[0], idx)
                    wci = _slice_chunk(wc_loc, idx)
                    di = _slice_chunk(dwc_buf, idx)
                    wi = wci + jnp.matmul(hi, hi)
                    dwc_i = jnp.matmul(jnp.matmul(wi, pref_1q * di), wi)
                    return jax.lax.dynamic_update_slice_in_dim(dwc_buf, dwc_i, idx, axis=0), None

                dwc_loc, _ = jax.lax.scan(_step_dwc, dwc_init, starts, unroll=1)
                return _to_face((wc_loc, dwc_loc)) if on_face else (wc_loc, dwc_loc)

            return _to_face((wc_loc,))[0] if on_face else wc_loc

        eye = jnp.eye(n_ext, dtype=mats[0].dtype)
        if has_dchi:
            wc_loc, dwc_loc = dyson_sym_pair(
                mats[0], mats[1], mats[2],
                n=n_ext, pref=pref_s, mm=jnp.matmul, solve=solve_local_hpd_or_lu, eye=eye,
            )
            return _to_face((wc_loc, dwc_loc)) if on_face else (wc_loc, dwc_loc)
        wc_loc = dyson_sym_wc(
            mats[0], mats[1],
            n=n_ext, pref=pref_s, mm=jnp.matmul, solve=solve_local_hpd_or_lu, eye=eye,
        )
        return _to_face((wc_loc,))[0] if on_face else wc_loc

    return jax.jit(
        jax.shard_map(_body, mesh=mesh_xy, in_specs=in_specs, out_specs=out_specs, check_vma=False),
        donate_argnums=donate,
        out_shardings=out_shardings,
    )


_SYM_DYSON_PANEL_K_TARGET = 512
_SYM_DYSON_PANEL_CAP_MAX = 256 << 20


def _sym_dyson_panel_cap_bytes(
    mesh_xy: Mesh, n_ext: int, batch_width: int = 1, *, room=None,
) -> int:
    """SUMMA panel budget via :func:`distrib_la.summa_panel_bytes` (capped at 256 MiB)."""
    from distrib_la import summa_panel_bytes

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    bw = max(1, int(batch_width))
    n = int(n_ext)
    shape = (bw, n, n)
    return summa_panel_bytes(
        16, bw, shape, shape, n, n, px, py, room=room, ceil=_SYM_DYSON_PANEL_CAP_MAX,
    )


@lru_cache(maxsize=32)
def _sym_dyson_prep_1q_program(
    mesh_xy: Mesh, n_ext: int, donate_chi: bool = True, batch_width: int = 1,
):
    """Build ``(I - X, X)`` with ``X = pref * (H @ chi @ H)`` on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, face_diagonal_mask, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    panel_cap = _sym_dyson_panel_cap_bytes(mesh_xy, n_ext, batch_width)
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.shard_map, mesh=mesh_xy, in_specs=P(None, "x", "y"),
             out_specs=P(None, "x", "y"), check_vma=False)
    def _eye_minus(prod):
        eye_tile = face_diagonal_mask(n_ext // px, n_ext // py).astype(prod.dtype)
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

    panel_cap = _sym_dyson_panel_cap_bytes(mesh_xy, n_ext, batch_width)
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

    panel_cap = _sym_dyson_panel_cap_bytes(mesh_xy, n_ext, batch_width)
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
def _sym_dyson_add_v_1q_program(mesh_xy: Mesh, donate_v: bool = False):
    """Compute ``W = W_c + V`` elementwise on ``P(None, 'x', 'y')`` (skips ``H @ H``)."""
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.jit, donate_argnums=(1,) if donate_v else (), out_shardings=nat)
    def _add_v(wc_1q, v_1q):
        return wc_1q + v_1q

    return _add_v


@lru_cache(maxsize=32)
def _sym_dyson_slope_1q_program(
    mesh_xy: Mesh, n_ext: int, donate_w: bool = True, donate_dchi: bool = True,
    batch_width: int = 1,
):
    """Compute ``dW_c/ds = W @ (pref * dchi) @ W`` on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    panel_cap = _sym_dyson_panel_cap_bytes(mesh_xy, n_ext, batch_width)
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
    v_1q=None,
    donate_v: bool = False,
):
    """1-q symmetric slope ``dW_c/ds = (W_c + V) (pref dchi) (W_c + V)`` at ``<= 3M``.

    When precomputed ``v_1q = H @ H`` is supplied, adds ``W_c + v_1q`` elementwise
    and skips the ``panel_matmul(h_1q, h_1q)`` GEMM completely.
    """
    from common import collectives

    n_ext = int(n)
    rep0 = NamedSharding(mesh_xy, P())
    pref_d = device_put_process_local_cached(np.complex128(pref), rep0)
    if v_1q is not None:
        w_1q = _sym_dyson_add_v_1q_program(mesh_xy, donate_v=bool(donate_v))(wc_1q, v_1q)
        if donate_v and w_1q is not v_1q:
            collectives.release_host_spill(v_1q)
        if consume_h and h_1q is not None and w_1q is not h_1q:
            collectives.release_host_spill(h_1q)
    else:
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
    v_1q=None,
    v_1q_fn=None,
    backend: str = "auto",
    batched_route: str = "auto",
    room: int | None = None,
    lu_plan=None,
    donate_chi: bool = True,
    donate_dchi: bool = True,
    donate_v: bool | None = None,
    consume_h: bool = False,
    post_chunk_room: bool = True,
    room_bytes: int | None = None,
    stage_plan=None,
):
    """Donated 1-q symmetric Dyson ``W_c`` (and optional ``dW_c/ds``) sharing cuSOLVERMp LU.

    Peak HBM during LU is ``3M + lu_ws`` on CUDA (``H`` + donated ``(A, B)``;
    ``dchi_1q_fn`` and optional ``v_1q_fn`` defer loading ``dchi`` / ``V = H @ H``
    until after ``W_c`` finishes, preserving ``<= 3M`` HBM while skipping the
    ``H @ H`` GEMM), with safe fallback on ROCm/CPU/native/``batch_reshard`` via
    ``distrib_la.Plan.batched(..., donate=True)``.
    """
    from common import collectives
    from distrib_la import Plan as _DlaPlan, ROUTE_BATCH_RESHARD, plan as linalg_plan

    from lxkit import memory as _lx_mem

    n_ext = int(n)
    eff_room_b = int(stage_plan.entry_room_bytes) if stage_plan is not None else (
        int(room_bytes) if room_bytes is not None else (None if room is None else int(room))
    )
    room_key = None if eff_room_b is None else _lx_mem.bucket(eff_room_b, step=256 << 20)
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
            p, mesh_xy, n_ext, tile_bytes, eff_qc=1, keep_v=True,
            room_key=room_key, room_bytes=eff_room_b,
        )
        if post_chunk_room else False
    )
    rep0 = NamedSharding(mesh_xy, P())
    pref_d = device_put_process_local_cached(np.complex128(pref), rep0)
    need_slope = (dchi_1q is not None) or (dchi_1q_fn is not None)
    has_v = (v_1q is not None) or (v_1q_fn is not None)
    _batched_route_override = (
        ROUTE_BATCH_RESHARD if (isinstance(p, _DlaPlan) and p.is_native) else None
    )

    A_c = B_c = Y_c = wc_1q = w_1q = v_cur = dchi_cur = dwc_1q = None
    owns_v = (v_1q_fn is not None) if donate_v is None else bool(donate_v)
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
        if consume_h and (not need_slope or has_v) and wc_1q is not h_1q:
            collectives.release_host_spill(h_1q)
        if not need_slope:
            out = wc_1q
            if posted and isinstance(out, jax.Array) and not out.is_deleted():
                jax.block_until_ready(out)
            return out

        if has_v:
            v_cur = v_1q_fn() if v_1q_fn is not None else v_1q
            w_1q = _sym_dyson_add_v_1q_program(mesh_xy, donate_v=owns_v)(wc_1q, v_cur)
            if owns_v and w_1q is not v_cur:
                collectives.release_host_spill(v_cur)
            v_cur = None
        else:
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
        if v_cur is not None and owns_v:
            collectives.release_host_spill(v_cur)
        if dchi_cur is not None and (dchi_1q_fn is not None or donate_dchi):
            collectives.release_host_spill(dchi_cur)
        raise
    finally:
        if posted:
            p.chunk_room(n_ext, n_ext, None)


def dyson_sym_sweep_1q(
    h_source,
    chi_1q_fn=None,
    *,
    q_indices,
    n: int,
    pref: float,
    mesh_xy: Mesh,
    dchi_1q_fn=None,
    chi_span_fn=None,
    output_layout: str = "face",
    backend: str = "auto",
    batched_route: str = "auto",
    room: int | None = None,
    wfns=None,
    on_q_solved=None,
    donate_chi: bool = True,
    donate_dchi: bool = True,
    vacate_threshold: float = 0.85,
    _force_vacate: bool | None = None,
    room_bytes: int | None = None,
    stage_plan=None,
):
    """Run a staged donated symmetric Dyson sweep over ``q_indices`` with optional ``F``-vacation.

    Whenever a room-sized ``B_q = k * P >= P`` batch fits in device room,
    reshards ``(H, chi[, dchi])`` in ONE fused ``all_to_all``, runs all 7
    matmuls + LU solve 100% rank-locally inside ONE ``shard_map`` (zero SUMMA
    collectives), and returns either ``face`` or ``batch`` layout.  Otherwise
    falls back cleanly to 1-q ``dyson_sym_1q_donated`` with single-negotiation
    cuSOLVERMp chunk room.  Accepts either per-q ``chi_1q_fn`` / ``dchi_1q_fn``
    or span-batched ``chi_span_fn(pos0, pos1) -> (chi_chunk, dchi_chunk)``.
    """
    from common import collectives
    from common.gpu_utils import device_budget_bytes
    from common.q_sweep import (
        choose_q_batch_width,
        concat_face_q,
        pad_face_q,
        slice_face_q,
        staged_q_sweep,
    )
    from distrib_la import (
        Plan as _DlaPlan, ROUTE_BATCH_RESHARD, batch_layout as _to_batch_layout,
        mesh_platform, plan as linalg_plan,
    )
    from .screening import psi_face_bytes_per_rank
    from .v_source import VSource
    from lxkit import memory as _lx_mem

    if chi_1q_fn is None and chi_span_fn is None:
        raise ValueError("dyson_sym_sweep_1q requires chi_1q_fn or chi_span_fn")
    if output_layout not in ("face", "batch"):
        raise ValueError(
            f"dyson_sym_sweep_1q: output_layout {output_layout!r}; expected 'face' or 'batch'"
        )

    n_ext = int(n)
    q_list = [int(q) for q in q_indices]
    n_q_list = len(q_list)
    v_h = VSource.of(h_source)
    eff_room_b = int(stage_plan.entry_room_bytes) if stage_plan is not None else (
        int(room_bytes) if room_bytes is not None else (None if room is None else int(room))
    )
    room_key = None if eff_room_b is None else _lx_mem.bucket(eff_room_b, step=256 << 20)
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
            float(eff_room_b) if eff_room_b is not None
            else max(0.0, float(device_budget_bytes()) - float(f_bytes))
        )
    except Exception:
        avail_room = 0.0

    _underfilled_batch = ranks >= 64 and n_q_list < max(1, ranks // 4)
    b_q = choose_q_batch_width(
        n_q_list, n_ext, mesh_xy, avail_room,
        matrices_per_q=6.0, max_mult=16,
        allow_batch_reshard=bool(
            isinstance(p, _DlaPlan) and eff_route != "distributed" and not _underfilled_batch
        ),
    )
    lu_ws_est = (
        int(p.external_lu_workspace(n_ext, np.complex128))
        if (b_q == 1 and getattr(p, "supports_chunk_room", False) and hasattr(p, "external_lu_workspace")) else 0
    )
    ctx_b = int(dyson_contexts(str(mesh_platform(mesh_xy))).fixed)
    ctx_eff = (
        float(ctx_b)
        if (b_q == 1 and getattr(p, "uses_provider_context", False))
        else 0.0
    )
    if b_q > 1:
        est_peak_with_f = (
            float(f_bytes) + float(6 * b_q + 2 * ranks) * float(tile_bytes) + ctx_eff
        )
    else:
        est_peak_with_f = float(f_bytes) + 3.0 * float(tile_bytes) + float(lu_ws_est) + ctx_eff

    use_direct_batch_out = bool(
        output_layout == "batch" and on_q_solved is None and b_q > 1
        and (n_q_list == b_q or (b_q > ranks and n_q_list == ranks))
    )
    rep0 = NamedSharding(mesh_xy, P())
    pref_d = device_put_process_local_cached(np.complex128(pref), rep0) if b_q > 1 else None
    wc_parts: list = []
    dwc_parts: list = []
    state = {"last_out": None, "has_slope": dchi_1q_fn is not None}
    posted = False

    def _gather_1q(fn, q_chunk, pos0: int, donate: bool):
        parts: list = []
        try:
            for i_c, q_i in enumerate(q_chunk):
                parts.append(fn(pos0 + i_c, q_i))
            return concat_face_q(parts, mesh_xy, release_parts=bool(donate))
        except BaseException:
            if donate:
                for el in parts:
                    collectives.release_host_spill(el)
            raise

    def _pad_owned(arr, target_b: int, owns: bool):
        if arr is None or int(arr.shape[0]) >= target_b:
            return arr, owns
        padded = pad_face_q(arr, target_b, mesh_xy, mode="zero")
        if owns and padded is not arr:
            collectives.release_host_spill(arr)
        return padded, True

    def _step(chunk_in, q_chunk, pos_chunk, _reload):
        h_work = chunk_in[0]
        pos0, pos1 = pos_chunk[0], pos_chunk[-1] + 1
        target_b = int(h_work.shape[0])
        if b_q > 1:
            chi_work = dchi_work = None
            owns_chi = bool(donate_chi)
            owns_dchi = bool(donate_dchi)
            try:
                if chi_span_fn is not None:
                    raw = chi_span_fn(pos0, pos1)
                    chi_work, dchi_work = raw if (isinstance(raw, tuple) and len(raw) == 2) else (raw, None)
                    if dchi_work is None and dchi_1q_fn is not None:
                        dchi_work = _gather_1q(dchi_1q_fn, q_chunk, pos0, donate_dchi)
                        owns_dchi = True
                else:
                    chi_work = _gather_1q(chi_1q_fn, q_chunk, pos0, donate_chi)
                    owns_chi = True
                    if dchi_1q_fn is not None:
                        dchi_work = _gather_1q(dchi_1q_fn, q_chunk, pos0, donate_dchi)
                        owns_dchi = True
                chi_work, owns_chi = _pad_owned(chi_work, target_b, owns_chi)
                dchi_work, owns_dchi = _pad_owned(dchi_work, target_b, owns_dchi)
                has_slope = dchi_work is not None
                if has_slope:
                    state["has_slope"] = True
                prog = _fused_batch_sym_dyson_program(
                    mesh_xy, n_ext, has_dchi=has_slope,
                    output_layout=("batch" if use_direct_batch_out else "face"),
                    donate_h=(not v_h.is_resident or h_work is not v_h.source),
                    donate_chi=owns_chi, donate_dchi=bool(owns_dchi and dchi_work is not chi_work),
                )
                res = prog(h_work, chi_work, dchi_work, pref_d) if has_slope else prog(h_work, chi_work, pref_d)
                out_ids = {id(x) for x in jax.tree.leaves(res)}
                if owns_chi and chi_work is not None and id(chi_work) not in out_ids:
                    collectives.release_host_spill(chi_work)
                if owns_dchi and dchi_work is not None and id(dchi_work) not in out_ids:
                    collectives.release_host_spill(dchi_work)
                return res
            except BaseException:
                if owns_chi:
                    collectives.release_host_spill(chi_work)
                if owns_dchi:
                    collectives.release_host_spill(dchi_work)
                raise

        q0 = q_chunk[0]
        owns_h = (not v_h.is_resident) or (h_work is not v_h.source)
        chi_1q = dchi_1q_val = None
        try:
            if chi_span_fn is not None:
                raw = chi_span_fn(pos0, pos0 + 1)
                chi_1q, dchi_1q_val = raw if (isinstance(raw, tuple) and len(raw) == 2) else (raw, None)
                if dchi_1q_val is not None:
                    state["has_slope"] = True
            else:
                chi_1q = chi_1q_fn(pos0, q0)
            dchi_loader = (
                None if (dchi_1q_val is not None or dchi_1q_fn is None)
                else (lambda _p=pos0, _q=q0: dchi_1q_fn(_p, _q))
            )
            return dyson_sym_1q_donated(
                h_work, chi_1q, n=n_ext, pref=pref, mesh_xy=mesh_xy,
                dchi_1q=dchi_1q_val, dchi_1q_fn=dchi_loader, lu_plan=p,
                donate_chi=donate_chi, donate_dchi=donate_dchi,
                consume_h=owns_h, post_chunk_room=False,
            )
        except BaseException:
            if donate_chi:
                collectives.release_host_spill(chi_1q)
            if donate_dchi:
                collectives.release_host_spill(dchi_1q_val)
            raise

    def _on_done(res, q_chunk, pos_chunk):
        state["last_out"] = res
        has_pair = isinstance(res, tuple) and len(res) == 2
        wc_b, dwc_b = res if has_pair else (res, None)
        if on_q_solved is not None:
            if posted and pos_chunk[-1] == n_q_list - 1:
                for _leaf in jax.tree.leaves(res):
                    if isinstance(_leaf, jax.Array) and not _leaf.is_deleted():
                        jax.block_until_ready(_leaf)
            if len(q_chunk) == 1:
                on_q_solved(pos_chunk[0], q_chunk[0], wc_b, dwc_b)
            else:
                for i_c, q_i in enumerate(q_chunk):
                    wc_i = slice_face_q(wc_b, i_c, 1, mesh_xy)
                    dwc_i = None if dwc_b is None else slice_face_q(dwc_b, i_c, 1, mesh_xy)
                    on_q_solved(pos_chunk[i_c], q_i, wc_i, dwc_i)
                collectives.release_host_spill(wc_b)
                if dwc_b is not None:
                    collectives.release_host_spill(dwc_b)
        else:
            wc_parts.append(wc_b)
            if dwc_b is not None:
                dwc_parts.append(dwc_b)

    try:
        from .screening import vacate_psi_faces_for_class2
        with vacate_psi_faces_for_class2(
            wfns, mesh_xy,
            estimated_peak_with_f=est_peak_with_f,
            stage_label=(
                f"tangential {b_q}-q fused local symmetric Dyson" if b_q > 1
                else "tangential 1-q symmetric Dyson"
            ),
            threshold=vacate_threshold,
            _force=_force_vacate,
        ):
            posted = (
                _post_cusolvermp_lu_chunk_room(
                    p, mesh_xy, n_ext, tile_bytes, eff_qc=1, keep_v=True,
                    room_key=room_key, room_bytes=eff_room_b,
                )
                if b_q == 1 else False
            )
            try:
                staged_q_sweep(
                    q_list, mesh_xy=mesh_xy, batch_q=b_q, pad_mode="zero",
                    inputs=(v_h,), outputs=(), step_fn=_step, on_chunk_done=_on_done,
                )
            finally:
                if posted:
                    _active_exc = sys.exc_info()[1]
                    try:
                        for _leaf in jax.tree.leaves(state["last_out"]):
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
    except BaseException:
        for _buf in wc_parts:
            collectives.release_host_spill(_buf)
        for _buf in dwc_parts:
            collectives.release_host_spill(_buf)
        wc_parts.clear()
        dwc_parts.clear()
        raise

    if on_q_solved is not None:
        return None
    if use_direct_batch_out:
        wc_all = wc_parts[0]
        if not state["has_slope"]:
            return wc_all
        return wc_all, dwc_parts[0]
    wc_all = concat_face_q(wc_parts, mesh_xy, release_parts=True)
    if output_layout == "batch":
        wc_b_out = _to_batch_layout(wc_all, mesh_xy)
        if wc_b_out is not wc_all:
            collectives.release_host_spill(wc_all)
        wc_all = wc_b_out
    if not state["has_slope"]:
        return wc_all
    dwc_all = concat_face_q(dwc_parts, mesh_xy, release_parts=True)
    if output_layout == "batch":
        dwc_b_out = _to_batch_layout(dwc_all, mesh_xy)
        if dwc_b_out is not dwc_all:
            collectives.release_host_spill(dwc_all)
        dwc_all = dwc_b_out
    return wc_all, dwc_all


def dyson_a_build_q_block(
    qc: int,
    tile_bytes: float,
    room_bytes: float | None = None,
) -> int:
    """Room-aware Dyson A-build q-block width ``qb`` in ``[1, qc]``."""
    from lxkit import memory
    from runtime.tiles import tile_units
    cap = memory.room_cap_bytes(
        0.15, floor=128 << 20, ceil=1 << 50,
        room_bytes=0 if room_bytes is None else room_bytes, snap=True,
    )
    return tile_units(tile_bytes, max(1, int(qc)), cap_bytes=cap)


def dyson_panel_cap_bytes(
    tile_bytes: float,
    room_bytes: float | None = None,
    *,
    width: int = 1,
) -> int:
    """Room-aware ``panel_matmul`` cap for Dyson A-build: ``min(2 * w * M, max(256 MiB, 0.10 * room))``."""
    from lxkit import memory
    cap = memory.room_cap_bytes(
        0.10, floor=256 << 20, ceil=1 << 50,
        room_bytes=0 if room_bytes is None else room_bytes, snap=True,
    )
    return max(1, int(min(2.0 * float(max(1, int(width))) * float(tile_bytes), float(cap))))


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
    """Return True when ``writer.submit()`` finishes GPU D2H synchronously (host-only async I/O)."""
    from common.q_sweep import writer_d2h_done_on_submit
    return writer_d2h_done_on_submit(writer)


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
    batch_q: int = 1,
):
    """Unified 1-q / batched ``k * P`` host-staged Dyson executor routed through :func:`common.q_sweep.staged_q_sweep`."""
    from common import collectives
    from common.q_sweep import concat_face_q, slice_face_q, staged_q_sweep

    del n_ext, donate_v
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
    eff_bq = 1 if v_slice_fn is not None else max(1, int(batch_q))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))
    out_spill = (
        out_host if out_host is not None else
        (collectives.allocate_q_host_spill(out_shape, np.complex128, nat)
         if write_output else None)
    )
    has_out = bool(write_output and out_spill is not None)
    consume_idx = set()
    if release_v_on_consume and v_slice_fn is None:
        consume_idx.add(0)
    if release_chi_on_consume:
        consume_idx.add(1)

    def _sync_if_last(arr, q_idx: int) -> None:
        if (sync_last_when_no_output and q_idx == nb - 1
                and not getattr(async_writer, "has_pending", bool(getattr(async_writer, "_pending", None)))):
            if (isinstance(arr, jax.Array)
                    and not isinstance(arr, jax.core.Tracer)
                    and not arr.is_deleted()):
                jax.block_until_ready(arr)
            else:
                jax.effects_barrier()

    def _step(chunk_in, q_chunk, _pos_chunk, _reload):
        qn = len(q_chunk)
        q0 = q_chunk[0]
        V_c = None
        chi_c = chunk_in[1]
        W_c = None
        out_parts: list = []
        try:
            if v_slice_fn is not None:
                with timing.section("dyson.1q_h2d"):
                    V_c = v_slice_fn(q0)
            else:
                V_c = chunk_in[0]
            with timing.section("dyson.1q_solve"):
                W_c = solve_1q_fn(V_c, chi_c, pref)
            if W_c is not chi_c:
                collectives.release_host_spill(chi_c)
            chi_c = None
            if not pass_v_to_callback:
                if W_c is not V_c:
                    collectives.release_host_spill(V_c)
                V_c = None
            if on_q_solved is not None:
                if qn == 1 and int(W_c.shape[0]) == 1:
                    res = (
                        on_q_solved(q0, W_c, V_c) if pass_v_to_callback
                        else on_q_solved(q0, W_c)
                    )
                    if res is not None:
                        if res is not W_c:
                            collectives.release_host_spill(W_c)
                        W_c = res
                else:
                    for i_c, q_i in enumerate(q_chunk):
                        w_i = slice_face_q(W_c, i_c, 1, mesh_xy)
                        v_i = slice_face_q(V_c, i_c, 1, mesh_xy) if (pass_v_to_callback and V_c is not None) else None
                        try:
                            res_i = (
                                on_q_solved(q_i, w_i, v_i) if pass_v_to_callback
                                else on_q_solved(q_i, w_i)
                            )
                            if res_i is not None:
                                if res_i is not w_i:
                                    collectives.release_host_spill(w_i)
                                w_i = res_i
                            if v_i is not None and v_i is not w_i:
                                collectives.release_host_spill(v_i)
                            v_i = None
                            if has_out:
                                out_parts.append(w_i)
                                w_i = None
                            else:
                                _sync_if_last(w_i, q_i)
                                collectives.release_host_spill(w_i)
                                w_i = None
                        except BaseException:
                            collectives.release_host_spill(w_i)
                            collectives.release_host_spill(v_i)
                            raise
                    collectives.release_host_spill(W_c)
                    W_c = None
                    if pass_v_to_callback:
                        collectives.release_host_spill(V_c)
                        V_c = None
                    if has_out:
                        W_c = concat_face_q(out_parts, mesh_xy, release_parts=True)
                        out_parts.clear()
                    return W_c
            if pass_v_to_callback:
                if W_c is not V_c:
                    collectives.release_host_spill(V_c)
                V_c = None
            if not has_out:
                _sync_if_last(W_c, q_chunk[-1])
                collectives.release_host_spill(W_c)
                W_c = None
            return W_c
        except BaseException:
            for part in out_parts:
                collectives.release_host_spill(part)
            out_parts.clear()
            collectives.release_host_spill(W_c)
            if v_slice_fn is not None:
                collectives.release_host_spill(V_c)
            raise

    staged_q_sweep(
        range(nb),
        mesh_xy=mesh_xy,
        batch_q=eff_bq,
        pad_mode="zero",
        inputs=(None if v_slice_fn is not None else V_flat, chi_flat),
        consume_inputs=frozenset(consume_idx),
        outputs=((out_spill,) if has_out else ()),
        step_fn=_step,
        overlap_d2h=True,
        async_writer=async_writer,
        progress_title=progress_title,
        timing_prefix="dyson.1q",
        flush_before_h2d_hint=(v_slice_fn is not None),
        pinned_burst_bytes=int(_PINNED_BURST_FLUSH_BYTES),
        cleanup_outputs_on_error=(out_host is None),
    )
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
    n_ext = int(n_rmu)
    n_log = int(n_rmu_logical)
    if n_log > n_ext:
        raise ValueError(
            f"_get_w_solve_fn({mode}): n_rmu_logical={n_log} exceeds extent {n_ext}")
    from lxkit import memory as _lx_mem
    room_key = None if (mode != "distributed" or room is None) else _lx_mem.bucket(room, step=256 << 20)
    route_key = str(distrib_la_batched_route) if mode == "distributed" else ""
    qc_key = None if (mode != "distributed" or q_chunk is None) else max(1, int(q_chunk))
    nq_eff = max(1, int(nq))
    eff_nb_plan = max(1, min(nq_eff, qc_key if qc_key is not None else nq_eff))
    ranks_key = max(1, int(mesh_xy.size))
    nb_key = (
        None
        if mode != "distributed"
        else (min(eff_nb_plan, ranks_key), eff_nb_plan % ranks_key != 0)
    )
    cache_key = (mode, _mesh_key(mesh_xy), n_ext, n_log, route_key, room_key, qc_key, nb_key)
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
        batched_route=distrib_la_batched_route, budget_bytes=room_key,
        nb=eff_nb_plan)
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
            @cuda_lhs_jit(mesh_xy, donate_argnums=(0, 1), out_shardings=(nat, nat))
            def _prep(V_c, chi_c, pref):
                V_m = _mask_face(V_c)
                chi_m = _mask_face(pref * chi_c)
                panel_cap = dyson_panel_cap_bytes(tile_bytes, room_key, width=width)
                prod = panel_matmul(V_m, chi_m, mesh=mesh_xy, panel_bytes=panel_cap)
                return _identity_minus(prod), V_m
            fn = chunk_prep_cache[width] = _prep
        return fn

    @cuda_lhs_jit(mesh_xy, donate_argnums=(0, 1), out_shardings=(nat, nat))
    def _ab_1q_donate(V_c, chi_c, pref):
        V_m = _mask_face(V_c)
        chi_m = _mask_face(pref * chi_c)
        panel_cap = dyson_panel_cap_bytes(tile_bytes, room_key, width=1)
        prod = panel_matmul(V_m, chi_m, mesh=mesh_xy, panel_bytes=panel_cap)
        return _identity_minus(prod), V_m

    def _post_dyson_chunk_room(eff_qc: int, *, keep_v: bool = False, room_bytes: int | None = None) -> bool:
        return _post_cusolvermp_lu_chunk_room(
            p, mesh_xy, n_ext, tile_bytes, eff_qc, keep_v=keep_v,
            room_key=room_key, room_bytes=room_bytes,
        )

    def _solve_dist(V_flat, chi_flat, pref: jax.Array, *,
                    v_slice_fn=None, on_q_solved=None,
                    pass_v_to_callback: bool = False,
                    out_host=None,
                    release_v: bool = False, release_chi: bool = False,
                    write_output: bool = True, async_writer=None,
                    progress_title: str | None = None,
                    room_bytes: int | None = None):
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
            donate_active = bool(isinstance(p, _DlaPlan) and p.uses_provider_context)
            eff_qc = dyson_q_chunk(
                n_ext, nb, px * py, allocator_room=room_key, donate_lu=donate_active,
            )
        else:
            eff_qc = nb
        posted = _post_dyson_chunk_room(
            eff_qc, keep_v=bool(pass_v_to_callback and chi_spilled), room_bytes=room_bytes,
        )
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
            # (zero-padding a ragged tail to constant eff_qc to avoid a 2nd SUMMA/LU compile)
            # and update chi_flat in place.
            from common.q_sweep import pad_face_q, slice_face_q, update_face_q

            W_acc = chi_flat
            prep_fixed = _chunk_prep(eff_qc)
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
                V_c = slice_face_q(V_flat, q0, w, mesh_xy)
                chi_c = slice_face_q(W_acc, q0, w, mesh_xy)
                if w < eff_qc:
                    V_pad = pad_face_q(V_c, eff_qc, mesh_xy, mode="zero")
                    if V_pad is not V_c:
                        collectives.release_host_spill(V_c)
                    V_c = V_pad
                    chi_pad = pad_face_q(chi_c, eff_qc, mesh_xy, mode="zero")
                    if chi_pad is not chi_c:
                        collectives.release_host_spill(chi_c)
                    chi_c = chi_pad
                A_c, B_c = prep_fixed(V_c, chi_c, pref)
                del V_c, chi_c
                W_c = (
                    p.batched(A_c, B_c, donate=True)
                    if _p_accepts_donate else p.batched(A_c, B_c)
                )
                del A_c, B_c
                if w < eff_qc:
                    W_real = slice_face_q(W_c, 0, w, mesh_xy)
                    if W_real is not W_c:
                        collectives.release_host_spill(W_c)
                else:
                    W_real = W_c
                is_last = (q0 + w >= nb)
                if write_output:
                    W_acc = update_face_q(W_acc, W_real, q0, mesh_xy)
                elif (posted and is_last
                      and isinstance(W_real, jax.Array)
                      and not isinstance(W_real, jax.core.Tracer)
                      and not W_real.is_deleted()):
                    jax.block_until_ready(W_real)
                collectives.release_host_spill(W_real)
                del W_c, W_real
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

    _solve_dist._accepts_room_bytes = True
    _w_solve_cache[cache_key] = _solve_dist
    return _solve_dist


def produce_w_bank(wfns, meta, config, *, mesh_xy, sym, sample_plan, bank_io, print_fn=print,
                   omit_held: bool | None = None):
    """Produce physical Wc/dWc_ds in the current-map scratch transaction.

    ``sample_plan`` is the resolved flat point/role plan. ``bank_io`` names the
    initialized scratch, identity, authenticated Coulomb resource and provider
    workspace bounds. Runtime samples have shape
    ``[q_batch,sample_batch,mu_p,mu_p]`` at ``P(None,None,'x','y')``; units are
    Ry and Ry^-1. See ``gw.response_bank`` for the stage machinery.
    """
    from .response_bank import produce_sample_bank
    return produce_sample_bank(wfns, meta, config, mesh_xy=mesh_xy, sym=sym,
                               sample_plan=sample_plan, bank_io=bank_io, print_fn=print_fn,
                               omit_held=omit_held)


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


def _platform_leg(platform="CUDA"):
    """Resolve the :class:`lxkit.PlatformLeg` for ``platform`` (case-insensitive; defaults to CUDA)."""
    from lxkit import leg_for_platform
    return leg_for_platform(platform or "CUDA")


def dyson_lu_workspace(n, px, py, platform="CUDA", room=None):
    """The distributed W Dyson's solve workspace outside XLA per rank (:class:`lxkit.memory.Term`)
    on a ``px x py`` mesh, delegated to :func:`distrib_la.lu_workspace_model` for accelerator legs
    and 0 device bytes on CPU/host legs."""
    from lxkit import memory
    plat_u = str(platform or "CUDA").strip().upper()
    leg = _platform_leg(plat_u)
    if not getattr(leg, "accelerator", False):
        return memory.Term(source=f"{plat_u} solve_lu: workspace inside the program")
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import lu_workspace_model
    return lu_workspace_model(int(n), int(px), int(py), 16, room, platform=leg.key)


def dyson_contexts(platform="CUDA"):
    """The provider contexts the distributed W Dyson prices outside the pool, derived from
    :func:`distrib_la.lu_context_layouts`."""
    from distrib_la import lu_context_layouts
    from lxkit import memory
    layouts = lu_context_layouts(_platform_leg(platform), cholesky=False)
    return memory.Term() if layouts <= 0 else memory.contexts(layouts=layouts)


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
                      keep_v_live: bool = False,
                      room_bytes: int | None = None,
                      stage_plan=None):
    """``("local" | "distributed", room, q_chunk)``: shared planner for :func:`_dyson_route`
    and :func:`_resolve_w_solve_fn` so admission and execution always use the same
    ``dyson_budget``, ``contexts``, ``StagePlan`` / ``memory.room()`` snapshot, and ``q_chunk``."""
    from common.gpu_utils import device_budget_bytes
    from distrib_la import decide_route, distributed_backend_available, mesh_platform
    from lxkit import LibraryNotBuilt, memory
    dyson_req = _normalize_dyson_mode(dyson)
    ranks = int(mesh_xy.size)
    tier = 2 if int(host_staged_tier) > 0 else 0
    site = f"W Dyson {int(stack)} x {int(n)}^2" + (f" (host-staged T{tier})" if tier > 0 else "")
    budget = device_budget_bytes()
    if ranks <= 1:
        return ("distributed", None, None) if dyson_req == "distributed" else ("local", None, None)
    platform = mesh_platform(mesh_xy) or "CUDA"
    leg = _platform_leg(platform)
    contexts = dyson_contexts(platform)
    # Account for vendor contexts already deducted from room() outside budget
    # (lazy distributed_context once opened, plus any withheld second_context).
    run_info = memory.run()
    has_ext_ctx = bool(
        getattr(leg, "accelerator", False)
        and (
            float(getattr(leg, "distributed_context", (0.0, ""))[0] or 0.0) > 0.0
            or float(getattr(leg, "second_context", (0.0, ""))[0] or 0.0) > 0.0
        )
    )
    sec_ctx = float(run_info.get("second_context", 0.0)) if has_ext_ctx else 0.0
    opened_ctx = float(run_info.get("distributed_context_bytes", 0.0)) if has_ext_ctx else 0.0
    dyson_budget = max(0.0, budget - sec_ctx - opened_ctx)
    effective_budget = max(0.0, budget - opened_ctx)
    from common.stage_plan import resolve_room
    _, alloc_room = resolve_room("w_dyson.route", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes)
    from distrib_la import supports_donated_distributed_la
    donate_lu = supports_donated_distributed_la(leg, "solve_lu")
    qc = (1 if tier > 0 else
          dyson_q_chunk(n, stack, ranks, dyson_budget, contexts=contexts.fixed,
                        allocator_room=alloc_room, donate_lu=donate_lu))
    room = dyson_room(n, stack, ranks, dyson_budget, contexts.fixed, alloc_room,
                      q_chunk=qc, host_staged_tier=tier, donate_lu=donate_lu)
    try:
        lu_ws, refused = dyson_lu_workspace(n, mesh_xy.shape['x'], mesh_xy.shape['y'],
                                            platform, room), None
    except ValueError as exc:
        lu_ws, refused = None, exc
    if dyson_req == "distributed":
        if refused is not None:
            raise refused
        return "distributed", room, qc
    local_price, mesh_price = dyson_route_prices(
        n, stack, ranks, contexts, lu_ws, q_chunk=qc, host_staged_tier=tier,
        keep_v_live=bool(keep_v_live), donate_cuda=donate_lu,
        room_bytes=room)

    eff_nb = max(1, int(stack))

    def probe():
        from ffi import _services
        _services.ensure_on_path()
        from distrib_la import resolve_backend
        resolve_backend("solve_lu", "distributed", mesh_xy, n=int(n), room=room, nb=eff_nb)

    prefer_distributed = False
    if dyson_req == "auto" and not refused and (tier == 0 or eff_nb < ranks):
        dist_avail = distributed_backend_available("solve_lu", mesh_xy, n=int(n))
        dec = decide_route(
            "solve_lu",
            nb=eff_nb,
            n=int(n),
            dtype=np.complex128,
            mesh=mesh_xy,
            room=int(effective_budget),
            workspace_bytes=int(local_price.bytes()),
            whole_mesh_available=dist_avail,
            provider_bytes=int(mesh_price.bytes()),
            platform=platform,
            stage="w_dyson.route",
        )
        if dist_avail and not dec.local_batch and mesh_price.bytes() <= effective_budget:
            try:
                probe()
            except (ImportError, OSError, RuntimeError, ValueError, LibraryNotBuilt):
                prefer_distributed = False
            else:
                prefer_distributed = True

    if prefer_distributed:
        routes = (("distributed", mesh_price), ("local", local_price))
        route = memory.admit(site, routes, effective_budget)
    else:
        routes = (("local", local_price),) + (() if refused else (("distributed", mesh_price),))
        route = memory.admit(site, routes, effective_budget, probe=probe)
    if route == "local" and local_price.bytes() > effective_budget:
        raise RuntimeError(f"GATE w_dyson_capacity: {site} has no admitted route; "
                           + (f"the distributed solve is refused ({refused}); " if refused else "")
                           + f"whole-parent algebra needs {int(local_price.bytes())} bytes/rank "
                           f"over budget {int(effective_budget)} and its distributed fallback did not fit")
    return ("local", None, None) if route == "local" else ("distributed", room, qc)


def _dyson_route(dyson, n, stack, mesh_xy):
    """Compat 2-tuple view of :func:`_dyson_route_plan` for unit tests."""
    return _dyson_route_plan(dyson, n, stack, mesh_xy)[:2]


def _normalize_dyson_mode(value) -> str:
    s = ("auto" if value is None else str(value)).strip().lower()
    if s in ("auto", "local", "distributed"):
        return s
    raise ValueError(f"W Dyson plan {value!r} invalid; expected auto, local, or distributed.")


def _resolve_w_solve_fn(meta, mesh_xy, *, n_rmu, n_rmu_logical=None,
                        dyson_solver=None,
                        distrib_la_batched_route: str = "auto",
                        pref=None, nq=None, stack=None,
                        host_staged_tier: int = 0,
                        keep_v_live: bool = False,
                        room_bytes: int | None = None,
                        stage_plan=None):
    """Return ``(solve_fn, pref)`` for the requested W plan; see docs/theory/bispinor-gw.md#dyson.

    ``pref``/``nq`` given (a caller with no ISDF ``meta``, e.g. the plane-wave
    response sphere): χ₀'s prefactor and the q count come from the caller.
    ``stack`` is the operands' q extent, which prices the local plan
    (:func:`_dyson_route`)."""
    nq = int(meta.nk_tot) if nq is None else int(nq)
    stack_n = nq if stack is None else int(stack)
    dyson = _normalize_dyson_mode(dyson_solver)
    routed, room, routed_qc = _dyson_route_plan(
        dyson, int(n_rmu), stack_n, mesh_xy, host_staged_tier=int(host_staged_tier),
        keep_v_live=bool(keep_v_live), room_bytes=room_bytes, stage_plan=stage_plan)
    if routed == "distributed" and dyson != "distributed":
        # The provider plan, not route (c): staged whole matrices did not fit or speed-promoted.
        distrib_la_batched_route = "auto"
    dyson = routed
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
        mesh_xy, stack_n, n_rmu, n_log, mode=dyson,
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
            distrib_la_batched_route: str = "auto",
            pref=None, axis=None,
            v_slice_fn=None,
            on_q_solved=None,
            pass_v_to_callback: bool = False,
            out_host=None,
            release_v: bool = False,
            release_chi: bool = False, write_output: bool = True,
            host_staged_tier: int | None = None,
            async_writer=None,
            progress_title: str | None = None,
            room_bytes: int | None = None,
            stage_plan=None):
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
    if stage_plan is None and (int(mesh_xy.size) > 1 or room_bytes is not None):
        from common.stage_plan import ensure_stage_plan
        stage_plan = ensure_stage_plan("w_dyson", mesh_xy=mesh_xy, room_bytes=room_bytes, host_budget_override=0)
    pref_in = pref
    solve_fn, pref = _resolve_w_solve_fn(
        meta, mesh_xy, n_rmu=chi0_q.shape[1],
        n_rmu_logical=n_logical, dyson_solver=dyson_solver,
        distrib_la_batched_route=distrib_la_batched_route,
        pref=pref_in, nq=None if meta is not None else nq_arg,
        stack=nq_arg, host_staged_tier=tier,
        keep_v_live=bool(pass_v_to_callback),
        room_bytes=room_bytes, stage_plan=stage_plan)
    _dist_room_kw = (
        {"room_bytes": int(stage_plan.entry_room_bytes)}
        if (stage_plan is not None and getattr(solve_fn, "_accepts_room_bytes", False))
        else {}
    )
    with jax_profile.annotation("W_solve"):
        if not chi_spilled:
            if not hasattr(solve_fn, "lower"):
                _call_kw = dict(_dist_room_kw)
                if progress_title is not None:
                    _call_kw["progress_title"] = progress_title
                return solve_fn(V_q, chi0_q, pref, **_call_kw)
            return solve_fn(V_q, chi0_q, pref)
        # Local solve_fn is a @jax.jit (has .lower); distributed solve_fn is _solve_dist.
        use_local_spilled = hasattr(solve_fn, "lower")
        b_q_loc = 1
        if use_local_spilled:
            from common.gpu_utils import device_budget_bytes
            from common.q_sweep import choose_q_batch_width

            ranks_loc = int(mesh_xy.size)
            if v_slice_fn is None and not (write_output and async_writer is not None) and ranks_loc > 1 and nq_arg >= ranks_loc:
                if stage_plan is not None:
                    _r_loc = float(stage_plan.bucketed_room_bytes)
                else:
                    from lxkit import memory as _lx_mem

                    try:
                        _live_r = _lx_mem.room_or_none(bucketed=True)
                    except (ImportError, RuntimeError, ValueError, TypeError):
                        _live_r = None
                    if _live_r is not None:
                        _r_loc = float(_live_r)
                    else:
                        try:
                            _r_loc = float(device_budget_bytes())
                        except Exception:
                            _r_loc = 0.0
                b_q_loc = choose_q_batch_width(
                    nq_arg, int(chi0_q.shape[1]), mesh_xy, float(_r_loc),
                    matrices_per_q=5.0, max_mult=16, allow_batch_reshard=True,
                )
            if (b_q_loc == 1 and ranks_loc > 1
                    and _normalize_dyson_mode(dyson_solver) != "local"):
                from distrib_la import (
                    decide_route,
                    distributed_backend_available,
                    mesh_platform as _mesh_platform,
                )
                from lxkit import LibraryNotBuilt
                _plat_loc = _mesh_platform(mesh_xy) or "CUDA"
                _r_check = (
                    int(stage_plan.entry_room_bytes)
                    if stage_plan is not None
                    else (int(room_bytes) if room_bytes is not None else None)
                )
                _n_1q = int(chi0_q.shape[1])
                _dec_1q = decide_route(
                    "solve_lu",
                    nb=1,
                    n=_n_1q,
                    dtype=np.dtype(chi0_q.dtype),
                    mesh=mesh_xy,
                    room=_r_check,
                    whole_mesh_available=distributed_backend_available("solve_lu", mesh_xy, n=_n_1q),
                    platform=_plat_loc,
                    stage="w_dyson.solve_1q",
                )
                if not _dec_1q.local_batch:
                    try:
                        _dist_fn, _ = _resolve_w_solve_fn(
                            meta, mesh_xy, n_rmu=chi0_q.shape[1],
                            n_rmu_logical=n_logical, dyson_solver="distributed",
                            distrib_la_batched_route="auto",
                            pref=pref_in, nq=None if meta is not None else nq_arg,
                            stack=nq_arg, host_staged_tier=tier,
                            keep_v_live=bool(pass_v_to_callback),
                            room_bytes=room_bytes, stage_plan=stage_plan)
                    except (ImportError, OSError, ValueError, RuntimeError, LibraryNotBuilt):
                        _dist_fn = None
                    if _dist_fn is not None and not hasattr(_dist_fn, "lower"):
                        solve_fn = _dist_fn
                        use_local_spilled = False
                        _dist_room_kw = (
                            {"room_bytes": int(stage_plan.entry_room_bytes)}
                            if (stage_plan is not None and getattr(solve_fn, "_accepts_room_bytes", False))
                            else {}
                        )
        if use_local_spilled:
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
                donate_v=False, sync_last_when_no_output=False,
                batch_q=b_q_loc)
        else:
            res = solve_fn(
                V_q, chi0_q, pref,
                v_slice_fn=v_slice_fn,
                on_q_solved=on_q_solved,
                pass_v_to_callback=bool(pass_v_to_callback),
                out_host=out_host,
                release_v=release_v,
                release_chi=release_chi, write_output=write_output,
                async_writer=async_writer, progress_title=progress_title,
                **_dist_room_kw)
    if auto_promoted and write_output and out_host is None and res is not None:
        return collectives.restore_any_host_spill(res, consume=True)
    return res


def precompile_solve_w(V_q, chi0_q, meta, mesh_xy, *, dyson_solver=None,
                       n_rmu_logical=None,
                       distrib_la_batched_route: str = "auto",
                       pref=None, axis=None,
                       v_slice_fn=None, on_q_solved=None,
                       pass_v_to_callback: bool = False,
                       host_staged_tier: int | None = None,
                       room_bytes: int | None = None,
                       stage_plan=None):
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
        keep_v_live=bool(pass_v_to_callback),
        room_bytes=room_bytes, stage_plan=stage_plan)
    # Host-staged solves run 1-q via Python loops over spills, and the DISTRIBUTED
    # plan is a plain function around chunked jits + one FFI call, not a single jit.
    if will_stage or not hasattr(solve_fn, "lower"):
        return
    solve_fn.lower(V_q, chi0_q, pref).compile()
