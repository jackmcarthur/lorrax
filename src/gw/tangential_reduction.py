"""Ritz reduction of the tangential pencils.

Equilibration, the normalized-Gram keep cut, the coupled Newton-Schulz metric
correction and the Hermitian Ritz step for the even route (W 20 of
docs/theory/tangential-w-model.md), and the paired basis, its second cut and
the signed model for the ordered route (W 27).
"""

from __future__ import annotations
import lxkit

import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from distrib_la import (
    Plan, checked_local_eigh, diagonal_like, face_diagonal_mask,
    face_sharding, hermitian_part, mesh_key, mesh_platform, on_face,
)
from lxkit import ordered_psum
from gw.tangential_pencil import (_apply_real_shift_left_tile, _matrix_layout, apply_real_shift_left,
                                   col_norm2, join_vectors,
                                   on_tiles, split_vectors, tile_adjoint, tile_block, tile_count,
                                   tile_hermitian, tile_join, tile_split)


def _local_matmul(a, b, *, transa="N", transb="N"):
    """Rank-local batched complex/real matmul matching distrib_la.matmul semantics."""
    if transa == "C":
        a = jnp.conj(jnp.swapaxes(a, -1, -2))
    elif transa == "T":
        a = jnp.swapaxes(a, -1, -2)
    if transb == "C":
        b = jnp.conj(jnp.swapaxes(b, -1, -2))
    elif transb == "T":
        b = jnp.swapaxes(b, -1, -2)
    return jnp.matmul(a, b)


def _local_eigh(a, cut=None):
    """Rank-local Hermitian eigensolve (zero-row deflated + GPU Jacobi retry)."""
    del cut
    a_h = 0.5 * (a + jnp.conj(jnp.swapaxes(a, -1, -2)))
    if a_h.ndim == 3:
        return checked_local_eigh(a_h)
    n = int(a_h.shape[-1])
    batch = a_h.shape[:-2]
    w, v = checked_local_eigh(a_h.reshape((-1, n, n)))
    return w.reshape(batch + (n,)), v.reshape(batch + (n, n))


def _f2b_tile(a, px: int, py: int):
    """Single all_to_all over ('x','y'): face tile (B, M/px, N/py) -> whole (B/P, M, N)."""
    p = px * py
    b, m, n = a.shape
    a = lxkit.all_to_all(a, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)
    a = a.reshape(px, py, b // p, m, n)
    return jnp.transpose(a, (2, 0, 3, 1, 4)).reshape(b // p, px * m, py * n)


def _b2f_tile(a, px: int, py: int):
    """Literal inverse of _f2b_tile: whole (B/P, M, N) -> face tile (B, M/px, N/py)."""
    p = px * py
    b, m, n = a.shape
    a = a.reshape(b, px, m // px, py, n // py)
    a = jnp.transpose(a, (1, 3, 0, 2, 4)).reshape(p * b, m // px, n // py)
    return lxkit.all_to_all(a, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)


def _uninterleave_axis(a, sizes, p: int, axis: int):
    """Invert tile-interleaved block ordering along ``axis`` on a whole local tensor."""
    if p == 1:
        return a
    ax = axis % a.ndim
    side = int(a.shape[ax])
    pre = a.shape[:ax]
    post = a.shape[ax + 1:]
    pieces = a.reshape(*pre, p, side // p, *post)
    edges = [0]
    for s in sizes:
        edges.append(edges[-1] + int(s) // p)
    blocks = [
        jax.lax.slice_in_dim(pieces, lo, hi, axis=ax + 1).reshape(*pre, int(s), *post)
        for s, lo, hi in zip(sizes, edges[:-1], edges[1:])
    ]
    return jnp.concatenate(blocks, axis=ax)


def _reinterleave_axis(a, sizes, p: int, axis: int):
    """Apply tile-interleaved block ordering along ``axis`` on a whole local tensor."""
    if p == 1:
        return a
    ax = axis % a.ndim
    pre = a.shape[:ax]
    post = a.shape[ax + 1:]
    edges = [0]
    for s in sizes:
        edges.append(edges[-1] + int(s))
    parts = [
        jax.lax.slice_in_dim(a, lo, hi, axis=ax).reshape(*pre, p, int(s) // p, *post)
        for s, lo, hi in zip(sizes, edges[:-1], edges[1:])
    ]
    return jnp.concatenate(parts, axis=ax + 1).reshape(*pre, sum(int(s) for s in sizes), *post)


def _local_batch_underfilled(nb: int, ranks: int) -> bool:
    """True when padding ``nb`` pencils to ``ranks`` devices causes catastrophic blowup."""
    ranks_i = int(ranks)
    return ranks_i >= 64 and int(nb) < max(1, ranks_i // 4)


def _pad_batch_clone(a, nb: int, pad: int):
    """Pad axis 0 by repeating the last real row so padded slots hold valid pencils."""
    if pad == 0:
        return a
    idx = jnp.minimum(jnp.arange(nb + pad), nb - 1)
    return jnp.take(a, idx, axis=0)


def _local_batch_plan(eigh, mesh):
    """Return the distrib_la.Plan bound to ``eigh`` (e.g. ``plan.batched``) on ``mesh``, or None."""
    plan = getattr(eigh, "__self__", None)
    if isinstance(plan, Plan) and plan.mesh == mesh:
        return plan
    return None


_LOCAL_BATCH_EVEN_CACHE: dict = {}
_LOCAL_BATCH_ORDERED_CACHE: dict = {}
_FACE_DIAG_CACHE: dict = {}
_GRAM_ROUNDING_CACHE: dict = {}


def _freeze_key(obj):
    if isinstance(obj, dict):
        return tuple((str(k), _freeze_key(v)) for k, v in sorted(obj.items()))
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze_key(v) for v in obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _get_even_local_batch_fn(mesh, *, has_rounding: bool, has_q_norm2: bool, r_rows: int, gates,
                             keep_budget, local_carrier, density_gram):
    key = (
        mesh_key(mesh),
        bool(has_rounding),
        bool(has_q_norm2),
        int(r_rows),
        _freeze_key(gates),
        None if keep_budget is None else int(keep_budget),
        None if local_carrier is None else int(local_carrier),
        _freeze_key(density_gram),
    )
    fn = _LOCAL_BATCH_EVEN_CACHE.get(key)
    if fn is not None:
        return fn
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    face = P(None, "x", "y")
    batch_1d = P(("x", "y"), None)
    rep = P()

    def _work(g_t, h_t, o_t, act_loc, pts_loc, dnorm_loc, qn2_loc):
        g_loc = _f2b_tile(g_t, px, py)
        h_loc = _f2b_tile(h_t, px, py)
        o_loc = _f2b_tile(o_t, px, py)
        if has_rounding:
            r_loc = dict(points=pts_loc, derivative_norm=dnorm_loc, rows=r_rows)
            if has_q_norm2:
                r_loc["q_norm2"] = qn2_loc
        else:
            r_loc = None
        (b_loc, poles_loc, active_loc), diag_loc, coeff_loc = reduce_tangential_pencil(
            (g_loc, h_loc, o_loc), act_loc,
            eigh=_local_eigh, matmul=_local_matmul, gates=gates,
            keep_budget=keep_budget, rounding=r_loc,
            matrix_sharding=None, carrier=local_carrier,
            density_gram=density_gram,
        )
        b_face = _b2f_tile(b_loc, px, py)
        coeff_face = _b2f_tile(coeff_loc, px, py)
        gather = lambda x: jax.lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
        poles_rep = gather(poles_loc)
        active_rep = gather(active_loc)
        diag_rep = jax.tree.map(gather, diag_loc)
        return (b_face, poles_rep, active_rep), diag_rep, coeff_face

    out_specs = ((face, rep, rep), rep, face)
    fn = jax.jit(shard_map(
        _work, mesh=mesh,
        in_specs=(face, face, face, batch_1d, batch_1d, batch_1d, batch_1d),
        out_specs=out_specs, check_vma=False,
    ))
    _LOCAL_BATCH_EVEN_CACHE[key] = fn
    return fn


def _reduce_even_local_batch(pencil, active_columns, *, mesh, gates, keep_budget, rounding,
                             local_carrier, density_gram=False):
    """Run even tangential reduction rank-locally via 1 all_to_all in and 1 all_to_all out."""
    g, h, output = pencil
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ranks = px * py
    nb = int(g.shape[0])
    if _local_batch_underfilled(nb, ranks):
        raise ValueError(
            f"_reduce_even_local_batch: refusing underfilled batch_reshard padding "
            f"(nb={nb} < {max(1, ranks // 4)} on P={ranks}); use 2D distributed reduction"
        )
    pad = (-nb) % ranks

    g_p = _pad_batch_clone(g, nb, pad)
    h_p = _pad_batch_clone(h, nb, pad)
    o_p = _pad_batch_clone(output, nb, pad)
    act_p = _pad_batch_clone(active_columns, nb, pad)
    has_rounding = rounding is not None
    has_q_norm2 = bool(has_rounding and rounding.get("q_norm2") is not None)
    if has_rounding:
        r_pts_p = _pad_batch_clone(jnp.asarray(rounding["points"], jnp.complex128), nb, pad)
        r_dnorm_p = _pad_batch_clone(jnp.asarray(rounding["derivative_norm"], jnp.float64), nb, pad)
        r_rows = int(rounding["rows"])
    else:
        r_pts_p = jnp.zeros((nb + pad, 1), jnp.complex128)
        r_dnorm_p = jnp.zeros((nb + pad, 1), jnp.float64)
        r_rows = 0
    r_qn2_p = (
        _pad_batch_clone(jnp.asarray(rounding["q_norm2"], jnp.float64), nb, pad)
        if has_q_norm2
        else jnp.zeros((nb + pad, 1), jnp.float64)
    )

    fn = _get_even_local_batch_fn(
        mesh, has_rounding=has_rounding, has_q_norm2=has_q_norm2, r_rows=r_rows, gates=gates,
        keep_budget=keep_budget, local_carrier=local_carrier,
        density_gram=density_gram,
    )
    (b_f, poles_r, active_r), diag_r, coeff_f = fn(
        g_p, h_p, o_p, act_p, r_pts_p, r_dnorm_p, r_qn2_p)
    if pad:
        b_f = b_f[:nb]
        poles_r = poles_r[:nb]
        active_r = active_r[:nb]
        diag_r = jax.tree.map(lambda x: x[:nb], diag_r)
        coeff_f = coeff_f[:nb]
    return (b_f, poles_r, active_r), diag_r, coeff_f


def _get_ordered_local_batch_fn(mesh, *, full_sizes: tuple[int, int, int, int], half: int,
                                gates, keep_budget, retain_span: bool, gram_keep,
                                local_carrier, density_gram):
    key = (
        mesh_key(mesh),
        tuple(int(s) for s in full_sizes),
        int(half),
        _freeze_key(gates),
        None if keep_budget is None else int(keep_budget),
        bool(retain_span),
        _freeze_key(gram_keep),
        None if local_carrier is None else int(local_carrier),
        _freeze_key(density_gram),
    )
    fn = _LOCAL_BATCH_ORDERED_CACHE.get(key)
    if fn is not None:
        return fn
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    p = py
    face = P(None, "x", "y")
    batch_1d = P(("x", "y"), None)
    rep = P()

    def _work(g_t, h_t, o_t, pts_loc, act_loc):
        g_loc = _f2b_tile(g_t, px, py)
        h_loc = _f2b_tile(h_t, px, py)
        o_loc = _f2b_tile(o_t, px, py)
        g_loc = _uninterleave_axis(_uninterleave_axis(g_loc, full_sizes, p, -2), full_sizes, p, -1)
        h_loc = _uninterleave_axis(_uninterleave_axis(h_loc, full_sizes, p, -2), full_sizes, p, -1)
        o_loc = _uninterleave_axis(o_loc, full_sizes, p, -1)
        pts_plain = _uninterleave_axis(pts_loc, (half, half), p, -1)
        act_plain = _uninterleave_axis(act_loc, full_sizes, p, -1)

        reduced = reduce_ordered_tangential_pencil(
            (g_loc, h_loc, o_loc, pts_plain), act_plain,
            eigh=_local_eigh, matmul=_local_matmul, gates=gates,
            keep_budget=keep_budget, retain_span=retain_span,
            matrix_sharding=None, gram_keep=gram_keep, carrier=local_carrier,
            density_gram=density_gram,
        )
        (b_loc, poles_loc, pos_loc), (c_loc, mu_loc, ret_loc), diag_loc = reduced[:3]
        gather = lambda x: jax.lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
        b_face = _b2f_tile(b_loc, px, py)
        c_face = _b2f_tile(c_loc, px, py)
        model_out = (b_face, gather(poles_loc), gather(pos_loc))
        signed_out = (c_face, gather(mu_loc), gather(ret_loc))
        diag_out = jax.tree.map(gather, diag_loc)
        if retain_span:
            coeff_loc = _reinterleave_axis(reduced[3], full_sizes, p, -2)
            coeff_face = _b2f_tile(coeff_loc, px, py)
            return model_out, signed_out, diag_out, coeff_face
        return model_out, signed_out, diag_out

    out_specs = (((face, rep, rep), (face, rep, rep), rep, face)
                 if retain_span else ((face, rep, rep), (face, rep, rep), rep))
    fn = jax.jit(shard_map(
        _work, mesh=mesh,
        in_specs=(face, face, face, batch_1d, batch_1d),
        out_specs=out_specs, check_vma=False,
    ))
    _LOCAL_BATCH_ORDERED_CACHE[key] = fn
    return fn


def _reduce_ordered_local_batch(pencil, active_columns, *, mesh, gates, keep_budget,
                                retain_span, gram_keep, local_carrier,
                                density_gram=False):
    """Run ordered tangential reduction rank-locally via 1 all_to_all in and 1 all_to_all out."""
    g, h, output, points = pencil
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ranks = px * py
    nb = int(g.shape[0])
    if _local_batch_underfilled(nb, ranks):
        raise ValueError(
            f"_reduce_ordered_local_batch: refusing underfilled batch_reshard padding "
            f"(nb={nb} < {max(1, ranks // 4)} on P={ranks}); use 2D distributed reduction"
        )
    side = int(g.shape[-1])
    finite = int(points.shape[-1])
    half = finite // 2
    n_inf = (side - finite) // 2
    full_sizes = (half, half, n_inf, n_inf)
    pad = (-nb) % ranks

    g_p = _pad_batch_clone(g, nb, pad)
    h_p = _pad_batch_clone(h, nb, pad)
    o_p = _pad_batch_clone(output, nb, pad)
    pts_p = _pad_batch_clone(points, nb, pad)
    act_p = _pad_batch_clone(active_columns, nb, pad)

    fn = _get_ordered_local_batch_fn(
        mesh, full_sizes=full_sizes, half=half, gates=gates,
        keep_budget=keep_budget, retain_span=retain_span, gram_keep=gram_keep,
        local_carrier=local_carrier, density_gram=density_gram,
    )
    res = fn(g_p, h_p, o_p, pts_p, act_p)
    if pad:
        res = jax.tree.map(lambda x: x[:nb], res)
    return res


def _face_mesh_for(a, matrix_sharding=None):
    """Return the 2D face mesh when ``a`` (or ``matrix_sharding``) is face-sharded on ('x','y')."""
    from jax.sharding import NamedSharding
    sh = matrix_sharding if isinstance(matrix_sharding, NamedSharding) else face_sharding(a)
    if (isinstance(sh, NamedSharding) and len(sh.spec) >= 2
            and tuple(sh.spec)[-2:] == ("x", "y") and int(sh.mesh.size) > 1):
        return sh.mesh
    return None


def _get_face_diagonal_real_fn(mesh):
    key = mesh_key(mesh)
    fn = _FACE_DIAG_CACHE.get(key)
    if fn is not None:
        return fn
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    def _local(tile):
        mask = face_diagonal_mask(tile.shape[-2], tile.shape[-1])
        loc = jnp.sum(jnp.where(mask, tile.real, 0.0), axis=-1)
        # At most one y-rank holds the column matching each local row.
        diag_x = jax.lax.psum(loc, "y")  # exact-reduce: at most one y-rank owns each diagonal entry
        return jax.lax.all_gather(diag_x, "x", axis=diag_x.ndim - 1, tiled=True)

    fn = jax.jit(shard_map(_local, mesh=mesh, in_specs=P(None, "x", "y"),
                           out_specs=P(), check_vma=False))
    _FACE_DIAG_CACHE[key] = fn
    return fn


def _face_diagonal_real(a, matrix_sharding=None):
    """Real diagonal ``[b, R]`` of ``[b, R, R]`` without gathering a face-sharded matrix."""
    mesh = _face_mesh_for(a, matrix_sharding)
    side = int(a.shape[-1])
    if mesh is None:
        return jnp.real(jnp.diagonal(a, axis1=-2, axis2=-1))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if side % px or side % py:
        return jnp.real(jnp.diagonal(a, axis1=-2, axis2=-1))
    return _get_face_diagonal_real_fn(mesh)(a)


_AGREE_MAX_INT32_CACHE = {}


def _get_agree_max_int32_fn(mesh):
    key = mesh_key(mesh)
    fn = _AGREE_MAX_INT32_CACHE.get(key)
    if fn is not None:
        return fn
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    axes = tuple(mesh.axis_names)
    fn = jax.jit(
        shard_map(
            lambda x: jax.lax.pmax(x.astype(jnp.int32), axes),
            mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False,
        ),
        out_shardings=NamedSharding(mesh, P()),
    )
    _AGREE_MAX_INT32_CACHE[key] = fn
    return fn


def _agree_max_int32(val, mesh):
    """Cross-rank integer maximum so every device takes the same ``fori_loop`` trip count."""
    if mesh is None:
        return val
    return _get_agree_max_int32_fn(mesh)(val)


_FACE_DEFECT_NORMS_CACHE: dict[tuple, object] = {}


def _get_face_defect_norms_fn(mesh):
    key = mesh_key(mesh)
    fn = _FACE_DEFECT_NORMS_CACHE.get(key)
    if fn is not None:
        return fn
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    rep = NamedSharding(mesh, P())

    def _local_norms(m_loc):
        on_diag = face_diagonal_mask(m_loc.shape[-2], m_loc.shape[-1])
        e_loc = jnp.where(
            on_diag[None, :, :],
            jnp.asarray(1.0, dtype=m_loc.dtype) - m_loc,
            -m_loc,
        )
        abs_e = jnp.abs(e_loc)
        row_sum = ordered_psum(jnp.sum(abs_e, axis=-1), "y")
        col_sum = ordered_psum(jnp.sum(abs_e, axis=-2), "x")
        sq_sum = ordered_psum(jnp.sum(abs_e * abs_e, axis=(-2, -1)), ("x", "y"))
        m_fin = jax.lax.pmin(
            jnp.all(jnp.isfinite(m_loc), axis=(-2, -1)).astype(jnp.int32),
            ("x", "y"),
        ).astype(jnp.bool_)
        rad = jnp.where(m_fin, jax.lax.pmax(jnp.max(row_sum, axis=-1), "x"), jnp.nan)
        n1 = jnp.where(m_fin, jax.lax.pmax(jnp.max(col_sum, axis=-1), "y"), jnp.nan)
        nf = jnp.where(m_fin, jnp.sqrt(sq_sum), jnp.nan)
        return rad, n1, nf

    fn = jax.jit(
        shard_map(
            _local_norms, mesh=mesh, in_specs=(P(None, "x", "y"),),
            out_specs=(P(), P(), P()), check_vma=False,
        ),
        out_shardings=(rep, rep, rep),
    )
    _FACE_DEFECT_NORMS_CACHE[key] = fn
    return fn


def _metric_inverse_root(
    metric,
    *,
    matmul,
    tolerance,
    matrix_sharding=None,
    reference_side=None,
    return_corrected: bool = False,
):
    """Correct a dimensionless Hermitian metric by exact Taylor or coupled Newton–Schulz.

    ``metric`` is [b,R,R], complex128 (or float64) in the caller's face layout.
    Products use the resolved distrib_la GEMM. Let E = I - M with infinity norm
    d = ||E||_inf and spectral bound s = min(sqrt(||E||_1 ||E||_inf), ||E||_F)
    (which equals min(d, ||E||_F) for Hermitian E):

    - ``d <= target`` (0 GEMMs): C = I, C M C - I = -E.
    - ``s <= taylor1_cutoff`` (0 GEMMs, <= 9e-8 in float64): 1-term Hermitian
      Taylor C = I + (1/2) E, with exact residual
      C M C - I = -(3/4) E^2 - (1/4) E^3.
    - ``s <= taylor2_cutoff`` (1 GEMM E @ E, <= 2e-5 in float64) with a-priori
      certified bound ``<= target``: 2-term Hermitian Taylor
      C = I + (1/2) E + (3/8) E^2, with exact residual
      C M C - I = -(5/8) E^3 - (15/64) E^4 - (9/64) E^5 (<= 5e-15 * sqrt(ref)
      < target * sqrt(ref)).
    - General d < 1: coupled Newton–Schulz T = (3I - ZY)/2, Y = YT, Z = TZ from
      Y_0 = M, Z_0 = I with static trip count from d and explicit C M C check.

    The ZAZ-I residual is relative to the Frobenius norm of the identity.
    For a compact reciprocal metric, ``reference_side`` includes omitted
    exact identity rows, preserving the full pencil's residual gate. When
    ``return_corrected=True``, also returns ``corrected_metric = C M C`` in
    ``metric``'s layout so callers do not recompute Z^H G Z.
    """
    mesh = _face_mesh_for(metric, matrix_sharding)
    side = int(metric.shape[-1])
    use_face_shard = (
        mesh is not None
        and (side % int(mesh.shape["x"]) == 0)
        and (side % int(mesh.shape["y"]) == 0)
    )

    def _make_identity(m):
        return _matrix_layout(
            diagonal_like(
                jnp.ones(m.shape[:1] + m.shape[-1:], dtype=m.real.dtype),
                m,
            ),
            matrix_sharding,
        )

    def _defect_norms(m):
        # Compute ||I - M||_inf, ||I - M||_1, ||I - M||_F without keeping a full
        # (b, R, R) err or identity buffer live across the 3-way lax.switch below.
        if use_face_shard:
            return _get_face_defect_norms_fn(mesh)(m)
        err_tmp = _make_identity(m) - m
        abs_e = jnp.abs(err_tmp)
        rad = jnp.max(jnp.sum(abs_e, axis=-1), axis=-1)
        n1 = jnp.max(jnp.sum(abs_e, axis=-2), axis=-1)
        nf = jnp.linalg.norm(err_tmp, axis=(-2, -1))
        return rad, n1, nf

    radius, norm1, norm_f = _defect_norms(metric)
    valid = jnp.isfinite(radius) & (radius < 1)
    if not isinstance(radius, jax.core.Tracer) and not bool(jnp.all(valid)):
        raise ValueError(
            f"GATE tangential_metric_inverse_root: got: infinity norm {radius.tolist()}; "
            "want: finite norm < 1; why: Newton-Schulz convergence bound"
        )
    # Aim near float64 roundoff, leaving the physical residual gate intact.
    eps = float(jnp.finfo(metric.real.dtype).eps)
    target = min(float(tolerance), 32.0 * eps)
    if mesh is not None:
        from distrib_la import all_ranks_agree
        _agree_bool = lambda flag: all_ranks_agree(flag, mesh)
    else:
        _agree_bool = lambda flag: flag
    all_valid = _agree_bool(jnp.all(valid))
    spec = jnp.minimum(jnp.sqrt(norm1 * radius), norm_f)
    ref_scale = jnp.sqrt(
        jnp.asarray(
            side if reference_side is None else reference_side,
            dtype=metric.real.dtype,
        )
    )

    is_identity = _agree_bool(all_valid & jnp.all(radius <= target))
    taylor1_cutoff = 0.0 if target <= 0.0 else min(9.0e-8, (target / 0.75) ** 0.5)
    abs_t1 = norm_f * (0.75 * spec + 0.25 * (spec * spec))
    rel_t1 = abs_t1 / ref_scale
    use_taylor1 = _agree_bool(
        all_valid
        & (~is_identity)
        & jnp.all(
            (radius <= taylor1_cutoff)
            & (spec <= taylor1_cutoff)
            & jnp.isfinite(rel_t1)
            & (rel_t1 <= target)
        )
    )
    taylor2_cutoff = 0.0 if target <= 0.0 else min(2.0e-5, (1.5 * target) ** (1.0 / 3.0))
    # Since ||E^2||_F <= ||E||_2 ||E||_F <= spec * norm_f, certifying the a-priori
    # upper bound before lax.switch guarantees 2-term Taylor meets target without
    # holding err/corr_a/corr_m_a live across a second sequential lax.cond into NS.
    abs_t2_apriori = norm_f * (spec * spec) * (
        0.625 + (15.0 / 64.0) * spec + (9.0 / 64.0) * (spec * spec)
    )
    rel_t2_apriori = abs_t2_apriori / ref_scale
    use_taylor2 = _agree_bool(
        all_valid
        & (~is_identity)
        & (~use_taylor1)
        & jnp.all(
            (radius <= taylor2_cutoff)
            & (spec <= taylor2_cutoff)
            & jnp.isfinite(rel_t2_apriori)
            & (rel_t2_apriori <= target)
        )
    )

    def _taylor1_branch(m):
        ident = _make_identity(m)
        corr = _matrix_layout(
            jnp.where(use_taylor1, ident + 0.5 * (ident - m), ident),
            matrix_sharding,
        )
        corr_m = _matrix_layout(
            jnp.where(use_taylor1, ident, m),
            matrix_sharding,
        )
        abs_res = jnp.where(use_taylor1, abs_t1, norm_f)
        iters = jnp.where(use_taylor1, jnp.int32(1), jnp.int32(0))
        return corr, corr_m, abs_res, iters

    def _taylor2_branch(m):
        ident = _make_identity(m)
        err = _matrix_layout(ident - m, matrix_sharding)
        e2 = matmul(err, err)
        corr = _matrix_layout(ident + 0.5 * err + 0.375 * e2, matrix_sharding)
        norm_e2 = jnp.linalg.norm(e2, axis=(-2, -1))
        abs_t2 = norm_e2 * (
            0.625 * spec
            + (15.0 / 64.0) * (spec * spec)
            + (9.0 / 64.0) * (spec * spec * spec)
        )
        return corr, ident, abs_t2, jnp.int32(1)

    def _ns_branch(m):
        ident = _make_identity(m)
        safe_target = max(target, eps)
        safe_radius = jnp.where(valid & (radius > safe_target), radius, 0.5)
        counts = jnp.maximum(
            0, jnp.ceil(jnp.log2(jnp.log(safe_target) / jnp.log(safe_radius)))
        ).astype(jnp.int32)
        counts = jnp.where(valid & (radius > safe_target), counts, 0)
        iters = _agree_max_int32(jnp.where(all_valid, jnp.max(counts), jnp.int32(0)), mesh)

        def step(_, state):
            y, z = state
            t = (3.0 * ident - matmul(z, y)) * 0.5
            return matmul(y, t), matmul(t, z)

        _, corr = jax.lax.fori_loop(0, iters, step, (m, ident))
        corr_m = matmul(corr, matmul(m, corr))
        abs_res = jnp.linalg.norm(corr_m - ident, axis=(-2, -1))
        return (
            _matrix_layout(corr, matrix_sharding),
            _matrix_layout(corr_m, matrix_sharding),
            abs_res,
            iters,
        )

    branch_idx = jnp.where(
        (~all_valid) | is_identity | use_taylor1,
        jnp.int32(0),
        jnp.where(use_taylor2, jnp.int32(1), jnp.int32(2)),
    )
    correction, corrected, absolute, iterations = jax.lax.switch(
        branch_idx,
        (_taylor1_branch, _taylor2_branch, _ns_branch),
        metric,
    )
    relative = absolute / ref_scale
    diagnostics = {
        "metric_initial_infinity_norm": radius,
        "metric_inverse_root_iterations": jnp.full(radius.shape, iterations),
        "metric_inverse_root_residual_fro": absolute,
        "metric_inverse_root_residual_relative": relative,
    }
    ok = valid & jnp.isfinite(relative) & (relative <= tolerance)
    if return_corrected:
        return correction, ok, diagnostics, corrected
    return correction, ok, diagnostics



_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2


def _frobenius_by_rows(entry, rows, block=512):
    """sqrt(sum of entry**2) over all rows, one bounded [b, block, R] row block at a time."""
    starts = jnp.arange(-(-int(rows) // block)) * block

    def one(start):
        idx = start + jnp.arange(block)
        valid = idx < rows
        value = entry(jnp.minimum(idx, rows - 1))
        return jnp.sum(jnp.where(valid[None, :, None], value, 0.0) ** 2, axis=(-2, -1))
    return jnp.sqrt(jnp.sum(jax.lax.map(one, starts), axis=0))


def _divided_difference_scale(x, xr, o, orow, d, drow):
    """Uncancelled magnitude of one resolvent-identity Gram entry (W 18).

    G_ab = (Q_a^H O_b - O_a^H Q_b)/(x_b - conj x_a) with unit directions: the
    numerator's two inner products have magnitudes <= |O_a|, |O_b|, so its
    rounding is gamma_n (|O_a| + |O_b|) and the entry's is that over the
    denominator. A confluent entry is the derivative action, <= |D|.
    Rows [b, blk] (xr, orow, drow) against columns [b, R] (x, o, d).
    """
    den = jnp.abs(x[:, None, :] - jnp.conj(xr)[:, :, None])
    mag = jnp.maximum(1.0, jnp.maximum(jnp.abs(xr)[:, :, None], jnp.abs(x)[:, None, :]))
    conf = den <= 8 * jnp.finfo(jnp.float64).eps * mag
    return jnp.where(conf, 0.5 * (drow[:, :, None] + d[:, None, :]),
                     (orow[:, :, None] + o[:, None, :]) / jnp.where(conf, 1.0, den))


def _get_gram_rounding_sharded_fn(mesh, side: int, finite: int):
    key = (mesh_key(mesh), int(side), int(finite))
    fn = _GRAM_ROUNDING_CACHE.get(key)
    if fn is not None:
        return fn
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    world = int(mesh.size)
    py = int(mesh.shape["y"])
    per_rank = -(-int(side) // world)
    blk = min(512, max(1, per_rank))

    def _sharded(sc, x_arr, d_arr, o_arr):
        inf = jnp.arange(side) >= finite
        starts = jnp.arange(-(-per_rank // blk)) * blk
        rank = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
        row0 = rank * per_rank

        def one(start):
            idx = row0 + start + jnp.arange(blk)
            valid = (idx < side) & ((start + jnp.arange(blk)) < per_rank)
            clamped = jnp.minimum(idx, side - 1)
            ri, ci = inf[clamped][None, :, None], inf[None, None, :]
            orow = o_arr[:, clamped]
            finite_block = _divided_difference_scale(
                x_arr, x_arr[:, clamped], o_arr, orow, d_arr, d_arr[:, clamped])
            mixed = jnp.where(ri, o_arr[:, None, :], orow[:, :, None])
            moments = 0.5 * (orow[:, :, None] + o_arr[:, None, :])
            value = jnp.where(ri & ci, moments, jnp.where(ri | ci, mixed, finite_block))
            val = sc[:, clamped][:, :, None] * value * sc[:, None, :]
            return jnp.sum(jnp.where(valid[None, :, None], val, 0.0) ** 2, axis=(-2, -1))

        loc = jnp.sum(jax.lax.map(one, starts), axis=0)
        return jnp.sqrt(ordered_psum(loc, ("x", "y")))

    fn = jax.jit(shard_map(
        _sharded, mesh=mesh, in_specs=(P(), P(), P(), P()),
        out_specs=P(), check_vma=False))
    _GRAM_ROUNDING_CACHE[key] = fn
    return fn


def gram_rounding_floor(scale, rounding, output_norm, *, finite, matrix_sharding=None):
    """Rounding floor of the equilibrated even Gram's spectrum (Weyl bound).

    The exact Gram X^H X is PSD, so a computed eigenvalue below zero is
    rounding. Each entry is a divided difference of sample actions (W 18,
    W 19) whose float64 error is at most gamma_n times its uncancelled
    magnitude Sigma_ab (``_divided_difference_scale``; infinity rows
    Q_inf^H O_b carry |O_b|, the moment block |2 M1 Q_inf|), with
    gamma_n = n u / (1 - n u) for inner products of length n. Equilibration
    scales Sigma by D^-1/2 on both sides, and Weyl's inequality gives
    gamma_min >= -||E||_2 >= -gamma_n ||D^-1/2 Sigma D^-1/2||_F. The
    eigensolver adds R u gamma_max. The floor is therefore relative to the
    cancelled scale of the entries, not to the Gram itself: close supports,
    small diagonals and large outputs raise it; a well-separated pencil
    gets a floor far below the old fixed 1e-7.

    ``scale`` [b,R] is 1/sqrt(diag G) (0 on inert columns); ``rounding`` holds
    ``points`` [b,F] (s, Ry^2), ``derivative_norm`` [b,F] and ``rows`` (n);
    ``output_norm`` [b,R] the column norms of O (infinity columns 2 M1 Q_inf).
    Returns the absolute floor [b] on the equilibrated spectrum, before R u gamma_max.
    """
    side = int(scale.shape[-1])
    n = float(rounding["rows"])
    gamma_n = n * _UNIT_ROUNDOFF / (1 - n * _UNIT_ROUNDOFF)
    pad = ((0, 0), (0, side - finite))
    x = jnp.pad(jnp.asarray(rounding["points"], jnp.complex128), pad)
    d = jnp.pad(jnp.asarray(rounding["derivative_norm"], jnp.float64), pad)
    o = output_norm
    inf = jnp.arange(side) >= finite

    def _entry_rows(sc, x_arr, d_arr, o_arr, idx):
        ri, ci = inf[idx][None, :, None], inf[None, None, :]
        orow = o_arr[:, idx]
        finite_block = _divided_difference_scale(x_arr, x_arr[:, idx], o_arr, orow, d_arr, d_arr[:, idx])
        mixed = jnp.where(ri, o_arr[:, None, :], orow[:, :, None])
        moments = 0.5 * (orow[:, :, None] + o_arr[:, None, :])
        value = jnp.where(ri & ci, moments, jnp.where(ri | ci, mixed, finite_block))
        return sc[:, idx][:, :, None] * value * sc[:, None, :]

    mesh = _face_mesh_for(scale, matrix_sharding)
    if mesh is not None:
        return gamma_n * _get_gram_rounding_sharded_fn(mesh, side, int(finite))(scale, x, d, o)

    return gamma_n * _frobenius_by_rows(lambda idx: _entry_rows(scale, x, d, o, idx), side)


def _multiplet_tied(
    lo, hi, gamma_max, side, *, abs_rel_floor=1.0e-11, abs_floor_cap=None, extra_abs_floor=0.0,
):
    """Whether adjacent ascending eigenvalues ``(lo, hi)`` belong to one multiplet.

    Pairs the direction-selection relative multiplet tolerance with an absolute
    floor ``max(side * u * |gamma_max|, min(max(abs_rel_floor * |gamma_max|,
    extra_abs_floor), abs_floor_cap))`` so conjugate/degenerate pairs split by
    roundoff or measured non-PSD Gram quadrature noise (``max(-gamma_min, 0)``)
    stay closed together (preserving TRIM reciprocity ``W(q) = W(q)^T``), while
    tight callers like ``gram_keep=1e-12`` never swallow legitimate eigenvalues
    between ``thresh`` and ``1e-11 * gamma_max``.
    """
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    rel_tol = float(shared_real_pole_v1_r3b["multiplet_relative_tolerance"])
    non_roundoff = jnp.maximum(float(abs_rel_floor) * jnp.abs(gamma_max), extra_abs_floor)
    if abs_floor_cap is not None:
        non_roundoff = jnp.minimum(non_roundoff, abs_floor_cap)
    abs_floor = jnp.maximum(side * _UNIT_ROUNDOFF * jnp.abs(gamma_max), non_roundoff)
    return jnp.abs(hi - lo) <= jnp.maximum(
        rel_tol * jnp.maximum(jnp.abs(hi), jnp.abs(lo)),
        abs_floor,
    )


def _close_gram_keep(gamma, thresh, scale_max, *, abs_rel_floor=1.0e-11):
    """Threshold ``gamma > thresh`` closed downward over degenerate edge multiplets.

    Prevents a conjugate pair ``(u, conj(u))`` or degenerate multiplet sitting
    across the ``normalized_gram_keep`` cliff from being split in half. If
    closing downward would empty a nonempty raw keep set, the raw threshold
    mask is retained.
    """
    side = int(gamma.shape[-1])
    raw = (gamma > thresh) & (scale_max > 0)
    if side <= 1:
        return raw
    weyl_noise = 8.0 * jnp.maximum(-gamma[:, :1], 0.0)
    tied = _multiplet_tied(
        gamma[:, :-1], gamma[:, 1:], scale_max, side,
        abs_rel_floor=abs_rel_floor,
        extra_abs_floor=weyl_noise,
        abs_floor_cap=1.0e-2 * jnp.abs(thresh),
    )
    chain = jnp.concatenate((~raw[:, :1], (~raw[:, 1:]) | tied), axis=-1)
    closed_drop = jnp.cumprod(chain, axis=-1).astype(jnp.bool_)
    closed = ~closed_drop
    any_kept = jnp.any(closed, axis=-1, keepdims=True)
    return jnp.where(any_kept, closed, raw)


def _within_budget(gamma, budget):
    """The largest ``budget`` entries of each ascending spectrum row (all when None),
    closed downward over the edge multiplet: an entry tied to its neighbour below
    the cut (the direction selection's relative multiplet tolerance, ``R u gamma_max``,
    ``1e-11 * gamma_max``, or the Weyl bound ``8 * max(-gamma_min, 0)`` on the Gram's
    measured non-PSD quadrature noise, capped at ``1e-2`` of the boundary eigenvalue)
    leaves with it. If that would drop the entire retained range, the index cut stays
    and the basis inside that unresolved leading multiplet can depend on the
    solver. K <= budget."""
    side = gamma.shape[-1]
    if budget is None or int(budget) >= side:
        return True
    edge = side - int(budget)
    lo, hi = gamma[:, edge - 1:-1], gamma[:, edge:]
    # Weyl perturbation floor: a Hermitian perturbation E with negative
    # null-space excursion -gamma_min <= ||E||_2 can split a degenerate
    # symmetry multiplet by up to 2 * ||E||_2 >= 2 * |gamma_min| (and
    # -gamma_min only probes E restricted to ker(G), which can understate
    # ||E||_2 by another small factor). Scaling max(-gamma_min, 0) by 8
    # (capped at 1e-2 of the boundary eigenvalue so real spectral gaps are
    # never bridged) keeps unprojected (nosym) multiplets closed identically
    # to little-group Reynolds-projected (IBZ) parents while leaving exact
    # PSD spectra (gamma_min >= 0) unchanged.
    weyl_noise = 8.0 * jnp.maximum(-gamma[:, :1], 0.0)
    tied = _multiplet_tied(
        lo, hi, gamma[:, -1:], side,
        extra_abs_floor=weyl_noise,
        abs_floor_cap=1.0e-2 * jnp.abs(gamma[:, edge:edge + 1]),
    )
    dropped = jnp.sum(jnp.cumprod(tied, axis=-1), axis=-1)
    # One tied run over the whole kept set has no multiplet edge: the index cut stays.
    dropped = jnp.where(dropped < int(budget), dropped, 0)
    return jnp.arange(side)[None, :] >= edge + dropped[:, None]


def _validity_floor(scale, rounding, output_norm, largest, *, gates, matrix_sharding=None):
    """Absolute floor [b] on the equilibrated Gram's smallest eigenvalue.

    Every route has the fixed relative row ``normalized_gram_validity``. With
    the support geometry (``rounding``, the even route) the floor is the larger
    of that and the propagated float64 bound of ``gram_rounding_floor`` plus
    the eigensolver's R u gamma_max (gate row ``gram_rounding_validity``).
    The bound covers forming G from the samples, not the samples' own error:
    it read 8e-13 against a -8.7e-10 computed minimum on the hsuite Na SC
    stage, which the fixed row admits.
    """
    fixed = -gates["normalized_gram_validity"]["threshold"] * jnp.maximum(largest, 0)
    if rounding is None:
        return fixed
    bound = gram_rounding_floor(scale, rounding, output_norm, finite=int(rounding["points"].shape[-1]),
                                matrix_sharding=matrix_sharding)
    factor = float(gates["gram_rounding_validity"]["threshold"]["bound_factor"])
    # The larger of the fixed floor and the computed float64 bound; sample error is not bounded (future work).
    return jnp.maximum(fixed, factor * bound + scale.shape[-1] * _UNIT_ROUNDOFF * jnp.maximum(largest, 0))


def face_ritz_carrier(mesh, keep_budget):
    """Columns of a face pencil's kept span: the pole budget, per-rank tile on the extent ladder.

    The local round solves its kept span on at most ``keep_budget`` columns
    (``reduce_round``); the face solves it on this carrier, so its retained
    metric and Ritz eigensolve run at the budget's side (twice it for the ordered Ritz solve). The keep cut
    retains at most ``keep_budget`` directions, so no kept column is ever cut.
    The per-rank tile sits on ``runtime.padding.ladder_extent`` (a multiple of
    a power of two, at most 12.5 % padding): cuSOLVERMp's block edge is the
    largest divisor of n/p up to 256, and the budget rounded only to the mesh
    can give a prime n/p (Fe 4^3 on 2x2: 778/2 = 389, block 1, and the face
    reduction ran 12x slower). CrI3 24x24 on 8x8: 5991 -> 6144, tile 768.
    No budget (the relaxed tier) gives None: the face solves the whole side.
    """
    import math
    from runtime.padding import ladder_extent
    if keep_budget is None:
        return None
    divisor = math.lcm(int(mesh.shape['x']), int(mesh.shape['y']))
    return divisor * ladder_extent(-(-max(1, int(keep_budget)) // divisor))


def compact_ritz_carrier(
    mesh,
    side: int,
    max_kept: int,
    *,
    keep_budget: int | None = None,
    carrier: int | None = None,
    min_side: int = 1024,
    shrink_threshold: float = 0.875,
) -> int:
    """Mesh-aligned ladder width ``r_keep >= max_kept`` for compacting ``eigh_ritz`` and Stage 2/3.

    Computes the default width ``base`` from ``(side, keep_budget, carrier)`` and
    returns a strictly narrower ladder carrier ``face_ritz_carrier(mesh, max_kept)``
    only when ``base >= min_side`` and ``r_keep <= int(base * shrink_threshold)``,
    avoiding extra compiles when the kept rank is already close to ``base``.
    Always satisfies ``max(1, max_kept) <= r_keep <= base <= side`` and tiles ``mesh``.
    """
    base = int(side)
    if keep_budget is not None:
        if int(keep_budget) < 0:
            raise ValueError("a tangential pole budget must be nonnegative")
        eff_carrier = (
            int(keep_budget) if mesh is None else face_ritz_carrier(mesh, int(keep_budget))
        ) if carrier is None else int(carrier)
        base = min(base, max(1, eff_carrier))
    elif carrier is not None:
        base = min(base, max(1, int(carrier)))
    if base < int(min_side):
        return base
    req = max(1, int(max_kept))
    if req >= base:
        return base
    if mesh is None:
        from runtime.padding import ladder_extent
        cand = ladder_extent(req)
    else:
        cand = face_ritz_carrier(mesh, req)
    cand = min(base, max(req, int(cand)))
    if cand <= int(base * float(shrink_threshold)):
        return cand
    return base


def _multiplet_traces(node, strength, live, *quantities):
    """Sum column norms over contiguous singular multiplets in physical column order."""
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    tolerance = shared_real_pole_v1_r3b["multiplet_relative_tolerance"]
    same = (live[1:] & live[:-1] & (node[1:] == node[:-1]) &
            (abs(strength[1:] - strength[:-1]) <= tolerance*jnp.maximum(strength[1:], strength[:-1])))
    first = jnp.concatenate((jnp.ones(1, jnp.int32), (~same).astype(jnp.int32)))
    group = jnp.cumsum(first) - 1
    return jax.ops.segment_sum(jnp.stack((live, *quantities), axis=-1),
                               group, num_segments=node.size)[group].T


def _pair_average_finite(vec, pair):
    """Average finite ``(2k, 2k+1)`` entries on real-paired complex columns, leaving real/inf untouched."""
    n_fin = int(pair.shape[-1])
    b_dim = int(vec.shape[0])
    fin = vec[:, :n_fin].reshape(b_dim, n_fin // 2, 2)
    p_mask = pair.reshape(b_dim, n_fin // 2, 2)[:, :, 0]
    avg = 0.5 * (fin[:, :, 0] + fin[:, :, 1])
    paired_fin = jnp.where(p_mask[:, :, None], avg[:, :, None], fin).reshape(b_dim, n_fin)
    if int(vec.shape[-1]) == n_fin:
        return paired_fin
    return jnp.concatenate((paired_fin, vec[:, n_fin:]), axis=-1)


def _real_paired_complex_nodes(sigma, omega, pair):
    """Reconstruct alternating ``(s, s*)`` complex nodes for Weyl rounding-floor evaluation."""
    b_dim, n_fin = sigma.shape
    sign = jnp.tile(jnp.asarray([1.0, -1.0], dtype=jnp.float64), n_fin // 2)[None, :]
    imag = jnp.where(pair, omega * sign, 0.0)
    return jax.lax.complex(sigma, imag)


def _real_paired_group_nodes(sigma, omega, pair):
    """Uniform ``sigma + 1j * |omega|`` on each ``(2k, 2k+1)`` pair for contiguous multiplet grouping."""
    imag = jnp.where(pair, jnp.abs(omega), 0.0)
    return jax.lax.complex(sigma, imag)


def _distinct_measured_site_count(measured, *keys):
    """Count distinct measured sites across packed columns (skipping inert gaps)."""
    idx = jnp.arange(measured.size, dtype=jnp.int32)
    last = jax.lax.cummax(jnp.where(measured, idx, -1), axis=0)
    prev = jnp.concatenate((jnp.full((1,), -1, dtype=idx.dtype), last[:-1]))
    prev_c = jnp.maximum(prev, 0)
    first = prev < 0
    for key in keys:
        first = first | (key != key[prev_c])
    return jnp.maximum(1, jnp.sum(measured & first))


def even_density_gram_weights_real_paired(
    sigma, omega, pair, output_panels, active_columns, *,
    q_r=None, q_norm2=None, matrix_sharding=None,
):
    """Precompute ``[b, F]`` float64 pair-row weights for real-paired zero-``H`` ``density_gram=True``."""
    o_f, _ = output_panels
    n_fin = int(o_f.shape[-1])
    b_dim = int(o_f.shape[0])
    if q_norm2 is not None:
        qn2_eff = _pair_average_finite(q_norm2, pair)
    elif q_r is not None:
        qn2_eff = _pair_average_finite(col_norm2(q_r, matrix_sharding=matrix_sharding), pair)
    else:
        qn2_eff = jnp.ones((b_dim, n_fin), dtype=jnp.float64)

    def _one(sig, omg, pr, live_f, qn2):
        # Count distinct complex sites (each pair contributes 2 complex nodes s and s*).
        measured = live_f & pr & (omg != 0.0) & (qn2 > 0.0)
        m_p = measured.reshape(n_fin // 2, 2)[:, 0]
        s_p = sig.reshape(n_fin // 2, 2)[:, 0]
        w_p = omg.reshape(n_fin // 2, 2)[:, 0]
        q_p = qn2.reshape(n_fin // 2, 2)[:, 0]
        n_sites = _distinct_measured_site_count(m_p, s_p, w_p)
        # Complex pencil has count = 2 * n_sites; w_s = 4*omega / (2*n_sites * q_norm2).
        wt_p = jnp.where(m_p, 2.0 * w_p / jnp.where(m_p, n_sites * q_p, 1.0), 0.0)
        return jnp.repeat(wt_p, 2)

    return jax.vmap(_one)(sigma, omega, pair, active_columns[:, :n_fin], qn2_eff)


def _phase_charge_weights(charge, node, live, *, q_norm2=None):
    """Row mask and weights for :func:`_phase_charge_power` (independent of ``G`` and ``H``)."""
    # The positive line acts on unit right singular vectors. Its conjugate
    # acts on WQ (whose squared norm equals ||W.H WQ|| = charge) or conj(Q) (unit norm).
    incident_norm2 = jnp.where(node.imag < 0, charge, 1.) if q_norm2 is None else q_norm2
    measured = live & jnp.isfinite(node) & (node.imag != 0) & (incident_norm2 > 0)
    # Packed per-site panels have a physical prefix and may contain inert columns.
    # Compare with the preceding measured row, skipping any intervening padding.
    count = _distinct_measured_site_count(measured, node)
    weight = jnp.where(measured, 4 * node.imag / jnp.where(measured, incident_norm2, 1.), 0.) / count
    return measured, weight


def even_density_gram_weights(points, output_panels, active_columns, *, q_norm2=None):
    """Precompute ``[b, F]`` float64 row weights for zero-``H`` ``density_gram=True`` assembly."""
    n_fin = int(points.shape[-1])
    side = int(active_columns.shape[-1])
    pts_full = jnp.pad(points, ((0, 0), (0, side - n_fin)), constant_values=jnp.inf)

    def _one(charge, node, live, qn2):
        _, w = _phase_charge_weights(charge, node, live, q_norm2=qn2)
        return w[:n_fin]

    if q_norm2 is None:
        o_f, m1qi = output_panels
        output_norm = jnp.concatenate((jnp.linalg.norm(o_f, axis=-2), jnp.linalg.norm(2.0 * m1qi, axis=-2)), axis=-1)
        return jax.vmap(lambda c, n, l: _one(c, n, l, None))(output_norm, pts_full, active_columns)
    # With the incident norms given, the weights read no output.
    qn2_full = jnp.pad(q_norm2, ((0, 0), (0, side - n_fin)), constant_values=1.0)
    return jax.vmap(partial(_one, None))(pts_full, active_columns, qn2_full)


def _phase_charge_power(gram, hamiltonian, charge, node, live, *, phase_terms=None, q_norm2=None):
    """Squared output of a Hermite state after each measured resolvent phase (W 8.2).

    One parent: G=X.H X and H=X.H T X [R,R] in the local or face layout,
    charge=||CX_j||, node=s_j in Ry², and live [R]. At a complex node a the
    measured incident Q rows are orthogonal. Replacing their output by
    Q.H C (T-a)/(T-conj(a)) X changes the squared norm for each row i by
    4 Im(a) Im(G_ij conj(H_ij)) / ||Q_i||². Average by sites, not columns.
    When ``phase_terms=(im_re, re_im)`` is supplied, skips reading ``gram``/``hamiltonian``.
    """
    if phase_terms is not None:
        im_re, re_im = phase_terms
    else:
        measured, weight = _phase_charge_weights(charge, node, live, q_norm2=q_norm2)
        # Two row contractions of the existing G and H. Each face reduces along
        # its sharded row axis; no additional matrix product or excitation basis.
        def contract(left, right):
            return jnp.sum(jnp.where(measured[:, None], weight[:, None] * left * right, 0.), axis=0)
        im_re = contract(gram.imag, hamiltonian.real)
        re_im = contract(gram.real, hamiltonian.imag)
    power = charge**2 + (im_re - re_im)
    # Only a rounding-sized negative squared norm can be zeroed. Larger defects
    # propagate to the existing native Gram-validity check.
    tolerance = 32 * jnp.finfo(power.dtype).eps * node.size * (charge**2 + abs(im_re) + abs(re_im))
    return jnp.where(live, jnp.where(power >= -tolerance, jnp.maximum(0., power), jnp.nan), 0.)


def _density_gram_scale(gram, hamiltonian, diagonal, output_norm, points, active, *,
                        phase_terms=None, q_norm2=None):
    """Reciprocal Hermite column scales from the phase-averaged charge (W 8.2).

    G,H [b,R,R] remain in the pencil layout (or None when ``phase_terms`` is supplied).
    The [b,R] scales are constant within each measured singular multiplet, with total Gram
    trace equal to the number of active columns. Finite points [b,F] omit the infinity block.
    """
    side = diagonal.shape[-1]
    points = jnp.pad(points, ((0, 0), (0, side - points.shape[-1])), constant_values=jnp.inf)

    def _finish(observed, norm2, charge, node, live, qn2):
        if qn2 is None:
            singular = jnp.where(node.imag < 0, jnp.sqrt(charge), charge)
        else:
            singular = charge / jnp.sqrt(jnp.where(qn2 > 0, qn2, 1.0))
        count, trace, strength = _multiplet_traces(node, singular, live, norm2, observed)
        safe = jnp.where(trace > 0, trace, 1.)
        unit_scale = jnp.sqrt(count) / jnp.sqrt(safe)
        weight = jnp.where(live, strength / safe, 0.)
        mean = jnp.sum(weight * norm2 * unit_scale**2) / jnp.maximum(1, live.sum())
        relative = weight / jnp.where(mean == 0., 1., mean)
        return unit_scale * jnp.sqrt(jnp.where(mean == 0., 1., relative))

    if phase_terms is not None:
        im_re_all, re_im_all = phase_terms
        if q_norm2 is None:
            return jax.vmap(
                lambda im_r, re_i, n2, ch, nd, lv: _finish(
                    _phase_charge_power(None, None, ch, nd, lv, phase_terms=(im_r, re_i)),
                    n2, ch, nd, lv, None,
                )
            )(im_re_all, re_im_all, diagonal, output_norm, points, active)
        qn2_full = jnp.pad(q_norm2, ((0, 0), (0, side - q_norm2.shape[-1])), constant_values=1.0)
        return jax.vmap(
            lambda im_r, re_i, n2, ch, nd, lv, qn2: _finish(
                _phase_charge_power(None, None, ch, nd, lv, phase_terms=(im_r, re_i), q_norm2=qn2),
                n2, ch, nd, lv, qn2,
            )
        )(im_re_all, re_im_all, diagonal, output_norm, points, active, qn2_full)

    if q_norm2 is None:
        def parent(g, h, norm2, charge, node, live):
            observed = _phase_charge_power(g, h, charge, node, live)
            return _finish(observed, norm2, charge, node, live, None)

        return jax.vmap(parent)(gram, hamiltonian, diagonal, output_norm, points, active)

    qn2_full = jnp.pad(q_norm2, ((0, 0), (0, side - q_norm2.shape[-1])), constant_values=1.0)

    def parent_q(g, h, norm2, charge, node, live, qn2):
        observed = _phase_charge_power(g, h, charge, node, live, q_norm2=qn2)
        return _finish(observed, norm2, charge, node, live, qn2)

    return jax.vmap(parent_q)(gram, hamiltonian, diagonal, output_norm, points, active, qn2_full)


def _pencil_part(a, axis, sizes, tiled, matrix_sharding):
    """The finite and the infinity block (``sizes``) of ``a`` along a pencil axis: every rank's own rows
    or columns in the tile-interleaved order, a redistribution in the plain one."""
    n_fin, r_inf = sizes
    if not r_inf:
        return a, None
    if tiled:
        return tile_split(a, (n_fin, r_inf), axis, matrix_sharding)
    cut = (lambda x, *at: x[(slice(None), slice(*at))]) if axis == -2 else (lambda x, *at: x[..., slice(*at)])
    return tuple(_matrix_layout(cut(a, *at), matrix_sharding) for at in ((None, n_fin), (n_fin, None)))


def _pencil_vectors(v, sizes, tiled, matrix_sharding):
    return (split_vectors(v, sizes, tile_count(matrix_sharding)) if tiled
            else (v[:, :sizes[0]], v[:, sizes[0]:]))


def _implicit_h_outputs(z, o_z, stage, *, matmul, matrix_sharding=None, tiled=False):
    """The n-row factors of ``Z_s^H H Z_s``: ``O^ Z`` with its infinity part doubled, ``Q Z_s`` and
    ``2 (Q_inf Z_s)^H M3 Q_inf Z_s`` (0 without an infinity block)."""
    scale, output_eq, q_f = stage["scale"], stage["output_eq"], stage["q_f"]
    sizes = (int(q_f.shape[-1]), int(z.shape[-2]) - int(q_f.shape[-1]))
    part = partial(_pencil_part, sizes=sizes, tiled=tiled, matrix_sharding=matrix_sharding)
    z_f, z_i = part(z, -2)
    scale_f, scale_i = _pencil_vectors(scale, sizes, tiled, matrix_sharding)
    q_f_z = _matrix_layout(matmul(q_f, _matrix_layout(z_f * scale_f[:, :, None], matrix_sharding)), matrix_sharding)
    if not sizes[1]:
        return o_z, q_f_z, 0.0
    z_si = _matrix_layout(z_i * scale_i[:, :, None], matrix_sharding)
    lhs_o = _matrix_layout(o_z + matmul(part(output_eq, -1)[1], z_i), matrix_sharding)
    qi_z = _matrix_layout(matmul(stage["qi"], z_si), matrix_sharding)
    m3qi_z = _matrix_layout(matmul(stage["m3qi"], z_si), matrix_sharding)
    return lhs_o, q_f_z, _matrix_layout(2.0 * matmul(qi_z, m3qi_z, transa="C"), matrix_sharding)


def _implicit_h_factors(gz, z, stage, *, matmul, matrix_sharding=None, tiled=False):
    """The pencil-row factors of ``Z_s^H H Z_s``: ``G Z`` with its infinity columns doubled, and ``D_s Z``
    on the finite rows, for ``D_s = diag(h_points)`` or the block-2x2 ``S_R(h_sigma, h_omega, h_pair)``
    of real-paired states. In the tile-interleaved order both keep all rows, and ``D_s Z`` is zero on
    the infinity ones: cutting them off would copy ``z`` and ``gz``."""
    scale, g_inf, h_pair = stage["scale"], stage.get("g_inf"), stage.get("h_pair")
    n_fin = int(stage["q_f"].shape[-1])
    sizes = (n_fin, int(z.shape[-2]) - n_fin)
    part = partial(_pencil_part, sizes=sizes, tiled=tiled, matrix_sharding=matrix_sharding)
    whole = tiled and sizes[1] > 0
    scale_f, scale_i = _pencil_vectors(scale, sizes, tiled, matrix_sharding)
    live = scale_f > 0
    if h_pair is not None:
        nodes = (jnp.where(live, stage["h_sigma"], 0.0), jnp.where(live, stage["h_omega"], 0.0), h_pair)
        shift = _apply_real_shift_left_tile
    else:
        nodes = (jnp.where(live, stage["h_points"], jnp.zeros((), dtype=stage["h_points"].dtype)),)
        shift = lambda t, s: t * s[:, :, None]
    lhs = gz if whole else part(gz, -2)[0]
    if sizes[1]:
        z_si = _matrix_layout(part(z, -2)[1] * scale_i[:, :, None], matrix_sharding)
        # The scale sits on the narrow factor.
        g_f_inf = scale[:, :, None] * g_inf if whole else scale_f[:, :, None] * part(g_inf, -2)[0]
        lhs = _matrix_layout(lhs + matmul(g_f_inf, z_si), matrix_sharding)
    if whole:
        ds_z = on_tiles(lambda t, *s: jnp.pad(shift(t[:, :s[0].shape[-1]], *s),
                                              ((0, 0), (0, t.shape[1] - s[0].shape[-1]), (0, 0))),
                        matrix_sharding, (z,), rows=nodes)
    elif matrix_sharding is None or h_pair is None:
        ds_z = _matrix_layout(shift(part(z, -2)[0], *nodes), matrix_sharding)
    else:
        ds_z = _matrix_layout(apply_real_shift_left(part(z, -2)[0], *nodes, matrix_sharding=matrix_sharding),
                              matrix_sharding)
    return lhs, ds_z


def _implicit_h_matrix(factors, outputs, *, matmul, matrix_sharding=None):
    """``H_Z = Z_s^H H Z_s`` from :func:`_implicit_h_factors` and :func:`_implicit_h_outputs`, without
    the R x R matrix ``H``. ``scale`` commutes with the shift, so ``G_eq Z = S (G Z_s)`` needs no
    division by it."""
    (lhs_g, ds_z), (lhs_o, q_f_z, term_ii) = factors, outputs
    h_z = matmul(lhs_g, ds_z, transa="C") - matmul(lhs_o, q_f_z, transa="C") + term_ii
    mesh = None if matrix_sharding is None else matrix_sharding.mesh
    return _matrix_layout(hermitian_part(h_z, mesh=mesh), matrix_sharding)


def reduce_tangential_pencil(pencil, active_columns, *, eigh, matmul, gates, keep_budget=None,
                              rounding=None, matrix_sharding=None, carrier=None, density_gram=False,
                              compact_width=None):
    """Equilibrate the Gram matrix and compute its corrected Ritz model.

    Parameters
    ----------
    pencil : tuple
        G/H [b,R,R] and O [b,n,R], complex128 face tiles. G=X.H X,
        H=X.H T X, O=b_exact X. R includes inert mesh-padding columns.
    active_columns : array
        [b,R] boolean replicated mask; only declared padding is inactive.
    eigh : callable
        The common service Plan.batched Hermitian eigensolve, returning
        replicated eigenvalues and face-tiled column eigenvectors.
    matmul : callable
        Resolved service GEMM with adjoint support.
    gates : mapping
        Canonical ``shared_real_pole_gates_v1_r3b`` table from the input owner.
    keep_budget : int, optional
        The recipe's pole budget: at most this many equilibrated-Gram
        directions survive the keep cut, the largest first. The Ritz step
        then acts on that subspace, so K <= keep_budget.
    rounding : mapping, optional
        ``points`` [b,F] (s), ``derivative_norm`` [b,F] and ``rows`` (n) of the
        finite columns, for the Gram validity floor (``gram_rounding_floor``).
        Without it (direct unit calls) the floor is the legacy fixed row.
    matrix_sharding : NamedSharding, optional
        P(None, 'x', 'y') for a face pencil. The local round owns whole matrices.
    carrier : int, optional
        Static retained width K, capped at R. A budgeted local solve defaults
        to the budget, a face to ``face_ritz_carrier``. One inert column (one
        face tile per rank) suffices for a zero budget.

    Returns
    -------
    model : tuple
        b [parent,n,K], poles2 [parent,K], active [parent,K]. Inactive poles use 1 Ry**2.
        Columns have not yet been compacted into the active prefix.
    diagnostics : mapping
        Device-resident predicates and scalars. Caller evaluates all ranks'
        reductions before formatting and refuses failed predicates.
    coefficients : array
        [b,R,K] physical Ritz coefficient map Y, including equilibration and
        rotation: b=O_original Y and Y.H G_original Y=diag(active).
        Returned for retained-space diagnostics, never a frozen SC basis.
    """
    g, h, output = pencil
    implicit_h = isinstance(h, dict) and bool(h.get("_implicit_h", False))
    mesh = _face_mesh_for(g, matrix_sharding)
    if mesh is not None and int(g.shape[0]) >= 1 and compact_width is None and not implicit_h:
        plan = _local_batch_plan(eigh, mesh)
        if plan is not None:
            px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
            nb, side, n_out = int(g.shape[0]), int(g.shape[-1]), int(output.shape[-2])
            local_carrier = side if (keep_budget is not None and carrier is None) else carrier
            w_out = (min(side, max(1, int(keep_budget if local_carrier is None else local_carrier)))
                     if keep_budget is not None else side)
            if side % px == 0 and side % py == 0 and n_out % px == 0 and w_out % py == 0:
                ranks = px * py
                share = -(-nb // ranks)
                item = int(g.dtype.itemsize)
                ws = share * (10 * side * side + 4 * n_out * side) * item + (32 << 20)
                if _local_batch_underfilled(nb, ranks):
                    admitted = False
                    reason = (
                        f"batch_reshard underfilled at P={ranks}: "
                        f"nb={nb} < {max(1, ranks // 4)}"
                    )
                else:
                    admitted, reason = plan.admits_local_batch(ws, nb=nb, n=side, dtype=g.dtype)
                Plan.record_routing_decision(
                    stage="spole.gram_reduction",
                    op="even_ritz",
                    shape=f"({nb}, {side}, {side}) {g.dtype}",
                    workspace_bytes=ws,
                    room_bytes=plan.budget_bytes,
                    route="local-batch" if admitted else "distributed-face",
                    reason=reason,
                    platform=mesh_platform(mesh),
                )
                if admitted:
                    return _reduce_even_local_batch(
                        pencil, active_columns, mesh=mesh, gates=gates,
                        keep_budget=keep_budget, rounding=rounding,
                        local_carrier=local_carrier,
                        density_gram=density_gram,
                    )
    stage = even_members(
        pencil, active_columns, rounding=rounding,
        matrix_sharding=matrix_sharding, density_gram=density_gram,
    )
    # Checked on the columns the keep cut below can retain (check what you use).
    gamma, u = eigh(hermitian_part(stage["g_eq"]), cut=gates["normalized_gram_keep"]["threshold"])
    kept = even_keep_stage(
        stage, gamma, u, matmul=matmul, gates=gates, keep_budget=keep_budget,
        matrix_sharding=matrix_sharding, carrier=carrier,
        compact_width=compact_width, return_z=True,
    )
    scale, output_eq = stage["scale"], stage["output_eq"]
    del stage, gamma, u
    poles, rotation = eigh(kept["t"])
    # A silent solver failure is refused by name (gate below), not as a zero-Ritz weight.
    ritz_eigh_finite = (
        kept["gram_eigh_finite"]
        & jnp.all(jnp.isfinite(poles), axis=-1)
        & jnp.all(jnp.isfinite(rotation), axis=(-2, -1))
    )
    width = int(poles.shape[-1])
    active = jnp.arange(width)[None, :] >= width - kept["count"][:, None]
    coefficients = matmul(kept["z"], rotation) * active[:, None, :]
    if kept["o_z"] is not None:
        b = matmul(kept["o_z"], rotation * active[:, None, :]) * active[:, None, :]
    else:
        b = matmul(output_eq, coefficients) * active[:, None, :]
    poles = jnp.where(active, poles, 1.0)
    diagnostics = _even_reduction_diagnostics(kept, ritz_eigh_finite)
    # Undo equilibration in the coefficient map used by retained-space checks.
    return (b, poles, active), diagnostics, scale[:, :, None] * coefficients


def _even_reduction_diagnostics(stage, ritz_eigh_finite):
    """Assemble the canonical TRS-even reduction diagnostics dictionary from Stage-2 state."""
    diag = {k[2:]: v for k, v in stage.items() if k.startswith("m_")}
    diag.update({
        "gram_diagonal_positive": stage["diagonal_ok"],
        "gram_valid": stage["gram_ok"],
        "gram_min_relative": stage["ratio"],
        "gram_floor_relative": stage["gram_floor_relative"],
        "gram_spectrum_relative": stage["gram_spectrum_relative"],
        "retained_rank": stage["count"],
        "gram_condition": stage["gram_condition"],
        "retained_metric_positive": stage["metric_ok"],
        "retained_metric_relative": stage["retained_metric_relative"],
        "ritz_eigh_finite": ritz_eigh_finite,
    })
    return diag


def even_scales(diagonal, output_norm, active_columns, h=None, *, rounding=None, matrix_sharding=None,
                density_gram=False, density_scale=None):
    """Equilibration of the even Gram matrix from replicated vectors: ``(scale, diagonal_ok, rounding_bound)``.

    ``diagonal`` and ``output_norm`` [b,R] are diag G and the column norms of O (None when neither
    ``rounding`` nor ``density_gram`` asks for them), in the pencil's logical order, finite columns
    first. ``h`` is the implicit-``H`` metadata (nodes, ``phase_terms`` and ``q_norm2``), or None for a
    materialized ``H``, whose ``density_gram`` scale the caller supplies as
    ``density_scale(diagonal, output_norm)``.
    """
    h_pair = h["pair"] if h is not None and h.get("_real_paired", False) else None
    if h_pair is not None:
        diagonal = _pair_average_finite(diagonal, h_pair)
        if output_norm is not None:
            output_norm = jnp.sqrt(_pair_average_finite(output_norm ** 2, h_pair))
    diagonal_ok = jnp.all(jnp.where(active_columns,
                                    jnp.isfinite(diagonal) & (diagonal > 0),
                                    diagonal == 0), axis=-1)
    scale = jnp.where(active_columns,
                      1 / jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1)), 0)
    if density_gram and h is None:
        scale = density_scale(diagonal, output_norm)
    elif density_gram:
        qn2 = h.get("q_norm2")
        if qn2 is None and "q_f" in h:
            qn2 = col_norm2(h["q_f"], matrix_sharding=matrix_sharding)
        phase_terms, nodes = h["phase_terms"], None if h_pair is not None else rounding["points"]
        if h_pair is not None:
            phase_terms = tuple(_pair_average_finite(t, h_pair) for t in phase_terms)
            qn2 = _pair_average_finite(qn2, h_pair)
            nodes = _real_paired_group_nodes(h["sigma"], h["omega"], h_pair)
        scale = _density_gram_scale(None, None, diagonal, output_norm, nodes, active_columns,
                                    phase_terms=phase_terms, q_norm2=qn2)
    if h_pair is not None and rounding is not None:
        d_norm2 = jnp.asarray(rounding["derivative_norm"], jnp.float64) ** 2
        rounding = dict(points=_real_paired_complex_nodes(h["sigma"], h["omega"], h_pair),
                        derivative_norm=jnp.sqrt(_pair_average_finite(d_norm2, h_pair)),
                        rows=rounding["rows"])
    bound = None if rounding is None else gram_rounding_floor(
        scale, rounding, output_norm, finite=int(rounding["points"].shape[-1]), matrix_sharding=matrix_sharding)
    return scale, diagonal_ok, bound


def even_members(pencil, active_columns, *, rounding=None, matrix_sharding=None,
                 density_gram=False, r_inf=0):
    """Stage 1 (TRS-even): equilibrate (G, H, O); ``g_eq`` goes to the first eigh.

    When ``pencil[1]`` is an implicit-``H`` metadata dict from
    ``assemble_tangential_pencil(..., need_h=False)`` or
    ``assemble_tangential_pencil_real_paired(..., need_h=False)``, ``h_eq`` is never
    allocated; only the narrow panels are forwarded to :func:`even_keep_stage`.
    """
    g, h, output = pencil
    implicit_h = isinstance(h, dict) and bool(h.get("_implicit_h", False))
    real_paired = implicit_h and bool(h.get("_real_paired", False))
    output_norm = None if (rounding is None and not density_gram) else jnp.linalg.norm(output, axis=-2)
    scale, diagonal_ok, rounding_bound = even_scales(
        _face_diagonal_real(g, matrix_sharding), output_norm, active_columns, h if implicit_h else None,
        rounding=rounding, matrix_sharding=matrix_sharding, density_gram=density_gram,
        density_scale=lambda diagonal, norm: _density_gram_scale(
            g, h, diagonal, norm, rounding["points"], active_columns, q_norm2=rounding.get("q_norm2")))
    out = dict(
        g_eq=_matrix_layout(scale[:, :, None] * g * scale[:, None, :], matrix_sharding),
        output_eq=_matrix_layout(output * scale[:, None, :], matrix_sharding),
        scale=scale,
        diagonal_ok=diagonal_ok,
        rounding_bound=rounding_bound,
    )
    eff_r_inf = int(r_inf)
    if implicit_h:
        out["q_f"] = _matrix_layout(h["q_f"], matrix_sharding)
        if real_paired:
            out["h_sigma"] = h["sigma"]
            out["h_omega"] = h["omega"]
            out["h_pair"] = h["pair"]
        else:
            out["h_points"] = h["points"]
        eff_r_inf = max(eff_r_inf, int(g.shape[-1]) - int(h["q_f"].shape[-1]))
        if eff_r_inf > 0:
            out["qi"] = _matrix_layout(h["qi"], matrix_sharding)
            out["m3qi"] = _matrix_layout(h["m3qi"], matrix_sharding)
    else:
        out["h_eq"] = _matrix_layout(scale[:, :, None] * h * scale[:, None, :], matrix_sharding)
    if eff_r_inf > 0:
        out["g_inf"] = _matrix_layout(g[..., -eff_r_inf:], matrix_sharding)
    return out


def _gram_keep_mask(gamma, *, gates, keep_budget=None):
    """[b,R] bool: the equilibrated-Gram directions above the keep cut and within the pole budget."""
    largest = gamma[:, -1:]
    return _close_gram_keep(gamma, gates["normalized_gram_keep"]["threshold"] * largest, largest
                            ) & _within_budget(gamma, keep_budget)


def _kept_directions(u, gamma, keep, width, matrix_sharding=None):
    """``Z = U_K gamma_K^-1/2`` [b,R,width] on the last ``width`` columns of ``u``, zero where not kept."""
    kept, values = keep[:, -width:], gamma[:, -width:]
    return _matrix_layout(u[..., -width:] * (kept / jnp.sqrt(jnp.where(kept, values, 1)))[:, None, :],
                          matrix_sharding)


def even_gram_action(g_eq, gamma, u, *, matmul, gates, keep_budget=None, width, matrix_sharding=None):
    """``G Z`` [b,R,width] for :func:`even_keep_stage`'s directions: all that stage reads of G, so a caller
    that forms it first can release G before the rest."""
    keep = _gram_keep_mask(gamma, gates=gates, keep_budget=keep_budget)
    return _matrix_layout(matmul(g_eq, _kept_directions(u, gamma, keep, int(width), matrix_sharding)),
                          matrix_sharding)


def even_keep_stage(stage, gamma, u, *, matmul, gates, keep_budget=None,
                    matrix_sharding=None, carrier=None, compact_width=None,
                    return_z: bool = False, tiled: bool = False):
    """Stage 2 (TRS-even): normalized-Gram keep cut, metric correction, and Ritz matrix ``t``:
    :func:`even_kept_basis`, then :func:`even_project_stage`."""
    basis = even_kept_basis(stage, gamma, u, matmul=matmul, gates=gates, keep_budget=keep_budget,
                            matrix_sharding=matrix_sharding, carrier=carrier, compact_width=compact_width)
    del u
    return even_project_stage(stage, basis, matmul=matmul, matrix_sharding=matrix_sharding,
                              return_z=return_z, tiled=tiled)


def even_kept_basis(stage, gamma, u, *, matmul, gates, keep_budget=None, matrix_sharding=None,
                    carrier=None, compact_width=None):
    """The G-orthonormal basis ``z`` of the kept Gram directions and ``gz = G z`` (first half of Stage 2).

    ``u`` holds the eigenvectors of at least the largest ``width`` values of ``gamma`` in its last
    columns. A caller that has released ``g_eq`` gives ``stage["gu"]``, G on those columns, or
    ``stage["gz0"]``, :func:`even_gram_action`. Of the pencil only ``g_eq`` is read, so a caller short
    of memory can run this half beside parked panels and drop ``u`` and ``gu`` before the second.
    """
    has_h_eq = "h_eq" in stage
    gram_eigh_finite = jnp.all(jnp.isfinite(gamma), axis=-1) & jnp.all(jnp.isfinite(u), axis=(-2, -1))
    largest = gamma[:, -1]
    ratio = gamma[:, 0] / jnp.where(largest > 0, largest, 1)
    side = int(gamma.shape[-1])
    fixed = -gates["normalized_gram_validity"]["threshold"] * jnp.maximum(largest, 0)
    rb = stage.get("rounding_bound")
    if rb is None:
        floor = fixed
    else:
        factor = float(gates["gram_rounding_validity"]["threshold"]["bound_factor"])
        floor = jnp.maximum(fixed, factor * rb + side * _UNIT_ROUNDOFF * jnp.maximum(largest, 0))
    gram_ok = ((largest > 0) & jnp.all(jnp.isfinite(gamma), axis=-1)
               & (gamma[:, 0] >= -floor))
    keep = _gram_keep_mask(gamma, gates=gates, keep_budget=keep_budget)
    count = jnp.sum(keep, axis=-1, dtype=jnp.int64)
    width = side
    if keep_budget is not None:
        if int(keep_budget) < 0:
            raise ValueError("a tangential pole budget must be nonnegative")
        if carrier is None:
            carrier = (keep_budget if matrix_sharding is None else
                       face_ritz_carrier(matrix_sharding.mesh, keep_budget))
        width = min(side, max(1, int(carrier)))
        if width < min(side, int(keep_budget)):
            raise ValueError("the reciprocal Ritz carrier must hold the full pole budget")
    if compact_width is not None:
        cw = min(width, max(1, int(compact_width)))
        if not isinstance(count, jax.core.Tracer) and int(jnp.max(count)) > cw:
            raise ValueError(
                f"GATE tangential_compact_width: got: compact_width={cw} < max retained_rank={int(jnp.max(count))}; "
                "want: compact_width >= max(count); why: never truncate kept Gram directions"
            )
        width = cw
    no_lost_kept = jnp.ones(count.shape, dtype=bool) if width == side else (~jnp.any(keep[:, :-width], axis=-1))
    kept = keep[:, -width:]
    z = _kept_directions(u, gamma, keep, width, matrix_sharding)
    del u
    if "gu" in stage:
        gz0 = _kept_directions(stage["gu"], gamma, keep, width, matrix_sharding)
    else:
        gz0 = stage["gz0"] if "gz0" in stage else matmul(stage["g_eq"], z)
    metric = matmul(z, gz0, transa="C")
    null_identity = diagonal_like(~kept, metric)
    correction, metric_ok, metric_diagnostics, corrected_metric = _metric_inverse_root(
        hermitian_part(metric) + null_identity, matmul=matmul, matrix_sharding=matrix_sharding,
        tolerance=gates["retained_subspace_moments"]["threshold"], reference_side=side,
        return_corrected=True)
    metric_ok = metric_ok & no_lost_kept
    z = matmul(z, correction) * kept[:, None, :]
    metric = _matrix_layout(
        (corrected_metric - null_identity) * kept[:, :, None] * kept[:, None, :],
        matrix_sharding,
    )
    del corrected_metric
    wanted_metric = diagonal_like(kept, metric)
    retained_metric_relative = (
        jnp.maximum(
            jnp.linalg.norm(metric - wanted_metric, axis=(-2, -1)),
            metric_diagnostics["metric_inverse_root_residual_fro"],
        )
        / jnp.sqrt(jnp.maximum(count, 1))
    )
    basis = dict(z=z, metric=metric, kept=kept, scalars=dict(
        gram_eigh_finite=gram_eigh_finite, gram_ok=gram_ok, ratio=ratio,
        gram_floor_relative=floor / jnp.where(largest > 0, largest, 1),
        gram_spectrum_relative=gamma / jnp.where(largest > 0, largest, 1)[:, None],
        count=count,
        gram_condition=largest / jnp.min(jnp.where(keep, gamma, jnp.inf), axis=-1),
        metric_ok=metric_ok,
        retained_metric_relative=retained_metric_relative,
        **{"m_" + k: v for k, v in metric_diagnostics.items()}))
    if not has_h_eq:
        basis["gz"] = _matrix_layout(matmul(gz0, correction) * kept[:, None, :], matrix_sharding)
    return basis


def even_project_stage(stage, basis, *, matmul, matrix_sharding=None, return_z: bool = False, tiled: bool = False):
    """The Ritz matrix ``t`` and the outputs on the basis of :func:`even_kept_basis` (second half of Stage 2).

    ``tiled``: the pencil axes are in the tile-interleaved order of [finite | infinity]. The face runs
    the same steps as programs of their own (``tangential_execution.face_even_project``).
    """
    z, kw = basis["z"], dict(matmul=matmul, matrix_sharding=matrix_sharding)
    if "h_eq" in stage:
        outputs = dict(o_z=None if return_z else _matrix_layout(matmul(stage["output_eq"], z), matrix_sharding),
                       **_infinity_overlap(stage, z, **kw))
        h_z = matmul(z, matmul(stage["h_eq"], z), transa="C")
        t_phys = hermitian_part(h_z)
    else:
        outputs = even_projected_outputs(stage, z, tiled=tiled, **kw)
        t_phys = h_z = _implicit_h_matrix(_implicit_h_factors(basis["gz"], z, stage, tiled=tiled, **kw),
                                          outputs.pop("h_outputs"), **kw)
    if return_z:
        outputs.pop("z_g_inf", None)
        outputs["z"] = z
    return even_ritz_stage(stage, {k: basis[k] for k in ("metric", "kept", "scalars")}, outputs, h_z, t_phys,
                           matrix_sharding=matrix_sharding)


def even_projected_outputs(stage, z, *, matmul, matrix_sharding=None, tiled=False):
    """Everything of the projection that reads ``z`` and has n, K or fewer rows: ``o_z = O^ Z``, the
    overlap with the infinity columns, and ``h_outputs`` (:func:`_implicit_h_outputs`)."""
    kw = dict(matmul=matmul, matrix_sharding=matrix_sharding)
    o_z = _matrix_layout(matmul(stage["output_eq"], z), matrix_sharding)
    return dict(o_z=o_z, h_outputs=_implicit_h_outputs(z, o_z, stage, tiled=tiled, **kw),
                **_infinity_overlap(stage, z, **kw))


def _infinity_overlap(stage, z, *, matmul, matrix_sharding=None):
    """``z_g_inf`` = Z_s^H G[:, inf], from which the output stage certifies the retained moments."""
    if "g_inf" not in stage:
        return {}
    # The scale sits on the narrow factor: no scaled copy of z.
    return dict(z_g_inf=_matrix_layout(matmul(z, stage["scale"][:, :, None] * stage["g_inf"], transa="C"),
                                       matrix_sharding))


def even_ritz_stage(stage, basis, outputs, h_z, t_phys=None, *, matrix_sharding=None):
    """The Ritz matrix ``t`` of ``h_z``, sentinels on the columns that hold no direction, with what the
    output stage reads."""
    metric, kept = basis["metric"], basis["kept"]
    side, width = int(stage["scale"].shape[-1]), int(kept.shape[-1])
    t_phys = h_z if t_phys is None else t_phys
    sentinel = -(jnp.linalg.norm(t_phys, axis=(-2, -1)) + 1)
    spread = 1 + jnp.arange(side - width, side, dtype=sentinel.dtype) / side
    t = _matrix_layout(t_phys + diagonal_like(~kept, metric) * (sentinel[:, None] * spread[None, :])[:, None, :],
                       matrix_sharding)
    return dict(t=t, metric=_matrix_layout(metric, matrix_sharding), h_z=_matrix_layout(h_z, matrix_sharding),
                diagonal_ok=stage["diagonal_ok"], **outputs, **basis["scalars"])


def even_output_stage(stage, poles, rotation, *, matmul, gates, matrix_sharding=None):
    """Stage 3 (TRS-even): Ritz model, zero policy, Z-projected retained moments, and sorted columns."""
    from gw.tangential_gates import apply_tangential_zero_policy, sort_tangential_columns

    o_z, metric, h_z = stage["o_z"], stage["metric"], stage["h_z"]
    count = stage["count"]
    width = int(poles.shape[-1])
    ritz_eigh_finite = (stage["gram_eigh_finite"] & jnp.all(jnp.isfinite(poles), axis=-1)
                        & jnp.all(jnp.isfinite(rotation), axis=(-2, -1)))
    active = jnp.arange(width)[None, :] >= width - count[:, None]
    b = matmul(o_z, rotation * active[:, None, :]) * active[:, None, :]
    poles = jnp.where(active, poles, 1.0)
    model = (b, poles, active)
    reduction = _even_reduction_diagnostics(stage, ritz_eigh_finite)
    model, zero = apply_tangential_zero_policy(model, gates=gates)
    retained = {}
    if "z_g_inf" in stage:
        _, poles_z, active_z = model
        rot_act = rotation * active_z[:, None, :]
        a = matmul(rot_act, stage["z_g_inf"], transa="C")
        u_proj = matmul(rot_act, a)
        for name, operator, weight in (("M1", metric, jnp.ones_like(poles_z)), ("M3", h_z, poles_z)):
            exact = matmul(u_proj, matmul(operator, u_proj), transa="C") / 2
            reconstructed = matmul(a, a * weight[:, :, None], transa="C") / 2
            norm = jnp.linalg.norm(exact, axis=(-2, -1))
            defect = jnp.linalg.norm(reconstructed - exact, axis=(-2, -1))
            retained[name] = jnp.where(norm > 0, defect / jnp.where(norm > 0, norm, 1),
                                       jnp.where(defect == 0, 0, jnp.inf))
    model, permutation = sort_tangential_columns(model, matrix_sharding=matrix_sharding)
    return model, (), (reduction, zero, retained, permutation)


ORIENTATION_PAIR_REFUSAL = ("GATE tangential_orientation_pair: got: finite columns not in mirrored halves; want: [X(z); X(-z)] on one direction set and paired k0/k1 columns; why: the ordered cut acts in the paired basis")


def _paired_member(a, row_inverse, column_inverse, *, half, finite, n_inf):
    """One pencil member [b,R,R] in the paired basis: its (ww, wv, vv) blocks.

    On the face ``a`` is one rank's tile and ``half``, ``finite``, ``n_inf`` its own
    pieces of the logical blocks (the tile-interleaved order puts a state's original and
    mirror columns on the same rank), with the inverse nodes of its rows and columns.
    """
    def columns(x):
        w = jnp.concatenate(((x[..., :half] + x[..., half:finite]) / 2, x[..., finite + n_inf:]), axis=-1)
        v = jnp.concatenate(((x[..., :half] - x[..., half:finite]) * column_inverse[:, None, :],
                             x[..., finite:finite + n_inf]), axis=-1)
        return w, v

    def rows(x):
        w = jnp.concatenate(((x[:, :half] + x[:, half:finite]) / 2, x[:, finite + n_inf:]), axis=1)
        v = jnp.concatenate((jnp.conj(row_inverse)[:, :, None] * (x[:, :half] - x[:, half:finite]),
                             x[:, finite:finite + n_inf]), axis=1)
        return w, v

    w, v = columns(a)
    ww, _ = rows(w)
    wv, vv = rows(v)
    return ww, wv, vv


def _paired_output(a, column_inverse, *, half, finite, n_inf):
    """Output columns O [b,n,R] (a tile of them on the face) in the paired basis: (w, v)."""
    w = jnp.concatenate(((a[..., :half] + a[..., half:finite]) / 2, a[..., finite + n_inf:]), axis=-1)
    v = jnp.concatenate(((a[..., :half] - a[..., half:finite]) * column_inverse[:, None, :],
                         a[..., finite:finite + n_inf]), axis=-1)
    return w, v


def _paired_blocks(a, inverse, statics, matrix_sharding):
    """``_paired_member`` of a whole member, or of every face tile (the congruence pairs
    columns on the same rank, so no byte moves)."""
    if matrix_sharding is None:
        face = face_sharding(a)
        return on_face(_paired_member, None if face is None else (face,) * 3, a, inverse, inverse, **statics)
    return on_tiles(partial(_paired_member, **statics), matrix_sharding, (a,), rows=(inverse,),
                    cols=(inverse,), outputs=3)


def _paired_columns(a, inverse, statics, matrix_sharding):
    """``_paired_output`` of whole output columns, or of every face tile."""
    if matrix_sharding is None:
        face = face_sharding(a)
        return on_face(_paired_output, None if face is None else (face,) * 2, a, inverse, **statics)
    return on_tiles(partial(_paired_output, **statics), matrix_sharding, (a,), cols=(inverse,), outputs=2)


def _pairing(points, active_columns, p):
    """``(paired, nodes, live, live_infinity)`` of an ordered pencil's tables in the tile-interleaved
    order of ``p``: the mirror half carries -z of the original half, the halves' masks agree and
    so do the k0 and k1 masks; the originals' nodes and mask and the k0 mask."""
    side, finite = int(active_columns.shape[-1]), int(points.shape[-1])
    half, n_inf = finite // 2, (side - finite) // 2
    nodes, mirror = split_vectors(points, (half, half), p)
    live, live_mirror, live_inf, live_inf1 = split_vectors(active_columns, (half, half, n_inf, n_inf), p)
    paired = jnp.all(mirror == -nodes) & jnp.all(live_mirror == live) & jnp.all(live_inf1 == live_inf)
    return paired, nodes, live, live_inf


def _schur_basis(y_s, bh_y_s, kept, matrix_sharding=None):
    """[[Y_S, 0], [-B^H Y_S, diag(kept)]] [b, 2R, 2R]: P diag(Y_S, I_kept) with P = [[I, 0], [-B^H, I]]."""
    eye = jnp.eye(y_s.shape[-1], dtype=y_s.dtype)[None] * kept[:, None, :].astype(y_s.dtype)
    return tile_block(((y_s, jnp.zeros_like(y_s)), (-bh_y_s, eye)), matrix_sharding)


def _restricted_block(ww, wv, vv, matrix_sharding=None):
    """Hermitian [[ww, wv], [wv^H, vv]] of the restricted paired pencil."""
    return tile_hermitian(tile_block(((ww, wv), (tile_adjoint(wv, matrix_sharding), vv)), matrix_sharding),
                          matrix_sharding)


def reduce_ordered_tangential_pencil(pencil, active_columns, *, eigh, matmul, gates, keep_budget=None,
                                     retain_span=False, matrix_sharding=None, gram_keep=None, carrier=None, density_gram=False):
    """Paired-basis Ritz reduction of the particle-hole pencil.

    ``pencil=(G,H,O,z)`` from ``assemble_ordered_tangential_pencil`` over paired
    states: finite columns [X(z_b) ; X(-z_b)] on the same directions, then the
    infinity columns [k0 ; k1]. The congruence w_b = (X(z_b)+X(-z_b))/2,
    v_b = (X(z_b)-X(-z_b))/(2 z_b), w_inf = k1, v_inf = k0 gives H' and G'. On
    time-reversal-symmetric data H' = diag(H_s, G_s) and G' = offdiag(G_s), with
    (G_s, H_s) the even s-pencil. Equilibration, keep cut and metric correction
    therefore act on H'_vv alone, as the even route acts on G_s, and the kept
    span Z is applied to both halves. The restricted pencil has
    H_r = [[A, B], [B^H, I]] = L L^H, L = [[S^1/2, B], [0, I]], S = A - B B^H.
    With Psi = L^-H (Schur modes with eigenvalue <= lambda_cutoff_ry2 excluded,
    as the even zero-Ritz policy excludes them, their stored weight reported
    against the same budget), mu = eig(Psi^H G_r Psi) and c = O_r Psi rot. On
    time-reversal-symmetric data B = 0 and the v outputs vanish, so the stored
    model b = sqrt(2) c/mu, poles2 = mu**-2 is the even model. Otherwise it is a
    Galerkin projection with H_r >= 0 and real poles; residues are sign(mu)
    times PSD, negative modes belong to the parent of -q (signed model only).
    |mu| <= keep*max|mu| (poles at infinity) is excluded and its output weight
    is reported. ``keep_budget`` caps the H'_vv keep cut at that many
    directions, the largest first, so K <= keep_budget. On a rank-local
    pencil the kept span is solved on its last ``carrier`` columns (default
    ``keep_budget``); a kept count above the carrier (``retained_rank``) is
    the caller's to rerun wider. A face pencil does the same on a ``carrier``
    of at least ``keep_budget`` that tiles the mesh. The second cut acts on
    the eigenvalues of S relative to max(top(S), 1), the top of diag(S, I)
    (the kept v directions stay), and Y = L^-H on the kept
    span is P diag(U_S Gamma_S^-1/2, I) with P = [[I, 0], [-B^H, I]], corrected
    by Newton–Schulz against the computed H_r.

    Returns (b [b,n,R], poles2 [b,R], active [b,R]), the signed model
    (c [b,n,R], mu [b,R], retained [b,R]) and device diagnostics.
    With ``retain_span``, also return the original-pencil coefficient map
    Y [b,R,K] on the solve's own K columns (K twice the Ritz carrier, R on
    a face pencil given none), with O Y = c[..., :K] and
    Y.H H Y = diag(retained[..., :K]), for the CT joint projection. The
    signed model's columns past K are zero padding, so Y carries none.
    This map stays inside the parent-local round.
    """
    if not isinstance(pencil, dict):
        g, h, output, points = pencil
        mesh = _face_mesh_for(g, matrix_sharding)
        if mesh is not None and int(g.shape[0]) >= 1:
            plan = _local_batch_plan(eigh, mesh)
            if plan is not None:
                px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
                nb, side, n_out = int(g.shape[0]), int(g.shape[-1]), int(output.shape[-2])
                finite = int(points.shape[-1])
                half, n_inf = finite // 2, (side - finite) // 2
                local_carrier = (side // 2) if (keep_budget is not None and carrier is None) else carrier
                w_half = (min(side // 2, max(1, int(keep_budget if local_carrier is None else local_carrier)))
                          if keep_budget is not None else side // 2)
                if (px == py and finite % 2 == 0 and (side - finite) % 2 == 0
                        and half % py == 0 and n_inf % py == 0
                        and side % px == 0 and side % py == 0 and n_out % px == 0
                        and (not retain_span or (2 * w_half) % py == 0)):
                    ranks = px * py
                    share = -(-nb // ranks)
                    item = int(g.dtype.itemsize)
                    ws = share * (16 * side * side + 6 * n_out * side) * item + (32 << 20)
                    if _local_batch_underfilled(nb, ranks):
                        admitted = False
                        reason = (
                            f"batch_reshard underfilled at P={ranks}: "
                            f"nb={nb} < {max(1, ranks // 4)}"
                        )
                    else:
                        admitted, reason = plan.admits_local_batch(ws, nb=nb, n=side, dtype=g.dtype)
                    Plan.record_routing_decision(
                        stage="spole.gram_reduction",
                        op="ordered_ritz",
                        shape=f"({nb}, {side}, {side}) {g.dtype}",
                        workspace_bytes=ws,
                        room_bytes=plan.budget_bytes,
                        route="local-batch" if admitted else "distributed-face",
                        reason=reason,
                        platform=mesh_platform(mesh),
                    )
                    if admitted:
                        return _reduce_ordered_local_batch(
                            pencil, active_columns, mesh=mesh, gates=gates,
                            keep_budget=keep_budget, retain_span=retain_span,
                            gram_keep=gram_keep, local_carrier=local_carrier,
                            density_gram=density_gram,
                        )
    stage = paired_members(pencil, active_columns, gates=gates, matrix_sharding=matrix_sharding, density_gram=density_gram)
    if density_gram == 'incident-2eV':
        from gw.tangential_incident import condition_incident_gram
        inc_pencil = (None, None, None, pencil["points"]) if isinstance(pencil, dict) else pencil
        stage = condition_incident_gram(stage, inc_pencil, active_columns, gates=gates,
                                        matrix_sharding=matrix_sharding, eigh=eigh)
    cut = gates["normalized_gram_keep"]["threshold"] if gram_keep is None else gram_keep
    gamma, u = eigh(stage["h_vv"], cut=cut)     # already tile_hermitian from paired_members
    stage = keep_stage(stage, gamma, u, matmul=matmul, gates=gates, keep_budget=keep_budget,
                       retain_span=retain_span, matrix_sharding=matrix_sharding, gram_keep=gram_keep,
                       carrier=carrier)
    gamma_r, u_r = eigh(stage["schur"], cut=cut)
    stage = paired_stage(stage, gamma_r, u_r, matmul=matmul, gates=gates, matrix_sharding=matrix_sharding,
                         gram_keep=gram_keep)
    mu, rotation = eigh(stage["reduced"])
    return output_stage(stage, mu, rotation, matmul=matmul, gates=gates, retain_span=retain_span,
                        matrix_sharding=matrix_sharding)


# The four GEMM stages of the paired reduction, with the three eighs between them.
# ``reduce_ordered_tangential_pencil`` composes them inside one program (the local
# round, the face round); the staged face route runs each stage over a batch of
# parents and each eigh over the round's stack (``tangential_execution``).
# A stage takes and returns a dict of arrays; no array crosses a stage boundary
# that the next stage does not read.

def _ordered_density_scale(v_energy, w_energy, o_w, o_v, nodes, live_f, live_inf, p):
    """Scale w=A v and v together using their outgoing densities in common units.

    For a tangent multiplet I use ν²=tr(Hww_I)/tr(Hvv_I) and the squared density
    (||Cw_I||_F²+ν²||Cv_I||_F²)/tr(Hvv_I). Both traces and both responses are
    invariant under rotations of the multiplet. At reciprocity Cv vanishes.
    """
    sizes = (nodes.shape[-1], live_inf.shape[-1])
    points = join_vectors((nodes, jnp.zeros_like(live_inf, dtype=nodes.dtype)), p)
    live = jnp.concatenate((live_f, live_inf), axis=-1)
    # Infinity follows the contiguous finite slots while identifying multiplets. The
    # face's two pieces can separate a genuine multiplet at the rank boundary.
    def logical(x):
        return jnp.concatenate(split_vectors(x, sizes, p), axis=-1)

    even_norm = jnp.linalg.norm(o_w, axis=-2)
    odd_norm = jnp.linalg.norm(o_v, axis=-2)
    original_norm = jnp.linalg.norm(o_w + points[:, None, :] * o_v, axis=-2)
    # The line selector diagonalizes W†W. The original output norms are σ,
    # the conjugate-state outputs W†WQ have norms σ². An imaginary support
    # diagonalizes -Herm W and the infinity support selects with Herm M1.
    strength = jnp.where(points.real != 0,
                         jnp.where(points.imag < 0, jnp.sqrt(original_norm), original_norm), even_norm)
    # A negative imaginary node is a rank-repair slot. Its selecting residual
    # spectrum is absent in this pencil, so its complete measured span shares a scale.
    strength = jnp.where((points.real == 0) & (points.imag < 0), 0., strength)
    node = jnp.concatenate((nodes, jnp.full_like(live_inf, jnp.inf, dtype=nodes.dtype)), axis=-1)

    def parent(hv, hw, even, odd, strength, node, live):
        count, hv, hw, even, odd = _multiplet_traces(node, strength, live, hv, hw, even, odd)
        safe = jnp.where(hv > 0, hv, 1.)
        density = jnp.where(live, (even + jnp.maximum(hw, 0.)*odd/safe)/safe, 0.)
        mean = jnp.sum(density)/jnp.maximum(1, jnp.sum(live))
        relative = density/jnp.where(mean > 0, mean, 1.)
        return jnp.sqrt(count/safe * jnp.where(mean > 0, (1.+relative)/2., 1.))

    scale = jax.vmap(parent)(logical(v_energy), logical(w_energy), logical(even_norm**2),
                             logical(odd_norm**2), logical(strength), node, live)
    return join_vectors((scale[:, :sizes[0]], scale[:, sizes[0]:]), p)


def paired_members(pencil, active_columns, *, gates, matrix_sharding=None, density_gram=False):
    """Stage 1: the paired-basis members of (G, H, O), equilibrated; ``h_vv`` goes to the first eigh."""
    p = tile_count(matrix_sharding)
    if isinstance(pencil, dict) and pencil.get("_paired_pencil"):
        paired = pencil["paired"]
        if not isinstance(paired, jax.core.Tracer) and not bool(paired):
            raise ValueError(ORIENTATION_PAIR_REFUSAL)
        nodes, live_f, live_inf = pencil["nodes"], pencil["live_f"], pencil["live_inf"]
        inverse, side, half = pencil["inverse"], int(pencil["side"]), int(pencil["half"])
        g_ww, g_wv, g_vv = pencil["g_ww"], pencil["g_wv"], pencil["g_vv"]
        h_ww, h_wv, h_vv = pencil["h_ww"], pencil["h_wv"], pencil["h_vv"]
        o_w, o_v = pencil["o_w"], pencil["o_v"]
    else:
        g, h, output, points = pencil
        side, finite = int(g.shape[-1]), int(points.shape[-1])
        half, n_inf = finite // 2, (side - finite) // 2
        if finite % 2 or (side - finite) % 2:
            raise ValueError(f"GATE tangential_orientation_pair: got: {finite} finite and {side - finite} infinity columns; want: even counts; why: the ordered cut acts in the paired basis")
        paired, nodes, live_f, live_inf = _pairing(points, active_columns, p)
        # Traced (a round program): the caller refuses on diagnostics["orientation_paired"].
        if not isinstance(paired, jax.core.Tracer) and not bool(paired):
            raise ValueError(ORIENTATION_PAIR_REFUSAL)
        statics = dict(half=half // p, finite=finite // p, n_inf=n_inf // p)
        inverse = jnp.where(live_f, 1 / jnp.where(live_f, 2 * nodes, 1), 0)
        # The congruence takes each tile's own pieces of the halves (the tile-interleaved order
        # keeps a state's original and mirror columns on one rank), so it moves no byte.
        g_ww, g_wv, g_vv = _paired_blocks(g, inverse, statics, matrix_sharding)
        h_ww, h_wv, h_vv = _paired_blocks(h, inverse, statics, matrix_sharding)
        o_w, o_v = _paired_columns(output, inverse, statics, matrix_sharding)
        g_ww, g_wv, g_vv, h_ww, h_wv, h_vv, o_w, o_v = (
            _matrix_layout(a, matrix_sharding) for a in
            (g_ww, g_wv, g_vv, h_ww, h_wv, h_vv, o_w, o_v))
    active = join_vectors((live_f, live_inf), p)
    diagonal = _face_diagonal_real(h_vv, matrix_sharding)
    diagonal_ok = jnp.all(jnp.where(active, jnp.isfinite(diagonal) & (diagonal > 0), diagonal == 0), axis=-1)
    scale = jnp.where(active, 1 / jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1)), 0)
    if density_gram:
        w_energy = _face_diagonal_real(h_ww, matrix_sharding)
        scale = _ordered_density_scale(diagonal, w_energy, o_w, o_v, nodes, live_f, live_inf, p)
    sandwich = lambda a: scale[:, :, None] * a * scale[:, None, :]
    g_ww, g_wv, g_vv, h_ww, h_wv, h_vv = (sandwich(a) for a in (g_ww, g_wv, g_vv, h_ww, h_wv, h_vv))
    # Symmetrize h_vv inside Stage 1 so decoupled eigh_hvv needs zero 7th hvv^2 copy.
    h_vv = _matrix_layout(tile_hermitian(h_vv, matrix_sharding), matrix_sharding)
    o_w, o_v = o_w * scale[:, None, :], o_v * scale[:, None, :]
    return dict(g_ww=g_ww, g_wv=g_wv, g_vv=g_vv, h_ww=h_ww, h_wv=h_wv, h_vv=h_vv, o_w=o_w, o_v=o_v,
                scale=scale, inverse=inverse, diagonal_ok=diagonal_ok, paired=paired, side=side, half=half)


def keep_stage(stage, gamma, u, *, matmul, gates, keep_budget=None, retain_span=False,
               matrix_sharding=None, gram_keep=None, carrier=None):
    """Stage 2: the H'_vv keep cut, its metric correction and the restricted pencil; ``schur`` goes to the second eigh."""
    scale = stage["scale"]
    h_vv, h_ww, h_wv = stage["h_vv"], stage["h_ww"], stage["h_wv"]
    hvv_eigh_finite = (
        stage.get("incident_eigh_finite", jnp.ones(gamma.shape[:-1], dtype=bool))
        & jnp.all(jnp.isfinite(gamma), axis=-1)
        & jnp.all(jnp.isfinite(u), axis=(-2, -1))
    )
    keep_cut = gates["normalized_gram_keep"]["threshold"] if gram_keep is None else gram_keep
    largest = gamma[:, -1]
    ratio = gamma[:, 0] / jnp.where(largest > 0, largest, 1)
    floor = _validity_floor(scale, None, None, largest, gates=gates)
    keep = _close_gram_keep(
        gamma, keep_cut * largest[:, None], largest[:, None]
    ) & _within_budget(gamma, keep_budget)
    count = jnp.sum(keep, axis=-1, dtype=jnp.int64)
    # Budget-excluded columns are exactly zero; omit them from the dense work
    # below. A rank-local pencil keeps ``carrier`` columns (default
    # ``keep_budget``); a face pencil keeps them only when its caller gives a
    # carrier that tiles the mesh (``tangential_execution.face_ritz_carrier``).
    width = gamma.shape[-1]
    if keep_budget is not None and (matrix_sharding is None or carrier is not None):
        width = min(width, max(1, int(keep_budget if carrier is None else carrier)))
    kept, values = keep[:, -width:], gamma[:, -width:]
    z = _matrix_layout(u[..., -width:] * (kept / jnp.sqrt(jnp.where(kept, values, 1)))[:, None, :],
                       matrix_sharding)
    del u
    metric = matmul(z, matmul(h_vv, z), transa="C")
    null_identity = diagonal_like(~kept, metric)
    correction, metric_ok, metric_diagnostics = _metric_inverse_root(
        tile_hermitian(metric, matrix_sharding) + null_identity, matmul=matmul,
        tolerance=gates["retained_subspace_moments"]["threshold"], matrix_sharding=matrix_sharding)
    del null_identity
    z = matmul(z, correction) * kept[:, None, :]
    del correction
    # Keep exact congruent Z^H H_vv Z for ordered paired pencils: metric enters the
    # (2,2) block of H_r directly and must match A_r/B_r rounding under Schur projection.
    metric = matmul(z, matmul(h_vv, z), transa="C")
    del h_vv
    wanted_metric = diagonal_like(kept, metric)
    metric_relative = (jnp.linalg.norm(metric - wanted_metric, axis=(-2, -1))
                       / jnp.sqrt(jnp.maximum(count, 1)))
    del wanted_metric
    # The basis is an explicit operand, so no closure keeps Z alive past its del.
    project = lambda basis, a: matmul(basis, matmul(a, basis), transa="C")
    # Restricted paired pencil on span(Z) in both halves. Its v-block is the metric
    # (identity after correction). On time-reversal-symmetric data H_r = diag(t_s, I),
    # t_s the even route's Z^H H_s Z; once time reversal is broken the halves mix and a
    # w combination can lie in span(v), so a second relative keep cut removes exactly
    # those redundant combinations before the H-metric Ritz step. The cut acts on
    # the Schur complement S = A - B B^H of the unit v-block: P^H H_r P = diag(S, I) with
    # P = [[I, 0], [-B^H, I]], so only S is eigendecomposed and the structural unit
    # half of H_r never enters the eigensolver (whole-H_r eigh: backward error
    # 8e-4 top on Fe 4^3 complete-basis parents, claim of the PAIREDHR lane).
    a_r, b_r = project(z, h_ww), project(z, h_wv)
    h_r = _matrix_layout(_restricted_block(a_r, b_r, metric, matrix_sharding), matrix_sharding)
    schur = _matrix_layout(tile_hermitian(a_r - matmul(b_r, b_r, transb="C"), matrix_sharding), matrix_sharding)
    del h_ww, h_wv, metric, a_r
    g_r = _matrix_layout(_restricted_block(project(z, stage["g_ww"]), project(z, stage["g_wv"]),
                                           project(z, stage["g_vv"]), matrix_sharding), matrix_sharding)
    o_r = _matrix_layout(tile_join((matmul(stage["o_w"], z), matmul(stage["o_v"], z)), -1, matrix_sharding),
                         matrix_sharding)
    out = dict(schur=schur, h_r=h_r, g_r=g_r, o_r=o_r, b_r=b_r, kept=kept, keep=keep, gamma=gamma, largest=largest,
               ratio=ratio, floor=floor, count=count, width=width, metric_ok=metric_ok,
               metric_relative=metric_relative, metric_diagnostics=metric_diagnostics,
               hvv_eigh_finite=hvv_eigh_finite,
               scale=scale, inverse=stage["inverse"], diagonal_ok=stage["diagonal_ok"],
               paired=stage["paired"], side=stage["side"], half=stage["half"])
    if retain_span:
        out["paired_span"] = scale[:, :, None] * z
    return out


def paired_stage(stage, gamma_r, u_r, *, matmul, gates, matrix_sharding=None, gram_keep=None):
    """Stage 3: the Schur cut, Y = L^-H on the kept span and its metric correction; ``reduced`` goes to the last eigh."""
    # The Schur cut uses the same relative keep as the H'_vv cut (the sector threshold).
    keep_cut = gates["normalized_gram_keep"]["threshold"] if gram_keep is None else gram_keep
    kept, b_r, h_r, g_r = stage["kept"], stage["b_r"], stage["h_r"], stage["g_r"]
    schur_eigh_finite = (
        stage.get("hvv_eigh_finite", jnp.ones(gamma_r.shape[:-1], dtype=bool))
        & jnp.all(jnp.isfinite(gamma_r), axis=-1)
        & jnp.all(jnp.isfinite(u_r), axis=(-2, -1))
    )
    # diag(S, I) is H_r's congruent form: its spectrum is spec(S) plus the unit
    # block, so the relative cut and the validity ratio are taken against
    # max(top(S), 1), as the whole-H_r cut was against top(H_r) >= 1. Relative
    # to top(S) alone, a parent whose w directions all lie in span(v) (S at
    # round-off) would keep round-off modes and fail the Gram validity gate.
    top_r = jnp.maximum(gamma_r[:, -1], 1.0)
    ratio_r = gamma_r[:, 0] / top_r
    # Schur eigenvalues gamma_r have units of Ry^2 (omega^2). Capping the
    # relative cut at zero_ritz_policy's physical floor (lambda_cutoff_ry2,
    # ~13.6 meV) while staying above float64 Schur roundoff preserves physical
    # 15-50 meV metallic/narrow-gap modes even when omega_max is large, and
    # still excludes redundant w in span(v) roundoff directions.
    phys_floor = float(gates["zero_ritz_policy"]["threshold"]["lambda_cutoff_ry2"])
    side_s = int(gamma_r.shape[-1])
    roundoff_floor = jnp.maximum(side_s * _UNIT_ROUNDOFF * 100.0, 1.0e-12) * top_r
    schur_cut = jnp.maximum(jnp.minimum(keep_cut * top_r, phys_floor), roundoff_floor)
    keep_s = _close_gram_keep(gamma_r, schur_cut[:, None], top_r[:, None], abs_rel_floor=0.0)
    # Measure stored output weight lost to dropped Schur modes via O_r P = [O_rw - O_rv B^H, O_rv].
    # Redundant w in span(v) satisfies O_rw = O_rv B^H (zero lost weight), while in the
    # TRS-even limit (B=0, O_rv=0) this equals ||O_w Z u_drop||_F^2 / ||O_w Z||_F^2 exactly.
    width = int(stage["width"])
    o_rw, o_rv = tile_split(stage["o_r"], (width, width), -1, matrix_sharding)
    o_schur = _matrix_layout(o_rw - matmul(o_rv, b_r, transb="C"), matrix_sharding)
    u_drop = _matrix_layout(u_r * (~keep_s)[:, None, :], matrix_sharding)
    schur_dropped = jnp.sum(jnp.abs(matmul(o_schur, u_drop)) ** 2, axis=(-2, -1))
    schur_total = jnp.maximum(
        jnp.sum(jnp.abs(o_schur) ** 2, axis=(-2, -1)),
        jnp.sum(jnp.abs(o_rw) ** 2, axis=(-2, -1)),
    )
    schur_dropped_fraction = schur_dropped / jnp.where(schur_total > 0, schur_total, 1.0)
    del o_rw, o_rv, o_schur, u_drop
    y_s = u_r * (keep_s / jnp.sqrt(jnp.where(keep_s, gamma_r, 1)))[:, None, :]
    del u_r
    # Y = P diag(Y_S, I_kept): Schur modes, then the kept v directions.
    y = _matrix_layout(_schur_basis(y_s, matmul(b_r, y_s, transa="C"), kept, matrix_sharding), matrix_sharding)
    del y_s, b_r
    keep_r = join_vectors((keep_s, kept), tile_count(matrix_sharding))
    count_r = jnp.sum(keep_r, axis=-1, dtype=jnp.int64)
    null_r = diagonal_like(~keep_r, h_r)
    metric_r = tile_hermitian(matmul(y, matmul(h_r, y), transa="C"), matrix_sharding) + null_r
    # The restricted sources are released before the second metric correction.
    del null_r, h_r
    correction_r, metric_r_ok, paired_metric_diagnostics = _metric_inverse_root(
        metric_r, matmul=matmul, tolerance=gates["retained_subspace_moments"]["threshold"], matrix_sharding=matrix_sharding)
    del metric_r
    y = matmul(y, correction_r) * keep_r[:, None, :]
    del correction_r
    reduced_phys = tile_hermitian(matmul(y, matmul(g_r, y), transa="C"), matrix_sharding)
    side_r = int(reduced_phys.shape[-1])
    # 2*(||reduced||_F + 1) strictly exceeds max(|mu_phys|) <= ||reduced||_F,
    # separating distinct inert sentinels strictly below EVERY physical pole (including mu < 0)
    # so zero-block NaNs on rocSOLVER/ELPA/cuSOLVERMp and cross-device deflation reorders are avoided.
    sentinel_r = -2.0 * (jnp.linalg.norm(reduced_phys, axis=(-2, -1)) + 1.0)
    spread_r = 1.0 + jnp.arange(side_r, dtype=sentinel_r.dtype) / float(max(side_r, 1))
    null_r_diag = diagonal_like(~keep_r, reduced_phys)
    reduced = _matrix_layout(
        reduced_phys + null_r_diag * (sentinel_r[:, None] * spread_r[None, :])[:, None, :],
        matrix_sharding,
    )
    out = {k: v for k, v in stage.items() if k not in ("schur", "h_r", "b_r", "g_r", "hvv_eigh_finite")}
    out.update(reduced=reduced, y=y, keep_r=keep_r, count_r=count_r, gamma_r=gamma_r, ratio_r=ratio_r,
               metric_r_ok=metric_r_ok, schur_eigh_finite=schur_eigh_finite,
               schur_dropped_weight_fraction=schur_dropped_fraction,
               paired_metric_residual_relative=paired_metric_diagnostics["metric_inverse_root_residual_relative"],
               paired_metric_iterations=paired_metric_diagnostics["metric_inverse_root_iterations"])
    return out


def output_stage(stage, mu, rotation, *, matmul, gates, retain_span=False, matrix_sharding=None):
    """Stage 4: the Ritz step's outputs, the signed and positive models and the diagnostics."""
    y, o_r = stage["y"], stage["o_r"]
    inverse, side, half, width = stage["inverse"], stage["side"], stage["half"], stage["width"]
    gamma, largest, ratio, floor, count = stage["gamma"], stage["largest"], stage["ratio"], stage["floor"], stage["count"]
    gamma_r, ratio_r, count_r = stage["gamma_r"], stage["ratio_r"], stage["count_r"]
    validity = gates["normalized_gram_validity"]["threshold"]
    side_r = int(mu.shape[-1])
    active_eig = jnp.arange(side_r)[None, :] >= (side_r - count_r[:, None])
    ritz_eigh_finite = (
        stage.get("schur_eigh_finite", jnp.ones(count_r.shape, dtype=bool))
        & jnp.all(jnp.isfinite(mu), axis=-1)
        & jnp.all(jnp.isfinite(rotation), axis=(-2, -1))
    )
    mu_phys = jnp.where(active_eig, mu, 0.0)
    rot_phys = rotation * active_eig[:, None, :]
    c = matmul(o_r, matmul(y, rot_phys))
    if retain_span:
        paired_span = stage["paired_span"]
        ms = matrix_sharding
        ritz_w, ritz_v = tile_split(matmul(y, rot_phys), (width, width), -2, ms)
        span_w, span_v = matmul(paired_span, ritz_w), matmul(paired_span, ritz_v)
        rest = int(paired_span.shape[-2]) - half
        (w_f, w_i), (v_f, v_i) = (tile_split(a, (half, rest), -2, ms) for a in (span_w, span_v))
        # Undo w=(X(z)+X(-z))/2, v=(X(z)-X(-z))/(2z),
        # w_inf=k1 and v_inf=k0 (report equation 5.6): rows back to originals, mirrors, k0, k1.
        coefficients = tile_join((.5 * w_f + inverse[:, :, None] * v_f, .5 * w_f - inverse[:, :, None] * v_f,
                                  v_i, w_i), -2, ms)
        coefficients = _matrix_layout(coefficients, matrix_sharding)
    del o_r, y, rotation, rot_phys
    cut = gates["normalized_gram_keep"]["threshold"] * jnp.max(jnp.abs(mu_phys), axis=-1)
    retained = active_eig & (jnp.abs(mu_phys) > cut[:, None])
    positive = retained & (mu_phys > 0)
    weight = jnp.sum(jnp.abs(c) ** 2, axis=-2)
    total = jnp.sum(weight, axis=-1)
    infinite_mu = jnp.sum(jnp.where(retained, 0, weight), axis=-1) / jnp.where(total > 0, total, 1)
    schur_dropped = stage.get("schur_dropped_weight_fraction", jnp.zeros_like(infinite_mu))
    infinite = infinite_mu + schur_dropped
    safe = jnp.where(positive, mu_phys, 1)
    b = c * (jnp.sqrt(2.0) / safe * positive)[:, None, :]
    poles2 = jnp.where(positive, 1 / safe**2, 1.0)
    ritz_eigh_finite = (
        ritz_eigh_finite
        & jnp.all(jnp.isfinite(c), axis=(-2, -1))
        & jnp.all(jnp.isfinite(b), axis=(-2, -1))
    )
    budget = gates["zero_ritz_policy"]["threshold"]["max_dropped_weight_fraction"]
    gram_ok = ((largest > 0) & jnp.all(jnp.isfinite(gamma), axis=-1) & (gamma[:, 0] >= -floor)
               & jnp.all(jnp.isfinite(gamma_r), axis=-1) & (ratio_r >= validity))
    diagnostics = {
        **stage["metric_diagnostics"],
        "paired_metric_inverse_root_residual_relative": stage["paired_metric_residual_relative"],
        "paired_metric_inverse_root_iterations": stage["paired_metric_iterations"],
        "gram_diagonal_positive": stage["diagonal_ok"],
        "gram_valid": gram_ok,
        "gram_min_relative": ratio,
        "gram_floor_relative": floor / jnp.where(largest > 0, largest, 1),
        "paired_min_relative": ratio_r,
        "paired_rank": count_r,
        "gram_spectrum_relative": gamma / jnp.where(largest > 0, largest, 1)[:, None],
        "retained_rank": count,
        "gram_condition": largest / jnp.min(jnp.where(stage["keep"], gamma, jnp.inf), axis=-1),
        "retained_metric_positive": stage["metric_ok"] & stage["metric_r_ok"],
        "retained_metric_relative": stage["metric_relative"],
        "positive_count": jnp.sum(positive, axis=-1, dtype=jnp.int64),
        "negative_count": jnp.sum(retained & (mu_phys < 0), axis=-1, dtype=jnp.int64),
        "infinite_weight_fraction": infinite,
        "infinite_weight_ok": infinite <= budget,
        "orientation_paired": jnp.broadcast_to(stage["paired"], count.shape),
        "ritz_eigh_finite": ritz_eigh_finite,
    }
    if retain_span:
        coefficients = coefficients * retained[:, None, :]
    pad = side - mu_phys.shape[-1]
    b, c = (jnp.pad(a, ((0, 0), (0, 0), (0, pad))) for a in (b, c))
    poles2 = jnp.pad(poles2, ((0, 0), (0, pad)), constant_values=1)
    mu_phys, positive, retained = (jnp.pad(a, ((0, 0), (0, pad))) for a in (mu_phys, positive, retained))
    result = (b, poles2, positive), (c, mu_phys, retained), diagnostics
    if retain_span:
        return (*result, coefficients)
    return result
