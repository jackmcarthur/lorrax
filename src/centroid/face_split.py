"""General load-balanced multi-GPU owner Cholesky & probe split for FACE.

Supports scalar (``ns=1``), spinor (``ns=2``), and bispinor (``ns=4``, Lorentz vertices)
systems, arbitrary ``(nk, nb, left, right, n_probes)``, and arbitrary 2D processor grids
``P = px * py >= 2`` with ZERO hardcoded benchmark shapes:

  - **Schedule A (Remainder-1 Real-TRIM Split)**: whenever ``real_trim_q`` is
    enabled, ``n_q >= 2``, ``n_q % P == 1``, and ``q = 0`` is TRIM
    (``kq[0] == arange(nk)``) — covering ``n_q=5,9,...`` on ``P=4``,
    ``n_q=10,19,...`` on ``P=9``, ``n_q=17,...`` on ``P=16``, ``n_q=37`` on
    ``P=36``. Exchanges ``face[1:]`` directly via ``lax.all_to_all`` with zero
    q-padding (``q_per_rank = (n_q - 1) // P``), gathers only ``face[0].real``
    with a cross-rank physical imaginary-leakage check, factors real ``dpotrf``,
    and splits the ``n_probes`` Gamma columns evenly across all ``P`` ranks.
  - **Schedule B (``P > n_q`` Probe-Parallel Owner Split)**: whenever
    ``n_q < P`` and ``n_probes >= 2`` (e.g. ``n_q=5, n_probes=4`` on ``P=9``
    or ``P=16``). Statically assigns all ``P`` ranks to ``(q, [p_lo:p_hi))``
    prioritizing non-TRIM complex ``q``s first, gathers ONLY each rank's one
    assigned ``G_{q}`` via a single ``lax.all_to_all``, uses real ``dpotrf``
    on certified-real TRIM ``q``s, and solves + differentiates only the rank's
    masked probe slice — eliminating idle GPUs!

Also owns the pure L2 zero-``N x pairs`` contractions (``_forms``, ``_rhs``,
``_analytic_grad_one_q``) and local owner Cholesky solver (``_solve_owner_q``).
"""
from __future__ import annotations
import lxkit

import math

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from common.collectives import ordered_psum
from distrib_la import tri_solve_local
from .face_grid import (
    _PROGRAMS,
    _agreed_sum_small,
    _apply_vertex_right,
    _face_room_bytes,
    _padded_extent,
    _safe_delete_arr,
)
from .face_gram import _trace_g

_REAL_TOL = 1.0e-13
_CONTRACTION_TILE_BYTES = 256 << 20


def _contraction_tile_bytes(card: float | None = None) -> int:
    """Dynamic GEMM tile byte cap: ``min(1 GiB, max(256 MiB, int(0.05 * card)))``."""
    if card is None or float(card) <= 0.0:
        return int(_CONTRACTION_TILE_BYTES)
    return min(1 << 30, max(int(_CONTRACTION_TILE_BYTES), int(0.05 * float(card))))


def _m_tile_size(nl: int, n_p: int, ns: int, n_loc: int, *, card_bytes: float | None = None) -> int:
    """Left-band tile ``lb`` so ``(lb * n_p, ns * n_loc)`` complex128 scratch stays within contraction tile cap."""
    per_m = max(1, int(n_p) * int(ns) * int(n_loc) * 16)
    return max(1, min(int(nl), int(_contraction_tile_bytes(card_bytes) // per_m)))


def _forms(xl, xr, v, *, card_bytes: float | None = None, vertex=0):
    """``T^v (P, n_k, L, R)`` for ``v (N_loc, P)`` using k-streamed factored GEMMs (ZERO ``N x pairs`` array!)."""
    xr = _apply_vertex_right(xr, vertex, axis=2)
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


def _rhs(xl, xr, coef, *, card_bytes: float | None = None, vertex=0):
    """``sum_kmn C_mu;kmn coef[p, k, m, n]``: ``(N_loc, P)`` via k-streamed factored GEMMs (ZERO ``N x pairs``!)."""
    xr = _apply_vertex_right(xr, vertex, axis=2)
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
                         left, right, occ_j, n_log: int, ridge_rel: float, card_bytes: float | None = None,
                         vertex=0):
    """Exact closed-form Wirtinger cotangent ``dS_q / dX`` (zero ``jax.grad`` AD tape, zero ``N x pairs``!).

    Satisfies ``delta S_q = Re sum gX * delta X`` to machine precision for ``n_s in (1, 2, 4)`` and any vertex.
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

    xr_all = _apply_vertex_right(x_loc[:, r0:r1], vertex, axis=2)
    dl_all = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x_loc[:, l0:l1]), x_loc[:, l0:l1])
    dr_all = jnp.einsum("knsu,kntu->kstu", jnp.conj(xr_all), xr_all)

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
        xr_k = xr_all[kp_i]                                                  # (R, ns, n_loc)
        xr2 = xr_k.reshape(nr, ns * n_loc)
        xlc2 = jnp.conj(xl_k).reshape(nl, ns * n_loc)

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

        g_xl = g_xl + (2.0 * alpha) * jnp.einsum("msu,stu->mtu", jnp.conj(xl_k), jnp.conj(dr_all[kp_i]))
        g_xr = g_xr + (2.0 * alpha) * jnp.einsum("nsu,stu->ntu", jnp.conj(xr_k), jnp.conj(dl_all[k_i]))
        g_xr = _apply_vertex_right(g_xr, vertex, axis=1, conjugate=True)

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


def _solve_owner_q(g, x, q_data, occ_j, *, left, right, n_log: int, ridge_rel_d, grad: bool = True, mask_p=None,
                   vertex=0):
    """One q owner's ridge fit and occupied adjoint (Eq. 7) via local Cholesky + ``tri_solve_local``.

    Accepts either a real symmetric ``float64`` Gram (solving real and imaginary probe
    columns simultaneously with one real ``dpotrf`` factor, 4x fewer FLOPs) or a complex
    Hermitian ``complex128`` Gram. When ``mask_p`` is given, padded probe columns are
    masked strictly to zero before and after solve so they contribute exact zero.
    """
    kq_row, c_q, tr_q, wv, wx = q_data
    del wv, wx
    (l0, l1), (r0, r1) = left, right
    xl = x[:, l0:l1]
    xr = x[kq_row][:, r0:r1]
    if mask_p is not None:
        c_q = jnp.where(mask_p[:, None, None, None], c_q, 0.0)
    chol = jnp.linalg.cholesky(g)
    real_factor = not jnp.iscomplexobj(g)

    def cs(r):
        if real_factor:
            r = jnp.concatenate((r.real, r.imag), axis=1)
        r_pad = jnp.pad(r, ((0, g.shape[-1] - n_log), (0, 0)))
        y = tri_solve_local(chol, r_pad)
        out = tri_solve_local(chol, y, transpose=True, conjugate=not real_factor)[:n_log]
        if real_factor:
            out = lax.complex(*jnp.split(out, 2, axis=1))
        if mask_p is not None:
            out = jnp.where(mask_p[None, :], out, 0.0)
        return out

    a = cs(_rhs(xl, xr, c_q, vertex=vertex))
    ta = _forms(xl, xr, a, vertex=vertex)
    lam_q = (ridge_rel_d / float(n_log)) * tr_q
    r_v = c_q - jnp.conj(ta)
    aa_sum = jnp.sum(jnp.abs(a) ** 2)
    res_v = jnp.sum(jnp.abs(r_v) ** 2) + lam_q * aa_sum
    res_x = jnp.sum(jnp.abs(r_v) ** 2 * occ_j)
    if not grad:
        return a, res_v, res_x
    r2 = _rhs(xl, xr, r_v * occ_j, vertex=vertex)
    z = cs(r2)
    tz = _forms(xl, xr, z, vertex=vertex)
    za_re = jnp.real(jnp.sum(jnp.conj(z) * a))
    return a, z, ta, tz, res_v, res_x, aa_sum, za_re


def _probe_parallel_plan(n_q: int, n_probes: int, n_ranks: int, trim_mask_h: np.ndarray):
    """Deterministic host assignment ``(q_of_rank, p_lo, p_hi, max_local_probes)`` for ``P > n_q``.

    Gives every ``q`` at least one rank and distributes the remaining ``P - n_q`` ranks
    round-robin to ``q``s with ``copies[q] < n_probes``, prioritizing non-TRIM (complex)
    ``q``s first since complex Cholesky + solve is ~4x heavier than real TRIM ``dpotrf``.
    """
    copies = [1] * int(n_q)
    rem = int(n_ranks) - int(n_q)
    order = [q for q in range(int(n_q)) if not bool(trim_mask_h[q])] + [
        q for q in range(int(n_q)) if bool(trim_mask_h[q])
    ]
    while rem > 0:
        progressed = False
        for q in order:
            if rem == 0:
                break
            if copies[q] < int(n_probes):
                copies[q] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    q_of_rank = np.zeros(int(n_ranks), dtype=np.int32)
    p_lo = np.zeros(int(n_ranks), dtype=np.int32)
    p_hi = np.zeros(int(n_ranks), dtype=np.int32)
    r_cur = 0
    for q in range(int(n_q)):
        k_rep = copies[q]
        for c_i in range(k_rep):
            lo = (c_i * int(n_probes)) // k_rep
            hi = ((c_i + 1) * int(n_probes)) // k_rep
            q_of_rank[r_cur] = q
            p_lo[r_cur] = lo
            p_hi[r_cur] = hi
            r_cur += 1
    max_local_probes = max(1, int(np.max(p_hi - p_lo)))
    return q_of_rank, p_lo, p_hi, max_local_probes


def _schedule_a_fits(face, x, c_b, n_ranks: int, q_per_rank: int, room: float) -> bool:
    """Admit Schedule A (remainder-1 real-TRIM split) inside live agreed room."""
    size = int(face.shape[-1])
    mat = 16.0 * float(size * size)
    peak = (
        float(face.nbytes) / float(n_ranks)
        + (float(q_per_rank) + 3.5) * mat
        + 8.0 * float(x.nbytes)
        + 4.0 * float(c_b.nbytes)
    )
    return math.isfinite(room) and room > 0.0 and peak <= 0.70 * room


def _schedule_b_fits(face, x, c_b, n_ranks: int, room: float, *, n_q: int | None = None) -> bool:
    """Admit Schedule B (P > n_q probe-parallel split) inside live agreed room.

    At extreme rank counts (``P > max(64, 4 * n_q)``, e.g. ``P = 4096`` with
    ``n_q = 16``), Schedule B's ``all_to_all`` would replicate full ``G`` matrices
    onto thousands of idle ranks (multi-TB dummy traffic); gate it off there.
    """
    if n_q is not None and int(n_ranks) > max(64, 4 * int(n_q)):
        return False
    size = int(face.shape[-1])
    mat = 16.0 * float(size * size)
    # face shard + send (1 mat) + recv/G_mine (1 mat) + chol/solve work (2.5 mat) + 8*x + 4*c_b.
    peak = (
        float(face.nbytes) / float(n_ranks)
        + 4.5 * mat
        + 8.0 * float(x.nbytes)
        + 4.0 * float(c_b.nbytes)
    )
    return math.isfinite(room) and room > 0.0 and peak <= 0.70 * room


def _program_rem1(mesh, left, right, n_occ: int, n_log: int, n_q: int, n_probes: int, *, has_vertex: bool = False):
    """Schedule A: remainder-1 real-TRIM split for arbitrary ``(nk, nb, ns, n_probes, px, py)``."""
    axes = tuple(mesh.axis_names)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n_ranks = px * py
    q_per_rank = (int(n_q) - 1) // n_ranks
    occ = _occupied_mask(right, n_occ)
    p_lo_h = np.array([(r * int(n_probes)) // n_ranks for r in range(n_ranks)], dtype=np.int32)
    p_hi_h = np.array([((r + 1) * int(n_probes)) // n_ranks for r in range(n_ranks)], dtype=np.int32)
    p_cap = max(1, int(np.max(p_hi_h - p_lo_h)))

    def _body(x, face, kp, cp, wvp, wxp, qvp, ridge):
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        rank = rx * py + ry
        occ_j = jnp.asarray(occ)
        mat = face[0]
        tx, ty = mat.shape[0], mat.shape[1]
        n_pad_x, n_pad_y = px * tx, py * ty

        # Physical-entry imaginary leakage check (exclude padding identity entries).
        physical = mat
        if n_log < n_pad_x or n_log < n_pad_y:
            ii = rx * tx + jnp.arange(tx, dtype=jnp.int32)
            jj = ry * ty + jnp.arange(ty, dtype=jnp.int32)
            physical = jnp.where((ii < n_log)[:, None] & (jj < n_log)[None, :], mat, 0.0)
        peaks = jnp.stack((jnp.max(jnp.abs(physical.imag)), jnp.max(jnp.abs(physical.real))))
        checks = lax.all_gather(peaks, axes, axis=0, tiled=False)
        im = jnp.max(checks[:, 0])
        re = jnp.max(checks[:, 1])
        real_ok = jnp.all(jnp.isfinite(checks)) & (im < _REAL_TOL * re)

        raw_cx = lxkit.all_to_all(face[1:], axes, split_axis=0, concat_axis=0, tiled=True)
        gcx = raw_cx.reshape(px, py, q_per_rank, tx, ty).transpose(2, 0, 3, 1, 4).reshape(
            q_per_rank, n_pad_x, n_pad_y)
        raw_re = lax.all_gather(mat.real, axes, axis=0, tiled=False)
        gre = raw_re.reshape(px, py, tx, ty).transpose(0, 2, 1, 3).reshape(n_pad_x, n_pad_y)

        kq = lax.all_gather(kp, axes, axis=0, tiled=True)
        cv = lax.all_gather(cp, axes, axis=0, tiled=True)
        wv = lax.all_gather(wvp, axes, axis=0, tiled=True)
        wx = lax.all_gather(wxp, axes, axis=0, tiled=True)
        qv = lax.all_gather(qvp, axes, axis=0, tiled=True) if qvp is not None else None
        traces = _trace_g(x, kq[:n_q], left, right, q_vertex=None if qv is None else qv[:n_q])

        def one(g, q, c, mask_p):
            v_q = qv[q] if qv is not None else 0
            data = kq[q], c, traces[q], wv[q], wx[q]
            a, z, ta, tz, fit, ex, aa, za = _solve_owner_q(
                g, x, data, occ_j, left=left, right=right, n_log=n_log, ridge_rel_d=ridge, mask_p=mask_p,
                vertex=v_q)
            c_masked = jnp.where(mask_p[:, None, None, None], c, 0.0) if mask_p is not None else c
            gx = _analytic_grad_one_q(
                x, kq[q], c_masked, ta, tz, a, z, wv[q], wx[q], aa, za,
                left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge, vertex=v_q)
            return 2.0 * jnp.stack((wv[q] * fit, wx[q] * ex)), gx

        if q_per_rank == 1:
            q_idx = rank + 1
            j1, g1 = one(gcx[0], q_idx, cv[q_idx], None)
        else:
            def one_cx(carry, iq):
                j_acc, g_acc = carry
                q_idx = 1 + rank * q_per_rank + iq
                jq, gq = one(gcx[iq], q_idx, cv[q_idx], None)
                return (j_acc + jq, g_acc + gq), None

            (j1, g1), _ = lax.scan(
                one_cx,
                (jnp.zeros((2,), dtype=jnp.float64), jnp.zeros_like(x)),
                jnp.arange(q_per_rank, dtype=jnp.int32),
            )

        p_lo_j = jnp.asarray(p_lo_h, dtype=jnp.int32)
        p_hi_j = jnp.asarray(p_hi_h, dtype=jnp.int32)
        lo_r = p_lo_j[rank]
        hi_r = p_hi_j[rank]
        c0 = cv[0]
        c0_pad = jnp.pad(c0, ((0, p_cap), (0, 0), (0, 0), (0, 0)))
        c0_sl = lax.dynamic_slice_in_dim(c0_pad, lo_r, p_cap, axis=0)
        mask_p = jnp.arange(p_cap, dtype=jnp.int32) < (hi_r - lo_r)

        def _do_gamma(_):
            return one(gre, jnp.int32(0), c0_sl, mask_p)

        def _skip_gamma(_):
            return jnp.zeros((2,), dtype=jnp.float64), jnp.zeros_like(x)

        j0, g0 = lax.cond(hi_r > lo_r, _do_gamma, _skip_gamma, operand=None)
        j = _agreed_sum_small(j1 + j0, axes, n_ranks)
        gx = ordered_psum(g1 + g0, axes)
        return j, gx, real_ok & jnp.all(jnp.isfinite(j))

    by = P(axes)
    if has_vertex:
        def local(x, face, kp, cp, wvp, wxp, qvp, ridge):
            return _body(x, face, kp, cp, wvp, wxp, qvp, ridge)

        in_sp = (P(), P(None, "x", "y"), by, by, by, by, by, P())
    else:
        def local(x, face, kp, cp, wvp, wxp, ridge):
            return _body(x, face, kp, cp, wvp, wxp, None, ridge)

        in_sp = (P(), P(None, "x", "y"), by, by, by, by, P())
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=in_sp,
        out_specs=(P(), P(), P()), check_vma=False))


def _program_probe_parallel(mesh, left, right, n_occ: int, n_log: int, n_q: int,
                            q_of_rank_h: np.ndarray, p_lo_h: np.ndarray, p_hi_h: np.ndarray,
                            max_local_probes: int, trim_mask_h: np.ndarray, real_trim_q: bool,
                            *, has_vertex: bool = False):
    """Schedule B: ``P > n_q`` probe-parallel owner split eliminating idle GPUs."""
    axes = tuple(mesh.axis_names)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n_ranks = px * py
    occ = _occupied_mask(right, n_occ)
    has_any_trim = bool(real_trim_q and np.any(trim_mask_h))

    def _body(x, face, kp, cp, wvp, wxp, qvp, ridge):
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        rank = rx * py + ry
        occ_j = jnp.asarray(occ)
        q_of_rank_j = jnp.asarray(q_of_rank_h, dtype=jnp.int32)
        p_lo_j = jnp.asarray(p_lo_h, dtype=jnp.int32)
        p_hi_j = jnp.asarray(p_hi_h, dtype=jnp.int32)
        trim_j = jnp.asarray(trim_mask_h, dtype=jnp.bool_)

        tx, ty = face.shape[1], face.shape[2]
        n_pad_x, n_pad_y = px * tx, py * ty
        # Each source rank sends its (rx, ry) tile of G_{q_of_rank[dst]} directly to dst:
        # 1 matrix sent & 1 matrix received per GPU in a single all_to_all!
        send = jnp.take(face, q_of_rank_j, axis=0)
        recv = lxkit.all_to_all(send, axes, split_axis=0, concat_axis=0, tiled=True)
        g_mine = recv.reshape(px, py, tx, ty).transpose(0, 2, 1, 3).reshape(n_pad_x, n_pad_y)

        kq = lax.all_gather(kp, axes, axis=0, tiled=True)
        cv = lax.all_gather(cp, axes, axis=0, tiled=True)
        wv = lax.all_gather(wvp, axes, axis=0, tiled=True)
        wx = lax.all_gather(wxp, axes, axis=0, tiled=True)
        qv = lax.all_gather(qvp, axes, axis=0, tiled=True) if qvp is not None else None
        traces = _trace_g(x, kq[:n_q], left, right, q_vertex=None if qv is None else qv[:n_q])

        q_mine = q_of_rank_j[rank]
        lo_mine = p_lo_j[rank]
        hi_mine = p_hi_j[rank]
        c_full = cv[q_mine]
        c_pad = jnp.pad(c_full, ((0, max_local_probes), (0, 0), (0, 0), (0, 0)))
        c_sl = lax.dynamic_slice_in_dim(c_pad, lo_mine, max_local_probes, axis=0)
        mask_p = jnp.arange(max_local_probes, dtype=jnp.int32) < (hi_mine - lo_mine)
        c_masked = jnp.where(mask_p[:, None, None, None], c_sl, 0.0)
        v_mine = qv[q_mine] if qv is not None else 0

        def one(g):
            data = kq[q_mine], c_masked, traces[q_mine], wv[q_mine], wx[q_mine]
            a, z, ta, tz, fit, ex, aa, za = _solve_owner_q(
                g, x, data, occ_j, left=left, right=right, n_log=n_log, ridge_rel_d=ridge, mask_p=mask_p,
                vertex=v_mine)
            gx = _analytic_grad_one_q(
                x, kq[q_mine], c_masked, ta, tz, a, z, wv[q_mine], wx[q_mine], aa, za,
                left=left, right=right, occ_j=occ_j, n_log=n_log, ridge_rel=ridge, vertex=v_mine)
            return 2.0 * jnp.stack((wv[q_mine] * fit, wx[q_mine] * ex)), gx

        def _solve_active(gm):
            if has_any_trim:
                g_phys = gm[:n_log, :n_log]
                im_max = jnp.max(jnp.abs(g_phys.imag))
                re_max = jnp.max(jnp.abs(g_phys.real))
                use_real = (
                    trim_j[q_mine]
                    & jnp.isfinite(im_max)
                    & jnp.isfinite(re_max)
                    & (im_max < _REAL_TOL * re_max)
                )
                return lax.cond(use_real, lambda m: one(m.real), one, gm)
            return one(gm)

        def _solve_idle(_):
            return jnp.zeros((2,), dtype=jnp.float64), jnp.zeros_like(x)

        j_loc, g_loc = lax.cond(hi_mine > lo_mine, _solve_active, _solve_idle, g_mine)
        j = _agreed_sum_small(j_loc, axes, n_ranks)
        gx = ordered_psum(g_loc, axes)
        return j, gx, jnp.all(jnp.isfinite(j))

    by = P(axes)
    if has_vertex:
        def local(x, face, kp, cp, wvp, wxp, qvp, ridge):
            return _body(x, face, kp, cp, wvp, wxp, qvp, ridge)

        in_sp = (P(), P(None, "x", "y"), by, by, by, by, by, P())
    else:
        def local(x, face, kp, cp, wvp, wxp, ridge):
            return _body(x, face, kp, cp, wvp, wxp, None, ridge)

        in_sp = (P(), P(None, "x", "y"), by, by, by, by, P())
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=in_sp,
        out_specs=(P(), P(), P()), check_vma=False))


def try_split(problem, mesh, x, face, t: dict, ridge, card: float, n: int, *, real_trim_q: bool = True):
    """Return replicated ``(j_parts, gx)`` via load-balanced multi-GPU split, or ``None`` for ordinary owners.

    Dispatches cleanly across arbitrary ``(nk, nb, ns, n_q, n_probes, px, py)``:
      1. **Schedule A** (remainder-1 real-TRIM split) when ``real_trim_q``, ``n_q >= 2``,
         ``n_q % P == 1``, and ``q = 0`` is TRIM (``kq[0] == arange(nk)``).
      2. **Schedule B** (``P > n_q`` probe-parallel split) when ``n_q < P`` and ``n_probes >= 2``.
      3. Returns ``None`` otherwise (or if memory headroom / imaginary-leakage check rejects).
    """
    if tuple(mesh.axis_names) != ("x", "y"):
        return None
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n_ranks = px * py
    if n_ranks < 2:
        return None
    if x.dtype != np.complex128 or face.dtype != np.complex128:
        return None
    nk, _, ns, n_x = map(int, x.shape)
    if ns not in (1, 2, 4) or n_x != int(n):
        return None
    kq_h = np.asarray(t["kq_h"], dtype=np.int32)
    n_q = int(kq_h.shape[0])
    size = _padded_extent(int(n), mesh)
    if (tuple(face.shape) != (n_q, size, size)
            or tuple(face.sharding.spec) != (None, "x", "y")):
        return None
    c_b = t["c_b"]
    n_probes = int(c_b.shape[1])
    if n_probes < 1:
        return None

    left = tuple(int(v) for v in problem.left)
    right = tuple(int(v) for v in problem.right)
    n_occ = int(problem.n_occ)
    has_v = bool(t.get("has_vertex", False)) and ns == 4
    room = _face_room_bytes(mesh, card)

    # Schedule A: remainder-1 real-TRIM split (n_q % P == 1, q = 0 is Gamma).
    sched = ""
    if (real_trim_q and n_q >= 2 and (n_q % n_ranks == 1)
            and np.array_equal(kq_h[0], np.arange(nk, dtype=np.int32))):
        q_per_rank = (n_q - 1) // n_ranks
        if not _schedule_a_fits(face, x, c_b, n_ranks, q_per_rank, room):
            return None
        key = ("split_rem1_grad", mesh, left, right, n_occ, int(n), n_q, n_probes, has_v)
        if key not in _PROGRAMS:
            _PROGRAMS[key] = _program_rem1(mesh, left, right, n_occ, int(n), n_q, n_probes, has_vertex=has_v)
        prog = _PROGRAMS[key]
        sched = "A"
    # Schedule B: P > n_q probe-parallel owner split (eliminates idle GPUs while
    # staying gated on P <= max(64, 4 * n_q) to prevent multi-TB dummy all_to_all at P=4096).
    elif n_q < n_ranks <= max(64, 4 * n_q) and n_probes >= 2:
        if not _schedule_b_fits(face, x, c_b, n_ranks, room, n_q=n_q):
            return None
        trim_mask_h = (
            np.asarray(t["trim_h"], dtype=bool)
            if "trim_h" in t
            else _trim_q_mask(kq_h, np.asarray(problem.kpts, dtype=np.float64))
        )
        q_of_rank_h, p_lo_h, p_hi_h, max_lp = _probe_parallel_plan(n_q, n_probes, n_ranks, trim_mask_h)
        key = (
            "split_probe_grad", mesh, left, right, n_occ, int(n), n_q, n_probes,
            tuple(int(v) for v in q_of_rank_h),
            tuple(int(v) for v in p_lo_h),
            tuple(int(v) for v in p_hi_h),
            tuple(bool(v) for v in trim_mask_h),
            bool(real_trim_q),
            has_v,
        )
        if key not in _PROGRAMS:
            _PROGRAMS[key] = _program_probe_parallel(
                mesh, left, right, n_occ, int(n), n_q,
                q_of_rank_h, p_lo_h, p_hi_h, max_lp, trim_mask_h, bool(real_trim_q),
                has_vertex=has_v,
            )
        prog = _PROGRAMS[key]
        sched = "B"
    else:
        return None

    if has_v:
        j, gx, ok = prog(x, face, t["kq_b"], c_b, t["wv_b"], t["wx_b"], t["qv_b"], ridge)
    else:
        j, gx, ok = prog(x, face, t["kq_b"], c_b, t["wv_b"], t["wx_b"], ridge)
    if sched == "B":
        # Schedule B handles non-real TRIM faces in-device via lax.cond, and the
        # caller checks finiteness of j immediately after pull; skip the redundant host sync.
        _safe_delete_arr(ok)
        return (j, gx)
    accepted = False
    try:
        accepted = bool(np.asarray(ok.addressable_data(0)))
        return (j, gx) if accepted else None
    finally:
        _safe_delete_arr(ok)
        if not accepted:
            _safe_delete_arr(j)
            _safe_delete_arr(gx)
