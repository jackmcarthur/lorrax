"""Coulomb-coloured probes of the pair-density space for the refinement objective.

The trace ``tr[(1 - Pi_q) V_q]``, ``V_q = Z_q^dag v_q Z_q``, is estimated from probe fields
``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)`` whose covariance is ``diag(v_q(G))``: with the couplings
``c_p[P] = <rho_P | w_p>`` one has ``E[sum_p c_p c_p^dag] = V_q`` (Eqs. 6-7).  ``draw_probes`` draws ``xi`` (host);
``project_probes`` is the mesh program that projects them onto the pair densities.  The interaction ``v_q(G)`` is
data (``sqrt_v``, from the ``vcoul`` service, head and truncation as GW uses them): no Coulomb formula lives here.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import io_callback
from jax.sharding import NamedSharding, PartitionSpec

from common.collectives import device_put_process_local
from common.fft_helpers import local_fftn3, local_ifftn3
from .refine_objective import k_minus_q

_STREAM = 777       # offset of the generator seed: the stream of the measured runs of the speed campaign
_BATCH_BYTES = 5e9  # product boxes of one probe batch per device (the speed campaign's value on an 80 GB A100)
_BLOCK_BYTES = 12e9  # left-band boxes held at once per device (box and its transform, every q of the k): CrI3 at
                     # 80 x 80 x 250, 144 left bands, 9 q (a file without stored operations) needed 119 GB compiled
_KERNEL: dict = {}  # one entry: the projection program of the present reader, mesh and shapes


def _blocks(nl: int, nq: int, ns: int, m_r: int, n_p: int):
    """``(lb, nlb, pb, nbt)``: left bands per block and blocks, probes per batch and batches.

    The left window is cut into ``nlb`` blocks of ``lb`` bands so that the boxes of one block for every q of a k
    (``2 nq lb ns m_r`` complex numbers: the box and its inverse transform) stay within ``_BLOCK_BYTES``; a probe
    batch of ``pb`` probes against one block stays within ``_BATCH_BYTES``.  A window that fits is one block, and the
    arithmetic is then the same as without blocks.
    """
    per_band = 2 * nq * ns * m_r * 16
    lb = int(min(nl, max(1, _BLOCK_BYTES // per_band)))
    nlb = -(-nl // lb)
    lb = -(-nl // nlb)                                   # equal blocks, the last padded by at most nlb - 1 bands
    batch = max(1, int(_BATCH_BYTES // (lb * ns * m_r * 16)))
    nbt = -(-n_p // min(batch, n_p))
    pb = -(-n_p // nbt)
    return lb, nlb, pb, nbt


def draw_probes(sqrt_v, *, n_random: int, n_det: int, seed: int) -> np.ndarray:
    """Probe amplitudes ``xi (n_q, n_det + n_random, n_g) complex128``, deterministic probes first.

    ``sqrt_v (n_q, n_g) float64`` is ``sqrt(v_q(G))`` on the pair sphere (bohr; 0 on dead slots).  Deterministic
    probe ``j`` of a q is the unit vector on its ``j``-th largest ``v_q(G)`` (the head at q = 0), carried exactly
    instead of sampled; the random probes have independent unit-modulus phases ``/ sqrt(n_random)`` on every other
    G.  Host numpy, same on every rank.  For ``n_random >= 1``: ``sum_p |xi[q, p, G]|^2 == v_q(G)`` exactly.
    """
    sqrt_v = np.asarray(sqrt_v, dtype=np.float64)
    n_q, n_g = sqrt_v.shape
    top = np.argsort(-sqrt_v, axis=1, kind="stable")[:, :n_det]
    rng = np.random.default_rng(int(seed) + _STREAM)
    xi = np.zeros((n_q, n_det + n_random, n_g), dtype=np.complex128)
    if n_random:
        xi[:, n_det:] = np.exp(2j * np.pi * rng.random((n_q, n_random, n_g))) / np.sqrt(n_random)
    for j in range(n_q):
        xi[j][:, top[j]] = 0.0
        xi[j, np.arange(n_det), top[j]] = 1.0
    return xi * sqrt_v[:, None, :]


# ── index tables (host, small) ───────────────────────────────────────────────────────────────────────────────────────
def _flat(g, grid):
    """Signed integer G ``(..., 3)`` -> flat C-order index of ``G mod grid``, ``(...,)`` int32."""
    n = np.asarray(grid, np.int64)
    g = np.asarray(g, np.int64)
    return (((g[..., 0] % n[0]) * n[1] + (g[..., 1] % n[1])) * n[2] + (g[..., 2] % n[2])).astype(np.int32)


def _smooth(n):
    """Smallest integer ``>= n`` with prime factors 2, 3, 5, 7 only."""
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _umklapp(kpts, qpts, kq):
    """``kinv[j, kp]`` = the k with ``kq[j, k] = kp`` and ``g0[j, kp] = k + q_j - k_kp`` (integers): ``(n_q, n_k)``,
    ``(n_q, n_k, 3)``.  ``kpts`` are exact grid nodes, so ``g0`` is an integer to rounding."""
    kinv = k_minus_q(kq)
    kpts = np.asarray(kpts, np.float64)
    d = kpts[kinv] + np.asarray(qpts, np.float64)[:, None, :] - kpts[None, :, :]
    g0 = np.rint(d)
    if np.abs(d - g0).max() > 1e-9:                     # exact nodes: rounding of rationals, ~1e-16
        raise ValueError(f"GATE refine_kq_table: got k + q - k[kq] off the integers by {np.abs(d - g0).max():.1e}; "
                         "want a reciprocal lattice vector for every (q, k); why: the umklapp of the projection is an "
                         "integer shift of the sphere; fix: pass the exact grid nodes as kpts and qpts.")
    return kinv.astype(np.int32), g0.astype(np.int64)


def _alias_free_box(miller, live, probe_miller, kinv, g0, fft_grid):
    """Smallest FFT-friendly box on which the projection is the continuous integral (no aliasing).

    Per axis: the extent of the union, over (q, k+q), of the probe sphere and of the difference set
    ``sphere(k+q) - G0 - sphere(k)``, plus one; then no two of these vectors differ by a box period.  Where that
    exceeds the file's FFT box the file's size is kept (the same folding as the grid sum on that box).
    """
    miller = np.asarray(miller, np.int64)
    big = np.iinfo(np.int64).max
    lo = np.where(live[..., None], miller, big).min(axis=1)                       # (n_k, 3)
    hi = np.where(live[..., None], miller, -big).max(axis=1)
    p_lo, p_hi = np.min(probe_miller, axis=0), np.max(probe_miller, axis=0)
    need = np.zeros(3, np.int64)
    for j in range(len(kinv)):
        d_hi = (hi - g0[j] - lo[kinv[j]]).max(axis=0)
        d_lo = (lo - g0[j] - hi[kinv[j]]).min(axis=0)
        need = np.maximum(need, np.maximum(p_hi, d_hi) - np.minimum(p_lo, d_lo) + 1)
    return tuple(int(min(int(n), _smooth(int(x)))) for n, x in zip(fft_grid, need))


# ── the mesh program ─────────────────────────────────────────────────────────────────────────────────────────────────
def _kernel(read_psi_G, mesh, grid, shapes, left, right, nq, nbt, pb, n_p, lb, nlb):
    """Jitted ``f(kps, kinv, i_r, xi, i_s, i_l, kq) -> c (n_q, n_p, n_k, L, B)``, cached for the present reader.

    ``shapes = (n_k, n_band, n_s, n_G)``.  ``kps (nk_pad,)``, ``kinv (nk_pad, n_q)``, ``i_r (nk_pad, n_q, n_G)``
    sharded over all mesh axes (flat k); ``xi (n_q, nbt, pb, n_g)``, ``i_s (n_g,)``, ``i_l (n_k, n_G)``,
    ``kq (n_q, n_k)`` replicated.  Per right k: psi(G) of the right window at k + q and of the left window at the n_q
    partners pulled through ``io_callback(read_psi_G)``, then, block by block of ``lb`` left bands (``nlb`` blocks,
    :func:`_blocks`), ``F = FFT[IFFT[box psi_mk] IFFT[box xi_p]]`` and ``c = M_r sum_s sum_G' conj(psi_n,k+q,s(G'))
    F(G' - G0)``; the right-k blocks are re-indexed to ``c[q, p, k]`` inside the same program, sharded on q when the
    device count divides n_q, else replicated.
    """
    n_k, _, ns, ng = shapes
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    nl_pad = lb * nlb
    key = (id(read_psi_G), mesh, tuple(grid), tuple(shapes), tuple(left), tuple(right), nq, nbt, pb, n_p, lb, nlb)
    hit = _KERNEL.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]
    _KERNEL.clear()
    n1, n2, n3 = grid
    m_r = n1 * n2 * n3
    sds_r = jax.ShapeDtypeStruct((nb, ns, ng), jnp.complex128)
    sds_l = jax.ShapeDtypeStruct((nq, nl, ns, ng), jnp.complex128)
    fetch_r = lambda kp: np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128)
    fetch_l = lambda ks: np.stack([np.asarray(read_psi_G(int(k))[l0:l1], np.complex128) for k in np.asarray(ks)])
    jj = jnp.repeat(jnp.arange(nq), nbt)
    bb = jnp.tile(jnp.arange(nbt), nq)

    def body(kps, kinv, i_r, xi, i_s, i_l):
        def one_kp(a):
            kp, ks, ir = a
            cr = io_callback(fetch_r, sds_r, kp, ordered=False)                       # (B, n_s, n_G) at k + q
            cl = io_callback(fetch_l, sds_l, ks, ordered=False)                       # (n_q, L, n_s, n_G) at k
            crc = jnp.conj(cr.reshape(nb, ns * ng)).T
            if nl_pad > nl:                                                           # zero bands: zero couplings
                cl = jnp.pad(cl, ((0, 0), (0, nl_pad - nl), (0, 0), (0, 0)))
            il = i_l[ks]

            def one_block(cb):                                                        # (n_q, lb, n_s, n_G)
                box = jax.vmap(lambda c, i: jnp.zeros((lb, ns, m_r), c.dtype).at[:, :, i].add(c))(cb, il)
                u = local_ifftn3(box.reshape(nq, lb, ns, n1, n2, n3))

                def one_task(t):
                    j, b = t
                    wb = jnp.zeros((pb, m_r), cb.dtype).at[:, i_s].add(xi[j, b])
                    w = local_ifftn3(wb.reshape(pb, n1, n2, n3))
                    f = local_fftn3(w[:, None, None] * u[j][None]).reshape(pb * lb, ns, m_r)
                    t_g = jnp.take(f, ir[j], axis=-1).reshape(pb * lb, ns * ng)
                    return (m_r * (t_g @ crc)).reshape(pb, lb, nb)

                return lax.map(one_task, (jj, bb))                                    # (n_q nbt, pb, lb, B)

            if nlb == 1:
                return one_block(cl)
            o = lax.map(one_block, jnp.moveaxis(cl.reshape(nq, nlb, lb, ns, ng), 1, 0))   # (nlb, n_q nbt, pb, lb, B)
            return jnp.moveaxis(o, 0, 2).reshape(nq * nbt, pb, nl_pad, nb)[:, :, :nl]

        return lax.map(one_kp, (kps, kinv, i_r))

    sh, rep = PartitionSpec(tuple(mesh.axis_names)), PartitionSpec()
    project = shard_map(body, mesh=mesh, in_specs=(sh, sh, sh, rep, rep, rep), out_specs=sh, check_vma=False)

    def program(kps, kinv, i_r, xi, i_s, i_l, kq):
        o = project(kps, kinv, i_r, xi, i_s, i_l)                                     # (nk_pad, nq nbt, pb, L, B)
        o = jnp.transpose(o[:n_k].reshape(n_k, nq, nbt * pb, nl, nb)[:, :, :n_p], (1, 2, 0, 3, 4))
        return jnp.take_along_axis(o, kq[:, None, :, None, None], axis=2)              # c[j, p, k] = o[j, p, k+q]

    out_sh = NamedSharding(mesh, sh if nq % mesh.devices.size == 0 else rep)
    f = jax.jit(program, out_shardings=out_sh)
    _KERNEL[key] = (read_psi_G, f)
    return f


def project_probes(problem, qpts, probe_miller, xi, *, fft_grid, mesh):
    """Couplings ``c (n_q, P, n_k, L, B) complex128`` of the probes ``xi (n_q, P, n_g)`` (Eq. 6).

    ``c[q, p, k, m, n] = (1 / N_r) sum_r psi_mk(r) conj(psi_n,k+q(r)) w_p(r)``,
    ``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)``, evaluated as
    ``c = M_r sum_s sum_G' conj(psi_n,k+q,s(G')) F(G' - G0)``, ``F = FFT[IFFT[box psi_mk] IFFT[box xi_p]]``,
    ``G0 = k + q - k[kq]`` (exact integers), on the alias-free box (``_alias_free_box``, at most ``fft_grid``),
    so the number is the continuous integral.  ``problem``: a ``refine_objective.RefineProblem`` (its reader, tables,
    ``kq`` and windows; couplings unused); ``qpts (n_q, 3)`` crystal, the q of ``problem.kq``; ``probe_miller
    (n_g, 3)`` int32 the pair sphere.  Every FFT is ``common.fft_helpers.local_{i,}fftn3`` inside the ``shard_map``.
    Sharding: the right k over all mesh axes by name; the result is sharded on q over all mesh axes when the device
    count divides ``n_q``, else replicated (the objective pads q itself); never gathered to the host.
    """
    left = tuple(int(a) for a in problem.left)
    right = tuple(int(a) for a in problem.right)
    miller, live = np.asarray(problem.miller), np.asarray(problem.live, bool)
    n_k, n_g_sph = live.shape
    nq, n_p, ng = xi.shape
    kinv, g0 = _umklapp(problem.kpts, qpts, problem.kq)
    grid = _alias_free_box(miller, live, np.asarray(probe_miller, np.int64), kinv, g0, fft_grid)
    m_r = int(np.prod(grid))
    n_band, n_s = np.shape(problem.read_psi_G(0))[:2]
    nl = left[1] - left[0]
    lb, nlb, pb, nbt = _blocks(nl, nq, n_s, m_r, n_p)
    nk_pad = -(-n_k // mesh.devices.size) * mesh.devices.size
    kps = np.arange(nk_pad, dtype=np.int32) % n_k                 # pad rows repeat real k; dropped in the program
    i_r = np.transpose(_flat(miller[None] - g0[:, :, None, :], grid), (1, 0, 2))               # (n_k, n_q, n_G)
    xi_b = np.zeros((nq, nbt * pb, ng), np.complex128)
    xi_b[:, :n_p] = xi
    by_k, rep = NamedSharding(mesh, PartitionSpec(tuple(mesh.axis_names))), NamedSharding(mesh, PartitionSpec())
    f = _kernel(problem.read_psi_G, mesh, grid, (n_k, n_band, n_s, n_g_sph), left, right, nq, nbt, pb, n_p, lb, nlb)
    return f(device_put_process_local(kps, by_k), device_put_process_local(np.ascontiguousarray(kinv.T[kps]), by_k),
             device_put_process_local(np.ascontiguousarray(i_r[kps]), by_k),
             device_put_process_local(xi_b.reshape(nq, nbt, pb, ng), rep),
             device_put_process_local(_flat(probe_miller, grid), rep),
             device_put_process_local(_flat(miller, grid), rep),
             device_put_process_local(np.asarray(problem.kq, np.int32), rep))
