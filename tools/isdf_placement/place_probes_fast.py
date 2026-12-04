"""place_probes_fast: the probe projection of ``place_lib.Probes`` on the plane-wave sphere (speed campaign, lane P,
2026-12-03).  Same probes, same draw order, same numbers (check: ``t21_probes_fast.py``), without psi of the right
window on the FFT grid and with a GEMM n_r / N_G times smaller.

Conventions of ``place_lib`` (module docstring there).  With ``psi_nk(u) = n_r^-1/2 sum_G c_nk(G) e^{2 pi i (k+G).u}``,
``w_p(u) = e^{2 pi i q.u} sum_G'' xi_p(G'') e^{2 pi i G''.u}`` (xi on the pair sphere of q, sqrt(v_q) folded in) and
``kp = [k+q] = k + q - G0`` (G0 the integer umklapp vector), the reference ``place_lib._project`` computes

    c_p[k, m, n] = sum_{s, r} psi_mks(r) w_p(r) conj(psi_n,kp,s(r))                 (r over the FFT grid, n_r points)

Insert the plane-wave sum of the RIGHT band only.  The Bloch phases cancel up to e^{2 pi i G0.u} and

    c_p[k, m, n] = M_r sum_s sum_{G' in sphere(kp)} conj(c_n,kp,s(G')) F_pms(G' - G0),                      (P1)
    F_pms = FFT_M[ IFFT_M[box c_mks] * IFFT_M[box xi_p] ]                                                    (P2)

(``FFT_M`` / ``IFFT_M`` NumPy-normalised transforms on a grid of M_r points, ``box`` the scatter of sphere
coefficients to G mod M).  On M = the FFT grid of the file this is the reference number to rounding (Parseval on the
discrete grid, no band-limit assumption).  It is also the same number on ANY grid on which the pair sphere of q and
the difference set sphere(kp) - G0 - sphere(k) do not alias onto each other (``exact_grid``): the reference is then
the continuous integral and so is (P1).  Cost per (q, k): P L n_s FFTs of M_r points and one GEMM
(P L) x (n_s N_G) x B, against the reference's (P L) x (n_s n_r) x B GEMM and B n_s FFTs.
The reference multiplies Bloch phases of the k-points as stored in the file; (P1) uses the integer G0.  If the file
holds k to 9 digits (hBN 3x3x2: 0.333333333) the two differ at that level (measured 8.7e-10), not at 1e-15.

Written out, (P2) is a circular convolution, and the same number is (method "dense", EXPERIMENTAL)

    c_p[k, m, n] = sum_s sum_{G in sphere(k)} sum_{G' in sphere(kp)} c_mks(G) xi_p^box(G' - G0 - G) conj(c_n,kp,s(G'))   (P3)

with ``xi_p^box`` the pair-sphere amplitudes scattered on the file grid (index mod grid): a gather and two GEMMs,
no pair-size FFT.  Status of "dense" (2026-12-03): equal to the reference on one device; on four HOST devices with
nine or more probe batches the first probe of every batch came out wrong (cause not found), so every use must be
checked against "fft" (``lane/P_nio_time.py`` does, row field ``rel_diff``).

Distribution (LORRAX form; ``project``): the flat axis of the RIGHT k-point kp is sharded over the mesh axes
('x', 'y'); inside ``shard_map`` a ``lax.map`` over the local kp pulls psi(G) of the right window at kp ONCE and the
left windows of the n_q partner k through ``io_callback`` (host store, never a jit argument), and a second ``lax.map``
runs over (q, probe batch).  PROTOTYPE MARK: the transforms below call ``jnp.fft`` directly; in a LORRAX stage they go
through ``LocalFourierPlan`` (sphere <-> box), the one FFT path.

Public functions: ``exact_grid``, ``draw_xi``, ``project``, ``fast_probes`` (the drop-in for ``place_lib.Probes`` /
``place_nio.make_probes``), ``q_stars`` (irreducible q with multiplicities, for objectives on orbit-closed sets),
``rank_profile`` (singular values of c_q[p, k] as a (P L) x B matrix).
"""
from __future__ import annotations

import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.experimental import io_callback
from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS

import place_lib as pl

_AX = ("x", "y")
_KERNELS = {}


# ─────────────────────────────────────────────────────────────────────────────
# index tables (host, small)
# ─────────────────────────────────────────────────────────────────────────────
def _signed(flat, grid):
    """Flat C-order FFT-box index -> signed integer G (``np.fft.fftfreq`` layout).  (...,) -> (..., 3)."""
    n = np.asarray(grid, np.int64)
    flat = np.asarray(flat, np.int64)
    i = np.stack([flat // (n[1] * n[2]), (flat // n[2]) % n[1], flat % n[2]], axis=-1)
    return (i + n // 2) % n - n // 2


def _flat(g, grid):
    """Signed integer G (..., 3) -> flat C-order index of G mod grid, (...,) int32."""
    n = np.asarray(grid, np.int64)
    g = np.asarray(g, np.int64)
    return (((g[..., 0] % n[0]) * n[1] + (g[..., 1] % n[1])) * n[2] + (g[..., 2] % n[2])).astype(np.int32)


def _umklapp(ctx, qs):
    """``kinv[j, kp]`` = the k with ctx.kq[qs[j], k] = kp, and ``g0[j, kp]`` = k + q - kp (integers).  (nq, nk), (nq, nk, 3)."""
    kq = np.asarray(ctx.kq)[np.asarray(qs)]
    kinv = np.argsort(kq, axis=1)
    kp_of = np.take_along_axis(kq, kinv, axis=1)
    assert np.array_equal(kp_of, np.broadcast_to(np.arange(kq.shape[1]), kq.shape)), "k -> [k+q] is not a bijection"
    kpts = np.asarray(ctx.wfn.kpts, float)
    d = kpts[kinv] + np.asarray(ctx.qs, float)[np.asarray(qs)][:, None, :] - kpts[None, :, :]
    g0 = np.rint(d)
    assert np.abs(d - g0).max() < 1e-6, "k + q - [k+q] is not a reciprocal lattice vector"
    return kinv.astype(np.int32), g0.astype(np.int64)


def _smooth(n):
    """Smallest integer >= n with prime factors 2, 3, 5, 7 only."""
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def exact_grid(ctx, q_subset=None):
    """Smallest FFT-friendly grid on which Eq. (P1) equals the reference on the file's FFT grid.

    Per axis i: ``need_i`` = (extent of the union over (q, kp) of the pair sphere of q and of the difference set
    sphere(kp) - G0 - sphere(k)) + 1; then no two of these vectors differ by a multiple of the grid, the sum over r
    is the continuous integral, on the new grid AND on the file's.  Returned: ``min(n_i, smooth(need_i))`` per axis
    (if ``need_i > n_i`` the file's own size is kept on that axis: same folding as the reference, still exact).

    Returns ``(grid (3,) tuple, need (3,) tuple)``.
    """
    qs = list(range(len(ctx.qs))) if q_subset is None else [int(q) for q in q_subset]
    w = ctx.wfn
    g = np.asarray(ctx.store.g, np.int64)                                       # (nk, ngmax, 3), pads 0
    lo = np.array([g[ik, :w.ngk[ik]].min(axis=0) for ik in range(w.nk)])        # (nk, 3)
    hi = np.array([g[ik, :w.ngk[ik]].max(axis=0) for ik in range(w.nk)])
    kinv, g0 = _umklapp(ctx, qs)
    live = np.asarray(ctx.live)[qs] > 0
    gs = _signed(np.asarray(ctx.sph)[qs], ctx.grid)                             # (nq, ng, 3)
    need = np.zeros(3, np.int64)
    for j in range(len(qs)):
        p_lo, p_hi = gs[j][live[j]].min(axis=0), gs[j][live[j]].max(axis=0)
        d_hi = (hi - g0[j] - lo[kinv[j]]).max(axis=0)                           # sphere(kp) - G0 - sphere(k), (3,)
        d_lo = (lo - g0[j] - hi[kinv[j]]).min(axis=0)
        need = np.maximum(need, np.maximum(p_hi, d_hi) - np.minimum(p_lo, d_lo) + 1)
    grid = tuple(int(min(n, _smooth(int(x)))) for n, x in zip(ctx.grid, need))
    return grid, tuple(int(x) for x in need)


def q_stars(qs, R):
    """Stars of the q list under the point group, ``q' = q @ R[s]`` mod 1 (fractional reciprocal coordinates).

    On an orbit-closed point set the per-q terms of J_v and J_x are equal inside a star when the probes of star
    mates are images of each other, so an objective over the representatives with ``c`` scaled by sqrt(multiplicity)
    is the full sum.  Returns ``(representative indices (n_star,), multiplicities (n_star,), star id (nq,))``.
    """
    qs = np.asarray(qs, float)
    sid, reps, mult = -np.ones(len(qs), int), [], []
    for i in range(len(qs)):
        if sid[i] >= 0:
            continue
        d = (qs[i] @ np.asarray(R, float))[:, None, :] - qs[None, :, :]
        hit = np.unique(np.where(np.max(np.abs(d - np.round(d)), axis=2) < 1e-6)[1])
        sid[hit] = len(reps)
        reps.append(i)
        mult.append(len(hit))
    return reps, np.array(mult, float), sid


# ─────────────────────────────────────────────────────────────────────────────
# the draw (the statements of place_lib.Probes.draw, so that seeds mean the same probes)
# ─────────────────────────────────────────────────────────────────────────────
def draw_xi(ctx, qs, n_rand=32, n_det=1, seed=0, weight="coulomb"):
    """Probe amplitudes on the pair sphere, sqrt(weight) folded in: ``xi (nq, n_rand + n_det, ng)`` complex
    (deterministic probes first), with ``(v, live, top)`` as ``Probes._v``, ``_live``, ``_top``."""
    live = np.asarray(ctx.live)[qs]
    v = np.asarray(ctx.vq)[qs] if weight == "coulomb" else live.copy()
    top = np.argsort(-v, axis=1)[:, :n_det]
    nq, ng = v.shape
    rng = np.random.default_rng(int(seed) + 777)
    xi = np.zeros((nq, n_rand + n_det, ng), complex)
    if n_rand:
        ph = np.exp(2j * np.pi * rng.random((nq, n_rand, ng))) / np.sqrt(n_rand)
        ph = ph * live[:, None, :]
        for j in range(nq):
            ph[j][:, top[j]] = 0.0
        xi[:, n_det:] = ph
    for j in range(nq):
        xi[j, np.arange(n_det), top[j]] = 1.0
    return xi * np.sqrt(v)[:, None, :], v, live, top


# ─────────────────────────────────────────────────────────────────────────────
# the sharded kernel
# ─────────────────────────────────────────────────────────────────────────────
def default_mesh(n_dev=None):
    """Mesh with axes ('x', 'y') over the first ``n_dev`` devices (all by default): 1x1, 2x1 or 2x2."""
    dev = jax.devices()
    n = len(dev) if n_dev is None else int(n_dev)
    px = 2 if n >= 2 else 1
    return Mesh(np.array(dev[:n]).reshape(px, n // px), _AX)


def _kernel(ctx, mesh, grid, nq, nbt, pb, method="fft"):
    """Jitted ``f(kps, kinv, a_r, xi, i_s, a_l) -> out (nk_pad, nq nbt, pb, nl, nb)`` sharded on axis 0 (kp).

    kps (nk_pad,) int32 [x,y]: right k-points; kinv (nk_pad, nq) [x,y]: partner k per q; xi (nq, nbt, pb, ng)
    replicated; i_s (nq, ng) replicated: flat grid index of the pair sphere.
    method "fft"   (Eqs. P1, P2): a_r = i_r (nk_pad, nq, ngmax) [x,y], flat grid index of G' - G0 for the sphere of
                   kp; a_l = i_l (nk, ngmax) replicated, flat index of the sphere of k.
    method "dense" (Eq. P3, no FFT of pair size, file grid only): a_r = g0 (nk_pad, nq, 3) [x,y]; a_l = g (nk, ngmax, 3)
                   replicated, the integer G of every sphere.
    """
    key = (id(ctx), tuple(mesh.devices.flat), tuple(grid), nq, nbt, pb, method)
    if key in _KERNELS:
        return _KERNELS[key]
    nl, nb, ns = ctx.nl, ctx.nb, ctx.wfn.ns
    if not hasattr(ctx, "_c_host"):                                 # the host psi(G) store read by the callbacks
        ctx._c_host = np.asarray(ctx.store.c)                       # (nk, nb, ns, ngmax)
    c_host = ctx._c_host
    ngmax = c_host.shape[-1]
    n1, n2, n3 = grid
    m_r = n1 * n2 * n3
    sds_r = jax.ShapeDtypeStruct((nb, ns, ngmax), c_host.dtype)
    sds_l = jax.ShapeDtypeStruct((nq, nl, ns, ngmax), c_host.dtype)
    fetch_r = lambda kp: c_host[int(kp)]
    fetch_l = lambda ks: np.ascontiguousarray(c_host[np.asarray(ks), :nl])
    jj = jnp.repeat(jnp.arange(nq), nbt)
    bb = jnp.tile(jnp.arange(nbt), nq)
    ax = (-3, -2, -1)

    def body_dense(kps, kinv, g0, xi, i_s, g):
        def one_kp(a):
            kp, ks, g0_row = a
            cr = io_callback(fetch_r, sds_r, kp)                    # right window at kp, (nb, ns, ngmax)
            cl = io_callback(fetch_l, sds_l, ks)                    # left windows at the nq partner k
            crc = jnp.conj(cr.reshape(nb, ns * ngmax)).T

            def one_task(t):
                j, b = t
                xb = jnp.zeros((pb, m_r), cl.dtype).at[:, i_s[j]].add(xi[j, b])
                d = g[kp][None, :, :] - g0_row[j][None, None, :] - g[ks[j]][:, None, :]     # G' - G0 - G, [G, G']
                idx = ((d[..., 0] % n1) * n2 + d[..., 1] % n2) * n3 + d[..., 2] % n3
                xm = jnp.take(xb, idx.reshape(-1), axis=1).reshape(pb, ngmax, ngmax)        # xi_p(G' - G0 - G)
                t_g = jnp.einsum("msg,pgh->pmsh", cl[j], xm).reshape(pb * nl, ns * ngmax)
                return (t_g @ crc).reshape(pb, nl, nb)                                      # Eq. (P3)

            return jax.lax.map(one_task, (jj, bb))

        return jax.lax.map(one_kp, (kps, kinv, g0))

    def body(kps, kinv, i_r, xi, i_s, i_l):
        def one_kp(a):
            kp, ks, ir = a
            cr = io_callback(fetch_r, sds_r, kp)                    # right window at kp, (nb, ns, ngmax)
            cl = io_callback(fetch_l, sds_l, ks)                    # left windows at the nq partner k
            crc = jnp.conj(cr.reshape(nb, ns * ngmax)).T
            box = jax.vmap(lambda c, i: jnp.zeros((nl, ns, m_r), c.dtype).at[:, :, i].add(c))(cl, i_l[ks])
            u = jnp.fft.ifftn(box.reshape(nq, nl, ns, n1, n2, n3), axes=ax)          # PROTOTYPE: LocalFourierPlan

            def one_task(t):
                j, b = t
                wb = jnp.zeros((pb, m_r), cl.dtype).at[:, i_s[j]].add(xi[j, b])
                w = jnp.fft.ifftn(wb.reshape(pb, n1, n2, n3), axes=ax)               # PROTOTYPE: LocalFourierPlan
                f = jnp.fft.fftn(w[:, None, None] * u[j][None], axes=ax).reshape(pb * nl, ns, m_r)   # Eq. (P2)
                t_g = jnp.take(f, ir[j], axis=-1).reshape(pb * nl, ns * ngmax)
                return (m_r * (t_g @ crc)).reshape(pb, nl, nb)                       # Eq. (P1)

            return jax.lax.map(one_task, (jj, bb))

        return jax.lax.map(one_kp, (kps, kinv, i_r))

    sh = PS(_AX)
    f = jax.jit(shard_map(body if method == "fft" else body_dense, mesh=mesh,
                          in_specs=(sh, sh, sh, PS(), PS(), PS()), out_specs=sh))
    _KERNELS[key] = f
    return f


@jax.jit
def _assemble(out, kq_sel):
    """out (nk, nq, P, nl, nb) indexed [kp, j, p] -> c (nq, P, nk, nl, nb) indexed [j, p, k] with kp = kq_sel[j, k]."""
    o = jnp.transpose(out, (1, 2, 0, 3, 4))
    return jnp.take_along_axis(o, kq_sel[:, None, :, None, None], axis=2)


def project(ctx, xi, qs, grid=None, batch=None, mesh=None, stats=None, method="fft"):
    """c[j, p, k, m, n] of ``place_lib`` for probe amplitudes ``xi (nq, P, ng)`` on the q indices ``qs``.

    method "fft": Eqs. (P1), (P2);  "dense": Eq. (P3), the convolution as a GEMM with xi_p(G' - G0 - G), exact on
           the file grid for any spheres, cost P L n_s N_G^2 per (q, k) and no pair-size FFT
    grid   None: ``exact_grid(ctx, qs)``;  "full": the FFT grid of the file;  or a 3-tuple ("dense": file grid)
    batch  probes per batch (None: about 5 GB of products per device)
    mesh   ``jax.sharding.Mesh`` with axes ('x', 'y') (None: all devices)
    stats  optional dict, filled with ``grid``, ``batch``, ``n_dev``, ``t_tables``, ``t_kernel`` (seconds; the
           first call of a kernel includes its compilation)
    Returns c (nq, P, nk, nl, nb) complex128 on the default device.
    """
    t0 = time.time()
    qs = [int(q) for q in qs]
    grid = exact_grid(ctx, qs)[0] if grid is None else tuple(ctx.grid) if isinstance(grid, str) else tuple(grid)
    if method == "dense":
        grid = tuple(ctx.grid)
    mesh = default_mesh() if mesh is None else mesh
    n_dev = mesh.devices.size
    nq, n_p, ng = xi.shape
    nk, nl, ns = ctx.wfn.nk, ctx.nl, ctx.wfn.ns
    m_r = int(np.prod(grid))
    if batch is None:
        per = nl * ns * m_r * 16 if method == "fft" else int(ctx.store.g.shape[1]) ** 2 * 16
        batch = max(1, int(5e9 // per))
    nbt = -(-n_p // min(batch, n_p))
    pb = -(-n_p // nbt)
    kinv, g0 = _umklapp(ctx, qs)                                    # (nq, nk), (nq, nk, 3)
    g = np.asarray(ctx.store.g, np.int64)                           # (nk, ngmax, 3)
    i_s = _flat(_signed(np.asarray(ctx.sph)[qs], ctx.grid), grid)   # (nq, ng)
    if method == "fft":
        a_l = _flat(g, grid)                                                                 # (nk, ngmax)
        a_r = np.transpose(_flat(g[None, :, :, :] - g0[:, :, None, :], grid), (1, 0, 2))     # (nk, nq, ngmax)
    else:
        a_l, a_r = g.astype(np.int32), np.transpose(g0, (1, 0, 2)).astype(np.int32)          # (nk, ngmax, 3), (nk, nq, 3)
    xi_b = np.zeros((nq, nbt * pb, ng), complex)
    xi_b[:, :n_p] = xi
    nk_pad = -(-nk // n_dev) * n_dev
    kps = np.arange(nk_pad, dtype=np.int32) % nk                    # pad rows repeat real k-points; dropped below
    shard = NamedSharding(mesh, PS(_AX))
    put = lambda a: jax.device_put(jnp.asarray(a), shard)
    f = _kernel(ctx, mesh, grid, nq, nbt, pb, method)
    t1 = time.time()
    out = f(put(kps), put(kinv.T[kps]), put(a_r[kps]), jnp.asarray(xi_b.reshape(nq, nbt, pb, ng)), jnp.asarray(i_s),
            jnp.asarray(a_l))
    out = out[:nk].reshape(nk, nq, nbt * pb, nl, ctx.nb)[:, :, :n_p]
    c = _assemble(jax.device_put(out, jax.devices()[0]), jnp.asarray(np.asarray(ctx.kq)[qs]))
    c.block_until_ready()
    if stats is not None:
        stats.update(grid=list(grid), batch=int(pb), n_batch=int(nbt), n_dev=int(n_dev), method=method, t_tables=t1 - t0,
                     t_kernel=time.time() - t1)
    return c


def fast_probes(ctx, n_rand=32, seed=0, weight="coulomb", n_det=1, q_subset=None, grid=None, batch=None, mesh=None,
                star_mult=None, method="fft"):
    """Drop-in for ``place_lib.Probes(ctx, n_rand, seed, weight, n_det, q_subset)`` / ``place_nio.make_probes``.

    Returns a ``place_lib.Probes`` object (built without its slow projection) with ``c (nq, P, nk, nl, nb)``, ``qs``,
    ``norm``, ``norm_occ``, ``n_probe``, ``xi``, ``b(pts)``, ``w_grid(j)``, and ``draw(seed)`` redrawing through the
    fast path.  Timings: ``t_draw`` (host random numbers), ``t_project``, ``stats``.
    ``star_mult (nq,)``: multiply c by sqrt(multiplicity) and the norms by the multiplicity (``q_subset`` = the star
    representatives of ``q_stars``): the objective over representatives then equals the sum over all q.
    """
    p = pl.Probes.__new__(pl.Probes)
    p.ctx, p.n_rand, p.n_det, p.weight, p.batch = ctx, int(n_rand), int(n_det), weight, batch
    p.qs = list(range(len(ctx.qs))) if q_subset is None else [int(q) for q in q_subset]
    p.n_probe = p.n_rand + p.n_det
    p.stats = {}
    mult = None if star_mult is None else np.asarray(star_mult, float)

    def draw(seed):
        t0 = time.time()
        p.xi, p._v, p._live, p._top = draw_xi(ctx, p.qs, p.n_rand, p.n_det, seed, weight)
        p.t_draw = time.time() - t0
        t0 = time.time()
        c = project(ctx, p.xi, p.qs, grid=grid, batch=batch, mesh=mesh, stats=p.stats, method=method)
        if mult is not None:
            c = c * jnp.asarray(np.sqrt(mult))[:, None, None, None, None]
        p.c = c
        a2 = jnp.abs(c) ** 2
        p.norm = np.asarray(jnp.sum(a2, axis=(1, 2, 3, 4)))
        p.norm_occ = np.asarray(jnp.sum(a2[..., :ctx.nocc], axis=(1, 2, 3, 4)))
        p.t_project = time.time() - t0
        return p

    p.draw = draw
    return draw(seed)


def rank_profile(c, rel=(1e-2, 1e-3, 1e-4, 1e-6)):
    """Singular values of c[j, :, k] as a (P nl) x nb matrix, per (q, k).

    Returns ``dict(sv (nq, nk, min(P nl, nb)) descending, normalised to sv[..., 0] = 1;  rank (len(rel), nq, nk):
    number of singular values above rel[i];  energy_rank: number needed for 1 - rel[i]^2 of the squared norm)``.
    """
    c = np.asarray(c)
    nq, n_p, nk, nl, nb = c.shape
    sv = np.zeros((nq, nk, min(n_p * nl, nb)))
    for j in range(nq):
        for k in range(nk):
            sv[j, k] = np.linalg.svd(c[j, :, k].reshape(n_p * nl, nb), compute_uv=False)
    cum = np.cumsum(sv ** 2, axis=-1) / np.sum(sv ** 2, axis=-1, keepdims=True)
    return dict(sv=sv / sv[..., :1], rank=np.array([(sv > r * sv[..., :1]).sum(axis=-1) for r in rel]),
                energy_rank=np.array([(cum < 1.0 - r ** 2).sum(axis=-1) + 1 for r in rel]), rel=list(rel))
