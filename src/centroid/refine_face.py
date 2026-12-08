"""EXPERIMENT: the Coulomb objective and its gradient with every mu x mu object sharded over the device mesh.

The objective is the one of :mod:`centroid.refine_objective` (``J = (J_v + J_x) / 2``, Eqs. 3-5 there), to
round-off.  What changes is where things live, following the ISDF fit:

* ``X[k, b, s, mu]``: the orbitals of the (sketched) band axis at the points.  ``(n_k, n_b, n_s, N)`` with
  ``n_b`` small, so it is REPLICATED: every device holds it.  Its plane-wave coefficients or grids are the only
  wavefunction data on the devices.
* ``G[q, mu_X, nu_Y]``: the pair Gram stack, sharded ``P(None, 'x', 'y')`` (the fit's face).  Every device
  builds its own tile from ``X``; nothing is communicated:

      G_q[mu, nu] = sum_k sum_{s,t} AL_k[s mu, t nu] conj(AR_{k+q}[s mu, t nu]),
      AW_k[s mu, t nu] = sum_{b in W} conj(X[k, b, s, mu]) X[k, b, t, nu].

* the factorization, two routes (:func:`factor_route`).  ``owners``: ``distrib_la.batch_layout`` moves whole
  ``G_q`` to their q owners (route (c) of the service), where one Cholesky and two solves per q run.  ``mesh``:
  the whole mesh factors each ``G_q`` (distrib_la's cuSOLVERMp potrf on the face) and the owners receive the
  factor for the two solves; only when forced (``auto`` is ``owners``), see :func:`factor_route`.
* everything else is a contraction of ``X`` with ``(N, P)`` fields.  With ``C_mu;kmn = sum_s conj(X_L[k,m,s,mu])
  X_R[k+q,n,s,mu]`` and ``T^v[p,k,m,n] = sum_mu conj(v[mu,p]) C_mu;kmn``:

      b = C c,   a = (G + lam)^-1 b,   z = (G + lam)^-1 (b_D - G_D a),
      v^dag b = sum c T^v,   v^dag G w = sum T^v conj(T^w),   (G_D, b_D: occupied right bands only)
      cap_v = Re b^dag a,    cap_x = 2 Re a^dag b_D - a^dag G_D a,
      J_v = 1 - sum_q w_q cap_v / sum_q w_q |c|^2,   J_x likewise over the occupied pairs.

  The gradient is that of the surrogate (``a``, ``z`` held fixed)

      S = - sum_q { wv [2 Re a^dag b - a^dag (G + lam) a]
                    + wx [2 Re z^dag b - 2 Re z^dag (G + lam) a + 2 Re a^dag b_D - a^dag G_D a] },

  which needs no mu x mu object at all.

Shapes: ``couplings (n_q, P, n_k, L, B) complex128``; ``kq (n_q, n_k)``; ``rows (N, 3)`` on ``lattice``.
"""
from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, ordered_psum
from . import es_nufft as _en
from .refine_objective import RefineProblem, RefineValue

_PROGRAMS: dict = {}
_STATE: dict = {}          # 1-slot: device tables of one problem on one mesh


def _padded_extent(n: int, mesh) -> int:
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = px * py // math.gcd(px, py)
    return -(-int(n) // m) * m


# ── orbitals at the points ───────────────────────────────────────────────────────────────────────────────────────────
def _x_direct_program(mesh):
    """``X (nk_pad, n_b, n_s, N)`` and ``dX/du (nk_pad, 3, n_b, n_s, N)`` by the plane-wave sum, k-sharded: every
    device sums the plane waves of its own k."""
    key = ("x_direct", mesh)
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        def local(psi, miller, live, kpts, u):
            def one_k(a):
                c, g, lv, kv = a
                gk = g.astype(jnp.float64) + kv[None, :]                              # (n_G, 3)
                ph = jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u.T)), 0.0)  # (n_G, N)
                nb, ns, ng = c.shape
                c2 = c.reshape(nb * ns, ng)
                val = (c2 @ ph).reshape(nb, ns, -1)
                dval = jnp.stack([((c2 * ((2j * jnp.pi) * gk[:, d])[None, :]) @ ph).reshape(nb, ns, -1)
                                  for d in range(3)], axis=0)
                return val, dval
            return lax.map(one_k, (psi, miller, live, kpts))
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(),),
                                           out_specs=(P(axes), P(axes)), check_vma=False))
    return _PROGRAMS[key]


def _x_grid_program(mesh, w: int, sigma: float, chunk_bytes: int):
    """The same from grids built once (k-sharded ``U (nk_pad, N1, N2, N3, C)``): k-sharded ``X`` and ``dX``."""
    key = ("x_grid", mesh, int(w), float(sigma), int(chunk_bytes))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        beta = _en.default_beta(int(w), float(sigma))

        def local(u_grid, kpts, u):
            weights = _en.prepare_eval_weights(u, u_grid.shape[1:4], w=int(w), beta=beta, need_grad=True)

            def one_k(a):
                u_k, kv = a
                val, dval = _en.eval_and_grad_nufft(u_k, u, w=int(w), beta=beta, chunk_bytes=chunk_bytes,
                                                    weights=weights)                # (C, N), (3, C, N)
                ek = jnp.exp((2j * jnp.pi) * (u @ kv))                               # (N,)
                x = val * ek[None, :]
                dx = dval * ek[None, None, :] + (2j * jnp.pi) * kv[:, None, None] * x[None]
                return x, dx
            return lax.map(one_k, (u_grid, kpts))
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes), P(axes), P()),
                                           out_specs=(P(axes), P(axes)), check_vma=False))
    return _PROGRAMS[key]


def _everywhere(mesh):
    key = ("everywhere", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a: a, out_shardings=NamedSharding(mesh, P()))
    return _PROGRAMS[key]


# ── the pair Gram, tile by tile ──────────────────────────────────────────────────────────────────────────────────────
def _trace_g(x, kq, left, right):
    """``Re tr G_q (n_q,)`` from ``X`` alone."""
    (l0, l1), (r0, r1) = left, right
    dl = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x[:, l0:l1]), x[:, l0:l1])
    dr = jnp.einsum("knsu,kntu->kstu", jnp.conj(x[:, r0:r1]), x[:, r0:r1])
    return jnp.real(jnp.einsum("kstu,qkstu->q", dl, jnp.conj(dr[kq])))


def _gram_program(mesh, left, right, n_log: int, ridge_rel: float, stream: bool = False):
    """``G + lam (n_q, N_pad, N_pad)`` at ``P(None, 'x', 'y')``: identity on the padding, the ridge on the rest.

    The right Gram tiles of every k are kept and the left one is built k by k.  ``stream``: even the right tiles
    of every k do not fit a card beside the stack, so the right Gram of each (q, k) is rebuilt (``n_q`` times
    the Gram products, one tile of memory)."""
    key = ("gram", mesh, tuple(left), tuple(right), int(n_log), float(ridge_rel), bool(stream))
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right

        def local(x, kq, idx_x, idx_y):
            lam = (ridge_rel / n_log) * _trace_g(x, kq, left, right)                 # (n_q,)
            vi, vj = idx_x < n_log, idx_y < n_log
            xi = jnp.where(vi[None, None, None, :], x[..., jnp.minimum(idx_x, n_log - 1)], 0.0)
            xj = jnp.where(vj[None, None, None, :], x[..., jnp.minimum(idx_y, n_log - 1)], 0.0)
            eye = idx_x[:, None] == idx_y[None, :]
            diag = lambda lam_q: jnp.where(eye, jnp.where(vi, lam_q, 1.0)[:, None], 0.0).astype(x.dtype)
            if stream:
                def one_k(g_acc, a):
                    xi_l, xj_l, kp = a                                               # this k; kp (n_q,) = k + q
                    al_k = jnp.einsum("msi,mtj->sitj", jnp.conj(xi_l), xj_l)

                    def one_q(kp_q):
                        ar = jnp.einsum("nsi,ntj->sitj", jnp.conj(xi[kp_q, r0:r1]), xj[kp_q, r0:r1])
                        return jnp.einsum("sitj,sitj->ij", al_k, jnp.conj(ar))
                    return g_acc + lax.map(one_q, kp), None
                g, _ = lax.scan(one_k, lax.map(diag, lam), (xi[:, l0:l1], xj[:, l0:l1], kq.T))
                return g
            ar = lax.map(lambda a: jnp.einsum("nsi,ntj->sitj", jnp.conj(a[0]), a[1]),
                         (xi[:, r0:r1], xj[:, r0:r1]))                               # (n_k, s, I, t, J)

            def one_k_kept(g_acc, a):
                xi_l, xj_l, kp = a
                al_k = jnp.einsum("msi,mtj->sitj", jnp.conj(xi_l), xj_l)
                return g_acc + lax.map(lambda kp_q: jnp.einsum("sitj,sitj->ij", al_k, jnp.conj(ar[kp_q])), kp), None
            g, _ = lax.scan(one_k_kept, lax.map(diag, lam), (xi[:, l0:l1], xj[:, l0:l1], kq.T))
            return g
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(), P(), P("x"), P("y")),
                                           out_specs=P(None, "x", "y"), check_vma=False))
    return _PROGRAMS[key]


# ── the q owners: one Cholesky, two solves, the caps and the cotangent of X ─────────────────────────────────────────
def _q_program(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float, factored: bool = False):
    """``factored``: the stack handed in is the lower Cholesky factor (the whole-mesh route), not ``G + lam``."""
    key = ("q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), float(ridge_rel), bool(factored))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    no = max(0, min(int(n_occ), r1) - r0)
    occ = (np.arange(r1 - r0) < no).astype(np.float64)                               # (B,)

    def forms(xl, xr, v):                    # T^v (P, n_k, L, B)
        return jnp.einsum("kmsu,up,knsu->pkmn", jnp.conj(xl), jnp.conj(v), xr, optimize=True)

    def rhs(xl, xr, coef):                   # sum_kmn C_mu;kmn coef[p, k, m, n] -> (N, P)
        return jnp.einsum("kmsu,pkmn,knsu->up", jnp.conj(xl), coef, xr, optimize=True)

    def local(x, g_b, kq_b, c_b, wv_b, wx_b, real_b):
        xl = x[:, l0:l1]
        occ_j = jnp.asarray(occ)
        n_pad = g_b.shape[-1]
        eye = jnp.eye(n_pad, dtype=g_b.dtype)

        def solve_q(args):
            g, kq_row, c_q, real = args
            xr = x[kq_row][:, r0:r1]
            b = rhs(xl, xr, c_q)
            bd = rhs(xl, xr, c_q * occ_j)
            g_real = g + (1.0 - real) * eye                                          # a padded q: the identity
            chol = g_real if factored else jnp.linalg.cholesky(g_real)

            def cs(r):
                r_pad = jnp.pad(r, ((0, n_pad - n_log), (0, 0)))
                y = jax.scipy.linalg.solve_triangular(chol, r_pad, lower=True)
                return jax.scipy.linalg.solve_triangular(chol, y, lower=True, trans="C")[:n_log]
            a = cs(b)
            ta = forms(xl, xr, a)
            z = cs(bd - rhs(xl, xr, jnp.conj(ta) * occ_j))
            cap_v = jnp.sum(jnp.real(jnp.conj(b) * a))
            cap_x = 2.0 * jnp.sum(jnp.real(jnp.conj(a) * bd)) - jnp.sum(jnp.abs(ta) ** 2 * occ_j)
            return a, z, cap_v, cap_x

        a_b, z_b, cap_v, cap_x = lax.map(solve_q, (g_b, kq_b, c_b, real_b))

        def surrogate(xx):
            xl2 = xx[:, l0:l1]
            tr = _trace_g(xx, kq_b, left, right)

            def s_q(args):
                kq_row, c_q, a, z, wv, wx, tr_q = args
                xr2 = xx[kq_row][:, r0:r1]
                ta, tz = forms(xl2, xr2, a), forms(xl2, xr2, z)
                lam = (ridge_rel / n_log) * tr_q
                ab, zb = jnp.sum(c_q * ta), jnp.sum(c_q * tz)
                aga, zga = jnp.sum(jnp.abs(ta) ** 2), jnp.sum(tz * jnp.conj(ta))
                abd, agda = jnp.sum(c_q * ta * occ_j), jnp.sum(jnp.abs(ta) ** 2 * occ_j)
                aa, za = jnp.sum(jnp.abs(a) ** 2), jnp.sum(jnp.conj(z) * a)
                return -(wv * (2.0 * jnp.real(ab) - aga - lam * aa)
                         + wx * (2.0 * jnp.real(zb) - 2.0 * jnp.real(zga) - 2.0 * lam * jnp.real(za)
                                 + 2.0 * jnp.real(abd) - agda))
            return jnp.sum(lax.map(s_q, (kq_b, c_b, a_b, z_b, wv_b, wx_b, tr)))

        gx = jax.grad(surrogate)(x)
        caps = jnp.stack([jnp.sum(wv_b * cap_v), jnp.sum(wx_b * cap_x)])
        if n_dev > 1:
            gx = ordered_psum(gx, axes)
            caps = ordered_psum(caps, axes)
        return caps, gx

    by_q = P(axes)
    fn = jax.jit(shard_map(local, mesh=mesh,
                           in_specs=(P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None),
                                     by_q, by_q, by_q),
                           out_specs=(P(), P()), check_vma=False))
    _PROGRAMS[key] = fn
    return fn


# ── tables of one problem on one mesh ────────────────────────────────────────────────────────────────────────────────
def _on_this_process(a, mesh) -> np.ndarray:
    """A host copy of ``a`` on every process: a numpy array as it is; a device array that spans the processes is
    brought to every device first (one all-gather) unless it is already replicated."""
    if not isinstance(a, jax.Array):
        return np.asarray(a)
    if getattr(a, "is_fully_addressable", True):
        return np.asarray(a)
    if not getattr(a.sharding, "is_fully_replicated", False):
        a = _everywhere(mesh)(a)
    return np.asarray(a.addressable_data(0))


def _tables(problem: RefineProblem, mesh, n_log: int, orbitals):
    from distrib_la import batch_layout

    key = (id(problem.read_psi_G), id(problem.couplings), mesh, int(n_log), orbitals)
    hit = _STATE.get("tables")
    if hit is not None and hit[0] == key and hit[1] is problem.couplings:
        return hit[2]
    rep = NamedSharding(mesh, P())
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    (l0, l1), (r0, r1) = (int(v) for v in problem.left), (int(v) for v in problem.right)
    no = max(0, min(int(problem.n_occ), r1) - r0)
    kq = np.asarray(problem.kq, dtype=np.int32)
    c = np.asarray(_on_this_process(problem.couplings, mesh), dtype=np.complex128)   # (n_q, P, n_k, L, B)
    w = np.asarray(problem.q_weight, dtype=np.float64)
    norm_v = float(np.sum(w * np.sum(np.abs(c) ** 2, axis=(1, 2, 3, 4))))
    norm_x = float(np.sum(w * np.sum(np.abs(c[..., :no]) ** 2, axis=(1, 2, 3, 4)))) if no > 0 else 0.0
    wv = 0.5 * w / norm_v
    wx = 0.5 * w / norm_x if no > 0 else np.zeros_like(w)
    n_pad = _padded_extent(n_log, mesh)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    idx = np.arange(n_pad, dtype=np.int32)
    out = dict(
        kq=put(kq), n_pad=n_pad, no=no, norm_v=norm_v, norm_x=norm_x,
        idx_x=device_put_process_local(idx, NamedSharding(mesh, P("x"))),
        idx_y=device_put_process_local(idx, NamedSharding(mesh, P("y"))),
        kq_b=batch_layout(put(kq), mesh), c_b=batch_layout(put(c), mesh),
        wv_b=batch_layout(put(wv), mesh), wx_b=batch_layout(put(wx), mesh),
        real_b=batch_layout(put(np.ones(len(w))), mesh),
    )
    live = np.asarray(problem.live, dtype=bool)
    miller = np.where(live[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    nk = len(kpts)
    if orbitals == "direct":
        n_dev = int(mesh.devices.size)
        kpad = (-nk) % n_dev
        by_k = NamedSharding(mesh, P(tuple(mesh.axis_names)))
        put_k = lambda a: device_put_process_local(
            np.ascontiguousarray(np.pad(a, ((0, kpad),) + ((0, 0),) * (a.ndim - 1))), by_k)
        psi = np.stack([np.asarray(problem.read_psi_G(k), dtype=np.complex128) for k in range(nk)])
        out.update(psi=put_k(psi), miller=put_k(miller), live=put_k(live), kpts=put_k(kpts), nk=nk)
    else:
        from . import refine_objective as ro
        w_k, sigma = orbitals
        n_dev = int(mesh.devices.size)
        nk_pad = -(-nk // n_dev) * n_dev
        g_bounds = ro._g_bounds_from_miller(miller, live)
        pack = ro._nufft_pack_full(problem, mesh, "k", nk_pad, g_bounds, int(w_k), float(sigma))
        if pack[0].ndim != 5:
            raise ValueError(
                "GATE refine_face_grids: got orbital grids that do not fit the allowance of --refine-nufft; "
                "want grids built once; why: this step interpolates the orbitals from them; fix: raise the "
                "fraction, lower the oversampling, or sketch to fewer bands")
        out.update(u_grid=pack[0], kpts_k=pack[3], nk=nk, nk_pad=nk_pad)
    _STATE["tables"] = (key, problem.couplings, out)
    return out


def device_matrix_fits(n_pad: int, mesh, fraction: float = 0.5, copies: int = 4) -> bool:
    """Whether a q owner can hold ``copies`` matrices of extent ``n_pad`` in ``fraction`` of a card."""
    from .refine_objective import _rank_hbm_budget_bytes
    return copies * 16 * int(n_pad) ** 2 <= fraction * _rank_hbm_budget_bytes(mesh)


def factor_route(n_pad: int, n_q: int, mesh, route: str = "auto") -> str:
    """``"owners"``: whole ``G_q`` go to their q owners (distrib_la batch layout), one local Cholesky each.
    ``"mesh"``: the whole mesh factors each ``G_q`` (distrib_la's cuSOLVERMp potrf) and the owners get the
    factor.  ``auto`` is ``owners``: on its first GPU run (CrI3, four A100, cuSOLVERMp 0.9.1) the mesh route
    reproduced the objective with 9 q at 2187 points and returned J = 8.5e+64 with one q at 8748 and 13122
    points, so it runs only when forced, until that is understood."""
    if route not in ("auto", "owners", "mesh"):
        raise ValueError(f"face route must be auto, owners or mesh; got {route!r}")
    return "owners" if route == "auto" else route


def value_and_grad_face(problem: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                        chunk_bytes: int = 64 << 20, route: str = "auto") -> RefineValue:
    """``J``, ``J_v``, ``J_x`` and ``dJ/du (N, 3)`` at ``u = rows / lattice``; the same numbers on every rank.

    ``orbitals``: ``"direct"`` (plane-wave sum on every device) or ``(w, sigma)`` (interpolation from grids built
    once, k-sharded).  The band axis of ``problem`` is expected to be small (the band sketch): ``X`` is replicated.
    """
    from distrib_la import batch_layout

    rows = np.asarray(rows, dtype=np.int64)
    n_log = int(rows.shape[0])
    t = _tables(problem, mesh, n_log, orbitals)
    n_q = int(np.shape(problem.kq)[0])
    how = factor_route(t["n_pad"], n_q, mesh, route)
    if not device_matrix_fits(t["n_pad"], mesh, copies=4 if how == "owners" else 2):
        raise ValueError(
            f"GATE refine_face_route: got {n_log} points on the {how!r} route, whose matrices do not fit a q "
            "owner's card; want a pair Gram (owners: with its factor and working copies; mesh: its factor and one "
            "copy) inside half a card; why: the two solves per q run on the owner; fix: fewer points, or more "
            "memory per card")
    rep = NamedSharding(mesh, P())
    u = device_put_process_local(rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :], rep)
    if orbitals == "direct":
        x_k, dx_k = _x_direct_program(mesh)(t["psi"], t["miller"], t["live"], t["kpts"], u)
        x, dx_rep = _everywhere(mesh)(x_k)[:t["nk"]], _everywhere(mesh)(dx_k)[:t["nk"]]
    else:
        w_k, sigma = orbitals
        x_k, dx_k = _x_grid_program(mesh, int(w_k), float(sigma), int(chunk_bytes))(t["u_grid"], t["kpts_k"], u)
        x_k, dx_k = _everywhere(mesh)(x_k), _everywhere(mesh)(dx_k)
        nb, ns, _ = (int(v) for v in np.shape(problem.read_psi_G(0)))
        x = x_k[:t["nk"]].reshape(t["nk"], nb, ns, n_log)
        dx_rep = dx_k[:t["nk"]].reshape(t["nk"], 3, nb, ns, n_log)
    left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
    ridge = float(problem.ridge_rel)
    from .refine_objective import _rank_hbm_budget_bytes
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nk, ns = int(x.shape[0]), int(x.shape[2])
    tile = (t["n_pad"] // px) * (t["n_pad"] // py)
    gram_bytes = (nk + 2) * ns * ns * tile * 16                    # right tiles of every k, one left, a product
    stream = gram_bytes + 2 * n_q * tile * 16 > 0.6 * _rank_hbm_budget_bytes(mesh)
    g_face = _gram_program(mesh, left, right, n_log, ridge, stream)(x, t["kq"], t["idx_x"], t["idx_y"])
    if how == "mesh":
        from distrib_la import backend_module
        mod = backend_module("cusolvermp")
        l_face = mod.cholesky_handle_to_natural_L(mod.batched_distributed_cholesky(g_face, mesh=mesh))
        g_b = batch_layout(l_face, mesh)
        l_face.delete()
    else:
        g_b = batch_layout(g_face, mesh)
        g_face.delete()
    _STATE["last_route"] = (how, bool(stream))
    caps, gx = _q_program(mesh, left, right, int(problem.n_occ), n_log, ridge, how == "mesh")(
        x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"])
    g_b.delete()
    key = ("pull", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(shard_map(
            lambda g, d: jnp.real(jnp.einsum("kbsu,kdbsu->ud", g, d)), mesh=mesh, in_specs=(P(), P()),
            out_specs=P(), check_vma=False))
    grad = _PROGRAMS[key](gx, dx_rep)
    caps_h = np.asarray(caps.addressable_data(0), dtype=np.float64)
    # caps_h = (sum_q wv cap_v, sum_q wx cap_x) with wv = w / (2 norm_v), wx = w / (2 norm_x)
    j_v = 1.0 - 2.0 * float(caps_h[0])
    j_x = (1.0 - 2.0 * float(caps_h[1])) if t["no"] > 0 else 0.0
    if not (np.isfinite(j_v) and np.isfinite(j_x) and -1e-6 <= j_v <= 1.0 + 1e-6):
        raise ValueError(
            f"GATE refine_face_value: got J_v = {j_v!r}, J_x = {j_x!r} on the {how!r} route; want J_v between 0 "
            "and 1 (a relative residual); why: the factorization or a solve returned wrong numbers; fix: "
            "--refine-face-route owners, and report it")
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, np.asarray(grad.addressable_data(0), dtype=np.float64))
