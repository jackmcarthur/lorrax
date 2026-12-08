"""EXPERIMENT: the Coulomb objective and its gradient with every mu x mu object sharded over the device mesh.

The objective is the one of :mod:`centroid.refine_objective` (``J = (J_v + J_x) / 2``, Eqs. 3-5 there), to
round-off.  What changes is where things live, following the ISDF fit:

* ``X[k, b, s, mu]``: the orbitals of the band axis at the points.  ``(n_k, n_b, n_s, N)`` with ``n_b`` small
  (a band sketch), so it is REPLICATED: every device holds it.  Its source is k-sharded and built once per
  reader (:func:`_orbital_source`): the plane-wave coefficients (``orbitals="direct"``, every device sums the
  plane waves of its own k) or interpolation grids (``orbitals=(w, sigma)``, every process builds the grids of
  its own k on its own device, :func:`_grids_k_sharded`).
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
* the exchange-error estimate (``RefineValue.band_caps``, the sums ``refine_stage.exchange_score`` reads) is
  made for a second set of EXACT pairs, the whole left window against the occupied right bands, held beside
  the band axis of the descent: with ``a`` the solution above and the couplings ``c`` of the exact pairs for
  the same probes, ``c^ = C_exact^dag a`` on the q owners (:func:`_caps_program`).  It costs the exact bands at
  the points (values only) and ``n_k P L n_occ n_s N`` per q, and runs only when asked for.

Shapes: ``couplings (n_q, P, n_k, L, B) complex128``; ``kq (n_q, n_k)``; ``rows (N, 3)`` on ``lattice``.

Every process runs the same sequence of device programs with the same shapes (the runtime's cross-rank compile
agreement requires it): a process that owns only padding k builds its grids from zeros.
"""
from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding

from common.collectives import device_put_process_local, ordered_psum
from . import es_nufft as _en
from .refine_objective import RefineProblem, RefineValue, _g_bounds_from_miller, _rank_hbm_budget_bytes

_PROGRAMS: dict = {}
_STATE: dict = {}          # device tables of the present problem on the present mesh (:func:`release` empties it)
_MAX_SOURCES = 2           # orbital sources kept: the band axis of the descent and one more reader
_GRID_BUILD_BYTES = 4 << 30    # the grids of one k above this are built in channel chunks (its transients: 2 more)
_CAPS_TILE_BYTES = 1 << 30     # the (left bands x probes, n_s N) product of one tile of the exchange sums


def release() -> None:
    """Drop the device tables (orbital sources, couplings); the compiled programs stay."""
    _STATE.clear()


def _padded_extent(n: int, mesh) -> int:
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = px * py // math.gcd(px, py)
    return -(-int(n) // m) * m


# ── orbitals at the points ───────────────────────────────────────────────────────────────────────────────────────────
def _x_direct_program(mesh, grad: bool = True):
    """``X (nk_pad, n_b, n_s, N)`` and ``dX/du (nk_pad, 3, n_b, n_s, N)`` by the plane-wave sum, k-sharded: every
    device sums the plane waves of its own k.  ``grad=False``: the values alone."""
    key = ("x_direct", mesh, bool(grad))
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
                if not grad:
                    return val
                dval = jnp.stack([((c2 * ((2j * jnp.pi) * gk[:, d])[None, :]) @ ph).reshape(nb, ns, -1)
                                  for d in range(3)], axis=0)
                return val, dval
            return lax.map(one_k, (psi, miller, live, kpts))
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(),),
                                           out_specs=(P(axes), P(axes)) if grad else P(axes), check_vma=False))
    return _PROGRAMS[key]


def _x_grid_program(mesh, w: int, sigma: float, chunk_bytes: int, grad: bool = True):
    """The same from grids built once (k-sharded ``U (nk_pad, N1, N2, N3, C)``): k-sharded ``X (nk_pad, C, N)``
    and ``dX (nk_pad, 3, C, N)``, ``C = n_b n_s``.  ``grad=False``: the values alone."""
    key = ("x_grid", mesh, int(w), float(sigma), int(chunk_bytes), bool(grad))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)
        beta = _en.default_beta(int(w), float(sigma))

        def local(u_grid, kpts, u):
            weights = _en.prepare_eval_weights(u, u_grid.shape[1:4], w=int(w), beta=beta, need_grad=bool(grad))

            def one_k(a):
                u_k, kv = a
                ek = jnp.exp((2j * jnp.pi) * (u @ kv))                               # (N,)
                if not grad:
                    return _en.eval_nufft(u_k, u, w=int(w), beta=beta, chunk_bytes=chunk_bytes,
                                          weights=weights) * ek[None, :]             # (C, N)
                val, dval = _en.eval_and_grad_nufft(u_k, u, w=int(w), beta=beta, chunk_bytes=chunk_bytes,
                                                    weights=weights)                # (C, N), (3, C, N)
                x = val * ek[None, :]
                dx = dval * ek[None, None, :] + (2j * jnp.pi) * kv[:, None, None] * x[None]
                return x, dx
            return lax.map(one_k, (u_grid, kpts))
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes), P(axes), P()),
                                           out_specs=(P(axes), P(axes)) if grad else P(axes), check_vma=False))
    return _PROGRAMS[key]


def _everywhere(mesh):
    key = ("everywhere", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a: a, out_shardings=NamedSharding(mesh, P()))
    return _PROGRAMS[key]


def _as_face(mesh):
    """The identity that declares ``P(None, 'x', 'y')``.  A jitted program returns its outputs with the mesh
    axes of extent 1 dropped from the spec (``P(None, 'x')`` on a 2 x 1 mesh), and ``distrib_la.batch_layout``
    recognises a face stack by its spec; nothing moves."""
    key = ("as_face", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(lambda a: a, out_shardings=NamedSharding(mesh, P(None, "x", "y")))
    return _PROGRAMS[key]


def grid_bytes_per_device(n_k: int, n_channels: int, g_bounds, n_dev: int, w: int, sigma: float) -> int:
    """Bytes of the interpolation grids one device holds: its ``ceil(n_k / n_dev)`` k, ``n_channels = n_b n_s``
    complex128 fields each on the oversampled grid of ``es_nufft`` for ``|G_a| <= g_bounds[a]``."""
    return -(-int(n_k) // max(1, int(n_dev))) * _en.nufft_grid_bytes(int(n_channels), g_bounds, w=int(w),
                                                                    sigma=float(sigma))


def _grids_k_sharded(read_psi_G, miller, live, shape, nk: int, nk_pad: int, g_bounds, mesh, w: int, sigma: float):
    """Interpolation grids ``U (nk_pad, N1, N2, N3, n_b n_s)`` sharded over k on all mesh axes.

    Each process builds the grids of its own k only, on the device that keeps them (no host copy of a grid, no
    transfer between devices).  A padding k takes the same build on zero coefficients: every process then
    compiles and runs the same sequence of programs.  ``read_psi_G(k) -> (n_b, n_s, n_G)`` host; ``miller
    (n_k, n_G, 3)`` with zeros on dead slots; ``live (n_k, n_G)``; ``shape = (n_b, n_s)``.
    """
    nb, ns = (int(v) for v in shape)
    axes = tuple(mesh.axis_names)
    by_k = NamedSharding(mesh, P(axes))
    n_dev = int(mesh.devices.size)
    per_dev = grid_bytes_per_device(nk, nb * ns, g_bounds, n_dev, w, sigma)
    card = int(_rank_hbm_budget_bytes(mesh))
    if per_dev > card:
        raise ValueError(
            f"GATE refine_face_grids: got orbital grids of {per_dev / 2.0 ** 30:.1f} GiB per device against "
            f"{card / 2.0 ** 30:.1f} GiB on a card; want grids that fit; why: this step interpolates the "
            "orbitals from them; fix: orbitals='direct' (the plane-wave sum), a lower oversampling, or fewer bands")
    grid = tuple(int(v) for v in _en.oversampled_grid(g_bounds, w=w, sigma=sigma))
    beta = _en.default_beta(w, sigma)
    n_g = int(miller.shape[1])
    n_ch = nb * ns
    shape_u = (int(nk_pad),) + grid + (n_ch,)
    # channels per build: all at once (the prototype's build) unless one k's grids pass _GRID_BUILD_BYTES
    per_ch = int(np.prod(grid)) * 16
    ch_step = n_ch if n_ch * per_ch <= _GRID_BUILD_BYTES else max(1, int(_GRID_BUILD_BYTES // per_ch))

    def build(c_k, g_k):
        if ch_step >= n_ch:
            return _en.prepare_sparse(c_k, g_k, g_bounds, w=w, sigma=sigma, beta=beta)
        return jnp.concatenate([_en.prepare_sparse(c_k[c0:c0 + ch_step], g_k, g_bounds, w=w, sigma=sigma, beta=beta)
                                for c0 in range(0, n_ch, ch_step)], axis=-1)

    shards = []
    for dev, idx in by_k.addressable_devices_indices_map(shape_u).items():
        k_sl = idx[0]
        k0 = 0 if k_sl.start is None else int(k_sl.start)
        k1 = int(nk_pad) if k_sl.stop is None else int(k_sl.stop)
        with jax.default_device(dev):
            parts = []
            for k in range(k0, k1):
                if k >= nk:
                    c_k = np.zeros((nb * ns, n_g), dtype=np.complex128)
                    g_k = np.zeros((n_g, 3), dtype=np.int32)
                else:
                    c_k = np.asarray(read_psi_G(k), dtype=np.complex128)
                    c_k = np.where(live[k][None, None, :], c_k, 0.0).reshape(nb * ns, n_g)
                    g_k = np.where(live[k][:, None], miller[k], 0).astype(np.int32)
                parts.append(build(c_k, g_k))
            piece = parts[0][None] if len(parts) == 1 else jnp.stack(parts)
            del parts
            # committed to its device, as jax.device_put(piece, dev) of the prototype (the piece is already there)
            shards.append(device_put_process_local(piece, SingleDeviceSharding(dev)))
            del piece
    out = jax.make_array_from_single_device_arrays(shape_u, by_k, shards)
    del shards
    return out


def _orbital_source(problem: RefineProblem, mesh, orbitals) -> dict:
    """The k-sharded source of the orbitals of ``problem.read_psi_G``, built once per reader, mesh and route.

    ``"direct"``: ``psi (nk_pad, n_b, n_s, n_G)``, ``miller``, ``live``; ``(w, sigma)``: ``u_grid``.  Both with
    ``kpts (nk_pad, 3)``, ``nk``, ``nk_pad``, ``nb``, ``ns``.  At most ``_MAX_SOURCES`` readers are kept."""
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
    live = np.asarray(problem.live, dtype=bool)
    miller = np.where(live[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    nk = len(kpts)
    nk_pad = -(-nk // n_dev) * n_dev
    kpad = nk_pad - nk
    put_k = lambda a: device_put_process_local(
        np.ascontiguousarray(np.pad(a, ((0, kpad),) + ((0, 0),) * (a.ndim - 1))), by_k)
    nb, ns, _ = (int(v) for v in np.shape(reader(0)))
    out = dict(reader=reader, nk=nk, nk_pad=nk_pad, nb=nb, ns=ns, kpts=put_k(kpts))
    if orbitals == "direct":
        psi = np.stack([np.asarray(reader(k), dtype=np.complex128) for k in range(nk)])
        out.update(psi=put_k(psi), miller=put_k(miller), live=put_k(live))
        del psi
    else:
        w_k, sigma = orbitals
        g_bounds = _g_bounds_from_miller(miller, live)
        out.update(u_grid=_grids_k_sharded(reader, miller, live, (nb, ns), nk, nk_pad, g_bounds, mesh,
                                           int(w_k), float(sigma)))
    sources[key] = out
    return out


def _orbitals_at(src: dict, u, n_log: int, mesh, orbitals, chunk_bytes: int, grad: bool = True):
    """``X (n_k, n_b, n_s, N)`` and ``dX/du (n_k, 3, n_b, n_s, N)`` at ``u (N, 3)``, on every device
    (``grad=False``: ``X`` and ``None``)."""
    nk, nb, ns = src["nk"], src["nb"], src["ns"]
    if orbitals == "direct":
        out = _x_direct_program(mesh, grad)(src["psi"], src["miller"], src["live"], src["kpts"], u)
        if not grad:
            return _everywhere(mesh)(out)[:nk], None
        x_k, dx_k = out
        return _everywhere(mesh)(x_k)[:nk], _everywhere(mesh)(dx_k)[:nk]
    w_k, sigma = orbitals
    out = _x_grid_program(mesh, int(w_k), float(sigma), int(chunk_bytes), grad)(src["u_grid"], src["kpts"], u)
    if not grad:
        return _everywhere(mesh)(out)[:nk].reshape(nk, nb, ns, n_log), None
    x_k, dx_k = out
    x_k, dx_k = _everywhere(mesh)(x_k), _everywhere(mesh)(dx_k)
    return x_k[:nk].reshape(nk, nb, ns, n_log), dx_k[:nk].reshape(nk, 3, nb, ns, n_log)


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
        return caps, gx, a_b

    by_q = P(axes)
    fn = jax.jit(shard_map(local, mesh=mesh,
                           in_specs=(P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None),
                                     by_q, by_q, by_q),
                           out_specs=(P(), P(), P(axes, None, None)), check_vma=False))
    _PROGRAMS[key] = fn
    return fn


def _caps_program(mesh, left, occ):
    """The exchange sums of the EXACT pairs by k and left band, ``(n_k, L, 3) float64``: the definition, the
    weights and the shape of ``refine_objective._band_caps`` summed over q (``RefineValue.band_caps``).

    ``x_e (n_k, n_e, n_s, N)`` the exact bands at the points (replicated), ``left`` and ``occ`` the left window
    and the occupied right bands on its band axis; ``a_b (n_q', N, P)`` the fit coefficients ``a = (G + lam)^-1
    b`` of the q owners (of the sketched problem when the descent is sketched); ``c_b (n_q', P, n_k, L, n_o)`` the
    couplings of the exact pairs for the same probes; ``w_b (n_q',)`` the q weights (0 on a padded q).  With
    ``C[mu; k, m, n] = sum_s conj(x_m,k(s, mu)) x_n,k+q(s, mu)`` the fitted couplings are ``c^[k, m, n, p] =
    sum_mu conj(C[mu; k, m, n]) a[mu, p]``; the columns are, summed over q (weights), the occupied ``n`` and the
    probes: ``sum |c|^2``, ``sum |c^|^2``, ``Re sum conj(c) c^``.  Computed on the q owners, k by k and in tiles
    of left bands (one ``(tile x P, n_s N)`` product of at most ``_CAPS_TILE_BYTES`` in memory; one tile when the
    window fits), and summed over the devices in rank order."""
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
        # left bands per tile: the (tile x probes, n_s N) product stays within _CAPS_TILE_BYTES
        lb = max(1, min(nl, _CAPS_TILE_BYTES // max(1, npr * ns * n * 16)))
        nt = -(-nl // lb)
        xl = x_e[:, l0:l1]                                                           # (n_k, L, n_s, N)
        if nt * lb > nl:
            xl = jnp.pad(xl, ((0, 0), (0, nt * lb - nl), (0, 0), (0, 0)))            # zero bands fill the last tile

        def one_q(args):
            a, kq_row, c_q, w = args                                                 # (N, P), (n_k,), (P, n_k, L, n_o)
            a_t = a.T                                                                # (P, N)

            def one_k(kargs):
                xl_k, kp, c_k = kargs                                                # (nt lb, n_s, N), (), (L, P, n_o)
                xo_t = jnp.conj(x_e[kp, o0:o1]).reshape(no, ns * n).T                # (n_s N, n_o) at k + q

                def one_tile(xl_t):                                                  # (lb, n_s, N) -> (lb, P, n_o)
                    y = (xl_t[:, None, :, :] * a_t[None, :, None, :]).reshape(lb * npr, ns * n)
                    return (y @ xo_t).reshape(lb, npr, no)
                c_hat = (one_tile(xl_k) if nt == 1 else
                         lax.map(one_tile, xl_k.reshape(nt, lb, ns, n)).reshape(nt * lb, npr, no)[:nl])
                t0 = jnp.sum(jnp.abs(c_k) ** 2, axis=(1, 2))
                t1 = jnp.sum(jnp.abs(c_hat) ** 2, axis=(1, 2))
                t2 = jnp.sum(jnp.real(jnp.conj(c_k) * c_hat), axis=(1, 2))
                return jnp.stack([t0, t1, t2], axis=1)                               # (L, 3)
            return w * lax.map(one_k, (xl, kq_row, jnp.transpose(c_q, (1, 2, 0, 3))))

        caps = jnp.sum(lax.map(one_q, (a_b, kq_b, c_b, w_b)), axis=0)                # (n_k, L, 3)
        return ordered_psum(caps, axes) if n_dev > 1 else caps

    by_q = P(axes)
    fn = jax.jit(shard_map(local, mesh=mesh,
                           in_specs=(P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None), by_q),
                           out_specs=P(), check_vma=False))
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


def _q_tables(problem: RefineProblem, mesh, n_log: int) -> dict:
    """The q side of ``problem`` for ``n_log`` points: index tables, the couplings and the weights in the batch
    layout of their q owners (1 slot)."""
    from distrib_la import batch_layout

    key = (id(problem.couplings), id(problem.kq), mesh, int(n_log))
    hit = _STATE.get("q_tables")
    if hit is not None and hit[0] == key and hit[1] is problem.couplings:
        return hit[2]
    rep = NamedSharding(mesh, P())
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    r0, r1 = (int(v) for v in problem.right)
    no = max(0, min(int(problem.n_occ), r1) - r0)
    kq = np.asarray(problem.kq, dtype=np.int32)
    c = np.asarray(_on_this_process(problem.couplings, mesh), dtype=np.complex128)   # (n_q, P, n_k, L, B)
    w = np.asarray(problem.q_weight, dtype=np.float64)
    norm_v = float(np.sum(w * np.sum(np.abs(c) ** 2, axis=(1, 2, 3, 4))))
    norm_x = float(np.sum(w * np.sum(np.abs(c[..., :no]) ** 2, axis=(1, 2, 3, 4)))) if no > 0 else 0.0
    wv = 0.5 * w / norm_v
    wx = 0.5 * w / norm_x if no > 0 else np.zeros_like(w)
    n_pad = _padded_extent(n_log, mesh)
    idx = np.arange(n_pad, dtype=np.int32)
    out = dict(
        kq=put(kq), n_pad=n_pad, no=no, norm_v=norm_v, norm_x=norm_x,
        idx_x=device_put_process_local(idx, NamedSharding(mesh, P("x"))),
        idx_y=device_put_process_local(idx, NamedSharding(mesh, P("y"))),
        kq_b=batch_layout(put(kq), mesh), c_b=batch_layout(put(c), mesh),
        wv_b=batch_layout(put(wv), mesh), wx_b=batch_layout(put(wx), mesh),
        real_b=batch_layout(put(np.ones(len(w))), mesh),
    )
    _STATE["q_tables"] = (key, problem.couplings, out)
    return out


def _occupied_window(problem: RefineProblem) -> tuple[int, int]:
    """The occupied right bands of ``problem`` on its band axis, half-open (empty when there is none)."""
    r0, r1 = (int(v) for v in problem.right)
    return r0, min(max(int(problem.n_occ), r0), r1)


def _caps_tables(exact: RefineProblem, mesh) -> dict:
    """The exact pairs of the estimate in the batch layout of their q owners (1 slot): ``kq_b``, the couplings
    of the occupied right bands ``c_b (n_q', P, n_k, L, n_o)`` and the q weights ``w_b``."""
    from distrib_la import batch_layout

    key = (id(exact.couplings), id(exact.kq), mesh)
    hit = _STATE.get("caps_tables")
    if hit is not None and hit[0] == key and hit[1] is exact.couplings:
        return hit[2]
    rep = NamedSharding(mesh, P())
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    o0, o1 = _occupied_window(exact)
    c = np.asarray(_on_this_process(exact.couplings, mesh), dtype=np.complex128)[..., :o1 - o0]
    out = dict(kq_b=batch_layout(put(np.asarray(exact.kq, dtype=np.int32)), mesh), c_b=batch_layout(put(c), mesh),
               w_b=batch_layout(put(np.asarray(exact.q_weight, dtype=np.float64)), mesh))
    _STATE["caps_tables"] = (key, exact.couplings, out)
    return out


def _band_caps(exact: RefineProblem, a_b, u, n_log: int, mesh, orbitals, chunk_bytes: int) -> np.ndarray:
    """``RefineValue.band_caps (n_k, L, 3)`` of the exact pairs of ``exact`` for the fit coefficients ``a_b`` of
    the q owners (:func:`_caps_program`); zeros when the right window holds no occupied band, as the kernel."""
    l0, l1 = (int(v) for v in exact.left)
    o0, o1 = _occupied_window(exact)
    if o1 <= o0:
        return np.zeros((len(np.asarray(exact.kpts)), l1 - l0, 3), dtype=np.float64)
    t = _caps_tables(exact, mesh)
    src = _orbital_source(exact, mesh, orbitals)
    x_e, _ = _orbitals_at(src, u, n_log, mesh, orbitals, int(chunk_bytes), grad=False)
    caps = _caps_program(mesh, (l0, l1), (o0, o1))(x_e, a_b, t["kq_b"], t["c_b"], t["w_b"])
    return np.asarray(caps.addressable_data(0), dtype=np.float64)


def device_matrix_fits(n_pad: int, mesh, fraction: float = 0.5, copies: int = 4) -> bool:
    """Whether a q owner can hold ``copies`` matrices of extent ``n_pad`` in ``fraction`` of a card."""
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
                        chunk_bytes: int = 64 << 20, route: str = "auto",
                        exact: RefineProblem | None = None) -> RefineValue:
    """``J``, ``J_v``, ``J_x`` and ``dJ/du (N, 3)`` at ``u = rows / lattice``; the same numbers on every rank.

    ``orbitals``: ``"direct"`` (plane-wave sum on every device) or ``(w, sigma)`` (interpolation from grids built
    once, k-sharded).  The band axis of ``problem`` is expected to be small (the band sketch): ``X`` is replicated.

    ``exact``: the pairs the exchange-error estimate is made for, as a second problem on the same k, q and
    probes: its reader holds the EXACT bands (the whole left window and the occupied right bands), ``left`` and
    ``right`` their windows on that band axis, ``couplings (n_q, P, n_k, L, >= n_o)`` the couplings of those
    pairs.  When given, ``band_caps (n_k, L, 3)`` of ``RefineValue`` is returned for them with the fit
    coefficients ``a`` of ``problem`` (:func:`_caps_program`): with ``problem`` unsketched it is the kernel's
    ``band_caps``; with a sketched ``problem`` the fit is the sketched one and the pairs are exact.  ``None``:
    ``band_caps`` is ``None`` and no exact band is evaluated.
    """
    from distrib_la import batch_layout

    rows = np.asarray(rows, dtype=np.int64)
    n_log = int(rows.shape[0])
    if exact is not None and np.shape(exact.kq) != np.shape(problem.kq):
        raise ValueError(f"the exact pairs must use the q and k of the problem: kq {np.shape(exact.kq)} against "
                         f"{np.shape(problem.kq)}")
    t = _q_tables(problem, mesh, n_log)
    src = _orbital_source(problem, mesh, orbitals)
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
    x, dx_rep = _orbitals_at(src, u, n_log, mesh, orbitals, int(chunk_bytes))
    left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
    ridge = float(problem.ridge_rel)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nk, ns = int(x.shape[0]), int(x.shape[2])
    tile = (t["n_pad"] // px) * (t["n_pad"] // py)
    gram_bytes = (nk + 2) * ns * ns * tile * 16                    # right tiles of every k, one left, a product
    stream = gram_bytes + 2 * n_q * tile * 16 > 0.6 * _rank_hbm_budget_bytes(mesh)
    g_face = _gram_program(mesh, left, right, n_log, ridge, stream)(x, t["kq"], t["idx_x"], t["idx_y"])
    if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"):
        g_face = _as_face(mesh)(g_face)             # a mesh axis of extent 1: see _as_face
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
    caps, gx, a_b = _q_program(mesh, left, right, int(problem.n_occ), n_log, ridge, how == "mesh")(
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
    band_caps = None if exact is None else _band_caps(exact, a_b, u, n_log, mesh, orbitals, int(chunk_bytes))
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, np.asarray(grad.addressable_data(0), dtype=np.float64),
                       band_caps)
