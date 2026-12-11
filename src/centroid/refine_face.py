"""The face step: the Coulomb objective and its gradient with every mu x mu object sharded over the device mesh.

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

* the two solves per q, two routes (:func:`route_verdict`).  ``owners``: ``distrib_la.batch_layout`` moves whole
  ``G_q`` to their q owners (route (c) of the service), where one Cholesky and two solves per q run.  ``mesh``:
  ``G_q + lam`` never leaves the face; distrib_la's distributed LU solve (``plan("solve_lu", ...).batched``, the
  call W's Dyson equation makes in production) solves for ``a`` and then for ``z``, with the right-hand sides
  ``(N, P)`` built on the q owners and laid on the face, and the q owners compute the caps and the cotangent
  from ``a`` and ``z`` as on the other route (:func:`_evaluate_on_mesh`).  Two LU solves cost about four
  Cholesky factorizations, so ``auto`` takes the q owners whenever a matrix with its working copies fits one
  and the whole mesh only when it does not.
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

Two entry points.  :func:`value_and_grad_face` is the evaluation of the descent: the programs above and nothing
else.  :func:`exchange_sums_face` is the exchange-error estimate (``RefineValue.band_caps``, the sums
``refine_stage.exchange_score`` reads), asked for a few times per start.  It takes the pairs of the descent with
ANOTHER set of couplings (validation probes, independent of the probes the points were moved on) and a set of
EXACT pairs (left bands near the gap against the occupied right bands) with the couplings of the same probes:

* one more solve with the same matrix: ``a = (G + lam)^-1 C c_validation`` on the q owners (the q program
  without its gradient), so the fit judged is the fit of these points, on right-hand sides it was not tuned to;
* the exact bands at the points by the k-sharded plane-wave sum, values only, in point chunks
  (:func:`_x_values_program`); their coefficients go to the devices for this call and are freed after it;
* ``c^ = C_exact^dag a`` and the three sums per k and left band on the q owners (:func:`_caps_program`).

Nothing of the exact bands stays on a device between two estimates, and an evaluation of the descent never
reads them.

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
_PROVIDERS: dict = {}      # per (mesh, extent, name asked): what distrib_la's solve_lu resolves to, or why not
MESH_SOLVER = "distributed"    # the solve_lu backend the whole-mesh route asks distrib_la for: the leg's library
MESH_FACE_FRACTION = 0.5       # share of a card the Gram faces of one q group may fill during a solve
MESH_FACE_COPIES = 3           # ... per q: the stack, the copy the first solve consumes, the solver's working copy
_MAX_SOURCES = 2           # orbital sources kept (one reader per descent; a second for a caller that alternates)
_MAX_Q_TABLES = 2          # q tables kept: the couplings of the descent and those of the validation probes
_GRID_BUILD_BYTES = 4 << 30    # the grids of one k above this are built in channel chunks (its transients: 2 more)
_CAPS_TILE_BYTES = 1 << 30     # the (left bands x probes, n_s N) product of one tile of the exchange sums
_EXACT_PHASE_BYTES = 4 << 30   # the phase matrices (n_G x points) of one point chunk of the exact bands' sum


def release() -> None:
    """Drop the device tables (orbital sources, couplings); the compiled programs stay."""
    _STATE.clear()


_CARD: dict = {}           # per mesh: the bytes of one card that every process agreed on (card_bytes)


def card_bytes(mesh, limit: float | None = None) -> float:
    """Bytes of one card as EVERY process takes them, for the decisions of this module that choose a device
    program (the Gram tiles kept or rebuilt per q, the route, its gate).

    ``limit``: the stage's agreed limit (``refine_stage._device_limit``: the input file's
    ``memory_per_device_gb`` when set, else the smallest card of the run), used as it is.  Without it: the
    smallest of the processes' own budgets (``refine_objective._rank_hbm_budget_bytes``), agreed once per mesh
    through the host control store.  A process deciding from its own card alone could compile another program
    than its peers.
    """
    if limit:
        return float(limit)
    if mesh not in _CARD:
        from common.collectives import all_gather_processes
        mine = np.array([float(_rank_hbm_budget_bytes(mesh))], dtype=np.float64)
        _CARD[mesh] = float(np.min(np.asarray(all_gather_processes(mine), dtype=np.float64)))
    return _CARD[mesh]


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


def _x_values_program(mesh, point_chunk: int):
    """``X (nk_pad, n_b, n_s, N)`` alone by the plane-wave sum, k-sharded, the points in chunks of ``point_chunk``
    (the phase matrix of a chunk is ``n_G x point_chunk``; zero points fill the last chunk).  For the exact bands
    of the estimate: many plane waves, no gradient, a few calls per start."""
    key = ("x_values", mesh, int(point_chunk))
    if key not in _PROGRAMS:
        axes = tuple(mesh.axis_names)

        def local(psi, miller, live, kpts, u):
            n = u.shape[0]
            pc = max(1, min(int(point_chunk), n))
            nt = -(-n // pc)
            u_pad = jnp.pad(u, ((0, nt * pc - n), (0, 0))) if nt * pc > n else u

            def one_k(a):
                c, g, lv, kv = a
                gk = g.astype(jnp.float64) + kv[None, :]                              # (n_G, 3)
                nb, ns, ng = c.shape
                c2 = c.reshape(nb * ns, ng)

                def one_chunk(u_c):                                                  # (pc, 3) -> (n_b n_s, pc)
                    return c2 @ jnp.where(lv[:, None], jnp.exp((2j * jnp.pi) * (gk @ u_c.T)), 0.0)
                if nt == 1:
                    val = one_chunk(u_pad)
                else:
                    val = jnp.moveaxis(lax.map(one_chunk, u_pad.reshape(nt, pc, 3)), 0, 1).reshape(nb * ns, nt * pc)
                return val[:, :n].reshape(nb, ns, n)
            return lax.map(one_k, (psi, miller, live, kpts))
        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes),) * 4 + (P(),),
                                           out_specs=P(axes), check_vma=False))
    return _PROGRAMS[key]


def _x_grid_program(mesh, w: int, sigma: float, chunk_bytes: int):
    """The same from grids built once (k-sharded ``U (nk_pad, N1, N2, N3, C)``): k-sharded ``X (nk_pad, C, N)``
    and ``dX (nk_pad, 3, C, N)``, ``C = n_b n_s``."""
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


def _grids_k_sharded(read_psi_G, miller, live, shape, nk: int, nk_pad: int, g_bounds, mesh, w: int, sigma: float,
                     card: float | None = None):
    """Interpolation grids ``U (nk_pad, N1, N2, N3, n_b n_s)`` sharded over k on all mesh axes.

    Each process builds the grids of its own k only, on the device that keeps them (no host copy of a grid, no
    transfer between devices).  A padding k takes the same build on zero coefficients: every process then
    compiles and runs the same sequence of programs.  ``read_psi_G(k) -> (n_b, n_s, n_G)`` host; ``miller
    (n_k, n_G, 3)`` with zeros on dead slots; ``live (n_k, n_G)``; ``shape = (n_b, n_s)``; ``card``: the
    agreed bytes of one card (:func:`card_bytes`), which the grids of a device must fit.
    """
    nb, ns = (int(v) for v in shape)
    axes = tuple(mesh.axis_names)
    by_k = NamedSharding(mesh, P(axes))
    n_dev = int(mesh.devices.size)
    per_dev = grid_bytes_per_device(nk, nb * ns, g_bounds, n_dev, w, sigma)
    card = int(card_bytes(mesh, card))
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


def _orbital_source(problem: RefineProblem, mesh, orbitals, card: float | None = None) -> dict:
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
                                           int(w_k), float(sigma), card))
    sources[key] = out
    return out


def _orbitals_at(src: dict, u, n_log: int, mesh, orbitals, chunk_bytes: int):
    """``X (n_k, n_b, n_s, N)`` and ``dX/du (n_k, 3, n_b, n_s, N)`` at ``u (N, 3)``, on every device."""
    nk, nb, ns = src["nk"], src["nb"], src["ns"]
    if orbitals == "direct":
        x_k, dx_k = _x_direct_program(mesh)(src["psi"], src["miller"], src["live"], src["kpts"], u)
        return _everywhere(mesh)(x_k)[:nk], _everywhere(mesh)(dx_k)[:nk]
    w_k, sigma = orbitals
    x_k, dx_k = _x_grid_program(mesh, int(w_k), float(sigma), int(chunk_bytes))(src["u_grid"], src["kpts"], u)
    x_k, dx_k = _everywhere(mesh)(x_k), _everywhere(mesh)(dx_k)
    return x_k[:nk].reshape(nk, nb, ns, n_log), dx_k[:nk].reshape(nk, 3, nb, ns, n_log)


def _exact_values(exact: RefineProblem, u, n_log: int, mesh):
    """``X_e (n_k, n_e, n_s, N)`` on every device: the bands of ``exact.read_psi_G`` at ``u`` by the k-sharded
    plane-wave sum (:func:`_x_values_program`).  The coefficients are put on the devices here and released before
    returning (the last references die here): nothing of these bands stays behind but the values returned."""
    reader = exact.read_psi_G
    n_dev = int(mesh.devices.size)
    by_k = NamedSharding(mesh, P(tuple(mesh.axis_names)))
    live = np.asarray(exact.live, dtype=bool)
    miller = np.where(live[..., None], np.asarray(exact.miller, dtype=np.int32), np.int32(0))
    kpts = np.asarray(exact.kpts, dtype=np.float64)
    nk, n_g = live.shape
    kpad = -(-nk // n_dev) * n_dev - nk
    put_k = lambda a: device_put_process_local(
        np.ascontiguousarray(np.pad(a, ((0, kpad),) + ((0, 0),) * (a.ndim - 1))), by_k)
    psi = np.stack([np.asarray(reader(k), dtype=np.complex128) for k in range(nk)])
    held = [put_k(psi), put_k(miller), put_k(live), put_k(kpts)]
    del psi
    point_chunk = max(1, min(int(n_log), int(_EXACT_PHASE_BYTES // (48 * max(1, n_g)))))   # exp, its argument, where
    x_k = _x_values_program(mesh, point_chunk)(*held, u)
    del held                                    # the coefficients, the Miller indices, the masks: off the devices
    return _everywhere(mesh)(x_k)[:nk]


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


# ── the q owners: the right-hand sides, the caps and the cotangent of X; on the owners' route the solves too ────────
def _forms(xl, xr, v):
    """``T^v (P, n_k, L, B)`` for ``v (N, P)``."""
    return jnp.einsum("kmsu,up,knsu->pkmn", jnp.conj(xl), jnp.conj(v), xr, optimize=True)


def _rhs(xl, xr, coef):
    """``sum_kmn C_mu;kmn coef[p, k, m, n]``: ``(N, P)``."""
    return jnp.einsum("kmsu,pkmn,knsu->up", jnp.conj(xl), coef, xr, optimize=True)


def _after_first(xl, xr, a, b, bd, occ_j, second: bool):
    """What one q needs once ``a = (G + lam)^-1 b`` is known: ``(cap_v, cap_x, r2)`` with ``r2 = b_D - G_D a`` the
    right-hand side of the second solve (``None`` unless ``second``).  Both routes call this."""
    ta = _forms(xl, xr, a)
    cap_v = jnp.sum(jnp.real(jnp.conj(b) * a))
    cap_x = 2.0 * jnp.sum(jnp.real(jnp.conj(a) * bd)) - jnp.sum(jnp.abs(ta) ** 2 * occ_j)
    r2 = bd - _rhs(xl, xr, jnp.conj(ta) * occ_j) if second else None
    return cap_v, cap_x, r2


def _surrogate(xx, kq_b, c_b, a_b, z_b, wv_b, wx_b, *, left, right, occ_j, n_log: int, ridge_rel: float):
    """The surrogate ``S`` of the module docstring for the q of this device (``a``, ``z`` held fixed); its
    gradient in ``xx`` is this device's share of the cotangent of ``X``.  Both routes differentiate this."""
    (l0, l1), (r0, r1) = left, right
    xl2 = xx[:, l0:l1]
    tr = _trace_g(xx, kq_b, left, right)

    def s_q(args):
        kq_row, c_q, a, z, wv, wx, tr_q = args
        xr2 = xx[kq_row][:, r0:r1]
        ta, tz = _forms(xl2, xr2, a), _forms(xl2, xr2, z)
        lam = (ridge_rel / n_log) * tr_q
        ab, zb = jnp.sum(c_q * ta), jnp.sum(c_q * tz)
        aga, zga = jnp.sum(jnp.abs(ta) ** 2), jnp.sum(tz * jnp.conj(ta))
        abd, agda = jnp.sum(c_q * ta * occ_j), jnp.sum(jnp.abs(ta) ** 2 * occ_j)
        aa, za = jnp.sum(jnp.abs(a) ** 2), jnp.sum(jnp.conj(z) * a)
        return -(wv * (2.0 * jnp.real(ab) - aga - lam * aa)
                 + wx * (2.0 * jnp.real(zb) - 2.0 * jnp.real(zga) - 2.0 * lam * jnp.real(za)
                         + 2.0 * jnp.real(abd) - agda))
    return jnp.sum(lax.map(s_q, (kq_b, c_b, a_b, z_b, wv_b, wx_b, tr)))


def _occupied_mask(right, n_occ: int) -> np.ndarray:
    r0, r1 = right
    return (np.arange(r1 - r0) < max(0, min(int(n_occ), r1) - r0)).astype(np.float64)        # (B,)


def _q_program(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float, grad: bool = True):
    """The owners' route: one Cholesky and the solves of the q of every device.

    ``grad=True`` (an evaluation of the descent): ``(caps (2,), dS/dX)``, both replicated.  ``grad=False`` (the
    solve of the estimate): one Cholesky and one solve per q, no second solve and no gradient; returns ``(caps,
    a_b)`` with ``a_b (n_q', N, P)`` the fit coefficients ``(G + lam)^-1 b`` in the batch layout of the q owners."""
    key = ("q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), float(ridge_rel), bool(grad))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    occ = _occupied_mask(right, n_occ)

    def local(x, g_b, kq_b, c_b, wv_b, wx_b, real_b):
        xl = x[:, l0:l1]
        occ_j = jnp.asarray(occ)
        n_pad = g_b.shape[-1]
        eye = jnp.eye(n_pad, dtype=g_b.dtype)

        def solve_q(args):
            g, kq_row, c_q, real = args
            xr = x[kq_row][:, r0:r1]
            b = _rhs(xl, xr, c_q)
            bd = _rhs(xl, xr, c_q * occ_j)
            chol = jnp.linalg.cholesky(g + (1.0 - real) * eye)                       # a padded q: the identity

            def cs(r):
                r_pad = jnp.pad(r, ((0, n_pad - n_log), (0, 0)))
                y = jax.scipy.linalg.solve_triangular(chol, r_pad, lower=True)
                return jax.scipy.linalg.solve_triangular(chol, y, lower=True, trans="C")[:n_log]
            a = cs(b)
            cap_v, cap_x, r2 = _after_first(xl, xr, a, b, bd, occ_j, grad)
            if not grad:
                return a, cap_v, cap_x
            return a, cs(r2), cap_v, cap_x

        if not grad:
            a_b, cap_v, cap_x = lax.map(solve_q, (g_b, kq_b, c_b, real_b))
            caps = jnp.stack([jnp.sum(wv_b * cap_v), jnp.sum(wx_b * cap_x)])
            return (ordered_psum(caps, axes) if n_dev > 1 else caps), a_b

        a_b, z_b, cap_v, cap_x = lax.map(solve_q, (g_b, kq_b, c_b, real_b))
        gx = jax.grad(lambda xx: _surrogate(xx, kq_b, c_b, a_b, z_b, wv_b, wx_b, left=left, right=right,
                                            occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel))(x)
        caps = jnp.stack([jnp.sum(wv_b * cap_v), jnp.sum(wx_b * cap_x)])
        if n_dev > 1:
            gx = ordered_psum(gx, axes)
            caps = ordered_psum(caps, axes)
        return caps, gx

    by_q = P(axes)
    fn = jax.jit(shard_map(local, mesh=mesh,
                           in_specs=(P(), P(axes, None, None), P(axes, None), P(axes, None, None, None, None),
                                     by_q, by_q, by_q),
                           out_specs=(P(), P()) if grad else (P(), P(axes, None, None)), check_vma=False))
    _PROGRAMS[key] = fn
    return fn


def _mesh_programs(mesh, left, right, n_occ: int, n_log: int, ridge_rel: float) -> dict:
    """The q owners' share of the whole-mesh route, where the two solves run on the face and everything else
    stays with the owners.  Four programs over the q of every device (arrays ``_b`` in their batch layout):

    ``rhs(x, kq_b, c_b) -> b_b (n_q', N, P)``: the right-hand sides of the first solve;
    ``mid(x, a_b, kq_b, c_b, wv_b, wx_b) -> (caps (2,), r2_b (n_q', N, P))``: the caps of ``a`` and the
    right-hand sides ``b_D - G_D a`` of the second solve;
    ``caps(x, a_b, kq_b, c_b, wv_b, wx_b) -> caps (2,)``: the caps alone (the solve of the estimate);
    ``grad(x, a_b, z_b, kq_b, c_b, wv_b, wx_b) -> dS/dX``: the cotangent of ``X``.
    The forms are those of :func:`_q_program` (:func:`_after_first`, :func:`_surrogate`).  A padded q has zero
    couplings and zero ``a``, ``z``: every term of it is zero."""
    key = ("mesh_q", mesh, tuple(left), tuple(right), int(n_occ), int(n_log), float(ridge_rel))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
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
        def local(x, a_b, kq_b, c_b, wv_b, wx_b):
            xl = x[:, l0:l1]
            occ_j = jnp.asarray(occ)

            def one_q(args):
                a, kq_row, c_q = args
                xr = x[kq_row][:, r0:r1]
                cap_v, cap_x, r2 = _after_first(xl, xr, a, _rhs(xl, xr, c_q), _rhs(xl, xr, c_q * occ_j), occ_j,
                                                second)
                return (cap_v, cap_x, r2) if second else (cap_v, cap_x)
            out = lax.map(one_q, (a_b, kq_b, c_b))
            caps = summed(jnp.stack([jnp.sum(wv_b * out[0]), jnp.sum(wx_b * out[1])]))
            return (caps, out[2]) if second else caps
        return local

    def grad_local(x, a_b, z_b, kq_b, c_b, wv_b, wx_b):
        occ_j = jnp.asarray(occ)
        return summed(jax.grad(lambda xx: _surrogate(xx, kq_b, c_b, a_b, z_b, wv_b, wx_b, left=left, right=right,
                                                     occ_j=occ_j, n_log=n_log, ridge_rel=ridge_rel))(x))

    q_in = (P(), mats, P(axes, None), coup, by_q, by_q)
    out = dict(
        rhs=jax.jit(shard_map(rhs_local, mesh=mesh, in_specs=(P(), P(axes, None), coup), out_specs=mats,
                              check_vma=False)),
        mid=jax.jit(shard_map(after(True), mesh=mesh, in_specs=q_in, out_specs=(P(), mats), check_vma=False)),
        caps=jax.jit(shard_map(after(False), mesh=mesh, in_specs=q_in, out_specs=P(), check_vma=False)),
        grad=jax.jit(shard_map(grad_local, mesh=mesh, in_specs=(P(), mats, mats, P(axes, None), coup, by_q, by_q),
                               out_specs=P(), check_vma=False)),
    )
    _PROGRAMS[key] = out
    return out


def _face_exchange_programs(mesh, n_log: int, n_pad: int, n_rhs: int, width: int):
    """``(to_face, back)`` for the right-hand sides and the solutions of ``width`` q on the whole-mesh route.

    ``to_face``: a replicated ``(>= width, N, P)`` array (the owners' right-hand sides brought to every device)
    as the face stack ``(width, N_pad, P_pad)`` at ``P(None, 'x', 'y')`` the solver takes: zero rows on the
    padding points, zero columns up to a multiple of the mesh axes; every device cuts its own tile.  ``back``:
    the solver's face stack as the replicated ``(width, N, P)``.  Both arrays are ``N x P``, a few probes wide."""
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
    """A second buffer of a face stack: the solver consumes its operands (``Plan.batched`` donates A and B)."""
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


def _pull_program(mesh):
    """``dJ/du (N, 3)`` from the cotangent of ``X`` and ``dX/du``."""
    key = ("pull", mesh)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = jax.jit(shard_map(
            lambda g, d: jnp.real(jnp.einsum("kbsu,kdbsu->ud", g, d)), mesh=mesh, in_specs=(P(), P()),
            out_specs=P(), check_vma=False))
    return _PROGRAMS[key]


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
    layout of their q owners.  ``_MAX_Q_TABLES`` coupling arrays are kept (the descent's and the validation
    probes' on the same band axis), each for one point count."""
    from distrib_la import batch_layout

    slots = _STATE.setdefault("q_tables", {})
    key = (id(problem.couplings), id(problem.kq), mesh)
    hit = slots.get(key)
    if hit is not None and hit[0] is problem.couplings and hit[1] == int(n_log):
        return hit[2]
    slots.pop(key, None)
    while len(slots) >= _MAX_Q_TABLES:
        slots.pop(next(iter(slots)))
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
        kq=put(kq), n_pad=n_pad, no=no, norm_v=norm_v, norm_x=norm_x, n_q=len(w), kq_h=kq, wv_h=wv, wx_h=wx,
        idx_x=device_put_process_local(idx, NamedSharding(mesh, P("x"))),
        idx_y=device_put_process_local(idx, NamedSharding(mesh, P("y"))),
        kq_b=batch_layout(put(kq), mesh), c_b=batch_layout(put(c), mesh),
        wv_b=batch_layout(put(wv), mesh), wx_b=batch_layout(put(wx), mesh),
        real_b=batch_layout(put(np.ones(len(w))), mesh),
    )
    slots[key] = (problem.couplings, int(n_log), out)
    return out


def _group_tables(t: dict, problem: RefineProblem, mesh, width: int) -> list:
    """The q of ``problem`` in groups of ``width`` (the last one shorter), for the whole-mesh route: per group a
    dict with ``n_q``, ``kq (w, n_k)`` replicated and ``kq_b``, ``c_b``, ``wv_b``, ``wx_b`` in the batch layout of
    the group's q owners.  The weights are those of the whole problem (``wv = w / (2 norm_v)``), so the caps of
    the groups add up to the caps of all q.  One group of every q is ``t`` itself.  Kept with the tables."""
    from distrib_la import batch_layout

    n_q = int(t["n_q"])
    width = max(1, min(int(width), n_q))
    if width >= n_q:
        return [t]
    groups = t.setdefault("groups", {})
    if width not in groups:
        rep = NamedSharding(mesh, P())
        put = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
        c = np.asarray(_on_this_process(problem.couplings, mesh), dtype=np.complex128)
        made = []
        for q0 in range(0, n_q, width):
            sl = slice(q0, min(q0 + width, n_q))
            made.append(dict(
                n_q=sl.stop - sl.start, kq=put(t["kq_h"][sl]),
                kq_b=batch_layout(put(t["kq_h"][sl]), mesh), c_b=batch_layout(put(c[sl]), mesh),
                wv_b=batch_layout(put(t["wv_h"][sl]), mesh), wx_b=batch_layout(put(t["wx_h"][sl]), mesh)))
        groups.clear()                          # one grouping per table: another width replaces it
        groups[width] = made
    return groups[width]


def _occupied_window(problem: RefineProblem) -> tuple[int, int]:
    """The occupied right bands of ``problem`` on its band axis, half-open (empty when there is none)."""
    r0, r1 = (int(v) for v in problem.right)
    return r0, min(max(int(problem.n_occ), r0), r1)


def _band_caps(exact: RefineProblem, a_b, u, n_log: int, mesh) -> np.ndarray:
    """``RefineValue.band_caps (n_k, L, 3)`` of the exact pairs of ``exact`` for the fit coefficients ``a_b`` of
    the q owners (:func:`_caps_program`); zeros when the right window holds no occupied band, as the kernel.

    Everything of the exact bands that goes to the devices goes here and is released here: their plane-wave
    coefficients (:func:`_exact_values`), their values at the points, their couplings in the batch layout."""
    from distrib_la import batch_layout

    l0, l1 = (int(v) for v in exact.left)
    o0, o1 = _occupied_window(exact)
    if o1 <= o0:
        return np.zeros((len(np.asarray(exact.kpts)), l1 - l0, 3), dtype=np.float64)
    rep = NamedSharding(mesh, P())
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    c = np.asarray(_on_this_process(exact.couplings, mesh), dtype=np.complex128)[..., :o1 - o0]
    kq_b = batch_layout(put(np.asarray(exact.kq, dtype=np.int32)), mesh)
    c_b = batch_layout(put(c), mesh)
    w_b = batch_layout(put(np.asarray(exact.q_weight, dtype=np.float64)), mesh)
    x_e = _exact_values(exact, u, n_log, mesh)
    caps = _caps_program(mesh, (l0, l1), (o0, o1))(x_e, a_b, kq_b, c_b, w_b)
    out = np.asarray(caps.addressable_data(0), dtype=np.float64)
    del x_e, kq_b, c_b, w_b, caps               # the last references: off the devices
    return out


def device_matrix_fits(n_pad: int, card: float, fraction: float = 0.5, copies: int = 4) -> bool:
    """Whether a q owner can hold ``copies`` matrices of extent ``n_pad`` in ``fraction`` of a card of ``card``
    bytes (:func:`card_bytes`: one number on every process)."""
    return copies * 16 * int(n_pad) ** 2 <= fraction * float(card)


def mesh_group_width(n_pad: int, n_q: int, ranks: int, card: float) -> int:
    """q per group on the whole-mesh route: as many as have their Gram faces (``MESH_FACE_COPIES`` per q: the
    stack, the copy the first solve consumes, the solver's working copy; ``16 n_pad^2 / ranks`` bytes each) in
    ``MESH_FACE_FRACTION`` of a card, at most ``n_q``; 0 when not one q fits.  Shapes and the agreed card only."""
    tile = 16.0 * int(n_pad) ** 2 / max(1, int(ranks))
    return int(max(0, min(int(n_q), (MESH_FACE_FRACTION * float(card)) // (MESH_FACE_COPIES * tile))))


def mesh_provider(mesh, n_pad: int):
    """The library the whole-mesh route runs on ``mesh`` for matrices of extent ``n_pad``: ``(name, None)``, or
    ``(None, why)`` where distrib_la's distributed solve_lu does not resolve there.

    The leg's own library whatever the size (``resolve_backend(size_route=False)``: cuSOLVERMp on CUDA, ScaLAPACK
    on a CPU mesh whose library holds it, the 2-D pivoted LU on ROCm): the size route of ``distributed`` would
    put small matrices whole on one device, which is what the owners' route already does, and a route named
    ``mesh`` must run the solver it names.  Asked once per mesh and extent."""
    from distrib_la import resolve_backend

    key = (mesh, int(n_pad), MESH_SOLVER)
    if key not in _PROVIDERS:
        try:
            name = str(resolve_backend("solve_lu", MESH_SOLVER, mesh, n=int(n_pad), size_route=False))
            _PROVIDERS[key] = ((name, None) if name != "native" else
                               (None, "it resolves to the per-device solve, which is the owners' route"))
        except (ValueError, RuntimeError) as err:
            _PROVIDERS[key] = (None, " ".join(str(err).split())[:170])
    return _PROVIDERS[key]


def _provider_contexts(mesh) -> float:
    """Bytes of the providers' contexts the whole-mesh solve opens outside the allocator, as W's Dyson solve
    prices them (``gw.w_isdf.dyson_contexts``): both cuSOLVERMp grids on CUDA, the leg's one elsewhere."""
    from distrib_la import mesh_platform
    from lxkit import memory
    return float(memory.contexts(layouts=2 if mesh_platform(mesh) == "CUDA" else 1).fixed)


def mesh_workspace_bytes(mesh, n_pad: int, room=None) -> float:
    """Bytes per rank the provider's LU solve allocates beside its operands, outside the allocator (W's
    ``gw.w_isdf.dyson_lu_workspace``): cuSOLVERMp's on CUDA at the layout it runs in ``room``
    (``distrib_la.lu_workspace_model``), nothing for the other providers, whose solve allocates inside its
    program.  ``room=None``: the smallest layout that exists on this mesh (relabeled blocks on a square mesh,
    one tile per rank on a non-square one).  Raises ``ValueError`` where cuSOLVERMp refuses the mesh in ``room``
    (non-square, one tile over the room)."""
    from distrib_la import lu_workspace_model, mesh_platform

    if mesh_platform(mesh) != "CUDA":
        return 0.0
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if room is not None:
        return float(lu_workspace_model(int(n_pad), px, py, 16, int(room)).fixed)
    try:
        return float(lu_workspace_model(int(n_pad), px, py, 16, 0).fixed)
    except ValueError:
        return float(lu_workspace_model(int(n_pad), px, py, 16, 1 << 62).fixed)


def route_verdict(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None):
    """How the step solves for the ``n_q`` pair Grams of ``n_points`` points (padded to the mesh here): ``(how,
    width, refusal)``.

    ``how``: ``"owners"`` (whole ``G_q`` on their q owners: one Cholesky, two solves each) or ``"mesh"`` (``G_q``
    stays on the face: two distributed LU solves, about four Cholesky factorizations' work).  ``auto`` is the
    owners whenever a matrix with its factor and working copies (four in half a card,
    :func:`device_matrix_fits`) fits one, and the mesh only when it does not; ``owners`` and ``mesh`` force.
    ``width``: on the mesh, the q solved together (:func:`mesh_group_width`); 0 on the owners.  ``refusal``:
    ``None``, or why this route cannot run: the matrices do not fit an owner; the mesh has no distributed LU
    solve (:func:`mesh_provider`: the owners are then the only route there); not one q fits the faces; or
    cuSOLVERMp refuses the mesh.  Shapes, the agreed card and the library's presence only: the same answer on
    every process, and before any device work (``refine_stage.refine_policy`` asks it before the selection).

    History: the first whole-mesh route (cuSOLVERMp potrf on the face, the factor sent to the owners) reproduced
    the objective at 2187 points and returned wrong numbers from 4374 (CrI3, four A100); it was removed."""
    if route not in ("auto", "owners", "mesh"):
        raise ValueError(f"face route must be auto, owners or mesh; got {route!r}")
    n_pad = _padded_extent(n_points, mesh)
    card = card_bytes(mesh, card)
    fits = device_matrix_fits(n_pad, card, copies=4)
    small = (f"a pair Gram of {int(n_pad)} points with its factor and working copies "
             f"({4 * 16 * int(n_pad) ** 2 / 1e9:.1f} GB) does not fit half of a q owner's card "
             f"({card / 1e9:.1f} GB)")
    if route == "owners" or (route == "auto" and fits):
        return "owners", 0, (None if fits else small)
    name, why = mesh_provider(mesh, n_pad)
    if name is None:
        only = (f"distrib_la's distributed solve_lu does not resolve on this mesh ({why}): the q owners are the "
                "only route here")
        return ("owners", 0, f"{small}, and {only}") if route == "auto" else ("mesh", 0, only)
    ranks = int(mesh.devices.size)
    width = mesh_group_width(n_pad, n_q, ranks, card)
    if width < 1:
        return "mesh", 0, (f"one pair Gram of {int(n_pad)} points on the face of {ranks} devices, with the copy "
                           f"and the working copy of a solve ({MESH_FACE_COPIES * 16 * int(n_pad) ** 2 / ranks / 1e9:.1f} "
                           f"GB per device), does not fit {MESH_FACE_FRACTION:.0%} of a card ({card / 1e9:.1f} GB)")
    try:
        tile = 16.0 * int(n_pad) ** 2 / ranks
        mesh_workspace_bytes(mesh, n_pad, max(0, int(card - _provider_contexts(mesh)
                                                      - (MESH_FACE_COPIES * width - 2) * tile)))
    except ValueError as err:
        return "mesh", 0, " ".join(str(err).split())[:400]
    return "mesh", width, None


def factor_route(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None) -> str:
    """``"owners"`` or ``"mesh"``: :func:`route_verdict` without its width and refusal."""
    return route_verdict(n_points, n_q, mesh, route, card)[0]


def route_text(n_points: int, n_q: int, mesh, route: str = "auto", card: float | None = None) -> str:
    """The ``[refine] factorization`` line of the log: the route of :func:`route_verdict` and why."""
    how, width, refusal = route_verdict(n_points, n_q, mesh, route, card)
    n_pad = _padded_extent(n_points, mesh)
    head = "  [refine] factorization: "
    if refusal is not None:
        return head + f"NOT possible on the {'q owners' if how == 'owners' else 'whole mesh'}: {refusal}"
    asked = "" if route == "auto" else f" (--refine-face-route {route})"
    if how == "owners":
        return head + ("by the q owners, one Cholesky and two solves per q" + asked
                       + ("" if route != "auto" else ": a pair Gram with its factor and working copies fits an "
                          "owner"))
    name, _ = mesh_provider(mesh, n_pad)
    groups = -(-int(n_q) // width)
    return head + (f"by the whole mesh, two LU solves per q (distrib_la solve_lu: {name}){asked}"
                   + ("" if route != "auto" else ": a pair Gram with its working copies does not fit a q owner")
                   + f"; {int(n_q)} q in {groups} group{'s' if groups != 1 else ''} of at most {width}")


def _allocator_room():
    """The allocator's present room per device, agreed over the processes (``lxkit.memory.room``, which every
    process enters), or ``None`` when the run has no budget on record (a bare call of this module)."""
    from lxkit import memory
    if "budget" not in memory.run():
        return None
    return int(memory.room())


def _mesh_setup(mesh, n_pad: int, n_q: int, card: float, held: float) -> dict:
    """The solve plan of the whole-mesh route and its q group width, made once per descent (kept with the tables).

    The plan is built as W's Dyson solve builds its own (``gw.w_isdf._get_w_solve_fn``, ``dyson_room``):
    ``distrib_la.plan("solve_lu", mesh, backend=<the leg's library>, n=N_pad, batched_route="auto",
    budget_bytes=room)``, with ``room`` the bytes per rank beside what this step holds during a solve: the card
    less ``held`` (orbitals and their source), the providers' contexts and the Gram faces of a group, except
    the two tiles of one q the provider prices itself; capped by the allocator's present room; in 256 MiB steps
    so the plan's caches see one key.  The room decides the provider's layout (cuSOLVERMp: one tile per rank
    where its workspace fits, relabeled blocks otherwise) and nothing else.  Refuses ``GATE refine_face_route``
    where :func:`route_verdict` does, or where the provider refuses the mesh in this room."""
    from distrib_la import plan as linalg_plan

    key = (mesh, int(n_pad), int(n_q), float(card), MESH_SOLVER)
    hit = _STATE.get("mesh_setup")
    if hit is not None and hit["key"] == key:
        return hit
    how, width, refusal = route_verdict(n_pad, n_q, mesh, "mesh", card)
    name, _ = mesh_provider(mesh, n_pad)
    ranks = int(mesh.devices.size)
    room = 0
    if refusal is None:
        tile = 16.0 * int(n_pad) ** 2 / ranks
        room = max(0, int(float(card) - float(held) - _provider_contexts(mesh)
                          - (MESH_FACE_COPIES * width - 2) * tile))
        alloc = _allocator_room()
        room = room if alloc is None else min(room, alloc)
        room = room if room < (1 << 28) else (room >> 28) << 28
        try:
            workspace = mesh_workspace_bytes(mesh, n_pad, room)
            plan = linalg_plan("solve_lu", mesh, backend=name, n=int(n_pad), batched_route="auto",
                               budget_bytes=room)
        except (ValueError, RuntimeError) as err:
            refusal = " ".join(str(err).split())[:400]
    if refusal is not None:
        raise ValueError(
            f"GATE refine_face_route: got the whole-mesh route refused for {int(n_pad)} points and {int(n_q)} q: "
            f"{refusal}; want distrib_la's distributed LU solve on this mesh with room for one q; why: on this "
            "route the pair Grams stay on the face and the library solves there; fix: --refine-face-route "
            "owners where a matrix fits a card (auto takes it), a square mesh, fewer points, or more devices")
    out = dict(key=key, plan=plan, width=int(width), provider=name, room=int(room), workspace=float(workspace))
    _STATE["mesh_setup"] = out
    return out


def _evaluate_on_mesh(problem: RefineProblem, t: dict, x, dx_rep, mesh, n_log: int, card: float, grad: bool):
    """The whole-mesh route of :func:`_evaluate`: ``(caps (2,) host, dJ/du (N, 3) host or None, a_b or None)``.

    Per group of q (:func:`_mesh_setup`'s width): the Gram stack ``G_q + lam`` of the group on the face; the
    right-hand sides ``b`` on the q owners; ``a = (G + lam)^-1 b`` by the distributed LU solve on a copy of the
    stack; the caps of ``a`` and ``b_D - G_D a`` on the owners (the low-rank contraction); ``z`` by a second
    solve, which consumes the stack; the cotangent of ``X`` from ``a`` and ``z`` on the owners.  ``grad=False``
    (the estimate): one solve, which consumes the stack, and the caps.  The right-hand sides and the solutions
    are ``N x P``: they cross between the owners' layout and the face through every device (two small
    all-gathers per solve).  Caps and gradients of the groups are added on the host of every process."""
    from distrib_la import batch_layout

    left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
    ridge = float(problem.ridge_rel)
    n_pad, n_q = int(t["n_pad"]), int(t["n_q"])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nk, nb, ns = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    held = 16.0 * 5 * nk * nb * ns * n_log + float(_STATE.get("source_bytes", 0.0))
    setup = _mesh_setup(mesh, n_pad, n_q, card, held)
    plan, width = setup["plan"], setup["width"]
    n_rhs = int(np.shape(problem.couplings)[1])
    progs = _mesh_programs(mesh, left, right, int(problem.n_occ), n_log, ridge)
    tile = (n_pad // px) * (n_pad // py)
    gram_bytes = (nk + 2) * ns * ns * tile * 16
    stream = gram_bytes + 2 * min(width, n_q) * tile * 16 > 0.6 * card
    gram = _gram_program(mesh, left, right, n_log, ridge, stream)
    everywhere = _everywhere(mesh)
    caps_h = np.zeros(2, dtype=np.float64)
    grad_host = np.zeros((n_log, 3), dtype=np.float64) if grad else None
    parts = []
    for tg in _group_tables(t, problem, mesh, width):
        to_face, back = _face_exchange_programs(mesh, n_log, n_pad, n_rhs, int(tg["n_q"]))

        def solve(stack, rhs_b):                # consumes ``stack``; the solution on every device
            return back(plan.batched(stack, to_face(everywhere(rhs_b))))

        g_face = gram(x, tg["kq"], t["idx_x"], t["idx_y"])
        if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"):
            g_face = _as_face(mesh)(g_face)         # a mesh axis of extent 1: see _as_face
        q_args = (tg["kq_b"], tg["c_b"], tg["wv_b"], tg["wx_b"])
        b_b = progs["rhs"](x, tg["kq_b"], tg["c_b"])
        if grad:
            a_b = batch_layout(solve(_copy_face(mesh)(g_face), b_b), mesh)
            caps, r2_b = progs["mid"](x, a_b, *q_args)
            z_b = batch_layout(solve(g_face, r2_b), mesh)
            gx = progs["grad"](x, a_b, z_b, *q_args)
            grad_host += np.asarray(_pull_program(mesh)(gx, dx_rep).addressable_data(0), dtype=np.float64)
            del r2_b, z_b, gx
        else:
            a_rep = solve(g_face, b_b)
            a_b = batch_layout(a_rep, mesh)
            caps = progs["caps"](x, a_b, *q_args)
            parts.append(a_rep)
        caps_h += np.asarray(caps.addressable_data(0), dtype=np.float64)
        del g_face, b_b, a_b
    a_all = None
    if not grad:
        a_all = batch_layout(parts[0] if len(parts) == 1 else _join_q(mesh)(*parts), mesh)
    _STATE["last_route"] = ("mesh", bool(stream))
    _STATE["last_mesh"] = dict(provider=setup["provider"], width=int(width), groups=-(-n_q // int(width)),
                               room=setup["room"], workspace=setup["workspace"])
    return caps_h, grad_host, a_all


def _evaluate(problem: RefineProblem, rows, lattice, mesh, orbitals, chunk_bytes: int, route: str, grad: bool,
              budget: float | None = None):
    """The step at ``u = rows / lattice`` for the couplings of ``problem``: ``(j_v, j_x, dJ/du or None, a_b or
    None, u, n_log)``.  ``grad=True``: an evaluation of the descent (the gradient, no ``a_b``).  ``grad=False``:
    the solve of the estimate (no gradient; ``a_b (n_q', N, P)`` the fit coefficients on the q owners).
    ``budget``: the agreed bytes of one card (:func:`card_bytes`); every memory decision here reads it."""
    from distrib_la import batch_layout

    rows = np.asarray(rows, dtype=np.int64)
    n_log = int(rows.shape[0])
    t = _q_tables(problem, mesh, n_log)
    n_q = int(np.shape(problem.kq)[0])
    card = card_bytes(mesh, budget)
    how, _, refusal = route_verdict(t["n_pad"], n_q, mesh, route, card)
    if refusal is not None:
        raise ValueError(
            f"GATE refine_face_route: got {n_log} points on the {how!r} route (--refine-face-route {route}): "
            f"{refusal}; want the pair Grams of every q solved on their q owners (a matrix with its factor and "
            "working copies inside half a card) or on the whole mesh (distrib_la's distributed LU solve, the "
            "Gram faces of one q inside half a card); why: the step needs two solves with every pair Gram; fix: "
            "fewer points, more memory per card, more devices, or the other route where it exists")
    src = _orbital_source(problem, mesh, orbitals, card)
    rep = NamedSharding(mesh, P())
    u = device_put_process_local(rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :], rep)
    x, dx_rep = _orbitals_at(src, u, n_log, mesh, orbitals, int(chunk_bytes))
    grad_host = a_b = None
    if how == "mesh":
        _STATE["source_bytes"] = sum(float(v.nbytes) for v in src.values()
                                     if isinstance(v, jax.Array)) / int(mesh.devices.size)
        caps_h, grad_host, a_b = _evaluate_on_mesh(problem, t, x, dx_rep, mesh, n_log, card, grad)
    else:
        left, right = tuple(int(v) for v in problem.left), tuple(int(v) for v in problem.right)
        ridge = float(problem.ridge_rel)
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        nk, ns = int(x.shape[0]), int(x.shape[2])
        tile = (t["n_pad"] // px) * (t["n_pad"] // py)
        gram_bytes = (nk + 2) * ns * ns * tile * 16                # right tiles of every k, one left, a product
        stream = gram_bytes + 2 * n_q * tile * 16 > 0.6 * card
        g_face = _gram_program(mesh, left, right, n_log, ridge, stream)(x, t["kq"], t["idx_x"], t["idx_y"])
        if int(mesh.devices.size) > 1 and tuple(g_face.sharding.spec) != (None, "x", "y"):
            g_face = _as_face(mesh)(g_face)         # a mesh axis of extent 1: see _as_face
        g_b = batch_layout(g_face, mesh)
        g_face.delete()
        _STATE["last_route"] = (how, bool(stream))
        q_args = (x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"])
        q_key = (mesh, left, right, int(problem.n_occ), n_log, ridge)
        if grad:
            caps, gx = _q_program(*q_key)(*q_args)
            g_b.delete()
            grad_host = np.asarray(_pull_program(mesh)(gx, dx_rep).addressable_data(0), dtype=np.float64)
        else:
            caps, a_b = _q_program(*q_key, grad=False)(*q_args)
            g_b.delete()
        del q_args
        caps_h = np.asarray(caps.addressable_data(0), dtype=np.float64)
    # caps_h = (sum_q wv cap_v, sum_q wx cap_x) with wv = w / (2 norm_v), wx = w / (2 norm_x)
    j_v = 1.0 - 2.0 * float(caps_h[0])
    j_x = (1.0 - 2.0 * float(caps_h[1])) if t["no"] > 0 else 0.0
    check_values(j_v, j_x, t["norm_v"], t["norm_x"], how)
    return j_v, j_x, grad_host, a_b, u, n_log


_VALUE_SLACK = 1e-6        # round-off allowed on the bounds of check_values (the values are 1 - sums of size 1)


def check_values(j_v: float, j_x: float, norm_v: float, norm_x: float, how: str) -> None:
    """Refuse ``J_v``, ``J_x`` that no correct factorization and solve return (``GATE refine_face_value``).

    With ``r = c - C^dag a`` the residual of the fit on all the pairs of a q and ``D`` the projector on the pairs
    whose right band is occupied (``norm_v = sum_q w |c|^2``, ``norm_x = sum_q w |D c|^2``; 0 without occupied
    right bands, where ``J_x`` is 0 by definition):

        J_v = sum_q w (|r|^2 + lam |a|^2) / norm_v,   1 - J_v = sum_q w b^dag (G + lam)^-1 b / norm_v >= 0,
        J_x = sum_q w |D r|^2 / norm_x.

    So ``0 <= J_v <= 1``, and ``0 <= J_x <= J_v norm_v / norm_x`` because ``|D r| <= |r|``.  ``J_x`` has no
    bound of 1: the fit minimises the residual of all the pairs, not that of the occupied ones.  Each bound is
    taken with ``_VALUE_SLACK``.
    """
    eps = _VALUE_SLACK
    ok = np.isfinite(j_v) and np.isfinite(j_x) and -eps <= j_v <= 1.0 + eps and j_x >= -eps
    top = None
    if ok and norm_x > 0.0:
        top = (j_v + eps) * (float(norm_v) / float(norm_x)) + eps
        ok = j_x <= top
    if not ok:
        bound = "" if top is None else f" (here {top:.6g})"
        raise ValueError(
            f"GATE refine_face_value: got J_v = {j_v!r}, J_x = {j_x!r} on the {how!r} route; want J_v between 0 "
            f"and 1 and J_x between 0 and J_v x (all pairs' weight / occupied pairs' weight){bound}: relative "
            "residuals, the occupied pairs' a part of the whole; why: the factorization or a solve returned "
            "wrong numbers; fix: the other route (--refine-face-route owners or mesh), and report it")


def value_and_grad_face(problem: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                        chunk_bytes: int = 64 << 20, route: str = "auto",
                        budget: float | None = None) -> RefineValue:
    """``J``, ``J_v``, ``J_x`` and ``dJ/du (N, 3)`` at ``u = rows / lattice``; the same numbers on every rank.

    The evaluation of the descent.  ``orbitals``: ``"direct"`` (plane-wave sum on every device) or ``(w, sigma)``
    (interpolation from grids built once, k-sharded).  The band axis of ``problem`` is expected to be small (the
    band sketch): ``X`` is replicated.  ``band_caps`` of the result is ``None``: the estimate is
    :func:`exchange_sums_face`, and nothing here reads any other band.  ``budget``: the bytes of one card that
    every process agreed on (:func:`card_bytes`; ``None``: agreed here from the processes' own cards).
    """
    j_v, j_x, grad, _, _, _ = _evaluate(problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, True,
                                        budget)
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, grad)


def exchange_sums_face(problem: RefineProblem, exact: RefineProblem, rows, lattice, *, mesh, orbitals="direct",
                       chunk_bytes: int = 64 << 20, route: str = "auto",
                       budget: float | None = None) -> RefineValue:
    """The per-band exchange sums of the pairs of ``exact`` under the fit of ``problem`` at ``u = rows /
    lattice``: ``RefineValue.band_caps (n_k, L_exact, 3)`` (the definition and weights of
    ``refine_objective._band_caps`` summed over q), with ``value``, ``j_v``, ``j_x`` the objective of
    ``problem``'s own couplings at these points and ``grad`` ``None``.

    ``problem``: the pairs of the descent (its band axis, possibly sketched) with the couplings the estimate is
    to be made WITH: validation probes, independent of those the points were moved on (with the descent's own
    couplings the estimate is the in-sample one, which reads low).  ``exact``: a second problem on the same k, q
    and probes whose reader holds exact bands, ``left`` the bands judged, ``right`` with ``n_occ`` the occupied
    right bands, ``couplings (n_q, P, n_k, L_exact, >= n_o)`` those of the exact pairs.  With ``problem``
    unsketched and ``exact`` its own left and occupied bands, the result is the kernel's ``band_caps`` for
    these couplings.

    Costs one solve of the size of an evaluation (Gram, Cholesky, one solve per q, no gradient), the exact bands
    at the points by the plane-wave sum, and ``n_k P L_exact n_o n_s N`` per q.  Nothing of the exact bands is on
    a device before or after the call.
    """
    if np.shape(exact.kq) != np.shape(problem.kq):
        raise ValueError(f"the exact pairs must use the q and k of the problem: kq {np.shape(exact.kq)} against "
                         f"{np.shape(problem.kq)}")
    if int(np.shape(exact.couplings)[1]) != int(np.shape(problem.couplings)[1]):
        raise ValueError(f"the exact pairs must carry the probes of the problem: {np.shape(exact.couplings)[1]} "
                         f"probes against {np.shape(problem.couplings)[1]}")
    j_v, j_x, _, a_b, u, n_log = _evaluate(problem, rows, lattice, mesh, orbitals, int(chunk_bytes), route, False,
                                           budget)
    band_caps = _band_caps(exact, a_b, u, n_log, mesh)
    del a_b
    return RefineValue(0.5 * (j_v + j_x), j_v, j_x, None, band_caps)
