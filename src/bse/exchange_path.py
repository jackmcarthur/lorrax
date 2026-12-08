"""Exchange tiles V_Q along an exciton momentum path.

For each path point Q the finite-Q TDA kernel contracts the pair density
conj(ψ_c,k+Q) ψ_v,k on the left of the exchange tile at q = wrap(+Q)
(``bse.exciton_bands``, LORRAX convention: electron leg shifted by +Q).
:func:`exchange_tiles` builds the stack of those tiles, one row per solve:

* Γ (Q on an integer point): the production q = 0 tile with its rank-one
  head, ``data["V_q0"]``;
* ``ongrid``: the stored tile ``V_qmunu[wrap(+Q)]``, exact; the native path
  and BerkeleyGW finite-Q writer share this momentum convention;
* ``refit``: a per-Q ζ refit contracted with the producer's Coulomb entry point
  (``bse.vq_interp.refit_vq``);
* ``interp``: the arbitrary-Q evaluator (``vq_interp.build_vq_evaluator``),
  with the mini-BZ cell-averaged head carried as a rank-three tensor when
  ``head_mbz`` (the LR G* column is dropped from the tile so the head is not
  counted twice).

Every tile is Hermitised, 0.5 (V + V†); the anti-Hermitian residue is fit or
stencil noise.  After the path rows come the certification twins (the stored
tile at each ``cert_idx``); ``exciton_bands`` indexes its solve rows off that
layout.

Placement.  The stored tiles are committed device arrays from the restart
reader (``V_q0`` from ``read_interaction``; the ``(μ, ν, nkx, nky, nkz)``
tensor at ``P('x','y',None,None,None)``), so ``jax.device_put`` onto
``P('x','y')`` is a reshard with no host copy and no equality all-gather.
The refit tiles arrive directly on the same device face from the producer's
G-panel Coulomb Gram; no zeta or Coulomb matrix is gathered to a host.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, transpose_xy, xy_tile_mesh
from common.log import get_logger

log = get_logger(__name__)

__all__ = ["exchange_tiles", "exchange_tile_momentum", "is_gamma_q", "path_routes"]


def exchange_tile_momentum(Q):
    """wrap(+Q) for the exchange of |v k, c k+Q>, in crystal coordinates.

    rho = conj(psi_v) psi_c has Bloch momentum +Q. The transition kernel
    M V M† has M = conj(rho), so its tile is V(+Q), as in the plane-wave
    sum rho_G† v(Q+G) rho_G. M already forms the bra density; it does not
    reverse the Coulomb tile's momentum (E12 in
    docs/theory/bgw-bsemat-export.md).
    """
    q = np.asarray(Q, dtype=np.float64).reshape(3)
    return q - np.round(q)


def is_gamma_q(Q) -> bool:
    """Is ``Q`` a reciprocal-lattice point, where the production q = 0 tile is used?"""
    Q = np.asarray(Q, dtype=np.float64)
    return bool(np.linalg.norm(Q - np.round(Q)) < 1e-9)


def path_routes(Qpath, route):
    """The name of the route that produced each path row's exchange tile:
    ``route`` (``"ongrid"``, ``"refit"`` or ``"interp"``), or ``"gamma"`` at a
    reciprocal-lattice point, which every route takes from the production
    q = 0 tile (:func:`exchange_tiles`)."""
    return ["gamma" if is_gamma_q(Q) else route for Q in np.asarray(Qpath)]


@lru_cache(maxsize=8)
def _hermitize_xy_fn(mesh_xy):
    """Cached JIT ``0.5 * (V + V^H)`` on ``P('x', 'y')`` via ``ppermute`` (zero all-gather)."""
    sh = NamedSharding(mesh_xy, P("x", "y"))

    def _op(v):
        return 0.5 * (v + jnp.conj(transpose_xy(v, mesh_xy)))

    return jax.jit(_op, in_shardings=(sh,), out_shardings=sh)


@lru_cache(maxsize=8)
def _reshard_xy_fn(mesh_xy):
    """Cached JIT reshard onto ``P('x', 'y')`` without raw eager ``jax.device_put``."""
    sh = NamedSharding(mesh_xy, P("x", "y"))

    def _op(v):
        return v

    return jax.jit(_op, out_shardings=sh)


@lru_cache(maxsize=8)
def _take_ongrid_herm_fn(mesh_xy):
    """Cached JIT slice + ppermute Hermitization of ``V_ongrid[:, :, ix, iy, iz]``."""
    out_sh = NamedSharding(mesh_xy, P("x", "y"))

    def _op(v_grid, ix, iy, iz):
        z = jnp.zeros((), dtype=ix.dtype)
        v = jax.lax.dynamic_slice(
            v_grid, (z, z, ix, iy, iz), (v_grid.shape[0], v_grid.shape[1], 1, 1, 1)
        )[:, :, 0, 0, 0]
        return 0.5 * (v + jnp.conj(transpose_xy(v, mesh_xy)))

    return jax.jit(_op, out_shardings=out_sh)


@lru_cache(maxsize=8)
def _squeeze_herm_xy_fn(mesh_xy):
    """Cached JIT squeeze leading axis 0 + ppermute Hermitization on ``P('x', 'y')``."""
    in_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    out_sh = NamedSharding(mesh_xy, P("x", "y"))

    def _op(v3):
        v = v3[0]
        return 0.5 * (v + jnp.conj(transpose_xy(v, mesh_xy)))

    return jax.jit(_op, in_shardings=(in_sh,), out_shardings=out_sh)


@lru_cache(maxsize=8)
def _stack_xy_fn(mesh_xy):
    """Cached JIT stack of ``P('x', 'y')`` tiles onto ``P(None, 'x', 'y')``."""
    out_sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _op(rows):
        return jnp.stack(rows, axis=0)

    return jax.jit(_op, out_shardings=out_sh)


def _hermitize(V, mesh_xy=None):
    """Hermitize ``V`` on ``P('x', 'y')`` via collective-permute (zero all-gather)."""
    if mesh_xy is None:
        _xy_mesh = globals().get("xy_tile_mesh")
        if _xy_mesh is not None:
            mesh_xy = _xy_mesh(V)
    if mesh_xy is None:
        return 0.5 * (V + jnp.conj(V).T)
    return _hermitize_xy_fn(mesh_xy)(V)


def _place_xy(a, mesh_xy):
    """Place or reshard a 2-D tile onto ``P('x', 'y')`` without raw ``jax.device_put``."""
    grid_xy = NamedSharding(mesh_xy, P("x", "y"))
    if isinstance(a, jax.Array):
        if getattr(a, "sharding", None) == grid_xy:
            return a
        return _reshard_xy_fn(mesh_xy)(a)
    return device_put_process_local(np.asarray(a), grid_xy)


def _slice_ongrid_herm(V_ongrid, ix: int, iy: int, iz: int, mesh_xy, *, kgrid_vq=None):
    """Extract and Hermitize ``V_ongrid`` at ``(ix, iy, iz)`` on ``P('x', 'y')``.

    Supports both 5-D ``(μ, ν, nkx, nky, nkz)`` arrays and compact
    ``symmetry_maps.QirrOperator`` wedges (unfolding ONLY the single requested
    ``q_flat`` row on demand, saving ``|G|×`` HBM).
    """
    if hasattr(V_ongrid, "unfold"):
        if kgrid_vq is None:
            raise ValueError("_slice_ongrid_herm: kgrid_vq is required for QirrOperator")
        kg = np.asarray(kgrid_vq, dtype=np.int64).reshape(3)
        q_flat = ((int(ix) % int(kg[0])) * int(kg[1]) + (int(iy) % int(kg[1]))) * int(kg[2]) + (int(iz) % int(kg[2]))
        row = V_ongrid.unfold(mesh_xy, rows=np.asarray([q_flat], dtype=np.int32))
        if mesh_xy is None:
            return _hermitize(row[0], None)
        return _squeeze_herm_xy_fn(mesh_xy)(row)
    if isinstance(V_ongrid, jax.Array):
        rep = NamedSharding(mesh_xy, P())
        return _take_ongrid_herm_fn(mesh_xy)(
            V_ongrid,
            device_put_process_local(np.int32(ix), rep),
            device_put_process_local(np.int32(iy), rep),
            device_put_process_local(np.int32(iz), rep),
        )
    tile = device_put_process_local(
        np.asarray(V_ongrid[:, :, ix, iy, iz]), NamedSharding(mesh_xy, P("x", "y")))
    return _hermitize(tile, mesh_xy)


def _tile_index(q_tile, kgrid):
    """Grid index of a tile momentum on the exchange-tile grid."""
    return tuple(int(i) for i in
                 np.round(q_tile * kgrid).astype(int) % kgrid)


def exchange_tiles(Qpath, *, route, mesh_xy, V_q0, V_ongrid, kgrid_vq,
                   n_rmu, n_rmu_pad, refit=None, interp=None, head_mbz=False,
                   alpha=None, cert_idx=(), log_fn=log.info):
    """``(V_stack, M_stack, head_scalars, n_eval_calls)`` for the path.

    ``Qpath`` is ``(nQ, 3)`` fractional.  ``route`` is ``"ongrid"``,
    ``"refit"`` or ``"interp"``.  ``refit`` is ``(zx_fit, rst)`` for the
    refit route; ``interp`` is ``(zx, prep, eval_vq, pinvF, coeffs_packed)``.
    ``V_stack`` is ``(n_solve, n_rmu_pad, n_rmu_pad)`` at
    ``P(None,'x','y')``; ``M_stack`` is the per-row head moment
    ``(n_solve, 3, 3)`` when ``head_mbz``, else ``None``.
    """
    from . import vq_interp

    grid_xy = NamedSharding(mesh_xy, P("x", "y"))
    nQ = int(np.shape(Qpath)[0])
    kgrid_vq = np.asarray(kgrid_vq, dtype=np.int64)
    V_rows = []
    # Per-Q cell moment for the tensor head.  Zero for Γ and for every Q off
    # the mini-BZ arm, which makes the head term an exact no-op there.
    M_rows = np.zeros((nQ, 3, 3), dtype=np.float64)
    head_scalars = []
    v_gamma = (device_put_process_local(V_q0, grid_xy)
               if mesh_xy is None else _place_xy(V_q0, mesh_xy))
    from common.progress import LoopProgress
    n_eval_calls = 0
    with LoopProgress(nQ, title=f"exchange V_Q tiles ({route})",
                      item_name="Q-point", quiet_single=True) as vq_prog:
        for iQ in range(nQ):
            if is_gamma_q(Qpath[iQ]):
                V_rows.append(_hermitize(v_gamma, mesh_xy))       # production q=0 tile
                vq_prog.step()
                continue
            q_tile_np = exchange_tile_momentum(Qpath[iQ])
            n_eval_calls += 1
            if route == "ongrid":
                ix, iy, iz = _tile_index(q_tile_np, kgrid_vq)
                if mesh_xy is None and not hasattr(V_ongrid, "unfold"):
                    V_rows.append(_hermitize(
                        device_put_process_local(V_ongrid[:, :, ix, iy, iz], grid_xy), None))
                else:
                    V_rows.append(_slice_ongrid_herm(
                        V_ongrid, ix, iy, iz, mesh_xy, kgrid_vq=kgrid_vq))
            elif route == "refit":
                zx_fit, rst = refit
                V_rows.append(_hermitize(
                    vq_interp.refit_vq(zx_fit, rst, q_tile_np, mesh_xy,
                                       log_fn=log_fn, n_mu_out=n_rmu_pad), mesh_xy))
            else:
                zx, prep, eval_vq, pinvF, coeffs_packed = interp
                q_tile = jnp.asarray(q_tile_np)
                if head_mbz:
                    gstar, head_val, M_ab = vq_interp.minibz_head_vlr(
                        zx, prep, q_tile_np, alpha=alpha, moment=True)
                    M_rows[iQ] = M_ab
                    V_rows.append(_hermitize(eval_vq(
                        q_tile, prep["V_SRc"], pinvF, coeffs_packed,
                        jnp.asarray(0.0, dtype=jnp.float64),
                        jnp.asarray(gstar, dtype=jnp.int32)), mesh_xy))
                    head_scalars.append(
                        (iQ, float(head_val), float(np.trace(M_ab))))
                else:
                    V_rows.append(_hermitize(eval_vq(
                        q_tile, prep["V_SRc"], pinvF, coeffs_packed), mesh_xy))
            vq_prog.step()
    # Certification twins: the producer's stored tile at each cert Q, so the
    # eigenvalue difference of the two solve rows is the exchange alone.
    for iQ in cert_idx:
        ix, iy, iz = _tile_index(exchange_tile_momentum(Qpath[iQ]), kgrid_vq)
        if mesh_xy is None and not hasattr(V_ongrid, "unfold"):
            V_rows.append(_hermitize(
                device_put_process_local(V_ongrid[:, :, ix, iy, iz], grid_xy), None))
        else:
            V_rows.append(_slice_ongrid_herm(
                V_ongrid, ix, iy, iz, mesh_xy, kgrid_vq=kgrid_vq))
    if mesh_xy is None:
        V_stack = device_put_process_local(
            jnp.stack(V_rows, axis=0), NamedSharding(mesh_xy, P(None, "x", "y")))
    else:
        V_stack = _stack_xy_fn(mesh_xy)(tuple(V_rows))
    M_stack = None
    if head_mbz:
        # Twin rows carry no head tensor (they are point-value comparisons);
        # zero is an exact no-op in the term.
        M_stack = np.concatenate(
            [M_rows, np.zeros((len(cert_idx), 3, 3))], axis=0)
    return V_stack, M_stack, head_scalars, n_eval_calls
