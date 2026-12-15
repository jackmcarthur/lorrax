"""Exact W_c(omega) via shifted solves with the non-TDA RPA density resolvent.

Cross-validates the GW screened Coulomb.  In the ISDF centroid (density) basis
the screened interaction obeys the Casida resolvent identity

    W(omega) - v  =  v (omega - H_RPA)^{-1} v            (omega = 0: static W0)

where H_RPA is the NON-TDA symplectic RPA (test-charge) density-response
Hamiltonian with the bare-exchange RING kernel V (the B1 dense k-summed form):

    H_RPA = [[ D + V ,   V   ],
             [  -V   , -D - V ]]

V sits in BOTH blocks — the RPA ring coupling K^A = (1/Nk)<M_t|v|M_t'>
(``build_bse_ring_matvec_full(..., screening=True)``), NOT the excitonic V_B of
Henneke Eq. 2-20.  This is the test-charge screening whose resolvent resums the
RPA bubble chi = chi0 (1 - v chi0)^{-1}; the exciton V_B kernel is a different
response and does NOT reproduce W (it overshoots the q=0 tile by ~1.8x).  The GW
W is full-RPA, not TDA — dropping the -V/Y block (TDA) fails by construction.

Convention (verified bit-for-bit against the folded static RPA and the on-disk
``W0_qmunu - V_qmunu`` q=0 tile to ~2e-9 — see the "W(0) resolvent cross-check"
section of reports/bse_refactor_map_2026-07-15/PHASE2_LOG.md):

  * Probe column nu: g = e_nu in centroid space; the transition generator applies
    v then the pair-density vertex, f = M^dag (v e_nu)
    (``build_realspace_random_transition_generator``) — the RIGHT vertex of v X v.
  * RHS is that same f with a minus on the anti-resonant (Y) block: rhs = [f; -f]
    (density super-vertex [rho; -rho]; the ring coupling makes the excitation and
    de-excitation vertices coincide, so both blocks carry the SAME f).
  * Shifted solve x = (z - H_RPA)^{-1} rhs at z = (omega + i eta)/Ry via GMRES.
  * Readout s = x[0] + x[1] = X + Y; the density-snapshot vertex applies the pair
    density then v: w_c(mu) = v (M s) = [v chi v]_{mu,nu} = column nu of W - v.

The generator/snapshot k-SUM the pair densities, so the reconstructed tile is the
q=0 block.  H_RPA carries no q=0 head (vhead/whead are a separate rank-1 piece);
``--compare-w0`` loads head-LESS bodies on both sides (``inject_head=False``) and
compares body-to-body.
"""
from __future__ import annotations

from functools import lru_cache, partial
import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .bse_gmres import (
    ensure_W_R, build_preconditioner_diagonal_sharded,
    _apply_shifted_matvec, _gmres_solve_core, matvec_operands,
)
from .bse_ring_comm import (
    build_bse_ring_matvec_full,
    build_realspace_random_transition_generator,
    build_density_snapshot_operator,
    make_bse_shardings,
)
from .bse_preconditioner import compute_pair_amplitude
from common.collectives import device_put_process_local
from common.log import get_logger

log = get_logger(__name__)

# Cache the compiled per-column-scan block-GMRES engine per operator structure.
# Keyed on (id(matvec), max_iter, tol, dtype) — NOT on the per-q data — so the
# finite-q W_q loop and the per-omega oracle sweep reuse ONE executable and every
# q / omega after the first is dispatch-only (see _get_block_gmres_solver).
_BLOCK_GMRES_CACHE: dict[tuple, tuple] = {}


def _build_rpa_resolvent(mesh_xy: Mesh, data: dict):
    """Assemble the RPA-screening resolvent stack for ``data``.

    Returns ``(matvec, diag_h, gen, snapshot, sh)``.  ``matvec`` is the non-TDA
    symplectic RPA density-response Hamiltonian (screening ring kernel, no W);
    ``ensure_W_R`` populates the placeholder 8th matvec argument.

    ``gen`` (zeta->pair seed) and ``snapshot`` (pair->zeta projection) are the
    two reshard boundaries of the resolvent; ``snapshot`` is built in the
    reduce-scatter mode so the projection-back assembles ``W(mu_X, nu_Y)`` tiles
    directly (see :func:`apply_screening_resolvent_block`).
    """
    nkx, nky, nkz = int(data["nkx"]), int(data["nky"]), int(data["nkz"])
    ensure_W_R(data, include_W=False, mesh_xy=mesh_xy)
    matvec = build_bse_ring_matvec_full(
        mesh_xy, nkx, nky, nkz, include_W=False, screening=True)
    diag_h = build_preconditioner_diagonal_sharded(
        data, mesh_xy, include_W=False, use_tda=False, exchange_channel="singlet")
    gen = build_realspace_random_transition_generator(
        mesh_xy, nkx, nky, nkz, int(data["n_cond_pad"]), int(data["n_val_pad"]))
    snapshot = build_density_snapshot_operator(
        mesh_xy, nkx, nky, nkz, scatter_nu_on_y=True)
    return matvec, diag_h, gen, snapshot, make_bse_shardings(mesh_xy)


#: ``(q, nkx, nky, nkz) -> flat int32 k permutation``.  Tiny (nk entries) and a
#: pure function of the grid, so memoising it costs nothing and keeps the host
#: out of the per-q path entirely.
_ROLL_INDEX_CACHE: dict = {}


def _roll_k_index(q, nkx, nky, nkz):
    """The ``+q`` roll of the C-order (nkx,nky,nkz) k-axis, AS AN INDEX.

    Returns the flat ``(nk,)`` int32 permutation ``idx`` with
    ``out[k] = arr[idx[k]] = arr[k − q]`` on the wrapped grid — the shift that
    gathers the conduction quantity at ``k − q`` into slot ``k`` and so
    reproduces the stored ``W0_qmunu[q_flat]`` tile (see
    :func:`build_finite_q_data`).

    WHY AN INDEX AND NOT A ROLL OF THE DATA.  The roll has to be compile-stable
    — a *static* device ``jnp.roll`` bakes the q-offset into the program and
    recompiles once per q, which is why this used to be done on host (numpy)
    with the rolled array uploaded as plain DATA.  But the host round trip is
    not the only way to get compile stability: hand the DEVICE a runtime index
    and the program is q-independent by construction, because q enters as an
    argument rather than as a constant.  The index is ``nk`` int32s — 36 B on
    the gnppm fixture — against the psi_c stack the host path moved.

    MEASURED (evidence/sync_audit, 2026-08-16, gnppm 399/9k fixture): the host
    path cost 24.6 ms per q at 1 process and 20.0 ms at 4, moving 2.2 MiB
    device→host plus 8.8 MiB host→device EVERY q (a ``gather_to_host`` of
    ψ_c is a cross-process ``process_allgather`` at P>1, so that traffic is on
    the network); the index path costs 5.9 ms / 9.1 ms and moves ZERO bytes
    across the host boundary.  Bit-identical on every returned slot at every q
    — a permutation is a permutation.

    The gather itself is also communication-free: every array rolled here is
    sharded on a DIFFERENT axis than k (ψ on μ over 'x'/'y', ε replicated), so
    ``take`` on axis 0 stays entirely inside each shard."""
    key = (int(q[0]) % nkx, int(q[1]) % nky, int(q[2]) % nkz, nkx, nky, nkz)
    idx = _ROLL_INDEX_CACHE.get(key)
    if idx is None:
        flat = np.arange(nkx * nky * nkz, dtype=np.int32).reshape(nkx, nky, nkz)
        idx = np.ascontiguousarray(
            np.roll(flat, shift=(key[0], key[1], key[2]),
                    axis=(0, 1, 2)).reshape(-1), dtype=np.int32)
        _ROLL_INDEX_CACHE[key] = idx
    return idx


@lru_cache(maxsize=8)
def _squeeze_v_q0_fn(mesh_xy: Mesh):
    """Extract leading tile ``(1, μ, ν) -> (μ, ν)`` on ``P('x', 'y')``."""
    sh = make_bse_shardings(mesh_xy)
    in_sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _squeeze(v3):
        return v3[0]

    return jax.jit(_squeeze, in_shardings=(in_sh,), out_shardings=sh.V)


@lru_cache(maxsize=8)
def _extract_row_2d_fn(mesh_xy: Mesh):
    """Extract runtime row ``idx`` from ``(nq, μ, ν)`` at ``P(None, 'x', 'y')`` -> ``P('x', 'y')``."""
    sh = make_bse_shardings(mesh_xy)
    in_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())

    def _slice(v3, idx):
        return jax.lax.dynamic_index_in_dim(v3, idx, axis=0, keepdims=False)

    return jax.jit(_slice, in_shardings=(in_sh, rep), out_shardings=sh.V)


def _extract_v_q_tile(data, q, mesh_xy: Mesh):
    """Extract a single finite-q ``V(q)`` tile on ``P('x', 'y')`` from ``V_q_irr`` or ``V_q_full``."""
    nkx, nky, nkz = int(data["nkx"]), int(data["nky"]), int(data["nkz"])
    qx, qy, qz = int(q[0]) % nkx, int(q[1]) % nky, int(q[2]) % nkz
    v_irr = data.get("V_q_irr")
    if v_irr is not None:
        from common import collectives as _coll

        q_flat = (qx * nky + qy) * nkz + qz
        mu_basis = data.get("_v_q_irr_mu_basis")
        is_spill = _coll.is_host_spill(v_irr.values)
        hit = np.flatnonzero(np.asarray(v_irr.full_rows) == q_flat)
        if hit.size == 1:
            row_idx = int(hit[0])
            if is_spill:
                row = _coll.slice_host_spill(v_irr.values, row_idx, row_idx + 1)
                tile = _squeeze_v_q0_fn(mesh_xy)(row)
                if tile is not row and isinstance(row, jax.Array) and not row.is_deleted():
                    row.delete()
            else:
                tile = _extract_row_2d_fn(mesh_xy)(
                    v_irr.values, device_put_process_local(np.int32(row_idx), NamedSharding(mesh_xy, P())))
        else:
            if is_spill:
                p_row = int(v_irr.irr_idx[q_flat])
                parent_row = _coll.slice_host_spill(v_irr.values, p_row, p_row + 1)
                from symmetry_maps import unfold_isdf_operator
                row = unfold_isdf_operator(
                    parent_row,
                    irr_idx=np.zeros(1, dtype=np.int32),
                    sym_idx=np.asarray([int(v_irr.sym_idx[q_flat])], dtype=np.int32),
                    sym_perm=v_irr.sym_perm, L_table=v_irr.L_table,
                    q_irr_frac=np.asarray(v_irr.q_irr_frac[p_row:p_row + 1]),
                    mesh_xy=mesh_xy, n_sym_spatial=int(v_irr.n_sym_spatial),
                    trs_rule=v_irr.trs_rule,
                )
                if row is not parent_row and isinstance(parent_row, jax.Array) and not parent_row.is_deleted():
                    parent_row.delete()
            else:
                row = v_irr.unfold(mesh_xy, rows=np.asarray([q_flat], dtype=np.int32))
            tile = _squeeze_v_q0_fn(mesh_xy)(row)
            if tile is not row and isinstance(row, jax.Array) and not row.is_deleted():
                row.delete()
        if mu_basis is not None and not mu_basis.is_identity:
            tile = mu_basis.unpack_operator(tile, spec=P("x", "y"), consume=True)
        return tile
    return data["V_q_full"][:, :, qx, qy, qz]


@lru_cache(maxsize=None)
def _finite_q_physical_fn(mesh_xy: Mesh, has_v_full: bool, omit_m: bool = False):
    """Fused finite-q physical R/A roll + optional pair-amplitude program (1 compile per q wedge)."""
    sh = make_bse_shardings(mesh_xy)
    out_sh = (sh.psi_x, sh.psi_y, sh.psi_x, sh.psi_y, sh.eps, sh.eps)
    if not omit_m:
        out_sh = out_sh + (sh.M, sh.M)
    if has_v_full:
        out_sh = (sh.V,) + out_sh

    @partial(jax.jit, out_shardings=out_sh)
    def _build(psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, idx, V_full=None, q_idx=None):
        psi_c_X_r = jnp.take(psi_c_X, idx, axis=0)
        psi_c_Y_r = jnp.take(psi_c_Y, idx, axis=0)
        psi_v_X_r = jnp.take(psi_v_X, idx, axis=0)
        psi_v_Y_r = jnp.take(psi_v_Y, idx, axis=0)
        eps_c_r = jnp.take(eps_c, idx, axis=0)
        eps_v_r = jnp.take(eps_v, idx, axis=0)
        if omit_m:
            res = (psi_c_X_r, psi_c_Y_r, psi_v_X_r, psi_v_Y_r, eps_c_r, eps_v_r)
        else:
            M = compute_pair_amplitude(psi_c_X_r, psi_v_X)
            M_A = compute_pair_amplitude(jnp.conj(psi_c_X), jnp.conj(psi_v_X_r))
            res = (psi_c_X_r, psi_c_Y_r, psi_v_X_r, psi_v_Y_r, eps_c_r, eps_v_r, M, M_A)
        if has_v_full:
            z = jnp.int32(0)
            V_q0 = jax.lax.dynamic_slice(
                V_full, (z, z, q_idx[0], q_idx[1], q_idx[2]),
                (V_full.shape[0], V_full.shape[1], 1, 1, 1),
            )[:, :, 0, 0, 0]
            return (V_q0,) + res
        return res

    return _build


@lru_cache(maxsize=None)
def _finite_q_folded_fn(mesh_xy: Mesh, has_v_full: bool = True):
    """Fused finite-q folded-RPA roll + vertex-flip program (1 compile per q wedge)."""
    sh = make_bse_shardings(mesh_xy)
    out_sh = (sh.psi_x, sh.psi_y, sh.psi_x, sh.psi_y, sh.psi_x, sh.psi_y, sh.eps, sh.M)
    if has_v_full:
        out_sh = (sh.V,) + out_sh

    @partial(jax.jit, out_shardings=out_sh)
    def _build(psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, idx, V_full=None, q_idx=None):
        psi_c_X_q = jnp.take(psi_c_X, idx, axis=0)
        psi_c_Y_q = jnp.take(psi_c_Y, idx, axis=0)
        psi_c_X_c = jnp.conj(psi_c_X_q)
        psi_c_Y_c = jnp.conj(psi_c_Y_q)
        psi_v_X_c = jnp.conj(psi_v_X)
        psi_v_Y_c = jnp.conj(psi_v_Y)
        eps_c_r = jnp.take(eps_c, idx, axis=0)
        M = compute_pair_amplitude(psi_c_X_c, psi_v_X_c)
        res = (psi_c_X_c, psi_c_Y_c, psi_v_X_c, psi_v_Y_c,
               psi_c_X_q, psi_c_Y_q, eps_c_r, M)
        if has_v_full:
            z = jnp.int32(0)
            V_q0 = jax.lax.dynamic_slice(
                V_full, (z, z, q_idx[0], q_idx[1], q_idx[2]),
                (V_full.shape[0], V_full.shape[1], 1, 1, 1),
            )[:, :, 0, 0, 0]
            return (V_q0,) + res
        return res

    return _build


def build_finite_q_data(data, q, mesh_xy, *, physical_branches=False, omit_M: bool = False):
    """Finite-momentum screening data for the W_q resolvent — the q generalization.

    The RPA density response at momentum ``q`` lives in the on-grid pair basis
    ``|v k, c k+q⟩``: conduction quantities are remapped on the k-axis, the
    screening tile becomes the finite-q ``V_qmunu[q_flat]``, valence/energies and
    everything else are the q=0 arrays.  Returns a shallow copy of ``data`` with
    only the conduction/V slots swapped, so the SAME
    :func:`apply_screening_resolvent_block` engine (matvec, seed, project,
    solver, sharding) runs unchanged — this GENERALIZES q=0, it does not fork it.

    Remap (``q = (qx,qy,qz)`` integer grid steps; C-order flat
    ``k = ix·nky·nkz + iy·nkz + iz``):

      * ``psi_c`` / ``eps_c`` ← rolled by ``+q`` on the (nkx,nky,nkz) k-axis
        (a device gather through :func:`_roll_k_index`) ⇒ slot ``k`` holds the
        conduction value at ``k − q``.
        The pair density is then ``M^q_cvk(μ) = Σ_s conj(ψ_c[k−q](μ)) ψ_v[k](μ)``
        and ``D^q = ε_c[k−q] − ε_v[k]``; summed over k this is exactly the GW
        producer's χ₀(q) convolution ``Σ_k Gc_k Gv*_{k+q}`` (relabel k→k−q), which
        reproduces the on-disk ``W0_qmunu[q_flat]`` tile.
      * NO umklapp Bloch phase.  The GW χ₀(q) is built by a plain periodic
        FFT-convolution over k (``w_isdf._get_chi_minimax_kernel``), which uses
        the RAW stored ψ at the wrapped index — no ``exp(-2πi G_umk·s_μ)`` factor.
        Applying the design-doc umklapp phase here breaks the match (rel_err
        0.6–3.2 vs 1e-8); the phase belongs to a DIRECT-read finite-Q BSE path,
        not to matching this FFT-convolution-produced W tile.  Verified on the
        MoS2 gnppm fixture (finite-q PHASE2_LOG section).
      * ``V_q0`` ← ``V_qmunu[q_flat]`` = ``data['V_q_full'][:,:,qx,qy,qz]`` — the
        finite-q exchange tile.  At q≠0 it KEEPS G=0 (``compute_vcoul`` zeroes
        G=0 only at q=0) and carries NO separate rank-1 head (heads are a
        q=0-only piece).
      * **THE PAIR-DENSITY VERTEX IS CONJUGATED**, and that is the whole finite-q
        correctness question — see the CONJUGATE VERTEX note on the body below.
        ``q=(0,0,0)`` is therefore no longer byte-identical to the unshifted q=0
        data (the roll is still the identity and ``V_q_full[...,0] == V_q0``, but
        ψ comes back conjugated); it is VALUE-identical, because χ₀(0) is real.

    With ``physical_branches=True`` the payload instead carries BOTH raw
    physical R=(c[k+q],v[k]) and A=(v[k+q],c[k]) legs and their distinct
    diagonals/vertices, with no conjugation or TRS fold. The two representations
    share the exact runtime-index roll owner.

    Requires ``data`` loaded with ``load_v_full=True`` (a physical Gamma
    payload may use its existing V_q0).
    """
    has_v_full = data.get("V_q_full") is not None
    has_v_irr = data.get("V_q_irr") is not None
    if not has_v_full and not has_v_irr and not (physical_branches and not any(q)):
        raise ValueError(
            "build_finite_q_data needs V_q_irr or V_q_full; load the restart with "
            "load_bse_data_from_restart_sharded(..., load_v_qirr=True) or load_v_full=True.")
    nkx, nky, nkz = int(data["nkx"]), int(data["nky"]), int(data["nkz"])
    qx, qy, qz = int(q[0]), int(q[1]), int(q[2])
    rep = NamedSharding(mesh_xy, P())
    dq = dict(data)
    q_idx = (device_put_process_local(
        np.asarray([qx % nkx, qy % nky, qz % nkz], dtype=np.int32), rep)
        if has_v_full else None)
    if physical_branches:
        # Physical transition vertices at the producer's +q: unlike the
        # historical folded RPA representation, neither leg is conjugated.
        # _roll_k_index(q) addresses k-q, hence the minus here.
        if omit_M and (qx % nkx == 0 and qy % nky == 0 and qz % nkz == 0):
            # At Gamma, rolled and unrolled wavefunctions coincide: zero-copy alias.
            if data.get("V_q0") is not None:
                dq["V_q0"] = data["V_q0"]
            elif has_v_irr:
                dq["V_q0"] = _extract_v_q_tile(data, q, mesh_xy)
            elif has_v_full:
                dq["V_q0"] = data["V_q_full"][:, :, 0, 0, 0]
            dq["psi_c_A_X"] = data["psi_c_X"]
            dq["psi_c_A_Y"] = data["psi_c_Y"]
            dq["psi_v_A_X"] = data["psi_v_X"]
            dq["psi_v_A_Y"] = data["psi_v_Y"]
            dq["eps_c_A"] = data["eps_c"]
            dq["eps_v_A"] = data["eps_v"]
            dq["M"] = None
            dq["M_A"] = None
            dq["physical_branches"] = True
            return dq
        idx = device_put_process_local(
            _roll_k_index((-qx, -qy, -qz), nkx, nky, nkz), rep)
        fn = _finite_q_physical_fn(mesh_xy, has_v_full, omit_m=bool(omit_M))
        if has_v_full:
            out = fn(
                data["psi_c_X"], data["psi_c_Y"], data["psi_v_X"], data["psi_v_Y"],
                data["eps_c"], data["eps_v"], idx, data["V_q_full"], q_idx)
            if omit_M:
                (dq["V_q0"], dq["psi_c_X"], dq["psi_c_Y"], dq["psi_v_A_X"], dq["psi_v_A_Y"],
                 dq["eps_c"], dq["eps_v_A"]) = out
                dq["M"] = dq["M_A"] = None
            else:
                (dq["V_q0"], dq["psi_c_X"], dq["psi_c_Y"], dq["psi_v_A_X"], dq["psi_v_A_Y"],
                 dq["eps_c"], dq["eps_v_A"], dq["M"], dq["M_A"]) = out
        else:
            dq["V_q0"] = (_extract_v_q_tile(data, q, mesh_xy)
                          if has_v_irr else data["V_q0"])
            out = fn(
                data["psi_c_X"], data["psi_c_Y"], data["psi_v_X"], data["psi_v_Y"],
                data["eps_c"], data["eps_v"], idx)
            if omit_M:
                (dq["psi_c_X"], dq["psi_c_Y"], dq["psi_v_A_X"], dq["psi_v_A_Y"],
                 dq["eps_c"], dq["eps_v_A"]) = out
                dq["M"] = dq["M_A"] = None
            else:
                (dq["psi_c_X"], dq["psi_c_Y"], dq["psi_v_A_X"], dq["psi_v_A_Y"],
                 dq["eps_c"], dq["eps_v_A"], dq["M"], dq["M_A"]) = out
        dq["psi_c_A_X"] = data["psi_c_X"]
        dq["psi_c_A_Y"] = data["psi_c_Y"]
        dq["eps_c_A"] = data["eps_c"]
        dq["physical_branches"] = True
        return dq
    # THE ROLL IS A DEVICE GATHER THROUGH A RUNTIME INDEX (see _roll_k_index),
    # fused with the vertex conjugation, dynamic V_q_full slice (or single-q
    # QirrOperator unfold), and M rebuild into ONE jitted program compiled once
    # per q wedge (no per-q slice recompile and no host round trip).
    idx = device_put_process_local(_roll_k_index((qx, qy, qz), nkx, nky, nkz), rep)
    psi_c_Y_src = data.get("psi_c_Y", data["psi_c_X"])
    if has_v_full:
        (dq["V_q0"], dq["psi_c_X"], dq["psi_c_Y"], dq["psi_v_X"], dq["psi_v_Y"],
         dq["psi_c_W_X"], dq["psi_c_W_Y"], dq["eps_c"], dq["M"]) = _finite_q_folded_fn(
            mesh_xy, True)(
            data["psi_c_X"], psi_c_Y_src, data["psi_v_X"], data["psi_v_Y"],
            data["eps_c"], idx, data["V_q_full"], q_idx)
    else:
        dq["V_q0"] = _extract_v_q_tile(data, q, mesh_xy)
        (dq["psi_c_X"], dq["psi_c_Y"], dq["psi_v_X"], dq["psi_v_Y"],
         dq["psi_c_W_X"], dq["psi_c_W_Y"], dq["eps_c"], dq["M"]) = _finite_q_folded_fn(
            mesh_xy, False)(
            data["psi_c_X"], psi_c_Y_src, data["psi_v_X"], data["psi_v_Y"],
            data["eps_c"], idx)
    dq["psi_v_W_X"] = data["psi_v_X"]
    dq["psi_v_W_Y"] = data["psi_v_Y"]
    dq["vertex_flipped"] = True
    return dq


def _symmetry_tables(input_file: str, *, wfn=None):
    """The ONE canonical ``SymMaps`` object for ``input_file``'s WFN.

    Carries the IBZ q-wedge (``q_irr_kgrid_int``) AND the full-BZ unfold tables
    (``irr_idx_q``, ``sym_idx_q``, ``q_irr_full_idx``) the ladder facade hands to
    ``symmetry_maps.unfold_isdf_operator``.  Single source: no BSE-side copy of
    the wedge arithmetic — :func:`_symmetry_reduced_q_list` is a projection of
    this, not a second construction."""
    if wfn is not None:
        return wfn.symmetry()
    from wfn_loader import WfnLoader
    from .bse_io import _parse_wfn_path
    with WfnLoader(_parse_wfn_path(input_file)) as _wfn:
        return _wfn.symmetry()


def _symmetry_reduced_q_list(input_file: str, *, wfn=None) -> np.ndarray:
    """Symmetry-reduced (IBZ) q-grid points as integer kgrid steps ``(n_q, 3)``,
    from the ONE canonical ``SymMaps`` table (``q_irr_kgrid_int``); no new sym
    helper.  Row 0 is Γ = (0,0,0)."""
    return np.asarray(_symmetry_tables(input_file, wfn=wfn).q_irr_kgrid_int, dtype=int)


def _resolvent_response_actions(solve, rhs, z, value):
    """Exact even-s slope and reflected value of ``R(z) rhs``.

    ``solve(b, z, reflected=False)`` returns the full two-branch solution and its true residual
    and iteration count. For nonzero z, ``dR/ds = -R**2/(2*z)``. At z=0 the
    even readout instead has ``dW/ds = C R**3 B``; no small-z division or
    finite-difference step enters. The reflected readout certifies the even-s
    assumption after projection rather than imposing it on the operator.
    """
    squared, resid, iters = solve(value, z)

    def at_zero(_):
        cubed, res, count = solve(squared, z)
        return cubed, value, jnp.maximum(resid, res), jnp.maximum(iters, count)

    def away_from_zero(_):
        reflected, res, count = solve(rhs, -z, reflected=True)
        return (-squared / (2 * z), reflected,
                jnp.maximum(resid, res), jnp.maximum(iters, count))

    return jax.lax.cond(z == 0, at_zero, away_from_zero, operand=None)


def _moment_response_actions(apply_h, rhs, *, retain_branches=False):
    """``C H**j B / 2``, j=0..3, before the common density projection.

    M0 and M2 expose forbidden odd-in-z coefficients on the even-s route;
    M1 and M3 are the exact ladder moments. No RPA transition-only recurrence
    is used. One matvec body serves the three powers of the full operator.
    """
    def step(value, _):
        value = apply_h(value)
        return value, value if retain_branches else value[0] + value[1]

    _, powers = jax.lax.scan(step, rhs, None, length=3, unroll=1)
    return {"M0": 0.5 * (rhs if retain_branches else rhs[0] + rhs[1]),
            "M1": 0.5 * powers[0], "M2": 0.5 * powers[1],
            "M3": 0.5 * powers[2]}


def _get_block_gmres_solver(matvec, sh, max_iter, tol, dtype,
                            resid_relative_to: str = "b", *, with_slope=False,
                            retain_branches=False, batch_size: int = 1,
                            with_reflection: bool = True,
                            omit_z0_cubed: bool = False):
    """Cached jitted batched-column-scan block-GMRES engine for the screening
    resolvent — the stage-2 SOLVE of :func:`apply_screening_resolvent_block`.

    Returns a ``jax.jit`` function ``(rhs, diag_h, z, operands, tol_rt, deflation=None, x0=None)``
    that scans independent shifted GMRES in batches of ``batch_size`` over the
    probe axis.  The operator STRUCTURE (``matvec``, ``sh``, ``max_iter``,
    ``batch_size``, ``with_reflection``, ``omit_z0_cubed``) is baked into the
    compiled program; ``rhs``, ``diag_h``, ``z``, ``operands``, ``tol_rt``,
    ``deflation``, and optional ``x0`` are RUNTIME ARGUMENTS.

    ``batch_size > 1`` solves ``batch_size`` probe columns in lockstep inside
    :func:`bse_gmres._gmres_solve_core` (``independent_batch_axis=1``), sharing
    one batched matvec per iteration across the chunk while keeping memory
    bounded by the Z-free restarted Krylov workspace.

    ``with_slope`` adds exact even-s derivative actions (and reflected ``-z``
    values when ``with_reflection=True``).  When ``omit_z0_cubed=True``, at
    ``z == 0`` the solver stops at ``R(0)^2 rhs`` (skipping Solve 3 ``R(0)^3``)
    so the caller can form the exact bilinear slope ``w_x X(0)^H Sigma_z X^(2)(0)``.
    """
    batch_size = max(1, int(batch_size))
    key = (id(matvec), int(max_iter), str(resid_relative_to), str(dtype),
           bool(with_slope), bool(retain_branches), batch_size,
           bool(with_reflection), bool(omit_z0_cubed))
    hit = _BLOCK_GMRES_CACHE.get(key)
    if hit is not None:
        return _bind_tol(hit[1], tol)

    @jax.jit
    def _block(rhs, diag_h, z, operands, tol_rt, deflation=None, x0=None, r0=None,
               r0_valid=None, x0_sq=None):
        # rhs: (2, nu, ...) — scan independent GMRES in batches of B over probe axis nu.
        nu = int(rhs.shape[1])
        B = max(1, min(batch_size, nu))
        use_batch = B > 1
        ba_opt = 1 if use_batch else None
        pad = (B - (nu % B)) % B
        n_chunks = (nu + pad) // B
        rest = rhs.shape[2:]
        col_axes = (0,) + tuple(range(2, rhs.ndim))

        def _chunk_axis1(arr):
            if pad > 0:
                p_spec = ((0, 0), (0, pad)) + ((0, 0),) * (arr.ndim - 2)
                arr = jnp.pad(arr, p_spec)
            return jnp.moveaxis(arr.reshape((arr.shape[0], n_chunks, B) + rest), 1, 0)

        rhs_chunks = _chunk_axis1(rhs)
        if x0 is not None and r0 is not None and x0_sq is not None:
            scan_in = (rhs_chunks, _chunk_axis1(x0), _chunk_axis1(r0), _chunk_axis1(x0_sq))
        elif x0 is not None and r0 is not None:
            scan_in = (rhs_chunks, _chunk_axis1(x0), _chunk_axis1(r0))
        elif x0 is not None:
            scan_in = (rhs_chunks, _chunk_axis1(x0))
        else:
            scan_in = rhs_chunks

        def _col_norm(arr):
            return jnp.sqrt(jnp.maximum(
                jnp.real(jnp.sum(jnp.conj(arr) * arr, axis=col_axes)),
                jnp.asarray(0.0, dtype=jnp.finfo(arr.dtype).dtype),
            ))

        def _solve_chunk(carry, item):
            if x0 is not None and r0 is not None and x0_sq is not None:
                rhs_b, x0_b, r0_b, x0_sq_b = item
            elif x0 is not None and r0 is not None:
                rhs_b, x0_b, r0_b = item
                x0_sq_b = None
            elif x0 is not None:
                rhs_b, x0_b = item
                r0_b, x0_sq_b = None, None
            else:
                rhs_b, x0_b, r0_b, x0_sq_b = item, None, None, None
            x, k_used = _gmres_solve_core(
                matvec, rhs_b, diag_h, z, operands, max_iter, tol_rt,
                x0=x0_b, r0=r0_b, r0_valid=r0_valid,
                resid_relative_to=resid_relative_to,
                deflation=deflation, independent_batch_axis=ba_opt)
            k_used = jnp.reshape(k_used, (B,))
            nrhs = _col_norm(rhs_b)
            safe_nrhs = jnp.where(nrhs == 0.0, jnp.asarray(1.0, dtype=nrhs.dtype), nrhs)
            r_true = jax.lax.cond(
                jnp.any(nrhs > 0.0),
                lambda _: rhs_b - _apply_shifted_matvec(matvec, x, z, operands),
                lambda _: jnp.zeros_like(rhs_b),
                None,
            )
            resid = jnp.where(nrhs == 0.0, jnp.asarray(0.0, dtype=nrhs.dtype),
                              _col_norm(r_true) / safe_nrhs)

            def read(value):
                return jnp.moveaxis(value, 1, 0) if retain_branches else (value[0] + value[1])

            s = read(x)
            if with_slope:
                def solve(b, shift, *, reflected=False, x0_s=None):
                    # Legacy 2-tuple (U, C) deflation is z-specific; 4-tuple
                    # (U_q, K_q, T_q, S_q) two-level deflation works at all z including -z.
                    defl_use = (None if (reflected and deflation is not None and len(deflation) == 2)
                                else deflation)
                    result, count = _gmres_solve_core(
                        matvec, b, diag_h, shift, operands, max_iter, tol_rt,
                        x0=x0_s, resid_relative_to=resid_relative_to,
                        deflation=defl_use, independent_batch_axis=ba_opt)
                    count = jnp.reshape(count, (B,))
                    norm = _col_norm(b)
                    safe_norm = jnp.where(norm == 0.0, jnp.asarray(1.0, dtype=norm.dtype), norm)
                    error = jax.lax.cond(
                        jnp.any(norm > 0.0),
                        lambda _: b - _apply_shifted_matvec(matvec, result, shift, operands),
                        lambda _: jnp.zeros_like(b),
                        None,
                    )
                    res = jnp.where(norm == 0.0, jnp.asarray(0.0, dtype=norm.dtype),
                                    _col_norm(error) / safe_norm)
                    return result, res, count

                if with_reflection:
                    if omit_z0_cubed:
                        squared, res2, cnt2 = solve(x, z, x0_s=x0_sq_b)

                        def _at_zero_r(_):
                            return squared, x, res2, cnt2

                        def _away_r(_):
                            refl, r3, c3 = solve(rhs_b, -z, reflected=True)
                            return (-squared / (2 * z), refl,
                                    jnp.maximum(res2, r3), jnp.maximum(cnt2, c3))

                        slope, reflected, res, count = jax.lax.cond(
                            z == 0, _at_zero_r, _away_r, operand=None)
                    else:
                        slope, reflected, res, count = _resolvent_response_actions(
                            solve, rhs_b, z, x)
                    fields = {"dWc_ds": read(slope), "Wc_minus_z": read(reflected)}
                else:
                    squared, res2, cnt2 = solve(x, z, x0_s=x0_sq_b)
                    if omit_z0_cubed:
                        z_safe = jnp.where(z == 0, jnp.asarray(1.0, dtype=z.dtype), 2 * z)
                        slope = jnp.where(z == 0, squared, -squared / z_safe)
                        res, count = res2, cnt2
                    else:
                        def _at_zero_nc(_):
                            cubed, r3, c3 = solve(squared, z)
                            return cubed, jnp.maximum(res2, r3), jnp.maximum(cnt2, c3)

                        def _away_nc(_):
                            return -squared / (2 * z), res2, cnt2

                        slope, res, count = jax.lax.cond(
                            z == 0, _at_zero_nc, _away_nc, operand=None)
                    fields = {"dWc_ds": read(slope)}
                return carry, (s, jnp.maximum(resid, res),
                               jnp.maximum(k_used, count), fields)
            return carry, (s, resid, k_used)

        # unroll=1: ONE Krylov workspace alive at a time.
        _, result = jax.lax.scan(_solve_chunk, None, scan_in, unroll=1)

        def _unchunk(arr):
            return arr.reshape((n_chunks * B,) + arr.shape[2:])[:nu]

        resids = _unchunk(result[1])
        iters = _unchunk(result[2])

        def layout(value):
            flat = _unchunk(value)
            return jax.lax.with_sharding_constraint(
                jnp.moveaxis(flat, 1, 0) if retain_branches else flat,
                sh.X_full if retain_branches else sh.X)

        s_all = layout(result[0])
        if with_slope:
            return s_all, resids, iters, {
                name: layout(value) for name, value in result[3].items()}
        return s_all, resids, iters

    _BLOCK_GMRES_CACHE[key] = (matvec, _block)
    return _bind_tol(_block, tol)


def _get_block_moment_actions(matvec, sh, dtype, *, retain_branches=False,
                              batch_size: int = 1):
    """Cached exact H-power actions, batched by ``batch_size`` over probe columns."""
    batch_size = max(1, int(batch_size))
    key = ("moments", id(matvec), str(dtype), bool(retain_branches), batch_size)
    hit = _BLOCK_GMRES_CACHE.get(key)
    if hit is not None:
        return hit[1]

    @jax.jit
    def moments(rhs, operands):
        nu = int(rhs.shape[1])
        B = max(1, min(batch_size, nu))
        pad = (B - (nu % B)) % B
        n_chunks = (nu + pad) // B
        rest = rhs.shape[2:]
        rhs_p = (jnp.pad(rhs, ((0, 0), (0, pad)) + ((0, 0),) * (rhs.ndim - 2))
                 if pad > 0 else rhs)
        rhs_chunks = jnp.moveaxis(
            rhs_p.reshape((rhs.shape[0], n_chunks, B) + rest), 1, 0)

        def chunk_step(carry, rhs_b):
            fields = _moment_response_actions(
                lambda value: matvec(value, *operands), rhs_b,
                retain_branches=retain_branches)
            return carry, {name: (jnp.moveaxis(val, 1, 0) if retain_branches else val)
                           for name, val in fields.items()}

        _, fields = jax.lax.scan(chunk_step, None, rhs_chunks, unroll=1)

        def _layout(val):
            flat = val.reshape((n_chunks * B,) + val.shape[2:])[:nu]
            return jax.lax.with_sharding_constraint(
                jnp.moveaxis(flat, 1, 0) if retain_branches else flat,
                sh.X_full if retain_branches else sh.X)

        return {name: _layout(val) for name, val in fields.items()}

    _BLOCK_GMRES_CACHE[key] = (matvec, moments)
    return moments


def _bind_tol(block, tol):
    """Bind the runtime ``tol`` so callers keep the 4-argument call shape."""
    def call(rhs, diag_h, z, operands, deflation=None, x0=None, r0=None,
             r0_valid=None, x0_sq=None):
        return block(rhs, diag_h, z, operands,
                     jnp.asarray(tol, dtype=jnp.float64), deflation, x0, r0,
                     r0_valid, x0_sq)

    call.lower = (lambda rhs, diag_h, z, operands, deflation=None, x0=None, r0=None,
                  r0_valid=None, x0_sq=None: block.lower(
                      rhs, diag_h, z, operands, jnp.asarray(tol, dtype=jnp.float64),
                      deflation, x0, r0, r0_valid, x0_sq))
    return call


_Z0_BILINEAR_CACHE = {}


def z0_bilinear_slope_tile(
    x_val: jax.Array,
    x_sq: jax.Array,
    *,
    spin_weight: float,
    mesh_xy: Mesh,
) -> jax.Array:
    """Exact ``z = 0`` bilinear slope ``w_x X(0)^H Sigma_z X^(2)(0)`` on ``P('x','y')``.

    Because ``K = Sigma_z H`` is Hermitian, ``R(0)^H = Sigma_z R(0) Sigma_z``, so
    ``V_q C_lift R_0(0)^3 B = w_x X_0(0)^H Sigma_z X_0^(2)(0)`` (and on
    ``route='plain'``, ``C_plain R(0)^3 B = w_x X(0)^H Sigma_z X^(2)(0)``)
    eliminating Solve 3 (``R(0)^3``) completely at ``z = 0``.  Uses two
    ``ordered_psum_scatter`` reductions (over ``x`` for ``c`` and ``y`` for
    ``v``) to land directly on ``NamedSharding(mesh_xy, P('x', 'y'))``.
    """
    from common.collectives import ordered_psum_scatter
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    sh = make_bse_shardings(mesh_xy)
    n_probe = int(x_val.shape[1])
    key = (sh.X_full, sh.V, tuple(int(s) for s in x_val.shape), str(x_val.dtype))
    fn = _Z0_BILINEAR_CACHE.get(key)
    if fn is None:
        def _local_bilinear(xv, xs, wx):
            xr = xv[0].reshape((n_probe, -1))
            xa = xv[1].reshape((n_probe, -1))
            yr = xs[0].reshape((n_probe, -1))
            ya = xs[1].reshape((n_probe, -1))
            g_loc = (jnp.conj(xr) @ yr.T) - (jnp.conj(xa) @ ya.T)
            g_x = (ordered_psum_scatter(g_loc, axis_name="x", scatter_dimension=0, tiled=True)
                   if px > 1 else g_loc)
            g_xy = (ordered_psum_scatter(g_x, axis_name="y", scatter_dimension=1, tiled=True)
                    if py > 1 else g_x)
            return wx * g_xy

        _mapped = jax.shard_map(
            _local_bilinear,
            mesh=mesh_xy,
            in_specs=(sh.X_full.spec, sh.X_full.spec, P()),
            out_specs=sh.V.spec,
            check_vma=False,
        )
        fn = jax.jit(
            _mapped,
            in_shardings=(sh.X_full, sh.X_full, NamedSharding(mesh_xy, P())),
            out_shardings=sh.V,
        )
        _Z0_BILINEAR_CACHE[key] = fn
    return fn(x_val, x_sq, jnp.asarray(float(spin_weight), dtype=jnp.float64))


_CONFLUENT_BILINEAR_CACHE: dict = {}


def bilinear_confluent_block(
    x_1: jax.Array,
    x_2: jax.Array,
    z_bar: complex,
    *,
    spin_weight: float,
    mesh_xy: Mesh,
) -> jax.Array:
    """Exact confluent Gram block ``Q_1^H dW_c(conj(s))/ds Q_2`` via ``Sigma_z``.

    Because ``K = Sigma_z H`` is Hermitian at every ``q``, ``R(conj(z))^H Sigma_z
    = Sigma_z R(z)``, so for ``X_1 = R(z) B Q_1`` and ``X_2 = R(conj(z)) B Q_2``::

        Q_1^H dW_c(conj(s))/ds Q_2 = -(w_x / (2 conj(z))) X_1^H Sigma_z X_2

    Eliminates Solve 2 (``R^2``) completely on tangential line supports.
    Returns a replicated ``(r_1, r_2)`` complex128 matrix on ``P()``.
    """
    from common.collectives import ordered_psum
    sh = make_bse_shardings(mesh_xy)
    r1 = int(x_1.shape[1])
    r2 = int(x_2.shape[1])
    key = (sh.X_full, tuple(int(s) for s in x_1.shape), tuple(int(s) for s in x_2.shape),
           str(x_1.dtype))
    fn = _CONFLUENT_BILINEAR_CACHE.get(key)
    if fn is None:
        rep_sh = NamedSharding(mesh_xy, P())

        def _local_block(x1, x2, pref):
            x1r = x1[0].reshape((r1, -1))
            x1a = x1[1].reshape((r1, -1))
            x2r = x2[0].reshape((r2, -1))
            x2a = x2[1].reshape((r2, -1))
            g_loc = (jnp.conj(x1r) @ x2r.T) - (jnp.conj(x1a) @ x2a.T)
            g_tot = ordered_psum(g_loc, axis_name=("x", "y"))
            return pref * g_tot

        _mapped = jax.shard_map(
            _local_block,
            mesh=mesh_xy,
            in_specs=(sh.X_full.spec, sh.X_full.spec, P()),
            out_specs=P(),
            check_vma=False,
        )
        fn = jax.jit(
            _mapped,
            in_shardings=(sh.X_full, sh.X_full, rep_sh),
            out_shardings=rep_sh,
        )
        _CONFLUENT_BILINEAR_CACHE[key] = fn
    from .bse_gmres import _put_replicated
    pref = _put_replicated(
        np.asarray(-float(spin_weight) / (2.0 * complex(z_bar)), dtype=np.complex128),
        x_1,
    )
    return fn(x_1, x_2, pref)


_PROBE_RHS_CACHE = {}


def _get_probe_rhs_program(gen, sh, nk, *, physical_branches=False):
    """The executed seed program, also lowered by the probe memory planner."""
    key = (id(gen), sh.X_full, int(nk), bool(physical_branches))
    hit = _PROBE_RHS_CACHE.get(key)
    if hit is None:
        @jax.jit
        def seed(g, psi_c, psi_v, v, psi_c_a=None, psi_v_a=None):
            r = jax.lax.with_sharding_constraint(
                jnp.broadcast_to(g[:, :, None], (*g.shape, nk)), sh.S)
            f = jax.lax.with_sharding_constraint(gen(r, psi_c, psi_v, v), sh.X)
            fa = (gen(r, jnp.conj(psi_c_a), jnp.conj(psi_v_a), v)
                  if physical_branches else f)
            return jax.lax.with_sharding_constraint(
                jnp.stack([f, -fa], axis=0).astype(jnp.complex128), sh.X_full)

        hit = (gen, seed)
        _PROBE_RHS_CACHE[key] = hit
    return hit[1]


def build_probe_rhs(G_zeta, data, gen, sh):
    """Stage 1 (SEED) alone: the probe block's pair-basis right-hand side.

    ``z``-INDEPENDENT — it reads only the probe block and the q-shifted payload
    — so a caller that sweeps frequencies at fixed ``(q, probe block)`` builds
    it ONCE here and hands it to :func:`apply_screening_resolvent_block` as
    ``rhs=``, instead of paying the reshard + generator dispatch again at every
    ``z``.  Extracted, not duplicated: the function below calls this one.

    Returns ``rhs`` on ``sh.X_full`` = ``(2, n_probe, c_X, v_Y, k)``.
    """
    n_probe = int(G_zeta.shape[0])
    from runtime.padding import authenticate_padded_axis
    authenticate_padded_axis(
        n_probe, n_probe, sh.X.mesh, name="BSE probe carrier",
        spec=P("y", None), axis=0)
    nk = int(data["nkx"] * data["nky"] * data["nkz"])
    # Process-local (scorecard AA.1): the probe block is identical on every
    # rank; ``np.broadcast_to`` keeps the host operand a zero-copy view, so
    # each rank materialises only its own shard — where plain ``device_put``
    # of the materialised broadcast paid a P × n_probe·n_rmu·nk·8 B
    # assert_equal all-gather.  LORRAX_CHECK_REPLICA=1 re-arms the check.
    if isinstance(G_zeta, jax.Array):
        g = jax.lax.with_sharding_constraint(G_zeta, sh.S_k0)
    else:
        G0 = np.asarray(G_zeta)
        probe_dtype = np.complex128 if np.iscomplexobj(G0) else np.float64
        g = device_put_process_local(
            np.ascontiguousarray(G0, dtype=probe_dtype), sh.S_k0)
    physical = bool(data.get("physical_branches", False))
    args = (data["psi_c_A_X"], data["psi_v_A_X"]) if physical else ()
    return _get_probe_rhs_program(gen, sh, nk, physical_branches=physical)(
        g, data["psi_c_X"], data["psi_v_X"], data["V_q0"], *args)


_BRANCH_PROJECTION_CACHE = {}


def _get_branch_projection_program(snapshot, sh):
    """Executed two-leg density readout, shared with its memory admission."""
    key = (id(snapshot), sh.V)
    hit = _BRANCH_PROJECTION_CACHE.get(key)
    if hit is None:
        def project(pair, c, v, coulomb, ca, va):
            return (snapshot(pair[0], c, v, coulomb)
                    + snapshot(pair[1], jnp.conj(ca), jnp.conj(va), coulomb))

        hit = (snapshot, jax.jit(project,
            in_shardings=(sh.X_full, sh.psi_y, sh.psi_y, sh.V, sh.psi_y, sh.psi_y),
            out_shardings=sh.V))
        _BRANCH_PROJECTION_CACHE[key] = hit
    return hit[1]


def _project_screening_actions(actions, data, snapshot, *, view=None, snapshot_v=None):
    """Project through each physical branch's matched vertex, then add."""
    keys = ("psi_c_Y", "psi_v_Y", "psi_c_A_Y", "psi_v_A_Y")
    sdata = {key: data[key] for key in keys if key in data}
    if view is not None:
        sdata = view(sdata)
    v = data["V_q0"] if snapshot_v is None else snapshot_v
    if data.get("physical_branches", False):
        project = _get_branch_projection_program(snapshot, make_bse_shardings(v.sharding.mesh))
        return {name: project(value, sdata["psi_c_Y"], sdata["psi_v_Y"], v,
                              sdata["psi_c_A_Y"], sdata["psi_v_A_Y"])
                for name, value in actions.items()}
    return {name: snapshot(value, sdata["psi_c_Y"], sdata["psi_v_Y"], v)
            for name, value in actions.items()}


def apply_screening_resolvent_block(G_zeta, z, data, matvec, diag_h, gen,
                                    snapshot, sh, *, max_iter, tol,
                                    return_iters: bool = False,
                                    operands_fn=matvec_operands,
                                    rhs=None,
                                    resid_relative_to: str = "b",
                                    solve_data=None,
                                    snapshot_v=None,
                                    deflation=None,
                                    view=None,
                                    with_slope=False,
                                    batch_size: int = 1,
                                    with_reflection: bool = True,
                                    omit_z0_cubed: bool = False,
                                    x0=None,
                                    r0=None,
                                    r0_valid=None,
                                    x0_sq=None,
                                    return_pair_solution: bool = False):
    """Screened-Coulomb resolvent on a block of probe columns — the ONE engine.

    ``view`` (optional) maps ``data`` to the ring layout for the two eager
    stages, the seed and the snapshot, when the payload's psi carriers rest in
    another layout (``w_ladder`` rests psi 2-D); the jitted solve takes
    ``data`` as is.  ``None`` is the historical call.

    ``with_slope`` appends a dictionary of ``dWc_ds`` (Ry^-1, s=z_Ry^2)
    and ``Wc_minus_z`` (Ry) tiles to the historical return tuple. It never
    symmetrizes either value: the caller must certify the even-s assumption.

    Computes ``W(omega) - v`` tiles from the non-TDA RPA density-response
    resolvent ``v (z - H_RPA)^{-1} v`` for a whole block of centroid-space probe
    columns at once, and is the single shared implementation behind
    ``--compare-w0`` today and the future Lanczos-chain ``W(omega)`` model.

    Data flow (the three-stage seam the future model reuses verbatim):

      1. SEED (zeta -> pair, batched, ``gen`` shard_map).  Each probe column
         ``nu`` is a density-space vector ``g``; the transition generator applies
         ``v`` then the pair-density vertex, ``f = M^dag (v g)``, and the non-TDA
         RHS is the density super-vertex ``[f; -f]`` (both blocks carry the same
         ``f`` — the ring coupling makes excitation/de-excitation vertices
         coincide).  Output pair-basis block ``sh.X_full`` = ``(2, nu, c_X, v_Y, k)``,
         with ``nu`` a REPLICATED batch axis (the pair basis already tiles c on x
         and v on y — the probe axis has no free mesh axis and stays replicated
         through the solve; only the boundaries carry it as a shardable index).

      2. SOLVE (operator application).  Per-column-independent shifted GMRES via
         ``lax.scan`` over the probe axis — one Krylov subspace alive at a time
         (no N-way unrolled slot pile-up), bit-identical to the per-column loop
         it replaces because the GMRES norm/least-squares reductions are global
         per single column.  The scan stacks the readouts ``s = x[0] + x[1]``
         into ``sh.X`` = ``(nu, c_X, v_Y, k)`` and the per-column relative
         residuals.  Runs inside the cached, jitted :func:`_get_block_gmres_solver`
         engine with the q/omega-dependent tensors (``rhs``, ``diag_h``, ``z``,
         ``matvec_operands``) as RUNTIME ARGUMENTS, so it compiles ONCE per
         operator structure and every later q / omega is dispatch-only.

      3. PROJECT (pair -> zeta, batched, reduce-scatter ``snapshot``).  The
         density-snapshot vertex applies the pair density then ``v``,
         ``w(mu) = v (M s)``, and — because ``snapshot`` was built with
         ``scatter_nu_on_y=True`` — reduce-scatters the ``nu`` batch onto ``y``
         while completing the V_q0 contraction, emitting the tile directly as
         ``W(mu_X, nu_Y)`` = ``sh.V``.  No replicated ``(mu, nu)`` is ever formed.

    Block-Lanczos plug-in (future W(omega), do NOT build here).  The screening
    matvec (``build_bse_ring_matvec_full(screening=True)``) is symmetric under
    the symplectic metric, so a single block-Lanczos run seeded with the SAME
    stage-1 pair-basis block ``rhs`` (the v-probe seeds) tridiagonalizes the
    screening operator ONCE; every ``omega`` is then a small
    ``(T - z)^{-1}`` resolvent on the projected tridiagonal, and the moments are
    projected back to the zeta basis by the SAME stage-3 ``snapshot``.  Only the
    stage-2 middle swaps (scan-of-GMRES -> one block-Lanczos + per-omega tiny
    solves); stages 1 and 3 — the reshard boundaries — are reused unchanged.
    Keep any such model calling THIS function's seed/project so the layout stays
    single-sourced.

    Parameters
    ----------
    G_zeta : array (n_probe, n_rmu)
        Probe block in the padded centroid basis; row ``i`` is probe column
        ``nu_i`` (typically a unit column ``e_nu`` for a W column, or an identity
        block for the full basis).  ``n_probe`` must be a multiple of ``py`` (the
        reduce-scatter tiles ``nu`` over ``y``); pad with zero rows otherwise.

    Returns
    -------
    W_tile : jax.Array (n_rmu, n_probe), sharding ``sh.V`` = ``P('x', 'y')``
        Column ``i`` is ``W(omega) - v`` for probe ``nu_i`` in the padded centroid
        basis (``mu`` on x, ``nu`` on y).
    resids : jax.Array (n_probe,) float64
        Per-column relative GMRES residual of the shifted system (0 for zero-pad
        columns), so quadrature noise vs solver tolerance stay distinguishable.
    iters : jax.Array (n_probe,) int32 — ONLY when ``return_iters=True``
        Per-column GMRES iteration count actually taken: the ``lax.while_loop``
        exit index, so ``iters.max() == max_iter`` is the signal that columns
        were TRUNCATED at the cap rather than converged.  Opt-in because three
        in-tree gates and two other driver arms unpack the 2-tuple; a
        ``return_iters=False`` caller sees exactly the contract it always had.
    """
    # --- Stage 1: SEED (zeta -> pair), batched over the whole probe block. ---
    # z-independent, so a frequency sweep may hoist it (``rhs=``) — see
    # :func:`build_probe_rhs`, which is where it lives.
    if rhs is None:
        rhs = build_probe_rhs(G_zeta, data if view is None else view(data),
                              gen, sh)                     # (2, nu, c, v, k)

    # --- Stage 2: SOLVE via the cached jitted per-column-scan GMRES engine. ---
    # The engine is keyed on the operator STRUCTURE (matvec); the q/omega-dependent
    # operand arrays flow in as runtime args, so it compiles ONCE and every later
    # q / omega is dispatch-only.  z is passed as a device scalar (not a Python
    # complex) so a different omega stays a runtime arg, never a baked constant.
    physical = bool(data.get("physical_branches", False))
    solver = _get_block_gmres_solver(
        matvec, sh, max_iter, tol, rhs.dtype,
        resid_relative_to, with_slope=with_slope,
        retain_branches=physical,
        batch_size=int(batch_size),
        with_reflection=bool(with_reflection),
        omit_z0_cubed=bool(omit_z0_cubed))
    # operands_fn must match the matvec's build: matvec_operands (10) for
    # every raw-payload operator, ladder_matvec_operands (14) for a
    # ladder_rung_slots build (bse_ring_comm).
    result = solver(rhs, diag_h, jnp.asarray(z, dtype=jnp.complex128),
                    operands_fn(data if solve_data is None else solve_data),
                    deflation, x0, r0, r0_valid, x0_sq)
    s_all, resids, iters = result[:3]

    # --- Stage 3: PROJECT (pair -> zeta), reduce-scatter to W(mu_X, nu_Y). ---
    actions = {"Wc": s_all}
    z0_bilinear_sq = None
    if with_slope:
        raw_fields = dict(result[3])
        if omit_z0_cubed and physical and complex(z) == 0.0:
            z0_bilinear_sq = raw_fields.pop("dWc_ds")
        actions.update(raw_fields)
    projected = _project_screening_actions(
        actions, data, snapshot, view=view, snapshot_v=snapshot_v)
    if z0_bilinear_sq is not None:
        from .bse_preconditioner import exchange_spin_weight
        w_x = exchange_spin_weight(int(data["psi_c_X"].shape[2]), "singlet")
        projected["dWc_ds"] = z0_bilinear_slope_tile(
            s_all, z0_bilinear_sq, spin_weight=w_x, mesh_xy=sh.V.mesh)
    W_tile = projected.pop("Wc")
    if with_slope:
        if return_pair_solution:
            return ((W_tile, resids, iters, projected, s_all) if return_iters
                    else (W_tile, resids, projected, s_all))
        return ((W_tile, resids, iters, projected) if return_iters
                else (W_tile, resids, projected))
    if return_pair_solution:
        return (W_tile, resids, iters, s_all) if return_iters else (W_tile, resids, s_all)
    if return_iters:
        return W_tile, resids, iters
    return W_tile, resids

