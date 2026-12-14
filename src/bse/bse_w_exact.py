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

import time
from functools import lru_cache, partial
import numpy as np
import h5py

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .bse_gmres import (
    RY_TO_EV_DEFAULT, ensure_W_R, build_preconditioner_diagonal_sharded,
    _apply_shifted_matvec, _gmres_solve_core, matvec_operands,
)
from .bse_io import (load_bse_data_from_restart_sharded)
from file_io.restart_bundle import (_find_restart_file)
from .bse_ring_comm import (
    build_bse_ring_matvec_full,
    build_realspace_random_transition_generator,
    build_density_snapshot_operator,
    create_mesh_xy_from_flags,
    make_bse_shardings,
)
from .bse_preconditioner import compute_pair_amplitude
from common.collectives import (device_put_process_local, gather_to_host,
                                rank0_transaction)
import common.timing as timing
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


def _resolve_wc_columns(cols, z, data, matvec, diag_h, gen, snapshot, sh,
                        *, max_iter, tol, return_iters: bool = False):
    """Resolve the ``W(omega) - v`` columns listed in ``cols`` (head-less q=0
    tile, padded centroid space) via :func:`apply_screening_resolvent_block`.

    Builds the unit-column probe block for ``cols`` (zero-padded up to a multiple
    of ``py``), solves once, and returns the assembled device tile.

    Returns ``(W_tile[n_rmu, n_pad] sh.V, resids[n_pad])``, where column ``i`` of
    ``W_tile`` (``W_tile[:, i]``) is ``W - v`` for probe ``cols[i]``; the final
    ``n_pad - len(cols)`` columns are zero pad.  ``W_tile.sharding.spec`` is
    ``P('x', 'y')`` = ``(mu_X, nu_Y)``.  With ``return_iters=True`` the tuple
    gains the per-column GMRES iteration count — see
    :func:`apply_screening_resolvent_block` for why that is opt-in.
    """
    n_rmu = int(data["V_q0"].shape[0])
    cols = np.asarray(cols, dtype=int)
    from runtime.padding import padded_axis
    n_pad = padded_axis(
        len(cols), sh.X.mesh, name="BSE exact-W probe carrier",
        spec=P("y", None), axis=0).carrier
    G = np.zeros((n_pad, n_rmu), dtype=np.float64)
    for i, nu0 in enumerate(cols):
        G[i, int(nu0)] = 1.0
    return apply_screening_resolvent_block(
        G, z, data, matvec, diag_h, gen, snapshot, sh, max_iter=max_iter, tol=tol,
        return_iters=return_iters)


def _select_compare_cols(T, nlog, n_cols, seed):
    """A mix of the largest-||W0-V|| columns and random columns (logical range)."""
    col_norm = np.linalg.norm(T[:nlog, :nlog], axis=0)
    order = np.argsort(-col_norm)
    n_large = (n_cols + 1) // 2
    large = order[:n_large]
    rng = np.random.default_rng(seed)
    remaining = np.setdiff1d(np.arange(nlog), large)
    n_rand = min(n_cols - n_large, remaining.size)
    rand = (rng.choice(remaining, size=n_rand, replace=False)
            if n_rand > 0 else np.empty(0, dtype=int))
    return np.concatenate([large, rand]).astype(int), col_norm


def _parse_cols(col_str, n_mu, n_cols, seed):
    if col_str:
        cols = [int(x) for x in col_str.split(",") if x.strip() != ""]
        return np.array([c for c in cols if 0 <= c < n_mu], dtype=int)
    if n_cols is not None:
        rng = np.random.default_rng(seed)
        if n_cols >= n_mu:
            return np.arange(n_mu, dtype=int)
        return rng.choice(n_mu, size=n_cols, replace=False)
    return np.arange(n_mu, dtype=int)


def run_w_omega_chain_compare(
    data, mesh_xy, cols, *, freqs_ev, chain_len, chain_sweep,
    ry_to_ev, gmres_max_iter, gmres_tol, disk_tile=None, nlog=None,
    label="", print_fn=log.info,
):
    """Validate the Lanczos-chain W(omega) model against the shifted-solve oracle.

    Builds ONE block-Lanczos chain (:func:`w_omega_chain.build_w_omega_chain`) at
    ``chain_len`` for the probe ``cols``, then for every complex frequency in
    ``freqs_ev`` (each ``omega + i eta`` in eV — covers the static ``omega=0``,
    imaginary-axis ``i b``, and real-axis ``a + i eta`` cases) evaluates the chain
    at each truncated length in ``chain_sweep`` and compares to the per-omega
    oracle ``_resolve_wc_columns`` (fresh shifted block-GMRES).  At ``omega=0``
    also reports closure against the on-disk ``disk_tile`` (``W0 - V``), the GW
    ground truth.  Prints a per-omega convergence table (rel_err vs chain length)
    and a timing / omega-count break-even summary (the whole point: amortize the
    chain build over many frequencies).  Returns a results dict for the gate.

    ``cols`` are the probe density columns (``T``-largest + random mix); the chain
    block width is ``p = len(cols)``.  ``disk_tile`` / ``nlog`` are the head-less
    ``(W0 - V)`` numpy tile and its logical mu extent (omega=0 ground truth)."""
    from . import w_omega_chain as woc

    matvec, diag_h, gen, snapshot, sh = _build_rpa_resolvent(mesh_xy, data)
    cols = np.asarray(cols, dtype=int)
    p = len(cols)
    if nlog is None:
        nlog = int(data["n_rmu"])

    def _oracle(z):
        W_tile, resids = _resolve_wc_columns(
            cols, z, data, matvec, diag_h, gen, snapshot, sh,
            max_iter=gmres_max_iter, tol=gmres_tol)
        # gather_to_host, not device_get: W_tile is sh.V = P('x','y'), so at
        # P>1 its shards live on other processes and device_get RAISES.  The
        # helper's three arms cover the 1-GPU case with the same plain
        # device_get, so this costs nothing there.
        return (gather_to_host(W_tile), gather_to_host(resids)[:p])

    def _chain_eval(z, m_use=None):
        (W_tile,) = woc.eval_w_omega_chain(chain, data, snapshot, sh, z, m_use=m_use)
        return W_tile

    # ---- build the chain ONCE (timed, warm) ----
    # Warm at the SAME chain_len that is about to be timed.  This used to warm
    # at min(2, chain_len), which was enough when every compiled thing in the
    # chain was an m-independent leaf; the chain step is now one program whose
    # (m,p,c,v,k) buffer makes m part of its signature, so a 2-step warm-up
    # compiles a DIFFERENT program and the timed build below would carry a
    # compile it claims not to.  MEASURED (Si 4x4x4, P=4, chain_len=32): 1.370 s
    # with the 2-step warm-up against 0.349 s genuinely warm.  The extra full
    # build is discarded work by design -- that is what a warm-up is.
    woc.build_w_omega_chain(data, matvec, gen, sh, cols, chain_len)  # warm compile
    t0 = time.perf_counter()
    chain = woc.build_w_omega_chain(data, matvec, gen, sh, cols, chain_len)
    jax.block_until_ready(chain["V_stack"])
    t_build = time.perf_counter() - t0

    sweep = sorted({int(m) for m in chain_sweep if 1 <= int(m) <= chain_len})
    if chain_len not in sweep:
        sweep.append(chain_len)

    print_fn(f"\n=== W(omega) Lanczos-chain vs oracle{(' ' + label) if label else ''} ===")
    print_fn(f"probe cols={list(cols)}  block p={p}  chain_len={chain_len}  "
             f"chain build={t_build:.3f}s ({chain_len} matvecs)")
    print_fn("chain residual ||beta_m|| by length: " + ", ".join(
        f"m={m}:{woc.chain_residual_norm(chain, m):.2e}" for m in sweep))

    results = {"t_build": t_build, "chain_len": chain_len, "by_freq": {},
               "cols": cols, "p": p}

    # timing probes (warm) at a representative interior z
    z_probe = (1.0 + 0.2j) / ry_to_ev
    jax.block_until_ready(_chain_eval(z_probe))             # warm
    t_c0 = time.perf_counter(); jax.block_until_ready(_chain_eval(z_probe)); t_chain_eval = time.perf_counter() - t_c0
    _oracle(z_probe)                                        # warm
    t_o0 = time.perf_counter(); _oracle(z_probe); t_oracle = time.perf_counter() - t_o0
    results["t_chain_eval"] = t_chain_eval
    results["t_oracle"] = t_oracle

    hdr = (f"{'freq(eV)':>16} {'m':>4} {'rel_vs_oracle':>14} "
           f"{'rel_vs_disk':>12} {'gmres_resid':>12}")
    print_fn(hdr)
    print_fn("-" * len(hdr))
    for w_ev in freqs_ev:
        w_ev = complex(w_ev)
        z = w_ev / ry_to_ev
        w_oracle, resid = _oracle(z)
        is_static = abs(w_ev) < 1e-12
        flabel = f"{w_ev.real:+.3f}{w_ev.imag:+.3f}i"
        for m in sweep:
            wc = gather_to_host(_chain_eval(z, m_use=m))
            rel_o = float(max(
                np.linalg.norm(wc[:nlog, i] - w_oracle[:nlog, i])
                / max(np.linalg.norm(w_oracle[:nlog, i]), 1e-300)
                for i in range(p)))
            if is_static and disk_tile is not None:
                rel_disk = float(max(
                    np.linalg.norm(wc[:nlog, i] - disk_tile[:nlog, int(cols[i])])
                    / max(np.linalg.norm(disk_tile[:nlog, int(cols[i])]), 1e-300)
                    for i in range(p)))
            else:
                rel_disk = np.nan
            print_fn(f"{flabel:>16} {m:4d} {rel_o:14.3e} "
                     f"{rel_disk:12.3e} {float(resid.max()):12.3e}")
            results["by_freq"].setdefault(flabel, {})[m] = {
                "rel_vs_oracle": rel_o, "rel_vs_disk": rel_disk,
                "gmres_resid": float(resid.max())}
        print_fn("-" * len(hdr))

    # amortization / break-even
    denom = t_oracle - t_chain_eval
    breakeven = (t_build / denom) if denom > 0 else float("inf")
    print_fn(f"\nTiming (warm): chain build {t_build:.3f}s | per-omega oracle "
             f"{t_oracle*1e3:.1f} ms | per-omega chain eval {t_chain_eval*1e3:.1f} ms")
    print_fn(f"omega-count break-even: chain wins after ~{breakeven:.1f} frequencies "
             f"(each extra omega is ~{t_oracle/max(t_chain_eval,1e-9):.0f}x cheaper "
             f"than a fresh oracle solve).")
    results["breakeven_omega_count"] = breakeven
    return results


def main(argv=None) -> None:
    import argparse
    from runtime import bootstrap

    bootstrap()

    parser = argparse.ArgumentParser(allow_abbrev=False,
        description="Exact W_c(omega) via the non-TDA RPA density resolvent")
    parser.add_argument("-i", "--input", required=True, help="COHSEX input file")
    parser.add_argument("--compare-w0", action="store_true",
                        help="Cross-check v(0-H_RPA)^-1 v against the restart's "
                             "(W0_qmunu - V_qmunu) q=0 tile.")
    parser.add_argument("--compare-wq", action="store_true",
                        help="Finite-q generalization of --compare-w0: loop over the "
                             "symmetry-reduced (IBZ) q-grid one at a time and cross-check "
                             "each W_q against its own (W0_qmunu - V_qmunu)[q_flat] tile.")
    parser.add_argument("--w-omega-chain", action="store_true",
                        help="Full-frequency W(omega) model: build ONE block-Lanczos "
                             "chain per q and evaluate W_q(omega)-v_q across a frequency "
                             "grid with NO per-omega solve; validate vs the shifted-solve "
                             "oracle (the amortized production path).")
    parser.add_argument("--chain-len", type=int, default=32,
                        help="Block-Lanczos chain length (blocks) for --w-omega-chain "
                             "(the accuracy knob: ~1e-6 on the imaginary axis, ~2e-4 "
                             "static at 32 on the MoS2 fixture; raise for tighter).")
    parser.add_argument("--chain-sweep", type=str, default=None,
                        help="Comma list of chain lengths for the convergence table "
                             "(default: 4,8,12,16,chain_len).")
    parser.add_argument("--chain-freqs-ev", type=str, default=None,
                        help="Comma list of complex frequencies (eV), e.g. "
                             "'0,2j,4j,1.5+0.2j'; default samples 0, imaginary axis, "
                             "and real axis + i*eta.")
    parser.add_argument("--chain-q", type=str, default=None,
                        help="Finite q as 'qx,qy,qz' kgrid steps for --w-omega-chain "
                             "(default: also do the smallest nonzero IBZ q).")
    parser.add_argument("--n-val", type=int, default=None,
                        help="Valence bands (default: FULL chi0 window = n_occ).")
    parser.add_argument("--n-cond", type=int, default=None,
                        help="Conduction bands (default: FULL chi0 window).")
    parser.add_argument("--px", type=int, default=None,
                        help="mesh rows; default = the run's square startup "
                             "mesh")
    parser.add_argument("--py", type=int, default=None,
                        help="mesh columns; must equal --px, and px*py must "
                             "be the job's device count")
    parser.add_argument("--omega-ev", type=float, default=0.0,
                        help="Real frequency omega in eV (default: 0, static W0).")
    parser.add_argument("--eta-ev", type=float, default=0.0,
                        help="Imaginary broadening eta in eV (default: 0).")
    parser.add_argument("--cols", type=str, default=None,
                        help="Comma-separated mu indices to compute (0-based).")
    parser.add_argument("--n-cols", type=int, default=6,
                        help="Number of probe columns (compare-w0: largest-|W0-V| "
                             "+ random mix; else random).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gmres-max-iter", type=int, default=200)
    parser.add_argument("--gmres-tol", type=float, default=1e-10)
    parser.add_argument("--ry-to-ev", type=float, default=RY_TO_EV_DEFAULT)
    parser.add_argument("--out", type=str, default="Wc_exact.h5")
    args = parser.parse_args(argv)

    timing.reset()
    # Omitted --px/--py = the run's canonical square mesh, not 1x1; a given
    # shape must BE that mesh (bse_ring_comm.create_mesh_xy_from_flags).
    mesh_xy = create_mesh_xy_from_flags(args.px, args.py)
    args.px, args.py = tuple(int(n) for n in mesh_xy.devices.shape)
    restart_file = _find_restart_file(args.input)

    # BAND-WINDOW PARITY: the Casida pair basis must span the SAME band window the
    # GW chi0 (compute_screening) consumed = ALL occupied x ALL conduction bands
    # stored in the restart (n_val=n_occ, n_cond=nb-n_occ).  Default None -> the loader
    # takes every band the file holds on that side.  A smaller hand window
    # would drop transitions chi0 included and fail by construction.
    n_val, n_cond = args.n_val, args.n_cond

    # Both the rung and the cross-check target are the stored RPA W(0).
    from file_io.restart_bundle import require_w0_series
    require_w0_series(restart_file, "w_rpa",
                      consumer="bse_w_exact (rung and W(0) cross-check target)")
    with timing.section("w_exact.load"):
        data = load_bse_data_from_restart_sharded(
            restart_file, n_val=n_val, n_cond=n_cond, mesh_xy=mesh_xy,
            input_file=args.input, inject_head=False,
            load_v_qirr=(args.compare_wq or args.w_omega_chain), w_series="w_rpa")

    n_rmu = int(data["V_q0"].shape[0])
    nlog = int(data["n_rmu"])
    z = (args.omega_ev + 1j * args.eta_ev) / args.ry_to_ev
    log.info(f"chi0 window: n_val={data['n_val']} n_cond={data['n_cond']} "
             f"(full occ x cond; matches GW compute_screening), "
             f"nk={int(data['nkx']*data['nky']*data['nkz'])}, N_mu={nlog} (padded {n_rmu})")
    log.info(f"omega={args.omega_ev} eV  eta={args.eta_ev} eV  z={z:.6e} Ry  "
             f"gmres(max_iter={args.gmres_max_iter}, tol={args.gmres_tol:g}); head-less bodies")

    if args.compare_wq:
        # Finite-q generalization: loop the symmetry-reduced (IBZ) q-grid one at a
        # time (NO batching across q), build the q-shifted screening data, resolve
        # W_q, and compare each against its OWN stored (W0_qmunu - V_qmunu)[q_flat]
        # tile (finite-q tiles are ~3% non-covariant under centroid permutation, so
        # NEVER validate by sym-unfolding between q's — always vs the own tile).
        # THE q LOOP LIVES IN ``w_ladder.sweep_q_wedge`` — this arm is a caller.
        # Function-level import: w_ladder imports this module at module level
        # (it reuses build_finite_q_data / apply_screening_resolvent_block), so a
        # module-level import here would be a cycle.  Same shape as the GW stage
        # helper's lazy `import bse`.
        from .w_ladder import sweep_q_wedge
        q_list = _symmetry_reduced_q_list(args.input)
        nky_, nkz_ = int(data["nky"]), int(data["nkz"])
        # The q-INDEPENDENT resolvent engine is built ONCE inside the sweep.
        # matvec / gen / snapshot depend only on (mesh, k-grid, pad sizes) — NOT
        # on q — so they are shared across every q; only the operand DATA (rolled
        # psi_c/eps_c, the V_qmunu[q] tile, the hoisted M's) and the
        # preconditioner diagonal change, and those flow as RUNTIME ARGS into the
        # single compiled block-GMRES engine.  Result: the engine compiles once
        # (first q) and every later q is dispatch-only (PHASE2_LOG "per-q
        # recompile elimination").
        log.info(f"\nFinite-q W_q resolvent cross-check: {len(q_list)} symmetry-reduced "
                 f"q-points (IBZ), one at a time; each vs its own (W0-V)[q_flat] tile")
        log.info("shared resolvent engine (matvec/gen/snapshot) built once; per-q "
                 "operands (rolled psi_c/eps_c, V_q tile, diag_h) are runtime args\n")
        # ``max_resid`` was headed ``max_gmres`` while being filled with
        # ``rr.max()`` — the max relative RESIDUAL, not an iteration count.
        # Anyone reading it as iterations was misled by the header.  The header
        # now says what the column holds, and ``max_it`` is the iteration count
        # itself, newly available because the engine stopped discarding it.
        hdr = (f"{'iq':>3} {'q (kgrid)':>11} {'q_flat':>6} {'max_rel_err':>12} "
               f"{'median':>11} {'max_resid':>11} {'max_it':>7} "
               f"{'build[s]':>9} {'solve[s]':>9}")
        log.info(hdr)
        log.info("-" * len(hdr))
        rel_by_q = []
        # Per-q state the two callbacks share: the disk tile and the probe
        # columns chosen from it, plus the build/solve wall clocks the table
        # prints.  ``_probe_blocks`` runs inside the sweep AFTER the q-shifted
        # payload exists, so ``build[s]`` still covers exactly what it used to.
        st = {"T": None, "cols": None, "t_build": 0.0, "t0": time.perf_counter()}

        def _build_hook(iq, q, dq):
            qx, qy, qz = q
            with timing.section("w_exact.wq_build"):
                W0 = gather_to_host(data["W_q"][:, :, qx, qy, qz])
                Vq = gather_to_host(dq["V_q0"])
                st["T"] = W0 - Vq
                st["cols"], _ = _select_compare_cols(
                    st["T"], nlog, args.n_cols, args.seed)
            st["t_build"] = time.perf_counter() - st["t0"]
            st["t0"] = time.perf_counter()

        def _probe_blocks(iq, q):
            # Unit-column probe block for the selected columns, zero-padded up to
            # a multiple of py — the same block _resolve_wc_columns builds.
            cols = np.asarray(st["cols"], dtype=int)
            from runtime.padding import padded_axis
            n_pad_probe = padded_axis(
                len(cols), mesh_xy, name="BSE exact-W comparison carrier",
                spec=P("y", None), axis=0).carrier
            G = np.zeros((n_pad_probe, n_rmu), dtype=np.float64)
            for i, nu0 in enumerate(cols):
                G[i, int(nu0)] = 1.0
            return [(0, len(cols), G)]

        def _on_result(iq, q, iz, zval, c0, n_real, W_tile, resids, gm_iters):
            qx, qy, qz = q
            q_flat = qx * nky_ * nkz_ + qy * nkz_ + qz
            jax.block_until_ready((W_tile, resids, gm_iters))
            t_solve = time.perf_counter() - st["t0"]
            cols, T = st["cols"], st["T"]
            # COMPARE: host-side rel_err vs the own (W0-V)[q_flat] tile.
            with timing.section("w_exact.wq_compare"):
                wc = gather_to_host(W_tile)
                rr = gather_to_host(resids)[:len(cols)]
                gi = gather_to_host(gm_iters)[:len(cols)]
                rels = np.asarray([
                    float(np.linalg.norm(wc[:nlog, i] - T[:nlog, int(nu0)])
                          / np.linalg.norm(T[:nlog, int(nu0)]))
                    for i, nu0 in enumerate(cols)])
            log.info(f"{iq:3d} {str((qx, qy, qz)):>11} {q_flat:6d} {rels.max():12.3e} "
                     f"{np.median(rels):11.3e} {rr.max():11.3e} {int(gi.max()):7d} "
                     f"{st['t_build']:9.3f} {t_solve:9.3f}")
            rel_by_q.append(rels.max())
            st["t0"] = time.perf_counter()

        with timing.section("w_exact.resolve_q"):
            sweep_q_wedge(
                data, mesh_xy, q_list, [z], include_w=False,
                probe_blocks_for_q=_probe_blocks,
                gmres_tol=args.gmres_tol, gmres_max_iter=args.gmres_max_iter,
                on_result=_on_result, build_hook=_build_hook)
        log.info("-" * len(hdr))
        rel_by_q = np.asarray(rel_by_q)
        log.info(f"\nmax per-q rel_err = {rel_by_q.max():.3e}   median = "
                 f"{np.median(rel_by_q):.3e}  (q=0 baseline ~2.5e-9). Closure at the GW "
                 f"minimax-quadrature floor confirms W_q = v_q(0-H_RPA^q)^-1 v_q + v_q at "
                 f"every symmetry-reduced q.")
        log.info("solve[s] column: first q carries the one-time engine compile; "
                 "later q are warm dispatch (the per-q recompile is gone).")
        timing.report(print_fn=log.info, title="--- Timing ---")
        return

    if args.w_omega_chain:
        # Full-frequency W(omega) model: ONE block-Lanczos chain per q, then
        # evaluate across a frequency grid with no per-omega solve.  Validate
        # against the shifted-solve oracle at q=0 and the smallest nonzero IBZ q.
        if args.chain_freqs_ev:
            freqs = [complex(s) for s in args.chain_freqs_ev.split(",") if s.strip()]
        else:
            freqs = [0.0, 2j, 5j, 10j, 1.5 + 0.1j, 4.0 + 0.2j, 8.0 + 0.3j]
        if args.chain_sweep:
            sweep = [int(s) for s in args.chain_sweep.split(",") if s.strip()]
        else:
            sweep = [4, 8, 12, 16, args.chain_len]

        # Both are mesh-sharded (sh.W / sh.V), so this is gather_to_host and
        # not device_get -- see the note in run_w_omega_chain_compare.
        W0 = gather_to_host(data["W_q"][:, :, 0, 0, 0])
        V0 = gather_to_host(data["V_q0"])
        T0 = W0 - V0
        cols0, _ = _select_compare_cols(T0, nlog, args.n_cols, args.seed)
        with timing.section("w_exact.chain_q0"):
            run_w_omega_chain_compare(
                data, mesh_xy, cols0, freqs_ev=freqs, chain_len=args.chain_len,
                chain_sweep=sweep, ry_to_ev=args.ry_to_ev,
                gmres_max_iter=args.gmres_max_iter, gmres_tol=args.gmres_tol,
                disk_tile=T0, nlog=nlog, label="q=(0,0,0)")

        if args.chain_q is not None:
            q = tuple(int(x) for x in args.chain_q.split(","))
        else:
            q_list = _symmetry_reduced_q_list(args.input)
            nz = q_list[np.any(q_list != 0, axis=1)]
            q = (tuple(int(x) for x in nz[int(np.argmin((nz.astype(np.int64) ** 2).sum(axis=1)))])
                 if len(nz) else None)
        if q is not None and tuple(q) != (0, 0, 0):
            qx, qy, qz = int(q[0]), int(q[1]), int(q[2])
            dq = build_finite_q_data(data, (qx, qy, qz), mesh_xy)
            W0q = gather_to_host(data["W_q"][:, :, qx, qy, qz])
            Vq = gather_to_host(dq["V_q0"])
            Tq = W0q - Vq
            colsq, _ = _select_compare_cols(Tq, nlog, args.n_cols, args.seed)
            with timing.section("w_exact.chain_qfinite"):
                run_w_omega_chain_compare(
                    dq, mesh_xy, colsq, freqs_ev=freqs, chain_len=args.chain_len,
                    chain_sweep=sweep, ry_to_ev=args.ry_to_ev,
                    gmres_max_iter=args.gmres_max_iter, gmres_tol=args.gmres_tol,
                    disk_tile=Tq, nlog=nlog, label=f"q=({qx},{qy},{qz})")
        timing.report(print_fn=log.info, title="--- Timing ---")
        return

    matvec, diag_h, gen, snapshot, sh = _build_rpa_resolvent(mesh_xy, data)

    if args.compare_w0:
        # Head-less target: (W0_qmunu - V_qmunu) q=0 tile from the loaded bodies.
        W0 = gather_to_host(data["W_q"][:, :, 0, 0, 0])
        V0 = gather_to_host(data["V_q0"])
        T = W0 - V0
        if args.cols:
            cols = _parse_cols(args.cols, nlog, None, args.seed)
            col_norm = np.linalg.norm(T[:nlog, :nlog], axis=0)
        else:
            cols, col_norm = _select_compare_cols(T, nlog, args.n_cols, args.seed)
        log.info(f"\nW(0) resolvent cross-check: {len(cols)} columns "
                 f"(largest-|W0-V| + random)\n")

        with timing.section("w_exact.resolve"):
            W_tile, resids, gm_iters = _resolve_wc_columns(
                cols, z, data, matvec, diag_h, gen, snapshot, sh,
                max_iter=args.gmres_max_iter, tol=args.gmres_tol,
                return_iters=True)
        # W_tile is the device (mu_X, nu_Y) tile; column i = probe cols[i].
        wc = gather_to_host(W_tile)                      # (n_rmu, n_pad)
        resids = gather_to_host(resids)                  # (n_pad,)
        gm_iters = gather_to_host(gm_iters)              # (n_pad,)

        hdr = (f"{'nu':>5} {'||(W0-V)_col||':>15} {'rel_err':>11} "
               f"{'max|Delta|':>12} {'gmres_resid':>12} {'gmres_it':>9}")
        log.info(hdr)
        log.info("-" * len(hdr))
        rel_all = []
        for i, nu0 in enumerate(cols):
            tcol = T[:nlog, int(nu0)]
            dcol = wc[:nlog, i] - tcol
            rel = float(np.linalg.norm(dcol) / np.linalg.norm(tcol))
            mx = float(np.max(np.abs(dcol)))
            rel_all.append(rel)
            log.info(f"{int(nu0):5d} {col_norm[int(nu0)]:15.4e} {rel:11.3e} "
                     f"{mx:12.3e} {resids[i]:12.3e} {int(gm_iters[i]):9d}")
        rel_all = np.asarray(rel_all)
        resids = resids[:len(cols)]
        gm_iters = gm_iters[:len(cols)]
        log.info("-" * len(hdr))
        log.info(f"max rel_err = {rel_all.max():.3e}   median = {np.median(rel_all):.3e}   "
                 f"max gmres_resid = {resids.max():.3e}")
        # An iteration count EQUAL to the cap means truncation, not convergence.
        log.info(f"gmres iters: mean = {gm_iters.mean():.1f}, max = {int(gm_iters.max())} "
                 f"(cap {args.gmres_max_iter}"
                 + (" — TRUNCATED at the cap on at least one column"
                 if int(gm_iters.max()) >= args.gmres_max_iter else "") + ")")
        log.info("\nInterpretation: W0_qmunu on disk is the RPA static screened "
                 "Coulomb W(0) from chi0 = chi0(iw) minimax-quadratured to w=0; the "
                 "resolvent uses the EXACT 1/(e_c-e_v) static denominator, so rel_err "
                 "is the GW minimax-integration noise (solver residual is orders "
                 "smaller). Closure at this floor confirms W0 = v(0-H_RPA)^-1 v + v.")
    else:
        cols = _parse_cols(args.cols, nlog, args.n_cols, args.seed)
        log.info(f"\nComputing {len(cols)} W_c(omega) column(s) of N_mu={nlog}")
        with timing.section("w_exact.resolve"):
            W_tile, resids, gm_iters = _resolve_wc_columns(
                cols, z, data, matvec, diag_h, gen, snapshot, sh,
                max_iter=args.gmres_max_iter, tol=args.gmres_tol,
                return_iters=True)
        # Persist columns-first (n_cols, n_rmu), dropping the py zero-pad columns.
        wc = gather_to_host(W_tile)[:, :len(cols)].T     # (n_cols, n_rmu)
        resids = gather_to_host(resids)[:len(cols)]
        gm_iters = gather_to_host(gm_iters)[:len(cols)]
        # Every rank holds the gathered columns; one process writes the file
        # (several truncating writers of one path race).  rank0_transaction
        # hands rank 0's verdict to every rank, so a failed write raises on
        # all of them at once instead of leaving them at a barrier.
        def _write():
            with h5py.File(args.out, "w") as h5:
                h5.attrs["omega_ev"] = float(args.omega_ev)
                h5.attrs["eta_ev"] = float(args.eta_ev)
                h5.attrs["ry_to_ev"] = float(args.ry_to_ev)
                h5.attrs["gmres_max_iter"] = int(args.gmres_max_iter)
                h5.attrs["gmres_tol"] = float(args.gmres_tol)
                h5.attrs["kernel"] = "rpa_screening_nonTDA"
                h5.create_dataset("columns", data=cols.astype(np.int32))
                h5.create_dataset("gmres_resid", data=resids)
                h5.create_dataset("gmres_iters", data=gm_iters.astype(np.int32))
                h5.create_dataset("Wc", data=wc)
        rank0_transaction(args.out, stage="bse_w_exact.out", write=_write)
        log.info(f"Wrote {len(cols)} Wc columns (max gmres_resid={resids.max():.2e}, "
                 f"max gmres_it={int(gm_iters.max())}/{args.gmres_max_iter}) "
                 f"to {args.out}")

    timing.report(print_fn=log.info, title="--- Timing ---")


if __name__ == "__main__":
    raise SystemExit(main())
