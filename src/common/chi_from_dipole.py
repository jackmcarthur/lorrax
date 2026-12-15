from __future__ import annotations

"""
Utilities to compute S_{alpha,beta}(omega) from dipole.h5.

THE S-TENSOR CONVENTION LIVES HERE.  There is exactly one representation
of the density-response S-tensor in this tree, and it is the one
``compute_S_omega`` returns: the **Cartesian q²-coefficient**

    chi_{G'=0}(q -> 0, omega)  =  q_a  S_ab(omega)  q_b ,

with ``q`` in Cartesian 1/bohr and ``S`` a symmetric (3, 3) complex
array per frequency.  Every reader assumes exactly that — ``gw.
head_correction`` passes it straight through as ``S_cart``, and
``vcoul.Bulk3D.q0_average`` contracts it as ``einsum('qi,ij,qj->q', rq,
S, rq)`` against Cartesian mini-BZ draws to form ``W = v/(1 - v·qSq)``.

The second builder in the tree, ``psp.run_sternheimer``'s
``compute_s_tensor_contrib_at_q0``, computes the same physical object by
an independent (Sternheimer) route, but its kernel naturally produces the
**crystal-coordinate Hessian** ``H_ij = d2 chi / dq_i dq_j``, which
differs by a factor 2 and a frame change.  Until 2026-08-09 that raw
Hessian was written to ``sternheimer.h5:s_tensor_q0`` and had no reader,
so the two builders could not be consumed consistently (SMALL_ISSUES.md
row 22).  That driver now converts at the write site —
``S = 0.5 * Binv @ H @ Binv.T`` with ``B = blat*bvec`` — so the dataset
on disk is in THIS convention and the two routes are interchangeable and
directly comparable.  Any further rank-two q-space tensor added to this
family — the mini-BZ exchange-head moment ``M_ab = <v(q) q_a q_b>_cell``
is the next one — is Cartesian, and states its power of q, by the same
rule.

The velocity is the file's ``dipole_cart``, i[H, r] (``file_io.dipole``).

Public API
----------
- compute_S_omega_cv(v_cvk, dE_cv, cell_volume, nk_tot, nspin, nspinor, omegas, eta=0.0)
  (S from the (c, v) block, step occupations)
- s_tensor_crystal_hessian_to_cartesian_q2(H_crys, bvec_cart)
"""


# ============================================================================
# WARNING: this S(ω) is in the DFT basis only — must be re-derived for SC GW
# ============================================================================
#
# The three inputs ``dipole_cart``, ``deltaE``, ``f_nk`` are all evaluated
# from a single *fixed* basis: the DFT eigenstates that wrote ``dipole.h5``.
# Concretely:
#
#   dipole_cart[α, k, m, n] = ⟨ψ^DFT_m,k | v_α | ψ^DFT_n,k⟩      (3, nk, nb, nb)
#   deltaE[k, m, n]         = E^DFT_m,k − E^DFT_n,k               (nk, nb, nb)
#                             (m minus n — the writer's order, ``psp.
#                             get_dipole_mtxels`` ``e_b[:,None] -
#                             e_b[None,:]``, and what makes ``dE_cv``
#                             below positive.  This line said n − m until
#                             2026-08-09; the code was always right and
#                             only the comment was inverted, but anything
#                             built on the comment picks up a sign.)
#   f_nk[k, n]              = occupation at DFT eigenvalue        (nk, nb)
#
# For a one-shot G0W0 / single-cycle QSGW, this is fine — the bra/ket states
# v_α is sandwiched between are the DFT eigenstates the rest of the pipeline
# also uses.  But every quantity here is wrong as soon as the pipeline
# rotates ψ to the QP basis (i.e. SC GW with U ≠ 1):
#
#   1. Basis-change of the velocity matrix
#      With U[k, m, n] = ⟨DFT_m,k | QP_n,k⟩ from eigh(H_qp_dft):
#
#          V_α^QP(k)_{mn} = Σ_{pq} U^*(k)_{pm} V_α^DFT(k)_{pq} U(k)_{qn}
#                         = (U(k)^† V_α^DFT(k) U(k))_{mn}
#
#      einsum: 'kpm,akpq,kqn->akmn' with (np.conj(U), v_dft, U).  This is
#      the OPPOSITE direction of ``sc_iteration._rotate_to_dft_basis``,
#      which does U·O·U^† to bring Σ from QP back to DFT.  The dipole is
#      naturally a DFT-basis operator that we want to express in QP basis,
#      hence the dagger is on the left.
#
#   2. Energy denominators
#      ΔE in the dipole formula appears in the denominator
#      ΔE · (ω² − ΔE²); if ΔE keeps DFT values while V is QP-rotated, the
#      head spectrum mis-aligns with the actual QP transitions by the QP
#      shifts.  After SC convergence, ΔE_QP[k, m, n] = E_QP[k, n] − E_QP[k, m]
#      should be used.
#
#   3. Occupations
#      For an insulator that stays insulating across SC, f_nk does not
#      change (still 1 for n < nelec, 0 otherwise — by sorted band index).
#      For metals or near-gap-closure systems where SC can swap valence
#      and conduction near E_F, f_nk must be rebuilt from E_QP vs. the
#      converged E_F^QP.
#
#   4. Self-energy contribution to the velocity operator (TODO, separate)
#      v = p/m + (i/ℏ)[r, V_KS].  At the GW level the KS potential is
#      replaced by V_H + Σ(ω), so the velocity operator itself acquires a
#      Σ-derivative piece that dipole.h5 does NOT capture.  The full
#      "GW-level dipole" is therefore not just U^† v^DFT U — it has an
#      additional ⟨m|∂Σ/∂k|n⟩-like term that needs a separate evaluation
#      in the QP basis.  Rotating the existing DFT dipoles is the
#      necessary first step but isn't sufficient for full QSGW
#      consistency.
#
# Consequences for the SC head correction in compute_ppm_sigma_pipeline:
#
#   - HeadResolver.at(ω) caches S(ω) computed at iteration 1's basis
#     (which is DFT for the iteration-0 init we use today).  The SC loop
#     reuses these cached samples for all subsequent iterations, so the
#     analytic head_gn is fitted to DFT-basis transitions and never
#     refreshed.  For an insulator with QP shifts ≪ gap this is a small
#     error (~ few percent on each head value, propagating to ~10s of
#     meV per band); for systems near gap closure it is wrong.
#
#   - The proper SC fix is to (a) refresh dipole_cart per-iteration via
#     the rotation above, (b) recompute deltaE from the iter's E_QP, (c)
#     refresh f_nk from E_QP vs. E_F^QP, (d) invalidate HeadResolver's
#     cache and reseed at the requested ω's.  Cleanest factoring is to
#     hold the FULL "GW-level dipole" (point 4 above) on SCInputs and
#     update it in lockstep with the H_qp_dft carry.  Until this is done,
#     SC GW results carry an O(QP-shift / gap) systematic on the head.
#
# This file is intentionally NOT modified to do any of (1)-(4); the
# above is a roadmap for whoever does the full GW-level dipole update
# (it has to also include the Σ-derivative piece, which is a separate
# computation outside this module).
# ============================================================================


import functools

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

import lxkit


def _detect_xy_sharding(arr):
    """Return ``mesh`` if ``arr`` is 2D-sharded as ``P(None, None, 'x', 'y')`` on P>1."""
    if isinstance(arr, jax.core.Tracer):
        return None
    sh = getattr(arr, "sharding", None)
    if not isinstance(sh, NamedSharding):
        return None
    mesh = sh.mesh
    if mesh.size <= 1:
        return None
    spec = sh.spec
    if len(spec) == 4 and spec[0] is None and spec[1] is None and spec[2] == "x" and spec[3] == "y":
        return mesh
    return None


def _is_sharded_on(arr, mesh, expected_spec) -> bool:
    sh = getattr(arr, "sharding", None)
    return isinstance(sh, NamedSharding) and sh.mesh == mesh and tuple(sh.spec) == tuple(expected_spec)


def _ensure_replicated(arr, mesh, dtype=None):
    """Place a small (<= 2D) array onto ``NamedSharding(mesh, P())``."""
    from common.collectives import replicate_to_mesh
    if isinstance(arr, jax.Array):
        sh = getattr(arr, "sharding", None)
        if isinstance(sh, NamedSharding) and sh.mesh == mesh and sh.is_fully_replicated:
            return arr.astype(dtype) if (dtype is not None and arr.dtype != dtype) else arr
    host = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
    return replicate_to_mesh(host, mesh)


def _S_from_cv(v_cvk, dE_cv, fv_minus_fc, omegas, pref_c, eta_c, *,
               omegas_is_scalar: bool, mask=None):
    """S(ω) from the (c, v) block."""
    v_use = v_cvk if mask is None else jnp.where(mask[None, :, :, :], v_cvk, 0.0 + 0.0j)

    def S_one(omega_val):
        w_c = omega_val + eta_c
        live = jnp.isfinite(dE_cv) if mask is None else (mask & jnp.isfinite(dE_cv))
        de = jnp.where(live, dE_cv, 1.0)
        denom = de * (w_c * w_c - de * de)
        W = jnp.where(live & (jnp.abs(denom) > 1e-16), fv_minus_fc / denom, 0.0 + 0.0j)
        W = pref_c * W
        return jnp.einsum('ancv,ncv,bncv->ab', jnp.conj(v_use), W, v_use, optimize=True)

    if omegas_is_scalar:
        return S_one(omegas)[None, :, :]
    return jax.vmap(S_one, in_axes=0, out_axes=0)(omegas)


@functools.lru_cache(maxsize=16)
def _compute_S_omega_cv_sharded_kernel(
    mesh, omegas_is_scalar: bool, de_mode: str, nc_valid: int, nv_valid: int,
):
    """2D-sharded ``compute_S_omega_cv`` kernel with deterministic ``ordered_psum``."""
    if de_mode == "sharded_3d":
        def _body(v_loc, dE_loc, omegas, pref_c, eta_c):
            S_local = _S_from_cv(
                v_loc, dE_loc, jnp.ones_like(dE_loc), omegas, pref_c, eta_c,
                omegas_is_scalar=omegas_is_scalar,
            )
            return lxkit.ordered_psum(S_local, ("x", "y"))

        return jax.jit(shard_map(
            _body,
            mesh=mesh,
            in_specs=(P(None, None, "x", "y"), P(None, "x", "y"), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        ))

    if de_mode == "pair_1d_sharded":
        def _body(v_loc, ec_loc, ev_loc, omegas, pref_c, eta_c):
            dE_loc = ec_loc[:, :, None] - ev_loc[:, None, :]
            S_local = _S_from_cv(
                v_loc, dE_loc, jnp.ones_like(dE_loc), omegas, pref_c, eta_c,
                omegas_is_scalar=omegas_is_scalar,
            )
            return lxkit.ordered_psum(S_local, ("x", "y"))

        return jax.jit(shard_map(
            _body,
            mesh=mesh,
            in_specs=(P(None, None, "x", "y"), P(None, "x"), P(None, "y"), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        ))

    if de_mode == "pair_replicated":
        def _body(v_loc, ec_full, ev_full, omegas, pref_c, eta_c):
            tr = int(v_loc.shape[2])
            tc = int(v_loc.shape[3])
            r_idx = jax.lax.axis_index("x") * tr + jnp.arange(tr, dtype=jnp.int32)
            c_idx = jax.lax.axis_index("y") * tc + jnp.arange(tc, dtype=jnp.int32)
            valid = (r_idx < nc_valid)[None, :, None] & (c_idx < nv_valid)[None, None, :]
            r_safe = jnp.minimum(r_idx, max(nc_valid - 1, 0))
            c_safe = jnp.minimum(c_idx, max(nv_valid - 1, 0))
            dE_loc = jnp.where(valid, ec_full[:, r_safe, None] - ev_full[:, None, c_safe], jnp.inf)
            S_local = _S_from_cv(
                v_loc, dE_loc, jnp.ones_like(dE_loc), omegas, pref_c, eta_c,
                omegas_is_scalar=omegas_is_scalar, mask=valid,
            )
            return lxkit.ordered_psum(S_local, ("x", "y"))

        return jax.jit(shard_map(
            _body,
            mesh=mesh,
            in_specs=(P(None, None, "x", "y"), P(), P(), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        ))

    # Fallback: replicated 3D dE_cv with sharded v_cvk
    def _body(v_loc, dE_full, omegas, pref_c, eta_c):
        tr = int(v_loc.shape[2])
        tc = int(v_loc.shape[3])
        r_idx = jax.lax.axis_index("x") * tr + jnp.arange(tr, dtype=jnp.int32)
        c_idx = jax.lax.axis_index("y") * tc + jnp.arange(tc, dtype=jnp.int32)
        valid = (r_idx < nc_valid)[None, :, None] & (c_idx < nv_valid)[None, None, :]
        r_safe = jnp.minimum(r_idx, max(nc_valid - 1, 0))
        c_safe = jnp.minimum(c_idx, max(nv_valid - 1, 0))
        dE_loc = jnp.where(valid, dE_full[:, r_safe[:, None], c_safe[None, :]], jnp.inf)
        S_local = _S_from_cv(
            v_loc, dE_loc, jnp.ones_like(dE_loc), omegas, pref_c, eta_c,
            omegas_is_scalar=omegas_is_scalar, mask=valid,
        )
        return lxkit.ordered_psum(S_local, ("x", "y"))

    return jax.jit(shard_map(
        _body,
        mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(), P(), P(), P()),
        out_specs=P(),
        check_vma=False,
    ))


def s_tensor_crystal_hessian_to_cartesian_q2(H_crys, bvec_cart):
    """Crystal-coordinate Hessian → the canonical Cartesian q²-coefficient.

    The ONE place the two S-tensor representations are reconciled, so the
    factor of two and the frame change are decidable by reading a single
    function (SMALL_ISSUES.md row 22; docs/theory/s-tensor-convention.md).

    ``H_crys`` is ``H_ij = ∂²χ_{00}/∂q_i∂q_j`` with ``q`` in CRYSTAL
    coordinates, i.e. ``χ = ½ q_i H_ij q_j`` — what
    ``psp.run_sternheimer.compute_s_tensor_contrib_at_q0`` produces.
    ``bvec_cart`` is the (3, 3) Cartesian reciprocal lattice with the
    reciprocal vectors as ROWS (``blat * wfn.bvec``, 1/bohr), the same row
    convention as ``vcoul.minibz_frac_to_cart``.

    Returns ``S_ab`` with ``χ_{00}(q→0) = q_a S_ab q_b``, ``q`` Cartesian:
    the representation :func:`compute_S_omega` returns and every reader
    consumes.  Since ``q_crys = q_cart · B⁻¹``,

        S = ½ · B⁻¹ · H · B⁻ᵀ .

    Shape and dtype are preserved (complex in, complex out).
    """
    Binv = np.linalg.inv(np.asarray(bvec_cart, dtype=np.float64))
    H = np.asarray(H_crys)
    return 0.5 * (Binv @ H @ Binv.T)


def compute_S_omega_cv(
    v_cvk: jnp.ndarray,
    dE_cv: jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray],
    cell_volume: float,
    nk_tot: int,
    nspin: int,
    nspinor: int,
    omegas: jnp.ndarray,
    eta: float = 0.0,
) -> jnp.ndarray:
    """:func:`compute_S_omega` from the (c, v) block with step occupations
    (f_v − f_c = 1), the static head's case; the block comes from
    ``file_io.restart_bundle.read_dipole_cv_block``.

    ``dE_cv`` may be a 3D ``(nk, nc, nv)`` array (replicated or 2D-sharded at
    ``P(None, 'x', 'y')``) OR a 2-tuple ``(e_c, e_v)`` of 2D band energies
    ``(nk, nc)`` and ``(nk, nv)`` from which ``E_c − E_v`` is formed on the fly
    without materializing ``(nk, nc, nv)``.
    """
    pref = 4.0 / (float(cell_volume) * float(nk_tot) * float(max(nspin, 1)) * float(max(nspinor, 1)))
    omegas_arr = jnp.asarray(omegas, dtype=jnp.complex128)
    omegas_is_scalar = omegas_arr.ndim == 0

    mesh = _detect_xy_sharding(v_cvk)
    if mesh is not None:
        w_arg = _ensure_replicated(omegas_arr, mesh, dtype=jnp.complex128)
        pref_arg = _ensure_replicated(pref, mesh, dtype=jnp.complex128)
        eta_arg = _ensure_replicated(1j * float(eta), mesh, dtype=jnp.complex128)
        if isinstance(dE_cv, tuple):
            ec, ev = dE_cv
            if _is_sharded_on(ec, mesh, (None, "x")) and _is_sharded_on(ev, mesh, (None, "y")):
                return _compute_S_omega_cv_sharded_kernel(
                    mesh, omegas_is_scalar, "pair_1d_sharded", int(ec.shape[1]), int(ev.shape[1]),
                )(v_cvk, ec, ev, w_arg, pref_arg, eta_arg)
            ec_rep = _ensure_replicated(ec, mesh, dtype=jnp.float64)
            ev_rep = _ensure_replicated(ev, mesh, dtype=jnp.float64)
            return _compute_S_omega_cv_sharded_kernel(
                mesh, omegas_is_scalar, "pair_replicated", int(ec_rep.shape[1]), int(ev_rep.shape[1]),
            )(v_cvk, ec_rep, ev_rep, w_arg, pref_arg, eta_arg)
        if _is_sharded_on(dE_cv, mesh, (None, "x", "y")):
            return _compute_S_omega_cv_sharded_kernel(
                mesh, omegas_is_scalar, "sharded_3d", int(dE_cv.shape[1]), int(dE_cv.shape[2]),
            )(v_cvk, dE_cv, w_arg, pref_arg, eta_arg)
        dE_rep = _ensure_replicated(dE_cv, mesh, dtype=jnp.float64)
        return _compute_S_omega_cv_sharded_kernel(
            mesh, omegas_is_scalar, "replicated_3d", int(dE_rep.shape[1]), int(dE_rep.shape[2]),
        )(v_cvk, dE_rep, w_arg, pref_arg, eta_arg)

    pref_c = jnp.asarray(pref, dtype=jnp.complex128)
    eta_c = jnp.asarray(1j * float(eta), dtype=jnp.complex128)
    if isinstance(dE_cv, tuple):
        ec, ev = dE_cv
        return _compute_S_omega_cv_pair_jit(
            v_cvk, ec, ev, omegas_arr, pref_c, eta_c,
            omegas_is_scalar=omegas_is_scalar)
    return _compute_S_omega_cv_jit(
        v_cvk, dE_cv, omegas_arr, pref_c, eta_c,
        omegas_is_scalar=omegas_is_scalar)


@functools.partial(jax.jit, static_argnames=('omegas_is_scalar',))
def _compute_S_omega_cv_jit(v_cvk, dE_cv, omegas, pref_c, eta_c, *,
                            omegas_is_scalar: bool):
    return _S_from_cv(v_cvk, dE_cv, jnp.ones_like(dE_cv), omegas, pref_c,
                      eta_c, omegas_is_scalar=omegas_is_scalar)


@functools.partial(jax.jit, static_argnames=('omegas_is_scalar',))
def _compute_S_omega_cv_pair_jit(v_cvk, ec, ev, omegas, pref_c, eta_c, *,
                                 omegas_is_scalar: bool):
    dE_cv = ec[:, :, None] - ev[:, None, :]
    return _S_from_cv(v_cvk, dE_cv, jnp.ones_like(dE_cv), omegas, pref_c,
                      eta_c, omegas_is_scalar=omegas_is_scalar)


__all__ = [
    "compute_S_omega_cv",
    "s_tensor_crystal_hessian_to_cartesian_q2",
]

