"""gw/high_band_head.py — the q→0 head and wings of every band above the chi window.

The direct head ``S_direct`` and the centroid wings ``Y, Z`` of
:func:`gw.qsgw_head.build_dft_head_response` are Adler–Wiser sums over the chi
window ``R = [0, b4_chi)`` only.  With ``screening_high_band != off`` that
window holds the occupied and a few protected bands, and this module supplies
the missing pairs (v occupied, c ∉ R) without the empty bands, from a k·p
Sternheimer tangent on the excluded space
``Q_k = 1 − Σ_{n∈R} |u_nk⟩⟨u_nk|`` (THEORY_ADDENDUM §3; rectangular GN-PPM
handoff §12).  The caller adds the result to ``S_direct`` and ``Y/Z`` BEFORE
``sc_iteration.finalize_screening_head`` folds them through this run's
``W_body(Γ)``, so the low and high parts are screened once, together.

Equations (Ry, bohr; crystal directions i, j; Cartesian a, b)
-------------------------------------------------------------
(H1) k·p source on the excluded space::

        g_{vk,i} = Q_k (∂H_k/∂k_i) |u_vk⟩,    ∂H/∂k = ∂T/∂k + ∂V_NL/∂k

     the ``jax.jvp`` of the k-built operator of
     ``psp.run_sternheimer.compute_kp_tangent_at_kvec`` (T = |k+G|² on the
     ``bdot`` metric, V_NL = Z(k) E Z(k)†); V_scf carries no k.  The Cartesian
     component ``B^{-1} g`` is the ``dipole.h5`` velocity ``i[H, r]``.
(H2) static tangent ``d_{vk,i} = Δ_vk^{-1} g_{vk,i}``, ``Δ_vk = Q_k (H_k − ε_vk) Q_k``
     (``d = −Q|∂_i u_v⟩``, the high part of the k·p tangent).
(H3) head, per k::

        M_ij(z) = −½ Σ_v ⟨d_i| (Δ_v − z)^{-1} + (Δ_v + z)^{-1} |d_j⟩
                = Σ_v Σ_{c∉R} conj(v^i_cv) v^j_cv / (Δ_cv (z² − Δ_cv²))

     the ``S_direct`` pair weight (docs/theory/s-tensor-convention.md)
     restricted to c ∉ R.  At z = iu this is the handoff's
     ``−Σ_v ⟨d_a| Δ (Δ² + u²)^{-1} |d_b⟩`` up to the normalisation of (H4).
(H4) Cartesian q²-coefficient::

        S^H(z) = ½ B^{-1} H B^{-T},   H = (2 s_f / (Ω N_k)) Σ_k (M + M^T),
        s_f = 2 / (n_spin n_spinor)

     ``psp.run_sternheimer``'s prefactor and its crystal→Cartesian conversion
     (``common.chi_from_dipole.s_tensor_crystal_hessian_to_cartesian_q2``,
     ``B = blat·bvec``).  Under time reversal ``Σ_k M^T = Σ_k conj(M)``, so
     (H4) equals the unsymmetrised ``S_direct`` sum.
(H5) wings: the (v, c∉R) pairs of ``qsgw_head._head_wing_interband_weight``
     (both orderings, odd-in-z term kept)::

        Y^H_a(μ) = c_w Σ_k Σ_v Σ_s [ conj(t1_a)·u_v + conj(u_v)·t2_a ](r_μ, s)
        Z^H_a(μ) = c_w Σ_k Σ_v Σ_s [ s1_a·conj(u_v) + u_v·conj(s2_a) ](r_μ, s)
        t1 = ½(Δ − z̄)^{-1} d,  t2 = −½(Δ + z)^{-1} d,
        s1 = ½(Δ − z)^{-1} d,  s2 = −½(Δ + z̄)^{-1} d,
        c_w = 4 / (N_k n_spin n_spinor)

     with every field sampled at the packed centroids by the ortho inverse
     transform the centroid faces use (``common.wfn_transforms.gflat_to_rmu``,
     ``norm='ortho'``, ``meta.mu_basis.packed_indices``; pad slots zero).  The
     Bloch phase cancels in every product of two fields at one k.

All shifts needed at a node z are ``σ ∈ {−z, +z, −z̄, +z̄}`` in
``(Δ + σ)^{-1}``: one multi-shift Krylov space per k (agent K's
``solvers.high_band_resolvent.multishift_cg``) after one preconditioned static
solve for d.  A test-only dense backend substitutes an exact eigendecomposition
(``tests/unit/test_unit_high_band_head.py``).

Scope (PoC, THEORY_ADDENDUM §0): one device per process, every array of the
process's k rows resident; time-reversal insulators; ``b_id_0 = 0``; nspinor
1 or 2 (no bispinor); the GW mesh's own sum set (no ``head_dense_file``).
"""
from __future__ import annotations

import functools
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

from common.log import get_logger

log = get_logger(__name__)

_REFUSE = "high-band head complement (Sternheimer GN-PPM PoC): "


# ═══════════════════════════════════════════════════════════════════════
#  (H1) k·p source
# ═══════════════════════════════════════════════════════════════════════

def kp_source(kvec, G_int, mask, U, *, bdot, vnl_setup, vnl_E):
    """``(∂H/∂k_i)|u⟩`` for the three crystal directions — eq. (H1) before Q.

    Extracted from ``psp.run_sternheimer.compute_kp_tangent_at_kvec`` (the
    ``jax.jvp`` of ``build_sternheimer_op_at_kvec_traced``): the kinetic
    diagonal and the nonlocal projectors are rebuilt at a traced k on the
    fixed sphere ``G_int``; the local potential carries no k and its
    identically-zero tangent is not formed.

    Parameters
    ----------
    kvec : (3,) float — crystal k of the operator (its sphere's centre).
    G_int : (nG,) x 3 int32 — signed Miller indices in the H order
        (``HamiltonianK.{Gx,Gy,Gz}`` stacked on the last axis); pads (0,0,0).
    mask : (nG,) bool — physical G.
    U : (nv, ns, nG) complex128 — states in the H order, pads zero.
    bdot : (3, 3) float — reciprocal metric (bohr^-2).
    vnl_setup : ``psp.vnl_ops.VNLSetup`` of the run's pseudopotentials.
    vnl_E : the nonlocal coupling of the run's ``HamiltonianK``.

    Returns
    -------
    (3, nv, ns, nG) complex128 — ``∂_{k_i} H |u_v⟩`` (Ry·bohr in crystal
    units), zero on pad G.
    """
    from psp.vnl_ops import apply_vnl, build_vnl_kdata_traced

    G_int = jnp.asarray(G_int, dtype=jnp.int32)
    G = G_int.astype(jnp.float64)
    m = jnp.asarray(mask)
    U = jnp.asarray(U, dtype=jnp.complex128)
    bdot = jnp.asarray(bdot, dtype=jnp.float64)

    def h_of_k(k):
        kG = G + k[None, :]
        T = jnp.einsum("gi,ij,gj->g", kG, bdot, kG)
        Z = build_vnl_kdata_traced(k, G_int, vnl_setup).Z
        Z = jnp.where(m[None, :], Z, jnp.zeros((), Z.dtype))
        return (T[None, None, :] * U + apply_vnl(U, Z, vnl_E)) * m[None, None, :]

    k0 = jnp.asarray(kvec, dtype=jnp.float64)
    return jax.vmap(lambda dk: jax.jvp(h_of_k, (k0,), (dk,))[1])(
        jnp.eye(3, dtype=jnp.float64))


def project_high(X, psi_R):
    """``Q X = X − Ψ_R (Ψ_R^† X)`` on the trailing ``(ns, nG)`` axes.

    ``X`` is ``(*cols, ns, nG)``; ``psi_R`` is ``(n_R, ns, nG)`` orthonormal.
    """
    c = jnp.einsum("nsg,...sg->...n", jnp.conj(psi_R), X)
    return X - jnp.einsum("...n,nsg->...sg", c, psi_R)


# ═══════════════════════════════════════════════════════════════════════
#  Shifts and per-k contractions (H3), (H5)
# ═══════════════════════════════════════════════════════════════════════

def resolvent_shifts(nodes):
    """The distinct σ of ``(Δ + σ)^{-1}`` the nodes need, and each node's lookup.

    Parameters
    ----------
    nodes : (n_nodes,) complex — evaluation frequencies z (Ry), already
        including any ``+iη``.

    Returns
    -------
    shifts : tuple of complex — distinct σ (static, hashable).
    index : (n_nodes, 4) int — positions of ``(−z, +z, −z̄, +z̄)`` in ``shifts``.
    """
    z = np.asarray(nodes, dtype=np.complex128).reshape(-1)
    shifts: list[complex] = []

    def slot(s):
        for j, t in enumerate(shifts):
            if abs(t - s) <= 1e-14 * max(1.0, abs(s)):
                return j
        shifts.append(complex(s))
        return len(shifts) - 1

    index = np.array([[slot(-zz), slot(zz), slot(-np.conj(zz)), slot(np.conj(zz))]
                      for zz in z], dtype=np.int32).reshape(-1, 4)
    return tuple(shifts), index


def head_tensor_k(d, xs, index):
    """Eq. (H3) at one k: ``M_ij(z) = −½ Σ_v ⟨d_i|(Δ−z)^{-1} + (Δ+z)^{-1}|d_j⟩``.

    Parameters
    ----------
    d : (3, nv, ns, nG) — static tangent (H2), crystal directions.
    xs : (n_shift, 3, nv, ns, nG) — ``(Δ + σ)^{-1} d`` for every shift.
    index : (n_nodes, 4) int — from :func:`resolvent_shifts`.

    Returns
    -------
    (n_nodes, 3, 3) complex — crystal ``M(z)`` (no prefactor).
    """
    ov = jnp.einsum("ivsg,njvsg->nij", jnp.conj(d), xs)       # (n_shift, 3, 3)
    idx = jnp.asarray(index)
    return -0.5 * (ov[idx[:, 0]] + ov[idx[:, 1]])


def centroid_phase(G_int, mask, centroid_idx, active, fft_grid):
    """Ortho inverse-transform rows at the centroids: ``E[μ, G] = e^{2πi G·r_μ/N}/√N_r``.

    Parameters
    ----------
    G_int : (nG, 3) int — signed Miller indices of the H order.
    mask : (nG,) bool.
    centroid_idx : (n_mu, 3) int — FFT-grid coordinates in the packed order
        (``meta.mu_basis.packed_indices``).
    active : (n_mu,) bool — live slots (``mu_basis.active_mask``); pads give 0.
    fft_grid : (3,) int.

    Returns
    -------
    (n_mu, nG) complex128 — ``u(r_μ) = Σ_G E[μ,G] u_G``, the same samples as
    ``gflat_to_rmu(norm='ortho')`` without the Bloch phase.  An
    ``N_μ × N_G`` intermediate (THEORY_ADDENDUM §0(c)).
    """
    grid = jnp.asarray(fft_grid, dtype=jnp.float64)
    r = jnp.asarray(centroid_idx, dtype=jnp.float64) / grid[None, :]
    phase = 2.0 * jnp.pi * (r @ jnp.asarray(G_int, dtype=jnp.float64).T)
    E = jnp.exp(1j * phase) / jnp.sqrt(jnp.prod(grid))
    return E * (jnp.asarray(mask)[None, :] & jnp.asarray(active)[:, None])


def wing_tensors_k(E, u_occ, xs, index):
    """Eq. (H5) at one k, before ``c_w`` and the Cartesian rotation.

    Parameters
    ----------
    E : (n_mu, nG) — :func:`centroid_phase`.
    u_occ : (nv, ns, nG) — occupied states.
    xs : (n_shift, 3, nv, ns, nG) — ``(Δ + σ)^{-1} d``.
    index : (n_nodes, 4) int.

    Returns
    -------
    Y : (n_nodes, 3, n_mu) complex — crystal directions.
    Z : (n_nodes, n_mu, 3) complex.
    """
    ur = jnp.einsum("mg,vsg->vsm", E, u_occ)                    # (nv, ns, n_mu)
    xr = jnp.einsum("mg,njvsg->njvsm", E, xs)                   # (n_shift, 3, nv, ns, n_mu)
    a = jnp.einsum("njvsm,vsm->njm", jnp.conj(xr), ur)          # Σ conj(x)·u
    b = jnp.einsum("vsm,njvsm->njm", jnp.conj(ur), xr)          # Σ conj(u)·x
    idx = jnp.asarray(index)
    # (H5): t1 = ½ x[−z̄], t2 = −½ x[+z];  s1 = ½ x[−z], s2 = −½ x[+z̄]
    Y = 0.5 * a[idx[:, 2]] - 0.5 * b[idx[:, 1]]
    Z = 0.5 * b[idx[:, 0]] - 0.5 * a[idx[:, 3]]
    return Y, jnp.swapaxes(Z, 1, 2)


# ═══════════════════════════════════════════════════════════════════════
#  Krylov backend (agent K's primitives)
# ═══════════════════════════════════════════════════════════════════════

@functools.partial(jax.jit, static_argnames=("shifts", "sphere_tx", "tol", "maxiter"))
def _krylov_resolvent_jit(X, eps_cols, kbar2_cols, T, V_scf, Gx, Gy, Gz, Z, vnl_E,
                          mask, psi_R, *, shifts, sphere_tx, tol, maxiter):
    from psp.dft_operators import apply_H_k_from_G
    from solvers.high_band_resolvent import multishift_cg, projected_pcg
    from solvers.sternheimer_precond import tpa_preconditioner_diag

    shape = X.shape
    Xf = X.reshape(-1, *shape[-2:])
    ef = eps_cols.reshape(-1)

    def apply_delta(x):
        # Δ on range(Q), identity on range(P_R): Hermitian positive definite.
        qx = project_high(x, psi_R)
        hx = apply_H_k_from_G(qx, T, V_scf, Gx, Gy, Gz, Z, vnl_E, mask,
                              sphere_tx=sphere_tx) - ef[:, None, None] * qx
        return project_high(hx, psi_R) + (x - qx)

    b = project_high(Xf, psi_R)
    if shifts == (0j,):
        tpa = tpa_preconditioner_diag(T, kbar2_cols.reshape(-1))       # (ncol, 1, nG)

        def precond(r):
            qr = project_high(r, psi_R)
            return project_high(tpa * qr, psi_R) + (r - qr)

        x, info = projected_pcg(apply_delta, b, precond, tol=tol, maxiter=maxiter)
        xs = x[None]
        conv = info["relative_residual"][None]
    else:
        xs, info = multishift_cg(apply_delta, b, shifts, tol=tol, maxiter=maxiter)
        conv = info["relative_residual"]
    xs = project_high(xs, psi_R)
    return xs.reshape((len(shifts),) + shape), jnp.max(conv), jnp.max(info["iterations"])


def krylov_resolvent(ctx, *, tol, maxiter):
    """``solve(ik, X, eps_cols, shifts) -> (Δ + σ)^{-1} Q X`` on the excluded space.

    ``shifts == (0,)`` is the static tangent (H2) by TPA-preconditioned CG
    (``projected_pcg``); any other set is one unpreconditioned multi-shift CG
    (``multishift_cg``: every σ from one Krylov space of Δ).  A column whose
    TRUE relative residual exceeds ``tol`` at ``maxiter`` refuses.
    """
    arr = ctx["arr"]

    def solve(ik, X, eps_cols, shifts, *, kbar2_cols=None):
        if kbar2_cols is None:
            kbar2_cols = jnp.ones(eps_cols.shape, jnp.float64)
        xs, rel, its = _krylov_resolvent_jit(
            X, eps_cols, kbar2_cols, arr["T"][ik], arr["V_scf"], arr["Gx"][ik],
            arr["Gy"][ik], arr["Gz"][ik], arr["Z"][ik], arr["vnl_E"],
            arr["mask"][ik], arr["psi_L"][ik], shifts=tuple(complex(s) for s in shifts),
            sphere_tx=ctx["sphere_tx"], tol=float(tol), maxiter=int(maxiter))
        rel = float(rel)
        if not rel <= 10.0 * tol:
            raise ValueError(
                _REFUSE + f"GATE high_band_head_unconverged: k row {ik}, shifts "
                f"{tuple(shifts)}: relative residual {rel:.2e} after {int(its)} "
                f"iterations; want <= {tol:.1e}; fix: raise high_band_inner_max_iter")
        solve.iterations.append(int(its))
        return xs

    solve.iterations = []
    return solve


# ═══════════════════════════════════════════════════════════════════════
#  Driver over k
# ═══════════════════════════════════════════════════════════════════════

def high_band_head_complement(ctx, nodes, *, vnl_setup, crystal, nspin, nspinor,
                              solver, k_rows=None, centroids=None):
    """Sum (H3)/(H5) over this process's k rows; returns host partial sums.

    Parameters
    ----------
    ctx : dict — resident per-k operands in agent K's context layout:
        ``ctx["arr"]`` with ``T, Gx, Gy, Gz, Z, mask`` stacked ``(nk, ngkmax)``,
        ``V_scf``, ``vnl_E``, ``psi_L (nk, n_R, ns, ngkmax)`` (retained states in
        each H's G order, orthonormal, pads zero) and ``e_L (nk, n_R)`` (Ry);
        ``ctx["kvecs"] (nk, 3)``, ``ctx["n_occ"]``, ``ctx["grid"]``.
    nodes : (n_nodes,) complex — z, including ``+iη``.
    vnl_setup, crystal : the run's ``VNLSetup`` and an object with ``bdot``,
        ``bvec``, ``blat``, ``cell_volume``.
    nspin, nspinor : the response normalisation's spin counts (source WFN).
    solver : ``solve(ik, X, eps_cols, shifts) -> (n_shift, *X.shape)`` —
        :func:`krylov_resolvent` or a test backend.
    k_rows : iterable of int — the rows of ``ctx`` this call sums (default all).
    centroids : None, or ``(centroid_idx (n_mu, 3), active (n_mu,))`` to also
        return the wings.

    Returns
    -------
    dict with host arrays (partial sums over ``k_rows``, prefactors applied):
    ``S`` (n_nodes, 3, 3) Cartesian (H4); ``Y`` (n_nodes, 3, n_mu) and ``Z``
    (n_nodes, n_mu, 3) Cartesian (H5) or None; ``nk_total`` (the N_k used).
    """
    from common.chi_from_dipole import s_tensor_crystal_hessian_to_cartesian_q2
    from solvers.sternheimer_precond import compute_per_band_kinetic

    arr = ctx["arr"]
    nk = int(arr["psi_L"].shape[0])
    n_occ = int(ctx["n_occ"])
    nodes = np.asarray(nodes, dtype=np.complex128).reshape(-1)
    shifts, index = resolvent_shifts(nodes)
    rows = range(nk) if k_rows is None else [int(k) for k in k_rows]
    B = float(crystal.blat) * np.asarray(crystal.bvec, dtype=np.float64)
    Binv = np.linalg.inv(B)
    bdot = np.asarray(crystal.bdot, dtype=np.float64)
    M_sum = np.zeros((nodes.size, 3, 3), np.complex128)
    Y_sum = Z_sum = None
    if centroids is not None:
        c_idx, c_act = centroids
        n_mu = int(np.shape(c_idx)[0])
        Y_sum = np.zeros((nodes.size, 3, n_mu), np.complex128)
        Z_sum = np.zeros((nodes.size, n_mu, 3), np.complex128)
    for ik in rows:
        G_int = jnp.stack([arr["Gx"][ik], arr["Gy"][ik], arr["Gz"][ik]], axis=-1)
        psi_R = arr["psi_L"][ik]
        u_occ = psi_R[:n_occ]
        eps = arr["e_L"][ik, :n_occ]
        dH_u = kp_source(ctx["kvecs"][ik], G_int, arr["mask"][ik], u_occ, bdot=bdot,
                         vnl_setup=vnl_setup, vnl_E=arr["vnl_E"])        # (H1) before Q
        g = project_high(dH_u, psi_R)
        eps_cols = jnp.broadcast_to(eps[None, :], (3, n_occ))
        kbar2 = compute_per_band_kinetic(u_occ, jnp.where(arr["mask"][ik], arr["T"][ik], 0.0))
        d = solver(ik, g, eps_cols, (0j,),
                   kbar2_cols=jnp.broadcast_to(kbar2[None, :], (3, n_occ)))[0]   # (H2)
        xs = solver(ik, d, eps_cols, shifts)
        M_sum += np.asarray(head_tensor_k(d, xs, index))
        if centroids is not None:
            E = centroid_phase(G_int, arr["mask"][ik], c_idx, c_act, ctx["grid"])
            Yk, Zk = wing_tensors_k(E, u_occ, xs, index)
            Y_sum += np.asarray(Yk)
            Z_sum += np.asarray(Zk)
    nk_total = int(ctx.get("nk_total", nk))
    s_f = 2.0 / float(max(int(nspin), 1) * max(int(nspinor), 1))
    pref_st = 2.0 * s_f / (float(crystal.cell_volume) * nk_total)
    H_crys = pref_st * (M_sum + np.swapaxes(M_sum, -1, -2))
    S = np.stack([s_tensor_crystal_hessian_to_cartesian_q2(h, B) for h in H_crys])
    out = dict(S=S, Y=None, Z=None, nk_total=nk_total, shifts=shifts)
    if centroids is not None:
        c_w = 4.0 / (nk_total * max(int(nspin), 1) * max(int(nspinor), 1))
        out["Y"] = c_w * np.einsum("ai,nim->nam", Binv, Y_sum)
        out["Z"] = c_w * np.einsum("ai,nmi->nma", Binv, Z_sum)
    return out


# ═══════════════════════════════════════════════════════════════════════
#  Resident context from the GW run's WFN (until agent K's builder lands)
# ═══════════════════════════════════════════════════════════════════════

def build_head_context(wfn, *, pseudo_dir, n_retained, k_rows, truncation_2d=False,
                       n_occ=None):
    """Per-k Hamiltonians and retained eigenpairs, in agent K's context layout.

    The LORRAX DFT H is rebuilt as ``psp.run_sternheimer`` does: the density
    from the WFN's occupied bands (``build_rho_val_from_wfn``), the potentials
    from the UPFs in ``pseudo_dir`` (``build_dft_potentials``), one
    ``setup_H_k_from_kvec`` per full-BZ k at one ``ngkmax``, and the retained
    states ``[0, n_retained)`` re-gathered onto each H's sphere order.  Only
    the rows ``k_rows`` are built.  ``n_occ`` (default ``wfn.nelec``) is the
    occupied count of the density and of the head's valence sum.

    Returns
    -------
    ctx : dict (see :func:`high_band_head_complement`), with
        ``ctx["diagnostics"]``: ``eigen_residual_max`` (max over k, n of
        ``‖H u_n − ε_n u_n‖``, Ry), ``orthonormality_max``.
    vnl_setup : the run's ``VNLSetup``.
    """
    from common import Meta
    from common.wfn_transforms import CompactSphereTransform, load_kpoint_fftbox
    from psp.dft_operators import (apply_H_k_from_G, compute_ngkmax,
                                   setup_H_k_from_kvec)
    from psp.pseudos import load_pseudopotentials
    from psp.scf_potential import build_dft_potentials, build_rho_val_from_wfn

    sym = wfn.symmetry()
    n_occ = int(wfn.nelec) if n_occ is None else int(n_occ)
    n_R = int(n_retained)
    meta_h = Meta.from_system(wfn, sym, nval=n_occ, ncond=n_R - n_occ, nband=n_R,
                              n_rmu=0, bispinor=False)
    pseudos = load_pseudopotentials(pseudo_dir)
    if not pseudos:
        raise FileNotFoundError(
            _REFUSE + f"GATE high_band_head_pseudos: no UPF in {pseudo_dir!r}; "
            "want the deck's pseudopotentials beside the deck (the DFT H "
            "derivative needs V_NL)")
    rho = build_rho_val_from_wfn(wfn, sym, meta_h, n_occ, verbose=False)
    V_scf, V_loc, vnl_setup = build_dft_potentials(
        wfn, pseudos, rho, truncation_2d=bool(truncation_2d), verbose=False)
    kvecs_all = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    ngkmax = int(compute_ngkmax(kvecs_all, np.asarray(wfn.bdot),
                                float(wfn.ecutwfc), tuple(wfn.fft_grid)))
    nx, ny, nz = (int(v) for v in wfn.fft_grid)
    energies = np.asarray(wfn.energies[0], dtype=np.float64)
    irr = np.asarray(sym.irr_idx_k)
    rows = [int(k) for k in k_rows]
    H_list, psi_L, e_L = [], [], []
    for ik in rows:
        Hk = setup_H_k_from_kvec(kvecs_all[ik], V_scf, vnl_setup, wfn, meta_h,
                                 V_loc_r=V_loc, ngkmax=ngkmax)
        box = np.asarray(load_kpoint_fftbox(wfn, sym, meta_h, ik, n_R))
        gx, gy, gz = (np.asarray(a) % n for a, n in ((Hk.Gx, nx), (Hk.Gy, ny), (Hk.Gz, nz)))
        psi_L.append(box[..., gx, gy, gz] * np.asarray(Hk.mask))
        e_L.append(energies[irr[ik], :n_R])
        H_list.append(Hk)
    stack = lambda name: jnp.stack([getattr(H, name) for H in H_list], axis=0)
    arr = dict(T=stack("T_diag"), Gx=stack("Gx"), Gy=stack("Gy"), Gz=stack("Gz"),
               Z=stack("vnl_Z"), mask=stack("mask"), V_scf=H_list[0].V_scf,
               vnl_E=H_list[0].vnl_E, psi_L=jnp.asarray(np.stack(psi_L)),
               e_L=jnp.asarray(np.stack(e_L)))
    grid = (nx, ny, nz)
    tx = CompactSphereTransform.from_gvecs(arr["Gx"], arr["Gy"], arr["Gz"], grid,
                                           mask=arr["mask"])
    resid = orth = 0.0
    for j in range(len(rows)):
        HP = apply_H_k_from_G(arr["psi_L"][j], arr["T"][j], arr["V_scf"], arr["Gx"][j],
                              arr["Gy"][j], arr["Gz"][j], arr["Z"][j], arr["vnl_E"],
                              arr["mask"][j], sphere_tx=tx)
        r = HP - arr["e_L"][j][:, None, None] * arr["psi_L"][j]
        resid = max(resid, float(jnp.max(jnp.sqrt(jnp.sum(jnp.abs(r) ** 2, axis=(1, 2))))))
        gram = jnp.einsum("asg,bsg->ab", jnp.conj(arr["psi_L"][j]), arr["psi_L"][j])
        orth = max(orth, float(jnp.max(jnp.abs(gram - jnp.eye(n_R)))))
    ctx = dict(arr=arr, kvecs=kvecs_all[rows], n_occ=n_occ, grid=grid, sphere_tx=tx,
               nk_total=int(kvecs_all.shape[0]),
               diagnostics=dict(eigen_residual_max=resid, orthonormality_max=orth))
    return ctx, vnl_setup


# ═══════════════════════════════════════════════════════════════════════
#  The hook: add the complement to S_direct and Y/Z before the fold
# ═══════════════════════════════════════════════════════════════════════

def high_band_head_enabled(config) -> bool:
    """``screening_high_band != off`` (the key is owned by ``gw_config``)."""
    return str(getattr(getattr(config, "screening", None), "high_band", "off")) != "off"


def _refuse_unserved(*, meta, wfn, dense_source, metal):
    bad = []
    if dense_source:
        bad.append("head_dense_file is set (the dense sum set replaces S_direct "
                   "and its fold scale; the complement is on the GW mesh only)")
    if metal:
        bad.append("a metallic occupation state (no Fermi-surface term in Q)")
    if int(meta.b_id_0) != 0:
        bad.append(f"b_id_0 = {int(meta.b_id_0)} (states below the chi window "
                   "would sit in neither part)")
    if int(getattr(wfn, "nspin", 1)) != 1:
        bad.append(f"nspin = {int(wfn.nspin)}")
    if bad:
        raise ValueError(_REFUSE + "GATE high_band_head_scope: " + "; ".join(bad)
                         + "; fix: screening_high_band = off, or a one-shot "
                         "insulator with the chi window from band 0")


def _centroid_check(wfns, ctx, centroids, n_occ, rows):
    """GATE high_band_head_centroids: Σ_k Σ_v |u_v(r_μ)|² from (H5)'s transform
    must equal the run's own centroid faces, so the wings' μ order and
    normalisation are the fold's.  Skipped (returns None) on parents-only
    storage or a partial k set."""
    psi_nmu = getattr(wfns, "psi_nmu", None)
    arr = ctx["arr"]
    if (psi_nmu is None or len(rows) != int(psi_nmu.shape[0])
            or int(psi_nmu.shape[-1]) != int(np.shape(centroids[0])[0])):
        return None
    mine = 0.0
    for j in range(len(rows)):
        G_int = jnp.stack([arr["Gx"][j], arr["Gy"][j], arr["Gz"][j]], axis=-1)
        E = centroid_phase(G_int, arr["mask"][j], *centroids, ctx["grid"])
        ur = jnp.einsum("mg,vsg->vsm", E, arr["psi_L"][j][:n_occ])
        mine = mine + jnp.sum(jnp.abs(ur) ** 2, axis=(0, 1))
    theirs = jax.jit(lambda p: jnp.sum(jnp.abs(p[:, :n_occ]) ** 2, axis=(0, 1, 2)))(psi_nmu)
    theirs = np.asarray(jax.device_get(theirs))
    mine = np.asarray(mine)
    rel = float(np.max(np.abs(mine - theirs)) / max(float(np.max(np.abs(theirs))), 1e-300))
    if rel > 1e-6:
        raise ValueError(
            _REFUSE + f"GATE high_band_head_centroids: the wing transform's occupied "
            f"density at the centroids differs from the run's faces by {rel:.2e} "
            "(relative); want <= 1e-6; why: the wing complement would sit on another "
            "centroid order or normalisation than W_body(Gamma)")
    return rel


def add_high_band_head_complement(S, Y_x, Z_y, nodes, *, wfns, wfn, meta, config,
                                  input_dir, nspinor, dense_source=False, metal=False):
    """Add the (v, c∉R) head (H4) and wings (H5) to the window's S/Y/Z.

    Called by :func:`gw.qsgw_head.build_dft_head_response` when
    ``screening_high_band != off``, before ``finalize_screening_head`` folds
    ``S + Y W_body(Γ) Z/Ω``.  ``nodes`` are that builder's response nodes; the
    head's ``wcoul0_eta`` is added here exactly as the window kernels add it.
    ``nspinor`` is the window's response normalisation (``meta.nspinor_wfnfile``);
    the UPFs are read from ``input_dir``, as ``kin_ion_io`` reads them.

    Returns
    -------
    S, Y_x, Z_y with the complement added, on the input shardings.
    """
    from common.collectives import all_gather_processes, device_put_process_local

    _refuse_unserved(meta=meta, wfn=wfn, dense_source=dense_source, metal=metal)
    t0 = time.perf_counter()
    eta = float(getattr(config.head, "wcoul0_eta", 0.0) or 0.0)
    z = np.asarray(nodes, dtype=np.complex128).reshape(-1) + 1j * eta
    nk = int(meta.nk_tot)
    rows = np.arange(nk)[jax.process_index()::jax.process_count()]
    pseudo_dir = str(input_dir)
    truncation_2d = int(config.sys_dim) == 2
    ctx, vnl_setup = build_head_context(
        wfn, pseudo_dir=pseudo_dir, n_retained=int(meta.b_id_4_chi_user),
        k_rows=rows, truncation_2d=truncation_2d)
    mu_basis = getattr(meta, "mu_basis", None)
    if mu_basis is None:
        raise ValueError(_REFUSE + "GATE high_band_head_mu_basis: the run has no "
                         "packed centroid basis (meta.mu_basis); the wing complement "
                         "needs the centroid order of W_body(Gamma)")
    centroids = (np.asarray(mu_basis.packed_indices, dtype=np.int32),
                 np.asarray(mu_basis.active_mask, dtype=bool))
    if int(Y_x.shape[-1]) != int(centroids[0].shape[0]):
        raise ValueError(_REFUSE + f"wing carrier {tuple(Y_x.shape)} does not match "
                         f"the packed centroid table ({centroids[0].shape[0]})")
    scr = config.screening
    solver = krylov_resolvent(ctx, tol=float(scr.high_band_tol),
                              maxiter=int(scr.high_band_inner_max_iter))
    part = high_band_head_complement(
        ctx, z, vnl_setup=vnl_setup, crystal=wfn, nspin=int(wfn.nspin),
        nspinor=int(nspinor), solver=solver, k_rows=range(len(rows)), centroids=centroids)
    S_h, Y_h, Z_h = part["S"], part["Y"], part["Z"]
    if jax.process_count() > 1:
        S_h = all_gather_processes(S_h).sum(axis=0)
        Y_h = all_gather_processes(Y_h).sum(axis=0)
        Z_h = all_gather_processes(Z_h).sum(axis=0)
    chk = _centroid_check(wfns, ctx, centroids, int(ctx["n_occ"]), rows)
    S_np = np.asarray(jax.device_get(S))
    frac = np.abs(np.trace(S_h, axis1=1, axis2=2)) / np.maximum(
        np.abs(np.trace(S_np + S_h, axis1=1, axis2=2)), 1e-300)
    log.info(
        f"  high-band head complement (bands >= {int(meta.b_id_4_chi_user)}): "
        f"tr S_H / tr S = {', '.join(f'{f:.4f}' for f in frac)} at z = "
        f"{', '.join(f'{complex(v):.3g}' for v in z)}; |Y_H|/|Y| = "
        f"{np.linalg.norm(Y_h) / max(float(jnp.linalg.norm(Y_x)), 1e-300):.3e}; "
        f"eigen residual {ctx['diagnostics']['eigen_residual_max']:.1e} Ry; "
        f"centroid check {'skipped' if chk is None else f'{chk:.1e}'}; "
        f"Krylov iters max {max(solver.iterations, default=0)}; "
        f"{time.perf_counter() - t0:.1f} s")
    S = device_put_process_local(np.ascontiguousarray(S_np + S_h), S.sharding)
    Y_x = Y_x + device_put_process_local(np.ascontiguousarray(Y_h), Y_x.sharding)
    Z_y = Z_y + device_put_process_local(np.ascontiguousarray(Z_h), Z_y.sharding)
    return S, Y_x, Z_y


__all__ = [
    "kp_source",
    "project_high",
    "resolvent_shifts",
    "head_tensor_k",
    "centroid_phase",
    "wing_tensors_k",
    "krylov_resolvent",
    "high_band_head_complement",
    "build_head_context",
    "high_band_head_enabled",
    "add_high_band_head_complement",
]
