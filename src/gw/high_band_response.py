"""gw/high_band_response.py — the occupied→excluded-space density response χ_H
applied to fields, with no empty bands: the H-apply engine of the Sternheimer
GN-PPM proof of concept.

Physics (rectangular GN-PPM handoff §4, §6; THEORY_ADDENDUM §1)
---------------------------------------------------------------
Retained states Ψ_L,k (all occupied + a few protected conduction bands, complete
multiplets) split every orbital space; Q_k = 1 − Ψ_L,k Ψ_L,k^† is the excluded
("high") space.  For a time-reversal-invariant insulator the high part of the
independent-particle response at momentum q and frequency z acts on a field
φ(r) = Σ_G φ_G e^{i(q+G)·r} as

    χ_H(z) φ = −(n_deg/N_k) Σ_{k,v} D_vkq^† R_vkq(z) D_vkq φ,                   (χ_H)
    D_vkq φ  = Q_{k+q}[ψ_vk φ]                       (source map, k+q sphere)
    R_vkq(z) = (Δ_vkq − z)^{-1} + (Δ_vkq + z)^{-1},  Δ_vkq = H_{k+q}|_Q − ε_vk   (TRS pair)

applied to the FULL complex source (no real part taken), so χ_H is
complex-linear.  In plane-wave components this is the explicit sum over every
excluded band h at k+q (the V1 oracle):

    χ_H(q+G', q+G; z) = (n_deg/N_k) Σ_{k v h} M_vh(G') conj(M_vh(G))
                        [1/(ε_vk − ε_h,k+q + z) + 1/(ε_vk − ε_h,k+q − z)],
    M_vh(G') = ⟨h,k+q| e^{i(q+G')·r} |v,k⟩ = Σ_G c*_vk(G) c_h,k+q(G + G' + G0),

with unit-normalised plane-wave coefficients (Σ_G |c|² = 1), k+q = k' + G0
(k' on the grid), n_deg = 2 for nspinor = 1 and 1 for nspinor = 2.

NORMALISATION (the convention returned by :func:`apply_chi_high`): this χ is
the LORRAX G-space χ of ``epsmat_export``/reports/B E2 — the one for which
ε^{-1}(G,G') − δ = v(q+G) [χ_full](G,G') with v = 8π/|q+G|²/Ω in Ry (1/Ω
inside v).  It equals Ω·χ_BGW, where χ_BGW is the per-volume response
δn(q+G') = (1/V)∫ δn e^{-i(q+G')·r} = Σ_G χ_BGW(G',G) φ_G.  It has units
Ry^-1 and no Ω, N_r or √N_k inside.  (The retained part in the same
convention would be A C_L A^H with C_L = _w_solve_pref_scalar·χ0_raw.)

Grid form (ortho FFTs, u = cell-periodic part on the FFT grid with
Σ_r |u|² = 1, N = N_r):  D φ = Q gather_{k'}FFT_o[e^{iG0·r} u_vk · φ_cell],
φ_cell = √N·IFFT_o[φ];  D^† x = √N·gather_q FFT_o[e^{-iG0·r} conj(u_vk) IFFT_o[x]].

Scope (PoC, owner ruling 2026-12-11): one device, every array resident; TRS
insulators; nspinor 1 or 2 (non-magnetic); no bispinor, no metals.  Reuses
the LORRAX H exactly (``psp.dft_operators.apply_H_k_from_G``, vmapped over k).

Public API
----------
``assemble_high_band_context(H_list, kvecs, psi_L, e_L, *, n_occ, crystal, ...)``
    core builder from explicit per-k Hamiltonians and retained eigenpairs (H order).
``build_high_band_context(wfn, meta, config, *, n_retained, spectral_margin, ...)``
    production front end: QE .save potential + WFN retained bands.
``apply_h_stack / apply_h_lifted / project_high``  — H, H_lift, Q (one k or all k).
``source_map / density_map``  — D and D^† at one q (adjoint pair).
``apply_chi_high(ctx, iq, z, phi, *, backend, tol)`` — χ_H(q, z) φ.
"""
from __future__ import annotations

import functools
import math
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from common.log import get_logger
from solvers.high_band_resolvent import (
    chebyshev_apply,
    chebyshev_moment_sum,
    chebyshev_moments,
    multishift_cg,
    paired_resolvent_chebyshev_coefficients,
    projected_pcg,
    shifted_solve,
)

log = get_logger(__name__)

_REFUSE = "high-band response (Sternheimer GN-PPM PoC): "


# ═══════════════════════════════════════════════════════════════════════
#  Context
# ═══════════════════════════════════════════════════════════════════════

def _nonlocal_lambda_max(vnl_Z_k, E_super):
    """λ_max(V_NL) at one k, exactly, from an (ns·R)² problem.

    V_NL = (I_s ⊗ B)^† E (I_s ⊗ B) with B = conj(Z) (R, ngk) (``vnl_ops``:
    P = conj(Z) ψ, out = Z^T E P).  Its nonzero spectrum is that of
    S^{1/2} E S^{1/2}, S = I_s ⊗ B B^†, so λ_max(V_NL) = max(λ_max(S^{1/2} E
    S^{1/2}), 0).  ``E_super`` is the dense ``(ns, ns, R, R)`` coupling.
    """
    Z = np.asarray(vnl_Z_k)
    E = np.asarray(E_super, dtype=np.complex128)
    ns, R = E.shape[0], E.shape[-1]
    if R == 0:
        return 0.0
    BB = np.conj(Z @ Z.conj().T)
    w, U = np.linalg.eigh(0.5 * (BB + BB.conj().T))
    half = (U * np.sqrt(np.clip(w, 0.0, None))) @ U.conj().T
    Sh = np.kron(np.eye(ns), half)
    Em = E.transpose(0, 2, 1, 3).reshape(ns * R, ns * R)
    M = Sh @ Em @ Sh
    return max(float(np.linalg.eigvalsh(0.5 * (M + M.conj().T))[-1]), 0.0)


def _kpq_tables(kvecs, qvec):
    """For each k: index of k+q on the list and G0 = k + q − k_{k+q} (integers)."""
    kv = np.asarray(kvecs, dtype=np.float64)
    target = kv + np.asarray(qvec, dtype=np.float64)[None, :]
    diff = target[:, None, :] - kv[None, :, :]
    hit = np.all(np.abs(diff - np.round(diff)) < 1e-6, axis=-1)
    if not np.all(hit.sum(axis=1) == 1):
        raise ValueError(_REFUSE + f"q={qvec} does not map the k list onto itself "
                         "(q must be a k-grid vector and the k list a full grid)")
    kpq = np.argmax(hit, axis=1)
    G0 = np.round(target - kv[kpq]).astype(np.int32)
    return kpq.astype(np.int32), G0


def _check_trs_closed(kvecs):
    kv = np.asarray(kvecs, dtype=np.float64)
    diff = -kv[:, None, :] - kv[None, :, :]
    ok = np.all(np.any(np.all(np.abs(diff - np.round(diff)) < 1e-6, axis=-1), axis=1))
    if not ok:
        raise ValueError(_REFUSE + "the k list is not closed under k -> -k; the "
                         "TRS-paired response needs a time-reversal-closed full grid")


def assemble_high_band_context(H_list, kvecs, psi_L, e_L, *, n_occ, crystal,
                               qvecs=None, rho_cutoff_ry=None, e_next=None,
                               spectral_margin: float = 0.0,
                               degenerate_tol: float = 1e-6,
                               vector_batch: int | None = None,
                               vnl_setup=None, spectral: str = "chebyshev",
                               dense_max_dim: int | None = None,
                               dense_cache_bytes: float | None = None,
                               h_precision: str = "fp64"):
    """Assemble the resident high-band context from explicit per-k operands.

    Parameters
    ----------
    H_list : list of ``psp.dft_operators.HamiltonianK``, length ``nk``
        One per full-BZ k (crystal ``kvecs``), all padded to one ``ngkmax`` and
        sharing ``V_scf`` and the nonlocal coupling (built with
        ``setup_H_k_from_kvec(..., ngkmax=...)``).
    kvecs : ``(nk, 3)`` float — crystal k of each H (the representative whose
        sphere ``|k+G|² ≤ ecutwfc`` the H holds).
    psi_L : ``(nk, n_L, ns, ngkmax)`` complex128 — retained eigenvectors in each
        H's G order (pad slots zero); orthonormal; the lowest ``n_L`` states.
    e_L : ``(nk, n_L)`` float — their energies, Ry.
    n_occ : int — occupied bands (the first ``n_occ`` of ``psi_L``).
    crystal : object with ``bdot, bvec, blat, fft_grid, ecutwfc, cell_volume``.
    qvecs : ``(nq, 3)`` crystal q (signed representatives), default: every
        k-grid vector in BGW's signed representation.
    rho_cutoff_ry : density/ζ sphere cutoff |q+G|² ≤ cutoff (Ry), default
        ``crystal.ecutwfc`` (LORRAX's ζ default).
    e_next : ``(nk,)`` optional — lowest excluded eigenvalue estimate per k
        (tightens the lower end ``a_k``; default ``e_L[:, -1]``, the certified
        bound when the retained set is the complete lowest block).
    spectral_margin : float, Ry — extra margin subtracted from ``a_k``.
    degenerate_tol : float, Ry — refuse when ``e_next − e_L[:, -1]`` is below it.
    vector_batch : int or None — vectors per k in one vmapped H application.
    vnl_setup : optional ``VNLSetup`` (for the nonlocal coupling bound);
        defaults to the HamiltonianK coupling.  Kept as ``ctx['vnl_setup']``
        (None when not given) for consumers that need the radial projector
        tables, e.g. the k·p head source (∂V_NL/∂k).
    spectral, dense_max_dim, dense_cache_bytes : the spectral route of the
        moments / χ_H kernels (``ctx['spectral_backend']``: chebyshev
        (default, production) | dense | auto (validation oracles on tiny
        cells); :func:`spectral_backend`), the auto threshold on
        ns·ngkmax (default :data:`DENSE_MAX_DIM`) and the per-device bytes the
        cached dense eigenvectors may hold (default :data:`DENSE_CACHE_BYTES`).

    Returns
    -------
    ctx : dict — arrays (jnp, resident) under ``ctx["arr"]``, static objects
        and diagnostics at the top level.  Keys documented inline.
    """
    from common.wfn_transforms import CompactSphereTransform
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components

    nk = len(H_list)
    kvecs = np.asarray(kvecs, dtype=np.float64).reshape(nk, 3)
    psi_L = jnp.asarray(psi_L, dtype=jnp.complex128)
    e_L = np.asarray(e_L, dtype=np.float64)
    nL, ns, ngk = int(psi_L.shape[1]), int(psi_L.shape[2]), int(psi_L.shape[3])
    if ns == 4:
        raise ValueError(_REFUSE + "bispinor (ns=4) wavefunctions are out of PoC scope; "
                         "the DFT H takes 2-spinors")
    V_scf = H_list[0].V_scf
    if V_scf.ndim != 3:
        raise ValueError(_REFUSE + "magnetic (spin-matrix) V_scf breaks time reversal; "
                         "the ordered non-TRS response is not implemented")
    if not 0 < n_occ < nL:
        raise ValueError(_REFUSE + f"need 0 < n_occ={n_occ} < n_retained={nL} "
                         "(a protected conduction buffer certifies the gap)")
    if np.max(e_L[:, n_occ - 1]) >= np.min(e_L[:, n_occ]):
        raise ValueError(_REFUSE + "no gap between the occupied and the first "
                         "retained conduction states: metals are out of PoC scope")
    _check_trs_closed(kvecs)
    for H in H_list:
        if int(H.mask.shape[0]) != ngk:
            raise ValueError(_REFUSE + "all H_k must share one ngkmax (pass ngkmax= "
                             "to setup_H_k_from_kvec)")

    stack = lambda name: jnp.stack([getattr(H, name) for H in H_list], axis=0)
    T = stack("T_diag")
    Gx, Gy, Gz = stack("Gx"), stack("Gy"), stack("Gz")
    Z = stack("vnl_Z")
    mask = stack("mask")
    vnl_E = H_list[0].vnl_E
    grid = tuple(int(v) for v in H_list[0].fft_grid)
    sphere_tx = CompactSphereTransform.from_gvecs(Gx, Gy, Gz, grid, mask=mask)

    arr = dict(T=T, Gx=Gx, Gy=Gy, Gz=Gz, Z=Z, mask=mask, V_scf=V_scf,
               vnl_E=vnl_E, psi_L=psi_L * mask[:, None, None, :].astype(psi_L.dtype),
               e_L=jnp.asarray(e_L))
    ctx = dict(arr=arr, nk=nk, n_occ=int(n_occ), n_L=nL, ns=ns, ngkmax=ngk,
               grid=grid, N=int(np.prod(grid)), sphere_tx=sphere_tx,
               kvecs=kvecs, vol=float(crystal.cell_volume),
               n_deg=2 if ns == 1 else 1, vector_batch=vector_batch,
               vnl_setup=vnl_setup, **_spectral_keys(spectral, dense_max_dim,
                                                     dense_cache_bytes, h_precision))

    # ── spectral interval per k: a_k from the retained/excluded split ──
    t0 = time.perf_counter()
    HPsi = apply_h_stack(ctx, arr["psi_L"])
    resid = jnp.sqrt(jnp.sum(jnp.abs(HPsi - arr["e_L"][:, :, None, None] * arr["psi_L"]) ** 2,
                             axis=(2, 3)))                             # (nk, nL)
    gram = jnp.einsum("kasg,kbsg->kab", jnp.conj(arr["psi_L"]), arr["psi_L"])
    orth = jnp.max(jnp.abs(gram - jnp.eye(nL)[None]), axis=(1, 2))
    resid = np.asarray(resid)
    orth = np.asarray(orth)
    eig_margin = resid.max(axis=1)                                     # Ritz → eigenvalue
    if e_next is None:
        a = e_L[:, -1] - eig_margin - spectral_margin
    else:
        e_next = np.asarray(e_next, dtype=np.float64)
        if np.any(e_next - e_L[:, -1] < degenerate_tol):
            bad = np.nonzero(e_next - e_L[:, -1] < degenerate_tol)[0]
            raise ValueError(_REFUSE + f"the retained set splits a degenerate multiplet "
                             f"at k={bad.tolist()} (gap < {degenerate_tol} Ry); "
                             "change n_retained")
        a = e_next - eig_margin - spectral_margin
    if np.any(a <= e_L[:, n_occ - 1].max()):
        raise ValueError(_REFUSE + "the high-interval lower bound a_k does not clear the "
                         "occupied manifold; retain more conduction states")

    # ── certified upper bound b_k = T_max + max V + λ_max(E)⁺ λ_max(Z Z†) ──
    T_np = np.asarray(T)
    m_np = np.asarray(mask)
    T_max = np.array([T_np[k][m_np[k]].max() for k in range(nk)])
    V_max = float(jnp.max(V_scf))
    E_super = _dense_coupling(vnl_E if vnl_setup is None else vnl_setup)
    nl = np.array([_nonlocal_lambda_max(np.asarray(Z[k]), E_super) for k in range(nk)])
    b = T_max + V_max + nl
    b = b + 1e-9 * np.abs(b)
    arr["a"] = jnp.asarray(a)
    arr["b"] = jnp.asarray(b)
    arr["lam_star"] = jnp.asarray(a)          # lifted retained eigenvalues sit at a_k

    # ── Q Ψ_L (must vanish) ──
    QPsi = project_high_stack(ctx, arr["psi_L"])
    qpsi = np.asarray(jnp.sqrt(jnp.sum(jnp.abs(QPsi) ** 2, axis=(1, 2, 3))))
    ctx["diagnostics"] = dict(
        orthonormality_max=float(orth.max()),
        eigen_residual_max=float(resid.max()),
        eigen_residual_per_k=resid.max(axis=1),
        Q_psi_frobenius_max=float(qpsi.max()),
        a=a, b=b, T_max=T_max, V_max=V_max, nonlocal_bound=nl,
        e_occ_max=float(e_L[:, n_occ - 1].max()), setup_s=time.perf_counter() - t0)

    # ── occupied u_vk(r) on the grid (source side), kinetic scale for TPA ──
    psi_occ = arr["psi_L"][:, :n_occ]
    arr["u_occ_r"] = _sphere_to_r(ctx, psi_occ)                      # (nk, nocc, ns, *grid)
    arr["e_occ"] = arr["e_L"][:, :n_occ]
    arr["kbar2"] = jnp.einsum("kvsg,kg->kv", jnp.abs(psi_occ) ** 2,
                              jnp.where(mask, T, 0.0))

    # ── q tables: k+q map, umklapp, density sphere ──
    if qvecs is None:
        from symmetry_maps import bgw_signed_q_representative
        qvecs = bgw_signed_q_representative(np.mod(kvecs - kvecs[0], 1.0))
    qvecs = np.asarray(qvecs, dtype=np.float64).reshape(-1, 3)
    cutoff = float(crystal.ecutwfc if rho_cutoff_ry is None else rho_cutoff_ry)
    bvec_cart = np.asarray(crystal.bvec, dtype=np.float64) * float(crystal.blat)
    if not np.allclose(bvec_cart @ bvec_cart.T, np.asarray(crystal.bdot), rtol=1e-8, atol=1e-10):
        raise ValueError(_REFUSE + "crystal.bvec·blat does not reproduce bdot")
    sph = compute_per_q_bare_coulomb_components(grid, bvec_cart, qvecs, cutoff)
    comps = np.asarray(sph["gvec_components_padded"])                # (nq, 3, D)
    ngk_q = np.asarray(sph["ngk_per_q"])
    D = int(sph["ngkmax"])
    rho_mask = np.arange(D)[None, :] < ngk_q[:, None]
    rho_tx = CompactSphereTransform.from_gvecs(
        comps[:, 0], comps[:, 1], comps[:, 2], grid, mask=rho_mask)
    kpq, G0, kmq, G0t = [], [], [], []
    for q in qvecs:
        p, g = _kpq_tables(kvecs, q)
        inv = np.empty_like(p)
        inv[p] = np.arange(nk, dtype=np.int32)          # target j ← source inv[j]
        kpq.append(p); G0.append(g); kmq.append(inv); G0t.append(g[inv])
    ctx.update(qvecs=qvecs, rho_cutoff_ry=cutoff, rho_tx=rho_tx, D=D,
               ngk_q=ngk_q, kpq=np.stack(kpq), G0=np.stack(G0))
    arr["rho_G"] = jnp.asarray(comps, dtype=jnp.int32)
    arr["rho_mask"] = jnp.asarray(rho_mask)
    arr["kmq"] = jnp.asarray(np.stack(kmq))                         # (nq, nk) source of target j
    arr["G0t"] = jnp.asarray(np.stack(G0t))                          # (nq, nk, 3)
    return ctx


def assemble_high_band_context_sharded(row_inputs, kvecs, *, n_occ, crystal, mesh,
                                       qvecs=None, rho_cutoff_ry=None, e_next=None,
                                       spectral_margin: float = 0.0,
                                       degenerate_tol: float = 1e-6,
                                       vector_batch: int | None = None,
                                       vnl_setup=None, spectral: str = "chebyshev",
                                       dense_max_dim: int | None = None,
                                       dense_cache_bytes: float | None = None,
                                       h_precision: str = "fp64"):
    """The high-band context with its per-k content DISTRIBUTED over ``mesh``.

    Same quantities as :func:`assemble_high_band_context`, but the k rows
    (padded to a multiple of the device count) are owned block-wise by the
    mesh devices, and each process builds ONLY the rows of its own devices:
    ``row_inputs(ks)`` is called with that process's distinct k indices and
    returns ``(H_list, psi_L (len, n_L, ns, ngkmax), e_L (len, n_L))`` for
    them (H order).  Rows past ``nk`` repeat the last k with zero occupied
    orbitals (their sources vanish).  Per-row arrays (H operands, Ψ_L, a, b,
    ``u_occ_r``, …) are global arrays sharded ``P(mesh axes)`` on rows;
    ``V_scf`` and the coupling are replicated.  Small per-k tables (energies,
    G lists, bounds, residuals; O(nk·ngkmax) ints at most) are all-gathered
    to every process (``ctx['host']``) — the union sphere transform, the
    gap/metal refusals and the χ_H source tables need them.  No process ever
    holds another process's Ψ_L or ``u_occ_r``.

    Only the mesh kernels accept this context (``mesh=ctx['mesh']``).
    """
    from common.wfn_transforms import CompactSphereTransform
    from common.collectives import all_gather_processes, replicate_to_mesh
    from jax.sharding import NamedSharding, PartitionSpec as P

    t0 = time.perf_counter()
    axes, nd = _mesh_axes(mesh)
    kvecs = np.asarray(kvecs, dtype=np.float64).reshape(-1, 3)
    nk = kvecs.shape[0]
    nkp = -(-nk // nd) * nd
    nloc = nkp // nd
    me = jax.process_index()
    blocks = [b for b, d in enumerate(mesh.devices.flat) if d.process_index == me]
    my_rows = np.array([r for b in blocks for r in range(b * nloc, (b + 1) * nloc)],
                       dtype=np.int64)
    pad_row = my_rows >= nk
    keff = np.minimum(my_rows, nk - 1)
    uniq, inv = np.unique(keff, return_inverse=True)
    H_u, psi_u, eL_u = row_inputs([int(k) for k in uniq])
    H_rows = [H_u[i] for i in inv]
    psi_L = jnp.asarray(psi_u, jnp.complex128)[jnp.asarray(inv)]
    e_L = np.asarray(eL_u, dtype=np.float64)[inv]
    nL, ns, ngk = int(psi_L.shape[1]), int(psi_L.shape[2]), int(psi_L.shape[3])
    if ns == 4:
        raise ValueError(_REFUSE + "bispinor (ns=4) wavefunctions are out of PoC scope; "
                         "the DFT H takes 2-spinors")
    V_scf = H_rows[0].V_scf
    if V_scf.ndim != 3:
        raise ValueError(_REFUSE + "magnetic (spin-matrix) V_scf breaks time reversal; "
                         "the ordered non-TRS response is not implemented")
    if not 0 < n_occ < nL:
        raise ValueError(_REFUSE + f"need 0 < n_occ={n_occ} < n_retained={nL} "
                         "(a protected conduction buffer certifies the gap)")
    _check_trs_closed(kvecs)

    def gather_rows(local):
        """Per-row values of this process → the (nkp, …) table on every process."""
        local = np.asarray(local)
        full = np.zeros((nkp,) + local.shape[1:], local.dtype)
        full[my_rows] = local
        return all_gather_processes(full).sum(axis=0).astype(local.dtype)

    stack = lambda name: jnp.stack([getattr(H, name) for H in H_rows], axis=0)
    T, Gx, Gy, Gz, Z, mask = (stack(n) for n in ("T_diag", "Gx", "Gy", "Gz", "vnl_Z", "mask"))
    vnl_E = H_rows[0].vnl_E
    grid = tuple(int(v) for v in H_rows[0].fft_grid)
    G_all = [gather_rows(np.asarray(g)) for g in (Gx, Gy, Gz)]
    m_all = gather_rows(np.asarray(mask).astype(np.int8)).astype(bool)
    if not np.all(np.sum(m_all, axis=1) > 0):
        raise ValueError(_REFUSE + "a k row of the sharded context has an empty sphere")
    sphere_tx = CompactSphereTransform.from_gvecs(
        *(jnp.asarray(g) for g in G_all), grid, mask=jnp.asarray(m_all))
    psi_L = psi_L * mask[:, None, None, :].astype(psi_L.dtype)

    hargs = (T, Gx, Gy, Gz, Z, mask, V_scf, vnl_E)
    HPsi = _h_stack_jit(psi_L, hargs, sphere_tx=sphere_tx, vector_batch=vector_batch)
    resid = np.asarray(jnp.sqrt(jnp.sum(jnp.abs(
        HPsi - jnp.asarray(e_L)[:, :, None, None] * psi_L) ** 2, axis=(2, 3))))
    gram = jnp.einsum("kasg,kbsg->kab", jnp.conj(psi_L), psi_L)
    orth = np.asarray(jnp.max(jnp.abs(gram - jnp.eye(nL)[None]), axis=(1, 2)))
    qpsi = np.asarray(jnp.sqrt(jnp.sum(jnp.abs(jax.jit(_project)(psi_L, psi_L)) ** 2,
                                       axis=(1, 2, 3))))
    eL_all = gather_rows(e_L)
    resid_all = gather_rows(resid)
    real = np.arange(nkp) < nk
    if np.max(eL_all[real, n_occ - 1]) >= np.min(eL_all[real, n_occ]):
        raise ValueError(_REFUSE + "no gap between the occupied and the first "
                         "retained conduction states: metals are out of PoC scope")
    eig_margin = resid_all.max(axis=1)
    kp = np.minimum(np.arange(nkp), nk - 1)
    if e_next is None:
        a_all = eL_all[:, -1] - eig_margin - spectral_margin
    else:
        en = np.asarray(e_next, dtype=np.float64)[kp]
        if np.any((en - eL_all[:, -1] < degenerate_tol) & real):
            bad = np.nonzero((en - eL_all[:, -1] < degenerate_tol) & real)[0]
            raise ValueError(_REFUSE + f"the retained set splits a degenerate multiplet "
                             f"at k={bad.tolist()} (gap < {degenerate_tol} Ry); "
                             "change n_retained")
        a_all = en - eig_margin - spectral_margin
    if np.any(a_all[real] <= eL_all[real, n_occ - 1].max()):
        raise ValueError(_REFUSE + "the high-interval lower bound a_k does not clear the "
                         "occupied manifold; retain more conduction states")
    T_np, m_np = np.asarray(T), np.asarray(mask)
    T_max = np.array([T_np[i][m_np[i]].max() for i in range(len(my_rows))])
    V_max = float(jnp.max(V_scf))
    E_super = _dense_coupling(vnl_E if vnl_setup is None else vnl_setup)
    nl = np.array([_nonlocal_lambda_max(np.asarray(Z[i]), E_super)
                   for i in range(len(my_rows))])
    b_loc = T_max + V_max + nl
    b_loc = b_loc + 1e-9 * np.abs(b_loc)
    b_all = gather_rows(b_loc)

    psi_occ = psi_L[:, :n_occ]
    u_occ = jax.jit(functools.partial(_sphere_to_r_core, sphere_tx=sphere_tx))(
        psi_occ, Gx, Gy, Gz, mask)
    u_occ = u_occ * jnp.asarray(~pad_row)[(slice(None),) + (None,) * (u_occ.ndim - 1)]
    kbar2 = jnp.einsum("kvsg,kg->kv", jnp.abs(psi_occ) ** 2, jnp.where(mask, T, 0.0))
    kbar2_all = gather_rows(kbar2)
    a_loc = a_all[my_rows]

    pos = {int(r): i for i, r in enumerate(my_rows)}
    shard = NamedSharding(mesh, P(axes))

    def rows_global(local):
        local = np.asarray(local)

        def cb(idx):
            sl = idx[0]
            r0 = 0 if sl.start is None else sl.start
            r1 = nkp if sl.stop is None else sl.stop
            return local[[pos[r] for r in range(r0, r1)]]
        return jax.make_array_from_callback((nkp,) + local.shape[1:], shard, cb)

    arr = dict(T=rows_global(T), Gx=rows_global(Gx), Gy=rows_global(Gy), Gz=rows_global(Gz),
               Z=rows_global(Z), mask=rows_global(mask), psi_L=rows_global(psi_L),
               e_L=rows_global(e_L), a=rows_global(a_loc), b=rows_global(b_loc),
               lam_star=rows_global(a_loc), u_occ_r=rows_global(u_occ),
               e_occ=rows_global(e_L[:, :n_occ]), kbar2=rows_global(kbar2),
               V_scf=replicate_to_mesh(np.asarray(V_scf), mesh),
               vnl_E=jax.tree_util.tree_map(lambda v: replicate_to_mesh(np.asarray(v), mesh),
                                            vnl_E))
    host = dict(e_L=eL_all, e_occ=eL_all[:, :n_occ], kbar2=kbar2_all, a=a_all, b=b_all,
                mask=m_all, Gx=G_all[0], Gy=G_all[1], Gz=G_all[2])
    ctx = dict(arr=arr, host=host, nk=nk, nk_pad=nkp, sharded=True, mesh=mesh,
               n_occ=int(n_occ), n_L=nL, ns=ns, ngkmax=ngk, grid=grid,
               N=int(np.prod(grid)), sphere_tx=sphere_tx, kvecs=kvecs,
               vol=float(crystal.cell_volume), n_deg=2 if ns == 1 else 1,
               vector_batch=vector_batch, vnl_setup=vnl_setup,
               **_spectral_keys(spectral, dense_max_dim, dense_cache_bytes, h_precision))
    ctx["diagnostics"] = dict(
        orthonormality_max=float(gather_rows(orth)[real].max()),
        eigen_residual_max=float(resid_all[real].max()),
        eigen_residual_per_k=resid_all[real].max(axis=1),
        Q_psi_frobenius_max=float(gather_rows(qpsi)[real].max()),
        a=a_all[real], b=b_all[real], T_max=gather_rows(T_max)[real], V_max=V_max,
        nonlocal_bound=gather_rows(nl)[real], e_occ_max=float(eL_all[real, n_occ - 1].max()),
        setup_s=time.perf_counter() - t0, rows_per_device=nloc, local_rows=my_rows.tolist())
    ctx.update(_q_tables(kvecs, crystal, grid, qvecs, rho_cutoff_ry))
    for key in ("rho_G", "rho_mask", "kmq", "G0t"):
        host[key] = ctx.pop("_" + key)
    return ctx


def _spectral_keys(spectral, dense_max_dim, dense_cache_bytes, h_precision="fp64"):
    spectral = str(spectral or "chebyshev").strip().lower()
    h_precision = str(h_precision or "fp64").strip().lower()
    if h_precision not in H_PRECISIONS:
        raise ValueError(f"GATE high_band_h_precision_value: got {h_precision!r}; want one "
                         f"of {H_PRECISIONS}")
    if spectral not in SPECTRAL_BACKENDS:
        raise ValueError(f"GATE high_band_spectral_value: got {spectral!r}; want one of "
                         f"{SPECTRAL_BACKENDS}")
    return dict(spectral_backend=spectral, h_precision=h_precision,
                dense_max_dim=int(dense_max_dim or DENSE_MAX_DIM),
                dense_cache_bytes=float(dense_cache_bytes or DENSE_CACHE_BYTES))


def _q_tables(kvecs, crystal, grid, qvecs, rho_cutoff_ry):
    """k+q maps, umklapps and the per-q density sphere (host; shared by both builders)."""
    from common.wfn_transforms import CompactSphereTransform
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components
    nk = kvecs.shape[0]
    if qvecs is None:
        from symmetry_maps import bgw_signed_q_representative
        qvecs = bgw_signed_q_representative(np.mod(kvecs - kvecs[0], 1.0))
    qvecs = np.asarray(qvecs, dtype=np.float64).reshape(-1, 3)
    cutoff = float(crystal.ecutwfc if rho_cutoff_ry is None else rho_cutoff_ry)
    bvec_cart = np.asarray(crystal.bvec, dtype=np.float64) * float(crystal.blat)
    if not np.allclose(bvec_cart @ bvec_cart.T, np.asarray(crystal.bdot), rtol=1e-8, atol=1e-10):
        raise ValueError(_REFUSE + "crystal.bvec·blat does not reproduce bdot")
    sph = compute_per_q_bare_coulomb_components(grid, bvec_cart, qvecs, cutoff)
    comps = np.asarray(sph["gvec_components_padded"])                # (nq, 3, D)
    ngk_q = np.asarray(sph["ngk_per_q"])
    D = int(sph["ngkmax"])
    rho_mask = np.arange(D)[None, :] < ngk_q[:, None]
    rho_tx = CompactSphereTransform.from_gvecs(
        comps[:, 0], comps[:, 1], comps[:, 2], grid, mask=rho_mask)
    kpq, G0, kmq, G0t = [], [], [], []
    for q in qvecs:
        p, g = _kpq_tables(kvecs, q)
        inv = np.empty_like(p)
        inv[p] = np.arange(nk, dtype=np.int32)          # target j ← source inv[j]
        kpq.append(p); G0.append(g); kmq.append(inv); G0t.append(g[inv])
    return dict(qvecs=qvecs, rho_cutoff_ry=cutoff, rho_tx=rho_tx, D=D, ngk_q=ngk_q,
                kpq=np.stack(kpq), G0=np.stack(G0), _rho_G=comps.astype(np.int32),
                _rho_mask=rho_mask, _kmq=np.stack(kmq), _G0t=np.stack(G0t))


def _dense_coupling(vnl):
    """Dense ``(ns, ns, R, R)`` nonlocal coupling from a ``VNLSetup`` or a dense array."""
    if hasattr(vnl, "channels"):
        import psp.vnl_ops as vnl_ops
        return np.asarray(vnl_ops.build_dense_E_super(vnl))
    if hasattr(vnl, "shape"):
        return np.asarray(vnl)
    raise ValueError(_REFUSE + "pass vnl_setup= (the compact coupling has no dense form "
                     "for the nonlocal spectral bound)")


# ═══════════════════════════════════════════════════════════════════════
#  H, lifted H, projector — batched over k
# ═══════════════════════════════════════════════════════════════════════

def _h_stack(X, T, Gx, Gy, Gz, Z, mask, V_scf, vnl_E, *, sphere_tx, vector_batch):
    """H_k X_k for every k at once: ``X`` (nk, nvec, ns, ngk) → same.

    ``psp.dft_operators.apply_H_k_from_G`` (the NSCF/Sternheimer H) vmapped
    over the leading k axis, the union ``sphere_tx`` passed explicitly so the
    pruned FFT survives tracing.  ``vector_batch`` splits the vector axis
    into a ``lax.map`` of vmapped blocks to bound the FFT working set.
    """
    from psp.dft_operators import apply_H_k_from_G

    def per_k(x, t, gx, gy, gz, z, m):
        return apply_H_k_from_G(x, t, V_scf, gx, gy, gz, z, vnl_E, m,
                                sphere_tx=sphere_tx)

    f = jax.vmap(per_k)
    nk, nvec = X.shape[0], X.shape[1]
    if vector_batch is None or vector_batch >= nvec:
        return f(X, T, Gx, Gy, Gz, Z, mask)
    nchunk = -(-nvec // vector_batch)
    pad = nchunk * vector_batch - nvec
    Xp = jnp.pad(X, ((0, 0), (0, pad), (0, 0), (0, 0)))
    Xc = jnp.moveaxis(Xp.reshape(nk, nchunk, vector_batch, *X.shape[2:]), 1, 0)
    Y = lax.map(lambda xc: f(xc, T, Gx, Gy, Gz, Z, mask), Xc)
    return jnp.moveaxis(Y, 0, 1).reshape(nk, nchunk * vector_batch, *X.shape[2:])[:, :nvec]


def _lift(X, HX, psi_L, e_L, lam_star):
    """H_lift X = H X + Ψ_L (λ* − E_L) Ψ_L^† X   (handoff §4), per k."""
    ov = jnp.einsum("kbsg,kvsg->kvb", jnp.conj(psi_L), X)
    w = (lam_star[:, None] - e_L)[:, None, :]
    return HX + jnp.einsum("kvb,kbsg->kvsg", ov * w, psi_L)


def _project(X, psi_L):
    """Q X = X − Ψ_L (Ψ_L^† X), per k.  X (nk, nvec, ns, ngk)."""
    ov = jnp.einsum("kbsg,kvsg->kvb", jnp.conj(psi_L), X)
    return X - jnp.einsum("kvb,kbsg->kvsg", ov, psi_L)


def _h_args(arr):
    return (arr["T"], arr["Gx"], arr["Gy"], arr["Gz"], arr["Z"], arr["mask"],
            arr["V_scf"], arr["vnl_E"])


@functools.partial(jax.jit, static_argnames=("sphere_tx", "vector_batch"))
def _h_stack_jit(X, hargs, *, sphere_tx, vector_batch):
    return _h_stack(X, *hargs, sphere_tx=sphere_tx, vector_batch=vector_batch)


@functools.partial(jax.jit, static_argnames=("sphere_tx", "vector_batch"))
def _h_lifted_stack_jit(X, hargs, psi_L, e_L, lam_star, *, sphere_tx, vector_batch):
    HX = _h_stack(X, *hargs, sphere_tx=sphere_tx, vector_batch=vector_batch)
    return _lift(X, HX, psi_L, e_L, lam_star)


def apply_h_stack(ctx, X):
    """H_k X_k for all k: ``X`` (nk, nvec, ns, ngkmax) complex128 → same (Ry)."""
    return _h_stack_jit(jnp.asarray(X, jnp.complex128), _h_args(ctx["arr"]),
                        sphere_tx=ctx["sphere_tx"], vector_batch=ctx["vector_batch"])


def apply_h_lifted_stack(ctx, X):
    """H_lift,k X_k for all k (retained eigenvalues moved to a_k)."""
    arr = ctx["arr"]
    return _h_lifted_stack_jit(jnp.asarray(X, jnp.complex128), _h_args(arr),
                               arr["psi_L"], arr["e_L"], arr["lam_star"],
                               sphere_tx=ctx["sphere_tx"],
                               vector_batch=ctx["vector_batch"])


def project_high_stack(ctx, X):
    """Q_k X_k for all k."""
    return jax.jit(_project)(jnp.asarray(X, jnp.complex128), ctx["arr"]["psi_L"])


def _one_k(ctx, ik, X, fn):
    X = jnp.asarray(X, jnp.complex128)
    full = jnp.zeros((ctx["nk"],) + X.shape, X.dtype).at[ik].set(X)
    return fn(ctx, full)[ik]


def apply_h_lifted(ctx, ik, X):
    """H_lift at one k: ``X`` (nvec, ns, ngkmax) in H_k's G order → same.

    Convenience for tests/consumers; the batched :func:`apply_h_lifted_stack`
    is the production form (this one pays a whole-stack apply)."""
    return _one_k(ctx, ik, X, apply_h_lifted_stack)


def project_high(ctx, ik, X):
    """Q_k X at one k: ``X`` (nvec, ns, ngkmax) → same."""
    X = jnp.asarray(X, jnp.complex128)
    return _project(X[None], ctx["arr"]["psi_L"][ik:ik + 1])[0]


H_PRECISIONS = ("fp64", "fp32")


def _cast_hargs(hargs, precision):
    """The H operands at the apply precision (``fp32``: complex64 / float32; ints kept)."""
    if precision == "fp64":
        return hargs

    def cast(x):
        x = jnp.asarray(x)
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            return x.astype(jnp.complex64)
        if jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(jnp.float32)
        return x
    T, Gx, Gy, Gz, Z, mask, V_scf, vnl_E = hargs
    return (cast(T), Gx, Gy, Gz, cast(Z), mask, cast(V_scf),
            jax.tree_util.tree_map(cast, vnl_E))


def _h_apply_at(hargs, precision, *, sphere_tx, vector_batch):
    """``X -> H X``: the H application at ``precision`` (``fp32``: the vectors and
    operands in single precision — FFTs, local potential, projectors — and the
    result returned in X's double precision; the recurrence, lift, projector and
    every inner product stay FP64)."""
    if precision == "fp64":
        return lambda X: _h_stack(X, *hargs, sphere_tx=sphere_tx, vector_batch=vector_batch)
    h32 = _cast_hargs(hargs, precision)
    return lambda X: _h_stack(X.astype(jnp.complex64), *h32, sphere_tx=sphere_tx,
                              vector_batch=vector_batch).astype(X.dtype)


def _moments_rows(S, coef, init, hargs, psi_L, e_L, lam_star, a, b, *, sphere_tx,
                  vector_batch, gram, n_moments, consume, ket_gather=None,
                  h_precision="fp64", adaptive=0):
    S = _project(S, psi_L)
    h_apply = _h_apply_at(hargs, h_precision, sphere_tx=sphere_tx, vector_batch=vector_batch)

    def apply_lift(X):
        return _lift(X, h_apply(X), psi_L, e_L, lam_star)
    if coef is not None:
        return chebyshev_moment_sum(apply_lift, S, a, b, coef, gram=gram, vec_ndim=2,
                                    ket_gather=ket_gather, adaptive=adaptive,
                                    on_stop=_note_adaptive_stop if adaptive else None)
    return chebyshev_moments(apply_lift, S, a, b, n_moments, gram=gram, vec_ndim=2,
                             consume=consume, init=init, ket_gather=ket_gather)


def _moments_high_core(S, coef, init, hargs, psi_L, e_L, lam_star, a, b, *, sphere_tx,
                       vector_batch, gram, n_moments, consume, k_block=None,
                       ket_gather=None, h_precision="fp64", adaptive=0):
    """Moments of the rows present; ``k_block`` < rows: a ``lax.map`` over row chunks
    (memory: one chunk's recurrence + FFT working set, plus the whole output)."""
    kw = dict(sphere_tx=sphere_tx, vector_batch=vector_batch, gram=gram,
              n_moments=n_moments, consume=consume, ket_gather=ket_gather,
              h_precision=h_precision, adaptive=adaptive)
    n = int(S.shape[0])
    if not k_block or k_block >= n:
        return _moments_rows(S, coef, init, hargs, psi_L, e_L, lam_star, a, b, **kw)
    nch = -(-n // k_block)
    npad = nch * k_block - n

    def chunks(x, zero=False):
        if npad:
            tail = jnp.zeros_like(x[:npad]) if zero else jnp.repeat(x[-1:], npad, axis=0)
            x = jnp.concatenate([x, tail], axis=0)
        return x.reshape((nch, k_block) + x.shape[1:])
    T, Gx, Gy, Gz, Z, mask, V_scf, vnl_E = hargs
    coef_rows = coef is not None and coef.ndim >= 3 and int(coef.shape[1]) == n
    xs = dict(S=chunks(S, True), T=chunks(T), Gx=chunks(Gx), Gy=chunks(Gy), Gz=chunks(Gz),
              Z=chunks(Z), mask=chunks(mask), psi=chunks(psi_L), eL=chunks(e_L),
              lam=chunks(lam_star), a=chunks(a), b=chunks(b))
    if coef_rows:
        xs["coef"] = chunks(jnp.moveaxis(coef, 1, 0))

    def one(c):
        cf = jnp.moveaxis(c["coef"], 0, 1) if coef_rows else coef
        return _moments_rows(c["S"], cf, init, (c["T"], c["Gx"], c["Gy"], c["Gz"], c["Z"],
                                                 c["mask"], V_scf, vnl_E),
                             c["psi"], c["eL"], c["lam"], c["a"], c["b"], **kw)
    out = jnp.moveaxis(lax.map(one, xs), 0, 1)          # (n_lead, nch, k_block, ...)
    out = out.reshape((out.shape[0], nch * k_block) + out.shape[3:])
    return out[:, :n]


_moments_high_jit = jax.jit(_moments_high_core, static_argnames=(
    "sphere_tx", "vector_batch", "gram", "n_moments", "consume", "k_block", "ket_gather",
    "h_precision", "adaptive"))
_ADAPTIVE_STOPS = []          # (last moment index formed, n_moments) per row chunk, host side


def _note_adaptive_stop(lmax, n):
    _ADAPTIVE_STOPS.append((int(lmax), int(n)))


def _report_adaptive(out, n_src, rows):
    """Log where the a-posteriori stop ended the recurrence (single device, ``coef=``)."""
    jax.block_until_ready(out)
    jax.effects_barrier()
    st = list(_ADAPTIVE_STOPS)
    _ADAPTIVE_STOPS.clear()
    if not st:
        return
    last = np.array([s[0] for s in st])
    n = st[0][1]
    frac = float(np.mean((last + 1) // 2) / max(1, (n - 1) // 2 + (n - 1) % 2))
    log.info(f"  [high-band chebyshev adaptive] {len(st)} row chunk(s), {rows} k' x {n_src} "
             f"sources: stopped at moment {int(last.min())}..{int(last.max())} of {n - 1} "
             f"(H-applications x{frac:.3f} of the fixed degree)")


def chebyshev_moments_high(ctx, S, *, n_moments=None, coef=None, gram=False,
                           consume=None, init=None, mesh=None, k_block=None,
                           vector_batch=None, memory_budget=None, source_axes="auto",
                           backend=None):
    """Streamed Chebyshev moments of the lifted H on Q-projected sources, all k at once.

    ``μ_ℓ = (QS)^† T_ℓ(Ĥ_k) (QS)`` with ``Ĥ_k = (H_lift,k − c_k)/s_k`` on the
    certified per-k interval ``[a_k, b_k]`` (``ctx['arr']['a'|'b']``):
    :func:`solvers.high_band_resolvent.chebyshev_moments` with the doubling
    identity, ``⌊n/2⌋`` H-applications per source.  Because the sources are
    Q-projected and the retained states are lifted to ``a_k``, these are the
    moments of the EXCLUDED spectrum only: ``μ_ℓ = Σ_{h∉L} s^†|h⟩ T_ℓ(ε̂_h) ⟨h|s``.

    Parameters
    ----------
    S : ``(nk, n_src, ns, ngkmax)`` complex — sources on each k's H sphere
        (H G order; row k is acted on by H_k).  Pad rows/columns cost applies.
    n_moments : int — with ``consume``/``init`` (or neither: stacked moments).
        ``consume(carry, ℓ, μ_ℓ)`` is a static argument of the jitted kernel:
        pass a stable callable (module-level function) or every call
        recompiles.
    coef : ``(n_acc, *C, p+1)`` — instead of ``consume``: returns
        ``Σ_ℓ coef[j, …, ℓ] μ_ℓ`` (``C`` a prefix of the moment shape
        ``(nk, n_src)`` or ``(nk, n_src, n_src)``), e.g. exponential
        coefficients per Laplace node or resolvent coefficients per
        (mode, energy).  ``f(λ)`` must be expanded on ``[a_k, b_k]``.
    gram : diagonal ``(nk, n_src)`` or Gram ``(nk, n_src, n_src)`` moments.

    mesh : ``jax.sharding.Mesh`` or None — multi-device: the k axis is
        sharded over ALL mesh devices (rows padded to a multiple of the device
        count with zero sources, which cost applies but contribute zero); per-k
        H operands are sharded with it, ``V_scf`` and the nonlocal coupling
        replicated.  Every k is independent: no collective inside the
        recurrence.  Supports ``coef=`` or the stacked moments (no
        ``consume``).  Returns a global array sharded on the k axis
        (axis 1 with ``coef``, else axis 1 of the stacked ``(n, nk, …)``).
        ``S`` / ``coef`` are process-local full arrays (every process holds
        them) or global arrays already sharded on this mesh.  None (default):
        the single-device kernel, bit-identical to the pre-mesh code.

    k_block, vector_batch : memory knobs — k′ rows per chunk of an in-kernel
        ``lax.map`` (per device on a mesh) and vectors per chunk of the H apply
        (FFT working set).  None: planned from XLA's memory analysis of the
        compiled kernel against ``memory_budget`` bytes (default 80 % of the
        free device pool; 60 % on a mesh, agreed across processes); the whole
        output must fit (it is returned) — the plan refuses
        (``GATE high_band_memory``) when it alone does not, and the caller
        must then stream k′ subsets or τ rows.  Without memory statistics
        (CPU): no chunking.  Not with ``consume``.
    source_axes : mesh only — ``"auto"`` (default), a tuple of mesh axis names
        or ``()``: the source axis is sharded over these axes and the k′ rows
        over the others.  Gram moments then gather the ket side over
        ``source_axes`` once per recurrence step (``lax.all_gather``) and the
        output is the row panel ``(…, n_src_local, n_src)`` sharded on axis 2.
        ``"auto"`` picks the split with the least row padding (rows only
        when ``nk`` fills the devices).

    ``ctx['cheb_adaptive']`` (deck key ``high_band_cheb_adaptive``, 0 = off): with
    ``coef=`` on one device, the a-posteriori stop of
    :func:`solvers.high_band_resolvent.chebyshev_moment_sum` (window W): the
    recurrence of a row chunk ends once the coefficient-weighted remainder,
    with the measured moment decay, is below the planner's own truncation
    level; the stop degree is logged.  Mesh calls run the fixed degree.

    ``ctx['h_precision']`` (``fp64`` default | ``fp32``; deck key
    ``high_band_h_precision``): the Chebyshev route applies H in single
    precision (vectors and operands cast per application, result promoted;
    recurrence, lift, projector and inner products FP64).  The dense route
    ignores it.

    backend : ``None`` (the context's ``spectral_backend``), ``"auto"``,
        ``"dense"`` or ``"chebyshev"`` (:func:`spectral_backend`).  Dense: the
        same sums from the exact eigenpairs of the dense H_lift,k' — the
        series ``Σ_ℓ coef_ℓ T_ℓ`` evaluated at the eigenvalues, no H
        applications (module section "Dense spectral backend"); every form
        above is served (``consume``/per-source tables on one device); the
        k' rows of a mesh are sharded over all its devices (``source_axes``,
        ``k_block``, ``vector_batch`` are Chebyshev-only knobs and ignored).

    ``μ_0 = (QS)^†(QS)`` is the ``⟨s|Q|s⟩`` of the static-limit complement.
    """
    arr = ctx["arr"]
    if spectral_backend(ctx, backend) == "dense":
        return _dense_moments(ctx, S, n_moments=n_moments, coef=coef, gram=gram,
                              consume=consume, init=init, mesh=mesh,
                              memory_budget=memory_budget)
    if ctx.get("sharded"):
        _check_ctx_mesh(ctx, mesh)
    if consume is not None and k_block:
        raise ValueError("k_block chunks the rows; a consume hook carries across them — "
                         "pass coef= instead")
    if mesh is not None and mesh.devices.size > 1:
        return _moments_high_mesh(ctx, S, coef=coef, n_moments=n_moments, gram=gram,
                                  consume=consume, mesh=mesh, k_block=k_block,
                                  vector_batch=vector_batch, memory_budget=memory_budget,
                                  source_axes=source_axes)
    S = jnp.asarray(S, jnp.complex128)
    if coef is not None:
        coef = jnp.asarray(coef)
        n_moments = int(coef.shape[-1])
    elif n_moments is None:
        raise ValueError("give n_moments (with consume/init) or coef")
    vb = ctx["vector_batch"] if vector_batch is None else int(vector_batch)
    budget = _device_budget(memory_budget)
    args = (S, coef, init, _h_args(arr), arr["psi_L"], arr["e_L"], arr["lam_star"],
            arr["a"], arr["b"])
    adaptive = int(ctx.get("cheb_adaptive") or 0) if coef is not None else 0
    static = dict(sphere_tx=ctx["sphere_tx"], gram=bool(gram), n_moments=int(n_moments),
                  consume=consume, h_precision=_h_precision(ctx), adaptive=adaptive)
    if consume is not None or (budget is None and not k_block):
        out = _moments_high_jit(*args, vector_batch=vb, k_block=k_block, **static)
        if adaptive:
            _report_adaptive(out, int(S.shape[1]), int(S.shape[0]))
        return out
    rows = int(S.shape[0])
    out_bytes = _moments_out_bytes(S, coef, n_moments, gram, rows)
    key = ("single", tuple(S.shape), None if coef is None else tuple(coef.shape),
           bool(gram), int(n_moments), _h_precision(ctx), adaptive)

    def build(kb, vb_):
        return _moments_high_jit.lower(*args, vector_batch=vb_, k_block=kb,
                                       **static).compile()
    _, _, compiled, _ = _moments_plan(ctx, key, build, rows, int(S.shape[1]), budget,
                                      k_block, vb, out_bytes)
    out = compiled(*args)
    if adaptive:
        _report_adaptive(out, int(S.shape[1]), rows)
    return out


def _h_precision(ctx):
    p = str(ctx.get("h_precision") or "fp64").strip().lower()
    if p not in H_PRECISIONS:
        raise ValueError(f"GATE high_band_h_precision_value: got {p!r}; want one of {H_PRECISIONS}")
    return p


def _moments_out_bytes(S, coef, n_moments, gram, rows):
    n_src = int(S.shape[1])
    lead = int(coef.shape[0]) if coef is not None else int(n_moments)
    return 16.0 * lead * rows * n_src * (n_src if gram else 1)


def _moments_plan(ctx, key, build, rows, n_src, budget, k_block, vb, out_bytes):
    """``(k_block, vector_batch, compiled, need)`` whose compiled footprint fits ``budget``.

    Shrinks the row chunk first, then the H-apply vector chunk; the returned
    output itself is a floor (refused when it alone exceeds the budget)."""
    cache = ctx.setdefault("_mom_exec", {})
    bkey = None if budget is None else round(budget / 2 ** 20)
    pk = key + (bkey, k_block, vb)
    plans = ctx.setdefault("_mom_plans", {})
    if budget is not None and out_bytes > budget:
        raise ValueError(
            f"GATE high_band_memory: the moments output alone is {out_bytes / 2**30:.3g} GiB "
            f"per device; want <= {budget / 2**30:.3g} GiB; fix: call with a subset of k' "
            "rows or of the coefficient rows (tau nodes) per pass, or more devices")

    def get(kb, vb_):
        k = key + (kb, vb_)
        if k not in cache:
            t0 = time.perf_counter()
            c = build(kb, vb_)
            cache[k] = (c, _compiled_need(c), time.perf_counter() - t0)
        return cache[k]
    if pk in plans:
        kb, vb_ = plans[pk]
        c, need, _ = get(kb, vb_)
        return kb, vb_, c, need
    kb = int(k_block) if k_block else rows
    vb_ = vb
    for _ in range(24):
        c, need, tc = get(kb, vb_)
        if budget is None or need is None or need <= budget:
            break
        frac = max(0.0, (budget - out_bytes)) / max(need - out_bytes, 1.0)
        if kb > 1 and not k_block:
            kb = max(1, min(kb - 1, int(kb * 0.9 * frac)))
        elif (vb_ or n_src) > 1:
            vb_ = max(1, (vb_ or n_src) // 2)
        else:
            raise ValueError(
                f"GATE high_band_memory: one k' row with one vector per chunk needs "
                f"{need / 2**30:.1f} GiB; want <= {budget / 2**30:.1f} GiB")
    else:
        raise ValueError("GATE high_band_memory: moments block search did not converge")
    log.info(f"  [high-band] moments kernel: k_block {kb}/{rows}, vector batch {vb_}, "
             f"compiled footprint {need / 2**30 if need else float('nan'):.1f} GiB "
             f"(output {out_bytes / 2**30:.2f} GiB, budget "
             f"{budget / 2**30 if budget else float('nan'):.1f} GiB), compile {tc:.1f} s")
    plans[pk] = (kb, vb_)
    return kb, vb_, c, need


# ═══════════════════════════════════════════════════════════════════════
#  Sphere ↔ grid and the source/density maps
# ═══════════════════════════════════════════════════════════════════════

def _sphere_to_r_core(X, Gx, Gy, Gz, mask, *, sphere_tx):
    """IFFT_ortho of per-k sphere vectors: (nk, *lead, ngk) → (nk, *lead, *grid)."""
    def one(x, gx, gy, gz, m):
        return sphere_tx.plan_to_rbox(norm="ortho")(
            sphere_tx.scatter_gvecs(x, gx, gy, gz, mask=m))
    return jax.vmap(one)(X, Gx, Gy, Gz, mask)


def _r_to_sphere_core(Xr, Gx, Gy, Gz, mask, *, sphere_tx):
    """FFT_ortho then gather on each k's sphere: (nk, *lead, *grid) → (nk, *lead, ngk)."""
    def one(x, gx, gy, gz, m):
        return sphere_tx.gather_gvecs(sphere_tx.plan_to_gsphere(norm="ortho")(x),
                                      gx, gy, gz, mask=m)
    return jax.vmap(one)(Xr, Gx, Gy, Gz, mask)


def _sphere_to_r(ctx, X):
    arr = ctx["arr"]
    f = jax.jit(functools.partial(_sphere_to_r_core, sphere_tx=ctx["sphere_tx"]))
    return f(X, arr["Gx"], arr["Gy"], arr["Gz"], arr["mask"])


def _umklapp_phase(G0, grid, sign):
    """exp(sign·2πi G0·r) on the grid r_j = j/N: (nk, 3) int → (nk, *grid)."""
    out = None
    for ax, n in enumerate(grid):
        ph = jnp.exp(sign * 2j * jnp.pi * G0[:, ax:ax + 1].astype(jnp.float64)
                     * jnp.arange(n, dtype=jnp.float64)[None, :] / n)
        shape = [G0.shape[0], 1, 1, 1]
        shape[1 + ax] = n
        ph = ph.reshape(shape)
        out = ph if out is None else out * ph
    return out


def _source_core(phi, u_src, G0t, rho_G, rho_mask_q, hsph, psi_L, *,
                 sphere_tx, rho_tx, grid):
    """D φ for every target k (target-major), before nothing else: Q applied.

    phi : (D, r); u_src : (nk, nocc, ns, *grid) = u at the source k of target j.
    Returns (nk, nocc, r, ns, ngk).
    """
    N = int(np.prod(grid))
    gx, gy, gz = rho_G[0], rho_G[1], rho_G[2]
    phi_cell = math.sqrt(N) * rho_tx.plan_to_rbox(norm="ortho")(
        rho_tx.scatter_gvecs(phi.T, gx, gy, gz, mask=rho_mask_q))      # (r, *grid)
    ph = _umklapp_phase(G0t, grid, +1)                                 # (nk, *grid)
    Gx, Gy, Gz, mask = hsph

    def per_k(u_k, ph_k, gxk, gyk, gzk, mk):
        prod = (u_k * ph_k)[:, None] * phi_cell[None, :, None]         # (nocc, r, ns, *grid)
        return sphere_tx.gather_gvecs(sphere_tx.plan_to_gsphere(norm="ortho")(prod),
                                      gxk, gyk, gzk, mask=mk)
    S = lax.map(lambda a: per_k(*a), (u_src, ph, Gx, Gy, Gz, mask))
    nk, nocc, r = S.shape[0], S.shape[1], S.shape[2]
    S = _project(S.reshape(nk, nocc * r, *S.shape[3:]), psi_L)
    return S.reshape(nk, nocc, r, *S.shape[2:])


def _density_core(X, u_src, G0t, rho_G, rho_mask_q, hsph, psi_L, *,
                  sphere_tx, rho_tx, grid):
    """D^† x summed over (k, v, s): X (nk, nocc, r, ns, ngk) → (D, r)."""
    N = int(np.prod(grid))
    nk, nocc, r = X.shape[0], X.shape[1], X.shape[2]
    X = _project(X.reshape(nk, nocc * r, *X.shape[3:]), psi_L).reshape(X.shape)
    ph = _umklapp_phase(G0t, grid, -1)
    Gx, Gy, Gz, mask = hsph

    def per_k(acc, a):
        x_k, u_k, ph_k, gxk, gyk, gzk, mk = a
        xr = sphere_tx.plan_to_rbox(norm="ortho")(
            sphere_tx.scatter_gvecs(x_k, gxk, gyk, gzk, mask=mk))      # (nocc, r, ns, *grid)
        return acc + jnp.einsum("vs...,vrs...->r...", jnp.conj(u_k) * ph_k, xr), None

    acc0 = jnp.zeros((r,) + tuple(grid), jnp.complex128)
    rho_r, _ = lax.scan(per_k, acc0, (X, u_src, ph, Gx, Gy, Gz, mask))
    gx, gy, gz = rho_G[0], rho_G[1], rho_G[2]
    rho = math.sqrt(N) * rho_tx.gather_gvecs(rho_tx.plan_to_gsphere(norm="ortho")(rho_r),
                                             gx, gy, gz, mask=rho_mask_q)  # (r, D)
    return rho.T


def _q_operands(ctx, iq):
    arr = ctx["arr"]
    kmq = arr["kmq"][iq]
    return dict(u_src=arr["u_occ_r"][kmq], e_src=arr["e_occ"][kmq],
                kbar2=arr["kbar2"][kmq], G0t=arr["G0t"][iq],
                rho_G=arr["rho_G"][iq], rho_mask_q=arr["rho_mask"][iq],
                hsph=(arr["Gx"], arr["Gy"], arr["Gz"], arr["mask"]))


def source_map(ctx, iq, phi):
    """D φ = Q_{k+q}[ψ_vk φ] for every (target k', v): ``phi`` (D, r) → (nk, nocc, r, ns, ngkmax).

    Row j is the target k' = k+q of source k = ``ctx['arr']['kmq'][iq, j]``,
    on H_{k'}'s sphere.  Complex-linear in ``phi``."""
    o = _q_operands(ctx, iq)
    f = jax.jit(functools.partial(_source_core, sphere_tx=ctx["sphere_tx"],
                                  rho_tx=ctx["rho_tx"], grid=ctx["grid"]))
    return f(jnp.asarray(phi, jnp.complex128), o["u_src"], o["G0t"], o["rho_G"],
             o["rho_mask_q"], o["hsph"], ctx["arr"]["psi_L"])


def density_map(ctx, iq, X):
    """D^† X summed over (k, v, spin): (nk, nocc, r, ns, ngkmax) → (D, r); the adjoint of :func:`source_map`."""
    o = _q_operands(ctx, iq)
    f = jax.jit(functools.partial(_density_core, sphere_tx=ctx["sphere_tx"],
                                  rho_tx=ctx["rho_tx"], grid=ctx["grid"]))
    return f(jnp.asarray(X, jnp.complex128), o["u_src"], o["G0t"], o["rho_G"],
             o["rho_mask_q"], o["hsph"], ctx["arr"]["psi_L"])


# ═══════════════════════════════════════════════════════════════════════
#  χ_H(q, z) φ
# ═══════════════════════════════════════════════════════════════════════

def _resolvent_chebyshev(S, coef, a, b, hargs, psi_L, e_L, lam_star, *, sphere_tx,
                         vector_batch):
    nk, nocc, r = S.shape[:3]

    def apply_lift(X):
        Xf = X.reshape(nk, nocc * r, *X.shape[3:])
        HX = _h_stack(Xf, *hargs, sphere_tx=sphere_tx, vector_batch=vector_batch)
        return _lift(Xf, HX, psi_L, e_L, lam_star).reshape(X.shape)

    return chebyshev_apply(apply_lift, S, a, b, coef[None])[0]


def _delta_op(hargs, psi_L, e_L, lam_star, e_src, shape, *, sphere_tx, vector_batch):
    nk, nocc, r = shape[:3]

    def op(X):
        Xf = X.reshape(nk, nocc * r, *X.shape[3:])
        HX = _h_stack(Xf, *hargs, sphere_tx=sphere_tx, vector_batch=vector_batch)
        return (_lift(Xf, HX, psi_L, e_L, lam_star).reshape(X.shape)
                - e_src[:, :, None, None, None] * X)
    return op


def _tpa(T, kbar2):
    """TPA weights (nk, nocc, 1, 1, ngk) from target T (nk, ngk) and source K̄² (nk, nocc)."""
    x = T[:, None, None, None, :] / jnp.where(kbar2 > 0, kbar2, 1.0)[:, :, None, None, None]
    num = 27.0 + x * (18.0 + x * (12.0 + x * 8.0))
    return num / (num + 16.0 * x ** 4)


def _chi_core(phi, coef, a, b, ops, hargs, psi_L, e_L, lam_star, *, sphere_tx, rho_tx,
              grid, vector_batch, backend, z, tol, maxiter, prefactor, reduce_axes=None):
    """χ_H block on the rows (target k') present; ``reduce_axes``: the mesh axes
    the rows are sharded over (inside ``shard_map``) — the density is summed over
    them (one ordered psum) and the solver report reduced to replicated scalars."""
    kw = dict(sphere_tx=sphere_tx, rho_tx=rho_tx, grid=grid)
    S = _source_core(phi, ops["u_src"], ops["G0t"], ops["rho_G"], ops["rho_mask_q"],
                     ops["hsph"], psi_L, **kw)
    info = {}
    if backend == "chebyshev":
        X = _resolvent_chebyshev(S, coef, a, b, hargs, psi_L, e_L, lam_star,
                                 sphere_tx=sphere_tx, vector_batch=vector_batch)
    elif backend == "dense":
        X = _dense_resolvent(S, coef, ops["e_src"], z)       # coef = cached (w, U, valid)
    else:
        op = _delta_op(hargs, psi_L, e_L, lam_star, ops["e_src"], S.shape,
                       sphere_tx=sphere_tx, vector_batch=vector_batch)
        w = _tpa(hargs[0], ops["kbar2"]).astype(jnp.complex128)
        M = lambda v: w * v
        if z == 0:
            x, info = projected_pcg(op, S, M, tol=tol, maxiter=maxiter, ncol_axes=3)
            X = 2.0 * x
        elif backend == "cg":
            xs, info = multishift_cg(op, S, [-z, z], tol=tol, maxiter=maxiter, ncol_axes=3)
            X = xs[0] + xs[1]
        else:
            # shifted kinetic diagonal 1/(T_G + a_k' − ε_v ∓ z): half the applies of TPA here
            dg = (hargs[0][:, None, None, None, :]
                  + (a[:, None] - ops["e_src"])[:, :, None, None, None]).astype(jnp.complex128)
            xm, im = shifted_solve(op, S, -z, lambda v: v / (dg - z), tol=tol,
                                   maxiter=maxiter, ncol_axes=3)
            xp, ip = shifted_solve(op, S, z, lambda v: v / (dg + z), tol=tol,
                                   maxiter=maxiter, ncol_axes=3)
            X = xm + xp
            info = {k: jnp.stack([im[k], ip[k]]) for k in im}
    rho = _density_core(X, ops["u_src"], ops["G0t"], ops["rho_G"], ops["rho_mask_q"],
                        ops["hsph"], psi_L, **kw)
    if reduce_axes is None:
        return prefactor * rho, info
    import lxkit
    rho = lxkit.ordered_psum(prefactor * rho, reduce_axes)
    if info:
        info = dict(
            iterations=lax.pmax(jnp.max(info["iterations"]), reduce_axes),
            relative_residual=lax.pmax(jnp.max(info["relative_residual"]), reduce_axes),
            residual=lax.pmax(jnp.max(info["residual"]), reduce_axes),
            converged=lax.pmin(jnp.min(info["converged"].astype(jnp.int32)), reduce_axes))
    return rho, info


_chi_jit = jax.jit(_chi_core, static_argnames=(
    "sphere_tx", "rho_tx", "grid", "vector_batch", "backend", "z", "tol", "maxiter",
    "prefactor"))


def plan_chi_chebyshev(ctx, iq, z, *, rtol=1e-10, degree_limit=5000):
    """Host plan of the paired-resolvent coefficients for (q, z).

    Returns ``(coef (nk, nocc, p+1), tail (nk, nocc), degree)``: rows are
    target-major sources (target k' = k+q, source energy ε_vk), interval
    ``[a_{k'}, b_{k'}]``; ``rtol`` is relative to min|kernel| on the interval
    (the handoff §7 positivity certificate)."""
    nk = ctx["nk"]
    kmq = np.asarray(_host(ctx, "kmq")[iq])
    e_src = np.asarray(_host(ctx, "e_occ"))[:nk][kmq]
    a = np.asarray(_host(ctx, "a"))[:nk, None]
    b = np.asarray(_host(ctx, "b"))[:nk, None]
    coef, tail = paired_resolvent_chebyshev_coefficients(
        a, b, e_src, complex(z), rtol=rtol, degree_limit=degree_limit)
    return coef, tail, int(coef.shape[-1] - 1)


# ═══════════════════════════════════════════════════════════════════════
#  Multi-device paths: the target-k axis sharded over every mesh device
# ═══════════════════════════════════════════════════════════════════════
#
# Both kernels act row by row on a stack of target k' (moments: the sources'
# own k'; χ_H: k' = k + q).  The mesh paths shard that row axis over ALL mesh
# devices (flattened ('x', 'y')), padding it to a multiple of the device count;
# each row's H operands (T, G, Z, mask, Ψ_L, E_L, λ*, a, b) travel with it,
# V_scf and the nonlocal coupling are replicated.  The recurrence / Krylov
# loops are row-local: no collective inside.  χ_H closes with ONE ordered psum
# of the (D, fb) density per field block (+ pmax/pmin of four solver
# scalars).  The single-device kernels are untouched.

_ROW_KEYS = ("T", "Gx", "Gy", "Gz", "Z", "mask", "psi_L", "e_L", "lam_star", "a", "b")


def _mesh_axes(mesh):
    return tuple(mesh.axis_names), int(mesh.devices.size)


def _mesh_put(x, mesh, spec):
    """A global array on ``mesh`` with ``spec`` from a process-local full array."""
    from jax.sharding import NamedSharding
    sh = NamedSharding(mesh, spec)
    if isinstance(x, jax.Array) and x.sharding == sh:
        return x
    xh = np.asarray(x)
    return jax.make_array_from_callback(xh.shape, sh, lambda idx: xh[idx])


def _pad_axis(x, n, axis=0, zero=False):
    """Pad ``axis`` to length ``n`` with zeros or copies of entry 0 (valid operands)."""
    x = np.asarray(x)
    m = x.shape[axis]
    if m == n:
        return x
    if zero:
        shape = list(x.shape)
        shape[axis] = n - m
        pad = np.zeros(shape, x.dtype)
    else:
        pad = np.repeat(np.take(x, [0], axis=axis), n - m, axis=axis)
    return np.concatenate([x, pad], axis=axis)


def _mesh_operands(ctx, mesh):
    """``(nk_pad, rows, rep)``: per-k operands row-sharded, V_scf / coupling replicated."""
    from jax.sharding import PartitionSpec as P
    if ctx.get("sharded"):
        _check_ctx_mesh(ctx, mesh)
        arr = ctx["arr"]
        return (ctx["nk_pad"], {k: arr[k] for k in _ROW_KEYS},
                dict(V_scf=arr["V_scf"], vnl_E=arr["vnl_E"]))
    cache = ctx.setdefault("_mesh_ops", {})
    if mesh in cache:
        return cache[mesh]
    axes, nd = _mesh_axes(mesh)
    nkp = -(-ctx["nk"] // nd) * nd
    arr = ctx["arr"]
    rows = {k: _mesh_put(_pad_axis(arr[k], nkp), mesh, P(axes)) for k in _ROW_KEYS}
    rep = dict(V_scf=_mesh_put(arr["V_scf"], mesh, P()),
               vnl_E=jax.tree_util.tree_map(lambda v: _mesh_put(v, mesh, P()),
                                            arr["vnl_E"]))
    cache[mesh] = (nkp, rows, rep)
    return cache[mesh]


def _mesh_hargs(rows, rep):
    return (rows["T"], rows["Gx"], rows["Gy"], rows["Gz"], rows["Z"], rows["mask"],
            rep["V_scf"], rep["vnl_E"])


def _mesh_specs(mesh, e_treedef):
    from jax.sharding import PartitionSpec as P
    axes, _ = _mesh_axes(mesh)
    K, R = P(axes), P()
    E = jax.tree_util.tree_unflatten(e_treedef, [R] * e_treedef.num_leaves)
    return axes, K, R, (K, K, K, K, K, K, R, E)


@functools.lru_cache(maxsize=None)
def _moments_mesh_fn(mesh, sphere_tx, vector_batch, gram, n_moments, coef_mode, e_treedef,
                     k_block=None, row_axes=None, src_axes=(), h_precision="fp64"):
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    axes, _, R, _ = _mesh_specs(mesh, e_treedef)
    row_axes = axes if row_axes is None else tuple(row_axes)
    src_axes = tuple(src_axes)
    K = P(row_axes if row_axes else None)
    E = jax.tree_util.tree_unflatten(e_treedef, [R] * e_treedef.num_leaves)
    hspec = (K, K, K, K, K, K, R, E)
    S_spec = P(row_axes if row_axes else None, src_axes) if src_axes else K
    coef_spec = P(None, row_axes if row_axes else None) if coef_mode == "rows" else R
    out_spec = (P(None, row_axes if row_axes else None, src_axes) if src_axes
                else P(None, row_axes if row_axes else None))
    ket_gather = ((lambda v: lax.all_gather(v, src_axes, axis=1, tiled=True))
                  if (gram and src_axes) else None)

    def body(S, coef, hargs, psi_L, e_L, lam_star, a, b):
        return _moments_high_core(S, coef if coef_mode else None, None, hargs, psi_L, e_L,
                                  lam_star, a, b, sphere_tx=sphere_tx,
                                  vector_batch=vector_batch, gram=gram,
                                  n_moments=n_moments, consume=None, k_block=k_block,
                                  ket_gather=ket_gather, h_precision=h_precision)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(S_spec, coef_spec, hspec, K, K, K, K, K),
                             out_specs=out_spec, check_vma=False))


def _split_axes(mesh, nk, source_axes):
    """``(row_axes, src_axes)`` for the moments kernel (see chebyshev_moments_high)."""
    names = tuple(mesh.axis_names)
    shape = dict(zip(names, mesh.devices.shape))
    if source_axes != "auto":
        src = tuple(source_axes or ())
        return tuple(a for a in names if a not in src), src
    # fewest source devices first (each costs a ket all-gather per step); take the
    # first split whose row padding wastes < 10 %, else the least-padded one
    best = None
    options = [(names, ())] + [(tuple(a for a in names if a not in (s,)), (s,))
                               for s in names[::-1]] + [((), names)]
    for rows, src in options:
        n_row = int(np.prod([shape[a] for a in rows])) if rows else 1
        eff = nk / (-(-nk // n_row) * n_row)
        if eff >= 0.9:
            return rows, src
        if best is None or eff > best[0] + 1e-12:
            best = (eff, rows, src)
    return best[1], best[2]


def _row_operands(ctx, mesh, row_axes):
    """Per-k operands sharded on ``row_axes`` only (replicated over the rest)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    axes, nd = _mesh_axes(mesh)
    if tuple(row_axes) == axes:
        return _mesh_operands(ctx, mesh)
    cache = ctx.setdefault("_row_ops", {})
    key = (mesh, tuple(row_axes))
    if key in cache:
        return cache[key]
    spec = P(tuple(row_axes) if row_axes else None)
    if ctx.get("sharded"):
        nkp, rows, rep = _mesh_operands(ctx, mesh)
        sh = NamedSharding(mesh, spec)
        rows = {k: jax.jit(lambda x: x, out_shardings=sh)(v) for k, v in rows.items()}
    else:
        n_row = int(np.prod([dict(zip(mesh.axis_names, mesh.devices.shape))[a]
                             for a in row_axes])) if row_axes else 1
        nkp = -(-ctx["nk"] // n_row) * n_row
        arr = ctx["arr"]
        rows = {k: _mesh_put(_pad_axis(arr[k], nkp), mesh, spec) for k in _ROW_KEYS}
        rep = _mesh_operands(ctx, mesh)[2]
    cache[key] = (nkp, rows, rep)
    return cache[key]


def _moments_high_mesh(ctx, S, *, coef, n_moments, gram, consume, mesh, k_block=None,
                       vector_batch=None, memory_budget=None, source_axes="auto"):
    from jax.sharding import NamedSharding, PartitionSpec as P
    if consume is not None:
        raise ValueError("chebyshev_moments_high(mesh=...): pass coef= (or neither, for "
                         "the stacked moments); a consume hook is not sharded")
    nk = ctx["nk"]
    row_axes, src_axes = _split_axes(mesh, nk, source_axes)
    nkp, rows, rep = _row_operands(ctx, mesh, row_axes)
    shape = dict(zip(mesh.axis_names, mesh.devices.shape))
    n_src_dev = int(np.prod([shape[a] for a in src_axes])) if src_axes else 1
    n_row_dev = int(np.prod([shape[a] for a in row_axes])) if row_axes else 1
    rspec = row_axes if row_axes else None
    S_spec = P(rspec, src_axes) if src_axes else P(rspec)
    if isinstance(S, jax.Array) and not S.is_fully_addressable:
        S_g = S                                   # already a global array on this mesh
        n_src = int(S.shape[1])
    else:
        Sh = np.asarray(S, np.complex128)
        n_src = int(Sh.shape[1])
        nsp = -(-n_src // n_src_dev) * n_src_dev
        Sh = _pad_axis(_pad_axis(Sh, nkp, zero=True), nsp, axis=1, zero=True)
        S_g = _mesh_put(Sh, mesh, S_spec)
    if coef is not None:
        c = np.asarray(coef)
        n_moments = int(c.shape[-1])
        if c.ndim >= 3 and c.shape[1] == nk:
            if src_axes and c.ndim > 3:
                raise ValueError("per-element coefficient tables are not source-sharded; "
                                 "pass source_axes=()")
            mode = "rows"
            coef_g = _mesh_put(_pad_axis(c, nkp, axis=1, zero=True), mesh, P(None, rspec))
        elif c.ndim == 2:
            mode = "shared"
            coef_g = _mesh_put(c, mesh, P())
        else:
            raise ValueError(f"coef of shape {c.shape}: want (n_acc, p+1) or (n_acc, nk={nk}, "
                             "…, p+1) on the mesh path")
    elif n_moments is None:
        raise ValueError("give n_moments or coef")
    else:
        mode = None
        coef_g = _mesh_put(np.zeros((1,)), mesh, P())
    vb = ctx["vector_batch"] if vector_batch is None else int(vector_batch)
    treedef = jax.tree_util.tree_structure(rep["vnl_E"])
    args = (S_g, coef_g, _mesh_hargs(rows, rep), rows["psi_L"], rows["e_L"],
            rows["lam_star"], rows["a"], rows["b"])

    def build(kb, vb_):
        fn = _moments_mesh_fn(mesh, ctx["sphere_tx"], vb_, bool(gram), int(n_moments), mode,
                              treedef, kb, row_axes, src_axes, _h_precision(ctx))
        return fn.lower(*args).compile()
    budget = _device_budget(memory_budget, mesh)
    rows_dev = nkp // n_row_dev
    src_dev = int(S_g.shape[1]) // n_src_dev
    lead = int(coef_g.shape[0]) if mode else int(n_moments)
    out_bytes = 16.0 * lead * rows_dev * src_dev * (int(S_g.shape[1]) if gram else 1)
    key = ("mesh", mesh, row_axes, src_axes, tuple(S_g.shape), tuple(coef_g.shape),
           bool(gram), int(n_moments), _h_precision(ctx))
    if budget is None and not k_block:
        fn = _moments_mesh_fn(mesh, ctx["sphere_tx"], vb, bool(gram), int(n_moments), mode,
                              treedef, None, row_axes, src_axes, _h_precision(ctx))
        out = fn(*args)
    else:
        _, _, compiled, _ = _moments_plan(ctx, key, build, rows_dev, src_dev, budget,
                                          k_block, vb, out_bytes)
        out = compiled(*args)
    if nkp != nk:
        out = out[:, :nk]
    if int(S_g.shape[1]) != n_src:
        out = out[:, :, :n_src, :n_src] if gram else out[:, :, :n_src]
    return out


@functools.lru_cache(maxsize=None)
def _chi_mesh_fn(mesh, sphere_tx, rho_tx, grid, vector_batch, backend, z, tol, maxiter,
                 prefactor, e_treedef):
    from jax import shard_map
    axes, K, R, hspec = _mesh_specs(mesh, e_treedef)
    ops_spec = dict(u_src=K, e_src=K, kbar2=K, G0t=K, rho_G=R, rho_mask_q=R,
                    hsph=(K, K, K, K))
    coef_spec = K if backend in ("chebyshev", "dense") else R

    def body(phi, coef, a, b, ops, hargs, psi_L, e_L, lam_star):
        return _chi_core(phi, coef, a, b, ops, hargs, psi_L, e_L, lam_star,
                         sphere_tx=sphere_tx, rho_tx=rho_tx, grid=grid,
                         vector_batch=vector_batch, backend=backend, z=z, tol=tol,
                         maxiter=maxiter, prefactor=prefactor, reduce_axes=axes)
    return jax.jit(shard_map(body, mesh=mesh,
                             in_specs=(R, coef_spec, K, K, ops_spec, hspec, K, K, K),
                             out_specs=(R, R), check_vma=False))


def _chi_mesh_args(ctx, iq, coef, mesh):
    """Row-sharded χ_H operands for wedge q ``iq`` (the last q is cached: u_src is big)."""
    from jax.sharding import PartitionSpec as P
    axes, _ = _mesh_axes(mesh)
    nkp, rows, rep = _mesh_operands(ctx, mesh)
    cache = ctx.setdefault("_mesh_q", {})
    if (mesh, iq) not in cache and ctx.get("sharded"):
        cache.clear()
        cache[(mesh, iq)] = _chi_sharded_q_operands(ctx, iq, mesh, rows)
    if (mesh, iq) not in cache:
        o = _q_operands(ctx, iq)
        K = P(axes)
        ops = dict(u_src=_mesh_put(_pad_axis(o["u_src"], nkp, zero=True), mesh, K),
                   e_src=_mesh_put(_pad_axis(o["e_src"], nkp, zero=True), mesh, K),
                   kbar2=_mesh_put(_pad_axis(o["kbar2"], nkp), mesh, K),
                   G0t=_mesh_put(_pad_axis(o["G0t"], nkp, zero=True), mesh, K),
                   rho_G=_mesh_put(o["rho_G"], mesh, P()),
                   rho_mask_q=_mesh_put(o["rho_mask_q"], mesh, P()),
                   hsph=(rows["Gx"], rows["Gy"], rows["Gz"], rows["mask"]))
        cache.clear()
        cache[(mesh, iq)] = ops
    ops = cache[(mesh, iq)]
    c = np.asarray(coef)
    coef_g = (_mesh_put(_pad_axis(c, nkp, zero=True), mesh, P(axes)) if c.ndim == 3
              and c.shape[0] == ctx["nk"] and c.shape[-1] > 1 else _mesh_put(c, mesh, P()))
    return (None, coef_g, rows["a"], rows["b"], ops, _mesh_hargs(rows, rep), rows["psi_L"],
            rows["e_L"], rows["lam_star"])


def _host(ctx, key):
    """A small per-k / per-q table on the host (sharded ctx: ``ctx['host']``)."""
    if ctx.get("sharded"):
        return ctx["host"][key]
    return np.asarray(ctx["arr"][key])


def _check_ctx_mesh(ctx, mesh):
    if mesh is None or mesh != ctx["mesh"]:
        raise ValueError(_REFUSE + "this context is sharded over its build mesh; pass that "
                         "mesh (mesh=ctx['mesh']) — the single-device kernels need a whole "
                         "context")


@functools.lru_cache(maxsize=None)
def _permute_rows_fn(mesh):
    """Rows of a row-sharded array reordered by a replicated source map, ring-wise
    (``lxkit.permute_rows_local``: only local banks are ever held)."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    import lxkit
    axes, nd = _mesh_axes(mesh)

    def body(local, src):
        return lxkit.permute_rows_local(local[None], src[None], mesh_axis=axes, parts=nd,
                                        is_local=False)[0]
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(P(axes), P()), out_specs=P(axes),
                             check_vma=False))


def _chi_sharded_q_operands(ctx, iq, mesh, rows):
    """χ_H operands for q from a SHARDED context: u_src = u_occ_r[k − q] moved between
    devices by the ring permutation; the small tables come from the host copies."""
    from jax.sharding import PartitionSpec as P
    axes, nd = _mesh_axes(mesh)
    nk, nkp = ctx["nk"], ctx["nk_pad"]
    h = ctx["host"]
    kmq = np.concatenate([np.asarray(h["kmq"][iq]), np.arange(nk, nkp)]).astype(np.int32)
    u_src = _permute_rows_fn(mesh)(ctx["arr"]["u_occ_r"],
                                   _mesh_put(kmq, mesh, P()))
    K = P(axes)
    G0t = _pad_axis(np.asarray(h["G0t"][iq]), nkp, zero=True)
    return dict(u_src=u_src,
                e_src=_mesh_put(np.asarray(h["e_occ"])[kmq], mesh, K),
                kbar2=_mesh_put(np.asarray(h["kbar2"])[kmq], mesh, K),
                G0t=_mesh_put(G0t, mesh, K),
                rho_G=_mesh_put(np.asarray(h["rho_G"][iq]), mesh, P()),
                rho_mask_q=_mesh_put(np.asarray(h["rho_mask"][iq]), mesh, P()),
                hsph=(rows["Gx"], rows["Gy"], rows["Gz"], rows["mask"]))


_SOLVER_VECTORS = {("dense", False): 4, ("dense", True): 4,
                   ("chebyshev", False): 5, ("chebyshev", True): 5, ("cg", False): 7,
                   ("cg", True): 11, ("bicgstab", False): 7, ("bicgstab", True): 12}


def _device_budget(memory_budget, mesh=None):
    """Bytes a χ_H block may use per device: ``memory_budget`` or 80 % (60 % on a
    mesh) of the smallest free pool among the (local) devices used.

    The mesh fraction is lower because an allocation failure on ONE device
    leaves the others waiting in the density psum (a hang, not an error):
    measured 2026-12-11, MoS2 2-GPU χ_H(2i) at 80 % failed a 26.5 GiB temp
    allocation on device 1 under on-demand allocation and stalled device 0 in
    the NCCL rendezvous.  None when the backend reports no memory statistics
    (CPU): no blocking."""
    if memory_budget is not None:
        return float(memory_budget)
    devs = ([d for d in mesh.devices.flat if d.process_index == jax.process_index()]
            if mesh is not None else jax.local_devices()[:1])
    free = []
    for d in devs:
        try:
            st = d.memory_stats()
        except Exception:                                 # noqa: BLE001
            st = None
        if not st or "bytes_limit" not in st:
            return None
        free.append(float(st["bytes_limit"] - st.get("bytes_in_use", 0)))
    if not free:
        return None
    budget = (0.8 if mesh is None else 0.6) * min(free)
    if mesh is not None and jax.process_count() > 1:
        # every process must compile the SAME program: agree on the smallest budget
        from common.collectives import all_gather_processes
        budget = float(np.min(all_gather_processes(np.array([budget]))))
    return budget


def _guess_field_block(ctx, backend, z, budget, rows=None):
    """First guess of fields per block from a per-field byte model (verified by XLA)."""
    nsrc = (ctx["nk"] if rows is None else rows) * ctx["n_occ"]
    nv = _SOLVER_VECTORS[(backend, z != 0)]
    per_field = 16.0 * nsrc * ctx["ns"] * (nv * ctx["ngkmax"] + 3 * ctx["N"])
    return max(1, int(budget // per_field))


def _compiled_need(compiled):
    try:
        ma = compiled.memory_analysis()
        return float(ma.temp_size_in_bytes + ma.output_size_in_bytes)
    except Exception:                                     # noqa: BLE001
        return None


def _chi_executable(ctx, args, *, backend, z, tol, maxiter, fb, vb, prefactor, mesh=None):
    """AOT-compiled χ_H kernel for a (D, fb) field block, cached on the context
    (``_chi_jit``, or the row-sharded ``shard_map`` kernel on ``mesh``)."""
    cache = ctx.setdefault("_chi_exec", {})
    key = (backend, z, tol, maxiter, fb, vb, _shape_key(args[1]), mesh)
    if key not in cache:
        t0 = time.perf_counter()
        if mesh is None:
            spec = jax.ShapeDtypeStruct((ctx["D"], fb), jnp.complex128)
            compiled = _chi_jit.lower(
                spec, *args[1:], sphere_tx=ctx["sphere_tx"], rho_tx=ctx["rho_tx"],
                grid=ctx["grid"], vector_batch=vb, backend=backend, z=z, tol=tol,
                maxiter=maxiter, prefactor=prefactor).compile()
        else:
            from jax.sharding import NamedSharding, PartitionSpec as P
            spec = jax.ShapeDtypeStruct((ctx["D"], fb), jnp.complex128,
                                        sharding=NamedSharding(mesh, P()))
            fn = _chi_mesh_fn(mesh, ctx["sphere_tx"], ctx["rho_tx"], ctx["grid"], vb,
                              backend, z, tol, maxiter, prefactor,
                              jax.tree_util.tree_structure(args[5][7]))
            compiled = fn.lower(spec, *args[1:]).compile()
        cache[key] = (compiled, _compiled_need(compiled), time.perf_counter() - t0)
    return cache[key]


def _call_block(r, fb):
    """Balanced block for an r-field call under the plan's cap ``fb``.

    ``ceil(r / ceil(r / fb))``: at most ``nblk − 1`` zero-padded columns
    (fixed-shape blocks of the cap would pad up to ``fb − 1``, 12 % of the
    work at r = 537, fb = 67).  Distinct r map to a handful of block sizes;
    each compiles once (≈1 s with the persistent cache) and is reused."""
    nblk = -(-r // fb)
    return -(-r // nblk)


def _chi_plan(ctx, args, r, *, backend, z, tol, maxiter, field_block, memory_budget,
              prefactor, mesh=None):
    """(field block, executable) whose compiled footprint fits the device budget.

    The block CAP is chosen once per (backend, z, tol) from XLA's own memory
    analysis of the compiled kernel (temp + output bytes) at the cap against
    the free device pool, and reused for every q (operand shapes are
    q-independent); a call then runs balanced blocks <= the cap
    (:func:`_call_block`).  Shrinks the field block, then the H-apply vector
    chunk (``vector_batch``), until the kernel fits; refuses when one field
    with one vector per k does not."""
    budget = _device_budget(memory_budget, mesh)
    xkw = dict(backend=backend, z=z, tol=tol, maxiter=maxiter, prefactor=prefactor,
               mesh=mesh)
    if budget is None and not field_block:                  # no memory statistics (CPU)
        compiled, need, _ = _chi_executable(ctx, args, fb=r, vb=ctx["vector_batch"], **xkw)
        return r, ctx["vector_batch"], compiled, need
    rows = None if mesh is None else _mesh_operands(ctx, mesh)[0] // _mesh_axes(mesh)[1]
    plans = ctx.setdefault("_chi_plans", {})
    pkey = (backend, z, tol, maxiter, field_block, None if budget is None else
            round(budget / 2 ** 30), _shape_key(args[1]), mesh)
    if pkey in plans:
        fb, vb = plans[pkey]
    else:
        vb = ctx["vector_batch"]
        fb = (int(field_block) if field_block
              else _guess_field_block(ctx, backend, z, budget, rows))
        for _ in range(12):
            # test the cap itself: every later call's block is <= fb
            compiled, need, tc = _chi_executable(ctx, args, fb=fb, vb=vb, **xkw)
            if budget is None or need is None or need <= budget:
                break
            if fb > 1:
                fb = max(1, min(fb - 1, int(fb * 0.9 * budget / need)))
            else:
                per_k = ctx["n_occ"]
                cur = per_k if vb is None else vb
                if cur <= 1:
                    raise ValueError(
                        f"GATE high_band_memory: one field with one vector per k needs "
                        f"{need / 2**30:.1f} GiB; want <= {budget / 2**30:.1f} GiB of free "
                        "device memory; fix: fewer k points per device or a smaller cutoff")
                vb = max(1, cur // 2)
        else:
            raise ValueError("GATE high_band_memory: block search did not converge")
        log.info(f"  [high-band] chi_H kernel {backend} z={z}: field block {fb}, vector "
                 f"batch {vb}, compiled footprint {need / 2**30 if need else float('nan'):.1f}"
                 f" GiB (budget {budget / 2**30 if budget else float('nan'):.1f} GiB), "
                 f"compile {tc:.1f} s")
        plans[pkey] = (fb, vb)
    fb_c = _call_block(r, fb)
    compiled, need, _ = _chi_executable(ctx, args, fb=fb_c, vb=vb, **xkw)
    return fb_c, vb, compiled, need


def apply_chi_high(ctx, iq, z, phi, *, backend="chebyshev", tol=1e-10, maxiter=1000,
                   field_block=None, memory_budget=None, return_info=False, mesh=None):
    """χ_H(q, z) φ — the excluded-space density response applied to fields.

    Equation (χ_H) of the module docstring, LORRAX G-space convention
    (= Ω·χ_BGW; ε^{-1} − 1 = v χ with v = 8π/|q+G|²/Ω):

        ρ(G') = Σ_G χ_H(q+G', q+G; z) φ(G)
              = −(n_deg/N_k) Σ_{k,v} [D^† ((Δ−z)^{-1} + (Δ+z)^{-1}) D φ](G').

    Parameters
    ----------
    ctx : from :func:`assemble_high_band_context` / :func:`build_high_band_context`.
    iq : int — index into ``ctx['qvecs']``.
    z : complex — probe frequency in Ry; 0 (static) or ``1j*u`` (GN probe
        ``u = ω_p``); any z with ε_v ± z outside every [a_k, b_k].
    phi : ``(D, r)`` complex — field coefficients φ(G) on q's density sphere
        (``ctx['D']`` rows: ascending flat FFT-box index, G = 0 at row 0, the
        ``common.coulomb_sphere`` / ζ order; rows ≥ ``ctx['ngk_q'][iq]`` are
        pad and ignored), r fields.
    backend : ``"chebyshev"`` (the spectral route: certified polynomial,
        ``tol`` = relative coefficient accuracy on the interval — served by the
        exact dense eigenbasis instead when the context's spectral backend
        resolves to ``dense`` (:func:`spectral_backend`) and the eigenvectors
        of every row fit ``ctx['dense_cache_bytes']``), ``"dense"`` (that
        eigenbasis, exact: ``U diag(1/(λ−ε−z) + 1/(λ−ε+z)) U^†``, refused when
        it does not fit), ``"cg"`` (static: TPA-PCG;
        iu: unpreconditioned multi-shift CG serving ±iu from one Krylov space),
        or ``"bicgstab"`` (static: TPA-PCG; iu: two BiCGStab solves with the
        shifted kinetic diagonal ``1/(T_G + a_k − ε_v ∓ iu)``).
        Iterative ``tol`` = relative residual per source column.
    field_block : int or None — fields per compiled block.  None: chosen from
        the device's free memory (``memory_budget`` bytes when given) by XLA's
        memory analysis of the compiled kernel, once per (backend, z, tol)
        and reused for every q; on a backend without memory statistics (CPU)
        all r fields go in one block.  An explicit block that does not fit is
        shrunk (logged).  An r-field call runs ceil(r/fb) equal blocks of
        ceil(r/nblk) fields (the last zero-padded by < nblk columns); each
        block size compiles once and is reused across q.
    memory_budget : float or None — bytes the kernel may use (default: 80 %
        of the device's free pool).
    return_info : also return the solver/plan report.
    mesh : ``jax.sharding.Mesh`` or None — multi-device: the target-k rows of
        every block are sharded over all mesh devices (padded to a multiple of
        the device count), the density is summed with one ordered psum per
        field block, the field block is planned per device, and ``info['solver']``
        holds replicated scalars (max iterations / residuals, all-converged)
        instead of per-column arrays.  ``rho`` is a replicated global array.
        The context is still built whole on every process (``u_occ_r`` and the
        per-k operands are re-sharded from it).  None: the single-device
        kernel, unchanged.

    Returns
    -------
    rho : ``(D, r)`` complex128 (pad rows zero); with ``return_info``,
        ``(rho, info)``.
    """
    phi = jnp.asarray(phi, jnp.complex128)
    if phi.ndim != 2 or phi.shape[0] != ctx["D"]:
        raise ValueError(f"phi must be (D={ctx['D']}, r); got {phi.shape}")
    if backend not in ("chebyshev", "cg", "bicgstab", "dense"):
        raise ValueError(f"backend must be chebyshev|cg|bicgstab|dense, got {backend!r}")
    z = complex(z)
    arr = ctx["arr"]
    if ctx.get("sharded"):
        _check_ctx_mesh(ctx, mesh)
    multi = mesh is not None and mesh.devices.size > 1
    eig = None
    if backend == "dense" or (backend == "chebyshev" and spectral_backend(ctx) == "dense"):
        eig = dense_spectrum(ctx, mesh if multi else None)
        if eig is not None:
            backend = "dense"
        elif backend == "dense":
            n = int(ctx["ns"]) * int(ctx["ngkmax"])
            raise ValueError(
                f"GATE high_band_dense_memory: the eigenvectors of every k' row (n = {n}) "
                f"exceed dense_cache_bytes = "
                f"{float(ctx.get('dense_cache_bytes') or DENSE_CACHE_BYTES) / 2**30:.2f} GiB "
                "per device; chi_H reuses them for every q, z and field block; fix: more "
                "devices, a larger dense_cache_bytes, or backend chebyshev")
    info = dict(backend=backend, z=z)
    if backend == "chebyshev":
        coef, tail, degree = plan_chi_chebyshev(ctx, iq, z, rtol=tol)
        coef_j = jnp.asarray(coef)
        info.update(degree=degree, tail_max=float(tail.max()))
    else:
        coef_j = jnp.zeros((1, 1, 1))
    pref = -float(ctx["n_deg"]) / float(ctx["nk"])
    r = phi.shape[1]
    if multi:
        args = (phi,) + _chi_mesh_args(ctx, iq, coef_j, mesh)[1:]
        if eig is not None:
            args = (phi, eig) + args[2:]
    else:
        mesh = None
        ops = _q_operands(ctx, iq)
        args = (phi, coef_j if eig is None else eig, arr["a"], arr["b"], ops, _h_args(arr),
                arr["psi_L"], arr["e_L"], arr["lam_star"])
    t0 = time.perf_counter()
    fb, vb, compiled, need = _chi_plan(ctx, args, r, backend=backend, z=z, tol=float(tol),
                                       maxiter=int(maxiter), field_block=field_block,
                                       memory_budget=memory_budget, prefactor=pref,
                                       mesh=mesh)
    info.update(field_block=fb, vector_batch=vb, kernel_bytes=need)
    pad = (-r) % fb
    phi_p = jnp.pad(phi, ((0, 0), (0, pad))) if pad else phi
    outs, sinfo = [], []
    t0 = time.perf_counter()
    for s in range(0, r + pad, fb):
        blk = phi_p[:, s:s + fb]
        if multi:
            from jax.sharding import PartitionSpec as P
            blk = _mesh_put(blk, mesh, P())
        rho, si = compiled(blk, *args[1:])
        outs.append(rho)
        n_valid = min(fb, r - s)
        if n_valid < fb and si and not multi:
            si = jax.tree_util.tree_map(lambda v: v[..., :n_valid], si)
        sinfo.append(si)
    rho = jnp.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]
    if pad:
        rho = rho[:, :r]
    if return_info:
        rho.block_until_ready()
        info["wall_s"] = time.perf_counter() - t0
        if backend in ("cg", "bicgstab"):
            info["solver"] = sinfo
        return rho, info
    return rho


# ═══════════════════════════════════════════════════════════════════════
#  Dense spectral backend: exact eigenpairs of H_lift,k (small cells)
# ═══════════════════════════════════════════════════════════════════════
#
# When ns·ngkmax is small (Si SOC 4×4×4: 1176; Si8: ≈4700) the excluded space
# is small enough to DIAGONALISE.  A dense H_lift,k' — the operator the
# Chebyshev recurrence applies, built column by column from the same
# ``_h_stack`` applications plus the same lift — and one eigh per k' replace
# ⌊p/2⌋ H applications per source of the moments, and the polynomial / Krylov
# solves of χ_H.  With P = U^†(QS) (all physical eigenpairs, U the eigenvectors):
#
#     Σ_ℓ c_jℓ μ_ℓ = P^† diag(f_j(λ)) P,      f_j(λ) = Σ_ℓ c_jℓ T_ℓ(λ̂)
#
# — the SAME series at the exact eigenvalues (parity with the Chebyshev route
# at rounding) — or with an exact kernel A(λ) (:func:`spectral_sum_high`, no
# polynomial).  The n_L lifted retained eigenpairs are kept: QS has no
# component on them, while dropping them by overlap would cut an excluded
# partner that is near-degenerate with λ* = a_k.  Nothing goes to disk.  The
# eigenvectors are discarded after each k' unless the whole set fits
# ``ctx['dense_cache_bytes']`` per device (default 4 GiB): then it stays in
# device memory for the life of the context, and χ_H reuses it for every q, z
# and field block.

SPECTRAL_BACKENDS = ("auto", "dense", "chebyshev")
#: ``auto``: dense when ns·ngkmax is at most this (memory ~ 3 (ns·ngkmax)² · 16 B
#: per device for one k'; eigh ~ 10 (ns·ngkmax)³ flops per k').
DENSE_MAX_DIM = 8000
DENSE_CACHE_BYTES = 4 * 2 ** 30
DENSE_COL_CHUNK = 128
_DENSE_ENCLOSURE_TOL = 1e-6
_DENSE_LAM_WINDOW = 1e-6          # Ry: the λ* eigenspace of the retained-set check
_DENSE_DIAG = ("x_min", "x_max", "retained_leak", "retained_dlam", "n_window",
               "first_excluded", "n_physical", "retained_resid")


def spectral_backend(ctx, backend=None):
    """``"dense"`` or ``"chebyshev"``: the route of the spectral kernels on this context.

    ``backend`` (default ``ctx['spectral_backend']``, else ``"chebyshev"``, the
    production route): ``"dense"`` and ``"auto"`` (dense when ``ns·ngkmax ≤
    ctx['dense_max_dim']``, default :data:`DENSE_MAX_DIM`) are validation
    oracles for tiny cells — a dense H_k is an N_G² object — and run only when
    asked for."""
    b = str(backend or ctx.get("spectral_backend") or "chebyshev").strip().lower()
    if b not in SPECTRAL_BACKENDS:
        raise ValueError(f"GATE high_band_spectral_value: got {b!r}; want one of "
                         f"{SPECTRAL_BACKENDS}")
    if b == "auto":
        n = int(ctx["ns"]) * int(ctx["ngkmax"])
        b = "dense" if n <= int(ctx.get("dense_max_dim") or DENSE_MAX_DIM) else "chebyshev"
    return b


def _dense_h_row(c, V_scf, vnl_E, *, ns, sphere_tx, vector_batch, col_chunk):
    """Dense H_k (n, n), n = ns·ngkmax, of ONE row: column j = ``_h_stack`` of e_j."""
    ngk = int(c["T"].shape[-1])
    n = ns * ngk
    cc = max(1, min(int(col_chunk), n))
    nch = -(-n // cc)
    hargs = (c["T"][None], c["Gx"][None], c["Gy"][None], c["Gz"][None], c["Z"][None],
             c["mask"][None], V_scf, vnl_E)

    def chunk(i):
        j = i * cc + jnp.arange(cc)
        E = (j[:, None] == jnp.arange(n)[None, :]).astype(jnp.complex128)
        HE = _h_stack(E.reshape(1, cc, ns, ngk), *hargs, sphere_tx=sphere_tx,
                      vector_batch=vector_batch)
        return HE.reshape(cc, n)
    cols = lax.map(chunk, jnp.arange(nch)).reshape(nch * cc, n)[:n]
    return cols.T


def _dense_eig_row(c, V_scf, vnl_E, *, ns, sphere_tx, vector_batch, col_chunk):
    """``(w, U, valid, diag)`` of H_lift on one row's sphere.

    Pad slots (``mask`` false) are decoupled and parked above ``b_k``;
    ``valid`` marks the physical eigenvectors (weight > ½ on the sphere).
    ``diag`` (:data:`_DENSE_DIAG`): the physical spectrum on the row's
    Chebyshev variable (x_min, x_max; [−1, 1] when [a_k, b_k] encloses it);
    the retained-set consistency, insensitive to an excluded state
    degenerate with λ* = a_k: ψ_L outside the λ* eigenspace
    (max_b ‖(1 − Π_{|λ−λ*|≤δ})ψ_b‖², δ = :data:`_DENSE_LAM_WINDOW`), the n_L
    lowest eigenvalues vs λ* (max |λ_i − λ*|, i < n_L — the lifted retained
    eigenvalues), the eigenspace size, and the lifted residual
    max_b ‖(H_lift − λ*)ψ_b‖ (= ‖Hψ_b − ε_b ψ_b‖); the first excluded
    eigenvalue λ_{n_L}; the physical count."""
    from distrib_la import eigh_local
    H = _dense_h_row(c, V_scf, vnl_E, ns=ns, sphere_tx=sphere_tx,
                     vector_batch=vector_batch, col_chunk=col_chunk)
    n = H.shape[0]
    psi = c["psi_L"]
    Pm = psi.reshape(psi.shape[0], n).T                                  # (n, n_L)
    lift = (c["lam_star"] - c["e_L"]).astype(H.dtype)
    H = H + (Pm * lift[None, :]) @ jnp.conj(Pm).T
    m = jnp.tile(c["mask"], ns)
    H = jnp.where(m[:, None] & m[None, :], H, 0.0)
    H = 0.5 * (H + jnp.conj(H).T)
    a, b = c["a"], c["b"]
    H = H + jnp.diag(jnp.where(m, 0.0, 2.0 * jnp.abs(b) + 1.0).astype(H.dtype))
    w, U = eigh_local(H)
    valid = jnp.sum(jnp.where(m[:, None], jnp.abs(U) ** 2, 0.0), axis=0) > 0.5
    O2 = jnp.abs(jnp.conj(U).T @ Pm) ** 2                                # (n, n_L)
    nL = int(Pm.shape[1])
    lam = c["lam_star"]
    win = (jnp.abs(w - lam) <= _DENSE_LAM_WINDOW) & valid
    half = 0.5 * (b - a)
    x = (w - 0.5 * (a + b)) / jnp.where(half > 0, half, 1.0)
    leak = jnp.max(1.0 - jnp.sum(jnp.where(win[:, None], O2, 0.0), axis=0))
    resid = jnp.sqrt(jnp.max(jnp.sum(jnp.where(valid, (w - lam) ** 2, 0.0)[:, None] * O2,
                                     axis=0)))
    diag = jnp.stack([
        jnp.min(jnp.where(valid, x, jnp.inf)), jnp.max(jnp.where(valid, x, -jnp.inf)),
        leak, jnp.max(jnp.abs(w[:nL] - lam)), jnp.sum(win).astype(jnp.float64),
        w[nL], jnp.sum(valid).astype(jnp.float64), resid])
    return w, U, valid, diag


def _cheb_table(x, p1):
    """``T_ℓ(x)`` for ℓ < p1: (p1, *x.shape)."""
    t0 = jnp.ones_like(x)
    if p1 == 1:
        return t0[None]

    def step(carry, _):
        tm, t = carry
        tn = 2.0 * x * t - tm
        return (t, tn), tn
    _, rest = lax.scan(step, (t0, x), None, length=p1 - 2)
    return jnp.concatenate([t0[None], x[None], rest], axis=0)


def _dense_weights(w, valid, a, b, coef_row, kernel):
    """``(n_acc, n)``: the kernel at the eigenvalues (``kernel(λ)``, exact) or the
    Chebyshev series ``coef_row (n_acc, p+1)`` on [a, b]; pad entries are finite."""
    if kernel is not None:
        return kernel(jnp.where(valid, w, a))
    half = 0.5 * (b - a)
    x = jnp.where(valid, (w - 0.5 * (a + b)) / jnp.where(half > 0, half, 1.0), 0.0)
    T = _cheb_table(x, int(coef_row.shape[-1]))
    return jnp.einsum("jl,ln->jn", coef_row, T.astype(coef_row.dtype))


def _dense_contract(P, F, gram):
    """``P^† diag(F_j) P`` per row j of F (gram) or ``Σ_n F_jn |P_n·|²``."""
    if gram:
        return lax.map(lambda f: jnp.conj(P).T @ (f[:, None] * P), F)
    return F @ (jnp.abs(P) ** 2)


def _dense_rows_core(S, coef, rows, rep, eig, *, ns, sphere_tx, vector_batch, col_chunk,
                     gram, coef_mode, kernel):
    """Dense moment sums of the rows present: ``((n_acc, rows, …), diag (rows, 7))``.

    ``eig`` = cached ``(w, U, valid)`` rows, or None (each row decomposed in
    turn, its eigenvectors dropped before the next)."""
    nrow, r = int(S.shape[0]), int(S.shape[1])
    S = _project(S, rows["psi_L"]).reshape(nrow, r, -1)
    xs = dict(rows, S=S)
    if eig is not None:
        xs = dict(S=S, a=rows["a"], b=rows["b"], w=eig[0], U=eig[1], valid=eig[2])
    if coef_mode == "rows":
        xs["coef"] = jnp.moveaxis(coef, 1, 0)
    kw = dict(ns=ns, sphere_tx=sphere_tx, vector_batch=vector_batch, col_chunk=col_chunk)

    def one(c):
        if eig is None:
            w, U, valid, dg = _dense_eig_row(c, rep[0], rep[1], **kw)
        else:
            w, U, valid = c["w"], c["U"], c["valid"]
            dg = jnp.zeros((len(_DENSE_DIAG),), jnp.float64)
        P = jnp.where(valid[:, None], jnp.conj(U).T @ c["S"].T, 0.0)
        cr = c["coef"] if coef_mode == "rows" else coef
        F = _dense_weights(w, valid, c["a"], c["b"], cr, kernel)
        return _dense_contract(P, F, gram).astype(jnp.complex128), dg
    out, dg = lax.map(one, xs)
    return jnp.moveaxis(out, 0, 1), dg


_DENSE_STATIC = ("ns", "sphere_tx", "vector_batch", "col_chunk")
_dense_rows_jit = jax.jit(_dense_rows_core, static_argnames=_DENSE_STATIC + (
    "gram", "coef_mode", "kernel"))


def _dense_eig_core(rows, rep, *, ns, sphere_tx, vector_batch, col_chunk):
    kw = dict(ns=ns, sphere_tx=sphere_tx, vector_batch=vector_batch, col_chunk=col_chunk)
    return lax.map(lambda c: _dense_eig_row(c, rep[0], rep[1], **kw), dict(rows))


_dense_eig_jit = jax.jit(_dense_eig_core, static_argnames=_DENSE_STATIC)


def _dense_project_core(S, rows, rep, eig, *, ns, sphere_tx, vector_batch, col_chunk):
    """``(P (rows, n, r), x (rows, n), diag)`` for the streamed forms (one device)."""
    nrow, r = int(S.shape[0]), int(S.shape[1])
    S = _project(S, rows["psi_L"]).reshape(nrow, r, -1)
    xs = dict(rows, S=S)
    if eig is not None:
        xs = dict(S=S, a=rows["a"], b=rows["b"], w=eig[0], U=eig[1], valid=eig[2])
    kw = dict(ns=ns, sphere_tx=sphere_tx, vector_batch=vector_batch, col_chunk=col_chunk)

    def one(c):
        if eig is None:
            w, U, valid, dg = _dense_eig_row(c, rep[0], rep[1], **kw)
        else:
            w, U, valid = c["w"], c["U"], c["valid"]
            dg = jnp.zeros((len(_DENSE_DIAG),), jnp.float64)
        P = jnp.where(valid[:, None], jnp.conj(U).T @ c["S"].T, 0.0)
        half = 0.5 * (c["b"] - c["a"])
        x = jnp.where(valid, (w - 0.5 * (c["a"] + c["b"])) / jnp.where(half > 0, half, 1.0),
                      0.0)
        return P, x, dg
    return lax.map(one, xs)


_dense_project_jit = jax.jit(_dense_project_core, static_argnames=_DENSE_STATIC)


def _dense_stream_core(P, x, coef, init, *, n, gram, consume):
    """:func:`solvers.high_band_resolvent.chebyshev_moments`'s contract (``consume``
    called in ascending ℓ; ℓ a Python int at 0, 1 and n−1) from the eigenbasis."""
    from solvers.high_band_resolvent import _lead
    absP = None if gram else jnp.abs(P) ** 2

    def mu(t):
        if gram:
            return jnp.einsum("kni,knj->kij", jnp.conj(P), t[..., None] * P)
        return jnp.einsum("kn,kni->ki", t, absP).astype(jnp.complex128)
    t0 = jnp.ones_like(x)
    mu0 = mu(t0)
    if coef is not None:
        nd = 1 + mu0.ndim

        def consume(acc, ell, m):
            cl = lax.dynamic_index_in_dim(coef, ell, axis=coef.ndim - 1, keepdims=False)
            return acc + _lead(cl, nd).astype(acc.dtype) * m[None]
        init = jnp.zeros((coef.shape[0],) + mu0.shape, jnp.complex128)
    elif consume is None:
        init = jnp.zeros((n,) + mu0.shape, mu0.dtype)

        def consume(acc, ell, m):
            return lax.dynamic_update_index_in_dim(acc, m.astype(acc.dtype), ell, 0)
    carry = consume(init, 0, mu0)
    if n == 1:
        return carry
    carry = consume(carry, 1, mu(x))
    if n == 2:
        return carry

    def body(ell, st):
        tm, t, c = st
        tn = 2.0 * x * t - tm
        return t, tn, consume(c, ell, mu(tn))
    tm, t, carry = lax.fori_loop(2, n - 1, body, (t0, x, carry))
    return consume(carry, n - 1, mu(2.0 * x * t - tm))


_dense_stream_jit = jax.jit(_dense_stream_core, static_argnames=("n", "gram", "consume"))


def _dense_knobs(ctx):
    return dict(ns=int(ctx["ns"]), sphere_tx=ctx["sphere_tx"],
                vector_batch=ctx["vector_batch"],
                col_chunk=int(ctx.get("dense_col_chunk") or DENSE_COL_CHUNK))


def _dense_operands(ctx, mesh):
    """``(n_rows, rows, rep)``: the whole context, or row-sharded on ``mesh`` (all axes)."""
    if mesh is None:
        arr = ctx["arr"]
        return ctx["nk"], {k: arr[k] for k in _ROW_KEYS}, (arr["V_scf"], arr["vnl_E"])
    nkp, rows, rep = _mesh_operands(ctx, mesh)
    return nkp, rows, (rep["V_scf"], rep["vnl_E"])


@functools.lru_cache(maxsize=None)
def _dense_eig_mesh_fn(mesh, e_treedef, ns, sphere_tx, vector_batch, col_chunk):
    from jax import shard_map
    axes, K, R, _ = _mesh_specs(mesh, e_treedef)
    E = jax.tree_util.tree_unflatten(e_treedef, [R] * e_treedef.num_leaves)
    kw = dict(ns=ns, sphere_tx=sphere_tx, vector_batch=vector_batch, col_chunk=col_chunk)
    return jax.jit(shard_map(lambda rows, rep: _dense_eig_core(rows, rep, **kw), mesh=mesh,
                             in_specs=({k: K for k in _ROW_KEYS}, (R, E)),
                             out_specs=(K, K, K, K), check_vma=False))


@functools.lru_cache(maxsize=None)
def _dense_rows_mesh_fn(mesh, e_treedef, cached, gram, coef_mode, kernel, ns, sphere_tx,
                        vector_batch, col_chunk):
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    axes, K, R, _ = _mesh_specs(mesh, e_treedef)
    E = jax.tree_util.tree_unflatten(e_treedef, [R] * e_treedef.num_leaves)
    kw = dict(ns=ns, sphere_tx=sphere_tx, vector_batch=vector_batch, col_chunk=col_chunk,
              gram=gram, coef_mode=coef_mode, kernel=kernel)
    coef_spec = P(None, axes) if coef_mode == "rows" else R
    rows_spec = {k: K for k in _ROW_KEYS}
    if cached:
        def body(S, coef, rows, eig):
            return _dense_rows_core(S, coef, rows, None, eig, **kw)
        last = (K, K, K)
    else:
        def body(S, coef, rows, rep):
            return _dense_rows_core(S, coef, rows, rep, None, **kw)
        last = (R, E)
    return jax.jit(shard_map(body, mesh=mesh, in_specs=(K, coef_spec, rows_spec, last),
                             out_specs=(P(None, axes), K), check_vma=False))


def _dense_host_diag(dg):
    if isinstance(dg, jax.Array) and not dg.is_fully_addressable:
        from common.collectives import gather_to_host
        return np.asarray(gather_to_host(dg))
    return np.asarray(dg)


def _dense_record(ctx, dg, wall, *, what):
    """Summarise the per-row checks (real rows only) into ``ctx['dense_diag']`` and log."""
    nk = int(ctx["nk"])
    d = _dense_host_diag(dg)[:nk]
    a = np.asarray(_host(ctx, "a"))[:nk]
    rep = dict(rows=nk, n=int(ctx["ns"]) * int(ctx["ngkmax"]),
               x_min=float(d[:, 0].min()), x_max=float(d[:, 1].max()),
               retained_leak_max=float(d[:, 2].max()),
               retained_dlam_max=float(d[:, 3].max()),
               retained_resid_max=float(d[:, 7].max()),
               n_window=(int(d[:, 4].min()), int(d[:, 4].max())),
               n_physical=(int(d[:, 6].min()), int(d[:, 6].max())),
               first_excluded_minus_a=(float((d[:, 5] - a).min()),
                                       float((d[:, 5] - a).max())),
               wall_s=float(wall), what=what)
    ctx["dense_diag"] = rep
    msg = (f"  [high-band] dense spectrum ({what}): {nk} k' x n {rep['n']}, "
           f"{wall:.1f} s; retained check (n_L {ctx['n_L']}): lowest n_L eigenvalues - lam* "
           f"<= {rep['retained_dlam_max']:.1e} Ry, ||(H_lift - lam*) psi_L|| <= "
           f"{rep['retained_resid_max']:.1e} Ry, psi_L outside the lam* eigenspace (dim "
           f"{rep['n_window'][0]}..{rep['n_window'][1]}) <= {rep['retained_leak_max']:.1e}; "
           f"physical spectrum on [a,b]: x in [{rep['x_min']:.9f}, {rep['x_max']:.9f}]; "
           f"first excluded - a_k in [{rep['first_excluded_minus_a'][0]:.2e}, "
           f"{rep['first_excluded_minus_a'][1]:.2e}] Ry")
    log.info(msg)
    if rep["retained_dlam_max"] > 1e-6 or rep["retained_leak_max"] > 1e-6:
        log.warning("  [high-band] dense spectrum: the retained Psi_L is not an eigenbasis of "
                    "this H to 1e-6 (the Chebyshev route computes the same lifted object)")
    return rep


def _dense_gate_enclosure(ctx):
    """Polynomial (``coef``) forms only: the series is certified on [a, b]."""
    rep = ctx.get("dense_diag")
    if rep and (rep["x_min"] < -1.0 - _DENSE_ENCLOSURE_TOL
                or rep["x_max"] > 1.0 + _DENSE_ENCLOSURE_TOL):
        raise ValueError(
            f"GATE high_band_dense_enclosure: the dense spectrum of H_lift lies on "
            f"x in [{rep['x_min']:.9f}, {rep['x_max']:.9f}] of the certified [a_k, b_k]; "
            f"want [-1, 1] to {_DENSE_ENCLOSURE_TOL:g}; why: the Chebyshev coefficients "
            "are certified only inside it (the Chebyshev route would diverge too); fix: "
            "report the deck (the interval bound is wrong)")


def _shape_key(x):
    return tuple(tuple(v.shape) for v in jax.tree_util.tree_leaves(x))


def dense_spectrum(ctx, mesh=None, *, force=False):
    """Cached eigenpairs ``(w (rows, n), U (rows, n, n), valid (rows, n))`` of H_lift for
    every k' row, or None when they exceed ``ctx['dense_cache_bytes']`` per device
    (default :data:`DENSE_CACHE_BYTES`; ``force`` ignores it).

    Built once per (context, mesh) and kept in device memory (never on disk);
    the per-row checks land in ``ctx['dense_diag']``.  ``mesh``: rows sharded
    over all its devices (padded like the Chebyshev mesh path)."""
    mesh = mesh if (mesh is not None and mesh.devices.size > 1) else None
    if ctx.get("sharded"):
        _check_ctx_mesh(ctx, mesh)
    cache = ctx.setdefault("_mom_dense", {})
    if mesh in cache:
        return cache[mesh]
    nkp, rows, rep = _dense_operands(ctx, mesh)
    n = int(ctx["ns"]) * int(ctx["ngkmax"])
    nd = 1 if mesh is None else int(mesh.devices.size)
    per_dev = 16.0 * (nkp // nd) * n * n
    limit = float(ctx.get("dense_cache_bytes") or DENSE_CACHE_BYTES)
    if per_dev > limit and not force:
        return None
    t0 = time.perf_counter()
    kw = _dense_knobs(ctx)
    if mesh is None:
        w, U, valid, dg = _dense_eig_jit(rows, rep, **kw)
    else:
        fn = _dense_eig_mesh_fn(mesh, jax.tree_util.tree_structure(rep[1]), kw["ns"],
                                kw["sphere_tx"], kw["vector_batch"], kw["col_chunk"])
        w, U, valid, dg = fn(rows, rep)
    U.block_until_ready()
    _dense_record(ctx, dg, time.perf_counter() - t0,
                  what=f"cached, {per_dev / 2**30:.2f} GiB/device")
    cache[mesh] = (w, U, valid)
    return cache[mesh]


def _dense_moments(ctx, S, *, n_moments, coef, gram, consume, init, mesh, kernel=None,
                   memory_budget=None):
    """The dense route of :func:`chebyshev_moments_high` / :func:`spectral_sum_high`."""
    multi = mesh is not None and mesh.devices.size > 1
    mesh = mesh if multi else None
    if ctx.get("sharded"):
        _check_ctx_mesh(ctx, mesh)
    nk = int(ctx["nk"])
    if kernel is not None:
        mode = None
    elif coef is None:
        if n_moments is None:
            raise ValueError("give n_moments (with consume/init) or coef")
        if consume is None:
            coef, mode = np.eye(int(n_moments)), "shared"      # stacked = identity rows
        else:
            mode = "stream"
    else:
        coef = jnp.asarray(coef)
        if coef.ndim == 3 and int(coef.shape[1]) == 1:
            coef = coef[:, 0]
        if coef.ndim == 2:
            mode = "shared"
        elif coef.ndim == 3 and int(coef.shape[1]) == nk:
            mode = "rows"
        else:
            mode = "stream"                                    # per-source / per-element rows
    if consume is not None and kernel is not None:
        raise ValueError("pass kernel= or consume=, not both")
    if mode != "stream" and consume is not None:
        raise ValueError("consume= takes no coef")
    kw = _dense_knobs(ctx)
    eig = dense_spectrum(ctx, mesh)
    if mode is not None:
        if eig is not None:
            _dense_gate_enclosure(ctx)
    t0 = time.perf_counter()
    if mode == "stream":
        if multi:
            raise ValueError("chebyshev_moments_high(mesh=..., dense): a consume hook or a "
                             "per-source coefficient table runs on one device")
        _, rows, rep = _dense_operands(ctx, None)
        P, x, dg = _dense_project_jit(jnp.asarray(S, jnp.complex128), rows,
                                      None if eig is not None else rep, eig, **kw)
        if eig is None:
            _dense_record(ctx, dg, time.perf_counter() - t0, what="per k', not kept")
            _dense_gate_enclosure(ctx)
        n = int(coef.shape[-1]) if coef is not None else int(n_moments)
        return _dense_stream_jit(P, x, None if coef is None else jnp.asarray(coef), init,
                                 n=n, gram=bool(gram), consume=consume)
    coef_j = jnp.zeros((1,)) if mode is None else jnp.asarray(coef)
    n_src = int(S.shape[1])
    lead = 1 if mode is None else int(coef_j.shape[0])
    budget = _device_budget(memory_budget, mesh)
    nd = 1 if mesh is None else int(mesh.devices.size)
    out_bytes = 16.0 * lead * (-(-nk // nd)) * n_src * (n_src if gram else 1)
    if budget is not None and out_bytes > budget:
        raise ValueError(
            f"GATE high_band_memory: the moments output alone is {out_bytes / 2**30:.3g} GiB "
            f"per device; want <= {budget / 2**30:.3g} GiB; fix: call with a subset of k' "
            "rows or of the coefficient rows (tau nodes) per pass, or more devices")
    if mesh is None:
        _, rows, rep = _dense_operands(ctx, None)
        out, dg = _dense_rows_jit(jnp.asarray(S, jnp.complex128), coef_j, rows,
                                  None if eig is not None else rep, eig, gram=bool(gram),
                                  coef_mode=mode, kernel=kernel, **kw)
    else:
        from jax.sharding import NamedSharding, PartitionSpec as P
        axes, _ = _mesh_axes(mesh)
        nkp, rows, rep = _dense_operands(ctx, mesh)
        if isinstance(S, jax.Array) and not S.is_fully_addressable:
            if int(S.shape[0]) != nkp:
                raise ValueError(f"dense moments on a mesh: a global S needs {nkp} rows "
                                 f"(nk padded to the device count), got {S.shape[0]}")
            S_g = jax.jit(lambda v: v, out_shardings=NamedSharding(mesh, P(axes)))(S)
        else:
            S_g = _mesh_put(_pad_axis(np.asarray(S, np.complex128), nkp, zero=True), mesh,
                            P(axes))
        if mode == "rows":
            coef_g = _mesh_put(_pad_axis(np.asarray(coef_j), nkp, axis=1, zero=True), mesh,
                               P(None, axes))
        else:
            coef_g = _mesh_put(np.asarray(coef_j), mesh, P())
        fn = _dense_rows_mesh_fn(mesh, jax.tree_util.tree_structure(rep[1]), eig is not None,
                                 bool(gram), mode, kernel, kw["ns"], kw["sphere_tx"],
                                 kw["vector_batch"], kw["col_chunk"])
        out, dg = fn(S_g, coef_g, rows, eig if eig is not None else rep)
        if nkp != nk:
            out = out[:, :nk]
    if eig is None:
        _dense_record(ctx, dg, time.perf_counter() - t0, what="per k', not kept")
        if mode is not None:
            _dense_gate_enclosure(ctx)
    return out


def spectral_sum_high(ctx, S, kernel, *, gram=True, mesh=None, memory_budget=None):
    """EXACT spectral sums ``(QS)^† A_j(H_lift) (QS)`` from the dense eigenbasis.

    ``kernel(λ) -> (n_acc, n)``: the kernel values at the eigenvalues ``λ (n,)``
    of one k' row (e.g. ``exp(−τ_j(λ − e_ref))`` per Laplace node, or the
    separable A_s(λ)); a stable (module-level / ``functools.partial``)
    callable — it is a static argument of the compiled kernel.  No polynomial,
    no H applications.  Returns ``(n_acc, nk, n_src, n_src)`` (gram) or
    ``(n_acc, nk, n_src)``; ``S``, ``mesh`` as in :func:`chebyshev_moments_high`.
    Refuses on a context whose spectral backend resolves to chebyshev."""
    if spectral_backend(ctx) != "dense":
        raise ValueError(
            f"GATE high_band_spectral_kernel: exact kernels need the dense backend; this "
            f"context resolves to chebyshev (ns*ngkmax = {ctx['ns'] * ctx['ngkmax']}, "
            f"dense_max_dim = {ctx.get('dense_max_dim') or DENSE_MAX_DIM}); fix: Chebyshev "
            "coefficients through chebyshev_moments_high(coef=), or high_band_spectral = dense")
    return _dense_moments(ctx, S, n_moments=None, coef=None, gram=gram, consume=None,
                          init=None, mesh=mesh, kernel=kernel, memory_budget=memory_budget)


def _dense_resolvent(S, eig, e_src, z):
    """``X = U diag(1/(λ−ε_v−z) + 1/(λ−ε_v+z)) U^† S`` per target row (χ_H, dense)."""
    w, U, valid = eig
    nk, nocc, r = S.shape[:3]
    n = int(U.shape[-1])

    def one(c):
        Sf = c["S"].reshape(nocc * r, n)
        Pm = jnp.conj(c["U"]).T @ Sf.T                                  # (n, nocc r)
        d = c["w"][:, None] - c["e"][None, :]                           # (n, nocc)
        g = (1.0 / (d - z) + 1.0 / (d + z)) if z != 0 else 2.0 / d
        g = jnp.where(c["valid"][:, None], g, 0.0)
        Y = c["U"] @ (jnp.repeat(g, r, axis=1) * Pm)
        return Y.T.reshape((nocc, r) + tuple(S.shape[3:]))
    return lax.map(one, dict(S=S, U=U, w=w, valid=valid, e=e_src))


# ═══════════════════════════════════════════════════════════════════════
#  Production front end: QE .save potential + WFN retained bands
# ═══════════════════════════════════════════════════════════════════════

def regather_to_h_order(psi_file, gvecs_file, H, fft_grid):
    """Re-gather WFN-order coefficients onto ``H``'s G order via the FFT box.

    psi_file : (nb, ns, ngk_file) in the loader's G order; gvecs_file :
    (ngk_file, 3) Miller indices (pad rows = sentinel, masked by the caller's
    ``ngk``).  Returns (nb, ns, ngkmax_H)."""
    nx, ny, nz = fft_grid
    g = np.asarray(gvecs_file) % np.asarray([nx, ny, nz])
    box = jnp.zeros(psi_file.shape[:2] + (nx, ny, nz), jnp.complex128)
    box = box.at[:, :, g[:, 0], g[:, 1], g[:, 2]].add(psi_file)
    out = box[:, :, np.asarray(H.Gx) % nx, np.asarray(H.Gy) % ny, np.asarray(H.Gz) % nz]
    return out * H.mask[None, None, :].astype(out.dtype)


def _build_keys(scr, ctx):
    """The deck-level knobs a built context carries for its kernels (``cheb_adaptive``)."""
    ctx["cheb_adaptive"] = int(getattr(scr, "high_band_cheb_adaptive", 0) or 0)
    return ctx


def build_high_band_context(wfn, meta, config, *, n_retained, spectral_margin=0.0,
                            save_dir=None, pseudo_dir=None, n_occ=None, qvecs=None,
                            rho_cutoff_ry=None, vector_batch=None,
                            rayleigh_ritz=True, mesh=None, spectral=None,
                            dense_max_dim=None):
    """Resident high-band context for a GW run (PoC: one device).

    Builds V_scf from the QE SCF density of ``save_dir`` (``psp.scf_potential.
    build_dft_potentials``, the ``run_nscf``/``run_dense_h`` route), one
    ``HamiltonianK`` per full-BZ k of ``wfn`` at the loader's own k
    representatives, and the retained bands ``[0, n_retained)`` from the WFN,
    re-gathered into H order.  With ``rayleigh_ritz`` the retained block is
    rotated to the Ritz pairs of LORRAX's H in its span (a QE WFN is not an
    exact eigenbasis of LORRAX's H; the residual is measured and enters
    ``a_k``).  ``n_retained`` grows to close a degenerate multiplet when the
    WFN carries the next band.

    Parameters
    ----------
    wfn : ``wfn_loader.WfnLoader``.
    meta : ``common.Meta`` (``nelec`` = occupied band count when ``n_occ`` is None).
    config : GW config or None; ``save_dir``/``pseudo_dir`` override its fields
        ``qe_save_dir``/``pseudo_dir`` when given.
    n_retained : int — occupied + protected conduction bands.
    spectral_margin : float (Ry) — extra margin below the excluded spectrum.
    mesh : ``jax.sharding.Mesh`` or None — with more than one device, build the
        DISTRIBUTED context (:func:`assemble_high_band_context_sharded`): each
        process builds H, reads Ψ_L and forms ``u_occ_r`` only for the k rows
        of its own devices.  Call on every process.
    spectral, dense_max_dim : the spectral route (auto | dense | chebyshev) and
        its auto threshold on ns·ngkmax; None: the deck keys
        ``high_band_spectral`` / ``high_band_dense_max_dim`` of
        ``config.screening`` (defaults auto / :data:`DENSE_MAX_DIM`).
    """
    from file_io import CrystalData
    from psp.pseudos import load_pseudopotentials
    from psp.scf_potential import build_dft_potentials
    from psp.dft_operators import setup_H_k_from_kvec
    from psp.gvec_utils import compute_ngkmax

    save_dir = save_dir or getattr(config, "qe_save_dir", None)
    if save_dir is None:
        raise ValueError(_REFUSE + "needs the QE .save directory (save_dir=) for V_scf")
    pseudo_dir = pseudo_dir or getattr(config, "pseudo_dir", None) or save_dir
    n_occ = int(meta.nelec if n_occ is None else n_occ)
    scr = getattr(config, "screening", None)
    skw = dict(spectral=spectral or getattr(scr, "high_band_spectral", None) or "chebyshev",
               dense_max_dim=dense_max_dim or getattr(scr, "high_band_dense_max_dim", None),
               h_precision=getattr(scr, "high_band_h_precision", None) or "fp64")
    whole = not (mesh is not None and mesh.devices.size > 1)
    base_key = (int(n_retained), str(save_dir), str(pseudo_dir), n_occ, bool(rayleigh_ritz))
    base = _whole_base_lookup(wfn, base_key) if whole else None
    if base is not None:
        return _build_keys(scr, assemble_high_band_context(
            *base["args"], n_occ=n_occ, crystal=base["crystal"], qvecs=qvecs,
            rho_cutoff_ry=rho_cutoff_ry, e_next=base["e_next"],
            spectral_margin=spectral_margin, vector_batch=vector_batch,
            vnl_setup=base["vnl_setup"], **skw))
    crystal = CrystalData.from_qe_save(save_dir)
    if getattr(crystal, "domag", False):
        raise ValueError(_REFUSE + "magnetic runs break time reversal (non-TRS ordered "
                         "response not implemented)")
    if int(crystal.nspinor) not in (1, 2):
        raise ValueError(_REFUSE + f"nspinor={crystal.nspinor} unsupported")
    pseudos = load_pseudopotentials(pseudo_dir)
    rho_val = jnp.asarray(crystal.load_charge_density()[0], jnp.float64)
    V_scf, V_loc, vnl_setup = build_dft_potentials(
        crystal, pseudos, rho_val, truncation_2d=crystal.assume_isolated == "2D")

    sym = wfn.symmetry()
    kvecs = np.asarray(wfn.kvecs(k="full_bz"))
    nk = kvecs.shape[0]
    irk = np.asarray(sym.irr_idx_k)
    en = np.asarray(wfn.energies[0], dtype=np.float64)[irk]          # (nk, nb_file)
    nb_file = en.shape[1]
    nL = int(n_retained)
    while nL < nb_file and np.min(en[:, nL] - en[:, nL - 1]) < 1e-5:
        nL += 1
    e_next = en[:, nL] if nL < nb_file else None
    ngkmax = compute_ngkmax(kvecs, crystal.bdot, crystal.ecutwfc, crystal.fft_grid)
    if mesh is not None and mesh.devices.size > 1:
        # Every rank builds H for EVERY k (small: T, G lists, projectors) so that all
        # ranks issue the same compile sequence (GATE cross_rank_compile_agreement:
        # per-k shapes differ, a rank-dependent k subset would compile different
        # programs); the heavy per-k work below (Ψ_L read, Rayleigh-Ritz, u_occ_r)
        # runs on the rank's own rows only, at uniform padded shapes.
        H_all = [setup_H_k_from_kvec(kvecs[k], V_scf, vnl_setup, crystal, None,
                                     V_loc_r=V_loc, ngkmax=ngkmax) for k in range(nk)]
        from common.wfn_transforms import CompactSphereTransform
        union_tx = CompactSphereTransform.from_gvecs(
            *(jnp.stack([getattr(H, n) for H in H_all]) for n in ("Gx", "Gy", "Gz")),
            tuple(int(v) for v in H_all[0].fft_grid),
            mask=jnp.stack([H.mask for H in H_all]))

        def row_inputs(ks):
            Hs = [H_all[k] for k in ks]
            ps = wfn.load_process_local(bands=(0, nL), k=list(ks))
            gvl = np.asarray(wfn.gvecs(k=list(ks)))
            ngf = np.asarray(wfn.ngk_valid(k=list(ks)))
            for i, k in enumerate(ks):
                if int(Hs[i].nG) != int(ngf[i]):
                    raise ValueError(_REFUSE + f"k={k}: H sphere holds {Hs[i].nG} G, the "
                                     f"WFN {ngf[i]}; the .save and WFN are not one calculation")
            valid = np.arange(gvl.shape[1])[None, :] < ngf[:, None]          # (len, ngk_file)
            gvl = np.where(valid[..., None], gvl, 0)
            ps = ps * jnp.asarray(valid)[:, None, None, :].astype(ps.dtype)
            P_ = jnp.stack([regather_to_h_order(ps[i], gvl[i], Hs[i], crystal.fft_grid)
                            for i in range(len(ks))])
            E_ = en[np.asarray(ks), :nL]
            if rayleigh_ritz:
                P_, E_ = _rayleigh_ritz(Hs, P_, sphere_tx=union_tx)
            return Hs, P_, E_
        return _build_keys(scr, assemble_high_band_context_sharded(
            row_inputs, kvecs, n_occ=n_occ, crystal=crystal, mesh=mesh, qvecs=qvecs,
            rho_cutoff_ry=rho_cutoff_ry, e_next=e_next, spectral_margin=spectral_margin,
            vector_batch=vector_batch, vnl_setup=vnl_setup, **skw))
    H_list = [setup_H_k_from_kvec(kvecs[k], V_scf, vnl_setup, crystal, None,
                                  V_loc_r=V_loc, ngkmax=ngkmax) for k in range(nk)]
    psi = wfn.load_process_local(bands=(0, nL), k="full_bz")
    gv = np.asarray(wfn.gvecs(k="full_bz"))
    ngk_file = np.asarray(wfn.ngk_valid(k="full_bz"))
    psi_L = jnp.stack([
        regather_to_h_order(psi[k, :, :, :ngk_file[k]], gv[k, :ngk_file[k]], H_list[k],
                            crystal.fft_grid) for k in range(nk)])
    for k in range(nk):
        if int(H_list[k].nG) != int(ngk_file[k]):
            raise ValueError(_REFUSE + f"k={k}: H sphere holds {H_list[k].nG} G, the WFN "
                             f"{ngk_file[k]}; the .save and WFN are not one calculation")
    e_L = en[:, :nL]
    if rayleigh_ritz:
        psi_L, e_L = _rayleigh_ritz(H_list, psi_L)
    _whole_base_store(wfn, base_key, dict(args=(H_list, kvecs, psi_L, e_L), crystal=crystal,
                                          e_next=e_next, vnl_setup=vnl_setup))
    return _build_keys(scr, assemble_high_band_context(
        H_list, kvecs, psi_L, e_L, n_occ=n_occ, crystal=crystal, qvecs=qvecs,
        rho_cutoff_ry=rho_cutoff_ry, e_next=e_next, spectral_margin=spectral_margin,
        vector_batch=vector_batch, vnl_setup=vnl_setup, **skw))


#: The run's whole-context inputs (V_scf, one HamiltonianK per k, the Rayleigh-Ritz
#: retained block), shared by every consumer that asks for the same retained set
#: and .save: the screening action, the q->0 head complement and the Sigma tail
#: each called :func:`build_high_band_context` and rebuilt them (3 builds, 12.6 s
#: on Si SOC 4x4x4, PA profile 2026-12-11).  Keyed by the WFN reader (weakly:
#: a new reader never sees another's entry) and the arguments the inputs depend
#: on; the per-call q tables, cutoff, margin and vector batch are assembled
#: fresh, so a hit returns the context a rebuild would make, bit for bit.  The
#: distributed (multi-device) build is not memoised.
_WHOLE_BASE: dict = {}


def _whole_base_lookup(wfn, key):
    import weakref
    for k in [k for k, (ref, _) in _WHOLE_BASE.items() if ref() is None]:
        del _WHOLE_BASE[k]                                # readers that are gone
    try:
        ref, base = _WHOLE_BASE.get((id(wfn),) + key, (None, None))
    except TypeError:
        return None
    return base if (ref is not None and ref() is wfn) else None


def _whole_base_store(wfn, key, base):
    import weakref
    try:
        _WHOLE_BASE[(id(wfn),) + key] = (weakref.ref(wfn), base)
    except TypeError:                                      # reader not weak-referenceable
        pass


def release_high_band_contexts():
    """Drop the memoised whole-context inputs (device arrays) of this process."""
    _WHOLE_BASE.clear()


def _rayleigh_ritz(H_list, psi_L, sphere_tx=None):
    """Orthonormalise Ψ per k and rotate it to the Ritz pairs of H in its span.

    ``sphere_tx``: one transform for every k (the multi-process build passes the
    union sphere so every rank compiles the same H program)."""
    from distrib_la import eigh_local
    from psp.dft_operators import apply_H_k_from_G
    out_psi, out_e = [], []
    for H, P in zip(H_list, psi_L):
        nb, ns, ng = P.shape
        Pm = P.reshape(nb, ns * ng)
        S = Pm.conj() @ Pm.T
        L = jnp.linalg.cholesky(S)
        Pm = jax.scipy.linalg.solve_triangular(L, Pm, lower=True)
        P = Pm.reshape(nb, ns, ng)
        HP = apply_H_k_from_G(P, H.T_diag, H.V_scf, H.Gx, H.Gy, H.Gz, H.vnl_Z,
                              H.vnl_E, H.mask, sphere_tx=sphere_tx)
        Hs = P.reshape(nb, -1).conj() @ HP.reshape(nb, -1).T
        w, U = eigh_local(0.5 * (Hs + Hs.conj().T))
        out_psi.append(jnp.einsum("ab,asg->bsg", U, P))
        out_e.append(w)
    return jnp.stack(out_psi), np.asarray(jnp.stack(out_e))


__all__ = [
    "assemble_high_band_context",
    "assemble_high_band_context_sharded",
    "build_high_band_context",
    "release_high_band_contexts",
    "apply_h_stack",
    "apply_h_lifted_stack",
    "apply_h_lifted",
    "project_high",
    "project_high_stack",
    "chebyshev_moments_high",
    "spectral_backend",
    "spectral_sum_high",
    "dense_spectrum",
    "source_map",
    "density_map",
    "plan_chi_chebyshev",
    "apply_chi_high",
    "regather_to_h_order",
]
