"""Empty-band-free GN-PPM screening: the high-band operand B_H of the Dyson solve.

The response is split at the chi band window [b0, b4_chi) (``BandSlices``,
logical edge) into the retained ISDF part and the excluded-band part::

    chi(z) = chi_H(z) + Z C_L(z) Z^dag,        C_L = pref * chi0_raw        (S1)

with Z[G, mu] = zeta~_mu(q+G) the run's interpolation vectors on the zeta
sphere (packed centroid order), pref = ``w_isdf._w_solve_pref_scalar`` and
chi0_raw the minimax chi0 the finite-band route already builds.  chi_H is the
occupied -> excluded response, applied as an action (``gw.high_band_response``)
and never formed.  With v the diagonal Coulomb V carries (1/Omega folded in,
the mini-BZ head slot, v(q+G=0)=0)::

    F = v^1/2 Z  (D x m),   C_H = -v^1/2 chi_H v^1/2,   A_H = I + C_H       (S2)
    A_H dY = -C_H F           (block CG over all m columns; A_H >= I)      (S3)
    B_H = V + F^dag dY  = Z^dag (1 - v chi_H)^-1 v Z                       (S4)
    W   = (I - B_H C_L)^-1 B_H = solve_w(B_H, chi0_raw)                    (S5)

(S5) is the existing Dyson solve with B_H in V's place, so the wedge tables,
fixed-q projection, the GN fit and the Sigma consumer are unchanged
(``gw.screening.compute_static_w``).  B_H = V exactly when chi_H = 0, and
W = B_H when C_L = 0.  Theory: campaign handoff section 5 (algebra), 9
(residual R = -dY - C_H (F + dY)); THEORY_ADDENDUM section 1.

Scope (proof of concept, 2026-12-11): time-reversal-symmetric gapped decks,
TRS-paired chi_H (A_H Hermitian positive definite at z = 0 and z = i omega_p),
the resident screening route on the IBZ wedge, F replicated on every device
(small systems).  Every other case refuses by a named GATE.
"""
from __future__ import annotations

import functools
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from common.log import get_logger

log = get_logger(__name__)

#: |Z^dag v Z - V| / |V| per wedge q; the epsilon export's tolerance for the
#: same identity (``gw.epsmat_export.V_RECONSTRUCTION_TOL``).
V_IDENTITY_TOL = 1.0e-9
#: Directions of the block-CG search space with singular value below this
#: fraction of the largest are dropped (breakdown-free block CG).
_BLOCK_DROP_RTOL = 1.0e-12


def high_band_mode(config) -> str:
    """``config.screening.high_band`` (``off`` for configs that predate the key)."""
    return str(getattr(getattr(config, "screening", None), "high_band", "off"))


def refuse_runtime(*, sym, use_ibz_w: bool, v_is_spill: bool) -> None:
    """``GATE high_band_trs`` / ``_wedge`` / ``_v_resident`` at screening entry."""
    from .screening import _trs_verdict
    if _trs_verdict(sym) is not True:
        raise ValueError(
            "GATE high_band_trs: got a WFN whose measured time-reversal verdict "
            "is broken; want a time-reversal-symmetric deck; why: the high-band "
            "response is applied in its TRS-paired form (ordered branches are "
            "not implemented); fix: screening_high_band = off")
    if not use_ibz_w:
        raise ValueError(
            "GATE high_band_wedge: got a screening solve on the full zone (no "
            "q wedge: open centroid set or a real-axis role); want the IBZ "
            "wedge the zeta file rows index; fix: an orbit-closed centroid set "
            "or screening_high_band = off")
    if v_is_spill:
        raise ValueError(
            "GATE high_band_v_resident: got a host-spilled V_q at the Dyson "
            "solve; want V resident on device (the proof of concept holds "
            "every q on device); fix: more devices or screening_high_band = off")


# ---------------------------------------------------------------------------
# Fields: F = v^1/2 Z per wedge q, and the V identity gate
# ---------------------------------------------------------------------------

def high_band_fields(V_wedge, *, config, meta, sym, wedge, mesh_xy):
    """Per wedge q the fields F = v^1/2 Z of (S2), gated by Z^dag v Z == V.

    Parameters
    ----------
    V_wedge : (n_q_ibz, mu_pad, mu_pad) complex128 jax.Array, P(None, 'x', 'y')
        The run's bare Coulomb on the wedge rows (packed centroid order,
        fixed-q projected), the operand the finite-band Dyson solve uses.
    config, meta, sym
        Run scaffolding; ``config.input_dir`` locates ``tmp/zeta_q.h5``.
    wedge : (tables, policy)
        :func:`gw.v_q_g_flat.q_wedge` of the solve.
    mesh_xy : Mesh

    Returns
    -------
    list of dict, one per wedge row ``iq`` (zeta-file row order = V row order):
        ``q_frac`` (3,) crystal q; ``gvecs`` (D_q, 3) int32 Miller G of the
        density sphere (plane waves e^{i(q+G).r}); ``sqrt_v`` (D_q,) float64
        sqrt of v(q+G) in Ry (1/Omega folded in; 0 where v = 0); ``F``
        (D_q, mu_pad) complex128 replicated jax.Array, the columns of (S2) in
        packed mu order (pad columns zero).

    Raises
    ------
    ValueError
        ``GATE high_band_zeta_file`` (no zeta_q.h5), ``_zeta_rows`` (file rows
        are not the wedge), ``_v_identity`` (|Z^dag v Z - V|/|V| > 1e-9).
    """
    from ffi import _services
    _services.ensure_on_path()
    from zeta_loader import ZetaLoader
    from file_io.isdf_header import off_box_lattice
    from .compute_vcoul import compute_v_q_per_G
    from .v_q_g_flat import v_head_fn_in_V

    tables, policy = wedge
    q_frac = np.asarray(tables["q_irr_frac"], dtype=np.float64)
    n_q = int(q_frac.shape[0])
    if int(V_wedge.shape[0]) != n_q:
        raise ValueError(
            f"GATE high_band_zeta_rows: V carries {V_wedge.shape[0]} wedge rows, "
            f"the wedge tables {n_q}")
    zeta_path = os.path.join(getattr(config, "input_dir", "") or ".", "tmp", "zeta_q.h5")
    if not os.path.isfile(zeta_path):
        raise ValueError(
            f"GATE high_band_zeta_file: got no {zeta_path}; want the run's G-flat "
            "zeta file (write_restart_tensors = true, write_zeta_file = true); "
            "why: F = v^1/2 Z is read from it; fix: enable both keys")
    if bool(getattr(config.head, "use_bgw_vcoul", False)):
        raise ValueError(
            "GATE high_band_bgw_vcoul: got use_bgw_vcoul = true; want the "
            "LORRAX Coulomb kernel; why: F must carry the v that V carries and "
            "the overlay is not reproduced here; fix: use_bgw_vcoul = false")
    basis = getattr(meta, "mu_basis", None)
    mu_pad = int(V_wedge.shape[-1])
    n_can = mu_pad if (basis is None or basis.is_identity) else int(basis.n_canonical)
    lattice = (None if basis is None
               else off_box_lattice(basis.lattice, meta.fft_grid))
    with ZetaLoader(zeta_path, mesh=mesh_xy, centroid_lattice=lattice) as zl:
        if int(zl.n_q_on_disk) != n_q:
            raise ValueError(
                f"GATE high_band_zeta_rows: {zeta_path} holds {zl.n_q_on_disk} q "
                f"rows; want the solve's {n_q} wedge rows; why: F would pair "
                "with another q's V and chi0")
        bvec = np.asarray(zl.bvec, dtype=np.float64) * float(zl.blat)
        cell_volume = float(zl.cell_volume)
        cutoff = getattr(config.head, "bare_coulomb_cutoff", None)
        cutoff = float(zl.ecutwfc) if cutoff is None else float(cutoff)
        sys_dim = int(config.sys_dim)
        head_fn = v_head_fn_in_V(
            mc_average_vcoul_body=bool(config.head.mc_average_vcoul_body),
            sys_dim=sys_dim, kgrid=tuple(int(k) for k in meta.kgrid),
            bvec=bvec, cell_volume=cell_volume)
        gcomp = np.asarray(zl.gvec_components, dtype=np.int32)      # (n_q, 3, ngkmax)
        zeta_cutoff = zl.zeta_cutoff_ry
        zeta_cutoff = float(zl.ecutwfc if zeta_cutoff is None else zeta_cutoff)
        ngk = np.asarray(zl.ngk_valid(q=list(range(n_q))), dtype=np.int64)
        v_all = np.asarray(compute_v_q_per_G(
            q_frac, gcomp, bvec=bvec, cell_volume=cell_volume, sys_dim=sys_dim,
            vcoul_cutoff_ry=cutoff, v_head_fn=head_fn), dtype=np.float64)
        fields = []
        for iq in range(n_q):
            n_g = int(ngk[iq])
            zq = zl.read_zeta_G_slab(q_offset=iq, q_count=1, mu_offset=0,
                                     mu_count=n_can, mesh=mesh_xy)
            if basis is not None and not basis.is_identity:
                zq = basis.pack_axis(zq, 1)
            v_q = np.clip(v_all[iq, :n_g], 0.0, None)
            sqrt_v = np.sqrt(v_q)
            F = _fields_program(mesh_xy, n_g)(zq, jnp.asarray(sqrt_v))
            del zq
            fields.append(dict(q_frac=q_frac[iq].copy(),
                               gvecs=np.ascontiguousarray(gcomp[iq, :, :n_g].T),
                               sqrt_v=sqrt_v, F=F, zeta_cutoff_ry=zeta_cutoff))
    _gate_v_identity(fields, V_wedge, policy=policy, sym=sym, mesh_xy=mesh_xy)
    return fields


@functools.lru_cache(maxsize=None)
def _fields_program(mesh_xy, n_g: int):
    """(1, mu_pad, ngkmax) zeta slab, sqrt v (n_g,) -> F (n_g, mu_pad) replicated."""
    rep = NamedSharding(mesh_xy, P())

    def fields(zq, sqrt_v):
        return sqrt_v[:, None] * jnp.transpose(zq[0, :, :n_g])
    return jax.jit(fields, out_shardings=rep)


@functools.lru_cache(maxsize=None)
def _gram_program(mesh_xy):
    face = NamedSharding(mesh_xy, P("x", "y"))
    return jax.jit(lambda a, b: jnp.conj(a).T @ b, out_shardings=face)


def _gate_v_identity(fields, V_wedge, *, policy, sym, mesh_xy):
    """``GATE high_band_v_identity``: Theta-projected F^dag F equals V on every row."""
    gram = _gram_program(mesh_xy)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    v_rec = jax.jit(lambda *xs: jnp.stack(xs), out_shardings=face)(
        *[gram(f["F"], f["F"]) for f in fields])
    v_rec, _ = policy.project_fixed_q(v_rec, sym.q_irr_full_idx)
    err = np.asarray(jax.device_get(
        jnp.linalg.norm(v_rec - V_wedge, axis=(1, 2))
        / jnp.maximum(jnp.linalg.norm(V_wedge, axis=(1, 2)), 1e-300)))
    log.info(f"  [high-band] Z^dag v Z vs V on {len(fields)} wedge q: "
             f"max rel {float(err.max()):.2e} (gate {V_IDENTITY_TOL:.0e})")
    bad = np.flatnonzero(~np.isfinite(err) | (err > V_IDENTITY_TOL))
    if bad.size:
        raise ValueError(
            f"GATE high_band_v_identity: got |Z^dag v Z - V|/|V| = "
            f"{float(err[bad[0]]):.3e} at wedge q {int(bad[0])}; want <= "
            f"{V_IDENTITY_TOL:.0e}; why: B_H = V + F^dag dY is exact only when "
            "F^dag F is the V of the Dyson solve (same zeta, packing, cutoff, "
            "head slot and fixed-q projection); fix: report the deck")


# ---------------------------------------------------------------------------
# Block CG for the correction equation (S3)
# ---------------------------------------------------------------------------

@jax.jit
def _orth_directions(M):
    """Orthonormal basis of span(M) (D x m) with near-null directions zeroed.

    Returns ``(Pm, keep)``: ``Pm`` (D, m) has orthonormal kept columns and zero
    dropped ones; ``keep`` (m,) float mask.  Breakdown-free block CG (Ji & Li
    2017): a rank-deficient residual block drops directions instead of
    dividing by a singular Gram.
    """
    U, s, _ = jnp.linalg.svd(M, full_matrices=False)
    keep = (s > _BLOCK_DROP_RTOL * jnp.maximum(s[0], 1e-300)) & (s > 0)
    keep = keep.astype(M.real.dtype)
    return U * keep[None, :], keep


@jax.jit
def _block_step(Pm, AP, R, X, keep):
    """One A-conjugate block update; returns (X, R, beta-direction input, col norms)."""
    G = jnp.conj(Pm).T @ AP
    G = 0.5 * (G + jnp.conj(G).T) + jnp.diag(1.0 - keep).astype(G.dtype)
    alpha = jnp.linalg.solve(G, jnp.conj(Pm).T @ R)
    X = X + Pm @ alpha
    R = R - AP @ alpha
    beta = -jnp.linalg.solve(G, jnp.conj(AP).T @ R)
    return X, R, R + Pm @ beta, jnp.linalg.norm(R, axis=0)


def block_cg_correction(apply_C, F, *, tol: float, max_iter: int, label: str = ""):
    """Solve (I + C) dY = -C F, every column at once (S3).

    Parameters
    ----------
    apply_C : callable, (D, r) complex128 -> (D, r) complex128
        The Hermitian positive semidefinite C_H = -v^1/2 chi_H v^1/2 action
        (A = I + C >= I).
    F : (D, m) complex128 jax.Array
        Right-hand-side fields of (S2).
    tol : float
        Relative residual per column, ||(I + C) dY_j + C F_j|| <= tol ||C F_j||
        (zero right-hand sides return zero columns).
    max_iter : int
        Cap on block iterations; reaching it without convergence refuses.

    Returns
    -------
    dY : (D, m) complex128
    CF : (D, m) complex128
        C F, the right-hand side up to sign (reused by the residual check).
    stats : dict
        ``iterations``, ``applies`` (columns of C applied), ``max_rel_res``.
    """
    B = -apply_C(F)
    bnorm = jnp.linalg.norm(B, axis=0)
    scale = jnp.where(bnorm > 0, bnorm, 1.0)
    R = B / scale[None, :]
    X = jnp.zeros_like(R)
    m = int(F.shape[1])
    applies = m
    rel = float(jnp.max(jnp.where(bnorm > 0, 1.0, 0.0)))
    it = 0
    if rel > tol:
        Pm, keep = _orth_directions(R)
        while True:
            it += 1
            AP = Pm + apply_C(Pm)
            applies += m
            X, R, M, norms = _block_step(Pm, AP, R, X, keep)
            rel = float(jnp.max(jnp.where(bnorm > 0, norms, 0.0)))
            if rel <= tol:
                break
            if it >= max_iter:
                raise ValueError(
                    f"GATE high_band_outer_cap: block CG {label} reached "
                    f"high_band_outer_max_iter = {max_iter} at max relative "
                    f"residual {rel:.3e}; want <= high_band_tol = {tol:.1e}; fix: "
                    "raise the cap or loosen the tolerance")
            Pm, keep = _orth_directions(M)
    return X * scale[None, :], -B, dict(iterations=it, applies=applies, max_rel_res=rel)


# ---------------------------------------------------------------------------
# B_H on the wedge (S4), consumed by compute_static_w in V's place
# ---------------------------------------------------------------------------

_RANGE_RTOL = 1e-13
#: Columns of the block-CG path's true-residual check (handoff section 9).
_RESIDUAL_COLUMNS = 64


def _invariant_correction(apply_C, Q):
    """(S3) on an invariant range basis: one pass of C, then a dense solve.

    Returns ``(Y, CQ, stats, R)`` with R the true residual -L (I + M).
    """
    r = int(Q.shape[1])
    CQ = apply_C(Q)
    Cq = jnp.conj(Q).T @ CQ
    Cq = 0.5 * (Cq + jnp.conj(Cq).T)
    eye = jnp.eye(r, dtype=Cq.dtype)
    M = -jnp.linalg.solve(eye + Cq, Cq)
    Y = Q @ M
    R = -(CQ - Q @ Cq) @ (eye + M)
    return Y, CQ, dict(iterations=0, applies=r, max_rel_res=0.0, solve="invariant"), R


def _range_basis(F):
    """``(Q, S Vh)`` with F = Q (S Vh), Q orthonormal on F's numerical range."""
    U, s, Vh = jnp.linalg.svd(F, full_matrices=False)
    s_h = np.asarray(s)
    r = int(np.sum(s_h > _RANGE_RTOL * (s_h[0] if s_h.size else 0.0)))
    r = max(r, 1)
    return U[:, :r], s[:r, None] * Vh[:r]


def bare_operand(V_wedge, hb, *, omega_ry: complex, q_full_idx, role: str):
    """B_H(z) of (S4) on every wedge row, in V's layout.

    Parameters
    ----------
    V_wedge : (n_q_ibz, mu_pad, mu_pad) complex128, P(None, 'x', 'y')
    hb : dict
        :func:`prepare` output (``fields``, ``apply_chi``, ``policy``, knobs).
    omega_ry : complex
        The role's frequency (0 or i omega_p), Ry.
    q_full_idx : (n_q_ibz,) int
        ``sym.q_irr_full_idx`` (fixed-q projection rows).
    role : str

    Returns
    -------
    B_H : same shape, dtype and sharding as ``V_wedge``; Hermitian (TRS deck),
        Theta-projected at fixed q.  The correction is exactly zero where
        chi_H applies as zero, so B_H == V bit for bit there.
    """
    z = complex(omega_ry)
    if z.real != 0.0:
        raise ValueError(
            "GATE high_band_real_axis: got a real-axis role; the completion "
            "serves the imaginary-axis GN samples only")
    tol = float(hb["tol"])
    corr = []
    t_role = time.perf_counter()
    for iq, fq in enumerate(hb["fields"]):
        t0 = time.perf_counter()
        sv = jnp.asarray(fq["sqrt_v"])
        act = hb["apply_chi"]

        def apply_C(Y, iq=iq, sv=sv, act=act):
            return -sv[:, None] * act(iq, z, sv[:, None] * Y)

        F = fq["F"]
        # Range compression: F = Q S Vh (thin SVD).  The solve is linear in
        # its right-hand side, so dY = Y_Q (S Vh) with (I + C) Y_Q = -C Q, and
        # F^dag dY = (S Vh)^dag Q^dag Y_Q (S Vh): r = rank(F) <= min(D, m)
        # field applications per pass instead of m (m = N_mu exceeds the
        # sphere size D on small cells).  Directions below _RANGE_RTOL * s_max
        # are dropped (their weight in F^dag dY is below that, relatively).
        Q, SVh = _range_basis(F)
        n_v = int(np.sum(np.asarray(fq["sqrt_v"]) > 0))
        if int(Q.shape[1]) >= n_v:
            # range(Q) = range(v^1/2) contains range(C): the subspace is
            # invariant, so ONE pass CQ determines C there and the solve is
            # dense, Y = Q M with (I + Q^dag C Q) M = -Q^dag C Q.  The true
            # residual R = -Y - CQ - C Y = -L (I + M), with C Y = (CQ) M by
            # linearity of the (convergence-gated) action and L = CQ - Q Q^dag CQ
            # the leakage out of the subspace.
            Y, CQ, st, R = _invariant_correction(apply_C, Q)
        else:
            Y, CQ, st = block_cg_correction(apply_C, Q, tol=tol,
                                            max_iter=int(hb["outer_max_iter"]),
                                            label=f"W[{role}] q {iq}")
            # Handoff section 9: the true residual of the correction equation,
            # R = -Y - C_H (Q + Y), relative to the right-hand side C_H Q (both
            # on the range basis; F's residual is R S Vh), on _RESIDUAL_COLUMNS
            # evenly spaced columns (a fresh application each; the full pass
            # would cost r more field applications).  Same action as the
            # solve: the action's own error is gated per application.
            cols = np.unique(np.linspace(0, int(Q.shape[1]) - 1,
                                         min(int(Q.shape[1]), _RESIDUAL_COLUMNS)).astype(int))
            R = -Y[:, cols] - CQ[:, cols] - apply_C(Y[:, cols])
            st["applies"] = st["applies"] + int(cols.size)
            st["residual_columns"] = int(cols.size)
        CQ_ref = CQ if st.get("solve") == "invariant" else CQ[:, cols]
        r_rel = float(jnp.linalg.norm(R) / jnp.maximum(jnp.linalg.norm(CQ_ref), 1e-300))
        if r_rel > max(tol, 1e-12) * 10.0:
            raise ValueError(
                f"GATE high_band_true_residual: W[{role}] q {iq}: true relative "
                f"residual {r_rel:.3e} of (I + C_H) dY = -C_H F; want <= 10 x "
                f"high_band_tol = {10 * tol:.1e}; fix: tighten high_band_tol "
                "(the inner action) or report the deck")
        X = jnp.conj(SVh).T @ ((jnp.conj(Q).T @ Y) @ SVh)
        X = 0.5 * (X + jnp.conj(X).T)
        corr.append(X)
        dt = time.perf_counter() - t0
        hb["stats"].append(dict(role=role, iq=iq, z=z, iterations=st["iterations"],
                                solve=st.get("solve", "block_cg"),
                                rank=int(Q.shape[1]),
                                applies=st["applies"],
                                residual_columns=st.get("residual_columns", int(Q.shape[1])),
                                max_rel_res=st["max_rel_res"], true_rel_res=r_rel,
                                rel_correction=float(
                                    jnp.linalg.norm(X) / jnp.maximum(
                                        jnp.linalg.norm(V_wedge[iq]), 1e-300)),
                                seconds=dt))
        how = ("invariant (dense) solve" if st.get("solve") == "invariant"
               else f"block CG {st['iterations']} it")
        log.info(f"  [high-band] W[{role}] q {iq} (D={F.shape[0]}, m={F.shape[1]}, "
                 f"rank {Q.shape[1]}): {how}, "
                 f"{hb['stats'][-1]['applies']} field applies, |R|/|C Q| = {r_rel:.2e}, "
                 f"|F^dag dY|/|V| = {hb['stats'][-1]['rel_correction']:.3e}, "
                 f"{dt:.2f} s")
    face = V_wedge.sharding
    dB = jax.jit(lambda *xs: jnp.stack(xs), out_shardings=face)(*corr)
    dB, removed = hb["policy"].project_fixed_q(dB, q_full_idx)
    B_H = jax.jit(lambda v, d: v + d, out_shardings=face)(V_wedge, dB)
    log.info(f"  [high-band] W[{role}] B_H on {len(corr)} wedge q in "
             f"{time.perf_counter() - t_role:.2f} s"
             + ("" if removed is None else f"; fixed-q anti-Theta removed {removed:.2e}"))
    return B_H


#: screening_high_band value -> gw.high_band_response backend.
_BACKENDS = {"chebyshev": "chebyshev", "sternheimer": "cg"}


def _resolve_path(config, path: str) -> str:
    if not path or os.path.isabs(path):
        return path
    return os.path.join(getattr(config, "input_dir", "") or ".", path)


def _chi_high_provider(wfn, meta, config, fields):
    """``apply(iq, z, phi) -> rho``: chi_H on wedge q ``iq`` (the backend seam).

    ``phi`` and ``rho`` are (D_q, r) complex128 on ``fields[iq]['gvecs']``
    (plane waves e^{i(q+G).r}); rho = chi_H(q, z) phi in the convention of
    (S1): eps^-1 - 1 = v chi with v carrying 1/Omega, the same G-space chi
    as Z C_L Z^dag (``gw.high_band_response``'s, = Omega chi_BGW).  The one
    coupling to ``gw.high_band_response``.  The backend's own density sphere
    is mapped onto the zeta sphere row by row (Miller index); a zeta G the
    backend does not hold refuses (``GATE high_band_sphere``).  The retained
    set must be exactly the chi window [0, b4_chi) that C_L sums
    (``GATE high_band_retained``): a band in neither would be dropped.
    """
    try:
        from . import high_band_response as hbr
    except ImportError as exc:
        raise ValueError(
            "GATE high_band_backend_unavailable: gw.high_band_response is not "
            f"in this tree ({exc}); fix: screening_high_band = off") from exc
    if wfn is None:
        raise ValueError(
            "GATE high_band_backend_unavailable: the screening caller passed no "
            "WFN reader; the high-band context reads the retained bands from it")
    b0 = int(getattr(meta, "b_id_0", 0) or 0)
    n_ret = int(meta.b_id_4_chi_user)
    if b0 != 0:
        raise ValueError(
            f"GATE high_band_retained: got a chi window starting at band {b0}; "
            "want 0 (every occupied band in C_L); why: chi_H sums every "
            "occupied band, so frozen-core transitions would enter only its "
            "half; fix: nval = all occupied bands")
    scr = config.screening
    ctx = hbr.build_high_band_context(
        wfn, meta, config, n_retained=n_ret,
        save_dir=_resolve_path(config, scr.high_band_qe_save),
        pseudo_dir=_resolve_path(config, scr.high_band_pseudo_dir) or None,
        qvecs=np.stack([f["q_frac"] for f in fields]),
        rho_cutoff_ry=float(fields[0]["zeta_cutoff_ry"]))
    n_ctx = int(ctx["arr"]["psi_L"].shape[1])
    if n_ctx != n_ret:
        raise ValueError(
            f"GATE high_band_retained: the high-band context retains {n_ctx} "
            f"bands; want the chi window's {n_ret} (b_id_4_chi_user); why: "
            "bands between the two edges would be in neither C_L nor chi_H "
            "(a degenerate multiplet cut by the chi window); fix: move "
            "number_bands_chi to a multiplet edge")
    return chi_action_on_spheres(
        hbr, ctx, fields, backend=_BACKENDS[high_band_mode(config)],
        tol=float(scr.high_band_tol), maxiter=int(scr.high_band_inner_max_iter),
        field_block=int(scr.high_band_field_block) or None,
        max_degree=int(scr.high_band_max_degree))


def chi_action_on_spheres(hbr, ctx, fields, *, backend, tol, maxiter, field_block,
                          max_degree: int = 5000):
    """``apply(iq, z, phi)`` on the zeta spheres from a ``gw.high_band_response`` context.

    The context's density sphere at wedge q ``iq`` (Miller rows
    ``ctx['arr']['rho_G'][iq]``, ``ctx['ngk_q'][iq]`` valid) is matched to
    ``fields[iq]['gvecs']`` by Miller index; phi (D_q, r) is embedded (zero
    elsewhere), the action applied, and the zeta rows read back, i.e.
    P chi_H P^T with P the zeta-sphere selection.

    Every application is checked: an iterative backend whose inner solve
    ends above ``tol`` (TRUE relative residual, recomputed by the solver)
    refuses (``GATE high_band_inner_unconverged``) -- the outer true
    residual uses the same action and could not see it; the Chebyshev
    backend is planned once per (q, z) with ``degree_limit = max_degree``
    and refuses above it (``GATE high_band_max_degree``).
    """
    rows = []
    for iq, f in enumerate(fields):
        k_g = np.asarray(ctx["arr"]["rho_G"][iq]).T[:int(ctx["ngk_q"][iq])]
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(k_g)}
        idx = np.asarray([lut.get(tuple(int(x) for x in g), -1) for g in f["gvecs"]])
        if np.any(idx < 0):
            raise ValueError(
                f"GATE high_band_sphere: wedge q {iq}: {int(np.sum(idx < 0))} zeta "
                "G vectors are outside the backend's density sphere; why: the "
                "action would read zero there; fix: report the deck")
        rows.append(jnp.asarray(idx))
    D_ctx = int(ctx["D"])

    planned = set()

    def apply(iq, z, phi):
        if backend == "chebyshev" and (iq, complex(z)) not in planned:
            try:
                hbr.plan_chi_chebyshev(ctx, iq, z, rtol=tol, degree_limit=max_degree)
            except ValueError as exc:
                raise ValueError(
                    f"GATE high_band_max_degree: wedge q {iq}, z = {complex(z)}: "
                    f"{exc}; want a degree <= high_band_max_degree = {max_degree}; "
                    "fix: screening_high_band = sternheimer, or loosen "
                    "high_band_tol") from exc
            planned.add((iq, complex(z)))
        full = jnp.zeros((D_ctx, phi.shape[1]), jnp.complex128).at[rows[iq]].set(phi)
        rho, info = hbr.apply_chi_high(ctx, iq, z, full, backend=backend, tol=tol,
                                       maxiter=maxiter, field_block=field_block,
                                       return_info=True)
        _refuse_unconverged(info, iq=iq, z=z, tol=tol, maxiter=maxiter)
        return rho[rows[iq]]
    return apply


def _refuse_unconverged(info, *, iq, z, tol, maxiter):
    """Refuse an inner solve that ended above ``tol`` (its own true residual)."""
    worst, iters, bad = 0.0, 0, False
    for si in info.get("solver", ()) or ():
        rel = np.asarray(si["relative_residual"])
        worst = max(worst, float(rel.max()) if rel.size else 0.0)
        iters = max(iters, int(np.asarray(si["iterations"]).max()))
        bad = bad or not bool(np.all(np.asarray(si["converged"])))
    if bad:
        raise ValueError(
            f"GATE high_band_inner_unconverged: wedge q {iq}, z = {complex(z)}: "
            f"an inner {info.get('backend')} solve ended at true relative residual "
            f"{worst:.3e} after {iters} iterations (cap high_band_inner_max_iter = "
            f"{maxiter}); want <= high_band_tol = {tol:.1e}; why: the outer block "
            "CG and its residual check use this action and cannot see its error; "
            "fix: raise high_band_inner_max_iter or loosen high_band_tol")


def prepare(wfns, V_q, *, config, meta, sym, centroid_indices, mesh_xy, wfn=None):
    """Shared state of both GN roles: wedge, fields, chi_H action, knobs.

    Called once per screening by :func:`gw.screening.compute_screening`;
    ``wfn`` is the run's WFN reader (the retained bands of the context).
    """
    from symmetry_maps import QirrOperator
    from .v_q_g_flat import q_wedge
    from common import collectives
    wedge = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                    context="W[high-band] q wedge")
    v_op = QirrOperator.of(V_q)
    v_spill = collectives.is_host_spill(v_op.values)
    refuse_runtime(sym=sym, use_ibz_w=wedge is not None, v_is_spill=v_spill)
    V_wedge = v_op.restrict(QirrOperator(values=None, **wedge[0])).values
    t0 = time.perf_counter()
    fields = high_band_fields(V_wedge, config=config, meta=meta, sym=sym,
                              wedge=wedge, mesh_xy=mesh_xy)
    log.info(f"  [high-band] fields F = v^1/2 Z on {len(fields)} wedge q "
             f"(D = {min(f['F'].shape[0] for f in fields)}..."
             f"{max(f['F'].shape[0] for f in fields)}, m = {fields[0]['F'].shape[1]}) "
             f"in {time.perf_counter() - t0:.2f} s; backend {high_band_mode(config)}")
    t0 = time.perf_counter()
    apply_chi = _chi_high_provider(wfn, meta, config, fields)
    log.info(f"  [high-band] chi_H context in {time.perf_counter() - t0:.2f} s")
    scr = config.screening
    return dict(
        fields=fields, policy=wedge[1], apply_chi=apply_chi,
        tol=float(scr.high_band_tol),
        outer_max_iter=int(scr.high_band_outer_max_iter),
        stats=[])
