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
    A_H dY = -C_H F           (block-Krylov Galerkin, all columns; A_H >= I) (S3)
    B_H = V + F^dag dY  = Z^dag (1 - v chi_H)^-1 v Z                       (S4)
    W   = (I - B_H C_L)^-1 B_H = solve_w(B_H, chi0_raw)                    (S5)

(S5) is the existing Dyson solve with B_H in V's place, so the wedge tables,
fixed-q projection, the GN fit and the Sigma consumer are unchanged
(``gw.screening.compute_static_w``).  B_H = V exactly when chi_H = 0, and
W = B_H when C_L = 0.  Theory: campaign handoff section 5 (algebra), 9
(residual R = -dY - C_H (F + dY)); THEORY_ADDENDUM section 1.

(S3) is closed by a Galerkin projection on the block Krylov space
span{Q, CQ, C^2 Q, ...} of the range basis Q of F (oracle
SCREENING_SCALING.md: span{F, KF} gives B to 2-3e-8 at both GN
frequencies).  Since A_H >= I, the error of every entry of Q^dag dY -- the
only part of dY that reaches B_H -- is bounded by ||R_i|| ||R_j||, the
product of two column residuals; blocks are added until
max_i ||R_i||^2 / max_i ||(CQ)_i|| <= high_band_tol (one block when
range(Q) is invariant, e.g. N_mu >= D; two on the small-window decks).

Scope (proof of concept, 2026-12-11): time-reversal-symmetric gapped decks,
TRS-paired chi_H (A_H Hermitian positive definite at z = 0 and z = i omega_p),
the IBZ wedge, F replicated on every device (small systems).  Both screening
routes: resident (:func:`bare_operand`, all wedge rows at once) and
host-staged (:func:`bare_operand_1q`, one q per Tier-2 Dyson step, the
``v_slice_fn`` of ``w_isdf.solve_w``).  Every other case refuses by a named GATE.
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
#: A new Krylov block keeps directions whose singular value (after
#: projecting out the current space) exceeds this fraction of the block's
#: largest column norm; none left = the space is invariant.
_BLOCK_DROP_RTOL = 1.0e-10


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

def high_band_fields(V_wedge, *, config, meta, sym, wedge, mesh_xy, mu_pad=None):
    """Per wedge q the fields F = v^1/2 Z of (S2), gated by Z^dag v Z == V.

    Parameters
    ----------
    V_wedge : (n_q_ibz, mu_pad, mu_pad) complex128 jax.Array, P(None, 'x', 'y'), or None
        The run's bare Coulomb on the wedge rows (packed centroid order,
        fixed-q projected), the operand the finite-band Dyson solve uses.
        None (host-staged route, V spilled): pass ``mu_pad``; the V identity
        gate then runs per row when the row is first used
        (:func:`bare_operand_1q`).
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
    if V_wedge is not None and int(V_wedge.shape[0]) != n_q:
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
    mu_pad = int(V_wedge.shape[-1]) if V_wedge is not None else int(mu_pad)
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
    if V_wedge is not None:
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


def _gate_v_row(hb, iq: int, V_row):
    """``GATE high_band_v_identity`` for one wedge row, once (host-staged route)."""
    gated = hb.setdefault("_v_gated", set())
    if hb.get("v_gated_all") or iq in gated:
        return
    mesh_xy = hb["mesh_xy"]
    f = hb["fields"][iq]
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    rec = jax.jit(lambda g: g[None], out_shardings=face)(_gram_program(mesh_xy)(f["F"], f["F"]))
    rec, _ = hb["policy"].project_fixed_q(rec, np.asarray(hb["q_full_idx"])[iq:iq + 1])
    err = float(np.asarray(jax.device_get(
        jnp.linalg.norm(rec[0] - V_row[0])
        / jnp.maximum(jnp.linalg.norm(V_row[0]), 1e-300))))
    log.info(f"  [high-band] Z^dag v Z vs V at wedge q {iq}: rel {err:.2e} "
             f"(gate {V_IDENTITY_TOL:.0e})")
    if not np.isfinite(err) or err > V_IDENTITY_TOL:
        raise ValueError(
            f"GATE high_band_v_identity: got |Z^dag v Z - V|/|V| = {err:.3e} at wedge q "
            f"{iq}; want <= {V_IDENTITY_TOL:.0e}; why: B_H = V + F^dag dY is exact only "
            "when F^dag F is the V of the Dyson solve; fix: report the deck")
    gated.add(iq)


# ---------------------------------------------------------------------------
# Block CG for the correction equation (S3)
# ---------------------------------------------------------------------------

_RANGE_RTOL = 1e-13
#: Columns of the fresh (re-applied) true-residual check per q and role.  16 evenly
#: spaced columns certify the same closure bound; 64 cost ~10 % of the field
#: applications of a q on the Si SOC 4x4x4 decks (PA profile 2026-12-11).
_RESIDUAL_COLUMNS = 16


def _new_block(W, B):
    """Orthonormal directions of B outside span(W) (two Gram-Schmidt passes)."""
    for _ in range(2):
        B = B - W @ (jnp.conj(W).T @ B)
    U, s, _ = jnp.linalg.svd(B, full_matrices=False)
    s_h = np.asarray(s)
    ref = float(np.max(np.asarray(jnp.linalg.norm(B, axis=0)), initial=0.0))
    k = int(np.sum(s_h > _BLOCK_DROP_RTOL * max(ref, 1e-300)))
    return U[:, :k]


def galerkin_correction(apply_C, Q, *, tol: float, max_blocks: int, label: str = ""):
    """(S3) on the range basis: (I + C) Y = -C Q by block-Krylov Galerkin.

    Parameters
    ----------
    apply_C : callable, (D, b) complex128 -> (D, b) complex128
        The Hermitian positive semidefinite C_H = -v^1/2 chi_H v^1/2 action
        (A = I + C >= I); each call is one batch of field applications.
    Q : (D, r) complex128, orthonormal columns.
    tol : float
        Closure tolerance: blocks are added until the bound on the error of
        Q^dag Y, max_i ||R_i||^2 / max_i ||(CQ)_i||, is <= tol.
    max_blocks : int
        Cap on Krylov blocks (``high_band_outer_max_iter``); reaching it
        unconverged refuses (GATE high_band_outer_cap).

    Returns
    -------
    Y : (D, r) the Galerkin solution in span{Q, CQ, ...}.
    CQ : (D, r)
    stats : dict -- ``iterations`` (blocks), ``applies``, ``max_rel_res``
        (largest column residual / ||CQ|| from linearity, R = -Y - CQ - (CW) a),
        ``form_bound`` (the stopping quantity), ``dims`` (Krylov dimension).

    Notes
    -----
    Galerkin orthogonality W^dag R = 0 with Q + Y in span(W) gives
    Q_i^dag e_j = e_i^dag R_j, and ||e|| <= ||R|| since A >= I: the error of
    Q^dag Y entry (i, j) is at most ||R_i|| ||R_j||.
    """
    r = int(Q.shape[1])
    W, CW = Q, apply_C(Q)
    CQ = CW
    applies, blocks = r, 1
    cq_scale = float(jnp.max(jnp.linalg.norm(CQ, axis=0)))
    last = CW
    while True:
        G = jnp.conj(W).T @ CW
        G = 0.5 * (G + jnp.conj(G).T)
        a = -jnp.linalg.solve(jnp.eye(G.shape[0], dtype=G.dtype) + G, G[:, :r])
        Y = W @ a
        R = -Y - CQ - CW @ a
        rn = np.asarray(jnp.linalg.norm(R, axis=0))
        rel = float(rn.max(initial=0.0)) / max(cq_scale, 1e-300)
        bound = float(rn.max(initial=0.0)) ** 2 / max(cq_scale, 1e-300)
        if bound <= tol:
            break
        Bn = _new_block(W, last)
        if Bn.shape[1] == 0:
            break                     # invariant: the Galerkin solution is exact
        if blocks >= max_blocks:
            raise ValueError(
                f"GATE high_band_outer_cap: {label} reached high_band_outer_max_iter "
                f"= {max_blocks} Krylov blocks with closure bound {bound:.3e} (column "
                f"residual {rel:.3e}); want <= high_band_tol = {tol:.1e}; fix: raise "
                "the cap or loosen the tolerance")
        last = apply_C(Bn)
        applies += int(Bn.shape[1])
        blocks += 1
        W = jnp.concatenate([W, Bn], axis=1)
        CW = jnp.concatenate([CW, last], axis=1)
    return Y, CQ, dict(iterations=blocks, applies=applies, max_rel_res=rel,
                       form_bound=bound, dims=int(W.shape[1]))


def _range_basis(F):
    """``(Q, S Vh)`` with F = Q (S Vh), Q orthonormal on F's numerical range."""
    U, s, Vh = jnp.linalg.svd(F, full_matrices=False)
    s_h = np.asarray(s)
    r = int(np.sum(s_h > _RANGE_RTOL * (s_h[0] if s_h.size else 0.0)))
    r = max(r, 1)
    return U[:, :r], s[:r, None] * Vh[:r]


def _correction(hb, iq: int, z: complex, role: str, v_norm):
    """F^dag dY of (S4) at wedge q ``iq`` (mu_pad x mu_pad, Hermitian), with its stats row.

    ``v_norm``: ||V_q|| (Frobenius) for the relative-correction statistic only.
    """
    tol = float(hb["tol"])
    t0 = time.perf_counter()
    fq = hb["fields"][iq]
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
    Y, CQ, st = galerkin_correction(apply_C, Q, tol=tol,
                                    max_blocks=int(hb["outer_max_iter"]),
                                    label=f"W[{role}] q {iq}")
    # Handoff section 9: the TRUE residual R = -Y - C_H (Q + Y), with a
    # fresh application on _RESIDUAL_COLUMNS evenly spaced columns (a full
    # pass would cost r more field applications).  It certifies the
    # closure through the same bound as the solve: entry errors of
    # Q^dag Y <= ||R_i|| ||R_j||.
    cols = np.unique(np.linspace(0, int(Q.shape[1]) - 1,
                                 min(int(Q.shape[1]), _RESIDUAL_COLUMNS)).astype(int))
    R = -Y[:, cols] - CQ[:, cols] - apply_C(Y[:, cols])
    st["applies"] += int(cols.size)
    rn = np.asarray(jnp.linalg.norm(R, axis=0))
    cq_scale = float(jnp.max(jnp.linalg.norm(CQ, axis=0)))
    r_rel = float(rn.max(initial=0.0)) / max(cq_scale, 1e-300)
    true_bound = float(rn.max(initial=0.0)) ** 2 / max(cq_scale, 1e-300)
    if true_bound > 10.0 * tol:
        raise ValueError(
            f"GATE high_band_true_residual: W[{role}] q {iq}: re-applied residual "
            f"of (I + C_H) dY = -C_H F gives closure bound {true_bound:.3e} (column "
            f"residual {r_rel:.3e}, {cols.size} columns); want <= 10 x "
            f"high_band_tol = {10 * tol:.1e}; why: the action is not the one "
            "the Galerkin space was built with (inner accuracy); fix: tighten "
            "high_band_tol or report the deck")
    X = jnp.conj(SVh).T @ ((jnp.conj(Q).T @ Y) @ SVh)
    X = 0.5 * (X + jnp.conj(X).T)
    dt = time.perf_counter() - t0
    hb["stats"].append(dict(role=role, iq=iq, z=z, iterations=st["iterations"],
                            rank=int(Q.shape[1]), krylov_dim=st["dims"],
                            applies=st["applies"], residual_columns=int(cols.size),
                            max_rel_res=st["max_rel_res"], true_rel_res=r_rel,
                            form_bound=true_bound,
                            rel_correction=float(
                                jnp.linalg.norm(X) / jnp.maximum(v_norm, 1e-300)),
                            seconds=dt))
    log.info(f"  [high-band] W[{role}] q {iq} (D={F.shape[0]}, m={F.shape[1]}, "
             f"rank {Q.shape[1]}): Galerkin {st['iterations']} block(s), Krylov dim "
             f"{st['dims']}, {hb['stats'][-1]['applies']} field applies, true "
             f"|R|/|C Q| = {r_rel:.2e} ({cols.size} cols), closure bound "
             f"{true_bound:.1e}, "
             f"|F^dag dY|/|V| = {hb['stats'][-1]['rel_correction']:.3e}, "
             f"{dt:.2f} s")
    return X


def _check_role(omega_ry):
    z = complex(omega_ry)
    if z.real != 0.0:
        raise ValueError(
            "GATE high_band_real_axis: got a real-axis role; the completion "
            "serves the imaginary-axis GN samples only")
    return z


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
    z = _check_role(omega_ry)
    t_role = time.perf_counter()
    if hb.get("compressed") is not None:
        from .screening_compressed import wedge_corrections
        corr = wedge_corrections(hb["compressed"], z, stats=hb["stats"], role=role)
    else:
        corr = [_correction(hb, iq, z, role, jnp.linalg.norm(V_wedge[iq]))
                for iq in range(len(hb["fields"]))]
    face = V_wedge.sharding
    dB = jax.jit(lambda *xs: jnp.stack(xs), out_shardings=face)(*corr)
    dB, removed = hb["policy"].project_fixed_q(dB, q_full_idx)
    B_H = jax.jit(lambda v, d: v + d, out_shardings=face)(V_wedge, dB)
    if hb.get("lg_project") is not None:
        def rel(f):
            Pf = hb["lg_project"](f)
            return float(jax.device_get(jnp.max(jnp.linalg.norm(Pf - f, axis=(1, 2)) / jnp.maximum(
                jnp.linalg.norm(f, axis=(1, 2)), 1e-300))))
        log.info(f"  [high-band] W[{role}] little-group/fixed-q asymmetry |P X - X|/|X| "
                 f"(max over q): B_H {rel(B_H):.3e}, B_H - V {rel(dB):.3e}, V {rel(V_wedge):.3e}")
    log.info(f"  [high-band] W[{role}] B_H on {len(corr)} wedge q in "
             f"{time.perf_counter() - t_role:.2f} s"
             + ("" if removed is None else f"; fixed-q anti-Theta removed {removed:.2e}"))
    return B_H


def bare_operand_1q(V_row, hb, iq: int, *, omega_ry: complex, q_full_idx, role: str):
    """B_H(z) of (S4) at ONE wedge row: the host-staged route's per-q Dyson operand.

    ``V_row``: (1, mu_pad, mu_pad) bare V of wedge row ``iq`` (device, the
    Tier-2 1-q layout); ``q_full_idx``: the full ``sym.q_irr_full_idx`` (row
    ``iq`` is used).  Same correction and fixed-q projection as
    :func:`bare_operand` applied row by row (the projection is row-separable),
    so the operand equals the resident one's row ``iq``.
    """
    z = _check_role(omega_ry)
    _gate_v_row(hb, iq, V_row)
    if hb.get("compressed") is not None:
        raise ValueError(
            "GATE high_band_host_staged_compressed: screening_high_band = compressed "
            "builds every wedge q in one pass and has no per-q host-staged operand yet; "
            "fix: screening_host_staging = resident, or use the sternheimer backend")
    X = _correction(hb, iq, z, role, jnp.linalg.norm(V_row[0]))
    face = V_row.sharding
    dB = jax.jit(lambda x: x[None], out_shardings=face)(X)
    q_idx = np.asarray(q_full_idx)[iq:iq + 1]
    dB, _ = hb["policy"].project_fixed_q(dB, q_idx)
    return jax.jit(lambda v, d: v + d, out_shardings=face)(V_row, dB)


#: screening_high_band value -> gw.high_band_response backend.
_BACKENDS = {"chebyshev": "chebyshev", "sternheimer": "cg"}    # compressed: no action


def _resolve_path(config, path: str) -> str:
    if not path or os.path.isabs(path):
        return path
    return os.path.join(getattr(config, "input_dir", "") or ".", path)


def _chi_high_provider(wfn, meta, config, fields, *, context_only: bool = False,
                       mesh=None):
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
    if context_only:
        return _high_band_context(hbr, wfn, meta, config, fields)
    return chi_action_on_spheres(
        hbr, _high_band_context(hbr, wfn, meta, config, fields), fields,
        backend=_BACKENDS[high_band_mode(config)],
        tol=float(config.screening.high_band_tol),
        maxiter=int(config.screening.high_band_inner_max_iter),
        field_block=int(config.screening.high_band_field_block) or None,
        max_degree=int(config.screening.high_band_max_degree), mesh=mesh)


def _high_band_context(hbr, wfn, meta, config, fields):
    """``gw.high_band_response`` context on the wedge q of ``fields`` (gates the retained set)."""
    n_ret = int(meta.b_id_4_chi_user)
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
    return ctx


def chi_action_on_spheres(hbr, ctx, fields, *, backend, tol, maxiter, field_block,
                          max_degree: int = 5000, mesh=None):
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

    ``mesh`` (the run's device mesh): with more than one device the action runs
    on K's multi-device kernels (``apply_chi_high(mesh=)``: target-k rows
    sharded over every device, one psum of the density per field block), so a
    multi-process run applies chi_H once over all ranks instead of handing a
    process-spanning field block to a single-device executable; the fields
    and the result are replicated, as the Galerkin glue holds them.  One
    device: the single-device kernel, unchanged.
    """
    multi = mesh is not None and int(mesh.devices.size) > 1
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
                                       return_info=True, **({"mesh": mesh} if multi else {}))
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


def _little_group_projector(meta, sym, mesh_xy, full_rows):
    """Debug (lane L3): the tangential consumer's little-group + fixed-q TRS projection
    on wedge fields (agent P's ``ppm_modes.little_group_projector``, sgw/P2 c27529d91);
    None when it cannot be built here."""
    try:
        from file_io.tangential_store import _IDENTITY_KEYS, _metadata
        from .mpa.sigma import _tangential_panel_realizer
        from .tangential_screening import _tangential_tables
        basis = meta.mu_basis
        tables = _tangential_tables(meta, sym, basis.canonical_indices, basis.lattice)
        rows = np.asarray(full_rows, np.int64)
        if not np.array_equal(np.asarray(tables["q_irr_full_idx"], np.int64), rows):
            return None
        header = _metadata(meta, tables, dict(operator_realization="little-group-reynolds-v1"),
                           {key: "gn-modes-projector" for key in _IDENTITY_KEYS}, ordered=False)
        realize = _tangential_panel_realizer(meta, header, (0, int(rows.size)),
                                             mesh_xy=basis.mesh_xy)
    except Exception as exc:                                  # noqa: BLE001
        log.info(f"  [high-band] asymmetry projector unavailable: {exc}")
        return None

    def project(field):
        return realize(field, jnp.swapaxes(field, -1, -2))[0]
    return project


def prepare(wfns, V_q, *, config, meta, sym, centroid_indices, mesh_xy, wfn=None,
            host_staged: bool = False):
    """Shared state of both GN roles: wedge, fields, chi_H action, knobs.

    Called once per screening by :func:`gw.screening.compute_screening`
    (resident) or :func:`gw.screening.compute_screening_model` before the
    host-staged route (``host_staged=True``: V may be host-spilled; the
    operand is then built one q at a time by :func:`bare_operand_1q` and the
    V identity gate runs per row); ``wfn`` is the run's WFN reader (the
    retained bands of the context).
    """
    from symmetry_maps import QirrOperator
    from .v_q_g_flat import q_wedge
    from common import collectives
    wedge = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                    context="W[high-band] q wedge")
    v_op = QirrOperator.of(V_q)
    v_spill = collectives.is_host_spill(v_op.values)
    refuse_runtime(sym=sym, use_ibz_w=wedge is not None,
                   v_is_spill=(v_spill and not host_staged))
    t0 = time.perf_counter()
    if host_staged:
        V_wedge = None
        fields = high_band_fields(None, config=config, meta=meta, sym=sym, wedge=wedge,
                                  mesh_xy=mesh_xy, mu_pad=int(v_op.values.shape[-1]))
    else:
        V_wedge = v_op.restrict(QirrOperator(values=None, **wedge[0])).values
        fields = high_band_fields(V_wedge, config=config, meta=meta, sym=sym,
                                  wedge=wedge, mesh_xy=mesh_xy)
    log.info(f"  [high-band] fields F = v^1/2 Z on {len(fields)} wedge q "
             f"(D = {min(f['F'].shape[0] for f in fields)}..."
             f"{max(f['F'].shape[0] for f in fields)}, m = {fields[0]['F'].shape[1]}) "
             f"in {time.perf_counter() - t0:.2f} s; backend {high_band_mode(config)}")
    t0 = time.perf_counter()
    compressed = None
    if high_band_mode(config) == "compressed":
        from . import screening_compressed
        compressed = screening_compressed.prepare_state(
            _chi_high_provider(wfn, meta, config, fields, context_only=True),
            fields, config, mesh=mesh_xy, sym=sym)
        apply_chi = None
    else:
        apply_chi = _chi_high_provider(wfn, meta, config, fields, mesh=mesh_xy)
    log.info(f"  [high-band] chi_H context in {time.perf_counter() - t0:.2f} s")
    scr = config.screening
    lg_project = None
    if os.environ.get("LORRAX_L3_ASYM", ""):      # debug: B_H little-group/TRS asymmetry
        lg_project = _little_group_projector(meta, sym, mesh_xy, wedge[0]["full_rows"])
    return dict(
        lg_project=lg_project,
        fields=fields, policy=wedge[1], apply_chi=apply_chi, compressed=compressed,
        tol=float(scr.high_band_tol),
        outer_max_iter=int(scr.high_band_outer_max_iter),
        stats=[], mesh_xy=mesh_xy, q_full_idx=np.asarray(sym.q_irr_full_idx),
        v_gated_all=not host_staged)
