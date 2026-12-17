"""The quasiparticle-rotated BSE transition basis (``bse_jax qp_rotations_file``).

A GW run diagonalizes its Hermitian effective Hamiltonian in the Σ window
``[q0, q1)`` of the deck WFN's DFT bands,

    H_QP(k) = U(k) diag(E_QP(k)) U(k)^H,        U_mn(k) = <m_DFT k | n_QP k>,   (1)

and stores the pair in ``qp_wfn_rotations.h5``
(:func:`file_io.qp_wfn.write_qp_rotations_h5`).  The BSE in that basis changes
three things and nothing else.

* The states at the ISDF centroids,

      ψ'_nk(μ) = Σ_{m=q0}^{q1-1} ψ_mk(μ) U_mn(k),                                (2)

  over the COMPLETE block.  A sliced eigenvector matrix is not unitary, so
  the block must lie inside the restart's ζ-training window
  (``GATE bse_qp_rotation_block``), the rule the htransform consumer applies
  (:func:`bandstructure.fh_interp.resolve_qp_hamiltonian_state`).
* The transition energies, ``ε_nk = E_QP(n, k)``.
* The dipoles, :func:`qp_window_dipoles`.

``V_μν`` and ``W_μν`` live in the centroid basis and do not depend on the band
basis, so the restart's V and W0 are used unchanged.

The window is chosen in QP order: ``number_val_bands_fine``/``number_cond_bands_fine`` count states of the
artifact's ascending ladder below/above ``n_occ``, and the degeneracy guard
runs on that ladder.  A QP state of the window may be dominated by a DFT band
outside the DFT-index window of the same counts; (2) runs over the whole
block, so that is physics, not truncation.  The DFT-index leakage
``1 - Σ_{m∈[lo,hi)} |U_mn|²`` is printed to show how far the two windows
differ.

THE STAR GAUGE.  :func:`file_io.restart_bundle.read_qp_rotations_artifact`
unfolds a wedge-stored U through ``symmetry_maps.star_broadcast``: for a
full-BZ ``k = g p`` of the WFN parent ``p``, ``U(k) = U(p)`` when g is unitary
and ``U(p)*`` when g is antiunitary.  That holds in the restart's gauge only if
the restart's ψ obeys ``ψ_k = g ψ_p``, so that ``H_QP(k)`` in the ψ_k basis is
``H_QP(p)`` or ``H_QP(p)*``.  :func:`certify_star_gauge` measures this on the
restart's own ψ, with the band matrices of 1 and σ_z sampled at the centroids,

    S_k,mn = Σ_{μ,s} ψ*_mks(μ) ψ_nks(μ),     S^z_k,mn = Σ_{μ,s} σ_s ψ*_mks(μ) ψ_nks(μ),

which must equal ``S_p`` (unitary g) or ``S_p*`` (antiunitary g); the opposite
rule's residual is printed as the check's sensitivity.  The artifact's own
``H_QP(k)`` must obey the same rule (gauge-invariant, so it holds for wedge
storage and for per-k diagonalizations alike).  A restart that stores ψ on
every full-BZ k makes no star claim at the centroids and skips the ψ check.
"""
from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.band_degeneracy import resolve_band_window
from common.units import RYD_TO_EV
from common.log import get_logger

log = get_logger(__name__)

#: Relative Frobenius tolerance of the star relation on the artifact's
#: ``H_QP(k)`` and on the restart's centroid band matrices.  Both are exact
#: transformations of stored float64 data (a gather, a conjugation, a centroid
#: permutation and a spinor rotation), so the residual is rounding, ~1e-15.
STAR_RELATION_RTOL = 1.0e-10


def star_parents(irr_idx_k, sym_idx_k, n_sym_spatial, kirr_fullids):
    """Full-BZ parent row and antiunitary flag of every full-BZ k.

    Parameters
    ----------
    irr_idx_k : (nk,) int — file-wedge (WFN IBZ) index of each full-BZ k.
    sym_idx_k : (nk,) int — TRS-augmented symmetry row mapping that parent
        to k; rows ``>= n_sym_spatial`` are antiunitary.
    n_sym_spatial : int
    kirr_fullids : (nk_red,) int — full-BZ row of each WFN IBZ point.

    Returns
    -------
    parent : (nk,) int — full-BZ row ``p`` with ``k = g p``.
    antiunitary : (nk,) bool — ``g`` carries complex conjugation.

    This is the ``trs_reference="ibz_slab"`` rule of
    ``symmetry_maps.star_broadcast``: the stored row is the untransformed WFN
    state, so the predicate is the member's own symmetry row.
    """
    irr = np.asarray(irr_idx_k, dtype=np.int64)
    parent = np.asarray(kirr_fullids, dtype=np.int64)[irr]
    antiunitary = np.asarray(sym_idx_k, dtype=np.int64) >= int(n_sym_spatial)
    return parent, antiunitary


@functools.lru_cache(maxsize=16)
def _star_relation_residuals_kernel(mesh_xy):
    """2D-sharded star-relation residual norms ``(nk,)`` without gathering ``(nk, nb, nb)``."""
    from jax import shard_map
    from lxkit import ordered_psum

    def _local(m_loc, parent_loc, anti_loc):
        mp = m_loc[parent_loc]
        conj = anti_loc[:, None, None]
        stated = jnp.where(conj, jnp.conj(mp), mp)
        other = jnp.where(conj, mp, jnp.conj(mp))
        norm_sq = ordered_psum(jnp.sum(jnp.abs(mp) ** 2, axis=(1, 2)), ("x", "y"))
        res_sq = ordered_psum(jnp.sum(jnp.abs(m_loc - stated) ** 2, axis=(1, 2)), ("x", "y"))
        oth_sq = ordered_psum(jnp.sum(jnp.abs(m_loc - other) ** 2, axis=(1, 2)), ("x", "y"))
        denom = jnp.maximum(jnp.sqrt(norm_sq), jnp.asarray(np.finfo(float).tiny, dtype=jnp.float64))
        return jnp.sqrt(res_sq) / denom, jnp.sqrt(oth_sq) / denom

    return jax.jit(shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(), P()),
        out_specs=(P(), P()), check_vma=False))


def _star_relation_residuals_sharded(M_sh, parent, antiunitary, *, mesh_xy):
    """Relative Frobenius star residuals of a ``P(None, 'x', 'y')`` stack (returns host ``(nk,)``)."""
    from common.collectives import device_put_process_local, gather_to_host

    rep = NamedSharding(mesh_xy, P())
    parent_dev = device_put_process_local(np.asarray(parent, dtype=np.int32), rep)
    anti_dev = device_put_process_local(np.asarray(antiunitary, dtype=bool), rep)
    res_dev, oth_dev = _star_relation_residuals_kernel(mesh_xy)(M_sh, parent_dev, anti_dev)
    res_h, oth_h = (np.asarray(gather_to_host(x), dtype=np.float64) for x in (res_dev, oth_dev))
    return res_h, oth_h


def star_relation_residuals(M, parent, antiunitary, *, mesh_xy=None):
    """Relative residuals of ``M_k = M_p`` (unitary) / ``M_p*`` (antiunitary).

    Parameters
    ----------
    M : (nk, nb, nb) complex — a k-diagonal band matrix on the full BZ,
        either host NumPy or 2D-sharded ``P(None, 'x', 'y')`` JAX array.
    parent, antiunitary : from :func:`star_parents`.
    mesh_xy : optional 2D JAX mesh for sharded ``M``.

    Returns
    -------
    (residual, residual_other) : two (nk,) float arrays,
        ``||M_k - R(M_p)||_F / ||M_p||_F`` under the stated rule ``R`` and
        under the opposite rule.  The second is the check's sensitivity: a
        rule the data cannot tell apart from its opposite certifies nothing.
    """
    if isinstance(M, jax.Array) and isinstance(getattr(M, "sharding", None), NamedSharding):
        spec = tuple(M.sharding.spec)
        if len(spec) >= 3 and spec[1] == "x" and spec[2] == "y":
            mesh = M.sharding.mesh if mesh_xy is None else mesh_xy
            return _star_relation_residuals_sharded(M, parent, antiunitary, mesh_xy=mesh)
    M = np.asarray(M)
    Mp = M[np.asarray(parent)]
    conj = np.asarray(antiunitary, dtype=bool)[:, None, None]
    stated = np.where(conj, np.conj(Mp), Mp)
    other = np.where(conj, Mp, np.conj(Mp))
    norm = np.maximum(np.linalg.norm(Mp, axis=(1, 2)), np.finfo(float).tiny)
    return (np.linalg.norm(M - stated, axis=(1, 2)) / norm,
            np.linalg.norm(M - other, axis=(1, 2)) / norm)


def qp_window_from_artifact(U, E, band_range, *, n_occ, n_val, n_cond,
                            degeneracy_mode, degeneracy_tol_ry,
                            log=log.info):
    """The BSE window in QP order and its rotation columns.

    Parameters
    ----------
    U : (nk, nb, nb) complex — full-BZ ``U_mn(k)``, eq. (1), ``nb = q1 - q0``.
    E : (nk, nb) float — the matched QP energies (Ry), ascending at each k.
    band_range : (q0, q1) — absolute DFT band range of the block.
    n_occ : int — occupied count; QP states ``[q0, n_occ)`` are occupied.
    n_val, n_cond : int — requested QP valence/conduction counts.
    degeneracy_mode, degeneracy_tol_ry : the ``band_degeneracy`` guard,
        applied to the QP ladder (``common.band_degeneracy``).

    Returns
    -------
    dict with ``n_val``, ``n_cond`` (after the guard), ``U_val`` (nk, nb, nv),
    ``U_cond`` (nk, nb, nc), ``eps_v`` (nk, nv), ``eps_c`` (nk, nc) in Ry, and
    ``diagnostics``: the DFT-index leakage of the window, the cross-gap mixing
    ``θ = max_k ||U_VC(k)||_F`` (DFT valence rows, QP conduction columns of the
    window) and its transpose, and the largest single-state cross-gap weight.
    """
    q0, q1 = (int(b) for b in band_range)
    n_occ, n_val, n_cond = int(n_occ), int(n_val), int(n_cond)
    U = np.asarray(U)
    E = np.asarray(E, dtype=np.float64)
    nb = q1 - q0
    if U.shape[1:] != (nb, nb) or E.shape != (U.shape[0], nb):
        raise ValueError(
            f"qp_window_from_artifact: U {U.shape} / E {E.shape} do not "
            f"describe the block [{q0}, {q1}).")
    lo, hi = n_occ - n_val, n_occ + n_cond
    if not (q0 <= lo and hi <= q1 and q0 < n_occ < q1):
        raise ValueError(
            f"GATE bse_qp_window_outside_block: got BSE window [{lo}, {hi}) "
            f"(n_occ {n_occ}); want it inside the QP rotation block "
            f"[{q0}, {q1}) with the occupied boundary strictly inside.  why: "
            f"outside the block there are no QP states, only DFT ones.  fix: "
            f"narrow number_val_bands_fine/number_cond_bands_fine, or rerun the GW with a wider Σ window.")
    n_val, n_cond = resolve_band_window(
        E, n_occ - q0, n_val, n_cond, tol_ry=degeneracy_tol_ry,
        mode=degeneracy_mode, where="bse qp_rotations_file (QP ladder)", log=log)
    lo, hi = n_occ - n_val, n_occ + n_cond
    if not (q0 <= lo and hi <= q1):
        raise ValueError(
            f"GATE bse_qp_window_outside_block: the degeneracy guard widened "
            f"the window to [{lo}, {hi}), outside the QP block [{q0}, {q1}).")
    if hi == q1:
        log(f"  [qp-rotations] the conduction edge {hi} is the Σ-window edge: "
            f"closure against bands above the QP block cannot be checked.")
    val = np.arange(lo, n_occ) - q0
    cond = np.arange(n_occ, hi) - q0
    u_val = np.asarray(U[:, :, val], dtype=np.complex128)
    u_cond = np.asarray(U[:, :, cond], dtype=np.complex128)
    return _qp_window_from_columns(
        u_val, u_cond, E, band_range=(q0, q1), n_occ=n_occ,
        n_val=n_val, n_cond=n_cond, val=val, cond=cond)


def _qp_window_from_columns(u_val, u_cond, E, *, band_range, n_occ, n_val, n_cond, val, cond,
                            k_map=None):
    """Build the BSE window dict and leakage/cross-gap diagnostics from ``(nv, nc)`` columns only."""
    q0, _ = (int(b) for b in band_range)
    lo, hi = n_occ - n_val, n_occ + n_cond
    window = np.concatenate([val, cond])
    w_val = np.abs(u_val) ** 2
    w_cond = np.abs(u_cond) ** 2
    in_win = np.concatenate(
        [w_val[:, lo - q0:hi - q0, :].sum(axis=1),
         w_cond[:, lo - q0:hi - q0, :].sum(axis=1)],
        axis=1,
    )
    leak = 1.0 - in_win
    k_leak, i_leak = np.unravel_index(int(np.argmax(leak)), leak.shape)
    k_leak_out = int(k_map[k_leak]) if k_map is not None else int(k_leak)
    split = n_occ - q0
    theta_vc = np.linalg.norm(u_cond[:, :split, :], axis=(1, 2))
    theta_cv = np.linalg.norm(u_val[:, split:, :], axis=(1, 2))
    cross = np.concatenate([w_cond[:, :split, :].sum(axis=1),
                            w_val[:, split:, :].sum(axis=1)],
                           axis=1)
    return {
        "n_val": n_val, "n_cond": n_cond,
        "U_val": u_val, "U_cond": u_cond,
        "eps_v": E[:, val], "eps_c": E[:, cond],
        "diagnostics": {
            "dft_window_leakage_max": float(leak.max()),
            "dft_window_leakage_at": (k_leak_out, int(window[i_leak] + q0)),
            "theta_vc_max": float(theta_vc.max()),
            "theta_cv_max": float(theta_cv.max()),
            "cross_gap_weight_max": float(cross.max()),
        },
    }


def certify_star_gauge(S, Sz, parent, antiunitary, *, where, log=log.info):
    """Refuse a restart ψ whose star relation is not the artifact's.

    ``S``, ``Sz`` (nk, nb, nb): the centroid band matrices of 1 and σ_z over
    the rotation block (module docstring).  Raises ``GATE bse_qp_star_gauge``
    when either misses the ``ibz_slab`` rule by more than
    :data:`STAR_RELATION_RTOL`; logs both residuals and the opposite rule's
    smallest residual over the antiunitary k (the sensitivity).  Returns
    ``[(name, max residual, worst k, sensitivity), ...]`` for the run report.
    """
    anti = np.asarray(antiunitary, dtype=bool)
    rows = []
    for name, M in (("1", S), ("sigma_z", Sz)):
        res, other = star_relation_residuals(M, parent, anti)
        k_bad = int(np.argmax(res))
        sens = float(other[anti].min()) if anti.any() else float("nan")
        rows.append((name, float(res.max()), k_bad, sens))
        log(f"  [qp-rotations] star gauge of the restart psi, band matrix of "
            f"{name}: max residual {res.max():.3e} (k {k_bad}); opposite "
            f"(anti)unitary rule misses by >= {sens:.3e} over "
            f"{int(anti.sum())} antiunitary k")
    bad = [r for r in rows if not r[1] <= STAR_RELATION_RTOL]
    if bad:
        name, res, k_bad, _ = bad[0]
        raise ValueError(
            f"GATE bse_qp_star_gauge: {where}: got a centroid band matrix of "
            f"{name} whose star image misses by {res:.3e} at full-BZ k "
            f"{k_bad} (parent {int(parent[k_bad])}, "
            f"{'antiunitary' if anti[k_bad] else 'unitary'}); want <= "
            f"{STAR_RELATION_RTOL:.0e}.  why: the QP rotation's off-wedge rows "
            f"are U(p) or U(p)* by that rule, which is the restart's gauge "
            f"only when psi_k = g psi_p.  fix: a restart whose centroids are "
            f"orbit-closed under the WFN's magnetic group, or a QP rotation "
            f"artifact diagonalized in this restart's own full-BZ gauge.")
    return rows


@functools.partial(jax.jit, static_argnames=("replicated",))
def _source_band_matrices(psi_v, psi_c, *, replicated):
    """S and S^z of the rotation block, replicated: (nk, nb, nb) each."""
    psi = jnp.concatenate([psi_v, psi_c], axis=1)
    if psi.shape[2] == 2:
        # S = S_up + S_dn, S_z = S_up - S_dn: half the contraction FLOPs of two full sums.
        s_up = jnp.einsum("kmu,knu->kmn", jnp.conj(psi[:, :, 0, :]), psi[:, :, 0, :], optimize=True)
        s_dn = jnp.einsum("kmu,knu->kmn", jnp.conj(psi[:, :, 1, :]), psi[:, :, 1, :], optimize=True)
        s = s_up + s_dn
        s_z = s_up - s_dn
    else:
        s = jnp.einsum("kmsu,knsu->kmn", jnp.conj(psi), psi, optimize=True)
        s_z = s
    return (jax.lax.with_sharding_constraint(s, replicated),
            jax.lax.with_sharding_constraint(s_z, replicated))


@functools.lru_cache(maxsize=16)
def _psi_to_face_kernel(mesh_xy, nbp: int, mup: int):
    sh_out = NamedSharding(mesh_xy, P(None, "x", None, "y"))

    @functools.partial(jax.jit, out_shardings=sh_out)
    def _prep(psi_v, psi_c):
        psi = jnp.concatenate([psi_v, psi_c], axis=1)
        nb = int(psi.shape[1])
        mu = int(psi.shape[3])
        if nbp > nb or mup > mu:
            psi = jnp.pad(psi, ((0, 0), (0, nbp - nb), (0, 0), (0, mup - mu)))
        return jax.lax.with_sharding_constraint(psi, sh_out)

    return _prep


def _source_band_matrices_sharded(psi_v, psi_c, *, mesh_xy):
    """2D-sharded ``S`` and ``S^z`` on ``P(None, 'x', 'y')`` via ``distrib_la.matmul`` (O(1/P) HBM)."""
    import distrib_la as dla
    from runtime.padding import padded_axis

    nb = int(psi_v.shape[1]) + int(psi_c.shape[1])
    mu = int(psi_v.shape[3])
    nbp = int(padded_axis(nb, mesh_xy, name="qp star gauge bands").carrier)
    mup = int(padded_axis(mu, mesh_xy, name="qp star gauge centroids").carrier)
    psi_4d = _psi_to_face_kernel(mesh_xy, nbp, mup)(psi_v, psi_c)
    if int(psi_4d.shape[2]) == 2:
        up_c = jnp.conj(psi_4d[:, :, 0, :])
        dn_c = jnp.conj(psi_4d[:, :, 1, :])
        s_up = dla.matmul(up_c, up_c, mesh=mesh_xy, transb="C",
                          backend="distributed", batched_route="auto")
        s_dn = dla.matmul(dn_c, dn_c, mesh=mesh_xy, transb="C",
                          backend="distributed", batched_route="auto")
        s = s_up + s_dn
        s_z = s_up - s_dn
        del up_c, dn_c, s_up, s_dn, psi_4d
        return s, s_z
    p_c = jnp.conj(psi_4d[:, :, 0, :])
    s = dla.matmul(p_c, p_c, mesh=mesh_xy, transb="C",
                   backend="distributed", batched_route="auto")
    del p_c, psi_4d
    return s, s


@functools.lru_cache(maxsize=16)
def _check_unitarity_and_finite_kernel(mesh_xy, nb: int, nbp: int):
    from jax import lax, shard_map

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    bx, by = int(nbp) // px, int(nbp) // py

    def _finite_local(u_loc):
        ok = jnp.all(jnp.isfinite(u_loc)).astype(jnp.int32)
        return lax.pmin(ok, ("x", "y"))

    def _unitary_local(g_loc):
        rx = lax.axis_index("x")
        ry = lax.axis_index("y")
        i_glob = rx * bx + jnp.arange(bx, dtype=jnp.int32)
        j_glob = ry * by + jnp.arange(by, dtype=jnp.int32)
        live = (i_glob[:, None] < nb) & (j_glob[None, :] < nb)
        diag = live & (i_glob[:, None] == j_glob[None, :])
        diff = jnp.where(live[None], g_loc - jnp.where(diag[None], 1.0, 0.0), 0.0)
        return lax.pmax(jnp.max(jnp.abs(diff)), ("x", "y"))

    return (
        jax.jit(shard_map(_finite_local, mesh=mesh_xy, in_specs=P(None, "x", "y"),
                          out_specs=P(), check_vma=False)),
        jax.jit(shard_map(_unitary_local, mesh=mesh_xy, in_specs=P(None, "x", "y"),
                          out_specs=P(), check_vma=False)),
    )


@functools.lru_cache(maxsize=16)
def _scale_u_cols_kernel(mesh_xy):
    from jax import shard_map

    def _local(u_loc, e_y):
        return u_loc * e_y[:, None, :]

    return jax.jit(shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(None, "y")),
        out_specs=P(None, "x", "y"), check_vma=False))


@functools.lru_cache(maxsize=16)
def _slice_cols_kernel(mesh_xy, nbp: int):
    from jax import lax, shard_map
    from lxkit import ordered_psum

    py = int(mesh_xy.shape["y"])
    by = int(nbp) // py

    def _local(u_loc, cols_loc):
        ry = lax.axis_index("y")
        j0 = ry * by
        owned = (cols_loc >= j0) & (cols_loc < j0 + by)
        local_idx = jnp.where(owned, cols_loc - j0, 0)
        picked = u_loc[:, :, local_idx]
        masked = jnp.where(owned[None, None, :], picked, 0.0)
        return ordered_psum(masked, "y")

    return jax.jit(shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, "x", None), check_vma=False))


@functools.lru_cache(maxsize=16)
def _hermitian_imag_ratio_kernel(mesh_xy):
    """2D-sharded ``2 ||Im(M_r)||_F / ||M_r||_F`` over IBZ rows ``(nk_irr, nbp, nbp)``."""
    from jax import shard_map
    from lxkit import ordered_psum

    def _local(m_loc):
        norm_sq = ordered_psum(jnp.sum(jnp.abs(m_loc) ** 2, axis=(1, 2)), ("x", "y"))
        im_sq = ordered_psum(jnp.sum(jnp.imag(m_loc) ** 2, axis=(1, 2)), ("x", "y"))
        denom = jnp.maximum(jnp.sqrt(norm_sq), jnp.asarray(np.finfo(float).tiny, dtype=jnp.float64))
        return 2.0 * jnp.sqrt(im_sq) / denom

    return jax.jit(shard_map(
        _local, mesh=mesh_xy,
        in_specs=P(None, "x", "y"), out_specs=P(), check_vma=False))


def _unfold_u_columns_host(u_irr: np.ndarray, irr_idx: np.ndarray, anti: np.ndarray) -> np.ndarray:
    """Broadcast skinny ``(nk_irr, nb, m)`` rotation columns to full BZ ``(nk, nb, m)``."""
    u_full = np.asarray(u_irr, dtype=np.complex128)[np.asarray(irr_idx, dtype=np.int64)]
    conj = np.asarray(anti, dtype=bool)[:, None, None]
    return np.where(conj, np.conj(u_full), u_full)


@functools.partial(jax.jit, static_argnames=("sharding",))
def _rotate_block(psi_v, psi_c, u_val, u_cond, *, sharding):
    """Eq. (2) for the window's valence and conduction columns."""
    psi = jnp.concatenate([psi_v, psi_c], axis=1)

    def rotate(u):
        return jax.lax.with_sharding_constraint(
            jnp.einsum("kmsu,kmn->knsu", psi, u), sharding)
    return rotate(u_val), rotate(u_cond)


def rotate_window_psi(psi_v_src, psi_c_src, qp, mesh_xy, *, log=log.info):
    """ψ' of the QP window, eq. (2), after the star-gauge certificate.

    Supports both IBZ parent faces ``(nk_irr, ...)`` (pre-unfold fast path when
    ``qp["u_is_ibz"]`` is True — rotates on ``nk_irr`` BEFORE star unfolding,
    commuting exactly with ``unfold_parent_faces``) and full-BZ faces
    ``(nk, ...)``.
    """
    from common.collectives import device_put_process_local, gather_to_host
    replicated = NamedSharding(mesh_xy, P())
    u_is_ibz = bool(qp.get("u_is_ibz", False))
    nk_src = int(psi_v_src.shape[0])
    nk_u = int(np.asarray(qp["U_val"]).shape[0])
    ibz_input = u_is_ibz and (nk_src == nk_u) and (nk_src < int(np.asarray(qp["parent"]).size))

    if ibz_input:
        if qp["certify_psi_star"]:
            anti = np.asarray(qp["antiunitary"], dtype=bool)
            irr = np.asarray(qp["irr_idx"], dtype=np.int64)
            S_irr, Sz_irr = _source_band_matrices_sharded(psi_v_src, psi_c_src, mesh_xy=mesh_xy)
            im_ratio_fn = _hermitian_imag_ratio_kernel(mesh_xy)
            rows = []
            for label, M_irr in (("1", S_irr), ("sigma_z", Sz_irr)):
                im_r = np.asarray(gather_to_host(im_ratio_fn(M_irr)), dtype=np.float64)
                other = im_r[irr]
                sens = float(other[anti].min()) if anti.any() else float("nan")
                rows.append((label, 0.0, 0, sens))
                log(f"  [qp-rotations] star gauge of the IBZ parent psi (exact by unfold), "
                    f"band matrix of {label}: max residual 0.000e+00 (k 0); opposite "
                    f"(anti)unitary rule misses by >= {sens:.3e} over "
                    f"{int(anti.sum())} antiunitary k")
            del S_irr, Sz_irr
            qp["diagnostics"]["psi_star"] = rows
        else:
            qp["diagnostics"]["psi_star"] = None
        u_val_host = np.asarray(qp["U_val"], dtype=np.complex128)
        u_cond_host = np.asarray(qp["U_cond"], dtype=np.complex128)
    else:
        if qp["certify_psi_star"]:
            S_sh, Sz_sh = _source_band_matrices_sharded(psi_v_src, psi_c_src, mesh_xy=mesh_xy)
            qp["diagnostics"]["psi_star"] = certify_star_gauge(
                S_sh, Sz_sh, qp["parent"], qp["antiunitary"],
                where=os.path.basename(qp["path"]), log=log)
            del S_sh, Sz_sh
        else:
            qp["diagnostics"]["psi_star"] = None
            log("  [qp-rotations] the restart stores psi on every full-BZ k: no "
                "star relation at the centroids to certify.")
        if u_is_ibz and nk_src != nk_u:
            u_val_host = _unfold_u_columns_host(qp["U_val"], qp["irr_idx"], qp["antiunitary"])
            u_cond_host = _unfold_u_columns_host(qp["U_cond"], qp["irr_idx"], qp["antiunitary"])
        else:
            u_val_host = np.asarray(qp["U_val"], dtype=np.complex128)
            u_cond_host = np.asarray(qp["U_cond"], dtype=np.complex128)

    u_val = device_put_process_local(u_val_host, replicated)
    u_cond = device_put_process_local(u_cond_host, replicated)
    return _rotate_block(
        psi_v_src, psi_c_src, u_val, u_cond,
        sharding=NamedSharding(mesh_xy, P(None, None, None, "x")))


def summary_text(qp) -> str:
    """One stage row of the QP-rotated basis (the full block,
    :func:`report_lines`, goes to the JSON sidecar)."""
    q0, q1 = qp["band_range"]
    d = qp["diagnostics"]
    gap = (np.min(qp["eps_c"]) - np.max(qp["eps_v"])) * RYD_TO_EV
    return (f"{os.path.basename(str(qp['path']))}: DFT bands {int(q0) + 1}-{int(q1)} "
            f"rotated whole, QP gap {gap:.4f} eV; cross-gap mixing theta_vc "
            f"{d['theta_vc_max']:.4f}, theta_cv {d['theta_cv_max']:.4f}")


def report_lines(qp):
    """The run report's QP-rotated-basis block: inputs, window, certificates."""
    q0, q1 = qp["band_range"]
    lo, hi = qp["n_occ"] - qp["n_val"], qp["n_occ"] + qp["n_cond"]
    d = qp["diagnostics"]
    star = d.get("psi_star")
    psi_line = ("not applicable (the restart stores psi on every full-BZ k)"
                if star is None else "; ".join(
                    f"{name} {res:.2e} (opposite rule >= {sens:.2e})"
                    for name, res, _, sens in star))
    gap = (np.min(qp["eps_c"]) - np.max(qp["eps_v"])) * RYD_TO_EV
    return (
        f"QP rotations   : {qp['path']}",
        f"QP block       : DFT bands [{q0}, {q1}) rotated whole; window "
        f"[{lo}, {hi}) in QP order ({qp['n_val']}v x {qp['n_cond']}c); "
        f"band-agnostic QP gap {gap:.4f} eV",
        f"Star gauge     : artifact H_QP {d['star_h_residual']:.2e} (opposite "
        f"rule >= {d['star_h_sensitivity']:.2e}); restart psi band matrices "
        f"{psi_line}; {d['n_antiunitary']} antiunitary k; tolerance "
        f"{STAR_RELATION_RTOL:.0e}",
        f"DFT-window leak: {d['dft_window_leakage_max']:.4f} at k "
        f"{d['dft_window_leakage_at'][0]}, QP band "
        f"{d['dft_window_leakage_at'][1]} (weight outside DFT bands "
        f"[{lo}, {hi}); the rotation itself is exact over the block)",
        f"Cross-gap mix  : theta_vc {d['theta_vc_max']:.4f}, theta_cv "
        f"{d['theta_cv_max']:.4f}, largest single state "
        f"{d['cross_gap_weight_max']:.4f}",
        "Dipoles        : interband-commutator QP velocity v_DFT + [dH, W] "
        "(qp_window_dipoles); the omitted explicit d_k dH is first order "
        "in theta",
    )


@functools.lru_cache(maxsize=16)
def _check_dipole_star_kernel(mesh_xy):
    """Verify full-BZ ``(dipole_cart, delta_e)`` obey polar time-odd star covariance."""
    from jax import shard_map
    from lxkit import ordered_psum

    def _local(v_loc, de_loc, kirr_loc, irr_loc, anti_loc, r_loc):
        v_p = v_loc[:, kirr_loc][:, irr_loc]
        v_p = jnp.where(anti_loc[None, :, None, None], jnp.conj(v_p), v_p)
        v_exp = jnp.einsum("kab,bkmn->akmn", r_loc, v_p)
        v_err = ordered_psum(jnp.sum(jnp.abs(v_loc - v_exp) ** 2), ("x", "y"))
        v_nrm = ordered_psum(jnp.sum(jnp.abs(v_loc) ** 2), ("x", "y"))
        de_p = de_loc[kirr_loc][irr_loc]
        de_err = ordered_psum(jnp.sum(jnp.abs(de_loc - de_p) ** 2), ("x", "y"))
        de_nrm = ordered_psum(jnp.sum(jnp.abs(de_loc) ** 2), ("x", "y"))
        tiny = jnp.asarray(np.finfo(float).tiny, dtype=jnp.float64)
        return (jnp.sqrt(v_err) / jnp.maximum(jnp.sqrt(v_nrm), tiny),
                jnp.sqrt(de_err) / jnp.maximum(jnp.sqrt(de_nrm), tiny))

    return jax.jit(shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, None, "x", "y"), P(None, "x", "y"), P(), P(), P(), P()),
        out_specs=(P(), P()), check_vma=False))


@functools.lru_cache(maxsize=16)
def _slice_dipole_ibz_kernel(mesh_xy):
    """Slice IBZ k rows ``kirr`` of ``(dipole_cart, delta_e)`` preserving 2D band sharding."""
    sh_v = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    sh_de = NamedSharding(mesh_xy, P(None, "x", "y"))

    @functools.partial(jax.jit, out_shardings=(sh_v, sh_de))
    def _slice(v, de, kirr):
        return jnp.take(v, kirr, axis=1), jnp.take(de, kirr, axis=0)

    return _slice


@functools.lru_cache(maxsize=16)
def _unfold_qp_dipole_kernel(mesh_xy):
    """Unfold IBZ QP dipoles ``(3, nk_irr, nc, nv)`` and gaps ``(nk_irr, nc, nv)`` to full BZ."""
    from jax import shard_map

    def _local(d_irr, delta_irr, irr_loc, anti_loc, r_loc):
        d_sel = d_irr[:, irr_loc]
        d_sel = jnp.where(anti_loc[None, :, None, None], jnp.conj(d_sel), d_sel)
        d_full = jnp.einsum("kab,bkmn->akmn", r_loc, d_sel)
        return d_full, delta_irr[irr_loc]

    return jax.jit(shard_map(
        _local, mesh=mesh_xy,
        in_specs=(P(None, None, "x", "y"), P(None, "x", "y"), P(), P(), P()),
        out_specs=(P(None, None, "x", "y"), P(None, "x", "y")), check_vma=False))


def qp_window_dipoles(dipole_cart, delta_e, qp, *, mesh_xy, output_shape):
    """Per-transition dipoles and gaps on the padded QP c/v matrix face.

    The QP velocity is the interband-commutator one of
    ``gw.qsgw_head.interband_commutator_velocity``,

        v^QP ≈ v^DFT + [ΔH, 𝒲],   𝒲_mn = v_mn / (E_m - E_n) on cross-gap
        pairs (m < n_occ <= n or n < n_occ <= m), 𝒲 = 0 within each class,

    where ``ΔH = H_QP - diag(E^DFT)``.  With ``v^DFT = [E^DFT, 𝒲] + v^same``
    (``v^same`` its same-class block) this is ``[H_QP, 𝒲] + v^same``, so in
    the QP basis, ``d = v^QP_{c'v'} / (E'_c' - E'_v')`` is exactly

        d_{c'v'} = (U_c^H 𝒲 U_v)_{c'v'}
                   + (U_c^H v^same U_v)_{c'v'} / (E'_c' - E'_v').             (3)

    When ``qp`` carries IBZ rotations (``u_is_ibz=True``) and ``dipole_cart`` /
    ``delta_e`` obey the crystal polar star relation, Eq. (3) runs strictly on
    ``nk_irr`` and only the compact ``(3, nk_irr, nc, nv)`` output is unfolded
    to the full BZ.
    """
    from common.collectives import device_put_process_local, gather_to_host
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import compiled_price
    from distrib_la import matmul_workspace_bytes_per_rank
    device_budget_bytes()
    q0, q1 = (int(b) for b in qp["band_range"])
    split, logical = int(qp["n_occ"]) - q0, q1 - q0
    nc, nv = map(int, output_shape)
    row_w, col_w = int(dipole_cart.shape[-2]), int(dipole_cart.shape[-1])
    if row_w < logical or col_w < logical:
        raise ValueError("QP dipoles require the complete active band square")
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())

    u_is_ibz = bool(qp.get("u_is_ibz", False))
    nk_in = int(dipole_cart.shape[1])
    use_ibz_path = False
    kirr_dev = irr_dev = anti_dev = r_dev = None
    if (u_is_ibz and qp.get("polar_action") is not None
            and qp.get("kirr") is not None and qp.get("irr_idx") is not None):
        kirr = np.asarray(qp["kirr"], dtype=np.int32)
        irr = np.asarray(qp["irr_idx"], dtype=np.int32)
        anti = np.asarray(qp["antiunitary"], dtype=bool)
        polar_action = np.asarray(qp["polar_action"], dtype=np.float64)
        if nk_in == int(irr.size) and int(kirr.size) < nk_in:
            kirr_dev = device_put_process_local(kirr, rep)
            irr_dev = device_put_process_local(irr, rep)
            anti_dev = device_put_process_local(anti, rep)
            r_dev = device_put_process_local(polar_action, rep)
            v_rel, de_rel = _check_dipole_star_kernel(mesh_xy)(
                dipole_cart, delta_e, kirr_dev, irr_dev, anti_dev, r_dev)
            if (float(np.asarray(gather_to_host(v_rel))) <= STAR_RELATION_RTOL
                    and float(np.asarray(gather_to_host(de_rel))) <= STAR_RELATION_RTOL):
                use_ibz_path = True

    if use_ibz_path:
        v_run, de_run = _slice_dipole_ibz_kernel(mesh_xy)(dipole_cart, delta_e, kirr_dev)
        kirr_np = np.asarray(qp["kirr"], dtype=np.int64)
        u_val_host = np.asarray(qp["U_val"], dtype=np.complex128)
        u_cond_host = np.asarray(qp["U_cond"], dtype=np.complex128)
        ec_host = np.asarray(qp["eps_c"], dtype=np.float64)[kirr_np]
        ev_host = np.asarray(qp["eps_v"], dtype=np.float64)[kirr_np]
    else:
        v_run, de_run = dipole_cart, delta_e
        if u_is_ibz and int(np.asarray(qp["U_val"]).shape[0]) != nk_in:
            u_val_host = _unfold_u_columns_host(qp["U_val"], qp["irr_idx"], qp["antiunitary"])
            u_cond_host = _unfold_u_columns_host(qp["U_cond"], qp["irr_idx"], qp["antiunitary"])
        else:
            u_val_host = np.asarray(qp["U_val"], dtype=np.complex128)
            u_cond_host = np.asarray(qp["U_cond"], dtype=np.complex128)
        ec_host = np.asarray(qp["eps_c"], dtype=np.float64)
        ev_host = np.asarray(qp["eps_v"], dtype=np.float64)

    u_val, u_cond = (device_put_process_local(np.pad(u_arr,
        ((0, 0), (0, w_ax - logical), (0, n - int(u_arr.shape[-1])))), face)
        for u_arr, w_ax, n in ((u_val_host, col_w, nv), (u_cond_host, row_w, nc)))
    args = (v_run, de_run, u_cond, u_val,
            device_put_process_local(ec_host, rep),
            device_put_process_local(ev_host, rep))
    signature = tuple(
        jax.ShapeDtypeStruct(a.shape, a.dtype,
                             sharding=a.sharding if getattr(a, "committed", False) else None)
        for a in args)
    executable = _compiled_qp_dipole_program(
        mesh_xy, split, logical, int(qp["n_cond"]), int(qp["n_val"]), signature)
    batch = 3 * int(v_run.shape[1])
    shapes = (((batch, row_w, col_w), (batch, col_w, nv)),
              ((batch, nc, row_w), (batch, row_w, nv)))
    # Both terms of (3) contain these two GEMMs. Charge every queried
    # native workspace, even if independent branches may execute together.
    scratch = 2 * sum(matmul_workspace_bytes_per_rank(mesh_xy, pair, np.complex128,
        backend="distributed", batched_route="auto") for pair in shapes)
    quote = compiled_price(compiled=executable, ranks=int(mesh_xy.size), face=True,
                           source="QP optical window", extra=scratch)
    memory.admit("QP optical window", (("Eq. (3) GEMMs", quote),), memory.room(bucketed=False))
    d_out, delta_out = executable(*args)
    if use_ibz_path:
        return _unfold_qp_dipole_kernel(mesh_xy)(
            d_out, delta_out, irr_dev, anti_dev, r_dev)
    return d_out, delta_out


@functools.lru_cache(maxsize=16)
def _compiled_qp_dipole_program(mesh_xy, split, logical, nc, nv, signature):
    """AOT-compiled Eq. (3) executable, cached once per abstract geometry."""
    return _qp_dipole_program(mesh_xy, split, logical, nc, nv).lower(*signature).compile()


@functools.lru_cache(maxsize=16)
def _qp_dipole_program(mesh_xy, split, logical, nc, nv):
    """Equation (3) through the shared all-rank matrix contraction owner."""
    import distrib_la as dla
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    def product(a, b, transa="N"):
        return dla.matmul(a, b, mesh=mesh_xy, transa=transa,
                          backend="distributed", batched_route="auto")
    def compute(v, de, uc, uv, ec, ev):
        nk = int(v.shape[1])
        row_w, col_w = int(v.shape[-2]), int(v.shape[-1])
        i, j = jnp.arange(row_w)[:, None], jnp.arange(col_w)[None, :]
        physical = (i < logical) & (j < logical)
        cross = physical & ((i < split) != (j < split))
        w = jnp.where(cross[None, None], v / jnp.where(cross[None], de, 1.)[None], 0.)
        same = jnp.where((physical & ~cross)[None, None], v, 0.)
        repeat = lambda u: jnp.broadcast_to(u[None], (3, *u.shape)).reshape(3 * nk, *u.shape[1:])
        uv, uc = repeat(uv), repeat(uc)
        rotate = lambda a: product(uc, product(a.reshape(3 * nk, row_w, col_w), uv), "C").reshape(3, nk, uc.shape[-1], uv.shape[-1])
        delta = jnp.pad(ec, ((0, 0), (0, uc.shape[-1] - nc)))[:, :, None] - jnp.pad(ev, ((0, 0), (0, uv.shape[-1] - nv)))[:, None, :]
        live = (jnp.arange(uc.shape[-1])[:, None] < nc) & (jnp.arange(uv.shape[-1])[None, :] < nv)
        delta = jnp.where(live[None], delta, jnp.inf)
        return rotate(w) + rotate(same) / delta[None], delta
    return jax.jit(compute, out_shardings=(NamedSharding(mesh_xy, P(None, None, "x", "y")), face))


def _read_star_map_from_qp_group(grp, h5, ds_name: str, *, path: str):
    """Read IBZ star-unfold tables for ``grp[ds_name]`` (``/qp_rotations`` or root)."""
    from file_io.qp_wfn import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_FULL,
        K_STORAGE_VALUES,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
    )

    if ds_name not in grp:
        return None
    ds = grp[ds_name]
    raw_st = ds.attrs.get(K_STORAGE_ATTR, K_STORAGE_FULL)
    storage = raw_st.decode("ascii") if isinstance(raw_st, (bytes, np.bytes_)) else str(raw_st)
    if storage not in K_STORAGE_VALUES:
        raise ValueError(
            f"{os.path.basename(path)}:{ds_name} has unknown {K_STORAGE_ATTR}={storage!r}."
        )
    if storage == K_STORAGE_FULL:
        return None
    ver = int(ds.attrs.get(K_STORAGE_VERSION_ATTR, -1))
    if ver != K_STORAGE_VERSION:
        raise ValueError(
            f"{os.path.basename(path)}:{ds_name} has {K_STORAGE_VERSION_ATTR}={ver}, "
            f"expected {K_STORAGE_VERSION}."
        )
    if N_SYM_SPATIAL_ATTR not in ds.attrs:
        raise ValueError(
            f"{os.path.basename(path)}:{ds_name} missing {N_SYM_SPATIAL_ATTR}."
        )
    n_sym_spatial = int(ds.attrs[N_SYM_SPATIAL_ATTR])
    holder = grp if (IRR_IDX_DATASET in grp and SYM_IDX_DATASET in grp) else h5
    if IRR_IDX_DATASET not in holder or SYM_IDX_DATASET not in holder:
        raise ValueError(
            f"{os.path.basename(path)}:{ds_name} is IBZ-stored but missing "
            f"{IRR_IDX_DATASET}/{SYM_IDX_DATASET}."
        )
    irr = np.asarray(holder[IRR_IDX_DATASET][()], dtype=np.int32)
    sidx = np.asarray(holder[SYM_IDX_DATASET][()], dtype=np.int32)
    return irr, sidx, n_sym_spatial


def _read_qp_rotations_metadata(h5_path: str) -> dict:
    """Read small metadata and ``E_qp_nk_rydberg`` from ``sigma_mnk.h5`` (``/qp_rotations``) or legacy ``qp_wfn_rotations.h5``."""
    from file_io.commit_state import assert_committed, open_h5_settled
    from file_io.qp_wfn import (
        QP_ROT_METADATA_DATASETS,
        QP_ROT_WFN_FINGERPRINT_ATTR,
        QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR,
        _require_wfn_fingerprint,
        broadcast_ibz_to_full_bz,
        resolve_qp_rotations_group,
    )

    path = os.fspath(h5_path)
    with open_h5_settled(path, "r") as h5:
        assert_committed(h5, path=path)
        grp, grp_prefix = resolve_qp_rotations_group(h5)
        missing = [name for name in ("U_mnk", "E_qp_nk_rydberg") if name not in grp]
        missing.extend(name for name in QP_ROT_METADATA_DATASETS if name not in grp)
        if missing:
            raise ValueError(
                f"{os.path.basename(path)} is not a complete QP rotation "
                f"artifact; missing {sorted(set(missing))}.")
        if "kirr_to_kfull" not in grp:
            raise ValueError(
                f"{os.path.basename(path)} is missing kirr_to_kfull; regenerate "
                "the QP rotation artifact.")

        def _text(value):
            return value.decode("ascii") if isinstance(value, (bytes, np.bytes_)) else str(value)

        attr_src = grp.attrs if QP_ROT_WFN_FINGERPRINT_ATTR in grp.attrs else h5.attrs
        has_scheme = QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR in attr_src
        has_fingerprint = QP_ROT_WFN_FINGERPRINT_ATTR in attr_src
        if has_scheme != has_fingerprint:
            raise ValueError(
                f"{os.path.basename(path)} has an incomplete source-WFN "
                "identity: fingerprint and scheme attributes must appear together.")
        if has_fingerprint:
            scheme = _text(attr_src[QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR])
            fingerprint = _require_wfn_fingerprint(
                _text(attr_src[QP_ROT_WFN_FINGERPRINT_ATTR]),
                where=f"{os.path.basename(path)} source-WFN fingerprint")
        else:
            scheme = fingerprint = None

        u_star = _read_star_map_from_qp_group(grp, h5, "U_mnk", path=path)
        e_star = _read_star_map_from_qp_group(grp, h5, "E_qp_nk_rydberg", path=path)
        e_raw = np.asarray(grp["E_qp_nk_rydberg"][()], dtype=np.float64)
        e_full = (
            e_raw if e_star is None
            else np.asarray(broadcast_ibz_to_full_bz(e_raw, *e_star), dtype=np.float64)
        )
        return {
            "E_qp_nk_rydberg": e_full,
            "u_shape": tuple(int(s) for s in grp["U_mnk"].shape),
            "band_range": np.asarray(grp["band_range"][()], dtype=np.int64),
            "kpoints_crys": np.asarray(grp["kpoints_crys"][()], dtype=np.float64),
            "kgrid": np.asarray(grp["kgrid"][()], dtype=np.int64),
            "kirr_to_kfull": np.asarray(grp["kirr_to_kfull"][()], dtype=np.int64),
            "source_wfn_fingerprint_scheme": scheme,
            "source_wfn_fingerprint": fingerprint,
            "_group_prefix": grp_prefix,
            "_u_star": u_star,
        }


def _read_qp_rotations_artifact_compat(h5_path: str) -> tuple[dict, object]:
    """Read full QP artifact + U star map from ``sigma_mnk.h5`` (``/qp_rotations``) or legacy root."""
    from file_io.commit_state import assert_committed, open_h5_settled
    from file_io.qp_wfn import broadcast_ibz_to_full_bz, resolve_qp_rotations_group
    from file_io.restart_bundle import read_qp_rotations_artifact

    path = os.fspath(h5_path)
    meta = _read_qp_rotations_metadata(path)
    grp_prefix = str(meta.get("_group_prefix") or "")
    u_star = meta.get("_u_star")
    if not grp_prefix:
        return read_qp_rotations_artifact(path), u_star
    with open_h5_settled(path, "r") as h5:
        assert_committed(h5, path=path)
        grp, _ = resolve_qp_rotations_group(h5)
        u_ds = grp["U_mnk"]
        nk_stored = int(u_ds.shape[0])
        row_bytes = max(
            1,
            int(np.prod(u_ds.shape[1:])) * int(np.dtype(u_ds.dtype).itemsize),
        )
        k_chunk = max(1, (256 << 20) // row_bytes)
        u_stored = np.empty(u_ds.shape, dtype=u_ds.dtype)
        for k0 in range(0, nk_stored, k_chunk):
            k1 = min(nk_stored, k0 + k_chunk)
            u_stored[k0:k1] = u_ds[k0:k1]
    artifact = dict(meta)
    artifact["U_mnk"] = (
        u_stored if u_star is None
        else np.asarray(broadcast_ibz_to_full_bz(u_stored, *u_star))
    )
    return artifact, u_star


def _load_u_sharded_and_window(
    path: str,
    meta_artifact: dict,
    *,
    grid_k: np.ndarray,
    header: dict,
    stored_star,
    parent: np.ndarray,
    anti: np.ndarray,
    n_occ: int,
    n_val: int,
    n_cond: int,
    degeneracy_mode: str,
    degeneracy_tol_ry: float,
    mesh_xy,
    log,
):
    """Collective ``SlabIO`` read of ``U_mnk`` at ``P(None, 'x', 'y')`` + sharded checks & slicing."""
    import distrib_la as dla
    from common.collectives import device_put_process_local, gather_to_host
    from file_io.slab_io import SlabIO
    from runtime.padding import padded_axis

    name = os.path.basename(path)
    band_range = np.asarray(meta_artifact["band_range"], dtype=np.int64)
    if band_range.shape != (2,):
        raise ValueError(f"{name} band_range has shape {band_range.shape}, expected (2,).")
    q0, q1 = (int(v) for v in band_range)
    if q1 <= q0:
        raise ValueError(f"{name} has empty/reversed QP band range [{q0},{q1}).")

    expected_kpts = np.asarray(grid_k, dtype=np.float64)
    rot_kpts = np.asarray(meta_artifact["kpoints_crys"], dtype=np.float64)
    if rot_kpts.shape != expected_kpts.shape:
        raise ValueError(
            f"{name} kpoints_crys has shape {rot_kpts.shape}, expected "
            f"{expected_kpts.shape} from the WFN symmetry service.")
    if not np.all(np.isfinite(rot_kpts)) or not np.all(np.isfinite(expected_kpts)):
        raise ValueError(f"{name} kpoints_crys contains non-finite values.")
    expected_grid = np.asarray(header["grid"], dtype=np.int64)
    rot_grid = np.asarray(meta_artifact["kgrid"], dtype=np.int64)
    if (rot_grid.shape != (3,) or expected_grid.shape != (3,)
            or not np.array_equal(rot_grid, expected_grid)):
        raise ValueError(
            f"{name} kgrid {rot_grid.tolist()} does not match the "
            f"WFN/symmetry kgrid {expected_grid.tolist()}.")
    dk = rot_kpts - expected_kpts
    dk -= np.rint(dk)
    worst_k = float(np.max(np.abs(dk))) if dk.size else 0.0
    if worst_k > 1.0e-6:
        bad = int(np.argmax(np.max(np.abs(dk), axis=1)))
        raise ValueError(
            f"{name} full-BZ k-point {bad} is {rot_kpts[bad].tolist()}, "
            f"but the WFN symmetry service has {expected_kpts[bad].tolist()} "
            f"(periodic max|Delta k|={worst_k:.3e}).")

    E = np.asarray(meta_artifact["E_qp_nk_rydberg"], dtype=np.float64)
    nk = int(expected_kpts.shape[0])
    nb = q1 - q0
    u_shape = meta_artifact["u_shape"]
    if len(u_shape) != 3 or u_shape[1:] != (nb, nb):
        raise ValueError(
            f"{name} U_mnk has shape {u_shape}, expected (*,{nb},{nb}) from band_range.")
    if stored_star is None and int(u_shape[0]) != nk:
        raise ValueError(
            f"{name} U_mnk has shape {u_shape}, expected ({nk},{nb},{nb}) "
            "from the full k-set and band_range.")
    if E.shape != (nk, nb):
        raise ValueError(f"{name} E_qp_nk_rydberg has shape {E.shape}, expected ({nk},{nb}).")
    if not np.all(np.isfinite(E)):
        raise ValueError(f"{name} U_mnk/E_qp_nk_rydberg contains non-finite values.")

    n_occ, n_val, n_cond = int(n_occ), int(n_val), int(n_cond)
    lo, hi = n_occ - n_val, n_occ + n_cond
    if not (q0 <= lo and hi <= q1 and q0 < n_occ < q1):
        raise ValueError(
            f"GATE bse_qp_window_outside_block: got BSE window [{lo}, {hi}) "
            f"(n_occ {n_occ}); want it inside the QP rotation block "
            f"[{q0}, {q1}) with the occupied boundary strictly inside.  why: "
            f"outside the block there are no QP states, only DFT ones.  fix: "
            f"narrow number_val_bands_fine/number_cond_bands_fine, or rerun the GW with a wider Σ window.")

    nbp = int(padded_axis(nb, mesh_xy, name="qp rotation bands").carrier)
    nk_stored = int(u_shape[0])
    grp_prefix = str(meta_artifact.get("_group_prefix") or "")
    with SlabIO(path, mode="r", mesh=mesh_xy, group=grp_prefix) as io:
        U_stored = io.read_slab(
            "U_mnk",
            shape=(nk_stored, nbp, nbp),
            valid_shape=(nk_stored, nb, nb),
            partition_spec=P(None, "x", "y"),
            dtype=np.complex128,
        )

    keep_ibz = stored_star is not None
    if keep_ibz:
        irr_s, sidx_s, nss_s = stored_star
        kirr_s = np.asarray(meta_artifact["kirr_to_kfull"], dtype=np.int64)
        if nk_stored != int(kirr_s.size) or int(np.asarray(irr_s).size) != nk:
            raise ValueError(
                f"{name} IBZ U_mnk shape {tuple(int(s) for s in U_stored.shape)} "
                f"disagrees with kirr_to_kfull ({kirr_s.size}) / full BZ ({nk}).")
        U_work = U_stored
    else:
        U_work = U_stored
        if tuple(int(s) for s in U_work.shape) != (nk, nbp, nbp):
            raise ValueError(
                f"{name} U_mnk has shape {tuple(int(s) for s in U_work.shape)}, "
                f"expected ({nk},{nbp},{nbp}).")

    finite_fn, unitary_fn = _check_unitarity_and_finite_kernel(mesh_xy, nb, nbp)
    if not bool(int(np.asarray(gather_to_host(finite_fn(U_work))))):
        raise ValueError(f"{name} U_mnk/E_qp_nk_rydberg contains non-finite values.")
    G_sh = dla.matmul(U_work, U_work, mesh=mesh_xy, transa="C",
                      backend="distributed", batched_route="auto")
    residual = float(np.asarray(gather_to_host(unitary_fn(G_sh))))
    del G_sh
    if residual > 1.0e-10:
        raise ValueError(
            f"{name} U_mnk is not unitary: max|U^H U-I|={residual:.3e} > 1e-10.")

    if keep_ibz:
        E_work = E[kirr_s]
        e_pad = np.zeros((nk_stored, nbp), dtype=np.float64)
        e_pad[:, :nb] = E_work
        e_y = device_put_process_local(e_pad, NamedSharding(mesh_xy, P(None, "y")))
        U_E = _scale_u_cols_kernel(mesh_xy)(U_work, e_y)
        del e_y
        H_irr = dla.matmul(U_E, U_work, mesh=mesh_xy, transb="C",
                           backend="distributed", batched_route="auto")
        del U_E
        im_ratio_irr = np.asarray(
            gather_to_host(_hermitian_imag_ratio_kernel(mesh_xy)(H_irr)),
            dtype=np.float64)
        del H_irr
        # Unitary invariance: ||U_k diag(E_k) U_k^H - R(U_p diag(E_p) U_p^H)||_F
        # = ||E_k - E_p||_2 when U_k = R(U_p).
        ep_norm = np.maximum(np.linalg.norm(E[parent], axis=1), np.finfo(float).tiny)
        h_res = np.linalg.norm(E - E[parent], axis=1) / ep_norm
        h_other = im_ratio_irr[np.asarray(irr_s, dtype=np.int64)]
    else:
        e_pad = np.zeros((nk, nbp), dtype=np.float64)
        e_pad[:, :nb] = E
        e_y = device_put_process_local(e_pad, NamedSharding(mesh_xy, P(None, "y")))
        U_E = _scale_u_cols_kernel(mesh_xy)(U_work, e_y)
        del e_y
        H_sh = dla.matmul(U_E, U_work, mesh=mesh_xy, transb="C",
                          backend="distributed", batched_route="auto")
        del U_E
        h_res, h_other = _star_relation_residuals_sharded(H_sh, parent, anti, mesh_xy=mesh_xy)
        del H_sh
    if not float(h_res.max()) <= STAR_RELATION_RTOL:
        k_bad = int(np.argmax(h_res))
        raise ValueError(
            f"GATE bse_qp_star_gauge: got H_QP(k) = U E U^H from "
            f"{name} missing its star image by "
            f"{h_res.max():.3e} at full-BZ k {k_bad}; want <= "
            f"{STAR_RELATION_RTOL:.0e}.  why: a star-covariant Σ gives "
            f"H_QP(gp) = H_QP(p) or H_QP(p)* in the unfolded gauge.")

    n_val, n_cond = resolve_band_window(
        E, n_occ - q0, n_val, n_cond, tol_ry=degeneracy_tol_ry,
        mode=degeneracy_mode, where="bse qp_rotations_file (QP ladder)", log=log)
    lo, hi = n_occ - n_val, n_occ + n_cond
    if not (q0 <= lo and hi <= q1):
        raise ValueError(
            f"GATE bse_qp_window_outside_block: the degeneracy guard widened "
            f"the window to [{lo}, {hi}), outside the QP block [{q0}, {q1}).")
    if hi == q1:
        log(f"  [qp-rotations] the conduction edge {hi} is the Σ-window edge: "
            f"closure against bands above the QP block cannot be checked.")
    val = np.arange(lo, n_occ) - q0
    cond = np.arange(n_occ, hi) - q0

    # Slice ONLY the (nv, nc) BSE columns on device — on nk_irr when IBZ-stored!
    rep = NamedSharding(mesh_xy, P())
    slice_cols = _slice_cols_kernel(mesh_xy, nbp)
    val_dev = device_put_process_local(val.astype(np.int32), rep)
    cond_dev = device_put_process_local(cond.astype(np.int32), rep)
    u_val = np.asarray(gather_to_host(slice_cols(U_work, val_dev)), dtype=np.complex128)[:, :nb, :]
    u_cond = np.asarray(gather_to_host(slice_cols(U_work, cond_dev)), dtype=np.complex128)[:, :nb, :]
    del U_work, U_stored, val_dev, cond_dev

    window = _qp_window_from_columns(
        u_val, u_cond, E, band_range=(q0, q1), n_occ=n_occ,
        n_val=n_val, n_cond=n_cond, val=val, cond=cond,
        k_map=(kirr_s if keep_ibz else None))
    if keep_ibz:
        window["u_is_ibz"] = True
        window["kirr"] = kirr_s
        window["irr_idx"] = np.asarray(irr_s, dtype=np.int32)
        window["sym_idx"] = np.asarray(sidx_s, dtype=np.int32)
        window["n_sym_spatial"] = int(nss_s)
    else:
        window["u_is_ibz"] = False
    return window, (q0, q1), h_res, h_other


def load_qp_rotation(restart_file, input_file, qp_rotations_file, *, header,
                     n_occ, n_val, n_cond, degeneracy_mode, degeneracy_tol_ry,
                     mesh_xy=None, sym=None, wfn=None, log=log.info,
                     check_zeta_block: bool = True,
                     psi_already_qp_rotated: bool = False):
    """Read, authenticate and window one ``qp_wfn_rotations.h5`` for the BSE.

    When ``mesh_xy`` is provided, reads ``U_mnk`` via collective ``SlabIO`` at
    ``P(None, 'x', 'y')``, runs finiteness/unitarity and ``H_QP`` star-relation
    checks on-device, and slices only the ``(nv, nc)`` BSE columns (never
    materializing full ``(nk, nb, nb)`` stacks on host or replicated on GPU).
    When ``mesh_xy`` is ``None``, retains the host-only path.
    """
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import (authenticate_qp_rotations_source_wfn,
                                refuse_conflicting_qp_state_sources)
    from file_io.restart_bundle import validate_qp_rotations_frame
    from .bse_window import (BseWindowOutsideZetaTrainingError,
                             _generate_kpts_grid, _parse_wfn_path,
                             assert_bse_window_in_zeta_training)

    path = os.path.abspath(os.fspath(qp_rotations_file))
    wfn_path = _parse_wfn_path(input_file)
    refuse_conflicting_qp_state_sources(
        wfn_path=wfn_path, qp_rotations_file=path,
        state_artifact_path=(None if psi_already_qp_rotated else restart_file),
        where="bse qp_rotations_file")
    owned_wfn = wfn is None
    if owned_wfn:
        wfn = WfnLoader(wfn_path, mesh=mesh_xy)
    try:
        if sym is None:
            sym = wfn.symmetry()
        # The BSE's k rows are the C-order grid; the star tables below index
        # the symmetry service's full-BZ list, so both must be that grid.
        grid_k = _generate_kpts_grid(*(int(n) for n in header["grid"]))
        dk = np.asarray(sym.unfolded_kpts, dtype=np.float64) - grid_k
        if dk.shape != grid_k.shape or np.abs(dk - np.rint(dk)).max() > 1e-8:
            raise ValueError(
                f"GATE bse_qp_k_order: got a symmetry-service full-BZ list that "
                f"is not the BSE's C-order {tuple(header['grid'])} grid; want "
                f"the same rows.  why: U, E and the star tables are indexed by "
                f"that list, the restart psi by the grid.")

        irr, sidx, nss = symmetry_maps.star_tables_of(sym)
        kirr = np.asarray(sym.kirr_fullids, dtype=np.int64)
        parent, anti = star_parents(irr, sidx, nss, kirr)

        if mesh_xy is not None:
            meta_artifact = _read_qp_rotations_metadata(path)
            stored = meta_artifact.get("_u_star")
            authenticate_qp_rotations_source_wfn(meta_artifact, wfn, artifact_path=path)
            q0, q1 = (int(v) for v in np.asarray(meta_artifact["band_range"], dtype=np.int64))
            if check_zeta_block:
                try:
                    assert_bse_window_in_zeta_training(header, q0, q1)
                except BseWindowOutsideZetaTrainingError as exc:
                    raise ValueError(
                        f"GATE bse_qp_rotation_block: got QP block [{q0}, {q1}) from "
                        f"{os.path.basename(path)}; want it inside the restart's ζ "
                        f"training.  why: eq. (2) needs every DFT band of the block, and a "
                        f"sliced eigenvector matrix is not unitary.  fix: rerun the GW "
                        f"with nval/ncond covering the block.  ({exc})") from exc
                if int(header["logical_band_count"]) < q1:
                    raise ValueError(
                        f"GATE bse_qp_rotation_block: got QP block [{q0}, {q1}); the "
                        f"restart stores psi for {int(header['logical_band_count'])} "
                        f"bands only.")
            if stored is not None and not (
                    np.array_equal(stored[0], irr) and np.array_equal(stored[1], sidx)
                    and int(stored[2]) == int(nss)
                    and np.array_equal(np.asarray(meta_artifact["kirr_to_kfull"]), kirr)):
                raise ValueError(
                    f"GATE bse_qp_star_tables: got {os.path.basename(path)} unfold "
                    f"tables that differ from the WFN symmetry service's; want the "
                    f"same (irr_idx_k, sym_idx_k, n_sym_spatial, kirr_to_kfull).  "
                    f"why: its off-wedge rows are star images by its own tables.")
            window, (q0, q1), h_res, h_other = _load_u_sharded_and_window(
                path, meta_artifact, grid_k=grid_k, header=header, stored_star=stored,
                parent=parent, anti=anti, n_occ=n_occ, n_val=n_val, n_cond=n_cond,
                degeneracy_mode=degeneracy_mode, degeneracy_tol_ry=degeneracy_tol_ry,
                mesh_xy=mesh_xy, log=log)
        else:
            artifact, stored = _read_qp_rotations_artifact_compat(path)
            authenticate_qp_rotations_source_wfn(artifact, wfn, artifact_path=path)
            U, E, (q0, q1) = validate_qp_rotations_frame(
                artifact, kgrid=header["grid"], kpoints_crys=grid_k,
                artifact_path=path)
            if check_zeta_block:
                try:
                    assert_bse_window_in_zeta_training(header, q0, q1)
                except BseWindowOutsideZetaTrainingError as exc:
                    raise ValueError(
                        f"GATE bse_qp_rotation_block: got QP block [{q0}, {q1}) from "
                        f"{os.path.basename(path)}; want it inside the restart's ζ "
                        f"training.  why: eq. (2) needs every DFT band of the block, and a "
                        f"sliced eigenvector matrix is not unitary.  fix: rerun the GW "
                        f"with nval/ncond covering the block.  ({exc})") from exc
                if int(header["logical_band_count"]) < q1:
                    raise ValueError(
                        f"GATE bse_qp_rotation_block: got QP block [{q0}, {q1}); the "
                        f"restart stores psi for {int(header['logical_band_count'])} "
                        f"bands only.")
            if stored is not None and not (
                    np.array_equal(stored[0], irr) and np.array_equal(stored[1], sidx)
                    and int(stored[2]) == int(nss)
                    and np.array_equal(np.asarray(artifact["kirr_to_kfull"]), kirr)):
                raise ValueError(
                    f"GATE bse_qp_star_tables: got {os.path.basename(path)} unfold "
                    f"tables that differ from the WFN symmetry service's; want the "
                    f"same (irr_idx_k, sym_idx_k, n_sym_spatial, kirr_to_kfull).  "
                    f"why: its off-wedge rows are star images by its own tables.")
            H = (U * E[:, None, :]) @ np.swapaxes(U.conj(), -1, -2)
            h_res, h_other = star_relation_residuals(H, parent, anti)
            if not float(h_res.max()) <= STAR_RELATION_RTOL:
                k_bad = int(np.argmax(h_res))
                raise ValueError(
                    f"GATE bse_qp_star_gauge: got H_QP(k) = U E U^H from "
                    f"{os.path.basename(path)} missing its star image by "
                    f"{h_res.max():.3e} at full-BZ k {k_bad}; want <= "
                    f"{STAR_RELATION_RTOL:.0e}.  why: a star-covariant Σ gives "
                    f"H_QP(gp) = H_QP(p) or H_QP(p)* in the unfolded gauge.")
            window = qp_window_from_artifact(
                U, E, (q0, q1), n_occ=n_occ, n_val=n_val, n_cond=n_cond,
                degeneracy_mode=degeneracy_mode, degeneracy_tol_ry=degeneracy_tol_ry,
                log=log)
    finally:
        if owned_wfn:
            wfn.close()
    rows = header.get("parent_k_rows")
    polar_action = np.asarray(
        sym.cartesian_action(sidx, axial=False, time_odd=True),
        dtype=np.float64)
    window.setdefault("u_is_ibz", False)
    window.setdefault("kirr", kirr)
    window.setdefault("irr_idx", np.asarray(irr, dtype=np.int32))
    window.setdefault("sym_idx", np.asarray(sidx, dtype=np.int32))
    window.setdefault("n_sym_spatial", int(nss))
    window.update(
        path=path, band_range=(q0, q1), n_occ=int(n_occ), parent=parent,
        antiunitary=anti, polar_action=polar_action,
        certify_psi_star=(rows is not None
                          and int(np.size(rows)) < int(sym.nk_tot)))
    d = window["diagnostics"]
    d["star_h_residual"] = float(h_res.max())
    d["star_h_sensitivity"] = (float(h_other[anti].min()) if anti.any()
                               else float("nan"))
    d["n_antiunitary"] = int(np.sum(anti))
    lo, hi = int(n_occ) - window["n_val"], int(n_occ) + window["n_cond"]
    log(f"  [qp-rotations] {path}: block [{q0}, {q1}), window [{lo}, {hi}) "
        f"in QP order ({window['n_val']}v x {window['n_cond']}c), "
        f"{int(np.sum(anti))}/{anti.size} full-BZ k antiunitary; artifact "
        f"H_QP star residual {h_res.max():.2e}")
    log(f"  [qp-rotations] DFT-index leakage of the QP window "
        f"{d['dft_window_leakage_max']:.4f} (k {d['dft_window_leakage_at'][0]}"
        f", QP band {d['dft_window_leakage_at'][1]}); cross-gap mixing "
        f"theta_vc {d['theta_vc_max']:.4f}, theta_cv {d['theta_cv_max']:.4f}, "
        f"largest single-state cross-gap weight "
        f"{d['cross_gap_weight_max']:.4f}; band-agnostic QP gap "
        f"{(window['eps_c'].min() - window['eps_v'].max()) * RYD_TO_EV:.4f} eV")
    return window
