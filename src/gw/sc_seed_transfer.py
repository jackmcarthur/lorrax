"""Distributed cross-geometry QSGW Hamiltonian transfer via exact plane-wave overlaps.

Projects a converged or intermediate QP Hamiltonian ``H_old = U diag(E_QP) U^H``
from a source mean-field ``WFN.h5`` onto a target ionic geometry's ``WFN.h5``
sharing the same Bravais lattice and k-grid (even when ionic displacement
breaks point-group symmetry and changes IBZ count/ordering):

    dH_old(k) = U_old(k) diag(E_QP^old(k)) U_old(k)^H - diag(E_DFT^old(k))
    S(k)_{m,n} = <psi_m^old(k_old) | psi_n^new(k_new)>
    dH_new(k) = S(k)^H dH_old(k) S(k)
    H_new(k)  = diag(E_DFT^new(k)) + dH_new(k)

Every O(N_b^2) matrix stays 2-D sharded on ``P(None, 'x', 'y')`` via
``distrib_la`` (``panel_matmul``, ``col_scale_face``, ``add_face_diagonal``,
``all_finite_face``, ``hermitian_part``, ``hermitian_part_checked``, ``on_face``),
``common.staged_reshard`` (``concatenate_sharded_axis``, ``permute_sharded_axis``),
``common.q_store``, ``SlabIO`` streaming of ``U_mnk``, and the canonical
``_sc_eigh_bands`` eigensolver.  No monolithic ``(nk, N_b, N_b)`` tensor is
ever materialized on host or replicated across ranks.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.host_spill import safe_delete
from common.kpoint_utils import match_kpoints_periodic
from common.log import get_logger
from common.units import RYD_TO_EV

log = get_logger("gw.sc_seed_transfer")

LATTICE_REL_TOL = 1.0e-6
KPOINT_MATCH_TOL = 1.0e-6
GVEC_OVERLAP_WARN_FRACTION = 0.90
OVERLAP_SMIN_REFUSE = 0.1
OVERLAP_SMIN_WARN = 0.7
OVERLAP_SMAX_REFUSE = 1.0 + 1.0e-4
OVERLAP_GRAM_NEG_TOL = -1.0e-6
HERMITICITY_TOL_RY = 1.0e-10
_MAX_MILLER_SPAN = 1_600_000
_GVEC_MATCH_K_CHUNK = 64


def _gate(gate_id: str, summary: str, got: str, want: str, why: str, fix: str) -> ValueError:
    """Format a structured LORRAX ``GATE <id>`` refusal exception."""
    return ValueError(
        f"GATE {gate_id}: {summary}\n"
        f"  got:  {got}\n  want: {want}\n  why:  {why}\n  fix:  {fix}"
    )


def _mask_rect(a, *, m_logical: int, n_logical: int):
    """Zero pad rows ``>= m_logical`` and cols ``>= n_logical`` on a 2D/stacked face."""
    rm = jnp.arange(a.shape[-2], dtype=jnp.int32) < int(m_logical)
    cm = jnp.arange(a.shape[-1], dtype=jnp.int32) < int(n_logical)
    return jnp.where(rm[:, None] & cm[None, :], a, jnp.zeros((), dtype=a.dtype))


# ---------------------------------------------------------------------------
# Exact full-BZ k-point bijection and umklapp Miller-index matching
# ---------------------------------------------------------------------------


def match_kpoints_full_bz(
    old_kpts: np.ndarray,
    new_kpts: np.ndarray,
    *,
    tol: float = KPOINT_MATCH_TOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the unique full-BZ bijection ``kf_new -> (kf_old, G0)`` modulo Z^3.

    Matches ``new_kpts[kf_new] - old_kpts[kf_old] == G0`` (with ``G0 in Z^3``)
    within ``tol`` in periodic crystal coordinates.  Returns
    ``(kf_old_for_new, g0_umklapp)`` with shapes ``(nk,)`` int64 and ``(nk, 3)`` int32.
    """
    old_arr = np.asarray(old_kpts, dtype=np.float64)
    new_arr = np.asarray(new_kpts, dtype=np.float64)
    if (old_arr.ndim != 2 or old_arr.shape[1] != 3
            or new_arr.ndim != 2 or new_arr.shape[1] != 3):
        raise _gate(
            "sc_seed_transfer_mismatch", "full-BZ k-point tables must have shape (nk, 3).",
            f"old={old_arr.shape}, new={new_arr.shape}", "matching (nk, 3) crystal k-point tables",
            "cross-geometry seeding maps every target k-point to its exact source counterpart.",
            "regenerate both WFN.h5 files on the same k-grid.",
        )
    if old_arr.shape[0] != new_arr.shape[0] or old_arr.shape[0] == 0:
        raise _gate(
            "sc_seed_transfer_mismatch", "full-BZ k-point counts differ.",
            f"nk_old={old_arr.shape[0]}, nk_new={new_arr.shape[0]}",
            "equal non-empty full-BZ k-point counts",
            "cross-geometry transfer requires a 1-to-1 full-BZ k-point bijection.",
            "use matching k-grids for both geometries.",
        )
    if not (np.all(np.isfinite(old_arr)) and np.all(np.isfinite(new_arr))):
        raise _gate(
            "sc_seed_transfer_mismatch", "non-finite k-point coordinates.",
            "NaN or Inf in k-point table", "finite crystal k-point coordinates",
            "umklapp matching requires finite crystal coordinates.",
            "verify both WFN.h5 headers are valid.",
        )
    try:
        idx, g0, _ = match_kpoints_periodic(
            new_arr, old_arr, sign=-1, tol=float(tol),
            require_bijection=True, return_umklapp=True,
        )
    except ValueError as exc:
        raise _gate(
            "sc_seed_transfer_mismatch", "full-BZ k-point mapping failed.",
            str(exc), f"1-to-1 bijection modulo Z^3 within tol={float(tol):.1e}",
            "plane-wave overlap S(k) is defined only between identical crystal k-points (mod Z^3).",
            "use matching k-grid and k-shift in both SCF/NSCF runs.",
        ) from exc
    return idx.astype(np.int64), g0.astype(np.int32)


def match_gvecs_umklapp(
    g_old: np.ndarray,
    g_new: np.ndarray,
    g0_shift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Match logical Miller indices ``g_old == g_new + g0_shift`` via int64 packing."""
    go = np.asarray(g_old, dtype=np.int64)
    gn = np.asarray(g_new, dtype=np.int64)
    g0 = np.asarray(g0_shift, dtype=np.int64).reshape(3)
    if go.ndim != 2 or go.shape[1] != 3 or gn.ndim != 2 or gn.shape[1] != 3:
        raise _gate(
            "sc_seed_transfer_gvecs", "G-vector tables must have shape (ng, 3).",
            f"g_old={go.shape}, g_new={gn.shape}", "(ng_old, 3) and (ng_new, 3) integer Miller tables",
            "exact plane-wave overlap requires valid integer Miller indices.",
            "verify both WFN.h5 files carry valid wfns/gvecs tables.",
        )
    if go.shape[0] == 0 or gn.shape[0] == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    gn_shifted = gn + g0[None, :]
    off = max(int(np.max(np.abs(go))), int(np.max(np.abs(gn_shifted))))
    span = 2 * off + 1
    if span > _MAX_MILLER_SPAN:
        raise _gate(
            "sc_seed_transfer_gvecs", "Miller-index span exceeds int64 packing ceiling.",
            f"span={span} (max |G|={off})", f"span <= {_MAX_MILLER_SPAN}",
            "unmasked FFT-box sentinel or corrupted G-vectors overflow base-span int64 packing.",
            "slice gvecs to ngk_valid before matching and verify WFN.h5.",
        )

    k_old = ((go[:, 0] + off) * span + (go[:, 1] + off)) * span + (go[:, 2] + off)
    k_new = (((gn_shifted[:, 0] + off) * span + (gn_shifted[:, 1] + off)) * span
             + (gn_shifted[:, 2] + off))
    if np.unique(k_old).size != k_old.size or np.unique(k_new).size != k_new.size:
        raise _gate(
            "sc_seed_transfer_gvecs", "duplicate Miller indices inside a WFN G-sphere.",
            f"old_unique={np.unique(k_old).size}/{k_old.size}, new_unique={np.unique(k_new).size}/{k_new.size}",
            "strictly unique Miller indices within each k-point sphere",
            "duplicate G-vectors corrupt plane-wave inner products.",
            "verify both WFN.h5 files and slice by ngk_valid.",
        )

    _, idx_old, idx_new = np.intersect1d(
        k_old, k_new, assume_unique=True, return_indices=True,
    )
    return idx_old.astype(np.int32), idx_new.astype(np.int32)


# ---------------------------------------------------------------------------
# Distributed overlap computation & singular-value validation
# ---------------------------------------------------------------------------


def compute_band_overlap_2d(
    old_wfn,
    new_wfn,
    *,
    kf_old: int,
    kf_new: int,
    idx_old: np.ndarray,
    idx_new: np.ndarray,
    ng_pad: int,
    nb_old: int,
    nb_new: int,
    mesh: Mesh,
    panel_bytes: int,
    _max_band_block: int | None = None,
) -> jax.Array:
    """Compute ``S_k[0, m, n] = <psi_m^old(kf_old) | psi_n^new(kf_new)>`` on ``P(None, 'x', 'y')``.

    Returns ``(1, nb_old_pad, nb_new_pad)`` complex128 on ``P(None, 'x', 'y')``
    with zeros outside ``[:nb_old, :nb_new]``.  Tiles outer band blocks only when
    needed and assembles tiles via ``common.staged_reshard.concatenate_sharded_axis``.
    """
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import panel_matmul
    from common.collectives import device_put_process_local
    from common.staged_reshard import concatenate_sharded_axis
    from runtime.padding import padded_axis
    from runtime.tiles import tile_units
    from .sc_iteration import _gather_and_alltoall_2d_kernel, _pad_index_array

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py:
        raise ValueError(f"compute_band_overlap_2d requires a square 2D mesh, got {px}x{py}.")
    p_dev = px * py
    ns, ng_p = int(old_wfn.nspinor), int(ng_pad)
    if ng_p <= 0 or ng_p % py != 0:
        raise ValueError(
            f"compute_band_overlap_2d: ng_pad={ng_p} must be a positive multiple of py={py}.")

    nb_old_i, nb_new_i = int(nb_old), int(nb_new)
    nb_old_pad = int(padded_axis(nb_old_i, p_dev, name="sc_seed_transfer.nb_old").carrier)
    nb_new_pad = int(padded_axis(nb_new_i, p_dev, name="sc_seed_transfer.nb_new").carrier)
    old_wfn.adopt_mesh(mesh)
    new_wfn.adopt_mesh(mesh)

    rep_sh = NamedSharding(mesh, P())
    face_spec = P(None, "x", "y")
    wfn_spec = P(None, ("x", "y"), None, None)
    gather_old = _gather_and_alltoall_2d_kernel(mesh, ng_p, ns, True)
    gather_new = _gather_and_alltoall_2d_kernel(mesh, ng_p, ns, False)

    max_ng = max(int(old_wfn.ngkmax), int(new_wfn.ngkmax), ng_p)
    total_groups = (nb_old_pad // p_dev) + (nb_new_pad // p_dev)
    if _max_band_block is not None:
        blk = max(p_dev, (int(_max_band_block) // p_dev) * p_dev)
        use_tiled = (nb_old_pad > blk) or (nb_new_pad > blk)
        bm, bn = min(nb_old_pad, blk), min(nb_new_pad, blk)
    else:
        fit_groups = tile_units(float(2 * ns * max_ng * 16), total_groups, floor=2)
        use_tiled = fit_groups < total_groups
        half = max(1, fit_groups // 2) if use_tiled else 0
        bm = min(nb_old_pad, half * p_dev) if use_tiled else nb_old_pad
        bn = min(nb_new_pad, half * p_dev) if use_tiled else nb_new_pad

    def _load_gather(wfn_obj, bands, kf: int, gather_fn, idx_dev):
        psi = wfn_obj.load(bands=bands, k=[int(kf)], sharding=wfn_spec, bispinor=False)
        try:
            return gather_fn(psi, idx_dev)
        finally:
            safe_delete(psi)

    idx_old_dev = idx_new_dev = None
    row_strips: list[jax.Array] = []
    try:
        idx_old_dev = device_put_process_local(_pad_index_array(idx_old, ng_p), rep_sh)
        idx_new_dev = device_put_process_local(_pad_index_array(idx_new, ng_p), rep_sh)

        if not use_tiled:
            a_2d = _load_gather(old_wfn, (0, nb_old_i), kf_old, gather_old, idx_old_dev)
            b_2d = None
            try:
                b_2d = _load_gather(new_wfn, (0, nb_new_i), kf_new, gather_new, idx_new_dev)
                return panel_matmul(
                    a_2d, b_2d, mesh=mesh, panel_bytes=int(panel_bytes), transa="N", transb="T",
                )
            finally:
                safe_delete(a_2d, b_2d)

        for m0 in range(0, nb_old_i, bm):
            a_2d = _load_gather(old_wfn, (m0, min(nb_old_i, m0 + bm)), kf_old, gather_old, idx_old_dev)
            row_tiles: list[jax.Array] = []
            try:
                for n0 in range(0, nb_new_i, bn):
                    b_2d = _load_gather(
                        new_wfn, (n0, min(nb_new_i, n0 + bn)), kf_new, gather_new, idx_new_dev,
                    )
                    try:
                        row_tiles.append(panel_matmul(
                            a_2d, b_2d, mesh=mesh, panel_bytes=int(panel_bytes),
                            transa="N", transb="T",
                        ))
                    finally:
                        safe_delete(b_2d)
                row_strips.append(
                    row_tiles.pop() if len(row_tiles) == 1
                    else concatenate_sharded_axis(row_tiles, axis=2, mesh=mesh, spec=face_spec)
                )
            finally:
                safe_delete(a_2d, *row_tiles)

        return (
            row_strips.pop() if len(row_strips) == 1
            else concatenate_sharded_axis(row_strips, axis=1, mesh=mesh, spec=face_spec)
        )
    finally:
        safe_delete(idx_old_dev, idx_new_dev, *row_strips)


def validate_overlap_singular_values(
    S_1k: jax.Array,
    *,
    nb_old: int,
    nb_new: int,
    mesh: Mesh,
    config,
    panel_bytes: int,
    print_fn=None,
    eigh_kind: str | None = None,
) -> tuple[float, float]:
    """Validate finiteness and singular values of ``S_1k`` on ``P(None, 'x', 'y')``."""
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import all_finite_face, hermitian_part, on_face, panel_matmul
    from .qsgw_density import _eigh_pad_sentinel_kernel
    from .sc_iteration import _resolve_sc_eigh, _sc_eigh_bands

    nb_old_i, nb_new_i = int(nb_old), int(nb_new)
    r = min(nb_old_i, nb_new_i)
    if r <= 0:
        raise _gate(
            "sc_seed_transfer_overlap", "empty active band overlap.",
            f"nb_old={nb_old_i}, nb_new={nb_new_i}", "nb_old > 0 and nb_new > 0",
            "cannot transfer a QP Hamiltonian across an empty subspace.",
            "verify band_range in both the seed and target deck.",
        )

    fin_dev = s_clean = gram_raw = gram_h = gram_eigh = evals_dev = None
    try:
        fin_dev = all_finite_face(S_1k, mesh=mesh)
        is_fin = bool(jax.device_get(fin_dev))
        safe_delete(fin_dev)
        fin_dev = None
        if not is_fin:
            raise _gate(
                "sc_seed_transfer_overlap", "non-finite entries in band overlap S(k).",
                "NaN or Inf in S(k)", "all finite overlap elements",
                "corrupted WFN coefficients invalidate Hamiltonian projection.",
                "inspect both WFN.h5 files for non-finite wavefunctions.",
            )

        m_pad, n_pad = int(S_1k.shape[1]), int(S_1k.shape[2])
        if m_pad != nb_old_i or n_pad != nb_new_i:
            s_clean = on_face(
                _mask_rect, NamedSharding(mesh, P(None, "x", "y")), S_1k,
                m_logical=nb_old_i, n_logical=nb_new_i,
            )
            s_arg = s_clean
        else:
            s_arg = S_1k

        if nb_new_i <= nb_old_i:
            gram_raw = panel_matmul(
                s_arg, s_arg, mesh=mesh, panel_bytes=int(panel_bytes), transa="C", transb="N",
            )
            r_pad = n_pad
        else:
            gram_raw = panel_matmul(
                s_arg, s_arg, mesh=mesh, panel_bytes=int(panel_bytes), transa="N", transb="C",
            )
            r_pad = m_pad
        safe_delete(s_clean)
        s_clean = None

        gram_h = hermitian_part(gram_raw, mesh=mesh)
        if gram_h is not gram_raw:
            safe_delete(gram_raw)
        gram_raw = None

        if r < r_pad:
            gram_eigh = _eigh_pad_sentinel_kernel(mesh, r, donate=True)(gram_h)
            gram_h = None
        else:
            gram_eigh, gram_h = gram_h, None

        if eigh_kind is None:
            say = print_fn if print_fn is not None else (lambda *_a, **_k: None)
            eigh_kind = _resolve_sc_eigh(r_pad, mesh, config, print_fn=say, nk=1)
        evals_dev, _ = _sc_eigh_bands(
            gram_eigh, kind=eigh_kind, mesh_xy=mesh, config=config, eigenvalues_only=True,
        )
        safe_delete(gram_eigh)
        gram_eigh = None
        lam = np.asarray(jax.device_get(evals_dev), dtype=np.float64)[0, :r]
    finally:
        safe_delete(fin_dev, s_clean, gram_raw, gram_h, gram_eigh, evals_dev)

    if not np.all(np.isfinite(lam)):
        raise _gate(
            "sc_seed_transfer_overlap", "non-finite Gram eigenvalues for S(k).",
            "NaN or Inf eigenvalue of S^H S", "finite singular values in [0.1, 1.0 + 1e-4]",
            "overlap eigensolve failed numerically.", "inspect both WFN.h5 files and retry.",
        )

    lam_min, lam_max = float(np.min(lam)), float(np.max(lam))
    if lam_min < OVERLAP_GRAM_NEG_TOL:
        raise _gate(
            "sc_seed_transfer_overlap", "overlap Gram matrix is not positive semidefinite.",
            f"min eig(S^H S) = {lam_min:.3e}", f"min eig(S^H S) >= {OVERLAP_GRAM_NEG_TOL:.1e}",
            "significantly negative Gram eigenvalue indicates numerical corruption in S(k) or eigh.",
            "verify both WFN.h5 files.",
        )

    sigma_min, sigma_max = float(np.sqrt(max(lam_min, 0.0))), float(np.sqrt(max(lam_max, 0.0)))
    if sigma_max > OVERLAP_SMAX_REFUSE:
        raise _gate(
            "sc_seed_transfer_overlap",
            "overlap singular value exceeds 1 (non-orthonormal WFN or pseudobands).",
            f"sigma_max(S) = {sigma_max:.6f}", f"sigma_max(S) <= {OVERLAP_SMAX_REFUSE:.6f}",
            "orthonormal plane-wave orbitals in matching lattices satisfy sigma_i <= 1.",
            "supply orthonormal DFT wavefunctions (exact PW basis, no stochastic pseudobands).",
        )
    if sigma_min < OVERLAP_SMIN_REFUSE:
        raise _gate(
            "sc_seed_transfer_overlap",
            "source and target active subspaces have insufficient overlap for safe QSGW transfer.",
            f"sigma_min(S) = {sigma_min:.6f} (sigma_max = {sigma_max:.6f})",
            f"sigma_min(S) >= {OVERLAP_SMIN_REFUSE:.2f}",
            "losing >99% band weight makes S^H dH_old S unreliable as a seed.",
            "use a closer reference geometry, enlarge the active window, or start from cold DFT.",
        )
    return sigma_min, sigma_max


# ---------------------------------------------------------------------------
# End-to-end cross-geometry QSGW Hamiltonian transfer
# ---------------------------------------------------------------------------


def _resolve_seed_wfn_path(input_dir: str, old_wfn_path: str, *, mesh: Mesh) -> str:
    """Resolve relative ``old_wfn_path`` against ``input_dir`` on rank 0."""
    from file_io.commit_state import rank0_read_payload

    def _resolve_r0() -> str:
        cand = os.fspath(old_wfn_path)
        return cand if os.path.isabs(cand) else os.path.abspath(os.path.join(os.fspath(input_dir), cand))

    return str(rank0_read_payload(
        input_dir, stage="sc.resolve_seed_wfn_path", read=_resolve_r0, mesh=mesh,
    ))


def _validate_transfer_inputs(old_wfn, new_wfn, new_sym, header: dict, inputs, artifact_path: str):
    """Run all header/metadata pre-flight gates before reading any wavefunction coefficients."""
    import symmetry_maps

    def _req(cond: bool, summary: str, got: str, want: str, why: str, fix: str) -> None:
        if not cond:
            raise _gate("sc_seed_transfer_mismatch", summary, got, want, why, fix)

    old_nspin, new_nspin = int(old_wfn.nspin), int(new_wfn.nspin)
    _req(
        old_nspin == new_nspin == 1, "spin channel count mismatch.",
        f"old_wfn.nspin={old_nspin}, new_wfn.nspin={new_nspin}", "old_wfn.nspin == new_wfn.nspin == 1",
        "cross-geometry QP transfer requires matching single-spin WFN layout.",
        "ensure both geometries use nspin=1 WFNs.",
    )
    old_nspinor, new_nspinor = int(old_wfn.nspinor), int(new_wfn.nspinor)
    _req(
        old_nspinor == new_nspinor, "spinor component count mismatch.",
        f"old_wfn.nspinor={old_nspinor}, new_wfn.nspinor={new_nspinor}", "old_wfn.nspinor == new_wfn.nspinor",
        "scalar (nspinor=1) and spinor (nspinor=2) wavefunctions cannot form an inner product.",
        "use matching scalar/SOC WFN.h5 files for both geometries.",
    )
    art_nspinor = header.get("nspinor")
    _req(
        art_nspinor is None or int(art_nspinor) == old_nspinor,
        "rotations artifact nspinor provenance disagrees with source WFN.",
        f"artifact.nspinor={art_nspinor}, old_wfn.nspinor={old_nspinor}", "matching nspinor provenance",
        "spinor provenance mismatch indicates incompatible artifacts.",
        "pair the rotations file with the exact WFN.h5 that created it.",
    )
    cfg_bispinor = bool(getattr(inputs.config, "bispinor", False))
    _req(
        not (cfg_bispinor and old_nspinor != 2), "bispinor run requires 2-spinor source WFN.",
        f"config.bispinor=True, old_wfn.nspinor={old_nspinor}", "old_wfn.nspinor == 2",
        "4-component bispinor runs operate on 2-component Pauli WFNs.",
        "supply a 2-spinor source WFN and rotations artifact.",
    )
    art_bispinor = header.get("bispinor")
    _req(
        art_bispinor is None or bool(art_bispinor) == cfg_bispinor,
        "bispinor mode differs between seed artifact and target run.",
        f"artifact.bispinor={art_bispinor}, config.bispinor={cfg_bispinor}", "matching bispinor setting",
        "4-component bispinor and 2-component/scalar QSGW Hamiltonians represent different theories.",
        "match the relativity / bispinor setting across geometries.",
    )

    a_old = float(old_wfn.alat) * np.asarray(old_wfn.avec, dtype=np.float64)
    a_new = float(new_wfn.alat) * np.asarray(new_wfn.avec, dtype=np.float64)
    lat_rel = float(np.max(np.abs(a_old - a_new))) / max(1.0, float(np.max(np.abs(a_new))))
    _req(
        bool(np.isfinite(lat_rel) and lat_rel <= LATTICE_REL_TOL),
        "Cartesian Bravais lattice vectors differ between source and target WFNs.",
        f"max|A_old - A_new| / max(1, max|A_new|) = {lat_rel:.3e}", f"relative difference <= {LATTICE_REL_TOL:.1e}",
        "exact plane-wave overlap <G_old | G_new> = delta(G_old, G_new) requires identical reciprocal lattices.",
        "use cross-geometry seeding only for fixed-cell ionic displacements, or start from cold DFT.",
    )

    old_kgrid = tuple(int(x) for x in old_wfn.kgrid)
    new_kgrid = tuple(int(x) for x in new_wfn.kgrid)
    art_kgrid = tuple(int(x) for x in header["kgrid"].tolist())
    _req(
        old_kgrid == new_kgrid == art_kgrid, "k-grid mismatch.",
        f"old_wfn={old_kgrid}, new_wfn={new_kgrid}, artifact={art_kgrid}",
        "identical (nkx, nky, nkz) across source WFN, artifact, and target WFN",
        "cross-geometry projection maps each full-BZ k-point onto its exact counterpart.",
        "match the k-grid across both geometries.",
    )

    old_sym = old_wfn.symmetry()
    old_kpts_full = np.asarray(old_sym.unfolded_kpts, dtype=np.float64)
    new_kpts_full = np.asarray(new_sym.unfolded_kpts, dtype=np.float64)
    art_kpts_full = np.asarray(header["kpoints_crys"], dtype=np.float64)
    _req(
        art_kpts_full.shape == old_kpts_full.shape,
        "artifact kpoints_crys shape disagrees with source WFN full BZ.",
        f"artifact={art_kpts_full.shape}, old_wfn={old_kpts_full.shape}", "matching full-BZ k-point tables",
        "U_mnk rows must align with the source WFN symmetry frame.",
        "pair the artifact with the WFN.h5 that generated it.",
    )
    dk_art = art_kpts_full - old_kpts_full
    dk_art -= np.rint(dk_art)
    dk_fin = bool(np.all(np.isfinite(dk_art)))
    dk_max = float(np.max(np.abs(dk_art))) if (dk_art.size and dk_fin) else (0.0 if dk_fin else float("nan"))
    _req(
        dk_fin and dk_max <= KPOINT_MATCH_TOL,
        "artifact kpoints_crys disagree with source WFN symmetry unfolding.",
        f"max periodic |dk| = {dk_max:.3e} (finite={dk_fin})",
        f"finite kpoints_crys with max periodic |dk| <= {KPOINT_MATCH_TOL:.1e}",
        "U_mnk k-indexing must match old_wfn's full-BZ table.",
        "regenerate the rotations artifact from old_wfn.",
    )

    art_star = header.get("star_tables")
    if art_star is not None:
        exp_irr, exp_sidx, exp_nsp = symmetry_maps.star_tables_of(old_sym)
        try:
            art_irr_raw, art_sidx_raw, art_nsp_raw = art_star
            art_irr = np.asarray(art_irr_raw, dtype=np.int32)
            art_sidx = np.asarray(art_sidx_raw, dtype=np.int32)
            art_nsp = int(art_nsp_raw)
        except (TypeError, ValueError) as exc:
            raise _gate(
                "sc_seed_transfer_mismatch", "malformed star_tables in rotations artifact.",
                str(exc), "valid (irr_idx_k, sym_idx_k, n_sym_spatial) matching old_wfn",
                "IBZ-stored U_mnk relies on star_tables to unfold to the full BZ.",
                "regenerate sc_initial_qp_rotations_file from old_wfn.",
            ) from exc
        _req(
            art_nsp == int(exp_nsp) and art_irr.shape == exp_irr.shape and art_sidx.shape == exp_sidx.shape
            and np.array_equal(art_irr, exp_irr) and np.array_equal(art_sidx, exp_sidx),
            "artifact star_tables disagree with source WFN symmetry tables.",
            f"n_sym_spatial={art_nsp}, irr_shape={art_irr.shape}, sym_shape={art_sidx.shape}",
            f"n_sym_spatial={int(exp_nsp)}, irr_shape={exp_irr.shape}, sym_shape={exp_sidx.shape} matching old_wfn",
            "IBZ-stored U_mnk unfolding (row mapping and TRS conjugation) must match old_wfn's exact frame.",
            "regenerate sc_initial_qp_rotations_file from old_wfn.",
        )

    kf_old_for_new, g0_for_new = match_kpoints_full_bz(old_kpts_full, new_kpts_full, tol=KPOINT_MATCH_TOL)
    b0_old, b1_old = (int(x) for x in header["band_range"].tolist())
    b0_new, b1_new = (int(x) for x in inputs.band_slices.sigma_range)
    _req(
        b0_old == 0 and b0_new == 0,
        "cross-geometry QSGW seeding requires band_start == 0 on both source and target.",
        f"old_band_range=({b0_old}, {b1_old}), new_band_range=({b0_new}, {b1_new})",
        "b0_old == 0 and b0_new == 0",
        "QSGW occupation and core invariants anchor the active window at band 0.",
        "run QSGW with the active window starting at band 0.",
    )
    _req(
        b1_old > b0_old and b1_new > b0_new and b1_old <= int(old_wfn.nbands) and b1_new <= int(new_wfn.nbands),
        "invalid active band window.",
        f"old=({b0_old}, {b1_old}) vs {old_wfn.nbands}; new=({b0_new}, {b1_new}) vs {new_wfn.nbands}",
        "0 < b1_old <= old_wfn.nbands and 0 < b1_new <= new_wfn.nbands",
        "wavefunction coefficients must exist for every active band.",
        "adjust ncond / number_bands_protected to fit within WFN.h5.",
    )

    nb_old = b1_old - b0_old
    _req(
        tuple(int(s) for s in header["U_shape"][1:]) == (nb_old, nb_old),
        "stored U_mnk band shape disagrees with artifact band_range.",
        f"U_shape={header['U_shape']}, band_range=({b0_old}, {b1_old})",
        f"trailing shape ({nb_old}, {nb_old})",
        "corrupted rotations artifact cannot be projected safely.",
        "regenerate sc_initial_qp_rotations_file.",
    )
    e_old_qp_full = np.asarray(header["E_qp_nk_rydberg"], dtype=np.float64)
    _req(
        e_old_qp_full.shape == (old_kpts_full.shape[0], nb_old) and bool(np.all(np.isfinite(e_old_qp_full))),
        "invalid or non-finite E_qp_nk_rydberg in seed artifact.",
        f"shape={e_old_qp_full.shape}, finite={bool(np.all(np.isfinite(e_old_qp_full)))}",
        f"finite array of shape ({old_kpts_full.shape[0]}, {nb_old})",
        "non-finite seed eigenvalues would poison H_new.",
        "regenerate sc_initial_qp_rotations_file.",
    )

    seed_policy = header.get("sc_seed_policy")
    if seed_policy is not None and (
            seed_policy["active_scissor"] is not None
            or not np.all(seed_policy["protected_mask"])
            or not np.all(seed_policy["in_range_mask"])):
        raise ValueError(
            f"SC QP seed {artifact_path} carries an active-window scissor or "
            "a partial band partition. Both were retired: every QP-window "
            "identity keeps its full Sigma (owner rule 2026-09-22) and "
            "nothing reads a seeded law. Seed from a run written after that rule."
        )

    return (
        old_sym, old_nspinor, new_kpts_full.shape[0],
        kf_old_for_new, g0_for_new, (b0_old, b1_old), (b0_new, b1_new), e_old_qp_full,
    )


def _match_all_gvecs(old_wfn, new_wfn, kf_old_rows, kf_new_rows, g0_for_new):
    """Chunked Miller-index matching across all kept loop k-points."""
    nk_loop = int(kf_new_rows.shape[0])
    ng_old_all = np.asarray(old_wfn.ngk_valid(k=kf_old_rows.tolist(), cache=False), dtype=np.int32)
    ng_new_all = np.asarray(new_wfn.ngk_valid(k=kf_new_rows.tolist(), cache=False), dtype=np.int32)

    g_matches: list[tuple[np.ndarray, np.ndarray]] = []
    min_g_frac = 1.0
    for c0 in range(0, nk_loop, _GVEC_MATCH_K_CHUNK):
        c1 = min(nk_loop, c0 + _GVEC_MATCH_K_CHUNK)
        g_o_chunk = np.asarray(old_wfn.gvecs(k=kf_old_rows[c0:c1].tolist(), cache=False), dtype=np.int32)
        g_n_chunk = np.asarray(new_wfn.gvecs(k=kf_new_rows[c0:c1].tolist(), cache=False), dtype=np.int32)
        for j in range(c1 - c0):
            ik = c0 + j
            kf_o, kf_n = int(kf_old_rows[ik]), int(kf_new_rows[ik])
            g0_k = g0_for_new[kf_n]
            ng_o, ng_n = int(ng_old_all[ik]), int(ng_new_all[ik])
            idx_o, idx_n = match_gvecs_umklapp(g_o_chunk[j, :ng_o], g_n_chunk[j, :ng_n], g0_k)
            n_common = int(idx_o.size)
            if n_common == 0:
                raise _gate(
                    "sc_seed_transfer_gvecs",
                    "zero common G-vectors between source and target WFN spheres.",
                    f"ik={ik} (kf_old={kf_o}, kf_new={kf_n}, G0={g0_k.tolist()}), ng_old={ng_o}, ng_new={ng_n}, n_common=0",
                    "n_common > 0 matching plane-wave components",
                    "disjoint G-spheres yield a zero overlap matrix S(k).",
                    "verify matching lattice, k-shift, and ecutwfc in both WFNs.",
                )
            frac = float(n_common) / float(max(1, ng_o, ng_n))
            min_g_frac = min(min_g_frac, frac)
            if frac < GVEC_OVERLAP_WARN_FRACTION:
                log.warning(
                    f"  SC seed transfer: k-point ik={ik} (kf_old={kf_o}, kf_new={kf_n}) "
                    f"shares only {100.0 * frac:.1f}% of G-vectors ({n_common}/{max(ng_o, ng_n)} < 90%)."
                )
            g_matches.append((idx_o, idx_n))
    return g_matches, min_g_frac


def _transfer_qp_hamiltonian_with_role(inputs, artifact_path: str, old_wfn_path: str):
    """Build initial ``SCState`` and resolved ``initial_state_role`` for cross-geometry seeding."""
    from contextlib import ExitStack
    from dataclasses import replace as _replace
    from ffi import _services
    _services.ensure_on_path()
    import distrib_la
    from wfn_loader import WfnLoader
    from common import q_store
    from common.collectives import device_put_process_local
    from common.parallel_transport import (
        fingerprint_from_binding,
        wfn_fingerprint_collective,
    )
    from common.wfn_transforms import get_enk_bandrange
    from file_io.commit_state import agreed_path_exists
    from file_io.qp_wfn import (
        QP_WFN_UNITARITY_TOL,
        QPRotationsSlabSource,
        _admit_qp_rotation_panel_bytes,
        _fill_unitary_pad_diag_kernel,
        _unitarity_check_2d_kernel,
        authenticate_qp_rotations_source_wfn,
        read_qp_rotations_header_with_provenance,
    )
    from file_io.slab_io import SlabIO
    from runtime.padding import padded_axis
    from . import sc_report
    from .sc_iteration import (
        _finalize_seeded_sc_state,
        _record_sc,
        _resolve_sc_eigh,
        make_initial_state_from_qp_rotations,
        project_hamiltonian_on_little_groups_2d,
    )

    zeros_sharded = getattr(q_store, "zeros_sharded", q_store._zeros_sharded)
    mesh = inputs.mesh_xy
    new_wfn, new_sym = inputs.wfn, inputs.sym
    resolved_old_wfn = _resolve_seed_wfn_path(inputs.input_dir, old_wfn_path, mesh=mesh)

    if not agreed_path_exists(resolved_old_wfn, is_file=True, mesh=mesh):
        raise _gate(
            "sc_seed_wfn_missing",
            "sc_initial_qp_wfn_file does not exist or is not a regular file.",
            repr(resolved_old_wfn),
            "existing mean-field WFN.h5 corresponding to sc_initial_qp_rotations_file",
            "cross-geometry QSGW seeding authenticates U_mnk against the source WFN and computes overlaps S(k).",
            "provide a valid path to the source geometry's WFN.h5, or unset sc_initial_qp_wfn_file.",
        )

    header = read_qp_rotations_header_with_provenance(artifact_path, mesh=mesh)
    H_pad_stack = None
    try:
        with ExitStack() as wfn_stack:
            old_wfn = wfn_stack.enter_context(WfnLoader(resolved_old_wfn, mesh=mesh))
            old_fp = authenticate_qp_rotations_source_wfn(
                header, old_wfn, artifact_path=artifact_path, mesh=mesh,
            )
            new_fp = (
                fingerprint_from_binding(inputs.wfn_fingerprint_binding, new_wfn)
                if inputs.wfn_fingerprint_binding is not None
                else wfn_fingerprint_collective(new_wfn, mesh=mesh)
            )
            if str(old_fp) == str(new_fp):
                wfn_stack.close()
                log.info(
                    "  SC seed transfer: sc_initial_qp_wfn_file matches current WFN "
                    f"fingerprint ({str(new_fp)[:12]}); dispatching to same-geometry "
                    "QP seed import (zero overlap cost)."
                )
                same_inputs = _replace(inputs, initial_state_role="external_qp_seed")
                return make_initial_state_from_qp_rotations(same_inputs, artifact_path), "external_qp_seed"

            (
                old_sym, old_nspinor, nk_new_full,
                kf_old_for_new, g0_for_new, (b0_old, b1_old), (b0_new, b1_new), e_old_qp_full,
            ) = _validate_transfer_inputs(
                old_wfn, new_wfn, new_sym, header, inputs, artifact_path,
            )
            nb_old, nb_new = b1_old - b0_old, b1_new - b0_new

            ks = getattr(inputs, "kstar", None)
            kf_new_rows = (
                np.asarray(ks.rows, dtype=np.int64)
                if (ks is not None and not ks.is_identity)
                else np.arange(nk_new_full, dtype=np.int64)
            )
            nk_loop = int(kf_new_rows.shape[0])
            kf_old_rows = np.asarray(
                [int(kf_old_for_new[int(kf_n)]) for kf_n in kf_new_rows.tolist()],
                dtype=np.int64,
            )

            old_wfn.adopt_mesh(mesh)
            new_wfn.adopt_mesh(mesh)
            g_matches, min_g_frac = _match_all_gvecs(
                old_wfn, new_wfn, kf_old_rows, kf_new_rows, g0_for_new,
            )

            px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
            p_dev = px * py
            max_n_common = max(int(io.size) for io, _ in g_matches)
            ng_pad = int(padded_axis(max_n_common, py, name="sc_seed_transfer.ng_pad").carrier)
            nb_old_pad = int(padded_axis(nb_old, p_dev, name="sc_seed_transfer.nb_old").carrier)
            nb_new_pad = int(padded_axis(nb_new, p_dev, name="sc_seed_transfer.nb_new").carrier)

            max_nb_pad = max(nb_old_pad, nb_new_pad)
            pb = _admit_qp_rotation_panel_bytes(
                mesh,
                u_bytes_per_rank=float(max_nb_pad * max_nb_pad * 16) / float(max(1, p_dev)),
                slab_bytes_per_rank=min(
                    float(256 << 20),
                    float(max_nb_pad * old_nspinor * ng_pad * 16) / float(max(1, p_dev)),
                ),
            )
            r_pad_ov = nb_new_pad if nb_new <= nb_old else nb_old_pad
            say_ov = inputs.print_fn if inputs.print_fn is not None else (lambda *_a, **_k: None)
            eigh_kind_ov = _resolve_sc_eigh(r_pad_ov, mesh, inputs.config, print_fn=say_ov, nk=1)

            e_old_dft_full = np.asarray(
                get_enk_bandrange(
                    old_wfn, old_sym, (b0_old, b1_old), (b0_old, b1_old), nspinor=old_nspinor,
                )[0], dtype=np.float64,
            )
            e_new_dft_full = np.asarray(
                get_enk_bandrange(
                    new_wfn, new_sym, (b0_new, b1_new), (b0_new, b1_new), nspinor=old_nspinor,
                )[0], dtype=np.float64,
            )

            u_src = QPRotationsSlabSource(
                artifact_path, header=header, kirr_to_kfull=kf_old_rows,
            )
            fill_u_pad = _fill_unitary_pad_diag_kernel(mesh, nb_old, nb_old_pad)
            check_u = _unitarity_check_2d_kernel(mesh, nb_old_pad, pb)
            face_sh = NamedSharding(mesh, P(None, "x", "y"))
            rep2_sh = NamedSharding(mesh, P(None, None))

            def _put_pad_vec(vec: np.ndarray, pad_len: int) -> jax.Array:
                buf = np.zeros((1, pad_len), dtype=np.float64)
                buf[0, :vec.shape[0]] = vec
                return device_put_process_local(buf, rep2_sh)

            def _project_one_k(rot_io, ik: int) -> tuple[jax.Array, float, float]:
                kf_o, kf_n = int(kf_old_rows[ik]), int(kf_new_rows[ik])
                idx_o, idx_n = g_matches[ik]
                s_1k = u_raw = u_1k = u_fin = u_err = e_dev = ue_1k = None
                h_old = dh_old = tmp_1k = dh_new = h_new = h_herm = h_fin = h_asym = None
                try:
                    s_1k = compute_band_overlap_2d(
                        old_wfn, new_wfn, kf_old=kf_o, kf_new=kf_n,
                        idx_old=idx_o, idx_new=idx_n, ng_pad=ng_pad,
                        nb_old=nb_old, nb_new=nb_new, mesh=mesh, panel_bytes=pb,
                    )
                    smin_k, smax_k = validate_overlap_singular_values(
                        s_1k, nb_old=nb_old, nb_new=nb_new, mesh=mesh, config=inputs.config,
                        panel_bytes=pb, print_fn=inputs.print_fn, eigh_kind=eigh_kind_ov,
                    )

                    u_raw = rot_io.read_slab(
                        "U_mnk", shape=(1, nb_old_pad, nb_old_pad),
                        offset=(int(u_src.src_rows[ik]), 0, 0),
                        valid_shape=(1, nb_old, nb_old),
                        partition_spec=P(None, "x", "y"), dtype=np.complex128,
                    )
                    if bool(u_src.conj_flags[ik]):
                        u_c = distrib_la.on_face(jnp.conj, face_sh, u_raw)
                        safe_delete(u_raw)
                        u_raw = u_c
                    u_1k = fill_u_pad(u_raw)
                    if u_1k is not u_raw:
                        safe_delete(u_raw)
                    u_raw = None

                    u_fin, u_err = check_u(u_1k)
                    u_fin_ok, err_val = bool(jax.device_get(u_fin)), float(jax.device_get(u_err))
                    safe_delete(u_fin, u_err)
                    u_fin = u_err = None
                    if not (u_fin_ok and err_val <= QP_WFN_UNITARITY_TOL):
                        raise _gate(
                            "sc_seed_transfer_mismatch", "seed U_mnk is non-finite or not unitary.",
                            f"ik={ik} (kf_old={kf_o}), finite={u_fin_ok}, max|U^H U - I| = {err_val:.3e}",
                            f"finite U_mnk with max|U^H U - I| <= {QP_WFN_UNITARITY_TOL:.1e}",
                            "non-unitary seed eigenvectors corrupt H_old = U diag(E) U^H.",
                            "regenerate sc_initial_qp_rotations_file.",
                        )

                    # H_old = U_old diag(E_old_QP) U_old^H; dH_old = H_old - diag(E_old_DFT)
                    e_dev = _put_pad_vec(e_old_qp_full[kf_o], nb_old_pad)
                    ue_1k = distrib_la.col_scale_face(u_1k, e_dev, mesh=mesh)
                    safe_delete(e_dev)
                    e_dev = None
                    h_old = distrib_la.panel_matmul(ue_1k, u_1k, mesh=mesh, panel_bytes=pb, transb="C")
                    safe_delete(ue_1k, u_1k)
                    ue_1k = u_1k = None
                    e_dev = _put_pad_vec(-e_old_dft_full[kf_o], nb_old_pad)
                    dh_old = distrib_la.add_face_diagonal(h_old, e_dev, nb_logical=nb_old, mesh=mesh)
                    safe_delete(h_old, e_dev)
                    h_old = e_dev = None

                    # dH_new = S^H dH_old S; H_new = diag(E_new_DFT) + dH_new
                    tmp_1k = distrib_la.panel_matmul(dh_old, s_1k, mesh=mesh, panel_bytes=pb)
                    safe_delete(dh_old)
                    dh_old = None
                    dh_new = distrib_la.panel_matmul(s_1k, tmp_1k, mesh=mesh, panel_bytes=pb, transa="C")
                    safe_delete(s_1k, tmp_1k)
                    s_1k = tmp_1k = None
                    e_dev = _put_pad_vec(e_new_dft_full[kf_n], nb_new_pad)
                    h_new = distrib_la.add_face_diagonal(dh_new, e_dev, nb_logical=nb_new, mesh=mesh)
                    safe_delete(dh_new, e_dev)
                    dh_new = e_dev = None

                    # Single fused to_transpose_partner: Hermitize + finiteness + asymmetry check.
                    h_herm, h_fin, h_asym = distrib_la.hermitian_part_checked(h_new, mesh=mesh)
                    if h_herm is not h_new:
                        safe_delete(h_new)
                    h_new = None
                    fin_ok, asym_ry = bool(jax.device_get(h_fin)), float(jax.device_get(h_asym))
                    safe_delete(h_fin, h_asym)
                    h_fin = h_asym = None
                    if not fin_ok or asym_ry > HERMITICITY_TOL_RY:
                        raise _gate(
                            "sc_seed_transfer_hermiticity", "projected H_new(k) failed Hermiticity check.",
                            f"ik={ik} (kf_new={kf_n}), finite={fin_ok}, max|H - H^H| = {asym_ry:.3e} Ry",
                            f"finite H_new with max|H - H^H| <= {HERMITICITY_TOL_RY:.1e} Ry",
                            "a non-Hermitian projected Hamiltonian indicates numerical instability or corrupted inputs.",
                            "inspect both WFN.h5 files and the rotations artifact.",
                        )
                    out = h_herm
                    h_herm = None
                    return out, smin_k, smax_k
                finally:
                    safe_delete(
                        s_1k, u_raw, u_1k, u_fin, u_err, e_dev, ue_1k,
                        h_old, dh_old, tmp_1k, dh_new, h_new, h_herm, h_fin, h_asym,
                    )

            H_pad_stack = zeros_sharded((nk_loop, nb_new_pad, nb_new_pad), np.complex128, face_sh)
            worst_smin, worst_smax = float("inf"), 0.0
            with SlabIO(u_src.rot_file, mode="r", mesh=mesh, group=u_src.group) as rot_io:
                for ik in range(nk_loop):
                    h_new_herm, smin_k, smax_k = _project_one_k(rot_io, ik)
                    worst_smin, worst_smax = min(worst_smin, smin_k), max(worst_smax, smax_k)
                    try:
                        H_pad_stack = q_store.update_q_span(H_pad_stack, h_new_herm, ik, mesh)
                    finally:
                        safe_delete(h_new_herm)

        if worst_smin < OVERLAP_SMIN_WARN:
            log.warning(
                f"  SC seed transfer: minimum overlap singular value sigma_min={worst_smin:.4f} "
                f"< {OVERLAP_SMIN_WARN:.1f} (sigma_max={worst_smax:.4f}, "
                f"min G-sphere overlap {100.0 * min_g_frac:.1f}%); large ionic displacement "
                "or band-subspace drift may slow initial QSGW convergence."
            )
            sc_report.emit_row(
                "SC seed transfer warning",
                f"sigma_min={worst_smin:.4f} < {OVERLAP_SMIN_WARN:.1f} (sigma_max={worst_smax:.4f})",
            )

        H_pad_stack, moved = project_hamiltonian_on_little_groups_2d(
            new_wfn, H_pad_stack, ks,
            band_start=b0_new, band_stop=b1_new, nb_pad=nb_new_pad,
            mesh=mesh, panel_bytes=pb,
        )

        transfer_inputs = _replace(inputs, initial_state_role="external_qp_geometry_transfer")
        state = _finalize_seeded_sc_state(
            transfer_inputs, H_pad_stack, nb=nb_new, nb_pad=nb_new_pad, ks=ks,
        )
        H_pad_stack = None

        _record_sc(
            transfer_inputs,
            "  SC initial Hamiltonian: cross-geometry QP transfer from "
            f"{artifact_path} (source WFN {resolved_old_wfn}); "
            f"bands {nb_old}->{nb_new}, overlap sigma in [{worst_smin:.4f}, {worst_smax:.4f}], "
            f"min G-sphere overlap {100.0 * min_g_frac:.1f}%, "
            f"little-group sym max |ΔH| {moved * RYD_TO_EV:.3e} eV. "
            "Fresh Anderson trajectory (any sibling sc_checkpoint.h5 is skipped).",
        )
        sc_report.emit_row(
            "SC seed transfer",
            f"{os.path.basename(str(artifact_path))} via {os.path.basename(resolved_old_wfn)} "
            f"(bands {nb_old}->{nb_new}, sigma_min={worst_smin:.4f}, sigma_max={worst_smax:.4f}, "
            f"G-overlap {100.0 * min_g_frac:.1f}%, sym max |dH| {moved * RYD_TO_EV:.3e} eV)",
        )
        return state, "external_qp_geometry_transfer"
    except BaseException:
        safe_delete(H_pad_stack)
        raise


def transfer_qp_hamiltonian_from_wfn(inputs, artifact_path: str, old_wfn_path: str):
    """Transfer an authenticated QP Hamiltonian from ``old_wfn_path`` onto ``inputs.wfn``."""
    state, _ = _transfer_qp_hamiltonian_with_role(inputs, artifact_path, old_wfn_path)
    return state
