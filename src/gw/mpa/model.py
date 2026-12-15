"""Build one disk-bounded MPA screening model."""

from __future__ import annotations


import dataclasses
import os
from functools import lru_cache, partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from ffi import _services
from common import timing
from common.log import get_logger
from common.progress import LoopProgress

log = get_logger(__name__)


_services.ensure_on_path()
import minimax  # noqa: E402

from file_io import restart_bundle as _bundle_reader
from file_io import mpa_store
from gw import quadrature_log
from gw.mpa import fit_driver, sample_plan


_CHI = "chi_qmunu_z"
_CHI_REFLECTED = "chi_qmunu_minus_conj_z"
_WC = "Wc_qmunu_z"
_WC_NEGATIVE = "Wc_qmunu_minus_z"


def _canonical_wfn_identity(wfn, wfn_fingerprint_binding=None):
    """The existing mean-field identity, named for MPA provenance."""
    if wfn is None:
        raise ValueError(
            "MPA sample/reuse provenance requires the loaded source WFN; "
            "there is no safe identity to infer from Meta or array shapes")
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME, fingerprint_from_binding, wfn_fingerprint)
    fingerprint = (
        wfn_fingerprint(wfn)
        if wfn_fingerprint_binding is None else
        fingerprint_from_binding(wfn_fingerprint_binding, wfn)
    )
    return {
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "wfn_fingerprint": fingerprint,
    }


def _canonical_charge_zeta_identity(receipt, *, source_path):
    """Validate gw_init's opaque charge-zeta receipt for MPA transport."""
    if receipt is None:
        raise ValueError(
            "MPA requires the authenticated charge-zeta identity stored with "
            f"the ISDF restart at {os.path.abspath(os.fspath(source_path))}. "
            "This source predates that receipt. Copy the input deck into a "
            "new run variant with an empty restart/tmp directory, set "
            "restart = false, and rerun GW there to regenerate the restart "
            "and MPA artifacts without colliding with completed stores.")
    if not isinstance(receipt, dict) or set(receipt) != {"scheme", "digest"}:
        raise ValueError(
            "MPA charge-zeta identity must contain exactly scheme and digest")
    scheme, digest = receipt["scheme"], receipt["digest"]
    if any(not isinstance(value, str) or not value
           for value in (scheme, digest)):
        raise ValueError(
            "MPA charge-zeta identity fields must be nonempty strings")
    return {
        "charge_zeta_identity_scheme": scheme,
        "charge_zeta_identity": digest,
    }


def make_mpa_plan(config, quad, *, material_class):
    """Build and validate the one frequency plan shared by body and head."""
    n_p = int(config.mpa.n_poles)
    omega_m = float(quad.x_max)
    plan = sample_plan.mpa_plan(
        n_p, omega_m, material_class=material_class,
        alpha=config.mpa.sampling_alpha,
        schedule=config.mpa.sampling_schedule,
        varpi_near=config.mpa.varpi_near_ry,
        varpi_far=config.mpa.varpi_far_ry,
        origin_shift=config.mpa.metal_origin_shift_ry, energy_unit="Ry")
    sample_plan.refuse_unsupported(plan, delta_max=omega_m)
    return plan


def make_mpa_plan_from_fit(config, fit_path, *, mesh_xy, material_class):
    """Rebuild and verify the frequency plan stored by a certified fit.

    A reused fit has no live screening quadrature.  Its scalar-head sample
    vector is the frequency provenance instead: frequencies are read in Ry,
    its largest real part supplies the original ``omega_m``, and the normal
    plan constructor supplies every remaining deck-owned knob.  Exact grid
    equality is required before the plan can be used by an SC head or body.

    Parameters
    ----------
    config : LorraxConfig
        Runtime configuration whose MPA sampling knobs must match the fit.
    fit_path : path-like
        Complete certified MPA body and scalar-head fit store.
    mesh_xy : jax.sharding.Mesh
        Process mesh used by the collective fit reader.
    """
    head = _bundle_reader.read_head_fit_collective(
        fit_path, mesh_xy=mesh_xy, to_unit="Ry")
    stored_z = np.asarray(head["sample_z"], dtype=np.complex128).reshape(-1)
    if stored_z.size == 0 or not np.all(np.isfinite(stored_z)):
        raise ValueError(
            "MPA certified-fit reuse requires a finite, nonempty stored "
            f"head sample_z vector; got shape={stored_z.shape} in {fit_path!s}")

    class _StoredFrequencyCeiling:
        x_max = float(np.max(stored_z.real))

    plan = make_mpa_plan(
        config, _StoredFrequencyCeiling(), material_class=material_class)
    planned_z = np.asarray(sample_plan.plan_z(plan), dtype=np.complex128)
    if planned_z.shape != stored_z.shape or not np.array_equal(
            planned_z, stored_z):
        max_delta = (
            float(np.max(np.abs(planned_z - stored_z)))
            if planned_z.shape == stored_z.shape else float("inf"))
        raise ValueError(
            "MPA certified-fit reuse provenance mismatch: rebuilding the "
            "deck's frequency plan does not exactly reproduce stored "
            f"sample_z in {fit_path!s}; planned_shape={planned_z.shape}, "
            f"stored_shape={stored_z.shape}, max_abs_delta={max_delta:.17g}. "
            "Use the sampling knobs that created this fit or rebuild it.")
    return plan


def _mpa_expected_artifact_identity(
    *,
    wfn,
    config,
    meta,
    material_class: str,
    occupation_state=None,
    v_q_sha256: str | None = None,
    head_model: str = "",
) -> dict:
    """Build canonical 7-section ArtifactIdentity for an MPA fit store (closes P0-5)."""
    from file_io.tagged_arrays import build_artifact_identity
    occ_extra = {
        "material_class": str(material_class or ""),
        "mu_ry": (float(occupation_state.mu_ry) if occupation_state is not None else None),
        "occupation_sha256": (str(occupation_state.occ_hash) if occupation_state is not None else ""),
    }
    if occupation_state is not None:
        if getattr(occupation_state, "smearing_family", None) is not None:
            occ_extra["occ_smearing_family"] = str(occupation_state.smearing_family)
        if getattr(occupation_state, "smearing_width_ry", None) is not None:
            occ_extra["occ_smearing_width_ry"] = str(float(occupation_state.smearing_width_ry))
    b4_user = getattr(meta, "b_id_4_user", None)
    b4_chi_val = getattr(meta, "b_id_4_chi_user", None)
    if b4_chi_val is None or int(b4_chi_val) <= 0:
        b4_chi_raw = getattr(meta, "b_id_4_chi", None)
        if b4_chi_raw is not None:
            b4_chi_val = (
                min(int(b4_chi_raw), int(b4_user))
                if (b4_user is not None and int(b4_user) > 0)
                else int(b4_chi_raw)
            )
        elif b4_user is not None and int(b4_user) > 0:
            b4_chi_val = int(b4_user)
        else:
            b4_chi_val = None
    extras = {
        "coulomb": ({"v_q_sha256": str(v_q_sha256)} if v_q_sha256 else {}),
        "head": {"head_model": str(head_model or "")},
        "occupations": occ_extra,
        "window": {"b4_chi": (int(b4_chi_val) if b4_chi_val is not None else None)},
    }
    return build_artifact_identity(
        wfn=wfn,
        cfg=config,
        meta=meta,
        sections=("wfn", "basis", "coulomb", "screening", "head", "occupations", "window"),
        extras=extras,
    )


def _check_mpa_head_correction_compat(fit_path: str, config) -> None:
    """Ensure stored MPA head model agrees with ``config.head.correction``."""
    corr = str(getattr(getattr(config.head, "correction", "off"), "value",
                       getattr(config.head, "correction", "off"))).strip().lower()
    stored_model = None
    try:
        from file_io.commit_state import open_h5_settled
        with open_h5_settled(fit_path, "r") as h5:
            if "head" in h5 and "model" in h5["head"].attrs:
                raw = h5["head"].attrs["model"]
                stored_model = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except Exception:
        stored_model = None
    if not stored_model:
        return
    is_off_store = (stored_model == "head_off_zero")
    if corr == "off" and not is_off_store:
        raise ValueError(
            f"GATE mpa_head_correction_mismatch: {fit_path} stores head model "
            f"{stored_model!r} but this run sets head_correction='off'; regenerate MPA fit.")
    if corr != "off" and is_off_store:
        raise ValueError(
            f"GATE mpa_head_correction_mismatch: {fit_path} stores head_off_zero "
            f"but this run sets head_correction={corr!r}; regenerate MPA fit.")
    if corr == "dft_direct" and not stored_model.startswith("dft_direct"):
        raise ValueError(
            f"GATE mpa_head_correction_mismatch: {fit_path} stores head model "
            f"{stored_model!r} but this run sets head_correction='dft_direct'; regenerate MPA fit.")
    if corr == "full" and stored_model.startswith("dft_direct"):
        raise ValueError(
            f"GATE mpa_head_correction_mismatch: {fit_path} stores dft_direct head model "
            f"{stored_model!r} but this run sets head_correction='full'; regenerate MPA fit.")


def validate_reused_mpa_fit(
    fit_path, *, config, live_plan, sym, centroid_indices, meta, mesh_xy, wfn,
    wfn_fingerprint_binding=None,
    charge_zeta_identity=None,
    charge_zeta_source_path=None,
    occupation_state, material_class, v_q_sha256: str | None = None,
    print_fn=print,
):
    """Certify an explicit read-only one-shot MPA fit against this run.

    This is the production reuse seam.  It validates the finalized store,
    diagram provenance, canonical source-WFN identity, current q wedge and
    centroid identity, exact sampling grid, pole count, ordered-residue
    convention, and metallic occupations.  No sample or fit inode is opened
    writable on this path.  A legacy fit without the canonical WFN pair is
    refused: absence cannot authenticate explicit cross-run reuse.
    """
    path = os.path.abspath(os.fspath(fit_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"mpa_fit_reuse_file does not name a file: {path}")

    q_idx, tables, closure_verdict = _q_wedge(
        sym, centroid_indices, meta)
    # The writer strips the process-mesh μ pad before stamping its table
    # digest.  Validate in that same logical coordinate system: hashing the
    # live padded table instead makes an artifact disagree with itself even
    # on the producer's own mesh (2070 logical centroids hash differently
    # from its P36 carrier extent 2088), and also makes reuse mesh-dependent.
    logical_tables = tables.logical(int(meta.n_rmu)).canonical()
    wfn_identity = _canonical_wfn_identity(wfn, wfn_fingerprint_binding)
    zeta_identity = _canonical_charge_zeta_identity(
        charge_zeta_identity, source_path=charge_zeta_source_path or path)
    ledger = _bundle_reader.validate_fit_store(
        path,
        expected_identity={
            "w_table_hash": logical_tables.digest(),
            "w_centroid_hash": closure_verdict.centroid_hash,
            **wfn_identity,
            **zeta_identity,
        },
        expected_screening_diagrams=config.screening.diagrams,
    )
    _require_metal_time_reversal(material_class, sym.trs_allowed)
    expected_ordered = bool(
        material_class == "insulator" and not bool(sym.trs_allowed))
    extents = {
        "n_p": (int(ledger["n_p"]), int(config.mpa.n_poles)),
        "n_q": (int(ledger["n_q"]), int(q_idx.size)),
        "n_mu": (int(ledger["n_mu"]), int(meta.n_rmu)),
        "ordered_residues": (
            bool(ledger["ordered_residues"]), expected_ordered),
    }
    mismatched = {
        key: values for key, values in extents.items()
        if values[0] != values[1]
    }
    if mismatched:
        detail = ", ".join(
            f"{key}: store={got!r}, run={want!r}"
            for key, (got, want) in mismatched.items())
        raise ValueError(
            "MPA certified-fit reuse extent mismatch: " + detail)

    stored_plan = make_mpa_plan_from_fit(
        config, path, mesh_xy=mesh_xy, material_class=material_class)
    stored_z = np.asarray(sample_plan.plan_z(stored_plan), np.complex128)
    live_z = np.asarray(sample_plan.plan_z(live_plan), np.complex128)
    if stored_z.shape != live_z.shape:
        raise ValueError(
            "MPA certified-fit reuse frequency-count mismatch: "
            f"stored_shape={stored_z.shape}, live_shape={live_z.shape}")
    if not np.array_equal(stored_z, live_z):
        # Sampling locations are numerical fit choices, not an evaluation-time
        # observable.  A completed fit made on a wider transition interval is
        # a conservative provider for the same logical calculation; requiring
        # exact equality made reuse depend on the producer's process padding.
        # The reverse is unsafe: a stored plan whose ceiling is below the live
        # logical spectrum did not sample the whole requested interval.
        stored_ceiling = float(np.max(stored_z.real))
        live_ceiling = float(np.max(live_z.real))
        if stored_ceiling < live_ceiling:
            raise ValueError(
                "MPA certified-fit reuse frequency span under-covers the live "
                "logical band/quadrature span: "
                f"stored_ceiling={stored_ceiling:.17g}, "
                f"live_ceiling={live_ceiling:.17g}")
        log.debug(
            "  MPA screening reuse: stored frequency ceiling conservatively "
            f"covers live logical span ({stored_ceiling:.9g} >= "
            f"{live_ceiling:.9g} Ry).")
    _check_mpa_head_correction_compat(path, config)
    from file_io.commit_state import open_h5_settled as _open_mpa_h5
    from file_io.tagged_arrays import (
        allow_legacy_unstamped,
        read_artifact_identity,
        verify_artifact_identity,
    )
    with _open_mpa_h5(path, "r") as _mpa_h5:
        _stored_mpa_art = read_artifact_identity(_mpa_h5)
    _expected_mpa_art = _mpa_expected_artifact_identity(
        wfn=wfn, config=config, meta=meta,
        material_class=material_class,
        occupation_state=occupation_state,
        v_q_sha256=v_q_sha256,
    )
    _ignore_head = ("dipole_sha256", "dipole_operator_sig", "head_dense_sha256",
                    "head_model", "omega_p_sha256", "b_p_sha256")
    _ignore_coulomb = () if v_q_sha256 else ("v_q_sha256", "digest")
    _ignore_window = ("b0", "b1", "b2", "b3", "b4", "b4_sigma", "n_q_irr", "q_irr_sha256")
    verify_artifact_identity(
        _stored_mpa_art,
        _expected_mpa_art,
        required_sections=("wfn", "basis", "coulomb", "screening", "head", "occupations", "window"),
        ignore_keys={
            "head": _ignore_head,
            "coulomb": _ignore_coulomb,
            "window": _ignore_window,
            "screening": ("w_series", "recipe_hash", "w0_lr_n_z", "compute_mode"),
            "basis": ("centroids_charge_md5", "centroids_transverse_md5",
                      "n_rmu_transverse", "charge_representation", "zeta_nband"),
        },
        allow_legacy=allow_legacy_unstamped(config),
        gate_name="mpa_fit_reuse_provenance",
        artifact_path=path,
    )
    _broadened_occ = bool(
        float(getattr(getattr(config, "screening", None), "occ_broadening_ev", 0.0) or 0.0) > 0.0
        or getattr(config, "occ_smearing_width_ry", None) is not None
    )
    _stored_occ_stamps = mpa_store.read_occupation_stamps(path)
    if occupation_state is not None and (
        material_class == "metal" or _broadened_occ or _stored_occ_stamps is not None
    ):
        # Stores written before occupation digests were logicalized included
        # the producer square mesh's zero-band pad. Reproduce only those exact
        # legacy encodings from the live table; no nonzero occupation can be
        # changed or truncated by ``occupation_digest``.
        from gw.efermi import legacy_square_mesh_occupation_digests
        compatible_hashes = legacy_square_mesh_occupation_digests(
            occupation_state.f_kn, int(meta.b_id_4_user))
        occupation_match = mpa_store.assert_occupation_stamps(
            path, occupation_state, where="mpa_fit_reuse_file",
            compatible_occ_hashes=compatible_hashes)
        if _stored_occ_stamps is not None and "mu_ry" in _stored_occ_stamps:
            _stored_mu = float(_stored_occ_stamps["mu_ry"])
            _live_mu = float(occupation_state.mu_ry)
            if abs(_stored_mu - _live_mu) > 1.0e-6:
                raise ValueError(
                    f"GATE mpa_occupation_mu_mismatch: mpa_fit_reuse_file {path} "
                    f"has mu_ry={_stored_mu:.9g} vs running mu_ry={_live_mu:.9g}; "
                    "regenerate the fit store.")
        if occupation_match == "legacy_zero_pad":
            log.debug(
                "  MPA screening reuse: occupation provenance matched an "
                "exact legacy square-mesh zero-pad encoding; physical "
                f"occ_hash={occupation_state.occ_hash}.")
    log.info(
        "  MPA screening reuse: certified finalized fit opened read-only: "
        f"{path} (n_q={ledger['n_q']}, n_mu={ledger['n_mu']}, "
        f"n_p={ledger['n_p']})")
    return path


def iteration_artifact_paths(run_dir, label):
    """Return the two disk artifacts owned by one MPA screening map."""
    root = os.path.abspath(os.fspath(run_dir))
    return (
        os.path.join(root, f"mpa_samples_{label}.h5"),
        os.path.join(root, f"mpa_fit_{label}.h5"),
    )


def retain_iteration_artifacts(run_dir, label, *, print_fn=print):
    """Collectively retain only one completed SC map's sample/fit stores.

    Only exact managed names ``mpa_{samples,fit}_sc_NNNN.h5`` are eligible;
    an external input fit is never touched.  The caller invokes this only
    after the current map has built and consumed its replacement, so a
    failure preserves the last usable generation.  Scanning rather than
    deleting only ``N-1`` also removes stale later maps from a shorter rerun.
    """
    from gw.qsgw_utils import remove_managed

    removed = remove_managed(
        run_dir, r"mpa_(?:samples|fit)_sc_[0-9]{4}\.h5\Z",
        keep=iteration_artifact_paths(run_dir, label),
        barrier_tag=f"mpa.model.retain.{label}", print_fn=print_fn)
    if removed:
        log.debug(f"  MPA scratch: retained {label}; discarded: "
                 + ", ".join(removed))


def _q_wedge(sym, centroid_indices, meta):
    from gw.v_q_g_flat import _resolve_ibz_q_list
    from symmetry_maps import QirrTables

    (_, q_frac, irr, sym_idx, perm, wraps, use_ibz,
     resolution) = _resolve_ibz_q_list(
        sym=sym, centroid_indices=centroid_indices,
        kgrid=tuple(meta.kgrid), lattice=meta.mu_basis.lattice,
        context="MPA chi/Wc q-wedge storage", return_resolution=True)
    if not use_ibz:
        raise ValueError("MPA disk sampling requires an orbit-closed q wedge")
    tables = QirrTables(
        irr_idx_q=irr, sym_idx_q=sym_idx, q_irr_frac=q_frac,
        sym_perm=perm, L_table=wraps,
        n_sym_spatial=int(np.asarray(sym.sym_matrices).shape[0]))
    return np.asarray(sym.q_irr_full_idx, np.int32), tables, resolution.verdict


def _to_wedge(value, q_idx, mesh_xy):
    from symmetry_maps import slice_q_full_to_ibz
    return slice_q_full_to_ibz(
        value, q_idx,
        out_sharding=NamedSharding(mesh_xy, P(None, "x", "y")))


@partial(jax.jit, donate_argnums=(0,))
def _subtract_bare_donate_w(W, V):
    """``W - V`` donating ``W`` so the screened and bare arrays do not spawn a third slab."""
    return W - V


def _subtract_bare(W, V):
    """``W - V`` donating ``W`` whenever ``W`` and ``V`` are distinct device arrays."""
    if isinstance(W, jax.Array) and W is not V:
        return _subtract_bare_donate_w(W, V)
    return W - V


def _to_store_order(value, meta, *, consume: bool = False):
    """The store keeps the canonical centroid order (grid-agnostic); the run
    computes in its packed order.  Every sample slab converts here, once."""
    basis = getattr(meta, 'mu_basis', None)
    return value if basis is None else basis.unpack_operator(value, consume=consume)


def _to_run_order(value, meta, *, consume: bool = False):
    """A slab read back from the store, packed into the run's order before it
    meets V, the Dyson solve or the head channel."""
    basis = getattr(meta, 'mu_basis', None)
    return value if basis is None else basis.pack_operator(value, consume=consume)


def _write_sample(path, index, value, q_idx, meta, mesh_xy, n_z, *, name=_CHI):
    value = _to_store_order(_to_wedge(value, q_idx, mesh_xy), meta, consume=True)
    value.block_until_ready()
    mpa_store.write_w_slab_collective(
        path, name, index, value, mesh_xy=mesh_xy,
        global_shape=(n_z, q_idx.size, meta.n_rmu, meta.n_rmu))
    del value


def _pin_static_head_sample(wc, z, fitted, *, moment_m1=None, rcond=1.0e-13):
    r"""Refit the scalar head's residues with its static sample and ``M_1`` exact.

    On shell the band-diagonal head is exactly
    ``Sigma_nk(E_nk) = (1/2 - f_nk) W^c(0) / (Omega N_k)`` and its slope
    ``d Sigma_nk/d omega = -M_1 / (Omega N_k)``, ``M_1 = sum_p B_p/Omega_p^2``,
    for any pole model (``compute_complex_pole_head_sigma_diag`` at
    ``delta = 0``), so ``W^c(0)`` and ``M_1`` alone carry the head's on-shell
    self-energy and Z.  The guarded fit's residue refit is an unweighted
    least squares over every sample and can miss the static one: on Fe 4^3
    with the metallic Drude head it missed by 5.8 Ry bohr^3, a +/-7.7 meV
    on-shell error.  This keeps the fitted poles and re-solves the residues
    as least squares subject to ``W^c_fit(z_s) = W^c(z_s)`` at the sample
    nearest the origin (``z = 0`` on an insulator plan, the metal origin
    ``i varpi_0`` on a metal plan) and, given ``moment_m1`` (the
    imaginary-axis quadrature, ``gw.qsgw_head.head_moment_m1``),
    ``sum_p B_p/Omega_p^2 = M_1``: ``B = B_0 + N y`` with ``B_0`` the
    minimum-norm solution of the constraints and ``N`` their null space.  A
    fit left with one pole and two constraints re-places that pole on both
    moments (the plasmon-pole limit).

    LIMIT: with two or more poles the poles stay where the fit put them, so
    the moment is carried by the residues alone and the residual at the other
    samples grows (Si 4^3, 8 poles: max 0.89 -> 25.3 Ry bohr^3; the real-axis
    model moves <= 1.5 % of its peak).  On-shell values and slopes are exact;
    off-shell readers see the change.  The poles are not refitted under both
    constraints: an unconstrained refit interpolates the samples but leaves
    the lower half plane.
    """
    wc = np.asarray(wc, dtype=np.complex128)
    z = np.asarray(z, dtype=np.complex128)
    omega = np.asarray(fitted["Omega_p"], dtype=np.complex128)
    residues = np.asarray(fitted["B_p"], dtype=np.complex128)
    matrix = 2.0 * omega[None, :] / (z[:, None] ** 2 - omega[None, :] ** 2)
    s = int(np.argmin(np.abs(z)))
    before = float(np.abs(matrix[s] @ residues - wc[s]))
    out = dict(fitted)
    out["moment_m1_unpinned"] = complex(np.sum(residues / omega ** 2))
    row = matrix[s]
    norm2 = float(np.real(np.vdot(row, row)))
    if omega.size == 0 or norm2 == 0.0:
        raise ValueError("scalar-head static pin: no fitted pole reaches the "
                         "static sample")
    if moment_m1 is not None and omega.size == 1:
        # B = M_1 Omega^2 and 2 B Omega/(z_s^2 - Omega^2) = W^c(z_s):
        # 2 M_1 Omega^3 + W^c(z_s) Omega^2 - W^c(z_s) z_s^2 = 0.
        roots = np.roots([2.0 * moment_m1, wc[s], 0.0, -wc[s] * z[s] ** 2])
        roots = roots[roots.real > 0.0]
        if roots.size == 0:
            raise ValueError(
                "scalar-head moment pin: no positive pole carries "
                f"W^c(z_s)={complex(wc[s])!r} with M_1={complex(moment_m1)!r}")
        omega = roots[[int(np.argmin(np.abs(roots - omega[0])))]]
        matrix = 2.0 * omega[None, :] / (z[:, None] ** 2 - omega[None, :] ** 2)
        base, null = moment_m1 * omega ** 2, np.zeros((1, 0), np.complex128)
    elif moment_m1 is not None:
        constraints = np.stack([row, 1.0 / omega ** 2])
        target = np.asarray([wc[s], moment_m1], dtype=np.complex128)
        base = np.linalg.lstsq(constraints, target, rcond=None)[0]
        _, _, vh = np.linalg.svd(constraints)
        null = np.conj(vh[2:].T)
    else:
        base = np.conj(row) * wc[s] / norm2
        _, _, vh = np.linalg.svd(row[None, :])
        null = np.conj(vh[1:].T)
    rest = np.delete(np.arange(z.size), s)
    if null.shape[1]:
        y, *_ = np.linalg.lstsq(matrix[rest] @ null,
                                wc[rest] - matrix[rest] @ base, rcond=rcond)
        residues = base + null @ y
    else:
        residues = base
    out["Omega_p"] = omega
    out["B_p"] = residues
    out["max_abs_residual"] = float(np.max(np.abs(matrix @ residues - wc)))
    out["static_pin_z"] = complex(z[s])
    out["static_pin_residual_before"] = before
    return out


def fit_head_samples(head_samples, z, n_p, *, model, solve,
                     occupation_state=None, moment_m1=None):
    """Fit scalar Wc_head in Ry through the canonical MPA scalar fitter.

    ``moment_m1`` (``gw.qsgw_head.head_moment_m1``; ``None`` on a head with
    no imaginary-axis rule) is pinned beside ``W^c(0)``
    (:func:`_pin_static_head_sample`) and stamped in the provenance.

    ``head_correction=off`` is the exact zero model, not an ill-conditioned
    pole-fitting problem.  It still gets a complete scalar-head record because
    the Sigma consumer reads one uniformly; zero residues make that record a
    structural no-op for every real evaluation frequency.
    """
    wc = np.asarray([
        complex(sample.wcoul0) - complex(sample.vc0)
        for sample in head_samples
    ], dtype=np.complex128)
    if model == "head_off_zero":
        if np.any(wc != 0.0):
            raise ValueError(
                "head_off_zero received a nonzero scalar-head sample")
        # A non-real dummy pole avoids a zero denominator in the generic
        # evaluator.  Its value is immaterial because every residue is zero.
        fitted = {
            "Omega_p": np.full(n_p, -1.0j, dtype=np.complex128),
            "B_p": np.zeros(n_p, dtype=np.complex128),
            "condition": 0.0,
            "backward_error": 0.0,
            "max_abs_residual": 0.0,
        }
        provenance = {"solve_mode": "exact_zero", "n_valid": int(n_p)}
    else:
        fitted = fit_driver.fit_scalar_samples(wc, z, n_p, solve=solve)
        fitted = _pin_static_head_sample(wc, z, fitted, moment_m1=moment_m1)
        provenance = {
            "solve_mode": fitted["solve"],
            "solve_affine": fitted["affine"],
            "solve_rcond": fitted["rcond"],
            "eig_mode": fitted["eig"],
            "n_valid": fitted["n_valid"],
            "condition_max_allowed": 1.0 / fitted["rcond"],
            "backward_error_max_allowed": float(
                np.sqrt(np.finfo(np.float64).eps)),
            "static_pin_z": complex(fitted["static_pin_z"]),
            "static_pin_residual_before": float(
                fitted["static_pin_residual_before"]),
            "moment_m1_unpinned": complex(fitted["moment_m1_unpinned"]),
        }
        if moment_m1 is not None:
            from gw.qsgw_head import HEAD_QUADRATURE_ORDER, HEAD_QUADRATURE_SCALE_RY
            provenance.update(
                moment_m1=complex(moment_m1),
                moment_rule=(f"gauss_legendre_t order={HEAD_QUADRATURE_ORDER} "
                             f"xi0={HEAD_QUADRATURE_SCALE_RY!r} Ry"))
        if fitted["solve"] == "loewner":
            provenance.update(
                condition_scope="retained_loewner",
                condition_full=("inf" if np.isposinf(fitted["condition"])
                                else fitted["condition"]),
                condition_retained=fitted["condition_retained"],
                rank_retained=fitted["rank_retained"])
    # The raw full Loewner condition can be infinite for an exact lower-rank
    # response.  Certify the directions actually inverted, while preserving
    # that raw value in provenance and the full-system backward-error gate.
    condition = fitted.get("condition_retained", fitted["condition"])
    if (not all(np.all(np.isfinite(value)) for value in
                (wc, z, fitted["Omega_p"], fitted["B_p"], condition,
                 fitted["backward_error"], fitted["max_abs_residual"]))):
        raise ValueError("scalar-head MPA fit is nonfinite")
    if (condition > provenance.get("condition_max_allowed", np.inf)
            or fitted["backward_error"] > provenance.get("backward_error_max_allowed", np.inf)):
        raise ValueError("scalar-head MPA fit exceeds its condition/backward-error gate")
    return dict(sample_z=np.asarray(z), sample_Wc=wc,
        Omega_p=fitted["Omega_p"], B_p=fitted["B_p"], model=model,
        diagnostics=dict(fit_condition=condition,
            fit_backward_error=fitted["backward_error"],
            fit_max_abs_residual=fitted["max_abs_residual"]),
        provenance=provenance,
        occupation_stamps=(None if occupation_state is None else
            dict(occ_hash=occupation_state.occ_hash, mu_ry=occupation_state.mu_ry)))


def head_moment_report(head) -> str:
    """One line: the fit's own ``M_1`` and the pinned quadrature ``M_1`` (Ry^-1 bohr^3)."""
    prov = head["provenance"]
    if "moment_m1" not in prov:
        return ("  scalar head M_1: not pinned (no imaginary-axis rule on this head); "
                f"fit M_1 = {complex(prov.get('moment_m1_unpinned', 0.0)).real:.9g}")
    m1, fit = complex(prov["moment_m1"]), complex(prov["moment_m1_unpinned"])
    return (f"  scalar head M_1 = sum B/Omega^2: quadrature {m1.real:.9g}, unpinned fit "
            f"{fit.real:.9g} (rel {abs(fit - m1) / max(abs(m1), 1.0e-300):.3e}); "
            f"{prov['moment_rule']}")


def _fit_head_samples(fit_path, head_samples, z, n_p, grid_hash, mesh_xy, *,
                      model, solve, occupation_state=None, moment_m1=None,
                      print_fn=print):
    """Publish the canonical scalar fit beside the completed MPA body."""
    head = fit_head_samples(head_samples, z, n_p, model=model, solve=solve,
                            occupation_state=occupation_state,
                            moment_m1=moment_m1)
    if model != "head_off_zero":
        print_fn(head_moment_report(head))
    mpa_store.write_head_fit_collective(
        fit_path, head["sample_z"], head["sample_Wc"], head["Omega_p"], head["B_p"],
        mesh_xy=mesh_xy, energy_unit="Ry", **head["diagnostics"],
        grid_hash=grid_hash, fit_provenance=head["provenance"], model=model,
        occupation_state=occupation_state)


def _solve_wc(
    sample_path,
    V,
    z,
    q_idx,
    meta,
    mesh_xy,
    dyson_solver=None,
    *,
    head_response=None,
    head_channel=None,
    sym=None,
    wfn=None,
    config=None,
    print_fn=print,
    distrib_la_batched_route: str = "batch_reshard",
    reflected_chi_name=None,
    negative_wc_name=None,
    wc_ready=None,
    negative_wc_ready=None,
):
    """THE DEFAULT ``wc_source``: Wc(z) = W(z) - V from the sampled chi.

    Signature IS the seam (see :func:`build_mpa_fit`'s ``wc_source``): the
    sample store, the wedge V, the z-list, the wedge q index and the mesh.
    ``z`` is carried rather than a bare count because a source that does
    not solve a Dyson equation — the ``screening_diagrams = w_bse`` ladder
    — needs the frequencies themselves, and passing a length would have
    made it derive them from a second copy of the sample plan.
    The keyword-only state belongs to the expanded metallic/QSGW path:
    it resolves the dynamic head from these same W samples and preserves
    the one-occupation-state-per-iteration contract.  A ladder source is
    reachable only for a single-shot insulator, so it implements the common
    positional seam and never silently consumes this RPA-only head state.
    """
    from gw.qsgw_head import (
        IterationHeadSamples,
        finalize_iteration_head_sample,
    )
    from gw.w_isdf import solve_w

    if (reflected_chi_name is None) != (negative_wc_name is None):
        raise ValueError(
            "_solve_wc requires reflected_chi_name and negative_wc_name "
            "together")

    raw_z = np.asarray(z)
    if raw_z.ndim == 0 and np.issubdtype(raw_z.dtype, np.integer):
        # Backward-compatible direct-call shape used by the disk-pipeline
        # unit: RPA Wc itself needs only the count.  Production passes the
        # stamped complex grid because the ladder source and the metallic
        # finite-q0 head both need the actual abscissae.
        n_z = int(raw_z)
        z_values = None
    else:
        z_values = np.asarray(z, dtype=np.complex128).reshape(-1)
        n_z = int(z_values.size)
    wc_ready = np.zeros(n_z, dtype=bool) if wc_ready is None else np.asarray(
        wc_ready, dtype=bool)
    if wc_ready.shape != (n_z,):
        raise ValueError("_solve_wc wc_ready must have one bit per frequency")
    if negative_wc_name is not None:
        negative_wc_ready = (
            np.zeros(n_z, dtype=bool) if negative_wc_ready is None else
            np.asarray(negative_wc_ready, dtype=bool))
        if negative_wc_ready.shape != (n_z,):
            raise ValueError(
                "_solve_wc negative_wc_ready must have one bit per frequency")
    bgw_q0 = None
    bgw_vhead = None
    bgw_epsinv = []
    if config is not None and bool(config.head.uses_bgw_metal_q0shift):
        from gw.head_correction import (
            bgw_q0shift_vhead,
            resolve_bgw_q0_channel,
        )
        bgw_q0 = resolve_bgw_q0_channel(
            config, sym, q_idx,
            head_channel, kgrid=meta.kgrid)
        bgw_vhead = bgw_q0shift_vhead(wfn, meta)
        log.debug(
            "  [bgw q0 provenance] finite epsilon q0="
            f"{bgw_q0.q0_reduced}, full row={bgw_q0.requested_full_index}, "
            f"wedge row={bgw_q0.wedge_row} (representative full row "
            f"{bgw_q0.representative_full_index}); analytic-sphere "
            f"v_head={bgw_vhead.real:.12e} raw, "
            f"{bgw_vhead.real / (float(meta.nk_tot) * float(meta.cell_volume)):.12e} "
            "after 1/(Nk*Omega).")
        if head_response is None and z_values is None:
            raise ValueError(
                "MPA bgw_q0shift requires the stamped complex z grid, not "
                "only its length")

    if head_response is not None and len(head_response.omegas) < int(n_z):
        raise ValueError("MPA head response does not cover the body sample grid")
    gamma = None
    if head_response is not None and head_response.Y_x is not None:
        matches = np.flatnonzero(np.asarray(q_idx, dtype=np.int64) == 0)
        if matches.size != 1:
            raise ValueError(
                "MPA Schur head requires exactly one Gamma row in the q wedge")
        gamma = int(matches[0])

    head_samples = []
    shape = (n_z, q_idx.size, meta.n_rmu, meta.n_rmu)
    with LoopProgress(
        int(n_z), print_fn, title="MPA Dyson Wc", item_name="sample",
        enabled=(int(n_z) > 1),
    ) as _dyson_bar:
        for index in range(n_z):
            need_live_w = bool(bgw_q0 is not None or head_response is not None)
            chi = None
            if not wc_ready[index] or bgw_q0 is not None:
                chi, _ = _bundle_reader.read_w_slab_collective(
                    sample_path, _CHI, index, mesh_xy=mesh_xy)
                chi = _to_run_order(chi, meta, consume=True)
            chi_q0 = None
            if bgw_q0 is not None:
                # ``solve_w`` donates the full chi buffer.  Retain only one
                # distributed (mu,nu) row for the finite-q epsilon scalar; no
                # process materialises an N_mu^2 object.
                q0row = int(bgw_q0.wedge_row)
                chi_q0 = chi[q0row:q0row + 1].copy()
            if wc_ready[index]:
                if need_live_w:
                    Wc, _ = _bundle_reader.read_w_slab_collective(
                        sample_path, _WC, index, mesh_xy=mesh_xy)
                    W = _to_run_order(Wc, meta, consume=True) + V
                    Wc = None
                    W.block_until_ready()
                else:
                    Wc = W = None
            else:
                W = solve_w(
                    V, chi, meta, mesh_xy, dyson_solver=dyson_solver,
                    distrib_la_batched_route=distrib_la_batched_route)
                W.block_until_ready()
            if bgw_q0 is not None:
                from gw.head_correction import (
                    bgw_q0shift_head_sample,
                    finite_q0_epsinv_head,
                )
                from gw.w_isdf import _w_solve_pref_scalar
                epsinv = finite_q0_epsinv_head(
                    chi_q0,
                    W[q0row:q0row + 1],
                    bgw_q0.g_head,
                    bgw_q0.v_bare,
                    _w_solve_pref_scalar(meta),
                    mesh_xy=mesh_xy,
                )
                eps_value = complex(np.asarray(epsinv)[0])
                bgw_epsinv.append(eps_value)
                omega = (
                    complex(head_response.omegas[index])
                    if head_response is not None
                    else complex(z_values[index]))
                head_samples.append(
                    bgw_q0shift_head_sample(bgw_vhead, eps_value, omega))
                log.debug(
                    f"  [bgw q0] sample {index:02d}: z={omega!r}, "
                    f"epsinv_00(head+wings)={eps_value.real:.12e}"
                    + (f"{eps_value.imag:+.12e}j" if eps_value.imag else ""))
                del chi_q0, epsinv
            elif head_response is not None:
                head_samples.append(finalize_iteration_head_sample(
                    head_response,
                    index,
                    None if gamma is None else W[gamma],
                    wfn=wfn,
                    meta=meta,
                    config=config,
                    mesh=mesh_xy,
                ))
            if not wc_ready[index]:
                Wc = _to_store_order(_subtract_bare(W, V), meta, consume=True)
                W = None
                Wc.block_until_ready()
                mpa_store.write_w_slab_collective(
                    sample_path, _WC, index, Wc, mesh_xy=mesh_xy,
                    global_shape=shape)
            del chi, W, Wc

            if (reflected_chi_name is not None
                    and not negative_wc_ready[index]):
                chi_reflected, _ = _bundle_reader.read_w_slab_collective(
                    sample_path, reflected_chi_name, index, mesh_xy=mesh_xy)
                chi_reflected = _to_run_order(chi_reflected, meta, consume=True)
                W_reflected = solve_w(
                    V, chi_reflected, meta, mesh_xy,
                    dyson_solver=dyson_solver,
                    distrib_la_batched_route=distrib_la_batched_route)
                # The ordered sweep supplies W(-conj(z)) in the upper half
                # plane.  Causality gives W(-z)=W(-conj(z))^dagger.  This is an
                # independently sampled partner, not a Hermitisation of W(z).
                from common.collectives import transpose_xy
                Wc_negative = jnp.conj(transpose_xy(_subtract_bare(W_reflected, V), mesh_xy))
                W_reflected = None
                Wc_negative = _to_store_order(jax.lax.with_sharding_constraint(
                    Wc_negative,
                    NamedSharding(mesh_xy, P(None, "x", "y"))), meta, consume=True)
                Wc_negative.block_until_ready()
                mpa_store.write_w_slab_collective(
                    sample_path, negative_wc_name, index, Wc_negative,
                    mesh_xy=mesh_xy, global_shape=shape)
                del chi_reflected, W_reflected, Wc_negative
            _dyson_bar.step()

    if head_response is None:
        return tuple(head_samples) if bgw_q0 is not None else None
    # The moment rule's rows need W_body(Gamma, i xi), which exists only once
    # the body is fitted: build_mpa_fit folds them (_fold_quadrature_rows).
    deferred = set(_quadrature_rows(head_response.omegas, config))
    for index in range(int(n_z), len(head_response.omegas)):
        if index in deferred:
            head_samples.append(None)
        elif bgw_q0 is not None:
            # Metallic MPA appends only the exact-static do_G0 sample after
            # the fit grid.  The Gamma row of the near-line origin sample was
            # replaced by the same static order-of-limits response above, so
            # that q=0 head value -- not the literal finite-q response -- is
            # the one reused here.
            from gw.head_correction import bgw_q0shift_head_sample
            head_samples.append(bgw_q0shift_head_sample(
                bgw_vhead, bgw_epsinv[0], head_response.omegas[index]))
        else:
            head_samples.append(finalize_iteration_head_sample(
                head_response,
                index,
                None,
                wfn=wfn,
                meta=meta,
                config=config,
                mesh=mesh_xy,
            ))
    return IterationHeadSamples(
        omegas=head_response.omegas,
        samples=tuple(head_samples),
        sigma_energies_ry=head_response.sigma_energies_ry,
        sigma_occupations=head_response.sigma_occupations,
        efermi_ry=head_response.efermi_ry,
    )


def _quadrature_rows(omegas, config):
    """Indices of the head moment rule's nodes (``qsgw_head.head_quadrature_omegas``) in ``omegas``."""
    if config is None:
        return ()
    from gw.qsgw_head import head_quadrature_omegas
    nodes = np.asarray(head_quadrature_omegas(config), dtype=np.complex128)
    z = np.asarray(omegas, dtype=np.complex128).reshape(-1)
    return tuple(int(i) for i in range(z.size)
                 if nodes.size and np.min(np.abs(nodes - z[i])) <= 1.0e-14)


@lru_cache(maxsize=4)
def _fitted_gamma_body_program(has_odd: bool):
    """Module-level cached JAX program for ``V + eval_mpa_model(Omega, B, z, B_odd=...)``."""
    from gw.mpa.pade_fit import eval_mpa_model

    if has_odd:
        @jax.jit
        def _body_odd(z, V, Omega, B, B_odd):
            return V + eval_mpa_model(Omega, B, z, B_odd=B_odd)
        return _body_odd

    @jax.jit
    def _body(z, V, Omega, B):
        return V + eval_mpa_model(Omega, B, z, B_odd=None)
    return _body


def _fitted_gamma_body(fit_path, gamma_row, V_gamma, meta, mesh_xy):
    """``z -> W_body(Gamma, z) = V + W^c_fit(Gamma, z)``, run order, from the fitted body.

    The elementwise store's Gamma row only: ``(n_p, 1, n_mu, n_mu)`` of
    ``Omega_p``, ``B_p`` (and ``B_odd_p`` on an ordered store) through one
    read-only ``SlabIO``, packed and evaluated as the Sigma reader does
    (``gw.mpa.sigma``, ``pade_fit.eval_mpa_model``).  This is the body model
    Sigma integrates; an exact ``W(Gamma, i xi)`` would need a chi0 sample
    at every node, and ``compute_chi0`` is all-q (N_xi more body samples).
    """
    from file_io.mpa_store import _pole_read_shape, _unit_scale, fit_completion_ledger
    from file_io.slab_io import SlabIO

    ledger = fit_completion_ledger(fit_path)
    n_p = int(ledger["n_p"])
    n_q, n_pad, _ = _pole_read_shape(ledger, mesh_xy)
    if not 0 <= int(gamma_row) < int(n_q):
        raise ValueError(f"fitted Gamma body: row {gamma_row} outside the store's {n_q} q rows")
    shape, offset = (n_p, 1, n_pad, n_pad), (0, int(gamma_row), 0, 0)
    spec = P(None, None, "x", "y")
    with SlabIO(fit_path, mode="r", mesh=mesh_xy) as io:
        fields = [io.read_slab(name, shape=shape, offset=offset, partition_spec=spec)[:, 0]
                  for name in ("Omega_p", "B_p")
                  + (("B_odd_p",) if ledger["ordered_residues"] else ())]
    scale = _unit_scale(ledger["energy_unit"], "Ry", "fitted Gamma body")
    basis = getattr(meta, "mu_basis", None)
    if basis is not None:
        n_can = int(basis.n_canonical)
        fields = [f if (i == 0 and tuple(f.shape[-2:]) != (n_can, n_can))
                  else basis.pack_operator(f) for i, f in enumerate(fields)]
    n = int(V_gamma.shape[-1])
    fields = [jnp.moveaxis(f[:, :n, :n] * scale, 0, -1) for f in fields]
    body = _fitted_gamma_body_program(len(fields) > 2)
    return lambda z: body(jnp.asarray(complex(z), jnp.complex128), V_gamma, *fields)


def _fold_quadrature_rows(head, response, rows, body_at, *, wfn, meta, config, mesh_xy):
    """Fill the moment rule's rows of ``head`` (``IterationHeadSamples``), folded through ``body_at``."""
    import dataclasses
    from gw.qsgw_head import finalize_iteration_head_rows, iteration_head_sample_terms
    terms = []
    for index in rows:
        W = body_at(response.omegas[index])
        terms.append(iteration_head_sample_terms(
            response, index, W, meta=meta, config=config, mesh=mesh_xy))
        del W
    samples = list(head.samples)
    for index, sample in zip(rows, finalize_iteration_head_rows(
            response, terms, wfn=wfn, meta=meta, config=config)):
        samples[index] = sample
    return dataclasses.replace(head, samples=tuple(samples))


def _fit_body(sample_path, fit_path, z, n_p, tile_bytes, mesh_xy,
              provenance=None, occupation_state=None, solve="loewner",
              w_negative_name=None, overwrite_incompatible=False):
    return fit_driver.run_fit_driver(
        sample_path, _WC, fit_path, z, n_p, mesh_xy=mesh_xy,
        w_negative_name=w_negative_name,
        tile_bytes=tile_bytes, provenance=provenance,
        occupation_state=occupation_state, solve=solve,
        overwrite_incompatible=overwrite_incompatible, finalize=False)


def _metal_kminq_rows(sym, q_idx):
    """Per-wedge-row flat ``k → k−q`` maps for the direct origin sample.

    Row order follows the stored wedge (``sym.q_irr_full_idx`` order); the
    Gamma row's map must be the identity, which is asserted because it is
    the one cheap invariant that discriminates a wedge-row/kq-column
    ordering mismatch.
    """
    from common.kq_mapping import kminq_idx_for_iq

    q_idx = np.asarray(q_idx, dtype=np.int64)
    rows = np.stack([
        kminq_idx_for_iq(sym, j) for j in range(int(q_idx.size))
    ])
    for j in np.flatnonzero(q_idx == 0):
        if not np.array_equal(
                rows[j], np.arange(rows.shape[1], dtype=rows.dtype)):
            raise ValueError(
                "MPA metal q wedge: the Gamma row's k-q map is not the "
                "identity, so the stored wedge ordering does not match "
                "SymMaps.kq_map columns")
    return rows


def _require_metal_occupations(material_class, occupation_state):
    """One owner of the metal-needs-occupations refusal (two gates pin it:
    the build_mpa_fit entry, before any inode exists, and the
    _evaluate_samples seam for direct callers)."""
    if material_class == "metal" and occupation_state is None:
        raise ValueError(
            "GATE mpa_metal_needs_occupations: a metal MPA plan requires "
            "occupation_state (gw.efermi.OccupationState); got None. "
            "FALSE case: material_class == 'insulator', or an "
            "OccupationState was passed.")


def _require_metal_time_reversal(material_class, trs_allowed):
    """One owner of the time-reversal-broken metal refusal (build entry before
    any inode, the _evaluate_samples seam, and fit reuse)."""
    if material_class == "metal" and not bool(trs_allowed):
        raise ValueError(
            "GATE mpa_ordered_metal: got a metal MPA plan with global time "
            "reversal MEASURED BROKEN; want an insulator (ordered route) or a "
            "time-reversal-symmetric metal; why: the metal route fits one "
            "residue with no odd channel, and its physical-orientation "
            "samples (pair kernel and fractional contour, ordered=True) have "
            "no time-reversal-broken metal gate yet.")


def chi0_orientation_route(material_class: str, *, trs_allowed: bool) -> str:
    """Return the single run-record description of the MPA chi0 route."""
    if str(material_class) != "insulator":
        return (
            "fractional-occupation ordered pairs (independent of global "
            "TRS completion)")
    if not bool(trs_allowed):
        return (
            "global time reversal MEASURED BROKEN; ordered orientations use "
            "one contour sweep plus the q-negated conjugate partner, "
            "retaining the TR-odd channel")
    return (
        "global time reversal MEASURED to hold; incumbent symmetric "
        "completion retained bit-for-bit")


def _pad_node_bucket(n: int) -> int:
    """Power-of-2 node-axis compile bucket (``16, 32, 64, 128, ...``)."""
    n_i = int(n)
    if n_i <= 16:
        return 16
    return 1 << (n_i - 1).bit_length()


def _pad_rule_t_h(t, h) -> tuple[np.ndarray, np.ndarray]:
    """Zero-weight-pad 1-D ``(t, h)`` to ``_pad_node_bucket(t.size)`` (positive safe ``t`` fill)."""
    t_np = np.asarray(t, dtype=np.float64).reshape(-1)
    h_np = np.asarray(h, dtype=np.float64).reshape(-1)
    if t_np.size == 0:
        return t_np, h_np
    cap = _pad_node_bucket(t_np.size)
    if t_np.size == cap:
        return t_np, h_np
    pad = cap - int(t_np.size)
    t_fill = float(np.min(t_np))
    return (
        np.pad(t_np, (0, pad), mode="constant", constant_values=t_fill),
        np.pad(h_np, (0, pad), mode="constant", constant_values=0.0),
    )


def _pad_quad_for_compile(quad_obj):
    """Zero-weight-pad a Laplace minimax quadrature's ``(tau, alpha[, alpha_odd])`` to power-of-2."""
    tau = np.asarray(quad_obj.tau, dtype=np.float64).reshape(-1)
    if tau.size == 0:
        return quad_obj
    cap = _pad_node_bucket(tau.size)
    if tau.size == cap:
        return quad_obj
    pad = cap - int(tau.size)
    t_fill = float(np.min(tau))
    tau_p = np.pad(tau, (0, pad), mode="constant", constant_values=t_fill)
    alpha_p = np.pad(
        np.asarray(quad_obj.alpha, dtype=np.float64).reshape(-1),
        (0, pad), mode="constant", constant_values=0.0,
    )
    a_odd = getattr(quad_obj, "alpha_odd", None)
    a_odd_p = (
        None if a_odd is None
        else np.pad(
            np.asarray(a_odd, dtype=np.float64).reshape(-1),
            (0, pad), mode="constant", constant_values=0.0,
        )
    )
    if dataclasses.is_dataclass(quad_obj):
        rep_kw = {"tau": tau_p, "alpha": alpha_p}
        if any(f.name == "alpha_odd" for f in dataclasses.fields(quad_obj)):
            rep_kw["alpha_odd"] = a_odd_p
        return dataclasses.replace(quad_obj, **rep_kw)
    attrs = dict(vars(quad_obj))
    attrs["tau"] = tau_p
    attrs["alpha"] = alpha_p
    if "alpha_odd" in attrs or a_odd_p is not None:
        attrs["alpha_odd"] = a_odd_p
    return SimpleNamespace(**attrs)


def _evaluate_samples(
    wfns, routes, quad, config, meta, mesh_xy, *,
    material_class, sym,
    energy_reference, occupation_state, write_full, write_wedge,
    kminq_rows, write_reflected=None,
    chi=None, print_fn=print,
):
    """Evaluate every plan point through its route's kernel.

    ``chi``: the response producer of another spatial basis, a namespace of
    ``static(quad)``, ``imag(quad)`` and ``contour(tau, weight_rows,
    frequency_sign, z)`` with the ISDF kernels' contracts (``w_isdf.compute_chi0``,
    ``compute_chi0_contour``); ``None`` is the ISDF basis.  Only the
    insulating time-reversal route takes one (the plane-wave path,
    ``gw.plane_wave_pipeline``); the rules and the route dispatch are this
    function's either way.

    Insulating plans whose measured verdict permits time reversal keep the
    historical kernels on a byte-identical code path.  Broken-TR insulating
    plans use one ordered-orientation contour sweep and obtain its partner by
    q-negated conjugation.  Metal plans (shifted-origin double-parallel
    protocol) route the
    near line's first sample through the exact direct ordered-pair kernel —
    the damped contour rule at varpi = 2e-5 Ry needs ~1.0e6 nodes
    (probe record runs/records/metal_mpa_wave1_20260815/I1_origin_probe.md)
    — and every other point through the fractional contour kernel with the
    rule bandwidth derived from the occupation supports, not ``quad.x_max``.
    ``write_full`` takes a full-grid chi (the writer wedges it);
    ``write_wedge`` takes already-wedge-shaped rows.
    """
    from gw.minimax_config import MinimaxConfig
    from gw.minimax_screening import build_imag_quadrature
    from gw.w_isdf import (
        compute_chi0,
        compute_chi0_contour,
        compute_chi0_contour_ordered,
        compute_chi0_contour_fractional,
        compute_chi0_direct_fractional,
        chi_band_stop,
        occupation_support_bandwidth,
    )

    metal = material_class == "metal"
    chi_is_default = chi is None
    if chi_is_default:
        chi = SimpleNamespace(
            static=lambda used: compute_chi0(
                wfns, used, meta, mesh_xy, energy_reference=energy_reference),
            imag=lambda used: compute_chi0(
                wfns, used, meta, mesh_xy, energy_reference=energy_reference),
            contour=lambda tau, weights, signs, z: compute_chi0_contour(
                wfns, tau, weights, signs, z, meta, mesh_xy,
                energy_reference=energy_reference))
    elif metal or not bool(getattr(sym, "trs_allowed", False)):
        raise ValueError(
            "GATE mpa_chi_producer_route: a caller's chi producer serves the "
            "insulating time-reversal route only; got material_class="
            f"{material_class!r}, trs_allowed={getattr(sym, 'trs_allowed', None)!r}")
    _require_metal_occupations(material_class, occupation_state)
    if not hasattr(sym, "trs_allowed"):
        raise ValueError(
            "GATE mpa_needs_measured_trs: the MPA response route requires "
            "SymMaps.trs_allowed; the supplied symmetry object carries no "
            "measured verdict. Construct SymMaps from WfnLoader instead of "
            "asserting time reversal in the MPA consumer.")
    trs_allowed = bool(sym.trs_allowed)
    _require_metal_time_reversal(material_class, trs_allowed)
    ordered = bool(not metal and not trs_allowed)
    # Metal kernels: the physical orientation FT_q[chi] when time reversal is
    # measured broken (the refusal above keeps this False on main until a
    # time-reversal-broken metal gate exists); the incumbent trace otherwise.
    metal_physical = bool(metal and not trs_allowed)
    if ordered and write_reflected is None:
        raise ValueError(
            "measured-broken-TR MPA sampling requires a reflected writer")
    q_neg = None
    if ordered:
        from symmetry_maps import q_negation_index

        q_neg = q_negation_index(
            (int(meta.nkx), int(meta.nky), int(meta.nkz)))
    log.debug(
        "  MPA chi0 orientation route: "
        + chi0_orientation_route(
            material_class, trs_allowed=trs_allowed)
        + ".")

    omega_m = float(quad.x_max)
    # ONE occupation support for the whole fit: the rule bandwidth below and
    # every fractional-chi call in this function read the same predicate as
    # the Sigma planner's band window (gw.efermi.band_in_occupation_window),
    # so the damped-line rule can never be sized for transitions the band
    # slices no longer contain.
    if metal:
        delta_max = occupation_support_bandwidth(
            wfns.enk, occupation_state.f_kn, chi_band_stop(meta, wfns))

    n_total_samples = len(routes["existing"]) + sum(len(pts) for _, pts in routes["lines"])
    with LoopProgress(
        n_total_samples, print_fn, title="MPA chi0 samples", item_name="sample",
        enabled=(n_total_samples > 1),
    ) as _chi_bar:
        for point in routes["existing"]:
            if not metal:
                if point["character"] == "static":
                    q_in = _pad_quad_for_compile(quad) if chi_is_default else quad
                    values = chi.static(q_in)
                elif ordered and point["character"] == "imag":
                    rule = minimax.damped_line_rule(
                        point["varpi"], omega_m,
                        rel_tol=config.minimax_config.target_error,
                        max_order=config.minimax_config.max_nodes)
                    quadrature_log.record_line(rule, points=1, sweeps=1)
                    t_p, h_p = _pad_rule_t_h(rule["t"], rule["h"])
                    values, chi_reflected = compute_chi0_contour_ordered(
                        wfns, t_p, h_p,
                        np.asarray([point["z"]], dtype=np.complex128),
                        meta, mesh_xy, q_neg_index=q_neg,
                        energy_reference=energy_reference,
                        return_reflected=True)
                elif ordered:
                    raise ValueError(
                        "GATE mpa_broken_tr_existing_sample: a measured-broken-"
                        "TR insulating MPA plan contains an incumbent-only "
                        f"{point['character']!r} sample at z={point['z']!r}. "
                        "Only static and upper-imaginary existing-kernel cells "
                        "have an ordered-orientation completion; use the "
                        "double-parallel MPA plan.")
                else:
                    used = build_imag_quadrature(
                        quad, point["varpi"],
                        MinimaxConfig(
                            target_error=config.minimax_config.target_error,
                            max_nodes=config.minimax_config.max_nodes))
                    quadrature_log.record_minimax(
                        "imag", used, omega_ry=point["varpi"],
                        target=config.minimax_config.target_error)
                    u_in = _pad_quad_for_compile(used) if chi_is_default else used
                    values = chi.imag(u_in)
                if ordered and point["character"] == "static":
                    chi_reflected = values
                write_full(point, values)
                if ordered:
                    write_reflected(point, chi_reflected)
            elif point["role"].startswith("near"):
                # Evaluate the literal shifted coordinate.  The shift avoids an
                # interpolation point at the metal's singular origin; writing a
                # static divided difference into this nonzero slot instead moved
                # the real Na response by up to 0.78% at finite q (claim 0385).
                quadrature_log.record_direct(z=point["z"])
                chi_w = compute_chi0_direct_fractional(
                    wfns, np.asarray([point["z"]], dtype=np.complex128),
                    meta, mesh_xy, occupation_state=occupation_state,
                    kminq_rows=kminq_rows,
                    nb_logical=chi_band_stop(meta, wfns),
                    progress_fn=lambda q_done, q_total, elapsed: log.debug(
                        "  MPA direct chi0 shifted-origin q row "
                        f"{q_done}/{q_total} complete in {elapsed:.3f} s"),
                    ordered=metal_physical)
                # The literal origin sample at q = 0 has no diagonal pairs: it is the
                # interband body.  The head's static row dresses it with the static
                # intraband block (qsgw_head.metal_static_gamma_body), as on the
                # tangential route; the body samples stay the literal response.
                write_wedge(point, chi_w)
            else:
                # Far pure-imaginary point: the fractional contour is cheap at
                # O(1) Ry line heights (31 nodes at varpi=1, tol 1e-6).
                rule = minimax.damped_line_rule(
                    point["varpi"], delta_max + abs(point["omega"]),
                    rel_tol=config.minimax_config.target_error,
                    max_order=config.minimax_config.max_nodes)
                quadrature_log.record_line(rule, points=1, sweeps=1)
                t_p, h_p = _pad_rule_t_h(rule["t"], rule["h"])
                sample = compute_chi0_contour_fractional(
                    wfns, t_p, h_p,
                    np.asarray([point["z"]], dtype=np.complex128),
                    meta, mesh_xy,
                    occupations=occupation_state.f_kn,
                    energy_reference=float(occupation_state.mu_ry),
                    ordered=metal_physical)
                write_full(point, sample)
            _chi_bar.step()

        for varpi_i, points in routes["lines"]:
            z = np.asarray([point["z"] for point in points])
            bandwidth = (
                (delta_max if metal else omega_m)
                + float(np.max(np.abs(z.real))))
            rule = minimax.damped_line_rule(
                varpi_i, bandwidth,
                rel_tol=config.minimax_config.target_error,
                max_order=config.minimax_config.max_nodes)
            quadrature_log.record_line(
                rule, points=len(points), sweeps=1 if (metal or ordered) else 2)
            t, h = (
                _pad_rule_t_h(rule["t"], rule["h"])
                if (metal or ordered or chi_is_default)
                else (rule["t"], rule["h"])
            )
            if metal:
                # Positive nodes only: the fractional kernel supplies both
                # Keldysh terms itself (never the symmetric ±tau doubling).
                values = compute_chi0_contour_fractional(
                    wfns, t, h, z, meta, mesh_xy,
                    occupations=occupation_state.f_kn,
                    energy_reference=float(occupation_state.mu_ry),
                    ordered=metal_physical)
            elif ordered:
                values, reflected_values = compute_chi0_contour_ordered(
                    wfns, t, h, z, meta, mesh_xy, q_neg_index=q_neg,
                    energy_reference=energy_reference,
                    return_reflected=True)
            else:
                tau = np.concatenate((1j * t, -1j * t))
                signs = np.concatenate((np.ones(t.size, np.int8),
                                        -np.ones(t.size, np.int8)))
                weights = np.broadcast_to(
                    np.concatenate((1j * h, -1j * h)), (z.size, 2 * t.size))
                values = chi.contour(tau, weights, signs, z)
            values = (values,) if z.size == 1 else values
            if ordered:
                reflected_values = (
                    (reflected_values,) if z.size == 1 else reflected_values)
            else:
                reflected_values = (None,) * len(points)
            for point, sample, chi_reflected in zip(
                    points, values, reflected_values):
                write_full(point, sample)
                if ordered:
                    write_reflected(point, chi_reflected)
                _chi_bar.step()


def build_mpa_fit(
    run_dir, label, *, wfns, V_q, quad, sym, centroid_indices, wfn=None,
    wfn_fingerprint_binding=None,
    charge_zeta_identity=None,
    charge_zeta_source_path=None,
    head_resolver, config, meta, mesh_xy, energy_reference=0.0,
    tile_bytes=None, plan=None, iteration_head_response=None,
    occupation_state=None, material_class, head_channel=None, wc_source=None,
    print_fn=print,
):
    """Write body/head samples and fits; return path plus iteration head.

    ``wc_source`` is the ONE seam ``screening_diagrams`` moves.  ``None``
    (the default) is :func:`_solve_wc` — Wc(z) from the Dyson solve of the
    sampled chi, the RPA path, byte-for-byte what this function has always
    done.  Under ``w_bse`` the caller passes
    ``gw.screening_bse.make_ladder_wc_source(...)``, which writes the same
    per-z, per-wedge-q ``Wc`` slabs into the same store from the ladder
    resolvent instead.  Everything downstream of the seam — the sample
    plan, the Pade fit, the SlabIO store lifecycle, the head fit and the
    Sigma consumer — is the same code on both branches; the ONLY
    difference the store records is the provenance stamp below.
    """
    # The former blanket metal gate (mpa_metal_evaluator_unavailable) is
    # discharged: occupation-weighted chi (fractional contour + the finite-q
    # ordered-pair origin sample) and the weighted Sigma branches landed in Wave 1.
    # A metal plan still refuses without an OccupationState — here, before
    # any inode exists, and again at the _evaluate_samples seam — and that
    # refusal is now the only gate on the deck path: the driver-level
    # UNIMPLEMENTED_MODES row was deleted when the metal pipeline ran E2E.
    _require_metal_occupations(material_class, occupation_state)
    if hasattr(sym, "trs_allowed"):
        _require_metal_time_reversal(material_class, sym.trs_allowed)
    if wc_source is not None and material_class == "metal":
        raise ValueError(
            "GATE w_bse_insulators_only: an alternate ladder wc_source "
            "requires an insulating WFN (the material class is inferred "
            "from the WFN occupations); keep the default RPA source for a "
            "metal.")
    from common.collectives import barrier, process_rank

    root = os.path.abspath(os.fspath(run_dir))
    if process_rank() == 0:
        os.makedirs(root, exist_ok=True)
    barrier("mpa.model.mkdir", print_fn=print_fn)

    n_p = int(config.mpa.n_poles)
    omega_m = float(quad.x_max)
    plan = (make_mpa_plan(config, quad, material_class=material_class)
            if plan is None else plan)
    z_all = sample_plan.plan_z(plan)
    sample_plan.refuse_unsupported(plan, delta_max=omega_m)
    if iteration_head_response is not None:
        response_z = np.asarray(
            iteration_head_response.omegas[:z_all.size],
            dtype=np.complex128)
        if response_z.shape != z_all.shape or not np.array_equal(
                response_z, z_all):
            raise ValueError(
                "QSGW head and MPA body must use the identical stamped z grid")
        overrides = (
            config.head.vhead,
            config.head.whead_0freq,
            config.head.whead_imfreq,
        )
        if any(value is not None for value in overrides):
            raise ValueError(
                "multipoint QSGW-MPA head samples cannot be combined with "
                "single-frequency vhead/whead overrides")

    q_idx, tables, closure_verdict = _q_wedge(sym, centroid_indices, meta)
    ordered = bool(
        material_class == "insulator" and not bool(sym.trs_allowed))
    if ordered and wc_source is not None:
        raise ValueError(
            "GATE mpa_ordered_ladder_unimplemented: measured-broken-TR "
            "MPA currently requires the RPA Dyson source so both ordered "
            "frequency partners can be solved; use screening_diagrams = "
            "w_rpa or implement the reflected ladder source at the one "
            "wc_source seam.")
    sample_path, fit_path = iteration_artifact_paths(root, label)
    protected_fit = mpa_store.refuse_finalized_fit_replacement(
        fit_path,
        overwrite_completed=config.mpa.overwrite_completed_artifacts,
    )
    if protected_fit is not None:
        log.info(
            "  MPA destructive regeneration was explicitly requested for "
            f"the finalized fit store {protected_fit}.")
    varpi = np.unique(z_all.imag)
    line = np.searchsorted(varpi, z_all.imag).astype(np.int32)
    # PROVENANCE (QUALITY_PATTERNS #10).  RPA poles and ladder poles have
    # identical shapes, identical certification and identical
    # plausibility; only the stamp distinguishes them, and the Sigma
    # consumer asserts it at load (mpa_store.validate_fit_store).
    diagrams = str(getattr(
        getattr(config.screening, "diagrams", "w_rpa"), "value",
        getattr(config.screening, "diagrams", "w_rpa")))
    provenance = {
        "screening_diagrams": diagrams,
        **_canonical_wfn_identity(wfn, wfn_fingerprint_binding),
        **_canonical_charge_zeta_identity(
            charge_zeta_identity, source_path=charge_zeta_source_path or os.path.join(
                root, f"isdf_tensors_{int(meta.n_rmu)}.h5")),
    }
    # The origin shift is stamped ONLY when the deck declared it: it enters
    # mpa_store's `extra` channel as the additive attr
    # ``mpa_prov_metal_origin_shift_ry``, outside _SAMPLING_ORDER and so
    # outside the ω-grid digest.  A deck that leaves the key unset writes
    # the byte-identical store it wrote before the key existed, which is
    # the whole reason this is `extra` and not a sixth sampling field.
    sampling_record = {"protocol": "double_parallel", "varpi": varpi,
                       "n_p": n_p, "alpha": config.mpa.sampling_alpha,
                       "omega_max": omega_m}
    if config.mpa.sampling_schedule != "nested":
        sampling_record["sampling_schedule"] = config.mpa.sampling_schedule
    if config.mpa.metal_origin_shift_ry is not None:
        sampling_record["metal_origin_shift_ry"] = float(
            config.mpa.metal_origin_shift_ry)
    common = dict(
        n_omega=z_all.size, n_q_on_disk=q_idx.size,
        n_mu=meta.n_rmu, n_rmu_logical=meta.n_rmu, tables=tables,
        closure_verdict=closure_verdict,
        omega=z_all, omega_line=line, energy_unit="Ry",
        sampling=sampling_record, provenance=provenance)
    components = [dict(common, name=_CHI), dict(common, name=_WC)]
    if ordered:
        reflected_common = dict(common)
        reflected_common.update(
            omega=-np.conj(z_all),
            omega_line=line)
        components.append(dict(reflected_common, name=_CHI_REFLECTED))
        negative_common = dict(common)
        negative_common.update(
            omega=-z_all,
            omega_line=line)
        components.append(dict(negative_common, name=_WC_NEGATIVE))

    sample_headers = mpa_store.prepare_w_sample_store_collective(
        sample_path, components, mesh_xy=mesh_xy,
        overwrite_incompatible=config.mpa.overwrite_completed_artifacts)
    ready = {
        name: np.asarray(header["data_ready"], dtype=bool)
        for name, header in sample_headers.items()
    }
    resumed_slabs = sum(int(bits.sum()) for bits in ready.values())
    if resumed_slabs:
        log.info(
            f"  MPA sample resume: preserving {resumed_slabs} ready "
            "component-frequency slabs; chi and Wc readiness are independent.")

    routes = sample_plan.plan_routes(plan)
    def _chi_needed(point):
        index = int(point["index"])
        return (not ready[_CHI][index]
                or (ordered and not ready[_CHI_REFLECTED][index]))
    routes = {
        "existing": tuple(
            point for point in routes["existing"] if _chi_needed(point)),
        "lines": tuple(
            (varpi_i, tuple(point for point in points if _chi_needed(point)))
            for varpi_i, points in routes["lines"]
            if any(_chi_needed(point) for point in points)),
    }
    metal = material_class == "metal"
    kminq_rows = _metal_kminq_rows(sym, q_idx) if metal else None
    gamma_matches = np.flatnonzero(np.asarray(q_idx, np.int64) == 0)
    gamma_row = int(gamma_matches[0]) if gamma_matches.size == 1 else None

    def _write_full(point, chi):
        if not ready[_CHI][int(point["index"])]:
            _write_sample(
                sample_path, point["index"], chi, q_idx, meta, mesh_xy,
                z_all.size)

    def _write_wedge(point, chi_wedge):
        if ready[_CHI][int(point["index"])]:
            return
        chi_wedge = _to_store_order(chi_wedge, meta)
        chi_wedge.block_until_ready()
        mpa_store.write_w_slab_collective(
            sample_path, _CHI, point["index"], chi_wedge, mesh_xy=mesh_xy,
            global_shape=(z_all.size, q_idx.size, meta.n_rmu, meta.n_rmu))

    def _write_reflected(point, chi):
        if not ready[_CHI_REFLECTED][int(point["index"])]:
            _write_sample(
                sample_path, point["index"], chi, q_idx, meta, mesh_xy,
                z_all.size, name=_CHI_REFLECTED)

    with timing.section("mpa.chi0"):
        _evaluate_samples(
            wfns, routes, quad, config, meta, mesh_xy,
            material_class=material_class,
            sym=sym,
            energy_reference=energy_reference,
            occupation_state=occupation_state,
            write_full=_write_full, write_wedge=_write_wedge,
            kminq_rows=kminq_rows,
            write_reflected=_write_reflected if ordered else None,
            print_fn=print_fn)

    from symmetry_maps import QirrOperator
    V = QirrOperator.of(V_q).at_rows(q_idx)
    with timing.section("mpa.dyson"):
        if wc_source is None:
            iteration_head = _solve_wc(
                sample_path, V, z_all, q_idx, meta, mesh_xy,
                config.backend.w_dyson_solver,
                head_response=iteration_head_response,
                head_channel=head_channel,
                sym=sym,
                wfn=wfn,
                config=config,
                print_fn=print_fn,
                distrib_la_batched_route=getattr(
                    config.backend, "distrib_la_batched_route", "batch_reshard"),
                reflected_chi_name=_CHI_REFLECTED if ordered else None,
                negative_wc_name=_WC_NEGATIVE if ordered else None,
                wc_ready=ready[_WC],
                negative_wc_ready=(ready[_WC_NEGATIVE] if ordered else None),
            )
        else:
            if iteration_head_response is not None:
                raise ValueError(
                    "GATE w_bse_self_consistency_unimplemented: a ladder "
                    "wc_source cannot consume per-iteration QSGW head state; "
                    "use screening_diagrams = w_rpa for self-consistency.")
            iteration_head = wc_source(
                sample_path, V, z_all, q_idx, meta, mesh_xy,
                config.backend.w_dyson_solver,
                wc_ready=ready[_WC])
    with timing.section("mpa.fit"):
        _, report = _fit_body(
            sample_path, fit_path, z_all, n_p, tile_bytes, mesh_xy,
            provenance=provenance, occupation_state=occupation_state,
            solve=config.mpa.pole_solver,
            w_negative_name=_WC_NEGATIVE if ordered else None,
            overwrite_incompatible=config.mpa.overwrite_completed_artifacts)
    # ``_fit_body`` publishes through parallel HDF5 while the scalar-head
    # writer opens the same file through serial h5py.  A context-manager
    # return is rank-local: without this process barrier rank 0 can enter
    # h5py while a slower peer still owns the FFI writer, leaving HDF5's
    # superblock write-consistency flag set and refusing the ledger open.
    from common.collectives import barrier
    barrier("mpa_body_fit_closed_before_head")
    from gw.qsgw_head import head_moment_m1, head_quadrature_omegas
    metal = material_class == "metal"
    moment_m1 = None
    if isinstance(iteration_head, tuple):
        head_fit_samples = iteration_head
        iteration_head = None
        head_model = f"bgw_q0shift_{config.mpa.pole_solver}"
    elif iteration_head is None:
        head_fit_samples = tuple(
            head_resolver.at(complex(z)) for z in z_all)
        correction = getattr(
            config.head.correction, "value", config.head.correction)
        head_model = (
            "head_off_zero" if correction == "off"
            else f"dft_direct_{config.mpa.pole_solver}")
        nodes = head_quadrature_omegas(config)
        moment_m1 = head_moment_m1(
            head_fit_samples + tuple(head_resolver.at(z) for z in nodes),
            tuple(z_all) + nodes, metal=metal)
    else:
        rows = (_quadrature_rows(iteration_head.omegas, config)
                if iteration_head_response is not None else ())
        if rows:
            if gamma_row is None:
                raise ValueError(
                    "GATE mpa_quadrature_head_gamma: the head's imaginary-axis rows "
                    "fold through W_body(Gamma), but the q wedge has no single Gamma row")
            body_at = _fitted_gamma_body(fit_path, gamma_row, V[gamma_row], meta, mesh_xy)
            iteration_head = _fold_quadrature_rows(
                iteration_head, iteration_head_response, rows, body_at,
                wfn=wfn, meta=meta, config=config, mesh_xy=mesh_xy)
            del body_at
            barrier("mpa_quadrature_head_body_read")
        moment_m1 = head_moment_m1(iteration_head.samples, iteration_head.omegas,
                                   metal=metal)
        head_fit_samples = iteration_head.samples[:z_all.size]
        if bool(getattr(
                config.head, "uses_bgw_metal_q0shift", False)):
            head_model = f"bgw_q0shift_{config.mpa.pole_solver}"
        elif (head_fit_samples
              and getattr(getattr(head_fit_samples[0], "response_kind", None),
                          "value", None) == "micro_reducible"):
            head_model = (
                f"bse_resolvent_micro_{config.mpa.pole_solver}")
        else:
            head_model = (
                f"qsgw_schur_{config.mpa.pole_solver}"
                if (iteration_head_response is not None
                    and iteration_head_response.Y_x is not None)
                else f"qsgw_direct_{config.mpa.pole_solver}"
            )
    fit_ledger = mpa_store.fit_completion_ledger(fit_path)
    _fit_head_samples(
        fit_path,
        head_fit_samples,
        z_all,
        n_p,
        fit_ledger["w_grid_hash"],
        mesh_xy,
        model=head_model,
        solve=config.mpa.pole_solver,
        occupation_state=occupation_state,
        moment_m1=moment_m1,
        print_fn=print_fn,
    )
    # COMPLETE is the last mutation of the two-part transaction.  A crash
    # after body checkpointing or during head publication leaves the store
    # explicitly incomplete; the next run validates/skips the body and
    # republishes the tiny head before reaching this stamp.
    from common.collectives import process_rank
    if process_rank() == 0:
        from file_io.commit_state import open_h5_settled as _open_mpa_settled
        from file_io.tagged_arrays import write_artifact_identity as _write_mpa_art
        _mpa_art = _mpa_expected_artifact_identity(
            wfn=wfn, config=config, meta=meta,
            material_class=material_class,
            occupation_state=occupation_state,
            head_model=head_model,
        )
        with _open_mpa_settled(fit_path, "a") as _h5_mpa_out:
            _write_mpa_art(_h5_mpa_out, _mpa_art)
        mpa_store.finalize_fit_store(
            fit_path, certification=report["certification"],
            require_head=True)
    barrier("mpa_body_and_head_finalized")
    log.info(fit_driver.format_cost_report(report))
    from common.production_report import emit_file_written
    _cert = report.get("certification") or {}
    _im_vals = sorted({round(float(z.imag) * 13.605693122994, 4) for z in np.asarray(z_all) if abs(z.imag) > 0})
    _shift_s = (
        f"; varpi = {', '.join(f'{v:g}' for v in _im_vals[:2])} eV"
        if _im_vals else ""
    )
    _mpa_det = [
        ("fit", f"{int(n_p)} poles ({config.mpa.pole_solver}) from {len(z_all)} samples{_shift_s}"),
    ]
    if isinstance(_cert, dict) and _cert:
        _c_parts = []
        _max_r = _cert.get("max_rel_residual") or _cert.get("max_error")
        if _max_r is not None:
            _c_parts.append(f"max rel res {float(_max_r):.2e}")
        _cond = _cert.get("max_condition") or _cert.get("fit_condition")
        if _cond is not None:
            _c_parts.append(f"max cond {float(_cond):.2e}")
        _guard_f = _cert.get("pole_guard_fraction") or _cert.get("repaired_fraction")
        if _guard_f is not None:
            _c_parts.append(f"pole guard {100.0 * float(_guard_f):.2f}%")
        if _c_parts:
            _mpa_det.append(("quality", "; ".join(_c_parts)))
    emit_file_written(
        os.path.basename(str(fit_path)),
        os.path.abspath(str(fit_path)),
        details=_mpa_det,
    )
    return fit_path, iteration_head


__all__ = [
    "build_mpa_fit",
    "make_mpa_plan",
    "make_mpa_plan_from_fit",
    "validate_reused_mpa_fit",
    "retain_iteration_artifacts",
    "iteration_artifact_paths",
]
