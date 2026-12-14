"""QP wavefunction rotation matrix I/O.

Three writers live here:

* :func:`write_qp_rotations_h5` — small ``(U, E_qp)`` companion file used
  by tools that want to apply the QP rotation themselves.
* :func:`write_qp_wfn_h5` — full BGW-compatible ``WFN.h5`` with ψ already
  rotated and energies replaced.  This is the canonical "QP WFN" output
  consumed by downstream BSE / restart paths that just want a WFN.h5
  drop-in replacement.
* :func:`write_complete_wfn_h5` — the same collective writer on the same
  source header for a band set computed elsewhere (``psp.run_dense_h``:
  every band of the G-sphere basis).

WHICH k-SET ``qp_wfn_rotations.h5`` IS STORED ON
------------------------------------------------------------------------
Historically: the full BZ, always, with nothing on the file saying so.
Now: the FILE WEDGE (``wfn.kpoints``, ``sym.nk_red`` rows — the k-set
``kirr_to_kfull`` already addressed) when the writer can PROVE the
reduction loses nothing, and the full BZ otherwise.

The stamping model is ``kin_ion.h5``'s and the constants are ITS
constants, imported rather than re-spelled: ``k_storage`` /
``k_storage_version`` / ``n_sym_spatial`` per dataset, the two unfold
tables beside the arrays, and **a dataset with no ``k_storage`` attr read
as ``"full"``**.  One stamp contract for three files is the point; a
second copy here would be a second place for the version and the refusals
to drift.

WHY THE PROOF, AND WHY IT IS NOT OPTIONAL.  ``U_mnk`` is NOT a scalar
operator like ``kin_ion``.  It is a stack of EIGENVECTORS, defined up to a
phase and — inside a degenerate multiplet — up to a unitary mixing, so
"the star relation holds for this quantity" is a statement about HOW THIS
RUN PRODUCED IT, not about the physics:

* Self-consistent runs with ``sc_on_ibz`` (the default) diagonalise on the
  wedge and broadcast, so the full-BZ rows ARE gathers and the wedge form
  is exact.
* The one-shot path runs an independent ``eigh`` at every full-BZ k
  (``gw_jax.py``), so its off-wedge rows are a different gauge and
  discarding them WOULD lose information.

Both write this file.  Rather than encode which caller is which — a rule
that decays the moment a third producer appears — :func:`write_qp_rotations_h5`
performs the round trip on the arrays in hand and keeps the wedge only if
it reproduces them.  ``"auto"`` therefore means "the wedge, if this run's
own numbers say the wedge is enough", and a file that carries the stamp is
a file whose reconstruction was checked by the process that wrote it.

Nothing here weakens the absent-means-full rule: an old file, a
hand-written test file and a full-BZ file written today are all read
verbatim, because the discriminator is an attribute no old writer wrote.
"""
import functools
import json
import os

import numpy as np
import h5py

from .kin_ion import (
    IRR_IDX_DATASET,
    K_STORAGE_ATTR,
    K_STORAGE_FULL,
    K_STORAGE_IBZ,
    K_STORAGE_VALUES,
    K_STORAGE_VERSION,
    K_STORAGE_VERSION_ATTR,
    N_SYM_SPATIAL_ATTR,
    SYM_IDX_DATASET,
    broadcast_ibz_to_full_bz,
)
from .sigma_output import SIGMA_EVAL_PROVENANCE_ATTR

#: Legal values of the independent ``qp_rotations_k_storage`` input key:
#:
#:   auto — store the file wedge IF the round trip reproduces the full-BZ
#:          arrays exactly; the full BZ otherwise, saying which array and
#:          by how much.
#:   full — the old bytes, unconditionally.  Does not ask the question.
#:   ibz  — REFUSE rather than fall back, for a run that believes its rows
#:          are gathers and wants to be told the day they stop being.
QP_ROTATIONS_K_STORAGE = ("auto", "full", "ibz")

#: The datasets that MOVE onto the wedge — the physics arrays, and only
#: those.  Each is star-invariant in the sense the gather needs: a member of
#: a star holds the same matrix (or the same energies) as its parent.
QP_ROT_K_DATASETS = ("U_mnk", "E_qp_nk_hartree", "E_qp_nk_rydberg")

#: Optional final fixed-N occupation table carried by an SC companion.  It
#: has the same full-BZ k axis as U/E but spans the complete logical band
#: ladder.  Legacy and one-shot companions legitimately omit it.
QP_ROT_OCCUPATIONS_DATASET = "occupations_kn"

#: Optional complete final energy ladder carried by an SC companion.  The
#: active slice must equal ``E_qp_nk_rydberg``; columns outside that slice
#: preserve the exact base energies (including the final sum-band scissor)
#: that the direct QP-WFN writer consumed.  A postprocessor can therefore
#: reproduce one matched E/f state without reconstructing the tail from the
#: mean-field WFN.
QP_ROT_FULL_ENERGIES_DATASET = "E_full_nk_rydberg"

#: Optional SC continuation policy carried by the compact companion.  The
#: masks remain on the full BZ even when U/E reduce to the file wedge: they are
#: tiny, DFT-identity-labelled state, and the warm initializer selects them
#: onto its own loop k-set only after source-WFN/frame authentication.
QP_ROT_SC_POLICY_GROUP = "sc_seed_policy"
QP_ROT_SC_POLICY_SCHEMA = "lorrax.sc-seed-policy.v1"
QP_ROT_SC_PROTECTED_DATASET = "protected_mask_kn"
QP_ROT_SC_IN_RANGE_DATASET = "in_range_mask_kn"
QP_ROT_SCISSOR_FIELDS = (
    "alpha_v", "beta_v_ev", "alpha_c", "beta_c_ev",
    "n_fit_v", "n_fit_c", "rmse_v_ev", "rmse_c_ev",
    "w_fit_v", "w_fit_c",
)
_QP_ROT_SCISSOR_INT_FIELDS = ("n_fit_v", "n_fit_c")


def normalize_qp_sc_seed_policy(policy, *, nk: int, nb: int):
    """Validate the optional SC partition/frozen-active-law payload."""
    if policy is None:
        return None
    if set(policy) != {"protected_mask", "in_range_mask", "active_scissor"}:
        raise ValueError(
            "SC seed policy must contain exactly protected_mask, "
            "in_range_mask and active_scissor.")
    out = {}
    for key in ("protected_mask", "in_range_mask"):
        value = np.asarray(policy[key])
        if value.shape != (int(nk), int(nb)):
            raise ValueError(
                f"SC seed policy {key} has shape {value.shape}; expected "
                f"{(int(nk), int(nb))}.")
        if value.dtype != np.bool_ and not np.all((value == 0) | (value == 1)):
            raise ValueError(f"SC seed policy {key} is not boolean.")
        out[key] = np.asarray(value, dtype=bool)
    fit = policy["active_scissor"]
    if fit is None:
        out["active_scissor"] = None
        return out
    if set(fit) != set(QP_ROT_SCISSOR_FIELDS):
        raise ValueError(
            "SC seed active_scissor fields differ from the ScissorFit "
            f"contract: got {sorted(fit)}, want {sorted(QP_ROT_SCISSOR_FIELDS)}.")
    normalized_fit = {}
    for name in QP_ROT_SCISSOR_FIELDS:
        value = fit[name]
        if name in _QP_ROT_SCISSOR_INT_FIELDS:
            number = int(value)
            if number != value or number < 0:
                raise ValueError(
                    f"SC seed active_scissor {name} must be a nonnegative "
                    f"integer; got {value!r}.")
            normalized_fit[name] = number
        else:
            number = float(value)
            if not np.isfinite(number):
                raise ValueError(
                    f"SC seed active_scissor {name} must be finite; "
                    f"got {value!r}.")
            if name.startswith("rmse_") or name.startswith("w_fit_"):
                if number < 0.0:
                    raise ValueError(
                        f"SC seed active_scissor {name} must be nonnegative; "
                        f"got {number!r}.")
            normalized_fit[name] = number
    out["active_scissor"] = normalized_fit
    return out

#: ``kpoints_crys`` and ``kirr_to_kfull`` STAY ON THE FULL BZ, always, and
#: that is not an oversight.
#:
#: ``broadcast_ibz_to_full_bz`` is a GATHER: every member of a star receives
#: its parent's row verbatim.  For an operator that commutes with the
#: symmetry, that IS the right answer.  For the k-VECTORS it is not, because
#: k is the one quantity in this file that the symmetry operation changes —
#: a gather would hand every member of a star its parent's coordinates.
#: MEASURED on ``si_cohsex_debug``: ``max|Δ| = 7.500000e-01``, and NOT a
#: reciprocal-lattice vector, so no modulo-G reading rescues it.
#:
#: They are also 1,536 and 32 bytes on that deck against 3.5 MB of ``U_mnk``,
#: so there is nothing to win.  Leaving them alone keeps the file's own
#: coordinate table and index table meaning exactly what they always meant,
#: which is what lets the two in-tree consumers unfold and then index as
#: before.
QP_ROT_FULL_BZ_DATASETS = ("kpoints_crys", "kirr_to_kfull")

#: Small, non-k-reduced datasets that define which Hamiltonian the physics
#: arrays belong to.  Consumers of both ``U_mnk`` and ``E_qp`` must read
#: these through :func:`read_qp_rotations_artifact`; opening the HDF5 file a
#: second time in each driver would create another metadata contract.
QP_ROT_METADATA_DATASETS = ("band_range", "kpoints_crys", "kgrid")

#: Source mean-field identity for the DFT-band basis in which ``U_mnk`` is
#: expressed.  These are root attributes because they do not carry a k axis
#: and must survive either full-BZ or wedge storage unchanged.
QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR = "source_wfn_fingerprint_scheme"
QP_ROT_WFN_FINGERPRINT_ATTR = "source_wfn_fingerprint"


def _require_wfn_fingerprint(value, *, where: str) -> str:
    """Validate the canonical owner's lowercase SHA-256 representation."""
    fingerprint = str(value).strip()
    if (len(fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in fingerprint)):
        raise ValueError(
            f"{where} must be a 64-digit lowercase hexadecimal SHA-256, "
            f"got {value!r}.")
    return fingerprint


#: Root attribute :func:`write_qp_wfn_h5` stamps on its output, and the ONLY
#: content-based way to tell a QP WFN.h5 from a mean-field one.  A QP WFN's ψ
#: and E are a matched pair — the rotated orbitals carry the eigenvalues that
#: produced the rotation — and a consumer that then applies a second,
#: DFT-band-labelled ``eqp1.dat`` ladder discards the canonical ones and
#: relabels rotated orbitals with someone else's band ordering (measured on
#: the MoS2 run-82 parent smoke, JID 57269074 step .128; deck
#: ``exciton_parent_smoke.in:9`` selects ``WFN_qp.h5`` and the wrapper passes
#: ``eqp_corrections = eqp1.dat``).  Until this stamp existed the only discriminator was
#: the FILENAME, which is not a fact about the contents.
#:
#: ABSENT MEANS UNVERIFIABLE, NOT MEAN-FIELD — the same reading the
#: ``k_storage`` stamps above take.  Every WFN.h5 written before this stamp,
#: and every one written by BerkeleyGW or ``pw2bgw``, carries nothing here.
QP_WFN_ATTR = "qp_wfn_scheme"

#: Versioned so a future change of what "rotated" means is a different word
#: rather than the same word meaning something else.
QP_WFN_SCHEME = "lorrax-qp-wfn-v1"

#: Additive method provenance shared by the compact rotations file and the
#: matched WFN.  These facts describe how the stored E/U pair was obtained;
#: they do not change the v1 matched-pair contract above.  The Sigma
#: evaluation spelling is imported from ``sigma_output``, which owns that
#: vocabulary for ``sigma_mnk.h5`` as well.
QP_SOLVER_ATTR = "qp_solver"
QP_ENERGY_DEFINITION_ATTR = "qp_energy_definition"

#: Additive occupation provenance for a matched QP WFN.  These names mirror
#: the canonical occupation record's fields while keeping the QP-WFN format
#: prefix distinct from the MPA store's ``mpa_*`` attributes.
QP_WFN_OCC_HASH_ATTR = "qp_wfn_occ_hash"
QP_WFN_OCC_MU_RY_ATTR = "qp_wfn_occ_mu_ry"
QP_WFN_OCC_FAMILY_ATTR = "qp_wfn_occ_smearing_family"
QP_WFN_OCC_WIDTH_RY_ATTR = "qp_wfn_occ_smearing_width_ry"
QP_WFN_OCC_NELEC_ATTR = "qp_wfn_occ_nelec"


def _qp_provenance_attrs(*, qp_solver=None, qp_energy_definition=None,
                         sigma_eval_provenance=None) -> dict[str, str]:
    """Validate and return the all-or-none additive QP provenance attrs."""
    values = {
        QP_SOLVER_ATTR: qp_solver,
        QP_ENERGY_DEFINITION_ATTR: qp_energy_definition,
        SIGMA_EVAL_PROVENANCE_ATTR: sigma_eval_provenance,
    }
    present = [name for name, value in values.items() if value is not None]
    if present and len(present) != len(values):
        missing = [name for name, value in values.items() if value is None]
        raise ValueError(
            "QP artifact provenance is all-or-none; got "
            f"{present}, missing {missing}.")
    return ({name: str(value) for name, value in values.items()}
            if present else {})


def _qp_occupation_attrs(occupation_state) -> dict[str, object]:
    """Return the final occupation state's all-or-none QP-WFN stamps."""
    if occupation_state is None:
        return {}
    return {
        QP_WFN_OCC_HASH_ATTR: str(occupation_state.occ_hash),
        QP_WFN_OCC_MU_RY_ATTR: float(occupation_state.mu_ry),
        QP_WFN_OCC_FAMILY_ATTR: str(occupation_state.smearing_family),
        QP_WFN_OCC_WIDTH_RY_ATTR: float(
            occupation_state.smearing_width_ry),
        QP_WFN_OCC_NELEC_ATTR: float(occupation_state.n_electrons),
    }


def _h5_attr_scalars(attrs) -> dict:
    """Return HDF5 scalar attributes with byte strings decoded."""
    return {
        key: (value.decode() if isinstance(value, bytes) else value)
        for key, value in attrs.items()
    }

#: Small top-level dataset carried by a restart bundle to say which WFN
#: supplied its matched ``psi_parent_y`` / ``enk_full`` state.  The payload is
#: JSON owned and parsed in this module; restart I/O only transports the
#: opaque bytes through its incumbent SlabIO metadata path.
QP_STATE_SOURCE_DATASET = "qp_state_source_provenance"
QP_STATE_SOURCE_SCHEMA = 1


def _wedge_reduction(payload, kirr_to_kfull, star_tables):
    """``(reduced_payload, worst_by_name)`` — the round trip, MEASURED.

    Reduces every array in ``payload`` to the file wedge by taking the
    ``kirr_to_kfull`` rows, unfolds each straight back through the single
    adapter, and returns the reduced arrays beside the worst absolute
    deviation of the reconstruction from the array it came from.

    It is deliberately the WHOLE round trip and not a cheaper equivalence
    check.  What the caller needs to know is not "do these rows look like a
    star" but "will the reader that unfolds this file get back the bytes I
    am about to discard", and the only statement of that is the reader's own
    composition, run forwards.

    ``reduce`` is a plain row take rather than
    ``symmetry_maps.reduce_full_bz_to_file_wedge`` because the table is
    already in hand — ``kirr_to_kfull`` IS ``sym.kirr_fullids``, which is
    what that function selects by — and the writer has no ``SymMaps``.  The
    UNFOLD, which is the half with a convention in it, goes through
    ``kin_ion.broadcast_ibz_to_full_bz`` like every other unfold in the
    tree.
    """
    rows = np.asarray(kirr_to_kfull, dtype=np.int64)
    irr_idx_k, sym_idx_k, n_sym_spatial = star_tables
    reduced, worst = {}, {}
    for name, arr in payload.items():
        if arr is None:
            continue
        full = np.asarray(arr)
        red = full[rows]
        back = np.asarray(broadcast_ibz_to_full_bz(
            red, irr_idx_k, sym_idx_k, n_sym_spatial))
        reduced[name] = red
        worst[name] = (float(np.max(np.abs(back - full)))
                       if full.size else 0.0)
    return reduced, worst


def _is_sharded_device_array(arr) -> bool:
    """True iff ``arr`` is a JAX array distributed across more than one shard."""
    sh = getattr(arr, "sharding", None)
    if sh is None:
        return False
    spec = getattr(sh, "spec", None)
    if spec is None:
        return False
    return any(p is not None for p in spec)


def _sharded_wedge_reduction_U(U_full, kirr_to_kfull, star_tables):
    """Sharded on-device round-trip check for ``U_mnk`` without host gather."""
    import jax
    import jax.numpy as jnp

    rows = np.asarray(kirr_to_kfull, dtype=np.int64)
    irr_idx_k, sym_idx_k, n_sym_spatial = star_tables
    U_red = U_full[rows]
    U_back = broadcast_ibz_to_full_bz(U_red, irr_idx_k, sym_idx_k, n_sym_spatial)
    worst = float(jax.device_get(jnp.max(jnp.abs(U_back - U_full)))) if U_full.size else 0.0
    return U_red, worst


def _write_qp_rotations_h5_collective(
    filepath: str,
    U_mnk,
    *,
    mesh,
    payload_host: dict,
    band_start: int,
    band_stop: int,
    kpoints_crys: np.ndarray,
    nkx: int,
    nky: int,
    nkz: int,
    kpoints_reduced,
    kirr_to_kfull,
    k_storage: str,
    star_tables,
    provenance: dict,
    occupation_provenance: dict,
    source_wfn_scheme: str,
    source_wfn_fingerprint: str,
    sc_seed_policy,
    say,
) -> str:
    """COLLECTIVE ``SlabIO`` writer for ``qp_wfn_rotations.h5`` keeping ``U_mnk`` sharded."""
    from .slab_io import SlabIO

    stored = K_STORAGE_FULL
    U_to_write = U_mnk
    kirr_full_bz = (None if kirr_to_kfull is None
                    else np.asarray(kirr_to_kfull, dtype=np.int32))
    if k_storage != "full":
        missing = [n for n, v in (("kirr_to_kfull", kirr_full_bz),
                                  ("star_tables", star_tables)) if v is None]
        if missing:
            raise ValueError(
                f"write_qp_rotations_h5: k_storage={k_storage!r} needs "
                f"{missing} and got None.")
        nk_full = int(U_mnk.shape[0])
        irr = np.asarray(star_tables[0], dtype=np.int32)
        if irr.size != nk_full:
            raise ValueError(
                f"write_qp_rotations_h5: irr_idx_k describes {irr.size} "
                f"full-BZ k but the arrays carry {nk_full} rows.")
        n_star = int(np.unique(irr).size)
        nk_red = int(kirr_full_bz.size)
        reasons = []
        if n_star != nk_red:
            reasons.append(
                f"the file wedge has {nk_red} rows but irr_idx_k names only "
                f"{n_star} distinct parents")
        reduced_host, worst = _wedge_reduction(payload_host, kirr_full_bz, star_tables)
        U_red, worst_u = _sharded_wedge_reduction_U(U_mnk, kirr_full_bz, star_tables)
        worst["U_mnk"] = worst_u
        bad = {n: d for n, d in worst.items() if d != 0.0}
        if bad:
            reasons.append(
                "the full-BZ rows are not the unfold of the wedge rows ("
                + ", ".join(f"{n} max|Δ| = {d:.6e}"
                            for n, d in sorted(bad.items())) + ")")
        if reasons:
            detail = "; ".join(reasons)
            if k_storage == "ibz":
                raise ValueError(
                    f"write_qp_rotations_h5: k_storage='ibz' was asked for "
                    f"and the wedge form is not writable — {detail}.")
            say(f"  qp_wfn_rotations: k_storage='auto' -> FULL BZ; {detail}.")
        else:
            stored = K_STORAGE_IBZ
            payload_host = reduced_host
            U_to_write = U_red
            say(f"  qp_wfn_rotations: k axis REDUCED to the file wedge, "
                f"{nk_full} -> {len(kirr_full_bz)} rows; the round trip "
                f"reproduces every dataset exactly (max|Δ| = 0).")

    u_shape = tuple(int(s) for s in U_to_write.shape)
    root_attrs = {
        "description": (
            "QP rotation data for transforming DFT wavefunctions to QP basis. "
            "U_mnk[k,m,n] = <m_DFT|n_QP>. "
            "To rotate: c_qp[n,G] = sum_m U[k,m,n] * c_dft[m,G] (i.e. c_qp = U^T @ c_dft)"
        ),
        "energy_units": "E_qp_nk_hartree in Hartree, E_qp_nk_rydberg in Rydberg",
        "band_convention": "0-based indexing; bands [band_start, band_stop) were computed",
        QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR: source_wfn_scheme,
        QP_ROT_WFN_FINGERPRINT_ATTR: source_wfn_fingerprint,
        **provenance,
        **occupation_provenance,
    }
    if kirr_to_kfull is not None:
        root_attrs["mapping_description"] = (
            "kirr_to_kfull[ik_red] gives the index into kpoints_crys/U_mnk/E_qp_nk "
            "for the reduced k-point ik_red from WFN.h5"
        )
    ibz_attrs = None
    if stored == K_STORAGE_IBZ:
        irr_idx_k, sym_idx_k, n_sym_spatial = star_tables
        ibz_attrs = {
            K_STORAGE_ATTR: K_STORAGE_IBZ,
            K_STORAGE_VERSION_ATTR: K_STORAGE_VERSION,
            N_SYM_SPATIAL_ATTR: int(n_sym_spatial),
            "nk_full": int(np.asarray(irr_idx_k).size),
        }

    expected_bytes = int(np.prod(u_shape)) * 16
    with SlabIO(filepath, mode="w", mesh=mesh, expected_bytes=expected_bytes) as io:
        io.create_dataset(
            "U_mnk", shape=u_shape, dtype=np.complex128,
            attrs=ibz_attrs if ibz_attrs is not None else None)
        io.write_slab("U_mnk", U_to_write)
        io.write_attr("E_qp_nk_hartree",
                      np.asarray(payload_host["E_qp_nk_hartree"], dtype=np.float64))
        io.write_attr("E_qp_nk_rydberg",
                      np.asarray(payload_host["E_qp_nk_rydberg"], dtype=np.float64))
        if QP_ROT_FULL_ENERGIES_DATASET in payload_host:
            io.write_attr(QP_ROT_FULL_ENERGIES_DATASET,
                          np.asarray(payload_host[QP_ROT_FULL_ENERGIES_DATASET], dtype=np.float64))
        if QP_ROT_OCCUPATIONS_DATASET in payload_host:
            io.write_attr(QP_ROT_OCCUPATIONS_DATASET,
                          np.asarray(payload_host[QP_ROT_OCCUPATIONS_DATASET], dtype=np.float64))
        if sc_seed_policy is not None:
            io.write_attr(f"{QP_ROT_SC_POLICY_GROUP}/{QP_ROT_SC_PROTECTED_DATASET}",
                          np.asarray(sc_seed_policy["protected_mask"], dtype=np.bool_))
            io.write_attr(f"{QP_ROT_SC_POLICY_GROUP}/{QP_ROT_SC_IN_RANGE_DATASET}",
                          np.asarray(sc_seed_policy["in_range_mask"], dtype=np.bool_))
            fit = sc_seed_policy["active_scissor"]
            pol_attrs = {"schema": QP_ROT_SC_POLICY_SCHEMA,
                         "has_active_scissor": bool(fit is not None)}
            if fit is not None:
                for name in QP_ROT_SCISSOR_FIELDS:
                    pol_attrs[name] = fit[name]
            io.stamp_dataset_attrs(QP_ROT_SC_POLICY_GROUP, pol_attrs)
        io.write_attr("band_range", np.array([band_start, band_stop], dtype=np.int32))
        io.write_attr("kpoints_crys", np.asarray(kpoints_crys, dtype=np.float64))
        io.write_attr("kgrid", np.array([nkx, nky, nkz], dtype=np.int32))
        if kpoints_reduced is not None:
            io.write_attr("kpoints_reduced", np.asarray(kpoints_reduced, dtype=np.float64))
        if kirr_to_kfull is not None:
            io.write_attr("kirr_to_kfull", np.asarray(kirr_to_kfull, dtype=np.int32))
        if stored == K_STORAGE_IBZ:
            irr_idx_k, sym_idx_k, _ = star_tables
            io.write_attr(IRR_IDX_DATASET, np.asarray(irr_idx_k, dtype=np.int32))
            io.write_attr(SYM_IDX_DATASET, np.asarray(sym_idx_k, dtype=np.int32))
            moved = [n for n in QP_ROT_K_DATASETS if n != "U_mnk"]
            if QP_ROT_FULL_ENERGIES_DATASET in payload_host:
                moved.append(QP_ROT_FULL_ENERGIES_DATASET)
            if QP_ROT_OCCUPATIONS_DATASET in payload_host:
                moved.append(QP_ROT_OCCUPATIONS_DATASET)
            for name in moved:
                io.stamp_dataset_attrs(name, ibz_attrs)
        io.stamp_dataset_attrs("/", root_attrs)
    return stored


def write_qp_rotations_h5(
    filepath: str,
    U_mnk: np.ndarray,
    E_qp_nk: np.ndarray,
    band_start: int,
    band_stop: int,
    kpoints_crys: np.ndarray,
    nkx: int,
    nky: int,
    nkz: int,
    kpoints_reduced: np.ndarray = None,
    kirr_to_kfull: np.ndarray = None,
    k_storage: str = "full",
    star_tables=None,
    source_wfn=None,
    print_fn=None,
    qp_solver=None,
    qp_energy_definition=None,
    sigma_eval_provenance=None,
    enk_full_nk_ry: np.ndarray = None,
    occupations_kn: np.ndarray = None,
    occupation_state=None,
    sc_seed_policy: dict = None,
    mesh=None,
):
    """Write QP rotation matrices and eigenvalues to HDF5 file.
    
    This file can be used to postprocess WFN.h5 → WFN_qp.h5 by rotating
    the G-vector coefficients and replacing eigenvalues.
    
    Args:
        filepath: Output path for the h5 file
        U_mnk: Unitary matrices (nk, nb, nb) where U[k,m,n] = <m_DFT|n_QP>
               To rotate coefficients: c_qp_n(G) = Σ_m U[k,m,n] c_dft_m(G)
        E_qp_nk: QP eigenvalues (nk, nb) in Hartree atomic units
        band_start: First band index (0-based) included in the calculation
        band_stop: One past last band index included
        kpoints_crys: Full k-mesh in crystal coordinates (nk, 3)
        nkx, nky, nkz: k-mesh dimensions
        kpoints_reduced: Reduced k-points from WFN.h5 (nk_red, 3), optional
        kirr_to_kfull: Mapping from reduced k-point index to full zone index, optional
        k_storage: one of :data:`QP_ROTATIONS_K_STORAGE`.  ``"full"`` (the
               default, and what every caller got before this argument
               existed) writes the arrays exactly as handed over.  ``"auto"``
               and ``"ibz"`` reduce them to the FILE WEDGE and stamp the
               file, and both need ``kirr_to_kfull`` and ``star_tables``.
        star_tables: ``(irr_idx_k, sym_idx_k, n_sym_spatial)`` — the tables
               the reader unfolds with, written INTO the file beside the
               arrays.  A table that lives elsewhere is a table that
               silently decays when anything upstream is regenerated.
        source_wfn: loaded mean-field WFN whose DFT-band basis defines
               ``U_mnk``.  Required: the writer computes the artifact's
               identity through :func:`common.parallel_transport.wfn_fingerprint`.
        print_fn: where the storage decision is announced, or ``None``.
        qp_solver, qp_energy_definition, sigma_eval_provenance: optional,
               all-or-none run provenance for the stored E/U pair.  Legacy
               callers may omit all three; absence means unverifiable.
        enk_full_nk_ry: optional complete final full-BZ energy ladder in Ry.
               Its active slice must exactly equal ``2 * E_qp_nk``.  SC
               supplies it so a reconstructed WFN uses the same inactive
               tail as the direct writer; legacy and one-shot callers may
               omit it.
        occupations_kn, occupation_state: optional, all-or-none final SC
               occupations on the full BZ and the accepted state that owns
               their fixed-N provenance.  This reuses the caller's completed
               solve; the artifact writer never derives occupations.
        sc_seed_policy: optional accepted SC partition and frozen active
               scissor law. The partition is required when this mapping is
               present; ``active_scissor=None`` explicitly records that the
               source run had no frozen fitted law.

    For postprocessing WFN.h5 → WFN_qp.h5:
        1. Load WFN.h5 coefficients for bands [band_start:band_stop]
        2. For each k-point k:
           c_qp[n, G] = Σ_m U[k, m, n] * c_dft[m, G]  (matrix form: c_qp = U^T @ c_dft)
        3. Replace eigenvalues with E_qp_nk (convert to Rydberg if needed)
        4. Write rotated coefficients back to WFN_qp.h5

    WHAT MOVES AND WHAT DOES NOT.  :data:`QP_ROT_K_DATASETS` and the
    optional full energy ladder and occupation table are reduced.
    :data:`QP_ROT_FULL_BZ_DATASETS`
    — ``kpoints_crys`` and
    ``kirr_to_kfull`` — stay on the full BZ and keep their exact old
    values and meaning, because the unfold is a GATHER and k is the one
    quantity in this file the symmetry operation changes.  So a consumer
    reads the physics arrays through :func:`read_qp_rotations_full_bz`
    and then indexes them by full-BZ k exactly as it always did.
    """
    provenance = _qp_provenance_attrs(
        qp_solver=qp_solver,
        qp_energy_definition=qp_energy_definition,
        sigma_eval_provenance=sigma_eval_provenance)
    if (occupations_kn is None) != (occupation_state is None):
        raise ValueError(
            "write_qp_rotations_h5: occupations_kn and occupation_state "
            "must be supplied together.")
    occupation_provenance = _qp_occupation_attrs(occupation_state)
    sc_seed_policy = normalize_qp_sc_seed_policy(
        sc_seed_policy, nk=int(np.shape(U_mnk)[0]),
        nb=int(band_stop) - int(band_start))
    if k_storage not in QP_ROTATIONS_K_STORAGE:
        raise ValueError(
            f"write_qp_rotations_h5: k_storage={k_storage!r} is none of "
            f"{QP_ROTATIONS_K_STORAGE}.")

    say = print_fn if print_fn is not None else (lambda *_a, **_k: None)
    if source_wfn is None:
        raise ValueError(
            "write_qp_rotations_h5 requires source_wfn: U_mnk is labelled "
            "in that WFN's DFT-band basis and an unstamped future artifact "
            "cannot be authenticated by a consumer.")
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME,
        wfn_fingerprint,
    )
    source_wfn_scheme = WFN_FINGERPRINT_SCHEME
    source_wfn_fingerprint = _require_wfn_fingerprint(
        wfn_fingerprint(source_wfn),
        where="write_qp_rotations_h5 canonical WFN fingerprint")
    nk_u = int(np.shape(U_mnk)[0])
    payload = {
        "E_qp_nk_hartree": np.asarray(E_qp_nk),
        "E_qp_nk_rydberg": np.asarray(E_qp_nk) * 2.0,
    }
    if enk_full_nk_ry is not None:
        full_energies = np.asarray(enk_full_nk_ry, dtype=np.float64)
        if (full_energies.ndim != 2
                or full_energies.shape[0] != nk_u
                or full_energies.shape[1] < int(band_stop)):
            raise ValueError(
                "write_qp_rotations_h5: enk_full_nk_ry must have shape "
                f"(nk={nk_u}, nb>={band_stop}), got "
                f"{full_energies.shape}.")
        if not np.all(np.isfinite(full_energies)):
            raise ValueError(
                "write_qp_rotations_h5: enk_full_nk_ry must be finite.")
        if not np.array_equal(
                full_energies[:, int(band_start):int(band_stop)],
                payload["E_qp_nk_rydberg"]):
            raise ValueError(
                "write_qp_rotations_h5: enk_full_nk_ry active slice is not "
                "the exact E_qp_nk_rydberg stored beside it.")
        payload[QP_ROT_FULL_ENERGIES_DATASET] = full_energies
    if occupations_kn is not None:
        occupations = np.asarray(occupations_kn, dtype=np.float64)
        if occupations.ndim != 2 or occupations.shape[0] != nk_u:
            raise ValueError(
                "write_qp_rotations_h5: occupations_kn must have shape "
                f"(nk={nk_u}, nb), got {occupations.shape}.")
        if occupations.shape[1] < int(band_stop):
            raise ValueError(
                "write_qp_rotations_h5: occupations_kn does not cover the "
                f"stored band range [0, {band_stop}); got {occupations.shape}.")
        if not np.all(np.isfinite(occupations)):
            raise ValueError(
                "write_qp_rotations_h5: occupations_kn must be finite.")
        state_table = np.asarray(occupation_state.f_kn, dtype=np.float64)
        if not np.array_equal(occupations, state_table):
            raise ValueError(
                "write_qp_rotations_h5: occupations_kn is not the exact "
                "table bound by occupation_state.")
        payload[QP_ROT_OCCUPATIONS_DATASET] = occupations

    if mesh is not None and _is_sharded_device_array(U_mnk):
        return _write_qp_rotations_h5_collective(
            filepath, U_mnk, mesh=mesh, payload_host=payload,
            band_start=band_start, band_stop=band_stop,
            kpoints_crys=kpoints_crys, nkx=nkx, nky=nky, nkz=nkz,
            kpoints_reduced=kpoints_reduced, kirr_to_kfull=kirr_to_kfull,
            k_storage=k_storage, star_tables=star_tables,
            provenance=provenance, occupation_provenance=occupation_provenance,
            source_wfn_scheme=source_wfn_scheme,
            source_wfn_fingerprint=source_wfn_fingerprint,
            sc_seed_policy=sc_seed_policy, say=say,
        )
    payload["U_mnk"] = np.asarray(U_mnk)
    stored = K_STORAGE_FULL
    kirr_full_bz = (None if kirr_to_kfull is None
                    else np.asarray(kirr_to_kfull, dtype=np.int32))

    if k_storage != "full":
        # EVERY WAY THE REQUEST CANNOT BE HONOURED, NAMED SEPARATELY.  A
        # single "cannot reduce" would make the two very different causes
        # — no tables, and tables that do not reconstruct — look alike, and
        # only one of them is a reason to regenerate anything.
        missing = [n for n, v in (("kirr_to_kfull", kirr_to_kfull),
                                  ("star_tables", star_tables)) if v is None]
        if missing:
            raise ValueError(
                f"write_qp_rotations_h5: k_storage={k_storage!r} needs "
                f"{missing} and got None.  The wedge form is only writable "
                f"by a caller that also hands over the tables the reader "
                f"unfolds with; there is no re-derivation here, because a "
                f"table that reconstructs the tensor must be the table that "
                f"deconstructed it.")
        nk_full = int(payload["U_mnk"].shape[0])
        irr = np.asarray(star_tables[0], dtype=np.int32)
        if irr.size != nk_full:
            raise ValueError(
                f"write_qp_rotations_h5: irr_idx_k describes {irr.size} "
                f"full-BZ k but the arrays carry {nk_full} rows — the "
                f"tables and the arrays are not the same calculation.")
        # THE READER'S OWN CONSISTENCY CONDITION, CHECKED AT THE WRITER.
        # ``restart_bundle.read_star_map`` refuses a file whose stored k
        # extent is not the number of DISTINCT stars in ``irr_idx_k``, and
        # that can fail here without the round trip noticing: the round trip
        # only reads rows the tables POINT AT, so a file-wedge row that is
        # never an orbit parent — the register's ``cohsex_debug`` case, where
        # row 1 is the time-reverse of row 2, or ``gnppm_debug``'s sparse
        # labels [0,2,2,6,8,7,6,7,8] (5 stars over a 9-row WFN wedge) — is
        # reconstructed fine and still leaves a table the reader will not
        # accept.  ``max + 1`` passed the gnppm_debug table (9 == 9) and the
        # SC seed write then refused inside its own transaction.
        n_star = int(np.unique(irr).size)
        nk_red = int(np.asarray(kirr_full_bz).size)
        reasons = []
        if n_star != nk_red:
            reasons.append(
                f"the file wedge has {nk_red} rows but irr_idx_k names only "
                f"{n_star} distinct parents, so {nk_red - n_star} stored k "
                f"are never an orbit parent and file_io.restart_bundle.read_star_map "
                f"would refuse the file — it cannot tell that from a "
                f"truncated slab")
        reduced, worst = _wedge_reduction(payload, kirr_full_bz, star_tables)
        bad = {n: d for n, d in worst.items() if d != 0.0}
        if bad:
            reasons.append(
                "the full-BZ rows are not the unfold of the wedge rows ("
                + ", ".join(f"{n} max|Δ| = {d:.6e}"
                            for n, d in sorted(bad.items())) + ")")
        if reasons:
            detail = "; ".join(reasons)
            if k_storage == "ibz":
                raise ValueError(
                    f"write_qp_rotations_h5: k_storage='ibz' was asked for "
                    f"and the wedge form is not writable — {detail}.  Storing "
                    f"it would discard rows no reader can rebuild.  U_mnk is "
                    f"a stack of EIGENVECTORS — defined up to a phase, and up "
                    f"to a unitary mixing inside a degenerate multiplet — so "
                    f"a round-trip failure is the expected answer for a run "
                    f"whose off-wedge rows came from their own eigh rather "
                    f"than from a broadcast.  Use k_storage='auto' to fall "
                    f"back to full-BZ storage.")
            say(f"  qp_wfn_rotations: k_storage='auto' -> FULL BZ; {detail}.")
        else:
            stored = K_STORAGE_IBZ
            payload = reduced
            say(f"  qp_wfn_rotations: k axis REDUCED to the file wedge, "
                f"{nk_full} -> {len(kirr_full_bz)} rows; the round trip "
                f"reproduces every dataset exactly (max|Δ| = 0).")

    from common.collectives import _reserve_staging_path, _unlink_if_present
    from .commit_state import prestripe_new_file
    expected_bytes = sum(int(np.asarray(v).nbytes) for v in payload.values())
    destination = os.fspath(filepath)
    staging = _reserve_staging_path(destination)
    try:
        prestripe_new_file(staging, expected_bytes=expected_bytes)
        with h5py.File(staging, 'w') as f:
            # Main data
            f.create_dataset('U_mnk', data=payload["U_mnk"], dtype=np.complex128)
            f.create_dataset('E_qp_nk_hartree', data=payload["E_qp_nk_hartree"], dtype=np.float64)
            f.create_dataset('E_qp_nk_rydberg', data=payload["E_qp_nk_rydberg"], dtype=np.float64)  # Also save in Ry
            if QP_ROT_FULL_ENERGIES_DATASET in payload:
                f.create_dataset(
                    QP_ROT_FULL_ENERGIES_DATASET,
                    data=payload[QP_ROT_FULL_ENERGIES_DATASET], dtype=np.float64)
            if QP_ROT_OCCUPATIONS_DATASET in payload:
                f.create_dataset(
                    QP_ROT_OCCUPATIONS_DATASET,
                    data=payload[QP_ROT_OCCUPATIONS_DATASET], dtype=np.float64)
            if sc_seed_policy is not None:
                group = f.create_group(QP_ROT_SC_POLICY_GROUP)
                group.attrs["schema"] = QP_ROT_SC_POLICY_SCHEMA
                group.create_dataset(
                    QP_ROT_SC_PROTECTED_DATASET,
                    data=sc_seed_policy["protected_mask"], dtype=np.bool_)
                group.create_dataset(
                    QP_ROT_SC_IN_RANGE_DATASET,
                    data=sc_seed_policy["in_range_mask"], dtype=np.bool_)
                fit = sc_seed_policy["active_scissor"]
                group.attrs["has_active_scissor"] = bool(fit is not None)
                if fit is not None:
                    for name in QP_ROT_SCISSOR_FIELDS:
                        group.attrs[name] = fit[name]

            # Metadata
            f.create_dataset('band_range', data=np.array([band_start, band_stop], dtype=np.int32))
            f.create_dataset('kpoints_crys', data=kpoints_crys, dtype=np.float64)
            f.create_dataset('kgrid', data=np.array([nkx, nky, nkz], dtype=np.int32))

            # Optional: reduced k-points and mapping for easy WFN.h5 lookup
            if kpoints_reduced is not None:
                f.create_dataset('kpoints_reduced', data=kpoints_reduced, dtype=np.float64)
            if kirr_to_kfull is not None:
                f.create_dataset('kirr_to_kfull', data=kirr_to_kfull, dtype=np.int32)

            # ---- the k-basis declaration -------------------------------------
            # Only on the wedge arm.  A full-BZ file is left EXACTLY as it was,
            # attrs included, so "absent means full" keeps its meaning and this
            # change cannot be detected downstream of a `full` run at all.
            if stored == K_STORAGE_IBZ:
                irr_idx_k, sym_idx_k, n_sym_spatial = star_tables
                f.create_dataset(IRR_IDX_DATASET,
                                 data=np.asarray(irr_idx_k, dtype=np.int32))
                f.create_dataset(SYM_IDX_DATASET,
                                 data=np.asarray(sym_idx_k, dtype=np.int32))
                moved = tuple(QP_ROT_K_DATASETS)
                if QP_ROT_FULL_ENERGIES_DATASET in payload:
                    moved += (QP_ROT_FULL_ENERGIES_DATASET,)
                if QP_ROT_OCCUPATIONS_DATASET in payload:
                    moved += (QP_ROT_OCCUPATIONS_DATASET,)
                for name in moved:
                    d = f[name]
                    d.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
                    d.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
                    d.attrs[N_SYM_SPATIAL_ATTR] = int(n_sym_spatial)
                    d.attrs['nk_full'] = int(np.asarray(irr_idx_k).size)

            # Attributes for documentation
            f.attrs['description'] = (
                'QP rotation data for transforming DFT wavefunctions to QP basis. '
                'U_mnk[k,m,n] = <m_DFT|n_QP>. '
                'To rotate: c_qp[n,G] = sum_m U[k,m,n] * c_dft[m,G] (i.e. c_qp = U^T @ c_dft)'
            )
            f.attrs['energy_units'] = 'E_qp_nk_hartree in Hartree, E_qp_nk_rydberg in Rydberg'
            f.attrs['band_convention'] = '0-based indexing; bands [band_start, band_stop) were computed'
            for name, value in provenance.items():
                f.attrs[name] = value
            for name, value in occupation_provenance.items():
                f.attrs[name] = value
            f.attrs[QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR] = source_wfn_scheme
            f.attrs[QP_ROT_WFN_FINGERPRINT_ATTR] = source_wfn_fingerprint
            if kirr_to_kfull is not None:
                f.attrs['mapping_description'] = (
                    'kirr_to_kfull[ik_red] gives the index into kpoints_crys/U_mnk/E_qp_nk '
                    'for the reduced k-point ik_red from WFN.h5'
                )
        os.replace(staging, destination)
        staging = None
    finally:
        if staging is not None:
            _unlink_if_present(staging)
    return stored


# ---------------------------------------------------------------------------
# Reading it back on the full BZ
# ---------------------------------------------------------------------------

def qp_rotations_k_storage(h5_path: str, dataset: str = "U_mnk") -> str:
    """``"ibz"`` or ``"full"`` — what ``dataset`` of this file is stored on.

    Absent attr means :data:`~file_io.kin_ion.K_STORAGE_FULL`, which is what
    makes every file written before this format keep its exact meaning.
    """
    with open_h5_settled(h5_path, "r") as f:
        if dataset not in f:
            raise KeyError(f"Dataset {dataset!r} missing from {h5_path}")
        stored = str(f[dataset].attrs.get(K_STORAGE_ATTR, K_STORAGE_FULL))
    if stored not in K_STORAGE_VALUES:
        raise ValueError(
            f"{os.path.basename(h5_path)}: {dataset}.{K_STORAGE_ATTR} is "
            f"{stored!r}, neither {K_STORAGE_IBZ!r} nor {K_STORAGE_FULL!r}.")
    return stored






def authenticate_qp_rotations_source_wfn(
        artifact: dict, source_wfn, *, artifact_path: str,
        wfn_fingerprint_binding=None) -> str:
    """Require that one QP rotation artifact names its exact DFT basis.

    Every consumer that applies ``U_mnk`` calls this owner after
    :func:`read_qp_rotations_artifact`.  The comparison deliberately uses
    the already-loaded WFN and the sole repository fingerprint service; a
    filename, k-grid, or array shape is not a DFT-band-basis identity.
    Callers that already scanned the WFN may pass its opaque fingerprint
    binding; the default retains the independent canonical scan.
    """
    name = os.path.basename(os.fspath(artifact_path))
    scheme = artifact.get("source_wfn_fingerprint_scheme")
    fingerprint = artifact.get("source_wfn_fingerprint")
    if scheme is None or fingerprint is None:
        raise ValueError(
            f"{name} has no authenticated source-WFN fingerprint.  "
            "Regenerate the QP rotation artifact through the canonical "
            "writer with the mean-field WFN that defines U_mnk; matching "
            "filenames, k grids, and band counts do not prove the DFT-band "
            "basis identity.")
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME,
        fingerprint_from_binding,
        wfn_fingerprint,
    )
    if scheme != WFN_FINGERPRINT_SCHEME:
        raise ValueError(
            f"{name} source-WFN fingerprint scheme {scheme!r} does not "
            "match the installed canonical scheme "
            f"{WFN_FINGERPRINT_SCHEME!r}.")
    expected = _require_wfn_fingerprint(
        (wfn_fingerprint(source_wfn)
         if wfn_fingerprint_binding is None
         else fingerprint_from_binding(
             wfn_fingerprint_binding, source_wfn)),
        where="installed canonical WFN fingerprint")
    if fingerprint != expected:
        raise ValueError(
            f"{name} was produced from a different mean-field WFN "
            f"(source fingerprint {fingerprint}, selected WFN fingerprint "
            f"{expected}).  U_mnk is expressed in the source WFN's DFT-band "
            "basis and may not be applied by shape.")
    return expected


# ---------------------------------------------------------------------------
# Full WFN.h5 with rotated ψ + replaced energies
# ---------------------------------------------------------------------------

def write_qp_wfn_h5(
    output_path: str,
    wfn,                                    # WfnLoader (also the header's `crystal`)
    U_kmn: np.ndarray,                      # (nk, nb_active, nb_active)  ⟨DFT_m | QP_n⟩
    enk_active_qp_ry: np.ndarray,           # (nk, nb_active)             E_QP for active block, Ry
    band_start: int,
    band_stop: int,
    *,
    mesh,
    enk_full_base_ry: np.ndarray | None = None,
    occupations_kn: np.ndarray | None = None,
    occupation_state=None,
    qp_solver=None,
    qp_energy_definition=None,
    sigma_eval_provenance=None,
) -> None:
    """COLLECTIVE over ``mesh``: a BGW ``WFN.h5`` with QP-rotated ψ and QP energies.

    For each file-wedge k, on the active bands ``[band_start, band_stop)``::

        c_qp[n, s, G] = Σ_m U[k, m, n] · c_dft[m, s, G]
        E[n]          = enk_active_qp_ry[k, n - band_start]

    Every other coefficient is copied; its energy is the DFT one, or
    ``enk_full_base_ry`` when the caller owns an energy-only extrapolation
    (the SC sum-band tail scissor).  The k-set, ``mtrx``/``tnp`` and G-lists
    are the source file's, so symmetry consumers unfold it exactly as they
    unfold the source.

    THE WRITE.  The rotation is local in G, so the slab is G-sharded over
    every mesh axis: each rank reads its own ``(nbands, nspinor, w, 2)``
    hyperslab of the source ``wfns/coeffs`` through ``file_io.slab_io``,
    rotates it, and writes the same hyperslab of the output.  No ψ row is
    gathered anywhere; a window holds as many whole k rows as the fixed tile
    admits (one collective read and write per window), per-rank device bytes
    ``≈ 5·nbands·nspinor·w·16`` (:func:`_coefficient_window`).  The ``mf_header`` tables
    (:func:`file_io.wfn_writer.wfn_header_tables`), ``wfns/gvecs`` and the
    root stamps are SlabIO deferred metadata, landed by rank 0 at the first
    handle's close; that close also creates the ``wfns`` group, which the
    native collective create cannot (it makes no intermediate groups), so
    the coefficients follow on a second, ``mode="a"`` handle.  At P == 1 on
    an emulated CPU mesh SlabIO serves the same calls serially.

    Occupations: an SC caller supplies ``occupations_kn`` together with the
    exact ``occupation_state`` that produced it; the table is written on the
    file wedge and the state's hash, μ, smearing and electron target are
    stamped at the root.  Neither → the index-step table; one alone refuses.
    """
    provenance = _qp_provenance_attrs(
        qp_solver=qp_solver,
        qp_energy_definition=qp_energy_definition,
        sigma_eval_provenance=sigma_eval_provenance)
    if (occupations_kn is None) != (occupation_state is None):
        raise ValueError(
            "write_qp_wfn_h5: occupations_kn and occupation_state must be "
            "supplied together.")
    occupation_provenance = _qp_occupation_attrs(occupation_state)

    nk, nbands = int(wfn.nkpts), int(wfn.nbands)
    nb_active = int(band_stop - band_start)
    if U_kmn.shape != (nk, nb_active, nb_active):
        raise ValueError(
            f"write_qp_wfn_h5: U shape {U_kmn.shape} inconsistent with "
            f"(nk={nk}, nb_active={nb_active}).")
    if enk_active_qp_ry.shape != (nk, nb_active):
        raise ValueError(
            f"write_qp_wfn_h5: enk_active_qp_ry shape "
            f"{enk_active_qp_ry.shape} inconsistent with "
            f"(nk={nk}, nb_active={nb_active}).")
    occupations = None
    if occupations_kn is not None:
        occupations = np.asarray(occupations_kn, dtype=np.float64)
        if occupations.shape != (nk, nbands):
            raise ValueError(
                "write_qp_wfn_h5: occupations_kn shape "
                f"{occupations.shape} inconsistent with {(nk, nbands)}.")
        if not np.all(np.isfinite(occupations)):
            raise ValueError(
                "write_qp_wfn_h5: occupations_kn must be finite.")
        weights = np.asarray(wfn.kweights, dtype=np.float64)
        weights = weights / float(np.sum(weights))
        capacity = float(wfn.occupation_state_capacity)
        realized = capacity * float(np.einsum(
            "k,kn->", weights, occupations, optimize=True))
        target = float(occupation_state.n_electrons)
        if not np.isclose(realized, target, rtol=0.0, atol=1.0e-10):
            raise ValueError(
                "write_qp_wfn_h5: file-wedge occupations violate fixed N: "
                f"realised {realized:.12f}, target {target:.12f}.")

    if enk_full_base_ry is None:
        enk_full_ry = np.array(wfn.energies[0], dtype=np.float64).copy()
    else:
        base = np.asarray(enk_full_base_ry, dtype=np.float64)
        if base.shape != (nk, nbands):
            raise ValueError(
                "write_qp_wfn_h5: enk_full_base_ry shape "
                f"{base.shape} inconsistent with {(nk, nbands)}.")
        enk_full_ry = base.copy()
    enk_full_ry[:, band_start:band_stop] = np.asarray(
        enk_active_qp_ry, dtype=np.float64)

    from common import timing
    from .slab_io import SlabIO

    # U is in the gauge of the canonical unfolded ψ; on a TR-orphan row that
    # is not the stored ψ, so carry U into the stored gauge first.
    gauge = _orphan_row_gauge(wfn, mesh=mesh, band_start=int(band_start),
                              band_stop=int(band_stop))
    if gauge:
        if _is_sharded_device_array(U_kmn):
            import jax.numpy as jnp
            from jax.sharding import NamedSharding, PartitionSpec as P
            from common.collectives import device_put_process_local
            for row, D in gauge.items():
                D_j = device_put_process_local(
                    np.asarray(D, dtype=np.complex128),
                    NamedSharding(mesh, P("x", "y")))
                U_kmn = U_kmn.at[int(row)].set(D_j @ U_kmn[int(row)])
        else:
            U_kmn = np.array(U_kmn, dtype=np.complex128, copy=True)
            for row, D in gauge.items():
                U_kmn[row] = D @ U_kmn[row]

    # THE FILE SAYS WHAT IT IS.  ψ and E in here are a MATCHED PAIR: the
    # rotated orbitals carry the QP eigenvalues that produced the rotation,
    # and applying a second, DFT-band-labelled QP ladder on top of them
    # (``exciton_bands``' ``eqp_corrections``) silently discards the canonical ones and
    # relabels the rotated orbitals with someone else's ordering.  Nothing on
    # disk could tell a consumer that this WFN.h5 is not mean-field, so the
    # only discriminator available was the filename.  Stamped here, in the one
    # writer, using the same "an absent attr means the old thing" reading the
    # k_storage stamps above use.
    stamps = {
        QP_WFN_ATTR: QP_WFN_SCHEME,
        "qp_wfn_band_start": int(band_start),
        "qp_wfn_band_stop": int(band_stop),
        "qp_wfn_source": str(getattr(wfn, "path", "") or ""),
        **provenance,
        **occupation_provenance,
    }

    with timing.section("qp_wfn.write"):
        ngk = _write_source_header(
            output_path, wfn, nbands=nbands, energies_ry=enk_full_ry,
            occupations=occupations, stamps=stamps, mesh=mesh)
        with SlabIO(wfn.path, mode="r", mesh=mesh) as src, \
                SlabIO(output_path, mode="a", mesh=mesh) as dst:
            _write_rotated_coefficients(
                src, dst, mesh=mesh, U_kmn=U_kmn,
                band_start=int(band_start), band_stop=int(band_stop),
                nbands=nbands, nspinor=int(wfn.nspinor), ngk=ngk,
                kpt_starts=np.asarray(wfn.kpt_starts, dtype=np.int64))


def _write_source_header(output_path, wfn, *, nbands, energies_ry,
                         occupations, stamps, mesh) -> np.ndarray:
    """COLLECTIVE: a new ``WFN.h5`` holding ``wfn``'s header, k-set and G-lists.

    ``mf_header`` comes from :func:`file_io.wfn_writer.wfn_header_tables` on
    the source loader with ``nbands`` bands and ``energies_ry`` (nk, nbands);
    ``wfns/gvecs`` is the source's, so symmetry consumers unfold the output
    exactly as they unfold the source.  All of it, and the root ``stamps``,
    is SlabIO deferred metadata landed by rank 0 at this handle's close,
    which also creates the ``wfns`` group the coefficients then need.
    Returns the per-k ``ngk``.
    """
    from .slab_io import SlabIO
    from .wfn_writer import wfn_header_tables

    nk = int(wfn.nkpts)
    ngk = np.asarray(wfn.ngk_valid(k="ibz"), dtype=np.int32)
    gvecs_ibz = wfn.gvecs(k="ibz")                           # (nk, ngkmax, 3)
    gvecs = np.concatenate(
        [gvecs_ibz[ik, :int(ngk[ik])] for ik in range(nk)],
        axis=0).astype(np.int32)
    tables = wfn_header_tables(
        wfn,
        kpoints=np.asarray(wfn.kpoints, dtype=np.float64),
        weights=np.asarray(wfn.kweights, dtype=np.float64),
        kgrid=tuple(int(x) for x in wfn.kgrid),
        nbands=int(nbands), ngk=ngk, occupations=occupations, nosym=False,
        shift=tuple(float(x) for x in wfn.shift))
    tables["mf_header/kpoints/el"][0] = energies_ry
    nspinor = int(getattr(wfn, "nspinor", 1))
    expected_bytes = int(nbands) * nspinor * int(np.sum(ngk)) * 16
    with SlabIO(output_path, mode="w", mesh=mesh, expected_bytes=expected_bytes) as io:
        for name, value in tables.items():
            io.write_attr(name, value)
        io.write_attr("wfns/gvecs", gvecs)
        io.stamp_dataset_attrs("/", stamps)
    return ngk


#: Root attribute naming a WFN whose band set is the complete G-sphere basis.
COMPLETE_WFN_ATTR = "lorrax_complete_basis_wfn"


def write_complete_wfn_h5(output_path: str, wfn, energies_ry: np.ndarray,
                          local_coefficients: dict, *, mesh,
                          stamps: dict) -> None:
    """COLLECTIVE over ``mesh``: a ``WFN.h5`` on ``wfn``'s header with new bands.

    The writer for a band set computed away from the source (the dense-H
    route, :mod:`psp.run_dense_h`): same k-set, symmetry and G-lists as
    ``wfn``, ``energies_ry`` ``(nk, nbands)`` replicated on every rank, and
    each k's coefficients ``(nbands, nspinor, ngk[k])`` complex128 in the
    source's G order held by ONE rank, in ``local_coefficients[k]`` there.
    Per k, one all-reduce puts the owner's block on every rank (``nbands ·
    nspinor · ngk · 16`` B), each rank slices its G window and every window
    is written collectively through ``file_io.slab_io`` as
    :func:`write_qp_wfn_h5` writes its rotated slabs.  Occupations are the
    source's, zero past its last band.  ``stamps`` land at the root beside
    :data:`COMPLETE_WFN_ATTR` = the band count.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import timing
    from common.collectives import device_put_process_local, psum_replicate
    from .slab_io import SlabIO

    nk = int(wfn.nkpts)
    nspinor = int(wfn.nspinor)
    energies_ry = np.asarray(energies_ry, dtype=np.float64)
    if energies_ry.ndim != 2 or energies_ry.shape[0] != nk:
        raise ValueError(
            f"write_complete_wfn_h5: energies shape {energies_ry.shape} is "
            f"not (nk={nk}, nbands).")
    nbands = int(energies_ry.shape[1])
    # The source's occupation table, zero past its last band: the occupied
    # density operator (and so the WFN TRS verdict, measured from it) is the
    # source's, metals included.
    source_occ = np.asarray(wfn.occs, dtype=np.float64)
    keep = min(nbands, int(source_occ.shape[-1]))
    if np.any(source_occ[..., keep:] != 0.0):
        raise ValueError(
            f"write_complete_wfn_h5: {nbands} bands would drop occupied "
            f"source bands (occupation beyond band {keep}).")
    occupations = np.zeros(source_occ.shape[:-1] + (nbands,), np.float64)
    occupations[..., :keep] = source_occ[..., :keep]
    stamps = {**stamps, COMPLETE_WFN_ATTR: nbands}
    with timing.section("complete_wfn.write"):
        ngk = _write_source_header(
            output_path, wfn, nbands=nbands, energies_ry=energies_ry,
            occupations=occupations, stamps=stamps, mesh=mesh)
        kpt_starts = np.asarray(wfn.kpt_starts, dtype=np.int64)
        # One k row per window: the coefficients arrive per k from the host.
        _, width = _coefficient_window(mesh, nbands=nbands, nspinor=nspinor,
                                       ngkmax=int(np.max(ngk)), nb_active=0,
                                       nk=1)
        sharding = NamedSharding(
            mesh, P(None, None, tuple(mesh.axis_names), None))
        with SlabIO(output_path, mode="a", mesh=mesh) as dst:
            dst.create_dataset("wfns/coeffs",
                               shape=(nbands, nspinor, int(np.sum(ngk)), 2),
                               dtype=np.float64)
            for ik in range(nk):
                n_g = int(ngk[ik])
                block = local_coefficients.get(ik)
                if block is None:
                    block = np.zeros((nbands, nspinor, n_g), np.complex128)
                elif block.shape != (nbands, nspinor, n_g):
                    raise ValueError(
                        f"write_complete_wfn_h5: k={ik} coefficients "
                        f"{block.shape} are not {(nbands, nspinor, n_g)}.")
                block = psum_replicate(np.asarray(block, np.complex128), mesh)
                for g0 in range(0, n_g, width):
                    w = min(width, n_g - g0)
                    host = np.zeros((nbands, nspinor, width, 2), np.float64)
                    host[:, :, :w, 0] = block[:, :, g0:g0 + w].real
                    host[:, :, :w, 1] = block[:, :, g0:g0 + w].imag
                    dst.write_slab(
                        "wfns/coeffs", device_put_process_local(host, sharding),
                        offset=(0, 0, int(kpt_starts[ik]) + g0, 0),
                        valid_shape=(nbands, nspinor, w, 2))


def _write_rotated_coefficients(src, dst, *, mesh, U_kmn, band_start,
                                band_stop, nbands, nspinor, ngk, kpt_starts):
    """Stream ``wfns/coeffs`` from ``src`` to ``dst``, rotating the active block.

    One G window at a time: the slab ``(nbands, nspinor, W, 2)`` float64 at
    file offset ``kpt_starts[k0] + g0`` is G-sharded over every mesh axis, so
    rank r reads and writes columns ``[r·w, (r+1)·w)`` of it (``W = P·w``).
    When ``U_kmn`` arrives 2-D sharded ``P(None, 'x', 'y')`` on a square
    multi-device mesh whose axes divide ``nb_active``, each k row is rotated
    via 2-D SUMMA :func:`distrib_la.panel_matmul` without ever replicating
    ``(nb_active, nb_active)`` on any GPU.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local

    nk = int(ngk.shape[0])
    dst.create_dataset("wfns/coeffs",
                       shape=(nbands, nspinor, int(np.sum(ngk)), 2),
                       dtype=np.float64)
    nb_active = int(band_stop) - int(band_start)
    px = int(mesh.shape["x"]) if "x" in getattr(mesh, "axis_names", ()) else 1
    py = int(mesh.shape["y"]) if "y" in getattr(mesh, "axis_names", ()) else 1
    if (_is_sharded_device_array(U_kmn)
            and px == py and px > 1
            and nb_active % px == 0):
        _write_rotated_coefficients_sharded_u(
            src, dst, mesh=mesh, U_kmn=U_kmn,
            band_start=band_start, band_stop=band_stop,
            nbands=nbands, nspinor=nspinor, ngk=ngk, kpt_starts=kpt_starts)
        return

    k_tile, width = _coefficient_window(
        mesh, nbands=nbands, nspinor=nspinor, ngkmax=int(np.max(ngk)),
        nb_active=nb_active, nk=nk)
    spec = P(None, None, tuple(mesh.axis_names), None)
    rotate = _qp_rotation_kernel(mesh, band_start, band_stop, k_tile)
    replicated = NamedSharding(mesh, P())
    columns = NamedSharding(mesh, P(tuple(mesh.axis_names)))
    for k0 in range(0, nk, k_tile):
        k1 = min(nk, k0 + k_tile)
        U = np.zeros((k_tile, nb_active, nb_active), dtype=np.complex128)
        U[:k1 - k0] = np.asarray(U_kmn[k0:k1], dtype=np.complex128)
        U = device_put_process_local(U, replicated)
        bounds = np.asarray(kpt_starts[k0:k1], dtype=np.int64) - int(kpt_starts[k0])
        n_g = int(kpt_starts[k1 - 1]) + int(ngk[k1 - 1]) - int(kpt_starts[k0])
        for g0 in range(0, n_g, width):
            w = min(width, n_g - g0)
            row = np.full((width,), -1, dtype=np.int32)
            row[:w] = np.searchsorted(bounds, g0 + np.arange(w), side="right") - 1
            offset = (0, 0, int(kpt_starts[k0]) + g0, 0)
            valid = (nbands, nspinor, w, 2)
            slab = src.read_slab(
                "wfns/coeffs", shape=(nbands, nspinor, width, 2),
                offset=offset, valid_shape=valid, partition_spec=spec,
                dtype=np.float64)
            dst.write_slab("wfns/coeffs",
                           rotate(U, device_put_process_local(row, columns), slab),
                           offset=offset, valid_shape=valid)


@functools.lru_cache(maxsize=None)
def _qp_rotation_sharded_u_kernel(mesh, band_start: int, band_stop: int,
                                  nspinor: int, width: int):
    """Rotate one k-point G-slab ``(nbands, ns, W, 2)`` against 2-D sharded ``U_k`` ``(1, nb_a, nb_a)``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import panel_matmul
    from runtime.tiles import TILE_BYTES

    axes = tuple(mesh.axis_names)
    slab_spec = P(None, None, axes, None)
    slab_sh = NamedSharding(mesh, slab_spec)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    nb_active = int(band_stop) - int(band_start)

    @functools.partial(jax.jit, out_shardings=slab_sh)
    def _rotate_one_k(U_1k, slab):
        U_1k = jax.lax.with_sharding_constraint(
            U_1k.astype(jnp.complex128), face_sh)
        active = jax.lax.complex(slab[band_start:band_stop, ..., 0],
                                 slab[band_start:band_stop, ..., 1])
        # (1, nb_active, nspinor * width) sharded P(None, 'x', 'y')
        c_2d = jax.lax.with_sharding_constraint(
            active.reshape((1, nb_active, nspinor * width)), face_sh)
        # c_rot[n, s*g] = sum_m U[m, n] * c[m, s*g] = (U^T @ c)[n, s*g]
        rot_2d = panel_matmul(U_1k, c_2d, mesh=mesh, panel_bytes=TILE_BYTES,
                              transa="T")
        rot_3d = jax.lax.with_sharding_constraint(
            rot_2d.reshape((nb_active, nspinor, width)),
            NamedSharding(mesh, P(None, None, axes)))
        return slab.at[band_start:band_stop].set(
            jnp.stack([rot_3d.real, rot_3d.imag], axis=-1))

    return _rotate_one_k


def _write_rotated_coefficients_sharded_u(
    src, dst, *, mesh, U_kmn, band_start, band_stop, nbands, nspinor, ngk, kpt_starts,
):
    """Per-k G-slab rotation using 2-D SUMMA ``panel_matmul`` (zero U replication)."""
    from jax.sharding import PartitionSpec as P

    nk = int(ngk.shape[0])
    nb_active = int(band_stop) - int(band_start)
    p = int(mesh.devices.size)
    _, width = _coefficient_window(
        mesh, nbands=nbands, nspinor=nspinor, ngkmax=int(np.max(ngk)),
        nb_active=0, nk=1)
    # Ensure width is divisible by p (so nspinor * width divides py as well as p).
    width = max(p, -(-width // p) * p)
    spec = P(None, None, tuple(mesh.axis_names), None)
    rotate_k = _qp_rotation_sharded_u_kernel(
        mesh, int(band_start), int(band_stop), int(nspinor), int(width))
    for ik in range(nk):
        n_g = int(ngk[ik])
        U_1k = U_kmn[ik:ik + 1]
        for g0 in range(0, n_g, width):
            w = min(width, n_g - g0)
            offset = (0, 0, int(kpt_starts[ik]) + g0, 0)
            valid = (nbands, nspinor, w, 2)
            slab = src.read_slab(
                "wfns/coeffs", shape=(nbands, nspinor, width, 2),
                offset=offset, valid_shape=valid, partition_spec=spec,
                dtype=np.float64)
            dst.write_slab("wfns/coeffs", rotate_k(U_1k, slab),
                           offset=offset, valid_shape=valid)


def _coefficient_window(mesh, *, nbands, nspinor, ngkmax, nb_active,
                        nk) -> tuple[int, int]:
    """``(k_tile, P·w)``: whole k rows per coefficient window and its G columns, from the fixed tile.

    A column costs ``max(5 nb, 3 nb + 5 nb_a)·nspinor·16 B`` per rank, ``nb``
    the file's bands and ``nb_a`` the active ones: the read slab, the output
    slab and the one queued write (``nb`` each) and, in
    :func:`_qp_rotation_kernel`, the active block as complex, the loop
    carry, one row's rotation, its selection and the real/imaginary stack
    (``nb_a`` each); ``5 nb`` is the bound of a window that rotates no band
    (:func:`write_complete_wfn_h5`).  A k row is ``⌈ngkmax/P⌉`` columns plus
    its replicated ``U`` (``nb_active²·16 B``).  When one row fits the fixed tile
    (``runtime.tiles``) the window holds the most whole rows that fit
    (``k_tile``) and is ``P·⌈k_tile·ngkmax/P⌉`` wide; otherwise
    ``k_tile = 1`` and ``w`` is the most columns that fit.  The columns are
    independent, so the window moves no number.
    """
    from runtime.tiles import tile_units

    p = int(mesh.devices.size)
    whole_k = -(-int(ngkmax) // p)
    per_column = (max(5 * int(nbands), 3 * int(nbands) + 5 * int(nb_active))
                  * int(nspinor) * 16)
    fit = tile_units(per_column, whole_k)
    if fit < whole_k:
        return 1, p * fit
    k_tile = tile_units(per_column * whole_k + 16 * int(nb_active) ** 2,
                        max(1, int(nk)))
    return k_tile, p * (-(-(k_tile * int(ngkmax)) // p))


@functools.lru_cache(maxsize=None)
def _qp_rotation_kernel(mesh, band_start: int, band_stop: int, k_tile: int):
    """``slab[b0:b3, g] ← Σ_m U[row[g], m, n] · slab[m, g]`` on G-local ``(nb, ns, w, 2)`` slabs.

    ``U (k_tile, nb_a, nb_a)`` replicated, ``row (W,)`` the column's k row in
    the window (``-1``: a pad column, left as read).  Each rank rotates only
    the rows its own columns hold.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from jax import shard_map

    axes = tuple(mesh.axis_names)
    spec = P(None, None, axes, None)

    def local(U, row, slab):
        active = jax.lax.complex(slab[band_start:band_stop, ..., 0],
                                 slab[band_start:band_stop, ..., 1])

        def one(j, rotated):
            hit = row == j
            return jax.lax.cond(
                jnp.any(hit),
                lambda r: jnp.where(hit[None, None, :],
                                    jnp.einsum("mn,msg->nsg", U[j], active), r),
                lambda r: r, rotated)

        rotated = jax.lax.fori_loop(0, k_tile, one, active)
        return slab.at[band_start:band_stop].set(
            jnp.stack([rotated.real, rotated.imag], axis=-1))

    return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(), P(axes), spec),
                             out_specs=spec))


#: Largest ``max|DᴴD − 1|`` accepted for an orphan row's gauge overlap.
ORPHAN_GAUGE_UNITARITY_TOL = 1.0e-6


def _orphan_row_gauge(wfn, *, mesh, band_start: int,
                      band_stop: int) -> dict[int, np.ndarray]:
    """``{row: D}`` for each TR-orphan file-wedge row; ``{}`` when there is none.

    A WFN may store two k of one orbit (k and −k).  ``SymMaps`` then builds
    the full-BZ row of stored ``c`` from another stored row ``p`` (its
    highest-parent tie break), so every canonical band quantity at ``c``,
    the QP ``U`` included, is in the gauge of ``ψ̃_c = g·ψ_p``, not of the
    stored ``ψ_c``.  On the rotated bands ``D[m, n] = ⟨ψ_c,m | ψ̃_c,n⟩``, and
    ``Σ_m (D·U)[m, n] ψ_c,m = Σ_m U[m, n] ψ̃_c,m``.  ``ψ̃_c`` is
    ``WfnLoader.unfold_parent_to_full_k``, matched to the stored G order.
    Refuses (GATE qp_wfn_orphan_gauge) when ``D`` is not unitary, i.e. the
    band window cuts a multiplet.
    """
    sym = wfn.symmetry()
    full_row = np.asarray(sym.kirr_fullids, dtype=np.int32)
    parent = np.asarray(sym.irr_idx_k, dtype=np.int32)[full_row]
    orphans = np.flatnonzero(parent != np.arange(full_row.size))
    if orphans.size == 0:
        return {}
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from wfn_loader import IBZRows

    wfn.adopt_mesh(mesh)
    band_spec = P(None, ("x", "y"), None, None)
    bands = (int(band_start), int(band_stop))
    nb = bands[1] - bands[0]
    out = {}
    for c in (int(v) for v in orphans):
        p, f = int(parent[c]), int(full_row[c])
        parent_psi = wfn.load(bands=bands, k=IBZRows((p,)), sharding=band_spec)
        child = wfn.unfold_parent_to_full_k(parent_psi, parent=p, full_k=f)
        del parent_psi
        stored = wfn.load(bands=bands, k=IBZRows((c,)), sharding=band_spec)
        perm = _stored_g_order(
            wfn.gvecs(k=IBZRows((c,)))[0], wfn.gvecs(k=[f])[0],
            int(wfn.ngk_valid(k=IBZRows((c,)))[0]), row=c)
        on = child.sharding.mesh
        perm = device_put_process_local(perm, NamedSharding(on, P()))
        D = _band_overlap_kernel(on)(stored, child, perm)
        D = np.asarray(D.addressable_data(0))[:nb, :nb]
        del stored, child
        err = float(np.max(np.abs(D.conj().T @ D - np.eye(nb))))
        if not err <= ORPHAN_GAUGE_UNITARITY_TOL:
            raise ValueError(
                "GATE qp_wfn_orphan_gauge: stored k row "
                f"{c} is built by symmetry from row {p}, and the overlap of "
                f"its stored bands [{bands[0]},{bands[1]}) with the unfolded "
                f"ones is not unitary (max|DᴴD − 1| = {err:.2e} > "
                f"{ORPHAN_GAUGE_UNITARITY_TOL:.0e}): the band window cuts a "
                "multiplet.  Move band_start/band_stop off the degeneracy.")
        out[c] = D
    return out


def little_group_band_representations(wfn, *, mesh, parents, band_start: int,
                                     band_stop: int) -> dict[int, list[tuple[int, np.ndarray, bool]]]:
    """``{parent: [(row, D, antiunitary)]}``: each raw parent's little group on bands ``[band_start, band_stop)``.

    For every permitted operation row that maps the parent's k onto itself
    (``WfnLoader.little_group_rows``, the identity included), ``D[m, n] =
    ⟨ψ_m | R ψ_n⟩`` over the window, with ``R ψ`` from
    ``WfnLoader.unfold_parent_by_row`` matched to the stored G order and
    contracted by the band-overlap owner (:func:`_band_overlap_kernel`).
    A parent whose little group is the identity alone gets ``[(row, 1, False)]``
    without a read (its average is the identity); the others are read in
    tiles of :func:`_little_group_tile` parents, one collective read per
    tile.  Refuses (GATE little_group_band_representation) when a ``D`` is
    not unitary: the band window cuts a multiplet.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from file_io.parallel_transport import _sphere_row_kernel
    from wfn_loader import IBZRows

    wfn.adopt_mesh(mesh)
    sym = wfn.symmetry()
    n_spatial = int(np.asarray(sym.sym_matrices).shape[0])
    band_spec = P(None, ("x", "y"), None, None)
    bands = (int(band_start), int(band_stop))
    nb = bands[1] - bands[0]
    parents = list(dict.fromkeys(int(p) for p in parents))
    groups = {p: [int(r) for r in wfn.little_group_rows(p)] for p in parents}
    out = {p: [(rows[0], np.eye(nb, dtype=np.complex128), rows[0] >= n_spatial)]
           for p, rows in groups.items() if len(rows) == 1}
    to_read = [p for p in parents if len(groups[p]) > 1]
    tile = _little_group_tile(mesh, nbands=nb, nspinor=int(wfn.nspinor),
                              ngkmax=int(wfn.ngkmax), n_parents=len(to_read))
    take = _sphere_row_kernel(mesh)
    for t0 in range(0, len(to_read), tile):
        chunk = to_read[t0:t0 + tile]
        psi_tile = wfn.load(bands=bands, k=IBZRows(tuple(chunk)), sharding=band_spec)
        for i, p in enumerate(chunk):
            psi = psi_tile if len(chunk) == 1 else take(psi_tile, np.int32(i))
            g_parent = np.asarray(wfn.gvecs(k=IBZRows((p,)))[0])
            ngk = int(wfn.ngk_valid(k=IBZRows((p,)))[0])
            reps = []
            for row in groups[p]:
                child, g_child = wfn.unfold_parent_by_row(psi, parent=p, row=row)
                padded = g_parent.copy()
                padded[:ngk] = g_child
                perm = _stored_g_order(g_parent, padded, ngk, row=p)
                on = child.sharding.mesh
                perm = device_put_process_local(perm, NamedSharding(on, P()))
                D = np.asarray(_band_overlap_kernel(on)(psi, child, perm).addressable_data(0))[:nb, :nb]
                del child
                err = float(np.max(np.abs(D.conj().T @ D - np.eye(nb))))
                if not err <= ORPHAN_GAUGE_UNITARITY_TOL:
                    raise ValueError(
                        "GATE little_group_band_representation: parent "
                        f"{p}, operation row {row}: the overlap of bands "
                        f"[{bands[0]},{bands[1]}) with their image is not unitary "
                        f"(max|DᴴD − 1| = {err:.2e} > {ORPHAN_GAUGE_UNITARITY_TOL:.0e}): "
                        "the band window cuts a multiplet.")
                reps.append((row, D, row >= n_spatial))
            out[p] = reps
            del psi
        del psi_tile
    return {p: out[p] for p in parents}


def _little_group_tile(mesh, *, nbands: int, nspinor: int, ngkmax: int,
                       n_parents: int) -> int:
    """Raw parents per collective read of :func:`little_group_band_representations`, from the fixed tile.

    A parent's sphere on the band-sharded layout is ``s = 16 nb_pad ns
    ngkmax / P`` per rank; the tile holds ``s`` per parent and, while the
    loader reads it, the raw parent window (``s``).  Beside the tile one
    parent is worked: its row copy, one image, the two padded overlap
    operands and the permuted image (``5 s``).  At least one parent.
    """
    from runtime.padding import padded_axis
    from runtime.tiles import TILE_BYTES
    p = int(mesh.devices.size)
    nb_pad = padded_axis(int(nbands), p, name="little-group band carrier").carrier
    s = 16.0 * nb_pad * int(nspinor) * int(ngkmax) / p
    fit = int((float(TILE_BYTES) - 5.0 * s) // (2.0 * s))
    return max(1, min(fit, max(1, int(n_parents))))


def _stored_g_order(g_stored, g_child, ngk, *, row) -> np.ndarray:
    """``perm`` with ``g_child[perm[i]] == g_stored[i]`` for ``i < ngk``.

    Pad slots map to themselves (their coefficients are zero)."""
    keys = [np.asarray(g[:ngk], dtype=np.int64) for g in (g_stored, g_child)]
    span = int(max(np.abs(k).max() for k in keys)) * 2 + 1
    code = [((k[:, 0] * span) + k[:, 1]) * span + k[:, 2] for k in keys]
    order_s, order_c = np.argsort(code[0]), np.argsort(code[1])
    if not np.array_equal(code[0][order_s], code[1][order_c]):
        raise ValueError(
            f"GATE qp_wfn_orphan_gauge: stored k row {row} and its unfolded "
            "full-BZ row carry different G spheres.")
    perm = np.arange(g_stored.shape[0], dtype=np.int32)
    perm[order_s] = order_c
    return perm


@functools.lru_cache(maxsize=None)
def _band_overlap_kernel(mesh):
    """``D[m, n] = Σ_{s,G} conj(a[m, s, G]) b[n, s, perm[G]]``, contracted G-sharded.

    ``a`` and ``b`` are band-sharded one-k rows; ``b`` is put in ``a``'s G
    order where it lies (each rank holds all G of its bands), one all-to-all
    moves both to G slices, and ``D`` is one all-reduce.  No rank holds a
    band-complete row.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    g_sharded = NamedSharding(mesh, P(None, None, None, tuple(mesh.axis_names)))
    n_dev = int(mesh.devices.size)

    def overlap(a, b, perm):
        b = jnp.take(b, perm, axis=3)
        pad = ((0, 0), (0, 0), (0, 0), (0, (-a.shape[3]) % n_dev))
        a = jax.lax.with_sharding_constraint(jnp.pad(a, pad), g_sharded)
        b = jax.lax.with_sharding_constraint(jnp.pad(b, pad), g_sharded)
        return jnp.einsum("kmsg,knsg->mn", a.conj(), b)

    return jax.jit(overlap, out_shardings=NamedSharding(mesh, P()))


def validate_qp_wfn_h5(
        path: str, *, wfn, expected_energies_ry: np.ndarray,
        band_start: int, band_stop: int,
        occupations_kn: np.ndarray | None = None,
        occupation_state=None) -> None:
    """Reopen and validate one closed canonical QP-WFN staging file.

    This is the publication check paired with :func:`write_qp_wfn_h5`.
    It reads the small header tables and checks the large coefficient
    dataset's shape without materialising its payload.  A writer exception
    is already fatal; this second pass establishes that the closed HDF5 file
    carries the exact final energy/occupation state and the positive QP stamp
    before an atomic rename makes it visible.
    """
    energies = np.asarray(expected_energies_ry, dtype=np.float64)
    expected_energy_shape = (int(wfn.nkpts), int(wfn.nbands))
    if energies.shape != expected_energy_shape:
        raise ValueError(
            "validate_qp_wfn_h5: expected_energies_ry has shape "
            f"{energies.shape}, expected {expected_energy_shape}.")
    if not np.all(np.isfinite(energies)):
        raise ValueError(
            "validate_qp_wfn_h5: expected energies must be finite.")
    if (occupations_kn is None) != (occupation_state is None):
        raise ValueError(
            "validate_qp_wfn_h5: occupations_kn and occupation_state must "
            "be supplied together.")

    required = (
        "mf_header/kpoints/nrk", "mf_header/kpoints/mnband",
        "mf_header/kpoints/nspin", "mf_header/kpoints/nspinor",
        "mf_header/kpoints/ngk", "mf_header/kpoints/el",
        "mf_header/kpoints/occ", "mf_header/kpoints/rk",
        "wfns/gvecs", "wfns/coeffs",
    )
    with open_h5_settled(os.fspath(path), "r") as h5:
        missing = [name for name in required if name not in h5]
        if missing:
            raise ValueError(
                f"{os.path.basename(os.fspath(path))} is not a complete "
                f"QP WFN; missing {missing}.")
        header_values = {
            "nrk": int(np.asarray(h5["mf_header/kpoints/nrk"])),
            "mnband": int(np.asarray(h5["mf_header/kpoints/mnband"])),
            "nspin": int(np.asarray(h5["mf_header/kpoints/nspin"])),
            "nspinor": int(np.asarray(h5["mf_header/kpoints/nspinor"])),
        }
        expected_header = {
            "nrk": int(wfn.nkpts), "mnband": int(wfn.nbands),
            "nspin": int(wfn.nspin), "nspinor": int(wfn.nspinor),
        }
        if header_values != expected_header:
            raise ValueError(
                "validate_qp_wfn_h5: closed header differs from its source "
                f"WFN: got {header_values}, expected {expected_header}.")

        nk, nb = expected_energy_shape
        nspin = expected_header["nspin"]
        nspinor = expected_header["nspinor"]
        ngk = np.asarray(h5["mf_header/kpoints/ngk"], dtype=np.int64)
        if ngk.shape != (nk,) or np.any(ngk < 0):
            raise ValueError(
                "validate_qp_wfn_h5: invalid closed ngk table "
                f"shape/value {ngk.shape}.")
        ngktot = int(np.sum(ngk, dtype=np.int64))
        shapes = {
            "el": tuple(h5["mf_header/kpoints/el"].shape),
            "occ": tuple(h5["mf_header/kpoints/occ"].shape),
            "rk": tuple(h5["mf_header/kpoints/rk"].shape),
            "gvecs": tuple(h5["wfns/gvecs"].shape),
            "coeffs": tuple(h5["wfns/coeffs"].shape),
        }
        expected_shapes = {
            "el": (nspin, nk, nb), "occ": (nspin, nk, nb),
            "rk": (nk, 3), "gvecs": (ngktot, 3),
            "coeffs": (nb, nspinor, ngktot, 2),
        }
        if shapes != expected_shapes:
            raise ValueError(
                "validate_qp_wfn_h5: closed dataset shapes differ from "
                f"the canonical WFN layout: got {shapes}, expected "
                f"{expected_shapes}.")
        stored_energies = np.asarray(
            h5["mf_header/kpoints/el"], dtype=np.float64)
        if not np.array_equal(stored_energies[0], energies):
            raise ValueError(
                "validate_qp_wfn_h5: closed final energies differ from "
                "the state handed to the writer.")

        stamp = {
            "scheme": h5.attrs.get(QP_WFN_ATTR),
            "band_start": h5.attrs.get("qp_wfn_band_start"),
            "band_stop": h5.attrs.get("qp_wfn_band_stop"),
            "source": h5.attrs.get("qp_wfn_source", ""),
        }
        stamp = _h5_attr_scalars(stamp)
        expected_stamp = {
            "scheme": QP_WFN_SCHEME, "band_start": int(band_start),
            "band_stop": int(band_stop),
            "source": str(getattr(wfn, "path", "") or ""),
        }
        if stamp != expected_stamp:
            raise ValueError(
                "validate_qp_wfn_h5: closed QP stamp differs from the "
                f"writer request: got {stamp}, expected {expected_stamp}.")

        stored_occupations = np.asarray(
            h5["mf_header/kpoints/occ"], dtype=np.float64)
        if not np.all(np.isfinite(stored_occupations)):
            raise ValueError(
                "validate_qp_wfn_h5: closed occupations are non-finite.")
        if occupations_kn is not None:
            occupations = np.asarray(occupations_kn, dtype=np.float64)
            if occupations.shape == (nk, nb) and nspin == 1:
                occupations = occupations[None, ...]
            if not np.array_equal(stored_occupations, occupations):
                raise ValueError(
                    "validate_qp_wfn_h5: closed occupations differ from "
                    "the final fixed-N table handed to the writer.")
            expected_occ_attrs = _qp_occupation_attrs(occupation_state)
            stored_occ_attrs = {
                name: h5.attrs.get(name) for name in expected_occ_attrs}
            stored_occ_attrs = _h5_attr_scalars(stored_occ_attrs)
            if stored_occ_attrs != expected_occ_attrs:
                raise ValueError(
                    "validate_qp_wfn_h5: closed occupation provenance "
                    "differs from the final occupation state.")


def _validate_qp_state_source(record, *, path: str) -> dict:
    """Return one canonical restart source-state record or refuse it."""
    from common.parallel_transport import WFN_FINGERPRINT_SCHEME

    try:
        fingerprint = record["wfn_fingerprint"]
        stamp = record["qp_wfn_stamp"]
        valid = (set(record) == {
            "schema", "wfn_fingerprint_scheme", "wfn_fingerprint",
            "qp_wfn_stamp"} and isinstance(fingerprint, str)
            and len(fingerprint) == 64 and int(fingerprint, 16) >= 0
            and record.get("schema") == QP_STATE_SOURCE_SCHEMA
            and record.get("wfn_fingerprint_scheme")
            == WFN_FINGERPRINT_SCHEME)
        _stamp_base = {"scheme", "band_start", "band_stop", "source"}
        _stamp_method = {
            QP_SOLVER_ATTR,
            QP_ENERGY_DEFINITION_ATTR,
            SIGMA_EVAL_PROVENANCE_ATTR,
        }
        _stamp_keys = set(stamp) if isinstance(stamp, dict) else set()
        _method_present = (
            sum(stamp.get(key) is not None for key in _stamp_method)
            if isinstance(stamp, dict) else 0)
        valid = valid and (stamp is None or (
            isinstance(stamp, dict)
            and _stamp_keys in (_stamp_base, _stamp_base | _stamp_method)
            and _method_present in (0, len(_stamp_method))))
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"{path}: invalid {QP_STATE_SOURCE_DATASET} record")
    return record




def qp_state_source_provenance(wfn) -> dict:
    """Describe the already-loaded WFN which supplied restart ``psi/E``."""
    from common.parallel_transport import bind_wfn_fingerprint
    return qp_state_source_provenance_from_binding(
        wfn, wfn_fingerprint_binding=bind_wfn_fingerprint(wfn))


def qp_state_source_provenance_from_binding(
        wfn, *, wfn_fingerprint_binding) -> dict:
    """Describe ``wfn`` from a canonical digest bound to this exact object."""
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME,
        fingerprint_from_binding,
    )
    source_path = getattr(wfn, "path", None)
    if not source_path:
        raise ValueError("QP restart provenance requires a path-bearing WFN")
    return {
        "schema": QP_STATE_SOURCE_SCHEMA,
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "wfn_fingerprint": _require_wfn_fingerprint(
            fingerprint_from_binding(wfn_fingerprint_binding, wfn),
            where="QP restart provenance bound WFN fingerprint"),
        "qp_wfn_stamp": _bundle.read_qp_wfn_stamp(source_path),
    }


def encode_qp_state_source_provenance(record) -> np.ndarray:
    """Opaque scalar bytes for the restart writer's existing metadata path."""
    record = _validate_qp_state_source(record, path="restart writer")
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return np.asarray(text.encode("utf-8"), dtype="S")


def _qp_state_source_from_path(path) -> dict:
    """Fingerprint one WFN through the canonical loader and hash owner."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader

    wfn = WfnLoader(path)
    try:
        return qp_state_source_provenance(wfn)
    finally:
        close = getattr(wfn, "close", None)
        if close is not None:
            close()


def _refuse_conflicting_qp_state_sources(
        *, wfn_path: str, eqp_file: str | None = None,
        qp_rotations_file: str | None = None,
        state_artifact_path: str | None = None,
        where: str = "QP-state consumer",
        _selected_source=None) -> dict | None:
    """Implement the QP-state refusal and return an authenticated record.

    A positively stamped QP WFN already contains the matched rotated orbitals
    and eigenvalues.  Applying either a DFT-labelled diagonal eqp ladder or a
    second rotation artifact changes that Hamiltonian while preserving every
    array shape.  Conversely, a mean-field/unverifiable WFN may consume one
    explicit QP source when no restart carrier also needs association.  At a
    restart join, missing legacy provenance refuses an external QP source
    because its band labels cannot be proved to index the stored ``psi/E``.

    Association is established only by explicit arguments and content
    stamps.  In particular, this owner never infers a relationship from a
    filename or sibling directory.  A rotation consumer separately requires
    its source-WFN fingerprint through
    :func:`authenticate_qp_rotations_source_wfn`; when
    ``state_artifact_path`` is supplied here, the restart carrier's canonical
    content fingerprint is compared with the selected WFN.  A missing legacy
    restart record remains usable only without an external or positive QP
    description.

    ``_selected_source`` is an internal lazy callback used by the GW restart
    owner.  Its result is still built by this module from an opaque canonical
    WFN binding; no digest value crosses the caller API.
    """
    if eqp_file and qp_rotations_file:
        raise ValueError(
            "The diagonal eqp override and QP rotation artifact are mutually "
            "exclusive state descriptions: the first changes energies in "
            "the WFN's current DFT band LABELS, while the second supplies "
            "the matched U_mnk,E_qp for H_QP = U diag(E_qp) U^H.  Select "
            "exactly one.")
    external = eqp_file or qp_rotations_file
    wfn_stamp = _bundle.read_qp_wfn_stamp(wfn_path)
    stamp = wfn_stamp
    authenticated_restart_source = None

    if state_artifact_path is not None:
        provenance = _bundle.read_qp_state_source_provenance(state_artifact_path)
        if provenance is None:
            if external or wfn_stamp is not None:
                requested = (f"diagonal eqp override {eqp_file}"
                             if eqp_file else
                             (f"QP rotation artifact {qp_rotations_file}"
                              if qp_rotations_file else
                              f"stamped QP WFN {wfn_path}"))
                raise ValueError(
                    f"{where}: {requested} cannot be combined with "
                    f"{state_artifact_path}: that restart predates "
                    f"{QP_STATE_SOURCE_DATASET} and cannot prove which WFN "
                    "supplied its matched psi_parent_y/enk_full state.  "
                    "Regenerate the restart from the selected WFN.  A legacy "
                    "restart remains usable only without an external or "
                    "positively stamped QP state.")
            return

        selected = (
            _qp_state_source_from_path(wfn_path)
            if _selected_source is None else _selected_source())
        stamp = provenance["qp_wfn_stamp"]
        if provenance["wfn_fingerprint"] != selected["wfn_fingerprint"]:
            raise ValueError(
                f"{where}: restart {state_artifact_path} and selected WFN "
                f"{wfn_path} have different canonical content fingerprints. "
                "They do not carry the same psi/E representation; regenerate "
                "the restart from the selected WFN.")
        if stamp != selected["qp_wfn_stamp"]:
            raise ValueError(
                f"{where}: restart {state_artifact_path} has a torn QP-state "
                f"record for {wfn_path}: its content fingerprint matches but "
                "its QP-WFN stamp does not.")
        authenticated_restart_source = provenance

    if not external:
        return authenticated_restart_source
    if stamp is None:
        return authenticated_restart_source
    requested = (f"diagonal eqp override {eqp_file}"
                 if eqp_file else
                 f"QP rotation artifact {qp_rotations_file}")
    band_where = ""
    if stamp.get("band_stop") is not None:
        band_where = (
            f", bands [{stamp['band_start']}, {stamp['band_stop']}) "
            f"rotated from {stamp['source'] or 'an unrecorded WFN'}")
    version_note = ""
    if stamp["scheme"] != QP_WFN_SCHEME:
        version_note = (
            f"  That stamp is not {QP_WFN_SCHEME!r}: the file was written "
            "by a different version of the QP writer, which is still a "
            "positive QP-state identification rather than permission to "
            "stack another source.")
    fix = ("Fix: drop the QP energy file (the BSE's eqp_corrections or "
           "eqp_co_corrections, htransform's --eqp-file).  To run a mean-field WFN "
           "with diagonal QP corrections instead, select the mean-field WFN and keep it."
           if eqp_file else
           "Fix: drop the rotation artifact (the BSE's qp_rotations_file, "
           "htransform's --qp-rotations) and use this QP WFN by itself, or "
           "select the mean-field WFN before applying the rotation artifact.")
    raise ValueError(
        f"{requested} cannot be applied to {wfn_path}: it is already a "
        f"LORRAX QP WFN (stamp {stamp['scheme']!r}{band_where}).  Its "
        "wavefunctions ARE the QP orbitals and its energies ARE the matched "
        "QP eigenvalues.  A second eqp ladder is written against DFT band "
        "LABELS, and a second U rotates the state twice; either operation "
        "silently changes the represented Hamiltonian with the right "
        f"shapes.  {fix}{version_note}")


def refuse_conflicting_qp_state_sources(
        *, wfn_path: str, eqp_file: str | None = None,
        qp_rotations_file: str | None = None,
        state_artifact_path: str | None = None,
        where: str = "QP-state consumer") -> None:
    """Refuse two explicit descriptions of one quasiparticle state.

    This established public guard deliberately remains verdict-only.  The GW
    restart orchestrator uses
    :func:`authenticate_restart_qp_state_source_for_wfn` when it also needs
    the exact record and bound loaded-WFN identity used by the comparison.
    """
    _refuse_conflicting_qp_state_sources(
        wfn_path=wfn_path, eqp_file=eqp_file,
        qp_rotations_file=qp_rotations_file,
        state_artifact_path=state_artifact_path, where=where)


def authenticate_restart_qp_state_source_for_wfn(
        *, wfn, state_artifact_path: str,
        where: str = "QP-state consumer"):
    """Authenticate one restart and return ``(record, WFN binding)``.

    A legacy restart returns ``(None, None)`` without scanning the WFN.  A
    stamped restart scans the exact already-loaded WFN once, compares that
    bound identity with the record, and returns the same opaque binding for
    receipt construction.  The digest string itself never enters caller
    control.
    """
    wfn_path = getattr(wfn, "path", None)
    if not wfn_path:
        raise ValueError(
            f"{where}: selected WFN has no path, so restart psi/E "
            "compatibility cannot be checked")
    binding_box = []

    def selected_source():
        from common.parallel_transport import bind_wfn_fingerprint
        binding = bind_wfn_fingerprint(wfn)
        binding_box.append(binding)
        return qp_state_source_provenance_from_binding(
            wfn, wfn_fingerprint_binding=binding)

    record = _refuse_conflicting_qp_state_sources(
        wfn_path=wfn_path, state_artifact_path=state_artifact_path,
        where=where, _selected_source=selected_source)
    binding = binding_box[0] if binding_box else None
    if (record is None) != (binding is None):
        raise AssertionError(
            "restart source authentication returned a torn host binding")
    return record, binding

from . import restart_bundle as _bundle
from .commit_state import open_h5_settled
