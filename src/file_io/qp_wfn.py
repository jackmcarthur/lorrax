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
from __future__ import annotations

import functools
import json
import os
from typing import Sequence

import numpy as np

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

#: Canonical HDF5 subgroup inside ``sigma_mnk.h5`` carrying ``(U_mnk, E_qp)``.
QP_ROTATIONS_GROUP = "qp_rotations"


def resolve_qp_rotations_group(h5):
    """Return ``(group_handle, group_prefix)`` for ``/qp_rotations`` or legacy root ``/``."""
    import h5py

    if QP_ROTATIONS_GROUP in h5 and isinstance(h5[QP_ROTATIONS_GROUP], h5py.Group):
        return h5[QP_ROTATIONS_GROUP], QP_ROTATIONS_GROUP
    if "U_mnk" in h5:
        return h5, ""
    raise KeyError(
        f"Neither group {QP_ROTATIONS_GROUP!r} nor root dataset 'U_mnk' found in "
        f"{getattr(h5, 'filename', '<h5py.File>')}"
    )


def has_qp_rotations(path: str, *, mesh=None) -> bool:
    """Rank-0-broadcast check whether ``path`` carries ``/qp_rotations/U_mnk`` or legacy ``/U_mnk``."""
    from .commit_state import GUARD_SETTLE_S, open_h5_settled, rank0_read_payload

    target = os.fspath(path)

    def _probe() -> bool:
        if not os.path.isfile(target):
            return False
        try:
            with open_h5_settled(target, "r", settle_s=GUARD_SETTLE_S) as f:
                assert_committed(f, path=target)
                resolve_qp_rotations_group(f)
                return True
        except Exception:
            return False

    return bool(rank0_read_payload(target, stage="qp_rotations.probe", read=_probe, mesh=mesh))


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
#: Additive spinor/bispinor provenance stamped on ``qp_rotations`` groups.
#: Absent on legacy artifacts (treated as unverifiable by cross-geometry readers).
QP_ROT_NSPINOR_ATTR = "nspinor"
QP_ROT_BISPINOR_ATTR = "bispinor"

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


def _qp_spinor_provenance_attrs(*, nspinor=None, bispinor=None) -> dict[str, object]:
    """Validate and return optional additive spinor/bispinor provenance attrs."""
    out: dict[str, object] = {}
    if nspinor is not None:
        ns = int(nspinor)
        if ns not in (1, 2):
            raise ValueError(
                f"QP artifact provenance nspinor must be 1 or 2, got {nspinor!r}.")
        out[QP_ROT_NSPINOR_ATTR] = ns
    if bispinor is not None:
        if not isinstance(bispinor, (bool, np.bool_)):
            raise ValueError(
                f"QP artifact provenance bispinor must be a bool, got {bispinor!r}.")
        out[QP_ROT_BISPINOR_ATTR] = bool(bispinor)
    return out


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


_QP_WFN_CACHE: dict[tuple, object] = {}


def _qp_mesh_key(mesh) -> tuple:
    """Stable hashable cache key for ``mesh`` (never raw ``Mesh`` or ``id(mesh)``)."""
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import mesh_key
    return mesh_key(mesh)


def _cached_qp_kernel(key: tuple, build):
    fn = _QP_WFN_CACHE.get(key)
    if fn is None:
        fn = build()
        _QP_WFN_CACHE[key] = fn
    return fn


def _is_sharded_device_array(arr) -> bool:
    """True iff ``arr`` is a JAX array distributed across more than one shard."""
    sh = getattr(arr, "sharding", None)
    if sh is None:
        return False
    spec = getattr(sh, "spec", None)
    if spec is None:
        return False
    return any(p is not None for p in spec)


def _slice_1k_3d_kernel(mesh, spec_tuple: tuple):
    """Cached 1-k slice ``arr[k:k+1]`` preserving trailing-axis sharding."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _build():
        sh = NamedSharding(mesh, P(*spec_tuple))

        @functools.partial(jax.jit, out_shardings=sh)
        def _slice_k(arr, k_idx):
            return jax.lax.dynamic_slice_in_dim(arr, k_idx, 1, axis=0)

        return _slice_k

    return _cached_qp_kernel(("slice_1k_3d", _qp_mesh_key(mesh), spec_tuple), _build)


def _max_abs_diff_1k_kernel(mesh, spec_tuple: tuple):
    """Cached 1-k round-trip diff ``max|U[k] - op(U[parent])|`` on device (0 extra stack)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _build():
        rep = NamedSharding(mesh, P())

        @functools.partial(jax.jit, out_shardings=rep)
        def _diff_k(arr, k_idx, parent_idx, do_conj):
            tgt = jax.lax.dynamic_slice_in_dim(arr, k_idx, 1, axis=0)
            par = jax.lax.dynamic_slice_in_dim(arr, parent_idx, 1, axis=0)
            par = jax.lax.cond(do_conj, jnp.conj, lambda x: x, par)
            return jnp.max(jnp.abs(tgt - par))

        return _diff_k

    return _cached_qp_kernel(("max_abs_diff_1k", _qp_mesh_key(mesh), spec_tuple), _build)


def _sharded_wedge_reduction_U(U_full, kirr_to_kfull, star_tables):
    """Streamed 1-k on-device round-trip check for ``U_mnk`` without 3x GPU copy."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached

    rows = np.asarray(kirr_to_kfull, dtype=np.int64)
    irr_idx_k, sym_idx_k, n_sym_spatial = star_tables
    if U_full.size == 0:
        return rows, 0.0
    mesh = U_full.sharding.mesh
    spec_tuple = tuple(U_full.sharding.spec)
    diff_k = _max_abs_diff_1k_kernel(mesh, spec_tuple)
    rep = NamedSharding(mesh, P())
    irr = np.asarray(irr_idx_k, dtype=np.int64)
    sidx = np.asarray(sym_idx_k, dtype=np.int64)
    n_sp = int(n_sym_spatial)
    nk_full = int(U_full.shape[0])
    worst = 0.0
    for kf in range(nk_full):
        parent_full = int(rows[int(irr[kf])])
        is_conj = bool(int(sidx[kf]) >= n_sp)
        if parent_full == kf and not is_conj:
            continue
        k_dev = device_put_process_local_cached(np.int32(kf), rep)
        p_dev = device_put_process_local_cached(np.int32(parent_full), rep)
        c_dev = device_put_process_local_cached(np.bool_(is_conj), rep)
        val = float(jax.device_get(diff_k(U_full, k_dev, p_dev, c_dev)))
        if val > worst:
            worst = val
    return rows, worst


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
    atomic: bool = True,
    group: str = "",
) -> str:
    """COLLECTIVE ``SlabIO`` writer for ``qp_wfn_rotations.h5`` keeping ``U_mnk`` sharded."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import (
        collective_atomic_file_transaction,
        device_put_process_local_cached,
    )
    from .slab_io import SlabIO

    stored = K_STORAGE_FULL
    kirr_full_bz = (None if kirr_to_kfull is None
                    else np.asarray(kirr_to_kfull, dtype=np.int32))
    nk_full = int(U_mnk.shape[0])
    nb_a = int(U_mnk.shape[1])
    write_rows = np.arange(nk_full, dtype=np.int64)

    if k_storage != "full":
        missing = [n for n, v in (("kirr_to_kfull", kirr_full_bz),
                                  ("star_tables", star_tables)) if v is None]
        if missing:
            raise ValueError(
                f"write_qp_rotations_h5: k_storage={k_storage!r} needs "
                f"{missing} and got None.")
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
        rows_checked, worst_u = _sharded_wedge_reduction_U(U_mnk, kirr_full_bz, star_tables)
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
            write_rows = rows_checked
            say(f"  qp_wfn_rotations: k axis REDUCED to the file wedge, "
                f"{nk_full} -> {len(kirr_full_bz)} rows; the round trip "
                f"reproduces every dataset exactly (max|Δ| = 0).")

    u_shape = (int(write_rows.size), nb_a, int(U_mnk.shape[2]))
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
    spec_tuple = tuple(U_mnk.sharding.spec)
    slice_1k = _slice_1k_3d_kernel(mesh, spec_tuple)
    rep = NamedSharding(mesh, P())

    norm_group = str(group or "").strip("/")

    def _write_one(target_path: str, *, mode: str = "w") -> None:
        with SlabIO(
            target_path, mode=mode, mesh=mesh, expected_bytes=expected_bytes,
            group=norm_group,
        ) as io:
            io.create_dataset(
                "U_mnk", shape=u_shape, dtype=np.complex128,
                attrs=ibz_attrs if ibz_attrs is not None else None,
                early_alloc=True)
            for ik_out, kf in enumerate(write_rows.tolist()):
                k_dev = device_put_process_local_cached(np.int32(kf), rep)
                u_1k = slice_1k(U_mnk, k_dev)
                io.write_slab(
                    "U_mnk", u_1k,
                    offset=(int(ik_out), 0, 0),
                    valid_shape=(1, nb_a, int(U_mnk.shape[2])),
                    require_finite=True,
                    async_contig=True,
                    delete=True,
                )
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

    def _validate_one(target_path: str) -> None:
        meta_chk = _bundle.read_qp_rotations_metadata(target_path)
        if tuple(int(v) for v in meta_chk["band_range"].tolist()) != (
                int(band_start), int(band_stop)):
            raise ValueError("QP rotations staging validation: band_range mismatch")
        if tuple(int(v) for v in meta_chk["U_shape"]) != u_shape:
            raise ValueError(
                f"QP rotations staging validation: U_mnk shape {meta_chk['U_shape']} "
                f"differs from expected {u_shape}")

    from .commit_state import agreed_path_exists, set_commit_state
    append_into_existing = bool(
        norm_group and agreed_path_exists(filepath, is_file=True, mesh=mesh)
    )
    if append_into_existing:
        from common.collectives import barrier, process_rank
        if process_rank() == 0:
            with open_h5_settled(filepath, "a") as fh:
                if norm_group in fh:
                    set_commit_state(fh, False)
                    del fh[norm_group]
        barrier("qp_rotations_append_clear")
        _write_one(filepath, mode="a")
        barrier("qp_rotations_append_done")
    elif atomic:
        collective_atomic_file_transaction(
            filepath, stage="qp_rotations_h5_write",
            write=lambda p: _write_one(p, mode="w"),
            validate_file=_validate_one)
    else:
        _write_one(filepath, mode="w")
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
    nspinor: int | None = None,
    bispinor: bool | None = None,
    enk_full_nk_ry: np.ndarray = None,
    occupations_kn: np.ndarray = None,
    occupation_state=None,
    sc_seed_policy: dict = None,
    mesh=None,
    atomic: bool = True,
    group: str = "",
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
    _src_nspinor = getattr(source_wfn, "nspinor", None) if source_wfn is not None else None
    if nspinor is None and _src_nspinor is not None:
        nspinor = int(_src_nspinor)
    elif (nspinor is not None and _src_nspinor is not None
          and int(nspinor) != int(_src_nspinor)):
        raise ValueError(
            f"write_qp_rotations_h5: nspinor={int(nspinor)} disagrees with "
            f"source_wfn.nspinor={int(_src_nspinor)}.")
    provenance = {
        **provenance,
        **_qp_spinor_provenance_attrs(nspinor=nspinor, bispinor=bispinor),
    }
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
        wfn_fingerprint_collective,
    )
    use_collective = bool(mesh is not None and _is_sharded_device_array(U_mnk))
    source_wfn_scheme = WFN_FINGERPRINT_SCHEME
    source_wfn_fingerprint = _require_wfn_fingerprint(
        (wfn_fingerprint_collective(source_wfn, mesh=mesh)
         if use_collective else wfn_fingerprint(source_wfn)),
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

    if use_collective:
        return _write_qp_rotations_h5_collective(
            filepath, U_mnk, mesh=mesh, payload_host=payload,
            band_start=band_start, band_stop=band_stop,
            kpoints_crys=kpoints_crys, nkx=nkx, nky=nky, nkz=nkz,
            kpoints_reduced=kpoints_reduced, kirr_to_kfull=kirr_to_kfull,
            k_storage=k_storage, star_tables=star_tables,
            provenance=provenance, occupation_provenance=occupation_provenance,
            source_wfn_scheme=source_wfn_scheme,
            source_wfn_fingerprint=source_wfn_fingerprint,
            sc_seed_policy=sc_seed_policy, say=say, atomic=atomic,
            group=group,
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
    from .commit_state import prestripe_new_file, set_commit_state
    from .hdf5_owner import STACK_H5PY, open_scope
    norm_group = str(group or "").strip("/")
    expected_bytes = sum(int(np.asarray(v).nbytes) for v in payload.values())
    destination = os.fspath(filepath)
    append_into_existing = bool(norm_group and os.path.isfile(destination))

    def _populate_group(f) -> None:
        if norm_group:
            if norm_group in f:
                del f[norm_group]
            tgt = f.create_group(norm_group)
        else:
            tgt = f
        # Main data
        tgt.create_dataset('U_mnk', data=payload["U_mnk"], dtype=np.complex128)
        tgt.create_dataset('E_qp_nk_hartree', data=payload["E_qp_nk_hartree"], dtype=np.float64)
        tgt.create_dataset('E_qp_nk_rydberg', data=payload["E_qp_nk_rydberg"], dtype=np.float64)  # Also save in Ry
        if QP_ROT_FULL_ENERGIES_DATASET in payload:
            tgt.create_dataset(
                QP_ROT_FULL_ENERGIES_DATASET,
                data=payload[QP_ROT_FULL_ENERGIES_DATASET], dtype=np.float64)
        if QP_ROT_OCCUPATIONS_DATASET in payload:
            tgt.create_dataset(
                QP_ROT_OCCUPATIONS_DATASET,
                data=payload[QP_ROT_OCCUPATIONS_DATASET], dtype=np.float64)
        if sc_seed_policy is not None:
            sc_grp = tgt.create_group(QP_ROT_SC_POLICY_GROUP)
            sc_grp.attrs["schema"] = QP_ROT_SC_POLICY_SCHEMA
            sc_grp.create_dataset(
                QP_ROT_SC_PROTECTED_DATASET,
                data=sc_seed_policy["protected_mask"], dtype=np.bool_)
            sc_grp.create_dataset(
                QP_ROT_SC_IN_RANGE_DATASET,
                data=sc_seed_policy["in_range_mask"], dtype=np.bool_)
            fit = sc_seed_policy["active_scissor"]
            sc_grp.attrs["has_active_scissor"] = bool(fit is not None)
            if fit is not None:
                for name in QP_ROT_SCISSOR_FIELDS:
                    sc_grp.attrs[name] = fit[name]

        # Metadata
        tgt.create_dataset('band_range', data=np.array([band_start, band_stop], dtype=np.int32))
        tgt.create_dataset('kpoints_crys', data=kpoints_crys, dtype=np.float64)
        tgt.create_dataset('kgrid', data=np.array([nkx, nky, nkz], dtype=np.int32))

        # Optional: reduced k-points and mapping for easy WFN.h5 lookup
        if kpoints_reduced is not None:
            tgt.create_dataset('kpoints_reduced', data=kpoints_reduced, dtype=np.float64)
        if kirr_to_kfull is not None:
            tgt.create_dataset('kirr_to_kfull', data=kirr_to_kfull, dtype=np.int32)

        # ---- the k-basis declaration -------------------------------------
        # Only on the wedge arm.  A full-BZ file is left EXACTLY as it was,
        # attrs included, so "absent means full" keeps its meaning and this
        # change cannot be detected downstream of a `full` run at all.
        if stored == K_STORAGE_IBZ:
            irr_idx_k, sym_idx_k, n_sym_spatial = star_tables
            tgt.create_dataset(IRR_IDX_DATASET,
                               data=np.asarray(irr_idx_k, dtype=np.int32))
            tgt.create_dataset(SYM_IDX_DATASET,
                               data=np.asarray(sym_idx_k, dtype=np.int32))
            moved = tuple(QP_ROT_K_DATASETS)
            if QP_ROT_FULL_ENERGIES_DATASET in payload:
                moved += (QP_ROT_FULL_ENERGIES_DATASET,)
            if QP_ROT_OCCUPATIONS_DATASET in payload:
                moved += (QP_ROT_OCCUPATIONS_DATASET,)
            for name in moved:
                d = tgt[name]
                d.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
                d.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
                d.attrs[N_SYM_SPATIAL_ATTR] = int(n_sym_spatial)
                d.attrs['nk_full'] = int(np.asarray(irr_idx_k).size)

        # Attributes for documentation
        tgt.attrs['description'] = (
            'QP rotation data for transforming DFT wavefunctions to QP basis. '
            'U_mnk[k,m,n] = <m_DFT|n_QP>. '
            'To rotate: c_qp[n,G] = sum_m U[k,m,n] * c_dft[m,G] (i.e. c_qp = U^T @ c_dft)'
        )
        tgt.attrs['energy_units'] = 'E_qp_nk_hartree in Hartree, E_qp_nk_rydberg in Rydberg'
        tgt.attrs['band_convention'] = '0-based indexing; bands [band_start, band_stop) were computed'
        for name, value in provenance.items():
            tgt.attrs[name] = value
        for name, value in occupation_provenance.items():
            tgt.attrs[name] = value
        tgt.attrs[QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR] = source_wfn_scheme
        tgt.attrs[QP_ROT_WFN_FINGERPRINT_ATTR] = source_wfn_fingerprint
        if kirr_to_kfull is not None:
            tgt.attrs['mapping_description'] = (
                'kirr_to_kfull[ik_red] gives the index into kpoints_crys/U_mnk/E_qp_nk '
                'for the reduced k-point ik_red from WFN.h5'
            )

    if append_into_existing:
        with open_scope(destination, STACK_H5PY, "a", where="write_qp_rotations_h5"), \
                open_h5_settled(destination, "a") as f:
            set_commit_state(f, False)
            _populate_group(f)
            set_commit_state(f, True)
    else:
        staging = _reserve_staging_path(destination)
        try:
            prestripe_new_file(staging, expected_bytes=expected_bytes)
            with open_scope(staging, STACK_H5PY, "w", where="write_qp_rotations_h5"), \
                    open_h5_settled(staging, "w") as f:
                set_commit_state(f, False)
                _populate_group(f)
                set_commit_state(f, True)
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
        assert_committed(f, path=h5_path)
        grp, _ = resolve_qp_rotations_group(f)
        if dataset not in grp:
            raise KeyError(f"Dataset {dataset!r} missing from {h5_path}")
        stored = str(grp[dataset].attrs.get(K_STORAGE_ATTR, K_STORAGE_FULL))
    if stored not in K_STORAGE_VALUES:
        raise ValueError(
            f"{os.path.basename(h5_path)}: {dataset}.{K_STORAGE_ATTR} is "
            f"{stored!r}, neither {K_STORAGE_IBZ!r} nor {K_STORAGE_FULL!r}.")
    return stored






def read_qp_rotations_header_with_provenance(h5_path: str, *, mesh=None) -> dict:
    """Read QP rotations header plus optional ``nspinor``/``bispinor`` attrs in one open.

    Reads on rank 0 via :func:`file_io.commit_state.rank0_read_payload` when
    ``mesh`` is supplied and never reads ``U_mnk``.  Absent ``nspinor`` or
    ``bispinor`` attributes (legacy artifacts) are returned as ``None``.
    """
    from .commit_state import rank0_read_payload
    from .restart_bundle import _read_qp_rotations_header_from_handle

    path = os.fspath(h5_path)

    def _read() -> dict:
        with open_h5_settled(path, "r") as h5:
            header = _read_qp_rotations_header_from_handle(h5, path)
            grp_prefix = header.get("qp_rotations_group") or ""
            grp = h5[grp_prefix] if grp_prefix else h5
            if QP_ROT_NSPINOR_ATTR in grp.attrs:
                raw_ns = int(grp.attrs[QP_ROT_NSPINOR_ATTR])
                if raw_ns not in (1, 2):
                    raise ValueError(
                        f"{os.path.basename(path)} has invalid {QP_ROT_NSPINOR_ATTR}="
                        f"{raw_ns!r}; expected 1 or 2.")
                header["nspinor"] = raw_ns
            else:
                header["nspinor"] = None
            if QP_ROT_BISPINOR_ATTR in grp.attrs:
                raw_bi = grp.attrs[QP_ROT_BISPINOR_ATTR]
                if raw_bi not in (False, True, 0, 1):
                    raise ValueError(
                        f"{os.path.basename(path)} has invalid {QP_ROT_BISPINOR_ATTR}="
                        f"{raw_bi!r}; expected bool.")
                header["bispinor"] = bool(raw_bi)
            else:
                header["bispinor"] = None
            return header

    if mesh is not None:
        return rank0_read_payload(
            path, stage="qp_rotations.read_header_provenance", read=_read, mesh=mesh,
        )
    return _read()


def authenticate_qp_rotations_source_wfn(
        artifact: dict, source_wfn, *, artifact_path: str,
        wfn_fingerprint_binding=None, mesh=None) -> str:
    """Require that one QP rotation artifact names its exact DFT basis.

    Every consumer that applies ``U_mnk`` calls this owner after
    :func:`read_qp_rotations_artifact` / :func:`read_qp_rotations_header`.
    When ``mesh`` is supplied and no ``wfn_fingerprint_binding`` is passed,
    computes the fingerprint on rank 0 alone via
    :func:`common.parallel_transport.wfn_fingerprint_collective`.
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
        wfn_fingerprint_collective,
    )
    if scheme != WFN_FINGERPRINT_SCHEME:
        raise ValueError(
            f"{name} source-WFN fingerprint scheme {scheme!r} does not "
            "match the installed canonical scheme "
            f"{WFN_FINGERPRINT_SCHEME!r}.")
    if wfn_fingerprint_binding is not None:
        raw_expected = fingerprint_from_binding(wfn_fingerprint_binding, source_wfn)
    elif mesh is not None:
        raw_expected = wfn_fingerprint_collective(source_wfn, mesh=mesh)
    else:
        raw_expected = wfn_fingerprint(source_wfn)
    expected = _require_wfn_fingerprint(
        raw_expected,
        where="installed canonical WFN fingerprint")
    if fingerprint != expected:
        raise ValueError(
            f"{name} was produced from a different mean-field WFN "
            f"(source fingerprint {fingerprint}, selected WFN fingerprint "
            f"{expected}).  U_mnk is expressed in the source WFN's DFT-band "
            "basis and may not be applied by shape.")
    return expected


# ---------------------------------------------------------------------------
# Streaming QP rotation source (zero monolithic host load / full-BZ unfold)
# ---------------------------------------------------------------------------


class QPRotationsSlabSource:
    """Lazy per-k ``U_mnk`` reader over ``SlabIO`` for :func:`write_qp_wfn_h5`.

    Avoids loading or unfolding the full ``(nk_full, nb_active, nb_active)``
    rotation tensor in host RAM.  Only the file-wedge rows named by
    ``kirr_to_kfull`` (mapped through ``star_tables`` when ``U_mnk`` is stored
    on the IBZ) are read on demand, one k-point at a time.
    """

    def __init__(
        self,
        rot_file: str,
        *,
        header: dict,
        kirr_to_kfull: np.ndarray,
    ) -> None:
        self.rot_file = os.fspath(rot_file)
        self.group = str(header.get("qp_rotations_group") or "").strip("/")
        u_shape = tuple(int(s) for s in header["U_shape"])
        if len(u_shape) != 3 or u_shape[1] != u_shape[2]:
            raise ValueError(
                f"QPRotationsSlabSource: invalid stored U_mnk shape {u_shape}."
            )
        kirr = np.asarray(kirr_to_kfull, dtype=np.int64)
        star = header.get("star_tables")
        src_rows = np.empty(kirr.shape[0], dtype=np.int64)
        conj_flags = np.zeros(kirr.shape[0], dtype=np.bool_)
        if star is None:
            src_rows[:] = kirr
        else:
            irr_idx_k, sym_idx_k, n_sym_spatial = star
            irr = np.asarray(irr_idx_k, dtype=np.int64)
            sidx = np.asarray(sym_idx_k, dtype=np.int64)
            n_sp = int(n_sym_spatial)
            for ik, kf in enumerate(kirr.tolist()):
                src_rows[ik] = int(irr[kf])
                conj_flags[ik] = bool(int(sidx[kf]) >= n_sp)
        if src_rows.size and (int(src_rows.min()) < 0 or int(src_rows.max()) >= u_shape[0]):
            raise ValueError(
                f"QPRotationsSlabSource: mapped source rows out of bounds for "
                f"stored U_mnk shape {u_shape}."
            )
        self.src_rows = src_rows
        self.conj_flags = conj_flags
        self.stored_shape = u_shape
        self.shape = (int(kirr.shape[0]), int(u_shape[1]), int(u_shape[2]))
        self.dtype = np.dtype(np.complex128)


# ---------------------------------------------------------------------------
# Full WFN.h5 with rotated ψ + replaced energies
# ---------------------------------------------------------------------------

#: Large-dataset alignment threshold (4 MiB Lustre stripe / O_DIRECT boundary).
_QP_WFN_ALIGN_LARGE_BYTES = 4 << 20
_QP_WFN_ALIGN_SMALL_BYTES = 4096

#: Largest ``max|U^H U - I|`` accepted for QP rotation matrices before commit.
QP_WFN_UNITARITY_TOL = 1.0e-10

#: Largest relative Frobenius norm residual ``| ||c_qp||^2 - ||c_dft||^2 | / max(1, ||c_dft||^2)``.
QP_WFN_NORM_TOL = 1.0e-10


def _admit_qp_rotation_panel_bytes(
    mesh, *, u_bytes_per_rank: float, slab_bytes_per_rank: float,
) -> int:
    """Admit 2D SUMMA ``panel_bytes <= 256 MiB`` through ``lxkit.memory.admit``."""
    from ffi import _services
    _services.ensure_on_path()
    from lxkit import memory
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES

    cap = int(PJRT_DOUBLE_BUF_BYTES)  # 256 MiB ceiling
    candidates_b = tuple(
        b for b in (cap, 128 << 20, 64 << 20, 32 << 20, 16 << 20, 8 << 20)
        if b <= cap
    )
    ranks = max(1, int(mesh.devices.size))
    room_val = float(memory.room()) if memory.run() else float("inf")
    if not np.isfinite(room_val) or room_val <= 0.0:
        room_val = float("inf")
    base = float(u_bytes_per_rank) + 2.0 * float(slab_bytes_per_rank)
    routes = tuple(
        (
            int(pb),
            memory.Price(
                operands=memory.Term(
                    fixed=base + float(pb),
                    source="QP rotation U_1k + active slab + SUMMA panels",
                ),
                ranks=ranks,
                label="qp_wfn.rotate",
            ),
        )
        for pb in candidates_b
    )
    chosen = memory.admit("qp_wfn.rotate", routes, room_val)
    return int(min(cap, max(8 << 20, int(chosen))))


def _fill_unitary_pad_diag_kernel(mesh, nb_active: int, nb_pad: int):
    """Set padded ``[nb_active:nb_pad, nb_active:nb_pad]`` block to ``I`` on ``P(None, 'x', 'y')``."""
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _build():
        px = int(mesh.shape["x"])
        py = int(mesh.shape["y"])
        ml = int(nb_pad) // px
        nl = int(nb_pad) // py
        nb_a = int(nb_active)
        face_sh = NamedSharding(mesh, P(None, "x", "y"))

        def _local(arr):
            ix = jax.lax.axis_index("x")
            iy = jax.lax.axis_index("y")
            rows = ix * ml + jnp.arange(ml, dtype=jnp.int32)[:, None]
            cols = iy * nl + jnp.arange(nl, dtype=jnp.int32)[None, :]
            in_log = (rows < nb_a) & (cols < nb_a)
            pad_diag = (rows >= nb_a) & (rows == cols)
            out = jnp.where(
                in_log,
                arr[0].astype(jnp.complex128),
                jnp.where(pad_diag, jnp.complex128(1.0), jnp.complex128(0.0)),
            )
            return out[None, :, :]

        sm = shard_map(
            _local,
            mesh=mesh,
            in_specs=(P(None, "x", "y"),),
            out_specs=P(None, "x", "y"),
            check_vma=False,
        )
        return jax.jit(sm, out_shardings=face_sh)

    return _cached_qp_kernel(
        ("fill_unitary_pad", _qp_mesh_key(mesh), int(nb_active), int(nb_pad)),
        _build,
    )


def _pad_and_fill_unitary_1k_kernel(mesh, nb_in: int, nb_active: int, nb_pad: int):
    """Pad a 2D-sharded ``(1, nb_in, nb_in)`` unitary matrix to ``(1, nb_pad, nb_pad)``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _build():
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        pad_n = int(nb_pad) - int(nb_in)
        fill_fn = _fill_unitary_pad_diag_kernel(mesh, nb_active, nb_pad)

        @functools.partial(jax.jit, out_shardings=face_sh)
        def _pad_and_fill(arr):
            if pad_n > 0:
                arr = jnp.pad(arr, ((0, 0), (0, pad_n), (0, pad_n)))
            arr = jax.lax.with_sharding_constraint(arr.astype(jnp.complex128), face_sh)
            return fill_fn(arr)

        return _pad_and_fill

    return _cached_qp_kernel(
        ("pad_unitary_1k", _qp_mesh_key(mesh), int(nb_in), int(nb_active), int(nb_pad)),
        _build,
    )


def _unitarity_check_2d_kernel(mesh, nb_pad: int, panel_bytes: int):
    """Return ``(all_finite, max|U^H U - I|)`` on ``P(None, 'x', 'y')`` via ``panel_matmul``."""
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import panel_matmul

    def _build():
        px = int(mesh.shape["x"])
        py = int(mesh.shape["y"])
        ml = int(nb_pad) // px
        nl = int(nb_pad) // py
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        rep_sh = NamedSharding(mesh, P())

        def _err_local(gram):
            ix = jax.lax.axis_index("x")
            iy = jax.lax.axis_index("y")
            rows = ix * ml + jnp.arange(ml, dtype=jnp.int32)[:, None]
            cols = iy * nl + jnp.arange(nl, dtype=jnp.int32)[None, :]
            eye = jnp.where(rows == cols, jnp.complex128(1.0), jnp.complex128(0.0))
            local_max = jnp.max(jnp.abs(gram[0] - eye))
            return jax.lax.pmax(local_max, ("x", "y"))

        err_sm = shard_map(
            _err_local,
            mesh=mesh,
            in_specs=(P(None, "x", "y"),),
            out_specs=P(),
            check_vma=False,
        )

        @functools.partial(jax.jit, out_shardings=(rep_sh, rep_sh))
        def _check(u_1k):
            u_1k = jax.lax.with_sharding_constraint(u_1k.astype(jnp.complex128), face_sh)
            fin = jnp.all(jnp.isfinite(u_1k))
            gram = panel_matmul(u_1k, u_1k, mesh=mesh, panel_bytes=int(panel_bytes), transa="C")
            return fin, err_sm(gram)

        return _check

    return _cached_qp_kernel(
        ("unitarity_2d", _qp_mesh_key(mesh), int(nb_pad), int(panel_bytes)),
        _build,
    )


def _apply_gauge_2d_kernel(mesh, nb_pad: int, panel_bytes: int):
    """Compute ``D_1k @ U_1k`` on ``P(None, 'x', 'y')`` via ``panel_matmul``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import panel_matmul

    def _build():
        face_sh = NamedSharding(mesh, P(None, "x", "y"))

        @functools.partial(jax.jit, out_shardings=face_sh)
        def _mul(d_1k, u_1k):
            d_1k = jax.lax.with_sharding_constraint(d_1k.astype(jnp.complex128), face_sh)
            u_1k = jax.lax.with_sharding_constraint(u_1k.astype(jnp.complex128), face_sh)
            return panel_matmul(d_1k, u_1k, mesh=mesh, panel_bytes=int(panel_bytes))

        return _mul

    return _cached_qp_kernel(
        ("apply_gauge_2d", _qp_mesh_key(mesh), int(nb_pad), int(panel_bytes)),
        _build,
    )


def _sync_sibling_schema_xml(source_wfn_path: str | None, output_path: str) -> None:
    """Rank-0 atomic copy of sibling ``data-file-schema.xml`` if absent in output dir."""
    import shutil
    from common.collectives import _reserve_staging_path, _unlink_if_present

    if not source_wfn_path:
        return
    src_dir = os.path.dirname(os.path.realpath(os.path.abspath(source_wfn_path)))
    dst_dir = os.path.dirname(os.path.realpath(os.path.abspath(output_path)))
    if not src_dir or not dst_dir or src_dir == dst_dir:
        return
    src_xml = os.path.join(src_dir, "data-file-schema.xml")
    dst_xml = os.path.join(dst_dir, "data-file-schema.xml")
    if not os.path.isfile(src_xml) or os.path.exists(dst_xml):
        return
    tmp = _reserve_staging_path(dst_xml)
    try:
        shutil.copy2(src_xml, tmp)
        os.replace(tmp, dst_xml)
        tmp = None
    finally:
        if tmp is not None:
            _unlink_if_present(tmp)


def _prepare_wfn_staging_file(
    staging_path: str,
    wfn,
    *,
    nbands: int,
    energies_ry: np.ndarray,
    occupations: np.ndarray | None,
    mesh,
) -> np.ndarray:
    """COLLECTIVE: create 4 MiB-aligned staging ``WFN.h5`` with ``COMMIT_STATE=0`` & ``early_alloc`` ``wfns/coeffs``.

    Copies ``mf_header`` and ``wfns/gvecs`` verbatim from ``wfn.path`` on rank 0
    (preserving ``cell_symmetry``, ``gspace/components``, metallic ``occ``/``ifmin``/``ifmax``,
    and exact BGW dtypes), mutating only ``el`` (and ``occ``/``ifmin``/``ifmax``
    when updated occupations are supplied, plus ``mnband`` for complete WFNs).
    Does NOT stamp ``QP_WFN_ATTR`` or ``COMMIT_STATE = 1``; those land strictly
    AFTER ``wfns/coeffs`` completes and fsyncs.
    """
    from common.collectives import rank0_transaction
    from .commit_state import create_aligned_h5, prestripe_new_file, set_commit_state
    from .hdf5_owner import STACK_H5PY, open_scope
    from ._slab_io_contig import create_early_alloc_dataset_on_h5
    from .wfn_writer import compute_ifmin_ifmax_from_occ, wfn_header_tables

    nk = int(wfn.nkpts)
    nspin = int(getattr(wfn, "nspin", 1))
    nspinor = int(getattr(wfn, "nspinor", 1))
    ngk = np.asarray(wfn.ngk_valid(k="ibz"), dtype=np.int32)
    ngktot = int(np.sum(ngk, dtype=np.int64))
    expected_bytes = int(nbands) * nspinor * ngktot * 16
    align_bytes = (
        _QP_WFN_ALIGN_LARGE_BYTES
        if expected_bytes >= _QP_WFN_ALIGN_LARGE_BYTES
        else _QP_WFN_ALIGN_SMALL_BYTES
    )
    source_path = getattr(wfn, "path", None)
    energies_arr = np.asarray(energies_ry, dtype=np.float64)
    occ_3d = None
    if occupations is not None:
        occ_arr = np.asarray(occupations, dtype=np.float64)
        if occ_arr.ndim == 2 and nspin == 1:
            occ_arr = occ_arr[None, ...]
        occ_3d = occ_arr

    def _create_on_rank0() -> None:
        prestripe_new_file(staging_path, expected_bytes=expected_bytes)
        with open_scope(staging_path, STACK_H5PY, "w", where="qp_wfn.create_header"), \
                create_aligned_h5(staging_path, align_bytes=align_bytes) as dst_h5:
            set_commit_state(dst_h5, False)
            copied_verbatim = False
            if source_path and os.path.isfile(source_path):
                with open_h5_settled(source_path, "r") as src_h5:
                    assert_committed(src_h5, path=source_path)
                    if "mf_header" in src_h5 and "wfns/gvecs" in src_h5:
                        src_h5.copy("mf_header", dst_h5, name="mf_header")
                        wfns_grp = dst_h5.require_group("wfns")
                        src_h5.copy("wfns/gvecs", wfns_grp, name="gvecs")
                        copied_verbatim = True
            if copied_verbatim:
                kp_grp = dst_h5["mf_header/kpoints"]
                src_nb = int(np.asarray(kp_grp["mnband"]))
                if src_nb != int(nbands):
                    if "mnband" in kp_grp:
                        del kp_grp["mnband"]
                    kp_grp.create_dataset("mnband", data=np.int32(nbands))
                    el_new = np.zeros((nspin, nk, int(nbands)), dtype=np.float64)
                    el_new[0] = energies_arr
                    del kp_grp["el"]
                    kp_grp.create_dataset("el", data=el_new, dtype=np.float64)
                    if occ_3d is not None:
                        del kp_grp["occ"]
                        kp_grp.create_dataset("occ", data=occ_3d, dtype=np.float64)
                        imn, imx = compute_ifmin_ifmax_from_occ(occ_3d)
                        del kp_grp["ifmin"]
                        del kp_grp["ifmax"]
                        kp_grp.create_dataset("ifmin", data=imn, dtype=np.int32)
                        kp_grp.create_dataset("ifmax", data=imx, dtype=np.int32)
                else:
                    kp_grp["el"][0] = energies_arr
                    if occ_3d is not None:
                        kp_grp["occ"][...] = occ_3d
                        imn, imx = compute_ifmin_ifmax_from_occ(occ_3d)
                        kp_grp["ifmin"][...] = imn
                        kp_grp["ifmax"][...] = imx
            else:
                gvecs_ibz = wfn.gvecs(k="ibz")
                gvecs = np.concatenate(
                    [gvecs_ibz[ik, :int(ngk[ik])] for ik in range(nk)],
                    axis=0).astype(np.int32)
                tables = wfn_header_tables(
                    wfn,
                    kpoints=np.asarray(wfn.kpoints, dtype=np.float64),
                    weights=np.asarray(wfn.kweights, dtype=np.float64),
                    kgrid=tuple(int(x) for x in wfn.kgrid),
                    nbands=int(nbands), ngk=ngk, occupations=occupations,
                    nosym=False,
                    shift=tuple(float(x) for x in wfn.shift),
                )
                tables["mf_header/kpoints/el"][0] = energies_arr
                for name, value in tables.items():
                    dst_h5.create_dataset(name, data=value)
                dst_h5.create_dataset("wfns/gvecs", data=gvecs)
            create_early_alloc_dataset_on_h5(
                dst_h5,
                "wfns/coeffs",
                shape=(int(nbands), nspinor, ngktot, 2),
                dtype=np.float64,
                reuse_matching=False,
            )
            dst_h5.flush()

    rank0_transaction(
        staging_path, stage="qp_wfn.create_header", write=_create_on_rank0,
    )
    return ngk


def _commit_wfn_staging_file(staging_path: str, *, stamps: dict) -> None:
    """COLLECTIVE: stamp QP/complete root attrs and ``COMMIT_STATE=1`` AFTER coeffs land."""
    from common.collectives import barrier, rank0_transaction
    from .commit_state import set_commit_state
    from .hdf5_owner import STACK_H5PY, open_scope

    barrier("qp_wfn.pre_commit")

    def _stamp_and_commit() -> None:
        with open_scope(staging_path, STACK_H5PY, "a", where="qp_wfn.commit"), \
                open_h5_settled(staging_path, "a") as dst_h5:
            for key, value in stamps.items():
                dst_h5.attrs[key] = value
            set_commit_state(dst_h5, True)

    rank0_transaction(
        staging_path, stage="qp_wfn.commit", write=_stamp_and_commit,
    )


def _copy_inactive_band_strips(
    src_path: str,
    dst_path: str,
    *,
    mesh,
    band_ranges: Sequence[tuple[int, int]],
    nbands: int,
    nspinor: int,
    ngktot: int,
) -> None:
    """Copy unmodified inactive bands in ``<= 256 MiB`` contiguous strips (zero GPU bounce)."""
    from common.collectives import agree_io_error, mesh_is_emulated, process_rank_world
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES
    from .slab_io import SlabIO

    ranges = [(int(a), int(b)) for a, b in band_ranges if int(b) > int(a)]
    if not ranges or ngktot <= 0:
        return

    strip_cap = int(PJRT_DOUBLE_BUF_BYTES)  # 256 MiB
    coeffs_spec = {"wfns/coeffs": ((int(nbands), int(nspinor), int(ngktot), 2), np.float64)}
    src_c = SlabIO.open_contig_local(
        src_path, coeffs_spec, mode="r", mesh=mesh, require_committed=True,
    )
    dst_c = SlabIO.open_contig_local(
        dst_path, coeffs_spec, mode="a", mesh=mesh, require_committed=False,
    )
    if src_c is not None and dst_c is not None:
        rank, world = (0, 1) if mesh_is_emulated(mesh) else process_rank_world()
        band_bytes = max(1, int(nspinor) * int(ngktot) * 16)
        tasks: list[tuple[int, int, int, int]] = []
        if band_bytes <= strip_cap:
            b_step = max(1, strip_cap // band_bytes)
            for b_lo, b_hi in ranges:
                for b0 in range(b_lo, b_hi, b_step):
                    tasks.append((b0, min(b_hi, b0 + b_step), 0, int(ngktot)))
        else:
            g_step = max(1, strip_cap // max(1, int(nspinor) * 16))
            for b_lo, b_hi in ranges:
                for b0 in range(b_lo, b_hi):
                    for g0 in range(0, int(ngktot), g_step):
                        tasks.append((b0, b0 + 1, g0, min(int(ngktot), g0 + g_step)))
        copy_err: BaseException | None = None
        try:
            for idx, (b0, b1, g0, g1) in enumerate(tasks):
                if idx % world != rank:
                    continue
                buf = src_c.read_block(
                    "wfns/coeffs",
                    offset=(b0, 0, g0, 0),
                    shape=(b1 - b0, int(nspinor), g1 - g0, 2),
                    dontneed=True,
                )
                if not np.isfinite(buf).all():
                    raise ValueError(
                        f"GATE qp_wfn_finite: non-finite inactive band coefficient in "
                        f"{src_path} bands [{b0}, {b1}), G [{g0}, {g1})."
                    )
                dst_c.write_block("wfns/coeffs", offset=(b0, 0, g0, 0), arr=buf)
            # Flush every rank's dirty written ranges to storage BEFORE rank-0 fsync
            # so non-zero ranks' OST extents are durable and ENOSPC/EDQUOT/EIO is caught.
            dst_c.flush_writes(evict=True)
        except BaseException as exc:  # noqa: BLE001
            copy_err = exc
        finally:
            src_c.close(agree=False, suppress_error=True)
        try:
            agree_io_error(copy_err, path=dst_path, stage="qp_wfn.copy_inactive_bands")
        except BaseException:
            dst_c.close(agree=False, suppress_error=True)
            raise
        if rank == 0:
            try:
                dst_c.fsync()
            except BaseException as exc:  # noqa: BLE001
                dst_c.record_io_error(exc)
        dst_c.close(agree=True, stage="qp_wfn.copy_inactive_bands.fsync")
        return

    # Fallback when source WFN.h5 is chunked/compressed: stream via SlabIO.
    if src_c is not None:
        src_c.close(agree=False, suppress_error=True)
    if dst_c is not None:
        dst_c.close(agree=False, suppress_error=True)
    from jax.sharding import PartitionSpec as P

    axes = tuple(mesh.axis_names)
    p = max(1, int(mesh.devices.size))
    spec = P(None, None, axes, None)
    with SlabIO(src_path, mode="r", mesh=mesh) as src_io, SlabIO.open_contig_writer(
        dst_path,
        {"wfns/coeffs": ((int(nbands), int(nspinor), int(ngktot), 2), np.float64)},
        mesh=mesh, mode="a", reuse_matching=True,
        commit_on_close=False, require_committed=False,
    ) as dst_w:
        use_contig_w = bool(getattr(dst_w, "d2h_done_on_submit", False))
        for b_lo, b_hi in ranges:
            nb_seg = b_hi - b_lo
            col_bytes = max(1, nb_seg * int(nspinor) * 16)
            w_loc = max(1, strip_cap // col_bytes)
            w_glob = p * w_loc
            for g0 in range(0, int(ngktot), w_glob):
                w = min(w_glob, int(ngktot) - g0)
                w_pad = max(p, -(-w // p) * p)
                slab = src_io.read_slab(
                    "wfns/coeffs",
                    shape=(nb_seg, int(nspinor), w_pad, 2),
                    offset=(b_lo, 0, g0, 0),
                    valid_shape=(nb_seg, int(nspinor), w, 2),
                    partition_spec=spec,
                    dtype=np.float64,
                )
                dst_w.write_slab(
                    "wfns/coeffs",
                    slab,
                    offset=(b_lo, 0, g0, 0),
                    valid_shape=(nb_seg, int(nspinor), w, 2),
                    require_finite=True,
                    async_contig=use_contig_w,
                    delete=True,
                )


def write_qp_wfn_h5(
    output_path: str,
    wfn,                                    # WfnLoader (also the header's `crystal`)
    U_kmn,                                  # (nk, nb_active, nb_active) or QPRotationsSlabSource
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
    """COLLECTIVE over ``mesh``: atomically write and validate a BGW ``WFN_qp.h5``.

    For each file-wedge k, on the active bands ``[band_start, band_stop)``::

        c_qp[n, s, G] = Σ_m U[k, m, n] · c_dft[m, s, G]
        E[n]          = enk_active_qp_ry[k, n - band_start]

    Enforces:
    * ``GATE qp_wfn_nspin`` (refuses ``nspin != 1``);
    * ``GATE qp_wfn_inplace_overwrite`` (refuses ``realpath(out) == realpath(src)``);
    * ``GATE qp_wfn_finite`` / ``GATE qp_wfn_unitarity`` / ``GATE qp_wfn_norm``
      on device before commit;
    * Verbatim ``mf_header`` & ``wfns/gvecs`` copy (preserving ``cell_symmetry``,
      ``gspace/components``, and metallic ``occ``/``ifmin``/``ifmax`` by default);
    * 4 MiB-aligned contiguous ``early_alloc`` ``wfns/coeffs``, zero-GPU-bounce
      ``<= 256 MiB`` inactive band copy, and double-buffered ``open_prefetch`` +
      2D-sharded ``panel_matmul`` + async POSIX ``write_slab(..., delete=True)``
      for active bands (supporting arbitrary ``nb_active`` including ``nb_active % px != 0``);
    * ``COMMIT_STATE = 1`` and ``QP_WFN_ATTR`` stamped strictly AFTER ``wfns/coeffs``
      completes, validated by :func:`validate_qp_wfn_h5` BEFORE atomic ``os.replace``.
    """
    nspin = int(getattr(wfn, "nspin", 1))
    if nspin != 1:
        raise ValueError(
            f"GATE qp_wfn_nspin: write_qp_wfn_h5 supports only nspin=1 "
            f"(spin-unpolarized or two-component SOC), got nspin={nspin}."
        )
    source_path = getattr(wfn, "path", None)
    if source_path and os.path.realpath(os.path.abspath(os.fspath(output_path))) == os.path.realpath(
        os.path.abspath(os.fspath(source_path))
    ):
        raise ValueError(
            f"GATE qp_wfn_inplace_overwrite: output_path {output_path!r} resolves "
            f"to the same file as source WFN {source_path!r}; refusing to overwrite "
            "the source WFN in place."
        )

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
    if nb_active <= 0 or band_start < 0 or band_stop > nbands:
        raise ValueError(
            f"write_qp_wfn_h5: invalid active band range [{band_start}, {band_stop}) "
            f"for nbands={nbands}."
        )
    if tuple(int(s) for s in U_kmn.shape) != (nk, nb_active, nb_active):
        raise ValueError(
            f"write_qp_wfn_h5: U shape {U_kmn.shape} inconsistent with "
            f"(nk={nk}, nb_active={nb_active}).")
    enk_active_arr = np.asarray(enk_active_qp_ry, dtype=np.float64)
    if enk_active_arr.shape != (nk, nb_active):
        raise ValueError(
            f"write_qp_wfn_h5: enk_active_qp_ry shape "
            f"{enk_active_arr.shape} inconsistent with "
            f"(nk={nk}, nb_active={nb_active}).")
    if not np.all(np.isfinite(enk_active_arr)):
        raise ValueError(
            "GATE qp_wfn_finite: enk_active_qp_ry contains non-finite values."
        )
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
        if not np.all(np.isfinite(base)):
            raise ValueError(
                "GATE qp_wfn_finite: enk_full_base_ry contains non-finite values."
            )
        enk_full_ry = base.copy()
    enk_full_ry[:, band_start:band_stop] = enk_active_arr
    if not np.all(np.isfinite(enk_full_ry)):
        raise ValueError(
            "GATE qp_wfn_finite: assembled final energies contain non-finite values."
        )

    from common import timing
    from common.collectives import collective_atomic_file_transaction, rank0_transaction
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME,
        wfn_fingerprint_collective,
    )

    resolved_source = os.path.abspath(os.fspath(source_path)) if source_path else ""
    source_fp_attrs: dict[str, str] = {}
    source_fp: str | None = None
    if source_path:
        source_fp = _require_wfn_fingerprint(
            wfn_fingerprint_collective(wfn, mesh=mesh),
            where="write_qp_wfn_h5 source WFN fingerprint",
        )
        source_fp_attrs = {
            QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR: WFN_FINGERPRINT_SCHEME,
            QP_ROT_WFN_FINGERPRINT_ATTR: source_fp,
        }

    stamps = {
        QP_WFN_ATTR: QP_WFN_SCHEME,
        "qp_wfn_band_start": int(band_start),
        "qp_wfn_band_stop": int(band_stop),
        "qp_wfn_source": resolved_source,
        **source_fp_attrs,
        **provenance,
        **occupation_provenance,
    }

    has_xy = "x" in getattr(mesh, "axis_names", ()) and "y" in getattr(mesh, "axis_names", ())
    px = int(mesh.shape["x"]) if has_xy else 1
    py = int(mesh.shape["y"]) if has_xy else 1
    use_2d = bool(has_xy and px == py and px > 1)
    p_dev = max(1, int(mesh.devices.size))
    nb_pad = (
        int(-(-nb_active // p_dev) * p_dev) if use_2d else int(nb_active)
    )
    nspinor = int(wfn.nspinor)
    ngk = np.asarray(wfn.ngk_valid(k="ibz"), dtype=np.int32)
    ngktot = int(np.sum(ngk, dtype=np.int64))
    kpt_starts = np.asarray(wfn.kpt_starts, dtype=np.int64)

    panel_bytes = (
        _admit_qp_rotation_panel_bytes(
            mesh,
            u_bytes_per_rank=float(nb_pad * nb_pad * 16) / float(p_dev),
            slab_bytes_per_rank=min(
                float(256 << 20),
                float(nb_pad * nspinor * max(1, int(np.max(ngk))) * 16) / float(p_dev),
            ),
        )
        if use_2d else 0
    )

    # U is in the gauge of the canonical unfolded ψ; on a TR-orphan row that
    # is not the stored ψ, compute 2D-sharded D_1k and apply inside the per-k loop.
    gauge = _orphan_row_gauge(
        wfn, mesh=mesh, band_start=int(band_start), band_stop=int(band_stop),
        nb_pad=nb_pad, panel_bytes=panel_bytes,
    )

    def _write_staging(staging_path: str) -> None:
        _prepare_wfn_staging_file(
            staging_path, wfn, nbands=nbands, energies_ry=enk_full_ry,
            occupations=occupations, mesh=mesh,
        )
        _copy_inactive_band_strips(
            wfn.path, staging_path, mesh=mesh,
            band_ranges=((0, int(band_start)), (int(band_stop), nbands)),
            nbands=nbands, nspinor=nspinor, ngktot=ngktot,
        )
        _write_rotated_active_coefficients(
            wfn.path, staging_path, mesh=mesh, U_kmn=U_kmn, gauge=gauge,
            band_start=int(band_start), band_stop=int(band_stop),
            nbands=nbands, nb_pad=nb_pad, nspinor=nspinor,
            ngk=ngk, kpt_starts=kpt_starts, panel_bytes=panel_bytes,
        )
        _commit_wfn_staging_file(staging_path, stamps=stamps)

    def _validate_staging(staging_path: str) -> None:
        validate_qp_wfn_h5(
            staging_path,
            wfn=wfn,
            expected_energies_ry=enk_full_ry,
            band_start=int(band_start),
            band_stop=int(band_stop),
            occupations_kn=occupations,
            occupation_state=occupation_state,
            expected_source_fingerprint=source_fp,
        )

    try:
        with timing.section("qp_wfn.write"):
            collective_atomic_file_transaction(
                output_path,
                stage="qp_wfn_h5_write",
                write=_write_staging,
                validate_file=_validate_staging,
            )
            rank0_transaction(
                output_path,
                stage="qp_wfn.sync_schema_xml",
                write=lambda: _sync_sibling_schema_xml(source_path, output_path),
            )
    finally:
        for d_arr in gauge.values():
            if hasattr(d_arr, "delete") and not getattr(d_arr, "is_deleted", lambda: True)():
                d_arr.delete()


def _write_source_header(output_path, wfn, *, nbands, energies_ry,
                         occupations, stamps, mesh) -> np.ndarray:
    """COLLECTIVE: a new ``WFN.h5`` holding ``wfn``'s header, k-set and G-lists.

    Copies ``mf_header`` and ``wfns/gvecs`` verbatim from ``wfn.path`` on rank 0
    when present (falling back to :func:`file_io.wfn_writer.wfn_header_tables`),
    pre-allocating ``wfns/coeffs`` with 4 MiB alignment and ``ALLOC_TIME_EARLY``.
    """
    ngk = _prepare_wfn_staging_file(
        output_path, wfn, nbands=int(nbands), energies_ry=energies_ry,
        occupations=occupations, mesh=mesh,
    )
    if stamps:
        _commit_wfn_staging_file(output_path, stamps=stamps)
    return ngk


#: Root attribute naming a WFN whose band set is the complete G-sphere basis.
COMPLETE_WFN_ATTR = "lorrax_complete_basis_wfn"


def write_complete_wfn_h5(output_path: str, wfn, energies_ry: np.ndarray,
                          local_coefficients: dict, *, mesh,
                          stamps: dict) -> None:
    """COLLECTIVE over ``mesh``: a ``WFN.h5`` on ``wfn``'s header with new bands."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import timing
    from common.collectives import (
        collective_atomic_file_transaction,
        device_put_process_local,
        psum_replicate,
    )
    from .slab_io import SlabIO

    nk = int(wfn.nkpts)
    nspinor = int(wfn.nspinor)
    energies_ry = np.asarray(energies_ry, dtype=np.float64)
    if energies_ry.ndim != 2 or energies_ry.shape[0] != nk:
        raise ValueError(
            f"write_complete_wfn_h5: energies shape {energies_ry.shape} is "
            f"not (nk={nk}, nbands).")
    nbands = int(energies_ry.shape[1])
    source_occ = np.asarray(wfn.occs, dtype=np.float64)
    keep = min(nbands, int(source_occ.shape[-1]))
    if np.any(source_occ[..., keep:] != 0.0):
        raise ValueError(
            f"write_complete_wfn_h5: {nbands} bands would drop occupied "
            f"source bands (occupation beyond band {keep}).")
    occupations = np.zeros(source_occ.shape[:-1] + (nbands,), np.float64)
    occupations[..., :keep] = source_occ[..., :keep]
    full_stamps = {**stamps, COMPLETE_WFN_ATTR: nbands}

    def _write_complete(staging_path: str) -> None:
        ngk = _prepare_wfn_staging_file(
            staging_path, wfn, nbands=nbands, energies_ry=energies_ry,
            occupations=occupations, mesh=mesh,
        )
        kpt_starts = np.asarray(wfn.kpt_starts, dtype=np.int64)
        _, width = _coefficient_window(mesh, nbands=nbands, nspinor=nspinor,
                                       ngkmax=int(np.max(ngk)), nb_active=0,
                                       nk=1)
        sharding = NamedSharding(
            mesh, P(None, None, tuple(mesh.axis_names), None))
        ngktot = int(np.sum(ngk, dtype=np.int64))
        with SlabIO.open_contig_writer(
            staging_path,
            {"wfns/coeffs": ((nbands, nspinor, ngktot, 2), np.float64)},
            mesh=mesh, mode="a", reuse_matching=True,
            commit_on_close=False, require_committed=False,
        ) as dst:
            use_contig_w = bool(getattr(dst, "d2h_done_on_submit", False))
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
                        valid_shape=(nbands, nspinor, w, 2),
                        require_finite=True,
                        async_contig=use_contig_w,
                        delete=True,
                    )
        _commit_wfn_staging_file(staging_path, stamps=full_stamps)

    def _validate_complete(staging_path: str) -> None:
        with open_h5_settled(staging_path, "r") as h5:
            assert_committed(h5, path=staging_path)
            if "wfns/coeffs" not in h5 or int(h5["wfns/coeffs"].shape[0]) != nbands:
                raise ValueError("write_complete_wfn_h5: closed staging file incomplete.")

    with timing.section("complete_wfn.write"):
        collective_atomic_file_transaction(
            output_path,
            stage="complete_wfn_h5_write",
            write=_write_complete,
            validate_file=_validate_complete,
        )


def _qp_rotation_2d_kernel(
    mesh, nb_pad: int, nspinor: int, width: int, panel_bytes: int,
):
    """Rotate active band slab ``(nb_pad, ns, width, 2)`` ``P(('x','y'), None, None, None)`` via 2D SUMMA."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import panel_matmul

    def _build():
        axes = tuple(mesh.axis_names)
        slab_sh = NamedSharding(mesh, P(axes, None, None, None))
        c3_sh = NamedSharding(mesh, P(axes, None, None))
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        rep_sh = NamedSharding(mesh, P())
        nb_p = int(nb_pad)
        ns_i = int(nspinor)
        w_i = int(width)
        pb_i = int(panel_bytes)

        @functools.partial(
            jax.jit,
            donate_argnums=(1,),
            out_shardings=(slab_sh, rep_sh, rep_sh, rep_sh, rep_sh),
        )
        def _rotate_2d(u_1k, slab):
            u_1k = jax.lax.with_sharding_constraint(u_1k.astype(jnp.complex128), face_sh)
            in_fin = jnp.all(jnp.isfinite(slab))
            c_in = jax.lax.complex(slab[..., 0], slab[..., 1])
            in_norm2 = jnp.sum(jnp.abs(c_in) ** 2)
            c_2d = jax.lax.with_sharding_constraint(
                jnp.transpose(c_in, (0, 2, 1)).reshape((1, nb_p, w_i * ns_i)),
                face_sh,
            )
            rot_2d = panel_matmul(u_1k, c_2d, mesh=mesh, panel_bytes=pb_i, transa="T")
            rot_3d = jax.lax.with_sharding_constraint(
                jnp.transpose(rot_2d.reshape((nb_p, w_i, ns_i)), (0, 2, 1)),
                c3_sh,
            )
            out_slab = jnp.stack([rot_3d.real, rot_3d.imag], axis=-1)
            out_fin = jnp.all(jnp.isfinite(out_slab))
            out_norm2 = jnp.sum(jnp.abs(rot_3d) ** 2)
            return out_slab, in_fin, out_fin, in_norm2, out_norm2

        return _rotate_2d

    return _cached_qp_kernel(
        ("qp_rot_2d", _qp_mesh_key(mesh), int(nb_pad), int(nspinor), int(width), int(panel_bytes)),
        _build,
    )


def _qp_rotation_1dev_kernel(mesh):
    """Direct per-k active-band rotation on a 1-device or small-tile layout (zero ``jnp.where``)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _build():
        axes = tuple(mesh.axis_names)
        slab_sh = NamedSharding(mesh, P(None, None, axes, None))
        rep_sh = NamedSharding(mesh, P())

        @functools.partial(
            jax.jit,
            donate_argnums=(1,),
            out_shardings=(slab_sh, rep_sh, rep_sh, rep_sh, rep_sh),
        )
        def _rotate_1k(u_mat, slab):
            in_fin = jnp.all(jnp.isfinite(slab))
            c_in = jax.lax.complex(slab[..., 0], slab[..., 1])
            in_norm2 = jnp.sum(jnp.abs(c_in) ** 2)
            rot = jnp.einsum("mn,msg->nsg", u_mat, c_in)
            out_slab = jnp.stack([rot.real, rot.imag], axis=-1)
            out_fin = jnp.all(jnp.isfinite(out_slab))
            out_norm2 = jnp.sum(jnp.abs(rot) ** 2)
            return out_slab, in_fin, out_fin, in_norm2, out_norm2

        return _rotate_1k

    return _cached_qp_kernel(("qp_rot_1dev", _qp_mesh_key(mesh)), _build)


def _qp_rotation_tile_accum_kernel(mesh):
    """Accumulate ``out_c += u_tile^T @ c_in_tile`` for ``<= 128 MiB`` blocked ``(m_blk, n_blk)`` tiles."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _build():
        axes = tuple(mesh.axis_names)
        c_sh = NamedSharding(mesh, P(None, None, axes))

        @functools.partial(jax.jit, donate_argnums=(0,), out_shardings=c_sh)
        def _accum(acc, u_tile, c_tile):
            return acc + jnp.einsum("mn,msg->nsg", u_tile, c_tile)

        return _accum

    return _cached_qp_kernel(("qp_rot_tile_accum", _qp_mesh_key(mesh)), _build)


def _host_u_to_2d_face(u_host_k: np.ndarray, *, mesh, nb_active: int, nb_pad: int):
    """Place one host ``(nb_active, nb_active)`` matrix directly onto ``P(None, 'x', 'y')`` (zero replication)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import put_local_device_shards

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    idx_map = face_sh.devices_indices_map((1, int(nb_pad), int(nb_pad)))
    local_shards = []
    for dev in mesh.local_devices:
        sl = idx_map[dev]
        r0 = 0 if sl[1].start is None else int(sl[1].start)
        r1 = int(nb_pad) if sl[1].stop is None else int(sl[1].stop)
        c0 = 0 if sl[2].start is None else int(sl[2].start)
        c1 = int(nb_pad) if sl[2].stop is None else int(sl[2].stop)
        tile = np.zeros((1, r1 - r0, c1 - c0), dtype=np.complex128)
        vr1 = min(r1, int(nb_active))
        vc1 = min(c1, int(nb_active))
        if vr1 > r0 and vc1 > c0:
            tile[0, :vr1 - r0, :vc1 - c0] = u_host_k[r0:vr1, c0:vc1]
        d_lo = max(int(nb_active), r0, c0)
        d_hi = min(int(nb_pad), r1, c1)
        if d_hi > d_lo:
            idx = np.arange(d_lo, d_hi)
            tile[0, idx - r0, idx - c0] = 1.0 + 0.0j
        local_shards.append((dev, tile))
    return put_local_device_shards((1, int(nb_pad), int(nb_pad)), face_sh, local_shards)


def _check_unitarity_host_or_blocked(
    u_host_k: np.ndarray, *, ik: int, blk_bytes: int = 128 << 20,
) -> None:
    """Verify finiteness and ``max|U^H U - I| <= 1e-10`` in ``<= blk_bytes`` tiles (no huge copy)."""
    nb = int(u_host_k.shape[0])
    if not np.all(np.isfinite(u_host_k)):
        raise ValueError(
            f"GATE qp_wfn_finite: U_kmn at k={ik} contains non-finite values."
        )
    blk = max(1, min(nb, int(np.sqrt(max(1, blk_bytes // 16)))))
    worst = 0.0
    for i0 in range(0, nb, blk):
        i1 = min(nb, i0 + blk)
        ui_h = np.conj(u_host_k[:, i0:i1]).T  # (bi, nb)
        for j0 in range(i0, nb, blk):
            j1 = min(nb, j0 + blk)
            gram = ui_h @ u_host_k[:, j0:j1]
            if i0 == j0:
                gram[np.arange(i1 - i0), np.arange(i1 - i0)] -= 1.0
            val = float(np.max(np.abs(gram))) if gram.size else 0.0
            if val > worst:
                worst = val
    if worst > QP_WFN_UNITARITY_TOL:
        raise ValueError(
            f"GATE qp_wfn_unitarity: U_kmn at k={ik} is not unitary "
            f"(max|U^H U - I| = {worst:.3e} > {QP_WFN_UNITARITY_TOL:.0e})."
        )


def _write_rotated_active_coefficients(
    src_path: str,
    dst_path: str,
    *,
    mesh,
    U_kmn,
    gauge: dict,
    band_start: int,
    band_stop: int,
    nbands: int,
    nb_pad: int,
    nspinor: int,
    ngk: np.ndarray,
    kpt_starts: np.ndarray,
    panel_bytes: int,
) -> None:
    """Stream active bands ``[band_start, band_stop)`` with ``open_prefetch`` + ``write_slab(async_contig=True, delete=True)``."""
    import contextlib
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local, device_put_process_local_cached
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, TILE_BYTES
    from .slab_io import SlabIO

    nk = int(ngk.shape[0])
    nb_active = int(band_stop) - int(band_start)
    ngktot = int(np.sum(ngk, dtype=np.int64))
    ngkmax = int(np.max(ngk)) if nk > 0 else 0
    if nk == 0 or nb_active == 0 or ngktot == 0:
        return

    has_xy = "x" in getattr(mesh, "axis_names", ()) and "y" in getattr(mesh, "axis_names", ())
    px = int(mesh.shape["x"]) if has_xy else 1
    py = int(mesh.shape["y"]) if has_xy else 1
    p_dev = max(1, int(mesh.devices.size))
    use_2d = bool(has_xy and px == py and px > 1)
    is_slab_source = isinstance(U_kmn, QPRotationsSlabSource)
    u_is_sharded = (not is_slab_source) and _is_sharded_device_array(U_kmn)
    strip_cap = min(int(PJRT_DOUBLE_BUF_BYTES), max(16 << 20, int(TILE_BYTES) // 4))

    with contextlib.ExitStack() as stack:
        src_io = stack.enter_context(SlabIO(src_path, mode="r", mesh=mesh))
        dst_w = stack.enter_context(
            SlabIO.open_contig_writer(
                dst_path,
                {"wfns/coeffs": ((int(nbands), int(nspinor), ngktot, 2), np.float64)},
                mesh=mesh, mode="a", reuse_matching=True,
                commit_on_close=False, require_committed=False,
            )
        )
        use_contig_w = bool(getattr(dst_w, "d2h_done_on_submit", False))

        if use_2d:
            axes = tuple(mesh.axis_names)
            slab_spec = P(axes, None, None, None)
            col_bytes = max(1, (int(nb_pad) // p_dev) * int(nspinor) * 16)
            max_w = max(py, (strip_cap // col_bytes) // py * py)
            ngkmax_pad = max(py, -(-ngkmax // py) * py)
            width = min(ngkmax_pad, max_w)
            slab_shape = (int(nb_pad), int(nspinor), int(width), 2)
            pf_c = stack.enter_context(
                src_io.open_prefetch(
                    "wfns/coeffs",
                    partition_spec=slab_spec,
                    shard_shape=slab_shape,
                    dtype=np.float64,
                    max_inflight=2,
                )
            )
            rotate_2d = _qp_rotation_2d_kernel(
                mesh, int(nb_pad), int(nspinor), int(width), int(panel_bytes),
            )
            check_u = _unitarity_check_2d_kernel(mesh, int(nb_pad), int(panel_bytes))
            apply_gauge = _apply_gauge_2d_kernel(mesh, int(nb_pad), int(panel_bytes))
            fill_pad = _fill_unitary_pad_diag_kernel(mesh, int(nb_active), int(nb_pad))
            rep_sh = NamedSharding(mesh, P())

            pf_u = None
            slice_u = None
            pad_u = None
            if is_slab_source:
                rot_io = stack.enter_context(
                    SlabIO(U_kmn.rot_file, mode="r", mesh=mesh, group=U_kmn.group))
                pf_u = stack.enter_context(
                    rot_io.open_prefetch(
                        "U_mnk",
                        partition_spec=P(None, "x", "y"),
                        shard_shape=(1, int(nb_pad), int(nb_pad)),
                        dtype=np.complex128,
                        max_inflight=2,
                    )
                )
            elif u_is_sharded:
                u_spec = tuple(U_kmn.sharding.spec)
                slice_u = _slice_1k_3d_kernel(mesh, u_spec)
                if int(U_kmn.shape[1]) != int(nb_pad) or int(nb_active) != int(nb_pad):
                    pad_u = _pad_and_fill_unitary_1k_kernel(
                        mesh, int(U_kmn.shape[1]), int(nb_active), int(nb_pad),
                    )

            # Build flat list of (ik, g0, w) windows so prefetch overlaps across k boundaries.
            non_empty_k = [ik for ik in range(nk) if int(ngk[ik]) > 0]
            u_tokens: dict[int, object] = {}
            if pf_u is not None and non_empty_k:
                first_k = non_empty_k[0]
                u_tokens[first_k] = pf_u.submit(
                    (int(U_kmn.src_rows[first_k]), 0, 0),
                    (1, int(nb_pad), int(nb_pad)),
                    valid_shape=(1, int(nb_active), int(nb_active)),
                )
            windows = [
                (ik, g0, min(width, int(ngk[ik]) - g0))
                for ik in non_empty_k
                for g0 in range(0, int(ngk[ik]), width)
            ]
            c_tok_next = (
                pf_c.submit(
                    (int(band_start), 0, int(kpt_starts[windows[0][0]]) + windows[0][1], 0),
                    slab_shape,
                    valid_shape=(int(nb_active), int(nspinor), windows[0][2], 2),
                )
                if windows else None
            )

            win_idx = 0
            for pos, ik in enumerate(non_empty_k):
                n_g = int(ngk[ik])
                if pf_u is not None and pos + 1 < len(non_empty_k):
                    next_k = non_empty_k[pos + 1]
                    u_tokens[next_k] = pf_u.submit(
                        (int(U_kmn.src_rows[next_k]), 0, 0),
                        (1, int(nb_pad), int(nb_pad)),
                        valid_shape=(1, int(nb_active), int(nb_active)),
                    )
                if pf_u is not None:
                    u_raw = pf_u.get(u_tokens.pop(ik))
                    if bool(U_kmn.conj_flags[ik]):
                        u_conj = jnp.conj(u_raw)
                        u_raw.delete()
                        u_raw = u_conj
                    if int(nb_pad) != int(nb_active):
                        u_1k = fill_pad(u_raw)
                        u_raw.delete()
                    else:
                        u_1k = u_raw
                elif slice_u is not None:
                    k_dev = device_put_process_local_cached(np.int32(ik), rep_sh)
                    u_raw = slice_u(U_kmn, k_dev)
                    if pad_u is not None:
                        u_1k = pad_u(u_raw)
                        u_raw.delete()
                    else:
                        u_1k = u_raw
                else:
                    u_host_k = np.asarray(U_kmn[ik], dtype=np.complex128)
                    u_1k = _host_u_to_2d_face(
                        u_host_k, mesh=mesh, nb_active=nb_active, nb_pad=nb_pad,
                    )

                try:
                    u_fin, u_err = check_u(u_1k)
                    if not bool(jax.device_get(u_fin)):
                        raise ValueError(
                            f"GATE qp_wfn_finite: U_kmn at k={ik} contains non-finite values."
                        )
                    u_err_f = float(jax.device_get(u_err))
                    if u_err_f > QP_WFN_UNITARITY_TOL:
                        raise ValueError(
                            f"GATE qp_wfn_unitarity: U_kmn at k={ik} is not unitary "
                            f"(max|U^H U - I| = {u_err_f:.3e} > {QP_WFN_UNITARITY_TOL:.0e})."
                        )
                    if ik in gauge:
                        u_gauged = apply_gauge(gauge[ik], u_1k)
                        u_1k.delete()
                        u_1k = u_gauged

                    k_in_norm2 = 0.0
                    k_out_norm2 = 0.0
                    for g0 in range(0, n_g, width):
                        w = min(width, n_g - g0)
                        c_tok_cur = c_tok_next
                        win_idx += 1
                        if win_idx < len(windows):
                            n_ik, n_g0, n_w = windows[win_idx]
                            c_tok_next = pf_c.submit(
                                (int(band_start), 0, int(kpt_starts[n_ik]) + n_g0, 0),
                                slab_shape,
                                valid_shape=(int(nb_active), int(nspinor), n_w, 2),
                            )
                        else:
                            c_tok_next = None
                        slab = pf_c.get(c_tok_cur)
                        rot_slab, in_fin, out_fin, in_n2, out_n2 = rotate_2d(u_1k, slab)
                        if not bool(jax.device_get(in_fin)):
                            rot_slab.delete()
                            raise ValueError(
                                f"GATE qp_wfn_finite: source wfns/coeffs at k={ik} "
                                "contains non-finite values."
                            )
                        if not bool(jax.device_get(out_fin)):
                            rot_slab.delete()
                            raise ValueError(
                                f"GATE qp_wfn_finite: rotated wfns/coeffs at k={ik} "
                                "contains non-finite values."
                            )
                        k_in_norm2 += float(jax.device_get(in_n2))
                        k_out_norm2 += float(jax.device_get(out_n2))
                        dst_w.write_slab(
                            "wfns/coeffs",
                            rot_slab,
                            offset=(int(band_start), 0, int(kpt_starts[ik]) + g0, 0),
                            valid_shape=(int(nb_active), int(nspinor), w, 2),
                            require_finite=False,
                            async_contig=use_contig_w,
                            delete=True,
                            overlap=True,
                        )
                    norm_rel = abs(k_out_norm2 - k_in_norm2) / max(1.0, k_in_norm2)
                    if not (norm_rel <= QP_WFN_NORM_TOL):
                        raise ValueError(
                            f"GATE qp_wfn_norm: norm conservation failed at k={ik} "
                            f"(in={k_in_norm2:.12e}, out={k_out_norm2:.12e}, "
                            f"rel_err={norm_rel:.3e} > {QP_WFN_NORM_TOL:.0e})."
                        )
                finally:
                    if isinstance(u_1k, jax.Array) and not u_1k.is_deleted():
                        u_1k.delete()
            return

        # Single-device (px == 1) or non-square mesh: stream active bands only,
        # capping every U transfer at <= 256 MiB (blocked (m_blk, n_blk) tiles if large).
        axes = tuple(mesh.axis_names)
        slab_spec = P(None, None, axes, None)
        col_bytes = max(1, int(nb_active) * int(nspinor) * 16)
        max_w_loc = max(1, strip_cap // col_bytes)
        ngkmax_pad = max(p_dev, -(-ngkmax // p_dev) * p_dev)
        width = min(ngkmax_pad, p_dev * max_w_loc)
        slab_shape = (int(nb_active), int(nspinor), int(width), 2)
        pf_c = stack.enter_context(
            src_io.open_prefetch(
                "wfns/coeffs",
                partition_spec=slab_spec,
                shard_shape=slab_shape,
                dtype=np.float64,
                max_inflight=2,
            )
        )
        u_bytes = int(nb_active) * int(nb_active) * 16
        use_blocked_u = (u_bytes > int(PJRT_DOUBLE_BUF_BYTES))
        rotate_1k = _qp_rotation_1dev_kernel(mesh) if not use_blocked_u else None
        tile_accum = _qp_rotation_tile_accum_kernel(mesh) if use_blocked_u else None
        rep_sh = NamedSharding(mesh, P())
        c_sh = NamedSharding(mesh, P(None, None, axes))
        rot_io = (
            stack.enter_context(
                SlabIO(U_kmn.rot_file, mode="r", mesh=mesh, group=U_kmn.group))
            if is_slab_source else None
        )

        windows = [
            (ik, g0, min(width, int(ngk[ik]) - g0))
            for ik in range(nk)
            for g0 in range(0, int(ngk[ik]), width)
        ]
        c_tok_next = (
            pf_c.submit(
                (int(band_start), 0, int(kpt_starts[windows[0][0]]) + windows[0][1], 0),
                slab_shape,
                valid_shape=(int(nb_active), int(nspinor), windows[0][2], 2),
            )
            if windows else None
        )
        win_idx = 0
        for ik in range(nk):
            n_g = int(ngk[ik])
            if n_g == 0:
                continue
            if is_slab_source:
                u_host_k = np.asarray(
                    rot_io.read_slab(
                        "U_mnk",
                        shape=(1, int(nb_active), int(nb_active)),
                        offset=(int(U_kmn.src_rows[ik]), 0, 0),
                        valid_shape=(1, int(nb_active), int(nb_active)),
                        partition_spec=P(),
                        dtype=np.complex128,
                        as_numpy=True,
                    )[0],
                    dtype=np.complex128,
                )
                if bool(U_kmn.conj_flags[ik]):
                    u_host_k = np.conj(u_host_k)
            else:
                u_host_k = np.asarray(U_kmn[ik], dtype=np.complex128)
            _check_unitarity_host_or_blocked(u_host_k, ik=ik)
            if ik in gauge:
                d_host = np.asarray(gauge[ik], dtype=np.complex128)
                u_host_k = d_host @ u_host_k

            u_dev = (
                device_put_process_local(u_host_k, rep_sh)
                if not use_blocked_u else None
            )
            try:
                k_in_norm2 = 0.0
                k_out_norm2 = 0.0
                for g0 in range(0, n_g, width):
                    w = min(width, n_g - g0)
                    c_tok_cur = c_tok_next
                    win_idx += 1
                    if win_idx < len(windows):
                        n_ik, n_g0, n_w = windows[win_idx]
                        c_tok_next = pf_c.submit(
                            (int(band_start), 0, int(kpt_starts[n_ik]) + n_g0, 0),
                            slab_shape,
                            valid_shape=(int(nb_active), int(nspinor), n_w, 2),
                        )
                    else:
                        c_tok_next = None
                    slab = pf_c.get(c_tok_cur)
                    if not use_blocked_u:
                        rot_slab, in_fin, out_fin, in_n2, out_n2 = rotate_1k(u_dev, slab)
                        if not bool(jax.device_get(in_fin)):
                            rot_slab.delete()
                            raise ValueError(
                                f"GATE qp_wfn_finite: source wfns/coeffs at k={ik} "
                                "contains non-finite values."
                            )
                        if not bool(jax.device_get(out_fin)):
                            rot_slab.delete()
                            raise ValueError(
                                f"GATE qp_wfn_finite: rotated wfns/coeffs at k={ik} "
                                "contains non-finite values."
                            )
                        k_in_norm2 += float(jax.device_get(in_n2))
                        k_out_norm2 += float(jax.device_get(out_n2))
                    else:
                        if not bool(jax.device_get(jnp.all(jnp.isfinite(slab)))):
                            slab.delete()
                            raise ValueError(
                                f"GATE qp_wfn_finite: source wfns/coeffs at k={ik} "
                                "contains non-finite values."
                            )
                        c_in = jax.lax.complex(slab[..., 0], slab[..., 1])
                        slab.delete()
                        k_in_norm2 += float(jax.device_get(jnp.sum(jnp.abs(c_in) ** 2)))
                        # Block U into <= 128 MiB (m_blk, n_blk) tiles.
                        blk = max(1, min(nb_active, int(np.sqrt((128 << 20) // 16))))
                        rot_chunks = []
                        for n0 in range(0, nb_active, blk):
                            n1 = min(nb_active, n0 + blk)
                            acc = jax.lax.with_sharding_constraint(
                                jnp.zeros((n1 - n0, int(nspinor), int(width)), dtype=jnp.complex128),
                                c_sh,
                            )
                            for m0 in range(0, nb_active, blk):
                                m1 = min(nb_active, m0 + blk)
                                u_tile = device_put_process_local(
                                    np.ascontiguousarray(u_host_k[m0:m1, n0:n1]), rep_sh,
                                )
                                acc = tile_accum(acc, u_tile, c_in[m0:m1])
                                u_tile.delete()
                            rot_chunks.append(acc)
                        c_in.delete()
                        rot_c = jnp.concatenate(rot_chunks, axis=0)
                        for ch in rot_chunks:
                            ch.delete()
                        k_out_norm2 += float(jax.device_get(jnp.sum(jnp.abs(rot_c) ** 2)))
                        rot_slab = jnp.stack([rot_c.real, rot_c.imag], axis=-1)
                        rot_c.delete()
                        if not bool(jax.device_get(jnp.all(jnp.isfinite(rot_slab)))):
                            rot_slab.delete()
                            raise ValueError(
                                f"GATE qp_wfn_finite: rotated wfns/coeffs at k={ik} "
                                "contains non-finite values."
                            )
                    dst_w.write_slab(
                        "wfns/coeffs",
                        rot_slab,
                        offset=(int(band_start), 0, int(kpt_starts[ik]) + g0, 0),
                        valid_shape=(int(nb_active), int(nspinor), w, 2),
                        require_finite=False,
                        async_contig=use_contig_w,
                        delete=True,
                        overlap=True,
                    )
                norm_rel = abs(k_out_norm2 - k_in_norm2) / max(1.0, k_in_norm2)
                if not (norm_rel <= QP_WFN_NORM_TOL):
                    raise ValueError(
                        f"GATE qp_wfn_norm: norm conservation failed at k={ik} "
                        f"(in={k_in_norm2:.12e}, out={k_out_norm2:.12e}, "
                        f"rel_err={norm_rel:.3e} > {QP_WFN_NORM_TOL:.0e})."
                    )
            finally:
                if u_dev is not None and not u_dev.is_deleted():
                    u_dev.delete()


def _coefficient_window(mesh, *, nbands, nspinor, ngkmax, nb_active,
                        nk) -> tuple[int, int]:
    """``(k_tile, P·w)``: whole k rows per coefficient window and its G columns, from the fixed tile."""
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


#: Largest ``max|DᴴD − 1|`` accepted for an orphan row's gauge overlap.
ORPHAN_GAUGE_UNITARITY_TOL = 1.0e-6


def _band_overlap_2d_kernel(mesh, nb_logical: int, nb_pad: int, panel_bytes: int):
    """Compute ``D[m, n] = Σ_{s,G} conj(a[m, s, G]) b[n, s, perm[G]]`` directly on ``P(None, 'x', 'y')``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import panel_matmul

    def _build():
        py = int(mesh.shape["y"])
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        fill_pad = _fill_unitary_pad_diag_kernel(mesh, int(nb_logical), int(nb_pad))
        nb_p = int(nb_pad)
        pb_i = int(panel_bytes)

        @functools.partial(jax.jit, out_shardings=face_sh)
        def _overlap(a, b, perm):
            b = jnp.take(b, perm, axis=3)
            ns_i = int(a.shape[2])
            ng_in = int(a.shape[3])
            g_pad = (-ng_in) % py
            if g_pad:
                pad_g = ((0, 0), (0, 0), (0, 0), (0, g_pad))
                a = jnp.pad(a, pad_g)
                b = jnp.pad(b, pad_g)
            ng_p = ng_in + g_pad
            nb_in = int(a.shape[1])
            if nb_in < nb_p:
                pad_b = ((0, 0), (0, nb_p - nb_in), (0, 0), (0, 0))
                a = jnp.pad(a, pad_b)
                b = jnp.pad(b, pad_b)
            elif nb_in > nb_p:
                a = a[:, :nb_p]
                b = b[:, :nb_p]
            a_2d = jax.lax.with_sharding_constraint(
                jnp.transpose(a, (0, 1, 3, 2)).reshape((1, nb_p, ng_p * ns_i)),
                face_sh,
            )
            b_2d = jax.lax.with_sharding_constraint(
                jnp.transpose(b, (0, 1, 3, 2)).reshape((1, nb_p, ng_p * ns_i)),
                face_sh,
            )
            d_raw = panel_matmul(
                jnp.conj(a_2d), b_2d, mesh=mesh, panel_bytes=pb_i,
                transa="N", transb="T",
            )
            return fill_pad(d_raw)

        return _overlap

    return _cached_qp_kernel(
        ("band_overlap_2d", _qp_mesh_key(mesh), int(nb_logical), int(nb_pad), int(panel_bytes)),
        _build,
    )


def _orphan_row_gauge(wfn, *, mesh, band_start: int,
                      band_stop: int, nb_pad: int | None = None,
                      panel_bytes: int = 0) -> dict[int, object]:
    """``{row: D}`` for each TR-orphan file-wedge row; ``{}`` when there is none.

    On a multi-device 2D square mesh, keeps ``D`` 2D-sharded ``P(None, 'x', 'y')``
    at shape ``(1, nb_pad, nb_pad)`` via ``panel_matmul`` and checks unitarity
    entirely on device (zero replicated ``O(nb^2)`` or 1-core ``O(nb^3)`` GEMM).
    """
    sym = wfn.symmetry()
    full_row = np.asarray(sym.kirr_fullids, dtype=np.int32)
    parent = np.asarray(sym.irr_idx_k, dtype=np.int32)[full_row]
    orphans = np.flatnonzero(parent != np.arange(full_row.size))
    if orphans.size == 0:
        return {}
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from wfn_loader import IBZRows

    wfn.adopt_mesh(mesh)
    band_spec = P(None, ("x", "y"), None, None)
    bands = (int(band_start), int(band_stop))
    nb = bands[1] - bands[0]
    has_xy = "x" in getattr(mesh, "axis_names", ()) and "y" in getattr(mesh, "axis_names", ())
    px = int(mesh.shape["x"]) if has_xy else 1
    py = int(mesh.shape["y"]) if has_xy else 1
    use_2d = bool(has_xy and px == py and px > 1)
    p_dev = max(1, int(mesh.devices.size))
    eff_nb_pad = (
        int(nb_pad) if nb_pad is not None
        else (int(-(-nb // p_dev) * p_dev) if use_2d else nb)
    )
    eff_pb = (
        int(panel_bytes) if int(panel_bytes) > 0
        else (_admit_qp_rotation_panel_bytes(
            mesh,
            u_bytes_per_rank=float(eff_nb_pad * eff_nb_pad * 16) / float(p_dev),
            slab_bytes_per_rank=float(eff_nb_pad * int(wfn.nspinor) * int(wfn.ngkmax) * 16) / float(p_dev),
        ) if use_2d else 0)
    )
    out: dict[int, object] = {}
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
        if use_2d:
            d_1k = _band_overlap_2d_kernel(on, nb, eff_nb_pad, eff_pb)(stored, child, perm)
            del stored, child
            d_fin, d_err = _unitarity_check_2d_kernel(on, eff_nb_pad, eff_pb)(d_1k)
            err = float(jax.device_get(d_err))
            if not (bool(jax.device_get(d_fin)) and err <= ORPHAN_GAUGE_UNITARITY_TOL):
                d_1k.delete()
                raise ValueError(
                    "GATE qp_wfn_orphan_gauge: stored k row "
                    f"{c} is built by symmetry from row {p}, and the overlap of "
                    f"its stored bands [{bands[0]},{bands[1]}) with the unfolded "
                    f"ones is not unitary (max|DᴴD − 1| = {err:.2e} > "
                    f"{ORPHAN_GAUGE_UNITARITY_TOL:.0e}): the band window cuts a "
                    "multiplet.  Move band_start/band_stop off the degeneracy.")
            out[c] = d_1k
        else:
            d_dev = _band_overlap_kernel(on)(stored, child, perm)
            d_host = np.asarray(jax.device_get(d_dev))[:nb, :nb]
            del stored, child, d_dev
            err = float(np.max(np.abs(d_host.conj().T @ d_host - np.eye(nb))))
            if not (np.all(np.isfinite(d_host)) and err <= ORPHAN_GAUGE_UNITARITY_TOL):
                raise ValueError(
                    "GATE qp_wfn_orphan_gauge: stored k row "
                    f"{c} is built by symmetry from row {p}, and the overlap of "
                    f"its stored bands [{bands[0]},{bands[1]}) with the unfolded "
                    f"ones is not unitary (max|DᴴD − 1| = {err:.2e} > "
                    f"{ORPHAN_GAUGE_UNITARITY_TOL:.0e}): the band window cuts a "
                    "multiplet.  Move band_start/band_stop off the degeneracy.")
            out[c] = d_host
    return out


def little_group_band_representations(wfn, *, mesh, parents, band_start: int,
                                     band_stop: int) -> dict[int, list[tuple[int, np.ndarray, bool]]]:
    """``{parent: [(row, D, antiunitary)]}``: each raw parent's little group on bands ``[band_start, band_stop)``."""
    import jax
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
                d_dev = _band_overlap_kernel(on)(psi, child, perm)
                d_host = np.asarray(jax.device_get(d_dev))[:nb, :nb]
                del child, d_dev
                err = float(np.max(np.abs(d_host.conj().T @ d_host - np.eye(nb))))
                if not err <= ORPHAN_GAUGE_UNITARITY_TOL:
                    raise ValueError(
                        "GATE little_group_band_representation: parent "
                        f"{p}, operation row {row}: the overlap of bands "
                        f"[{bands[0]},{bands[1]}) with their image is not unitary "
                        f"(max|DᴴD − 1| = {err:.2e} > {ORPHAN_GAUGE_UNITARITY_TOL:.0e}): "
                        "the band window cuts a multiplet.")
                reps.append((row, d_host, row >= n_spatial))
            out[p] = reps
            del psi
        del psi_tile
    return {p: out[p] for p in parents}


def _little_group_tile(mesh, *, nbands: int, nspinor: int, ngkmax: int,
                       n_parents: int) -> int:
    """Raw parents per collective read of :func:`little_group_band_representations`, from the fixed tile."""
    from runtime.padding import padded_axis
    from runtime.tiles import TILE_BYTES
    p = int(mesh.devices.size)
    nb_pad = padded_axis(int(nbands), p, name="little-group band carrier").carrier
    s = 16.0 * nb_pad * int(nspinor) * int(ngkmax) / p
    fit = int((float(TILE_BYTES) - 5.0 * s) // (2.0 * s))
    return max(1, min(fit, max(1, int(n_parents))))


def _stored_g_order(g_stored, g_child, ngk, *, row) -> np.ndarray:
    """``perm`` with ``g_child[perm[i]] == g_stored[i]`` for ``i < ngk``."""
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


def _band_overlap_kernel(mesh):
    """``D[m, n] = Σ_{s,G} conj(a[m, s, G]) b[n, s, perm[G]]`` via ``ordered_psum``."""
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import ordered_psum

    def _build():
        axes = tuple(mesh.axis_names)
        g_spec = P(None, None, None, axes)
        g_sharded = NamedSharding(mesh, g_spec)
        n_dev = int(mesh.devices.size)

        def _local_sum(a_loc, b_loc):
            partial = jnp.einsum("kmsg,knsg->mn", a_loc.conj(), b_loc)
            return ordered_psum(partial, axes) if n_dev > 1 else partial

        reduce_fn = shard_map(
            _local_sum, mesh=mesh, in_specs=(g_spec, g_spec), out_specs=P(),
            check_vma=False,
        )

        @functools.partial(jax.jit, out_shardings=NamedSharding(mesh, P()))
        def overlap(a, b, perm):
            b = jnp.take(b, perm, axis=3)
            pad = ((0, 0), (0, 0), (0, 0), (0, (-a.shape[3]) % n_dev))
            a = jax.lax.with_sharding_constraint(jnp.pad(a, pad), g_sharded)
            b = jax.lax.with_sharding_constraint(jnp.pad(b, pad), g_sharded)
            return reduce_fn(a, b)

        return overlap

    return _cached_qp_kernel(("band_overlap", _qp_mesh_key(mesh)), _build)


def validate_qp_wfn_h5(
        path: str, *, wfn, expected_energies_ry: np.ndarray,
        band_start: int, band_stop: int,
        occupations_kn: np.ndarray | None = None,
        occupation_state=None,
        expected_source_fingerprint: str | None = None) -> None:
    """Reopen and validate one closed canonical QP-WFN staging file.

    Checks ``assert_committed``, header schema/shapes, ``el``, ``occ``,
    ``ifmin``/``ifmax``, and positive QP stamps before atomic rename.
    """
    from .wfn_writer import compute_ifmin_ifmax_from_occ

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
        "mf_header/kpoints/ifmin", "mf_header/kpoints/ifmax",
        "wfns/gvecs", "wfns/coeffs",
    )
    with open_h5_settled(os.fspath(path), "r") as h5:
        assert_committed(h5, path=os.fspath(path))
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
            "ifmin": tuple(h5["mf_header/kpoints/ifmin"].shape),
            "ifmax": tuple(h5["mf_header/kpoints/ifmax"].shape),
            "rk": tuple(h5["mf_header/kpoints/rk"].shape),
            "gvecs": tuple(h5["wfns/gvecs"].shape),
            "coeffs": tuple(h5["wfns/coeffs"].shape),
        }
        expected_shapes = {
            "el": (nspin, nk, nb), "occ": (nspin, nk, nb),
            "ifmin": (nspin, nk), "ifmax": (nspin, nk),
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

        src_raw = getattr(wfn, "path", None)
        expected_source = os.path.abspath(os.fspath(src_raw)) if src_raw else ""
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
            "source": expected_source,
        }
        if stamp != expected_stamp:
            raise ValueError(
                "validate_qp_wfn_h5: closed QP stamp differs from the "
                f"writer request: got {stamp}, expected {expected_stamp}.")
        if expected_source_fingerprint is not None:
            got_fp = _h5_attr_scalars({
                "fp": h5.attrs.get(QP_ROT_WFN_FINGERPRINT_ATTR),
            })["fp"]
            if got_fp != expected_source_fingerprint:
                raise ValueError(
                    "validate_qp_wfn_h5: closed source_wfn_fingerprint "
                    f"{got_fp!r} differs from expected {expected_source_fingerprint!r}.")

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
            want_ifmin, want_ifmax = compute_ifmin_ifmax_from_occ(occupations)
            got_ifmin = np.asarray(h5["mf_header/kpoints/ifmin"], dtype=np.int32)
            got_ifmax = np.asarray(h5["mf_header/kpoints/ifmax"], dtype=np.int32)
            if not (np.array_equal(got_ifmin, want_ifmin) and np.array_equal(got_ifmax, want_ifmax)):
                raise ValueError(
                    "validate_qp_wfn_h5: closed ifmin/ifmax inconsistent with updated occupations.")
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
            _df_qp_ok = False
            if stamp is not None and selected["qp_wfn_stamp"] is None and state_artifact_path:
                _df_prov = _bundle.read_downfold_provenance(state_artifact_path)
                _df_qp_ok = bool(
                    isinstance(_df_prov, dict) and _df_prov.get("qp_rotated_in_downfold", False)
                )
            if not _df_qp_ok:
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
from .commit_state import assert_committed, open_h5_settled
