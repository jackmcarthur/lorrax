"""Deck-driven tangential screening (DESIGN §3, rulings15–16).

The response, constructor and persistence owners implement their own stages.
This helper authenticates the current map and passes handles between stages:
files, or the device-resident bank and SC model when they fit. Samples,
directions and poles are rebuilt across changed maps; the SC owner may retain
time nodes after current-domain certification.
"""
from pathlib import Path
import dataclasses
from functools import partial
import hashlib
import json
import shutil
import time

import numpy as np
from common import timing
from common.log import block, get_logger, message
from common.log import record as sidecar_record
from runtime.renames import disk_names, run_dir_entry, suffix_pattern

log = get_logger(__name__)


def _pole_counts(result, header, *, photon):
    """Poles per irreducible q of the model just built: ``{sector: [K_q]}``
    (one ``"W"`` entry for the scalar model).  Read from the constructor's
    receipts; empty when they carry none (a reused model)."""
    if not photon:
        return {"W": [int(k) for k in (header or {}).get("K", ())]}
    counts = {}
    for row in result.get("q_receipts") or ():
        counts.setdefault(str(row.get("sector")), []).extend(int(k) for k in row.get("K", ()))
    return counts


def _bank_samples(bank):
    """Frequency samples a bank receipt integrated (the photon bank nests its
    sample receipt under ``samples``); None when there was no bank."""
    if not isinstance(bank, dict):
        return None
    samples = bank.get("samples") if isinstance(bank.get("samples"), dict) else bank
    batches = samples.get("batches") or ()
    return len({int(b["sample"]) for b in batches if "sample" in b}) or None


def w_model_row(poles, samples, seconds, *, reused=False) -> str:
    """The ``W model`` stage row: poles per q, frequency samples, wall.

    >>> w_model_row({"W": [4, 6, 6]}, 22, 7.84)
    'tangential, 4-6 poles per q on 3 q, from 22 frequency samples; 7.8 s'
    """
    from common.report_blocks import fmt_wall

    def span(ks):
        return f"{min(ks)}" if min(ks) == max(ks) else f"{min(ks)}-{max(ks)}"
    filled = {name: ks for name, ks in poles.items() if ks}
    if list(filled) == ["W"]:
        what = f"tangential, {span(filled['W'])} poles per q on {len(filled['W'])} q"
    elif filled:
        what = ("tangential sectors, poles per q " + ", ".join(
            f"{name} {span(ks)}" for name, ks in filled.items()))
    else:
        what = "tangential"
    source = ("reused, no bank built" if reused else
              f"from {samples} frequency samples" if samples else "")
    return f"{what}{', ' + source if source else ''}; {fmt_wall(seconds)}"



def _print_eigh_stack_routes(print_fn):
    """Record the route distrib_la chose for each new eigh stack shape."""
    import distrib_la
    from lxkit import memory
    for line in distrib_la.new_stack_routes():
        stack, decision = line.split(": ", 1)
        route, _, reason = decision.partition(" ")
        memory.record_route(f"distrib_la {stack}", route.rstrip(","), reason.strip(" ,"))


def _json(value):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, complex):
            return dict(real=x.real, imag=x.imag)
        from file_io.tangential_store import ResidentSectorModel
        if isinstance(x, ResidentSectorModel):
            return str(x)
        raise TypeError(type(x).__name__)
    return json.dumps(value, default=encode, sort_keys=True, allow_nan=False)


def _record_receipt(root, stage, receipt):
    """Publish a current stage receipt with the shared all-rank I/O verdict."""
    from common.collectives import rank0_transaction
    from file_io.tangential_store import atomic_write_text
    path = Path(root) / (stage + "_receipt.json")
    rank0_transaction(path, stage=f"tangential.receipt.{stage}",
                      write=lambda: atomic_write_text(path, _json(receipt) + "\n"))
    log.debug(f"tangential {stage}: completion={receipt.get('completion', receipt.get('status'))}; "
              f"seconds={receipt.get('seconds', {})}")


def _authenticated_constructor_resume(
    root, identity, recipe, *, photon=False, coulomb_sha256=None, require_held: bool = False,
):
    """Authenticate a complete producer bank before preserving it.

    This is deliberately narrower than restart: it resumes only the missing
    constructor after the producer receipts and store validator bind the exact
    current map identity, resolved recipe, response convention and final commit.
    Photon moments are in the bank receipt; scalar moments have a second receipt,
    and both bind the bare V digest ``coulomb_sha256`` (``_coulomb_resource``).
    Any other partial directory follows the existing remove-and-rebuild path,
    including a bank built against another V digest (another P, older code).
    """
    from file_io.tangential_store import validate_tangential_bank

    receipt_paths = ((root / 'bank_receipt.json',) if photon else
                     (root / 'bank_receipt.json', root / 'moments_receipt.json'))
    bank_path = root / 'bank.h5'
    required = (*receipt_paths, bank_path)
    if not all(path.is_file() for path in required):
        return False
    try:
        bank_receipt = json.loads(receipt_paths[0].read_text())
        moments_receipt = None if photon else json.loads(receipt_paths[1].read_text())
    except (OSError, ValueError):
        return False
    if bank_receipt.get('identity') != identity or bank_receipt.get('completion') is not True:
        return False
    if photon:
        if (bank_receipt.get('stage') != 'photon'
                or bank_receipt.get('bank_complete') is not True):
            return False
        if coulomb_sha256 is not None:
            stored_vb = (bank_receipt.get('coulomb_identity') or {}).get('v_bispinor_sha256')
            if stored_vb is not None and str(stored_vb) != str(coulomb_sha256):
                return False
    elif (moments_receipt.get('identity') != identity
          or moments_receipt.get('completion') is not True
          or moments_receipt.get('bank_complete') is not True
          or bank_receipt.get('coulomb_identity') != moments_receipt.get('coulomb_identity')
          or (bank_receipt.get('coulomb_identity') or {}).get('sha256') != coulomb_sha256):
        return False
    try:
        header = validate_tangential_bank(
            bank_path, expected_identity=identity, mesh_xy=None,
            require_complete=True, expected_recipe=recipe, collective=False)
    except (KeyError, OSError, TypeError, ValueError):
        return False
    if require_held and (
        bool(header.get('held_samples_omitted', False))
        or bool(bank_receipt.get('held_samples_omitted', False))
    ):
        return False
    return ('photon_layout' in header) == photon


def _authenticate_committed_body(header, root, identity, recipe, coulomb_sha256):
    """Bind interrupted-head reuse to its current recipe and bare interaction.

    The store validator below authenticates the model payload with the current
    capacity ledger. These small existing receipts additionally bind the
    physical inputs omitted from the state identity; no bank payload is read.
    Missing legacy provenance refuses rather than inferring a compatible V.
    """
    def refuse(reason):
        raise ValueError(f"GATE tangential_committed_resume: {reason}; use a fresh run directory")

    if header.get("identity") != identity or _json(header.get("recipe")) != _json(recipe):
        refuse("current identity or resolved recipe differs from the committed body")
    if not isinstance(coulomb_sha256, str) or not coulomb_sha256:
        refuse("current bare Coulomb digest is missing")
    try:
        bank = json.loads((root / "bank_receipt.json").read_text())
        moments = json.loads((root / "moments_receipt.json").read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("GATE tangential_committed_resume: producer provenance is missing or invalid; "
                         "use a fresh run directory") from exc
    if (any(row.get("identity") != identity or row.get("completion") is not True
            for row in (bank, moments)) or moments.get("bank_complete") is not True
            or bank.get("coulomb_identity") != moments.get("coulomb_identity")
            or (bank.get("coulomb_identity") or {}).get("sha256") != coulomb_sha256):
        refuse("producer receipts do not bind the current bare Coulomb operator")
    # These per-parent receipts are inside the authenticated model header,
    # so adjacent JSON files cannot accidentally authenticate another body.
    parents = [row for batch in header.get("construction_receipts", ())
               for row in batch.get("receipt", {}).get("q_receipts", ())]
    if (len(parents) != header.get("n_q_irr")
            or any(row.get("identity") != identity
                   or row.get("constructor", {}).get("coulomb", {}).get("sha256") != coulomb_sha256
                   for row in parents)):
        refuse("committed parent receipts do not bind the current bare Coulomb operator")


# What the sector constructor publishes into a map directory.
_SECTOR_OUTPUTS = ('sectors.json', 'CC.h5', 'TT.h5', 'CT_C.h5', 'CT_T.h5')


def _published_sector_handle(root, identity):
    """The sector handle an interrupted run published for this map, or None.

    A run killed after its constructor leaves ``sectors.json``. Its handle is
    reused when the manifest binds this map's identity (label, WFN, energies,
    occupations, centroids, recipe_hash) and every model and the constant it
    names is a file in this directory; Sigma's manifest validation then
    authenticates each digest on every rank. Models that were device-resident
    died with the run, so that manifest gives None and the caller rebuilds. A
    manifest of another identity refuses: it is not this map's private state.
    """
    manifest = root / 'sectors.json'
    try:
        header = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return None
    if header.get('identity') != identity:
        raise ValueError(f'GATE tangential_output: sector manifest at {manifest} binds another '
                         'map, recipe or WFN; use a fresh run directory')
    paths = [row.get('path') for row in header.get('sectors', {}).values()]
    paths.append(header.get('constant', {}).get('path'))
    own = root.resolve()
    if len(paths) != 5 or not all(isinstance(p, str) and Path(p).parent == own
                                  and Path(p).is_file() for p in paths):
        return None
    return dict(path=str(manifest.resolve()), identity=header['identity'],
                digest=header['digest'], representation=header['representation'],
                sectors=header['sectors'], constant=header['constant'])


def _mark_photon_head(handle, config):
    """Name the direct four-current Γ head on a photon handle when heads are on."""
    from .gw_config import HeadCorrection, uses_direct_bispinor_tangential_head
    if config.head.correction is HeadCorrection.OFF:
        return
    if not uses_direct_bispinor_tangential_head(config):
        raise ValueError("GATE tangential_photon_head: unsupported photon Γ policy")
    handle["direct_photon_head"] = "first_order_cc_ct_tc_tt"


def tangential_identity(
    wfns,
    meta,
    *,
    label,
    wfn,
    binding,
    centroid_indices,
    config=None,
    coulomb_sha256: str | None = None,
    v_bispinor_sha256: str | None = None,
    mu_bases=None,
):
    """Bind logical current energies/occupations, Coulomb policy, and wavefunction source.

    SC supplies the current Hamiltonian/rotation identity from its owner;
    a DFT fingerprint alone cannot authenticate rotated wavefunctions.
    Array hashes here cover only replicated small energy/occupation tables.
    """
    from common.parallel_transport import fingerprint_from_binding, wfn_fingerprint
    from .response_bank import response_weights
    census = response_weights(wfns, meta)[-1]
    source = wfn_fingerprint(wfn) if binding is None else fingerprint_from_binding(binding, wfn)
    state = getattr(meta, "tangential_state_identity", None)
    if str(label).startswith("sc_"):
        if not isinstance(state, dict) or any(not isinstance(state.get(k), str)
                or not state[k] for k in ("hamiltonian", "wavefunctions")):
            raise ValueError("GATE tangential_state_identity: current SC Hamiltonian/rotation identity missing")
    else:
        state = dict(wavefunctions=source, hamiltonian=hashlib.sha256(
            (source + census["energy_sha256"]).encode()).hexdigest())
    recipe = meta.tangential_recipe
    cent_bytes = np.asarray(centroid_indices, np.int64).tobytes()
    fft_grid = getattr(meta, "fft_grid", None)
    fft_tuple = None if fft_grid is None else tuple(int(v) for v in fft_grid)
    mu_basis = getattr(meta, "mu_basis", None)
    if mu_basis is None and mu_bases is not None and len(mu_bases) > 0:
        mu_basis = mu_bases[0]
    lat_c = None if mu_basis is None else getattr(mu_basis, "lattice", None)
    if lat_c is not None and fft_tuple is not None:
        lat_c_tuple = tuple(int(v) for v in lat_c)
        if lat_c_tuple != fft_tuple:
            cent_bytes += np.asarray(lat_c_tuple, dtype="<i8").tobytes()
    identity = dict(iteration_id=str(label), hamiltonian=state["hamiltonian"],
        wavefunctions=state["wavefunctions"], energies=census["energy_sha256"],
        occupations=census["occupation_sha256"],
        centroids=hashlib.sha256(cent_bytes).hexdigest(),
        recipe_hash=recipe["recipe_hash"], gate_hash=recipe["gate_hash"])
    if mu_bases is not None and len(mu_bases) > 1 and mu_bases[1] is not None:
        basis_t = mu_bases[1]
        if fft_tuple is not None and getattr(basis_t, "lattice", None) is not None:
            from file_io.tangential_store import _basis_digest
            identity["centroids_transverse"] = _basis_digest(basis_t, fft_tuple)
        else:
            identity["centroids_transverse"] = hashlib.sha256(
                np.asarray(basis_t.canonical_indices, dtype="<i4").tobytes()
            ).hexdigest()
    if config is not None or coulomb_sha256 is not None or v_bispinor_sha256 is not None:
        from file_io.tagged_arrays import coulomb_policy_digest
        cp_dig = coulomb_policy_digest(
            config if config is not None else {},
            meta,
            v_q_sha256=coulomb_sha256,
            v_bispinor_sha256=v_bispinor_sha256,
        )
        identity["coulomb_policy_digest"] = cp_dig["digest"]
        if cp_dig["policy"].get("sys_dim"):
            identity["sys_dim"] = cp_dig["policy"]["sys_dim"]
        if coulomb_sha256:
            identity["coulomb_sha256"] = str(coulomb_sha256)
        if v_bispinor_sha256:
            identity["v_bispinor_sha256"] = str(v_bispinor_sha256)
    if int(meta.nspinor) == 4:
        # A bank, model or sector store built on another bispinor carrier
        # (before 2026-11-11: the normalized four-component charge) refuses.
        from common.four_current_model import PAULI_FOUR_CURRENT_REPRESENTATION
        identity["four_current_carrier"] = PAULI_FOUR_CURRENT_REPRESENTATION
    from .gw_config import band_tail_identity
    identity.update(band_tail_identity(config, sigma_sum=False))
    if str(label).startswith("sc_"):
        # The SC state labels do not name the WFN (bind_tangential_sc_identity),
        # so an SC map's bank, model and sector manifest bind the source WFN's
        # fingerprint here (the dipole provenance's): a rerun reuses them only
        # on the same WFN, never on energies alone.
        identity["wfn"] = source
    return identity


def _coulomb_resource(value, meta, sym, mesh_xy):
    """The bare V parents' resource: the operator (resident or staged ``VSource``), named by token and digest.

    ``value`` is the packed bare V (a ``QirrOperator`` on the run's q wedge,
    a full-q face [Q,mu_p,mu_p], or a host/disk-staged ``VSource`` /
    ``QHostSpill`` / ``QDiskSpill`` / ``DiskVStaticSource``), Ry; its wedge
    rows are the parents.  The response owner roots the parents straight from
    this operator (``response_bank._coulomb_roots`` or 1-q
    ``_coulomb_roots_staged_1q``).  The identity is a device digest of the
    packed parents, bit-identical across resident, host, and disk tiers.
    """
    from common import collectives as _coll
    from symmetry_maps import QirrOperator
    from .response_bank import _operator_token, operator_digest
    from .v_source import VSource, is_v_source
    basis = meta.mu_basis
    qids = np.asarray(sym.q_irr_full_idx, np.int64)
    op = QirrOperator.of(value)
    if op.n_full != meta.nk_tot or tuple(op.values.shape[1:]) != (basis.n_packed, basis.n_packed):
        raise ValueError("GATE tangential_coulomb: expected the packed bare V")
    v_vals = op.values
    is_non_resident = (
        (is_v_source(v_vals) and not v_vals.is_resident)
        or _coll.is_host_spill(v_vals)
        or hasattr(v_vals, "read_q")
    )
    # The parents' rows are one object for the run (the wedge's own values, or
    # one gather/row-view of a whole-zone operator), so the held roots and the
    # digest are reused by every SC map.
    held = _PARENT_ROWS.get("V")
    if held is None or held[0] is not v_vals or held[1] != tuple(qids.tolist()):
        if is_non_resident:
            v_src = VSource.of(v_vals)
            if np.array_equal(qids, np.asarray(op.full_rows)):
                rows_obj = v_src
            elif op.is_whole_zone():
                rows_obj = v_src.select_rows(qids.tolist())
            else:
                raise ValueError(
                    "QirrOperator.at_rows: rows other than the wedge's representatives need the unfold"
                )
        else:
            raw_rows = op.at_rows(qids)
            rows_obj = raw_rows.source if is_v_source(raw_rows) else raw_rows
        held = _PARENT_ROWS["V"] = (v_vals, tuple(qids.tolist()), rows_obj)
    rows = held[2]
    return dict(path=None, dataset=None, basis="canonical", q_irr_full_idx=qids.tolist(),
                sha256=operator_digest(rows, mesh_xy), operator=_operator_token(rows))


#: The bare V of this run and its parent rows (one entry).
_PARENT_ROWS: dict = {}


def release_coulomb_cache():
    """End the screening cache's lifetime while preserving caller-owned arrays."""
    from . import response_bank
    _PARENT_ROWS.clear()
    response_bank.release_coulomb_cache()


def _bank_residence(meta, config, *, mesh_xy, sym, root, label, photon, mu_bases=None,
                    room_bytes: int | None = None, host_budget_bytes: int | None = None):
    """Keep this map's bank on the devices when it fits, else in host memory.

    The bank is written once and read back once by the constructor; the file
    exists only because the producer is frequency-major and the constructor
    parent-major. It stays resident when (1) the resident payload R and one
    complete read copy fit in half of the available device budget (R4's
    q-local margin), and (2) the constructor's own route admission, with R
    live, still selects local parents, so residency never changes the route.
    ``photon`` is the photon layout of a full bispinor bank (else None); its
    sector constructor route must likewise be unchanged. Otherwise the payload
    goes to the host tier when it takes at most half of this process's
    host budget (``host_bytes_per_process``), else to one file per rank
    (both SlabIO's streamed tier); the devices then hold only the span being
    read. The shared scratch file is left for a W export (``write_w`` re-reads
    the bank after the constructor), a requested distributed layout, and a
    per-rank file the disk or quota refuses on any rank.
    Returns ``(payload or None, receipt)``; a device payload's R is reserved
    (``receipt["stage"]``) and the caller keeps it in ``ledger.live_stages``
    until it is released.
    """
    from file_io.tangential_store import ResidentBankPayload, tangential_bank_payload_bytes
    from .tangential_constructor import constructor_route

    from .tangential_directions import line_width_bounds
    ledger = meta.tangential_capacity
    ordered = bool(photon) or not bool(sym.trs_allowed)
    nq = len(np.asarray(sym.q_irr_full_idx))
    carrier = (
        getattr(meta.mu_basis, "n_packed", meta.mu_basis.n_canonical)
        if photon is None else photon.packed_extent
    )
    R = tangential_bank_payload_bytes(meta, recipe=meta.tangential_recipe,
                                       ordered=ordered, nq=nq, mesh_xy=mesh_xy,
                                       line_widths=line_width_bounds(meta, mesh_xy=mesh_xy,
                                           photon_bases=None if photon is None else mu_bases),
                                       photon_extent=None if photon is None else photon.packed_extent,
                                       photon_bases=None if photon is None else mu_bases,
                                       carrier=None if (config.debug.write_w or photon is not None) else carrier)
    receipt = dict(residence="file", payload_bytes_per_rank=R,
                   residence_bytes_per_rank=int(R),
                   payload_bytes_total=R * int(mesh_xy.size))
    if config.debug.write_w:
        receipt["reason"] = "write_w export"
        return None, receipt
    bank_label = str(root / "bank.h5")

    def _local_vmrss_bytes() -> int:
        try:
            with open("/proc/self/status", "r") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        return 0

    def host(reason):
        import jax
        from common.collectives import all_gather_processes, disk_q_spill_policy
        if disk_q_spill_policy() == "on":
            receipt.update(
                residence="rank_file",
                reason=reason + "; LORRAX_DISK_Q_SPILL=1 forces per-rank files",
            )
            return ResidentBankPayload(mesh_xy, carrier=carrier, label=bank_label,
                                       memory_kind="file", root=root), receipt
        from common.stage_plan import resolve_host_budget, resolve_room
        host_avail = resolve_host_budget("tangential.bank_residence", host_budget_bytes=host_budget_bytes)
        rss_max = int(np.max(np.asarray(
            all_gather_processes(np.asarray(_local_vmrss_bytes(), dtype=np.int64))
        )))
        total_est = host_avail + rss_max
        # Cap host-tier bank at <= 30% of available host RAM and keep projected
        # total RSS <= 45% of node share so ResidentBankPayload + StreamedBank
        # stay bounded (~10-15 GB/rk on Perlmutter).
        host_cap = min(
            int(0.30 * float(host_avail)),
            max(0, int(0.45 * float(total_est)) - rss_max),
        )
        if jax.default_backend() == "cpu":
            _cpu_room = float(resolve_room("tangential.bank_residence", room_bytes=room_bytes)[0])
            host_cap = min(host_cap, max(0, int(0.30 * _cpu_room)))
        receipt["half_host_budget_bytes_per_rank"] = host_cap
        receipt["host_rss_bytes_per_rank"] = rss_max
        if R > receipt["half_host_budget_bytes_per_rank"]:
            # Read once by the same ranks in the same layout: one file per rank
            # (SlabIO's streamed tier), not the shared bank.h5.
            receipt.update(residence="rank_file", reason=reason + "; payload exceeds host-tier "
                           "budget; per-rank files")
            return ResidentBankPayload(mesh_xy, carrier=carrier, label=bank_label,
                                       memory_kind="file", root=root), receipt
        receipt.update(residence="host", reason=reason + "; host tier")
        return ResidentBankPayload(mesh_xy, carrier=carrier, label=bank_label,
                                   memory_kind="host", root=root), receipt

    both = ledger.preview(resident_bytes_per_rank=2 * R, workspace_bytes_per_rank=0,
                          concurrent_with=())
    receipt["half_budget_bytes_per_rank"] = both["available_device_bytes_per_rank"] // 2
    if both["aggregate_bytes_per_rank"] > receipt["half_budget_bytes_per_rank"]:
        return host("payload and one read copy exceed half the device budget")
    if photon is not None:
        from .tangential_sectors import sector_execution
        route = lambda upstream: sector_execution(meta, config, mu_bases, nq,
                                                  mesh_xy=mesh_xy, upstream=upstream)[0]
    else:
        route = lambda upstream: constructor_route(
            meta, config, meta.tangential_recipe, mesh_xy=mesh_xy, ledger=ledger,
            upstream=upstream, ordered=ordered, odd_moments=ordered, nq=nq)[0]
    without = route(())
    if photon is None and without != "local":
        return host("face constructor spills bank to host")
    stage = f"bank_resident.{label}"
    # Probe route stability using a non-booking preview row so falling back to
    # host never leaks a ledger.reserve() entry or memory.book() charge.
    accepted = getattr(ledger, "_accepted", None)
    if isinstance(accepted, dict) and stage not in accepted:
        probe_row = ledger.preview(
            resident_bytes_per_rank=R, workspace_bytes_per_rank=0, concurrent_with=(),
        )
        accepted[stage] = probe_row
        try:
            execution = route((stage,))
        finally:
            accepted.pop(stage, None)
    else:
        execution = route((stage,))
    # The constructor must keep the layout it would have chosen without the
    # payload live (and for scalar banks, stay on local parents), so residency
    # never changes the route or pins a multi-GB bank across a face constructor.
    if execution != without:
        return host("constructor would change route with the payload live")
    if photon is None and execution != "local":
        return host("face constructor spills bank to host")
    ledger.reserve(stage, resident_bytes_per_rank=R, workspace_bytes_per_rank=0,
                   concurrent_with=())
    receipt.update(residence="device", stage=stage,
                   reason="payload, one read copy and the unchanged constructor route fit")
    return ResidentBankPayload(mesh_xy, carrier=carrier, label=bank_label), receipt


#: The device-resident scalar model of this process's latest SC map (at most
#: one). It lives from its constructor through the map's head and Sigma and,
#: on the accepted final map, the W0 persist; the next map's entry
#: (``sc_iteration.gw_iteration_map``, before the wavefunction rotation and
#: the Hartree rebuild, which no planner prices it against) or the end of the
#: SC run releases it (:func:`release_resident_model`).
_RESIDENT_MODEL: list = []


def release_resident_model():
    """Release the latest SC map's device-resident scalar or CC sector model, if any."""
    while _RESIDENT_MODEL:
        _RESIDENT_MODEL.pop().release()


def hold_resident_model(model, meta, nbytes, *, stage):
    """Keep an SC map's resident CC sector model live, as the scalar model is.

    ``mpa.sector_sigma.compute_sector_sigma`` releases TT and CT after Sigma
    and hands CC here: the accepted final map's W0 persist reads it
    (``mpa.sector_sigma.sector_static_wc``).  Its ``nbytes`` stay reserved
    as ``stage``; :func:`release_resident_model` releases it.
    """
    ledger = meta.tangential_capacity
    ledger.reserve(stage, resident_bytes_per_rank=int(nbytes),
                   workspace_bytes_per_rank=0, concurrent_with=ledger.live_stages)
    ledger.live_stages = (*ledger.live_stages, stage)
    _RESIDENT_MODEL.append(model)


def _scalar_model_residence(meta, nq, width, *, mesh_xy, root, identity):
    """Keep an SC map's scalar model on the devices when it fits.

    The model file of an SC map has three readers in the same process: the
    head, Sigma and, on the accepted final map, the W0 persist
    (``gw.mpa.sigma.tangential_static_wc``); no later run reads it (SC
    scratch never serves a restart). It stays resident under the sector
    models' admission (``tangential_store.admit_resident_model``): R, its
    bytes at the stored K extent's bound (``model_column_bound`` of the
    constructor's column width), and one copy fit in half of the device
    budget beside the live stages. The constructor has finished when this is
    asked, so its route cannot change; Sigma and the W0 persist price R, so
    their results match the file route bit for bit where their panel schedule
    is unchanged. Otherwise model.h5 is written as before. Returns ``(model or None, receipt)``; a resident R is reserved as
    ``receipt["stage"]`` and the model is held for :func:`release_resident_model`.
    """
    from file_io.tangential_store import (ResidentSectorModel, admit_resident_model,
                                           model_column_bound)
    ledger = meta.tangential_capacity
    R = ResidentSectorModel.payload_bytes(mesh_xy, nq, meta.mu_basis.n_canonical,
                                          model_column_bound(meta, width))
    receipt = admit_resident_model(
        ledger, R, f"scalar_model.{identity['iteration_id']}.{len(ledger.entries)}",
        ledger.live_stages)
    if receipt["residence"] != "device":
        return None, receipt
    model = ResidentSectorModel(mesh_xy, label=str(root / "model.h5"))
    release_resident_model()
    _RESIDENT_MODEL.append(model)
    return model, receipt


def _release_bank_file(path):
    """Unlink this run's link to a committed map's file-tier bank.

    At production shape the bank is the run's largest file:
    N_q (2 N_dense + N_moments) N_mu^2 16 B plus the line panels, 1.26e12 B at
    Fe 20^3 (1062 parents, 1796 centroids). A resume directory's bank may be
    hard-linked from another attempt; only this link goes, and the link count
    is returned with the bytes so the receipt says whether space was freed.
    Returns ``None`` when there is no file.  Rank 0 alone looks: a per-rank
    ``exists()`` raced its unlink, and a late rank skipped the release while
    the others waited in it (the Na SC hang on a cold cache, CPU P4).
    """
    import os
    from common.collectives import rank0_transaction

    def unlink():
        if not os.path.exists(path):
            return None
        stat = os.stat(path)
        os.unlink(path)
        return dict(bytes=int(stat.st_size), links=int(stat.st_nlink))
    return rank0_transaction(path, stage="tangential.bank.release", write=unlink,
                             return_value=True)


#: The per-map scratch generation ``screen_tangential_poles`` creates under an SC
#: label (bank, Coulomb staging, constant and receipts); a run directory from
#: before the rename holds them under the old suffix (runtime.renames.DISK_NAMES).
_MANAGED_SCRATCH = r"sc_[0-9]{4}" + suffix_pattern("_tangential")
#: Set once this process has swept earlier processes' streamed stores (prepare_output).
_SWEPT: list = []


def retain_iteration_scratch(run_dir, label, *, print_fn=print):
    """Collectively keep only map ``label``'s tangential scratch generation.

    Each SC map screens into its own ``sc_NNNN_tangential/``, and a file-tier
    bank there is the payload of ``tangential_bank_payload_bytes`` (about
    0.27 TB on Fe 8^3), so without this the scratch grows linearly in maps.  The caller invokes it
    only after the current map's model has been built, consumed by Sigma and
    passed the Sigma gates, so a failure keeps the last usable generation, and
    the current one survives convergence for constructor resume.  Only exact
    managed names are eligible; scanning rather than removing only ``N-1``
    also clears stale later maps of a longer earlier run, through the shared
    managed-artifact removal owner.  Run-lifetime artifacts (the photon route's static
    reference) live beside the generations, never inside one.
    """
    import os
    from .qsgw_utils import remove_managed

    root = os.path.abspath(os.fspath(run_dir))
    removed = remove_managed(
        root, _MANAGED_SCRATCH,
        keep=[os.path.join(root, f"{label}{suffix}") for suffix in disk_names("_tangential")],
        barrier_tag=f"tangential.scratch.retain.{label}", print_fn=print_fn)
    if removed:
        log.debug(f"  tangential scratch: retained {label}; discarded: "
                 + ", ".join(sorted(removed)))
    return tuple(sorted(removed))


def _tangential_tables(meta, sym, centroid_indices, lattice):
    """Build raw-parent tables through the canonical symmetry service.

    ``centroid_indices`` ``(n, 3)`` are rows on ``lattice`` (the basis's)."""
    from symmetry_maps import (QirrTables, centroid_source_map_and_wrap,
                               bgw_integer_q_to_fractional)
    perm, wraps = centroid_source_map_and_wrap(
        np.asarray(centroid_indices), sym.sym_matrices, sym.translations,
        np.asarray(lattice), extend_trs=True)
    qt = QirrTables(irr_idx_q=sym.irr_idx_q, sym_idx_q=sym.sym_idx_q,
        q_irr_frac=bgw_integer_q_to_fractional(
            sym.q_irr_kgrid_int, (meta.nkx, meta.nky, meta.nkz)),
        sym_perm=perm, L_table=wraps, n_sym_spatial=len(sym.sym_matrices))
    return dict(qirr=qt, q_irr_full_idx=np.asarray(sym.q_irr_full_idx, np.int64), sym=sym)


def compile_w_model_ahead(config, meta, sym, mesh_xy):
    """Submit the scalar tangential W model's shape-fixed compiles before the zeta fit.

    H = V^(1/2) of the bare V's parents takes its shape from the centroid
    basis and the q wedge and compiles on a helper thread
    (``common.jax_compile_cache.compile_ahead``) while the zeta fit and V run,
    instead of when the bank first needs it.
    """
    from .gw_config import uses_full_bispinor_tangential
    if config.sigma.w_model != "tangential" or uses_full_bispinor_tangential(config):
        return
    from .response_bank import compile_coulomb_roots_ahead
    compile_coulomb_roots_ahead(meta, config, mesh_xy, len(sym.q_irr_full_idx))


def _tangential_stage4_peak_with_f(wfns, meta, mesh_xy, *, wfns_extra=None, mu_bases=None) -> float:
    """Estimated Stage 4 (tangential pole fit) per-rank GPU peak with live ``F``: ``F + V + ritz_1q_ws``.

    Shares :func:`gw.screening.tangential_stage4_ritz_1q_ws` with :mod:`common.memory_plan`. A scalar
    run with time reversal is priced on its recipe's directions (``tangential_fit_bytes``).
    """
    from .screening import psi_face_bytes_per_rank, tangential_fit_bytes, tangential_stage4_ritz_1q_ws
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    recipe = getattr(meta, "tangential_recipe", None) or {}
    even = mu_bases is None and bool((recipe.get("census") or {}).get("trs_allowed", False))
    if mu_bases is not None and len(mu_bases) >= 2:
        mu = max(int(mu_bases[0].n_packed), 3 * int(mu_bases[1].n_packed))
    else:
        mu = int(meta.mu_basis.n_packed)
    f_bytes = psi_face_bytes_per_rank(wfns, mesh_xy)
    if wfns_extra is not None and wfns_extra is not wfns:
        f_bytes += psi_face_bytes_per_rank(wfns_extra, mesh_xy)
    m_bytes = 16.0 * float(mu) * float(mu) / float(ranks)
    if not even:
        return float(f_bytes) + m_bytes + tangential_stage4_ritz_1q_ws(mu, px, py)[1]
    from .tangential_directions import port_extent
    from .tangential_execution import constructor_side_upper_bound
    side = constructor_side_upper_bound(recipe, ordered=False, odd_moments=False, logical_n=mu,
                                        column_extent=port_extent(mesh_xy))
    import distrib_la
    from common.gpu_utils import device_budget_bytes
    return float(f_bytes) + m_bytes + tangential_fit_bytes(
        mu, px, py, n_q=int(meta.nk_tot), trs_allowed=True, columns=side, room=device_budget_bytes(),
        platform=distrib_la.mesh_platform(mesh_xy))


def screen_tangential_poles(wfns, V_q, meta, config, *, mesh_xy, sym,
                        centroid_indices, run_dir, label, wfn,
                        wfn_fingerprint_binding, tensors_filename, occupation_state, print_fn,
                        head_resolver=None, mpa_plan=None, iteration_head_response=None,
                        material_class=None, wfns_transverse=None,
                        bispinor_v_q_path=None, mu_bases=None,
                        photon_g0_vectors=None, photon_head_cache=None,
                        photon_head_state=None, bank_source=None,
                        host_staging_plan=None, V_q_scr=None,
                        room_bytes: int | None = None, stage_plan=None):
    """Build current W; only one-shot models may use ISDF restart membership.

    SC labels own separate map scratch. ``restart`` may restore the invariant
    ISDF basis, but never skips the current response or W construction.
    """
    source_wfn = None
    diagrams = str(getattr(config.screening.diagrams, "value", config.screening.diagrams))
    if diagrams != "w_rpa" and bank_source is None:
        raise ValueError("GATE tangential_response_source: a non-RPA diagram requires its own "
                         "sample, derivative, moment and head source")
    from .gw_config import uses_full_bispinor_tangential
    photon = uses_full_bispinor_tangential(config)
    if photon and int(meta.nspinor) != 4:
        raise ValueError("GATE tangential_sectors: full_tangential requires four-spinor metadata")
    photon_layout = None
    if photon:
        from .photon_layout import PhotonBasisLayout
        if wfns_transverse is None or bispinor_v_q_path is None or mu_bases is None:
            raise ValueError("GATE tangential_sectors: both current-map endpoint bundles and photon V are required")
        photon_layout = PhotonBasisLayout.from_centroid_extents(
            mu_bases[0].n_logical, mu_bases[1].n_logical, mesh_xy)
    if config.debug.write_w or config.write_poles:
        source_wfn = getattr(wfn, "path", None)
        if source_wfn is None or not str(source_wfn).strip():
            raise ValueError("GATE tangential_output: write_w/write_poles require the source WFN path before screening")
    # A time-reversal-broken metal runs on this route (METAL 2026-09-16): the
    # ordered bank keeps both particle-hole orientations with the odd channel
    # (8d3ad5fe) and its kernels return the physical orientation FT_q[chi]
    # (86307cff), carrying both orientations with fractional occupations.
    if material_class == "metal" and not bool(getattr(sym, "trs_allowed", True)):
        log.info("  tangential screening: time-reversal-broken METAL; ordered bank "
                 "(both orientations, odd channel) with fractional occupations")
    from .ppm_pipeline import observing_window_source, publish_window_source
    if not photon and observing_window_source():
        # The held inputs of TD-aGW's tangential refit (this stage re-run at the
        # window's populations, tdagw.dynsig.spm_screening); one empty list test
        # when no ppm_pipeline.observe_window_sigma_source block is open.
        publish_window_source(screening_inputs=dict(
            wfns=wfns, V_q=V_q, meta=meta, config=config, kwargs=dict(
                mesh_xy=mesh_xy, sym=sym, centroid_indices=centroid_indices, run_dir=run_dir,
                label=label, wfn=wfn, wfn_fingerprint_binding=wfn_fingerprint_binding,
                tensors_filename=tensors_filename, occupation_state=occupation_state,
                print_fn=print_fn, head_resolver=head_resolver, mpa_plan=mpa_plan,
                iteration_head_response=iteration_head_response,
                material_class=material_class,
                host_staging_plan=host_staging_plan)))
    with timing.section("spole.screening_setup"):
        from file_io.tangential_store import initialize_tangential_bank
        from file_io.tagged_arrays import register_tangential_restart_member
        from .tangential_recipe import tangential_restart_handle
        from .tangential_constructor import construct_tangential_poles
        from .w_isdf import produce_w_bank, compute_response_moments

        started = time.monotonic()
        recipe, ledger = meta.tangential_recipe, meta.tangential_capacity
        # This is the top-level map boundary. All upstream V/psi carriers are
        # inherited; no newly allocated bank/constructor arrays exist yet.
        # (The SC map entry already released the previous map's resident model.)
        ledger.live_stages = ()
        if occupation_state is not None:
            from common.collectives import replicate_to_mesh
            occupations = np.asarray(occupation_state.f_kn, np.float64)
            if occupations.shape != wfns.occ.shape:
                raise ValueError("GATE tangential_occupations: supplied current state does not match carrier")
            wfns = dataclasses.replace(wfns, occ=replicate_to_mesh(occupations, mesh_xy))
            if photon:
                wfns_transverse = dataclasses.replace(wfns_transverse, occ=wfns.occ)
        # Compute screened Coulomb / bispinor V digests BEFORE tangential_restart_handle
        # and sector/bank resume so sys_dim, V_q_scr, v_q_bispinor, zeta_cutoff, and
        # coulomb_policy are unconditionally bound into `identity` (closes P0-3 & P0-4).
        if not photon and V_q is not None:
            from .gw_init_vcoul import resolve_screened_coulomb
            V_q_for_dyson, _ = resolve_screened_coulomb(
                V_q, V_q_scr=V_q_scr, config=config, meta=meta,
                tensors_filename=tensors_filename, mesh_xy=mesh_xy,
            )
        else:
            V_q_for_dyson = V_q
        coulomb = None if (photon or V_q_for_dyson is None) else _coulomb_resource(V_q_for_dyson, meta, sym, mesh_xy)
        v_bispinor_sha256 = None
        if photon and bispinor_v_q_path is not None:
            from .v_q_bispinor import ResidentBispinorV
            if isinstance(bispinor_v_q_path, ResidentBispinorV):
                v_bispinor_sha256 = bispinor_v_q_path.digest()
            elif bispinor_v_q_path:
                from file_io.commit_state import rank0_read_payload as _r0_v_sha
                from file_io.tagged_arrays import file_content_sha256 as _file_sha256
                v_bispinor_sha256 = _r0_v_sha(
                    bispinor_v_q_path,
                    stage="tangential.v_bispinor_sha256",
                    read=lambda: _file_sha256(bispinor_v_q_path),
                    mesh=mesh_xy,
                )
        identity = tangential_identity(
            wfns, meta, label=label, wfn=wfn,
            binding=wfn_fingerprint_binding, centroid_indices=centroid_indices,
            config=config,
            coulomb_sha256=(None if coulomb is None else coulomb["sha256"]),
            v_bispinor_sha256=v_bispinor_sha256,
            mu_bases=(mu_bases if photon else None),
        )
        if bank_source is not None:
            identity.update(bank_source["identity"]())
        sc_scratch = str(label).startswith("sc_")
        if config.restart and tensors_filename is not None and not sc_scratch and not photon:
            handle = tangential_restart_handle(tensors_filename,
                expected_identity=identity, meta=meta, mesh_xy=mesh_xy, print_fn=print_fn)
            if handle is not None:
                result = dict(tangential=handle)
                from .gw_config import HeadCorrection
                if config.head.correction is not HeadCorrection.OFF:
                    from .tangential_head import build_tangential_head
                    head, iteration_head = build_tangential_head(
                        handle, None, V_q_for_dyson, wfns, meta, config, mesh_xy=mesh_xy, wfn=wfn,
                        response=(bank_source["head"]() if bank_source is not None
                                  else iteration_head_response), head_resolver=head_resolver,
                        plan=mpa_plan, material_class=material_class, occupation_state=occupation_state)
                    result.update(mpa_head=head, iteration_head=iteration_head)
                    _record_receipt(Path(handle["path"]).parent, "head", head)
                # The export is written only once the map is complete, so an
                # export on disk always implies a finished head.  Under SC
                # this branch is unreachable (``sc_scratch`` skips restart).
                if config.debug.write_w or config.write_poles:
                    from file_io.tangential_store import export_tangential_outputs
                    with timing.section("spole.outputs"):
                        export_tangential_outputs(handle, meta=meta, config=config,
                            mesh_xy=mesh_xy, source_wfn=source_wfn,
                            run_dir=run_dir, label=label, print_fn=print_fn,
                            tables=_tangential_tables(meta, sym, centroid_indices,
                                                      meta.mu_basis.lattice))
                return result
        root = run_dir_entry(Path(run_dir).resolve(), str(label) + "_tangential")
        from common.collectives import rank0_transaction
        from file_io.commit_state import assert_committed

        def prepare_output():
            # Only rank zero reads the small completion marker, on the compute
            # node. The transaction owner broadcasts any refusal to every rank.
            # An interrupted run's directory keeps what authenticates for this
            # map and loses the rest: a published sector handle is reused, a
            # complete bank resumes the constructor, anything else is rebuilt.
            from file_io.commit_state import GUARD_SETTLE_S, open_h5_settled
            import h5py
            from file_io.slab_io import remove_stale_streamed_banks
            # A per-rank streamed store is unlinked as soon as it is opened, so its bytes
            # die with the process, SIGKILL included; only older code, or a kill between
            # open and unlink, leaves files, so the first map of a process removes every
            # generation's leftovers before it creates any.
            stale = remove_stale_streamed_banks(
                [root / "streamed_bank"] if _SWEPT else
                [p / "streamed_bank" for suffix in disk_names("_tangential")
                 for p in Path(run_dir).resolve().glob("*" + suffix)])
            _SWEPT.append(True)
            if stale:
                log.warning("tangential output: removed streamed stores left by an earlier "
                            "process: " + " ".join(stale),
                            extra=message("tangential_stale_stores_removed",
                                          lines=("left behind by an earlier process; "
                                                 "nothing of this run is lost",)))
            model = root / "model.h5"
            if photon and (root / 'sectors.json').exists():
                if _published_sector_handle(root, identity) is not None:
                    log.info(f"tangential output: authenticated sector manifest retained at {root}; reusing it")
                    return "published"
            complete, bound = False, None
            if model.exists():
                try:
                    with open_h5_settled(model, "r", settle_s=GUARD_SETTLE_S) as h5:
                        assert_committed(h5, path=model)
                        complete = "final_commit" in h5
                        raw = h5["header_json"][()] if complete else b"{}"
                    stored_header = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
                    bound = stored_header.get("identity")
                except (OSError, ValueError, KeyError, AttributeError):
                    complete = False
            if complete and (sc_scratch or config.restart) and not photon and bound == identity:
                # A head failure can leave a committed body before restart
                # membership is registered. Explicit restart may resume it;
                # the committed branch below still validates the full payload
                # against this identity and the current capacity ledger.
                _authenticate_committed_body(
                    stored_header, root, identity, recipe, coulomb["sha256"])
                log.info(f"tangential output: committed model of the current operator retained at {model}; reusing it")
                return "committed"
            if complete:
                log.info(f"tangential output: complete model retained at {model}; refusing rebuild")
                raise ValueError(f"GATE tangential_output: complete model {model}; use its compatible restart member or a fresh run directory")
            from .response_bank import _bank_strict_diagnostics
            if _authenticated_constructor_resume(
                root, identity, recipe, photon=photon,
                coulomb_sha256=(v_bispinor_sha256 if photon else (None if coulomb is None else coulomb['sha256'])),
                require_held=bool(
                    getattr(getattr(config, "debug", None), "write_w", False)
                    or _bank_strict_diagnostics(config)
                ),
            ):
                log.info(f"tangential output: authenticated complete bank retained at {root}; resuming constructor")
                stale = [name for name in (_SECTOR_OUTPUTS if photon else ())
                         if (root / name).exists()]
                for name in stale:
                    (root / name).unlink()
                if stale:
                    log.warning(f"tangential output: removed {' '.join(stale)} from {root}; "
                                "rebuilding this map's constructor",
                                extra=message("tangential_stale_outputs_removed"))
                return True
            if root.exists():
                removed = ' '.join(sorted(path.name for path in root.iterdir()))
                log.warning(f"tangential output: removed partial directory {root} "
                            f"({removed}); rebuilding this map",
                            extra=message("tangential_partial_output_removed"))
                shutil.rmtree(root)
            else:
                log.debug(f"tangential output: creating new directory {root}")
            root.mkdir(parents=True)
            return False

        resume_constructor = rank0_transaction(
            root, stage="tangential.prepare_output", write=prepare_output,
            return_value=True)
        if resume_constructor == "published":
            from common.collectives import agree_io_error
            handle, error = None, None
            try:
                handle = _published_sector_handle(root, identity)
                if handle is None:
                    raise ValueError(f"GATE tangential_output: sector manifest at {root} changed during reuse")
            except (OSError, ValueError) as exc:
                error = exc
            agree_io_error(error, path=root / 'sectors.json', stage='tangential.published_handle')
            _mark_photon_head(handle, config)
            published = dict(tangential=handle)
            if bank_source is not None and "rpa_artifacts" in bank_source:
                rpa_w, rpa_head = bank_source["rpa_artifacts"]()
                if rpa_w is not None:
                    published["_rpa_static_w"] = rpa_w
                if rpa_head is not None:
                    published["_rpa_static_head"] = rpa_head
            return published
        tables = _tangential_tables(meta, sym, centroid_indices, meta.mu_basis.lattice)
    if resume_constructor == "committed":
        coulomb = None
    resident = None
    try:
        with timing.section("spole.bank_setup"):
            resident, residence = (None, dict(residence="file", reason=(
                "committed model reused" if resume_constructor == "committed" else "authenticated resume")))
            if not resume_constructor:
                resident, residence = _bank_residence(
                    meta, config, mesh_xy=mesh_xy, sym=sym, root=root, label=label,
                    photon=photon_layout if photon else None, mu_bases=mu_bases,
                    room_bytes=(int(stage_plan.entry_room_bytes) if stage_plan is not None else room_bytes),
                    host_budget_bytes=(int(stage_plan.host_budget_bytes) * max(1, len(mesh_xy.local_devices)) if stage_plan is not None else None),
                )
            log.debug(f"tangential bank residence: {residence['residence']}; "
                     f"{residence['payload_bytes_per_rank'] / 2**30:.3f} GiB/rank, "
                     f"{residence['payload_bytes_total'] / 2**30:.2f} GiB total; {residence['reason']}"
                     if 'payload_bytes_per_rank' in residence else
                     f"tangential bank residence: file; {residence['reason']}")
            if "stage" in residence:
                ledger.live_stages = (residence["stage"],)
            bank = dict(path=str(root / "bank.h5") if resident is None else resident,
                        identity=identity, tables=tables, coulomb=coulomb, root=str(root),
                        host_staging_plan=host_staging_plan, wfns=wfns,
                        residence_bytes_per_rank=int(residence.get("residence_bytes_per_rank", 0)))
            if photon:
                bank.update(photon_layout=photon_layout, mu_bases=mu_bases,
                            bispinor_v_q_path=bispinor_v_q_path,
                            sector_tables=(tables, _tangential_tables(
                                meta, sym, mu_bases[1].canonical_indices, mu_bases[1].lattice)))
            if not resume_constructor:
                initialize_tangential_bank(bank["path"], meta=meta, tables=tables,
                    recipe=recipe, identity=identity, mesh_xy=mesh_xy,
                    **(dict(photon_layout=photon_layout, mu_bases=mu_bases) if photon else {}))
                if not getattr(bank["path"], "fits", True):
                    # The per-rank files could not reserve their bytes on some rank
                    # (agreed on every rank): the shared scratch file, as before.
                    _unfit_res = bank["path"]
                    resident = None
                    _unfit_res.release()
                    bank["path"] = str(root / "bank.h5")
                    residence = dict(residence, residence="file", reason="per-rank files refused "
                                     "by the filesystem (capacity); shared scratch file")
                    log.debug(f"tangential bank residence: file; {residence['reason']}")
                    initialize_tangential_bank(bank["path"], meta=meta, tables=tables,
                        recipe=recipe, identity=identity, mesh_xy=mesh_xy,
                        **(dict(photon_layout=photon_layout, mu_bases=mu_bases) if photon else {}))
            receipts = dict(identity=identity)
            if resume_constructor is True:
                receipts['bank'] = json.loads((root / 'bank_receipt.json').read_text())
                if not photon:
                    receipts['moments'] = json.loads((root / 'moments_receipt.json').read_text())
                receipts['constructor_resume'] = dict(
                    status='AUTHENTICATED_COMPLETE_BANK', source=str(root / 'bank.h5'))
            recorded = set()

            def record(stage, receipt):
                # EVERY RANK LEAVES THIS CALL THE SAME WAY.  A bare
                # ``process_index() == 0`` write raises on rank 0 alone (quota,
                # EIO on purge-eligible scratch) while ranks 1..P-1 walk into
                # the next collective and hang to walltime (INVARIANTS 21).
                # ``rank0_transaction`` does the same serial write and
                # broadcasts its verdict, exactly as the sibling write above.
                receipts[stage] = receipt
                recorded.add(stage)
                _record_receipt(root, stage, receipt)
        with timing.section("spole.bank"):
            if resume_constructor:
                log.debug('tangential bank: not produced; '
                         + ('committed model reused' if resume_constructor == 'committed'
                            else 'authenticated complete producer artifact reused'))
            elif bank_source is not None:
                sample_receipt, moment_receipt = bank_source["bank"](bank)
                record("bank", sample_receipt)
                record("moments", moment_receipt)
            elif photon:
                from .response_bank import compute_photon_bank
                record("bank", compute_photon_bank(wfns, wfns_transverse, meta, config,
                    mesh_xy=mesh_xy, sym=sym, mu_bases=mu_bases, layout=photon_layout,
                    occupation_state=occupation_state, sample_plan=recipe, bank_io=bank,
                    wfn=wfn, photon_g0_vectors=photon_g0_vectors,
                    wfn_fingerprint_binding=wfn_fingerprint_binding,
                    photon_head_cache=photon_head_cache,
                    photon_head_state=photon_head_state, print_fn=print_fn))
            else:
                record("bank", produce_w_bank(wfns, meta, config, mesh_xy=mesh_xy,
                    sym=sym, sample_plan=recipe, bank_io=bank, print_fn=print_fn))
        if not photon and not resume_constructor and bank_source is None:
            with timing.section("spole.moments", announce=True,
                                label="tangential response moments"):
                record("moments", compute_response_moments(wfns, meta, config,
                    mesh_xy=mesh_xy, sym=sym, bank_io=bank))
            moments_seconds = receipts["moments"].get("seconds", {})
            log.debug(f"Response quadrature: moments {receipts['moments'].get('correlation_count', 0)} "
                     f"correlations in {len(receipts['moments'].get('q_batches', ()))} q batch(es) "
                     f"of <= {receipts['moments'].get('q_width', 0)} parents; "
                     f"{moments_seconds.get('total', 0.0):.2f} s ("
                     + " ".join(f"{name}={moments_seconds[name]:.2f}" for name in
                                ("correlations", "coulomb", "dyson", "diagnostics", "io")
                                if name in moments_seconds) + ")")
        # The constructor owns scratch reads, actual pencil planning and the
        # final writer. It must query its own native workspace at the actual R.
        # W/dW and M1/M3 are distinct keyed datasets in the same scratch file.
        if resume_constructor == "committed":
            from file_io.tangential_store import validate_tangential_model
            model_path = root / "model.h5"
            result = dict(model=str(model_path), status="COMMITTED_MODEL_REUSED",
                          model_header=validate_tangential_model(
                              model_path, expected_identity=identity, mesh_xy=mesh_xy,
                              capacity=ledger),
                          model_residence=dict(residence="file", reason="committed model reused"))
        elif photon:
            from contextlib import ExitStack
            from .screening import vacate_psi_faces_for_class2
            from .tangential_sectors import construct_sector_poles
            est_s4_with_f = _tangential_stage4_peak_with_f(
                wfns, meta, mesh_xy, wfns_extra=wfns_transverse, mu_bases=mu_bases,
            )
            with ExitStack() as _vac_stack:
                _vac_stack.enter_context(vacate_psi_faces_for_class2(
                    wfns, mesh_xy,
                    estimated_peak_with_f=est_s4_with_f,
                    stage_label="tangential Stage 4 bispinor pole fit (charge)",
                ))
                if wfns_transverse is not None and wfns_transverse is not wfns:
                    _vac_stack.enter_context(vacate_psi_faces_for_class2(
                        wfns_transverse, mesh_xy,
                        estimated_peak_with_f=est_s4_with_f,
                        stage_label="tangential Stage 4 bispinor pole fit (transverse)",
                    ))
                result = construct_sector_poles(bank, meta, config,
                    mesh_xy=mesh_xy, output=str(root / "model.h5"), print_fn=print_fn)
            from lxkit import memory
            from .tangential_execution import route_summary
            rows = result.get("execution") or ()
            if rows:
                routes = [(row["sector"], row) for row in rows] + [("CT", rows[0]["joint"])]
                for name, row in routes:
                    memory.record_route(f"tangential sector constructor {name}", row["mode"],
                                        route_summary(row["mode"], row), warning=row.get("warning"))
                _print_eigh_stack_routes(print_fn)
        else:
            # Keep the scalar model on the devices when it fits unless an export
            # (write_w, write_poles) or a one-shot restart-tensor registration
            # requires model.h5 on disk. On the bank's file tier the model is
            # persisted too so a rerun reuses it instead of the released bank.
            from .gw_output import restart_tensor_writes_enabled
            need_restart_member = (
                tensors_filename is not None and not sc_scratch
                and restart_tensor_writes_enabled(config, tensors_filename))
            model_rule = None
            if (resident is not None
                    and residence.get("residence") == "device"
                    and not (config.debug.write_w or config.write_poles)
                    and (sc_scratch or not need_restart_member)):
                model_rule = partial(_scalar_model_residence, meta, mesh_xy=mesh_xy,
                                     root=root, identity=identity)
            with timing.section("spole.constructor", announce=True,
                                label="tangential constructor"):
                from .screening import vacate_psi_faces_for_class2
                for field in ("trim_input_gauge", "trim_coulomb_root_gauge"):
                    bank[field] = receipts.get("bank", {}).get(field)
                if (recipe.get("tail_compression") or {}).get("physical_support"):
                    # Also restored from the authenticated, matching producer on a
                    # constructor-only resume. A stale recipe cannot supply this bound.
                    bank["physical_support"] = receipts["moments"].get("physical_support")
                est_s4_with_f = _tangential_stage4_peak_with_f(wfns, meta, mesh_xy)
                with vacate_psi_faces_for_class2(
                    wfns, mesh_xy,
                    estimated_peak_with_f=est_s4_with_f,
                    stage_label="tangential Stage 4 pole fit",
                ):
                    result = construct_tangential_poles(bank, bank, meta, config,
                        mesh_xy=mesh_xy, output=str(root / "model.h5"), residence=model_rule)
            walls = dict(result.get("seconds", {}))
            rounds = walls.pop("rounds", 0)
            from lxkit import memory
            from .tangential_execution import route_summary
            route = result.get("execution")
            if route is not None:
                memory.record_route("tangential constructor", route["mode"],
                                    route_summary(route["mode"], route),
                                    warning=route.get("warning"))
            log.debug("Tangential constructor: "
                     + f"{rounds} round(s); seconds "
                     + " ".join(f"{name}={value:.2f}" for name, value in
                                sorted(walls.items(), key=lambda item: -item[1])),
                      extra=sidecar_record("tangential.constructor", rounds=rounds,
                                           seconds=dict(walls)))
            _print_eigh_stack_routes(print_fn)
        if resident is not None:
            # The model is committed; the constructor was the bank's last reader.
            _res_done = resident
            resident = None
            _res_done.release()
            ledger.live_stages = ()
        elif not photon and not config.debug.write_w:
            # The file tier likewise: model.h5 is committed, and only a write_w
            # export (and the photon Sigma's constant) would read the bank again.
            released = _release_bank_file(root / "bank.h5")
            if released is not None:
                residence = dict(residence, released=released)
                log.debug(f"tangential bank: scratch file released after the constructor "
                         f"({released['bytes'] / 2**30:.2f} GiB, {released['links']} link(s))")
    finally:
        if resident is not None:
            import sys as _sys_rel
            _unwinding = (_sys_rel.exc_info()[1] is not None)
            _res_leak = resident
            resident = None
            try:
                _res_leak.release()
            except BaseException as rel_exc:
                if not _unwinding:
                    raise
                log.warning(
                    f"tangential bank: suppressed secondary release error while unwinding: {rel_exc}"
                )
            ledger.live_stages = ()
    receipts["bank_residence"] = residence
    with timing.section("spole.screening_finalize", announce=True,
                        label="tangential receipts and head"):
        record("constructor", result)
        models = result["model_residence"]
        if "payload_bytes_per_rank" in models:
            log.debug(f"tangential {'sector models' if photon else 'model'}: {models['residence']}; "
                     f"{models['payload_bytes_per_rank'] / 2**30:.3f} GiB/rank"
                     f"{' bound' if photon else ''}; {models['reason']}")
        header = None if photon else result["model_header"]
        poles = _pole_counts(result, header, photon=photon)
        handle = (result['handle'] if photon else
                  dict(path=result["model"], identity=identity,
                       digest=header["digest"], K=list(header["K"])))
        if not photon and models.get("stage"):
            # Sigma and the final-map W0 persist read it; the next map releases it.
            handle["model_stage"] = models["stage"]
        if photon and sc_scratch and handle.get("model_stage"):
            # Sigma releases TT and CT; CC stays for the final-map W0 persist.
            handle["hold_charge_model"] = True
        # Device-resident sector models stay live until Sigma releases them.
        ledger.live_stages = (handle['model_stage'],) if handle.get('model_stage') else ()
        result = dict(tangential=handle)
        from .gw_config import HeadCorrection
        if photon:
            _mark_photon_head(handle, config)
        elif config.head.correction is not HeadCorrection.OFF:
            from .tangential_head import build_tangential_head
            head, iteration_head = build_tangential_head(
                handle, header, V_q_for_dyson, wfns, meta, config, mesh_xy=mesh_xy, wfn=wfn,
                response=(bank_source["head"]() if bank_source is not None
                          else iteration_head_response), head_resolver=head_resolver,
                plan=mpa_plan, material_class=material_class, occupation_state=occupation_state)
            result.update(mpa_head=head, iteration_head=iteration_head)
            record("head", head)
        if (config.debug.write_w or config.write_poles) and not photon:
            from file_io.tangential_store import export_tangential_outputs
            with timing.section("spole.outputs"):
                receipts["outputs"] = export_tangential_outputs(handle, meta=meta,
                    config=config, mesh_xy=mesh_xy, source_wfn=source_wfn,
                    run_dir=run_dir, label=label, tables=tables, print_fn=print_fn)
        # The member lives in the restart file, so it is registered exactly when
        # that file is written (one owner: gw_output.restart_tensor_writes_enabled).
        from .gw_output import restart_tensor_writes_enabled
        if (tensors_filename is not None and not sc_scratch and not photon
                and restart_tensor_writes_enabled(config, tensors_filename)):
            receipts["restart_member"] = register_tangential_restart_member(
                tensors_filename, handle["path"], expected_identity=identity,
                mesh_xy=mesh_xy, capacity=ledger)
        receipts["seconds"] = time.monotonic() - started
        receipts["handle"] = handle
        log.info(w_model_row(poles, _bank_samples(receipts.get("bank")),
                             receipts["seconds"], reused=resume_constructor),
                 extra=block("w_model", label="W model"))
        from file_io.tangential_store import atomic_write_text
        summary = root / "construction_receipt.json"
        # A recorded stage is already in its own ``<stage>_receipt.json``; the
        # summary names that file instead of encoding the stage a second time.
        compact = {key: (dict(file=key + "_receipt.json") if key in recorded else value)
                   for key, value in receipts.items()}
        rank0_transaction(
            summary, stage="tangential.construction_receipt",
            write=lambda: atomic_write_text(summary, _json(compact) + "\n"))
        if bank_source is not None and "rpa_artifacts" in bank_source:
            rpa_w, rpa_head = bank_source["rpa_artifacts"]()
            if rpa_w is not None:
                result["_rpa_static_w"] = rpa_w
            if rpa_head is not None:
                result["_rpa_static_head"] = rpa_head
        return result
