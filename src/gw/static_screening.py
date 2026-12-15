"""Static RPA screening for consumers without a dynamical W model.

The response and head kernels remain owned by screening and qsgw_head.
The returned body is flat q, in orbit-packed centroid order, XY sharded;
its Gamma-cell head is a separate HeadSample in the usual Coulomb units.
Work is the existing O(N^3) ISDF response and Dyson solve. Large carriers
retain the existing two-dimensional processor distribution on CPU and GPU.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache
import os

import numpy as np

from .gw_config import HeadCorrection, LorraxConfig, QPSolver, infer_material_class
from common.log import get_logger

log = get_logger(__name__)



def build_static_screened_w(wfns, V_q, *, config, meta, mesh_xy, sym=None,
                            centroid_indices=None, head_resolver=None, occupation_state=None,
                            tangential=None, quadrature=None,
                            host_staging_plan=None, tensors_filename=None,
                            allow_direct_w0: bool = False,
                            direct_w0_out: dict | None = None,
                            print_fn=print):
    """Return W(0) and its matching q→0 head from a live or retained state.

    ``wfns`` contains the authenticated WFN centroid faces and energies in
    Ry. Without ``tangential`` this is a direct Dyson solve, with no pole
    fit. A supplied model is the evaluated QSGW/one-shot state and is read
    through its existing synthesis owner. ``V_q`` is the matching bare
    QirrOperator (resident ``jax.Array`` or host/disk-staged ``VSource``).
    The response body and optional local-field head fold use the same
    transition manifold.  ``quadrature`` is the ``(quad, e_ref)`` static rule
    the caller already built (the GW driver's); ``None`` builds it here.
    When ``host_staging_plan`` selects ``"host_staged"`` (or ``V_q`` is
    already non-resident), routes through :func:`compute_screening_host_staged`
    so one-shot tangential static ``W0`` inherits 1-q ``disk_backed_v`` +
    host-staged streaming automatically.
    """
    if tangential is not None:
        # A retained model belongs to its evaluated map. Rebuilding from a
        # parent DFT WFN here would discard the QSGW state and change W.
        W = _tangential_static_body(
            tangential, V_q, meta=meta, mesh_xy=mesh_xy, print_fn=print_fn)
        return W, head_resolver.at(0.0j)
    if wfns is None:
        raise ValueError("Static Dyson screening requires wavefunction faces")
    from .gw_config import ComputeMode
    from .minimax_screening import build_static_quadrature
    from .screening import (
        ScreeningRequest,
        compute_screening,
        compute_screening_host_staged,
        screening_host_staging_plan_for_run,
    )
    from .qsgw_head import build_dft_head_response
    from .sc_iteration import finalize_screening_head
    from .v_source import VSource

    quad, e_ref = ((None, 0.0) if occupation_state is not None else quadrature
                   if quadrature is not None else build_static_quadrature(
                       wfns, config.minimax_config, print_fn=print_fn))
    request = ScreeningRequest(0.0j, "static")
    response = None
    if config.head.correction is not HeadCorrection.OFF:
        response = build_dft_head_response(
            wfns, np.asarray([0.0j]), input_dir=config.input_dir,
            mesh=mesh_xy, wfn=head_resolver.wfn, meta=meta, config=config,
            occupation_state=occupation_state)
    v_src = VSource.of(V_q)
    eff_plan = host_staging_plan
    if (eff_plan is None or eff_plan.mode != "host_staged") and not v_src.is_resident:
        eff_plan = screening_host_staging_plan_for_run(
            ComputeMode.COHSEX, config, meta, mesh_xy,
            wfns=wfns, V_q=V_q, sym=sym,
            iteration_head_response=response,
            tensors_filename=tensors_filename,
            _force_host_staged=True,
        )
    if eff_plan is not None and eff_plan.mode == "host_staged":
        from .gw_output import restart_tensor_writes_enabled
        _can_direct_w0 = bool(
            allow_direct_w0
            and tensors_filename is not None
            and restart_tensor_writes_enabled(config, tensors_filename)
        )
        if bool(eff_plan.disk_backed_w0) != _can_direct_w0:
            eff_plan = dataclasses.replace(eff_plan, disk_backed_w0=_can_direct_w0)
        roles = compute_screening_host_staged(
            wfns, V_q, [request], quad=quad, e_ref=e_ref,
            sym=sym, centroid_indices=centroid_indices, config=config,
            meta=meta, mesh_xy=mesh_xy, host_plan=eff_plan,
            allow_direct_w0=_can_direct_w0,
            tensors_filename=tensors_filename,
            iteration_head_response=response,
            occupation_state=occupation_state,
            print_fn=print_fn,
        )
        if direct_w0_out is not None and bool(roles.get("_w0_flushed_to_disk", False)):
            direct_w0_out["written"] = True
            if "_w0_direct_elapsed_s" in roles:
                direct_w0_out["elapsed_s"] = float(roles["_w0_direct_elapsed_s"])
    else:
        roles = compute_screening(
            wfns, V_q, [request], quad=quad, e_ref=e_ref,
            sym=sym, centroid_indices=centroid_indices, config=config,
            meta=meta, mesh_xy=mesh_xy, print_fn=print_fn,
            iteration_head_response=response, occupation_state=occupation_state,
            tensors_filename=tensors_filename)
    W = roles["static"]
    try:
        if response is None:
            head = head_resolver.at(0.0j)
        else:
            head = finalize_screening_head(
                response, roles, config=config, wfn=head_resolver.wfn,
                meta=meta, mesh_xy=mesh_xy, requests=[request],
                mode=ComputeMode.COHSEX).at(0.0j)
    finally:
        if isinstance(roles, dict):
            from common import collectives as _coll
            _gamma_rows = roles.pop("_gamma_rows", None)
            if isinstance(_gamma_rows, dict):
                for _g in _gamma_rows.values():
                    if _coll.is_host_spill(_g):
                        _coll.release_host_spill(_g)
                _gamma_rows.clear()
            roles.pop("_folded_head_terms", None)
    return W, head


def build_static_w_from_restart(filename, input_file, mesh_xy, *, print_fn=print):
    """Build missing static screening from authenticated WFN/centroid state.

    The restart supplies the ISDF basis and bare Coulomb; no GW or Sigma is
    evaluated and the source restart is never mutated. Returned W is in
    canonical file centroid order, flat q with P(None, x, y), and includes
    no rank-one head (the BSE loader inserts the returned head once).
    """
    from wfn_loader import WfnLoader
    from file_io import load_centroid_basis
    from .gw_init import prepare_band_metadata, prepare_isdf_and_wavefunctions
    from .head_correction import HeadResolver
    from .restart_q_storage import take_pre_unfold

    if not input_file:
        raise ValueError("GATE bse_static_w_inputs: missing input_file; supply the WFN/centroid deck")
    config = LorraxConfig.from_input_file(input_file, print_fn=print_fn)
    if config.bispinor:
        raise ValueError(
            "GATE bse_static_w_bispinor_sectors: missing screened W0 on a "
            "four-current restart; the BSE direct kernel has no packed "
            "CC/CT/TC/TT response handoff. Supply an authenticated stored "
            "charge W0 (a bispinor_gw = bare_transverse or full_tangential "
            "tangential run stores one); a scalar rebuild would omit the "
            "coupled sectors.")
    if config.qp_solver is QPSolver.SELF_CONSISTENT:
        raise ValueError(
            "GATE bse_static_w_sc_state: missing final-map W0 on a QSGW "
            "restart; the parent WFN is the DFT state. Supply final-map W0 "
            "or a restart generated from WFN_qp.h5 with matching dipoles.")
    with WfnLoader(config.paths.wfn_file, mesh=mesh_xy) as wfn:
        material_class = infer_material_class(wfn.occs)
        sym = wfn.symmetry()
        # Rows on any lattice: GW's own ISDF setup reads them (its face kernel
        # samples psi at rows / lattice) and the screening's q wedge and long-range
        # channels take meta.mu_basis.lattice; a bispinor deck refused above.
        basis = load_centroid_basis(config.paths.centroids_file, wfn.fft_grid, sym=sym)
        if not basis.orbit_closed:
            sym = sym.trivial_view()
        config = dataclasses.replace(config, restart=True, do_screened=True).with_band_request(
            wfn, print_fn)
        meta, bands, _ = prepare_band_metadata(
            basis.centroid_indices, config, mesh_xy, basis.n_rmu, print_fn, sym, wfn,
            lattice=basis.lattice)
        isdf = prepare_isdf_and_wavefunctions(
            cfg=config, wfn=wfn, sym=sym, meta=meta,
            centroid_indices=basis.centroid_indices, band_slices=bands,
            mesh_xy=mesh_xy, tmp_dir=os.path.dirname(filename),
            tensors_filename=filename, print0=print_fn)
        if isdf.wf_binding_charge is None:
            raise ValueError(
                "GATE bse_static_w_provenance: WFN/centroid receipt absent; "
                "regenerate the ISDF restart before rebuilding screening")
        from .efermi import solve_oneshot_occupations
        occupations = solve_oneshot_occupations(
            config, wfn, isdf.wf_bundle, material_class, mesh_xy=mesh_xy, print_fn=print_fn)
        resolver = HeadResolver(config, config.input_dir, wfn, sym, meta,
                                print_fn, mesh=mesh_xy)
        try:
            W, head = build_static_screened_w(
                isdf.wf_bundle, isdf.V_qmunu, config=config, meta=meta,
                mesh_xy=mesh_xy, sym=sym, centroid_indices=basis.centroid_indices,
                head_resolver=resolver, occupation_state=occupations,
                allow_direct_w0=False, print_fn=print_fn)
            from common import collectives as _coll
            _w_vals = getattr(W, "values", W)
            _w_restored = None
            if _coll.is_host_spill(_w_vals):
                _w_restored = _coll.restore_any_host_spill(_w_vals, consume=True)
                W = dataclasses.replace(W, values=_w_restored) if hasattr(W, "values") else _w_restored
            try:
                W_unfolded = W.unfold(mesh_xy)
            except BaseException:
                if (_w_restored is not None
                        and hasattr(_w_restored, "is_deleted")
                        and not _w_restored.is_deleted()):
                    _w_restored.delete()
                raise
            if (_w_restored is not None and W_unfolded is not _w_restored
                    and hasattr(_w_restored, "is_deleted") and not _w_restored.is_deleted()):
                _w_restored.delete()
            W = meta.mu_basis.unpack_axis(W_unfolded, -2)
            W = meta.mu_basis.unpack_axis(W, -1)
        finally:
            take_pre_unfold("W0_qmunu")
    log.info("BSE: built static RPA W(0) and q->0 head from authenticated WFN + centroids")
    return W, head, float(meta.cell_volume)


@lru_cache(maxsize=4)
def _add_1q_program(*, donate_rhs: bool):
    """Cached 1-q ``v_1q + wc_1q`` add; donates ``wc_1q`` in-place when unaliased."""
    import jax
    import jax.numpy as jnp

    return jax.jit(jnp.add, donate_argnums=(1,) if donate_rhs else ())


def _tangential_static_body(tangential, V_q, *, meta, mesh_xy, print_fn):
    """Evaluate the retained map at zero, using the sole pole synthesis owner."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import collectives
    from symmetry_maps import QirrOperator
    from .mpa.sector_sigma import sector_static_wc
    from .mpa.sigma import tangential_static_wc
    from .restart_q_storage import deposit_pre_unfold
    from .v_source import VSource

    V_op = QirrOperator.of(V_q)
    v_src = VSource.of(V_op.values)
    # Evaluated at V's q parents only: no full-q W is formed.  full_tangential
    # stores the CC sector (charge-sector W0; CT/TC/TT not stored).
    evaluate = (sector_static_wc if tangential.get("representation") == "sector-ordered-ph"
                else tangential_static_wc)
    wc = evaluate(tangential, meta, mesh_xy=mesh_xy, rows=V_op.full_rows)
    if tuple(wc.shape) != tuple(v_src.shape):
        raise ValueError(
            "GATE tangential_static_w: model Wc(0) has shape "
            f"{tuple(wc.shape)}; V_q is {V_op.n_wedge} parent q x "
            f"{tuple(v_src.shape[1:])}; the two must share one "
            "packed centroid carrier")
    if v_src.is_resident and not collectives.is_host_spill(wc):
        W0 = V_op.with_values(V_op.values + wc)
        del wc
    else:
        wc_src = VSource.of(wc)
        face = NamedSharding(mesh_xy, P(None, "x", "y"))
        nq = int(v_src.shape[0])
        _use_disk_w0 = (
            (v_src.tier == "disk" or wc_src.tier == "disk")
            and collectives.disk_q_spill_policy() != "off"
            and collectives.tier_pin_policy() not in ("gpu", "host")
        )
        if _use_disk_w0:
            _scratch_dir = None
            for _src_cand in (v_src.source, wc_src.source):
                _sc_dir = (
                    getattr(_src_cand, "scratch_dir", None)
                    or getattr(_src_cand, "_scratch_dir", None)
                )
                if not _sc_dir:
                    _sc_obj = getattr(_src_cand, "_scratch", None)
                    _sc_dir = (
                        getattr(_sc_obj, "scratch_dir", None)
                        or getattr(_sc_obj, "_scratch_dir", None)
                    )
                if _sc_dir and os.path.isdir(_sc_dir):
                    _scratch_dir = _sc_dir
                    break
                _p_cand = getattr(_src_cand, "path", None)
                if _p_cand:
                    _d_cand = os.path.dirname(os.path.abspath(os.fspath(_p_cand)))
                    if os.path.isdir(_d_cand):
                        _scratch_dir = _d_cand
                        break
            if _scratch_dir is None:
                _meta_tmp = getattr(meta, "tmp_dir", None)
                if _meta_tmp:
                    _scratch_dir = str(_meta_tmp)
            w0_spill = collectives.allocate_q_disk_spill(
                v_src.shape, np.complex128, face,
                scratch_dir=_scratch_dir, tag="tangential_w0",
            )
        else:
            w0_spill = collectives.allocate_q_host_spill(
                v_src.shape, np.complex128, face, preallocate=False,
            )
        try:
            import jax
            with v_src.open_session(q_order=range(nq)):
                for q in range(nq):
                    v_1q = wc_1q = w0_1q = None
                    try:
                        v_1q = v_src.read_1q(q, mesh_xy)
                        wc_1q = wc_src.read_1q(q, mesh_xy)
                        can_donate_wc = (
                            isinstance(wc_1q, jax.Array)
                            and (wc_1q is not v_1q)
                            and (wc_1q is not wc_src.source)
                        )
                        w0_1q = _add_1q_program(donate_rhs=can_donate_wc)(v_1q, wc_1q)
                    finally:
                        if v_1q is not None and v_1q is not v_src.source:
                            collectives.release_host_spill(v_1q)
                        if wc_1q is not None and wc_1q is not wc_src.source:
                            collectives.release_host_spill(wc_1q)
                    try:
                        collectives.write_q_host_slice(w0_spill, q, w0_1q, delete=True)
                    except BaseException:
                        collectives.release_host_spill(w0_1q)
                        raise
            if collectives.is_disk_spill(w0_spill):
                w0_spill.flush(agree=True)
        except BaseException:
            collectives.release_host_spill(w0_spill)
            raise
        if wc is not V_op.values and collectives.is_host_spill(wc):
            collectives.release_host_spill(wc)
        del wc
        W0 = V_op.with_values(w0_spill)
    if not V_op.is_whole_zone():
        deposit_pre_unfold(
            "W0_qmunu", W0.values, n_rmu_logical=int(meta.n_rmu),
            q_irr_frac=V_op.q_irr_frac, irr_idx_q=V_op.irr_idx,
            sym_idx_q=V_op.sym_idx, sym_perm=V_op.sym_perm,
            L_table=V_op.L_table, n_sym_spatial=V_op.n_sym_spatial,
            mu_basis=getattr(meta, "mu_basis", None))
    log.info("  W0 (restart): V + Wc(omega = 0) of the tangential "
             f"model {str(tangential.get('digest', ''))[:12]}, on {V_op.n_wedge} of "
             f"{V_op.n_full} q")
    return W0
