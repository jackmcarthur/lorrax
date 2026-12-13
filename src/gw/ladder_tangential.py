"""Ladder response samples for the common tangential constructor.

The density resolvent owns Wc, its derivative and its moments. Direction
selection, bank storage, pole construction and Sigma remain their existing
owners. In particular, RPA Dyson derivatives and moments never enter here.
"""
from functools import lru_cache
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


def _norm_ratio(a, b):
    tiny = jnp.finfo(jnp.float64).tiny
    numerator, scale = jnp.max(jnp.abs(a)), jnp.max(jnp.abs(b))
    return jnp.where(scale > 0, numerator / jnp.maximum(scale, tiny),
                     jnp.where(numerator == 0, 0., jnp.inf))


def _diff_ratio(a, b):
    tiny = jnp.finfo(jnp.float64).tiny
    return jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(a)), tiny)


@lru_cache(maxsize=None)
def _relative_difference(mesh):
    return jax.jit(_diff_ratio, out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=None)
def _flatten_velocity_for_digest(mesh, replicated=False):
    spec = P() if replicated else P(None, "x", "y")
    return jax.jit(
        lambda v: v.reshape((-1, v.shape[-2], v.shape[-1])),
        out_shardings=NamedSharding(mesh, spec),
    )


@lru_cache(maxsize=None)
def _first_sample_checks(mesh):
    def _checks(wc, wc_neg, m0, m1, m2, m3):
        return jnp.stack([_diff_ratio(wc, wc_neg),
                          _norm_ratio(m0, m1),
                          _norm_ratio(m2, m3)])
    return jax.jit(_checks, out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=None)
def _odd_moment_checks(mesh):
    def _checks(m0, m1, m2, m3):
        return jnp.stack([_norm_ratio(m0, m1), _norm_ratio(m2, m3)])
    return jax.jit(_checks, out_shardings=NamedSharding(mesh, P()))


def _solver_accuracy(recipe):
    """True-residual budget matching the bank rule and below the Gram threshold.

    At ``production`` (``bank_rule_tolerance = 1e-8``, Gram threshold ``1e-7``),
    this gives ``gmres_tol = 1e-8`` (10x below the Gram validity threshold),
    while the Gamma head remains at ``1e-10`` in ``ladder_head_fit``.  The
    constructor still certifies its actual matrix without PSD repair.
    """
    from .screening_bse import _GMRES_MAX_ITER
    from .tangential_recipe import shared_real_pole_gates_v1_r3b
    bank = float(recipe["bank_rule_tolerance"])
    gram = abs(float(shared_real_pole_gates_v1_r3b["normalized_gram_validity"]["threshold"]))
    if not np.isfinite((bank, gram)).all() or min(bank, gram) <= 0:
        raise ValueError("GATE ladder_tangential_accuracy: positive finite bank and Gram budgets required")
    return dict(gmres_tol=min(bank, gram), gmres_max_iter=int(_GMRES_MAX_ITER),
                policy="bank-relative-true-residual-v1")


def _gate_solve(residuals, iterations, *, accuracy, where):
    worst = float(np.max(residuals))
    hottest = int(np.max(iterations))
    tol, cap = accuracy["gmres_tol"], accuracy["gmres_max_iter"]
    if not np.isfinite(worst) or worst > tol or hottest >= cap:
        raise ValueError(f"GATE ladder_tangential_solve: {where}: residual {worst:.3e}, "
                         f"requested {tol:.3e}, iterations {hottest}/{cap}; "
                         "no inaccurate or truncated response may be fitted")


def make_ladder_tangential_source(wfns, V_q, *, quad, e_ref, sym,
                                  centroid_indices, config, meta, mesh_xy,
                                  tensors_filename, head_resolver,
                                  head_channel=None, live_state=None,
                                  print_fn=print):
    """Tangential ``W_BSE`` bank/head source, supporting one-shot and live SC maps.

    All body arrays are packed complex128 faces [q, mu_X, mu_Y]. The backend
    returns canonical centroid order; pack through the same basis the RPA
    bank uses before selecting directions or writing. One frequency's wedge
    is consumed at a time. Only small head tensors and receipts are retained.

    When ``live_state`` is provided (self-consistent QSGW), the map's static
    RPA rung, BSE ladder payload, and QP velocity dipoles are assembled in
    memory from this map's live state without mutating ``isdf_tensors_*.h5``.
    """
    from .screening_bse import (_assert_wedge_matches_run,
                                prepare_ladder_restart)
    state = {}

    def prepare():
        if "identity" not in state:
            state["solver"] = _solver_accuracy(meta.tangential_recipe)
            from bse.w_ladder import (LADDER_RESPONSE_CONVENTION,
                                      ladder_static_head_identity)
            from bse.bse_preconditioner import exchange_spin_weight
            from .response_bank import operator_digest
            if live_state is not None:
                from bse.w_ladder import ladder_static_head_identity_live
                from .screening_bse import prepare_ladder_live
                prepared = prepare_ladder_live(
                    wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                    centroid_indices=centroid_indices, config=config, meta=meta,
                    mesh_xy=mesh_xy, head_resolver=head_resolver,
                    head_channel=head_channel,
                    rpa_static_direct_head=live_state.get("rpa_static_direct_head"),
                    wfn=live_state.get("wfn"), print_fn=print_fn)
                static = prepared.pop("W0_rpa_full")
                w0_sha = operator_digest(static, mesh_xy, cache=False)
                if (static is not prepared["W0_rpa_wedge"].values
                        and isinstance(static, jax.Array) and not static.is_deleted()):
                    static.delete()
                del static
                state["prepared"] = prepared
                head_id = ladder_static_head_identity_live(
                    prepared["whead_rpa_0"], cell_volume=meta.cell_volume,
                    kgrid=meta.kgrid, head_source=prepared["head_source"])
                extra_id = {}
                if live_state.get("v_qp") is not None:
                    extra_id["ladder_head_velocity_policy"] = str(
                        getattr(getattr(config, "sc", None), "head_update", "live"))
                    extra_id["ladder_head_velocity_label"] = str(
                        live_state.get("velocity_label") or "")
                    v_qp = live_state["v_qp"]
                    if v_qp.ndim == 4:
                        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
                        replicated = bool(v_qp.shape[-2] % px or v_qp.shape[-1] % py)
                        v_digest_in = _flatten_velocity_for_digest(mesh_xy, replicated)(v_qp)
                        extra_id["ladder_head_velocity_sha256"] = operator_digest(
                            v_digest_in, mesh_xy, cache=False)
                        if isinstance(v_digest_in, jax.Array) and not v_digest_in.is_deleted():
                            v_digest_in.delete()
                        del v_digest_in
                    else:
                        extra_id["ladder_head_velocity_sha256"] = operator_digest(
                            v_qp, mesh_xy, cache=False)
                state["identity"] = dict(screening_diagrams="w_bse",
                    ladder_response_convention=LADDER_RESPONSE_CONVENTION,
                    ladder_density_channel="charge",
                    ladder_exchange_spin_weight=exchange_spin_weight(int(meta.nspinor), "singlet"),
                    ladder_static_w_sha256=w0_sha,
                    ladder_static_head=head_id,
                    ladder_head_policy=str(getattr(config.head.correction, "value", config.head.correction)),
                    ladder_gmres_tol=state["solver"]["gmres_tol"],
                    ladder_gmres_max_iter=state["solver"]["gmres_max_iter"],
                    ladder_solve_accuracy_policy=state["solver"]["policy"],
                    **extra_id)
            else:
                static = prepare_ladder_restart(
                    wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                    centroid_indices=centroid_indices, config=config, meta=meta,
                    mesh_xy=mesh_xy, tensors_filename=tensors_filename,
                    head_resolver=head_resolver, head_channel=head_channel,
                    print_fn=print_fn)
                state["identity"] = dict(screening_diagrams="w_bse",
                    ladder_response_convention=LADDER_RESPONSE_CONVENTION,
                    ladder_density_channel="charge",
                    ladder_exchange_spin_weight=exchange_spin_weight(int(meta.nspinor), "singlet"),
                    ladder_static_w_sha256=operator_digest(static, mesh_xy, cache=False),
                    ladder_static_head=ladder_static_head_identity(
                        tensors_filename, config.input_file, cell_volume=meta.cell_volume),
                    ladder_head_policy=str(getattr(config.head.correction, "value", config.head.correction)),
                    ladder_gmres_tol=state["solver"]["gmres_tol"],
                    ladder_gmres_max_iter=state["solver"]["gmres_max_iter"],
                    ladder_solve_accuracy_policy=state["solver"]["policy"])
                del static
        return dict(state["identity"])

    def produce(bank_io):
        from bse.w_ladder import compute_wc_qwedge
        from file_io.tangential_store import (_conversion_bytes, tangential_bank_writer,
                                               validate_tangential_bank)
        from .gw_config import linalg_resolution
        from .response_bank import (_bank_context, _receipt, _finish_receipt,
                                    _reserve, bank_points)
        from .tangential_directions import charge_line_selection
        from .tangential_execution import line_selection_execution, line_selection_room
        prepare()
        header, qids, census = _bank_context(wfns, meta, sym, bank_io, mesh_xy)
        if bool(header.get("ordered")) or not bool(sym.trs_allowed):
            raise ValueError("GATE ladder_tangential_representation: the ladder requires measured time reversal")
        points = bank_points(meta.tangential_recipe)
        sample_receipt = _receipt("samples", census, bank_io)
        moment_receipt = _receipt("moments", census, bank_io)
        for receipt in (sample_receipt, moment_receipt):
            receipt.update(screening_diagrams="w_bse", response="density ladder resolvent",
                           static_kernel=dict(state["identity"]))
        started = time.monotonic()
        ledger, basis = meta.tangential_capacity, meta.mu_basis
        ambient = ledger.live_stages
        p0, p1 = map(int, header["line_panels"]["sample_span"])
        n, nq = int(basis.n_packed), len(qids)
        face_bytes = 16*n*n//int(mesh_xy.size)
        selection = None
        if p1 > p0:
            backend = linalg_resolution({"linalg": config.backend.linalg}).eigh_backend
            fields = 7 if p0 == 0 else 3
            line_carry = fields*nq*(16*int(basis.n_canonical)**2//int(mesh_xy.size)
                                   + (face_bytes if not basis.is_identity else 0))
            execution, resident, workspace = line_selection_execution(
                [n], mesh=mesh_xy, ledger=ledger, nq=nq,
                carry=line_carry, eigh_backend=backend)
            room = line_selection_room(ledger, resident, carry=line_carry) if execution == "face" else None
            selection = charge_line_selection(meta, mesh_xy=mesh_xy, ordered=False,
                execution=execution, nq=nq, eigh_backend=backend, room=room)
            sample_receipt["line_selection"] = dict(execution=execution,
                samples=[p0, p1], resident_bytes_per_rank=resident,
                workspace_bytes_per_rank=workspace)
        moments_written = False

        def accept(iz, z, value, residuals, iterations, fields):
            nonlocal moments_written
            _gate_solve(residuals, iterations, accuracy=state["solver"], where=f"Wc/slope z={z}")
            # Count the backend's canonical outputs and their packed copies
            # together; the basis conversion can allocate at a new extent.
            has_reflected = "Wc_minus_z" in fields
            names = (("Wc", "dWc_ds") + (("Wc_minus_z",) if has_reflected else ())
                     + (() if moments_written else ("M0", "M1", "M2", "M3")))
            operands = {name: array for name, array in dict(Wc=value, **fields).items() if name in names}
            canonical_bytes = sum(int(a.size*a.dtype.itemsize)//int(mesh_xy.size)
                                  for a in operands.values())
            packed_bytes = len(operands)*nq*face_bytes if not basis.is_identity else 0
            packing_temporary = max(_conversion_bytes(basis, a.shape, a.sharding.spec,
                unpack=False, operator=True)[2] for a in operands.values())
            ledger.live_stages = ambient
            stage, _ = _reserve(meta, "ladder_sample", canonical_bytes+packed_bytes,
                                packing_temporary, book=False)
            ledger.live_stages = ambient+(stage,)
            packed = {}
            for name, array in operands.items():
                packed[name] = basis.pack_operator(array)
                # One conversion's temporary, rather than seven independent
                # asynchronous pack programs live beside the canonical bank.
                if not basis.is_identity:
                    packed[name].block_until_ready()
            del operands
            ratios = None
            if has_reflected:
                if not moments_written:
                    checks = np.asarray(jax.device_get(_first_sample_checks(mesh_xy)(
                        packed["Wc"], packed["Wc_minus_z"],
                        packed["M0"], packed["M1"], packed["M2"], packed["M3"])))
                    even, ratios = float(checks[0]), [float(checks[1]), float(checks[2])]
                else:
                    even = float(_relative_difference(mesh_xy)(packed["Wc"], packed["Wc_minus_z"]))
                del packed["Wc_minus_z"]
            else:
                even = float(fields["reflection_evenness"])
                if not moments_written:
                    checks = np.asarray(jax.device_get(_odd_moment_checks(mesh_xy)(
                        packed["M0"], packed["M1"], packed["M2"], packed["M3"])))
                    ratios = [float(checks[0]), float(checks[1])]
            if not np.isfinite(even) or even > 2e-6:
                raise ValueError(f"GATE ladder_tangential_evenness: Wc(z) versus Wc(-z) {even:.3e}; "
                                 "the even-s pole model cannot represent this response")
            sample_receipt.setdefault("evenness", []).append(dict(sample=int(iz), relative=even))
            if ratios is not None:
                # M0/M2 are forbidden odd powers on this measured-TRS
                # even-s route. The backend returns them for this gate.
                if not np.isfinite(ratios).all() or max(ratios) > 2e-6:
                    raise ValueError(f"GATE ladder_tangential_odd_moments: ratios {ratios}; "
                                     "do not replace the ladder moments with RPA moments")
                del packed["M0"], packed["M2"]
            with tangential_bank_writer(bank_io["path"], meta=meta,
                    expected_identity=bank_io["identity"], mesh_xy=mesh_xy) as (_, current, write):
                if ratios is not None:
                    write(q_span=(0,nq), M1=packed["M1"], M3=packed["M3"])
                    moment_receipt["odd_moment_ratios"] = ratios
                    moments_written = True
                value, slope = packed.pop("Wc"), packed.pop("dWc_ds")
                del packed
                if p0 <= iz < p1:
                    from lxkit import memory
                    live = ledger.live_stages
                    stage, _ = _reserve(meta, "ladder_line_selection", resident,
                                        workspace, book=False)
                    ledger.live_stages = live+(stage,)
                    memory.book(memory.priced(resident+selection.eigh_bytes(),
                        "ladder line selection: admitted cut blocks and compiled eigh", increment=True),
                        stage="bank.line_select")
                    pair = [value, slope]
                    del value, slope
                    lines = selection.select(iz, pair)
                    from runtime.aot_memory import compiled_new_bytes
                    from .response_bank import _compiled
                    memory.book(memory.priced(sum(compiled_new_bytes(_compiled(selection.to_face, args))
                        for _, _, args in selection.panel_fields(lines)),
                        "ladder line panels: compiled at their fields", increment=True),
                        stage="bank.line_panels")
                    write(q_span=(0,nq), line=selection.panels(iz, lines))
                    del lines
                    ledger.live_stages = live
                else:
                    write(q_span=(0,nq), sample_span=(iz,iz+1),
                          Wc=value[:,None], dWc_ds=slope[:,None])
                sample_receipt["batches"].append(dict(sample=int(iz),
                    max_residual=float(np.max(residuals)), max_iterations=int(np.max(iterations))))
            ledger.live_stages = ambient

        from runtime.padding import padded_axis
        from .gw_config import HeadCorrection
        requested = int(config.screening.ladder_probe_chunk)
        chunk = (padded_axis(requested, mesh_xy, name="ladder probe chunk",
                             spec=P("y"), axis=0).carrier if requested else None)
        need_head = (config.head.correction is HeadCorrection.FULL)
        if live_state is not None:
            import dataclasses as _dc
            from bse.bse_gmres import ensure_W_R
            from bse.bse_loading import build_live_ladder_bse_data
            from common import collectives as _coll
            prepared = state["prepared"]
            w0_wedge = prepared["W0_rpa_wedge"]
            if _coll.is_host_spill(w0_wedge.values):
                w0_vals = _coll.restore_any_host_spill(w0_wedge.values, consume=False)
                w0_src = _dc.replace(w0_wedge, values=w0_vals)
            else:
                w0_vals = None
                w0_src = w0_wedge
            live_data = build_live_ladder_bse_data(
                wfns, V_q, w0_src, meta=meta, mesh_xy=mesh_xy,
                whead_rpa_0=prepared["whead_rpa_0"],
                cell_volume=float(meta.cell_volume),
                include_w=True, load_v_full=False, load_v_qirr=True,
                hoist_m=False)
            if w0_vals is not None and isinstance(w0_vals, jax.Array) and not w0_vals.is_deleted():
                w0_vals.delete()
            del w0_vals, w0_src
            # Convert W_q -> W_R once (donating W_q) and spill the retained RPA
            # static wedge to host RAM so only ONE W_R stays resident in GPU HBM.
            ensure_W_R(live_data, True, mesh_xy, consume_W_q=True)
            if isinstance(w0_wedge.values, jax.Array) and not _coll.is_host_spill(w0_wedge.values):
                prepared["W0_rpa_wedge"] = _dc.replace(
                    w0_wedge, values=_coll.ensure_q_host_spill(w0_wedge.values, consume=True))
            wedge = compute_wc_qwedge(None, points, mesh_xy,
                input_file=config.input_file, include_w=True,
                gmres_tol=state["solver"]["gmres_tol"], gmres_max_iter=state["solver"]["gmres_max_iter"],
                probe_chunk=chunk, with_slope=True, with_moments=True,
                with_reflection=False, on_z=accept,
                live_data=live_data, live_sym=sym)
            if need_head:
                # Share the single resident W_R with head() instead of rebuilding it.
                state["shared_head_data"] = live_data
            else:
                del live_data
        else:
            if need_head:
                from bse.bse_gmres import ensure_W_R
                from bse.bse_io import load_bse_data_from_restart_sharded
                from bse.w_ladder import require_rpa_rung
                require_rpa_rung(str(tensors_filename))
                restart_data = load_bse_data_from_restart_sharded(
                    str(tensors_filename), n_val=None, n_cond=None, mesh_xy=mesh_xy,
                    input_file=config.input_file, inject_head=False, inject_w_head=True,
                    q0_head="diagonal", load_v_full=False, load_v_qirr=True,
                    native_grid_only=True, need_W=True, hoist_m=False,
                    exchange_channel="singlet", w_series="w_rpa")
                ensure_W_R(restart_data, True, mesh_xy, consume_W_q=True)
                wedge = compute_wc_qwedge(None, points, mesh_xy,
                    input_file=config.input_file, include_w=True,
                    gmres_tol=state["solver"]["gmres_tol"], gmres_max_iter=state["solver"]["gmres_max_iter"],
                    probe_chunk=chunk, with_slope=True, with_moments=True,
                    with_reflection=False, on_z=accept,
                    live_data=restart_data, live_sym=sym)
                state["shared_head_data"] = restart_data
            else:
                wedge = compute_wc_qwedge(str(tensors_filename), points, mesh_xy,
                    input_file=config.input_file, include_w=True,
                    gmres_tol=state["solver"]["gmres_tol"], gmres_max_iter=state["solver"]["gmres_max_iter"],
                    probe_chunk=chunk, with_slope=True, with_moments=True,
                    with_reflection=False, on_z=accept)
        _assert_wedge_matches_run(wedge, sym)
        current = validate_tangential_bank(bank_io["path"], expected_identity=bank_io["identity"],
                                           mesh_xy=mesh_xy, require_complete=True)
        for receipt in (sample_receipt, moment_receipt):
            receipt["completion"] = True
            _finish_receipt(receipt, meta, current, started)
        return sample_receipt, moment_receipt

    def head():
        from .ladder_head_fit import build_ladder_head_fit
        prepare()
        if "head" not in state:
            shared_data = state.pop("shared_head_data", None)
            if live_state is not None:
                from bse.bse_loading import build_live_ladder_bse_data
                from bse.w_ladder import extract_live_head_dipole
                v_qp = live_state.get("v_qp")
                if v_qp is None:
                    raise ValueError(
                        "GATE w_bse_sc_head_requires_velocity: live SC ladder head "
                        "requires QP-rotated velocity v_qp")
                if shared_data is not None:
                    live_gamma = shared_data
                else:
                    import dataclasses as _dc
                    from common import collectives as _coll
                    prepared = state["prepared"]
                    w0_wedge = prepared["W0_rpa_wedge"]
                    if _coll.is_host_spill(w0_wedge.values):
                        w0_vals = _coll.restore_any_host_spill(w0_wedge.values, consume=False)
                        w0_src = _dc.replace(w0_wedge, values=w0_vals)
                    else:
                        w0_vals = None
                        w0_src = w0_wedge
                    live_gamma = build_live_ladder_bse_data(
                        wfns, V_q, w0_src, meta=meta, mesh_xy=mesh_xy,
                        whead_rpa_0=prepared["whead_rpa_0"],
                        cell_volume=float(meta.cell_volume),
                        include_w=True, load_v_full=False, hoist_m=False)
                    if w0_vals is not None and isinstance(w0_vals, jax.Array) and not w0_vals.is_deleted():
                        w0_vals.delete()
                live_dipole = extract_live_head_dipole(
                    v_qp, live_gamma["eps_c"], live_gamma["eps_v"],
                    n_occ=int(meta.nelec),
                    n_val=int(live_gamma["n_val"]),
                    n_cond=int(live_gamma["n_cond"]),
                    n_val_pad=int(live_gamma["n_val_pad"]),
                    n_cond_pad=int(live_gamma["n_cond_pad"]),
                    mesh_xy=mesh_xy)
                state["head"] = build_ladder_head_fit(
                    None, config, meta, mesh_xy, head_resolver,
                    identity=state["identity"], live_data=live_gamma,
                    live_head_dipole=live_dipole, wfn=live_state.get("wfn"),
                    install_head_resolver=False)
                del live_gamma, live_dipole, shared_data
            else:
                state["head"] = build_ladder_head_fit(tensors_filename, config, meta, mesh_xy,
                    head_resolver, identity=state["identity"], live_data=shared_data)
                del shared_data
        return state["head"]

    def rpa_artifacts():
        prepared = state.get("prepared")
        if prepared is None:
            return None, None
        w0_wedge = prepared.get("W0_rpa_wedge")
        if w0_wedge is not None:
            import dataclasses as _dc
            from common import collectives as _coll
            if _coll.is_host_spill(getattr(w0_wedge, "values", None)):
                w0_wedge = _dc.replace(
                    w0_wedge, values=_coll.restore_any_host_spill(w0_wedge.values, consume=True))
                prepared["W0_rpa_wedge"] = w0_wedge
        return w0_wedge, prepared.get("rpa_iteration_head")

    source = dict(identity=prepare, bank=produce, head=head)
    if live_state is not None:
        source["rpa_artifacts"] = rpa_artifacts
    return source
