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
        from file_io.tangential_store import (_conversion_bytes, dense_sample_rows,
                                               tangential_bank_writer,
                                               validate_tangential_bank)
        from .response_bank import (_bank_context, _receipt, _finish_receipt,
                                    _reserve, _should_omit_held, bank_points)
        from .tangential_directions import port_extent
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
        n = int(basis.n_packed)
        face_bytes = 16*n*n//int(mesh_xy.size)
        recipe = meta.tangential_recipe
        held_ids = tuple(int(i) for i in recipe.get("held_ids", ()))
        held_dense_raw = {i for i in held_ids if not (p0 <= i < p1)}
        certify_trim = (
            recipe.get("tail_compression", {}).get("trim_closure")
            == "verified-real-charge-v1"
        )
        _tail_policy = (recipe.get("tail_compression") or {}).get("policy")
        _held_already = bool(
            held_dense_raw
            and np.asarray(header["sample_written"], bool)[
                :, dense_sample_rows(header, sorted(held_dense_raw))
            ].any()
        )
        omit_held = _should_omit_held(
            config,
            vertex=None,
            held_dense_raw=held_dense_raw,
            certify_trim=certify_trim,
            tail_policy=_tail_policy,
            meta=meta,
            header=header,
            held_already=_held_already,
        )
        skip_held_ids = tuple(sorted(held_dense_raw)) if omit_held else ()
        sample_receipt["held_samples_omitted"] = bool(omit_held)
        line_panel_spec = None
        if p1 > p0:
            r_cap = max(1, min(int(meta.n_rmu), int(recipe["line_direction_cap"])))
            r_pad = int(port_extent(mesh_xy)(r_cap))
            line_panel_spec = dict(
                sample_span=(p0, p1),
                cap=r_cap,
                width=r_pad,
                cutoff=float(recipe["direction_cutoff"]),
                multiplet_tol=float(recipe["multiplet_relative_tolerance"]),
            )
            sample_receipt["line_selection"] = dict(
                execution="direct_probe",
                conjugate_direction="trim_conj_q_else_output",
                samples=[p0, p1],
                cap=r_cap,
                width=r_pad,
                held_omitted=bool(omit_held),
            )

        nz = int(len(points))
        sh_qface = NamedSharding(mesh_xy, P(None, "x", "y"))
        sh_qsface = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        max_even_by_z = np.zeros((nz,), dtype=np.float64)
        max_res_by_z = np.zeros((nz,), dtype=np.float64)
        max_it_by_z = np.zeros((nz,), dtype=np.int64)
        worst_odd_ratios = np.zeros((2,), dtype=np.float64)

        from runtime.padding import padded_axis
        from .gw_config import HeadCorrection
        requested = int(config.screening.ladder_probe_chunk)
        chunk = (padded_axis(requested, mesh_xy, name="ladder probe chunk",
                             spec=P("y"), axis=0).carrier if requested else None)
        need_head = (config.head.correction is HeadCorrection.FULL)

        # Load/assemble the single resident W_R BEFORE opening the collective
        # bank writer so zero other HDF5 handles open during the bank transaction.
        from bse.bse_gmres import ensure_W_R
        if live_state is not None:
            import dataclasses as _dc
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
            bse_data = build_live_ladder_bse_data(
                wfns, V_q, w0_src, meta=meta, mesh_xy=mesh_xy,
                whead_rpa_0=prepared["whead_rpa_0"],
                cell_volume=float(meta.cell_volume),
                include_w=True, load_v_full=False, load_v_qirr=True)
            if w0_vals is not None and isinstance(w0_vals, jax.Array) and not w0_vals.is_deleted():
                w0_vals.delete()
            del w0_vals, w0_src
            ensure_W_R(bse_data, True, mesh_xy, consume_W_q=True)
            if isinstance(w0_wedge.values, jax.Array) and not _coll.is_host_spill(w0_wedge.values):
                prepared["W0_rpa_wedge"] = _dc.replace(
                    w0_wedge, values=_coll.ensure_q_host_spill(w0_wedge.values, consume=True))
        else:
            from bse.bse_io import load_bse_data_from_restart_sharded
            from bse.w_ladder import require_rpa_rung
            require_rpa_rung(str(tensors_filename))
            bse_data = load_bse_data_from_restart_sharded(
                str(tensors_filename), n_val=None, n_cond=None, mesh_xy=mesh_xy,
                input_file=config.input_file, inject_head=False, inject_w_head=True,
                q0_head="diagonal", load_v_full=False, load_v_qirr=True,
                native_grid_only=True, need_W=True,
                exchange_channel="singlet", w_series="w_rpa")
            ensure_W_R(bse_data, True, mesh_xy, consume_W_q=True)

        # ONE collective tangential_bank_writer transaction covers all nq dense
        # writes, moments, and direct per-q line-panel commits (zero host spill).
        with tangential_bank_writer(
            bank_io["path"], meta=meta, expected_identity=bank_io["identity"],
            mesh_xy=mesh_xy, omit_held=bool(omit_held),
            line_conjugate_direction=("output" if p1 > p0 else None),
        ) as (_, _cur, write):
            if p1 > p0:
                _cur["line_panels"]["conj_q_mask"] = [False] * int(len(qids))
            def accept_q(iq, _q, wc_q, residuals_q, iterations_q, fields_q):
                if p1 > p0:
                    _cur["line_panels"]["conj_q_mask"][int(iq)] = bool(
                        fields_q.get("line_sym_trim", False)
                    )
                dense_ids = tuple(int(i) for i in fields_q.get("dense_z_indices", range(nz)))
                line_panels_q = fields_q.get("line_panels") or {}
                solved_ids = sorted(set(dense_ids) | set(line_panels_q))
                for iz in solved_ids:
                    _gate_solve(residuals_q[iz], iterations_q[iz],
                                accuracy=state["solver"], where=f"Wc/slope q={iq} z={points[iz]}")
                    max_res_by_z[iz] = max(max_res_by_z[iz], float(np.max(residuals_q[iz])))
                    max_it_by_z[iz] = max(max_it_by_z[iz], int(np.max(iterations_q[iz])))
                evens_q = np.asarray(fields_q["reflection_evenness"], dtype=np.float64)
                for iz in solved_ids:
                    even_iz = float(evens_q[iz])
                    if not np.isfinite(even_iz) or even_iz > 2e-6:
                        raise ValueError(
                            f"GATE ladder_tangential_evenness: q={iq} sample={iz} "
                            f"Wc(z) versus Wc(-z) {even_iz:.3e}; "
                            "the even-s pole model cannot represent this response")
                    max_even_by_z[iz] = max(max_even_by_z[iz], even_iz)

                # Reserve packing temporary for this q's dense (Wc, dWc_ds) and moments.
                m_raw = {
                    name: jax.lax.with_sharding_constraint(fields_q[name][None], sh_qface)
                    for name in ("M0", "M1", "M2", "M3")
                }
                ds_q = fields_q["dWc_ds"]
                n_dense = int(len(dense_ids))
                all_ops = ((wc_q, ds_q) if n_dense > 0 else ()) + tuple(m_raw.values())
                canonical_bytes = sum(int(a.size * a.dtype.itemsize) // int(mesh_xy.size) for a in all_ops)
                packed_bytes = (2 * n_dense + 4) * face_bytes if not basis.is_identity else 0
                packing_temporary = max(
                    _conversion_bytes(basis, a.shape, a.sharding.spec, unpack=False, operator=True)[2]
                    for a in all_ops
                )
                ledger.live_stages = ambient
                stage, _ = _reserve(meta, "ladder_sample", canonical_bytes + packed_bytes,
                                    packing_temporary, book=False)
                ledger.live_stages = ambient + (stage,)

                m_packed = {}
                for name, arr in m_raw.items():
                    m_packed[name] = basis.pack_operator(arr)
                    if not basis.is_identity:
                        m_packed[name].block_until_ready()
                del m_raw
                from common.collectives import gather_to_host as _gather_to_host
                ratios_q = np.asarray(_gather_to_host(_odd_moment_checks(mesh_xy)(
                    m_packed["M0"], m_packed["M1"], m_packed["M2"], m_packed["M3"])), dtype=np.float64)
                if not np.isfinite(ratios_q).all() or float(np.max(ratios_q)) > 2e-6:
                    raise ValueError(f"GATE ladder_tangential_odd_moments: q={iq} ratios {ratios_q.tolist()}; "
                                     "do not replace the ladder moments with RPA moments")
                worst_odd_ratios[:] = np.maximum(worst_odd_ratios, ratios_q)
                del m_packed["M0"], m_packed["M2"]

                write(q_span=(iq, iq + 1), M1=m_packed["M1"], M3=m_packed["M3"])
                del m_packed

                if n_dense > 0:
                    wc_p = basis.pack_operator(wc_q)
                    if not basis.is_identity:
                        wc_p.block_until_ready()
                    del wc_q
                    ds_p = basis.pack_operator(ds_q)
                    if not basis.is_identity:
                        ds_p.block_until_ready()
                    del ds_q
                    # Group dense_ids into maximal contiguous spans for bank writes.
                    k0 = 0
                    while k0 < n_dense:
                        k1 = k0 + 1
                        while k1 < n_dense and dense_ids[k1] == dense_ids[k1 - 1] + 1:
                            k1 += 1
                        s0, s1 = dense_ids[k0], dense_ids[k1 - 1] + 1
                        w_sub = jax.lax.with_sharding_constraint(wc_p[k0:k1][None], sh_qsface)
                        d_sub = jax.lax.with_sharding_constraint(ds_p[k0:k1][None], sh_qsface)
                        write(q_span=(iq, iq + 1), sample_span=(s0, s1), Wc=w_sub, dWc_ds=d_sub)
                        k0 = k1
                    del wc_p, ds_p

                for iz in range(p0, p1):
                    panel_5, r_act = line_panels_q.pop(iz)
                    p_arr = jax.lax.with_sharding_constraint(panel_5[None], sh_qsface)
                    if not basis.is_identity:
                        p_arr = basis.pack_axis(p_arr, 2, spec=P(None, None, "x", "y"))
                        p_arr.block_until_ready()
                    write(
                        q_span=(iq, iq + 1),
                        line=dict(
                            sample=int(iz),
                            panels={"charge": p_arr},
                            counts={"charge": np.asarray([int(r_act)], np.int64)},
                        ),
                    )
                    del p_arr, panel_5
                ledger.live_stages = ambient

            wedge = compute_wc_qwedge(None, points, mesh_xy,
                input_file=config.input_file, include_w=True,
                gmres_tol=state["solver"]["gmres_tol"], gmres_max_iter=state["solver"]["gmres_max_iter"],
                probe_chunk=chunk, with_slope=True, with_moments=True,
                with_reflection=False, on_q=accept_q,
                live_data=bse_data, live_sym=sym,
                line_panel_spec=line_panel_spec,
                skip_z_indices=(skip_held_ids if skip_held_ids else None))
            if need_head:
                # Share the single resident W_R with head() instead of rebuilding it.
                state["shared_head_data"] = bse_data
            else:
                del bse_data

        moment_receipt["odd_moment_ratios"] = [float(worst_odd_ratios[0]), float(worst_odd_ratios[1])]
        sample_receipt["evenness"] = [dict(sample=int(iz), relative=float(max_even_by_z[iz]))
                                      for iz in range(nz)]
        sample_receipt["batches"] = [dict(sample=int(iz),
                                          max_residual=float(max_res_by_z[iz]),
                                          max_iterations=int(max_it_by_z[iz]))
                                     for iz in range(nz)]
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
                        include_w=True, load_v_full=False)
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
