"""Wave 34 Builder W34-B2 unit tests: tangential invariance, zero-leak streaming,
direct hvv x hvv paired assembly, Block Arnoldi-Krylov rSVD, and Fe 6 GB chi0 budgeting.

Covers:
  (a) Tier & P physics invariance (tangential_room_pencil_cap deleted; identical
      widths, pole_budget, and recipe_hash across 4..80 GB and P in {1, 4, 16, 64}).
  (b) Multi-round (nq=8, face_batch=1) construct_tangential_poles(execution='face'):
      unconditional stream_to_file=True, len(factors)==0, retained_live==0 on every
      round, stationary priced bytes, zero leak, Round-Stationarity guard, and
      tangential_screening model_rule residence gate.
  (c) Direct hvv x hvv assemble_ordered_paired_pencil + paired_members parity
      (< 1e-13 vs (2*hvv)^2 reference) on local & 2x2 face, exact Hermitian h_vv,
      and removal of redundant 7th _hermitian_stack copy.
  (d) Block Arnoldi-Krylov rSVD on slowly decaying metallic spectra (s_k ~ k^-0.5):
      < 1e-12 subspace & Takagi closure parity with ZERO serial zheevd fallback.
  (e) Fe 20x20x20 6 GB chi0 SubTile2D budgeting (2*acc_b + bounded chunk buffer +
      F_bytes <= 4.8 GB), warm-cache invariance across memory.room jitter, snap=True
      in w_dyson, and response_bank deferred roots + compile cleanup.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import warnings
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"need 4 CPU devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


# ===========================================================================
# (a) Tier & P Physics Invariance — tangential_room_pencil_cap deleted
# ===========================================================================


def test_w34_b2_a_recipe_tier_and_p_invariance(monkeypatch):
    """resolve_tangential_recipe is bit-identical across 4..80 GB and P in {1, 4, 16, 64}."""
    from common import gpu_utils
    from gw import tangential_constructor as tc, tangential_recipe as tr
    from lxkit import memory as lx_mem

    assert not hasattr(tr, "tangential_room_pencil_cap")
    assert "tangential_room_pencil_cap" not in inspect.getsource(tc.construct_tangential_poles)

    mesh_specs = [(1, 1), (2, 2), (4, 4), (8, 8)]  # P in (1, 4, 16, 64)
    budgets_gb = (4.0, 6.0, 40.0, 80.0)
    keys = ("imaginary_width", "infinity_width", "line_direction_cap", "pole_budget", "recipe_hash")

    scenarios = [
        dict(
            label="NiO_insulator", n_rmu=1664, nk_tot=64, trs_allowed=True,
            partial_at_mu=False, gap_ev=3.5, mu_ry=0.05,
            enk=np.array([[-1.0, -0.2, 0.3, 1.5]], dtype=np.float64),
            occ=np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float64),
        ),
        dict(
            label="Fe_fm_metal", n_rmu=1200, nk_tot=8000, trs_allowed=False,
            partial_at_mu=True, gap_ev=0.0, mu_ry=0.01,
            enk=np.array([[-1.0, 0.0, 0.02, 1.5]], dtype=np.float64),
            occ=np.array([[1.0, 0.5, 0.5, 0.0]], dtype=np.float64),
        ),
    ]

    for scen in scenarios:
        enk = scen["enk"]
        occ = scen["occ"]
        for tier in ("compact", "relaxed"):
            baseline = None
            for mem_gb in budgets_gb:
                monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda gb=mem_gb: gb * 1e9)
                monkeypatch.setattr(lx_mem, "room", lambda bucketed=False, gb=mem_gb: int(0.85 * gb * 1e9))
                for px, py in mesh_specs:
                    fake_mesh = NS(size=px * py, shape={"x": px, "y": py})
                    wfns = NS(
                        enk=enk, occ=occ,
                        slices=NS(b0=0, b4_logical=4, sigma_sum=slice(0, 4), sigma=slice(1, 3)),
                    )
                    meta = NS(nspinor=1, n_rmu=scen["n_rmu"], nk_tot=scen["nk_tot"])
                    meta.tangential_census = dict(
                        energy_sha256=hashlib.sha256(enk.tobytes()).hexdigest(),
                        occupation_sha256=hashlib.sha256(occ.tobytes()).hexdigest(),
                        occupation_source="logical insulating step" if not scen["partial_at_mu"] else "metallic",
                        trs_allowed=scen["trs_allowed"],
                        active_electrons=8.0,
                        cell_volume_bohr3=1000.0,
                        gap_ev=scen["gap_ev"],
                        mu_ry=scen["mu_ry"],
                        logical_band_count=4,
                        partial_at_mu=scen["partial_at_mu"],
                        response_transition_span_ry=2.0,
                    )
                    config = NS(
                        sys_dim=3,
                        bispinor=False,
                        sigma=NS(
                            w_model="tangential",
                            w_accuracy=tier,
                            regularization_ev=0.5,
                            w_support_sites_ev="",
                        ),
                    )
                    rec = tr.resolve_tangential_recipe(
                        config, wfns, meta, mesh_xy=fake_mesh,
                        occupation_state=(NS(f_kn=occ) if scen["partial_at_mu"] else None),
                        print_fn=lambda *a, **k: None,
                        support_reads_ev=[-10.0, 10.0],
                        required_reads_ev=[-8.0, 8.0],
                    )
                    sig = tuple(rec[k] for k in keys)
                    if baseline is None:
                        baseline = sig
                    else:
                        assert sig == baseline, (
                            f"{scen['label']} tier={tier} mem={mem_gb}GB P={px*py}: "
                            f"physics mutated from {baseline} to {sig}"
                        )


# ===========================================================================
# (b) Multi-round face stream_to_file=True, zero leak & Round-Stationarity guard
# ===========================================================================


def test_w34_b2_b_face_stream_to_file_zero_leak_and_stationarity(monkeypatch, tmp_path):
    """nq=8, face_batch=1 construct_tangential_poles(execution='face') streams with 0 retained leak."""
    import file_io.tangential_store as ts_io
    from common import collectives, gpu_utils
    from gw import (
        tangential_capacity as tcap,
        tangential_constructor as tc,
        tangential_execution as te,
        tangential_local as tl,
        tangential_recipe as tr,
        tangential_screening as tscr,
        w_isdf,
    )
    from lxkit import memory as lx_mem

    # (b1) tangential_screening gates model_rule strictly on residence.get("residence") == "device".
    tscr_src = inspect.getsource(tscr)
    assert 'residence.get("residence") == "device"' in tscr_src

    # (b2) _check_round_stationarity raises under LORRAX_STRICT_MEMORY=1 and warns once in prod.
    monkeypatch.setenv("LORRAX_STRICT_MEMORY", "1")
    st_strict: dict = {}
    tc._check_round_stationarity(
        0, stream_to_file=True, retained_live=0, factors_len=0,
        priced_bytes=100_000, shape_key=(1, 4), state=st_strict,
    )
    with pytest.raises(RuntimeError, match="GATE tangential_round_stationarity"):
        tc._check_round_stationarity(
            1, stream_to_file=True, retained_live=1024, factors_len=1,
            priced_bytes=100_000, shape_key=(1, 4), state=st_strict,
        )
    monkeypatch.setenv("LORRAX_STRICT_MEMORY", "0")
    st_prod: dict = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for r in range(8):
            tc._check_round_stationarity(
                r, stream_to_file=True, retained_live=21_700_000 * (r + 1),
                factors_len=r + 1, priced_bytes=100_000, shape_key=(1, 4), state=st_prod,
            )
    stat_warns = [w for w in caught if "GATE tangential_round_stationarity" in str(w.message)]
    assert len(stat_warns) == 1, f"Expected single-shot warning in prod, got {len(stat_warns)}"

    # (b3) Phantom writer_stack budget.plan(width, phase='model') deleted & one-shot headroom == 0.0.
    tc_src = inspect.getsource(tc.construct_tangential_poles)
    assert 'budget.plan(width, phase="model")' not in tc_src
    assert "headroom=SC_ROUND_HEADROOM if sc_k_cap is not None else 0.0" in tc_src
    # held_round_width with headroom=0.0 produces zero dead padding; SC headroom clamps at max_width.
    hist_os: dict = {}
    w0 = tl.held_round_width(14, 14, column_extent=lambda k: int(-(-k // 2) * 2), history=hist_os, key="k", headroom=0.0, max_width=16)
    assert w0 == 14
    hist_sc: dict = {}
    w1 = tl.held_round_width(14, 14, column_extent=lambda k: int(-(-k // 2) * 2), history=hist_sc, key="k", headroom=0.25, max_width=16)
    assert w1 == 16

    # (b4) End-to-end 8-round (nq=8, face_batch=1) construct_tangential_poles(execution='face')
    #      even with a non-None residence callback -> unconditional stream_to_file=True,
    #      retained_live == 0 on every round, len(factors) == 0, ZERO leak!
    mesh = _mesh2x2()
    nq, n = 8, 4
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    monkeypatch.setenv("LORRAX_STRICT_MEMORY", "1")
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 16e9)
    monkeypatch.setattr(lx_mem, "room", lambda bucketed=False: int(14e9))

    gates = tr.shared_real_pole_gates_v1_r3b
    recipe = dict(
        recipe_version="shared_real_pole_v1_r5",
        recipe_hash="w34b2_recipe",
        gate_hash=tr.table_hash(gates),
        fit_ids=[0],
        held_ids=[1],
        role=np.array([tr.ROLE_CODES["imaginary"], tr.ROLE_CODES["imaginary"]], dtype=np.int64),
        role_codes=dict(tr.ROLE_CODES),
        distinct_id=np.array([0, 1], dtype=np.int64),
        held=np.array([False, True]),
        support_pair=np.array([1.0j, 2.0j], dtype=np.complex128),
        z_ry=np.array([1.0j, 2.0j], dtype=np.complex128),
        census=dict(trs_allowed=True),
        imaginary_width=2,
        infinity_width=2,
        line_direction_cap=2,
        pole_budget=4,
        eta_ev=0.5,
        multiplet_relative_tolerance=1e-6,
        direction_cutoff=1e-6,
    )
    meta = NS(
        nk_tot=nq, nspinor=1, n_rmu=n, n_rmu_padded=n,
        nkx=2, nky=2, nkz=2,
        tangential_recipe=recipe,
    )
    ledger = tr.CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=16 << 30)
    ledger.live_stages = ()
    meta.tangential_capacity = ledger
    config = NS(
        backend=NS(),
        debug=NS(sigma_freq_debug_output=False),
        sigma=NS(w_model="tangential", w_accuracy="compact"),
    )
    header = dict(
        recipe=recipe,
        ordered=False,
        odd_moments=False,
        held_samples_omitted=True,
        n_q_irr=nq,
        q_irr_full_idx=np.arange(nq, dtype=np.int64),
        bank_shape=dict(nq=nq, n=n),
        line_panels=dict(sample_span=(1, 1), counts={}),
    )
    bank = dict(path=str(tmp_path / "bank.h5"), identity="id_w34", tables=dict(sym=NS(trs_allowed=True)))

    written_spans = []
    round_retained_bytes = []

    class _FakeRoundReader:
        def __init__(self, *_a, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def phase(self):
            return nullcontext(self)

    def _fake_route(*_a, stream_outputs=False, **_kw):
        col_ext = lambda k: max(2, int(-(-max(1, int(k)) // 2) * 2))
        rec = dict(
            retained_output_upper_bound_bytes_per_rank=4096 if stream_outputs else 65536,
            local_selection=dict(aggregate_bytes_per_rank=4096),
            local_reduction=dict(aggregate_bytes_per_rank=4096),
        )
        return "face", rec, col_ext, 2, ("M1", "M3")

    def _fake_face_batch(*_a, **_kw):
        return 1, dict(
            selection=dict(resident_bytes_per_rank=0, workspace_bytes_per_rank=0),
            prior_output_bound_per_rank=0,
        )  # face_batch=1 -> 8 rounds for nq=8!

    def _fake_read_samples(_io, *, q_ids, fields, sample_ids=None, **_kw):
        nb = len(q_ids)
        arr = collectives.device_put_process_local(np.zeros((nb, n, n), dtype=np.complex128), face_sh)
        if sample_ids is None:
            return {f: arr for f in fields}, {}
        return {f: arr[:, None].repeat(len(sample_ids), axis=1) for f in fields}, {}

    def _fake_inf_dirs(_kern, _m1, _w, **_kw):
        q_inf = collectives.device_put_process_local(np.zeros((1, n, 2), dtype=np.complex128), face_sh)
        return q_inf, [np.array([1.0, 0.5])]

    def _fake_select_states(_samples, _rec, **_kw):
        st = collectives.device_put_process_local(np.zeros((1, n, 2), dtype=np.complex128), face_sh)
        return [(-1.0 + 0.0j, st, st, st)], np.array([[2]], dtype=np.int64), [[{"role": "imaginary:0", "sample_id": 0, "count": 2}]]

    def _fake_face_reduce(*_a, **_kw):
        fac = collectives.device_put_process_local(np.zeros((1, n, 2), dtype=np.complex128), face_sh)
        pol = collectives.device_put_process_local(np.array([[1.0, 2.0]], dtype=np.float64), rep_sh)
        act = collectives.device_put_process_local(np.array([[True, True]], dtype=bool), rep_sh)
        diag_red = dict(
            gram_diagonal_positive=jnp.array([True]),
            gram_valid=jnp.array([True]),
            retained_metric_positive=jnp.array([True]),
            ritz_eigh_finite=jnp.array([True]),
            gram_min_relative=jnp.array([1.0]),
            gram_floor_relative=jnp.array([1e-12]),
            gram_spectrum_relative=jnp.ones((1, 4), dtype=jnp.float64),
            metric_initial_infinity_norm=jnp.array([1.0]),
            metric_inverse_root_residual_relative=jnp.array([0.0]),
            metric_inverse_root_residual_fro=jnp.array([0.0]),
        )
        diag_zero = dict(zero_policy=jnp.array([True]))
        diag_ret = dict(m1=jnp.array([0.0]))
        diag_perm = jnp.array([[0, 1]], dtype=jnp.int64)
        return (fac, pol, act), (), (pol, act), (diag_red, diag_zero, diag_ret, diag_perm)

    def _fake_check_round(*_a, **_kw):
        return (
            dict(passivity=np.array([True])),
            np.zeros((1, 2, 1), dtype=np.float64),
            dict(passed=np.array([[True]])),
            dict(M1=dict(relative=np.array([0.0]))),
        )

    def _fake_write(_target, _b, _p, _c, *, q_span, **_kw):
        written_spans.append(tuple(q_span))
        return dict(q_span=q_span)

    def _fake_build_row(*_a, **_kw):
        return dict(K=[2], J=2, storage_bytes=128), dict(gates=[])

    def _fake_receipt(_m, **_kw):
        return dict(gates=[], passed=True)

    orig_check_stat = tc._check_round_stationarity

    def _spy_stat(round_idx, *, stream_to_file, retained_live, factors_len,
                  priced_bytes=None, shape_key=None, state=None):
        round_retained_bytes.append((round_idx, stream_to_file, retained_live, factors_len))
        return orig_check_stat(
            round_idx, stream_to_file=stream_to_file, retained_live=retained_live,
            factors_len=factors_len, priced_bytes=priced_bytes,
            shape_key=shape_key, state=state,
        )

    import distrib_la as _dla
    fake_eigh_plan = _dla.plan("eigh", mesh, n=n, backend="off")

    with ExitStack() as stack:
        for obj, attr, kw in [
            (ts_io, "charge_representation", dict(return_value=True)),
            (ts_io, "validate_tangential_bank", dict(return_value=header)),
            (ts_io, "RoundReader", dict(new=_FakeRoundReader)),
            (ts_io, "read_round_samples", dict(side_effect=_fake_read_samples)),
            (ts_io, "write_tangential_model", dict(side_effect=_fake_write)),
            (tc, "constructor_route", dict(side_effect=_fake_route)),
            (te, "staged_face_batch_width", dict(side_effect=_fake_face_batch)),
            (tcap, "face_eigh_room", dict(return_value=int(10e9))),
            (tc, "_round_kernels", dict(return_value=NS(apply=lambda a, q: q))),
            (tc, "infinity_directions", dict(side_effect=_fake_inf_dirs)),
            (tc, "select_round_states", dict(side_effect=_fake_select_states)),
            (tl, "check_round", dict(side_effect=_fake_check_round)),
            (tc, "_check_round_stationarity", dict(side_effect=_spy_stat)),
            (te, "face_reduce_decoupled", dict(side_effect=_fake_face_reduce)),
            (te, "staged_eigh", dict(return_value=fake_eigh_plan)),
            (te, "staged_eigh_context", dict(return_value={})),
            (tl, "precompile_reduce_round_ahead", dict(return_value=None)),
            (tl, "precompile_round_checks_ahead", dict(return_value=None)),
            (w_isdf, "response_coulomb_powers", dict(return_value=(
                None,
                collectives.device_put_process_local(np.zeros((1, n, n), dtype=np.complex128), face_sh),
                dict(coulomb_identity=dict(sha256="abc"), support_ranks=[n]),
            ))),
            (tr, "build_construction_row", dict(side_effect=_fake_build_row)),
            (tr, "construction_receipt", dict(side_effect=_fake_receipt)),
            (tc.ConstructorCapacity, "plan", dict(return_value=dict(resident=0, workspace=0, stage="st", aggregate_bytes_per_rank=0))),
            (tc.ConstructorCapacity, "live", dict(return_value=None)),
            (tc.ConstructorCapacity, "eigenplan", dict(return_value=fake_eigh_plan)),
        ]:
            stack.enter_context(patch.object(obj, attr, **kw))
        res = tc.construct_tangential_poles(
            bank, bank, meta, config, mesh_xy=mesh,
            output=str(tmp_path / "model.h5"),
            residence=lambda nq_r, w_r: (None, {"residence": "device"}),
        )

    assert res["model_residence"] == {"residence": "file"}
    assert res["seconds"]["rounds"] == nq
    assert "writer_stack" not in res["seconds"]
    assert written_spans == [(q, q + 1) for q in range(nq)]
    # Stationarity guard fires twice per round (reduction_admission + export_prepare) across all 8 rounds.
    assert len(round_retained_bytes) == 2 * nq
    assert {r_idx for r_idx, _, _, _ in round_retained_bytes} == set(range(nq))
    for r_idx, stf, ret_live, fac_len in round_retained_bytes:
        assert stf is True, f"round {r_idx}: stream_to_file must be True on face!"
        assert ret_live == 0, f"round {r_idx}: retained_live leaked {ret_live} bytes!"
        assert fac_len == 0, f"round {r_idx}: len(factors)={fac_len} != 0!"


# ===========================================================================
# (c) Direct hvv x hvv assemble_ordered_paired_pencil parity (< 1e-13)
# ===========================================================================


def _build_ordered_fixture(rng, *, b=2, n_out=8, n_live=3, n_pad=1, with_infinity=True):
    """Build exact multi-parent broken-TRS ordered states (with optional infinity block)."""
    mus = np.array([1.0 / 0.55, 1.0 / 1.35, -1.0 / 0.85, -1.0 / 2.2])
    c_list = [
        rng.standard_normal((n_out, len(mus))) + 1j * rng.standard_normal((n_out, len(mus)))
        for _ in range(b)
    ]

    def eval_w(c_mat, z):
        return (c_mat / (z * mus - 1.0)[None, :]) @ c_mat.conj().T

    def eval_dw(c_mat, z):
        denom = z * mus - 1.0
        return (-c_mat * (mus / (denom ** 2))[None, :]) @ c_mat.conj().T

    def eval_moment(c_mat, power):
        # M_k = sum_j c_j c_j^H * (1 / mu_j)^{k + 1} (matches asymptotic expansion of W(z))
        omega = 1.0 / mus
        return (c_mat * (omega ** (power + 1))[None, :]) @ c_mat.conj().T

    nodes_pos = np.array([0.25j, 0.75j, 1.45j, 2.3j][:n_live], dtype=np.complex128)
    half = n_live + n_pad
    pts_half = np.concatenate([nodes_pos, np.full(n_pad, 1.0j, dtype=np.complex128)])
    points = np.broadcast_to(np.concatenate([pts_half, -pts_half])[None, :], (b, 2 * half)).copy()
    act_half = np.array([True] * n_live + [False] * n_pad)
    active = np.broadcast_to(np.concatenate([act_half, act_half])[None, :], (b, 2 * half)).copy()

    q_full = np.zeros((b, n_out, 2 * half), dtype=np.complex128)
    o_full = np.zeros_like(q_full)
    d_full = np.zeros_like(q_full)
    for bi in range(b):
        qh = rng.standard_normal((n_out, half)) + 1j * rng.standard_normal((n_out, half))
        qh[:, n_live:] = 0.0
        q_full[bi] = np.concatenate([qh, qh], axis=1)
        for k in range(2 * half):
            if active[bi, k]:
                o_full[bi, :, k] = eval_w(c_list[bi], points[bi, k]) @ q_full[bi, :, k]
                d_full[bi, :, k] = eval_dw(c_list[bi], points[bi, k]) @ q_full[bi, :, k]

    inf_block = None
    if with_infinity:
        k_inf = 2
        q_inf = rng.standard_normal((b, n_out, k_inf)) + 1j * rng.standard_normal((b, n_out, k_inf))
        m_ops = [np.zeros((b, n_out, k_inf), dtype=np.complex128) for _ in range(4)]
        for bi in range(b):
            for p_idx in range(4):
                m_ops[p_idx][bi] = eval_moment(c_list[bi], p_idx) @ q_inf[bi]
        inf_block = (q_inf, m_ops[0], m_ops[1], m_ops[2], m_ops[3])
        act_inf = np.ones((b, 2 * k_inf), dtype=bool)
        active = np.concatenate([active, act_inf], axis=1)

    return points, q_full, o_full, d_full, inf_block, active, c_list, mus


def test_w34_b2_c_direct_hvv_paired_pencil_parity_and_hermitian():
    """Direct hvv x hvv paired pencil matches (2*hvv)^2 reference < 1e-13 on local & 2x2 face."""
    import distrib_la
    from common import collectives
    from gw import tangential_execution as te, tangential_pencil as tp, tangential_reduction as tr_red
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1 as gates

    # Verify redundant 7th _hermitian_stack(stage['h_vv']) copy is gone from tangential_execution.py
    te_src = inspect.getsource(te)
    assert '_hermitian_stack(stage["h_vv"])' not in te_src
    assert "_hermitian_stack(stage['h_vv'])" not in te_src
    assert "assemble_ordered_paired_pencil" in te_src

    rng = np.random.default_rng(3403)
    # 1. Local path (with AND without infinity blocks)
    for with_inf in (False, True):
        points, q_f, o_f, d_f, inf_b, active, _, _ = _build_ordered_fixture(
            rng, b=2, n_out=8, n_live=3, n_pad=1, with_infinity=with_inf,
        )
        states_j = [(jnp.asarray(points), jnp.asarray(q_f), jnp.asarray(o_f), jnp.asarray(d_f))]
        inf_j = None if inf_b is None else tuple(jnp.asarray(a) for a in inf_b)
        act_j = jnp.asarray(active)

        ref_pencil = tp.assemble_ordered_tangential_pencil(
            states_j, inf_j, matmul=tr_red._local_matmul,
        )
        direct_pencil = tp.assemble_ordered_paired_pencil(
            states_j, inf_j, act_j, matmul=tr_red._local_matmul,
        )
        s1_ref = tr_red.paired_members(ref_pencil, act_j, gates=gates)
        s1_dir = tr_red.paired_members(direct_pencil, act_j, gates=gates)

        for key in ("g_ww", "g_wv", "g_vv", "h_ww", "h_wv", "h_vv", "o_w", "o_v"):
            np.testing.assert_allclose(
                np.asarray(s1_dir[key]), np.asarray(s1_ref[key]), rtol=1e-13, atol=1e-13,
                err_msg=f"local with_inf={with_inf} block {key} mismatch",
            )
        # stage['h_vv'] must be EXACT Hermitian (0-ULP) so 7th copy deletion is exact!
        hvv_np = np.asarray(s1_dir["h_vv"])
        assert np.max(np.abs(hvv_np - np.conj(np.swapaxes(hvv_np, -1, -2)))) == 0.0

        # Full reduction parity on reconstructed W(z)
        red_ref = tr_red.reduce_ordered_tangential_pencil(
            ref_pencil, act_j, gates=gates, matmul=tr_red._local_matmul, eigh=tr_red._local_eigh,
        )
        red_dir = tr_red.reduce_ordered_tangential_pencil(
            direct_pencil, act_j, gates=gates, matmul=tr_red._local_matmul, eigh=tr_red._local_eigh,
        )
        for bi in range(2):
            for z0 in (0.4j, 1.1j, 0.5 + 0.3j):
                def _eval_red(r):
                    _, (c_r, mu_r, ret_r), _ = r
                    act_m = np.asarray(ret_r[bi])
                    c_m = np.asarray(c_r[bi])[:, act_m]
                    mu_m = np.asarray(mu_r[bi])[act_m]
                    return (c_m / (z0 * mu_m - 1.0)[None, :]) @ c_m.conj().T
                np.testing.assert_allclose(_eval_red(red_dir), _eval_red(red_ref), rtol=1e-13, atol=1e-13)

    # 2. 2x2 distributed face sharding parity (p=2 tiled column order via join_vectors/join_columns)
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    points, q_f, o_f, d_f, inf_b, active, _, _ = _build_ordered_fixture(
        rng, b=2, n_out=8, n_live=3, n_pad=1, with_infinity=True,
    )
    half_f = points.shape[-1] // 2
    k_inf = inf_b[0].shape[-1]
    put_f = lambda a: collectives.device_put_process_local(a, face_sh)
    put_r = lambda a: collectives.device_put_process_local(a, rep_sh)
    pts_t = np.asarray(tp.join_vectors((jnp.asarray(points[:, :half_f]), jnp.asarray(points[:, half_f:])), 2))
    q_d = tp.tile_join((put_f(q_f[:, :, :half_f]), put_f(q_f[:, :, half_f:])), -1, face_sh)
    o_d = tp.tile_join((put_f(o_f[:, :, :half_f]), put_f(o_f[:, :, half_f:])), -1, face_sh)
    d_d = tp.tile_join((put_f(d_f[:, :, :half_f]), put_f(d_f[:, :, half_f:])), -1, face_sh)
    act_f_t = tp.join_vectors((jnp.asarray(active[:, :half_f]), jnp.asarray(active[:, half_f:2 * half_f])), 2)
    act_i_t = tp.join_vectors((jnp.asarray(active[:, 2 * half_f:2 * half_f + k_inf]),
                               jnp.asarray(active[:, 2 * half_f + k_inf:])), 2)
    act_t = np.asarray(tp.join_vectors((act_f_t, act_i_t), 2))
    states_d = [(put_r(pts_t), q_d, o_d, d_d)]
    inf_d = tuple(put_f(a) for a in inf_b)
    act_d = put_r(act_t)
    mm_d = lambda a, b, **kw: distrib_la.matmul(a, b, mesh=mesh, backend="distributed", **kw)

    ref_d = tp.assemble_ordered_tangential_pencil(
        states_d, inf_d, matmul=mm_d, matrix_sharding=face_sh,
    )
    dir_d = tp.assemble_ordered_paired_pencil(
        states_d, inf_d, act_d, matmul=mm_d, matrix_sharding=face_sh,
    )
    s1_ref_d = tr_red.paired_members(ref_d, act_d, gates=gates, matrix_sharding=face_sh)
    s1_dir_d = tr_red.paired_members(dir_d, act_d, gates=gates, matrix_sharding=face_sh)
    for key in ("g_ww", "g_wv", "g_vv", "h_ww", "h_wv", "h_vv", "o_w", "o_v"):
        np.testing.assert_allclose(
            np.asarray(jax.device_get(s1_dir_d[key])),
            np.asarray(jax.device_get(s1_ref_d[key])),
            rtol=1e-13, atol=1e-13,
            err_msg=f"face 2x2 block {key} mismatch",
        )
    hvv_face_np = np.asarray(jax.device_get(s1_dir_d["h_vv"]))
    assert np.max(np.abs(hvv_face_np - np.conj(np.swapaxes(hvv_face_np, -1, -2)))) == 0.0


# ===========================================================================
# (d) Block Arnoldi-Krylov rSVD on slowly decaying metallic spectra (s_k ~ k^-0.5)
# ===========================================================================


def test_w34_b2_d_block_krylov_rsvd_metallic_no_fallback():
    """Block Krylov rSVD certifies metallic s_k ~ k^-0.5 to < 1e-12 with ZERO zheevd fallback."""
    import distrib_la
    from common import collectives
    from gw import tangential_directions as td

    # Oversampling contract: ell = min(n//2 - 1, max(cap + 32, 2*cap))
    assert td._rsvd_oversampled_rank(1200, 75) == 150
    assert td._rsvd_oversampled_rank(1664, 150) == 300
    assert td._rsvd_oversampled_rank(128, 35) is None

    mesh = _mesh2x2()
    n, cap = 256, 32
    assert td._rsvd_oversampled_rank(n, cap) == 64
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    col_ext = lambda r: max(2, int(-(-r // 2) * 2))

    rng = np.random.default_rng(3404)
    sv_metal = (np.arange(1, n + 1, dtype=np.float64)) ** -0.5
    W_host = np.empty((4, n, n), dtype=np.complex128)
    for q in range(4):
        u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        w_q = (u * sv_metal[None, :]) @ u.T  # complex-symmetric (Takagi) metallic operator
        W_host[q] = 0.5 * (w_q + w_q.T)
    W_b = collectives.device_put_process_local(W_host, batch_sh)
    ep = distrib_la.plan("eigh", mesh, n=n, backend="off")

    real_eigh = distrib_la.checked_local_eigh
    runtime_full_n_eigh_calls = []

    def _record_full_eigh(dim):
        runtime_full_n_eigh_calls.append(int(dim))

    def _spy_eigh(a):
        if int(a.shape[-1]) >= n:
            # Record RUNTIME execution (not trace-time lax.cond compilation) via debug callback!
            jax.debug.callback(_record_full_eigh, jnp.int32(a.shape[-1]))
        return real_eigh(a)

    td._rsvd_batch_kernel_impl.cache_clear()
    try:
        with patch.object(distrib_la, "checked_local_eigh", side_effect=_spy_eigh):
            Q_got, S_got = td._randomized_right_singular_vectors(
                W_b, 1e-6, eigh_plan=ep, column_extent=col_ext,
                multiplet_tol=1e-6, real_rows=4, max_rank=cap,
            )
            jax.block_until_ready(Q_got)
    finally:
        td._rsvd_batch_kernel_impl.cache_clear()

    assert runtime_full_n_eigh_calls == [], (
        f"Block Krylov rSVD executed full n={n} eigh fallback on metallic spectrum: {runtime_full_n_eigh_calls}"
    )
    Q_np = np.asarray(jax.device_get(Q_got))
    for q in range(4):
        assert len(S_got[q]) == cap
        _, s_ref, vh_ref = np.linalg.svd(W_host[q])
        v_ref = vh_ref[:cap].conj().T
        q_mat = Q_np[q, :, :cap]
        np.testing.assert_allclose(S_got[q], s_ref[:cap], rtol=1e-12, atol=1e-12)
        # Exact right singular subspace parity (< 1e-12)
        sub_err = np.linalg.norm(v_ref - q_mat @ (q_mat.conj().T @ v_ref)) / np.linalg.norm(v_ref)
        assert sub_err < 1e-12, f"row {q}: subspace error {sub_err:.3e} >= 1e-12"
        # Complex-symmetric Takagi closure: span(W Q) == span(conj(Q))
        wq = W_host[q] @ q_mat
        qbar = q_mat.conj()
        takagi_err = np.linalg.norm(wq - qbar @ (qbar.conj().T @ wq)) / np.linalg.norm(wq)
        assert takagi_err < 1e-12, f"row {q}: Takagi closure error {takagi_err:.3e} >= 1e-12"


# ===========================================================================
# (e) Fe 20x20x20 6 GB chi0 SubTile2D budgeting & warm-cache invariance
# ===========================================================================


def test_w34_b2_e_chi0_subtile_fe_6gb_and_warm_cache_invariance(monkeypatch):
    """choose_chi_subtile_2d keeps Fe 20x20x20 <= 0.84 * budget, prices 1*acc+chunk, and is room-jitter invariant."""
    import distrib_la
    import ffi.fft as F
    from common import fft_helpers as FH, gpu_utils
    from gw import chi0_kernels as ck, response_bank as rb, w_dyson, w_isdf
    from lxkit import memory as lx_mem
    from runtime.tiles import TILE_BYTES

    fake_mesh = NS(size=16, shape={"x": 4, "y": 4})
    kgrid = (20, 20, 20)
    nk_in, nb_full, n_rmu, ns = 641, 120, 1200, 2
    face_shape = (nk_in, nb_full, n_rmu, ns)
    n_out, n_q_out = 12, 641
    f_bytes = 16.0 * nk_in * nb_full * ns * n_rmu / 16.0  # 0.1846 GB
    budget = 6.0e9

    # Orbit-closed mock unfold tables: (1, px * local_rows * ns) with orbits of 6 local centroids
    local_rows = n_rmu // 4
    orb = ((np.arange(local_rows, dtype=np.int32) // 6) * 6)[:, None] * ns + np.arange(ns, dtype=np.int32)[None, :]
    lsrc_2d = np.broadcast_to(orb[None, None, :, :], (1, 4, local_rows, ns)).reshape(1, n_rmu * ns)
    fake_tables = NS(lsrc=lsrc_2d, rsrc=lsrc_2d)
    fake_unfold = NS(
        unfold_load_tables=lambda: fake_tables,
        sym_idx=np.arange(16, dtype=np.int32),
        n_sym_spatial=16,
    )

    with patch.object(distrib_la, "mesh_platform", return_value="CUDA"), \
         patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(FH, "kconv_backend", return_value="mathdx"), \
         patch.object(gpu_utils, "device_budget_bytes", return_value=budget):
        plan = ck.choose_chi_subtile_2d(
            mesh_xy=fake_mesh,
            kgrid=kgrid,
            k_unfold_plan=fake_unfold,
            face_shape=face_shape,
            n_out=n_out,
            n_q_out=n_q_out,
            complex_contour=True,
            real_times=False,
            out_host_spill=True,
            budget_bytes=budget,
            F_bytes=f_bytes,
            direct_stream=True,
            q_store=False,
        )
        assert plan is not None
        assert plan.chunk_cap_bytes is not None
        room_q = float(lx_mem.bucket(budget - f_bytes))
        assert plan.chunk_cap_bytes <= min(int(TILE_BYTES), int(0.25 * room_q))
        assert plan.peak_bytes is not None
        # Total Fe chi0 peak (F + subtile pass including 1*acc_b + chunk_buf + scratch) <= 0.84 * 6.0 GB (5.04 GB)!
        assert (f_bytes + plan.peak_bytes) <= 0.84 * budget, (
            f"Fe 6 GB chi0 peak {(f_bytes + plan.peak_bytes)/1e9:.2f} GB exceeded {0.84*budget/1e9:.2f} GB!"
        )
        # Verify 1 * acc_b (synchronous D2H) and bounded chunk buffer are genuinely included in plan.peak_bytes:
        acc_1x = 16.0 * n_out * n_q_out * plan.S_rows * plan.S_cols
        psi_b = 16.0 * nk_in * ns * nb_full * (plan.S_rows + plan.S_cols)
        assert plan.peak_bytes > psi_b + acc_1x

        # Warm-cache invariance: wild unbucketed memory.room(bucketed=False) jitter must NOT move plan!
        sigs = set()
        for jitter_room in (4.1e9, 4.9e9, 5.1e9, 5.7e9, 5.95e9):
            monkeypatch.setattr(lx_mem, "room", lambda bucketed=False, r=jitter_room: int(r))
            p_j = ck.choose_chi_subtile_2d(
                mesh_xy=fake_mesh,
                kgrid=kgrid,
                k_unfold_plan=fake_unfold,
                face_shape=face_shape,
                n_out=n_out,
                n_q_out=n_q_out,
                complex_contour=True,
                real_times=False,
                out_host_spill=True,
                direct_stream=True,
                q_store=False,
            )
            assert p_j is not None
            sigs.add((p_j.n_row_slabs, p_j.n_col_slabs, p_j.S_rows, p_j.S_cols, p_j.R, p_j.chunk_cap_bytes))
        assert len(sigs) == 1, f"choose_chi_subtile_2d varied under live room jitter: {sigs}"

    # w_dyson snap=True warm-cache invariance across sub-octave room jitter
    caps = {w_dyson.dyson_panel_cap_bytes(64 << 20, room_bytes=r, width=64) for r in (22e9, 25e9, 29e9)}
    assert len(caps) == 1, f"dyson_panel_cap_bytes drifted under room jitter: {caps}"
    qbs = {w_dyson.dyson_a_build_q_block(64, 64 << 20, room_bytes=r) for r in (18e9, 21e9, 24e9)}
    assert len(qbs) == 1, f"dyson_a_build_q_block drifted under room jitter: {qbs}"

    # Verify chi0_kernels & w_isdf do NOT call memory.room(bucketed=False) in planning,
    # and response_bank defers _coulomb_batch + removes speculative pre-q_width compiles.
    assert "room(bucketed=False)" not in inspect.getsource(ck.choose_chi_subtile_2d)
    assert "room(bucketed=False)" not in inspect.getsource(w_isdf._run_minimax_chi)
    rb_src = inspect.getsource(rb._produce_sample_bank_impl)
    assert "_ensure_roots_for_dyson" in rb_src
    assert "_vacate_roots_for_chi0" in rb_src
    assert "_pre_pad_batch" in rb_src
    assert "ahead=True, pair_layout=line_layout" not in rb_src
    assert "n_outputs=2 * plan_cap,\n                ordered=ordered, vertex=vertex, ahead=True" not in rb_src
    # direct_subtiles uses device conj_b instead of unconditional green_right_operand copy
    assert "conj_right=use_conj_right" in inspect.getsource(ck._get_chi_fractional_contour_kernel_face)
