"""Lean production tangential passivity & diagnostic pruning tests.

Verifies:
1. Matrix-free DGKS-reorthogonalized Lanczos passivity matches exact dense
   ``eigvalsh(H F diag(w) F^H H^H)[-1]`` to ``< 1e-12`` for both TRS-even
   (``ordered=False``) and signed particle-hole (``ordered=True``) models,
   on both local and 2D ``2x2`` face layouts, including:
   - passive models and barely-violating (``1 + 3e-6``) models,
   - odd-parity / antisymmetric violating modes orthogonal to ``[1, ..., 1]``,
   - rank-deficient, zero, and ``n=1`` scalar edge cases,
   - NaN / Inf / negative-denominator refusal safety.
2. ``check_round(..., lean_checks=True)`` runs with ``eigh_plan=None``,
   ``held=None``, ``moments=None``, issues zero ``n x n`` eigensolves, and
   matches full ``check_round`` passivity to ``< 1e-12``.
3. ``construct_tangential_poles`` in lean production mode skips post-fit
   ``moment_read`` (M1/M3), skips held reads, skips ``staged_eigh(1, n, n)``,
   records ``NOT_MEASURED`` for omitted diagnostic rows, and surfaces the
   measured ``max ||V^-1/2 W^c(i*eta) V^-1/2||_2`` bound in the certificate.
4. ``response_bank._drop_held_from_groups`` strips held sample IDs without
   mutating cached rule groups and preserves bit-exact fit quadrature weights.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import re
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest


def _rand_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, _ = np.linalg.qr(z)
    return q


def _mesh_2x2():
    import jax
    from jax.sharding import Mesh

    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("needs 4 host devices")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. Matrix-free Lanczos passivity accuracy, odd-parity mode, edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ordered", [False, True])
def test_lanczos_passivity_exact_parity_local_and_face(ordered):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw.tangential_gates import (
        passivity_refusal,
        signed_tangential_passivity,
        tangential_passivity,
    )
    from gw.tangential_recipe import (
        shared_real_pole_gates_ordered_v1,
        shared_real_pole_gates_v1_r3b,
        table_hash,
    )

    mesh = _mesh_2x2()
    gates = shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    rng = np.random.default_rng(701 if ordered else 702)
    n, kp = 32, 16
    eta_ry = 0.08
    # Build an authenticated PSD V^{-1/2} (Hermitian)
    u_v = _rand_unitary(rng, n)
    h_np = (u_v * np.linspace(0.5, 2.0, n)[None, :]) @ u_v.conj().T
    h_inv_np = (u_v * (1.0 / np.linspace(0.5, 2.0, n))[None, :]) @ u_v.conj().T

    # Case 0: physical passive model (max eig = 0.873)
    # Case 1: barely violating non-passive model (max eig = 1.0 + 3e-6)
    # Case 2: odd-parity violation strictly orthogonal to [1, ..., 1] (max eig = 1.05)
    # Case 3: exact zero model (max eig = 0.0)
    odd_vec = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=np.complex128)
    odd_vec /= np.linalg.norm(odd_vec)
    assert abs(np.sum(odd_vec)) < 1e-15

    # Construct orthogonal whitened columns A_q with known singular values, then F_q = V^{1/2} A_q / sqrt(w)
    if ordered:
        mu_row = np.concatenate([-np.geomspace(0.3, 4.0, kp // 2), np.geomspace(0.25, 3.5, kp // 2)])
        w_row = 1.0 / (1.0 + (eta_ry * mu_row) ** 2)
    else:
        poles_row = np.geomspace(0.4, 9.0, kp)
        w_row = 1.0 / (poles_row + eta_ry ** 2)

    specs = [
        ("passive", np.concatenate([[0.873, 0.62, 0.41], np.geomspace(0.2, 1e-4, kp - 3)])),
        ("barely_over", np.concatenate([[1.0 + 3.0e-6, 0.72, 0.51], np.geomspace(0.25, 1e-4, kp - 3)])),
        ("odd_over", np.concatenate([[1.05, 0.40], np.zeros(kp - 2)])),
        ("zero", np.zeros(kp)),
    ]

    factors = []
    exact_max = []
    for name, eigs in specs:
        if name == "zero":
            f_q = np.zeros((n, kp), dtype=np.complex128)
        elif name == "odd_over":
            # Column 0 is strictly odd_vec (orthogonal to all-ones!)
            u_q = _rand_unitary(rng, n)
            # Replace col 0 with odd_vec and orthogonalize col 1 against it
            col1 = u_q[:, 1] - np.vdot(odd_vec, u_q[:, 1]) * odd_vec
            col1 /= np.linalg.norm(col1)
            a_q = np.zeros((n, kp), dtype=np.complex128)
            a_q[:, 0] = np.sqrt(eigs[0]) * odd_vec
            a_q[:, 1] = np.sqrt(eigs[1]) * col1
            f_q = h_inv_np @ (a_q / np.sqrt(w_row)[None, :])
        else:
            u_q = _rand_unitary(rng, n)[:, :kp]
            a_q = u_q * np.sqrt(eigs)[None, :]
            f_q = h_inv_np @ (a_q / np.sqrt(w_row)[None, :])
        factors.append(f_q)
        # Ground-truth Hermitian part spectrum
        hf = h_np @ f_q
        r_true = (hf * w_row[None, :]) @ hf.conj().T
        r_true = 0.5 * (r_true + r_true.conj().T)
        exact_max.append(float(np.linalg.eigvalsh(r_true)[-1]))

    f_stack = np.stack(factors, axis=0)
    h_stack = np.broadcast_to(h_np[None], (4, n, n)).copy()
    p_stack = np.broadcast_to((mu_row if ordered else poles_row)[None], (4, kp)).copy()
    act_stack = np.ones((4, kp), dtype=bool)
    act_stack[2, 2:] = False  # rank-2 active mask on odd_over

    # (a) Local (unsharded) evaluation
    fn = signed_tangential_passivity if ordered else tangential_passivity
    res_local = fn(
        (jnp.asarray(f_stack), jnp.asarray(p_stack), jnp.asarray(act_stack)),
        jnp.asarray(h_stack),
        eta_ry=jnp.float64(eta_ry),
        gates=gates,
    )
    assert np.asarray(res_local["passivity"]).tolist() == [True, False, False, True]
    np.testing.assert_allclose(
        np.asarray(res_local["passivity_max"]), exact_max, rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(np.asarray(res_local["passivity_min"]), 0.0, atol=1e-15)

    # Verify refusal text for barely_over (slot=1)
    ref_txt = passivity_refusal(
        res_local, 1, 7, gates=gates, eta_ev=eta_ry * 13.605693,
        ordered=ordered, gate_hash=table_hash(gates),
    )
    assert ref_txt.startswith("GATE tangential_passivity:") and "q=7" in ref_txt
    assert "lambda_max - 1 = 3.0" in ref_txt

    # (b) 2D Face-sharded evaluation on 2x2 mesh — must match local to < 1e-13!
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    f_face = device_put_process_local(f_stack, face_sh)
    h_face = device_put_process_local(h_stack, face_sh)
    p_rep = device_put_process_local(p_stack, rep_sh)
    a_rep = device_put_process_local(act_stack, rep_sh)
    res_face = fn(
        (f_face, p_rep, a_rep), h_face,
        eta_ry=device_put_process_local(np.float64(eta_ry), rep_sh),
        gates=gates, mesh=mesh,
    )
    for key in ("passivity", "passivity_min", "passivity_max", "passivity_antihermitian_relative"):
        lv = np.asarray(res_local[key])
        fv = np.asarray(jax.device_get(res_face[key]))
        if lv.dtype == bool:
            assert np.array_equal(lv, fv), f"mismatch on {key}"
        else:
            np.testing.assert_allclose(fv, lv, rtol=1e-13, atol=1e-14)


def test_lanczos_passivity_scalar_n1_and_nan_negative_safety():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from gw.tangential_gates import tangential_passivity
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates

    # Scalar n=1 (as in tangential_head_scalar)
    b1 = jnp.asarray([[[0.6 + 0.2j, 0.3 - 0.1j]]], dtype=jnp.complex128)
    p1 = jnp.asarray([[1.0, 2.0]], dtype=jnp.float64)
    a1 = jnp.asarray([[True, True]])
    h1 = jnp.asarray([[[1.0 + 0.0j]]], dtype=jnp.complex128)
    eta = jnp.float64(0.1)
    expected = float((abs(0.6 + 0.2j) ** 2) / (1.0 + 0.01) + (abs(0.3 - 0.1j) ** 2) / (2.0 + 0.01))
    res = tangential_passivity((b1, p1, a1), h1, eta_ry=eta, gates=gates)
    assert bool(np.asarray(res["passivity"])[0]) is True
    np.testing.assert_allclose(float(np.asarray(res["passivity_max"])[0]), expected, rtol=1e-14, atol=1e-15)

    # NaN in factor -> must refuse (False, NaN)
    b_nan = b1.at[0, 0, 0].set(jnp.nan)
    res_nan = tangential_passivity((b_nan, p1, a1), h1, eta_ry=eta, gates=gates)
    assert bool(np.asarray(res_nan["passivity"])[0]) is False
    assert np.isnan(float(np.asarray(res_nan["passivity_max"])[0]))

    # Negative poles + eta^2 <= 0 on an active pole -> must refuse (False, NaN)
    p_neg = jnp.asarray([[-1.0, 2.0]], dtype=jnp.float64)
    res_neg = tangential_passivity((b1, p_neg, a1), h1, eta_ry=eta, gates=gates)
    assert bool(np.asarray(res_neg["passivity"])[0]) is False
    assert np.isnan(float(np.asarray(res_neg["passivity_max"])[0]))


# ---------------------------------------------------------------------------
# 2. Lean check_round: zero n x n eigh, zero held/M1/M3, exact parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ordered", [False, True])
def test_lean_check_round_face_and_local_zero_eigh_and_parity(ordered):
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la

    from common.collectives import device_put_process_local
    from gw import tangential_execution as te
    from gw import tangential_local as tl

    mesh = _mesh_2x2()
    rng = np.random.default_rng(711 if ordered else 712)
    real, n, m = 3, 64, 16
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    u = _rand_unitary(rng, n)
    inv_np = np.broadcast_to(((u * 0.5) @ u.conj().T)[None], (real, n, n)).copy()
    fac_np = (rng.standard_normal((real, n, m)) + 1j * rng.standard_normal((real, n, m))) * 0.05
    if ordered:
        mu_np = np.stack([
            np.concatenate([-np.linspace(0.5, 2.0, m // 2), np.linspace(0.5, 2.0, m // 2)]) + 0.05 * q
            for q in range(real)
        ])
        act_np = np.ones((real, m), dtype=bool)
        signed_f = (
            device_put_process_local(fac_np, face_sh),
            device_put_process_local(mu_np, rep_sh),
            device_put_process_local(act_np, rep_sh),
        )
        model_f = (
            device_put_process_local(fac_np, face_sh),
            device_put_process_local(np.abs(mu_np), rep_sh),
            device_put_process_local(act_np, rep_sh),
        )
    else:
        pol_np = np.stack([np.linspace(0.6, 4.0, m) + 0.1 * q for q in range(real)])
        act_np = np.ones((real, m), dtype=bool)
        model_f = (
            device_put_process_local(fac_np, face_sh),
            device_put_process_local(pol_np, rep_sh),
            device_put_process_local(act_np, rep_sh),
        )
        signed_f = ()
    inv_f = device_put_process_local(inv_np, face_sh)

    # (a) Face lean check_round with eigh_plan=None, held=None, moments=None
    p_face, he_face, rec_face, mom_face = tl.check_round(
        model_f, signed_f, inv_f, None, None, None,
        real=real, nodes=[], eta_ry=0.05, mesh_xy=mesh, eigh_plan=None,
        ordered=ordered, lean_checks=True,
    )
    assert rec_face == {} and mom_face == {} and he_face.shape == (real, 2, 0)
    assert np.all(p_face["passivity"])

    # (b) Local (batch) lean check_round with eigh_plan=None
    b_src = tuple(distrib_la.batch_layout(a, mesh) for a in (signed_f if ordered else model_f))
    b_signed = b_src if ordered else ()
    b_inv = distrib_la.batch_layout(inv_f, mesh)
    p_loc, he_loc, rec_loc, mom_loc = tl.check_round(
        b_src, b_signed, b_inv, None, None, None,
        real=real, nodes=[], eta_ry=0.05, mesh_xy=mesh, eigh_plan=None,
        ordered=ordered, lean_checks=True,
    )
    assert rec_loc == {} and mom_loc == {} and he_loc.shape == (real, 2, 0)
    np.testing.assert_allclose(
        p_face["passivity_max"][:real], p_loc["passivity_max"][:real], rtol=1e-13, atol=1e-14,
    )

    # (c) Compiled HLO of face_passivity_program has ZERO n x n eigensolve custom-calls
    prog = te.face_passivity_program(mesh, ordered)
    pick0 = lambda a: a[:1]
    src_chk = signed_f if ordered else model_f
    hlo = prog.lower(
        jax.tree.map(pick0, src_chk), pick0(inv_f),
        device_put_process_local(np.float64(0.05), rep_sh),
    ).compile().as_text()
    n_pat = re.compile(rf"(?:,|\[){n},{n}\]")
    n_eigh = [
        ln for ln in hlo.splitlines()
        if "custom-call(" in ln
        and any(t in ln.lower() for t in ("heev", "syev", "eigh"))
        and n_pat.search(ln)
    ]
    assert n_eigh == [], f"Unexpected {n}x{n} eigh in lean passivity HLO: {n_eigh}"


# ---------------------------------------------------------------------------
# 3. construct_tangential_poles lean production path & certificate formatting
# ---------------------------------------------------------------------------

def test_constructor_lean_prod_skips_postfit_moment_read_and_staged_eigh(tmp_path, monkeypatch):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common import collectives, gpu_utils
    from file_io import tangential_store as ts_io
    from gw import tangential_capacity as tcap
    from gw import tangential_constructor as tc
    from gw import tangential_execution as te
    from gw import tangential_local as tl
    from gw import tangential_recipe as tr
    from gw import w_isdf
    from lxkit import memory as lx_mem

    mesh = _mesh_2x2()
    nq, n = 2, 8
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 16e9)
    monkeypatch.setattr(lx_mem, "room", lambda bucketed=False: int(14e9))

    gates = tr.shared_real_pole_gates_v1_r3b
    recipe = dict(
        recipe_version="shared_real_pole_v1_r5",
        recipe_hash="lean_prod_recipe",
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
    )
    meta = NS(
        n_rmu=n, n_rmu_padded=n, nspinor=1, nkx=2, nky=1, nkz=1, nk_tot=nq,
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
        recipe=recipe, ordered=False, odd_moments=False, held_samples_omitted=True,
        n_q_irr=nq, q_irr_full_idx=np.arange(nq, dtype=np.int64),
        bank_shape=dict(nq=nq, n=n),
        line_panels=dict(sample_span=(1, 1), counts={}),
    )
    bank = dict(path=str(tmp_path / "bank.h5"), identity="id_lean", tables=dict(sym=NS(trs_allowed=True)))

    moment_reads = []
    held_reads = []
    staged_eigh_calls = []
    check_kwargs = []
    finish_details = []

    class _FakeRoundReader:
        def __init__(self, *_a, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def phase(self):
            return nullcontext(self)

    def _fake_read_samples(_io, *, q_ids, fields, sample_ids=None, sample_span=None, **_kw):
        if "M1" in fields:
            moment_reads.append((tuple(q_ids), tuple(fields)))
        if sample_span is not None:
            held_reads.append((tuple(q_ids), tuple(sample_span)))
        nb = len(q_ids)
        arr = collectives.device_put_process_local(np.zeros((nb, n, n), dtype=np.complex128), face_sh)
        if sample_ids is None:
            return {f: arr for f in fields}, {}
        return {f: arr[:, None].repeat(len(sample_ids), axis=1) for f in fields}, {}

    def _fake_route(*_a, stream_outputs=False, **_kw):
        col_ext = lambda k: max(2, int(-(-max(1, int(k)) // 2) * 2))
        rec = dict(
            retained_output_upper_bound_bytes_per_rank=4096,
            local_selection=dict(aggregate_bytes_per_rank=4096),
            local_reduction=dict(aggregate_bytes_per_rank=4096),
        )
        return "face", rec, col_ext, 2, ("M1", "M3")

    rng = np.random.default_rng(713)
    fac_vals = (rng.standard_normal((1, n, 2)) + 1j * rng.standard_normal((1, n, 2))) * 0.25

    def _fake_face_reduce(*_a, **_kw):
        fac = collectives.device_put_process_local(fac_vals, face_sh)
        pol = collectives.device_put_process_local(np.array([[1.0, 2.0]], dtype=np.float64), rep_sh)
        act = collectives.device_put_process_local(np.array([[True, True]], dtype=bool), rep_sh)
        diag_red = dict(
            gram_diagonal_positive=jnp.array([True]),
            gram_valid=jnp.array([True]),
            retained_metric_positive=jnp.array([True]),
            ritz_eigh_finite=jnp.array([True]),
            gram_min_relative=jnp.array([1.0]),
            gram_floor_relative=jnp.array([1e-12]),
            gram_condition=jnp.array([12.5]),
            retained_rank=jnp.array([2], dtype=jnp.int64),
            gram_spectrum_relative=jnp.ones((1, 4), dtype=jnp.float64),
            metric_initial_infinity_norm=jnp.array([1.0]),
            metric_inverse_root_iterations=jnp.array([1], dtype=jnp.int64),
            metric_inverse_root_residual_relative=jnp.array([0.0]),
            metric_inverse_root_residual_fro=jnp.array([0.0]),
        )
        diag_zero = dict(
            zero_policy=jnp.array([True]),
            dropped_factor_weight_fraction=jnp.array([0.0]),
            dropped_count=jnp.array([0], dtype=jnp.int64),
            factor_weight=jnp.array([1.0]),
            retained_rank=jnp.array([2], dtype=jnp.int64),
        )
        diag_ret = dict(M1=jnp.array([0.0]), M3=jnp.array([0.0]))
        diag_perm = jnp.array([[0, 1]], dtype=jnp.int64)
        return (fac, pol, act), (), (pol, act), (diag_red, diag_zero, diag_ret, diag_perm)

    orig_check_round = tl.check_round

    def _spy_check_round(*a, **kw):
        check_kwargs.append(dict(kw))
        return orig_check_round(*a, **kw)

    import distrib_la as _dla
    fake_plan = _dla.plan("eigh", mesh, n=n, backend="off")

    def _spy_staged_eigh(*a, **kw):
        staged_eigh_calls.append((a[1], kw.get("label")))
        return fake_plan

    from common.progress import LoopProgress
    orig_finish = LoopProgress.finish

    def _spy_finish(self, *a, **kw):
        if kw.get("details"):
            finish_details.extend(kw["details"])
        return orig_finish(self, *a, **kw)

    with ExitStack() as stack:
        for obj, attr, kw in [
            (ts_io, "charge_representation", dict(return_value=True)),
            (ts_io, "validate_tangential_bank", dict(return_value=header)),
            (ts_io, "RoundReader", dict(new=_FakeRoundReader)),
            (ts_io, "read_round_samples", dict(side_effect=_fake_read_samples)),
            (ts_io, "write_tangential_model", dict(return_value=dict(q_span=(0, 1)))),
            (tc, "constructor_route", dict(side_effect=_fake_route)),
            (te, "staged_face_batch_width", dict(return_value=(1, dict(
                selection=dict(resident_bytes_per_rank=0, workspace_bytes_per_rank=0),
                prior_output_bound_per_rank=0,
            )))),
            (tcap, "face_eigh_room", dict(return_value=int(10e9))),
            (tc, "_round_kernels", dict(return_value=NS(apply=lambda a, q: q))),
            (tc, "infinity_directions", dict(return_value=(
                collectives.device_put_process_local(np.zeros((1, n, 2), dtype=np.complex128), face_sh),
                [np.array([1.0, 0.5])],
            ))),
            (tc, "select_round_states", dict(return_value=(
                [(-1.0 + 0.0j,
                  collectives.device_put_process_local(np.zeros((1, n, 2), dtype=np.complex128), face_sh),
                  collectives.device_put_process_local(np.zeros((1, n, 2), dtype=np.complex128), face_sh),
                  collectives.device_put_process_local(np.zeros((1, n, 2), dtype=np.complex128), face_sh))],
                np.array([[2]], dtype=np.int64),
                [[{"role": "imaginary:0", "sample_id": 0, "count": 2}]],
            ))),
            (tl, "check_round", dict(side_effect=_spy_check_round)),
            (te, "face_reduce_decoupled", dict(side_effect=_fake_face_reduce)),
            (te, "staged_eigh", dict(side_effect=_spy_staged_eigh)),
            (te, "staged_eigh_context", dict(return_value={})),
            (tl, "precompile_reduce_round_ahead", dict(return_value=None)),
            (tl, "precompile_round_checks_ahead", dict(return_value=None)),
            (w_isdf, "response_coulomb_powers", dict(return_value=(
                None,
                collectives.device_put_process_local(np.eye(n, dtype=np.complex128)[None], face_sh),
                dict(coulomb_identity=dict(sha256="abc"), support_ranks=[n]),
            ))),
            (tc.ConstructorCapacity, "plan", dict(return_value=dict(
                resident=0, workspace=0, stage="st", aggregate_bytes_per_rank=0,
            ))),
            (tc.ConstructorCapacity, "live", dict(return_value=None)),
            (tc.ConstructorCapacity, "eigenplan", dict(return_value=fake_plan)),
            (LoopProgress, "finish", dict(new=_spy_finish)),
        ]:
            stack.enter_context(patch.object(obj, attr, **kw))
        res = tc.construct_tangential_poles(
            bank, bank, meta, config, mesh_xy=mesh,
            output=str(tmp_path / "model.h5"),
        )

    # Exactly 1 M1/M3 read per round (for Q_inf), ZERO post-fit moment_read, ZERO held reads!
    assert len(moment_reads) == nq, f"Expected {nq} Q_inf moment reads only, got {moment_reads}"
    assert held_reads == [], f"Expected zero held sample_span reads, got {held_reads}"
    # Zero staged_eigh calls for scalar passivity!
    assert not any(lbl == "scalar passivity" for _, lbl in staged_eigh_calls)
    # check_round received lean_checks=True and eigh_plan=None on every round
    assert len(check_kwargs) == nq
    assert all(kw["lean_checks"] is True and kw["eigh_plan"] is None for kw in check_kwargs)
    # Receipts mark passivity PASS (with real passivity_max) and omitted rows NOT_MEASURED
    for rc in res["q_receipts"]:
        gates_by_name = {g["name"]: g for g in rc["gates"]}
        assert gates_by_name["passivity"]["status"] == "PASS"
        assert float(gates_by_name["passivity"]["value"]["passivity_max"][0]) > 0.0
        for omitted in ("held_w", "model_reciprocity", "full_m1_defect", "full_m3_defect"):
            assert gates_by_name[omitted]["status"] == "NOT_MEASURED"
    # Terse certificate line includes the real measured spectral norm bound <= 1.0
    cert_lines = [val for key, val in finish_details if key == "certificate"]
    assert len(cert_lines) == 1
    assert "passivity PASS (max ||V^-1/2 W^c(i*eta) V^-1/2||_2 =" in cert_lines[0]
    assert "<= 1.0)" in cert_lines[0]


# ---------------------------------------------------------------------------
# 4. response_bank._drop_held_from_groups non-mutating & bit-exact
# ---------------------------------------------------------------------------

def test_drop_held_from_groups_preserves_fit_weights_and_drops_empty():
    from gw.response_bank import _drop_held_from_groups

    g0 = dict(
        members=[0, 1, 2, 3],
        t=np.array([0.1, 0.2]),
        count=2,
        value=np.arange(16, dtype=np.complex128).reshape(4, 2, 2),
        derivative=np.arange(100, 116, dtype=np.complex128).reshape(4, 2, 2),
        sampled_error=np.array([1e-9, 2e-9, 3e-9, 4e-9]),
        coefficient_mass=np.array([1.0, 2.0, 3.0, 4.0]),
    )
    g1 = dict(
        members=[4, 5],
        t=np.array([0.3]),
        count=1,
        value=np.ones((2, 2, 1), dtype=np.complex128),
        derivative=np.ones((2, 2, 1), dtype=np.complex128),
        sampled_error=np.array([5e-9, 6e-9]),
        coefficient_mass=np.array([5.0, 6.0]),
    )
    orig_members_0 = list(g0["members"])
    filtered = _drop_held_from_groups([g0, g1], frozenset({1, 4, 5}))
    # Input group untouched (SC rule cache safe)
    assert g0["members"] == orig_members_0
    # g1 dropped completely because all its members were held
    assert len(filtered) == 1
    assert filtered[0]["members"] == [0, 2, 3]
    np.testing.assert_array_equal(filtered[0]["value"], g0["value"][[0, 2, 3]])
    np.testing.assert_array_equal(filtered[0]["derivative"], g0["derivative"][[0, 2, 3]])
    np.testing.assert_array_equal(filtered[0]["t"], g0["t"])


def test_should_omit_held_disabled_when_write_w_export_enabled():
    from gw.response_bank import _should_omit_held

    kw = dict(
        vertex=None,
        held_dense_raw={18, 19},
        certify_trim=False,
        tail_policy="standard",
        meta=NS(tangential_response_blocks=None),
        header={"complete": False},
        held_already=False,
    )
    cfg_prod = NS(debug=NS(sigma_freq_debug_output=False, write_w=False))
    cfg_export = NS(debug=NS(sigma_freq_debug_output=False, write_w=True))
    assert _should_omit_held(cfg_prod, **kw) is True
    assert _should_omit_held(cfg_export, **kw) is False

