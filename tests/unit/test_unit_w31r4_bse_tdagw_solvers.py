"""Wave 31.5 Builder R4 behavioral unit tests for bse/, tdagw/, and solvers/ fixes.

Covers every Blocker, High, Medium, and Hygiene item in the R4 scope:
  1. src/bse/:
     - Blocker #1: exciton_bands._precond_w_q0 returns _W_q0_for_precond under kgrid_fine
       (with fallback to W_q[:, :, 0, 0, 0]); bse_densify checks full_bse W_q reciprocity
       BEFORE popping W_q.
     - High #7: exciton_bands passes decouple_galerkin_nodes from read_downfold_provenance,
       preflight-refuses kgrid_fine + --w-coarse-grid and kgrid_fine + head_minibz_average,
       provides CLI help strings for --vq-mode/--alpha/--eps-tik/--out-prefix, and passes
       resolved zeta_path into _emit_exb_intro so zeta_q.h5 appears in INPUT FILES.
     - High #10: _price_davidson_basis admits against memory.room(bucketed=False),
       _w_plan receives and admits against remaining room, and mocked memory modules still work.
     - Hygiene: bse_densify.clear_lr_convert_cache(), structured extra=message(...) on
       bse_densify real_output fallback and bse_nontda unstable root warnings, and
       cli_main() on bse_jax and exciton_bands.
  2. src/tdagw/:
     - Blocker #1: device_put_process_local(..., NamedSharding(mesh, P())) replaces single-device
       jnp.asarray / jnp.zeros in propagate.py, model.py, and snapshot_runtime.py.
     - High #4: snapshot_runtime removes unbounded all-q _vertex_cache and t_base_cache,
       streams one q per step, and deletes Tdev at the end of each iq iteration.
     - High #5: dynsig._copy_gw_deck rewrites relative path-valued keys to abspath(src_dir/val);
       stale sigma_w_model = tangential strings replaced with compute_mode = tangential.
     - High #6: propagate.run_propagation deletes device sample leaves immediately after
       gathering and clears samples/state refs; model.load_td_model skips unused V_q0_stored /
       V_q0_bse / g0_X unless keep_exchange_crosscheck=True.
     - Medium #13: td_config validates tf > t0 and dt_measure > 0; propagate._sample skips
       ph["dsig"] when use_v0=True; eom.current_operator reads ntr = rho.shape[0];
       tdgw_jax exposes cli_main().
  3. src/solvers/:
     - Blocker #2: time_integrators._dp54_accepted_step terminates immediately on NaN/Inf
       without hanging inside lax.while_loop and floors _min_step(t) >= 1e-15.
     - High #7: sternheimer_solve custom JVP sign matches central finite differences for both
       b_dot and op_dot; CG squared-norm guard uses finfo.tiny (converging at ||b|| = 1e-10)
       and freezes non-finite rows cleanly.
     - High #8: bse_sp_davidson guards empty (0, 0) projected matrices and zero Nc columns
       (all-unstable subspace) and zero-guards _metric_orthonormal diagonal norms.
     - Medium #14: dos.geometric_windows, dos.dos_weighted_windows, and
       pseudobands_v2._place_windows_v2 shift energies relative to E_fermi and gate
       E_cross > E_fermi and F > 0 against infinite loops.
"""
from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh_1x1() -> Mesh:
    dev = np.array(jax.local_devices()[:1]).reshape(1, 1)
    return Mesh(dev, ("x", "y"))


def _write_min_exb_deck(tmp_path: Path, extra_lines: list[str] | None = None) -> Path:
    deck = tmp_path / "cohsex.in"
    lines = [
        "[cohsex]",
        "sys_dim = 2",
        "wfn_file = WFN.h5",
        "centroids_file = centroids.txt",
        "number_bands = 8",
        "nval = 2",
        "ncond = 4",
        "number_val_bands_fine = 2",
        "number_cond_bands_fine = 2",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    lines.extend([
        "K_POINTS crystal_b",
        "2",
        "0.0 0.0 0.0 2 # G",
        "0.5 0.0 0.0 1 # X",
    ])
    deck.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return deck


# ===========================================================================
# 1. src/bse/ tests
# ===========================================================================

def test_bse_precond_w_q0_prefers_stashed_slice_and_checks_reciprocity():
    from bse.exciton_bands import _precond_w_q0

    mesh = _mesh_1x1()
    sh_w = NamedSharding(mesh, P("x", "y", None, None, None))
    sh_2d = NamedSharding(mesh, P("x", "y"))
    args_tda = SimpleNamespace(full_bse=False, input="cohsex.in")
    args_full = SimpleNamespace(full_bse=True, input="cohsex.in")

    # 1) kgrid_fine payload: W_q is None, _W_q0_for_precond is present -> returns it!
    stashed = jax.device_put(jnp.array([[1.0 + 0.0j, 0.2j], [-0.2j, 2.0 + 0.0j]]), sh_2d)
    got = _precond_w_q0(args_tda, {"W_q": None, "_W_q0_for_precond": stashed})
    assert got is stashed

    # 2) Native payload: falls back to W_q[:, :, 0, 0, 0].
    w_q = jax.device_put(np.zeros((2, 2, 2, 2, 1), dtype=np.complex128), sh_w)
    w_q = w_q.at[:, :, 0, 0, 0].set(stashed)
    got_native = _precond_w_q0(args_tda, {"W_q": w_q})
    np.testing.assert_allclose(np.asarray(got_native), np.asarray(stashed))

    # 3) Neither present -> None.
    assert _precond_w_q0(args_tda, {"W_q": None}) is None

    # 4) full_bse=True with non-reciprocal W_q refuses cleanly.
    bad = np.zeros((2, 2, 2, 2, 1), dtype=np.complex128)
    bad[0, 0, 1, 0, 0] = 1.0 + 2.0j  # self-conjugate q=(1,0,0) with nonzero imag breaks W(q)=conj(W(-q))
    bad_dev = jax.device_put(bad, sh_w)
    with pytest.raises(ValueError, match="conjugate-reciprocal"):
        _precond_w_q0(args_full, {"W_q": bad_dev})


def test_bse_densify_full_bse_checks_reciprocity_before_popping_w_q(tmp_path):
    from bse import bse_densify as BD
    from gw.gw_config import _DECK_NAMED_KEYS

    # Unit check on _deck_full_bse_enabled with _DECK_NAMED_KEYS default "" trap.
    assert not BD._deck_full_bse_enabled({"full_bse": "", _DECK_NAMED_KEYS: frozenset()})
    assert BD._deck_full_bse_enabled({"full_bse": "", _DECK_NAMED_KEYS: frozenset({"full_bse"})})
    assert BD._deck_full_bse_enabled({"full_bse": "true", _DECK_NAMED_KEYS: frozenset({"full_bse"})})
    assert not BD._deck_full_bse_enabled({"full_bse": "false", _DECK_NAMED_KEYS: frozenset({"full_bse"})})

    # Behavioral check: _interpolate_bse_data_to_grid refuses non-reciprocal W_q under full_bse
    # BEFORE popping data["W_q"] or running htransform.
    deck = _write_min_exb_deck(tmp_path, [
        "kgrid_fine = 4 4 1",
        "full_bse = true",
    ])
    mesh = _mesh_1x1()
    sh_w = NamedSharding(mesh, P("x", "y", None, None, None))
    bad_w = np.zeros((2, 2, 2, 2, 1), dtype=np.complex128)
    bad_w[0, 0, 1, 0, 0] = 0.5 + 1.5j  # breaks W(q) = conj(W(-q)) at q=(1,0,0) == -q
    data = {
        "nkx": 2, "nky": 2, "nkz": 1,
        "n_val": 2, "n_cond": 2, "n_val_pad": 2, "n_cond_pad": 2,
        "n_rmu": 2, "n_rmu_pad": 2,
        "w_loaded": True,
        "W_q": jax.device_put(bad_w, sh_w),
    }
    fake_wfn = SimpleNamespace(
        kgrid=np.array([2, 2, 1]),
        nelec=4,
        nbnd=8,
        energies=np.zeros((1, 8)),
        fft_grid=np.array([4, 4, 4]),
    )
    fake_sym = SimpleNamespace(nk_tot=4, nk_red=1)
    restart_stub = tmp_path / "restart.h5"
    wfn_stub = tmp_path / "WFN.h5"
    import h5py
    with h5py.File(wfn_stub, "w") as fh:
        fh.attrs["stub"] = 1
    with h5py.File(restart_stub, "w") as fh:
        fh.attrs["n_rmu"] = 2

    with pytest.raises(ValueError, match="conjugate-reciprocal"):
        BD._interpolate_bse_data_to_grid(
            data, (4, 4, 1), str(restart_stub), str(deck), mesh,
            wfn=fake_wfn, sym=fake_sym,
        )
    # W_q must NOT have been popped before the refusal.
    assert data["W_q"] is not None


def test_bse_exciton_bands_preflight_refusals_help_downfold_and_zeta_intro(tmp_path, capsys, monkeypatch):
    from bse import exciton_bands as exb

    # 1) Parser help strings on --vq-mode, --alpha, --eps-tik, --out-prefix.
    ap = exb.build_parser()
    actions = {opt: act for act in ap._actions for opt in act.option_strings}
    for flag in ("--vq-mode", "--alpha", "--eps-tik", "--out-prefix"):
        assert flag in actions
        assert actions[flag].help and len(actions[flag].help.strip()) >= 15

    # 2) deck_settings refuses kgrid_fine + --w-coarse-grid upfront.
    deck_fine = _write_min_exb_deck(tmp_path, ["kgrid_fine = 4 4 1"])
    args = ap.parse_args(["-i", str(deck_fine), "--w-coarse-grid", "2,2,1"])
    with pytest.raises(SystemExit):
        exb.deck_settings(ap, args)
    err = capsys.readouterr().err
    assert "GATE exb_kgrid_fine_w_coarse_grid" in err

    # 3) deck_settings refuses kgrid_fine + head_minibz_average = true upfront.
    deck_head = _write_min_exb_deck(tmp_path, ["kgrid_fine = 4 4 1", "head_minibz_average = true"])
    args_h = ap.parse_args(["-i", str(deck_head)])
    with pytest.raises(SystemExit):
        exb.deck_settings(ap, args_h)
    err_h = capsys.readouterr().err
    assert "GATE exb_kgrid_fine_head_minibz" in err_h

    # 4) Stage-4 defense-in-depth guards also refuse cleanly instead of NoneType.shape.
    with pytest.raises(ValueError, match="GATE exb_kgrid_fine_w_coarse_grid"):
        exb._pop_coarse_w_q({"W_q": None})
    with pytest.raises(ValueError, match="GATE exb_kgrid_fine_head_minibz"):
        exb._build_checked_head_dipole_operand(
            args_h, {"densified": True}, 16, 2, 2, 2, 2, mesh_xy=_mesh_1x1()
        )

    # 5) _is_downfolded_restart delegates to read_downfold_provenance and main passes
    #    decouple_galerkin_nodes=_is_downfolded_restart(restart_file) to ht.initialize_wfns.
    import file_io
    monkeypatch.setattr(file_io, "read_downfold_provenance", lambda p: {"source": "parent"} if "df" in p else None)
    assert exb._is_downfolded_restart("df_restart.h5") is True
    assert exb._is_downfolded_restart("plain_restart.h5") is False
    main_src = inspect.getsource(exb.main)
    assert "decouple_galerkin_nodes=_is_downfolded_restart(restart_file)" in main_src

    # 6) _emit_exb_intro includes resolved zeta_path (even inside tmp/) in INPUT FILES.
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    zeta_h5 = tmp_dir / "zeta_q.h5"
    zeta_h5.write_bytes(b"stub")
    captured_specs = []
    import common.input_preflight as ipf
    monkeypatch.setattr(ipf, "validate_input_files", lambda specs, **kw: captured_specs.extend(specs) or [])
    monkeypatch.setattr(exb, "deck_flag_rows", lambda _p: ())
    monkeypatch.setattr(exb, "exb_method_rows", lambda *_a, **_k: ())
    monkeypatch.setattr(exb, "exb_parameter_rows", lambda *_a, **_k: ())
    monkeypatch.setattr(exb, "kv_block_lines", lambda *_a, **_k: ())
    monkeypatch.setattr(exb, "abs_path", lambda p: str(p))
    import common.memory_plan as mp
    monkeypatch.setattr(mp, "device_memory_limits", lambda _rt: (8e9, 10e9, 12e9, "CPU", (1, 1)))
    monkeypatch.setattr(mp, "build_exciton_bands_memory_plan", lambda **_k: SimpleNamespace())

    flags_calls = []
    compact_calls = []
    monkeypatch.setattr(exb, "exb_parameter_rows", lambda *_a, **kw: compact_calls.append(kw.get("compact")) or ())

    class _FakeReport:
        runtime = None
        def __init__(self, verbose: bool = False):
            self._v = verbose
        def _verbose(self): return self._v
        def flags(self, *a, **k): flags_calls.append(a)
        def heading(self, *_a, **_k): pass
        def emit_lines(self, *_a, **_k): pass
        def parameters(self, *_a, **_k): pass
        def input_files_card(self, *_a, **_k): pass
        def electronic_structure(self, *_a, **_k): pass
        def memory_plan(self, *_a, **_k): pass
        def environment(self, *_a, **_k): pass

    fake_wfn = SimpleNamespace(kgrid=(2, 2, 1), energies=np.zeros((1, 8)), nelec=4, nspinor=1)
    fake_sym = SimpleNamespace(nk_red=1, nk_tot=4, Rinv_grid=np.eye(3, dtype=int)[None], time_reversal=False)
    fake_plan = SimpleNamespace(
        requested="auto", backend="jax",
        requested_batched_route="auto", batched_route="local",
    )
    fake_args = SimpleNamespace(
        input=str(deck_fine), vq_mode="refit", eqp=None, dipole=None,
        n_val=2, n_cond=2, n_eig=4, full_bse=False, davidson_m_max=None,
        deck_named=frozenset(),
    )
    exb._emit_exb_intro(
        _FakeReport(verbose=False), fake_args, {}, fake_wfn, fake_sym,
        str(tmp_path / "WFN.h5"), str(tmp_dir / "restart.h5"),
        fake_plan, "G-X", 4, zeta_path=str(zeta_h5),
    )
    assert flags_calls == [] and compact_calls == [True]
    zeta_specs = [s for s in captured_specs if getattr(s, "kind", None) == "zeta"]
    assert len(zeta_specs) == 1
    assert zeta_specs[0].path == str(zeta_h5)

    exb._emit_exb_intro(
        _FakeReport(verbose=True), fake_args, {}, fake_wfn, fake_sym,
        str(tmp_path / "WFN.h5"), str(tmp_dir / "restart.h5"),
        fake_plan, "G-X", 4, zeta_path=str(zeta_h5),
    )
    assert len(flags_calls) == 1 and compact_calls == [True, False]


def test_bse_price_davidson_basis_and_w_plan_admit_against_remaining_room(monkeypatch):
    from bse import bse_solve as BS
    from bse import bse_stack_matvec as BSM
    from lxkit import memory
    import common.gpu_utils as gpu_utils

    mesh = _mesh_1x1()
    X0 = jnp.zeros((2, 2, 2, 4), dtype=jnp.complex128)
    admitted = []

    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 80_000_000_000.0)
    monkeypatch.setattr(memory, "run", lambda: {"budget": 80_000_000_000.0})
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: 12_345_678 if not bucketed else 12_000_000)
    monkeypatch.setattr(memory, "book", lambda *_a, **_k: None)
    monkeypatch.setattr(memory, "admit", lambda stage, price, room, **_k: admitted.append((stage, room)))

    BS._price_davidson_basis(10, X0, mesh)
    assert admitted[-1] == ("bse.davidson_basis", 12_345_678)

    W_R = jnp.zeros((4, 4, 2, 2, 1), dtype=jnp.float64)
    mu = (jnp.zeros((4, 2, 1, 4), dtype=jnp.complex128),)
    nu = (jnp.zeros((4, 2, 1, 4), dtype=jnp.complex128),)
    BSM._w_plan("xla", 2, W_R, mu, nu)
    assert admitted[-1] == ("bse.w_term", 12_345_678)

    # Explicit remaining room passed in is respected directly.
    BSM._w_plan("xla", 2, W_R, mu, nu, room_bytes=5_555_555)
    assert admitted[-1] == ("bse.w_term", 5_555_555)

    # Mocked memory without 'budget' in memory.run() falls back cleanly to device_budget_bytes().
    monkeypatch.setattr(memory, "run", lambda: {})
    BS._price_davidson_basis(10, X0, mesh)
    assert admitted[-1] == ("bse.davidson_basis", 80_000_000_000.0)
    BSM._w_plan("xla", 2, W_R, mu, nu)
    assert admitted[-1] == ("bse.w_term", 80_000_000_000.0)


def test_bse_hygiene_clear_cache_structured_warnings_and_cli_main(monkeypatch, caplog):
    from bse import bse_densify as BD
    from bse import bse_jax, bse_nontda, exciton_bands

    # 1) clear_lr_convert_cache clears _LR_CONVERT_CACHE.
    BD._LR_CONVERT_CACHE[("dummy",)] = ("exe", 1)
    assert len(BD._LR_CONVERT_CACHE) >= 1
    BD.clear_lr_convert_cache()
    assert len(BD._LR_CONVERT_CACHE) == 0

    # 2) Structured extra=message(...) on bse_densify real_output non-real fallback.
    mesh = _mesh_1x1()
    sh_w = NamedSharding(mesh, P("x", "y", None, None, None))
    sh_a = NamedSharding(mesh, P(None, None, ("x", "y")))
    W_c = jax.device_put(np.full((2, 2, 2, 1, 1), 1.0 + 0.5j, dtype=np.complex128), sh_w)
    A_c = jax.device_put(np.zeros((2, 1, 2), dtype=np.complex128), sh_a)
    D_c = np.zeros((2, 1, 1), dtype=np.complex128)
    A_f = jax.device_put(np.zeros((2, 1, 2), dtype=np.complex128), sh_a)
    D_f = np.zeros((2, 1, 1), dtype=np.complex128)
    from ffi import fft as F
    with F.xla_reference(), caplog.at_level(logging.WARNING, logger=BD.__name__):
        W_out = BD.densify_w_srlr(
            W_c, A_c, D_c, A_f, D_f,
            mesh_xy=mesh, w_spec=P("x", "y", None, None, None),
            fine_grid=(2, 1, 1), embedding=None, output="R", real_output=True,
        )
    assert jnp.iscomplexobj(W_out)
    recs = [r for r in caplog.records if getattr(r, "lorrax", {}).get("id") == "bse_densify_w_r_non_real_fallback"]
    assert len(recs) >= 1

    # 3) Structured extra=message(...) on bse_nontda unstable root warning (verified via AST + runtime).
    nontda_src = inspect.getsource(bse_nontda._solve_nontda_davidson)
    assert 'id="bse_nontda_unstable_root"' in nontda_src
    assert "extra=message(" in nontda_src

    # 4) cli_main exposed on bse_jax and exciton_bands.
    import runtime
    called = []
    monkeypatch.setattr(runtime, "run_main_and_finalize", lambda fn, argv=None: called.append((fn, argv)) or 0)
    for mod in (bse_jax, exciton_bands):
        assert callable(getattr(mod, "cli_main", None))
        with pytest.raises(SystemExit) as exc_help:
            mod.cli_main(["--help"])
        assert exc_help.value.code == 0
        with pytest.raises(SystemExit) as exc_bad:
            mod.cli_main(["--definitely-unknown-flag"])
        assert exc_bad.value.code == 2
        rc = mod.cli_main(["-i", "dummy.in"])
        assert rc == 0
        assert called[-1] == (mod.main, ["-i", "dummy.in"])


# ===========================================================================
# 2. src/tdagw/ tests
# ===========================================================================

def test_tdagw_p_gt_1_sharding_and_sample_deletion_and_use_v0_guard(monkeypatch):
    from tdagw import eom, propagate as tp
    from tdagw.self_energy import SelfEnergyModel

    mesh = _mesh_1x1()
    nk, nb, ntr = 2, 2, 2
    host = dict(
        e_qp=np.tile(np.array([-0.5, 0.5]), (nk, 1)),
        f_kn=np.tile(np.array([1.0, 0.0]), (nk, 1)),
        r_inter=np.zeros((3, nk, nb, nb), dtype=np.complex128),
        gamma=np.zeros((nb, nb), dtype=np.float64),
        w_k=np.full((nk,), 1.0 / nk, dtype=np.float64),
        v0_inter=np.ones((3, nk, nb, nb), dtype=np.complex128) * 0.1,
        v0_intra=np.ones((3, nk, nb), dtype=np.complex128) * 0.2,
        intra=None,
    )
    host["r_inter"][0, :, 0, 1] = 0.3
    host["r_inter"][0, :, 1, 0] = 0.3
    ops, nk_pad = tp.place_operators(host, mesh)
    assert nk_pad == nk

    # 1) _replicate places via device_put_process_local onto NamedSharding(mesh, P()).
    arr = tp._replicate([1.0, 2.0], mesh, np.float64)
    assert isinstance(arr, jax.Array)
    assert arr.sharding == NamedSharding(mesh, P())
    arr_none = tp._replicate([1.0, 2.0], None, np.float64)
    assert np.allclose(np.asarray(arr_none), [1.0, 2.0])

    # 2) eom.current_operator reads ntr = rho.shape[0] when dsigma is None (use_v0=True).
    rho0 = np.zeros((ntr, nk, nb, nb), dtype=np.complex128)
    rho0[:, :, 0, 0] = 1.0
    rho_dev = tp.place_state(rho0, mesh)
    v_op = eom.current_operator(ops, None, use_v0=True, inter_only=False, rho=rho_dev)
    assert v_op.shape == (3, ntr, nk, nb, nb)
    cur = eom.current(ops, rho_dev, None, cell_volume=10.0, nspinor=1, use_v0=True, inter_only=False)
    assert cur.shape == (ntr, 3)

    # 3) _sample guards ph["dsig"] when use_v0=True and calls it when use_v0=False.
    dsig_calls = [0]
    def _fake_dsig(_t, r):
        dsig_calls[0] += 1
        return jnp.zeros_like(r)

    drive = lambda _t: jnp.zeros((ntr, 3), dtype=jnp.float64)
    spec_v0 = tp.SampleSpec(kinds=(("cur_v0", "current", (("use_v0", True), ("inter_only", False))),))
    fn_v0 = tp._sample({"dsig": _fake_dsig}, ops, spec_v0, drive, cell_volume=10.0, nspinor=1)
    out_v0 = fn_v0(jnp.float64(0.0), rho_dev)
    assert dsig_calls[0] == 0
    assert out_v0["cur_v0"].shape == (ntr, 3)

    spec_full = tp.SampleSpec(kinds=(("cur_full", "current", (("use_v0", False), ("inter_only", False))),))
    fn_full = tp._sample({"dsig": _fake_dsig}, ops, spec_full, drive, cell_volume=10.0, nspinor=1)
    fn_full(jnp.float64(0.0), rho_dev)
    assert dsig_calls[0] == 1

    # 4) run_propagation (fixed + dp54) uses device_put_process_local and deletes sample device leaves!
    model = SelfEnergyModel(apply=lambda _p, rho, _t: jnp.zeros_like(rho), params=None, linear=True, name="zero")
    put_calls = []
    real_put = tp.device_put_process_local
    def _spy_put(x, sh):
        put_calls.append((np.asarray(x).shape, sh))
        return real_put(x, sh)
    monkeypatch.setattr(tp, "device_put_process_local", _spy_put)

    seen_sample_leaves = []
    real_gather = tp._gather_samples_chunked
    def _spy_gather(samples, *a, **k):
        seen_sample_leaves.extend([leaf for leaf in jax.tree.leaves(samples) if isinstance(leaf, jax.Array)])
        return real_gather(samples, *a, **k)
    monkeypatch.setattr(tp, "_gather_samples_chunked", _spy_gather)

    mtsteps = np.array([0.0, 0.2, 0.4, 0.6], dtype=np.float64)
    for method in ("rk4", "dp54"):
        put_calls.clear()
        seen_sample_leaves.clear()
        cfg = tp.PropagatorConfig(
            method=method, t0=0.0, tf=0.6, dt_measure=0.2,
            dt=(0.1 if method == "rk4" else None), chunk=2,
            n_corr=1, remainder=False,
            atol=1e-6, rtol=1e-6, max_step=0.2,
        )
        chunks = []
        tp.run_propagation(
            cfg, spec_v0, rho_dev, ops, model, drive, mesh,
            cell_volume=10.0, nspinor=1, count=ntr * nk * nb * nb,
            mtsteps=mtsteps,
            on_chunk=lambda i0, i1, h, st, t: chunks.append((i0, i1, h["cur_v0"].shape)),
        )
        assert len(chunks) == 2
        assert len(put_calls) > 0, f"expected device_put_process_local calls for {method}"
        assert all(sh == NamedSharding(mesh, P()) for _, sh in put_calls)
        assert len(seen_sample_leaves) > 0
        assert all(leaf.is_deleted() for leaf in seen_sample_leaves)


def test_tdagw_snapshot_runtime_streams_without_all_q_cache_and_deletes_tdev(monkeypatch):
    from tdagw import snapshot_collision as sc
    from tdagw import snapshot_runtime as sr

    mesh = _mesh_1x1()
    nk, nb = 3, 2
    vertex_calls = []
    seen_tdevs = []

    T0 = np.zeros((nk, nb, nb, 1), dtype=np.complex128)
    prepared = {
        "nk": nk,
        "nb": nb,
        "nb_chi": nb,
        "nb_sigma": nb,
        "mesh": mesh,
        "energy": np.tile(np.array([-0.5, 0.5]), (nk, 1)),
        "occupations": np.tile(np.array([1.0, 0.0]), (nk, 1)),
        "spin_weight": 2.0,
        "kmq": [np.arange(nk, dtype=np.int32) for _ in range(nk)],
        "q_negative": np.arange(nk, dtype=np.int32),
        "vertices": lambda iq: (vertex_calls.append(iq) or (T0.copy(), {"q": iq})),
    }

    def _fake_sampler(Tdev, *_args):
        seen_tdevs.append(Tdev)
        return jnp.zeros((1, 1), dtype=jnp.complex128)

    monkeypatch.setattr(sr.SS, "make_projected_sampler", lambda *_a, **_k: _fake_sampler)
    monkeypatch.setattr(sr.SS, "screen_snapshot", lambda sampler, *_a, **_k: (
        sampler(np.array([0.1 + 0.1j])),
        {
            "correlation": (np.array([1.0]), np.zeros((1, 1, 1), complex)),
            "lesser": (np.array([1.0]), np.zeros((1, 1, 1), complex)),
            "receipt": {
                "fit_order": 1,
                "bubble_check_error": 0.0,
                "screening_check_error": 0.0,
                "noise_check_error": 0.0,
            },
        },
    )[1])
    monkeypatch.setattr(sr.kr, "evaluate", lambda *_a, **_k: np.zeros((1, 1), complex))
    monkeypatch.setattr(sc, "q_sigma_operators", lambda *_a, **_k: {
        k: np.zeros((nk, nb, nb), complex) for k in ("gamma", "injection", "m_h", "static")
    })

    # Setup must NOT prefetch all-q vertices into an unbounded t_base_cache.
    ev, _cache = sr.make_snapshot_evaluator(
        prepared,
        {"b_lo": 0, "n_active": nb, "screening": "joint", "eta_ry": 0.05, "adiabatic_ry": 0.05},
    )
    assert vertex_calls == []
    assert "_vertex_cache" not in inspect.getsource(sr.prepare_projected_source)
    assert "t_base_cache" not in inspect.getsource(sr.make_snapshot_evaluator)

    basis = {
        "U": np.tile(np.eye(nb, dtype=np.complex128), (nk, 1, 1)),
        "e": prepared["energy"],
        "rho": np.tile(np.diag([1.0, 0.0]).astype(np.complex128), (nk, 1, 1)),
    }
    ev(basis, equilibrium=True)
    assert vertex_calls == [0, 1, 2]
    assert len(seen_tdevs) == nk
    # Every streamed Tdev must be explicitly deleted after its iq iteration finishes.
    assert all(isinstance(t, jax.Array) and t.is_deleted() for t in seen_tdevs)


def test_tdagw_copy_gw_deck_rewrites_relative_paths_and_tangential_strings(tmp_path):
    from tdagw import dynsig

    src_dir = tmp_path / "src_gw"
    src_dir.mkdir()
    deck = src_dir / "cohsex.in"
    deck.write_text(
        "\n".join([
            "[cohsex]",
            "wfn_file = ../shared/WFN.h5  # main wfn",
            "centroids_file = ./centroids_frac.txt",
            "kin_ion_file = sub/kin_ion.h5",
            "dipole_file = 'dip/dipole.h5'",
            "eqp_corrections = eqp1.dat",
            "eqp_co_corrections = false",
            "eqp_file rel_eqp.dat",
            "pseudo_dir = ../pseudo",
            "bgw_vcoul_file = /abs/already/vcoul.h5",
            "write_restart_tensors = true",
        ]) + "\n",
        encoding="utf-8",
    )
    workdir = tmp_path / "workdir" / "run1"
    copied = Path(dynsig._copy_gw_deck(str(deck), str(workdir)))
    text = copied.read_text(encoding="utf-8")

    expected = {
        "wfn_file": os.path.abspath(os.path.join(src_dir, "../shared/WFN.h5")),
        "centroids_file": os.path.abspath(os.path.join(src_dir, "./centroids_frac.txt")),
        "kin_ion_file": os.path.abspath(os.path.join(src_dir, "sub/kin_ion.h5")),
        "dipole_file": os.path.abspath(os.path.join(src_dir, "dip/dipole.h5")),
        "eqp_corrections": os.path.abspath(os.path.join(src_dir, "eqp1.dat")),
        "eqp_file": os.path.abspath(os.path.join(src_dir, "rel_eqp.dat")),
        "pseudo_dir": os.path.abspath(os.path.join(src_dir, "../pseudo")),
        "bgw_vcoul_file": "/abs/already/vcoul.h5",
    }
    for key, abs_val in expected.items():
        assert abs_val in text, f"{key} was not rewritten to {abs_val}:\n{text}"
    assert "eqp_co_corrections = false" in text
    assert "write_restart_tensors = false" in text

    # Stale sigma_w_model = tangential references must be replaced by compute_mode = tangential.
    dynsig_src = (REPO_ROOT / "src/tdagw/dynsig.py").read_text(encoding="utf-8")
    tdcfg_src = (REPO_ROOT / "src/tdagw/td_config.py").read_text(encoding="utf-8")
    assert "sigma_w_model = tangential" not in dynsig_src
    assert "sigma_w_model = tangential" not in tdcfg_src
    assert "compute_mode = tangential" in dynsig_src
    assert "compute_mode = tangential" in tdcfg_src


def test_tdagw_model_skips_unused_exchange_crosscheck_and_sample_psi_replicates(tmp_path, monkeypatch):
    from tdagw import model as tm

    mesh = _mesh_1x1()
    sh_x = NamedSharding(mesh, P(None, None, None, "x"))
    sh_w = NamedSharding(mesh, P("x", "y", None, None, None))
    sh_2d = NamedSharding(mesh, P("x", "y"))

    # 1) load_td_model reads V_bar = V_qmunu[q=0] once (ZERO zeta_q.h5 read, ZERO hoisted M),
    #    accepts use_bgw_vcoul=true & deprecated zeta_file, and deletes unused V_q0/g0_X by default.
    read_gamma_calls = []
    import bse.bse_gmres as bgm
    import bse.bse_loading as bl
    import bse.bse_window as bw
    import file_io.restart_bundle as rb
    import gw.gw_config as gwc
    import wfn_loader

    class _FakeWfn:
        def __init__(self, *_a, **_k):
            self.blat = 1.0
            self.bvec = np.eye(3) * 2.0 * np.pi
            self.cell_volume = 100.0
            self.fft_grid = (4, 4, 4)
        def kvecs(self, **_k):
            return np.zeros((1, 3))
        def close(self):
            pass

    monkeypatch.setattr(rb, "_find_restart_file", lambda _p: str(tmp_path / "restart.h5"))
    monkeypatch.setattr(rb, "read_metadata", lambda _p: {"energies": np.zeros((1, 4)), "centroid_hashes": {}})
    monkeypatch.setattr(rb, "read_coulomb_policy_from_h5", lambda _p: {
        "sys_dim": 3, "bare_coulomb_cutoff_ry": None, "use_bgw_vcoul": "true",
    })
    monkeypatch.setattr(rb, "read_interaction_gamma", lambda *_a, **_k: (
        read_gamma_calls.append(1) or jax.device_put(jnp.zeros((2, 2), jnp.complex128), sh_2d)
    ))
    monkeypatch.setattr(rb, "open_zeta", lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("load_td_model must never open zeta_q.h5")
    ))
    monkeypatch.setattr(bw, "resolve_n_occ", lambda *_a, **_k: 2)
    monkeypatch.setattr(bgm, "ensure_W_R", lambda *_a, **_k: None)
    monkeypatch.setattr(gwc.LorraxConfig, "from_input_file", lambda _p: SimpleNamespace(
        paths=SimpleNamespace(wfn_file="WFN.h5", centroids_file="c.txt")))
    monkeypatch.setattr(wfn_loader, "WfnLoader", _FakeWfn)

    def _make_bse_data():
        return {
            "nkx": 1, "nky": 1, "nkz": 1,
            "n_val": 1, "n_cond": 1, "n_rmu": 2, "n_rmu_pad": 2,
            "psi_v_X": jax.device_put(jnp.zeros((1, 1, 1, 2), jnp.complex128), sh_x),
            "psi_c_X": jax.device_put(jnp.zeros((1, 1, 1, 2), jnp.complex128), sh_x),
            "W_R": jax.device_put(jnp.zeros((2, 2, 1, 1, 1), jnp.float64), sh_w),
            "V_q0": jax.device_put(jnp.ones((2, 2), jnp.complex128), sh_2d),
            "g0_X": jax.device_put(jnp.ones((2,), jnp.complex128), NamedSharding(mesh, P("x"))),
            "g0_Y": jax.device_put(jnp.ones((2,), jnp.complex128), NamedSharding(mesh, P("y"))),
        }

    created = []
    def _fake_load(*_a, **_k):
        d = _make_bse_data()
        created.append((d["V_q0"], d["g0_X"], d["g0_Y"]))
        return d

    monkeypatch.setattr(bl, "load_bse_data_from_restart_sharded", _fake_load)

    # No zeta_q.h5 on disk at all!
    assert not (tmp_path / "zeta_q.h5").exists()
    m_default = tm.load_td_model(str(tmp_path / "cohsex.in"), mesh, bands=(1, 3))
    assert len(read_gamma_calls) == 1
    assert "V_bar" in m_default
    assert "M" not in m_default and "zeta_G" not in m_default and "v_G" not in m_default
    assert "V_q0_stored" not in m_default
    assert "V_q0_bse" not in m_default
    assert "g0_X" not in m_default
    assert m_default["receipts"]["coulomb"]["sys_dim"] == 3
    assert m_default["receipts"]["coulomb"]["use_bgw_vcoul"] is True
    assert all(arr.is_deleted() for arr in created[-1])

    # Passing a nonexistent deprecated zeta_file is accepted & ignored cleanly.
    read_gamma_calls.clear()
    m_diag = tm.load_td_model(
        str(tmp_path / "cohsex.in"), mesh, bands=(1, 3),
        zeta_file=str(tmp_path / "nonexistent_zeta_q.h5"),
        keep_exchange_crosscheck=True,
    )
    assert len(read_gamma_calls) == 1
    assert "V_q0_stored" in m_diag and "V_q0_bse" in m_diag and "g0_X" in m_diag
    assert m_diag["V_q0_stored"] is m_diag["V_bar"]
    assert "deprecated_zeta_file_ignored" in m_diag["receipts"]["hartree"]

    # 2) sample_window_psi uses device_put_process_local onto NamedSharding(mesh_xy, P()).
    src_sample = inspect.getsource(tm.sample_window_psi)
    assert "device_put_process_local" in src_sample
    assert "NamedSharding(mesh_xy, P())" in src_sample


def test_tdagw_vbar_factorized_hartree_matches_dense_reference_p4(monkeypatch):
    """Factorized V_bar Hartree (zero hoisted M, zero zeta_q.h5) matches dense NumPy to < 1e-12
    on both n_s=1 (w_s=2) and n_s=2 (w_s=1) on a 4-device (2, 2) mesh, both untiled and tiled."""
    devs = jax.local_devices()
    if len(devs) < 4:
        pytest.skip(f"needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4), got {len(devs)}")
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))

    from ffi import fft as F
    from runtime.padding import padded_mu_extent
    from tdagw import model as tm
    from tdagw.self_energy import _ISDF_OPERANDS, isdf_model
    from tdagw import td_config

    assert _ISDF_OPERANDS == ("psi_X", "psi_Y", "W_R", "V_bar")
    assert not hasattr(tm, "hartree_operator_from_zeta")

    kgrid = (3, 2, 1)
    nk = int(np.prod(kgrid))
    nb, nmu, ng, batch = 3, 7, 13, 3   # nb=3 -> nb_pad=4, nmu=7 -> nmu_pad=8 (tests padding!)
    nmu_pad = padded_mu_extent(nmu, mesh)
    rng = np.random.default_rng(20261216)

    def _rc(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    # Inversion-closed q=0 G sphere with v(G=0) = 0 -> exact real Hermitian V_bar.
    half = (ng - 1) // 2
    zeta = _rc(nmu, ng)
    zeta[:, 0] = zeta[:, 0].real
    zeta[:, 1 + half:] = np.conj(zeta[:, 1:1 + half])
    v_g = rng.random(ng) + 0.1
    v_g[1 + half:] = v_g[1:1 + half]
    v_g[0] = 0.0
    v_bar = np.einsum("uG,G,vG->uv", np.conj(zeta), v_g, zeta)

    A = _rc(nmu, nmu, *kgrid)
    W_q = 0.5 * (A + np.conj(np.swapaxes(A, 0, 1)))
    W_p = np.zeros((nmu_pad, nmu_pad) + kgrid, dtype=np.complex128)
    W_p[:nmu, :nmu] = W_q
    W_R_h = np.fft.ifftn(W_p, axes=(2, 3, 4), norm="ortho")
    V_bar_p = np.zeros((nmu_pad, nmu_pad), dtype=np.complex128)
    V_bar_p[:nmu, :nmu] = v_bar

    ijk = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1)
    dq = (ijk[:, None, :] - ijk[None, :, :]) % np.asarray(kgrid)
    qflat = np.ravel_multi_index((dq[..., 0], dq[..., 1], dq[..., 2]), kgrid)
    Wkk = W_q.reshape(nmu, nmu, -1)[:, :, qflat]
    kf = ijk / np.asarray(kgrid, dtype=np.float64)

    put = lambda a, spec: jax.device_put(np.asarray(a), NamedSharding(mesh, spec))
    W_R_dev = put(W_R_h, P("x", "y", None, None, None))
    V_bar_dev = put(V_bar_p, tm.V_BAR_SPEC)

    for ns in (1, 2):
        w_s = 2.0 if ns == 1 else 1.0
        psi = _rc(nk, nb, ns, nmu)
        psi_p = np.zeros((nk, nb, ns, nmu_pad), dtype=np.complex128)
        psi_p[..., :nmu] = psi
        x = _rc(batch, nk, nb, nb)

        # Independent dense NumPy references (Hartree and full Hartree - SEX).
        M_ref = np.einsum("knsu,kmsu->knmu", np.conj(psi), psi)
        K_h = (w_s / nk) * np.einsum("knmu,uv,KNMv->knmKNM", M_ref, v_bar, np.conj(M_ref))
        A_w = np.einsum("kntu,KNtu->knKNu", np.conj(psi), psi)
        B_w = np.einsum("kmsv,KMsv->kmKMv", psi, np.conj(psi))
        K_w = np.einsum("knKNu,uvkK,kmKMv->knmKNM", A_w, Wkk, B_w) / nk
        ref_h = np.einsum("knmKNM,bKNM->bknm", K_h, x)
        ref_both = np.einsum("knmKNM,bKNM->bknm", K_h - K_w, x)

        model = tm.assemble_td_model(
            put(psi_p, P(None, None, None, "x")), W_R_dev, V_bar_dev,
            mesh_xy=mesh, kgrid=kgrid, k_frac=kf, band_lo=0, n_bands=nb, n_rmu=nmu,
        )
        assert "M" not in model and "zeta_G" not in model and "v_G" not in model
        assert "V_bar" in model

        x_dev = put(tm.pad_td_state(x, model), tm.TD_STATE_SPEC)
        # Test both unblocked (default tile cap) and multi-block non-divisible scan tiling (bm=3 on loc=4).
        per_elem = 16 * batch * nk * ns * (int(model["nb_pad"]) // 2)
        for tile_cap in (128 << 20, per_elem * 3):
            monkeypatch.setattr(tm, "_HARTREE_TILE_BYTES", tile_cap)
            tm._td_program.cache_clear()
            with F.xla_reference():
                y_h = tm.strip_td_state(np.asarray(tm.build_td_agw_apply(mesh, model, sex=False, hartree=True)(x_dev)), model)
                y_both = tm.strip_td_state(np.asarray(tm.build_td_agw_apply(mesh, model, sex=True, hartree=True)(x_dev)), model)
            rel_h = float(np.max(np.abs(y_h - ref_h)) / np.max(np.abs(ref_h)))
            rel_both = float(np.max(np.abs(y_both - ref_both)) / np.max(np.abs(ref_both)))
            assert rel_h < 1e-12, f"ns={ns} tile_cap={tile_cap}: hartree rel err {rel_h:.3e}"
            assert rel_both < 1e-12, f"ns={ns} tile_cap={tile_cap}: both rel err {rel_both:.3e}"

        # Also verify Hermitian drho -> Hermitian Hartree dSigma.
        xh = 0.5 * (x + np.conj(np.swapaxes(x, -1, -2)))
        xh_dev = put(tm.pad_td_state(xh, model), tm.TD_STATE_SPEC)
        with F.xla_reference():
            yh = tm.strip_td_state(np.asarray(tm.build_td_agw_apply(mesh, model, sex=False, hartree=True)(xh_dev)), model)
        herm_err = float(np.max(np.abs(yh - np.conj(np.swapaxes(yh, -1, -2)))) / np.max(np.abs(yh)))
        assert herm_err < 1e-12, f"ns={ns}: non-Hermitian Hartree output {herm_err:.3e}"

        # Verify self_energy.isdf_model wires the 4-operand bundle cleanly.
        from tdagw import propagate as tp
        nk_pad = 8  # divisible by 4
        rho_eq_h = np.zeros((nk_pad, nb, nb), dtype=np.complex128)
        rho_eq_h[:nk, 0, 0] = 1.0
        rho_eq_dev = tp._place(rho_eq_h, mesh, 0)
        se = isdf_model(model, mesh, k_frac=kf, rho_eq=rho_eq_dev, sex=False, hartree=True)
        assert len(se.params[0]) == 4
        rho_h = np.zeros((batch, nk_pad, nb, nb), dtype=np.complex128)
        rho_h[:, :nk] = rho_eq_h[None, :nk] + x
        rho_dev = tp.place_state(rho_h, mesh)
        with F.xla_reference():
            dsig_ha = np.asarray(jax.jit(lambda p, r: se.apply(p, r, 0.0))(se.params, rho_dev))[:, :nk]
        rel_se = float(np.max(np.abs(2.0 * dsig_ha - ref_h)) / np.max(np.abs(ref_h)))
        assert rel_se < 1e-12, f"ns={ns}: isdf_model Hartree rel err {rel_se:.3e}"

    # Verify td_config accepts lorrax.isdf_zeta and flags it as deprecated/ignored in inactive_keys.
    deck = td_config.parse_td_deck({
        "control": {
            "calc_type": "COHSEX",
            "timesteps": {"t0": 0.0, "dt_measure": 1.0, "tf": 10.0},
            "files": {"indir": "/tmp/in", "outdir": "/tmp/out", "load_header_from": "/tmp/hdr"},
        },
        "system": {"ibndmin": 1, "ibndmax": 4, "ivbm": 2, "geometry": "bulk"},
        "measurements": {"types": ["Efield"]},
        "lorrax": {"model": "isdf", "isdf_input": "/tmp/gw.in", "isdf_zeta": "/tmp/old_zeta.h5"},
    })
    inact = td_config.inactive_keys(deck)
    assert "lorrax.isdf_zeta" in inact and "deprecated" in inact["lorrax.isdf_zeta"]


def test_tdagw_config_validates_timesteps_and_tdgw_jax_cli_main(tmp_path, monkeypatch):
    from tdagw import td_config, tdgw_jax

    def _deck_with(t0, tf, dt_measure):
        p = tmp_path / f"td_{t0}_{tf}_{dt_measure}.toml"
        p.write_text(
            "\n".join([
                "[control]",
                "calc_type = 'IP'",
                "[control.files]",
                f"load_header_from = '{tmp_path}/hdr.h5'",
                f"outdir = '{tmp_path}/out'",
                "[control.timesteps]",
                f"t0 = {t0}",
                f"tf = {tf}",
                f"dt_measure = {dt_measure}",
                "[system]",
                "ibndmin = 1",
                "ibndmax = 4",
                "geometry = 'bulk'",
                "[measurements]",
                "types = ['Efield']",
                "[lorrax]",
                "method = 'dp54'",
                "model = 'none'",
            ]) + "\n",
            encoding="utf-8",
        )
        return str(p)

    for bad in ((10.0, 10.0, 1.0), (10.0, 5.0, 1.0), (0.0, 10.0, 0.0), (0.0, 10.0, -0.5)):
        with pytest.raises(ValueError, match="GATE td_timesteps"):
            td_config.read_td_deck(_deck_with(*bad))

    ok_deck = td_config.read_td_deck(_deck_with(0.0, 10.0, 1.0))
    assert ok_deck.values["control.timesteps.tf"] > ok_deck.values["control.timesteps.t0"]
    assert ok_deck.values["control.timesteps.dt_measure"] > 0.0

    # tdgw_jax.cli_main
    import runtime
    called = []
    monkeypatch.setattr(runtime, "run_main_and_finalize", lambda fn, argv=None: called.append((fn, argv)) or 0)
    assert callable(getattr(tdgw_jax, "cli_main", None))
    with pytest.raises(SystemExit) as exc_h:
        tdgw_jax.cli_main(["--help"])
    assert exc_h.value.code == 0
    with pytest.raises(SystemExit) as exc_b:
        tdgw_jax.cli_main(["--no-such-option"])
    assert exc_b.value.code == 2
    assert tdgw_jax.cli_main(["-i", "deck.toml"]) == 0
    assert called[-1] == (tdgw_jax.main, ["-i", "deck.toml"])


# ===========================================================================
# 3. src/solvers/ tests
# ===========================================================================

def test_solvers_dp54_nan_terminates_without_hang_and_min_step_floored():
    from solvers import time_integrators as ti

    # 1) _min_step(0.0) floored above subnormal zero.
    ms0 = float(ti._min_step(jnp.asarray(0.0, jnp.float64)))
    assert ms0 >= 1e-15

    # 2) rhs returning NaN immediately terminates without hanging and sets state.failed=True.
    y0 = jnp.array([1.0 + 0.0j, 0.5 - 0.2j], dtype=jnp.complex128)
    rhs_nan = lambda t, y: jnp.where(t > 0.05, jnp.full_like(y, jnp.nan), -0.1 * y)
    st0 = ti.dp54_initial_state(rhs_nan, 0.0, y0, first_step=0.1)
    st_fin, _samples = jax.jit(
        lambda s: ti.dp54_advance(
            rhs_nan, s, t_bound=1.0, max_step=0.2, atol=1e-6, rtol=1e-6,
            count=2, sample_times=jnp.array([0.0, 0.5, 1.0], jnp.float64),
            sample_fn=lambda _t, y: y, run_to_bound=True,
        )
    )(st0)
    assert bool(st_fin.failed) is True
    assert np.all(np.isfinite(np.asarray(st_fin.y)))

    # 3) rhs returning NaN from t=0 also terminates cleanly with failed=True.
    rhs_nan0 = lambda _t, y: jnp.full_like(y, jnp.nan)
    st0_bad = ti.dp54_initial_state(lambda _t, y: jnp.zeros_like(y), 0.0, y0, first_step=0.1)
    st_bad = jax.jit(
        lambda s: ti._dp54_accepted_step(rhs_nan0, s, 1.0, 0.2, 1e-6, 1e-6, 2)
    )(st0_bad)
    assert bool(st_bad.failed) is True
    np.testing.assert_allclose(np.asarray(st_bad.y), np.asarray(y0))


def test_solvers_sternheimer_jvp_matches_finite_difference_and_cg_small_norm():
    from solvers.sternheimer_solve import SternheimerOp, _apply_A_inline, sternheimer_solve

    rng = np.random.default_rng(42)
    grid = (4, 4, 4)
    coords = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1], [2, 1, 0],
    ], dtype=np.int32)
    nG = coords.shape[0]
    nv, nspinor = 2, 1

    # Orthonormal U_val rows (nv, 1, nG).
    q_raw = rng.standard_normal((nG, nv)) + 1j * rng.standard_normal((nG, nv))
    q_orth, _ = np.linalg.qr(q_raw)
    U_val = jnp.asarray(q_orth.T[:, None, :], dtype=jnp.complex128)

    T_diag = jnp.asarray(np.linspace(2.5, 6.0, nG), dtype=jnp.float64)
    V_scf = jnp.asarray(0.15 * rng.standard_normal(grid), dtype=jnp.float64)
    Gx, Gy, Gz = (jnp.asarray(coords[:, i], dtype=jnp.int32) for i in range(3))
    vnl_Z = jnp.zeros((1, nG), dtype=jnp.complex128)
    vnl_E = jnp.zeros((1, 1, 1, 1), dtype=jnp.complex128)
    mask = jnp.ones((nG,), dtype=jnp.bool_)
    eps_v = jnp.asarray([-0.8, -0.3], dtype=jnp.float64)
    alpha_pv = jnp.asarray(4.0, dtype=jnp.float64)
    precond_diag = (1.0 / (T_diag[None, None, :] - eps_v[:, None, None])).astype(jnp.float64)

    op = SternheimerOp(
        T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
        U_val, eps_v, alpha_pv, precond_diag, fft_grid=grid,
    )
    b = jnp.asarray(
        rng.standard_normal((nv, nspinor, nG)) + 1j * rng.standard_normal((nv, nspinor, nG)),
        dtype=jnp.complex128,
    )

    # Verify primal residual A x = -b.
    x = sternheimer_solve(op, b, tol=1e-12, max_iter=200)
    res = _apply_A_inline(op, x) + b
    assert float(jnp.linalg.norm(res) / jnp.linalg.norm(b)) < 1e-11

    # 1) Custom JVP verified against central finite differences for:
    #    (a) pure b_dot, (b) pure op_dot (V_scf, T_diag, eps_v, alpha_pv), (c) combined!
    dV = jnp.asarray(0.2 * rng.standard_normal(grid), dtype=jnp.float64)
    dT = jnp.asarray(0.3 * rng.standard_normal(nG), dtype=jnp.float64)
    deps = jnp.asarray([0.1, -0.15], dtype=jnp.float64)
    dalpha = jnp.asarray(0.25, dtype=jnp.float64)
    db = jnp.asarray(
        rng.standard_normal((nv, nspinor, nG)) + 1j * rng.standard_normal((nv, nspinor, nG)),
        dtype=jnp.complex128,
    )

    def _solve_param(s_op, s_b):
        op_s = SternheimerOp(
            T_diag + s_op * dT, V_scf + s_op * dV, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
            U_val, eps_v + s_op * deps, alpha_pv + s_op * dalpha, precond_diag, fft_grid=grid,
        )
        return sternheimer_solve(op_s, b + s_b * db, tol=1e-12, max_iter=200)

    eps_fd = 1e-6
    for direction in ((0.0, 1.0), (1.0, 0.0), (1.0, 1.0)):
        _, jvp_val = jax.jvp(_solve_param, (0.0, 0.0), direction)
        fd_val = (
            _solve_param(eps_fd * direction[0], eps_fd * direction[1])
            - _solve_param(-eps_fd * direction[0], -eps_fd * direction[1])
        ) / (2.0 * eps_fd)
        rel_err = float(jnp.linalg.norm(jvp_val - fd_val) / jnp.linalg.norm(fd_val))
        assert rel_err < 1e-6, f"JVP vs FD mismatch for direction {direction}: rel_err={rel_err:.3e}"

    # 2) Squared-norm guard: tiny source ||b|| ~ 1e-10 (rho, pAp ~ 1e-20 << eps_f64) still converges!
    b_tiny = b * (1e-10 / float(jnp.linalg.norm(b)))
    x_tiny = sternheimer_solve(op, b_tiny, tol=1e-10, max_iter=200)
    res_tiny = _apply_A_inline(op, x_tiny) + b_tiny
    assert float(jnp.linalg.norm(res_tiny) / jnp.linalg.norm(b_tiny)) < 1e-9

    # 3) Non-finite row is frozen cleanly without corrupting the healthy row.
    b_mixed = b.at[1].set(jnp.nan)
    x_mixed = sternheimer_solve(op, b_mixed, tol=1e-10, max_iter=200)
    assert np.all(np.isfinite(np.asarray(x_mixed[0])))
    res0 = _apply_A_inline(op, x_mixed)[0] + b[0]
    assert float(jnp.linalg.norm(res0) / jnp.linalg.norm(b[0])) < 1e-9


def test_solvers_bse_sp_davidson_empty_projected_and_metric_orthonormal_zero_guard():
    from solvers import bse_sp_davidson as sp

    # 1) Empty (0, 0) projected matrices return empty arrays cleanly (no IndexError).
    om_r, C_r = sp.solve_projected_definite(np.empty((0, 0)), np.empty((0, 0)), 4)
    assert om_r.shape == (0,) and C_r.shape == (0, 0)

    om_c, C_c = sp.solve_pencil_definite(np.empty((0, 0), complex), np.empty((0, 0), complex), 4)
    assert om_c.shape == (0,) and C_c.shape == (0, 0)

    # 2) All-unstable 2x2 paired & unpaired subspaces (Nc.shape[1] == 0) never crash with IndexError!
    #    Mr = diag(1, -1), S = [[0, 1], [-1, 0]] -> eigenvalues of Mr c = omega (i S) c are +/- i (all complex unstable).
    Mr_unst = np.diag([1.0, -1.0])
    S_unst = np.array([[0.0, 1.0], [-1.0, 0.0]])
    res_paired = sp._solve_projected(Mr_unst, S_unst, n_roots=2, scale=1.0, definite=False)
    assert res_paired["n_unstable"] == 1
    assert res_paired["keep"].shape[1] == 2  # full 2D subspace is special -> Nc has 0 columns!
    assert np.all(np.isfinite(res_paired["omega"]))
    assert np.isclose(res_paired["omega"][0].imag, 1.0, atol=1e-12)

    # Unpaired pencil with all complex unstable roots: G = diag(1, -1), St = [[0, 1j], [-1j, 0]].
    G_unst = np.diag([1.0, -1.0]).astype(complex)
    St_unst = np.array([[0.0, 1j], [-1j, 0.0]], dtype=complex)
    res_unpaired = sp._solve_pencil(G_unst, St_unst, n_roots=2, scale=1.0, definite=False)
    assert res_unpaired["n_unstable"] == 1
    assert res_unpaired["keep"].shape[1] == 2  # Nc has 0 columns!
    assert np.all(np.isfinite(res_unpaired["omega"]))
    assert np.isclose(res_unpaired["omega"][0].imag, 1.0, atol=1e-12)

    # 3) _metric_orthonormal zero-guards zero diagonal metric norm (no inf/NaN).
    V = np.eye(2, dtype=complex)
    St_zero = np.zeros((2, 2), dtype=complex)
    V_out = sp._metric_orthonormal(V, St_zero)
    assert np.all(np.isfinite(V_out))


def test_solvers_dos_and_pseudobands_e_fermi_relative_and_infinite_loop_gates():
    from solvers import dos, pseudobands_v2 as pb2

    # 1) geometric_windows with negative E_fermi and E_cross < 0 terminates and matches exact formula.
    E_fermi = -5.0
    E_cross = -4.0
    E_max = 5.0
    F = 0.25
    b_neg = dos.geometric_windows(E_cross, E_max, F=F, E_fermi=E_fermi)
    b_zero = dos.geometric_windows(E_cross - E_fermi, E_max - E_fermi, F=F, E_fermi=0.0)
    np.testing.assert_allclose(b_neg - E_fermi, b_zero, rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(b_neg) > 0.0)
    assert b_neg[0] == E_cross and b_neg[-1] == E_max

    # 2) Gates refuse E_cross <= E_fermi and F <= 0 instead of infinite loop!
    with pytest.raises(ValueError, match="E_cross > E_fermi"):
        dos.geometric_windows(-1.0, 5.0, F=0.1)  # default E_fermi=0.0
    with pytest.raises(ValueError, match="E_cross > E_fermi"):
        dos.geometric_windows(-5.0, 5.0, F=0.1, E_fermi=-5.0)
    with pytest.raises(ValueError, match="F > 0"):
        dos.geometric_windows(1.0, 5.0, F=0.0)
    with pytest.raises(ValueError, match="F > 0"):
        dos.geometric_windows(1.0, 5.0, F=-0.2)

    # 3) dos_weighted_windows and _place_windows_v2 are invariant under shifting by E_fermi < 0!
    E_rel = np.linspace(0.5, 10.0, 500)
    rho = np.sqrt(E_rel)
    w_zero = dos.dos_weighted_windows(E_rel, rho, 1.0, 10.0, E_fermi=0.0, n_windows_target=8)
    w_shift = dos.dos_weighted_windows(E_rel + E_fermi, rho, 1.0 + E_fermi, 10.0 + E_fermi,
                                       E_fermi=E_fermi, n_windows_target=8)
    np.testing.assert_allclose(w_shift - E_fermi, w_zero, rtol=1e-10, atol=1e-10)

    p_zero = pb2._place_windows_v2(E_rel, rho, 1.0, 10.0, n_windows_target=8, n_min=2, dim=100, k=2, E_fermi=0.0)
    p_shift = pb2._place_windows_v2(E_rel + E_fermi, rho, 1.0 + E_fermi, 10.0 + E_fermi,
                                    n_windows_target=8, n_min=2, dim=100, k=2, E_fermi=E_fermi)
    np.testing.assert_allclose(p_shift - E_fermi, p_zero, rtol=1e-10, atol=1e-10)
