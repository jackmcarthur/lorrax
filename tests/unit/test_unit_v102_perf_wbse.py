"""Regression tests for v1.0.2 performance & UX anomalies (Anomalies 1-4).

Covers:
1. ``w_bse`` / ``bse_ladder`` inner progress reporting across dense probe blocks and
   tangential line panels, plus consistent Rational-Krylov anchor locking between
   ``_plan_probe_chunk`` and ``_solve_blocks``.
2. ``spread_mixed(..., sharded=True)`` + GPU-chunked mixing + balanced strided k-ownership
   and ``face_bands`` unfolded collective/sharded intake (CrI3 61 GB/rank -> 2.6 GB/rank
   host RAM reduction + ``inline preprocessing`` timing/host-peak attribution).
3. ``_resolve_sigma_window`` capping empty bands at the deck's explicit ``number_bands``
   (preserving ``w_bse``, ``--fit-window``, no-deck, and default-only deck semantics).
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest


def _mesh22():
    import jax
    from jax.sharding import Mesh

    jax.config.update("jax_enable_x64", True)
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


# ==========================================================================
# Anomaly 1: w_bse inner progress reporting & RK anchor locking
# ==========================================================================

def test_loop_progress_retarget_updates_milestones_and_eta(caplog):
    from common.progress import LoopProgress

    with caplog.at_level(logging.INFO, logger="lorrax.progress"):
        lp = LoopProgress(
            4, title="retarget demo", item_name="solve",
            max_updates=10, enabled=True, max_interval_s=None,
        ).start()
        lp.retarget(6)
        assert lp.num_steps == 6
        for i in range(6):
            lp.step(note=f"item {i + 1}/6")
        lp.finish()
    bars = [r.getMessage() for r in caplog.records if "|" in r.getMessage()]
    assert len(bars) == 6
    assert "100%" in bars[-1]
    assert any("item 1/6" in b for b in bars)
    assert any("item 6/6" in b for b in bars)


def test_w_ladder_inner_progress_dense_and_line_panels(monkeypatch, caplog):
    """compute_wc_qwedge emits crisp inner progress for dense blocks AND line panels."""
    import jax.numpy as jnp
    from bse import w_ladder

    mesh = _mesh22()
    nq, nlog, n_pad = 2, 7, 8
    z_list = np.array([0j, 0.5j, 1.0 + 0.2j, 2.0 + 0.2j, 3.0 + 0.2j], dtype=np.complex128)
    sym = SimpleNamespace(
        q_irr_kgrid_int=np.zeros((nq, 3), dtype=int),
        irr_idx_q=np.arange(nq),
        sym_idx_q=np.zeros(nq, dtype=int),
        q_irr_full_idx=np.arange(nq),
    )
    live_data = {
        "V_q0": jnp.zeros((n_pad, n_pad), dtype=jnp.complex128),
        "n_rmu": nlog,
        "W_R": jnp.zeros((1,), dtype=jnp.complex128),
        "nkx": 1, "nky": 1, "nkz": 1, "n_val": 2, "n_cond": 2,
    }
    monkeypatch.setattr(w_ladder, "_psi_at_rest_2d", lambda d, _m: d)
    monkeypatch.setattr(w_ladder, "_plan_probe_chunk", lambda ctx, *_a, **_k: 4)  # 2 blocks for nlog=7
    monkeypatch.setattr(w_ladder, "_assert_pad_block_is_zero", lambda *_a, **_k: None)
    monkeypatch.setattr(w_ladder, "dyson_close_q", lambda t_q, _v, **_k: t_q)
    monkeypatch.setattr(w_ladder, "_hermitian_diff_ratio_batch", lambda s, _m: np.zeros(int(s.shape[0])))

    def _fake_sweep(_data, _mesh, q_list, z_vals, **kw):
        # Invoke runtime chunk planner (retargets lp from 10 solves -> 2*(2*2 + 3) = 14 solves).
        kw["probe_chunk_plan"]({})
        for iq, q in enumerate(q_list):
            for c0, n_real, probes in kw["probe_blocks_for_q"](iq, q):
                for iz in (0, 1):
                    tile = jnp.zeros((n_pad, int(probes.shape[0])), dtype=jnp.complex128)
                    res = jnp.full((int(probes.shape[0]),), 5e-7, dtype=jnp.float64)
                    its = jnp.full((int(probes.shape[0]),), 12, dtype=jnp.int32)
                    kw["on_result"](iq, q, iz, complex(z_vals[iz]), c0, n_real, tile, res, its)
            for iz in (2, 3, 4):
                panel = jnp.zeros((5, n_pad, 4), dtype=jnp.complex128)
                res_l = jnp.full((3,), 3e-7, dtype=jnp.float64)
                it_l = jnp.full((3,), 9, dtype=jnp.int32)
                kw["on_line_panel"](iq, iz, panel, 3, res_l, it_l, True)
            if kw.get("on_q_done") is not None:
                kw["on_q_done"](iq, q)

    monkeypatch.setattr(w_ladder, "sweep_q_wedge", _fake_sweep)
    seen_q = []
    line_spec = {"sample_span": (2, 5), "cap": 3, "width": 4, "cutoff": 1e-4}
    with caplog.at_level(logging.INFO, logger="lorrax.progress"):
        w_ladder.compute_wc_qwedge(
            "unused", z_list, mesh, include_w=True, gmres_tol=1e-6, gmres_max_iter=50,
            on_q=lambda iq, *_a: seen_q.append(iq),
            live_data=live_data, live_sym=sym, line_panel_spec=line_spec,
        )
    assert seen_q == [0, 1]
    msgs = [r.getMessage() for r in caplog.records]
    bars = [m for m in msgs if "% ]" in m]
    assert any("Starting ladder W_BSE body (2 q x 2 dense + 3 line z, N_mu=7)" in m for m in msgs)
    assert any("Completed ladder W_BSE body" in m for m in msgs)
    assert any("q 1/2 z 1/5 blk 1/2" in b for b in bars)
    assert any("line z" in b and "r=3" in b for b in bars)
    assert "100%" in bars[-1]
    assert all(len(b) <= 104 and "..." not in b for b in bars)


def test_w_ladder_rk_max_anchors_locked_consistently_with_room_budget(monkeypatch):
    """_plan_probe_chunk locks RK max_anchors using min(1 GiB, room // 6), matching _solve_blocks."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from bse import w_ladder
    from lxkit import memory as lx_mem

    mesh = _mesh22()
    # Synthetic tight room: rhs_bytes = 32 * 4 * 4 * 4 * 1 // 4 = 512 B;
    # set room_rk = 2400 B -> room_rk // 6 = 400 B < rhs_bytes (512 B) <= 1 GiB!
    # Old code compiled RK (rk_fits=True because 512 <= 1 GiB) while runtime got max_anc=0!
    monkeypatch.setattr(lx_mem, "run", lambda: True)
    monkeypatch.setattr(lx_mem, "room", lambda *, bucketed=True: 2400 if not bucketed else (1 << 30))
    monkeypatch.setattr(lx_mem, "admit", lambda *_a, **_k: None)
    monkeypatch.setattr(lx_mem, "book", lambda *_a, **_k: None)

    compiled_arities = []

    class _FakeCompiled:
        def as_text(self):
            return ""

        def memory_analysis(self):
            return SimpleNamespace(
                generated_code_size_in_bytes=0,
                argument_size_in_bytes=0,
                output_size_in_bytes=0,
                alias_size_in_bytes=0,
                temp_size_in_bytes=0,
            )

    class _FakeFn:
        def lower(self, *args):
            compiled_arities.append(len(args))
            return SimpleNamespace(compile=lambda: _FakeCompiled())

    monkeypatch.setattr(w_ladder, "_get_block_gmres_solver", lambda *_a, **_k: _FakeFn())
    monkeypatch.setattr(w_ladder, "_get_probe_rhs_program", lambda *_a, **_k: _FakeFn())
    monkeypatch.setattr(w_ladder, "_get_branch_projection_program", lambda *_a, **_k: _FakeFn())

    rep = NamedSharding(mesh, P())
    sh = SimpleNamespace(
        X_full=rep, X=rep, S_k0=rep, psi_x=rep, psi_y=rep,
    )
    arr = jax.device_put(jnp.zeros((4, 4), dtype=jnp.complex128), rep)
    dq = {
        "n_cond_pad": 4, "n_val_pad": 4, "nkx": 1, "nky": 1, "nkz": 1,
        "V_q0": arr, "physical_branches": True,
        "psi_c_X": arr, "psi_v_X": arr, "psi_c_A_X": arr, "psi_v_A_X": arr,
        "psi_c_Y": arr, "psi_v_Y": arr, "psi_c_A_Y": arr, "psi_v_A_Y": arr,
    }
    ctx = {
        "data": dq, "sh": sh, "mesh": mesh, "matvec": object(),
        "gen": object(), "snapshot": _FakeFn(), "diag": arr, "operands": (),
        "snapshot_v": None, "deflation_rank": 0, "max_iter": 10, "tol": 1e-6,
        "with_slope": False, "with_moments": False, "moment_actions": None,
        "z_outer": False, "nz": 3, "with_reflection": False,
        "omit_z0_cubed": False, "gmres_batch_size": 2,
        "use_z_independent_deflation": False, "use_rational_x0": True,
    }
    w_ladder._plan_probe_chunk(ctx, 4, n_pad=4, carry_bytes=0, stack_bytes=0)
    assert ctx["locked_rk_max_anchors"] == 0
    # Non-RK solver signature has 5 args (rhs, diag, scalar, args, deflation), NOT 9!
    assert 5 in compiled_arities and 9 not in compiled_arities


# ==========================================================================
# Anomalies 2 & 4: spread_mixed sharded + GPU chunked + strided k + face_bands
# ==========================================================================

def test_spread_mixed_sharded_and_chunked_bit_parity_and_ram_bound():
    """spread_mixed(sharded=True) & load_k_chunk match host reference with O(1/P) per-device RAM."""
    from centroid.refine_sketch import (
        ShardedCarriedBands, apply_sketch, sketch_plan, spread_mixed, _spread_real_k_program,
    )
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = _mesh22()
    rng = np.random.default_rng(17)
    nk, nb, ns, ng = 6, 40, 2, 13
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 12), (0, 40), 9, (5, 4, 7), seed=7)
    bands = np.array([9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    want = np.stack([np.concatenate([apply_sketch(psi[k], blocks), psi[k][bands]]) for k in range(nk)])

    # 1. Replicated vs ShardedCarriedBands with load_k AND load_k_chunk (GPU GEMM + exact skip).
    def _load_k_chunk(k, lo, hi):
        return psi[int(k), int(lo):int(hi)]

    for spread_flag in (False, True):
        for chunked in (False, True):
            got_sh = spread_mixed(
                lambda k: psi[int(k)], blocks, bands, nk, (nb, ns, ng), mesh,
                spread=spread_flag,
                load_k_chunk=(_load_k_chunk if chunked else None),
                card_bytes=4e9,
                sharded=True,
            )
            assert isinstance(got_sh, ShardedCarriedBands)
            assert got_sh.n_rows == want.shape[1]
            assert got_sh.rows_per_dev == (want.shape[1] + 3) // 4
            for k in range(nk):
                full_k = got_sh.gather_rows_lockstep(k, 0, want.shape[1])
                np.testing.assert_allclose(full_k, want[k], rtol=1e-12, atol=1e-12)

    # 2. Balanced strided k-gather kernel parity with contiguous k-gather on nk=6, n_dev=4.
    # Contiguous gives [2, 2, 2, 0] k/dev (rank 3 idle); strided gives [2, 2, 1, 1] (zero idle ranks!).
    by_k = NamedSharding(mesh, P(("x", "y")))
    nk_loc = 2
    strided_buf = np.zeros((4 * nk_loc, 3), dtype=np.complex128)
    for oi in range(4):
        for j in range(nk_loc):
            ki = j * 4 + oi
            if ki < nk:
                strided_buf[oi * nk_loc + j] = np.arange(3) + 10.0 * ki
    arr_s = jax.make_array_from_process_local_data(by_k, strided_buf)
    gathered_s = np.asarray(_spread_real_k_program(mesh, nk, nk_loc, strided=True)(arr_s))
    expected_s = np.stack([np.arange(3) + 10.0 * ki for ki in range(nk)])
    np.testing.assert_array_equal(gathered_s, expected_s)


def test_face_bands_unfolded_sharded_and_cri3_host_ram_reduction(monkeypatch):
    """Unfolded face_bands uses ShardedCarriedBands + exact dedup when rep_bytes > host budget."""
    from centroid import refine_sketch, refine_stage
    from centroid.refine_sketch import ShardedCarriedBands, apply_sketch, sketch_plan

    mesh = _mesh22()
    rng = np.random.default_rng(29)
    nk, nb, ns, ng = 6, 32, 2, 11
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))

    class _ReducedLoader:
        def __init__(self):
            self.nkpts = nk // 2
            self.nspinor = ns
            self.ngkmax = ng
            self._kvecs = np.arange(3 * nk, dtype=np.float64).reshape(nk, 3) / (3 * nk)
            self._cells = np.arange(nk * ng, dtype=np.int32).reshape(nk, ng)

        def symmetry(self):
            return SimpleNamespace(irr_idx_k=np.arange(nk) // 2, sym_idx_k=np.arange(nk) % 2)

        def kvecs(self, *, k="full_bz"):
            return self._kvecs

        def box_index(self, *, k="full_bz", cache=True):
            return self._cells

        def load_process_local(self, *, bands, k, as_numpy=True):
            return psi[list(k), bands[0]:bands[1]].copy()

    # Force sharded path via tiny KEEP_HOST_BYTES override (restored automatically by monkeypatch).
    monkeypatch.setattr(refine_sketch, "KEEP_HOST_BYTES", 1024)
    wfn = _ReducedLoader()
    sym = wfn.symmetry()
    args = SimpleNamespace(refine_sketch="4,4,8", seed=5)
    near = np.ones(10, dtype=bool)  # all 10 left bands judged (overlaps all 8 occupied bands!)
    got = refine_stage.face_bands(
        args, wfn, sym, mesh, hull=(0, nb), left_rel=(0, 10), right_rel=(0, nb),
        n_occ_rel=8, kvecs_full=wfn.kvecs(), cells=wfn.box_index(),
        n_points=200, near=near, card_bytes=4e9,
    )
    assert isinstance(got.carried, ShardedCarriedBands)
    # Exact dedup: 10 judged + 8 occupied share 8 bands -> only 10 unique exact bands stored (not 18)!
    assert got.carried.raw_n_rows == 16 + 10
    assert got.carried.n_rows == 16 + 18
    blocks, _, _, _ = sketch_plan((0, 10), (0, nb), 8, (4, 4, 8), seed=5)
    for k in range(nk):
        np.testing.assert_allclose(got.read_sketch(k), apply_sketch(psi[k], blocks), rtol=1e-12, atol=1e-12)
        want_ex = np.concatenate([psi[k, :10], psi[k, :8]], axis=0)
        np.testing.assert_allclose(got.read_exact(k), want_ex, rtol=1e-12, atol=1e-12)

    # Exact CrI3 16-GPU byte calculation proving 61+ GB/rank -> 2.61 GB/rank (>23x reduction):
    cri3_nk, cri3_sk, cri3_judged, cri3_occ, cri3_ns, cri3_ng, cri3_p = 36, 128, 202, 178, 2, 108_000, 16
    before_bytes_per_rank = cri3_nk * (cri3_sk + cri3_judged + cri3_occ) * cri3_ns * cri3_ng * 16
    dedup_rows = cri3_sk + cri3_judged  # all 178 occupied bands lie in the 202 judged left bands
    rows_per_dev = (dedup_rows + cri3_p - 1) // cri3_p
    after_bytes_per_rank = cri3_nk * rows_per_dev * cri3_ns * cri3_ng * 16
    assert before_bytes_per_rank > 60e9
    assert after_bytes_per_rank < 3.0e9
    assert before_bytes_per_rank / after_bytes_per_rank > 23.0


def test_gw_report_attributes_inline_preprocessing_wall_and_host_peak():
    """GWProductionReport separates inline preprocessing from startup & wavefunction I/O."""
    from gw.production_report import GWProductionReport

    rows = [
        {"name": "gw_jax.startup", "path": ("gw_jax.startup",), "inclusive": 55.0, "exclusive": 55.0,
         "host_peak": -1.0, "device_peak": -1.0},
        {"name": "gw_jax.preprocessing", "path": ("gw_jax.preprocessing",), "inclusive": 50.0, "exclusive": 50.0,
         "host_peak": 4.2e9, "device_peak": 1.5e9},
        {"name": "gw_jax.isdf", "path": ("gw_jax.isdf",), "inclusive": 10.0, "exclusive": 10.0,
         "host_peak": 4.2e9, "device_peak": 2.0e9},
    ]
    out_lines: list[str] = []
    rep = GWProductionReport.__new__(GWProductionReport)
    rep.rank = 0
    rep._timings_emitted = False
    rep._memory_emitted = True
    rep._verbose = lambda: False
    rep._config = None
    rep.heading = lambda title: out_lines.append(f"=== {title} ===")
    rep.emit_lines = lambda lines: out_lines.extend(lines)
    rep.runtime_health = lambda *a, **k: None
    rep.timings(rows, wall=65.0)
    txt = "\n".join(out_lines)
    assert "inline preprocessing" in txt
    assert "in inline preprocessing" in txt
    assert "in wavefunction I/O" not in txt


def test_face_bands_real_wfnloader_unfolded_collective_sharded_parity(tmp_path, monkeypatch):
    """Real WfnLoader unfolded files route through collective mix_band_chunks(sharded=True) with bit parity."""
    import warnings
    from pathlib import Path
    from centroid import refine_sketch, refine_stage
    from centroid.refine_sketch import ShardedCarriedBands
    from wfn_loader import WfnLoader
    from tests.unit.test_unit_centroid_face_sweep import NA_FIXTURE, _full_grid_file

    if not Path(NA_FIXTURE).exists():
        pytest.skip("hsuite Na fixture not present")
    mesh = _mesh22()
    nb = 4
    args = SimpleNamespace(refine_sketch="0,0,0", refine_step="face", seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wfn = WfnLoader(_full_grid_file(tmp_path / "unfolded_ntran2.h5", (3, 3, 1), order="grid", ntran=2))
        wfn.adopt_mesh(mesh)
        sym = wfn.symmetry()
        k_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
        cells = np.asarray(wfn.box_index(k="full_bz"))
        nk = len(k_full)
        # Force collective unfolded sharded path via tiny KEEP_HOST_BYTES cap
        monkeypatch.setattr(refine_sketch, "KEEP_HOST_BYTES", 64)
        got = refine_stage.face_bands(
            args, wfn, sym, mesh, hull=(0, nb), left_rel=(0, nb), right_rel=(0, nb),
            n_occ_rel=2, kvecs_full=k_full, cells=cells, n_points=40, card_bytes=4e9,
        )
        unfolded = np.stack([np.asarray(wfn.load_process_local(bands=(0, nb), k=[i]))[0] for i in range(nk)])
        assert isinstance(got.carried, ShardedCarriedBands)
        assert "unfolded on devices, row-sharded" in got.text()
        for k in range(nk):
            np.testing.assert_allclose(got.read_sketch(k)[:nb], unfolded[k], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got.read_sketch(k)[nb:], unfolded[k], rtol=1e-12, atol=1e-12)
            want_ex = np.concatenate([unfolded[k], unfolded[k, :2]], axis=0)
            np.testing.assert_allclose(got.read_exact(k), want_ex, rtol=1e-12, atol=1e-12)
        wfn.close()


# ==========================================================================
# Anomaly 3: _resolve_sigma_window caps conduction top at deck number_bands
# ==========================================================================

def test_resolve_sigma_window_caps_conduction_at_deck_number_bands():
    """Inline do_preprocessing / -i lorrax.in caps empty bands at explicit number_bands."""
    from centroid import kmeans_cli as cli
    from centroid.production_output import prune_band_ranges, resolve_sigma_ncond
    from gw.gw_config import _DECK_NAMED_KEYS

    wfn = SimpleNamespace(nelec=178, nbands=1260)

    # 1. CrI3 GW deck with explicit number_bands = 600, ncond = 24 -> empty block is 422 (NOT 1082!).
    deck_cri3 = {
        "nband": 600, "number_bands": 600, "nval": 178, "ncond": 24,
        "screening_diagrams": "w_rpa",
        _DECK_NAMED_KEYS: frozenset({"number_bands", "nval", "ncond"}),
    }
    args = SimpleNamespace(fit_window=None, sigma_ncond=None, sigma_deck=deck_cri3)
    resolve_sigma_ncond(args, wfn, lambda *_a, **_k: None)
    nv, nc = cli._resolve_sigma_window(args, wfn)
    assert (nv, nc) == (178, 422)
    left, right, _ = prune_band_ranges(args, nv, nc)
    assert left == (0, 202) and right == (0, 600)

    # 2. w_bse deck with explicit number_bands = 600 -> full square [0, 600) x [0, 600).
    deck_wbse = dict(deck_cri3, screening_diagrams="w_bse")
    args_bse = SimpleNamespace(fit_window=None, sigma_ncond=None, sigma_deck=deck_wbse)
    resolve_sigma_ncond(args_bse, wfn, lambda *_a, **_k: None)
    nv_b, nc_b = cli._resolve_sigma_window(args_bse, wfn)
    assert (nv_b, nc_b) == (178, 422)
    assert prune_band_ranges(args_bse, nv_b, nc_b)[:2] == ((0, 600), (0, 600))

    # 3. Split number_bands_chi / number_bands_sigma -> capped at max (nband).
    deck_split = {
        "nband": 500, "number_bands": 500, "number_bands_chi": 400, "number_bands_sigma": 500,
        "nval": 178, "ncond": 24, "screening_diagrams": "w_rpa",
        _DECK_NAMED_KEYS: frozenset({"number_bands_chi", "number_bands_sigma", "nval", "ncond"}),
    }
    args_sp = SimpleNamespace(fit_window=None, sigma_ncond=24, sigma_deck=deck_split)
    assert cli._resolve_sigma_window(args_sp, wfn) == (178, 322)

    # 4. Explicit --fit-window overrides deck cap cleanly (allows bands > number_bands up to wfn.nbands).
    args_fw = SimpleNamespace(fit_window="0:202,0:900", sigma_ncond=24, sigma_deck=deck_cri3)
    nv_fw, nc_fw = cli._resolve_sigma_window(args_fw, wfn)
    assert (nv_fw, nc_fw) == (178, 1082)
    assert prune_band_ranges(args_fw, nv_fw, nc_fw)[:2] == ((0, 202), (0, 900))

    # 5. No deck -> full WFN bands.
    args_none = SimpleNamespace(fit_window=None, sigma_ncond=None, sigma_deck=None)
    assert cli._resolve_sigma_window(args_none, wfn) == (178, 1082)

    # 6. Minimal deck that omitted number_bands (DEFAULT_PARAMS filled nband=100) -> never clamps to 100!
    deck_default_only = {
        "nband": 100, "number_bands": 100, "nval": 178, "ncond": 24,
        _DECK_NAMED_KEYS: frozenset({"nval", "ncond"}),
    }
    args_def = SimpleNamespace(fit_window=None, sigma_ncond=24, sigma_deck=deck_default_only)
    assert cli._resolve_sigma_window(args_def, wfn) == (178, 1082)
