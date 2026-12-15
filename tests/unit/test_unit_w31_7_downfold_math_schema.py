"""Wave 31.7 regression tests for downfold schema, math gates, linalg forwarding, JIT hygiene, and memory plan."""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


# ---------------------------------------------------------------------------
# 1. DownfoldConfig schema: linalg, verbose, [gw] parent deck, finite gates
# ---------------------------------------------------------------------------

def _make_parent_gw_dir(tmp_path, *, section: str = "[cohsex]", extra: str = ""):
    parent_dir = tmp_path / "parent_gw"
    parent_dir.mkdir(exist_ok=True)
    (parent_dir / "tmp").mkdir(exist_ok=True)
    deck = parent_dir / "gw.in"
    deck.write_text(
        f"{section}\n"
        "wfn_file = WFN.h5\n"
        "sys_dim = 3\n"
        "number_val_bands_fine = 4\n"
        "number_cond_bands_fine = 6\n"
        f"{extra}",
        encoding="utf-8",
    )
    return parent_dir, deck


def test_downfold_config_linalg_verbose_and_gw_parent_deck(tmp_path):
    """P0-2/P0-6/P2-2: linalg schema, verbose retention, and [gw] parent deck discovery/inheritance."""
    from gw.downfold_cli import resolve_downfold_linalg
    from gw.downfold_config import (
        DOWNFOLD_DEFAULTS,
        DownfoldConfig,
        _read_parent_bse_band_counts,
        discover_parent_input_file,
        read_parent_cohsex_section,
    )

    assert "linalg" in DOWNFOLD_DEFAULTS and DOWNFOLD_DEFAULTS["linalg"] == ""

    parent_dir, parent_deck = _make_parent_gw_dir(
        tmp_path, section="[gw]", extra="linalg = distributed\n"
    )
    sec = read_parent_cohsex_section(str(parent_deck))
    assert sec is not None and sec["linalg"] == "distributed"
    assert discover_parent_input_file(str(parent_dir / "tmp")) == str(parent_deck.resolve())
    assert _read_parent_bse_band_counts(str(parent_deck)) == (4, 6)

    # Inherit band window & linalg from [gw] parent deck; preserve verbose = true
    out_dir = tmp_path / "child_a"
    df_in = tmp_path / "df_inherit.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dir}\n"
        f"output_restart = {out_dir}\n"
        "verbose = true\n",
        encoding="utf-8",
    )
    cfg = DownfoldConfig.from_input_file(str(df_in))
    assert cfg.parent_input_file == str(parent_deck.resolve())
    assert (cfg.bse_val_bands, cfg.bse_cond_bands) == (4, 6)
    assert cfg.linalg == ""
    assert cfg.verbose is True
    assert resolve_downfold_linalg(cfg) == "distributed"

    # Explicit linalg overrides parent deck; case-normalized
    for val in ("auto", "LOCAL", "Distributed"):
        df_ov = tmp_path / f"df_{val.lower()}.in"
        df_ov.write_text(
            "[downfold]\n"
            f"source_restart = {parent_dir}\n"
            f"output_restart = {tmp_path / f'out_{val.lower()}'}\n"
            f"linalg = {val}\n"
            "verbose = false\n",
            encoding="utf-8",
        )
        cfg_ov = DownfoldConfig.from_input_file(str(df_ov))
        assert cfg_ov.linalg == val.lower()
        assert cfg_ov.verbose is False
        assert resolve_downfold_linalg(cfg_ov) == val.lower()
        assert f"linalg            {val.lower()}" in cfg_ov.describe()

    # Invalid linalg refused with structured GATE
    df_bad = tmp_path / "df_bad_linalg.in"
    df_bad.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dir}\n"
        f"output_restart = {tmp_path / 'out_bad'}\n"
        "linalg = bogus_solver\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GATE downfold_linalg"):
        DownfoldConfig.from_input_file(str(df_bad))


@pytest.mark.parametrize(
    ("key", "raw_val", "expected_gate"),
    [
        ("residual_refuse_above", "nan", "GATE downfold_residual_refuse_above"),
        ("residual_refuse_above", "inf", "GATE downfold_residual_refuse_above"),
        ("residual_refuse_above", "-0.05", "GATE downfold_residual_refuse_above"),
        ("residual_refuse_above", "0.0", "GATE downfold_residual_refuse_above"),
        ("residual_refuse_above", "not_a_float", "GATE downfold_residual_refuse_above"),
        ("memory_per_device_gb", "nan", "GATE downfold_memory_budget"),
        ("memory_per_device_gb", "inf", "GATE downfold_memory_budget"),
        ("memory_per_device_gb", "-inf", "GATE downfold_memory_budget"),
        ("memory_per_device_gb", "-2.5", "GATE downfold_memory_budget"),
        ("memory_per_device_gb", "not_a_float", "GATE downfold_invalid_value"),
    ],
)
def test_downfold_config_rejects_nonfinite_and_invalid_numeric_gates(
    tmp_path, key, raw_val, expected_gate
):
    """P2-2: NaN, Inf, negative/zero, and non-numeric thresholds refuse with structured GATE."""
    from gw.downfold_config import DownfoldConfig

    parent_dir, _ = _make_parent_gw_dir(tmp_path, section="[gw]")
    df_in = tmp_path / f"df_bad_{key}_{raw_val}.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dir}\n"
        f"output_restart = {tmp_path / 'out'}\n"
        f"{key} = {raw_val}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=expected_gate):
        DownfoldConfig.from_input_file(str(df_in))


def test_downfold_config_and_cli_use_rank0_read_payload_at_multirank(tmp_path, monkeypatch):
    """P1-3: multi-rank config/CLI file reads route through rank0_read_payload (0 MDS storms)."""
    import common.collectives as collectives
    import file_io.commit_state as commit_state
    from gw import downfold_cli, downfold_config

    parent_dir, parent_deck = _make_parent_gw_dir(
        tmp_path, section="[gw]", extra="linalg = local\n"
    )
    out_dir = tmp_path / "child_out"
    df_in = tmp_path / "downfold.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dir}\n"
        f"output_restart = {out_dir}\n"
        "band_range = 0:4\n",
        encoding="utf-8",
    )

    stages_seen: list[str] = []

    def _spy_rank0_read_payload(path, *, stage, read, mesh=None):
        stages_seen.append(stage)
        return read()

    monkeypatch.setattr(collectives, "process_count", lambda: 4)
    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_rank0_read_payload)

    parsed = downfold_config.read_downfold_input(str(df_in))
    assert parsed["band_range"] == "0:4"
    assert "downfold.read_downfold_input" in stages_seen

    disc = downfold_config.discover_parent_input_file(str(parent_dir))
    assert disc == str(parent_deck.resolve())
    assert "downfold.discover_parent_input" in stages_seen

    nv, nc = downfold_config._read_parent_bse_band_counts(str(parent_deck))
    assert (nv, nc) == (4, 6)
    assert "downfold.read_parent_section" in stages_seen

    cfg_stub = SimpleNamespace(linalg="", parent_input_file=str(parent_deck))
    assert downfold_cli.resolve_downfold_linalg(cfg_stub) == "local"

    rep_path = downfold_cli._resolve_report_path(str(df_in), "downfold.out")
    assert rep_path == str(out_dir / "downfold.out")
    assert "downfold.resolve_report_path" in stages_seen


# ---------------------------------------------------------------------------
# 2. downfold.py: linalg forwarding, finiteness/NaN gates, wing fold, JIT parity
# ---------------------------------------------------------------------------

def test_downfold_linalg_forwarding_and_nonfinite_eigenvalue_gates(mesh_2x2, monkeypatch):
    """P0-2 & P0-4: linalg='local'/'distributed'/'auto' routing & NaN eigenvalue refusal."""
    import distrib_la
    from gw import downfold

    recorded: list[dict] = []
    orig_plan = distrib_la.plan

    def _spy_plan(op, mesh, **kw):
        recorded.append({"op": op, **kw})
        call_kw = dict(kw)
        if call_kw.get("backend") == "distributed":
            call_kw["backend"] = "auto"
        return orig_plan(op, mesh, **call_kw)

    monkeypatch.setattr(distrib_la, "plan", _spy_plan)

    eye2 = np.eye(4, dtype=np.complex128)
    s_q0 = jax.make_array_from_callback(
        (4, 4), NamedSharding(mesh_2x2, P("x", "y")), lambda idx: eye2[idx]
    )
    s_1q = jax.make_array_from_callback(
        (1, 4, 4), NamedSharding(mesh_2x2, P(None, "x", "y")), lambda idx: eye2[None][idx]
    )
    L_w = np.ones((3, 4), dtype=np.complex128)
    R_w = L_w.conj().T.copy()

    for lin_val, exp_backend, exp_route, expect_room in (
        ("distributed", "distributed", "auto", False),
        ("local", "off", "batch_reshard", False),
        ("auto", "auto", "auto", True),
    ):
        recorded.clear()
        ev = downfold.pool_gram_spectrum(s_q0, mesh_2x2, mu_logical=4, linalg=lin_val)
        assert np.allclose(ev, 1.0)
        assert recorded[-1]["backend"] == exp_backend
        assert recorded[-1]["batched_route"] == exp_route
        assert (recorded[-1]["budget_bytes"] is not None) is expect_room

        downfold.build_transfer(
            s_1q, s_1q, mesh_2x2, rcond=1e-6, announce=False, linalg=lin_val
        )
        assert recorded[-1]["backend"] == exp_backend
        assert recorded[-1]["batched_route"] == exp_route
        assert (recorded[-1]["budget_bytes"] is not None) is expect_room

        downfold.transform_head_wings(
            L_w, R_w, s_1q, mesh_2x2, mu_L_logical=4, mu_S_logical=4, linalg=lin_val
        )
        assert recorded[-1]["backend"] == exp_backend
        assert recorded[-1]["batched_route"] == exp_route
        assert (recorded[-1]["budget_bytes"] is not None) is expect_room

    # Inject NaN eigenvalues from distrib_la.plan("eigh", ...).batched(...)
    class _NanEighPlan:
        def batched(self, A, *a, **kw):
            w_nan = jnp.full((int(A.shape[0]), int(A.shape[-1])), jnp.nan, dtype=jnp.float64)
            return w_nan, A

    monkeypatch.setattr(distrib_la, "plan", lambda op, mesh, **kw: _NanEighPlan())
    with pytest.raises(ValueError, match="GATE downfold_nonfinite"):
        downfold.pool_gram_spectrum(s_q0, mesh_2x2, mu_logical=4, linalg="local")
    with pytest.raises(ValueError, match="GATE downfold_nonfinite"):
        downfold.build_transfer(s_1q, s_1q, mesh_2x2, rcond=1e-6, announce=False, linalg="local")
    with pytest.raises(ValueError, match="GATE downfold_nonfinite"):
        downfold.transform_head_wings(
            L_w, R_w, s_1q, mesh_2x2, mu_L_logical=4, mu_S_logical=4, linalg="local"
        )

    # All-zero Gram refuses cleanly (retained ZERO directions) rather than producing NaN kappa
    class _ZeroEighPlan:
        def batched(self, A, *a, **kw):
            return jnp.zeros((int(A.shape[0]), int(A.shape[-1])), dtype=jnp.float64), A

    monkeypatch.setattr(distrib_la, "plan", lambda op, mesh, **kw: _ZeroEighPlan())
    with pytest.raises(ValueError, match="retained ZERO directions"):
        downfold.build_transfer(s_1q, s_1q, mesh_2x2, rcond=1e-6, announce=False, linalg="local")


def test_host_close_keep_mask_parity_with_spectral_closure():
    """P2-1: host _host_close_keep_mask matches spectral_closure.close_keep_mask bit-exact."""
    from common import spectral_closure
    from gw.downfold import _host_close_keep_mask

    # Spectrum with a degenerate triplet straddling the rcond cut + zero pad
    ev = np.array([
        [0.0, 0.0, 1e-10, 1.0 - 2e-7, 1.0, 1.0 + 2e-7, 10.0, 100.0],
        [0.0, 1e-12, 5e-7, 2e-5, 3e-3, 1.0, 5.0, 50.0],
    ], dtype=np.float64)
    rcond = 1e-2
    keep0 = ev > (rcond * np.max(ev, axis=-1, keepdims=True))

    k_host, pre_h, post_h = _host_close_keep_mask(ev, keep0, rtol=spectral_closure.DEFAULT_RTOL)
    k_dev, pre_d, post_d = spectral_closure.close_keep_mask(
        jnp.asarray(ev), jnp.asarray(keep0), rtol=spectral_closure.DEFAULT_RTOL
    )
    assert np.array_equal(k_host, np.asarray(k_dev))
    assert np.array_equal(pre_h, np.asarray(pre_d))
    assert np.array_equal(post_h, np.asarray(post_d))


def test_transform_head_vector_cached_jit_parity(mesh_2x2):
    """P2-1: cached JIT transform_head_vector matches exact conj(T[q]) @ g0_L on 2D and fallback."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw import downfold

    rng = np.random.default_rng(317)
    T_np = rng.standard_normal((3, 6, 8)) + 1j * rng.standard_normal((3, 6, 8))
    g0_np = rng.standard_normal((8,)) + 1j * rng.standard_normal((8,))

    # Square divisible 2D sharded path (mu_S=6, mu_L=8 divisible by px=py=2)
    T_sh = device_put_process_local(T_np, NamedSharding(mesh_2x2, P(None, "x", "y")))
    g0_sh = device_put_process_local(g0_np, NamedSharding(mesh_2x2, P("y")))
    prog1 = downfold._transform_head_vector_program(mesh_2x2, ("x", "y"))
    prog2 = downfold._transform_head_vector_program(mesh_2x2, ("x", "y"))
    assert prog1 is prog2

    for q_idx in (0, 2, -1):
        out = downfold.transform_head_vector(g0_sh, T_sh, q_idx, mesh_2x2)
        ref = np.conj(T_np[q_idx]) @ g0_np
        np.testing.assert_allclose(np.asarray(gather_to_host(out)), ref, rtol=1e-13, atol=1e-14)

    # Non-divisible fallback path (mu_S=5, mu_L=7 not divisible by 2)
    T_nd = rng.standard_normal((2, 5, 7)) + 1j * rng.standard_normal((2, 5, 7))
    g0_nd = rng.standard_normal((7,)) + 1j * rng.standard_normal((7,))
    T_nd_sh = device_put_process_local(T_nd, NamedSharding(mesh_2x2, P(None, None, None)))
    g0_nd_sh = device_put_process_local(g0_nd, NamedSharding(mesh_2x2, P(None)))
    out_nd = downfold.transform_head_vector(g0_nd_sh, T_nd_sh, 1, mesh_2x2)
    np.testing.assert_allclose(
        np.asarray(gather_to_host(out_nd)), np.conj(T_nd[1]) @ g0_nd, rtol=1e-13, atol=1e-14
    )


def test_verify_wing_fold_identity_and_cpu_pinv_broadcast(mesh_2x2, monkeypatch):
    """P0-4 & P1-7: Schur head-fold identity gate + NaN refusal + CPU pinv consensus broadcast."""
    import common.collectives as collectives
    from common.collectives import device_put_process_local
    from gw import downfold

    rng = np.random.default_rng(42)
    mu_S, mu_L = 4, 8
    # Construct full-row-rank T_0 and exact covariant wings L_L = L_true @ T_0, R_L = T_0^H @ R_true
    T_0_np = rng.standard_normal((mu_S, mu_L)) + 1j * rng.standard_normal((mu_S, mu_L))
    L_true = rng.standard_normal((3, mu_S)) + 1j * rng.standard_normal((3, mu_S))
    R_true = L_true.conj().T.copy()
    L_L = L_true @ T_0_np
    R_L = T_0_np.conj().T @ R_true

    A = rng.standard_normal((mu_L, mu_L)) + 1j * rng.standard_normal((mu_L, mu_L))
    W_L_0 = 0.5 * (A + A.conj().T)
    W_S_0 = T_0_np @ W_L_0 @ T_0_np.conj().T

    T_0_sh = device_put_process_local(T_0_np[None], NamedSharding(mesh_2x2, P(None, "x", "y")))
    W_L_sh = device_put_process_local(W_L_0[None], NamedSharding(mesh_2x2, P(None, "x", "y")))
    W_S_sh = device_put_process_local(W_S_0[None], NamedSharding(mesh_2x2, P(None, "x", "y")))

    L_S, R_S = downfold.transform_head_wings(
        L_L, R_L, T_0_sh, mesh_2x2, mu_L_logical=mu_L, mu_S_logical=mu_S,
        W_S_0=W_S_sh, W_L_0=W_L_sh, fold_tol=1e-10,
    )
    rel_host = downfold.verify_wing_fold_identity(L_S, R_S, W_S_0, L_L, R_L, W_L_0, tol=1e-10)
    rel_sh = downfold.verify_wing_fold_identity(
        L_S, R_S, W_S_sh, L_L, R_L, W_L_sh, tol=1e-10, mesh_xy=mesh_2x2
    )
    assert rel_host < 1e-12 and rel_sh < 1e-12

    # Perturbed wing must refuse with GATE downfold_wing_fold_mismatch
    L_bad = L_S.copy()
    L_bad[0, 0] += 1e-2
    with pytest.raises(ValueError, match="GATE downfold_wing_fold_mismatch"):
        downfold.verify_wing_fold_identity(L_bad, R_S, W_S_0, L_L, R_L, W_L_0, tol=1e-10)

    # NaN in wing must refuse with GATE downfold_wing_fold_mismatch (never silently pass)
    L_nan = L_S.copy()
    L_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="GATE downfold_wing_fold_mismatch"):
        downfold.verify_wing_fold_identity(L_nan, R_S, W_S_0, L_L, R_L, W_L_0, tol=1e-10)

    # CPU pinv fallback (non-divisible mu_S=3, mu_L=5) broadcasts through broadcast_from_process
    bcast_calls: list[tuple[tuple[int, ...], int]] = []
    orig_bcast = collectives.broadcast_from_process

    def _spy_bcast(x, *, src_rank=0, mesh=None):
        bcast_calls.append((tuple(np.asarray(x).shape), int(src_rank)))
        return orig_bcast(x, src_rank=src_rank, mesh=mesh)

    monkeypatch.setattr(collectives, "broadcast_from_process", _spy_bcast)
    T_nd = rng.standard_normal((3, 5)) + 1j * rng.standard_normal((3, 5))
    L_nd_true = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    L_nd = L_nd_true @ T_nd
    R_nd = T_nd.conj().T @ L_nd_true.conj().T
    T_nd_sh = device_put_process_local(T_nd[None], NamedSharding(mesh_2x2, P(None, None, None)))
    L_nd_S, R_nd_S = downfold.transform_head_wings(
        L_nd, R_nd, T_nd_sh, mesh_2x2, mu_L_logical=5, mu_S_logical=3,
    )
    assert ((3, 3), 0) in bcast_calls and len(bcast_calls) == 2
    np.testing.assert_allclose(L_nd_S, L_nd_true, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(R_nd_S, L_nd_true.conj().T, rtol=1e-11, atol=1e-12)


def test_select_cur_centroids_deletes_G_rows_immediately(mesh_2x2, monkeypatch):
    """P1-7: select_cur_centroids frees row-sharded G_rows immediately after select_step."""
    from common.collectives import device_put_process_local
    from gw import downfold

    rng = np.random.default_rng(7)
    X = rng.standard_normal((8, 6)) + 1j * rng.standard_normal((8, 6))
    S = X @ X.conj().T
    S_q0 = device_put_process_local(S, NamedSharding(mesh_2x2, P("x", "y")))

    captured_g_rows: list[jax.Array] = []
    orig_prog = downfold._face_to_row_sharded_program

    def _spy_prog(mesh_xy, select_axis):
        fn = orig_prog(mesh_xy, select_axis)

        def _wrapped(arr):
            out = fn(arr)
            captured_g_rows.append(out)
            return out

        return _wrapped

    monkeypatch.setattr(downfold, "_face_to_row_sharded_program", _spy_prog)
    keep_idx, rep = downfold.select_cur_centroids(
        S_q0, 4, rcond=1e-8, select_tol=1e-8, mesh_xy=mesh_2x2,
        mu_large_logical=8, validate_ceiling=False,
    )
    assert keep_idx.size == 4 and rep.mu_small == 4
    assert len(captured_g_rows) == 1
    assert captured_g_rows[0].is_deleted() is True
    assert S_q0.is_deleted() is False


# ---------------------------------------------------------------------------
# 3. build_downfold_memory_plan: 1x psi_live, pool_gram eigh, W0_lr & host spill
# ---------------------------------------------------------------------------

def test_build_downfold_memory_plan_single_face_pool_eigh_and_host_spill():
    """Item 4: 1x psi_live, pool_gram_spectrum eigh on mu_small='auto', W0_lr & host RAM spill."""
    from common import memory_plan as mp
    from common import report_blocks as blocks

    base = dict(
        mu_large=20000, mu_small=2000, nk_parent=8, nk_tot=64, nq_disk=10,
        nb_window=32, nb_parent=512, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=32.0e9, limit_bytes=36.0e9, total_bytes=42.4e9,
        backend="CUDA", linalg="auto",
    )

    # 1. 1x psi_live: Stage 2 depends on 1x (psi_L + psi_S), independent of mode/residual
    ov_nores = mp.build_downfold_memory_plan(mode="overlap", report_residual=False, **base)
    ov_res = mp.build_downfold_memory_plan(mode="overlap", report_residual=True, **base)
    cur_nores = mp.build_downfold_memory_plan(mode="cur", report_residual=False, **base)
    assert ov_nores.stages[1].peak_bytes == pytest.approx(cur_nores.stages[1].peak_bytes)
    assert ov_nores.stages[1].peak_bytes == pytest.approx(ov_res.stages[1].peak_bytes)

    # Exact Stage 1 check for overlap (1x psi_live + 1x psi_s_chunk)
    c128 = 16.0
    p = 4
    psi_l = c128 * 8 * 32 * 2 * 20000 / p
    psi_s = c128 * 8 * 32 * 2 * 2000 / p
    psi_s_chunk = c128 * 32 * 8 * 2 * 2000 / p
    assert ov_nores.stages[0].peak_bytes == pytest.approx(psi_l + psi_s + psi_s_chunk)

    # 2. pool_gram_spectrum eigh on mu_L priced when mode='cur' & mu_small_auto=True
    cur_auto = mp.build_downfold_memory_plan(
        mode="cur", report_residual=False, mu_small_auto=True, **base
    )
    assert cur_auto.stages[0].peak_bytes > cur_nores.stages[0].peak_bytes
    assert any(r.op.startswith("pool_gram") for r in cur_auto.routes)
    cur_auto_local = mp.build_downfold_memory_plan(
        mode="cur", report_residual=False, mu_small_auto=True,
        **{**base, "linalg": "local"},
    )
    assert cur_auto_local.stages[0].peak_bytes > cur_auto.stages[0].peak_bytes

    # 3. W0_lr & host RAM spill tier (QHostSpill + prefetch + W0_lr)
    ov_w0lr = mp.build_downfold_memory_plan(
        mode="overlap", report_residual=False, has_w0_lr=True, n_lr_channels=64, **base
    )
    assert ov_w0lr.stages[2].peak_bytes > ov_nores.stages[2].peak_bytes
    assert ov_w0lr.host_peak_bytes is not None and ov_w0lr.host_peak_bytes > 0.0
    assert ov_w0lr.host_peak_bytes > (ov_nores.host_peak_bytes or 0.0)
    assert "QHostSpill" in ov_w0lr.host_policies and "W0_lr" in ov_w0lr.host_policies
    assert ov_res.host_peak_bytes is not None and ov_res.host_peak_bytes > (ov_nores.host_peak_bytes or 0.0)

    # Formatted lines stay <= 92 cols in both default and verbose modes
    for plan in (ov_nores, ov_w0lr, cur_auto):
        for verb in (False, True):
            lines = mp.memory_plan_lines(plan, verbose=verb)
            assert all(len(ln) <= blocks.WIDTH for ln in lines), f"line > {blocks.WIDTH}: {lines}"
    verbose_txt = "\n".join(mp.memory_plan_lines(cur_auto, verbose=True))
    concise_txt = "\n".join(mp.memory_plan_lines(cur_auto, verbose=False))
    assert "tile=" in verbose_txt and "tile=" not in concise_txt
    assert "pool_gram (eigh)" in verbose_txt
