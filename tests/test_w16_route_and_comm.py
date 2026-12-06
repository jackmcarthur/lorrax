"""Wave 16 Lane 3 verification: unified communication-aware decide_route,
linalg=auto & diagnostics=off|trace|strict seams, and O(1/P) G-slab overlap scan.
"""
from __future__ import annotations

import importlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401


GIB = 1 << 30


# ---------------------------------------------------------------------------
# 1. Unified communication-aware decide_route across the full Pareto table
# ---------------------------------------------------------------------------

def test_decide_route_pareto_table_and_speed_crossover():
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")

    # (label, op, nb, n, ranks, room_gib, expected_route, expect_reason_substr)
    pareto = [
        # Si 4^3 P4: Q >= P, fits HBM -> local-batch
        ("Si 4^3 P4 eigh",        "eigh",     10,    960,   4, 28, "local-batch",      "full batch"),
        ("Si 4^3 P4 lu",          "solve_lu", 10,    960,   4, 28, "local-batch",      "full batch"),
        # CrI3 4k P4 & P16: fits HBM & u >= eta_mp -> local-batch
        ("CrI3 4k P4",            "eigh",      6,   3200,   4, 28, "local-batch",      "full batch"),
        ("CrI3 4k P16",           "eigh",      6,   3200,  16, 28, "local-batch",      "u="),
        # CrI3 8k P4 & P16: Q >= P, fits HBM -> local-batch
        ("CrI3 8k P4",            "eigh",     16,   6400,   4, 56, "local-batch",      "full batch"),
        ("CrI3 8k P16",           "eigh",     16,   6400,  16, 56, "local-batch",      "full batch"),
        # 148-at (Q=7, n=16384):
        #   P16 80GB (56 GiB room): fits HBM (34.4 GiB) AND u=7/16=0.438 >= eta_mp=0.342 -> local-batch
        ("148-at P16 80GB eigh",  "eigh",      7,  16384,  16, 56, "local-batch",      "u="),
        ("148-at P16 80GB lu",    "solve_lu",  7,  16384,  16, 56, "local-batch",      "u="),
        #   P16 40GB (28 GiB room): local single-mat eigh 34.4 GiB > 28 GiB -> distributed-face (HBM)
        ("148-at P16 40GB eigh",  "eigh",      7,  16384,  16, 28, "distributed-face", "room"),
        #   P36 80GB (56 GiB room): fits HBM, BUT u=7/36=0.194 < eta_mp=0.287 -> distributed-face (SPEED!)
        ("148-at P36 80GB eigh",  "eigh",      7,  16384,  36, 56, "distributed-face", "speed crossover"),
        ("148-at P36 80GB lu",    "solve_lu",  7,  16384,  36, 56, "distributed-face", "speed crossover"),
        #   P64 80GB (56 GiB room): fits HBM, BUT u=7/64=0.109 < eta_mp=0.248 -> distributed-face (SPEED!)
        ("148-at P64 80GB eigh",  "eigh",      7,  16384,  64, 56, "distributed-face", "speed crossover"),
        ("148-at P64 80GB lu",    "solve_lu",  7,  16384,  64, 56, "distributed-face", "speed crossover"),
        # 250-at / 500-at / 1000-at: HBM wall -> distributed-face
        ("250-at P36 80GB eigh",  "eigh",      4,  28000,  36, 60, "distributed-face", "room"),
        ("250-at P36 80GB lu",    "solve_lu",  4,  30000,  36, 60, "distributed-face", "room"),
        ("500-at P64 80GB eigh",  "eigh",      2,  50000,  64, 60, "distributed-face", "room"),
        ("500-at P64 80GB lu",    "solve_lu",  2,  50000,  64, 60, "distributed-face", "room"),
        ("1000-at P144 80GB",     "eigh",      1, 100000, 144, 60, "distributed-face", "room"),
    ]
    for label, op, nb, n, ranks, room_gib, want_route, want_why in pareto:
        per_plat = {}
        for plat in ("CUDA", "ROCM", "cpu"):
            dec = distrib_la.decide_route(
                op, nb=nb, n=n, dtype=np.complex128,
                ranks=ranks, room=room_gib * GIB, platform=plat,
            )
            assert dec.route == want_route, f"{label} ({plat}): got {dec}"
            assert dec.local_batch == (want_route == "local-batch"), f"{label}: {dec}"
            assert want_why in dec.reason, f"{label}: expected {want_why!r} in {dec.reason!r}"
            per_plat[plat] = (dec.route, dec.local_batch, dec.rounds, dec.per_rank)
        assert per_plat["CUDA"] == per_plat["ROCM"] == per_plat["cpu"]

    # If no distributed provider is available, speed crossover never forces distributed-face.
    dec_no_dist = distrib_la.decide_route(
        "eigh", nb=7, n=16384, dtype=np.complex128, ranks=64, room=56 * GIB,
        whole_mesh_available=False,
    )
    assert dec_no_dist.local_batch and dec_no_dist.route == "local-batch"

    # Exact formula check for _speed_prefers_distributed
    pref, u, eta = pm._speed_prefers_distributed(7, 16384, 36, np.complex128)
    assert pref is True
    assert u == pytest.approx(7.0 / 36.0)
    assert eta == pytest.approx(0.55 * (16384 / 6.0) / (16384 / 6.0 + 2500.0))


def test_unified_predicates_delegate_to_decide_route(mesh2x2):
    import distrib_la
    mm = importlib.import_module("distrib_la.matmul")
    ws = importlib.import_module("distrib_la.workspace")
    from lxkit import memory

    # 1. matmul.staged_fits uses unified decide_route (HBM wall + speed crossover)
    # Fits HBM & full batch (nb=4 >= P=4) -> True
    assert mm.staged_fits(mesh2x2, (4, 128, 128), (4, 128, 128), np.complex128, "N", "N", 1 * GIB)
    # Fits HBM & small matrix nb=1 (u=0.25 > eta_mp=0.014) -> True
    assert mm.staged_fits(mesh2x2, (1, 128, 128), (1, 128, 128), np.complex128, "N", "N", 1 * GIB)
    # Fits HBM, BUT nb=1 & n=8192 (u=0.25 < eta_mp=0.342) -> False (panel_matmul wins on speed)
    assert not mm.staged_fits(mesh2x2, (1, 8192, 8192), (1, 8192, 8192), np.complex128, "N", "N", 64 * GIB)
    # Overflows HBM (room=0) -> False
    assert not mm.staged_fits(mesh2x2, (4, 128, 128), (4, 128, 128), np.complex128, "N", "N", 0)

    # 2. Plan.admits_local_batch uses the same speed crossover
    native = distrib_la.plan("eigh", mesh2x2, n=8192, backend="off", batched_route="auto")
    dist_plan = replace(native, requested="auto", backend="cusolvermp", budget_bytes=64 * GIB)
    ok_batch, _ = dist_plan.admits_local_batch(10 * GIB, nb=4, n=8192, dtype=np.complex128)
    ok_under, why_under = dist_plan.admits_local_batch(10 * GIB, nb=1, n=8192, dtype=np.complex128)
    assert ok_batch is True
    assert ok_under is False and "speed crossover" in why_under

    # 3. provider_contexts skips distributed vendor context when route_decision is local_batch
    dec_local = distrib_la.decide_route("eigh", nb=4, n=512, ranks=4, room=16 * GIB)
    dec_dist = distrib_la.decide_route("eigh", nb=1, n=8192, ranks=4, room=32 * GIB)
    fake_leg = SimpleNamespace(accelerator=True, distributed_context=(1.65e9, "cuSOLVERMp ctx"), second_context=(0.0, ""))
    saved_run = dict(memory._RUN)
    try:
        memory.set_budget(60 * GIB, linalg="auto")
        with patch.object(memory, "_leg", return_value=fake_leg):
            assert ws.provider_contexts(dist_plan, route_decision=dec_local).fixed == 0.0
            assert ws.provider_contexts(dist_plan, route_decision=dec_dist).fixed == pytest.approx(1.65e9)
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)


# ---------------------------------------------------------------------------
# 2. linalg = auto parsing, memory budget context policy & backward compat
# ---------------------------------------------------------------------------

def test_linalg_auto_config_and_memory_context_policy(tmp_path, mesh2x2, monkeypatch):
    from gw import gw_config
    from lxkit import memory
    import distrib_la
    from distrib_la import _cusolvermp, workspace as ws

    # Direct resolve_linalg profiles
    r_local = gw_config.resolve_linalg({"linalg": "local"})
    r_dist = gw_config.resolve_linalg({"linalg": "distributed"})
    r_auto = gw_config.resolve_linalg({"linalg": "auto"})
    assert (r_local.layout, r_local.batched_route, r_local.eigh_backend, r_local.w_dyson_solver) == (
        "local", "batch_reshard", "auto", "local")
    assert (r_dist.layout, r_dist.batched_route, r_dist.eigh_backend, r_dist.w_dyson_solver) == (
        "distributed", "auto", "distributed", "distributed")
    assert (r_auto.layout, r_auto.batched_route, r_auto.eigh_backend, r_auto.w_dyson_solver) == (
        "auto", "auto", "auto", "local")
    assert r_auto.sc_eigh == "auto"

    with pytest.raises(ValueError, match="expected local, distributed, or auto"):
        gw_config.resolve_linalg({"linalg": "bogus"})

    # Deck parsing + LorraxConfig.from_input_file round-trip for all 3 linalg values
    for val, want_route, want_eigh in (
        ("local", "batch_reshard", "auto"),
        ("auto", "auto", "auto"),
        ("distributed", "auto", "distributed"),
    ):
        deck = tmp_path / f"deck_{val}.in"
        deck.write_text(
            f"[cohsex]\nsys_dim = 3\nnval = 4\nncond = 4\nnumber_bands = 16\nlinalg = {val}\n"
        )
        cfg = gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False)
        assert cfg.backend.linalg == val
        assert cfg.backend.linalg_provenance == "deck"
        assert cfg.backend.distrib_la_batched_route == want_route
        assert cfg.backend.eigh_backend == want_eigh

    # Memory model: linalg=auto withholds NO distributed context upfront, charges only on demand
    fake_leg = SimpleNamespace(
        accelerator=True,
        outside_allowance=2.0e9,
        distributed_context=(1.65e9, "cuSOLVERMp ctx"),
        second_context=(0.8e9, "second ctx"),
    )
    assert memory._outside(fake_leg, "auto") == memory._outside(fake_leg, "local") == pytest.approx(2.0e9)
    assert memory._outside(fake_leg, "distributed") == pytest.approx(3.65e9)

    saved_run = dict(memory._RUN)
    try:
        with patch.object(memory, "_leg", return_value=fake_leg):
            memory.set_budget(60 * GIB, linalg="auto")
            assert memory.contexts().fixed == pytest.approx(1.65e9)
            memory.set_budget(60 * GIB, linalg="distributed")
            assert memory.contexts().fixed == 0.0

        # Pricing a cusolvermp plan under linalg=auto does not bootstrap a live cuSOLVERMp context
        memory.set_budget(60 * GIB, linalg="auto")
        native = distrib_la.plan("eigh", mesh2x2, n=64, backend="off", batched_route="auto")
        mp_plan = replace(native, requested="auto", backend="cusolvermp")
        pm = importlib.import_module("distrib_la.plan")
        monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
        monkeypatch.setattr(_cusolvermp, "has_context", lambda _m: False)
        monkeypatch.setattr(_cusolvermp, "get_or_init_context",
                            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected ctx init")))
        monkeypatch.setattr(ws, "local_eigh_workspace", lambda *_a, **_k: 123456)
        assert pm.workspace_bytes_per_rank(mp_plan, "eigh", ((64, 64),), np.complex128) == 123456
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)


# ---------------------------------------------------------------------------
# 3. Unified diagnostics = off | trace | strict mapping
# ---------------------------------------------------------------------------

def test_diagnostics_seam_mapping_and_roundtrip(tmp_path, monkeypatch):
    from gw import gw_config
    from lxkit import memory

    assert gw_config.resolve_diagnostics is memory.resolve_diagnostics
    assert gw_config.diagnostics_env is memory.diagnostics_env
    assert gw_config.DIAGNOSTICS_MODES == ("off", "trace", "strict")

    # Explicit modes & validation
    for raw, want in (("off", "off"), (" TRACE ", "trace"), ("Strict", "strict")):
        assert memory.resolve_diagnostics(raw) == want
    with pytest.raises(ValueError, match="off \\| trace \\| strict"):
        memory.resolve_diagnostics("verbose")

    # Env inference across existing knobs (including legacy LORRAX_MEM_DEBUG alias)
    assert memory.resolve_diagnostics(env={}) == "off"
    assert memory.resolve_diagnostics(env={"LORRAX_DEBUG_PRINT": "0", "LORRAX_SANITY": "warn"}) == "off"
    assert memory.resolve_diagnostics(env={"LORRAX_DEBUG_PRINT": "1"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEM_DEBUG": "true"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEMORY_TRACE": "/tmp/mem.jsonl"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEMORY_RECEIPTS": "calibrate"}) == "trace"
    assert memory.resolve_diagnostics(env={"LORRAX_MEMORY_STRICT": "1"}) == "strict"
    assert memory.resolve_diagnostics(env={"LORRAX_SANITY": "strict"}) == "strict"
    # Strict dominates trace
    assert memory.resolve_diagnostics(env={"LORRAX_DEBUG_PRINT": "1", "LORRAX_SANITY": "strict"}) == "strict"

    # Forward mapping & round-trip identity
    for mode in memory.DIAGNOSTICS_MODES:
        mapped = memory.diagnostics_env(mode, trace_path="/tmp/t.jsonl")
        assert memory.resolve_diagnostics(env=mapped) == mode

    # LorraxConfig.debug.diagnostics integrates deck verbose + env cleanly
    for key in ("LORRAX_DEBUG_PRINT", "LORRAX_MEMORY_TRACE", "LORRAX_MEMORY_RECEIPTS",
                "LORRAX_MEMORY_STRICT", "LORRAX_SANITY"):
        monkeypatch.delenv(key, raising=False)
    deck = tmp_path / "diag.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nnval = 4\nncond = 4\nnumber_bands = 16\n")
    assert gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False).debug.diagnostics == "off"
    deck.write_text("[cohsex]\nsys_dim = 3\nnval = 4\nncond = 4\nnumber_bands = 16\nverbose = true\n")
    assert gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False).debug.diagnostics == "trace"
    monkeypatch.setenv("LORRAX_SANITY", "strict")
    assert gw_config.LorraxConfig.from_input_file(str(deck), resolve_hardware=False).debug.diagnostics == "strict"


# ---------------------------------------------------------------------------
# 4. parallel_transport G-split overlap exact parity < 1e-13 & O(1/P) HLO
# ---------------------------------------------------------------------------

def _reference_tile_overlaps(center_np, neighbor_np, c_idx, neigh_idx, g_idx, g_val):
    m_c, nd = neigh_idx.shape
    nb = center_np.shape[1]
    out = np.empty((m_c, nd, nb, nb), dtype=center_np.dtype)
    for ic in range(m_c):
        c = center_np[c_idx[ic]]  # (nb, ns, ngk)
        for idir in range(nd):
            n = neighbor_np[neigh_idx[ic, idir]]  # (nb, ns, ngk)
            n_wrap = np.take(n, g_idx[ic, idir], axis=-1)
            n_wrap = np.where(g_val[ic, idir][None, None, :], n_wrap, 0.0)
            out[ic, idir] = np.einsum("bsg,nsg->bn", np.conj(c), n_wrap)
    return out.reshape(m_c * nd, nb, nb)


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("ns,ngkmax", [(1, 37), (2, 41), (4, 32)])
def test_parallel_transport_g_slab_overlap_parity_and_hlo(mesh2x2, mesh_kind, ns, ngkmax):
    from common.wfn_layout import band_sphere_spec
    from file_io import parallel_transport as pt

    mesh = (Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
            if mesh_kind == "1x1" else mesh2x2)
    rng = np.random.default_rng(1603 + ns * 100 + ngkmax)
    n_c_tile, n_n_tile, m_c, nd, nb_pad = 4, 5, 3, 3, 16

    center_np = wf.cgrand(rng, n_c_tile, nb_pad, ns, ngkmax)
    neighbor_np = wf.cgrand(rng, n_n_tile, nb_pad, ns, ngkmax)
    # Include zero-padded tail bands to mirror WfnLoader band padding
    center_np[:, -3:, :, :] = 0.0
    neighbor_np[:, -3:, :, :] = 0.0

    c_idx = np.array([3, 0, 2], dtype=np.int32)
    neigh_idx = rng.integers(0, n_n_tile, size=(m_c, nd), dtype=np.int32)
    g_idx = rng.integers(0, ngkmax, size=(m_c, nd, ngkmax), dtype=np.int32)
    g_val = rng.random((m_c, nd, ngkmax)) > 0.25  # mix of valid and missing wrapped G-vectors

    ref = _reference_tile_overlaps(center_np, neighbor_np, c_idx, neigh_idx, g_idx, g_val)

    sphere_spec = band_sphere_spec()
    center_sh = wf.put(center_np, mesh, sphere_spec)
    neighbor_sh = wf.put(neighbor_np, mesh, sphere_spec)
    c_sh = wf.put(c_idx, mesh, P())
    n_sh = wf.put(neigh_idx, mesh, P())
    gi_sh = wf.put(g_idx, mesh, P())
    gv_sh = wf.put(g_val, mesh, P())

    scan_fn = pt._tile_overlap_scan_fn(mesh)
    got = scan_fn(center_sh, neighbor_sh, c_sh, n_sh, gi_sh, gv_sh)

    assert got.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "x", "y")), 3)
    got_np = wf.gather(got)
    assert wf.rel_err(got_np, ref) < 1e-13
    assert float(np.max(np.abs(got_np - ref))) < 1e-13 * max(1.0, float(np.max(np.abs(ref))))

    if mesh_kind == "2x2":
        stablehlo = scan_fn.lower(center_sh, neighbor_sh, c_sh, n_sh, gi_sh, gv_sh).as_text()
        assert "all_to_all" in stablehlo
        assert "all_gather" not in stablehlo
        hlo = scan_fn.lower(center_sh, neighbor_sh, c_sh, n_sh, gi_sh, gv_sh).compile().as_text()
        assert "all-to-all" in hlo
        assert "all-gather(" not in hlo and "all-gather-start(" not in hlo


def test_parallel_transport_g_slab_overlap_row_paneled_parity(mesh2x2, monkeypatch):
    """Force n_panels > 1 via small TILE_BYTES to verify row-paneled G-slab contraction < 1e-13."""
    from common.wfn_layout import band_sphere_spec
    from file_io import parallel_transport as pt
    import runtime.tiles as tiles

    rng = np.random.default_rng(1604)
    n_c_tile, n_n_tile, m_c, nd, nb_pad, ns, ngkmax = 2, 3, 2, 2, 24, 2, 29
    center_np = wf.cgrand(rng, n_c_tile, nb_pad, ns, ngkmax)
    neighbor_np = wf.cgrand(rng, n_n_tile, nb_pad, ns, ngkmax)
    c_idx = np.array([1, 0], dtype=np.int32)
    neigh_idx = np.array([[2, 0], [1, 2]], dtype=np.int32)
    g_idx = rng.integers(0, ngkmax, size=(m_c, nd, ngkmax), dtype=np.int32)
    g_val = rng.random((m_c, nd, ngkmax)) > 0.2
    ref = _reference_tile_overlaps(center_np, neighbor_np, c_idx, neigh_idx, g_idx, g_val)

    # row_bytes = 2 * px(2) * nb_pad(24) * 16 = 1536; TILE_BYTES = 4096 -> fit = 2 < nbx(12) -> 6 panels
    monkeypatch.setattr(tiles, "TILE_BYTES", 4096)
    pt._tile_overlap_scan_fn.cache_clear()
    try:
        scan_fn = pt._tile_overlap_scan_fn(mesh2x2)
        got = scan_fn(
            wf.put(center_np, mesh2x2, band_sphere_spec()),
            wf.put(neighbor_np, mesh2x2, band_sphere_spec()),
            wf.put(c_idx, mesh2x2, P()),
            wf.put(neigh_idx, mesh2x2, P()),
            wf.put(g_idx, mesh2x2, P()),
            wf.put(g_val, mesh2x2, P()),
        )
        got_np = wf.gather(got)
        assert wf.rel_err(got_np, ref) < 1e-13
        assert float(np.max(np.abs(got_np - ref))) < 1e-13 * max(1.0, float(np.max(np.abs(ref))))
    finally:
        pt._tile_overlap_scan_fn.cache_clear()
