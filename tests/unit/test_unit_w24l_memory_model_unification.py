"""Wave 24L Part 1 tests: unified GW memory model + Stage 1 elegance & minimum comms.

Covers:
1. Single-source-of-truth ``common.memory_plan._evaluate_gw_stage_model`` shared by
   ``common.memory_plan`` and ``gw.stage_inventory`` with 0.0 B parity across
   ``linalg="distributed"`` / ``"local"``, TRS / non-TRS, fresh / restart, CPU / GPU;
   single-pass cache reuse between ``stage_prices`` and ``host_bytes``; deletion of
   dead helpers ``sigma_sum_layout`` and ``vq_1q_bytes``.
2. ``common.gpu_utils._processes_on_this_node()`` topology-keyed caching (cutting
   repeated ``host_bytes_per_process()`` calls from 2 collectives to 1).
3. ``gw.subtile_stream.prepare_green_operands`` hoisting ``memory.room(bucketed=False)``
   to 1 call across multi-layout probing.
4. Shared ``isdf.zeta_mubatch._should_use_1q_host_v`` agreement between
   ``precompile_contract_v_ahead`` and ``_contract_v_face``, plus ``_admit_finalize``
   returning agreed peak bytes so ``_contract_v_face_1q_host`` avoids redundant gathers.
5. Host-budget fraction constants in ``gw.gflat_memory_model`` and retirement of the
   redundant unagreed runtime ``check_zstore_host_ram`` call in ``gw.isdf_fitting``.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import runtime  # noqa: F401


@pytest.mark.parametrize("linalg", ["distributed", "local"])
@pytest.mark.parametrize("trs", [True, False])
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("backend", ["CUDA", "CPU"])
def test_w24l_memory_plan_and_stage_inventory_exact_zero_byte_parity(
    linalg, trs, restart, backend
):
    """Unified ``_evaluate_gw_stage_model`` yields 0.0 B drift between ``memory_plan``
    and ``stage_inventory`` across linalg, TRS, restart, and CPU/GPU."""
    from common import memory_plan as mp
    from gw import stage_inventory as inv

    assert not hasattr(inv, "sigma_sum_layout")
    assert not hasattr(inv, "vq_1q_bytes")

    mesh_shape = (4, 4)
    ranks = 16
    budget = 104.0e9 if backend == "CPU" else (63.4e9 if linalg == "distributed" else 66.35e9)
    deck = inv.Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=5057, nb_qp=1216, ng=151000, ng_zeta=45000,
        fft=(128, 128, 128), nmu=45120, kgrid=(3, 3, 1), trs=trs, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )

    prices = inv.stage_prices(
        deck, ranks, budget=budget, platform=backend, mesh_shape=mesh_shape,
        linalg=linalg, restart=restart,
    )
    hb = inv.host_bytes(
        deck, ranks, budget=budget, platform=backend, mesh_shape=mesh_shape,
        linalg=linalg, restart=restart,
    )
    plan = mp.build_gw_memory_plan(
        nk=deck.nk, n_parent=deck.n_parent, nq_irr=deck.nq,
        nb_sigma=deck.nb_qp, nb_chi=deck.nb, n_mu=deck.nmu, nspinor=deck.ns,
        mesh_shape=mesh_shape, budget_bytes=budget, limit_bytes=budget, total_bytes=budget,
        linalg=linalg, backend=backend, ngkmax=deck.ng, ng_zeta=deck.ng_zeta,
        compute_mode=deck.compute_mode, sys_dim=deck.sys_dim,
        fft_grid=deck.fft, kgrid=deck.kgrid, trs_allowed=deck.trs,
        persist_w0=deck.persist_w0, write_zeta_file=deck.write_zeta_file,
        restart=restart,
    )
    by_stage = {s.name: s for s in plan.stages}

    # Stage 2 (ISDF / restart): exact 0.0 B match (accounting for hwm vs min_config on zeta mu-batch).
    if restart:
        assert by_stage["2. ISDF zeta & V(q)"].peak_bytes == prices["ISDF load"][0][1].bytes()
    else:
        fac_routes = dict(prices["zeta factor B"])
        fac_chosen = fac_routes["local" if linalg == "local" else "distributed"].bytes()
        st_min_p = mp._evaluate_gw_stage_model(
            deck=deck, mesh_shape=mesh_shape, budget_bytes=budget, linalg=linalg,
            backend=backend, restart=False, for_min_p=True, build_inventory=False,
        ).stages
        inv_s2 = max(
            prices["ISDF load"][0][1].bytes(),
            prices["zeta C = (psi psi)(psi psi)^H"][0][1].bytes(),
            fac_chosen,
            prices["zeta mu-batch"][0][1].bytes(),
            prices["V(q)"][0][1].bytes(),
            prices["Coulomb all-q validation"][0][1].bytes(),
        )
        assert st_min_p[1].peak_bytes == inv_s2

    # Stage 3 (Screening chi0 & W): exact 0.0 B parity including ctx1_pending under linalg!
    w_routes = dict(prices["W"])
    dyson_route_row = next(r for r in plan.routes if r.op == "sample_dyson (LU)")
    w_key = "local" if dyson_route_row.route == "local-batch" else "distributed"
    inv_s3 = max(
        prices["chi0"][0][1].bytes(),
        prices["W slice to IBZ"][0][1].bytes(),
        w_routes[w_key].bytes(),
        prices["W persist"][0][1].bytes(),
    )
    assert by_stage["3. Screening chi0 & W"].peak_bytes == inv_s3

    # Stage 4 (Self-energy Sigma): exact 0.0 B parity with max(GN-PPM fit, Sigma tau sweep).
    inv_s4 = max(
        prices["GN-PPM fit"][0][1].bytes(),
        prices["Sigma tau sweep"][0][1].bytes(),
    )
    assert by_stage["4. Self-energy Sigma"].peak_bytes == inv_s4

    # Host bytes: exact 0.0 B parity on GPU when host_extra >= 0.5 GB.
    if backend != "CPU" and plan.host_peak_bytes is not None:
        assert plan.host_peak_bytes == hb
    elif backend == "CPU":
        assert plan.host_peak_bytes is None


def test_w24l_stage_inventory_single_pass_shared_evaluator_cache(monkeypatch):
    """``stage_prices`` + ``host_bytes`` hit one cached ``_evaluate_gw_stage_model`` pass
    without recomputing ``_sigma_new`` or ``screening_host_staging_plan``."""
    from common import memory_plan as mp
    from gw import stage_inventory as inv

    inv._stage_model.cache_clear()
    calls = []
    orig_eval = mp._evaluate_gw_stage_model

    def _spy_eval(*args, **kwargs):
        calls.append(kwargs.get("linalg"))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mp, "_evaluate_gw_stage_model", _spy_eval)
    deck = inv.Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=2000, nb_qp=400, ng=40000,
        fft=(64, 64, 64), nmu=4096, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False,
    )
    _ = inv.stage_prices(deck, 4, budget=32.0e9, platform="CUDA", linalg="distributed")
    _ = inv.host_bytes(deck, 4, budget=32.0e9, platform="CUDA", linalg="distributed")
    _ = inv.stage_bytes(deck, 4, budget=32.0e9, platform="CUDA", linalg="distributed")
    assert calls == ["distributed"]


def test_w24l_processes_on_this_node_caches_by_topology_and_hostname(monkeypatch):
    """``_processes_on_this_node()`` gathers once per ``(process_index, process_count, hostname)``
    and cuts repeat ``host_bytes_per_process()`` calls from 2 collectives to 1."""
    import socket
    import jax
    from common import collectives, gpu_utils

    gpu_utils._NODE_PROCESS_COUNT_CACHE.clear()
    gather_calls = []

    def _fake_all_gather(arr):
        gather_calls.append(int(np.asarray(arr)))
        val = int(np.asarray(arr))
        # Simulate 4 processes on this node + 2 on another node.
        return np.asarray([val, val, val, val, val ^ 0x1234, val ^ 0x1234], dtype=np.int64)

    monkeypatch.setattr(collectives, "all_gather_processes", _fake_all_gather)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setattr(jax, "process_count", lambda: 6)
    monkeypatch.setattr(socket, "gethostname", lambda: "nid001234")

    assert gpu_utils._processes_on_this_node() == 4
    assert gpu_utils._processes_on_this_node() == 4
    assert gpu_utils._processes_on_this_node() == 4
    assert len(gather_calls) == 1

    # Hostname or process_count change invalidates cache cleanly (safe under monkeypatch).
    monkeypatch.setattr(socket, "gethostname", lambda: "nid009999")
    assert gpu_utils._processes_on_this_node() == 4
    assert len(gather_calls) == 2

    monkeypatch.setattr(jax, "process_count", lambda: 8)
    assert gpu_utils._processes_on_this_node() == 4
    assert len(gather_calls) == 3

    # host_bytes_per_process uses cached node count -> only 1 collective (minimum_process_budget_gb).
    min_calls = []
    monkeypatch.setattr(gpu_utils, "get_host_memory_available_gb", lambda: 200.0)
    monkeypatch.setattr(
        gpu_utils, "minimum_process_budget_gb",
        lambda gb: (min_calls.append(float(gb)) or float(gb)),
    )
    gather_before = len(gather_calls)
    got = gpu_utils.host_bytes_per_process(0.8)
    assert got == pytest.approx(0.8 * 200.0 / 4.0 * 1e9)
    assert len(gather_calls) == gather_before
    assert len(min_calls) == 1


def test_w24l_prepare_green_operands_hoists_room_query(monkeypatch):
    """``prepare_green_operands`` calls ``memory.room(bucketed=False)`` exactly ONCE
    across probing both ``axis`` and ``face`` layouts."""
    import jax
    import jax.numpy as jnp
    from common import gpu_utils
    from gw import subtile_stream as ss
    from lxkit import memory
    from runtime import aot_memory

    room_calls = []
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 1000.0)
    monkeypatch.setattr(
        memory, "room",
        lambda *, bucketed=True: (room_calls.append(bucketed) or 500),
    )
    monkeypatch.setattr(aot_memory, "agreed_chunk", lambda v: int(v))

    class _FakePlacement:
        def __init__(self, new_b, out_b):
            self._new_b = new_b
            self._out_b = out_b
            self.output_formats = None
            self.out_info = (jax.ShapeDtypeStruct((2,), jnp.float32),)

        def memory_analysis(self):
            return SimpleNamespace(
                output_size_in_bytes=self._out_b,
                alias_size_in_bytes=0,
                temp_size_in_bytes=self._new_b,
            )

    monkeypatch.setattr(
        ss, "_compiled_green_placement",
        lambda mesh, layout, operands: _FakePlacement(
            new_b=(900 if layout == "axis" else 100),
            out_b=(900 if layout == "axis" else 100),
        ),
    )
    monkeypatch.setattr(
        aot_memory, "compiled_new_bytes",
        lambda prog, extra=0: int(prog._new_b) + int(extra),
    )
    monkeypatch.setattr(ss, "_with_borrowed_green_faces", lambda layout, src, placed: placed)
    monkeypatch.setattr(memory, "admit", lambda stage, routes, room: routes[-1][0])

    fake_mesh = SimpleNamespace(size=4)
    fake_ops = (jax.ShapeDtypeStruct((2,), jnp.float32),)
    build_seen = []

    def _build(layout, abstract):
        build_seen.append(layout)
        return ("ctx", (_FakePlacement(100, 100),), 0)

    chosen, prepared, ctx = ss.prepare_green_operands(
        fake_ops, fake_mesh, _build, label="test", compile_only=True
    )
    assert chosen == "face"
    assert prepared is None
    assert ctx == "ctx"
    assert build_seen == ["face"]
    assert room_calls == [False]


def test_w24l_should_use_1q_host_v_parity_between_precompile_and_execute():
    """Shared ``_should_use_1q_host_v`` aligns ``precompile_contract_v_ahead`` and
    ``_contract_v_face`` (no wasted 1-q compile when ``consume_fit_factor=False``)."""
    from isdf import zeta_mubatch as zmb

    # Core 5-arg call matches consume_fit_factor gating.
    assert zmb._should_use_1q_host_v(True, 100, 20, 30, 140) is True
    assert zmb._should_use_1q_host_v(False, 100, 20, 30, 140) is False
    assert zmb._should_use_1q_host_v(True, 100, 20, 30, 160) is False

    # Already host-spilled B always routes 1-q for Q > 1 regardless of consume_fit_factor.
    assert zmb._should_use_1q_host_v(
        False, 100, 20, 30, 10_000, Q=3, b_is_host_spill=True, is_accel=False
    ) is True
    # Q == 1 never routes 1-q host spill.
    assert zmb._should_use_1q_host_v(
        True, 100, 100, 30, 10, Q=1, b_is_host_spill=True, is_accel=True
    ) is False
    # CPU never triggers resident->1-q spill unless B is already host-spilled.
    assert zmb._should_use_1q_host_v(
        True, 100, 20, 30, 10, Q=4, b_is_host_spill=False, is_accel=False
    ) is False
    # with_v=False checks tile_bytes > room_bytes only.
    assert zmb._should_use_1q_host_v(
        False, 100, 20, 200, 150, Q=4, b_is_host_spill=False, with_v=False, is_accel=True
    ) is True
    assert zmb._should_use_1q_host_v(
        False, 100, 20, 100, 150, Q=4, b_is_host_spill=False, with_v=False, is_accel=True
    ) is False

    # Verify both methods delegate to _should_use_1q_host_v and precompile accepts consume_fit_factor.
    sig = inspect.signature(zmb.ZetaG.precompile_contract_v_ahead)
    assert "consume_fit_factor" in sig.parameters
    assert sig.parameters["consume_fit_factor"].default is False
    assert "_should_use_1q_host_v(" in inspect.getsource(zmb.ZetaG.precompile_contract_v_ahead)
    assert "_should_use_1q_host_v(" in inspect.getsource(zmb.ZetaG._contract_v_face)


def test_w24l_stage1_redundant_collectives_and_host_guard_hygiene():
    """Verify retired unagreed runtime ``check_zstore_host_ram`` call, unified host-budget
    constants, and removal of redundant ``agreed_chunk(int(memory.room()))`` wraps."""
    from gw import gflat_memory_model as gmm
    from gw import gw_init, isdf_fitting
    from isdf import core as isdf_core, zeta_mubatch as zmb

    assert gmm._HOST_BUDGET_FRACTION == 0.85
    assert "check_zstore_host_ram" not in inspect.getsource(isdf_fitting)
    assert "agreed_chunk(int(memory.room()))" not in inspect.getsource(gw_init)
    assert "agreed_chunk(int(memory.room()))" not in inspect.getsource(isdf_core._cct_column_sizing)
    assert "agreed_chunk(int(room))" not in inspect.getsource(isdf_core._factor_c_q_face)
    assert "agreed_chunk(live_room)" not in inspect.getsource(zmb.ZetaG._contract_v_face)
    assert "agreed_chunk(live_room_1q)" not in inspect.getsource(zmb.ZetaG._contract_v_face_1q_host)
    assert "return int(got)" in inspect.getsource(zmb._admit_finalize)
