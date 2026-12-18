"""Unit tests for Wave 21 Workstream E: honest preflight memory inventory,
``lxkit.memory`` admission/room hardening, and ``aot_memory.compiled_peak_summary``.
"""
from __future__ import annotations

from types import SimpleNamespace

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# 1. Preflight MEMORY banner honesty & stage_inventory post-W21 updates
# ---------------------------------------------------------------------------


def test_preflight_memory_banner_uses_n_parent_and_exposes_all_stages():
    from common import memory_plan as mp
    from common.report_blocks import WIDTH
    from gw import production_report as pr
    from gw import stage_inventory as inv

    # Large Frontier-scale 8x8 ROCm deck: n_parent << nk, big N_mu & nb_chi.
    lines_par, routes = pr.memory_budget_table_lines(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=400, nb_chi=3200, n_mu=45000, nspinor=2,
        mesh_shape=(8, 8), budget_bytes=48.99e9, platform="ROCM",
        ngkmax=180000, sys_dim=2, compute_mode="gn_ppm", fft_grid=(128, 128, 192),
        kgrid=(3, 3, 1), persist_w0=True,
    )
    assert all(len(ln) <= WIDTH for ln in lines_par), [ln for ln in lines_par if len(ln) > WIDTH]
    joined = "\n".join(lines_par)
    for token in ("Resident psi & V(q)", "ISDF zeta & V(q)", "Screening chi0 & W",
                  "Self-energy Sigma", "QP Hamiltonian", "minimum GPUs"):
        assert token in joined, f"Missing stage/header token {token!r} in:\n{joined}"
    assert "npar=5" in joined
    assert len(routes) == 3

    # Verify n_parent < nk lowers resident carriers honestly relative to n_parent == nk.
    lines_full, _ = pr.memory_budget_table_lines(
        nk=9, n_parent=9, nq_irr=5, nb_sigma=400, nb_chi=3200, n_mu=45000, nspinor=2,
        mesh_shape=(8, 8), budget_bytes=48.99e9, platform="ROCM",
        ngkmax=180000, sys_dim=2, compute_mode="gn_ppm", fft_grid=(128, 128, 192),
        kgrid=(3, 3, 1), persist_w0=True,
    )
    assert "npar=9" in "\n".join(lines_full)

    # Verify calibrated MoS2 8x8 A100-80GB & CrI3 T2r MI250X predictions and min_square_p.
    # Post-W25/W31 disk/host staging (DiskPoleSource + disk-V + direct-W0 + disk-ZStore +
    # 2D Sigma sub-tiling) fits MoS2 8x8 at P=4 (~50.5 GB <= 66.23 GB), while P=1 overflows
    # (~130.3 GB > 75 GB). At P=16, W31.8 donated-LU dyson_q_chunk selects qc=3/5, qb=2
    # (~60.3 GB <= 66.23 GB budget).
    mos2_p16 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=512, nb_chi=1920, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.23e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA", ngkmax=151000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(128, 128, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert mos2_p16.min_square_p == 4
    assert 30e9 <= mos2_p16.peak_bytes <= 65e9
    mos2_p1 = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=512, nb_chi=1920, n_mu=45120, nspinor=1,
        mesh_shape=(1, 1), budget_bytes=66.23e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA", ngkmax=151000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(128, 128, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    assert mos2_p1.min_square_p == 4
    warn_p1 = mp.memory_plan_warning(mos2_p1)
    assert warn_p1 is not None and "P = 4" in (warn_p1.fix or "")
    cri3_t2r = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=9, nb_sigma=144, nb_chi=3009, n_mu=11424, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=49.01e9, limit_bytes=60.18e9, total_bytes=68.70e9,
        backend="ROCM", ngkmax=45000, compute_mode="gn_ppm",
        sys_dim=2, fft_grid=(48, 48, 144), kgrid=(3, 3, 1), trs_allowed=False,
    )
    assert cri3_t2r.min_square_p in (1, 4)
    assert 20e9 <= cri3_t2r.peak_bytes <= 42e9

    # Verify stage_inventory exposes W persist and honors custom budget/platform without mutating live memory.
    from lxkit import memory
    saved_sink = memory._HOOK.get("sink")
    sentinel = lambda *_a, **_k: None
    memory.set_sink(sentinel)
    try:
        deck = inv.Deck(
            nk=4, n_parent=2, nq=2, ns=2, nb=3264, nb_qp=832, ng=229376,
            fft=(128, 128, 250), nmu=16320, kgrid=(2, 2, 1), sys_dim=2,
        )
        prices_rocm = inv.stage_prices(deck, 4, budget=48.99e9, platform="ROCM")
        assert "W persist" in prices_rocm
        # Wave 25B: ROCm BFC pool_reservation already withholds distributed_context outside bytes_limit.
        assert dict(prices_rocm["W"])["distributed"].outside.fixed == pytest.approx(0.0)
        prices_cuda = inv.stage_prices(deck, 4, budget=63.4e9, platform="CUDA")
        assert dict(prices_cuda["W"])["distributed"].outside.fixed == pytest.approx(3.6e9)
        assert memory._HOOK.get("sink") is sentinel
    finally:
        memory.set_sink(saved_sink)


def test_preflight_memory_banner_never_clamps_overbudget_peak():
    """An over-budget deck must show >100% peak and negative headroom instead of clamping to budget."""
    from gw import production_report as pr

    lines, _ = pr.memory_budget_table_lines(
        nk=64, n_parent=64, nq_irr=16, nb_sigma=512, nb_chi=10000, n_mu=12000, nspinor=2,
        mesh_shape=(4, 4), budget_bytes=31.58 * (1 << 30),
        platform="ROCM", ngkmax=20000,
    )
    assert "-" in lines[1] and "free)" in lines[1], f"Expected negative headroom in {lines[1]!r}"


# ---------------------------------------------------------------------------
# 2. lxkit.memory.admit ModuleDoesNotFit fallback & memory.room hardening
# ---------------------------------------------------------------------------


def test_memory_admit_catches_module_does_not_fit_and_falls_back():
    from lxkit import memory
    from runtime.aot_memory import ModuleDoesNotFit

    saved_run = dict(memory._RUN)
    try:
        memory.reset()
        memory.set_budget(40e9, limit_bytes=50e9)
        tried: list[int] = []

        def price_width(w: int):
            tried.append(w)
            if w >= 4:
                raise ModuleDoesNotFit(f"width={w} exceeds 64 GB card")
            return memory.priced(w * 2e9, f"width={w}")

        chosen = memory.admit(
            "canonical Coulomb all-q validation",
            [(w, lambda w=w: price_width(w)) for w in (9, 4, 2, 1)],
            room_bytes=10e9,
        )
        assert chosen == 2
        assert tried == [9, 4, 2]
        route_rows = [r for r in memory.routes() if r["site"] == "canonical Coulomb all-q validation"]
        assert route_rows and "ModuleDoesNotFit" in route_rows[-1]["reason"]

        # Re-raise if ALL routes fail with ModuleDoesNotFit.
        with pytest.raises(ModuleDoesNotFit, match="width=1"):
            memory.admit(
                "all-refused stage",
                [(w, lambda w=w: (_ for _ in ()).throw(ModuleDoesNotFit(f"width={w} too big")))
                 for w in (4, 1)],
                room_bytes=10e9,
            )

        # Non-ModuleDoesNotFit errors propagate immediately (never swallowed).
        with pytest.raises(ValueError, match="bad shape"):
            memory.admit(
                "bad-route stage",
                [("a", lambda: (_ for _ in ()).throw(ValueError("bad shape"))),
                 ("b", lambda: memory.priced(1e9, "fallback"))],
                room_bytes=10e9,
            )
    finally:
        memory.reset(run=True)
        memory._RUN.update(saved_run)


def test_memory_room_accounts_for_second_context_and_bfc_fragmentation(monkeypatch):
    from lxkit import memory

    saved_run = dict(memory._RUN)
    saved_hook = dict(memory._HOOK)
    try:
        # 1. CUDA distributed resolve records second_context (1.98 GB) and room() withholds it.
        fake_cuda_leg = SimpleNamespace(
            accelerator=True,
            outside_allowance=3.6e9,
            distributed_context=(3.6e9, "ctx1"),
            second_context=(1.98e9, "ctx2"),
            memory_reserve=0.0,
            node_devices=4,
        )
        fake_cuda_dev = SimpleNamespace(
            platform="gpu",
            device_kind="NVIDIA A100-SXM4-80GB",
            memory_stats=lambda: {"bytes_in_use": 10_000_000_000},
        )
        monkeypatch.setattr(memory, "_leg", lambda: fake_cuda_leg)
        monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [fake_cuda_dev])
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        budget = memory.resolve(total=80e9, agree=lambda x: x)
        assert memory.run()["second_context"] == pytest.approx(1.98e9)
        room_val = memory.room(bucketed=False)
        assert abs(room_val - (budget - 1.98e9 - 10e9)) <= 2

        # When leg.second_context is 0, second_context is 0 and room() deducts only bytes_in_use.
        fake_cuda_leg_zero = SimpleNamespace(**{**vars(fake_cuda_leg), "second_context": (0.0, "")})
        monkeypatch.setattr(memory, "_leg", lambda: fake_cuda_leg_zero)
        budget_loc = memory.resolve(total=80e9, agree=lambda x: x)
        assert memory.run()["second_context"] == 0.0
        assert abs(memory.room(bucketed=False) - (budget_loc - 10e9)) <= 2

        # 2. BFC fragmentation cap: when largest_free_block_bytes < budget - bytes_in_use
        #    and the arena is fully mapped (pool_bytes == bytes_limit), room() drops to lfb.
        fake_rocm_leg = SimpleNamespace(
            accelerator=True,
            outside_allowance=4.92e9,
            distributed_context=(3.6e9, "rccl"),
            second_context=(0.0, ""),
            memory_reserve=0.18567,
            node_devices=8,
        )
        bfc_stats = {
            "bytes_limit": 60_000_000_000,
            "pool_bytes": 60_000_000_000,
            "bytes_in_use": 20_000_000_000,
            "largest_free_block_bytes": 12_000_000_000,
        }
        fake_rocm_dev = SimpleNamespace(
            platform="gpu",
            device_kind="AMD Instinct MI250X",
            memory_stats=lambda: dict(bfc_stats),
        )
        monkeypatch.setattr(memory, "_leg", lambda: fake_rocm_leg)
        monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [fake_rocm_dev])
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "bfc")
        memory.resolve(total=68.7e9, agree=lambda x: x)
        assert memory.room(bucketed=False) == 12_000_000_000

        # When unfragmented (lfb = 40 GB > budget - in_use), room() stays budget - in_use.
        bfc_stats["largest_free_block_bytes"] = 40_000_000_000
        expected_unfrag = int(round(memory.run()["budget"] - 20_000_000_000))
        assert abs(memory.room(bucketed=False) - expected_unfrag) <= 2

        # ROCm JAX 0.9.1 PJRT BFC reports largest_free_block_bytes=0 even when
        # pool_bytes >> bytes_in_use; room() must NOT collapse to 0.
        bfc_stats["largest_free_block_bytes"] = 0
        assert abs(memory.room(bucketed=False) - expected_unfrag) <= 2

        # Missing pool_bytes must also skip the BFC cap (never fabricate unmapped=0).
        bfc_stats["pool_bytes"] = 0
        bfc_stats["largest_free_block_bytes"] = 1024
        assert abs(memory.room(bucketed=False) - expected_unfrag) <= 2
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)


# ---------------------------------------------------------------------------
# 3. runtime.aot_memory.compiled_peak_summary
# ---------------------------------------------------------------------------


def test_compiled_peak_summary_structure_and_exact_arithmetic():
    from runtime.aot_memory import compiled_new_bytes, compiled_peak_summary

    @jax.jit
    def f(x, y):
        return jnp.dot(x, y) + x

    sds = jax.ShapeDtypeStruct((32, 32), jnp.complex128)
    compiled = f.lower(sds, sds).compile()
    extra = 4096
    s = compiled_peak_summary(compiled, name="dot_plus_x", extra=extra)
    required = {
        "name", "temp_bytes", "argument_bytes", "output_bytes",
        "alias_bytes", "new_bytes", "total_bytes", "fft_scratch_bytes", "extra_bytes",
    }
    assert set(s) == required
    assert s["name"] == "dot_plus_x"
    assert s["extra_bytes"] == extra
    assert s["new_bytes"] == compiled_new_bytes(compiled, extra=extra)
    assert s["total_bytes"] == (
        s["temp_bytes"] + s["argument_bytes"] + s["output_bytes"]
        - s["alias_bytes"] + s["fft_scratch_bytes"] + extra
    )


