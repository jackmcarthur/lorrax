"""Wave 9 Lane 4 verification suite: distrib_la unification, CholQR2 everywhere, and docs sync.

Covers:
1. Unified analytic byte model & routing (``analytic_op_bytes``, ``decide_route``) across
   CUDA, ROCm, and CPU with zero hardcoded matrix-size thresholds, deletion of dead
   ``_EIGH_SECONDS`` / ``_eigh_seconds``, and unified ``Plan.routing_decisions()`` ledger.
2. Clean top-level ``distrib_la`` public exports for all Wave 6/7/8/9 symbols.
3. Shared ``batched_chol_qr2`` / ``distributed_chol_qr2`` wiring across
   ``LocalSubspacePlan.qr``, ``CpuSubspacePlan.qr``, ``XlaSubspacePlan.qr``,
   ``DistributedSubspacePlan.qr``, ``gw.response_pencil``, ``solvers.pseudobands``,
   and ``solvers.pseudobands_v2`` (well-conditioned + rank-deficient fallback parity <= 1e-12,
   orthonormality <= 1e-13, and Cholesky/TRSM HLO emission check).
4. Post-Waves-1-9 ``docs/`` synchronization checks (zero stale references to deleted
   tables/files/symbols and presence of synced architecture facts).

Runs cleanly on CPU with 4 virtual devices:
    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4" \
      pytest -q tests/test_w9_distrib_la_unify.py
"""
from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from unittest.mock import patch

import runtime  # noqa: F401 -- must precede numpy/jax per test_runtime_first

if (int(os.environ.get("SLURM_NTASKS", "1")) > 1
        or int(os.environ.get("PMI_SIZE", "1")) > 1):
    runtime.initialize_communicator_stack()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mesh():
    if len(jax.devices()) < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _place(mesh, arr, spec):
    from common.collectives import device_put_process_local
    return device_put_process_local(arr, NamedSharding(mesh, spec))


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _hlo_text(fn, *args) -> str:
    return jax.jit(fn).lower(*args).as_text()


# ---------------------------------------------------------------------------
# 1. Unified byte model, routing parity across CUDA/ROCm/CPU, & ledger
# ---------------------------------------------------------------------------

def test_dead_eigh_seconds_deleted():
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")
    assert not hasattr(pm, "_EIGH_SECONDS")
    assert not hasattr(pm, "_eigh_seconds")
    assert not hasattr(distrib_la, "_EIGH_SECONDS")
    assert not hasattr(distrib_la, "_eigh_seconds")


def test_unified_analytic_op_bytes_single_source_of_truth():
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")
    od = importlib.import_module("distrib_la._one_device")
    res = importlib.import_module("distrib_la.resolve")

    # Closed-form identities across ops, dtypes, and RHS widths
    for dt, item in ((np.float64, 8), (np.complex128, 16)):
        n = 512
        assert distrib_la.analytic_op_bytes("eigh", n, dt) == 8 * n * n * item
        assert distrib_la.analytic_op_bytes("eigh", n, itemsize=item) == 8 * n * n * item
        assert distrib_la.analytic_op_bytes("normal_eigh", n, dt) == 8 * n * n * item
        assert distrib_la.analytic_op_bytes("checked_eigh", n, dt) == 8 * n * n * item
        assert distrib_la.analytic_op_bytes("solve_lu", n, dt) == 5 * n * n * item
        assert distrib_la.analytic_op_bytes("solve_lu", n, dt, width=64) == (3 * n * n + 2 * n * 64) * item
        assert distrib_la.analytic_op_bytes("cholesky", n, dt) == 4 * n * n * item

        # Single-matrix wrappers delegate identically
        for op in ("eigh", "solve_lu", "cholesky"):
            assert distrib_la.analytic_single_matrix_bytes(op, n, dt) == distrib_la.analytic_op_bytes(op, n, dt)
        for op in ("eigh", "solve_lu"):
            assert od.one_device_bytes(op, n, item) == distrib_la.analytic_op_bytes(op, n, itemsize=item)
        with pytest.raises(ValueError, match="one_device_bytes"):
            od.one_device_bytes("cholesky", n, item)

        # Stack pricing with include_face=True agrees with _stack_bytes
        mesh_2x2 = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
        for b, rounds in ((1, 1), (16, 1), (16, 2), (32, 4)):
            share = max(1, -(-(-(-b // rounds)) // 4))
            expected = share * 8 * n * n * item + -(-(b * n * n * item) // 4)
            got = distrib_la.analytic_op_bytes(
                "eigh", n, dt, nb=b, ranks=4, rounds=rounds, include_face=True,
            )
            assert got == expected
            assert pm._stack_bytes("eigh", mesh_2x2, b, n, dt, rounds) == expected

    # resolve.one_device_max_n matches analytic_op_bytes invertibility on room legs
    room = 4 << 30  # 4 GiB
    for op, plat in (("eigh", "CUDA"), ("solve_lu", "CUDA"), ("solve_lu", "ROCM")):
        max_n = res.one_device_max_n(op, plat, room)
        assert max_n is not None and max_n > 0
        assert distrib_la.analytic_op_bytes(op, max_n, itemsize=16) <= room
        assert distrib_la.analytic_op_bytes(op, max_n + 1, itemsize=16) > room


def test_decide_route_uniform_across_cuda_rocm_cpu(mesh):
    import distrib_la
    pm = importlib.import_module("distrib_la.plan")

    gib = 1 << 30
    cases = [
        # (op, nb, n, dtype, room, whole_mesh_available)
        ("eigh", 1, 512, np.complex128, 16 * gib, True),      # small single -> local-batch (32 MiB <= 3 GiB)
        ("eigh", 1, 8192, np.complex128, 32 * gib, True),     # large single (8 GiB > 3 GiB) -> distributed-face
        ("eigh", 1, 8192, np.complex128, 32 * gib, False),    # large single, no dist -> local-batch fallback
        ("eigh", 1, 8192, np.complex128, 2 * gib, True),      # single over room -> distributed-face
        ("eigh", 16, 4096, np.complex128, 16 * gib, True),    # batched -> local-batch (4 per rank = 8 GiB + face)
        ("eigh", 16, 4096, np.complex128, 4 * gib, True),     # batched tight -> multi-round local-batch
        ("eigh", 16, 8192, np.complex128, 4 * gib, True),     # batched even 1 matrix > room -> distributed-face
        ("solve_lu", 1, 1024, np.complex128, 8 * gib, True),  # small LU -> local-batch
        ("solve_lu", 1, 8192, np.complex128, 32 * gib, True), # large single LU (5 GiB > 3 GiB) -> distributed-face
        ("solve_lu", 8, 4096, np.complex128, 16 * gib, True), # batched LU -> local-batch
        ("eigh", 4, 2048, np.float64, 8 * gib, True),         # float64 batched -> local-batch
    ]

    for op, nb, n, dtype, room, whole_ok in cases:
        per_plat = {}
        for plat in ("CUDA", "ROCM", "cpu"):
            with patch.object(pm, "mesh_platform", return_value=plat):
                dec = distrib_la.decide_route(
                    op, nb=nb, n=n, dtype=dtype, mesh=mesh, room=room,
                    whole_mesh_available=whole_ok,
                )
            # Compare routing fields independent of platform label
            per_plat[plat] = (dec.route, dec.local_batch, dec.rounds, dec.per_rank, dec.workspace_bytes)
        # Zero platform drift: CUDA == ROCM == cpu
        assert per_plat["CUDA"] == per_plat["ROCM"] == per_plat["cpu"], (
            f"platform drift for {(op, nb, n, dtype, room, whole_ok)}: {per_plat}"
        )

    # Specific behavioural invariants
    small_single = distrib_la.decide_route("eigh", nb=1, n=512, dtype=np.complex128, mesh=mesh, room=16 * gib)
    assert small_single.route == "local-batch" and small_single.local_batch and small_single.rounds == 1

    large_single = distrib_la.decide_route("eigh", nb=1, n=8192, dtype=np.complex128, mesh=mesh, room=32 * gib)
    assert large_single.route == "distributed-face" and not large_single.local_batch
    assert "3.0 GiB" in large_single.reason or "single" in large_single.reason

    large_batched = distrib_la.decide_route("eigh", nb=16, n=4096, dtype=np.complex128, mesh=mesh, room=16 * gib)
    assert large_batched.route == "local-batch" and large_batched.local_batch and large_batched.rounds >= 1

    over_room = distrib_la.decide_route("eigh", nb=16, n=8192, dtype=np.complex128, mesh=mesh, room=4 * gib)
    assert over_room.route == "distributed-face" and not over_room.local_batch

    # Verify place() and Plan.admits_local_batch() match decide_route()
    with patch.object(pm, "mesh_platform", return_value="CUDA"):
        plan_auto = distrib_la.plan("eigh", mesh, n=512, backend="auto", budget_bytes=16 * gib)
        ws_512 = distrib_la.analytic_op_bytes("eigh", 512, np.complex128)
        admitted, _ = plan_auto.admits_local_batch(ws_512, nb=1, n=512, dtype=np.complex128)
        assert admitted is True
        placed = pm.place("eigh", mesh, 1, 512, np.complex128, 16 * gib, "cusolvermp",
                          lambda: plan_auto.mesh_bytes("eigh", 1, 512, np.complex128, "first"), "first")
        assert placed.route == "batch_reshard" and placed.rounds == 1


def test_unified_routing_ledger_records_resolve_and_plan(mesh):
    import distrib_la
    from distrib_la import Plan

    Plan.reset_routing_decisions()
    assert Plan.routing_decisions() == []
    assert distrib_la.routing_decisions() == []

    gib = 1 << 30
    # 1) Size-route decision recorded from resolve._size_route on CUDA room leg
    res = importlib.import_module("distrib_la.resolve")
    with patch.object(res, "mesh_platform", return_value="CUDA"):
        chosen = res._size_route("eigh", mesh, 512, 16 * gib)
    assert chosen == distrib_la.ONE_DEVICE

    # 2) Stack-route decision recorded from Plan.stack_route
    p = distrib_la.plan("eigh", mesh, n=512, backend="auto", budget_bytes=16 * gib)
    sr = p.stack_route((4, 512, 512), np.complex128, op="eigh", traced=False)
    assert sr.route == "batch_reshard"

    # 3) Explicit decide_route(..., record=True) also lands in the same unified ledger
    dec = distrib_la.decide_route(
        "solve_lu", nb=1, n=8192, dtype=np.complex128, mesh=mesh, room=32 * gib,
        stage="test.lu", record=True,
    )
    assert dec.route == "distributed-face"

    decisions = Plan.routing_decisions()
    assert decisions == distrib_la.routing_decisions()
    assert len(decisions) >= 3
    ops = {d.op for d in decisions}
    routes = {d.route for d in decisions}
    assert {"eigh", "solve_lu"}.issubset(ops)
    assert "local-batch" in routes and "distributed-face" in routes
    for d in decisions:
        assert isinstance(d, distrib_la.RoutingDecision)
        assert d.shape and d.reason

    Plan.reset_routing_decisions()
    assert Plan.routing_decisions() == []


# ---------------------------------------------------------------------------
# 2. Public top-level exports from distrib_la
# ---------------------------------------------------------------------------

def test_distrib_la_public_exports():
    import distrib_la

    required_exports = [
        "chol_qr2",
        "batched_chol_qr2",
        "batched_gram_right_svd",
        "batched_hermitian_subspace_eigh",
        "distributed_chol_qr2",
        "analytic_op_bytes",
        "analytic_single_matrix_bytes",
        "decide_route",
        "RouteDecision",
        "RoutingDecision",
        "ANALYTIC_TILE_BYTES",
        "SINGLE_MATRIX_DISTRIBUTE_BYTES",
        "BATCH_EIGH_TILES",
        "ONE_DEVICE_LU_TILES",
        "CHOLESKY_LOCAL_TILES",
        "record_routing_decision",
        "routing_decisions",
        "reset_routing_decisions",
        "NATIVE2D",
        "ONE_DEVICE",
        "one_device_max_n",
        "one_device_round_n",
        "size_route_note",
    ]
    all_set = set(distrib_la.__all__)
    for sym in required_exports:
        assert sym in all_set, f"{sym!r} missing from distrib_la.__all__"
        assert hasattr(distrib_la, sym), f"{sym!r} not importable from distrib_la"

    assert distrib_la.chol_qr2 is distrib_la.batched_chol_qr2
    assert distrib_la.SINGLE_MATRIX_DISTRIBUTE_BYTES == (3 * distrib_la.ANALYTIC_TILE_BYTES) // 2


# ---------------------------------------------------------------------------
# 3. Shared CholQR2 wiring everywhere
# ---------------------------------------------------------------------------

def _make_row_blocks(rng: np.random.Generator, k: int, dim: int):
    """Build well-conditioned, ill-conditioned, rank-deficient, and zero row blocks (k, dim)."""
    # Well-conditioned complex128
    well = rng.standard_normal((k, dim)) + 1j * rng.standard_normal((k, dim))
    # Ill-conditioned (kappa ~ 1e11) -> triggers fallback cleanly
    u, _, vh = np.linalg.svd(well, full_matrices=False)
    s_ill = np.geomspace(1.0, 1e-11, k)
    ill = (u * s_ill) @ vh
    # Rank-deficient (last two rows linear combinations of earlier rows)
    rankdef = well.copy()
    rankdef[-1] = 0.5 * rankdef[0] - 0.3j * rankdef[1]
    rankdef[-2] = 0.0
    # Exact zero block
    zeros = np.zeros((k, dim), dtype=np.complex128)
    return {"well": well, "ill": ill, "rankdef": rankdef, "zero": zeros}


def test_subspace_plans_cholqr2_parity_and_hlo(mesh):
    sub_mod = importlib.import_module("distrib_la.subspace")
    act_mod = importlib.import_module("distrib_la.active_subspace")

    rng = np.random.default_rng(20261204)
    k, dim = 6, 64
    blocks = _make_row_blocks(rng, k, dim)

    # Construct all 3 local plan classes (LocalSubspacePlan stubbed for QR-only check)
    local_plan = act_mod.LocalSubspacePlan(capacity=16, n_eig=4, lwork=0, max_block_size=k)
    cpu_plan = sub_mod.CpuSubspacePlan(capacity=16, n_eig=4, max_block_size=k)
    xla_plan = sub_mod.XlaSubspacePlan(capacity=16, n_eig=4, max_block_size=k)

    for plan in (local_plan, cpu_plan, xla_plan):
        # Verify lowered StableHLO emits Cholesky (potrf) + triangular_solve (CholQR2 fast path)
        hlo = _hlo_text(plan.qr, jnp.asarray(blocks["well"])).lower()
        assert ("potrf" in hlo or "cholesky" in hlo) and (
            "triangular_solve" in hlo or "triangular-solve" in hlo or "trsm" in hlo
        ), f"{type(plan).__name__}.qr did not lower CholQR2"

        for label, P_np in blocks.items():
            P_j = jnp.asarray(P_np)
            q, r = jax.jit(plan.qr)(P_j)
            q_np, r_np = np.asarray(q), np.asarray(r)
            assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(r_np))

            # Reference via exact jnp.linalg.qr on P^T
            q_ref, r_ref = jnp.linalg.qr(P_j.T, mode="reduced")
            q_ref_np = np.asarray(q_ref.T)

            # Reconstruction: P^T = Q_col R -> P = R^T Q_row
            rec_err = np.linalg.norm(r_np.T @ q_np - P_np) / max(np.linalg.norm(P_np), 1.0)
            assert rec_err <= 1e-12, f"{type(plan).__name__} {label} rec_err={rec_err}"

            if label in ("well", "ill"):
                # Orthonormality of rows: Q Q^H = I
                ortho_err = np.linalg.norm(q_np @ q_np.conj().T - np.eye(k))
                assert ortho_err <= 1e-13, f"{type(plan).__name__} {label} ortho_err={ortho_err}"
                # Subspace projector parity on column space of P^T:
                # Q_col = q_np.T satisfies Q_col^H Q_col = I; projector is Q_col Q_col^H = q_np.T @ q_np.conj()
                proj_err = np.linalg.norm(
                    q_np.T @ q_np.conj() - q_ref_np.T @ q_ref_np.conj()
                )
                assert proj_err <= 1e-12, f"{type(plan).__name__} {label} proj_err={proj_err}"
            elif label == "rankdef":
                # Projector onto the exact column space of P^T must match:
                # Q_col = q_np.T -> projector is Q_col Q_col^H = q_np.T @ q_np.conj()
                u_p, s_p, _ = np.linalg.svd(P_np.T, full_matrices=False)
                r_eff = int(np.sum(s_p > 1e-10 * s_p[0]))
                proj_exact = u_p[:, :r_eff] @ u_p[:, :r_eff].conj().T
                proj_q = q_np.T @ q_np.conj()
                # P^T lies completely in span(Q_col) -> (I - Q_col Q_col^H) P^T == 0
                span_err = np.linalg.norm((np.eye(dim) - proj_q) @ P_np.T) / np.linalg.norm(P_np)
                assert span_err <= 1e-12, f"{type(plan).__name__} {label} span_err={span_err}"
                # Exact range of P^T is contained in span(Q_col)
                assert np.linalg.norm((np.eye(dim) - proj_q) @ proj_exact) <= 1e-12

    # DistributedSubspacePlan.qr on 2x2 CPU mesh
    sharding = NamedSharding(mesh, P(None, ("x", "y")))
    dist_plan = sub_mod.DistributedSubspacePlan(
        local=cpu_plan, vector_sharding=sharding,
    )
    for label, P_np in blocks.items():
        P_d = _place(mesh, P_np, P(None, ("x", "y")))
        q_d, r_d = dist_plan.qr(P_d)
        q_np = _gather(q_d)
        r_np = _gather(r_d)
        rec_err = np.linalg.norm(r_np.T @ q_np - P_np) / max(np.linalg.norm(P_np), 1.0)
        assert rec_err <= 1e-12, f"DistributedSubspacePlan {label} rec_err={rec_err}"
        if label in ("well", "ill"):
            ortho_err = np.linalg.norm(q_np @ q_np.conj().T - np.eye(k))
            assert ortho_err <= 1e-13, f"DistributedSubspacePlan {label} ortho_err={ortho_err}"


def _pencil_ref_qr(zps, columns, padding, step, *, size, rank):
    """Exact jnp.linalg.qr reference for gw.response_pencil._pencil."""
    from distrib_la import eigh_local
    rows = jnp.arange(size, dtype=jnp.float64)[:, None]
    base = -padding + (rows + columns[None, :].astype(jnp.float64)) * step
    block = 1.0 / (base[None] - zps[:, None, None])
    scale = 1.0 / jnp.sqrt(jnp.sum(jnp.real(block * jnp.conj(block)), axis=(1, 2)))
    shifted = jnp.swapaxes(scale[:, None, None] / (base[None] + step - zps[:, None, None]), 0, 1)
    hh = jnp.conj(jnp.swapaxes(scale[:, None, None] * block, 1, 2)).reshape(-1, size)
    q, r = jnp.linalg.qr(hh, mode="reduced")
    a = jnp.conj(r.T)
    k = a.shape[1]
    dilation = jnp.zeros((size + k, size + k), a.dtype)
    dilation = dilation.at[:size, size:].set(a).at[size:, :size].set(jnp.conj(a.T))
    w, v = eigh_local(dilation)
    top = np.sqrt(2.0) * v[:, ::-1][:, :rank]
    return w[::-1][:rank], jnp.conj(top[:size].T) @ (shifted.reshape(size, -1) @ q) @ top[size:]


def test_response_pencil_cholqr2_parity_and_hlo():
    from gw import response_pencil as rp

    # Well-conditioned distinct complex poles AND rank-deficient duplicate poles
    size, rank = 12, 8
    columns = jnp.arange(10, dtype=jnp.int32)
    padding, step = 1.5, 0.25

    zps_well = jnp.asarray([
        0.4 + 0.35j, -0.7 + 0.55j, 1.3 + 0.25j, -1.9 + 0.8j,
    ], dtype=jnp.complex128)
    zps_rankdef = jnp.asarray([
        0.4 + 0.35j, 0.4 + 0.35j, 0.4 + 0.35j, -0.7 + 0.55j,
    ], dtype=jnp.complex128)

    # Check lowered StableHLO emits Cholesky (potrf) + TRSM (CholQR2)
    hlo = _hlo_text(
        lambda z, c: rp._pencil(z, c, padding, step, size=size, rank=rank),
        zps_well, columns,
    ).lower()
    assert ("potrf" in hlo or "cholesky" in hlo) and (
        "triangular_solve" in hlo or "triangular-solve" in hlo or "trsm" in hlo
    )

    for label, zps in (("well", zps_well), ("rankdef", zps_rankdef)):
        s_got, sh_got = jax.jit(
            lambda z, c: rp._pencil(z, c, padding, step, size=size, rank=rank)
        )(zps, columns)
        s_ref, sh_ref = jax.jit(
            lambda z, c: _pencil_ref_qr(z, c, padding, step, size=size, rank=rank)
        )(zps, columns)
        s_got_np, s_ref_np = np.asarray(s_got), np.asarray(s_ref)
        assert np.all(np.isfinite(s_got_np)) and np.all(np.isfinite(np.asarray(sh_got)))
        s_err = np.linalg.norm(s_got_np - s_ref_np) / max(np.linalg.norm(s_ref_np), 1.0)
        assert s_err <= 1e-12, f"_pencil {label} singular value err={s_err}"

        # Compare eigenvalues of the projected shift on the non-degenerate active subspace
        keep = s_ref_np > 1e-8 * s_ref_np[0]
        r_eff = int(np.sum(keep))
        if r_eff > 0:
            ev_got = np.sort_complex(np.linalg.eigvals(np.asarray(sh_got)[:r_eff, :r_eff]))
            ev_ref = np.sort_complex(np.linalg.eigvals(np.asarray(sh_ref)[:r_eff, :r_eff]))
            ev_err = np.linalg.norm(ev_got - ev_ref) / max(np.linalg.norm(ev_ref), 1.0)
            assert ev_err <= 1e-11, f"_pencil {label} shift eig err={ev_err}"

        # Also test _pencil_bucketed against _pencil_ref_qr (padded columns -> zero rows in hh -> fallback!)
        n_poles = zps.shape[0]
        n_cols = columns.shape[0]
        m_live = n_poles * n_cols
        size_buck = 16
        m_buck = 48
        zp_flat = np.zeros(m_buck, dtype=np.complex128)
        col_flat = np.zeros(m_buck, dtype=np.float64)
        pole_id = np.zeros(m_buck, dtype=np.int32)
        live_col = np.zeros(m_buck, dtype=bool)
        idx = 0
        for p_i in range(n_poles):
            for c_i in range(n_cols):
                zp_flat[idx] = np.asarray(zps)[p_i]
                col_flat[idx] = float(np.asarray(columns)[c_i])
                pole_id[idx] = p_i
                live_col[idx] = True
                idx += 1
        s_b, sh_b = jax.jit(
            lambda zf, cf, pid, lc: rp._pencil_bucketed(
                zf, cf, pid, lc, size, padding, step,
                size_buck=size_buck, m_buck=m_buck, max_rank=rank,
            )
        )(jnp.asarray(zp_flat), jnp.asarray(col_flat), jnp.asarray(pole_id), jnp.asarray(live_col))
        s_b_np = np.asarray(s_b)
        assert np.all(np.isfinite(s_b_np)) and np.all(np.isfinite(np.asarray(sh_b)))
        sb_err = np.linalg.norm(s_b_np - s_ref_np) / max(np.linalg.norm(s_ref_np), 1.0)
        assert sb_err <= 1e-12, f"_pencil_bucketed {label} singular value err={sb_err}"


def test_pseudobands_and_v2_cholqr2_parity():
    from solvers import pseudobands as pb1
    from solvers import pseudobands_v2 as pb2

    rng = np.random.default_rng(20261205)
    dim, k, n_det = 48, 6, 4
    # Build random Hermitian matrix H
    A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    H_np = 0.5 * (A + A.conj().T)
    H_j = jnp.asarray(H_np)
    apply_H = lambda X: X @ H_j.T  # X is (k, dim) -> (H X^T)^T = X H^T

    # Orthonormal deterministic manifold Phi_det (n_det, dim)
    evals_H, evecs_H = np.linalg.eigh(H_np)
    Phi_det = jnp.asarray(evecs_H[:, :n_det].T)  # (n_det, dim), rows orthonormal

    blocks = _make_row_blocks(rng, k, dim)

    def _ref_galerkin_ritz(Y_j, Phi_d, Q_prev):
        if Phi_d is not None and Phi_d.shape[0] > 0:
            ov = jnp.einsum("nd,kd->nk", jnp.conj(Phi_d), Y_j)
            Y_j = Y_j - jnp.einsum("nk,nd->kd", ov, Phi_d)
        if Q_prev is not None and Q_prev.shape[0] > 0:
            ov = jnp.einsum("nd,kd->nk", jnp.conj(Q_prev), Y_j)
            Y_j = Y_j - jnp.einsum("nk,nd->kd", ov, Q_prev)
        Q, _ = jnp.linalg.qr(Y_j.T, mode="reduced")
        Q = Q.T
        HQ = apply_H(Q)
        H_proj = jnp.einsum("kd,ld->kl", jnp.conj(Q), HQ)
        H_proj = 0.5 * (H_proj + H_proj.conj().T)
        theta, S = jnp.linalg.eigh(H_proj)
        Xi = jnp.einsum("kl,kd->ld", S.T, Q)
        return Xi, theta, Q

    # Check lowered StableHLO emits Cholesky (potrf) + TRSM in both v1 and v2
    hlo_v1 = _hlo_text(lambda y: pb1._galerkin_ritz(apply_H, y, Phi_det, None), jnp.asarray(blocks["well"])).lower()
    hlo_v2 = _hlo_text(lambda y: pb2._galerkin_ritz_cj(apply_H, y, Phi_det), jnp.asarray(blocks["well"])).lower()
    assert ("potrf" in hlo_v1 or "cholesky" in hlo_v1) and (
        "triangular_solve" in hlo_v1 or "triangular-solve" in hlo_v1 or "trsm" in hlo_v1
    )
    assert ("potrf" in hlo_v2 or "cholesky" in hlo_v2) and (
        "triangular_solve" in hlo_v2 or "triangular-solve" in hlo_v2 or "trsm" in hlo_v2
    )

    for label in ("well", "ill", "rankdef"):
        Y_j = jnp.asarray(blocks[label])
        Xi_ref, theta_ref, Q_ref = _ref_galerkin_ritz(Y_j, Phi_det, None)

        # v1 _galerkin_ritz
        Xi_1, theta_1, Q_1 = pb1._galerkin_ritz(apply_H, Y_j, Phi_det, None)
        # v2 _galerkin_ritz_cj
        Xi_2, theta_2 = pb2._galerkin_ritz_cj(apply_H, Y_j, Phi_det)

        for name, Xi, theta, Q in (
            ("pseudobands._galerkin_ritz", Xi_1, theta_1, Q_1),
            ("pseudobands_v2._galerkin_ritz_cj", Xi_2, theta_2, None),
        ):
            Xi_np, th_np = np.asarray(Xi), np.asarray(theta)
            th_ref_np = np.asarray(theta_ref)
            assert np.all(np.isfinite(Xi_np)) and np.all(np.isfinite(th_np))
            if label in ("well", "ill"):
                assert np.linalg.norm(Xi_np @ Xi_np.conj().T - np.eye(k)) <= 1e-13, f"{name} {label} Xi not orthonormal"
                if Q is not None:
                    Q_np = np.asarray(Q)
                    assert np.linalg.norm(Q_np @ Q_np.conj().T - np.eye(k)) <= 1e-13
                th_err = np.linalg.norm(th_np - th_ref_np) / max(np.linalg.norm(th_ref_np), 1.0)
                assert th_err <= 1e-12, f"{name} {label} theta err={th_err}"
                # Subspace projector parity
                Xi_ref_np = np.asarray(Xi_ref)
                proj_err = np.linalg.norm(
                    Xi_np.conj().T @ Xi_np - Xi_ref_np.conj().T @ Xi_ref_np
                )
                assert proj_err <= 1e-12, f"{name} {label} proj_err={proj_err}"
            else:
                # Rank-deficient triggers automatic exact jnp.linalg.qr fallback:
                # must match exact reference theta and orthonormal Ritz projector to <= 1e-12
                assert np.linalg.norm(Xi_np @ Xi_np.conj().T - np.eye(k)) <= 1e-13
                th_err = np.linalg.norm(th_np - th_ref_np) / max(np.linalg.norm(th_ref_np), 1.0)
                assert th_err <= 1e-12, f"{name} {label} theta err={th_err}"
                Xi_ref_np = np.asarray(Xi_ref)
                proj_err = np.linalg.norm(
                    Xi_np.T @ Xi_np.conj() - Xi_ref_np.T @ Xi_ref_np.conj()
                )
                assert proj_err <= 1e-12, f"{name} {label} proj_err={proj_err}"

    # Also test pseudobands_v2._galerkin_ritz_dav for n > k (CholQR2 path) and n <= k
    n_win = 14
    Phi_win = evecs_H[:, n_det:n_det + n_win].T.copy()  # (n_win, dim), orthonormal
    E_win = evals_H[n_det:n_det + n_win].copy()
    key = jax.random.PRNGKey(42)
    Xi_dav, th_dav = pb2._galerkin_ritz_dav(Phi_win, E_win, k, key)
    assert np.all(np.isfinite(Xi_dav)) and np.all(np.isfinite(th_dav))
    assert np.linalg.norm(Xi_dav @ Xi_dav.conj().T - np.eye(k)) <= 1e-13
    # Independent reference with exact jnp.linalg.qr
    phases = jax.random.uniform(key, (n_win, k), minval=0.0, maxval=2.0 * np.pi)
    R_ref = jnp.exp(1j * phases)
    Phi_j = jnp.asarray(Phi_win, dtype=jnp.complex128)
    Z_ref = jnp.einsum("nd,na->ad", Phi_j, R_ref)
    Q_ref, _ = jnp.linalg.qr(Z_ref.T, mode="reduced")
    Q_ref = Q_ref.T
    ov_ref = jnp.einsum("nd,kd->nk", jnp.conj(Phi_j), Q_ref)
    H_proj_ref = jnp.einsum("nk,n,nl->kl", jnp.conj(ov_ref), jnp.asarray(E_win), ov_ref)
    H_proj_ref = 0.5 * (H_proj_ref + H_proj_ref.conj().T)
    th_dav_ref, _ = np.linalg.eigh(np.asarray(H_proj_ref))
    assert np.linalg.norm(th_dav - th_dav_ref) / max(np.linalg.norm(th_dav_ref), 1.0) <= 1e-12

    # n <= k edge case
    Xi_small, th_small = pb2._galerkin_ritz_dav(Phi_win[:3], E_win[:3], k, key)
    assert Xi_small.shape == (k, dim) and np.allclose(th_small[:3], E_win[:3])


# ---------------------------------------------------------------------------
# 4. Documentation synchronization hygiene (NEVER touches manual/)
# ---------------------------------------------------------------------------

def test_docs_synced_zero_stale_references():
    updated_docs = [
        "docs/architecture/ffi_layout.md",
        "docs/architecture/kconv.md",
        "docs/architecture/rocm_leg.md",
        "docs/architecture/tangential_model.md",
        "docs/architecture/bispinor_tangential_w.md",
        "docs/theory/tangential-w-model.md",
        "docs/architecture/four_current_wiring.md",
        "docs/architecture/dense_linear_algebra.md",
        "docs/services/distrib_la/backends.md",
        "docs/services/distrib_la/api.md",
        "docs/services/distrib_la/subspace.md",
        "docs/architecture/memory-model.md",
        "docs/architecture/zeta_fit_mubatch.md",
        "docs/services/minimax.md",
        "docs/index.md",
        "docs/codebase.md",
        "docs/dev/QUALITY_PATTERNS.md",
        "docs/environment/overview.md",
        "docs/architecture/compilation.md",
        "docs/architecture/bse.md",
    ]

    forbidden_patterns = [
        r"_EIGH_SECONDS",
        r"_eigh_seconds",
        r"1\.8\s*n\b",
        r"1\.8\\,N_\\mu",
        r"1\.8\\,n_S",
        r"host_tile_store\.py",
        r"read_bgw_vcoul\.py",
        r"_fold_photon_q0_response",
        r"LRX_KBOX_DIRECT_DFT",
        r"\bcontour\.py\b",
        r"\bfit_damped_reciprocal\b",
        r"\bresponse_bank_rule\b",
        r"\bpositive_reciprocal\b",
        r"\bodd_reciprocal\b",
        r"jnp\.linalg\.qr",
    ]
    combined = re.compile("|".join(forbidden_patterns))

    for rel in updated_docs:
        text = (REPO / rel).read_text(encoding="utf-8")
        m = combined.search(text)
        assert m is None, f"stale reference {m.group(0)!r} found in {rel}"

    # Positive checks that post-Wave-1-9 features are accurately documented
    assert "lorrax_lg_project" in (REPO / "docs/architecture/ffi_layout.md").read_text()
    assert "LRX_DMMA_STAGES" in (REPO / "docs/architecture/ffi_layout.md").read_text()
    assert "PinnedBufSettler" in (REPO / "docs/architecture/ffi_layout.md").read_text()
    assert "LRX_CONJ_CLOSE" in (REPO / "docs/architecture/kconv.md").read_text()
    assert "LRX_ACC_F64" in (REPO / "docs/architecture/kconv.md").read_text()
    assert "t_groups" in (REPO / "docs/architecture/kconv.md").read_text()
    assert "analytic_op_bytes" in (REPO / "docs/services/distrib_la/api.md").read_text()
    assert "decide_route" in (REPO / "docs/services/distrib_la/backends.md").read_text()
    assert "batched_chol_qr2" in (REPO / "docs/services/distrib_la/subspace.md").read_text()
    assert "_SUBSPACE_EIGH_MIN_N" in (REPO / "docs/architecture/tangential_model.md").read_text()
    assert "malloc_trim" in (REPO / "docs/architecture/memory-model.md").read_text()
    assert "MEMORY & ROUTING PLAN" in (REPO / "docs/architecture/memory-model.md").read_text()
    assert "test_no_raw_device_put.py" in (REPO / "docs/dev/QUALITY_PATTERNS.md").read_text()
