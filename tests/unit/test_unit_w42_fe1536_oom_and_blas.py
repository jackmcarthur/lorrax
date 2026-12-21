"""Wave-42 unit regressions: Frontier fe1536 Stage-4 OOM closure & SMT-aware BLAS cap.

Covers the 5 compounding root causes from live Frontier ``fe1536`` (N=2, P=16,
4x4 ROCM, budget=51.83 GB, n=4224, nq=13, ordered=True, side=47104, hvv=23552):

1. ``gw.tangential_screening._bank_residence`` spills scalar ``'face'`` banks
   to host RAM (never pinning ~9.5 GB/rank on GPU across Stages 3 & 4), while
   keeping ``'local'`` scalar banks and unchanged bispinor sector banks resident.
2. ``distrib_la.plan.Plan._whole_mesh_eigh_route`` routes large multi-matrix
   whole-mesh ``eigh`` stacks to ``ROUTE_SCAN`` (O(1) single-matrix scratch)
   while preserving ``ROUTE_BACKEND_BATCHED`` on small stacks and explicit
   ``_route=ROUTE_BACKEND_BATCHED`` parity overrides.
3. ``distrib_la.plan.Plan.mesh_bytes`` uses real ``elpa_threads()`` for BOTH
   ``float64`` and ``complex128`` (closing the -402.7 MB Frontier underprice at
   T=7) and distinguishes ``ROUTE_BACKEND_BATCHED`` vs ``ROUTE_SCAN`` bytes.
4. ``gw.tangential_execution.staged_scalar_bytes`` includes ``+ hvv * hvv`` in
   ``ordered=True`` stacks (live ``u`` during ``decoupled.keep``) without
   double-counting ``boundaries[0]``.
5. ``gw.tangential_execution.staged_face_batch_width`` prices every decoupled
   ``eigh`` boundary on its actual route (local vs whole mesh) and steps down
   ``width`` until BOTH GEMM stages and all ``eigh`` stacks fit below budget.
6. ``minimax.uniform_rule._blas_threads`` and ``gw.response_pencil._physical_blas_threads``
   count unique physical ``(physical_package_id, core_id)`` cores from
   ``os.sched_getaffinity(0)`` and divide unbound masks by local ranks (Frontier
   14 SMT / 7 physical -> 7; Perlmutter 16/32 -> 16; unbound 56/8 -> 7).
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


GB = 1_000_000_000
GIB = 1 << 30
MIB = 1 << 20


class _FakeDevice:
    def __init__(self, idx: int, platform: str = "gpu", kind: str = "AMD Instinct MI250X"):
        self.id = idx
        self.process_index = idx
        self.platform = platform
        self.device_kind = kind


class _FakeMesh:
    def __init__(self, px: int, py: int, *, platform: str = "gpu", kind: str = "AMD Instinct MI250X"):
        self.shape = {"x": int(px), "y": int(py)}
        self.axis_names = ("x", "y")
        self.size = int(px) * int(py)
        self.devices = np.array(
            [_FakeDevice(i, platform=platform, kind=kind) for i in range(self.size)],
            dtype=object,
        ).reshape(int(px), int(py))
        self.local_devices = [self.devices.flat[0]]


# ===========================================================================
# 1. _bank_residence: scalar 'face' constructor spills bank to host RAM
# ===========================================================================


def test_w42_bank_residence_spills_scalar_face_bank_to_host(tmp_path, monkeypatch):
    """fe1536 P=16: 9.5 GB scalar bank fits half-budget (25.9 GB) yet MUST spill on 'face'."""
    from gw import tangential_screening as tscr
    from lxkit import memory

    mesh16 = _FakeMesh(4, 4)
    budget = int(51.83 * GB)
    bank_bytes = int(9.5 * GB)  # 2 * R = 19.0 GB < 25.9 GB half-budget!

    reserves: list[tuple] = []
    accepted: dict = {}

    class _StubLedger:
        def __init__(self):
            self._accepted = accepted
            self.live_stages = ()

        def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank=0, concurrent_with=()):
            agg = int(resident_bytes_per_rank) + int(workspace_bytes_per_rank)
            for s in concurrent_with:
                agg += int(self._accepted.get(s, {}).get("aggregate_bytes_per_rank", 0))
            return {
                "available_device_bytes_per_rank": budget,
                "aggregate_bytes_per_rank": agg,
                "device_budget_status": "PASS" if agg <= budget else "FAIL",
            }

        def reserve(self, stage, *, resident_bytes_per_rank, workspace_bytes_per_rank=0, concurrent_with=()):
            row = self.preview(
                resident_bytes_per_rank=resident_bytes_per_rank,
                workspace_bytes_per_rank=workspace_bytes_per_rank,
                concurrent_with=concurrent_with,
            )
            self._accepted[stage] = row
            reserves.append((stage, resident_bytes_per_rank))
            return row

    meta = SimpleNamespace(
        tangential_capacity=_StubLedger(),
        tangential_recipe={},
        mu_basis=SimpleNamespace(n_canonical=4224, n_packed=4224),
    )
    sym = SimpleNamespace(trs_allowed=False, q_irr_full_idx=np.arange(13, dtype=np.int64))
    cfg = SimpleNamespace(backend=SimpleNamespace(), debug=SimpleNamespace(write_w=False))

    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: budget)

    with (
        patch("gw.tangential_directions.line_width_bounds", return_value={}),
        patch("file_io.tangential_store.tangential_bank_payload_bytes", return_value=bank_bytes),
        patch("common.gpu_utils.host_bytes_per_process", return_value=64 * GIB),
        patch("common.collectives.all_gather_processes", side_effect=lambda x: np.asarray([int(x)])),
        patch("gw.tangential_constructor.constructor_route", return_value=("face", {}, None, 0, ())),
    ):
        payload_face, rec_face = tscr._bank_residence(
            meta, cfg, mesh_xy=mesh16, sym=sym, root=tmp_path, label="fe1536_face", photon=None,
            host_budget_bytes=64 * GIB,
        )
        try:
            assert payload_face is not None
            assert rec_face["residence"] == "host", rec_face
            assert payload_face.memory_kind == "host"
            assert "face constructor spills bank to host" in rec_face["reason"]
            assert "stage" not in rec_face
            assert reserves == [], f"face bank spill must not reserve device ledger: {reserves}"
            assert accepted == {}, f"face bank spill leaked probe entry: {accepted}"
        finally:
            if payload_face is not None:
                payload_face.release()

    # Scalar 'local' constructor with a small bank still keeps device residence.
    with (
        patch("gw.tangential_directions.line_width_bounds", return_value={}),
        patch("file_io.tangential_store.tangential_bank_payload_bytes", return_value=16 * MIB),
        patch("gw.tangential_constructor.constructor_route", return_value=("local", {}, None, 0, ())),
    ):
        payload_loc, rec_loc = tscr._bank_residence(
            meta, cfg, mesh_xy=mesh16, sym=sym, root=tmp_path, label="small_local", photon=None,
        )
        try:
            assert payload_loc is not None
            assert rec_loc["residence"] == "device"
            assert payload_loc.memory_kind == "device"
            assert "stage" in rec_loc
        finally:
            if payload_loc is not None:
                payload_loc.release()

    # Bispinor sector bank (photon is not None) keeps existing execution == without rule.
    photon_stub = SimpleNamespace(packed_extent=64)
    with (
        patch("gw.tangential_directions.line_width_bounds", return_value={}),
        patch("file_io.tangential_store.tangential_bank_payload_bytes", return_value=16 * MIB),
        patch("gw.tangential_sectors.sector_execution", return_value=("face", [])),
    ):
        payload_sec, rec_sec = tscr._bank_residence(
            meta, cfg, mesh_xy=mesh16, sym=sym, root=tmp_path, label="sector_face",
            photon=photon_stub, mu_bases=(meta.mu_basis, meta.mu_basis),
        )
        try:
            assert payload_sec is not None
            assert rec_sec["residence"] == "device"
        finally:
            if payload_sec is not None:
                payload_sec.release()


# ===========================================================================
# 2. Plan._whole_mesh_eigh_route & Plan.mesh_bytes (ELPA + cuSOLVERMp)
# ===========================================================================


def test_w42_whole_mesh_eigh_route_and_mesh_bytes(monkeypatch):
    """Large multi-matrix whole-mesh eigh takes ROUTE_SCAN (O(1) scratch); real ELPA threads."""
    from distrib_la import _elpa
    pm = importlib.import_module("distrib_la.plan")

    mesh16 = _FakeMesh(4, 4)
    elpa_plan = pm.Plan(
        op="eigh", requested="elpa", backend="elpa", mesh=mesh16, n=23552,
        in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
    )
    mp_plan = pm.Plan(
        op="eigh", requested="cusolvermp", backend="cusolvermp", mesh=mesh16, n=23552,
        in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
    )

    # _IMPL contract preserved: batched_route stays ROUTE_BACKEND_BATCHED.
    assert pm._IMPL[("eigh", "elpa")]["many"] == "batched_distributed_eigh"
    assert pm._IMPL[("eigh", "cusolvermp")]["many"] == "batched_distributed_eigh"
    assert elpa_plan.batched_route == pm.ROUTE_BACKEND_BATCHED
    assert mp_plan.batched_route == pm.ROUTE_BACKEND_BATCHED

    # fe1536 hvv=23552, nb=7 on 4x4: tile=554.7 MB -> ELPA extra=9.98 GB > 128 MiB -> ROUTE_SCAN!
    assert elpa_plan._whole_mesh_eigh_route(7, 23552, np.complex128) == pm.ROUTE_SCAN
    assert elpa_plan.stack_route((7, 23552, 23552), np.complex128).route == pm.ROUTE_SCAN
    assert elpa_plan.route_for((7, 23552, 23552), np.complex128) == pm.ROUTE_SCAN
    # Small stack (4, 64, 64) stays on ROUTE_BACKEND_BATCHED.
    assert elpa_plan._whole_mesh_eigh_route(4, 64, np.complex128) == pm.ROUTE_BACKEND_BATCHED
    assert elpa_plan.stack_route((4, 64, 64), np.complex128).route == pm.ROUTE_BACKEND_BATCHED
    # Single-matrix stack (nb=1) stays on ROUTE_BACKEND_BATCHED.
    assert elpa_plan._whole_mesh_eigh_route(1, 23552, np.complex128) == pm.ROUTE_BACKEND_BATCHED

    # cuSOLVERMp: (7, 23552, 23552) extra=3.33 GB > 512 MiB -> ROUTE_SCAN; (4, 64, 64) -> batched.
    assert mp_plan._whole_mesh_eigh_route(7, 23552, np.complex128) == pm.ROUTE_SCAN
    assert mp_plan._whole_mesh_eigh_route(4, 64, np.complex128) == pm.ROUTE_BACKEND_BATCHED

    # Tight budget forces ROUTE_SCAN even on a moderate stack whose extra <= 128 MiB.
    monkeypatch.setattr(_elpa, "_AGREED_ELPA_THREADS", 7)
    small_batched_bytes = elpa_plan.mesh_bytes("eigh", 2, 2048, np.complex128)
    elpa_tight = pm.Plan(
        op="eigh", requested="elpa", backend="elpa", mesh=mesh16, n=2048,
        in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
        budget_bytes=small_batched_bytes - 1,
    )
    elpa_roomy = pm.Plan(
        op="eigh", requested="elpa", backend="elpa", mesh=mesh16, n=2048,
        in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
        budget_bytes=small_batched_bytes + (1 << 30),
    )
    assert elpa_tight._whole_mesh_eigh_route(2, 2048, np.complex128) == pm.ROUTE_SCAN
    assert elpa_roomy._whole_mesh_eigh_route(2, 2048, np.complex128) == pm.ROUTE_BACKEND_BATCHED

    # ELPA Plan.mesh_bytes uses real elpa_threads() (7) for complex128, closing the -402.7 MB gap!
    side, _ = _elpa.eigh_layout(23552, 4, np.complex128)
    vendor_t7 = _elpa.pool_bytes(side, 4, np.complex128) + _elpa.rocblas_bytes(
        side, 4, np.complex128, threads=7,
    )
    vendor_t1 = _elpa.pool_bytes(side, 4, np.complex128) + _elpa.rocblas_bytes(
        side, 4, np.complex128, threads=1,
    )
    assert vendor_t7 - vendor_t1 == 12 * (32 << 20)  # 384 MiB = 402.65 MB at T=7 vs T=1

    # nb=7, n=23552 -> ROUTE_SCAN pricing: face_out + 3*tile + evals + 32 MiB + vendor(T=7).
    nb, n = 7, 23552
    tile = -(-(n * n * 16) // 16)
    face_out = -(-(nb * n * n * 16) // 16)
    mb_scan = elpa_plan.mesh_bytes("eigh", nb, n, np.complex128)
    expected_scan = face_out + 3 * tile + nb * n * 8 + (32 << 20) + vendor_t7
    assert mb_scan == expected_scan
    # Compare with ROUTE_BACKEND_BATCHED (4*face_out): ROUTE_SCAN saves ~10 GB/rank!
    mb_batched = elpa_plan._mesh_bytes_for_route("eigh", nb, n, np.complex128, pm.ROUTE_BACKEND_BATCHED)
    assert mb_batched == 4 * face_out + nb * n * 8 + (32 << 20) + vendor_t7
    assert mb_batched - mb_scan == 3 * (nb - 1) * tile
    assert (mb_batched - mb_scan) > 9.9 * GB

    # Small ELPA stack (4, 64, 64) prices ROUTE_BACKEND_BATCHED (4*face_out).
    side_s, _ = _elpa.eigh_layout(64, 4, np.complex128)
    vendor_s = _elpa.pool_bytes(side_s, 4, np.complex128) + _elpa.rocblas_bytes(
        side_s, 4, np.complex128, threads=7,
    )
    fo_s = -(-(4 * 64 * 64 * 16) // 16)
    assert elpa_plan.mesh_bytes("eigh", 4, 64, np.complex128) == 4 * fo_s + 4 * 64 * 8 + (32 << 20) + vendor_s

    # cuSOLVERMp small stack prices ROUTE_BACKEND_BATCHED (2*face_out + 2*tile + vendor).
    with patch("distrib_la.workspace_bytes_per_rank", return_value=64 << 20):
        t_s = -(-(64 * 64 * 16) // 16)
        assert mp_plan.mesh_bytes("eigh", 4, 64, np.complex128) == (
            2 * fo_s + 2 * t_s + 4 * 64 * 8 + (32 << 20) + (64 << 20)
        )
        # Large cuSOLVERMp stack prices ROUTE_SCAN (face_out + 3*tile + vendor).
        assert mp_plan.mesh_bytes("eigh", nb, n, np.complex128) == (
            face_out + 3 * tile + nb * n * 8 + (32 << 20) + (64 << 20)
        )


def test_w42_plan_batched_dispatches_scan_vs_explicit_override(monkeypatch):
    """Plan.batched routes large stacks to _scan_over_single while explicit _route=batched stays on many."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    pm = importlib.import_module("distrib_la.plan")

    devs = jax.devices()
    if len(devs) < 4:
        mesh = Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))
    else:
        mesh = Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
    sh_in = NamedSharding(mesh, P("x", "y"))
    sh_batch = NamedSharding(mesh, P(None, "x", "y"))

    elpa_plan = pm.Plan(
        op="eigh", requested="elpa", backend="elpa", mesh=mesh, n=16,
        in_sharding=sh_in, batch_in_sharding=sh_batch, requested_batched_route="auto",
    )

    calls: list[str] = []

    def _fake_scan(self, ops, kwargs, *, phase=None):
        calls.append(f"scan:{phase}")
        a = ops[0]
        w = jnp.zeros(a.shape[:-1], dtype=jnp.float64)
        q = jnp.zeros_like(a)
        failed = jnp.zeros((a.shape[0],), dtype=jnp.bool_)
        table = jnp.zeros((a.shape[0], 1, 2), dtype=jnp.float64)
        return (w, q, (failed, table))

    def _fake_program(self, fn, ops, kwargs, tag, site):
        calls.append(f"many:{tag}")
        a = ops[0]
        w = jnp.zeros(a.shape[:-1], dtype=jnp.float64)
        q = jnp.zeros_like(a)
        failed = jnp.bool_(False)
        table = jnp.zeros((1, 2), dtype=jnp.float64)
        return (w, q, (failed, table))

    monkeypatch.setattr(pm.Plan, "_scan_over_single", _fake_scan)
    monkeypatch.setattr(pm.Plan, "_program", _fake_program)
    monkeypatch.setattr(pm.Plan, "_entry", lambda self, key, rounds=None: (lambda *a, **k: None, None))
    monkeypatch.setattr(pm, "_flag", lambda *_a, **_k: False)
    monkeypatch.setattr(pm.Plan, "_finish", lambda self, out, A, site: (out[0], out[1]))

    a = jax.device_put(jnp.zeros((4, 16, 16), dtype=jnp.complex128), sh_batch)

    # Force _whole_mesh_eigh_route -> ROUTE_SCAN (simulating large stack with budget_bytes=None).
    monkeypatch.setattr(pm.Plan, "_whole_mesh_eigh_route", lambda self, nb, n, dt: pm.ROUTE_SCAN)
    elpa_plan.batched(a)
    assert calls == ["scan:first"]

    # Explicit _route=ROUTE_BACKEND_BATCHED override (parity gates) MUST still run many!
    calls.clear()
    elpa_plan.batched(a, _route=pm.ROUTE_BACKEND_BATCHED)
    assert calls == ["many:many"]


# ===========================================================================
# 3. staged_scalar_bytes & staged_face_batch_width on fe1536 P=16
# ===========================================================================


def test_w42_staged_scalar_bytes_and_fe1536_face_batch_width(monkeypatch):
    """staged_scalar_bytes includes +hvv^2 in ordered stacks; staged_face_batch_width prices eighs."""
    from distrib_la import _elpa
    pm = importlib.import_module("distrib_la.plan")
    from gw import tangential_execution as te
    from gw.tangential_recipe import CapacityLedger
    from lxkit import memory

    ranks, n, nq, side, carrier = 16, 4224, 13, 47104, 4096
    hvv = side // 2
    assert hvv == 23552

    # (d) staged_scalar_bytes: ordered=True stacks include + hvv*hvv, boundaries[0] is members.
    stacks_b, bounds = te.staged_scalar_bytes(
        parents=7, ranks=ranks, side=side, carrier=carrier, packed=n, ordered=True, infinity_width=5,
    )
    two = 2 * carrier
    members = 6 * hvv * hvv + 2 * n * hvv
    restricted = 2 * two * two + 2 * carrier * carrier + n * two
    per_rank = lambda elems: -(-16 * int(elems) * 7 // ranks)
    assert stacks_b == per_rank(members + hvv * hvv + restricted)
    assert stacks_b - per_rank(members + restricted) == per_rank(hvv * hvv)
    assert bounds[0] == (hvv, per_rank(members))
    assert bounds[1] == (carrier, per_rank(restricted))

    # (e) staged_face_batch_width on exact fe1536 P=16 (4x4 ROCM/ELPA, budget=51.83 GB).
    mesh16 = _FakeMesh(4, 4)
    budget = int(51.83 * GB)
    baseline = int(3.5 * GB)
    meta = SimpleNamespace(nk_tot=nq, nspinor=1, n_rmu=n, n_rmu_padded=n)
    ledger = CapacityLedger(meta, mesh_xy=mesh16, device_budget_bytes=budget, baseline_bytes=baseline)
    ledger.live_stages = ()

    monkeypatch.setattr(_elpa, "_AGREED_ELPA_THREADS", 7)
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(memory, "run", lambda: {"budget": budget, "contexts": 0})
    monkeypatch.setattr(memory, "contexts", lambda layouts=1: memory.Term(0.0))

    def _fake_elpa_plan(_mesh, m, _backend):
        return pm.Plan(
            op="eigh", requested="elpa", backend="elpa", mesh=mesh16, n=int(m),
            in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
        )

    def _fake_local_plan(_mesh, m):
        return pm.Plan(
            op="eigh", requested="off", backend="native", mesh=mesh16, n=int(m),
            in_sharding=None, batch_in_sharding=None, requested_batched_route=pm.ROUTE_BATCH_RESHARD,
        )

    with (
        patch.object(te, "_mesh_eigh", side_effect=_fake_elpa_plan),
        patch("gw.tangential_capacity._local_eigenplan", side_effect=_fake_local_plan),
    ):
        w_fe, rec_fe = te.staged_face_batch_width(
            meta, None, mesh=mesh16, ledger=ledger, upstream=(),
            side=side, nq=nq, ordered=True, carrier=carrier, infinity_width=5,
        )
        assert 1 <= w_fe <= nq
        assert rec_fe["reduction"]["device_budget_status"] == "PASS"
        assert rec_fe["model"]["device_budget_status"] == "PASS"
        assert len(rec_fe["eigh"]) == 3
        for idx, erow in enumerate(rec_fe["eigh"]):
            assert erow["device_budget_status"] == "PASS", f"eigh[{idx}] failed: {erow}"
            assert erow["aggregate_bytes_per_rank"] + baseline < budget
        # Stage + eigh_hvv comfortably below 75% of 51.83 GB on fe1536!
        hvv_peak = rec_fe["eigh"][0]["aggregate_bytes_per_rank"] + baseline
        assert hvv_peak < 0.75 * budget, (
            f"expected fe1536 hvv_eigh peak < 75% of 51.83 GB, got {hvv_peak / GB:.2f} GB (w={w_fe})"
        )

        # Now verify that eigh boundary pricing actively steps down width when eigh is the tight constraint!
        tight_budget = int(28.0 * GB)
        ledger_tight = CapacityLedger(meta, mesh_xy=mesh16, device_budget_bytes=tight_budget, baseline_bytes=baseline)
        ledger_tight.live_stages = ()
        w_tight, rec_tight = te.staged_face_batch_width(
            meta, None, mesh=mesh16, ledger=ledger_tight, upstream=(),
            side=side, nq=nq, ordered=True, carrier=carrier, infinity_width=5,
        )
        assert w_tight < w_fe, f"tighter budget should reduce width: {w_tight} vs {w_fe}"
        assert all(r["device_budget_status"] == "PASS" for r in rec_tight["eigh"])
        assert rec_tight["eigh"][0]["aggregate_bytes_per_rank"] + baseline <= tight_budget


# ===========================================================================
# 4. Physical-core BLAS thread cap (Frontier SMT / Perlmutter / unbound)
# ===========================================================================


def _make_sysfs_cpu_topology(root: Path, mapping: dict[int, tuple[int, int]]) -> str:
    """Populate synthetic ``cpu{c}/topology/{physical_package_id,core_id}`` files."""
    for cpu, (pkg, core) in mapping.items():
        topo = root / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True, exist_ok=True)
        (topo / "physical_package_id").write_text(f"{pkg}\n", encoding="ascii")
        (topo / "core_id").write_text(f"{core}\n", encoding="ascii")
    return str(root)


def _clear_launcher_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("SLURM_", "OMPI_", "MV2_", "PMI_", "MPI_", "PALS_")):
            monkeypatch.delenv(key, raising=False)


def test_w42_physical_core_blas_threads_frontier_perlmutter_and_unbound(tmp_path, monkeypatch):
    """SMT-aware physical-core BLAS thread cap: Frontier 14/7 -> 7, Perlmutter 16/32 -> 16, unbound 56/8 -> 7."""
    from gw import response_pencil as rp
    from minimax import uniform_rule as ur

    # (1) Frontier bound rank (-c 7): 14 logical SMT CPUs -> 7 physical cores on 128-thread node.
    frontier_bound_root = _make_sysfs_cpu_topology(
        tmp_path / "frontier_bound",
        {c: (0, c % 7) for c in range(14)},
    )
    _clear_launcher_env(monkeypatch)
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "8(x2)")
    monkeypatch.setenv("SLURM_NODEID", "1")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(14)))
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    assert ur._blas_threads(sys_cpu_root=frontier_bound_root) == 7
    assert rp._physical_blas_threads(sys_cpu_root=frontier_bound_root) == 7

    # (2) Perlmutter bound rank (--threads-per-core=1 -c 16): 16 logical / 16 physical -> 16.
    pm_nosmt_root = _make_sysfs_cpu_topology(
        tmp_path / "pm_nosmt",
        {c: (0, c) for c in range(16)},
    )
    _clear_launcher_env(monkeypatch)
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "4")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(16)))
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    assert ur._blas_threads(sys_cpu_root=pm_nosmt_root) == 16
    assert rp._physical_blas_threads(sys_cpu_root=pm_nosmt_root) == 16

    # (3) Perlmutter bound rank with 2-way SMT (-c 32): 32 logical / 16 physical -> 16.
    pm_smt_root = _make_sysfs_cpu_topology(
        tmp_path / "pm_smt",
        {c: (0, c % 16) for c in range(32)},
    )
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(32)))
    assert ur._blas_threads(sys_cpu_root=pm_smt_root) == 16
    assert rp._physical_blas_threads(sys_cpu_root=pm_smt_root) == 16

    # (4) Unbound Frontier node: 112 logical / 56 physical cores shared by 8 local ranks -> 7!
    frontier_unbound_root = _make_sysfs_cpu_topology(
        tmp_path / "frontier_unbound",
        {c: (0, c % 56) for c in range(112)},
    )
    _clear_launcher_env(monkeypatch)
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", "8(x2)")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(112)))
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    assert ur._blas_threads(sys_cpu_root=frontier_unbound_root) == 7
    assert rp._physical_blas_threads(sys_cpu_root=frontier_unbound_root) == 7

    # Also works via SLURM_GPUS_ON_NODE and PMI_LOCAL_SIZE fallbacks.
    _clear_launcher_env(monkeypatch)
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "8")
    assert ur._blas_threads(sys_cpu_root=frontier_unbound_root) == 7
    assert rp._physical_blas_threads(sys_cpu_root=frontier_unbound_root) == 7

    _clear_launcher_env(monkeypatch)
    monkeypatch.setenv("PMI_LOCAL_SIZE", "8")
    assert ur._blas_threads(sys_cpu_root=frontier_unbound_root) == 7
    assert rp._physical_blas_threads(sys_cpu_root=frontier_unbound_root) == 7

    # (5) Missing /sys/.../topology falls back cleanly to logical affinity count capped at 16.
    _clear_launcher_env(monkeypatch)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(10)))
    monkeypatch.setattr(os, "cpu_count", lambda: 10)
    missing = str(tmp_path / "nonexistent_sysfs")
    assert ur._blas_threads(sys_cpu_root=missing) == 10
    assert rp._physical_blas_threads(sys_cpu_root=missing) == 10

    # (6) _host_blas_threads context manager passes _physical_blas_threads() to threadpoolctl.
    seen_limits: list[tuple] = []
    from contextlib import contextmanager

    @contextmanager
    def _fake_limits(*, limits, user_api):
        seen_limits.append((limits, user_api))
        yield

    fake_tpctl = SimpleNamespace(threadpool_limits=_fake_limits)
    with (
        patch.dict("sys.modules", {"threadpoolctl": fake_tpctl}),
        patch.object(rp, "_physical_blas_threads", return_value=7),
    ):
        with rp._host_blas_threads():
            pass
    assert seen_limits == [(7, "blas")]


def test_w42_sysfs_thread_siblings_multidie_and_vm_sentinel(tmp_path, monkeypatch):
    """P1-1: thread_siblings_list primary, multi-die die_id disambiguation, and -1 VM sentinel guard."""
    from gw import response_pencil as rp
    from minimax import uniform_rule as ur

    _clear_launcher_env(monkeypatch)

    # (a) Primary thread_siblings_list: Frontier-like 14 logical SMT CPUs -> 7 unique cores.
    sib_root = tmp_path / "sysfs_sibs"
    for core in range(7):
        for cpu in (core, core + 64):
            topo = sib_root / f"cpu{cpu}" / "topology"
            topo.mkdir(parents=True, exist_ok=True)
            (topo / "thread_siblings_list").write_text(f"{core},{core + 64}\n", encoding="ascii")
            # Deliberately poison core_id to prove thread_siblings_list takes precedence.
            (topo / "physical_package_id").write_text("-1\n", encoding="ascii")
            (topo / "core_id").write_text("0\n", encoding="ascii")
    aff_14 = set(range(7)) | set(range(64, 71))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: aff_14)
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    assert ur._blas_threads(sys_cpu_root=str(sib_root)) == 7
    assert rp._physical_blas_threads(sys_cpu_root=str(sib_root)) == 7

    # (b) Multi-die fallback (no thread_siblings_list): same (pkg=0, core_id=0..3) on die 0 & die 1 -> 8 cores!
    die_root = tmp_path / "sysfs_multidie"
    for die in (0, 1):
        for core in range(4):
            cpu = die * 4 + core
            topo = die_root / f"cpu{cpu}" / "topology"
            topo.mkdir(parents=True, exist_ok=True)
            (topo / "physical_package_id").write_text("0\n", encoding="ascii")
            (topo / "die_id").write_text(f"{die}\n", encoding="ascii")
            (topo / "core_id").write_text(f"{core}\n", encoding="ascii")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)))
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert ur._blas_threads(sys_cpu_root=str(die_root)) == 8

    # (c) VM sentinel (pkg == -1, core_id == 0 across 12 vCPUs) MUST NOT collapse to 1 thread!
    vm_root = tmp_path / "sysfs_vm"
    for cpu in range(12):
        topo = vm_root / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True, exist_ok=True)
        (topo / "physical_package_id").write_text("-1\n", encoding="ascii")
        (topo / "core_id").write_text("0\n", encoding="ascii")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(12)))
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert ur._blas_threads(sys_cpu_root=str(vm_root)) == 12


def test_w42_plan_room_class_invalidation_and_cusolvermp_budget_strip(monkeypatch):
    """P1-3 & P2-4: stack_route room_class invalidates across batched_bytes; cusolvermp strips budget_bytes."""
    import dataclasses
    from distrib_la import _elpa
    pm = importlib.import_module("distrib_la.plan")

    mesh16 = _FakeMesh(4, 4)
    monkeypatch.setattr(_elpa, "_AGREED_ELPA_THREADS", 7)
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")

    # (a) P1-3: _mesh_bytes_for_route MUST pass budget_bytes=None to workspace_bytes_per_rank.
    seen_budgets: list[int | None] = []

    def _spy_ws(plan, op, shapes, dtype, **_kw):
        seen_budgets.append(plan.budget_bytes)
        return 64 << 20

    mp_with_budget = pm.Plan(
        op="eigh", requested="cusolvermp", backend="cusolvermp", mesh=mesh16, n=256,
        in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
        budget_bytes=int(40 * GB),
    )
    with patch("distrib_la.workspace_bytes_per_rank", side_effect=_spy_ws):
        mp_with_budget._mesh_bytes_for_route("eigh", 4, 256, np.complex128, pm.ROUTE_BACKEND_BATCHED)
    assert seen_budgets == [None]

    # (b) P2-4: _STACK_CLASSES room_class invalidates cleanly when budget_bytes crosses batched_bytes.
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(pm, "_STACK_CLASSES", {})
    monkeypatch.setattr(pm, "_STACK_ROUTES", {})
    nb, n = 4, 2048  # ELPA extra = 3 * 3 * (2048^2 * 16 / 16) = 36 MiB <= 128 MiB -> budget-gated!
    base = pm.Plan(
        op="eigh", requested="elpa", backend="elpa", mesh=mesh16, n=n,
        in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
        budget_bytes=int(40 * GB),
    )
    batched_b = base._mesh_bytes_for_route("eigh", nb, n, np.complex128, pm.ROUTE_BACKEND_BATCHED)
    # Force place() to fall through to whole mesh so stack_route exercises _whole_mesh_eigh_route + room_class.
    with patch.object(pm, "place", side_effect=lambda _op, _m, _nb, _n, _dt, room, wroute, wbytes, *_a, **_k: pm.StackRoute(wroute, program_bytes=wbytes(), room=room)):
        p_hi = dataclasses.replace(base, budget_bytes=batched_b + (64 << 20))
        p_lo = dataclasses.replace(base, budget_bytes=batched_b - (64 << 20))
        r_hi = p_hi.stack_route((nb, n, n), np.complex128, traced=False)
        r_lo = p_lo.stack_route((nb, n, n), np.complex128, traced=False)
    assert r_hi.route == pm.ROUTE_BACKEND_BATCHED
    assert r_lo.route == pm.ROUTE_SCAN


def test_w42_staged_face_batch_width_no_overstep_and_value_error_guard(monkeypatch):
    """P1-2 & P2-1: staged_face_batch_width picks cheaper failing candidate (no w=4->1 skip) & handles ValueError."""
    pm = importlib.import_module("distrib_la.plan")
    from gw import tangential_execution as te
    from gw.tangential_recipe import CapacityLedger
    from lxkit import memory

    mesh4 = _FakeMesh(2, 2)
    budget = int(20.0 * GB)
    meta = SimpleNamespace(nk_tot=8, nspinor=1, n_rmu=64, n_rmu_padded=64)
    ledger = CapacityLedger(meta, mesh_xy=mesh4, device_budget_bytes=budget, baseline_bytes=0)
    ledger.live_stages = ()

    monkeypatch.setattr(memory, "run", lambda: {"budget": budget, "contexts": 0})
    monkeypatch.setattr(memory, "contexts", lambda layouts=1: memory.Term(0.0))

    # Construct a scenario where w=4 fails on both local (20.5 GB) and mesh (41 GB),
    # while w=3 passes on local (15.5 GB): must land on w=3 (not over-step straight to w=1!).
    local_plan = pm.Plan(
        op="eigh", requested="off", backend="native", mesh=mesh4, n=64,
        in_sharding=None, batch_in_sharding=None, requested_batched_route=pm.ROUTE_BATCH_RESHARD,
    )
    mesh_plan = pm.Plan(
        op="eigh", requested="elpa", backend="elpa", mesh=mesh4, n=64,
        in_sharding=None, batch_in_sharding=None, requested_batched_route="auto",
    )

    def _fake_eigh_bytes(plan, shape, _dtype, **_kw):
        w = int(shape[0])
        if plan is local_plan:
            return int((20.5 * GB) if w >= 4 else (15.5 * GB if w == 3 else 10.0 * GB))
        return int(41.0 * GB)

    with (
        patch.object(te, "_mesh_eigh", return_value=mesh_plan),
        patch("gw.tangential_capacity._local_eigenplan", return_value=local_plan),
        patch("distrib_la.eigh_stack_bytes", side_effect=_fake_eigh_bytes),
        patch("distrib_la.decide_route", return_value=SimpleNamespace(local_batch=True)),
        patch.object(te, "staged_scalar_bytes", return_value=(1 << 20, ((64, 1 << 20),))),
        patch.object(te, "face_reduction_bytes", return_value=1 << 20),
    ):
        w_got, _ = te.staged_face_batch_width(
            meta, None, mesh=mesh4, ledger=ledger, upstream=(),
            side=64, nq=8, ordered=False, carrier=64, infinity_width=1, max_width=4,
        )
    assert w_got == 3, f"expected w=3 (not over-stepped to 1), got {w_got}"

    # P2-1: _get_mesh_plan catches ValueError (e.g., non-divisible m_i) cleanly without crashing.
    with (
        patch.object(te, "_mesh_eigh", side_effect=ValueError("n=63 not divisible by 2")),
        patch("gw.tangential_capacity._local_eigenplan", return_value=local_plan),
        patch("distrib_la.eigh_stack_bytes", return_value=1 << 20),
        patch("distrib_la.decide_route", return_value=SimpleNamespace(local_batch=False)),
        patch.object(te, "staged_scalar_bytes", return_value=(1 << 20, ((63, 1 << 20),))),
        patch.object(te, "face_reduction_bytes", return_value=1 << 20),
    ):
        w_ve, _ = te.staged_face_batch_width(
            meta, None, mesh=mesh4, ledger=ledger, upstream=(),
            side=63, nq=4, ordered=False, carrier=63, infinity_width=1,
        )
    assert w_ve == 4
