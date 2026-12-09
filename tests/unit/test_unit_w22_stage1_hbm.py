"""Wave 22 Builder 1 unit tests (P=4 CPU):
- Task 1A: Bounded CCT column-tile working set (`_cct_column_sizing`, `precompile_cct_ahead`,
  and tiled `c_q_from_psi_sm` numerical parity).
- Task 1B: 1-q distributed-face charge `factor_c_q(..., consume=True)` with in-place
  `C_q[q] <- B[q]`, honest 1-q `memory.admit` pricing, `precompile_charge_factor_ahead`
  1-q cache hit, bit-exact `cplus.take_rank()`, and untouched `ROUTE_BATCH_RESHARD`.
- Task 1C: ROCm ELPA `batched_distributed_eigh` 1-q `lax.scan` in-place post-processing
  (eliminating `vmap(cyclic_to_block)` + full-batch transpose duplication).
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip(f"needs 4 devices (2x2 mesh), got {devs.size}")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _rand_c128(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


def _donated_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "donated" in str(w.message).lower()]


class _SyntheticPlan:
    """Minimal symmetry-closed column plan stub for analytic `_cct_column_sizing` checks."""

    def __init__(self, columns_per_y: int, orbit_size: int = 1):
        self._cols = int(columns_per_y)
        self._orbit = max(1, int(orbit_size))

    def dirac_halves(self):
        return (self, self)

    def cct_column_shape(self, width: int) -> tuple[int, int]:
        eff = max(self._orbit, min(self._cols, int(width)))
        # Round up to orbit multiple (mimics symmetry-closed bin packing).
        eff = min(self._cols, -(-eff // self._orbit) * self._orbit)
        nt = -(-self._cols // eff)
        return nt, eff


class _FakeMesh:
    """Lightweight mesh stub with arbitrary square shape (e.g. 4x4 P=16) for sizing tests."""

    def __init__(self, px: int, py: int):
        self.shape = {"x": int(px), "y": int(py)}
        self.size = int(px) * int(py)


# ---------------------------------------------------------------------------
# Task 1A: Bounded CCT column-tile working set
# ---------------------------------------------------------------------------


def test_cct_column_sizing_caps_large_supercells_and_keeps_small_untiled(monkeypatch):
    from isdf.core import _cct_column_sizing
    from lxkit import memory
    from runtime.tiles import TILE_BYTES

    # Generous 66 GiB room (like Perlmutter A100-80GB) so ONLY tile_work_cap drives tiling.
    monkeypatch.setattr(memory, "room", lambda *a, **k: int(66 * (1 << 30)))

    # 1. MoS2 8x8 (P=16, 4x4): mu=45120, np_=5, nk=9, nq=5, ns=1
    mesh16 = _FakeMesh(4, 4)
    plan_mos2 = _SyntheticPlan(columns_per_y=45120 // 4, orbit_size=4)
    _, world, out_b, per_col, _, width = _cct_column_sizing(
        plan_mos2, mesh16, np_=5, ns=1, mu=45120, nk=9, nq=5, itemsize=16,
        has_partners=True, fft_close=True, eq_win=False,
    )
    nt, actual_w = plan_mos2.cct_column_shape(width)
    q_tile = out_b // 5
    cap = max(4 * int(TILE_BYTES), 2 * q_tile)
    assert world == 16
    assert nt > 1, f"Expected MoS2 8x8 to tile (nt > 1), got nt={nt}, width={width}"
    assert per_col * actual_w <= cap, (
        f"MoS2 8x8 tile work {per_col * actual_w / 1e9:.2f} GB > cap {cap / 1e9:.2f} GB"
    )
    # Untiled would have been ~27-39 GB; tiled must be strictly <= 4.3 GB.
    assert per_col * (45120 // 4) > 20e9
    assert per_col * actual_w < 5e9

    # 2. CrI3 U1 (P=16, 4x4): mu=14408, np_=5, nk=9, nq=9, ns=2 (and ns=4)
    for ns in (2, 4):
        plan_cri3 = _SyntheticPlan(columns_per_y=14408 // 4, orbit_size=2)
        _, _, out_c, per_col_c, _, width_c = _cct_column_sizing(
            plan_cri3, mesh16, np_=5, ns=ns, mu=14408, nk=9, nq=9, itemsize=16,
            has_partners=False, fft_close=False, eq_win=False,
        )
        nt_c, actual_wc = plan_cri3.cct_column_shape(width_c)
        cap_c = max(4 * int(TILE_BYTES), 2 * (out_c // 9))
        assert nt_c > 1, f"Expected CrI3 U1 ns={ns} to tile (nt > 1), got nt={nt_c}, width={width_c}"
        assert per_col_c * actual_wc <= cap_c, (per_col_c * actual_wc, cap_c)

    # 3. Small/medium decks (P=4, 2x2): stay untiled (nt == 1) with zero overhead
    mesh4 = _FakeMesh(2, 2)
    for mu_s, ns_s in ((128, 1), (512, 1), (1024, 2)):
        plan_s = _SyntheticPlan(columns_per_y=mu_s // 2, orbit_size=1)
        _, _, _, _, _, w_s = _cct_column_sizing(
            plan_s, mesh4, np_=4, ns=ns_s, mu=mu_s, nk=4, nq=4, itemsize=16,
            has_partners=False, fft_close=False, eq_win=True,
        )
        nt_s, _ = plan_s.cct_column_shape(w_s)
        assert nt_s == 1 and w_s == mu_s // 2, (mu_s, ns_s, nt_s, w_s)


def test_cct_tiled_live_and_precompile_match_untiled_parity(monkeypatch):
    """Forcing a small TILE_BYTES triggers nt > 1 identically in precompile_cct_ahead and
    c_q_from_psi_sm, with bit-exact/1e-12 numerical parity against untiled nt == 1."""
    from common.collectives import device_put_process_local, gather_to_host
    from common.grouped_layout import build_square_grouped_shard_layout
    from distrib_la import gemm_plan
    from ffi import fft as ffi_fft
    from gw.centroid_k_unfold import CentroidKUnfoldPlan
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import tiles

    mesh = _mesh2x2()
    rng = np.random.default_rng(2201)
    kgrid = (2, 2, 1)
    nk, np_, nb, ns = 4, 2, 6, 1
    labels = np.arange(16) // 2
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    mu = layout.axis.n_padded
    sym_perm = layout.axis.pack_permutations_host(np.tile(np.arange(16), (2, 1)))
    wraps = np.zeros((2, mu, 3), dtype=np.float64)
    irr = np.array([0, 1, 0, 1], dtype=np.int32)
    sym = np.array([0, 0, 1, 1], dtype=np.int32)
    kp = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    u = np.ones((nk, 1, 1), dtype=np.complex128)
    plan = CentroidKUnfoldPlan(mesh, layout, irr, sym, sym_perm, wraps, kp, u, 2, ns)

    psi = _rand_c128(rng, (np_, ns, mu, nb))
    psi[:, :, ~layout.axis.active_mask, :] = 0.0
    pm = device_put_process_local(psi, NamedSharding(mesh, P(None, None, "x", "y")))
    pn = device_put_process_local(psi.transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, "x", None, "y")))
    wl = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    wr = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    gemm = gemm_plan(mesh, m=ns * mu, n=ns * mu, k=nb, nq=np_, dtype=np.complex128,
                     layout="face", warmup=False)
    q_rows = np.array([0, 1], dtype=np.int32)

    monkeypatch.setattr(memory, "room", lambda *a, **k: int(1 << 32))
    saved_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_futs = dict(isdf_core._isdf_ahead_futures)
    try:
        with ffi_fft.xla_reference():
            # Untiled reference (default 1 GiB TILE_BYTES)
            isdf_core._isdf_pipeline_cache.clear()
            isdf_core._isdf_ahead_futures.clear()
            c_ref = np.asarray(gather_to_host(isdf_core.c_q_from_psi_sm(
                pm, pn, wl, wr, k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                q_rows=q_rows,
            )))

            # Tiny TILE_BYTES forces tile_work_cap to halve width -> nt > 1 in BOTH ahead and live
            monkeypatch.setattr(tiles, "TILE_BYTES", 512)
            isdf_core._isdf_pipeline_cache.clear()
            isdf_core._isdf_ahead_futures.clear()
            _, _, _, _, cplan, w_sized = isdf_core._cct_column_sizing(
                plan, mesh, np_=np_, ns=ns, mu=mu, nk=nk, nq=len(q_rows), itemsize=16,
                has_partners=False, fft_close=False, eq_win=False,
            )
            nt_sized, _ = cplan.cct_column_shape(w_sized)
            assert nt_sized > 1, f"Expected tiny TILE_BYTES to force nt > 1, got {nt_sized}"

            fut = isdf_core.precompile_cct_ahead(
                k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, nb=nb, n_q_rows=len(q_rows),
                layout="face", has_partners=False, fft_close=False, equal_windows=False,
            )
            assert fut is not None and fut.result() is not None
            assert len(isdf_core._isdf_ahead_futures) == 1
            ahead_vkey = next(iter(isdf_core._isdf_ahead_futures))
            assert ahead_vkey[1] == w_sized

            c_tiled = np.asarray(gather_to_host(isdf_core.c_q_from_psi_sm(
                pm, pn, wl, wr, k_unfold_plan=plan, kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                q_rows=q_rows,
            )))
            # Live compile consumed the ahead-compiled future (exact key match, zero wasted compile).
            assert len(isdf_core._isdf_ahead_futures) == 0
            np.testing.assert_allclose(c_tiled, c_ref, rtol=1e-12, atol=1e-12)
    finally:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_futs)


# ---------------------------------------------------------------------------
# Task 1B: 1-q Distributed-Face Charge Factor with In-Place C_q[q] <- B[q]
# ---------------------------------------------------------------------------


def test_face_q_slice_insert_donates_100pct_in_place_zero_warnings():
    from isdf.core import _face_q_slice_kernels
    from runtime.aot_memory import compiled_peak_summary

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    Q, n = 5, 64
    qm_bytes = 16 * Q * (n // 2) * (n // 2)
    m_bytes = 16 * (n // 2) * (n // 2)

    take_q, insert_q = _face_q_slice_kernels(mesh)
    arr_s = jax.ShapeDtypeStruct((Q, n, n), jnp.complex128, sharding=face)
    sl_s = jax.ShapeDtypeStruct((1, n, n), jnp.complex128, sharding=face)
    q_s = jax.ShapeDtypeStruct((), jnp.int32, sharding=rep)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s_take = compiled_peak_summary(take_q.lower(arr_s, q_s).compile(), name="take_q")
        s_ins = compiled_peak_summary(insert_q.lower(arr_s, sl_s, q_s).compile(), name="insert_q")

    assert _donated_warnings(caught) == [], _donated_warnings(caught)
    assert s_take["output_bytes"] == m_bytes, s_take
    assert s_ins["alias_bytes"] == qm_bytes, f"Expected 100% in-place alias ({qm_bytes} B): {s_ins}"
    assert s_ins["temp_bytes"] == 0, s_ins


class _FakeDistFaceEighPlan:
    """Non-native distributed-face eigh plan for P=4 CPU testing of Task 1B.

    Simulates a distributed-face eigensolver (`cusolvermp`, `ROUTE_BACKEND_BATCHED`,
    `is_native=False`) while executing a real checked `jnp.linalg.eigh` under the
    face sharding contract and recording every traced/called batch shape.
    """

    def __init__(self, mesh: Mesh, n: int, *, call_shapes: list[tuple[int, ...]]):
        from distrib_la import ROUTE_BACKEND_BATCHED
        self.op = "eigh"
        self.mesh = mesh
        self.n = int(n)
        self.backend = "cusolvermp"
        self.requested = "auto"
        self.is_native = False
        self.capacity_refusal = None
        self.batched_route = ROUTE_BACKEND_BATCHED
        self.requested_batched_route = "auto"
        self.budget_bytes = 1 << 30
        self._call_shapes = call_shapes

    def stack_route(self, shape, dtype, op: str = "eigh", traced: bool = True):
        from distrib_la import ROUTE_BACKEND_BATCHED
        return SimpleNamespace(
            route=ROUTE_BACKEND_BATCHED, per_rank=0, rounds=1,
            program_bytes=0, room=self.budget_bytes,
        )

    def batched(self, A, *args, _route=None, _rounds=None, cut=None, **kwargs):
        from distrib_la._result_check import checked_eigh, deflate_zero_rows, eigh_layout
        from distrib_la.local_eigh import eigh_local
        self._call_shapes.append(tuple(int(d) for d in A.shape))
        pin = eigh_layout(self.mesh, A.ndim)
        solve = deflate_zero_rows(eigh_local, constrain=pin, mesh=None)
        (W, V), status = checked_eigh([solve], A, mesh=self.mesh, cut=cut, final=True)
        # Register status with enclosing checked_program if tracing inside one.
        from distrib_la._result_check import _program_context
        ctx = _program_context()
        if ctx is not None:
            ctx[1].append((status, ("eigh", int(A.shape[-1]), A.dtype, "fake_dist")))
        return W, V


def _make_psd_stack(rng, nq: int, n: int, n_log: int):
    """Build Hermitian-PSD (nq, n, n) stacks with known near-null modes and degenerate pairs."""
    c = np.zeros((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        x = _rand_c128(rng, (n_log, n_log))
        u, _ = np.linalg.qr(x)
        # Spectrum with a degenerate pair, clean modes, and 2 near-null modes below rcond=1e-8.
        lam = np.geomspace(1e-3, 10.0, n_log) * (1.0 + 0.15 * q)
        lam[0] = 0.0
        lam[1] = 1e-12 * lam[-1]
        if n_log >= 6:
            lam[3] = lam[2]  # degenerate pair
        c[q, :n_log, :n_log] = (u * lam[None, :]) @ u.conj().T
        if n_log < n:
            c[q, n_log:, n_log:] = 7.0 * np.eye(n - n_log)
    return c


@pytest.mark.parametrize("n_log", [24, 20])
def test_factor_c_q_distributed_face_1q_consume_parity_and_precompile(monkeypatch, n_log):
    import distrib_la
    from common.collectives import device_put_process_local, gather_to_host
    from isdf import core as isdf_core, cplus
    from lxkit import memory

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 5, 24
    rcond = 1e-8
    rng = np.random.default_rng(2202 + n_log)
    c_np = _make_psd_stack(rng, nq, n, n_log)

    call_shapes: list[tuple[int, ...]] = []
    admit_prices: dict[str, list[int]] = {"consume_false": [], "consume_true": [], "whole": []}

    orig_plan = distrib_la.plan
    orig_ws = distrib_la.workspace_bytes_per_rank
    orig_admit = memory.admit

    def fake_plan(op, m, **kw):
        if op == "eigh" and kw.get("backend", "auto") != "off":
            return _FakeDistFaceEighPlan(m, kw["n"], call_shapes=call_shapes)
        return orig_plan(op, m, **kw)

    def fake_ws(p, op, shapes, dtype, **kw):
        if isinstance(p, _FakeDistFaceEighPlan):
            return 0
        return orig_ws(p, op, shapes, dtype, **kw)

    saved_run = dict(memory._RUN)
    saved_cache = dict(isdf_core._charge_face_cache)
    try:
        memory.reset()
        memory.set_budget(16e9, limit_bytes=20e9, linalg="distributed")
        monkeypatch.setattr(distrib_la, "plan", fake_plan)
        monkeypatch.setattr(distrib_la, "workspace_bytes_per_rank", fake_ws)
        isdf_core._charge_face_cache.clear()

        # 1. Reference: non-consuming all-q path (consume=False)
        def rec_admit(bucket, force=None):
            def _admit(stage, routes, room, **kw):
                wrapped = []
                for entry in routes:
                    rname, rprice, *rest = entry
                    if stage == "charge Cplus factor" and callable(rprice):
                        def _wrap(fn=rprice):
                            p = fn()
                            admit_prices[bucket].append(int(p.bytes()))
                            return p
                        wrapped.append((rname, _wrap, *rest))
                    else:
                        wrapped.append(entry)
                chosen = orig_admit(stage, wrapped, room, **kw)
                if stage == "charge Cplus factor" and force is not None:
                    return force
                return chosen
            return _admit

        c_ref_dev = device_put_process_local(c_np, face)
        cplus.take_rank()
        monkeypatch.setattr(memory, "admit", rec_admit("consume_false"))
        B_ref_dev = isdf_core.factor_c_q(
            c_ref_dev, mesh, vertex_mu_L=0, n_rmu_logical=n_log,
            zeta_rcond=rcond, consume=False,
        )
        rank_ref = cplus.take_rank()
        B_ref = np.asarray(gather_to_host(B_ref_dev))
        assert call_shapes[-1] == (nq, n, n), f"Expected all-q trace (nq,n,n), got {call_shapes}"
        # When n_log == n, c_ref_dev stays intact (non-mutating consume=False).
        if n_log == n:
            assert not c_ref_dev.is_deleted()

        # 2. precompile_charge_factor_ahead must warm the 1-q (1, n, n) program!
        isdf_core._charge_face_cache.clear()
        call_shapes.clear()
        fut = isdf_core.precompile_charge_factor_ahead(
            mesh_xy=mesh, nq=nq, n_pad=n, n_log=n_log, zeta_rcond=rcond,
        )
        assert fut is not None and fut.result() is not None
        assert call_shapes == [(1, n, n)], f"precompile_charge_factor_ahead must warm 1-q, got {call_shapes}"
        cache_after_ahead = len(isdf_core._charge_face_cache)

        # 3. 1-q distributed-face consuming path (consume=True) hits ahead cache, donates C_q!
        c_1q_dev = device_put_process_local(c_np, face)
        cplus.take_rank()
        monkeypatch.setattr(memory, "admit", rec_admit("consume_true"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            B_1q_dev = isdf_core.factor_c_q(
                c_1q_dev, mesh, vertex_mu_L=0, n_rmu_logical=n_log,
                zeta_rcond=rcond, consume=True,
            )
        assert _donated_warnings(caught) == [], _donated_warnings(caught)
        rank_1q = cplus.take_rank()
        B_1q = np.asarray(gather_to_host(B_1q_dev))

        # Exact cache hit from precompile_charge_factor_ahead (no extra compile!)
        assert len(isdf_core._charge_face_cache) == cache_after_ahead
        # Original buffer was donated in place
        assert c_1q_dev.is_deleted()
        # Bit-exact rank report and < 1e-12 parity on BOTH B and B B^H = C^+
        assert rank_1q == rank_ref, (rank_1q, rank_ref)
        np.testing.assert_allclose(B_1q, B_ref, rtol=1e-12, atol=1e-12)
        cplus_1q = np.einsum("qik,qjk->qij", B_1q, np.conj(B_1q))
        cplus_ref = np.einsum("qik,qjk->qij", B_ref, np.conj(B_ref))
        np.testing.assert_allclose(cplus_1q, cplus_ref, rtol=1e-12, atol=1e-12)
        # Honest 1-q admission price strictly smaller than all-q price
        assert admit_prices["consume_true"][0] < admit_prices["consume_false"][0], admit_prices

        # 4. Forced 'whole' route with consume=True also streams 1-q and matches < 1e-12
        c_w_dev = device_put_process_local(c_np, face)
        cplus.take_rank()
        monkeypatch.setattr(memory, "admit", rec_admit("whole", force="whole"))
        B_w_dev = isdf_core.factor_c_q(
            c_w_dev, mesh, vertex_mu_L=0, n_rmu_logical=n_log,
            zeta_rcond=rcond, consume=True,
        )
        rank_w = cplus.take_rank()
        B_w = np.asarray(gather_to_host(B_w_dev))
        assert c_w_dev.is_deleted()
        assert rank_w == rank_ref
        np.testing.assert_allclose(B_w, B_ref, rtol=1e-12, atol=1e-12)
    finally:
        isdf_core._charge_face_cache.clear()
        isdf_core._charge_face_cache.update(saved_cache)
        memory.reset(run=True)
        memory._RUN.update(saved_run)


def test_factor_c_q_local_batch_reshard_untouched_with_consume_true(monkeypatch):
    """ROUTE_BATCH_RESHARD (CrI3 U1 parallel local-batch eigh) stays 100% untouched even when consume=True."""
    from common.collectives import device_put_process_local, gather_to_host
    from isdf import core as isdf_core, cplus
    from lxkit import memory

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 16
    rng = np.random.default_rng(2209)
    c_np = _make_psd_stack(rng, nq, n, n)

    saved_run = dict(memory._RUN)
    saved_cache = dict(isdf_core._charge_face_cache)
    try:
        memory.reset()
        memory.set_budget(16e9, limit_bytes=20e9, linalg="local")
        isdf_core._charge_face_cache.clear()
        c_dev = device_put_process_local(c_np, face)
        cplus.take_rank()
        B_dev = isdf_core.factor_c_q(c_dev, mesh, n_rmu_logical=n, zeta_rcond=1e-8, consume=True)
        rank = cplus.take_rank()
        # Local-batch path did NOT switch to 1-q stream or donate c_dev.
        assert not c_dev.is_deleted()
        keys = [k for k in isdf_core._charge_face_cache if isinstance(k, tuple) and len(k) >= 2]
        assert any(k[1] == (nq, n, n) for k in keys), keys
        assert not any(k[1] == (1, n, n) for k in keys), keys
        assert rank is not None and rank["kept_min"] == n - 2
        B_np = np.asarray(gather_to_host(B_dev))
        B_ref = np.asarray(gather_to_host(
            isdf_core.factor_c_q(c_dev, mesh, n_rmu_logical=n, zeta_rcond=1e-8, consume=False)
        ))
        np.testing.assert_allclose(B_np, B_ref, rtol=1e-12, atol=1e-12)
    finally:
        isdf_core._charge_face_cache.clear()
        isdf_core._charge_face_cache.update(saved_cache)
        memory.reset(run=True)
        memory._RUN.update(saved_run)


# ---------------------------------------------------------------------------
# Task 1C: ROCm ELPA batched_distributed_eigh 1-q lax.scan postprocess
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("nq", [1, 5])
def test_elpa_batched_eigh_scan_postprocess_parity_and_o1_temp(monkeypatch, dtype, nq):
    from distrib_la import _elpa as elpa, _mesh_ctx, loader

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    n, p, nb = 64, 2, 16  # local = 32, nb = 16 != local -> exercises cyclic_to_block + transpose
    item = np.dtype(dtype).itemsize
    single_tile = (n // p) * (n // p) * item
    rng = np.random.default_rng(2210 + nq + item)
    if np.issubdtype(dtype, np.complexfloating):
        A_raw = _rand_c128(rng, (nq, n, n))
        # Ensure last row is coupled so _last_row_coupled is a clean pass-through.
        A_raw = 0.5 * (A_raw + np.swapaxes(A_raw, -1, -2).conj())
    else:
        r = rng.standard_normal((nq, n, n))
        A_raw = 0.5 * (r + np.swapaxes(r, -1, -2))

    monkeypatch.setattr(loader, "has_target", lambda t, _p: t == elpa._BATCHED_EIGH_FFI_TARGET)
    monkeypatch.setattr(_mesh_ctx, "validate_mesh",
                        lambda m, require_square=True: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(_mesh_ctx, "ensure_registered", lambda *_a, **_k: None)
    monkeypatch.setattr(_mesh_ctx, "context_key", lambda _m: 77)
    monkeypatch.setattr(elpa, "elpa_threads", lambda: 1)
    # Keep fake WS_out tiny so AOT temp_bytes measures post-process scratch cleanly.
    monkeypatch.setattr(elpa, "workspace_bytes", lambda *_a, **_k: 256)
    monkeypatch.setattr(elpa, "pool_bytes", lambda *_a, **_k: 128)
    monkeypatch.setattr(elpa, "rocblas_regions", lambda *_a, **_k: (64, 64, 0))

    def fake_ffi_call(target, outputs, **_kw):
        assert target == elpa._BATCHED_EIGH_FFI_TARGET
        ws_shape = outputs[2].shape

        def _invoke(local_A_T, **attrs):
            nq_l = local_A_T.shape[0]
            W = jnp.zeros((nq_l, attrs["n"]), jnp.float64)
            return W, local_A_T * 1.0, jnp.zeros(ws_shape, jnp.uint8), local_A_T

        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved_cache = dict(elpa._JIT_CACHE)
    try:
        elpa._JIT_CACHE.clear()
        A_d = jax.device_put(A_raw, face)
        _, Q_got = elpa.batched_distributed_eigh(A_d, mesh=mesh, block_size=nb, side=n)

        # Reference via original vmap(cyclic_to_block) + full-batch transpose(0, 2, 1)
        def ref_local(local_A):
            Q_T = jnp.transpose(local_A, (0, 2, 1))
            Q_T = jax.vmap(lambda z: elpa.cyclic_to_block(z, n=n, p=p, mb=nb, axis="y"))(Q_T)
            return jnp.transpose(Q_T, (0, 2, 1))

        Q_ref = jax.jit(jax.shard_map(
            ref_local, mesh=mesh, in_specs=P(None, "x", "y"),
            out_specs=P(None, "x", "y"), check_vma=False,
        ))(A_d)
        np.testing.assert_array_equal(np.asarray(Q_got), np.asarray(Q_ref))

        # Check compiled HLO + memory: for nq=5, postprocess uses a scan loop (while) and
        # does NOT allocate an extra full (nq, local, local) copy for vmap(cyclic_to_block).
        jit_fn = elpa._JIT_CACHE[
            ("batched_eigh", elpa.mesh_key(mesh), A_d.dtype, nq, n, n, nb, True, 77, 1)
        ]
        compiled = jit_fn.lower(A_d).compile()
        hlo = compiled.as_text()
        if nq > 1:
            assert "while" in hlo, "Expected 1-q lax.scan loop in ELPA batched_distributed_eigh HLO"
        # Compare AOT temp against pre-fix vmap baseline:
        # Even with _last_row_coupled + aliased transposed input (1*nq*tile), postprocess
        # must add only O(1*tile), never an extra nq*tile duplicate for vmap(cyclic_to_block).
        ma = compiled.memory_analysis()
        if nq == 5:
            # _last_row_coupled input swap + FFI input_T (~2*nq*tile), postprocess adds <= 3*single_tile.
            # Old vmap(cyclic_to_block) + full transpose added +2*nq*tile (~10*tile more).
            assert ma.temp_size_in_bytes <= (2 * nq + 4) * single_tile + 4096, (
                f"ELPA batched_eigh temp={ma.temp_size_in_bytes} exceeds O(1) postprocess ceiling "
                f"({(2 * nq + 4) * single_tile} B for nq={nq}, single_tile={single_tile})"
            )
    finally:
        elpa._JIT_CACHE.clear()
        elpa._JIT_CACHE.update(saved_cache)
