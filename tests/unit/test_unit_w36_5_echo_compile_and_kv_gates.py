"""Wave 36.5 Echo Closer EC1 unit tests: compile caches, KV heartbeats, galerkin lift/eigh, atomic publish, version memo."""
from __future__ import annotations

import inspect
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _clean_memory_budget(monkeypatch):
    """Give each test a clean per-device memory budget independent of WSL host RAM."""
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(4 << 30)


def _mesh2x2() -> Mesh:
    devs = jax.devices()[:4]
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 virtual CPU devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


class _FlakyKVClient:
    """In-memory fake JAX distributed KV client supporting transient deadline errors."""

    def __init__(self, *, fail_timeouts: int = 0, fail_error: Exception | None = None):
        self._data: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._fail_timeouts = int(fail_timeouts)
        self._fail_error = fail_error
        self.get_calls: list[tuple[str, int]] = []
        self.set_calls: list[tuple[str, bytes]] = []

    def key_value_set_bytes(self, key: str, value: bytes) -> None:
        with self._lock:
            self._data[key] = bytes(value)
            self.set_calls.append((key, bytes(value)))

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        with self._lock:
            self.get_calls.append((key, int(timeout_ms)))
            if self._fail_error is not None:
                raise self._fail_error
            if self._fail_timeouts > 0:
                self._fail_timeouts -= 1
                raise RuntimeError(f"DEADLINE_EXCEEDED: transient wait for {key}")
            if key not in self._data:
                time.sleep(min(0.02, max(0.001, timeout_ms / 1000.0)))
                raise TimeoutError(f"DEADLINE_EXCEEDED: missing {key}")
            return self._data[key]


# ===========================================================================
# 1. coulomb_gram_gflat compile cache hit & cache_clear coupling (E2-P0-1)
# ===========================================================================


def test_coulomb_gram_gflat_compile_cache_hit_and_clear(monkeypatch):
    from common.collectives import device_put_process_local
    from gw import v_q_g_flat as vq
    from runtime import aot_memory

    mesh = _mesh2x2()
    z_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    rng = np.random.default_rng(36501)
    n_mu, n_logical, n_g = 4, 3, 8
    z_np = rng.normal(size=(1, n_mu, n_g)) + 1j * rng.normal(size=(1, n_mu, n_g))
    zeta_G = device_put_process_local(z_np, z_sh)
    v1 = rng.uniform(0.2, 2.0, size=(n_g,))
    v2 = rng.uniform(0.5, 3.5, size=(n_g,))

    compile_calls = [0]
    orig_cnb = aot_memory.compiled_new_bytes

    def _spy_cnb(executable):
        compile_calls[0] += 1
        return orig_cnb(executable)

    monkeypatch.setattr(aot_memory, "compiled_new_bytes", _spy_cnb)

    vq._gflat_gram_program.cache_clear()
    assert len(vq._GFLAT_GRAM_COMPILED) == 0
    try:
        out1 = vq.coulomb_gram_gflat(zeta_G, v1, mesh_xy=mesh, n_mu_logical=n_logical)
        assert compile_calls[0] == 1
        assert len(vq._GFLAT_GRAM_COMPILED) == 1

        # Second call with same shape/dtype/sharding and different v hits executable cache (0 compiles).
        out2 = vq.coulomb_gram_gflat(zeta_G, v2, mesh_xy=mesh, n_mu_logical=n_logical)
        assert compile_calls[0] == 1
        assert len(vq._GFLAT_GRAM_COMPILED) == 1

        # Verify mathematical accuracy for both calls.
        z_masked = z_np[0].copy()
        z_masked[n_logical:, :] = 0.0
        ref1 = (z_masked.conj() * v1[None, :]) @ z_masked.T
        ref2 = (z_masked.conj() * v2[None, :]) @ z_masked.T
        np.testing.assert_allclose(np.asarray(out1), ref1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(out2), ref2, rtol=1e-12, atol=1e-12)

        # Invariant: ZERO jax.Array stored anywhere in _GFLAT_GRAM_COMPILED keys or values.
        for k, v in vq._GFLAT_GRAM_COMPILED.items():
            for item in (*k, *v):
                assert not isinstance(item, jax.Array), f"jax.Array leaked into cache: {item!r}"

        # _gflat_gram_program.cache_clear() also clears _GFLAT_GRAM_COMPILED.
        vq._gflat_gram_program.cache_clear()
        assert len(vq._GFLAT_GRAM_COMPILED) == 0
        _ = vq.coulomb_gram_gflat(zeta_G, v1, mesh_xy=mesh, n_mu_logical=n_logical)
        assert compile_calls[0] == 2
        assert len(vq._GFLAT_GRAM_COMPILED) == 1
    finally:
        vq._gflat_gram_program.cache_clear()


# ===========================================================================
# 2. broadcast_bytes default timeout_ms=0 + wait_for_key heartbeat (E2-P0-2)
# ===========================================================================


def test_broadcast_bytes_default_unbounded_and_wait_for_key(monkeypatch, capsys):
    import jax._src.distributed as jax_dist
    from ffi.common import broadcast as bc

    sig = inspect.signature(bc.broadcast_bytes)
    assert sig.parameters["timeout_ms"].default == 0

    kv = _FlakyKVClient(fail_timeouts=1)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(jax_dist, "global_state", SimpleNamespace(client=kv))

    wait_calls: list[tuple[str, int, str]] = []
    orig_wait = bc.wait_for_key

    def _spy_wait(client, key, timeout_ms, *, what, pending=None):
        wait_calls.append((key, int(timeout_ms), what))
        return orig_wait(client, key, timeout_ms, what=what, pending=pending)

    monkeypatch.setattr(bc, "wait_for_key", _spy_wait)

    payload_in = np.asarray([[0, 1, 127, 255], [42, 99, 128, 200]], dtype=np.uint8)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    out_r0 = bc.broadcast_bytes(payload_in, key="lorrax/test/bcast_ec1")
    np.testing.assert_array_equal(out_r0, payload_in)
    assert out_r0.shape == payload_in.shape and out_r0.dtype == np.uint8
    assert wait_calls[-1] == (
        "lorrax/test/bcast_ec1",
        0,
        "broadcast_bytes(lorrax/test/bcast_ec1)",
    )
    # One transient DEADLINE_EXCEEDED was retried via wait_for_key heartbeat!
    assert len(kv.get_calls) == 2
    assert "still waiting for broadcast_bytes(lorrax/test/bcast_ec1)" in capsys.readouterr().err

    # Follower rank reads rank 0's payload with default timeout_ms=0.
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    out_r1 = bc.broadcast_bytes(np.zeros_like(payload_in), key="lorrax/test/bcast_ec1")
    np.testing.assert_array_equal(out_r1, payload_in)

    # Explicit bounded timeout_ms raises TimeoutError when key is absent.
    with pytest.raises(TimeoutError, match="broadcast_bytes\\(lorrax/test/missing\\)"):
        bc.broadcast_bytes(
            np.zeros(4, dtype=np.uint8),
            key="lorrax/test/missing",
            timeout_ms=15,
        )


# ===========================================================================
# 3. fft._agreement_timeout_ms, wait_prewarm_ready, seed_cubin_cache (E2-P0-3)
# ===========================================================================


def test_fft_agreement_timeout_ms_wait_prewarm_and_seed_warning(tmp_path, monkeypatch, caplog):
    from common import jax_compile_cache as jcc
    from ffi import fft as F
    from ffi.common import broadcast as bc

    saved_timeout = jcc._STATE.compile_agreement_timeout_s
    try:
        jcc._STATE.compile_agreement_timeout_s = 0.0
        assert F._agreement_timeout_ms() == 0
        assert F._agreement_timeout_ms(None) == 0
        assert F._agreement_timeout_ms(2500) == 2500

        jcc._STATE.compile_agreement_timeout_s = 45.0
        assert F._agreement_timeout_ms() == 45_000
        assert F._agreement_timeout_ms(0) == 0
        assert F._agreement_timeout_ms(1234) == 1234

        assert inspect.signature(F.wait_prewarm_ready).parameters["timeout_ms"].default is None

        # Verify wait_prewarm_ready forwards _agreement_timeout_ms(timeout_ms) to wait_for_key.
        seen_waits: list[tuple[str, int]] = []

        def _fake_wait(client, key, timeout_ms, *, what, pending=None):
            seen_waits.append((key, int(timeout_ms)))
            return b"1"

        monkeypatch.setattr(bc, "wait_for_key", _fake_wait)
        monkeypatch.setattr(jax, "process_count", lambda: 4)
        monkeypatch.setattr(jax, "process_index", lambda: 2)
        monkeypatch.setattr(F, "_prewarm_kv_client", lambda: object())

        jcc._STATE.compile_agreement_timeout_s = 0.0
        with F._PREWARM_COORD_LOCK:
            F._PREWARM_PENDING.clear()
            F._PREWARM_DONE.clear()
            F._PREWARM_PENDING["lorrax/ffi/prewarm/ec1_test"] = ((0,), 2)
        assert F.wait_prewarm_ready() == 1
        assert seen_waits[-1] == ("lorrax/ffi/prewarm/ec1_test/complete", 0)

        # Verify seed_cubin_cache uses _agreement_timeout_ms() and logs a warning on failure.
        store = tmp_path / "store"
        cache = tmp_path / "cache"
        store.mkdir()
        (store / "x.cubin").write_bytes(b"cubin")
        monkeypatch.setattr(F, "_cubin_cache_locality", lambda _c: (True, 2, 4, ""))

        def _failing_wait(client, key, timeout_ms, *, what, pending=None):
            seen_waits.append((key, int(timeout_ms)))
            raise RuntimeError("synthetic kv failure")

        monkeypatch.setattr(bc, "wait_for_key", _failing_wait)
        jcc._STATE.compile_agreement_timeout_s = 12.5
        F.seed_cubin_cache.cache_clear()
        with caplog.at_level(logging.WARNING, logger="ffi.fft"):
            assert F.seed_cubin_cache(str(store), str(cache)) == 0
        assert seen_waits[-1][0].endswith("/ready")
        assert seen_waits[-1][1] == 12_500
        assert any("seed_cubin_cache" in rec.message and "synthetic kv failure" in rec.message
                   for rec in caplog.records)
    finally:
        jcc._STATE.compile_agreement_timeout_s = saved_timeout
        F.seed_cubin_cache.cache_clear()
        with F._PREWARM_COORD_LOCK:
            F._PREWARM_PENDING.clear()
            F._PREWARM_DONE.clear()


# ===========================================================================
# 4. Startup KV heartbeat loops in jax_support & native_provider (E2-P1-9)
# ===========================================================================


def test_startup_kv_heartbeat_retry_in_jax_support_and_native_provider(monkeypatch, capsys):
    from lxkit import native_provider as npv
    from runtime import jax_support as js

    assert inspect.signature(npv._kv_sync_sha256).parameters["timeout_ms"].default == 0

    for helper in (js._kv_wait_bytes, npv._kv_wait_bytes):
        # Transient DEADLINE_EXCEEDED retries with heartbeat and succeeds on attempt 2.
        kv = _FlakyKVClient(fail_timeouts=1)
        kv.key_value_set_bytes("k/ok", b"payload")
        got = helper(kv, "k/ok", 0, what="unit kv sync", rank=1, heartbeat_ms=50)
        assert got == b"payload"
        assert len(kv.get_calls) == 2
        assert "still waiting for unit kv sync" in capsys.readouterr().err

        # Non-timeout error propagates immediately on attempt 1 without retrying.
        kv_err = _FlakyKVClient(fail_error=ValueError("bad kv"))
        with pytest.raises(ValueError, match="bad kv"):
            helper(kv_err, "k/err", 0, what="unit kv err", rank=1, heartbeat_ms=50)
        assert len(kv_err.get_calls) == 1

        # Bounded timeout raises TimeoutError cleanly.
        kv_miss = _FlakyKVClient()
        with pytest.raises(TimeoutError, match="unit kv miss"):
            helper(kv_miss, "k/miss", 15, what="unit kv miss", rank=1, heartbeat_ms=50)


# ===========================================================================
# 5. galerkin._sample bispinor_lift + _node_gram_factor local/dist route
# ===========================================================================


def test_galerkin_sample_bispinor_lift_resolution(monkeypatch):
    from common import psi_G_store
    from common.collectives import device_put_process_local
    from common.four_current_model import resolve_four_current_representation
    from isdf import galerkin

    mesh = _mesh2x2()
    indices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int64)
    recorded: list[dict] = []

    def _fake_load_parent_psi_G(**kwargs):
        recorded.append(dict(kwargs))
        ns = int(kwargs["meta"].nspinor)
        nb = int(kwargs["band_range"][1] - kwargs["band_range"][0])
        face = device_put_process_local(
            np.zeros((1, nb, ns, len(indices)), dtype=np.complex128),
            NamedSharding(mesh, P(None, "x", None, "y")),
        )
        return SimpleNamespace(faces=(face, None), extra_faces=())

    monkeypatch.setattr(psi_G_store, "load_parent_psi_G", _fake_load_parent_psi_G)

    meta_bi = SimpleNamespace(fft_grid=(4, 4, 4), nspinor=4)
    # bispinor=True, default bispinor_lift=None -> resolves canonical charge_lift ("large_block")
    galerkin._sample(
        wfn=object(), meta=meta_bi, indices=indices, lattice=(4, 4, 4),
        bispinor=True, mesh_xy=mesh, band_range=(0, 4), band_chunk_size=4,
    )
    assert recorded[-1]["bispinor"] is True
    assert recorded[-1]["bispinor_lift"] == resolve_four_current_representation(True, None).charge_lift

    # bispinor=True, explicit bispinor_lift override is forwarded verbatim
    galerkin._sample(
        wfn=object(), meta=meta_bi, indices=indices, lattice=(4, 4, 4),
        bispinor=True, mesh_xy=mesh, band_range=(0, 4), band_chunk_size=4,
        bispinor_lift="raw_kinetic_balance",
    )
    assert recorded[-1]["bispinor"] is True
    assert recorded[-1]["bispinor_lift"] == "raw_kinetic_balance"

    # bispinor=False -> bispinor_lift=None
    meta_sc = SimpleNamespace(fft_grid=(4, 4, 4), nspinor=1)
    galerkin._sample(
        wfn=object(), meta=meta_sc, indices=indices, lattice=(4, 4, 4),
        bispinor=False, mesh_xy=mesh, band_range=(0, 4), band_chunk_size=4,
    )
    assert recorded[-1]["bispinor"] is False
    assert recorded[-1]["bispinor_lift"] is None


def test_galerkin_node_gram_factor_local_route_and_force_distributed_override(monkeypatch):
    import distrib_la
    from common.collectives import device_put_process_local
    from isdf import galerkin

    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    n_nodes, n_pad = 7, 8
    rng = np.random.default_rng(36502)
    block_np = np.zeros((1, n_pad, n_pad), dtype=np.complex128)
    raw = rng.normal(size=(n_nodes, n_pad)) + 1j * rng.normal(size=(n_nodes, n_pad))
    block_np[0, :n_nodes, :] = raw + 2.0 * np.eye(n_nodes, n_pad)
    block_dev = device_put_process_local(block_np, face_sh)
    basis = SimpleNamespace(
        basis_at_nodes=SimpleNamespace(n_nodes=n_nodes),
        refit_rcond=1.0e-3,
    )

    plan_calls: list[dict] = []
    orig_plan = distrib_la.plan

    def _spy_plan(op, m, **kw):
        plan_calls.append({"op": op, **kw})
        # On virtual CPU 2x2 mesh without ScaLAPACK/cuSOLVERMp, delegate to in-process auto.
        if kw.get("backend") == "distributed":
            kw = dict(kw, backend="auto")
        return orig_plan(op, m, **kw)

    monkeypatch.setattr(distrib_la, "plan", _spy_plan)

    # Default (n <= 64, LORRAX_FORCE_DISTRIBUTED_LA unset): uses _eigh_local_face_kernel, 0 distrib_la.plan calls!
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    factor_local = galerkin._node_gram_factor(
        basis, nspinor=1, mesh_xy=mesh, coefficient_blocks=[block_dev],
    )
    assert plan_calls == [], f"expected local eigh route for n={n_pad} <= 64, got {plan_calls}"

    # Verify B @ B^H == G_live^{-1} on [:n_nodes, :n_nodes] and zero on padded rows.
    B_loc = np.asarray(factor_local)[0]
    G_live = block_np[0, :n_nodes, :] @ block_np[0, :n_nodes, :].conj().T
    G_inv_ref = np.linalg.inv(G_live)
    BBh_loc = B_loc @ B_loc.conj().T
    np.testing.assert_allclose(BBh_loc[:n_nodes, :n_nodes], G_inv_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(B_loc[n_nodes:, :], 0.0)

    # With LORRAX_FORCE_DISTRIBUTED_LA=1: forces distrib_la.plan('eigh', backend='distributed') and matches!
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    factor_dist = galerkin._node_gram_factor(
        basis, nspinor=1, mesh_xy=mesh, coefficient_blocks=[block_dev],
    )
    assert len(plan_calls) == 1
    assert plan_calls[0]["op"] == "eigh"
    assert plan_calls[0]["backend"] == "distributed"
    B_dist = np.asarray(factor_dist)[0]
    BBh_dist = B_dist @ B_dist.conj().T
    np.testing.assert_allclose(BBh_dist, BBh_loc, rtol=1e-11, atol=1e-11)


# ===========================================================================
# 6. atomic_write_text & cleanup on failure (E2-P1-11)
# ===========================================================================


def test_atomic_write_text_and_cleanup_on_failure(tmp_path, monkeypatch):
    from file_io.tangential_store import atomic_write_text

    target = tmp_path / "nested" / "manifest.json"
    atomic_write_text(target, '{"v": 1}\n')
    assert target.read_text(encoding="utf-8") == '{"v": 1}\n'
    assert [p.name for p in target.parent.iterdir()] == ["manifest.json"]

    # Overwrite atomically
    atomic_write_text(target, '{"v": 2}\n')
    assert target.read_text(encoding="utf-8") == '{"v": 2}\n'
    assert [p.name for p in target.parent.iterdir()] == ["manifest.json"]

    # Failure during os.replace leaves target untouched and unlinks sibling temp file
    def _boom(_src, _dst):
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="synthetic replace failure"):
        atomic_write_text(target, '{"v": 3}\n')
    assert target.read_text(encoding="utf-8") == '{"v": 2}\n'
    assert [p.name for p in target.parent.iterdir()] == ["manifest.json"]


# ===========================================================================
# 7. lorrax_version() memoization (E2-P1-10)
# ===========================================================================


def test_lorrax_version_memoized(monkeypatch):
    import importlib.metadata
    from common.provenance import lorrax_version

    calls = [0]

    def _fake_version(pkg: str) -> str:
        calls[0] += 1
        assert pkg == "lorrax"
        return "1.0.0-ec1-test"

    lorrax_version.cache_clear()
    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    try:
        results = [lorrax_version() for _ in range(5)]
        assert results == ["1.0.0-ec1-test"] * 5
        assert calls[0] == 1
    finally:
        lorrax_version.cache_clear()
