"""Wave 31.9 Feynman Closure Builder F4 unit & parity tests (all 7 P0/P1/P2 items)."""
from __future__ import annotations

import functools
import importlib
import logging
import math
import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

GIB = 1 << 30
MIB = 1 << 20


def _mesh2x2() -> Mesh:
    devs = jax.devices()[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


class _FakeKVClient:
    """Thread-safe in-memory fake of the JAX distributed KV store client."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._kv: dict[str, bytes] = {}
        self._counters: dict[str, int] = {}
        self.sets: list[str] = []
        self.waits: list[str] = []

    def key_value_set_bytes(self, key: str, value: bytes) -> None:
        with self._cond:
            self._kv[key] = bytes(value)
            self.sets.append(key)
            self._cond.notify_all()

    def key_value_increment(self, key: str, amount: int) -> int:
        with self._cond:
            val = self._counters.get(key, 0) + int(amount)
            self._counters[key] = val
            self._cond.notify_all()
            return val

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        deadline = time.monotonic() + max(0.001, float(timeout_ms) / 1000.0)
        with self._cond:
            self.waits.append(key)
            while key not in self._kv:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"deadline exceeded waiting for {key}")
                self._cond.wait(timeout=rem)
            return self._kv[key]


# ===========================================================================
# Item 1: NVRTC prewarm herd, seed_cubin_cache rank-0 gating, KV coord,
#         deferred fourier_pair, lazy _expand_q_grid_only, BSE leader partition
# ===========================================================================


def test_item1_seed_cubin_cache_rank0_gated_and_kv_ready(tmp_path, monkeypatch):
    from ffi import fft as F

    store = tmp_path / "store"
    cache = tmp_path / "cache"
    store.mkdir()
    (store / "a.cubin").write_bytes(b"cubin-a")
    (store / "b.cubin").write_bytes(b"cubin-b")

    kv = _FakeKVClient()
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: kv)
    monkeypatch.setattr(jax, "process_count", lambda: 576)

    # Rank 0 seeds store -> cache and publishes KV ready key.
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    F.seed_cubin_cache.cache_clear()
    assert F.seed_cubin_cache(str(store), str(cache)) == 2
    assert (cache / "a.cubin").is_symlink() and (cache / "b.cubin").is_symlink()
    assert any(k.endswith("/ready") for k in kv.sets)

    # Follower rank 17 NEVER touches os.scandir / os.symlink and waits on KV ready key.
    monkeypatch.setattr(jax, "process_index", lambda: 17)
    F.seed_cubin_cache.cache_clear()
    monkeypatch.setattr(
        os, "scandir",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("follower must not scan store")),
    )
    monkeypatch.setattr(
        os, "symlink",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("follower must not symlink")),
    )
    assert F.seed_cubin_cache(str(store), str(cache)) == 0
    assert any(k.endswith("/ready") for k in kv.waits)


def test_item1_prewarm_leader_partition_and_kv_coordination(monkeypatch):
    from ffi import fft as F

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=0, device_kind="NVIDIA A100-SXM4-80GB")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    monkeypatch.setattr(F, "kconv_backend", lambda mesh, kg=None: "mathdx")
    monkeypatch.setattr(F, "_optin_smem_bytes", lambda: 163840)
    monkeypatch.setattr(F, "stage_nvrtc_headers", lambda: "")

    # 1. prewarm_gw_kgrid at P=576 partitions targets across leader ranks 0..K-1;
    #    ranks >= K skip prewarm completely (0 C++ prewarm calls!).
    calls_by_rank: dict[int, list] = {}
    monkeypatch.setattr(jax, "process_count", lambda: 576)
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: None)

    for rank in (0, 1, 2, 3, 4, 5, 6, 7, 575):
        seen: list = []
        monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
        monkeypatch.setattr(F, "prewarm_plane_fft", lambda m, nb, nc, rows, **kw: seen.append(("plane", nb, nc, rows)))
        monkeypatch.setattr(F, "prewarm_fourier_pair", lambda m, n1, k1, n2, k2, **kw: seen.append(("pair", n1, k1, n2, k2)))
        monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: seen.append((kind, *ints)))
        F.prewarm_gw_kgrid(
            fake_mesh, (4, 4, 4), 1,
            pair_variant=17, minimax=True, tangential=True, include_m7=True,
            plane_spec=(36, 36, 18), fourier_pair=(18, 36, 19, 36),
        )
        calls_by_rank[rank] = seen

    # K = 7 targets: plane, pair, run(0), run(16|1), run(16|2), run(16|4), run(16|8).
    for leader in range(7):
        assert len(calls_by_rank[leader]) == 1, f"leader {leader} got {calls_by_rank[leader]}"
    assert calls_by_rank[7] == []
    assert calls_by_rank[575] == []

    # 2. prewarm_bse_kgrid at P=576 partitions mode 5 -> rank 0, mode 2 -> rank 1, ranks >= 2 -> empty!
    bse_calls: dict[int, list] = {}
    for rank in (0, 1, 2, 575):
        seen = []
        monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
        monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: seen.append((kind, *ints)))
        F.prewarm_bse_kgrid(fake_mesh, (6, 6, 1), ns=2, leader_partition=True)
        bse_calls[rank] = seen
    assert bse_calls[0] == [("grid", 5, 6, 6, 1, 2)]
    assert bse_calls[1] == [("grid", 2, 6, 6, 1, 2)]
    assert bse_calls[2] == []
    assert bse_calls[575] == []

    # 3. Python KV cold-cache coordination: leader drains + arrives, follower waits via KV (0 Lustre RPCs).
    kv = _FakeKVClient()
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: kv)
    drained = []
    with F._PREWARM_COORD_LOCK:
        F._PREWARM_PENDING.clear()
        F._PREWARM_DONE.clear()

    # Leader rank 0 registers & drains asynchronously.
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    kv_key = F._register_prewarm_coordination("unit_scope_1", (0,), drain_fn=lambda: drained.append(0))
    assert kv_key is not None
    # Simulate follower rank 5 waiting on the same key.
    monkeypatch.setattr(jax, "process_index", lambda: 5)
    with F._PREWARM_COORD_LOCK:
        F._PREWARM_PENDING[kv_key] = (0,)
    assert F.wait_prewarm_ready(timeout_ms=5000) == 1
    assert drained == [0]
    assert f"{kv_key}/complete" in kv.waits
    # Subsequent call is a zero-cost no-op.
    assert F.wait_prewarm_ready(timeout_ms=5000) == 0

    # P = 1 is a strict zero-overhead no-op.
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    assert F._register_prewarm_coordination("p1_scope", (0,)) is None
    assert F.wait_prewarm_ready() == 0


def test_item1_gw_jax_deferred_fourier_pair_and_lazy_expand_q_grid(monkeypatch):
    from gw import gw_jax

    # 1. _expand_q_grid_only keeps SymMaps-style @cached_property kqfull_map / kq_map LAZY!
    build_calls: list[bool] = []

    class _LazySym:
        def __init__(self):
            self.nk_tot = 4
            self.nk_red = 2
            self.sym_matrices = np.stack([np.eye(3, dtype=int), -np.eye(3, dtype=int)], axis=0)
            self.translations = np.zeros((2, 3), dtype=np.float64)
            self.kvecs_asints = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int32)
            self.irr_idx_q = np.array([0, 1, 1, 1], dtype=np.int32)
            self.q_irr_full_idx = np.array([0, 1], dtype=np.int32)
            self.sym_idx_q = np.array([0, 0, 1, 1], dtype=np.int32)
            self.q_irr_kgrid_int = self.kvecs_asints[:2].copy()
            self._q_map_identity = True
            self._q_map_integer_coords = self.kvecs_asints.copy()
            self._q_map_reduced_integer_coords = self.kvecs_asints[:2].copy()
            self._q_map_grid = (2, 2, 1)

        def _build_kq_map(self, *, reduced):
            build_calls.append(bool(reduced))
            q_coords = self._q_map_reduced_integer_coords if (reduced and self._q_map_reduced_integer_coords is not None) else self._q_map_integer_coords
            g = np.array(self._q_map_grid)
            out = np.empty((self.nk_tot, q_coords.shape[0]), dtype=np.int32)
            for iq in range(q_coords.shape[0]):
                diff = (self._q_map_integer_coords - q_coords[iq]) % g
                out[:, iq] = diff[:, 0] * g[1] + diff[:, 1]
            return out

        @functools.cached_property
        def kq_map(self):
            return self._build_kq_map(reduced=True)

        @functools.cached_property
        def kqfull_map(self):
            return self._build_kq_map(reduced=False)

    sym = _LazySym()
    view = gw_jax._expand_q_grid_only(sym)
    assert build_calls == [], "must NOT eagerly materialize kqfull_map / kq_map!"
    assert "kqfull_map" not in sym.__dict__ and "kqfull_map" not in view.__dict__
    assert "kq_map" not in view.__dict__
    assert np.array_equal(view.q_irr_full_idx, np.arange(4, dtype=np.int32))
    # Lazy read on demand returns the exact full-q (4, 4) map!
    lazy_kq = view.kq_map
    assert lazy_kq.shape == (4, 4)
    np.testing.assert_array_equal(lazy_kq, sym.kqfull_map)

    # 2. _prewarm_gw_kgrid(..., include_fourier_pair=False) omits fourier_pair while keeping plane_spec.
    seen_kw = []
    monkeypatch.setattr(gw_jax, "_derive_zeta_prewarm_specs", lambda m, w, c, s, include_plane=True, include_fourier_pair=True: ((36, 36, 18), (18, 36, 19, 36) if include_fourier_pair else None))
    from ffi import fft as ffi_fft
    monkeypatch.setattr(ffi_fft, "prewarm_gw_kgrid", lambda *a, **kw: seen_kw.append(kw))
    wfn_stub = SimpleNamespace(kgrid=(4, 4, 4), nspinor=1, nelec=4)
    cfg_stub = SimpleNamespace(
        bispinor=False, number_bands_protected=8, ncond=4, nband=8,
        compute_mode=gw_jax.ComputeMode.TANGENTIAL, write_restart_tensors=False,
    )
    gw_jax._prewarm_gw_kgrid(_mesh2x2(), wfn_stub, cfg_stub, sym=sym, include_fourier_pair=False)
    assert len(seen_kw) == 1
    assert "plane_spec" in seen_kw[0] and "fourier_pair" not in seen_kw[0]


# ===========================================================================
# Item 2: mtxel_sweep bucketed _coeffs_cap_bytes & zero-recompile coeffs_key
# ===========================================================================


def test_item2_mtxel_sweep_bucketed_coeffs_cap_and_zero_recompiles():
    from common.collectives import device_put_process_local, gather_to_host
    from common import mtxel_sweep as ms

    mesh = _mesh2x2()
    # 1. Power-of-2 bucket quantization {256 MiB, 512 MiB, 1 GiB, 2 GiB} capped at 2 GiB.
    assert ms._coeffs_cap_bytes(None) == 256 * MIB
    assert ms._coeffs_cap_bytes(0) == 256 * MIB
    assert ms._coeffs_cap_bytes(2 * GIB) == 256 * MIB       # 0.15 * 2 GiB = 307 MiB -> 256 MiB
    assert ms._coeffs_cap_bytes(4 * GIB) == 512 * MIB       # 0.15 * 4 GiB = 614 MiB -> 512 MiB
    assert ms._coeffs_cap_bytes(8 * GIB) == 1 * GIB         # 0.15 * 8 GiB = 1.2 GiB -> 1 GiB
    assert ms._coeffs_cap_bytes(16 * GIB) == 2 * GIB        # 0.15 * 16 GiB = 2.4 GiB -> 2 GiB
    assert ms._coeffs_cap_bytes(64 * GIB) == 2 * GIB        # capped at 2 GiB

    # 2. Varying live room_bytes causes ZERO recompiles & preserves k[-2] == do_donate!
    rng = np.random.default_rng(3192)
    nk, nb, ns, ngk, R = 2, 8, 1, 8, 4
    psi_np = rng.standard_normal((nk, nb, ns, ngk)) + 1j * rng.standard_normal((nk, nb, ns, ngk))
    gvecs = np.zeros((nk, ngk, 3), dtype=np.int32)
    gmask = np.ones((nk, ngk), dtype=np.float64)
    kvecs = np.zeros((nk, 3), dtype=np.float64)
    bidx = np.zeros((nk, ngk), dtype=np.int32)
    proj = jnp.asarray(rng.standard_normal((R, ngk // 4)) + 1j * rng.standard_normal((R, ngk // 4)))

    op = ms.Operator(
        coeffs=lambda p, gv, gm, kv: (jnp.einsum("rg,bsg->rsb", jnp.conj(proj), p),),
        couple=lambda b, k: jnp.einsum("rsm,rsn->mn", jnp.conj(b[0]), k[0]),
        post=1.0, ncomp=0, key=("w319_bucket_test",),
    )
    geom = ms.SweepGeometry(mesh=mesh, nk=nk, nb=nb, ns=ns, ngkmax=ngk, fft_grid=(4, 4, 4), cell_volume=100.0)
    psi_dev = device_put_process_local(psi_np, NamedSharding(mesh, geom.spec_sphere_xy))

    from common.wfn_transforms import _KERNEL_CACHE
    _KERNEL_CACHE.clear()
    outs = []
    for room in (16 * GIB, 20 * GIB, 27 * GIB, 35 * GIB):
        outs.append(np.asarray(gather_to_host(ms.sweep_matrix_elements(
            psi_dev, geom=geom, operator=op, gvecs=gvecs, gmask=gmask,
            box_index=bidx, kvecs=kvecs, room_bytes=room,
        ))))
    sweep_keys = [k for k in _KERNEL_CACHE.keys() if k[0] == "sweep_matrix_elements"]
    assert len(sweep_keys) == 1, f"expected 1 compiled kernel across varying room, got {len(sweep_keys)}"
    cache_key = sweep_keys[0]
    # Key layout: ('sweep_matrix_elements', ..., coeffs_key, do_donate, panel_key) -> k[-2] == do_donate!
    assert cache_key[-2] is False
    assert cache_key[-3] is None
    for out in outs[1:]:
        np.testing.assert_array_equal(out, outs[0])


# ===========================================================================
# Item 3: BSE _exchange_diagonal_face_factorized (zero all_gather, parity)
# ===========================================================================


def test_item3_bse_exchange_diagonal_no_all_gather_and_parity(monkeypatch):
    from bse import bse_davidson_helpers as bdh
    from common.collectives import device_put_process_local, gather_to_host

    mesh = _mesh2x2()
    rng = np.random.default_rng(3193)

    # Test BOTH nc_loc >= nv_loc (hoists pc_bx) AND nv_loc > nc_loc (hoists pv_by)
    # on BOTH n_kb == 1 AND n_kb > 1 (both Regime 1 k-outer and Regime 2 V-outer)!
    cases = [
        ("sq_nc_ge_nv_nkb1", 6, 6, 4, 2, 12, 128 << 20),
        ("sq_nv_gt_nc_nkb1", 6, 4, 6, 2, 12, 128 << 20),
        ("sq_nkb_gt1_k_outer", 6, 4, 4, 2, 12, 512),        # small V vs k-comm -> k-outer
        ("sq_nkb_gt1_v_outer", 4, 2, 2, 1, 32, 320),        # huge V vs tiny k-comm -> V-outer
    ]
    for name, nk, nc, nv, ns, n_mu, tile_b in cases:
        psi_c = rng.standard_normal((nk, nc, ns, n_mu)) + 1j * rng.standard_normal((nk, nc, ns, n_mu))
        psi_v = rng.standard_normal((nk, nv, ns, n_mu)) + 1j * rng.standard_normal((nk, nv, ns, n_mu))
        V_raw = rng.standard_normal((n_mu, n_mu)) + 1j * rng.standard_normal((n_mu, n_mu))
        V_q0 = 0.5 * (V_raw + V_raw.conj().T)
        M_np = np.einsum("kcsm,kvsm->kcvm", np.conj(psi_c), psi_v)
        ref = np.einsum("kcvm,mn,kcvn->cvk", M_np, V_q0, np.conj(M_np))

        pc_dev = device_put_process_local(psi_c, NamedSharding(mesh, P(None, "x", None, "y")))
        pv_dev = device_put_process_local(psi_v, NamedSharding(mesh, P(None, "y", None, "x")))
        V_dev = device_put_process_local(V_q0, NamedSharding(mesh, P("x", "y")))

        monkeypatch.setattr(bdh, "_EXACT_DIAG_TILE_BYTES", tile_b)
        fn = jax.jit(lambda a, b, v: bdh._exchange_diagonal_face_factorized(a, b, v, mesh))
        hlo_txt = fn.lower(pc_dev, pv_dev, V_dev).compile().as_text()
        assert "all-gather" not in hlo_txt, f"{name}: square-mesh HLO must NEVER emit all-gather!"
        got = np.asarray(gather_to_host(fn(pc_dev, pv_dev, V_dev)))
        np.testing.assert_allclose(got, ref, atol=1e-11, rtol=1e-11, err_msg=name)


# ===========================================================================
# Item 4: CD sigma geometric band_rung + lazy O(1) _UniformKMQ
# ===========================================================================


def test_item4_cd_geometric_band_rung_and_lazy_uniform_kmq():
    from gw.cd import sigma as cd_sigma
    from symmetry_maps import kgrid_shift_map, q_negation_index

    # 1. Geometric ladder {8, 16, 32, 64, 128, 256, ...} capped at L -> O(log L) widths!
    assert cd_sigma.band_rung(0, 2000) == 0
    assert cd_sigma.band_rung(1, 2000) == 8
    assert cd_sigma.band_rung(8, 2000) == 8
    assert cd_sigma.band_rung(9, 2000) == 16
    assert cd_sigma.band_rung(16, 2000) == 16
    assert cd_sigma.band_rung(17, 2000) == 32
    assert cd_sigma.band_rung(33, 2000) == 64
    assert cd_sigma.band_rung(65, 2000) == 128
    assert cd_sigma.band_rung(129, 2000) == 256
    assert cd_sigma.band_rung(1500, 2000) == 2000
    assert cd_sigma.band_rung(20, 24) == 24
    distinct_2000 = {cd_sigma.band_rung(c, 2000) for c in range(1, 2001)}
    assert len(distinct_2000) <= 10, f"expected O(log L) widths at L=2000, got {len(distinct_2000)}"

    # 2. _UniformKMQ matches dense (nk, nk) dif/KMQ & kgrid_shift_map bit-for-bit!
    grid = (3, 4, 2)
    nk = math.prod(grid)
    nq_pad = 28
    ijk = np.stack(np.unravel_index(np.arange(nk), grid), axis=-1)
    dif = (ijk[None, :, :] - ijk[:, None, :]) % np.asarray(grid)
    KMQ_ref = np.ravel_multi_index((dif[..., 0], dif[..., 1], dif[..., 2]), grid).astype(np.int64)
    pad_q = np.arange(nq_pad) % nk
    KMQ_pad_ref = KMQ_ref[np.where(np.arange(nq_pad) < nk, pad_q, 0)]

    kmq_lazy = cd_sigma._UniformKMQ(nq_pad, grid)
    for iq in range(nk):
        np.testing.assert_array_equal(kmq_lazy.kminq_idx_for_iq(iq), KMQ_ref[iq])
        np.testing.assert_array_equal(
            kmq_lazy.kminq_idx_for_iq(iq),
            np.asarray(kgrid_shift_map(*grid, -ijk[iq].astype(np.int32))[0]),
        )
    kw = np.array([0, 3, 7, 15, 23], dtype=np.int32)
    np.testing.assert_array_equal(kmq_lazy.rows_for(np.arange(nq_pad), kw), KMQ_pad_ref[:, kw])

    # On-device _kmq_index_jnp matches KMQ_pad_ref[:, kw] bit-for-bit across padded q!
    grid_j = jnp.asarray(grid, dtype=jnp.int32)
    kw_j = jnp.asarray(kw, dtype=jnp.int32)
    for q in range(nq_pad):
        got_j = np.asarray(cd_sigma._kmq_index_jnp(jnp.int32(q), kw_j, grid_j))
        np.testing.assert_array_equal(got_j, KMQ_pad_ref[q, kw])

    # residue_band_tables gives bit-identical tables with _UniformKMQ vs dense KMQ_pad!
    rng = np.random.default_rng(3194)
    L = 12
    enk_L = np.sort(rng.uniform(-1.0, 1.5, size=(nk, L)), axis=1)
    f_L = (enk_L < 0.0).astype(np.float64)
    omega = np.linspace(-0.5, 0.5, 5)
    eps_own = enk_L[kw, :3]
    qneg = np.asarray(q_negation_index(grid), dtype=np.int64)
    qneg_pad = np.where(np.arange(nq_pad) < nk, qneg[pad_q], 0)
    t_dense, s_dense = cd_sigma.residue_band_tables(enk_L, f_L, KMQ_pad_ref, qneg_pad, kw, omega, eps_own, 0.1, 4, 4)
    t_lazy, s_lazy = cd_sigma.residue_band_tables(enk_L, f_L, kmq_lazy, qneg_pad, kw, omega, eps_own, 0.1, 4, 4)
    assert s_lazy == s_dense
    for c in range(4):
        b_d, neg_d = t_dense(c)
        b_l, neg_l = t_lazy(c)
        assert neg_l == neg_d
        for arr_d, arr_l in zip(b_d, b_l):
            np.testing.assert_array_equal(arr_l, arr_d)


# ===========================================================================
# Item 5: SC sharded _classify_sc_partition, cached sc_state_identity, HL-PPM wedge
# ===========================================================================


def test_item5_sc_state_identity_cached_and_classify_partition_no_gather(monkeypatch):
    from common import collectives
    from common.collectives import device_put_process_local
    from gw import sc_iteration, sc_state_identity as ssi

    mesh = _mesh2x2()
    rng = np.random.default_rng(3195)
    nk, nb = 6, 8
    U_np = np.empty((nk, nb, nb), dtype=np.complex128)
    for k in range(nk):
        q_mat, _ = np.linalg.qr(rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb)))
        U_np[k] = q_mat
    E_ry = np.sort(rng.uniform(-0.5, 0.5, size=(nk, nb)), axis=1)

    U_sh = device_put_process_local(U_np, NamedSharding(mesh, P(None, "x", "y")))

    # 1. Module-level @lru_cache factories reuse compiled programs across iterations.
    ssi._slice_tracked_columns_program.cache_clear()
    ssi._eye_overlap_program.cache_clear()
    ssi._tracked_overlap_program.cache_clear()
    cols = np.array([0, 2, 5, 7], dtype=np.int32)
    tr1 = ssi.slice_tracked_columns_sharded(U_sh, cols, mesh=mesh, nb=nb)
    tr2 = ssi.slice_tracked_columns_sharded(U_sh, cols, mesh=mesh, nb=nb)
    assert ssi._slice_tracked_columns_program.cache_info().hits >= 1
    ov_eye1 = ssi.sharded_tracked_overlaps(None, U_sh, cols, mesh=mesh, nb=nb)
    ov_eye2 = ssi.sharded_tracked_overlaps(None, U_sh, cols, mesh=mesh, nb=nb)
    assert ssi._eye_overlap_program.cache_info().hits >= 1
    ov_tr1 = ssi.sharded_tracked_overlaps(tr1, U_sh, cols, mesh=mesh, nb=nb)
    ov_tr2 = ssi.sharded_tracked_overlaps(tr2, U_sh, cols, mesh=mesh, nb=nb)
    assert ssi._tracked_overlap_program.cache_info().hits >= 1
    np.testing.assert_allclose(ov_eye1, ov_eye2, atol=0.0)
    np.testing.assert_allclose(ov_tr1, ov_tr2, atol=0.0)
    np.testing.assert_allclose(ov_eye1, np.abs(U_np[:, cols, :]) ** 2, atol=1e-14)
    # Chunked k_slice matches full overlap bit-for-bit.
    ov_k0 = ssi.sharded_tracked_overlaps(None, U_sh, cols, mesh=mesh, nb=nb, k_slice=(0, 3))
    ov_k1 = ssi.sharded_tracked_overlaps(None, U_sh, cols, mesh=mesh, nb=nb, k_slice=(3, 6))
    np.testing.assert_allclose(np.concatenate([ov_k0, ov_k1], axis=0), ov_eye1, atol=1e-14)

    # 2. _classify_sc_partition NEVER calls gather_to_host(U_qp) on sharded P(None, 'x', 'y')!
    orig_gth = collectives.gather_to_host

    def _forbid_u_gather(arr, *a, **k):
        if arr is U_sh:
            raise AssertionError("_classify_sc_partition must NOT gather_to_host(U_qp)!")
        return orig_gth(arr, *a, **k)

    monkeypatch.setattr(collectives, "gather_to_host", _forbid_u_gather)
    ref_idx, _ = ssi.assign_qp_identity(None, U_np, np.ones(nb, dtype=bool))
    inputs_stub = SimpleNamespace(
        mesh_xy=mesh,
        wfn=SimpleNamespace(efermi=0.0),
        config=SimpleNamespace(sigma=SimpleNamespace(out_of_grid="cover")),
        band_slices=SimpleNamespace(b0=0),
        initial_state_role="dft_seed",
        kstar=SimpleNamespace(is_identity=True),
        log_fn=None,
    )
    monkeypatch.setattr(sc_iteration, "_kstar", lambda _inp: SimpleNamespace(is_identity=True))
    monkeypatch.setattr(sc_iteration, "_record_sc", lambda *_a, **_k: None)
    _, got_idx, got_e, _ = sc_iteration._classify_sc_partition(
        E_ry, U_sh, None, previous_partition=None, iteration=0, inputs=inputs_stub,
    )
    np.testing.assert_array_equal(got_idx, ref_idx)
    np.testing.assert_allclose(got_e, np.take_along_axis(E_ry * sc_iteration.RYD_TO_EV, ref_idx, axis=1))


def test_item5_hl_ppm_on_wedge_exact_parity_with_full_bz(monkeypatch):
    from gw import ppm_pipeline as PP, ppm_sigma as ps
    from symmetry_maps.unfold_load import QirrOperator

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    m_w = 12
    grid_w = (3, 1, 1)
    perm_w = np.stack([
        np.arange(m_w, dtype=np.int32),
        np.arange(m_w, dtype=np.int32).reshape(-1, 2)[:, ::-1].ravel(),
    ])
    tables_w = dict(
        irr_idx=np.array([0, 1, 1], np.int32),
        sym_idx=np.array([0, 0, 1], np.int32),
        sym_perm=perm_w,
        L_table=np.zeros((2, m_w, 3)),
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0]]),
        n_sym_spatial=1,
        full_rows=np.array([0, 1], np.int32),
    )
    rw = np.arange(m_w)
    wc_w = -0.02 / (1.0 + (rw[:, None] - rw[None, :]) ** 2)
    om_w = 0.8 + (rw[:, None] + rw[None, :]) / 20.0
    wi_hl = wc_w * om_w ** 2 / (om_w ** 2 - 9.0)
    v_w = 0.2 * np.eye(m_w)
    put_w = lambda a: jax.device_put(np.broadcast_to(a, (2, m_w, m_w)).astype(np.complex128).copy(), face)
    V_op = QirrOperator(values=put_w(v_w), **tables_w)
    W0_op = QirrOperator(values=put_w(v_w + wc_w), **tables_w)
    Wp_op = QirrOperator(values=put_w(v_w + wi_hl), **tables_w)

    captured: list = []
    plan_stub = SimpleNamespace(enabled=False, n_brackets=1, bounds=((0, 4),), counts=(4,))
    monkeypatch.setattr(PP, "plan_sigma_band_brackets", lambda *a, **k: plan_stub)
    monkeypatch.setattr(PP, "band_count_point", lambda a, i: a[i])
    monkeypatch.setattr(PP, "_fit_head_correction", lambda *a, **k: None)
    monkeypatch.setattr(PP, "_compute_analytic_head_diag", lambda *a, **k: None)
    monkeypatch.setattr(
        PP, "compute_sigma_c_ppm_omega_grid",
        lambda wfns, ppm, *a, **k: (captured.append(ppm), ps.SigmaOmegaResult(np.zeros((1, 1, 1, 1)), band_axis=None, efermi_ry=0.0))[1],
    )
    meta_hl = SimpleNamespace(kgrid=grid_w, n_rmu=m_w, mu_solve_extent=m_w, mu_active_mask=np.ones(m_w, bool))
    cfg_hl = SimpleNamespace(
        do_screened=True, compute_mode=SimpleNamespace(ppm_model="hl", value="hl_ppm"),
        ppm=SimpleNamespace(omega_p=3.0, fallback_omega=2.0),
        debug=SimpleNamespace(sigma_omega_grid_debug=True, sigma_freq_debug_output=False),
        omega_grid_ry=np.array([0.2]), sigma=None, mpa=None,
        screening=SimpleNamespace(diagrams="w_rpa"), sc_coarse_windows_ev=None,
    )
    # 1. Wedge HL-PPM run stays on the wedge (q_wedge is not None, shape[0] == 2).
    PP.compute_ppm_sigma_pipeline(
        wfns=SimpleNamespace(), V_q=V_op, W_static_q=W0_op, W_probe_q=Wp_op,
        quad=SimpleNamespace(node_count=3), config=cfg_hl, meta=meta_hl, mesh_xy=mesh,
        head_resolver=None, band_slices=None, wfn=SimpleNamespace(num_electrons=2),
        sym=SimpleNamespace(trs_allowed=True), consume_screening=False,
        print_fn=lambda *a: None,
    )
    ppm_wedge = captured[-1]
    assert ppm_wedge.q_wedge is not None and int(ppm_wedge.Omega_q.shape[0]) == 2

    # 2. Full-BZ HL-PPM reference run (whole_zone) matches unfolded wedge poles identically!
    PP.compute_ppm_sigma_pipeline(
        wfns=SimpleNamespace(),
        V_q=QirrOperator.whole_zone(V_op.unfold(mesh)),
        W_static_q=QirrOperator.whole_zone(W0_op.unfold(mesh)),
        W_probe_q=QirrOperator.whole_zone(Wp_op.unfold(mesh)),
        quad=SimpleNamespace(node_count=3), config=cfg_hl, meta=meta_hl, mesh_xy=mesh,
        head_resolver=None, band_slices=None, wfn=SimpleNamespace(num_electrons=2),
        sym=SimpleNamespace(trs_allowed=True), consume_screening=False,
        print_fn=lambda *a: None,
    )
    ppm_full = captured[-1]
    assert ppm_full.q_wedge is None and int(ppm_full.Omega_q.shape[0]) == 3
    b_unfolded = np.asarray(QirrOperator(values=ppm_wedge.B_q, **tables_w).unfold(mesh))
    wc0_unfolded = np.asarray(QirrOperator(values=ppm_wedge.Wc0_q, **tables_w).unfold(mesh))
    np.testing.assert_allclose(b_unfolded, np.asarray(ppm_full.B_q), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(wc0_unfolded, np.asarray(ppm_full.Wc0_q), atol=1e-13, rtol=1e-13)


# ===========================================================================
# Item 6: bse_setup face batch/room/admit, vq_interp vectorized lookup,
#         absorption_haydock progress + timing, downfold_run hoisted chunk & band_range
# ===========================================================================


def test_item6_bse_setup_face_explicit_batch_and_output_room_cap(monkeypatch):
    from bandstructure import bse_setup
    from common import gpu_utils
    from common.collectives import device_put_process_local
    from isdf.galerkin import NodalInterp

    mesh = _mesh2x2()
    rng = np.random.default_rng(3196)
    nk_co, nb_co, rank, ns, n_mu = 4, 6, 16, 1, 16
    c_np = np.zeros((nk_co, nb_co, rank), dtype=np.complex128)
    for k in range(nk_co):
        q_m, _ = np.linalg.qr(rng.standard_normal((rank, nb_co)) + 1j * rng.standard_normal((rank, nb_co)))
        c_np[k] = q_m.T
    enk_np = np.linspace(-1.0, 0.2, nb_co)[:, None] + 0.05 * np.arange(nk_co)[None, :]
    targets_np = rng.standard_normal((nk_co, nb_co, ns * n_mu)) + 1j * rng.standard_normal((nk_co, nb_co, ns * n_mu))
    ctilde_dev = device_put_process_local(c_np, NamedSharding(mesh, P(None, None, ("x", "y"))))
    enk_dev = device_put_process_local(enk_np, NamedSharding(mesh, P()))
    targets_dev = device_put_process_local(targets_np, NamedSharding(mesh, P(None, None, ("x", "y"))))
    b_at_mu = NodalInterp(
        nodal=targets_dev, node_frac=rng.random((n_mu, 3)),
        lattice_bohr=10.0 * np.eye(3, dtype=np.float64), sys_dim=3, nspinor=ns,
    )
    q_list_5 = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.25, 0.0], [0.125, 0.375, 0.0], [-0.25, 0.5, 0.0]])

    # 1. Explicit batch_size=2 on face route MUST be respected (3 chunks of 2, NOT 1 chunk of 5).
    monkeypatch.setattr(bse_setup, "should_force_face_route", lambda *_a, **_k: True)
    logs: list[str] = []
    res = bse_setup.compute_wfns_fi(
        ctilde=ctilde_dev, B_at_mu=b_at_mu, enk_sigma=enk_dev,
        kgrid_co=(2, 2, 1), q_list=q_list_5, band_window_fi=(0, 2),
        mesh_xy=mesh, batch_size=2, log_fn=logs.append,
    )
    assert res.enk_full.shape == (5, 2)
    assert any("3 chunk(s) of 2" in ln for ln in logs), f"expected 3 chunks of 2, got {logs}"

    # 2. Output-carrier room cap caps bs_face when room is tight.
    # per_q face output bytes = 8*2 + 16*2*1*(16//2) = 272 B -> room=1500 B -> 0.35*1500 // 272 = 1!
    logs_tight: list[str] = []
    monkeypatch.setattr(
        gpu_utils,
        "shared_device_room",
        lambda stage: 1500 if "bse_setup" in str(stage) else int(16e9),
    )
    bse_setup.compute_wfns_fi(
        ctilde=ctilde_dev, B_at_mu=b_at_mu, enk_sigma=enk_dev,
        kgrid_co=(2, 2, 1), q_list=q_list_5, band_window_fi=(0, 2),
        mesh_xy=mesh, log_fn=logs_tight.append,
    )
    assert any("5 chunk(s) of 1" in ln for ln in logs_tight), f"expected room-capped bs_face=1, got {logs_tight}"


def test_item6_vq_interp_vectorized_slot_map_parity_and_speed():
    from bse import vq_interp

    # Build a synthetic 2-op (identity + inversion) IBZ symmetry problem with out-of-sphere G_p extensions.
    rng = np.random.default_rng(31962)
    nG = 64
    # Asymmetric GS set so inversion -G produces genuinely new G_p vectors not in GS!
    GS = np.stack([
        rng.integers(-2, 5, size=nG),
        rng.integers(-1, 4, size=nG),
        rng.integers(0, 3, size=nG),
    ], axis=0).astype(np.int64)
    # Deduplicate columns of GS.
    _, uniq_idx = np.unique(GS.T, axis=0, return_index=True)
    GS = np.ascontiguousarray(GS[:, np.sort(uniq_idx)], dtype=np.int64)
    nG = int(GS.shape[1])

    kgrid = (4, 4, 2)
    nq_full = math.prod(kgrid)
    ijk = np.stack(np.unravel_index(np.arange(nq_full), kgrid), axis=-1)
    qfr_full = ijk / np.asarray(kgrid, dtype=np.float64)
    qfr_full = np.where(qfr_full > 0.5, qfr_full - 1.0, qfr_full)

    # Spatial identity + TRS inversion (-I): pair q and -q into stars.
    S_all = np.stack([np.eye(3, dtype=np.float64), -np.eye(3, dtype=np.float64)], axis=0)
    S_inv = S_all.copy()
    irr_idx = np.empty(nq_full, dtype=np.int32)
    sym_idx = np.empty(nq_full, dtype=np.int32)
    parents = []
    lookup = {}
    for q in range(nq_full):
        key = tuple(int(v) for v in ijk[q])
        neg_key = tuple(int((-ijk[q, a]) % kgrid[a]) for a in range(3))
        if key in lookup:
            irr_idx[q], sym_idx[q] = lookup[key]
        else:
            p = len(parents)
            parents.append(q)
            irr_idx[q], sym_idx[q] = p, 0
            lookup[key] = (p, 0)
            if neg_key != key:
                lookup[neg_key] = (p, 1)
    q_irr_frac = qfr_full[parents]

    # Reference nested Python dict loop (exact pre-31.9 algorithm).
    GS_f = GS.astype(np.float64)
    g_lut = {tuple(int(x) for x in GS[:, g]): g for g in range(nG)}
    g_list = [GS[:, g].astype(np.int64) for g in range(nG)]
    slot_ref = np.empty((nq_full, nG), dtype=np.int32)
    for q in range(nq_full):
        p, s = int(irr_idx[q]), int(sym_idx[q])
        Gp = np.rint((S_inv[s] @ (qfr_full[q][:, None] + GS_f)) - q_irr_frac[p][:, None]).astype(np.int64)
        for g in range(nG):
            gt = (int(Gp[0, g]), int(Gp[1, g]), int(Gp[2, g]))
            idx_g = g_lut.get(gt)
            if idx_g is None:
                idx_g = len(g_list)
                g_lut[gt] = idx_g
                g_list.append(Gp[:, g])
            slot_ref[q, g] = idx_g
    GS_ext_ref = np.ascontiguousarray(np.stack(g_list, axis=1), dtype=np.int64)

    # Call vq_interp._prepare_ibz_plan directly and assert bit-exact parity!
    zx = {
        "nq": len(parents),
        "nk": nq_full,
        "kgrid": np.asarray(kgrid, dtype=np.int64),
        "qfr": q_irr_frac,
        "qfr_full": qfr_full,
        "sym_matrices": np.eye(3, dtype=np.int64)[None, :, :],
        "qirr_tables": SimpleNamespace(
            n_sym_spatial=1,
            irr_idx_q=irr_idx,
            sym_idx_q=sym_idx,
            q_irr_frac=q_irr_frac,
        ),
    }
    plan = vq_interp._prepare_ibz_plan(zx, GS)
    assert plan is not None
    np.testing.assert_array_equal(plan["slot_map"], slot_ref)
    np.testing.assert_array_equal(plan["GS_ext"], GS_ext_ref)
    assert plan["GS_ext"].shape[1] > nG  # verified extension path exercised!

    # Speed check on larger (nq_full=512, nG=128) grid: vectorized lookup runs << 0.5 s!
    kgrid_big = (8, 8, 8)
    nq_big = 512
    ijk_big = np.stack(np.unravel_index(np.arange(nq_big), kgrid_big), axis=-1)
    qfr_big = ijk_big / np.asarray(kgrid_big, dtype=np.float64)
    qfr_big = np.where(qfr_big > 0.5, qfr_big - 1.0, qfr_big)
    irr_big = np.empty(nq_big, dtype=np.int32)
    sym_big = np.empty(nq_big, dtype=np.int32)
    par_big, lut_big = [], {}
    for q in range(nq_big):
        key = tuple(int(v) for v in ijk_big[q])
        neg_key = tuple(int((-ijk_big[q, a]) % kgrid_big[a]) for a in range(3))
        if key in lut_big:
            irr_big[q], sym_big[q] = lut_big[key]
        else:
            p = len(par_big)
            par_big.append(q)
            irr_big[q], sym_big[q] = p, 0
            lut_big[key] = (p, 0)
            if neg_key != key:
                lut_big[neg_key] = (p, 1)
    GS_big = np.stack([
        rng.integers(-4, 5, size=128),
        rng.integers(-4, 5, size=128),
        rng.integers(-4, 5, size=128),
    ], axis=0).astype(np.int64)
    _, u_big = np.unique(GS_big.T, axis=0, return_index=True)
    GS_big = np.ascontiguousarray(GS_big[:, np.sort(u_big)], dtype=np.int64)
    zx_big = {
        "nq": len(par_big),
        "nk": nq_big,
        "kgrid": np.asarray(kgrid_big, dtype=np.int64),
        "qfr": qfr_big[par_big],
        "qfr_full": qfr_big,
        "sym_matrices": np.eye(3, dtype=np.int64)[None, :, :],
        "qirr_tables": SimpleNamespace(
            n_sym_spatial=1,
            irr_idx_q=irr_big,
            sym_idx_q=sym_big,
            q_irr_frac=qfr_big[par_big],
        ),
    }
    t0 = time.perf_counter()
    plan_big = vq_interp._prepare_ibz_plan(zx_big, GS_big)
    dt_big = time.perf_counter() - t0
    assert plan_big is not None and dt_big < 0.5, f"vectorized _prepare_ibz_plan took {dt_big:.3f} s"


def test_item6_haydock_progress_callback_and_timing(caplog):
    from bse import absorption_haydock as ah

    # Verify haydock_recursion_block emits throttled progress callback + bit-exact parity.
    rng = np.random.default_rng(31963)
    n = 16
    H = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H = 0.5 * (H + H.conj().T)
    H_j = jnp.asarray(H)
    d = jnp.asarray(rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n)))

    def _mv(x):
        return x @ H_j.T

    with caplog.at_level(logging.INFO, logger="lorrax.bse.haydock"):
        a_log, b_log, n_log = ah.haydock_recursion_block(_mv, d, 40)
        jax.block_until_ready((a_log, b_log, n_log))
    a_ref, b_ref, n_ref = ah.haydock_recursion_block(_mv, d, 40, progress_stride=0)
    np.testing.assert_allclose(np.asarray(a_log), np.asarray(a_ref), atol=1e-14)
    np.testing.assert_allclose(np.asarray(b_log), np.asarray(b_ref), atol=1e-14)
    np.testing.assert_allclose(np.asarray(n_log), np.asarray(n_ref), atol=1e-14)
    msgs = [r.message for r in caplog.records if "[haydock]" in r.message]
    assert len(msgs) == 20, f"expected 20 throttled progress lines for n_iter=40 (stride=2), got {len(msgs)}"
    assert "40/40" in msgs[-1]


def test_item6_downfold_run_hoisted_chunk_and_band_range_inspect():
    import inspect
    from gw import downfold_run

    src = inspect.getsource(downfold_run)
    # Verify band_range=(b_lo, b_hi) restored and band_chunk aligned to mesh_divisor(mesh_xy).
    assert "band_range=(b_lo, b_hi)" in src
    assert "band_range=(b_lo, b_lo + nb_win_pad)" not in src
    # Verify both zeta transport loops resolve zeta_chunk_bytes ONCE before the for-q loop.
    assert src.count("chunk_bytes=zeta_chunk_bytes") >= 2


# ===========================================================================
# Item 7: gpu_utils outside_reader, matmul bucketed room_cap, plan.py retry
#         cache & small-matrix floor, minimax analytic_line panel cap
# ===========================================================================


def test_item7_gpu_utils_outside_reader_matmul_buckets_plan_and_minimax(monkeypatch):
    import distrib_la
    from common import gpu_utils
    mm = importlib.import_module("distrib_la.matmul")
    pm = importlib.import_module("distrib_la.plan")
    from lxkit import memory
    from minimax import analytic_line

    # 1. gpu_utils.resolve_device_budget_gb passes outside_reader on GPU backend.
    captured_resolve: dict = {}
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(local_hardware_id=2)])
    import runtime.xla_memory as xm
    monkeypatch.setattr(xm, "device_total_bytes", lambda o: 80e9)
    monkeypatch.setattr(xm, "outside_pool_bytes", lambda o: float(3_000_000_000 + o))
    monkeypatch.setattr(
        memory, "resolve",
        lambda deck, linalg, **kw: (captured_resolve.update(kw), 70e9)[1],
    )
    assert gpu_utils.resolve_device_budget_gb(0.0, "auto") == pytest.approx(70.0)
    assert callable(captured_resolve.get("outside_reader"))
    assert captured_resolve["outside_reader"]() == pytest.approx(3_000_000_002.0)

    # 2. distrib_la/matmul._panel_budget_bytes snaps room_cap to power-of-2 buckets {64 MiB .. 2 GiB}.
    px = py = 24
    m, k, n = 250560, 250560, 240
    # Fluctuating live room around 1.0..1.2 GiB stays pinned to 64 MiB (zero recompile!).
    c1 = mm._panel_budget_bytes(16, 2, (2, m, k), (2, k, n), m, n, px, py, room=1 * GIB)
    c2 = mm._panel_budget_bytes(16, 2, (2, m, k), (2, k, n), m, n, px, py, room=int(1.2 * GIB))
    assert c1 == c2 == 64 * MIB
    assert mm._panel_budget_bytes(16, 2, (2, m, k), (2, k, n), m, n, px, py, room=2 * GIB) == 128 * MIB
    assert mm._panel_budget_bytes(16, 2, (2, m, k), (2, k, n), m, n, px, py, room=4 * GIB) == 256 * MIB

    # 3. plan._speed_prefers_distributed small-matrix single-node floor (n < 4096, ranks <= 4).
    for op in ("eigh", "solve_lu", "cholesky", "matmul"):
        pref_sm, _, _ = pm._speed_prefers_distributed(1, 2000, 4, np.complex128, op=op, per_node=4)
        assert pref_sm is False, f"{op} n=2000 P=4 single-node must stay local-batch"
    # n >= 4096 on P=4 or P >= 9 stays governed by calibrated eta_mp.
    pref_lg, _, _ = pm._speed_prefers_distributed(1, 8192, 4, np.complex128, op="solve_lu", per_node=4)
    assert pref_lg is True
    pref_p9, _, _ = pm._speed_prefers_distributed(1, 2000, 9, np.complex128, op="matmul", per_node=4)
    assert pref_p9 is True

    # 4. plan.py retry path routes through _executable(retry, ops) (cached in _EXECUTABLES).
    import inspect
    plan_src = inspect.getsource(pm.Plan)
    assert "_executable(retry, ops)" in plan_src
    assert "retry.lower(*ops).compile()" not in plan_src

    # 5. minimax.analytic_line caps high <= 1 << 20 with explicit RuntimeError gate.
    rule_ok = analytic_line.make_rule(span=2.0, height=0.5, tolerance=1e-6)
    assert rule_ok.panels >= 1 and rule_ok.node_count == rule_ok.order * rule_ok.panels
    with pytest.raises(RuntimeError, match="GATE minimax_analytic_line_panels"):
        analytic_line.make_rule(span=1e8, height=1e-6, tolerance=1e-12, orders=(4,))
