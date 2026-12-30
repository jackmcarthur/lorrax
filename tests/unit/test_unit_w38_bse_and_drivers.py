"""Wave 38 unit tests for Builder B4 (BSE, GMRES, Bandstructure & TDGW fixes).

Covers:
1. P0-1: ``bse.vq_interp.prepare_coarse`` preserves ``RoomExhausted`` (zero
   ``GATE distrib_la_room`` crash), honors ``LORRAX_FORCE_DISTRIBUTED_LA=1`` in
   ``_prepare_coarse_split_kernel``, bounds ``_FIT_COL_COMPILED_CACHE`` with LRU
   eviction (max 32), and prunes dead post-loop ``_refit_pad_z_r_fn`` branch.
2. P0-2: ``bse.bse_gmres.gmres_solve_block`` extracts static ``Mesh`` before
   entering ``@jit`` so ``all_ranks_agree(ok2, mesh)`` actually fires in
   ``_block_qr_row_block``, and ``_svqb_once`` broadcasts degenerate SVQB
   eigenpairs from rank 0 across ``mesh.axis_names``.
3. P1-1: ``bse.bse_gmres._get_deflation_arnoldi`` and
   ``_get_block_deflation_arnoldi`` hoist ``_BoundArnoldi``/``_BoundBlockArnoldi``
   to module level, survive value-equal bound-method GC (``del m1; gc.collect()``),
   wire ``_ARNOLDI_CACHE_MAXSIZE``, and maintain true LRU order on fallback caches.
4. P1-2: ``bse.bse_stack_matvec._make_w`` / ``_w_plan`` never call
   ``device_budget_bytes()`` when ``memory.run()`` lacks ``"budget"``, and
   ``build_bse_stack_matvec`` / ``build_bse_stack_pair_matvec`` /
   ``build_bse_stack_matvec_full`` forward optional ``admit_room_bytes``.
5. P1-3: ``tdagw.model.load_td_model`` consumes ``W_q`` (``consume_W_q=True``)
   and compresses real ``W_R``; ``bse_davidson_helpers.payload_w_r`` and
   ``exciton_bands`` room-guard ``maybe_real_w_r`` and explicitly ``.delete()``
   replaced ``complex128`` ``W_R`` buffers.
6. ROCm ``zheevd`` pad-diagonal fix: ``bandstructure.fh_interp._dist_gram_and_fH_kernel``
   stamps strictly distinct increasing spread sentinels above the Gershgorin bound
   on pad diagonals ``r == c >= nb_co``, cleanly ignored by ``[:nb_co]`` slicing.
7. P2-2 & P2-3: ``bandstructure.orbital`` post-solve room refresh / room=0 clamp
   and ``solvers.bse_sp_davidson._solve_triangular_np`` monotone residual guard.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
import gc
import os
from pathlib import Path
from types import SimpleNamespace
import weakref

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO = Path(__file__).resolve().parents[2]


def _mesh2x2() -> Mesh:
    devs = jax.devices("cpu")[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


def _mesh1x1() -> Mesh:
    dev = jax.devices("cpu")[0]
    return Mesh(np.array([[dev]]), ("x", "y"))


def _cgrand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. P0-1: vq_interp RoomExhausted preservation, LORRAX_FORCE_DISTRIBUTED_LA,
#    bounded _FIT_COL_COMPILED_CACHE LRU, and dead L4979-4980 cleanup
# ---------------------------------------------------------------------------

def test_p0_1_vq_interp_room_exhausted_force_distrib_and_lru_cache(monkeypatch):
    """prepare_coarse preserves RoomExhausted, honors LORRAX_FORCE_DISTRIBUTED_LA, and bounds cache."""
    from bse import vq_interp as V
    from common.collectives import device_put_process_local
    from distrib_la import RoomExhausted

    mesh = _mesh2x2()
    rng = np.random.default_rng(3801)
    nq, n_mu, ngk = 4, 4, 6
    bvec = np.diag([1.0, 1.0, 0.5])
    qfr = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [0.75, 0.0, 0.0]],
        dtype=np.float64,
    )
    millers = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int64,
    )
    gvec = np.broadcast_to(millers.T[None], (nq, 3, ngk)).copy()
    ngk_arr = np.full(nq, ngk, dtype=np.int64)
    zg = _cgrand(rng, nq, n_mu, ngk)

    class _MemZGTiles:
        def __init__(self, arr):
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype

        def read_q_slab(self, q0: int, nb: int, *, sharding):
            return device_put_process_local(self._arr[q0:q0 + nb], sharding)

        def __getitem__(self, item):
            return self._arr[item]

    c_mats = []
    for _ in range(nq):
        m = _cgrand(rng, n_mu, n_mu)
        c_mats.append(m.conj().T @ m + 0.5 * np.eye(n_mu))
    C_q_dev = device_put_process_local(
        np.stack(c_mats, axis=0), NamedSharding(mesh, P(None, "x", "y")),
    )
    zx = {
        "nq": nq, "nk": nq, "n_mu": n_mu, "n_mu_logical": n_mu,
        "ngkmax": ngk, "ngk": ngk_arr, "gvec": gvec, "ZG": _MemZGTiles(zg),
        "qfr": qfr, "bvec": bvec, "adot": np.eye(3, dtype=np.float64),
        "rmu_frac": rng.uniform(0.0, 1.0, size=(n_mu, 3)), "celvol": 100.0,
        "kgrid": np.array([4, 1, 1], dtype=np.int64),
        "zeta_cutoff": 2.0,
    }

    # (a) room_bytes=0 MUST preserve RoomExhausted into _prepare_coarse_split_kernel
    #     instead of converting it to int(0) and crashing with GATE distrib_la_room!
    seen_room_eigh = []
    orig_split = V._prepare_coarse_split_kernel

    def _spy_split(*args, **kwargs):
        seen_room_eigh.append(args[10])
        return orig_split(*args, **kwargs)

    V._prepare_coarse_split_kernel.cache_clear()
    V._FIT_COL_COMPILED_CACHE.clear()
    monkeypatch.setattr(V, "_prepare_coarse_split_kernel", _spy_split)
    try:
        prep = V.prepare_coarse(
            zx, C_q_dev, mesh, q_chunk=2, eigh_backend="auto",
            keep_host_mirrors=False, room_bytes=0,
        )
        assert prep["V_SRc"].shape == (nq, n_mu, n_mu)
        assert len(seen_room_eigh) == 1
        assert isinstance(seen_room_eigh[0], RoomExhausted), (
            f"expected RoomExhausted, got {type(seen_room_eigh[0])}: {seen_room_eigh[0]!r}"
        )
    finally:
        monkeypatch.setattr(V, "_prepare_coarse_split_kernel", orig_split)
        V._prepare_coarse_split_kernel.cache_clear()

    # (b) LORRAX_FORCE_DISTRIBUTED_LA=1 MUST prevent backend="off"/batch_reshard override!
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    V._prepare_coarse_split_kernel.cache_clear()
    try:
        compute_S_forced, _, _ = V._prepare_coarse_split_kernel(
            mesh, 2, 16, 16, 8, 8, False, float(V.EPS_TIK),
            "auto", "auto", 256 << 20, 256 << 20, True,
        )
        assert compute_S_forced.lu_plan is not None
        assert compute_S_forced.lu_plan.backend == "native2d"
        assert compute_S_forced.lu_plan.batched_route != "batch_reshard"

        compute_S_forced_br, _, _ = V._prepare_coarse_split_kernel(
            mesh, 2, 16, 16, 8, 8, False, float(V.EPS_TIK),
            "auto", "batch_reshard", 256 << 20, 256 << 20, True,
        )
        assert compute_S_forced_br.lu_plan is not None
        assert compute_S_forced_br.lu_plan.backend == "native2d"

        monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
        compute_S_fast, _, _ = V._prepare_coarse_split_kernel(
            mesh, 2, 16, 16, 8, 8, False, float(V.EPS_TIK),
            "auto", "auto", 256 << 20, 256 << 20, False,
        )
        assert compute_S_fast.lu_plan is not None
        assert compute_S_fast.lu_plan.batched_route == "batch_reshard"
    finally:
        monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
        V._prepare_coarse_split_kernel.cache_clear()

    # (c) _FIT_COL_COMPILED_CACHE is a bounded OrderedDict (max 32 entries) and dead
    #     L4979-4980 post-loop _refit_pad_z_r_fn call is removed from refit_vq_batch.
    assert isinstance(V._FIT_COL_COMPILED_CACHE, OrderedDict)
    assert V._FIT_COL_COMPILED_CACHE_MAXSIZE == 32
    src = (REPO / "src" / "bse" / "vq_interp.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    refit_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "refit_vq_batch")
    dead_calls = [
        n for n in ast.walk(refit_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_refit_pad_z_r_fn"
    ]
    assert dead_calls == [], f"dead _refit_pad_z_r_fn call still present in refit_vq_batch: {dead_calls}"


# ---------------------------------------------------------------------------
# 2. P0-2: bse_gmres gmres_solve_block threads static Mesh into _block_qr_row_block
#    so all_ranks_agree fires and degenerate SVQB eigenvectors broadcast from rank 0
# ---------------------------------------------------------------------------

def test_p0_2_bse_gmres_block_threads_static_mesh_and_broadcasts_svqb(monkeypatch):
    """gmres_solve_block passes static Mesh into _block_qr_row_block and broadcasts SVQB eigenpairs."""
    from functools import partial
    from bse import bse_gmres as BG
    from common.collectives import device_put_process_local, gather_to_host
    import distrib_la

    mesh = _mesh2x2()
    rng = np.random.default_rng(3802)

    # (a) Spy on all_ranks_agree and _r0_broadcast_pair_fn during gmres_solve_block!
    agree_meshes = []
    bcast_meshes = []
    orig_agree = distrib_la.all_ranks_agree
    orig_bcast = BG._r0_broadcast_pair_fn

    def _spy_agree(flag, m):
        agree_meshes.append(m)
        return orig_agree(flag, m)

    def _spy_bcast(m):
        bcast_meshes.append(m)
        return orig_bcast(m)

    monkeypatch.setattr(distrib_la, "all_ranks_agree", _spy_agree)
    monkeypatch.setattr(BG, "_r0_broadcast_pair_fn", _spy_bcast)

    nc, nv, nk = 4, 4, 2
    n_tot = nc * nv * nk
    a_m = _cgrand(rng, n_tot, n_tot) * 0.03
    h_tda = 0.5 * (a_m + a_m.conj().T) + np.diag(np.linspace(1.0, 4.0, n_tot))
    z = np.complex128(0.45 + 0.3j)
    b0 = _cgrand(rng, 2, nc, nv, nk)
    # Degenerate/rank-deficient RHS triggers SVQB lucky-breakdown path!
    b_deg = np.stack([b0[0], b0[1], 0.5 * b0[0] - 0.25j * b0[1], np.zeros_like(b0[0])], axis=0)
    b_deg_d = device_put_process_local(b_deg, NamedSharding(mesh, P(None, "x", "y", None)))
    d_tda_d = device_put_process_local(
        np.diag(h_tda).reshape(nc, nv, nk), NamedSharding(mesh, P("x", "y", None)),
    )
    h_tda_d = device_put_process_local(h_tda, NamedSharding(mesh, P()))

    def _mv_tda(x, ho):
        return (x.reshape(x.shape[0], -1) @ ho.T).reshape(x.shape)

    x_deg, _ = BG.gmres_solve_block(
        _mv_tda, b_deg_d, d_tda_d, z, (h_tda_d,), 24, 1e-12, rhs_axis=0,
    )
    # Static Mesh MUST have been threaded through into all_ranks_agree & SVQB broadcast!
    assert len(agree_meshes) >= 1 and all(m is mesh for m in agree_meshes)
    assert len(bcast_meshes) >= 1 and all(m is mesh for m in bcast_meshes)
    ref_deg = np.linalg.solve(
        z * np.eye(n_tot) - h_tda, b_deg.reshape(4, n_tot).T,
    ).T.reshape(b_deg.shape)
    np.testing.assert_allclose(gather_to_host(x_deg), ref_deg, rtol=1e-11, atol=1e-11)

    # (b) Inject rank-divergent eigenvector signs into eigh_local on a degenerate block;
    #     _block_qr_row_block(..., mesh=mesh) MUST broadcast rank 0's (lam, u) so all
    #     shards agree bit-for-bit and reconstruct W_blk accurately!
    monkeypatch.setattr(distrib_la, "all_ranks_agree", orig_agree)
    monkeypatch.setattr(BG, "_r0_broadcast_pair_fn", orig_bcast)
    orig_eigh = BG.eigh_local

    def _sign_divergent_eigh(g):
        lam, u = orig_eigh(g)

        def _flip(l_in, u_in):
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            sign = jnp.where(is_r0, 1.0, -1.0).astype(u_in.dtype)
            return l_in, u_in * sign

        flip_fn = jax.shard_map(
            _flip, mesh=mesh, in_specs=(P(), P()), out_specs=(P(), P()), check_vma=False,
        )
        return flip_fn(lam, u)

    monkeypatch.setattr(BG, "eigh_local", _sign_divergent_eigh)
    w_base = _cgrand(rng, 2, nc, nv, nk)
    w_dep = np.stack([w_base[0], w_base[1], w_base[0] + 0.5j * w_base[1], np.zeros_like(w_base[0])], axis=0)
    w_dep_d = device_put_process_local(w_dep, NamedSharding(mesh, P(None, "x", "y", None)))
    q_d, r_d = jax.jit(partial(BG._block_qr_row_block, mesh=mesh))(w_dep_d)
    # Every device shard of R must be bit-identical to shard 0 (rank-0 broadcast succeeded).
    r_shards = [np.asarray(s.data) for s in r_d.addressable_shards]
    for sh_arr in r_shards[1:]:
        np.testing.assert_array_equal(sh_arr, r_shards[0])
    q_np = gather_to_host(q_d).reshape(4, -1)
    r_np = np.asarray(r_d)
    np.testing.assert_allclose(r_np.T @ q_np, w_dep.reshape(4, -1), atol=1e-12)


# ---------------------------------------------------------------------------
# 3. P1-1: Value-equal bound methods survive del m1; gc.collect(),
#    hoisted _BoundArnoldi/_BoundBlockArnoldi, _ARNOLDI_CACHE_MAXSIZE, fallback LRU
# ---------------------------------------------------------------------------

def test_p1_1_arnoldi_value_equal_bound_methods_and_fallback_lru(monkeypatch):
    """Value-equal bound methods survive del m1; gc.collect() and fallback cache is true LRU."""
    from bse import bse_gmres as BG

    # Hoisted module-level wrapper classes (no per-call class allocation).
    assert isinstance(BG._BoundArnoldi, type)
    assert isinstance(BG._BoundBlockArnoldi, type)

    class _Op:
        def __init__(self, scale: float):
            self.scale = scale

        def mv(self, x, *_ops):
            return self.scale * x

    op = _Op(2.5)
    seed = jnp.ones((2, 1, 2, 2, 1), dtype=jnp.complex128)
    seeds_blk = jnp.ones((2, 2, 2, 2, 1), dtype=jnp.complex128)
    diag = jnp.ones((2, 1, 2, 2, 1), dtype=jnp.complex128)
    z = jnp.asarray(0.5j, dtype=jnp.complex128)

    # Single-vector Arnoldi: m1 == m2, m1 is not m2 -> drop f1, look up via m2, drop m1!
    m1 = op.mv
    m2 = op.mv
    assert m1 == m2 and m1 is not m2
    f1 = BG._get_deflation_arnoldi(m1, seed, n_arnoldi=2)
    assert type(f1) is BG._BoundArnoldi
    del f1
    gc.collect()
    f2 = BG._get_deflation_arnoldi(m2, seed, n_arnoldi=2)
    assert type(f2) is BG._BoundArnoldi
    m1_ref = weakref.ref(m1)
    del m1
    gc.collect()
    # f2 MUST pin m1 (the exact object captured by _resolve_mv), not m2!
    assert m1_ref() is not None
    v_out, h_out = f2(seed, diag, z, ())
    assert v_out.shape[0] == 3 and h_out.shape == (3, 2)
    del f2, m2
    gc.collect()
    assert m1_ref() is None

    # Block Arnoldi: identical value-equal bound-method scenario!
    bm1 = op.mv
    bm2 = op.mv
    assert bm1 == bm2 and bm1 is not bm2
    bf1 = BG._get_block_deflation_arnoldi(bm1, seeds_blk, n_steps=1)
    assert type(bf1) is BG._BoundBlockArnoldi
    del bf1
    gc.collect()
    bf2 = BG._get_block_deflation_arnoldi(bm2, seeds_blk, n_steps=1)
    assert type(bf2) is BG._BoundBlockArnoldi
    bm1_ref = weakref.ref(bm1)
    del bm1
    gc.collect()
    assert bm1_ref() is not None
    bv_out, bh_out = bf2(seeds_blk, diag, ())
    assert bv_out.shape[0] == 4 and bh_out.shape == (4, 2)
    del bf2, bm2
    gc.collect()
    assert bm1_ref() is None
    assert len(BG._ARNOLDI_CACHE) == 0
    assert len(BG._BLOCK_ARNOLDI_CACHE) == 0

    # Fallback cache true LRU + _ARNOLDI_CACHE_MAXSIZE wiring using non-weakrefable callables.
    class _NoWeakOp:
        __slots__ = ("scale",)

        def __init__(self, scale: float):
            self.scale = scale

        def __call__(self, x, *_ops):
            return self.scale * x

    monkeypatch.setattr(BG, "_ARNOLDI_CACHE_MAXSIZE", 2)
    BG._ARNOLDI_FALLBACK_CACHE.clear()
    BG._BLOCK_ARNOLDI_FALLBACK_CACHE.clear()
    try:
        a, b, c = _NoWeakOp(1.0), _NoWeakOp(2.0), _NoWeakOp(3.0)
        BG._get_deflation_arnoldi(a, seed, n_arnoldi=1)
        BG._get_deflation_arnoldi(b, seed, n_arnoldi=1)
        # Touch `a` so `b` becomes least-recently-used!
        BG._get_deflation_arnoldi(a, seed, n_arnoldi=1)
        BG._get_deflation_arnoldi(c, seed, n_arnoldi=1)
        assert len(BG._ARNOLDI_FALLBACK_CACHE) == 2
        assert a in BG._ARNOLDI_FALLBACK_CACHE and c in BG._ARNOLDI_FALLBACK_CACHE
        assert b not in BG._ARNOLDI_FALLBACK_CACHE

        BG._get_block_deflation_arnoldi(a, seeds_blk, n_steps=1)
        BG._get_block_deflation_arnoldi(b, seeds_blk, n_steps=1)
        BG._get_block_deflation_arnoldi(a, seeds_blk, n_steps=1)
        BG._get_block_deflation_arnoldi(c, seeds_blk, n_steps=1)
        assert len(BG._BLOCK_ARNOLDI_FALLBACK_CACHE) == 2
        assert a in BG._BLOCK_ARNOLDI_FALLBACK_CACHE and c in BG._BLOCK_ARNOLDI_FALLBACK_CACHE
        assert b not in BG._BLOCK_ARNOLDI_FALLBACK_CACHE
    finally:
        BG._ARNOLDI_FALLBACK_CACHE.clear()
        BG._BLOCK_ARNOLDI_FALLBACK_CACHE.clear()


# ---------------------------------------------------------------------------
# 4. P1-2: bse_stack_matvec._make_w never calls device_budget_bytes() without
#    run budget, and build_bse_stack_* forward admit_room_bytes
# ---------------------------------------------------------------------------

def test_p1_2_bse_stack_matvec_no_budget_collective_and_admit_room_forwarding(monkeypatch):
    """_make_w/_w_plan never call device_budget_bytes() without run budget; builders forward admit_room_bytes."""
    from bse import bse_stack_matvec as bsm
    from common import gpu_utils
    from lxkit import memory

    mesh = _mesh1x1()
    admit_calls: list[tuple[str, object]] = []

    def _forbid_budget():
        raise AssertionError("device_budget_bytes() collective must NOT be called when memory.run() lacks budget!")

    monkeypatch.setattr(memory, "run", lambda: {})
    monkeypatch.setattr(bsm, "device_budget_bytes", _forbid_budget)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", _forbid_budget)
    monkeypatch.setattr(memory, "book", lambda *_a, **_k: None)
    monkeypatch.setattr(memory, "admit", lambda stage, _p, room, **_k: admit_calls.append((stage, room)))

    # 1) No budget in memory.run() and admit_room_bytes=None -> zero device_budget_bytes(),
    #    zero memory.admit() calls at both build time AND trace time!
    w_term = bsm.make_w_term(mesh, 1, 1, 1)
    _mv1 = bsm.build_bse_stack_matvec(mesh, 1, 1, 1)
    _mv2 = bsm.build_bse_stack_pair_matvec(mesh, 1, 1, 1)
    _mv3 = bsm.build_bse_stack_matvec_full(mesh, 1, 1, 1)
    assert _mv1 is not None and _mv2 is not None and _mv3 is not None

    X = jax.device_put(jnp.ones((1, 2, 2, 1), dtype=jnp.complex128), NamedSharding(mesh, P(None, "x", "y", None)))
    psi_c = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, None, None, "x")))
    psi_v = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, None, None, "y")))
    W_R = jax.device_put(jnp.ones((2, 2, 1, 1, 1), dtype=jnp.float64), NamedSharding(mesh, P("x", "y", None, None, None)))
    out = jax.jit(w_term)(X, psi_c, psi_v, W_R)
    assert out.shape == X.shape
    assert admit_calls == []

    # 2) Explicit admit_room_bytes forwards through build_bse_stack_matvec / pair / full into memory.admit!
    pc_yx = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, "x", None, "y")))
    pv_xy = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, "y", None, "x")))
    eps = jax.device_put(jnp.ones((1, 2), dtype=jnp.float64), NamedSharding(mesh, P(None, None)))
    V_q0 = jax.device_put(jnp.ones((2, 2), dtype=jnp.complex128), NamedSharding(mesh, P("x", "y")))

    custom_room = float(4 << 30)
    admit_calls.clear()
    mv_tda = bsm.build_bse_stack_matvec(mesh, 1, 1, 1, admit_room_bytes=custom_room)
    mv_tda.lower(X, psi_c, psi_v, pc_yx, pv_xy, eps, eps, W_R, V_q0)
    assert any(st == "bse.w_term" and float(rm) == custom_room for st, rm in admit_calls)

    admit_calls.clear()
    s_rep = jax.device_put(jnp.asarray(1.0), NamedSharding(mesh, P()))
    mv_pair = bsm.build_bse_stack_pair_matvec(mesh, 1, 1, 1, admit_room_bytes=custom_room)
    mv_pair.lower(X, s_rep, psi_c, psi_v, psi_c, psi_v, eps, eps, W_R, V_q0)
    assert any(st == "bse.w_term" and float(rm) == custom_room for st, rm in admit_calls)

    admit_calls.clear()
    X_full = jax.device_put(
        jnp.ones((2, 1, 2, 2, 1), dtype=jnp.complex128),
        NamedSharding(mesh, P(None, None, "x", "y", None)),
    )
    mv_full = bsm.build_bse_stack_matvec_full(mesh, 1, 1, 1, admit_room_bytes=custom_room)
    mv_full.lower(X_full, psi_c, psi_v, psi_c, psi_v, eps, eps, W_R, V_q0)
    assert any(st == "bse.w_term" and float(rm) == custom_room for st, rm in admit_calls)


# ---------------------------------------------------------------------------
# 5. P1-3: Room-guarded maybe_real_w_r + explicit .delete() & tdagw consume_W_q=True
# ---------------------------------------------------------------------------

def test_p1_3_room_guarded_maybe_real_w_r_and_tdagw_consume_w_q(tmp_path, monkeypatch):
    """payload_w_r & load_td_model room-guard maybe_real_w_r, release the replaced W_R, and consume W_q."""
    from bse import bse_davidson_helpers as bdh
    from bse import bse_gmres as bgm
    from bse import bse_loading as bl
    from bse import bse_ring_comm as brc
    from bse import bse_stack_matvec as bsm
    from bse import bse_window as bw
    import file_io.restart_bundle as rb
    import gw.gw_config as gwc
    from tdagw import model as tm
    import wfn_loader

    mesh = _mesh1x1()
    sh = brc.make_bse_shardings(mesh)
    rng = np.random.default_rng(3805)
    w_real = rng.standard_normal((2, 2, 1, 1, 1))

    # (a) payload_w_r with generous room compresses complex128 -> float64 and drops its own reference
    #     only: the array stays valid for a caller that shares it between payloads (every Q of
    #     exciton_bands), and is freed when the payload was its one holder.
    monkeypatch.setattr(bsm, "_agreed_w_room_limit", lambda _b: 64 << 20)
    w_old = jax.device_put((w_real + 0.0j).astype(np.complex128), sh.W)
    for _q in range(2):
        data = {"W_R": w_old, "W_q": None}
        out = bdh.payload_w_r(data, mesh, sh, include_W=True)
        assert out.dtype == jnp.float64 and data["W_R"] is out
        np.testing.assert_array_equal(np.asarray(out), w_real)
        assert not w_old.is_deleted()
    freed = weakref.ref(w_old)
    data = {"W_R": w_old, "W_q": None}
    del w_old
    bdh.payload_w_r(data, mesh, sh, include_W=True)
    assert freed() is None

    # (b) payload_w_r with exhausted room (limit=0) skips maybe_real_w_r cleanly (no OOM, not deleted).
    monkeypatch.setattr(bsm, "_agreed_w_room_limit", lambda _b: 0)
    w_keep = jax.device_put((w_real + 0.0j).astype(np.complex128), sh.W)
    data_tight = {"W_R": w_keep, "W_q": None}
    out_tight = bdh.payload_w_r(data_tight, mesh, sh, include_W=True)
    assert out_tight is w_keep and out_tight.dtype == jnp.complex128 and not w_keep.is_deleted()

    # (c) tdagw.model.load_td_model passes consume_W_q=True and compresses residual complex128 W_R!
    monkeypatch.setattr(bsm, "_agreed_w_room_limit", lambda _b: 64 << 20)
    ensure_kwargs = []

    def _spy_ensure(d, include_W, m, *, consume_W_q=False):
        ensure_kwargs.append(bool(consume_W_q))
        return d

    class _FakeWfn:
        def __init__(self, *_a, **_k):
            self.blat = 1.0
            self.bvec = np.eye(3) * 2.0 * np.pi
            self.cell_volume = 100.0
            self.fft_grid = (4, 4, 4)

        def kvecs(self, **_k):
            return np.zeros((1, 3))

        def close(self):
            pass

    w_td_c128 = jax.device_put((w_real + 0.0j).astype(np.complex128), sh.W)
    wq0_stash = jax.device_put(jnp.ones((2, 2), jnp.complex128), sh.V)
    monkeypatch.setattr(rb, "_find_restart_file", lambda _p: str(tmp_path / "restart.h5"))
    monkeypatch.setattr(rb, "read_metadata", lambda _p: {"energies": np.zeros((1, 4)), "centroid_hashes": {}})
    monkeypatch.setattr(rb, "read_coulomb_policy_from_h5", lambda _p: {"sys_dim": 3, "use_bgw_vcoul": "false"})
    monkeypatch.setattr(rb, "read_interaction_gamma", lambda *_a, **_k: jax.device_put(jnp.zeros((2, 2), jnp.complex128), sh.V))
    monkeypatch.setattr(bw, "resolve_n_occ", lambda *_a, **_k: 2)
    monkeypatch.setattr(bgm, "ensure_W_R", _spy_ensure)
    monkeypatch.setattr(gwc.LorraxConfig, "from_input_file", lambda _p: SimpleNamespace(
        paths=SimpleNamespace(wfn_file="WFN.h5", centroids_file="c.txt")))
    monkeypatch.setattr(wfn_loader, "WfnLoader", _FakeWfn)
    monkeypatch.setattr(bl, "load_bse_data_from_restart_sharded", lambda *_a, **_k: {
        "nkx": 1, "nky": 1, "nkz": 1, "n_val": 1, "n_cond": 1, "n_rmu": 2, "n_rmu_pad": 2,
        "psi_v_X": jax.device_put(jnp.zeros((1, 1, 1, 2), jnp.complex128), sh.psi_x),
        "psi_c_X": jax.device_put(jnp.zeros((1, 1, 1, 2), jnp.complex128), sh.psi_x),
        "W_R": w_td_c128, "_W_q0_for_precond": wq0_stash,
        "V_q0": jax.device_put(jnp.ones((2, 2), jnp.complex128), sh.V),
        "g0_X": jax.device_put(jnp.ones((2,), jnp.complex128), NamedSharding(mesh, P("x"))),
        "g0_Y": jax.device_put(jnp.ones((2,), jnp.complex128), NamedSharding(mesh, P("y"))),
    })
    model = tm.load_td_model(str(tmp_path / "cohsex.in"), mesh, bands=(1, 3))
    assert ensure_kwargs == [True]
    assert model["W_R"].dtype == jnp.float64
    assert w_td_c128.is_deleted()
    assert wq0_stash.is_deleted()

    # (d) exciton_bands.py guards maybe_real_w_r with _agreed_w_room_limit and explicit .delete().
    exb_src = (REPO / "src" / "bse" / "exciton_bands.py").read_text(encoding="utf-8")
    assert "_agreed_w_room_limit" in exb_src and "_w_old.delete()" in exb_src


# ---------------------------------------------------------------------------
# 6. Live ROCm zheevd identical pad-diagonal fix in fh_interp.py
# ---------------------------------------------------------------------------

def test_rocm_fh_interp_pad_diagonals_strictly_distinct_and_slicing():
    """fh_interp._dist_gram_and_fH_kernel stamps strictly distinct increasing pad sentinels above Gershgorin bound."""
    from bandstructure import fh_interp
    from common.collectives import device_put_process_local, gather_to_host

    mesh = _mesh2x2()
    rng = np.random.default_rng(3806)
    nk, nb_co, nb_pad, rank = 3, 5, 8, 8
    # Build orthonormal physical rows [:nb_co] and zero pad rows [nb_co:]
    c_np = np.zeros((nk, nb_pad, rank), dtype=np.complex128)
    for k in range(nk):
        q, _ = np.linalg.qr(_cgrand(rng, rank, nb_co))
        c_np[k, :nb_co, :] = q.T
    # Spectral weights bw = sqrt(-f(eps)) > 0 on physical bands, 0 on pad bands
    bw_np = np.zeros((nk, nb_pad), dtype=np.float64)
    bw_np[:, :nb_co] = rng.uniform(0.5, 3.0, size=(nk, nb_co))

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    c_dev = device_put_process_local(c_np, face_sh)
    bw_dev = device_put_process_local(bw_np, rep_sh)

    chunk_fn = fh_interp._dist_gram_and_fH_kernel(mesh, nb_co, 1 << 20, None, weighted=False)
    small_fH_dev, proj_err, *_ = chunk_fn(c_dev, bw_dev)
    assert float(np.asarray(proj_err)) < 1e-13
    small_fH = np.asarray(gather_to_host(small_fH_dev))
    assert small_fH.shape == (nk, nb_pad, nb_pad)

    for k in range(nk):
        hk = small_fH[k]
        # Hermitian across the full padded matrix
        np.testing.assert_allclose(hk, hk.conj().T, atol=1e-13)
        # Pad off-diagonals are exact zero (exact decoupling from physical block)
        np.testing.assert_allclose(hk[nb_co:, :nb_co], 0.0, atol=1e-15)
        np.testing.assert_allclose(hk[:nb_co, nb_co:], 0.0, atol=1e-15)
        pad_block = hk[nb_co:, nb_co:]
        np.testing.assert_allclose(pad_block - np.diag(np.diag(pad_block)), 0.0, atol=1e-15)
        # Pad diagonals MUST be strictly distinct, strictly increasing, and > Gershgorin bound!
        pad_diag = np.diag(pad_block).real
        gersh = float(np.max(np.sum(np.abs(hk[:nb_co, :nb_co]), axis=1)))
        assert np.all(pad_diag > gersh + 1.0), f"pad_diag={pad_diag} not strictly above Gershgorin+1={gersh + 1.0}"
        assert np.all(np.diff(pad_diag) > 1e-6), f"pad_diag not strictly distinct/increasing: {pad_diag}"
        # Slicing [:nb_co] recovers exact physical eigenvalues!
        ev_pad = np.linalg.eigvalsh(hk)
        ev_phys = np.linalg.eigvalsh(hk[:nb_co, :nb_co])
        np.testing.assert_allclose(ev_pad[:nb_co], ev_phys, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 7. P2-2 (orbital post-solve room) & P2-3 (_solve_triangular_np monotone guard)
# ---------------------------------------------------------------------------

def test_p2_2_orbital_post_solve_room_and_p2_3_solve_triangular_monotone_guard(monkeypatch):
    """_solve_triangular_np rejects worsening refinement steps; orbital clamps room=0 and refreshes room."""
    import scipy.linalg as sla
    from bandstructure import orbital as ORB
    from solvers import bse_sp_davidson as spd

    # (a) P2-3: Monotone residual guard rejects a refinement step that worsens ||b - T x||.
    rng = np.random.default_rng(3807)
    n = 6
    T = np.tril(rng.standard_normal((n, n))) + np.diag(np.linspace(1.0, 2.0, n))
    x_true = rng.standard_normal((n, 2))
    B = T @ x_true
    x_good = x_true + 1e-8 * rng.standard_normal((n, 2))
    r_good = float(np.linalg.norm(B - T @ x_good))

    calls = {"n": 0}

    def _worsening_solve(t_in, b_in, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return x_good.copy()
        # Inject a giant corrupt refinement step that increases residual norm!
        return np.ones_like(b_in) * 1e3

    monkeypatch.setattr(sla, "solve_triangular", _worsening_solve)
    x_out = spd._solve_triangular_np(T, B, lower=True)
    np.testing.assert_array_equal(x_out, x_good)
    assert float(np.linalg.norm(B - T @ x_out)) == r_good
    assert calls["n"] == 2  # stopped immediately after rejecting worsening step

    # Positive control: strict residual reduction IS accepted.
    calls["n"] = 0
    monkeypatch.undo()
    orig_solve = sla.solve_triangular

    def _improving_solve(t_in, b_in, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return x_good.copy()
        return orig_solve(t_in, b_in, **kw)

    monkeypatch.setattr(sla, "solve_triangular", _improving_solve)
    x_imp = spd._solve_triangular_np(T, B, lower=True)
    assert float(np.linalg.norm(B - T @ x_imp)) < 1e-13 < r_good

    # (b) P2-2: orbital._component_batch_size clamps room_bytes=0 to batch=1, and
    #     grid_moments still has exactly 1 shared_device_room call + refreshes via room_or_none(bucketed=True).
    mesh = _mesh1x1()
    assert ORB._component_batch_size(6, 8, 16, mesh, "test", room_bytes=0) == 1
    src = (REPO / "src" / "bandstructure" / "orbital.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    gm_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "grid_moments")
    shared_calls = [
        n for n in ast.walk(gm_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "shared_device_room"
    ]
    assert len(shared_calls) == 1
    assert "room_or_none(bucketed=True)" in src and "_post_solve_room" in src


# ---------------------------------------------------------------------------
# 8. Round-2 Critic (R2-B) closure tests:
#    - _w_plan concrete budget fallback vs allow_budget_fallback=False / _make_w
#    - _gmres_solve_core(..., rhs_axis=...) static Mesh threading
#    - QDiskSpill.add_diag_elements 1D deltas vector + ISDF single-call collapse
#    - orbital._local_shard_nbytes + refine_probes partial-sharding k_sharded guard
# ---------------------------------------------------------------------------

def test_r2b_w_plan_concrete_budget_fallback_vs_allow_false(monkeypatch):
    """Direct concrete _w_plan admits against device_budget_bytes(); allow_budget_fallback=False / _make_w skip it."""
    from bse import bse_stack_matvec as bsm
    from common import gpu_utils
    from lxkit import memory

    admitted: list[tuple[str, object]] = []
    budget_calls = 0

    def _fake_budget():
        nonlocal budget_calls
        budget_calls += 1
        return 80_000_000_000.0

    monkeypatch.setattr(memory, "run", lambda: {})
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", _fake_budget)
    monkeypatch.setattr(memory, "book", lambda *_a, **_k: None)
    monkeypatch.setattr(memory, "admit", lambda stage, _p, room, **_k: admitted.append((stage, room)))

    W_R = jnp.zeros((4, 4, 2, 2, 1), dtype=jnp.float64)
    mu = (jnp.zeros((4, 2, 1, 4), dtype=jnp.complex128),)
    nu = (jnp.zeros((4, 2, 1, 4), dtype=jnp.complex128),)

    # 1) Direct concrete _w_plan (default allow_budget_fallback=True) matches w31r4 contract.
    bsm._w_plan("xla", 2, W_R, mu, nu)
    assert budget_calls == 1
    assert admitted[-1] == ("bse.w_term", 80_000_000_000.0)

    # 2) allow_budget_fallback=False never calls collective device_budget_bytes() or memory.admit().
    admitted.clear()
    budget_calls = 0
    bsm._w_plan("xla", 2, W_R, mu, nu, allow_budget_fallback=False)
    assert budget_calls == 0
    assert admitted == []

    # 3) _make_w / make_w_term stays strictly collective-free at build AND trace time.
    mesh = _mesh1x1()
    w_term = bsm.make_w_term(mesh, 1, 1, 1)
    X = jax.device_put(jnp.ones((1, 2, 2, 1), dtype=jnp.complex128), NamedSharding(mesh, P(None, "x", "y", None)))
    psi_c = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, None, None, "x")))
    psi_v = jax.device_put(jnp.ones((1, 2, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(None, None, None, "y")))
    W_d = jax.device_put(jnp.ones((2, 2, 1, 1, 1), dtype=jnp.float64), NamedSharding(mesh, P("x", "y", None, None, None)))
    out = jax.jit(w_term)(X, psi_c, psi_v, W_d)
    assert out.shape == X.shape
    assert budget_calls == 0
    assert admitted == []


def test_r2b_gmres_solve_core_rhs_axis_threads_static_mesh(monkeypatch):
    """_gmres_solve_core(..., rhs_axis=...) extracts/forwards concrete Mesh into gmres_solve_block."""
    from bse import bse_gmres as BG
    from common.collectives import device_put_process_local, gather_to_host
    import distrib_la

    mesh = _mesh2x2()
    rng = np.random.default_rng(3808)
    agree_meshes = []
    bcast_meshes = []
    orig_agree = distrib_la.all_ranks_agree
    orig_bcast = BG._r0_broadcast_pair_fn

    def _spy_agree(flag, m):
        agree_meshes.append(m)
        return orig_agree(flag, m)

    def _spy_bcast(m):
        bcast_meshes.append(m)
        return orig_bcast(m)

    monkeypatch.setattr(distrib_la, "all_ranks_agree", _spy_agree)
    monkeypatch.setattr(BG, "_r0_broadcast_pair_fn", _spy_bcast)

    nc, nv, nk = 4, 4, 2
    n_tot = nc * nv * nk
    a_m = _cgrand(rng, n_tot, n_tot) * 0.03
    h_tda = 0.5 * (a_m + a_m.conj().T) + np.diag(np.linspace(1.0, 4.0, n_tot))
    z = np.complex128(0.45 + 0.3j)
    b0 = _cgrand(rng, 2, nc, nv, nk)
    b_deg = np.stack([b0[0], b0[1], 0.5 * b0[0] - 0.25j * b0[1], np.zeros_like(b0[0])], axis=0)
    b_deg_d = device_put_process_local(b_deg, NamedSharding(mesh, P(None, "x", "y", None)))
    d_tda_d = device_put_process_local(
        np.diag(h_tda).reshape(nc, nv, nk), NamedSharding(mesh, P("x", "y", None)),
    )
    h_tda_d = device_put_process_local(h_tda, NamedSharding(mesh, P()))
    ref_deg = np.linalg.solve(
        z * np.eye(n_tot) - h_tda, b_deg.reshape(4, n_tot).T,
    ).T.reshape(b_deg.shape)

    def _mv_tda_direct(x, ho):
        return (x.reshape(x.shape[0], -1) @ ho.T).reshape(x.shape)

    # 1) Direct call without explicit mesh: _gmres_solve_core must preserve concrete Mesh into gmres_solve_block.
    x_direct, _ = BG._gmres_solve_core(
        _mv_tda_direct, b_deg_d, d_tda_d, z, (h_tda_d,), 24, 1e-12, rhs_axis=0,
    )
    assert len(agree_meshes) >= 1 and all(m is mesh for m in agree_meshes)
    assert len(bcast_meshes) >= 1 and all(m is mesh for m in bcast_meshes)
    np.testing.assert_allclose(gather_to_host(x_direct), ref_deg, rtol=1e-11, atol=1e-11)

    # 2) Explicit static mesh forwarded cleanly even from inside an outer jax.jit!
    agree_meshes.clear()
    bcast_meshes.clear()

    def _mv_tda_jitted(x, ho):
        return (x.reshape(x.shape[0], -1) @ ho.T).reshape(x.shape)

    x_jitted, _ = jax.jit(
        lambda b_, d_, z_, ops_: BG._gmres_solve_core(
            _mv_tda_jitted, b_, d_, z_, ops_, 24, 1e-12, rhs_axis=0, mesh=mesh,
        )
    )(b_deg_d, d_tda_d, z, (h_tda_d,))
    assert len(agree_meshes) >= 1 and all(m is mesh for m in agree_meshes)
    assert len(bcast_meshes) >= 1 and all(m is mesh for m in bcast_meshes)
    np.testing.assert_allclose(gather_to_host(x_jitted), ref_deg, rtol=1e-11, atol=1e-11)

    # 3) Single-vector path (rhs_axis=None) stays jitted and numerically exact.
    b_one_d = device_put_process_local(b0[0], NamedSharding(mesh, P("x", "y", None)))
    x_one, _ = BG._gmres_solve_core(
        lambda x, ho: (x.reshape(-1) @ ho.T).reshape(x.shape),
        b_one_d, d_tda_d, z, (h_tda_d,), 24, 1e-12,
    )
    np.testing.assert_allclose(gather_to_host(x_one), ref_deg[0], rtol=1e-11, atol=1e-11)


def test_r2b_qdiskspill_add_diag_elements_vector_and_isdf_single_call(tmp_path, monkeypatch):
    """QDiskSpill.add_diag_elements accepts 1D deltas matching scalar updates in 1 call; ISDF collapses per-q RMWs."""
    from common.host_spill import QHostSpill
    from file_io._disk_spill import QDiskSpill
    from isdf import core as isdf_core

    mesh = _mesh1x1()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    dev0 = mesh.devices.flat[0]
    rng = np.random.default_rng(3809)
    nq, n = 3, 12
    base_mats = [_cgrand(rng, 1, n, n) for _ in range(nq)]

    # 1) Unsorted indices with duplicates: 1D vector call must match per-element scalar updates identically!
    r_idx = np.array([9, 2, 5, 2, 11, 0], dtype=np.int64)
    c_idx = np.array([9, 2, 5, 2, 11, 0], dtype=np.int64)
    deltas = np.array([1.25 + 0.5j, -2.0 + 0.25j, 3.5, 4.0 - 0.75j, 0.125 + 1.0j, -1.5], dtype=np.complex128)

    with (
        QDiskSpill((nq, n, n), np.complex128, sh3, scratch_dir=str(tmp_path), tag="r2b_vec") as sp_vec,
        QDiskSpill((nq, n, n), np.complex128, sh3, scratch_dir=str(tmp_path), tag="r2b_ref") as sp_ref,
    ):
        for q in range(nq):
            sp_vec.put_async(q, {dev0: base_mats[q].copy()})
            sp_ref.put_async(q, {dev0: base_mats[q].copy()})
        sp_vec.flush(agree=True)
        sp_ref.flush(agree=True)

        sp_vec.add_diag_elements(0, dev0, r_idx, c_idx, deltas)
        for r_i, c_i, d_i in zip(r_idx, c_idx, deltas):
            sp_ref.add_diag_elements(
                0, dev0,
                np.array([r_i], dtype=np.int64),
                np.array([c_i], dtype=np.int64),
                d_i,
            )

        got = sp_vec.get_slot_host(0, agree=False)[dev0]
        ref = sp_ref.get_slot_host(0, agree=False)[dev0]
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-14)

        with pytest.raises(ValueError, match="delta shape"):
            sp_vec.add_diag_elements(0, dev0, r_idx, c_idx, deltas[:-1])
        with pytest.raises(ValueError, match="delta shape"):
            sp_vec.add_diag_elements(0, dev0, r_idx[:2], c_idx[:2], np.ones((2, 1), dtype=np.complex128))
        sp_vec.add_diag_elements(
            1, dev0,
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.complex128),
        )

    # 2) _apply_pad_diag_q_host_spill issues exactly ONE add_diag_elements call per (q, dev) on QDiskSpill!
    pad_host = np.array([False] * 8 + [True] * 4, dtype=bool)
    dev_coords = {dev0: (0, 0)}
    host_slots = [{dev0: base_mats[q].copy()} for q in range(nq)]
    q_host = QHostSpill(shape=(nq, n, n), dtype=np.dtype(np.complex128), sharding=sh3, q_shards=host_slots)

    with QDiskSpill((nq, n, n), np.complex128, sh3, scratch_dir=str(tmp_path), tag="r2b_isdf") as q_disk:
        for q in range(nq):
            q_disk.put_async(q, {dev0: base_mats[q].copy()})
        q_disk.flush(agree=True)

        diag_calls = []
        orig_add = q_disk.add_diag_elements

        def _spy_add(q_i, dv, r_i, c_i, d_i, **kw):
            diag_calls.append((int(q_i), len(r_i), np.ndim(d_i)))
            return orig_add(q_i, dv, r_i, c_i, d_i, **kw)

        monkeypatch.setattr(q_disk, "add_diag_elements", _spy_add)
        isdf_core._apply_pad_diag_q_host_spill(q_host, pad_host, 1.0 / 8.0, dev_coords, n, n)
        isdf_core._apply_pad_diag_q_host_spill(q_disk, pad_host, 1.0 / 8.0, dev_coords, n, n)

        assert len(diag_calls) == nq
        assert all(cnt == 4 and nd == 1 for _, cnt, nd in diag_calls)
        for q in range(nq):
            np.testing.assert_allclose(
                q_disk.get_slot_host(q, agree=False)[dev0],
                q_host.get_slot_host(q, agree=False)[dev0],
                rtol=0.0, atol=1e-14,
            )


def test_r2b_orbital_local_shard_nbytes_and_refine_probes_k_sharded():
    """orbital._local_shard_nbytes accounts for replication/partial sharding; refine_probes guards partial k sharding."""
    import threading
    from bandstructure import orbital as ORB
    from centroid import refine_probes as RP
    from common.collectives import device_put_process_local

    mesh = _mesh2x2()
    arr_np = np.zeros((4, 8), dtype=np.complex128)  # 4 * 8 * 16 = 512 bytes
    full_bytes = int(arr_np.nbytes)

    arr_rep = device_put_process_local(arr_np, NamedSharding(mesh, P()))
    arr_half = device_put_process_local(arr_np, NamedSharding(mesh, P("x", None)))
    arr_full = device_put_process_local(arr_np, NamedSharding(mesh, P("x", "y")))

    assert ORB._local_shard_nbytes(arr_rep, 4) == full_bytes
    assert ORB._local_shard_nbytes(arr_half, 4) == full_bytes // 2
    assert ORB._local_shard_nbytes(arr_full, 4) == full_bytes // 4
    assert ORB._local_shard_nbytes(None, 4) == 0

    sds_rep = jax.ShapeDtypeStruct((4, 8), jnp.complex128, sharding=NamedSharding(mesh, P()))
    sds_sh = jax.ShapeDtypeStruct((4, 8), jnp.complex128, sharding=NamedSharding(mesh, P("x", "y")))
    assert ORB._local_shard_nbytes(sds_rep, 4) == full_bytes
    assert ORB._local_shard_nbytes(sds_sh, 4) == full_bytes // 4

    arr_rep.delete()
    assert ORB._local_shard_nbytes(arr_rep, 4) == 0

    # refine_probes._load_psi_slice: partial sharding P("x") on a 2x2 ("x", "y") mesh
    # replicates each ki across y, so local_cache MUST stay enabled (each ki read once, not 2x).
    read_lock = threading.Lock()
    read_counts: dict[int, int] = {}
    nk = 4
    shape_t = (2, 1, 3)

    def _reader(ki: int) -> np.ndarray:
        with read_lock:
            read_counts[ki] = read_counts.get(ki, 0) + 1
        return np.full(shape_t, float(ki + 1), dtype=np.complex128)

    idx_partial = device_put_process_local(np.arange(nk, dtype=np.int32), NamedSharding(mesh, P("x")))
    out_partial = RP._load_psi_slice(_reader, idx_partial, nk, shape_t, mesh, P("x"))
    assert out_partial.shape == (nk,) + shape_t
    assert all(read_counts.get(k, 0) == 1 for k in range(nk)), (
        f"partial sharding P('x') on 2x2 mesh should deduplicate via local_cache, got counts={read_counts}"
    )

    read_counts.clear()
    idx_full = device_put_process_local(np.arange(nk, dtype=np.int32), NamedSharding(mesh, P(("x", "y"))))
    out_full = RP._load_psi_slice(_reader, idx_full, nk, shape_t, mesh, P(("x", "y")))
    assert out_full.shape == (nk,) + shape_t
    assert all(read_counts.get(k, 0) == 1 for k in range(nk))
