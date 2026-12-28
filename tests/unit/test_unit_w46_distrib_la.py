"""Wave 46 unit tests (Builder W46-B: Distrib-LA, CALU, ELPA, CholQR2 & LA Generalizations).

Covers:
1. ``distrib_la._native2d``: ``lax.linalg.lu``-based blocked CALU (zero rank-1 ``fori_loop``s
   and zero 8x8 trailing sub-block GEMMs), ``P=1`` numerical parity (< 1e-13), singular->NaN
   refusal, and ``_potrs_kernel`` transpose-partner ``ppermute`` (zero ``all_gather("y")``).
2. ``src/ffi/cpp/elpa/eigh_ffi.cc`` & ``distrib_la._elpa``: ``small_cap`` bounded by
   ``local_matrix_bytes / 4``, dynamic ``default_max_handles_per_ctx``, explicit GPU stage
   & CCL checks, stream-scoped reclaim sync, ``_last_row_coupled`` inside ``shard_map``,
   and ``compute_evecs: bool = True`` exposure on ``_elpa`` and ``plan``.
3. ``distrib_la.plan`` & ``distrib_la._batch_reshard``: underfilled ``batch_reshard`` guard
   rejecting ``P=4096, nb=16`` while preserving ``P=16, nb=8``; ``_exchange`` rank-0 KV
   aggregation at ``P >= 64`` and ``key_value_delete`` cleanup.
4. ``distrib_la.chol_qr``: batched ``jnp.linalg.cholesky`` (zero ``lax.map``), exact RFP
   triangular packing round-trip (even & odd ``ell``, f64 & c128), and ``batched_chol_qr2``
   / ``face_chol_qr2`` parity (< 1e-13).
5. ``gw.w_dyson``, ``gw.sc_iteration``, ``gw.tangential_reduction``: ``K_TARGET = 512``
   ``panel_cap``, ``solve_local_hpd_or_lu`` wired and exact across HPD/indefinite/complex,
   and underfilled ``batch_reshard`` guards.
6. Codebase-wide LA generalizations across ``w_ladder``, ``bse_gmres``, ``fh_interp``,
   ``galerkin``, ``bsemat_export``, and ``vq_interp``.
"""
from __future__ import annotations

import ast
import inspect
import pathlib
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]


def _read_repo(rel: str) -> str:
    return (_REPO / rel).read_text(encoding="utf-8")


def _mesh_cpu(px: int, py: int):
    from tests.conftest import get_session_mesh

    return get_session_mesh(px, py, cpu_only=True)


# ============================================================================
# 1. _native2d.py: CALU (lax.linalg.lu, full-tile GEMM) & _potrs_kernel ppermute
# ============================================================================

def test_native2d_calu_and_potrs_structural_contracts():
    src = _read_repo("services/distrib_la/src/distrib_la/_native2d.py")
    tree = ast.parse(src)
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    assert "_lu_kernel" in funcs
    lu_src = ast.get_source_segment(src, funcs["_lu_kernel"])
    assert lu_src is not None
    # Replaced rank-1 fori_loops in local_select, global_select, factor_diag with lax.linalg.lu
    assert "lax.linalg.lu" in lu_src
    assert "nr_slabs" not in lu_src
    assert "nc_slabs" not in lu_src
    # Only the outer panel loop should use fori_loop (no inner rank-1 fori_loops)
    for nested_name in ("local_select", "global_select", "factor_diag", "update_trailing", "update_rhs"):
        if nested_name in funcs:
            nested_src = ast.get_source_segment(src, funcs[nested_name]) or ""
            assert "fori_loop" not in nested_src, f"{nested_name} must not run serial fori_loop"

    assert "_potrs_kernel" in funcs
    potrs_node = funcs["_potrs_kernel"]
    potrs_calls = [
        (node.func.attr if isinstance(node.func, ast.Attribute) else
         node.func.id if isinstance(node.func, ast.Name) else "")
        for node in ast.walk(potrs_node)
        if isinstance(node, ast.Call)
    ]
    # P=4096 OOM fix: zero all_gather calls; square meshes use transpose ppermute.
    assert "all_gather" not in potrs_calls
    assert "ppermute" in potrs_calls


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n", [16, 140])
def test_native2d_solve_lu_p1_numerical_parity(dtype, n):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from distrib_la._native2d import batched_distributed_solve_lu

    rng = np.random.default_rng(4601 + n + (1 if dtype is np.complex128 else 0))
    if dtype is np.complex128:
        a_np = (rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))).astype(dtype)
        b_np = (rng.standard_normal((2, n, 12)) + 1j * rng.standard_normal((2, n, 12))).astype(dtype)
    else:
        a_np = rng.standard_normal((2, n, n)).astype(dtype)
        b_np = rng.standard_normal((2, n, 12)).astype(dtype)
    # Include an anti-diagonal pivot challenge on slice 1
    a_np[1] = a_np[1, ::-1, :]

    mesh = _mesh_cpu(1, 1)
    x_got = np.asarray(batched_distributed_solve_lu(jnp.asarray(a_np), jnp.asarray(b_np), mesh=mesh))
    x_ref = np.stack([np.linalg.solve(a_np[i], b_np[i]) for i in range(2)], axis=0)
    rel_err = np.linalg.norm(x_got - x_ref) / np.linalg.norm(x_ref)
    assert np.all(np.isfinite(x_got))
    assert rel_err < 1e-13, f"dtype={dtype}, n={n}: rel_err={rel_err:.3e}"


def test_native2d_solve_lu_singular_nan_refusal():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from distrib_la._native2d import batched_distributed_solve_lu

    n = 16
    a_np = np.eye(n, dtype=np.complex128)[None, :, :]
    a_np[0, -1, -1] = 0.0  # singular last pivot in panel
    b_np = np.ones((1, n, 4), dtype=np.complex128)
    mesh = _mesh_cpu(1, 1)
    x_got = np.asarray(batched_distributed_solve_lu(jnp.asarray(a_np), jnp.asarray(b_np), mesh=mesh))
    assert not np.all(np.isfinite(x_got)), "singular matrix must produce nonfinite refusal"


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_native2d_potrs_p1_numerical_parity(dtype):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from distrib_la._native2d import batched_distributed_potrs, cholesky

    rng = np.random.default_rng(4611 if dtype is np.float64 else 4612)
    n = 24
    if dtype is np.complex128:
        m = rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n))
        a_np = (m @ np.conj(np.swapaxes(m, -1, -2)) + n * np.eye(n)[None]).astype(dtype)
        b_np = (rng.standard_normal((1, n, 6)) + 1j * rng.standard_normal((1, n, 6))).astype(dtype)
    else:
        m = rng.standard_normal((1, n, n))
        a_np = (m @ np.swapaxes(m, -1, -2) + n * np.eye(n)[None]).astype(dtype)
        b_np = rng.standard_normal((1, n, 6)).astype(dtype)

    mesh = _mesh_cpu(1, 1)
    factor = cholesky(jnp.asarray(a_np), mesh=mesh)
    x_got = np.asarray(batched_distributed_potrs(factor, jnp.asarray(b_np), mesh=mesh))
    x_ref = np.linalg.solve(a_np[0], b_np[0])[None]
    rel_err = np.linalg.norm(x_got - x_ref) / np.linalg.norm(x_ref)
    assert np.all(np.isfinite(x_got))
    assert rel_err < 1e-13, f"potrs dtype={dtype}: rel_err={rel_err:.3e}"


# ============================================================================
# 2. eigh_ffi.cc & _elpa.py: P=4096 SmallSlab bound, handle cap, shard_map, compute_evecs
# ============================================================================

def test_elpa_cpp_p4096_guards_and_stream_reclaim():
    src = _read_repo("src/ffi/cpp/elpa/eigh_ffi.cc")
    # 1-stage solver stays locked
    assert "ELPA_SOLVER_1STAGE" in src
    # SmallSlab cap bounded by local_matrix_bytes / 4 (fixes P=4096 n=122880 cliff)
    assert "compute_small_cap" in src
    assert "local_matrix_bytes" in src
    assert "local_matrix_bytes / 4" in src
    # Dynamic handle cache cap: <= 2 at >= 1024, <= 4 at >= 64, 8 at < 64
    assert "default_max_handles_per_ctx" in src
    m_fn = re.search(
        r"default_max_handles_per_ctx\(int nprocs\)\s*\{([^}]*)\}", src, re.DOTALL
    )
    assert m_fn is not None
    body = m_fn.group(1)
    assert "1024" in body and "return 2;" in body
    assert "64" in body and "return 4;" in body
    assert "return kMaxHandlesPerCtx;" in body
    assert "kMaxHandlesPerCtx = 8" in src
    # Explicit GPU stage + CCL enforcement
    for opt in ("gpu_tridiag", "gpu_solve_tridi", "gpu_trans_ev", "gpu_ccl"):
        assert opt in src, f"missing ELPA GPU option check: {opt}"
    # Device-wide sync on cold pool reclaim (ELPA owns internal RCCL/HIP streams)
    assert "sync_reclaim_streams" in src
    assert "DeviceSynchronize" in src


def test_elpa_py_last_row_coupled_sharded_and_compute_evecs_surface():
    elpa_src = _read_repo("services/distrib_la/src/distrib_la/_elpa.py")
    tree = ast.parse(elpa_src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    lrc_src = ast.get_source_segment(elpa_src, funcs["_last_row_coupled"]) or ""
    assert "shard_map" in lrc_src
    assert "pmax" in lrc_src
    assert "compute_evecs" in lrc_src

    swap_src = ast.get_source_segment(elpa_src, funcs["_swap"]) or ""
    assert "shard_map" in swap_src
    assert "all_gather" in swap_src

    import importlib
    from distrib_la import _elpa
    dla_plan = importlib.import_module("distrib_la.plan")

    for fn in (_elpa.distributed_eigh, _elpa.batched_distributed_eigh,
               dla_plan.Plan.__call__, dla_plan.Plan.batched, dla_plan.Plan.eigh, dla_plan.eigh):
        sig = inspect.signature(fn)
        assert "compute_evecs" in sig.parameters, f"{fn} missing compute_evecs param"
        assert sig.parameters["compute_evecs"].default is True


def test_elpa_last_row_coupled_p1_compute_evecs_flag():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from distrib_la._elpa import _last_row_coupled

    # Matrix with decoupled last row (index 5) so _last_row_coupled must swap row/col 4 <-> 5.
    a = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, -10.0]).astype(np.complex128)
    a[0, 4] = 0.5 + 0.25j
    a[4, 0] = 0.5 - 0.25j
    mesh = _mesh_cpu(1, 1)

    w_ref, q_ref = np.linalg.eigh(a)

    def _mock_eigh(mat):
        return jnp.linalg.eigh(mat)

    w_full, q_full = _last_row_coupled(_mock_eigh, mesh=mesh, compute_evecs=True)(jnp.asarray(a))
    np.testing.assert_allclose(np.asarray(w_full), w_ref, atol=1e-13)
    res = np.linalg.norm(a @ np.asarray(q_full) - np.asarray(q_full) * np.asarray(w_full)[None, :])
    assert res < 1e-13

    def _mock_vals_only(mat):
        w, _ = jnp.linalg.eigh(mat)
        return w, jnp.zeros_like(mat)

    w_only, _ = _last_row_coupled(_mock_vals_only, mesh=mesh, compute_evecs=False)(jnp.asarray(a))
    np.testing.assert_allclose(np.asarray(w_only), w_ref, atol=1e-13)


# ============================================================================
# 3. plan.py & _batch_reshard.py: P=4096 underfill guard & _exchange scaling
# ============================================================================

def test_batch_reshard_underfill_guard_in_decide_route():
    from distrib_la._batch_reshard import batch_reshard_underfilled
    from distrib_la.plan import decide_route

    assert batch_reshard_underfilled(16, 4096) is True
    assert batch_reshard_underfilled(64, 4096) is True
    assert batch_reshard_underfilled(1024, 4096) is False
    assert batch_reshard_underfilled(8, 16) is False
    assert batch_reshard_underfilled(1, 4) is False

    # P=4096, nb=16 MUST reject batch_reshard even with generous room
    dec_4096 = decide_route(
        "eigh", nb=16, n=1024, dtype=np.complex128,
        ranks=4096, room=80 << 30, whole_mesh_available=True,
    )
    assert dec_4096.local_batch is False
    assert dec_4096.route == "distributed-face"
    assert "underfilled" in dec_4096.reason

    # P=16, nb=8 MUST preserve local-batch routing
    dec_16 = decide_route(
        "eigh", nb=8, n=1024, dtype=np.complex128,
        ranks=16, room=80 << 30, whole_mesh_available=True,
    )
    assert dec_16.local_batch is True
    assert dec_16.route == "local-batch"


def test_plan_exchange_p64_rank0_aggregation_and_kv_cleanup(monkeypatch):
    import importlib
    jax = pytest.importorskip("jax")
    from jax._src.distributed import global_state
    owner = importlib.import_module("distrib_la.plan")

    count = 64
    local = threading.local()

    class Generations(dict):
        def get(self, key, default=None):
            return super().get((key, local.rank), default)

        def __setitem__(self, key, value):
            super().__setitem__((key, local.rank), value)

    class MockClient:
        def __init__(self):
            self.cond = threading.Condition()
            self.data: dict[str, bytes | int] = {}
            self.calls = dict(set=0, increment=0, wait=0, directory=0, delete=0)
            self.deleted_prefixes: list[str] = []

        def key_value_set_bytes(self, key, value):
            with self.cond:
                self.calls["set"] += 1
                self.data[key] = value
                self.cond.notify_all()

        def key_value_increment(self, key, value):
            with self.cond:
                self.calls["increment"] += 1
                self.data[key] = int(self.data.get(key, 0)) + int(value)
                return self.data[key]

        def blocking_key_value_get(self, key, _timeout):
            with self.cond:
                self.calls["wait"] += 1
                if not self.cond.wait_for(lambda: key in self.data, timeout=5):
                    raise RuntimeError(f"timed out waiting for {key}")
                val = self.data[key]
                return val.decode() if isinstance(val, bytes) else str(val)

        def key_value_dir_get_bytes(self, prefix):
            with self.cond:
                self.calls["directory"] += 1
                return [
                    (k, v) for k, v in sorted(self.data.items(), reverse=True)
                    if k.startswith(prefix + "/")
                ]

        def key_value_delete(self, prefix):
            with self.cond:
                self.calls["delete"] += 1
                self.deleted_prefixes.append(prefix)
                for k in list(self.data):
                    if k == prefix or k.startswith(prefix + "/"):
                        del self.data[k]

    client = MockClient()
    monkeypatch.setattr(global_state, "client", client)
    monkeypatch.setattr(jax, "process_count", lambda: count)
    monkeypatch.setattr(jax, "process_index", lambda: local.rank)
    monkeypatch.setattr(owner, "_AGREE_GEN", Generations())
    # Ensure mpi4py fast-path does not bypass the KV test even if mpi4py is installed
    import builtins
    real_import = builtins.__import__

    def _no_mpi4py(name, *args, **kwargs):
        if name == "mpi4py":
            raise ImportError("disabled for KV aggregation test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_mpi4py)

    def _worker(rank):
        local.rank = rank
        return owner._exchange("w46_p64_test", {"rank": rank, "v": rank * 2})

    with ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(_worker, range(count)))

    assert all(r == results[0] for r in results)
    assert [row["rank"] for row in results[0]] == list(range(count))
    # O(1) directory pull (rank 0 only) instead of O(P) directory pulls!
    assert client.calls["directory"] == 1
    # KV keys cleaned up by last departing rank
    assert client.calls["delete"] == 1
    assert client.data == {}


# ============================================================================
# 4. chol_qr.py: batched Cholesky, RFP triangular packing, numerical parity
# ============================================================================

def test_chol_qr_uses_batched_cholesky_and_rfp_packing():
    src = _read_repo("services/distrib_la/src/distrib_la/chol_qr.py")
    tree = ast.parse(src)
    attr_calls = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert "map" not in attr_calls
    assert "_pack_tril_rfp" in src
    assert "_unpack_tril_rfp" in src
    assert "_packed_herm_psum" in src


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("ell", [1, 2, 3, 4, 5, 7, 8, 15, 16])
def test_chol_qr_rfp_roundtrip_even_and_odd(dtype, ell):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from distrib_la.chol_qr import _pack_tril_rfp, _unpack_tril_rfp

    rng = np.random.default_rng(4620 + ell)
    if dtype is np.complex128:
        raw = rng.standard_normal((3, ell, ell)) + 1j * rng.standard_normal((3, ell, ell))
    else:
        raw = rng.standard_normal((3, ell, ell))
    tril_ref = np.tril(raw).astype(dtype)
    herm_ref = (0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))).astype(dtype)

    packed_t = _pack_tril_rfp(jnp.asarray(tril_ref))
    assert packed_t.shape[0] == 3
    assert int(np.prod(packed_t.shape[1:])) == ell * (ell + 1) // 2
    unpacked_t = np.asarray(_unpack_tril_rfp(packed_t, ell, hermitian=False))
    np.testing.assert_array_equal(unpacked_t, tril_ref)

    packed_h = _pack_tril_rfp(jnp.asarray(herm_ref))
    assert int(np.prod(packed_h.shape[1:])) == ell * (ell + 1) // 2
    unpacked_h = np.asarray(_unpack_tril_rfp(packed_h, ell, hermitian=True))
    np.testing.assert_allclose(unpacked_h, herm_ref, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("ell", [5, 8])
def test_chol_qr_batched_and_face_p1_parity(dtype, ell):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from distrib_la.chol_qr import batched_chol_qr2, face_chol_qr2

    rng = np.random.default_rng(4630 + ell + (1 if dtype is np.complex128 else 0))
    b, m = 3, 48
    if dtype is np.complex128:
        a_np = (rng.standard_normal((b, m, ell)) + 1j * rng.standard_normal((b, m, ell))).astype(dtype)
    else:
        a_np = rng.standard_normal((b, m, ell)).astype(dtype)

    q_b, r_b, ok_b = batched_chol_qr2(
        jnp.asarray(a_np), return_r=True, return_ok=True, fallback_qr=False,
    )
    assert bool(jnp.all(ok_b))
    q_b_np, r_b_np = np.asarray(q_b), np.asarray(r_b)
    gram_b = np.conj(np.swapaxes(q_b_np, -1, -2)) @ q_b_np
    assert np.max(np.abs(gram_b - np.eye(ell))) < 1e-13
    assert np.linalg.norm(q_b_np @ r_b_np - a_np) / np.linalg.norm(a_np) < 1e-13

    mesh = _mesh_cpu(1, 1)
    q_f = np.asarray(face_chol_qr2(jnp.asarray(a_np), mesh))
    gram_f = np.conj(np.swapaxes(q_f, -1, -2)) @ q_f
    assert np.max(np.abs(gram_f - np.eye(ell))) < 1e-13


# ============================================================================
# 5. w_dyson.py, sc_iteration.py, tangential_reduction.py
# ============================================================================

def test_w_dyson_panel_cap_k_target_and_hpd_solve_wiring():
    import distrib_la
    from distrib_la import RoomExhausted
    from gw import w_dyson

    assert w_dyson._SYM_DYSON_PANEL_K_TARGET == 512
    assert w_dyson._SYM_DYSON_PANEL_CAP_MAX == (256 << 20)
    assert w_dyson.solve_local_hpd_or_lu is distrib_la.solve_local_hpd_or_lu

    class _FakeMesh:
        def __init__(self, px, py):
            self.shape = {"x": px, "y": py}

    # Delegates to distrib_la.summa_panel_bytes: on P=4096 (64x64) with n_ext=4096
    # (m_loc=64, n_loc=64), a_tile + b_tile = 128 KiB > tile_bytes (64 KiB).
    cap_small_tile = w_dyson._sym_dyson_panel_cap_bytes(_FakeMesh(64, 64), 4096, batch_width=1)
    assert cap_small_tile == 2 * (16 * 64 * 64)
    # On larger tiles (4x4, n=16384 -> out_tile = 256 MiB), room=2 GiB snaps to 128 MiB cap.
    cap_med = w_dyson._sym_dyson_panel_cap_bytes(_FakeMesh(4, 4), 16384, batch_width=1, room=2 << 30)
    assert cap_med == (128 << 20)
    # Tight room=0 or RoomExhausted clamps to panel floor (64 MiB), never 256 MiB ceiling.
    assert w_dyson._sym_dyson_panel_cap_bytes(_FakeMesh(2, 2), 65536, batch_width=16, room=0) == (64 << 20)
    assert w_dyson._sym_dyson_panel_cap_bytes(
        _FakeMesh(2, 2), 65536, batch_width=16, room=RoomExhausted("test", 1, 0)
    ) == (64 << 20)
    # Hard ceiling stays capped at 256 MiB even for huge batch_width
    cap_huge = w_dyson._sym_dyson_panel_cap_bytes(_FakeMesh(2, 2), 65536, batch_width=16)
    assert cap_huge == (256 << 20)

    src = _read_repo("src/gw/w_dyson.py")
    tree = ast.parse(src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    fused_src = ast.get_source_segment(src, funcs["_fused_batch_sym_dyson_program"]) or ""
    assert "solve_local_hpd_or_lu" in fused_src
    assert "solve=solve_local," not in fused_src


def test_w_dyson_solve_local_hpd_or_lu_exact_parity():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from gw.w_dyson import solve_local_hpd_or_lu

    rng = np.random.default_rng(4640)
    n = 16
    m = rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))
    b = (rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))).astype(np.complex128)

    # 1. Strictly HPD (static / imaginary-axis Dyson)
    a_hpd = (m @ np.conj(np.swapaxes(m, -1, -2)) + 2.0 * n * np.eye(n)[None]).astype(np.complex128)
    x_hpd = np.asarray(solve_local_hpd_or_lu(jnp.asarray(a_hpd), jnp.asarray(b)))
    x_hpd_ref = np.stack([np.linalg.solve(a_hpd[i], b[i]) for i in range(2)], axis=0)
    assert np.linalg.norm(x_hpd - x_hpd_ref) / np.linalg.norm(x_hpd_ref) < 1e-13

    # 2. Indefinite Hermitian (falls back from Cholesky to LU cleanly)
    a_indef = (0.5 * (m + np.conj(np.swapaxes(m, -1, -2)))).astype(np.complex128)
    a_indef[:, 0, 0] = -10.0
    x_indef = np.asarray(solve_local_hpd_or_lu(jnp.asarray(a_indef), jnp.asarray(b)))
    x_indef_ref = np.stack([np.linalg.solve(a_indef[i], b[i]) for i in range(2)], axis=0)
    assert np.linalg.norm(x_indef - x_indef_ref) / np.linalg.norm(x_indef_ref) < 1e-12

    # 3. Non-Hermitian complex-frequency Dyson (skips Cholesky completely -> exact LU)
    a_nonh = (a_hpd + 0.5j * np.eye(n)[None] + 0.2 * m).astype(np.complex128)
    x_nonh = np.asarray(solve_local_hpd_or_lu(jnp.asarray(a_nonh), jnp.asarray(b)))
    x_nonh_ref = np.stack([np.linalg.solve(a_nonh[i], b[i]) for i in range(2)], axis=0)
    assert np.linalg.norm(x_nonh - x_nonh_ref) / np.linalg.norm(x_nonh_ref) < 1e-13


def test_tangential_and_sc_iteration_underfill_guards():
    from gw.tangential_reduction import _local_batch_underfilled

    assert _local_batch_underfilled(16, 4096) is True
    assert _local_batch_underfilled(8, 64) is True
    assert _local_batch_underfilled(8, 16) is False
    assert _local_batch_underfilled(1024, 4096) is False

    sc_src = _read_repo("src/gw/sc_iteration.py")
    assert "ndev >= 64" in sc_src
    assert "underfilled" in sc_src


# ============================================================================
# 6. Codebase-wide LA generalizations structural verification
# ============================================================================

def test_codebase_wide_la_generalizations_present():
    wl_src = _read_repo("src/bse/w_ladder.py")
    assert "_line_surrogate_rsvd_basis_fn" in wl_src
    assert "_build_surrogate_eigh_plan" in wl_src
    assert "face_chol_qr2" in wl_src
    assert "decide_route" in wl_src

    gmres_src = _read_repo("src/bse/bse_gmres.py")
    assert "plan_orthogonalization" in gmres_src
    assert "batched_chol_qr2" in gmres_src
    assert "fallback_qr=False" in gmres_src

    fh_src = _read_repo("src/bandstructure/fh_interp.py")
    assert "batched_chol_qr2" in fh_src
    assert "fallback_qr=False" in fh_src

    gal_src = _read_repo("src/isdf/galerkin.py")
    assert "decide_route" in gal_src
    assert "band_chunk_size: int | None = None" in gal_src

    bse_exp_src = _read_repo("src/bse/bsemat_export.py")
    assert "dla.decide_route" in bse_exp_src

    vq_src = _read_repo("src/bse/vq_interp.py")
    assert "decide_route(" in vq_src
