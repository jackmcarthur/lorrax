"""Wave 31.5 R5 unit tests: src/common/ hotfixes and verified dead-module purge.

Covers:
1. ``common.staged_reshard``:
   - ``face_to_batch_reshard_supported`` respects custom ``axes=(ax_x, ax_y)`` (not hardcoded ``'x','y'``)
     and matches round-trip ``face_to_batch_reshard`` / ``batch_to_face_reshard`` parity.
   - Dead ``permute_sharded_operator`` removed.
   - ``_reindex_sharded_axis`` (via ``permute_sharded_axis`` & ``concatenate_sharded_axis``) uses a
     cached ``jax.jit(shard_map(...))`` program: zero extra jit builds on repeat eager calls, full
     parity on eager + traced-inside-``jax.jit`` invocations, and zero unjitted ``shard_map`` AST hits.
2. ``common.mtxel_sweep``:
   - ``sweep_matrix_elements`` keys ``_KERNEL_CACHE`` on ``mesh_sig`` instead of a raw ``Mesh`` object
     (never pins ``Mesh`` in global cache; reuses the entry for equivalent meshes; preserves ``do_donate``
     and ``panel_key`` tail slots).
   - Dead ``ring_shift_process_local`` and ``dirac_current_operator`` removed.
3. ``common.device_index``:
   - ``clear_device_index_cache()`` drains cached device scalars, returns cleared count, allows
     unreferenced ``Mesh`` objects to be garbage-collected, and forces fresh allocation afterward.
4. ``common.sharding_fit``:
   - Degrading a 2D ``('x','y')`` spec to replicated ``P()`` emits a rank-0 ``WARNING`` on
     ``lorrax.sharding_fit`` with ``extra=message("sharding_fit_replicated", ...)``.
   - Non-2D specs or partial tuple retention stay at ``DEBUG`` (no ``WARNING``).
5. Verified dead-module purge:
   - ``src/common/zeta_projection.py``, ``src/common/gauss_legendre.py``,
     ``src/gw/mpa/diagnostics.py``, ``src/gw/mpa/evaluator.py`` are deleted.
"""
from __future__ import annotations

import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. common.staged_reshard
# ---------------------------------------------------------------------------


def test_staged_reshard_face_to_batch_supported_custom_axes(mesh_2x2):
    """face_to_batch_reshard_supported must honour custom axes=(ax_x, ax_y), never hardcode ('x','y')."""
    from common import staged_reshard as sr
    from common.collectives import device_put_process_local, gather_to_host

    devs = np.asarray(mesh_2x2.devices).reshape(2, 2)
    custom_mesh = Mesh(devs, ("row", "col"))

    assert sr.face_to_batch_reshard_supported(custom_mesh, (4, 6, 8), axes=("row", "col")) is True
    assert sr.face_to_batch_reshard_supported(custom_mesh, (2, 6, 8), axes=("row", "col")) is False
    assert sr.face_to_batch_reshard_supported(custom_mesh, (4, 5, 8), axes=("row", "col")) is False
    assert sr.face_to_batch_reshard_supported(custom_mesh, (4, 6, 7), axes=("row", "col")) is False
    # Inverted axis order (minor axis != axes[1]), missing axes, and duplicate axes must return False.
    assert sr.face_to_batch_reshard_supported(custom_mesh, (4, 6, 8), axes=("col", "row")) is False
    assert sr.face_to_batch_reshard_supported(custom_mesh, (4, 6, 8), axes=("x", "y")) is False
    assert sr.face_to_batch_reshard_supported(custom_mesh, (4, 6, 8), axes=("col", "col")) is False

    # Round-trip parity on custom ("row", "col") mesh.
    rng = np.random.default_rng(31501)
    host_arr = rng.normal(size=(4, 6, 8)) + 1j * rng.normal(size=(4, 6, 8))
    face_sh = NamedSharding(custom_mesh, P(None, "row", "col"))
    x_face = device_put_process_local(host_arr, face_sh)
    f2b = sr.face_to_batch_reshard(custom_mesh, axes=("row", "col"))
    b2f = sr.batch_to_face_reshard(custom_mesh, axes=("row", "col"))
    x_batch = f2b(x_face)
    batch_spec = tuple(x_batch.sharding.spec) + (None,) * (3 - len(x_batch.sharding.spec))
    assert batch_spec == (("row", "col"), None, None)
    x_back = b2f(x_batch)
    np.testing.assert_array_equal(np.asarray(gather_to_host(x_batch)), host_arr)
    np.testing.assert_array_equal(np.asarray(gather_to_host(x_back)), host_arr)


def test_staged_reshard_dead_removed_and_reindex_cached_jit_eager_and_traced(mesh_2x2, monkeypatch):
    """permute_sharded_operator is gone; _reindex_sharded_axis caches jax.jit(shard_map) and works under @jit."""
    from common import staged_reshard as sr
    from common.collectives import device_put_process_local, gather_to_host
    from tools.lint.test_compile_hygiene_lint import scan_unjitted_shard_map_calls

    assert not hasattr(sr, "permute_sharded_operator")

    # AST hygiene: staged_reshard.py now has 0 immediately-invoked unjitted shard_map calls.
    src_path = REPO_ROOT / "src/common/staged_reshard.py"
    assert scan_unjitted_shard_map_calls(src_path.read_text(encoding="utf-8"), "src/common/staged_reshard.py") == []

    rng = np.random.default_rng(31502)
    face_spec = P(None, "x", "y")
    face_sh = NamedSharding(mesh_2x2, face_spec)
    a_np = rng.normal(size=(3, 6, 8)) + 1j * rng.normal(size=(3, 6, 8))
    b_np = rng.normal(size=(3, 6, 4)) + 1j * rng.normal(size=(3, 6, 4))
    a_dev = device_put_process_local(a_np, face_sh)
    b_dev = device_put_process_local(b_np, face_sh)

    perm_col = np.asarray([3, 0, 7, 2, 5, 1, 6, 4], dtype=np.int32)
    perm_per_parent = np.stack([
        rng.permutation(8).astype(np.int32) for _ in range(3)
    ], axis=0)

    sr._REINDEX_SHARDED_AXIS.clear()
    jit_calls = 0
    orig_jit = jax.jit

    def _counting_jit(*args, **kwargs):
        nonlocal jit_calls
        jit_calls += 1
        return orig_jit(*args, **kwargs)

    monkeypatch.setattr(jax, "jit", _counting_jit)

    # 1) Eager vector permutation: first call caches 1 jax.jit(shard_map), second call hits cache (0 new jits).
    out1 = sr.permute_sharded_axis(a_dev, 2, perm_col, mesh_2x2, face_spec)
    assert jit_calls == 1
    out2 = sr.permute_sharded_axis(a_dev, 2, perm_col[::-1], mesh_2x2, face_spec)
    assert jit_calls == 1
    np.testing.assert_array_equal(np.asarray(gather_to_host(out1)), np.take(a_np, perm_col, axis=2))
    np.testing.assert_array_equal(np.asarray(gather_to_host(out2)), np.take(a_np, perm_col[::-1], axis=2))

    # 2) Eager per-parent 2D permutation.
    out_pp = sr.permute_sharded_axis(a_dev, 2, perm_per_parent, mesh_2x2, face_spec)
    expected_pp = np.take_along_axis(a_np, perm_per_parent[:, None, :], axis=2)
    np.testing.assert_array_equal(np.asarray(gather_to_host(out_pp)), expected_pp)

    # 3) Eager concatenate_sharded_axis.
    out_cat = sr.concatenate_sharded_axis([a_dev, b_dev], 2, mesh_2x2, face_spec)
    np.testing.assert_array_equal(np.asarray(gather_to_host(out_cat)), np.concatenate([a_np, b_np], axis=2))

    # 4) Traced inside an outer @jax.jit (must inline cleanly and match reference).
    monkeypatch.setattr(jax, "jit", orig_jit)
    perm_rep = device_put_process_local(perm_col, NamedSharding(mesh_2x2, P()))

    @jax.jit
    def _traced_perm(x, idx):
        return sr.permute_sharded_axis(x, 2, idx, mesh_2x2, face_spec)

    out_traced = _traced_perm(a_dev, perm_rep)
    np.testing.assert_array_equal(np.asarray(gather_to_host(out_traced)), np.take(a_np, perm_col, axis=2))


# ---------------------------------------------------------------------------
# 2. common.mtxel_sweep
# ---------------------------------------------------------------------------


def test_mtxel_sweep_mesh_sig_key_and_dead_symbols_removed(mesh_2x2):
    """sweep_matrix_elements keys _KERNEL_CACHE on mesh_sig (no Mesh pinned), and dead symbols are gone."""
    from common import mtxel_sweep as ms
    from common import wfn_transforms as wt
    from common.collectives import device_put_process_local, gather_to_host

    assert not hasattr(ms, "ring_shift_process_local")
    assert not hasattr(ms, "dirac_current_operator")
    assert "dirac_current_operator" not in ms.__all__

    devs = np.asarray(mesh_2x2.devices).reshape(2, 2)
    mesh_a = Mesh(devs, ("x", "y"))
    mesh_1 = Mesh(np.asarray(mesh_2x2.devices).flat[:1].reshape(1, 1), ("x", "y"))

    rng = np.random.default_rng(31503)
    nk, nb, ns, ng = 2, 4, 1, 6
    fft_grid = (4, 4, 4)
    gvecs = rng.integers(-1, 2, size=(nk, ng, 3), dtype=np.int32)
    gmask = np.ones((nk, ng), dtype=np.float64)
    kvecs = np.zeros((nk, 3), dtype=np.float64)
    psi_np = rng.normal(size=(nk, nb, ns, ng)) + 1j * rng.normal(size=(nk, nb, ns, ng))

    geom_a = ms.SweepGeometry(mesh=mesh_a, fft_grid=fft_grid, ngkmax=ng, nb=nb, ns=ns, nk=nk, cell_volume=10.0)
    geom_1 = ms.SweepGeometry(mesh=mesh_1, fft_grid=fft_grid, ngkmax=ng, nb=nb, ns=ns, nk=nk, cell_volume=10.0)
    op_a = ms.kinetic_operator(geom_a, np.eye(3))
    op_1 = ms.kinetic_operator(geom_1, np.eye(3))

    psi_a = device_put_process_local(psi_np, NamedSharding(mesh_a, geom_a.spec_sphere_xy))
    psi_1 = device_put_process_local(psi_np, NamedSharding(mesh_1, geom_1.spec_sphere_xy))

    before_keys = set(wt._KERNEL_CACHE)
    out_a = ms.sweep_matrix_elements(
        psi_a, geom=geom_a, operator=op_a,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
    )
    keys_after_a = set(wt._KERNEL_CACHE) - before_keys
    sweep_keys = [k for k in keys_after_a if k[0] == "sweep_matrix_elements"]
    assert len(sweep_keys) == 1
    key_a = sweep_keys[0]

    # No raw Mesh instance anywhere inside the cache key!
    def _contains_mesh(obj) -> bool:
        if isinstance(obj, Mesh):
            return True
        if isinstance(obj, (tuple, list)):
            return any(_contains_mesh(item) for item in obj)
        return False

    assert not _contains_mesh(key_a), f"Raw Mesh leaked into _KERNEL_CACHE key: {key_a!r}"
    # Confirm expected mesh_sig tuple is in the key and tail is (do_donate=False, panel_key=None).
    expected_mesh_sig = (
        ("x", "y"),
        (2, 2),
        tuple(int(d.id) for d in devs.flat),
    )
    assert expected_mesh_sig in key_a
    assert key_a[-2] is False
    assert key_a[-1] is None

    # Repeat call on same topology hits exact same cache entry (0 new entries).
    out_a2 = ms.sweep_matrix_elements(
        psi_a, geom=geom_a, operator=op_a,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
    )
    assert (set(wt._KERNEL_CACHE) - before_keys) == keys_after_a
    np.testing.assert_allclose(
        np.asarray(gather_to_host(out_a)),
        np.asarray(gather_to_host(out_a2)),
        rtol=0.0,
        atol=1e-14,
    )

    # Distinct mesh topology (1x1) gets its own mesh_sig key (also free of raw Mesh) and matches physics.
    out_1 = ms.sweep_matrix_elements(
        psi_1, geom=geom_1, operator=op_1,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
    )
    new_1_keys = [
        k for k in (set(wt._KERNEL_CACHE) - before_keys - keys_after_a)
        if k[0] == "sweep_matrix_elements"
    ]
    assert len(new_1_keys) == 1
    assert not _contains_mesh(new_1_keys[0])
    assert (("x", "y"), (1, 1), (int(devs.flat[0].id),)) in new_1_keys[0]
    np.testing.assert_allclose(
        np.asarray(gather_to_host(out_a)),
        np.asarray(gather_to_host(out_1)),
        rtol=1e-13,
        atol=1e-13,
    )


# ---------------------------------------------------------------------------
# 3. common.device_index
# ---------------------------------------------------------------------------


def test_device_index_clear_cache_hook_drains_scalars_and_releases_mesh(mesh_2x2):
    """clear_device_index_cache() drains cached scalars, returns count, and drops cached array refs."""
    from common import device_index as di

    assert "clear_device_index_cache" in di.__all__
    di.clear_device_index_cache()

    devs = np.asarray(mesh_2x2.devices).reshape(2, 2)
    tmp_mesh = Mesh(devs, ("di_tmp_x", "di_tmp_y"))

    a0 = di.device_index(tmp_mesh, 0)
    a5 = di.device_index(tmp_mesh, 5)
    assert a0 is di.device_index(tmp_mesh, 0)
    assert int(jax.device_get(a0)) == 0
    assert int(jax.device_get(a5)) == 5
    assert di._device_index_cached.cache_info().currsize == 2

    cleared = di.clear_device_index_cache()
    assert cleared == 2
    assert di._device_index_cached.cache_info().currsize == 0
    assert di.clear_device_index_cache() == 0

    # After clearing, a fresh scalar is allocated rather than returning the cleared entry.
    a0_fresh = di.device_index(tmp_mesh, 0)
    assert a0_fresh is not a0
    assert int(jax.device_get(a0_fresh)) == 0
    di.clear_device_index_cache()
    assert di._device_index_cached.cache_info().currsize == 0


# ---------------------------------------------------------------------------
# 4. common.sharding_fit
# ---------------------------------------------------------------------------


def test_sharding_fit_warns_on_2d_replication_and_stays_debug_otherwise(mesh_2x2, caplog):
    """2D ('x','y') degradation to replicated P() emits structured WARNING; 1D/partial stays DEBUG."""
    from common import sharding_fit as sf

    saved_announced = set(sf._ANNOUNCED)
    sf._ANNOUNCED.clear()
    try:
        # 1) 2D face spec P(None, 'x', 'y') degrading to P(None, None, None) -> WARNING + structured id!
        with caplog.at_level(logging.DEBUG, logger="lorrax.sharding_fit"):
            caplog.clear()
            got_face = sf.legal_spec(mesh_2x2, P(None, "x", "y"), (3, 7, 7), what="w31r5.face")
        assert tuple(got_face) == (None, None, None)
        warn_recs = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warn_recs) == 1
        extra = getattr(warn_recs[0], "lorrax", {})
        assert extra.get("id") == "sharding_fit_replicated"
        assert "found" in extra and "needs" in extra and "fix" in extra

        # 2) 2D flattened tuple spec P(('x', 'y'), None) degrading to P(None, None) -> WARNING!
        with caplog.at_level(logging.DEBUG, logger="lorrax.sharding_fit"):
            caplog.clear()
            got_flat = sf.legal_spec(mesh_2x2, P(("x", "y"), None), (3, 8), what="w31r5.flat")
        assert tuple(got_flat) == (None, None)
        warn_recs = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warn_recs) == 1
        assert getattr(warn_recs[0], "lorrax", {}).get("id") == "sharding_fit_replicated"

        # 3) Partial tuple retention P(('x', 'y'), None) -> P('x', None) (dim=2 on 2x2): NOT replicated -> DEBUG only.
        with caplog.at_level(logging.DEBUG, logger="lorrax.sharding_fit"):
            caplog.clear()
            got_partial = sf.legal_spec(mesh_2x2, P(("x", "y"), None), (2, 8), what="w31r5.partial")
        assert tuple(got_partial) == ("x", None)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(r.levelno == logging.DEBUG for r in caplog.records)

        # 4) 1D spec P(None, 'y') -> P(None, None): NOT a 2D ('x','y') spec -> DEBUG only.
        with caplog.at_level(logging.DEBUG, logger="lorrax.sharding_fit"):
            caplog.clear()
            got_1d = sf.legal_spec(mesh_2x2, P(None, "y"), (4, 7), what="w31r5.1d")
        assert tuple(got_1d) == (None, None)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(r.levelno == logging.DEBUG for r in caplog.records)

        # 5) Legal 2D spec returns the exact same PartitionSpec object with zero logs.
        orig_spec = P(None, "x", "y")
        with caplog.at_level(logging.DEBUG, logger="lorrax.sharding_fit"):
            caplog.clear()
            got_ok = sf.legal_spec(mesh_2x2, orig_spec, (3, 8, 8), what="w31r5.ok")
        assert got_ok is orig_spec
        assert not caplog.records
    finally:
        sf._ANNOUNCED.clear()
        sf._ANNOUNCED.update(saved_announced)


# ---------------------------------------------------------------------------
# 5. Verified dead-module purge
# ---------------------------------------------------------------------------


def test_verified_dead_modules_deleted():
    """Confirm the 4 zero-importer dead modules have been removed from the tree."""
    for rel in (
        "src/common/zeta_projection.py",
        "src/common/gauss_legendre.py",
        "src/gw/mpa/diagnostics.py",
        "src/gw/mpa/evaluator.py",
    ):
        assert not (REPO_ROOT / rel).exists(), f"Dead module still present: {rel}"
