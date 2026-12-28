"""Wave 4 Lane R4 unit tests: Sigma_c face form_pair=False & setup CFS hygiene.

Covers:
1. ``gw.mpa.sigma_tangential.synthesize_tangential_parents``:
   - ``layout == "face"`` with ``same_factor=True`` on square 1x1 whole-face sets
     ``form_pair=False`` (single SUMMA GEMM, zero extra HBM copy) when
     ``raw_partner=True`` (fused ``ppermute`` into ``lorrax_lg_project``) and
     matches the ``partner=True`` reference to ``<1e-13`` on ``mesh2x2``; when
     ``raw_partner=False`` (e.g. ``sector_sigma``/fallback) it keeps
     ``partner=True`` directly with zero ``transpose_xy`` temporary copy.
   - Preserves ``partner=True`` for ``same_factor=False`` (mixed rectangular sector)
     and for non-square meshes (where ``raw_partner`` does not apply).
2. ``lxkit.native_provider`` & ``common.jax_compile_cache`` CFS/Lustre hygiene:
   - ``_mapped_paths`` filters non-DSO mappings (``.pyc``, ``.whl``, ``/dev/*``
     devices, non-executable ``rw-s`` ``/dev/shm/`` data, ``locale-archive``,
     fonts, ``[anon]``, ``(deleted)``) before ``realpath()`` while retaining
     executable ``/dev/shm/*.so`` DSOs and never caching stale symlink targets.
   - ``_kv_sync_sha256`` skips ``_disk_sha_flock`` / JSON rewrites when all synced
     entries are already present in the disk cache; ``_read_bundle`` does not
     suppress ``kv_sync=True`` on ``_BUNDLE_CACHE`` hits; ``locate_library``
     keeps safe non-collective default ``kv_sync=False`` while ``open_and_attest``
     defaults to ``kv_sync=True``.
   - ``jax_compile_cache._detect_cache_writer_info`` uses targeted ``os.stat``
     with zero ``os.listdir`` calls, and ``_ffi_identity`` skips ``_candidate_paths``
     ``sys.path`` scans once the target leg is loaded.
"""
from __future__ import annotations

import ast
import inspect
import io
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

REPO = Path(__file__).resolve().parents[2]


def _mesh2x2() -> Mesh:
    devs = jax.devices("cpu")[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


def _mesh1x4() -> Mesh:
    devs = jax.devices("cpu")[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(1, 4), ("x", "y"))


def _fake_mesh(px: int, py: int):
    return SimpleNamespace(size=px * py, shape={"x": px, "y": py})


class _FakeKV:
    """Minimal thread-safe in-memory stand-in for JAX's distributed KV client."""

    def __init__(self):
        self._lock = threading.Condition()
        self._data: dict[str, bytes] = {}
        self._counters: dict[str, int] = {}

    def key_value_set_bytes(self, key: str, value: bytes) -> None:
        with self._lock:
            self._data[str(key)] = bytes(value)
            self._lock.notify_all()

    def key_value_increment(self, key: str, amount: int) -> int:
        with self._lock:
            val = self._counters.get(str(key), 0) + int(amount)
            self._counters[str(key)] = val
            self._lock.notify_all()
            return val

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        deadline = time.monotonic() + max(0.05, float(timeout_ms) / 1000.0)
        with self._lock:
            while str(key) not in self._data:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"KV timeout waiting for {key}")
                self._lock.wait(timeout=rem)
            return self._data[str(key)]

    def key_value_dir_get_bytes(self, prefix: str) -> list[tuple[str, bytes]]:
        pfx = str(prefix).rstrip("/") + "/"
        with self._lock:
            return [(k, v) for k, v in sorted(self._data.items()) if k.startswith(pfx)]


# ===========================================================================
# 1. Sigma_c face layout: form_pair=False single SUMMA GEMM + <1e-13 parity
# ===========================================================================


def test_sigma_face_whole_square_form_pair_false_and_parity_mesh2x2(monkeypatch):
    """layout='face' square same_factor=True uses partner=False iff raw_partner=True (<1e-13); raw_partner=False keeps partner=True with 0 transpose_xy copies."""
    from common import collectives as _coll
    from common.collectives import device_put_process_local
    from distrib_la import gemm_plan
    from gw.mpa import sigma_tangential as st

    mesh = _mesh2x2()
    rng = np.random.default_rng(2026)
    nq, mu, cols = 3, 8, 8
    b_np = (rng.normal(size=(nq, mu, 1, cols)) + 1j * rng.normal(size=(nq, mu, 1, cols))) / 3.0
    poles2_np = (0.8 + rng.uniform(0.1, 2.0, size=(nq, cols))) ** 2
    iv_np = np.array([[0, cols], [1, cols - 1], [2, 2]], dtype=np.int32)
    e_ref, t_node = 0.25, 0.4 + 0.15j

    spec_x, spec_y = st._tangential_factor_specs("face")
    b_x = device_put_process_local(b_np, NamedSharding(mesh, spec_x))
    b_y = device_put_process_local(b_np, NamedSharding(mesh, spec_y))
    poles_d = device_put_process_local(poles2_np, NamedSharding(mesh, P()))
    iv_d = device_put_process_local(iv_np, NamedSharding(mesh, P()))

    gemm = gemm_plan(
        mesh, m=mu, k=cols, n=mu, nq=nq, dtype=np.complex128,
        layout="face", enable_active_range=True, warmup=False,
    )

    # Exact reference from partner=True on the same face SUMMA path.
    weights_ref = st._tangential_weights(poles_d, iv_d, e_ref, t_node)
    ref_plus, ref_wt = st._tangential_contract(
        b_x, b_y, weights_ref, gemm=gemm, layout="face", intervals=iv_d, partner=True,
    )
    ref_plus_np, ref_wt_np = np.asarray(ref_plus), np.asarray(ref_wt)

    # Spy on _tangential_contract to verify partner=False (single SUMMA GEMM).
    seen_partner: list[bool] = []
    orig_contract = st._tangential_contract

    def _spy_contract(*args, **kwargs):
        seen_partner.append(bool(kwargs.get("partner", False)))
        return orig_contract(*args, **kwargs)

    monkeypatch.setattr(st, "_tangential_contract", _spy_contract)

    # (a) Standard pair output (raw_partner=False): keeps partner=True and avoids transpose_xy copy.
    with monkeypatch.context() as mp_tx:
        mp_tx.setattr(
            _coll, "transpose_xy",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("face raw_partner=False must not call transpose_xy")),
        )
        w_plus, w_t = jax.jit(
            lambda x, y, p, iv: st.synthesize_tangential_parents(
                x, y, p, iv, e_ref, t_node, mesh_xy=mesh, gemm=gemm,
                layout="face", active_range=True, same_factor=True,
                orientation="pair", raw_partner=False,
            )
        )(b_x, b_y, poles_d, iv_d)
    assert seen_partner == [True], f"expected form_pair=True (partner=True) for raw_partner=False, got {seen_partner}"
    np.testing.assert_allclose(np.asarray(w_plus), ref_plus_np, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(w_t), ref_wt_np, rtol=1e-13, atol=1e-13)

    # (b) Fused raw_partner=True on face layout (single SUMMA GEMM + ppermute without local swapaxes)
    seen_partner.clear()
    w_plus_raw, w_moved_raw = jax.jit(
        lambda x, y, p, iv: st.synthesize_tangential_parents(
            x, y, p, iv, e_ref, t_node, mesh_xy=mesh, gemm=gemm,
            layout="face", active_range=True, same_factor=True,
            orientation="pair", raw_partner=True,
        )
    )(b_x, b_y, poles_d, iv_d)
    assert seen_partner == [False], f"expected form_pair=False (partner=False) for raw_partner=True, got {seen_partner}"
    np.testing.assert_allclose(np.asarray(w_plus_raw), ref_plus_np, rtol=1e-13, atol=1e-13)
    # Local shard-wise transpose of raw partner (diagonal ranks read w_plus_raw,
    # off-diagonal ranks read w_moved_raw, matching lorrax_lg_project partner_transposed=1)
    # must match ref_wt identically.
    def _unraw_partner(p_tile, r_tile):
        src = jnp.where(jax.lax.axis_index("x") == jax.lax.axis_index("y"), p_tile, r_tile)
        return jnp.swapaxes(src, -1, -2)

    local_tr = jax.shard_map(
        _unraw_partner,
        mesh=mesh,
        in_specs=(P(None, "x", "y"), P(None, "x", "y")),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )(w_plus_raw, w_moved_raw)
    np.testing.assert_allclose(np.asarray(local_tr), ref_wt_np, rtol=1e-13, atol=1e-13)

    # (c) Mixed sector (same_factor=False) must still use partner=True.
    b_right_np = (rng.normal(size=(nq, mu, 3, cols)) + 1j * rng.normal(size=(nq, mu, 3, cols))) / 3.0
    b_y_mix = device_put_process_local(b_right_np, NamedSharding(mesh, spec_y))
    gemm_mix = gemm_plan(
        mesh, m=mu, k=cols, n=3 * mu, nq=nq, dtype=np.complex128,
        layout="face", enable_active_range=True, warmup=False,
    )
    seen_partner.clear()
    w_mix_p, w_mix_t = jax.jit(
        lambda x, y, p, iv: st.synthesize_tangential_parents(
            x, y, p, iv, e_ref, t_node, mesh_xy=mesh, gemm=gemm_mix,
            layout="face", active_range=True, same_factor=False,
            orientation="pair", raw_partner=False,
        )
    )(b_x, b_y_mix, poles_d, iv_d)
    assert seen_partner == [True]
    assert w_mix_p.shape == (nq, mu, 3 * mu) and w_mix_t.shape == (nq, mu, 3 * mu)

    # (d) Non-square mesh (1x4) keeps form_pair=True (partner=True) safely (verified via spy;
    #     panel_matmul itself only supports square meshes, so stubbing _tangential_contract verifies the guard).
    mesh_rect = _mesh1x4()
    b_x_r = device_put_process_local(b_np, NamedSharding(mesh_rect, spec_x))
    b_y_r = device_put_process_local(b_np, NamedSharding(mesh_rect, spec_y))
    poles_r = device_put_process_local(poles2_np, NamedSharding(mesh_rect, P()))
    iv_r = device_put_process_local(iv_np, NamedSharding(mesh_rect, P()))
    seen_partner.clear()
    monkeypatch.setattr(
        st,
        "_tangential_contract",
        lambda bx, by, w, *, gemm, layout, intervals=None, partner=False: (
            seen_partner.append(bool(partner))
            or ((jnp.zeros((nq, mu, mu), dtype=bx.dtype), jnp.zeros((nq, mu, mu), dtype=bx.dtype))
                if partner else jnp.zeros((nq, mu, mu), dtype=bx.dtype))
        ),
    )
    st.synthesize_tangential_parents(
        b_x_r, b_y_r, poles_r, iv_r, e_ref, t_node, mesh_xy=mesh_rect, gemm=gemm,
        layout="face", active_range=True, same_factor=True,
        orientation="pair", raw_partner=False,
    )
    assert seen_partner == [True]


# ===========================================================================
# 2. native_provider: _mapped_paths DSO filter, realpath memo, KV/flock hygiene
# ===========================================================================


def test_mapped_paths_filters_non_dso_dev_shm_and_symlink_retarget(tmp_path, monkeypatch):
    """_mapped_paths filters non-DSO mappings before realpath(), keeps exec /dev/shm/*.so, and never caches stale symlinks."""
    from lxkit import native_provider as npv

    assert not hasattr(npv, "_REALPATH_CACHE"), "process-lifetime _REALPATH_CACHE must not exist"
    assert not hasattr(npv, "_cached_realpath"), "process-lifetime _cached_realpath must not exist"

    lib_cuda = (tmp_path / "libcuda.so.1").resolve()
    lib_ffi = (tmp_path / "liblorrax_ffi.so").resolve()
    lib_ext = (tmp_path / "mod.cpython-312-x86_64-linux-gnu.so").resolve()
    lib_alias = tmp_path / "libalias.so"
    lib_retarget = (tmp_path / "libcuda_v2.so.1").resolve()
    pyc_file = tmp_path / "helper.cpython-312.pyc"
    whl_file = tmp_path / "pkg-1.0.whl"
    loc_file = tmp_path / "locale-archive"
    font_file = tmp_path / "DejaVuSans.ttf"
    for p in (lib_cuda, lib_ffi, lib_ext, lib_retarget, pyc_file, whl_file, loc_file, font_file):
        p.write_bytes(b"stub")
    lib_alias.symlink_to(lib_cuda)

    shm_dso_str = "/dev/shm/libjit_plugin.so"
    rows = [
        f"1000-2000 r-xp 0000 00:00 1 {lib_cuda}\n",
        f"2000-3000 r--p 1000 00:00 1 {lib_cuda}\n",
        f"3000-4000 r-xp 0000 00:00 2 {lib_ffi}\n",
        f"4000-5000 r-xp 0000 00:00 3 {lib_ext}\n",
        f"5000-6000 r-xp 0000 00:00 4 {lib_alias}\n",
        f"6000-7000 r-xp 0000 00:00 5 {lib_ffi} (deleted)\n",
        f"7000-8000 r--p 0000 00:00 6 {pyc_file}\n",
        f"8000-9000 r--p 0000 00:00 7 {whl_file}\n",
        f"9000-a000 r--p 0000 00:00 8 {loc_file}\n",
        f"a000-b000 r--p 0000 00:00 9 {font_file}\n",
        "b000-c000 rw-s 0000 00:05 10 /dev/nvidia0\n",
        "c000-d000 rw-s 0000 00:05 11 /dev/shm/scratch.so\n",
        f"c500-c900 r-xp 0000 00:05 12 {shm_dso_str}\n",
        "d000-e000 rw-p 0000 00:00 0 [heap]\n",
        "e000-f000 rw-p 0000 00:00 0 [anon:jit/code.so]\n",
        "f000-f100 rw-p 0000 00:00 0\n",
    ]
    maps_text = "".join(rows)

    real_rp = os.path.realpath
    rp_calls: list[str] = []

    def _spy_realpath(path):
        rp_calls.append(str(path))
        return real_rp(path)

    with monkeypatch.context() as mp_maps:
        mp_maps.setattr(npv, "open", lambda *a, **k: io.StringIO(maps_text), raising=False)
        mp_maps.setattr(npv, "os", SimpleNamespace(fspath=os.fspath, path=SimpleNamespace(realpath=_spy_realpath)))

        found = npv._mapped_paths()
        assert found == {lib_cuda, lib_ffi, lib_ext, Path(real_rp(shm_dso_str))}
        assert sorted(rp_calls) == sorted({str(lib_cuda), str(lib_ffi), str(lib_ext), str(lib_alias), shm_dso_str})
        assert "/dev/shm/scratch.so" not in rp_calls
        for bad in (pyc_file, whl_file, loc_file, font_file):
            assert str(bad) not in rp_calls

        # Retargeting lib_alias must be seen immediately on the next _mapped_paths() scan.
        lib_alias.unlink()
        lib_alias.symlink_to(lib_retarget)
        found2 = npv._mapped_paths()
        assert lib_retarget in found2

    # _mapped_sonames never calls _elf_phdr_soname or _elf_dynamic on non-DSO paths even if passed directly.
    assert not hasattr(npv, "_dl_sonames"), "dl_iterate_phdr-based _dl_sonames must be removed"
    phdr_calls: list[Path] = []
    elf_calls: list[Path] = []
    orig_phdr = npv._elf_phdr_soname
    monkeypatch.setattr(npv, "_elf_phdr_soname", lambda p: (phdr_calls.append(p), orig_phdr(p))[1])
    monkeypatch.setattr(npv, "_elf_dynamic", lambda p: (elf_calls.append(p) or {}))
    saved_soname = dict(npv._SONAME_CACHE)
    try:
        npv._SONAME_CACHE.clear()
        res = npv._mapped_sonames({pyc_file, loc_file, lib_ffi})
        assert res[pyc_file] == pyc_file.name
        assert res[loc_file] == loc_file.name
        assert phdr_calls == [lib_ffi]
        assert elf_calls == [lib_ffi]
    finally:
        npv._SONAME_CACHE.clear()
        npv._SONAME_CACHE.update(saved_soname)


def test_kv_sync_sha256_skips_flock_when_disk_cache_already_populated(tmp_path, monkeypatch):
    """_kv_sync_sha256 skips _disk_sha_flock and JSON rewrite when entries already exist."""
    from lxkit import native_provider as npv

    f1 = (tmp_path / "libbig.so").resolve()
    f1.write_bytes(b"payload-for-kv-sync")
    past = time.time() - 60.0
    os.utime(f1, (past, past))
    disk_cache_file = tmp_path / "native_sha256_v1.json"

    kv = _FakeKV()
    monkeypatch.setattr(npv, "_RACY_NS", 0)
    monkeypatch.setattr(npv, "_DISK_SHA_MIN_BYTES", 1)
    monkeypatch.setattr(npv, "_disk_sha_cache_path", lambda: disk_cache_file)
    monkeypatch.setattr(npv, "_is_node_local_path", lambda _p: False)

    saved_mem = dict(npv._SHA256_CACHE)
    saved_disk = dict(npv._DISK_SHA_CACHE)
    saved_loaded = npv._DISK_SHA_LOADED
    saved_synced = set(npv._KV_SHA_SYNCED)
    try:
        npv._SHA256_CACHE.clear()
        npv._DISK_SHA_CACHE.clear()
        npv._DISK_SHA_LOADED = False
        npv._KV_SHA_SYNCED.clear()

        # Rank 0 computes digest, persists disk JSON, and publishes KV payload.
        monkeypatch.setattr(npv, "_distributed_kv_context", lambda: (0, 2, kv))
        assert npv._kv_sync_sha256([f1], scope="warm_skip_test") is True
        assert disk_cache_file.is_file()

        # Rank 1 on a warm node: disk cache already holds the entry -> ZERO flock / flush!
        npv._SHA256_CACHE.clear()
        npv._DISK_SHA_CACHE.clear()
        npv._DISK_SHA_LOADED = False
        npv._KV_SHA_SYNCED.clear()

        flock_calls: list[object] = []
        orig_flock = npv._disk_sha_flock

        def _spy_flock(cp):
            flock_calls.append(cp)
            return orig_flock(cp)

        monkeypatch.setattr(npv, "_disk_sha_flock", _spy_flock)
        monkeypatch.setattr(npv, "_distributed_kv_context", lambda: (1, 2, kv))
        assert npv._kv_sync_sha256([f1], scope="warm_skip_test") is True
        assert flock_calls == [], f"expected 0 _disk_sha_flock calls on warm cache, got {flock_calls}"

        # _write_disk_sha_locked also skips os.replace when disk JSON already has identical entries.
        sig = npv._stat_sig(f1)
        assert sig is not None
        skey = npv._sig_key(sig)
        digest = npv._SHA256_CACHE[sig]
        monkeypatch.setattr(
            os, "replace",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("redundant os.replace")),
        )
        npv._write_disk_sha_locked(disk_cache_file, {skey: digest})
    finally:
        npv._SHA256_CACHE.clear()
        npv._SHA256_CACHE.update(saved_mem)
        npv._DISK_SHA_CACHE.clear()
        npv._DISK_SHA_CACHE.update(saved_disk)
        npv._DISK_SHA_LOADED = saved_loaded
        npv._KV_SHA_SYNCED.clear()
        npv._KV_SHA_SYNCED.update(saved_synced)


def test_read_bundle_cache_allows_subsequent_kv_sync_and_locate_library_defaults(tmp_path, monkeypatch):
    """_BUNDLE_CACHE hit still runs _kv_sync_sha256 when kv_sync=True; locate_library defaults kv_sync=False (non-collective)."""
    from lxkit import native_provider as npv

    assert inspect.signature(npv.locate_library).parameters["kv_sync"].default is False
    assert inspect.signature(npv.open_and_attest).parameters["kv_sync"].default is True

    manifest = (tmp_path / npv.BUNDLE_MANIFEST).resolve()
    lib_host = (tmp_path / "liblorrax_ffi_host.so").resolve()
    lib_cuda = (tmp_path / "liblorrax_ffi.so").resolve()
    for p in (manifest, lib_host, lib_cuda):
        p.write_bytes(b"bundle-stub")
        past = time.time() - 60.0
        os.utime(p, (past, past))

    monkeypatch.setattr(npv, "_RACY_NS", 0)
    att = npv.BundleAttestation(
        manifest_path=manifest,
        bundle_root=tmp_path.resolve(),
        bundle_id="a" * 64,
        source_revision="b" * 40,
        abi=15,
        libraries={"cpu": lib_host, "CUDA": lib_cuda},
        library_hashes={"cpu": "c" * 64, "CUDA": "d" * 64},
        private_libraries=(),
        closures={},
    )
    watched_sigs = tuple((p, npv._stat_sig(p)) for p in (manifest, lib_host, lib_cuda))
    cache_key = (os.path.realpath(manifest), 15)

    kv_calls: list[tuple[tuple[Path, ...], str]] = []
    monkeypatch.setattr(
        npv, "_kv_sync_sha256",
        lambda paths, *, scope, timeout_ms=0: (kv_calls.append((tuple(paths), scope)) or True),
    )

    saved_bundle = dict(npv._BUNDLE_CACHE)
    try:
        npv._BUNDLE_CACHE.clear()
        npv._BUNDLE_CACHE[cache_key] = (watched_sigs, att)

        # kv_sync=False hits cache without KV sync.
        out0 = npv._read_bundle(manifest, expected_abi=15, unusable_cls=npv.LibraryUnusable, kv_sync=False)
        assert out0 is att and kv_calls == []

        # Subsequent open_and_attest(..., kv_sync=True) MUST still trigger _kv_sync_sha256!
        out1 = npv._read_bundle(manifest, expected_abi=15, unusable_cls=npv.LibraryUnusable, kv_sync=True)
        assert out1 is att and len(kv_calls) == 1
        assert kv_calls[0][1] == f"bundle:{'a' * 16}"
        assert set(kv_calls[0][0]) == {lib_host, lib_cuda}
    finally:
        npv._BUNDLE_CACHE.clear()
        npv._BUNDLE_CACHE.update(saved_bundle)


# ===========================================================================
# 4. jax_compile_cache: zero os.listdir in scope probe + _ffi_identity skip scan
# ===========================================================================


def test_jax_compile_cache_scope_probe_zero_listdir_and_ffi_identity_skips_syspath(tmp_path, monkeypatch):
    """jax_compile_cache never calls os.listdir and _ffi_identity skips sys.path scans when loaded."""
    from common import jax_compile_cache as jcc
    from ffi.common import ffi_loader
    from lxkit import LEGS
    from lxkit import native_provider as npv

    # (a) AST check: zero os.listdir calls anywhere in src/common/jax_compile_cache.py.
    tree = ast.parse((REPO / "src/common/jax_compile_cache.py").read_text(encoding="utf-8"))
    listdir_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "listdir"
    ]
    assert listdir_calls == [], f"unexpected os.listdir in jax_compile_cache.py: {listdir_calls}"

    # (b) Behavioral check on _detect_cache_writer_info across 2 ranks (rank 0 + follower rank 1).
    kv = _FakeKV()
    monkeypatch.setattr(jcc, "_is_single_node_job", lambda _n: False)
    monkeypatch.setattr(
        os, "listdir",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("os.listdir must NEVER be called")),
    )
    results: dict[int, tuple[bool, bool, int]] = {}
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        try:
            results[rank] = jcc._detect_cache_writer_info(tmp_path, rank, 2, kv, timeout_ms=5000)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert errors == [], f"_detect_cache_writer_info raised: {errors}"
    assert results[0] == (True, False, 0)
    assert results[1] == (False, False, 0)

    # (c) _ffi_identity skips ffi_loader._candidate_paths() when target leg is already loaded.
    cuda_so = tmp_path / "liblorrax_ffi.so"
    cuda_so.write_bytes(b"loaded-cuda-so")
    jcc._FFI_IDENTITY_CACHE.clear()
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.setenv("JAX_PLATFORMS", "cuda,cpu")
    monkeypatch.setattr("lxkit.process_accelerator_leg", lambda **_kw: LEGS["CUDA"])
    monkeypatch.setattr(ffi_loader, "loaded_lib_path", lambda plat: str(cuda_so) if plat == "CUDA" else None)
    monkeypatch.setattr(
        ffi_loader, "_candidate_paths",
        lambda _plat: (_ for _ in ()).throw(AssertionError("_candidate_paths should not scan sys.path when loaded")),
    )
    monkeypatch.setattr(
        npv, "native_closure_content_identity_or_expected",
        lambda plat, cands: f"loaded-{plat}-{len(list(cands))}",
    )
    tag = jcc._ffi_identity()
    assert tag.startswith("ffi-")
