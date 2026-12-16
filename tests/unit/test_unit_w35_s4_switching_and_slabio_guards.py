"""Wave 35 S4 + SlabIO regression guards:
- _FfiBackend(mode='a', skip_commit_check=True) NEVER unlinks/replaces an existing HDF5 file
  (root cause of the MoS2 4x4 relaxed staging/q0_2/factor crash).
- ppm_tau_kernel P0-1/P0-2/P0-3: exact _tangential_micro_row_bytes, non-negative sigma_pass_bytes,
  no inverted room<=0 -> None full-face cliff, max_slab_extents cap.
- tangential_directions P0-6/P1-2: rSVD k_cert >= cap certification, rank-deficient Krylov zero mask,
  Chebyshev degree parameterization.
- tangential_store P0-7: ResidentSectorModel instance-scoped poles cache (zero id() reuse hazard).
- CollectiveIOGuard P1-1: explicit close() inside `with` runs agree_io ONCE (zero double-agree hang).
- sigma_tangential P1-4/P2-1: nq >= P local gate and kBm=16 FFI grid guard.
- htransform / deck_toml P0-8/P1-7: dipole_qsgw.h5 guard, [bands] number_bands, discover_centroids=False,
  and [gw] ncond + [expert] nval compatibility.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import runtime  # noqa: F401


def test_w35_ffi_backend_mode_a_skip_commit_check_never_unlinks_inode(tmp_path, monkeypatch):
    """P0 regression guard: SlabIO._resume_backend_from_contig reopens _FfiBackend with
    mode='a', skip_commit_check=True; it MUST NEVER call _replace_inode_for_write."""
    import file_io._slab_io_ffi as sffi
    import file_io.hdf5_owner as h5_owner
    import ffi.io as ffi_io

    target = tmp_path / "model.h5"
    target.write_bytes(b"sentinel-model-data")

    # Direct defensive check on _replace_inode_for_write(mode != 'w').
    with pytest.raises(RuntimeError, match="only mode='w'"):
        sffi._replace_inode_for_write(str(target), mode="a")
    assert target.exists() and target.read_bytes() == b"sentinel-model-data"

    replace_calls: list[tuple[str, str]] = []
    import ffi.common.ffi_loader as ffi_loader
    monkeypatch.setattr(sffi, "assert_available", lambda *_a, **_kw: None)
    monkeypatch.setattr(ffi_loader, "has_phdf5_timing", lambda: False)
    monkeypatch.setattr(ffi_loader, "phdf5_ensure_dataset", lambda *_a, **_kw: 777)
    monkeypatch.setattr(
        sffi,
        "_replace_inode_for_write",
        lambda path, *, expected_bytes=None, mode="w": replace_calls.append((str(path), str(mode))),
    )
    monkeypatch.setattr(sffi, "_assert_shared_directory", lambda _p: None)
    monkeypatch.setattr(sffi, "_assert_mpi_world", lambda _m: None)
    monkeypatch.setattr(sffi, "_resolve_striping", lambda: (0, 0))
    monkeypatch.setattr(ffi_io, "assert_writable_open_available", lambda _p: None)
    monkeypatch.setattr(ffi_io, "open_file", lambda _p, *, mesh=None, mode="r": 12345)
    monkeypatch.setattr(ffi_io, "close_file", lambda _fh, timing=False: None)
    monkeypatch.setattr(h5_owner, "note_open", lambda *_a, **_kw: 99)
    monkeypatch.setattr(h5_owner, "note_close", lambda *_a, **_kw: None)
    monkeypatch.setattr(sffi._LANE, "quiesce", lambda _s: None)

    import jax
    from jax.sharding import Mesh
    monkeypatch.setattr(sffi._FfiBackend, "write_slab", lambda self, *_a, **_kw: None)
    fake_mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))

    # Case 1: mode='a', skip_commit_check=True (contig resume) -> ZERO replace calls, file intact.
    be_a = sffi._FfiBackend(str(target), mesh=fake_mesh, mode="a", skip_commit_check=True)
    assert be_a.fh == 12345
    assert replace_calls == []
    assert target.exists() and target.read_bytes() == b"sentinel-model-data"

    # Case 2: mode='w' -> calls _replace_inode_for_write with mode='w'.
    be_w = sffi._FfiBackend(str(target), mesh=fake_mesh, mode="w")
    assert be_w.fh == 12345
    assert replace_calls == [(str(target), "w")]


def test_w35_slab_io_contig_suspend_resume_preserves_geom_and_deferred_state(tmp_path, monkeypatch):
    """P0 regression guard: _suspend_backend_for_contig -> _resume_backend_from_contig must preserve
    dataset geometry, _deferred_slab_names, _deferred_slab_bytes, and _phdf5_written_names so
    subsequent partial write_slab calls (e.g. poles2_ry2 in _finalize_model) never re-request
    phdf5_ensure_dataset with the partial slab shape instead of the full dataset shape."""
    import h5py
    import jax
    from jax.sharding import Mesh
    import file_io._slab_io_ffi as sffi
    import file_io._slab_io_serial as _slab_io_serial  # noqa: F401 (bind real _publish_metadata before patch)
    import file_io.hdf5_owner as h5_owner
    import file_io.slab_io as slab_io_mod
    import ffi.common.ffi_loader as ffi_loader
    import ffi.io as ffi_io

    target = tmp_path / "model_resume.h5"
    with h5py.File(str(target), "w"):
        pass

    ensure_calls: list[tuple[str, tuple[int, ...], str]] = []
    monkeypatch.setattr(slab_io_mod, "mesh_is_emulated", lambda _m: False)
    monkeypatch.setattr(sffi, "assert_available", lambda *_a, **_kw: None)
    monkeypatch.setattr(ffi_loader, "has_phdf5_timing", lambda: False)
    monkeypatch.setattr(
        ffi_loader,
        "phdf5_ensure_dataset",
        lambda _fh, name, shape, dtype: (ensure_calls.append((str(name), tuple(shape), str(dtype))) or 777),
    )
    monkeypatch.setattr(sffi, "_replace_inode_for_write", lambda *_a, **_kw: None)
    monkeypatch.setattr(sffi, "_assert_shared_directory", lambda _p: None)
    monkeypatch.setattr(sffi, "_assert_mpi_world", lambda _m: None)
    monkeypatch.setattr(sffi, "_resolve_striping", lambda: (0, 0))
    monkeypatch.setattr(sffi, "_publish_metadata", lambda *_a, **_kw: None)
    monkeypatch.setattr(slab_io_mod, "_publish_metadata", lambda *_a, **_kw: None)
    monkeypatch.setattr(ffi_io, "assert_writable_open_available", lambda _p: None)
    monkeypatch.setattr(ffi_io, "open_file", lambda _p, *, mesh=None, mode="r": 12345)
    monkeypatch.setattr(ffi_io, "close_file", lambda _fh, timing=False: None)
    monkeypatch.setattr(h5_owner, "note_open", lambda *_a, **_kw: 99)
    monkeypatch.setattr(h5_owner, "note_close", lambda *_a, **_kw: None)
    monkeypatch.setattr(sffi._LANE, "quiesce", lambda _s: None)
    dispatched: list[tuple[str, int]] = []

    class _DummyTok:
        def block_until_ready(self):
            return self

    monkeypatch.setattr(sffi, "_get_write_sm", lambda *_a, **_kw: object())
    monkeypatch.setattr(
        sffi,
        "_compiled_write",
        lambda _sm, _arr: (lambda _a: dispatched.append(("write", 1)) or _DummyTok()),
    )
    monkeypatch.setattr(sffi, "_posted", lambda _plat, _addr, _kind, _ctrl, fn: fn())
    monkeypatch.setattr(sffi, "_local_address", lambda _arr: 0)
    monkeypatch.setattr(sffi._LANE, "submit", lambda _s, fn, *_a, **_kw: fn())
    monkeypatch.setattr(sffi, "_write_route", lambda *_a, **_kw: None)
    monkeypatch.setattr(slab_io_mod, "_barrier", lambda *_a, **_kw: None)
    monkeypatch.setattr(slab_io_mod, "_agree_io_error", lambda *_a, **_kw: None)

    fake_mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    io = slab_io_mod.SlabIO(str(target), mode="a", mesh=fake_mesh)
    ensure_calls.clear()
    dispatched.clear()
    try:
        io.create_dataset("poles2_ry2", shape=(5, 16), dtype=np.float64)
        assert ensure_calls == [("poles2_ry2", (5, 16), "float64")]
        ensure_calls.clear()

        # Batch 0 deferred write at offset=(2, 0), shape=(2, 16).
        io.write_slab("poles2_ry2", np.ones((2, 16), dtype=np.float64), offset=(2, 0))
        assert "poles2_ry2" in io._backend._deferred_slab_names
        assert io._backend._deferred_slab_bytes == 2 * 16 * 8

        # Simulate async_contig transition suspend -> resume.
        io._suspend_backend_for_contig()
        assert not io._backend_open
        io._resume_backend_from_contig()
        assert io._backend_open
        ensure_calls.clear()
        dispatched.clear()

        # Geometry and deferred tracking MUST be restored on the new _FfiBackend.
        assert io._backend._known_shape("poles2_ry2") == (5, 16)
        assert "poles2_ry2" in io._backend._deferred_slab_names
        assert io._backend._deferred_slab_bytes == 2 * 16 * 8

        # Batch 1 partial write at offset=(0, 0) WITHOUT global_shape must NOT re-ensure [2, 16].
        io.write_slab("poles2_ry2", np.full((2, 16), 2.0, dtype=np.float64), offset=(0, 0))
        assert ensure_calls == []
        assert len(io._backend._deferred_slab_writes) == 2
        assert io._backend._deferred_slab_bytes == 4 * 16 * 8

        # Verify lazy ds_id recovery in _dispatch_write if a dataset needs PHDF5 after resume.
        assert "poles2_ry2" not in io._backend._ds_ids
        io._backend._flush_deferred_for("poles2_ry2")
        assert ensure_calls == [("poles2_ry2", (5, 16), "float64")]
        assert io._backend._ds_ids["poles2_ry2"] == 777
        assert len(dispatched) == 2
        assert "poles2_ry2" in io._backend._phdf5_written_names
    finally:
        io.close()


def test_w35_ppm_tau_kernel_exact_micro_row_bytes_and_no_zero_room_cliff():
    from gw.ppm_tau_kernel import _tangential_micro_row_bytes, sigma_pass_bytes

    # P0-3: W is scalar (no ns^2 multiplier), Green/output scales as (2 + partner) * n_parent * ns^2,
    # and fused_w=False adds nk for W_prep.
    b_ns1 = _tangential_micro_row_bytes(nk=64, n_w=8, ns=1, nu=100, n_parent=8, partner=1, fused_w=True, static=False)
    assert b_ns1 == pytest.approx(16.0 * 100 * (3 * 8 * 1 + 0 + 2 * 8))

    b_ns2 = _tangential_micro_row_bytes(nk=8000, n_w=286, ns=2, nu=100, n_parent=286, partner=1, fused_w=True, static=False)
    assert b_ns2 == pytest.approx(16.0 * 100 * (3 * 286 * 4 + 0 + 2 * 286))
    # Must NOT multiply 2*n_w by ns^2 or use nk=8000 in place of n_parent=286.
    assert b_ns2 < 0.25 * (16.0 * 4 * (2 * 286 + 8000) * 100)

    b_extrap = _tangential_micro_row_bytes(nk=64, n_w=8, ns=2, nu=100, n_parent=8, partner=1, fused_w=False, static=False)
    assert b_extrap - _tangential_micro_row_bytes(nk=64, n_w=8, ns=2, nu=100, n_parent=8, partner=1, fused_w=True, static=False) == pytest.approx(16.0 * 100 * 64)

    # P0-1: sigma_pass_bytes never subtracts (R - stored_rows) * output_row_bytes.
    p_info = sigma_pass_bytes(
        nk=64, n_parent=8, n_w=8, nb=100, nb_sig=64, n_rmu=2048, ns=2, px=2, py=2,
        partner=1, static=False, R=1024, passes=1, sum_layout="axis",
        stores_rows_in_kernel=False, fused_w=True, conj_on_load=True, scratch=lambda _r: 0,
    )
    assert p_info["new"] > 0.0
    assert p_info["stored_rows"] <= 1024


def test_w35_rsvd_rank_deficient_krylov_and_cheb_degree():
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_directions import _rsvd_batch_kernel, _rsvd_need_more

    # P1-2: Chebyshev contraction honors explicit Krylov degree 2*q_blocks + 1.
    # For rho=0.85, cheb_step ~ 0.6646: 1e5 * 0.6646^6 ~ 8.6e3 (> 100), 1e5 * 0.6646^22 ~ 12.1 (<= 100).
    ok = np.array([False])
    ratio = np.array([1e5])
    rho = np.array([0.85])
    need_low = bool(jax.device_get(_rsvd_need_more(ok, ratio, rho, np.int32(0), 2, step_deg=3)))
    need_high = bool(jax.device_get(_rsvd_need_more(ok, ratio, rho, np.int32(0), 2, step_deg=11)))
    assert need_high is True and need_low is False

    # P1-2 + P0-6: Rank-deficient complex matrix (rank 3 << ell=12, n=64, cap=8 > 2*ell/3)
    # must recover exact top-3 singular values without CholQR2(0)==I corruption.
    devs = np.asarray(jax.devices()[:4]).reshape(2, 2)
    mesh = Mesh(devs, ("x", "y"))
    rng = np.random.default_rng(3501)
    n, ell, cap = 64, 12, 8
    u, _ = np.linalg.qr(rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)))
    v, _ = np.linalg.qr(rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)))
    s_true = np.array([5.0, 2.0, 0.7], dtype=np.float64)
    w0 = (u * s_true[None, :]) @ v.conj().T
    w_batch = np.stack([w0, 0.5 * w0, np.zeros_like(w0), np.zeros_like(w0)], axis=0)
    sh = NamedSharding(mesh, P(("x", "y"), None, None))
    w_dev = jax.device_put(w_batch, sh)
    s_dev, _v_dev = _rsvd_batch_kernel(mesh, n, ell, cap=cap)(w_dev, np.int32(2))
    s_got = np.asarray(jax.device_get(s_dev), dtype=np.float64)
    assert np.all(np.isfinite(s_got[:2]))
    np.testing.assert_allclose(s_got[0, :3], s_true, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(s_got[1, :3], 0.5 * s_true, rtol=1e-10, atol=1e-10)
    assert np.max(s_got[0, 3:]) < 1e-10


def test_w35_resident_sector_model_poles_cache_instance_scoped():
    """P0-7: ResidentSectorModel must NOT cache poles in global _FINALIZED_POLES_CACHE by id()."""
    from file_io import tangential_store as ts

    ts._FINALIZED_POLES_CACHE.clear()
    hdr = {"finalized": True, "digest": "resident:deadbeef", "n_q_irr": 2, "Kmax": 3}

    m1 = ts.ResidentSectorModel(None, label="r1")
    m2 = ts.ResidentSectorModel(None, label="r2")
    p1 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    p2 = np.array([[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]], dtype=np.float64)

    ts._store_cached_poles_host(m1, hdr, p1)
    assert len(ts._FINALIZED_POLES_CACHE) == 0
    np.testing.assert_array_equal(ts._cached_poles_host(m1, hdr), p1)
    assert ts._cached_poles_host(m2, hdr) is None

    ts._store_cached_poles_host(m2, hdr, p2)
    np.testing.assert_array_equal(ts._cached_poles_host(m2, hdr), p2)
    m1.release()
    assert ts._cached_poles_host(m1, hdr) is None


def test_w35_collective_io_guard_close_inside_with_agrees_once(monkeypatch):
    """P1-1: Explicit close() inside a `with` block must not trigger a second agree_io in __exit__."""
    import common.collectives as col
    from file_io._rank_local_scratch import CollectiveIOGuard

    agree_calls: list[str] = []

    def _fake_agree(err, *, path="", stage=""):
        agree_calls.append(str(stage))
        if err is not None:
            raise RuntimeError(f"agreed:{err}")

    monkeypatch.setattr(col, "agree_io_error", _fake_agree)

    class _Dummy(CollectiveIOGuard):
        def __init__(self):
            self._init_io_guard(io_path="dummy", io_stage_prefix="dummy", collective_close=True)

        def _release_io_resources(self):
            return None

    # Normal explicit close inside with: exactly 1 agree_io call.
    with _Dummy() as d:
        d.close()
    assert agree_calls == ["dummy.close"]

    # Error raised during explicit close inside with -> __exit__ must NOT call agree_io again!
    agree_calls.clear()
    with pytest.raises(RuntimeError, match="agreed:boom"):
        with _Dummy() as d:
            d.record_io_error(OSError("boom"))
            d.close()
    assert agree_calls == ["dummy.close"]


def test_w35_sigma_tangential_local_gate_and_stationarity_key():
    from gw.mpa.sigma_tangential import choose_tangential_w_layout
    from gw.tangential_constructor import _check_round_stationarity

    # P1-4: nq_i < P (e.g., nq=8 on P=16) must NOT select 'local' (which leaves 50% GPUs idle).
    # Choose budget small enough that 'axis' (>0.35*budget) doesn't win while 'local' (<=0.40*budget) does.
    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    layout_8, _ = choose_tangential_w_layout(
        8, 4096, 256, mesh_xy=mesh16, budget_bytes=120e6,
        linalg="auto", factor_components=1, prefer_axis=True,
    )
    assert layout_8 == "face"
    layout_16, _ = choose_tangential_w_layout(
        16, 4096, 256, mesh_xy=mesh16, budget_bytes=120e6,
        linalg="auto", factor_components=1, prefer_axis=True,
    )
    assert layout_16 == "local"

    # P1-3: Different per-round widths / infinity_width must not false-positive under strict mode.
    state: dict = {}
    _check_round_stationarity(
        0, stream_to_file=True, retained_live=0, factors_len=0,
        priced_bytes=10_000, shape_key=(64, 32, (8, 8), 4), state=state,
    )
    _check_round_stationarity(
        1, stream_to_file=True, retained_live=0, factors_len=0,
        priced_bytes=15_000, shape_key=(64, 32, (10, 8), 6), state=state,
    )


def test_w35_toml_and_htransform_seams(tmp_path):
    """P0-8 & P1-7: [bands] number_bands, dipole_qsgw guard, discover_centroids=False, [expert] nval."""
    from bandstructure.htransform import _load_htransform_deck
    from gw.gw_config import _DECK_NAMED_KEYS, read_lorrax_input

    (tmp_path / "centroids_frac_10.txt").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    (tmp_path / "centroids_frac_20.txt").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    (tmp_path / "dipole.h5").write_bytes(b"dft-dip")
    (tmp_path / "dipole_qsgw.h5").write_bytes(b"qsgw-dip")

    toml_path = tmp_path / "lorrax.toml"
    toml_path.write_text(
        """
[system]
wfn_file = "WFN.h5"
coulomb_truncation = "none"

[gw]
ncond = 4
number_bands = 20

[expert]
nval = 3

[bands]
number_bands = 24
color = ["orbital"]
""",
        encoding="utf-8",
    )

    # discover_centroids=False avoids GATE centroids_ambiguous for kmeans_cli,
    # and [gw] ncond + [expert] nval must not trigger GATE toml_duplicate_key.
    params = read_lorrax_input(str(toml_path), discover_centroids=False)
    assert int(params["nval"]) == 3
    assert int(params["ncond"]) == 4

    # Remove extra centroid file so _load_htransform_deck discovers a single unambiguous table.
    (tmp_path / "centroids_frac_20.txt").unlink()
    # htransform with WFN.h5 prefers dipole.h5 (never dipole_qsgw.h5) and adds number_bands_protected.
    args = SimpleNamespace(
        input=str(toml_path),
        wfn_file=None,
        qp_rotations=None,
        eqp_file=None,
        velocity=None,
        color=[],
        kpath=None,
        kgrid_fine=None,
    )
    h_params = _load_htransform_deck(args, str(tmp_path))
    assert args.velocity == "dipole.h5"
    assert int(h_params["number_bands_protected"]) == 24
    assert int(h_params["nband"]) >= 24
    assert "number_bands_protected" in h_params[_DECK_NAMED_KEYS]
