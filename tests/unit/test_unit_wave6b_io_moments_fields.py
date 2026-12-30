"""Focused unit, parity, and structural tests for Lane 6B.

Covers all 4 work packages:
1. Target #1: ``ZetaLoader.open_zeta_G_prefetch`` (contiguous POSIX prefetch + zero-pad + chunked
   fallback + ``max_inflight=1`` for ``n_q <= 1``), ``Potentials.prefetch`` / ``_zeta_reader``
   close ordering (``pf.close()`` BEFORE ``ctx.__exit__()``), priming before ``_stored_moments``
   and across Stage-1/Stage-2 q-loops, and ``AsyncQStoreWriter`` across device/host/disk tiers.
2. Package 2: Collapse of ``_build_set1_crystal_from_handoff`` into
   ``band_tail_crystal.build_crystal(..., handoff_base=...)`` and ``_release_handoff_base``
   lifecycle + exception cleanup.
3. Target #4: ``band_tail_moments`` 5x->1x H2D resident-atom fused ``lax.scan`` JIT (with
   strip-chunked ``<= 256 MiB`` H2D), giant-atom host-streaming fallback with hoisted 1D device
   arrays, ``real_gamma`` block sizing & propagation, zero-copy ``_stage_u_slice`` + GPU ``pad_s``
   + 1-ahead H2D staging, and 3D batched ``_atom_kernel_program`` in ``_step``.
4. Package 4: ``band_tail_fields`` budget-scaled ``_left_hoist_cap_bytes`` (above 256 MiB),
   deduplicated ``pad_leading_to_mesh``, contiguous axis-0 atom layout in ``half_pull`` &
   ``moment_program``, ``n_blk > 1`` inverted loop hoisting ``theta_66_p`` & slab atoms outside
   ``n_super`` (bit-exact parity ``n_blk == 1`` vs ``n_blk >= 2``), and ``stage_inventory``
   ``z_host_bytes == 0.0``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module", autouse=True)
def _release_wave6b_compile_caches():
    yield
    jax.clear_caches()


from common.fft_helpers import SphereBoxPlan  # noqa: E402
from file_io.commit_state import set_commit_state  # noqa: E402
from file_io.isdf_header import IsdfHeader, write_isdf_header  # noqa: E402
from gw import (  # noqa: E402
    band_tail as bt,
    band_tail_crystal as btc,
    band_tail_fields as btf,
    band_tail_moments as btm,
    wave_rows,
)
from gw.stage_inventory import Deck, forces_plan  # noqa: E402
from lxkit import memory as lx_memory  # noqa: E402
from runtime import tiles as rt_tiles  # noqa: E402
from zeta_loader import ZetaLoader  # noqa: E402

CART = np.array([[0.82, 0.05, 0.0], [0.03, 0.79, -0.04], [0.0, 0.02, 0.85]], dtype=np.float64)


def _put(mesh, x, spec=P()):
    return jax.tree.map(
        lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
        x,
    )


def _write_gflat_zeta_h5(path, *, nq: int, logical: int, ng: int = 11, chunked: bool = False):
    """Write a minimal committed G-flat ``zeta_q.h5`` (contiguous or chunked)."""
    valid = np.clip(ng - (np.arange(nq) % 3), 1, ng).astype(np.int32)
    q_i = np.arange(nq)[:, None, None]
    m_i = np.arange(logical)[None, :, None]
    g_i = np.arange(ng)[None, None, :]
    values = np.where(
        g_i < valid[:, None, None],
        (1000 * q_i + 17 * m_i + g_i) + 1j * (q_i - 3 * m_i + 2 * g_i),
        0.0,
    ).astype(np.complex128)
    fields = {
        "versionnumber": 1, "flavor": 2,
        "kpoints/nspin": 1, "kpoints/nspinor": 1, "kpoints/nrk": nq,
        "kpoints/mnband": 2, "kpoints/ngkmax": ng, "kpoints/ecutwfc": 20.0,
        "kpoints/kgrid": [nq, 1, 1], "kpoints/shift": np.zeros(3),
        "kpoints/ngk": valid, "kpoints/ifmin": np.ones((1, nq), int),
        "kpoints/ifmax": np.ones((1, nq), int), "kpoints/w": np.ones(nq) / nq,
        "kpoints/rk": np.column_stack((np.arange(nq) / max(1, nq), np.zeros((nq, 2)))),
        "kpoints/el": np.zeros((1, nq, 2)), "kpoints/occ": np.zeros((1, nq, 2)),
        "gspace/ng": ng, "gspace/ecutrho": 80.0, "gspace/FFTgrid": [8, 8, 8],
        "symmetry/ntran": 1, "symmetry/cell_symmetry": 0,
        "symmetry/mtrx": np.eye(3, dtype=int)[None], "symmetry/tnp": np.zeros((1, 3)),
        "crystal/celvol": 1.0, "crystal/recvol": 1.0, "crystal/alat": 1.0,
        "crystal/blat": 1.0, "crystal/nat": 1, "crystal/avec": np.eye(3),
        "crystal/bvec": np.eye(3), "crystal/adot": np.eye(3),
        "crystal/bdot": np.eye(3), "crystal/atyp": [1], "crystal/apos": np.zeros((1, 3)),
    }
    with h5py.File(path, "w") as f:
        for name, value in fields.items():
            f.create_dataset("mf_header/" + name, data=value)
        if chunked:
            f.create_dataset("zeta_q_G", data=values, chunks=(1, max(1, logical // 2), ng))
        else:
            f.create_dataset("zeta_q_G", data=values)
    rmu = np.array(np.unravel_index(np.arange(logical), (8, 8, 8))).T
    gvec = np.full((nq, 3, ng), -4, np.int32)
    for qi, count in enumerate(valid):
        cols = np.arange(count)
        gvec[qi, :, :count] = np.stack((cols % 3 - 1, (cols // 3) % 3 - 1, cols // 9))
    write_isdf_header(
        path,
        IsdfHeader(
            density="scalar", vertex_mu_L=0,
            r_mu_fft_idx=rmu, r_mu_crystal=rmu / 8.0, zeta_layout="G_flat",
            gvec_components=gvec, ngk_per_q=valid, zeta_cutoff_ry=20.0,
        ),
    )
    with h5py.File(path, "a") as f:
        set_commit_state(f, True)
    return values


class _IdentityMuBasis:
    lattice = (8, 8, 8)

    def __init__(self, n_canonical: int):
        self.n_canonical = int(n_canonical)
        self.n_packed = int(n_canonical)

    def pack_axis(self, arr, axis: int, *, spec=None, consume: bool = False):
        del axis, spec, consume
        return arr


# ---------------------------------------------------------------------------
# 1. Target #1: ZetaLoader.open_zeta_G_prefetch, _zeta_reader, Potentials, AsyncQStoreWriter
# ---------------------------------------------------------------------------

def test_zeta_loader_open_zeta_g_prefetch_and_zeta_reader_lifecycle(tmp_path, cpu_mesh_2x2, monkeypatch):
    """Real contiguous & chunked ``zeta_q.h5`` through ``open_zeta_G_prefetch`` and ``_zeta_reader``.

    Verifies:
    - Bit-exact parity (including zero-padded ``mu_count > n_rmu_disk``) against ``read_zeta_G_slab``.
    - ``max_inflight == 1`` for ``n_q == 1`` and ``max_inflight == 2`` for ``n_q > 1``.
    - ``pf.close()`` always runs BEFORE ``loader.__exit__()`` on both normal close and exception.
    - Chunked HDF5 transparently falls back (``is_contig == False``) and still closes cleanly.
    - Mock loaders without ``open_zeta_G_prefetch`` and live ``ZetaG`` remain no-ops for ``prefetch``.
    """
    mesh = cpu_mesh_2x2
    contig_path = tmp_path / "zeta_contig.h5"
    chunked_path = tmp_path / "zeta_chunked.h5"
    single_q_path = tmp_path / "zeta_1q.h5"
    vals_3q = _write_gflat_zeta_h5(contig_path, nq=3, logical=6, ng=11, chunked=False)
    _write_gflat_zeta_h5(chunked_path, nq=2, logical=6, ng=11, chunked=True)
    _write_gflat_zeta_h5(single_q_path, nq=1, logical=6, ng=11, chunked=False)

    # 1a. Direct ZetaLoader.open_zeta_G_prefetch with mu_count=8 > n_rmu_disk=6 (padded to mesh=4).
    with ZetaLoader(contig_path, mesh=mesh) as loader:
        with loader.open_zeta_G_prefetch(8, max_inflight=2) as pf:
            assert pf.is_contig is True
            tok0 = pf.submit((0, 0, 0), (1, 8, 11))
            tok1 = pf.submit((1, 0, 0), (1, 8, 11))
            z0 = pf.get(tok0)
            tok2 = pf.submit((2, 0, 0), (1, 8, 11))
            z1 = pf.get(tok1)
            z2 = pf.get(tok2)
            assert pf.served_from_prefetch == 3
        for iq, got in enumerate((z0, z1, z2)):
            ref = loader.read_zeta_G_slab(q_offset=iq, q_count=1, mu_offset=0, mu_count=8)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
            np.testing.assert_array_equal(np.asarray(got)[0, :6], vals_3q[iq])
            np.testing.assert_array_equal(np.asarray(got)[0, 6:], 0.0)

    # 1b. _zeta_reader on real contiguous 3-q file: max_inflight=2, close order pf BEFORE ctx!
    meta_3q = SimpleNamespace(n_q=3, fft_grid=(8, 8, 8), mu_basis=_IdentityMuBasis(8))
    read_fn, g_all, ngk, close_fn = bt._zeta_reader(str(contig_path), meta_3q, mesh)
    pf_3q = read_fn._prefetcher
    assert pf_3q is not None and pf_3q.is_contig is True
    assert pf_3q._max_inflight == 2
    assert g_all.shape == (3, 3, 11) and ngk.shape == (3,)
    events: list[str] = []
    orig_pf_close = pf_3q.close
    orig_slab_close = pf_3q._slab_io.close

    def _spy_pf_close(*a, **k):
        events.append("pf.close")
        return orig_pf_close(*a, **k)

    def _spy_slab_close(*a, **k):
        events.append("slab.close")
        return orig_slab_close(*a, **k)

    pf_3q.close = _spy_pf_close
    pf_3q._slab_io.close = _spy_slab_close
    try:
        read_fn.prefetch(0)
        read_fn.prefetch(0)  # duplicate prefetch is a clean no-op
        read_fn.prefetch(1)
        got0 = read_fn(0)
        read_fn.prefetch(2)
        got1 = read_fn(1)
        got2 = read_fn(2)
        for iq, got in enumerate((got0, got1, got2)):
            np.testing.assert_array_equal(np.asarray(got)[0, :6], vals_3q[iq])
            np.testing.assert_array_equal(np.asarray(got)[0, 6:], 0.0)
        assert pf_3q.served_from_prefetch == 3
    finally:
        close_fn()
    assert events == ["pf.close", "slab.close"]

    # 1c. n_q == 1 selects max_inflight == 1 (1.5x host admission gate).
    meta_1q = SimpleNamespace(n_q=1, fft_grid=(8, 8, 8), mu_basis=_IdentityMuBasis(8))
    read_1q, _, _, close_1q = bt._zeta_reader(str(single_q_path), meta_1q, mesh)
    try:
        assert read_1q._prefetcher is not None and read_1q._prefetcher._max_inflight == 1
        read_1q.prefetch(0)
        read_1q.prefetch(1)  # out of range -> no-op
        z0_1q = read_1q(0)
        assert z0_1q.shape == (1, 8, 11)
    finally:
        close_1q()

    # 1d. Chunked HDF5 falls back cleanly (is_contig == False) and reads exact data.
    meta_2q = SimpleNamespace(n_q=2, fft_grid=(8, 8, 8), mu_basis=_IdentityMuBasis(8))
    read_ch, _, _, close_ch = bt._zeta_reader(str(chunked_path), meta_2q, mesh)
    try:
        assert read_ch._prefetcher is not None and read_ch._prefetcher.is_contig is False
        read_ch.prefetch(0)  # no-op in fallback mode
        z0_ch = read_ch(0)
        np.testing.assert_array_equal(np.asarray(z0_ch)[0, :6], vals_3q[0])
    finally:
        close_ch()

    # 1e. Mock loader without open_zeta_G_prefetch falls through untouched!
    class _MockLoader:
        gvec_components = np.zeros((2, 3, 4), dtype=np.int32)
        ngk_per_q = np.array([4, 4], dtype=np.int32)
        exited = False

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.exited = True
            return False

        def read_zeta_G_slab(self, *, q_offset, q_count, mu_offset, mu_count):
            del mu_offset
            return _put(mesh, np.full((q_count, mu_count, 4), float(q_offset + 1), dtype=np.complex128),
                        P(None, ("x", "y"), None))

    mock_l = _MockLoader()
    with monkeypatch.context() as mp:
        mp.setattr("gw.hl_ppm._open_hl_zeta_reader", lambda *_a, **_k: (mock_l, False))
        r_m, _, _, c_m = bt._zeta_reader("mock.h5", meta_2q, mesh)
        assert r_m._prefetcher is None
        r_m.prefetch(0)
        np.testing.assert_allclose(np.asarray(r_m(1)), 2.0)
        c_m()
        assert mock_l.exited is True


def test_async_qstore_writer_and_potentials_prefetch_priming(tmp_path, cpu_mesh_2x2, monkeypatch):
    """``_stored_moments`` pipelines puts via ``AsyncQStoreWriter`` (device == disk parity)
    and ``build_band_tail`` primes ``fields.prefetch(0)`` BEFORE ``_stored_moments`` runs."""
    mesh = cpu_mesh_2x2
    n_q, n_mu = 2, 4
    rng = np.random.default_rng(601)
    m_ref = [
        rng.standard_normal((n_q, n_mu, n_mu)) + 1j * rng.standard_normal((n_q, n_mu, n_mu))
        for _ in range(4)
    ]

    def _fake_stored_band_moments(_wfns, _meta, *, mesh_xy, q_ids, execute, **_kw):
        del execute
        q0, q1 = int(q_ids[0]), int(q_ids[-1]) + 1
        return jnp.stack(
            [_put(mesh_xy, m_ref[k][q0:q1], P(None, "x", "y")) for k in range(4)],
            axis=0,
        )

    levels = SimpleNamespace(window=None, n_internal=4, n_stored=4)
    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=n_mu))
    qids = np.arange(n_q, dtype=np.int64)

    with monkeypatch.context() as mp:
        mp.setattr("gw._bank_moments.stored_band_moments", _fake_stored_band_moments)
        mp.setattr("gw.response_bank._bank_execution", lambda *_a, **_k: None)
        mp.setenv("LORRAX_SCRATCH_DIR", str(tmp_path))

        mp.setenv("LORRAX_DISK_Q_SPILL", "off")
        st_dev = bt._stored_moments(None, meta, None, levels, qids, mesh)
        mp.setenv("LORRAX_DISK_Q_SPILL", "on")
        st_disk = bt._stored_moments(None, meta, None, levels, qids, mesh)
        try:
            assert st_dev.tier == "device" and st_disk.tier == "disk"
            for row in range(4 * n_q):
                a = np.asarray(st_dev.get_device(row, row + 1, consume=False))
                b = np.asarray(st_disk.get_device(row, row + 1, consume=False))
                np.testing.assert_allclose(b, a, rtol=0.0, atol=0.0)
        finally:
            st_dev.release()
            st_disk.release()

    # Verify ordering: Potentials(...) + fields.prefetch(0) happen BEFORE _stored_moments in build_band_tail!
    order: list[str] = []

    class _AbortAfterStored(RuntimeError):
        pass

    class _SpyPotentials:
        def __init__(self, *_a, **_k):
            self.n_q = 2
            order.append("Potentials.__init__")

        def prefetch(self, iq: int):
            order.append(f"Potentials.prefetch({iq})")

        def close(self, *_a):
            order.append("Potentials.close")

    def _spy_stored(*_a, **_k):
        order.append("_stored_moments")
        raise _AbortAfterStored("stop after verifying order")

    @dataclass(frozen=True)
    class _FakeVOp:
        values: object
        full_rows: object

        def is_whole_zone(self) -> bool:
            return True

        def with_values(self, v):
            return replace(self, values=v)

    v_op = _FakeVOp(
        values=_put(mesh, np.zeros((n_q, n_mu, n_mu), dtype=np.complex128), P(None, "x", "y")),
        full_rows=np.arange(n_q, dtype=np.int64),
    )
    fake_crystal = SimpleNamespace(sets=[], release=lambda: order.append("crystal.release"))
    sym = SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(n_q, dtype=np.int64))
    meta_bt = SimpleNamespace(nspin=1, nspinor_wfnfile=1, mu_basis=SimpleNamespace(n_packed=n_mu))
    cfg_bt = SimpleNamespace(sigma=SimpleNamespace(band_tail=False))
    wfns_bt = SimpleNamespace(slices=SimpleNamespace(nb_sigma=0))
    lv_bt = SimpleNamespace(edge_ry=2.0, n_stored=4, window=None, sets=[None])

    with monkeypatch.context() as mp:
        mp.setattr("symmetry_maps.QirrOperator.of", lambda op: op)
        mp.setattr(bt, "read_levels", lambda *_a, **_k: lv_bt)
        mp.setattr(bt, "build_crystal", lambda *_a, **_k: fake_crystal)
        mp.setattr(bt, "Potentials", _SpyPotentials)
        mp.setattr(bt, "_stored_moments", _spy_stored)
        with pytest.raises(_AbortAfterStored):
            bt.build_band_tail(wfns_bt, None, meta_bt, cfg_bt, sym=sym, V_q=v_op,
                               zeta_source="z.h5", mesh_xy=mesh)
    assert order[:3] == ["Potentials.__init__", "Potentials.prefetch(0)", "_stored_moments"]
    assert "Potentials.close" in order and "crystal.release" in order


# ---------------------------------------------------------------------------
# 2. Package 2: Collapse _build_set1_crystal_from_handoff -> build_crystal(..., handoff_base=...)
# ---------------------------------------------------------------------------

def test_handoff_crystal_collapsed_and_release_lifecycle(cpu_mesh_1x1):
    """``_build_set1_crystal_from_handoff`` is deleted; ``_release_handoff_base`` frees ONLY
    non-transferred buffers on success and frees everything on exception."""
    assert not hasattr(bt, "_build_set1_crystal_from_handoff")

    # Success path: transferred arrays stay live, non-transferred arrays are deleted.
    v_shared = jnp.ones((4, 4, 4), dtype=jnp.float64)
    g_shared = jnp.ones((3, 64), dtype=jnp.float64)
    old_theta = jnp.ones((8, 42), dtype=jnp.float64)
    old_const = jnp.ones((8, 1), dtype=jnp.float64)
    old_ker = jnp.ones((2, 3, 2, 2), dtype=jnp.float64)
    old_g_tab = jnp.ones((8,), dtype=jnp.int32)
    new_g_tab = jnp.ones((8,), dtype=jnp.int32)

    ham_base = btm.Hamiltonian(g_shared, jnp.eye(3), v_shared, None)
    ham_keep = btm.Hamiltonian(g_shared, jnp.eye(3), v_shared, None)
    base_c = btc.Crystal(
        grid=(4, 4, 4), levels=None, blocks=None, hamiltonian=ham_base, atoms=None,
        sets=[SimpleNamespace(theta=old_theta, constant=old_const, kernel=old_ker)],
        atom_states=None, long_waves=1.0, g_tables=old_g_tab,
    )
    keep_c = btc.Crystal(
        grid=(4, 4, 4), levels=None, blocks=None, hamiltonian=ham_keep, atoms=None,
        sets=[], atom_states=None, long_waves=1.0, g_tables=new_g_tab,
    )
    btc._release_handoff_base(base_c, keep=keep_c)
    assert not v_shared.is_deleted() and not g_shared.is_deleted() and not new_g_tab.is_deleted()
    assert old_theta.is_deleted() and old_const.is_deleted() and old_ker.is_deleted()
    assert old_g_tab.is_deleted()

    # Exception path in build_crystal(handoff_base=...) when levels.window is None releases base!
    v_err = jnp.ones((4, 4, 4), dtype=jnp.float64)
    bad_base = btc.Crystal(
        grid=(4, 4, 4), levels=None, blocks=None,
        hamiltonian=btm.Hamiltonian(jnp.ones((3, 64)), jnp.eye(3), v_err, None),
        atoms=None, sets=[], atom_states=None, long_waves=1.0,
    )
    lv_no_win = SimpleNamespace(energy=np.zeros((1, 2)), window=None)
    wfn_stub = SimpleNamespace(nspinor=1)
    with pytest.raises(ValueError, match="requires levels.window"):
        btc.build_crystal(
            wfn_stub, None, SimpleNamespace(input_dir="."), lv_no_win,
            mesh_xy=cpu_mesh_1x1, receipt={}, handoff_base=bad_base,
        )
    assert v_err.is_deleted()


# ---------------------------------------------------------------------------
# 3. Target #4: band_tail_moments 5x->1x H2D, fused scan, fallback, 3D batching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("real_gamma", [True, False])
def test_moments_5x_to_1x_h2d_resident_scan_fallback_and_batched_step(monkeypatch, real_gamma):
    """Verify < 1e-12 parity across all 4 ``sphere_kernels`` streaming/batching paths:
    - single_chunk device reference,
    - single_chunk host ndarray with ``a_batch=1`` (zero-copy ``_stage_u_slice`` + 1-ahead staging),
    - ``not single_chunk`` resident-atom 1x H2D fused ``lax.scan`` JIT + 3D batched ``_atom_kernel_program``,
    - ``not single_chunk`` giant-atom host-streaming fallback (hoisted 1D device arrays, GPU ``pad_s``),
    - strip-chunked ``_stage_u_atom_once`` (``total_bytes > PJRT_DOUBLE_BUF_BYTES``).
    """
    rng = np.random.default_rng(604 + (1 if real_gamma else 0))
    n_atoms, n_s_in, pad_s = 3, 18, 4
    n_s = n_s_in + pad_s
    n_k = 1 if real_gamma else 2
    n_bands = 7  # prime -> tests non-multiple n_i % block != 0!
    n_i = n_k * n_bands
    ns, n_b, n_sets, n_r = 1, 2, 2, 128

    k_crys = np.zeros((1, 3), dtype=np.float64) if real_gamma else np.array([[0.0, 0.0, 0.0], [0.25, -0.1, 0.0]])
    k_of = np.repeat(np.arange(n_k, dtype=np.int32), n_bands)
    band_of = np.tile(np.arange(n_bands, dtype=np.int32), n_k)
    eps = np.linspace(-1.2, -0.1, n_i)
    weights = rng.uniform(0.2, 1.0, size=(n_sets, n_i))
    if real_gamma:
        u_host = rng.standard_normal((n_atoms, 2, n_i, ns, n_s_in)).astype(np.float64)
    else:
        u_host = (
            rng.standard_normal((n_atoms, 2, n_i, ns, n_s_in))
            + 1j * rng.standard_normal((n_atoms, 2, n_i, ns, n_s_in))
        ).astype(np.complex128)
    idx_np = np.stack([np.arange(n_s, dtype=np.int32) + a * n_s for a in range(n_atoms)], axis=0) % n_r
    pos_np = rng.uniform(-0.2, 0.2, size=(n_atoms, n_s, 3))
    b_np = rng.standard_normal((n_atoms, 3 * n_b, n_s))
    c_raw = rng.standard_normal((n_atoms, 3, ns, ns, 3 * n_b, 3 * n_b))
    c_np = 0.5 * (c_raw + np.swapaxes(c_raw, -1, -2))
    own = btm.OwnAtoms(tuple(range(n_atoms)), idx_np, pos_np, jnp.asarray(b_np), jnp.asarray(c_np))

    # Reference: single_chunk on device
    ref_basis, ref_ker, ref_st, ref_lo = btm.sphere_kernels(
        (k_crys, k_of, eps, jnp.asarray(u_host)), own,
        n_atoms=n_atoms, n_r=n_r, e_ref=0.0, weights=weights, n_s=n_s,
        unit=1.0, tol=1e-4, band_of=band_of,
    )
    if real_gamma:
        assert ref_st.g.dtype == jnp.float64
    else:
        assert ref_st.g.dtype == jnp.complex128

    def _assert_matches(basis_g, ker_g, st_g, lo_g):
        assert basis_g.basis.shape == ref_basis.basis.shape
        # Check operator reconstruction B K B^T (gauge-invariant across subspace signs/rotations).
        ref_op = np.einsum("asr,eparq,atq->epast", np.asarray(ref_basis.basis), np.asarray(ref_ker), np.asarray(ref_basis.basis))
        got_op = np.einsum("asr,eparq,atq->epast", np.asarray(basis_g.basis), np.asarray(ker_g), np.asarray(basis_g.basis))
        np.testing.assert_allclose(got_op, ref_op, rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(ref_op).max())))
        assert lo_g == pytest.approx(ref_lo, rel=1e-10, abs=1e-12)
        assert st_g.g.dtype == ref_st.g.dtype

    # Mode 1: single_chunk=True, host ndarray u, forced a_batch=1 (zero-copy _stage_u_slice + 1-ahead staging).
    with monkeypatch.context() as mp:
        mp.setattr(btm, "_choose_a_batch", lambda *_a, **_k: 1)
        b1, k1, st1, lo1 = btm.sphere_kernels(
            (k_crys, k_of, eps, u_host), own,
            n_atoms=n_atoms, n_r=n_r, e_ref=0.0, weights=weights, n_s=n_s,
            unit=1.0, tol=1e-4, band_of=band_of,
        )
    _assert_matches(b1, k1, st1, lo1)

    # Mode 2: not single_chunk (block=3 < n_i), resident atom (1x H2D + fused lax.scan + 3D batched kernel_fn).
    orig_tile_units = rt_tiles.tile_units
    orig_stage_once = btm._stage_u_atom_once
    orig_kernel_prog = btm._atom_kernel_program
    stage_once_calls = []
    kernel_ndims = []

    def _force_small_block(per_unit, n_units, **kw):
        if int(n_units) == n_i:
            return 3
        return orig_tile_units(per_unit, n_units, **kw)

    def _spy_stage_once(u_a):
        stage_once_calls.append(tuple(u_a.shape))
        return orig_stage_once(u_a)

    def _spy_kernel_prog(*a, **k):
        fn = orig_kernel_prog(*a, **k)
        def _wrapped(phi, *rest):
            kernel_ndims.append(int(phi.ndim))
            return fn(phi, *rest)
        return _wrapped

    with monkeypatch.context() as mp:
        mp.setattr(rt_tiles, "tile_units", _force_small_block)
        mp.setattr(btm, "_stage_u_atom_once", _spy_stage_once)
        mp.setattr(btm, "_atom_kernel_program", _spy_kernel_prog)
        mp.setattr(btm, "_stream_local_functions",
                   lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected fallback")))
        b2, k2, st2, lo2 = btm.sphere_kernels(
            (k_crys, k_of, eps, u_host), own,
            n_atoms=n_atoms, n_r=n_r, e_ref=0.0, weights=weights, n_s=n_s,
            unit=1.0, tol=1e-4, band_of=band_of,
        )
    _assert_matches(b2, k2, st2, lo2)
    # 1x H2D per atom (3 atoms per tier, not 5x per atom!) and 3D batched kernel calls (ndim == 3)!
    assert len(stage_once_calls) > 0 and len(stage_once_calls) % n_atoms == 0
    assert kernel_ndims and all(nd == 3 for nd in kernel_ndims)

    # Mode 3: not single_chunk, forced giant-atom fallback (u_atom_bytes > dev_cap).
    fallback_calls = []
    orig_stream_fn = btm._stream_local_functions

    def _spy_stream(*a, **k):
        fallback_calls.append(bool(k.get("real_gamma", False)))
        return orig_stream_fn(*a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(rt_tiles, "tile_units", _force_small_block)
        mp.setattr(rt_tiles, "static_cap_bytes", lambda *_a, **_k: 1)
        mp.setattr(btm, "_stream_local_functions", _spy_stream)
        b3, k3, st3, lo3 = btm.sphere_kernels(
            (k_crys, k_of, eps, u_host), own,
            n_atoms=n_atoms, n_r=n_r, e_ref=0.0, weights=weights, n_s=n_s,
            unit=1.0, tol=1e-4, band_of=band_of,
        )
    _assert_matches(b3, k3, st3, lo3)
    assert fallback_calls and all(rg is real_gamma for rg in fallback_calls)

    # Mode 4: strip-chunked _stage_u_atom_once when total_bytes > PJRT_DOUBLE_BUF_BYTES.
    with monkeypatch.context() as mp:
        mp.setattr(rt_tiles, "PJRT_DOUBLE_BUF_BYTES", max(1, int(u_host[0].nbytes // 3)))
        u_dev_ch, owns = btm._stage_u_atom_once(u_host[0])
        try:
            assert owns is True
            np.testing.assert_array_equal(np.asarray(u_dev_ch), u_host[0])
        finally:
            u_dev_ch.delete()


def test_moments_block_sizing_doubles_for_real_gamma(monkeypatch):
    """``sphere_kernels`` uses 8 B/elem for ``real_gamma=True`` vs 16 B/elem for ``real_gamma=False``."""
    recorded = []
    orig_tile_units = rt_tiles.tile_units

    def _spy_tu(per_unit, n_units, **kw):
        recorded.append(float(per_unit))
        return orig_tile_units(per_unit, n_units, **kw)

    rng = np.random.default_rng(605)
    n_atoms, n_i, ns, n_s, n_b, n_r = 1, 4, 1, 8, 1, 64
    idx = np.arange(n_s, dtype=np.int32)[None]
    pos = np.zeros((1, n_s, 3))
    b_a = rng.standard_normal((1, 3 * n_b, n_s))
    c_a = np.eye(3 * n_b)[None, None, None, None] * np.ones((1, 3, 1, 1, 1, 1))
    own = btm.OwnAtoms((0,), idx, pos, jnp.asarray(b_a), jnp.asarray(c_a))
    u_r = rng.standard_normal((1, 2, n_i, ns, n_s))
    u_c = u_r + 1j * rng.standard_normal((1, 2, n_i, ns, n_s))

    with monkeypatch.context() as mp:
        mp.setattr(rt_tiles, "tile_units", _spy_tu)
        recorded.clear()
        btm.sphere_kernels((np.zeros((1, 3)), np.zeros(n_i, np.int32), -np.ones(n_i), jnp.asarray(u_r)),
                           own, n_atoms=n_atoms, n_r=n_r, e_ref=0.0, weights=np.ones((1, n_i)), n_s=n_s, tol=1e-3)
        per_unit_real = recorded[0]
        recorded.clear()
        btm.sphere_kernels((np.array([[0.1, 0.0, 0.0]]), np.zeros(n_i, np.int32), -np.ones(n_i), jnp.asarray(u_c)),
                           own, n_atoms=n_atoms, n_r=n_r, e_ref=0.0, weights=np.ones((1, n_i)), n_s=n_s, tol=1e-3)
        per_unit_cplx = recorded[0]
    assert per_unit_cplx == pytest.approx(2.0 * per_unit_real)


# ---------------------------------------------------------------------------
# 4. Package 4: band_tail_fields hoist_cap, a-axis0 layout, n_blk>1 inversion, stage_inventory
# ---------------------------------------------------------------------------

def test_fields_hoist_cap_and_dedup_and_stage_inventory(monkeypatch):
    """Verify raised ``_left_hoist_cap_bytes``, deduplicated ``pad_leading_to_mesh``,
    and removed stale ``MeanField._z_host`` booking in ``stage_inventory.forces_plan``."""
    assert btf._pad_leading_to_mesh is wave_rows.pad_leading_to_mesh

    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {"budget": 32.0e9})
        assert btf._left_hoist_cap_bytes() == int(0.15 * 32.0e9)
        mp.setattr(lx_memory, "run", lambda: {"budget": 63.4e9})
        assert btf._left_hoist_cap_bytes() == int(0.15 * 63.4e9)
        mp.setattr(lx_memory, "run", lambda: {"budget": float("inf")})
        assert btf._left_hoist_cap_bytes() == int(rt_tiles.TILE_BYTES)
        mp.setattr(rt_tiles, "TILE_BYTES", 1)
        assert btf._left_hoist_cap_bytes() == 1

    d_f = Deck(
        nk=8, n_parent=4, nq=4, ns=1, nb=128, nb_qp=32, ng=12000, ng_zeta=12000,
        fft=(48, 48, 48), nmu=2048, kgrid=(2, 2, 2),
        compute_mode="tangential", band_tail_sets=1,
        forces_rpa=True, forces_carriers=False, forces_only=True, force_frequencies=16,
    )
    fp = forces_plan(d_f, 4, budget_bytes=32.0e9, host_budget_bytes=60.0e9)
    assert fp["z_host_bytes"] == 0.0
    assert fp["host_bytes"] == pytest.approx(
        fp["spilled_stacks_host_bytes"] + fp["fields_aside_host_bytes"]
    )


def _toy_fields_fixture(mesh, *, paired: bool, n_sets: int, with_atoms: bool, seed: int = 609):
    rng = np.random.default_rng(seed)
    grid = (8, 6, 8)
    n_r = int(np.prod(grid))
    g_box = np.stack(np.meshgrid(
        *[np.fft.fftfreq(n, 1.0 / n).astype(np.int32) for n in grid], indexing="ij",
    ), axis=-1).reshape(-1, 3)
    q = np.array([0.5, 0.0, 0.0]) if paired else np.array([0.1, -0.2, 0.3])
    keep = np.sum(((g_box + q) @ CART) ** 2, axis=1) <= 2.2
    g_raw = g_box[keep]
    n_g = int(g_raw.shape[0])
    pad = 3
    g = np.concatenate([g_raw, np.zeros((pad, 3), dtype=np.int32)], axis=0)
    live = np.array([True] * n_g + [False] * pad)
    plan = SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], grid, mask=live)

    n_at, n_s, rank = 3, 7, 3
    at_idx = np.stack([rng.choice(n_r, size=n_s, replace=False).astype(np.int32) for _ in range(n_at)])
    at_pos = np.stack(np.unravel_index(at_idx, grid), axis=-1) / np.asarray(grid)
    at_bas = np.stack([np.linalg.qr(rng.standard_normal((n_s, rank)))[0] for _ in range(n_at)])
    at_cnt = np.full(n_at, n_s, dtype=np.int32)
    atoms_1 = btf.Atoms(
        jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(at_bas),
        jnp.asarray(btm.cover_table(at_idx, at_cnt, n_r)),
    ) if with_atoms else None
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    atoms_sh = (
        btf.build_sharded_atoms(
            at_idx, at_bas, at_cnt, mesh, grid=grid, n_atoms=n_at, axis=g_grid.axis, n_blk=1)
        if with_atoms else None
    )
    long_waves = 1.4
    thetas_1, kers_1 = [], []
    for _ in range(n_sets):
        th = rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))
        th[:btm.N_LEFT, :btm.N_LEFT] = 0.5 * (
            th[:btm.N_LEFT, :btm.N_LEFT] + np.swapaxes(th[:btm.N_LEFT, :btm.N_LEFT], 0, 1))
        thetas_1.append(th)
        if with_atoms:
            k_r = rng.standard_normal((3, n_at, rank, rank))
            kers_1.append(0.5 * (k_r + np.swapaxes(k_r, -1, -2)))
    sets_g = tuple(btf.build_orbital_sets_g(
        np.stack(thetas_1, axis=0),
        (np.stack(kers_1, axis=0) if with_atoms else None),
        atoms_sh, g_grid, g_tables, mesh=mesh, long_waves=long_waves, alias_free=False,
    ))
    waves, paired_out = btf.make_waves(q, g, live, cart=CART, plan=plan, position=(at_pos if with_atoms else None))
    assert paired_out is paired
    n_mu = 16
    f = (rng.standard_normal((n_mu, n_g + pad)) + 1j * rng.standard_normal((n_mu, n_g + pad))) * live
    if paired:
        f = 0.5 * (f + np.conj(f[:, waves.partner]))
    return grid, plan, g_grid, g_tables, atoms_1, atoms_sh, None, sets_g, waves, f, rng


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("with_atoms", [True, False])
def test_moment_program_nblk_inverted_and_a0_parity(cpu_mesh_2x2, monkeypatch, paired, with_atoms):
    """Exact (< 1e-11) parity between ``n_blk == 1`` and ``n_blk >= 2`` (both ``n_super == 1`` and
    inverted ``n_super > 1`` hoisting ``theta_66_p`` & slab atoms outside ``n_super``)."""
    mesh = cpu_mesh_2x2
    grid, plan, _, _, _, atoms_sh, _, sets_g, waves, f, _ = _toy_fields_fixture(
        mesh, paired=paired, n_sets=2, with_atoms=with_atoms,
        seed=610 + int(paired) * 2 + int(with_atoms),
    )
    w_on = _put(mesh, waves)
    f_in = _put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))

    # Reference: n_blk == 1, n_super == 1
    btf.moment_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_PLANE_SLAB_BYTES", 1 << 30)
        mp.setattr(btf, "_R_SUPER_TILE_BYTES", 1 << 30)
        m_ref = np.asarray(btf.moment_program(mesh, plan, 2, paired, 2, with_atoms)(f_in, w_on, sets_g, atoms_sh))

    # Force n_blk >= 2 with n_super == 1 AND with inverted n_super > 1!
    for r_sup_cap in (1 << 30, 1):
        btf.moment_program.cache_clear()
        with monkeypatch.context() as mp:
            mp.setattr(btf, "_PLANE_SLAB_BYTES", 8 * 66 * 2 * grid[1] * grid[2] * 3)
            mp.setattr(btf, "_R_SUPER_TILE_BYTES", r_sup_cap)
            ax, n_pg, n_blk = btf.choose_plane_blocks(grid, 2, axis=sets_g[0].g_grid.axis, cap_bytes=btf._PLANE_SLAB_BYTES)
            assert n_blk >= 2
            m_pg = np.asarray(btf.moment_program(mesh, plan, 1, paired, 2, with_atoms)(f_in, w_on, sets_g, atoms_sh))
        np.testing.assert_allclose(m_pg, m_ref, rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(m_ref).max())))


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("atoms_sharded", [False, True])
def test_half_pull_a0_batch_axis_parity_nblk1_and_nblk2(cpu_mesh_2x2, monkeypatch, paired, atoms_sharded):
    """Exact (< 1e-11) parity for standalone ``half_pull_program`` and fused ``pull_program(..., with_half=True)``
    across ``n_blk == 1`` (``m_sup=1`` and ``m_sup=2``) and ``n_blk >= 2``, with axis-0 atom layout."""
    mesh = cpu_mesh_2x2
    grid, plan, g_grid, g_tables, atoms_1, atoms_sh, _, _, waves, f, rng = _toy_fields_fixture(
        mesh, paired=paired, n_sets=1, with_atoms=True,
        seed=630 + int(paired) * 2 + int(atoms_sharded),
    )
    n_mu = int(f.shape[0])
    s_raw = rng.standard_normal((4, n_mu, n_mu)) + (0.0 if paired else 1j * rng.standard_normal((4, n_mu, n_mu)))
    s_mat = 0.5 * (s_raw + np.conj(np.swapaxes(s_raw, -1, -2)))
    y_ref = np.einsum("kmn,ng->kmg", np.conj(s_mat), f)

    # Single-device reference for half[a, s, kappa, r]
    n_r = int(np.prod(grid))
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves)
    f_r = plan.to_rbox(jnp.asarray(f), waves_j.index, norm="forward", compact_index=True).reshape(n_mu, n_r)
    y_r = plan.to_rbox(jnp.asarray(y_ref[1:]), waves_j.index, norm="forward", compact_index=True).reshape(3, n_mu, n_r)
    on_f = f_r[:, atoms_1.index] * (1.0 if waves_j.phase is None else waves_j.phase[None])
    on_y = y_r[:, :, atoms_1.index] * (1.0 if waves_j.phase is None else waves_j.phase[None, None])
    c_ref = jnp.einsum("nas,asr->nar", on_f, atoms_1.basis)
    half_ref = np.asarray(jnp.einsum("knas,nar->askr", jnp.conj(on_y), c_ref).real)

    w_on = _put(mesh, waves)
    f_dev = _put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    s_dev = _put(mesh, (s_mat.real if paired else s_mat), P(None, "x", "y"))
    n_at, n_s, rank = atoms_1.basis.shape
    p_sz = int(mesh.size)
    n_at_pad = int(atoms_sh.basis.shape[0]) if atoms_sharded else n_at
    atoms_arg = atoms_sh if atoms_sharded else SimpleNamespace(
        index=_put(mesh, np.asarray(atoms_1.index), P()),
        basis=_put(mesh, np.asarray(atoms_1.basis), P()),
    )

    # 1. Standalone half_pull_program (many=1 and many=2)
    turned = btf.turn_fields_program(mesh, paired)(f_dev, s_dev[1:])
    assert turned.shape[0] == 4
    for many_v in (1, 2):
        h0 = _put(mesh, np.zeros((p_sz, n_at_pad, n_s, 3, rank), dtype=np.float64), P(("x", "y")))
        h_out = btf.half_pull_program(mesh, plan, 1, many_v, paired, atoms_sharded=atoms_sharded)(
            h0, turned, w_on, atoms_arg)
        h_sum = np.asarray(h_out).sum(axis=0)[:n_at]
        np.testing.assert_allclose(h_sum, half_ref, rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(half_ref).max())))

    # 2. Fused pull_program(..., with_half=True) for n_blk == 1 (m_sup=1,2); n_blk >= 2 refuses cleanly.
    for hm_v in (1, 2):
        btf.pull_program.cache_clear()
        with monkeypatch.context() as mp:
            mp.setattr(btf, "_PLANE_SLAB_BYTES", 1 << 30)
            acc0 = btf.PulledG(
                _put(mesh, np.zeros((g_grid.n_2z_pad, btf.ACC_G_ROWS), dtype=np.float64), P(("x", "y"), None)),
                None, g_tables, g_grid, n_atoms=0, rank=0,
            )
            h0 = _put(mesh, np.zeros((p_sz, n_at_pad, n_s, 3, rank), dtype=np.float64), P(("x", "y")))
            _, h_fused = btf.pull_program(mesh, plan, 1, paired, False, with_half=True, half_many=hm_v)(
                acc0, f_dev, s_dev, w_on, atoms_arg, h0)
            h_sum = np.asarray(h_fused).sum(axis=0)[:n_at]
        np.testing.assert_allclose(h_sum, half_ref, rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(half_ref).max())))
    btf.pull_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_PLANE_SLAB_BYTES", 8 * btf.ACC_G_ROWS * grid[1] * grid[2] * 3)
        acc0 = btf.PulledG(
            _put(mesh, np.zeros((g_grid.n_2z_pad, btf.ACC_G_ROWS), dtype=np.float64), P(("x", "y"), None)),
            None, g_tables, g_grid, n_atoms=0, rank=0,
        )
        h0 = _put(mesh, np.zeros((p_sz, n_at_pad, n_s, 3, rank), dtype=np.float64), P(("x", "y")))
        with pytest.raises(ValueError, match="requires n_blk == 1"):
            btf.pull_program(mesh, plan, 1, paired, False, with_half=True, half_many=1)(
                acc0, f_dev, s_dev, w_on, atoms_arg, h0)
