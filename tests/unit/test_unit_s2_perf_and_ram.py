"""Stage-2 Workstream 2 unit tests: direct POSIX ``zeta.h5`` writer, Hermitian ``Stack`` packing,
complete ``aside`` host-RAM accounting + disk fallback, and LPT atom-sphere load balancing.

Covers:
1. Item 1 — ``ZetaG.write_file_direct`` (direct POSIX ``SlabRowStream`` path + collective
   ``SlabIO(mode='a')`` fallback when ``open_row_stream`` returns ``None`` or ``not can_hold_zeta``,
   bit-for-bit dataset parity) and ``isdf_fitting._finalize_zeta_files`` wiring.
2. Item 4b — ``common.hermitian_pack`` (even/odd local tile ``B``, ``P=1`` & ``P=4``, ``float64`` &
   ``complex128``, exact linearity, non-square/small-tile ``None`` fallback), Hermitian-packed
   ``Stack`` on ``HostQStore`` & ``DiskQStore`` (``put``, ``get``, ``add``, ``mixed``, ``settle``
   with ``waits=True`` and zero unpack/repack, ``_detach_stack_store`` handoff unpacking,
   ``hermitian=False`` non-Hermitian pass-through including ``Kernel.line``, verified ~0.5x host
   storage), and ``stage_inventory.forces_plan`` 0.5x Hermitian pricing.
3. Item 4c — ``Preparation._unparked_aside_reserve_bytes`` (zero double-subtraction across
   unparked / ``fields_aside`` / ``Closure.aside`` / ``roomy`` states) + ``fields_aside`` and
   ``Closure.aside`` disk-spill fallback under tight host headroom with bit-exact restore and
   ``prep._atoms_set{0,1}`` synchronization.
4. Item 2 — ``_Share.of(..., weights=..., order=...)`` deterministic LPT balancing on hackmanite-like
   heterogeneous weights, ``Crystal.atom_order`` propagation, ``_Share.gather`` / ``gather_device``
   canonical unpermutation, and ``< 1e-12`` numerical parity on ``Closure.__call__`` and
   ``band_tail_moments.atom_state_values`` on ``P=4``.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common.fft_helpers import SphereBoxPlan  # noqa: E402
from common.hermitian_pack import (  # noqa: E402
    hermitian_pack_shape,
    pack_hermitian_face_program,
    unpack_hermitian_face_program,
)
from common.q_store import DeviceQStore, is_q_store  # noqa: E402
from gw import (  # noqa: E402
    band_tail_fields as btf,
    band_tail_moments as btm,
)
from gw.band_tail_crystal import Crystal, _Share  # noqa: E402
from gw.forces import closure as closure_mod, preparation as prep_mod  # noqa: E402
from gw.forces.kernel import Kernel  # noqa: E402
from gw.forces.planewaves import FACE, ROWS, Orbitals  # noqa: E402
from gw.forces.preparation import Joined, Preparation, Stack  # noqa: E402
from gw.stage_inventory import Deck, forces_plan  # noqa: E402
from tests import _closure_tools as tools  # noqa: E402
from tests._closure_tools import CART, assert_same, by_atom, closure_problem, put  # noqa: E402
from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield


def _herm(rng, *shape, real: bool = False):
    a = rng.standard_normal(shape)
    if not real:
        a = a + 1j * rng.standard_normal(shape)
    return 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))


def _face(arr, mesh):
    return jax.device_put(jnp.asarray(arr), NamedSharding(mesh, FACE))


def _rows(arr, mesh):
    return jax.device_put(jnp.asarray(arr), NamedSharding(mesh, ROWS))


def _make_prep(mesh, *, n_q: int, n_mu: int, real_mask, roomy: bool):
    prep = object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu = mesh, int(n_q), int(n_mu)
    prep.real = np.asarray(real_mask, dtype=bool)
    prep.q_weight = np.full(n_q, 1.0 / max(1, n_q), dtype=np.float64)
    prep.receipt, prep.stacks = {}, set()
    prep.device_budget = float(1 << 30)
    prep._fields_aside_host_bytes = 0.0
    prep._closure_aside_host_bytes = 0.0
    prep._closure_ref = None
    prep.fields = None
    prep.crystal = None
    prep.local_functions = None
    prep.roomy = lambda size=0.0: bool(roomy)
    return prep


# ===========================================================================
# 1. Item 1 — Direct POSIX zeta.h5 restart writer & _finalize_zeta_files
# ===========================================================================

def _build_zeta_g(mesh, tmp_path, *, name: str, placement: str = "host", seed: int = 701):
    from file_io.slab_io import SlabIO
    from isdf import zeta_mubatch as zm
    from runtime.padding import padded_axis

    rng = np.random.default_rng(seed)
    p_sz = int(mesh.size)
    q, mu, ng, g_tile = 2, 8, 10, 6
    raw_z = rng.standard_normal((q, mu, ng)) + 1j * rng.standard_normal((q, mu, ng))
    raw_z[1, :, 8:] = 0.0
    ngk_per_q = np.array([10, 8], dtype=np.int32)
    b_raw = rng.standard_normal((q, mu, mu)) + 1j * rng.standard_normal((q, mu, mu))
    b_mat = 0.25 * (b_raw + np.conj(np.swapaxes(b_raw, -1, -2))) + 1.5 * np.eye(mu)[None]

    g_axis = padded_axis(ng, g_tile, name="zeta G")
    q_axis = padded_axis(q, p_sz, name="zeta q")
    st_kw = dict(
        mesh=mesh, q_axis=q_axis, mu_pad=mu, g_axis=g_axis,
        b=mu, n_batch=1, placement=placement,
    )
    if placement == "disk":
        st_kw["scratch_path"] = str(tmp_path / f"{name}_zstore.bin")
    st = zm.ZStore(**st_kw)
    raw_padded = np.pad(raw_z, ((0, 0), (0, 0), (0, g_axis.carrier - ng)))
    st.write_batch(0, jax.device_put(raw_padded, NamedSharding(mesh, P(None, ("x", "y"), None))))

    path = str(tmp_path / f"{name}.h5")
    with h5py.File(path, "w") as f:
        f.attrs["test_seed"] = int(seed)
    factor_dev = jax.device_put(b_mat, NamedSharding(mesh, P(None, "x", "y")))
    zeta = zm.ZetaG(
        st, mesh=mesh, L_q=factor_dev, lu_piv=None, solver_kind="rank_truncate",
        batched_route="auto", n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
        ngk_per_q=ngk_per_q, gvec_components=np.zeros((q, 3, ng), dtype=np.int32),
        path=path,
    )
    expected = b_mat @ (np.conj(np.swapaxes(b_mat, -1, -2)) @ raw_z)
    expected[1, :, 8:] = 0.0
    assert SlabIO is not None
    return zeta, expected, path


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
def test_zeta_write_file_direct_posix_and_collective_fallbacks_bit_exact(request, tmp_path, monkeypatch, mesh_name):
    """``ZetaG.write_file_direct`` uses direct POSIX ``SlabRowStream`` when allowed, falls back cleanly
    to collective ``SlabIO(mode='a')`` when ``open_row_stream`` returns ``None`` or ``not can_hold_zeta``,
    and all three paths produce bit-for-bit identical ``zeta_q_G``."""
    from file_io.slab_io import SlabIO

    mesh = request.getfixturevalue(mesh_name)

    # A) Direct POSIX stream path (can_hold_zeta=True, open_row_stream returns a live SlabRowStream).
    z_direct, expected, p_direct = _build_zeta_g(mesh, tmp_path, name=f"direct_{mesh_name}", placement="host")
    row_stream_calls: list[str] = []
    orig_open_stream = SlabIO.open_row_stream

    def _spy_open_stream(path, name, *, mesh, shape=None, dtype=np.complex128):
        row_stream_calls.append(f"{name}:{shape}")
        return orig_open_stream(path, name, mesh=mesh, shape=shape, dtype=dtype)

    monkeypatch.setattr(SlabIO, "open_row_stream", classmethod(lambda cls, *a, **kw: _spy_open_stream(*a, **kw)))
    try:
        z_direct.write_file_direct()
        assert len(row_stream_calls) == 1
        assert z_direct.holds_zeta is True
        assert z_direct.L_q is None
        assert z_direct.in_file is True
        with h5py.File(p_direct, "r") as f:
            got_direct = np.asarray(f["zeta_q_G"][()])
        np.testing.assert_allclose(got_direct, expected, rtol=1e-13, atol=1e-13)
    finally:
        z_direct.close()

    # B) Fallback 1: open_row_stream returns None -> collective SlabIO(mode='a') + write_file (bit-exact!).
    # On single-device cpu_mesh_1x1 without liblorrax_ffi_host.so, route SlabIO(mode='a') to serial backend.
    if mesh_name == "cpu_mesh_1x1" and not _host_ffi_available():
        from file_io import _slab_io_serial, slab_io as slab_io_mod
        monkeypatch.setattr(slab_io_mod, "mesh_is_emulated", lambda _m: True)
        monkeypatch.setattr(_slab_io_serial, "mesh_is_emulated", lambda _m: True)

    z_fb_none, _, p_fb_none = _build_zeta_g(mesh, tmp_path, name=f"fb_none_{mesh_name}", placement="host")
    monkeypatch.setattr(SlabIO, "open_row_stream", classmethod(lambda cls, *a, **kw: None))
    try:
        z_fb_none.write_file_direct()
        assert z_fb_none.holds_zeta is True
        assert z_fb_none.in_file is True
        with h5py.File(p_fb_none, "r") as f:
            got_fb_none = np.asarray(f["zeta_q_G"][()])
        np.testing.assert_array_equal(got_fb_none, got_direct)
    finally:
        z_fb_none.close()

    # C) Fallback 2: not can_hold_zeta (disk-placed ZStore) -> collective SlabIO(mode='a') + write_file.
    z_disk, _, p_disk = _build_zeta_g(mesh, tmp_path, name=f"fb_disk_{mesh_name}", placement="disk")
    assert z_disk.can_hold_zeta is False
    try:
        z_disk.write_file_direct()
        assert z_disk.in_file is True
        with h5py.File(p_disk, "r") as f:
            got_disk = np.asarray(f["zeta_q_G"][()])
        np.testing.assert_array_equal(got_disk, got_direct)
    finally:
        z_disk.close()


def test_finalize_zeta_files_routes_non_deferred_to_write_file_direct(cpu_mesh_2x2, tmp_path, monkeypatch):
    """``_finalize_zeta_files(defer_zeta_write=False)`` calls ``zeta_g.write_file_direct`` without
    opening a conflicting outer ``SlabIO(mode='a')`` handle."""
    from gw.isdf_fitting import _finalize_zeta_files

    mesh = cpu_mesh_2x2
    events: list[str] = []

    class _FakeZeta:
        pending_file = None

        def write_file_direct(self, *, print_fn=None):
            events.append("write_file_direct")

        def write_file(self, *_a, **_kw):
            events.append("write_file_collective_should_not_be_called")

    class _FakeSlab:
        def __init__(self, path, mode="r", mesh=None):
            events.append(f"SlabIO({mode})")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def create_dataset(self, name, shape, dtype):
            events.append(f"create_dataset({name},{shape})")

    monkeypatch.setattr("file_io.slab_io.SlabIO", _FakeSlab)
    ch = NS(vertex=0, write=True, output_file=str(tmp_path / "zeta.h5"))
    st = NS(receipt=lambda: "ok")
    meta = NS(n_rmu=8)

    # Eager (restart backfill): calls write_file_direct ONLY (no outer SlabIO open).
    zg = _FakeZeta()
    _finalize_zeta_files(
        channels=[ch], stores=[st], zetas={0: zg}, mesh_xy=mesh, meta=meta,
        Q=2, ngkmax=10, defer_zeta_write=False, print_fn=lambda *_: None,
    )
    assert events == ["write_file_direct"]
    assert zg.pending_file is None

    # Deferred: opens SlabIO(mode='a'), creates dataset, and sets pending_file.
    events.clear()
    zg2 = _FakeZeta()
    _finalize_zeta_files(
        channels=[ch], stores=[st], zetas={0: zg2}, mesh_xy=mesh, meta=meta,
        Q=2, ngkmax=10, defer_zeta_write=True, print_fn=lambda *_: None,
    )
    assert events == ["SlabIO(a)", "create_dataset(zeta_q_G,(2, 8, 10))"]
    assert zg2.pending_file == {"complete": False, "provenance": None}


# ===========================================================================
# 2. Item 4b — Mirror-half Hermitian packing in hermitian_pack.py, Stack, Kernel, stage_inventory
# ===========================================================================

@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("local_b", [2, 3, 4, 5])
@pytest.mark.parametrize("real", [True, False])
def test_hermitian_pack_roundtrip_and_linearity(request, mesh_name, local_b, real):
    """Exact roundtrip and exact R-linearity (zero conjugation on pack) for even/odd B, P=1/4, f64/c128."""
    mesh = request.getfixturevalue(mesh_name)
    px = int(mesh.shape["x"])
    n = px * local_b
    rng = np.random.default_rng(710 + 31 * px + 7 * local_b + int(real))

    p_shape = hermitian_pack_shape(n, mesh)
    assert p_shape is not None
    expected_loc = local_b * (local_b + 1) // 2
    assert (p_shape[0] // px) * (p_shape[1] // px) >= expected_loc

    a_np = _herm(rng, 2, n, n, real=real)
    b_np = _herm(rng, 2, n, n, real=real)
    alpha, beta = 1.37, -0.64

    pack = pack_hermitian_face_program(mesh)
    unpack = unpack_hermitian_face_program(mesh)
    a_d, b_d = _face(a_np, mesh), _face(b_np, mesh)

    pa, pb = pack(a_d), pack(b_d)
    assert pa.shape == (2, *p_shape)
    np.testing.assert_allclose(np.asarray(unpack(pa)), a_np, atol=1e-14, rtol=1e-14)

    # Exact linearity: unpack(alpha * pack(A) + beta * pack(B)) == alpha * A + beta * B.
    lin_packed = alpha * pa + beta * pb
    lin_ref = alpha * a_np + beta * b_np
    np.testing.assert_allclose(np.asarray(pack(_face(lin_ref, mesh))), np.asarray(lin_packed), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(unpack(lin_packed)), lin_ref, atol=1e-13, rtol=1e-13)


def test_hermitian_pack_shape_fallbacks():
    """Returns None on non-square meshes, non-divisible N, or local tile B < 2."""
    assert hermitian_pack_shape(8, None) is None
    assert hermitian_pack_shape(8, NS(shape={"x": 2, "y": 4})) is None
    assert hermitian_pack_shape(7, NS(shape={"x": 2, "y": 2})) is None
    assert hermitian_pack_shape(2, NS(shape={"x": 2, "y": 2})) is None  # B = 1 < 2
    assert hermitian_pack_shape(1, NS(shape={"x": 1, "y": 1})) is None  # B = 1 < 2
    # Large B converges to exact 0.5x compression.
    ph, pw = hermitian_pack_shape(256, NS(shape={"x": 2, "y": 2}))
    ratio = (ph * pw) / (256.0 * 256.0)
    assert 0.5 <= ratio < 0.51


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("real_mask", [[True, True], [False, False], [True, False]])
@pytest.mark.parametrize("disk_tier", [False, True])
def test_stack_hermitian_packing_host_and_disk_full_parity(
    request, monkeypatch, mesh_name, real_mask, disk_tier,
):
    """Hermitian ``Stack`` packs on ``HostQStore`` and ``DiskQStore`` (unpacked on ``DeviceQStore``),
    matches unpacked device ``Stack`` to ``< 1e-13`` across ``put/get/add/mixed/settle`` (with
    ``waits=True`` and zero unpack/repack during ``settle``), and compresses host storage to ~0.5x."""
    from lxkit import memory as lx_mem

    mesh = request.getfixturevalue(mesh_name)
    px = int(mesh.shape["x"])
    n_mu = max(16, 8 * px)  # B >= 8 -> ratio <= 0.5625
    n_q, n_rows = len(real_mask), 4
    rng = np.random.default_rng(720 + 13 * px + int(disk_tier) + sum(int(x) for x in real_mask))

    if disk_tier:
        monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "on")

    p_dev = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=real_mask, roomy=True)
    p_off = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=real_mask, roomy=False)

    s_dev = Stack(p_dev, n_rows)
    s_off = Stack(p_off, n_rows, readonly_ok=True, waits=True)
    assert s_dev.store.tier == "device" and s_dev._packed is False
    expected_tier = "disk" if disk_tier else "host"
    assert s_off.store.tier == expected_tier and s_off._packed is True

    # Verify exact packed storage ratio vs full N_mu^2.
    ph, pw = hermitian_pack_shape(n_mu, mesh)
    expected_ratio = (ph * pw) / float(n_mu * n_mu)
    assert expected_ratio < 0.60
    if not disk_tier:
        full_bytes = float(n_rows * n_q) * n_mu * n_mu * (8.0 if all(real_mask) else 16.0) / mesh.size
        assert s_off.host_bytes == pytest.approx(full_bytes * expected_ratio)
    else:
        assert s_off.host_bytes == 0.0

    # Generate Hermitian test matrices (real symmetric on real q, complex Hermitian on complex q).
    raw = np.stack([
        _herm(rng, n_rows, n_mu, n_mu, real=bool(r))
        for r in real_mask
    ], axis=1)
    if not all(real_mask):
        raw = raw.astype(np.complex128)

    for rows in (range(0, 1), range(1, 2)):
        for l_i in range(n_rows):
            mat = raw[l_i, rows.start:rows.stop]
            if all(real_mask[rows.start:rows.stop]):
                mat = mat.real
            s_dev.put(l_i, rows, _face(mat, mesh))
            s_off.put(l_i, rows, _face(mat, mesh))

    # 1. Exact get / all_q parity.
    for l_i in range(n_rows):
        np.testing.assert_allclose(np.asarray(s_off.all_q(l_i)), np.asarray(s_dev.all_q(l_i)), atol=1e-13, rtol=1e-13)

    # 2. Exact mixed() parity (both single-output host combine, multi-output GPU spread, and Joined(packed, dev)).
    for w_mix in (rng.standard_normal((1, n_rows)), rng.standard_normal((3, n_rows))):
        for rows in (range(0, 1), range(0, n_q)):
            got_o = s_off.mixed(w_mix, rows)
            got_d = s_dev.mixed(w_mix, rows)
            for ao, ad in zip(got_o, got_d):
                assert ao.dtype == ad.dtype
                np.testing.assert_allclose(np.asarray(ao), np.asarray(ad), atol=1e-13, rtol=1e-13)
    w_j = rng.standard_normal((1, 2 * n_rows))
    got_j = Joined(s_off, s_dev).mixed(w_j, range(0, n_q))
    ref_j = Joined(s_dev, s_dev).mixed(w_j, range(0, n_q))
    np.testing.assert_allclose(np.asarray(got_j[0]), np.asarray(ref_j[0]), atol=1e-13, rtol=1e-13)

    # 3. Exact add() + settle() parity (with waits=True and tight room chunking) + ZERO unpack during settle!
    acc_dev = Stack(p_dev, n_rows)
    acc_off = Stack(p_off, n_rows, waits=True)
    w1 = rng.standard_normal((2, n_rows))
    w2 = rng.standard_normal((2, n_rows))
    parts_0 = [_face(raw[0, 0:1].real if real_mask[0] else raw[0, 0:1], mesh),
               _face(raw[1, 0:1].real if real_mask[0] else raw[1, 0:1], mesh)]
    parts_1 = [_face(raw[2, 1:2].real if real_mask[1] else raw[2, 1:2], mesh),
               _face(raw[3, 1:2].real if real_mask[1] else raw[3, 1:2], mesh)]

    acc_dev.add(w1, range(0, 1), parts_0)
    acc_dev.add(w2, range(0, 1), parts_0)
    acc_dev.add(w1, range(1, 2), parts_1)
    acc_off.add(w1, range(0, 1), parts_0)
    acc_off.add(w2, range(0, 1), parts_0)
    acc_off.add(w1, range(1, 2), parts_1)
    assert len(acc_off.waiting) == 3

    unpack_calls = []
    orig_unpack = prep_mod.unpack_hermitian_face_program
    with monkeypatch.context() as mp:
        mp.setattr(prep_mod, "unpack_hermitian_face_program", lambda m: (unpack_calls.append(1), orig_unpack(m))[1])
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: int(4 * p_off.matrix(range(0, 1))))
        acc_off.settle()
    assert len(unpack_calls) == 0, "packed settle() must mix directly on packed buffers with 0 unpacks"

    for l_i in range(n_rows):
        np.testing.assert_allclose(np.asarray(acc_off.all_q(l_i)), np.asarray(acc_dev.all_q(l_i)), atol=1e-13, rtol=1e-13)

    # 4. _detach_stack_store returns transparent unpacked QStore view for BandTailHandoff!
    p_off.frame = s_off
    detached = p_off._detach_stack_store("frame", keep_rows=n_q)
    assert detached.shape == (n_q * n_rows, n_mu, n_mu)
    np.testing.assert_allclose(
        np.asarray(detached.get_device(0, n_q, copy_if_resident=True)),
        np.asarray(s_dev.all_q(0)),
        atol=1e-13, rtol=1e-13,
    )
    detached.release()
    for st in (s_dev, acc_dev, acc_off):
        st.release()


def test_stack_non_hermitian_passthrough_and_kernel_line(cpu_mesh_2x2, monkeypatch):
    """``Stack(..., hermitian=False)`` and ``Kernel.line`` stay unpacked and preserve asymmetric matrices."""
    import bse.bse_gradient as bse_grad

    mesh, n_mu, n_q = cpu_mesh_2x2, 8, 2
    rng = np.random.default_rng(725)
    prep = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[False, False], roomy=False)
    asym = rng.standard_normal((n_q, n_mu, n_mu)) + 1j * rng.standard_normal((n_q, n_mu, n_mu))
    assert np.max(np.abs(asym - np.conj(np.swapaxes(asym, -1, -2)))) > 1.0

    s_nh = Stack(prep, 1, readonly_ok=True, hermitian=False)
    assert s_nh._packed is False
    s_nh.put(0, range(n_q), _face(asym, mesh))
    np.testing.assert_allclose(np.asarray(s_nh.all_q(0)), asym, atol=1e-14)
    s_nh.release()

    # Kernel.line must pass hermitian=False so non-Hermitian N_k D_q^T roundtrips exactly.
    kgrid = (2, 2, 2)
    n_r = int(np.prod(kgrid))
    d_r = rng.standard_normal((n_r, n_mu, n_mu)) + 1j * rng.standard_normal((n_r, n_mu, n_mu))
    qids = np.array([0, 3], dtype=np.int64)
    prep.qids = qids
    prep.meta = NS(mu_basis=NS(pack_operator=lambda x, spec=None: x))
    monkeypatch.setattr(bse_grad, "read_pair_distribution", lambda *a, **kw: _face(d_r, mesh))
    kern = Kernel("dummy.h5", 0, 0.0, 0.0, 0.0, 0.0, kgrid, np.zeros((1, 1, 1)), np.zeros((1, 1)),
                  np.zeros((1, 1, 1, 1)), np.ones(1), 0.0)
    out_st = kern.line(prep)
    assert out_st._packed is False and out_st.hermitian is False
    cells = np.stack(np.unravel_index(np.arange(n_r), kgrid), axis=1)
    q_frac = np.stack(np.unravel_index(qids, kgrid), axis=1) / np.asarray(kgrid)
    ref = np.einsum("qr,rmn->qnm", n_r * np.exp(2j * np.pi * (q_frac @ cells.T)), d_r)
    np.testing.assert_allclose(np.asarray(out_st.all_q(0)), ref, atol=1e-13, rtol=1e-13)
    out_st.release()

    # Preparation._fields must keep Cholesky-derived frame (h_sub) and _frame_h_inv (h_inv) unpacked (hermitian=False).
    a_v = rng.standard_normal((n_q, n_mu, n_mu))
    v_spd = np.einsum("qik,qjk->qij", a_v, a_v) + 2.0 * np.eye(n_mu)[None]
    v_arr = _face(v_spd, mesh)

    class _MinPot:
        def fixed(self, _iq):
            return True

        def waves(self, _iq):
            return NS(partner=jax.device_put(jnp.arange(4, dtype=jnp.int32), NamedSharding(mesh, P()))), True

        def make(self, _iq, _h_inv, *, real: bool):
            w, paired = self.waves(_iq)
            return _rows(np.ones((1, n_mu, 4), dtype=np.float64 if (paired and real) else np.complex128), mesh), w, paired and real, 0.0

        def closure(self, _f, _w, paired):
            return _face(np.broadcast_to(np.eye(n_mu, dtype=np.float64 if paired else np.complex128), (4, n_mu, n_mu)).copy(), mesh)

    pf = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, True], roomy=False)
    pf.levels = NS(sets=[np.ones((1, 1))])
    pf.wfn = NS(nspinor=1, trs_holds=True)
    pf.trs_holds = True
    pf._keep_handoff = True
    pf._handoff_defer_frame = False
    pf.lap = lambda *_a, **_kw: None
    pf.potentials = _MinPot()
    pf._fields(v_arr)
    assert pf.frame.hermitian is False and pf.frame._packed is False
    assert pf._frame_h_inv.hermitian is False and pf._frame_h_inv._packed is False
    assert pf.closure.hermitian is True and pf.closure._packed is True
    h_sub = np.asarray(pf.frame.all_q(0))
    h_inv = np.asarray(pf._frame_h_inv.all_q(0))
    # Verify non-Hermitian Cholesky factors satisfy exact h_sub == V @ h_inv^H (< 1e-12) and h_inv @ h_sub ~ I!
    assert float(np.max(np.abs(h_sub - np.swapaxes(h_sub, -1, -2)))) > 1e-2
    np.testing.assert_allclose(h_sub, v_spd @ np.swapaxes(h_inv, -1, -2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(h_inv @ h_sub, np.broadcast_to(np.eye(n_mu), (n_q, n_mu, n_mu)), rtol=1e-6, atol=1e-6)
    pf.release()


def test_forces_plan_hermitian_half_pricing_square_vs_nonsquare():
    """``stage_inventory.forces_plan`` applies 0.5x Hermitian Stack host pricing on square meshes only."""
    d = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=256, nb_qp=64, ng=80000, ng_zeta=80000,
        fft=(128, 128, 128), nmu=20000, kgrid=(1, 1, 1),
        compute_mode="tangential", band_tail_sets=2,
        forces_rpa=True, forces_carriers=True, force_frequencies=16,
    )
    fp_sq = forces_plan(d, 4, mesh_shape=(2, 2), budget_bytes=32.0e9, host_budget_bytes=200.0e9)
    fp_ns = forces_plan(d, 8, mesh_shape=(2, 4), budget_bytes=32.0e9, host_budget_bytes=200.0e9)
    qm_sq = 8.0 * 1 * 20000 * 20000 / 4.0
    qm_ns = 8.0 * 1 * 20000 * 20000 / 8.0
    assert fp_sq["moments_host_bytes"] == pytest.approx(0.5 * 16.0 * qm_sq)
    assert fp_ns["moments_host_bytes"] == pytest.approx(1.0 * 16.0 * qm_ns)
    assert fp_sq["spilled_stacks_host_bytes"] == pytest.approx(
        0.5 * (fp_sq["stack_pool_bytes"] - fp_sq["stacks_dev_bytes"])
    )
    assert fp_ns["spilled_stacks_host_bytes"] == pytest.approx(
        1.0 * (fp_ns["stack_pool_bytes"] - fp_ns["stacks_dev_bytes"])
    )


# ===========================================================================
# 3. Item 4c — Unparked aside reserve (0 double-sub) + disk fallback for aside
# ===========================================================================

def test_unparked_aside_reserve_no_double_count_and_disk_fallback(cpu_mesh_2x2, monkeypatch):
    """``_unparked_aside_reserve_bytes`` counts ONLY currently GPU-resident buffers when not roomy,
    drops to 0 immediately when parked (no double-subtraction), and both ``fields_aside`` and
    ``Closure.aside`` spill cleanly to ``DiskQStore`` under tight host headroom with exact restore."""
    import common.gpu_utils as gpu_utils
    import distrib_la

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(730)
    prep = _make_prep(mesh, n_q=2, n_mu=8, real_mask=[True, True], roomy=False)

    fields_np = rng.standard_normal((2, 8, 12))
    prep.fields = _rows(fields_np, mesh)
    f_per_dev = float(prep.fields.nbytes) / float(mesh.size)

    at_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    basis_np = rng.standard_normal((8, 6, 4))
    local_np = rng.standard_normal((8, 3, 6))
    b_np = rng.standard_normal((8, 6, 6))
    basis_d = jax.device_put(jnp.asarray(basis_np), at_sh)
    local_d = jax.device_put(jnp.asarray(local_np), at_sh)
    b_d = jax.device_put(jnp.asarray(b_np), at_sh)
    c_per_dev = float(basis_d.nbytes + local_d.nbytes + b_d.nbytes) / float(mesh.size)

    @dataclass
    class _AtomsStub:
        basis: object
        index: object = None
        counts: object = None

    @dataclass
    class _CrysStub:
        atoms: object

    atoms_obj = _AtomsStub(basis=basis_d)
    crys_obj = _CrysStub(atoms=atoms_obj)
    pot_obj = NS(crystal=crys_obj)
    prep.crystal = crys_obj
    prep.potentials = pot_obj
    prep._atoms_set0 = atoms_obj
    prep._atoms_set1 = atoms_obj

    clos = object.__new__(closure_mod.Closure)
    clos.prep = prep
    clos.crystal = crys_obj
    clos.local = local_d
    clos.b = b_d
    clos._aside_parked = False
    prep._register_closure(clos)

    # A) Reserve accounting: full when unparked, drops to 0 on roomy, zero double-count when parked!
    assert prep._unparked_aside_reserve_bytes() == pytest.approx(f_per_dev + c_per_dev)
    prep.roomy = lambda size=0.0: True
    assert prep._unparked_aside_reserve_bytes() == 0.0
    prep.roomy = lambda size=0.0: False
    assert prep._unparked_aside_reserve_bytes() == pytest.approx(f_per_dev + c_per_dev)

    # B) Host-tier aside (plenty of host headroom): reserve drops as each parks, bit-exact restore.
    with prep.fields_aside():
        assert prep.fields is None
        assert prep._fields_aside_host_bytes == pytest.approx(f_per_dev)
        assert prep._unparked_aside_reserve_bytes() == pytest.approx(c_per_dev)
        with clos.aside():
            assert clos.local is None and clos.b is None and clos._aside_parked is True
            assert prep._closure_aside_host_bytes == pytest.approx(c_per_dev)
            assert prep._unparked_aside_reserve_bytes() == 0.0
    assert prep._fields_aside_host_bytes == 0.0 and prep._closure_aside_host_bytes == 0.0
    np.testing.assert_array_equal(np.asarray(prep.fields), fields_np)
    np.testing.assert_array_equal(np.asarray(clos.crystal.atoms.basis), basis_np)
    np.testing.assert_array_equal(np.asarray(clos.local), local_np)
    np.testing.assert_array_equal(np.asarray(clos.b), b_np)
    assert prep._atoms_set0 is clos.crystal.atoms and prep._atoms_set1 is clos.crystal.atoms
    assert prep.crystal.atoms is clos.crystal.atoms and prep.potentials.crystal is prep.crystal

    # C) Tight host cap forces DiskQStore fallback for BOTH fields_aside (array & DeviceQStore) and Closure.aside!
    seen_tiers: list[tuple[str, str]] = []
    orig_alloc = __import__("common.q_sweep", fromlist=["allocate_q_spill_output"]).allocate_q_spill_output

    def _spy_alloc(*a, **kw):
        st = orig_alloc(*a, **kw)
        seen_tiers.append((kw.get("tag", ""), st.tier))
        return st

    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "mesh_is_cpu", lambda _m: False)
        mp.setattr(gpu_utils, "host_bytes_per_process", lambda frac=0.75: 64.0)  # tiny cap -> forces disk!
        mp.setattr("common.q_sweep.allocate_q_spill_output", _spy_alloc)

        # Raw array fields + Closure.aside -> disk tier, 0 host RAM held, exact restore!
        with prep.fields_aside():
            assert prep.fields is None
            assert prep._fields_aside_host_bytes == 0.0
            with clos.aside():
                assert clos.local is None and clos.b is None
                assert prep._closure_aside_host_bytes == 0.0
        assert ("forces_fields_aside", "disk") in seen_tiers
        assert ("forces_closure_aside", "disk") in seen_tiers
        np.testing.assert_array_equal(np.asarray(prep.fields), fields_np)
        np.testing.assert_array_equal(np.asarray(clos.crystal.atoms.basis), basis_np)
        np.testing.assert_array_equal(np.asarray(clos.local), local_np)
        np.testing.assert_array_equal(np.asarray(clos.b), b_np)
        assert prep._atoms_set0 is clos.crystal.atoms and prep._atoms_set1 is clos.crystal.atoms

        # DeviceQStore-wrapped fields_aside -> disk tier + DeviceQStore slicing restored!
        prep.fields = prep_mod._wrap_fields_qstore(DeviceQStore(prep.fields, mesh_xy=mesh), mesh_xy=mesh)
        with prep.fields_aside():
            assert prep.fields is None
            assert prep._fields_aside_host_bytes == 0.0
        assert isinstance(prep.fields, DeviceQStore) and is_q_store(prep.fields)
        np.testing.assert_array_equal(np.asarray(prep.fields[0:2]), fields_np)

        # Exception inside Closure.aside still restores atoms cleanly and syncs _atoms_set{0,1}!
        with pytest.raises(RuntimeError, match="aside_boom"):
            with clos.aside():
                raise RuntimeError("aside_boom")
        assert clos._aside_parked is False
        np.testing.assert_array_equal(np.asarray(clos.crystal.atoms.basis), basis_np)
        assert prep._atoms_set0 is clos.crystal.atoms and prep._atoms_set1 is clos.crystal.atoms

    prep.release()


# ===========================================================================
# 4. Item 2 — LPT atom-sphere load balancing & exact Closure / atom_state_values parity
# ===========================================================================

@pytest.mark.parametrize("ranks", [4, 16])
def test_lpt_share_balance_hackmanite_and_canonical_gather(monkeypatch, ranks):
    """LPT ``_Share.of(..., weights=...)`` flattens heterogeneous species imbalance (hackmanite-like
    S/Si/Al/Na/O weights) from >1.6x contiguous down to ~1.00x while preserving exact bijection and
    canonical ``gather`` / ``Crystal.atom_order`` inheritance."""
    import common.collectives as collectives

    # Hackmanite-like 368-atom cell ordered by QE species: 8 S, 48 Si, 48 Al, 64 Na, 200 O.
    weights = np.concatenate([
        np.full(8, 180.0),   # S (large radius, many projectors)
        np.full(48, 95.0),   # Si
        np.full(48, 85.0),   # Al
        np.full(64, 70.0),   # Na
        np.full(200, 18.0),  # O (compact, few projectors)
    ])
    n_at = len(weights)
    fake_mesh = NS(size=ranks)

    # Contiguous baseline imbalance
    size = -(-n_at // ranks)
    contig_loads = [
        float(np.sum(weights[r * size:min(n_at, (r + 1) * size)]))
        for r in range(ranks)
    ]
    mean_load = float(np.sum(weights)) / ranks
    contig_ratio = max(contig_loads) / mean_load

    # LPT assignment across all ranks
    seen_atoms: list[int] = []
    lpt_loads: list[float] = []
    orders = set()
    for r in range(ranks):
        monkeypatch.setattr(collectives, "process_rank", lambda r=r: r)
        sh = _Share.of(n_at, fake_mesh, weights=weights)
        assert len(sh.own) == size
        orders.add(sh.order)
        live = [a for a in sh.own if a is not None]
        seen_atoms.extend(live)
        lpt_loads.append(float(np.sum(weights[live])))

    assert len(orders) == 1 and next(iter(orders)) is not None
    assert sorted(seen_atoms) == list(range(n_at))
    lpt_ratio = max(lpt_loads) / mean_load
    assert contig_ratio > 1.50
    assert lpt_ratio < 1.02, f"LPT ratio {lpt_ratio:.4f} not balanced (contig={contig_ratio:.4f})"

    # Crystal.atom_order propagation -> identical _Share via explicit order=.
    ord_arr = np.asarray(next(iter(orders)), dtype=np.int32)
    crys = Crystal(
        grid=(4, 4, 4), levels=None, blocks=None, hamiltonian=None,
        atoms=None, sets=[], atom_states=None, long_waves=1.0, atom_order=ord_arr,
    )
    monkeypatch.setattr(collectives, "process_rank", lambda: 1)
    sh_from_crys = _Share.of(n_at, fake_mesh, order=crys.atom_order)
    sh_from_w = _Share.of(n_at, fake_mesh, weights=weights)
    assert sh_from_crys == sh_from_w

    # Uniform weights -> identity (order is None).
    sh_unif = _Share.of(n_at, fake_mesh, weights=np.full(n_at, 42.0))
    assert sh_unif.order is None and sh_unif.order_array is None

    # Non-divisible n_at = 10 on P = 4 -> exact bijection, padding at end only.
    seen_10 = []
    w10 = np.array([100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 15.0, 14.0, 13.0, 12.0])
    for r in range(4):
        monkeypatch.setattr(collectives, "process_rank", lambda r=r: r)
        sh10 = _Share.of(10, NS(size=4), weights=w10)
        assert len(sh10.own) == 3
        seen_10.extend(a for a in sh10.own if a is not None)
    assert sorted(seen_10) == list(range(10))


def test_lpt_share_gather_and_closure_and_atom_state_values_exact_parity(cpu_mesh_2x2):
    """LPT-balanced ``_Share`` matches contiguous ``_Share`` to ``< 1e-12`` across ``_Share.gather``,
    ``_Share.gather_device``, ``Closure.__call__`` (including per-canonical-atom ``force``), and
    ``btm.atom_state_values`` on ``cpu_mesh_2x2`` (``P=4``) with heterogeneous species weights."""
    mesh, n_at, n_mu, long_waves = cpu_mesh_2x2, 8, 12, 1.8
    # Strongly asymmetric weights so LPT produces a nontrivial permutation across the 4 devices!
    weights = np.array([100.0, 95.0, 50.0, 48.0, 20.0, 18.0, 5.0, 4.0], dtype=np.float64)
    sh_contig = _Share.of(n_at, mesh)
    sh_lpt = _Share.of(n_at, mesh, weights=weights)
    assert sh_contig.order is None and sh_lpt.order is not None
    perm = sh_lpt.order_array
    assert perm is not None and not np.array_equal(perm, np.arange(n_at))

    # 1. _Share.gather and _Share.gather_device both return CANONICAL atom order [0..n_at-1]!
    vals_canon = np.arange(n_at * 3, dtype=np.float64).reshape(n_at, 3) + 1.0
    own_vals_lpt = [vals_canon[a] for a in sh_lpt.own]
    np.testing.assert_array_equal(sh_lpt.gather(own_vals_lpt), vals_canon)
    np.testing.assert_array_equal(
        np.asarray(sh_lpt.gather_device(jnp.asarray(np.stack(own_vals_lpt)), mesh)),
        vals_canon,
    )

    # 2. Closure.__call__ exact < 1e-12 parity between contiguous and LPT-permuted atoms on P=4!
    pb = closure_problem(mesh, n_at=n_at, n_s=7, real_gamma=False, table=False, seed=741)
    pb.c = pb.c * pb.n_r**2
    rng, g = pb.rng, pb.g_wave
    plan = SphereBoxPlan.from_gvecs(*g.T, pb.grid)

    @dataclass
    class _Crys:
        grid: tuple
        atoms: object
        levels: object
        g_grid: object
        g_tables: object
        long_waves: float
        atom_order: np.ndarray | None = None

    class _Fields(list):
        def __getitem__(self, rows):
            return super().__getitem__(rows.start)

    class _Pot:
        def __init__(self, m, pl, wv):
            self.mesh, self.plan, self._waves = m, pl, wv

        def waves(self, iq):
            return self._waves[iq], None

        def pull_block_size(self, paired):
            return 1

        def _block_units(self, paired, fields_per_orb):
            return 1

        def row_parts(self, f, paired):
            n = int(f.shape[1]) // int(self.mesh.size)
            return [(put(self.mesh, np.int32(i)), 2) for i in range(0, n, 2)]

    def _run_closure_with_share(share: _Share):
        ord_idx = np.arange(n_at, dtype=np.int32) if share.order is None else share.order_array
        # Permute all slot-ordered atom arrays by ord_idx (matching build_crystal -> _build_projectors!).
        idx_s = pb.index[ord_idx]
        pos_s = pb.position[ord_idx]
        bas_s = pb.basis[ord_idx]
        cnt_s = pb.count[ord_idx]
        beta_s = pb.beta[ord_idx]
        coup_s = pb.coupling[ord_idx]
        b_s = pb.b[ord_idx]
        c_s = pb.c[ord_idx]
        tilde_s = pb.tilde[ord_idx]

        fields, s_of_q, waves, real = [], [], [], []
        q_list = (np.zeros(3), np.array([0.25, -0.1, 0.15]))
        rng_q = np.random.default_rng(742)
        for q in q_list:
            w, paired = btf.make_waves(q, g, np.ones(len(g), bool), cart=CART, plan=plan, position=pos_s)
            f = rng_q.standard_normal((n_mu, len(g))) + 1j * rng_q.standard_normal((n_mu, len(g)))
            f = 0.5 * (f + np.conj(f[:, w.partner])) if paired else f
            s = 0.1 * tools.hermitian(rng_q, (4, n_mu, n_mu), paired)
            fields.append(put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None)))
            s_of_q.append([put(mesh, s[k:k + 1], P(None, "x", "y")) for k in range(4)])
            waves.append(put(mesh, w))
            real.append(paired)

        pb_perm = NS(**{
            **pb.__dict__,
            "index": idx_s, "position": pos_s, "basis": bas_s, "count": cnt_s,
            "beta": beta_s, "coupling": coup_s, "b": b_s, "c": c_s, "tilde": tilde_s,
        })
        operands, how = tools.operands(pb_perm), tools.how(pb_perm)
        atoms = btf.build_sharded_atoms(idx_s, bas_s, cnt_s, mesh, grid=pb.grid, n_atoms=n_at)
        crystal = _Crys(pb.grid, atoms, NS(top_ry=pb.e_ref), pb.g_grid, pb.g_tables, long_waves, share.order_array)
        prep = NS(
            fields_aside=lambda least=0.0: contextlib.nullcontext(),
            mesh=mesh, crystal=crystal, n_q=2, real=np.array(real),
            potentials=_Pot(mesh, plan, waves), fields=_Fields(fields),
            shift=np.zeros(1), device_budget=float(1 << 30), receipt={},
        )

        def backward(z, _v0, b_bar, c_bar, _momentum, atom):
            return (
                z * jnp.array([jnp.sum(b_bar), jnp.sum(c_bar), jnp.sum(b_bar**2)]),
                jnp.full(pb.grid, jnp.sum(b_bar) * (1.0 + atom)),
            )

        cl, values = object.__new__(closure_mod.Closure), []
        cl.prep, cl.crystal, cl.hamiltonian, cl.plan = prep, crystal, operands[5], pb.plan
        cl.index, cl.k_crys, cl.partner = operands[1], operands[2], how["partner"]
        cl.compressed, cl.real_couplings, cl.share = "ch42", True, share
        # Canonical atom a in args (just like Closure.__init__ passes canonical couplings[a] & slot at_index[s]).
        cl.args = [(a,) for a in share.own]
        cl.rows = NS(atoms_batch=lambda atoms_l: (np.array([0.0 if a is None else 1.5 + a for a in atoms_l]), None))
        cl.v0, cl.momentum, cl.backward = jnp.zeros(pb.grid), jnp.zeros((1, 3)), backward
        cl.b, cl.c = by_atom(mesh, b_s), by_atom(mesh, c_s)
        cl.local = by_atom(mesh, tilde_s * np.asarray(btm._envelope_weights(jnp.asarray(b_s)))[:, None])
        cl._agrees = lambda value, size, pulls, row: values.append(value)
        pulls = NS(get=lambda row, q: s_of_q[q.start][row - 3])
        orbitals = Orbitals(operands[0], None, pb.energy - pb.e_ref, 0, pb.n_b, real_gamma=False)
        opened, slope, dv, df = cl(pulls, 3, orbitals, pb.weight)
        return dict(value=values[-1], opened=np.asarray(opened), slope=np.asarray(slope), dv=dv, force=df)

    res_contig = _run_closure_with_share(sh_contig)
    res_lpt = _run_closure_with_share(sh_lpt)
    assert_same(res_lpt, res_contig, 1e-12, "LPT vs contiguous Closure.__call__")

    # 3. btm.atom_state_values exact < 1e-12 parity with slot-indexed AtomStates.own under LPT!
    n_e, n_i, ns, n_loc, n_b, r_dim = 2, 5, 1, 3, 2, 4
    pull_canon = rng.standard_normal((n_e, 3, n_at, r_dim, r_dim))
    pull_canon = 0.5 * (pull_canon + np.swapaxes(pull_canon, -1, -2))
    g_canon = rng.standard_normal((n_at, 2, n_i, ns, n_loc)) + 1j * rng.standard_normal((n_at, 2, n_i, ns, n_loc))
    fold_canon = rng.standard_normal((n_at, n_loc, n_b, r_dim))
    c_canon = rng.standard_normal((n_at, 3, ns, ns, n_b, n_b))
    c_canon = 0.5 * (c_canon + np.swapaxes(c_canon, -1, -2))
    shift = rng.uniform(0.5, 2.0, size=(n_i,))

    st_canon = btm.AtomStates(tuple(sh_contig.slots), jnp.asarray(g_canon), jnp.asarray(fold_canon),
                              jnp.asarray(c_canon), shift, pb.n_r)
    # Under LPT, pull_all and AtomStates.{g, fold, c} are in SLOT order (perm), and AtomStates.own = tuple(share.slots).
    st_lpt = btm.AtomStates(tuple(sh_lpt.slots), jnp.asarray(g_canon[perm]), jnp.asarray(fold_canon[perm]),
                            jnp.asarray(c_canon[perm]), shift, pb.n_r)
    val_canon = np.asarray(btm.atom_state_values(jnp.asarray(pull_canon), st_canon, mesh_xy=mesh))
    val_lpt = np.asarray(btm.atom_state_values(jnp.asarray(pull_canon[:, :, perm]), st_lpt, mesh_xy=mesh))
    np.testing.assert_allclose(val_lpt, val_canon, rtol=1e-12, atol=1e-12)


def test_preparation_lpt_enabled_across_handoff_modes(cpu_mesh_2x2, monkeypatch):
    """Wave 2 propagated crystal.atom_order into band_tail._build_set1_crystal_from_handoff,
    lifting the temporary Wave-1 guard so balance_atoms=True across all handoff modes."""
    from gw import band_tail as bt, band_tail_crystal as btc
    from gw.forces import preparation as prep_mod
    from symmetry_maps import QirrOperator

    class _StopAfterCrystal(RuntimeError):
        def __init__(self, balance_atoms):
            super().__init__("stop")
            self.balance_atoms = balance_atoms

    monkeypatch.setattr(
        QirrOperator, "of",
        classmethod(lambda cls, v_q: NS(values=np.zeros((1, 2, 2)), star_sizes=lambda: np.array([1]))),
    )
    levels = btc.Levels(
        band_energy=np.array([[-1.0, 1.0]], dtype=np.float64),
        energy=np.array([[-1.0, 1.0]], dtype=np.float64),
        occupation=np.array([[1.0, 0.0]], dtype=np.float64),
        scf_occupation=np.array([[1.0, 0.0]], dtype=np.float64),
        window=np.array([[1.0, 0.0]], dtype=np.float64),
        top_ry=-1.0,
        edge_ry=2.0,
        n_stored=2,
        n_internal=2,
        first_ry=2.0,
    )
    monkeypatch.setattr(prep_mod, "read_levels", lambda *a, **k: levels)
    monkeypatch.setattr(bt, "_zeta_reader", lambda *a, **k: None)

    def _capture_build_crystal(*args, balance_atoms=True, **kwargs):
        raise _StopAfterCrystal(balance_atoms)

    monkeypatch.setattr(prep_mod, "build_crystal", _capture_build_crystal)

    wfns = NS(slices=NS(nb_sigma=2))
    wfn = NS(trs_holds=True, nspin=1, nspinor=1)
    meta = NS(
        nkx=1, nky=1, nkz=1, nspin_wfnfile=1, nspinor_wfnfile=1,
        mu_basis=NS(n_packed=4),
    )
    sym = NS(q_irr_full_idx=np.array([0]), trs_allowed=True, nk_tot=1)

    for keep_handoff, sigma_bt in (
        (True, True),
        (False, True),
        (True, False),
    ):
        monkeypatch.setattr(bt, "internal_electrons_enabled", lambda _cfg, _v=sigma_bt: _v)
        with pytest.raises(_StopAfterCrystal) as exc:
            prep_mod.Preparation(
                wfns, wfn, meta, NS(),
                sym=sym, V_q=None, zeta_source=None, mesh_xy=cpu_mesh_2x2,
                carriers=None, keep_handoff=keep_handoff,
            )
        assert exc.value.balance_atoms is True


def test_aside_spill_and_restore_exception_cleanup(cpu_mesh_2x2, monkeypatch):
    """P2-1: spill allocates before donating leading-axis arrays; restore frees earlier arrays on failure."""
    from common import q_sweep
    from gw.forces.preparation import restore_aside_arrays, spill_aside_arrays

    mesh = cpu_mesh_2x2
    arr_sh = jax.device_put(
        jnp.arange(4 * 3, dtype=jnp.float64).reshape(4, 3),
        NamedSharding(mesh, P(("x", "y"), None)),
    )
    prep = NS(mesh=mesh)

    # 1. If allocate_q_spill_output raises, arr_sh must NOT have been donated/deleted yet.
    with monkeypatch.context() as mp:
        mp.setattr(q_sweep, "allocate_q_spill_output", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            spill_aside_arrays((arr_sh,), prep=prep, live_host_bytes=0.0, tag="test_err")
    assert not arr_sh.is_deleted()

    # 2. If restore fails on entry 1, already-restored entry 0 (unexpanded) is deleted and entry 1's store released.
    arr0 = jax.device_put(
        jnp.arange(2 * 4, dtype=jnp.float64).reshape(2, 4),
        NamedSharding(mesh, P(None, ("x", "y"))),
    )
    entries, _tier, _hb = spill_aside_arrays((arr0, arr_sh), prep=prep, live_host_bytes=0.0, tag="test_restore_err")
    restored_handles = []
    orig_mat0 = entries[0][0].materialize_device

    def _track_mat0(*a, **k):
        res = orig_mat0(*a, **k)
        restored_handles.append(res)
        return res

    monkeypatch.setattr(entries[0][0], "materialize_device", _track_mat0)
    monkeypatch.setattr(
        entries[1][0], "materialize_device",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("restore_boom")),
    )
    released_1 = []
    orig_rel1 = entries[1][0].release

    def _track_rel1():
        released_1.append(True)
        orig_rel1()

    monkeypatch.setattr(entries[1][0], "release", _track_rel1)
    with pytest.raises(RuntimeError, match="restore_boom"):
        restore_aside_arrays(entries, mesh=mesh)
    assert released_1 == [True]
    assert restored_handles and restored_handles[0].is_deleted()


def test_stack_dev_tier_skips_live_host_bytes(cpu_mesh_2x2):
    """P2-2: Stack.__init__ skips prep._live_host_bytes() when allocating directly on device tier."""
    from gw.forces.preparation import Stack

    calls = []
    prep = _make_prep(cpu_mesh_2x2, n_q=2, n_mu=8, real_mask=[True, True], roomy=True)
    prep._live_host_bytes = lambda: (calls.append(1), 0.0)[1]
    st = Stack(prep, 1, waits=False)
    try:
        assert st.store.tier == "device"
        assert calls == []
    finally:
        st.release()


def test_share_gather_device_frees_intermediate_and_preserves_input(cpu_mesh_2x2):
    """P2-3: _Share.gather_device unpermutes accurately without deleting caller's local_dev."""
    from gw.band_tail_crystal import _Share

    mesh = cpu_mesh_2x2
    weights = np.array([100.0, 90.0, 10.0, 10.0, 50.0, 40.0, 1.0, 1.0])
    sh = _Share.of(len(weights), mesh, weights=weights)
    assert sh.order is not None
    # On single-process emulated mesh, local_dev holds all n_atoms in slot order.
    vals_canon = np.arange(len(weights) * 3, dtype=np.float64).reshape(len(weights), 3)
    local_dev = jnp.asarray(vals_canon[sh.order_array])
    out = sh.gather_device(local_dev, mesh)
    assert not local_dev.is_deleted()
    np.testing.assert_allclose(np.asarray(out), vals_canon, rtol=0.0, atol=0.0)
