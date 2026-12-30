"""ζ in host memory after the V pass: V on every route, the file written behind it, the readers.

The V pass solves ζ from Z tile by tile.  With a host store the solved tiles take the place of
Z; V, the ζ file and the band tail's reads must not depend on where ζ then comes from
(solved on the device, the host copy, the file), nor on the number of devices that read it.
"""
from __future__ import annotations

from types import SimpleNamespace

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(side):
    devs = jax.devices("cpu")
    if len(devs) < side * side:
        pytest.skip(f"requires {side * side} virtual CPU devices")
    return Mesh(np.array(devs[:side * side]).reshape(side, side), ("x", "y"))


def _new_file(path):
    """What the fit leaves for V: a committed file whose header says that zeta is not done."""
    from file_io.commit_state import set_commit_state
    with h5py.File(path, "w") as f:
        set_commit_state(f, True)
        f.create_group("isdf_header").create_dataset("zeta_is_done", data=False)


def _basis(mesh, logical, packed):
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import (
        build_square_grouped_shard_layout, identity_square_grouped_shard_layout)
    from runtime.padding import padded_mu_extent
    shape, carrier = tuple(mesh.devices.shape), int(padded_mu_extent(logical, mesh))
    layout = (build_square_grouped_shard_layout(np.array([0] * 5 + [1] * (logical - 5)), shape)
              if packed else identity_square_grouped_shard_layout(logical, carrier, shape))
    return PackedCentroidBasis(mesh, layout, np.zeros((logical, 3), np.int32), carrier, (1, 1, 1))


class _Case:
    """Random Z and B on ``mesh``; ``zeta`` ``(Q, logical, ng)`` is the literal ``B (B^H Z)``.

    ``real``: one q = 0, functions real in r, ``Z(-G) = conj Z(G) + skew``, a real B and an even v.
    """

    def __init__(self, mesh, *, Q=2, logical=11, ng=13, g_tile=4, packed=False, seed=5,
                 real=False, skew=0.0):
        rng = np.random.default_rng(seed)
        c = lambda *n: rng.normal(size=n) + 1j * rng.normal(size=n)
        self.mesh, self.Q, self.logical, self.ng, self.g_tile = mesh, Q, logical, ng, g_tile
        self.basis = _basis(mesh, logical, packed)
        self.ngk = np.array([ng - (q % 3) * (q > 0) for q in range(Q)], np.int32)
        self.gvec = np.zeros((Q, 3, ng), np.int32)
        self.gvec[:, 2] = rng.permutation(np.arange(ng) - ng // 2)
        Z, B = c(Q, logical, ng), c(Q, logical, logical) / logical
        self.v = rng.uniform(0.2, 1.3, (Q, ng))
        if real:
            g = self.gvec[0, 2]
            minus = np.array([np.flatnonzero(g == -x)[0] for x in g])
            Z, B, self.v = (Z + Z[:, :, minus].conj()) / 2, B.real, (self.v + self.v[:, minus]) / 2
            Z[0, 0, 0] += skew
        Z *= (np.arange(ng)[None, :] < self.ngk[:, None])[:, None, :]
        self.zeta = B @ (B.conj().swapaxes(1, 2) @ Z)
        self.V = self.literal_v(self.v)
        self.keep = np.stack([np.zeros(Q, np.int32), self.ngk - 1], axis=1)
        pack = lambda a, *axes: [a := self.basis.pack_host(a, axis=i) for i in axes][-1]
        self.Z_packed, self.B_packed = pack(Z, 1), pack(B, 1, 2)
        self.zeta_packed = pack(self.zeta, 1)

    def literal_v(self, v):
        return np.stack([(z.conj() * w) @ z.T for z, w in zip(self.zeta, v)])

    def live(self, tmp_path, *, placement="host", file=None):
        """A :class:`ZetaG` whose store has twice the slots it needs, in two batches."""
        from isdf.zeta_mubatch import ZetaG, ZStore
        from runtime.padding import padded_axis
        mesh, P_, mu = self.mesh, int(self.mesh.size), int(self.basis.n_packed)
        g_axis = padded_axis(self.ng, self.g_tile, name="G")
        store = ZStore(
            mesh=mesh, q_axis=padded_axis(self.Q, P_, name="q"), mu_pad=mu, g_axis=g_axis, b=mu,
            n_batch=2, packed_from_slot=2 * np.arange(mu, dtype=np.int32), placement=placement,
            scratch_path=str(tmp_path / "z.scratch"))
        slots = np.zeros((self.Q, 2 * mu, g_axis.carrier), complex)
        slots[:, 2 * np.arange(mu), :self.ng] = self.Z_packed
        by_mu = NamedSharding(mesh, P(None, ("x", "y"), None))
        for beta in range(2):
            store.write_batch(beta, jax.device_put(slots[:, beta * mu:(beta + 1) * mu], by_mu))
        store.sync()
        zeta = ZetaG(
            store, mesh=mesh, L_q=jax.device_put(self.B_packed, NamedSharding(mesh, P(None, "x", "y"))),
            lu_piv=None, solver_kind="rank_truncate", batched_route="auto", n_rmu_solve=mu,
            n_rmu=self.logical, mu_basis=self.basis, ngk_per_q=self.ngk,
            gvec_components=self.gvec, path=str(file or "unused"))
        if file is not None:
            _new_file(file)
            zeta.pending_file = {"complete": True, "provenance": '{"case": 5}'}
        return zeta

    def check_v(self, zeta, V, expected=None, on=None):
        expected = self.V if expected is None else expected
        canonical = np.asarray(V)[:, :self.logical, :self.logical]
        assert np.asarray(V).dtype == np.complex128
        # Later programs are compiled ahead for this very label, also on one device, where JAX
        # names an output after any input laid out alike.
        assert V.sharding == NamedSharding(self.mesh if on is None else on, P(None, "x", "y"))
        np.testing.assert_allclose(canonical, expected, atol=1e-13 * abs(expected).max())
        assert not np.asarray(V)[:, self.logical:].any()
        shell = np.take_along_axis(self.zeta, self.keep[:, None, :], axis=2)
        np.testing.assert_allclose(np.asarray(zeta.shell)[:, :self.logical], shell, atol=1e-13)

    def check_file(self, file):
        with h5py.File(file, "r") as f:
            np.testing.assert_allclose(f["zeta_q_G"][...], self.zeta, atol=1e-13)
            assert bool(f["isdf_header/zeta_is_done"][()]) and int(f["lorrax_io_committed"][0]) == 1
            assert f["isdf_header/fit_provenance"][()] == b'{"case": 5}'


CASES = [(1, 1, False), (2, 1, False), (2, 1, True), (2, 5, True), (2, 5, False)]


@pytest.mark.parametrize("side,Q,packed", CASES)
def test_v_does_not_depend_on_where_zeta_comes_from(tmp_path, side, Q, packed):
    from isdf.zeta_mubatch import ZetaG
    case, file = _Case(_mesh(side), Q=Q, packed=packed), tmp_path / "zeta.h5"
    # solved on the device and forgotten
    plain = case.live(tmp_path)
    case.check_v(plain, plain.contract_v(case.v, keep=case.keep, consume_fit_factor=True))
    assert not plain.holds_zeta
    # the pass that leaves ζ in the host store, with the file behind it
    held = case.live(tmp_path, file=file)
    case.check_v(held, held.contract_v(case.v, keep=case.keep, consume_fit_factor=True))
    assert held.holds_zeta and held.L_q is None and held.writing
    # from the host copy, before the file is complete
    case.check_v(held, held.contract_v(case.v, keep=case.keep))
    held.finish_file()
    assert held.pending_file is None and not held.writing
    case.check_file(file)
    # from the file, on this mesh and on another
    for other in {side, 3 - side}:
        mesh = _mesh(other)
        read = ZetaG.from_file(
            str(file), mesh=mesh, mu_basis=(basis := _basis(mesh, case.logical, packed)),
            mu_pad=basis.n_packed, n_rmu=case.logical, ngk_per_q=case.ngk, g_tile=6,
            gvec_components=case.gvec)
        assert read.holds_zeta and read.in_file
        case.check_v(read, read.contract_v(case.v, keep=case.keep), on=mesh)
        read.close()
    held.close()


@pytest.mark.parametrize("side,Q,packed", CASES[1:])       # one rank alone would need the MPI library
def test_a_store_on_scratch_disk_writes_the_same_file_in_the_pass(tmp_path, side, Q, packed):
    case, file = _Case(_mesh(side), Q=Q, packed=packed), tmp_path / "zeta.h5"
    zeta = case.live(tmp_path, placement="disk", file=file)
    assert not zeta.can_hold_zeta
    case.check_v(zeta, zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True))
    assert not zeta.holds_zeta and not zeta.writing and zeta.pending_file is None
    case.check_file(file)
    zeta.close()


@pytest.mark.parametrize("side,Q,packed", CASES[1:])
def test_where_direct_writes_are_not_allowed_the_held_zeta_goes_through_mpi_io(
        tmp_path, monkeypatch, side, Q, packed):
    """From 256 ranks on one shared file: tile by tile from the store, and waited for."""
    from file_io.slab_io import SlabIO
    monkeypatch.setattr(SlabIO, "open_row_stream", classmethod(lambda *_a, **_k: None))
    case, file = _Case(_mesh(side), Q=Q, packed=packed), tmp_path / "zeta.h5"
    zeta = case.live(tmp_path, file=file)
    case.check_v(zeta, zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True))
    assert zeta.holds_zeta and not zeta.writing and zeta.pending_file is None
    case.check_file(file)
    zeta.close()


def test_keep_zeta_needs_no_file_and_spares_the_factor(tmp_path):
    case = _Case(_mesh(2), Q=3)
    zeta = case.live(tmp_path)
    zeta.keep_zeta = True
    case.check_v(zeta, zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=False))
    assert not zeta.holds_zeta, "a pass that must leave the factor leaves Z as well"
    case.check_v(zeta, zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True))
    assert zeta.holds_zeta and zeta.L_q is None and not zeta.writing
    zeta.close()


@pytest.mark.parametrize("side,Q,packed", CASES)
def test_readers_get_the_same_rows_whole_and_in_parts(tmp_path, monkeypatch, side, Q, packed):
    from gw import band_tail
    case, file = _Case(_mesh(side), Q=Q, packed=packed), tmp_path / "zeta.h5"
    zeta = case.live(tmp_path, file=file)
    solved_again = [np.asarray(zeta.materialize_1q_zeta(q)) for q in range(Q)]
    zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True)
    zeta.finish_file()
    header = SimpleNamespace(gvec_components=case.gvec, ngk_per_q=case.ngk, n_rmu=case.logical)

    class _Header:
        def __enter__(self):
            return header

        def __exit__(self, *_):
            return False
    monkeypatch.setattr("gw.hl_ppm._open_hl_zeta_reader", lambda src, **_k: (
        (_Header(), False) if isinstance(src, str) else (_live(src), True)))
    from contextlib import nullcontext as _live
    n_loc, P_ = case.basis.n_packed // side ** 2, side ** 2
    for source in (zeta, str(file)):
        read, _, ngk, close = band_tail._zeta_reader(
            source, SimpleNamespace(mu_basis=case.basis), case.mesh)
        assert read.takes_parts and np.array_equal(ngk, case.ngk)
        for q in range(Q):
            np.testing.assert_allclose(np.asarray(read(q))[0], case.zeta_packed[q], atol=1e-13)
            np.testing.assert_allclose(np.asarray(read(q)), solved_again[q], atol=1e-13)
            for rows in (None, 1, 2):
                got, shapes = np.full((P_, n_loc, case.ng), np.nan + 0j), set()

                def take(part, first):
                    assert part.sharding.spec == P(None, ("x", "y"), None)
                    m = part.shape[1] // P_
                    shapes.add(part.shape)
                    got[:, first:first + m] = np.asarray(part).reshape(P_, m, case.ng)
                    part.delete()
                assert read(q, take=take, rows=rows) is None
                np.testing.assert_allclose(got.reshape(-1, case.ng), case.zeta_packed[q], atol=1e-13)
                assert len(shapes) == 1, "one compiled program for every part"
        close()
    host = zeta.materialize_1q_zeta(Q - 1, to_host=True)
    np.testing.assert_allclose(
        np.concatenate([host[d] for d in case.mesh.devices.flat]),
        case.zeta_packed[Q - 1][:, :case.ngk[Q - 1]], atol=1e-13)
    zeta.close()


@pytest.mark.parametrize("side,packed", [(1, False), (2, False), (2, True)])
def test_functions_real_in_r_are_summed_in_real_arithmetic(tmp_path, side, packed):
    """At one q = 0 the real h = Re zeta + Im zeta gives V; what does not qualify takes the complex
    sum, and V is right either way."""
    make = lambda **kw: _Case(_mesh(side), Q=1, packed=packed, real=True, **kw)
    run = lambda zeta, v, case: zeta.contract_v(v, keep=case.keep, consume_fit_factor=True)
    case, file = make(), tmp_path / "zeta.h5"
    plain = case.live(tmp_path)
    assert plain.L_q.dtype == np.float64
    case.check_v(plain, run(plain, case.v, case))
    assert plain._last_sums_real and not plain._last_used_2gemm
    held = case.live(tmp_path, file=file)
    case.check_v(held, run(held, case.v, case))
    assert held._last_sums_real and held.holds_zeta
    held.finish_file()
    case.check_file(file)
    case.check_v(held, held.contract_v(case.v, keep=case.keep))       # from the host copy
    assert held._last_sums_real
    # a weight that is not even in G
    uneven = case.v * np.linspace(1.0, 2.0, case.ng)
    case.check_v(held, held.contract_v(uneven, keep=case.keep), case.literal_v(uneven))
    assert not held._last_sums_real
    held.close()
    # functions that are not real: Z by 1e-9, and zeta from a file by 1e-5
    skewed = make(skew=1e-9j)
    zeta = skewed.live(tmp_path)
    skewed.check_v(zeta, run(zeta, skewed.v, skewed))
    assert not zeta._last_sums_real
    from isdf.zeta_mubatch import ZetaG
    skewed, other = make(skew=1e-5j), tmp_path / "skewed.h5"
    zeta = skewed.live(tmp_path, file=other)
    run(zeta, skewed.v, skewed)
    zeta.close()
    for this, path, real in ((case, file, True), (skewed, other, False)):
        read = ZetaG.from_file(
            str(path), mesh=this.mesh, mu_basis=this.basis, mu_pad=this.basis.n_packed,
            n_rmu=this.logical, ngk_per_q=this.ngk, gvec_components=this.gvec, g_tile=6)
        this.check_v(read, read.contract_v(this.v, keep=this.keep))
        assert read._last_sums_real is real
        read.close()
    # a G list with an open end
    zeta = case.live(tmp_path)
    zeta.gvec_components = zeta.gvec_components.copy()
    zeta.gvec_components[0, 2, np.argmax(case.gvec[0, 2])] += 1
    case.check_v(zeta, run(zeta, case.v, case))
    assert not zeta._last_sums_real


@pytest.mark.parametrize("side", [1, 2])
def test_the_charge_factor_is_real_where_c_is(side):
    from isdf.core import factor_c_q
    mesh, n = _mesh(side), 12
    rng = np.random.default_rng(3)
    a = rng.normal(size=(1, n, n))
    face = NamedSharding(mesh, P(None, "x", "y"))
    for c, real in ((a @ a.swapaxes(1, 2), True),
                    ((a + 0.1j * rng.normal(size=a.shape)), False)):
        c = c.astype(complex) if real else c @ c.conj().swapaxes(1, 2)
        got = {}
        for ok in (False, True):
            B = factor_c_q(jax.device_put(c, face), mesh, n_rmu_logical=n, zeta_rcond=1e-10,
                           consume=True, real_ok=ok)
            assert B.dtype == (np.float64 if (ok and real) else np.complex128)
            got[ok] = np.asarray(B) @ np.asarray(B).conj().swapaxes(1, 2)
        np.testing.assert_allclose(got[True], np.linalg.inv(c), rtol=1e-8)
        np.testing.assert_allclose(got[True], got[False], atol=1e-10 * abs(got[False]).max())


def test_a_truncated_fit_or_failed_metadata_does_not_authenticate_the_file(tmp_path, monkeypatch):
    from file_io import isdf_header
    case = _Case(_mesh(2))
    done = lambda path: bool(h5py.File(path, "r")["isdf_header/zeta_is_done"][()])
    partial_file = tmp_path / "partial.h5"
    zeta = case.live(tmp_path, file=partial_file)
    zeta.pending_file["complete"] = False                 # a debug fit that skipped batches
    zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True)
    zeta.close()
    assert not done(partial_file)

    def broken(*_a):
        raise OSError("synthetic metadata failure")
    monkeypatch.setattr(isdf_header, "mark_zeta_done", broken)
    zeta = case.live(tmp_path, file=tmp_path / "zeta.h5")
    zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True)
    with pytest.raises((OSError, RuntimeError), match="synthetic metadata failure"):
        zeta.finish_file()
    assert zeta.pending_file is not None and not done(tmp_path / "zeta.h5")
    zeta.close()


def test_a_failed_run_leaves_the_file_incomplete(tmp_path):
    case, file = _Case(_mesh(2)), tmp_path / "zeta.h5"
    zeta = case.live(tmp_path, file=file)
    zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True)
    zeta.close(error=RuntimeError("a later stage failed"))
    with h5py.File(file, "r") as f:
        assert not bool(f["isdf_header/zeta_is_done"][()]) and "fit_provenance" not in f["isdf_header"]
        assert int(f["lorrax_io_committed"][0]) == 0


# ---------------------------------------------------------------------------
# The rows' way to and from the file
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("n_col", [700, 256, 33000])
def test_row_stream_moves_scattered_blocks_both_ways(tmp_path, monkeypatch, direct, n_col):
    """Blocks that begin and end anywhere, pieces above and below a row, with and without direct I/O."""
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import SlabIO
    monkeypatch.setattr(contig, "_DEFAULT_STRIPE_BYTES", 64 << 10)
    monkeypatch.setattr(contig, "_ROW_DIRECT_MIN_BYTES", 4096)
    if not direct:
        monkeypatch.delattr(contig.os, "O_DIRECT", raising=False)
    mesh, n_rows, path = _mesh(1), 90, str(tmp_path / "rows.h5")
    data = np.random.default_rng(1).normal(size=(3, n_rows // 3, n_col)) + 1j
    flat = data.reshape(n_rows, n_col)
    runs = [("a", 41, 49), ("b", 0, 1), ("c", 1, 23), ("d", 24, 17)]     # all 90 rows, out of order
    at = {tag: row0 for tag, row0, _ in runs}
    _new_file(path)
    with SlabIO.open_row_stream(path, "d", mesh=mesh, shape=data.shape) as out:
        def fill(tag, r0, r1, rows):
            rows[...] = flat[at[tag] + r0:at[tag] + r1]
        out.wait(out.submit(runs, fill))
    assert out.nbytes == data.nbytes and out.seconds > 0
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["d"][...], data)
    back = np.zeros_like(flat)
    with SlabIO.open_row_stream(path, "d", mesh=mesh) as stream:
        def take(tag, r0, r1, rows):
            back[at[tag] + r0:at[tag] + r1] = rows
        for run in runs:                                   # several requests on one stream
            stream.wait(stream.submit([run], take))
    np.testing.assert_array_equal(back, flat)


def test_row_stream_error_reaches_the_caller_and_the_file_stays_uncommitted(tmp_path):
    from file_io.slab_io import SlabIO
    mesh, path = _mesh(1), str(tmp_path / "rows.h5")
    _new_file(path)

    def broken(*_):
        raise ValueError("no such rows")
    stream = SlabIO.open_row_stream(path, "d", mesh=mesh, shape=(1, 4, 8))
    stream.submit([(0, 0, 4)], broken)
    with pytest.raises((ValueError, RuntimeError), match="no such rows"):
        stream.close()
    with h5py.File(path, "r") as f:
        assert int(f["lorrax_io_committed"][0]) == 0


def test_row_stream_declines_what_it_cannot_address(tmp_path):
    from file_io.slab_io import SlabIO
    mesh, path = _mesh(1), str(tmp_path / "chunked.h5")
    _new_file(path)
    with h5py.File(path, "a") as f:
        f.create_dataset("d", data=np.zeros((2, 4), complex), chunks=(1, 4))
    assert SlabIO.open_row_stream(path, "d", mesh=mesh) is None
    assert SlabIO.open_row_stream(path, "missing", mesh=mesh) is None


# ---------------------------------------------------------------------------
# Where ζ stays
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("in_file,free_gb,stays", [
    (False, 1.0, True),        # no file: the copy is all there is
    (True, 40.0, True), (True, 10.0, False)])
def test_the_copy_stays_only_beside_enough_free_memory(monkeypatch, in_file, free_gb, stays):
    from common import gpu_utils
    from gw import gw_init_vcoul
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: fraction * free_gb * 1e9)
    monkeypatch.setattr(gpu_utils, "get_host_memory_total_gb", lambda: 240.0)
    monkeypatch.setattr(gpu_utils, "_processes_on_this_node", lambda: 4)      # 60 GB each, 15 stay free
    assert gw_init_vcoul._zeta_copy_may_stay(SimpleNamespace(in_file=in_file)) is stays


def test_the_second_stage_of_the_tail_finds_the_file_of_a_live_source(tmp_path):
    from gw.band_tail import _file_backed_zeta_path
    case, file = _Case(_mesh(1)), tmp_path / "zeta.h5"
    zeta = case.live(tmp_path)
    zeta.keep_zeta = True
    zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True)
    assert zeta.holds_zeta and _file_backed_zeta_path(zeta, case.mesh) is None
    zeta.close()
    zeta = case.live(tmp_path, file=file)
    zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True)
    assert _file_backed_zeta_path(zeta, case.mesh) == str(file)
    zeta.close()
    case.check_file(file)


def test_a_reused_file_goes_to_host_memory_where_it_fits(tmp_path, monkeypatch):
    from common import gpu_utils
    from gw import gw_init_vcoul
    from isdf import zeta_mubatch
    header = SimpleNamespace(
        zeta_layout="G_flat", n_rmu=11, ngk_per_q=np.array([7]),
        gvec_components=np.zeros((1, 3, 7), np.int32))

    class _Loader:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return header

        def __exit__(self, *_):
            return False
    asked = []
    monkeypatch.setattr(gw_init_vcoul, "ZetaLoader", _Loader)
    monkeypatch.setattr(zeta_mubatch.ZetaG, "from_file", classmethod(
        lambda cls, path, **kw: asked.append((path, kw["mu_pad"], kw["g_tile"])) or None))
    gpu = SimpleNamespace(platform="gpu")
    mesh = SimpleNamespace(local_devices=[gpu], size=4, shape={"x": 2, "y": 2})
    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=12, lattice=(1, 1, 1)), fft_grid=(1, 1, 1))
    need = 16 * 12 * 7 / 4
    for share, tried in ((need / 0.8 * 1.01, True), (need / 0.8 * 0.99, False)):
        asked.clear()
        monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: fraction * share)
        assert gw_init_vcoul._zeta_file_in_host_memory("z.h5", meta, mesh) is None
        assert asked == ([("z.h5", 12, 8)] if tried else [])
    # Host and device memory are one on a CPU: the collective reader is used as before.
    mesh.local_devices = [SimpleNamespace(platform="cpu")]
    assert gw_init_vcoul._zeta_file_in_host_memory("z.h5", meta, mesh) is None and not asked


def test_p12_solved_store_uses_1q_host_v_on_return_host_spill_or_tight_room(tmp_path):
    """P1-2: holds_zeta=True must not disable 1-q host-staged V when return_host_spill=True
    or when tight live room cannot hold monolithic (Q, mu, mu) V on device."""
    from common import collectives
    from isdf.zeta_mubatch import _should_use_1q_host_v

    # 1. Policy unit checks for solved=True (no GPU B factor, but monolithic V + tile can overflow).
    assert _should_use_1q_host_v(
        False, 8 << 30, 2 << 30, 512 << 20, 4 << 30,
        Q=4, with_v=True, is_accel=True, solved=True,
    ) is True
    assert _should_use_1q_host_v(
        False, 2 << 30, 512 << 20, 256 << 20, 8 << 30,
        Q=4, with_v=True, is_accel=True, solved=True,
    ) is False
    assert _should_use_1q_host_v(
        False, 2 << 30, 512 << 20, 256 << 20, 8 << 30,
        Q=4, with_v=True, is_accel=False, force_1q_host_v=True, solved=True,
    ) is True

    # 2. Live execution on a solved host store (holds_zeta=True, L_q=None, Q=3) with return_host_spill=True.
    case = _Case(_mesh(2), Q=3, packed=True)
    zeta = case.live(tmp_path)
    zeta.keep_zeta = True
    case.check_v(zeta, zeta.contract_v(case.v, keep=case.keep, consume_fit_factor=True))
    assert zeta.holds_zeta and zeta.L_q is None

    v_spill = zeta.contract_v(case.v, keep=case.keep, return_host_spill=True)
    assert collectives.is_host_spill(v_spill)
    assert "1-q host-staged" in zeta.receipt
    v_dev = collectives.restore_any_host_spill(v_spill, consume=True)
    case.check_v(zeta, v_dev)
    zeta.close()

