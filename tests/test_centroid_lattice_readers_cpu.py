"""Readers of a centroid table on a lattice finer than the FFT box.

A box table re-expressed on a doubled lattice (rows x 2 on 2 x the FFT grid:
the same points) must give every ported reader what the box table gives: the
BSE parent unfold, the W-tile positions, the downfold's tables and stamps,
and the parent-table lookup of exciton bands.  The two tables differ only in
their digest (rows and lattice), which each reader checks against its own
restart.  GW then BSE on a lattice table end to end is a four-rank GPU leg.
"""
from types import SimpleNamespace
import os
import warnings

import h5py
import numpy as np
import pytest

from file_io.centroids import (count_centroid_rows, read_centroid_table,
                               rows_to_frac, write_centroid_file)
from file_io.wfn_basis import centroid_table_md5

SCALE = 2
HEADER = "LORRAX ISDF centroid coordinates (fractional crystal units)"


def _distinct_rows(box, n, seed):
    rng = np.random.default_rng(seed)
    flat = rng.choice(int(np.prod(box)), size=n, replace=False)
    return np.stack(np.unravel_index(flat, box), axis=1).astype(np.int64)


def _tables(tmp_path, rows, box):
    """The same points as a table of box cells and on the doubled lattice."""
    fine = tuple(SCALE * int(n) for n in box)
    a, b = str(tmp_path / "c_box.txt"), str(tmp_path / "c_fine.txt")
    write_centroid_file(a, rows, box, box, header=HEADER)
    write_centroid_file(b, rows * SCALE, fine, box, header=HEADER)
    return (("box", a, rows, tuple(box)), ("fine", b, rows * SCALE, fine))


def _stamped(path, rows, lattice, box, **datasets):
    with h5py.File(path, "w") as f:
        f.attrs["centroids_charge_md5"] = centroid_table_md5(rows, lattice, box)
        for name, value in datasets.items():
            f[name] = value
    return str(path)


def test_tile_positions_tables_and_stamps_agree_on_a_doubled_lattice(tmp_path):
    from bse.bse_densify import w_tile_centroid_frac
    from gw import downfold_run

    box = (12, 10, 18)
    rows = _distinct_rows(box, 40, 5)
    keep = np.array([7, 3, 31, 0, 12])
    wfn = SimpleNamespace(fft_grid=box)
    got = {}
    for name, path, r, lattice in _tables(tmp_path, rows, box):
        assert count_centroid_rows(path) == 40
        # W-tile positions (densifier, head phase, srlr rows): the parent tile
        # and a downfolded tile, each checked against its own receipt.
        full = _stamped(tmp_path / f"{name}.h5", r, lattice, box)
        child = _stamped(tmp_path / f"{name}_child.h5", r[keep], lattice, box)
        got[name] = (w_tile_centroid_frac(wfn, path, None, 40, restart_file=full),
                     w_tile_centroid_frac(wfn, path, keep, 5, restart_file=child))

        # The downfold's kept table: the parent's lattice, the digest of rows
        # and lattice stamped on the child bundle.
        out_dir = tmp_path / name
        out_dir.mkdir()
        out_file = str(out_dir / "restart.h5")
        h5py.File(out_file, "w").close()
        kept_path, parent_path = downfold_run._write_centroid_subset(
            None, keep, out_file, path, box, print_fn=None)
        assert parent_path == os.path.abspath(path)
        _, kept_rows, kept_lattice, _ = read_centroid_table(kept_path, box)
        assert kept_lattice == lattice and np.array_equal(kept_rows, r[keep])
        with h5py.File(out_file, "r") as f:
            assert f.attrs["centroids_charge_md5"] == centroid_table_md5(
                r[keep], lattice, box)
        got[name] += (rows_to_frac(kept_rows, kept_lattice),)

        # The downfold's parent-table search matches a table by its row
        # count, in either spelling.
        bundle = tmp_path / f"{name}_bundle"
        bundle.mkdir()
        beside = str(bundle / "centroids_frac_40_parent.txt")
        open(beside, "w").write(open(path).read())
        found, grid = downfold_run.resolve_parent_centroids(
            SimpleNamespace(parent_centroids_file=""), str(bundle / "restart.h5"),
            40, {}, str(bundle), print_fn=None)
        assert (found, grid) == (beside, None)

    # One set of points: (2n)/(2N) == n/N exactly in IEEE division.
    for a, b in zip(got["box"], got["fine"]):
        assert np.array_equal(a, b)
    assert np.array_equal(got["box"][0], rows / np.asarray(box, np.float64))

    # One row table on two lattices has two identities.
    fine_path = _tables(tmp_path, rows, box)[1][1]
    with pytest.raises(ValueError, match="GATE w_pair_centroids"):
        w_tile_centroid_frac(wfn, fine_path, None, 40,
                             restart_file=str(tmp_path / "box.h5"))
    # Without an FFT grid the downfold cannot write a lattice table's kept
    # rows (the writer must tell the lattice from the box): it says so.
    assert downfold_run._write_centroid_subset(
        None, keep, str(tmp_path / "box" / "restart.h5"), fine_path, None,
        print_fn=None) == ("", os.path.abspath(fine_path))


def test_zeta_readers_without_rows_open_on_the_table_lattice(tmp_path):
    """What the epsmat export and the V(Q) payload pass as the ζ file's
    centroid lattice: a box table (no line, or a line naming the box) reads
    as box cells, the doubled table as its lattice; a ζ fitted on the doubled
    table opens with it and is refused with the box table, by name."""
    from file_io.isdf_header import refuse_isdf_lattice, table_lattice
    box = (12, 10, 18)
    rows = _distinct_rows(box, 20, 7)
    (_, box_path, _, _), (_, fine_path, _, fine) = _tables(tmp_path, rows, box)
    declared = tmp_path / "declared_box.txt"
    declared.write_text("# centroid lattice: 12 10 18\n" + "".join(
        "%d/12 %d/10 %d/18\n" % tuple(r) for r in rows))
    assert table_lattice(box_path, box) is None and table_lattice(declared, box) is None
    assert table_lattice(fine_path, box) == fine
    refuse_isdf_lattice(fine, table_lattice(fine_path, box), "ζ of the doubled table")
    with pytest.raises(ValueError, match="GATE isdf_centroid_lattice"):
        refuse_isdf_lattice(fine, table_lattice(box_path, box), "ζ read with the box table")


def test_exciton_bands_finds_a_downfold_parent_table_on_a_lattice(tmp_path):
    from runtime.jax_support import JaxSupportError
    try:
        from bse.exciton_bands import resolve_isdf_basis
    except JaxSupportError:
        pytest.skip("bse.exciton_bands starts the runtime, which refuses this JAX")
    box = (12, 10, 18)
    rows = _distinct_rows(box, 40, 6)
    keep = np.array([7, 3, 31, 0, 12])
    for name, path, r, lattice in _tables(tmp_path, rows, box):
        provenance = _stamped(tmp_path / f"{name}_prov.h5", r[keep], lattice, box)
        with h5py.File(provenance, "a") as f:
            g = f.create_group("downfold_provenance")
            g.attrs["parent_mu"] = 40
            g.attrs["parent_centroids_file"] = path
            g["keep_idx"] = keep
        table, kept = resolve_isdf_basis(
            provenance, {"centroids_file": "absent.txt"}, str(tmp_path / "bse.in"),
            n_rmu_bundle=5)
        assert table == path and np.array_equal(kept, keep)


def test_bse_parent_unfold_is_bitwise_on_a_doubled_lattice(tmp_path, monkeypatch):
    """``restart_bundle.unfold_parent_faces`` on the same points written twice.

    The WFN, the deck and the band window are stubs; the centroid reader, the
    digest, the orbit packing, the typed k-unfold plan and the sharded unfold
    are the production ones, on four CPU devices.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from symmetry_maps import SymMaps
    import file_io.qp_wfn
    import wfn_loader
    from common.centroid_basis import PackedCentroidBasis
    from file_io import restart_bundle
    from file_io.centroids import load_centroid_basis
    from gw import gw_config, gw_init
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan

    jax.config.update("jax_enable_x64", True)
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs four virtual CPU devices")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))

    # 4x1x1 k grid, {E, I} with inversion about tau/2 (as test_gw_lattice_rows_cpu).
    box, tau = (4, 6, 8), np.array([0.5, 0.0, 0.5])
    grid = np.asarray([4, 1, 1])
    coords = np.indices(tuple(grid)).reshape(3, -1).T
    reps = np.asarray(sorted({min(tuple(k), tuple((-k) % grid)) for k in coords}))
    kfull = coords / grid
    system = SimpleNamespace(
        kgrid=grid, shift=np.zeros(3), kpoints=reps / grid, nkpts=len(reps), ntran=2,
        sym_matrices=np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)]),
        translations=2.0 * np.pi * np.stack([np.zeros(3), tau]), trs_holds=True,
        avec=np.eye(3), bvec=np.eye(3), nspinor=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(system)
    rng = np.random.default_rng(11)
    seed = np.stack([rng.integers(0, n, 7) for n in box], axis=1)
    images = (-seed + np.rint(np.asarray(box) * tau).astype(np.int64)) % np.asarray(box)
    cells = np.unique(np.concatenate([seed, images]), axis=0).astype(np.int64)

    wfn = SimpleNamespace(
        fft_grid=box, symmetry=lambda: sym,
        kvecs=lambda *, k: system.kpoints if k == "ibz" else kfull)
    paths = SimpleNamespace(wfn_file="WFN.h5", centroids_file=None, centroids_file_current=None)
    cfg = SimpleNamespace(paths=paths, with_band_request=lambda *a: cfg)
    monkeypatch.setattr(gw_config.LorraxConfig, "from_input_file",
                        classmethod(lambda cls, *a, **k: cfg))
    monkeypatch.setattr(wfn_loader, "WfnLoader", lambda *a, **k: wfn)
    monkeypatch.setattr(file_io.qp_wfn, "authenticate_restart_qp_state_source_for_wfn",
                        lambda **k: None)
    monkeypatch.setattr(gw_init, "prepare_band_metadata", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(restart_bundle, "assert_restart_window_matches", lambda *a, **k: None)
    monkeypatch.setattr(restart_bundle, "_require_current", lambda f: None)

    with jax.default_device(cpu[0]):
        tables = _tables(tmp_path, cells, box)
        basis = load_centroid_basis(tables[0][1], box, sym=sym)
        assert basis.orbit_closed
        packed = PackedCentroidBasis.build(basis.centroid_indices, sym, box, mesh)
        plan = build_centroid_k_unfold_plan(
            sym, basis.centroid_indices, box, mesh, nspinor=1,
            parent_k_frac=system.kpoints, layout=packed.layout)
        parents = np.asarray(plan.parent_full_rows)
        shape = (len(parents), 3, 1, int(packed.n_canonical))
        face = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        face[..., basis.n_rmu:] = 0.0
        out = {}
        for name, path, r, lattice in tables:
            paths.centroids_file = path
            restart = _stamped(tmp_path / f"{name}_restart.h5", r, lattice, box,
                               psi_parent_k_rows=parents)
            a = jax.device_put(face, NamedSharding(mesh, P(None, None, None, "x")))
            got, = restart_bundle.unfold_parent_faces((a,), restart, "deck.in", mesh)
            out[name] = np.asarray(got)
            # The other table's digest is another basis.
            other = tables[1 - [t[0] for t in tables].index(name)]
            paths.centroids_file = other[1]
            with pytest.raises(ValueError, match="centroid content does not match"):
                restart_bundle.unfold_parent_faces((a,), restart, "deck.in", mesh)
    assert out["box"].shape == (4,) + shape[1:]
    assert np.array_equal(out["box"], out["fine"])
    assert np.array_equal(out["box"][parents], face)        # parents are kept as read


def test_bsemat_gauge_map_on_box_cells_and_on_a_doubled_lattice(tmp_path, monkeypatch):
    """``bsemat_export.gauge_map`` recovers a known window unitary either way.

    LORRAX's ψ is the file's window states at the centroids rotated by a
    block-diagonal (valence, conduction) unitary per k; the file's states are
    sampled by GW's face kernel at rows / lattice.  The same points on the box
    and on the doubled lattice give the same unitary to rounding.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import wfn_loader
    from bse.bsemat_export import gauge_map
    from lxkit import memory

    jax.config.update("jax_enable_x64", True)
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs four virtual CPU devices")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)

    grid = (8, 6, 10)
    nk, nbf, ns, n_mu, nv, nc = 2, 12, 1, 20, 2, 2
    rng = np.random.default_rng(20261205)
    miller = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-2, 3),
                                  np.arange(-1, 2), indexing="ij"), -1).reshape(-1, 3)
    miller = miller[rng.permutation(len(miller))[:40]]
    ng = len(miller)
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    kvec = np.array([[0., 0., 0.], [.5, 0., 0.]])
    coef = rng.normal(size=(nk, nbf, ns, ng)) + 1j * rng.normal(size=(nk, nbf, ns, ng))
    el = np.sort(rng.normal(size=(nk, nbf)), axis=1)
    wfn_co = str(tmp_path / "WFN_co.h5")
    with h5py.File(wfn_co, "w") as f:
        f["mf_header/kpoints/el"] = el[None]

    class Loader:
        nbands, nkpts, nspinor, ngkmax = nbf, nk, ns, ng

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def ngk_valid(self, *, k):
            return np.full(nk, ng)

        def gvecs(self, *, k):
            return np.broadcast_to(miller, (nk, ng, 3)).copy()

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kvec

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = bands
            return jax.make_array_from_callback(
                (nk, hi - lo, ns, ng), NamedSharding(mesh, sharding),
                lambda index: coef[:, lo:hi][index])

    monkeypatch.setattr(wfn_loader, "WfnLoader", Loader)
    box_rows = _distinct_rows(grid, n_mu, 9)
    u = rng.normal(size=(nk, nbf, nbf)) + 1j * rng.normal(size=(nk, nbf, nbf))
    U_true = np.zeros((nk, nv + nc, nv + nc), complex)
    for lo, hi in ((0, nv), (nv, nv + nc)):
        U_true[:, lo:hi, lo:hi] = np.linalg.qr(u[:, lo:hi, lo:hi])[0]
    bands_abs = np.arange(4, 4 + nv + nc)
    frac = box_rows / np.asarray(grid, np.float64)
    phase = np.exp(2j * np.pi * np.einsum("kgd,md->kgm", kvec[:, None, :] + miller[None], frac))
    file_win = np.einsum("kbsg,kgm->kbsm", coef[:, bands_abs], phase)
    psi_lx = np.einsum("kmsr,kmn->knsr", file_win, U_true) / np.sqrt(np.prod(grid))
    with jax.default_device(cpu[0]):
        psi = jax.device_put(psi_lx, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
        got = {}
        for name, rows, lattice in (("box", box_rows, grid),
                                    ("fine", box_rows * SCALE, tuple(SCALE * n for n in grid))):
            U, fig = gauge_map(psi, wfn_co=wfn_co, k_rows=np.arange(nk), bands_abs=bands_abs,
                               centroid_rows=rows, centroid_lattice=lattice, fft_grid=grid,
                               nv=nv, enk_win=el[:, bands_abs], mesh_xy=mesh)
            got[name] = np.asarray(U)[:, :nv + nc, :nv + nc]
            assert fig["lsq_residual_max"] < 1e-10, fig
    np.testing.assert_allclose(got["box"], U_true, rtol=0, atol=1e-10)
    np.testing.assert_allclose(got["fine"], got["box"], rtol=0, atol=1e-12)


def _pin_in_process_solves(monkeypatch):
    """Pin the fit's ``distributed`` solves to routes one process can run.

    On a CPU mesh ``distributed`` is ScaLAPACK, which needs one JAX process per
    mesh device (and the host FFI library); this test's mesh is four virtual
    devices in one process.  ``solve_lu`` (the metric's nonnegative fit) takes
    ``native2d`` and ``eigh`` (the Loewdin step) takes ``auto``; neither
    changes what the doubled-lattice comparison compares.
    """
    import distrib_la
    import distrib_la.nonnegative as nonnegative

    def pinned(plan):
        def pick(op, mesh, **kw):
            if kw.get("backend") == "distributed":
                kw["backend"] = "native2d" if op == "solve_lu" else "auto"
            return plan(op, mesh, **kw)
        return pick

    monkeypatch.setattr(distrib_la, "plan", pinned(distrib_la.plan))
    monkeypatch.setattr(nonnegative, "plan", pinned(nonnegative.plan))


def test_htransform_basis_and_bands_on_a_doubled_lattice(monkeypatch):
    """The nodal htransform fit and its interpolated bands, box vs doubled.

    ``isdf.galerkin.fit_galerkin_basis`` samples the fitted window with GW's
    face kernel at rows / lattice; ``bse_setup.compute_wfns_fi`` interpolates
    off the coarse grid.  The centroids as the nodes, and box k-means-style
    nodes with the centroids as back-map targets: the same points on the box
    and on the doubled lattice give bitwise positions and the same basis and
    bands to rounding.  The basis artifact's digest keeps a box set's
    identity and separates the doubled one.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding
    from bandstructure.bse_setup import compute_wfns_fi
    from ffi.fft import xla_reference
    from isdf import galerkin
    from lxkit import memory

    jax.config.update("jax_enable_x64", True)
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs four virtual CPU devices")
    mesh = Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)
    _pin_in_process_solves(monkeypatch)

    grid, kgrid, nb, ns = (6, 6, 6), (2, 2, 2), 8, 1
    fine_grid = tuple(SCALE * n for n in grid)
    nk = int(np.prod(kgrid))
    kfull = np.indices(kgrid).reshape(3, -1).T / np.asarray(kgrid, np.float64)
    rng = np.random.default_rng(20261206)
    cube = np.stack(np.meshgrid(*(np.arange(-2, 3),) * 3, indexing="ij"), -1).reshape(-1, 3)
    miller = cube[np.sum(cube ** 2, axis=1) <= 5]
    ng = len(miller)
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    coef = rng.normal(size=(nk, nb, ns, ng)) + 1j * rng.normal(size=(nk, nb, ns, ng))
    energies = np.sort(rng.normal(size=(nk, nb)), axis=1)

    class Loader:
        nbands, nspinor, ngkmax = nb, ns, ng
        avec, alat = np.eye(3), 8.0

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kfull

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = bands
            return jax.make_array_from_callback(
                (nk, hi - lo, ns, ng), NamedSharding(mesh, sharding),
                lambda index: coef[:, lo:hi][index])

    sym = SimpleNamespace(sym_matrices=np.asarray([np.eye(3, dtype=int), -np.eye(3, dtype=int)]),
                          translations=np.zeros((2, 3)))
    meta = SimpleNamespace(nspinor=ns, mu_basis=None, fft_grid=grid, nk_tot=nk,
                           kgrid=kgrid, sys_dim=3, b_id_4_user=nb)

    def closed(n, seed):
        seeds = _distinct_rows(grid, n, seed)
        return np.unique(np.concatenate([seeds, (-seeds) % np.asarray(grid)]), axis=0)

    centroids, nodes = closed(14, 1), closed(12, 2)
    q = rng.random((5, 3)) - 0.5

    # The basis artifact's digest: a box set keeps the identity it had before
    # the lattice existed; the doubled lattice is another set of rows.
    import hashlib
    old = hashlib.sha256(np.asarray(centroids.shape, "<i8").tobytes()
                         + np.ascontiguousarray(centroids, "<i8").tobytes()).hexdigest()
    assert galerkin._basis_digest(centroids, grid, grid)[1] == old
    assert galerkin._basis_digest(centroids * SCALE, fine_grid, grid)[1] != old

    with jax.default_device(cpu[0]):
        # The nodal samples: integer residues (2Gn mod 2N)/2N == (Gn mod N)/N
        # and (2n)/(2N) == n/N, so the face kernel's phases, hence the
        # samples, are bitwise the same.
        sample = lambda rows, lattice: np.asarray(galerkin._sample(
            Loader(), meta, rows, lattice, False, mesh, (0, nb), 64))
        assert np.array_equal(sample(centroids, grid),
                              sample(centroids * SCALE, fine_grid))

    got = {}
    with jax.default_device(cpu[0]):
        for name, rows, lattice in (("box", centroids, grid),
                                    ("fine", centroids * SCALE, fine_grid)):
            for case, extra in (("centroid nodes", {}),
                                ("box nodes", dict(node_indices=nodes, node_lattice=grid))):
                basis = galerkin.fit_galerkin_basis(
                    Loader(), sym, meta, rows, mesh, (0, nb),
                    centroid_lattice=lattice, **extra)
                interp = basis.basis_at_nodes
                with xla_reference():
                    bands = compute_wfns_fi(
                        ctilde=basis.ctilde, B_at_mu=interp, enk_sigma=energies.T,
                        kgrid_co=kgrid, q_list=q, band_window_fi=(0, nb - 2),
                        mesh_xy=mesh)
                got[name, case] = dict(
                    ctilde=np.asarray(basis.ctilde), nodal=np.asarray(interp.nodal),
                    target=None if interp.target is None else np.asarray(interp.target),
                    node_frac=interp.node_frac, target_frac=interp.target_frac,
                    weights=np.asarray(basis.node_weights),
                    energies=np.asarray(bands.enk_full),
                    psi=np.asarray(bands.psi_rmu_Y))
    for case in ("centroid nodes", "box nodes"):
        a, b = got["box", case], got["fine", case]
        assert (a["target"] is None) == (case == "centroid nodes")
        for key in ("node_frac", "target_frac"):          # n/N == 2n/2N exactly
            assert np.array_equal(a[key], b[key]), (case, key)
        for key in ("ctilde", "nodal", "target", "weights", "psi"):
            if a[key] is not None:
                scale = max(np.abs(a[key]).max(), 1.0)
                assert np.abs(a[key] - b[key]).max() <= 1e-10 * scale, (case, key)
        assert np.abs(a["energies"] - b["energies"]).max() <= 1e-10, case
