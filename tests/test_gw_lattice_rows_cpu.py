"""The GW workflow on centroid rows of a lattice other than the FFT box.

The same points written as cells of the FFT box and as rows of a finer
invariant lattice give the same symmetry tables (orbit packing, k unfold,
q wedge), the same typed psi transport and the same route-G samples
``psi(r_mu) = sum_G c e^{2 pi i (k+G).x_mu}``; on a row off the box the
route-G operands are the stored Miller indices.  The end-to-end GW run on a
lattice file is a GPU leg (four ranks), not a unit check.
"""
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

BOX = (4, 6, 8)
REFINE = 3                       # lattice (12, 18, 24): every box cell is a row
TAU = np.array([0.5, 0.0, 0.5])  # inversion about tau/2: r -> -r + tau


def _system():
    """WFN-shaped stub: 4x1x1 k grid, {E, I} with a fractional translation."""
    grid = np.asarray([4, 1, 1])
    coords = np.indices(tuple(grid)).reshape(3, -1).T
    reps = np.asarray(sorted({min(tuple(k), tuple((-k) % grid)) for k in coords}))
    matrices = np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)])
    return SimpleNamespace(
        kgrid=grid, shift=np.zeros(3), kpoints=reps / grid, nkpts=len(reps),
        ntran=2, sym_matrices=matrices,
        translations=2.0 * np.pi * np.stack([np.zeros(3), TAU]),
        trs_holds=True, avec=np.eye(3), bvec=np.eye(3), nspinor=1)


def _spheres(kfrac, cutoff=1.7):
    """Plane-wave spheres ``|k + G|^2 <= cutoff`` (unit metric), padded."""
    cube = np.stack(np.meshgrid(*(np.arange(-1, 2),) * 3, indexing="ij"), -1).reshape(-1, 3)
    sets = [cube[np.sum((k[None, :] + cube) ** 2, axis=1) <= cutoff] for k in kfrac]
    width = max(len(s) for s in sets)
    gvecs = np.zeros((len(sets), width, 3), np.int64)
    for i, s in enumerate(sets):
        gvecs[i, :len(s)] = s
    return gvecs, np.asarray([len(s) for s in sets]), width


def test_same_points_on_box_and_lattice_give_the_same_gw_tables_and_samples():
    import jax
    from jax.sharding import Mesh
    from symmetry_maps import SymMaps
    from common.centroid_basis import PackedCentroidBasis
    from common.gvec_fft_box import build_sphere_box_index
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.isdf_fitting import route_g_sample_operands
    from gw.qgrid_symmetry import resolve_qgrid_symmetry_tables
    from isdf.zeta_mubatch import typed_child_G_tables

    jax.config.update("jax_enable_x64", True)
    if len(jax.devices()) < 4:
        pytest.skip("requires four virtual CPU devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    wfn = _system()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(wfn)

    # An orbit-closed set of box cells and the same points on the lattice.
    box = np.asarray(BOX)
    rng = np.random.default_rng(7)
    reps = np.stack([rng.integers(0, n, 9) for n in BOX], axis=1)
    images = (-reps + np.rint(box * TAU).astype(np.int64)) % box
    cells = np.unique(np.concatenate([reps, images]), axis=0).astype(np.int32)
    lattice = tuple(int(n) * REFINE for n in BOX)
    rows = cells * REFINE

    kfull = np.stack(np.unravel_index(np.arange(4), (4, 1, 1)), 1) / np.asarray((4, 1, 1))
    gpar, ngk_par, w_par = _spheres(wfn.kpoints)
    gch, ngk_ch, _ = _spheres(kfull)
    sphere_par = build_sphere_box_index(gpar, BOX, w_par, ngk_valid=ngk_par)

    got = {}
    for name, r, grid in (("box", cells, BOX), ("lattice", rows, lattice)):
        basis = PackedCentroidBasis.build(r, sym, grid, mesh)
        plan = build_centroid_k_unfold_plan(sym, r, grid, mesh, nspinor=1,
                                            parent_k_frac=wfn.kpoints, layout=basis.layout)
        wedge = resolve_qgrid_symmetry_tables(sym=sym, centroid_indices=r,
                                              lattice=grid, context="unit test")
        assert basis.lattice == grid and tuple(plan.lattice) == grid
        typed = typed_child_G_tables(plan, fft_grid=BOX, lattice=plan.lattice,
                                     sphere_par=sphere_par, gvec_child=gch,
                                     ngk_child=ngk_ch, k_child=kfull)
        g3, x = route_g_sample_operands(sphere_par, BOX, r, plan.lattice)
        got[name] = dict(
            packed=np.asarray(basis.layout.axis.packed_to_canonical),
            perm=plan.sym_perm, wraps=plan.L_table, use_ibz=wedge.use_ibz,
            q_tables=wedge.tables(), typed=typed, g3=g3, x=x)
    a, b = got["box"], got["lattice"]
    assert a["use_ibz"] and b["use_ibz"]
    for key in ("packed", "perm", "wraps"):
        assert np.array_equal(a[key], b[key]), key
    for u, v in zip(a["q_tables"], b["q_tables"]):
        assert np.array_equal(u, v)
    for u, v in zip(a["typed"], b["typed"]):
        assert np.array_equal(u, v)                     # same snapped translation
    assert np.array_equal(a["x"], b["x"])               # n/N == 3n/3N exactly

    # Route-G samples: box residues at box cells, Miller indices on the lattice.
    live = np.arange(w_par)[None, :] < ngk_par[:, None]
    assert np.array_equal(b["g3"][live], gpar[live]) and not np.any(b["g3"][~live])
    phase = lambda g3, x: np.exp(2j * np.pi * np.einsum(
        "kgd,md->kgm", wfn.kpoints[:, None, :] + g3, x))
    assert np.max(np.abs(phase(a["g3"], a["x"]) - phase(b["g3"], b["x"]))[live]) < 1e-12

    # A row that is no box cell: the operands are the stored G and rows / M.
    off = np.asarray([[1, 2, 5]])
    g3, x = route_g_sample_operands(sphere_par, BOX, off, lattice)
    assert np.array_equal(x, off / np.asarray(lattice, np.float64))
    assert np.array_equal(g3[live], gpar[live])
    # A slot on the Nyquist plane (G_x = +2 of n_x = 4) has two Miller indices
    # that agree only at box cells: refused off the box, kept on it.
    nyquist = build_sphere_box_index(np.array([[[2, 0, 0]]]), BOX, 1, ngk_valid=[1])
    route_g_sample_operands(nyquist, BOX, cells, BOX)
    with pytest.raises(ValueError, match="GATE centroid_lattice_nyquist"):
        route_g_sample_operands(nyquist, BOX, rows, lattice)
