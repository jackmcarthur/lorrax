"""ψ at centroid rows of a lattice other than the FFT box.

The face kernel of ``load_parent_psi_G`` against the explicit sum
``ψ(u) = Σ_G c(G) e^{2πi (k+G)·u} / √N_r`` over the true signed G list, at
points that are not box cells; the same points named on two lattices; and the
phase tile against the box-residue formula it replaces, bit for bit.
"""
from types import SimpleNamespace

import numpy as np
import pytest


def test_faces_at_lattice_rows_match_the_explicit_sum(monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from common import psi_G_store as G
    from common.gvec_fft_box import lattice_phase_tile
    from common.gvec_fft_box import box_cells_to_miller
    from lxkit import memory

    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < 4:
        pytest.skip('needs four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    monkeypatch.setattr(memory, '_RUN', dict(memory._RUN))
    memory.set_budget(1 << 28)

    grid, fine = (8, 6, 10), (483840, 483840, 483840)
    nk, nb, ns, n_mu = 2, 8, 2, 7
    rng = np.random.default_rng(20261203)
    # Signed Miller indices below Nyquist, a ragged count (27 of 105).
    miller = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-2, 3),
                                  np.arange(-1, 2), indexing='ij'), -1)
    miller = miller.reshape(-1, 3)[rng.permutation(105)[:27]]
    ng = miller.shape[0]
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    kvec = np.array([[0., 0., 0.], [.25, .5, -.125]])
    coef = rng.normal(size=(nk, nb, ns, ng)) + 1j * rng.normal(size=(nk, nb, ns, ng))
    meta = SimpleNamespace(nspinor=ns, nk_tot=nk, fft_grid=grid,
                           b_id_4_user=nb, memory_per_device_gb=.1)

    class Loader:
        nbands, nkpts, nspinor, ngkmax = nb, nk, ns, ng

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kvec

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = bands
            shape = (nk, hi - lo, ns, ng)
            return jax.make_array_from_callback(
                shape, NamedSharding(mesh, sharding),
                lambda index: coef[:, lo:hi][index])

    def faces(rows, lattice):
        product = G.load_parent_psi_G(
            wfn=Loader(), mesh_xy=mesh, meta=meta, band_range=(0, nb),
            band_chunk=8, centroid_indices=rows, centroid_lattice=lattice,
            placement='none', print_fn=lambda *_a: None)
        y, x = (np.asarray(a) for a in product.faces)
        np.testing.assert_array_equal(x, y.conj().transpose(0, 3, 1, 2))
        return y[..., :rows.shape[0]]

    def explicit(rows, lattice):
        u = rows / np.asarray(lattice, np.float64)
        phase = np.exp(2j * np.pi * np.einsum(
            'kgd,md->kgm', kvec[:, None, :] + miller[None], u))
        return np.einsum('kbsg,kgm->kbsm', coef, phase) / np.sqrt(np.prod(grid))

    # Off the box: no row is a multiple of the box step.
    off = rng.integers(1, 483840, size=(n_mu, 3))
    assert np.all(off % (np.asarray(fine) // np.asarray(grid)) != 0)
    np.testing.assert_allclose(faces(off, fine), explicit(off, fine),
                               rtol=0, atol=1e-12)

    # Box cells, named on the box and on the fine lattice: one set of points.
    box_rows = np.stack(np.unravel_index(np.arange(n_mu) * 53, grid), axis=-1)
    on_box = faces(box_rows, grid)
    np.testing.assert_allclose(on_box, explicit(box_rows, grid), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        faces(box_rows * (np.asarray(fine) // np.asarray(grid)), fine), on_box,
        rtol=0, atol=1e-13)

    # On the box the tile is the box-residue formula it replaces, bit for bit.
    g_signed, live = box_cells_to_miller(jnp.asarray(cells), grid, xp=jnp)
    np.testing.assert_array_equal(np.asarray(g_signed), miller)
    n = jnp.asarray(grid, jnp.int32)
    r = jnp.asarray(box_rows, jnp.int32)
    g_box = jnp.stack(jnp.unravel_index(jnp.asarray(cells), grid), axis=-1)
    frac = jnp.sum(jnp.mod(g_box[:, None, :] * r[None, :, :], n).astype(jnp.float64)
                   / n.astype(jnp.float64), axis=-1)
    np.testing.assert_array_equal(
        np.asarray(lattice_phase_tile(g_signed, live, r, n)),
        np.asarray(jnp.exp(2j * jnp.pi * frac)))

    # Rows need exactly one lattice; a lattice whose residues leave int32 refuses.
    with pytest.raises(ValueError, match='exactly one lattice'):
        G.load_parent_psi_G(wfn=Loader(), mesh_xy=mesh, meta=meta, band_range=(0, nb),
                            band_chunk=8, centroid_indices=off, placement='none')
    with pytest.raises(ValueError, match='GATE centroid_lattice_int32'):
        faces(off, (2**30, 2**30, 2**30))
