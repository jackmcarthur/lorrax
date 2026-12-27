"""``gw.band_tail_crystal`` and ``gw.band_tail_orbitals``: what is split over the ranks.

Atoms and orbitals are cut into equal shares.  The shares must add up to the whole, and
all of them must have one shape: ranks that ran different programs would wait for each
other forever (GaAs on four GPUs did, when the shapes followed the species).
"""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gw import band_tail_moments as btm                          # noqa: E402
from gw.band_tail_crystal import _ProjectorRows, _Share           # noqa: E402
from gw.band_tail_orbitals import load_orbital_blocks              # noqa: E402

FIXTURES = Path(__file__).parents[1] / "hsuite"


@pytest.mark.parametrize("nspinor", [1, 2])
def test_projectors_atom_by_atom_give_the_whole_nonlocal_potential(tmp_path, nspinor):
    """Two species with different numbers of projectors, one atom at a time."""
    from psp.pseudos import load_pseudopotentials
    from psp.vnl_ops import build_dense_E_super, build_vnl_kdata_from_kvec, build_vnl_setup
    for name in ("fixture/H.upf", "fixture_na/Na.upf"):
        shutil.copy(FIXTURES / name, tmp_path)
    a, e_max = 5.0, 16.0
    wfn = SimpleNamespace(
        spinorbit=None if nspinor == 1 else False, nspinor=nspinor, blat=2 * np.pi / a,
        bvec=np.eye(3), cell_volume=a**3, ecutwfc=e_max / 4, atom_types=np.array([1, 11, 1]),
        atom_crys=np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.3, 0.9, 0.8]]))
    setup = build_vnl_setup(wfn, pseudos=load_pseudopotentials(str(tmp_path)), nspinor=nspinor,
                            q_max=1.02 * np.sqrt(e_max), derivatives=False, print_fn=lambda _: None)
    rows = _ProjectorRows.of(setup, (8, 8, 8), 2 * np.pi / a * np.eye(3), e_max)
    count = np.bincount(rows.owner)
    assert len(count) == 3 and len(set(count)) == 2 and rows.n_beta == count.max()
    parts = [rows.atom(n) for n in (0, 1, 2, None)]
    assert len({(z.shape, e.shape) for z, e in parts}) == 1
    assert not np.any(np.asarray(parts[3][0])) and not np.any(parts[3][1])
    got = sum(np.einsum("xg,stxy,yh->sgth", np.conj(z), e, z) for z, e in parts)
    z = np.asarray(build_vnl_kdata_from_kvec(np.zeros(3), rows.g, setup).Z) * rows.ramp
    want = np.einsum("xg,stxy,yh->sgth", np.conj(z), np.asarray(build_dense_E_super(setup)), z)
    np.testing.assert_allclose(got, want, atol=1e-12 * np.abs(want).max())


def test_shares_cover_every_atom_once(monkeypatch):
    import common.collectives as collectives
    for n_atoms, ranks in ((5, 4), (8, 4), (3, 4)):
        found, sizes = [], set()
        for r in range(ranks):
            monkeypatch.setattr(collectives, "process_rank", lambda r=r: r)
            own = _Share.of(n_atoms, SimpleNamespace(size=ranks)).own
            sizes.add(len(own))
            found += [a for a in own if a is not None]
        assert found == list(range(n_atoms)) and len(sizes) == 1


class _Wfn:
    """Random orbitals on two k points in the loader's interface."""

    def __init__(self, n_k=2, n_b=7, ns=2, n=8, seed=0):
        rng = np.random.default_rng(seed)
        self.nspinor, self.grid = ns, (n,) * 3
        self.k = np.array([[0.0, 0.0, 0.0], [0.25, -0.5, 0.125]])[:n_k]
        cells = np.stack([rng.permutation(n**3)[:40] for _ in range(n_k)])
        cells[1, 37:] = n**3 + np.arange(3)                        # pads outside the box
        self.cells = cells
        c = rng.standard_normal((n_k, n_b, ns, 40)) + 1j * rng.standard_normal((n_k, n_b, ns, 40))
        c[1, ..., 37:] = 0.0
        self.c = c / np.sqrt((np.abs(c) ** 2).sum((-1, -2), keepdims=True))

    def kvecs(self, k):
        return self.k

    def box_index(self, k):
        return self.cells

    def load_process_local(self, *, bands, k, as_numpy):
        return self.c[np.asarray(k), slice(*bands)]


@pytest.mark.parametrize("width", [2, 3, 7])
def test_orbital_blocks_add_up(cpu_mesh_1x1, width):
    """Density, tables, values on the atoms and single states, whatever the block width."""
    from runtime.tiles import TILE_BYTES
    wfn, rng = _Wfn(), np.random.default_rng(1)
    n_r, volume = 8**3, 130.0
    energy, occupation = np.sort(rng.uniform(-1, 2, (2, 7)), axis=1), rng.uniform(0, 1, (2, 7))
    window = rng.uniform(0, 1, (2, 7))
    blocks = load_orbital_blocks(wfn, energy, mesh=cpu_mesh_1x1, grid=wfn.grid,
                                 per_orbital_bytes=TILE_BYTES / width)
    assert blocks.width == width
    np.testing.assert_array_equal(blocks.from_slots(blocks.per_slot(energy)), energy)
    cart = 2 * np.pi / 5.0 * np.eye(3)
    n_at, n_s, n_beta = 2, 9, 3
    index = np.stack([rng.permutation(n_r)[:n_s] for _ in range(n_at)]).astype(np.int32)
    coupling = rng.standard_normal((n_at, 1, 1, n_beta, n_beta)) * np.eye(2)[None, :, :, None, None]
    ham = btm.Hamiltonian(
        jnp.asarray(btm.box_momenta(wfn.grid, cart)), jnp.asarray(cart),
        jnp.asarray(rng.standard_normal(wfn.grid)),
        btm.Projectors(*(jnp.asarray(x) for x in (
            index, rng.uniform(size=(n_at, n_s, 3)), rng.standard_normal((n_at, n_beta, n_s)),
            coupling + np.swapaxes(coupling, -1, -2) + 0j,
            btm.cover_table(index, [n_s, n_s], n_r)))))
    g = [btm.orbital_functions(jnp.asarray(wfn.c[k]), jnp.asarray(wfn.cells[k]),
                               jnp.asarray(wfn.k[k]), jnp.asarray(energy[k]), ham) for k in range(2)]
    rho = sum(np.einsum("n,nsr->r", occupation[k], np.abs(np.asarray(g[k][0])) ** 2)
              for k in range(2)) / (2 * volume)
    np.testing.assert_allclose(blocks.density(occupation, volume, 1.0).ravel(), rho, rtol=1e-12)

    theta, spill, u = blocks.tables([occupation, window], ham, n_at_padded=n_at)
    want, left = jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros(2)
    for k in range(2):
        want, left = btm.add_tables(want, left, g[k], jnp.asarray(
            np.stack([occupation[k], window[k]]) / 2))
    np.testing.assert_allclose(np.asarray(theta), np.asarray(want), atol=1e-10)
    np.testing.assert_allclose(spill, np.asarray(left), rtol=1e-10)
    for slot, (k, b) in enumerate(zip(blocks.k_of, blocks.band_of)):
        if b >= 0:
            parts = np.stack([np.asarray(g[k][0])[b], np.asarray(btm.remainder(g[k]))[b]])
            np.testing.assert_allclose(u[:, :, slot], np.moveaxis(parts[..., index], 2, 0),
                                       atol=1e-10)
        else:
            assert not np.any(u[:, :, slot])

    pull = jnp.asarray(rng.standard_normal((2, btm.N_LEFT, btm.N_ORB, n_r)))
    values = blocks.values(pull, ham)
    np.testing.assert_allclose(
        values, np.stack([np.asarray(btm.table_values(pull, g[k])) for k in range(2)], axis=1),
        rtol=1e-9)
    # The transpose of the tables: <pull, theta> = sum of the weighted single values.
    np.testing.assert_allclose(float(jnp.sum(pull[0] * theta[0])),
                               np.sum(values[0] * occupation) / 2, rtol=1e-9)


# ---------------------------------------------------------------------------
# A metal
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sodium():
    """Na, 3^3 k points, 14 bands, 9 electrons with smeared occupations."""
    from wfn_loader import WfnLoader
    wfn = WfnLoader(str(FIXTURES / "fixture_na" / "WFN.h5"), backend="eager")
    scf = np.asarray(wfn.physical_density_occupations(k="full_bz"))
    rows = np.asarray(wfn.symmetry().irr_idx_k)
    return wfn, np.asarray(wfn.energies)[0][rows], scf


def test_levels_of_a_metal(sodium, monkeypatch, caplog):
    """The response has the occupations of the run, the density those of the DFT run."""
    from gw import _bank_quadrature
    from gw.band_tail_crystal import read_levels
    wfn, energy, scf = sodium
    energy = energy + 1.0 * (np.arange(energy.shape[1]) == energy.shape[1] - 1)   # edge above 15 eV
    f = np.where(scf > 0.5, 1.0, scf)                               # another smearing
    f = np.where(f < 1e-12, 0.0, f)
    monkeypatch.setattr(_bank_quadrature, "response_weights", lambda *_: (
        energy, f, 1.0 - f, 0.0, dict(band_start=0, band_stop=energy.shape[1])))
    meta = SimpleNamespace(b_id_4_sigma_user=energy.shape[1])
    levels = read_levels(None, wfn, meta, n_external=0)
    n = levels.energy.shape[1]
    np.testing.assert_array_equal(levels.occupation, f[:, :n])
    np.testing.assert_array_equal(levels.scf_occupation[:, :scf.shape[1]], scf)
    assert 2.0 * levels.scf_occupation.sum() / len(scf) == pytest.approx(wfn.num_electrons)
    assert levels.top_ry == energy[f > 1e-3].max() and levels.edge_ry > 15.0 / 13.6057
    # States with Sigma in the upper half of the way to the first omitted band are named.
    with caplog.at_level("WARNING"):
        for n_external in (6, energy.shape[1] - 1):
            caplog.clear()
            read_levels(None, wfn, meta, n_external=n_external)
            reach = bool(energy[:, n_external - 1].max() - levels.top_ry > 0.5 * levels.edge_ry)
            assert [r.lorrax["id"] for r in caplog.records] == ["sigma_band_tail_high_states"] * reach
    assert reach
    with pytest.raises(ValueError, match="GATE w_band_tail_bands: got: .* bands with electrons"):
        monkeypatch.setattr(_bank_quadrature, "response_weights", lambda *_: (
            energy[:, :9] + 2.0 * (np.arange(9) == 8), f[:, :9] * (np.arange(9) < 6), f[:, :9], 0.0,
            dict(band_start=0, band_stop=9)))
        read_levels(None, wfn, SimpleNamespace(b_id_4_sigma_user=9), n_external=0)


def test_a_metal_is_rebuilt_from_the_density_of_its_dft_run(sodium, cpu_mesh_1x1):
    """``<H - eps>`` vanishes with the smeared density and not with one electron too many."""
    pytest.importorskip("jax_xc")
    from gw.band_tail_crystal import Levels, build_crystal
    wfn, energy, scf = sodium
    meta = SimpleNamespace(sys_dim=3, fft_grid=tuple(int(n) for n in wfn.fft_grid))
    config = SimpleNamespace(input_dir=str(FIXTURES / "fixture_na"),
                             _pseudo_dir=str(FIXTURES / "fixture_na"))
    n, residual = scf.shape[1], []
    for density in (scf, (np.arange(n) < 5) * np.ones_like(scf)):
        levels = Levels(energy, energy[:, :n], scf, density, None, float(energy[scf > 1e-3].max()),
                        3.0, energy.shape[1], energy.shape[1], 3.0)
        receipt = dict(seconds={})
        build_crystal(wfn, meta, config, levels, mesh_xy=cpu_mesh_1x1, receipt=receipt)
        residual.append(abs(receipt["hamiltonian_residual_ry"]))
    assert residual[0] < 5e-4 and residual[1] > 5.0 * residual[0], residual
