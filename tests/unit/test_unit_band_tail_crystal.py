"""``gw.band_tail_crystal`` and ``gw.band_tail_orbitals``: what is split over the ranks.

Atoms and orbitals are cut into equal shares.  The shares must add up to the whole, and
all of them must have one shape: ranks that ran different programs would wait for each
other forever (GaAs on four GPUs did, when the shapes followed the species).
"""
import functools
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
def test_projectors_atom_by_atom_give_the_whole_nonlocal_potential(tmp_path, nspinor, monkeypatch, cpu_mesh_1x1):
    """Two species with different numbers of projectors, one atom at a time; their powers of H0 likewise."""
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

    import runtime.tiles as tiles
    from gw.band_tail_crystal import own_projector_powers
    rng = np.random.default_rng(5)
    v0, index = jnp.asarray(rng.standard_normal((8, 8, 8))), np.stack([rng.permutation(512)[:30] for _ in range(4)])

    def powers(cap):
        with monkeypatch.context() as mp:
            mp.setattr(tiles, "static_cap_bytes", lambda *_a, **_k: cap)
            return own_projector_powers(
                rows, [0, 1, 2, None], v0, cart=2 * np.pi / a * np.eye(3), t=None, mesh=cpu_mesh_1x1,
                cells=np.ravel_multi_index(tuple((rows.g % 8).T), (8, 8, 8)),
                indices=index.astype(np.int32), counts=np.array([30, 28, 30, 0]))
    for few, together in zip(powers(1), powers(1 << 30)):
        assert few.shape == together.shape and few.dtype == together.dtype
        np.testing.assert_allclose(np.asarray(few), np.asarray(together), atol=1e-12 * np.abs(together).max())


class _PaddedRows:
    """Projectors of two atoms in plane waves, the second with rows of padding: what ``own_projector_powers`` asks of
    a ``_ProjectorRows``."""

    def __init__(self, grid, live_rows=(5, 3), seed=3):
        rng = np.random.default_rng(seed)
        self.n_beta, n_r = max(live_rows), int(np.prod(grid))
        axes = [np.fft.fftfreq(n, 1.0 / n).astype(np.int32) for n in grid]
        self.g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(n_r, 3)
        z = np.fft.fftn(rng.standard_normal((len(live_rows), self.n_beta, *grid)), axes=(-3, -2, -1), norm="forward")
        self.z, self.couplings = z.reshape(len(live_rows), self.n_beta, n_r), []
        for a, n in enumerate(live_rows):
            self.z[a, n:] = 0.0
            m, e = rng.standard_normal((n, n)), np.zeros((1, 1, self.n_beta, self.n_beta), np.complex128)
            e[0, 0, :n, :n] = 0.5 * (m + m.T)
            self.couplings.append(e)

    def atoms_batch(self, atom_list, *, partner=None):
        z = jnp.asarray(np.stack([np.zeros_like(self.z[0]) if a is None else self.z[a] for a in atom_list]))
        couplings = [np.zeros_like(self.couplings[0]) if a is None else self.couplings[a] for a in atom_list]
        if partner is None:
            return z, couplings
        return z, couplings, btm._z_inversion_error_on_device(z, jnp.asarray(partner))


def test_projector_powers_of_an_atom_do_not_depend_on_its_share(cpu_mesh_1x1):
    """An atom has the same powers and envelope whichever atoms its process holds besides it.

    Two real rows share a transform, and the pairs follow the atoms before a row in the share.  The padding rows of
    the second atom (3 of 5 rows live) stand next to each other behind the 5 rows of the first atom, but next to its
    own last live row when it is alone, as on a process of its own.  There the padding came back as rounding, the
    envelope took it for a projector, and the force pass divided by another envelope than the local functions were
    made with: the E_c force on O in MgO differed between one and four GPUs by 0.006 eV/A of 0.028.
    """
    from gw.band_tail_crystal import own_projector_powers
    grid, a = (9, 9, 9), 5.0                                        # transforms of length 8 return exactly real functions
    rows, rng = _PaddedRows(grid), np.random.default_rng(6)
    cart, cells = 2 * np.pi / a * np.eye(3), np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid)
    v0 = jnp.asarray(rng.standard_normal(grid))
    index, counts = np.stack([rng.permutation(int(np.prod(grid)))[:200] for _ in range(2)]).astype(np.int32), np.array([200, 180])

    def powers(own):
        at = [0 if x is None else x for x in own]
        b, c = own_projector_powers(
            rows, own, v0, cart=cart, cells=cells, t=None, mesh=cpu_mesh_1x1, indices=index[at],
            counts=np.array([0 if x is None else counts[x] for x in own]))
        return np.asarray(b), np.asarray(c)
    (b_whole, c_whole), (b_alone, c_alone), (b_last, c_last) = powers([0, 1]), powers([1]), powers([1, None])
    padding = [m * rows.n_beta + x for m in range(3) for x in range(3, rows.n_beta)]
    envelope = lambda b: np.asarray(btm._envelope_weights(jnp.asarray(b)))
    assert envelope(b_whole[1]).max() > 0.1
    for b, c in ((b_whole[1], c_whole[1]), (b_alone[0], c_alone[0]), (b_last[0], c_last[0])):
        assert not np.any(b[padding]), np.abs(b[padding]).max()
        np.testing.assert_allclose(b, b_whole[1], rtol=1e-12, atol=1e-12 * np.abs(b_whole).max())
        np.testing.assert_allclose(c, c_whole[1], rtol=1e-11, atol=1e-11 * np.abs(c_whole).max())
        np.testing.assert_allclose(envelope(b), envelope(b_whole[1]), rtol=0, atol=1e-12)
    assert not np.any(b_last[1])                                    # the place behind the last atom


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
        if n_k > 1:
            cells[1, 37:] = n**3 + np.arange(3)                    # pads outside the box
        self.cells = cells
        c = rng.standard_normal((n_k, n_b, ns, 40)) + 1j * rng.standard_normal((n_k, n_b, ns, 40))
        if n_k > 1:
            c[1, ..., 37:] = 0.0
        self.c = c / np.sqrt((np.abs(c) ** 2).sum((-1, -2), keepdims=True))

    def kvecs(self, k):
        return self.k

    def box_index(self, k):
        return self.cells

    def load_process_local(self, *, bands, k, as_numpy):
        return self.c[np.asarray(k), slice(*bands)]


class _FixedWfn:
    """Deterministic WFN stub for explicit ``(k_vecs, cells, coeff)`` arrays."""

    def __init__(self, k_vecs, cells, coeff):
        self.k = np.asarray(k_vecs, dtype=np.float64)
        self.cells = np.asarray(cells, dtype=np.int32)
        self.c = np.asarray(coeff, dtype=np.complex128)
        self.nspinor = int(self.c.shape[2])

    def kvecs(self, k):
        return self.k

    def box_index(self, k):
        return self.cells

    def load_process_local(self, *, bands, k, as_numpy):
        return self.c[np.asarray(k), slice(*bands)]


@pytest.mark.parametrize("width", [2, 3, 7])
def test_orbital_blocks_add_up(cpu_mesh_1x1, width):
    """Density via qsgw_density.rho_from_wfns, tables, values on atoms and single states, whatever width."""
    from gw.qsgw_density import rho_from_wfns
    from runtime.tiles import TILE_BYTES
    wfn, rng = _Wfn(), np.random.default_rng(1)
    n_r, volume = 8**3, 130.0
    energy, occupation = np.sort(rng.uniform(-1, 2, (2, 7)), axis=1), rng.uniform(0, 1, (2, 7))
    window = rng.uniform(0, 1, (2, 7))
    blocks = load_orbital_blocks(wfn, energy, mesh=cpu_mesh_1x1, grid=wfn.grid,
                                 per_orbital_bytes=TILE_BYTES / width)
    assert blocks.width == width
    assert not hasattr(blocks, "own") and not hasattr(blocks, "density")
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
    psi_g, _ = blocks.acquire_resident_psi_g(keep_cached=True)
    rho_got = np.asarray(rho_from_wfns(
        psi_g, occupation, np.full(2, 0.5), mesh=cpu_mesh_1x1,
        box_index=blocks.index, fft_grid=wfn.grid, cell_volume=volume, spin_degeneracy=1.0,
    ))
    np.testing.assert_allclose(rho_got.ravel(), rho, rtol=1e-13, atol=1e-13)

    theta, spill, values_at = blocks.tables([occupation, window], ham, n_at_padded=n_at)
    u = np.asarray(values_at.read(0, n_at))
    assert u.shape == values_at.shape and u.dtype == values_at.dtype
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
    """``<H - eps>`` nearly vanishes with the smeared density and not with one electron too many.

    What is left, 5.9e-4 Ry, belongs to the fixture (3^3 k points).  It is the same for every tolerance of the atoms' functions
    from 1e-5 on; with 1e-3 an error of 3e-4 Ry hid half of it."""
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
    assert 4e-4 < residual[0] < 7e-4 and residual[1] > 5.0 * residual[0], residual


# ---------------------------------------------------------------------------
# Hardening gates, skew cells, local-only species, and 2x2 mesh coverage
# ---------------------------------------------------------------------------

def test_read_levels_sigma_edge_and_mesh_padding_gates(monkeypatch):
    """P0-6: logical band cap, smearing-tail edge guard, empty near, and first <= 0 refusal."""
    from gw import _bank_quadrature
    from gw.band_tail_crystal import read_levels

    n_k, n_logical, n_padded = 2, 10, 16
    base_e = np.tile(np.linspace(-0.5, 3.0, n_padded), (n_k, 1))
    base_f = np.broadcast_to(np.where(np.arange(n_padded)[None, :] < 4, 1.0, 0.0),
                             (n_k, n_padded)).copy()
    scf = base_f[:, :4].copy()
    wfn = SimpleNamespace(nbands=n_logical, physical_density_occupations=lambda k: scf)
    wfns = SimpleNamespace(slices=SimpleNamespace(b4_logical=n_logical))

    def _mock(e, f, stop=n_logical):
        monkeypatch.setattr(
            _bank_quadrature, "response_weights",
            lambda *_: (e, f, 1.0 - f, 0.0, dict(band_start=0, band_stop=stop)))

    # 1. Mesh-padded n_internal > b4_logical refused even though energy.shape[1] == 16.
    _mock(base_e, base_f, stop=n_logical)
    with pytest.raises(ValueError, match="GATE sigma_band_tail_edge: got: number_bands_sigma"):
        read_levels(wfns, wfn, SimpleNamespace(b_id_4_sigma_user=12), n_external=6)

    # 2. first <= 0 (or < 5 eV) between external window and band n_internal refused.
    e_tight = base_e.copy()
    # Bands 0..3 occupied (-0.5..0.2 Ry), bands 4..5 empty near gap (0.3..1.4 Ry),
    # band n_internal-1 = 5 sits BELOW the max of the trial window -> first <= 0.
    e_tight[:, :6] = np.array([-0.5, -0.3, -0.1, 0.0, 0.4, 1.3])
    e_tight[:, 6:n_logical] = np.array([1.4, 2.0, 2.5, 3.0])
    _mock(e_tight, base_f, stop=n_logical)
    # n_internal = 6 -> e[:, 5] = 1.3 Ry (>= 15 eV above top=0.0), but external window includes
    # band 5 itself (1.3 Ry <= bottom(0.4) + 10/13.6 ~ 1.13? Put band 5 at 1.12 Ry!).
    e_tight[:, 5] = 1.12
    with pytest.raises(ValueError, match="GATE sigma_band_tail_edge: got: lowest gap"):
        read_levels(wfns, wfn, SimpleNamespace(b_id_4_sigma_user=6), n_external=6)

    # With five moments the end of the support counts from the lowest empty level, not from the window's highest state.
    e_wide = base_e.copy()
    e_wide[:, :n_logical] = np.array([-0.5, -0.3, -0.1, 0.0, 0.4, 0.9, 1.6, 2.0, 2.5, 3.0])
    _mock(e_wide, base_f, stop=n_logical)
    four, five = (read_levels(wfns, wfn, SimpleNamespace(b_id_4_sigma_user=8), n_external=6, five=x) for x in (False, True))
    assert four.first_ry == pytest.approx(2.0 - 0.9) and five.first_ry == pytest.approx(2.0 - 0.4)
    assert np.array_equal(four.window, five.window)

    # 3. Empty trial window (near.any() == False) refused cleanly instead of 0/0 NaN.
    e_deep = base_e.copy()
    e_deep[:, 0] = -5.0                 # > 10 eV below top = 0.0
    e_deep[:, 1:4] = np.array([-0.3, -0.1, 0.0])
    e_deep[:, 4:n_logical] = np.linspace(1.5, 3.0, n_logical - 4)
    _mock(e_deep, base_f, stop=n_logical)
    with pytest.raises(ValueError, match="GATE sigma_band_tail_edge: got: 0 external states"):
        read_levels(wfns, wfn, SimpleNamespace(b_id_4_sigma_user=n_logical), n_external=1)

    # 4. Metal smearing tail (1e-10 < f <= 1e-3) near band_stop refused via w_band_tail_edge.
    f_tail = base_f.copy()
    f_tail[:, n_logical - 2] = 1.0e-6   # tiny smearing tail very close to band_stop - 1
    _mock(base_e, f_tail, stop=n_logical)
    with pytest.raises(ValueError, match="GATE w_band_tail_edge"):
        read_levels(wfns, wfn, SimpleNamespace(b_id_4_sigma_user=n_logical), n_external=0)


def test_projector_rows_local_only_species_and_tight_box_nyquist(tmp_path):
    """P0-11 & P1-6: local-only atom (0 rows) never crashes and tight boxes drop Nyquist planes."""
    import dataclasses
    from common.fft_helpers import SphereBoxPlan
    from psp.pseudos import load_pseudopotentials
    from psp.vnl_ops import build_vnl_setup

    shutil.copy(FIXTURES / "fixture_na/Na.upf", tmp_path)
    a, e_max = 5.0, 24.0
    cart = 2 * np.pi / a * np.eye(3)
    wfn = SimpleNamespace(
        spinorbit=None, nspinor=1, blat=2 * np.pi / a, bvec=np.eye(3), cell_volume=a**3,
        ecutwfc=e_max / 4, atom_types=np.array([11]), atom_crys=np.array([[0.25, 0.35, 0.45]]))
    setup = build_vnl_setup(wfn, pseudos=load_pseudopotentials(str(tmp_path)), nspinor=1,
                            q_max=1.02 * np.sqrt(e_max), derivatives=False, print_fn=lambda _: None)
    # Append a second local-only atom (present in atom_tau/eigts, zero rows in row_atom_idx).
    setup_two = dataclasses.replace(
        setup,
        atom_tau=jnp.concatenate([setup.atom_tau, jnp.array([[0.7, 0.7, 0.7]])], axis=0),
        eigts_x=jnp.concatenate([setup.eigts_x, setup.eigts_x[:1]], axis=0),
        eigts_y=jnp.concatenate([setup.eigts_y, setup.eigts_y[:1]], axis=0),
        eigts_z=jnp.concatenate([setup.eigts_z, setup.eigts_z[:1]], axis=0),
    )
    grid = (6, 6, 6)  # tight even grid where e_max > inscribed sphere and Nyquist planes exist
    rows = _ProjectorRows.of(setup_two, grid, cart, e_max)
    assert not np.any(2 * np.abs(rows.g) == np.asarray(grid))
    z0, e0 = rows.atom(0)
    z_local, e_local = rows.atom(1)     # local-only species -> len(rows) == 0
    assert z_local.shape == z0.shape and e_local.shape == e0.shape
    assert not np.any(np.asarray(z_local)) and not np.any(np.asarray(e_local))
    # Odd-l projectors (Na has p projectors) must remain strictly real on the tight even FFT box.
    full = SphereBoxPlan.full(grid)
    cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
    beta_r = np.asarray(full.compact_to_rbox(
        full.scatter_to_compact(z0, cells, compact_index=True), norm="forward"))
    assert np.abs(beta_r.imag).max() < 1e-12 * np.abs(beta_r.real).max()


def test_sphere_radii_skew_cell_missing_kkbeta_and_clamping(monkeypatch, caplog):
    """P0-3: exact shortest lattice vector on skew cell, missing kkbeta fallback, clamp warning & gate."""
    from gw.band_tail_crystal import _shortest_lattice_vector, _sphere_radii
    import psp.species as psp_species
    from psp.species import projector_reach

    # Skew cell where a2 - 3*a1 = (0, 3, 0) has length 3.0, missed by {-1, 0, 1} (min = 4.0).
    avec = np.array([[4.0, 0.0, 0.0], [12.0, 3.0, 0.0], [0.0, 0.0, 10.0]])
    assert _shortest_lattice_vector(avec) == pytest.approx(3.0)

    r_grid = np.linspace(0.0, 80.0, 801)
    beta_r = np.where(r_grid <= 1.2 + 1e-12, np.exp(-r_grid**2), 0.0)[None, :]
    sp_no_kb = SimpleNamespace(z_atomic=14, n_proj=1, r=r_grid, beta_r=beta_r, kkbeta=len(r_grid))
    assert projector_reach(sp_no_kb) == pytest.approx(1.2)
    sp_local = SimpleNamespace(z_atomic=1, n_proj=0, r=r_grid, beta_r=np.zeros((0, len(r_grid))),
                               kkbeta=len(r_grid))
    assert projector_reach(sp_local) == 0.0

    monkeypatch.setattr(psp_species, "extract_species", lambda _: [sp_no_kb])
    wfn = SimpleNamespace(atom_crys=np.array([[0.0, 0.0, 0.0]]), atom_types=np.array([14]),
                          ecutwfc=25.0)
    with caplog.at_level("WARNING"):
        caplog.clear()
        radii = _sphere_radii(wfn, {}, np.array([[0.0, 0.0, 0.0]]), avec, atom_z=wfn.atom_types)
    assert radii[0] == pytest.approx(1.5 - 1e-6)
    assert [r.lorrax["id"] for r in caplog.records] == ["w_band_tail_sphere_clamped"]

    # Core cutoff >= 0.5 * d_min (1.6 >= 1.5) must refuse BEFORE sphere_points.
    beta_wide = np.where(r_grid <= 1.6, np.exp(-0.5 * r_grid**2), 0.0)[None, :]
    sp_wide = SimpleNamespace(z_atomic=14, n_proj=1, r=r_grid, beta_r=beta_wide, kkbeta=len(r_grid))
    monkeypatch.setattr(psp_species, "extract_species", lambda _: [sp_wide])
    with pytest.raises(ValueError, match="GATE band_tail_sphere"):
        _sphere_radii(wfn, {}, np.array([[0.0, 0.0, 0.0]]), avec, atom_z=wfn.atom_types)


def test_validate_hamiltonian_inputs_gates(tmp_path, cpu_mesh_1x1):
    """P0-4: shared validate_pbe_hamiltonian_inputs refuses 0D, USPP/PAW, non-PBE UPF, and QE XML dftU."""
    from psp.operator_checks import validate_pbe_hamiltonian_inputs

    ok_start = SimpleNamespace(is_hybrid=False, dft_functional="", xml_path=None)
    ok_pp = {"Si": SimpleNamespace(pp_header=SimpleNamespace(
        pseudo_type="NC", is_ultrasoft=False, is_paw=False, functional="PBE"))}
    wfn = SimpleNamespace(resolve_qe_symmetry=lambda: None, hybrid_metadata=ok_start)

    validate_pbe_hamiltonian_inputs(
        wfn, ok_pp, dft_dim=3, mesh=cpu_mesh_1x1,
        gate="w_band_tail_hamiltonian", fix="set w_band_tail = false")

    # 0D refused.
    with pytest.raises(ValueError, match="GATE w_band_tail_hamiltonian: got: 0D"):
        validate_pbe_hamiltonian_inputs(
            wfn, ok_pp, dft_dim=0, mesh=cpu_mesh_1x1,
            gate="w_band_tail_hamiltonian", fix="set w_band_tail = false")

    # USPP and PAW refused.
    for bad_hdr in (
        SimpleNamespace(pseudo_type="US", is_ultrasoft=True, is_paw=False, functional="PBE"),
        SimpleNamespace(pseudo_type="PAW", is_ultrasoft=False, is_paw=True, functional="PBE"),
    ):
        with pytest.raises(ValueError, match="GATE w_band_tail_hamiltonian: got: Si UPF"):
            validate_pbe_hamiltonian_inputs(
                wfn, {"Si": SimpleNamespace(pp_header=bad_hdr)}, dft_dim=3, mesh=cpu_mesh_1x1,
                gate="w_band_tail_hamiltonian", fix="set w_band_tail = false")

    # Non-PBE UPF header refused.
    lda_pp = {"Si": SimpleNamespace(pp_header=SimpleNamespace(
        pseudo_type="NC", is_ultrasoft=False, is_paw=False, functional="PZ"))}
    with pytest.raises(ValueError, match="GATE w_band_tail_hamiltonian: got: Si UPF functional"):
        validate_pbe_hamiltonian_inputs(
            wfn, lda_pp, dft_dim=3, mesh=cpu_mesh_1x1,
            gate="w_band_tail_hamiltonian", fix="set w_band_tail = false")

    # QE XML with dftU / vdW extension refused.
    xml_file = tmp_path / "data-file-schema.xml"
    xml_file.write_text("<qes><output><dft><functional>PBE</functional><dftU/></dft></output></qes>")
    ext_start = SimpleNamespace(is_hybrid=False, dft_functional="PBE", xml_path=str(xml_file))
    wfn_ext = SimpleNamespace(resolve_qe_symmetry=lambda: None, hybrid_metadata=ext_start)
    with pytest.raises(ValueError, match="GATE w_band_tail_hamiltonian: got: QE run with dftU"):
        validate_pbe_hamiltonian_inputs(
            wfn_ext, ok_pp, dft_dim=3, mesh=cpu_mesh_1x1,
            gate="w_band_tail_hamiltonian", fix="set w_band_tail = false")


def test_qe_xc_extensions_enters_rank0_read_payload_unconditionally(monkeypatch, cpu_mesh_1x1):
    """Critic 2 P1-1: validate_pbe_hamiltonian_inputs enters rank0_read_payload unconditionally on all
    ranks and never invokes resolve_qe_symmetry outside rank 0."""
    import file_io.commit_state as commit_state
    from psp.operator_checks import validate_pbe_hamiltonian_inputs

    calls = {"collective": 0, "resolve": 0}

    def _fake_rank0_read_payload(path, *, stage, read, mesh=None):
        calls["collective"] += 1
        # Simulate non-rank-0: do NOT execute read(); return broadcast value.
        return (), False

    def _forbid_resolve_on_non_rank0():
        calls["resolve"] += 1
        raise AssertionError("resolve_qe_symmetry must only run inside rank0_read_payload")

    monkeypatch.setattr(commit_state, "rank0_read_payload", _fake_rank0_read_payload)
    start = SimpleNamespace(is_hybrid=False, dft_functional="PBE", xml_path=None)
    wfn = SimpleNamespace(
        resolve_qe_symmetry=_forbid_resolve_on_non_rank0, filename="WFN.h5",
        hybrid_metadata=start)
    validate_pbe_hamiltonian_inputs(
        wfn, {}, dft_dim=3, mesh=cpu_mesh_1x1,
        gate="w_band_tail_hamiltonian", fix="set w_band_tail = false")
    assert calls["collective"] == 1 and calls["resolve"] == 0


def test_orbital_blocks_and_share_on_2x2_mesh_and_crystal_spill(cpu_mesh_1x1, cpu_mesh_2x2):
    """P0-9, P0-10 & P1-5: 2x2 mesh parity and Arch P-G Crystal spill/restore/release."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.band_tail_crystal import Crystal, Levels, everywhere
    from gw.band_tail_fields import S2ZetaGrid, build_orbital_sets_g, build_sharded_atoms

    wfn, rng = _Wfn(), np.random.default_rng(19)
    n_r, volume = 8**3, 130.0
    energy = np.sort(rng.uniform(-1, 2, (2, 7)), axis=1)
    occupation = rng.uniform(0, 1, (2, 7))
    window = rng.uniform(0, 1, (2, 7))
    b1 = load_orbital_blocks(wfn, energy, mesh=cpu_mesh_1x1, grid=wfn.grid, per_orbital_bytes=1.0)
    b2 = load_orbital_blocks(wfn, energy, mesh=cpu_mesh_2x2, grid=wfn.grid, per_orbital_bytes=1.0)

    # _Share on single-process 2x2 mesh owns all atoms and gathers identically.
    share = _Share.of(5, cpu_mesh_2x2)
    assert share.own == [0, 1, 2, 3, 4]
    gathered = share.gather([np.full((3,), float(a)) for a in share.own])
    np.testing.assert_array_equal(gathered, np.repeat(np.arange(5.0)[:, None], 3, axis=1))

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
    from gw.qsgw_density import rho_from_wfns
    psi_1, _ = b1.acquire_resident_psi_g(keep_cached=True)
    psi_2, _ = b2.acquire_resident_psi_g(keep_cached=True)
    rho_1 = np.asarray(rho_from_wfns(
        psi_1, occupation, np.full(2, 0.5), mesh=cpu_mesh_1x1,
        box_index=b1.index, fft_grid=wfn.grid, cell_volume=volume, spin_degeneracy=1.0,
    ))
    rho_2 = np.asarray(rho_from_wfns(
        psi_2, occupation, np.full(2, 0.5), mesh=cpu_mesh_2x2,
        box_index=b2.index, fft_grid=wfn.grid, cell_volume=volume, spin_degeneracy=1.0,
    ))
    np.testing.assert_allclose(rho_2, rho_1, rtol=1e-13, atol=1e-13)
    t1, s1, u1, da1, dq1 = b1.tables([occupation, window], ham, n_at_padded=n_at, return_diag=True)
    t2, s2, u2, da2, dq2 = b2.tables([occupation, window], ham, n_at_padded=n_at, return_diag=True)
    np.testing.assert_allclose(np.asarray(t2), np.asarray(t1), atol=1e-12)
    np.testing.assert_allclose(s2, s1, rtol=1e-12)
    # Compare u2 vs u1 by canonical (k, band) slot mapping (b2 shards across 4 devices on band_sphere_spec!).
    u1_kb = b1.from_slots(np.moveaxis(np.asarray(u1.read(0, n_at)), 2, -1))
    u2_kb = b2.from_slots(np.moveaxis(np.asarray(u2.read(0, n_at)), 2, -1))
    np.testing.assert_allclose(u2_kb, u1_kb, atol=1e-12)
    np.testing.assert_allclose(da2, da1, rtol=1e-12)
    np.testing.assert_allclose(dq2, dq1, rtol=1e-12)

    pull = jnp.asarray(rng.standard_normal((2, btm.N_LEFT, btm.N_ORB, n_r)))
    np.testing.assert_allclose(b2.values(pull, ham), b1.values(pull, ham), rtol=1e-12)

    # Arch P-G Crystal.to_host / to_device / release lifecycle + host byte accounting.
    atoms = build_sharded_atoms(
        index, rng.standard_normal((n_at, n_s, 4)), np.full(n_at, n_s, dtype=np.int32),
        cpu_mesh_2x2, grid=wfn.grid, n_atoms=n_at,
    )
    atom_states = btm.AtomStates(
        (0, 1), [np.zeros((2, 4, 2, 3), np.complex128)], [np.zeros((3, 3, 4))],
        [np.zeros((3, 2, 2, 3, 3), np.complex128)], np.zeros(4), n_r)
    levels = Levels(energy, energy, occupation, occupation, None, 1.0, 2.0, 7, 7, 2.0)
    g_grid = S2ZetaGrid.from_cutoff(wfn.grid, cart, 4.0, int(cpu_mesh_2x2.size), long_waves=2.0)
    g_tables = g_grid.device_tables(cpu_mesh_2x2)
    osets = build_orbital_sets_g(
        everywhere(t1[:1], cpu_mesh_2x2), None, None, g_grid, g_tables,
        mesh=cpu_mesh_2x2, long_waves=2.0, alias_free=False, theta_is_g=False, kernels_sharded=False,
    )
    crys = Crystal(wfn.grid, levels, b2, ham, atoms, osets, atom_states, 2.0,
                   g_grid=g_grid, g_tables=g_tables)
    expected_extra = (
        atom_states.shift.nbytes
        + sum(a.nbytes for a in (*atom_states.g, *atom_states.fold, *atom_states.c)))
    parked = crys.to_host()
    assert crys.sets == [] and crys.g_tables is None and parked > expected_extra
    crys.to_device(cpu_mesh_2x2)
    assert crys.atoms.basis.sharding == NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None))
    assert crys.g_tables is not None
    np.testing.assert_allclose(np.asarray(crys.hamiltonian.v_loc), np.asarray(ham.v_loc))
    crys.release()
    assert crys.hamiltonian is None and crys.atoms is None

    # Gamma-only width scaling: 1 k-point with 16 bands on 4 process-ranks uses width=4 (all 4 busy).
    wfn_g = _Wfn(n_k=1, n_b=16, ns=1, n=8, seed=2)
    b_g = load_orbital_blocks(wfn_g, np.zeros((1, 16)), mesh=SimpleNamespace(size=4),
                              grid=wfn_g.grid, per_orbital_bytes=1.0)
    assert b_g.width == 4 and b_g.steps == 1
    # A tile holds a pair of real orbitals, also where the memory of one complex orbital is all a tile may take;
    # spinors and other k points have no pairs.
    huge = dict(mesh=SimpleNamespace(size=4), grid=wfn_g.grid, per_orbital_bytes=1.0e12)
    assert load_orbital_blocks(wfn_g, np.zeros((1, 16)), **huge).width == 2
    assert load_orbital_blocks(_Wfn(n_k=1, n_b=16, ns=2), np.zeros((1, 16)), **huge).width == 1
    assert load_orbital_blocks(_Wfn(n_k=2, n_b=16, ns=1), np.zeros((2, 16)), **huge).width == 1


def test_orbital_values_by_groups_of_atoms(monkeypatch, cpu_mesh_1x1, cpu_mesh_2x2):
    """The values on some atoms are those of all atoms, and the sweep that makes them holds them once.  The kernels are the
    same from all values and from parts of the orbitals."""
    from gw import band_tail_orbitals as bto
    from gw.band_tail_crystal import orbitals_by_few
    from runtime.aot_memory import buffer_peak_bytes

    wfn, rng = _Wfn(n_k=2, n_b=12, ns=1, seed=5), np.random.default_rng(6)
    n_at, n_s, n_beta, n_r = 7, 150, 2, 8**3
    energy, occupation = np.sort(rng.uniform(-1, 1, (2, 12)), axis=1), rng.uniform(0.1, 1, (2, 12))
    index = np.stack([rng.permutation(n_r)[:n_s] for _ in range(n_at)]).astype(np.int32)
    position, beta = rng.uniform(size=(n_at, n_s, 3)), rng.standard_normal((n_at, n_beta, n_s))
    coupling = rng.standard_normal((n_at, 1, 1, n_beta, n_beta))
    powers = rng.standard_normal((n_at, 3, 1, 1, 3 * n_beta, 3 * n_beta))
    own = btm.OwnAtoms(tuple(range(n_at)), index, position, jnp.asarray(rng.standard_normal((n_at, 3 * n_beta, n_s))),
                       jnp.asarray(powers + np.swapaxes(powers, -1, -2)))
    cart = 2 * np.pi / 5.0 * np.eye(3)
    memory = {}

    def values(mesh, **caps):
        ham = btm.Hamiltonian(
            btm.box_momenta_device(wfn.grid, cart), jnp.asarray(cart),
            jnp.asarray(np.random.default_rng(7).standard_normal(wfn.grid)),
            bto.sharded_projectors_from_host(index, position, beta, coupling + np.swapaxes(coupling, -1, -2),
                                             np.full(n_at, n_s), mesh=mesh))
        blocks = load_orbital_blocks(wfn, energy, mesh=mesh, grid=wfn.grid, per_orbital_bytes=1.0, **caps)
        return blocks, blocks.tables([occupation], ham, n_at_padded=n_at)[2]

    # One orbital per step, so that a step is small against the values of all orbitals.
    blocks, u = values(cpu_mesh_1x1, cap_bytes=1.0)
    whole = np.asarray(u.read(0, n_at))
    assert whole.shape == u.shape == (n_at, 2, 24, 1, n_s)
    build = bto._atom_values_scan_program

    def priced(*key):
        program = build(*key)

        def run(values_in, *args):
            price = program.lower(values_in, *args).compile().memory_analysis()
            memory[values_in.shape[0]] = (values_in.nbytes, buffer_peak_bytes(price))
            return program(values_in, *args)
        return run

    with monkeypatch.context() as mp:
        mp.setattr(bto, "_atom_values_scan_program", priced)
        for lo, hi in ((0, 2), (2, 4), (5, 7), (0, n_at)):
            np.testing.assert_allclose(np.asarray(u.read(lo, hi)), whole[lo:hi], rtol=1e-13, atol=1e-13)
    (few, price_few), (every, price_every) = memory[2], memory[n_at]
    assert every - few <= price_every - price_few <= 1.3 * (every - few), memory
    b4, u4 = values(cpu_mesh_2x2)
    np.testing.assert_allclose(b4.from_slots(np.moveaxis(np.asarray(u4.read(1, 6)), 2, -1)),
                               blocks.from_slots(np.moveaxis(whole[1:6], 2, -1)), atol=1e-12)

    # The kernels from all values at once, and from two sweeps that hand out three orbitals of all atoms at a time.
    weights = blocks.per_slot(occupation[None]) / 2

    def kernels(u_in):
        return btm.sphere_kernels(
            (blocks.k_crys, blocks.k_of, blocks.per_slot(energy), u_in), own, n_atoms=n_at, n_r=n_r, e_ref=0.5,
            n_s=n_s, weights=weights, band_of=blocks.band_of, tol=1e-6, gathered_index_pos=(index, position))

    def operators(made):
        return np.einsum("asr,pkarq,atq->pkast", made[0].basis, made[1], made[0].basis)
    want = operators(kernels(whole))
    monkeypatch.setattr(bto.AtomValues, "_steps", staticmethod(lambda size, steps: 3))
    reader = blocks.tables([occupation], u.ham, n_at_padded=n_at)[2]
    few_functions = orbitals_by_few(reader, own, blocks, weights, unit=1.0, tol=1e-6, mesh=cpu_mesh_1x1)
    assert blocks._psi_G is None                            # the reader has freed what it kept on the device
    for u_in in (reader, few_functions):
        np.testing.assert_allclose(operators(kernels(u_in)), want, atol=1e-9 * np.abs(want).max())


def test_crystal_to_host_and_to_device_deduplicate_aliased_arrays(monkeypatch, cpu_mesh_1x1):
    """Regression: both identical objects and distinct jax.Array wrappers sharing one underlying
    PJRT buffer (like everywhere(projectors.cover, mesh) on 1-local-device ranks) must spill
    cleanly before any device buffer is deleted, and restore once in to_device()."""
    import common.collectives as collectives
    from gw.band_tail_crystal import Crystal, Levels, everywhere

    shared = jnp.arange(24, dtype=jnp.int32).reshape(12, 2)
    # Distinct Python jax.Array wrapping the SAME underlying PJRT buffer via put_local_device_shards.
    wrapped = everywhere(shared, cpu_mesh_1x1)
    other = jnp.ones((4,), dtype=jnp.float64)
    deleted_ptrs: set[int] = set()
    consumed: set[int] = set()

    def _buf_key(arr):
        return int(arr.unsafe_buffer_pointer()) if hasattr(arr, "unsafe_buffer_pointer") else id(arr)

    def _fake_spill(arr, *, delete=True):
        if arr.is_deleted() or _buf_key(arr) in deleted_ptrs:
            raise RuntimeError(f"Array has been deleted with shape={arr.shape}")
        if delete:
            deleted_ptrs.add(_buf_key(arr))
        arr_np = np.asarray(arr)
        return collectives.HostSpill(arr_np.shape, None, [(0, arr_np)])

    def _fake_restore(handle, *, consume=False):
        if id(handle) in consumed:
            raise RuntimeError("HostSpill already consumed")
        if consume:
            consumed.add(id(handle))
        return jnp.asarray(handle.shards[0][1])

    monkeypatch.setattr(collectives, "spill_to_host", _fake_spill)
    monkeypatch.setattr(collectives, "restore_from_host", _fake_restore)
    monkeypatch.setattr(collectives, "is_host_spill", lambda x: isinstance(x, collectives.HostSpill))

    levels = Levels(np.zeros((1, 2)), np.zeros((1, 2)), np.ones((1, 2)), np.ones((1, 2)),
                    None, 1.0, 2.0, 2, 2, 2.0)
    other_nbytes = int(other.nbytes)
    crys = Crystal((2, 2, 2), levels, None, [shared, other], [wrapped, wrapped], [], None, 1.0)
    parked = crys.to_host()
    assert shared.is_deleted() and wrapped.is_deleted() and other.is_deleted()
    assert crys.atoms[0] is crys.atoms[1]
    assert parked > other_nbytes
    crys.to_device(cpu_mesh_1x1)
    assert crys.atoms[0] is crys.atoms[1]
    np.testing.assert_array_equal(np.asarray(crys.hamiltonian[0]), np.arange(24).reshape(12, 2))
    np.testing.assert_array_equal(np.asarray(crys.atoms[0]), np.arange(24).reshape(12, 2))


def test_gamma_real_pairing_device_u_host_cache_and_gather_device(monkeypatch, cpu_mesh_1x1, cpu_mesh_2x2):
    """Verify Gamma real-orbital 2-for-1 pairing, values on the atoms, on_device density,
    and _Share.gather_device."""
    from common.collectives import _all_gather_leading_program, all_gather_leading_device
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw.band_tail_crystal import _Share

    rng = np.random.default_rng(303)
    grid = (8, 8, 8)
    n_r = int(np.prod(grid))
    gx = np.fft.fftfreq(grid[0], 1.0 / grid[0]).astype(int)
    gy = np.fft.fftfreq(grid[1], 1.0 / grid[1]).astype(int)
    gz = np.fft.fftfreq(grid[2], 1.0 / grid[2]).astype(int)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    inside = (np.abs(Gx) <= 2) & (np.abs(Gy) <= 2) & (np.abs(Gz) <= 2)
    flat_idx = np.flatnonzero(inside.ravel()).astype(np.int32)
    n_b, width = 6, 3
    psi_r = rng.standard_normal((n_b, 1, *grid))
    c_box = np.fft.fftn(psi_r, axes=(-3, -2, -1), norm="forward")
    c_box[:, :, ~inside] = 0.0
    coeff_all = c_box.reshape(n_b, 1, n_r)[:, :, flat_idx]
    energy = rng.uniform(-1.0, 1.0, size=(1, n_b))
    occ = rng.uniform(0.1, 1.0, size=(1, n_b))
    sets = np.stack([occ, np.ones_like(occ)])

    n_at, n_beta, n_s = 2, 3, 16
    p_idx = np.stack([np.arange(0, n_s), np.arange(16, 16 + n_s)]).astype(np.int32)
    beta = rng.standard_normal((n_at, n_beta, n_s))
    m = rng.standard_normal((n_at, n_beta, n_beta))
    coup = (0.5 * (m + np.swapaxes(m, -1, -2)))[:, None, None].astype(np.complex128)
    proj = btm.Projectors(
        jnp.asarray(p_idx), jnp.zeros((n_at, n_s, 3)), jnp.asarray(beta),
        jnp.asarray(coup), jnp.asarray(btm.cover_table(p_idx, [n_s, n_s], n_r)))
    cart = np.diag([0.7, 0.8, 0.9])
    ham = btm.Hamiltonian(btm.box_momenta_device(grid, cart), jnp.asarray(cart),
                          jnp.asarray(rng.standard_normal(grid)), proj)

    wfn_g = _FixedWfn(np.zeros((1, 3)), flat_idx[None], coeff_all[None])

    def _make_blocks():
        return load_orbital_blocks(
            wfn_g, energy, mesh=cpu_mesh_1x1, grid=grid, per_orbital_bytes=1.0, cap_bytes=float(width),
        )

    b_real = _make_blocks()
    assert b_real.width == width
    from gw.qsgw_density import rho_from_wfns
    psi_r_dev, _ = b_real.acquire_resident_psi_g(keep_cached=True)
    assert b_real._can_pair_real_gamma(ham) is True
    b_cplx = _make_blocks()
    b_cplx._real_gamma_ok = False  # force complex reference path

    rho_got = np.asarray(rho_from_wfns(
        psi_r_dev, occ, np.ones(1), mesh=cpu_mesh_1x1,
        box_index=b_real.index, fft_grid=grid, cell_volume=12.0, spin_degeneracy=2.0,
    ))
    psi_bl = np.fft.ifftn(c_box, axes=(-3, -2, -1), norm="forward")
    rho_ref = np.einsum("b,bxyz->xyz", occ[0], (np.abs(psi_bl[:, 0]) ** 2)) * (2.0 / 12.0)
    np.testing.assert_allclose(rho_got, rho_ref, rtol=1e-13, atol=1e-13)

    th_r, sp_r, u_r, da_r, dq_r = b_real.tables(sets, ham, n_at_padded=n_at, return_diag=True)
    th_c, sp_c, u_c, da_c, dq_c = b_cplx.tables(sets, ham, n_at_padded=n_at, return_diag=True)
    u_r, u_c = u_r.read(0, n_at), u_c.read(0, n_at)
    assert isinstance(u_r, jax.Array) and not jnp.iscomplexobj(u_r) and jnp.iscomplexobj(u_c)
    np.testing.assert_allclose(np.asarray(th_r), np.asarray(th_c), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_r, sp_c, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(da_r, da_c, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dq_r, dq_c, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(u_r), np.asarray(u_c).real, rtol=1e-12, atol=1e-12)

    pull = jnp.asarray(rng.standard_normal((2, btm.N_LEFT, btm.N_ORB, n_r)))
    np.testing.assert_allclose(b_real.values(pull, ham), b_cplx.values(pull, ham), rtol=1e-12, atol=1e-12)

    # _all_gather_leading_program & _Share.gather_device on 4-device CPU mesh match full array.
    x_4 = rng.standard_normal((8, 12))
    x_sh = jax.device_put(x_4, NamedSharding(cpu_mesh_2x2, P(("x", "y"), None)))
    np.testing.assert_allclose(np.asarray(_all_gather_leading_program(cpu_mesh_2x2)(x_sh)), x_4, atol=1e-15)
    np.testing.assert_allclose(
        np.asarray(_Share(5, range(8)).gather_device(jnp.asarray(x_4), cpu_mesh_2x2)), x_4[:5], atol=1e-15)
    np.testing.assert_allclose(
        np.asarray(all_gather_leading_device(jnp.asarray(x_4), 5, cpu_mesh_2x2)), x_4[:5], atol=1e-15)


def test_r2_lane5_orbital_dev_cache_atom_states_spill_and_couplings_is_real(
        monkeypatch, cpu_mesh_1x1, cpu_mesh_2x2):
    """Verify OrbitalBlocks device cache lifecycle, Crystal spill/restore/release of device-stacked
    AtomStates, Projectors.couplings_is_real zero-sync metadata, and atom_state_values(mesh_xy=)."""
    import common.collectives as collectives
    from common.collectives import is_host_spill
    from gw.band_tail_crystal import Crystal, Levels

    rng = np.random.default_rng(505)
    grid = (6, 6, 6)
    n_r = int(np.prod(grid))
    gx = np.fft.fftfreq(grid[0], 1.0 / grid[0]).astype(int)
    gy = np.fft.fftfreq(grid[1], 1.0 / grid[1]).astype(int)
    gz = np.fft.fftfreq(grid[2], 1.0 / grid[2]).astype(int)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    inside = (np.abs(Gx) <= 1) & (np.abs(Gy) <= 1) & (np.abs(Gz) <= 1)
    flat_idx = np.flatnonzero(inside.ravel()).astype(np.int32)
    n_b, width = 4, 2
    psi_r = rng.standard_normal((n_b, 1, *grid))
    c_box = np.fft.fftn(psi_r, axes=(-3, -2, -1), norm="forward")
    c_box[:, :, ~inside] = 0.0
    coeff_all = c_box.reshape(n_b, 1, n_r)[:, :, flat_idx]
    energy = rng.uniform(-1.0, 1.0, size=(1, n_b))
    occ = rng.uniform(0.2, 1.0, size=(1, n_b))

    n_at, n_beta, n_s = 2, 2, 10
    p_idx = np.stack([np.arange(0, n_s), np.arange(10, 10 + n_s)]).astype(np.int32)
    beta = rng.standard_normal((n_at, n_beta, n_s))
    m = rng.standard_normal((n_at, n_beta, n_beta))
    coup_real = (0.5 * (m + np.swapaxes(m, -1, -2)))[:, None, None].astype(np.complex128)
    coup_cplx = coup_real + 0.1j * (m - np.swapaxes(m, -1, -2))[:, None, None]
    cov = jnp.asarray(btm.cover_table(p_idx, [n_s, n_s], n_r))

    proj_cached = btm.Projectors(
        jnp.asarray(p_idx), jnp.zeros((n_at, n_s, 3)), jnp.asarray(beta),
        jnp.asarray(coup_real), cov, couplings_is_real=True)
    proj_cached_false = btm.Projectors(
        jnp.asarray(p_idx), jnp.zeros((n_at, n_s, 3)), jnp.asarray(beta),
        jnp.asarray(coup_cplx), cov, couplings_is_real=False)
    proj_uncached_cplx = btm.Projectors(
        jnp.asarray(p_idx), jnp.zeros((n_at, n_s, 3)), jnp.asarray(beta),
        jnp.asarray(coup_cplx), cov)
    # 5-tuple unpacking & 5-leaf pytree invariant preserved on Projectors dataclass.
    a0, a1, a2, a3, a4 = proj_cached
    assert len(jax.tree.leaves(proj_cached)) == 5 and a0 is proj_cached.index and a4 is proj_cached.cover

    cart = np.eye(3, dtype=np.float64)
    ham = btm.Hamiltonian(btm.box_momenta_device(grid, cart), jnp.asarray(cart),
                          jnp.asarray(rng.standard_normal(grid)), proj_cached)
    wfn_g = _FixedWfn(np.zeros((1, 3)), flat_idx[None], coeff_all[None])
    blocks = load_orbital_blocks(
        wfn_g, energy, mesh=cpu_mesh_1x1, grid=grid, per_orbital_bytes=1.0, cap_bytes=float(width),
    )
    # Acquiring resident psi_G populates device cache once; tables reuses it; to_host frees it & drops g_cart!
    from gw.qsgw_density import rho_from_wfns
    psi_ref, _ = blocks.acquire_resident_psi_g(keep_cached=True)
    assert blocks._can_pair_real_gamma(ham) is True
    assert ham.v_scf is ham.v_loc
    assert blocks._can_pair_real_gamma(btm.Hamiltonian(ham.g_cart, ham.cart, ham.v_scf, proj_cached_false)) is False
    assert blocks._can_pair_real_gamma(btm.Hamiltonian(ham.g_cart, ham.cart, ham.v_scf, proj_uncached_cplx)) is False

    rho = np.asarray(rho_from_wfns(
        psi_ref, occ, np.ones(1), mesh=cpu_mesh_1x1,
        box_index=blocks.index, fft_grid=grid, cell_volume=10.0, spin_degeneracy=2.0,
    ))
    assert blocks._psi_G is psi_ref and not blocks._psi_G.is_deleted()
    theta, _, _ = blocks.tables(occ[None], ham, n_at_padded=n_at)
    dev_idx_ref = blocks._dev_compact_index_2d
    assert blocks._psi_G is psi_ref and dev_idx_ref is not None and not dev_idx_ref.is_deleted()

    # Device-stacked AtomStates spill to host in to_host(), restore in to_device(), free in release().
    g_dev = jnp.asarray(rng.standard_normal((n_at, 2, n_b, 1, 4)) + 1j * rng.standard_normal((n_at, 2, n_b, 1, 4)))
    fold_dev = jnp.asarray(rng.standard_normal((n_at, 4, 3 * n_beta, 3)))
    c_dev = jnp.asarray(rng.standard_normal((n_at, 3, 1, 1, 3 * n_beta, 3 * n_beta)) + 0j)
    shift = rng.standard_normal(n_b)
    states = btm.AtomStates((0, 1), g_dev, fold_dev, c_dev, shift, n_r)
    pull_k = jnp.asarray(rng.standard_normal((2, 3, n_at, 3, 3)))
    ref_vals = btm.atom_state_values(pull_k, states)
    got_mesh_vals = btm.atom_state_values(pull_k, states, mesh_xy=cpu_mesh_2x2)
    np.testing.assert_allclose(got_mesh_vals, ref_vals, rtol=1e-13, atol=1e-13)

    levels = Levels(energy, energy, occ, occ, None, 0.5, 2.0, n_b, n_b, 2.0)
    g_cart_orig = ham.g_cart
    crys = Crystal(grid, levels, blocks, ham, None, [], states, 1.5)
    # Simulate non-CPU accelerator spill so spill_to_host actually detaches & deletes device buffers.
    with monkeypatch.context() as mp:
        mp.setattr(collectives, "_is_cpu_array", lambda _a: False)
        parked = crys.to_host()
    assert parked > int(g_dev.nbytes + fold_dev.nbytes + c_dev.nbytes)
    assert psi_ref.is_deleted() and dev_idx_ref.is_deleted()
    assert g_cart_orig.is_deleted() and crys.hamiltonian.g_cart is None
    assert is_host_spill(crys.atom_states.g) and is_host_spill(crys.atom_states.fold)
    assert g_dev.is_deleted() and fold_dev.is_deleted() and c_dev.is_deleted()

    crys.to_device(cpu_mesh_1x1)
    assert crys.hamiltonian.g_cart is not None and not crys.hamiltonian.g_cart.is_deleted()
    assert isinstance(crys.atom_states.g, jax.Array) and not crys.atom_states.g.is_deleted()
    got_restored = btm.atom_state_values(pull_k, crys.atom_states, mesh_xy=cpu_mesh_1x1)
    np.testing.assert_allclose(got_restored, ref_vals, rtol=1e-13, atol=1e-13)
    psi_rest, _ = crys.blocks.acquire_resident_psi_g(keep_cached=True)
    rho_rest = np.asarray(rho_from_wfns(
        psi_rest, occ, np.ones(1), mesh=cpu_mesh_1x1,
        box_index=crys.blocks.index, fft_grid=grid, cell_volume=10.0, spin_degeneracy=2.0,
    ))
    np.testing.assert_allclose(rho_rest, rho, rtol=1e-13)
    g_rest = crys.atom_states.g
    crys.release()
    assert g_rest.is_deleted() and psi_rest.is_deleted() and crys.atom_states is None


def test_r3_lane3_table_single_compile_crystal_shared_buf_and_fused_scf(
        tmp_path, cpu_mesh_1x1, cpu_mesh_2x2):
    """Verify: (1) _table_program compiles ONCE when ham has committed=True leaves (P>1),
    (2) Crystal to_host -> to_device -> to_host -> release is safe with 1-local-device shared
    buffers, (3) fused build_dft_potentials matches unfused reference on mixed-NLCC multi-species
    (both 3D & 2D), and (4) branchless _build_atoms_z_batch_program + all_couplings match reference."""
    import dataclasses
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw import band_tail_orbitals as bto
    from gw.band_tail_crystal import Crystal, Levels, everywhere
    from gw.band_tail_fields import S2ZetaGrid, build_orbital_sets_g, build_sharded_atoms
    from psp import dft_operators as dft_ops, ionic_gspace as ig, scf_potential as scf_pot
    from psp.pseudos import load_pseudopotentials
    from psp.species import extract_species
    from psp.vnl_ops import build_dense_E_super, build_vnl_kdata_from_kvec, build_vnl_setup

    rng = np.random.default_rng(808)

    # 1. _table_program compiles ONCE when ham.v_loc and ham.projectors.beta are committed=True.
    grid = (8, 8, 8)
    n_r = int(np.prod(grid))
    width, steps = 4, 3
    n_b = width * steps
    flat_idx = np.arange(32, dtype=np.int32)
    energy = np.sort(rng.uniform(-1.0, 1.0, size=(1, n_b)), axis=1)
    occ = rng.uniform(0.1, 1.0, size=(1, n_b))
    sets = np.stack([occ, np.ones_like(occ)])
    n_at, n_beta, n_s = 2, 2, 10
    p_idx = np.stack([np.arange(0, n_s), np.arange(10, 10 + n_s)]).astype(np.int32)
    cov = jnp.asarray(btm.cover_table(p_idx, [n_s, n_s], n_r))
    m = rng.standard_normal((n_at, n_beta, n_beta))
    coup = (0.5 * (m + np.swapaxes(m, -1, -2)))[:, None, None].astype(np.complex128)
    v_loc_comm = jax.device_put(
        jnp.asarray(rng.standard_normal(grid)), NamedSharding(cpu_mesh_2x2, P())
    ).addressable_data(0)
    beta_comm = jax.device_put(
        jnp.asarray(rng.standard_normal((n_at, n_beta, n_s))), NamedSharding(cpu_mesh_2x2, P())
    ).addressable_data(0)
    assert v_loc_comm.committed and beta_comm.committed
    proj = btm.Projectors(
        jnp.asarray(p_idx), jnp.zeros((n_at, n_s, 3)), beta_comm, jnp.asarray(coup), cov,
        couplings_is_real=True,
    )
    cart = np.eye(3, dtype=np.float64)
    ham = btm.Hamiltonian(btm.box_momenta_device(grid, cart), jnp.asarray(cart), v_loc_comm, proj)
    coeff_c = rng.standard_normal((1, n_b, 1, 32)) + 1j * rng.standard_normal((1, n_b, 1, 32))
    blocks = load_orbital_blocks(
        _FixedWfn(np.zeros((1, 3)), flat_idx[None], coeff_c), energy,
        mesh=cpu_mesh_1x1, grid=grid, per_orbital_bytes=1.0, cap_bytes=float(width),
    )
    for pair_real in (False, True):
        blocks._real_gamma_ok = pair_real
        bto._tables_chunk_scan_program.cache_clear()
        th, _, _, _, _ = blocks.tables(sets, ham, n_at_padded=n_at, return_diag=True)
        jax.block_until_ready(th)
        assert bto._tables_chunk_scan_program.cache_info().currsize == 1

    # 2. Arch P-G Crystal to_host -> to_device -> to_host -> release round-trip.
    idx_h = p_idx.copy()
    pos_h = np.zeros((n_at, n_s, 3), dtype=np.float64)
    cnt_h = np.full(n_at, n_s, dtype=np.int32)
    proj_c = bto.sharded_projectors_from_host(
        idx_h, pos_h, rng.standard_normal((n_at, n_beta, n_s)), coup, cnt_h,
        mesh=cpu_mesh_1x1, couplings_is_real=True,
    )
    ham_c = btm.Hamiltonian(btm.box_momenta_device(grid, cart), jnp.asarray(cart),
                            jnp.asarray(rng.standard_normal(grid)), proj_c)
    atoms_sh = build_sharded_atoms(
        idx_h, rng.standard_normal((n_at, n_s, 4)), cnt_h,
        cpu_mesh_1x1, grid=grid, n_atoms=n_at,
    )
    g_grid_c = S2ZetaGrid.from_cutoff(grid, cart, 4.0, 1, long_waves=1.5)
    g_tab_c = g_grid_c.device_tables(cpu_mesh_1x1)
    osets_c = build_orbital_sets_g(
        everywhere(th[:1], cpu_mesh_1x1), None, None, g_grid_c, g_tab_c,
        mesh=cpu_mesh_1x1, long_waves=1.5, alias_free=False, theta_is_g=False, kernels_sharded=False,
    )
    levels = Levels(energy, energy, occ, occ, None, 0.5, 2.0, n_b, n_b, 2.0)
    crys = Crystal(grid, levels, None, ham_c, atoms_sh, osets_c, None, 1.5,
                   g_grid=g_grid_c, g_tables=g_tab_c, _atom_positions_host=pos_h)
    crys.to_host()
    assert crys.sets == [] and crys.g_tables is None and crys.hamiltonian.g_cart is None
    crys.to_device(cpu_mesh_1x1)
    assert crys.g_tables is not None and crys.hamiltonian.g_cart is not None
    np.testing.assert_array_equal(np.asarray(crys.atoms.index)[:n_at], idx_h)
    crys.to_host()
    crys.to_device(cpu_mesh_1x1)
    crys.release()
    assert crys.hamiltonian is None and crys.atoms is None

    # 3. Fused build_dft_potentials matches unfused build_ionic_and_core + compute_V_scf_from_V_loc
    #    on a mixed multi-species system (different msh lengths + mixed has_nlcc True/False) in 3D & 2D.
    for name in ("fixture/H.upf", "fixture_na/Na.upf"):
        shutil.copy(FIXTURES / name, tmp_path)
    pseudos = load_pseudopotentials(str(tmp_path))
    sp_base = extract_species(pseudos)
    # Inject synthetic smooth NLCC on one species (Na) while keeping H without NLCC and different msh!
    sp_mixed = []
    for sp in sp_base:
        if sp.z_atomic == 11:
            rc_syn = 0.05 * np.exp(-2.0 * sp.r ** 2)
            sp_mixed.append(dataclasses.replace(sp, has_nlcc=True, rho_core_r=rc_syn))
        else:
            sp_mixed.append(sp)
    a_cell = 6.5
    fg = (8, 8, 8)
    blat = 2.0 * np.pi / a_cell
    bvec = np.eye(3, dtype=np.float64)
    bdot = (blat ** 2) * np.eye(3, dtype=np.float64)
    mf = SimpleNamespace(
        fft_grid=fg, nspinor=1, spinorbit=False, bvec=bvec, bdot=bdot, blat=blat,
        ecutwfc=6.0, ecutrho=24.0, cell_volume=a_cell ** 3,
        atom_types=np.array([1, 11, 1]),
        atom_crys=np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.3, 0.8, 0.7]]),
    )
    rho_test = jnp.asarray(0.02 + 0.01 * np.abs(rng.standard_normal(fg)), dtype=jnp.float64)
    for trunc in (False, True):
        v_loc_ref, rc_ref, rcg_ref = ig.build_ionic_and_core(
            mf, pseudos, fg, truncation_2d=trunc, need_core=True, species_list=sp_mixed)
        v_scf_ref = dft_ops.compute_V_scf_from_V_loc(
            v_loc_ref, rho_test, rc_ref, rcg_ref, None,
            jnp.asarray(bdot), jnp.asarray(bvec), jnp.asarray(blat), truncation_2d=trunc)
        v_scf_got, v_loc_got, _ = scf_pot.build_dft_potentials(
            mf, pseudos, rho_test, truncation_2d=trunc, build_vnl=False,
            verbose=False, species_list=sp_mixed)
        np.testing.assert_allclose(np.asarray(v_loc_got), np.asarray(v_loc_ref), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(v_scf_got), np.asarray(v_scf_ref), rtol=1e-13, atol=1e-13)

    # 4. Branchless _build_atoms_z_batch_program (both use_eigts=True and False) + all_couplings.
    setup = build_vnl_setup(mf, pseudos=pseudos, nspinor=1, q_max=1.02 * np.sqrt(24.0),
                            derivatives=False, build_compact=False, species_list=sp_base,
                            print_fn=lambda _: None)
    rows = _ProjectorRows.of(setup, fg, blat * bvec, 24.0)
    coup_all = rows.all_couplings(3)
    for a in range(3):
        np.testing.assert_array_equal(coup_all[a], rows.atom(a)[1])
    # Force use_eigts=False via artificially tiny eigts_half and verify exact match with use_eigts=True.
    z_eigts, _ = rows.atoms_batch([0, 1, 2])
    setup_small = dataclasses.replace(setup, eigts_half=(0, 0, 0))
    rows_direct = _ProjectorRows(setup_small, rows.owner, rows.block, rows.n_beta, rows.g, rows.ramp)
    z_direct, _ = rows_direct.atoms_batch([0, 1, 2])
    np.testing.assert_allclose(np.asarray(z_eigts), np.asarray(z_direct), rtol=1e-13, atol=1e-13)
    z_ref = np.asarray(build_vnl_kdata_from_kvec(np.zeros(3), rows.g, setup).Z) * rows.ramp
    got_op = sum(np.einsum("xg,stxy,yh->sgth", np.conj(np.asarray(z_eigts[a])), coup_all[a],
                           np.asarray(z_eigts[a])) for a in range(3))
    want_op = np.einsum("xg,stxy,yh->sgth", np.conj(z_ref),
                        np.asarray(build_dense_E_super(setup)), z_ref)
    np.testing.assert_allclose(got_op, want_op, atol=1e-12 * np.abs(want_op).max())


def test_read_levels_mp1_negative_lobes_and_multiplet_closed_window(monkeypatch):
    """P0 MP1 fix: negative MP1 smearing lobes above E_F are kept and levels.window is multiplet-closed."""
    from common.units import RYD_TO_EV
    from gw import _bank_quadrature
    from gw.band_tail_crystal import TRIAL_WINDOW_EV, read_levels

    n_k, n_logical = 2, 12
    reach = TRIAL_WINDOW_EV / RYD_TO_EV
    # Bands 0..3 occupied (-0.4..0.0 Ry), band 4 empty (+0.1 Ry) with negative MP1 lobe,
    # band 5 empty (+0.25 Ry) with tiny negative MP1 lobe (-2e-4),
    # bands 6 & 7 form an exact degenerate doublet straddling bottom + reach!
    bottom = 0.1
    e_row = np.array([
        -0.4, -0.2, -0.1, 0.0, 0.1, 0.25,
        bottom + reach - 2.0e-8, bottom + reach + 2.0e-8,
        1.5, 2.0, 2.5, 3.0,
    ], dtype=np.float64)
    energy = np.tile(e_row, (n_k, 1))
    f = np.zeros_like(energy)
    f[:, :4] = 1.0
    f[:, 4] = -0.02
    f[:, 5] = -2.0e-4   # negative MP1 lobe above E_F (|f| > 1e-10)
    scf = np.ones((n_k, 4), dtype=np.float64)
    wfn = SimpleNamespace(nbands=n_logical, physical_density_occupations=lambda k: scf)
    wfns = SimpleNamespace(slices=SimpleNamespace(b4_logical=n_logical))
    monkeypatch.setattr(
        _bank_quadrature, "response_weights",
        lambda *_: (energy, f, 1.0 - f, 0.0, dict(band_start=0, band_stop=n_logical)),
    )
    meta = SimpleNamespace(b_id_4_sigma_user=n_logical)

    # 1. With n_external=0: band 5 (negative MP1 lobe) MUST be retained (n_occ == 6 > 4).
    lv0 = read_levels(wfns, wfn, meta, n_external=0)
    assert lv0.energy.shape[1] == 6
    assert lv0.occupation[0, 5] == pytest.approx(-2.0e-4)
    assert lv0.top_ry == pytest.approx(0.0)
    # edge_ry is measured from kept_top (band 5 = 0.25 Ry), NOT just top_ry (0.0 Ry).
    assert lv0.edge_ry == pytest.approx(3.0 - 0.25)

    # 2. With n_external=8: degenerate doublet (bands 6 & 7) straddling TRIAL_WINDOW_EV is kept intact!
    lv8 = read_levels(wfns, wfn, meta, n_external=8)
    assert lv8.window is not None
    assert lv8.window[0, 6] > 0.0 and lv8.window[0, 7] > 0.0


def test_read_levels_five_moments_edge_is_the_mean_of_the_first_omitted_band(monkeypatch):
    """Five moments: the omitted spectrum begins at the mean over k of the first omitted band, not at the lowest stored top."""
    from common.units import RYD_TO_EV
    from gw import _bank_quadrature
    from gw.band_tail_crystal import read_levels

    stored = np.array([[-0.5, 0.0, 0.2, 1.4], [-0.6, -0.1, 0.4, 2.0]])          # one filled band pair, two k points
    file = np.concatenate([stored, [[2.4], [3.0]]], axis=1)
    f = np.tile([1.0, 1.0, 0.0, 0.0], (2, 1))
    slices = SimpleNamespace(slices=SimpleNamespace(b4_logical=4))
    meta = SimpleNamespace(b_id_4_sigma_user=4)
    monkeypatch.setattr(_bank_quadrature, "response_weights",
                        lambda *_: (stored, f, 1.0 - f, 0.0, dict(band_start=0, band_stop=4)))

    def levels(five, energies):
        wfn = SimpleNamespace(nbands=energies.shape[1], energies=energies[None], kweights=np.array([0.25, 0.75]),
                              physical_density_occupations=lambda k: np.ones((2, 2)))
        return read_levels(slices, wfn, meta, n_external=3, five=five)

    four, five = levels(False, file), levels(True, file)
    assert four.edge_ry == pytest.approx(1.4)
    assert five.edge_ry == pytest.approx(0.25 * 2.4 + 0.75 * 3.0)
    assert five.first_ry == pytest.approx(five.edge_ry - 0.2)                      # from the lowest empty level
    # The file ends with the stored bands: mean of the highest one.
    assert levels(True, stored).edge_ry == pytest.approx(1.7)
    # Few bands: the states whose average fixes the trial functions end 5 eV below the omitted ones.
    top = five.energy[:, :3][five.window[:, :3] > 0.0].max()
    assert 1.4 - top >= 5.0 / RYD_TO_EV


def test_load_orbital_blocks_reuses_retained_psi_g_nondestructively(
    sodium, cpu_mesh_1x1, monkeypatch,
):
    """Zero-disk-read reuse of Stage 1 retained psi_G leaves Stage 3 Hartree's spill intact."""
    from gw import hartree
    from wfn_loader import IBZRows

    wfn, energy_full, _ = sodium
    sym = wfn.symmetry()
    k_spec, kvecs_w, nk_star = hartree.star_wedge_kspec(wfn, sym)
    nb_ret = 8
    psi_ibz = jnp.asarray(
        wfn.load_process_local(bands=(0, nb_ret), k=IBZRows(tuple(range(wfn.nkpts))), as_numpy=True),
        dtype=jnp.complex128,
    )
    hartree.retain_occupied_psi_G(
        wfn=wfn, k_domain="ibz", nb_logical=nb_ret,
        bispinor=False, bispinor_lift=None, mesh=cpu_mesh_1x1, psi_G=psi_ibz,
    )
    try:
        def _forbid_disk(*_a, **_kw):
            raise AssertionError("load_orbital_blocks must reuse retained psi_G without disk reads")

        with monkeypatch.context() as mp:
            mp.setattr(wfn, "load_process_local", _forbid_disk)
            mp.setattr(wfn, "load", _forbid_disk)
            blocks = load_orbital_blocks(
                wfn, energy_full[:nk_star, :6], mesh=cpu_mesh_1x1, grid=tuple(int(n) for n in wfn.fft_grid),
                per_orbital_bytes=1.0, k_spec=k_spec,
            )
            assert not hasattr(blocks, "own")
            psi_acq, owns = blocks.acquire_resident_psi_g(6, keep_cached=False)
        # Verify acquired band-sharded coefficients match retained psi_G bit-for-bit (0 disk reads!).
        rows = (np.arange(wfn.nkpts) if k_spec == "ibz" else np.asarray(k_spec.rows))
        ref_np = np.asarray(psi_ibz)[rows, :6]
        np.testing.assert_array_equal(np.asarray(psi_acq)[:, :6], ref_np)
        if owns:
            psi_acq.delete()

        # Stage 2 blocks.values() ALSO reuses retained psi_G with zero disk reads!
        grid_na = tuple(int(n) for n in wfn.fft_grid)
        ham_loc = btm.Hamiltonian(
            btm.box_momenta_device(grid_na, np.eye(3)), jnp.eye(3), jnp.zeros(grid_na), None)
        pull_zero = jnp.zeros((2, btm.N_LEFT, btm.N_ORB, int(np.prod(grid_na))), dtype=jnp.float64)
        with monkeypatch.context() as mp:
            mp.setattr(wfn, "load_process_local", _forbid_disk)
            mp.setattr(wfn, "load", _forbid_disk)
            vals_st2 = blocks.values(pull_zero, ham_loc, n_bands=4)
        assert vals_st2.shape == (2, nk_star, 4)

        # Stage 3 Hartree MUST still be able to consume the intact retained psi_G afterwards!
        consumed = hartree._consume_retained_psi_G(
            wfn=wfn, k_spec=k_spec, nb_load=6,
            bispinor=False, bispinor_lift=None, mesh=cpu_mesh_1x1,
        )
        assert consumed is not None
        np.testing.assert_allclose(np.asarray(consumed)[:, :6], ref_np, atol=0.0)
    finally:
        hartree.clear_retained_psi_G()


def test_build_crystal_ibz_k_star_vs_full_bz_parity_on_sodium(sodium, cpu_mesh_1x1):
    """End-to-end build_crystal(sym=sym) vs full-BZ (sym=None) parity on Na 3x3x3 BCC metal."""
    from gw import band_tail_fields as btf
    from gw.band_tail_crystal import Levels, build_crystal
    from gw.band_tail_orbitals import ShardedProjectors
    from symmetry_maps import symmetrize_scalar_fft_field

    wfn, energy, scf = sodium
    sym = wfn.symmetry()
    grid = tuple(int(n) for n in wfn.fft_grid)
    meta = SimpleNamespace(sys_dim=3, fft_grid=grid)
    config = SimpleNamespace(input_dir=str(FIXTURES / "fixture_na"),
                             _pseudo_dir=str(FIXTURES / "fixture_na"))
    n = scf.shape[1]
    win = np.ones_like(scf)
    win *= scf.shape[0] / win.sum()
    levels = Levels(
        energy, energy[:, :n], scf, scf, win,
        float(energy[scf > 1e-3].max()), 3.0, energy.shape[1], energy.shape[1], 3.0,
    )
    r_full, r_ibz = dict(seconds={}), dict(seconds={})
    c_full = build_crystal(wfn, meta, config, levels, mesh_xy=cpu_mesh_1x1, receipt=r_full, sym=None)
    c_ibz = build_crystal(wfn, meta, config, levels, mesh_xy=cpu_mesh_1x1, receipt=r_ibz, sym=sym)
    try:
        assert r_full["k_star_used"] is False and r_full["nk_star"] == 27
        assert r_ibz["k_star_used"] is True and r_ibz["nk_star"] == 4 and r_ibz["nk_full"] == 27
        assert c_ibz.k_star is not None and c_ibz.k_star.needs_spatial_sym is True
        # Verify Arch P-G types & zero host orbital bytes parked!
        assert isinstance(c_full.sets[0], btf.OrbitalSetG) and isinstance(c_ibz.sets[0], btf.OrbitalSetG)
        assert isinstance(c_full.atoms, btf.ShardedAtoms) and isinstance(c_ibz.atoms, btf.ShardedAtoms)
        assert isinstance(c_full.hamiltonian.projectors, ShardedProjectors)
        assert not hasattr(c_full.blocks, "own") and not hasattr(c_ibz.blocks, "own")
        assert c_full.atom_positions_for_waves() is not None
        assert c_ibz.atom_positions_for_waves() is not None
        # V_scf parity against symmetrized full-BZ V_scf.
        v_full_sym = np.asarray(symmetrize_scalar_fft_field(np.asarray(c_full.hamiltonian.v_scf), sym))
        np.testing.assert_allclose(
            np.asarray(c_ibz.hamiltonian.v_scf), v_full_sym,
            rtol=1e-7, atol=1e-8,
        )
        # Reconstruct 66-ch real-space fields on S_{2 zeta}: scalar density/p channels match < 1e-11!
        for s_idx in range(2):
            th_full_66 = np.asarray(c_full.sets[s_idx].to_rbox_66(cpu_mesh_1x1))
            th_ibz_66 = np.asarray(c_ibz.sets[s_idx].to_rbox_66(cpu_mesh_1x1))
            # Channel 0 (theta[0,0]) and channel 1 (theta[0,1]) are exact scalar fields -> < 1e-11!
            for ch_s in (0, 1):
                f_sym = np.asarray(symmetrize_scalar_fft_field(th_full_66[ch_s].reshape(grid), sym)).ravel()
                np.testing.assert_allclose(
                    th_ibz_66[ch_s], f_sym,
                    rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(f_sym).max())),
                )
            # Channel 65 (co[0] = low_pass(theta[0,1] + atom_c[0])) is the ~1e-4 cancellation residual.
            co0_sym = np.asarray(symmetrize_scalar_fft_field(th_full_66[65].reshape(grid), sym)).ravel()
            np.testing.assert_allclose(
                th_ibz_66[65], co0_sym,
                atol=1e-4 * max(1.0, float(np.abs(th_full_66[1]).max())),
            )
            # Full nonlocal kernel operator B @ K @ B^T on atom sphere matches within _KERNEL_TOL.
            bf = np.asarray(c_full.atoms.basis)[:c_full.atoms.n_atoms]
            bi = np.asarray(c_ibz.atoms.basis)[:c_ibz.atoms.n_atoms]
            kf = np.asarray(c_full.sets[s_idx].kernel)[:c_full.atoms.n_atoms]
            ki = np.asarray(c_ibz.sets[s_idx].kernel)[:c_ibz.atoms.n_atoms]
            idx_f = np.asarray(c_full.atoms.index)[0]
            idx_i = np.asarray(c_ibz.atoms.index)[0]
            if np.array_equal(np.sort(idx_f), np.sort(idx_i)):
                pos_f = {int(v): p for p, v in enumerate(idx_f)}
                perm_fi = np.array([pos_f[int(v)] for v in idx_i], dtype=np.int32)
                for kap in range(3):
                    op_f = bf[0, perm_fi] @ kf[0, kap] @ bf[0, perm_fi].T
                    op_i = bi[0] @ ki[0, kap] @ bi[0].T
                    rel_frob = float(np.linalg.norm(op_i - op_f) / max(1.0e-30, float(np.linalg.norm(op_f))))
                    assert rel_frob < 1e-2, f"set {s_idx} kap {kap} rel_frob={rel_frob:.3e}"
        # Residual and nonlocal energy parity (within _KERNEL_TOL = 1e-5)
        assert abs(r_ibz["hamiltonian_residual_ry"]) < 1e-3
        assert r_ibz["hamiltonian_residual_rms_ry"] == pytest.approx(r_full["hamiltonian_residual_rms_ry"], rel=1e-3)
        assert r_ibz["nonlocal_energy_ry"] == pytest.approx(r_full["nonlocal_energy_ry"], rel=1e-3)
        assert r_ibz["orbital_remainder_ry"] == pytest.approx(r_full["orbital_remainder_ry"], rel=1e-3)
    finally:
        c_full.release()
        c_ibz.release()


def test_too_few_local_functions_are_refused(sodium, cpu_mesh_1x1, monkeypatch):
    """``build_crystal`` records how much of the orbitals' weight the local functions of an atom leave out, and refuses to
    go on where that is more than ten times ``orbital_tol``."""
    from gw import band_tail_moments as btm
    from gw.band_tail_crystal import Levels, build_crystal

    wfn, energy, scf = sodium
    meta = SimpleNamespace(sys_dim=3, fft_grid=tuple(int(n) for n in wfn.fft_grid))
    config = SimpleNamespace(input_dir=str(FIXTURES / "fixture_na"), _pseudo_dir=str(FIXTURES / "fixture_na"))
    n, win = scf.shape[1], np.full(scf.shape, 1.0 / scf.shape[1])
    levels = Levels(energy, energy[:, :n], scf, scf, win, float(energy[scf > 1e-3].max()), 3.0,
                    energy.shape[1], energy.shape[1], 3.0)

    def left_out_after(refused: bool) -> float:
        receipt = dict(seconds={})
        build = functools.partial(build_crystal, wfn, meta, config, levels, mesh_xy=cpu_mesh_1x1, receipt=receipt, sym=None,
                                  orbital_tol=1e-5)
        if refused:
            with pytest.raises(ValueError, match=r"GATE w_band_tail_orbitals: got: .* of the orbital weight .*\._SUMS"):
                build()
        else:
            build().release()
        return receipt["orbital_weight_left_out"]
    assert left_out_after(refused=False) <= 1e-5
    monkeypatch.setattr(btm, "_SUMS", 4)
    assert left_out_after(refused=True) > 1e-4


def test_arch_pg_sharded_projectors_k_streaming_and_slim_crystal_lifecycle(
    sodium, cpu_mesh_1x1, cpu_mesh_2x2, monkeypatch,
):
    """Verify: (1) ShardedProjectors (both hoisted and chunk-streamed >64 MiB) matches replicated
    Projectors <1e-12 with 1/P beta shard bytes, (2) k-chunked streaming (k_chunk=1) matches
    resident execution <1e-13 for rho_from_wfns, tables(g_grid), values, and values_from_g, and
    (3) slim Crystal.to_host()/to_device() drops g_cart, g_tables, Wyckoff atoms.basis, and parks
    0 blocks.own bytes."""
    import common.collectives as collectives
    from gw import band_tail_fields as btf, band_tail_orbitals as bto
    from gw.band_tail_crystal import (
        Levels, _compute_density_via_qsgw, build_crystal,
    )

    # 1. ShardedProjectors hoisted + streamed vs replicated btm.Projectors on cpu_mesh_2x2!
    wfn_m = _Wfn(n_k=2, n_b=7, ns=1, n=8, seed=77)
    rng = np.random.default_rng(78)
    grid_m = wfn_m.grid
    n_r_m = int(np.prod(grid_m))
    energy_m = np.sort(rng.uniform(-1.0, 1.5, size=(2, 7)), axis=1)
    occ_m = rng.uniform(0.1, 1.0, size=(2, 7))
    cart_m = 0.7 * np.eye(3, dtype=np.float64)
    n_at, n_s, n_beta = 6, 10, 3
    at_idx = np.stack([rng.choice(n_r_m, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    at_pos = rng.uniform(-0.3, 0.3, size=(n_at, n_s, 3))
    beta_np = rng.standard_normal((n_at, n_beta, n_s))
    cm = rng.standard_normal((n_at, n_beta, n_beta))
    coup_np = (0.5 * (cm + np.swapaxes(cm, -1, -2)))[:, None, None].astype(np.complex128)
    counts_np = np.full(n_at, n_s, dtype=np.int32)
    v_scf_m = jnp.asarray(rng.standard_normal(grid_m))
    g_cart_m = btm.box_momenta_device(grid_m, cart_m)

    proj_rep = btm.Projectors(
        jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(beta_np),
        jnp.asarray(coup_np), jnp.asarray(btm.cover_table(at_idx, counts_np, n_r_m)),
        couplings_is_real=True,
    )
    proj_sh = bto.sharded_projectors_from_host(
        at_idx, at_pos, beta_np, coup_np, counts_np, mesh=cpu_mesh_2x2, couplings_is_real=True,
    )
    # Verify O(N_at / P) sharding of beta!
    assert proj_sh.beta.sharding.shard_shape(proj_sh.beta.shape)[0] == (
        proj_sh.beta.shape[0] // int(cpu_mesh_2x2.size)
    )
    ham_rep = btm.Hamiltonian(g_cart_m, jnp.asarray(cart_m), v_scf_m, proj_rep)
    ham_sh = btm.Hamiltonian(g_cart_m, jnp.asarray(cart_m), v_scf_m, proj_sh)

    b_ref = load_orbital_blocks(wfn_m, energy_m, mesh=cpu_mesh_1x1, grid=grid_m, per_orbital_bytes=1.0)
    b_sh = load_orbital_blocks(wfn_m, energy_m, mesh=cpu_mesh_2x2, grid=grid_m, per_orbital_bytes=1.0)
    th_ref, sp_ref, u_ref = b_ref.tables([occ_m], ham_rep, n_at_padded=n_at)
    pull_r = jnp.asarray(rng.standard_normal((2, btm.N_LEFT, btm.N_ORB, n_r_m)))
    val_ref = b_ref.values(pull_r, ham_rep)

    for cap_proj in (64 << 20, 1):
        with monkeypatch.context() as mp:
            mp.setattr(bto, "_PROJ_HOIST_CAP_BYTES", cap_proj)
            th_got, sp_got, u_got = b_sh.tables([occ_m], ham_sh, n_at_padded=n_at, k_chunk=1)
            u_got = u_got.read(0, n_at)
            val_got = b_sh.values(pull_r, ham_sh, k_chunk=1)
        np.testing.assert_allclose(np.asarray(th_got), np.asarray(th_ref), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sp_got, sp_ref, rtol=1e-12, atol=1e-12)
        u_ref_kb = b_ref.from_slots(np.moveaxis(np.asarray(u_ref.read(0, n_at)), 2, -1))
        u_got_kb = b_sh.from_slots(np.moveaxis(np.asarray(u_got), 2, -1))
        np.testing.assert_allclose(u_got_kb, u_ref_kb, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(val_got, val_ref, rtol=1e-12, atol=1e-12)

    # 2. Direct G-space theta_G + values_from_g + k_chunk=1 streaming parity on cpu_mesh_2x2!
    e_full_m = float(np.max(np.sum(np.asarray(g_cart_m) ** 2, axis=0))) + 1.0
    g_grid_m = btf.S2ZetaGrid.from_cutoff(grid_m, cart_m, 0.25 * e_full_m, int(cpu_mesh_2x2.size))
    g_tab_m = g_grid_m.device_tables(cpu_mesh_2x2)
    th_g_res, sp_g_res, _ = b_sh.tables([occ_m], ham_sh, g_grid=g_grid_m, g_tables=g_tab_m, k_chunk=2)
    th_g_str, sp_g_str, _ = b_sh.tables([occ_m], ham_sh, g_grid=g_grid_m, g_tables=g_tab_m, k_chunk=1)
    np.testing.assert_allclose(np.asarray(th_g_str), np.asarray(th_g_res), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sp_g_str, sp_g_res, rtol=1e-13, atol=1e-13)
    # Build table_eval_g from pull_r and compare values_from_g (ch_chunk=8) vs exact values(pull_r)!
    p_hat = np.fft.fftn(np.asarray(pull_r).reshape(2, btm.N_LEFT, btm.N_ORB, *grid_m), axes=(-3, -2, -1), norm="forward")
    gi = g_grid_m.g_int_all
    p_g_all = p_hat[:, :, :, gi[:, 0] % grid_m[0], gi[:, 1] % grid_m[1], gi[:, 2] % grid_m[2]]
    p_rr = (p_g_all.real - p_g_all.imag).transpose(3, 0, 1, 2)
    p_rr[g_grid_m.n_2z:] = 0.0
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P
    table_g_sh = device_put_process_local(
        np.ascontiguousarray(p_rr), NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None, None)))
    val_from_g = b_sh.values_from_g(table_g_sh, g_grid_m, g_tab_m, ham_sh, n_bands=5, ch_chunk=8, k_chunk=1)
    np.testing.assert_allclose(val_from_g, val_ref[:, :, :5], rtol=1e-12, atol=1e-12)

    # 3. End-to-end build_crystal on 4-device cpu_mesh_2x2 vs cpu_mesh_1x1 + slim to_host/to_device!
    wfn, energy, scf = sodium
    sym = wfn.symmetry()
    grid = tuple(int(n) for n in wfn.fft_grid)
    meta = SimpleNamespace(sys_dim=3, fft_grid=grid)
    config = SimpleNamespace(input_dir=str(FIXTURES / "fixture_na"),
                             _pseudo_dir=str(FIXTURES / "fixture_na"))
    n = scf.shape[1]
    levels = Levels(
        energy, energy[:, :n], scf, scf, None,
        float(energy[scf > 1e-3].max()), 3.0, energy.shape[1], energy.shape[1], 3.0,
    )
    r1, r4 = dict(seconds={}), dict(seconds={})
    c1 = build_crystal(wfn, meta, config, levels, mesh_xy=cpu_mesh_1x1, receipt=r1, sym=sym)
    c4 = build_crystal(wfn, meta, config, levels, mesh_xy=cpu_mesh_2x2, receipt=r4, sym=sym)
    try:
        assert r4["hamiltonian_residual_ry"] == pytest.approx(r1["hamiltonian_residual_ry"], abs=1e-11)
        assert r4["nonlocal_energy_ry"] == pytest.approx(r1["nonlocal_energy_ry"], abs=1e-11)
        assert not hasattr(c4.blocks, "own")
        # Verify k_chunk=1 streaming density matches resident density < 1e-13!
        scf_w = levels.scf_occupation[c4.k_star.rep_full_k]
        kw_w = c4.k_star.star_counts / float(c4.k_star.nk_full)
        rho_res = np.asarray(_compute_density_via_qsgw(
            c4.blocks, scf_w, kw_w, wfn=wfn, mesh_xy=cpu_mesh_2x2,
            grid=grid, spin_deg=2.0, k_star=c4.k_star, k_chunk=len(scf_w),
        ))
        c4.blocks.release_device_cache()
        rho_str = np.asarray(_compute_density_via_qsgw(
            c4.blocks, scf_w, kw_w, wfn=wfn, mesh_xy=cpu_mesh_2x2,
            grid=grid, spin_deg=2.0, k_star=c4.k_star, k_chunk=1,
        ))
        np.testing.assert_allclose(rho_str, rho_res, rtol=1e-13, atol=1e-13)

        # Slim Crystal.to_host(): drops g_cart, g_tables, Wyckoff atoms.basis; 0 blocks.own bytes!
        basis_before = np.asarray(c4.atoms.basis)[:c4.atoms.n_atoms].copy()
        est_bytes = c4.park_host_bytes(cpu_mesh_2x2)
        with monkeypatch.context() as mp:
            mp.setattr(collectives, "_is_cpu_array", lambda _a: False)
            parked = c4.to_host()
        assert c4.hamiltonian.g_cart is None
        assert c4.g_tables is None
        assert c4.atoms.basis is None and c4._wyckoff_basis_reps is not None
        assert not hasattr(c4.blocks, "own")
        assert est_bytes > 0.0 and parked > 0

        c4.to_device(cpu_mesh_2x2)
        assert c4.hamiltonian.g_cart is not None and c4.g_tables is not None
        assert c4.atoms.basis is not None
        np.testing.assert_allclose(
            np.asarray(c4.atoms.basis)[:c4.atoms.n_atoms], basis_before, rtol=1e-15, atol=1e-15,
        )
    finally:
        c1.release()
        c4.release()


def test_two_regime_compressed_tables_streaming_and_reference_parity(cpu_mesh_1x1, cpu_mesh_2x2):
    """Verify <1e-13 parity between reference (5,16), Regime A (fast compressed R-space carry),
    and Regime B (forced acc_cap_bytes=1 zero-O(N_r) sharded theta_G streaming) for BOTH
    alias_free=True (ch42) and alias_free=False (ch65), on BOTH 1x1 and 2x2 CPU meshes, plus
    extract_channels_chunk and unpack_compressed_theta_to_5x16."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw import band_tail_fields as btf, band_tail_orbitals as bto

    rng = np.random.default_rng(20261229)
    grid = (10, 10, 10)
    n_r = int(np.prod(grid))
    cart = np.array([[0.72, 0.05, 0.0], [0.02, 0.68, -0.04], [0.0, 0.03, 0.75]], dtype=np.float64)
    # Alias-free WFN sphere (|g| <= 2 -> span = 4, 2*span = 8 < 10).
    g_wfn = np.array(
        [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)
         if i * i + j * j + k * k <= 4],
        dtype=np.int32,
    )
    box_idx = np.ravel_multi_index(tuple((g_wfn % np.asarray(grid)).T), grid).astype(np.int32)
    assert btf.is_alias_free_wfn_grid(box_idx[None], grid) is True

    n_k, n_b, ns = 2, 6, 1
    k_vecs = np.array([[0.0, 0.0, 0.0], [0.21, -0.34, 0.17]], dtype=np.float64)
    cells = np.broadcast_to(box_idx[None, :], (n_k, len(box_idx))).copy()
    coeff = rng.standard_normal((n_k, n_b, ns, len(box_idx))) + 1j * rng.standard_normal(
        (n_k, n_b, ns, len(box_idx)))
    coeff /= np.sqrt(np.sum(np.abs(coeff) ** 2, axis=(-1, -2), keepdims=True))
    energy = np.sort(rng.uniform(-0.8, 1.2, size=(n_k, n_b)), axis=1)
    occ = rng.uniform(0.15, 1.0, size=(n_k, n_b))
    win = rng.uniform(0.05, 0.9, size=(n_k, n_b))
    sets = [occ, win]

    n_at, n_s, n_beta, rank = 4, 12, 2, 3
    at_idx = np.stack([rng.choice(n_r, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    at_pos = rng.uniform(-0.3, 0.3, size=(n_at, n_s, 3))
    beta_np = rng.standard_normal((n_at, n_beta, n_s))
    cm = rng.standard_normal((n_at, n_beta, n_beta))
    coup_np = (0.5 * (cm + np.swapaxes(cm, -1, -2)))[:, None, None].astype(np.complex128)
    counts_np = np.full(n_at, n_s, dtype=np.int32)
    v_scf = jnp.asarray(rng.standard_normal(grid))
    g_cart = btm.box_momenta_device(grid, cart)
    basis_np = rng.standard_normal((n_at, n_s, rank))
    kr = rng.standard_normal((2, 3, n_at, rank, rank))
    ker_np = 0.5 * (kr + np.swapaxes(kr, -1, -2))
    long_waves = 1.6
    e_full = float(np.max(np.sum(np.asarray(g_cart) ** 2, axis=0))) + 1.0

    # Verify btm.extract_channels_chunk and btm.add_tables_compressed against btm.add_tables directly.
    proj_rep = btm.Projectors(
        jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(beta_np),
        jnp.asarray(coup_np), jnp.asarray(btm.cover_table(at_idx, counts_np, n_r)),
        couplings_is_real=True,
    )
    ham_rep = btm.Hamiltonian(g_cart, jnp.asarray(cart), v_scf, proj_rep)
    g0 = btm.orbital_functions(
        jnp.asarray(coeff[1]), jnp.asarray(cells[1]), jnp.asarray(k_vecs[1]), jnp.asarray(energy[1]), ham_rep,
    )
    w0 = jnp.asarray(np.stack([occ[1], win[1]], axis=0))
    th_ref0, sp_ref0 = btm.add_tables(jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros(2), g0, w0)
    for mode in ("ch42", "ch65", "full80"):
        n_ch = btm.THETA_MODE_CHANNELS[mode]
        th_c, sp_c = btm.add_tables_compressed(jnp.zeros((2, n_ch, n_r)), jnp.zeros(2), g0, w0, mode=mode)
        np.testing.assert_allclose(np.asarray(sp_c), np.asarray(sp_ref0), rtol=1e-14, atol=1e-14)
        pieces = [
            btm.extract_channels_chunk(g0, w0, c0, min(c0 + 7, n_ch), mode=mode)
            for c0 in range(0, n_ch, 7)
        ]
        np.testing.assert_allclose(
            np.asarray(jnp.concatenate(pieces, axis=1)), np.asarray(th_c), rtol=1e-14, atol=1e-14,
        )
        if mode == "full80":
            np.testing.assert_allclose(
                np.asarray(th_c).reshape(2, btm.N_LEFT, btm.N_ORB, n_r), np.asarray(th_ref0),
                rtol=1e-14, atol=1e-14,
            )

    wfn_stub = _FixedWfn(k_vecs, cells, coeff)
    for mesh in (cpu_mesh_1x1, cpu_mesh_2x2):
        p_sz = int(mesh.size)
        proj_sh = bto.sharded_projectors_from_host(
            at_idx, at_pos, beta_np, coup_np, counts_np, mesh=mesh, couplings_is_real=True,
        )
        ham_sh = btm.Hamiltonian(g_cart, jnp.asarray(cart), v_scf, proj_sh)
        blocks = load_orbital_blocks(wfn_stub, energy, mesh=mesh, grid=grid, per_orbital_bytes=1.0)
        g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 0.25 * e_full, p_sz, long_waves=long_waves)
        g_tables = g_grid.device_tables(mesh)
        atoms_sh = btf.build_sharded_atoms(
            at_idx, basis_np, counts_np, mesh, grid=grid, n_atoms=n_at,
        )

        # Reference full (5, 16) R-space tables + explicit local_res.
        th_r_ref, sp_ref, u_ref, da_ref, dq_ref, lr_ref = blocks.tables(
            sets, ham_sh, n_at_padded=n_at, return_diag=True, return_local_res=True,
        )
        th_r_np = np.asarray(th_r_ref)
        lr_expected = np.mean(2.0 * th_r_np[:, 0, 15] - th_r_np[:, 0, 1], axis=-1)
        np.testing.assert_allclose(lr_ref, lr_expected, rtol=1e-13, atol=1e-13)

        for alias_free in (True, False):
            mode = "ch42" if alias_free else "ch65"
            n_ch = btm.THETA_MODE_CHANNELS[mode]
            ref_sets_g = btf.build_orbital_sets_g(
                th_r_np, ker_np, atoms_sh, g_grid, g_tables,
                mesh=mesh, long_waves=long_waves, alias_free=alias_free,
            )

            # Regime A: fast compressed R-space carry -> 1 G-reduction at end.
            bto._tables_chunk_scan_program.cache_clear()
            bto._tables_chunk_scan_g_program.cache_clear()
            th_a, sp_a, _, da_a, dq_a, lr_a = blocks.tables(
                sets, ham_sh, n_at_padded=n_at, return_diag=True, return_local_res=True,
                g_grid=g_grid, g_tables=g_tables, alias_free=alias_free,
                acc_cap_bytes=256 << 20, k_chunk=1,
            )
            assert bto._tables_chunk_scan_program.cache_info().currsize == 1
            assert bto._tables_chunk_scan_g_program.cache_info().currsize == 0
            assert th_a.shape == (g_grid.n_2z_pad, 2, n_ch)
            assert th_a.sharding.is_equivalent_to(NamedSharding(mesh, P(("x", "y"), None, None)), th_a.ndim)
            assert th_a.sharding.shard_shape(th_a.shape) == (g_grid.n_2z_loc, 2, n_ch)

            # Regime B: forced zero-O(N_r) sharded theta_G streaming (acc_cap_bytes=1).
            bto._tables_chunk_scan_program.cache_clear()
            bto._tables_chunk_scan_g_program.cache_clear()
            th_b, sp_b, u_b, da_b, dq_b, lr_b = blocks.tables(
                sets, ham_sh, n_at_padded=n_at, return_diag=True, return_local_res=True,
                g_grid=g_grid, g_tables=g_tables, alias_free=alias_free,
                acc_cap_bytes=1, k_chunk=1,
            )
            assert bto._tables_chunk_scan_program.cache_info().currsize == 0
            assert bto._tables_chunk_scan_g_program.cache_info().currsize == 1
            assert th_b.shape == (g_grid.n_2z_pad, 2, n_ch)
            assert th_b.sharding.is_equivalent_to(NamedSharding(mesh, P(("x", "y"), None, None)), th_b.ndim)
            assert th_b.sharding.shard_shape(th_b.shape) == (g_grid.n_2z_loc, 2, n_ch)

            # Regime B vs Regime A parity (< 1e-13 on theta_G, spill, u, da, dq, local_res).
            scale_th = max(1.0, float(np.abs(np.asarray(th_a)).max()))
            np.testing.assert_allclose(np.asarray(th_b), np.asarray(th_a), rtol=1e-13, atol=1e-13 * scale_th)
            np.testing.assert_allclose(sp_b, sp_a, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(da_b, da_a, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dq_b, dq_a, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(lr_b, lr_a, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(lr_a, lr_expected, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(
                np.asarray(u_b.read(0, n_at)), np.asarray(u_ref.read(0, n_at)), rtol=1e-13, atol=1e-13)

            # End-to-end build_orbital_sets_g parity vs reference (5, 16) OrbitalSetG.
            for tag, th_g in (("regimeA", th_a), ("regimeB", th_b)):
                sets_g = btf.build_orbital_sets_g(
                    th_g, ker_np, atoms_sh, g_grid, g_tables,
                    mesh=mesh, long_waves=long_waves, alias_free=alias_free, theta_is_g=True,
                )
                for s_i in range(2):
                    r_th = np.asarray(ref_sets_g[s_i].theta)
                    r_co = np.asarray(ref_sets_g[s_i].constant)
                    np.testing.assert_allclose(
                        np.asarray(sets_g[s_i].theta), r_th,
                        rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(r_th).max())),
                        err_msg=f"mesh={mesh.shape} {mode} {tag} set={s_i} theta",
                    )
                    np.testing.assert_allclose(
                        np.asarray(sets_g[s_i].constant), r_co,
                        rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(r_co).max())),
                        err_msg=f"mesh={mesh.shape} {mode} {tag} set={s_i} constant",
                    )
                    np.testing.assert_allclose(
                        np.asarray(sets_g[s_i].to_rbox_66(mesh)),
                        np.asarray(ref_sets_g[s_i].to_rbox_66(mesh)),
                        rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(r_th).max())),
                        err_msg=f"mesh={mesh.shape} {mode} {tag} set={s_i} to_rbox_66",
                    )

            # Verify unpack_compressed_theta_to_5x16 round-trip on rank-0 shard (< 1e-13).
            n_loc = int(g_grid.n_2z_loc)
            g_cart_r0 = jnp.asarray(g_grid.g_int_all[:n_loc].astype(np.float64) @ cart)
            part_r0 = jnp.asarray(g_grid.partner_loc_all[:n_loc])
            th_a_r0 = jnp.asarray(np.asarray(th_a)[:n_loc, 0])
            unp = btm.unpack_compressed_theta_to_5x16(
                th_a_r0, mode=mode, g_cart_loc=g_cart_r0, partner_loc=part_r0,
            )
            assert unp.shape == (n_loc, btm.N_LEFT, btm.N_ORB)
            re_comp, _ = btf.compress_theta_g_local(
                unp, jnp.zeros((n_loc, 3), dtype=jnp.float64), alias_free=alias_free,
            )
            np.testing.assert_allclose(
                np.asarray(re_comp), np.asarray(th_a_r0),
                rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(th_a_r0)).max())),
            )


def test_build_crystal_two_regime_streaming_parity_with_spatial_sym(
    sodium, cpu_mesh_1x1, cpu_mesh_2x2, monkeypatch,
):
    """End-to-end build_crystal(sym=sym) parity (<1e-13) between Regime A and forced Regime B
    (acc_cap_bytes=1) with need_spatial_sym=True on 1x1 and 2x2 meshes, for both ch42 and ch65."""
    from gw import band_tail_crystal as btc, band_tail_orbitals as bto
    from gw.band_tail_crystal import Levels, build_crystal

    wfn, energy, scf = sodium
    sym = wfn.symmetry()
    grid = tuple(int(n) for n in wfn.fft_grid)
    meta = SimpleNamespace(sys_dim=3, fft_grid=grid)
    config = SimpleNamespace(input_dir=str(FIXTURES / "fixture_na"),
                             _pseudo_dir=str(FIXTURES / "fixture_na"))
    n = scf.shape[1]
    win = np.ones_like(scf)
    win *= scf.shape[0] / win.sum()
    levels = Levels(
        energy, energy[:, :n], scf, scf, win,
        float(energy[scf > 1e-3].max()), 3.0, energy.shape[1], energy.shape[1], 3.0,
    )
    orig_tables = bto.OrbitalBlocks.tables

    # Force Regime B streaming at production ch_blk=8 (8*n_sets*16*n_r < 8*n_sets*42*n_r) so
    # Sodium exercises the real production streaming tile width (ch_blk=2 is covered above).
    stream_cap = 8 * 2 * 16 * int(np.prod(grid))

    def _run(mesh, *, force_stream: bool, force_alias_free: bool | None = None):
        rec = dict(seconds={})
        bto._tables_chunk_scan_program.cache_clear()
        bto._tables_chunk_scan_g_program.cache_clear()
        with monkeypatch.context() as mp:
            if force_stream:
                mp.setattr(
                    bto.OrbitalBlocks, "tables",
                    lambda self, *a, **kw: orig_tables(self, *a, **{**kw, "acc_cap_bytes": stream_cap}),
                )
            if force_alias_free is not None:
                mp.setattr(btc, "is_alias_free_wfn_grid", lambda *_a, **_k: force_alias_free)
            crys = build_crystal(wfn, meta, config, levels, mesh_xy=mesh, receipt=rec, sym=sym)
        if force_stream:
            assert bto._tables_chunk_scan_g_program.cache_info().currsize == 1
            assert bto._tables_chunk_scan_program.cache_info().currsize == 0
        else:
            assert bto._tables_chunk_scan_program.cache_info().currsize == 1
            assert bto._tables_chunk_scan_g_program.cache_info().currsize == 0
        return crys, rec

    # Test BOTH ch42 (alias_free=True) and ch65 (alias_free=False) with need_spatial_sym=True
    # across 1x1 and 2x2 meshes!
    seen_channels: set[int] = set()
    for mesh, overrides in ((cpu_mesh_1x1, (False,)), (cpu_mesh_2x2, (True, False))):
        for af_override in overrides:
            c_a, r_a = _run(mesh, force_stream=False, force_alias_free=af_override)
            c_b, r_b = _run(mesh, force_stream=True, force_alias_free=af_override)
            try:
                assert c_a.k_star is not None and c_a.k_star.needs_spatial_sym is True
                assert r_b["theta_g_channels"] == r_a["theta_g_channels"]
                seen_channels.add(int(r_a["theta_g_channels"]))
                assert r_b["hamiltonian_residual_ry"] == pytest.approx(r_a["hamiltonian_residual_ry"], abs=1e-13)
                assert r_b["hamiltonian_residual_rms_ry"] == pytest.approx(r_a["hamiltonian_residual_rms_ry"], abs=1e-13)
                assert r_b["nonlocal_energy_ry"] == pytest.approx(r_a["nonlocal_energy_ry"], abs=1e-12)
                assert r_b["orbital_remainder_ry"] == pytest.approx(r_a["orbital_remainder_ry"], abs=1e-13)
                for s_i in range(2):
                    ta, tb = np.asarray(c_a.sets[s_i].theta), np.asarray(c_b.sets[s_i].theta)
                    ca, cb = np.asarray(c_a.sets[s_i].constant), np.asarray(c_b.sets[s_i].constant)
                    np.testing.assert_allclose(
                        tb, ta, rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(ta).max())),
                    )
                    np.testing.assert_allclose(
                        cb, ca, rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(ca).max())),
                    )
            finally:
                c_a.release()
                c_b.release()
    assert seen_channels == {42, 65}


