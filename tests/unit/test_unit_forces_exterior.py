"""The term of ``E_c`` outside of the interpolation space (``gw.forces.exterior``) against brute force and differences."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402
from gw import band_tail_outside as bto                          # noqa: E402
from gw.forces import exterior                                   # noqa: E402
from gw.gw_config import LorraxConfig                            # noqa: E402
from tests._band_tail_tools import electron_pull                 # noqa: E402
from tests.unit import test_unit_band_tail_fifth as five         # noqa: E402
from tests.unit import test_unit_band_tail_moments as toys       # noqa: E402

Q = np.array([0.31, -0.12, 0.22])
#: How the :data:`exterior.NUMBERS` grow with a common factor on the weights of the orbitals.
DEGREE = np.array([2.0, 2.0, 2.0, 2.0, 3.0, 2.0, 1.0, 1.0])
TWICE = np.array([1.0 if a == b else 2.0 for a, b in bto._PAIRS])


@pytest.mark.parametrize("ns", [1, 2])
def test_local_moments_of_one_orbital_set(ns):
    """``with_local`` with the occupied set alone: its ``M_1`` and ``M_2`` of the local Hamiltonian, as with two sets."""
    toy = toys._toy(ns).in_sphere(3.0)                               # no aliasing: Re psi* grad psi = grad |psi|^2 / 2
    g, coef, fields = toys._fields(np.random.default_rng(3), Q)
    tail = five._tail(toy, five._two_sets(toy), five._mesh(), with_atoms=False)
    f, waves, _, plan = five._on_waves(tail, g, coef, Q)
    each = five._local_brute(toy, fields, Q)
    want = [np.einsum("i,imn->mn", toy.f, each[1]), np.einsum("i,imn->mn", toy.f, each[2])]
    one = np.asarray(btf.moment_program(tail.mesh, plan, 2, False, 1, True)(f, waves, tuple(tail.sets[:1])))
    two = np.asarray(btf.moment_program(tail.mesh, plan, 2, False, 2, True)(f, waves, tuple(tail.sets)))
    plain = np.asarray(btf.moment_program(tail.mesh, plan, 2, False, 1)(f, waves, tuple(tail.sets[:1])))
    assert btf.local_faces(1) == 2 and btf.local_faces(2) == btf.LOCAL_FACES == 3
    assert one.shape[0] == 5 + 2 and two.shape[0] == 10 + 3
    np.testing.assert_allclose(one[:5], plain, atol=1e-12 * np.abs(plain).max())
    for got, brute, of_two in zip(one[5:], want, two[10:12]):
        np.testing.assert_allclose(got, brute, atol=1e-10 * np.abs(brute).max())
        np.testing.assert_allclose(got, of_two, atol=1e-12 * np.abs(brute).max())
    with pytest.raises(ValueError, match="with_local needs"):
        btf.moment_program(tail.mesh, plan, 2, False, 3, True)


@pytest.mark.parametrize("ns", [1, 2])
def test_pull_read_with_the_local_hamiltonian(ns):
    """The rows of :func:`exterior._local_rows` of a pull give ``sum_l Tr[s_l C_l]`` of every orbital, ``C_l`` local.

    All rows give the closure of the whole Hamiltonian instead, which differs where there are projectors.
    """
    toy, rng = toys._toy(ns).in_sphere(3.0), np.random.default_rng(12)
    g, coef, fields = toys._fields(rng, Q)
    s, own = five._matrices(rng, len(fields), 3), five._local_brute(toy, fields, Q)
    want = np.einsum("lvm,limv->i", s, own).real
    tail = five._tail(toy, five._two_sets(toy), five._mesh(), with_atoms=False)
    mesh, n = tail.mesh, len(toy.f)
    f, waves, _, plan = five._on_waves(tail, g, coef, Q)
    faces = jax.device_put(jnp.asarray(np.concatenate([s, 0.0 * s[:2]])), NamedSharding(mesh, P(None, "x", "y")))
    keep = np.concatenate([exterior._local_rows(), np.zeros(btf.FOURTH_TABLES)])    # the toy is built for five moments
    assert keep.sum() == 1 + 4 + 16

    def values(rows):
        acc = electron_pull(mesh, plan, 2, False, btf.empty_pull_for_crystal(mesh, tail), f, faces, waves)
        acc = replace(acc, table=exterior._local_table_program(mesh)(
            acc.table, jax.device_put(rows, NamedSharding(mesh, P()))))
        table = btf.finish_and_fold_pull_g_program(mesh, tail.g_grid, False)(acc, None, toys.LONG_WAVES)[0]
        table = jnp.asarray(np.asarray(btf.expand_table_g_to_rbox_program(mesh, tail.g_grid)(table, tail.g_tables)))
        return np.mean([np.asarray(btm.table_values(table, jnp.asarray(low))) for low, _ in tail.functions], axis=0)
    local, whole = values(keep), values(np.ones_like(keep))
    assert local.shape == (2, n)
    np.testing.assert_allclose(local[0], want, atol=1e-9 * np.abs(want).max())
    assert np.abs(local[1]).max() < 1e-12 * np.abs(want).max()      # no slope in the energy of the orbital
    assert np.abs(whole[0] - want).max() > 1e-3 * np.abs(want).max()


@pytest.mark.parametrize("t1", [4.0e-2, 1.2e-1])                    # width at half the lower limit, and below it
def test_closed_form_and_its_slope(t1):
    numbers = np.array([3.0e-3, t1, 1.2, 0.8, 1.5, 2.5, 4.0, 9.0])
    fixed = dict(high=60.0, volume=270.0, spin=2.0)
    energy, detail = exterior.closed_form(numbers, **fixed)
    here, average, low = 0.5 * 2.5 / 0.8, 0.5 * 9.0 / 4.0, (0.5 * t1 / 3.0e-3) ** 2 / 60.0
    assert detail["low_ha"] == pytest.approx(low) and detail["kinetic_ha"] == pytest.approx((here, average))
    assert detail["width_ha"] == pytest.approx(min(4.0 / 3.0 * here, 0.5 * low))
    assert (detail["width_ha"] < 0.5 * low) == (t1 > 0.1)
    third = 2.0 / 3.0 * bto.next_order(2.0 * 1.5 / 0.8 / 270.0, low, 2.0 * here, average)
    assert detail["next_order"] == pytest.approx(third) and third > 0.0
    c = bto.inverse_mean(low, 60.0, detail["width_ha"]) / (1.0 + third) * 0.5 ** np.arange(1, 4)
    assert energy == pytest.approx(-2.0 * float(c @ numbers[:3])) and energy < 0.0
    # The slope along a direction, with another step, and for a common factor on the weights of the orbitals.
    slope, rng = exterior.closed_form_slope(numbers, **fixed), np.random.default_rng(5)
    for direction in (rng.standard_normal(8) * numbers, DEGREE * numbers):
        h = 1.0e-4
        fd = (exterior.closed_form(numbers + h * direction, **fixed)[0]
              - exterior.closed_form(numbers - h * direction, **fixed)[0]) / (2.0 * h)
        assert slope @ direction == pytest.approx(fd, rel=1e-6)
    # Nothing else than the moments and the grid sums of the two electrons enters: twice the spin, four times the energy
    # at the same density of electrons.
    twice, _ = exterior.closed_form(numbers * np.array([1, 1, 1, 1, 0.5, 1, 1, 1]), high=60.0, volume=270.0, spin=4.0)
    assert twice == pytest.approx(4.0 * energy)


def test_grids_are_the_slope_in_density_and_kinetic_energy_density(cpu_mesh_1x1):
    """``dE = sum_r [v d rho + w_ab d tau_ab]`` through the full trace and the grid sums, against differences."""
    grid, rng = (6, 5, 4), np.random.default_rng(8)
    n_r = int(np.prod(grid))
    kernels = exterior._even_program(grid)(jnp.asarray(0.5 + rng.random((9, n_r))))
    k = np.asarray(kernels).reshape(9, *grid)
    np.testing.assert_allclose(k, np.roll(k[:, ::-1, ::-1, ::-1], 1, axis=(1, 2, 3)), atol=1e-14)
    density = 0.5 + rng.random((7, n_r))
    tables = bto._whole_tables_program(grid)
    t_ref, sums = tables(kernels, jnp.asarray(density), jnp.asarray(density))
    inside = 0.6 * np.array([*np.asarray(sums)[:2], float(exterior._second_program()(t_ref, jnp.asarray(density)))])
    fixed = dict(high=3.0 * 0.5 * float(sums[1]) / float(sums[0]), volume=300.0, spin=2.0)

    def numbers(d):
        t, x = tables(kernels, jnp.asarray(d), jnp.asarray(d))
        t0, t1, meet, meet2, kin_meet, other, count, kin = (float(y) for y in np.asarray(x))
        assert kin_meet == pytest.approx(other)
        t2 = float(exterior._second_program()(t, jnp.asarray(d)))
        return np.array([t0 - inside[0], t1 - inside[1], t2 - inside[2], meet, meet2, kin_meet, count, kin]), t
    x, t = numbers(density)
    slope = exterior.closed_form_slope(x, **fixed)
    grids = np.asarray(exterior._grids_program(cpu_mesh_1x1)(t, jnp.asarray(density), jnp.asarray(slope)))
    assert grids.shape == (8, n_r) and not grids[1].any()
    for _ in range(3):
        direction, h = rng.standard_normal((7, n_r)), 1.0e-5
        fd = (exterior.closed_form(numbers(density + h * direction)[0], **fixed)[0]
              - exterior.closed_form(numbers(density - h * direction)[0], **fixed)[0]) / (2.0 * h)
        got = np.sum(grids[0] * direction[0]) + np.sum(TWICE[:, None] * grids[2:] * direction[1:])
        assert got == pytest.approx(fd, rel=1e-6)
    # What the functional gives for the density itself: every number is homogeneous in it.
    value = np.sum(grids[0] * density[0]) + np.sum(TWICE[:, None] * grids[2:] * density[1:])
    whole = slope @ (DEGREE * x) + 2.0 * slope[:3] @ inside         # the part inside the space is not in the grids
    assert value == pytest.approx(whole, rel=1e-9)


def test_deck_key(tmp_path):
    deck = tmp_path / "deck.in"

    def read(*lines):
        deck.write_text("[cohsex]\nsys_dim = 3\nbispinor = false\ncompute_mode = tangential\nqp_solver = one_shot_dft\n"
                        "number_bands = 60\nnval = 4\nncond = 4\nw_band_tail = true\n" + "\n".join(lines) + "\n",
                        encoding="utf-8")
        return LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *a: None)
    assert not read("rpa_forces = true").forces.outside
    config = read("rpa_forces = true", "rpa_forces_outside = true")
    assert config.forces.rpa and config.forces.outside
