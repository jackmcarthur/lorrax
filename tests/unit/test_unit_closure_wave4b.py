"""Tests of the closure run backwards: ``gw.band_tail_electrons`` and :class:`gw.forces.closure.Closure`.

The reference is the energy written out on one device (``tests/_closure_tools.py``), differentiated by JAX.

1. The table on the grid through the orbitals, in every form the table may have.
2. The atoms: orbitals on the spheres, the matrices of the atoms, and back.
3. Both together by finite differences.
4. :class:`Closure`: atoms in parts, the last one starting early, and the table on the grid or in plane waves.
5. Compression of a pulled table: transpose of the expansion, and values of orbitals from the plane waves.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module", autouse=True)
def _release_closure_compile_caches():
    yield
    jax.clear_caches()

from common.fft_helpers import SphereBoxPlan  # noqa: E402
from gw import (  # noqa: E402
    band_tail_electrons as bte,
    band_tail_fields as btf,
    band_tail_moments as btm,
    band_tail_orbitals as bto,
)
from gw.band_tail_crystal import _Share  # noqa: E402
from gw.forces import closure as closure_mod  # noqa: E402
from gw.forces.planewaves import Orbitals  # noqa: E402
from tests import _closure_tools as tools  # noqa: E402
from tests._closure_tools import CART, assert_same, by_atom, closure_problem, exact_slopes, put  # noqa: E402

#: mesh, two real orbitals per transform, components
CASES = [("cpu_mesh_1x1", False, 1), ("cpu_mesh_2x2", False, 1), ("cpu_mesh_2x2", True, 1), ("cpu_mesh_2x2", False, 2)]


def _projectors_from_their_ranks(monkeypatch):
    """The projectors stay with the owners of the atoms, one atom at a time, not on every rank."""
    monkeypatch.setattr(bto, "_proj_mode_and_chunk", lambda ham, mesh: ("sharded_stream", 1))


def _table(pb, mode: str) -> tuple:
    """``(table, options)`` of ``pb`` in one form that :func:`gw.band_tail_electrons.closure_orbital_pull` takes."""
    if mode == "full80":
        return put(pb.mesh, pb.table), {}
    channels, few = int(mode[-2:]), mode.endswith("42")
    if mode.startswith("stream_"):
        waves = btf.compress_pull_table_g_program(pb.mesh, pb.g_grid, few)(pb.table_g, pb.g_tables)
        assert waves.sharding.shard_shape(waves.shape) == (pb.g_grid.n_2z_loc, channels)
        return 0.05 * waves, dict(g_grid=pb.g_grid, g_tables=pb.g_tables, ch_chunk=6 if few else 8)
    on_grid = btf.expand_table_g_value_to_rbox_program(pb.mesh, pb.g_grid, few)(pb.table_g, pb.g_tables)
    assert on_grid.shape == (channels, pb.n_r)
    return 0.05 * on_grid, {}


# ---------------------------------------------------------------------------
# The slopes against the definition
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mesh_name,real_gamma,nspinor", CASES[1:])
def test_table_of_the_closure_equals_the_definition(request, monkeypatch, mesh_name, real_gamma, nspinor):
    """Value and slopes (orbitals, energies, potential, projectors) of ``sum_n w_n int T Re conj(g) g``.

    All 80 channels, 65 and 42 on the grid, and both in plane waves, a few channels at a time; the spheres of the
    projectors, which overlap, through a table of the grid points, without it, and with the owners of the atoms."""
    pb = closure_problem(request.getfixturevalue(mesh_name), nspinor=nspinor, real_gamma=real_gamma, seed=31)
    want = exact_slopes(pb, table=True, atoms=False)
    assert btf.is_alias_free_wfn_grid(pb.box, pb.grid)
    every = not real_gamma and nspinor == 1
    for mode in ("full80", "ch65", "ch42", "stream_ch65", "stream_ch42") if every else (
            "ch42", "stream_ch65" if nspinor == 2 else "stream_ch42"):
        table, more = _table(pb, mode)
        assert_same(tools.table_slopes(pb, table, table_mode=mode, **more), want, 1e-11, mode)
    if every:
        assert tools.hamiltonian(pb).projectors.cover.shape[1] >= pb.n_at
        got = tools.table_slopes(pb, _table(pb, "ch42")[0], table_mode="ch42", changed=dict(cover=False))
        assert_same(got, want, 1e-11, "without the table of the grid points")
    _projectors_from_their_ranks(monkeypatch)
    assert_same(tools.table_slopes(pb, _table(pb, "ch42")[0], table_mode="ch42"), want, 1e-11, "projectors by rank")


def test_table_on_a_grid_that_folds_products_of_orbitals(cpu_mesh_2x2):
    """Where products of two orbitals do not fit the grid, 65 channels are needed, and enough."""
    pb = closure_problem(cpu_mesh_2x2, grid=(4, 4, 4), n_s=6, g_bound=2, seed=32)
    want = exact_slopes(pb, table=True, atoms=False)
    assert not btf.is_alias_free_wfn_grid(pb.box, pb.grid)
    for mode in ("ch65", "stream_ch65"):
        table, more = _table(pb, mode)
        assert_same(tools.table_slopes(pb, table, table_mode=mode, **more), want, 1e-11, mode)


@pytest.mark.parametrize("mesh_name,real_gamma,nspinor", CASES)
def test_atoms_of_the_closure_equal_the_definition(request, monkeypatch, mesh_name, real_gamma, nspinor):
    """Value and slopes (orbitals, energies, potential, projectors, their powers ``b`` and couplings ``c``) of

        sum_n w_n sum_(kappa m) D_(kappa m)(e_n) <phi_n b_x| half_kappa basis^T |b_y phi_n> C^m_xy / n_r^2,

    where the local functions hold every orbital: all atoms of a rank at once and one after the other, projectors on
    every rank and with the owners of their atoms.  Five atoms, one sphere smaller than the others."""
    pb = closure_problem(request.getfixturevalue(mesh_name), nspinor=nspinor, real_gamma=real_gamma, table=False, seed=33)
    want = exact_slopes(pb, table=False, atoms=True)
    assert_same(tools.atom_slopes(pb), want, 1e-11, "all atoms at once")
    _projectors_from_their_ranks(monkeypatch)
    assert_same(tools.atom_slopes(pb, count=1), want, 1e-11, "one atom at a time, projectors by rank")


@pytest.mark.parametrize("real_gamma,nspinor", [(True, 1), (False, 2)])
def test_slopes_of_the_closure_by_finite_differences(cpu_mesh_2x2, real_gamma, nspinor):
    """The value of table and atoms changes by the slopes when an operand moves, and ``open`` by ``slope`` when the
    energies do.  Neither is of higher than fourth degree in any operand, so that differences of fourth order are exact."""
    pb = closure_problem(cpu_mesh_2x2, nspinor=nspinor, real_gamma=real_gamma, seed=34)
    table, rng = _table(pb, "ch42")[0], pb.rng

    def evaluate(*, b=None, c=None, **changed):
        on_grid = tools.table_slopes(pb, table, table_mode="ch42", changed=changed)
        on_atoms = tools.atom_slopes(pb, b=b, c=c, changed=changed)
        return {name: on_atoms[name] + on_grid.get(name, 0.0) for name in on_atoms}

    def difference(at, h=0.1):
        f = [at(x * h) for x in (1.0, -1.0, 2.0, -2.0)]
        return (8.0 * (f[0] - f[1]) - (f[2] - f[3])) / (12.0 * h)

    inside, turn = (np.arange(pb.n_s) < pb.count[:, None])[:, None], rng.standard_normal((2, *pb.coeff.shape))
    move = dict(coeff=(turn[0] + 1j * turn[1]) * pb.live[:, None, None],
                v=rng.standard_normal(pb.v.shape), beta=rng.standard_normal(pb.beta.shape) * inside,
                b=rng.standard_normal(pb.b.shape) * inside, c=rng.standard_normal(pb.c.shape))
    if real_gamma:
        move["coeff"] = 0.5 * (move["coeff"] + np.conj(move["coeff"][..., pb.partner[0]]))
    move["c"] = 0.5 * (move["c"] + np.transpose(move["c"], (0, 1, 3, 2, 5, 4)))                 # symmetric in (P, x), (Q, y)
    at_rest = evaluate()
    for name, d in move.items():
        want = difference(lambda h: evaluate(**{name: getattr(pb, name) + h * d})["value"])
        got = (2.0 * np.vdot(d.reshape(at_rest["opened"].shape), at_rest["opened"]).real if name == "coeff"
               else np.sum(at_rest[f"{name}_bar"] * d))
        np.testing.assert_allclose(got, want, rtol=1e-8, err_msg=name)
    moved = difference(lambda h: evaluate(energy=pb.energy + h)["opened"])
    np.testing.assert_allclose(at_rest["slope"], moved, rtol=0.0, atol=1e-9 * np.abs(moved).max())


# ---------------------------------------------------------------------------
# The class
# ---------------------------------------------------------------------------

@dataclass
class _Crystal:
    grid: tuple
    atoms: object
    levels: object
    g_grid: object
    g_tables: object
    long_waves: float


class _Fields(list):
    """The fields of one q for a slice of that q."""

    def __getitem__(self, rows):
        return super().__getitem__(rows.start)


class _Potentials:
    """What :class:`Closure` asks of :class:`gw.band_tail.Potentials`, two fields of every rank at a time."""

    def __init__(self, mesh, plan, waves):
        self.mesh, self.plan, self._waves = mesh, plan, waves

    def waves(self, iq):
        return self._waves[iq], None

    def pull_block_size(self, paired):
        return 1

    def _block_units(self, paired, fields_per_orb):
        return 1

    def row_parts(self, f, paired):
        n = int(f.shape[1]) // int(self.mesh.size)
        return [(put(self.mesh, np.int32(i)), 2) for i in range(0, n, 2)]


@pytest.mark.parametrize("mesh_name,n_at,real_gamma,parts", [
    ("cpu_mesh_2x2", 9, False, [(3, 3), (3, 2), (2, 1)]), ("cpu_mesh_2x2", 9, True, [(3, 3)]),
    ("cpu_mesh_1x1", 7, False, [(3, 1)])])
def test_closure_class_equals_the_definition(request, monkeypatch, mesh_name, n_at, real_gamma, parts):
    """``Closure.__call__`` for the fields of two q, one with real fields: orbitals, potential and forces.

    ``parts``: atoms of a rank in one pass over the fields, and of these at a time in the passes over the orbitals.  The
    last part of both starts early, and an atom that was there before must not count again: of seven atoms, three per
    pass, the last pass repeats two.  The table on the grid, and in plane waves."""
    mesh, n_mu, long_waves = request.getfixturevalue(mesh_name), 12, 1.8
    pb = closure_problem(mesh, n_at=n_at, n_s=7, real_gamma=real_gamma, table=False, seed=35)
    pb.c = pb.c * pb.n_r**2                                         # the atoms weigh as much as the table
    rng, live, g = pb.rng, np.any(pb.basis != 0.0, axis=2), pb.g_wave
    plan = SphereBoxPlan.from_gvecs(*g.T, pb.grid)
    fields, s_of_q, waves, real = [], [], [], []
    pb.half = np.zeros(pb.half.shape)
    acc = None
    no_atoms = SimpleNamespace(g_grid=pb.g_grid, g_tables=pb.g_tables, atoms=None, grid=pb.grid)
    points = np.stack(np.unravel_index(pb.index, pb.grid), axis=-1) / np.asarray(pb.grid)
    for q in (np.zeros(3), np.array([0.25, -0.1, 0.15])):
        w, paired = btf.make_waves(q, g, np.ones(len(g), bool), cart=CART, plan=plan, position=pb.position)
        f = rng.standard_normal((n_mu, len(g))) + 1j * rng.standard_normal((n_mu, len(g)))
        f = 0.5 * (f + np.conj(f[:, w.partner])) if paired else f
        s = 0.1 * tools.hermitian(rng, (4, n_mu, n_mu), paired)
        # From the definition: both legs at the points of the spheres, plane wave by plane wave.
        at = np.einsum("ng,asg->nas", f, np.exp(2j * np.pi * np.einsum("gd,asd->asg", g, points))) * live
        at = at if w.phase is None else at * w.phase
        pb.half += np.einsum("knm,mas,nar->askr", s[1:], np.conj(at), np.einsum("nas,asr->nar", at, pb.basis)).real
        fields.append(put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None)))
        s_of_q.append([put(mesh, s[k:k + 1], P(None, "x", "y")) for k in range(4)])
        waves.append(put(mesh, w)), real.append(paired)
        acc = tools.pulls(mesh, plan, 1, paired, fields[-1], put(mesh, s, P(None, "x", "y")), waves[-1], no_atoms, acc=acc)
    assert real == [True, False]
    table, constant = btf.finish_and_fold_pull_g_program(mesh, pb.g_grid, False, with_constant=True)(acc, None, long_waves)
    pb.table = np.asarray(btf.expand_table_g_to_rbox_program(mesh, pb.g_grid)(table, pb.g_tables))[0]
    pb.constant = np.asarray(constant)[0]
    want = exact_slopes(pb, table=True, atoms=True)

    operands, how = tools.operands(pb), tools.how(pb)
    atoms = btf.build_sharded_atoms(pb.index, pb.basis, pb.count, mesh, grid=pb.grid, n_atoms=pb.n_at)
    crystal = _Crystal(pb.grid, atoms, SimpleNamespace(top_ry=pb.e_ref), pb.g_grid, pb.g_tables, long_waves)
    prep = SimpleNamespace(fields_aside=lambda least: contextlib.nullcontext(), 
        mesh=mesh, crystal=crystal, n_q=2, real=np.array(real), potentials=_Potentials(mesh, plan, waves),
        fields=_Fields(fields), shift=np.zeros(1), device_budget=float(1 << 30), receipt={})

    def backward(z, _v0, b_bar, c_bar, _momentum, atom):
        """Different numbers for every atom from its own slopes, in place of the way back to its projectors ``z``."""
        return z * jnp.array([jnp.sum(b_bar), jnp.sum(c_bar), jnp.sum(b_bar**2)]), jnp.full(pb.grid, jnp.sum(b_bar) * atom)
    b_bar = want["b_bar"].copy()
    b_bar[:, :pb.beta.shape[1]] += want["beta_bar"]                 # the projectors inside the orbital functions
    turned = [backward(1.5 + a, None, b_bar[a], want["c_bar"][a], None, a) for a in range(pb.n_at)]
    force, potential = np.stack([x[0] for x in turned]), want["v_bar"] + sum(x[1] for x in turned)

    cl, values = object.__new__(closure_mod.Closure), []
    cl.prep, cl.crystal, cl.hamiltonian, cl.plan = prep, crystal, operands[5], pb.plan
    cl.index, cl.k_crys, cl.partner = operands[1], operands[2], how["partner"]
    cl.compressed, cl.real_couplings, cl.share = "ch42", True, _Share.of(pb.n_at, mesh)
    cl.args = [(a,) for a in range(pb.n_at)]
    cl.rows = SimpleNamespace(atoms_batch=lambda atoms: (np.array([0.0 if a is None else 1.5 + a for a in atoms]), None))
    cl.v0, cl.momentum, cl.backward = jnp.zeros(pb.grid), jnp.zeros((1, 3)), backward
    cl.b, cl.c = by_atom(mesh, pb.b), by_atom(mesh, pb.c)
    cl.local = by_atom(mesh, pb.tilde * np.asarray(btm._envelope_weights(jnp.asarray(pb.b)))[:, None])
    cl._agrees = lambda value, size, pulls, row: values.append(value)
    pulls = SimpleNamespace(get=lambda row, q: s_of_q[q.start][row - 3])                       # s_kappa in row 3 + kappa
    orbitals = Orbitals(operands[0], None, pb.energy - pb.e_ref, 0, pb.n_b, real_gamma=real_gamma)
    counts, program = [], bte.atom_matrices_program

    def counted(mesh, n_r, count):
        counts.append(count)
        return program(mesh, n_r, count)
    monkeypatch.setattr(bte, "atom_matrices_program", counted)
    n_own = -(-n_at // int(mesh.size))
    per_atom = {"FORCES_PASS_FRAC": 8.0 * pb.n_s * 3 * pb.n_s, "FORCES_ATOMS_FRAC": 8.0 * pb.n_s * 2 * 4 * pb.n_s}
    for in_waves, (many, few) in [(False, x) for x in parts] + [(True, parts[0])]:
        for (name, size), n in zip(per_atom.items(), (many, few)):
            monkeypatch.setattr(closure_mod, name, (n + 0.5) * size / prep.device_budget)
        monkeypatch.setattr(closure_mod, "_TABLE_SHARE", 0.0 if in_waves else 0.15)
        counts.clear()
        opened, slope, dv, df = cl(pulls, 3, orbitals, pb.weight)
        label = f"{many} atoms per pass, {few} at a time" + ", table in plane waves" * in_waves
        done, calls = 0, 0                                          # a part whose atoms were all there before is left out
        for first in (i + j for i in cl._starts(n_own, many) for j in cl._starts(many, few)):
            calls, done = (calls, done) if done - first >= few else (calls + 1, first + few)
        assert done == n_own and counts == calls * [few], label
        assert_same(dict(value=values[-1], opened=np.asarray(opened), slope=np.asarray(slope), dv=dv, force=df),
                    dict(want, dv=np.asarray(potential).reshape(-1), force=force), 1e-10, label)


# ---------------------------------------------------------------------------
# Compression of a pulled table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grid,force_full", [((7, 7, 7), True), ((6, 6, 8), True), ((8, 8, 8), False)])
def test_compression_of_a_pulled_table_is_the_transpose_of_the_expansion(cpu_mesh_2x2, grid, force_full):
    """``<T, E theta> = <E^T T, theta>`` to rounding on the plane waves of every rank, for the values in 65 and 42
    channels and for the slopes in 15 and 12."""
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(3301 + sum(grid))
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.2, int(mesh.size), force_full_box=force_full)
    g_tables = g_grid.device_tables(mesh)

    # Check rank-by-rank on local shard slices (g_tables is sharded across cpu_mesh_2x2).
    g_int_all = np.asarray(g_tables.g_int).reshape(int(mesh.size), g_grid.n_2z_loc, 3)
    part_all = np.asarray(g_tables.partner_loc).reshape(int(mesh.size), g_grid.n_2z_loc)
    val_all = np.asarray(g_tables.valid).reshape(int(mesh.size), g_grid.n_2z_loc)

    for r in range(int(mesh.size)):
        g_cart_loc = jnp.asarray(g_int_all[r].astype(np.float64) @ CART)
        partner_loc = jnp.asarray(part_all[r])
        valid_loc = jnp.asarray(val_all[r])
        n_loc = g_grid.n_2z_loc

        # 1. Arbitrary random T_65 and theta_42 -> exact machine-precision transpose (< 1e-15)!
        t65 = jnp.asarray(rng.standard_normal((n_loc, 65)))
        th42 = jnp.asarray(rng.standard_normal((n_loc, 42)))
        co0 = jnp.zeros((n_loc, 1), dtype=jnp.float64)
        e_th42 = btf.expand_theta_g_local(th42, co0, g_cart_loc, partner_loc, valid_loc, alias_free=True)[:, :65]
        et_t65 = btf._pull_65_to_42_adjoint_local(t65, g_cart_loc, partner_loc, valid_loc)
        lhs = float(jnp.vdot(t65, e_th42))
        rhs = float(jnp.vdot(et_t65, th42))
        term_norm = float(jnp.sum(jnp.abs(t65 * e_th42))) + float(jnp.sum(jnp.abs(et_t65 * th42)))
        assert abs(lhs - rhs) <= 1e-15 * max(1.0, term_norm), (lhs, rhs, term_norm)

        # 2. Pull-subspace T_80_val (satisfying T[I,15] = -0.5*(T[I,9]+T[I,12]+T[I,14])) vs unpack_5x16(theta_42 & theta_65)!
        t80_raw = rng.standard_normal((n_loc, 5, 16))
        t80_raw[:, :, 15] = -0.5 * (t80_raw[:, :, 9] + t80_raw[:, :, 12] + t80_raw[:, :, 14])
        t80 = jnp.where(valid_loc[:, None, None], jnp.asarray(t80_raw), 0.0)
        th42_m = jnp.where(valid_loc[:, None], th42, 0.0)
        th65_m = jnp.where(valid_loc[:, None], jnp.asarray(rng.standard_normal((n_loc, 65))), 0.0)

        # ch42 on pull subspace
        unp_42 = btm.unpack_compressed_theta_to_5x16(th42_m, mode="ch42", g_cart_loc=g_cart_loc, partner_loc=partner_loc)
        # Note: unpack_compressed_theta_to_5x16 row 1 already folds -0.5*h15 into cols 9,12,14 & leaves col 15 = 0.
        lhs_42 = float(jnp.vdot(t80, unp_42))
        rhs_42 = float(jnp.vdot(
            btf.compress_pull_value_g_local(t80, g_cart_loc, partner_loc, valid_loc, alias_free=True), th42_m))
        assert abs(lhs_42 - rhs_42) <= 1e-14 * max(1.0, abs(lhs_42), abs(rhs_42)), (lhs_42, rhs_42)

        # ch65 on pull subspace
        unp_65 = btm.unpack_compressed_theta_to_5x16(th65_m, mode="ch65")
        lhs_65 = float(jnp.vdot(t80, unp_65))
        rhs_65 = float(jnp.vdot(
            btf.compress_pull_value_g_local(t80, g_cart_loc, partner_loc, valid_loc, alias_free=False), th65_m))
        assert abs(lhs_65 - rhs_65) <= 1e-14 * max(1.0, abs(lhs_65), abs(rhs_65)), (lhs_65, rhs_65)

        # 3. Slope subspace T_80_slp (J >= 5 identically zero) -> 15 ch (general) & 12 ch (alias_free)!
        t80_slp_raw = np.zeros((n_loc, 5, 16), dtype=np.float64)
        t80_slp_raw[:, :, :5] = rng.standard_normal((n_loc, 5, 5))
        t80_slp = jnp.where(valid_loc[:, None, None], jnp.asarray(t80_slp_raw), 0.0)
        lhs_s42 = float(jnp.vdot(t80_slp, unp_42))
        rhs_s42 = float(jnp.vdot(
            btf.compress_pull_slope_g_local(t80_slp, g_cart_loc, partner_loc, valid_loc, alias_free=True), th42_m[:, :12]))
        assert abs(lhs_s42 - rhs_s42) <= 1e-14 * max(1.0, abs(lhs_s42), abs(rhs_s42)), (lhs_s42, rhs_s42)

        lhs_s65 = float(jnp.vdot(t80_slp, unp_65))
        rhs_s65 = float(jnp.vdot(
            btf.compress_pull_slope_g_local(t80_slp, g_cart_loc, partner_loc, valid_loc, alias_free=False), th65_m[:, :15]))
        assert abs(lhs_s65 - rhs_s65) <= 1e-14 * max(1.0, abs(lhs_s65), abs(rhs_s65)), (lhs_s65, rhs_s65)


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
def test_values_from_compressed_tables(request, mesh_name):
    """Values and slopes of the orbitals from 80 or 54 channels, on the grid and in plane waves, equal those from the
    whole table (``blocks.values``, ``blocks.values_from_g``) to rounding."""
    mesh = request.getfixturevalue(mesh_name)
    pb = closure_problem(mesh, n_b=8, n_s=7, seed=3601)
    assert btf.is_alias_free_wfn_grid(pb.box, pb.grid)
    ham, blocks = tools.hamiltonian(pb), tools.orbital_blocks(pb)
    want = blocks.values(btf.expand_table_g_to_rbox_program(mesh, pb.g_grid)(pb.table_g, pb.g_tables), ham, n_bands=6)
    found = {"all channels": blocks.values_from_g(pb.table_g, pb.g_grid, pb.g_tables, ham, n_bands=6, ch_chunk=8)}
    for few, channels in ((False, 80), (True, 54)):
        found[f"{channels} in plane waves"] = bte.values_from_g_compressed(
            blocks, pb.table_g, pb.g_grid, pb.g_tables, ham, n_bands=6, ch_chunk=8, alias_free=few)
        table = btf.expand_table_g_compressed_to_rbox_program(mesh, pb.g_grid, few)(pb.table_g, pb.g_tables)
        assert table.shape == (channels, pb.n_r)
        found[f"{channels} on the grid"] = blocks._run_values_scan(
            6, ham, None, lambda n_bc, bw, nb_l, pm, ac, pr, few=few: bte._values_rbox_compressed_scan_program(
                mesh, blocks.plan, n_bc, bw, nb_l, 6, pm, ac, pr, few), (table,))
    for label, got in found.items():
        assert got.shape == (2, pb.n_k, 6)
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13 * np.abs(want).max(), err_msg=label)
