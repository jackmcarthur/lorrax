"""Unit parity and edge-case tests for Arch P-G ``gw.band_tail_fields``.

Covers:
1. ``P=1`` and ``P=4`` parity for Arch P-G ``moment_program`` (``n_super == 1`` and
   ``n_super > 1``), ``pull_program``, and fused ``finish_and_fold_pull_g_program``.
2. Arch P-G ``theta_G`` 42/65-ch compression, plane-block streaming (``n_blk == 1`` and
   ``n_blk >= 3``), and balanced ``all_to_all`` ``AtomSlabs`` packing parity.
3. Open-leg ``half_pull_program`` and hexagonal non-orthogonal symmetry orbit closure.
"""
from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common.fft_helpers import SphereBoxPlan                     # noqa: E402
from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402
from tests.unit._band_tail_ref import (                          # noqa: E402
    RefOrbitalSet,
    reference_constant_field_rows,
    reference_pull_and_fold,
    reference_right_factors,
)


CART = np.array([[0.78, 0.04, 0.0], [0.02, 0.74, -0.05], [0.0, 0.03, 0.81]], dtype=np.float64)


def _make_problem(grid, *, n_sets: int = 2, with_atoms: bool = True, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_r = int(np.prod(grid))
    # Keep G-box inside grid bounds even for elongated 1D-like test grids.
    g_raw = np.array([
        (i, j, k)
        for i in range(-min(2, (grid[0] - 1) // 2), min(2, (grid[0] - 1) // 2) + 1)
        for j in range(-min(2, (grid[1] - 1) // 2), min(2, (grid[1] - 1) // 2) + 1)
        for k in range(-min(2, (grid[2] - 1) // 2), min(2, (grid[2] - 1) // 2) + 1)
    ], dtype=np.int32)
    n_g, pad = len(g_raw), 2
    g = np.concatenate([g_raw, np.zeros((pad, 3), dtype=np.int32)], axis=0)
    live = np.concatenate([np.ones(n_g, dtype=bool), np.zeros(pad, dtype=bool)])
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    atoms = None
    pos = None
    n_at, n_s, rank = 2, min(11, n_r), 3
    if with_atoms:
        at_idx = np.stack([rng.choice(n_r, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
        pos = rng.uniform(-0.4, 0.4, size=(n_at, n_s, 3))
        atoms = btf.Atoms(
            jnp.asarray(at_idx), jnp.asarray(pos),
            jnp.asarray(rng.standard_normal((n_at, n_s, rank))),
            jnp.asarray(btm.cover_table(at_idx, [n_s, n_s], n_r)),
        )
    sets = []
    for _ in range(n_sets):
        km = None
        if with_atoms:
            raw = rng.standard_normal((3, n_at, rank, rank))
            km = jnp.asarray(raw + np.swapaxes(raw, -1, -2))
        sets.append(RefOrbitalSet(
            jnp.asarray(rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))),
            jnp.asarray(rng.standard_normal((3, n_r))),
            km,
        ))
    return rng, g, live, plan, atoms, pos, tuple(sets)


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("with_atoms", [True, False])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.25, -0.1, 0.3)])
def test_mesh_programs_and_finish_and_fold_parity(request, monkeypatch, mesh_name, with_atoms, q_crys):
    """P=1 and P=4 parity (<1e-12) for Arch P-G ``moment_program`` (n_super=1 and >1),
    ``pull_program``, and fused ``finish_and_fold_pull_g_program``."""
    mesh = request.getfixturevalue(mesh_name)
    grid = (7, 7, 10)
    rng, g, live, plan, atoms, pos, raw_sets = _make_problem(
        grid, n_sets=2, with_atoms=with_atoms, seed=77 + int(with_atoms))
    g_cart_np = btm.box_momenta(grid, CART)
    g_cart_j = jnp.asarray(g_cart_np)
    long_waves = 2.4
    # Symmetrize leading 5x5 theta block and compute matching constant_field_rows for Arch P-G parity.
    thetas_np = np.stack([np.asarray(s.theta) for s in raw_sets], axis=0)
    thetas_np[:, :btm.N_LEFT, :btm.N_LEFT] = 0.5 * (
        thetas_np[:, :btm.N_LEFT, :btm.N_LEFT] + np.swapaxes(thetas_np[:, :btm.N_LEFT, :btm.N_LEFT], 1, 2)
    )
    ker_np = None if not with_atoms else np.stack([np.asarray(s.kernel) for s in raw_sets], axis=0)
    sets = tuple(
        RefOrbitalSet(
            jnp.asarray(thetas_np[s_i]),
            reference_constant_field_rows(
                jnp.asarray(thetas_np[s_i]), None if not with_atoms else jnp.asarray(ker_np[s_i]),
                atoms, g_cart_j, grid=grid, long_waves=long_waves,
            ),
            None if not with_atoms else jnp.asarray(ker_np[s_i]),
        )
        for s_i in range(2)
    )

    waves_np, paired = btf.make_waves(
        np.asarray(q_crys), g, live, cart=CART, plan=plan, position=pos)
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    n_mu = 8
    block = 2
    f = (rng.standard_normal((n_mu, len(g))) + 1j * rng.standard_normal((n_mu, len(g)))) * live
    if paired:
        f = 0.5 * (f + np.conj(f[:, waves_np.partner]))
    s_mat = rng.standard_normal((4, n_mu, n_mu)) + (
        0.0 if paired else 1j * rng.standard_normal((4, n_mu, n_mu)))
    s_mat = 0.5 * (s_mat + np.conj(np.swapaxes(s_mat, -1, -2)))

    def put(x, spec=P()):
        return jax.tree.map(
            lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
            x,
        )

    w_on = put(waves_np)
    f_dev = put((btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    s_dev = put(s_mat, P(None, "x", "y"))

    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    n_at = 0 if not with_atoms else int(atoms.basis.shape[0])
    atoms_sh = (
        None if not with_atoms else btf.build_sharded_atoms(
            np.asarray(atoms.index), np.asarray(atoms.basis),
            np.full(n_at, int(atoms.index.shape[1]), dtype=np.int32),
            mesh, grid=grid, n_atoms=n_at, axis=g_grid.axis, n_blk=1,
        )
    )
    sets_g = tuple(btf.build_orbital_sets_g(
        thetas_np, ker_np, atoms_sh, g_grid, g_tables,
        mesh=mesh, long_waves=long_waves, alias_free=False,
    ))

    # moment_program: both n_super == 1 fast path and n_super > 1 multi-super-tile path.
    rf_ref = np.asarray(reference_right_factors(jnp.asarray(f), waves_j, sets, atoms, plan))
    want_m = np.conj(np.swapaxes(
        np.einsum("mx,sknx->skmn", np.conj(f), rf_ref), 2, 3)).reshape(-1, n_mu, n_mu)
    if paired:
        want_m = want_m.real
    for super_cap in (512 << 20, 1):
        btf.moment_program.cache_clear()
        with monkeypatch.context() as mp:
            mp.setattr(btf, "_R_SUPER_TILE_BYTES", super_cap)
            got_m = btf.moment_program(mesh, plan, block, paired, 2, with_atoms)(
                f_dev, w_on, sets_g, atoms_sh)
        np.testing.assert_allclose(
            np.asarray(got_m), want_m, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(want_m).max())))
    btf.moment_program.cache_clear()

    # pull_program + finish_and_fold_pull_g_program vs single-device reference.
    y_ref = np.einsum("kmn,ng->kmg", np.conj(s_mat), f)
    tab_r, ker_r = reference_pull_and_fold(
        jnp.asarray(y_ref), jnp.asarray(f), waves_j, atoms, plan, g_cart_j, grid=grid, long_waves=long_waves)
    tab_r = np.asarray(tab_r)
    ker_r = None if ker_r is None else np.asarray(ker_r)

    btf.pull_program.cache_clear()
    btf.finish_and_fold_pull_g_program.cache_clear()
    btf._finish_and_fold_pull_g_jit.cache_clear()
    crys_stub = type("Stub", (), {"g_grid": g_grid, "g_tables": g_tables, "atoms": atoms_sh, "grid": grid})()
    # Test with Python float long_waves AND replicated jax.Array long_waves (1 cache entry!).
    for lw in (long_waves, put(np.float64(long_waves), P())):
        acc_got = btf.empty_pull_for_crystal(mesh, crys_stub, plan=plan)
        acc_got = btf.pull_program(mesh, plan, block, paired, with_atoms)(
            acc_got, f_dev, s_dev, w_on, atoms_sh)
        tab_g_sh, ker_g_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, with_atoms)(
            acc_got, atoms_sh, lw)
        assert acc_got.table.is_deleted() and not g_tables.g_int.is_deleted()
        tab_g = np.asarray(btf.expand_table_g_to_rbox_program(mesh, g_grid)(tab_g_sh, g_tables))
        np.testing.assert_allclose(
            tab_g, tab_r, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(tab_r).max())))
        if with_atoms:
            assert acc_got.kernel.is_deleted()
            ker_g = np.transpose(np.asarray(ker_g_sh)[:n_at], (1, 2, 0, 3, 4))
            np.testing.assert_allclose(
                ker_g, ker_r, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(ker_r).max())))
        else:
            assert ker_g_sh is None
    assert btf._finish_and_fold_pull_g_jit.cache_info().currsize == 1
    btf.pull_program.cache_clear()


# ---------------------------------------------------------------------------
# Arch P-G: G-space sharded theta_G (42/65 ch), ISDF plane-block streaming,
# and O(N_at / P) ShardedAtoms parity tests
# ---------------------------------------------------------------------------

def _legacy_theta_to_rbox_66(theta_5x16: np.ndarray, const_3: np.ndarray) -> np.ndarray:
    """Reference 66-channel real-space layout matching :func:`btf.expand_theta_g_local`."""
    h15 = -0.5 * theta_5x16[:, 15]
    t11 = theta_5x16[1, 1] - const_3[1]
    t15 = theta_5x16[1, 5] - const_3[2]
    sym5 = []
    for i in range(btm.N_LEFT):
        for j in range(i, btm.N_LEFT):
            sym5.append(t11 if (i == 1 and j == 1) else theta_5x16[i, j])
    cols58 = []
    for i in range(btm.N_LEFT):
        for col in range(5, 9):
            cols58.append(t15 if (i == 1 and col == 5) else theta_5x16[i, col])
    cols914 = []
    for i in range(btm.N_LEFT):
        for col in range(9, 15):
            v = theta_5x16[i, col]
            if col in (9, 12, 14):
                v = v + h15[i]
            cols914.append(v)
    return np.stack([*sym5, *cols58, *cols914, const_3[0]], axis=0)


@pytest.mark.parametrize(
    "cell_name,cart,grid",
    [
        ("cubic", 0.65 * np.eye(3, dtype=np.float64), (11, 11, 11)),
        ("triclinic_hex", CART, (12, 11, 10)),
    ],
)
def test_theta_g_compression_65_and_42_spectral_derivative_parity(
    cell_name, cart, grid, cpu_mesh_1x1, cpu_mesh_2x2,
):
    """Exact <1e-13 parity for 83->66 and alias-free 83->42 spectral-derivative theta_G
    compression on arbitrary complex Bloch k != 0, cubic & triclinic lattices, P=1 & P=4."""
    rng = np.random.default_rng(1200 + (0 if cell_name == "cubic" else 1))
    n_r = int(np.prod(grid))
    # WFN G-vectors strictly inside |g_d| <= 2 -> span = 4, 2*span = 8 < min(grid) = 10 -> alias-free!
    g_wfn = np.array(
        [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)
         if i * i + j * j + k * k <= 4],
        dtype=np.int32,
    )
    box_idx = np.ravel_multi_index(tuple((g_wfn % np.asarray(grid)).T), grid).astype(np.int32)
    assert btf.is_alias_free_wfn_grid(box_idx[None], grid) is True
    # Verify aliasing detector rejects wide G-vectors where 2 * span >= N.
    g_wide = np.array([(-3, 0, 0), (3, 0, 0)], dtype=np.int32)
    box_wide = np.ravel_multi_index(tuple((g_wide % np.asarray(grid)).T), grid).astype(np.int32)
    assert btf.is_alias_free_wfn_grid(box_wide[None], grid) is False

    # Build real orbital_functions at arbitrary complex Bloch k != 0 with nonlocal projectors!
    n_b, ns = 4, 1
    k_crys = np.array([0.23, -0.37, 0.14], dtype=np.float64)
    coeff = rng.standard_normal((n_b, ns, len(g_wfn))) + 1j * rng.standard_normal((n_b, ns, len(g_wfn)))
    coeff /= np.sqrt(np.sum(np.abs(coeff) ** 2, axis=(-1, -2), keepdims=True))
    eps = rng.uniform(-0.5, 1.2, size=(n_b,))
    n_at, n_s, n_beta, rank = 3, 12, 2, 3
    at_idx = np.stack([rng.choice(n_r, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    at_pos = rng.uniform(-0.3, 0.3, size=(n_at, n_s, 3))
    beta = rng.standard_normal((n_at, n_beta, n_s))
    m_c = rng.standard_normal((n_at, n_beta, n_beta))
    coup = (0.5 * (m_c + np.swapaxes(m_c, -1, -2)))[:, None, None].astype(np.complex128)
    cov = btm.cover_table(at_idx, [n_s] * n_at, n_r)
    proj = btm.Projectors(
        jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(beta), jnp.asarray(coup), jnp.asarray(cov),
    )
    g_cart = btm.box_momenta_device(grid, cart)
    ham = btm.Hamiltonian(g_cart, jnp.asarray(cart), jnp.asarray(rng.standard_normal(grid)), proj)
    g_funcs = btm.orbital_functions(
        jnp.asarray(coeff), jnp.asarray(box_idx), jnp.asarray(k_crys), jnp.asarray(eps), ham,
    )
    weights = jnp.asarray(rng.uniform(0.1, 1.0, size=(2, n_b)))
    theta_r, _ = btm.add_tables(
        jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros(2), g_funcs, weights,
    )
    basis_np = rng.standard_normal((n_at, n_s, rank))
    ker_raw = rng.standard_normal((2, 3, n_at, rank, rank))
    ker_np = 0.5 * (ker_raw + np.swapaxes(ker_raw, -1, -2))
    atoms_leg = btf.Atoms(jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(basis_np), jnp.asarray(cov))
    long_waves = 1.6
    const_ref = np.stack([
        np.asarray(reference_constant_field_rows(
            theta_r[s_i], jnp.asarray(ker_np[s_i]), atoms_leg, g_cart, grid=grid, long_waves=long_waves))
        for s_i in range(2)
    ], axis=0)
    theta_r_np = np.asarray(theta_r)
    ref_66 = [_legacy_theta_to_rbox_66(theta_r_np[s_i], const_ref[s_i]) for s_i in range(2)]

    # Use a full-box cutoff so S_{2 zeta} covers every mode of the box (exact R-space round-trip!).
    e_full = float(np.max(np.sum(np.asarray(g_cart) ** 2, axis=0))) + 1.0
    for mesh in (cpu_mesh_1x1, cpu_mesh_2x2):
        p_sz = int(mesh.size)
        g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 0.25 * e_full, p_sz, long_waves=long_waves)
        g_tables = g_grid.device_tables(mesh)
        atoms_sh = btf.build_sharded_atoms(
            at_idx, basis_np, np.full(n_at, n_s, dtype=np.int32), mesh,
            grid=grid, n_atoms=n_at, axis=g_grid.axis, n_blk=1,
        )
        for alias_free, want_ch in ((False, btf.THETA_COMPRESSED_65), (True, btf.THETA_COMPRESSED_42)):
            sets_g = btf.build_orbital_sets_g(
                theta_r_np, ker_np, atoms_sh, g_grid, g_tables,
                mesh=mesh, long_waves=long_waves, alias_free=alias_free,
            )
            assert len(sets_g) == 2
            for s_i in range(2):
                assert sets_g[s_i].theta.shape == (g_grid.n_2z_pad, want_ch)
                # Verify O(N_{2z} / P) per-device sharding!
                assert sets_g[s_i].theta.sharding.shard_shape(sets_g[s_i].theta.shape) == (
                    g_grid.n_2z_loc, want_ch,
                )
                got_66 = np.asarray(sets_g[s_i].to_rbox_66(mesh))
                scale = max(1.0, float(np.abs(ref_66[s_i]).max()))
                np.testing.assert_allclose(
                    got_66, ref_66[s_i], rtol=1e-13, atol=1e-13 * scale,
                    err_msg=f"{cell_name} mesh={mesh.shape} alias_free={alias_free} set={s_i}",
                )
                # Direct pre-compressed (n_2z_loc, 42|65) compress_theta_g_local parity + guard.
                co_zero = jnp.zeros((g_grid.n_2z_loc, 3), dtype=jnp.float64)
                co_rand = jnp.asarray(rng.standard_normal((g_grid.n_2z_loc, 3)), dtype=jnp.float64)
                th5x16 = jnp.asarray(rng.standard_normal((g_grid.n_2z_loc, btm.N_LEFT, btm.N_ORB)))
                th5x16 = th5x16.at[:, :btm.N_LEFT, :btm.N_LEFT].set(
                    0.5 * (th5x16[:, :btm.N_LEFT, :btm.N_LEFT] + jnp.swapaxes(th5x16[:, :btm.N_LEFT, :btm.N_LEFT], 1, 2))
                )
                raw_comp, _ = btf.compress_theta_g_local(th5x16, co_zero, alias_free=alias_free)
                ref_comp, ref_co0 = btf.compress_theta_g_local(th5x16, co_rand, alias_free=alias_free)
                got_comp, got_co0 = btf.compress_theta_g_local(raw_comp, co_rand, alias_free=alias_free)
                np.testing.assert_allclose(np.asarray(got_comp), np.asarray(ref_comp), rtol=1e-14, atol=1e-14)
                np.testing.assert_allclose(np.asarray(got_co0), np.asarray(ref_co0), rtol=1e-14, atol=1e-14)
                with pytest.raises(ValueError, match="pre-compressed"):
                    btf.compress_theta_g_local(raw_comp, co_rand, alias_free=(not alias_free))


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("with_atoms", [True, False])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.25, -0.15, 0.3)])
def test_arch_pg_plane_block_moment_and_pull_parity(
    request, monkeypatch, mesh_name, with_atoms, q_crys,
):
    """Exact <1e-12 parity between legacy R-space, Arch P-G n_blk==1, and Arch P-G n_blk>1
    (ISDF route_g plane-block streaming + ch-4 atom pre-pass + boundary-straddling spheres)
    for BOTH moment_program and pull_program + finish_and_fold_pull_g_program on P=1 & P=4."""
    mesh = request.getfixturevalue(mesh_name)
    p_sz = int(mesh.size)
    grid = (10, 8, 9)                                                   # axis=0 -> n_a=10 -> n_blk=3/4
    n_r = int(np.prod(grid))
    rng = np.random.default_rng(4200 + int(with_atoms) * 10 + (0 if q_crys[0] == 0 else 1))

    # G-sphere for F_nu strictly inside grid (|g| <= 2 -> |g2 - g1| <= 4 < min(grid)/2? Wait: box is 8..10).
    g_raw = np.array(
        [(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)],
        dtype=np.int32,
    )
    n_g, pad = len(g_raw), 2
    g = np.concatenate([g_raw, np.zeros((pad, 3), dtype=np.int32)], axis=0)
    live = np.concatenate([np.ones(n_g, dtype=bool), np.zeros(pad, dtype=bool)])
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)

    # Atoms with spheres explicitly straddling x=2/3, x=5/6, x=9/0 plane-block boundaries!
    n_at, n_s, rank = 5, 16, 3
    atoms_leg = None
    at_idx = at_pos = basis_np = counts_np = None
    if with_atoms:
        at_idx_list = []
        for a in range(n_at):
            x_vals = np.array([(2 * a + dx) % grid[0] for dx in range(4)], dtype=np.int32)
            pts_a = []
            for xv in x_vals:
                for yv in range(2):
                    for zv in range(2):
                        pts_a.append(xv * (grid[1] * grid[2]) + ((yv + a) % grid[1]) * grid[2] + ((zv + a) % grid[2]))
            at_idx_list.append(np.asarray(pts_a[:n_s], dtype=np.int32))
        at_idx = np.stack(at_idx_list, axis=0)
        at_pos = rng.uniform(-0.4, 0.4, size=(n_at, n_s, 3))
        basis_np = rng.standard_normal((n_at, n_s, rank))
        counts_np = np.full(n_at, n_s, dtype=np.int32)
        atoms_leg = btf.Atoms(
            jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(basis_np),
            jnp.asarray(btm.cover_table(at_idx, counts_np, n_r)),
        )

    # Build genuine orbital-derived theta_r (so 42-ch spectral derivative identities hold!).
    g_wfn = np.array(
        [(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)],
        dtype=np.int32,
    )
    box_wfn = np.ravel_multi_index(tuple((g_wfn % np.asarray(grid)).T), grid).astype(np.int32)
    assert btf.is_alias_free_wfn_grid(box_wfn[None], grid) is True
    g_cart = btm.box_momenta_device(grid, CART)
    ham_loc = btm.Hamiltonian(g_cart, jnp.asarray(CART), jnp.asarray(rng.standard_normal(grid)), None)
    coeff = rng.standard_normal((3, 1, len(g_wfn))) + 1j * rng.standard_normal((3, 1, len(g_wfn)))
    gf = btm.orbital_functions(
        jnp.asarray(coeff), jnp.asarray(box_wfn), jnp.asarray([0.1, -0.2, 0.15]),
        jnp.asarray([0.1, 0.3, 0.6]), ham_loc,
    )
    theta_r, _ = btm.add_tables(
        jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros(2),
        gf, jnp.asarray(rng.uniform(0.2, 1.0, size=(2, 3))),
    )
    ker_np = None
    if with_atoms:
        kr = rng.standard_normal((2, 3, n_at, rank, rank))
        ker_np = 0.5 * (kr + np.swapaxes(kr, -1, -2))
    long_waves = 1.5
    const_leg = [
        reference_constant_field_rows(
            theta_r[s_i], None if not with_atoms else jnp.asarray(ker_np[s_i]),
            atoms_leg, g_cart, grid=grid, long_waves=long_waves)
        for s_i in range(2)
    ]
    sets_leg = tuple(
        RefOrbitalSet(theta_r[s_i], const_leg[s_i], None if not with_atoms else jnp.asarray(ker_np[s_i]))
        for s_i in range(2)
    )

    waves_np, paired = btf.make_waves(
        np.asarray(q_crys), g, live, cart=CART, plan=plan, position=at_pos, skip_zero_phase=True,
    )
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    n_mu = 8
    block = 2
    f = (rng.standard_normal((n_mu, len(g))) + 1j * rng.standard_normal((n_mu, len(g)))) * live
    if paired:
        f = 0.5 * (f + np.conj(f[:, waves_np.partner]))
    s_mat = rng.standard_normal((4, n_mu, n_mu)) + (
        0.0 if paired else 1j * rng.standard_normal((4, n_mu, n_mu)))
    s_mat = 0.5 * (s_mat + np.conj(np.swapaxes(s_mat, -1, -2)))

    def put(x, spec=P()):
        return jax.tree.map(
            lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
            x,
        )

    w_on = put(waves_np)
    f_dev = put((btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    s_dev = put(s_mat, P(None, "x", "y"))

    # ---- Independent single-device R-space reference ----
    rf_ref = np.asarray(reference_right_factors(jnp.asarray(f), waves_j, sets_leg, atoms_leg, plan))
    ref_m = np.conj(np.swapaxes(
        np.einsum("mx,sknx->skmn", np.conj(f), rf_ref), 2, 3)).reshape(-1, n_mu, n_mu)
    if paired:
        ref_m = ref_m.real
    y_ref = np.einsum("kmn,ng->kmg", np.conj(s_mat), f)
    tab_leg_np, ker_leg_np = reference_pull_and_fold(
        jnp.asarray(y_ref), jnp.asarray(f), waves_j, atoms_leg, plan, g_cart, grid=grid, long_waves=long_waves)
    tab_leg_np = np.asarray(tab_leg_np)
    ker_leg_np = None if ker_leg_np is None else np.asarray(ker_leg_np)

    # ---- Arch P-G grid covering all G_2 - G_1 of zeta (and long_waves) ----
    e_zeta_max = float(np.max(np.sum((g_raw.astype(np.float64) @ CART) ** 2, axis=1))) + 1.0e-6
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, e_zeta_max, p_sz, long_waves=long_waves)
    g_tables = g_grid.device_tables(mesh)
    atoms_sh = (
        None if not with_atoms else btf.build_sharded_atoms(
            at_idx, basis_np, counts_np, mesh, grid=grid, n_atoms=n_at, axis=g_grid.axis, n_blk=1,
        )
    )
    if with_atoms:
        # Assert O(N_at / P) sharding of ShardedAtoms.basis!
        assert atoms_sh.basis.sharding.shard_shape(atoms_sh.basis.shape)[0] == (
            atoms_sh.basis.shape[0] // p_sz
        )

    # Project legacy tab_leg onto S_{2 zeta} for exact comparison (since PulledG only stores S_{2 zeta}!).
    tab_leg_g = np.fft.fftn(tab_leg_np.reshape(2, btm.N_LEFT, btm.N_ORB, *grid), axes=(-3, -2, -1), norm="forward")
    mask_2z = np.zeros(grid, dtype=bool)
    gi = g_grid.g_int_all[:g_grid.n_2z]
    mask_2z[gi[:, 0] % grid[0], gi[:, 1] % grid[1], gi[:, 2] % grid[2]] = True
    tab_leg_2z_np = np.fft.ifftn(tab_leg_g * mask_2z[None, None, None], axes=(-3, -2, -1), norm="forward").real.reshape(
        2, btm.N_LEFT, btm.N_ORB, n_r,
    )

    sets_g_42 = btf.build_orbital_sets_g(
        np.asarray(theta_r), ker_np, atoms_sh, g_grid, g_tables,
        mesh=mesh, long_waves=long_waves, alias_free=True,
    )
    sets_g_65 = btf.build_orbital_sets_g(
        np.asarray(theta_r), ker_np, atoms_sh, g_grid, g_tables,
        mesh=mesh, long_waves=long_waves, alias_free=False,
    )

    # Test n_blk == 1 (large cap) AND n_blk == 4 (small cap forcing plane-block streaming), the latter with
    # the boxes of all fields at once and of one block of fields at a time.
    for slab_cap, expect_multi_blk, boxes in ((256 << 20, False, 1 << 30), (200_000, True, 1 << 30), (200_000, True, 1)):
        _, n_pg_chk, n_blk_chk = btf.choose_plane_blocks(grid, 2, axis=g_grid.axis, cap_bytes=slab_cap)
        if expect_multi_blk:
            assert n_blk_chk >= 3, f"expected n_blk >= 3, got {n_blk_chk} (n_pg={n_pg_chk})"
        else:
            assert n_blk_chk == 1

        with monkeypatch.context() as mp:
            mp.setattr(btf, "_PLANE_SLAB_BYTES", slab_cap)
            mp.setattr(btf, "_FIELD_BOXES_MIN_BYTES", boxes)
            btf.moment_program.cache_clear()
            btf.pull_program.cache_clear()
            btf._pull_program_pg_jit.cache_clear()

            # Check BOTH 42-ch and 65-ch sets in moment_program!
            for tag, sets_g in (("42ch", sets_g_42), ("65ch", sets_g_65)):
                got_m = np.asarray(btf.moment_program(mesh, plan, block, paired, 2, with_atoms)(
                    f_dev, w_on, tuple(sets_g), atoms_sh))
                np.testing.assert_allclose(
                    got_m, ref_m, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(ref_m).max())),
                    err_msg=f"moment mismatch mesh={mesh_name} atoms={with_atoms} q={q_crys} n_blk={n_blk_chk} {tag}",
                )

            # Check empty_pull_for_crystal -> pull_program -> finish_and_fold_pull_g_program!
            crys_stub = type("Stub", (), {"g_grid": g_grid, "g_tables": g_tables, "atoms": atoms_sh, "grid": grid})()
            acc_g = btf.empty_pull_for_crystal(mesh, crys_stub, plan=plan)
            assert isinstance(acc_g, btf.PulledG)
            assert acc_g.table.sharding.shard_shape(acc_g.table.shape) == (g_grid.n_2z_loc, btf.ACC_G_ROWS)
            acc_g = btf.pull_program(mesh, plan, block, paired, with_atoms)(
                acc_g, f_dev, s_dev, w_on, atoms_sh)
            # Shared g_tables must NOT be deleted by pull_program donation!
            assert not g_tables.g_int.is_deleted()

            tab_g_sh, ker_g_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, with_atoms)(
                acc_g, atoms_sh, long_waves)
            assert acc_g.table.is_deleted() and not g_tables.g_int.is_deleted()
            tab_g_r = np.asarray(btf.expand_table_g_to_rbox_program(mesh, g_grid)(tab_g_sh, g_tables))
            np.testing.assert_allclose(
                tab_g_r, tab_leg_2z_np,
                rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(tab_leg_2z_np).max())),
                err_msg=f"pull table mismatch mesh={mesh_name} atoms={with_atoms} q={q_crys} n_blk={n_blk_chk}",
            )
            if with_atoms:
                assert acc_g.kernel.is_deleted()
                assert ker_g_sh.sharding.shard_shape(ker_g_sh.shape)[0] == (ker_g_sh.shape[0] // p_sz)
                ker_g_np = np.transpose(np.asarray(ker_g_sh)[:n_at], (1, 2, 0, 3, 4))
                np.testing.assert_allclose(
                    ker_g_np, ker_leg_np,
                    rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(ker_leg_np).max())),
                    err_msg=f"pull kernel mismatch mesh={mesh_name} q={q_crys} n_blk={n_blk_chk}",
                )
            else:
                assert ker_g_sh is None
    btf.moment_program.cache_clear()
    btf.pull_program.cache_clear()


def test_sharded_atoms_balanced_a2a_slab_packing_parity(cpu_mesh_2x2, monkeypatch):
    """Force imbalanced atom counts so ``ensure_atom_slabs`` runs the ``all_to_all`` balancing
    branch (``use_local=False``) on 4-device ``cpu_mesh_2x2`` and verify <1e-12 parity."""
    mesh = cpu_mesh_2x2
    grid = (10, 8, 8)
    n_r = int(np.prod(grid))
    rng = np.random.default_rng(7711)
    g_raw = np.array(
        [(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)],
        dtype=np.int32,
    )
    live = np.ones(len(g_raw), dtype=bool)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)

    # 8 atoms (2 per rank on P=4), but ONLY rank 0's atoms (0 and 1) have nonzero sphere points!
    # That makes k_local_max >> 2 * k_balanced, triggering the balanced all_to_all redistribution path!
    n_at, n_s, rank = 8, 200, 3
    at_idx = np.zeros((n_at, n_s), dtype=np.int32)
    counts = np.zeros(n_at, dtype=np.int32)
    for a in (0, 1):
        at_idx[a] = rng.choice(n_r, size=n_s, replace=False).astype(np.int32)
        counts[a] = n_s
    at_pos = rng.uniform(-0.3, 0.3, size=(n_at, n_s, 3))
    basis_np = rng.standard_normal((n_at, n_s, rank))
    basis_np[2:] = 0.0
    ker_raw = rng.standard_normal((1, 3, n_at, rank, rank))
    ker_np = 0.5 * (ker_raw + np.swapaxes(ker_raw, -1, -2))
    ker_np[:, :, 2:] = 0.0

    theta_r = rng.standard_normal((1, btm.N_LEFT, btm.N_ORB, n_r))
    # Physical orbital tables are symmetric on the leading 5x5 block (Theta_{IJ} == Theta_{JI}).
    theta_r[:, :btm.N_LEFT, :btm.N_LEFT] = 0.5 * (
        theta_r[:, :btm.N_LEFT, :btm.N_LEFT] + np.swapaxes(theta_r[:, :btm.N_LEFT, :btm.N_LEFT], 1, 2)
    )
    g_cart = btm.box_momenta_device(grid, CART)
    atoms_leg = btf.Atoms(
        jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(basis_np),
        jnp.asarray(btm.cover_table(at_idx, counts, n_r)),
    )
    const_leg = reference_constant_field_rows(
        jnp.asarray(theta_r[0]), jnp.asarray(ker_np[0]), atoms_leg, g_cart, grid=grid, long_waves=1.5)
    sets_leg = (RefOrbitalSet(jnp.asarray(theta_r[0]), const_leg, jnp.asarray(ker_np[0])),)

    waves_np, paired = btf.make_waves(
        np.array([0.2, -0.1, 0.05]), g_raw, live, cart=CART, plan=plan, position=at_pos)
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    n_mu = 8
    f = rng.standard_normal((n_mu, len(g_raw))) + 1j * rng.standard_normal((n_mu, len(g_raw)))
    s_raw = rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu))
    s_mat = 0.5 * (s_raw + np.conj(np.swapaxes(s_raw, -1, -2)))

    def put(x, spec=P()):
        return jax.tree.map(
            lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)), x)

    w_on, f_dev, s_dev = put(waves_np), put(f[None], P(None, ("x", "y"), None)), put(s_mat, P(None, "x", "y"))
    rf_ref = np.asarray(reference_right_factors(jnp.asarray(f), waves_j, sets_leg, atoms_leg, plan))
    ref_m = np.conj(np.swapaxes(
        np.einsum("mx,sknx->skmn", np.conj(f), rf_ref), 2, 3)).reshape(-1, n_mu, n_mu)
    y_ref = np.einsum("kmn,ng->kmg", np.conj(s_mat), f)
    _, ker_leg = reference_pull_and_fold(
        jnp.asarray(y_ref), jnp.asarray(f), waves_j, atoms_leg, plan, g_cart, grid=grid, long_waves=1.5)

    e_zeta = float(np.max(np.sum((g_raw.astype(np.float64) @ CART) ** 2, axis=1))) + 1.0e-6
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, e_zeta, int(mesh.size), long_waves=1.5)
    g_tables = g_grid.device_tables(mesh)
    atoms_sh = btf.build_sharded_atoms(
        at_idx, basis_np, counts, mesh, grid=grid, n_atoms=n_at, axis=g_grid.axis, n_blk=3, n_pg=4)
    assert atoms_sh.slabs is not None and atoms_sh.slabs.n_blk == 3
    sets_g = btf.build_orbital_sets_g(
        theta_r, ker_np, atoms_sh, g_grid, g_tables,
        mesh=mesh, long_waves=1.5, alias_free=False,
    )
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_PLANE_SLAB_BYTES", 150_000)
        btf.moment_program.cache_clear()
        btf.pull_program.cache_clear()
        got_m = np.asarray(btf.moment_program(mesh, plan, 2, paired, 1, True)(
            f_dev, w_on, tuple(sets_g), atoms_sh))
        crys_stub = type("Stub", (), {"g_grid": g_grid, "g_tables": g_tables, "atoms": atoms_sh, "grid": grid})()
        acc_g = btf.empty_pull_for_crystal(mesh, crys_stub, plan=plan)
        acc_g = btf.pull_program(mesh, plan, 2, paired, True)(acc_g, f_dev, s_dev, w_on, atoms_sh)
        _, ker_g_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(acc_g, atoms_sh, 1.5)
    np.testing.assert_allclose(got_m, ref_m, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(ref_m).max())))
    ker_g_np = np.transpose(np.asarray(ker_g_sh)[:n_at], (1, 2, 0, 3, 4))
    np.testing.assert_allclose(
        ker_g_np, np.asarray(ker_leg),
        rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(np.asarray(ker_leg)).max())),
    )
    btf.moment_program.cache_clear()
    btf.pull_program.cache_clear()


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.25, -0.1, 0.3)])
def test_half_pull_projection_equals_pull_program_kernel_and_handoff(request, mesh_name, q_crys):
    """Pair test (docs/architecture/forces.md:52):
    1. Projecting ``summed_half_pull_program`` onto ``atoms.basis`` on the first leg equals the
       atomic ``kernel`` (value slice) of ``pull_program(..., with_atoms=True)`` +
       ``finish_and_fold_pull_g_program`` for both ``paired=False`` and ``paired=True``.
    2. ``pull_program(..., return_turned=True)`` hands back ``[F, y_1, y_2, y_3]`` matching
       ``turn_fields_program`` to < 1e-13.
    3. Real-at-Gamma/TRIM 2-for-1 packing (``paired=True``) matches unpacked (``paired=False``)
       to < 1e-13 on both ``real_rows`` and complex even fields, and halves the IFFT batch count.
    """
    mesh = request.getfixturevalue(mesh_name)
    grid = (7, 7, 10)
    rng, g, live, plan, atoms, pos, _ = _make_problem(grid, n_sets=1, with_atoms=True, seed=314)
    n_at, n_s, rank = (int(d) for d in atoms.basis.shape)
    assert btf.half_pull_bytes(n_at, n_s, rank) == 2 * 8 * 3 * n_at * n_s * rank

    waves_np, paired = btf.make_waves(
        np.asarray(q_crys), g, live, cart=CART, plan=plan, position=pos, skip_zero_phase=True)
    n_mu, block, long_waves = 8, 2, 2.2
    f = (rng.standard_normal((n_mu, len(g))) + 1j * rng.standard_normal((n_mu, len(g)))) * live
    if paired:
        f = 0.5 * (f + np.conj(f[:, waves_np.partner]))
    s_mat = rng.standard_normal((4, n_mu, n_mu)) + (
        0.0 if paired else 1j * rng.standard_normal((4, n_mu, n_mu)))
    s_mat = 0.5 * (s_mat + np.conj(np.swapaxes(s_mat, -1, -2)))

    def put(x, spec=P()):
        return jax.tree.map(
            lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)), x)

    w_on = put(waves_np)
    f_dev = put((btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    s_dev = put(s_mat, P(None, "x", "y"))

    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    atoms_sh = btf.build_sharded_atoms(
        np.asarray(atoms.index), np.asarray(atoms.basis),
        np.full(n_at, n_s, dtype=np.int32),
        mesh, grid=grid, n_atoms=n_at, axis=g_grid.axis, n_blk=1,
    )
    atoms_rep = put(atoms)

    # 1. Reference atomic kernel from pull_program(..., with_atoms=True)
    crys_with = type("Stub", (), {"g_grid": g_grid, "g_tables": g_tables, "atoms": atoms_sh, "grid": grid})()
    acc_ref = btf.empty_pull_for_crystal(mesh, crys_with, plan=plan)
    acc_ref = btf.pull_program(mesh, plan, block, paired, True)(acc_ref, f_dev, s_dev, w_on, atoms_sh)
    tab_ref_g, ker_ref_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(
        acc_ref, atoms_sh, long_waves)
    ker_ref = np.asarray(ker_ref_sh)[:n_at, 0]                       # (n_at, 3, r, r) value slice

    # 2. Handoff path: pull_program(..., with_atoms=False, return_turned=True) -> half_pull_program
    crys_no = type("Stub", (), {"g_grid": g_grid, "g_tables": g_tables, "atoms": None, "grid": grid})()
    acc_open = btf.empty_pull_for_crystal(mesh, crys_no, plan=plan)
    acc_open, turned_handoff = btf.pull_program(mesh, plan, block, paired, False, return_turned=True)(
        acc_open, f_dev, s_dev, w_on, None)
    turned_direct = btf.turn_fields_program(mesh, paired)(f_dev, s_dev[1:])
    np.testing.assert_allclose(
        np.asarray(turned_handoff), np.asarray(turned_direct),
        rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(turned_direct)).max())),
    )

    tab_open_g, constant = btf.finish_and_fold_pull_g_program(
        mesh, g_grid, False, with_constant=True)(acc_open, None, long_waves)
    np.testing.assert_allclose(
        np.asarray(tab_open_g), np.asarray(tab_ref_g),
        rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(tab_ref_g)).max())),
    )

    for many in (1, 2):
        half = jnp.zeros((int(mesh.size), n_at, n_s, 3, rank), device=NamedSharding(mesh, P(("x", "y"))))
        half = btf.half_pull_program(mesh, plan, block, many, paired)(half, turned_handoff, w_on, atoms_rep)
        summed = btf.summed_half_pull_program(mesh, grid)(half, constant, atoms_rep)
        ker_proj = np.einsum("asr,askq->akrq", np.asarray(atoms.basis), np.asarray(summed))
        np.testing.assert_allclose(
            ker_proj, ker_ref,
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(ker_ref).max())),
            err_msg=f"half_pull projection mismatch mesh={mesh_name} q={q_crys} paired={paired} many={many}",
        )

    # 3. Direct bit-exact parity (< 1e-13) of paired=True (2-for-1 packed) vs paired=False (unpacked)
    if paired:
        f_cplx_dev = put(f[None], P(None, ("x", "y"), None))
        s_cplx_dev = put(s_mat.astype(np.complex128), P(None, "x", "y"))
        acc_unpacked = btf.empty_pull_for_crystal(mesh, crys_with, plan=plan)
        acc_unpacked = btf.pull_program(mesh, plan, block, False, True)(
            acc_unpacked, f_cplx_dev, s_cplx_dev, w_on, atoms_sh)
        tab_unp_g, ker_unp_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(
            acc_unpacked, atoms_sh, long_waves)
        np.testing.assert_allclose(
            np.asarray(tab_ref_g), np.asarray(tab_unp_g),
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(tab_unp_g)).max())),
        )
        np.testing.assert_allclose(
            np.asarray(ker_ref_sh)[:n_at], np.asarray(ker_unp_sh)[:n_at],
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(ker_unp_sh)[:n_at]).max())),
        )
        # Also test paired=True with complex128 input field & complex128 real-valued s_mat.
        acc_p_cplx = btf.empty_pull_for_crystal(mesh, crys_with, plan=plan)
        acc_p_cplx, turned_p_cplx = btf.pull_program(mesh, plan, block, True, True, return_turned=True)(
            acc_p_cplx, f_cplx_dev, s_cplx_dev, w_on, atoms_sh)
        np.testing.assert_allclose(
            np.asarray(turned_p_cplx), np.asarray(turned_handoff),
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(turned_handoff)).max())),
        )
        tab_pc_g, ker_pc_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(
            acc_p_cplx, atoms_sh, long_waves)
        np.testing.assert_allclose(
            np.asarray(tab_pc_g), np.asarray(tab_unp_g),
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(tab_unp_g)).max())),
        )
        np.testing.assert_allclose(
            np.asarray(ker_pc_sh)[:n_at], np.asarray(ker_unp_sh)[:n_at],
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(ker_unp_sh)[:n_at]).max())),
        )


def test_hexagonal_s2z_orbit_closure_and_alias_free_use_exact_rinv():
    """Regression for hexagonal non-orthogonal crystal symmetries (S^T != S^{-1}):
    S2ZetaGrid.from_cutoff and is_alias_free_wfn_grid must close under (S, S^{-1}) rather than
    (S, S^T), avoiding 7x |G|^2 blowup and Nyquist leakage on hBN/MoS2-like hexagonal boxes."""
    from types import SimpleNamespace

    # Hexagonal reciprocal lattice (60 deg between b1 and b2: |b1|^2 = |b2|^2 = 4/3, b1.b2 = 2/3).
    bvec = np.array(
        [[1.0, 1.0 / np.sqrt(3.0), 0.0],
         [0.0, 2.0 / np.sqrt(3.0), 0.0],
         [0.0, 0.0, 0.5]],
        dtype=np.float64,
    )
    # 120-deg and 60-deg hexagonal rotations in crystal coordinates (S^T != S^{-1}!).
    c3 = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=np.int64)
    c6 = np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    sym_mats = np.stack([
        np.eye(3, dtype=np.int64), c6, c3, -np.eye(3, dtype=np.int64),
        c3 @ c3, c6 @ c3 @ c3,
    ])
    rinv_mats = np.rint(np.linalg.inv(sym_mats.astype(np.float64))).astype(np.int64)
    assert not np.array_equal(c3.T, rinv_mats[2])
    sym = SimpleNamespace(sym_matrices=sym_mats)

    grid = (12, 12, 8)
    # Cutoff keeping |G|^2 <= 4 * 0.4 = 1.6 -> exact first hexagonal ring |b|^2 = 4/3 (~1.333),
    # whereas g=(1,-1,0) @ c3.T = (1, 2, 0) has |G|^2 = 28/3 (~9.333 = 7x blowup!).
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, bvec, 0.4, mesh_size=4, sym=sym)
    assert g_grid.is_full_box is False
    g_live = g_grid.g_int_all[g_grid.valid_all]
    g2_live = np.sum((g_live.astype(np.float64) @ bvec) ** 2, axis=1)
    assert float(g2_live.max()) <= 1.6 * (1.0 + 1.0e-5)
    # Zero Nyquist modes leaked into non-full-box S_{2z}.
    assert not bool(np.any(2 * np.abs(g_live) == np.asarray(grid)[None, :]))
    # Exact orbit closure under both G @ S (mod N) and G @ S^{-1} (mod N).
    kept_set = {tuple(int(v) for v in (g % grid)) for g in g_live}
    for s_mat, rinv_mat in zip(sym_mats, rinv_mats):
        for g_rot in (g_live @ s_mat, g_live @ rinv_mat):
            rot_set = {tuple(int(v) for v in (g % grid)) for g in g_rot}
            assert rot_set == kept_set

    # is_alias_free_wfn_grid on hex ring (span <= 2 on 8x8x6 box -> 2*span = 4 < 8) must stay True!
    # Under bogus S^T, (1, -1, 0) -> (1, 2, 0) and (-1, 1, 0) -> (-1, -2, 0) gave span 4 -> 2*4 >= 8 (False!).
    hex_grid = (8, 8, 6)
    g_ring = np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, -1, 0), (-1, 1, 0)], dtype=np.int32)
    box_ring = np.ravel_multi_index(tuple((g_ring % np.asarray(hex_grid)).T), hex_grid).astype(np.int32)
    assert btf.is_alias_free_wfn_grid(box_ring[None], hex_grid, sym=sym) is True



