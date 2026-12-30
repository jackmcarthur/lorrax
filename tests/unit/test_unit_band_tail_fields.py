"""Tests of ``gw.band_tail_fields``: fields of one q against the orbital tables and the atoms.

1. ``right_factors`` and ``pull_block`` on one device against an independent 15-channel reference.
2. The distributed programs against the same references: ``moment_program`` and ``pull_program`` for the tables, with the
   planes of the grid at once and in blocks and with the fields in several parts, and the atoms on top of them
   (``atom_projection_program``, ``atom_moments_program``, ``atom_pulls_program``).
3. The same atom programs and ``half_pull_program`` against sums written out from their definition.
4. CUDA HLO structure of the single-device helpers: no loop, no transpose and no batched product on the grid.
5. ``theta_G`` in 42 and 65 channels against the tables on the grid.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common.fft_helpers import SphereBoxPlan                     # noqa: E402
from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402
from tests._closure_tools import by_atom, hermitian, moments, pulls, put  # noqa: E402


CART = np.array([[0.78, 0.04, 0.0], [0.02, 0.74, -0.05], [0.0, 0.03, 0.81]], dtype=np.float64)


def _reference_right_factors(x, waves: btf.Waves, sets, atoms: btf.Atoms | None, plan):
    """Independent unoptimized 15-channel reference for ``right_factors``."""
    n_r = int(np.prod(plan.fft_grid))
    box = plan.scatter_to_compact(waves.second[:, None] * x[None], waves.index, compact_index=True)
    e2 = plan.compact_to_rbox(box, norm="forward").reshape(15, x.shape[0], n_r)
    e1 = [h * e2[j] for j, h in zip(btf._FIRST, btf._HALF)]
    c = None
    if atoms is not None:
        s = jnp.take(e1[1], atoms.index, axis=1)
        if waves.phase is not None:
            s = s * waves.phase[None]
        c = jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag], axis=0), atoms.basis)
    left = [h * jnp.conj(waves.second[j]) for j, h in zip(btf._FIRST, btf._HALF)]
    out = []
    for theta, constant, kernel in sets:
        s0 = theta[0, 0] * e1[1]
        s1 = sum(theta[0, j] * e1[j] for j in range(btm.N_LEFT)) - constant[0] * e1[1]
        s2 = [sum(theta[i, j] * e1[j] for j in range(btm.N_LEFT)) for i in range(btm.N_LEFT)]
        s3 = [sum(theta[i, col] * e2[j] for j, col in enumerate(btm.SECOND_POWER))
              for i in range(btm.N_LEFT)]
        s2[1] = s2[1] - constant[1] * e1[1]
        s3[1] = s3[1] - constant[2] * e1[1]
        if c is not None:
            kc = jnp.einsum("tarq,abq->tabr", kernel, c)
            sp = jnp.einsum("tabr,asr->tbas", kc, atoms.basis)
            re, im = jnp.split(sp, 2, axis=1)
            sc = jax.lax.complex(re, im)
            if waves.phase is not None:
                sc = sc * jnp.conj(waves.phase)[None, None]
            u = n_r * btm.spread(sc, atoms.cover)
            s1 = s1 + u[0]
            s2[1] = s2[1] + u[1]
            s3[1] = s3[1] + u[2]
        y_all = jnp.stack([s0, s1, *s2, *s3], axis=0)
        g = btf._to_waves(y_all, waves, plan)
        out.append(jnp.stack([
            g[0], g[1],
            sum(left[i] * g[2 + i] for i in range(btm.N_LEFT)),
            sum(left[i] * g[2 + btm.N_LEFT + i] for i in range(btm.N_LEFT)),
        ], axis=0))
    return jnp.stack(out, axis=0)


def _reference_pull_block(y, x, waves: btf.Waves, atoms: btf.Atoms | None, plan):
    """Independent unoptimized 15-channel reference for ``pull_block``."""
    n_r = int(np.prod(plan.fft_grid))
    b = int(x.shape[0])
    e2_box = plan.scatter_to_compact(
        waves.second[:, None] * x[None], waves.index, compact_index=True)
    e2 = plan.compact_to_rbox(e2_box, norm="forward").reshape(15, b, n_r)
    e1 = [h * e2[j] for j, h in zip(btf._FIRST, btf._HALF)]
    first = jnp.stack([h * waves.second[j] for j, h in zip(btf._FIRST, btf._HALF)])[:, None]
    t_in = jnp.concatenate([y[:2], first * y[2], first * y[3]], axis=0)
    t = plan.compact_to_rbox(
        plan.scatter_to_compact(t_in, waves.index, compact_index=True),
        norm="forward").reshape(12, b, n_r)
    t2, t3 = t[2:7], t[7:]

    def dot(a, b_arr):
        return jnp.sum(a.real * b_arr.real + a.imag * b_arr.imag, axis=0)

    rows = [dot(t[0], e1[1])[None]]
    rows.append(jnp.stack([dot(t[1], e1[j]) for j in range(btm.N_LEFT)], axis=0))
    rows.append(jnp.stack([dot(t2[i], e1[j]) for i in range(btm.N_LEFT)
                           for j in range(btm.N_LEFT)], axis=0))
    rows.append(jnp.stack([dot(t3[i], e2[j]) for i in range(btm.N_LEFT)
                           for j in range(len(btm.SECOND_POWER))], axis=0))
    table = jnp.concatenate(rows, axis=0)
    kernel = None
    if atoms is not None:
        def _on(f_r):
            s = jnp.take(f_r, atoms.index, axis=1)
            if waves.phase is not None:
                s = s * waves.phase[None]
            return jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag], axis=0), atoms.basis)
        c = _on(e1[1])
        zs = jnp.stack([_on(t[1]), _on(t2[1]), _on(t3[1])], axis=0)
        kernel = jnp.einsum("kabr,abq->karq", zs, c)
    return btf.Pulled(table, kernel)


def _reference_fold_constant(table, constant, kernel, atoms: btf.Atoms | None, g_cart, *, grid, long_waves: float):
    """Independent unoptimized reference for constant-field folding (adjoint of ``constant_field_rows``)."""
    n_r = int(np.prod(grid))
    first = np.asarray(btf._first_on_box(grid, g_cart))
    c_lp = np.asarray(btf._low_pass(constant, grid, g_cart, long_waves))
    tab = np.asarray(table, dtype=np.float64).copy()
    for e in range(tab.shape[0]):
        tab[e, 0, 1] += c_lp[e, 0]
        for col, c_idx in ((1, 1), (5, 2)):
            cg = np.fft.fftn(c_lp[e, c_idx].reshape(*grid), axes=(-3, -2, -1))
            tab[e, :, col] += np.fft.ifftn(first * cg[None], axes=(-3, -2, -1)).real.reshape(btm.N_LEFT, n_r)
    if atoms is None:
        return tab, None
    bas, idx = np.asarray(atoms.basis), np.asarray(atoms.index)
    a = n_r * np.einsum("asr,epas->epar", bas, c_lp[:, :, idx])
    one = np.einsum("epar,aq->eparq", a, np.sum(bas, axis=1))
    return tab, np.asarray(kernel, dtype=np.float64) + 0.5 * (one + np.swapaxes(one, -1, -2))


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
        sets.append(btf.OrbitalSet(
            jnp.asarray(rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))),
            jnp.asarray(rng.standard_normal((3, n_r))),
            km,
        ))
    return rng, g, live, plan, atoms, pos, tuple(sets)


def _fields(rng, n_mu: int, live, waves_np, paired: bool):
    """Random fields ``(nu, n_G)``, real functions of r where two of them may share a transform."""
    f = (rng.standard_normal((n_mu, len(live))) + 1j * rng.standard_normal((n_mu, len(live)))) * live
    return 0.5 * (f + np.conj(f[:, waves_np.partner])) if paired else f


def _crystal(g_grid, g_tables, atoms, grid):
    return type("Stub", (), {"g_grid": g_grid, "g_tables": g_tables, "atoms": atoms, "grid": grid})()


@pytest.mark.parametrize("grid", [(7, 7, 10), (1, 1, 503)])
@pytest.mark.parametrize("n_sets", [1, 2])
@pytest.mark.parametrize("with_atoms", [True, False])
def test_right_factors_and_pull_block_exact_reference_parity(grid, n_sets, with_atoms):
    """Exact <1e-13 parity against 15-channel reference on divisible and prime grids,
    Gamma phase=None and complex phase, standalone and hoisted ``_thetas``/``_consts``."""
    rng, g, live, plan, atoms, pos, sets = _make_problem(
        grid, n_sets=n_sets, with_atoms=with_atoms, seed=100 + n_sets + int(with_atoms))
    n_r = int(np.prod(grid))
    b = 4
    for q_crys, skip_zero in [(np.zeros(3), True), (np.array([0.2, -0.15, 0.3]), False)]:
        waves_np, paired = btf.make_waves(
            q_crys, g, live, cart=CART, plan=plan, position=pos, skip_zero_phase=skip_zero)
        waves = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
        x = (rng.standard_normal((b, len(g))) + 1j * rng.standard_normal((b, len(g)))) * live
        if paired:
            x = 0.5 * (x + np.conj(x[:, waves_np.partner]))
        y = (rng.standard_normal((4, b, len(g))) + 1j * rng.standard_normal((4, b, len(g)))) * live
        x_j, y_j = jnp.asarray(x), jnp.asarray(y)

        rf_ref = np.asarray(_reference_right_factors(x_j, waves, sets, atoms, plan))
        pb_ref = _reference_pull_block(y_j, x_j, waves, atoms, plan)
        rf_got = np.asarray(btf.right_factors(x_j, waves, sets, atoms, plan))
        np.testing.assert_allclose(
            rf_got, rf_ref, rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(rf_ref).max())))
        pb_got = btf.pull_block(btf.empty_pull(n_r, atoms), y_j, x_j, waves, atoms, plan)
        np.testing.assert_allclose(
            np.asarray(pb_got.table), np.asarray(pb_ref.table),
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(pb_ref.table)).max())))
        if with_atoms:
            np.testing.assert_allclose(
                np.asarray(pb_got.kernel), np.asarray(pb_ref.kernel),
                rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(pb_ref.kernel)).max())))
        else:
            assert pb_got.kernel is None


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.25, -0.1, 0.3)])
def test_mesh_programs_and_finish_and_fold_parity(request, monkeypatch, mesh_name, q_crys):
    """Moments and pulls of all ranks, atoms included, equal the single-device references (<1e-12): moments with the rows
    in one block and in many, pulls with the fields at once and in parts that do not divide them."""
    mesh = request.getfixturevalue(mesh_name)
    grid = (7, 7, 10)
    rng, g, live, plan, atoms, pos, raw_sets = _make_problem(
        grid, n_sets=2, seed=78)
    g_cart_np = btm.box_momenta(grid, CART)
    g_cart_j = jnp.asarray(g_cart_np)
    long_waves = 2.4
    # Symmetrize leading 5x5 theta block and compute matching constant_field_rows for Arch P-G parity.
    thetas_np = np.stack([np.asarray(s.theta) for s in raw_sets], axis=0)
    thetas_np[:, :btm.N_LEFT, :btm.N_LEFT] = 0.5 * (
        thetas_np[:, :btm.N_LEFT, :btm.N_LEFT] + np.swapaxes(thetas_np[:, :btm.N_LEFT, :btm.N_LEFT], 1, 2)
    )
    ker_np = np.stack([np.asarray(s.kernel) for s in raw_sets], axis=0)
    sets = tuple(
        btf.OrbitalSet(
            jnp.asarray(thetas_np[s_i]),
            btf.constant_field_rows(
                jnp.asarray(thetas_np[s_i]), jnp.asarray(ker_np[s_i]),
                atoms, g_cart_j, grid=grid, long_waves=long_waves,
            ),
            jnp.asarray(ker_np[s_i]),
        )
        for s_i in range(2)
    )

    waves_np, paired = btf.make_waves(
        np.asarray(q_crys), g, live, cart=CART, plan=plan, position=pos)
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    n_mu = 12
    block = 2
    f = _fields(rng, n_mu, live, waves_np, paired)
    s_mat = hermitian(rng, (4, n_mu, n_mu), paired)
    w_on = put(mesh, waves_np)
    f_dev = put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    s_dev = put(mesh, s_mat, P(None, "x", "y"))

    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    n_at = int(atoms.basis.shape[0])
    atoms_sh = btf.build_sharded_atoms(
        np.asarray(atoms.index), np.asarray(atoms.basis), np.full(n_at, int(atoms.index.shape[1]), dtype=np.int32),
        mesh, grid=grid, n_atoms=n_at)
    sets_g = tuple(btf.build_orbital_sets_g(
        thetas_np, ker_np, atoms_sh, g_grid, g_tables,
        mesh=mesh, long_waves=long_waves, alias_free=False,
    ))

    # Rows of all fields in one block, and one block of rows after the other.
    rf_ref = np.asarray(_reference_right_factors(jnp.asarray(f), waves_j, sets, atoms, plan))
    want_m = np.conj(np.swapaxes(
        np.einsum("mx,sknx->skmn", np.conj(f), rf_ref), 2, 3)).reshape(-1, n_mu, n_mu)
    if paired:
        want_m = want_m.real
    for super_cap in (512 << 20, 1):
        btf.moment_program.cache_clear()
        with monkeypatch.context() as mp:
            mp.setattr(btf, "_R_SUPER_TILE_BYTES", super_cap)
            got_m = moments(mesh, plan, block, paired, f_dev, w_on, sets_g, atoms_sh)
        np.testing.assert_allclose(
            np.asarray(got_m), want_m, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(want_m).max())))
    btf.moment_program.cache_clear()

    # pull_program + finish_and_fold_pull_g_program vs single-device reference.
    y_ref = np.einsum("kmn,ng->kmg", np.conj(s_mat), f)
    pb_ref = _reference_pull_block(jnp.asarray(y_ref), jnp.asarray(f), waves_j, atoms, plan)
    tab_r, ker_r = _reference_fold_constant(
        *btf.pulled_tables(pb_ref), atoms, g_cart_j, grid=grid, long_waves=long_waves)

    btf.pull_program.cache_clear()
    btf.finish_and_fold_pull_g_program.cache_clear()
    btf._finish_and_fold_pull_g_jit.cache_clear()
    crystal = _crystal(g_grid, g_tables, atoms_sh, grid)
    n_rank = n_mu // int(mesh.size)
    # All fields at once, then parts that do not divide them; ``long_waves`` as a number and as an array (one program).
    for lw, n_rows in ((long_waves, n_rank), (put(mesh, np.float64(long_waves)), n_rank - 1)):
        acc_got = pulls(mesh, plan, block, paired, f_dev, s_dev, w_on, crystal, n_rows)
        tab_g_sh, ker_g_sh = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(
            acc_got, atoms_sh, lw)
        assert acc_got.table.is_deleted() and not g_tables.g_int.is_deleted()
        tab_g = np.asarray(btf.expand_table_g_to_rbox_program(mesh, g_grid)(tab_g_sh, g_tables))
        np.testing.assert_allclose(
            tab_g, tab_r, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(tab_r).max())))
        assert acc_got.kernel.is_deleted()
        ker_g = np.transpose(np.asarray(ker_g_sh)[:n_at], (1, 2, 0, 3, 4))
        np.testing.assert_allclose(ker_g, ker_r, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(ker_r).max())))
    assert btf._finish_and_fold_pull_g_jit.cache_info().currsize == 1
    btf.pull_program.cache_clear()


def _assert_zero_nr_transposes_and_barriers(hlo: str, n_r: int, grid: tuple[int, int, int]):
    """Assert zero scan loops, DUS, opt-barriers, batched n_r dots, and n_r/r_c transposes."""
    assert "while(" not in hlo
    assert "dynamic-update-slice(" not in hlo
    assert "opt-barrier(" not in hlo
    assert "optimization-barrier(" not in hlo
    grid_sig = ",".join(str(d) for d in grid)
    nr_str = str(n_r)
    for ln in hlo.splitlines():
        m = re.match(r"^\s*(?:ROOT\s+)?\S+\s*=\s*(\S+)\s+([a-zA-Z0-9_-]+)\(", ln)
        if not m:
            continue
        shape_str, op = m.group(1), m.group(2)
        if op == "dot":
            assert nr_str not in shape_str and grid_sig not in shape_str, ln
        elif op == "transpose":
            assert nr_str not in shape_str and grid_sig not in shape_str, ln
            dims = [int(d) for d in re.findall(r"\d+", shape_str.split("[", 1)[-1].split("]", 1)[0])]
            assert all(d < 256 for d in dims), f"n_r/r_c transpose found: {ln.strip()}"


@pytest.mark.parametrize("with_atoms", [False, True])
def test_cuda_hlo_has_zero_scan_dus_or_batched_nr_dot(with_atoms):
    """CUDA HLO structural guard on Si32 shape (96x48x48, n_r=221184, b=17/26, n_sets=2):
    zero ``while(``, zero ``dynamic-update-slice(``, zero ``opt-barrier(``, zero ``dot(`` on
    ``n_r``, zero ``transpose(`` on ``n_r`` or ``r_c`` chunks, zero ``_add_atom_ch1``/``y3``
    complex concatenates, and zero ``e1`` complex concatenate or ``(4, b, n_r)`` atom gather."""
    grid = (96, 48, 48)
    n_r = int(np.prod(grid))
    g_raw = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)],
                     dtype=np.int32)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    waves_np, _ = btf.make_waves(np.zeros(3), g_raw, np.ones(len(g_raw), bool), cart=CART, plan=plan)
    waves = jax.tree.map(
        lambda a: None if a is None else jax.ShapeDtypeStruct(a.shape, a.dtype), waves_np)
    n_at, n_s, rank, m_cov = 32, 64, 8, 2
    atoms = (btf.Atoms(
        jax.ShapeDtypeStruct((n_at, n_s), jnp.int32),
        jax.ShapeDtypeStruct((n_at, n_s, 3), jnp.float64),
        jax.ShapeDtypeStruct((n_at, n_s, rank), jnp.float64),
        jax.ShapeDtypeStruct((n_r, m_cov), jnp.int32),
    ) if with_atoms else None)
    sets = tuple(btf.OrbitalSet(
        jax.ShapeDtypeStruct((btm.N_LEFT, btm.N_ORB, n_r), jnp.float64),
        jax.ShapeDtypeStruct((3, n_r), jnp.float64),
        jax.ShapeDtypeStruct((3, n_at, rank, rank), jnp.float64) if with_atoms else None,
    ) for _ in range(2))
    x_c = jax.ShapeDtypeStruct((17, len(g_raw)), jnp.complex128)

    # Zero-copy per-set right_factors: zero stacked theta copy, zero y3 concat, only y012 concats.
    hlo_rf = jax.jit(lambda x, w, s, a: btf.right_factors(x, w, s, a, plan)).trace(
        x_c, waves, sets, atoms).lower(lowering_platforms=("cuda",)).as_text("hlo")
    _assert_zero_nr_transposes_and_barriers(hlo_rf, n_r, grid)
    if not with_atoms:
        assert "dot(" not in hlo_rf
    nr_concats_rf = [
        ln for ln in hlo_rf.splitlines()
        if "concatenate(" in ln and str(n_r) in ln
    ]
    assert len(nr_concats_rf) == 2 and all(
        f"c128[17,7,{n_r}]" in ln for ln in nr_concats_rf
    ), nr_concats_rf

    x_p = jax.ShapeDtypeStruct((26, len(g_raw)), jnp.complex128)
    y_p = jax.ShapeDtypeStruct((4, 26, len(g_raw)), jnp.complex128)
    acc_p = btf.Pulled(
        jax.ShapeDtypeStruct((btf._PULLED_ROWS, n_r), jnp.float64),
        jax.ShapeDtypeStruct((3, n_at, rank, rank), jnp.float64) if with_atoms else None,
    )
    hlo_pb = jax.jit(lambda a, y, x, w, at: btf.pull_block(a, y, x, w, at, plan)).trace(
        acc_p, y_p, x_p, waves, atoms).lower(lowering_platforms=("cuda",)).as_text("hlo")
    _assert_zero_nr_transposes_and_barriers(hlo_pb, n_r, grid)
    if not with_atoms:
        assert "dot(" not in hlo_pb
    # Zero complex128 e1 concatenation on n_r and zero (4, b, n_r) full-grid atom gather.
    for ln in hlo_pb.splitlines():
        if "concatenate(" in ln and str(n_r) in ln:
            assert "c128[" not in ln, f"complex n_r concat in pull_block: {ln.strip()}"
        if "gather(" in ln:
            assert str(n_r) not in ln, f"n_r-sized gather in pull_block: {ln.strip()}"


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
        np.asarray(btf.constant_field_rows(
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
            at_idx, basis_np, np.full(n_at, n_s, dtype=np.int32), mesh, grid=grid, n_atoms=n_at,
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


@pytest.mark.parametrize("mesh_name,q_crys,cases", [
    ("cpu_mesh_2x2", (0.0, 0.0, 0.0), [2]), ("cpu_mesh_2x2", (0.5, 0.0, 0.0), [0, 2]),
    ("cpu_mesh_2x2", (0.25, -0.15, 0.3), [0, 1, 2]), ("cpu_mesh_1x1", (0.5, 0.0, 0.0), [2])])
def test_tables_with_the_planes_of_the_grid_in_blocks(request, monkeypatch, mesh_name, q_crys, cases):
    """``moment_program`` and ``pull_program`` with the whole grid at once and with a few planes at a time equal the
    single-device references (<1e-12), for tables of 42 and of 65 channels, for the boxes of all fields at once and one
    after the other, and for the fields in one part and in parts that do not divide them."""
    mesh = request.getfixturevalue(mesh_name)
    p_sz = int(mesh.size)
    grid = (10, 8, 9)
    n_r = int(np.prod(grid))
    rng = np.random.default_rng(4200 + (0 if q_crys[0] == 0 else 1))
    g_raw, g_wfn = _waves_around(q_crys), _waves_around(np.zeros(3))
    g = np.concatenate([g_raw, np.zeros((2, 3), dtype=np.int32)], axis=0)
    live = np.concatenate([np.ones(len(g_raw), dtype=bool), np.zeros(2, dtype=bool)])
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)

    # Tables of orbitals, so that 42 channels hold everything.
    box_wfn = np.ravel_multi_index(tuple((g_wfn % np.asarray(grid)).T), grid).astype(np.int32)
    assert btf.is_alias_free_wfn_grid(box_wfn[None], grid) is True
    g_cart = btm.box_momenta_device(grid, CART)
    ham_loc = btm.Hamiltonian(g_cart, jnp.asarray(CART), jnp.asarray(rng.standard_normal(grid)), None)
    coeff = rng.standard_normal((3, 1, len(g_wfn))) + 1j * rng.standard_normal((3, 1, len(g_wfn)))
    gf = btm.orbital_functions(
        jnp.asarray(coeff), jnp.asarray(box_wfn), jnp.asarray([0.1, -0.2, 0.15]), jnp.asarray([0.1, 0.3, 0.6]), ham_loc)
    theta_r, _ = btm.add_tables(
        jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r)), jnp.zeros(2), gf, jnp.asarray(rng.uniform(0.2, 1.0, size=(2, 3))))
    long_waves = 1.5
    sets_ref = tuple(btf.OrbitalSet(theta_r[i], btf.constant_field_rows(
        theta_r[i], None, None, g_cart, grid=grid, long_waves=long_waves), None) for i in range(2))

    waves_np, paired = btf.make_waves(np.asarray(q_crys), g, live, cart=CART, plan=plan)
    assert paired == (q_crys[0] != 0.25)
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    n_mu, block = 12, 2
    f = _fields(rng, n_mu, live, waves_np, paired)
    s_mat = hermitian(rng, (4, n_mu, n_mu), paired)
    w_on = put(mesh, waves_np)
    f_dev = put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    s_dev = put(mesh, s_mat, P(None, "x", "y"))

    rf_ref = np.asarray(_reference_right_factors(jnp.asarray(f), waves_j, sets_ref, None, plan))
    want_m = np.conj(np.swapaxes(np.einsum("mx,sknx->skmn", np.conj(f), rf_ref), 2, 3)).reshape(-1, n_mu, n_mu)
    want_m = want_m.real if paired else want_m
    pb_ref = _reference_pull_block(
        jnp.asarray(np.einsum("kmn,ng->kmg", np.conj(s_mat), f)), jnp.asarray(f), waves_j, None, plan)
    table, _ = _reference_fold_constant(*btf.pulled_tables(pb_ref), None, g_cart, grid=grid, long_waves=long_waves)

    # The accumulated table holds the plane waves of a product of two fields only.
    e_zeta_max = float(np.max(np.sum((g_raw.astype(np.float64) @ CART) ** 2, axis=1))) + 1.0e-6
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, e_zeta_max, p_sz, long_waves=long_waves)
    g_tables = g_grid.device_tables(mesh)
    held = np.zeros(grid, dtype=bool)
    gi = g_grid.g_int_all[:g_grid.n_2z]
    held[gi[:, 0] % grid[0], gi[:, 1] % grid[1], gi[:, 2] % grid[2]] = True
    want_t = np.fft.ifftn(held * np.fft.fftn(
        table.reshape(2, btm.N_LEFT, btm.N_ORB, *grid), axes=(-3, -2, -1)), axes=(-3, -2, -1)).real.reshape(
        2, btm.N_LEFT, btm.N_ORB, n_r)
    sets = {channels: tuple(btf.build_orbital_sets_g(
        np.asarray(theta_r), None, None, g_grid, g_tables, mesh=mesh, long_waves=long_waves,
        alias_free=(channels == 42))) for channels in (42, 65)}
    crystal, n_rank = _crystal(g_grid, g_tables, None, grid), n_mu // p_sz

    # Memory for the planes, more than one block of them, for the boxes of the fields, fields at a time.
    every = ((256 << 20, False, 1 << 30, n_rank), (200_000, True, 1 << 30, n_rank), (200_000, True, 1, n_rank - 1))
    for slab_cap, blocks, boxes, n_rows in (every[i] for i in cases):
        _, _, n_blk = btf.choose_plane_blocks(grid, 2, axis=g_grid.axis, cap_bytes=slab_cap)
        assert n_blk >= 3 if blocks else n_blk == 1
        with monkeypatch.context() as mp:
            mp.setattr(btf, "_PLANE_SLAB_BYTES", slab_cap)
            mp.setattr(btf, "_FIELD_BOXES_MIN_BYTES", boxes)
            for program in (btf.moment_program, btf.pull_program, btf._pull_program_pg_jit):
                program.cache_clear()
            for channels in (42, 65) if len(cases) == 3 and n_rows == n_rank else (42,):
                got_m = np.asarray(moments(mesh, plan, block, paired, f_dev, w_on, sets[channels], None))
                np.testing.assert_allclose(
                    got_m, want_m, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(want_m).max())),
                    err_msg=f"moments, {n_blk} blocks of planes, {channels} channels")
            acc = pulls(mesh, plan, block, paired, f_dev, s_dev, w_on, crystal, n_rows)
            assert acc.kernel is None and not g_tables.g_int.is_deleted()
            got_t, no_kernel = btf.finish_and_fold_pull_g_program(mesh, g_grid, False)(acc, None, long_waves)
            assert no_kernel is None and acc.table.is_deleted()
            np.testing.assert_allclose(
                np.asarray(btf.expand_table_g_to_rbox_program(mesh, g_grid)(got_t, g_tables)), want_t,
                rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(want_t).max())),
                err_msg=f"pull, {n_blk} blocks of planes, {n_rows} fields at a time")
    for program in (btf.moment_program, btf.pull_program, btf._pull_program_pg_jit):
        program.cache_clear()


# ---------------------------------------------------------------------------
# The atoms, from the definition
# ---------------------------------------------------------------------------

def _waves_around(q_crys) -> np.ndarray:
    """``G`` with ``G -> -G - 2q`` inside the set, so that fields of ``q = -q`` are real functions (times a phase)."""
    first = [-1 - int(round(2 * x)) if abs(2 * x - round(2 * x)) < 1e-9 else -1 for x in q_crys]
    return np.array([(i, j, k) for i in range(first[0], 2) for j in range(first[1], 2) for k in range(first[2], 2)],
                    dtype=np.int32)


def _spheres(rng, grid, n_at: int = 5, n_s: int = 9, rank: int = 3):
    """Grid points, their positions (in any cell) and random bases of ``n_at`` spheres; the second has two points less."""
    index = np.stack([rng.choice(int(np.prod(grid)), size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    position = np.stack(np.unravel_index(index, grid), axis=-1) / np.asarray(grid) + rng.integers(-1, 2, (n_at, n_s, 3))
    basis = rng.standard_normal((n_at, n_s, rank))
    basis[1, -2:] = 0.0
    return index, position, basis


def _on_spheres(f, g, waves_np, index, grid):
    """``F_nu`` at the points of every sphere, ``(nu, atom, s)``, plane wave by plane wave, times the phase of q."""
    points = np.stack(np.unravel_index(index, grid), axis=-1) / np.asarray(grid)
    values = np.einsum("ng,asg->nas", f, np.exp(2j * np.pi * np.einsum("gd,asd->asg", g, points)))
    return values if waves_np.phase is None else values * waves_np.phase[None]


def _three_rows_at_a_time(monkeypatch) -> list:
    """The products with a face take three of its rows at a time; returns the ``(rows, width)`` they were made for."""
    from runtime.tiles import static_cap_bytes
    whole, seen = btf._row_tiles, []

    def cut(n_face, p, _):
        width, tiles = whole(n_face, p, static_cap_bytes(0.03) / (3.5 * p))
        seen.append((n_face, width))
        return width, tiles
    monkeypatch.setattr(btf, "_row_tiles", cut)
    return seen


@pytest.mark.parametrize("mesh_name,tiled", [("cpu_mesh_1x1", False), ("cpu_mesh_2x2", False), ("cpu_mesh_2x2", True)])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.25, -0.1, 0.3)])
def test_atoms_in_moments_and_pulls_from_the_definition(request, monkeypatch, mesh_name, tiled, q_crys):
    """``c = sum_s F(s) basis(s)``, ``M_kappa += conj(c) k_kappa c^T`` and ``P_kappa += Re sum s_kappa conj(c) c``.

    Real fields that share a transform and complex ones with a phase; five atoms on one and on four ranks; faces at once
    and three rows at a time, the last three partly done before.  What is there already stays, and the pull is the
    transpose of the moments: ``Re Tr[s M(k)] = sum k P(s)``."""
    mesh = request.getfixturevalue(mesh_name)
    grid, n_mu, block, p_sz = (6, 7, 8), 20, 3, int(mesh.size)
    rng = np.random.default_rng(515)
    g_raw = _waves_around(q_crys)
    g, live = np.concatenate([g_raw, np.zeros((2, 3), np.int32)]), np.arange(len(g_raw) + 2) < len(g_raw)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    index, position, basis = _spheres(rng, grid)
    n_at, rank = len(index), basis.shape[2]
    waves_np, paired = btf.make_waves(np.asarray(q_crys), g, live, cart=CART, plan=plan, position=position)
    assert paired == (q_crys[0] != 0.25) and (waves_np.phase is None) == (q_crys[0] == 0.0)
    f = _fields(rng, n_mu, live, waves_np, paired)
    c = np.einsum("nas,asr->nar", _on_spheres(f, g, waves_np, index, grid), basis)
    f_dev = put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    on_atoms = btf.atom_projection_program(mesh, plan, block, paired)(
        f_dev, put(mesh, waves_np), by_atom(mesh, index), by_atom(mesh, basis))
    assert jnp.iscomplexobj(on_atoms) != paired
    assert on_atoms.sharding.shard_shape(on_atoms.shape) == (n_mu, -(-n_at // p_sz), rank)      # own atoms, all fields
    got = np.asarray(on_atoms)
    np.testing.assert_allclose(got[:, :n_at], c, rtol=0.0, atol=1e-12 * np.abs(c).max())
    assert not got[:, n_at:].any()

    kernels = np.moveaxis(hermitian(rng, (2, 3, n_at, rank, rank), True), 1, 2)                # (set, atom, 3, r, r)
    s_mat, before = hermitian(rng, (3, n_mu, n_mu), paired), hermitian(rng, (8, n_mu, n_mu), paired)
    added = np.einsum("nar,takrq,maq->tknm", np.conj(c), kernels, c)
    pulled = np.einsum("knm,mar,naq->akrq", s_mat, np.conj(c), c).real
    held = rng.standard_normal((n_at, 3, rank, rank))
    seen = _three_rows_at_a_time(monkeypatch) if tiled else []
    try:
        for program in (btf.atom_moments_program, btf.atom_pulls_program):
            program.cache_clear()
        with_atoms = np.asarray(btf.atom_moments_program(mesh, 2)(
            put(mesh, before, P(None, "x", "y")), on_atoms, tuple(by_atom(mesh, k) for k in kernels))).reshape(
            2, 4, n_mu, n_mu)
        kernel = np.asarray(btf.atom_pulls_program(mesh)(
            by_atom(mesh, held), on_atoms, put(mesh, s_mat, P(None, "x", "y"))))
    finally:
        for program in (btf.atom_moments_program, btf.atom_pulls_program):
            program.cache_clear()
    if tiled:
        assert seen and all(width == 3 and n_face % 3 for n_face, width in seen)               # the last tile overlaps
    before = before.reshape(2, 4, n_mu, n_mu)
    np.testing.assert_array_equal(with_atoms[:, 0], before[:, 0])                                  # no atoms in M_0
    np.testing.assert_allclose(with_atoms[:, 1:] - before[:, 1:], added, rtol=0.0, atol=1e-12 * np.abs(added).max())
    np.testing.assert_allclose(kernel[:n_at] - held, pulled, rtol=0.0, atol=1e-12 * np.abs(pulled).max())
    assert not kernel[n_at:].any()
    made = with_atoms[0, 1:] - before[0, 1:]
    np.testing.assert_allclose(
        np.einsum("knm,kmn->", s_mat, made).real, np.sum(kernels[0] * (kernel[:n_at] - held)), rtol=1e-11)


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.25, -0.1, 0.3)])
def test_half_pull_from_the_definition(request, mesh_name, q_crys):
    """``half_kappa(s, r) = Re sum_nu conj(y_kappa nu(s)) c_nu r`` with ``y_kappa = conj(s_kappa) F`` on every live point.

    For the fields at once and in parts, one or two blocks per product, and for all own atoms and a few of them at a time;
    with the products ``y_1 .. y_3`` alone and behind the ``y_0`` that the grid needs.  Projected on the basis its open leg
    gives :func:`atom_pulls_program`'s kernel."""
    mesh = request.getfixturevalue(mesh_name)
    grid, n_mu, block, p_sz = (6, 7, 8), 12, 2, int(mesh.size)
    rng = np.random.default_rng(616)
    g = _waves_around(q_crys)
    live = np.ones(len(g), dtype=bool)
    plan = SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], grid)
    index, position, basis = _spheres(rng, grid)
    n_at, n_s, rank = basis.shape
    waves_np, paired = btf.make_waves(np.asarray(q_crys), g, live, cart=CART, plan=plan, position=position)
    assert paired == (q_crys[0] != 0.25) and (waves_np.phase is None) == (q_crys[0] == 0.0)
    f = _fields(rng, n_mu, live, waves_np, paired)
    s_all = hermitian(rng, (4, n_mu, n_mu), paired)
    s_mat = s_all[1:]
    values = _on_spheres(f, g, waves_np, index, grid) * np.any(basis != 0.0, axis=2)
    c = np.einsum("nas,asr->nar", values, basis)
    want = np.einsum("knm,mas,nar->askr", s_mat, np.conj(values), c).real
    f_dev = put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
    s_dev, waves = put(mesh, s_all, P(None, "x", "y")), put(mesh, waves_np)
    index_dev, basis_dev = by_atom(mesh, index), by_atom(mesh, basis)
    n_own, n_rank = -(-n_at // p_sz), n_mu // p_sz

    for count, n_rows, many, lowest in ((n_own, n_rank, 1, 1), (max(1, n_own - 1), n_rank - 1, 2, 0)):
        got = np.zeros((p_sz, n_own, n_s, 3, rank))
        for start_atom in range(0, n_own, count):
            first = min(start_atom, n_own - count)
            half = put(mesh, np.zeros((p_sz * count, n_s, 3, rank)), P(("x", "y"), None, None, None))
            for start in range(0, n_rank, n_rows):
                turned = btf.turned_rows_program(mesh, paired, n_rows)(f_dev, s_dev[lowest:], put(mesh, np.int32(start)))
                assert turned.shape[0] == 5 - lowest and jnp.iscomplexobj(turned) != paired
                half = btf.half_pull_program(mesh, plan, block, many, paired, count)(
                    half, turned, waves, index_dev, basis_dev, put(mesh, np.int32(first)))
            got[:, first:first + count] = np.asarray(half).reshape(p_sz, count, n_s, 3, rank)
        got = got.reshape(-1, n_s, 3, rank)
        np.testing.assert_allclose(got[:n_at], want, rtol=0.0, atol=1e-12 * np.abs(want).max(),
                                   err_msg=f"{count} atoms, {n_rows} fields, {many} blocks at a time")
        assert not got[n_at:].any()
    on_atoms = btf.atom_projection_program(mesh, plan, block, paired)(f_dev, waves, index_dev, basis_dev)
    kernel = btf.atom_pulls_program(mesh)(by_atom(mesh, np.zeros((n_at, 3, rank, rank))), on_atoms, s_dev[1:])
    np.testing.assert_allclose(
        np.einsum("asq,askr->akqr", basis, got[:n_at]), np.asarray(kernel)[:n_at], rtol=0.0, atol=1e-12 * np.abs(want).max())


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



