"""``band_tail_indicators.dat``: the file, and what the second stage of the band tail puts into it."""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

from common.units import RYD_TO_EV
from file_io.sigma_output import write_band_tail_indicators
from gw import band_tail


def _read(path):
    rows, k = {}, -1
    for line in open(path):
        if line.startswith("k-point"):
            k += 1
        if line.startswith("n="):
            f = dict(x.split("=") for x in re.sub(r"=\s+", "=", line).split())
            n = int(f.pop("n"))
            rows[k, n] = {a: float(c) for a, c in f.items()}
    return rows


def test_indicator_file_has_one_row_per_state_and_only_the_columns_given(tmp_path):
    rng = np.random.default_rng(5)
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    energy, closure, spread, outside = (rng.standard_normal((2, 3)) for _ in range(4))
    path = tmp_path / "band_tail_indicators.dat"
    write_band_tail_indicators(str(path), kpts, energy, closure, spread, outside)
    rows = _read(path)
    assert sorted(rows) == [(k, n) for k in range(2) for n in range(3)]
    for (k, n), row in rows.items():
        assert set(row) == {"Eo", "sigC_omitted", "half_distance", "outside"}
        np.testing.assert_allclose(
            [row["Eo"], row["sigC_omitted"], row["half_distance"], row["outside"]],
            [energy[k, n], closure[k, n], spread[k, n], outside[k, n]], atol=5.1e-8)
    assert sum(line.startswith("# kcrys") for line in open(path)) == 2
    write_band_tail_indicators(str(path), kpts, energy, closure, None, outside)     # four moments: no second estimate
    assert all(set(row) == {"Eo", "sigC_omitted", "outside"} for row in _read(path).values())
    write_band_tail_indicators(str(path), kpts, energy, closure, spread, None)      # no outside term
    assert all(set(row) == {"Eo", "sigC_omitted", "half_distance"} for row in _read(path).values())


def test_report_takes_the_outside_term_out_of_the_closure_and_names_the_band_edges(tmp_path):
    """The run's band-diagonal term is closure plus outside term; the file's ``sigC_omitted`` is the closure alone, the
    mean of its two estimates ``sigC_omitted -+ half_distance``.  Full zone of four k points, a wedge of two."""
    rng = np.random.default_rng(7)
    energy = np.array([[-0.5, 0.10, 0.45, 0.9], [-0.4, 0.20, 0.60, 1.0]])[[0, 1, 1, 0]]      # Ry; full zone
    occupation = (np.arange(4) < 2)[None] * np.ones((4, 1))
    lower, upper, outside = (rng.standard_normal((2, 4))[[0, 1, 1, 0]] * 1.0e-3 for _ in range(3))
    used = 0.5 * (lower + upper) + outside                           # what the run adds to Sigma_c
    sym = SimpleNamespace(kirr_fullids=np.array([0, 1]), unfolded_kpts=np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]]))
    tail = SimpleNamespace(
        crystal=SimpleNamespace(levels=SimpleNamespace(energy=energy, occupation=occupation),
                                blocks=SimpleNamespace(wfn=None)),
        n_external=4, receipt={})
    path = tmp_path / band_tail.INDICATOR_FILE
    out = band_tail._report_indicators(
        tail, dict(spread=0.5 * (upper - lower), outside=outside), used, sym, str(path))
    rows = _read(path)
    for k in range(2):
        for n in range(4):
            row = rows[k, n]
            np.testing.assert_allclose(row["sigC_omitted"] - row["half_distance"], RYD_TO_EV * lower[k, n], atol=1.1e-7)
            np.testing.assert_allclose(row["sigC_omitted"] + row["half_distance"], RYD_TO_EV * upper[k, n], atol=1.1e-7)
            np.testing.assert_allclose(row["sigC_omitted"] + row["outside"], RYD_TO_EV * used[k, n], atol=1.1e-7)
            np.testing.assert_allclose(row["Eo"], RYD_TO_EV * energy[k, n], atol=5.1e-8)
    edges = tail.receipt["indicators"]
    assert (edges["valence edge"]["k"], edges["valence edge"]["band"]) == (1, 2)        # 0.20 Ry, the highest filled
    assert (edges["conduction edge"]["k"], edges["conduction edge"]["band"]) == (0, 3)  # 0.45 Ry, the lowest empty
    np.testing.assert_allclose(edges["valence edge"]["spread_mev"],
                               1000.0 * RYD_TO_EV * 0.5 * (upper - lower)[1, 1], atol=1.0e-3)
    np.testing.assert_allclose(out["outside_ev"], RYD_TO_EV * outside[:2], atol=1.0e-15)
    # Without the outside term the closure is the run's term itself, and the column is left out.
    band_tail._report_indicators(tail, dict(spread=0.5 * (upper - lower)), 0.5 * (lower + upper), sym, str(path))
    assert all(set(row) == {"Eo", "sigC_omitted", "half_distance"} for row in _read(path).values())
    assert "outside_mev" not in tail.receipt["indicators"]["valence edge"]


def test_deck_key_switches_the_indicators_on_and_is_off_by_default(tmp_path):
    """``band_tail_indicators`` is read under ``[gw]``, is false unless the deck sets it, and takes no string."""
    import pytest
    from gw.gw_config import LorraxConfig, band_tail_identity, read_lorrax_input

    def deck(line: str):
        path = tmp_path / "tail.in"
        path.write_text(
            '[system]\ncoulomb_truncation = "none"\n[gw]\ncalculation = "g0w0"\nfrequency_dependence = "tangential"\n'
            'number_bands = 60\nnval = 4\nncond = 4\nw_band_tail = true\nsigma_band_tail = true\n'
            f'band_tail_outside = true\nband_tail_moments = 5\n{line}\n', encoding="utf-8")
        return str(path)

    off = LorraxConfig.from_input_file(deck(""), resolve_hardware=False, print_fn=lambda *a: None)
    on = LorraxConfig.from_input_file(deck("band_tail_indicators = true"), resolve_hardware=False, print_fn=lambda *a: None)
    assert on.sigma.band_tail_indicators is True and off.sigma.band_tail_indicators is False
    assert read_lorrax_input(deck("band_tail_indicators = true"))["band_tail_indicators"] is True
    assert band_tail_identity(on) == band_tail_identity(off)          # an output: no stored model depends on it
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        read_lorrax_input(deck('band_tail_indicators = "no"'))


def _herm(rng, n_mat: int, n_mu: int, real: bool):
    x = rng.standard_normal((n_mat, n_mu, n_mu)) + (0.0 if real else 1j * rng.standard_normal((n_mat, n_mu, n_mu)))
    return 0.5 * (x + np.conj(np.swapaxes(x, -1, -2)))


@pytest.mark.parametrize("mesh_name", ["1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("mode", ["five+outside", "five", "4mom+outside"])
@pytest.mark.parametrize("slab", [None, 40_000])
@pytest.mark.parametrize("paired", [False, True])
def test_fused_indicator_pull_matches_unfused_to_machine_precision(
    request, monkeypatch, mesh_name, mode, slab, paired,
):
    """Fused ``Potentials.pull_sets`` + 26-row outside pull + G-space merger matches separate pulls to < 1e-12."""
    import dataclasses
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.fft_helpers import SphereBoxPlan
    from gw import band_tail_fields as btf
    from gw import band_tail_outside as bto_out
    from tests._band_tail_tools import clear_programs

    jax.config.update("jax_enable_x64", True)
    mesh = (jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
            if mesh_name == "1x1" else request.getfixturevalue(mesh_name))
    five = mode in ("five+outside", "five")
    with_out = mode in ("five+outside", "4mom+outside")
    grid, n_mu = (6, 6, 6), 8
    cart = np.eye(3) + 0.1
    q = np.array([0.0, 0.0, 0.0] if paired else [0.25, -0.15, 0.30])
    freq = [np.arange(-2, 3) for _ in range(3)]
    g_all = np.stack(np.meshgrid(*freq, indexing="ij"), -1).reshape(-1, 3)
    g_all = g_all[(((g_all + q) @ cart) ** 2).sum(1) <= 3.0]
    n_g = len(g_all)
    live = np.ones(n_g, dtype=bool)
    plan = SphereBoxPlan.from_gvecs(g_all[:, 0], g_all[:, 1], g_all[:, 2], grid, mask=live)
    rng = np.random.default_rng(101 + hash((mesh_name, mode, slab, paired)) % 1000)

    n_r, n_at, n_s, rank = int(np.prod(grid)), 4, 9, 3
    idx_at = np.stack([rng.choice(n_r, n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
    pos_at = np.stack(np.unravel_index(idx_at, grid), -1) / np.asarray(grid)
    bas_at = rng.standard_normal((n_at, n_s, rank))
    atoms = btf.build_sharded_atoms(idx_at, bas_at, [n_s] * n_at, mesh, grid=grid, n_atoms=n_at)
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    crystal = SimpleNamespace(grid=grid, five=five, atoms=atoms, g_grid=g_grid, g_tables=g_tables, sets=[None, None])

    pot = object.__new__(band_tail.Potentials)
    pot.crystal, pot.mesh, pot.n_q, pot._n_sets = crystal, mesh, 1, 2
    pot.q, pot.g, pot.live, pot._cart = q[None], g_all.T[None], live[None], cart
    pot.plan, pot._position, pot._n_local, pot._skip_zero_phase = plan, pos_at, n_mu // int(mesh.size), False

    waves, is_paired = pot.waves(0)
    assert is_paired == paired
    f_raw = rng.standard_normal((n_mu, n_g)) + 1j * rng.standard_normal((n_mu, n_g))
    if paired:
        partner = np.asarray(waves.partner)
        f_raw = btf.real_rows(0.5 * (f_raw + np.conj(f_raw[:, partner])))
    f_dev = jax.device_put(jnp.asarray(f_raw[None]), NamedSharding(mesh, band_tail._BY_MU))

    n_m = 5 if five else 4
    face = NamedSharding(mesh, band_tail._FACE)
    s_cl = jax.device_put(jnp.asarray(_herm(rng, n_m, n_mu, paired)), face)
    s_sp = jax.device_put(jnp.asarray(_herm(rng, n_m, n_mu, paired)), face) if five else None
    c_out = jax.device_put(jnp.asarray(_herm(rng, 3, n_mu, paired)), face) if with_out else None
    coeff = np.array([0.7, -0.3, 0.12], dtype=np.float64)
    w_q = 1.5

    with monkeypatch.context() as mp:
        clear_programs()
        if slab is not None:
            mp.setattr(btf, "_PLANE_SLAB_BYTES", slab)
            mp.setattr(btf, "_PLANE_SLAB_MAX_BYTES", slab)
        _, _, n_blk_check = btf.choose_plane_blocks(grid, 2, axis=g_grid.axis, cap_bytes=slab,
                                                    n_channels=btf.pull_rows(five, with_out))
        assert (n_blk_check > 1) == (slab is not None)

        # ---- Reference unfused pulls (legacy separate Potentials.pull + OutsideTerm.join) ----
        outside_stub = SimpleNamespace(mesh=mesh, coefficients=coeff)
        s_cl_ref = bto_out.OutsideTerm.join(outside_stub, s_cl, c_out, w_q) if with_out else s_cl
        acc_ref = pot.pull(pot.empty_pull(with_local=with_out), 0, f_dev, s_cl_ref, paired, waves=waves)
        acc_sp_ref = None
        if five:
            s_sp_ref = bto_out.OutsideTerm.join(outside_stub, s_sp, c_out, 0.0) if with_out else s_sp
            acc_sp_ref = pot.pull(pot.empty_pull(with_local=with_out), 0, f_dev, s_sp_ref, paired, waves=waves)
        acc_out_ref = None
        if with_out:
            s_zero = jax.device_put(jnp.zeros_like(s_cl), face)
            s_out_ref = bto_out.OutsideTerm.join(outside_stub, s_zero, c_out, w_q)
            acc_out_ref = pot.pull(pot.empty_pull(with_local=True), 0, f_dev, s_out_ref, paired, waves=waves)

        # ---- Fused single-pass Potentials.pull_sets + 26-row outside + G-space merger ----
        acc_cl = pot.empty_pull(with_local=False)
        accs_in, s_in = [acc_cl], [s_cl]
        if five:
            accs_in.append(pot.empty_pull(with_local=False))
            s_in.append(s_sp)
        if with_out:
            k_dev = jax.device_put(jnp.asarray(-w_q * coeff), NamedSharding(mesh, P()))
            s_out3 = band_tail._outside_matrices_program(mesh, paired)(c_out, k_dev)
            accs_in.append(btf.empty_outside_pull_g(mesh, g_grid))
            s_in.append(s_out3)
        res = pot.pull_sets(tuple(accs_in), 0, f_dev, tuple(s_in), paired, waves=waves)
        acc_fused, k_i = res[0], 1
        acc_sp_fused = None
        if five:
            acc_sp_fused, k_i = res[k_i], k_i + 1
        acc_out_fused = None
        if with_out:
            tot_tab, out_tab = btf._merge_closure_and_outside_g_program(mesh, five)(acc_fused.table, res[k_i])
            acc_fused = dataclasses.replace(acc_fused, table=tot_tab, local=True)
            acc_out_fused = btf.wrap_outside_pull_g(mesh, crystal, out_tab)

        # 1. Exact table and kernel parity on acc_total (closure + outside).
        ref_t = np.asarray(acc_ref.table)
        sc = max(float(np.abs(ref_t).max()), 1.0)
        np.testing.assert_allclose(np.asarray(acc_fused.table), ref_t, atol=1e-12 * sc)
        np.testing.assert_allclose(np.asarray(acc_fused.kernel), np.asarray(acc_ref.kernel),
                                   atol=1e-12 * max(float(np.abs(np.asarray(acc_ref.kernel)).max()), 1.0))

        # 2. Exact final folded table/kernel/fourth parity on acc_spread (no join(..., 0.0)!).
        if five:
            fin_ref = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(acc_sp_ref, atoms, 1.5)
            fin_fus = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(acc_sp_fused, atoms, 1.5)
            for a_f, a_r in zip(fin_fus, fin_ref):
                np.testing.assert_allclose(np.asarray(a_f), np.asarray(a_r),
                                           atol=1e-12 * max(float(np.abs(np.asarray(a_r)).max()), 1.0))

        # 3. Exact final folded table/kernel parity on acc_outside (five=False, kernel=None skips M_4 & zero atoms!).
        if with_out:
            assert acc_out_fused.five is False and acc_out_fused.local is True and acc_out_fused.kernel is None
            fin_or = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(acc_out_ref, atoms, 1.5)
            fin_of = btf.finish_and_fold_pull_g_program(mesh, g_grid, True)(acc_out_fused, atoms, 1.5)
            assert len(fin_of) == 2 and fin_of[1] is None
            np.testing.assert_allclose(np.asarray(fin_of[0]), np.asarray(fin_or[0]),
                                       atol=1e-12 * max(float(np.abs(np.asarray(fin_or[0])).max()), 1.0))
            assert float(np.abs(np.asarray(fin_or[1])).max()) < 1e-12
            if five:
                assert float(np.abs(np.asarray(fin_or[2])).max()) < 1e-12
    clear_programs()
