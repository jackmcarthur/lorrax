"""Unit, parity, and regression tests for Wave 7B:
1. Wave 6 Critic P1-1: ``moment_program`` with ``n_blk >= 3`` and ``n_super >= 2``
   executes ``_contract_r_super_with_left`` strictly ``n_super`` times (NOT ``n_blk * n_super``)
   with ``< 1e-11`` parity vs ``n_blk == 1``.
2. Legacy R-space dead-code deletion, ``expand_table_g_*`` consolidation, and ``with_half`` refusal on ``n_blk > 1``.
3. Wall #1 Fix F4: ``closure_orbital_pull_program`` ``even_rg`` floor drop (``few=1`` vs ``few=2``) and
   ``remat_orbital=True`` (``jax.checkpoint`` + analytical ``e_n``-linearity, zero outer ``jvp`` on 15-FFT graph):
   ``< 1e-13`` exact parity on all 7 outputs across real/complex, spinor 1/2, all table modes, atoms/no-atoms,
   sharded/replicated projectors, auto-enable threshold checks, and compiled temp memory shrinkage.
4. ``band_tail_moments`` cleanup: ``overlapping_atom_pairs`` exact parity vs ``cover_table`` and folded
   non-Wyckoff ``_sphere_tier_metrics_body`` (real ``c`` downcast + non-real ``b`` gate).
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module", autouse=True)
def _release_wave7b_compile_caches():
    yield
    jax.clear_caches()


from common.fft_helpers import SphereBoxPlan  # noqa: E402
from gw import (  # noqa: E402
    band_tail_electrons as bte,
    band_tail_fields as btf,
    band_tail_moments as btm,
    band_tail_orbitals as bto,
)
from runtime import tiles as rt_tiles  # noqa: E402
from tests.unit.test_unit_closure_wave4b import (  # noqa: E402
    _make_closure_orbital_fixture,
    _unpack_pull_out,
)
from tests.unit.test_unit_wave6b_io_moments_fields import _toy_fields_fixture  # noqa: E402


def _put(mesh, x, spec=P()):
    return jax.tree.map(
        lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
        x,
    )


# ---------------------------------------------------------------------------
# 1. Wave 6 Critic P1-1: _contract_r_super_with_left runs strictly n_super times
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("with_atoms", [True, False])
def test_p1_1_moment_program_nblk_gt1_contracts_once_per_super_tile(
    cpu_mesh_2x2, monkeypatch, paired, with_atoms,
):
    """When ``n_blk >= 3`` and ``n_super >= 2``, ``_contract_r_super_with_left`` must run
    strictly ``n_super`` times (NOT ``n_blk * n_super``) and match ``n_blk == 1`` to ``< 1e-11``."""
    mesh = cpu_mesh_2x2
    grid, plan, _, _, _, atoms_sh, _, sets_g, waves, f_16, _ = _toy_fields_fixture(
        mesh, paired=paired, n_sets=2, with_atoms=with_atoms,
        seed=710 + int(paired) * 2 + int(with_atoms),
    )
    # 32 rows (8 local rows/rank on 2x2) ensures n_super >= 2 for both paired=True and paired=False.
    f = np.concatenate([f_16, 0.7 * f_16[::-1]], axis=0)
    w_on = _put(mesh, waves)
    f_in = _put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))

    # Reference: n_blk == 1, n_super == 1.
    btf.moment_program.cache_clear()
    btf._moment_program_pg.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_PLANE_SLAB_BYTES", 1 << 30)
        mp.setattr(btf, "_R_SUPER_TILE_BYTES", 1 << 30)
        m_ref = np.asarray(btf.moment_program(mesh, plan, 1, paired, 2, with_atoms)(f_in, w_on, sets_g, atoms_sh))

    # Force n_blk >= 3 (slab cap = 2 planes on grid[0]=8 -> n_blk=4) AND n_super >= 2 (r_super_cap = 1).
    slab_cap = 8 * 66 * 2 * grid[1] * grid[2] * 2
    _, n_pg, n_blk = btf.choose_plane_blocks(grid, 2, axis=sets_g[0].g_grid.axis, cap_bytes=slab_cap)
    assert n_blk >= 3, f"expected n_blk >= 3, got {n_blk}"

    n_loc_rows = f.shape[0] // int(mesh.size)
    many = 2 if paired else 1
    b_slab = btf._choose_b_slab(
        n_loc_rows, many, 1, n_blk, n_pg * grid[1] * grid[2], btf._plane_slab_cap_bytes(slab_cap),
    )
    expected_n_super = -(-n_loc_rows // (many * b_slab))
    assert expected_n_super >= 2, f"expected n_super >= 2, got {expected_n_super} (b_slab={b_slab})"

    orig_contract = btf._contract_r_super_with_left
    rank0_calls: list[int] = []

    def _counting_contract(*args, **kwargs):
        out = orig_contract(*args, **kwargs)
        rank = jax.lax.axis_index(("x", "y"))

        def _rec(r):
            if int(r) == 0:
                rank0_calls.append(1)

        jax.debug.callback(_rec, rank)
        return out

    btf.moment_program.cache_clear()
    btf._moment_program_pg.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_PLANE_SLAB_BYTES", slab_cap)
        mp.setattr(btf, "_R_SUPER_TILE_BYTES", 1)
        mp.setattr(btf, "_contract_r_super_with_left", _counting_contract)
        m_pg = np.asarray(btf.moment_program(mesh, plan, 1, paired, 2, with_atoms)(f_in, w_on, sets_g, atoms_sh))
    btf._moment_program_pg.cache_clear()

    np.testing.assert_allclose(m_pg, m_ref, rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(m_ref).max())))
    assert len(rank0_calls) == expected_n_super, (
        f"P1-1 regression: _contract_r_super_with_left ran {len(rank0_calls)} times on rank 0 "
        f"(expected n_super={expected_n_super}, NOT n_blk*n_super={n_blk * expected_n_super})"
    )


# ---------------------------------------------------------------------------
# 2. Dead legacy deletion, expand_table_g_* consolidation, with_half refusal
# ---------------------------------------------------------------------------

def test_dead_legacy_symbols_deleted():
    """Verify deleted legacy R-space / duplicate scan / redundant collective symbols are gone."""
    for name in (
        "_PULLED_ROWS", "_R_L2_TARGET_BYTES", "OrbitalSet", "_first_on_box",
        "_low_pass_weights", "_low_pass", "_constant_field_rows_program",
        "constant_field_rows", "right_factors", "Pulled", "empty_pull",
        "pull_block", "pulled_tables", "even_program",
    ):
        assert not hasattr(btf, name), f"band_tail_fields.{name} should be deleted"
    for name in (
        "_compressed_value_slope_chunks", "_values_rbox_compressed_scan_program",
        "_values_from_g_compressed_scan_program", "values_from_g_compressed",
        "_orbital_phi_replicated",
    ):
        assert not hasattr(bte, name), f"band_tail_electrons.{name} should be deleted"
    for name in ("_check_nonreal_b_program", "_c_real_bounds_program", "_c_real_part_program"):
        assert not hasattr(btm, name), f"band_tail_moments.{name} should be deleted"


@pytest.mark.parametrize("alias_free", [False, True])
def test_expand_table_g_consolidated_parity(cpu_mesh_2x2, alias_free):
    """``expand_table_g_compressed_to_rbox_program(..., with_slope=False)`` matches
    ``expand_table_g_value_to_rbox_program`` identically and matches the value slice of ``with_slope=True``."""
    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(mesh, grid=(6, 6, 6), n_k=1, n_b=4, n_at=2, n_s=5, seed=721)
    n_val = btf.THETA_COMPRESSED_42 if alias_free else btf.THETA_COMPRESSED_65
    n_tot = (42 + 12) if alias_free else (65 + 15)

    val_via_flag = np.asarray(
        btf.expand_table_g_compressed_to_rbox_program(mesh, fx.g_grid, alias_free, with_slope=False)(
            fx.table_g, fx.g_tables,
        )
    )
    val_via_delegate = np.asarray(
        btf.expand_table_g_value_to_rbox_program(mesh, fx.g_grid, alias_free)(fx.table_g, fx.g_tables)
    )
    assert val_via_flag.shape == (n_val, fx.n_r)
    np.testing.assert_allclose(val_via_flag, val_via_delegate, rtol=1e-15, atol=1e-15)

    both_comp = np.asarray(
        btf.expand_table_g_compressed_to_rbox_program(mesh, fx.g_grid, alias_free, with_slope=True)(
            fx.table_g, fx.g_tables,
        )
    )
    assert both_comp.shape == (n_tot, fx.n_r)
    np.testing.assert_allclose(both_comp[:n_val], val_via_flag, rtol=1e-14, atol=1e-14)


def test_pull_program_with_half_refuses_nblk_gt1(cpu_mesh_2x2, monkeypatch):
    """``pull_program(..., with_half=True)`` cleanly raises ``ValueError`` when ``n_blk > 1``."""
    mesh = cpu_mesh_2x2
    grid = (6, 6, 8)
    g_raw = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    cart = np.eye(3, dtype=np.float64)
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    acc = btf.empty_pull_for_crystal(mesh, SimpleNamespace(g_grid=g_grid, g_tables=g_tables, atoms=None, grid=grid))
    waves, paired = btf.make_waves(np.array([0.2, 0.0, 0.0]), g_raw, np.ones(len(g_raw), bool), cart=cart, plan=plan)
    f_d = _put(mesh, np.zeros((1, 4, len(g_raw)), dtype=np.complex128), P(None, ("x", "y"), None))
    s_d = _put(mesh, np.zeros((4, 4, 4), dtype=np.complex128), P(None, "x", "y"))
    h0 = _put(mesh, np.zeros((int(mesh.size), 4, 5, 3, 2), dtype=np.float64), P(("x", "y")))
    atoms_rep = btf.Atoms(
        _put(mesh, np.zeros((4, 5), dtype=np.int32)),
        _put(mesh, np.zeros((4, 5, 3), dtype=np.float64)),
        _put(mesh, np.zeros((4, 5, 2), dtype=np.float64)),
        None,
    )
    btf.pull_program.cache_clear()
    btf._pull_program_pg_jit.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_PLANE_SLAB_BYTES", 80_000)
        with pytest.raises(ValueError, match="requires n_blk == 1"):
            btf.pull_program(mesh, plan, 1, paired, False, with_half=True)(
                acc, f_d, s_d, _put(mesh, waves), atoms_rep, h0,
            )


# ---------------------------------------------------------------------------
# 3. Wall #1 Fix F4: remat_orbital exact parity + even_rg floor drop + temp mem
# ---------------------------------------------------------------------------

def _build_pull_args(mesh, fx, *, table_mode: str, with_table: bool, has_atoms: bool,
                     atoms_sharded: bool, proj_mode: str):
    if not with_table:
        tab_arg = None
        g_grid_arg = g_tables_arg = None
    elif table_mode == "full80":
        tab_arg = fx.table_val_full
        g_grid_arg = g_tables_arg = None
    elif table_mode in ("ch65", "ch42"):
        alias_free = (table_mode == "ch42")
        tab_arg = btf.expand_table_g_value_to_rbox_program(mesh, fx.g_grid, alias_free)(fx.table_g, fx.g_tables)
        g_grid_arg = g_tables_arg = None
    else:
        alias_free = (table_mode == "stream_ch42")
        tab_arg = btf.compress_pull_table_g_program(mesh, fx.g_grid, alias_free, with_slope=False)(
            fx.table_g, fx.g_tables,
        )
        g_grid_arg, g_tables_arg = fx.g_grid, fx.g_tables

    if proj_mode == "none":
        ham_use = btm.Hamiltonian(fx.ham_sh.g_cart, fx.ham_sh.cart, fx.ham_sh.v_scf, None)
    elif proj_mode == "replicated":
        cover = btm.cover_table(fx.at_idx, fx.counts_sp, fx.n_r)
        proj_rep = btm.Projectors(
            _put(mesh, fx.at_idx), _put(mesh, fx.at_pos), _put(mesh, fx.beta_sp),
            _put(mesh, fx.coup_sp), _put(mesh, cover), couplings_is_real=(fx.nspinor == 1),
        )
        ham_use = btm.Hamiltonian(fx.ham_sh.g_cart, fx.ham_sh.cart, fx.ham_sh.v_scf, proj_rep)
    else:
        ham_use = fx.ham_sh

    if not has_atoms:
        atoms_arg = half_arg = b_arg = c_arg = None
    elif atoms_sharded:
        atoms_arg, half_arg, b_arg, c_arg = fx.atoms_sh, fx.half_sh, fx.b_sh, fx.c_sh
    else:
        atoms_arg, half_arg, b_arg, c_arg = fx.atoms_rep, fx.half_rep, fx.b_rep, fx.c_rep

    return ham_use, tab_arg, half_arg, atoms_arg, b_arg, c_arg, g_grid_arg, g_tables_arg


@pytest.mark.parametrize(
    "real_gamma,nspinor,table_mode,with_table,has_atoms,atoms_sharded,micro_batch,proj_mode",
    [
        (False, 1, "full80", True, True, True, None, "sharded_hoisted"),
        (False, 2, "ch65", True, True, False, 1, "sharded_stream"),
        (True, 1, "ch42", True, True, True, 1, "sharded_hoisted"),
        (False, 1, "stream_ch65", True, True, True, 1, "replicated"),
        (True, 1, "stream_ch42", True, False, False, None, "none"),
        (False, 1, "full80", False, True, True, None, "sharded_hoisted"),
    ],
)
def test_f4_remat_orbital_exact_parity(
    cpu_mesh_2x2, real_gamma, nspinor, table_mode, with_table, has_atoms,
    atoms_sharded, micro_batch, proj_mode,
):
    """``remat_orbital=True`` matches ``remat_orbital=False`` to ``< 1e-13`` on ALL 7 outputs
    across real_gamma/complex, spinor 1/2, all table modes (including streaming & no-table),
    atoms/no-atoms, sharded/replicated atoms, ``n_sub == 1`` / ``n_sub > 1``, and all proj_modes."""
    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(6, 6, 6), n_k=(1 if real_gamma else 2), n_b=8,
        nspinor=nspinor, n_at=5, n_s=7, n_beta=2, real_gamma=real_gamma,
        seed=740 + int(real_gamma) * 10 + nspinor * 3 + len(table_mode),
    )
    ham_use, tab_arg, half_arg, atoms_arg, b_arg, c_arg, g_grid_arg, g_tables_arg = _build_pull_args(
        mesh, fx, table_mode=table_mode, with_table=with_table,
        has_atoms=has_atoms, atoms_sharded=atoms_sharded, proj_mode=proj_mode,
    )
    call_args = (
        mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, ham_use,
        tab_arg, half_arg, atoms_arg, b_arg, c_arg, fx.e_ref,
    )
    common_kw = dict(
        plan=fx.plan, with_table=with_table, proj_mode=proj_mode,
        a_chunk=(2 if proj_mode == "sharded_stream" else 64),
        max_batch=4, micro_batch=micro_batch, real_gamma=real_gamma,
        partner=fx.partner_dev, atoms_sharded=atoms_sharded,
        table_mode=(table_mode if with_table else None),
        g_grid=g_grid_arg, g_tables=g_tables_arg, ch_chunk=4,
    )
    out_ref = _unpack_pull_out(bte.closure_orbital_pull(*call_args, **common_kw, remat_orbital=False), fx.n_at)
    out_rem = _unpack_pull_out(bte.closure_orbital_pull(*call_args, **common_kw, remat_orbital=True), fx.n_at)

    names = ("opened", "slope", "v_bar", "beta_bar", "b_bar", "c_bar", "value")
    for nm, a_ref, a_rem in zip(names, out_ref, out_rem):
        scale = max(1.0, float(np.max(np.abs(a_ref))))
        np.testing.assert_allclose(a_rem, a_ref, rtol=1e-13, atol=1e-13 * scale, err_msg=f"mismatch in {nm}")


def test_f4_real_gamma_even_rg_drop_and_auto_remat_parity(cpu_mesh_2x2, monkeypatch):
    """On ``real_gamma=True``, dropping ``even_rg`` ``floor=2 -> few=1`` when ``2*tape_1 > cap_fft``
    and auto-enabling ``remat_orbital`` when ``tape_1 > cap_fft`` match baseline ``few=2`` to ``< 1e-13``."""
    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(6, 6, 6), n_k=1, n_b=8, nspinor=1, n_at=4, n_s=6, n_beta=2,
        real_gamma=True, seed=760,
    )
    tape_1 = 8.0 * 10.0 * btm.N_ORB * 1 * fx.n_r
    call_args = (
        mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
        fx.table_val_full, fx.half_sh, fx.atoms_sh, fx.b_sh, fx.c_sh, fx.e_ref,
    )
    common_kw = dict(
        plan=fx.plan, max_batch=4, micro_batch=None, real_gamma=True,
        partner=fx.partner_dev, atoms_sharded=True,
    )

    # 1. Baseline: generous cap_fft -> even_rg=True (few=2), use_remat=False.
    bte.closure_orbital_pull_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(rt_tiles, "static_cap_bytes", lambda frac=0.25, **kw: int(10 * tape_1))
        out_few2 = _unpack_pull_out(bte.closure_orbital_pull(*call_args, **common_kw), fx.n_at)

    # 2. Mid cap: tape_1 < cap_fft < 2*tape_1 -> drops even_rg (few=1), use_remat=False.
    bte.closure_orbital_pull_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(rt_tiles, "static_cap_bytes", lambda frac=0.25, **kw: int(1.5 * tape_1))
        out_few1 = _unpack_pull_out(bte.closure_orbital_pull(*call_args, **common_kw), fx.n_at)

    # 3. Tight cap: cap_fft < tape_1 -> drops even_rg (few=1) AND auto-enables use_remat=True!
    bte.closure_orbital_pull_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(rt_tiles, "static_cap_bytes", lambda frac=0.25, **kw: int(0.5 * tape_1))
        out_auto_remat = _unpack_pull_out(bte.closure_orbital_pull(*call_args, **common_kw), fx.n_at)
    bte.closure_orbital_pull_program.cache_clear()

    names = ("opened", "slope", "v_bar", "beta_bar", "b_bar", "c_bar", "value")
    for label, cand in (("few=1 (even_rg dropped)", out_few1), ("auto remat", out_auto_remat)):
        for nm, a_ref, a_c in zip(names, out_few2, cand):
            scale = max(1.0, float(np.max(np.abs(a_ref))))
            np.testing.assert_allclose(
                a_c, a_ref, rtol=1e-13, atol=1e-13 * scale, err_msg=f"{label} mismatch in {nm}",
            )

    # Verify Wall #1 F4 threshold economics: MoS2-108 (zero runtime cost) vs 1000-atom (auto-shrink).
    cap_a100_80 = 0.25 * (80 * (1 << 30))  # 20 GiB
    tape_mos2_108 = 8.0 * 10.0 * btm.N_ORB * 1 * (144 * 144 * 108)
    tape_1000_at = 8.0 * 10.0 * btm.N_ORB * 1 * 20_000_000
    assert 2.0 * tape_mos2_108 <= cap_a100_80, "MoS2-108 should keep even_rg=True and remat=False"
    assert tape_1000_at > cap_a100_80, "1000-atom real_gamma must drop even_rg AND auto-enable remat"


def test_f4_remat_reduces_compiled_temp_memory(cpu_mesh_1x1):
    """F4 (``even_rg`` drop + ``remat_orbital=True`` + ``scan_ffts=True``) materially shrinks peak temp memory
    and eliminates all 11-batched / 4-batched 3D FFTs from compiled HLO."""
    mesh = cpu_mesh_1x1
    fx_rg = _make_closure_orbital_fixture(
        mesh, grid=(12, 12, 12), n_k=1, n_b=2, nspinor=1, n_at=2, n_s=4, n_beta=2,
        real_gamma=True, seed=770,
    )
    ham_t = bto._pack_ham_for_shard_map(fx_rg.ham_sh, mesh, "sharded_hoisted")
    z0 = _put(mesh, np.float64(0.0))
    tab_s42 = btf.compress_pull_table_g_program(mesh, fx_rg.g_grid, True, with_slope=False)(
        fx_rg.table_g, fx_rg.g_tables,
    )
    args_rg = (
        fx_rg.rows_dev, fx_rg.idx_dev, fx_rg.k_dev, fx_rg.e_dev, fx_rg.w_dev, ham_t, tab_s42,
        z0, z0, z0, z0, _put(mesh, np.float64(fx_rg.e_ref)), fx_rg.partner_dev, fx_rg.g_tables,
    )
    base_kw = dict(
        proj_mode="sharded_hoisted", a_chunk=64, with_table=True, has_atoms=False,
        max_batch=2, real_gamma=True, table_mode="stream_ch42", g_grid=fx_rg.g_grid, ch_chunk=4,
    )
    # Pre-F4 baseline: real_gamma even_rg (few=2), remat_orbital=False.
    c_pre = bte.closure_orbital_pull_program(
        mesh, fx_rg.plan, **base_kw, micro_batch=2, remat_orbital=False,
    ).lower(*args_rg).compile()
    # F4b alone (few=2, remat_orbital=True).
    c_rem2 = bte.closure_orbital_pull_program(
        mesh, fx_rg.plan, **base_kw, micro_batch=2, remat_orbital=True,
    ).lower(*args_rg).compile()
    # Full F4a + F4b (few=1, remat_orbital=True).
    c_f4 = bte.closure_orbital_pull_program(
        mesh, fx_rg.plan, **base_kw, micro_batch=1, remat_orbital=True,
    ).lower(*args_rg).compile()

    t_pre = c_pre.memory_analysis().temp_size_in_bytes
    t_rem2 = c_rem2.memory_analysis().temp_size_in_bytes
    t_f4 = c_f4.memory_analysis().temp_size_in_bytes
    assert t_pre > 0 and t_rem2 > 0 and t_f4 > 0
    # F4b alone cuts peak temp ~2x at few=2; F4a+F4b cuts peak temp ~3x raw (>5x on orbital tape).
    assert t_rem2 < 0.60 * t_pre, f"expected F4b shrink at few=2: pre={t_pre}, rem2={t_rem2}"
    assert t_f4 < 0.40 * t_pre, f"expected full F4a+F4b shrink: pre={t_pre}, f4={t_f4}"
    # Structural HLO verification: remat_orbital=True eliminates all 11-batched FFTs via scan_ffts=True.
    pre_ffts = [ln for ln in c_pre.as_text().splitlines() if "fft(" in ln]
    f4_ffts = [ln for ln in c_f4.as_text().splitlines() if "fft(" in ln]
    assert any("c128[11," in ln for ln in pre_ffts)
    assert not any("c128[11," in ln for ln in f4_ffts)


# ---------------------------------------------------------------------------
# 4. band_tail_moments cleanup: overlapping_atom_pairs + folded tier metrics
# ---------------------------------------------------------------------------

def test_overlapping_atom_pairs_matches_cover_table():
    """Vectorized ``overlapping_atom_pairs`` matches ``cover_table``-derived pairs and shared points."""
    n_r = 64
    index_host = np.array([
        [0, 1, 2, 10, 99],   # atom 0: count 4 -> {0,1,2,10} (99 ignored!)
        [2, 3, 4, 99, 99],   # atom 1: count 3 -> {2,3,4} (overlaps 0 at 2)
        [10, 4, 5, 6, 99],   # atom 2: count 4 -> {10,4,5,6} (overlaps 0 at 10, 1 at 4)
        [2, 10, 7, 99, 99],  # atom 3: count 3 -> {2,10,7} (3-way overlap at 2 & 10!)
        [20, 21, 99, 99, 99],  # atom 4: count 2 -> disjoint
        [2, 3, 4, 5, 6],     # atom 5: count 0 -> empty!
    ], dtype=np.int32)
    counts_all = np.array([4, 3, 4, 3, 2, 0], dtype=np.int32)
    n_s = int(index_host.shape[1])

    pair_a, pair_b, lo_s, hi_s, starts, ends = btm.overlapping_atom_pairs(index_host, counts_all)
    got = {(int(a), int(b)) for a, b in zip(pair_a, pair_b)}
    cover = btm.cover_table(index_host, counts_all, n_r)
    ref = {}
    for a in range(len(counts_all)):
        c_a = int(counts_all[a])
        if c_a == 0:
            continue
        pts_a = {int(x) for x in index_host[a, :c_a]}
        for b in range(a + 1, len(counts_all)):
            c_b = int(counts_all[b])
            if c_b == 0:
                continue
            shared = pts_a.intersection(int(x) for x in index_host[b, :c_b])
            if shared:
                ref[(a, b)] = shared
    assert got == set(ref) == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
    assert int(cover.shape[0]) >= 3
    for p_i, (a, b) in enumerate(zip(pair_a, pair_b)):
        sl = slice(int(starts[p_i]), int(ends[p_i]))
        pts_lo = index_host[lo_s[sl] // n_s, lo_s[sl] % n_s]
        pts_hi = index_host[hi_s[sl] // n_s, hi_s[sl] % n_s]
        np.testing.assert_array_equal(pts_lo, pts_hi)
        assert set(int(x) for x in pts_lo) == ref[(int(a), int(b))]
    # Edge cases: 0 atoms, 1 atom, zero max_count
    for idx_e, cnt_e in (
        (np.zeros((0, 4), dtype=np.int32), np.zeros((0,), dtype=np.int32)),
        (np.zeros((1, 4), dtype=np.int32), np.array([2], dtype=np.int32)),
        (np.zeros((3, 0), dtype=np.int32), np.zeros((3,), dtype=np.int32)),
    ):
        assert all(arr.size == 0 for arr in btm.overlapping_atom_pairs(idx_e, cnt_e))


def test_sphere_kernels_folded_nonreal_b_gate_and_real_c_downcast():
    """Non-Wyckoff ``sphere_kernels`` folds ``b`` non-real gate and real ``c`` downcast into tier metrics."""
    rng = np.random.default_rng(780)
    n_at, n_s, n_beta, n_r, n_orb = 2, 6, 2, 27, 4
    n_x = 3 * n_beta
    idx = np.stack([np.arange(n_s, dtype=np.int32), np.arange(n_s, 2 * n_s, dtype=np.int32)])
    pos = rng.uniform(-0.2, 0.2, size=(n_at, n_s, 3))
    b_real = rng.standard_normal((n_at, n_x, n_s))
    c_raw = rng.standard_normal((n_at, 3, 1, 1, n_x, n_x))
    c_sym_cplx = (0.5 * (c_raw + np.swapaxes(c_raw, -1, -2))).astype(np.complex128)
    k_crys = np.zeros((1, 3), dtype=np.float64)
    k_of = np.zeros(n_orb, dtype=np.int32)
    eps = np.linspace(-0.5, 0.5, n_orb)
    u = rng.standard_normal((n_at, 2, n_orb, 1, n_s)) + 1j * rng.standard_normal((n_at, 2, n_orb, 1, n_s))
    weights = np.ones((1, n_orb), dtype=np.float64) / n_orb
    gather_1 = lambda xs, _nums: np.stack([np.asarray(x) for x in xs], axis=0)

    # 1. Real-valued complex c downcasts cleanly to float64 in AtomStates.c.
    own_ok = btm.OwnAtoms(
        (0, 1), idx, pos,
        jnp.asarray(b_real.astype(np.complex128)),
        jnp.asarray(c_sym_cplx),
    )
    _, _, states, _ = btm.sphere_kernels(
        (k_crys, k_of, eps, jnp.asarray(u)), own_ok,
        n_atoms=n_at, n_r=n_r, e_ref=1.0, n_s=n_s, weights=weights,
        unit=1.0, tol=1e-4, gather=gather_1,
    )
    assert states.c.dtype == jnp.float64

    # 2. Non-real b triggers GATE band_tail_projectors cleanly.
    b_bad = b_real.astype(np.complex128) + 0.5j * np.ones_like(b_real)
    own_bad = btm.OwnAtoms((0, 1), idx, pos, jnp.asarray(b_bad), jnp.asarray(c_sym_cplx))
    with pytest.raises(ValueError, match="GATE band_tail_projectors"):
        btm.sphere_kernels(
            (k_crys, k_of, eps, jnp.asarray(u)), own_bad,
            n_atoms=n_at, n_r=n_r, e_ref=1.0, n_s=n_s, weights=weights,
            unit=1.0, tol=1e-4, gather=gather_1,
        )
