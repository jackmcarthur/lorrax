"""Unit & parity tests for Wave 4B:
1. Fused ``pull_program(with_half=True)`` (1x IFFT) vs unfused ``pull_program + half_pull_program``
   for both ``n_blk == 1`` and forced ``n_blk > 1``, ``paired=True/False``, ``1x1`` & ``2x2`` meshes.
2. Sharded ``half_own`` / ``b_own`` / ``c_own`` + ``all_to_all`` ``closure_orbital_pull`` + P2 ``beta_bar`` fix.
3. Exact G-space adjoint ``vdot(T_65, E(theta_42)) == vdot(E^T(T_65), theta_42)`` (< 1e-15),
   compressed ``ch65`` / ``ch42`` ``table_r``, Regime B streamed ``table_g``, and ``54``/``80``-ch
   compressed ``values_from_g_compressed`` in ``band_tail_electrons._closure_part``.
4. 1-pass ``jax.vjp`` (``n_sub == 1``) vs 2-pass micro-batched (``n_sub > 1``) parity (< 1e-13)
   including outer ``jax.jvp`` energy slope + central-FD verification.
5. Shared helper cleanups (``wave_rows.pack_real_pairs``, ``all_gather_leading_device``, no ``_slice0_rep_program``).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module", autouse=True)
def _release_wave4b_compile_caches():
    yield
    jax.clear_caches()

from common.fft_helpers import SphereBoxPlan  # noqa: E402
from common.gvec_fft_box import gvec_inversion_partner  # noqa: E402
from gw import (  # noqa: E402
    band_tail_electrons as bte,
    band_tail_fields as btf,
    band_tail_moments as btm,
    wave_rows as wr,
)
from gw.band_tail_orbitals import load_orbital_blocks, sharded_projectors_from_host  # noqa: E402
from gw.forces import closure as closure_mod  # noqa: E402


CART = np.array([[0.82, 0.05, 0.0], [0.03, 0.79, -0.04], [0.0, 0.02, 0.85]], dtype=np.float64)


def _put(mesh, x, spec=P()):
    return jax.tree.map(
        lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
        x,
    )


def _make_sphere_atoms(rng, grid, n_at: int, n_s: int, rank: int):
    n_r = int(np.prod(grid))
    counts = np.array([max(3, n_s - (a % 3)) for a in range(n_at)], dtype=np.int32)
    idx = np.zeros((n_at, n_s), dtype=np.int32)
    pos = np.zeros((n_at, n_s, 3), dtype=np.float64)
    bas = np.zeros((n_at, n_s, rank), dtype=np.float64)
    for a in range(n_at):
        c = int(counts[a])
        idx[a, :c] = rng.choice(n_r, size=c, replace=False).astype(np.int32)
        pos[a, :c] = rng.uniform(-0.35, 0.35, size=(c, 3))
        r_eff = min(c, rank)
        q_mat, _ = np.linalg.qr(rng.standard_normal((c, r_eff)))
        bas[a, :c, :r_eff] = q_mat
    return idx, pos, bas, counts


def _make_closure_orbital_fixture(
    mesh, *, grid=(7, 7, 7), n_k=2, n_b=8, nspinor=1, n_at=5, n_s=9, n_beta=2,
    real_gamma: bool = False, seed: int = 4201, g_bound: int = 1,
):
    rng = np.random.default_rng(seed)
    n_r = int(np.prod(grid))
    g_wfn = np.array(
        [(i, j, k) for i in range(-g_bound, g_bound + 1)
         for j in range(-g_bound, g_bound + 1)
         for k in range(-g_bound, g_bound + 1)],
        dtype=np.int32,
    )
    # Remove duplicates modulo grid (relevant only for tight aliased grids like 4x4x4 with g_bound=2).
    flat_u = np.ravel_multi_index(tuple((g_wfn % np.asarray(grid)).T), grid)
    _, keep_u = np.unique(flat_u, return_index=True)
    g_wfn = g_wfn[np.sort(keep_u)]
    n_g_live = len(g_wfn)
    n_g_pad = 0 if real_gamma else 2
    n_g = n_g_live + n_g_pad
    if real_gamma:
        n_k = 1
        k_crys = np.zeros((1, 3), dtype=np.float64)
    else:
        k_crys = np.array([[0.0, 0.0, 0.0], [0.25, -0.15, 0.1]][:n_k], dtype=np.float64)

    g_3d = np.zeros((n_k, n_g, 3), dtype=np.int32)
    live_g = np.zeros((n_k, n_g), dtype=bool)
    g_3d[:, :n_g_live] = g_wfn[None]
    live_g[:, :n_g_live] = True
    plan = SphereBoxPlan.from_gvecs_3d(g_3d, grid, mask=live_g)
    flat_idx = np.ravel_multi_index(tuple(np.moveaxis(g_3d % np.asarray(grid), -1, 0)), grid)
    box_idx = np.where(live_g, flat_idx, n_r + np.arange(n_g)).astype(np.int32)
    compact_idx = plan.compact_box_index_np(box_idx).astype(np.int32)

    partner = None
    if real_gamma:
        partner = gvec_inversion_partner(g_wfn, grid, require_complete=True)[None].astype(np.int32)
        raw = rng.standard_normal((1, n_b, 1, n_g)) + 1j * rng.standard_normal((1, n_b, 1, n_g))
        coeff = 0.5 * (raw + np.conj(raw[:, :, :, partner[0]]))
    else:
        coeff = (
            rng.standard_normal((n_k, n_b, nspinor, n_g))
            + 1j * rng.standard_normal((n_k, n_b, nspinor, n_g))
        ) * live_g[:, None, None, :]
    coeff /= np.sqrt(np.sum(np.abs(coeff) ** 2, axis=(-1, -2), keepdims=True))
    energy = rng.uniform(-0.4, 0.9, size=(n_k, n_b))
    weight = rng.uniform(0.2, 1.0, size=(n_k, n_b))
    e_ref = 1.25
    v_scf = 0.25 * rng.standard_normal(grid)
    g_cart = btm.box_momenta(grid, CART)

    at_idx, at_pos, basis, counts_sp = _make_sphere_atoms(rng, grid, n_at, n_s, rank=min(n_s, 4))
    beta_sp = np.zeros((n_at, n_beta, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        beta_sp[a, :, :c_a] = 0.2 * rng.standard_normal((n_beta, c_a))
    if nspinor == 2:
        raw_c = 0.25 * (
            rng.standard_normal((n_at, 2, 2, n_beta, n_beta))
            + 1j * rng.standard_normal((n_at, 2, 2, n_beta, n_beta))
        )
        coup_sp = 0.5 * (raw_c + np.conj(np.transpose(raw_c, (0, 2, 1, 4, 3))))
    else:
        raw_c = 0.25 * rng.standard_normal((n_at, 1, 1, n_beta, n_beta))
        coup_sp = (0.5 * (raw_c + np.swapaxes(raw_c, -1, -2))).astype(np.complex128)

    n_x = 3 * n_beta
    b_pow = np.zeros((n_at, n_x, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        b_pow[a, :, :c_a] = 0.15 * rng.standard_normal((n_x, c_a))
    if nspinor == 2:
        cp_raw = 0.15 * (
            rng.standard_normal((n_at, 3, 2, 2, n_x, n_x))
            + 1j * rng.standard_normal((n_at, 3, 2, 2, n_x, n_x))
        )
        c_pow_cplx = 0.5 * (cp_raw + np.conj(np.transpose(cp_raw, (0, 1, 3, 2, 5, 4))))
    else:
        cp_raw = 0.15 * rng.standard_normal((n_at, 3, 1, 1, n_x, n_x))
        c_pow_cplx = (0.5 * (cp_raw + np.swapaxes(cp_raw, -1, -2))).astype(np.complex128)
    c_pow_real = np.asarray(jax.vmap(bte.real_coupling)(jnp.asarray(c_pow_cplx)))

    rank = basis.shape[2]
    half_np = np.zeros((n_at, n_s, 3, rank), dtype=np.float64)
    for a in range(n_at):
        # Symmetric in (s, s') via basis @ h_sym @ basis.T so atom_closure_value's ``twice(...)``
        # symmetry precondition holds exactly (just like genuine Hermitian ``half_pull``).
        h_raw = 2.0 * rng.standard_normal((3, rank, rank))
        h_sym = 0.5 * (h_raw + np.swapaxes(h_raw, -1, -2))
        half_np[a] = np.einsum("sp,kpr->skr", basis[a], h_sym)

    # Build a genuine Arch P-G pull table_g (so T_val[I, 15] == -0.5*(T[I,9]+T[I,12]+T[I,14]) & T_slp[:,5:] == 0!).
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.0, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    n_mu = 8
    f_g = rng.standard_normal((n_mu, len(g_wfn))) + 1j * rng.standard_normal((n_mu, len(g_wfn)))
    s_raw = rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu))
    s_mat = 0.5 * (s_raw + np.conj(np.swapaxes(s_raw, -1, -2)))
    plan_q = SphereBoxPlan.from_gvecs(g_wfn[:, 0], g_wfn[:, 1], g_wfn[:, 2], grid)
    waves_q, paired_q = btf.make_waves(
        np.array([0.2, -0.1, 0.15]), g_wfn, np.ones(len(g_wfn), bool), cart=CART, plan=plan_q,
    )
    crys_stub = SimpleNamespace(g_grid=g_grid, g_tables=g_tables, atoms=None, grid=grid)
    acc = btf.empty_pull_for_crystal(mesh, crys_stub)
    acc = btf.pull_program(mesh, plan_q, 2, paired_q, False)(
        acc,
        _put(mesh, f_g[None], P(None, ("x", "y"), None)),
        _put(mesh, s_mat, P(None, "x", "y")),
        _put(mesh, waves_q),
        None,
    )
    table_g, _ = btf.finish_and_fold_pull_g_program(mesh, g_grid, False, with_constant=True)(acc, None, 1.8)
    table_r_full = btf.expand_table_g_to_rbox_program(mesh, g_grid)(table_g, g_tables)
    table_val_full = _put(mesh, np.asarray(table_r_full)[0])

    p_sz = int(mesh.size)
    proj_sh = sharded_projectors_from_host(
        at_idx, at_pos, beta_sp, coup_sp, counts_sp, mesh=mesh, couplings_is_real=(nspinor == 1),
    )
    ham_sh = btm.Hamiltonian(_put(mesh, g_cart), _put(mesh, CART), _put(mesh, v_scf), proj_sh)

    atoms_rep = btf.Atoms(_put(mesh, at_idx), _put(mesh, at_pos), _put(mesh, basis), None)
    atoms_sh = btf.Atoms(
        _put(mesh, btf._pad_leading_to_mesh(at_idx, p_sz, 0), P(("x", "y"), None)),
        _put(mesh, btf._pad_leading_to_mesh(at_pos, p_sz, 0.0), P(("x", "y"), None, None)),
        _put(mesh, btf._pad_leading_to_mesh(basis, p_sz, 0.0), P(("x", "y"), None, None)),
        None,
    )
    half_rep = _put(mesh, half_np)
    half_sh = _put(mesh, btf._pad_leading_to_mesh(half_np, p_sz, 0.0), P(("x", "y"), None, None, None))
    b_rep = _put(mesh, b_pow)
    b_sh = _put(mesh, btf._pad_leading_to_mesh(b_pow, p_sz, 0.0), P(("x", "y"), None, None))
    c_rep = _put(mesh, c_pow_real)
    c_sh = _put(mesh, btf._pad_leading_to_mesh(c_pow_real, p_sz, 0.0), P(("x", "y"), None, None, None, None, None))

    return SimpleNamespace(
        rng=rng, grid=grid, n_r=n_r, n_k=n_k, n_b=n_b, nspinor=nspinor, n_g=n_g,
        n_at=n_at, n_s=n_s, n_beta=n_beta, n_x=n_x, rank=rank,
        plan=plan, box_idx=box_idx, compact_idx=compact_idx, partner=partner,
        coeff=coeff, energy=energy, weight=weight, e_ref=e_ref, v_scf=v_scf, g_cart=g_cart,
        at_idx=at_idx, at_pos=at_pos, basis=basis, counts_sp=counts_sp,
        beta_sp=beta_sp, coup_sp=coup_sp, b_pow=b_pow, c_pow_real=c_pow_real, half_np=half_np,
        rows_dev=_put(mesh, coeff.reshape(n_k, n_b, nspinor * n_g), P(None, ("x", "y"), None)),
        idx_dev=_put(mesh, compact_idx),
        k_dev=_put(mesh, k_crys),
        e_dev=_put(mesh, energy),
        w_dev=_put(mesh, weight),
        partner_dev=(None if partner is None else _put(mesh, partner)),
        ham_sh=ham_sh,
        g_grid=g_grid, g_tables=g_tables, table_g=table_g, table_r_full=table_r_full,
        table_val_full=table_val_full,
        atoms_rep=atoms_rep, atoms_sh=atoms_sh,
        half_rep=half_rep, half_sh=half_sh,
        b_rep=b_rep, b_sh=b_sh, c_rep=c_rep, c_sh=c_sh,
    )


def _unpack_pull_out(res, n_at: int):
    (op_d, sl_d), (vb_d, betab_d, bb_d, cb_d, val_d) = res
    return (
        np.asarray(op_d),
        np.asarray(sl_d),
        np.asarray(vb_d),
        np.asarray(betab_d)[:n_at] if betab_d.ndim == 3 else np.asarray(betab_d),
        np.asarray(bb_d)[:n_at] if bb_d.ndim == 3 else np.asarray(bb_d),
        np.asarray(cb_d)[:n_at] if cb_d.ndim == 6 else np.asarray(cb_d),
        float(np.asarray(val_d)),
    )


# ---------------------------------------------------------------------------
# Part 1: Fused pull_program(with_half=True) parity (n_blk == 1 & n_blk > 1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.25, -0.1, 0.3)])
@pytest.mark.parametrize("force_slab", [False, True])
def test_part1_fused_pull_with_half_parity(request, monkeypatch, mesh_name, q_crys, force_slab):
    """Fused ``pull_program(with_half=True)`` matches unfused ``pull_program + half_pull_program``
    to < 1e-13 across ``n_blk == 1`` and ``n_blk > 1``, ``paired=True/False``, ``1x1`` and ``2x2``,
    ``half_many in (1, 2)``, replicated & sharded atoms, ``return_turned=True/False``, and 2-q accumulation."""
    mesh = request.getfixturevalue(mesh_name)
    grid = (6, 6, 8)
    rng = np.random.default_rng(1100 + int(force_slab) * 17)
    g_raw = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    live = np.ones(len(g_raw), dtype=bool)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)

    n_at, n_s, rank = 5, 7, 3
    at_idx, at_pos, at_bas, _ = _make_sphere_atoms(rng, grid, n_at, n_s, rank)
    p_sz = int(mesh.size)
    n_at_pad = max(p_sz, -(-n_at // p_sz) * p_sz)
    idx_pad = btf._pad_leading_to_mesh(at_idx, p_sz, 0)
    pos_pad = btf._pad_leading_to_mesh(at_pos, p_sz, 0.0)
    bas_pad = btf._pad_leading_to_mesh(at_bas, p_sz, 0.0)
    atoms_rep = btf.Atoms(_put(mesh, at_idx), _put(mesh, at_pos), _put(mesh, at_bas), None)
    atoms_sh = btf.Atoms(
        _put(mesh, idx_pad, P(("x", "y"), None)),
        _put(mesh, pos_pad, P(("x", "y"), None, None)),
        _put(mesh, bas_pad, P(("x", "y"), None, None)),
        None,
    )

    waves_np, paired = btf.make_waves(
        np.asarray(q_crys), g_raw, live, cart=CART, plan=plan, position=at_pos, skip_zero_phase=True,
    )
    w_on = _put(mesh, waves_np)
    n_mu, block, long_waves = 8, 1, 2.0
    # Two distinct q contributions to verify in-place accumulation of both acc.table and half!
    q_pairs = []
    for _ in range(2):
        f = (rng.standard_normal((n_mu, len(g_raw))) + 1j * rng.standard_normal((n_mu, len(g_raw)))) * live
        if paired:
            f = 0.5 * (f + np.conj(f[:, waves_np.partner]))
        s_m = rng.standard_normal((4, n_mu, n_mu)) + (0.0 if paired else 1j * rng.standard_normal((4, n_mu, n_mu)))
        s_m = 0.5 * (s_m + np.conj(np.swapaxes(s_m, -1, -2)))
        f_d = _put(mesh, (btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))
        s_d = _put(mesh, s_m, P(None, "x", "y"))
        q_pairs.append((f_d, s_d))

    g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.0, p_sz, force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    crys_no = SimpleNamespace(g_grid=g_grid, g_tables=g_tables, atoms=None, grid=grid)

    # Mutual exclusivity check
    with pytest.raises(ValueError, match="mutually exclusive"):
        btf.pull_program(mesh, plan, block, paired, True, with_half=True)

    # Unfused reference (n_blk == 1)
    btf.pull_program.cache_clear()
    acc_ref = btf.empty_pull_for_crystal(mesh, crys_no)
    half_ref = jnp.zeros((p_sz, n_at, n_s, 3, rank), device=NamedSharding(mesh, P(("x", "y"))))
    turned_refs = []
    for f_d, s_d in q_pairs:
        acc_ref, t_q = btf.pull_program(mesh, plan, block, paired, False, return_turned=True)(
            acc_ref, f_d, s_d, w_on, None)
        half_ref = btf.half_pull_program(mesh, plan, block, 1, paired)(half_ref, t_q, w_on, atoms_rep)
        turned_refs.append(np.asarray(t_q))
    tab_ref_g, const_ref = btf.finish_and_fold_pull_g_program(mesh, g_grid, False, with_constant=True)(
        acc_ref, None, long_waves)
    summed_ref = np.asarray(btf.summed_half_pull_program(mesh, grid)(half_ref, const_ref, atoms_rep))
    tab_ref_np = np.asarray(tab_ref_g)

    with monkeypatch.context() as mp:
        if force_slab:
            # Force n_blk > 1 on the (6, 6, 8) grid: with_half=True must refuse cleanly (Closure uses unfused fallback).
            mp.setattr(btf, "_PLANE_SLAB_BYTES", 80_000)
            _, _, n_blk_chk = btf.choose_plane_blocks(grid, 2, axis=g_grid.axis, n_channels=btf.ACC_G_ROWS)
            assert n_blk_chk > 1, f"expected n_blk > 1, got {n_blk_chk}"
            btf.pull_program.cache_clear()
            btf._pull_program_pg_jit.cache_clear()
            acc_f = btf.empty_pull_for_crystal(mesh, crys_no)
            half_f = jnp.zeros((p_sz, n_at, n_s, 3, rank), device=NamedSharding(mesh, P(("x", "y"))))
            prog = btf.pull_program(mesh, plan, block, paired, False, with_half=True)
            with pytest.raises(ValueError, match="requires n_blk == 1"):
                prog(acc_f, q_pairs[0][0], q_pairs[0][1], w_on, atoms_rep, half_f)
            btf.pull_program.cache_clear()
            btf._pull_program_pg_jit.cache_clear()
            return
        btf.pull_program.cache_clear()
        btf._pull_program_pg_jit.cache_clear()

        for half_many, use_sharded, ret_turned in ((1, False, False), (2, True, True)):
            atoms_use = atoms_sh if use_sharded else atoms_rep
            n_h = n_at_pad if use_sharded else n_at
            acc_f = btf.empty_pull_for_crystal(mesh, crys_no)
            half_f = jnp.zeros((p_sz, n_h, n_s, 3, rank), device=NamedSharding(mesh, P(("x", "y"))))
            prog = btf.pull_program(
                mesh, plan, block, paired, False,
                return_turned=ret_turned, with_half=True, half_many=half_many,
            )
            for idx_q, (f_d, s_d) in enumerate(q_pairs):
                res = prog(acc_f, f_d, s_d, w_on, atoms_use, half_f)
                if ret_turned:
                    acc_f, half_f, t_q = res
                    np.testing.assert_allclose(
                        np.asarray(t_q), turned_refs[idx_q],
                        rtol=1e-13, atol=1e-13 * max(1.0, float(np.max(np.abs(turned_refs[idx_q])))),
                    )
                else:
                    acc_f, half_f = res
            tab_f_g, const_f = btf.finish_and_fold_pull_g_program(mesh, g_grid, False, with_constant=True)(
                acc_f, None, long_waves)
            summed_f = btf.summed_half_pull_program(mesh, grid, scatter_atoms=use_sharded)(
                half_f, const_f, atoms_use)
            if use_sharded:
                assert summed_f.sharding.spec == P(("x", "y"), None, None, None)
                if n_at_pad > n_at:
                    assert float(np.max(np.abs(np.asarray(summed_f)[n_at:]))) == 0.0
            np.testing.assert_allclose(
                np.asarray(tab_f_g), tab_ref_np,
                rtol=1e-13, atol=1e-13 * max(1.0, float(np.max(np.abs(tab_ref_np)))),
                err_msg=f"tab mismatch mesh={mesh_name} q={q_crys} slab={force_slab} many={half_many}",
            )
            np.testing.assert_allclose(
                np.asarray(summed_f)[:n_at], summed_ref,
                rtol=1e-13, atol=1e-13 * max(1.0, float(np.max(np.abs(summed_ref)))),
                err_msg=f"half mismatch mesh={mesh_name} q={q_crys} slab={force_slab} many={half_many}",
            )

    btf.pull_program.cache_clear()
    btf._pull_program_pg_jit.cache_clear()


# ---------------------------------------------------------------------------
# Part 2 & Part 4: Sharded half/b/c all_to_all + 1-pass jax.vjp vs 2-pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("real_gamma", [False, True])
@pytest.mark.parametrize("with_table", [True, False])
@pytest.mark.parametrize("nspinor", [1, 2])
def test_part2_and_part4_sharded_atoms_and_onepass_vjp_parity(cpu_mesh_2x2, real_gamma, with_table, nspinor):
    """Sharded ``half_own``/``b_own``/``c_own`` (``all_to_all``) AND 1-pass ``jax.vjp`` (``n_sub == 1``)
    match replicated 2-pass reference (``n_sub > 1``) to < 1e-13 across values, all gradients, and JVP slope."""
    if real_gamma and nspinor == 2:
        pytest.skip("real_gamma is scalar (nspinor=1) only")
    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(7, 7, 7), n_k=(1 if real_gamma else 2), n_b=8,
        nspinor=nspinor, n_at=5, n_s=7, n_beta=2, real_gamma=real_gamma,
        seed=2200 + 10 * int(real_gamma) + 3 * int(with_table) + nspinor,
    )
    common_kw = dict(
        plan=fx.plan, with_table=with_table, real_gamma=real_gamma,
        partner=fx.partner_dev, proj_mode="sharded_hoisted", a_chunk=2,
    )
    # Reference: replicated atoms + 2-pass micro-batched (n_sub=2: n=2/rank, micro_batch=1 -> n_sub=2).
    ref = _unpack_pull_out(
        bte.closure_orbital_pull(
            mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
            fx.table_val_full if with_table else None, fx.half_rep, fx.atoms_rep,
            fx.b_rep, fx.c_rep, fx.e_ref,
            max_batch=4, micro_batch=1, atoms_sharded=False, **common_kw,
        ),
        fx.n_at,
    )

    # 1. Replicated atoms + 1-pass jax.vjp (n_sub == 1: few == n == 2)
    got_1pass_rep = _unpack_pull_out(
        bte.closure_orbital_pull(
            mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
            fx.table_val_full if with_table else None, fx.half_rep, fx.atoms_rep,
            fx.b_rep, fx.c_rep, fx.e_ref,
            max_batch=64, micro_batch=None, atoms_sharded=False, **common_kw,
        ),
        fx.n_at,
    )

    # 2. Sharded atoms (auto-detected!) + 1-pass jax.vjp (n_sub == 1)
    res_sh_1p = bte.closure_orbital_pull(
        mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
        fx.table_val_full if with_table else None, fx.half_sh, fx.atoms_sh,
        fx.b_sh, fx.c_sh, fx.e_ref,
        max_batch=64, micro_batch=None, **common_kw,
    )
    assert res_sh_1p[1][2].sharding.spec == P(("x", "y"), None, None)
    assert res_sh_1p[1][3].sharding.spec == P(("x", "y"), None, None, None, None, None)
    # Padded atom slots must stay strictly zero!
    assert float(np.max(np.abs(np.asarray(res_sh_1p[1][2])[fx.n_at:]))) == 0.0
    assert float(np.max(np.abs(np.asarray(res_sh_1p[1][3])[fx.n_at:]))) == 0.0
    got_1pass_sh = _unpack_pull_out(res_sh_1p, fx.n_at)

    # 3. Sharded atoms + 2-pass micro-batched (n_sub > 1) + sharded_stream proj_mode
    res_sh_2p = bte.closure_orbital_pull(
        mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
        fx.table_val_full if with_table else None, fx.half_sh, fx.atoms_sh,
        fx.b_sh, fx.c_sh, fx.e_ref,
        plan=fx.plan, with_table=with_table, real_gamma=real_gamma,
        partner=fx.partner_dev, proj_mode="sharded_stream", a_chunk=1,
        max_batch=4, micro_batch=1, atoms_sharded=True,
    )
    got_2pass_sh = _unpack_pull_out(res_sh_2p, fx.n_at)

    names = ("opened", "slope", "v_bar", "beta_bar", "b_bar", "c_bar", "value")
    for tag, got in (("1pass_rep", got_1pass_rep), ("1pass_sharded", got_1pass_sh), ("2pass_sharded_stream", got_2pass_sh)):
        for nm, a, b_arr in zip(names, got, ref, strict=True):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(
                a, b_arr, rtol=1e-12, atol=1e-12 * scale,
                err_msg=f"{tag} mismatch on {nm} (rg={real_gamma}, tab={with_table}, ns={nspinor})",
            )


# ---------------------------------------------------------------------------
# Part 3: Exact G-space adjoint identity (< 1e-15), ch65/ch42, Regime B, & values_from_g
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grid,force_full", [((7, 7, 7), True), ((6, 6, 8), True), ((8, 8, 8), False)])
def test_part3_exact_g_space_adjoint_identity(cpu_mesh_2x2, grid, force_full):
    """Verify exact linear adjoint ``vdot(T_65, E(theta_42)) == vdot(E^T(T_65), theta_42)`` to < 1e-15
    AND exact pull-table compression parity for both value (42/65) and slope (12/15)."""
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


@pytest.mark.parametrize("real_gamma", [False, True])
@pytest.mark.parametrize("has_atoms", [True, False])
def test_part3_compressed_ch65_ch42_and_regime_b_streaming_parity(cpu_mesh_2x2, real_gamma, has_atoms):
    """``ch65``, ``ch42``, and Regime B streamed ``stream_ch65`` / ``stream_ch42`` match ``full80``
    to < 1e-13 on value, ALL gradients (opened, v_bar, beta_bar, b_bar, c_bar), and outer ``jax.jvp`` slope
    (for both ``n_sub == 1`` and ``n_sub > 1``), plus central-FD verification on the full Wave 4B path."""
    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(7, 7, 7), n_k=(1 if real_gamma else 2), n_b=8,
        nspinor=1, n_at=5, n_s=7, n_beta=2, real_gamma=real_gamma,
        seed=3400 + 7 * int(real_gamma) + int(has_atoms),
    )
    assert btf.is_alias_free_wfn_grid(fx.box_idx, fx.grid)

    tab_r65 = btf.expand_table_g_value_to_rbox_program(mesh, fx.g_grid, False)(fx.table_g, fx.g_tables)
    tab_r42 = btf.expand_table_g_value_to_rbox_program(mesh, fx.g_grid, True)(fx.table_g, fx.g_tables)
    tab_g65 = btf.compress_pull_table_g_program(mesh, fx.g_grid, False, with_slope=False)(fx.table_g, fx.g_tables)
    tab_g42 = btf.compress_pull_table_g_program(mesh, fx.g_grid, True, with_slope=False)(fx.table_g, fx.g_tables)
    assert tab_r65.shape == (65, fx.n_r) and tab_r42.shape == (42, fx.n_r)
    assert tab_g65.shape == (fx.g_grid.n_2z_pad, 65) and tab_g42.shape == (fx.g_grid.n_2z_pad, 42)
    assert tab_g65.sharding.spec[0] == ("x", "y") and (len(tab_g65.sharding.spec) < 2 or tab_g65.sharding.spec[1] is None)
    assert tab_g42.sharding.spec[0] == ("x", "y") and (len(tab_g42.sharding.spec) < 2 or tab_g42.sharding.spec[1] is None)

    half_use = fx.half_sh if has_atoms else None
    atoms_use = fx.atoms_sh if has_atoms else None
    b_use = fx.b_sh if has_atoms else None
    c_use = fx.c_sh if has_atoms else None
    base_kw = dict(
        plan=fx.plan, with_table=True, real_gamma=real_gamma,
        partner=fx.partner_dev, proj_mode="sharded_hoisted", a_chunk=2,
    )

    ref = _unpack_pull_out(
        bte.closure_orbital_pull(
            mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
            fx.table_val_full, half_use, atoms_use, b_use, c_use, fx.e_ref, **base_kw,
        ),
        fx.n_at,
    )
    variants = [
        ("ch65_1p", tab_r65, dict(micro_batch=None, max_batch=64)),
        ("ch42_1p", tab_r42, dict(micro_batch=None, max_batch=64)),
        ("stream_ch65_1p", tab_g65, dict(g_grid=fx.g_grid, g_tables=fx.g_tables, ch_chunk=8, micro_batch=None)),
        ("stream_ch42_1p", tab_g42, dict(g_grid=fx.g_grid, g_tables=fx.g_tables, ch_chunk=8, micro_batch=None)),
    ]
    if has_atoms:
        variants.extend([
            ("ch42_2p", tab_r42, dict(micro_batch=1, max_batch=4)),
            ("stream_ch42_2p", tab_g42, dict(g_grid=fx.g_grid, g_tables=fx.g_tables, ch_chunk=6, micro_batch=1, max_batch=4)),
        ])

    names = ("opened", "slope", "v_bar", "beta_bar", "b_bar", "c_bar", "value")
    for tag, tab_arg, extra_kw in variants:
        got = _unpack_pull_out(
            bte.closure_orbital_pull(
                mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
                tab_arg, half_use, atoms_use, b_use, c_use, fx.e_ref, **base_kw, **extra_kw,
            ),
            fx.n_at,
        )
        for nm, a, b_arr in zip(names, got, ref, strict=True):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(
                a, b_arr, rtol=1e-12, atol=1e-12 * scale,
                err_msg=f"{tag} mismatch on {nm} (rg={real_gamma}, atoms={has_atoms})",
            )

    # Central-FD verification (< 1e-8) on the combined Wave 4B path (atoms_sharded + Regime B stream_ch42 + 1-pass vjp).
    if has_atoms and not real_gamma:
        opened, slope, v_bar, beta_bar, b_bar, c_bar, _ = _unpack_pull_out(
            bte.closure_orbital_pull(
                mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
                tab_g42, fx.half_sh, fx.atoms_sh, fx.b_sh, fx.c_sh, fx.e_ref,
                g_grid=fx.g_grid, g_tables=fx.g_tables, ch_chunk=8, **base_kw,
            ),
            fx.n_at,
        )
        p_sz = int(mesh.size)
        h = 1.0e-5

        def _eval(*, c_in=fx.coeff, e_in=fx.energy, v_in=fx.v_scf, beta_in=fx.beta_sp, b_in=fx.b_pow, cp_in=fx.c_pow_real):
            p_s = sharded_projectors_from_host(
                fx.at_idx, fx.at_pos, beta_in, fx.coup_sp, fx.counts_sp, mesh=mesh, couplings_is_real=True)
            h_s = btm.Hamiltonian(_put(mesh, fx.g_cart), _put(mesh, CART), _put(mesh, v_in), p_s)
            (op_x, _), (*_, val_x) = bte.closure_orbital_pull(
                mesh, _put(mesh, c_in.reshape(fx.n_k, fx.n_b, fx.n_g), P(None, ("x", "y"), None)),
                fx.idx_dev, fx.k_dev, _put(mesh, e_in), fx.w_dev, h_s,
                tab_g42, fx.half_sh, fx.atoms_sh,
                _put(mesh, btf._pad_leading_to_mesh(b_in, p_sz, 0.0), P(("x", "y"), None, None)),
                _put(mesh, btf._pad_leading_to_mesh(cp_in, p_sz, 0.0), P(("x", "y"), None, None, None, None, None)),
                fx.e_ref, g_grid=fx.g_grid, g_tables=fx.g_tables, ch_chunk=8, **base_kw,
            )
            return float(np.asarray(val_x)), np.asarray(op_x)

        live_m = (fx.box_idx < fx.n_r)[:, None, None, :]
        dc = (fx.rng.standard_normal(fx.coeff.shape) + 1j * fx.rng.standard_normal(fx.coeff.shape)) * live_m
        fd_c = (_eval(c_in=fx.coeff + h * dc)[0] - _eval(c_in=fx.coeff - h * dc)[0]) / (2.0 * h)
        np.testing.assert_allclose(
            2.0 * float(np.vdot(dc.reshape(fx.n_k, fx.n_b, fx.n_g), opened).real),
            fd_c, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_c)),
        )
        fd_sl = (_eval(e_in=fx.energy + h)[1] - _eval(e_in=fx.energy - h)[1]) / (2.0 * h)
        np.testing.assert_allclose(slope, fd_sl, rtol=1e-8, atol=1e-8 * max(1.0, float(np.max(np.abs(fd_sl)))))
        dv = fx.rng.standard_normal(fx.grid)
        fd_v = (_eval(v_in=fx.v_scf + h * dv)[0] - _eval(v_in=fx.v_scf - h * dv)[0]) / (2.0 * h)
        np.testing.assert_allclose(float(np.sum(v_bar * dv)), fd_v, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_v)))
        dbeta = np.zeros_like(fx.beta_sp)
        for a in range(fx.n_at):
            dbeta[a, :, :fx.counts_sp[a]] = fx.rng.standard_normal((fx.n_beta, int(fx.counts_sp[a])))
        h_bt = 1.0e-4
        fd_bt = (_eval(beta_in=fx.beta_sp + h_bt * dbeta)[0] - _eval(beta_in=fx.beta_sp - h_bt * dbeta)[0]) / (2.0 * h_bt)
        np.testing.assert_allclose(float(np.sum(beta_bar * dbeta)), fd_bt, rtol=1e-7, atol=1e-7 * max(1.0, abs(fd_bt)))
        # Central FD is exact (zero truncation error) at any step for quadratic ``b`` and linear ``c_pow``;
        # using h=1.0 avoids catastrophic subtraction against the O(1e5) local table term.
        db = np.zeros_like(fx.b_pow)
        for a in range(fx.n_at):
            db[a, :, :fx.counts_sp[a]] = fx.rng.standard_normal((fx.n_x, int(fx.counts_sp[a])))
        fd_b = (_eval(b_in=fx.b_pow + db)[0] - _eval(b_in=fx.b_pow - db)[0]) / 2.0
        np.testing.assert_allclose(float(np.sum(b_bar * db)), fd_b, rtol=1e-9, atol=1e-9 * max(1.0, abs(fd_b)))
        dcp_r = fx.rng.standard_normal(fx.c_pow_real.shape)
        dcp = 0.5 * (dcp_r + np.swapaxes(dcp_r, -1, -2))
        fd_cp = (_eval(cp_in=fx.c_pow_real + dcp)[0] - _eval(cp_in=fx.c_pow_real - dcp)[0]) / 2.0
        np.testing.assert_allclose(float(np.sum(c_bar * dcp)), fd_cp, rtol=1e-9, atol=1e-9 * max(1.0, abs(fd_cp)))


def test_part3_aliased_grid_ch65_exact_parity(cpu_mesh_2x2):
    """On a tight aliased even grid (where ``is_alias_free_wfn_grid == False``), ``ch65`` and
    ``stream_ch65`` match ``full80`` to < 1e-13 on value, all gradients, and JVP slope."""
    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(4, 4, 4), n_k=2, n_b=8, nspinor=1, n_at=5, n_s=6, n_beta=2,
        real_gamma=False, seed=3501, g_bound=2,
    )
    assert not btf.is_alias_free_wfn_grid(fx.box_idx, fx.grid)
    tab_r65 = btf.expand_table_g_value_to_rbox_program(mesh, fx.g_grid, False)(fx.table_g, fx.g_tables)
    tab_g65 = btf.compress_pull_table_g_program(mesh, fx.g_grid, False, with_slope=False)(fx.table_g, fx.g_tables)

    kw = dict(plan=fx.plan, with_table=True, proj_mode="sharded_hoisted", a_chunk=2)
    ref = _unpack_pull_out(
        bte.closure_orbital_pull(
            mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
            fx.table_val_full, fx.half_sh, fx.atoms_sh, fx.b_sh, fx.c_sh, fx.e_ref, **kw,
        ),
        fx.n_at,
    )
    for tag, tab_arg, extra in (
        ("ch65", tab_r65, {}),
        ("stream_ch65", tab_g65, dict(g_grid=fx.g_grid, g_tables=fx.g_tables, ch_chunk=8)),
    ):
        got = _unpack_pull_out(
            bte.closure_orbital_pull(
                mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
                tab_arg, fx.half_sh, fx.atoms_sh, fx.b_sh, fx.c_sh, fx.e_ref, **kw, **extra,
            ),
            fx.n_at,
        )
        for a, b_arr in zip(got, ref, strict=True):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * scale, err_msg=tag)


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
def test_part3_values_from_g_compressed_80_and_54_ch_parity(request, mesh_name):
    """Unified compressed ``blocks.values_from_g`` (``80 ch`` general / ``54 ch`` alias-free) AND compressed
    R-box ``blocks.values(..., table_mode=...)`` match 160-ch ``blocks.values`` to < 1e-13 on ``value`` & ``slope``."""
    mesh = request.getfixturevalue(mesh_name)
    fx = _make_closure_orbital_fixture(
        mesh, grid=(7, 7, 7), n_k=2, n_b=8, nspinor=1, n_at=5, n_s=7, n_beta=2,
        real_gamma=False, seed=3601,
    )
    assert btf.is_alias_free_wfn_grid(fx.box_idx, fx.grid)

    class _WfnStub:
        nspinor = 1
        def kvecs(self, k="full_bz"):
            return np.asarray(fx.k_dev)
        def box_index(self, k="full_bz"):
            return fx.box_idx
        def load_process_local(self, *, bands, k, as_numpy=True):
            return fx.coeff[np.asarray(k, dtype=np.int32), slice(*bands)]

    blocks = load_orbital_blocks(_WfnStub(), fx.energy, mesh=mesh, grid=fx.grid, per_orbital_bytes=1.0)
    ref_rbox = blocks.values(fx.table_r_full, fx.ham_sh, n_bands=6)
    got_80g = blocks.values_from_g(
        fx.table_g, fx.g_grid, fx.g_tables, fx.ham_sh, n_bands=6, ch_chunk=8, alias_free=False)
    got_54g = blocks.values_from_g(
        fx.table_g, fx.g_grid, fx.g_tables, fx.ham_sh, n_bands=6, ch_chunk=8, alias_free=True)

    # Also test compressed R-box expansion (54 ch & 80 ch) through unified blocks.values(..., table_mode=...)
    for af, want_ch, mode_str in ((False, 80, "ch65"), (True, 54, "ch42")):
        pull_c = btf.expand_table_g_compressed_to_rbox_program(mesh, fx.g_grid, af)(fx.table_g, fx.g_tables)
        assert pull_c.shape == (want_ch, fx.n_r)
        got_cr = blocks.values(pull_c, fx.ham_sh, n_bands=6, table_mode=mode_str)
        scale = max(1.0, float(np.max(np.abs(ref_rbox))))
        np.testing.assert_allclose(got_cr, ref_rbox, rtol=1e-13, atol=1e-13 * scale)

    scale = max(1.0, float(np.max(np.abs(ref_rbox))))
    for label, arr in (("got_80g", got_80g), ("got_54g", got_54g)):
        assert arr.shape == (2, fx.n_k, 6)
        np.testing.assert_allclose(arr, ref_rbox, rtol=1e-13, atol=1e-13 * scale, err_msg=label)


# ---------------------------------------------------------------------------
# End-to-end Closure class test: n_groups == 1 (sharded), n_groups > 1, Regime B, P2 beta_bar fix
# ---------------------------------------------------------------------------

def test_closure_class_sharded_vs_multigroup_and_regime_b_and_p2_fix(cpu_mesh_2x2, monkeypatch):
    """End-to-end ``Closure.__call__`` parity (< 1e-12) between:
    (a) single-group sharded path (``n_groups == 1``, fused 1x IFFT, ``ch42``, sharded ``half/b/c``),
    (b) single-group Regime B streaming path (``stream_ch42``, zero ``table_r``),
    (c) forced multi-group path (``n_groups > 1``) with P2 ``beta_bar[a]`` indexing on 4-device CPU mesh."""
    from gw.forces.planewaves import Orbitals

    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(7, 7, 7), n_k=2, n_b=8, nspinor=1, n_at=5, n_s=7, n_beta=2,
        real_gamma=False, seed=4701,
    )
    # Build synthetic Closure instance exercising real Closure.__call__, _table_and_first_half, _half, and backward!
    g_wfn = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    plan_q = SphereBoxPlan.from_gvecs(g_wfn[:, 0], g_wfn[:, 1], g_wfn[:, 2], fx.grid)
    n_mu = 8
    q_list = [np.zeros(3), np.array([0.25, -0.1, 0.15])]
    fields_list, s_list, waves_list, paired_list = [], [], [], []
    for iq, q_c in enumerate(q_list):
        w_np, pr = btf.make_waves(
            q_c, g_wfn, np.ones(len(g_wfn), bool), cart=CART, plan=plan_q, position=fx.at_pos, skip_zero_phase=True)
        f = fx.rng.standard_normal((n_mu, len(g_wfn))) + 1j * fx.rng.standard_normal((n_mu, len(g_wfn)))
        if pr:
            f = 0.5 * (f + np.conj(f[:, w_np.partner]))
        s_m = fx.rng.standard_normal((4, n_mu, n_mu)) + (0.0 if pr else 1j * fx.rng.standard_normal((4, n_mu, n_mu)))
        s_m = 0.5 * (s_m + np.conj(np.swapaxes(s_m, -1, -2)))
        fields_list.append(_put(mesh, (btf.real_rows(f) if pr else f)[None], P(None, ("x", "y"), None)))
        s_list.append([_put(mesh, s_m[k:k + 1], P(None, "x", "y")) for k in range(4)])
        waves_list.append(_put(mesh, w_np))
        paired_list.append(pr)

    atoms_sh_btf = btf.build_sharded_atoms(
        fx.at_idx, fx.basis, fx.counts_sp, mesh,
        grid=fx.grid, n_atoms=fx.n_at, axis=fx.g_grid.axis, n_blk=1,
    )

    class _FakePulls:
        def get(self, ch, rng_q):
            iq = rng_q.start
            return s_list[iq][ch]

    class _FakePotentials:
        plan = plan_q
        def waves(self, iq):
            return (waves_list[iq],)
        def pull_block_size(self, paired):
            return 2

    class _FakeFields:
        shape = (len(q_list), n_mu, len(g_wfn))
        def __getitem__(self, sl):
            return fields_list[sl.start]

    @dataclass
    class _FakeCrystal:
        grid: tuple[int, int, int]
        hamiltonian: object
        atoms: object
        levels: object
        g_grid: object
        g_tables: object
        long_waves: float
        _pos: np.ndarray

        def atom_positions_for_waves(self):
            return self._pos

    crystal = _FakeCrystal(
        grid=fx.grid, hamiltonian=fx.ham_sh, atoms=atoms_sh_btf,
        levels=SimpleNamespace(top_ry=fx.e_ref),
        g_grid=fx.g_grid, g_tables=fx.g_tables, long_waves=1.8, _pos=fx.at_pos,
    )
    prep = SimpleNamespace(
        mesh=mesh, crystal=crystal, n_q=len(q_list), n_mu=n_mu,
        real=np.array(paired_list, dtype=bool),
        fields=_FakeFields(), potentials=_FakePotentials(),
        device_budget=float(1 << 30), receipt={}, shift=0.0,
    )

    # Distinct per-atom backward outputs to catch any atom-index vs loop-index bug on multi-device CPU!
    atom_scales = np.array([1.1, -2.3, 3.7, -4.1, 5.9], dtype=np.float64)

    def _mock_backward(z, _v0, b_a, c_a, _mom, a_id):
        sc = float(atom_scales[int(a_id)])
        df = jnp.array([jnp.sum(b_a) * sc, jnp.sum(c_a) * sc, (jnp.sum(b_a) - jnp.sum(c_a)) * sc])
        dv = jnp.full(fx.grid, (jnp.sum(b_a) + 0.5 * jnp.sum(c_a)) * sc / float(fx.n_r))
        return df, dv

    cl = object.__new__(closure_mod.Closure)
    cl.prep, cl.crystal, cl.hamiltonian = prep, crystal, fx.ham_sh
    cl.plan, cl._alias_free = fx.plan, True
    cl.index, cl.k_crys, cl._partner = fx.idx_dev, fx.k_dev, None
    cl._couplings_is_real, cl._sharded_proj = True, True
    cl.share = SimpleNamespace(n_atoms=fx.n_at)
    # Deliberately permute self.own atom order (still all 5 atoms!) to prove P2 beta_bar[a] fix!
    perm_atoms = [3, 0, 4, 1, 2]
    cl.own = [(a, np.zeros((1,), dtype=np.complex128), (a,)) for a in perm_atoms]
    cl.v0 = jnp.zeros(fx.grid, dtype=jnp.float64)
    cl.momentum = jnp.zeros((1, 3), dtype=jnp.float64)
    cl.backward = _mock_backward
    cl.b_own, cl.c_own = fx.b_sh, fx.c_sh
    cl._b_host = cl._c_host = None
    cl._agrees = lambda *_a, **_kw: None

    orbitals = Orbitals(fx.rows_dev, None, fx.energy - fx.e_ref, 0, fx.n_b)
    pulls = _FakePulls()

    # 1. Single-group sharded fast path (n_groups == 1, ch42)
    op_sh, sl_sh, v_sh, f_sh = cl(pulls, 0, orbitals, fx.weight)

    # 2. Single-group Regime B streaming path (stream_ch42)
    with monkeypatch.context() as mp:
        mp.setattr(closure_mod, "_TABLE_RBOX_CAP_BYTES", 1)
        op_st, sl_st, v_st, f_st = cl(pulls, 0, orbitals, fx.weight)

    # 3. Multi-group path (force group=2 -> n_groups=3!)
    with monkeypatch.context() as mp:
        mp.setattr(closure_mod, "_HALF_SHARE", 1.0e-9)
        prep.device_budget = float(btf.half_pull_bytes(2, fx.n_s, fx.rank) / 1.0e-9)
        # Keep Regime A for multi-group check
        mp.setattr(closure_mod, "_TABLE_RBOX_CAP_BYTES", 1 << 30)
        op_mg, sl_mg, v_mg, f_mg = cl(pulls, 0, orbitals, fx.weight)

    # 4. Unpermuted self.own order -> must produce identical force and potential (proves P2 fix!).
    cl.own = [(a, np.zeros((1,), dtype=np.complex128), (a,)) for a in range(fx.n_at)]
    prep.device_budget = float(1 << 30)
    op_ord, sl_ord, v_ord, f_ord = cl(pulls, 0, orbitals, fx.weight)

    ref_tuple = (np.asarray(op_ord), np.asarray(sl_ord), np.asarray(v_ord), np.asarray(f_ord))
    assert float(np.max(np.abs(ref_tuple[3]))) > 1e-4
    for tag, got_tuple in (
        ("sharded_permuted_own", (np.asarray(op_sh), np.asarray(sl_sh), np.asarray(v_sh), np.asarray(f_sh))),
        ("regime_b_stream", (np.asarray(op_st), np.asarray(sl_st), np.asarray(v_st), np.asarray(f_st))),
        ("multigroup_permuted_own", (np.asarray(op_mg), np.asarray(sl_mg), np.asarray(v_mg), np.asarray(f_mg))),
    ):
        for a, b_arr in zip(got_tuple, ref_tuple, strict=True):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * scale, err_msg=tag)


# ---------------------------------------------------------------------------
# Part 5: Shared helper cleanup verification
# ---------------------------------------------------------------------------

def test_part5_shared_helpers_and_deleted_duplicates():
    """Verify Wave 4B helper consolidations and deleted dead wrappers."""
    assert btm._pack_real_pairs is wr.pack_real_pairs
    assert btm._unpack_real_pairs is wr.unpack_real_pairs
    assert not hasattr(bte, "_gather_sharded_axis0_program")
    assert not hasattr(closure_mod, "_slice0_rep_program")
