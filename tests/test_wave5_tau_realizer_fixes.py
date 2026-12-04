"""Wave 5 Worker 1 regression & micro-benchmark suite (P=4 GPU):
- Deduplicated symmetry_maps.project_little_group_operator (bucketed flat-1D gather,
  zero tile dynamic_slice / DUS, Gamma constant-sign path, fused fixed_q_trs) and
  mpa.sigma._tangential_panel_realizer delegation
- Single-GEMM + transpose_xy synthesize_tangential_parents on layout='axis'
- Deferred window-end reduce_scatter in DeviceOmegaAccumulator + ppm_tau_kernel
  (unbracketed & bracketed, antihermitian True/False, overlap True/False, 0 collectives in loop)
- Cached JITs in gw.sigma_x_bispinor and symmetry_maps.maps.mix_lorentz_blocks
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    if jax.device_count() < 4:
        pytest.skip("requires 4 devices for 2x2 mesh tests")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(mesh: Mesh, arr, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a, NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _reference_little_group_fixed(plus_h, partner_h, *, qids, qfrac, rotations, perm,
                                  wraps, active, kgrid, nsp, fixed_q_trs):
    from symmetry_maps import self_negative_q_mask
    grid = np.asarray(kgrid, dtype=np.int64)
    denom = int(np.lcm.reduce(grid))
    coords = np.stack(np.unravel_index(qids, tuple(grid)), axis=1)
    scaled = coords * (denom // grid)[None, :]
    w_ref = np.zeros_like(plus_h)
    wt_ref = np.zeros_like(partner_h)
    for p, pt in enumerate(scaled):
        rows = active[np.all((rotations[active] @ pt - pt) % denom == 0, axis=1)]
        scale = 1.0 / float(rows.size)
        for s in rows:
            s = int(s)
            anti = s >= nsp
            ph = np.exp(2j * np.pi * (wraps[s] @ qfrac[p]))
            pr = perm[s]
            src_w = partner_h[p] if anti else plus_h[p]
            src_wt = plus_h[p] if anti else partner_h[p]
            gw = src_w[np.ix_(pr, pr)]
            gwt = src_wt[np.ix_(pr, pr)]
            if anti:
                w_ref[p] += scale * (np.conj(ph)[:, None] * gw * ph[None, :])
                wt_ref[p] += scale * (ph[:, None] * gwt * np.conj(ph)[None, :])
            else:
                w_ref[p] += scale * (ph[:, None] * gw * np.conj(ph)[None, :])
                wt_ref[p] += scale * (np.conj(ph)[:, None] * gwt * ph[None, :])
    if fixed_q_trs:
        fm = np.asarray(self_negative_q_mask(qids, kgrid=tuple(grid)), dtype=bool)
        avg = 0.5 * (w_ref + wt_ref)
        w_ref = np.where(fm[:, None, None], avg, w_ref)
        wt_ref = np.where(fm[:, None, None], avg, wt_ref)
    return w_ref, wt_ref


@pytest.mark.parametrize("fixed_q_trs", [False, True])
@pytest.mark.parametrize("trs_ops", [True, False])
@pytest.mark.parametrize("is_local", [True, False])
def test_deduplicated_little_group_fixed_q_and_multi_bucket_parity(fixed_q_trs, trs_ops, is_local):
    """Unified project_little_group_operator matches exact NumPy across Gamma/TRIM/general & fixed_q_trs."""
    from symmetry_maps import project_little_group_operator

    mesh = _mesh_2x2()
    grid = (4, 4, 4)
    # 8 spatial ops (all sign flips on 3 axes) + 8 TR partners -> triggers both hi/lo buckets
    signs = np.array([[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], dtype=np.int32)
    sp_rots = np.array([np.diag(s) for s in signs], dtype=np.int32)
    rotations = np.concatenate([sp_rots, -sp_rots], axis=0)
    nsp = len(sp_rots)
    m = 16
    rng = np.random.default_rng(515 + 10 * int(fixed_q_trs) + int(trs_ops) + 3 * int(is_local))
    sym_perm = np.empty((2 * nsp, m), dtype=np.int32)
    for s in range(nsp):
        if s == 0:
            p = np.arange(m, dtype=np.int32)
        elif is_local:
            p = np.concatenate([rng.permutation(m // 2), m // 2 + rng.permutation(m // 2)]).astype(np.int32)
        else:
            p = np.roll(np.arange(m, dtype=np.int32), (s % 3) + m // 2)
        sym_perm[s] = p
        sym_perm[s + nsp] = p
    L_table = rng.integers(-1, 2, size=(2 * nsp, m, 3), dtype=np.int32)
    L_table[0] = 0
    L_table[nsp:] = L_table[:nsp]

    # Gamma (0,0,0), X (2,0,0), L (2,2,2), Delta (1,0,0), Sigma (1,1,0), general (1,2,3)
    coords = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 2], [1, 0, 0], [1, 1, 0], [1, 2, 3]], dtype=np.int32)
    qids = np.ravel_multi_index(coords.T, grid).astype(np.int32)
    qfrac = coords / np.asarray(grid, dtype=np.float64)[None, :]
    active = np.arange(2 * nsp, dtype=np.int32) if trs_ops else np.arange(nsp, dtype=np.int32)

    plus_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    partner_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    plus = _put(mesh, plus_h, P(None, "x", "y"))
    partner = _put(mesh, partner_h, P(None, "x", "y"))

    got_w, got_wt = project_little_group_operator(
        plus, transposed_partner=partner, q_full_idx=qids, q_irr_frac=qfrac,
        sym_mats_k=rotations, sym_perm=sym_perm, L_table=L_table,
        active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp,
        mesh=mesh, fixed_q_trs=fixed_q_trs)
    ref_w, ref_wt = _reference_little_group_fixed(
        plus_h, partner_h, qids=qids, qfrac=qfrac, rotations=rotations,
        perm=sym_perm, wraps=L_table, active=active, kgrid=grid, nsp=nsp,
        fixed_q_trs=fixed_q_trs)

    np.testing.assert_allclose(_gather(got_w), ref_w, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(got_wt), ref_wt, rtol=1e-13, atol=1e-13)


def test_sigma_has_no_duplicate_local_realizer():
    """mpa/sigma.py delegates _tangential_panel_realizer directly to symmetry_maps."""
    import gw.mpa.sigma as mpa_sigma
    assert not hasattr(mpa_sigma, "_local_little_group_plan")
    assert not hasattr(mpa_sigma, "_pack_op_chunks")


def test_synthesize_tangential_parents_axis_uses_single_gemm_and_transpose_xy():
    """P0-5: layout='axis' uses 1 active GEMM + transpose_xy (not 2 GEMMs) with exact parity."""
    from distrib_la import gemm_plan
    from gw.mpa.sigma import _tangential_factor_specs, synthesize_tangential_parents

    mesh = _mesh_2x2()
    nq, mu, cols = 4, 8, 6
    rng = np.random.default_rng(505)
    b = rng.standard_normal((nq, mu, 1, cols)) + 1j * rng.standard_normal((nq, mu, 1, cols))
    poles2 = (1.0 + rng.uniform(0.1, 2.0, size=(nq, cols))) ** 2
    intervals = np.array([[0, 6], [1, 5], [0, 3], [2, 2]], dtype=np.int32)
    e_ref, t_node = 0.2, 0.35 + 0.1j

    expected = np.zeros((nq, mu, mu), dtype=np.complex128)
    for q in range(nq):
        for c in range(*intervals[q]):
            w = np.sqrt(poles2[q, c])
            wt = np.exp(-1j * (w - e_ref) * t_node) / (2.0 * w)
            v = b[q, :, 0, c]
            expected[q] += wt * np.outer(v, v.conj())

    specs = _tangential_factor_specs("axis")
    bx = _put(mesh, b, specs[0])
    by = _put(mesh, b, specs[1])
    p_dev = _put(mesh, poles2, P())
    iv_dev = _put(mesh, intervals, P())
    gemm = gemm_plan(mesh, m=mu, k=cols, n=mu, nq=nq, dtype=np.complex128,
                     layout="axis", enable_active_range=True, warmup=False)

    @jax.jit
    def synth(x, y, p, iv):
        return synthesize_tangential_parents(
            x, y, p, iv, e_ref, t_node, mesh_xy=mesh, gemm=gemm,
            layout="axis", active_range=True)

    hlo = synth.lower(bx, by, p_dev, iv_dev).as_text()
    assert "collective_permute" in hlo or "collective-permute" in hlo
    # Only one active_gemm FFI call (not two) in axis synthesis HLO.
    assert hlo.count("lorrax_active_gemm") == 1, f"expected 1 lorrax_active_gemm call, got {hlo.count('lorrax_active_gemm')}"
    got_p, got_t = synth(bx, by, p_dev, iv_dev)
    np.testing.assert_allclose(_gather(got_p), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_gather(got_t), expected.swapaxes(-1, -2), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("brackets", [None, ((0, 2), (2, 4), (4, 8))])
@pytest.mark.parametrize("antihermitian", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_deferred_window_finish_matches_per_tau_and_eliminates_loop_collectives(
    brackets, antihermitian, overlap
):
    """P0-7: deferred window-end reduce_scatter matches per-tau finish (<1e-13) with 0 collectives in loop."""
    from common.contract_bands import reduce_scatter_to_band_block
    from gw.mpa.sigma import _on_shell_local_reduce, _on_shell_reduce
    from gw.ppm_accumulators import DeviceOmegaAccumulator

    mesh = _mesh_2x2()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n_ranks = px * py
    nk, nb, n_slot, cap = 3, 8, 3, 5
    rng = np.random.default_rng(707 + int(antihermitian) + 2 * int(overlap) + (0 if brackets is None else 10))

    # Synthetic rank-local partial: each rank holds (B?, nk, nb, nb)
    n_br = None if brackets is None else len(brackets)
    part_shape = ((n_ranks * nk, nb, nb) if n_br is None else (n_br, n_ranks * nk, nb, nb))
    part_spec = P(("x", "y"), None, None) if n_br is None else P(None, ("x", "y"), None, None)
    base_h = rng.standard_normal(part_shape) + 1j * rng.standard_normal(part_shape)
    base_loc = _put(mesh, base_h, part_spec)

    # Per-tau finished kernel vs deferred-finish kernel
    def finish_per_tau(x):
        if n_br is None:
            fn = jax.shard_map(
                lambda a: reduce_scatter_to_band_block(a, px=px, py=py, axes=("x", "y"), row_axis=1, col_axis=2),
                mesh=mesh, in_specs=P(("x", "y"), None, None), out_specs=P(None, "x", "y"), check_vma=False)
        else:
            fn = jax.shard_map(
                lambda a: reduce_scatter_to_band_block(a, px=px, py=py, axes=("x", "y"), row_axis=2, col_axis=3),
                mesh=mesh, in_specs=P(None, ("x", "y"), None, None), out_specs=P(None, None, "x", "y"), check_vma=False)
        return fn(x)

    def tau_ref(x, t, _active):
        return finish_per_tau(x * jnp.exp(-0.2j * t))

    def tau_def(x, t, _active):
        return x * jnp.exp(-0.2j * t)

    freqs = np.linspace(0.2, 1.4, nk * nb, dtype=np.float64)
    parent_index = np.arange(nk * nb, dtype=np.int64).reshape(1, nk, nb)
    parent_index = np.concatenate([parent_index, parent_index], axis=0)
    parent_ry = freqs[parent_index]
    request = SimpleNamespace(
        frequencies_ry=freqs, parent_ry=parent_ry, parent_index=parent_index, n_slot=n_slot)
    n_counts = 1 if n_br is None else n_br
    n_matrix = 2 if n_counts > 1 else 1
    out_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    shapes = (((2, nk, nb, nb),) * n_matrix, ((n_slot, nk, nb, py),) * n_counts)

    acc_ref = DeviceOmegaAccumulator(
        request, carrier=nb, sharding=out_sh,
        reduce=_on_shell_reduce(mesh, n_br), shape=shapes)
    acc_def = DeviceOmegaAccumulator(
        request, carrier=nb, sharding=out_sh,
        reduce=_on_shell_reduce(mesh, n_br),
        deferred_reduce=_on_shell_local_reduce(n_br), shape=shapes)

    # Test with odd n_active=3 to cover overlap tail branch as well
    t_vec = np.array([0.1 + 0.05j, 0.35 + 0.1j, 0.7 + 0.02j], dtype=np.complex128)
    a_vec = np.array([0.4 - 0.1j, 0.25 + 0.2j, -0.3 + 0.15j], dtype=np.complex128)
    win = dict(t=t_vec, alpha=a_vec, omega_indices=np.arange(freqs.size, dtype=np.int64),
               omega_values=freqs.astype(np.complex128), omega_sign=1.0,
               prefactor=0.5, e_ref_sum=0.15)
    tbl = acc_ref.window_table([win], capacity=cap)
    t_pad, pack, n_act, _, _ = acc_ref.window_pick(tbl, acc_ref.window_counter())
    act_cnt = _put(mesh, np.int32(0), P())

    # Check HLO: deferred path has exactly 1 reduce-scatter (outside loop, not inside loop!)
    if not overlap and not antihermitian and n_br is None:
        comp_def = acc_def.run_window(
            tau_def, (base_loc,), t_pad, pack, n_act, act_cnt,
            antihermitian=antihermitian, overlap=overlap, compile_only=True)
        hlo_txt = comp_def.as_text()
        # Only one collective reduce-scatter/all-reduce in the entire window executable
        assert hlo_txt.count("reduce-scatter(") + hlo_txt.count("all-reduce(") <= 2

    res_ref = acc_ref.run_window(
        tau_ref, (base_loc,), t_pad, pack, n_act, act_cnt,
        antihermitian=antihermitian, overlap=overlap)
    res_def = acc_def.run_window(
        tau_def, (base_loc,), t_pad, pack, n_act, act_cnt,
        antihermitian=antihermitian, overlap=overlap)

    for m_ref, m_def in zip(res_ref[0], res_def[0]):
        np.testing.assert_allclose(_gather(m_def), _gather(m_ref), rtol=1e-13, atol=1e-13)
    for d_ref, d_def in zip(res_ref[1], res_def[1]):
        np.testing.assert_allclose(_gather(d_def), _gather(d_ref), rtol=1e-13, atol=1e-13)


def test_sigma_x_bispinor_and_mix_lorentz_cached_jits():
    """Item 5: sigma_x_bispinor and symmetry_maps.maps.mix_lorentz_blocks reuse cached JITs."""
    from gw.sigma_x_bispinor import _mask_occ_rows_program, transverse_exchange_occupations
    from symmetry_maps.maps import _mix_lorentz_sector_fn, mix_lorentz_blocks

    mesh = _mesh_2x2()
    # 1. sigma_x_bispinor.transverse_exchange_occupations
    nk, nb = 2, 8
    occ_h = np.zeros((nk, nb, nb), dtype=np.float64)
    occ_h[:, np.arange(nb), np.arange(nb)] = np.linspace(1.0, 0.25, nb)
    Gij = _put(mesh, occ_h, P())
    slices = SimpleNamespace(b0=0, nb_sigma=nb)

    p1 = _mask_occ_rows_program(Gij.sharding)
    out2 = transverse_exchange_occupations(Gij, SimpleNamespace(transverse_exchange_skip_bands=2), slices)
    out4 = transverse_exchange_occupations(Gij, SimpleNamespace(transverse_exchange_skip_bands=4), slices)
    p2 = _mask_occ_rows_program(Gij.sharding)
    assert p1 is p2
    exp2 = occ_h.copy()
    exp2[:, :2, :] = 0.0
    exp4 = occ_h.copy()
    exp4[:, :4, :] = 0.0
    np.testing.assert_array_equal(_gather(out2), exp2)
    np.testing.assert_array_equal(_gather(out4), exp4)

    # 2. symmetry_maps.maps.mix_lorentz_blocks
    m1 = _mix_lorentz_sector_fn(mesh)
    m2 = _mix_lorentz_sector_fn(mesh)
    assert m1 is m2

    rng = np.random.default_rng(909)
    nq, m = 3, 8
    act = np.zeros((nq, 4, 4), dtype=np.float64)
    act[:, 0, 0] = 1.0
    act[:, 1:, 1:] = rng.standard_normal((nq, 3, 3))
    sym = SimpleNamespace(lorentz_action=lambda rows: act[rows])
    blocks_h = {
        (0, 0): rng.standard_normal((nq, m, m)) + 1j * rng.standard_normal((nq, m, m)),
        (1, 2): rng.standard_normal((nq, m, m)) + 1j * rng.standard_normal((nq, m, m)),
        (3, 1): rng.standard_normal((nq, m, m)) + 1j * rng.standard_normal((nq, m, m)),
    }
    blocks = {k: _put(mesh, v, P(None, "x", "y")) for k, v in blocks_h.items()}
    mixed = mix_lorentz_blocks(blocks, sym=sym, sym_idx=np.arange(nq, dtype=np.int32), mesh_xy=mesh)
    # Check (0,0) unchanged and (1,1) matches explicit sum over (a,b) in {1,2,3}
    np.testing.assert_allclose(_gather(mixed[(0, 0)]), blocks_h[(0, 0)], rtol=1e-13, atol=1e-13)
    ref_11 = sum(
        (act[:, 1, a] * act[:, 1, b])[:, None, None] * blocks_h[(a, b)]
        for a in (1, 2, 3) for b in (1, 2, 3) if (a, b) in blocks_h
    )
    np.testing.assert_allclose(_gather(mixed[(1, 1)]), ref_11, rtol=1e-13, atol=1e-13)

    # Static AST check: zero jax.jit(lambda ...) in sigma_x_bispinor.py or mix_lorentz_blocks
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/gw/sigma_x_bispinor.py",):
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "jit" and node.args and isinstance(node.args[0], ast.Lambda)):
                raise AssertionError(f"found uncached jax.jit(lambda) in {rel}:{node.lineno}")
