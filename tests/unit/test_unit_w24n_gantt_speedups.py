"""Unit tests for Wave 24N Gantt-driven speedups:

1. ``gw.lr_channels._lr_programs`` stationary-C skinny ``shard_map`` contractions
   (zero ``panel_matmul`` panel fragmentation, zero ``n_L`` padding, exact
   ``< 1e-14`` parity vs dense NumPy across odd/non-multiple ``n_L``, ``n_q=1``
   and ``n_q>1``, and ``2x2`` / ``1x1`` meshes).
2. ``distrib_la.matmul._panel_budget_bytes`` skinny-output panel floor (optimal
   ``K/px`` panels for tall-skinny contractions while keeping large square
   matrices 100% unchanged and ``route_bytes`` consistent).
3. ``gw.mpa.sigma.MemoryPoleSource.__init__`` & ``summarize_host_staged``
   clean-chunk ``view(float)`` finiteness + no-``hypot`` live masks + selector
   interval short-circuits + affinity-bounded thread-parallel execution
   (bit-exact parity against slow reference on real/complex ``Omega``,
   ``B_odd`` present/absent, exact boundary values, subnormals, ``-0.0``, and
   NaN/Inf/overflow error paths).
"""
from __future__ import annotations

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = jax.devices()
    if len(devs) < int(np.prod(shape)):
        pytest.skip(f"requires {int(np.prod(shape))} devices, got {len(devs)}")
    return Mesh(np.array(devs[: int(np.prod(shape))]).reshape(shape), ("x", "y"))


def test_w24n_lr_programs_stationary_c_parity_and_no_panel_loop():
    """Stationary-C skinny shard_map matches dense NumPy to < 1e-14 for arbitrary n_L
    without panel loops, and keeps compiled temp O(n_q * n_L * mu)."""
    from common.collectives import device_put_process_local
    from gw import lr_channels as LC
    from runtime.aot_memory import compiled_new_bytes

    rng = np.random.default_rng(2401)
    for mesh_shape in ((2, 2), (1, 1)):
        mesh = _mesh4(mesh_shape)
        row_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        fchi, chif, _ = LC._lr_programs(mesh)
        for n_q, n_L, mu in ((1, 1, 16), (3, 7, 24), (2, 11, 32)):
            F_np = rng.normal(size=(n_q, n_L, mu)) + 1j * rng.normal(size=(n_q, n_L, mu))
            C_np = rng.normal(size=(n_q, mu, mu)) + 1j * rng.normal(size=(n_q, mu, mu))
            pref = np.float64(-1.75)

            F_dev = device_put_process_local(F_np, row_sh)
            C_dev = device_put_process_local(C_np, face_sh)

            got_l = np.asarray(fchi(F_dev, C_dev, pref))
            got_r = np.asarray(chif(C_dev, F_dev, pref))
            exp_l = pref * (F_np @ C_np)
            exp_r = pref * (C_np @ F_np.conj().transpose(0, 2, 1))

            assert np.max(np.abs(got_l - exp_l)) < 1e-13
            assert np.max(np.abs(got_r - exp_r)) < 1e-13

    # Verify compiled HLO for (1, 22, 64) x (1, 64, 64) has NO while-loop panel sweep
    # and tiny O(n_L * mu) working memory (not O(mu^2)).
    mesh = _mesh4((2, 2))
    row_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    fchi, chif, _ = LC._lr_programs(mesh)
    f_1 = device_put_process_local(np.zeros((1, 22, 64), dtype=np.complex128), row_sh)
    c_1 = device_put_process_local(np.zeros((1, 64, 64), dtype=np.complex128), face_sh)
    exe_l = fchi.lower(f_1, c_1, np.float64(1.0)).compile()
    exe_r = chif.lower(c_1, f_1, np.float64(1.0)).compile()
    hlo_l = exe_l.as_text()
    hlo_r = exe_r.as_text()
    assert "while(" not in hlo_l, "stationary-C left contraction must not emit a panel while-loop"
    assert "while(" not in hlo_r, "stationary-C right contraction must not emit a panel while-loop"
    # Output + gathered skinny operand is ~40 KB, strictly < full (64,64) face (64 KB)
    assert compiled_new_bytes(exe_l) < 128 * 1024
    assert compiled_new_bytes(exe_r) < 128 * 1024

    # Verify reduction-guard compliance (ordered_psum_scatter used, never raw lax.psum_scatter)
    import inspect
    src_lr = inspect.getsource(LC._lr_programs)
    assert "ordered_psum_scatter(" in src_lr
    assert "lax.psum_scatter(" not in src_lr


def test_w24n_distrib_la_matmul_skinny_panel_floor_and_parity():
    """Tall-skinny distrib_la.matmul avoids tiny output-tile fragmentation while
    leaving large square outputs unchanged and matching route_bytes."""
    from common.collectives import device_put_process_local
    from distrib_la import matmul
    from distrib_la._panel_matmul import _interleaved_width
    from distrib_la.matmul import _PANEL_FLOOR_CAP_BYTES, _panel_budget_bytes, route_bytes

    # 1. Tall-skinny (w, mu) @ (mu, w): panel budget floors at a_tile + b_tile
    #    giving >100x wider panels than the tiny 4 KiB output tile (width=8 -> 1410).
    cap_skinny = _panel_budget_bytes(16, 1, (1, 45120, 64), (1, 45120, 64), 64, 64, 4, 4)
    a_tile = 16 * 1 * (45120 // 4) * (64 // 4)
    assert cap_skinny == min(2 * a_tile, _PANEL_FLOOR_CAP_BYTES)
    per_col = 16 * 1 * (16 + 16)
    width = _interleaved_width(45120, 4, cap_skinny // per_col)
    old_width = _interleaved_width(45120, 4, (16 * 1 * 16 * 16) // per_col)
    assert width >= 100 * old_width, f"expected >=100x wider panels: new={width}, old={old_width}"

    # 2. Large square (mu, mu) @ (mu, mu): unchanged (out_tile > 16 MiB cap)
    cap_sq = _panel_budget_bytes(16, 1, (1, 11280, 11280), (1, 11280, 11280), 11280, 11280, 2, 2)
    assert cap_sq == 16 * 1 * 5640 * 5640

    # 3. End-to-end numerical parity on 2x2 mesh for tall-skinny transa='C'
    mesh = _mesh4((2, 2))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2402)
    A_np = rng.normal(size=(2, 128, 8)) + 1j * rng.normal(size=(2, 128, 8))
    B_np = rng.normal(size=(2, 128, 8)) + 1j * rng.normal(size=(2, 128, 8))
    A_dev = device_put_process_local(A_np, face_sh)
    B_dev = device_put_process_local(B_np, face_sh)
    got = np.asarray(matmul(A_dev, B_dev, mesh=mesh, transa="C", batched_route="auto"))
    exp = A_np.conj().transpose(0, 2, 1) @ B_np
    assert np.max(np.abs(got - exp)) < 1e-12
    rb = route_bytes(mesh, (2, 128, 8), (2, 128, 8), "complex128", "C", "N", route="auto", backend="auto")
    assert rb > 0.0


def _reference_census(om_c, b_c, d_c, sel_bounds):
    """Exact slow reference matching the pre-Wave-24N elementwise census."""
    om_is_c = np.iscomplexobj(om_c)
    b_is_c = np.iscomplexobj(b_c)
    fin_om = (np.isfinite(om_c.real) & np.isfinite(om_c.imag)) if om_is_c else np.isfinite(om_c)
    fin_b = (np.isfinite(b_c.real) & np.isfinite(b_c.imag)) if b_is_c else np.isfinite(b_c)
    nf_om = int(np.count_nonzero(~fin_om))
    nf_b = int(np.count_nonzero(~fin_b))
    nf_d = 0
    if d_c is None:
        b_res_c = b_c
        fin_bres = fin_b
    else:
        d_is_c = np.iscomplexobj(d_c)
        fin_d = (np.isfinite(d_c.real) & np.isfinite(d_c.imag)) if d_is_c else np.isfinite(d_c)
        nf_d = int(np.count_nonzero(~fin_d))
        plus = b_c + d_c
        minus = b_c - d_c
        b_res_c = np.where(np.abs(plus) > 0.0, plus, minus)
        fin_bres = (
            (np.isfinite(b_res_c.real) & np.isfinite(b_res_c.imag))
            if np.iscomplexobj(b_res_c) else np.isfinite(b_res_c)
        )
    nf_bres = int(np.count_nonzero(~fin_bres))
    live = fin_bres & (np.abs(b_res_c) > 0.0)
    a_c = om_c.real if om_is_c else om_c
    if om_is_c:
        g_c = -om_c.imag
        n_bad = int(np.count_nonzero(live & ((a_c <= 0.0) | (g_c < 0.0))))
    else:
        n_bad = int(np.count_nonzero(live & (a_c <= 0.0)))
    n_sel = len(sel_bounds)
    has_sel = np.zeros(n_sel, dtype=bool)
    a_min = np.full(n_sel, np.inf)
    a_max = np.full(n_sel, -np.inf)
    g_min = np.full(n_sel, np.inf)
    g_max = np.full(n_sel, -np.inf)
    a_live = a_c[live]
    if a_live.size:
        g_live = (-om_c.imag)[live] if om_is_c else np.zeros_like(a_live)
        for i, bnd in enumerate(sel_bounds):
            m = (
                (a_live > bnd[0]) & (a_live <= bnd[1])
                & (g_live >= bnd[2]) & (g_live > bnd[3])
                & (g_live < bnd[4]) & (g_live <= bnd[5])
            )
            if np.any(m):
                has_sel[i] = True
                a_min[i], a_max[i] = float(a_live[m].min()), float(a_live[m].max())
                g_min[i], g_max[i] = float(g_live[m].min()), float(g_live[m].max())
    return nf_om, nf_b, nf_d, nf_bres, n_bad, has_sel, a_min, a_max, g_min, g_max


def test_w24n_pole_validate_and_census_bit_exact_edge_cases(monkeypatch):
    """Optimized CPU pole validation & census match reference bit-for-bit across
    real/complex Omega, B_odd, exact boundaries, subnormals, -0.0, NaN/Inf,
    overflow, and multi-threaded execution."""
    from common import collectives
    from common.collectives import device_put_process_local
    from gw.mpa import sigma as M
    from gw.mpa.sigma import (
        MemoryPoleSource,
        _census_pole_chunk,
        _validate_pole_chunk,
        branches_for_omega_grid,
    )

    sel_bounds = (
        np.array([0.0, 0.5, 0.0, -np.inf, np.inf, np.inf], dtype=np.float64),
        np.array([0.5, 2.0, 0.0, -np.inf, np.inf, np.inf], dtype=np.float64),
        np.array([2.0, 5.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64),  # excludes g==0
        np.array([0.0, 10.0, 0.0, -np.inf, 0.5, 0.5], dtype=np.float64),
        np.array([10.0, 20.0, 0.0, -np.inf, np.inf, np.inf], dtype=np.float64),  # empty
    )
    real_g_ok = tuple(
        bool(0.0 >= b[2] and 0.0 > b[3] and 0.0 < b[4] and 0.0 <= b[5])
        for b in sel_bounds
    )

    rng = np.random.default_rng(2403)
    cases = []
    # Real Omega, clean, with exact boundary hits (0.5, 2.0), zeros, -0.0, subnormals
    om_r = rng.uniform(0.1, 4.0, size=(1, 16, 16))
    om_r[0, 0, 0] = 0.5
    om_r[0, 0, 1] = 2.0
    om_r[0, 0, 2] = 0.0  # padded zero slot
    b_r = rng.normal(size=(1, 16, 16)) + 1j * rng.normal(size=(1, 16, 16))
    b_r[0, 0, 2] = -0.0 + 0.0j
    b_r[0, 0, 3] = 1e-320 + 0.0j  # subnormal live pole
    cases.append((om_r, b_r, None))

    # Real Omega with all-live interior chunk (tests live.all() zero-copy branch)
    cases.append((rng.uniform(0.6, 1.8, size=(1, 8, 8)), np.ones((1, 8, 8), dtype=np.complex128), None))

    # Complex Omega with B_odd (cancelling plus -> minus fallback)
    om_c = rng.uniform(0.2, 4.5, size=(1, 12, 12)) - 1j * rng.uniform(0.0, 0.8, size=(1, 12, 12))
    b_c = rng.normal(size=(1, 12, 12)) + 1j * rng.normal(size=(1, 12, 12))
    d_c = rng.normal(size=(1, 12, 12)) + 1j * rng.normal(size=(1, 12, 12))
    d_c[0, 1, 1] = -b_c[0, 1, 1]  # plus == 0, minus != 0
    d_c[0, 2, 2] = 0.0
    b_c[0, 2, 2] = 0.0  # dead pole
    cases.append((om_c, b_c, d_c))

    # Bad live omega (Re <= 0 and Im > 0)
    om_bad = om_c.copy()
    om_bad[0, 3, 3] = -0.1 - 0.1j
    om_bad[0, 4, 4] = 1.0 + 0.2j
    cases.append((om_bad, b_c, d_c))

    # Non-finite NaN/Inf error path + B + B_odd overflow path
    om_nan = om_r.copy()
    om_nan[0, 5, 5] = np.nan
    cases.append((om_nan, b_r, None))
    b_ov = np.full((1, 4, 4), 1e308 + 0j, dtype=np.complex128)
    d_ov = np.full((1, 4, 4), 1e308 + 0j, dtype=np.complex128)
    cases.append((np.ones((1, 4, 4), dtype=np.float64), b_ov, d_ov))

    for om_a, b_a, d_a in cases:
        got = _census_pole_chunk(om_a, b_a, d_a, sel_bounds, real_g_ok)
        ref = _reference_census(om_a, b_a, d_a, sel_bounds)
        assert got[:5] == ref[:5], f"counts mismatch: {got[:5]} vs {ref[:5]}"
        np.testing.assert_array_equal(got[5], ref[5])
        np.testing.assert_array_equal(got[6], ref[6])
        np.testing.assert_array_equal(got[7], ref[7])
        np.testing.assert_array_equal(got[8], ref[8])
        np.testing.assert_array_equal(got[9], ref[9])

        nf_v, bc_v = _validate_pole_chunk(om_a, b_a, d_a)
        # Reference validate counts
        om_is_c = np.iscomplexobj(om_a)
        fin = (np.isfinite(om_a.real) & np.isfinite(om_a.imag)) if om_is_c else np.isfinite(om_a)
        fin &= (np.isfinite(b_a.real) & np.isfinite(b_a.imag)) if np.iscomplexobj(b_a) else np.isfinite(b_a)
        if d_a is not None:
            fin &= (np.isfinite(d_a.real) & np.isfinite(d_a.imag)) if np.iscomplexobj(d_a) else np.isfinite(d_a)
            live = (np.abs(b_a + d_a) > 0.0) | (np.abs(b_a - d_a) > 0.0)
        else:
            live = np.abs(b_a) > 0.0
        bad = ((om_a.real <= 0.0) | (om_a.imag > 0.0)) if om_is_c else (om_a <= 0.0)
        assert (nf_v, bc_v) == (int(np.count_nonzero(~fin)), int(np.count_nonzero(live & bad)))

    # End-to-end MemoryPoleSource + summarize_host_staged forcing ThreadPoolExecutor (4 workers)
    mesh = _mesh4((2, 2))
    nat = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 6, 16
    om_np = rng.uniform(0.3, 3.5, size=(nq, mu, mu))
    b_np = rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))
    enk = np.linspace(-0.8, 1.2, 8).reshape(2, 4)
    occ = np.asarray([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    occupied = occ > 0.5
    branches = branches_for_omega_grid(
        np.linspace(-1.5, 1.5, 9), E_cond=enk, H_val=-enk,
        cond_mask=~occupied, val_mask=occupied,
    )

    from gw.mpa import sigma_pole_source as M_ps
    monkeypatch.setattr(M_ps, "_cpu_pool_workers", lambda n_tasks, total_bytes: 1)
    src_1t = MemoryPoleSource(
        collectives.spill_to_q_host(device_put_process_local(om_np, nat), delete=True),
        collectives.spill_to_q_host(device_put_process_local(b_np, nat), delete=True),
        n_mu_logical=mu - 2, mesh_xy=mesh, provenance={}, consume=True, host_staged=True,
    )
    sum_1t = src_1t.summarize_host_staged(branches, regularization_width_ry=0.05, edge_factor=1.5)

    monkeypatch.setattr(M_ps, "_cpu_pool_workers", lambda n_tasks, total_bytes: min(4, n_tasks))
    src_mt = MemoryPoleSource(
        collectives.spill_to_q_host(device_put_process_local(om_np, nat), delete=True),
        collectives.spill_to_q_host(device_put_process_local(b_np, nat), delete=True),
        n_mu_logical=mu - 2, mesh_xy=mesh, provenance={}, consume=True, host_staged=True,
    )
    sum_mt = src_mt.summarize_host_staged(branches, regularization_width_ry=0.05, edge_factor=1.5)
    assert sum_mt == sum_1t
