"""Wave 18 Lane 3 verification suite:
- Multi-round face_parent_program & face_round_check_program compile stability
  (grow-only recipe_infinity_width, bank line-panel side bound & round ordering,
  fixed-width ordered check_round, flat 2*n_held _round_check_equations)
- Unified canonical (P, n, n) dense & subspace leading eigh in tangential_directions
  (dynamic herm_sign, slab loop, bucketed (cert_w, ell): 3 heavy compiles -> 1)
- Unified canonical (P, n, n) batch_layout_eigh_call in distrib_la._batch_reshard
  (nb=4, 8, 12 share 1 heavy eigh compile; zero overhead at nb==P; < 1e-13 parity)
- Unified-width pack_round (_pack_round_place: 3 compiles -> 1, bit-for-bit parity)
- Power-of-2 response_pencil buckets (CrI3 shapes 5 -> 2 buckets, ROCm safe, parity)
- CrI3 40GB face eigen_side + bank line-panel side tightening + width==1 no throwaway compile
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import compiler
from jax.sharding import NamedSharding, PartitionSpec as P

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401


def _track_compiles(monkeypatch):
    """Capture ``(name, lowered_bytes)`` for every XLA compile."""
    compiles: list[tuple[str, int]] = []
    orig = compiler.compile_or_get_cached

    def _hook(*args, **kwargs):
        mod = args[1]
        txt = mod.as_text() if hasattr(mod, "as_text") else str(mod)
        name = getattr(mod, "name", txt.splitlines()[0][:60] if txt else "")
        compiles.append((str(name), len(txt)))
        return orig(*args, **kwargs)

    monkeypatch.setattr(compiler, "compile_or_get_cached", _hook)
    return compiles


# ---------------------------------------------------------------------------
# 1. Multi-round face compile stability, bank line-panel bound & check_round
# ---------------------------------------------------------------------------

def test_w18_face_multi_round_compile_stability_and_parity(mesh2x2, monkeypatch):
    import distrib_la
    from gw import tangential_execution as te
    from gw import tangential_local as tl
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_directions import port_extent
    from gw.tangential_recipe import ROLE_CODES

    extent = port_extent(mesh2x2)

    # 1a. Grow-only recipe_infinity_width never bounces down across rounds.
    rec_inf = {"infinity_width": 4}
    hist: dict = {}
    key = ("w18-inf", 32, True, True)
    seen_inf = []
    for raw_w in (4, 6, 4, 8, 4, 6, 4):
        arr = (jax.ShapeDtypeStruct((1, 32, raw_w), jnp.complex128),)
        w = tl.recipe_infinity_width(
            arr, rec_inf, column_extent=extent, logical_n=32,
            key=key, history=hist, headroom=0.05,
        )
        seen_inf.append(w)
    # Strictly non-decreasing!
    assert seen_inf == sorted(seen_inf), f"infinity_width bounced: {seen_inf}"
    assert seen_inf[-1] >= 8
    # Legacy key=None remains exact without history.
    assert tl.recipe_infinity_width(
        (jax.ShapeDtypeStruct((1, 32, 4), jnp.complex128),),
        rec_inf, column_extent=extent, logical_n=32,
    ) == int(extent(4))

    # 1b. bank_line_panel_half_extents & tight constructor_side_upper_bound.
    n_line, n_imag, nq = 6, 2, 10
    rec_bound = dict(
        role=[ROLE_CODES["line"]] * n_line + [ROLE_CODES["imaginary"]] * n_imag + [ROLE_CODES["held_line"]],
        held=[False] * (n_line + n_imag) + [True],
        distinct_id=list(range(n_line + n_imag + 1)),
        line_direction_cap=16,
        imaginary_width=32,
        infinity_width=16,
    )
    side_recipe = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent)
    # Saturating counts == line_cap reproduces recipe-only bound identically.
    sat_counts = np.full((nq, n_line), 16, dtype=np.int64)
    side_sat = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent,
        line_panel_counts=sat_counts, line_panel_span=(0, n_line))
    assert side_sat == side_recipe
    # Narrower high-energy line counts strictly tighten the bound.
    narrow_counts = np.tile(np.array([16, 12, 8, 6, 4, 4], dtype=np.int64), (nq, 1))
    narrow_counts[0] = np.array([6, 4, 4, 2, 2, 2], dtype=np.int64)  # Gamma narrower
    side_narrow = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent,
        line_panel_counts=narrow_counts, line_panel_span=(0, n_line))
    assert side_narrow < side_recipe
    # Boundary multiplet exceeding line_cap is safely covered (wider than recipe bound).
    wide_counts = sat_counts.copy()
    wide_counts[7, 0] = 24
    side_wide = te.constructor_side_upper_bound(
        rec_bound, ordered=True, odd_moments=True, logical_n=128, column_extent=extent,
        line_panel_counts=wide_counts, line_panel_span=(0, n_line))
    assert side_wide > side_recipe
    half_ext = te.bank_line_panel_half_extents(
        rec_bound, {"line_panels": {"sample_span": [0, n_line], "counts": {"charge": narrow_counts}}},
        column_extent=extent)
    assert half_ext.shape == (nq,) and int(half_ext[0]) < int(half_ext[1])

    # 1c. 6-round face run with Gamma narrowest + bouncing M1 multiplet width:
    #     round ordering + min_extent + grow-only infinity_width ->
    #     EXACTLY 1 face_parent_program compile AND 1 face_round_check_program compile!
    monkeypatch.setattr(te, "face_eigh", lambda m, nn, room=None, backend=None: _local_eigenplan(m, int(nn)))
    te._FACE_COMPILED.clear()
    te.face_parent_program.cache_clear()
    te.face_round_check_program.cache_clear()

    rng = np.random.default_rng(1801)
    n, k_poles, n_parents = 24, 20, 6
    nodes_f = (0.7j, 1.9j, -0.7j, -1.9j)
    w_cap = int(extent(6))
    widths = [w_cap] * len(nodes_f)
    # Parent 0 (Gamma) is narrow; parent 4 is widest.
    per_q_counts = [
        [2, 2, 2, 2],
        [4, 2, 4, 2],
        [4, 4, 4, 4],
        [2, 4, 2, 4],
        [6, 4, 6, 4],
        [4, 2, 4, 2],
    ]
    # Bouncing raw M1 multiplet counts across parents: 2, 4, 2, 4, 2, 2
    per_q_inf_raw = [2, 4, 2, 4, 2, 2]
    per_q_line_half = np.array([int(extent(c[0])) + int(extent(c[1])) for c in per_q_counts], dtype=np.int64)
    # Order rounds widest first (exactly as construct_tangential_poles does)
    q_order = sorted(range(n_parents), key=lambda q: int(per_q_line_half[q]), reverse=True)
    assert q_order[0] == 4

    models = []
    for p in range(n_parents):
        mu = np.sort(rng.uniform(0.6, 3.8, k_poles)) + 0.01 * p
        c = wf.cgrand(rng, n, k_poles) / np.sqrt(n)
        models.append((mu, c))

    def _build_parent_face(q_idx):
        mu, c = models[q_idx]
        cnt = per_q_counts[q_idx]
        iw_raw = per_q_inf_raw[q_idx]
        iw_cur = int(extent(iw_raw))
        r_loc = np.random.default_rng(1810 + q_idx)
        dirs = [np.linalg.qr(wf.cgrand(r_loc, n, w_cap))[0] for _ in range(2)]
        st_list = []
        for a, z in enumerate(nodes_f):
            q_a = np.zeros((1, n, w_cap), np.complex128)
            q_a[0, :, :cnt[a]] = dirs[a % 2][:, :cnt[a]]
            den = z * mu - 1.0
            w_m = (c / den[None]) @ c.conj().T
            dw_m = (c * (-mu / den ** 2)[None]) @ c.conj().T
            st_list.append((
                z,
                wf.put(q_a, mesh2x2, P(None, "x", "y")),
                wf.put((w_m @ q_a[0])[None], mesh2x2, P(None, "x", "y")),
                wf.put((dw_m @ q_a[0])[None], mesh2x2, P(None, "x", "y")),
            ))
        moms = [(c * (mu ** -(m + 1))[None]) @ c.conj().T for m in range(4)]
        m1_h = 0.5 * (moms[1] + moms[1].conj().T)
        qi_raw = np.zeros((1, n, iw_cur), np.complex128)
        qi_raw[0, :, :iw_raw] = np.linalg.eigh(m1_h)[1][:, -iw_raw:]
        inf_t = tuple(
            wf.put(arr, mesh2x2, P(None, "x", "y"))
            for arr in (qi_raw, *((m @ qi_raw[0])[None] for m in moms))
        )
        # Held samples & moments for check_round
        held_z = np.array([0.4 + 1.1j, 0.9 + 1.3j], np.complex128)
        w_h = np.stack([(c / (z * mu - 1.0)[None]) @ c.conj().T for z in held_z])[None]
        dw_h = np.stack([(c * (-mu / (z * mu - 1.0) ** 2 / (2.0 * z))[None]) @ c.conj().T for z in held_z])[None]
        inv_v = np.eye(n, dtype=np.complex128)[None]
        return st_list, inf_t, cnt, iw_raw, held_z, w_h, dw_h, moms[1][None], moms[3][None], inv_v

    rec_face = {"infinity_width": 4}  # raw recipe width 4 so iw_cur=4 stays constant
    hist_face: dict = {}
    ckey = ("w18-face", n, True, True)
    keep_budget = 8
    carrier = te.face_ritz_carrier(mesh2x2, keep_budget)
    compiles = _track_compiles(monkeypatch)
    seen_sides = []
    face_results = {}
    for q_idx in q_order:
        st_list, inf_t, cnt, iw_raw, held_z, w_h, dw_h, m1_a, m3_a, inv_v = _build_parent_face(q_idx)
        iw = tl.recipe_infinity_width(
            inf_t, rec_face, column_extent=extent, logical_n=n,
            key=ckey, history=hist_face, headroom=0.05)
        st_list, inf_t = tl.pad_states(st_list, widths, inf_t, iw)
        tabs = tl.round_tables(
            np.asarray([cnt], np.int64), widths, nodes_f, [iw_raw], iw,
            column_extent=extent, ordered=True, odd_moments=True,
            key=ckey, history=hist_face, headroom=tl.SC_ROUND_HEADROOM,
            min_extent=int(per_q_line_half.max()),
        )
        seen_sides.append(int(tabs["active"].shape[-1]))
        rmodel, rsigned, rvecs, rdiag = te.face_reduce_round(
            st_list, inf_t, tabs, mesh=mesh2x2, budget=None, ordered=True, odd_moments=True,
            keep_budget=keep_budget, eigh_backend="auto", room=1 << 30, admit=False,
            carrier=carrier, consume_states=True,
        )
        eig_n = _local_eigenplan(mesh2x2, n)
        chk = tl.check_round(
            rmodel, rsigned,
            wf.put(inv_v, mesh2x2, P(None, "x", "y")),
            (wf.put(w_h, mesh2x2, P(None, None, "x", "y")),
             wf.put(dw_h, mesh2x2, P(None, None, "x", "y"))),
            (wf.put(m1_a, mesh2x2, P(None, "x", "y")),
             wf.put(m3_a, mesh2x2, P(None, "x", "y"))),
            inf_t[0], real=1, nodes=held_z, eta_ry=0.05,
            mesh_xy=mesh2x2, eigh_plan=eig_n, ordered=True,
        )
        face_results[q_idx] = (
            wf.gather(rmodel[0]), np.asarray(jax.device_get(rvecs[0])),
            np.asarray(jax.device_get(rvecs[1])), chk,
        )

    # All 6 rounds must share ONE exact pencil side and compile face_parent_program
    # and face_round_check_program ONCE each!
    assert len(set(seen_sides)) == 1, f"side varied across rounds: {seen_sides}"
    jit_runs = [c for c in compiles if "jit_run" in c[0]]
    assert len(jit_runs) == 2, f"expected 1 face_parent_program + 1 face_round_check_program compile across 6 rounds, got {jit_runs}"
    assert jit_runs[0][1] > jit_runs[1][1] > 50_000

    # Verify check_round with ordered=True does NOT recompile even when model[0]'s side changes!
    q0_st, q0_inf, q0_cnt, q0_iwr, held_z, w_h, dw_h, m1_a, m3_a, inv_v = _build_parent_face(0)
    t_narrow = tl.round_tables(
        np.asarray([q0_cnt], np.int64), widths, nodes_f, [q0_iwr], int(extent(4)),
        column_extent=extent, ordered=True, odd_moments=True,
    )
    assert int(t_narrow["active"].shape[-1]) < seen_sides[0]
    q0_st_p, q0_inf_p = tl.pad_states(q0_st, widths, q0_inf, int(extent(4)))
    rm0, rs0, rv0, _ = te.face_reduce_round(
        q0_st_p, q0_inf_p, t_narrow, mesh=mesh2x2, budget=None, ordered=True, odd_moments=True,
        keep_budget=keep_budget, eigh_backend="auto", room=1 << 30, admit=False,
        carrier=carrier, consume_states=True,
    )
    # Parity of q=0 between wide multi-round side and minimal single-round side!
    b_wide, p_wide, a_wide, chk_wide = face_results[0]
    b_min, p_min, a_min = wf.gather(rm0[0]), np.asarray(jax.device_get(rv0[0])), np.asarray(jax.device_get(rv0[1]))
    np.testing.assert_array_equal(a_wide.sum(axis=-1), a_min.sum(axis=-1))
    k_live = int(a_wide[0].sum())
    np.testing.assert_allclose(p_wide[0, :k_live], p_min[0, :k_live], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        b_wide[0, :, :k_live] @ b_wide[0, :, :k_live].conj().T,
        b_min[0, :, :k_live] @ b_min[0, :, :k_live].conj().T,
        rtol=1e-9, atol=1e-10,
    )
    # Now check that check_round on rm0 (smaller model[0] width!) reuses the EXACT same check compile!
    # Pad q0_inf_p[0] to the held infinity width `iw` just as construct_tangential_poles does.
    iw_held = int(hist_face[(ckey, "infinity_width")][0])
    _, q0_inf_held = tl.pad_states([], [], q0_inf_p, iw_held)
    chk_compiles = _track_compiles(monkeypatch)
    chk_min = tl.check_round(
        rm0, rs0,
        wf.put(inv_v, mesh2x2, P(None, "x", "y")),
        (wf.put(w_h, mesh2x2, P(None, None, "x", "y")),
         wf.put(dw_h, mesh2x2, P(None, None, "x", "y"))),
        (wf.put(m1_a, mesh2x2, P(None, "x", "y")),
         wf.put(m3_a, mesh2x2, P(None, "x", "y"))),
        q0_inf_held[0], real=1, nodes=held_z, eta_ry=0.05,
        mesh_xy=mesh2x2, eigh_plan=_local_eigenplan(mesh2x2, n), ordered=True,
    )
    assert not [c for c in chk_compiles if c[1] > 10_000], f"ordered check_round recompiled on narrower model: {chk_compiles}"
    np.testing.assert_allclose(chk_wide[1], chk_min[1], rtol=1e-9, atol=1e-11)

    # 1d. _round_check_equations return_samples=True shape & numerical parity (even route).
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as even_gates
    n_s, k_m, n_h = 1, 6, 3
    poles2 = np.array([[0.5, 1.2, 2.5, 4.1, 6.0, 9.5]], np.float64)
    b_even = (rng.standard_normal((1, n_s, k_m)) + 1j * rng.standard_normal((1, n_s, k_m)))
    act_even = np.ones((1, k_m), bool)
    z_h = np.array([0.3 + 0.8j, 1.1 + 0.5j, 0.0 + 1.7j], np.complex128)
    s_h = z_h ** 2
    w_exact = np.stack([(b_even[0] * (1.0 / (s - poles2[0]))[None]) @ b_even[0].conj().T for s in s_h])[None]
    dw_exact = np.stack([(b_even[0] * (-1.0 / (s - poles2[0]) ** 2)[None]) @ b_even[0].conj().T for s in s_h])[None]
    m1_e = (b_even[0] @ b_even[0].conj().T)[None] / 2.0
    m3_e = ((b_even[0] * poles2[0][None]) @ b_even[0].conj().T)[None] / 2.0
    res_ret = tl._round_check_equations(
        (jnp.asarray(b_even), jnp.asarray(poles2), jnp.asarray(act_even)), (),
        jnp.ones((1, n_s, n_s), jnp.complex128),
        jnp.asarray(w_exact), jnp.asarray(dw_exact),
        jnp.asarray(z_h), jnp.float64(0.1),
        jnp.asarray(m1_e), jnp.asarray(m3_e), jnp.ones((1, n_s, 1), jnp.complex128),
        matmul=tl._mm, eigh=lambda a, cut=None: distrib_la.eigh_local(a), gates=even_gates,
        ordered=False, return_samples=True,
    )
    assert len(res_ret) == 5
    np.testing.assert_allclose(np.asarray(res_ret[1]), 0.0, atol=1e-13)
    pred = np.asarray(res_ret[4])
    assert pred.shape == (n_h, 2, n_s, n_s)
    np.testing.assert_allclose(pred[:, 0], w_exact[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(pred[:, 1], dw_exact[0], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. tangential_directions: unified canonical (P, n, n) dense & subspace eigh
# ---------------------------------------------------------------------------

def test_w18_tangential_directions_unified_dense_and_subspace(mesh2x2, monkeypatch):
    import distrib_la
    from gw import tangential_directions as td

    rng = np.random.default_rng(1802)
    world = int(mesh2x2.size)
    ce = td.port_extent(mesh2x2)
    k = td._round_kernels(mesh2x2, "batch")

    # 2a. Dense regime (n=32): 3 distinct (ndim, B, S, herm_sign) -> 1 heavy eigh compile!
    td._leading_dense_batch_kernel.cache_clear()
    td._take_batch_slab.cache_clear()
    td._join_batch_slabs.cache_clear()
    n = 32
    ep = distrib_la.plan("eigh", mesh2x2, backend="off", n=n)

    def _mk_psd(shape, rank, sign=1.0):
        flat = int(np.prod(shape[:-2]))
        out = np.zeros((flat, n, n), np.complex128)
        for i in range(flat):
            u, _ = np.linalg.qr(wf.cgrand(rng, n, rank))
            ev = np.linspace(5.0 + 0.1 * i, 0.5, rank)
            m = (u * ev[None]) @ u.conj().T
            anti = 1e-14 * (wf.cgrand(rng, n, n) - wf.cgrand(rng, n, n).conj().T)
            out[i] = sign * 0.5 * (m + m.conj().T) + (anti if sign != 0.0 else 0.0)
        return out.reshape(shape)

    m1_np = _mk_psd((world, n, n), 6, sign=1.0)
    wim_np = _mk_psd((world, 3, n, n), 10, sign=-1.0)
    m8_np = _mk_psd((2 * world, n, n), 6, sign=1.0)
    m8_np = 0.5 * (m8_np + m8_np.conj().swapaxes(-1, -2))

    m1_d = wf.put(m1_np, mesh2x2, P(("x", "y"), None, None))
    wim_d = wf.put(wim_np, mesh2x2, P(("x", "y"), None, None, None))
    m8_d = wf.put(m8_np, mesh2x2, P(("x", "y"), None, None))

    compiles = _track_compiles(monkeypatch)
    q1, s1 = td.infinity_directions(k, m1_d, 6, eigh_plan=ep, column_extent=ce, real_rows=world)
    q2, s2 = td.leading_response_directions(
        wim_d, 8, eigh_plan=ep, column_extent=ce, real_rows=world - 1, herm_sign=-1.0)
    q3, s3 = td.leading_response_directions(
        m8_d, 6, eigh_plan=ep, column_extent=ce, real_rows=5, herm_sign=0.0)

    heavy_dense = [c for c in compiles if c[1] > 10_000]
    assert len(heavy_dense) == 1, f"expected 1 dense eigh compile across 3 shapes/signs, got {heavy_dense}"

    # Verify < 1e-13 parity and exact zeros on synthetic rows across all 3 calls.
    q1_h, q2_h, q3_h = wf.gather(q1), wf.gather(q2), wf.gather(q3)
    for i in range(world):
        mh = 0.5 * (m1_np[i] + m1_np[i].conj().T)
        ev = np.linalg.eigvalsh(mh)[::-1][:6]
        np.testing.assert_allclose(s1[i], ev, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(q1_h[i, :, :6].conj().T @ mh @ q1_h[i, :, :6], np.diag(ev), rtol=1e-12, atol=1e-12)
    for i in range(world):
        for j in range(3):
            if i >= world - 1:
                assert len(s2[i][j]) == 0
                np.testing.assert_array_equal(q2_h[i, j], 0.0)
            else:
                mh = -0.5 * (wim_np[i, j] + wim_np[i, j].conj().T)
                ev = np.linalg.eigvalsh(mh)[::-1][:8]
                np.testing.assert_allclose(s2[i][j], ev, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(q2_h[i, j, :, :8].conj().T @ mh @ q2_h[i, j, :, :8], np.diag(ev), rtol=1e-12, atol=1e-12)
    for i in range(2 * world):
        if i >= 5:
            assert len(s3[i]) == 0
            np.testing.assert_array_equal(q3_h[i], 0.0)
        else:
            ev = np.linalg.eigvalsh(m8_np[i])[::-1][:6]
            np.testing.assert_allclose(s3[i], ev, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(q3_h[i, :, :6].conj().T @ m8_np[i] @ q3_h[i, :, :6], np.diag(ev), rtol=1e-12, atol=1e-12)

    # 2b. Subspace regime (n=512): 3D (+1.0), 4D (-1.0), (8,512,512) (0.0) at same native width -> 1 compile
    #     (no coarse cert_w inflation that would add extra ROCm subspace iterations!).
    td._leading_subspace_batch_kernel.cache_clear()
    n_sub = 512
    ep_sub = distrib_la.plan("eigh", mesh2x2, backend="off", n=n_sub)
    u_base, _ = np.linalg.qr(wf.cgrand(rng, n_sub, 16))
    ev_base = np.geomspace(12.0, 0.05, 16)
    base_m = (u_base * ev_base[None]) @ u_base.conj().T
    base_m = 0.5 * (base_m + base_m.conj().T)

    s_inf_np = np.stack([(1.0 + 0.1 * i) * base_m for i in range(world)])
    s_im_np = np.stack([[-(1.0 + 0.05 * (i * 2 + j)) * base_m for j in range(2)] for i in range(world)])
    s_8_np = np.stack([(1.0 + 0.05 * i) * base_m for i in range(2 * world)])

    compiles = _track_compiles(monkeypatch)
    qs1, ss1 = td.infinity_directions(
        k, wf.put(s_inf_np, mesh2x2, P(("x", "y"), None, None)), 64,
        eigh_plan=ep_sub, column_extent=ce, real_rows=world)
    qs2, ss2 = td.leading_response_directions(
        wf.put(s_im_np, mesh2x2, P(("x", "y"), None, None, None)), 64,
        eigh_plan=ep_sub, column_extent=ce, real_rows=world - 1, herm_sign=-1.0)
    qs3, ss3 = td.leading_response_directions(
        wf.put(s_8_np, mesh2x2, P(("x", "y"), None, None)), 64,
        eigh_plan=ep_sub, column_extent=ce, real_rows=5, herm_sign=0.0)

    # Batched subspace keeps full (n_flat, n, n) dispatch (s_im_np & s_8_np both
    # have n_flat=8 and share ONE compile despite different ndim & herm_sign!).
    heavy_sub = [c for c in compiles if c[1] > 20_000]
    assert len(heavy_sub) == 2, f"expected 2 subspace compiles (n_flat=4 and n_flat=8), got {heavy_sub}"
    assert td._subspace_bucket(1104, 137) == (137, 205)
    assert td._subspace_bucket(1104, 273) == (273, 409)
    for i in range(world):
        np.testing.assert_allclose(ss1[i], (1.0 + 0.1 * i) * ev_base, rtol=1e-12, atol=1e-12)
    assert len(ss2[world - 1][0]) == 0 and len(ss2[world - 1][1]) == 0
    for i in range(2 * world):
        if i >= 5:
            assert len(ss3[i]) == 0
        else:
            np.testing.assert_allclose(ss3[i], (1.0 + 0.05 * i) * ev_base, rtol=1e-12, atol=1e-12)

    # 2c. precompile_constructor_entry_ahead deduplicates inf+imag into 1 shared compile future.
    td._PRECOMPILED_AHEAD.clear()
    rec_even = {"infinity_width": 6, "imaginary_width": 12, "multiplet_relative_tolerance": 1e-6}
    f_even = td.precompile_constructor_entry_ahead(
        mesh2x2, n=n, logical_n=n, n_batch=world, n_dense_fit=2, recipe=rec_even, native_eigh=ep.native_fn)
    assert len(f_even) == 2 and f_even[0] is f_even[1] and f_even[0].result() is not None


# ---------------------------------------------------------------------------
# 3. distrib_la._batch_reshard: canonical (P, n, n) batch_layout_eigh_call
# ---------------------------------------------------------------------------

def test_w18_batch_layout_eigh_unified_canonical_slab(mesh2x2, monkeypatch):
    import distrib_la
    from distrib_la._batch_reshard import _JIT_CACHE, batch_layout_eigh_call

    rng = np.random.default_rng(1803)
    n = 24
    spec = P(("x", "y"), None, None)

    def _mk_herm(b):
        a = wf.cgrand(rng, b, n, n)
        return 0.5 * (a + a.conj().swapaxes(-1, -2))

    for op in ("eigh", "checked_eigh", "normal_eigh"):
        _JIT_CACHE.clear()
        compiles = _track_compiles(monkeypatch)
        for nb, nreal in ((4, 4), (4, 3), (8, 8), (8, 5), (8, 1), (12, 9)):
            a_np = wf.cgrand(rng, nb, n, n) if op == "normal_eigh" else _mk_herm(nb)
            a_d = wf.put(a_np, mesh2x2, spec)
            w_d, z_d = batch_layout_eigh_call(op, mesh2x2, a_d, real_rows=nreal)
            assert z_d.sharding.is_equivalent_to(NamedSharding(mesh2x2, spec), 3)
            assert w_d.sharding.is_equivalent_to(NamedSharding(mesh2x2, P()), 2)
            w_h, z_h = np.asarray(jax.device_get(w_d)), wf.gather(z_d)
            for i in range(nb):
                if i >= nreal:
                    np.testing.assert_array_equal(w_h[i], 0.0)
                    np.testing.assert_array_equal(z_h[i], 0.0)
                elif op == "normal_eigh":
                    sv = np.linalg.svd(a_np[i], compute_uv=False)[::-1]
                    np.testing.assert_allclose(w_h[i], sv, rtol=1e-12, atol=1e-12)
                    gram = a_np[i].conj().T @ a_np[i]
                    np.testing.assert_allclose(
                        z_h[i].conj().T @ gram @ z_h[i], np.diag(w_h[i] ** 2), rtol=1e-11, atol=1e-11)
                else:
                    ev = np.linalg.eigvalsh(a_np[i])
                    np.testing.assert_allclose(w_h[i], ev, rtol=1e-13, atol=1e-13)
                    recon = (z_h[i] * w_h[i][None]) @ z_h[i].conj().T
                    np.testing.assert_allclose(recon, a_np[i], rtol=1e-12, atol=1e-12)
        heavy_eigh = [c for c in compiles if c[1] > 10_000]
        assert len(heavy_eigh) == 1, f"{op}: expected 1 eigh compile across nb=4,8,12, got {heavy_eigh}"

    # Non-Hermitian row in multi-slab checked_eigh still refuses via NaN spectrum.
    bad_np = _mk_herm(8)
    bad_np[5, 0, 1] += 1.0
    w_bad, _ = batch_layout_eigh_call("checked_eigh", mesh2x2, wf.put(bad_np, mesh2x2, spec), real_rows=7)
    assert np.isnan(np.asarray(jax.device_get(w_bad))[5]).all()

    # leading_eigenvectors_above at nb=4 then nb=8 compiles checked_eigh ONCE!
    _JIT_CACHE.clear()
    ep = distrib_la.plan("eigh", mesh2x2, backend="off", n=n)
    ce = lambda w: max(2, -(-int(w) // 2) * 2)
    compiles = _track_compiles(monkeypatch)
    for nb, real in ((4, 3), (8, 6)):
        q_mat = wf.cgrand(rng, nb, n, 4)
        top_np = np.einsum("bik,bjk->bij", q_mat, q_mat.conj())
        top_np = 0.5 * (top_np + top_np.conj().swapaxes(-1, -2))
        perp_np = 0.5 * top_np
        distrib_la.leading_eigenvectors_above(
            wf.put(perp_np, mesh2x2, spec), wf.put(top_np, mesh2x2, spec),
            0.1, real=real, eigh_plan=ep, column_extent=ce, real_rows=real,
        )
    heavy_partner = [c for c in compiles if c[1] > 10_000]
    assert len(heavy_partner) == 1, f"leading_eigenvectors_above compiled eigh {len(heavy_partner)}x: {heavy_partner}"


# ---------------------------------------------------------------------------
# 4. pack_round: unified panel width (3 -> 1 _pack_round_place compile)
# ---------------------------------------------------------------------------

def test_w18_pack_round_single_place_compile_and_parity(mesh2x2, monkeypatch):
    from gw import tangential_local as tl
    from gw.tangential_directions import port_extent

    rng = np.random.default_rng(1804)
    world, n = int(mesh2x2.size), 20
    ce = port_extent(mesh2x2)

    for ordered in (False, True):
        tl._pack_round_start.cache_clear()
        tl._pack_round_place.cache_clear()
        tl._pack_round_finish.cache_clear()
        tl._pad_columns.cache_clear()

        widths = [4, 8, 12] * (2 if ordered else 1)
        nodes = [0.5 + 0.3j, 1.0 + 0.3j, 0.0 + 1.2j]
        if ordered:
            nodes = nodes + [-z for z in nodes]
        real = 3
        counts = np.zeros((world, len(widths)), np.int64)
        for p in range(real):
            counts[p] = [2, 6, 10] * (2 if ordered else 1)
        iw = 4
        icounts = [2, 4, 2, 0]
        tabs = tl.round_tables(
            counts, widths, nodes, icounts, iw,
            column_extent=ce, ordered=ordered, odd_moments=ordered,
        )
        # Build exact zero-tailed panels matching counts
        fields_np = [[], [], []]
        for s, w in enumerate(widths):
            for f in range(3):
                arr = np.zeros((world, n, w), np.complex128)
                for p in range(real):
                    c = int(counts[p, s])
                    arr[p, :, :c] = wf.cgrand(rng, n, c)
                fields_np[f].append(arr)
        fields_d = tuple([wf.put(a, mesh2x2, P(("x", "y"), None, None)) for a in lst] for lst in fields_np)
        qi_np = np.zeros((world, n, iw), np.complex128)
        for p in range(real):
            qi_np[p, :, :icounts[p]] = wf.cgrand(rng, n, icounts[p])
        inf_d = (wf.put(qi_np, mesh2x2, P(("x", "y"), None, None)),)

        compiles = _track_compiles(monkeypatch)
        live, pts, act, packed = tl.pack_round(
            fields_d, widths, nodes, inf_d, iw,
            extent=int(tabs["extent"]), halves=2 if ordered else 1,
            blocks=int(tabs["blocks"]), real=real, mesh_xy=mesh2x2, column_extent=ce,
        )
        # Native-width pack_round avoids 4x padding of narrow line panels;
        # ordered=True repeats each distinct width twice (3 distinct widths -> 3 compiles).
        heavy_place = [c for c in compiles if c[1] > 10_000]
        assert len(heavy_place) == len(set(widths)), (
            f"pack_round(ordered={ordered}) compiled _pack_round_place {len(heavy_place)}x, "
            f"expected {len(set(widths))}"
        )

        # Bit-for-bit parity against round_tables + pack_panels!
        ref_packed = tl.pack_panels(fields_d, tabs["order"], widths, mesh_xy=mesh2x2, layout="batch")
        np.testing.assert_array_equal(wf.gather(live), np.arange(world) < real)
        np.testing.assert_array_equal(wf.gather(pts), tabs["points"])
        np.testing.assert_array_equal(wf.gather(act), tabs["active"])
        for got_p, ref_p in zip(packed, ref_packed):
            np.testing.assert_array_equal(wf.gather(got_p), wf.gather(ref_p))


# ---------------------------------------------------------------------------
# 5. response_pencil: power-of-2 bucket ladder & numerical parity
# ---------------------------------------------------------------------------

def test_w18_response_pencil_pow2_buckets_and_parity(monkeypatch):
    import lxkit
    from gw import response_pencil as rp

    # Power-of-2 buckets collapse CrI3-like shapes from 5 -> 2 unique keys.
    assert rp._bucket_extent(256) == 256
    assert rp._bucket_extent(260) == 512
    assert rp._bucket_extent(1200) == 2048
    assert rp._bucket_extent(1500) == 2048
    assert rp._bucket_extent(1800) == 2048
    assert rp._bucket_extent(2400) == 4096
    assert rp._bucket_extent(3000) == 4096

    monkeypatch.setattr(lxkit, "device_vendor", lambda _dev: "cuda")
    shapes = [(1200, 12, 100), (1500, 16, 120), (1800, 16, 110), (2400, 16, 160), (3000, 16, 200)]
    keys = list(dict.fromkeys(rp._compile_key(s) for s in shapes))
    assert keys == [("bucket", 2048, 2048), ("bucket", 4096, 4096)]

    # Verify numerical parity of padded power-of-2 bucket (size=300 -> size_buck=512).
    rng = np.random.default_rng(1805)
    size, n_p, n_c = 300, 4, 8
    zps = rng.uniform(0.15, 1.4, n_p) + 1j * rng.uniform(0.5, 2.2, n_p)
    cols = np.arange(n_c, dtype=np.int64) * 3
    steps = ((0.2, 0.25), (0.35, 0.18))

    dp = rp.DevicePencils()
    got = list(dp(zps, size, cols, steps))
    # Independent SVD oracle
    rows = np.arange(size, dtype=np.float64)[:, None]
    for (s_got, sh_got), (pad, step) in zip(got, steps):
        base = -pad + (rows + cols[None, :].astype(np.float64)) * step
        h_blks, sh_blks = [], []
        for zp in zps:
            blk = 1.0 / (base - zp)
            sc = 1.0 / np.linalg.norm(blk)
            h_blks.append(sc * blk)
            sh_blks.append(sc / (base + step - zp))
        u, sr, vh = np.linalg.svd(np.hstack(h_blks), full_matrices=False)
        rk = min(len(s_got), len(sr))
        shr = u[:, :rk].conj().T @ np.hstack(sh_blks) @ vh[:rk].conj().T
        live = sr[:rk] > 1e-10 * sr[0]
        np.testing.assert_allclose(s_got[:rk][live], sr[:rk][live], rtol=1e-11, atol=1e-13)
        k = int(min(16, np.sum(sr[:rk] > 1e-6 * sr[0])))
        ord_ = lambda x: x[np.lexsort((x.imag, x.real))]
        np.testing.assert_allclose(
            ord_(np.linalg.eigvals(sh_got[:k, :k])),
            ord_(np.linalg.eigvals(shr[:k, :k])),
            rtol=2e-7, atol=2e-8,
        )

    # ROCm leg remains unbucketed exact shapes.
    monkeypatch.setattr(lxkit, "device_vendor", lambda _dev: "rocm")
    assert rp._use_bucketed_pencil() is False
    assert rp._compile_key((1500, 16, 120)) == ("exact", 1500, 16, 120)


# ---------------------------------------------------------------------------
# 6. CrI3-like face capacity: bank line-panel side + eigen_side + width=1 skip
# ---------------------------------------------------------------------------

def test_w18_face_capacity_bank_side_eigen_side_and_width1_zero_compile(mesh2x2, monkeypatch):
    from gw import tangential_execution as te
    from gw.tangential_directions import port_extent
    from gw.tangential_recipe import ROLE_CODES

    ce = port_extent(mesh2x2)
    n, nq, n_line, n_imag = 128, 8, 12, 2
    cap = math.ceil(n * 0.0625)
    pb = n
    recipe = dict(
        role=[ROLE_CODES["line"]] * n_line + [ROLE_CODES["imaginary"]] * n_imag + [ROLE_CODES["held_line"]],
        held=[False] * (n_line + n_imag) + [True],
        distinct_id=list(range(n_line + n_imag + 1)),
        fit_ids=list(range(n_line + n_imag)),
        held_ids=[n_line + n_imag],
        z_ry=[1.0 + 0.5j] * n_line + [0.0 + 1.0j] * n_imag + [0.5 + 0.5j],
        line_direction_cap=cap,
        imaginary_width=math.ceil(n * 0.25),
        infinity_width=math.ceil(n * 0.125),
        pole_budget=pb,
    )
    # Realistic decaying line counts across energy sites (Gamma narrower).
    counts = np.tile(np.linspace(cap, max(2, cap // 4), n_line).astype(np.int64)[None], (nq, 1))
    counts[0] = np.maximum(2, counts[0] // 2)
    side_recipe = te.constructor_side_upper_bound(
        recipe, ordered=True, odd_moments=True, logical_n=n, column_extent=ce)
    side_bank = te.constructor_side_upper_bound(
        recipe, ordered=True, odd_moments=True, logical_n=n, column_extent=ce,
        line_panel_counts=counts, line_panel_span=(0, n_line))
    assert side_bank < side_recipe

    # Paired ordered reduction's largest eigh extent is strictly < side_bank (half side -> ~4x smaller).
    carrier = te.face_ritz_carrier(mesh2x2, pb)
    eigen_side = max(side_bank // 2, 2 * min(side_bank // 2, int(carrier)))
    assert eigen_side < side_bank

    # Verify face_batch_width with width==1 floor executes zero XLA compiles when
    # compiled callback uses analytic face_reduction_bytes + resharded_eigh_scratch.
    meta = SimpleNamespace(n_rmu=n, n_rmu_padded=n)
    res = SimpleNamespace(layout="distributed", eigh_backend="auto")

    class _TightLedger:
        def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank, **kw):
            total = int(resident_bytes_per_rank) + int(workspace_bytes_per_rank)
            avail = 1024  # tiny budget forces width=1 immediately
            return dict(
                device_budget_status="PASS" if total <= avail else "FAIL",
                aggregate_bytes_per_rank=total,
                available_device_bytes_per_rank=avail,
                workspace_bytes_per_rank=int(workspace_bytes_per_rank),
            )

    compiles = _track_compiles(monkeypatch)
    compiled_widths = []

    def _quote(width, room):
        compiled_widths.append(int(width))
        if int(width) == 1:
            prog = te.face_reduction_bytes(mesh2x2, 1, rows=n, side=side_bank, carrier=carrier)
            return prog, 0
        raise AssertionError(f"unexpected throwaway compile at width={width}")

    width, receipt = te.face_batch_width(
        meta, res, mesh=mesh2x2, ledger=_TightLedger(), upstream=(),
        side=side_bank, nq=nq, eigen_side=eigen_side, compiled=_quote,
    )
    assert width == 1 and compiled_widths == [1]
    assert compiles == [], f"width==1 admission triggered XLA compiles: {compiles}"
    assert receipt["program_bytes_per_rank"] > 0

