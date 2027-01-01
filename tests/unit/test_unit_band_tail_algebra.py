"""Parity and invariants for ``gw.band_tail_algebra`` across ``face_ops`` (P=4) and ``local_ops``."""
from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from gw import band_tail_algebra as algebra                          # noqa: E402
from solvers.moment_tail import (                                    # noqa: E402
    COMMON_POLES, cap_psd, confine_zeroth, consistent_third, local_ops, positive_part,
)

G_S = 2.0
EDGE = 4.7


def _stage_inputs(rng, b, n, m, *, real: bool):
    def draw(*shape):
        x = rng.standard_normal(shape)
        return x if real else x + 1j * rng.standard_normal(shape)

    dagger = lambda a: np.conj(np.swapaxes(a, 1, 2))
    raw_v = draw(b, n, 2 * n)
    v = (raw_v @ dagger(raw_v)) / n
    h = np.linalg.cholesky(v)
    closure, stored = [], []
    for _ in range(2):
        x = 1.0 + rng.gamma(2.0, 0.5, 200)
        low = draw(b, n, 30)
        f = draw(b, n, 200) * np.exp(-0.3 * x) / 8.0
        closure += [((f * (EDGE * x) ** k) @ dagger(f)
                     + dagger(h) @ (low @ dagger(low)) * 0.02**k @ h) for k in range(4)]
        stored += [(low @ dagger(low)) * 0.02**k for k in range(4)]
    vectors = np.einsum("bij,bjk->bik", h, draw(b, n, m)) * 0.4
    poles2 = rng.uniform(0.5, 6.0, (b, m)) ** 2
    return v, [*closure, *stored, h, v], vectors, poles2


@pytest.mark.parametrize("real", [False, True])
def test_face_ops_blocked_2d_matches_local_ops_end_to_end(cpu_mesh_2x2, monkeypatch, real):
    """Force blocked 2D panel Cholesky/TRSM/HPD (n=28 > _GATHER_EXTENT=8) on P=4 2x2 mesh
    and verify exact parity with local_ops across frame_stage, static_stage, and pole_stage."""
    import distrib_la  # noqa: F401
    _ = distrib_la.block_inverse
    bi_mod = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi_mod, "_GATHER_EXTENT", 8)

    b, n, m = 2, 28, 16
    rng = np.random.default_rng(41 + int(real))
    v, static_ops, vectors, poles2 = _stage_inputs(rng, b, n, m, real=real)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rep = NamedSharding(cpu_mesh_2x2, P())
    fops, lops = algebra.face_ops(cpu_mesh_2x2), local_ops()

    # 1. frame_stage parity (gauge-invariant operators: L is block-cyclic on face_ops vs
    # contiguous on local_ops, so h_fac = h_loc @ U for unitary U).
    fr_loc = algebra.frame_stage(lops, [jnp.asarray(v)])
    fr_fac = algebra.frame_stage(fops, [jax.device_put(jnp.asarray(v), face)])
    dag = lambda a: np.conj(np.swapaxes(a, 1, 2))
    h_l, hi_l, hs_l = (np.asarray(fr_loc[k]) for k in ("h", "h_inv", "h_sub"))
    h_f, hi_f, hs_f = (np.asarray(fr_fac[k]) for k in ("h", "h_inv", "h_sub"))
    np.testing.assert_allclose(h_f @ dag(h_f), v, atol=1e-8 * np.abs(v).max())
    np.testing.assert_allclose(h_f @ dag(h_f), h_l @ dag(h_l), atol=1e-8 * np.abs(v).max())
    np.testing.assert_allclose(hs_f @ dag(hs_f), hs_l @ dag(hs_l), atol=1e-8 * np.abs(v).max())
    np.testing.assert_allclose(dag(hi_f) @ hi_f, dag(hi_l) @ hi_l,
                               atol=1e-8 * np.abs(dag(hi_l) @ hi_l).max())
    np.testing.assert_allclose(hs_f @ hi_f, hs_l @ hi_l, atol=1e-8)
    # Also check exact V = h h^H on singular V (cond=1e8) through blocked 2D face_ops.
    rank = 18
    zeta = rng.standard_normal((1, n, rank)) + (0.0 if real else 1j * rng.standard_normal((1, n, rank)))
    v_sing = (zeta * np.geomspace(1.0, 1e-8, rank)) @ np.conj(np.swapaxes(zeta, 1, 2))
    fr_sing = algebra.frame_stage(fops, [jax.device_put(jnp.asarray(v_sing), face)])
    h_s = np.asarray(fr_sing["h"])[0]
    np.testing.assert_allclose(h_s @ h_s.conj().T, v_sing[0], atol=1e-8 * np.abs(v_sing).max())

    # 2. static_stage parity (n_sets=2 + trailing v) + passivity/monotonicity invariants.
    kw = dict(n_sets=2, g_s=G_S, edge=EDGE, first=0.8)
    st_loc = algebra.static_stage(lops, [jnp.asarray(a) for a in static_ops], **kw)
    st_fac = algebra.static_stage(
        fops, [jax.device_put(jnp.asarray(a), face) for a in static_ops], **kw)
    for x, y in zip(jax.tree.leaves(st_loc), jax.tree.leaves(st_fac)):
        np.testing.assert_allclose(
            np.asarray(y), np.asarray(x), atol=1e-7 * max(1.0, float(np.abs(x).max())))
    weak = np.asarray(st_fac["weak"])
    dk1, dk2 = np.asarray(st_fac["change"][0]), np.asarray(st_fac["change"][1])
    v_scr = np.asarray(st_fac["v_screen"])
    for qi in range(b):
        ev_c = np.linalg.eigvalsh(weak[qi])
        assert ev_c.min() > 0.0 and ev_c.max() <= 1.0 + 1e-12
        assert np.linalg.eigvalsh(dk1[qi]).max() <= 1e-12
        assert np.linalg.eigvalsh(dk2[qi] - dk1[qi]).max() <= 1e-12
        assert np.linalg.eigvalsh(v_scr[qi]).min() >= -1e-12

    # 3. pole_stage parity + static sum rule.
    h_mat = static_ops[-2]
    trials_loc = [t for pair in st_loc["trials"] for t in pair]
    trials_fac = [t for pair in st_fac["trials"] for t in pair]
    po_loc = algebra.pole_stage(
        lops,
        [jnp.asarray(h_mat), jnp.asarray(np.linalg.inv(h_mat)),
         st_loc["weak"], *st_loc["change"], jnp.asarray(vectors), *trials_loc],
        jnp.asarray(poles2), edge=EDGE,
    )
    po_fac = algebra.pole_stage(
        fops,
        [jax.device_put(jnp.asarray(h_mat), face),
         jax.device_put(jnp.asarray(np.linalg.inv(h_mat)), face),
         st_fac["weak"], *st_fac["change"],
         jax.device_put(jnp.asarray(vectors), face), *trials_fac],
        jax.device_put(jnp.asarray(poles2), rep), edge=EDGE,
    )
    for x, y in zip(jax.tree.leaves(po_loc), jax.tree.leaves(po_fac)):
        np.testing.assert_allclose(
            np.asarray(y), np.asarray(x), atol=1e-7 * max(1.0, float(np.abs(x).max())))
    total = sum(2.0 * np.asarray(r) / (g * EDGE) for r, g in zip(po_fac["residues"], COMMON_POLES))
    np.testing.assert_allclose(
        total, h_mat @ (np.eye(n) - weak) @ np.conj(np.swapaxes(h_mat, 1, 2)), atol=1e-8)


def test_face_ops_positive_part_cap_psd_confine_zeroth_blocked_2d_parity(cpu_mesh_2x2, monkeypatch):
    """Blocked 2D face_ops parity against local_ops on positive_part, 1/2-sided cap_psd,
    interior/outlier/below-edge confine_zeroth, and consistent_third with a direction far off."""
    import distrib_la  # noqa: F401
    _ = distrib_la.block_inverse
    bi_mod = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi_mod, "_GATHER_EXTENT", 8)

    n = 28
    rng = np.random.default_rng(53)
    q1 = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    q2 = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    fops, lops = algebra.face_ops(cpu_mesh_2x2), local_ops()
    put = lambda a: jax.device_put(jnp.asarray(a), face)

    # positive_part: HPD fast path + mixed-sign QDWH path.
    hpd = ((q1 * np.linspace(0.2, 2.0, n)) @ q1.conj().T)[None]
    mixed = ((q1 * np.linspace(-2.0, 3.0, n)) @ q1.conj().T)[None]
    for mat in (hpd, mixed):
        np.testing.assert_allclose(
            np.asarray(positive_part(fops, put(mat))),
            np.asarray(positive_part(lops, jnp.asarray(mat))),
            atol=1e-8,
        )

    # cap_psd: interior bypass, upper-only, lower-only, and two-sided.
    bound = ((q1 * np.geomspace(1e-2, 2.0, n)) @ q1.conj().T)[None]
    for targ in (
        0.5 * bound,
        ((q2 * np.linspace(0.1, 4.0, n)) @ q2.conj().T)[None],
        ((q2 * np.linspace(-1.5, 0.004, n)) @ q2.conj().T)[None],
        ((q2 * np.linspace(-1.5, 4.0, n)) @ q2.conj().T)[None],
    ):
        ref = np.asarray(cap_psd(lops, jnp.asarray(bound), jnp.asarray(targ)))[0]
        got = np.asarray(cap_psd(fops, put(bound), put(targ)))[0]
        np.testing.assert_allclose(got, ref, atol=1e-8)
        assert np.linalg.eigvalsh(got).min() >= -1e-12
        assert np.linalg.eigvalsh(bound[0] - got).min() >= -1e-12

    # confine_zeroth: interior bypass, upper outlier, lower violation, two-sided violation.
    x = 1.0 + rng.gamma(2.0, 0.5, 300)
    b_lines = (rng.standard_normal((300, n)) + 1j * rng.standard_normal((300, n)))
    b_lines *= np.exp(-0.3 * x)[:, None] / np.sqrt(300)
    moms = [((b_lines.conj().T * x**k) @ b_lines)[None] for k in range(4)]
    v_hi = q1[:, :1] @ q1[:, :1].conj().T
    v_lo = q1[:, 1:2] @ q1[:, 1:2].conj().T
    for delta0 in (0.0, 50.0 * v_hi, -0.2 * v_lo, 50.0 * v_hi - 0.2 * v_lo):
        m_cur = [moms[0] + delta0, *moms[1:]]
        ref = np.asarray(confine_zeroth(lops, [jnp.asarray(a) for a in m_cur]))[0]
        got = np.asarray(confine_zeroth(fops, [put(a) for a in m_cur]))[0]
        np.testing.assert_allclose(got, ref, atol=1e-6 * max(1.0, float(np.abs(ref).max())))

    # consistent_third: exact moments, and one direction far from any measure, where M_3 itself is negative.
    for delta3 in (0.0, -2.0 * float(np.linalg.norm(moms[3][0], 2)) * v_hi):
        m_cur = [*moms[:3], moms[3] + delta3]
        ref = np.asarray(consistent_third(lops, [jnp.asarray(a) for a in m_cur]))[0]
        got = np.asarray(consistent_third(fops, [put(a) for a in m_cur]))[0]
        np.testing.assert_allclose(got, ref, atol=1e-6 * max(1.0, float(np.abs(ref).max())))
        single = moms[2][0] @ np.linalg.inv(moms[1][0]) @ moms[2][0]
        assert np.linalg.eigvalsh(got - single).min() > 0.0


def test_regular_functional_fused_matches_explicit_loop_and_panel_budget_bounds(monkeypatch):
    """Fused _regular_functional matches explicit per-(x, c) loop; _face_panel_budget never
    calls memory.room() and stays <= 512 MiB (n_panel=2 on Si32 5824x5824)."""
    from distrib_la._panel_matmul import _interleaved_width
    from lxkit import memory

    rng = np.random.default_rng(71)
    n = 12
    a = rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))
    regular = jnp.asarray(a @ np.conj(np.swapaxes(a, 1, 2)) / n)
    b = rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))
    delta0 = jnp.asarray(b @ np.conj(np.swapaxes(b, 1, 2)) / n)
    t0 = jnp.asarray(rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n)))
    t1 = jnp.asarray(rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n)))
    ops = local_ops()

    def _ref_reg(nu, d0):
        nu2 = float(nu) ** 2
        out = None
        for x, c in algebra._REGULAR:
            u = ops.lin((1.0, t0), (x, t1))
            ru = ops.mm(regular, u)
            term = ops.lin((2.0 * c, ru), (1.0, ops.mm(u, ru, ta="C", alpha=-c * (x + nu2 / x))))
            out = term if out is None else ops.lin((1.0, out), (1.0, term))
        if nu2 != 0.0 and d0 is not None:
            out = ops.lin((1.0, out), (1.0, ops.mm(t0, ops.mm(d0, t0), ta="C", alpha=nu2)))
        return ops.herm(out)

    for nu, d0 in ((0.0, None), (0.62, delta0), (2.675, delta0)):
        got = np.asarray(algebra._regular_functional(ops, regular, (t0, t1), nu=nu, delta0=d0))
        want = np.asarray(_ref_reg(nu, d0))
        np.testing.assert_allclose(got, want, atol=1e-12 * np.abs(want).max())

    # Panel budget: static, never calls memory.room(), caps at 512 MiB, hits 2 panels on Si32.
    def _forbid_room(*args, **kwargs):
        raise AssertionError("memory.room() must not be called by panel_budget_bytes")

    monkeypatch.setattr(memory, "room", _forbid_room)
    monkeypatch.setattr(memory, "run", lambda: {"budget": 32 << 30})
    cap = memory.panel_budget_bytes(0.10, floor=64 << 20, ceil=512 << 20)
    assert cap == 512 << 20
    # Edge cases: None, bool, NaN, inf, non-positive all fall back cleanly to ceil.
    for bad in (None, True, False, float("nan"), float("inf"), float("-inf"), 0.0, -1.0, "bad"):
        monkeypatch.setattr(memory, "run", lambda v=bad: {"budget": v})
        assert memory.panel_budget_bytes(0.10, floor=64 << 20, ceil=512 << 20) == 512 << 20
    monkeypatch.setattr(memory, "run", lambda: {})
    assert memory.panel_budget_bytes(0.10, floor=64 << 20, ceil=512 << 20) == 512 << 20
    per_col_si32 = 8 * 1 * (2912 + 2912)
    w_si32 = _interleaved_width(5824, 2, cap // per_col_si32)
    assert -(-2912 // w_si32) == 2
    assert 2 * 2 * w_si32 * per_col_si32 <= cap


def test_consolidation_lxkit_blocks_lin_and_all_finite(cpu_mesh_2x2, cpu_mesh_1x1):
    """Verify lxkit.to_transpose_partner, distrib_la.hermitian_part/adjoint_face (2D & 3D),
    unified _lin_program cache cardinality, and all_finite on 2x2 and 1x1 meshes."""
    import os
    import subprocess
    from pathlib import Path
    import distrib_la
    import lxkit

    # 1. Stdlib-only import isolation for lxkit.to_transpose_partner and lxkit.memory.panel_budget_bytes.
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "services" / "lxkit" / "src")
    subprocess.check_call(
        [sys.executable, "-c",
         "import sys, lxkit\n"
         "assert callable(lxkit.to_transpose_partner)\n"
         "assert callable(lxkit.memory.panel_budget_bytes)\n"
         "assert 'jax' not in sys.modules and 'numpy' not in sys.modules\n"],
        env=env,
    )

    # 2. distrib_la.hermitian_part and adjoint_face on 2D P('x','y') and 3D P(None,'x','y') (square & rect).
    rng = np.random.default_rng(101)
    for mesh in (cpu_mesh_2x2, cpu_mesh_1x1):
        spec2, spec3 = NamedSharding(mesh, P("x", "y")), NamedSharding(mesh, P(None, "x", "y"))
        a2 = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        a2_d = jax.device_put(jnp.asarray(a2), spec2)
        h2 = distrib_la.hermitian_part(a2_d)
        adj2 = distrib_la.adjoint_face(a2_d)
        assert h2.sharding.is_equivalent_to(spec2, 2)
        assert adj2.sharding.is_equivalent_to(spec2, 2)
        np.testing.assert_allclose(np.asarray(h2), 0.5 * (a2 + a2.conj().T), atol=1e-14)
        np.testing.assert_allclose(np.asarray(adj2), a2.conj().T, atol=1e-14)

        a3 = rng.standard_normal((2, 8, 12)) + 1j * rng.standard_normal((2, 8, 12))
        a3_d = jax.device_put(jnp.asarray(a3), spec3)
        adj3 = distrib_la.adjoint_face(a3_d)
        assert adj3.sharding.is_equivalent_to(spec3, 3)
        np.testing.assert_allclose(np.asarray(adj3), np.conj(np.swapaxes(a3, 1, 2)), atol=1e-14)

        # Traced jax.jit compatibility (tangential_execution.py pattern).
        h2_jit = jax.jit(distrib_la.hermitian_part)(jnp.asarray(a2))
        np.testing.assert_allclose(np.asarray(h2_jit), 0.5 * (a2 + a2.conj().T), atol=1e-14)

    # 3. Unified _lin_program: mixed scalar/vector weights share 1 cache entry per (mesh, count, with_one).
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rep = NamedSharding(cpu_mesh_2x2, P())
    fops = algebra.face_ops(cpu_mesh_2x2)
    x = rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))
    y = rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))
    xd, yd = jax.device_put(jnp.asarray(x), face), jax.device_put(jnp.asarray(y), face)
    v1 = jax.device_put(jnp.asarray([1.5, -0.5, 2.0]), rep)
    v2 = jax.device_put(jnp.asarray([-0.25, 0.75, 0.5]), rep)
    vo = jax.device_put(jnp.asarray([0.1, 0.2, 0.3]), rep)

    algebra._lin_program.cache_clear()
    r_ss = np.asarray(fops.lin((1.5, xd), (-0.25, yd), one=0.1))
    r_vs = np.asarray(fops.lin((v1, xd), (-0.25, yd), one=0.1))
    r_sv = np.asarray(fops.lin((1.5, xd), (v2, yd), one=vo))
    r_vv = np.asarray(fops.lin((v1, xd), (v2, yd), one=vo))
    assert algebra._lin_program.cache_info().currsize == 1
    eye = np.eye(8)[None]
    np.testing.assert_allclose(r_ss, 1.5 * x - 0.25 * y + 0.1 * eye, atol=1e-13)
    np.testing.assert_allclose(r_vs, np.asarray(v1)[:, None, None] * x - 0.25 * y + 0.1 * eye, atol=1e-13)
    np.testing.assert_allclose(r_sv, 1.5 * x + np.asarray(v2)[:, None, None] * y + np.asarray(vo)[:, None, None] * eye, atol=1e-13)
    np.testing.assert_allclose(r_vv, np.asarray(v1)[:, None, None] * x + np.asarray(v2)[:, None, None] * y + np.asarray(vo)[:, None, None] * eye, atol=1e-13)

    # 4. all_finite reuses _sound_program cleanly.
    assert algebra.all_finite([xd, yd], cpu_mesh_2x2) is True
    bad = x.copy()
    bad[1, 5, 6] = np.nan
    assert algebra.all_finite([xd, jax.device_put(jnp.asarray(bad), face)], cpu_mesh_2x2) is False
    assert algebra.all_finite([], cpu_mesh_2x2) is True

    # 5. lxkit.to_transpose_partner rejects p <= 0.
    with pytest.raises(ValueError, match="p must be >= 1"):
        lxkit.to_transpose_partner(xd, 0)


@pytest.mark.parametrize("real", [False, True])
def test_end_to_end_unitary_frame_gauge_and_pad_invariance(
        cpu_mesh_2x2, cpu_mesh_1x1, monkeypatch, real):
    """End-to-end ``frame_stage -> static_stage -> pole_stage`` invariance (< 1e-9) across:
    (a) standard Cholesky (``local_ops``),
    (b) blocked 2D cyclic-panel Cholesky (``face_ops`` P=4), and
    (c) permuted + zero-padded ``V_q`` (``Pi V_q Pi^T (+) 0_k``) on both ``local_ops`` and ``face_ops``.
    Also verifies ``face_ops.top``/``norm_bound`` parity and ``algebra.weakest_scale_program``
    unitary/pad/P invariance."""
    import distrib_la  # noqa: F401
    from gw import band_tail as bt

    _ = distrib_la.block_inverse
    bi_mod = sys.modules["distrib_la.block_inverse"]
    monkeypatch.setattr(bi_mod, "_GATHER_EXTENT", 8)

    rng = np.random.default_rng(137 + int(real))
    n, pad_k, m, rank = 28, 4, 16, 22
    n_pad = n + pad_k
    face2 = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    face1 = NamedSharding(cpu_mesh_1x1, P(None, "x", "y"))
    rep2 = NamedSharding(cpu_mesh_2x2, P())
    lops = local_ops()
    fops = algebra.face_ops(cpu_mesh_2x2)

    def draw(*shape):
        x = rng.standard_normal(shape)
        return x if real else x + 1j * rng.standard_normal(shape)

    dag = lambda a: np.conj(np.swapaxes(a, 1, 2))
    # 1. face_ops.top and face_ops.norm_bound match local_ops on normal, zero, empty, and NaN arrays.
    probe = draw(2, n, n)
    probe = 0.5 * (probe + dag(probe))
    probe_f = jax.device_put(jnp.asarray(probe), face2)
    np.testing.assert_allclose(np.asarray(fops.top(probe_f)), np.asarray(lops.top(jnp.asarray(probe))),
                               rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(fops.norm_bound(probe_f)),
                               np.asarray(lops.norm_bound(jnp.asarray(probe))),
                               rtol=1e-14, atol=1e-14)
    z_f = jax.device_put(jnp.zeros((2, n, n), dtype=probe.dtype), face2)
    np.testing.assert_array_equal(np.asarray(fops.top(z_f)), np.zeros(2))
    np.testing.assert_array_equal(np.asarray(fops.norm_bound(z_f)), np.zeros(2))
    e_f = jax.device_put(jnp.zeros((2, 0, 0), dtype=probe.dtype), face2)
    np.testing.assert_array_equal(np.asarray(fops.top(e_f)), np.zeros(2))
    np.testing.assert_array_equal(np.asarray(fops.norm_bound(e_f)), np.zeros(2))
    nan_arr = probe.copy()
    nan_arr[1, 3, 5] = np.nan
    nan_f = jax.device_put(jnp.asarray(nan_arr), face2)
    assert np.isnan(np.asarray(fops.top(nan_f))[1]) and np.isfinite(np.asarray(fops.top(nan_f))[0])
    assert np.isnan(np.asarray(fops.norm_bound(nan_f))[1]) and np.isfinite(np.asarray(fops.norm_bound(nan_f))[0])

    # 2. Build a physical rank-deficient Coulomb matrix V = sqrt_vz @ sqrt_vz^H and O(1) moments.
    zeta = draw(1, n, rank) / np.sqrt(n)
    v_eigs = np.geomspace(2.0, 1.0e-3, rank)
    sqrt_vz = zeta * np.sqrt(v_eigs)
    v_full = sqrt_vz @ dag(sqrt_vz)
    tail_sets, stored_sets = [], []
    for _ in range(2):
        x_t = 1.0 + rng.gamma(2.0, 0.5, 200)
        f_t = draw(1, rank, 200) * np.exp(-0.3 * x_t) / 14.0
        f_t[:, 0, :] *= 3.5
        low_c = draw(1, n, 24) / 10.0
        t_moms = [((f_t * (EDGE * x_t) ** k) @ dag(f_t)) for k in range(4)]
        s_moms = [(low_c @ dag(low_c)) * (0.02 * EDGE) ** k for k in range(4)]
        tail_sets.append(t_moms)
        stored_sets.append(s_moms)
    vec_b = sqrt_vz @ draw(1, rank, m) * 0.25
    poles2 = rng.uniform(0.5, 6.0, (1, m)) ** 2

    def _run(use_ops, v_in, svz_in, sto_in, b_in, *, sharded: bool):
        put = (lambda a: jax.device_put(jnp.asarray(a), face2)) if sharded else (lambda a: jnp.asarray(a))
        put_r = (lambda a: jax.device_put(jnp.asarray(a), rep2)) if sharded else (lambda a: jnp.asarray(a))
        fr = algebra.frame_stage(use_ops, [put(v_in)])
        h_inv = np.asarray(fr["h_inv"])
        h_sub = np.asarray(fr["h_sub"])
        fld = h_inv @ svz_in
        closure_ops, stored_ops = [], []
        for s_idx in range(2):
            for k in range(4):
                closure_ops.append(
                    fld @ tail_sets[s_idx][k] @ dag(fld) + dag(h_sub) @ sto_in[s_idx][k] @ h_sub
                )
                stored_ops.append(sto_in[s_idx][k])
        st = algebra.static_stage(
            use_ops, [put(a) for a in (*closure_ops, *stored_ops, h_sub, v_in)],
            n_sets=2, g_s=G_S, edge=EDGE, first=0.8,
        )
        trials = [t for pair in st["trials"] for t in pair]
        po = algebra.pole_stage(
            use_ops, [put(h_sub), put(h_inv), st["weak"], *st["change"], put(b_in), *trials],
            put_r(poles2), edge=EDGE,
        )
        return fr, st, po

    fr_l, st_l, po_l = _run(lops, v_full, sqrt_vz, stored_sets, vec_b, sharded=False)
    fr_f, st_f, po_f = _run(fops, v_full, sqrt_vz, stored_sets, vec_b, sharded=True)

    # Confirm cyclic-panel face_ops frame is rotated by a genuinely non-trivial unitary Q from local_ops.
    h_l, hi_l = np.asarray(fr_l["h_sub"])[0], np.asarray(fr_l["h_inv"])[0]
    h_f = np.asarray(fr_f["h_sub"])[0]
    q_rel = hi_l @ h_f
    assert np.linalg.norm(q_rel - hi_l @ h_l, 2) > 0.5

    # Permute + zero-pad V_q -> Pi V_q Pi^T (+) 0_k.
    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    v_pp = np.zeros((1, n_pad, n_pad), dtype=v_full.dtype)
    v_pp[0, :n, :n] = v_full[0][np.ix_(perm, perm)]
    svz_pp = np.zeros((1, n_pad, rank), dtype=sqrt_vz.dtype)
    svz_pp[0, :n, :] = sqrt_vz[0][perm, :]
    sto_pp = []
    for s_idx in range(2):
        s_list = []
        for k in range(4):
            sp = np.zeros((1, n_pad, n_pad), dtype=v_full.dtype)
            sp[0, :n, :n] = stored_sets[s_idx][k][0][np.ix_(perm, perm)]
            s_list.append(sp)
        sto_pp.append(s_list)
    b_pp = np.zeros((1, n_pad, m), dtype=vec_b.dtype)
    b_pp[0, :n, :] = vec_b[0][perm, :]

    _, st_pl, po_pl = _run(lops, v_pp, svz_pp, sto_pp, b_pp, sharded=False)
    _, st_pf, po_pf = _run(fops, v_pp, svz_pp, sto_pp, b_pp, sharded=True)

    def _unperm(a):
        return a[0, :n, :n][np.ix_(inv_perm, inv_perm)]

    vs_ref = np.asarray(st_l["v_screen"])[0]
    res_ref = [np.asarray(r)[0] for r in po_l["residues"]]
    low_ref = [np.asarray(x)[0] for x in po_l["low"]]

    # (b) face_ops (P=4) vs local_ops
    assert np.max(np.abs(np.asarray(st_f["v_screen"])[0] - vs_ref)) < 1.0e-9 * max(1.0, float(np.max(np.abs(vs_ref))))
    for got, want in zip(po_f["residues"], res_ref):
        assert np.max(np.abs(np.asarray(got)[0] - want)) < 1.0e-9 * max(1.0, float(np.max(np.abs(want))))
    for got, want in zip(po_f["low"], low_ref):
        assert np.max(np.abs(np.asarray(got)[0] - want)) < 1.0e-9 * max(1.0, float(np.max(np.abs(want))))

    # (c) & (d) permuted + padded V_q on local_ops and face_ops (P=4) vs local_ops
    for st_x, po_x in ((st_pl, po_pl), (st_pf, po_pf)):
        vs_x = np.asarray(st_x["v_screen"])
        assert np.max(np.abs(_unperm(vs_x) - vs_ref)) < 1.0e-9 * max(1.0, float(np.max(np.abs(vs_ref))))
        assert np.max(np.abs(vs_x[0, n:, :])) < 1e-12 and np.max(np.abs(vs_x[0, :, n:])) < 1e-12
        for got, want in zip(po_x["residues"], res_ref):
            g_np = np.asarray(got)
            assert np.max(np.abs(_unperm(g_np) - want)) < 1.0e-9 * max(1.0, float(np.max(np.abs(want))))
            assert np.max(np.abs(g_np[0, n:, :])) < 1e-12 and np.max(np.abs(g_np[0, :, n:])) < 1e-12

    # 3. weakest_scale_program invariance across P=1/P=4, unitary rotation Q, identity padding, and C=I.
    ws_l = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_1x1)(jax.device_put(st_l["weak"], face1)))[0])
    ws_f = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_2x2)(st_f["weak"]))[0])
    ws_pl = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_1x1)(jax.device_put(st_pl["weak"], face1)))[0])
    ws_pf = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_2x2)(st_pf["weak"]))[0])
    assert abs(ws_f - ws_l) < 1.0e-9
    assert abs(ws_pl - ws_l) < 1.0e-9
    assert abs(ws_pf - ws_l) < 1.0e-9

    # C = I -> weakest == 1.0 > 1.0 - _NO_TAIL; C = (1 - d) I_r (+) I_{n-r} -> weakest == 1 - d.
    eye_f = jax.device_put(jnp.eye(n, dtype=v_full.dtype)[None], face2)
    w_eye = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_2x2)(eye_f))[0])
    assert w_eye == 1.0 and w_eye > 1.0 - bt._NO_TAIL
    d_val = 0.037
    q_rot = np.linalg.qr(draw(n, n))[0]
    c_iso = np.diag([1.0 - d_val] * 6 + [1.0] * (n - 6)).astype(v_full.dtype)
    c_rot = q_rot.conj().T @ c_iso @ q_rot
    c_pad = np.eye(n_pad, dtype=v_full.dtype)
    c_pad[:n, :n] = c_rot
    w_iso = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_2x2)(jax.device_put(jnp.asarray(c_iso)[None], face2)))[0])
    w_rot = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_2x2)(jax.device_put(jnp.asarray(c_rot)[None], face2)))[0])
    w_pad = float(np.asarray(algebra.weakest_scale_program(cpu_mesh_2x2)(jax.device_put(jnp.asarray(c_pad)[None], face2)))[0])
    assert abs(w_iso - (1.0 - d_val)) < 1e-14
    assert abs(w_rot - (1.0 - d_val)) < 1e-14
    assert abs(w_pad - (1.0 - d_val)) < 1e-14


def test_face_ops_cho_solve_fwd_collapse_and_sound_program_hlo(cpu_mesh_2x2, monkeypatch):
    """All band_tail_algebra Cholesky+forward-TRSM pairs route through cho_solve_fwd
    (0 standalone cho_factor calls), and _sound_program(with_like=False) drops _top all-reduces."""
    import dataclasses
    import distrib_la  # noqa: F401
    _ = distrib_la.block_inverse
    monkeypatch.setattr(sys.modules["distrib_la.block_inverse"], "_GATHER_EXTENT", 8)

    rng = np.random.default_rng(2026)
    b, n, m = 1, 16, 8
    v, static_ops, vectors, poles2 = _stage_inputs(rng, b, n, m, real=True)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rep = NamedSharding(cpu_mesh_2x2, P())
    base_fops = algebra.face_ops(cpu_mesh_2x2)
    counts = {"cho_factor": 0, "cho_solve_fwd": 0}

    def _cnt_cf(a):
        counts["cho_factor"] += 1
        return base_fops.cho_factor(a)

    def _cnt_fwd(a, rhs, *, return_factor=False):
        counts["cho_solve_fwd"] += 1
        return base_fops.cho_solve_fwd(a, rhs, return_factor=return_factor)

    fops = dataclasses.replace(base_fops, cho_factor=_cnt_cf, cho_solve_fwd=_cnt_fwd)
    fr = algebra.frame_stage(fops, [jax.device_put(jnp.asarray(v), face)])
    st = algebra.static_stage(
        fops, [jax.device_put(jnp.asarray(a), face) for a in static_ops],
        n_sets=2, g_s=G_S, edge=EDGE, first=0.8,
    )
    h_mat = static_ops[-2]
    trials = [t for pair in st["trials"] for t in pair]
    _ = algebra.pole_stage(
        fops,
        [jax.device_put(jnp.asarray(h_mat), face),
         jax.device_put(jnp.asarray(np.linalg.inv(h_mat)), face),
         st["weak"], *st["change"],
         jax.device_put(jnp.asarray(vectors), face), *trials],
        jax.device_put(jnp.asarray(poles2), rep), edge=EDGE,
    )
    assert fr["h"].shape == (b, n, n)
    assert counts["cho_factor"] == 0, counts
    assert counts["cho_solve_fwd"] >= 18, counts

    # _sound_program(with_like=False) emits only 1 all_reduce (pmin finiteness, zero _top psums);
    # with_like=True fuses both _top calls into 1 ordered_psum + 1 pmin = 2 all_reduces.
    x_d = jax.device_put(jnp.asarray(v), face)
    lim_d = jax.device_put(jnp.asarray(2.0), rep)
    hlo_no_like = algebra._sound_program(cpu_mesh_2x2, 2, False).lower(x_d, x_d).as_text()
    hlo_with_like = algebra._sound_program(cpu_mesh_2x2, 1, True).lower(x_d, lim_d, x_d).as_text()
    assert hlo_no_like.count("stablehlo.all_reduce") == 1, hlo_no_like.count("stablehlo.all_reduce")
    assert hlo_with_like.count("stablehlo.all_reduce") == 2, hlo_with_like.count("stablehlo.all_reduce")

    # Unified panel budget ceiling matches distrib_la.ANALYTIC_TILE_BYTES (1 GiB) and
    # group_width forwards dtype so float64 real supercells avoid 2x HBM overcharging.
    assert algebra._FACE_PANEL_FLOOR == sys.modules["distrib_la.block_inverse"]._PANEL_CAP_FLOOR
    assert distrib_la.ANALYTIC_TILE_BYTES == sys.modules["distrib_la.block_inverse"]._PANEL_CAP_CEIL
    w_c128 = algebra.group_width(8, 256, cpu_mesh_2x2, available_bytes=128 << 20, dtype=np.complex128)
    w_f64 = algebra.group_width(8, 256, cpu_mesh_2x2, available_bytes=128 << 20, dtype=np.float64)
    assert w_f64 >= w_c128 and w_f64 >= 4 and w_c128 == 1, (w_f64, w_c128)


@pytest.mark.parametrize("real", [False, True])
def test_faces_per_q_18_window_api_and_safe_face_donation(cpu_mesh_2x2, monkeypatch, real):
    """FACES_PER_Q == 18; trial_stage + static_stage(return_trials=False) + pole_stage(window)
    match legacy 8-matrix trials across local_ops, blocked 2D face_ops, and run_stage(whole=True);
    face_ops.lin(donate_first=True) and first_sound handle aliased leaves safely."""
    import distrib_la  # noqa: F401
    _ = distrib_la.block_inverse
    monkeypatch.setattr(sys.modules["distrib_la.block_inverse"], "_GATHER_EXTENT", 8)

    assert algebra.FACES_PER_Q == 18

    rng = np.random.default_rng(911 + int(real))
    b, n, m = 2, 24, 12
    _, static_ops, vectors, poles2 = _stage_inputs(rng, b, n, m, real=real)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rep = NamedSharding(cpu_mesh_2x2, P())
    lops, fops = local_ops(), algebra.face_ops(cpu_mesh_2x2)
    kw = dict(n_sets=2, g_s=G_S, edge=EDGE, first=0.8)

    # 1. Local & blocked-2D face_ops parity: return_trials=False + 4-matrix window -> pole_stage.
    for use_ops, sharded in ((lops, False), (fops, True)):
        put = (lambda a: jax.device_put(jnp.asarray(a), face)) if sharded else (lambda a: jnp.asarray(a))
        put_r = (lambda a: jax.device_put(jnp.asarray(a), rep)) if sharded else (lambda a: jnp.asarray(a))
        st_leg = algebra.static_stage(use_ops, [put(a) for a in static_ops], **kw)
        st_win = algebra.static_stage(
            use_ops, [put(a) for a in static_ops], return_trials=False, **kw,
        )
        assert st_win["trials"] == []
        assert len(st_win["window"]) == 4 and len(st_leg["window"]) == 4
        for w_a, w_b in zip(st_leg["window"], st_win["window"]):
            np.testing.assert_allclose(np.asarray(w_a), np.asarray(w_b), atol=1e-13)
        for c_a, c_b in zip(st_leg["check"], st_win["check"]):
            np.testing.assert_allclose(np.asarray(c_a), np.asarray(c_b), atol=1e-12)

        # Standalone trial_stage matches static_stage window/trials/check.
        tr_dir = algebra.trial_stage(
            use_ops, [put(a) for a in static_ops[4:8]], [put(a) for a in static_ops[12:16]],
            put(static_ops[16]), edge=EDGE, first=0.8, return_trials=False,
        )
        assert tr_dir["trials"] == [] and len(tr_dir["window"]) == 4
        for w_a, w_b in zip(st_win["window"], tr_dir["window"]):
            np.testing.assert_allclose(np.asarray(w_a), np.asarray(w_b), atol=1e-13)

        h_mat = static_ops[-2]
        base = [put(h_mat), put(np.linalg.inv(h_mat)), st_leg["weak"], *st_leg["change"], put(vectors)]
        trials_flat = [t for pair in st_leg["trials"] for t in pair]
        po_leg = algebra.pole_stage(use_ops, [*base, *trials_flat], put_r(poles2), edge=EDGE)
        base_win = [put(h_mat), put(np.linalg.inv(h_mat)), st_win["weak"], *st_win["change"], put(vectors)]
        po_win = algebra.pole_stage(use_ops, [*base_win, *st_win["window"]], put_r(poles2), edge=EDGE)
        for x, y in zip(jax.tree.leaves(po_leg), jax.tree.leaves(po_win)):
            np.testing.assert_allclose(
                np.asarray(y), np.asarray(x), atol=1e-12 * max(1.0, float(np.abs(x).max())),
            )

    # 2. run_stage(..., whole=True) compatibility for return_trials=False + 4-matrix window.
    st_w = algebra.run_stage(
        algebra.static_stage, cpu_mesh_2x2,
        [jax.device_put(jnp.asarray(a), face) for a in static_ops],
        whole=True, return_trials=False, **kw,
    )
    assert st_w["trials"] == [] and len(st_w["window"]) == 4
    h_mat = static_ops[-2]
    po_w = algebra.run_stage(
        algebra.pole_stage, cpu_mesh_2x2,
        [jax.device_put(jnp.asarray(h_mat), face),
         jax.device_put(jnp.asarray(np.linalg.inv(h_mat)), face),
         st_w["weak"], *st_w["change"],
         jax.device_put(jnp.asarray(vectors), face), *st_w["window"]],
        jax.device_put(jnp.asarray(poles2), rep),
        whole=True, edge=EDGE,
    )
    assert len(po_w["residues"]) == 3 and len(po_w["pull"]) == 4 and len(po_w["low"]) == 4

    # 3. Invalid trailing count in pole_stage raises ValueError.
    with pytest.raises(ValueError, match="trailing operands"):
        algebra.pole_stage(
            lops,
            [jnp.asarray(h_mat), jnp.asarray(np.linalg.inv(h_mat)),
             st_leg["weak"], *st_leg["change"], jnp.asarray(vectors), *st_win["window"], st_win["window"][0]],
            jnp.asarray(poles2), edge=EDGE,
        )

    # 4. Safe concrete donation on face_ops.lin(donate_first=True) & face_ops.first_sound with aliased leaves.
    if not real:
        a_np = rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8))
        b_np = rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8))
        ad = jax.device_put(jnp.asarray(a_np), face)
        bd = jax.device_put(jnp.asarray(b_np), face)
        got_don = np.asarray(fops.lin((1.0, ad), (2.5, bd), donate_first=True))
        np.testing.assert_allclose(got_don, a_np + 2.5 * b_np, atol=1e-13)
        # Aliased first & second operand must safely skip donation without error
        ad2 = jax.device_put(jnp.asarray(a_np), face)
        got_alias = np.asarray(fops.lin((1.0, ad2), (2.5, ad2), donate_first=True))
        np.testing.assert_allclose(got_alias, 3.5 * a_np, atol=1e-13)
        # first_sound with duplicate leaves in kept pytree (row 0 succeeds step 0, row 1 succeeds step 1)
        x0 = a_np.copy()
        x0[1] = np.nan
        x0_d = jax.device_put(jnp.asarray(x0), face)
        x1_d = jax.device_put(jnp.asarray(b_np), face)

        def _f(step):
            if step == 0:
                return (x0_d, x0_d)  # intentional duplicate leaf in kept!
            return (x1_d, x1_d)

        picked = fops.first_sound(_f, (0, 1))
        np.testing.assert_allclose(np.asarray(picked[0])[0], a_np[0], atol=1e-13)
        np.testing.assert_allclose(np.asarray(picked[0])[1], b_np[1], atol=1e-13)
        np.testing.assert_allclose(np.asarray(picked[1])[0], a_np[0], atol=1e-13)
        np.testing.assert_allclose(np.asarray(picked[1])[1], b_np[1], atol=1e-13)


@pytest.mark.parametrize("real,scale", [(False, 1.0), (True, 1.0), (True, 0.01)])
def test_a_later_try_gets_back_what_the_first_one_gave_up(cpu_mesh_2x2, real, scale):
    """Where the remainder is negative, beyond the first regular part: on faces the first try gives the raw differences
    up to save room, and later ones make them again from its moments.  The first q keeps the first try, the second
    takes a later one, and the matrices are those of the local path, which keeps the differences."""
    b, n = 2, 12
    rng = np.random.default_rng(9)
    dagger = lambda a: np.conj(np.swapaxes(a, 1, 2))
    _, operands, _, _ = _stage_inputs(rng, b, n, 8, real=real)
    h, low = operands[16], scale * operands[8]
    stored = [low * EDGE**k for k in range(4)]
    closure = [c - dagger(h) @ s @ h + dagger(h) @ t @ h for c, s, t in zip(operands[:4], operands[8:12], stored)]
    for k in range(4):
        closure[k][1] = 0.98 * (dagger(h) @ stored[k] @ h)[1]
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))

    def run(ops, put):
        return algebra.omitted_moments(ops, [put(c) for c in closure], [put(s) for s in stored], put(h), EDGE,
                                       factor=2.0 * G_S / EDGE, return_static=True)
    whole = run(local_ops(), jnp.asarray)
    faces = run(algebra.face_ops(cpu_mesh_2x2), lambda a: jax.device_put(jnp.asarray(a), face))
    weight = dagger(h) @ low @ h                                    # M_1 of the first try, which no repair changes
    regular = 0.01 * np.asarray(local_ops().lift(jnp.asarray(weight), 0.01))
    first = closure[1] / EDGE - weight + sum(c * x for x, c in algebra._REGULAR) * regular
    off = [np.abs(np.asarray(whole[0][1])[q] - first[q]).max() / np.abs(first[q]).max() for q in range(b)]
    assert off[0] < 1e-12 and off[1] > 1e-3
    for x, y in zip(jax.tree.leaves(whole), jax.tree.leaves(faces)):
        x = np.asarray(x)
        assert np.isfinite(x).all()
        np.testing.assert_allclose(np.asarray(y), x, atol=1e-8 * np.abs(x).max())
