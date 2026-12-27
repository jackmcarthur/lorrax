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
    COMMON_POLES, cap_psd, confine_zeroth, local_ops, positive_part,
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
    and interior/outlier/below-edge confine_zeroth."""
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

    # 4. all_finite reuses _finite_rows_program cleanly.
    assert algebra.all_finite([xd, yd], cpu_mesh_2x2) is True
    bad = x.copy()
    bad[1, 5, 6] = np.nan
    assert algebra.all_finite([xd, jax.device_put(jnp.asarray(bad), face)], cpu_mesh_2x2) is False
    assert algebra.all_finite([], cpu_mesh_2x2) is True

    # 5. lxkit.to_transpose_partner rejects p <= 0.
    with pytest.raises(ValueError, match="p must be >= 1"):
        lxkit.to_transpose_partner(xd, 0)
